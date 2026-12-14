# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Start a wwPDB OneDep deposition from a project through the OneDep Deposition API: the deposition is created, the
files of one final map are uploaded (deposition.write's files: primary map, half maps, mask, additional map, FSC XML,
entry image, the model with its em_* metadata or the map-only metadata mmCIF), each map's voxel spacing and contour
level are set and OneDep's processing of the files is started. The depositor then finishes the deposition on the
OneDep website (the remaining metadata, validation report, submission): nothing here submits a deposition, and the API
has no call that would.

The API (as the wwPDB's own client library onedep_lib documents and implements it, github.com/wwPDB/onedep_lib,
Apache-2.0; and the earlier wrapper onedep-deposition 0.2 on PyPI): a site base URL (default
https://deposit.wwpdb.org/deposition; a deposition assigned to another wwPDB site answers with code
"invalid_location" and that site's base_url, followed only to https hosts under wwpdb.org), endpoints under
<site>/api/v1/ with a bearer access token:

    POST   depositions/new                     {email, users (ORCID iDs), country, experiments: [{type: "em",
                                                subtype, coordinates, related_emdb?}], password?} -> {id, site_url, ...}
    POST   depositions/<id>/files/             multipart (name, type, md5, file) in chunks with Content-Range;
                                                answers uploadedBytes until the last chunk, then the file {id, type, ...}
    POST   depositions/<id>/files/<fid>/metadata  {voxel: {spacing: {x, y, z}, contour}, description}
    GET    depositions/<id>/files/             {files: [...]}
    POST   depositions/<id>/process            {} -> {status, action, step, details, date}
    GET    depositions/<id>/status
    GET    depositions/<id>

Credentials are the depositor's own (OneDep website: sign in with ORCID, Deposition API panel): a short-lived access
token (a JWT, about 30 min) and a refresh token (opaque, about 30 days, rotated at every use), exchanged at
<site>/auth/tokens/refresh ({refresh_token} -> {access_token, refresh_token}). They are taken from the call, from the
environment (ONEDEP_ACCESS_TOKEN, ONEDEP_REFRESH_TOKEN) or from the user's OneDep configuration file
(~/.config/onedep/config.toml, table [auths.<host key>], the file onedep_lib reads and writes), and are never written
to the project, its records or a log: a rotated refresh token is written back to that user file only (mode 600), as
the old one no longer works. Error messages have any token removed.

`plan()` makes no network call: the files, their OneDep types, sizes, checksums, voxel sizes and contour levels, and
what is missing; it writes only the map's own folder report/deposition/onedep_<NNN>/ (that map's deposition files,
with the metadata the user edited in report/deposition). `start()` runs the deposition steps and records
onedep_<NNN>/onedep.json (deposition id, site, files uploaded, the step reached, processing status; no credentials);
after a failure a second run carries on with the same deposition. HTTP redirects are never followed (the token would
go with them); the starting site must be https under wwpdb.org unless allowed explicitly (a local test server). A
started deposition is recorded in the project's audit trail (deposition.started: site, deposition id, files)."""
from __future__ import annotations

import base64
import datetime
import hashlib
import json
import os
import re
import stat
import urllib.error
import urllib.parse
import urllib.request
import uuid
from . import pathmap
from . import netssl

DEFAULT_HOST = "https://deposit.wwpdb.org/deposition"
ALLOWED_DOMAIN = "wwpdb.org"       # a redirect to another site is followed only to https hosts under this domain
API_VERSION = "v1"
REFRESH_PATH = "auth/tokens/refresh"
EXCHANGE_PATH = "auth/tokens/exchange"
SUBTYPES = ("single", "helical", "subtomogram", "tomography")
TWO_HALVES = ("single", "helical", "subtomogram")      # EMDB: both half maps required
MAP_TYPES = ("vo-map", "half-map", "mask-map", "add-map")
MIN_CHUNK, MAX_CHUNK = 5 << 20, 128 << 20            # upload chunks: ~100 per file within these (onedep_lib's rule)
RECORD = "onedep.json"
_ORCID = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")

# deposition.write's files.csv slot -> OneDep file type
SLOTS = (("vo-map", "vo-map"), ("half-map", "half-map"), ("mask-map", "mask-map"), ("add-map", "add-map"),
         ("fsc-xml", "fsc-xml"), ("img-emdb", "img-emdb"), ("co-cif (coordinates with the em_* metadata)", "co-cif"),
         ("metadata (mmCIF", "md-cif"))


class OneDepError(Exception):
    """A refused or failed OneDep call (status: the HTTP status, 0 when the site was not reached)."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------------------------------------- credentials
def config_path() -> str:
    """The user's OneDep configuration file (onedep_lib's): ~/.config/onedep/config.toml, under XDG_CONFIG_HOME when
    set. Outside any project."""
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "onedep", "config.toml")


def host_key(host: str) -> str:
    """The [auths.<key>] table of a site: its host name with '.' and '-' as '_' (deposit.wwpdb.org ->
    deposit_wwpdb_org)."""
    h = urllib.parse.urlsplit(host).hostname or ""
    return re.sub(r"[.-]", "_", h)


def _read_toml(path: str) -> dict:
    try:
        import tomllib
    except ImportError:                                   # (Python < 3.11)
        return {}
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except (OSError, ValueError):
        return {}


def _toml_str(v: str) -> str:
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


_AUTH_HEAD = re.compile(r"""^\[\s*auths\s*\.\s*(?:"([^"]*)"|'([^']*)'|([A-Za-z0-9_-]+))\s*\]\s*(#.*)?$""")


def _token_id(token: str) -> str:
    """A short fingerprint of a token (never the token): which refresh token a stored pair was made from."""
    return hashlib.sha256(token.encode()).hexdigest()[:16]


def _write_auth(path: str, key: str, access: str, refresh: str, made_from: str = ""):
    """The [auths.<key>] table of the user's config file replaced (bare or quoted header; other tables kept as they
    are): written to a temporary file, flushed and synced, then renamed over the old one (the old file stays until the
    new one is complete), mode 600. made_from: the fingerprint of the refresh token this pair replaced."""
    lines = []
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        pass
    out, skip = [], False
    for ln in lines:
        s = ln.strip()
        if s.startswith("["):
            m = _AUTH_HEAD.match(s)
            skip = bool(m) and next(g for g in m.groups()[:3] if g is not None) == key
        if not skip:
            out.append(ln)
    out += [f"[auths.{key}]", f"access_token = {_toml_str(access)}", f"refresh_token = {_toml_str(refresh)}"]
    if made_from:
        out.append(f"made_from = {_toml_str(made_from)}")
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        pathmap.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    try:                                             # (the rename itself on disk)
        dfd = os.open(os.path.dirname(path), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def _jwt_exp(token: str) -> float | None:
    """The expiry (seconds since the epoch) a JWT states, read without checking its signature; None if not a JWT."""
    try:
        p = token.split(".")[1]
        return float(json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))["exp"])
    except Exception:                                    # noqa: BLE001 - not a JWT / no exp
        return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """HTTP redirects are not followed: urllib would send the Authorization header (the token) to wherever the Location
    points. The API moves a deposition with an "invalid_location" answer instead, which Client follows within wwPDB."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise OneDepError(f"OneDep answered HTTP {code} with a redirect to {urllib.parse.urlsplit(newurl).netloc or '?'}: "
                          "not followed (the token would go with it)", code)


def default_opener():
    """urlopen without HTTP redirects (_NoRedirect)."""
    return netssl.opener(_NoRedirect)


class Tokens:
    """The depositor's OneDep tokens for one site (module docstring). repr() shows no token."""

    def __init__(self, host: str = DEFAULT_HOST, access_token: str | None = None, refresh_token: str | None = None,
                 config: str | None = None, opener=None, timeout: float = 30.0):
        self.host = host.rstrip("/")
        self.config = config or config_path()
        self.opener = opener or default_opener()
        self.timeout = timeout
        entry = ((_read_toml(self.config).get("auths") or {}).get(host_key(self.host)) or {})
        env_a, env_r = os.environ.get("ONEDEP_ACCESS_TOKEN"), os.environ.get("ONEDEP_REFRESH_TOKEN")
        # the user file's pair wins over an environment token it was rotated from (that one no longer works: OneDep
        # replaces a refresh token at every use); a different environment token is a new one the user made
        stale = bool(env_r) and entry.get("refresh_token") and (
            entry.get("made_from") == _token_id(env_r) or entry.get("refresh_token") == env_r)
        if refresh_token or access_token:
            self._access, self._refresh = access_token, refresh_token
        elif env_r and not stale:
            self._access, self._refresh = env_a, env_r
        elif entry.get("refresh_token") or entry.get("access_token"):
            self._access, self._refresh = entry.get("access_token"), entry.get("refresh_token")
        else:
            self._access, self._refresh = env_a, env_r

    def __repr__(self):
        return f"Tokens(host={self.host!r}, access={'set' if self._access else 'none'}, " \
               f"refresh={'set' if self._refresh else 'none'})"

    def secrets(self) -> list[str]:
        return [t for t in (self._access, self._refresh) if t]

    def available(self) -> bool:
        return bool(self._access or self._refresh)

    def access_token(self, now: float | None = None) -> str:
        """A usable access token: the one held unless it expires within a minute, else one from the refresh token."""
        import time
        now = time.time() if now is None else now
        exp = _jwt_exp(self._access) if self._access else None
        if self._access and (exp is None or exp > now + 60):
            return self._access
        if not self._refresh:
            if self._access:
                return self._access
            raise OneDepError("no OneDep credentials: sign in to the OneDep website with ORCID, make a token pair in "
                              "its Deposition API panel and give it here (or set ONEDEP_REFRESH_TOKEN)", 401)
        return self._exchange(REFRESH_PATH, self.host)

    def activate(self, site: str) -> str:
        """Tokens for another wwPDB site (a deposition assigned there): the refresh token exchanged at that site."""
        return self._exchange(EXCHANGE_PATH, site)

    def _exchange(self, path: str, site: str) -> str:
        url = f"{site.rstrip('/')}/{path}"
        req = urllib.request.Request(url, data=json.dumps({"refresh_token": self._refresh}).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Accept": "application/json"})
        try:
            with self.opener(req, timeout=self.timeout) as r:
                body = json.loads(r.read() or b"{}")
        except OneDepError:
            raise
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise OneDepError("the OneDep refresh token is expired, revoked or invalid: make a new token pair on "
                                  "the OneDep website", e.code) from None
            raise OneDepError(f"token request failed: HTTP {e.code}", e.code) from None
        except (urllib.error.URLError, OSError) as e:
            raise OneDepError(f"OneDep site not reached ({type(e).__name__})", 0) from None
        a, rf = body.get("access_token"), body.get("refresh_token")
        if not isinstance(a, str) or not isinstance(rf, str):
            raise OneDepError("token response without access_token / refresh_token", 502)
        old = self._refresh
        self._access, self._refresh = a, rf
        self.host = site.rstrip("/")
        _write_auth(self.config, host_key(self.host), a, rf, _token_id(old))   # (the old refresh token no longer works)
        return a


# ------------------------------------------------------------------------------------------------- the API client
def _site_root(url: str) -> str:
    """A site base URL without a trailing /api/vN."""
    s = urllib.parse.urlsplit(url.rstrip("/"))
    path = re.sub(r"/api/v\d+$", "", s.path.rstrip("/"))
    return urllib.parse.urlunsplit((s.scheme, s.netloc, path, "", ""))


def redirect_allowed(new: str, current: str, domain: str = ALLOWED_DOMAIN) -> bool:
    """A site the API redirects to: the same host (same scheme), or an https host under `domain`."""
    a, b = urllib.parse.urlsplit(new), urllib.parse.urlsplit(current)
    if not a.hostname:
        return False
    if b.hostname and a.hostname.lower() == b.hostname.lower():
        return a.scheme == b.scheme
    h = a.hostname.lower().rstrip(".")
    return a.scheme == "https" and (h == domain or h.endswith("." + domain))


def site_allowed(url: str, domain: str = ALLOWED_DOMAIN) -> bool:
    """A site to start from: https on a host under `domain`."""
    s = urllib.parse.urlsplit(url)
    h = (s.hostname or "").lower().rstrip(".")
    return s.scheme == "https" and (h == domain or h.endswith("." + domain))


def _multipart(fields: dict, file_field: str, file_name: str, data: bytes) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{file_name}"\r\n'
                 f'Content-Type: application/octet-stream\r\n\r\n'.encode() + data + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


class Client:
    """The OneDep Deposition API (module docstring) for one depositor."""

    def __init__(self, host: str = DEFAULT_HOST, tokens: Tokens | None = None, opener=None, timeout: float = 300.0,
                 redirect: bool = True, user_agent: str = "", allow_host: bool = False):
        self.site = _site_root(host)
        if not allow_host and not site_allowed(self.site):
            raise OneDepError(f"{self.site}: not a wwPDB OneDep site (https, under {ALLOWED_DOMAIN}); allow_host=True "
                              "for another one (a local test server)", 400)
        self.tokens = tokens or Tokens(self.site, opener=opener)
        self.opener = opener or default_opener()
        self.timeout = timeout
        self.redirect = redirect
        if not user_agent:
            from .deposition import build_version
            user_agent = "celeris/" + build_version().split()[0].strip("()")
        self.user_agent = user_agent

    def _clean(self, text: str) -> str:
        for s in self.tokens.secrets():
            text = text.replace(s, "<token>")
        return text

    def _call(self, method: str, endpoint: str, body: bytes | None = None, ctype: str | None = None,
              headers: dict | None = None) -> dict:
        for _ in range(3):                               # (a redirect to the deposition's own site: once or twice)
            url = f"{self.site}/api/{API_VERSION}/{endpoint}"
            h = {"Authorization": f"Bearer {self.tokens.access_token()}", "Accept": "application/json",
                 "User-Agent": self.user_agent, **(headers or {})}
            if ctype:
                h["Content-Type"] = ctype
            req = urllib.request.Request(url, data=body, method=method, headers=h)
            try:
                with self.opener(req, timeout=self.timeout) as r:
                    raw = r.read()
                    status = r.status
            except OneDepError:
                raise
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = json.loads(e.read() or b"{}").get("message", "")
                except Exception:                        # noqa: BLE001 - no JSON body
                    pass
                raise OneDepError(self._clean(f"{method} {endpoint}: HTTP {e.code} {e.reason}"
                                              + (f" ({detail})" if detail else "")), e.code) from None
            except (urllib.error.URLError, OSError) as e:
                raise OneDepError(self._clean(f"{method} {endpoint}: OneDep site not reached ({e})"), 0) from None
            if status == 204 or not raw:
                return {}
            try:
                out = json.loads(raw)
            except ValueError:
                raise OneDepError(f"{method} {endpoint}: the answer is not JSON", 502) from None
            if isinstance(out, dict) and out.get("code") == "invalid_location":
                site = _site_root(str((out.get("extras") or {}).get("base_url") or ""))
                if not site or not self.redirect:
                    raise OneDepError(f"the deposition belongs to another wwPDB site: {site or '?'}", 400)
                if not redirect_allowed(site, self.site):
                    raise OneDepError(f"redirect to {site} refused (not a wwPDB site)", 400)
                self.tokens.activate(site)
                self.site = site
                continue
            return out
        raise OneDepError(f"{method} {endpoint}: too many redirects", 508)

    def _json(self, method: str, endpoint: str, data=None) -> dict:
        return self._call(method, endpoint, None if data is None else json.dumps(data).encode(), "application/json")

    def create_deposition(self, email: str, users: list, country: str, subtype: str = "single",
                          coordinates: bool = False, related_emdb: str = "", password: str = "") -> dict:
        exp = dict(type="em", subtype=subtype, coordinates=bool(coordinates))
        if related_emdb:
            exp["related_emdb"] = related_emdb
        body = dict(email=email, users=list(users), country=country, experiments=[exp])
        if password:
            body["password"] = password
        return self._json("POST", "depositions/new", body)

    def get_deposition(self, dep_id: str) -> dict:
        return self._json("GET", f"depositions/{dep_id}")

    def upload_file(self, dep_id: str, path: str, file_type: str, chunk: int | None = None) -> dict:
        """The file in chunks (Content-Range, its md5 in every request); the server's uploadedBytes says where the
        next chunk starts. Returns the uploaded file's record ({id, type, name, ...})."""
        size = os.path.getsize(path)
        chunk = chunk or max(MIN_CHUNK, min(MAX_CHUNK, size // 100))
        md5 = hashlib.md5()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(8 << 20), b""):
                md5.update(blk)
        name = os.path.basename(path)
        fields = dict(name=name, type=file_type, md5=md5.hexdigest())
        done, last = 0, None
        with open(path, "rb") as f:
            while done < size:
                f.seek(done)
                data = f.read(chunk)
                end = done + len(data) - 1
                body, ctype = _multipart(fields, "file", name, data)
                last = self._call("POST", f"depositions/{dep_id}/files/", body, ctype,
                                  {"Content-Range": f"bytes {done}-{end}/{size}"})
                nxt = last.get("uploadedBytes", end + 1)
                if not isinstance(nxt, int) or isinstance(nxt, bool) or not done < nxt <= size:
                    raise OneDepError(f"upload of {name}: the server answered uploadedBytes {nxt!r}", 502)
                done = nxt
        if not last or "id" not in last:
            raise OneDepError(f"upload of {name}: no file record in the last answer", 502)
        return last

    def update_metadata(self, dep_id: str, file_id, spacing, contour: float, description: str = "") -> dict:
        x, y, z = (float(v) for v in spacing)
        return self._json("POST", f"depositions/{dep_id}/files/{file_id}/metadata",
                          dict(voxel=dict(spacing=dict(x=x, y=y, z=z), contour=float(contour)),
                               description=description))

    def get_files(self, dep_id: str) -> list:
        return self._json("GET", f"depositions/{dep_id}/files/").get("files", [])

    def process(self, dep_id: str) -> dict:
        return self._json("POST", f"depositions/{dep_id}/process", {})

    def status(self, dep_id: str) -> dict:
        return self._json("GET", f"depositions/{dep_id}/status")


# ------------------------------------------------------------------------------------------------- from a project
def _voxel(path: str):
    import mrcfile
    with mrcfile.open(path, permissive=True, header_only=True) as m:
        v = m.voxel_size
        return [round(float(v.x), 5), round(float(v.y), 5), round(float(v.z), 5)]


def work_dir(project, job) -> str:
    """A final map's OneDep folder: <project>/report/deposition/onedep_<NNN> (its files and onedep.json; the shared
    report/deposition folder and other maps' files are not touched)."""
    from .deposition import OUT
    return os.path.join(project.root, "report", OUT, f"onedep_{project.job(job).id:03d}")


def _user_metadata(project, j, wd: str):
    """The user's edited metadata of this map, from the shared deposition folder (emdb_metadata_<NNN>.cif, or
    emdb_metadata.cif written for this map alone), copied into the map's OneDep folder before its files are written
    there, so deposition.write keeps every value typed into it (_merge_user). An earlier copy in the folder is kept."""
    import shutil
    from .deposition import OUT
    dst = os.path.join(wd, "emdb_metadata.cif")
    if os.path.exists(dst):
        return
    shared = os.path.join(project.root, "report", OUT)
    for name in (f"emdb_metadata_{j.id:03d}.cif", "emdb_metadata.cif"):
        p = os.path.join(shared, name)
        try:
            with open(p, encoding="utf-8") as f:
                head = f.read(2000)
        except OSError:
            continue
        if f"metadata of {j.name}" in head:
            os.makedirs(wd, exist_ok=True)
            shutil.copyfile(p, dst)
            return


def _contour_of(contour, f: dict):
    """A file's contour level: contour a number (every map), or a dict by file name or OneDep type (a map without its
    own takes the primary map's, "vo-map")."""
    if isinstance(contour, dict):
        v = contour.get(f["name"], contour.get(f["type"], contour.get("vo-map")))
        return None if v is None else float(v)
    return None if contour is None else float(contour)


def plan(project, final, subtype: str = "single", contour=None, image: str = "") -> dict:
    """What a deposition of one final map would upload; no network call. Writes only the map's OneDep folder
    (work_dir: deposition.write's files for this map, with the user's metadata edits from report/deposition kept) -
    report/deposition itself and other maps' files are left as they are. contour: a number, or {file name or OneDep
    type: level}. Returns files [{path, type, name, bytes, md5, voxel, contour}], problems (what keeps it from
    starting), notes, dir."""
    from . import deposition
    j = project.job(final)
    if subtype not in SUBTYPES:
        raise ValueError(f"subtype {subtype!r}: one of {', '.join(SUBTYPES)}")
    wd = work_dir(project, j)
    _user_metadata(project, j, wd)
    r = deposition.write(project, [j.id], out_dir=wd, particles_mrc=False)
    files, problems, notes = [], [], []
    with_model = any(row["slot"].startswith("co-cif (coordinates with") for row in r["rows"])
    for row in r["rows"]:
        if row["repository"] not in ("EMDB", "PDB"):
            continue
        t = next((ft for pre, ft in SLOTS if row["slot"].startswith(pre)), None)
        if t is None or (t == "md-cif" and with_model):     # (with a model its co-cif carries the metadata)
            continue
        f = dict(path=row["path"], type=t, bytes=int(row["bytes"]), md5=row.get("md5") or "",
                 name=os.path.basename(row["path"]))
        if t in MAP_TYPES:
            f["voxel"] = _voxel(row["path"])
        files.append(f)
    if image:
        files = [f for f in files if f["type"] != "img-emdb"] + [dict(path=os.path.abspath(image), type="img-emdb",
                                                                     bytes=os.path.getsize(image), md5="",
                                                                     name=os.path.basename(image))]
    for f in files:
        if f["type"] in MAP_TYPES:
            f["contour"] = _contour_of(contour, f)
    count = {t: sum(f["type"] == t for f in files) for t in ("vo-map", "half-map", "img-emdb", "co-cif")}
    if count["vo-map"] != 1:
        problems.append(f"{count['vo-map']} primary maps (vo-map): exactly one is needed")
    if count["img-emdb"] != 1:
        problems.append("no entry image (img-emdb): give image= (a 500 x 500 px PNG of the map)")
    if subtype in TWO_HALVES and count["half-map"] != 2:
        problems.append(f"{count['half-map']} half maps: EMDB needs both for {subtype} entries")
    if any(f["type"] in MAP_TYPES and f["contour"] is None for f in files):
        problems.append("contour level: give the maps' recommended contour level (contour=: a number, or one per "
                        "map by file name or OneDep type)")
    vox = {tuple(f["voxel"]) for f in files if f["type"] in ("vo-map", "half-map")}
    if len(vox) > 1:
        problems.append(f"the primary and half maps have different voxel sizes: {sorted(vox)}")
    notes += [t["item"] + (f": {t['hint']}" if t.get("hint") else "") for t in r["todo"]
              if t.get("entry") == j.name and t["item"] not in ("contour level", "img-emdb")]
    return dict(map=j.name, subtype=subtype, coordinates=count["co-cif"] > 0, contour=contour, files=files,
                problems=problems, notes=notes, dir=wd)


def _record(wd: str) -> dict | None:
    try:
        with open(os.path.join(wd, RECORD), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def start(project, final, email: str, users, country: str, contour, subtype: str = "single",
          image: str = "", related_emdb: str = "", host: str = DEFAULT_HOST, tokens: Tokens | None = None,
          client: Client | None = None, allow_host: bool = False, log=print) -> dict:
    """Start a OneDep deposition of one final map (module docstring): create it, upload its files, set the maps'
    voxel spacing and contour, start the processing. Refused before any call when plan() finds a problem. The record
    (work_dir/onedep.json) is written after every step with the step reached; a failed run records its step and
    error, and running again carries on with the recorded deposition (no second one is created at wwPDB): files
    already there (same name and type) are not uploaded again. The depositor finishes it on the OneDep website (the
    record's site_url). Returns the record. allow_host: a host other than a wwPDB site (a local test server)."""
    users = [u.strip() for u in (users.split(",") if isinstance(users, str) else users) if u and u.strip()]
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email or ""):
        raise ValueError("email: the depositor's e-mail address")
    if not users or not all(_ORCID.match(u) for u in users):
        raise ValueError("users: ORCID iDs (0000-0000-0000-0000) of the people who may open the deposition")
    if not country:
        raise ValueError("country: the depositor's country as OneDep names it (e.g. United States)")
    p = plan(project, final, subtype, contour, image)
    if p["problems"]:
        raise ValueError("the deposition cannot start: " + "; ".join(p["problems"]))
    old = _record(p["dir"])
    resume = old if old and old.get("dep_id") and old.get("step") != "done" else None
    if resume:
        host = resume.get("site") or host
    c = client or Client(host, tokens, allow_host=allow_host)
    if not c.tokens.available():
        raise OneDepError("no OneDep credentials: sign in to the OneDep website with ORCID, make a token pair in "
                          "its Deposition API panel and give it here (or set ONEDEP_REFRESH_TOKEN)", 401)
    rec = resume or dict(version=1, map=p["map"], subtype=subtype, site=c.site, started=datetime.datetime.now(
        ).isoformat(timespec="seconds"), dep_id=None, site_url=None, files=[], status=None, step="create",
        note="started here; finish the deposition (metadata, validation, submission) on the OneDep website")
    rec.pop("error", None)
    out = os.path.join(p["dir"], RECORD)

    def save():
        tmp = f"{out}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        pathmap.replace(tmp, out)
    there = {}                                           # {(name, type): file id} at wwPDB (a run carrying on)
    try:
        if not rec.get("dep_id"):
            dep = c.create_deposition(email, users, country, subtype, p["coordinates"], related_emdb)
            rec.update(dep_id=str(dep.get("id")), site_url=dep.get("site_url"), site=c.site, step="upload")
            save()
            log(f"[onedep] deposition {rec['dep_id']} created at {c.site}")
        else:
            log(f"[onedep] carrying on with deposition {rec['dep_id']} at {c.site} (from step {rec.get('step')})")
            there = {(x.get("name"), x.get("type")): x.get("id") for x in c.get_files(rec["dep_id"])}
            rec["files"] = [x for x in rec.get("files", []) if (x["name"], x["type"]) in there]
        done = {(x["name"], x["type"]) for x in rec["files"]}
        for f in p["files"]:
            if (f["name"], f["type"]) in done:
                continue
            if (f["name"], f["type"]) in there:      # uploaded by a run that stopped before recording it (its
                up = dict(id=there[(f["name"], f["type"])])     # metadata call failed): not uploaded twice
            else:
                rec["step"] = f"upload {f['name']}"
                up = c.upload_file(rec["dep_id"], f["path"], f["type"])
            row = dict(name=f["name"], type=f["type"], file_id=up.get("id"), bytes=f["bytes"])
            if f["type"] in MAP_TYPES:
                rec["step"] = f"metadata {f['name']}"
                c.update_metadata(rec["dep_id"], up["id"], f["voxel"], f["contour"],
                                  {"vo-map": "primary map", "half-map": "half map", "mask-map": "mask",
                                   "add-map": "additional map"}[f["type"]])
                row.update(voxel=f["voxel"], contour=f["contour"])
            rec["files"].append(row)
            save()
            log(f"[onedep] uploaded {f['name']} as {f['type']}")
        rec["step"] = "process"
        rec["status"] = c.process(rec["dep_id"])
        rec.update(step="done", site=c.site)
        save()
    except Exception as e:                               # the step reached and why: a rerun carries on from it
        rec["error"] = c._clean(str(e)) if hasattr(c, "_clean") else str(e)
        save()
        raise
    from . import audit
    audit.record(project, "deposition.started", project.job(final), archive="wwPDB OneDep", site=c.site,
                 dep_id=rec["dep_id"], files=[dict(name=f["name"], type=f["type"], bytes=f["bytes"],
                                                   md5=f.get("md5") or "") for f in p["files"]])
    log(f"[onedep] processing started; finish the deposition on the OneDep website"
        + (f": {rec['site_url']}" if rec.get("site_url") else ""))
    return rec


def main(argv=None):
    """python -m celeris.onedep PROJECT JOB --email E --users ORCID[,ORCID] --country C --contour X
    [--subtype single] [--image PNG] [--host URL] [--start]: the plan (no network call); with --start, the deposition
    is started with the credentials of the environment or the user's OneDep configuration file."""
    import argparse
    from .project import Project
    ap = argparse.ArgumentParser(prog="python -m celeris.onedep", description=main.__doc__)
    ap.add_argument("project")
    ap.add_argument("job")
    ap.add_argument("--email", default="")
    ap.add_argument("--users", default="")
    ap.add_argument("--country", default="")
    ap.add_argument("--contour", type=float, default=None)
    ap.add_argument("--allow-host", action="store_true", help="a host that is not a wwPDB site (a local test server)")
    ap.add_argument("--subtype", default="single", choices=SUBTYPES)
    ap.add_argument("--image", default="")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--start", action="store_true")
    a = ap.parse_args(argv)
    prj = Project(a.project)
    a.job = int(a.job) if str(a.job).isdigit() else a.job
    if not a.start:
        p = plan(prj, a.job, a.subtype, a.contour, a.image)
        print(json.dumps({k: v for k, v in p.items() if k != "dir"}, indent=1))
        return 0 if not p["problems"] else 1
    rec = start(prj, a.job, a.email, a.users, a.country, a.contour, a.subtype, a.image, host=a.host,
                allow_host=a.allow_host)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
