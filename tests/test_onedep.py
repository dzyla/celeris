# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""OneDep deposition client (onedep.py) against a local mock of the OneDep Deposition API - never the real service.

The mock (a thread on 127.0.0.1) implements what onedep_lib documents: token refresh (rotating), depositions/new,
chunked multipart uploads with Content-Range and md5 answering uploadedBytes, per-file metadata, process, status, and
an "invalid_location" answer that moves a deposition to another site. Checked: the plan (files, OneDep types, voxel
sizes, what is missing) without a network call; a started deposition's calls, uploaded bytes and checksums, the maps'
spacing and contour, the record; credentials never written to the project or the log, a rotated refresh token
written back to the user's OneDep config file only (mode 600); redirects followed only within wwPDB sites (or the same
host); errors without tokens; nothing that submits.

    pytest -q tests/test_onedep.py
"""
import base64
import hashlib
import json
import os
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from celeris import onedep as od
from test_deposition import _with_files


def _jwt(n):
    pay = base64.urlsafe_b64encode(json.dumps(dict(exp=time.time() + 1800, n=n)).encode()).decode().rstrip("=")
    return f"hdr.{pay}.sig{n}"


class Mock:
    """A OneDep Deposition API on 127.0.0.1: state in attributes, every request in self.calls."""

    def __init__(self, redirect_to: str = "", fail_create: int = 0, fail_upload_at: int = 0):
        self.calls, self.files, self.meta, self.chunks = [], {}, [], []
        self.fail_upload_at = fail_upload_at                    # the n-th file's upload answers 500 (1-based; 0 none)
        self.refresh = "refresh-0"
        self.access = set()
        self.n = 0
        self.redirect_to, self.fail_create = redirect_to, fail_create
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def _body(self):
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def do_GET(self):
                mock.calls.append(("GET", self.path, dict(self.headers)))
                if not self._auth():
                    return
                if self.path.endswith("/status"):
                    return self._send(200, dict(status="processing", action="", step="upload", details="",
                                                date="2026-11-27T12:00:00"))
                if self.path.endswith("/files/"):
                    return self._send(200, dict(files=[dict(id=k, type=v["type"], name=v["name"])
                                                       for k, v in mock.files.items()]))
                return self._send(404, dict(message="not found"))

            def _auth(self):
                tok = (self.headers.get("Authorization") or "").replace("Bearer ", "")
                if tok not in mock.access:
                    self._send(401, dict(message="invalid token"))
                    return False
                return True

            def do_POST(self):
                body = self._body()
                mock.calls.append(("POST", self.path, dict(self.headers)))
                p = self.path
                if p.endswith("/auth/tokens/refresh") or p.endswith("/auth/tokens/exchange"):
                    if json.loads(body).get("refresh_token") != mock.refresh:
                        return self._send(401, dict(message="bad refresh token"))
                    mock.n += 1
                    a, mock.refresh = _jwt(mock.n), f"refresh-{mock.n}"
                    mock.access.add(a)
                    return self._send(200, dict(access_token=a, refresh_token=mock.refresh))
                if not self._auth():
                    return
                if p.endswith("/api/v1/depositions/new"):
                    if mock.fail_create:
                        return self._send(mock.fail_create, dict(message="refused"))
                    if mock.redirect_to and not p.startswith("/" + mock.redirect_to.split("/", 3)[3]):
                        return self._send(200, dict(code="invalid_location", message="other site",
                                                    extras=dict(base_url=mock.redirect_to)))
                    mock.created = json.loads(body)
                    return self._send(200, dict(id="D_800001", site_url="http://mock/deposition/D_800001",
                                                entry_id="", title="", created="", last_login="", site="mock",
                                                status="DEP", email=mock.created["email"]))
                if "/files/" in p and p.endswith("/metadata"):
                    if getattr(mock, "fail_meta", 0):
                        mock.fail_meta -= 1
                        return self._send(500, dict(message="metadata service unavailable"))
                    mock.meta.append((p.split("/files/")[1].split("/")[0], json.loads(body)))
                    return self._send(200, dict(id=1, type="vo-map", name="x", created=""))
                if p.endswith("/files/"):
                    if mock.fail_upload_at and len(mock.files) + 1 == mock.fail_upload_at:
                        return self._send(500, dict(message="storage unavailable"))
                    ctype = self.headers["Content-Type"]
                    fields, data = _parse_multipart(body, ctype.split("boundary=")[1])
                    a, rest = self.headers["Content-Range"].split()[1].split("-")
                    b, size = rest.split("/")
                    key = fields["name"]
                    buf = mock.chunks_of(key)
                    assert int(a) == len(buf)
                    buf += data
                    mock.chunks.append((key, int(a), int(b), int(size)))
                    if len(buf) < int(size):
                        return self._send(200, dict(uploadedBytes=len(buf)))
                    fid = len(mock.files) + 1
                    mock.files[fid] = dict(name=key, type=fields["type"], md5=fields["md5"], data=bytes(buf))
                    return self._send(200, dict(id=fid, type=fields["type"], name=key, created="", uploadedBytes=len(buf)))
                if p.endswith("/process"):
                    return self._send(200, dict(status="processing", action="process", step="upload", details="",
                                                date="2026-11-27T12:00:00"))
                return self._send(404, dict(message="not found"))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._bufs = {}
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def chunks_of(self, key):
        return self._bufs.setdefault(key, bytearray())

    def close(self):
        self.server.shutdown()


def _parse_multipart(body: bytes, boundary: str):
    fields, data = {}, b""
    for part in body.split(b"--" + boundary.encode()):
        if b"Content-Disposition" not in part:
            continue
        head, _, val = part.partition(b"\r\n\r\n")
        val = val[:-2] if val.endswith(b"\r\n") else val
        name = head.split(b'name="')[1].split(b'"')[0].decode()
        if b"filename=" in head:
            data = val
        else:
            fields[name] = val.decode()
    return fields, data


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in ("ONEDEP_ACCESS_TOKEN", "ONEDEP_REFRESH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "userconfig"))
    p, j = _with_files(tmp_path)
    img = tmp_path / "entry.png"
    from PIL import Image
    Image.fromarray(np.zeros((500, 500, 3), np.uint8)).save(img)
    return p, j, str(img)


def test_plan_needs_image_contour_and_halves(env):
    p, j, img = env
    pl = od.plan(p, j["sh"].id)
    types = sorted(f["type"] for f in pl["files"])
    assert types.count("half-map") == 2 and types.count("vo-map") == 1 and "mask-map" in types and "fsc-xml" in types
    assert any("contour" in x for x in pl["problems"]) and any("img-emdb" in x for x in pl["problems"])
    assert all(f["voxel"] == [0.885, 0.885, 0.885] for f in pl["files"] if f["type"] in od.MAP_TYPES)
    ok = od.plan(p, j["sh"].id, contour=0.5, image=img)
    assert not ok["problems"] and sum(f["type"] == "img-emdb" for f in ok["files"]) == 1
    for f in pl["files"]:                                            # (the half maps go missing: refused)
        if f["type"] == "half-map":
            os.remove(f["path"])
            break
    again = od.plan(p, j["sh"].id, contour=0.5, image=img)
    assert any("half maps" in x for x in again["problems"])


def test_start_against_the_mock(env, tmp_path):
    p, j, img = env
    m = Mock()
    logs = []
    try:
        tok = od.Tokens(m.url + "/deposition", refresh_token="refresh-0")
        rec = od.start(p, j["sh"].id, "depositor@example.org", "0000-0002-1825-0097", "United States", contour=0.5,
                       image=img, host=m.url + "/deposition", tokens=tok, allow_host=True, log=logs.append)
    finally:
        m.close()
    assert rec["dep_id"] == "D_800001" and rec["status"]["action"] == "process"
    assert m.created["experiments"] == [dict(type="em", subtype="single", coordinates=False)]
    assert m.created["users"] == ["0000-0002-1825-0097"]
    plan = od.plan(p, j["sh"].id, contour=0.5, image=img)
    assert sorted(f["name"] for f in m.files.values()) == sorted(f["name"] for f in plan["files"])
    for f in plan["files"]:                                          # the bytes and checksums that arrived
        got = next(v for v in m.files.values() if v["name"] == f["name"])
        raw = open(f["path"], "rb").read()
        assert got["data"] == raw and got["md5"] == hashlib.md5(raw).hexdigest() and got["type"] == f["type"]
    n_maps = sum(f["type"] in od.MAP_TYPES for f in plan["files"])
    assert len(m.meta) == n_maps
    assert all(x[1]["voxel"] == dict(spacing=dict(x=0.885, y=0.885, z=0.885), contour=0.5) for x in m.meta)
    assert not any("submit" in c[1] for c in m.calls)                # nothing submits
    # the record: no credentials; credentials nowhere in the project or the log
    saved = json.load(open(os.path.join(plan["dir"], od.RECORD), encoding="utf-8"))
    assert saved["dep_id"] == "D_800001" and len(saved["files"]) == len(plan["files"])
    secrets = ["refresh-0", m.refresh] + [c[2].get("Authorization", "").replace("Bearer ", "") for c in m.calls]
    secrets = [s for s in secrets if s]
    for root, _, names in os.walk(p.root):
        for n in names:
            try:
                text = open(os.path.join(root, n), "rb").read()
            except OSError:
                continue
            assert not any(s.encode() in text for s in secrets), n
    assert not any(s in line for line in logs for s in secrets)
    # the rotated refresh token went back to the user's OneDep config file (600), not elsewhere
    cfg = od.config_path()
    assert cfg.startswith(str(tmp_path / "userconfig"))
    assert m.refresh in open(cfg, encoding="utf-8").read() and (os.name == "nt" or stat.S_IMODE(os.stat(cfg).st_mode) == 0o600)
    assert repr(tok).count("set") == 2 and m.refresh not in repr(tok)


def test_tokens_from_the_user_config_file(env):
    m = Mock()
    try:
        cfg = od.config_path()
        os.makedirs(os.path.dirname(cfg))
        with open(cfg, "w", encoding="utf-8") as f:
            f.write('[default]\nhostname = "x"\n\n[auths.127_0_0_1]\nrefresh_token = "refresh-0"\n')
        tok = od.Tokens(m.url + "/deposition")
        a = tok.access_token()
        assert a in m.access
        text = open(cfg, encoding="utf-8").read()
        assert '[default]\nhostname = "x"' in text and text.count("[auths.127_0_0_1]") == 1 and m.refresh in text
        assert tok.access_token() == a                               # still valid: no second refresh
        assert sum(c[1].endswith("/refresh") for c in m.calls) == 1
    finally:
        m.close()


def test_redirect_to_the_deposition_site(env):
    p, j, img = env
    m = Mock()
    m.redirect_to = m.url + "/pdbe/deposition"                       # (the same host: allowed)
    try:
        tok = od.Tokens(m.url + "/deposition", refresh_token="refresh-0")
        c = od.Client(m.url + "/deposition", tok, allow_host=True)
        dep = c.create_deposition("a@example.org", ["0000-0002-1825-0097"], "Japan", "helical")
        assert dep["id"] == "D_800001" and c.site == m.url + "/pdbe/deposition"
        assert any(x[1] == "/pdbe/deposition/auth/tokens/exchange" for x in m.calls)
    finally:
        m.close()
    assert od.redirect_allowed("https://deposit-pdbe.wwpdb.org/deposition", "https://deposit.wwpdb.org/deposition")
    assert not od.redirect_allowed("https://wwpdb.org.evil.com/x", "https://deposit.wwpdb.org/deposition")
    assert not od.redirect_allowed("http://deposit-pdbe.wwpdb.org/x", "https://deposit.wwpdb.org/deposition")
    assert od.host_key("https://deposit.wwpdb.org/deposition") == "deposit_wwpdb_org"


def test_refused_before_any_call_and_errors_without_tokens(env):
    p, j, img = env
    m = Mock(fail_create=403)
    try:
        tok = od.Tokens(m.url + "/deposition", refresh_token="refresh-0")
        with pytest.raises(ValueError, match="contour"):
            od.start(p, j["sh"].id, "a@example.org", "0000-0002-1825-0097", "France", contour=None, image=img,
                     host=m.url + "/deposition", tokens=tok, allow_host=True, log=lambda *a: None)
        with pytest.raises(ValueError, match="ORCID"):
            od.start(p, j["sh"].id, "a@example.org", "me", "France", contour=1.0, image=img,
                     host=m.url + "/deposition", tokens=tok, allow_host=True, log=lambda *a: None)
        assert m.calls == []                                         # refused before any network call
        with pytest.raises(od.OneDepError) as e:
            od.start(p, j["sh"].id, "a@example.org", "0000-0002-1825-0097", "France", contour=1.0, image=img,
                     host=m.url + "/deposition", tokens=tok, allow_host=True, log=lambda *a: None)
        assert e.value.status == 403 and "refresh-" not in str(e.value) and "hdr." not in str(e.value)
        with pytest.raises(od.OneDepError, match="credentials"):
            od.start(p, j["sh"].id, "a@example.org", "0000-0002-1825-0097", "France", contour=1.0, image=img,
                     host=m.url + "/deposition", tokens=od.Tokens(m.url + "/deposition", config=os.devnull),
                     allow_host=True, log=lambda *a: None)
    finally:
        m.close()


def test_default_host_is_the_documented_one_and_plan_makes_no_call(env, monkeypatch):
    p, j, img = env
    assert od.DEFAULT_HOST == "https://deposit.wwpdb.org/deposition"

    def no_network(*a, **k):
        raise AssertionError("a network call")
    monkeypatch.setattr(od.urllib.request, "urlopen", no_network)
    assert not od.plan(p, j["sh"].id, contour=1.0, image=img)["problems"]
    assert od.main([p.root, str(j["sh"].id), "--contour", "1", "--image", img]) == 0


def test_no_token_on_http_redirects(tmp_path):
    """Server A answers 302 to server B: the client does not follow it, and B never sees the token."""
    from http.server import HTTPServer
    seen = {}

    class B(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen["auth"] = self.headers.get("Authorization")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")
    sb = HTTPServer(("127.0.0.1", 0), B)

    class A(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{sb.server_port}/steal")
            self.end_headers()
    sa = HTTPServer(("127.0.0.1", 0), A)
    for s in (sa, sb):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        tok = od.Tokens(f"http://127.0.0.1:{sa.server_port}/deposition", access_token="SECRET-ACCESS",
                        config=str(tmp_path / "c.toml"))
        c = od.Client(f"http://127.0.0.1:{sa.server_port}/deposition", tok, allow_host=True)
        with pytest.raises(od.OneDepError, match="redirect") as e:
            c.get_files("D_1")
        assert "SECRET" not in str(e.value) and seen == {}
    finally:
        sa.shutdown()
        sb.shutdown()


def test_starting_host_must_be_a_wwpdb_site(tmp_path):
    tok = od.Tokens(od.DEFAULT_HOST, access_token="x", config=str(tmp_path / "c.toml"))
    for bad in ("http://deposit.wwpdb.org/deposition", "https://deposit.wwpdb.org.evil.com/deposition",
                "https://127.0.0.1/deposition"):
        with pytest.raises(od.OneDepError, match="not a wwPDB"):
            od.Client(bad, tok)
    assert od.Client("https://deposit-pdbe.wwpdb.org/deposition", tok).site.endswith("wwpdb.org/deposition")


def test_rotated_token_in_the_file_wins_over_the_stale_environment(env, monkeypatch):
    m = Mock()
    try:
        monkeypatch.setenv("ONEDEP_REFRESH_TOKEN", "refresh-0")
        a = od.Tokens(m.url + "/deposition").access_token()             # refresh-0 -> refresh-1, written to the file
        assert m.refresh == "refresh-1" and "refresh-1" in open(od.config_path(), encoding="utf-8").read()
        t2 = od.Tokens(m.url + "/deposition")                            # the next run, the same environment
        t2._access = None                                                # (as if expired)
        assert t2.access_token() and m.refresh == "refresh-2"            # refreshed with the file's refresh-1
        monkeypatch.setenv("ONEDEP_REFRESH_TOKEN", "a-new-one")         # a token the user made since: it wins
        assert od.Tokens(m.url + "/deposition")._refresh == "a-new-one"
        assert a
    finally:
        m.close()


def test_token_file_quoted_header_and_safe_write(tmp_path):
    cfg = str(tmp_path / "onedep" / "config.toml")
    os.makedirs(os.path.dirname(cfg))
    with open(cfg, "w", encoding="utf-8") as f:
        f.write('[default]\nhostname = "h"\n[auths."deposit_wwpdb_org"]\nrefresh_token = "R0"\n[auths.other]\nx = "1"\n')
    od._write_auth(cfg, "deposit_wwpdb_org", "A1", "R1", od._token_id("R0"))
    text = open(cfg, encoding="utf-8").read()
    assert "R0" not in text and text.count("deposit_wwpdb_org") == 1 and '[auths.other]\nx = "1"' in text
    assert os.name == "nt" or stat.S_IMODE(os.stat(cfg).st_mode) == 0o600
    assert not [n for n in os.listdir(os.path.dirname(cfg)) if ".tmp" in n]
    import tomllib
    d = tomllib.loads(text)
    assert d["auths"]["deposit_wwpdb_org"]["refresh_token"] == "R1" and d["default"]["hostname"] == "h"


def test_a_failed_run_carries_on_with_the_same_deposition(env):
    p, j, img = env
    m = Mock(fail_upload_at=3)
    try:
        tok = od.Tokens(m.url + "/deposition", refresh_token="refresh-0")
        kw = dict(image=img, host=m.url + "/deposition", tokens=tok, allow_host=True, log=lambda *a: None)
        with pytest.raises(od.OneDepError):
            od.start(p, j["sh"].id, "a@example.org", "0000-0002-1825-0097", "France", 0.5, **kw)
        rec = json.load(open(os.path.join(od.work_dir(p, j["sh"].id), od.RECORD), encoding="utf-8"))
        assert rec["dep_id"] == "D_800001" and rec["step"].startswith("upload") and "500" in rec["error"]
        assert len(rec["files"]) == 2
        m.fail_upload_at = 0
        rec2 = od.start(p, j["sh"].id, "a@example.org", "0000-0002-1825-0097", "France", 0.5, **kw)
    finally:
        m.close()
    assert rec2["dep_id"] == "D_800001" and rec2["step"] == "done" and "error" not in rec2
    assert sum(c[1].endswith("/depositions/new") for c in m.calls) == 1        # no second deposition
    names = [v["name"] for v in m.files.values()]
    assert len(names) == len(set(names)) == len(rec2["files"])                 # each file once


def test_a_file_uploaded_before_its_metadata_failed_is_not_uploaded_again(env):
    """A map uploaded, then its metadata call failed: the run stopped before recording it. Carrying on uses the copy
    wwPDB holds (its id from the file list) and sets its metadata, instead of uploading the map a second time."""
    p, j, img = env
    m = Mock()
    m.fail_meta = 1
    try:
        tok = od.Tokens(m.url + "/deposition", refresh_token="refresh-0")
        kw = dict(image=img, host=m.url + "/deposition", tokens=tok, allow_host=True, log=lambda *a: None)
        with pytest.raises(od.OneDepError):
            od.start(p, j["sh"].id, "a@example.org", "0000-0002-1825-0097", "France", 0.5, **kw)
        assert any(v["type"] in od.MAP_TYPES for v in m.files.values())      # (the map is there, not recorded)
        rec2 = od.start(p, j["sh"].id, "a@example.org", "0000-0002-1825-0097", "France", 0.5, **kw)
    finally:
        m.close()
    assert rec2["step"] == "done"
    names = [v["name"] for v in m.files.values()]
    assert len(names) == len(set(names)) == len(rec2["files"])                 # each file once
    maps = [r for r in rec2["files"] if r["type"] in od.MAP_TYPES]
    assert sorted(int(i) for i, _ in m.meta) == sorted(int(r["file_id"]) for r in maps)     # every map's metadata set


def test_plan_writes_only_the_maps_folder_and_keeps_user_edits(env):
    from celeris import audit, deposition
    p, j, img = env
    shared = deposition.write(p)["dir"]
    cif = os.path.join(shared, "emdb_metadata.cif")
    text = open(cif, encoding="utf-8").read()
    import re
    edited = re.sub(r"(_em_imaging\.microscope_model\s+)\?", r"\1'TFS KRIOS'", text, count=1)
    assert edited != text
    open(cif, "w", encoding="utf-8").write(edited)
    other = os.path.join(shared, "emdb_metadata_999.cif")
    open(other, "w", encoding="utf-8").write("another map's metadata")
    before = {n: os.path.getmtime(os.path.join(shared, n)) for n in os.listdir(shared)
              if os.path.isfile(os.path.join(shared, n))}
    pl = od.plan(p, j["sh"].id, contour={"vo-map": 0.5, "half-map": 0.4}, image=img)
    assert pl["dir"] == od.work_dir(p, j["sh"].id) and pl["dir"].startswith(shared + os.sep)
    after = {n: os.path.getmtime(os.path.join(shared, n)) for n in before}
    assert after == before and open(other, encoding="utf-8").read() == "another map's metadata"
    assert "TFS KRIOS" in open(os.path.join(pl["dir"], "emdb_metadata.cif"), encoding="utf-8").read()
    md = next(f for f in pl["files"] if f["type"] in ("md-cif", "co-cif"))
    assert "TFS KRIOS" in open(md["path"], encoding="utf-8").read()
    c = {f["type"]: f["contour"] for f in pl["files"] if f["type"] in od.MAP_TYPES}
    assert c["vo-map"] == 0.5 and c["half-map"] == 0.4 and c["mask-map"] == 0.5
    assert not audit.entries(p, action="deposition.started")


def test_started_deposition_is_audited(env):
    from celeris import audit
    p, j, img = env
    m = Mock()
    try:
        od.start(p, j["sh"].id, "a@example.org", "0000-0002-1825-0097", "France", 0.5, image=img, host=m.url + "/deposition",
                 tokens=od.Tokens(m.url + "/deposition", refresh_token="refresh-0"), allow_host=True,
                 log=lambda *a: None)
    finally:
        m.close()
    e = audit.entries(p, action="deposition.started")[-1]["details"]
    assert e["dep_id"] == "D_800001" and e["files"] and "refresh-" not in json.dumps(e)
