# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Files the dashboard sends, as they were when the request opened them.

starlette.responses.FileResponse declares Content-Length from os.stat() and then reads the file to its end. A file that
grows in between - a figure a running job is saving (matplotlib truncates and writes in place), a run log, a JSON a job
rewrites, a preview being made - sends more bytes than declared, and uvicorn's h11 refuses the response mid-way
("LocalProtocolError: Too much data for declared Content-Length", raised inside BaseHTTPMiddleware); a file cut short
in between leaves the client waiting for bytes that never come.

SnapshotFileResponse opens the file first and declares what that descriptor holds: a file up to SMALL_BYTES is read
whole before the headers go out (Content-Length = the bytes read, so a rewrite in place can give a torn picture but
never a broken response), a larger one is streamed and cut at its size when opened (fstat on the open descriptor: a
writer's os.replace leaves the old file readable). A file that shrinks while a large one is streamed ends the
response with an error, as a truncated download should. Range requests are not served (no Accept-Ranges; a Range
request gets the whole file, which HTTP allows). Same constructor as FileResponse.
"""
from __future__ import annotations

import logging
import os
import stat
import sys

import anyio
from starlette.responses import FileResponse

SMALL_BYTES = 16 << 20                   # read whole before the headers (figures, JSON, logs, previews)
# Text files sent gzip-compressed (level 1) when the browser takes it and they are read whole: a model page's report.json
# 615 kB -> 87 kB, fsc_directional.json 986 -> 120 kB, a model's .cif 1.3 MB -> 0.3 MB (pictures are compressed already)
GZIP_MIN = 8 << 10
GZIP_TYPES = ("application/json", "text/", "chemical/", "image/svg", "application/xml", "application/javascript")
GZIP_EXT = (".json", ".cif", ".mmcif", ".pdb", ".ent", ".star", ".csv", ".tsv", ".txt", ".log", ".svg", ".md", ".html",
            ".xml", ".js", ".bild", ".cxc", ".py", ".sh", ".yaml", ".yml")


def _not_modified(scope, etag: str) -> bool:
    """The request's If-None-Match names this ETag (webfiles.etag_matches)."""
    from .webfiles import etag_matches
    for k, v in scope.get("headers") or ():
        if k == b"if-none-match":
            return etag_matches(v, etag)
    return False


def _takes_gzip(scope) -> bool:
    from .webfiles import takes_gzip
    for k, v in scope.get("headers") or ():
        if k == b"accept-encoding":
            return takes_gzip(v)
    return False


def _read_all(fd: int) -> bytes:
    parts = []
    while True:
        b = os.read(fd, 1 << 20)
        if not b:
            return b"".join(parts)
        parts.append(b)


class SnapshotFileResponse(FileResponse):
    """FileResponse whose Content-Length always matches the bytes it sends (module docstring)."""

    chunk_size = 256 * 1024

    def __init__(self, path, *args, root: str | None = None, **kwargs):
        """root: the project the file was approved for (project_file / served): what is opened is checked again
        (check_open), so a folder on the way changed into a link after the check serves nothing."""
        super().__init__(path, *args, **kwargs)
        self.root = root

    def _open_fd(self):
        fd = os.open(os.fspath(self.path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        if getattr(self, "root", None):
            try:
                check_open(self.root, fd, os.fspath(self.path))
            except BaseException:
                os.close(fd)
                raise
        return fd

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await super().__call__(scope, receive, send)
        try:
            fd = await anyio.to_thread.run_sync(self._open_fd)
        except FileNotFoundError:
            raise RuntimeError(f"File at path {self.path} does not exist.") from None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"File at path {self.path} is not a file.")
            head_only = scope["method"].upper() == "HEAD"
            body = None
            if st.st_size <= SMALL_BYTES and not head_only:
                body = await anyio.to_thread.run_sync(_read_all, fd)
            self.set_stat_headers(st)
            if "accept-ranges" in self.headers:
                del self.headers["accept-ranges"]
            # the ETag names the bytes (a file read whole: its hash; streamed: mtime, ctime, inode, size) - Starlette's
            # (mtime, size) alone would let a file replaced by one as long, its time kept, answer 304 with the old data
            import hashlib
            if body is not None:
                self.headers["etag"] = '"f' + hashlib.blake2b(body, digest_size=12).hexdigest() + '"'
            else:
                sig = f"{st.st_mtime_ns}-{st.st_ctime_ns}-{st.st_ino}-{st.st_dev}-{st.st_size}".encode()
                self.headers["etag"] = '"s' + hashlib.blake2b(sig, digest_size=12).hexdigest() + '"'
            # one ETag per representation (the gzip body's: the plain one's + "-gz"), as webapp's web_module
            kind = (self.media_type or self.headers.get("content-type") or "").lower()
            # (JSON from 2 kB, as webfiles.JsonGzip: compressed here with its tag, not by the middleware after the
            # 304 check, which then never matched the tag it gave)
            from .webfiles import JSON_GZIP_MIN
            gz = (self.status_code == 200 and not head_only and body is not None
                  and len(body) >= (JSON_GZIP_MIN if kind.startswith("application/json") else GZIP_MIN)
                  and "content-encoding" not in self.headers and _takes_gzip(scope)
                  and (kind.startswith(GZIP_TYPES) or os.fspath(self.path).lower().endswith(GZIP_EXT)))
            tag = self.headers.get("etag")
            if tag and gz:
                tag = tag[:-1] + '-gz"' if tag.endswith('"') else tag + "-gz"
                self.headers["etag"] = tag
            if gz or (body is not None and (kind.startswith(GZIP_TYPES) or os.fspath(self.path).lower().endswith(GZIP_EXT))):
                self.headers["vary"] = "Accept-Encoding"
            # the browser has this version (a revisit of a model page: report.json, figures, plot.json): 304, no body
            if tag and self.status_code == 200 and _not_modified(scope, tag):
                for h in ("content-length", "content-type"):
                    if h in self.headers:
                        del self.headers[h]
                await send({"type": "http.response.start", "status": 304, "headers": self.raw_headers})
                await send({"type": "http.response.body", "body": b"", "more_body": False})
                return
            if gz:
                import gzip
                body = await anyio.to_thread.run_sync(lambda: gzip.compress(body, 1, mtime=0))
                self.headers["content-encoding"] = "gzip"
            self.headers["content-length"] = str(len(body) if body is not None else st.st_size)
            await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
            if head_only:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            elif body is not None:
                await send({"type": "http.response.body", "body": body, "more_body": False})
            else:
                left = st.st_size
                while left > 0:
                    chunk = await anyio.to_thread.run_sync(os.read, fd, min(self.chunk_size, left))
                    if not chunk:
                        raise RuntimeError(f"{self.path} became shorter while it was sent")
                    left -= len(chunk)
                    await send({"type": "http.response.body", "body": chunk, "more_body": left > 0})
        finally:
            os.close(fd)
        if self.background is not None:
            await self.background()


# ---------------------------------------------------------------------------------------------- which files are served
# A request names a project file by a path; the dashboard serves it only where that path - as written AND resolved
# through every link - is the project's, or data the project linked or imported:
#   - as written: inside the project root (no '..'), not in a root dot-folder (.celeris: the user list; the catalog's
#     owner and repair records), not a catalog file the request's user may not read (access.catalog_refusal);
#   - resolved: the same inside the resolved root, else inside an area of the project (_areas): the target of a link
#     (a symbolic link, or a Windows directory junction) at the top of the project, of data/ or of jobs/ made by this
#     account, root or the account that owns the project folder (a data folder on another disk, a project copy with
#     linked data, a raw-data folder linked into the project), or a folder the catalog registered on import (the
#     movies' and imported micrographs' folders, the paths an Import* job's settings name). A Windows directory
#     junction (jobs/ or data/ on a second drive) is an area when its target's owner is the project folder's owner
#     (or either owner cannot be read), or its target lies in a folder the project registered (an import area, the
#     scratch folder). Outside the project no path with a hidden file or folder anywhere in it
#     (.ssh, .config: the area's own path included), never this account's private folders (~/.ssh, ~/.gnupg,
#     ~/.config, ~/.local/share/keyrings) nor its Celeris folder, the default one included when CELERIS_CONFIG_DIR
#     moves it; never, inside the project either, the dashboard's password and logins (<config>/dashboard), the
#     session keys or the --password-file.
# A link planted in a job folder (by another account of a group project, say) to any other file is not served. A link
# at the top that is no area (its owner) is written to the log once, with the reason.
# What is opened is checked again on the open descriptor (check_open, pinned): a folder on the way replaced by a link
# between the check and the open (a group-writable project) serves nothing.
AREAS_TTL_S = 10.0
AREAS_RECHECK_S = 1.0                    # a path in none of them: the areas looked up again when older than this (an import
#                                          or a link made a moment ago)
_areas_cache: dict = {}                  # real root -> (monotonic time, [areas])
_areas_lock = None
_log = logging.getLogger("celeris.filesend")
_logged: set = set()                     # (root, link, reason) written to the log already


def _note(root: str, p: str, why: str):
    k = (root, p, why)
    if k not in _logged and len(_logged) < 4096:
        _logged.add(k)
        _log.warning("dashboard: files under %s are not served: %s", p, why)


def _norm(p: str) -> str:
    return os.path.normcase(os.path.realpath(p))


def _inside(p: str, area: str) -> bool:
    """p (normcased, real) is area or below it."""
    try:
        return os.path.commonpath([p, area]) == area
    except ValueError:                   # (another Windows drive)
        return False


def _is_link(p: str, st) -> bool:
    """A symbolic link, or a Windows directory junction (os.path.isjunction, Python 3.12; the reparse tag before)."""
    if stat.S_ISLNK(st.st_mode):
        return True
    isj = getattr(os.path, "isjunction", None)
    if isj is not None:
        return bool(isj(p))
    return getattr(st, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1) != -1


def _link_trust(p: str, owner) -> str:
    """'own' (this account or root made the link p), 'owner' (the account that owns the project folder made it: a
    group project another member set up), 'junction' (a Windows directory junction: its target's owner checked in
    _areas), '-' (another account's link: no area), '' (not a link). Without uids (Windows) a symbolic link is
    'own' (making one needs the right to)."""
    try:
        st = os.lstat(p)
    except OSError:
        return ""
    if not _is_link(p, st):
        return ""
    if not stat.S_ISLNK(st.st_mode):
        return "junction"
    if not hasattr(os, "getuid"):
        return "own"
    if st.st_uid in (os.getuid(), 0):
        return "own"
    return "owner" if owner is not None and st.st_uid == owner else "-"


def _owner_target(p: str, owner) -> bool:
    """The target of a link the project folder's owner made is that account's own, and not in this account's home
    folder: another member of a group project cannot open, through the dashboard, files only this account may read."""
    try:
        st = os.stat(p)
    except OSError:
        return False
    if st.st_uid != owner:
        return False
    home = _norm(os.path.expanduser("~"))
    return not _inside(_norm(p), home) or owner == os.getuid()


def _own_link(p: str) -> bool:
    """p is a link made by this account (or root)."""
    return _link_trust(p, None) == "own"


def _link_areas(root: str) -> list:
    """[(link, kind)] of the links at the top of the project, of data/ and of jobs/ that may make areas: symbolic
    links of this account or root ('own'), of the project folder's owner ('owner': its target must be that account's
    too, _owner_target) and junctions ('junction': checked in _areas)."""
    try:
        owner = os.stat(root).st_uid
    except OSError:
        owner = None
    out = []
    for d in (root, os.path.join(root, "data"), os.path.join(root, "jobs")):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            p = os.path.join(d, n)
            if n.startswith("."):
                continue
            t = _link_trust(p, owner)
            if t == "owner" and not _owner_target(p, owner):
                _note(root, p, "a link of the project folder's owner to a folder that account does not own")
            elif t in ("own", "owner", "junction"):
                out.append((p, t))
            elif t == "-":
                _note(root, p, "a link made by another account than this one or the project folder's owner")
    return out


def _paths_in(v, root: str = ""):
    """Paths among a job's settings (strings, lists, dicts): absolute ones (a glob pattern's folder part), and relative
    ones that name something from the project root (ImportMap link=True of ../maps/x.mrc)."""
    if isinstance(v, str):
        s = v.strip()
        if s and root and not os.path.isabs(s) and "\n" not in s and len(s) < 4096 and \
                os.path.exists(os.path.join(root, s)):
            yield os.path.join(root, s)
        elif s and os.path.isabs(s) and "\n" not in s:
            cut = min([i for i in (s.find(c) for c in "*?[") if i >= 0] or [len(s)])
            yield s[:cut] if cut < len(s) else s
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _paths_in(x, root)
    elif isinstance(v, dict):
        for x in v.values():
            yield from _paths_in(x, root)


def _import_areas(root: str) -> list:
    """The folders the catalog registered on import: movies, imported micrographs, finished (or running: Live) Import*
    jobs' settings' paths - a file's folder and, for a linked file, its target's."""
    import json
    import sqlite3
    db = os.path.join(root, "project.db")
    if not os.path.isfile(db):
        return []
    out = set()
    folder = "rtrim(path, replace(replace(path, '/', ''), '\\', ''))"      # (the path up to its last separator)
    try:
        from . import catalogdb
        c = catalogdb.connect(db, readonly=True)
    except Exception:                    # noqa: BLE001 - no catalog to read: no import areas
        return []
    try:
        imports = [(i, p) for i, p in c.execute("SELECT id, params FROM jobs WHERE type LIKE '%Import%' AND "
                                                "status IN ('finished', 'running')")]
        for _, params in imports:
            try:
                ps = json.loads(params or "{}")
            except ValueError:
                continue
            for p in _paths_in(ps, root):
                if os.path.isdir(p):
                    out.add(p)
                else:
                    out.add(os.path.dirname(p))
                    if os.path.islink(p):            # (ImportMap link=True of a link: the job's link reaches its target)
                        out.add(os.path.dirname(os.path.realpath(p)))
        out.update(r[0] for r in c.execute(f"SELECT DISTINCT {folder} FROM movies"))
        if imports:
            out.update(r[0] for r in c.execute(
                f"SELECT DISTINCT {folder} FROM micrographs WHERE job_id IN (SELECT value FROM json_each(?))",
                (json.dumps([i for i, _ in imports]),)))
    except sqlite3.Error:
        pass
    finally:
        c.close()
    return [p if os.path.isabs(p) else os.path.join(root, p) for p in out if p]   # (a relative catalog path: from the
    #                                                                                  project root, not the server's cwd)


def _never(outside: bool) -> list:
    """Never served, wherever a link points: the dashboard's password and logins (<config>/dashboard), the projects'
    session keys (users.keys_dir: CELERIS_SESSION_KEYS, else in CELERIS_CONFIG_DIR - which may be a folder inside a
    served project) and the password file given with --password-file / CELERIS_WEB_PASSWORD_FILE; outside the project
    (outside: an area's file) this account's whole Celeris folder too (Studio's own project lives inside it: its files
    are its project's)."""
    from . import users, webauth
    home = os.path.expanduser("~")
    default = os.path.join(home, ".config", "celeris")
    out = [os.path.join(webauth.config_dir(), "dashboard"), users.keys_dir(),
           os.path.join(default, "dashboard"), os.path.join(default, "session_keys")]
    pw = os.environ.get("CELERIS_WEB_PASSWORD_FILE") or ""
    if pw:                               # (the password given with --password-file, wherever it is kept)
        out.append(os.path.abspath(os.path.expanduser(pw)))
    if outside:                          # (this account's private folders, whatever links or imports point there)
        out += [webauth.config_dir(), default] + [os.path.join(home, *q) for q in PRIVATE_HOME]
    return [_norm(p) for p in out if p]


PRIVATE_HOME = ((".ssh",), (".gnupg",), (".config",), (".local", "share", "keyrings"), (".aws",), (".netrc",),
                (".git-credentials",), (".docker",), (".kube",))


def _areas(root: str, fresh_s: float = AREAS_TTL_S) -> list:
    """The project's areas outside its folder (resolved, normcased), kept AREAS_TTL_S (fresh_s: at most this old)."""
    import threading
    import time
    global _areas_lock
    if _areas_lock is None:
        _areas_lock = threading.Lock()
    key = _norm(root)
    now = time.monotonic()
    with _areas_lock:
        hit = _areas_cache.get(key)
    if hit is not None and now - hit[0] < min(fresh_s, AREAS_TTL_S):
        return hit[1]
    got, junctions = [], []
    never = _never(True)
    imports = [(p, "import") for p in _import_areas(root)]
    for p, kind in _link_areas(root) + imports:
        try:
            a = _norm(p)
        except (OSError, ValueError):
            continue
        if not a or os.path.dirname(a) == a or a in got:                   # (never a whole drive / the root folder)
            continue
        if _hidden(a) or any(_inside(a, n) for n in never):
            _note(root, p, f"its target {a} lies in a hidden or private folder")
            continue
        if kind == "junction":
            junctions.append((p, a))
            continue
        got.append(a)
    if junctions:                        # (a junction: into a folder the project registered, or one whose owner is
        registered = [x for x in got if any(_norm(q) == x for q, _ in imports)] + _scratch_roots(root)   # the project
        owner = _owner_sid(root)                                                                       # folder's)
        for p, a in junctions:
            ts = _owner_sid(a)
            mine = owner is None or ts in (None, owner) or (    # (owners Windows cannot tell: as before 0.4; a folder
                ts == ADMINS_SID and (owner == ADMINS_SID or _admin_member(owner)))   # an elevated prompt made)
            if any(_inside(a, r) for r in registered) or mine:
                if a not in got:
                    got.append(a)
            else:
                _note(root, p, f"a directory junction to {a}, a folder another account than the project folder's "
                               "owner owns, outside the folders this project registered (its imports, the scratch "
                               "folder)")
    with _areas_lock:
        _areas_cache[key] = (now, got)
        if len(_areas_cache) > 64:
            _areas_cache.pop(next(iter(_areas_cache)))
    return got


def _owner_sid(p: str) -> str | None:
    """The owner of a file or folder as a Windows SID string; None where it cannot be read (not Windows, no rights)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        adv = ctypes.windll.advapi32
        sid, sd = ctypes.c_void_p(), ctypes.c_void_p()
        if adv.GetNamedSecurityInfoW(wintypes.LPCWSTR(p), 1, 1, ctypes.byref(sid), None, None, None,
                                     ctypes.byref(sd)) != 0:                  # (SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION)
            return None
        try:
            s = wintypes.LPWSTR()
            if not adv.ConvertSidToStringSidW(sid, ctypes.byref(s)):
                return None
            out = s.value
            ctypes.windll.kernel32.LocalFree(s)
            return out
        finally:
            ctypes.windll.kernel32.LocalFree(sd)
    except Exception:                    # noqa: BLE001 - no owner to tell
        return None


ADMINS_SID = "S-1-5-32-544"             # BUILTIN\Administrators: the owner of what an elevated prompt makes


def _admin_member(sid: str) -> bool:
    """The account sid (a SID string) is a member of the local Administrators group (directly or through a group);
    False where Windows cannot tell."""
    if os.name != "nt" or not sid:
        return False
    try:
        import ctypes
        from ctypes import wintypes
        adv, net, k32 = ctypes.windll.advapi32, ctypes.windll.netapi32, ctypes.windll.kernel32

        def name_of(sid_str):
            psid = ctypes.c_void_p()
            if not adv.ConvertStringSidToSidW(wintypes.LPCWSTR(sid_str), ctypes.byref(psid)):
                return None
            try:
                n, d = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(256)
                nn, dn, use = wintypes.DWORD(256), wintypes.DWORD(256), wintypes.DWORD()
                if not adv.LookupAccountSidW(None, psid, n, ctypes.byref(nn), d, ctypes.byref(dn), ctypes.byref(use)):
                    return None
                return d.value, n.value
            finally:
                k32.LocalFree(psid)
        who, admins = name_of(sid), name_of(ADMINS_SID)
        if who is None or admins is None:
            return False
        buf, read, total = ctypes.c_void_p(), wintypes.DWORD(), wintypes.DWORD()
        acct = f"{who[0]}\\{who[1]}" if who[0] else who[1]
        if net.NetUserGetLocalGroups(None, wintypes.LPCWSTR(acct), 0, 1, ctypes.byref(buf), 0xFFFFFFFF,
                                     ctypes.byref(read), ctypes.byref(total)) != 0:    # (LG_INCLUDE_INDIRECT)
            return False
        try:
            names = ctypes.cast(buf, ctypes.POINTER(wintypes.LPWSTR))
            return any((names[i] or "").casefold() == admins[1].casefold() for i in range(read.value))
        finally:
            net.NetApiBufferFree(buf)
    except Exception:                    # noqa: BLE001 - Windows cannot tell
        return False


def _scratch_roots(root: str) -> list:
    try:
        from . import scratch
        d = scratch.config(root).dir
    except Exception:                    # noqa: BLE001 - no scratch setting to read
        return []
    return [_norm(d)] if d else []


def _hidden(p: str) -> bool:
    """A hidden file or folder anywhere in p (a path or a relative path)."""
    return any(x.startswith(".") and x not in (".", "..") for x in os.path.splitdrive(p)[1].replace("\\", "/").split("/"))


def _refuse_private(rel: str, shown: str):
    from fastapi import HTTPException
    if rel.split(os.sep)[0].startswith("."):     # (.celeris: the user list; the catalog's owner and repair records)
        raise HTTPException(404, shown)
    from . import access
    no = access.catalog_refusal(rel)             # (project.db and its backups: an editor's)
    if no:
        raise HTTPException(403, no)


def project_file(root: str, path: str, shown: str = "") -> tuple[str, str]:
    """(full, real) of a file a request names - path relative to the project root, or absolute - when the dashboard
    may serve it (the rules above), else HTTPException 404 (403: a catalog file the user may not read). full is the
    path as written (callers find the job and its data folder from it), real the resolved one (what to open)."""
    from fastapi import HTTPException
    shown = shown or str(path)
    from .access import viewer_file
    vf = viewer_file(path)                       # (a view-only server's own cache file, "@viewer/...": its requests only)
    if vf is not None:
        return vf, vf
    root = os.path.abspath(root)
    full = os.path.normpath(os.path.join(root, path))
    if not os.path.normcase(full).startswith(os.path.normcase(root) + os.sep):
        raise HTTPException(404, shown)
    _refuse_private(os.path.relpath(full, root), shown)
    real = os.path.realpath(full)
    _real_allowed(root, real, shown)
    return full, real


def _mac() -> bool:
    return sys.platform == "darwin"


def _fold(p: str) -> str:
    """macOS: p in Unicode NFC, case folded (its file systems are case-insensitive by default and store names in NFD,
    while F_GETPATH gives the spelling on disk and realpath the one typed); elsewhere p."""
    if not _mac():
        return p
    import unicodedata
    return unicodedata.normalize("NFC", p).casefold()


def _under(p: str, base: str) -> bool:
    """p is base or below it - on macOS also up to case and Unicode form (_fold)."""
    return _inside(p, base) or (_mac() and _inside(_fold(p), _fold(base)))


_roots: dict = {}                        # (root as given, its realpath now) -> that path in the spelling on disk


def _root_real(root: str) -> str:
    """The project root resolved once: realpath, on macOS in the spelling the disk holds (F_GETPATH of the opened
    folder), so a project opened as ~/documents/x serves the files that F_GETPATH names ~/Documents/x/... Kept by
    the root's resolved path now: a project folder that is a link moved to another disk while the dashboard serves it
    is resolved again."""
    rr = os.path.realpath(root)
    key = (root, rr)
    got = _roots.get(key)
    if got is not None:
        return got
    if _mac():
        try:
            fd = os.open(rr, os.O_RDONLY)
            try:
                rr = _fd_path(fd) or rr
            finally:
                os.close(fd)
        except OSError:
            pass
    if len(_roots) > 256:
        _roots.clear()
    _roots[key] = rr
    return rr


def _real_allowed(root: str, real: str, shown: str):
    """The resolved path real is the project's (inside the resolved root) or in one of its areas (the rules above),
    else HTTPException 404."""
    from fastapi import HTTPException
    rroot = _root_real(root)
    nreal, nroot = os.path.normcase(real), os.path.normcase(rroot)
    if _fold(nreal) != _fold(nroot) and _under(nreal, nroot):
        rel = os.path.relpath(real, rroot) if _inside(nreal, nroot) else os.path.relpath(_fold(nreal), _fold(nroot))
        _refuse_private(rel, shown)
        if any(_under(nreal, n) for n in _never(False)):
            raise HTTPException(404, shown)
        return
    if not _hidden(nreal) and not any(_under(nreal, n) for n in _never(True)):   # (no hidden folder anywhere on
        for fresh in (AREAS_TTL_S, AREAS_RECHECK_S):                              # the way: ~/.ssh, ~/.config)
            for a in _areas(root, fresh):
                if _under(nreal, a):
                    return
    raise HTTPException(404, shown)


def _fd_path(fd: int) -> str | None:
    """The path the open descriptor fd names now (Linux /proc, macOS F_GETPATH), None where it cannot be told."""
    proc = f"/proc/self/fd/{fd}"
    try:
        p = os.readlink(proc)
        return p[:-len(" (deleted)")] if p.endswith(" (deleted)") else p
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            import fcntl
            b = fcntl.fcntl(fd, 50, b"\0" * 1024)          # (F_GETPATH)
            return b.split(b"\0", 1)[0].decode()
        except (OSError, ValueError):
            pass
    return None


def check_open(root: str, fd: int, path: str, shown: str = ""):
    """What fd opened (path: the resolved path the check approved) may be served from the project root: its own path
    goes through the same rules again, else (no way to read it) it is the file path names (device and inode).
    HTTPException 404 otherwise - a folder on the way replaced by a link between the check and the open."""
    from fastapi import HTTPException
    shown = shown or os.path.basename(path)
    now = _fd_path(fd)
    if now is not None:
        from .access import viewer_file
        if viewer_file(now) is None:             # (a view-only server's own cache file: its requests only)
            _real_allowed(root, now, shown)
        return
    try:
        a, b = os.fstat(fd), os.stat(path)
    except OSError:
        raise HTTPException(404, shown) from None
    if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
        raise HTTPException(404, shown)


def open_checked(root: str, path: str, shown: str = ""):
    """A binary file object of a file the dashboard may serve (project_file), checked on its descriptor (check_open)."""
    _, real = project_file(root, path, shown)
    fh = open(real, "rb")
    try:
        check_open(root, fh.fileno(), real, shown)
    except BaseException:
        fh.close()
        raise
    return fh


class pinned:
    """with pinned(root, path) as p: read p (mrcfile, PIL, numpy) - the file the dashboard may serve (project_file),
    opened once and checked on its descriptor (check_open); p reads that descriptor (/proc/self/fd/N on Linux), else
    the resolved path, so the file read is the one checked. Map previews and other readers that take a path."""

    def __init__(self, root: str, path: str, shown: str = ""):
        self.root, self.path, self.shown = root, path, shown
        self.fd = None

    def __enter__(self) -> str:
        _, real = project_file(self.root, self.path, self.shown)
        self.fd = os.open(real, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            check_open(self.root, self.fd, real, self.shown)
        except BaseException:
            os.close(self.fd)
            self.fd = None
            raise
        via = f"/proc/self/fd/{self.fd}"
        return via if os.path.exists(via) and sys.platform.startswith("linux") else real

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        return False


def served(root: str, path: str) -> str:
    """The resolved path of a file a route made or found itself (a report, an export, a thumbnail) when it may be
    sent (project_file), else HTTPException 404."""
    return project_file(root, path)[1]


def servable(root: str, path: str) -> bool:
    """project_file's answer as True / False (a file to put into a bundle)."""
    try:
        project_file(root, path)
        return True
    except Exception:                    # noqa: BLE001 - HTTPException: not served
        return False
