# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's own files (web/*.js, *.css, *.json) kept in memory by (mtime, size) with an ETag and a gzip body,
and the page's references to them stamped with that ETag (/web/dash.js?v=<tag>): a stamped URL names one version
of the file, so the browser keeps it (immutable) and a reload asks nothing for it. The page itself is never cached
(no-store), so a changed file reaches the next load under a new stamp. Before, each reload revalidated ~120 scripts
(120 conditional requests, ~1.2 s at 50 ms round trips over 6 connections) before the job list was asked for."""
import gzip
import hashlib
import os
import re
import threading

WEB = os.path.join(os.path.dirname(__file__), "web")
KINDS = {".js": "text/javascript", ".css": "text/css", ".json": "application/json"}
_files: dict = {}                   # name -> ((mtime_ns, ctime_ns, inode), size, etag, body, gzipped body)
_lock = threading.Lock()
# The 3D map viewer's script: one script in these files, loaded in this order (web/volume.js, the last one, describes
# them). Every page that shows the viewer lists them all, in this order, before the scripts that use it
# (tests/test_volume_parts.py); a program that puts the viewer on a page of its own takes the list from here.
VOLUME_JS = ("volsettings.js", "volshaders.js", "volpost.js", "voltracelib.js", "voltrace.js", "volviewtrace.js",
             "volviewocc.js", "volviewmesh.js", "volviewdraw.js", "volviewapi.js", "volume.js")


# The map + model view's script (web/modelview.js, the last file, describes them), in several files the same way:
# after the viewer's files and modelgeom.js (tests/test_script_parts.py).
MODELVIEW_JS = ("mvshaders.js", "mvtraceglsl.js", "mvviewmap.js", "mvviewframe.js", "mvviewtrace.js", "mvviewpick.js",
                "modelview.js")
# The Studio scene's script (web/studioscene.js, the last file, describes them): after modelview's files.
STUDIOSCENE_JS = ("ssbase.js", "ssviewsel.js", "ssviewcolour.js", "ssviewload.js", "ssviewlook.js", "ssviewdraw.js",
                  "studioscene.js")
# The Studio page's script (web/studio.js, the last file, describes them): each file before it holds one function
# with a section of the script, which studio.js runs in this order (the page still starts as one script).
STUDIO_JS = ("stpstate.js", "stpopen.js", "stpobjects.js", "stpmaps.js", "stpgraphics.js", "stpselect.js", "stpannot.js",
             "stplights.js", "stpexport.js", "stpcommand.js", "stpmovie.js", "studio.js")
# every script that is several files: its name (its last file) -> its files, in loading order
SPLIT_JS = {"volume.js": VOLUME_JS, "modelview.js": MODELVIEW_JS, "studioscene.js": STUDIOSCENE_JS,
            "studio.js": STUDIO_JS}


def script_files(name: str) -> tuple:
    """The files of the script `name` in loading order (a script in one file: itself)."""
    return SPLIT_JS.get(name, (name,))


def script_source(name: str) -> str:
    """The script `name` as one text: its files one after the other, as a page loads them."""
    out = []
    for part in script_files(name):
        with open(os.path.join(WEB, part), encoding="utf-8") as fh:
            out.append(fh.read())
    return "\n".join(out)


def volume_source() -> str:
    """The 3D map viewer's script as one text: its files (VOLUME_JS) one after the other, as a page loads them."""
    return script_source("volume.js")


def entry(name: str):
    """((mtime_ns, ctime_ns, inode), size, etag, body, gzip body) of web/<name>, or None (no such file, or not a kind served)."""
    name = os.path.basename(name)
    if os.path.splitext(name)[1] not in KINDS:
        return None
    path = os.path.join(WEB, name)
    try:
        st = os.stat(path)
    except OSError:
        return None
    ent = _files.get(name)
    sig = (st.st_mtime_ns, st.st_ctime_ns, st.st_ino)       # (a copy keeping the time still changes ctime and inode)
    if ent is None or ent[0] != sig or ent[1] != st.st_size:
        with open(path, "rb") as fh:
            body = fh.read()
        ent = (sig, st.st_size, '"' + hashlib.sha1(body).hexdigest()[:20] + '"', body,
               gzip.compress(body, 6, mtime=0))
        with _lock:
            _files[name] = ent
    return ent


def stamp(name: str) -> str:
    """The version stamp of web/<name> for its URL (?v=), '' when it is not a file served."""
    ent = entry(name)
    return ent[2].strip('"') if ent else ""


_REF = re.compile(r'((?:src|href)=")/web/([A-Za-z0-9_.-]+\.(?:js|css|json))(")')


def stamped(html: str) -> str:
    """The page's /web/ references with their files' stamps (a file not found keeps its plain URL)."""
    def one(m):
        v = stamp(m.group(2))
        return f"{m.group(1)}/web/{m.group(2)}{'?v=' + v if v else ''}{m.group(3)}"
    return _REF.sub(one, html)


# ------------------------------------------------------------------------------- negotiation, shared by every answer
def takes_gzip(accept_encoding) -> bool:
    """Accept-Encoding takes gzip: gzip / x-gzip, else *, with q > 0 (RFC 9110 12.5.3; names in any case). A client
    that says gzip;q=0 gets the plain body."""
    if isinstance(accept_encoding, bytes):
        accept_encoding = accept_encoding.decode("latin-1")
    gz = star = None
    for part in (accept_encoding or "").split(","):
        name, *params = part.split(";")
        name, q = name.strip().lower(), 1.0
        for p in params:
            p = p.strip().lower()
            if p.startswith("q="):
                try:
                    q = float(p[2:])
                except ValueError:
                    q = 0.0
        if name in ("gzip", "x-gzip"):
            gz = max(q, gz if gz is not None else q)
        elif name == "*":
            star = q
    return (gz > 0) if gz is not None else bool(star is not None and star > 0)


def etag_matches(if_none_match, tag) -> bool:
    """If-None-Match names this answer's tag: compared weakly (a W/ prefix matches, RFC 9110 13.1.2), * matches
    anything; one tag per encoding (a cache holding one encoding's bytes is never told they are the other's: a route
    passes the tag of the representation it sends, answer_tag)."""
    if isinstance(if_none_match, bytes):
        if_none_match = if_none_match.decode("latin-1")
    if not tag or not if_none_match:
        return False
    tags = [t.strip() for t in if_none_match.split(",") if t.strip()]
    if "*" in tags:
        return True
    tags = [t[2:] if t.startswith("W/") else t for t in tags]
    return tag in tags


# ---------------------------------------------------------------------------------------------- JSON answers compressed
JSON_GZIP_MIN = 2048
JSON_GZIP_MAX = 16 << 20             # a larger JSON answer goes out as it is
JSON_GZIP_THREAD = 1 << 20          # above this, compressed in a worker thread (a 1 MB answer: ~5 ms at level 1)


def answer_tag(tag: str, size: int, accept_encoding) -> str:
    """The ETag of the representation a JSON answer of this many bytes goes out as: JsonGzip compresses it (tag + "-gz")
    for a client taking gzip when JSON_GZIP_MIN <= size <= JSON_GZIP_MAX, else the tag itself. A route answering 304
    compares If-None-Match with this and sends it (one tag per encoding)."""
    if tag and tag.endswith('"') and takes_gzip(accept_encoding) and JSON_GZIP_MIN <= size <= JSON_GZIP_MAX:
        return tag[:-1] + '-gz"'
    return tag


class JsonGzip:
    """ASGI: an application/json answer of at least JSON_GZIP_MIN bytes, sent in one piece and not encoded already, goes
    gzip-compressed (level 1, 0.4-5 ms) to a client that takes it. Model editing's answers were all sent raw: an
    editor's opening 3.8 MB of JSON (0.7 MB compressed), each accept or undo 0.6 MB (0.06 MB). An answer of a stated
    Content-Length up to JSON_GZIP_MAX is collected first: the dashboard's check layer inside this one (a
    BaseHTTPMiddleware) hands every answer on in several body messages, and taking only one-message answers compressed
    none of them. Answers without a length (streamed), larger ones and every other type go out as they are. An ETag
    gets "-gz" (one per representation)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not any(k == b"accept-encoding" and takes_gzip(v) for k, v in scope.get("headers") or ()):
            return await self.app(scope, receive, send)
        held = {}

        async def wrapped(msg):
            t = msg["type"]
            if t == "http.response.start":
                hdr = {k.lower(): v for k, v in msg.get("headers") or ()}
                try:
                    size = int(hdr.get(b"content-length", b""))
                except ValueError:
                    size = -1
                if (msg.get("status") == 200 and hdr.get(b"content-type", b"").startswith(b"application/json")
                        and b"content-encoding" not in hdr and JSON_GZIP_MIN <= size <= JSON_GZIP_MAX):
                    held["start"], held["parts"] = msg, []
                    return
                return await send(msg)
            if t == "http.response.body" and "start" in held:
                held["parts"].append(msg.get("body", b""))
                if msg.get("more_body", False):
                    return                           # (the rest of a stated length: collected)
                start, body = held.pop("start"), b"".join(held.pop("parts"))
                if len(body) < JSON_GZIP_MIN:
                    await send(start)
                    return await send(dict(msg, body=body))
                import gzip
                if len(body) > JSON_GZIP_THREAD:         # (a large answer: compressed off the event loop)
                    import asyncio
                    z = await asyncio.to_thread(gzip.compress, body, 1, mtime=0)
                else:
                    z = gzip.compress(body, 1, mtime=0)
                headers, vary = [], []
                for k, v in start.get("headers") or ():
                    lk = k.lower()
                    if lk == b"content-length":
                        continue
                    if lk == b"etag" and v.endswith(b'"'):
                        v = v[:-1] + b'-gz"'
                    if lk == b"vary":                    # (kept, Accept-Encoding added once)
                        vary += [x.strip() for x in v.split(b",") if x.strip()]
                        continue
                    headers.append((k, v))
                if not any(x.lower() == b"accept-encoding" for x in vary):
                    vary.append(b"Accept-Encoding")
                headers += [(b"content-encoding", b"gzip"), (b"content-length", str(len(z)).encode()),
                            (b"vary", b", ".join(vary))]
                await send(dict(start, headers=headers))
                return await send(dict(msg, body=z))
            return await send(msg)

        await self.app(scope, receive, wrapped)
