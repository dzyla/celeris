# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard under a URL prefix: `celeris-web --base-url /rnode/HOST/PORT` (Open OnDemand's proxy, any reverse proxy
that serves the dashboard below a path instead of at the root of a host).

The pages and the server name their URLs from the root ("/api/project/job", "/web/dash.js", redirects to
"/project"). Instead of changing every page, `BasePath` (an ASGI layer around the whole app) makes them all relative to
the prefix:

- requests: a path that starts with the prefix loses it (Open OnDemand's /node/ proxy keeps the prefix, /rnode/ removes
  it: both work);
- text responses (HTML, JavaScript, CSS, JSON; plain or gzip - the dashboard's own files come gzipped, and are unzipped,
  rewritten and zipped again): every quoted or attribute URL that starts with one
  of the dashboard's top-level paths (ROOTS) gets the prefix: "/api/x" -> "/rnode/h/8765/api/x". In JSON, the prefix
  applies only to link fields so a project folder such as "/project/lab/run1" keeps its filesystem path;
- Location headers of redirects that start with "/" and Set-Cookie paths ("Path=/") get the prefix, so the session
  cookie belongs to this dashboard only (other apps share the proxy's host name).

Files, images, maps and streams (any other content type, or another encoding) pass through untouched and unbuffered.
A path a page builds from pieces ("/" + "api") would not be rewritten; the pages build every URL from literals that
start with these roots (tests/test_basepath.py checks the served pages). Without --base-url nothing of this runs.
"""
from __future__ import annotations

import gzip
import re

ROOTS = ("api", "web", "docs", "project", "studio", "login", "logout", "favicon.svg", "favicon.ico")
TEXT_TYPES = ("text/html", "text/javascript", "application/javascript", "text/css", "application/json")
_ROOTS = "|".join(re.escape(r) for r in ROOTS)
# a URL that starts a quoted string / attribute / url( ): the quote (or =, ( ) stays, the prefix goes in front of the /
_TEXT = re.compile(r"""(?P<q>["'`(=]\s*)/(?P<r>""" + _ROOTS + r""")(?=[/?#"'`)\s]|$)""")
# Consume whole JSON strings so a quoted field inside a message cannot be mistaken for a link.
_JSON_STRING_END = r'[^"\\]*(?:\\.[^"\\]*)*"'
_JSON = re.compile(r'(?P<q>"(?P<field>url|href|guide|guide_helical|ref)"\s*:\s*")/(?P<r>(?:' + _ROOTS
                   + r')(?=[/?#"])' + _JSON_STRING_END + r')|"' + _JSON_STRING_END)
_COOKIE_PATH = re.compile(rb"(?i)(;\s*path=)/(?=;|$)")


def normal(prefix: str | None) -> str:
    """'/rnode/h/8765' from ' rnode/h/8765/ ': one leading slash, none at the end; '' for none / '/'."""
    p = (prefix or "").strip().strip("/")
    if not p:
        return ""
    if "//" in p or "\\" in p or any(c in p for c in "?#\"'<> "):
        raise ValueError(f"--base-url {prefix!r}: a path such as /rnode/host/8765")
    return "/" + p


def rewrite_text(text: str, prefix: str, json: bool = False, *, learn: bool = False) -> str:
    if not json:
        return _TEXT.sub(lambda m: f"{m['q']}{prefix}/{m['r']}", text)

    def link(m):
        # Learn lessons use ref for a guide link. Other endpoints use ref for job and file references.
        if not m["r"] or (m["field"] == "ref" and not learn):
            return m[0]
        return f"{m['q']}{prefix}/{m['r']}"

    return _JSON.sub(link, text)


def rewrite_location(loc: str, prefix: str) -> str:
    if loc.startswith("/") and not loc.startswith("//") and not loc.startswith(prefix + "/") and loc != prefix:
        return prefix + loc
    return loc


class BasePath:
    """ASGI middleware: the app served below `prefix` (module docstring)."""

    def __init__(self, app, prefix: str):
        self.app = app
        self.prefix = normal(prefix)
        self.bprefix = self.prefix.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or not self.prefix:
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path == self.prefix or path.startswith(self.prefix + "/"):
            scope = dict(scope)
            scope["path"] = path[len(self.prefix):] or "/"
            raw = scope.get("raw_path")
            if raw and raw.startswith(self.bprefix):
                scope["raw_path"] = raw[len(self.bprefix):] or b"/"
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        start: dict = {}
        chunks: list[bytes] = []
        state = {"buffer": False}

        async def send_wrapped(message):
            if message["type"] == "http.response.start":
                headers = []
                ctype, encoded = "", False
                for k, v in message.get("headers", []):
                    lk = k.lower()
                    if lk == b"location":
                        v = rewrite_location(v.decode("latin-1"), self.prefix).encode("latin-1")
                    elif lk == b"set-cookie":
                        v = _COOKIE_PATH.sub(rb"\1" + self.bprefix + b"/", v)
                    elif lk == b"content-type":
                        ctype = v.decode("latin-1").lower()
                    elif lk == b"content-encoding" and v.strip().lower() not in (b"", b"identity"):
                        encoded = v.strip().lower()
                    headers.append((k, v))
                message = dict(message, headers=headers)
                if encoded in (False, b"gzip") and scope.get("method") != "HEAD" and \
                        ctype.split(";")[0].strip() in TEXT_TYPES:
                    state["buffer"] = True
                    state["gzip"] = encoded == b"gzip"
                    start.update(message)
                    return
                return await send(message)
            if message["type"] == "http.response.body" and state["buffer"]:
                chunks.append(message.get("body", b""))
                if message.get("more_body"):
                    return
                body = b"".join(chunks)
                if state.get("gzip"):                   # (the dashboard's own files are sent gzipped: webapp web_files)
                    try:
                        body = gzip.decompress(body)
                    except (OSError, EOFError):
                        state["gzip"] = False           # (not what it says: sent on as it came)
                        return await send_raw(body)
                ctype = next((v.decode("latin-1").lower() for k, v in start["headers"] if k.lower() == b"content-type"), "")
                charset = re.search(r"charset=([\w-]+)", ctype)
                enc = charset[1] if charset else "utf-8"
                try:
                    text = body.decode(enc)
                except (UnicodeDecodeError, LookupError):
                    text = None
                if text is not None:
                    body = rewrite_text(text, self.prefix, json="json" in ctype,
                                        learn=scope.get("path") == "/api/project/learn").encode(enc)
                if state.get("gzip"):
                    body = gzip.compress(body, 6, mtime=0)
                return await send_raw(body)
            return await send(message)

        async def send_raw(body: bytes):
            """The buffered answer's start with its new length, then its body."""
            headers = [(k, str(len(body)).encode() if k.lower() == b"content-length" else v) for k, v in start["headers"]]
            if not any(k.lower() == b"content-length" for k, _ in headers):
                headers.append((b"content-length", str(len(body)).encode()))
            await send(dict(start, headers=headers))
            await send({"type": "http.response.body", "body": body, "more_body": False})

        return await self.app(scope, receive, send_wrapped)
