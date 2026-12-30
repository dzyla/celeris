# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: what a request must pass - the Host header, same-origin changes, a trusted proxy's scheme, the peer's
account on a loopback connection, the password and the login pages (add_login), the name behind a change (login_name).
Moved from webapp.py.
"""
from __future__ import annotations

import contextlib
import logging
import os
import time

__all__ = ('DOCUMENT_TYPES', 'NAME_COOKIE', 'PEER_TTL_S', 'SCRIPT_HEADER_PREFIX', 'SIDE_EFFECT_GETS',
           'TRUSTED_PROXY_ENV', '_BEHIND_PROXY', '_PEER', '_PROXY_HINTED', '_bad_request', '_proc_hex',
           '_request_scheme', '_same_origin', '_sign_name', 'add_login', 'change_allowed', 'guard_write_branch',
           'host_allowed', 'login_name', 'origin_matches', 'peer_uid', 'proxy_scheme_hint', 'request_is_https',
           'trusted_proxy', 'web_password')


DOCUMENT_TYPES = ("text/html", "image/svg+xml", "application/xhtml+xml", "text/xml", "application/xml")


def host_allowed(host: str) -> bool:
    """A Host header a DNS-rebinding page cannot send: an IP address, localhost (or *.localhost), this machine's
    hostname / FQDN, or a name listed in CELERIS_ALLOWED_HOSTS (comma-separated; '*' allows any)."""
    import ipaddress
    import socket
    h = (host or "").strip().lower()
    if h.startswith("["):                            # [::1]:8765
        h = h[1:h.find("]")] if "]" in h else h[1:]
    elif h.count(":") == 1:
        h = h.rsplit(":", 1)[0]
    if not h:
        return False
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        pass
    # "testserver": Starlette's TestClient (a single-label name: not a domain an attacker can point anywhere)
    if h in ("localhost", "testserver") or h.endswith(".localhost"):
        return True
    extra = {x.strip().lower() for x in os.environ.get("CELERIS_ALLOWED_HOSTS", "").split(",") if x.strip()}
    if "*" in extra or h in extra:
        return True
    try:
        names = {n for n in (socket.gethostname().lower(), socket.getfqdn().lower()) if n}
    except OSError:
        names = set()
    if h in names:
        return True
    return h.endswith(".local") and h[:-len(".local")] in {n.split(".")[0] for n in names}      # mDNS: name.local


# GETs that write into the project or run a computation (downloads made on request): refused when another site's page
# asks (same_site_only), and when nothing names this dashboard (over plain http a browser sends no Sec-Fetch-Site and a
# page can withhold its Referer): the dashboard's own links send a same-origin Referer, a bookmark or a typed address
# Sec-Fetch-Site: none (https, localhost), scripts their X-Celeris-* header
SIDE_EFFECT_GETS = frozenset({"/api/project/jobreport", "/api/project/report/download", "/api/studio/home",
                              "/api/project/starred/images.zip", "/api/project/ctflandscape.csv",
                              "/api/project/flow",                    # (writes report/flow_NNN.png / .svg)
                              "/api/project/projections/atlas",       # (writes the atlas page it lacks)
                              "/api/project/latent/volume"})          # (writes the map at z into data/NNN/latent/)


def guard_write_branch(req, what: str):
    """A GET about to write into the project (a result not made yet; reading one made already needs neither): refused
    in a view-only server (409, access.refuse_in_viewer) and when it names no page of this dashboard (403: as
    SIDE_EFFECT_GETS, applied where the request writes)."""
    from fastapi import HTTPException
    from . import access
    access.refuse_in_viewer(what)
    scheme = getattr(req.url, "scheme", "") or "http"
    if not (req.headers.get("sec-fetch-site") == "none" or change_allowed(req.headers, scheme)):
        raise HTTPException(403, f"{what}: " + (proxy_scheme_hint(req.headers, scheme) or
                                                "a request from another site, or one that names no page of this "
                                                "dashboard (neither Origin nor Referer)"))


# Changes from a script carry a header of the dashboard's own (X-Celeris-Password / -User / -Update / -Client, or any other
# X-Celeris-*): a browser sends such a header to another site only after a CORS preflight, which this server never
# grants, so a page of another site cannot make a request that carries one
SCRIPT_HEADER_PREFIX = "x-celeris-"
TRUSTED_PROXY_ENV = "CELERIS_TRUSTED_PROXY"
_BEHIND_PROXY = [False]                  # main: --base-url (a reverse proxy forwards a path to this dashboard)


def trusted_proxy() -> bool:
    """X-Forwarded-Host names this dashboard: a reverse proxy in front of it says so (CELERIS_TRUSTED_PROXY=1, or
    --base-url, which is served only through one). Without one the header is a client's word and not used."""
    return _BEHIND_PROXY[0] or (os.environ.get(TRUSTED_PROXY_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def _request_scheme(headers, scheme: str, trust: bool):
    """The scheme the browser used: X-Forwarded-Proto when given (a TLS proxy in front, as request_is_https and the
    reverse-proxy note of docs/guide-shared.md), TLS of its own, else plain http; None when unknown (a trusted proxy
    that does not say: its outside may be https)."""
    xfp = (headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    if xfp in ("http", "https"):
        return xfp
    if scheme == "https":
        return "https"
    return None if trust else (scheme or "http")


def _same_origin(url: str, headers, scheme: str = "", trust_proxy: bool | None = None) -> bool:
    """url (an Origin or a Referer) is this dashboard: the same scheme and host:port as the request (its Host, or the
    X-Forwarded-Host of a trusted proxy)."""
    from urllib.parse import urlsplit

    def norm(netloc, sch):
        n = (netloc or "").strip().lower().rsplit("@", 1)[-1]
        for port, s_ in ((":80", "http"), (":443", "https")):
            if n.endswith(port) and sch == s_:
                n = n[:-len(port)]
        return n
    try:
        u = urlsplit(url)
    except ValueError:
        return False
    if u.scheme not in ("http", "https") or not u.netloc:
        return False
    trust = trusted_proxy() if trust_proxy is None else bool(trust_proxy)
    want_scheme = _request_scheme(headers, scheme, trust)
    if want_scheme and u.scheme != want_scheme:
        return False
    want = norm(u.netloc, u.scheme)
    hosts = [headers.get("host") or ""]
    if trust:
        hosts += [x.strip() for x in (headers.get("x-forwarded-host") or "").split(",")]
    return bool(want) and any(h and want == norm(h, u.scheme) for h in hosts)


_PROXY_HINTED: set = set()


def proxy_scheme_hint(headers, scheme: str = "") -> str:
    """When a refused change came from this dashboard's own page through a TLS proxy that does not say so - its Origin
    (else Referer) names this host with https while the request arrived over http without X-Forwarded-Proto -, the
    words that say what is missing (logged once per host); "" otherwise."""
    from urllib.parse import urlsplit
    if (headers.get("x-forwarded-proto") or "").strip() or scheme == "https":
        return ""
    src = (headers.get("origin") or headers.get("referer") or "").strip()
    try:
        u = urlsplit(src)
    except ValueError:
        return ""
    if u.scheme != "https" or not u.netloc:
        return ""
    fixed = dict(headers, **{"x-forwarded-proto": "https"})
    if not _same_origin(src, fixed, "https") or not change_allowed(fixed, "https"):   # (a request that the proxy's
        return ""                                                                   # header would not let through:
    #                                                                                 the plain refusal)
    text = ("this page is https but the dashboard received the request over http: the TLS proxy in front must send "
            "X-Forwarded-Proto (or start the dashboard with --base-url / CELERIS_TRUSTED_PROXY=1)")
    if u.netloc not in _PROXY_HINTED and len(_PROXY_HINTED) < 64:
        _PROXY_HINTED.add(u.netloc)
        logging.getLogger("celeris.webapp").warning("dashboard: changes from %s refused - %s", u.netloc, text)
    return text


def origin_matches(headers, scheme: str = "", trust_proxy: bool | None = None) -> bool:
    """A request's Origin header, when it has one, names this dashboard (_same_origin: scheme, host and port; the
    X-Forwarded-Host of a trusted proxy only). No Origin: True here (a GET's navigation sends none); a change also needs
    change_allowed. Sec-Fetch-Site alone missed pages of the same site: browsers send it only to https and localhost,
    so a page on another port of the same host - or any http server of the same domain - could POST with the
    SameSite=Lax session cookie."""
    o = (headers.get("origin") or "").strip()
    if not o:
        return True
    if o == "null":                                   # sandboxed frames, file: pages, some redirects
        return False
    return _same_origin(o, headers, scheme, trust_proxy)


def change_allowed(headers, scheme: str = "", trust_proxy: bool | None = None) -> bool:
    """A change (POST, PUT, PATCH, DELETE) may go on: never one Sec-Fetch-Site marks as another site's; with an Origin,
    that Origin is this dashboard; without one, a Referer of this dashboard, a browser's Sec-Fetch-Site: same-origin,
    or a header of the dashboard's own (SCRIPT_HEADER_PREFIX: the Python API's, the CLI's and scripts'
    webauth.client_headers(), the pages' X-Celeris-Project). A browser POST with neither Origin nor Referer passed
    before (old browsers, privacy add-ons that strip both)."""
    if headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        return False
    o = (headers.get("origin") or "").strip()
    if o:
        return o != "null" and _same_origin(o, headers, scheme, trust_proxy)
    ref = (headers.get("referer") or "").strip()
    if ref:
        return _same_origin(ref, headers, scheme, trust_proxy)
    if headers.get("sec-fetch-site") == "same-origin":
        return True
    return any(str(k).lower().startswith(SCRIPT_HEADER_PREFIX) and str(v).strip() for k, v in headers.items())


_PEER: dict = {}                 # (client, port, server, port) -> (time, uid): one look per connection and second
PEER_TTL_S = 1.0


def _proc_hex(ip: str, v6: bool) -> str:
    """An address as /proc/net/tcp(6) writes it: each 32-bit word in the host's byte order, in hex."""
    import socket
    import struct
    if not v6:
        return "%08X" % struct.unpack("=I", socket.inet_aton(ip))[0]
    if ":" not in ip:
        ip = "::ffff:" + ip                            # (an IPv4 client of a dual-stack socket)
    return "".join("%08X" % w for w in struct.unpack("=4I", socket.inet_pton(socket.AF_INET6, ip)))


def peer_uid(client: str, cport: int, server: str, sport: int, tables=("/proc/net/tcp", "/proc/net/tcp6")):
    """The OS account (uid) owning the client end of a TCP connection made on this machine, from /proc/net/tcp(6);
    None when it is not found (not Linux, another network namespace, the connection gone)."""
    if os.name != "posix" or not client:
        return None
    key = (client, int(cport or 0), server, int(sport or 0))
    hit = _PEER.get(key)
    if hit is not None and time.monotonic() - hit[0] < PEER_TTL_S:
        return hit[1]
    uid = None
    for path in tables:
        v6 = path.endswith("6")
        try:
            want_l = f"{_proc_hex(client.split('%')[0], v6)}:{int(cport):04X}"
            want_r = f"{_proc_hex(server.split('%')[0], v6)}:{int(sport):04X}" if server else None
        except (OSError, ValueError):
            continue
        try:
            with open(path, encoding="ascii", errors="replace") as fh:
                next(fh, None)
                for line in fh:
                    f = line.split()
                    if len(f) > 7 and f[1] == want_l and (want_r is None or f[2] == want_r):
                        uid = int(f[7])
                        break
        except OSError:
            continue
        if uid is not None:
            break
    if len(_PEER) > 512:
        _PEER.clear()
    _PEER[key] = (time.monotonic(), uid)
    return uid


def web_password(workdir) -> str:
    """The explicit dashboard password: CELERIS_WEB_PASSWORD, else the first line of CELERIS_WEB_PASSWORD_FILE; empty:
    none given (a dashboard then uses this account's generated one, webauth.resolve; other front ends - signing in the
    CLI - read only this)."""
    from .webauth import explicit
    return explicit()


def request_is_https(req) -> bool:
    """Served over https: TLS of its own (--ssl-certfile) or a reverse proxy that says so (X-Forwarded-Proto). A client
    that claims https over plain http only gets a cookie its browser will not send back."""
    if getattr(req.url, "scheme", "") == "https":
        return True
    return (req.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower() == "https"


def add_login(app, workdir, password: str, root_of=None, port: int | None = None, kind: str = "explicit",
              on_login=None):
    """The logins. With a dashboard password: every page and API call needs a session cookie, given by /login for the
    password (or a login link, webauth.py) - a random session id the server keeps (webauth.Sessions: per host and port
    in the user's config folder when the port is known, else in the workdir): sessions outlive a restart, Logout ends
    the one it is sent with, a changed password ends them all, an unused one ends after two weeks. Cookies of before
    (an HMAC of the password with the workdir's .web_key) are taken for webauth.LEGACY_S after the first start of this
    code and exchanged for a session. The cookie is Secure when served over https. Scripts can send the password in an
    X-Celeris-Password header instead. port: in the cookie's name (cookies ignore ports: two dashboards on localhost
    would take each other's). kind explicit / generated: the login page says where a generated password is. A project
    with users (users.py) has logins of its own (root_of(request): the project a request is about): its users'
    sessions pass this check and access.Access applies their rights; the shared password alone does not open such a
    project. /login and /logout are always there (without a password and users, /login goes to the page)."""
    import asyncio
    import hashlib
    import hmac
    import secrets
    import urllib.parse

    from fastapi import Request
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

    from . import access, users, webauth
    from .users_api import login_page

    kf = os.path.join(workdir, ".web_key")
    if password and not os.path.isfile(kf):
        fd = os.open(kf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(secrets.token_hex(32))
    if password:
        with open(kf, encoding="utf-8") as fh:
            key = fh.read().strip().encode()
    else:                                         # (no shared password: no typed name to sign, nothing kept on disk)
        key = secrets.token_hex(32).encode()
    legacy_token = hmac.new(key, password.encode(), hashlib.sha256).hexdigest() if password else ""
    legacy_cookie = "celeris_session"
    cookie = f"celeris_session_{int(port)}" if port else legacy_cookie
    sessions = None
    if password:
        try:
            spath = webauth.session_path(port) if port else os.path.join(workdir, ".web_sessions.json")
        except OSError as e:                      # (a config folder that is not this account's: logins in memory only)
            print(f"WARNING: {e}: the dashboard's logins end when it restarts", flush=True)
            spath = None
        sessions = webauth.Sessions(spath, password, legacy=(kind == "explicit"))
    hint = ("The password was printed where this dashboard was started; <code>celeris web --show-password</code> "
            "prints it again, with a login link." if kind == "generated" else "")
    wrong = asyncio.Lock()

    async def slow():
        """A wrong password costs a second, one at a time: guesses sent side by side wait for each other."""
        async with wrong:
            await asyncio.sleep(1.0)

    def project_root(req):
        try:
            r = root_of(req) if root_of else None
        except Exception:                       # noqa: BLE001 - no project: the shared password's rules
            r = None
        return r if r and users.has_users(r) else None

    def how(req) -> str:
        """session / legacy (a cookie of before, still taken) / header / users / "" (not logged in)."""
        if not password:
            return "open"
        if sessions.valid(req.cookies.get(cookie, "")):
            return "session"
        h = req.headers.get("x-celeris-password", "")
        if h and not req.headers.get("x-celeris-user") and hmac.compare_digest(h.encode(), password.encode()):
            return "header"
        old = req.cookies.get(legacy_cookie, "")
        if old and sessions.legacy_open() and hmac.compare_digest(old.encode("utf-8", "replace"), legacy_token.encode()):
            return "legacy"
        r = project_root(req)                   # a session of the request's project's own users
        if r and access.session_user(r, {k.lower(): v for k, v in req.headers.items()},
                                       client=req.client.host if req.client else "")[0] is not None:
            return "users"
        return ""

    def set_session(r, req, tok):
        r.set_cookie(cookie, tok, max_age=webauth.SESSION_MAX_S, httponly=True, samesite="lax",
                     secure=request_is_https(req))
        if legacy_cookie != cookie:
            r.delete_cookie(legacy_cookie)

    def page(nxt="/project", err="", req=None):
        r = project_root(req) if req is not None else None
        return HTMLResponse(login_page(users.state(r)["project"] if r else "", nxt, err, users_on=bool(r),
                                       shared=bool(password), hint=hint, root=r or ""))

    def safe_next(nxt):
        return nxt if nxt.startswith("/") and not nxt.startswith("//") and "\\" not in nxt else "/project"

    if password:
        @app.middleware("http")
        async def guard(req, call_next):
            if req.url.path in ("/login", "/logout", "/favicon.svg", "/favicon.ico", "/api/ping"):
                return await call_next(req)
            w = how(req)
            if w == "legacy":                   # a cookie of before: this request goes on, with a session of its own
                resp = await call_next(req)
                set_session(resp, req, sessions.new())
                return resp
            if w:
                return await call_next(req)
            if req.headers.get("x-celeris-password"):
                await slow()
            if req.method == "GET" and "text/html" in req.headers.get("accept", ""):
                return RedirectResponse("/login?next=" + urllib.parse.quote(req.url.path + (f"?{req.url.query}" if req.url.query else "")), 303)
            return JSONResponse({"detail": "login required"}, 401)

    async def login_form(req, next: str = "/project", token: str = ""):
        if not password and not project_root(req):
            return RedirectResponse(safe_next(next), 303)
        if token and password:                  # a login link (webauth.py): good once, then a session cookie
            if sessions.use_link(password, token):
                r = RedirectResponse(safe_next(next), 303)
                set_session(r, req, sessions.new())
                return r
            await slow()
            return page(safe_next(next), "This login link was used already or has expired: type the password.", req)
        return page(next, req=req)
    login_form.__annotations__ = {"req": Request, "next": str, "token": str}
    app.get("/login")(login_form)

    async def login(req):
        form = urllib.parse.parse_qs((await req.body()).decode(errors="replace"))
        pw = (form.get("password") or [""])[0]
        nxt = safe_next((form.get("next") or ["/project"])[0])     # (/\\host is //host to a browser)
        root = project_root(req)
        if root:                                # the project's own users
            name = (form.get("user") or [""])[0]
            u = await asyncio.get_running_loop().run_in_executor(None, users.authenticate, root, name, pw,
                                                                 req.client.host if req.client else "")
            if u is None:
                await slow()
                return page(nxt, "Wrong name or password (or this user is disabled).", req)
            if nxt.split("#")[0] == "/project":     # (a dashboard serves several projects: the page shows this one -
                nxt = "/project?project=" + urllib.parse.quote(root, safe="") + nxt[len("/project"):]   # dash.js)
            r = RedirectResponse(nxt, 303)
            r.set_cookie(users.cookie_name(root), users.make_token(root, u), max_age=users.SESSION_DAYS * 86400,
                         httponly=True, samesite="lax", secure=request_is_https(req))
            users.note_login(root, u, req.client.host if req.client else None)
            if on_login is not None:              # (a login typed for this project: the dashboard serves it now, by the
                try:                              # same rules as an open - webapp _auto_open)
                    await asyncio.get_running_loop().run_in_executor(None, on_login, root, req.scope, u)
                except Exception:                 # noqa: BLE001 - the page then says it is not open
                    pass
            return r
        if not password:
            return RedirectResponse(nxt, 303)
        if not hmac.compare_digest(pw.encode(), password.encode()):
            await slow()
            return page(nxt, "Wrong password.", req)
        r = RedirectResponse(nxt, 303)
        set_session(r, req, sessions.new())
        who = " ".join((form.get("name") or [""])[0].split())[:80]
        if who:                                   # the name this session acts under (the audit trail's login): signed
            r.set_cookie(NAME_COOKIE, _sign_name(key, who), max_age=webauth.SESSION_MAX_S, httponly=True,
                         samesite="lax", secure=request_is_https(req))
        else:
            r.delete_cookie(NAME_COOKIE)
        return r
    login.__annotations__ = {"req": Request}      # the module's postponed annotations cannot see this import
    app.post("/login")(login)

    def logout(req):
        r = RedirectResponse("/login", 303)
        if sessions is not None:                  # the session ends here, not only in this browser
            sessions.drop(req.cookies.get(cookie, ""))
            old = req.cookies.get(legacy_cookie, "")
            if old and hmac.compare_digest(old.encode("utf-8", "replace"), legacy_token.encode()):
                sessions.end_legacy()             # (every cookie of before is the same value: none is taken any more)
        r.delete_cookie(cookie)
        if legacy_cookie != cookie:
            r.delete_cookie(legacy_cookie)
        r.delete_cookie(NAME_COOKIE)
        root = project_root(req)
        if root:                                  # a project user's session ends here too, not only in this browser:
            tok = req.cookies.get(users.cookie_name(root), "")    # the cookie is a signed token no server record
            u = users.read_token(root, tok)[0] if tok else None   # holds, so a copy of it worked for 30 days after
            if u is not None:                                     # Logout (users.end_sessions)
                try:
                    users.end_sessions(root, u)
                except OSError as e:
                    print(f"WARNING: the logout of {u.get('name')} could not be recorded ({e}): the session cookie "
                          "stays valid elsewhere until its password changes", flush=True)
            r.delete_cookie(users.cookie_name(root))
        return r
    logout.__annotations__ = {"req": Request}

    def logout_page(req):
        """GET /logout ends nothing (a link or an image of another site would log the browser out): a page whose
        button posts the logout - the dashboard's own Log out buttons post it themselves."""
        import html as _html
        q = f"?{req.url.query}" if req.url.query else ""
        return HTMLResponse('<!doctype html><meta charset="utf-8"><title>Log out - Celeris</title>'
                            '<body style="font-family:sans-serif;margin:3em">'
                            f'<form method="post" action="/logout{_html.escape(q, quote=True)}">'
                            '<button type="submit">Log out of the Celeris dashboard</button></form>',
                            headers={"Cache-Control": "no-store"})
    logout_page.__annotations__ = {"req": Request}
    app.get("/logout")(logout_page)
    app.post("/logout")(logout)
    app.state.name_key = key
    app.state.sessions = sessions
    app.state.session_cookie = cookie
    app.state.login_how = how                 # (the account-wide routes: whether the request holds the dashboard's own login)


NAME_COOKIE = "celeris_name"


def _sign_name(key: bytes, name: str) -> str:
    """name.<HMAC>: the login name of a session, signed with the dashboard's key (a page cannot make one up; anyone
    with the shared password can still type any name at the login - it is the name they gave, not an identity)."""
    import hashlib
    import hmac
    import urllib.parse
    q = urllib.parse.quote(name, safe="")
    return f"{q}.{hmac.new(key, q.encode(), hashlib.sha256).hexdigest()[:32]}"


def login_name(req) -> str:
    """The session's login name (NAME_COOKIE, checked against the dashboard's key), or ""."""
    import hashlib
    import hmac
    import urllib.parse
    key = getattr(getattr(req.app, "state", None), "name_key", None)
    v = req.cookies.get(NAME_COOKIE, "")
    if not key or "." not in v:
        return ""
    q, mac = v.rsplit(".", 1)
    if not hmac.compare_digest(mac.encode(), hmac.new(key, q.encode(), hashlib.sha256).hexdigest()[:32].encode()):
        return ""
    return urllib.parse.unquote(q)


@contextlib.contextmanager
def _bad_request(*errors):
    """In a request handler: these errors (a bad job reference, settings, ...) become a 400 with their message."""
    from fastapi import HTTPException
    try:
        yield
    except errors as e:
        from .cluster import NeedsAck
        if isinstance(e, NeedsAck):                    # (the page shows the warning and asks; a confirmed request
            from .access import ACK_HEADER             # carries the acknowledgement in this header)
            raise HTTPException(409, str(e), headers={"X-Celeris-Needs-Ack": e.what, "X-Celeris-Ack-Header": ACK_HEADER})
        from .errorhelp import request_text
        raise HTTPException(400, request_text(e))      # (a KeyError of a column name says what is missing)
