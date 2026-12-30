# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: which project a request is about and who may ask (accounts, project users, a closed project, opening by
itself), and the middleware chain in its order: access rules, the request's project, same-site changes, security
headers, the Host check, the peer's account, changes counted for an update, the audit actor, slow requests logged, the
login. Moved from webapp.create.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from urllib.parse import unquote

from . import webapp_security

__all__ = ('SLOW_REQUEST_S', 'add_middleware')


SLOW_REQUEST_S = 2.0                       # a request this slow is logged (log_slow)


def add_middleware(ctx):
    """The request's project and the middleware (create's closures before the move), at their old place in create:
    the order the middleware is added in is the order of the checks."""
    from fastapi.responses import JSONResponse
    app, closed, _default_root, _full_text, host = ctx.app, ctx.closed, ctx._default_root, ctx._full_text, ctx.host
    open_n, order, password, password_kind, port = ctx.open_n, ctx.order, ctx.password, ctx.password_kind, ctx.port
    _project, req_root, _serve, _serve_async = ctx._project, ctx.req_root, ctx._serve, ctx._serve_async
    _served_roots, serving, _UNPINNED, view_only = ctx._served_roots, ctx.serving, ctx._UNPINNED, ctx.view_only
    _viewed, workdir = ctx._viewed, ctx.workdir

    NO_PROJECT_PATHS = ("/api/projects", "/api/project/open", "/api/project/close", "/api/project/update")
    TARGET_PATHS = ("/api/project/open", "/api/project/close")      # (their project: ?root=, the one they open / close)
    db_seen: dict = {}                                   # folder -> (monotonic time, has project.db): stats kept 5 s

    def _has_db(root) -> bool:
        """Whether root holds a project.db (served roots: yes, no stat; others looked at once per 5 s - the event
        loop's middlewares ask)."""
        if not root:
            return False
        if root in serving:
            return True
        hit = db_seen.get(root)
        now = time.monotonic()
        if hit is not None and now - hit[0] < 5.0:
            return hit[1]
        ok = os.path.isfile(os.path.join(root, "project.db"))
        if len(db_seen) > 256:
            db_seen.clear()
        db_seen[root] = (now, ok)
        return ok

    def _named(scope, h):
        """The project a request's page names (X-Celeris-Project, percent-encoded: fetch() refuses a header outside
        Latin-1 - a folder named β-gal; or ?project= on image links), as an absolute path, or ""."""
        from urllib.parse import parse_qs
        want = unquote(h.get("x-celeris-project") or "")
        if not want:
            q = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
            want = (q.get("project") or [""])[0]
        return os.path.abspath(want) if want else ""

    def _named_project(req):
        """The project a request's page names, for a project-relative path (/api/browse): its root when served, the
        closed-project answer (409) when not - never the most recent project in its place -, None when it names none."""
        h = {k.lower(): v for k, v in req.headers.items()}
        want = _named(req.scope, h)
        if not want:
            return None
        return want if want in serving else _closed_answer(want, req.scope, h)

    def _query(scope, key) -> str:
        from urllib.parse import parse_qs
        return (parse_qs((scope.get("query_string") or b"").decode("latin-1")).get(key) or [""])[0]

    def _resolve(scope, h):
        """The project a request acts on, without side effects (pin_project, once per request): the project its page
        names on /api/project* (served or, if it has a project.db, the one to open) and on the other /api calls when
        served; else the most recently opened one."""
        path = scope.get("path") or ""
        want = _named(scope, h) if path.startswith("/api/") and not path.startswith(NO_PROJECT_PATHS) else ""
        if want and (want in serving or (path.startswith("/api/project") and _has_db(want))):
            return want
        return _default_root()

    def _pinned(scope, h):
        """The request's project as pin_project fixed it for every layer and the handler (else _resolve: a call
        outside a request)."""
        v = req_root.get()
        return _resolve(scope, h) if v is _UNPINNED else v

    def _subject_root(scope, h):
        """The project a request is about, for its logins and rights (access.Access, add_login's guard, the
        passwordless checks): the request's own project (pinned), except - another project's root a read names
        (/api/project?root=); on /login and /logout the project the page names (?project=); on open / close the project
        opened or closed (?root=: dash.js sends it; none: no project - the dashboard's own rules, and the handler then
        wants the OS account for a project with users); on /api/projects* the page's project when served, else none
        (never the most recent one: its users are not the requester's)."""
        path = scope.get("path") or ""
        if path == "/api/project":
            r = _query(scope, "root")
            if r and _has_db(os.path.abspath(r)):
                return os.path.abspath(r)
        if path in ("/login", "/logout"):
            want = _named(scope, h)
            return want if _has_db(want) else None
        if path in TARGET_PATHS:
            r = _query(scope, "root")
            return os.path.abspath(r) if r and _has_db(os.path.abspath(r)) else None
        if path.startswith("/api/projects"):
            want = _named(scope, h)
            return want if want in serving else None
        if path.startswith("/api/project/update") or path in ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
            return None                              # (the dashboard's software and its API description: no project's -
                                                     # its own password or the OS account, never a project's login)
        if path == "/project" or path.startswith(("/web/", "/docs/", "/view")):
            # the page itself and its files: the project it names (?project=, after a project user's login; the page's
            # own address for its files), else one of the served projects with users this browser holds a login of -
            # a project user's browser has no dashboard password
            want = _named(scope, h) or _referer_project(h)
            if want and _has_db(want):
                return want
            for r in list(order):
                if _users.has_users(r) and _access.session_user(
                        r, h, client=str((scope.get("client") or ("", 0))[0] or ""))[0] is not None:
                    return r
        return _pinned(scope, h)

    def _referer_project(h) -> str:
        """?project= of the page that asked (Referer of this same dashboard only): the files a page loads while its
        address still names its project."""
        from urllib.parse import parse_qs, urlsplit
        ref = h.get("referer") or ""
        if not ref:
            return ""
        u = urlsplit(ref)
        if u.netloc != (h.get("host") or "") or u.path != "/project":
            return ""
        want = (parse_qs(u.query).get("project") or [""])[0]
        return os.path.abspath(want) if want else ""

    def _update_allowed(req):
        """A change of the dashboard's software (POST /api/project/update*: check, run, restart, setting) - it ends or
        changes every served project's dashboard: with no served project with users, the dashboard's own checks (ran on
        no project); else the dashboard's password, this OS account on this machine (passwordless), or a login with the
        dashboard right in every served project with users. Blocking (peer_uid, session files): a worker thread.
        (True, the project user acting or None) / (False, 401 or 403)."""
        with_users = [r for r in _served_roots() if _users.has_users(r)]
        if not with_users:
            return True, None
        how = getattr(app.state, "login_how", None)
        if password and how is not None and how(req) in ("session", "header", "legacy"):
            return True, None
        if not password:
            hd = {k.lower(): v for k, v in req.headers.items()}
            c, s_ = req.scope.get("client") or ("", 0), req.scope.get("server") or ("", 0)
            if _access.loopback(c[0], hd) and hasattr(os, "getuid"):
                try:
                    if webapp_security.peer_uid(c[0], c[1], s_[0], s_[1]) == os.getuid():
                        return True, None
                except Exception:                    # noqa: BLE001 - not identified: not the account
                    pass
        us = [access_session(r, req) for r in with_users]
        if all(u is None for u in us):
            return False, 401
        if any(u is None or not _users.can(u, "dashboard") for u in us):
            return False, 403
        return True, us[0]

    def _reaches_userless(req) -> bool:
        """The requester passes the dashboard's own checks for a project without users: its password (a session /
        header / a cookie of before), or without one a connection the passwordless checks serve (own_account_only:
        this OS account or root on this machine; network_open: this machine only). Blocking (peer_uid): a thread."""
        how = getattr(app.state, "login_how", None)
        w = how(req) if how is not None else "open"
        if password:
            return w in ("session", "header", "legacy")
        hd = {k.lower(): v for k, v in req.headers.items()}
        c, s = req.scope.get("client") or ("", 0), req.scope.get("server") or ("", 0)
        if not _access.loopback(c[0], hd):
            return not network_open
        if os.environ.get("CELERIS_LOCAL_USERS", "").strip().lower() == "any" or not hasattr(os, "getuid"):
            return True
        try:
            uid = webapp_security.peer_uid(c[0], c[1], s[0], s[1])
        except Exception:                            # noqa: BLE001 - not identified: as own_account_only
            uid = None
        return uid is None or uid in (os.getuid(), 0)

    def _may_see(req, root) -> bool:
        """A served project the requester may see in the project lists: the OS account any, a project with users only
        with a session of its own, one without users when it passes the dashboard's own checks."""
        if _users.has_users(root):
            return access_session(root, req) is not None
        return _reaches_userless(req)

    def access_session(root, req):
        try:
            return _access.session_user(root, {k.lower(): v for k, v in req.headers.items()},
                                        client=req.client.host if req.client else "")[0]
        except Exception:                            # noqa: BLE001 - no valid session
            return None

    def _may_change(req, root) -> bool:
        """Open / close of a project with users: a login of that project with the right to manage the dashboard
        (Access checked it already when the request named the project: ?root=; else looked at here) or the OS account
        running this dashboard; one without users: the dashboard's own checks (passed already: they ran on it when named,
        else on no project at all)."""
        if not _users.has_users(root):
            return True
        u = access_session(root, req)
        if u is not None and _users.can(u, "dashboard"):
            return True
        return _is_account(req)

    def _job_id(root, ref):
        try:
            prj = _project(root)
            return prj.job(int(ref) if str(ref).isdigit() else ref).id if prj else str(ref)
        except Exception:                            # noqa: BLE001 - an unknown reference: its own key
            return str(ref)

    from types import SimpleNamespace
    from . import access as _access
    from . import users as _users
    network_open = not password and host not in ("127.0.0.1", "localhost", "::1")

    def _is_account(req) -> bool:
        """The request comes from the OS account that runs this dashboard - what stopping its other dashboards (and
        seeing their projects) needs, beyond any project role: a login with this dashboard's own password (session,
        header), or, a dashboard without a password, a connection from this machine whose socket this very account
        owns (peer_uid matched: Linux). A peer that cannot be identified - Windows, macOS, a socket not found, a local
        proxy - is not taken for the account: such a dashboard needs its password for these. A
        project user's login alone never is (a co-owner is not the OS account). Blocking (peer_uid reads /proc): call
        it on a worker thread from the event loop."""
        how = getattr(app.state, "login_how", None)
        w = how(req) if how is not None else "open"
        if w in ("session", "header", "legacy"):
            return True
        if w != "open" or network_open or not hasattr(os, "getuid"):
            return False
        c, s = req.scope.get("client") or ("", 0), req.scope.get("server") or ("", 0)
        if any(_users.has_users(r) for r in _served_roots()) or \
                not _access.loopback(c[0], {k.lower(): v for k, v in req.headers.items()}):
            return False
        try:
            return webapp_security.peer_uid(c[0], c[1], s[0], s[1]) == os.getuid()
        except Exception:                                # noqa: BLE001 - not identified: not the account
            return False

    def _may_open(want, scope, h, explicit: bool = False) -> bool:
        """A request naming a project this dashboard does not serve may open it: never from another site, not one
        another dashboard of this machine serves, not one another OS account runs (users.serve_refusal), not one closed
        here by hand (opened again only by an open); on a dashboard serving the network without a password, only from
        this machine. explicit: a login typed for this project (a closed one opens again, as by an open)."""
        from . import catalogdb
        if h.get("sec-fetch-site") in ("cross-site", "same-site") or not os.path.isfile(os.path.join(want, "project.db")):
            return False
        if network_open and not _access.loopback((scope.get("client") or ("", 0))[0], h):
            return False
        if want in closed and not explicit:
            return False
        return not catalogdb.other_dashboard(want) and not _users.serve_refusal(want)

    def _closed_answer(want, scope, h):
        """The 409 for a page whose project this dashboard does not serve and may not open by itself (X-Celeris-
        Project-Closed: the page offers to open it, which says why when it cannot)."""
        from . import catalogdb
        if want in closed:
            why = f"{want} was closed in this dashboard"
        elif os.path.isfile(os.path.join(want, "project.db")) and catalogdb.other_dashboard(want):
            why = f"{want} is served by another dashboard on this computer: open it there"
        else:
            why = f"{want} is not open in this dashboard"
        return JSONResponse({"detail": why, "project": want}, 409, headers={"X-Celeris-Project-Closed": "1"})

    def _auto_open(root, scope, u, explicit: bool = False) -> str:
        """access.Access (on a worker thread): a logged-in user of a project with users this dashboard does not serve -
        that project joins now, once claimed. The refusal's text when it may not, else ""."""
        if root in serving:
            return ""
        if not _may_open(root, scope, {k.decode("latin-1").lower(): v.decode("latin-1")
                                       for k, v in scope.get("headers") or []}, explicit=explicit):
            return f"{root} is not open in this dashboard" + (" (closed here)" if root in closed else "")
        st = _serve(root)
        if st == "taken":
            return f"{root} is served by another dashboard on this computer"
        if st == "full":
            return _full_text()
        if st.startswith("failed"):
            return f"{root} could not be claimed for this dashboard ({st[8:]})"
        return ""

    def _auto_open_needed(root=None, scope=None) -> bool:
        """Access opens a project with users after its login only when it is the page's own project on an /api/project*
        call (which_project's rule) - never the project a read names (/api/project?root=: it stays closed) nor the
        target of an open / close (their handlers decide)."""
        if not root or root in serving:
            return False
        if scope is None:
            return False
        path = scope.get("path") or ""
        if not path.startswith("/api/project") or path.startswith(NO_PROJECT_PATHS):
            return False
        return _named(scope, {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}) \
            == root

    viewer_cache = _access.open_viewer_cache(workdir) if view_only else None   # (its caches: access.cache_path)
    app.state.viewer_cache = viewer_cache
    _access_ctx = SimpleNamespace(app=app, root_of=_subject_root, job_id=_job_id, view_only=bool(view_only),
                                  viewer_cache=viewer_cache,
                                  network_open=network_open, auto_open=_auto_open,
                                  auto_open_needed=_auto_open_needed)
    # the rights of a project's users (access.py): inside the checks below it (host, site, password), outside the
    # handlers and which_project
    app.add_middleware(_access.Access, ctx=_access_ctx)

    # The checks below are one middleware layer: each @app.middleware("http") was a BaseHTTPMiddleware of its own (a
    # task group, memory streams and a task per request and layer), and with eight of them the event loop spent about
    # as long passing a request through them as the handlers' threads spent answering it (py-spy, 16 polling tabs).
    # _http keeps their order: the last one defined is the outermost, as app.middleware would have put it.
    http_chain = []

    def _http(fn):
        http_chain.append(fn)
        return fn

    @app.exception_handler(_access.Refused)
    async def access_refused(req, e):
        return JSONResponse(dict(detail=e.detail, **e.extra), e.status)

    @_http
    async def which_project(req, call_next):
        """The project a request acts on (`req_root`, fixed once per request by pin_project and read by Access, _prj and
        _cur_root): the one its page shows (X-Celeris-Project header, or ?project= on image links) - each tab its own,
        whatever another tab opened -, else the most recently opened one. A page naming a project this dashboard does
        not serve opens it (claimed first, as an open; never from another site's link or image, not one another
        dashboard serves, not one closed here: _may_open) or is refused with 409 X-Celeris-Project-Closed - never
        answered from another project. A project with users is opened by access.Access once its user is known. On /api
        calls outside /api/project* a page's project counts only when served (as before: such calls never opened one).
        The checks of a project not served (files, its owner record, /proc) run on a worker thread."""
        h = {k.lower(): v for k, v in req.headers.items()}
        path = req.url.path
        if path.startswith("/api/project/update") and req.method not in ("GET", "HEAD", "OPTIONS"):
            ok, how = await asyncio.to_thread(_update_allowed, req)
            if not ok:
                return JSONResponse({"detail": "Updating or restarting the dashboard changes every project it serves: it "
                                               "needs the dashboard's own password (or its OS account), or the right to "
                                               "manage the dashboard in every served project with users."
                                     + (" Log in first." if how == 401 else "")}, how)
            if how is not None:                      # (a project user allowed so: the audit trail names them)
                with _audit.acting(login=how["name"], login_id=how["id"], role=how["role"], auth="project_user"):
                    return await call_next(req)
        want = _named(req.scope, h) if path.startswith("/api/project") and not path.startswith(NO_PROJECT_PATHS) else ""
        if want and want not in serving:
            if view_only:                            # (a viewer serves its one project only)
                return await asyncio.to_thread(_closed_answer, want, req.scope, h)
            how = await asyncio.to_thread(_open_check, want, req.scope, h)
            if not isinstance(how, str):
                return how
            if how == "open":
                # (it picks what the queue runs: never another site's). Claimed first, on a worker thread (the lock may
                # wait for another open under way, the claim writes a file); usable only once this dashboard's
                st_ = await _serve_async(want)
                if st_ != "ok":
                    return JSONResponse({"detail": f"{want} is served by another dashboard on this computer: open it "
                                                   "there" if st_ == "taken" else _full_text() if st_ == "full" else
                                         f"{want} could not be claimed for this dashboard ({st_[8:]})",
                                         "project": want}, 409)
        r = _pinned(req.scope, h)
        s_ = serving.get(r) if r else None
        if s_ is not None:                          # (what keeps a project served: a page asking about it)
            s_.asked = time.monotonic()
            if h.get("x-celeris-hidden") != "1":
                s_.viewed = s_.asked
        return await call_next(req)

    def _open_check(want, scope, h):
        """(worker thread) A page's project not served: "open" (this request may open it), "users" (access.Access opens
        it after its login), or the 409 answer."""
        if not _has_db(want) or want in closed:      # (closed by hand: with users too - the page's banner, not
            return _closed_answer(want, scope, h)    # Access's plain refusal)
        if _users.has_users(want):
            return "users"
        if not _may_open(want, scope, h):
            return _closed_answer(want, scope, h)
        return "open"

    def _repeated_selector(scope) -> str:
        """The project selector (?root= / ?project=) a request's query gives twice with different values (the same one
        twice - a link wrapped by withProject twice - is one project), else "": parse_qs here
        reads the first value and FastAPI's scalar argument the last, so a request authorised for one project would
        act on another."""
        from urllib.parse import parse_qs
        q = parse_qs((scope.get("query_string") or b"").decode("latin-1"), keep_blank_values=True)
        return next((k for k in ("root", "project")
                     if len({os.path.abspath(v) if v else "" for v in q.get(k) or ()}) > 1), "")

    class _PinProject:
        """The outermost layer (pure ASGI): the request's project resolved once (_resolve) into `req_root`, so the
        logins, Access, the checks and the handler all see the same project even when another tab opens one meanwhile
        (before, each layer resolved it again: a request authorised against A could act on B)."""

        def __init__(self, app_):
            self.app = app_

        async def __call__(self, scope, receive, send):
            if scope.get("type") != "http":
                return await self.app(scope, receive, send)
            if scope.get("path") == "/api/project/open" and scope.get("method") == "POST":
                scope["celeris.open_seq"] = next(open_n)     # (an open's number as it arrived, before any check:
                # numbered in the handler, after the logins / Access / _may_change looks, an open whose checks took
                # longer than the time to the next open got the later number - the earlier click became the project of
                # requests naming none)
            twice = _repeated_selector(scope)
            if twice:                                # (the checks read the first value, a handler's argument the last:
                body = json.dumps({"detail": f"{twice} given more than once: name one project"}).encode()
                await send({"type": "http.response.start", "status": 400,         # one request, one project)
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(body)).encode())]})
                return await send({"type": "http.response.body", "body": body})
            h = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
            tok = req_root.set(_resolve(scope, h))
            try:
                return await self.app(scope, receive, send)
            finally:
                req_root.reset(tok)

    @_http
    async def same_site_only(req, call_next):
        """A change asked for by another site's page is refused where the browser says so (Sec-Fetch-Site: sent to
        https and localhost), and a change must name this dashboard's page (Origin, else Referer) or carry a header of
        its own (change_allowed). The session cookie (SameSite=Lax) does not reach cross-site POSTs, but without a password
        (localhost) there is no cookie to withhold, and a POST without a JSON body needs no preflight. The GETs that
        write or compute (SIDE_EFFECT_GETS) follow the same rule: a link, image or top-level navigation from another
        site carries the Lax cookie on GET."""
        scheme = getattr(req.url, "scheme", "") or "http"
        if req.method not in ("GET", "HEAD", "OPTIONS"):
            if not webapp_security.change_allowed(req.headers, scheme):
                h_ = req.headers
                named = h_.get("origin") or h_.get("referer") or h_.get("sec-fetch-site") in ("cross-site", "same-site")
                hint = webapp_security.proxy_scheme_hint(h_, scheme)
                if hint:
                    return JSONResponse({"detail": hint}, 403)
                return JSONResponse({"detail": "a request from another site" if named else
                                     "a change that names no page of this dashboard (neither Origin nor Referer): "
                                     "scripts send webauth.client_headers() (an X-Celeris-* header)"}, 403)
        elif req.url.path in webapp_security.SIDE_EFFECT_GETS and not (
                req.headers.get("sec-fetch-site") == "none" or webapp_security.change_allowed(req.headers, scheme)):
            return JSONResponse({"detail": webapp_security.proxy_scheme_hint(req.headers, scheme) or
                                 "a request from another site, or one that names no page of this dashboard "
                                 "(neither Origin nor Referer)"}, 403)
        return await call_next(req)

    @_http
    async def security_headers(req, call_next):
        """Every answer: not to be framed by another site's page (clicks in a hidden frame are same-origin requests)
        and no content sniffing. A document from the project (an .svg or .html file, a report) is served sandboxed -
        no script, an opaque origin: an SVG of a dataset ran as script on the dashboard's origin."""
        r = await call_next(req)
        h = r.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("X-Frame-Options", "SAMEORIGIN")
        csp = ["frame-ancestors 'self'"]
        ct = (h.get("content-type") or "").split(";")[0].strip().lower()
        if req.url.path.startswith("/api/") and ct in webapp_security.DOCUMENT_TYPES:
            csp.insert(0, "sandbox allow-popups allow-downloads allow-modals")
        old = h.get("content-security-policy")
        h["Content-Security-Policy"] = "; ".join(([old] if old else []) + csp)
        return r

    @_http
    async def known_host_only(req, call_next):
        """Without a password, the API answers only requests addressed to this machine by a name a rebinding attack
        cannot use (host_allowed). A page on another site whose name is re-pointed at 127.0.0.1 (DNS rebinding) is
        'same-origin' to the browser, so Sec-Fetch-Site does not stop it: with any Host accepted it reached purge,
        self-update and the file browser. With a password the session cookie belongs to the real name."""
        if not password and req.url.path.startswith("/api") and not webapp_security.host_allowed(req.headers.get("host", "")) and \
                not _users.has_users(_subject_root(req.scope, {k.lower(): v for k, v in req.headers.items()}) or ""):
            # (a project with users: its logins guard it - access.Access, on the same project)
            return JSONResponse({"detail": "this dashboard has no password and answers only localhost, an IP address or "
                                           "this machine's name; add other names to CELERIS_ALLOWED_HOSTS (comma-"
                                           "separated) or start it with --password-file"}, 403)
        return await call_next(req)

    @_http
    async def own_account_only(req, call_next):
        """Without a password, a connection from this machine is served only to the dashboard's own OS account (or
        root): on a shared workstation every account can connect to 127.0.0.1, and the dashboard acts as its user -
        jobs, file browser, a lane's commands. The connecting socket's
        owner is read from /proc/net/tcp(6) (Linux; elsewhere, or a socket not found there - another network namespace
        - nothing is refused). CELERIS_LOCAL_USERS=any turns it off."""
        if not password and not _users.has_users(_subject_root(req.scope, {k.lower(): v for k, v in req.headers.items()})
                                                 or ""):
            import asyncio
            c, s = req.scope.get("client") or ("", 0), req.scope.get("server") or ("", 0)
            uid = await asyncio.to_thread(webapp_security.peer_uid, c[0], c[1], s[0], s[1]) if c and _access.loopback(c[0]) else None
            if uid is not None and uid not in (os.getuid(), 0) and \
                    os.environ.get("CELERIS_LOCAL_USERS", "").strip().lower() != "any":
                return JSONResponse({"detail": "this dashboard has no password and serves only its own OS account; "
                                               "another account on this machine connected: start it with "
                                               "--password-file to share it"}, 403)
        return await call_next(req)

    changing = [0]                      # requests that change something, in progress (an update's restart waits for them)
    draining = [False]                   # an update's restart is waiting for them: no new ones start

    @_http
    async def count_changes(req, call_next):
        if req.method in ("GET", "HEAD", "OPTIONS"):
            return await call_next(req)
        if draining[0]:
            return JSONResponse({"detail": "the dashboard is restarting for an update: try again in a few seconds"}, 503)
        changing[0] += 1
        try:
            return await call_next(req)
        finally:
            changing[0] -= 1

    from . import audit as _audit
    if not view_only:                    # (render.py's in-process viewer leaves its caller's front end as it is)
        _audit.set_default("dashboard", overwrite=False)

    @_http
    async def audit_actor(req, call_next):
        """Who a request acts for, for the audit trail (audit.acting): the dashboard, its session's login name, the
        browser's address."""
        with _audit.acting(frontend="dashboard", login=webapp_security.login_name(req) or None,
                           client=req.client.host if req.client else None):
            return await call_next(req)

    threads_raised = set()

    @_http
    async def log_slow(req, call_next):
        """A request answered after SLOW_REQUEST_S or more: one line in the dashboard's output (path, without the query's
        values), so a slow page can be traced to its call. Every request but a hidden tab's poll (X-Celeris-Hidden)
        keeps the dashboard awake (SLEEP_AFTER_S). The first request of an event loop raises its thread pool
        (webtasks.REQUEST_THREADS)."""
        t0 = time.perf_counter()
        if req.headers.get("x-celeris-hidden") != "1":
            _viewed()
        from . import webtasks
        webtasks.polls.set(req.headers.get("x-celeris-tasks") == "1")
        loop = id(asyncio.get_running_loop())
        if loop not in threads_raised:
            threads_raised.add(loop)
            webtasks.raise_request_threads()
        from . import webtiming
        rec, tok = webtiming.begin()                 # (the handler's named steps: Server-Timing, webtiming.py)
        resp = None
        try:
            resp = await call_next(req)
            return resp
        finally:
            dt = time.perf_counter() - t0
            webtiming.end(tok)
            if resp is not None:
                try:
                    resp.headers["Server-Timing"] = webtiming.header(rec, dt)
                except Exception:                    # noqa: BLE001 - the answer goes out without it
                    pass
            if dt >= SLOW_REQUEST_S:
                q = ",".join(sorted(req.query_params.keys()))
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [slow] {dt:.1f} s {req.method} {req.url.path}"
                      + (f" ({q})" if q else "")
                      + (f" [{webtiming.header(rec, dt)}]" if webtiming.printing() and rec else ""), flush=True)

    async def http_checks(req, call_next):
        async def at(i, r):
            return await (call_next(r) if i < 0 else http_chain[i](r, lambda rr: at(i - 1, rr)))
        return await at(len(http_chain) - 1, req)
    from starlette.middleware.base import BaseHTTPMiddleware
    app.add_middleware(BaseHTTPMiddleware, dispatch=http_checks)

    @app.exception_handler(KeyError)
    async def no_such_job(req, e):
        """A job that is not in the catalog (Project.job): a 404 with its message for every endpoint; other KeyErrors
        stay errors."""
        if e.args and isinstance(e.args[0], str) and e.args[0].startswith("no job "):
            return JSONResponse({"detail": e.args[0]}, 404)
        raise e

    @app.exception_handler(FileNotFoundError)
    async def not_on_disk(req, e):
        """A job's file that is not there (purged stacks or micrographs, a project copied without its data folder): a
        404 that says which file, not a server error."""
        name = os.path.basename(str(e.filename or "")) or str(e)
        return JSONResponse({"detail": f"not on disk: {name} (purged, moved or not copied)"}, 404)

    # added last: the outermost check, before the ones above (the shared password's; /login, /logout always)
    webapp_security.add_login(app, workdir, password, root_of=lambda req: _subject_root(req.scope, {k.lower(): v for k, v in req.headers.items()}),
              port=port, kind=password_kind, on_login=lambda root, scope, u: _auto_open(root, scope, u, explicit=True))
    app.add_middleware(_PinProject)                     # (outermost: the request's project, once - see _PinProject)
    from .webfiles import JsonGzip
    app.add_middleware(JsonGzip)                        # (JSON answers gzip-compressed: webfiles.JsonGzip)

    ctx.changing, ctx.draining, ctx._is_account, ctx._may_change = changing, draining, _is_account, _may_change
    ctx._may_see, ctx._named, ctx._named_project, ctx._query = _may_see, _named, _named_project, _query
