# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of a project's people (users.py, access.py; web/people.js, docs/multi-user.md):

    GET  /api/project/whoami              who is logged in to the open project, their rights, whether it has users
    GET  /api/project/people              the user list (no hashes), last logins, the list's state, the service account
    POST /api/project/people/add          {name, password, role, can_sign, can_remove}: a user; the first one (the
                                          project's owner) switches the logins on and logs this browser in as them
    POST /api/project/people/update       {id, role?, can_sign?, can_remove?, disabled?}
    POST /api/project/people/password     {id, password, old?}: one's own (old) or a reset by an owner / co-owner
    POST /api/project/people/settings     {session_timeout_min}
    POST /api/project/people/confirm      accept a user list changed outside Celeris
    GET  /api/project/lease               ?kind=&job=: who edits it now
    POST /api/project/lease               {kind, job, op: take | ping | release | takeover}

Permissions come from access.ROUTES (the middleware); what depends on the body is checked here. Not `from __future__
import annotations`: FastAPI reads the handlers' Request annotations, imported inside router().
"""
import os
import time


def router(project_of, trusted_first=lambda req: False):
    """trusted_first(req): may this request make a project's first user (and so its owner)? The dashboard allows it
    from this machine (a loopback client) or a session of its shared password: anyone else who can reach a dashboard
    without a password must not take a project over."""
    from fastapi import APIRouter, Body, HTTPException, Request
    from fastapi.responses import JSONResponse

    from . import access, users

    r = APIRouter()

    def me():
        return access.current_user()

    def bad(fn):
        try:
            return fn()
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e).strip("'\""))

    def view(prj, u):
        st = users.state(prj.root)
        last = users.logins(prj.root)
        rows = []
        for x in (getattr(st, "list", None) or {}).get("users") or []:      # (the list st judged: one snapshot)
            p = users.public(x)
            p.update(role_name=users.ROLE_NAMES.get(x["role"], x["role"]), rights=users.perms(x),
                     last_login=(last.get(x["id"]) or {}).get("t"), needs_reset=bool(x.get("needs_reset")))
            p.pop("gen", None)
            rows.append(p)
        return dict(on=st["on"], project=st["project"], root=prj.root, mismatch=st["mismatch"], missing=st["missing"],
                    unreadable=st["unreadable"], settings=dict(session_timeout_min=st["timeout_min"]),
                    users=rows, me=_me(u), service=users.service(prj.root), os_account=users.os_account(),
                    roles=[dict(id=k, name=users.ROLE_NAMES[k]) for k in users.ROLES])

    def _me(u):
        if not u:
            return None
        return dict(id=u["id"], name=u["name"], role=u["role"], role_name=users.ROLE_NAMES.get(u["role"], u["role"]),
                    rights=users.perms(u))

    @r.get("/api/project/whoami")
    def whoami():
        prj = project_of()
        st = users.state(prj.root)
        u = me()
        return dict(on=st["on"], project=st["project"], me=_me(u), mismatch=st["mismatch"],
                    rights=users.perms(u) if u else {p: True for p in ("read", "edit", "remove", "manage", "sign",
                                                                      "dashboard")},
                    timeout_min=st["timeout_min"])

    @r.get("/api/project/people")
    def people():
        prj = project_of()
        return view(prj, me())

    @r.post("/api/project/people/add")
    def add(req: Request, body: dict = Body(...)):
        prj = project_of()
        first = not users.state(prj.root)["on"]
        if first and not trusted_first(req):
            raise HTTPException(403, "the first user (the project's owner) is added from the machine that runs the "
                                     "dashboard (localhost or an ssh tunnel), with its password, or with `celeris users "
                                     f"{prj.root} add NAME`")
        if first and users.state(prj.root)["missing"]:
            raise HTTPException(409, "the user list of this project is missing: `celeris users ROOT confirm` first")
        if body.get("password") != body.get("password2", body.get("password")):
            raise HTTPException(400, "the two passwords differ")
        u = bad(lambda: users.add_user(prj, body.get("name") or "", body.get("password") or "",
                                       body.get("role") or users.DEFAULT_ROLE, bool(body.get("can_sign")),
                                       bool(body.get("can_remove")), by=me()))
        out = JSONResponse(dict(view(prj, me()), added=u))
        if first:                                   # the owner just made is this browser's session now
            full = users.get(prj.root, u["id"])
            out.headers.append("set-cookie", access.cookie_header(users.cookie_name(prj.root),
                                                                  users.make_token(prj.root, full),
                                                                  secure=access.scope_is_https(req.scope, req.headers)
                                                                  ).decode("latin-1"))
            users.note_login(prj.root, full, req.client.host if req.client else None)
        return out

    @r.post("/api/project/people/update")
    def update(body: dict = Body(...)):
        prj = project_of()
        ch = {k: body[k] for k in ("role", "can_sign", "can_remove", "disabled") if k in body}
        u = me()                                    # (an owner may demote or disable themselves while another
        bad(lambda: users.update_user(prj, str(body.get("id") or ""), by=u, **ch))     # owner stays: users checks it)
        return view(prj, me())

    @r.post("/api/project/people/password")
    def password(req: Request, body: dict = Body(...)):
        prj = project_of()
        u = me()
        uid = str(body.get("id") or (u or {}).get("id") or "")
        if body.get("password") != body.get("password2", body.get("password")):
            raise HTTPException(400, "the two passwords differ")
        own = u is not None and uid == u["id"]
        if u is not None and not own and not users.can(u, "manage"):
            raise HTTPException(403, "only an owner or co-owner resets another user's password")
        if u is None and users.state(prj.root)["on"]:
            raise HTTPException(401, "login required")
        if own and not body.get("old"):
            raise HTTPException(400, "your current password is needed to change it")
        full: dict = {}
        bad(lambda: users.set_password(prj, uid, body.get("password") or "", old=body.get("old") if own else None, by=u,
                                       full=full))
        out = JSONResponse(view(prj, me()))
        if own:                                     # (the change ended every session of this user: this one goes on,
            #                                         as the record this change wrote - not a list read again)
            out.headers.append("set-cookie", access.cookie_header(users.cookie_name(prj.root),
                                                                  users.make_token(prj.root, full),
                                                                  secure=access.scope_is_https(req.scope, req.headers)
                                                                  ).decode("latin-1"))
        return out

    @r.post("/api/project/people/settings")
    def settings(body: dict = Body(...)):
        prj = project_of()
        bad(lambda: users.set_settings(prj, body.get("session_timeout_min")))
        return view(prj, me())

    @r.post("/api/project/people/confirm")
    def confirm(body: dict = Body(default={})):
        prj = project_of()
        bad(lambda: users.confirm(prj, str(body.get("note") or "")))
        return view(prj, me())

    # ---------------------------------------------------------------- edit leases (access.LEASES)
    def _key(prj, kind, job):
        try:
            jid = prj.job(job).id
        except (KeyError, ValueError, TypeError):
            jid = str(job)
        return access.lease_key(prj.root, kind, jid)

    def _out(h, u):
        if not h:
            return dict(held=False)
        return dict(held=True, mine=bool(u) and h["id"] == u["id"], name=h["name"], since=h["since"],
                    text=access.held_text(h))

    @r.get("/api/project/lease")
    def lease_state(kind: str, job: str):
        prj = project_of()
        u = me()
        if u is None:
            return dict(held=False, users=False)
        return dict(_out(access.LEASES.holder(_key(prj, kind, job)), u), users=True,
                    can_take_over=users.can(u, "manage"))

    @r.post("/api/project/lease")
    def lease(body: dict = Body(...)):
        prj = project_of()
        u = me()
        kind, job, op = str(body.get("kind") or ""), body.get("job"), str(body.get("op") or "take")
        if u is None:                               # a project without users: no leases
            return dict(ok=True, held=False, users=False)
        if not kind or job in (None, ""):
            raise HTTPException(400, "kind and job")
        key = _key(prj, kind, job)
        if op == "release":
            access.LEASES.release(key, u)
            return dict(ok=True, held=False, users=True)
        if op == "takeover":
            if not users.can(u, "manage"):
                raise HTTPException(403, "only an owner or co-owner takes over another person's editing")
            old = access.take_over(prj, kind, key[2], u)
            return dict(ok=True, users=True, **_out(access.LEASES.holder(key), u), took_from=old["name"] if old else None)
        if op == "ping" and access.LEASES.holder(key) is None:
            pass                                    # (a ping after the lease ran out: taken again, if free)
        ok, h = access.LEASES.claim(key, u)
        return dict(ok=ok, users=True, can_take_over=users.can(u, "manage"), **_out(h, u))

    @r.get("/api/project/leases")
    def leases():
        prj = project_of()
        return dict(leases=[dict(kind=x["kind"], job=x["job"], name=x["name"], since=x["since"])
                            for x in access.LEASES.of_root(prj.root)], now=time.time())

    return r


def login_page(project_name: str, nxt: str, err: str = "", users_on: bool = True, shared: bool = False,
               hint: str = "", root: str = "") -> str:
    """The login page: a project's user name and password (users_on), or the dashboard's shared password. hint: where
    the password is (HTML of the dashboard's own, not escaped: the generated password's note). root: the project's
    folder, sent back with the form (?project=: a dashboard serves several projects, the login is for this one)."""
    import html
    from urllib.parse import quote
    e = lambda s: html.escape(str(s or ""), quote=True)        # noqa: E731
    who = (f'<p>Log in to the project <b>{e(project_name)}</b>.</p>'
           '<input name="user" autofocus placeholder="Name" autocomplete="username">'
           '<input type="password" name="password" placeholder="Password" autocomplete="current-password" style="margin-top:8px">'
           if users_on else
           '<p>This dashboard needs the session password.</p>'
           '<input type="password" name="password" autofocus placeholder="Password">'
           '<input type="text" name="name" placeholder="Your name (for the audit trail; optional)" style="margin-top:8px" autocomplete="name">')
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Celeris</title><link rel="icon" type="image/svg+xml" href="/favicon.svg"><style>
:root{{--bg:#0E1014;--fg:#ECEEF1;--mut:#8b939c;--card:#161920;--line:#272C36;--acc:#3CCFE0}}
@media (prefers-color-scheme: light){{:root{{--bg:#f5f6f8;--fg:#1b1f24;--mut:#5b636c;--card:#fff;--line:#d5d9de;--acc:#0E8A9A}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px system-ui,sans-serif;display:grid;place-items:center;min-height:100vh}}
form{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:28px;width:min(320px,90vw)}}
h1{{font-size:20px;margin:0 0 4px}}p{{color:var(--mut);margin:0 0 18px;font-size:13px}}p b{{color:var(--fg)}}
input{{width:100%;box-sizing:border-box;padding:9px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}}
button{{margin-top:12px;width:100%;padding:9px;border:0;border-radius:6px;background:var(--acc);color:#062227;font-weight:700}}
.err{{color:#e5534b;font-size:13px;margin-top:10px}}.foot{{margin:14px 0 0;font-size:12px}}
code{{font-size:12px;color:var(--fg)}}</style></head><body>
<form method="post" action="/login{'?project=' + e(quote(root, safe='')) if root and users_on else ''}"><h1>Celeris</h1>{who}<input type="hidden" name="next" value="{e(nxt)}">
<button>Log in</button>{f'<div class="err">{e(err)}</div>' if err else ''}
{'<p class="foot">Forgot your password? An owner of the project resets it on Project &gt; People.</p>' if users_on else ''}
{f'<p class="foot">{hint}</p>' if hint and not users_on else ''}
</form></body></html>"""
