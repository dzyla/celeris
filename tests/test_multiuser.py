# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Several people in one project (users.py, access.py, users_api.py; docs/multi-user.md): the user list and its audit
entries, the permission table against every changing route of the dashboard, logins and roles, edit leases, job
versions, project-user signatures, the handover to another OS account, the group setup - and two users working at the
same time through one real dashboard (uvicorn in a process of its own). CPU only; no GPU job runs (the dashboards' queues
hold every job as made).

    CELERIS_DEVICE=cpu pytest -q tests/test_multiuser.py
"""
import json
import os
import urllib.parse
import socket
import stat
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from celeris import access, audit, records, users
from celeris.project import Project

PW = dict(Ana="ana-secret-1", Ben="ben-secret-1", Cy="cy-secret-11", Dee="dee-secret-1", Eve="eve-secret-1")


def _mrc(path, n=16, apix=2.0):
    from celeris.maputil import write_mrc
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_mrc(path, np.random.default_rng(0).normal(size=(n, n, n)).astype(np.float32), apix)
    return path


def _people(tmp_path):
    """A project of Ana (owner), Ben (editor), Cy (viewer), Dee (editor who may remove), Eve (editor who may sign)."""
    prj = Project(str(tmp_path / "prj"))
    users.add_user(prj, "Ana", PW["Ana"])
    users.add_user(prj, "Ben", PW["Ben"])
    users.add_user(prj, "Cy", PW["Cy"], role="viewer")
    users.add_user(prj, "Dee", PW["Dee"], can_remove=True)
    users.add_user(prj, "Eve", PW["Eve"], can_sign=True)
    return prj


def _app(tmp_path, root=None, **kw):
    from celeris import webapp
    app = webapp.create(str(tmp_path / "wd"), root, **kw)
    webapp.stop_background()                 # (the queue starts nothing: jobs stay as made)
    return app


def _client(app, prj=None, name=None, **kw):
    from fastapi.testclient import TestClient
    c = TestClient(app, **dict(dict(raise_server_exceptions=False), **kw))
    if prj is not None:
        c.headers["X-Celeris-Project"] = prj.root
    if name:
        r = c.post("/login", data=dict(user=name, password=PW[name], next="/project"), follow_redirects=False)
        # (a project user's login lands on its project's page: a dashboard serves several - webapp login)
        assert r.status_code == 303 and r.headers["location"] in (
            "/project", "/project?project=" + urllib.parse.quote(prj.root if prj is not None else "", safe="")), r.text
    return c


def _importmap(c, tmp_path, apix=2.0, label=""):
    src = _mrc(str(tmp_path / "maps" / f"m{label or 'x'}.mrc"))
    return c.post("/api/project/new", json=dict(type="ImportMap", inputs={}, settings=dict(path=src, apix=apix), label=label))


# ------------------------------------------------------------------------------------------------------- the table
def test_every_changing_route_is_in_the_permission_table(tmp_path):
    """Every POST / PUT / PATCH / DELETE route of the dashboard has an entry in access.ROUTES (a new route without one
    is refused for every user of a project with users: fail closed), and the table names no route that is gone."""
    prj = Project(str(tmp_path / "prj"))
    app = _app(tmp_path, prj.root)
    have, missing = set(), []
    gets = set()
    for path, r in access.flat_routes(app.routes):
        ms = getattr(r, "methods", None) or set()
        if "GET" in ms:
            gets.add(path)
        for m in ms & {"POST", "PUT", "PATCH", "DELETE"}:
            have.add((m, path))
            if (m, path) not in access.ROUTES:
                missing.append(f"{m} {path}")
    assert len(have) > 100                                                  # (the routes inside included routers too)
    assert not missing, f"changing routes without a permission (access.ROUTES): {sorted(missing)}"
    stale = sorted(f"{m} {p}" for m, p in set(access.ROUTES) - have)
    assert not stale, f"access.ROUTES names routes the dashboard does not have: {stale}"
    assert set(access.GET_RULES) <= gets
    assert {r.perm for r in access.ROUTES.values()} <= {"public", "read", "edit", "remove", "manage", "sign", "dashboard"}


def test_roles():
    def u(role, **kw):
        return dict(id="u9", name="X", role=role, **kw)
    assert users.perms(u("viewer")) == dict(read=True, edit=False, remove=False, manage=False, sign=False, dashboard=False)
    assert users.perms(u("editor"))["edit"] and not users.can(u("editor"), "remove")
    assert users.can(u("editor", can_remove=True), "remove") and not users.can(u("editor", can_remove=True), "manage")
    assert users.can(u("viewer", can_sign=True), "sign")
    for r in ("owner", "co_owner"):
        assert all(users.perms(u(r)).values())
    assert not any(users.perms(u("owner", disabled=True)).values())


# ------------------------------------------------------------------------------------------------------- the list
def test_user_list_file_hash_and_audit(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    assert not users.has_users(prj.root) and users.service(prj.root) is None
    a = users.add_user(prj, "Ana", PW["Ana"], role="viewer")          # the first user is the owner, whatever is asked
    assert a["role"] == "owner" and a["can_sign"] and a["can_remove"] and "pw" not in a
    p = users.path(prj.root)
    assert os.name == "nt" or stat.S_IMODE(os.stat(p).st_mode) == 0o600
    raw = open(p, "rb").read()
    d = json.loads(raw)
    assert d["users"][0]["pw"]["alg"] == "scrypt" and PW["Ana"] not in raw.decode()
    e = audit.entries(prj, action="user.added")[-1]
    assert e["details"]["list_sha256"] == users.sha_of(raw) and e["details"]["first"]
    assert "pw" not in json.dumps(e["details"]["user"]) and e["details"]["users"][0]["pw_fp"]
    st = users.state(prj.root)
    assert st["on"] and not st["mismatch"] and users.service(prj.root)["account"] == users.os_account()
    assert users.authenticate(prj.root, "ana", PW["Ana"])["id"] == a["id"]          # (names: case-insensitive)
    assert users.authenticate(prj.root, "Ana", "wrong-pass") is None
    with pytest.raises(ValueError):
        users.add_user(prj, " ana ", "another-pass-1")                     # one name, once
    with pytest.raises(ValueError):
        users.add_user(prj, "Short", "1234567")                            # 8 characters or more
    b = users.add_user(prj, "Ben", PW["Ben"])
    assert b["role"] == "editor" and not b["can_remove"] and not b["can_sign"]
    with pytest.raises(ValueError, match="at least one enabled owner"):
        users.update_user(prj, a["id"], disabled=True)
    with pytest.raises(ValueError, match="at least one enabled owner"):
        users.update_user(prj, a["id"], role="editor")
    users.update_user(prj, b["id"], disabled=True)
    assert users.authenticate(prj.root, "Ben", PW["Ben"]) is None
    users.update_user(prj, b["id"], disabled=False, role="co_owner")
    users.update_user(prj, a["id"], role="editor")                         # (another owner stays: allowed)
    acts = [x["action"] for x in audit.entries(prj) if x["action"] in users.LIST_ACTIONS]
    assert acts == ["user.added", "user.added", "user.disabled", "user.enabled", "user.changed"]
    assert not users.state(prj.root)["mismatch"] and audit.verify(prj)["ok"]


def test_sessions_end_with_password_disable_and_timeout(tmp_path):
    prj = _people(tmp_path)
    ben = users.find(prj.root, "Ben")
    tok = users.make_token(prj.root, ben)
    assert users.read_token(prj.root, tok)[0]["id"] == ben["id"]
    assert users.read_token(prj.root, tok[:-1] + ("0" if tok[-1] != "0" else "1"))[0] is None     # forged
    users.set_password(prj, ben["id"], "ben-new-pass-2")                   # an owner's reset: Ben's sessions end
    assert users.read_token(prj.root, tok)[0] is None
    with pytest.raises(PermissionError):
        users.set_password(prj, ben["id"], "x-new-pass-33", old="not-it")
    ben = users.find(prj.root, "Ben")
    users.set_settings(prj, session_timeout_min=5)
    old = users.make_token(prj.root, ben, now=time.time() - 400)
    assert users.read_token(prj.root, old)[0] is None                      # unused for 400 s, timeout 5 min
    fresh = users.make_token(prj.root, ben, now=time.time() - 70)
    u, renew, _ = users.read_token(prj.root, fresh)
    assert u is not None and renew                                         # (its cookie's time is renewed)
    assert not users.read_token(prj.root, users.make_token(prj.root, ben))[1]
    assert audit.entries(prj, action="users.settings_changed")[-1]["details"]["after"]["session_timeout_min"] == 5


def test_a_list_edited_outside_celeris(tmp_path):
    """A changed users.json (its SHA-256 is not the last recorded): only owners recorded as owners, with their password
    record unchanged, log in until an owner confirms it - a role or password written into the file opens nothing."""
    prj = _people(tmp_path)
    p = users.path(prj.root)
    d = json.load(open(p, encoding="utf-8"))
    for x in d["users"]:
        if x["name"] == "Ben":
            x["role"] = "owner"                                             # an escalation, written by hand
    open(p, "w", encoding="utf-8").write(json.dumps(d))
    users.forget(prj.root)
    st = users.state(prj.root)
    assert st["mismatch"]
    assert users.authenticate(prj.root, "Ben", PW["Ben"]) is None
    assert users.authenticate(prj.root, "Ana", PW["Ana"]) is not None
    d = json.load(open(p, encoding="utf-8"))                                                  # Ana's password replaced by hand
    for x in d["users"]:
        if x["name"] == "Ana":
            x["pw"] = users.hash_password("planted-pass-1")
    open(p, "w", encoding="utf-8").write(json.dumps(d))
    users.forget(prj.root)
    assert users.authenticate(prj.root, "Ana", "planted-pass-1") is None
    users.confirm(prj, "checked by hand")
    assert not users.state(prj.root)["mismatch"]
    assert users.authenticate(prj.root, "Ben", PW["Ben"])["role"] == "owner"
    e = audit.entries(prj, action="users.confirmed")[-1]
    assert e["details"]["list_sha256"] == users.state(prj.root)["sha"]
    os.remove(p)                                                            # removed: nobody, until confirmed
    users.forget(prj.root)
    st = users.state(prj.root)
    assert st["on"] and st["missing"] and users.authenticate(prj.root, "Ben", PW["Ben"]) is None
    users.confirm(prj)
    assert not users.state(prj.root)["on"]


# ------------------------------------------------------------------------------------------------------- the dashboard
def test_logins_roles_and_actor(tmp_path):
    prj = _people(tmp_path)
    app = _app(tmp_path, prj.root)
    anon = _client(app, prj)
    r = anon.get("/api/project")
    assert r.status_code == 401 and r.json()["login"]
    r = anon.get("/project", headers={"Accept": "text/html"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/login")
    page = anon.get("/login").text
    assert "prj" in page and 'name="user"' in page
    assert "Wrong name or password" in anon.post("/login", data=dict(user="Ben", password="nope-nope", next="/project")).text
    assert anon.get("/api/project", headers={"X-Celeris-User": "Ben", "X-Celeris-Password": PW["Ben"]}).status_code == 200

    cy, ben, dee, ana = (_client(app, prj, n) for n in ("Cy", "Ben", "Dee", "Ana"))
    assert cy.get("/api/project").status_code == 200
    who = cy.get("/api/project/whoami").json()
    assert who["on"] and who["me"]["name"] == "Cy" and not who["rights"]["edit"]
    r = _importmap(cy, tmp_path)
    assert r.status_code == 403 and "viewer" in r.json()["detail"]
    assert cy.get("/api/browse").status_code == 403                         # the account's files: editors only
    assert cy.post("/api/project/valueplot/density", json={}).status_code not in (401, 403)   # (a read)

    r = _importmap(ben, tmp_path, label="bens")
    assert r.status_code == 200, r.text
    j = prj.job(r.json()["job"])
    assert j.params["requested_by"]["name"] == "Ben" and j.params["requested_by"]["auth"] == "project_user"
    made = audit.entries(prj, job=j, action="job.made")[-1]["actor"]
    assert made["login"] == "Ben" and made["login_id"] == users.find(prj.root, "Ben")["id"] and made["role"] == "editor"
    assert made["user"] == audit.os_user() and made["frontend"] == "dashboard"
    row = next(x for x in ben.get("/api/project").json()["jobs"] if x["id"] == j.id)
    assert row["by"] == "Ben" and row["rev"] > 0
    assert ben.post("/api/project/delete", json=dict(job=j.name)).status_code == 403       # no right to remove
    assert ben.post("/api/project/people/add", json=dict(name="Zed", password="zed-secret-1")).status_code == 403
    assert ben.post("/api/project/open", json=dict(root=prj.root)).status_code == 403
    assert dee.post("/api/project/cancel", json=dict(job=j.name)).status_code == 200
    assert dee.post("/api/project/delete", json=dict(job=j.name)).status_code == 200      # an editor allowed to remove
    assert audit.entries(prj, job=j, action="job.deleted")[-1]["actor"]["login"] == "Dee"
    r = ana.post("/api/project/people/add", json=dict(name="Zed", password="zed-secret-1", password2="zed-secret-1",
                                                     role="viewer"))
    assert r.status_code == 200 and any(x["name"] == "Zed" for x in r.json()["users"])
    assert audit.entries(prj, action="user.added")[-1]["actor"]["login"] == "Ana"
    assert ana.post("/api/project/open", json=dict(root=prj.root)).status_code == 200
    # a disabled user's session ends at once
    zid = users.find(prj.root, "Zed")["id"]
    zed = _client(app, prj)
    assert zed.post("/login", data=dict(user="Zed", password="zed-secret-1"), follow_redirects=False).status_code == 303
    assert zed.get("/api/project").status_code == 200
    assert ana.post("/api/project/people/update", json=dict(id=zid, disabled=True)).status_code == 200
    assert zed.get("/api/project").status_code == 401
    # one's own password: the old one needed; the session goes on
    r = ben.post("/api/project/people/password", json=dict(password="ben-new-pass-2", password2="ben-new-pass-2"))
    assert r.status_code == 400
    r = ben.post("/api/project/people/password", json=dict(old=PW["Ben"], password="ben-new-pass-2", password2="ben-new-pass-2"))
    assert r.status_code == 200 and ben.get("/api/project").status_code == 200
    assert ben.post("/api/project/people/password", json=dict(id=users.find(prj.root, "Cy")["id"], password="cy-new-pass-1",
                                                              password2="cy-new-pass-1")).status_code == 403
    assert audit.verify(prj)["ok"]


def test_a_project_without_users_is_as_before(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    app = _app(tmp_path, prj.root)
    c = _client(app, prj)
    assert c.get("/api/project").status_code == 200
    assert c.get("/api/project/whoami").json()["on"] is False
    r = _importmap(c, tmp_path)
    assert r.status_code == 200
    j = prj.job(r.json()["job"])
    assert j.params["requested_by"]["name"] == audit.os_user() and "id" not in j.params["requested_by"]
    assert c.get("/login", follow_redirects=False).status_code == 303          # nothing to log in to
    # the first user (the owner) only from this machine or with the dashboard's password: TestClient's client
    # is "testclient", not a loopback address
    r = c.post("/api/project/people/add", json=dict(name="Ana", password=PW["Ana"], password2=PW["Ana"]))
    assert r.status_code == 403 and not users.has_users(prj.root)
    try:
        local = _client(app, prj, client=("127.0.0.1", 50000))
    except TypeError:
        pytest.skip("this Starlette's TestClient takes no client address")
    r = local.post("/api/project/people/add", json=dict(name="Ana", password=PW["Ana"], password2=PW["Ana"]))
    assert r.status_code == 200 and r.json()["users"][0]["role"] == "owner"
    assert users.cookie_name(prj.root) in r.headers.get("set-cookie", "")
    assert local.get("/api/project").status_code == 200                     # logged in as the owner just made
    assert c.get("/api/project").status_code == 401                          # everyone else: the login


def test_shared_password_and_users(tmp_path):
    """With a shared dashboard password: a project without users keeps it; the first user may be added with it; then
    the project's own logins apply and the shared password alone does not open it."""
    prj = Project(str(tmp_path / "prj"))
    app = _app(tmp_path, prj.root, password="shared-1")
    c = _client(app, prj)
    assert c.get("/api/project").status_code == 401
    assert c.post("/login", data=dict(password="shared-1", next="/project"), follow_redirects=False).status_code == 303
    assert c.get("/api/project").status_code == 200
    r = c.post("/api/project/people/add", json=dict(name="Ana", password=PW["Ana"], password2=PW["Ana"]))
    assert r.status_code == 200
    users.add_user(prj, "Ben", PW["Ben"])
    shared_only = _client(app, prj)
    shared_only.post("/login", data=dict(password="shared-1", next="/project"))
    assert shared_only.get("/api/project").status_code == 401
    assert 'name="user"' in shared_only.get("/login").text
    ben = _client(app, prj, "Ben")
    assert ben.get("/api/project").status_code == 200


def test_job_versions_refuse_a_stale_change(tmp_path):
    """Two users change one queued job: the second, sent with the version its page showed, is refused (409, who and
    when) instead of overwriting the first; reloaded, it goes through."""
    prj = _people(tmp_path)
    app = _app(tmp_path, prj.root)
    ana, ben = _client(app, prj, "Ana"), _client(app, prj, "Ben")
    name = _importmap(ana, tmp_path).json()["job"]
    seen_a = ana.get("/api/project/job", params=dict(job=name)).json()["edit_rev"]
    seen_b = ben.get("/api/project/job", params=dict(job=name)).json()["edit_rev"]
    assert seen_a == seen_b and seen_a > 0
    r = ana.post("/api/project/settings", json=dict(job=name, settings=dict(apix=2.5), rev=seen_a))
    assert r.status_code == 200, r.text
    r = ben.post("/api/project/settings", json=dict(job=name, settings=dict(apix=3.0), rev=seen_b))
    assert r.status_code == 409 and "Ana" in r.json()["detail"] and r.json()["changed_by"] == "Ana"
    assert prj.job(name).params["apix"] == 2.5
    assert ben.post("/api/project/cancel", json=dict(job=name, rev=seen_b)).status_code == 409
    now = ben.get("/api/project/job", params=dict(job=name)).json()["edit_rev"]
    assert ben.post("/api/project/settings", json=dict(job=name, settings=dict(apix=3.0), rev=now)).status_code == 200
    ch = audit.entries(prj, job=name, action="job.settings_changed")
    assert [(e["actor"]["login"], e["details"]["changed"]["apix"][1]) for e in ch] == [("Ana", 2.5), ("Ben", 3.0)]


def test_edit_leases(tmp_path, monkeypatch):
    prj = _people(tmp_path)
    j = prj.new_job("ReviewPicks", {}, [], "")
    app = _app(tmp_path, prj.root)
    ana, ben, dee = _client(app, prj, "Ana"), _client(app, prj, "Ben"), _client(app, prj, "Dee")
    r = ben.post("/api/project/lease", json=dict(kind="review", job=j.name, op="take")).json()
    assert r["ok"] and r["mine"]
    r = dee.post("/api/project/lease", json=dict(kind="review", job=str(j.id), op="take")).json()     # (by number too)
    assert not r["ok"] and r["name"] == "Ben" and not r["can_take_over"]
    r = dee.post("/api/project/reviewpicks/edit", json=dict(job=j.name, stem="x", edit={}))
    assert r.status_code == 423 and "being edited by Ben" in r.json()["detail"]
    assert ben.post("/api/project/reviewpicks/edit", json=dict(job=j.name, stem="x", edit={})).status_code != 423
    st = dee.get("/api/project/lease", params=dict(kind="review", job=j.name)).json()
    assert st["held"] and st["name"] == "Ben" and not st["mine"]
    # an owner takes it over (recorded); Ben's next change is refused
    r = ana.post("/api/project/lease", json=dict(kind="review", job=j.name, op="takeover")).json()
    assert r["took_from"] == "Ben" and r["mine"]
    e = audit.entries(prj, action="lease.taken_over")[-1]
    assert e["actor"]["login"] == "Ana" and e["details"]["from_user"]["name"] == "Ben" and e["job_id"] == j.id
    assert ben.post("/api/project/reviewpicks/edit", json=dict(job=j.name, stem="x", edit={})).status_code == 423
    assert dee.post("/api/project/lease", json=dict(kind="review", job=j.name, op="takeover")).status_code == 403
    ana.post("/api/project/lease", json=dict(kind="review", job=j.name, op="release"))
    # the first change takes the lease (a page that never asked for it); it ends LEASE_S after the last ping
    assert dee.post("/api/project/reviewpicks/edit", json=dict(job=j.name, stem="x", edit={})).status_code != 423
    assert ben.post("/api/project/reviewpicks/edit", json=dict(job=j.name, stem="x", edit={})).status_code == 423
    assert ben.post("/api/project/pickthreshold", json=dict(job=j.name, threshold=1)).status_code != 423   # another kind
    monkeypatch.setattr(access, "LEASE_S", 0.05)
    time.sleep(0.1)
    assert ben.post("/api/project/reviewpicks/edit", json=dict(job=j.name, stem="x", edit={})).status_code != 423
    # a viewer takes no lease
    assert _client(app, prj, "Cy").post("/api/project/lease", json=dict(kind="review", job=j.name)).status_code == 403


def test_project_user_signatures(tmp_path):
    prj = _people(tmp_path)
    j = prj.new_job("Sharpen", {}, [], "")
    os.makedirs(os.path.join(j.path, "maps"), exist_ok=True)
    open(os.path.join(j.path, "maps", "j_map.mrc"), "wb").write(os.urandom(256))
    prj.set_status(j, "finished", dict(resolution_a=4.0))
    rec = records.finalise(prj, prj.job(j.id), pdf=False)
    app = _app(tmp_path, prj.root, password="shared-1")
    ana, ben, eve = _client(app, prj, "Ana"), _client(app, prj, "Ben"), _client(app, prj, "Eve")
    assert ana.get("/api/project/records").json()["user"]["name"] == "Ana"
    sign = lambda c, meaning, pw: c.post("/api/project/records/sign", json=dict(  # noqa: E731
        id=rec["id"], signer="Mallory", meaning=meaning, password=pw))
    assert sign(ben, "authored", PW["Ben"]).status_code == 403              # no right to sign
    assert sign(ana, "authored", "shared-1").status_code == 403              # the shared password is not hers
    r = sign(ana, "authored", PW["Ana"])
    assert r.status_code == 200, r.text
    s = r.json()["signatures"][-1]
    assert s["signer"] == "Ana" and s["auth"]["method"] == "project_user" and s["auth"]["authenticated"]
    assert s["actor"]["login_id"] == users.find(prj.root, "Ana")["id"]
    r = sign(ana, "reviewed", PW["Ana"])                                   # the author does not review
    assert r.status_code == 400 and "authored" in r.json()["detail"]
    assert sign(eve, "reviewed", PW["Eve"]).status_code == 200
    assert records.verify_record(prj, rec["id"])["ok"]
    e = audit.entries(prj, action="record.signed")[-1]
    assert e["details"]["signer_id"] == users.find(prj.root, "Eve")["id"] and e["actor"]["login"] == "Eve"


def test_handover(tmp_path, monkeypatch):
    prj = _people(tmp_path)
    old = users.os_account()
    from celeris import catalogdb
    catalogdb.hold(prj.root, "http://x/project", local=True)              # the old account's dashboard, live
    monkeypatch.setattr(users, "os_account", lambda: "newacct")
    assert "is run by the OS account" in users.serve_refusal(prj.root)
    with pytest.raises(RuntimeError, match="still serves"):
        users.handover(prj.root, "Ana")
    with pytest.raises(ValueError, match="only a co-owner"):
        users.handover(prj.root, "Ben", force=True)
    r = users.handover(prj.root, "Fay", "fay-secret-1", force=True)
    assert r["account"] == "newacct" and r["owner"]["role"] == "owner" and r["forced"] and r["list_kept"]
    e = audit.entries(prj, action="project.handover")[-1]["details"]
    assert e["old_folder"].startswith(".celeris.before-handover-") and os.path.isdir(os.path.join(prj.root, e["old_folder"]))
    assert e["old_account"] == old and e["new_account"] == "newacct" and e["forced"] and e["dashboard_was_live"]
    assert users.service(prj.root)["account"] == "newacct" and users.serve_refusal(prj.root) == ""
    assert users.find(prj.root, "Ana")["role"] == "co_owner" and users.authenticate(prj.root, "Fay", "fay-secret-1")
    assert not users.state(prj.root)["mismatch"] and audit.verify(prj)["ok"]
    catalogdb.release(prj.root)
    monkeypatch.setattr(users, "os_account", lambda: old)                 # the old account may no longer serve it
    assert "newacct" in users.serve_refusal(prj.root)
    r = users.handover(prj.root, "Ana")                                      # back, by an existing co-owner
    assert r["owner"]["name"] == "Ana" and users.find(prj.root, "Fay")["role"] == "co_owner"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")
def test_handover_rebuilds_an_unreadable_list(tmp_path, monkeypatch):
    prj = _people(tmp_path)
    p = users.path(prj.root)
    os.chmod(p, 0)                                                           # (another account's 0600 file)
    users.forget(prj.root)
    monkeypatch.setattr(users, "os_account", lambda: "newacct")
    try:
        with pytest.raises(ValueError, match="give a new one"):
            users.handover(prj.root, "Ben")
        r = users.handover(prj.root, "Ben", "ben-again-11")
    finally:
        if os.path.exists(p):
            os.chmod(p, 0o600)
    assert not r["list_kept"]
    assert users.authenticate(prj.root, "Ben", "ben-again-11")["role"] == "owner"
    assert users.authenticate(prj.root, "Cy", PW["Cy"]) is None              # passwords cleared: reset by the owner
    assert users.find(prj.root, "Cy")["needs_reset"] and users.find(prj.root, "Cy")["role"] == "viewer"
    assert "Cy" in audit.entries(prj, action="project.handover")[-1]["details"]["passwords_cleared"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no Unix groups")
def test_group_setup_and_umask(tmp_path):
    import grp
    root = str(tmp_path / "shared")
    gname = grp.getgrgid(os.getgid()).gr_name
    from celeris import api
    prj = api.open(root, create=True, group=gname)
    m = os.stat(root).st_mode
    assert m & stat.S_ISGID and m & stat.S_IWGRP and users.group_shared(root)
    assert os.stat(os.path.join(root, "project.db")).st_mode & stat.S_IWGRP
    users.add_user(prj.store, "Ana", PW["Ana"])
    assert stat.S_IMODE(os.stat(users.path(root)).st_mode) == 0o600          # (the list stays the owner's)
    assert stat.S_IMODE(os.stat(users.folder(root)).st_mode) == 0o3770       # (sticky: the lab cannot replace it)
    old = os.umask(0o022)
    try:
        users.apply_umask(root)
        assert os.umask(0o022) == 0o002
    finally:
        os.umask(old)
    with pytest.raises(ValueError):
        api.open(str(tmp_path / "other"), create=True, group="no-such-group-xyz")


def test_cli_users(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(audit, "_default", dict(audit._default))          # (the CLI sets this process's front end)
    prj = Project(str(tmp_path / "prj"))
    answers = iter(["cli-secret-1", "cli-secret-1"])
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt="": next(answers))
    assert users.cli(["users", prj.root, "add", "Ana"]) == 0
    assert users.cli(["users", prj.root, "list"]) == 0
    out = capsys.readouterr().out
    assert "Ana" in out and "owner" in out and "logins on" in out
    e = audit.entries(prj, action="user.added")[-1]
    assert e["actor"]["frontend"] == "cli" and "login" not in e["actor"]


# ------------------------------------------------------------------------------------------------------- two at once
def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def server(tmp_path):
    prj = _people(tmp_path)
    port = _free_port()
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), "multiuser_server.py"),
                             "--project", prj.root, "--port", str(port), "--workdir", str(tmp_path / "wd")],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    import httpx
    for _ in range(300):
        try:
            if httpx.get(url + "/login", timeout=1).status_code in (200, 303):
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError(proc.stdout.read().decode(errors="replace"))
        time.sleep(0.1)
    yield prj, url
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


def test_two_users_at_once_through_one_dashboard(server, tmp_path):
    """Ana and Ben, logged in to one real dashboard (uvicorn), make, change and cancel jobs at the same time, with
    versions; fight over a threshold's lease. Afterwards: the audit chain is intact, every entry of theirs names the
    right person, every change that was refused left nothing, and the jobs are as the accepted changes made them."""
    import httpx
    prj, url = server
    clients = {}
    for n in ("Ana", "Ben"):
        c = httpx.Client(base_url=url, headers={"X-Celeris-Project": prj.root}, timeout=60)
        r = c.post("/login", data=dict(user=n, password=PW[n], next="/project"))
        assert r.status_code in (200, 303) and c.cookies.get(users.cookie_name(prj.root)), r.text
        clients[n] = c
    src = _mrc(str(tmp_path / "maps" / "m.mrc"))
    made, changed, refused, errors = {"Ana": [], "Ben": []}, [], [], []
    shared = []                                                             # jobs both users change
    gate = threading.Barrier(2)
    first = threading.Event()                                               # Ana's first job exists (Ben's first pass
                                                                            # could otherwise reach shared[0] before it)

    def work(n):
        c = clients[n]
        try:
            gate.wait()
            for i in range(6):
                r = c.post("/api/project/new", json=dict(type="ImportMap", inputs={}, settings=dict(path=src, apix=2.0),
                                                         label=f"{n.lower()}{i}"))
                assert r.status_code == 200, r.text
                made[n].append(r.json()["job"])
                if n == "Ana":
                    shared.append(r.json()["job"])
                    first.set()
                elif not first.wait(120):
                    raise RuntimeError("Ana made no job")
                for name in list(shared):
                    seen = c.get("/api/project/job", params=dict(job=name)).json()["edit_rev"]
                    apix = round((2 if n == "Ana" else 3) + 0.01 * (i + 1), 2)      # (never the same value twice)
                    r = c.post("/api/project/settings", json=dict(job=name, settings=dict(apix=apix), rev=seen))
                    if r.status_code == 200:
                        changed.append((n, name, apix))
                    elif r.status_code == 409:
                        refused.append((n, name, r.json()["changed_by"]))
                    else:
                        errors.append((n, r.status_code, r.text))
                r = c.post("/api/project/pickthreshold", json=dict(job=shared[0], threshold=1))
                if r.status_code == 423:
                    refused.append((n, "lease", r.json()["lease"]["name"]))
                c.post("/api/project/lease", json=dict(kind="threshold", job=shared[0], op="release"))
        except Exception as e:                                              # noqa: BLE001 - reported below
            errors.append((n, repr(e)))
    ts = [threading.Thread(target=work, args=(n,)) for n in ("Ana", "Ben")]
    for t in ts:
        t.start()
    for t in ts:
        t.join(300)
    assert not errors, errors
    v = audit.verify(prj, anchors=False)
    assert v["ok"], v["problems"][:5]
    for n, names in made.items():
        assert len(names) == 6
        for name in names:
            e = audit.entries(prj, job=name, action="job.made")[-1]
            assert e["actor"]["login"] == n and prj.job(name).params["requested_by"]["name"] == n
    ch = [(e["actor"]["login"], e["job_id"], e["details"]["changed"]["apix"][1])
          for e in audit.entries(prj, action="job.settings_changed")]
    assert sorted((n, prj.job(name).id, a) for n, name, a in changed) == sorted(ch)
    for name in shared:                                                     # the last accepted change is the job's
        last = [a for n, nm, a in changed if nm == name]
        if last:
            assert prj.job(name).params["apix"] == last[-1]
    assert all(by in ("Ana", "Ben") and by != n for n, what, by in refused)
    assert all(x["status"] == "queued" for x in clients["Ana"].get("/api/project").json()["jobs"])
    for e in audit.entries(prj):
        if e["action"] in ("job.made", "job.queued", "job.settings_changed"):
            assert e["actor"].get("login") in ("Ana", "Ben") and e["actor"].get("auth") == "project_user", e


def test_a_route_missing_from_the_table_is_refused(tmp_path):
    prj = _people(tmp_path)
    app = _app(tmp_path, prj.root)
    app.post("/api/project/not-in-the-table")(lambda: dict(ok=True))       # (a new route someone forgot to list)
    r = _client(app, prj, "Ana").post("/api/project/not-in-the-table", json={})
    assert r.status_code == 403 and "permission table" in r.json()["detail"]


# ------------------------------------------------------------------------------------------------------- fixes
def test_the_user_list_and_keys_are_never_served(tmp_path):
    prj = _people(tmp_path)
    assert not os.path.exists(os.path.join(prj.root, ".celeris", "session_key"))      # the key: outside the project
    users.session_key(prj.root)
    keys = [f for f in os.listdir(users.keys_dir()) if f.endswith(".key")]
    assert keys and all(os.name == "nt" or stat.S_IMODE(os.stat(os.path.join(users.keys_dir(), f)).st_mode) == 0o600 for f in keys)
    app = _app(tmp_path, prj.root)
    cy = _client(app, prj, "Cy")
    for p in (".celeris/users.json", "jobs/../.celeris/users.json", "./.celeris/logins.json", ".catalog-owner.json"):
        r = cy.get("/api/project/file", params=dict(path=p))
        assert r.status_code == 404, (p, r.status_code)
    assert cy.get("/api/project/file?path=%2E%63eleris/users.json").status_code == 404


def test_logins_cannot_be_switched_off_by_removing_the_list(tmp_path):
    import shutil
    prj = _people(tmp_path)
    shutil.rmtree(os.path.join(prj.root, ".celeris"))
    users.forget(prj.root)
    st = users.state(prj.root)
    assert st["on"] and st["missing"] and users.has_users(prj.root)
    os.makedirs(os.path.join(prj.root, ".celeris"))
    with open(users.path(prj.root), "w", encoding="utf-8") as f:                               # an empty list, written by hand
        f.write(json.dumps(dict(users=[])))
    users.forget(prj.root)
    assert users.state(prj.root)["missing"]
    app = _app(tmp_path, prj.root)
    assert _client(app, prj).get("/api/project").status_code == 401


def test_only_the_service_account_changes_the_list(tmp_path, monkeypatch):
    prj = _people(tmp_path)
    monkeypatch.setattr(users, "os_account", lambda: "lab-member")
    with pytest.raises(PermissionError, match="handover"):
        users.add_user(prj, "Mal", "mal-secret-1", role="owner")
    with pytest.raises(PermissionError):
        users.confirm(prj)


def test_wrong_passwords_back_off(tmp_path):
    prj = _people(tmp_path)
    for _ in range(users.FAIL_FREE):
        assert users.authenticate(prj.root, "Eve", "not-hers-123") is None
    assert users.authenticate(prj.root, "Eve", PW["Eve"]) is None             # waits, whatever is sent
    users._fails.clear()
    assert users.authenticate(prj.root, "Eve", PW["Eve"]) is not None


def test_review_fixes_in_the_dashboard(tmp_path):
    prj = _people(tmp_path)
    rv = prj.new_job("ReviewPicks", {}, [], "")
    app = _app(tmp_path, prj.root)
    cy, ben, dee = (_client(app, prj, n) for n in ("Cy", "Ben", "Dee"))
    # a live refinement's pull is an edit, not a read
    r = cy.post("/api/project/modelzone/op", json=dict(job=rv.name, op="live_frame", target=[0, 0, 0]))
    assert r.status_code == 403
    assert cy.post("/api/project/modelzone/op", json=dict(job=rv.name, op="live_frame")).status_code != 403
    # another user's editor lease also holds against a settings change
    assert ben.post("/api/project/lease", json=dict(kind="review", job=rv.name)).json()["ok"]
    assert dee.post("/api/project/settings", json=dict(job=rv.name, settings={})).status_code == 423
    # the account's own presets and workflows: an owner's
    r = ben.post("/api/project/presets/save", json=dict(type="ImportMap", name="x", settings={}, scope="user"))
    assert r.status_code == 403
    assert ben.post("/api/project/workflows/delete", json=dict(name="x", scope="user")).status_code == 403
    # through a reverse proxy nobody is this machine
    plain = Project(str(tmp_path / "plain"))
    app2 = _app(tmp_path / "two", plain.root)
    try:
        local = _client(app2, plain, client=("127.0.0.1", 50000))
    except TypeError:
        pytest.skip("this Starlette's TestClient takes no client address")
    r = local.post("/api/project/people/add", json=dict(name="Ana", password=PW["Ana"], password2=PW["Ana"]),
                   headers={"X-Forwarded-For": "203.0.113.9"})
    assert r.status_code == 403 and not users.has_users(plain.root)


def test_a_project_with_users_opens_only_after_a_login(tmp_path):
    prj = _people(tmp_path)
    from celeris import webapp
    app = webapp.create(str(tmp_path / "wd"), None)
    webapp.stop_background()
    anon = _client(app, prj)
    assert anon.get("/api/project/whoami").status_code == 401
    ben = _client(app, prj, "Ben")
    assert ben.get("/api/project").json()["root"] == prj.root                # opened now, by its user


def test_session_key_on_windows(tmp_path, monkeypatch):
    """Windows has no POSIX mode bits: os.stat reports every file as 0o666, so the owner / mode check of the session
    key must not refuse it there (it did: every login of a project user answered 500). On POSIX the check stays."""
    monkeypatch.setenv("CELERIS_SESSION_KEYS", str(tmp_path / "keys"))
    root = str(tmp_path / "prj")
    os.makedirs(root)
    users._keys.clear()
    k = users.session_key(root)
    p = next((tmp_path / "keys").iterdir())
    os.chmod(p, 0o666)                              # what os.stat shows for any file on Windows
    users._keys.clear()
    if os.name != "nt":
        with pytest.raises(PermissionError):        # POSIX: a key others can read is refused
            users.session_key(root)
        users._keys.clear()
    from celeris import winacl                      # (Windows: the key's own access list instead - winacl, tested on
    monkeypatch.setattr(winacl, "ensure", lambda p: "")     # Windows itself in tests/test_dashboard_start.py)
    monkeypatch.setattr(users.os, "name", "nt")
    assert users.session_key(root) == k             # Windows: the profile folder's ACLs keep it private
    users._keys.clear()


def test_lane_approvals_on_windows(tmp_path, monkeypatch):
    """The approved-lanes file: one others may write approves nothing on POSIX; on Windows (every file reported as
    0o666, the profile guarded by its ACLs) it is read."""
    from celeris import lanes
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path))
    p = lanes.approvals_path()
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"abc": {"name": "x"}}, f)
    os.chmod(p, 0o666)
    if os.name != "nt":
        assert lanes._approvals() == {}
    monkeypatch.setattr(lanes.os, "name", "nt")
    assert lanes._approvals() == {"abc": {"name": "x"}}


def test_a_viewer_cannot_download_the_catalog(tmp_path):
    """project.db (every job's settings with this machine's paths, all rows, in one file) and its backups are served
    only to a role that may edit (access.CATALOG_RULE); a viewer still gets the project's other
    files, and a project without users is served as before."""
    prj = _people(tmp_path)
    os.makedirs(os.path.join(prj.root, "backups"), exist_ok=True)
    with open(os.path.join(prj.root, "backups", "project-20261203-120000.db"), "wb") as f:
        f.write(b"SQLite format 3\0")
    with open(os.path.join(prj.root, "notes.txt"), "w", encoding="utf-8") as f:
        f.write("a file of the project")
    app = _app(tmp_path, prj.root)
    cy, ben = _client(app, prj, "Cy"), _client(app, prj, "Ben")
    for path in ("project.db", "./project.db", "jobs/../project.db", "backups/project-20261203-120000.db"):
        r = cy.get("/api/project/file", params=dict(path=path, download=1))
        assert r.status_code == 403 and "viewer" in r.json()["detail"] and "catalog" in r.json()["detail"], (path, r.text)
        assert ben.get("/api/project/file", params=dict(path=path)).status_code == 200, path
    assert cy.get("/api/project/file", params=dict(path="notes.txt")).text == "a file of the project"
    assert access.catalog_file("project.db-wal") and access.catalog_file("backups/damaged-1/project.db")
    assert not access.catalog_file("jobs/001_import/project.db.txt") and not access.catalog_file("notes.txt")

    bare = Project(str(tmp_path / "bare"))                  # no users: the shared password's rules, unchanged
    app2 = _app(tmp_path, bare.root)
    assert _client(app2, bare).get("/api/project/file", params=dict(path="project.db")).status_code == 200


# ------------------------------------------------------------------------------------------------------- the 2D Session
class _FakeSession:
    """Stands in for session.Session behind the old /api 2D endpoints: load() makes one result r1 and one map m1 at
    once, the other calls answer without any GPU work."""

    def __init__(self, workdir, log=None):
        from types import SimpleNamespace
        from celeris.engine import Params
        self.workdir, self.path, self.clf, self.results, self.maps = workdir, None, None, {}, {}
        self._clf = SimpleNamespace(N=4, _n_loaded=4, devs=["cpu"], B_full=8, apix_full=2.0, bmax=8, history=[],
                                    p=Params(), stop_requested=False)

    def load(self, path, **kw):
        from types import SimpleNamespace
        self.path, self.clf, self.load_args = path, self._clf, {}
        self.results["r1"] = SimpleNamespace(kind="2d", idx=np.arange(4), images=np.ones((2, 8, 8), np.float32),
                                             good=None, info={}, pops=np.array([3.0, 1.0]))
        os.makedirs(os.path.join(self.workdir, "m1"), exist_ok=True)
        with open(os.path.join(self.workdir, "m1", "summary.json"), "w", encoding="utf-8") as f:
            f.write("{}")
        self.maps["m1"] = {}
        return dict(particles=4, source="mrcs")

    def unload(self):
        self.clf = None

    def summary(self, name):
        return dict(name=name)

    def suggest(self, name):
        return [1]

    def sets(self, name, min_p=0.5):
        return dict(good=[0, 1, 2], bad=[3])

    def select(self, name, good):
        return dict(ok=True, good=good)

    def classify(self, name, **kw):
        pass

    def abinitio(self, name, on, **kw):
        pass

    def export(self, name, outdir, **kw):
        return dict(ok=True)


@pytest.fixture
def session2d(monkeypatch):
    """The dashboard's App (st) of the next webapp.create, with _FakeSession behind /api/load."""
    from celeris import session as session_mod
    from celeris import webapp
    made = []

    class App(webapp.App):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)
    monkeypatch.setattr(webapp, "App", App)
    monkeypatch.setattr(session_mod, "Session", _FakeSession)
    return made


def _load_2d(c, tmp_path, st, name="p"):
    stack = tmp_path / f"{name}.mrcs"
    stack.write_bytes(b"")
    r = c.post("/api/load", json=dict(path=str(stack), workdir=str(tmp_path / f"{name}_2d")))
    assert r.status_code == 200, r.text
    t0 = time.time()
    while not st.job.get("done") and time.time() - t0 < 30:
        time.sleep(0.02)
    assert st.job.get("done") and st.job.get("error") is None, st.job
    return str(stack)


S2D_READS = ("/api/status", "/api/live", "/api/result/r1", "/api/result/r1/tile/1.png", "/api/suggest/r1", "/api/sets/r1",
             "/api/map/m1/summary.json", "/api/defaults", "/api/abinitio/defaults")
S2D_MACHINE = ("/api/browse", "/api/peek?path=/x", "/api/discover?path=/x", "/api/recent")
S2D_CHANGES = (("/api/recent", dict(path="/x")), ("/api/load", dict(path="/x")), ("/api/classify", dict(K=2)),
               ("/api/stop", {}), ("/api/continue", dict(name="r1")), ("/api/optimize", dict(K=2, subset=4)),
               ("/api/select", dict(name="r1", good=[1])), ("/api/abinitio", dict(on="r1")),
               ("/api/export", dict(name="r1", outdir="/nonexistent-dir/x")))


def test_session_2d_routes_follow_the_roles(tmp_path, session2d):
    """The old single-dataset 2D endpoints in a project with users: a viewer reads the data set loaded in the project
    (status, live, results, class images, suggestions, sets, maps, the settings' defaults), never the machine's files
    or the account's recent list, and changes nothing (load, classify, stop, continue, optimise, select, ab initio,
    export, the recent list: an editor's); no login: 401. A project without users is served as before."""
    prj = _people(tmp_path)
    app = _app(tmp_path, prj.root)
    st = session2d[-1]
    cy, ben, anon = _client(app, prj, "Cy"), _client(app, prj, "Ben"), _client(app, prj)
    assert cy.post("/api/load", json=dict(path=str(tmp_path))).status_code == 403
    path = _load_2d(ben, tmp_path, st)
    for p in S2D_READS:
        r = cy.get(p)
        assert r.status_code == 200, (p, r.status_code, r.text)
        assert anon.get(p).status_code == 401, p
    s = cy.get("/api/status").json()
    assert s["loaded"] and s["path"] == path and [x["name"] for x in s["results"]] == ["r1"] and s["log"]
    assert cy.get("/api/result/r1/tile/1.png").headers["content-type"] == "image/png"
    for p in S2D_MACHINE:
        r = cy.get(p)
        assert r.status_code == 403 and "viewer" in r.json()["detail"], (p, r.status_code)
        assert ben.get(p).status_code not in (401, 403), p
    for p, body in S2D_CHANGES:
        r = cy.post(p, json=body)
        assert r.status_code == 403 and "viewer" in r.json()["detail"], (p, r.status_code)
        assert anon.post(p, json=body).status_code == 401, p
    for p, body in S2D_CHANGES:
        r = ben.post(p, json=body)
        assert r.status_code not in (401, 403), (p, r.status_code, r.text)
        t0 = time.time()
        while st.job and not st.job.get("done") and time.time() - t0 < 30:
            time.sleep(0.02)
    assert ben.post("/api/select", json=dict(name="r1", good=[1])).json()["good"] == [1]

    bare = Project(str(tmp_path / "bare"))                  # no users: as before, for every route
    app2 = _app(tmp_path / "two", bare.root)
    st2 = session2d[-1]
    c = _client(app2, bare)
    _load_2d(c, tmp_path, st2, name="q")
    for p in S2D_READS + S2D_MACHINE:
        assert c.get(p).status_code == 200, p
    assert c.post("/api/select", json=dict(name="r1", good=[2])).status_code == 200


def test_session_2d_data_stays_in_its_project(tmp_path, session2d):
    """The data set in the dashboard's memory is the dashboard's one 2D slot: one a user of project A loaded is not
    seen or changed from project B (even by B's owner) nor from a project without users; one loaded without a project
    user is not shown to A's users. Loading replaces it (its results stay in its own work folder) and hides the old
    one's log. Before, every route answered with the other project's data set (its path, log, results, class images)."""
    bare = Project(str(tmp_path / "bare"))
    app = _app(tmp_path, bare.root)
    st = session2d[-1]
    a, b = _people(tmp_path / "a"), _people(tmp_path / "b")
    a_ben, a_cy, b_ana, b_ben = (_client(app, p, n) for p, n in ((a, "Ben"), (a, "Cy"), (b, "Ana"), (b, "Ben")))
    for c in (a_ben, b_ana):
        assert c.get("/api/project").status_code == 200              # (each project opened by its own user)
    plain = _client(app, bare)
    path_a = _load_2d(a_ben, tmp_path, st, name="a")
    assert a_cy.get("/api/status").json()["path"] == path_a
    for c in (b_ana, b_ben, plain):
        s = c.get("/api/status")
        assert s.status_code == 200 and s.json()["loaded"] is False and s.json()["log"] == [] and s.json()["job"] is None
        assert path_a not in s.text and "another project" in s.json()["elsewhere"]
        assert c.get("/api/live").json() == dict(running=False, job=None)
        for p in S2D_READS[2:7]:
            r = c.get(p)
            assert r.status_code == 403 and "another project" in r.json()["detail"], (p, r.status_code)
        for p, body in (("/api/select", dict(name="r1", good=[1])), ("/api/stop", {}), ("/api/classify", dict(K=2)),
                        ("/api/export", dict(name="r1", outdir=str(tmp_path / "x")))):
            assert c.post(p, json=body).status_code == 403, p
    assert a_ben.post("/api/select", json=dict(name="r1", good=[1])).status_code == 200    # (its own: still)
    path_b = _load_2d(b_ben, tmp_path, st, name="b")                 # B's editor takes the slot over
    assert b_ana.get("/api/status").json()["path"] == path_b
    s = a_cy.get("/api/status").json()
    assert not s["loaded"] and path_b not in json.dumps(s) and path_a not in json.dumps(s)
    assert a_cy.get("/api/result/r1").status_code == 403
    path_c = _load_2d(plain, tmp_path, st, name="c")                 # loaded without a project user
    assert plain.get("/api/status").json()["path"] == path_c
    assert all(x not in json.dumps(b_ana.get("/api/status").json()) for x in (path_a, path_b, path_c))
    assert b_ana.get("/api/result/r1").status_code == 403
    assert plain.get("/api/result/r1").status_code == 200
