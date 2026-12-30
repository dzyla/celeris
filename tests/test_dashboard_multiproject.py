# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One dashboard serving several projects at once (webapp `serving`, `which_project`; CPU, a few seconds each):
each tab's calls act on its own project, every served project's queue starts jobs, a project with work stays served
after its pages go while an idle one leaves, a restart brings back the served projects with work, refusals (another
site, another dashboard, the cap) hold, and a call naming no project acts on the most recently opened one.

    pytest -q tests/test_dashboard_multiproject.py
"""
import json
import os
import time

import pytest

from celeris import catalogdb, gpulock, scheduler, webapp
from celeris.project import Project


def _project(path):
    return Project(str(path))


def _client(app, root=None):
    from fastapi.testclient import TestClient
    c = TestClient(app)
    if root:
        c.headers["X-Celeris-Project"] = root
    return c


def _wait(fn, timeout):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if fn():
            return True
        time.sleep(0.1)
    return False


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    yield
    webapp.stop_background()


def test_each_tab_acts_on_its_own_project(tmp_path):
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    ta, tb, bare = _client(app, a.root), _client(app, b.root), _client(app)
    assert ta.get("/api/project").json()["root"] == a.root
    assert tb.get("/api/project").json()["root"] == b.root          # B's tab: B joins, A stays
    assert set(app.state.serving) == {a.root, b.root}
    assert bare.get("/api/project").json()["root"] == a.root         # naming none: the one opened last (A: B joined
    assert tb.post("/api/project/open", json={"root": b.root}).status_code == 200      # by a page's call); B opened
    assert bare.get("/api/project").json()["root"] == b.root
    assert ta.get("/api/project").json()["root"] == a.root           # A's tab: still A, no refusal
    a0 = a.new_job("Select", {}, [], "a_first")
    ja = a.new_job("Select", {}, [], "a_job")               # (A's job 2: B has no job 2)
    jb = b.new_job("Select", {}, [], "b_job")
    assert [j["name"] for j in ta.get("/api/project").json()["jobs"]] == [a0.name, ja.name]
    assert [j["name"] for j in tb.get("/api/project").json()["jobs"]] == [jb.name]
    assert ta.get("/api/project/job", params={"job": "2"}).status_code == 200
    assert tb.get("/api/project/job", params={"job": "2"}).status_code == 404    # A's job is not B's
    # a change in each tab lands in its own project
    assert tb.post("/api/project/final", json={"job": "2", "final": True}).status_code == 404
    assert ta.post("/api/project/final", json={"job": "2", "final": True}).json()["finals"] == [ja.name]
    assert tb.post("/api/project/final", json={"job": "1", "final": True}).json()["finals"] == [jb.name]
    d = bare.get("/api/projects/served").json()
    assert [p["root"] for p in d["served"]] == [b.root, a.root] and d["served"][0]["recent"]
    assert bare.get("/api/projects").json()["current"] == b.root
    assert ta.get("/api/projects").json()["current"] == a.root


def test_tutorial_start_at_project_limit_creates_nothing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from celeris import tutorial

    monkeypatch.setenv("CELERIS_MAX_PROJECTS", "1")
    monkeypatch.setattr(tutorial.shutil, "disk_usage", lambda p: SimpleNamespace(free=10**15))
    started = []
    monkeypatch.setattr(tutorial, "start_download", started.append)
    a = _project(tmp_path / "a")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    target = tmp_path / "tutorial"
    result = _client(app).post("/api/tutorials/start", json={"name": "betagal", "root": str(target)})
    assert result.status_code == 409
    assert not started
    assert not target.exists()


def test_tutorial_starts_after_the_project_is_served(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from celeris import tutorial

    monkeypatch.setattr(tutorial.shutil, "disk_usage", lambda p: SimpleNamespace(free=10**15))
    app = webapp.create(str(tmp_path / "web"))
    target = str(tmp_path / "tutorial")

    def start(root):
        assert root in app.state.serving
        assert tutorial.read_state(root)["dataset"] == "betagal"
        return {"phase": "starting"}

    monkeypatch.setattr(tutorial, "start_download", start)
    result = _client(app).post("/api/tutorials/start", json={"name": "betagal", "root": target})
    assert result.status_code == 200
    assert result.json() == {"root": target, "download": {"phase": "starting"}}


def test_both_queues_start_jobs(tmp_path, monkeypatch):
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    started = []

    class Done:
        pid = 0

        def wait(self, timeout=None):
            return 0

    def fake_start(prj, j, **kw):                      # (the queue's own step: a job process, here none)
        prj.set_status(j, "running")
        prj.set_status(prj.job(j.id), "finished", dict(n=0))
        started.append((prj.root, j.name))             # (after the finish: the test's wait reads the status next)
        return Done()
    monkeypatch.setattr(scheduler, "start", fake_start)
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "0")          # (no nvidia-smi: the queue's GPU list at once)
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    assert _client(app).post("/api/project/open", json={"root": b.root}).status_code == 200
    qa = a.new_job("Select", {}, [], "queued_a")
    qb = b.new_job("Select", {}, [], "queued_b")
    a.set_status(qa, "queued")
    b.set_status(qb, "queued")
    assert _wait(lambda: {(a.root, qa.name), (b.root, qb.name)} <= set(started), 40), started
    assert a.job(qa.id).status == "finished" and b.job(qb.id).status == "finished"


def test_work_keeps_a_project_served_and_an_idle_one_leaves(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_PROJECT_KEEP_S", "0")
    a, b, c_ = _project(tmp_path / "a"), _project(tmp_path / "b"), _project(tmp_path / "c")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    bare = _client(app)
    for p in (b, c_):
        assert bare.post("/api/project/open", json={"root": p.root}).status_code == 200
    q = b.new_job("Class2D", {}, [], "waits")              # B has a queued job (its input never comes: it waits)
    b.set_status(q, "queued")
    app.state.sweep_served()
    # A: idle, asked about by nobody since -> leaves; B: a queued job -> stays; C: the most recent -> stays
    assert set(app.state.serving) == {b.root, c_.root}
    r = bare.post("/api/project/close", json={"root": b.root})
    assert r.status_code == 409 and "queued" in r.json()["detail"]       # work: closed only when asked to force
    assert bare.post("/api/project/close", json={"root": b.root, "force": True}).status_code == 200
    assert set(app.state.serving) == {c_.root}
    # closed by hand: a page's poll does not open it again, an open does
    r = _client(app, b.root).get("/api/project")
    assert r.status_code == 409 and r.headers.get("X-Celeris-Project-Closed") == "1"
    assert bare.post("/api/project/open", json={"root": b.root}).status_code == 200
    assert _client(app, b.root).get("/api/project").json()["root"] == b.root


def test_a_live_session_keeps_a_project_served(tmp_path, monkeypatch):
    from celeris import livesession
    monkeypatch.setenv("CELERIS_PROJECT_KEEP_S", "0")
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    ticks = []
    monkeypatch.setattr(livesession.ticker, "tick", lambda prj, log=print, **kw: (ticks.append(prj.root), [])[1])
    monkeypatch.setattr(livesession.state, "running_stages", lambda prj: ["motion"] if prj.root == a.root else [])
    for p in (a, b):
        with open(os.path.join(p.root, "live.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(stages={}), fh)
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    assert _client(app).post("/api/project/open", json={"root": b.root}).status_code == 200
    app.state.sweep_served()
    assert set(app.state.serving) == {a.root, b.root}      # A: a running Live session; B: the most recent
    assert _wait(lambda: {a.root, b.root} <= set(ticks), 25), ticks      # both sessions tick


def test_the_cap_refuses_one_more_unless_one_is_idle(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_MAX_PROJECTS", "2")
    a, b, c_ = _project(tmp_path / "a"), _project(tmp_path / "b"), _project(tmp_path / "c")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    bare = _client(app)
    assert bare.post("/api/project/open", json={"root": b.root}).status_code == 200
    q = a.new_job("Class2D", {}, [], "waits")
    a.set_status(q, "queued")                              # (A has work: it does not leave for C)
    r = bare.post("/api/project/open", json={"root": c_.root})
    assert r.status_code == 409 and "CELERIS_MAX_PROJECTS" in r.json()["detail"]
    r = _client(app, c_.root).get("/api/project")          # (a page's call: refused the same)
    assert r.status_code == 409
    a.set_status(a.job(q.id), "cancelled")
    app.state.serving[a.root].asked = time.monotonic() - 3600     # (no page asked about A for an hour)
    assert bare.post("/api/project/open", json={"root": c_.root}).status_code == 200
    assert set(app.state.serving) == {b.root, c_.root}


def test_refusals_still_hold_for_a_second_project(tmp_path, monkeypatch):
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    # another site's link or image naming B: never opened by it
    r = _client(app).get("/api/project", headers={"X-Celeris-Project": b.root, "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 409 and r.headers.get("X-Celeris-Project-Closed") and b.root not in app.state.serving
    r = _client(app).get("/api/project/file", params={"path": "x.png", "project": b.root},
                         headers={"Sec-Fetch-Site": "same-site"})
    assert r.status_code == 409 and b.root not in app.state.serving
    # another dashboard of this machine serves B: refused, not served here
    monkeypatch.setattr(catalogdb, "other_dashboard",
                        lambda root: dict(pid=1, host=catalogdb._host(), url="http://127.0.0.1:1/project")
                        if os.path.abspath(root) == b.root else None)
    r = _client(app, b.root).get("/api/project")
    assert r.status_code == 409 and "another dashboard" in r.json()["detail"]
    assert b.root not in app.state.serving
    assert _client(app, a.root).get("/api/project").json()["root"] == a.root      # A unaffected


def test_a_claim_taken_meanwhile_serves_nothing(tmp_path, monkeypatch):
    """served=True: a second project joins only once claimed - another dashboard that claims it first wins."""
    monkeypatch.setenv(webapp.PORT_ENV, "18791")
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root, served=True, port=18791)
    mine = lambda r: (catalogdb._read_json(os.path.join(r, catalogdb.OWNER)) or {}).get("pid") == os.getpid()   # noqa: E731
    assert mine(a.root)
    orig = catalogdb.claim
    monkeypatch.setattr(catalogdb, "claim", lambda root, *k, **kw: (False, "taken") if os.path.abspath(root) == b.root
                        else orig(root, *k, **kw))
    r = _client(app, b.root).get("/api/project")
    assert r.status_code == 409 and b.root not in app.state.serving
    monkeypatch.setattr(catalogdb, "claim", orig)
    assert _client(app, b.root).get("/api/project").json()["root"] == b.root
    assert mine(a.root) and mine(b.root)


@pytest.mark.skipif(os.name == "nt", reason="no GPU ledger on Windows (docs/portability.md)")
def test_tickets_of_every_served_project_are_kept(tmp_path, monkeypatch):
    """forget_other_tickets keeps the tickets of each project given and drops the rest (before: one project's)."""
    monkeypatch.setenv("CELERIS_GPU_LOCKS", str(tmp_path / "locks"))
    a, b, c_ = _project(tmp_path / "a"), _project(tmp_path / "b"), _project(tmp_path / "c")
    led = gpulock.ledger()
    assert led is not None
    keys = {p.root: gpulock.job_key(p.root, 1) for p in (a, b, c_)}
    for p in (a, b, c_):
        with led._gate():
            led._ticket(keys[p.root], dict(job="x", root=p.root))
    scheduler.forget_other_tickets([a, b])
    assert keys[a.root] in led._tickets and keys[b.root] in led._tickets and keys[c_.root] not in led._tickets
    scheduler.forget_other_tickets([])
    assert not [k for k in led._tickets if not k.startswith("proc")]


def test_a_restart_brings_back_the_served_projects_with_work(tmp_path, monkeypatch):
    """This host and port's record brings back the served projects with queued / waiting / running jobs or a
    running Live session after an unclean end (a crash) or a --replace of that dashboard - not after an orderly stop
    (a later start, even days after, must not start their queued jobs by itself); an update's restart state does too;
    an idle project stays closed."""
    a, b, c_ = _project(tmp_path / "a"), _project(tmp_path / "b"), _project(tmp_path / "c")
    q = b.new_job("Class2D", {}, [], "waits")
    b.set_status(q, "queued")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root, port=18792)
    bare = _client(app)
    for p in (b, c_):
        assert bare.post("/api/project/open", json={"root": p.root}).status_code == 200
    webapp.stop_background()                               # (an orderly stop: the record is marked clean)
    rec_path, = (tmp_path / "web").glob("served-*-18792.json")
    with open(rec_path, encoding="utf-8") as fh:
        rec = json.load(fh)
    assert rec["projects"] == [b.root] and rec["clean"]
    app2 = webapp.create(str(tmp_path / "web"), port=18792)       # a later start on the same port, no --project
    assert set(app2.state.serving) == set()
    webapp.stop_background()
    with open(rec_path, "w", encoding="utf-8") as fh:              # an unclean end (no orderly stop marked it)
        json.dump(dict(rec, clean=False), fh)
    app3 = webapp.create(str(tmp_path / "web"), port=18792)
    assert set(app3.state.serving) == {b.root}
    webapp.stop_background()
    with open(rec_path, "w", encoding="utf-8") as fh:              # --replace of that dashboard: its projects come back
        json.dump(dict(rec, clean=True, pid=424242), fh)
    monkeypatch.setattr("celeris.webapp_start.REPLACED", {424242})
    app4 = webapp.create(str(tmp_path / "web"), port=18792)
    assert set(app4.state.serving) == {b.root}
    webapp.stop_background()
    # an update's restart: its state names the open project and the others with work
    from celeris import selfupdate
    monkeypatch.setattr(selfupdate, "take_restart_state",
                        lambda: dict(project=c_.root, projects=[b.root, a.root], auto_select={b.root: True}))
    monkeypatch.setattr(selfupdate, "adopt_children", lambda cb: None)
    app5 = webapp.create(str(tmp_path / "web2"))
    assert set(app5.state.serving) == {b.root, c_.root}     # (A: no work - not brought back)
    assert _client(app5).get("/api/project").json()["root"] == c_.root
    assert app5.state.serving[b.root].auto_select


def test_update_state_names_every_served_project_with_work(tmp_path):
    a, b, c_ = _project(tmp_path / "a"), _project(tmp_path / "b"), _project(tmp_path / "c")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    bare = _client(app)
    for p in (b, c_):
        assert bare.post("/api/project/open", json={"root": p.root}).status_code == 200
    q = a.new_job("Class2D", {}, [], "waits")
    a.set_status(q, "queued")
    d = app.state.updates.hooks["state"]()
    assert d["project"] == c_.root and d["projects"] == [a.root]
    assert set(d["auto_select"]) == {a.root, b.root, c_.root}


def test_an_exec_restart_gives_back_the_claims_it_does_not_carry(tmp_path, monkeypatch):
    """An update's restart (exec: same pid and start time) carries the most recent project and those with work; the
    others leave first, their claims given back - else their owner records would name the restarted dashboard for
    ever and every other dashboard would be refused them."""
    monkeypatch.setenv(webapp.PORT_ENV, "18793")
    a, b, c_ = _project(tmp_path / "a"), _project(tmp_path / "b"), _project(tmp_path / "c")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root, served=True, port=18793)
    bare = _client(app)
    for p in (b, c_):
        assert bare.post("/api/project/open", json={"root": p.root}).status_code == 200
    q = b.new_job("Class2D", {}, [], "waits")
    b.set_status(q, "queued")
    mine = lambda r: (catalogdb._read_json(os.path.join(r, catalogdb.OWNER)) or {}).get("pid") == os.getpid()   # noqa: E731
    assert mine(a.root) and mine(b.root) and mine(c_.root)
    d = app.state.updates.hooks["state"]()
    assert d["project"] == c_.root and d["projects"] == [b.root]
    assert mine(a.root)                                               # (only computed: nothing given back yet)
    app.state.updates.hooks["release"](d)                             # (right before the exec, once the guard runs)
    assert not mine(a.root) and mine(b.root) and mine(c_.root)        # (A: idle, not carried - released)
    assert set(app.state.serving) == {b.root, c_.root}


def _people(tmp_path):
    from celeris import users
    a = _project(tmp_path / "a")
    users.add_user(a, "Ana", "ana-secret-1")
    b = _project(tmp_path / "b")
    users.add_user(b, "Zed", "zed-secret-1")
    return a, b


def _login(app, prj, name, pw):
    from fastapi.testclient import TestClient
    c = TestClient(app, raise_server_exceptions=False)
    c.headers["X-Celeris-Project"] = prj.root
    r = c.post("/login?project=" + prj.root, data=dict(user=name, password=pw, next="/project"), follow_redirects=False)
    assert r.status_code == 303, r.text
    return c


def test_open_and_close_need_rights_in_that_project(tmp_path):
    """Open / close must not take the most recent project's users as their subject - otherwise Zed (B's owner, no
    account in A) force-closes A with a queued job, and the project lists show every served project to the most recent
    one's users. Checked: the subject is the project opened / closed (?root=), a project with
    users opened or closed without naming it needs the OS account, and the lists show only what the requester may see."""
    a, b = _people(tmp_path)
    app = webapp.create(str(tmp_path / "wd"), a.root)
    webapp.stop_background()
    ana, zed = _login(app, a, "Ana", "ana-secret-1"), _login(app, b, "Zed", "zed-secret-1")
    assert ana.get("/api/project").json()["root"] == a.root
    assert zed.get("/api/project").json()["root"] == b.root          # (B: opened by Access after Zed's login)
    q = a.new_job("Select", {}, [], "ajob")
    a.set_status(q, "queued")
    # Zed may not close A: named (?root=A: no login of his there) or not (the OS account only)
    r = zed.post("/api/project/close?root=" + a.root, json={"root": a.root, "force": True})
    assert r.status_code == 401 and r.json().get("login")
    assert zed.post("/api/project/close", json={"root": a.root, "force": True}).status_code == 403
    assert zed.post("/api/project/close?root=" + b.root, json={"root": a.root}).status_code == 400
    assert a.root in app.state.serving
    # Ana may not open (or close) B; Zed may open his own
    assert ana.post("/api/project/open?root=" + b.root, json={"root": b.root}).status_code == 401
    assert ana.post("/api/project/open", json={"root": b.root}).status_code == 403
    assert zed.post("/api/project/open?root=" + b.root, json={"root": b.root}).status_code == 200
    # each sees only the served projects it may see; the most recent project's users are not everyone's subject
    assert [p["root"] for p in zed.get("/api/projects/served").json()["served"]] == [b.root]
    assert [p["root"] for p in ana.get("/api/projects/served").json()["served"]] == [a.root]
    assert zed.get("/api/projects").json()["open"] == [b.root]
    assert ana.get("/api/projects").json()["open"] == [a.root]
    # Ana closes her own project (with its queued job: force)
    assert ana.post("/api/project/close?root=" + a.root, json={"root": a.root}).status_code == 409
    assert ana.post("/api/project/close?root=" + a.root, json={"root": a.root, "force": True}).status_code == 200
    assert set(app.state.serving) == {b.root}


def test_a_read_of_another_project_never_serves_it(tmp_path):
    """Access opened the project of any login subject not served - GET /api/project?root=B (a read of another
    project's list, which stays closed) served and claimed B and started its queue. Now only the page's own project
    of an /api/project* call is opened after its login."""
    a, b = _people(tmp_path)
    c_ = _project(tmp_path / "c")
    app = webapp.create(str(tmp_path / "wd"), c_.root)
    webapp.stop_background()
    from fastapi.testclient import TestClient
    zed = TestClient(app, raise_server_exceptions=False)
    r = zed.post("/login?project=" + b.root, data=dict(user="Zed", password="zed-secret-1", next="/project"),
                 follow_redirects=False)
    assert r.status_code == 303
    assert app.state.leave(b.root, "test")                            # (the login served B: closed again for the read)
    r = zed.get("/api/project", params={"root": b.root})
    assert r.status_code == 200 and r.json()["root"] == b.root
    assert b.root not in app.state.serving
    r = zed.get("/api/project", params={"root": a.root})          # (a project with users he has no login in)
    assert r.status_code == 401 and a.root not in app.state.serving
    zed.headers["X-Celeris-Project"] = b.root                   # his page's own project: opened after the login
    assert zed.get("/api/project/queue").status_code == 200 and b.root in app.state.serving


def test_a_request_keeps_its_project_through_every_layer(tmp_path, monkeypatch):
    """A request naming no project was checked against A (Access, the logins) and its handler then asked for
    the most recent project again - an open of B by another tab in between made it act on B. The project is fixed
    once per request (_PinProject)."""
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    bare = _client(app)
    real = webapp.login_name
    opened = []

    def meanwhile(req):                                    # (a middleware layer: another tab opens B now)
        if not opened:
            opened.append(app.state.serve(b.root, recent=True))
        return real(req)
    monkeypatch.setattr("celeris.webapp_security.login_name", meanwhile)
    assert bare.get("/api/project").json()["root"] == a.root     # checked against A, answered for A
    assert opened == ["ok"]
    assert bare.get("/api/project").json()["root"] == b.root     # (the next request: B, opened last)


def test_the_sweep_and_the_queue_look_again_under_the_lock(tmp_path, monkeypatch):
    """The sweep weighed a project and then let it leave without looking again (a page asking meanwhile lost
    it); a queue pass begun before a close could still start one of its jobs after the claim was given back; projects
    not served shared one record of runs."""
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    bare = _client(app)
    assert bare.post("/api/project/open", json={"root": b.root}).status_code == 200
    t = time.monotonic()
    while time.monotonic() == t:                    # (Windows' clock moves every 16 ms: the request must read a later time)
        time.sleep(0.001)
    assert _client(app, a.root).get("/api/project").status_code == 200          # A asked about after t
    assert not app.state.leave(a.root, "sweep", if_asked_before=t)
    assert not app.state.leave(b.root, "sweep", if_asked_before=time.monotonic())   # (the most recent: stays)
    assert app.state.leave(a.root, "sweep", if_asked_before=time.monotonic())
    started = []
    monkeypatch.setattr(scheduler, "start", lambda prj, j, **kw: started.append(j.name))
    j = a.new_job("Select", {}, [], "late")
    a.set_status(j, "queued")
    assert app.state.launch_served(a, a.job(j.id), device="cpu", kind="cpu") is None and not started
    assert app.state.runs_of(a.root) is not app.state.runs_of(tmp_path / "x")


def test_a_project_users_browser_gets_its_page_with_a_dashboard_password(tmp_path):
    """A dashboard with its own password serving A (no users) and a project B with users: B's user (no dashboard
    password) logs in at /login?project=B - the login serves B (as an open) - and lands on /project?project=B; the
    page's files load, the page adopts B (served and visible to that login) and the user sees only B; the account sees
    A only (no login of B); B's user can neither close A nor read /docs, /openapi.json or change the update settings
    (the dashboard's own password)."""
    from fastapi.testclient import TestClient
    from celeris import users
    a = _project(tmp_path / "a")
    b = _project(tmp_path / "b")
    users.add_user(b, "Zed", "zed-secret-1")
    app = webapp.create(str(tmp_path / "wd"), a.root, password="dash-pw-1")
    webapp.stop_background()
    zed = TestClient(app, raise_server_exceptions=False)
    assert zed.get("/web/dash.js").status_code == 401                 # (no login of anything served yet)
    r = zed.post("/login?project=" + b.root, data=dict(user="Zed", password="zed-secret-1", next="/project"),
                 follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/project?project=")
    assert b.root in app.state.serving                                # (served by the login)
    page = "http://testserver" + r.headers["location"]
    assert zed.get(r.headers["location"]).status_code == 200
    assert zed.get("/web/dash.js", headers={"Referer": page}).status_code == 200
    d = zed.get("/api/projects/served", headers={"X-Celeris-Project": b.root}).json()
    assert d["adopt"] and [p["root"] for p in d["served"]] == [b.root]
    zed.headers["X-Celeris-Project"] = b.root
    assert zed.get("/api/project").json()["root"] == b.root
    assert zed.get("/web/dash.js").status_code == 200                # (B served: its login opens the page's files)
    assert zed.post("/api/project/close", json={"root": a.root}).status_code == 401
    for u in ("/docs", "/openapi.json"):
        assert zed.get(u, follow_redirects=False).status_code in (401, 303), u
    r = zed.post("/api/project/update/setting", json={"auto": False}, headers={"X-Celeris-Update": "1"})
    assert r.status_code == 401
    acct = TestClient(app, raise_server_exceptions=False, headers={"X-Celeris-Password": "dash-pw-1"})
    assert [p["root"] for p in acct.get("/api/projects/served").json()["served"]] == [a.root]
    assert acct.get("/openapi.json").status_code == 200
    d = acct.get("/api/projects/served", headers={"X-Celeris-Project": a.root}).json()
    assert d["adopt"]
    other = _project(tmp_path / "c")                                  # (not served, no users: never adopted)
    assert not acct.get("/api/projects/served", headers={"X-Celeris-Project": other.root}).json()["adopt"]


def test_a_link_naming_a_users_project_not_served_never_opens_it(tmp_path):
    """/project?project=X from another site's link, the browser holding a login of X (a project with
    users, not served): the page must not adopt X (its next call would open X); only an explicit open (or a login typed
    for X) serves it."""
    a, b = _people(tmp_path)
    c_ = _project(tmp_path / "c")
    app = webapp.create(str(tmp_path / "wd"), c_.root)
    webapp.stop_background()
    zed = _login(app, b, "Zed", "zed-secret-1")
    assert app.state.leave(b.root, "test")                            # (B served by the login: closed again)
    d = zed.get("/api/projects/served", headers={"X-Celeris-Project": b.root}).json()
    assert not d["adopt"] and b.root not in app.state.serving
    assert zed.post("/api/project/open?root=" + b.root, json={"root": b.root}).status_code == 200
    assert zed.get("/api/projects/served", headers={"X-Celeris-Project": b.root}).json()["adopt"]


def test_updates_need_the_dashboard_not_the_most_recent_project(tmp_path):
    """/api/project/update* must not take the most recent project as its subject - B's user could then change the
    update settings once B was the most recent, and A's owner would get B's login. No project is the subject; with served
    projects with users a change needs the dashboard's own rights (or the dashboard right in every such project)."""
    a, b = _people(tmp_path)
    app = webapp.create(str(tmp_path / "wd"), a.root)
    webapp.stop_background()
    ana, zed = _login(app, a, "Ana", "ana-secret-1"), _login(app, b, "Zed", "zed-secret-1")
    assert zed.post("/api/project/open?root=" + b.root, json={"root": b.root}).status_code == 200
    hd = {"X-Celeris-Update": "1"}
    for c in (ana, zed):                                              # (each has the right in one project only)
        r = c.post("/api/project/update/setting", json={"auto": False}, headers=hd)
        assert r.status_code == 403, r.text
        r = c.get("/api/project/update")
        assert r.status_code == 200 and not r.json().get("login")       # (the status: no login asked of anyone)


def test_a_close_waits_for_a_start_under_way_without_holding_the_lock(tmp_path, monkeypatch):
    """The queue's starts must not run inside switch_lock (every open, close and scoped task would wait). A start
    runs outside it with the project marked starting; a close waits for it, then nothing more starts."""
    import threading
    a, b, c_ = _project(tmp_path / "a"), _project(tmp_path / "b"), _project(tmp_path / "c")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    bare = _client(app)
    assert bare.post("/api/project/open", json={"root": b.root}).status_code == 200
    entered, release, started = threading.Event(), threading.Event(), []

    class Done:
        pid = 0

        def wait(self, timeout=None):
            return 0

    def slow_start(prj, j, **kw):
        entered.set()
        release.wait(10)
        started.append(j.name)
        return Done()
    monkeypatch.setattr(scheduler, "start", slow_start)
    j = a.new_job("Select", {}, [], "slow")
    th = threading.Thread(target=lambda: app.state.launch_served(a, a.job(j.id), device="cpu", kind="cpu"))
    th.start()
    assert entered.wait(10)
    t0 = time.monotonic()
    assert bare.post("/api/project/open", json={"root": c_.root}).status_code == 200    # (not behind the start)
    assert time.monotonic() - t0 < 3.0
    out = {}
    tc = threading.Thread(target=lambda: out.setdefault("left", app.state.leave(a.root, "closed")))
    tc.start()
    time.sleep(0.5)
    assert "left" not in out and a.root in app.state.serving          # (the close waits for the start under way)
    release.set()
    th.join(10)
    tc.join(10)
    assert out["left"] and started == [j.name] and a.root not in app.state.serving
    j2 = a.new_job("Select", {}, [], "after")
    assert app.state.launch_served(a, a.job(j2.id), device="cpu", kind="cpu") is None and started == [j.name]


def test_a_login_typed_for_a_closed_project_opens_it_again(tmp_path):
    """A project closed here by hand is not opened again by a page's call; a login typed for it is an explicit open."""
    a, b = _people(tmp_path)
    c_ = _project(tmp_path / "c")
    app = webapp.create(str(tmp_path / "wd"), c_.root)
    webapp.stop_background()
    zed = _login(app, b, "Zed", "zed-secret-1")
    assert b.root in app.state.serving                                # (the login served B)
    assert zed.post("/api/project/close?root=" + b.root, json={"root": b.root}).status_code == 200
    r = zed.get("/api/project")
    assert r.status_code == 409 and r.headers.get("X-Celeris-Project-Closed") and b.root not in app.state.serving
    _login(app, b, "Zed", "zed-secret-1")
    assert b.root in app.state.serving


@pytest.mark.skipif(os.name == "nt", reason="Windows deletes and renames no open catalog")
def test_a_served_project_deleted_under_the_dashboard_leaves_and_is_not_made_again(tmp_path):
    """A served project whose folder is deleted (a cleanup while the dashboard runs): the project list and the update
    dialog's list still answer, the sweep closes it, and nothing - the queue, the catalog's care, a Project object kept
    from before - writes an empty catalog back into the deleted folder. Before: a read-write connection re-made a 0-byte
    project.db there, the catalog check at open read it into memory and raised MemoryError, and /api/projects/served
    (the version dialog's "what is running" list) answered 500."""
    import shutil
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    ta, tb = _client(app, a.root), _client(app, b.root)
    assert tb.get("/api/project").json()["root"] == b.root
    assert ta.post("/api/project/open", json={"root": a.root}).status_code == 200
    b.new_job("Select", {}, [], "b_job")
    shutil.rmtree(b.root)
    with pytest.raises(catalogdb.CatalogRefused, match="gone"):     # the Project kept from before: refused, no file
        b.new_job("Select", {}, [], "after")
    assert not os.path.exists(b.root)
    r = ta.get("/api/projects/served")
    assert r.status_code == 200, r.text
    assert {p["root"]: p["missing"] for p in r.json()["served"]}.get(b.root, True) is True
    app.state.sweep_served()
    assert b.root not in app.state.serving
    assert not os.path.exists(b.root)
    assert ta.get("/api/projects/served").status_code == 200


def test_an_empty_catalog_file_is_checked_without_a_memory_error(tmp_path):
    """A 0-byte project.db (left by an older version in a deleted project's folder): the check at open reads no data;
    it must not hand SQLite an empty image (MemoryError on a network file system's in-memory path)."""
    root = tmp_path / "stub"
    root.mkdir()
    (root / "project.db").write_bytes(b"")
    assert catalogdb._check_in_memory(str(root / "project.db"), False, 5.0) in (None, [])
    assert catalogdb.check_on_open(str(root)) == []


def test_a_status_written_after_the_folder_came_back_makes_no_catalog(tmp_path):
    """The usual way the stub appeared: the folder deleted, a job's process (or the queue's reaper) makes a folder in it
    again (a log, job.out) and then writes its status through Project.transaction(): no empty catalog is made there."""
    import shutil
    p = _project(tmp_path / "p")
    j = p.new_job("Select", {}, [], "x")
    shutil.rmtree(p.root)
    os.makedirs(os.path.join(p.root, "backups"))
    with pytest.raises(catalogdb.CatalogRefused, match="gone"):
        p.set_status(j, "failed")
    assert not os.path.exists(os.path.join(p.root, "project.db"))


def test_a_stub_catalog_is_not_served_as_a_project_and_a_mount_fault_closes_nothing(tmp_path, monkeypatch):
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    stub = tmp_path / "stub"
    (stub / "backups").mkdir(parents=True)
    (stub / "project.db").write_bytes(b"")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    ta = _client(app, a.root)
    assert ta.post("/api/project/open", json={"root": str(stub)}).status_code == 404
    assert not (stub / "jobs").exists() and (stub / "project.db").stat().st_size == 0   # not made into a project
    assert ta.get("/api/projects/served").status_code == 200
    assert _client(app, b.root).post("/api/project/open", json={"root": b.root}).status_code == 200   # (B the most
    assert a.root in app.state.serving                                                # recent: A may be swept)
    real_stat = os.stat

    def flaky(path, *k, **kw):                       # a network mount's passing fault on A's catalog
        if str(path).startswith(a.root):
            raise OSError(107, "Transport endpoint is not connected")
        return real_stat(path, *k, **kw)
    monkeypatch.setattr(os, "stat", flaky)
    app.state.sweep_served()
    monkeypatch.setattr(os, "stat", real_stat)
    assert a.root in app.state.serving


def test_a_switch_in_the_browser_asks_together_and_keeps_projects_apart(tmp_path, monkeypatch):
    """The header's switch to a served project in a real page (headless Chromium; skipped without playwright): the open,
    the job list, the queue and the home overview are asked at once, not one after another; a switch back draws that
    project's last list in the same moment, and a switch to one not seen yet clears the last one's queue; a job page of
    a job named alike in two projects (001_select_s0) never shows the other project's payload (A's is finished, B's
    failed)."""
    import socket
    import threading
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    import uvicorn
    monkeypatch.setenv("CELERIS_WEB_NO_PASSWORD", "1")
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    for prj, n, first in ((a, 3, "finished"), (b, 2, "failed")):
        for i in range(n):
            prj.set_status(prj.new_job("Select", {}, [], f"s{i}"), first if i == 0 else "finished", dict(n=i))
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    with socket.socket() as s_:
        s_.bind(("127.0.0.1", 0))
        port = s_.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    assert _wait(lambda: srv.started, 20)
    url = f"http://127.0.0.1:{port}"
    try:
        _client(app, b.root).post("/api/project/open", json={"root": b.root})
        with sync_playwright() as pw:
            try:
                br = pw.chromium.launch()
            except Exception as e:                      # noqa: BLE001 - no browser installed
                pytest.skip(f"no browser: {e}")
            try:
                pg = br.new_page()
                errors = []
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.goto(f"{url}/project?project={a.root}")
                pg.wait_for_function("typeof openProject === 'function' && projectLoaded && jobs.length === 3 "
                                     "&& servedList.length === 2", timeout=30000)
                name = pg.evaluate("jobs.find(j => j.id === 1).name")
                pg.evaluate("n => showJob(n)", name)
                state = "(document.querySelector('#main .jhead .state') || {}).textContent || ''"
                pg.wait_for_function(f"current === {json.dumps(name)} && ({state}).includes('finished')", timeout=20000)
                asked, done, mine = [], [], []
                # only the requests asked from here on: a request in flight before (a font, a poll) that ended
                # during the switch read as "the first answer came before anything was asked"
                pg.on("request", lambda r: (mine.append(r), asked.append(r.url.split("?")[0].replace(url, ""))))
                pg.on("requestfinished", lambda r: done.append((len(asked), r.url.split("?")[0].replace(url, "")))
                      if any(r is m for m in mine) else None)
                # B never seen in this tab: A's queue (a running job made up here) is not left clickable under B
                left = pg.evaluate("""r => { queue.running = ['009_select_a_only']; renderPulse(); renderQueue();
                    openProject(r); return [queue.running.length, document.querySelector('#pulse').textContent]; }""", b.root)
                assert left[0] == 0 and "009" not in left[1], left
                pg.wait_for_function(f"PROJECT === {json.dumps(b.root)} && jobs.length === 2 && "
                                     "document.querySelector('#homeoverview .homehead')", timeout=20000)
                first = done[0][0]                      # requests asked before the first answer came
                assert {"/api/project/open", "/api/project", "/api/project/queue",
                        "/api/project/overview"} <= set(asked[:first]), (asked, done)
                # B's job of the same name: never A's payload on the page while B's comes
                seen = pg.evaluate("""async ([n, state]) => { const out = []; showJob(n);
                    for (let i = 0; i < 40; i++) { out.push(eval(state)); await new Promise(r => setTimeout(r, 10)); }
                    return out; }""", [name, state])
                assert not any("finished" in t for t in seen) and "failed" in seen[-1], seen
                # back to A: its last list drawn at once (in the call itself), then the fresh one
                now = pg.evaluate("r => { openProject(r); return [document.querySelector('#pname').textContent, "
                                  "document.querySelectorAll('#list .job').length]; }", a.root)
                assert now == ["a", 3]
                pg.wait_for_function(f"PROJECT === {json.dumps(a.root)} && document.querySelector('#homeoverview .homehead')",
                                     timeout=20000)
                # a job's kept micrograph rows are dropped by project + name (forgetMics: TemplateMatch's Apply)
                assert pg.evaluate("""n => { micsKept.set(ofProject(n), {rev: 1, by: new Map()}); forgetMics(n);
                    return micsKept.has(ofProject(n)); }""", name) is False
                assert not errors, errors
            finally:
                br.close()
    finally:
        srv.should_exit = True
        th.join(10)


def test_a_status_handed_over_by_the_job_is_written_not_failed(tmp_path, monkeypatch):
    """A job whose own process could not write "finished" (the catalog refused it: a repair,
    a WAL catalog leaving WAL) hands the status over in its folder and exits. The thread waiting for the process then
    saw the row still running and wrote "failed: the job's process ended (exit code 0)" over it - the reaper, which
    takes a hand-over, never looked at the row again."""
    import socket
    import subprocess
    import sys
    from celeris import runstate
    a = _project(tmp_path / "a")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    webapp.stop_background()

    def start(prj, j, **kw):
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        prj.set_status(j, "running", pid=p.pid)
        j = prj.job(j.id)
        with open(runstate.handover_path(j), "w", encoding="utf-8") as f:      # (as runstate.hand_over in the child)
            json.dump(dict(status="finished", summary=dict(n=7), pid=p.pid, host=socket.gethostname(),
                           run_started=j.params["run_started"], written=time.time(), reason="refused"), f)
        return p
    monkeypatch.setattr(scheduler, "start", start)
    j = a.new_job("Select", {}, [], "handed")
    a.set_status(j, "queued")
    th = app.state.launch_served(a, a.job(j.id), device="cpu", kind="cpu")
    th.join(60)
    a.reap_stale()
    assert a.job(j.id).status == "finished"
    assert a.summary_of(a.job(j.id)).get("n") == 7


def test_a_lagging_exit_watcher_does_not_fail_the_next_run(tmp_path, monkeypatch):
    """The thread waiting for a job's process wrote "failed" over any running row of the job: when it lagged (the
    sweep of the process's decoded movies), a run of the job started since - by the reaper's failure and a Run again
    - was failed with the old run's exit code. It writes only over the run it started (its claim's run_attempt)."""
    import subprocess
    import sys
    from celeris import movieio
    a = _project(tmp_path / "a")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    webapp.stop_background()

    def start(prj, j, **kw):
        p = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
        prj.set_status(j, "running", pid=p.pid, _set={"run_attempt": "first"}, _when=("queued",))
        return p
    monkeypatch.setattr(scheduler, "start", start)

    def slow_sweep(pids=(), log=None, **kw):                  # meanwhile: failed by the reaper, run again
        with a._db() as db:
            db.execute("UPDATE jobs SET params=json_set(params, '$.run_attempt', 'second', '$.run_pid', ?, "
                       "'$.run_started', ?) WHERE id=?", (os.getpid(), time.time(), j.id))
    monkeypatch.setattr(movieio, "sweep_shared", slow_sweep)
    j = a.new_job("Select", {}, [], "rerun")
    a.set_status(j, "queued")
    th = app.state.launch_served(a, a.job(j.id), device="cpu", kind="cpu")
    th.join(60)
    assert a.job(j.id).status == "running" and not a.summary_of(a.job(j.id)).get("error")


def test_the_api_writes_a_handed_over_status_not_failed(tmp_path):
    """The same in the Python API's wait (api.JobResult._check_alive): a process it started that handed "finished"
    over was marked failed with its exit code 0."""
    import socket
    import subprocess
    import sys
    from celeris import api, runstate
    a = _project(tmp_path / "a")
    prj = api.Project.from_store(a)
    j = a.new_job("Select", {}, [], "handed")
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    a.set_status(j, "running", pid=p.pid)
    j = a.job(j.id)
    with open(runstate.handover_path(j), "w", encoding="utf-8") as f:
        json.dump(dict(status="finished", summary=dict(n=7), pid=p.pid, host=socket.gethostname(),
                       run_started=j.params["run_started"], written=time.time(), reason="refused"), f)
    p.wait()
    prj._procs[p.pid] = p
    res = api.JobResult(prj, j.id)
    res._check_alive(a.job(j.id))
    assert a.job(j.id).status == "finished" and a.summary_of(a.job(j.id)).get("n") == 7
    j2 = a.new_job("Select", {}, [], "died")                  # (no hand-over: failed, as before)
    p2 = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    a.set_status(j2, "running", pid=p2.pid)
    p2.wait()
    prj._procs[p2.pid] = p2
    api.JobResult(prj, j2.id)._check_alive(a.job(j2.id))
    assert a.job(j2.id).status == "failed" and "exit code 3" in a.summary_of(a.job(j2.id))["error"]


def test_a_summary_written_twice_within_one_clock_tick_is_read_again(tmp_path):
    """The dashboard read a summary.json again only when its mtime changed. Two writes within
    one tick of the file system's clock (1 - 2 s on some network and FAT drives) left the first one's content on the
    job page and in the list for good, although the catalog row said it had changed."""
    a = _project(tmp_path / "a")
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    webapp.stop_background()
    c = _client(app, a.root)
    j = a.new_job("Select", {}, [], "twice")
    a.set_status(j, "finished", dict(n=1))
    p = os.path.join(j.path, "summary.json")
    t = os.stat(p).st_mtime_ns
    assert c.get("/api/project/job", params=dict(job=j.id)).json()["summary"]["n"] == 1
    a.write_summary(a.job(j.id), dict(n=2222))
    os.utime(p, ns=(t, t))                                     # (the same tick, as a coarse clock gives)
    assert c.get("/api/project/job", params=dict(job=j.id)).json()["summary"]["n"] == 2222
