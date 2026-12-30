# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Opening projects and clicking stay fast while the dashboard is busy, and an unwatched dashboard sleeps.

- Opens of one project made at once (repeated clicks, several tabs) make its Project once; a slow open answers 202 to
  the page at once and its result comes by /api/task; only the newest project asked for is switched to.
- Long requests run as tasks (webtasks.py): they hold neither the server's request threads nor the browser's
  connections; the server's thread pool is raised past anyio's 40.
- The project list and browser wait at most INFO_BUDGET_S for slow disks.
- /api/project answers 304 when unchanged and gzip when large; the job types are made once.
- The dashboard's sockets turn Nagle's algorithm off (every answer's body without waiting for a delayed ACK).
- Asleep (no page asked anything for SLEEP_AFTER_S): no previews; the queue, a live session's ticks and an update's
  drain go on.

    CELERIS_DEVICE=cpu pytest -q tests/test_dashboard_open.py
"""
import gzip
import json
import os
import socket
import threading
import time

import httpx
import pytest

from celeris import webapp, webtasks
from celeris.project import Project


@pytest.fixture(autouse=True)
def _loopback_without_proxy(monkeypatch):
    """httpx reads HTTP(S)_PROXY from the environment: the test clients' requests to 127.0.0.1 go direct."""
    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(k, ",".join(x for x in (os.environ.get(k, ""), "127.0.0.1", "localhost") if x))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def served(tmp_path):
    """A dashboard served by uvicorn on a thread (real concurrency: one event loop, its thread pool), made by make()."""
    import uvicorn
    servers = []

    def make(project_dir=None, **kw):
        app = webapp.create(str(tmp_path / f"web{len(servers)}"), project_dir=project_dir, **kw)
        port = _free_port()
        srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        th = threading.Thread(target=srv.run, daemon=True)
        th.start()
        t0 = time.time()
        while not srv.started and time.time() - t0 < 20:
            time.sleep(0.05)
        servers.append((srv, th))
        return app, f"http://127.0.0.1:{port}"
    yield make
    for srv, th in servers:
        srv.should_exit = True
        th.join(10)
    webapp.stop_background(5)


def _project(path, n=3):
    p = Project(str(path))
    for i in range(n):
        p.set_status(p.new_job("Select", {}, [], f"s{i}"), "finished", dict(n=i))
    return p


def test_opens_at_once_make_the_project_once(tmp_path, served, monkeypatch):
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    made = []
    orig = Project.__init__

    def slow_init(self, root, *aa, **kw):
        if os.path.abspath(root) == b.root:
            made.append(kw.get("sync_maps", True))
            time.sleep(1.5)                          # a cold catalog on a busy disk
        return orig(self, root, *aa, **kw)
    monkeypatch.setattr(Project, "__init__", slow_init)
    app, url = served(a.root)
    out = []

    def click():
        with httpx.Client(base_url=url, timeout=60, headers={"X-Celeris-Client": "test"}) as c:
            out.append(c.post("/api/project/open", json={"root": b.root}))
    ths = [threading.Thread(target=click) for _ in range(8)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert [r.status_code for r in out] == [200] * 8
    assert {r.json()["root"] for r in out} == {b.root}
    assert made == [False], made                     # one Project, without the map catalog's sync (done on a thread)
    with httpx.Client(base_url=url, timeout=30, headers={"x-celeris-project": b.root}) as c:
        assert {j["label"] for j in c.get("/api/project").json()["jobs"]} == {"s0", "s1", "s2"}


def test_a_slow_open_answers_the_page_at_once(tmp_path, served, monkeypatch):
    """The open's Project is held by events (not a sleep): the page's 202 and the old project's list must both answer
    while it is still held. A timed bound (2.5 s) failed a healthy answer on a loaded runner, and with a delayed worker
    the list could answer before the slow open had begun; a request waiting on the open now times out instead."""
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    orig = Project.__init__
    entered, release = threading.Event(), threading.Event()

    def slow_init(self, root, *aa, **kw):
        if os.path.abspath(root) == b.root:
            entered.set()
            release.wait(120)                        # (held until the page's requests have answered)
        return orig(self, root, *aa, **kw)
    monkeypatch.setattr(Project, "__init__", slow_init)
    app, url = served(a.root)
    try:
        with httpx.Client(base_url=url, timeout=30, headers={"x-celeris-tasks": "1"}) as c:
            r = c.post("/api/project/open", json={"root": b.root})
            assert r.status_code == 202 and not release.is_set(), r.status_code
            d = r.json()
            assert d["task"] and d["what"] == "opening the project" and "step" in d
            r2 = c.post("/api/project/open", json={"root": b.root})        # clicked again: the same task
            assert r2.status_code == 202 and r2.json()["task"] == d["task"]
            assert entered.wait(30)                  # (the open has begun and is held)
            # the page goes on meanwhile: the old project's list answers while the open is held
            assert c.get("/api/project", headers={"x-celeris-project": a.root}).status_code == 200
            assert not release.is_set()
            release.set()
            for _ in range(40):
                p = c.get("/api/task", params={"id": d["task"]})
                if p.status_code != 202:
                    break
            assert p.status_code == 200 and p.json()["root"] == b.root
            assert c.get("/api/task", params={"id": "nope"}).status_code == 404
    finally:
        release.set()


def test_newest_open_wins(tmp_path, served, monkeypatch):
    a, b, c_ = _project(tmp_path / "a"), _project(tmp_path / "b"), _project(tmp_path / "c")
    orig = Project.__init__

    def slow_init(self, root, *aa, **kw):
        if os.path.abspath(root) == b.root:
            time.sleep(2.0)
        return orig(self, root, *aa, **kw)
    monkeypatch.setattr(Project, "__init__", slow_init)
    app, url = served(a.root)
    res = {}

    def open_(root, key, delay=0.0):
        time.sleep(delay)
        with httpx.Client(base_url=url, timeout=60, headers={"X-Celeris-Client": "test"}) as c:
            res[key] = c.post("/api/project/open", json={"root": root}).json()
    ths = [threading.Thread(target=open_, args=(b.root, "b")), threading.Thread(target=open_, args=(c_.root, "c", 0.5))]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert res["c"]["root"] == c_.root and res["b"]["root"] == b.root    # (each tab: its own; both served)
    with httpx.Client(base_url=url, timeout=30, headers={"X-Celeris-Client": "test"}) as c:
        d = c.get("/api/projects").json()
        assert d["current"] == c_.root                    # the newest open asked for: the project of calls naming none
        assert set(d["open"]) == {a.root, b.root, c_.root}


def test_long_requests_hold_no_threads_and_no_connections(served, tmp_path):
    """Twelve long requests (8 s each) and then 60 ordinary ones that wait on a disk: the ordinary ones take one round
    of threads (a pool of 40 needed two), and a quick call is answered while all 60 hold theirs. One round is
    measured, not timed: every disk request waits at a barrier of 60 before its second, which only fills when all 60 hold
    a thread at once (the long ones holding none) - the time of the round (under 1.9 s) failed on a loaded CI runner
    with one round (1.94 s)."""
    from fastapi import FastAPI
    import uvicorn
    app = FastAPI()
    gate = threading.Event()
    held = threading.Event()                          # all 60 disk requests hold a thread at once
    release = threading.Event()                       # the disk requests end (once the quick call was answered)
    together = threading.Barrier(60, action=held.set)

    @app.middleware("http")
    async def polls(req, call_next):
        webtasks.polls.set(req.headers.get("x-celeris-tasks") == "1")
        webtasks.raise_request_threads()
        return await call_next(req)

    @app.get("/long")
    @webtasks.endpoint(what="long work", scope=webtasks.Fixed())
    def long(i: int):
        gate.wait(8)
        return dict(i=i)

    @app.get("/disk")
    def disk():
        try:
            together.wait(timeout=30)               # (a pool too small for 60 never fills it: broken, a 500)
        except threading.BrokenBarrierError:
            raise RuntimeError("the 60 disk requests did not hold threads at once") from None
        release.wait(30)
        return {}

    @app.get("/quick")
    def quick():
        return {}

    @app.get("/api/task")
    async def task(id: str):                          # noqa: A002
        return await webtasks.tasks().poll(id)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    try:
        url = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=url, timeout=60, headers={"x-celeris-tasks": "1"},
                          limits=httpx.Limits(max_connections=200)) as c:
            from concurrent.futures import ThreadPoolExecutor
            t0 = time.perf_counter()
            with ThreadPoolExecutor(12) as ex:
                longs = list(ex.map(lambda i: c.get("/long", params={"i": i}), range(12)))
            assert all(r.status_code == 202 for r in longs)
            # answered after FIRST_WAIT_S, not after the 8 s of the work (202 already says so; 3 s failed on a
            # loaded machine at 3.2 s)
            assert time.perf_counter() - t0 < 6.0
            again = c.get("/long", params={"i": 3})               # the same request again: joins its task
            assert again.json()["task"] == longs[3].json()["task"]
            out = []

            def hit():
                with httpx.Client(base_url=url, timeout=60, headers={"X-Celeris-Client": "test"}) as cc:
                    out.append(cc.get("/disk").status_code)
            t1 = time.perf_counter()
            ths = [threading.Thread(target=hit) for _ in range(60)]
            for t in ths:
                t.start()
            # the quick call while all 60 hold a thread: answered, not left waiting for one of theirs - which stay
            # until it was answered (30 s); measured, not timed (under 0.9 s failed on a loaded machine at 0.97 s)
            assert held.wait(30), "the 60 disk requests did not hold threads at once"
            tq = time.perf_counter()
            quick = c.get("/quick")
            waited = time.perf_counter() - tq
            release.set()
            assert quick.status_code == 200 and waited < 20.0, waited
            for t in ths:
                t.join()
            assert out == [200] * 60 and not together.broken, (out, time.perf_counter() - t1)
            gate.set()
            got = []
            for r in longs:
                for _ in range(30):
                    p = c.get("/api/task", params={"id": r.json()["task"]})
                    if p.status_code != 202:
                        break
                got.append(p.json()["i"])
            assert got == list(range(12))
            # a client that does not poll (scripts, tests) gets the answer itself
            assert httpx.get(url + "/long", params={"i": 99}, timeout=30).json() == {"i": 99}
    finally:
        srv.should_exit = True
        th.join(10)


def test_project_list_does_not_wait_for_a_slow_disk(tmp_path, served, monkeypatch):
    from celeris import userprojects
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    slow = str(tmp_path / "slow")
    os.makedirs(slow)
    userprojects.add(slow)
    userprojects.add(b.root)
    orig = webapp.project_info

    def info(root):
        if os.path.abspath(root) == slow:
            time.sleep(6)                             # a hung mount
        return orig(root)
    monkeypatch.setattr("celeris.webapp_browse.project_info", info)
    app, url = served(a.root)
    with httpx.Client(base_url=url, timeout=60, headers={"X-Celeris-Client": "test"}) as c:
        t0 = time.perf_counter()
        d = c.get("/api/projects").json()
        assert time.perf_counter() - t0 < webapp.INFO_BUDGET_S + 1.5
        by = {x["root"]: x for x in d["projects"]}
        assert by[slow]["pending"] and by[slow]["exists"]
        assert by[b.root]["jobs"] == 3 and not by[b.root].get("pending")
        t0 = time.perf_counter()                      # the browser's default folder: no look at every project
        assert c.get("/api/projects/browse").status_code == 200
        assert time.perf_counter() - t0 < webapp.INFO_BUDGET_S + 1.5


def test_browse_marks_projects_in_parallel(tmp_path, monkeypatch):
    for i in range(12):
        Project(str(tmp_path / f"p{i:02d}"))
    os.makedirs(tmp_path / "plain")
    orig = webapp.project_info
    monkeypatch.setattr("celeris.webapp_browse.project_info", lambda r: (time.sleep(0.5), orig(r))[1])
    webapp._INFO.clear()
    t0 = time.perf_counter()
    d = webapp.project_dirs(str(tmp_path))
    assert time.perf_counter() - t0 < 2.5             # 12 x 0.5 s one after the other was 6 s
    assert sum(1 for x in d["dirs"] if x["project"]) == 12
    assert [x["name"] for x in d["dirs"] if not x["project"]] == ["plain"]


def test_job_list_etag_gzip_and_job_types_once(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import jobspec
    p = _project(tmp_path / "p", n=200)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    c.headers.update({"x-celeris-project": p.root})
    r = c.get("/api/project", headers={"accept-encoding": "gzip"})
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip" and r.headers["etag"]
    assert len(r.json()["jobs"]) == 200
    raw = c.get("/api/project", headers={"accept-encoding": "identity"})
    assert raw.json() == r.json() and r.headers["etag"] == raw.headers["etag"][:-1] + '-gz"'   # (one tag per encoding)
    assert c.get("/api/project", headers={"if-none-match": r.headers["etag"]}).status_code == 304
    p.set_status(p.job(5), "failed")                 # a change: a new ETag, the new list
    r2 = c.get("/api/project", headers={"if-none-match": r.headers["etag"]})
    assert r2.status_code == 200 and r2.headers["etag"] != r.headers["etag"]
    assert {j["id"]: j["status"] for j in r2.json()["jobs"]}[5] == "failed"
    calls = []
    orig = jobspec.describe
    monkeypatch.setattr(jobspec, "describe", lambda sp: (calls.append(1), orig(sp))[1])
    t1 = c.get("/api/project/jobtypes")
    t2 = c.get("/api/project/jobtypes")
    assert t1.json() == t2.json() and len(t1.json()) > 20
    assert len(calls) <= len(t1.json())               # made at most once (the start's warm-up may have made it)
    assert c.get("/api/project/jobtypes", headers={"if-none-match": t1.headers["etag"]}).status_code == 304


def _nodelay_of_accepted(sock) -> int:
    """TCP_NODELAY of a connection accepted on sock by an asyncio server, as uvicorn accepts them."""
    import asyncio
    got = []

    async def main():
        class P(asyncio.Protocol):
            def connection_made(self, tr):
                got.append(tr.get_extra_info("socket").getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
                tr.close()
        loop = asyncio.get_running_loop()
        srv = await loop.create_server(P, sock=sock)
        _, w = await asyncio.open_connection(*sock.getsockname()[:2])
        for _ in range(100):
            if got:
                break
            await asyncio.sleep(0.01)
        w.close()
        srv.close()
    asyncio.run(main())
    return got[0]


def test_dashboard_sockets_turn_nagle_off(monkeypatch):
    """The dashboard's own listening sockets name their protocol, so asyncio sets TCP_NODELAY on every connection:
    with Nagle's algorithm on, each answer on a kept-alive connection whose body follows its headers in a second write
    waited for the browser's delayed ACK (40 ms per request on Linux, up to 200 ms on Windows), and a project switch
    is a chain of such requests."""
    monkeypatch.delenv(webapp.LISTEN_FD_ENV, raising=False)
    b = webapp.bind_socket("127.0.0.1", _free_port())
    try:
        assert b.proto == socket.IPPROTO_TCP and _nodelay_of_accepted(b)
    finally:
        b.close()
    if not __import__("celeris.selfupdate").selfupdate.uses_exec():       # (Windows: no restart that hands a socket over)
        return
    a = webapp.listen_socket("127.0.0.1", _free_port())
    try:
        assert a is not None and a.proto == socket.IPPROTO_TCP and _nodelay_of_accepted(a)
    finally:
        os.environ.pop(webapp.LISTEN_FD_ENV, None)
        if a is not None:
            a.close()
    # an update's restart: the socket inherited by its number (made elsewhere with proto 0) is taken with TCP named
    old = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    old.bind(("127.0.0.1", 0))
    old.listen(4)
    monkeypatch.setenv(webapp.LISTEN_FD_ENV, str(old.fileno()))
    got = webapp.listen_socket("127.0.0.1", old.getsockname()[1])
    try:
        assert got is not None and got.fileno() == old.fileno()
        assert got.proto == socket.IPPROTO_TCP and _nodelay_of_accepted(got)
    finally:                                    # (the asyncio server closed the descriptor through `got`: `old` lets
        os.environ.pop(webapp.LISTEN_FD_ENV, None)  # go of the number without closing it again)
        if got is not None:
            got.close()
        old.detach()


def test_answers_say_where_their_time_went(tmp_path):
    """Server-Timing on every answer: the job list's and the queue's named steps and the total (webtiming.py)."""
    from fastapi.testclient import TestClient
    p = _project(tmp_path / "p", n=5)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    c.headers.update({"x-celeris-project": p.root})
    for path, steps in (("/api/project", ("rows", "summaries", "build")), ("/api/project/queue", ("rows", "queue_state"))):
        st = c.get(path).headers["server-timing"]
        names = [x.split(";")[0].strip() for x in st.split(",")]
        assert names[-1] == "total" and all(k in names for k in steps), st
    assert c.get("/api/projects").headers["server-timing"].startswith("total;dur=")


def test_cached_view_parses_only_what_it_looks_up(tmp_path, monkeypatch):
    from celeris import jobinputs
    p = _project(tmp_path / "p", n=50)
    j = p.new_job("Select", {"x": 1}, [3, 4], "made")
    view = jobinputs.Cached(p)
    loads = []
    orig = json.loads
    monkeypatch.setattr(jobinputs.json, "loads", lambda s, *a, **k: (loads.append(1), orig(s, *a, **k))[1])
    got = view.job(j.name)
    assert (got.id, got.params, got.inputs, got.status) == (j.id, j.params, [3, 4], j.status) and got.params["x"] == 1
    assert view.job(j.id) is got and view.job(str(j.id)) is got
    assert len(loads) == 2                            # its params and inputs, not 2 x 51 rows
    assert view.lineage(j.name)[:1] == [j.name]


def _wait(cond, s):
    t0 = time.time()
    while time.time() - t0 < s:
        if cond():
            return True
        time.sleep(0.25)
    return cond()


def test_asleep_no_previews_but_the_queue_and_live_ticks_go_on(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import livesession, micview, scheduler
    monkeypatch.setenv("CELERIS_WEB_SLEEP_S", "1")
    p = _project(tmp_path / "p")
    with open(os.path.join(p.root, "live.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(stages={}), fh)
    warmed, ticks, started = [], [], []
    monkeypatch.setattr(micview, "warm", lambda prj, budget_s=4.0: (warmed.append(time.time()), 0)[1])
    monkeypatch.setattr(livesession.ticker, "tick", lambda prj, log=print, **kw: (ticks.append(time.time()), [])[1])

    class Done:
        pid = 0

        def wait(self):
            return 0

    def fake_start(prj, j, **kw):                      # (the queue's own step: a job process, here none)
        prj.set_status(j, "running")
        started.append(j.name)
        prj.set_status(prj.job(j.id), "finished", dict(n=0))
        return Done()
    monkeypatch.setattr(scheduler, "start", fake_start)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    c.headers.update({"x-celeris-project": p.root})
    time.sleep(4.5)                                   # asleep after 1 s: the previews loop (every 3 s) made none
    assert warmed == []
    q = p.new_job("Select", {}, [], "queued_while_asleep")       # queued by another process (cel.open, MCP)
    p.set_status(q, "queued")
    assert _wait(lambda: q.name in started, 10), "the queue did not start a job while the dashboard slept"
    assert _wait(lambda: len(ticks) >= 1, 15), "no live-session tick while the dashboard slept"
    assert warmed == []
    assert c.get("/api/project").status_code == 200   # a page asks (and goes on polling): awake, previews again
    assert _wait(lambda: c.get("/api/project").status_code == 200 and len(warmed) >= 1, 8)
    # a hidden tab's poll does not wake it
    awake = c.app.state.awake
    time.sleep(1.5)
    assert not awake()
    c.get("/api/project", headers={"x-celeris-hidden": "1"})
    assert not awake()
    c.get("/api/project")
    assert awake()


def test_update_drain_waits_for_change_tasks(tmp_path):
    from fastapi.testclient import TestClient
    p = _project(tmp_path / "p")
    app = webapp.create(str(tmp_path / "web"), project_dir=p.root)
    TestClient(app)
    drain, undrain = app.state.updates.hooks["drain"], app.state.updates.hooks["undrain"]
    gate = threading.Event()
    with webtasks.unscoped("test"):
        t = webtasks.tasks().start(("test", "change"), lambda: gate.wait(20), "a change", changes=True)
    assert webtasks.tasks().running(changes=True) >= 1
    assert drain(limit=0.5) is False                  # a change answered as a task still runs: no restart
    gate.set()
    t.future.result(10)
    assert drain(limit=5) is True
    undrain()
