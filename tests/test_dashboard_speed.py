# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's slow requests seen in a real dashboard's log, each fixed at its cause.

- Making a job (/api/project/new: up to 256 s) runs as a task: the page gets 202 within a second and the step it is
  on; the form's request_id makes it once, whatever the retries.
- A page waiting on several long requests polls them all on one connection (/api/tasks).
- Model editing (/api/project/modelzone/*: up to 103 s) runs in a pool of its own: a request waiting for the editor's
  process holds neither the server's default task pool nor a connection; read-only requests asked again join.
- users.has_users (every request, in the event loop) answers from memory; a change made through Celeris counts at once.
- The preview worker gives up on micrographs without files once, then passes over them without looking.
- A catalog on a network file system is checked at open from one read into memory.

    CELERIS_DEVICE=cpu pytest -q tests/test_dashboard_speed.py
"""
import json
import os
import socket
import sqlite3
import threading
import time

import httpx
import pytest

from celeris import catalogdb, users, webapp, webtasks
from celeris.project import Project


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def served(tmp_path):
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


def _project(path, n=2):
    p = Project(str(path))
    for i in range(n):
        p.set_status(p.new_job("Select", {}, [], f"s{i}"), "finished", dict(n=i))
    return p


def _poll(c, task, limit=60):
    for _ in range(limit):
        r = c.get("/api/task", params={"id": task})
        if r.status_code != 202:
            return r
    raise AssertionError("the task did not end")


# ---------------------------------------------------------------------------------------------- making a job
def test_new_job_is_a_task_made_once(tmp_path, served, monkeypatch):
    """The make is held by events (not a sleep): the form's 202, the second click and the task's step must answer
    while it is still held. A timed bound (2 s against a 4 s make) failed a healthy 202 at 2.79 s on a loaded host; a
    request waiting for the whole make now times out instead."""
    p = _project(tmp_path / "p")
    from celeris import jobs
    made = []
    entered, release = threading.Event(), threading.Event()

    def slow_new_job(project, job_type, inputs, settings, label=""):
        webtasks.say("resolving the inputs")
        entered.set()
        release.wait(120)                            # (an input resolution on a busy disk: held until released)
        j = project.new_job(job_type, {}, [], label)
        project.set_status(j, "waiting")             # (not queued: nothing to run here)
        made.append(j.name)
        return project.job(j.id)
    monkeypatch.setattr(jobs, "new_job", slow_new_job)
    app, url = served(p.root)
    lines = []
    webtasks.tasks().log = lines.append
    monkeypatch.setattr(webtasks.tasks(), "SLOW_S", 0.0)          # (the held make's length is not fixed: logged at any)
    body = dict(type="Select", inputs={}, settings={}, label="made", request_id="form-1")
    try:
        with httpx.Client(base_url=url, timeout=30, headers={"x-celeris-tasks": "1"}) as c:
            r = c.post("/api/project/new", json=body)
            assert r.status_code == 202 and not release.is_set() and not made, (r.status_code, r.text)
            assert r.json()["what"] == "making the job"
            r2 = c.post("/api/project/new", json=body)               # a second click while it is made: joined
            assert r2.status_code == 202 and r2.json()["task"] == r.json()["task"]
            assert entered.wait(30)                                  # (the make has begun and is held)
            p202 = c.get("/api/task", params={"id": r.json()["task"]})
            assert p202.status_code == 202 and p202.json()["step"] == "resolving the inputs", p202.text
            assert not made
            release.set()
            done = _poll(c, r.json()["task"])
            assert done.status_code == 200, done.text
            name = done.json()["job"]
            again = c.post("/api/project/new", json=body)            # a retry after a lost answer: the job made
            assert again.status_code == 200 and again.json() == dict(job=name, status=done.json()["status"], again=True)
            other = c.post("/api/project/new", json=dict(body, request_id="form-2"))   # (released: may answer at once)
            if other.status_code == 202:
                other = _poll(c, other.json()["task"])
            assert other.status_code == 200 and other.json()["job"] != name, other.text
    finally:
        release.set()
    assert len(made) == 2, made
    assert [x for x in Project(p.root).jobs()["label"] if x == "made"] == ["made", "made"]
    assert any("[slow task] making the job" in x and "resolving the inputs" in x for x in lines), lines


def test_new_job_request_id_survives_a_restart(tmp_path, served):
    """A dashboard restarted while the form waited: the retry finds the job by its params' request_id."""
    p = _project(tmp_path / "p")
    j = p.new_job("Select", {"request_id": "form-9"}, [], "x")
    app, url = served(p.root)
    with httpx.Client(base_url=url, timeout=30, headers={"X-Celeris-Client": "test"}) as c:
        r = c.post("/api/project/new", json=dict(type="Select", inputs={}, settings={}, request_id="form-9"))
    assert r.status_code == 200 and r.json()["job"] == j.name and r.json()["again"] is True


def test_one_poll_for_every_task(tmp_path, served):
    p = _project(tmp_path / "p")
    app, url = served(p.root)
    gates = [threading.Event() for _ in range(6)]   # (six pending: one second each in turn would take 6 s, over the bound)
    with webtasks.unscoped("test"):
        ts = [webtasks.tasks().start(("test", i), (lambda g=g, i=i: (g.wait(20), i)[1]), f"t{i}") for i, g in enumerate(gates)]
    with httpx.Client(base_url=url, timeout=30, headers={"X-Celeris-Client": "test"}) as c:
        t0 = time.perf_counter()
        r = c.get("/api/tasks", params={"ids": ",".join([t.id for t in ts] + ["nope"])}).json()
        assert 0.8 < time.perf_counter() - t0 < 4.0           # waited about a second, once for all: none ended (not 20 s;
        #                                                       the CI runner took 2.03 s under load)
        assert r["done"] == [] and set(r["pending"]) == {t.id for t in ts} and r["unknown"] == ["nope"]
        gates[1].set()
        r = c.get("/api/tasks", params={"ids": ",".join(t.id for t in ts)}).json()
        assert r["done"] == [ts[1].id]
        assert c.get("/api/task", params={"id": ts[1].id}).json() == 1
    for g in gates:
        g.set()


# ---------------------------------------------------------------------------------------------- model editing
class _HeldWorker:
    """A model-editing worker answering one request at a time, each only once `release` is set (60 s at most): a
    request that waited for an edit is then told by its answer coming after the release, not by a time bound."""

    def __init__(self):
        self.release, self.lock, self.calls, self.log_path, self.info = threading.Event(), threading.Lock(), [], "w.log", {"ok": True}

    def alive(self):
        return True

    def opened(self):
        return dict(ok=True, edits=0)

    def call(self, q, timeout=300):
        with self.lock:
            self.calls.append(q["op"])
            self.release.wait(60)
            return dict(ok=True, op=q["op"], n=len(self.calls))


def test_model_edits_wait_in_their_own_pool(tmp_path, served, monkeypatch):
    p = _project(tmp_path / "p")
    from celeris import modelzone_api
    w = _HeldWorker()              # (no edit ends before w.release: a request held by one would wait for it)
    monkeypatch.setattr(modelzone_api, "worker", lambda prj, job, start=True: w)
    app, url = served(p.root)
    out = {}

    def edit(i, op):
        with httpx.Client(base_url=url, timeout=60, headers={"x-celeris-tasks": "1"}) as c:
            t0 = time.perf_counter()
            r = c.post("/api/project/modelzone/op", json=dict(job=p.jobs()["name"].iloc[0], op=op))
            out[i] = (r.status_code, time.perf_counter() - t0, r.json(), w.release.is_set())
    # five edits at once (the page's numbers, the fix queue, a refine...): each answers within a second or so
    ths = [threading.Thread(target=edit, args=(i, op)) for i, op in enumerate(["refine", "stats", "stats", "queue", "undo"])]
    for t in ths:
        t.start()
    time.sleep(0.3)
    # the default pool is free for every other long request meanwhile
    t0 = time.perf_counter()
    with webtasks.unscoped("test"):
        other = webtasks.tasks().start(("test", "other"), lambda: "free", "other")
    # (measured, not timed: while every edit is held, a pool they filled would not run it at all; bounds of 0.5 s, 1-2 s
    # and 2.5 s failed on loaded machines)
    try:
        assert other.future.result(20) == "free", time.perf_counter() - t0
        with httpx.Client(base_url=url, timeout=30, headers={"X-Celeris-Client": "test"}) as c:
            assert c.get("/api/project").status_code == 200
    except BaseException:
        w.release.set()
        raise
    for t in ths:
        t.join(40)
    # each edit answered (a task to poll) while the worker still held every one of them
    w.release.set()
    assert len(out) == 5 and all(o[0] in (200, 202) and not o[3] for o in out.values()), out
    with httpx.Client(base_url=url, timeout=60, headers={"X-Celeris-Client": "test"}) as c:
        for o in out.values():
            if o[0] == 202:
                assert _poll(c, o[2]["task"]).status_code == 200
    assert sorted(w.calls) == ["queue", "refine", "stats", "undo"], w.calls     # the two "stats" joined


# ---------------------------------------------------------------------------------------------- users.has_users
def test_has_users_answers_from_memory(tmp_path, monkeypatch):
    p = _project(tmp_path / "p")
    users.forget(p.root)
    n = [0]
    orig = users.state

    def counted(root):
        n[0] += 1
        return orig(root)
    monkeypatch.setattr(users, "state", counted)
    assert users.has_users(p.root) is False
    for _ in range(1000):
        users.has_users(p.root)
    assert n[0] == 1
    users.add_user(p, "anna", "secret-password-1", role="owner")    # (calls forget(): counts at once)
    assert users.has_users(p.root) is True
    monkeypatch.setattr(users, "HAS_FRESH_S", 0.0)
    before = n[0]
    users.has_users(p.root)                                    # stale: answered at once, looked at again on a thread
    t0 = time.time()
    while n[0] == before and time.time() - t0 < 5:
        time.sleep(0.01)
    assert n[0] == before + 1


# ---------------------------------------------------------------------------------------------- previews
def test_previews_pass_over_micrographs_without_files(tmp_path, monkeypatch):
    from celeris import micview
    p = Project(str(tmp_path / "p"))
    imp = p.new_job("Import", {}, [], "imp")
    mc = p.new_job("MotionCtf", dict(apix=1.0), [imp], "mc")
    d = os.path.join(mc.data_path, "Stats", "movies")
    os.makedirs(d)
    for i in range(50):
        with open(os.path.join(d, f"m{i:04d}.json"), "w", encoding="utf-8") as f:
            json.dump(dict(defocus_u=1e4), f)
    p.set_status(mc, "finished", {})
    tried, globs = [], [0]
    orig_glob = micview._stats_files

    def counted_glob(*a):
        globs[0] += 1
        return orig_glob(*a)
    monkeypatch.setattr(micview, "_stats_files", counted_glob)
    monkeypatch.setattr(micview, "_detail", lambda prj, mc, stem: (tried.append(stem), (_ for _ in ()).throw(
        FileNotFoundError(stem)))[0])
    micview._warmed.clear()
    for _ in range(4):
        micview.warm(p, budget_s=10)
    assert len(tried) == 50, len(tried)                       # each looked at once: no file, given up
    g = globs[0]
    for _ in range(20):
        micview.warm(p, budget_s=10)
    assert globs[0] == g and len(tried) == 50                  # then passed over without a look


# ---------------------------------------------------------------------------------------------- catalog check
def test_catalog_check_from_memory_on_a_network_disk(tmp_path, monkeypatch):
    p = _project(tmp_path / "p", n=40)
    with sqlite3.connect(p.db_path) as c:
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        c.execute("PRAGMA journal_mode=DELETE")
    monkeypatch.setattr(catalogdb, "on_network", lambda path: True)
    used = []
    orig = catalogdb._check_in_memory
    monkeypatch.setattr(catalogdb, "_check_in_memory", lambda *a: used.append(1) or orig(*a))
    assert catalogdb.check(p.db_path) == [] and used == [1]
    # damage: the jobs table's pages zeroed - found the same way as SQLite's own check finds it
    with open(p.db_path, "r+b") as f:
        data = bytearray(f.read())
        ps = int.from_bytes(data[16:18], "big") or 65536
        k = data.find(b"_select_s")
        pg = k // ps
        f.seek(pg * ps)
        f.write(b"\0" * ps)
    fast = catalogdb.check(p.db_path)
    monkeypatch.setattr(catalogdb, "on_network", lambda path: False)
    assert fast and catalogdb.check(p.db_path), fast


# ---------------------------------------------------------------------------------------------- the job list
def test_job_list_is_one_answer_for_every_tab(tmp_path, monkeypatch):
    """Sixteen tabs polling the job list: it is built once while the catalog is unchanged (JOBS_SHARE_S), and a change
    to the catalog is in the next answer."""
    from fastapi.testclient import TestClient
    from celeris import jobspec
    p = _project(tmp_path / "p", n=30)
    built = [0]
    orig = jobspec.key_of
    monkeypatch.setattr(jobspec, "key_of", lambda *a, **k: (built.__setitem__(0, built[0] + 1), orig(*a, **k))[1])
    monkeypatch.setattr("celeris.webapp_routes.JOBS_SHARE_S", 30.0)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    H = {"x-celeris-project": p.root, "accept-encoding": "gzip"}
    first = c.get("/api/project", headers=H)
    assert first.status_code == 200 and built[0] == 30
    for _ in range(15):
        r = c.get("/api/project", headers=H)
        assert r.json() == first.json()
        assert c.get("/api/project", headers=dict(H, **{"if-none-match": first.headers["etag"]})).status_code == 304
    assert built[0] == 30                                      # one build for every tab
    j = p.new_job("Select", {}, [], "new")
    assert j.name in [x["name"] for x in c.get("/api/project", headers=H).json()["jobs"]]
    n = built[0]
    assert n > 30
    for _ in range(5):
        c.get("/api/project", headers=H)
    assert built[0] == n


def test_checks_are_one_middleware_in_their_order(tmp_path):
    """The request checks run as one layer (webapp's http_chain), outermost first as app.middleware had them: a
    refused cross-site change never reaches the project check, and every answer carries the security headers."""
    from fastapi.testclient import TestClient
    from starlette.middleware.base import BaseHTTPMiddleware
    p = _project(tmp_path / "p")
    app = webapp.create(str(tmp_path / "web"), project_dir=p.root)
    assert sum(m.cls is BaseHTTPMiddleware for m in app.user_middleware) == 1
    c = TestClient(app)
    r = c.post("/api/project/new", json={}, headers={"sec-fetch-site": "cross-site", "x-celeris-project": "/elsewhere"})
    assert r.status_code == 403 and r.json()["detail"] == "a request from another site"
    assert r.headers["x-frame-options"] == "SAMEORIGIN"
    r = c.get("/api/project/job", params={"job": "001"}, headers={"x-celeris-project": "/elsewhere"})
    assert r.status_code == 409 and r.headers["x-content-type-options"] == "nosniff"


# ---------------------------------------------------------------------------------------------- the page's task polls
def test_page_waits_for_tasks_on_one_poll():
    """dash.js taskAnswer (run with node, fetch faked): tasks waited for at once share one /api/tasks poll at a time,
    and two calls joined into one task (a second click) both get its answer."""
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    src = open(os.path.join(os.path.dirname(webapp.__file__), "web", "dash.js"), encoding="utf-8").read()
    part = src[src.index("const tasksShown"):src.index("// a movie job's micrographs")]
    js = """
const $ = () => null, esc = s => s;
globalThis.document = {hidden: false, body: {appendChild() {}}, createElement: () => ({setAttribute() {}, remove() {}})};
let open = 0, most = 0, polls = 0, gets = [];
globalThis.fetch = async (url) => {
  if (url.startsWith('/api/tasks?')) {
    open++; most = Math.max(most, open); polls++;
    await new Promise(r => setTimeout(r, 20));
    open--;
    const ids = decodeURIComponent(url.split('ids=')[1]).split(',');
    return {ok: true, json: async () => polls < 3 ? {done: [], pending: Object.fromEntries(ids.map(i => [i, {step: 's'}])),
                                                    unknown: []} : {done: ids, pending: {}, unknown: []}};
  }
  const id = decodeURIComponent(url.split('id=')[1]); gets.push(id);
  return {status: 200, json: async () => ({job: 'made ' + id})};
};
""" + part + """
(async () => {
  const out = await Promise.all([taskAnswer({task: 'a'}), taskAnswer({task: 'a'}), taskAnswer({task: 'b'}), taskAnswer({task: 'c'})]);
  process.stdout.write(JSON.stringify({answers: out.map(x => x.d.job), most, polls, gets: gets.sort()}));
})();
"""
    r = subprocess.run([node, "-e", js], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["answers"] == ["made a", "made a", "made b", "made c"]
    assert got["most"] == 1 and got["polls"] == 3 and got["gets"] == ["a", "b", "c"]


# ---------------------------------------------------------------------------------------------- Import's header reads
def test_import_reads_headers_in_threads(tmp_path):
    """moviejobs.truncated_many: the truncated MRC movies of an Import, headers read by threads - the same answer as
    one by one (an EMPIAR entry's Import was made in 257 s inside the request)."""
    import mrcfile
    import numpy as np
    from celeris import moviejobs
    paths = []
    for i in range(40):
        p = str(tmp_path / f"m{i:02d}.mrc")
        with mrcfile.new(p) as m:
            m.set_data(np.zeros((4, 16, 16), np.int8))
        if i % 7 == 3:                               # cut short: an interrupted download
            with open(p, "r+b") as f:
                f.truncate(1024 + 300)
        paths.append(p)
    with open(tmp_path / "bad.mrc", "wb") as f:      # not an MRC file at all
        f.write(b"x" * 100)
    paths.append(str(tmp_path / "bad.mrc"))
    assert moviejobs.truncated_many(paths) == [p for p in paths if moviejobs.truncated(p)]
    assert len(moviejobs.truncated_many(paths)) == 7
