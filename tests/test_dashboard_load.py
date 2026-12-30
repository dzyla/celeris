# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard with many jobs running and several tabs open (scripts/dashboard_load_bench.py has the numbers): the
polls of every tab share one catalog read per commit, one reap of dead jobs per REAP_S, one look at the GPUs' process
trees per monitor sample and one nvidia-smi call per expiry - and still show every change at once.

    CELERIS_DEVICE=cpu pytest -q tests/test_dashboard_load.py
"""
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from celeris import gpulock, monitor
from celeris.project import Project


@pytest.fixture
def dash(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    p = Project(str(tmp_path / "p"))
    jobs = [p.new_job("Select", {}, [], f"s{i}") for i in range(6)]
    for i, j in enumerate(jobs):
        p.set_status(j, "finished", dict(n=i))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    c.headers.update({"x-celeris-project": p.root})
    return p, jobs, c


def _count(monkeypatch, obj, name):
    """Calls of obj.name made by request threads (the dashboard's own loops - the queue's pass every 3 s, the
    previews - run beside the test client and are not counted)."""
    calls = []
    orig = getattr(obj, name)

    def f(*a, **k):
        if threading.current_thread().name.startswith("AnyIO"):
            calls.append(threading.current_thread().name)
        return orig(*a, **k)
    monkeypatch.setattr(obj, name, f)
    return calls


def test_polls_share_one_catalog_read_per_commit(dash, monkeypatch):
    p, jobs, c = dash
    assert c.get("/api/project").status_code == 200
    reads = _count(monkeypatch, Project, "jobs")
    t0 = time.monotonic()
    for _ in range(6):                                   # six tabs' polls, nothing committed between them
        for u in ("/api/project", "/api/project/queue", f"/api/project/job?job={jobs[1].name}",
                  f"/api/project/jobcards?jobs={jobs[1].name}"):
            assert c.get(u).status_code == 200, u
    # (the first read, and one more for each REAP_S = 2 s the polls took - a slow machine's reaps; was >= 18)
    assert len(reads) <= 2 + int((time.monotonic() - t0) // 2.0), len(reads)
    p.set_status(jobs[2], "failed")                      # a commit: seen by the next poll, whoever polls
    st = {j["id"]: j["status"] for j in c.get("/api/project").json()["jobs"]}
    assert st[jobs[2].id] == "failed"
    j = p.new_job("Refine3D", {}, [], "r")               # (made running by this process)
    assert j.name in c.get("/api/project/queue").json()["running"]
    new = p.new_job("Select", {}, [jobs[3].id], "n")     # a new job: listed at once, a dependent at once
    assert new.id in {x["id"] for x in c.get("/api/project").json()["jobs"]}
    assert new.name in c.get(f"/api/project/job?job={jobs[3].name}").json()["dependents"]


def test_dead_jobs_reaped_once_per_interval(dash, monkeypatch):
    p, jobs, c = dash
    j = p.new_job("Refine3D", {}, [], "dead")
    p.set_status(j, "running")
    q = subprocess.Popen([sys.executable, "-c", "pass"])
    q.wait()
    p.update_params(j, run_pid=q.pid)                    # its process has ended: failed by the next poll
    reaps = _count(monkeypatch, Project, "reap_stale")
    assert next(x for x in c.get("/api/project").json()["jobs"] if x["id"] == j.id)["status"] == "failed"
    for _ in range(10):
        c.get("/api/project")
        c.get("/api/project/queue")
    assert 1 <= len(reaps) <= 2, len(reaps)              # not once per call (21 calls here)


def test_job_lookup_from_the_snapshot(dash, monkeypatch):
    """The job page's polls (log, live maps, the Log panel) find the job as Project.job does, without a connection."""
    p, jobs, c = dash
    a = p.new_job("Refine3D", {}, [], "twin")
    b = p.new_job("Class3D", {}, [], "twin")             # the same label: the newest, as Project.job
    p.set_status(b, "finished")
    with open(a.log_path, "w", encoding="utf-8") as f:
        f.write("one\ntwo\n")
    assert c.get("/api/project").status_code == 200
    opened = _count(monkeypatch, Project, "_db")
    for ref in (str(a.id), f"{a.id:03d}", a.name, f"jobs/{a.name}"):
        d = c.get("/api/project/log", params=dict(job=ref)).json()
        assert d["text"] == "one\ntwo\n" and d["status"] == "running", ref
        assert c.get("/api/project/logview/index", params=dict(job=ref)).json()["lines"] == 2
    d = c.get("/api/project/log", params=dict(job="twin")).json()
    assert p.job("twin").id == b.id and d == dict(text="", offset=0, status="finished")
    assert c.get("/api/project/live3d", params=dict(job=a.name)).json() == {}
    assert opened == []
    assert c.get("/api/project/log", params=dict(job="999")).status_code == 404
    p.delete_job(b.name)                                  # not in the snapshot (deleted): Project.job's answer
    assert c.get("/api/project/log", params=dict(job=b.name)).json()["status"] == "deleted"


def test_live_classes_revalidate_with_etag(dash):
    p, jobs, c = dash
    j = p.new_job("Class2D", {}, [], "c")
    p.set_status(j, "running")
    with open(os.path.join(j.path, "live.json"), "w", encoding="utf-8") as f:
        json.dump(dict(it=1, classes=[]), f)
    r = c.get("/api/project/live", params=dict(job=j.name))
    assert r.status_code == 200 and r.json()["it"] == 1 and r.headers["etag"]
    r2 = c.get("/api/project/live", params=dict(job=j.name), headers={"If-None-Match": r.headers["etag"]})
    assert r2.status_code == 304 and not r2.content
    later = time.time() + 5
    with open(os.path.join(j.path, "live.json"), "w", encoding="utf-8") as f:
        json.dump(dict(it=2, classes=[]), f)
    os.utime(os.path.join(j.path, "live.json"), (later, later))
    r3 = c.get("/api/project/live", params=dict(job=j.name), headers={"If-None-Match": r.headers["etag"]})
    assert r3.status_code == 200 and r3.json()["it"] == 2
    p.set_status(j, "finished")
    assert c.get("/api/project/live", params=dict(job=j.name)).json() == {}


def test_live_maps_revalidate_with_etag(dash):
    """/api/project/live3d (a running 3D job's page asks every 3 s; the file changes once an iteration) answers 304
    to its own tag, plain and compressed (the whole history was sent at every poll), and the new step when the file
    changed."""
    p, jobs, c = dash
    j = p.new_job("Refine3D", {}, [], "r")
    p.set_status(j, "running")
    from celeris.live import live_dir
    d_ = live_dir(j)
    os.makedirs(d_, exist_ok=True)
    f3 = os.path.join(d_, "live3d.json")
    for hist, enc in (([], {}), ([dict(it=k, res=9.5) for k in range(200)], {"Accept-Encoding": "gzip"})):
        with open(f3, "w", encoding="utf-8") as f:
            json.dump(dict(it=1, models=2, history=hist), f)
        r = c.get("/api/project/live3d", params=dict(job=j.name), headers=enc)
        assert r.status_code == 200 and r.json()["it"] == 1 and len(r.json()["maps"]) == 2 and r.headers["etag"]
        assert bool(enc) == r.headers["etag"].endswith('-gz"') and "accept-encoding" in r.headers["vary"].lower()
        r2 = c.get("/api/project/live3d", params=dict(job=j.name), headers=dict(enc, **{"If-None-Match": r.headers["etag"]}))
        assert r2.status_code == 304 and not r2.content and r2.headers["etag"] == r.headers["etag"]
        later = time.time() + 5
        with open(f3, "w", encoding="utf-8") as f:
            json.dump(dict(it=2, models=2, history=hist), f)
        os.utime(f3, (later, later))
        r3 = c.get("/api/project/live3d", params=dict(job=j.name), headers=dict(enc, **{"If-None-Match": r.headers["etag"]}))
        assert r3.status_code == 200 and r3.json()["it"] == 2
    # the tag is of the file that was read: one replaced between a stat and the open went out with the old file's tag
    import builtins
    import celeris.webapp_views as wv

    def replaced_then_open(path, *a, **k):
        if str(path) == f3:
            with builtins.open(f3 + ".new", "w", encoding="utf-8") as f:
                json.dump(dict(it=3, models=2, history=[]), f)
            os.replace(f3 + ".new", f3)
        return builtins.open(path, *a, **k)
    wv.open = replaced_then_open                     # (the module's own name: the route's open)
    try:
        r4 = c.get("/api/project/live3d", params=dict(job=j.name))
    finally:
        del wv.open
    r5 = c.get("/api/project/live3d", params=dict(job=j.name))
    assert r4.json()["it"] == r5.json()["it"] == 3 and r4.headers["etag"] == r5.headers["etag"]
    p.set_status(j, "finished")
    assert c.get("/api/project/live3d", params=dict(job=j.name)).json() == {}


def test_live_classes_compressed_still_revalidate(dash):
    """A live.json of 2 kB or more goes out compressed with the tag + "-gz" (webfiles.JsonGzip): sent back, that tag
    gets a 304 too (it was compared exactly, so a running Class2D page took the ~300 kB of class images every 3 s)."""
    p, jobs, c = dash
    j = p.new_job("Class2D", {}, [], "cz")
    p.set_status(j, "running")
    with open(os.path.join(j.path, "live.json"), "w", encoding="utf-8") as f:
        json.dump(dict(it=1, classes=["x" * 100] * 50), f)
    r = c.get("/api/project/live", params=dict(job=j.name), headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers["content-encoding"] == "gzip" and r.headers["etag"].endswith('-gz"')
    assert "accept-encoding" in r.headers["vary"].lower()
    r2 = c.get("/api/project/live", params=dict(job=j.name),
               headers={"If-None-Match": r.headers["etag"], "Accept-Encoding": "gzip"})
    assert r2.status_code == 304 and not r2.content and r2.headers["etag"] == r.headers["etag"]
    # replaced by a snapshot as long, its time kept: another answer
    st = os.stat(os.path.join(j.path, "live.json"))
    with open(os.path.join(j.path, "live.tmp"), "w", encoding="utf-8") as f:
        json.dump(dict(it=2, classes=["y" * 100] * 50), f)
    os.utime(os.path.join(j.path, "live.tmp"), ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(os.path.join(j.path, "live.tmp"), os.path.join(j.path, "live.json"))
    r3 = c.get("/api/project/live", params=dict(job=j.name),
               headers={"If-None-Match": r.headers["etag"], "Accept-Encoding": "gzip"})
    assert r3.status_code == 200 and r3.json()["it"] == 2


def test_monitor_looks_at_process_trees_once_per_sample(dash, monkeypatch):
    p, jobs, c = dash
    j = p.new_job("Refine3D", {}, [], "g")
    p.update_params(j, run_pid=os.getpid(), run_gpus=[0])
    t = [100.0]
    sample = lambda: dict(t=t[0], cpu=1.0, mem_used_gb=1.0, mem_total_gb=2.0, load=[0, 0, 0],    # noqa: E731
                          gpus=[dict(index=0, name="G", util=50, mem_used_gb=4.0, mem_total_gb=16.0,
                                     procs=[dict(pid=os.getpid(), mem_gb=4.0)])])
    monkeypatch.setattr(monitor.Sampler, "history", lambda self: [sample()])
    looks = []
    orig = monitor.jobs_on_gpus
    monkeypatch.setattr(monitor, "jobs_on_gpus", lambda *a, **k: looks.append(1) or orig(*a, **k))
    for _ in range(8):
        d = c.get("/api/project/monitor", params=dict(brief=1)).json()
        assert [x["job"] for x in d["last"]["gpus"][0]["jobs"]] == [j.name]
    assert len(looks) == 1                               # (was one per call)
    t[0] = 103.0                                         # the next sample: looked at again, on a thread of its own
    c.get("/api/project/monitor", params=dict(brief=1))
    end = time.time() + 5
    while len(looks) < 2 and time.time() < end:
        time.sleep(0.02)
    for _ in range(4):
        c.get("/api/project/monitor", params=dict(brief=1))
    assert len(looks) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="the children files of /proc, and bash")
def test_process_tree_from_children_files():
    q = subprocess.Popen(["bash", "-c", "sleep 20 & bash -c 'sleep 20; true' & wait"])   # a grandchild too
    try:
        end = time.time() + 5
        while len(monitor.proc_tree(q.pid, monitor._children())) < 4 and time.time() < end:
            time.sleep(0.05)
        full = sorted(monitor.proc_tree(q.pid, monitor._children()))       # the whole /proc scan
        assert len(full) >= 4
        quick = monitor._tree_by_children(q.pid)
        if quick is None:
            pytest.skip("no /proc/<pid>/task/<tid>/children here")
        assert sorted(quick) == full and sorted(monitor.proc_tree(q.pid)) == full
    finally:
        for pid in monitor.proc_tree(q.pid, monitor._children())[1:]:
            try:
                os.kill(pid, 9)
            except OSError:
                pass
        q.kill()
        q.wait()


def test_one_nvidia_smi_for_threads_asking_at_once(monkeypatch):
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.2)
        rows = [dict(index=0, uuid="GPU-x", name="G", used_gb=0.0, free_gb=1.0, total_gb=1.0, procs=[])]
        with gpulock._table_lock:
            gpulock._table.update(t=time.time(), rows=rows)
        return rows
    monkeypatch.setattr(gpulock, "_read_table", slow)
    monkeypatch.setattr(gpulock, "_table", {})
    out = []
    ths = [threading.Thread(target=lambda: out.append(gpulock.gpu_table())) for _ in range(8)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    assert len(calls) == 1 and len(out) == 8 and all(o[0]["uuid"] == "GPU-x" for o in out)
    gpulock.gpu_table(0.0)                               # max_age 0: asked again
    assert len(calls) == 2


def test_page_scripts_gzip_etag_and_304(dash):
    """The page's 59 scripts (2.2 MB) were read from disk and sent whole on every load: now from memory, gzip, ETag."""
    _, _, c = dash
    r = c.get("/web/dash.js", headers={"accept-encoding": "gzip"})
    assert r.status_code == 200 and r.headers["content-encoding"] == "gzip" and r.headers["etag"]
    assert "function jobForm" in r.text                          # (the client decodes it)
    again = c.get("/web/dash.js", headers={"if-none-match": r.headers["etag"]})
    assert again.status_code == 304 and not again.content
    plain = c.get("/web/dash.js", headers={"accept-encoding": "identity"})
    assert "content-encoding" not in plain.headers and plain.text == r.text
    # one ETag per encoding: a cached plain body is never confirmed by the gzip one's tag, nor the other way
    assert plain.headers["etag"] != r.headers["etag"]
    assert c.get("/web/dash.js", headers={"accept-encoding": "gzip", "if-none-match": plain.headers["etag"]}).status_code == 200
    assert c.get("/web/dash.js", headers={"accept-encoding": "identity", "if-none-match": plain.headers["etag"]}).status_code == 304
    # weak comparison (RFC 9110 13.1.2): a W/-prefixed tag, in a list, still matches its own representation
    assert c.get("/web/dash.js", headers={"accept-encoding": "gzip", "if-none-match": '"x", W/' + r.headers["etag"]}).status_code == 304
    assert c.get("/web/dash.js", headers={"accept-encoding": "gzip", "if-none-match": "W/" + plain.headers["etag"]}).status_code == 200
    assert c.get("/web/none.js").status_code == 404 and c.get("/web/webapp.py").status_code == 404


def test_listening_socket_survives_an_exec(monkeypatch):
    """An update's restart (os.execv) keeps the listening socket: the new process takes the inherited one, so requests
    during the restart wait in its backlog instead of being refused."""
    import socket
    from celeris import webapp
    if not __import__("celeris.selfupdate").selfupdate.uses_exec():
        pytest.skip("no exec here")
    monkeypatch.delenv(webapp.LISTEN_FD_ENV, raising=False)
    s0 = socket.socket()
    s0.bind(("127.0.0.1", 0))
    port = s0.getsockname()[1]
    s0.close()
    a = webapp.listen_socket("127.0.0.1", port)
    try:
        assert a is not None and os.get_inheritable(a.fileno()) and os.environ[webapp.LISTEN_FD_ENV] == str(a.fileno())
        b = webapp.listen_socket("127.0.0.1", port)             # what the process after the exec does
        assert b.fileno() == a.fileno() and b.getsockname() == ("127.0.0.1", port)
        cl = socket.create_connection(("127.0.0.1", port), timeout=2)   # queued in the backlog: accepted later
        conn, _ = b.accept()
        conn.close(); cl.close()
        os.environ[webapp.LISTEN_FD_ENV] = "99999"              # a number that is no socket: a new one is bound
        b.detach(); a.close()
        c = webapp.listen_socket("127.0.0.1", port)
        assert c is not None and c.getsockname()[1] == port
        c.close()
    finally:
        os.environ.pop(webapp.LISTEN_FD_ENV, None)


def test_log_poll_never_sends_a_line_twice(dash, monkeypatch):
    """/api/project/log: lines the job wrote after the poll measured the file were sent with an offset before them, so
    the next poll sent them again (the page showed them twice)."""
    import builtins
    p, jobs, c = dash
    a = p.new_job("Refine3D", {}, [], "growing")
    with open(a.log_path, "w", encoding="utf-8") as f:
        f.write("one\n")

    class Grows:                                           # the job writes a line between the seek to the end and the read
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *e):
            self.fh.close()

        def seek(self, o, whence=0):
            r = self.fh.seek(o, whence)
            if whence == 2:
                with builtins.open(a.log_path, "a", encoding="utf-8") as g:
                    g.write("two\n")
            return r

        def read(self, *n):
            return self.fh.read(*n)
    from celeris import filesend                           # (the route reads through filesend.open_checked)
    checked = filesend.open_checked
    monkeypatch.setattr(filesend, "open_checked", lambda root, path, *k, **kw: Grows(checked(root, path, *k, **kw)))
    d = c.get("/api/project/log", params=dict(job=a.name)).json()
    monkeypatch.undo()
    d2 = c.get("/api/project/log", params=dict(job=a.name, offset=d["offset"])).json()
    assert d["text"] + d2["text"] == "one\ntwo\n", (d, d2)
