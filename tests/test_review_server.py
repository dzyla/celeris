# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard server's slow paths found by a review, each kept fast by a count: what runs on the event loop, how
many catalog connections a queue pass opens, what a running job's poll costs, how much of a run log is sent.

    CELERIS_DEVICE=cpu pytest -q tests/test_review_server.py
"""
import asyncio
import os
import threading
import time

import pytest

from celeris.project import Project


@pytest.fixture
def dash(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    p = Project(str(tmp_path / "p"))
    jobs = [p.new_job("Select", {}, [], f"s{i}") for i in range(4)]
    for i, j in enumerate(jobs):
        p.set_status(j, "finished", dict(n=i))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    c.headers.update({"x-celeris-project": p.root})
    return p, jobs, c


def _on_loop() -> bool:
    """Whether the calling thread runs an event loop (a request's thread-pool thread does not)."""
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def test_upload_blocks_nothing_on_the_event_loop(dash, monkeypatch):
    """An upload's disk and catalog work (the temporary file, each write, the close, the claim of the name, the
    checksum row, the audit record) runs on threads: on the event loop every other request waited behind it."""
    import tempfile
    from celeris import audit, integrity, webapp_views
    p, jobs, c = dash
    seen = []

    def spy(obj, name):
        orig = getattr(obj, name)

        def f(*a, **k):
            seen.append((name, _on_loop()))
            return orig(*a, **k)
        monkeypatch.setattr(obj, name, f)
    spy(integrity, "register")
    spy(audit, "record")
    spy(tempfile, "mkstemp")
    orig_fdopen = os.fdopen

    class File:
        def __init__(self, f):
            self.f = f

        def write(self, b):
            seen.append(("write", _on_loop()))
            return self.f.write(b)

        def close(self):
            seen.append(("close", _on_loop()))
            return self.f.close()

    def fdopen(fd, mode="r", *a, **k):
        f = orig_fdopen(fd, mode, *a, **k)
        return File(f) if mode == "wb" else f
    monkeypatch.setattr(os, "fdopen", fdopen)
    monkeypatch.setattr(webapp_views, "UPLOAD_WRITE_BYTES", 1 << 16)       # several pieces
    data = os.urandom(300_000)
    r = c.post("/api/project/upload", params=dict(kind="map", name="m.mrc"), content=data)
    assert r.status_code == 200, r.text
    assert r.json() == dict(path="uploads/maps/m.mrc", bytes=len(data))    # the same answer, no warning
    assert open(p.abs("uploads/maps/m.mrc"), "rb").read() == data
    names = [n for n, _ in seen]
    for n in ("mkstemp", "write", "close", "register", "record"):
        assert n in names, (n, names)
    assert [x for x in seen if x[1]] == [], seen                           # nothing of it on the loop
    ev = audit.entries(p, action="import.upload")
    assert len(ev) == 1 and ev[0]["details"]["bytes"] == len(data) and ev[0]["details"]["sha256"] == \
        integrity.sha256_file(p.abs("uploads/maps/m.mrc"))
    assert ev[0]["actor"]["frontend"] == "dashboard", ev[0]["actor"]      # the request's actor, on the thread too
    assert c.post("/api/project/upload", params=dict(kind="map", name="e.mrc"), content=b"").status_code == 400
    assert not [n for n in os.listdir(p.abs("uploads/maps")) if ".part" in n]   # an empty upload leaves no file


def _connections(monkeypatch):
    """Catalog connections opened by the calling thread from now on (the dashboard's own loops run beside)."""
    from celeris import catalogdb
    me, made, orig = threading.get_ident(), [], catalogdb.connect

    def connect(*a, **k):
        if threading.get_ident() == me:
            made.append(a[0] if a else k.get("path"))
        return orig(*a, **k)
    monkeypatch.setattr(catalogdb, "connect", connect)
    return made


def test_queue_pass_shares_one_catalog_connection(dash, monkeypatch):
    """A pass of the queue over a project with a running job and queued ones waiting for it looks its jobs up on one
    kept connection per half (Project.batch), not on one per lookup."""
    p, jobs, c = dash
    run = p.new_job("Refine3D", {}, [], "run")
    p.set_status(run, "running")
    p.update_params(run, run_pid=os.getpid())                 # (alive: not reaped)
    for i in range(3):                                        # queued behind it: nothing starts in the pass
        j = p.new_job("Select", {}, [run.id], f"q{i}")
        p.set_status(j, "queued")
    assert c.get("/api/project").status_code == 200           # (the app is made at the first request)
    made = _connections(monkeypatch)
    c.app.state.queue_one(p, True, [], {}, [p])
    assert [x["status"] for x in c.get("/api/project").json()["jobs"]].count("queued") == 3
    assert len(made) <= 4, len(made)                          # (4 here; 35 with a connection per lookup)


def test_log_tail_sends_the_end_of_a_long_log(dash):
    """A page that shows a running job's last log line asks for the log's tail: a few kB from a line start, not the
    whole file; following it by offset and the whole log (the Run log tab: offset=0) are as before."""
    p, jobs, c = dash
    j = p.new_job("Refine3D", {}, [], "r")
    p.set_status(j, "running")
    p.update_params(j, run_pid=os.getpid())
    lines = [f"2026-01-01 00:00:{i % 60:02d} iteration {i} of the refinement, resolution and the rest" for i in range(40_000)]
    os.makedirs(os.path.dirname(j.log_path), exist_ok=True)
    with open(j.log_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    size = os.path.getsize(j.log_path)
    assert size > 2_000_000
    u = f"/api/project/log?job={j.name}"
    r = c.get(u + "&tail=4000")
    d = r.json()
    assert len(r.content) < 5000, len(r.content)              # (was the whole log: > 2 MB)
    got = d["text"].splitlines()
    assert got[-1] == lines[-1] and got == lines[-len(got):] and len(got) > 20      # whole lines, the last ones
    assert d["offset"] == size and d["status"] == "running"
    with open(j.log_path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write("one more line\n")
    assert c.get(u + f"&offset={d['offset']}").json()["text"] == "one more line\n"   # followed from there
    whole = c.get(u + "&offset=0").json()
    assert whole["text"].splitlines() == lines + ["one more line"]
    web = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
    for name in ("pages.js", "dash.js", "tm.js"):             # pages that show the last line(s) ask for the tail
        src = open(os.path.join(web, name), encoding="utf-8").read()
        assert "tail=" in src, name
    assert "/api/project/log?job=${encodeURIComponent(j.name)}&offset=0" not in open(
        os.path.join(web, "pages.js"), encoding="utf-8").read()


def test_running_job_poll_is_light_and_walks_its_folder_once(dash, monkeypatch):
    """The run strip's poll of a running job (/api/project/jobstate) answers the status, progress and figures only,
    and neither it nor the whole-job answer walks the job folder again while nothing in it changed - a new figure
    (saved by temp + replace) is listed by the next poll all the same."""
    from celeris import webapp_jobs
    p, jobs, c = dash
    j = p.new_job("Refine3D", dict(box=128, sym="C1"), [jobs[0].id], "r")
    p.set_status(j, "running")
    p.update_params(j, run_pid=os.getpid())
    figs = os.path.join(j.path, "figures")
    os.makedirs(figs, exist_ok=True)

    def figure(name):                                        # (as plotstyle saves one)
        tmp = os.path.join(figs, name + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(b"png")
        os.replace(tmp, os.path.join(figs, name))
    figure("a.png")
    figure("a.light.png")
    walks, orig = [], os.walk

    def walk(top, *a, **k):
        if threading.current_thread().name.startswith("AnyIO") and str(top).startswith(j.path):
            walks.append(top)
        return orig(top, *a, **k)
    monkeypatch.setattr(os, "walk", walk)
    monkeypatch.setattr(webapp_jobs, "LISTING_SETTLE_S", 0.0)       # (a folder changed just now: see the next test)
    u, full = f"/api/project/jobstate?job={j.name}", f"/api/project/job?job={j.name}"
    first = c.get(u)
    assert first.status_code == 200, first.text
    d = first.json()
    assert d["status"] == "running" and [os.path.basename(f["path"]) for f in d["figures"]] == ["a.png"]
    assert set(d) == {"name", "status", "now", "figures", "movie", "progress"}
    whole = c.get(full)
    assert len(first.content) * 3 < len(whole.content), (len(first.content), len(whole.content))
    for _ in range(5):
        assert c.get(u).status_code == 200 and c.get(full).status_code == 200
    assert len(walks) == 1, walks                            # (was one walk per poll: 12 here)
    time.sleep(0.05)
    figure("b.png")                                          # a new figure: at the next poll, newest first
    d = c.get(u).json()
    assert [os.path.basename(f["path"]) for f in d["figures"]] == ["b.png", "a.png"]
    assert {os.path.basename(f["path"]) for f in c.get(full).json()["files"]} >= {"a.png", "b.png"}
    assert len(walks) == 2
    monkeypatch.setattr(webapp_jobs, "LISTING_ACTIVE_S", 0.0)       # the walk an active job gets now and then
    c.get(u)
    assert len(walks) == 3
    monkeypatch.setattr(webapp_jobs, "LISTING_ACTIVE_S", 30.0)
    p.set_status(j, "finished", dict(n=1))                   # ended: the page reads the whole job again
    assert c.get(u).json()["status"] == "finished"


def test_polls_do_not_reap_a_project_with_nothing_running(dash, monkeypatch):
    """The job list's and the queue's polls reap dead jobs every REAP_S - but not when no row is running (the shared
    snapshot says so): reap_stale was a new catalog connection and a read of every row for nothing."""
    import subprocess
    import sys
    p, jobs, c = dash
    assert c.get("/api/project").status_code == 200
    reaps, orig = [], Project.reap_stale

    def reap(self):
        if threading.current_thread().name.startswith("AnyIO"):
            reaps.append(1)
        return orig(self)
    monkeypatch.setattr(Project, "reap_stale", reap)
    for _ in range(6):                                       # (REAP_S 2 s, and the queue's own first pass reaps
        time.sleep(1.1)                                      # once: at least one reap by a poll was due)
        assert c.get("/api/project").status_code == 200 and c.get("/api/project/queue").status_code == 200
    assert reaps == [], len(reaps)                           # (was one per REAP_S)
    j = p.new_job("Refine3D", {}, [], "dead")                # a running job whose process ended: failed by a poll
    p.set_status(j, "running")
    q = subprocess.Popen([sys.executable, "-c", "pass"])
    q.wait()
    p.update_params(j, run_pid=q.pid)
    end = time.monotonic() + 10
    st = None
    while time.monotonic() < end and st != "failed":
        st = next(x for x in c.get("/api/project").json()["jobs"] if x["id"] == j.id)["status"]
        time.sleep(0.2)
    assert st == "failed"


def test_job_json_names_its_inputs_by_one_query(tmp_path, monkeypatch):
    """job.json's inputs ({id: name}) come from one catalog query, not one connection per input: a parameter write
    of a job with four inputs opened five connections, now two."""
    import json
    p = Project(str(tmp_path / "p"))
    ins = [p.new_job("Select", {}, [], f"s{i}") for i in range(4)]
    j = p.new_job("Refine3D", {}, [x.id for x in ins], "r")
    made = _connections(monkeypatch)
    p.update_params(j, note=1)
    assert len(made) <= 2, len(made)
    with open(os.path.join(j.path, "job.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    assert d["inputs"] == {str(x.id): x.name for x in ins} and d["params"]["note"] == 1
    j2 = p.new_job("Select", {}, [ins[0].id], "gone")
    with p._db() as c:
        c.execute("UPDATE jobs SET inputs='[999]' WHERE id=?", (j2.id,))
    with pytest.raises(KeyError):                            # an input that is no job: as before
        p._write_job_json(p.job(j2.id))


def test_project_page_is_stamped_once_for_loads_close_together(dash, monkeypatch):
    """/project stamps its ~120 script and style URLs (a stat each) and compresses the page once per PAGE_KEEP_S,
    not at every load; after that time a changed file's stamp is in the page."""
    from celeris import webapp_jobs, webfiles
    p, jobs, c = dash
    stamps, orig = [], webfiles.stamp

    def stamp(name):
        stamps.append(name)
        return orig(name)
    monkeypatch.setattr(webfiles, "stamp", stamp)
    monkeypatch.setattr(webapp_jobs, "PAGE_KEEP_S", 60.0)
    a = c.get("/project")
    n = len(stamps)
    assert a.status_code == 200 and n > 50 and a.headers.get("content-encoding") == "gzip"
    for _ in range(4):
        b = c.get("/project")
        assert b.content == a.content and b.headers["cache-control"] == "no-store"
    assert c.get("/project", headers={"accept-encoding": "identity"}).text == a.text       # the plain page too
    assert len(stamps) == n, (len(stamps), n)                # (was n per load)
    monkeypatch.setattr(webapp_jobs, "PAGE_KEEP_S", 0.0)
    monkeypatch.setattr(webfiles, "stamp", lambda name: "changed")
    assert "dash.js?v=changed" in c.get("/project").text


def test_queue_pass_reads_each_summary_from_its_file(dash, monkeypatch):
    """The queue's pass keeps one catalog connection but no copy of the summaries (batch(summaries=False)): a summary
    another thread writes during the pass (a Stop's reason) is what the pass reads next, so writing one key of it
    back (scheduler.note_wait) does not undo that write."""
    import json
    from celeris import project as project_mod, scheduler
    p, jobs, c = dash
    j = p.new_job("Refine3D", {}, [], "q")
    p.set_status(j, "queued", dict(gpu_wait="GPU 0: busy"))
    assert c.get("/api/project").status_code == 200
    seen, orig = {}, scheduler.tidy_tickets

    def tidy(project):                                       # (called inside the pass's batch)
        seen["kept"] = project.db_path in project_mod._summaries_kept()
        seen["before"] = project.summary_of(j)
        th = threading.Thread(target=lambda: Project(p.root).write_summary(Project(p.root).job(j.id),
                                                                           dict(error="stopped by the user")))
        th.start()
        th.join()
        seen["after"] = project.summary_of(j)                # what note_wait would write back with gpu_wait changed
        return orig(project)
    monkeypatch.setattr(scheduler, "tidy_tickets", tidy)
    monkeypatch.setattr(scheduler, "next_job", lambda *a, **k: None)     # (nothing is started)
    c.app.state.queue_one(p, True, [], {}, [p])
    assert seen["before"].get("gpu_wait") == "GPU 0: busy"
    assert seen["kept"] is False and seen["after"] == dict(error="stopped by the user"), seen
    with p.batch():                                          # (the default batch keeps them, as before)
        a = p.summary_of(j)
        with open(os.path.join(j.path, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(other=1), fh)
        assert p.summary_of(j) == a
    assert p.summary_of(j) == dict(other=1)


def _upload_endpoint(c):
    return next(r.endpoint for r in c.app.routes if getattr(r, "path", "") == "/api/project/upload")


class _Body:
    """A request as project_upload reads it: the headers and the body's chunks."""
    def __init__(self, chunks, length=None):
        self.chunks = chunks
        self.headers = {} if length is None else {"content-length": str(length)}

    async def stream(self):
        for b in self.chunks:
            yield b


@pytest.mark.parametrize("step", ["mkstemp", "claim"])
def test_cancelled_upload_leaves_no_file(dash, monkeypatch, step):
    """A request cancelled while a step runs on its thread (the temporary file being made; the final name being
    claimed) waits for the step and removes what it made: no .part file, no empty file of the final name."""
    import tempfile
    p, jobs, c = dash
    assert c.get("/api/project").status_code == 200
    upload = _upload_endpoint(c)
    inside, go = threading.Event(), threading.Event()
    if step == "mkstemp":
        orig = tempfile.mkstemp

        def slow(*a, **k):
            out = orig(*a, **k)
            inside.set()
            go.wait(10)
            return out
        monkeypatch.setattr(tempfile, "mkstemp", slow)
    else:
        orig_chmod = os.chmod

        def slow_chmod(*a, **k):                             # (claim_name: after the final name was made)
            inside.set()
            go.wait(10)
            return orig_chmod(*a, **k)
        monkeypatch.setattr(os, "chmod", slow_chmod)

    async def run():
        task = asyncio.ensure_future(upload(_Body([b"x" * 1000]), name="m.mrc", kind="map"))
        while not inside.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.05)
        go.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())
    d = p.abs("uploads/maps")
    assert os.listdir(d) == [], os.listdir(d)


def test_uploads_under_way_count_for_the_free_disk_check(dash, monkeypatch):
    """Two uploads that each fit the free disk but not together: the second is refused while the first is still
    being written (its announced bytes are reserved), and accepted once the first is done."""
    import shutil
    from collections import namedtuple
    from celeris import webapp_views
    p, jobs, c = dash
    assert c.get("/api/project").status_code == 200
    data = os.urandom(200_000)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda d: usage(10 ** 12, 0, int(1e9) + 300_000))   # room for one
    monkeypatch.setattr(webapp_views, "UPLOAD_WRITE_BYTES", 1 << 16)
    upload = _upload_endpoint(c)

    async def run():
        started, go = asyncio.Event(), asyncio.Event()

        class Slow(_Body):
            async def stream(self):
                yield data[:1000]
                started.set()
                await go.wait()
                yield data[1000:]
        one = asyncio.ensure_future(upload(Slow([], len(data)), name="a.mrc", kind="map"))
        await started.wait()
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as e:
            await upload(_Body([data], len(data)), name="b.mrc", kind="map")
        assert e.value.status_code == 400 and "not enough free disk" in e.value.detail
        go.set()
        assert (await one)["path"] == "uploads/maps/a.mrc"
        assert webapp_views._UPLOADS == {}
        assert (await upload(_Body([data], len(data)), name="b.mrc", kind="map"))["path"] == "uploads/maps/b.mrc"
    asyncio.run(run())
    assert sorted(os.listdir(p.abs("uploads/maps"))) == ["a.mrc", "b.mrc"]


def test_log_tail_keeps_a_whole_last_line_and_whole_characters(dash):
    """A tail that starts exactly at a line's start keeps that line (it was dropped: an empty answer for a last line
    as long as the tail), and one line longer than the tail is cut at a whole character."""
    p, jobs, c = dash
    j = p.new_job("Refine3D", {}, [], "r")
    os.makedirs(os.path.dirname(j.log_path), exist_ok=True)
    u = f"/api/project/log?job={j.name}"
    last = "y" * 3999
    with open(j.log_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("first line\n" + last + "\n")
    d = c.get(u + "&tail=4000").json()                       # (the tail = the last line and its line end)
    assert d["text"] == last + "\n" and d["offset"] == os.path.getsize(j.log_path)
    assert c.get(u + "&tail=3990").json()["text"] == "y" * 3989 + "\n"     # no line start in the tail: its end
    with open(j.log_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("é" * 3000)                                 # one line of two-byte characters, no line end
    d = c.get(u + "&tail=1001").json()                       # (cut inside a character: from that character's start)
    assert d["text"] == "é" * 501 and d["offset"] == 6000
    with open(j.log_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("abcé")
    assert c.get(u + "&tail=1").json() == dict(text="é", offset=5, status="running")     # (was an empty text)
    assert c.get(u + "&tail=2").json()["text"] == "é" and c.get(u + "&tail=3").json()["text"] == "cé"
    assert c.get(u + "&tail=50").json()["text"] == "abcé"    # (shorter than the tail: the whole line)
    with open(j.log_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("ab\n€")                                    # (three bytes; the line start is 3 bytes before the end)
    assert [c.get(u + f"&tail={k}").json()["text"] for k in (1, 2, 3, 4)] == ["€", "€", "€", "€"]


def test_job_json_of_a_job_with_very_many_inputs(tmp_path, monkeypatch):
    """The names of a job's inputs are asked 500 at a time: a job with more inputs than SQLite takes values in one
    statement (the limit is set to 550 here) still gets its job.json."""
    import json
    import sqlite3
    from celeris import catalogdb
    p = Project(str(tmp_path / "p"))
    a = p.new_job("Select", {}, [], "a")
    j = p.new_job("Select", {}, [a.id], "many")
    ids = list(range(100_000, 101_200)) + [a.id]             # (rows made directly: 1,201 inputs)
    with p._db() as c:
        c.executemany("INSERT INTO jobs (id, type, name, label, params, inputs, status, created, updated) "
                      "VALUES (?, 'Select', ?, '', '{}', '[]', 'finished', 0, 0)", [(i, f"{i}_select") for i in ids[:-1]])
        c.execute("UPDATE jobs SET inputs=? WHERE id=?", (json.dumps(ids), j.id))
    orig = catalogdb.connect

    def connect(*args, **kw):
        conn = orig(*args, **kw)
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 550)
        return conn
    monkeypatch.setattr(catalogdb, "connect", connect)
    p._write_job_json(p.job(j.id))
    with open(os.path.join(j.path, "job.json"), encoding="utf-8") as fh:
        d = json.load(fh)["inputs"]
    assert len(d) == 1201 and d[str(a.id)] == a.name and d["101199"] == "101199_select"


def test_figure_made_while_the_folder_is_listed_is_not_missed(dash, monkeypatch):
    """A figure made after its folder was listed and before the walk went on is in the next poll's answer: the
    folder's time is read before the listing (read after, it covered the figure the list lacked, and the polls
    trusted that list for 30 s), and a folder changed within LISTING_SETTLE_S of the walk is walked again."""
    from celeris import webapp_jobs
    p, jobs, c = dash
    j = p.new_job("Refine3D", {}, [], "r")
    p.set_status(j, "running")
    p.update_params(j, run_pid=os.getpid())
    figs = os.path.join(j.path, "figures")
    os.makedirs(figs, exist_ok=True)

    def figure(name):
        with open(os.path.join(figs, name + ".tmp"), "wb") as fh:
            fh.write(b"png")
        os.replace(os.path.join(figs, name + ".tmp"), os.path.join(figs, name))
    figure("a.png")
    old = time.time() - 60
    for d in (figs, j.path):                                 # (settled folders: nothing changed for a minute)
        os.utime(d, (old, old))
    orig, late = os.walk, []

    def walk(top, *a, **k):
        for dp, dn, fn in orig(top, *a, **k):
            if dp == figs and not late:                      # listed already (fn): a figure made right now
                late.append(1)
                figure("b.png")
            yield dp, dn, fn
    monkeypatch.setattr(os, "walk", walk)
    monkeypatch.setattr(webapp_jobs, "LISTING_SETTLE_S", 0.0)       # (the first fix alone: the time read before)
    u = f"/api/project/jobstate?job={j.name}"
    names = lambda: sorted(os.path.basename(f["path"]) for f in c.get(u).json()["figures"])     # noqa: E731
    assert names() == ["a.png"] and late                     # (this walk listed the folder before b.png)
    assert names() == ["a.png", "b.png"]                     # the next poll: was ["a.png"] for 30 s
    monkeypatch.setattr(webapp_jobs, "LISTING_SETTLE_S", 2.0)
    walks = []
    monkeypatch.setattr(os, "walk", lambda top, *a, **k: (walks.append(top), orig(top, *a, **k))[1])
    figure("c.png")                                          # the folder changed just now: walked at each poll
    assert names() == ["a.png", "b.png", "c.png"] and names() == ["a.png", "b.png", "c.png"]
    assert len(walks) == 2
    for d in (figs, j.path):
        os.utime(d, (old, old))
    names()                                                  # (walked once more: the times moved), then kept
    n = len(walks)
    names()
    assert len(walks) == n


def test_upload_cancelled_twice_in_its_first_step_leaves_nothing(dash, monkeypatch):
    """A request cancelled a second time while its first step is still blocked on its thread (a slow disk) ends at
    once - and the step, when it comes back, is followed by the cleanup: no temporary file, no reservation left."""
    import shutil
    from celeris import webapp_views
    p, jobs, c = dash
    assert c.get("/api/project").status_code == 200
    upload = _upload_endpoint(c)
    inside, go, orig = threading.Event(), threading.Event(), shutil.disk_usage

    def slow(d):
        inside.set()
        go.wait(10)
        return orig(d)
    monkeypatch.setattr(shutil, "disk_usage", slow)

    async def run():
        task = asyncio.ensure_future(upload(_Body([b"x" * 1000], 1000), name="m.mrc", kind="map"))
        while not inside.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.05)
        task.cancel()                                        # (the second one ends the request's wait for its cleanup)
        with pytest.raises(asyncio.CancelledError):
            await task
        go.set()                                             # the step comes back only now
        end = time.monotonic() + 10
        d = p.abs("uploads/maps")
        while time.monotonic() < end and (webapp_views._UPLOADS or os.listdir(d)):
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.3)                             # (and nothing is made after)
        assert webapp_views._UPLOADS == {} and os.listdir(d) == [], (webapp_views._UPLOADS, os.listdir(d))
    asyncio.run(run())


def test_upload_never_takes_the_uploads_lock_on_the_event_loop(dash, monkeypatch):
    """The lock over the uploads under way is taken on the steps' threads only and not held across the free-disk
    look-up: a slow look-up of one upload held it while another upload's end took it on the event loop."""
    import shutil
    from celeris import webapp_views
    p, jobs, c = dash
    seen, held, real, orig = [], [0], threading.Lock(), shutil.disk_usage

    class Lock:
        def __enter__(self):
            seen.append(_on_loop())
            real.acquire()
            held[0] += 1

        def __exit__(self, *a):
            held[0] -= 1
            real.release()
    monkeypatch.setattr(webapp_views, "_UPLOAD_LOCK", Lock())
    usage = []
    monkeypatch.setattr(shutil, "disk_usage", lambda d: (usage.append(held[0]), orig(d))[1])
    data = os.urandom(50_000)
    r = c.post("/api/project/upload", params=dict(kind="map", name="m.mrc"), content=data)
    assert r.status_code == 200, r.text
    assert c.post("/api/project/upload", params=dict(kind="map", name="e.mrc"), content=b"").status_code == 400
    assert len(seen) >= 2 and not any(seen), seen            # (reserved and released: never on the loop)
    assert usage and not any(usage), usage                   # (the look-up: without the lock)
    assert webapp_views._UPLOADS == {}


def test_cancelled_stalled_uploads_take_no_second_thread_each(dash, monkeypatch):
    """Sixteen uploads stalled in a step on a slow disk and then cancelled keep the sixteen threads their steps
    run on and no more: the cleanup is done by the step when it comes back, not by a second thread waiting behind
    it (32 threads before: the shared pool's all, so every other request waited for the disk)."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    from celeris import webapp_views
    p, jobs, c = dash
    assert c.get("/api/project").status_code == 200
    upload = _upload_endpoint(c)
    inside, go, orig, lock = [], threading.Event(), shutil.disk_usage, threading.Lock()

    def slow(d):
        with lock:
            inside.append(1)
        go.wait(20)
        return orig(d)
    monkeypatch.setattr(shutil, "disk_usage", slow)
    N = 16

    async def run():
        pool = ThreadPoolExecutor(64)
        asyncio.get_running_loop().set_default_executor(pool)
        tasks = [asyncio.ensure_future(upload(_Body([b"x" * 100], 100), name=f"m{i}.mrc", kind="map")) for i in range(N)]
        while len(inside) < N:
            await asyncio.sleep(0.01)
        for t in tasks:
            t.cancel()
        await asyncio.sleep(0.5)
        used = len(pool._threads)
        assert await asyncio.wait_for(asyncio.to_thread(lambda: 7), 5) == 7      # another request's work runs
        for t in tasks:
            t.cancel()                                       # (a second time: the requests end, the steps still out)
        await asyncio.gather(*tasks, return_exceptions=True)
        assert N <= used <= N + 1, used                      # (not 2 N)
        go.set()                                             # the disk answers: every step cleans up after itself
        end = time.monotonic() + 15
        d = p.abs("uploads/maps")
        while time.monotonic() < end and (webapp_views._UPLOADS or os.listdir(d)):
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.3)
        assert webapp_views._UPLOADS == {} and os.listdir(d) == [], (len(webapp_views._UPLOADS), os.listdir(d))
        assert len(pool._threads) <= N + 2
        pool.shutdown(wait=True)
    asyncio.run(run())


def test_a_job_that_cannot_be_started_fails_and_the_queue_goes_on(dash):
    """A queued job whose start raised before its process existed (its folder not writable) was put back in the queue
    and taken again on every pass for ever: it never failed, and the exception ended the pass, so no job behind it
    started. It is failed with the reason after a few tries and the pass goes on without it."""
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("needs a folder this user cannot write")
    p, _jobs, c = dash
    assert c.get("/api/project").status_code == 200      # (the project served: its queue runs)
    a = p.new_job("Starred", {}, [], "unwritable")
    os.chmod(a.path, 0o555)                              # (its process log cannot be opened)
    b = p.new_job("Starred", {}, [], "fine")
    try:
        p.set_status(b, "queued", {})
        with p._db() as db:                              # (queued with its folder already read-only)
            db.execute("UPDATE jobs SET status='queued' WHERE id=?", (a.id,))
        t0 = time.time()
        while time.time() - t0 < 60 and not (p.job(a.id).status == "failed" and p.job(b.id).status == "finished"):
            time.sleep(0.5)
        assert p.job(b.id).status == "finished", "the job behind it was never started"
        assert p.job(a.id).status == "failed"
    finally:
        os.chmod(a.path, 0o755)


def test_run_again_says_which_jobs_it_queued_again(dash):
    """The Run again route names the jobs that had failed only because this one had and are queued again with it."""
    p, jobs, c = dash
    a = p.new_job("Refine3D", {}, [jobs[0].id], "refine")
    b = p.new_job("Sharpen", {"refine": a.id}, [a.id], "sharpen")
    p.set_status(p.job(a.id), "failed", {"error": "out of memory"})
    p.set_status(p.job(b.id), "failed", {"error": f"input {a.name} did not finish"})
    r = c.post("/api/project/rerun", json={"job": a.name})
    assert r.status_code == 200, r.text
    assert r.json()["requeued"] == [b.name] and b.name in r.json()["notice"]
    assert p.job(b.id).status in ("queued", "failed", "running")          # (the queue may already have taken it up)
    assert c.get("/api/project/job", params={"job": a.name}).json()["params"]["requeued_with"] == [b.name]
