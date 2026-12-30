# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Rows marked running with no process (runstate.py): a row copied from another project's catalog, a run on another
machine whose run log or heartbeat says it ended, a run whose final status the catalog refused (handed over and written
by the reaper), stale heartbeats (still running for every guard, not holding the automatic update; failed only when the
batch system no longer lists the job, or after a day of silence), clock skew, reruns by the same process, the update
check's checkout comparison, and runs that do run (here, on another machine with a fresh heartbeat, suspended, on a
cluster lane) never reaped. CPU, about a minute.

    pytest -q tests/test_stale_running.py
"""
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from celeris import catalogdb, runstate, webapp
from celeris.project import Project, run_log

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE_SCHED = os.path.join(REPO, "tests", "fake_sched")
DAY = 24 * 3600.0
HERE_CODE = os.path.dirname(os.path.dirname(os.path.abspath(runstate.__file__)))


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.delenv("CELERIS_CATALOG_LEASE", raising=False)
    catalogdb._refusals.clear()
    runstate.forget()
    yield
    runstate.forget()
    webapp.stop_background()


def _age(job, seconds):
    """Every file and folder of the job written `seconds` ago."""
    t = time.time() - seconds
    for d, subs, files in os.walk(job.path):
        for f in files:
            os.utime(os.path.join(d, f), (t, t))
        os.utime(d, (t, t))


def _elsewhere(p, job, host="gpunode5", pid=4242, started_ago=0.0, **kw):
    """The row as a run on another machine records it."""
    p.update_params(job, run_host=host, run_pid=pid, run_proc=None, run_started=time.time() - started_ago, **kw)
    return p.job(job.id)


def _stamp(ago):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - ago))


def _log(job, lines):
    with open(job.log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _beat(job, ago=0.0, mtime_ago=None, **kw):
    """A heartbeat of the row's run, written `ago` seconds ago by its clock (file mtime: mtime_ago, default the same)."""
    p = job.params
    rec = dict(pid=p["run_pid"], host=p["run_host"], run_started=p["run_started"], root=kw.pop("root", None),
               job=job.id, started=p["run_started"], beat=time.time() - ago, code=kw.pop("code", HERE_CODE))
    rec.update(kw)
    runstate._write_json(runstate.beat_path(job), rec)
    t = time.time() - (ago if mtime_ago is None else mtime_ago)
    os.utime(runstate.beat_path(job), (t, t))
    return rec


def _copy(a, j, tmp_path):
    """An agent's plain copy of a catalog (sqlite file copied, job folders linked)."""
    b_root = str(tmp_path / "copy")
    os.makedirs(os.path.join(b_root, "jobs"))
    shutil.copyfile(a.db_path, os.path.join(b_root, "project.db"))        # (a plain file copy, no Celeris function)
    shutil.copyfile(os.path.join(a.root, "project.json"), os.path.join(b_root, "project.json"))
    os.symlink(j.path, os.path.join(b_root, "jobs", j.name))
    return Project(b_root)


def _sched(monkeypatch, tmp_path, records=()):
    """The fake batch commands first on PATH (tests/fake_sched), with these job records."""
    if os.name == "nt":
        pytest.skip("the stand-ins for the batch commands are shell scripts")
    d = tmp_path / "sched"
    d.mkdir(exist_ok=True)
    for r in records:
        (d / f"{r['id']}.json").write_text(json.dumps(r), encoding="utf-8")
    monkeypatch.setenv("FAKE_SCHED_DIR", str(d))
    monkeypatch.setenv("FAKE_SCHED_PYTHON", sys.executable)
    monkeypatch.setenv("PATH", FAKE_SCHED + os.pathsep + os.environ["PATH"])


# ------------------------------------------------------------------------------------------- copied, ended, lost
def test_a_copied_row_without_a_heartbeat_is_reaped_after_a_day(tmp_path):
    """Code before the heartbeat: a copied row of a run elsewhere, nothing of it written for days and no heartbeat -
    the day's silence fails it (the copied verdict needs a heartbeat: next test)."""
    a = Project(str(tmp_path / "src"))
    j = _elsewhere(a, a.new_job("Select", {}, [], "ran_there"), started_ago=13 * DAY)
    _log(j, [f"{_stamp(13 * DAY)} started: run_select (pid 4242 on gpunode5)",
             f"{_stamp(13 * DAY)} Celeris ?, commit 79674c1328 (main), /code/celeris, Python 3.12.13",
             f"{_stamp(13 * DAY - 60)} [fsc] map: corrected 4.20 A"])
    _age(j, 13 * DAY)
    b = _copy(a, j, tmp_path)
    bj = b.job(j.id)
    assert bj.status == "running" and not b.is_running(bj)
    assert b.reap_stale() == [bj.name]
    bj = b.job(j.id)
    assert bj.status == "failed" and b.summary_of(bj)["error"].startswith("lost: nothing of it has been written since")


def test_a_row_another_machine_is_still_making_is_not_lost(tmp_path):
    """A row another host is making (new_job: running under its pid and host, no run_started, no files yet - an
    Import registering movies from a script on a node) read as silent for a day at once: "lost", failed, and the
    job queued on it failed. It counts from its folder's time; a day of silence after that still fails it."""
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Import", {}, [], "movies")
    p.update_params(j, run_host="gpunode5", run_pid=4242, run_proc=None)
    j = p.job(j.id)
    assert "run_started" not in j.params or j.params["run_started"] is None
    assert runstate.remote_state(p, j)[0] == "alive" and p.is_running(j)
    assert p.reap_stale() == [] and p.job(j.id).status == "running"
    _age(j, 2 * DAY)
    runstate.forget()
    assert runstate.remote_state(p, p.job(j.id))[0] == "lost"


def test_a_job_claimed_again_on_another_machine_is_not_lost_before_its_process_writes(tmp_path):
    """A stopped job run again by another machine's queue (a second dashboard, a script's queue on the shared
    project): the claim writes run_host / run_pid / run_claimed and keeps the last run's run_started until the new
    process writes its own. With the last run days ago, that row read as a day's silence at once - "lost", failed by
    this dashboard's reaper while the other machine was starting it. The claim counts as its start; a day of silence
    after the claim still fails it."""
    p = Project(str(tmp_path / "p"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "again"), started_ago=3 * DAY)
    _log(j, [f"{_stamp(3 * DAY)} started: run_select (pid 4242 on gpunode5)", f"{_stamp(3 * DAY - 60)} ended: finished"])
    _age(j, 3 * DAY)
    p.update_params(j, run_pid=777, run_claimed=time.time())         # (scheduler._claim_token on gpunode5)
    j = p.job(j.id)
    assert runstate.remote_state(p, j)[0] == "alive" and p.is_running(j)
    assert p.reap_stale() == [] and p.job(j.id).status == "running"
    runstate.forget()
    assert runstate.remote_state(p, p.job(j.id), now=time.time() + 2 * DAY)[0] == "lost"


def test_a_frozen_heartbeat_naming_another_project_is_a_copy(tmp_path):
    """A heartbeat of this run that names another project's catalog and has stayed unchanged for COPY_FROZEN_S on this
    machine's clock: the row was copied from there - not running in the copy, while it runs in its own project. A
    heartbeat still being written (the same folder through another mount) is no copy, nor is one whose own time is old
    at first sight (a node's clock behind, a dashboard just restarted)."""
    a = Project(str(tmp_path / "src"))
    j = _elsewhere(a, a.new_job("Select", {}, [], "runs_there"))
    _beat(j, ago=60, root=a.root)
    b = _copy(a, j, tmp_path)
    assert runstate.remote_state(b, b.job(j.id))[0] == "alive"        # (fresh: no verdict yet)
    runstate.forget()
    _beat(j, ago=2 * runstate.COPY_FROZEN_S, root=a.root)
    t = time.time()
    assert runstate.remote_state(b, b.job(j.id), now=t)[0] == "alive"       # (first sight: not yet)
    assert runstate.remote_state(b, b.job(j.id), now=t + runstate.COPY_FROZEN_S - 10)[0] == "alive"
    assert runstate.remote_state(b, b.job(j.id), now=t + runstate.COPY_FROZEN_S + 1)[0] == "copied"
    runstate.forget()
    runstate.remote_state(b, b.job(j.id), now=time.time() - runstate.COPY_FROZEN_S - 5)   # (first seen 5 min ago)
    assert a.is_running(a.job(j.id))                     # (in its own project: by its files, 0.5 h)
    assert not b.is_running(b.job(j.id))
    assert b.reap_stale() == [j.name] and "copied from that project's catalog" in b.summary_of(b.job(j.id))["error"]
    assert a.job(j.id).status == "running"


def test_a_run_on_another_machine_whose_log_ended_is_reaped(tmp_path):
    """Code before the heartbeat, on a cluster node: the run log's start line of this pid and host is followed by its
    FAILED line (here: the catalog refused its final write) - over END_GRACE_S after this machine first saw the end,
    whatever the log's own times and mtime (another clock) say."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "inline"), pid=2325674, started_ago=3600)
    _log(j, [f"{_stamp(3500)} started: run_select (pid 2325674 on gpunode5)",
             f"{_stamp(3500)} Celeris 0.3.0, /elsewhere/code_g/celeris, Python 3.12.15, torch 2.14.1",
             f"{_stamp(3300)} FAILED after 222.0 s: CatalogRefused('the project ... is served by the Celeris "
             "dashboard on gpunode1')", "Traceback (most recent call last):", "celeris.catalogdb.CatalogRefused: ..."])
    _age(j, 3000)                                        # (the node's clock: written long ago)
    assert p.is_running(j)                               # (first seen now: its process may still write its status)
    assert p.reap_stale() == []
    runstate.forget()
    t0 = time.time()
    assert runstate.remote_state(p, j, now=t0 - runstate.END_GRACE_S - 5)[0] == "alive"     # (first seen then)
    assert runstate.remote_state(p, j, now=t0)[0] == "ended"
    assert runstate.code_root(j) == "/elsewhere/code_g"
    runstate._cache.clear()
    assert p.reap_stale() == [j.name]
    err = p.summary_of(p.job(j.id))["error"]
    assert err.startswith("lost: its run (pid 2325674 on gpunode5) ended (run log: FAILED after 222.0 s")


def test_an_older_run_in_the_log_says_nothing_of_this_one(tmp_path):
    """The log's last start line is another process's, or this pid's from before the row's run_started (an MCP server
    running the job again): no conclusion from the log - recent files keep the row running."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "again"), pid=7, started_ago=60)
    _log(j, [f"{_stamp(DAY)} started: run_select (pid 6 on gpunode5)", f"{_stamp(DAY - 300)} finished in 300.0 s"])
    assert p.is_running(j) and p.reap_stale() == []
    _log(j, [f"{_stamp(DAY)} started: run_select (pid 7 on gpunode5)", f"{_stamp(DAY - 300)} finished in 300.0 s"])
    runstate.forget()
    runstate.remote_state(p, j, now=time.time() - 600)
    assert runstate.remote_state(p, j, now=time.time())[0] == "alive"
    assert p.is_running(j) and p.reap_stale() == []


def test_a_rerun_by_the_same_process_ignores_the_last_runs_files(tmp_path):
    """The same process runs the job again after a failure (an MCP server, a notebook), through the real calls: the
    new run gets a run_started of its own, so the first run's ended heartbeat and its hand-over say nothing about it
    (seen from another machine: the row and the beat renamed to another host)."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Select", {}, [], "rerun")
    p.set_status(j, "running")
    j = p.job(j.id)
    r1 = j.params["run_started"]
    with pytest.raises(RuntimeError):
        with run_log([j], log=lambda *a: None, what="first"):
            assert runstate.hand_over(j, "failed", dict(error="first run"), "refused")
            raise RuntimeError("the first run fails")
    p.set_status(p.job(j.id), "failed", dict(error="x"))
    time.sleep(2.5)
    p.set_status(p.job(j.id), "running")                  # (run_job's start of the second run, same process)
    j = p.job(j.id)
    assert j.params["run_started"] - r1 >= 2.0
    rec = json.load(open(runstate.beat_path(j), encoding="utf-8"))
    assert rec.get("ended") and rec["run_started"] == r1
    runstate._write_json(runstate.beat_path(j), dict(rec, host="nodeB"))
    p.update_params(j, run_host="nodeB")
    j = p.job(j.id)
    assert runstate.handed_over(j) is None
    now = time.time()
    assert runstate.remote_state(p, j, now=now)[0] == "alive"
    assert runstate.remote_state(p, j, now=now + 200)[0] == "alive"
    runstate._cache.clear()
    assert p.is_running(j) and p.reap_stale() == [] and p.job(j.id).status == "running"
    # a record of this run whose run_started is a little off (its float as stored) is this run's
    rec = _beat(j, ago=0, ended=time.time())
    runstate._write_json(runstate.beat_path(j), dict(rec, run_started=rec["run_started"] + 1e-6))
    runstate.forget()
    runstate.remote_state(p, j, now=time.time() - 600)
    assert runstate.remote_state(p, j, now=time.time())[0] == "ended"


# ------------------------------------------------------------------------------------------------- the hand-over
def _run_child(script: str, *args, env=None) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""), CELERIS_DEVICE="cpu",
               **(env or {}))
    return subprocess.run([sys.executable, "-c", textwrap.dedent(script), *args], env=env, capture_output=True,
                          text=True, timeout=120)


REFUSED_RUN = """
    import json, os, sys, time
    from celeris import catalogdb
    catalogdb.on_network = lambda p: True                  # (a project on a network file system)
    from celeris.project import Project, run_log
    p = Project(sys.argv[1])
    j = p.new_job("Select", {}, [], "inline")              # (this process's: run_pid / run_host)
    p.set_status(j, "running")
    with open(os.path.join(p.root, catalogdb.OWNER), "w") as f:      # meanwhile another machine's dashboard opens it
        json.dump(dict(host="dashboard-machine", pid=1234, start=None, url="http://x:8820/project", beat=time.time()), f)
    catalogdb.release_lease(p.root)                         # (and this process holds no writer lease: refused)
    catalogdb._refusals.clear()
    with run_log([j], log=lambda *a: None, what="inline") as lg:
        p.set_status(j, "finished", dict(resolution_a=4.2))         # refused: handed over
        lg("done")
    p.set_status(j, "failed", dict(error="late"))                  # a finished hand-over stays
    print(json.dumps(dict(id=j.id, pid=os.getpid())))
"""


def _refused(tmp_path):
    root = str(tmp_path / "prj")
    Project(root)
    r = _run_child(REFUSED_RUN, root)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    os.remove(os.path.join(root, catalogdb.OWNER))          # (the serving dashboard: it may write)
    catalogdb._refusals.clear()
    return Project(root), out


def test_a_refused_final_status_is_handed_over(tmp_path):
    """A job run inline on a machine that may not write the catalog (another machine's dashboard opened the project
    while it ran): its final status goes to the job folder, and the reaper of the serving side writes it once."""
    p, out = _refused(tmp_path)
    j = p.job(out["id"])
    assert j.status == "running"
    d = runstate.handed_over(j)
    assert d["status"] == "finished" and d["summary"]["resolution_a"] == 4.2 and "dashboard-machine" in d["reason"]
    assert p.reap_stale() == [j.name]
    j = p.job(out["id"])
    s = p.summary_of(j)
    assert j.status == "finished" and s["resolution_a"] == 4.2 and s["handed_over"]["pid"] == out["pid"]
    assert runstate.handed_over(j) is None and not glob.glob(runstate.handover_path(j) + "*")    # (written once)
    assert json.load(open(runstate.beat_path(j), encoding="utf-8"))["ended"]


def test_a_claimed_hand_over_is_written_by_its_claimer_only(tmp_path):
    """Two reapers (the queue pass and the dashboard's thread): the one that renamed the file writes it; the other
    leaves the row alone meanwhile - neither fails it. A claimer that died: its claim is taken again."""
    p, out = _refused(tmp_path)
    j = p.job(out["id"])
    path = runstate.handover_path(j)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        claim = f"{path}.claim{socket.gethostname()}_{other.pid}_1"
        os.rename(path, claim)
        assert runstate.take_over(p, j) == "busy"
        assert p.reap_stale() == [] and p.job(j.id).status == "running"
    finally:
        other.kill()
        other.wait()
    assert p.reap_stale() == [j.name]
    assert p.job(j.id).status == "finished" and not os.path.exists(claim)


def test_a_rerun_soon_after_the_last_start_ignores_its_hand_over(tmp_path):
    """The same process runs the job again 1.5 s after the last run started (a quick light job in a notebook or an
    MCP server): the last run's hand-over is another run's, so neither handed_over nor take_over adopts it."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Select", {}, [], "quick")
    p.set_status(j, "running")
    j = p.job(j.id)
    assert runstate.hand_over(j, "failed", dict(error="first run"), "refused")
    p.update_params(j, run_started=j.params["run_started"] + 1.5)          # (the second run of this process)
    j = p.job(j.id)
    assert runstate.handed_over(j) is None
    assert runstate.take_over(p, j) is None and p.job(j.id).status == "running"


def test_take_over_writes_only_over_the_run_it_judged(tmp_path):
    """A row read by the reaper, then started again by the same process before the status is written (still
    running): the earlier run's hand-over is not written over the new run."""
    p, out = _refused(tmp_path)
    old = p.job(out["id"])
    assert runstate.handed_over(old)["status"] == "finished"
    p.update_params(p.job(out["id"]), run_started=old.params["run_started"] + 60.0)    # (a new run since the read)
    assert runstate.take_over(p, old) == "busy"
    assert p.job(out["id"]).status == "running"


def test_a_hand_over_of_a_run_that_ended_in_a_process_still_open_is_taken(tmp_path):
    """A job run inline in a process that stays open (a notebook, an MCP server) hands its final status over (a
    refused write) and its run ends: the reaper in that same process took the row for a start that failed
    (_never_started) and wrote failed over the finished result; one in another process of this host saw the pid alive
    and waited until the notebook closed. The run's ended heartbeat and its hand-over are enough."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Select", {}, [], "notebook")
    p.set_status(j, "running")
    p.update_params(p.job(j.id), run_started=time.time() - 120)         # (started 2 min ago, in this process)
    j = p.job(j.id)
    with run_log([j], log=lambda *a: None, what="inline"):
        assert runstate.hand_over(j, "finished", dict(resolution_a=4.2), "refused")
    assert p.is_running(j)                               # (the process is alive: this one)
    assert p.reap_stale() == [j.name]
    j = p.job(j.id)
    assert j.status == "finished" and p.summary_of(j)["resolution_a"] == 4.2


def test_a_claim_is_judged_by_is_process_alive(tmp_path, monkeypatch):
    """Another process's claim on this host: alive by project.is_process_alive (os.kill(pid, 0) ends a process on
    Windows) - busy while it lives."""
    import celeris.project as cp
    p, out = _refused(tmp_path)
    j = p.job(out["id"])
    path = runstate.handover_path(j)
    claim = f"{path}.claim{socket.gethostname()}_424242_1"
    os.rename(path, claim)
    asked = []
    monkeypatch.setattr(cp, "is_process_alive", lambda pid: asked.append(pid) or True)
    monkeypatch.setattr(runstate.os, "kill", lambda *a: pytest.fail("os.kill called"))
    assert runstate.take_over(p, j) == "busy" and asked == [424242]
    monkeypatch.setattr(cp, "is_process_alive", lambda pid: False)
    assert runstate.take_over(p, j) is True and p.job(j.id).status == "finished"


def test_a_rename_that_fails_leaves_the_row_and_an_own_claim_is_taken_again(tmp_path, monkeypatch):
    """The rename refused (a reader holds the file on Windows, a retried rename on NFS): busy, the row is left alone.
    A claim under this very process's pid with no take_over of it in progress (one cut short): taken again."""
    p, out = _refused(tmp_path)
    j = p.job(out["id"])
    path = runstate.handover_path(j)
    real = os.rename

    def refuse(a, b, *k, **kw):
        if a == path:
            raise PermissionError(13, "in use", a)
        return real(a, b, *k, **kw)
    monkeypatch.setattr(runstate.os, "rename", refuse)
    assert runstate.take_over(p, j) == "busy"
    assert p.reap_stale() == [] and p.job(j.id).status == "running"
    monkeypatch.setattr(runstate.os, "rename", real)
    real(path, f"{path}.claim{socket.gethostname()}_{os.getpid()}_99")
    assert p.reap_stale() == [j.name] and p.job(j.id).status == "finished"


def test_a_claim_names_its_process_not_only_its_pid(tmp_path, monkeypatch):
    """A claim carries its claimer's process start: a claim whose pid now belongs to another live process (a pid used
    again after the claimer died) is taken again; one of the live claimer itself is not. take_over's own claims carry
    the start of this process."""
    from celeris import catalogdb as cdb
    if cdb._proc_start(os.getpid()) is None:
        pytest.skip("no process start here (catalogdb._proc_start: /proc on Linux, Windows): claims name the pid alone")
    p, out = _refused(tmp_path)
    j = p.job(out["id"])
    path = runstate.handover_path(j)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        start = cdb._proc_start(other.pid)
        assert start is not None
        claim = f"{path}.claim{socket.gethostname()}_{other.pid}_1_s{start}"
        os.rename(path, claim)
        assert runstate.take_over(p, j) == "busy"           # (the claimer itself, alive)
        os.rename(claim, f"{path}.claim{socket.gethostname()}_{other.pid}_1_s{start + 1}")
        made = []
        real = os.rename

        def spy(a, b, *k, **kw):
            made.append(b)
            return real(a, b, *k, **kw)
        monkeypatch.setattr(runstate.os, "rename", spy)
        assert runstate.take_over(p, j) is True             # (another process under that pid: the claim is put back)
        assert p.job(j.id).status == "finished"
        assert any(m.endswith(f"_{os.getpid()}_{threading.get_ident()}_s{cdb._proc_start(os.getpid())}")
                   for m in made), made
    finally:
        other.kill()
        other.wait()


def test_a_hand_over_that_cannot_be_claimed_says_why(tmp_path, monkeypatch):
    """A hand-over whose rename keeps failing (a job folder of another user, a file held open): the row stays running,
    and once it lasts the job's summary and the page's note say why - written once; the status is written as soon as
    the file can be claimed, and the note goes with it."""
    p, out = _refused(tmp_path)
    j = p.job(out["id"])
    path = runstate.handover_path(j)
    real = os.rename

    def refuse(a, b, *k, **kw):
        if a == path:
            raise PermissionError(13, "Permission denied", a)
        return real(a, b, *k, **kw)
    monkeypatch.setattr(runstate.os, "rename", refuse)
    monkeypatch.setattr(runstate, "TAKE_STUCK_S", 0.0)
    writes = []
    real_write = p.write_summary
    monkeypatch.setattr(p, "write_summary", lambda job, summ, **kw: writes.append(1) or real_write(job, summ, **kw))
    for _ in range(runstate.TAKE_STUCK_TRIES - 1):
        assert p.reap_stale() == []
    assert "handover_stuck" not in p.summary_of(p.job(j.id))
    for _ in range(3):
        assert p.reap_stale() == []
    j = p.job(j.id)
    assert j.status == "running" and len(writes) == 1
    n = p.summary_of(j)["handover_stuck"]
    assert n["status"] == "finished" and "Permission denied" in n["error"] and n["file"] == os.path.basename(path)
    assert "could not be claimed by this dashboard's reaper" in runstate.note(p, j) and "(finished)" in runstate.note(p, j)
    runstate.forget()                                       # (a dashboard restarted: the summary still says it, and
    n = runstate.note(p, j)                                 # by whom - not as this process's own finding)
    assert f"could not be claimed (noted by pid {os.getpid()} on" in n and "this dashboard" not in n, n
    monkeypatch.setattr(runstate.os, "rename", real)
    assert p.reap_stale() == [j.name]
    j = p.job(j.id)
    assert j.status == "finished" and "handover_stuck" not in p.summary_of(j) and runstate.note(p, j) == ""


def test_a_later_run_counts_its_own_failed_claims(tmp_path, monkeypatch):
    """The hand-over file's name is the same for every run of the job: a later run whose hand-over cannot be claimed
    starts its own count, and an earlier run's note in the summary is not shown for it."""
    p, out = _refused(tmp_path)
    j = p.job(out["id"])
    path = runstate.handover_path(j)
    real = os.rename

    def refuse(a, b, *k, **kw):
        if a == path:
            raise PermissionError(13, "Permission denied", a)
        return real(a, b, *k, **kw)
    monkeypatch.setattr(runstate.os, "rename", refuse)
    monkeypatch.setattr(runstate, "TAKE_STUCK_S", 0.0)
    for _ in range(runstate.TAKE_STUCK_TRIES):
        assert p.reap_stale() == []
    assert runstate.note(p, p.job(j.id)) != "" and "handover_stuck" in p.summary_of(p.job(j.id))
    later = time.time() + 5                                 # (the same process runs the job again; its final write
    p.update_params(p.job(j.id), run_started=later)         # is refused as well)
    j = p.job(j.id)
    runstate._write_json(path, dict(json.load(open(path, encoding="utf-8")), run_started=later, written=time.time()))
    assert runstate.handed_over(j) is not None
    assert p.reap_stale() == []
    assert runstate._take_failed[runstate._fail_key(j)][1] == 1
    assert runstate.note(p, j) == ""                        # (one try of this run; the summary's note is the last run's)


def test_the_reaper_never_writes_over_a_status_written_meanwhile(tmp_path, monkeypatch):
    """A remote run's end is seen, and its own process writes finished between the reaper's read and its write: the
    reaper's failed is not written (_when running)."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "late"), pid=55, started_ago=3600)
    _beat(j, ago=0, ended=time.time())
    runstate.remote_state(p, j, now=time.time() - 600)
    runstate._cache.clear()
    late = Project(p.root)

    def writes_meanwhile(project, job):
        late.set_status(late.job(job.id), "finished", dict(resolution_a=3.1))
        return None
    monkeypatch.setattr(runstate, "take_over", writes_meanwhile)
    assert p.reap_stale() == []
    j = p.job(j.id)
    assert j.status == "finished" and p.summary_of(j).get("resolution_a") == 3.1


# ---------------------------------------------------------------------------------------------- the update check
def test_the_update_check_ignores_rows_with_no_process(tmp_path, monkeypatch):
    """The automatic update's busy check: a copied row and a run whose log ended do not hold it; a run on another
    machine that beats and imported this checkout does - also through another path to it (a path-mapped mount) or a
    path this machine does not see - one that imported another checkout here does not."""
    # (the dashboard's reaper, on its own thread, fails the copied row; between its summary and its status the row is
    # running with a file just written, which counts as alive: the rows are judged here, not cleaned up)
    monkeypatch.setattr(Project, "reap_stale", lambda self: [])
    a, b, c = Project(str(tmp_path / "a")), Project(str(tmp_path / "b")), Project(str(tmp_path / "c"))
    ja = _elsewhere(a, a.new_job("Select", {}, [], "copied"), started_ago=13 * DAY)
    _age(ja, 13 * DAY)
    jb = _elsewhere(b, b.new_job("Select", {}, [], "ended"), pid=99, started_ago=3600)
    _log(jb, [f"{_stamp(3500)} started: run_select (pid 99 on gpunode5)", f"{_stamp(3400)} FAILED after 1.0 s: x"])
    _age(jb, 600)
    runstate.remote_state(b, jb, now=time.time() - 600)            # (its end first seen 10 min ago)
    app = webapp.create(str(tmp_path / "web"), project_dir=a.root)
    from fastapi.testclient import TestClient
    t = TestClient(app)
    for q in (b, c):
        assert t.post("/api/project/open", json={"root": q.root}).status_code == 200
    busy = app.state.updates.hooks["busy"]
    runstate._cache.clear()
    assert not [x for x in busy() if "running" in x]
    jc = _elsewhere(c, c.new_job("Select", {}, [], "beats"), pid=5)
    mapped = str(tmp_path / "mnt_code")
    os.symlink(HERE_CODE, mapped)                          # (the checkout as another machine's mount names it)
    other = tmp_path / "other_checkout"
    (other / "celeris").mkdir(parents=True)
    (other / "celeris" / "__init__.py").write_text("", encoding="utf-8")
    for code, holds in ((HERE_CODE, True), (mapped, True), ("/not/on/this/machine", True), (str(other), False)):
        _beat(jc, ago=0, code=code)
        runstate._cache.clear()                            # (keeps when ends were first seen)
        got = [x for x in busy() if "running" in x]
        assert bool(got) == holds, code
        assert not got or ("1 job running" in got[0] and jc.name in got[0])
    _beat(jc, ago=2 * runstate.BEAT_STALE_S)               # stale: does not hold the update, still running
    _age(jc, 2 * runstate.BEAT_STALE_S)
    runstate._cache.clear()
    assert not [x for x in busy() if "running" in x]
    assert c.is_running(c.job(jc.id))
    r = t.get("/api/project/job", params=dict(job=jc.name, project=c.root), headers={"X-Celeris-Project": c.root})
    assert r.status_code == 200 and r.json()["run_note"].startswith("no heartbeat since ")
    assert "on gpunode5" in r.json()["run_note"]


def test_the_version_line_with_a_comma_in_the_path():
    rs = runstate._VERSION
    m = rs.match("2026-11-28 10:00:00 Celeris 0.9.0, commit 5fe4f42 (main), /data/a, b/code/celeris, Python 3.12.3, "
                 "torch 2.9.0+cu128")
    assert m and m.group(1) == "/data/a, b/code/celeris"
    m = rs.match("2026-11-28 10:00:00 Celeris 0.3.0, /x/celeris, Python 3.12.15")
    assert m and m.group(1) == "/x/celeris"


# ------------------------------------------------------------------------------------------- stale and suspended
def test_a_stale_heartbeat_is_running_and_failed_only_after_a_day(tmp_path):
    """Heartbeat fresh: running, however long its files have been quiet. Stale (30 min), no batch system to ask:
    still running - never reaped on the silence alone - until a day without a heartbeat and without a file of its
    own written; dashboard caches (data/NNN, job.json) do not count as the job's writes."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "long"), pid=31, started_ago=3 * DAY)
    _log(j, [f"{_stamp(3 * DAY)} started: run_select (pid 31 on gpunode5)"])
    _age(j, 3 * DAY)
    _beat(j, ago=0)
    assert p.is_running(j) and p.reap_stale() == []
    _beat(j, ago=2 * runstate.BEAT_STALE_S)
    runstate.forget()
    assert runstate.remote_state(p, j)[0] == "stale"
    assert p.is_running(j) and p.reap_stale() == [] and p.job(j.id).status == "running"
    assert runstate.note(p, p.job(j.id)).startswith("no heartbeat since")
    _beat(j, ago=DAY + 60)
    os.makedirs(j.data_path, exist_ok=True)               # (the dashboard writes there and in job.json)
    with open(os.path.join(j.data_path, "cache.png"), "w", encoding="utf-8") as f:
        f.write("x")
    p.update_params(j, note="touched by the dashboard")
    runstate.forget()
    assert p.reap_stale() == [j.name]
    assert "stopped writing its heartbeat" in p.summary_of(p.job(j.id))["error"]


def _judged(p, j):
    """remote_state once the batch refresher has answered (the first look only asks it: unknown meanwhile)."""
    runstate.remote_state(p, j)
    assert runstate.batch_wait()
    runstate._cache.clear()
    return runstate.remote_state(p, j)


ME = dict(user="me", cluster="fakecluster")
LSF_CASES = [   # (case, the heartbeat's batch record, the scheduler's record or None, verdict)
    ("done", dict(id="811", name="celeris_a"), dict(id=811, name="celeris_a", user="me", state="COMPLETED"), "lost"),
    ("exit", dict(id="812", name="celeris_b"), dict(id=812, name="celeris_b", user="me", state="FAILED"), "lost"),
    ("not found", dict(id="813", name="celeris_c"), None, "stale"),
    ("id used again", dict(id="814", name="celeris_d"), dict(id=814, name="someone_else", user="me", state="COMPLETED"),
     "stale"),
    ("suspended", dict(id="815", name="celeris_e"), dict(id=815, name="celeris_e", user="me", state="SUSPENDED"), "stale"),
    ("| in its name", dict(id="816", name="python run.py | tee out.log"),
     dict(id=816, name="python run.py | tee out.log", user="me", state="RUNNING"), "stale"),
    ("| in its name, ended", dict(id="817", name="python run.py | tee out.log"),
     dict(id=817, name="python run.py | tee out.log", user="me", state="COMPLETED"), "lost"),
    ("array element runs", dict(id="818", index="5", name="arr[5]"),
     dict(id=818, name="arr", user="me", state="RUNNING", elements={"1": dict(state="COMPLETED", name="arr[1]"),
                                                                     "5": dict(state="RUNNING", name="arr[5]")}),
     "stale"),
    ("array element ended", dict(id="819", index="1", name="arr[1]"),
     dict(id=819, name="arr", user="me", state="RUNNING", elements={"1": dict(state="COMPLETED", name="arr[1]"),
                                                                     "5": dict(state="RUNNING", name="arr[5]")}),
     "lost"),
    ("array element ended, no name", dict(id="823", index="5", name=None),
     dict(id=823, name="arr", user="me", state="RUNNING", elements={"1": dict(state="RUNNING", name="arr[1]"),
                                                                     "5": dict(state="COMPLETED", name="arr[5]")}),
     "lost"),
    ("another user", dict(id="820", name="celeris_f"), dict(id=820, name="celeris_f", user="other", state="COMPLETED"),
     "stale"),
    ("another cluster", dict(id="821", name="celeris_g", cluster="othercluster"),
     dict(id=821, name="celeris_g", user="me", state="COMPLETED"), "stale"),
    ("name cut by LSF", dict(id="822", name="celeris_a_very_long_job_name"),
     dict(id=822, name="celeris_a_very*", user="me", state="COMPLETED"), "lost"),
    ("name cut at its start", dict(id="824", name="celeris_a_very_long_job_name"),
     dict(id=824, name="*ry_long_job_name", user="me", state="COMPLETED"), "lost"),
    ("cut at its start, another name", dict(id="825", name="celeris_a_very_long_job_name"),
     dict(id=825, name="*another_job_name", user="me", state="COMPLETED"), "stale"),
]


@pytest.mark.parametrize("case,batch,record,verdict", LSF_CASES, ids=[c[0] for c in LSF_CASES])
def test_lsf_says_gone_only_on_an_end_of_exactly_this_job(tmp_path, monkeypatch, case, batch, record, verdict):
    """Stale, and LSF ends it only on DONE / EXIT of the recorded job (id and array element, user, cluster, name);
    not found, another job under the id, another user's or another cluster's: unknown. Suspended: listed, running."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "lsf"), pid=31, started_ago=3 * DAY)
    _age(j, 3 * DAY)
    _beat(j, ago=2 * runstate.BEAT_STALE_S, batch=dict(ME, system="lsf", **batch))
    _sched(monkeypatch, tmp_path, [record] if record else [])
    st, why = _judged(p, j)
    assert st == verdict, why
    if case == "suspended":
        assert "SSUSP" in why
    runstate._cache.clear()
    assert p.reap_stale() == ([j.name] if verdict == "lost" else [])


SLURM_CASES = [
    ("completed", dict(id="901", name="celeris_a"), dict(id=901, name="celeris_a", user="me", state="COMPLETED"), "lost"),
    ("suspended", dict(id="902", name="celeris_b"), dict(id=902, name="celeris_b", user="me", state="SUSPENDED"), "stale"),
    ("not visible", dict(id="903", name="celeris_c"), None, "stale"),         # (PrivateData: squeue / sacct say nothing)
    ("another user", dict(id="904", name="celeris_d"), dict(id=904, name="celeris_d", user="other", state="TIMEOUT"),
     "stale"),
    ("another cluster", dict(id="905", name="celeris_e", cluster="othercluster"),
     dict(id=905, name="celeris_e", user="me", state="COMPLETED"), "stale"),
    ("| in its name", dict(id="906", name="a|b"), dict(id=906, name="a|b", user="me", state="CANCELLED"), "lost"),
    # an array task: its SLURM_JOB_ID (930) is its own id, which %i / JobID print as 923_5
    ("array task ended", dict(id="930", index="5", name="arr"),
     dict(id=930, array=923, index=5, name="arr", user="me", state="COMPLETED"), "lost"),
    ("array task runs", dict(id="931", index="5", name="arr"),
     dict(id=931, array=923, index=5, name="arr", user="me", state="RUNNING"), "listed"),
]


@pytest.mark.parametrize("case,batch,record,verdict", SLURM_CASES, ids=[c[0] for c in SLURM_CASES])
def test_slurm_says_gone_only_on_an_end_of_exactly_this_job(tmp_path, monkeypatch, case, batch, record, verdict):
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "slurm"), pid=32, started_ago=3 * DAY)
    _age(j, 3 * DAY)
    _beat(j, ago=2 * runstate.BEAT_STALE_S, batch=dict(ME, system="slurm", **batch))
    _sched(monkeypatch, tmp_path, [record] if record else [])
    st, why = _judged(p, j)
    if verdict == "listed":            # (stale, and squeue lists the job: suspended or quiet)
        assert st == "stale" and "is listed" in why, why
    else:
        assert st == verdict, why


SLURM_ANSWER_CASES = [   # (case, heartbeat batch, record, environment, verdict); the run started 3 days ago
    ("squeue fails, an earlier completed job", dict(id="940", name="run.sh"),
     dict(id=940, name="run.sh", user="me", state="COMPLETED"), dict(FAKE_SCHED_FAIL="squeue"), "stale"),
    ("not listed, only an older job under the id", dict(id="941", name="run.sh"),
     dict(id=941, name="run.sh", user="me", state="COMPLETED", end=time.time() - 30 * DAY), {}, "stale"),
    ("no longer held, this run ended", dict(id="942", name="run.sh"),
     dict(id=942, name="run.sh", user="me", state="COMPLETED", end=time.time() - 3600), dict(FAKE_SCHED_PURGED="1"),
     "lost"),
]


@pytest.mark.parametrize("case,batch,record,env,verdict", SLURM_ANSWER_CASES, ids=[c[0] for c in SLURM_ANSWER_CASES])
def test_slurm_asks_sacct_only_after_an_answer_and_only_since_the_run(tmp_path, monkeypatch, case, batch, record, env,
                                                                      verdict):
    """Slurm: squeue without an answer (an error, a time-out) says nothing, and sacct is not asked; "Invalid job id
    specified" is an answer (the job is no longer held). sacct is asked from the run's start (-S), so an earlier job
    given the same id (after MaxJobId, a rebuilt cluster) is not this run's end."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "slurm"), pid=36, started_ago=3 * DAY)
    _age(j, 3 * DAY)
    _beat(j, ago=2 * runstate.BEAT_STALE_S, batch=dict(ME, system="slurm", **batch))
    _sched(monkeypatch, tmp_path, [record])
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    st, why = _judged(p, j)
    assert st == verdict, why
    runstate._cache.clear()
    assert p.reap_stale() == ([j.name] if verdict == "lost" else []) and p.job(j.id).status == (
        "failed" if verdict == "lost" else "running")


T0 = time.time()
SGE_CASES = [   # (case, heartbeat batch, record, FAKE_SCHED_FAIL, verdict); the run started 3 days ago
    ("qstat fails, a qacct record", dict(id="4242", name="run.sh"),
     dict(id=4242, name="run.sh", user="me", state="COMPLETED", start=T0 - 3 * DAY + 60), "qstat", "stale"),
    ("its task ended", dict(id="4243", index="5", name="run.sh"),
     dict(id=4243, name="run.sh", user="me", state="COMPLETED", elements={"5": dict(state="COMPLETED")}), "", "lost"),
    ("another task ended", dict(id="4244", index="5", name="run.sh"),
     dict(id=4244, name="run.sh", user="me", state="COMPLETED", elements={"1": dict(state="COMPLETED")}), "", "stale"),
    ("ended, no array", dict(id="4245", name="run.sh"),
     dict(id=4245, name="run.sh", user="me", state="COMPLETED", start=T0 - 3 * DAY + 60), "", "lost"),
    ("an older job under a wrapped id", dict(id="4246", name="run.sh"),
     dict(id=4246, name="run.sh", user="me", state="COMPLETED", start=T0 - 30 * DAY), "", "stale"),
]


@pytest.mark.parametrize("case,batch,record,fail,verdict", SGE_CASES, ids=[c[0] for c in SGE_CASES])
def test_sge_says_gone_only_on_an_accounting_record_of_this_run(tmp_path, monkeypatch, case, batch, record, fail,
                                                                verdict):
    """SGE: qstat without an answer says nothing; qacct counts only a record of the recorded task, and without an
    array one of a run started no earlier than this one."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "sge"), pid=34, started_ago=time.time() - T0 + 3 * DAY)
    _age(j, 3 * DAY)
    _beat(j, ago=2 * runstate.BEAT_STALE_S, batch=dict(ME, system="sge", **batch))
    _sched(monkeypatch, tmp_path, [record])
    monkeypatch.setenv("FAKE_SCHED_FLAVOR", "sge")
    monkeypatch.setenv("FAKE_SCHED_FAIL", fail)
    st, why = _judged(p, j)
    assert st == verdict, why


PBS_CASES = [
    ("finished with an exit status", dict(id="5150", name="run.sh"),
     dict(id=5150, name="run.sh", user="me", state="COMPLETED"), "lost"),
    ("running", dict(id="5151", name="run.sh"), dict(id=5151, name="run.sh", user="me", state="RUNNING"), "stale"),
    ("its subjob ended", dict(id="5152", index="5", name="run.sh"),
     dict(id=5152, name="run.sh", user="me", state="COMPLETED", elements={"5": dict(state="COMPLETED")}), "lost"),
    ("another subjob ended", dict(id="5153", index="5", name="run.sh"),
     dict(id=5153, name="run.sh", user="me", state="COMPLETED", elements={"1": dict(state="COMPLETED")}), "stale"),
]


@pytest.mark.parametrize("case,batch,record,verdict", PBS_CASES, ids=[c[0] for c in PBS_CASES])
def test_pbs_says_gone_only_on_an_end_of_this_job_or_subjob(tmp_path, monkeypatch, case, batch, record, verdict):
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "pbs"), pid=35, started_ago=3 * DAY)
    _age(j, 3 * DAY)
    _beat(j, ago=2 * runstate.BEAT_STALE_S, batch=dict(ME, system="pbs", **batch))
    _sched(monkeypatch, tmp_path, [record])
    monkeypatch.setenv("FAKE_SCHED_FLAVOR", "pbs")
    st, why = _judged(p, j)
    assert st == verdict, why


def test_lsid_runs_once_per_process_outside_the_heartbeat_lock(tmp_path, monkeypatch):
    """The heartbeat's batch record (lsid on an LSF node) is made once per process and never under the lock the
    heartbeat thread takes."""
    p = Project(str(tmp_path / "prj"))
    jobs = [p.new_job("Select", {}, [], f"b{i}") for i in range(3)]
    made = []

    def record():
        assert not runstate._lock.locked()
        made.append(1)
        return dict(system="lsf", id="9", name="x", user="me", index=None, cluster="c")
    monkeypatch.setattr(runstate, "batch_job", record)
    monkeypatch.setattr(runstate, "_batch_mine", [])
    for j in jobs:
        runstate.beat_start([j])
    try:
        assert len(made) == 1
        assert all(json.load(open(runstate.beat_path(j), encoding="utf-8"))["batch"]["id"] == "9" for j in jobs)
    finally:
        runstate.beat_end(jobs)


def test_a_failing_batch_command_says_nothing(tmp_path, monkeypatch):
    """bjobs failing (no answer): unknown - stale, failed only by the day's silence."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "broken"), pid=33, started_ago=3 * DAY)
    _age(j, 3 * DAY)
    _sched(monkeypatch, tmp_path, [dict(id=830, name="celeris_x", user="me", state="COMPLETED")])
    monkeypatch.setenv("FAKE_SCHED_DIR", "")             # (bjobs exits with an error)
    _beat(j, ago=2 * runstate.BEAT_STALE_S, batch=dict(ME, system="lsf", id="830", name="celeris_x"))
    assert _judged(p, j)[0] == "stale"
    _beat(j, ago=DAY + 60, batch=dict(ME, system="lsf", id="830", name="celeris_x"))
    runstate._cache.clear()
    assert runstate.remote_state(p, j)[0] == "lost"


def test_the_batch_system_is_asked_off_the_callers_thread_once_per_job_in_minutes(monkeypatch):
    """batch_state never waits for the command (unknown until the refresher has an answer) and asks each job at most
    every BATCH_CACHE_S."""
    calls = []

    def slow(b):
        calls.append(b)
        time.sleep(1.0)
        return "alive", "RUN"
    monkeypatch.setattr(runstate, "batch_lookup", slow)
    b = dict(system="slurm", id="77", name="x")
    t0 = time.monotonic()
    assert runstate.batch_state(b) == ("unknown", "")
    assert time.monotonic() - t0 < 0.5
    assert runstate.batch_wait()
    for _ in range(50):
        assert runstate.batch_state(b) == ("alive", "RUN")
    assert runstate.batch_wait() and len(calls) == 1
    monkeypatch.setattr(runstate, "BATCH_CACHE_S", 0.0)
    runstate.batch_state(b)
    assert runstate.batch_wait() and len(calls) == 2


def test_clock_skew_either_way(tmp_path):
    """A node's clock 2 h ahead: a heartbeat in the future that stops changing goes stale 30 min after this machine
    first saw it, and is lost after a day by this machine's clock. A node 40 min behind (file server too): a heartbeat
    that keeps changing is alive."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "ahead"), pid=41, started_ago=3 * DAY)
    _age(j, 3 * DAY)
    t = time.time()
    _beat(j, ago=-7200, mtime_ago=3 * DAY)
    assert runstate.remote_state(p, j, now=t)[0] == "alive"
    assert runstate.remote_state(p, j, now=t + runstate.BEAT_STALE_S + 10)[0] == "stale"
    assert runstate.remote_state(p, j, now=t + DAY + 10)[0] == "lost"
    k = _elsewhere(p, p.new_job("Select", {}, [], "behind"), pid=42, started_ago=3 * DAY)
    _age(k, 3 * DAY)
    _beat(k, ago=2400)
    runstate.remote_state(p, k, now=t)
    _beat(k, ago=2340)
    assert runstate.remote_state(p, k, now=t + 60)[0] == "alive"


# --------------------------------------------------------------------------------- runs that run are never reaped
LOCAL_RUN = """
    import sys, time
    from celeris.project import Project, run_log
    p = Project(sys.argv[1])
    j = p.new_job("Select", {}, [], "local")
    p.set_status(j, "running")
    print(j.id, flush=True)
    with run_log([j], log=lambda *a: None, what="sleeps"):
        time.sleep(8)
    p.set_status(j, "finished", dict(done=True))
"""


def test_a_running_local_job_is_never_reaped(tmp_path):
    """A job running in a process of this machine, its files quiet: the reaper leaves it alone until it finishes."""
    root = str(tmp_path / "prj")
    Project(root)
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""), CELERIS_DEVICE="cpu")
    proc = subprocess.Popen([sys.executable, "-c", textwrap.dedent(LOCAL_RUN), root], env=env, stdout=subprocess.PIPE,
                            text=True)
    try:
        jid = int(proc.stdout.readline())
        p = Project(root)
        deadline = time.time() + 30
        while not os.path.exists(runstate.beat_path(p.job(jid))) and time.time() < deadline:
            time.sleep(0.1)
        j = p.job(jid)
        assert j.params["run_host"] == socket.gethostname() and (j.params["run_pid"] == proc.pid
                                                                     or os.name == "nt")       # (a venv's launcher there)
        _age(j, 3 * DAY)
        for _ in range(3):
            assert p.is_running(p.job(jid)) and p.reap_stale() == []
            time.sleep(0.5)
        assert proc.wait(timeout=60) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    j = Project(root).job(jid)
    assert j.status == "finished"


OTHER_HOST_RUN = """
    import socket, sys, time
    socket.gethostname = lambda: "othernode"               # (this process runs on another machine)
    from celeris import runstate
    runstate.BEAT_S = 0.2
    from celeris.project import Project, run_log
    p = Project(sys.argv[1])
    j = p.new_job("Select", {}, [], "there")
    p.set_status(j, "running")
    print(j.id, flush=True)
    with run_log([j], log=lambda *a: None, what="beats"):
        time.sleep(3)
    print("over", flush=True)                              # (killed before its status: no final write)
"""


def test_a_real_heartbeat_from_another_host(tmp_path):
    """A process judged as another host's (its host name changed): its heartbeat thread keeps the row running and
    holding the update while it runs, with its files aged; once it ended, it is over after END_GRACE_S."""
    root = str(tmp_path / "prj")
    Project(root)
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""), CELERIS_DEVICE="cpu")
    proc = subprocess.Popen([sys.executable, "-c", textwrap.dedent(OTHER_HOST_RUN), root], env=env,
                            stdout=subprocess.PIPE, text=True)
    try:
        jid = int(proc.stdout.readline())
        p = Project(root)
        j = p.job(jid)
        assert j.params["run_host"] == "othernode"
        deadline = time.time() + 30
        while not os.path.exists(runstate.beat_path(j)) and time.time() < deadline:
            time.sleep(0.05)
        values = set()
        for _ in range(5):
            time.sleep(0.3)
            rec = runstate._read_json(runstate.beat_path(j))
            values.add(rec["beat"])
            assert rec["host"] == "othernode" and rec["run_started"] == j.params["run_started"] and not rec.get("ended")
            runstate.forget()
            assert p.is_running(j) and runstate.holds_update(p, j) and p.reap_stale() == []
        assert len(values) >= 3                            # (the thread writes it)
        assert proc.stdout.readline().strip() == "over" and proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    j = Project(root).job(jid)
    assert json.load(open(runstate.beat_path(j), encoding="utf-8"))["ended"]
    runstate.forget()
    t = time.time()
    assert runstate.remote_state(p, j, now=t)[0] == "alive"
    assert runstate.remote_state(p, j, now=t + runstate.END_GRACE_S + 1)[0] == "ended"


def test_cluster_rows_are_never_judged(tmp_path, monkeypatch):
    """A row on a cluster lane is cluster.poll's: no heartbeat, files and log say nothing to the reaper."""
    p = Project(str(tmp_path / "prj"))
    j = _elsewhere(p, p.new_job("Select", {}, [], "on_lane"), started_ago=13 * DAY, run_device="cluster")
    _log(j, [f"{_stamp(13 * DAY)} started: run_select (pid 4242 on gpunode5)", f"{_stamp(13 * DAY)} finished in 1.0 s"])
    _age(j, 13 * DAY)
    monkeypatch.setattr(runstate, "_remote_state", lambda *a: pytest.fail("judged a cluster row"))
    assert p.is_running(j) and p.reap_stale() == [] and runstate.holds_update(p, j)
    assert p.job(j.id).status == "running"


def test_the_heartbeat_thread_survives_an_error(tmp_path, monkeypatch):
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Select", {}, [], "beats")
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("once")
    monkeypatch.setattr(runstate, "_beat_once", flaky)
    monkeypatch.setattr(runstate, "BEAT_S", 0.05)
    monkeypatch.setattr(runstate, "_thread", [None])
    runstate.beat_start([j])
    try:
        deadline = time.time() + 10
        while len(calls) < 3 and time.time() < deadline:
            time.sleep(0.05)
        assert len(calls) >= 3 and runstate._thread[0].is_alive()
    finally:
        runstate.beat_end([j])


def test_a_heartbeat_written_while_the_run_ends_never_hides_its_end(tmp_path, monkeypatch):
    """The heartbeat thread's write and the run's last record (`ended`) cannot interleave: a beat that was being written
    when the run ended does not land over the `ended` record (seen once on a loaded node: the other host's row read as
    running until it went stale)."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Select", {}, [], "race")
    monkeypatch.setattr(runstate, "BEAT_S", 3600.0)      # (no beats of the thread: this test calls _beat_once itself)
    runstate.beat_start([j])
    real = runstate._write_json

    def slow(path, d):                                    # a beat (not the end) takes a while to write
        if "ended" not in d:
            time.sleep(0.3)
        real(path, d)
    monkeypatch.setattr(runstate, "_write_json", slow)
    t = threading.Thread(target=runstate._beat_once)
    t.start()
    time.sleep(0.1)                                       # (the beat is being written now)
    runstate.beat_end([j])
    t.join(10)
    assert json.load(open(runstate.beat_path(j), encoding="utf-8")).get("ended")
