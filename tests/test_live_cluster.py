# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A Live session whose stages run on a cluster lane as one long cluster job each, fed while they run (cluster.feed /
cluster._Inbox, lane live_long): the fake schedulers of tests/fake_sched run each submitted script here, and the node
runner is the real one (cluster.main) with the heavy work replaced (tests/fake_sched/livenode.py). Movies arrive one
by one; the dashboard's part (Live tick, submit_ready, poll) runs in the test. Counted: submissions per stage for the
session, every movie processed, 2D and refinement rounds while movies arrive, pause / resume / end, a node killed by
the cluster continued by exactly one new submission, the lane's time limit continued by one new submission, a lane
whose nodes run other code refused. CPU, ~2-3 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_live_cluster.py
"""
import json
import os
import sys
import time

import numpy as np
import pytest

from celeris import cluster, lanes, scheduler
from celeris import livesession as L
from celeris.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FAKE = os.path.join(HERE, "fake_sched")
PER = 30                      # particles per micrograph (livenode.py)


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.setenv("PATH", FAKE + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_SCHED_DIR", str(tmp_path / "sched"))
    monkeypatch.setenv("FAKE_SCHED_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "0.3")
    monkeypatch.setenv("LIVENODE_PER", str(PER))
    monkeypatch.setenv("LIVENODE_LOG", str(tmp_path / "node.jsonl"))
    monkeypatch.delenv("FAKE_SCHED_KILL", raising=False)
    monkeypatch.delenv("CELERIS_WALLTIME_MARGIN_S", raising=False)
    monkeypatch.setattr(cluster, "GRACE_S", 2.0)
    monkeypatch.setattr(cluster, "PUBLISH_S", 0.5)
    monkeypatch.setattr(cluster, "SETTLE_S", 0.0)
    monkeypatch.setattr(cluster, "INBOX_S", 0.2)
    monkeypatch.setattr(L, "CLUSTER_RAN_S", 1.0)
    cluster._asked.clear()
    cluster._seen.clear()
    L._sizes.clear()
    L._folder.clear()
    LOG.clear()
    yield
    _end_all(tmp_path)


def _end_all(tmp_path):
    """Nothing left running in the background: each job the fake scheduler holds is cancelled (a pending one then never
    starts - one submitted as a test ended started after it, its node runner waiting for movies for good) and each
    running one's process group killed (the script's group: its node runner too - a kill of the script alone left
    the runner), by SIGKILL as a scheduler ends what its SIGTERM did not (a runner that had a SIGTERM already
    ignores the next one). Only a group whose script the fake scheduler has not seen end, or one that still holds a
    process of this test (a runner its script's end left behind): an ended script's number may be another process
    group's by now. Again until none is pending or newly running; never pid 0 (this process's own group)."""
    import subprocess
    killed: set = set()
    clean = 0
    for _ in range(30):
        recs = _records(tmp_path)
        for r in recs:
            if r.get("state") == "PENDING":
                subprocess.run(["scancel", str(r["id"])], capture_output=True)
            pid = int(r.get("pid") or 0)
            if pid > 0 and pid not in killed and (not r.get("end") or _group_ours(pid, tmp_path)):
                killed.add(pid)
                try:
                    os.killpg(pid, 9)
                except OSError:
                    pass
        busy = any(r.get("state") == "PENDING" or (int(r.get("pid") or 0) > 0 and int(r["pid"]) not in killed
                                                     and not r.get("end")) for r in _records(tmp_path))
        clean = 0 if busy else clean + 1
        if clean >= 2:                                   # (twice, 0.2 s apart: a watcher that read "pending" just
            break                                        # before the cancel has recorded its start by then)
        time.sleep(0.2)


def _group_ours(pgid: int, tmp_path) -> bool:
    """A process of process group pgid runs with this test's folder in its command line (Linux /proc; else False)."""
    mine = str(tmp_path)
    try:
        pids = [n for n in os.listdir("/proc") if n.isdigit()]
    except OSError:
        return False
    for n in pids:
        try:
            with open(f"/proc/{n}/stat", encoding="utf-8", errors="replace") as f:
                if int(f.read().rsplit(")", 1)[1].split()[2]) != pgid:     # (field 5: the process group)
                    continue
            with open(f"/proc/{n}/cmdline", "rb") as f:
                if mine.encode() in f.read():
                    return True
        except (OSError, ValueError, IndexError):
            continue
    return False


def _records(tmp_path):
    d = tmp_path / "sched"
    out = []
    if d.is_dir():
        for n in sorted(os.listdir(d)):
            if n.endswith(".json") and n[:-5].isdigit():
                try:
                    out.append(json.loads((d / n).read_text(encoding="utf-8")))
                except ValueError:
                    pass
    return out


def _submissions(tmp_path) -> int:
    """Scripts submitted so far (the fake scheduler's job records)."""
    return len(_records(tmp_path))


def _lane(**kw):
    return dict(dict(name="fake", kind="slurm", queue="gpu", account="mylab", gpus=0, cpus=1, mem_gb=2,
                     time="00:30:00", python=f"{sys.executable} {os.path.join(FAKE, 'livenode.py')}", poll_s=5,
                     setup=f"export PYTHONPATH={REPO}\nexport CELERIS_DEVICE=cpu"), **kw)


def _session(tmp_path, n0=3, refine=True):
    """A project with an Import job of n0 movies, its movie chain queued on the lane 'fake' and taken by a Live session
    (import / motion / pick / extract running), continuous 2D on the lane; refine: an ab initio job (finished, made by
    hand) and continuous refinement on the lane, its selections handed over by the test (the select stage stopped)."""
    from celeris.moviejobs import ImportSettings, import_job
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n0):
        (folder / f"m{i:03d}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"),
                             lane="fake")
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"), lane="fake")
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0), lane="fake")
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=4 * PER, step=6 * PER, every_s=3600,
                                                             lane="fake", settings=dict(n_classes=2)))
    if refine:
        ab = p.new_job("InitialModel", {}, [ex], "given")
        p.set_status(ab, "finished", dict(resolution_a=20.0))
        d = L.load(p)
        d["stages"]["abinitio"].update(job=ab.id, state="stopped")
        d["stages"]["select"]["state"] = "stopped"
        L.save(p, d)
        L.set_stage(p, "refine", state="running", options=dict(min_particles=2 * PER, grow=1.2, lane="fake"))
    return p, imp, folder, rng, (mc, pk, ex)


def _movie(p, imp, folder, rng):
    n = len(p.movies())
    f = folder / f"m{n:03d}.tif"
    f.write_bytes(rng.bytes(2048))
    p.import_movies([str(f)], job=imp, live=True)


LOG: list = []                # what the dashboard's part logged (shown when a wait times out)


def _pass(p):
    """The dashboard's part once: the Live tick, the queue pass for cluster lanes, the cluster poll (inbox included)."""
    lg = lambda *a: LOG.append(" ".join(str(x) for x in a))       # noqa: E731
    L.tick(p, log=lg)
    cluster.submit_ready(p, log=lg)
    cluster.poll(p, log=lg)


def _until(p, cond, timeout=60.0, what="", each=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        _pass(p)
        if each is not None:
            each()
        if cond():
            return
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {what}: " + "\n".join(LOG[-30:]) + json.dumps(
        {k: dict(job=s.get("job"), state=s.get("state"), why=s.get("why")) for k, s in L.load(p)["stages"].items()},
        default=str))


def _done(p, j) -> int:
    from celeris import pipeline as pl
    return len(pl._done_ids(p, p.job(j.id)))


def _node_log(tmp_path) -> list[dict]:
    f = tmp_path / "node.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


def _selection(p, ex, label):
    """A Select job of the particles extracted so far (as the select stage makes one), handed to the select stage."""
    uids = L._extracted_uids(p, p.job(ex.id))
    sel = p.select(p.job(ex.id), uids, label=label)
    d = L.load(p)
    d["stages"]["select"]["job"] = sel.id
    L.save(p, d)
    return sel


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_live_session_on_a_lane_is_one_submission_per_stage(tmp_path, monkeypatch):
    """40 movies one at a time: the movie chain (MotionCtf -> Pick -> Extract) is one cluster job fed the new movies,
    continuous 2D one cluster job fed the new particles, continuous refinement one cluster job fed the selections -
    3 submissions for the session (before: a submission per batch of movies and one per 2D round / refinement); every
    movie processed; 2D and refinement rounds while movies arrive; pause stops the motion stage's job taking new movies
    there and ▶ catches it up; the collection over ends every job and nothing more is submitted."""
    p, imp, folder, rng, (mc, pk, ex) = _session(tmp_path)
    _until(p, lambda: _done(p, ex) == 3, what="the first movies on the node")
    assert _submissions(tmp_path) == 1                               # the movie chain, one script
    assert all(p.job(j.id).status == "running" for j in (mc, pk, ex))
    sels = []
    for i in range(37):                                              # the rest of the collection, one at a time
        _movie(p, imp, folder, rng)
        _until(p, lambda: _done(p, ex) == len(p.movies()), what=f"movie {len(p.movies())}")
        if i in (5, 20):
            sels.append(_selection(p, ex, f"sel{i}"))
            _until(p, lambda: (p.summary_of(p.job(L.load(p)["stages"]["refine"]["job"] or 0)).get("live") or {})
                   .get("rounds", 0) == len(sels) if L.load(p)["stages"]["refine"].get("job") else False,
                   what=f"refinement round {len(sels)}")
        if i == 25:                                                  # pause: the node's job takes no new movies
            L.set_stage(p, "motion", state="paused")
            n = _done(p, mc)
            for _ in range(3):
                _movie(p, imp, folder, rng)
            t0 = time.time()
            while time.time() - t0 < 4:
                _pass(p)
                time.sleep(0.2)
            assert _done(p, mc) == n, "a paused stage took new movies on the node"
            L.set_stage(p, "motion", state="running")
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    rf = p.job(L.load(p)["stages"]["refine"]["job"])
    rounds_2d = [x for x in _node_log(tmp_path) if x["type"] == "class2d"]
    assert len(rounds_2d) >= 2 and rounds_2d[-1]["init"], rounds_2d    # rounds while movies arrive, each from the last
    assert [x["n"] for x in _node_log(tmp_path) if x["type"] == "refine"][:2] == \
        [p.summary_of(s)["particles"] for s in sels]                  # a round per selection, in the same job
    assert c2.status == "running" and rf.status == "running"
    assert _submissions(tmp_path) == 3, _records(tmp_path)          # one per stage, whatever came
    rows = {r["stage"]: r for r in L.status(p)["stages"]}
    assert "one cluster job on fake" in rows["motion"]["cluster"]["text"], rows["motion"]
    assert rows["class2d"]["cluster"]["merged"] >= 1                 # the node has merged inboxes
    monkeypatch.setattr(L, "_collection_over", lambda t: True)       # the collection is over: every job ends
    _until(p, lambda: all(p.job(j.id).status == "finished" for j in (mc, pk, ex, c2)), timeout=90,
           what="the movie chain and 2D to end")
    sels.append(_selection(p, ex, "last"))
    _until(p, lambda: p.job(rf.id).status == "finished", timeout=60, what="the refinement to end")
    assert all(p.done(p.job(j.id), int(m)) for j in (mc, pk, ex) for m in p.movies()["id"])   # every movie, every job
    assert _submissions(tmp_path) == 3, _records(tmp_path)
    assert (p.summary_of(p.job(rf.id)).get("live") or {}).get("rounds") == 3
    assert len(p.jobs("Class2D")) == 1 and len(p.jobs("Refine3D")) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_node_lost_costs_one_submission(tmp_path, monkeypatch):
    """The movie chain's node killed by the cluster (NODE_FAIL): the session starts the same jobs again - exactly one
    new submission, the movies they had kept, the movies after it done in the same jobs."""
    p, imp, folder, rng, (mc, pk, ex) = _session(tmp_path, refine=False)
    L.set_stage(p, "class2d", state="stopped")
    monkeypatch.setenv("FAKE_SCHED_KILL", "NODE_FAIL:6")         # (the first submission only: unset once it is made -
    _until(p, lambda: _submissions(tmp_path) >= 1, what="the first submission")       # a loaded machine took more than
    monkeypatch.delenv("FAKE_SCHED_KILL")                         # the node's 6 s for the movies below, and the session's
    _until(p, lambda: _done(p, ex) == 3, what="the first movies")  # new submission was killed too)
    for _ in range(3):
        _movie(p, imp, folder, rng)
        _until(p, lambda: _done(p, ex) == len(p.movies()), what="the next movie")
    _until(p, lambda: p.job(mc.id).status == "failed" or _submissions(tmp_path) > 1, timeout=60,
           what="the node to be killed")
    _until(p, lambda: _submissions(tmp_path) == 2 and p.job(mc.id).status == "running", timeout=60,
           what="the same jobs submitted again")
    for _ in range(3):
        _movie(p, imp, folder, rng)
        _until(p, lambda: _done(p, ex) == len(p.movies()), what="movies after the restart")
    t0 = time.time()
    while time.time() - t0 < 5:                                       # no other submission comes
        _pass(p)
        time.sleep(0.2)
    assert _submissions(tmp_path) == 2, _records(tmp_path)
    assert len(p.jobs("MotionCtf")) == 1 and len(p.jobs("Extract")) == 1
    assert all(p.done(p.job(j.id), int(m)) for j in (mc, pk, ex) for m in p.movies()["id"])
    for k in ("motion", "pick", "extract"):                           # stopped on the Live page, then ▶: the same
        L.set_stage(p, k, state="stopped")                            # jobs again in one more submission
    _until(p, lambda: all(p.job(j.id).status not in ("running", "queued") for j in (mc, pk, ex)), timeout=60,
           what="the stop")
    for k in ("motion", "pick", "extract"):
        L.set_stage(p, k, state="running")
    _until(p, lambda: all(p.job(j.id).status == "running" for j in (mc, pk, ex)), timeout=60, what="▶")
    _movie(p, imp, folder, rng)
    _until(p, lambda: _done(p, ex) == len(p.movies()), what="a movie after ▶")
    assert _submissions(tmp_path) == 3, _records(tmp_path)
    scheduler.stop(p, p.job(mc.id))           # Stop on the MotionCtf's page: its cluster job is cancelled, Pick and
    _until(p, lambda: p.job(mc.id).status == "cancelled", timeout=30, what="the stop")      # Extract "stopped with" it
    _until(p, lambda: p.job(pk.id).status == "running" and p.job(ex.id).status == "running", timeout=30,
           what="Pick and Extract resumed by the session (one submission)")
    assert L.load(p)["stages"]["motion"]["state"] == "paused" and p.job(mc.id).status == "cancelled"
    L.set_stage(p, "motion", state="running")                         # ▶: the MotionCtf in a submission of its own;
    _until(p, lambda: p.job(mc.id).status == "running", timeout=30, what="▶ on the motion stage")
    for _ in range(2):                                                # the Pick and Extract on the other node take its
        _movie(p, imp, folder, rng)                                   # micrographs through the inbox
        _until(p, lambda: _done(p, ex) == len(p.movies()), what="a movie with the MotionCtf elsewhere")
    assert _submissions(tmp_path) == 5, _records(tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_the_time_limit_costs_one_submission(tmp_path, monkeypatch):
    """The lane's time limit near (CELERIS_WALLTIME_MARGIN_S: 4 s after the node started): the movie chain's jobs end
    between passes, are queued again on the node, and go on in one new submission - no movie lost or done twice."""
    p, imp, folder, rng, (mc, pk, ex) = _session(tmp_path, refine=False)
    L.set_stage(p, "class2d", state="stopped")
    monkeypatch.setenv("CELERIS_WALLTIME_MARGIN_S", str(lanes.time_s(_lane()["time"]) - 4))
    _until(p, lambda: _submissions(tmp_path) >= 1, what="the first submission")    # (its node only: unset once it is
    monkeypatch.delenv("CELERIS_WALLTIME_MARGIN_S")                                # made, as test_a_node_lost...)
    _until(p, lambda: (p.job(mc.id).params.get("walltime_continued") or 0) >= 1, timeout=60, what="the time limit")
    assert all((p.job(j.id).params.get("walltime_continued") or 0) == 1 for j in (mc, pk, ex)), LOG[-30:]
    _until(p, lambda: _submissions(tmp_path) == 2 and p.job(mc.id).status == "running", timeout=60,
           what="one new submission after the time limit")
    for _ in range(3):
        _movie(p, imp, folder, rng)
        _until(p, lambda: _done(p, ex) == len(p.movies()), what="movies after the time limit")
    t0 = time.time()
    while time.time() - t0 < 4:
        _pass(p)
        time.sleep(0.2)
    assert _submissions(tmp_path) == 2, _records(tmp_path)
    rows = {r["stage"]: r for r in L.status(p)["stages"]}
    assert "time limit 1 time" in rows["motion"]["cluster"]["text"], rows["motion"]
    movies = [m for x in _node_log(tmp_path) if x["type"] == "movies" and x["jobs"][0] == mc.id for m in x["movies"]]
    assert sorted(movies) == sorted(int(m) for m in p.movies()["id"]), movies   # each movie once


def test_a_lane_whose_nodes_run_other_code_is_refused(tmp_path):
    """A Live stage fed by this dashboard must run its code on the node: a lane whose last job reported other code
    (run_code) is refused when the stage is started, and the node refuses a fed job then too (code_mismatch)."""
    p, imp, folder, rng, (mc, pk, ex) = _session(tmp_path, refine=False)
    old = p.new_job("MaskCreate", {}, [], "old")
    p.update_params(old, lane=dict(name="fake"), run_code=dict(commit="0" * 40, path="/elsewhere/celeris"))
    with pytest.raises(ValueError, match="other code than this dashboard"):
        L.set_stage(p, "class2d", state="running")


def test_the_inbox_carries_rows_and_session_values(tmp_path):
    """feed() / _Inbox without a scheduler: the dashboard's new movies, an input's new rows (appended) and changed
    rows (all again), and a running job's session values reach a node's catalog copy; nothing is written when the
    copy has it all; a cut-short inbox is read again the next time."""
    import shutil
    p, imp, folder, rng, (mc, pk, ex) = _session(tmp_path, refine=False)
    head = p.job(mc.id)
    p.set_status(head, "running", {})
    p.update_params(p.job(mc.id), cluster_head=mc.id, cluster_chain=[mc.id, pk.id, ex.id], live=True)
    d = cluster.cluster_dir(p.job(mc.id))
    os.makedirs(d, exist_ok=True)
    node_db = str(tmp_path / "node.db")
    shutil.copyfile(os.path.join(p.root, "project.db"), node_db)
    os.environ["CELERIS_CATALOG"] = node_db
    try:
        node = Project(p.root)
    finally:
        del os.environ["CELERIS_CATALOG"]
    ib = cluster._Inbox(node, d, [mc.id, pk.id, ex.id], log=lambda *a: None)
    ib.ack()
    group = [p.job(i) for i in (mc.id, pk.id, ex.id)]
    assert not cluster.feed(p, p.job(mc.id), group, force=True)         # the copy has it all
    for _ in range(2):
        _movie(p, imp, folder, rng)
    p.update_params(p.job(mc.id), live_paused=True)
    assert cluster.feed(p, p.job(mc.id), group, force=True)
    with open(os.path.join(d, "inbox.db"), "rb") as f:                  # cut short (a cached size on sshfs)
        whole = f.read()
    with open(os.path.join(d, "inbox.db"), "wb") as f:
        f.write(whole[: len(whole) // 2])
    assert not ib.merge()
    with open(os.path.join(d, "inbox.db"), "wb") as f:
        f.write(whole)
    os.utime(os.path.join(d, "inbox.db"))
    assert ib.merge()
    assert len(node.movies()) == len(p.movies()) == 5
    assert node.job(mc.id).params.get("live_paused") is True
    assert not cluster.feed(p, p.job(mc.id), group, force=True)         # it has them now (its ack)
    other = p.new_job("MotionCtf", dict(apix=1.0), [imp], "other")      # another job's rows: appended, then all again
    for m in p.movies()["id"][:2]:
        path = other.per_movie("Micrographs", p.movie(int(m)), ".mrc")
        p.write_mrc(path, np.zeros((8, 8), np.float32), 1.0)
        p.add_micrograph(other, int(m), path, 1.0, (8, 8))
    assert cluster.feed(p, p.job(mc.id), group, force=True) and ib.merge()
    from celeris import pipeline as pl
    assert pl._done_ids(node, node.job(other.id)) == pl._done_ids(p, p.job(other.id))
    p.forget(p.job(other.id), [int(p.movies()["id"][0])])
    assert cluster.feed(p, p.job(mc.id), group, force=True) and ib.merge()
    assert pl._done_ids(node, node.job(other.id)) == pl._done_ids(p, p.job(other.id))


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_node_lost_while_its_runner_starts_is_submitted_again(tmp_path, monkeypatch):
    """The node killed 0.5 s after it started (NODE_FAIL), before the node runner had its signal handlers (a busy node
    still importing): no exit.json, the error has the cluster's reason and not the runner's "was sent SIGTERM" - read
    as a failure that would come again, the chain was never submitted again (test_a_node_lost_costs_one_submission
    failed so on a loaded machine). Now one new submission does the movies."""
    p, imp, folder, rng, (mc, pk, ex) = _session(tmp_path, refine=False)
    L.set_stage(p, "class2d", state="stopped")
    monkeypatch.setenv("FAKE_SCHED_KILL", "NODE_FAIL:0.5")
    _until(p, lambda: _submissions(tmp_path) >= 1, what="the first submission")
    monkeypatch.delenv("FAKE_SCHED_KILL")
    _until(p, lambda: _done(p, ex) == 3, what="the movies, after one new submission")
    assert _submissions(tmp_path) == 2, _records(tmp_path)
    assert _records(tmp_path)[0]["state"] == "NODE_FAIL"


def test_a_job_the_cluster_ended_is_started_again_whatever_its_log_says():
    """The cluster's reasons for ending a job under it (lanes._WHY) are transient failures on their own - not only
    with the node runner's own line at the end of the log (the runner may not have written it); its own failure, a
    deadline and an unknown end are not."""
    from celeris.lanes import _WHY
    err = "cluster job 1001 {} - end of its log: [celeris] job script started on node1"
    for state in ("NODE_FAIL", "BOOT_FAIL", "PREEMPTED", "CANCELLED", "OWNER", "ADMIN", "FORCE_OWNER", "FORCE_ADMIN",
                  "TIMEOUT", "RUNLIMIT", "CPULIMIT", "OUT_OF_MEMORY", "MEMLIMIT", "SWAP"):
        assert L._transient(err.format(_WHY[state])), state
    for state in ("FAILED", "DEADLINE", "UNKNOWN"):
        assert not L._transient(err.format(_WHY[state])), state


def test_the_time_limit_count_comes_with_the_final_copy(tmp_path):
    """A node near its time limit counts walltime_continued on each job of the chain and queues it again; a copy it
    publishes in between was taken in with the count, so the final copy's count was no longer above this machine's
    and the chain failed ("... queued") instead of going on in one new submission (test_the_time_limit_costs_one_
    submission on a loaded machine). The count now comes with the final copy only."""
    import sqlite3
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = p.new_job("MotionCtf", dict(n=1), [], "g")
    p.update_params(j, cluster_lane="fake", run_device="cluster")
    p.set_status(j, "running")
    dst = str(tmp_path / "copy" / "catalog.db")
    cluster._copy_catalog(p.db_path, dst, lanes.get(p, "fake"))

    def node(status, **kw):
        c = sqlite3.connect(dst)
        params = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0])
        c.execute("UPDATE jobs SET status=?, params=? WHERE id=?", (status, json.dumps(dict(params, **kw)), j.id))
        c.commit()
        c.close()
    node("running", walltime_continued=1, done_here=1)       # counted there, the job not queued yet: a periodic copy
    assert cluster.ingest(p, [j.id], dst) == {}
    got = p.job(j.id)
    assert got.status == "running" and "walltime_continued" not in got.params and got.params["done_here"] == 1
    node("queued")                                           # queued there: the final copy
    assert cluster.ingest(p, [j.id], dst, final=True) == {j.id: "queued"}
    assert p.job(j.id).params["walltime_continued"] == 1


def test_a_job_stopped_here_keeps_its_stop_time(tmp_path):
    """A job stopped here (Stop on its page: cancelled, run_finished = the stop) whose node ended later and published
    its last copy: the copy's run_finished (the node's end) replaced the stop's, after a ▶ of the Live stage given
    meanwhile, and the session read the job as stopped on its page since that ▶ - the stage paused again
    (test_a_node_lost_costs_one_submission on a loaded machine). The job keeps its status and its run's times."""
    import sqlite3
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = p.new_job("MotionCtf", dict(n=1), [], "g")
    p.update_params(j, cluster_lane="fake", run_device="cluster")
    p.set_status(j, "running")
    dst = str(tmp_path / "copy" / "catalog.db")
    cluster._copy_catalog(p.db_path, dst, lanes.get(p, "fake"))
    p.set_status(p.job(j.id), "cancelled", dict(error="stopped by the user"))
    stopped = p.job(j.id).params["run_finished"]
    c = sqlite3.connect(dst)
    params = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0])
    c.execute("UPDATE jobs SET status='failed', params=? WHERE id=?",
              (json.dumps(dict(params, run_finished=stopped + 5.0, done_here=1)), j.id))
    c.commit()
    c.close()
    assert cluster.ingest(p, [j.id], dst, final=True) == {}
    got = p.job(j.id)
    assert got.status == "cancelled" and got.params["run_finished"] == stopped and got.params["done_here"] == 1


def test_a_stop_here_is_the_users_whatever_the_node_writes(tmp_path):
    """Stop on the page of a live job on a cluster lane (cluster.stop: cancelled, its reason in cluster_error): the
    node, ended by the cancel, writes its own error into the shared summary.json - after the stop's on a busy node.
    The session reads the stop's reason as this machine kept it, and pauses the stage (it submitted the job again at
    once: test_a_node_lost_costs_one_submission on a loaded machine); a job stopped with another stays not paused."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("MotionCtf", dict(n=1), [], "g")
    p.update_params(j, cluster_lane="fake", run_device="cluster")
    p.set_status(j, "running")
    s = dict(state="running", resumed=time.time() - 10)
    for reason, stopped in (("stopped by the user (cluster job 1003 cancelled)", True),
                            ("stopped with 002_motionctf_1apx", False)):
        p.update_params(p.job(j.id), cluster_state="cancelled", cluster_error=reason)
        p.set_status(p.job(j.id), "cancelled", dict(error=reason))
        p.write_summary(p.job(j.id), dict(error="Signalled: the node runner was sent SIGTERM (a cancel on the cluster, "
                                                "its time or memory limit, or the node shutting down)"))
        assert L._user_stopped(p, p.job(j.id), s) is stopped, reason
        p.set_status(p.job(j.id), "running")


def test_a_play_after_a_stop_wins_over_a_clock_stepped_back(tmp_path):
    """▶ on a stage whose job was stopped on its page: the stage runs, also when the wall clock stepped back between
    the stop and the ▶ (WSL steps it ~1.8 s back every ~25 s on a loaded machine) - the stop read as later than the ▶
    and the next tick paused the stage again (test_a_node_lost_costs_one_submission on a loaded machine)."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("MotionCtf", dict(n=1), [], "g")
    L.set_stage(p, "motion", job=j.id)
    p.set_status(p.job(j.id), "running")
    p.set_status(p.job(j.id), "cancelled", dict(error="stopped by the user"))
    p.set_params(p.job(j.id), run_finished=time.time() + 2.0)      # the stop, by a clock that has since stepped back
    L.set_stage(p, "motion", state="running")
    assert not L._user_stopped(p, p.job(j.id), L.load(p)["stages"]["motion"])
    # an end stamped by a clock far ahead (a node's): ▶ is stamped at most PLAY_SKEW_S past now, so a failure after
    # the ▶ still reads as after it (_retry counts it)
    p.set_params(p.job(j.id), run_finished=time.time() + 3600.0)
    t0 = time.time()
    L.set_stage(p, "motion", state="running")
    assert L.load(p)["stages"]["motion"]["resumed"] <= time.time() + L.PLAY_SKEW_S
    assert L.load(p)["stages"]["motion"]["resumed"] >= t0 + L.PLAY_SKEW_S - 0.5


def test_the_inbox_carries_the_continuous_2d_cap(tmp_path):
    """The Live tick writes a continuous Class2D's particle cap (live_cap, the stage's subset_cap) into its params, but
    the inbox carried only SESSION_KEYS + live_regions / live_invert: a cap changed while the Class2D ran on a lane never
    reached the node, and ingest put the node's old value back here. live_cap is now one of the values fed in."""
    import shutil
    p, imp, folder, rng, (mc, pk, ex) = _session(tmp_path, refine=False)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True), [ex], "live")
    chain = [mc.id, pk.id, ex.id, c2.id]
    for j in (mc, c2):                                                  # both the node's own: running there
        p.set_status(p.job(j.id), "running", {})
        p.update_params(p.job(j.id), cluster_head=mc.id, cluster_chain=chain, cluster_id="7", live=True)
    p.update_params(p.job(c2.id), live_cap=0)
    d = cluster.cluster_dir(p.job(mc.id))
    os.makedirs(d, exist_ok=True)
    node_db = str(tmp_path / "node.db")
    shutil.copyfile(os.path.join(p.root, "project.db"), node_db)
    os.environ["CELERIS_CATALOG"] = node_db
    try:
        node = Project(p.root)
    finally:
        del os.environ["CELERIS_CATALOG"]
    ib = cluster._Inbox(node, d, chain, log=lambda *a: None)
    ib.ack()
    group = [p.job(i) for i in chain]
    p.update_params(p.job(c2.id), live_cap=20000)                       # the stage's subset_cap changed
    assert cluster.feed(p, p.job(mc.id), group, force=True) and ib.merge()
    assert node.job(c2.id).params.get("live_cap") == 20000
