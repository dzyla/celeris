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
import shutil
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


def _node_bin():
    """The node program, which runs the page's own functions; without it the test is skipped."""
    return shutil.which("node") or pytest.skip("node is not installed")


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
    monkeypatch.setattr(L.movies, "CLUSTER_RAN_S", 1.0)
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


HANG_S = 900.0     # a wait on the work itself (movies, rounds): it only catches a hang - CI's runner with eight test
                   # workers on its CPUs took longer than 60 s, then longer than 240 s, for one refinement round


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
    _until(p, lambda: _done(p, ex) == 3, timeout=HANG_S, what="the first movies on the node")
    assert _submissions(tmp_path) == 1                               # the movie chain, one script
    assert all(p.job(j.id).status == "running" for j in (mc, pk, ex))
    sels = []
    for i in range(37):                                              # the rest of the collection, one at a time
        _movie(p, imp, folder, rng)
        _until(p, lambda: _done(p, ex) == len(p.movies()), timeout=HANG_S, what=f"movie {len(p.movies())}")
        if i in (5, 20):
            sels.append(_selection(p, ex, f"sel{i}"))
            _until(p, lambda: (p.summary_of(p.job(L.load(p)["stages"]["refine"]["job"] or 0)).get("live") or {})
                   .get("rounds", 0) == len(sels) if L.load(p)["stages"]["refine"].get("job") else False,
                   timeout=HANG_S, what=f"refinement round {len(sels)}")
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
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)       # the collection is over: every job ends
    _until(p, lambda: all(p.job(j.id).status == "finished" for j in (mc, pk, ex, c2)), timeout=HANG_S,
           what="the movie chain and 2D to end")
    assert [_done(p, j) for j in (mc, pk, ex)] == [len(p.movies())] * 3, LOG[-30:]   # (their rows kept as they ended:
    sels.append(_selection(p, ex, "last"))                          # test_a_job_ended_on_the_node_keeps_its_rows_there)
    assert p.summary_of(sels[-1])["particles"] == PER * len(p.movies())
    _until(p, lambda: p.job(rf.id).status == "finished", timeout=HANG_S, what="the refinement to end")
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
    # the first submission's node fails once the test says so (a file), not after a fixed time: with "NODE_FAIL:6" a
    # loaded machine (a cluster CPU shard at 2.5x its usual time) had not done the first movies within the 6 s, the
    # node failed before them and the session's second submission ran out of the 60 s for them
    fuse = tmp_path / "node_fails"
    monkeypatch.setenv("FAKE_SCHED_KILL", f"NODE_FAIL:@{fuse}")  # (the first submission only: unset once it is made)
    _until(p, lambda: _submissions(tmp_path) >= 1, what="the first submission")
    monkeypatch.delenv("FAKE_SCHED_KILL")
    _until(p, lambda: _done(p, ex) == 3, what="the first movies")
    for _ in range(3):
        _movie(p, imp, folder, rng)
        _until(p, lambda: _done(p, ex) == len(p.movies()), what="the next movie")
    fuse.touch()                                                  # the node fails now
    _until(p, lambda: p.job(mc.id).status == "failed" or _submissions(tmp_path) > 1, timeout=60,
           what="the node to be killed")
    _until(p, lambda: _submissions(tmp_path) == 2 and p.job(mc.id).status == "running", timeout=60,
           what="the same jobs submitted again")
    _until(p, lambda: _records(tmp_path)[0]["state"] == "NODE_FAIL", timeout=30,   # the node's loss, nothing else
           what="the first submission ended by its node")      # (the fake scheduler writes it once its kill is done)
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
    # one wait for the kill, the status query (every 5 s), the new submission, its runner's start (a Python importing
    # celeris) and three movies: the whole test took 69 - 82 s in three gate runs, this wait at most 60 s of it, and
    # the wait ran out on a loaded node; the count below says whether more than one new submission came
    _until(p, lambda: _done(p, ex) == 3, timeout=180, what="the movies, after one new submission")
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


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_job_ended_on_the_node_keeps_its_rows_there(tmp_path, monkeypatch):
    """A job of the submission has ended on the node (no longer its own there: its report lists the job's rows) while
    the dashboard still has it running (it has not taken the end in, so it leaves those rows out): the inbox must not
    tell the node they are gone. It did, the node deleted them from its copy, and the next copy took them out of the
    catalog: on a loaded machine a Live session's movie chain ended with its Extract's particles at 0 (the last
    selection empty) and its MotionCtf submitted again for movies it had done."""
    import shutil
    from celeris import pipeline as pl
    p, imp, folder, rng, (mc, pk, ex) = _session(tmp_path, refine=False)
    chain = [mc.id, pk.id, ex.id]
    for j in (mc, pk, ex):                                              # running here, in one submission
        p.set_status(p.job(j.id), "running", {})
        p.update_params(p.job(j.id), cluster_head=mc.id, cluster_chain=chain, cluster_id="7", live=True)
    d = cluster.cluster_dir(p.job(mc.id))
    os.makedirs(d, exist_ok=True)
    node_db = str(tmp_path / "node.db")
    shutil.copyfile(os.path.join(p.root, "project.db"), node_db)
    monkeypatch.setenv("CELERIS_CATALOG", node_db)                     # (the node's own copy, as cluster.run_node)
    monkeypatch.setenv("CELERIS_CATALOG_ROOT", p.root)
    node = Project(p.root)
    monkeypatch.delenv("CELERIS_CATALOG")
    monkeypatch.delenv("CELERIS_CATALOG_ROOT")
    assert node.remote and node.db_path == node_db
    for m in node.movies()["id"]:                                       # the node's MotionCtf did every movie, then
        path = node.job(mc.id).per_movie("Micrographs", node.movie(int(m)), ".mrc")   # ended there
        node.write_mrc(path, np.zeros((8, 8), np.float32), 1.0)
        node.add_micrograph(node.job(mc.id), int(m), path, 1.0, (8, 8))
    with node._db() as c:
        c.execute("UPDATE jobs SET status='finished' WHERE id=?", (mc.id,))
    ib = cluster._Inbox(node, d, chain, log=lambda *a: None)
    ib.ack()                                                            # (its rows in the report now)
    assert len(pl._done_ids(p, p.job(mc.id))) == 0                      # (not taken in here yet)
    group = [p.job(i) for i in chain]
    if cluster.feed(p, p.job(mc.id), group, force=True):
        assert ib.merge()
    assert len(pl._done_ids(node, node.job(mc.id))) == len(p.movies()) == 3


@pytest.fixture
def login_node(tmp_path, monkeypatch):
    from test_live_control import _session as collected
    p, _, _, _, ex, _ = collected(tmp_path)
    lanes.save(p, _lane(name="hpc-gpu", kind="lsf", live_long=True, gpus=1, setup=""))
    lanes.save_local_value("default_lane", "hpc-gpu")
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [])
    p.set_params(ex, lane=dict(name="hpc-gpu"), live=True)
    p.set_status(ex, "running")
    return p, p.job(ex)


@pytest.mark.parametrize("lane,expected", [("", "hpc-gpu"), ("local", None), ("other", "other")])
def test_first_2d_job_uses_stage_or_default_once(login_node, lane, expected):
    p, ex = login_node
    lanes.save(p, _lane(name="other", gpus=1))
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=10, lane=lane))
    L._t_class2d(L._Tick(p, print))
    j = L._Tick(p, print).job("class2d")
    assert (cluster.lane_of(j) or {}).get("name") == expected
    assert j.params["live"] and j.params["stream"] and j.params["particles"] == ex.id
    assert scheduler.next_job(p, where="cluster" if expected else "local").id == j.id
    scheduler.change_lane(p, j, "local")
    L._t_class2d(L._Tick(p, print))
    assert cluster.lane_of(p.job(j)) is None


@pytest.mark.parametrize("client", ["form", "python", "mcp", "classify"])
def test_explicit_stream_on_running_live_extract(login_node, monkeypatch, tmp_path, client):
    p, ex = login_node
    from celeris import api
    L.set_stage(p, "class2d", options=dict(step=321))
    plain = api.Project.from_store(p).queue("Class2D", particles=ex.id, lane="hpc-gpu")
    assert not p.job(plain.id).params.get("live") and scheduler.next_job(p, where="cluster") is None
    inputs, settings = dict(particles=ex.id), dict(stream=True, n_classes=7)
    if client == "python":
        ref = api.Project.from_store(p).queue("Class2D", particles=[ex.id], stream="y", n_classes=7, lane="hpc-gpu").id
    elif client == "form":
        from fastapi.testclient import TestClient
        from celeris.webapp import create
        web = tmp_path / "web"
        web.mkdir()
        monkeypatch.setattr(cluster, "submit_ready", lambda *a, **kw: [])
        with TestClient(create(str(web), project_dir=p.root)) as http:
            body = dict(type="Class2D", inputs=inputs, settings=settings, lane=dict(name="hpc-gpu"))
            result = http.post("/api/project/new", json=body)
            assert result.status_code == 200, result.text
            ref = result.json()["job"]
    else:
        pytest.importorskip("mcp")
        from celeris import mcp_server as mcp
        monkeypatch.setattr(mcp, "_p", lambda: p)
        monkeypatch.setattr(cluster, "submit_ready", lambda *a, **kw: [])
        monkeypatch.setattr(mcp, "_background_job", lambda *a: pytest.fail("bypassed the queue"))
        result = (mcp.new_job("Class2D", inputs, settings, lane="hpc-gpu") if client == "mcp"
                  else mcp.classify_job(ex.name, settings=settings))
        ref = json.loads(result)["job"]
    j = p.job(ref)
    assert j.params["stream"] and j.params.get("live") and j.params["live_step"] == 321
    assert j.params["n_classes"] == 7 and L.load(p)["stages"]["class2d"]["job"] == j.id
    assert (cluster.lane_of(j) or {}).get("name") == (None if client == "classify" else "hpc-gpu")
    assert scheduler.next_job(p, where="local" if client == "classify" else "cluster").id == j.id


def test_live_2d_new_defaults(login_node):
    from test_live_previews import _node
    p, ex = login_node
    row = next(s for s in L.status(p)["stages"] if s["stage"] == "class2d")
    _node("""
const assert = require('node:assert/strict');
let liveReturn, liveTemplate, shown;
function jobForm(type, params, edit) { shown = {type, params, edit}; }
const s = %s, sel = {dataset:{s:'class2d'}, value:'+new'}, jobs = [];
const document = {querySelectorAll:k => k === '.lv-job' ? [sel] : []};
wire({stages:[s]}); sel.onchange();
assert.equal(shown.params.stream, true);
assert.equal(shown.params.particles, %d);
assert.equal(shown.params.lane.name, 'hpc-gpu');
""" % (json.dumps(row), ex.id))


def test_cluster_stream_keeps_first_round_and_a_new_one_replaces_it(login_node, monkeypatch):
    from celeris import api
    p, ex = login_node
    L.set_stage(p, "class2d", state="running", options=dict(min_first=100, first_after_s=180))
    monkeypatch.setattr(L.movies, "_quiet_s", lambda *args: 200)
    a = api.Project.from_store(p)
    c = a.queue("Class2D", particles=ex.id, stream=True, lane="hpc-gpu")
    assert p.job(c.id).params["live_min"] == 120
    monkeypatch.setattr(L.movies, "_quiet_s", lambda *args: 0)
    L._t_class2d(L._Tick(p, None))
    assert p.job(c.id).params["live_min"] == 120
    c2 = a.queue("Class2D", particles=ex.id, stream=True, lane="hpc-gpu")       # (⚙ on the 2D card: a new stream)
    assert L.load(p)["stages"]["class2d"]["job"] == c2.id and p.job(c2.id).params.get("live")
    old = p.job(c.id)                                     # the former one retired once the new one was made
    assert old.status == "cancelled" and old.params.get("live_replaced")


@pytest.mark.parametrize("host", ["gpu", "short", "cpu", "mismatch"])
def test_first_2d_only_falls_back_to_compatible_long_lane(login_node, monkeypatch, host):
    p, ex = login_node
    if host == "gpu":
        monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0])
    elif host in ("short", "cpu"):
        lanes.save(p, _lane(name="hpc-gpu", live_long=host != "short", gpus=int(host != "cpu"), setup=""))
    else:
        old = p.new_job("MaskCreate", {}, [])
        p.set_params(old, lane=dict(name="hpc-gpu"), run_code=dict(commit="0"*40, path="/other"))
        assert cluster.lane_code_problem(p, "hpc-gpu")
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=10))
    L._t_class2d(L._Tick(p, None))
    j = L._Tick(p, None).job("class2d")
    assert not cluster.lane_of(j) and j.params["live"] and j.params["particles"] == ex.id
    if host != "gpu":
        assert scheduler.claim_job(p, j, []) is None
        assert p.summary_of(j)["gpu_wait"] == "this machine has no GPU: choose a cluster lane under Run on"


def _dash_postback(answer):
    """The job form's step after /api/project/new on a Live 2D form (dash.js), with the server's real answer: what it
    posts to /api/project/session (None: nothing)."""
    import subprocess
    from pathlib import Path
    from test_live_previews import _node  # noqa: F401 - (skips without node)
    js = Path(L.__file__).parent.with_name("web").joinpath("dash.js").read_text(encoding="utf-8")
    snippet = js[js.index("if (liveReturn) {", js.index("if (!edit && window.CelerisDrafts) CelerisDrafts.done()")):]
    snippet = snippet[:snippet.index("await load(); return livePage(lr);")]
    src = """let liveReturn = "class2d", stage, sent = null;
const d = %s, api = async (url, body) => {sent = body};
(async () => {
%s
}
console.log(JSON.stringify(sent));
})();""" % (json.dumps(answer), snippet)
    return json.loads(subprocess.run([_node_bin(), "-"], input=src, text=True, capture_output=True, check=True).stdout)


@pytest.mark.parametrize("case", ["stream", "regular", "each"])
def test_live_form_answer_keeps_the_stage_it_made(login_node, monkeypatch, tmp_path, case):
    """A Live 2D form on the running Live extraction: the server gives a requested stream the stage (one job per input
    too: the one on the extraction) and says so; the page assigns nothing after it, so a regular job is never made the
    stage's stream and the stream is never replaced by its sibling."""
    from test_job_each import _client, _post
    p, ex = login_node
    monkeypatch.setattr(cluster, "submit_ready", lambda *a, **kw: [])
    monkeypatch.setattr(scheduler, "claim_job", lambda *a, **kw: None)
    project = {"prj": p}
    http = _client(project, tmp_path)
    sel = p.select(ex, L._extracted_uids(p, ex))
    body = dict(type="Class2D", inputs=dict(particles=ex.id), settings=dict(stream=case != "regular"),
                lane=dict(name="hpc-gpu"))
    if case == "each":
        body.update(inputs=dict(particles=[str(sel.id), str(ex.id)]), each=True)
    r = _post(http, project, "/api/project/new", body)
    assert r.status_code == 200, r.text
    answer = r.json()
    assert answer.get("live_extract") and _dash_postback(answer) is None
    made = [p.job(x) for x in answer.get("jobs") or [answer["job"]]]
    on_ex = next(j for j in made if j.params["particles"] == ex.id)
    L._t_class2d(L._Tick(p, None))
    stage = L.load(p)["stages"]["class2d"]["job"]
    if case == "regular":
        assert stage != on_ex.id and not p.job(on_ex).params.get("live") and not p.job(on_ex).params["stream"]
    else:
        assert stage == on_ex.id and p.job(on_ex).params.get("live") and p.job(on_ex).status == "queued"
        assert all(not p.job(j).params.get("live") for j in made if j.id != on_ex.id)


def test_unchecked_stream_waits_for_its_extraction(login_node):
    """Streaming unchecked on the job page of a stream the stage no longer holds: a regular job, after the extraction."""
    from celeris import api
    p, ex = login_node
    c = api.Project.from_store(p).queue("Class2D", particles=ex.id, stream=True, lane="hpc-gpu")
    assert p.job(c.id).params.get("live")
    L.set_stage(p, "class2d", job="")
    saved = scheduler.edit_job(p, c.id, settings=dict(stream=False))
    assert scheduler.next_job(p, where="cluster") is None, saved.params
    p.set_status(ex, "finished")
    assert scheduler.next_job(p, where="cluster").id == c.id


def test_no_gpu_here_is_said_only_with_cluster_lanes(login_node, tmp_path, monkeypatch):
    """The queue's and the machine's answers carry no_gpu (an empty pool with cluster lanes); the GPU picker and the
    Live header say that GPU jobs wait. Without the flag both read as before."""
    import subprocess
    from pathlib import Path
    from test_job_each import _client
    from test_live_previews import _node  # noqa: F401 - (skips without node)
    p, _ = login_node
    project = {"prj": p}
    http = _client(project, tmp_path)
    hdr = {"X-Celeris-Project": p.root}
    assert http.get("/api/project/machine", headers=hdr).json().get("no_gpu")
    assert http.get("/api/project/queue", headers=hdr).json().get("no_gpu")
    web = Path(L.__file__).parent.with_name("web")
    pick = (web / "gpupick.js").read_text().replace("window.CelerisGpuPick = {html,", "window.CelerisGpuPick = {render, html,")
    live = (web / "live.js").read_text()
    start = live.index("liveHtml($('#lgpu')")
    header = live[start:live.index("const qbox = ", start)]            # (the GPU header's liveHtml call alone)
    out = subprocess.run([_node_bin(), "-"], text=True, capture_output=True, check=True, input="const window = {};\n" + pick + """
for (const m of [{kind:'cpu', gpus:[], no_gpu:true}, {kind:'cpu', gpus:[]}]) {
  const box = {dataset: {multi:'1'}};
  window.CelerisGpuPick.render(box, {value:'auto'}, m);
  console.log(box.innerHTML);
}
const sta = false, d = {}, share = 0, $ = String, esc = String;
function liveHtml(id, html) { console.log(html.split('·')[0].trim()); }
for (const q of [{n_gpus:0, no_gpu:true}, {n_gpus:2}]) {""" + header + "}").stdout.splitlines()
    assert "will wait" in out[0] and "the job runs on the CPU" in out[1]
    assert out[2] == "No GPU here" and out[3] == "2 GPUs"


def test_without_user_lanes_live_forms_are_as_before(tmp_path, monkeypatch):
    """No cluster lanes in the user's lanes.yaml: no form prefill, no stream assignment, no new answers, the template
    request as before - the Live 2D additions are off."""
    import subprocess
    from pathlib import Path
    from celeris import api
    from test_job_each import _client, _post
    from test_live_control import _session as collected
    from test_live_previews import _node  # noqa: F401 - (skips without node)
    p, _, _, _, ex, _ = collected(tmp_path)
    p.set_status(ex, "running")
    assert not lanes.user_clusters()
    assert all("form" not in s for s in L.status(p)["stages"])
    c = api.Project.from_store(p).queue("Class2D", particles=ex.id, stream=True)
    assert not p.job(c.id).params.get("live") and L.load(p)["stages"]["class2d"]["job"] != c.id
    project = {"prj": p}
    http = _client(project, tmp_path)
    r = _post(http, project, "/api/project/new", dict(type="Class2D", inputs=dict(particles=ex.id),
                                                       settings=dict(stream=True)))
    assert r.status_code == 200 and "live_extract" not in r.json()
    assert "no_gpu" not in http.get("/api/project/queue", headers={"X-Celeris-Project": p.root}).json()
    web = Path(L.__file__).parent.with_name("web")
    out = subprocess.run([_node_bin(), "-"], text=True, capture_output=True, check=True, input=(web / "live.js").read_text() + """
let liveReturn, liveTemplate;
console.log(JSON.stringify(liveTemplateRequest('class2d', {stream: true, n_classes: 9}, {name: 'x'})));""").stdout
    assert json.loads(out) == {"stage": "class2d", "options": {"settings": {"stream": True, "n_classes": 9}}}


@pytest.fixture
def gpu_host(tmp_path, monkeypatch):
    """A Live session on a GPU workstation whose user has one cluster lane (hpc-gpu, live_long) in lanes.yaml; the
    extract stage's job runs live; the dashboard's queue starts nothing."""
    from test_live_control import _session as collected
    p, _, _, _, ex, _ = collected(tmp_path)
    lanes.save(None, dict(name="hpc-gpu", kind="lsf", queue="gpu", gpus=1, cpus=1, mem_gb=2, time="00:30:00",
                          live_long=True, setup="", python=sys.executable))
    assert lanes.user_clusters()
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0])
    monkeypatch.setattr(cluster, "submit_ready", lambda *a, **kw: [])
    monkeypatch.setattr(scheduler, "claim_job", lambda *a, **kw: None)
    p.set_params(ex, live=True)
    p.set_status(ex, "running")
    return p, p.job(ex.id)


def _form_row(p, stage):
    return next(s for s in L.status(p)["stages"] if s["stage"] == stage)


@pytest.fixture
def sleeper():
    """Real processes a local job's run_pid can name (scheduler.stop signals them)."""
    import subprocess
    procs = []

    def make():
        procs.append(subprocess.Popen(["sleep", "600"], start_new_session=True))
        return procs[-1]
    yield make
    for pr in procs:
        try:
            pr.kill()
            pr.wait(5)
        except Exception:
            pass


def _running_2d(p, ex, lane, sleeper=None, chain_with=None):
    """The stage's continuous 2D job, running: on this machine (a real process) or on the cluster lane (cluster job
    4242; chain_with: in one submission headed by that job)."""
    import socket
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=10, lane=lane))
    L._t_class2d(L._Tick(p, None))
    old = L._Tick(p, None).job("class2d")
    assert old is not None and old.params.get("live") and old.params.get("stream")
    p.set_status(old, "running")
    if lane == "local":
        p.update_params(p.job(old.id), run_pid=sleeper().pid, run_host=socket.gethostname())
    else:
        head = chain_with if chain_with is not None else old
        group = [chain_with, old] if chain_with is not None else [old]
        for j in group:
            p.update_params(p.job(j.id), run_device="cluster", cluster_id="4242", cluster_lane="hpc-gpu",
                            cluster_head=head.id, cluster_chain=[g.id for g in group], lane=dict(name="hpc-gpu"))
    return p.job(old.id)


def _2d_at_work(p, ex):
    return [j.name for j in (p.job(int(i)) for i, t, st in p.jobs()[["id", "type", "status"]].itertuples(index=False)
                             if t == "Class2D" and st in ("queued", "running", "waiting"))
            if j.params.get("live") and int(j.params.get("particles") or 0) == ex.id]


@pytest.mark.parametrize("lane", ["local", "hpc-gpu"])
def test_live_gear_on_the_running_2d_job_replaces_it(gpu_host, tmp_path, monkeypatch, sleeper, lane):
    """⚙ on the 2D card while its continuous job runs: the form (stream ticked) makes a new continuous job that takes
    the stage, and the running one is stopped - its process here, its cluster job there - on This machine (as before)
    and on the cluster lane."""
    from test_job_each import _client, _post
    p, ex = gpu_host
    killed = []
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: killed.append(cid) or "")
    old = _running_2d(p, ex, lane, sleeper=sleeper)
    pid = old.params.get("run_pid")
    project = {"prj": p}
    http = _client(project, tmp_path)
    r = _post(http, project, "/api/project/new", dict(type="Class2D", inputs=dict(particles=ex.id),
                                                       settings=dict(stream=True, n_classes=9),
                                                       lane=None if lane == "local" else dict(name=lane)))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d.get("live_extract")                         # (the server gave it the stage: the page assigns nothing)
    L._t_class2d(L._Tick(p, None))
    new = L._Tick(p, None).job("class2d")
    assert new.name == d["job"] and new.params.get("live") and new.params.get("stream")
    assert new.params["n_classes"] == 9
    assert (cluster.lane_of(new) or {}).get("name") == (None if lane == "local" else lane)
    o = p.job(old.id)
    assert o.params.get("live_replaced") and o.status == "cancelled"     # (stopped as the session's own replacement)
    if lane == "local":
        for _ in range(100):                              # (SIGTERM to its process group)
            try:
                with open(f"/proc/{pid}/stat") as f:
                    if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                        break
            except (FileNotFoundError, ProcessLookupError):   # gone, also reaped between open and read (ESRCH)
                break
            time.sleep(0.05)
        else:
            pytest.fail("the replaced job's process still runs")
    else:
        assert killed == ["4242"]
    assert _2d_at_work(p, ex) == [new.name]


def test_2d_gear_before_the_extraction_runs_saves_the_template(gpu_host):
    """⚙ on the 2D card while the extract stage's job is still queued and the 2D stage has no job: the form is the
    stage's template (its settings become the first continuous job's), as before; once the extraction runs, that job is
    continuous on the stage's cluster lane."""
    import subprocess
    from pathlib import Path
    from test_live_previews import _node  # noqa: F401 - (skips without node)
    p, ex = gpu_host
    p.set_status(ex, "queued")
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=10, lane="hpc-gpu"))
    row = _form_row(p, "class2d")
    assert "particles" not in row["form"] and row["form"]["stream"] is True
    src = (Path(L.__file__).parent.with_name("web") / "live.js").read_text(encoding="utf-8") + """
let liveReturn, liveTemplate, shown;
function jobForm(type, params, edit) { shown = {type, params, edit}; }
const s = %s, btn = {dataset: {cfg: 'class2d'}};
const document = {querySelectorAll: k => k === '[data-cfg]' ? [btn] : []};
wire({stages: [s]});
btn.onclick().then(() => console.log(JSON.stringify({liveTemplate})));""" % json.dumps(row)
    out = subprocess.run([_node_bin(), "-"], input=src, text=True, capture_output=True, check=True).stdout
    assert json.loads(out.strip().splitlines()[-1])["liveTemplate"] is True
    # the template's save (live.js liveTemplateRequest -> /api/project/session = set_stage; called here: the endpoint
    # wakes the dashboard's own Live tick, which would race this test's tick)
    L.set_stage(p, "class2d", options=dict(settings=dict(n_classes=9), continuous=True))
    p.set_status(ex, "running")
    assert _form_row(p, "class2d")["form"]["particles"] == ex.id
    L._t_class2d(L._Tick(p, None))
    j = L._Tick(p, None).job("class2d")
    assert j.params.get("live") and j.params["n_classes"] == 9 and cluster.lane_of(j)["name"] == "hpc-gpu"


def test_reconstruct_card_lane_change_applies_to_next_round(tmp_path, monkeypatch):
    """Template route: a lane chosen on the Reconstruct card after the first round places the next round there."""
    from test_live_2dtm import _route, _tick
    from test_live_audit import _session
    monkeypatch.setattr(cluster, "submit_ready", lambda *a, **kw: [])
    monkeypatch.setattr(scheduler, "claim_job", lambda *a, **kw: None)
    p, mc, pk, ex = _session(tmp_path, monkeypatch)
    lanes.save(None, dict(name="hpc-gpu", kind="lsf", queue="gpu", gpus=1, cpus=1, mem_gb=2, time="00:30:00",
                          live_long=True, setup="", python=sys.executable))
    assert lanes.user_clusters()
    n = _route(p, pk, ex, monkeypatch)
    L.set_stage(p, "refine", state="stopped")
    rec = _tick(p).job("reconstruct")
    assert cluster.lane_of(rec) is None
    p.set_status(rec, "finished", dict(particles=81, resolution_a=6.))
    L.set_stage(p, "reconstruct", options=dict(lane="hpc-gpu"))     # the card's Runs on
    n[0] += 100
    rec2 = _tick(p).job("reconstruct")
    assert rec2.id != rec.id and (cluster.lane_of(rec2) or {}).get("name") == "hpc-gpu"


def test_2d_form_prefill_on_a_batch_lane_leaves_stream_off(gpu_host, tmp_path):
    """The 2D stage on a lane with live_long off runs batch rounds: its form does not tick "Run while extraction is
    going", and the prefilled form is accepted."""
    from test_job_each import _client, _post
    p, ex = gpu_host
    lanes.save(None, dict(name="batch", kind="lsf", queue="gpu", gpus=1, cpus=1, mem_gb=2, time="00:30:00",
                          live_long=False, setup="", python=sys.executable))
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=10 ** 6, lane="batch"))
    form = _form_row(p, "class2d")["form"]
    assert form["stream"] is False and form["particles"] == ex.id
    project = {"prj": p}
    http = _client(project, tmp_path)
    r = _post(http, project, "/api/project/new", dict(type="Class2D", inputs=dict(particles=form["particles"]),
                                                       settings=dict(stream=form["stream"]), lane=form["lane"]))
    assert r.status_code == 200, r.text


def test_class2d_edit_form_draws_no_takeover_note():
    """With a user lane a new Class2D form on the running Live extraction says that it takes over the 2D stage; a
    settings edit does not take the stage (the edit path is the ordinary one), so its form draws no such note."""
    import subprocess
    from pathlib import Path
    from test_live_previews import _node  # noqa: F401 - (skips without node)
    dash = (Path(L.__file__).parent.with_name("web") / "dash.js").read_text(encoding="utf-8")
    cond = next(ln for ln in dash.splitlines() if "fwslot" in ln and "followsOf(type)" in ln)
    cond = cond[cond.index("${") + 2:cond.index(" ? '<div id=\"fwslot\"")]
    ff = dash[dash.index("function followForm("):dash.index("const followValue =")]
    out = []
    for edit in ("null", "'009_class2d'"):
        src = ff + """
const followsOf = t => null, LANES = {lanes: [{name: 'hpc-gpu', scope: 'user'}]}, esc = String;   // (Class2D follows by stream)
const jobs = [{id: 4, type: 'Extract', live_stage: true, status: 'running'}];
const el = {fwslot: {innerHTML: ''}, in_particles: {value: '4', addEventListener() {}},
            f_stream: {checked: true, addEventListener() {}}};
const $ = q => el[q.slice(1)];
const type = 'Class2D', edit = %s, stage = undefined;
if (%s) followForm(type, {});
console.log(JSON.stringify(el.fwslot.innerHTML));""" % (edit, cond)
        out.append(json.loads(subprocess.run([_node_bin(), "-"], input=src, text=True, capture_output=True,
                                             check=True).stdout))
    assert "takes over the 2D stage" in out[0] and out[1] == ""


# ---------------------------------------------------------------------------------- the replaced 2D job's stop
def test_replaced_2d_job_is_stopped_by_the_tick_when_its_stop_never_ran(gpu_host, monkeypatch):
    """The old job is marked live_replaced in the transaction that gives the new job the stage; when the dashboard ends
    before the stop that follows the commit (a crash, an OOM kill, during a slow bkill), the next tick stops it: never
    two live 2D jobs on the extraction."""
    from celeris import api
    p, ex = gpu_host
    old = _running_2d(p, ex, "hpc-gpu")
    real = L._retire
    monkeypatch.setattr(L.replace, "_retire", lambda *a, **kw: None)           # (the process ended before the stop)
    new = api.Project.from_store(p).queue("Class2D", particles=ex.id, stream=True, n_classes=9, lane="hpc-gpu")
    monkeypatch.setattr(L.replace, "_retire", real)
    L._retiring.clear()                                                # (the dashboard started again)
    assert p.job(old.id).params.get("live_replaced") and p.job(old.id).status == "running"
    assert sorted(_2d_at_work(p, ex)) == sorted([old.name, new.name])
    killed = []
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: killed.append(cid) or "")
    t = L._Tick(p, None)
    L._t_class2d(t)
    t.flush()
    assert killed == ["4242"] and p.job(old.id).status == "cancelled"
    assert _2d_at_work(p, ex) == [new.name]
    assert any(f"{old.name} (replaced) stopped" in e["text"] for e in L.load(p)["events"])


def test_replaced_2d_cluster_cancel_holds_neither_queue_nor_session(gpu_host, monkeypatch):
    """The bkill / scancel of the replaced job runs after the queue's HOLD and the live.json lock are released (it may
    take minutes on a slow lane), with the new job committed and holding the stage."""
    import threading
    from celeris import api
    p, ex = gpu_host
    _running_2d(p, ex, "hpc-gpu")
    seen = {}

    def probe(lock, key):
        got = lock.acquire(timeout=0.1)
        if got:
            lock.release()
        seen[key] = got

    def cancel(lane_, cid):
        for lock, key in ((scheduler.HOLD, "hold"), (L._lock, "session")):
            th = threading.Thread(target=probe, args=(lock, key))
            th.start()
            th.join()
        seen["stage"] = L.load(p)["stages"]["class2d"]["job"]
        return ""
    monkeypatch.setattr(lanes, "cancel", cancel)
    new = api.Project.from_store(p).queue("Class2D", particles=ex.id, stream=True, lane="hpc-gpu")
    assert seen == dict(hold=True, session=True, stage=new.id)


def test_failed_cluster_cancel_is_said_and_retried(gpu_host, monkeypatch):
    """bkill fails: the Live card's events and the old job's page say so (the cluster job to cancel by hand), the job
    stays marked replaced, and the tick tries again - once it stops, the warning goes."""
    from celeris import api
    p, ex = gpu_host
    old = _running_2d(p, ex, "hpc-gpu")

    def refuse(lane_, cid):
        raise lanes.LaneError(f"the cluster did not cancel job {cid}: no answer within 60 s")
    monkeypatch.setattr(lanes, "cancel", refuse)
    new = api.Project.from_store(p).queue("Class2D", particles=ex.id, stream=True, lane="hpc-gpu")
    assert L.load(p)["stages"]["class2d"]["job"] == new.id
    o = p.job(old.id)
    assert o.status == "running" and o.params.get("live_replaced")
    said = [e["text"] for e in L.load(p)["events"] if old.name in e["text"]]
    assert said and "could not be stopped" in said[0] and "cancel cluster job 4242 on hpc-gpu" in said[0]
    assert any(w.startswith(L.STOP_WARNING) and "4242" in w for w in p.summary_of(o)["warnings"])
    t = L._Tick(p, None)                                    # (too soon: the sweep waits RETIRE_RETRY_S)
    L._t_class2d(t)
    assert p.job(old.id).status == "running"
    monkeypatch.setattr(L.replace, "RETIRE_RETRY_S", 0.0)
    L._t_class2d(L._Tick(p, None))                          # (fails again, same reason: not said twice)
    assert sum(old.name in e["text"] for e in L.load(p)["events"]) == 1
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: "")
    t = L._Tick(p, None)
    L._t_class2d(t)
    t.flush()
    o = p.job(old.id)
    assert o.status == "cancelled"
    assert not any(str(w).startswith(L.STOP_WARNING) for w in p.summary_of(o).get("warnings") or [])
    assert _2d_at_work(p, ex) == [new.name]


@pytest.mark.parametrize("via", ["form", "page"])
def test_2d_job_sharing_a_submission_with_the_extraction_is_not_replaced(gpu_host, monkeypatch, via):
    """The continuous 2D job went in one cluster submission with the Live Extract (lane chain): cancelling it would end
    the extraction too, so the replacement is refused and says why (⚙ form and the page's stage choice alike); the
    Extract, the 2D job and the stage stay as they were."""
    from celeris import api
    p, ex = gpu_host
    old = _running_2d(p, ex, "hpc-gpu", chain_with=ex)
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: pytest.fail("the submission was cancelled"))
    a = api.Project.from_store(p)
    with pytest.raises(ValueError, match="one cluster submission .4242. with " + ex.name):
        if via == "form":
            a.queue("Class2D", particles=ex.id, stream=True, lane="hpc-gpu")
        else:
            other = a.queue("Class2D", particles=ex.id, n_classes=9)
            L.set_stage(p, "class2d", job=other.id)
    assert p.job(ex.id).status == "running" and p.job(old.id).status == "running"
    assert not p.job(old.id).params.get("live_replaced")
    assert L.load(p)["stages"]["class2d"]["job"] == old.id


def test_without_user_lanes_the_tick_leaves_a_replaced_2d_job_as_before(tmp_path, monkeypatch):
    """No user lanes.yaml: the sweep is off - a replaced live 2D job still running is the tick's no business (main)."""
    from test_live_control import _session as collected
    p, _, _, _, ex, _ = collected(tmp_path)
    assert not lanes.user_clusters()
    p.set_params(ex, live=True)
    p.set_status(ex, "running")
    monkeypatch.setattr(scheduler, "claim_job", lambda *a, **kw: None)
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=10))
    L._t_class2d(L._Tick(p, None))
    old = L._Tick(p, None).job("class2d")
    p.set_status(old, "running")
    p.set_params(p.job(old.id), live_replaced=True, run_device="cluster", cluster_id="4242", cluster_lane="x")
    L.set_stage(p, "class2d", job="")
    d = L.load(p)
    d["stages"]["class2d"]["retired"] = [old.id]                       # (as a replacement with lanes lists it)
    L.save(p, d)
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: pytest.fail("stopped without user lanes"))
    L._t_class2d(L._Tick(p, None))
    assert p.job(old.id).status == "running"


# ---------------------------------------------------------------------------------- the sweep and the refusal
def _gear(p, ex, n_classes=9):
    """⚙ on the 2D card: the form (stream ticked, Run on = hpc-gpu) saved (queue_user_job -> stream_stage)."""
    from celeris import api
    return p.job(api.Project.from_store(p).queue("Class2D", particles=ex.id, stream=True, n_classes=n_classes,
                                                  lane="hpc-gpu").id)


def _no_answer(lane_, cid):
    raise lanes.LaneError(f"the cluster did not cancel job {cid}: no answer within 60 s")


def _tick_2d(p):
    t = L._Tick(p, None)
    try:
        L._t_class2d(t)
    except L._Halted:
        pass
    t.flush()
    return t


def _stop_warned(p, j):
    return any(str(w).startswith(L.STOP_WARNING) for w in p.summary_of(p.job(j.id)).get("warnings") or [])


def _at_once(monkeypatch):
    monkeypatch.setattr(L.replace, "RETIRE_RETRY_S", 0.0)
    monkeypatch.setattr(L.replace, "RETIRE_BUSY_S", 0.0)


def test_a_job_replaced_again_after_the_ticks_read_stays_listed(gpu_host, monkeypatch):
    """A tick read live.json while A was the stage's job (chosen again after a failed stop); ⚙ replaced A once more
    (its bkill failing again) before that tick's sweep: the sweep decides on the file and catalog read under its lock,
    so A stays listed and a later tick stops it - one live 2D job."""
    p, ex = gpu_host
    a = _running_2d(p, ex, "hpc-gpu")
    monkeypatch.setattr(lanes, "cancel", _no_answer)
    _gear(p, ex)                                                     # B: A not stopped (listed, marked)
    L.set_stage(p, "class2d", job=a.id)                              # A chosen again (B cancelled)
    stale = L._Tick(p, None)                                         # (a tick reads live.json: stage A)
    c = _gear(p, ex)                                                 # A replaced again, bkill fails again
    L._sweep_replaced(stale)                                         # (the stale tick reaches its 2D step)
    assert a.id in L.load(p)["stages"]["class2d"]["retired"]
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: "")
    _at_once(monkeypatch)
    for _ in range(2):
        _tick_2d(p)
    assert p.job(a.id).status == "cancelled" and _2d_at_work(p, ex) == [c.name]


def test_a_refused_stage_choice_keeps_the_replaced_job_marked(gpu_host, monkeypatch):
    """Choosing the replaced A on the Live page while the stage's job B shares a cluster submission with the Extract is
    refused before anything is written: A keeps its mark and the sweep still stops it (its own submission only)."""
    p, ex = gpu_host
    a = _running_2d(p, ex, "hpc-gpu")
    monkeypatch.setattr(lanes, "cancel", _no_answer)
    b = _gear(p, ex)
    p.set_status(b, "running")                                       # B went in one submission with the Extract
    for j in (ex, b):
        p.update_params(p.job(j.id), run_device="cluster", cluster_id="4343", cluster_lane="hpc-gpu",
                        cluster_head=ex.id, cluster_chain=[ex.id, b.id], lane=dict(name="hpc-gpu"))
    with pytest.raises(ValueError, match="one cluster submission .4343."):
        L.set_stage(p, "class2d", job=a.id)
    assert L.load(p)["stages"]["class2d"]["job"] == b.id and p.job(a.id).params.get("live_replaced")
    cancelled = []
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: cancelled.append(cid) or "")
    _at_once(monkeypatch)
    _tick_2d(p)
    assert cancelled == ["4242"] and p.job(a.id).status == "cancelled" and p.job(ex.id).status == "running"


def test_a_job_chosen_during_the_sweeps_bkill_is_not_marked_stopped(gpu_host, monkeypatch):
    """The sweep retries A's stop; during its bkill the user chooses A again. A is not marked cancelled / stopped by the
    user (the stage is not paused), and the card says plainly that its cluster job was cancelled before the choice. A
    job chosen again before the sweep's stop is not stopped at all."""
    p, ex = gpu_host
    a = _running_2d(p, ex, "hpc-gpu")
    monkeypatch.setattr(lanes, "cancel", _no_answer)
    _gear(p, ex)
    _at_once(monkeypatch)

    def cancel(lane_, cid):
        if cid == "4242":
            L.set_stage(p, "class2d", job=a.id)                      # the user keeps A, during the sweep's bkill
        return ""
    monkeypatch.setattr(lanes, "cancel", cancel)
    _tick_2d(p)
    o = p.job(a.id)
    assert L.load(p)["stages"]["class2d"]["job"] == a.id
    assert o.status == "running" and not o.params.get("live_replaced") and not o.params.get("cluster_error")
    assert L.load(p)["stages"]["class2d"]["state"] == "running"
    said = [e["text"] for e in L.load(p)["events"] if "chosen again while the session was stopping it" in e["text"]]
    assert said and "4242" in said[0] and not _stop_warned(p, a)
    # chosen again before the stop: nothing cancelled
    monkeypatch.setattr(lanes, "cancel", _no_answer)
    b = _gear(p, ex)
    L.set_stage(p, "class2d", job=a.id)
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: pytest.fail(f"{cid} cancelled"))
    assert L._stop_replaced(p, a.id, check=True) is None and p.job(a.id).status == "running"
    assert p.job(b.id).status == "cancelled"


@pytest.mark.parametrize("how", ["chosen_again", "ended"])
def test_the_stop_warning_goes_when_the_job_leaves_the_list(gpu_host, monkeypatch, how):
    """A failed stop's warning on the old job's page goes when the job leaves the sweep's list any way: chosen again
    on the Live page, or ended on its own (wall time, a bkill by hand)."""
    p, ex = gpu_host
    a = _running_2d(p, ex, "hpc-gpu")
    monkeypatch.setattr(lanes, "cancel", _no_answer)
    _gear(p, ex)
    assert _stop_warned(p, a)
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: "")
    if how == "chosen_again":
        L.set_stage(p, "class2d", job=a.id)
    else:
        p.set_status(p.job(a.id), "cancelled", dict(p.summary_of(p.job(a.id)), error="cancelled"))
    _at_once(monkeypatch)
    _tick_2d(p)
    assert a.id not in (L.load(p)["stages"]["class2d"].get("retired") or []) and not _stop_warned(p, a)


def test_an_error_of_the_sweep_does_not_fail_the_2d_step(gpu_host, monkeypatch):
    """An error the sweep does not expect is said once on the Live card; the 2D step goes on (its first job made)."""
    p, ex = gpu_host

    def boom(t):
        raise OSError("disk full")
    monkeypatch.setattr(L.replace, "_sweep_replaced", boom)
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=10, lane="hpc-gpu"))
    for _ in range(2):
        _tick_2d(p)
    assert L._Tick(p, None).job("class2d") is not None
    said = [e["text"] for e in L.load(p)["events"] if "the stop of replaced 2D jobs failed" in e["text"]]
    assert len(said) == 1 and "disk full" in said[0]


def _left_behind(p, ex, c2):
    """The Extract headed the 2D job's submission 4242, ended there and was submitted again alone (5151)."""
    p.update_params(p.job(ex.id), cluster_id="5151", cluster_head=ex.id, cluster_chain=[ex.id])
    return p.job(c2.id)


def test_the_refusal_counts_only_the_2d_jobs_own_submission(gpu_host, monkeypatch):
    """The 2D job is alone in 4242 (its Extract resubmitted as 5151): ⚙ replaces it, cancelling 4242 only."""
    p, ex = gpu_host
    c2 = _left_behind(p, ex, _running_2d(p, ex, "hpc-gpu", chain_with=ex))
    assert L._shares_submission(p, c2) is None
    cancelled = []
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: cancelled.append(cid) or "")
    new = _gear(p, ex)
    assert cancelled == ["4242"] and p.job(ex.id).status == "running"
    assert p.job(c2.id).status == "cancelled" and L.load(p)["stages"]["class2d"]["job"] == new.id


def test_stopping_a_job_left_in_an_old_submission_cancels_that_one(gpu_host, monkeypatch):
    """cluster.stop of the 2D job left in 4242 cancels 4242 - not its former head's new submission
    5151, which keeps running with the Extract."""
    p, ex = gpu_host
    c2 = _left_behind(p, ex, _running_2d(p, ex, "hpc-gpu", chain_with=ex))
    cancelled = []
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: cancelled.append(cid) or "")
    scheduler.stop(p, p.job(c2.id))
    assert cancelled == ["4242"]
    assert p.job(ex.id).status == "running" and p.job(c2.id).status == "cancelled"


def test_the_refusals_advice_replaces_a_chained_2d_job(gpu_host, monkeypatch):
    """What the refusal says to do works: stopping the chained 2D job on its page cancels the submission (the Extract
    stopped with it) and pauses the 2D stage; the session starts the Extract again; once it runs, ⚙ makes the new 2D
    job and the stage goes on with it."""
    p, ex = gpu_host
    c2 = _running_2d(p, ex, "hpc-gpu", chain_with=ex)
    with pytest.raises(ValueError) as e:
        _gear(p, ex)
    assert "stop " + c2.name + " on its page" in str(e.value) and "the stage goes on with it" in str(e.value)
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: "")
    time.sleep(0.01)
    scheduler.stop(p, p.job(c2.id))                                   # (its page's Stop)
    assert p.job(ex.id).status == "cancelled" and "stopped with" in p.summary_of(p.job(ex.id))["error"]
    L.tick(p, log=lambda *a: None)
    assert L.load(p)["stages"]["class2d"]["state"] == "paused"
    assert p.job(ex.id).status in ("queued", "running")              # (started again by the session)
    p.set_status(p.job(ex.id), "running")                            # (its new submission runs)
    p.update_params(p.job(ex.id), run_device="cluster", cluster_id="5151", cluster_head=ex.id, cluster_chain=[ex.id])
    new = _gear(p, ex)
    st = L.load(p)["stages"]["class2d"]
    assert st["job"] == new.id and st["state"] == "running"
    _tick_2d(p)
    assert not p.job(new.id).params.get("live_paused") and _2d_at_work(p, ex) == [new.name]


def _left_in_4242(p, ex, pk, lane="x"):
    """The Pick was submitted with its head the Extract as 4242; the Extract was submitted again alone as 5151."""
    for j, cid, chain in ((ex, "5151", [ex.id]), (pk, "4242", [ex.id, pk.id])):
        p.set_status(p.job(j.id), "running")
        p.update_params(p.job(j.id), run_device="cluster", cluster_id=cid, cluster_lane=lane, cluster_head=ex.id,
                        cluster_chain=chain)


def test_without_user_lanes_cluster_stop_cancels_the_jobs_own_submission(tmp_path, monkeypatch):
    """No user lanes.yaml: cluster.stop of a job left in an older submission cancels that submission (4242), not its
    head's newer one (5151) - the same as with user lanes, for every lane source."""
    from test_live_control import _session as collected
    p, _, _, pk, ex, _ = collected(tmp_path)
    assert not lanes.user_clusters()
    _left_in_4242(p, ex, pk)
    cancelled = []
    monkeypatch.setattr(lanes, "get", lambda project, name: dict(name=name))
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: cancelled.append(cid) or "")
    cluster.stop(p, p.job(pk.id))
    assert cancelled == ["4242"]
    assert p.job(ex.id).status == "running" and p.job(pk.id).status == "cancelled"


def test_with_project_json_lanes_cluster_stop_cancels_the_jobs_own_submission(tmp_path, monkeypatch):
    """A lane only in project.json (no user lanes.yaml): cluster.stop of the job left in 4242 cancels 4242 on that lane;
    its former head's submission 5151 keeps running."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("CELERIS_LANES", raising=False)
    from test_live_control import _session as collected
    p, _, _, pk, ex, _ = collected(tmp_path)
    lanes.save(p, _lane(name="ours"), scope="project", approve_=True)
    assert not lanes.user_clusters() and lanes.load(p)["ours"]["scope"] == "project"
    _left_in_4242(p, ex, pk, lane="ours")
    cancelled = []
    monkeypatch.setattr(lanes, "cancel", lambda lane_, cid: cancelled.append((lane_["name"], lane_["scope"], cid)) or "")
    cluster.stop(p, p.job(pk.id))
    assert cancelled == [("ours", "project", "4242")]
    assert p.job(ex.id).status == "running" and p.job(pk.id).status == "cancelled"
    assert "4242 cancelled" in p.summary_of(p.job(pk.id))["error"]
