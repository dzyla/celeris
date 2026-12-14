# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data-safety regression tests (cluster runs).

A cluster run's exit.json / progress.db carry no identity of the submission that wrote them.
submit() removes the last run's files before it submits, but a previous run that writes AFTER that - a cancelled run
whose signal handler / final publish comes late (Stop, then Resume), or a stuck run that _stuck cancelled (the cancel's
LaneError is swallowed) and that starts late on its node - is read as the new submission's ending. Expected: a poll
of the new submission (cluster id "2", cluster_prev ["1"]) ignores an exit.json / progress.db written by run "1".

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_cluster.py

Data safety: _finish trusts whatever cluster/progress.db reads as when exit.json is there. The node writes
its final copy (rename) and then exit.json; a network mount that serves the PREVIOUS progress.db for a while after the
rename (sshfs caches content / attributes per path up to its cache_timeout; the code already retries a copy cut short,
FINAL_READ_S, but not a whole, older one) gives a complete, readable periodic copy in which the job is still
"running". ingest(final=True) then maps "running" to "failed": a job that finished on the node (exit.json ok) is failed
here, with the micrographs of the last PUBLISH_S seconds missing from the catalog. _took then records the path's
mtime as stat sees it AFTER the read (the new file's, once the cache has caught up), so a later salvage() never takes
the real final copy in.

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_cluster.py
"""
import os
import pytest
import sqlite3
import time

from celeris import cluster, lanes
from celeris.project import Project
from test_cluster import _lane, env  # noqa: F401 (env: autouse)


@pytest.fixture(autouse=True)
def _node_environment():
    """run_node sets the node's environment in this process (CELERIS_CATALOG, CELERIS_GPU_LOCKS, ...): put back after
    each test. A run that got past its start check left CELERIS_CATALOG set, and a later test in the same process
    (gpu.job_devices "auto") took every GPU as on a cluster node."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


QUIET = dict(log=lambda *a: None)


def _resubmitted(p):
    """A job whose earlier cluster run "1" was stopped / given up, now submitted again as cluster job "2" (pending)."""
    j = p.new_job("MaskCreate", dict(lane=dict(name="fake")), [], "x")
    p.update_params(j, run_device="cluster", cluster_lane="fake", cluster_id="2", cluster_prev=["1"],
                    cluster_head=j.id, cluster_chain=[j.id], cluster_state="pending",
                    cluster_submitted=time.time())
    p.set_status(j, "running")
    os.makedirs(cluster.cluster_dir(j), exist_ok=True)
    return p.job(j.id)


def _old_run_writes(p, j, node_status, ok, error=""):
    """What run "1"'s node runner writes at its end (run_node's finally), after the new submission cleaned the folder."""
    d = cluster.cluster_dir(j)
    cluster._write_json(os.path.join(d, "started.json"), dict(host="oldnode", pid=1, time=time.time() - 30,
                                                              cluster_id="1"))
    cluster._copy_catalog(p.db_path, os.path.join(d, "progress.db"))
    c = sqlite3.connect(os.path.join(d, "progress.db"))
    c.execute("UPDATE jobs SET status=? WHERE id=?", (node_status, j.id))
    c.commit()
    c.close()
    cluster._write_json(os.path.join(d, "exit.json"), dict(ok=ok, error=error, host="oldnode", time=time.time()))


def test_late_exit_of_previous_run_finishes_new_submission(tmp_path, monkeypatch):
    """Run "1" (stuck, cancelled by _stuck - cancel failed silently -, started late and finished) writes exit.json ok:
    the new submission "2", still pending on the cluster, is marked finished at once - its downstream jobs start on
    outputs that run "2" will overwrite when it runs."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _resubmitted(p)
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {"2": dict(state="pending")})
    _old_run_writes(p, j, "finished", ok=True)
    cluster.poll(p, force=True, **QUIET)
    j = p.job(j.id)
    assert j.status == "running" and j.params.get("cluster_state") in cluster.LIVE_STATES, \
        (j.status, j.params.get("cluster_state"), "run 1's exit.json concluded run 2")


def test_late_signalled_exit_of_stopped_run_fails_resumed_submission(tmp_path, monkeypatch):
    """Stop (bkill / scancel: asynchronous), Resume at once: run "1"'s node runner gets its signal while in a long torch
    call, publishes and writes exit.json "was sent SIGINT" after the new submission cleaned the folder. After GRACE_S
    the resumed run "2" (pending) is failed with run 1's reason and cluster_state "ended": run 2 then runs there,
    followed by nobody (not unsettled: never re-attached), writing into the job folder of a failed job."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _resubmitted(p)
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {"2": dict(state="pending")})
    _old_run_writes(p, j, "running", ok=False,
                    error="Signalled: the node runner was sent SIGINT (a cancel on the cluster, ...)")
    cluster.poll(p, force=True, **QUIET)
    time.sleep(cluster.GRACE_S + 0.5)
    cluster.poll(p, force=True, **QUIET)
    j = p.job(j.id)
    assert j.status == "running", (j.status, j.params.get("cluster_state"), p.summary_of(j).get("error"))
    assert not cluster.unsettled(j) or j.status == "running"


def test_ok_exit_with_an_older_copy_is_not_a_failure(tmp_path, monkeypatch):
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = p.new_job("MaskCreate", dict(lane=dict(name="fake")), [], "x")
    p.update_params(j, run_device="cluster", cluster_lane="fake", cluster_id="5", cluster_head=j.id,
                    cluster_chain=[j.id], cluster_state="running", cluster_submitted=time.time())
    p.set_status(j, "running")
    d = cluster.cluster_dir(p.job(j.id))
    os.makedirs(d, exist_ok=True)
    cluster._copy_catalog(p.db_path, os.path.join(d, "progress.db"))      # the node's periodic copy: job "running"
    cluster._write_json(os.path.join(d, "exit.json"), dict(ok=True, error="", host="n", time=time.time()))
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {"5": dict(state="done")})
    cluster.poll(p, force=True, log=lambda *a: None)
    j = p.job(j.id)
    assert j.status != "failed", ("exit.json ok, but the job was failed from an older copy:", p.summary_of(j).get("error"))


def _submitted_with(p, attempt, cid="2"):
    j = p.new_job("MaskCreate", dict(lane=dict(name="fake")), [], "x")
    p.update_params(j, run_device="cluster", cluster_lane="fake", cluster_id=cid, cluster_prev=["1"],
                    cluster_attempt=attempt, cluster_head=j.id, cluster_chain=[j.id], cluster_state="pending",
                    cluster_submitted=time.time())
    p.set_status(j, "running")
    os.makedirs(cluster.cluster_dir(j), exist_ok=True)
    return p.job(j.id)


def _node_writes(p, j, attempt, node_status, ok, cid):
    """A node runner of attempt `attempt` at its end: started.json, its catalog copy naming the attempt, exit.json."""
    d = cluster.cluster_dir(j)
    cluster._write_json(os.path.join(d, "started.json"), dict(host="n", pid=1, time=time.time(), cluster_id=cid,
                                                              attempt=attempt))
    cluster._copy_catalog(p.db_path, os.path.join(d, "progress.db"))
    c = sqlite3.connect(os.path.join(d, "progress.db"))
    pj = c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0]
    import json
    c.execute("UPDATE jobs SET status=?, params=? WHERE id=?",
              (node_status, json.dumps(dict(json.loads(pj), cluster_node_attempt=attempt)), j.id))
    c.commit()
    c.close()
    cp = None
    import hashlib
    with open(os.path.join(d, "progress.db"), "rb") as f:
        cp = dict(sha1=hashlib.sha1(f.read()).hexdigest())
    cluster._write_json(os.path.join(d, "exit.json"), dict(ok=ok, error="", host="n", time=time.time(),
                                                           attempt=attempt, copy=cp))


def test_attempt_ids_keep_another_submissions_files_out(tmp_path, monkeypatch):
    """A job submitted with an attempt id: an exit.json / progress.db naming another attempt is ignored (it stays
    followed); its own attempt's are taken in (finished)."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _submitted_with(p, "cafe00000001")
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {"2": dict(state="pending")})
    _node_writes(p, j, "beef00000000", "finished", True, "1")
    cluster.poll(p, force=True, **QUIET)
    j = p.job(j.id)
    assert j.status == "running" and j.params.get("cluster_state") in cluster.LIVE_STATES, j.params.get("cluster_state")
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {"2": dict(state="done")})
    _node_writes(p, j, "cafe00000001", "finished", True, "2")
    cluster.poll(p, force=True, **QUIET)
    assert p.job(j.id).status == "finished", (p.job(j.id).status, p.summary_of(p.job(j.id)).get("error"))


def test_a_late_start_of_a_superseded_attempt_writes_nothing(tmp_path, monkeypatch):
    """A cancelled / stuck run that starts after the job was submitted again (its catalog.db is the new submission's)
    ends at once without writing into the folder."""
    p = Project(str(tmp_path / "prj"))
    j = _submitted_with(p, "cafe00000002")
    d = cluster.cluster_dir(j)
    cluster._copy_catalog(p.db_path, os.path.join(d, "catalog.db"))
    monkeypatch.setenv(cluster.ATTEMPT_ENV, "beef00000000")
    assert cluster.run_node(p.root, j.id, [j.id]) == 2
    assert not any(os.path.exists(os.path.join(d, f)) for f in ("started.json", "exit.json", "progress.db"))


def test_a_late_superseded_part_writes_nothing_and_is_not_counted(tmp_path, monkeypatch):
    """A part _stuck submitted again ("<id>.<n>", in partNN/attempt.json): the cancelled runner of that part, starting
    late, ends without writing into partNN; a done.json / started.json of another attempt there neither makes the
    finishing part think the part has ended nor hides the new part being stuck."""
    p = Project(str(tmp_path / "prj"))
    j = _submitted_with(p, "cafe00000003")
    p.update_params(j, cluster_ids=["11", "12"], cluster_parts=2,
                    cluster_part_attempts={"1": "cafe00000003.ab12cd"})
    j = p.job(j.id)
    cluster._copy_catalog(p.db_path, os.path.join(cluster.cluster_dir(j), "catalog.db"))
    pd = cluster.part_dir(j, 1)
    os.makedirs(pd, exist_ok=True)
    cluster._write_part_attempt(pd, "cafe00000003.ab12cd")
    monkeypatch.setenv(cluster.ATTEMPT_ENV, "cafe00000003")              # the original attempt of part 1
    assert cluster.run_node(p.root, j.id, [j.id], part=1) == 2
    assert not any(os.path.exists(os.path.join(pd, f)) for f in ("started.json", "exit.json", "done.json", "progress.db"))
    cluster._write_json(os.path.join(pd, "done.json"), dict(host="old", time=time.time(), movies=2,
                                                            attempt="cafe00000003"))
    cluster._write_json(os.path.join(pd, "started.json"), dict(host="old", time=time.time(), attempt="cafe00000003"))
    assert not cluster._part_done(pd) and not cluster._started(pd, j.params, 1)
    cluster._write_json(os.path.join(pd, "done.json"), dict(host="new", time=time.time(), movies=2,
                                                            attempt="cafe00000003.ab12cd"))
    cluster._write_json(os.path.join(pd, "started.json"), dict(host="new", time=time.time(),
                                                               attempt="cafe00000003.ab12cd"))
    assert cluster._part_done(pd) and cluster._started(pd, j.params, 1)


def test_a_part_runner_superseded_while_it_runs_stops_writing(tmp_path, monkeypatch):
    """A part runner past its start check whose part is submitted again meanwhile (its cancel failed, or it was given
    up as lost): it writes neither progress.db nor done.json / exit.json into partNN - the current attempt's - and
    ends with 2."""
    from celeris import pipeline
    p = Project(str(tmp_path / "prj"))
    j = _submitted_with(p, "cafe00000004")
    p.update_params(j, cluster_ids=["11", "12"], cluster_parts=2)
    j = p.job(j.id)
    cluster._copy_catalog(p.db_path, os.path.join(cluster.cluster_dir(j), "catalog.db"))
    pd = cluster.part_dir(j, 0)
    os.makedirs(pd, exist_ok=True)
    cluster._write_json(os.path.join(pd, "movies.json"), dict(movies=[1, 2]))
    cluster._write_part_attempt(pd, "cafe00000004")
    monkeypatch.setenv(cluster.ATTEMPT_ENV, "cafe00000004")
    monkeypatch.setattr(cluster, "_catch_signals", lambda: None)        # (pytest's own handlers stay)
    monkeypatch.setattr(cluster, "_quiet", lambda: None)

    def run(*a, **k):                                                   # the part is submitted again while it runs
        cluster._write_part_attempt(pd, "cafe00000004.ab12cd")
    monkeypatch.setattr(pipeline, "run", run)
    assert cluster.run_node(p.root, j.id, [j.id], part=0) == 2
    assert os.path.exists(os.path.join(pd, "started.json"))
    assert not any(os.path.exists(os.path.join(pd, f)) for f in ("progress.db", "done.json", "exit.json"))
    assert not os.path.exists(os.path.join(cluster.cluster_dir(j), "exit.json"))


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGUSR2"), reason="no SIGUSR2 (Windows)")
def test_a_runner_that_returns_before_its_run_lets_its_signals_go(tmp_path, monkeypatch):
    """run_node holds ending signals from started.json to its run's try (cluster._hold_signals). One that returns
    before the run (here its folder names another job than its catalog copy) put back the handlers it replaced and
    sent a signal held meanwhile on to them: before, the hold stayed on and its handler installed, and a caller in the
    same process held its ending signals for good."""
    import signal
    from celeris import audit
    p = Project(str(tmp_path / "prj"))
    j = _submitted_with(p, "cafe00000005")
    d = cluster.cluster_dir(j)
    cluster._copy_catalog(p.db_path, os.path.join(d, "catalog.db"))
    os.rename(j.path, os.path.join(os.path.dirname(j.path), f"{j.id:03d}_other"))     # (not the copy's name)
    for k in ("CELERIS_CATALOG", "CELERIS_CATALOG_ROOT", "CELERIS_SCRATCH", "CELERIS_GPU_LOCKS"):
        monkeypatch.setenv(k, os.environ.get(k, ""))                    # (run_node sets them: put back after)
    monkeypatch.setattr(audit, "_default", dict(audit._default))
    monkeypatch.delenv(cluster.ATTEMPT_ENV, raising=False)
    got = []
    keep = {s: signal.getsignal(s) for s in cluster._signals()}
    mine = lambda s, f: got.append(s)                                   # noqa: E731

    def in_window(top):                                                 # a cancel inside the held window
        os.kill(os.getpid(), signal.SIGUSR2)
        time.sleep(0.05)
        return False
    monkeypatch.setattr(cluster.lanepaths, "node_env", in_window)
    try:
        signal.signal(signal.SIGUSR2, mine)
        assert cluster.run_node(p.root, j.id, [j.id]) == 2
        time.sleep(0.05)
        assert not cluster._HELD["on"] and cluster._HELD["sig"] is None
        assert signal.getsignal(signal.SIGUSR2) is mine and got == [signal.SIGUSR2]
    finally:
        cluster._HELD.update(on=False, sig=None)
        for s, h in keep.items():
            signal.signal(s, h)


def test_dependants_name_the_job_the_run_ended_on():
    """A submission's jobs after the one a signal or an error ended are failed "not started: X before it ... did not
    finish": X is the first unfinished job of the segment being run - before, the chain's first job not done, which
    named a segment that had failed (and was skipped past) earlier. Before any segment ran: the next one."""
    import types
    st = {1: "failed", 2: "failed", 3: "finished", 4: "running", 5: "running", 6: "running"}
    prj = types.SimpleNamespace(job=lambda c: types.SimpleNamespace(status=st[c]))
    segs = [[1], [2], [3, 4], [5, 6]]
    assert cluster._failed_of(prj, [3, 4], segs, done=[], bad={1, 2}) == 4           # (segment 1 failed, 2 skipped)
    assert cluster._failed_of(prj, [5, 6], segs, done=[3, 4], bad={1, 2}) == 5
    assert cluster._failed_of(prj, None, segs, done=[], bad=set()) == 1
    assert cluster._failed_of(prj, None, segs, done=[], bad={1, 2}) == 3
    assert cluster._failed_of(prj, None, [], done=[], bad=set()) is None


def test_ingest_never_brings_a_reservation_back(tmp_path, monkeypatch):
    """If ingest copied a node's job parameters back whole, `clearing` with them, a cluster queue that claimed a
    restarted job between its queueing and the reservation's release would take the token to the node, and the node's
    copy would put it back after the release - Delete then says the ended job is still being restarted. The catalog's
    own reservation (or its absence) is kept."""
    p = Project(str(tmp_path / "p"))
    j = _resubmitted(p)
    d = cluster.cluster_dir(j)
    mark = dict(pid=os.getpid(), host="here", t=time.time(), what="restarted", id="released-token")
    cluster._copy_catalog(p.db_path, os.path.join(d, "progress.db"))
    c = sqlite3.connect(os.path.join(d, "progress.db"))
    c.execute("UPDATE jobs SET status='finished', params=json_set(params, '$.clearing', json(?)) WHERE id=?",
              (__import__("json").dumps(mark), j.id))
    c.commit()
    c.close()
    cluster.ingest(p, [j.id], os.path.join(d, "progress.db"), final=True)
    assert "clearing" not in p.job(j.id).params
