# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Cluster jobs under faults (cluster.py), with the stand-in schedulers of tests/fake_sched: a job marked failed here
while the cluster still runs it is followed again and its results taken in (and the jobs failed for it queued again);
Resume of a split movie chain takes in what its parts finished before it submits the rest; a node runner sent SIGTERM
publishes its last catalog copy and says why it ended; a submission cut off before its id was recorded is adopted from
the node's started.json; an earlier run's exit.json is never read as a new run's; a job given up as lost is finished
when its exit.json comes late; one process follows a project's cluster jobs (lease); ingest keeps the keys this machine
owns; a failure's reason survives the node rewriting summary.json. CPU (CELERIS_DEVICE=cpu), ~2-3 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_cluster_faults.py
"""
import contextlib
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import time

import pytest

from celeris import cluster, lanes, scheduler
from celeris.project import Project
from test_cluster import _follow, _lane, _micrographs, _refinement, env, needs_device  # noqa: F401 (env: autouse)

QUIET = dict(log=lambda *a: None)


def _wait(cond, timeout=120.0, what="it"):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.2)
    raise AssertionError(f"waited {timeout:.0f} s for {what}")


def _rows(p, job, table="picks"):
    with p._db() as c:
        return {int(r[0]) for r in c.execute(f"SELECT movie_id FROM {table} WHERE job_id=?", (job.id,))}


def _shares(job, n):
    return [json.load(open(os.path.join(cluster.part_dir(job, k), "movies.json"), encoding="utf-8"))["movies"]
            for k in range(n)]


# ------------------------------------------------------------------------------------------------- whole runs
@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_a_job_failed_here_while_it_runs_there_is_followed_again(tmp_path, monkeypatch):
    """An Extract on the cluster: a reaper rule marked the job failed 60 s after submission; poll followed only running jobs,
    so its four parts' results were never taken in (557 of 5,046 micrographs in the catalog). Now the cluster decides:
    a job marked failed while its cluster work was not over is followed again, finishes with every micrograph, and the
    job queued on it that failed for it is queued again. Meanwhile it cannot be deleted (the node writes there)."""
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "1.5")
    p, mc = _micrographs(tmp_path, n=4)
    lanes.save(p, _lane(movie_parts=2))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none",
                                                                       region_filter=False), lane="fake")
    after = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=120.0, raw_box=90))   # local
    cluster.submit_ready(p, **QUIET)
    assert len(p.job(pk.id).params["cluster_ids"]) == 2
    p.set_status(p.job(pk.id), "failed", dict(error="the process ended without finishing (crashed or killed)"))
    cluster.submit_ready(p, **QUIET)                           # the queue's next pass fails what was queued on it
    assert p.job(after.id).status == "failed" and "did not finish" in p.summary_of(after)["error"]
    assert cluster.unsettled(p.job(pk.id))
    with pytest.raises(ValueError, match="followed again"):
        p.delete_job(p.job(pk.id), force=True)
    with pytest.raises(ValueError, match="followed again"):
        p.clear_run(p.job(pk.id))
    (pk,) = _follow(p, [pk.id], timeout=240)
    assert pk.status == "finished" and len(p.pick_table(pk)) == 4, p.summary_of(pk)
    assert pk.params["cluster_reattached"]["error"].startswith("the process ended")
    assert "error" not in p.summary_of(pk) and p.job(after.id).status == "queued"
    scheduler.cancel(p, after)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_resume_takes_in_what_the_parts_did(tmp_path, monkeypatch):
    """Resume of that Extract re-extracted ~4,500 movies its parts had finished: their progress.db was never taken in
    and the submission removed it. Resume (and every submission) now takes in a run's leftovers first, so only the
    movies of the lost part are submitted again."""
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "2")
    p, mc = _micrographs(tmp_path, n=6)
    lanes.save(p, _lane(movie_parts=3))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none",
                                                                       region_filter=False), lane="fake")
    cluster.submit_ready(p, **QUIET)
    pk = p.job(pk.id)
    cids = pk.params["cluster_ids"]
    shares = _shares(pk, 3)
    lanes.cancel(lanes.get(p, "fake"), cids[1])                 # one part lost before it started
    p.update_params(pk, cluster_state="failed")                # and nothing following the job (no poll from here)
    p.set_status(p.job(pk.id), "failed", dict(error="failed while its parts ran"))
    _wait(lambda: all(os.path.exists(os.path.join(cluster.part_dir(pk, k), "exit.json")) for k in (0, 2)),
          what="parts 1 and 3")
    assert _rows(p, pk) == set()
    lines = []
    scheduler.resume_job(p, pk, log=lines.append)
    assert _rows(p, pk) == set(shares[0]) | set(shares[2]), lines
    assert any("took in what its last cluster run left" in x for x in lines)
    assert "failed while its parts ran" in p.summary_of(pk)["resumed"]["error"]
    monkeypatch.setenv("FAKE_SCHED_PENDING", "0.3")
    cluster.submit_ready(p, **QUIET)
    again = p.job(pk.id)
    n = len(again.params.get("cluster_ids") or [])
    todo = sorted(sum(_shares(again, n), [])) if n else None
    assert todo == sorted(shares[1]), (todo, shares)           # only the lost part's movies
    (pk,) = _follow(p, [pk.id], timeout=240)
    assert pk.status == "finished" and len(p.pick_table(pk)) == 6 and _rows(p, pk) == set(p.movies()["id"])


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_a_part_that_failed_concludes_the_chain(tmp_path, monkeypatch):
    """On the cluster a part killed with bkill wrote its exit.json ("sent SIGINT"); when the other part had ended the chain was
    marked "lost" - watched for six hours as if the cluster might still finish it. A part that reported its failure
    concludes the chain as failed; its reason is the job's error and the other part's work is kept."""
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "1.5")
    p, mc = _micrographs(tmp_path, n=4)
    lanes.save(p, _lane(movie_parts=2))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none",
                                                                       region_filter=False), lane="fake")
    cluster.submit_ready(p, **QUIET)
    pk = p.job(pk.id)
    cids = pk.params["cluster_ids"]
    shares = _shares(pk, 2)
    lanes.cancel(lanes.get(p, "fake"), cids[1])                 # (pending: it never runs)
    with open(os.path.join(cluster.part_dir(pk, 1), "exit.json"), "w", encoding="utf-8") as f:
        json.dump(dict(ok=False, host="fakenode", time=time.time(),
                       error="Signalled: the node runner was sent SIGINT (a cancel on the cluster, ...)"), f)
    (pk,) = _follow(p, [pk.id], timeout=240)
    err = p.summary_of(pk)["error"]
    assert pk.status == "failed" and pk.params["cluster_state"] == "failed", pk.params
    assert "part 2 of 2" in err and "sent SIGINT" in err and pk.params["cluster_error"] == err
    assert _rows(p, pk) == set(shares[0])
    assert not cluster._detached(p, time.time())                 # concluded: not watched


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_a_node_sent_sigterm_reports_and_keeps_its_work(tmp_path, monkeypatch):
    """scancel / qdel / a time limit send SIGTERM: the node runner died without its finally (no exit.json, no last
    catalog copy). It now ends the job with an exception: exit.json says it was signalled, and its catalog copy is
    written, taken in at Resume."""
    p, mc = _micrographs(tmp_path, n=3)
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none",
                                                                       region_filter=False), lane="fake")
    cluster.submit_ready(p, **QUIET)
    d = cluster.cluster_dir(p.job(pk.id))
    _wait(lambda: os.path.exists(os.path.join(d, "started.json")), what="the node runner")
    st = json.load(open(os.path.join(d, "started.json"), encoding="utf-8"))
    assert st["cluster_id"] == p.job(pk.id).params["cluster_id"]   # (the scheduler's id, as the node saw it)
    scheduler.stop(p, pk)                                          # SIGTERM to the job's process group
    assert p.job(pk.id).status == "cancelled"
    _wait(lambda: os.path.exists(os.path.join(d, "exit.json")), 60, "exit.json")
    ex = json.load(open(os.path.join(d, "exit.json"), encoding="utf-8"))
    assert not ex["ok"] and "was sent SIGTERM" in ex["error"], ex
    assert os.path.exists(os.path.join(d, "progress.db"))
    scheduler.resume_job(p, pk, **QUIET)
    (pk,) = _follow(p, [pk.id], timeout=240)
    assert pk.status == "finished" and len(p.pick_table(pk)) == 3, p.summary_of(pk)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_a_submission_cut_off_is_followed(tmp_path, monkeypatch):
    """The dashboard ended between the cluster taking the job and its id being recorded: the job stayed "running" with
    no cluster id until SUBMIT_TIMEOUT_S failed it, while it ran there followed by nobody. The node runner records its
    scheduler id in started.json, and poll follows it from there."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    real = cluster._submit_script

    def cut(*a, **k):
        real(*a, **k)
        raise KeyboardInterrupt("the dashboard ended here")
    monkeypatch.setattr(cluster, "_submit_script", cut)
    with pytest.raises(KeyboardInterrupt):
        cluster.submit(p, j, **QUIET)
    monkeypatch.setattr(cluster, "_submit_script", real)
    j = p.job(j.id)
    assert j.status == "running" and not j.params.get("cluster_id")
    sj = os.path.join(cluster.cluster_dir(j), "started.json")
    _wait(lambda: os.path.exists(sj), what="the node runner")
    with open(sj, encoding="utf-8") as f:
        s = json.load(f)
    s["time"] -= 60.0                       # a node whose clock is a minute behind (the cluster's nodes and login: ~50 s apart)
    with open(sj, "w", encoding="utf-8") as f:
        json.dump(s, f)
    (j,) = _follow(p, [j.id], timeout=180)
    assert j.status == "finished" and j.params["cluster_id"] and j.find("mask.mrc"), p.summary_of(j)


def test_a_submission_cut_off_while_the_job_pends_is_followed_by_name(tmp_path, monkeypatch):
    """Cut off as above, and the job waits in the cluster's queue longer than SUBMIT_TIMEOUT_S: no started.json yet, so
    the job was failed ("the submission did not finish") while the cluster still held it - it then ran followed by
    nobody, and a Restart made a second run. Poll asks the cluster for the name kept at the claim and follows it."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "8")
    monkeypatch.setattr(cluster, "SUBMIT_TIMEOUT_S", 2.0)       # (stands for the 10 minutes; it pends 8 s)
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    real = cluster._submit_script

    def cut(*a, **k):
        real(*a, **k)
        raise KeyboardInterrupt("the dashboard ended here")
    monkeypatch.setattr(cluster, "_submit_script", cut)
    with pytest.raises(KeyboardInterrupt):
        cluster.submit(p, j, **QUIET)
    monkeypatch.setattr(cluster, "_submit_script", real)
    j = p.job(j.id)
    assert j.status == "running" and not j.params.get("cluster_id")
    (cid,) = lanes.find(lanes.get(p, "fake"), j.params["cluster_name"])
    time.sleep(2.5)                                             # past SUBMIT_TIMEOUT_S, still pending there
    assert not os.path.exists(os.path.join(cluster.cluster_dir(j), "started.json"))
    cluster.poll(p, force=True, **QUIET)
    j = p.job(j.id)
    assert j.status == "running" and str(j.params.get("cluster_id")) == str(cid), p.summary_of(j)
    (j,) = _follow(p, [j.id], timeout=180)
    assert j.status == "finished" and j.find("mask.mrc"), p.summary_of(j)


def test_a_locked_catalog_at_the_id_write_does_not_end_the_submission(tmp_path, monkeypatch):
    """The cluster took the job, then the catalog write of its id raised ("database is locked" past the busy time):
    the exception left submit() and the row stayed "submitting" with no id - failed after SUBMIT_TIMEOUT_S on a lane
    with no search by name while the cluster ran it. The write is tried again; when it never goes through, submit
    returns and the job is followed by its name."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "300")
    monkeypatch.setattr(cluster, "ID_WRITE_WAIT_S", 0.0)
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    real = cluster._cas
    fails = {"n": 1}

    def locked(project, job_id, attempt, when, *a, **kw):
        if kw.get("cluster_id") and fails["n"]:
            fails["n"] -= 1
            raise sqlite3.OperationalError("database is locked")
        return real(project, job_id, attempt, when, *a, **kw)
    monkeypatch.setattr(cluster, "_cas", locked)
    lane = lanes.get(p, "fake")
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    cluster.submit(p, j, **QUIET)                               # locked once: the second try records the id
    j = p.job(j.id)
    (cid,) = lanes.find(lane, j.params["cluster_name"])
    assert j.status == "running" and str(j.params.get("cluster_id")) == str(cid)
    lanes.cancel(lane, cid)
    fails["n"] = 99
    k = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, "again", lane="fake")
    said = []
    cluster.submit(p, k, log=said.append)                       # never goes through: no exception, a line says so
    k = p.job(k.id)
    assert k.status == "running" and not k.params.get("cluster_id") and k.params.get("cluster_name")
    assert any("refused its id" in x for x in said)
    monkeypatch.setattr(cluster, "_cas", real)
    cluster.poll(p, force=True, **QUIET)                        # followed by its name
    (cid2,) = lanes.find(lane, k.params["cluster_name"])
    assert str(p.job(k.id).params.get("cluster_id")) == str(cid2)
    lanes.cancel(lane, cid2)


def test_a_job_the_cluster_holds_in_its_error_state_is_deleted_there_when_failed(tmp_path, monkeypatch):
    """SGE lists a job it could not start as Eqw: it was failed here and left in the cluster's queue. Released later
    (qmod -cj), it ran beside a Restart of the job in the same folder - the failure ended its following. It is
    deleted there first, and the failure keeps the cluster's reason (gone with the job)."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "300")
    monkeypatch.setattr(cluster, "GRACE_S", 0.0)
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    cluster.submit(p, j, **QUIET)
    cid = str(p.job(j.id).params["cluster_id"])
    real_status = lanes.status
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {
        i: dict(state="failed", reason="in the cluster's error state (Eqw)", raw="Eqw", held=True)
        for i in ids if str(i) == cid} or real_status(lane, ids))
    monkeypatch.setattr(lanes, "held_reason", lambda lane, i: "can't chdir to directory", raising=False)
    deleted = []
    real_cancel = lanes.cancel
    monkeypatch.setattr(lanes, "cancel", lambda lane, i: deleted.append(str(i)) or real_cancel(lane, i))
    for _ in range(3):
        cluster.poll(p, force=True, **QUIET)
        if p.job(j.id).status == "failed":
            break
    j = p.job(j.id)
    err = p.summary_of(j)["error"]
    assert j.status == "failed" and deleted == [cid], (j.status, err, deleted)
    assert "can't chdir" in err and "deleted from the cluster's queue" in err
    monkeypatch.undo()
    out = ("job_number:  77\nerror reason    1:          12/22/2026 10:00:01 [500:9] can't chdir to directory: /x\n"
           "scheduling info:   (none)\n")
    monkeypatch.setattr(lanes, "run_cmd", lambda cmd, **k: (0, out, "") if cmd == "qstat -j 77" else (1, "", ""))
    assert lanes.held_reason(dict(kind="sge"), "77").endswith("can't chdir to directory: /x")
    assert lanes.held_reason(dict(kind="slurm"), "77") == ""


def test_an_earlier_runs_started_json_is_not_adopted(tmp_path):
    """started.json names the run it belongs to: the id of the run before this submission (cluster_prev, recorded
    when the submission claimed the job) is never adopted, whatever the clocks say."""
    d = str(tmp_path)
    with open(os.path.join(d, "started.json"), "w", encoding="utf-8") as f:
        json.dump(dict(cluster_id="77", time=time.time()), f)
    now = time.time()
    assert cluster._started_id(d, dict(cluster_submitted=now - 1, cluster_prev=["77"])) is None
    assert cluster._started_id(d, dict(cluster_submitted=now - 1, cluster_prev=["76"])) == "77"
    assert cluster._started_id(d, dict(cluster_submitted=now + 90)) == "77"       # the node's clock 90 s behind
    assert cluster._started_id(d, dict(cluster_submitted=now + 3600)) is None     # an hour older: not this run's


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@pytest.mark.parametrize("kind", ["slurm", "lsf", "pbs", "sge"])
def test_the_dashboards_device_does_not_reach_the_node(tmp_path, kind):
    """bsub / sbatch copy the submitting environment: a dashboard with CELERIS_DEVICE=cpu ran the cluster check's jobs on
    the nodes' CPUs. The script unsets it before the lane's setup lines, which may set one."""
    for setup, dev in (("export PYTHONPATH=/x", "dev=\n"), ("export CELERIS_DEVICE=xpu", "dev=xpu\n")):
        lane = lanes.validate(_lane(kind=kind, setup=setup))
        text = lanes.render(lanes.template_of(lane), lanes.values(lane, "python -m celeris.cluster run x 1", "j", "log",
                                                                  str(tmp_path)))
        out = subprocess.run(["bash", "-c", text.split("python -m celeris.cluster")[0] + "\necho dev=$CELERIS_DEVICE"],
                             env=dict(os.environ, CELERIS_DEVICE="cpu"), capture_output=True, text=True)
        assert out.stdout.endswith(dev), (out.stdout, text)


def test_parts_blob_shape_votes_merged():
    """Each part of a split Pick starts from the submission's votes and adds its own: summed, the majority taken once
    SHAPE_VOTES are in (pipeline._vote_shape's rule)."""
    m = cluster.merged_shape_votes({"disk": 1}, [{"disk": 3, "ring": 1}, {"disk": 1, "ring": 4}, None])
    assert m == dict(shape_votes={"disk": 3, "ring": 5}, shape_voted=8, blob_shape="ring")
    assert cluster.merged_shape_votes({}, [{"disk": 3}, {"ring": 2}]) == dict(shape_votes={"disk": 3, "ring": 2},
                                                                              shape_voted=5, blob_shape="auto")
    # summed evidence (picking.SHAPE_RULE "evidence"): the micrographs counted are given, the larger sum chosen
    m = cluster.merged_shape_votes({"disk": 1.5, "ring": 1.0}, [{"disk": 4.5, "ring": 6.25}, {"disk": 3.0, "ring": 1.5}],
                                   n_start=2, n_parts=[6, 6])
    assert m == dict(shape_votes={"disk": 6, "ring": 6.75}, shape_voted=10, blob_shape="ring")
    assert cluster.merged_shape_votes({}, [{"disk": 40.0}, {"ring": 30.0}], 0, [3, 2])["blob_shape"] == "auto"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_movie_parts_merge_shape_votes(tmp_path, monkeypatch):
    """movie_parts=2: the finishing part's own params held only its share of a Pick's blob-shape votes (its
    micrographs' alone; each part below SHAPE_VOTES left the shape open). Merged: every micrograph's vote, the
    majority chosen (9 >= 8). (MotionCtf's unreadable stems were merged already: test_cluster.py.)"""
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    p, mc = _micrographs(tmp_path, n=9)
    lanes.save(p, _lane(movie_parts=2))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none",
                                                                     region_filter=False), lane="fake")
    sub = cluster.submit_ready(p, **QUIET)
    assert [x.id for x in sub] == [pk.id] and len(p.job(pk.id).params["cluster_ids"]) == 2
    (pk,) = _follow(p, [pk.id], timeout=300)
    assert pk.status == "finished", p.summary_of(pk)
    v = pk.params.get("shape_votes") or {}
    assert pk.params["shape_voted"] == 9 and pk.params["blob_shape"] == max(v, key=v.get), pk.params


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_parts_of_a_job_submitted_without_blob_shape_merge_their_votes(tmp_path, monkeypatch):
    """A Pick job recorded without blob_shape (made before the setting: it votes as auto), submitted with 7 of the 8
    votes in, split into 2 parts: each part's first micrograph completes the vote there and writes a chosen
    blob_shape into that part's params. The finishing part reads the submission's record (no blob_shape: auto), not
    its own chosen shape, so every part's votes are merged: 7 + 1 + 1 micrographs counted."""
    from celeris import pipeline as pl
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    p, mc = _micrographs(tmp_path, n=4)
    lanes.save(p, _lane(movie_parts=2))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none",
                                                                     region_filter=False), lane="fake")
    pk = p.job(pk.id)
    for k in ("blob_shape", "noise_floor", "min_score"):                # the record of an older job
        pk.params.pop(k, None)
    p.update_params(pk, settings_version=3, shape_votes={"disk 0.8": 7}, shape_voted=7)
    assert "blob_shape" not in p.job(pk.id).params and pl.SHAPE_VOTES == 8
    sub = cluster.submit_ready(p, **QUIET)
    assert [x.id for x in sub] == [pk.id] and len(p.job(pk.id).params["cluster_ids"]) == 2
    (pk,) = _follow(p, [pk.id], timeout=300)
    assert pk.status == "finished", p.summary_of(pk)
    v = pk.params.get("shape_votes") or {}
    assert pk.params["shape_voted"] == 9, pk.params                     # (one part's own: 8)
    assert pk.params["blob_shape"] == max(v, key=v.get), pk.params


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@pytest.mark.parametrize("kind", ["slurm", "lsf", "pbs", "sge"])
def test_scripts_for_a_project_path_with_spaces_and_quotes(tmp_path, kind):
    """{workdir} and {log} with spaces: the script parses (bash -n), its shell part runs in that folder (PBS's cd),
    and the scheduler's directives read back the exact paths (fakesched parses them as the schedulers do: double
    quotes group). A path with a quote (or any other character the shell reads) is refused: path_problem."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "fake_sched"))
    import fakesched
    wd = tmp_path / "my project data (copy)" / "jobs" / "007 x"
    wd.mkdir(parents=True)
    log = str(wd / "j007 cluster.log")
    lane = lanes.validate(_lane(kind=kind, setup="", gpus=1))
    text = lanes.render(lanes.template_of(lane), lanes.values(lane, "pwd > here.txt", "j", log, str(wd)))
    script = tmp_path / "s.sh"
    script.write_text(text, encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0, text
    lg, w, _, _ = fakesched.directives(text, kind)
    assert lg == log, text
    if w is not None:
        assert w == str(wd), text
    out = subprocess.run(["bash", str(script)], cwd=str(wd) if kind != "pbs" else str(tmp_path), capture_output=True,
                         text=True)
    assert out.returncode == 0, out.stderr
    assert (wd / "here.txt").read_text(encoding="utf-8").strip() == str(wd)
    for bad in ('a"b', "it's"):
        with pytest.raises(lanes.LaneError, match="cannot carry safely"):
            lanes.render(lanes.template_of(lane), lanes.values(lane, "x", "j", str(tmp_path / bad / "log"), str(wd)))


def test_the_wait_for_the_clusters_reason_runs_on_this_clock(tmp_path):
    """A node runner sent a signal writes exit.json at once; the scheduler's reason comes when it lists the job ended.
    The wait for it was measured from exit.json's "time" - the node's clock, which on the cluster was ~2 min off the login
    node's: a node behind gave no wait at all. It runs from when this process first saw the file."""
    d = str(tmp_path)
    with open(os.path.join(d, "exit.json"), "w", encoding="utf-8") as f:
        json.dump(dict(ok=False, error="Signalled: the node runner was sent SIGTERM (...)", time=time.time() - 600), f)
    now = time.time()
    running = dict(state="running")
    assert cluster._signalled_early(d, running, now)
    assert cluster._signalled_early(d, running, now + cluster.GRACE_S - 1)
    assert not cluster._signalled_early(d, running, now + cluster.GRACE_S + 1)
    assert not cluster._signalled_early(d, dict(state="failed"), now)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_an_earlier_runs_exit_json_is_not_this_runs(tmp_path, monkeypatch):
    """Between the claim of a submission and the removal of the last run's files, a poll read the last run's exit.json
    (and its catalog copy) as this run's ending. The claim now clears the cluster id: nothing is read before the new
    one is known."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    p.update_params(j, run_device="cluster", cluster_id="1", cluster_head=j.id, cluster_chain=[j.id],
                    cluster_lane="fake", cluster_state="ended")       # an earlier run's keys and files
    d = cluster.cluster_dir(j)
    os.makedirs(d, exist_ok=True)
    cluster._copy_catalog(p.db_path, os.path.join(d, "progress.db"))
    c = sqlite3.connect(os.path.join(d, "progress.db"))
    c.execute("UPDATE jobs SET status='failed' WHERE id=?", (j.id,))
    c.commit()
    c.close()
    cluster._write_json(os.path.join(d, "exit.json"), dict(ok=False, error="the last run's end", host="n"))
    real = cluster._split
    seen = []

    def split(project, chain, parts):                  # the queue's poll in the middle of the submission
        cluster.poll(project, force=True, **QUIET)
        seen.append(project.job(j.id).status)
        return real(project, chain, parts)
    monkeypatch.setattr(cluster, "_split", split)
    cluster.submit(p, j, **QUIET)
    assert seen == ["running"]
    (j,) = _follow(p, [j.id], timeout=180)
    assert j.status == "finished", p.summary_of(j)


# ------------------------------------------------------------------------------------------------- following
def _running(p, name="x", cid="99"):
    """A job marked running on lane "fake" as cluster job cid, its cluster folder made."""
    j = p.new_job("MaskCreate", dict(lane=dict(name="fake")), [], name)
    p.update_params(j, run_device="cluster", cluster_lane="fake", cluster_id=cid, cluster_head=j.id,
                    cluster_chain=[j.id], cluster_state="running")
    p.set_status(j, "running")
    os.makedirs(cluster.cluster_dir(j), exist_ok=True)
    return p.job(j.id)


def test_a_job_given_up_as_lost_finishes_when_its_exit_json_comes_late(tmp_path, monkeypatch):
    """The cluster stopped listing a job and its exit.json was not there after GRACE_S (a network mount showing it
    late): the job failed for good, though it had finished. Now it is watched (state lost, LOST_WATCH_S) and finished
    when the exit.json comes."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _running(p)
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {})          # not listed
    t0 = time.time()
    cluster._poll(p, cluster._groups(p), {}, True, QUIET["log"], False)

    real = time

    class Later:                                                       # GRACE_S on, as cluster.py's clock reads it
        time = staticmethod(lambda: t0 + cluster.GRACE_S + 1)
        sleep = staticmethod(real.sleep)
        perf_counter = staticmethod(real.perf_counter)
    monkeypatch.setattr(cluster, "time", Later)
    cluster._poll(p, cluster._groups(p), {}, True, QUIET["log"], False)
    monkeypatch.setattr(cluster, "time", time)
    j = p.job(j.id)
    assert j.status == "failed" and j.params["cluster_state"] == "lost" and "no longer lists" in p.summary_of(j)["error"]
    d = cluster.cluster_dir(j)
    cluster._copy_catalog(p.db_path, os.path.join(d, "progress.db"))
    c = sqlite3.connect(os.path.join(d, "progress.db"))
    c.execute("UPDATE jobs SET status='finished' WHERE id=?", (j.id,))
    c.commit()
    c.close()
    cluster._write_json(os.path.join(d, "exit.json"), dict(ok=True, error="", host="n", time=time.time()))
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {})
    cluster.poll(p, force=True, **QUIET)
    cluster.poll(p, force=True, **QUIET)
    j = p.job(j.id)
    assert j.status == "finished" and j.params["cluster_state"] == "ended" and "error" not in p.summary_of(j)
    assert "no longer lists" in j.params["cluster_reattached"]["error"]


def test_one_process_follows_a_projects_cluster_jobs(tmp_path, monkeypatch):
    """Two dashboards (or a dashboard and a waiting script) on one project both resubmitted a stuck job and both
    finished it. A lease (.cluster_follower.json) lets one follow; another takes over when the holder's lease is old
    or its process (on this host) has ended."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    _running(p)
    asked = []
    monkeypatch.setattr(lanes, "status", lambda lane, ids: asked.append(ids) or {"99": dict(state="running", where="n")})
    f = os.path.join(p.root, ".cluster_follower.json")
    cluster._write_json(f, dict(host="another-host", pid=1, t=time.time()))
    assert cluster.poll(p, force=True, **QUIET) == {} and asked == []
    cluster._write_json(f, dict(host="another-host", pid=1, t=time.time() - cluster.LEASE_S - 1))
    cluster.poll(p, force=True, **QUIET)
    assert len(asked) == 1 and json.load(open(f, encoding="utf-8"))["pid"] == os.getpid()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    cluster._write_json(f, dict(host=socket.gethostname(), pid=dead.pid, t=time.time()))
    cluster.poll(p, force=True, **QUIET)                              # (its process has ended: taken over at once)
    assert len(asked) == 2


def test_ingest_keeps_what_this_machine_owns(tmp_path):
    """A node's copy put back the threshold the user had changed on the dashboard while the job ran there (the node
    never saw it), and the Live session's keys."""
    p = Project(str(tmp_path / "prj"))
    j = _running(p)
    snap = str(tmp_path / "snap.db")
    cluster._copy_catalog(p.db_path, snap)
    p.update_params(p.job(j.id), threshold=0.5, threshold_rev=3, live_paused=True)
    c = sqlite3.connect(snap)
    prm = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0])
    prm.update(threshold=0.2, threshold_rev=1, blob_shape="disk")
    c.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(prm), j.id))
    c.commit()
    c.close()
    cluster.ingest(p, [j.id], snap)
    got = p.job(j.id).params
    assert got["threshold"] == 0.5 and got["threshold_rev"] == 3 and got["live_paused"] is True
    assert got["blob_shape"] == "disk"                               # (what the node decided comes in)


def test_a_failures_reason_survives_the_node_rewriting_the_summary(tmp_path):
    """"Crashes and stops without the error": the dashboard wrote the reason into summary.json, then the node, still
    running, wrote the job's summary without it. The reason is also kept in cluster_error, which only this machine
    writes, and the job page shows it when the summary has none."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    p = Project(str(tmp_path / "prj"))
    j = _running(p)
    cluster._fail(p, [j], "cluster job 99 the cluster no longer lists it", **QUIET)
    j = p.job(j.id)
    assert j.status == "failed" and "no longer lists" in j.params["cluster_error"]
    p.write_summary(j, dict(progress=dict(movies_done=3)))           # the node's write, after ours
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    got = c.get("/api/project/job", params=dict(job=j.name)).json()
    assert "no longer lists" in (got.get("error") or ""), got.get("error")


def test_catalog_copy_maps_only_movies_under_the_folder(tmp_path):
    """A lane's path_map moves the movie paths of the node's catalog copy that lie under its folder. It matched them by
    SQL LIKE, where '_' is any one character and letters match either case: /data/em_1 -> /node/em_1 also moved
    /data/emX1/... and /DATA/em_1/... onto /node/em_1/... - movies the node then read from the wrong file or none."""
    p = Project(str(tmp_path / "prj"))
    paths = ["/data/em_1/a.tif", "/data/emX1/b.tif", "/DATA/em_1/c.tif", "/data/em_10/d.tif"]
    with p._db() as c:
        c.executemany("INSERT INTO movies (path, stem, subdir, fingerprint, import_job, added) VALUES (?,?,?,?,?,?)",
                      [(x, f"s{k}", "", f"f{k}", 0, 0.0) for k, x in enumerate(paths)])
    dst = str(tmp_path / "copy.db")
    cluster._copy_catalog(p.db_path, dst, dict(path_map=[["/data/em_1", "/node/em_1"]]))
    with sqlite3.connect(dst) as c:
        got = [r[0] for r in c.execute("SELECT path FROM movies ORDER BY id")]
    assert got == ["/node/em_1/a.tif", "/data/emX1/b.tif", "/DATA/em_1/c.tif", "/data/em_10/d.tif"]


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGUSR2"), reason="no SIGUSR2 (Windows)")
def test_a_signal_before_the_run_is_held_for_it():
    """From started.json to the run's try the node runner holds its ending signals (cluster._hold_signals): one sent the
    moment started.json appears - a dashboard cancelling at once - is delivered as the run starts, ends it through the
    handler (exit.json, the last catalog copy), and never kills the runner before its handler was set or outside its
    try (test_a_node_sent_sigterm_reports_and_keeps_its_work waited 60 s for exit.json on a loaded machine)."""
    import signal
    sig = signal.SIGUSR2
    keep = {s: signal.getsignal(s) for s in cluster._signals()}
    try:
        cluster._catch_signals()
        cluster._hold_signals(True)
        os.kill(os.getpid(), sig)                 # (held: no exception here)
        time.sleep(0.05)
        with pytest.raises(cluster.Signalled, match="was sent SIGUSR2"):
            cluster._hold_signals(False)
    finally:
        cluster._HELD.update(on=False, sig=None)
        for s, h in keep.items():
            signal.signal(s, h)


# ------------------------------------------------------------------------------- a submission whose answer was lost
def _lost_job(tmp_path, **lane):
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(**lane))
    r = _refinement(p)
    return p, scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")


def _sched_jobs(tmp_path):
    d = str(tmp_path / "sched")
    return [f for f in (os.listdir(d) if os.path.isdir(d) else []) if f.endswith(".json") and f[:-5].isdigit()]


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_submission_whose_answer_was_lost_is_found_by_name(tmp_path, monkeypatch):
    """sbatch took the job and reported "Socket timed out on send/recv operation" (exit 1): the job was failed here
    "the cluster did not take the job", ran there followed by nobody, wrote into the failed job's folder, and Restart
    submitted it a second time beside it. The cluster is now asked for the job by its name: its id is recorded."""
    p, j = _lost_job(tmp_path)
    monkeypatch.setenv("FAKE_SCHED_LOST", "1")
    cluster.submit(p, j, **QUIET)
    monkeypatch.delenv("FAKE_SCHED_LOST")
    j = p.job(j.id)
    assert j.status == "running" and j.params.get("cluster_id"), (j.status, p.summary_of(j))
    assert len(_sched_jobs(tmp_path)) == 1
    (j,) = _follow(p, [j.id], timeout=180)
    assert j.status == "finished" and j.find("mask.mrc"), p.summary_of(j)
    assert len(_sched_jobs(tmp_path)) == 1                     # (submitted once)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_lost_answer_with_no_job_on_the_cluster_is_a_refusal(tmp_path, monkeypatch):
    """The same message when the cluster did not take the job: it lists none of that name FIND_SETTLE_S after the
    submission (as poll believes it), so the job fails as not submitted (nothing can be running: running it again is
    safe). Before that it stays "submitting": a scheduler that answered late may list it a moment later (next test)."""
    monkeypatch.setattr(cluster, "FIND_AGAIN_S", 0.0)
    p, j = _lost_job(tmp_path)
    monkeypatch.setenv("FAKE_SCHED_LOST", "refused")
    cluster.submit(p, j, **QUIET)
    j = p.job(j.id)
    assert j.status == "running" and not j.params.get("cluster_id")
    monkeypatch.setattr(cluster, "FIND_SETTLE_S", 0.0)
    cluster.poll(p, force=True, **QUIET)
    j = p.job(j.id)
    assert j.status == "failed" and not j.params.get("cluster_id")
    err = p.summary_of(j)["error"]
    assert "not submitted" in err and "lists no job named" in err and "Socket timed out" in err
    assert j.params.get("cluster_state") == "failed" and cluster.before_rerun(p, j.id, **QUIET) is None


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_lost_answer_whose_job_is_listed_late_is_followed(tmp_path, monkeypatch):
    """The submit command's answer was lost and the cluster listed the job only after the two asks FIND_AGAIN_S apart
    (a busy scheduler): the job was failed at once "not submitted" while the cluster held it - it ran followed by
    nobody. It stays "submitting" and poll, which believes "no job of that name" only after FIND_SETTLE_S, follows
    it."""
    monkeypatch.setattr(cluster, "FIND_AGAIN_S", 0.0)
    p, j = _lost_job(tmp_path)
    real = lanes.find
    monkeypatch.setattr(lanes, "find", lambda lane, name: [])     # (not listed yet)
    monkeypatch.setenv("FAKE_SCHED_LOST", "1")
    cluster.submit(p, j, **QUIET)
    monkeypatch.delenv("FAKE_SCHED_LOST")
    j = p.job(j.id)
    assert j.status == "running" and not j.params.get("cluster_id"), p.summary_of(j)
    monkeypatch.setattr(lanes, "find", real)                      # listed now
    cluster.poll(p, force=True, **QUIET)
    j = p.job(j.id)
    assert j.status == "running" and j.params.get("cluster_id")
    (j,) = _follow(p, [j.id], timeout=180)
    assert j.status == "finished" and j.find("mask.mrc"), p.summary_of(j)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_lost_answer_on_a_lane_that_cannot_be_asked_by_name_waits_for_the_node(tmp_path, monkeypatch):
    """A lane with its own submit command (the kind's "list by name" command may not run where its jobs are): the job
    stays "submitting" - not failed - and is followed from the id its node writes into started.json."""
    p, j = _lost_job(tmp_path, submit="sbatch {script} >/dev/null; echo 'sbatch: error: Batch job submission failed: "
                                      "Socket timed out on send/recv operation' >&2; exit 1")
    cluster.submit(p, j, **QUIET)
    j = p.job(j.id)
    assert j.status == "running" and not j.params.get("cluster_id")
    assert j.params.get("cluster_state") == "submitting" and "answer was lost" in j.params.get("cluster_submit_unknown", "")
    assert scheduler.next_job(p, where="cluster") is None       # (never submitted again beside it)
    (j,) = _follow(p, [j.id], timeout=180)
    assert j.status == "finished" and j.params["cluster_id"] and j.find("mask.mrc"), p.summary_of(j)
    assert len(_sched_jobs(tmp_path)) == 1


def test_a_lost_answer_nothing_follows_up_says_where_to_look_and_a_late_start_is_followed(tmp_path, monkeypatch):
    """No way to ask by name and no word from a node within SUBMIT_TIMEOUT_S: failed with the job's name on the cluster
    (it may still be queued there) - a clear refusal by the scheduler still fails at once - and when its node reports
    after all, the job is followed again instead of being run twice."""
    p, j = _lost_job(tmp_path, submit=": {script}; echo 'ssh: connect to host login port 22: Connection timed out' "
                                      ">&2; exit 255")
    cluster.submit(p, j, **QUIET)
    assert p.job(j.id).status == "running" and p.job(j.id).params.get("cluster_state") == "submitting"
    monkeypatch.setattr(cluster, "SUBMIT_TIMEOUT_S", 0.0)
    time.sleep(0.05)
    cluster.poll(p, force=True, **QUIET)
    j = p.job(j.id)
    err = p.summary_of(j)["error"]
    assert j.status == "failed" and j.params.get("cluster_state") == "unknown"
    assert "answer was lost" in err and p.job(j.id).params["cluster_name"] in err and "cancel it" in err
    # it was queued there after all and starts now: its node's started.json (this attempt's) names its cluster job
    d = cluster.cluster_dir(j)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "started.json"), "w", encoding="utf-8") as f:
        json.dump(dict(cluster_id="4242", time=time.time(), attempt=j.params["cluster_attempt"], host="n1"), f)
    back = cluster.before_rerun(p, j.id, **QUIET)
    assert back is not None and back.status == "running" and back.params["cluster_id"] == "4242"
    # a refusal the scheduler states is a failure at once, as before
    lanes.save(p, _lane(name="no", submit=": {script}; echo 'sbatch: error: invalid partition specified: gpu' >&2; exit 1"))
    r2 = _refinement(p, seed=1)
    k = scheduler.queue_job(p, "MaskCreate", dict(map=r2.id), {}, lane="no")
    cluster.submit(p, k, **QUIET)
    k = p.job(k.id)
    assert k.status == "failed" and "did not take the job" in p.summary_of(k)["error"] and "invalid partition" in p.summary_of(k)["error"]


# ------------------------------------------------------------- stopped, or cut off, with no cluster id recorded
def _sched_states(tmp_path):
    d = str(tmp_path / "sched")
    return {f[:-5]: json.load(open(os.path.join(d, f), encoding="utf-8"))["state"] for f in _sched_jobs(tmp_path)}


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_chain_member_claimed_then_cut_off_is_not_running_for_ever(tmp_path, monkeypatch):
    """The dashboard ended after a submission claimed the jobs of its chain and before it wrote their keys: a member
    was "running" on the cluster with no submission time, so every poll read its age as 0 and nothing ever ended it
    (the reaper of this machine's jobs leaves cluster jobs alone). The claim records the time: it fails as cut off."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(pack=True, chain=5))
    r = _refinement(p)
    a = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    b = scheduler.queue_job(p, "MaskCreate", dict(map=a.id), {}, lane="fake")

    def cut(*x, **k):
        raise KeyboardInterrupt("the dashboard ended here")
    real = cluster.salvage
    monkeypatch.setattr(cluster, "salvage", cut)
    t0 = time.time()
    with pytest.raises(KeyboardInterrupt):
        cluster.submit(p, a, **QUIET)
    monkeypatch.setattr(cluster, "salvage", real)
    b = p.job(b.id)
    assert p.job(a.id).status == b.status == "running" and b.params["run_device"] == "cluster"
    assert t0 - 1 <= float(b.params.get("cluster_submitted") or 0) <= time.time()
    monkeypatch.setattr(cluster, "SUBMIT_TIMEOUT_S", 0.0)
    time.sleep(0.05)
    cluster.poll(p, force=True, **QUIET)
    assert p.job(a.id).status == "failed" and p.job(b.id).status == "failed", p.summary_of(p.job(b.id))
    assert "did not finish" in p.summary_of(p.job(b.id))["error"]


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_stop_after_a_lost_answer_cancels_the_job_the_cluster_took(tmp_path, monkeypatch):
    """The submit command reached the scheduler, its answer was lost and the cluster could not be asked by name at
    that moment: the job waited as "submitting". Stop then marked it cancelled with no cluster id to cancel, and the
    cluster job ran followed by nobody, into the stopped job's folder. Stop now asks the cluster by the submission's
    name and cancels what it lists."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p, j = _lost_job(tmp_path)
    monkeypatch.setenv("FAKE_SCHED_LOST", "1")
    real = lanes.find
    monkeypatch.setattr(lanes, "find", lambda lane, name: None)     # (the login dropped: no answer by name either)
    cluster.submit(p, j, **QUIET)
    monkeypatch.setattr(lanes, "find", real)
    monkeypatch.delenv("FAKE_SCHED_LOST")
    j = p.job(j.id)
    assert j.status == "running" and not j.params.get("cluster_id") and j.params["cluster_state"] == "submitting"
    assert list(_sched_states(tmp_path).values()) == ["PENDING"]    # the cluster took it
    scheduler.stop(p, j)
    j = p.job(j.id)
    (cid, st), = _sched_states(tmp_path).items()
    assert st == "CANCELLED" and j.status == "cancelled"
    assert f"cluster job {cid} cancelled" in p.summary_of(j)["error"] and not j.params.get(cluster.STOP_UNKNOWN)
    assert cid in j.params["cluster_prev"]                          # (never adopted by a later submission)
    assert cluster.poll(p, force=True, **QUIET) == {} and cluster._stopped_unrecorded(p) == []


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_stop_after_a_lost_answer_is_settled_by_poll(tmp_path, monkeypatch):
    """The same on a lane that cannot be asked by name (its own submit command), and where the name is not listed yet
    at the stop: the stopped job is kept in poll's view - the cluster job is cancelled when its node's started.json
    names it, or when the cluster lists the name - and a cluster that lists nothing settles it."""
    # 1. no way to ask by name, its node runner started: started.json names the cluster job, Stop cancels it
    lost = ("sbatch {script} >/dev/null; echo 'sbatch: error: Batch job submission failed: Socket timed out on "
            "send/recv operation' >&2; exit 1")
    p, j = _lost_job(tmp_path, submit=lost)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "0.3")
    cluster.submit(p, j, **QUIET)
    j = p.job(j.id)
    assert j.status == "running" and not j.params.get("cluster_id")
    sj = os.path.join(cluster.cluster_dir(j), "started.json")
    _wait(lambda: os.path.exists(sj), what="the node runner")
    scheduler.stop(p, j)
    j = p.job(j.id)
    assert j.status == "cancelled" and not j.params.get(cluster.STOP_UNKNOWN), j.params
    assert j.params["cluster_stopped_ids"] == list(_sched_states(tmp_path))
    assert "cancelled)" in p.summary_of(j)["error"]
    _wait(lambda: list(_sched_states(tmp_path).values()) == ["CANCELLED"], timeout=30, what="the cancel")
    # 1b. the same, stopped before its node runner starts: the submission's catalog copy is gone, so the cluster job
    # ends at once when it starts, with nothing written into the stopped job's folder; then nothing is looked for
    # (pending until the stop is done: a fixed 1.5 s ran out before the stop on a loaded machine)
    go = tmp_path / "start_1b"
    monkeypatch.setenv("FAKE_SCHED_PENDING", f"@{go}")
    r1 = _refinement(p, seed=5)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r1.id), {}, lane="fake")
    cluster.submit(p, j, **QUIET)
    scheduler.stop(p, p.job(j.id))
    go.write_text("")
    j = p.job(j.id)
    assert j.status == "cancelled" and j.params.get(cluster.STOP_UNKNOWN), j.params
    assert "is cancelled as soon as" in p.summary_of(j)["error"]
    _wait(lambda: sorted(_sched_states(tmp_path).values())[-1] not in ("PENDING", "RUNNING"), timeout=60,
          what="the cluster job to end by itself")
    assert not os.path.exists(os.path.join(cluster.cluster_dir(j), "started.json"))
    assert not [n for n in os.listdir(os.path.dirname(cluster.cluster_dir(j))) if n.endswith(".mrc")]
    lines = []
    cluster.poll(p, force=True, log=lines.append)
    assert p.job(j.id).params.get(cluster.STOP_UNKNOWN)             # (a submit command may still be on its way)
    with pytest.raises(ValueError, match="stopped while it was being submitted"):       # not run again meanwhile:
        scheduler.restart_in_place(p, j.id)                         # Restart would clear its folder, Resume submit a
    with pytest.raises(ValueError, match="stopped while it was being submitted"):       # second job beside the first
        cluster.before_rerun(p, p.job(j.id))
    for delete in (p.delete_job, p.delete_tree):                    # nor deleted: the search would end with its row
        with pytest.raises(ValueError, match="is not deleted before that"):
            delete(j.id)
    assert p.job(j.id).status == "cancelled" and os.path.isdir(os.path.dirname(cluster.cluster_dir(j)))
    settle = cluster.FIND_SETTLE_S
    monkeypatch.setattr(cluster, "FIND_SETTLE_S", 0.0)
    time.sleep(0.05)
    cluster.poll(p, force=True, log=lines.append)
    monkeypatch.setattr(cluster, "FIND_SETTLE_S", settle)
    j = p.job(j.id)
    assert j.status == "cancelled" and not j.params.get(cluster.STOP_UNKNOWN), lines
    assert scheduler.replace_refusal(p, j) is None
    n0 = len(_sched_states(tmp_path))
    # 2. asked by name, listed only after the stop: poll cancels it; nothing listed: settled after 2 FIND_SETTLE_S
    lanes.save(p, _lane(name="byname"))
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    r2 = _refinement(p, seed=1)
    k = scheduler.queue_job(p, "MaskCreate", dict(map=r2.id), {}, lane="byname")
    real = lanes.find
    monkeypatch.setattr(lanes, "find", lambda lane, name: [])       # (not listed yet)
    monkeypatch.setattr(cluster, "FIND_AGAIN_S", 0.0)
    monkeypatch.setenv("FAKE_SCHED_LOST", "1")
    real_script = cluster._submit_script

    def cut(*a, **kw):
        try:
            real_script(*a, **kw)
        except lanes.LaneError:
            pass
        raise KeyboardInterrupt("the dashboard ended here")
    monkeypatch.setattr(cluster, "_submit_script", cut)
    with pytest.raises(KeyboardInterrupt):
        cluster.submit(p, k, **QUIET)
    monkeypatch.setattr(cluster, "_submit_script", real_script)
    monkeypatch.delenv("FAKE_SCHED_LOST")
    k = p.job(k.id)
    assert k.status == "running" and not k.params.get("cluster_id")
    scheduler.stop(p, k)
    k = p.job(k.id)
    assert k.status == "cancelled" and k.params.get(cluster.STOP_UNKNOWN)
    monkeypatch.setattr(lanes, "find", real)                        # the cluster lists it now
    cluster.poll(p, force=True, **QUIET)
    k = p.job(k.id)
    states = _sched_states(tmp_path)
    assert states[k.params["cluster_stopped_ids"][0]] == "CANCELLED" and not k.params.get(cluster.STOP_UNKNOWN)
    assert list(states.values()).count("CANCELLED") == 2 and len(states) == n0 + 1
    # 3. nothing there: asked until 2 FIND_SETTLE_S after the stop, then no longer
    r3 = _refinement(p, seed=2)
    m = scheduler.queue_job(p, "MaskCreate", dict(map=r3.id), {}, lane="byname")
    p.update_params(m, run_device="cluster", cluster_lane="byname", cluster_state="submitting",
                    cluster_submitted=time.time(), cluster_attempt="abc")
    p.set_status(m, "running")
    scheduler.stop(p, p.job(m.id))
    assert p.job(m.id).params.get(cluster.STOP_UNKNOWN) and cluster._stopped_unrecorded(p)
    cluster.poll(p, force=True, **QUIET)
    assert p.job(m.id).params.get(cluster.STOP_UNKNOWN)             # (a submit command may still be on its way)
    monkeypatch.setattr(cluster, "FIND_SETTLE_S", 0.0)
    time.sleep(0.05)
    cluster.poll(p, force=True, **QUIET)
    assert not p.job(m.id).params.get(cluster.STOP_UNKNOWN) and cluster._stopped_unrecorded(p) == []
    assert p.job(m.id).status == "cancelled" and len(_sched_states(tmp_path)) == n0 + 1


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_stop_that_read_the_job_before_its_id_was_recorded_cancels_it(tmp_path, monkeypatch):
    """Stop read the job while it was being submitted (no cluster id); the submission then recorded its id and found
    the job still running (its own check for a stop), and Stop went on to mark it cancelled: the cluster job ran
    followed by nobody. Stop reads the id again before it gives up on one."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p, j = _lost_job(tmp_path)
    real_cancel = cluster._cancel_unrecorded
    real_submit = lanes.submit
    stopped = []

    def submit(lane, script):
        cid = real_submit(lane, script)

        def late(project, head, *a, **k):                           # (after Stop read the job, before it asked)
            project.update_params(project.job(head.id), cluster_id=cid, cluster_state="pending")
            return real_cancel(project, head, *a, **k)
        monkeypatch.setattr(cluster, "_cancel_unrecorded", late)
        scheduler.stop(p, j)
        stopped.append(cid)
        monkeypatch.setattr(lanes, "cancel", lambda lane, c: None)  # (the submission's own cancel: not counted on)
        return cid
    monkeypatch.setattr(lanes, "submit", submit)
    cluster.submit(p, j, **QUIET)
    assert p.job(j.id).status == "cancelled" and _sched_states(tmp_path) == {stopped[0]: "CANCELLED"}
    assert not p.job(j.id).params.get(cluster.STOP_UNKNOWN)


def test_the_cluster_job_name_keeps_the_job_number_and_names_the_project(tmp_path):
    """Asked by name, a lost submission is adopted or cancelled: the name is one submission's of one job of one
    project. A project folder with a long name had the job number cut off (60 characters kept), so every job of the
    project had one name; two projects in folders of the same name had the same names per job number (and 6 hex of
    the path collided for /data/lab6100/prj and /data/lab10312/prj); a job stopped and submitted again had the
    stopped submission's name. A link to the project names it as its folder does."""
    import hashlib
    from celeris.project import Job
    assert hashlib.sha1(b"/data/lab6100/prj").hexdigest()[:6] == hashlib.sha1(b"/data/lab10312/prj").hexdigest()[:6]
    j = Job(7, "MaskCreate", "007_MaskCreate_x", "x", {}, [], "queued", "")
    P = lambda root: type("P", (), dict(root=str(root)))()                  # noqa: E731
    assert cluster._job_name(P("/data/lab6100/prj"), j) != cluster._job_name(P("/data/lab10312/prj"), j)
    names = set()
    for root in ("a/" + "long_" * 14, "b/" + "long_" * 14, "a/prj", "b/prj"):
        os.makedirs(tmp_path / root)
        for k in (None, 3):
            for att in ("0123456789ab", "ba9876543210.aaaaaa"):
                n = cluster._job_name(P(tmp_path / root), j, k, att)
                assert lanes.job_name(n) == n and len(n) <= 60, n
                assert n.endswith(f"_007_{att[:6]}" + ("" if k is None else "_p03")), n
                names.add(n)
    assert len(names) == 16
    assert cluster._job_name(P(tmp_path / "b/prj"), j).startswith("celeris_prj_")
    os.symlink(tmp_path / "b/prj", tmp_path / "alias")
    assert cluster._job_name(P(tmp_path / "alias"), j, None, "x1") == cluster._job_name(P(tmp_path / "b/prj"), j, None, "x1")
    # the name kept with the job is the one asked for; a job submitted before names were kept: the old form
    p = type("P", (), dict(root=str(tmp_path / "b/prj"), job=lambda self, i: j))()
    assert cluster._name_of(p, j, 2, {"cluster_name": "celeris_prj_abc_007_x1"}) == "celeris_prj_abc_007_x1_p02"
    assert cluster._name_of(p, j, None, {}) == "celeris_prj_007" and cluster._name_of(p, j, 1, {}) == "celeris_prj_007_p01"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_path_the_shell_would_read_never_reaches_a_script_or_command(tmp_path):
    """A submit script is shell text from a template of the user's. A project folder named with a double quote,
    $(...) or a backquote ran commands on the node - or, through a submit command of the lane's own, on this machine -
    as the submitting user, wherever the template had the path in a place quoting does not hold: quotes of its own,
    a heredoc, `...`, $(...) inside double quotes, bash -c "{command}", sbatch "{script}". Escaping per place cannot
    cover them all: such a path is refused; a path with spaces still works where the template quotes it or not."""
    templates = ('cd "{workdir}"', "cd '{workdir}'", "cd {workdir}", 'x="$(ls {workdir})"', "x=`ls {workdir}`",
                 "cat <<EOF\n{workdir}\nEOF", "cat > {log} <<'EOF'\nx\nEOF", '#SBATCH --chdir="{workdir}"',
                 "#BSUB -o {log}", "echo $'{log}'")
    for bad in ('a"; touch INJECTED; "b', "a$(touch SUB)", "a`touch BQ`", "a\\b", "it's", "a;b", "a|b", "a&b",
                "a<b", "a>b", "a*b", "a\nb", "a\tb", "a#b", "a!b", "a~b", "a{b}", "a[b]", "a?b"):
        for t in templates:
            with pytest.raises(lanes.LaneError, match="cannot carry safely"):
                lanes.render(t, dict(workdir=f"/p/{bad}", log=f"/p/{bad}/l.log"))
        with pytest.raises(lanes.LaneError, match="cannot carry safely"):
            lanes._fill('sbatch "{script}"', script=f"/p/{bad}/s.sh")
        assert lanes.path_problem(f"/p/{bad}")
    # the node command ({command}) names the project folder: refused there as well
    p = Project(str(tmp_path / "a$(touch SUB)"))
    j = p.new_job("MaskCreate", {}, [], "x")
    with pytest.raises(lanes.LaneError, match="project folder"):
        cluster.node_command(lanes.validate(_lane()), p, j, [j])
    # spaces (and the other plain characters) go on working, quoted for their place
    wd = tmp_path / "my data (copy)+50% @home, v1.2=x"
    wd.mkdir()
    text = lanes.render('cd "{workdir}" && pwd > "{workdir}/dq.txt"\ncd \'{workdir}\' && pwd > \'{log}\'\n'
                        'cd {workdir} && pwd > {workdir}/un.txt\n', dict(workdir=str(wd), log=str(wd / "sq.txt")))
    out = subprocess.run(["bash", "-c", text], cwd=str(tmp_path), capture_output=True, text=True)
    assert out.returncode == 0, (out.stderr, text)
    assert sorted(os.listdir(wd)) == ["dq.txt", "sq.txt", "un.txt"], text
    assert {(wd / n).read_text(encoding="utf-8").strip() for n in os.listdir(wd)} == {str(wd)}
    assert lanes.render('#SBATCH --output="{log}"', dict(log="/p/a b/l")) == '#SBATCH --output="/p/a b/l"'
    assert lanes._fill('sbatch "{script}"', script="/p/a/s.sh") == 'sbatch "/p/a/s.sh"'
    assert not os.path.exists(tmp_path / "SUB")


def test_slurm_states_of_a_job_the_cluster_still_holds():
    """RESV_DEL_HOLD / SPECIAL_EXIT (held in the queue) and STOPPED (its processes stopped, the allocation kept) were
    read as failed: the job was failed here while the cluster kept it."""
    got = lanes.parse_slurm("1|RESV_DEL_HOLD|(Reservation)\n2|SPECIAL_EXIT|(JobHeldUser)\n3|STOPPED|n1\n4|NODE_FAIL|n1\n"
                            "5|PREEMPTED|n1\n6|OUT_OF_MEMORY|n1\n7|PENDING|(Priority)")
    assert [got[str(i)]["state"] for i in range(1, 8)] == ["pending", "pending", "running", "failed", "failed",
                                                           "failed", "pending"]
    assert got["6"]["reason"] == "stopped by the cluster: out of memory" and got["4"]["reason"] == "its node failed"


def test_a_percent_sign_in_the_path_of_a_slurm_log(tmp_path):
    """sbatch fills %j, %x ... in --output: a project folder named "run%j" (or "50%") had its cluster log written to
    another file than the one the job page reads. A % of the path is written %%; other schedulers' lines and the
    shell text keep the path as it is."""
    log = "/data/50%x run/jobs/007/j007_cluster.log"
    lane = lanes.validate(_lane(kind="slurm", setup=""))
    text = lanes.render(lanes.template_of(lane), lanes.values(lane, "true", "j", log, "/data/50%x run/jobs/007"))
    assert '#SBATCH --output="/data/50%%x run/jobs/007/j007_cluster.log"' in text.splitlines(), text
    assert '#SBATCH --chdir="/data/50%x run/jobs/007"' in text.splitlines()          # (no patterns there)
    assert lanes.render("#SBATCH --output={log}\necho {log}", dict(log="/d/a%j/l")) == "#SBATCH --output=/d/a%%j/l\necho /d/a%j/l"
    lsf = lanes.validate(_lane(kind="lsf", setup=""))
    assert '#BSUB -o "/data/50%x run/jobs/007/j007_cluster.log"' in lanes.render(
        lanes.template_of(lsf), lanes.values(lsf, "true", "j", log, "/d")).splitlines()


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_stop_cancels_this_accounts_job_of_the_whole_name_only(tmp_path, monkeypatch):
    """Asked by name with no user named, the cluster lists every user's jobs of that name: a job of another account
    with the same name (a copy of the project folder elsewhere, a colliding tag) was cancelled by an account allowed
    to (an administrator), or its refused cancel kept the stop unsettled. Only this account's jobs are asked for, and a
    line of another name is never taken."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p, j = _lost_job(tmp_path)
    monkeypatch.setenv("FAKE_SCHED_LOST", "1")
    real = lanes.find
    monkeypatch.setattr(lanes, "find", lambda lane, name: None)
    cluster.submit(p, j, **QUIET)
    monkeypatch.setattr(lanes, "find", real)
    monkeypatch.delenv("FAKE_SCHED_LOST")
    (mine,) = _sched_states(tmp_path)
    d = str(tmp_path / "sched")
    rec = json.load(open(os.path.join(d, mine + ".json"), encoding="utf-8"))
    json.dump(dict(rec, id=int(mine) + 500, user="another_account"),
              open(os.path.join(d, f"{int(mine) + 500}.json"), "w", encoding="utf-8"))
    scheduler.stop(p, p.job(j.id))
    assert _sched_states(tmp_path) == {mine: "CANCELLED", str(int(mine) + 500): "PENDING"}
    assert p.job(j.id).params["cluster_stopped_ids"] == [mine]
    lane = lanes.get(p, "fake")
    for kind in ("slurm", "lsf", "pbs"):
        assert '-u "$(id -un)"' in lanes.FIND[kind]
    monkeypatch.setattr(lanes, "run_cmd", lambda *a, **k: (0, "12|celeris_x_007\n13|celeris_x_0071\n14|other\n", ""))
    assert lanes.find(lane, "celeris_x_007") == ["12"]


def _stopped_without_id(p, seed, **params):
    r = _refinement(p, seed=seed)
    m = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    p.update_params(m, **dict(dict(run_device="cluster", cluster_lane="fake", cluster_state="submitting",
                                   cluster_submitted=time.time(), cluster_attempt="abcdef012345",
                                   cluster_name=f"celeris_prj_0123456789ab_{m.id:03d}_abcdef",
                                   **{cluster.STOP_UNKNOWN: time.time()}), **params))
    p.set_status(m, "cancelled")
    return p.job(m.id)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_poll_that_read_a_stopped_job_does_not_cancel_its_new_submission(tmp_path, monkeypatch):
    """poll read a job stopped with no cluster id; the job was then submitted again; the poll went on, read the new
    submission's recorded id as "recorded since" and cancelled it. Only the submission the caller read is touched,
    and the cluster is asked for that submission's name."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    stale = _stopped_without_id(p, 0)
    p.set_status(p.job(stale.id), "queued")                         # run again: a new submission, with its id
    cluster.submit(p, p.job(stale.id), **QUIET)
    j = p.job(stale.id)
    assert j.status == "running" and j.params["cluster_id"] and j.params["cluster_attempt"] != "abcdef012345"
    assert j.params["cluster_name"] != stale.params["cluster_name"]
    assert not j.params.get(cluster.STOP_UNKNOWN)                   # (the claim ends the search for the old one)
    assert cluster._cancel_unrecorded(p, stale, **QUIET) == (True, [])
    assert _sched_states(tmp_path) == {j.params["cluster_id"]: "PENDING"}
    assert p.job(j.id).status == "running" and not p.job(j.id).params.get("cluster_stopped_ids")


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_stop_between_the_claim_and_the_submission_is_not_written_over(tmp_path, monkeypatch):
    """Stop pressed after the submission claimed the job and before it wrote its keys: the submitter marked the job
    running again and submitted it - the user's stop was lost. Nothing is submitted, the job stays stopped."""
    p, j = _lost_job(tmp_path)
    real = cluster._claim_rest

    def claim_then_stop(project, head, *a, **k):
        out = real(project, head, *a, **k)
        scheduler.stop(project, project.job(head.id))
        return out
    monkeypatch.setattr(cluster, "_claim_rest", claim_then_stop)
    lines = []
    cluster.submit(p, j, log=lines.append)
    assert p.job(j.id).status == "cancelled", lines
    assert _sched_jobs(tmp_path) == [] and any("nothing submitted" in x for x in lines)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_stop_without_an_id_ends_when_the_cluster_cannot_be_asked(tmp_path, monkeypatch):
    """The cluster could not be asked by name at any poll: the id the node's started.json named was never cancelled
    (the failed question came first), and the job stayed "looked for" for ever. The id is cancelled all the same; with
    none, the search is given up after SUBMIT_TIMEOUT_S and the job says what to look for."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _stopped_without_id(p, 0)
    os.makedirs(cluster.cluster_dir(j), exist_ok=True)
    cluster._write_json(os.path.join(cluster.cluster_dir(j), "started.json"),
                        dict(cluster_id="4711", attempt="abcdef012345", time=time.time()))

    def no_answer(lane, name):
        raise lanes.LaneError("squeue: Unable to contact slurm controller")
    gone = []
    monkeypatch.setattr(lanes, "find", no_answer)
    monkeypatch.setattr(lanes, "cancel", lambda lane, i: gone.append(i))
    assert cluster._cancel_unrecorded(p, j, **QUIET) == (True, ["4711"]) and gone == ["4711"]
    assert not p.job(j.id).params.get(cluster.STOP_UNKNOWN)
    k = _stopped_without_id(p, 1)                                   # no id anywhere, never an answer
    assert cluster._cancel_unrecorded(p, k, **QUIET) == (False, [])
    assert cluster._cancel_unrecorded(p, k, now=time.time() + 3 * cluster.FIND_SETTLE_S, **QUIET) == (False, [])
    assert cluster._cancel_unrecorded(p, k, now=time.time() + cluster.SUBMIT_TIMEOUT_S + 5, **QUIET) == (True, [])
    k = p.job(k.id)
    assert not k.params.get(cluster.STOP_UNKNOWN) and cluster._stopped_unrecorded(p) == []
    assert k.params["cluster_name"] in p.summary_of(k)["error"] and "could not be asked" in p.summary_of(k)["error"]


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_stop_without_ids_waits_for_every_part(tmp_path, monkeypatch):
    """A submission in three parts stopped with no id recorded: the first part the cluster listed was cancelled and
    the search ended - the parts listed later ran on. It goes on until each part is cancelled (or nothing more may
    come); the parts' own started.json name their jobs on a lane that cannot be asked by name."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _stopped_without_id(p, 0, cluster_parts=3)
    base = j.params["cluster_name"]
    listed, gone = {base + "_p00": ["31"]}, []
    monkeypatch.setattr(lanes, "find", lambda lane, name: list(listed.get(name, [])))
    monkeypatch.setattr(lanes, "cancel", lambda lane, i: gone.append(i))
    assert cluster._cancel_unrecorded(p, j, **QUIET) == (False, ["31"])
    assert p.job(j.id).params.get(cluster.STOP_UNKNOWN) and cluster._stopped_unrecorded(p)
    listed.clear()
    listed.update({base + "_p01": ["32"], base + "_p02": ["33"]})
    assert cluster._cancel_unrecorded(p, p.job(j.id), **QUIET) == (True, ["32", "33"])
    j = p.job(j.id)
    assert gone == ["31", "32", "33"] and j.params["cluster_stopped_ids"] == gone and not j.params.get(cluster.STOP_UNKNOWN)
    k = _stopped_without_id(p, 1, cluster_parts=2)                  # not askable: the parts' node reports
    monkeypatch.setattr(cluster, "_can_find", lambda lane: False)
    for n, cid in ((0, "41"), (1, "42")):
        os.makedirs(cluster.part_dir(k, n), exist_ok=True)
        cluster._write_json(os.path.join(cluster.part_dir(k, n), "started.json"),
                            dict(cluster_id=cid, attempt="abcdef012345", time=time.time()))
    assert cluster._cancel_unrecorded(p, k, **QUIET) == (True, ["41", "42"])


def test_a_lane_is_asked_by_name_only_when_its_script_names_the_job():
    """A script template of the lane's own with a fixed job name, or none: the cluster holds no job of the name asked
    for, "none listed" told nothing - and a lost submission was taken for absent."""
    assert cluster._can_find(dict(kind="slurm"))
    assert cluster._can_find(dict(kind="slurm", template="#SBATCH --job-name={job_name}\n{command}\n"))
    assert not cluster._can_find(dict(kind="slurm", template="#SBATCH --job-name=celeris\n{command}\n"))
    assert not cluster._can_find(dict(kind="slurm", template="{command}\n"))
    assert not cluster._can_find(dict(kind="slurm", submit="mysub {script}"))
    assert "SUSPENDED" in lanes.FIND["slurm"] and "REQUEUE_HOLD" in lanes.FIND["slurm"]     # (held jobs are listed)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_job_claimed_with_no_submission_time_still_ends(tmp_path, monkeypatch):
    """A job claimed by a version that recorded no submission time (a chain member cut off then): "running" on the
    cluster, its age read as 0 at every poll. Its age counts from when its row was last written."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    m = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    p.update_params(m, run_device="cluster", cluster_attempt="abc")
    p.set_status(m, "running")
    assert "cluster_submitted" not in p.job(m.id).params
    assert abs(cluster._row_time(p, m.id) - time.time()) < 60
    monkeypatch.setattr(cluster, "SUBMIT_TIMEOUT_S", 0.0)
    time.sleep(0.05)
    cluster.poll(p, force=True, **QUIET)
    assert p.job(m.id).status == "failed" and "did not finish" in p.summary_of(p.job(m.id))["error"]


def test_slurm_heterogeneous_job_ids_and_lsf_log_patterns():
    """A heterogeneous Slurm job is listed per component as 123+0, 123+1: read as jobs "123+0" ..., the job 123 was
    not in the answer and counted as gone. LSF replaces %J / %I in an output file's name: a folder holding one had
    its cluster log written elsewhere - refused."""
    got = lanes.parse_slurm("123+0|RUNNING|node1\n123+1|PENDING|(Resources)\n124|PENDING|(Priority)\n")
    assert set(got) == {"123", "124"} and got["123"]["state"] == "running" and got["124"]["state"] == "pending"
    with pytest.raises(lanes.LaneError, match="%J or %I"):
        lanes.render("#BSUB -o {log}\n", dict(log="/p/run%J/l.log"))
    assert lanes.render("#BSUB -o {log}\n", dict(log="/p/50%/l.log")) == "#BSUB -o /p/50%/l.log\n"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_path_a_script_cannot_carry_is_refused_when_the_lane_is_chosen(tmp_path):
    """A project whose path holds a character a submit script cannot carry: the job was made, queued, and failed
    when it was submitted. The lane says so where it is chosen: the lane list (the Compute page and the New job form
    read it), a job made for the lane or moved to it, and the lane's Test - before a job exists or anything is
    written. Parentheses ("data (copy)") are carried: nothing is refused there."""
    p = Project(str(tmp_path / "data [raw] & more"))
    lanes.save(p, _lane())
    r = _refinement(p)
    why = cluster.project_path_problem(p, "fake")
    assert "(& [ ])" in why, why
    assert "symbolic link" in why and "project folder" in why
    n = len(p.jobs())
    with pytest.raises(ValueError, match="cannot carry safely"):
        scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    assert len(p.jobs()) == n                                       # no job made
    m = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {})
    with pytest.raises(ValueError, match="cannot carry safely"):
        scheduler.change_lane(p, m.id, "fake")
    with pytest.raises(lanes.LaneError, match="cannot carry safely"):
        cluster.test_lane(p, lanes.get(p, "fake"))
    assert not os.path.isdir(os.path.join(p.root, "cluster_tests")) and _sched_jobs(tmp_path) == []
    from fastapi.testclient import TestClient
    from celeris import webapp
    got = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root)).get("/api/project/lanes").json()["lanes"]
    assert [x["path_problem"] for x in got if x["name"] == "fake"] == [why]
    # the nodes see the project under a plain path (path mapping), or the folder holds parentheses: nothing refused
    lanes.save(p, _lane(path_map=[[p.root, "/cluster/data_raw"]]))
    assert cluster.project_path_problem(p, "fake") == ""
    q = Project(str(tmp_path / "data (copy)"))
    lanes.save(q, _lane())
    assert cluster.project_path_problem(q, "fake") == ""
    scheduler.queue_job(q, "MaskCreate", dict(map=_refinement(q).id), {}, lane="fake")


@needs_device
@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_stuck_part_sent_again_with_its_answer_lost_cannot_run_unfollowed(tmp_path, monkeypatch):
    """A part of a movie chain stuck on a node is cancelled and submitted again; that submit command's answer was
    lost and the cluster could not be asked by name. The cluster may hold the part's new job, with no id here: it
    started later as the part's current attempt and ran beside the next resubmission, into the same folder. The part
    now gets another attempt id, so a job of the lost submission ends at once."""
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    p, mc = _micrographs(tmp_path, n=4)
    lanes.save(p, _lane("lsf", movie_parts=2, stuck_s=8))
    monkeypatch.setenv("FAKE_SCHED_STUCK", "1")
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none",
                                                                      region_filter=False), lane="fake")
    cluster.submit_ready(p, **QUIET)
    t0 = time.time()
    while len(p.job(pk.id).params.get("cluster_late_parts") or {}) < 2:      # both dispatched, not started
        assert time.time() - t0 < 120, p.job(pk.id).params
        cluster.poll(p, force=True, **QUIET)
        time.sleep(0.2)
    monkeypatch.setenv("FAKE_SCHED_LOST", "1")                      # the resubmission: taken, the answer lost,
    monkeypatch.setattr(lanes, "find", lambda lane, name: None)     # and no answer by name either
    while not p.job(pk.id).params.get("cluster_part_attempts"):
        assert time.time() - t0 < 120, p.job(pk.id).params
        cluster.poll(p, force=True, **QUIET)
        time.sleep(0.2)
    pk = p.job(pk.id)
    lost = 0
    for k, now in pk.params["cluster_part_attempts"].items():
        script = open(pk.file(f"j{pk.id:03d}_submit_p{int(k):02d}.sh"), encoding="utf-8").read()
        sent = re.search(cluster.ATTEMPT_ENV + r"=(\S+)", script).group(1)
        assert cluster._part_attempt(cluster.part_dir(pk, int(k))) == now
        lost += sent != now
        assert sent != now, (k, sent, now)                          # the lost job is not the part's current attempt
    assert lost >= 1


def _at(monkeypatch, point, do):
    """Run `do` once, when the protocol reaches the named point (cluster._hook): the other side's step, placed between
    two steps of this side - the same interleaving at every run, no clock in it."""
    seen = []

    def hook(name, **kw):
        seen.append(name)
        if name == point and seen.count(point) == 1:
            do(**kw)
    monkeypatch.setattr(cluster, "_hook", hook)
    return seen


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@pytest.mark.parametrize("point", ["submit:keys", "submit:copy", "submit:script", "submit:ids"])
def test_a_stop_at_any_step_of_a_submission_wins(tmp_path, monkeypatch, point):
    """Stop pressed between two steps of a submission - before its keys are written, before the catalog copy, before
    the submit command, after it (the id not yet recorded): the submitter wrote its keys over the stop, made the
    catalog copy again and submitted, and the job ran with nobody following it. Each of the submitter's writes is
    now made only on a job still running in its own submission, so in every case the job stays stopped, no job of it
    is left on the cluster, and its catalog copy is gone."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p, j = _lost_job(tmp_path)
    seen = _at(monkeypatch, point, lambda **kw: scheduler.stop(p, p.job(j.id)))
    lines = []
    cluster.submit(p, j, log=lines.append)
    assert point in seen
    j = p.job(j.id)
    assert j.status == "cancelled", (j.status, lines)
    assert "stopped by the user" in p.summary_of(j)["error"]
    states = _sched_states(tmp_path)
    assert set(states.values()) <= {"CANCELLED"}, states             # nothing of it left on the cluster
    assert (len(states) == 1) is (point == "submit:ids")
    assert not os.path.exists(os.path.join(cluster.cluster_dir(j), "catalog.db"))
    assert not j.params.get("cluster_id")
    if states:                                                      # what was cancelled is in the stop's record
        assert j.params["cluster_stopped_ids"] == list(states)
    monkeypatch.setattr(cluster, "_hook", lambda name, **kw: None)
    cluster.poll(p, force=True, **QUIET)
    assert p.job(j.id).status == "cancelled"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@pytest.mark.parametrize("point", ["settle:cancel", "settle:write"])
def test_a_slow_reconciliation_writes_nothing_into_the_next_submission(tmp_path, monkeypatch, point):
    """A poll's reconciliation of a stopped job asks the cluster, which takes time; meanwhile the stop is settled
    elsewhere and the job submitted again. The reconciliation then wrote its result - stopped ids, "stopped by the
    user", the dropped mark - into the new submission's row. Its writes carry the submission they were read from."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    old = _stopped_without_id(p, 0)
    real_find = lanes.find
    monkeypatch.setattr(lanes, "find", lambda lane, name: ["900"] if name == old.params["cluster_name"]
                        else real_find(lane, name))
    real_cancel = lanes.cancel
    monkeypatch.setattr(lanes, "cancel", lambda lane, i: "" if i == "900" else real_cancel(lane, i))

    def again(**kw):                                                # settled elsewhere, then submitted again
        cluster._cas(p, old.id, old.params["cluster_attempt"], ("cancelled",), **{cluster.STOP_UNKNOWN: None})
        p.set_status(p.job(old.id), "queued")
        cluster.submit(p, p.job(old.id), **QUIET)
    _at(monkeypatch, point, again)
    cluster._cancel_unrecorded(p, old, **QUIET)
    j = p.job(old.id)
    assert j.status == "running" and j.params["cluster_attempt"] != old.params["cluster_attempt"]
    assert not j.params.get("cluster_stopped_ids") and not j.params.get("cluster_stopped_parts")
    assert j.params.get("cluster_error") in (None, "") and "error" not in p.summary_of(j)
    assert "900" not in (j.params.get("cluster_prev") or [])
    assert _sched_states(tmp_path) == {j.params["cluster_id"]: "PENDING"}


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_late_stop_leaves_the_next_submissions_catalog_copy(tmp_path, monkeypatch):
    """A Stop removes the stopped submission's catalog copy. Slow (a second Stop request still on its way), it removed
    the copy of the submission made after it: that job then ended at once on its node. The removal is of one
    submission's copy: with the job in another submission by then, nothing is removed."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p, j = _lost_job(tmp_path)
    monkeypatch.setenv("FAKE_SCHED_LOST", "1")
    monkeypatch.setattr(lanes, "find", lambda lane, name: None)
    cluster.submit(p, j, **QUIET)                                   # "submitting": no id
    monkeypatch.delenv("FAKE_SCHED_LOST")
    first = p.job(j.id).params["cluster_attempt"]

    def again(**kw):                                                # settled and submitted again before the removal
        cluster._cas(p, j.id, first, ("cancelled",), **{cluster.STOP_UNKNOWN: None})
        p.set_status(p.job(j.id), "queued")
        monkeypatch.setattr(cluster, "_hook", lambda name, **k: None)
        cluster.submit(p, p.job(j.id), **QUIET)
    _at(monkeypatch, "stop:drop", again)
    scheduler.stop(p, p.job(j.id))
    j = p.job(j.id)
    copy = os.path.join(cluster.cluster_dir(j), "catalog.db")
    assert j.status == "running" and j.params["cluster_attempt"] != first and j.params["cluster_id"]
    assert os.path.exists(copy) and cluster._submitted_attempt(copy, j.id) == j.params["cluster_attempt"]


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_stop_whose_cancel_keeps_failing_ends_as_not_confirmed(tmp_path, monkeypatch):
    """The cancel command fails at every try (a broken command, a lost permission): the stop was never settled, and
    Resume / Restart stayed refused for ever - also long after the cluster job had ended. After SUBMIT_TIMEOUT_S the
    stop ends as "could not be confirmed", with what to look for, and the job can be run again."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _stopped_without_id(p, 0)
    os.makedirs(cluster.cluster_dir(j), exist_ok=True)
    cluster._write_json(os.path.join(cluster.cluster_dir(j), "started.json"),
                        dict(cluster_id="4711", attempt="abcdef012345", time=time.time()))

    def broken(lane, i):
        raise lanes.LaneError("the cluster did not cancel job 4711: scancel: command not found")
    monkeypatch.setattr(lanes, "find", lambda lane, name: [])
    monkeypatch.setattr(lanes, "cancel", broken)
    lines = []
    assert cluster._cancel_unrecorded(p, j, log=lines.append) == (False, [])
    assert any("command not found" in x for x in lines)
    assert "stopped while it was being submitted" in scheduler.replace_refusal(p, p.job(j.id))
    late = time.time() + cluster.SUBMIT_TIMEOUT_S + 5
    assert cluster._cancel_unrecorded(p, p.job(j.id), now=late, **QUIET) == (True, [])
    j = p.job(j.id)
    err = p.summary_of(j)["error"]
    assert "could not be confirmed" in err and "command not found" in err
    assert "the stop could not be confirmed: check the cluster for cluster job 4711 before running again" in err
    assert j.params[cluster.STOP_UNCONFIRMED] == err and not j.params.get(cluster.STOP_UNKNOWN)
    assert scheduler.replace_refusal(p, j) is None and cluster._stopped_unrecorded(p) == []


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_job_whose_stop_was_not_confirmed_runs_again_only_when_acknowledged(tmp_path, monkeypatch):
    """A stop that could not be confirmed leaves a cluster job that may still run. Running the job again clears the
    mark, so it asks first: the page gets the warning with the cluster job to look for (409 + X-Celeris-Needs-Ack:
    its dialog's button names what is confirmed, and the confirmed request carries X-Celeris-Acknowledge); the Python
    API and MCP take acknowledge=True. Without it nothing is cleared or queued."""
    import inspect
    from fastapi.testclient import TestClient
    from celeris import access, api, audit, mcp_server, webapp
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _stopped_without_id(p, 0)
    warn = "stopped by the user; the stop could not be confirmed: check the cluster for cluster job 4711"
    cluster._cas(p, j.id, j.params["cluster_attempt"], ("cancelled",),
                 **{cluster.STOP_UNKNOWN: None, cluster.STOP_UNCONFIRMED: warn, "cluster_error": warn})
    j = p.job(j.id)
    out = j.file("kept.txt")
    open(out, "w").write("x")
    assert "4711" in cluster.unconfirmed_stop(p, j) and scheduler.replace_refusal(p, j) is None
    for run in (lambda: scheduler.restart_in_place(p, j.id), lambda: scheduler.queue_rerun(p, j.id),
                lambda: cluster.before_rerun(p, p.job(j.id)), lambda: p.clear_run(j.id)):
        with pytest.raises(cluster.NeedsAck, match="4711.*acknowledge"):
            run()
    assert p.job(j.id).status == "cancelled" and os.path.exists(out)        # nothing cleared, nothing queued
    assert p.job(j.id).params[cluster.STOP_UNCONFIRMED] == warn
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    r = c.post("/api/project/rerun", json=dict(job=j.name))
    assert r.status_code == 409 and r.headers["X-Celeris-Needs-Ack"] == "stop_unconfirmed" and "4711" in r.json()["detail"]
    assert p.job(j.id).status == "cancelled" and os.path.exists(out)
    r = c.post("/api/project/rerun", json=dict(job=j.name), headers={"X-Celeris-Acknowledge": "stop_unconfirmed"})
    assert r.status_code == 200, r.text
    now = p.job(j.id)
    assert now.status in ("queued", "running") and not os.path.exists(out) and not now.params.get(cluster.STOP_UNCONFIRMED)
    assert "cluster.stop_acknowledged" in [e["action"] for e in audit.entries(p)]
    from celeris import webapp_start                  # the dashboard's queue loop ends with its part: it woke every 3 s
    webapp_start.stop_background(5.0)                 # and started job m below before restart_in_place read it back
    # the page: the header names and the button of its dialog; the API and MCP: acknowledge
    js = open(os.path.join(os.path.dirname(webapp.__file__), "web", "dash.js"), encoding="utf-8").read()
    assert "X-Celeris-Needs-Ack" in js and "X-Celeris-Acknowledge" in js and "I checked the cluster for that job: continue" in js
    assert access.ACK_HEADER == "x-celeris-acknowledge"
    for fn in (api.JobResult.rerun, api.JobResult.resume, api.JobResult.finalize, mcp_server.resume_job,
               mcp_server.finalize_job):
        fn = getattr(fn, "fn", fn)
        assert inspect.signature(fn).parameters["acknowledge"].default is False
    # a job submitted with it asks as well; one of another submission does not
    k = _stopped_without_id(p, 6)
    cluster._cas(p, k.id, k.params["cluster_attempt"], ("cancelled",),
                 **{cluster.STOP_UNKNOWN: None, cluster.STOP_UNCONFIRMED: warn})
    m = scheduler.queue_job(p, "MaskCreate", dict(map=_refinement(p, seed=7).id), {}, lane="fake")
    p.update_params(m, run_device="cluster", cluster_head=k.id, cluster_attempt=k.params["cluster_attempt"])
    p.set_status(m, "cancelled")
    with pytest.raises(cluster.NeedsAck):
        scheduler.restart_in_place(p, m.id)
    with access.acknowledging("stop_unconfirmed"):
        assert scheduler.restart_in_place(p, m.id).status == "queued"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_job_submitted_with_a_stopped_one_waits_for_its_settlement(tmp_path, monkeypatch):
    """Jobs packed into one cluster job are one submission: with its stop not settled (the mark is the head's), a
    member could be run again as itself or deleted, beside the cluster job that may still start. A member asks
    through its submission; two ids of one part do not settle a submission in two parts."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    head = _stopped_without_id(p, 0)
    r = _refinement(p, seed=3)
    m = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    p.update_params(m, run_device="cluster", cluster_lane="fake", cluster_head=head.id,
                    cluster_attempt=head.params["cluster_attempt"], cluster_chain=[head.id, m.id])
    p.set_status(m, "cancelled")
    m = p.job(m.id)
    monkeypatch.setattr(lanes, "find", lambda lane, name: [])
    assert cluster.submission_unsettled(p, m).id == head.id
    assert "stopped while it was being submitted" in scheduler.replace_refusal(p, m)
    with pytest.raises(ValueError, match=f"submitted with {head.name}"):
        cluster.before_rerun(p, m)
    with pytest.raises(ValueError, match="is not deleted before that"):
        p.delete_job(m.id)
    cluster._cas(p, head.id, head.params["cluster_attempt"], ("cancelled",), **{cluster.STOP_UNKNOWN: None})
    assert cluster.submission_unsettled(p, p.job(m.id)) is None and scheduler.replace_refusal(p, p.job(m.id)) is None
    p.update_params(p.job(m.id), cluster_attempt="another")          # (a member of another submission of the head)
    cluster._cas(p, head.id, head.params["cluster_attempt"], ("cancelled",), **{cluster.STOP_UNKNOWN: time.time()})
    assert cluster.submission_unsettled(p, p.job(m.id)) is None
    # parts, not ids: two jobs listed for part 0 and none for part 1 is one part settled
    two = _stopped_without_id(p, 4, cluster_parts=2)
    base, gone = two.params["cluster_name"], []
    monkeypatch.setattr(lanes, "find", lambda lane, name: ["51", "52"] if name == base + "_p00" else [])
    monkeypatch.setattr(lanes, "cancel", lambda lane, i: gone.append(i))
    assert cluster._cancel_unrecorded(p, two, **QUIET) == (False, ["51", "52"])
    two = p.job(two.id)
    assert two.params["cluster_stopped_parts"] == [0] and two.params.get(cluster.STOP_UNKNOWN)


def test_names_and_ids_asked_for_a_submission_of_before(tmp_path, monkeypatch):
    """A submission made before names were kept with the job is asked for under both earlier forms (the first, and
    the one with 6 hex of the path that followed it); a lane whose script does not carry {job_name} is not asked by
    name in the recovery of a lost answer either (its "none listed" failed a job the cluster had taken); and a
    heterogeneous job's components 123+0, 123+1 are the job 123."""
    import hashlib
    from celeris.project import Job
    root = tmp_path / "prj"
    root.mkdir()
    j = Job(7, "MaskCreate", "007_MaskCreate_x", "x", {}, [], "running", "")
    p = type("P", (), dict(root=str(root), job=lambda self, i: j))()
    tag = hashlib.sha1(os.path.realpath(str(root)).encode()).hexdigest()[:6]
    assert cluster._names_of(p, j, None, {}) == ["celeris_prj_007", f"celeris_prj_{tag}_007"]
    assert cluster._names_of(p, j, 1, {}) == ["celeris_prj_007_p01", f"celeris_prj_{tag}_007_p01"]
    assert cluster._names_of(p, j, 1, {"cluster_name": "celeris_prj_x_007_ab"}) == ["celeris_prj_x_007_ab_p01"]
    asked = []
    monkeypatch.setattr(lanes, "find", lambda lane, name: asked.append(name) or (["12"] if tag in name else []))
    assert cluster._named(p, dict(kind="slurm"), j) == ["12"] and asked == ["celeris_prj_007", f"celeris_prj_{tag}_007"]
    fixed = dict(kind="slurm", template="#SBATCH --job-name=mine\n{command}\n")
    assert cluster._named(p, fixed, j) is None
    lost = lanes.LaneUnknown("no answer")
    with pytest.raises(lanes.LaneUnknown):                          # not "the cluster lists no job": it was not asked
        cluster._find_submitted(p, fixed, j, None, lost)
    monkeypatch.undo()
    monkeypatch.setattr(lanes, "run_cmd", lambda *a, **k: (0, "123+0|n\n123+1|n\n124|n\n125|other\n", ""))
    monkeypatch.setattr(lanes, "require_approved", lambda lane: None)
    assert lanes.find(dict(kind="slurm"), "n") == ["123", "124"]


def test_values_put_into_a_script_have_the_form_of_their_field():
    """A template of the lane's own puts a value where it says: in a line of shell, inside quotes, in a heredoc. A
    resource value (a queue, a number, a time, node names) is taken only in the form its field has; % patterns of a
    scheduler's output-file directive are handled in whatever placeholder builds the file's name; and a submit
    command is checked for the placeholders it uses only."""
    t = "srun -p {queue} -n {cpus} -t {time} --nodelist={hosts} run\n"
    ok = dict(queue="gpu,long", cpus="8", time="1-12:00:00", hosts="n1,n2")
    assert lanes.render(t, ok) == "srun -p gpu,long -n 8 -t 1-12:00:00 --nodelist=n1,n2 run\n"
    for k, bad in (("queue", "gpu; touch X"), ("queue", "$(touch X)"), ("cpus", "8 --wrap=x"), ("cpus", "1e3"),
                   ("time", "1:00:00`x`"), ("hosts", "n1 n2;x")):
        with pytest.raises(lanes.LaneError, match=f"{k}: .* is not a value a submit script takes"):
            lanes.render(t, dict(ok, **{k: bad}))
    # an output-file directive built from {workdir}: Slurm's % doubled there (not in --chdir), LSF's %J / %I refused
    got = lanes.render("#SBATCH --error={workdir}/e.log\n#SBATCH --chdir={workdir}\n", dict(workdir="/p/50%"))
    assert got == "#SBATCH --error=/p/50%%/e.log\n#SBATCH --chdir=/p/50%\n"
    with pytest.raises(lanes.LaneError, match="%J or %I"):
        lanes.render("#BSUB -eo {workdir}/e.log\n", dict(workdir="/p/run%I"))
    assert lanes.render("#BSUB -cwd {workdir}\n", dict(workdir="/p/run%I")) == "#BSUB -cwd /p/run%I\n"
    # a login node given {script_node}: this machine's path of the script is not checked
    assert lanes._fill("ssh login sbatch {script_node}", script="/mnt/[raw]/s.sh", script_node="/cluster/s.sh") \
        == "ssh login sbatch /cluster/s.sh"
    with pytest.raises(lanes.LaneError, match="cannot carry safely"):
        lanes._fill("sbatch {script}", script="/mnt/[raw]/s.sh", script_node="/cluster/s.sh")


def _node_copy(p, j, dst, status=None, **params):
    """A node's catalog copy of the project as it is now, the job's row there changed."""
    cluster._copy_catalog(p.db_path, dst)
    c = sqlite3.connect(dst)
    prm = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0])
    prm.update(params)
    c.execute("UPDATE jobs SET params=?, status=COALESCE(?, status) WHERE id=?", (json.dumps(prm), status, j.id))
    c.commit()
    c.close()
    return dst


def test_a_copy_read_for_one_submission_is_not_taken_into_the_next(tmp_path, monkeypatch):
    """The finish and ingest paths read a job, then wrote: its status and parameters from the node's catalog copy, the
    record of the copy taken, its error. With the job stopped and submitted again between the read and the write
    (another process), the copy of the submission before finished the new one, which still waited in the cluster's
    queue. Each of these writes now names the submission its caller read and is compared with the row in the write."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _running(p)
    p.update_params(j, cluster_attempt="aaaaaaaaaaaa")
    j = p.job(j.id)                                                  # as a poll read it: submission a
    d = cluster.cluster_dir(j)
    copy = _node_copy(p, j, os.path.join(d, "progress.db"), status="finished", cluster_node_attempt="aaaaaaaaaaaa",
                      blob_shape="disk")
    cluster._write_json(os.path.join(d, "exit.json"), dict(ok=True, attempt="aaaaaaaaaaaa", host="n1"))
    p.update_params(p.job(j.id), cluster_attempt="bbbbbbbbbbbb", cluster_id="100", cluster_state="pending")   # again
    was = cluster.attempts_of([j])
    inf = {}
    assert cluster.ingest(p, [j.id], copy, final=True, attempts=was, info=inf) == {} and inf["written"] == []
    now = p.job(j.id)
    assert now.status == "running" and "blob_shape" not in now.params and now.params["cluster_state"] == "pending"
    cluster._took(p, [j.id], "progress.db", copy, attempts=was)
    assert not p.job(j.id).params.get("cluster_taken")
    assert cluster.salvage(p, j, attempt=was[j.id], **QUIET) == 0
    assert cluster._finish(p, [j], d, False, **QUIET) is False       # (the caller's read is of submission a)
    cluster._note(p, [j], dict(cluster_state="running", cluster_where="n1"))
    cluster._fail(p, [j], "the cluster no longer lists it", **QUIET)
    assert cluster._summary_cas(p, j.id, was[j.id], ("running",), lambda s: dict(s, error="x")) is False
    now = p.job(j.id)
    assert now.status == "running" and now.params["cluster_state"] == "pending" and now.params["cluster_id"] == "100"
    assert not p.summary_of(now).get("error") and "cluster_error" not in now.params
    # a job read before it was ever claimed (no attempt) and claimed since: not written either
    k = p.new_job("MaskCreate", dict(lane=dict(name="fake")), [], "y")
    p.update_params(p.job(k.id), cluster_attempt="cccccccccccc")
    assert cluster._cas(p, k.id, None, None, cluster_taken={"x": 1}) is False
    # the submission it was read in: taken in as before
    j2 = p.job(j.id)
    copy2 = _node_copy(p, j2, os.path.join(d, "progress.db"), status="finished", cluster_node_attempt="bbbbbbbbbbbb")
    assert cluster.ingest(p, [j.id], copy2, final=True, attempts=cluster.attempts_of([j2])) == {j.id: "finished"}


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_followed_again_job_is_the_submission_that_was_read(tmp_path):
    """A job marked failed while its cluster job still ran is followed again (running). Read as submission a and run
    again since (failed there too), the old read set the new submission running with no cluster job behind it."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _running(p)
    p.update_params(j, cluster_attempt="aaaaaaaaaaaa")
    p.set_status(p.job(j.id), "failed", dict(error="lost"))
    j = p.job(j.id)
    p.update_params(p.job(j.id), cluster_attempt="bbbbbbbbbbbb", cluster_error="not submitted")
    assert cluster._reattach(p, [j], "the cluster still runs it", **QUIET) == []
    now = p.job(j.id)
    assert now.status == "failed" and now.params["cluster_error"] == "not submitted"
    assert [g.id for g in cluster._reattach(p, [now], "the cluster still runs it", **QUIET)] == [j.id]
    assert p.job(j.id).status == "running" and not p.summary_of(p.job(j.id)).get("error")


def test_a_node_runner_of_a_submission_before_moves_nothing_into_the_folder(tmp_path):
    """A node runner checked at its start that the job's folder was its submission's, and never again: one cancelled
    late (or stuck, and started after the job was submitted again) wrote its progress.db and exit.json over the new
    run's - an exit.json of another attempt is not read, so the new run was never seen to end. Every file a runner
    moves into the folder now goes in under the folder's lock, after the check that the folder is still its
    submission's (cluster/catalog.db names it)."""
    p = Project(str(tmp_path / "prj"))
    j = _running(p)
    p.update_params(j, cluster_attempt="bbbbbbbbbbbb")
    top = cluster.cluster_dir(j)
    cluster._copy_catalog(p.db_path, os.path.join(top, "catalog.db"))      # the folder: submission b's
    work = str(tmp_path / "work")
    os.makedirs(work)
    db = _node_copy(p, j, os.path.join(work, "catalog.db"), cluster_node_attempt="bbbbbbbbbbbb")
    new, old = cluster._node_guard(top, j.id, "bbbbbbbbbbbb"), cluster._node_guard(top, j.id, "aaaaaaaaaaaa")
    cp = cluster._publish(db, top, work, new)
    cluster._write_json(os.path.join(top, "exit.json"), dict(ok=True, attempt="bbbbbbbbbbbb", copy=cp), new)
    before = open(os.path.join(top, "progress.db"), "rb").read()
    odb = _node_copy(p, j, os.path.join(work, "old.db"), status="failed", cluster_node_attempt="aaaaaaaaaaaa")
    with pytest.raises(cluster.Superseded):
        cluster._publish(odb, top, work, old)
    with pytest.raises(cluster.Superseded):
        cluster._write_json(os.path.join(top, "exit.json"), dict(ok=False, attempt="aaaaaaaaaaaa", error="SIGTERM"), old)
    assert open(os.path.join(top, "progress.db"), "rb").read() == before
    assert json.load(open(os.path.join(top, "exit.json")))["attempt"] == "bbbbbbbbbbbb"
    assert sorted(n for n in os.listdir(top) if ".part" in n) == []        # (what it wrote beside them: removed)
    # a part of a split chain: its own attempt.json as well; a part submitted again ("b.1") is the same submission
    pd = os.path.join(top, "part00")
    os.makedirs(pd)
    cluster._write_json(os.path.join(pd, "attempt.json"), dict(attempt="bbbbbbbbbbbb.1"))
    with pytest.raises(cluster.Superseded):
        cluster._write_json(os.path.join(pd, "done.json"), dict(), cluster._node_guard(top, j.id, "bbbbbbbbbbbb", pd))
    cluster._write_json(os.path.join(pd, "done.json"), dict(), cluster._node_guard(top, j.id, "bbbbbbbbbbbb.1", pd))
    # no catalog copy (a Stop removed it): the stopped run's last copy and exit.json still go in, named by attempt
    os.remove(os.path.join(top, "catalog.db"))
    cluster._write_json(os.path.join(top, "exit.json"), dict(ok=False, attempt="aaaaaaaaaaaa"), old)
    assert json.load(open(os.path.join(top, "exit.json")))["attempt"] == "aaaaaaaaaaaa"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_the_queue_is_not_held_while_the_cluster_is_asked(tmp_path, monkeypatch):
    """The submission pass held the queue's lock (scheduler.HOLD) across the cluster's commands: a submit command
    that took a minute stopped the Live session's ticks, edits and the choice of the next job for that long. The
    lock is held for the choice and the claim; the commands run without it, in the same thread and one pass at a
    time, and each later step is written only while the job is still in that submission."""
    import threading
    p, j = _lost_job(tmp_path)
    real_script, real_claim = cluster._submit_script, cluster._claim_rest
    free = {}

    def held_by_another(name):
        got = []
        t = threading.Thread(target=lambda: got.append(scheduler.HOLD.acquire(timeout=5)) or (got[0] and scheduler.HOLD.release()))
        t.start()
        t.join(10)
        free[name] = bool(got and got[0])

    def at_claim(*a, **k):
        out = real_claim(*a, **k)
        t = threading.Thread(target=lambda: free.setdefault("claim", scheduler.HOLD.acquire(blocking=False)))
        t.start()
        t.join(10)
        return out

    def at_script(*a, **k):
        held_by_another("script")
        free["pass"] = cluster._SUBMITTING.locked()
        return real_script(*a, **k)
    monkeypatch.setattr(cluster, "_claim_rest", at_claim)
    monkeypatch.setattr(cluster, "_submit_script", at_script)
    done = cluster.submit_ready(p, **QUIET)
    assert [x.id for x in done] == [j.id] and p.job(j.id).params.get("cluster_id")
    assert free == {"claim": False, "script": True, "pass": True}     # held for the claim, free while the script is
    #                                                                   sent; one pass at a time all the same
    assert scheduler.HOLD.acquire(blocking=False) and not scheduler.HOLD.release() and not cluster._SUBMITTING.locked()


def test_a_conditional_write_is_one_statement_whatever_it_writes(tmp_path):
    """The conditional write checked its condition in one statement and wrote in others: a removal alone was not
    conditional at all, a job read with no submission was written after it had got one, and the parameters of a
    status change were committed before the status was checked. Status, values and removals are now written in the
    transaction that checks (job, attempt, status)."""
    p = Project(str(tmp_path / "prj"))
    j = _running(p)
    p.update_params(j, cluster_attempt="aaaaaaaaaaaa", mark=1, other=2)
    assert cluster._cas(p, j.id, "bbbbbbbbbbbb", None, remove=("mark",)) is False and p.job(j.id).params["mark"] == 1
    assert cluster._cas(p, j.id, "aaaaaaaaaaaa", ("failed",), remove=("mark",)) is False
    assert cluster._cas(p, j.id, None, ("running",), remove=("mark",)) is False       # (read when it had none)
    assert cluster._cas(p, j.id, "aaaaaaaaaaaa", ("running",), remove=("mark",)) is True
    assert "mark" not in p.job(j.id).params and p.job(j.id).params["other"] == 2
    # a status with values: all or nothing
    assert cluster._cas(p, j.id, "bbbbbbbbbbbb", ("running",), status="cancelled", cluster_state="cancelled",
                        remove=("other",)) is False
    now = p.job(j.id)
    assert now.status == "running" and now.params["cluster_state"] == "running" and now.params["other"] == 2
    assert cluster._cas(p, j.id, "aaaaaaaaaaaa", ("running",), status="cancelled", summary=dict(error="x"),
                        cluster_state="cancelled", remove=("other",)) is True
    now = p.job(j.id)
    assert now.status == "cancelled" and now.params["cluster_state"] == "cancelled" and "other" not in now.params
    assert p.summary_of(now)["error"] == "x"
    k = _running(p, "y")                                             # never submitted with an attempt: still written
    assert cluster._cas(p, k.id, None, ("running",), cluster_where="n1") is True
    old = p.job(k.id)                                                # read before its submission, failed after it:
    p.update_params(k, cluster_attempt="cccccccccccc")               # not this read's to fail
    assert not cluster._failed(p, old, "lost") and p.job(k.id).status == "running"
    assert cluster._failed(p, p.job(k.id), "lost") and p.job(k.id).status == "failed"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_slow_stop_does_not_stop_the_submission_made_after_it(tmp_path, monkeypatch):
    """Stop of a job with no cluster id asks the cluster, which can take long, and then read the job again: with the
    job settled and submitted again meanwhile, it marked the new submission cancelled here - by the new submission's
    own attempt - while cancelling nothing of it on the cluster, which went on running it unfollowed."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p, j = _lost_job(tmp_path)
    monkeypatch.setenv("FAKE_SCHED_LOST", "1")
    monkeypatch.setattr(lanes, "find", lambda lane, name: None)
    cluster.submit(p, j, **QUIET)                                   # "submitting": no id
    monkeypatch.delenv("FAKE_SCHED_LOST")
    first = p.job(j.id).params["cluster_attempt"]

    def again(**kw):                                                # another Stop settled it; run again: submission b
        monkeypatch.setattr(cluster, "_hook", lambda name, **k: None)
        assert cluster._cas(p, j.id, first, ("running",), status="cancelled", **{cluster.STOP_UNKNOWN: None})
        p.set_status(p.job(j.id), "queued")
        cluster.submit(p, p.job(j.id), **QUIET)
    _at(monkeypatch, "settle:cancel", again)
    scheduler.stop(p, p.job(j.id))
    now = p.job(j.id)
    assert now.params["cluster_attempt"] != first and now.status == "running", now.status
    assert _sched_states(tmp_path)[now.params["cluster_id"]] == "PENDING" and not now.params.get("cluster_error")


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_job_sent_whose_cancel_failed_is_looked_for_until_it_is_cancelled(tmp_path, monkeypatch):
    """Stopped after the submit command had sent it, with the cancel failing: its id went to the earlier runs' ids,
    which the search by name leaves out, so the stop was settled with the job still on the cluster - and the jobs
    claimed with it went back to the queue, to be sent beside it. The id stays owed (cluster_uncancelled) until a
    cancel goes through; a stop cannot be settled before, and ends as not confirmed when it never does."""
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p, j = _lost_job(tmp_path)
    real = lanes.cancel

    def refused(lane, cid):
        raise lanes.LaneError("scancel: error: Kill job error: Access/permission denied")
    monkeypatch.setattr(lanes, "cancel", refused)
    seen = _at(monkeypatch, "submit:ids", lambda **kw: scheduler.stop(p, p.job(j.id)))
    cluster.submit(p, j, **QUIET)
    assert "submit:ids" in seen
    monkeypatch.setattr(cluster, "_hook", lambda name, **kw: None)
    now = p.job(j.id)
    (cid, state), = _sched_states(tmp_path).items()
    assert now.status == "cancelled" and state == "PENDING"
    assert now.params["cluster_uncancelled"] == [cid] and cid not in (now.params.get("cluster_prev") or [])
    assert cluster.stop_unsettled(now)
    t0 = float(now.params[cluster.STOP_UNKNOWN])
    # the time alone does not settle it while the job is known to be there
    assert cluster._cancel_unrecorded(p, now, now=t0 + 3 * cluster.FIND_SETTLE_S, **QUIET)[0] is False
    assert cluster.stop_unsettled(p.job(j.id))
    monkeypatch.setattr(lanes, "cancel", real)                      # the cluster takes the cancel now
    settled, done = cluster._cancel_unrecorded(p, p.job(j.id), now=t0 + 3 * cluster.FIND_SETTLE_S, **QUIET)
    assert settled and done == [cid] and _sched_states(tmp_path) == {cid: "CANCELLED"}
    now = p.job(j.id)
    assert not cluster.stop_unsettled(now) and now.params["cluster_uncancelled"] == []
    assert not now.params.get(cluster.STOP_UNCONFIRMED)


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_stop_ends_as_not_confirmed_whatever_was_cancelled_and_when_its_lane_is_gone(tmp_path, monkeypatch):
    """Two cluster jobs of one part, one cancelled and one whose cancel keeps failing: every part counted as
    cancelled, so the stop was neither settled (a cancel failed) nor given up (every part done) - for ever. And a
    stop whose lane was removed was settled at once, with nothing asked. Both end as "could not be confirmed"."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _stopped_without_id(p, 0, cluster_stopped_ids=["11"], cluster_stopped_parts=[0], cluster_uncancelled=["12"])
    monkeypatch.setattr(lanes, "find", lambda lane, name: [])

    def refused(lane, cid):
        raise lanes.LaneError("scancel: error: Kill job error: Access/permission denied")
    monkeypatch.setattr(lanes, "cancel", refused)
    t0 = float(j.params[cluster.STOP_UNKNOWN])
    assert cluster._cancel_unrecorded(p, j, now=t0 + cluster.SUBMIT_TIMEOUT_S - 5, **QUIET)[0] is False
    assert cluster._cancel_unrecorded(p, j, now=t0 + cluster.SUBMIT_TIMEOUT_S + 5, **QUIET)[0] is True
    now = p.job(j.id)
    assert not cluster.stop_unsettled(now) and "12" in now.params[cluster.STOP_UNCONFIRMED]
    k = _stopped_without_id(p, 5, cluster_lane="gone")
    assert cluster._cancel_unrecorded(p, k, **QUIET) == (True, [])
    now = p.job(k.id)
    assert "could not be confirmed" in now.params[cluster.STOP_UNCONFIRMED] and "gone" in p.summary_of(now)["error"]
    with pytest.raises(cluster.NeedsAck):
        cluster.need_ack(p, now)


def _foreign_lock(lock, age_s=0.0):
    """A lock folder of another process (its owner file); age_s: not renewed for that long."""
    os.makedirs(lock)
    owner = os.path.join(lock, "owner-elsewhere-1-0123456789abcdef")
    open(owner, "w").close()
    if age_s:
        old = time.time() - age_s
        for f in (owner, lock):
            os.utime(f, (old, old))
    return owner


def test_the_folders_lock_and_whose_catalog_copy_is_removed(tmp_path, monkeypatch):
    """The lock of a job's cluster folder was flock alone: on a file system mounted without it every process had the
    lock at once. A lock folder (mkdir) is taken with it; one left by a process that ended is taken over after
    LOCK_STALE_S, and a holder that never lets go costs the wait, not the work. A catalog copy is removed by the
    submission it names only: a submitter or a Stop of the submission before leaves the next one's copy."""
    import threading
    p = Project(str(tmp_path / "prj"))
    j = _running(p)
    d = cluster.cluster_dir(j)
    lock = os.path.join(d, ".catalog.lockdir")
    with cluster._catalog_lock(d):
        assert os.path.isdir(lock)
        with cluster._catalog_lock(d + os.sep):                     # (the same folder by another path, nested: once)
            assert os.path.isdir(lock)
        assert os.path.isdir(lock)
        got = []
        t = threading.Thread(target=lambda: got.append(cluster._lock_dir(lock, time.monotonic() + 0.3)))
        t.start()
        t.join(10)
        assert got == [None]                                        # (another taker: not had while it is held)
    assert not os.path.exists(lock)
    owner = _foreign_lock(lock)                                     # another process's lock
    t0 = time.monotonic()
    with cluster._catalog_lock(d, wait_s=0.3):                      # (waited for, then gone on without)
        pass
    assert 0.25 < time.monotonic() - t0 < 5 and os.path.isfile(owner)
    old = time.time() - cluster.LOCK_STALE_S - 5
    os.utime(owner, (old, old))                                     # (its process ended while holding it)
    with cluster._catalog_lock(d, wait_s=0.3):                      # (stale: taken over, and given back)
        assert os.path.isdir(lock) and not os.path.exists(owner)
    assert not os.path.exists(lock)
    # whose copy
    p.update_params(p.job(j.id), cluster_attempt="bbbbbbbbbbbb")
    copy = os.path.join(d, "catalog.db")
    cluster._copy_catalog(p.db_path, copy)                          # submission b's copy
    assert cluster._remove_copy(d, j, "aaaaaaaaaaaa") is False and os.path.exists(copy)
    p.set_status(p.job(j.id), "cancelled")
    monkeypatch.setattr(os, "remove", lambda path: (_ for _ in ()).throw(PermissionError(13, "denied", path)))
    assert cluster._drop_catalog(p, p.job(j.id), "bbbbbbbbbbbb") is False      # (not removed: said, not passed over)
    monkeypatch.undo()
    assert cluster._drop_catalog(p, p.job(j.id), "bbbbbbbbbbbb") is True and not os.path.exists(copy)


def test_numbers_and_output_options_of_a_script(tmp_path):
    """A small resource value was written with an exponent (1e-05), which the form check of the same value refused;
    and a % in a path was doubled for Slurm only when --output was the first option of its line."""
    assert lanes._num(1e-05) == "0.00001" and lanes._NUMBER.fullmatch(lanes._num(1e-05))
    assert [lanes._num(v) for v in (2, 2.0, 0.5, "", None, 123456789.5)] == ["2", "2", "0.5", "", "", "123456789.5"]
    for line, names in (("#SBATCH --output={log}", True), ("#SBATCH --partition=gpu --output={workdir}/run.log", True),
                        ("#SBATCH -p gpu -e {log}", True), ("#BSUB -q gpu -oo {log}", True),
                        ("#SBATCH --job-name=x-o", False), ("#SBATCH --open-mode=append", False),
                        ("#SBATCH --mem=4G", False)):
        assert bool(lanes._OUT_FILE.match(line)) is names, line
    text = lanes.render("#SBATCH --partition={queue} --output={workdir}/run.log\ncd {workdir}",
                        dict(queue="gpu", workdir="/data/50%done"))
    assert text == "#SBATCH --partition=gpu --output=/data/50%%done/run.log\ncd /data/50%done"


def test_a_stale_lock_folder_is_taken_over_by_one_process_only(tmp_path, monkeypatch):
    """Two processes that both saw the lock stale both took it over: the second removed the folder the first had just
    made, and both held the lock. Here both have judged it stale and act at once; the second acts only after the
    first holds the lock. Exactly one has it, and nothing is left beside it."""
    _two_takers_of_a_stale_lock(tmp_path, monkeypatch, nfs=False)


def test_a_stale_lock_folder_seen_by_two_nfs_clients_is_had_by_one(tmp_path, monkeypatch):
    """On NFS each client numbers the same folder its own way (st_dev): a claim named after (device, inode) was made
    once per client, both takers passed it, and the second moved away the lock the first had just made - both held
    it. Here each taker sees its own device number. Exactly one has the lock."""
    _two_takers_of_a_stale_lock(tmp_path, monkeypatch, nfs=True)


def _two_takers_of_a_stale_lock(tmp_path, monkeypatch, nfs):
    import threading
    d = str(tmp_path / "cl")
    os.makedirs(d)
    lock = os.path.join(d, ".catalog.lockdir")
    _foreign_lock(lock, cluster.LOCK_STALE_S + 5)
    dev, first, at_rename, first_done = {}, [], threading.Barrier(2, timeout=5), threading.Event()
    real_stat, real_rename = os.stat, os.rename

    def stat(path, *a, **k):
        r = real_stat(path, *a, **k)
        if nfs and str(path).startswith(lock):                      # (this client's own device number)
            me = dev.setdefault(threading.get_ident(), 1000 + len(dev))
            r = os.stat_result(tuple(r[:2]) + (me,) + tuple(r[3:10]), {"st_mtime": r.st_mtime})
        return r

    def acting(src):                                                # (each taker's first act on the stale lock -
        me = threading.get_ident()                                  # a move, or the renewal before it - once both
        if str(src).startswith(lock) and ".new-" not in str(src) and me not in first:   # judged it stale)
            first.append(me)
            at_rename.wait()
            if first[0] != me:
                first_done.wait(5)                                  # (the second once the first holds the lock)
    real_utime = os.utime
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(os, "rename", lambda src, dst, *a, **k: (acting(src), real_rename(src, dst, *a, **k))[1])
    monkeypatch.setattr(os, "utime", lambda path, *a, **k: (acting(path), real_utime(path, *a, **k))[1])
    got = {}

    def take(name):
        got[name] = cluster._lock_dir(lock, time.monotonic() + 1.5)
        if first and first[0] == threading.get_ident():
            first_done.set()
    ts = [threading.Thread(target=take, args=(n,)) for n in "ab"]
    for t in ts:
        t.start()
    for t in ts:
        t.join(15)
    monkeypatch.undo()
    assert sorted(map(str, got.values())) == sorted([lock, "None"]), got   # (one holder; the other went without)
    held = [h for h in got.values() if h]
    assert os.path.isdir(lock) and os.listdir(lock) == [held[0].owner]
    assert [f for f in os.listdir(d) if f.startswith(".catalog.lockdir.")] == []


def test_a_held_lock_folder_is_renewed_and_let_go_only_by_its_holder(tmp_path, monkeypatch):
    """A catalog copy may take longer than LOCK_STALE_S: the folder's time was its making, and another process took
    the lock over from a holder still at work. The holder renews it; and a holder that lost it (stopped past
    LOCK_STALE_S) lets go only its own folder - it removed the new holder's lock."""
    import threading
    monkeypatch.setattr(cluster, "LOCK_STALE_S", 0.6)
    monkeypatch.setattr(cluster, "HEARTBEAT_S", 0.1, raising=False)
    d = str(tmp_path / "cl")
    os.makedirs(d)
    lock = os.path.join(d, ".catalog.lockdir")
    got = []
    with cluster._catalog_lock(d):
        t = threading.Thread(target=lambda: got.append(cluster._lock_dir(lock, time.monotonic() + 1.5)))
        t.start()
        t.join(10)
    assert got == [None]                                            # (renewed: not taken over while held)
    with cluster._catalog_lock(d):                                  # taken over meanwhile: another's (being made)
        shutil.rmtree(lock)
        os.mkdir(lock)
    assert os.path.isdir(lock)                                      # (the other's lock stays)


def test_a_file_system_error_in_the_lock_folder_lets_the_flock_go(tmp_path, monkeypatch):
    """An ESTALE / EIO from the lock folder came out before the flock's release: it was held until the process
    ended, and every later blocking lock of the folder waited for ever."""
    import errno
    from celeris import flocks
    d = str(tmp_path / "cl")
    os.makedirs(d)
    monkeypatch.setattr(cluster, "_lock_dir", lambda path, end: (_ for _ in ()).throw(OSError(errno.ESTALE, "stale")))
    with pytest.raises(OSError):
        with cluster._catalog_lock(d):
            pass
    fd = os.open(os.path.join(d, ".catalog.lock"), os.O_RDWR)
    try:
        flocks.flock(fd, flocks.LOCK_EX | flocks.LOCK_NB)            # (free again)
        flocks.flock(fd, flocks.LOCK_UN)
    finally:
        os.close(fd)


def test_leftovers_beside_the_lock_folder_are_swept(tmp_path):
    """A taker killed between its rename and the removal left a .stale-* folder (and older takers claim files): kept
    for ever, a new one for each. The next taker removes those older than LOCK_SWEEP_S; fresh ones stay."""
    d = str(tmp_path / "cl")
    os.makedirs(d)
    lock = os.path.join(d, ".catalog.lockdir")
    old_dir, old_file, fresh = lock + ".stale-1-ab", lock + ".takeover-1-2", lock + ".stale-2-cd"
    os.mkdir(old_dir)
    open(os.path.join(old_dir, "owner"), "w").close()
    open(old_file, "w").close()
    os.mkdir(fresh)
    two_days = time.time() - 2 * 86400
    for f in (os.path.join(old_dir, "owner"), old_dir, old_file):
        os.utime(f, (two_days, two_days))
    with cluster._catalog_lock(d):
        pass
    assert not os.path.exists(old_dir) and not os.path.exists(old_file) and os.path.isdir(fresh)


def test_a_holder_whose_lock_was_taken_over_writes_nothing(tmp_path):
    """A holder stopped for longer than LOCK_STALE_S is taken over; when it goes on it believes it still holds the
    lock. Before a write under the lock (the catalog copy put in place, a stopped submission's copy removed) it checks
    that its owner file is still in the lock folder, and writes nothing when it is not."""
    p = Project(str(tmp_path / "prj"))
    j = _running(p)
    d = cluster.cluster_dir(j)
    copy = os.path.join(d, "catalog.db")
    lock = os.path.join(d, ".catalog.lockdir")
    os.makedirs(d, exist_ok=True)
    cluster._copy_catalog(p.db_path, copy)
    before = os.stat(copy).st_mtime_ns
    with cluster._catalog_lock(d):
        for n in os.listdir(lock):                                  # (taken over: its owner file is another's now)
            os.rename(os.path.join(lock, n), os.path.join(lock, "owner-elsewhere-2-fedcba9876543210"))
        with pytest.raises(OSError):
            cluster._copy_catalog(p.db_path, copy)
        assert os.stat(copy).st_mtime_ns == before and not [f for f in os.listdir(d) if ".part" in f]
        assert cluster._remove_copy(d, p.job(j.id), None) is False and os.path.exists(copy)


def _take_lock_away(d):
    """What a takeover does to a holder that stalled past LOCK_STALE_S: its owner file becomes another's."""
    lock = os.path.join(d, ".catalog.lockdir")
    for n in os.listdir(lock):
        f = os.path.join(lock, "owner-elsewhere-2-fedcba9876543210")
        os.rename(os.path.join(lock, n), f)
        old = time.time() - cluster.LOCK_STALE_S - 60          # (and that process gone since: the next one takes it)
        os.utime(f, (old, old))


def test_a_node_runner_whose_lock_was_taken_over_moves_nothing_in(tmp_path, monkeypatch):
    """A node runner checked its submission under the folder's lock, stalled past LOCK_STALE_S and was taken over; when
    it went on it moved its exit.json over the files of the process that had the lock meanwhile."""
    p = Project(str(tmp_path / "prj"))
    j = _running(p)
    p.update_params(j, cluster_attempt="bbbbbbbbbbbb")
    top = cluster.cluster_dir(j)
    cluster._copy_catalog(p.db_path, os.path.join(top, "catalog.db"))
    guard = cluster._node_guard(top, j.id, "bbbbbbbbbbbb")
    cluster._write_json(os.path.join(top, "exit.json"), dict(ok=True, attempt="bbbbbbbbbbbb", n=1), guard)
    real = cluster._check_submission

    def stalled(*a):
        real(*a)
        _take_lock_away(top)
    monkeypatch.setattr(cluster, "_check_submission", stalled)
    with pytest.raises(OSError):
        cluster._write_json(os.path.join(top, "exit.json"), dict(ok=False, attempt="bbbbbbbbbbbb", n=2), guard)
    assert json.load(open(os.path.join(top, "exit.json")))["n"] == 1
    assert [n for n in os.listdir(top) if ".part" in n] == []


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_submitter_whose_lock_was_taken_over_cleans_and_sends_nothing(tmp_path, monkeypatch):
    """A submitter that lost the folder's lock while cleaning it (stalled past LOCK_STALE_S) removed the files of the
    process that had the lock meanwhile and sent the job; it now cleans nothing, sends nothing, and the job waits in
    the queue again."""
    p, j = _lost_job(tmp_path)
    d = cluster.cluster_dir(j)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "exit.json"), "w") as f:
        f.write("{}")
    real, calls = cluster._in_submission, []

    def stalled(*a, **kw):
        out = real(*a, **kw)
        if not calls:
            _take_lock_away(d)
        calls.append(1)
        return out
    monkeypatch.setattr(cluster, "_in_submission", stalled)
    cluster.submit(p, j, **QUIET)
    assert os.path.exists(os.path.join(d, "exit.json"))
    assert _sched_jobs(tmp_path) == [] and p.job(j.id).status == "queued", p.summary_of(p.job(j.id))


def test_a_lock_folder_renamed_with_a_lost_answer_is_had(tmp_path, monkeypatch):
    """A network file system's server made the rename into place, its answer was lost and the retry said ENOENT: the
    process went on as without the lock - no renewal, no fencing - while its lock sat there to be taken over."""
    d = str(tmp_path / "f")
    os.makedirs(d)
    real = os.rename

    def lost_answer(src, dst, *a, **kw):
        real(src, dst, *a, **kw)
        if ".new-" in str(src):
            raise FileNotFoundError(2, "No such file or directory")
    monkeypatch.setattr(os, "rename", lost_answer)
    held = cluster._lock_dir(os.path.join(d, ".catalog.lockdir"), time.monotonic() + 2)
    monkeypatch.setattr(os, "rename", real)
    assert held and os.listdir(held) == [held.owner]
    cluster._release_dir(held)
    assert not os.path.exists(held)


@pytest.mark.skipif(os.name != "posix", reason="permission bits")
def test_a_lock_folder_in_a_group_folder_can_be_taken_over_by_the_group(tmp_path):
    """In a project folder the group may write, the lock folder was made with the process's umask (0755, its owner
    file 0644): a lock left by one account could not be renewed or taken over by another of the group."""
    d = str(tmp_path / "f")
    os.makedirs(d)
    os.chmod(d, 0o775)
    old = os.umask(0o022)
    try:
        held = cluster._lock_dir(os.path.join(d, ".catalog.lockdir"), time.monotonic() + 2)
    finally:
        os.umask(old)
    assert os.stat(held).st_mode & 0o020 and os.stat(os.path.join(held, held.owner)).st_mode & 0o020
    cluster._release_dir(held)
