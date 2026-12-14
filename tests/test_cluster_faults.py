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
    """{workdir} and {log} with a space and an apostrophe: the script parses (bash -n), its shell part runs in that
    folder (PBS's cd), and the scheduler's directives read back the exact paths (fakesched parses them as the
    schedulers do: double quotes group, sbatch also takes backslash escapes)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "fake_sched"))
    import fakesched
    wd = tmp_path / "my project's data" / "jobs" / "007 x"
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
    with pytest.raises(lanes.LaneError) if kind != "slurm" else contextlib.nullcontext():
        lanes.render(lanes.template_of(lane), lanes.values(lane, "x", "j", str(tmp_path / 'a"b' / "log"), str(wd)))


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
    """The same message when the cluster did not take the job: it lists none of that name, so the job fails as not
    submitted (nothing can be running: running it again is safe)."""
    monkeypatch.setattr(cluster, "FIND_AGAIN_S", 0.0)
    p, j = _lost_job(tmp_path)
    monkeypatch.setenv("FAKE_SCHED_LOST", "refused")
    cluster.submit(p, j, **QUIET)
    j = p.job(j.id)
    assert j.status == "failed" and not j.params.get("cluster_id")
    err = p.summary_of(j)["error"]
    assert "not submitted" in err and "lists no job named" in err and "Socket timed out" in err
    assert j.params.get("cluster_state") == "failed" and cluster.before_rerun(p, j.id, **QUIET) is None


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
    assert "answer was lost" in err and f"celeris_prj_{j.id:03d}" in err and "cancel it" in err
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
