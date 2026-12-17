# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Jobs beside a running input and resuming (scheduler.FOLLOWS / beside / resume_job, pipeline._follow / verify_tail;
CPU, ~1 min): a Pick queued with `follow` on a MotionCtf running in another process starts on its first micrograph,
picks what is there, then what comes, and ends after it; an Extract beside a running Pick likewise; a MotionCtf that
crashed mid-run, its last micrograph cut short, resumes keeping the others, makes that one again and leaves no
duplicate rows; a resumed Extract (a stack cut short, table rows of a micrograph whose catalog row was never written)
has no duplicate particles; the jobs that ended with a job resume with it; a job whose process is still ending is not
resumed.

    CELERIS_DEVICE=cpu pytest -q tests/test_follow_resume.py
"""
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from celeris import gpu
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris import scheduler
from celeris.project import Project

APIX, DIAM = 2.0, 120.0
needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


def _micrograph(rng, n=8, size=512):
    yy, xx = np.mgrid[:size, :size]
    img = np.zeros((size, size), np.float32)
    s = DIAM / APIX / 4
    for x, y in rng.uniform(DIAM / APIX, size - DIAM / APIX, (n, 2)):
        img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img + 0.8 * rng.standard_normal(img.shape).astype(np.float32)


def _project(tmp_path, n=4):
    """A project with n movies (stand-in files) and a MotionCtf job that has made none of their micrographs yet."""
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(n):
        f = raw / f"m{i}.tif"
        f.write_bytes(b"x" * 64)
        paths.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    return prj, mc, [int(m) for m in prj.movies()["id"]]


def _add_mic(prj, mc, m, rng):
    img = _micrograph(rng)
    path = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
    prj.write_mrc(path, img, APIX, "float16")
    prj.add_micrograph(mc, m, path, APIX, img.shape, pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))


def _picks(prj, pk, m, rng, n=12):
    """Picks of one micrograph as a Pick job writes them (catalog row after its table rows); on a jittered grid, more
    than a diameter apart (Extract leaves duplicates out: jobs.unique_points)."""
    g = np.stack(np.meshgrid(np.linspace(150, 850, 4), np.linspace(150, 850, 4)), -1).reshape(-1, 2)
    xy = g[rng.permutation(len(g))[:n]] + rng.uniform(-20, 20, (n, 2))
    prj.add_picks(pk, m, dict(xy_a=xy, score=rng.uniform(0, 1, n), local_std=np.ones(n)), np.ones(n, bool), 0.0)


@pytest.fixture
def elsewhere():
    """A process of its own (alive, on this host) a job can be marked running in: pipeline.followed follows only an
    input running in another process (one this process runs itself is a script's: what is there now, as before)."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    yield p.pid
    p.kill()
    p.wait()


def _running_here(prj, j, pid):
    """Mark a job running in process pid (alive, on this host): as one running in a process of its own."""
    prj.set_status(prj.job(j.id), "running")
    prj.update_params(prj.job(j.id), run_pid=pid, run_host=socket.gethostname(), run_started=time.time())


def _wait(cond, t=120.0):
    t0 = time.time()
    while not cond():
        if time.time() - t0 > t:
            raise AssertionError("timed out")
        time.sleep(0.1)


def _rows(prj, table, j):
    with prj._db() as c:
        return [int(r[0]) for r in c.execute(f"SELECT movie_id FROM {table} WHERE job_id=?", (j.id,))]


def test_next_job_starts_a_follower_beside_its_running_input(tmp_path, elsewhere):
    """A queued Pick with follow on, on a running MotionCtf, is ready once the MotionCtf has a micrograph (without
    follow it waits, as before); a Curate once it has 20; not on a cluster lane; an input of another type: no."""
    rng = np.random.default_rng(0)
    prj, mc, ids = _project(tmp_path, 3)
    _running_here(prj, mc, elsewhere)
    pk = scheduler.queue_job(prj, "Pick", dict(micrographs=mc.id), dict(diameter_a=DIAM, figures="none"),
                             params=dict(follow=True))
    assert prj.job(pk.id).params["follow"] is True
    assert scheduler.next_job(prj) is None                       # no micrograph yet
    _add_mic(prj, mc, ids[0], rng)
    j = scheduler.next_job(prj)
    assert j is not None and j.id == pk.id
    assert scheduler.beside(prj, prj.job(pk.id)).id == mc.id and scheduler.ready_count(prj) == 1
    scheduler.change_follow(prj, pk, False)                      # wait for it to finish: as before
    assert scheduler.next_job(prj) is None and scheduler.ready_count(prj) == 0
    scheduler.change_follow(prj, pk, True)
    cur = scheduler.queue_job(prj, "Curate", dict(micrographs=mc.id), dict(mode="auto"), params=dict(follow=True))
    assert scheduler.beside(prj, prj.job(cur.id)) is None        # 1 micrograph: a Curate needs 20
    prj.update_params(prj.job(pk.id), lane=dict(name="cluster"))
    assert scheduler.beside(prj, prj.job(pk.id)) is None         # a cluster node cannot follow a catalog copy
    with pytest.raises(ValueError):
        scheduler.change_follow(prj, mc, True)                   # running: too late


@needs_device
def test_pick_beside_a_running_motionctf(tmp_path, monkeypatch, elsewhere):
    """Pick (and its Extract, one process) on a MotionCtf running elsewhere: picks the micrographs made so far, then
    the later ones, keeps running while the MotionCtf runs, ends after it - every micrograph picked and extracted once."""
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.2)
    rng = np.random.default_rng(1)
    prj, mc, ids = _project(tmp_path, 4)
    _running_here(prj, mc, elsewhere)
    for m in ids[:2]:
        _add_mic(prj, mc, m, rng)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    assert pl.followed(prj, [prj.job(pk.id), prj.job(ex.id)]) is None      # not asked to follow: as before
    prj.update_params(prj.job(pk.id), follow=True)
    assert pl.followed(prj, [prj.job(pk.id), prj.job(ex.id)]).id == mc.id
    _running_here(prj, mc, os.getpid())
    assert pl.followed(prj, [prj.job(pk.id), prj.job(ex.id)]) is None      # run by this process: a script's
    _running_here(prj, mc, elsewhere)
    pk = prj.job(pk.id)
    out, err = {}, []

    def work():
        try:
            out.update(pl.run(prj, [pk, ex], log=lambda *a: None))
        except Exception as e:                   # noqa: BLE001 - raised in the test's thread below
            err.append(e)
    th = threading.Thread(target=work, daemon=True)
    th.start()
    _wait(lambda: len(_rows(prj, "chunks", ex)) == 2)
    assert th.is_alive()                                       # its input still runs: it waits for more
    s = prj.summary_of(prj.job(pk.id))
    assert s["follows"] == mc.name and s["follows_done"] == 2 and s["follows_total"] == 4
    for m in ids[2:]:
        _add_mic(prj, mc, m, rng)
    _wait(lambda: len(_rows(prj, "chunks", ex)) == 4)
    assert th.is_alive()
    prj.set_status(prj.job(mc.id), "finished")
    th.join(60)
    assert not th.is_alive() and not err, err
    assert out["status"] == "finished" and out["passes"] >= 2 and out["processed"] == 4
    for j in (pk, ex):
        assert prj.job(j.id).status == "finished"
    assert sorted(_rows(prj, "picks", pk)) == ids and sorted(_rows(prj, "chunks", ex)) == ids
    df = prj.particles(ex)
    assert len(df) and df["uid"].is_unique
    assert prj.summary_of(prj.job(pk.id))["follows"] == mc.name


@needs_device
def test_extract_beside_a_running_pick_and_its_stop(tmp_path, monkeypatch, elsewhere):
    """Extract beside a Pick running elsewhere: extracts the micrographs picked so far and then the later ones; the
    Pick stopped by the user ends it as "stopped with" the Pick, its particles kept; resuming the Pick resumes it too."""
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.2)
    rng = np.random.default_rng(2)
    prj, mc, ids = _project(tmp_path, 3)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    _picks(prj, pk, ids[0], rng)                                # one micrograph picked; the Pick "runs" on
    _running_here(prj, pk, elsewhere)
    prj.update_params(prj.job(ex.id), follow=True)
    prj.set_status(prj.job(ex.id), "queued")
    assert scheduler.next_job(prj).id == ex.id                  # ready beside the running Pick
    ex = prj.job(ex.id)
    th = threading.Thread(target=lambda: pl.run(prj, [ex], log=lambda *a: None), daemon=True)
    th.start()
    _wait(lambda: len(_rows(prj, "chunks", ex)) == 1)
    _picks(prj, pk, ids[1], rng)
    _wait(lambda: len(_rows(prj, "chunks", ex)) == 2)
    prj.set_status(prj.job(pk.id), "cancelled", dict(error="stopped by the user"))
    th.join(60)
    assert not th.is_alive()
    e = prj.job(ex.id)
    assert e.status == "cancelled" and prj.summary_of(e)["error"] == f"stopped with {pk.name}"
    assert sorted(_rows(prj, "chunks", ex)) == ids[:2]          # what it did stays
    assert scheduler.resumable(prj, e)
    r = scheduler.resume_job(prj, pk, log=lambda *a: None)      # the Pick, and the Extract that ended with it
    assert r.status == "queued" and prj.job(ex.id).status == "queued"
    assert prj.summary_of(prj.job(pk.id))["resumed"]["kept"] == 2
    prj.set_status(prj.job(ex.id), "cancelled", dict(error=f"stopped with {pk.name}", follows=pk.name))
    prj.set_status(prj.job(pk.id), "cancelled", dict(error="stopped by the user"))
    scheduler.resume_job(prj, ex, log=lambda *a: None)          # resuming the follower resumes its input first
    assert prj.job(pk.id).status == "queued" and prj.job(ex.id).status == "queued"


def test_resume_refused_while_its_process_ends(tmp_path):
    """A stopped job whose process is still there (SIGTERM, up to 15 s before SIGKILL) is not resumed: two processes
    would write the same files."""
    prj, mc, ids = _project(tmp_path, 2)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "celeris.scheduler", prj.root])
    try:
        prj.update_params(mc, run_pid=proc.pid, run_host=socket.gethostname(), run_started=time.time())
        prj.set_status(prj.job(mc.id), "cancelled", dict(error="stopped by the user"))
        with pytest.raises(ValueError, match="still ending"):
            scheduler.resume_job(prj, mc)
    finally:
        proc.kill()
        proc.wait()
    assert scheduler.resume_job(prj, mc, log=lambda *a: None).status == "queued"
    with pytest.raises(ValueError, match="queued"):
        scheduler.resume_job(prj, mc)                            # only a failed or stopped one


def test_resume_takes_the_chain_with_it(tmp_path):
    """A movie chain's jobs failed together (one process), a job queued on it failed for it: one Resume queues all of
    them again; a job that crashed without a word (still marked running, its process gone) resumes too."""
    prj, mc, ids = _project(tmp_path, 2)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none"))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    c2 = scheduler.queue_job(prj, "Class2D", dict(particles=ex.id), dict(n_classes=5))
    now = time.time()
    for j in (mc, pk):
        prj.update_params(prj.job(j.id), run_pid=999999, run_host=socket.gethostname(), run_started=now)
        prj.set_status(prj.job(j.id), "failed", dict(error="RuntimeError: CUDA error"))
    prj.set_status(prj.job(ex.id), "failed", dict(error=f"input {pk.name} did not finish"))
    prj.set_status(prj.job(c2.id), "failed", dict(error=f"input {ex.name} did not finish"))
    other = scheduler.queue_job(prj, "Class2D", dict(particles=ex.id), dict(n_classes=7))
    prj.set_status(prj.job(other.id), "failed", dict(error="RuntimeError: its own"))
    scheduler.resume_job(prj, mc, log=lambda *a: None)
    for j in (mc, pk, ex, c2):
        assert prj.job(j.id).status == "queued", prj.job(j.id).name
    assert prj.job(other.id).status == "failed"                  # failed for its own reason: left alone
    prj.set_status(prj.job(mc.id), "running")                    # crashed: still "running", no process
    prj.update_params(prj.job(mc.id), run_pid=999999, run_host=socket.gethostname(), run_started=now)
    assert scheduler.resume_job(prj, mc, log=lambda *a: None).status == "queued"


def test_resumed_motionctf_keeps_what_it_made(tmp_path, monkeypatch):
    """MotionCtf crashed on its 4th movie, its 3rd micrograph cut short on disk (a node lost before the data reached
    the disk): Resume keeps the first two (not made again), makes the 3rd again, goes on with the 4th; one catalog row
    each, no temporary file left."""
    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(3)
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(4):
        tifffile.imwrite(str(raw / f"m{i}.tif"), rng.poisson(2.0, (6, 768, 768)).astype(np.uint8))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(sorted(str(f) for f in raw.iterdir()))
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=40, patches=0, figures="none"))
    real, seen = pl.process_movie_motion, []

    def crash_on_4th(project, job, movie_id, *a, **k):
        seen.append(movie_id)
        if len(seen) == 4:
            raise RuntimeError("the node went away")
        return real(project, job, movie_id, *a, **k)
    monkeypatch.setattr(pl, "process_movie_motion", crash_on_4th)
    prj.set_status(prj.job(mc.id), "queued")
    with pytest.raises(RuntimeError):
        scheduler.run_job(prj, mc, log=lambda *a: None)
    assert prj.job(mc.id).status == "failed"
    mi = prj.micrographs(mc).sort_values("created")
    assert len(mi) == 3
    paths = [prj.abs(p) for p in mi["path"]]
    with open(paths[-1], "r+b") as f:                            # the last one: cut short
        f.truncate(os.path.getsize(paths[-1]) // 2)
    tmp = paths[0].replace(".mrc", f".tmp{999999}_1.mrc")        # a dead process's temporary file
    open(tmp, "wb").close()
    mtimes = [os.path.getmtime(p) for p in paths[:2]]
    stem3 = mi["stem"].iloc[-1]
    r = scheduler.resume_job(prj, mc, log=lambda *a: None)
    s = prj.summary_of(r)["resumed"]
    assert r.status == "queued" and s["redone"] == [stem3] and "cut short" in s["why"][stem3] and s["kept"] == 2
    assert s["tmp_removed"] == 1 and not os.path.exists(tmp)
    monkeypatch.setattr(pl, "process_movie_motion", real)
    seen.clear()
    scheduler.run_job(prj, mc, log=lambda *a: None)
    assert prj.job(mc.id).status == "finished"
    ids = _rows(prj, "micrographs", mc)
    assert len(ids) == 4 and len(set(ids)) == 4
    assert [os.path.getmtime(p) for p in paths[:2]] == mtimes   # not made again
    from celeris.moviejobs import truncated
    assert all(not truncated(prj.abs(p)) for p in prj.micrographs(mc)["path"])
    assert prj.summary_of(prj.job(mc.id))["resumed"]["redone"] == [stem3]      # kept on the finished job


def test_a_micrograph_made_again_is_picked_again(tmp_path):
    """MotionCtf -> Pick -> Extract failed together; MotionCtf's last micrograph turns out cut short: the Pick's and the
    Extract's rows of that movie (made from the old file) are forgotten with it, so the resumed chain makes all three
    again; their other rows stay."""
    rng = np.random.default_rng(6)
    prj, mc, ids = _project(tmp_path, 3)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    for m in ids:
        _picks(prj, pk, m, rng)
    pl.run(prj, [ex], finish_jobs=False)
    now = time.time()
    for j in (mc, pk, ex):                                       # one process (a chain), killed
        prj.update_params(prj.job(j.id), run_pid=999999, run_host=socket.gethostname(), run_started=now)
        prj.set_status(prj.job(j.id), "failed", dict(error="the process ended without finishing"))
    last = prj.micrographs(mc).sort_values("created")
    with open(prj.abs(last["path"].iloc[-1]), "r+b") as f:
        f.truncate(1000)
    m3 = int(last["movie_id"].iloc[-1])
    scheduler.resume_job(prj, mc, log=lambda *a: None)
    assert all(prj.job(j.id).status == "queued" for j in (mc, pk, ex))
    assert sorted(_rows(prj, "micrographs", mc)) == sorted(set(ids) - {m3})
    assert sorted(_rows(prj, "picks", pk)) == sorted(set(ids) - {m3})
    assert sorted(_rows(prj, "chunks", ex)) == sorted(set(ids) - {m3})
    assert m3 not in set(prj.table(pk, "picks").movies()) and m3 not in set(prj.table(ex, "particles").movies())
    assert prj.summary_of(prj.job(pk.id))["resumed"]["after_input"] == 1


def test_resumed_extract_has_no_duplicate_particles(tmp_path, monkeypatch):
    """Extract crashed on its 3rd micrograph after appending that micrograph's table rows (its stack row never
    written), its 2nd stack cut short: Resume drops the orphan rows, makes the 2nd again; every particle once."""
    rng = np.random.default_rng(4)
    prj, mc, ids = _project(tmp_path, 3)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    for m in ids:
        _picks(prj, pk, m, rng)
    pl.finish(prj, pk)
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    real = pl.process_movie_extract

    def crash_on_3rd(project, job, movie_id, io=None):
        if movie_id != ids[2]:
            return real(project, job, movie_id, io=io)
        real(project, job, movie_id)                             # its stack and table rows written, then the
        with project._db() as c:                                 # process died before its catalog row
            c.execute("DELETE FROM chunks WHERE job_id=? AND movie_id=?", (job.id, movie_id))
        raise RuntimeError("killed")
    monkeypatch.setattr(pl, "process_movie_extract", crash_on_3rd)
    prj.set_status(prj.job(ex.id), "queued")
    with pytest.raises(RuntimeError):
        scheduler.run_job(prj, ex, log=lambda *a: None)
    assert sorted(_rows(prj, "chunks", ex)) == ids[:2]
    with prj._db() as c:
        st2 = prj.abs(c.execute("SELECT stack_path FROM chunks WHERE job_id=? AND movie_id=?", (ex.id, ids[1])).fetchone()[0])
    with open(st2, "r+b") as f:
        f.truncate(os.path.getsize(st2) - 100)
    r = scheduler.resume_job(prj, ex, log=lambda *a: None)
    s = prj.summary_of(r)["resumed"]
    assert prj.movie(ids[1])["stem"] in s["redone"] and s["kept"] == 1
    assert ids[2] not in prj.table(prj.job(ex.id), "particles").movies()      # the orphan rows dropped
    monkeypatch.setattr(pl, "process_movie_extract", real)
    scheduler.run_job(prj, ex, log=lambda *a: None)
    df = prj.particles(ex)
    assert prj.job(ex.id).status == "finished" and sorted(_rows(prj, "chunks", ex)) == ids
    assert df["uid"].is_unique and len(df) == 36
    assert len(prj.table(prj.job(ex.id), "particles").read(["uid"])["uid"]) == 36


def test_a_stopped_motionctf_is_an_input_with_what_it_made(tmp_path):
    """A MotionCtf stopped part way (live or by hand) keeps its micrographs so far: the forms list it as a micrographs
    input and a Pick queued on it starts on those (a stopped live MotionCtf could not be selected in any job). A
    stopped job that made nothing is still not an input; Resume still works."""
    from celeris import jobinputs
    prj, mc, ids = _project(tmp_path, 3)
    rng = np.random.default_rng(3)
    empty = pl.motion_job(prj, prj.job(mc.inputs[0]), pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    for m in ids[:2]:
        _add_mic(prj, mc, m, rng)
    for j in (mc, empty):
        prj.set_status(prj.job(j.id), "cancelled", dict(error="stopped by the user"))
    assert scheduler.stopped_kept(prj) == {mc.id}
    prj.set_status(prj.job(mc.id), "failed", dict(error="RuntimeError: CUDA error"))     # failed: the same
    assert scheduler.stopped_kept(prj) == {mc.id}
    prj.set_status(prj.job(mc.id), "cancelled", dict(error="stopped by the user"))
    names = [c["name"] for c in jobinputs.candidates(prj, "Pick", "micrographs")]
    assert prj.job(mc.id).name in names and prj.job(empty.id).name not in names
    pk = scheduler.queue_job(prj, "Pick", {"micrographs": mc.id}, dict(diameter_a=str(DIAM)))
    assert scheduler.next_job(prj).id == pk.id and prj.job(pk.id).status == "queued"   # ready, not failed
    assert scheduler.ready_count(prj) >= 1
    prj.set_status(prj.job(pk.id), "finished", {})
    bad = scheduler.queue_job(prj, "Pick", {"micrographs": empty.id}, dict(diameter_a=str(DIAM)))
    assert scheduler.next_job(prj) is None
    assert prj.job(bad.id).status == "failed"                   # nothing made: as before
    assert len(prj.micrographs(mc)) == 2
    # the dashboard's job list marks it `kept`, so its job picker and input lists offer it like a finished job (the
    # page used to grey Pick out after a live MotionCtf was stopped: only the server knew the micrographs were usable)
    from fastapi.testclient import TestClient
    from celeris import webapp
    rows = {r["name"]: r for r in TestClient(webapp.create(str(tmp_path / "wd"), prj.root)).get("/api/project").json()["jobs"]}
    assert rows[prj.job(mc.id).name].get("kept") is True and not rows[prj.job(empty.id).name].get("kept")
    assert scheduler.resume_job(prj, mc, log=lambda *a: None).status == "queued"


def test_import_continues_with_new_movies(tmp_path):
    """Continue with new movies on an Import job: the same job takes in the movies new in its folder (no new Import job,
    nothing twice); a truncated MRC waits; through scheduler.queue_rerun too (api / MCP rerun)."""
    from celeris import moviejobs as mj
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(2):
        (raw / f"m{i}.tif").write_bytes(b"x" * 64)
    old = time.time() - 600
    for f in raw.iterdir():
        os.utime(f, (old, old))
    prj = Project(str(tmp_path / "prj"))
    imp = mj.import_job(prj, mj.ImportSettings(movies=str(raw)))
    assert len(prj.movies(imp)) == 2
    assert mj.import_more(prj, imp, log=lambda *a: None) == dict(added=0, skipped=0, total=2)
    (raw / "m2.tif").write_bytes(b"x" * 64)
    hdr = np.zeros(256, np.int32)
    hdr[:4] = (100, 100, 40, 2)                                     # 40 frames of 100 x 100 float32 promised...
    (raw / "m3.mrc").write_bytes(hdr.tobytes() + b"\0" * 4000)     # ...and 1 kB of them there: truncated
    os.utime(raw / "m2.tif", (old, old))
    os.utime(raw / "m3.mrc", (old, old))
    r = scheduler.queue_rerun(prj, imp)
    assert r.id == imp.id and r.status == "finished"
    assert len(prj.movies(imp)) == 3 and len(prj.jobs()) == 1      # the same job, no second Import
    s = prj.summary_of(imp)
    assert s["continued"][-1]["added"] == 1 and s["continued"][-1]["skipped"] == 1
    assert mj.import_more(prj, imp, log=lambda *a: None)["added"] == 0


@needs_device
def test_pick_runs_on_a_stopped_motionctf(tmp_path):
    """Pick + Extract on a MotionCtf stopped after 2 of 4 movies: they run on those 2 and finish (no waiting, no
    'did not finish')."""
    rng = np.random.default_rng(5)
    prj, mc, ids = _project(tmp_path, 4)
    for m in ids[:2]:
        _add_mic(prj, mc, m, rng)
    prj.set_status(prj.job(mc.id), "cancelled", dict(error="stopped by the user"))
    pk = pl.pick_job(prj, prj.job(mc.id), pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    out = pl.run(prj, [prj.job(pk.id), prj.job(ex.id)], log=lambda *a: None)
    assert out.get("processed", 2) == 2
    assert prj.job(pk.id).status == "finished" and prj.job(ex.id).status == "finished"
    assert sorted(_rows(prj, "picks", pk)) == ids[:2] and sorted(_rows(prj, "chunks", ex)) == ids[:2]


@needs_device
def test_curate_rejects_a_micrograph_made_in_the_same_chain(tmp_path):
    """A MotionCtf -> Pick chain going on with new movies (Continue, Live) whose Pick takes a finished Curate job: the
    new micrograph is judged by the Curate limits. They are judged from its catalog row, which the chain's I/O thread
    writes; the chain asked before that row was there, and a micrograph not in the table is accepted - every new
    micrograph was picked, however bad."""
    tifffile = pytest.importorskip("tifffile")
    from celeris import curate as cu
    rng = np.random.default_rng(3)
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(3):
        tifffile.imwrite(str(raw / f"m{i}.tif"), rng.poisson(2.0, (6, 512, 512)).astype(np.uint8))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(sorted(str(f) for f in raw.iterdir()))
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=40, patches=0, figures="none"))
    ids = [int(m) for m in prj.movies()["id"]]
    pl._run(prj, [mc], ids[:2], log=lambda *a: None)
    cur = cu.curate_job(prj, mc, cu.CurateSettings(mode="auto", max_ctf_fit_a=0.5))     # rejects every micrograph
    cu.run_curate(prj, cur, log=lambda *a: None)
    assert not any(cu.accepted(prj, prj.job(cur.id), m) for m in ids[:2])
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=60, curate=cur.id, figures="none"))
    out = pl._run(prj, [prj.job(mc.id), prj.job(pk.id)], ids[2:], log=lambda *a: None, finish_jobs=False)
    assert prj.done(prj.job(mc.id), ids[2]) and out["rejected_by_curate"] == 1
    assert not prj.done(prj.job(pk.id), ids[2])
    # the same for an Extract's micrograph limits (micrograph_limits "panel", the default: CTF fit 8 A here) in a
    # MotionCtf -> Pick -> Extract chain: every micrograph of the chain was extracted
    mc2 = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=40, patches=0, figures="none"), label="b")
    pk2 = pl.pick_job(prj, mc2, pl.PickSettings(diameter_a=60, threshold=-1e9, figures="none", region_filter=False))
    ex2 = pl.extract_job(prj, pk2, pl.ExtractSettings(particle_a=80, box_px=32))
    out = pl._run(prj, [prj.job(j.id) for j in (mc2, pk2, ex2)], ids, log=lambda *a: None, finish_jobs=False)
    assert out["left_out_by_limits"] == 3 and _rows(prj, "chunks", ex2) == []
    # every micrograph left out: the Extract fails at once, naming the limit and where to change it (it finished with
    # 0 particles, and Class2D on it failed with KeyError: 'x_a'); its summary still has the count and the warning
    from celeris import jobview
    with pytest.raises(pl.NoParticles, match=r"left out all 3 micrographs \(ctf_fit_a <= 10 \(default\): 3"):
        pl.finish(prj, prj.job(ex2.id))
    assert prj.job(ex2.id).status == "failed"
    s = prj.summary_of(prj.job(ex2.id))
    assert s["left_out_by_limits"] == 3 and s["left_out_limits"]["ctf_fit_a"] == 3, s
    assert "micrograph panel" in s["error"] and "micrograph_limits none" in s["error"], s
    w = [x for x in s.get("warnings") or [] if "micrograph panel's limits" in x]
    assert len(w) == 1 and w[0].startswith("All 3 micrographs were left out") and "ctf_fit_a <= 10 (default): 3" in w[0], w
    v = jobview.extract_stats(prj, ex2.id)
    assert v["left_out_by_limits"] == 3


def test_drive_keeps_a_stopped_motionctf_usable_after_starting_a_job(tmp_path, monkeypatch):
    """api Project._drive (JobResult.wait from a script) starts a queued job's queued inputs, then the job: a MotionCtf
    stopped with micrographs counts as finished for its users (scheduler.input_status). After it started one job (here
    the Curate, on the CPU) it re-read the statuses without that rule, and the Pick queued on both the stopped
    MotionCtf and the Curate was failed at once: "input ... did not finish"."""
    from types import SimpleNamespace
    from celeris import api, curate as cu
    rng = np.random.default_rng(0)
    prj, mc, ids = _project(tmp_path, n=2)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    prj.set_status(prj.job(mc.id), "cancelled")
    cur = cu.curate_job(prj, mc, cu.CurateSettings(mode="auto"))
    prj.set_status(cur, "queued")
    pk = pl.pick_job(prj, prj.job(mc.id), pl.PickSettings(diameter_a=DIAM, curate=cur.id, figures="none"))
    prj.set_status(prj.job(pk.id), "queued")
    started = []

    def start(st, jid, **kw):                          # (no process: the job is only marked running)
        started.append(jid)
        return SimpleNamespace(pid=10 ** 6 + jid)
    monkeypatch.setattr(scheduler, "start", start)
    ap = api.Project(prj.root)
    ap._drive(prj.job(pk.id))
    assert cur.id in started
    assert prj.job(pk.id).status in ("queued", "running"), prj.summary_of(prj.job(pk.id)).get("error")


def test_suspended_motion_is_a_waiting_input(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import jobinputs, webapp
    p, mc, ids = _project(tmp_path, 2)
    _add_mic(p, mc, ids[0], np.random.default_rng(3))
    p.set_params(mc, live=True, live_yield=4)
    p.set_status(mc, "cancelled")
    cards = jobinputs.candidates(p, "Pick", "micrographs")
    assert [(c["name"], c["status"]) for c in cards] == [(mc.name, "suspended")]
    app = TestClient(webapp.create(str(tmp_path / "wd"), p.root))
    row = next(r for r in app.get("/api/project").json()["jobs"] if r["name"] == mc.name)
    assert row["status"] == "suspended" and not row.get("kept")
    assert app.get("/api/project/job", params={"job": mc.id}).json()["status"] == "suspended"
    pk = scheduler.queue_job(p, "Pick", {"micrographs": mc.id}, dict(diameter_a=str(DIAM)))
    assert scheduler.next_job(p) is None and p.job(pk.id).status == "queued"
