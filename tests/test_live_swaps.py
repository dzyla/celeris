# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live session's picking stage changed while it runs (CPU, a few seconds; no job processes - the catalog as the
jobs leave it). Replays what broke one Live session: a general DeepPick started, stopped, swapped for a
ManualPick, a blob Pick without a particle size, learned pickers made on an Extract stopped before it extracted
anything and on one that "finished" with 0 micrographs; the movie jobs told the collection was over at once (the
movies had been imported before the session); a job the session stopped read as stopped by the user; jobs retried for
failures that come back every time; Extract and DeepPick pinned to a GPU held by a MotionCtf started as an ordinary job.

    pytest -q tests/test_live_swaps.py
"""
import os
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from celeris import deeppick as dp
from celeris import livesession as L
from celeris import pipeline as pl
from celeris import scheduler
from celeris.project import Project


def _project(tmp_path, n_movies=3):
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    L._sizes.clear()
    L._folder.clear()
    return p, imp, mc, folder, rng


def _mic(p, mc, m):
    path = p.job(mc.id).per_movie("Micrographs", p.movie(int(m)), ".mrc")
    p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
    ctf = SimpleNamespace(defocus_u=15000.0, defocus_v=15000.0, angle=0.0, fit_res_a=5.0)
    p.add_micrograph(p.job(mc.id), int(m), path, 1.0, (64, 64), ctf)


def _picks(p, pk, m, n, rng):
    xy = rng.uniform(100, 4000, (n, 2))
    p.add_picks(p.job(pk.id), int(m), dict(xy_a=xy, score=rng.uniform(0, 1, n)), np.ones(n, bool), 0.1)
    return xy


def _particles(p, ex, m, xy, rng):
    p.add_particles(p.job(ex.id), int(m), xy, rng.standard_normal((len(xy), 8, 8)).astype(np.float32), 4.0,
                    columns=dict(score=rng.uniform(0, 1, len(xy)).astype(np.float32)))


def _fake_stop(monkeypatch, log=None):
    """scheduler.stop without processes: a running job becomes cancelled "stopped by the user" (what stop() writes)."""
    def stop(project, j, grace=15.0):
        j = project.job(j)
        if log is not None:
            log.append(j.id)
        project.set_status(j, "cancelled", dict(project.summary_of(j), error="stopped by the user"))
        return project.job(j.id)
    monkeypatch.setattr(scheduler, "stop", stop)


def _running(p, j, **params):
    """Marked running as the queue's process does, by a process that has since gone (resume_job refuses a job whose
    process still runs: here the test's own)."""
    p.set_status(p.job(j.id), "running", {})
    p.update_params(p.job(j.id), run_pid=4_000_000 + j.id, run_host=socket.gethostname(), **params)


def _stage(p, k):
    return L.load(p)["stages"][k]


def _rows(p):
    return {r["stage"]: r for r in L.status(p)["stages"]}


def _no_failed(p):
    rows = p.jobs()
    return [n for n, st in zip(rows["name"], rows["status"]) if st == "failed"]


# ------------------------------------------------------------------------------------------------ live jobs' end
def test_live_job_waits_for_an_input_that_failed_or_was_stopped(tmp_path, monkeypatch):
    """An Extract of a Live session "finished" in 1.8 s with 0 micrographs: told the collection was over, it took
    its DeepPick's failure for the end of its input. A live job now ends only once its input has finished."""
    monkeypatch.setattr(pl, "LIVE_POLL_S", 0.05)
    monkeypatch.setattr(pl, "LIVE_REFRESH_S", 0.0)
    monkeypatch.setattr(pl, "finish", lambda project, job, status="finished": project.set_status(
        project.job(job.id), status, dict(project.summary_of(job), status=status)))
    p, imp, mc, folder, rng = _project(tmp_path)
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    p.set_status(p.job(mc.id), "finished", {})
    p.set_status(p.job(pk.id), "failed", dict(error="ValueError: something"))
    p.update_params(p.job(ex.id), live=True, live_end=True)
    _running(p, ex)
    monkeypatch.setattr(pl, "_run", lambda *a, **k: dict(processed=0))
    stop = threading.Event()
    out = {}
    th = threading.Thread(target=lambda: out.update(pl._live(p, [p.job(ex.id)], lambda *a: None, stop)), daemon=True)
    th.start()
    time.sleep(0.5)
    assert th.is_alive() and p.job(ex.id).status == "running"          # waits: the Pick may be resumed or swapped
    p.set_status(p.job(pk.id), "cancelled", dict(error="stopped by the user"))
    time.sleep(0.3)
    assert th.is_alive()
    p.set_status(p.job(pk.id), "finished", {})                          # resumed and done: now it ends
    th.join(10)
    assert not th.is_alive() and out.get("status") == "finished"
    assert pl.input_done(None) and not any(pl.input_done(SimpleNamespace(status=st)) for st in (
        "running", "queued", "waiting", "failed", "cancelled"))


# ------------------------------------------------------------------------------------------------ learned pickers
def _chain(p, mc, rng, n=12):
    """A Pick + Extract on every micrograph of mc (n particles each), finished."""
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    for m in p.movies()["id"]:
        _particles(p, ex, m, _picks(p, pk, m, n, rng), rng)
    return pk, ex


def test_learned_picker_refuses_good_particles_that_are_not_there(tmp_path):
    """A DeepPick on an Extract stopped before it extracted anything and one on an Extract that finished with 0
    particles were made, then failed again and again. Now refused when made, saying what to choose; a job still to
    run is taken as before (the picker waits for it); a Live session's running Extract gives its particles so far."""
    p, imp, mc, folder, rng = _project(tmp_path)
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    p.set_status(p.job(mc.id), "finished", {})
    pk, ex = _chain(p, mc, rng)
    s = dp.DeepPickSettings(diameter_a=150.0)
    empty = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    p.set_status(p.job(empty.id), "cancelled", dict(error="stopped by the user"))
    with pytest.raises(ValueError, match="stopped before it made anything"):
        dp.deeppick_job(p, mc, empty.id, s)
    p.set_status(p.job(empty.id), "finished", {})
    with pytest.raises(ValueError, match="holds no particles on the micrographs"):
        dp.deeppick_job(p, mc, empty.id, s)
    p.set_status(p.job(empty.id), "queued", {})                      # queued ahead: as before
    assert dp.deeppick_job(p, mc, empty.id, s).params["positives"] == empty.id
    p.set_status(p.job(pk.id), "finished", {})
    p.set_status(p.job(ex.id), "running", {})
    p.update_params(p.job(ex.id), live=True)                          # a Live session's Extract: never finishes
    n_sel = len(p.jobs("Select"))
    j = dp.deeppick_job(p, mc, ex.id, s)
    sel = p.job(j.params["positives"])
    assert sel.type == "Select" and len(p.jobs("Select")) == n_sel + 1
    assert len(p.selected_uids(sel)) == 3 * 12 and sel.params["source"] == ex.id
    _running(p, pk, live=True)
    with pytest.raises(ValueError, match="picks live"):
        dp.deeppick_job(p, mc, pk.id, s)
    other = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    _running(p, other, live=True)
    with pytest.raises(ValueError, match="extracted no particles yet"):
        dp.deeppick_job(p, mc, other.id, s)


def test_set_stage_refuses_jobs_that_cannot_run_there(tmp_path, monkeypatch):
    """Choosing a stage's job: a picking job on another MotionCtf's micrographs, a learned picker on good particles
    that ended without any, an Extract of another picking job than the pick stage's - refused with what to do."""
    _fake_stop(monkeypatch)
    p, imp, mc, folder, rng = _project(tmp_path)
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    p.set_status(p.job(mc.id), "finished", {})
    pk, ex = _chain(p, mc, rng)
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    other = p.new_job("MotionCtf", dict(apix=1.0), [imp], "other")
    elsewhere = scheduler.queue_job(p, "Pick", dict(micrographs=other.id), dict(diameter_a=150.0, figures="none"))
    with pytest.raises(ValueError, match="the motion stage has"):
        L.set_stage(p, "pick", job=elsewhere.id)
    pk2 = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none"))
    ex2 = scheduler.queue_job(p, "Extract", dict(picks=pk2.id), dict(particle_a=180.0))
    with pytest.raises(ValueError, match="the pick stage has"):
        L.set_stage(p, "extract", job=ex2.id)
    good = dp.deeppick_job(p, mc, ex.id, dp.DeepPickSettings(diameter_a=150.0))   # (Extract finished: fine)
    p.set_status(p.job(ex.id), "cancelled", dict(error="stopped"))
    with p._db() as c:                                   # it ended without particles after all
        c.execute("DELETE FROM chunks WHERE job_id=?", (ex.id,))
    with pytest.raises(ValueError, match="can never start|cannot run"):
        L.set_stage(p, "pick", job=good.id)
    assert _stage(p, "pick")["job"] == pk.id


# ------------------------------------------------------------------------------------------------ one session's sequence
def test_owner_sequence_swapping_pickers(tmp_path, monkeypatch):
    """One Live session, replayed on the catalog: movies imported before the session (the collection reads as over at
    once), MotionCtf running as an ordinary job, a general DeepPick as the pick stage, stopped; a ManualPick put in its
    place (waiting for the user), a Class2D made by hand on the Extract; the DeepPick chosen again; a blob Pick without
    a particle size; a learned picker on the running Extract. No job fails, none is read as stopped by the user, the
    cards say what each stage waits for, and the GPU pin never names a GPU without room."""
    stopped = []
    _fake_stop(monkeypatch, stopped)
    monkeypatch.setattr(L.gpus, "_room", lambda g, share: False)          # the MotionCtf's GPU is full (as in that session: share 1)
    p, imp, mc, folder, rng = _project(tmp_path, 4)
    with p._db() as c:                                   # imported an hour ago: "no new movie for a while"
        c.execute("UPDATE movies SET added=?", (time.time() - 3600,))
    for m in list(p.movies()["id"])[:2]:
        _mic(p, mc, m)
    _running(p, mc, run_gpus=[1], run_live=False)                     # started before the session, not live
    L.set_stage(p, "import", job=imp.id, state="running")
    L.set_stage(p, "motion", job=mc.id)
    assert _stage(p, "motion")["state"] == "running"                  # its job runs: the card is not "stopped"
    gen = dp.deeppick_job(p, mc, None, dp.DeepPickSettings(diameter_a=150.0))
    L.set_stage(p, "pick", job=gen.id, state="running")
    ex = scheduler.queue_job(p, "Extract", dict(picks=gen.id), dict(particle_a=180.0), params=dict(gpu_busy_ok=True))
    L.set_stage(p, "extract", job=ex.id, state="running")
    assert p.job(gen.id).params.get("live")
    did = L.tick(p)
    assert sum("the collection is over" in t for t in did) == 1, did
    L.tick(p)
    assert sum("the collection is over" in e["text"] for e in L.load(p)["events"]) == 1   # once, not per job
    assert not any("ends once it has done what came" in e["text"] for e in L.load(p)["events"])
    assert "ordinary job" in _rows(p)["motion"]["why"]
    # the DeepPick runs, picks two micrographs, the Extract extracts them
    _running(p, gen, run_live=True)
    _running(p, ex, run_live=True)
    for m in list(p.movies()["id"])[:2]:
        _particles(p, ex, m, _picks(p, gen, m, 10, rng), rng)
    L.tick(p)
    # the user stops it on its page: the stage pauses
    scheduler.stop(p, p.job(gen.id))
    L.tick(p)
    assert _stage(p, "pick")["state"] == "paused"
    # a ManualPick in its place; a Class2D made by hand on the old Extract for the 2D stage
    from celeris.manualpick import ManualPickSettings, manualpick_job
    man = manualpick_job(p, mc, ManualPickSettings(diameter_a=150.0))
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=50))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "pick", job=man.id)                   # (no ▶: the stage paused by the stop goes on with it)
    assert _stage(p, "pick")["state"] == "running"
    L.tick(p)
    ex2 = p.job(_stage(p, "extract")["job"])
    assert ex2.id != ex.id and int(ex2.params["picks"]) == man.id
    assert ex2.params.get("gpu_busy_ok")                 # the user's GPU choice carried to the job made after it
    assert p.job(c2.id).status == "cancelled" and p.job(c2.id).params.get("live_replaced")     # not failed
    assert p.job(ex.id).status == "cancelled" and p.job(ex.id).params.get("live_replaced")
    rows = _rows(p)
    assert "waits for you" in rows["pick"]["why"], rows["pick"]
    assert rows["extract"]["why"].startswith(f"waiting for {man.name}"), rows["extract"]
    # the general DeepPick chosen again (it was stopped by the user before): resumed, not "stopped on its page"
    L.set_stage(p, "pick", job=gen.id)
    did = L.tick(p)
    assert not any("stopped on its page" in t for t in did), did
    assert _stage(p, "pick")["state"] == "running" and p.job(gen.id).status == "queued"
    assert p.job(gen.id).params.get("gpus", "auto") in ("auto", "")           # no pin on a GPU without room
    ex3 = p.job(_stage(p, "extract")["job"])
    assert ex3.id == ex.id and not ex3.params.get("live_replaced")     # its Extract back, not a third one
    L.tick(p)
    assert p.job(ex.id).status == "queued" and p.job(ex.id).params.get("live")   # resumed: what it cut is kept
    assert len(p.jobs("Extract")) == 2
    assert p.job(ex2.id).status == "cancelled" and p.job(ex2.id).params.get("live_replaced")
    # a blob Pick without a particle size: its Extract's box follows the size once measured
    blob = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=0.0, figures="none"))
    p.set_status(p.job(blob.id), "waiting", dict(waiting="set the particle size (measure it on a micrograph)"))
    L.set_stage(p, "pick", job=blob.id)
    L.tick(p)
    ex4 = p.job(_stage(p, "extract")["job"])
    assert int(ex4.params["picks"]) == blob.id and float(ex4.params.get("particle_a") or 0) == 0.0
    rows = _rows(p)
    assert "particle size" in rows["pick"]["why"] and "particle size" in rows["extract"]["why"], rows
    # a learned picker trained on the particles the Extract of the DeepPick had made (stopped with them: final)
    lp = dp.deeppick_job(p, mc, ex.id, dp.DeepPickSettings())
    assert lp.params["positives"] == ex.id and lp.params["diameter_a"] == 150.0
    L.set_stage(p, "pick", job=lp.id)
    L.tick(p)
    ex5 = p.job(_stage(p, "extract")["job"])
    assert int(ex5.params["picks"]) == lp.id and p.job(lp.id).params.get("live")
    assert not _no_failed(p), _no_failed(p)
    assert sum("stopped on its page" in e["text"] for e in L.load(p)["events"]) == 1     # the user's own stop only


def test_transient_failures_only_are_retried(tmp_path, monkeypatch):
    """A learned picker failing with "has no particles" is not started again; a locked catalog (a MotionCtf's
    crash) is, up to MAX_RETRIES times."""
    _fake_stop(monkeypatch)
    p, imp, mc, folder, rng = _project(tmp_path)
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    p.set_status(p.job(mc.id), "finished", {})
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    for k, j in (("import", imp), ("motion", mc), ("pick", pk)):
        L.set_stage(p, k, job=j.id, state="running")
    p.set_status(p.job(pk.id), "running", {})
    p.set_status(p.job(pk.id), "failed", dict(error="sqlite3.OperationalError: database is locked"))
    L.tick(p)
    assert p.job(pk.id).status == "queued"
    p.set_status(p.job(pk.id), "running", {})
    p.set_status(p.job(pk.id), "failed", dict(error="ValueError: 011_extract has no particles on the micrographs"))
    did = L.tick(p)
    assert p.job(pk.id).status == "failed" and any("no particles" in t for t in did)
    L.tick(p)
    assert p.job(pk.id).status == "failed"
    assert "same way" in _rows(p)["pick"]["stall"]


# ------------------------------------------------------------------------------------------------ 2D
def test_short_collection_gets_its_2d_round(tmp_path, monkeypatch):
    """All movies present (or a short collection): the Extract has finished below min_particles once the collection
    is over - continuous 2D starts on what there is (it waited for 20,000 for ever). A continuous 2D on an Extract that
    was replaced and stopped is stopped (it would wait for that Extract for ever), and starts again on the new one."""
    _fake_stop(monkeypatch)
    p, imp, mc, folder, rng = _project(tmp_path)
    with p._db() as c:
        c.execute("UPDATE movies SET added=?", (time.time() - 3600,))
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    pk, ex = _chain(p, mc, rng, n=30)
    for j in (mc, pk):
        p.set_status(p.job(j.id), "finished", {})
    p.update_params(p.job(ex.id), live=True)
    _running(p, ex)
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    L.set_stage(p, "class2d", state="running")
    L.tick(p)
    assert L.load(p)["stages"]["class2d"].get("job") is None           # extract still running: waits
    assert "first round at 20,000" in _rows(p)["class2d"]["why"]
    p.set_status(p.job(ex.id), "finished", {})
    L.tick(p)
    c2 = p.job(_stage(p, "class2d")["job"])
    assert c2.type == "Class2D" and c2.params.get("live") and c2.params["particles"] == ex.id
    # the pick stage changed: a new Extract; the running 2D on the old one (stopped) is stopped, not left waiting
    _running(p, c2)
    pk2 = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    p.set_status(p.job(ex.id), "running", {})
    L.set_stage(p, "pick", job=pk2.id)
    L.tick(p)
    assert p.job(ex.id).status == "cancelled"
    L.tick(p)
    assert p.job(c2.id).status == "cancelled" and p.job(c2.id).params.get("live_replaced")
    assert not _no_failed(p)


# ------------------------------------------------------------------------------------------------ GPUs
def test_gpu_pin_only_where_there_is_room(tmp_path, monkeypatch):
    """A movie job started on its own goes to the GPU the session's live movie jobs share - only when that GPU has a
    slot for it in the ledger (a MotionCtf held GPU 1 alone, and a DeepPick and an Extract would wait for it for
    hours); a queued job pinned to a GPU without room, waiting for it, may go anywhere."""
    p, imp, mc, folder, rng = _project(tmp_path)
    monkeypatch.setattr(L.gpus, "gpu_share", lambda project=None: dict(movies=3, class2d=None, three_d=None))
    _running(p, mc, run_gpus=[1], live=True)
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    p.set_status(p.job(pk.id), "cancelled", {})
    monkeypatch.setattr(L.gpus, "_room", lambda g, share: True)
    assert L._chain_gpu(p, p.job(pk.id)) == "1"
    monkeypatch.setattr(L.gpus, "_room", lambda g, share: False)
    assert L._chain_gpu(p, p.job(pk.id)) == ""
    p.update_params(p.job(pk.id), gpus="1", live_gpus=True)
    p.set_status(p.job(pk.id), "queued", dict(gpu_wait="GPU 1: project x job 002"))
    L._make_live(p, "pick", p.job(pk.id))
    assert p.job(pk.id).params["gpus"] == "auto" and not p.job(pk.id).params.get("live_gpus")

    from celeris import gpulock

    class Led:
        def __init__(self, used, limit):
            self.row = dict(index=1, used=used, limit=limit, excluded=False)

        def snapshot(self, table=None, indices=None):
            return dict(gpus=[self.row])
    monkeypatch.undo()
    monkeypatch.setattr(gpulock, "claim_table", lambda table=None, positional_ok=True: [])   # (no nvidia-smi read)
    for used, limit, share, ok in ((1, 1, 3, False), (1, 3, 3, True), (2, 3, 3, True), (3, 3, 3, False),
                                   (0, 8, 1, True), (1, 8, 1, False)):
        monkeypatch.setattr(gpulock, "ledger", lambda u=used, li=limit: Led(u, li))
        assert L._room(1, share) is ok, (used, limit, share)


def test_deleted_stage_jobs_are_never_revived(tmp_path, monkeypatch):
    """A Live session after its user deleted 005-013 while the stages still named them: ▶ on a stage whose job was
    deleted queues nothing (it asks for another job), a deleted job cannot be chosen, and the 2D stage makes its own."""
    _fake_stop(monkeypatch)
    p, imp, mc, folder, rng = _project(tmp_path)
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    p.set_status(p.job(mc.id), "cancelled", dict(error="stopped by the user"))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="stopped")
    for j in (pk, ex):
        p.set_status(p.job(j.id), "deleted", {})
    for k in ("pick", "extract"):
        L.set_stage(p, k, state="running")
    L.tick(p)
    assert p.job(pk.id).status == "deleted" and p.job(ex.id).status == "deleted"
    rows = _rows(p)
    assert rows["pick"]["job"] is None and "was deleted: choose another" in rows["pick"]["why"], rows["pick"]
    assert "was deleted" in rows["extract"]["why"]
    with pytest.raises(ValueError, match="deleted"):
        L.set_stage(p, "pick", job=pk.id)


def test_stopping_a_stage_cancels_its_job_not_started_yet(tmp_path, monkeypatch):
    """■ on a stage whose job waits for a GPU (queued): the job is cancelled - else it would start once a GPU frees and
    the stopped stage would adopt it as running again; ▶ queues the same job again."""
    _fake_stop(monkeypatch)
    p, imp, mc, folder, rng = _project(tmp_path)
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    _running(p, mc, run_live=True)
    _running(p, pk, run_live=True)
    L.tick(p)
    assert p.job(ex.id).status == "queued"
    L.set_stage(p, "extract", state="stopped")
    assert p.job(ex.id).status == "cancelled"
    L.tick(p)
    assert p.job(ex.id).status == "cancelled" and _stage(p, "extract")["state"] == "stopped"
    time.sleep(0.01)
    L.set_stage(p, "extract", state="running")
    L.tick(p)
    assert p.job(ex.id).status == "queued" and _stage(p, "extract")["job"] == ex.id
    assert not _no_failed(p)


def test_continuous_2d_makes_room_for_a_waiting_movie_job(tmp_path, monkeypatch):
    """One 24 GB GPU holds 3 session jobs: with the Extract stopped and started again, continuous 2D (waiting between
    rounds) held the Extract's slot - the Extract waited for the slot and 2D for new particles, for ever. 2D stops
    (not "stopped by the user": the stage stays running) and starts again from its round once particles come."""
    _fake_stop(monkeypatch)
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [3])
    p, imp, mc, folder, rng = _project(tmp_path)
    L.configure(p, gpu_yield=True)
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    pk, ex = _chain(p, mc, rng, n=30)
    p.update_params(p.job(ex.id), live=True)
    _running(p, mc, live=True)
    _running(p, pk, live=True)
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=10),
                             params=dict(live=True, stream=True, live_extracted=90))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    _running(p, c2, run_gpus=[3])
    p.write_summary(p.job(c2.id), dict(live=dict(state="waiting", round=1, extracted=60, particles=60)))
    L.tick(p)
    assert p.job(c2.id).status == "running"               # the Extract has its slot (queued, no GPU wait): nothing
    p.set_status(p.job(ex.id), "queued", dict(gpu_wait="GPU 3: project prj job 002 and 2 more, {t:%d}" % time.time()))
    did = L.tick(p)
    assert p.job(c2.id).status == "cancelled" and p.job(c2.id).params.get("live_yield"), did
    assert any("makes room for" in t for t in did) and _stage(p, "class2d")["state"] == "running"
    assert _rows(p)["class2d"]["key"].startswith("made room on its GPU")
    assert "{t:" not in _rows(p)["extract"]["why"] and "{t:" not in str(_rows(p)["class2d"]["why"])
    _running(p, ex, live=True)                             # the Extract runs: 2D (30 new since its round) goes on,
    L.tick(p)                                              # the same job, queued behind it
    assert p.job(c2.id).status == "queued" and not p.job(c2.id).params.get("live_yield")
    _running(p, mc, live=True, run_gpus=[3])               # the three movie jobs hold the GPU's 3 slots: the card says so
    _running(p, pk, live=True, run_gpus=[3])
    _running(p, ex, live=True, run_gpus=[3])
    p.update_params(p.job(c2.id), jobs_per_gpu=3)
    p.write_summary(p.job(c2.id), dict(p.summary_of(p.job(c2.id)), gpu_wait="GPU 3: project prj job 002 and 2 more"))
    L.tick(p)
    assert "hold the 3 slots of this GPU" in _rows(p)["class2d"]["why"]
    assert _stage(p, "class2d")["job"] == c2.id and not _no_failed(p)


def test_session_limit_prevents_pinning_to_full_gpu_without_ledger(tmp_path, monkeypatch):
    p, imp, mc, folder, rng = _project(tmp_path)
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0, 1, 2])
    _running(p, mc, run_gpus=[1], live=True)
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    L.configure(p, jobs_per_gpu=1)
    assert L._chain_gpu(p, pk) == ""
    L.configure(p, jobs_per_gpu=3)
    assert L._chain_gpu(p, pk) == "1"
