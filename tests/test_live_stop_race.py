# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data safety: a live tick decides on the live.json it read at its start (_Tick.d). A Stop pressed while a
tick runs is respected by the tick's final merge (flush keeps "stopped"), but not by what the tick DOES: _chain_live
reads s["state"] / t.act(k) from the stale copy and resumes a failed job of a stage the user has just stopped. At the
next tick _adopt sees that job running, started after stopped_at, and turns the stage back to "running": the Stop is
undone without the user doing anything. Natural trigger: the motion job failed (out of memory, a transient error the
session retries) and the user presses Stop on the stage while the tick that would retry it is running.

    CELERIS_DEVICE=cpu pytest -q tests/test_live_stop_race.py
"""
import time

import numpy as np

from celeris import livesession as L
from test_live_control import _session


def test_stop_during_tick_is_not_undone(tmp_path, monkeypatch):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(4)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)       # the motion job lags: it would be retried
    time.sleep(0.01)
    p.set_status(p.job(mc.id), "failed", dict(error="torch.OutOfMemoryError: CUDA out of memory"))
    real = L._t_import

    def import_then_user_stops(t):                  # the user's Stop arrives while this tick runs (after it read live.json)
        real(t)
        L.set_stage(p, "motion", state="stopped")
    monkeypatch.setattr(L.movies, "_t_import", import_then_user_stops)
    L.tick(p)
    monkeypatch.setattr(L.movies, "_t_import", real)
    assert L.load(p)["stages"]["motion"]["state"] == "stopped"
    assert p.job(mc.id).status == "failed", f"stage stopped by the user, but its job was {p.job(mc.id).status} again"


def test_stop_during_tick_then_adopted(tmp_path, monkeypatch):
    """The consequence: the queue starts the resumed job, and the next tick adopts it - the stage runs again."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(4)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    time.sleep(0.01)
    p.set_status(p.job(mc.id), "failed", dict(error="torch.OutOfMemoryError: CUDA out of memory"))
    real = L._t_import

    def import_then_user_stops(t):
        real(t)
        L.set_stage(p, "motion", state="stopped")
    monkeypatch.setattr(L.movies, "_t_import", import_then_user_stops)
    L.tick(p)
    monkeypatch.setattr(L.movies, "_t_import", real)
    j = p.job(mc.id)
    if j.status == "queued":                       # what the dashboard's queue does next
        time.sleep(0.01)
        p.update_params(j, run_started=time.time())
        p.set_status(p.job(mc.id), "running")
    L.tick(p)
    assert L.load(p)["stages"]["motion"]["state"] == "stopped", "the user's Stop was undone by the session"


def test_control_stop_before_tick(tmp_path):
    """Control (passes today): the same Stop pressed before the tick starts - the failed job stays failed."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(4)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    time.sleep(0.01)
    p.set_status(p.job(mc.id), "failed", dict(error="torch.OutOfMemoryError: CUDA out of memory"))
    L.set_stage(p, "motion", state="stopped")
    L.tick(p)
    assert p.job(mc.id).status == "failed" and L.load(p)["stages"]["motion"]["state"] == "stopped"


def test_stop_between_the_check_and_the_queueing_of_a_2d_round(tmp_path, monkeypatch):
    """The 2D, ab initio and refine stages (and the extract stage's rewiring) asked t.act() and queued their job later:
    a Stop in between found no job to cancel, the tick queued one, the queue started it and the next tick adopted it -
    the stage ran again. The tick now reads the state again once the job is queued (_Tick.confirm) and cancels it."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=100))
    monkeypatch.setattr(L.jobs, "_mem_down", lambda *a, **k: None)
    real = L._can_make

    def stop_in_window(project, *a, **k):           # the user's Stop arrives after act(), before the job is made
        L.set_stage(project, "class2d", state="stopped")
        return real(project, *a, **k)
    monkeypatch.setattr(L.jobs, "_can_make", stop_in_window)
    L.tick(p)
    monkeypatch.setattr(L.jobs, "_can_make", real)
    d = L.load(p)["stages"]["class2d"]
    assert d["state"] == "stopped" and not d.get("error")
    c2 = p.job(d["job"]) if d.get("job") else None
    assert c2 is None or c2.status == "cancelled", f"the stage is stopped, its job {c2.name} is {c2.status}"
    assert not [r for r in p.jobs().itertuples() if r.type == "Class2D" and r.status in ("queued", "running")]
    L.tick(p)                                       # nothing is adopted, nothing queued
    assert L.load(p)["stages"]["class2d"]["state"] == "stopped"
    assert not [r for r in p.jobs().itertuples() if r.type == "Class2D" and r.status in ("queued", "running")]


def test_a_play_pressed_during_a_tick_is_not_undone_by_its_pause(tmp_path, monkeypatch):
    """A stage's job stopped on its own page pauses the stage at the next tick. ▶ pressed on the card while that tick
    ran (after it read live.json) was overwritten by the tick's pause when it merged: the user pressed ▶ twice."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    time.sleep(0.05)
    p.set_params(p.job(mc.id), run_finished=time.time())
    p.set_status(p.job(mc.id), "cancelled", dict(error="stopped by the user"))
    real = L._t_import

    def play_in_tick(t):
        real(t)
        time.sleep(0.05)
        L.set_stage(t.p, "motion", state="running")
    monkeypatch.setattr(L.movies, "_t_import", play_in_tick)
    L.tick(p)
    monkeypatch.setattr(L.movies, "_t_import", real)
    s = L.load(p)["stages"]["motion"]
    assert s["state"] == "running" and not s.get("auto_paused")
    L.tick(p)                                       # the next tick goes on with the job, as ▶ asked
    assert L.load(p)["stages"]["motion"]["state"] == "running" and p.job(mc.id).status == "queued"
    # without a ▶ the stop on the job's page still pauses the stage
    time.sleep(0.05)
    p.set_params(p.job(mc.id), run_started=time.time() - 60, run_finished=time.time())
    p.set_status(p.job(mc.id), "cancelled", dict(error="stopped by the user"))
    L.tick(p)
    s = L.load(p)["stages"]["motion"]
    assert s["state"] == "paused" and s.get("auto_paused")


def test_a_job_that_dies_soon_after_every_start_is_given_up(tmp_path, monkeypatch):
    """A local movie job's failures in a row were reset as soon as a tick saw it running: one that died 15 - 30 s after
    each start was started again without end (MAX_RETRIES never reached). They are reset only once it has run for
    LOCAL_RAN_S; a job that ran that long starts its count again."""
    monkeypatch.setattr(L.jobs, "_mem_down", lambda *a, **k: None)
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(4)

    def dies(k, ran_s=0.0):
        (folder / f"n{k}.tif").write_bytes(rng.bytes(2048))
        p.import_movies([str(folder / f"n{k}.tif")], job=imp, live=True)
        time.sleep(0.01)
        p.set_params(p.job(mc.id), run_finished=time.time())
        p.set_status(p.job(mc.id), "failed", dict(error="RuntimeError: CUDA error: unspecified launch failure"))
        L.tick(p)
        if p.job(mc.id).status != "queued":
            return False
        p.set_status(p.job(mc.id), "running")                      # the queue starts it ...
        p.set_params(p.job(mc.id), run_started=time.time() - ran_s)
        L.tick(p)                                                  # ... and a tick sees it running
        return True
    starts = 0
    for k in range(12):
        if not dies(k):
            break
        starts += 1
    assert starts == L.MAX_RETRIES, f"started again {starts} times"
    s = L.load(p)["stages"]["motion"]
    assert "times in a row" in (s.get("gave_up") or "") and p.job(mc.id).status == "failed"
    # ▶, and a job that runs for LOCAL_RAN_S between its failures is not "in a row"
    L.set_stage(p, "motion", state="running")
    for k in range(12, 12 + L.MAX_RETRIES + 3):
        assert dies(k, ran_s=L.LOCAL_RAN_S + 5), k
        assert not L.load(p)["stages"]["motion"].get("fails")


def test_the_queue_takes_the_round_between_the_ticks_read_and_its_cancel(tmp_path, monkeypatch):
    """_Tick.confirm, the Stop pressed while the tick made the round: the queue claims that round between confirm's
    read (queued) and its cancel. The refused cancel was swallowed - the job ran despite the Stop and the next tick
    adopted it. It is stopped as the running job it has become."""
    from celeris import scheduler
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=100))
    monkeypatch.setattr(L.jobs, "_mem_down", lambda *a, **k: None)
    real, real_cancel, stopped = L._can_make, scheduler.cancel, []

    def stop_in_window(project, *a, **k):
        L.set_stage(project, "class2d", state="stopped")
        return real(project, *a, **k)

    def cancel(project, job):                       # the queue's claim lands first
        assert scheduler._claim(project, project.job(job))
        return real_cancel(project, job)

    def stop(project, job, **k):
        stopped.append(project.job(job).id)
        project.set_status(project.job(job), "cancelled", {"error": "stopped by the user"})
    monkeypatch.setattr(L.jobs, "_can_make", stop_in_window)
    monkeypatch.setattr(scheduler, "cancel", cancel)
    monkeypatch.setattr(scheduler, "stop", stop)
    L.tick(p)
    c2 = [int(r.id) for r in p.jobs().itertuples() if r.type == "Class2D"]
    assert c2 and stopped == c2[-1:], (c2, stopped)
    assert p.job(c2[-1]).status == "cancelled" and L.load(p)["stages"]["class2d"]["state"] == "stopped"


def test_the_run_a_stop_was_for_is_never_adopted(tmp_path):
    """A stage stopped while the queue was starting its job: the start writes the run's time after the Stop, and the
    stop itself may be refused (another dashboard is starting it). That run read as "started on its page after the
    stop" and the tick adopted it: the stage ran again. The Stop records the run's claim (run_attempt); only a run of
    another claim - started on the job's page since - is adopted."""
    from celeris import scheduler
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.set_status(p.job(ex.id), "queued", {})
    assert scheduler._claim(p, p.job(ex.id))                     # the queue is starting it
    p.update_params(p.job(ex.id), run_pid=1, run_host="elsewhere")      # (not to be stopped from here)
    try:
        L.set_stage(p, "extract", state="stopped")
    except ValueError:
        pass
    assert L.load(p)["stages"]["extract"]["state"] == "stopped"
    time.sleep(0.01)
    p.update_params(p.job(ex.id), run_started=time.time())       # the start's own write, after the Stop
    if p.job(ex.id).status != "running":
        p.set_status(p.job(ex.id), "running", {})
        p.update_params(p.job(ex.id), run_attempt=L.load(p)["stages"]["extract"]["stopped_attempt"])
    L.tick(p)
    assert L.load(p)["stages"]["extract"]["state"] == "stopped"  # not adopted
    p.update_params(p.job(ex.id), run_attempt="another", run_started=time.time())   # started again on its page
    L.tick(p)
    assert L.load(p)["stages"]["extract"]["state"] == "running"
