# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live STA session: behaviour kept safe (CPU-capable).

- old pick jobs: a TomoPick that picked before per-uid half records keeps the behaviour it was made with (no record, no
  halves_per_uid, its extraction regroups); a new job records halves (pick_halves 2);
- template / blob halves: the plane at the median x of the kept picks (the batch split), given to every candidate;
- sphere particles: each sphere's in-plane angles from its own generator (a threshold change keeps them);
- a paused live job does no per-tilt GPU work (between_paused False);
- work slots: at most memory_share session jobs compute on one GPU at once;
- a failed refinement round is tried again after a back-off without waiting for growth, at most LIVE_MAX_RETRIES
  times in a row;
- a re-cut series is written as a new generation of stack files; older ones are removed only when no running job
  reads the extraction;
- a finished batch job chosen for a stage is never revived: a new job like it takes the stage;
- after the collection, a stage whose input changed (a threshold applied on the pick job) runs again;
- a series whose .mdoc grows after it was taken in (a pause longer than stable_s) is taken in again;
- a final round given up on is tried again on a changed input, once, not re-queued every tick;
- a failed round gives back its images and host-ledger reservation before its back-off;
- old stack generations go once no round reads them - between Live rounds, at the end;
- the particles / ptilts tables and the tilt series are read as one pass wrote them;
- work slots: other flock errors compute without a slot; none on the CPU; keyed by host; paused while waiting
  abandons; one range per GPU across memory_share values (n1-n4);
- import with auto off still ends the collection, and one ▶ is one import (n6); the sphere generator's key is the
  stored float32 values (n7); the carry hash ignores settings at their defaults (n9);
- a clean-up never removes the generation being written; without flock a refinement's own clean-up still
  removes old ones, and the no-slot note is logged once; the retry back-off holds across new inputs; a
  batch job chosen with no job before it waits, and the first import's ▶ is one import;
- a pass removes the stacks a killed pass left (newer than the table, or of series it does not hold); the no-slot
  note is per project; slot waiters go in the order they came.
"""
import json
import os
import threading
import time

import numpy as np
import pytest
import torch

from celeris import livesession, livesta, tomo_pick, tomo_stream, tomojobs
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet

from test_live_sta import APIX, _age_all, _folders, _old, _settings
from test_tomo_skip_series import _write_series


# -------------------------------------------------------------------------------- old pick jobs
def test_old_pick_job_keeps_old_halves(tmp_path):
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    old = P.new_job("TomoPick", dict(mode="spheres"), ())
    os.makedirs(os.path.join(old.path, "picks"))          # it picked before the halves record existed
    assert tomo_pick.halves_per_uid(P, old) is False
    assert P.job(old.id).params[tomo_pick.HALVES_PARAM] == 1
    os.makedirs(os.path.join(old.path, "data"), exist_ok=True)
    assert tomo_pick.halves_per_uid(P, P.job(old.id)) is False   # decided once: a record written later changes nothing
    new = P.new_job("TomoPick", dict(mode="spheres"), ())
    assert tomo_pick.halves_per_uid(P, new) is True
    assert P.job(new.id).params[tomo_pick.HALVES_PARAM] == 2
    os.makedirs(os.path.join(new.path, "picks"))           # its own picks later: still per uid
    assert tomo_pick.halves_per_uid(P, P.job(new.id)) is True


# -------------------------------------------------------------------------------- template / blob halves
def test_fill_halves_at_the_kept_median():
    x = np.r_[np.linspace(0, 10, 50), np.linspace(100, 200, 50)]       # kept ones all on the left
    keep = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    cols = dict(uid=np.arange(100), x_a=x, y_a=np.zeros(100), z_a=np.zeros(100), keep=keep,
                subset=np.zeros(100, np.int8))
    out = tomo_pick.fill_halves(cols)
    sub = np.asarray(out["subset"])
    assert set(np.unique(sub)) == {1, 2}
    k = sub[keep]
    assert abs(int((k == 1).sum()) - int((k == 2).sum())) <= 1          # the kept picks split in two equal halves
    assert (sub[~keep] == 2).all()                                      # the others on the side of their x
    assert np.array_equal(tomo_pick.fill_halves(dict(out))["subset"], sub)   # given halves stay


# -------------------------------------------------------------------------------- m1: per-sphere angles
def test_sphere_angles_do_not_depend_on_other_spheres():
    c = np.array([[0.0, 0.0, 0.0], [400.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    r = np.array([120.0, 150.0, 130.0])
    both = tomo_pick.spheres_to_particles("TS", c, r, 60.0, 1, seed=3, per_sphere=True)
    one = tomo_pick.spheres_to_particles("TS", c[[2, 1]], r[[2, 1]], 60.0, 1, seed=3, per_sphere=True)
    for col in ("sub_rot", "sub_tilt", "sub_psi"):
        a = np.asarray(both[col])[np.isclose(both["x_a"], 400.0, atol=200) & (np.abs(both["y_a"]) < 200)]
        b = np.asarray(one[col])[np.isclose(one["x_a"], 400.0, atol=200) & (np.abs(one["y_a"]) < 200)]
        assert len(a) and np.allclose(np.sort(a), np.sort(b))


# -------------------------------------------------------------------------------- paused: no per-tilt work
def test_paused_job_does_no_per_tilt_work(tmp_path, monkeypatch):
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    up = P.new_job("TomoImport", {}, ())
    P.set_status(up, "finished", {})
    j = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=up.id), {})
    P.update_params(j, live=True, live_paused=True)
    monkeypatch.setattr(tomo_stream, "POLL_S", 0.0)
    called, notes = [], []
    real_note = tomo_stream._note

    def note(project, job, state, **kw):
        notes.append(state)
        if len(notes) == 4:
            project.update_params(project.job(job.id), live_stop=True)
        return real_note(project, job, state, **kw)
    monkeypatch.setattr(tomo_stream, "_note", note)
    tomo_stream.run(P, P.job(j.id), lambda: {}, log=lambda *a: None, between=lambda: called.append(1),
                    between_paused=False)
    assert not called and "paused" in notes
    P.update_params(P.job(j.id), live_stop=False)            # TomoPick's between (CPU) still runs while paused
    notes.clear()
    tomo_stream.run(P, P.job(j.id), lambda: {}, log=lambda *a: None, between=lambda: called.append(1))
    assert called


# -------------------------------------------------------------------------------- work slots
def test_work_slots_limit_concurrent_work(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    up = P.new_job("TomoImport", {}, ())
    jobs = []
    for _ in range(3):
        j = tomojobs.new_job(P, "TomoAlign", dict(tilts=up.id), {})
        P.update_params(j, live=True, live_share=True, memory_share=2)
        jobs.append(P.job(j.id))
    monkeypatch.setattr(tomo_stream, "_on_cpu", lambda: False)    # (slots are for GPUs: none on the CPU)
    monkeypatch.setattr(tomo_stream, "WORK_POLL_S", 0.01)
    lock = threading.Lock()
    now, peak = [0], [0]

    def work(j):
        with tomo_stream.work_slot(P, j, log=lambda *a: None):
            with lock:
                now[0] += 1
                peak[0] = max(peak[0], now[0])
            time.sleep(0.2)
            with lock:
                now[0] -= 1
    th = [threading.Thread(target=work, args=(j,)) for j in jobs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert peak[0] == 2
    plain = tomojobs.new_job(P, "TomoAlign", dict(tilts=up.id), {})      # not a session job: no slot
    with tomo_stream.work_slot(P, P.job(plain.id)):
        pass


# -------------------------------------------------------------------------------- a failed round
class _FakeSet:
    n_now = 0

    c = 8

    def __init__(self, n):
        self.n, self.box_a = n, 8 * 6.0

    def box_for(self, res):
        return 8

    def auto_box(self, res):
        return 8


def _refine_harness(tmp_path, monkeypatch, counts, fail_rounds, end_at):
    from celeris import maputil
    from celeris import tomo_refine as tf
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex = P.new_job("TomoExtract", {}, ())
    P.set_status(ex, "finished", dict(particles=0))
    ref = str(tmp_path / "ref.mrc")
    maputil.write_mrc(ref, np.zeros((8, 8, 8), np.float32), 6.0)
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C1", reference_map=ref))
    P.update_params(j, live=True, live_min_particles=1000, live_grow=0.5)
    looks, tries = [], []

    def extracted(project, e):
        n = counts[min(len(looks), len(counts) - 1)]
        looks.append(n)
        if len(looks) == end_at:
            project.update_params(project.job(j.id), live_end=True)
        _FakeSet.n_now = n
        return n

    def refine_from(project, S, b, start, s, dev, log, res_start=None, start_at=None, mask_job=None):
        tries.append(S.n)
        if len(tries) in fail_rounds:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        v = torch.zeros((8, 8, 8))
        return dict(res=20.0 - len(tries), halves=(v, v), map=v, apix=6.0), None, None

    def write_refinement(project, job, S, out, s, start, ref_prior, lr_opts, secs, log):
        for f in ("half1_unfil.mrc", "half2_unfil.mrc"):
            maputil.write_mrc(job.out(f), np.ones((8, 8, 8), np.float32), 6.0)
        return dict(resolution_a=out["res"], particles=S.n)

    monkeypatch.setattr(tf, "LIVE_POLL_S", 0.0)
    monkeypatch.setattr(tf, "LIVE_RETRY_S", 0.0)
    monkeypatch.setattr(tf, "_extracted", extracted)
    monkeypatch.setattr(tf.TomoSet, "load", classmethod(lambda cls, *a, **k: _FakeSet(_FakeSet.n_now)))
    monkeypatch.setattr(tf, "_halves_of", lambda project, job: {})
    monkeypatch.setattr(tf, "_reference", lambda *a, **k: torch.zeros((8, 8, 8)))
    monkeypatch.setattr(tf, "_with_poses", lambda *a, **k: None)
    monkeypatch.setattr(tf, "_refine_from", refine_from)
    monkeypatch.setattr(tf, "_write_refinement", write_refinement)
    monkeypatch.setattr(tf, "_live_compare", lambda *a, **k: (None, None))
    return P, j, tries, tf


def test_failed_round_is_tried_again_without_growth(tmp_path, monkeypatch):
    # 1200 particles throughout until the end: round 1 fails once (out of memory) and is tried again on the same 1200
    P, j, tries, tf = _refine_harness(tmp_path, monkeypatch, [1200] * 8 + [1500] * 8, fail_rounds={1}, end_at=12)
    tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)
    h = P.summary_of(P.job(j.id))["live"]["history"]
    assert "out of memory" in h[0]["error"] and h[0].get("ended")
    assert h[1]["extracted"] == 1200 and not h[1].get("error")       # again at once, no 1.5x growth asked
    assert tries[:2] == [1200, 1200]
    assert P.job(j.id).status == "finished"


def test_failed_rounds_give_up_after_the_cap(tmp_path, monkeypatch):
    # every try fails: LIVE_MAX_RETRIES tries, then it waits for growth (none comes) - no round after the cap
    P, j, tries, tf = _refine_harness(tmp_path, monkeypatch, [1200] * 40, fail_rounds=set(range(1, 100)), end_at=30)
    with pytest.raises(ValueError, match="no refinement round"):
        tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)
    assert len(tries) == tf.LIVE_MAX_RETRIES


def test_failed_round_retried_after_its_back_off(tmp_path, monkeypatch):
    P, j, tries, tf = _refine_harness(tmp_path, monkeypatch, [1200] * 6, fail_rounds={1}, end_at=10 ** 6)
    monkeypatch.setattr(tf, "LIVE_RETRY_S", 3600.0)
    seen = []
    real_sleep, me = tf.time.sleep, threading.get_ident()

    def sleep(s):
        if threading.get_ident() != me:                     # (time.sleep of the whole process: a thread left by another
            return real_sleep(s)                            # test added its looks to seen, after the job had ended)
        lv = P.summary_of(P.job(j.id)).get("live") or {}
        seen.append((lv.get("state"), lv.get("retry_in")))
        if len(seen) >= 3:
            P.update_params(P.job(j.id), live_stop=True)
        real_sleep(0)
    monkeypatch.setattr(tf.time, "sleep", sleep)
    tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)
    assert tries == [1200]                                  # not again within the back-off
    assert seen[-1][0] == "retrying" and 3500 < seen[-1][1] <= 3600


# -------------------------------------------------------------------------------- stack generations
def test_recut_series_gets_new_stack_files(tmp_path):
    from celeris import tomo_extract as te
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex = P.new_job("TomoExtract", dict(layout="series"), ())
    assert te.stack_name("series", "TS_a", 0) == os.path.join("Stacks", "TS_a.mrcs")      # the first cut as always
    assert te.stack_name("relion", "TS_a", 7) == os.path.join("Subtomograms", "TS_a", "7_stack2d.mrcs")
    assert te._next_gen(ex.data_path, "series", "TS_a") == 0
    for g in (0, 1):
        p = os.path.join(ex.data_path, te.stack_name("series", "TS_a", 0, g))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").close()
    open(os.path.join(ex.data_path, "Stacks", "TS_ab.mrcs"), "w", encoding="utf-8").close()      # another series' file
    assert te._generations(ex.data_path, "series", "TS_a") == [0, 1]
    assert te._next_gen(ex.data_path, "series", "TS_a") == 2
    rd = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C1"))
    P.set_status(rd, "running")                                         # a round reading generation 0
    assert te.drop_old_generations(P, P.job(ex.id), {"TS_a": 1}, log=lambda *a: None) == 0
    assert te._generations(ex.data_path, "series", "TS_a") == [0, 1]
    P.set_status(P.job(rd.id), "finished")
    assert te.drop_old_generations(P, P.job(ex.id), {"TS_a": 1}, log=lambda *a: None) == 1
    assert te._generations(ex.data_path, "series", "TS_a") == [1]
    assert os.path.exists(os.path.join(ex.data_path, "Stacks", "TS_ab.mrcs"))
    # relion layout: one folder per generation
    ex2 = P.new_job("TomoExtract", dict(layout="relion"), ())
    for g in (0, 1, 2):
        p = os.path.join(ex2.data_path, te.stack_name("relion", "TS_a", 1, g))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").close()
    assert te._generations(ex2.data_path, "relion", "TS_a") == [0, 1, 2]
    assert te.drop_old_generations(P, P.job(ex2.id), {"TS_a": 2}, log=lambda *a: None) == 2
    assert te._generations(ex2.data_path, "relion", "TS_a") == [2]


# -------------------------------------------------------------------------------- finished batch jobs
def test_finished_batch_job_is_not_revived(tmp_path):
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    livesta.set_kind(P, "sta")
    ex = P.new_job("TomoExtract", {}, ())
    P.set_status(ex, "finished", dict(particles=10))
    batch = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C6", reference_map="/x/ref.mrc"))
    P.set_status(batch, "finished", dict(resolution_a=8.0))
    livesta.set_stage(P, "tomo_extract", job=ex.id)         # (the stage before: kept as chosen, no job before it)
    assert livesta.load(P)["stages"]["tomo_extract"]["job"] == ex.id and not P.job(ex.id).params.get("live")
    livesta.set_stage(P, "tomo_refine", job=batch.id)
    d = livesta.load(P)
    nj = P.job(d["stages"]["tomo_refine"]["job"])
    assert nj.id != batch.id and nj.type == "TomoRefine3D" and nj.params.get("live")
    assert nj.params.get("sym") == "C6" and int(nj.params["stacks"]) == ex.id and nj.params.get("live_from") == batch.id
    old = P.job(batch.id)
    assert old.status == "finished" and not old.params.get("live") and P.summary_of(old)["resolution_a"] == 8.0
    # a running / queued job is taken as it is
    q = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C1", reference_map="/x/ref.mrc"))
    livesta.set_stage(P, "tomo_refine", job=q.id)
    assert livesta.load(P)["stages"]["tomo_refine"]["job"] == q.id


def test_a_pause_handed_while_the_job_writes_its_params_keeps_its_write(tmp_path):
    """The STA session pauses a running live refinement (set_stage) while the job writes a parameter of its own: both
    stay. Written as the whole parameter set of the session's earlier read (update_params), the job's write committed
    in between was put back."""
    from celeris import catalogdb
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    livesta.set_kind(P, "sta")
    ex = P.new_job("TomoExtract", {}, ())
    P.set_status(ex, "finished", dict(particles=10))
    rf = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C1", reference_map="/x/ref.mrc"))
    livesta.set_stage(P, "tomo_extract", job=ex.id)
    livesta.set_stage(P, "tomo_refine", job=rf.id)
    P.set_status(P.job(rf.id), "running")
    assert P.job(rf.id).params.get("live") and not P.job(rf.id).params.get("live_paused")
    c = catalogdb.connect(P.db_path)
    c.execute("BEGIN IMMEDIATE")                             # the job's own write, not committed yet
    cur = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (rf.id,)).fetchone()[0])
    cur["run_pid"] = 424242
    c.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(cur), rf.id))
    th = threading.Thread(target=lambda: livesta.set_stage(P, "tomo_refine", state="paused"), daemon=True)
    th.start()
    time.sleep(0.5)                                          # (the session read the job; its write waits for the lock)
    c.commit()
    c.close()
    th.join(90.0)
    assert not th.is_alive()
    q = P.job(rf.id).params
    assert q["live_paused"] is True and q["run_pid"] == 424242, q


# -------------------------------------------------------------------------------- a change after the end
def test_input_changed_after_the_end_runs_the_stage_again(tmp_path):
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    livesta.set_kind(P, "sta")
    imp = P.new_job("TomoImport", {}, ())
    P.set_status(imp, "finished")
    prev, made = imp, {"tomo_import": imp}
    for k in livesta.STAGES[1:6]:
        j = P.new_job(livesta.TYPES[k][0], {livesta.INPUT[k]: prev.id}, ())
        P.update_params(j, live=True, live_end=True)
        with open(os.path.join(j.path, "tilt_series.json"), "w", encoding="utf-8") as f:
            json.dump(dict(series=[dict(name="TS_a")]), f)
        made[k] = prev = j
    for k in livesta.STAGES[1:6]:                             # each pass recorded the stamp of its input it used
        j = made[k]
        up = made[livesta.STAGES[livesta.STAGES.index(k) - 1]]
        st = tomo_stream._stamp(P, up)
        P.set_status(j, "finished", dict(particles=2400 if k == "tomo_extract" else None,
                                         live=dict(state="ended", input_stamp=list(st) if st else None)))
    ref = P.new_job("TomoRefine3D", {"stacks": prev.id}, ())
    P.update_params(ref, live=True, live_end=True)
    P.set_status(ref, "finished", dict(live=dict(state="ended", history=[
        dict(round=1, extracted=2400, input_stamp=list(tomo_stream._stamp(P, prev)))])))
    made["tomo_refine"] = ref
    with livesession._locked(P):
        d = livesta.load(P)
        for k, j in made.items():
            d["stages"][k].update(job=j.id, state="running")
        d["stages"]["tomo_import"].update(over=True, last_new=time.time() - 10000)
        livesession.save(P, d)
    livesta.tick(P, log=lambda *a: None)
    assert all(P.job(made[k].id).status == "finished" for k in livesta.STAGES[1:])     # nothing changed: all stay
    pick = made["tomo_pick"]                                    # a threshold applied on the pick job after the end
    with open(os.path.join(pick.path, "tilt_series.json"), "w", encoding="utf-8") as f:
        json.dump(dict(series=[dict(name="TS_a", pick_stats=dict(n=3))]), f)
    os.utime(os.path.join(pick.path, "tilt_series.json"), (time.time() + 5, time.time() + 5))
    livesta.tick(P, log=lambda *a: None)
    assert P.job(made["tomo_extract"].id).status == "queued"
    P.set_status(P.job(ref.id), "finished")                     # (queued too: a live refinement waits for its input)
    ex = made["tomo_extract"]                                   # the extraction cut again and finished
    with open(os.path.join(ex.path, "tilt_series.json"), "w", encoding="utf-8") as f:
        json.dump(dict(series=[dict(name="TS_a", extract_key="new")]), f)
    os.utime(os.path.join(ex.path, "tilt_series.json"), (time.time() + 9, time.time() + 9))
    P.set_status(P.job(ex.id), "finished", dict(particles=2400, live=dict(
        state="ended", input_stamp=list(tomo_stream._stamp(P, pick)))))
    livesta.tick(P, log=lambda *a: None)
    assert P.job(ex.id).status == "finished"
    assert P.job(ref.id).status == "queued"                     # a new final round on the re-cut particles


# -------------------------------------------------------------------------------- a series that grows
def test_series_grown_after_a_pause_is_taken_in_again(tmp_path):
    _folders(tmp_path)
    _write_series(tmp_path, "TS_a", 0)
    mdoc = tmp_path / "mdoc" / "TS_a.mdoc"
    text = mdoc.read_text(encoding="utf-8")
    secs = text.split("[ZValue")
    mdoc.write_text("[ZValue".join(secs[:6]), encoding="utf-8")           # five tilts, then a pause longer than stable_s
    _age_all(tmp_path)
    P = Project(str(tmp_path / "proj"))
    imp = tomo_stream.new_import_job(P, _settings(tmp_path), 60.0)
    ts = TiltSeriesSet.load(P, imp)
    assert len(ts.rows(0)) == 5 and ts.series[0]["mdoc_tilts"] == 5
    assert tomo_stream.import_new(P, imp, 60.0, log=lambda m: None) == dict(added=[], grown=[], waiting={})
    mdoc.write_text(text, encoding="utf-8")                               # the collection goes on: the rest of the tilts
    r = tomo_stream.import_new(P, imp, 60.0, log=lambda m: None)
    assert r["grown"] == [] and not r["added"]          # (the .mdoc just written: not complete yet)
    _old(mdoc)
    r = tomo_stream.import_new(P, imp, 60.0, log=lambda m: None, dry=True)    # (import stage with auto off: what
    assert r["grown"] == ["TS_a"] and len(TiltSeriesSet.load(P, imp).rows(0)) == 5   # ▶ would take; nothing taken)
    said = []
    r = tomo_stream.import_new(P, imp, 60.0, log=said.append)
    assert r["grown"] == ["TS_a"] and not r["added"] and any("grew" in m for m in said)
    ts = TiltSeriesSet.load(P, imp)
    assert len(ts.series) == 1 and len(ts.rows(0)) == len(secs) - 1
    assert tomo_stream.import_new(P, imp, 60.0, log=lambda m: None)["grown"] == []   # once


# -------------------------------------------------------------------------------- given up, then a new input
def test_given_up_final_round_tried_again_on_a_new_input(tmp_path, monkeypatch):
    P, j, tries, tf = _refine_harness(tmp_path, monkeypatch, [1200] * 200, fail_rounds=set(range(2, 100)), end_at=3)
    ex = P.job(int(P.job(j.id).params["stacks"]))
    f = os.path.join(ex.path, "tilt_series.json")
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(dict(series=[dict(name="TS_a")]), fh)
    tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)
    assert P.job(j.id).status == "finished" and P.summary_of(P.job(j.id))["live"].get("gave_up_at")
    n0 = len(tries)
    assert n0 == 1 + tf.LIVE_MAX_RETRIES and not livesta._behind(P, "tomo_refine", P.job(j.id), ex)
    t = time.time() + 30
    os.utime(f, (t, t))                                     # the extraction re-cut after the give-up
    assert livesta._behind(P, "tomo_refine", P.job(j.id), ex)
    tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)       # (what the tick's re-queue runs)
    assert len(tries) == n0 + tf.LIVE_MAX_RETRIES           # a new final round on the new input, its retries
    assert P.job(j.id).status == "finished"
    assert not livesta._behind(P, "tomo_refine", P.job(j.id), ex)   # -> not re-queued again
    tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)
    assert len(tries) == n0 + tf.LIVE_MAX_RETRIES           # the same input: nothing tried


def test_tick_requeues_a_given_up_refinement_once(tmp_path):
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    livesta.set_kind(P, "sta")
    imp = P.new_job("TomoImport", {}, ())
    P.set_status(imp, "finished")
    prev, made = imp, {"tomo_import": imp}
    for k in livesta.STAGES[1:6]:
        jj = P.new_job(livesta.TYPES[k][0], {livesta.INPUT[k]: prev.id}, ())
        P.update_params(jj, live=True, live_end=True)
        with open(os.path.join(jj.path, "tilt_series.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(series=[dict(name="TS_a")]), fh)
        made[k] = prev = jj
    for k in livesta.STAGES[1:6]:
        jj = made[k]
        up = made[livesta.STAGES[livesta.STAGES.index(k) - 1]]
        st = tomo_stream._stamp(P, up)
        P.set_status(jj, "finished", dict(particles=2400 if k == "tomo_extract" else None,
                                          live=dict(state="ended", input_stamp=list(st) if st else None)))
    ex = prev
    s_old = list(tomo_stream._stamp(P, ex))

    def gave_up(stamp):
        return [dict(round=r, extracted=2400, final=True, error="RuntimeError: CUDA out of memory",
                     input_stamp=stamp, started=time.time(), ended=time.time()) for r in (1, 2, 3)]
    ref = P.new_job("TomoRefine3D", {"stacks": ex.id}, ())
    P.update_params(ref, live=True, live_end=True)
    hist = [dict(round=0, extracted=2400, input_stamp=s_old)] + gave_up(s_old)
    P.set_status(ref, "finished", dict(live=dict(state="ended", history=hist, gave_up_at=time.time(), best_round=0)))
    made["tomo_refine"] = ref
    with livesession._locked(P):
        d = livesta.load(P)
        for k, jj in made.items():
            d["stages"][k].update(job=jj.id, state="running")
        d["stages"]["tomo_import"].update(over=True, last_new=time.time() - 10000)
        livesession.save(P, d)
    livesta.tick(P, log=lambda *a: None)
    assert P.job(ref.id).status == "finished"
    f = os.path.join(ex.path, "tilt_series.json")
    t = time.time() + 30
    os.utime(f, (t, t))
    seen = []
    for _ in range(3):
        livesta.tick(P, log=lambda *a: None)
        jj = P.job(ref.id)
        seen.append(jj.status)
        if jj.status == "queued":                           # the re-run: a final round on the new input, given up
            lv = P.summary_of(jj)["live"]
            lv["history"] += gave_up(list(tomo_stream._stamp(P, ex)))
            P.set_status(jj, "finished", dict(live=lv))
    assert seen == ["queued", "finished", "finished"]


# -------------------------------------------------------------------------------- a failed round's memory
def test_failed_round_frees_its_set_before_the_back_off(tmp_path, monkeypatch):
    import weakref
    from celeris import hostmem
    P, j, tries, tf = _refine_harness(tmp_path, monkeypatch, [1200] * 6, fail_rounds={1}, end_at=10 ** 6)
    monkeypatch.setattr(tf, "LIVE_RETRY_S", 3600.0)
    sets, held = [], {}

    def reserve(nbytes, what=""):
        tok = f"t{len(held)}"
        held[tok] = nbytes
        return tok
    monkeypatch.setattr(hostmem, "reserve", reserve)
    monkeypatch.setattr(hostmem, "release", lambda tok: held.pop(tok, None))

    def load(cls, *a, **k):
        S = _FakeSet(_FakeSet.n_now)
        tf._reserve_host(S, 1e9, "test")
        sets.append(weakref.ref(S))
        return S
    monkeypatch.setattr(tf.TomoSet, "load", classmethod(load))
    seen = []
    real_sleep, me = tf.time.sleep, threading.get_ident()

    def sleep(s):
        if threading.get_ident() != me:                     # (another thread's)
            return real_sleep(s)
        import gc
        gc.collect()
        seen.append((sets[0]() is None, dict(held)))
        P.update_params(P.job(j.id), live_stop=True)
    monkeypatch.setattr(tf.time, "sleep", sleep)
    tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)
    assert tries == [1200] and seen
    assert seen[0] == (True, {})                            # gone, and its reservation given back, while it waits


# -------------------------------------------------------------------------------- stacks and tables
def _extraction_with_tables(P, gens):
    """A TomoExtract with one series per gens entry, its tables at those generations, and stack files of every
    generation up to each one."""
    from celeris import tomo_extract as te
    ex = P.new_job("TomoExtract", dict(layout="series"), ())
    names = [f"TS_{i}" for i in range(len(gens))]
    with open(os.path.join(ex.path, "tilt_series.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(series=[dict(name=n) for n in names]), fh)
    movie = np.arange(len(gens), dtype=np.int32)
    P.table(ex, "particles").write(dict(uid=np.arange(len(gens), dtype=np.int64),
                                        gen=np.asarray(gens, np.int16)), movie)
    for n, g in zip(names, gens):
        for k in range(g + 1):
            p = os.path.join(ex.data_path, te.stack_name("series", n, 0, k))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w", encoding="utf-8").close()
    return ex, names


def test_old_generations_go_once_no_round_reads_them(tmp_path):
    from celeris import tomo_extract as te
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex, names = _extraction_with_tables(P, [1, 0])
    assert te.current_generations(P, P.job(ex.id)) == {"TS_0": 1, "TS_1": 0}
    rd = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C1"))
    P.update_params(rd, live=True)
    P.set_status(rd, "running")                             # a Live refinement runs all session long
    fd = te.hold_stacks(P.job(ex.id))                       # ... a round reading the stacks now
    assert fd is not None
    assert te.drop_old_generations(P, P.job(ex.id), log=lambda *a: None) == 0
    assert te._generations(ex.data_path, "series", "TS_0") == [0, 1]
    os.close(fd)                                            # the round has read them: between rounds
    assert te.drop_old_generations(P, P.job(ex.id), log=lambda *a: None) == 1
    assert te._generations(ex.data_path, "series", "TS_0") == [1]
    assert te._generations(ex.data_path, "series", "TS_1") == [0]
    P.update_params(P.job(rd.id), live=False)               # a batch refinement on it still blocks (no lock taken)
    p = os.path.join(ex.data_path, te.stack_name("series", "TS_0", 0, 0))
    open(p, "w", encoding="utf-8").close()
    assert te.drop_old_generations(P, P.job(ex.id), log=lambda *a: None) == 0
    P.set_status(P.job(rd.id), "finished")                  # the session's end
    assert te.drop_old_generations(P, P.job(ex.id), log=lambda *a: None) == 1


def test_live_round_drops_the_cut_it_read(tmp_path, monkeypatch):
    from celeris import tomo_extract as te
    P, j, tries, tf = _refine_harness(tmp_path, monkeypatch, [1200] * 3, fail_rounds=set(), end_at=10 ** 6)
    ex = P.job(int(P.job(j.id).params["stacks"]))
    with open(os.path.join(ex.path, "tilt_series.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(series=[dict(name="TS_0")]), fh)
    P.update_params(ex, layout="series")
    P.table(ex, "particles").write(dict(uid=np.zeros(1, np.int64), gen=np.ones(1, np.int16)), np.zeros(1, np.int32))
    for k in (0, 1):
        p = os.path.join(ex.data_path, te.stack_name("series", "TS_0", 0, k))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").close()
    P.set_status(P.job(j.id), "running")
    real = tf._refine_from
    gens_during = []

    def refine_from(*a, **k):
        gens_during.append(te._generations(ex.data_path, "series", "TS_0"))
        P.update_params(P.job(j.id), live_stop=True)
        return real(*a, **k)
    monkeypatch.setattr(tf, "_refine_from", refine_from)
    tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)
    assert gens_during == [[0, 1]]
    assert te._generations(ex.data_path, "series", "TS_0") == [1]     # removed after the round


def test_tables_read_as_one_pass_wrote_them(tmp_path):
    pytest.importorskip("fcntl")
    from celeris import tomo_extract as te
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex = P.new_job("TomoExtract", {}, ())
    order = []
    with te.job_lock(P.job(ex.id), "tables", exclusive=True) as got:
        assert got is True

        def reader():
            with te.job_lock(P.job(ex.id), "tables", exclusive=False):
                order.append("read")
        th = threading.Thread(target=reader)
        th.start()
        time.sleep(0.3)
        order.append("written")                              # (both tables and the series written)
    th.join()
    assert order == ["written", "read"]


# -------------------------------------------------------------------------------- n1-n4: work slots
def _slot_jobs(P, shares):
    up = P.new_job("TomoImport", {}, ())
    out = []
    for n in shares:
        j = tomojobs.new_job(P, "TomoAlign", dict(tilts=up.id), {})
        P.update_params(j, live=True, live_share=True, memory_share=n)
        out.append(P.job(j.id))
    return out


def test_slot_errors_compute_without_a_slot(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    import errno
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    j, = _slot_jobs(P, [2])
    monkeypatch.setattr(tomo_stream, "_on_cpu", lambda: False)
    logs = []

    def no_locks(fd, op):
        raise OSError(errno.ENOLCK, "No locks available")
    monkeypatch.setattr(fcntl, "flock", no_locks)
    t0 = time.time()
    with tomo_stream.work_slot(P, j, log=logs.append):
        pass
    assert time.time() - t0 < 2 and any("without one" in m for m in logs)


def test_slots_on_the_cpu_and_per_host(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    j, = _slot_jobs(P, [1])
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    with tomo_stream.work_slot(P, j, log=lambda *a: None):
        assert not os.path.exists(os.path.join(P.root, tomo_stream.WORK_DIR))   # none on the CPU
    monkeypatch.setattr(tomo_stream, "_on_cpu", lambda: False)
    import socket
    monkeypatch.setenv("CELERIS_GPU_MAP", "3")
    d, g = tomo_stream._slot_dir(P)
    assert g == "3" and os.path.basename(d) == socket.gethostname().split(".")[0] + "-gpu3"
    with tomo_stream.work_slot(P, j, log=lambda *a: None):
        f = os.path.join(d, "slot-0")
        assert os.stat(f).st_mode & 0o777 == 0o666           # group- and other-writable: shared projects
    monkeypatch.setattr(socket, "gethostname", lambda: "node2.cluster")
    d2, _ = tomo_stream._slot_dir(P)
    assert d2 != d and os.path.basename(d2) == "node2-gpu3"


def test_waiting_job_abandons_when_paused(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    a, b = _slot_jobs(P, [1, 1])
    monkeypatch.setattr(tomo_stream, "_on_cpu", lambda: False)
    monkeypatch.setattr(tomo_stream, "WORK_POLL_S", 0.02)
    out = []

    def waiter():
        try:
            with tomo_stream.work_slot(P, b, log=lambda *a: None):
                out.append("ran")
        except tomo_stream.SlotAbandoned:
            out.append("abandoned")
    with tomo_stream.work_slot(P, a, log=lambda *a: None):
        th = threading.Thread(target=waiter)
        th.start()
        time.sleep(0.3)
        lv = P.summary_of(P.job(b.id)).get("live") or {}
        assert lv.get("state") == "slot"                     # its card: waiting for a GPU slot
        assert "GPU slot" in livesta._live_text("tomo_align", lv, P.job(b.id))
        P.update_params(P.job(b.id), live_paused=True)
        th.join(5)
    assert out == ["abandoned"]


def test_one_slot_range_per_gpu(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    jobs = _slot_jobs(P, [2, 2, 4, 4])                       # made at two GPU counts, one GPU
    monkeypatch.setattr(tomo_stream, "_on_cpu", lambda: False)
    monkeypatch.setattr(tomo_stream, "WORK_POLL_S", 0.01)
    lock = threading.Lock()
    now, peak = [0], [0]

    def work(j):
        with tomo_stream.work_slot(P, j, log=lambda *a: None):
            with lock:
                now[0] += 1
                peak[0] = max(peak[0], now[0])
            time.sleep(0.2)
            with lock:
                now[0] -= 1
    th = [threading.Thread(target=work, args=(j,)) for j in jobs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert peak[0] == 2                                      # the smallest limit there, not up to 4


# -------------------------------------------------------------------------------- n7, n9
def test_sphere_key_is_the_stored_float32():
    c = np.array([12.34999, 7.05, 101.25000001])             # x 10 near .5: float64 and float32 may round apart
    r = 80.04999
    a = tomo_pick.sphere_rng(5, c, r).random(4)
    b = tomo_pick.sphere_rng(5, np.asarray(c, np.float32), np.float32(r)).random(4)
    assert np.array_equal(a, b)


def test_carry_hash_ignores_settings_at_their_defaults():
    import dataclasses

    @dataclasses.dataclass
    class Old:
        a: float = 1.0
        b: str = "x"

    @dataclasses.dataclass
    class New:                                               # a code update adds a setting
        a: float = 1.0
        b: str = "x"
        c: bool = False
    assert tomo_stream.settings_hash(Old()) == tomo_stream.settings_hash(New())
    assert tomo_stream.settings_hash(Old(a=2.0)) == tomo_stream.settings_hash(New(a=2.0))
    assert tomo_stream.settings_hash(Old(a=2.0)) != tomo_stream.settings_hash(Old())
    assert tomo_stream.settings_hash(New(c=True)) != tomo_stream.settings_hash(New())


def test_carry_hash_survives_a_changed_default():
    """TomoReconstruct's default went from ramp to sirt_like 30: a job made before stores ramp / 10, and
    its series keep the hash they were made under (no series done again); the new default and a change in place
    hash apart."""
    from celeris.tomo_reconstruct import TomoReconstructSettings as S
    before = tomo_stream.settings_hash(S(weighting="ramp", sirt_iterations=10))
    assert before == tomo_stream.settings_hash(S(weighting="ramp", sirt_iterations=10, dtype="float16"))
    assert tomo_stream.settings_hash(S()) != before
    assert tomo_stream.settings_hash(S(weighting="sirt_like", sirt_iterations=10)) != before
    assert tomo_stream.settings_hash(S(weighting="ramp", sirt_iterations=10, apix=12.0)) != before


# -------------------------------------------------------------------------------- further checks
def test_drop_never_removes_the_generation_being_written(tmp_path):
    from celeris import tomo_extract as te
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex, names = _extraction_with_tables(P, [0])
    P.set_status(ex, "running")                              # (the live extraction, cutting TS_0 again)
    new = os.path.join(ex.data_path, te.stack_name("series", names[0], 0, 1))
    open(new, "w", encoding="utf-8").close()                                   # gen 1 written, the tables not yet
    rd = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C1"))
    P.update_params(rd, live=True)
    P.set_status(rd, "running")
    assert te.drop_old_generations(P, P.job(ex.id), log=lambda *a: None, own=rd.id) == 0   # (a round's clean-up)
    assert os.path.exists(new) and te._generations(ex.data_path, "series", names[0]) == [0, 1]
    fd = te.hold_stacks(P.job(ex.id))                        # the extraction while it writes: nothing goes, older too
    assert te.drop_old_generations(P, P.job(ex.id), {names[0]: 1}, log=lambda *a: None) == 0
    os.close(fd)
    assert te.drop_old_generations(P, P.job(ex.id), {names[0]: 1}, log=lambda *a: None) == 1   # the pass's own drop
    assert te._generations(ex.data_path, "series", names[0]) == [1]


def test_extraction_pass_holds_the_stacks_while_it_writes(tmp_path, monkeypatch):
    from celeris import tomo_extract as te
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex = P.new_job("TomoExtract", {}, ())
    seen = []

    def body(project, job, log, held):
        fd = te.hold_stacks(job)
        held.callback(os.close, fd)
        with te.job_lock(job, "stacks", exclusive=True, blocking=False) as got:
            seen.append(got)                                 # (what a clean-up meanwhile finds: busy)
        raise RuntimeError("a pass that fails")
    monkeypatch.setattr(te, "_extract_pass_body", body)
    with pytest.raises(RuntimeError):
        te._extract_pass(P, P.job(ex.id), log=lambda *a: None)
    with te.job_lock(P.job(ex.id), "stacks", exclusive=True, blocking=False) as got:
        seen.append(got)                                     # given back however the pass ended
    assert seen == [False, True]


def test_without_flock_a_refinement_cleans_up_after_itself(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    import errno
    from celeris import tomo_extract as te
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex, names = _extraction_with_tables(P, [1])
    rd = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C1"))
    P.update_params(rd, live=True)
    P.set_status(rd, "running")
    real = fcntl.flock

    def no_locks(fd, op):
        raise OSError(errno.ENOLCK, "No locks available")
    monkeypatch.setattr(fcntl, "flock", no_locks)
    assert te.drop_old_generations(P, P.job(ex.id), log=lambda *a: None) == 0          # another's: a reader
    assert te.drop_old_generations(P, P.job(ex.id), log=lambda *a: None, own=rd.id) == 1   # its own clean-up
    monkeypatch.setattr(fcntl, "flock", real)
    j, = _slot_jobs(P, [2])                                  # "not usable here": once, not at every pass
    monkeypatch.setattr(tomo_stream, "_on_cpu", lambda: False)
    monkeypatch.setattr(fcntl, "flock", no_locks)
    logs = []
    for _ in range(3):
        with tomo_stream.work_slot(P, j, log=logs.append):
            pass
    assert sum("not usable" in m for m in logs) == 1


def test_back_off_holds_across_new_inputs(tmp_path, monkeypatch):
    P, j, tries, tf = _refine_harness(tmp_path, monkeypatch, [1200] * 50, fail_rounds={1, 2, 3}, end_at=10 ** 6)
    monkeypatch.setattr(tf, "LIVE_RETRY_S", 3600.0)
    ex = P.job(int(P.job(j.id).params["stacks"]))
    f = os.path.join(ex.path, "tilt_series.json")
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(dict(series=[dict(name="TS_a")]), fh)
    seen = []
    real_sleep, me = tf.time.sleep, threading.get_ident()

    def sleep(s):
        if threading.get_ident() != me:                     # (another thread's)
            return real_sleep(s)
        t = time.time() + 10 * (len(seen) + 1)
        os.utime(f, (t, t))                                  # each look: the extraction made another pass
        lv = P.summary_of(P.job(j.id)).get("live") or {}
        seen.append(lv.get("state"))
        if len(seen) >= 4:
            P.update_params(P.job(j.id), live_stop=True)
    monkeypatch.setattr(tf.time, "sleep", sleep)
    tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)
    assert tries == [1200] and seen[-1] == "retrying"        # not again at each new input within the back-off


def test_batch_job_with_no_job_before_waits(tmp_path):
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    livesta.set_kind(P, "sta")
    other = P.new_job("TomoExtract", {}, ())
    P.set_status(other, "finished", dict(particles=10))
    ref = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=other.id), dict(sym="C1"))
    P.set_status(ref, "finished", {})
    n = len(P.jobs())
    livesta.set_stage(P, "tomo_refine", job=ref.id, state="running")
    d = livesta.load(P)
    assert d["stages"]["tomo_refine"]["job"] == ref.id and len(P.jobs()) == n      # nothing made on its old input
    assert not P.job(ref.id).params.get("live") and P.job(ref.id).status == "finished"
    assert livesta._fresh(P, "tomo_refine", P.job(ref.id), d) is None


def test_first_import_once_is_one_import(tmp_path):
    _folders(tmp_path)
    P = Project(str(tmp_path / "proj"))
    livesta.set_kind(P, "sta")
    livesession.set_stage(P, "tomo_import", options=dict(stable_s=60.0, end_after_s=0.0,
                                                         settings=dict(mdoc=str(tmp_path / "mdoc") + "/", apix=APIX)))
    livesta.set_stage(P, "tomo_import", state="running", auto=False, once=True)
    _write_series(tmp_path, "TS_a", 0)
    _age_all(tmp_path)
    livesession.tick(P, log=lambda *a: None)
    s = livesta.load(P)["stages"]["tomo_import"]
    assert s["job"] and not s.get("once")
    _write_series(tmp_path, "TS_b", 1)
    _age_all(tmp_path)
    livesession.tick(P, log=lambda *a: None)
    imp = P.job(livesta.load(P)["stages"]["tomo_import"]["job"])
    assert [x["name"] for x in TiltSeriesSet.load(P, imp).series] == ["TS_a"]       # TS_b waits for ▶
    assert "TS_b" in (livesta.load(P)["stages"]["tomo_import"].get("waiting") or {})


# -------------------------------------------------------------------------------- minor checks
def test_pass_start_removes_stacks_of_a_killed_pass(tmp_path):
    from celeris import tomo_extract as te
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex, names = _extraction_with_tables(P, [1, 0])            # table: TS_0 at gen 1, TS_1 at gen 0
    for name, g in (("TS_0", 2), ("TS_1", 1), ("TS_2", 0)):   # a killed pass: newer cuts, a series not in the table
        p = os.path.join(ex.data_path, te.stack_name("series", name, 0, g))
        open(p, "w", encoding="utf-8").close()
    fd = te.hold_stacks(P.job(ex.id))                         # a reader: tried again at the next pass
    assert te.drop_partial_generations(P, P.job(ex.id), ["TS_0", "TS_1", "TS_2"], log=lambda *a: None) == 0
    os.close(fd)
    assert te.drop_partial_generations(P, P.job(ex.id), ["TS_0", "TS_1", "TS_2"], log=lambda *a: None) == 3
    assert te._generations(ex.data_path, "series", "TS_0") == [0, 1]       # what the table names, and older, stay
    assert te._generations(ex.data_path, "series", "TS_1") == [0]
    assert te._generations(ex.data_path, "series", "TS_2") == []
    old = P.new_job("TomoExtract", dict(layout="series"), ())                # a table from before generations:
    P.table(old, "particles").write(dict(uid=np.zeros(1, np.int64)), np.zeros(1, np.int32))   # nothing known
    p = os.path.join(old.data_path, te.stack_name("series", "TS_0", 0, 0))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8").close()
    assert te.drop_partial_generations(P, P.job(old.id), ["TS_0"], log=lambda *a: None) == 0 and os.path.exists(p)


def test_pass_start_keeps_a_dropped_series_while_a_job_reads_it(tmp_path, monkeypatch):
    """A series a later pass left out of the tables (no particles there now) keeps its last cut while a job that loaded
    the tables before may read it: a running TomoClass2D (no stacks lock), or without flock a Live refinement; a newer
    cut than the table's goes either way."""
    from contextlib import contextmanager
    from celeris import tomo_extract as te
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex, names = _extraction_with_tables(P, [1, 0])            # table: TS_0 at gen 1, TS_1 at gen 0
    for name, g in (("TS_0", 2), ("TS_2", 0)):                # a newer cut; TS_2 left the table, its cut stays
        open(os.path.join(ex.data_path, te.stack_name("series", name, 0, g)), "w", encoding="utf-8").close()
    c2 = P.new_job("Class2D", dict(particles=ex.id), (ex.id,))  # a 2D classification of these subtomograms ...
    P.set_status(c2, "running")                                 # ... reading the stacks, holding no lock
    every = ["TS_0", "TS_1", "TS_2"]
    assert te.drop_partial_generations(P, P.job(ex.id), every, log=lambda *a: None) == 1
    assert te._generations(ex.data_path, "series", "TS_0") == [0, 1]
    assert te._generations(ex.data_path, "series", "TS_2") == [0]
    P.set_status(P.job(c2.id), "finished")
    rd = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C1"))
    P.update_params(rd, live=True)
    P.set_status(rd, "running")                                 # a Live refinement: a round may read TS_2 ...

    @contextmanager
    def no_flock(job, what, exclusive, blocking=True):
        yield None
    monkeypatch.setattr(te, "job_lock", no_flock)              # ... and without flock nothing says when
    assert te.drop_partial_generations(P, P.job(ex.id), every, log=lambda *a: None) == 0
    assert te._generations(ex.data_path, "series", "TS_2") == [0]
    monkeypatch.undo()                                          # with flock a round holds the lock: none now
    assert te.drop_partial_generations(P, P.job(ex.id), every, log=lambda *a: None) == 1
    assert te._generations(ex.data_path, "series", "TS_2") == []
    assert te._stack_listing(ex.data_path, "series") == {"TS_0": [0, 1], "TS_1": [0]}


def test_slot_ticket_left_closed_when_its_lock_fails(tmp_path):
    """A ticket whose own flock fails leaves neither its descriptor nor its file."""
    pytest.importorskip("fcntl")
    import errno

    class NoLocks:
        LOCK_EX, LOCK_NB = 2, 4

        @staticmethod
        def flock(fd, op):
            raise OSError(errno.ENOLCK, "No locks available")
    before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
    with pytest.raises(OSError):
        tomo_stream._new_ticket(str(tmp_path), NoLocks)
    assert os.listdir(tmp_path / "queue") == []
    if before is not None:
        assert len(os.listdir("/proc/self/fd")) == before


def test_no_slot_note_is_per_project(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    import errno
    monkeypatch.setattr(tomo_stream, "_on_cpu", lambda: False)
    logs = []
    jobs = []
    for name in ("a", "b"):                                   # same job id in two projects
        P = Project(str(tmp_path / name))
        tomojobs.ensure_types()
        jobs.append((P, _slot_jobs(P, [2])[0]))
    assert jobs[0][1].id == jobs[1][1].id

    def no_locks(fd, op):
        raise OSError(errno.ENOLCK, "No locks available")
    monkeypatch.setattr(fcntl, "flock", no_locks)
    for P, j in jobs * 2:
        with tomo_stream.work_slot(P, j, log=logs.append):
            pass
    assert sum("not usable" in m for m in logs) == 2


def test_slot_waiters_go_in_order(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    greedy, waiter = _slot_jobs(P, [1, 1])
    monkeypatch.setattr(tomo_stream, "_on_cpu", lambda: False)
    monkeypatch.setattr(tomo_stream, "WORK_POLL_S", 0.05)
    rounds, got = [0], []
    stop = threading.Event()

    def greedy_loop():                                        # gives its slot back and asks again at once
        while not stop.is_set() and rounds[0] < 40:
            with tomo_stream.work_slot(P, greedy, log=lambda *a: None):
                rounds[0] += 1
                time.sleep(0.1)

    def wait_one():
        with tomo_stream.work_slot(P, waiter, log=lambda *a: None):
            got.append(rounds[0])
    th = threading.Thread(target=greedy_loop)
    th.start()
    time.sleep(0.05)
    tw = threading.Thread(target=wait_one)
    tw.start()
    tw.join(10)
    stop.set()
    th.join(10)
    assert got and got[0] <= 3                                # its turn after the holder's round, not after 40
    d, _ = tomo_stream._slot_dir(P)
    assert not os.listdir(os.path.join(d, "queue"))           # tickets gone


# -------------------------------------------------------------------------------- f5: series named like a generation
def test_series_named_like_a_generation_keeps_its_own_stacks(tmp_path):
    """A series named pos.g123 is not the series pos at generation 123: its own generation-0 stack is found, so its
    next cut is a new file (generation 1), never written over the one a reader may use."""
    from celeris import tomo_extract as te
    dp = str(tmp_path / "data")
    for layout in ("series", "relion"):
        for name, g in (("pos", 0), ("pos.g123", 0), ("pos.g123", 2)):
            p = os.path.join(dp, te.stack_name(layout, name, 1, g))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w", encoding="utf-8").close()
        names = ["pos", "pos.g123"]
        assert te._stack_listing(dp, layout, names) == {"pos": [0], "pos.g123": [0, 2]}
        assert te._next_gen(dp, layout, "pos.g123") == 3
        assert te._next_gen(dp, layout, "pos.g123", te._stack_listing(dp, layout, names)) == 3
        assert te._generations(dp, layout, "pos", te._stack_listing(dp, layout, names)) == [0]   # (names known)


def test_series_named_like_a_generation_is_not_taken_in(tmp_path):
    """TomoImport refuses such a name (batch: an error naming it; Live: the series waits with the reason)."""
    from celeris import tomo_io
    _folders(tmp_path)
    _write_series(tmp_path, "pos.g123", 0)
    _write_series(tmp_path, "TS_ok", 1)
    _age_all(tmp_path)
    parts, waits = tomo_stream.complete_series(_settings(tmp_path), set(), 60.0)
    assert [p[0]["name"] for p in parts] == ["TS_ok"]
    assert ".gNNN" in waits["pos.g123"]
    with pytest.raises(ValueError, match="pos.g123"):
        tomo_io.read_tilt_series(_settings(tmp_path))
    assert tomo_io.unsafe_series_name("TS_01") is None and tomo_io.unsafe_series_name("pos.g12") is None


def test_fill_halves_keeps_every_object_in_one_half():
    """A star's picks on filaments / tubes (sphere = the object) without rlnRandomSubset: every object in one half
    set, as TomoExtract split them before halves were kept per uid. The x plane cut all 6 tubes of this series (each
    crosses the series' middle), so neighbouring segments at the cut - overlapping boxes - were in different half
    maps, while the summary said "the half sets are made by filament"."""
    from celeris import tomo_extract
    X = np.concatenate([np.c_[np.linspace(-2000, 2000, 100), np.full(100, 300.0 * k), np.zeros(100)]
                        for k in range(6)])
    tube = np.repeat(np.arange(6), 100).astype(np.int32)
    cols = tomo_pick.picks_table("TS_01", X, np.ones(len(X)), sphere=tube, subset=np.zeros(len(X), np.int8))
    cols["keep"] = np.ones(len(X), bool)
    sub = tomo_extract._subsets(tomo_pick.fill_halves(cols))        # (TomoPick star, then TomoExtract)
    assert set(sub.tolist()) == {1, 2}
    assert all(len(set(sub[tube == k].tolist())) == 1 for k in range(6)), [set(sub[tube == k]) for k in range(6)]
    # picks without objects keep the x plane
    free = tomo_pick.fill_halves(dict(cols, sphere=np.full(len(X), -1, np.int32)))["subset"]
    assert np.array_equal(free, np.where(X[:, 0] < np.median(X[:, 0]), 1, 2))
