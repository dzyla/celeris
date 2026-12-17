# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live for subtomogram averaging (livesta.py, tomo_stream.py; CPU-capable):

- a tilt series is taken in only once complete: its .mdoc still growing, a movie still being written, or movies
  missing (until missing_s) keep it out;
- TiltSeriesSet saves a new generation of its tilts table before the json naming it (a reader never sees a json
  pointing at a half-written table);
- the chain on a grown input: TomoMotionCtf, TomoAlign, TomoReconstruct, TomoPick and TomoExtract run again after a
  second series was appended keep the first series' results (not processed again, files untouched) and do only the
  new one; series indices stay as they were;
- the continuous TomoRefine3D: the first round at min_particles from the user's reference, the next once the
  particles grew by live_grow from the best round's half maps, a worse round kept apart (the job's maps stay the
  best's), a final round on everything at the end of the collection;
- the session's tick: kind sta, the import job made once a series is complete, every later stage's job made live on
  the one before it, refine waits for the user's reference (never chosen for them), a transient failure retried and
  another one given up, the end of the collection handed to every job (live_end).
"""
import json
import os
import time

import numpy as np
import pytest
import torch

from celeris import livesession, livesta, tomo_engines, tomo_stream, tomojobs
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet, TomoImportSettings

from test_tomo_skip_series import APIX, _write_series


def _old(path, age=600.0):
    t = time.time() - age
    os.utime(path, (t, t))


def _age_all(root, age=600.0):
    for d in ("frames", "mdoc"):
        for f in (root / d).iterdir():
            _old(f, age)


def _folders(tmp_path):
    (tmp_path / "frames").mkdir(exist_ok=True)
    (tmp_path / "mdoc").mkdir(exist_ok=True)


def _settings(tmp_path, **kw):
    return TomoImportSettings(mdoc=str(tmp_path / "mdoc") + "/", apix=APIX, **kw)


def test_complete_series_waits_for_the_whole_series(tmp_path):
    _folders(tmp_path)
    _write_series(tmp_path, "TS_a", 0)
    mdoc = tmp_path / "mdoc" / "TS_a.mdoc"
    text = mdoc.read_text(encoding="utf-8")
    secs = text.split("[ZValue")
    mdoc.write_text("[ZValue".join(secs[:3]), encoding="utf-8")           # two tilts written so far
    _age_all(tmp_path, 100.0)
    s = _settings(tmp_path)
    parts, waits = tomo_stream.complete_series(s, set(), 60.0)
    assert not parts and "2 tilts" in waits["TS_a"]
    _age_all(tmp_path)                                   # unchanged for missing_s (3 x stable_s): not a tilt series
    assert tomo_stream.complete_series(s, set(), 60.0) == ([], {})
    mdoc.write_text(text, encoding="utf-8")                                # every tilt, the .mdoc just written
    parts, waits = tomo_stream.complete_series(s, set(), 60.0)
    assert not parts and ".mdoc changed" in waits["TS_a"]
    _old(mdoc)
    frames = sorted((tmp_path / "frames").iterdir())
    os.utime(frames[3], None)                            # a movie still being written
    parts, waits = tomo_stream.complete_series(s, set(), 60.0)
    assert not parts and "still being written" in waits["TS_a"]
    _old(frames[3])
    parts, waits = tomo_stream.complete_series(s, set(), 60.0)
    assert len(parts) == 1 and not waits and parts[0][0]["name"] == "TS_a"
    assert len(parts[0][1]["tilt_deg"]) == len(secs) - 1
    assert tomo_stream.complete_series(s, {"TS_a"}, 60.0) == ([], {})   # known: not again
    os.remove(frames[5])                                 # a movie missing: waits missing_s, then taken flagged
    _old(mdoc, 100.0)
    parts, waits = tomo_stream.complete_series(s, set(), 60.0, missing_s=300.0)
    assert not parts and "not there yet" in waits["TS_a"]
    parts, waits = tomo_stream.complete_series(s, set(), 60.0, missing_s=50.0)
    assert len(parts) == 1 and int((~np.asarray(parts[0][1]["has_movie"], bool)).sum()) == 1


def test_generational_save(tmp_path):
    _folders(tmp_path)
    _write_series(tmp_path, "TS_a", 0)
    _age_all(tmp_path)
    P = Project(str(tmp_path / "proj"))
    j = tomo_stream.new_import_job(P, _settings(tmp_path), 60.0)
    head = json.load(open(os.path.join(j.path, "tilt_series.json"), encoding="utf-8"))
    first = head["tilts"]
    assert first.startswith("tilts_g") and os.path.isdir(os.path.join(j.path, first))
    ts = TiltSeriesSet.load(P, j)
    for _ in range(3):
        ts.save(j)
    head = json.load(open(os.path.join(j.path, "tilt_series.json"), encoding="utf-8"))
    kept = sorted(x for x in os.listdir(j.path) if x.startswith("tilts"))
    assert head["tilts"] in kept and len(kept) == 2 and first not in kept   # this one and the one before
    assert len(TiltSeriesSet.load(P, j).series) == 1


def test_chain_does_only_the_new_series(tmp_path, monkeypatch):
    _folders(tmp_path)
    _write_series(tmp_path, "TS_a", 0)
    _age_all(tmp_path)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    imp = tomo_stream.new_import_job(P, _settings(tmp_path), 60.0)
    assert imp is not None and P.job(imp.id).status == "finished"
    calls = []
    real = tomo_engines.run_engines

    def counted(images, *a, **k):
        calls.append(1)
        return real(images, *a, **k)
    monkeypatch.setattr(tomo_engines, "run_engines", counted)
    jm = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=imp.id), dict(ctf="none", measure_gradient=False))
    ja = tomojobs.new_job(P, "TomoAlign", dict(tilts=jm.id), dict(apix=APIX, fiducial_nm=10.0))
    jr = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=ja.id), dict(apix=APIX, thickness_a=500.0, halves=False))
    jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=jr.id), dict(mode="blob", diameter_a=60.0))
    je = tomojobs.new_job(P, "TomoExtract", dict(picks=jp.id), dict(bin=1.0, box=24, crop=16, max_dose=0.0, premultiply_ctf=False,
                                                                    dtype="float32"))
    chain = (jm, ja, jr, jp, je)
    for j in chain:
        reg[j.type].run(P, j)
        assert P.job(j.id).status == "finished"
    assert len(calls) == 1
    rec_a = TiltSeriesSet.load(P, jr).series[0]
    tomo_a = rec_a["tomogram"]["path"]
    tomo_a = tomo_a if os.path.isabs(tomo_a) else os.path.join(P.root, tomo_a)
    mtime_a = os.path.getmtime(tomo_a)
    from celeris.tomo_pick import load_picks
    picks_a = load_picks(P, jp)[0]
    _write_series(tmp_path, "TS_b", 1)                   # the second series arrives
    _age_all(tmp_path)
    r = tomo_stream.import_new(P, imp, 60.0, log=lambda m: None)
    assert r["added"] == ["TS_b"]
    assert [s["name"] for s in TiltSeriesSet.load(P, imp).series] == ["TS_a", "TS_b"]
    for j in chain:
        reg[j.type].run(P, j)
        assert P.job(j.id).status == "finished"
    assert len(calls) == 2                               # only TS_b aligned again
    ts_r = TiltSeriesSet.load(P, jr)
    assert [s["name"] for s in ts_r.series] == ["TS_a", "TS_b"]
    assert all(s.get("tomogram") for s in ts_r.series)
    assert os.path.getmtime(tomo_a) == mtime_a          # TS_a's tomogram not made again
    picks = load_picks(P, jp)
    assert sorted(picks) == [0, 1]
    assert {c: list(v) for c, v in picks[0].items()} == {c: list(v) for c, v in picks_a.items()}
    ts_e = TiltSeriesSet.load(P, je)
    assert [s["name"] for s in ts_e.series] == ["TS_a", "TS_b"]
    for j in chain:
        hs = [s.get("input_hash") for s in TiltSeriesSet.load(P, j).series if "input_hash" in s]
        assert len(hs) in (0, 2)


# -------------------------------------------------------------------------------- the continuous refinement
class _FakeSet:
    def __init__(self, n):
        self.n, self.box_a = n, 8 * 6.0

    c = 8

    def box_for(self, res):
        return 8

    def auto_box(self, res):
        return 8


@pytest.mark.parametrize("final_better", [True, False])
def test_live_refine_rounds(tmp_path, monkeypatch, final_better):
    """Rounds as the extraction grows, the best kept by the one-mask comparison; the collection over, a final round on
    every particle from the user's reference becomes the result even when that mask reads it worse (the chained best
    round kept apart in live/rNN); later rounds load the extraction with the half sets of the best round."""
    from celeris import maputil
    from celeris import tomo_refine as tf
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex = P.new_job("TomoExtract", {}, ())
    P.set_status(ex, "finished", dict(particles=0))
    ref = str(tmp_path / "ref.mrc")
    maputil.write_mrc(ref, np.zeros((8, 8, 8), np.float32), 6.0)
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C6", reference_map=ref))
    P.update_params(j, live=True, live_min_particles=1000, live_grow=0.5)
    counts = [500, 1200, 1300, 2000, 2000, 3000, 3000, 3000, 3000]
    calls = []
    ress = iter([20.0, 25.0, 22.0, 19.0])                  # the refinement's own (auto mask) resolutions
    compares = iter([(12.0, None), (14.0, 12.0), (11.0, 12.0),     # (new, best) in one fixed mask: round 3 better
                     (10.5 if final_better else 11.5, 11.0)])
    starts = []

    def extracted(project, e):
        n = counts[min(len(calls), len(counts) - 1)]
        calls.append(n)
        if len(calls) == 7:                                # the collection over: the final round
            project.update_params(project.job(j.id), live_end=True)
        _FakeSet.n_now = n
        return n

    def refine_from(project, S, b, start, s, dev, log, res_start=None, start_at=None, mask_job=None):
        starts.append((type(start).__name__, res_start, S.n, s.sym))
        v = torch.zeros((8, 8, 8))
        return dict(res=next(ress), halves=(v, v), map=v, apix=6.0), None, None

    def write_refinement(project, job, S, out, s, start, ref_prior, lr_opts, secs, log):
        for f in ("half1_unfil.mrc", "half2_unfil.mrc"):
            maputil.write_mrc(job.out(f), np.ones((8, 8, 8), np.float32), 6.0)
        return dict(resolution_a=out["res"], particles=S.n)

    monkeypatch.setattr(tf, "LIVE_POLL_S", 0.0)
    monkeypatch.setattr(tf, "_extracted", extracted)
    halves_given = []

    def load(cls, *a, **k):
        halves_given.append(k.get("halves"))
        return _FakeSet(_FakeSet.n_now)
    monkeypatch.setattr(tf.TomoSet, "load", classmethod(load))
    monkeypatch.setattr(tf, "_halves_of", lambda project, job: {(0, 7): 1})
    monkeypatch.setattr(tf, "_reference", lambda *a, **k: torch.zeros((8, 8, 8)))
    monkeypatch.setattr(tf, "_with_poses", lambda *a, **k: None)
    monkeypatch.setattr(tf, "_refine_from", refine_from)
    monkeypatch.setattr(tf, "_write_refinement", write_refinement)
    monkeypatch.setattr(tf, "_live_compare", lambda *a, **k: next(compares))
    summ = tf.run_tomo_refine3d(P, P.job(j.id), log=lambda *a: None)
    jj = P.job(j.id)
    assert jj.status == "finished"
    lv = P.summary_of(jj)["live"]
    h = lv["history"]
    assert [r["extracted"] for r in h] == [1200, 2000, 3000, 3000]
    assert [r["best"] for r in h] == [True, False, True, True] and lv["best_round"] == 4
    assert h[1]["kept_in"] and os.path.exists(os.path.join(P.root, h[1]["kept_in"], "half1_unfil.mrc"))
    assert h[2]["kept_in"] and os.path.exists(os.path.join(P.root, h[2]["kept_in"], "half1_unfil.mrc"))   # chained best
    assert halves_given == [None, {(0, 7): 1}, {(0, 7): 1}, {(0, 7): 1}]
    assert [bool(r.get("final")) for r in h] == [False, False, False, True]
    assert starts[0][0] == "Tensor" and starts[0][1] is None and starts[0][3] == "C6"   # the user's reference
    assert starts[1][0] == "list" and starts[1][1] == pytest.approx(min(30.0, settings_res_start(jj)))
    assert starts[2][0] == "list" and starts[2][1] == pytest.approx(min(30.0, settings_res_start(jj)))   # round 1's
    assert starts[3][0] == "Tensor" and starts[3][1] is None and starts[3][2] == 3000   # final: the reference, all
    assert [r.get("compare_a") for r in h] == [12.0, 14.0, 11.0, 10.5 if final_better else 11.5]
    assert summ["resolution_a"] == 19.0
    assert len(starts) == 4                               # one final round, then the job ends


def settings_res_start(j):
    from celeris.jobspec import settings_of
    from celeris.tomo_refine import TomoRefine3DSettings
    return float(settings_of(j, TomoRefine3DSettings).res_start_a)


# -------------------------------------------------------------------------------- the session's tick
def test_session_tick_makes_the_chain(tmp_path, monkeypatch):
    _folders(tmp_path)
    P = Project(str(tmp_path / "proj"))
    livesta.set_kind(P, "sta")
    assert livesta.kind(P) == "sta"
    livesession.set_stage(P, "tomo_import", options=dict(stable_s=60.0, end_after_s=100.0,
                                                         settings=dict(mdoc=str(tmp_path / "mdoc") + "/", apix=APIX)))
    for k in livesta.STAGES:
        livesession.set_stage(P, k, state="running")
    assert livesession.running_stages(P) == list(livesta.STAGES)
    livesession.tick(P, log=lambda *a: None)
    st = livesession.status(P)
    assert st["kind"] == "sta"
    row = {r["stage"]: r for r in st["stages"]}
    assert row["tomo_import"]["job"] is None and "no .mdoc" in (row["tomo_import"]["why"] or "")

    _write_series(tmp_path, "TS_a", 0)                    # being written: not taken
    livesession.tick(P, log=lambda *a: None)
    d = livesta.load(P)
    assert d["stages"]["tomo_import"]["job"] is None and "TS_a" in d["stages"]["tomo_import"]["waiting"]
    _age_all(tmp_path)
    livesession.tick(P, log=lambda *a: None)
    row = {r["stage"]: r for r in livesession.status(P)["stages"]}
    assert "how to pick" in row["tomo_pick"]["why"] and row["tomo_pick"]["stall"]   # the mode is the user's
    livesession.set_stage(P, "tomo_pick", options=dict(settings=dict(mode="blob", diameter_a=60.0)))
    livesession.tick(P, log=lambda *a: None)
    d = livesta.load(P)
    jobs = {k: livesta._stage_job(P, d["stages"][k]) for k in livesta.STAGES}
    assert jobs["tomo_import"].type == "TomoImport" and jobs["tomo_import"].status == "finished"
    prev = jobs["tomo_import"]
    for k in livesta.STAGES[1:6]:                         # each stage's job live on the one before
        j = jobs[k]
        assert j is not None and j.type == livesta.TYPES[k][0] and j.status == "queued"
        assert j.params.get("live") and int(j.params[livesta.INPUT[k]]) == prev.id
        prev = j
    assert jobs["tomo_refine"] is None                   # no reference: never chosen for the user
    row = {r["stage"]: r for r in livesession.status(P)["stages"]}
    assert "reference" in row["tomo_refine"]["why"] and row["tomo_refine"]["stall"]
    n_jobs = len(P.jobs())
    livesession.tick(P, log=lambda *a: None)              # nothing made twice
    assert len(P.jobs()) == n_jobs

    # the user's own pick job (a threshold of theirs) for the stage: the old one stops, the extraction follows it
    old_pick, old_ex = jobs["tomo_pick"], jobs["tomo_extract"]
    mine = livesession._make(P, "TomoPick", old_pick, dict(threshold=0.08), tomograms=jobs["tomo_reconstruct"].id)
    livesession.set_stage(P, "tomo_pick", job=mine.id)
    assert P.job(old_pick.id).status == "cancelled" and P.job(old_pick.id).params.get("live_replaced")
    assert P.job(mine.id).params.get("live")
    livesession.tick(P, log=lambda *a: None)
    d = livesta.load(P)
    ex = livesta._stage_job(P, d["stages"]["tomo_extract"])
    assert ex.id != old_ex.id and int(ex.params["picks"]) == mine.id and ex.params.get("live")
    assert ex.params.get("bin") == old_ex.params.get("bin") and P.job(old_ex.id).status == "cancelled"
    n_jobs = len(P.jobs())
    livesession.tick(P, log=lambda *a: None)              # made once
    assert len(P.jobs()) == n_jobs
    jobs["tomo_pick"], jobs["tomo_extract"] = P.job(mine.id), ex

    mc = jobs["tomo_motion"]                              # a transient failure: queued again; another: given up
    P.set_status(mc, "failed", dict(error="CUDA error: out of memory"))
    P.update_params(P.job(mc.id), run_finished=time.time() + 1)
    livesession.tick(P, log=lambda *a: None)
    assert P.job(mc.id).status == "queued"
    assert livesta.load(P)["stages"]["tomo_motion"]["fails"] == 1
    P.set_status(P.job(mc.id), "failed", dict(error="ValueError: no frames"))
    P.update_params(P.job(mc.id), run_finished=time.time() + 2)
    livesession.tick(P, log=lambda *a: None)
    assert P.job(mc.id).status == "failed"
    assert "not started again" in livesta.load(P)["stages"]["tomo_motion"]["gave_up"]

    d = livesta.load(P)                                   # no new series for end_after_s: the collection is over
    with livesession._locked(P):
        d["stages"]["tomo_import"]["last_new"] = time.time() - 1000
        livesession.save(P, d)
    livesession.tick(P, log=lambda *a: None)
    assert livesta.load(P)["stages"]["tomo_import"]["over"]
    assert P.job(jobs["tomo_align"].id).params.get("live_end")
    assert P.job(jobs["tomo_extract"].id).params.get("live_end")

    livesession.set_stage(P, "tomo_align", state="paused")
    assert P.job(jobs["tomo_align"].id).params.get("live_paused")
    with pytest.raises(ValueError, match="stop the session"):
        livesta.set_kind(P, "spa")


def test_live_pass_loop_ends_with_the_collection(tmp_path, monkeypatch):
    """tomo_stream.run with live: a pass when the input changed, waiting otherwise, finished once live_end is set and
    the input has finished; live_stop: cancelled."""
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    up = P.new_job("TomoImport", {}, ())
    with open(os.path.join(up.path, "tilt_series.json"), "w", encoding="utf-8") as f:
        f.write("{}")
    P.set_status(up, "finished", {})
    j = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=up.id), {})
    P.update_params(j, live=True)
    monkeypatch.setattr(tomo_stream, "POLL_S", 0.0)
    passes = []

    def one_pass():
        passes.append(1)
        if len(passes) == 1:
            with open(os.path.join(up.path, "tilt_series.json"), "w", encoding="utf-8") as f:
                f.write('{"series": []}')                # the input grew
            os.utime(os.path.join(up.path, "tilt_series.json"), (time.time() + 5, time.time() + 5))
        else:
            P.update_params(P.job(j.id), live_end=True)
        return dict(tilt_series=len(passes))
    s = tomo_stream.run(P, P.job(j.id), one_pass, log=lambda *a: None)
    assert len(passes) == 2 and P.job(j.id).status == "finished" and s["tilt_series"] == 2
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=up.id), {})
    P.update_params(j2, live=True, live_stop=True)
    tomo_stream.run(P, P.job(j2.id), one_pass, log=lambda *a: None)
    assert P.job(j2.id).status == "cancelled"


def test_finished_refinement_stays_finished_after_the_collection(tmp_path):
    """The collection over, the extraction finished and the refinement's last round on all its particles: the tick
    leaves the refinement finished (it holds no tilt_series.json: compared series by series, it was queued again at
    every tick, for ever); with particles its rounds have not seen, it is queued for a final round."""
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    livesta.set_kind(P, "sta")
    imp = P.new_job("TomoImport", {}, ())
    P.set_status(imp, "finished")
    prev = imp
    made = {"tomo_import": imp}
    for k in livesta.STAGES[1:6]:
        j = P.new_job(livesta.TYPES[k][0], {livesta.INPUT[k]: prev.id}, ())
        P.update_params(j, live=True, live_end=True)
        P.set_status(j, "finished", dict(particles=2400) if k == "tomo_extract" else None)
        with open(os.path.join(j.path, "tilt_series.json"), "w", encoding="utf-8") as f:
            json.dump(dict(series=[dict(name="TS_a"), dict(name="TS_b")]), f)
        made[k] = prev = j
    ref = P.new_job("TomoRefine3D", {"stacks": prev.id}, ())
    P.update_params(ref, live=True, live_end=True)
    P.set_status(ref, "finished", dict(live=dict(state="ended", history=[dict(round=1, extracted=2400)])))
    made["tomo_refine"] = ref
    with livesession._locked(P):
        d = livesta.load(P)
        for k, j in made.items():
            d["stages"][k].update(job=j.id, state="running")
        d["stages"]["tomo_import"].update(over=True, last_new=time.time() - 10000)
        livesession.save(P, d)
    livesta.tick(P, log=lambda *a: None)
    assert P.job(ref.id).status == "finished"
    P.write_summary(P.job(prev.id), dict(P.summary_of(P.job(prev.id)), particles=3000))
    livesta.tick(P, log=lambda *a: None)
    assert P.job(ref.id).status == "queued"


def test_live_compare_in_one_mask(tmp_path):
    """_live_compare: both rounds' half maps scored unmasked (auto mask) - the round with less noise has the finer
    crossing whatever its own mask read."""
    from celeris import maputil
    from celeris import tomo_refine as tf
    from celeris.jobspec import settings_of
    P = Project(str(tmp_path / "proj"))
    tomojobs.ensure_types()
    ex = P.new_job("TomoExtract", {}, ())
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=ex.id), dict(sym="C1", reference_map=""))
    rng = np.random.default_rng(0)
    n = 32
    z, y, x = np.mgrid[:n, :n, :n] - n // 2
    sig = np.exp(-(x * x + y * y + z * z) / 30.0) + 0.3 * np.exp(-((x - 5) ** 2 + y * y + z * z) / 4.0)
    sig = sig.astype(np.float32)
    for f, noise in (("half1_unfil.mrc", 0.3), ("half2_unfil.mrc", 0.3)):
        maputil.write_mrc(j.out(f), sig + noise * rng.standard_normal(sig.shape).astype(np.float32), 4.0)
    new = [torch.as_tensor(sig + 0.05 * rng.standard_normal(sig.shape).astype(np.float32)) for _ in range(2)]
    s = settings_of(P.job(j.id), tf.TomoRefine3DSettings)
    a, b = tf._live_compare(P, P.job(j.id), s, new, n, 4.0, dict(round=1), log=lambda *a: None)   # from the files
    assert a < b and tf._live_compare_what(s) == "unmasked"
    assert tf._live_compare(P, P.job(j.id), s, new, n, 4.0, dict(round=1, compare_a=b + 1))[1] == b + 1   # recorded
    assert tf._live_compare(P, P.job(j.id), s, new, n, 4.0, None) == (pytest.approx(a), None)


def test_reference_contrast_from_the_conventions():
    """A refinement's start (the Live rounds' and the final round's reference): the reference's contrast comes from the
    conventions (maps white; TomoExtract's stacks white with invert on), never from its scale at the start poses - at
    picks on spheres that sign changed between identical runs (EMPIAR-10164: +0.000197 / -0.000135), and the start it
    inverted gave a map anti-correlated with EMD-4015 (-0.42; +0.49 from the reference as given). A clearly negative
    scale is reported."""
    from types import SimpleNamespace as NS
    from celeris import tomo_refine as tf
    said = []
    a, w = tf.start_scale(-1.35e-4, -1.2, 1, said.append)
    assert a == pytest.approx(1.35e-4) and w is None and "as it is" in said[-1]
    a, w = tf.start_scale(-0.5, -8.0, 1, said.append)
    assert a == 0.5 and "other contrast" in w and "invert_reference" in w        # reported, not acted on
    assert tf.start_scale(0.3, 0.4, -1, said.append) == (-0.3, None)              # dark stacks / invert_reference
    assert tf.start_scale(0.3, 9.0, -1, said.append)[1] is not None
    white, dark = NS(inverted=True), NS(inverted=False)
    m = torch.zeros(2)
    assert tf.reference_sign(white, NS(invert_reference=False), m) == 1
    assert tf.reference_sign(dark, NS(invert_reference=False), m) == -1
    assert tf.reference_sign(white, NS(invert_reference=True), m) == -1
    assert tf.reference_sign(dark, NS(invert_reference=True), m) == 1
    assert tf.reference_sign(dark, NS(invert_reference=True), [m, m]) == 1     # own half maps: as they are


@pytest.mark.parametrize("partial", [False, True])
def test_tilts_done_as_they_arrive(tmp_path, monkeypatch, partial):
    """A live TomoMotionCtf corrects the tilts of a series whose .mdoc is still growing while it waits
    (tomo_preprocess.arriving_tilts): a movie still being written waits; when the import takes the series the pass
    reads every tilt back (no frame alignment again: same tilt images, same drift) and only joins the series; a movie
    changed since is corrected again."""
    from celeris import tomo_preprocess as tp
    _folders(tmp_path)
    _write_series(tmp_path, "TS_a", 0)
    _age_all(tmp_path)
    P = Project(str(tmp_path / "proj"))
    imp = tomo_stream.new_import_job(P, _settings(tmp_path), 60.0)
    jm = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=imp.id), dict(ctf="none", measure_gradient=False))
    P.update_params(jm, live=True)
    calls = []
    real = tp.tilt_motion_correct

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)
    monkeypatch.setattr(tp, "tilt_motion_correct", counted)
    tp._motion_pass(P, P.job(jm.id), log=lambda m: None)
    n_a = len(calls)
    assert n_a == len(TiltSeriesSet.load(P, imp).rows(0))
    _write_series(tmp_path, "TS_b", 1)                   # TS_b arriving: every movie written, one just now
    _age_all(tmp_path)
    young = sorted((tmp_path / "frames").glob("TS_b_*"))[-1]
    os.utime(young, None)
    now = os.stat(young).st_mtime + 1.0                 # (the clock given: a slow pass must not age the young movie)
    done = tp.arriving_tilts(P, P.job(jm.id), log=lambda m: None, now=now)
    n_b = len(list((tmp_path / "frames").glob("TS_b_*")))
    assert done == n_b - 1 and len(calls) == n_a + n_b - 1          # (the young movie waits)
    assert tp.arriving_tilts(P, P.job(jm.id), log=lambda m: None, now=now) == 0   # nothing again
    _old(young)
    assert tp.arriving_tilts(P, P.job(jm.id), log=lambda m: None) == 1
    recs = {}
    for f in (tmp_path / "proj").rglob("TiltCache/TS_b/*.json"):
        recs[f.stem] = json.loads(f.read_text(encoding="utf-8"))
    assert len(recs) == n_b
    assert tomo_stream.import_new(P, imp, 60.0, log=lambda m: None)["added"] == ["TS_b"]
    # A missing first record must not trigger speculative reads of its cached neighbours.
    if partial:
        sorted((tmp_path / "proj").rglob("TiltCache/TS_b/*.json"))[0].unlink()
    from unittest.mock import patch
    with patch.object(tp.pp, "read_movie", wraps=tp.pp.read_movie) as read:
        tp._motion_pass(P, P.job(jm.id), log=lambda m: None)
        assert read.call_count == int(partial)
    assert len(calls) == n_a + n_b + int(partial)
    out = TiltSeriesSet.load(P, jm)
    i = [s["name"] for s in out.series].index("TS_b")
    mics = out.series[i]["files"]["micrograph"]
    movies = TiltSeriesSet.load(P, imp).series[i]["files"]["movie"]
    for m, mov in zip(mics, movies):
        stem = os.path.splitext(os.path.basename(mov))[0].replace(".", "_")
        assert m == recs[stem]["out"]["micrograph"]
    drift = out.column("drift_a")[out.rows(i)]
    assert np.allclose(drift, [recs[os.path.splitext(os.path.basename(m))[0].replace(".", "_")]["drift_a"]
                               for m in movies])
    # a damaged movie arriving: noted once (not read again while unchanged), the others go on
    bad = tmp_path / "frames" / "TS_c_000_0.0.mrc"
    _write_series(tmp_path, "TS_c", 2)
    bad.write_bytes(b"not an mrc file")
    now = time.time()
    _age_all(tmp_path)
    n_c = len(list((tmp_path / "frames").glob("TS_c_*")))
    said = []
    assert tp.arriving_tilts(P, P.job(jm.id), log=said.append, now=now) == n_c - 1
    assert sum("not done as it arrived" in m for m in said) == 1
    assert tp.arriving_tilts(P, P.job(jm.id), log=said.append, now=now) == 0 and len(said) == n_c
    # a movie written again after it was done: the pass corrects it again
    os.utime(young, None)
    assert tp._cached_tilt(P, P.job(jm.id), tp.settings_of(P.job(jm.id), tp.TomoMotionCtfSettings),
                           TiltSeriesSet.load(P, imp).series[i], TiltSeriesSet.load(P, imp),
                           TiltSeriesSet.load(P, imp).rows(i)[-1], str(young), False) is None


def _pacetomo_twins(tmp_path, name="x_ts_001"):
    """A session folder laid out as PACEtomo writes it for the series `name`: its .mdoc, the same movies again as <name>_unsorted
    (sections in another order) and a one-image preview x_tgt_001."""
    _write_series(tmp_path, name, 0)
    mdoc = tmp_path / "mdoc" / f"{name}.mdoc"
    head, *secs = mdoc.read_text(encoding="utf-8").split("[ZValue")
    (tmp_path / "mdoc" / f"{name}_unsorted.mdoc").write_text(head + "".join("[ZValue" + x for x in secs[::-1]), encoding="utf-8")
    (tmp_path / "mdoc" / "x_tgt_001.mdoc").write_text(head + "[ZValue" + secs[0].replace(name, "x_tgt"), encoding="utf-8")
    return head, secs


def test_live_replay_of_a_pacetomo_folder(tmp_path):
    """A Live replay of a session folder that holds each series twice (x_ts_001 and x_ts_001_unsorted: the same
    movies) and a one-image preview: the batch import takes one series (tomo_io.tilt_series_mdocs); the Live import
    took two - every particle twice in the refinement - and waited for the preview for ever, so the collection was
    never over and no stage made its final pass. Replayed tilt by tilt through the session's ticks."""
    from celeris import tomo_io
    _folders(tmp_path)
    head, secs = _pacetomo_twins(tmp_path)
    full = {n: (tmp_path / "mdoc" / n).read_text(encoding="utf-8") for n in ("x_ts_001.mdoc", "x_ts_001_unsorted.mdoc")}
    s = _settings(tmp_path)
    assert [x["name"] for x in tomo_io.read_tilt_series(s).series] == ["x_ts_001"]       # the batch import: one

    P = Project(str(tmp_path / "proj"))
    livesta.set_kind(P, "sta")
    livesession.set_stage(P, "tomo_import", options=dict(stable_s=60.0, end_after_s=100.0,
                                                         settings=dict(mdoc=str(tmp_path / "mdoc") + "/", apix=APIX)))
    livesession.set_stage(P, "tomo_import", state="running")
    tick = lambda: livesession.tick(P, log=lambda *a: None)                # noqa: E731
    imp = lambda: livesta.load(P)["stages"]["tomo_import"]                 # noqa: E731
    # the collection running: both files of the series grow (the unsorted one a tilt ahead), the preview is new
    (tmp_path / "mdoc" / "x_ts_001.mdoc").write_text(head + "".join("[ZValue" + x for x in secs[:4]), encoding="utf-8")
    (tmp_path / "mdoc" / "x_ts_001_unsorted.mdoc").write_text(head + "".join("[ZValue" + x for x in secs[:5][::-1]), encoding="utf-8")
    tick()
    w = imp()["waiting"]
    assert imp().get("job") is None and set(w) == {"x_ts_001", "x_tgt_001"}, w     # (the twin is not a series)
    # the series complete and at rest
    for n, text in full.items():
        (tmp_path / "mdoc" / n).write_text(text, encoding="utf-8")
    _age_all(tmp_path)
    tick()
    j = livesta._stage_job(P, imp())
    assert [x["name"] for x in TiltSeriesSet.load(P, j).series] == ["x_ts_001"]
    assert not imp().get("waiting")                                        # (the old preview is no tilt series)
    tick()
    assert [x["name"] for x in TiltSeriesSet.load(P, j).series] == ["x_ts_001"]     # nothing taken twice
    assert tomo_stream.import_new(P, j, 60.0, log=lambda m: None) == dict(added=[], grown=[], waiting={})
    # no new series for end_after_s: the collection is over
    d = livesta.load(P)
    with livesession._locked(P):
        d["stages"]["tomo_import"]["last_new"] = time.time() - 1000
        livesession.save(P, d)
    tick()
    assert imp()["over"]
    # a second series arrives after all: taken once, though its unsorted twin sorts first by time
    _pacetomo_twins(tmp_path, "x_ts_002")
    _age_all(tmp_path)
    _old(tmp_path / "mdoc" / "x_ts_002_unsorted.mdoc", 900.0)
    tick()
    assert [x["name"] for x in TiltSeriesSet.load(P, j).series] == ["x_ts_001", "x_ts_002"]
    # names asked for explicitly bypass the rule, as in the batch import
    parts, _ = tomo_stream.complete_series(_settings(tmp_path, names=["x_ts_001_unsorted"]), set(), 60.0)
    assert [p[0]["name"] for p in parts] == ["x_ts_001_unsorted"]


def test_tilts_of_a_twin_or_a_preview_are_not_done_as_they_arrive(tmp_path):
    """tomo_preprocess.arriving_tilts follows the import's rule: it looks at neither the series' second .mdoc nor
    an old one-image preview (both were motion-corrected into Tilts/<name>/ of their own)."""
    from celeris import tomo_io
    _folders(tmp_path)
    _pacetomo_twins(tmp_path)
    _age_all(tmp_path)
    paths = tomo_io._mdoc_paths(str(tmp_path / "mdoc") + "/")
    again = tomo_io.repeated_mdocs(paths)
    assert {os.path.basename(p): v for p, v in again.items()} == {"x_ts_001_unsorted.mdoc": "x_ts_001"}
    # a series taken in under its other name stays that series
    again = tomo_io.repeated_mdocs(paths, known={"x_ts_001_unsorted"})
    assert {os.path.basename(p): v for p, v in again.items()} == {"x_ts_001.mdoc": "x_ts_001_unsorted"}


@pytest.mark.parametrize("ticks", [0, 2])
def test_sta_retires_legacy_spa_suspension(tmp_path, ticks):
    from celeris import api, scheduler

    p = Project(str(tmp_path / "proj"))
    old = p.new_job("Class2D", dict(live=True, live_yield=True), [])
    p.set_status(old, "cancelled")
    d = livesession.load(p)
    d["stages"]["class2d"].update(job=old.id, state="stopped")
    livesession.save(p, d)
    livesta.set_kind(p, "sta")
    child = p.new_job("Select", dict(source=old.id), [old])
    p.set_status(child, "queued")
    for _ in range(ticks):
        livesession.tick(p)
    if ticks:
        assert not p.job(old.id).params.get("live_yield")
    project = api.Project(p.root)
    with pytest.raises(api.JobFailed):
        project.job(old.id).wait(timeout=-1, drive=False, log=False)
    assert project.jobs(status="cancelled")["id"].tolist() == [old.id]
    assert scheduler.input_status(p)[old.id] == "cancelled"
    scheduler.next_job(p)
    assert p.job(child.id).status == "failed"
