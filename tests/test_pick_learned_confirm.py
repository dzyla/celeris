# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The automatic blob's learned confirmation (Pick setting learned_confirm, column learned_ok): a candidate below the
automatic threshold is kept where DeepPick's general network picks the same place. Opt-in (off by default; the Pick
preset "Crowded micrographs (learned confirmation)" turns it on). Synthetic, CPU."""
import numpy as np

from celeris import picking as pk
from celeris import pickthreshold as pt
from celeris import pipeline as pl


class _Job:
    type = "Pick"
    params = dict(blob_shape="auto", region_filter=False)


def test_confirmed_by_distance():
    xy = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 300.0]])
    learned = np.array([[20.0, 0.0], [0.0, 255.0]])
    assert pk.confirmed(xy, learned, 100.0).tolist() == [True, False, False]   # within 0.25 x the diameter only
    assert pk.confirmed(xy, np.zeros((0, 2)), 100.0).tolist() == [False] * 3
    assert len(pk.confirmed(np.zeros((0, 2)), learned, 100.0)) == 0


def test_learned_ok_takes_every_confirmed_candidate_over_the_floor_and_the_agreement_check_is_off():
    """The shipped rule is the one taken through 2D classification (door5_4): every confirmed candidate with score >=
    min_score, whatever share of the kept picks the learned picker confirms (CONFIRM_AGREE 0). With CONFIRM_AGREE > 0
    confirmed candidates count only on a micrograph where the learned picker confirms at least that share of the picks
    the automatic threshold keeps (at least CONFIRM_MIN of them)."""
    score = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 1.9, 1.0])
    kept = np.array([1, 1, 1, 1, 1, 0, 0], bool)
    two = np.array([1, 1, 0, 0, 0, 1, 1], bool)                         # 2 of the 5 kept: 0.4
    one = np.array([1, 0, 0, 0, 0, 1, 1], bool)                         # 1 of 5
    assert pk.CONFIRM_AGREE == 0
    assert pk.learned_ok(two, score, kept, 1.75).tolist() == [1, 1, 0, 0, 0, 1, 0]
    assert pk.learned_ok(two, score, kept, 0.0).tolist() == [1, 1, 0, 0, 0, 1, 1]
    assert pk.learned_ok(one, score, kept, 1.75).tolist() == [1, 0, 0, 0, 0, 1, 0]          # no agreement check
    assert pk.learned_ok(two[2:], score[2:], kept[2:], 1.75).tolist() == [0, 0, 0, 1, 0]    # nor a count of kept


def test_learned_ok_with_an_agreement_check(monkeypatch):
    score = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 1.9, 1.0])
    kept = np.array([1, 1, 1, 1, 1, 0, 0], bool)
    two = np.array([1, 1, 0, 0, 0, 1, 1], bool)
    one = np.array([1, 0, 0, 0, 0, 1, 1], bool)
    monkeypatch.setattr(pk, "CONFIRM_AGREE", 0.4)
    assert pk.learned_ok(two, score, kept, 1.75).tolist() == [1, 1, 0, 0, 0, 1, 0]
    assert not pk.learned_ok(one, score, kept, 1.75).any()
    assert not pk.learned_ok(two[2:], score[2:], kept[2:], 1.75).any()  # fewer than CONFIRM_MIN kept


def test_select_and_keep_for_take_confirmed_candidates_with_the_automatic_threshold_only():
    """Before: a confirmed candidate below the automatic threshold was left out like any other."""
    z0 = np.zeros(4)
    c = pk.Candidates(np.zeros((4, 2)), np.array([5.0, 1.8, 1.8, 0.5]), z0, z0, default_threshold=2.0)
    c.learned_ok = np.array([False, True, False, False])
    assert list(pk.select(c)) == [0, 1]                                  # automatic (the candidates' own threshold)
    assert list(pk.select(c, 2.0, learned=True)) == [0, 1]               # the job passing its automatic threshold
    assert list(pk.select(c, 2.0)) == [0] and list(pk.select(c, 1.0)) == [0, 1, 2]   # a threshold given: score only
    z = dict(score=c.score, local_std=np.ones(4), local_mean=np.zeros(4), inside=np.ones(4),
             learned_ok=np.array([0.0, 1.0, np.nan, 1.0], np.float32))
    z["local_std"][3] = 9.0                                              # (still under the contamination filters)
    auto, th = pt.keep_for(_Job(), dict(_Job.params, threshold=None), z, 2.0)
    assert auto.tolist() == [True, True, False, False] and th == 2.0
    user = pt.keep_for(_Job(), dict(_Job.params, threshold=1.0), z, 2.0)[0]
    assert user.tolist() == [True, True, True, False]                    # a threshold the user sets: the score decides
    z.pop("learned_ok")                                                  # tables without the column: as before
    assert pt.keep_for(_Job(), dict(_Job.params, threshold=None), z, 2.0)[0].tolist() == [True, False, False, False]


def test_pick_job_keeps_confirmed_candidates_and_its_rethresholds_agree(tmp_path, monkeypatch):
    """A Pick job whose learned picker (stood in for: picks everywhere) confirms every candidate: it keeps the eligible candidates at or
    above min_score, below the automatic threshold too; re-flagging, a re-threshold job and Apply of automatic keep the
    same; a threshold set by hand keeps by score alone. The default (off) never runs the learned picker, writes no
    column and keeps the same candidates by score alone."""
    from celeris import picknet
    from test_follow_resume import DIAM, _add_mic, _project
    rng = np.random.default_rng(4)
    prj, mc, ids = _project(tmp_path, 2)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    asked = []

    def everywhere(mic, apix, diameter_a, ctf=None, optics=None, dark=True, regions=None):   # picks 0.2 diameter
        asked.append(diameter_a)                                                             # apart all over
        h, w = mic.shape
        g = np.arange(0.0, max(h, w) * apix + diameter_a, 0.2 * diameter_a)
        return np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    monkeypatch.setattr(picknet, "confirm_positions", everywhere)
    base = dict(diameter_a=DIAM, figures="none", region_filter=False)
    job = pl.pick_job(prj, mc, pl.PickSettings(**base, learned_confirm=True))
    pl.run(prj, [job], log=lambda *a: None)
    assert asked and set(asked) == {DIAM}
    z = prj.table(job, "picks").read()
    keep, sc, at = np.asarray(z["keep"], bool), np.asarray(z["score"], np.float64), np.asarray(z["auto_th"])
    lo = np.asarray(z["learned_ok"]) > 0
    assert np.array_equal(lo, sc >= pk.BLOB_MIN_SCORE)                   # confirmed: every candidate at the floor
    elig = pt.eligible(prj.job(job.id), z)                              # (every filter but the score: the slider's)
    want = elig & ~(np.asarray(z["noise_ok"]) <= 0) & ((sc >= at) | lo)   # automatic: the noise floor too
    assert np.array_equal(keep, want)
    assert (keep & (sc < at)).any()                                      # kept below the automatic threshold
    re = pl.rethreshold(prj, prj.job(job.id), threshold=None)            # a re-threshold job, automatic
    assert np.array_equal(np.asarray(prj.table(re, "picks").read()["keep"], bool), want)
    th = float(np.median(sc[lo & (sc < at)])) + 1e-3
    pt.set_threshold(prj, prj.job(job.id), th, choice="here")            # a threshold set by hand: score alone
    assert np.array_equal(np.asarray(prj.table(job, "picks").read()["keep"], bool), elig & (sc >= th))
    pt.set_threshold(prj, prj.job(job.id), None, choice="here")          # back to automatic: confirmed ones again
    assert np.array_equal(np.asarray(prj.table(job, "picks").read()["keep"], bool), want)
    from celeris import micview                                          # the page draws them kept below it too
    mv = np.asarray(z["movie"]) == ids[0]
    mp = micview.picks_of(prj, prj.job(job.id), prj.movie(ids[0])["stem"])
    assert mp["learned"] == lo[mv].astype(int).tolist()
    asked.clear()
    off = pl.pick_job(prj, mc, pl.PickSettings(**base))                  # the default: off
    pl.run(prj, [off], log=lambda *a: None)
    assert not asked                                                     # the learned picker is never run
    zo = prj.table(off, "picks").read()
    assert "learned_ok" not in zo or not np.isfinite(np.asarray(zo["learned_ok"], np.float64)).any()
    ko, so, ao = np.asarray(zo["keep"], bool), np.asarray(zo["score"], np.float64), np.asarray(zo["auto_th"])
    assert np.array_equal(ko, pt.eligible(prj.job(off.id), zo) & ~(np.asarray(zo["noise_ok"]) <= 0) & (so >= ao))
    assert np.array_equal(so, sc) and np.array_equal(ko, keep & (sc >= at))   # the same candidates; kept by score alone


def test_agreement_share_is_of_the_automatic_picks_also_when_a_job_starts_with_a_threshold(tmp_path, monkeypatch):
    """With an agreement check (CONFIRM_AGREE > 0), the share counts the picks the automatic threshold keeps, noise
    floor included. Before: a job started
    with a threshold left the noise floor out of that count, so set back to automatic it could keep other picks than a
    job started automatic."""
    from celeris import picknet
    from test_follow_resume import DIAM, _add_mic, _project
    rng = np.random.default_rng(5)
    prj, mc, ids = _project(tmp_path, 2)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    monkeypatch.setattr(picknet, "confirm_positions", lambda mic, apix, d, *a, **k: np.zeros((0, 2)))
    monkeypatch.setattr(pk, "CONFIRM_AGREE", 0.4)                        # (the check is off by default: on here)
    seen = {}
    real = pk.learned_ok

    def spy(confirmed_, score, kept, min_score=0.0):
        seen.setdefault(tag, []).append(np.asarray(kept, bool).copy())
        return real(confirmed_, score, kept, min_score)
    monkeypatch.setattr(pk, "learned_ok", spy)
    base = dict(diameter_a=DIAM, figures="none", region_filter=False, learned_confirm=True)
    tag = "auto"
    a = pl.pick_job(prj, mc, pl.PickSettings(**base))
    pl.run(prj, [a], log=lambda *x: None)
    za = prj.table(a, "picks").read()
    assert (np.asarray(za["noise_ok"]) <= 0).any()                       # (the noise floor drops some candidates)
    tag = "manual"
    m = pl.pick_job(prj, mc, pl.PickSettings(**base, threshold=0.5))
    pl.run(prj, [m], log=lambda *x: None)
    assert len(seen["auto"]) == len(seen["manual"]) == len(ids)
    for ka, km in zip(seen["auto"], seen["manual"]):
        assert np.array_equal(ka, km)


def test_off_by_default_and_the_crowded_preset_turns_it_on():
    """learned_confirm is opt-in: off in PickSettings and in a Pick job made without settings; the
    built-in preset "Crowded micrographs (learned confirmation)" sets it and nothing else; Negative stain leaves it
    off."""
    from celeris import jobpresets, stain
    assert pl.PickSettings().learned_confirm is False
    assert "learned_confirm" not in stain.DEFAULTS["Pick"]                # (off already: the default)
    p = jobpresets.get("Pick", "Crowded micrographs (learned confirmation)")
    assert p["values"] == {"learned_confirm": True}
    st = next(x for x in jobpresets.BUILTIN if x["type"] == "Pick" and x["name"] == "Negative stain")
    assert not st["values"].get("learned_confirm", False)
    _, st1, used = jobpresets.apply(None, "Pick", p["name"], {}, {"diameter_a": 150.0})
    assert st1 == {"learned_confirm": True, "diameter_a": 150.0} and used["problems"] == []
    assert pl.PickSettings(**st1).learned_confirm is True
    _, st2, _ = jobpresets.apply(None, "Pick", p["name"], {}, {"learned_confirm": False})   # a setting given wins
    assert st2["learned_confirm"] is False
    assert pl.pick_settings_of({"diameter_a": 150.0}).learned_confirm is False   # a job that lacks the setting: off
