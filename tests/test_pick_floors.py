# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The automatic blob's noise floor and threshold floor (Pick settings noise_floor / min_score, version 4) and the
helpers of scripts/pick_precision.py: synthetic, CPU."""
import os
import sys

import numpy as np
import torch

from celeris import picking as pk
from celeris import pipeline as pl
from celeris import pickthreshold as pt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


def _half_empty(rng, n=40, size=1024, apix=4.0, d=160.0, noise=1.5):
    """Disk particles on the left half only, the right half empty ice with the same noise."""
    yy, xx = np.mgrid[:size, :size]
    r = d / 2 / apix
    img, pts = np.zeros((size, size), np.float32), []
    while len(pts) < n:
        c = rng.uniform([2 * r, 2 * r], [size / 2 - 2 * r, size - 2 * r])
        if all(np.hypot(*(c - q)) > 2.3 * r for q in pts):
            pts.append(c)
    for x, y in pts:
        img += np.exp(-(np.hypot(xx - x, yy - y) / (0.5 * r)) ** 4)
    mic = torch.as_tensor(-img + rng.normal(0, noise, img.shape).astype(np.float32))
    return mic, apix, np.array(pts) * apix, d, size * apix


def test_noise_floor_drops_empty_ice_more_than_particles():
    rng = np.random.default_rng(5)
    mic, apix, pts, d, width = _half_empty(rng)
    c0 = pk.blob_auto_candidates(mic, apix, d, shapes={"disk 0.8": pk.BLOB_SHAPES["disk 0.8"]})
    assert c0.noise_ok is None and c0.raw is not None and len(c0.raw) == len(c0.score)
    c = pk.blob_auto_candidates(mic, apix, d, shapes={"disk 0.8": pk.BLOB_SHAPES["disk 0.8"]}, noise_floor=0.6)
    np.testing.assert_allclose(c.score, c0.score)                       # the candidates and scores are the same
    keep = c.score >= c.default_threshold
    right = c.xy_a[:, 0] > 0.55 * width                                 # empty ice
    _, found = pk.match(c.xy_a[keep & c.noise_ok], pts, 0.25 * d)
    hit0, found0 = pk.match(c.xy_a[keep], pts, 0.25 * d)
    assert found.sum() >= found0.sum() - 1, (found.sum(), found0.sum())  # the particles stay
    gone_empty = 1 - c.noise_ok[keep & right].mean()
    gone_true = 1 - c.noise_ok[keep][hit0].mean()
    assert gone_empty > 0.3 and gone_true < 0.05, (gone_empty, gone_true)   # (a strong floor on white noise)


def test_min_score_floor_and_off():
    rng = np.random.default_rng(6)
    mic, apix, pts, d, _ = _half_empty(rng, n=10)
    c = pk.blob_auto_candidates(mic, apix, d, shapes={"disk 0.8": pk.BLOB_SHAPES["disk 0.8"]}, min_score=50.0)
    assert c.default_threshold >= 50.0
    c0 = pk.blob_auto_candidates(mic, apix, d, shapes={"disk 0.8": pk.BLOB_SHAPES["disk 0.8"]})
    assert c0.default_threshold < 50.0


def test_old_jobs_pick_with_the_current_floors():
    """No legacy level: a job made before noise_floor / min_score (version < 4) picks its further micrographs with the
    current defaults, as a new job would."""
    s = pl.PickSettings()
    assert s.noise_floor == pk.BLOB_NOISE_FLOOR and s.min_score == pk.BLOB_MIN_SCORE
    old = pl.pick_settings_of(dict(diameter_a=150.0, settings_version=3))
    assert old.noise_floor == pk.BLOB_NOISE_FLOOR and old.min_score == pk.BLOB_MIN_SCORE
    assert old.blob_shape == "auto"
    assert not hasattr(pl.PickSettings, "migrate")                      # no legacy level for any Pick setting


class _Job:
    type = "Pick"
    params = dict(blob_shape="auto", region_filter=False)


def test_keep_for_honours_noise_ok():
    z = dict(score=np.array([5.0, 5.0, 1.0]), local_std=np.ones(3), local_mean=np.zeros(3), inside=np.ones(3),
             noise_ok=np.array([1.0, 0.0, 1.0], np.float32))
    k, th = pt.keep_for(_Job(), dict(_Job.params, threshold=None), z, 2.0)
    assert k.tolist() == [True, False, False] and th == 2.0
    z.pop("noise_ok")                                                   # older tables: no column, nothing dropped
    assert pt.keep_for(_Job(), dict(_Job.params, threshold=None), z, 2.0)[0].tolist() == [True, True, False]


def test_fixed_positions_flags_a_detector_line_only():
    import pick_precision as pp
    rng = np.random.default_rng(0)
    d = 150.0
    mv, xy = [], []
    for m in range(60):                                                 # 300 picks spread over 4000 x 4000 A each
        p = rng.uniform(0, 4000, (300, 2))
        mv.append(np.full(len(p), m))
        xy.append(p)
    line = np.stack([np.linspace(500, 3500, 30), np.full(30, 2000.0)], 1)   # the same row on 50 micrographs
    for m in range(50):
        mv.append(np.full(len(line), m))
        xy.append(line + rng.normal(0, 5, line.shape))
    mv, xy = np.concatenate(mv), np.concatenate(xy)
    f = pp.fixed_positions(mv, xy, d)
    on_line = np.abs(xy[:, 1] - 2000) < 20
    assert f[on_line].mean() > 0.8 and f[~on_line].mean() < 0.05, (f[on_line].mean(), f[~on_line].mean())


def test_good_cut_and_auc():
    import pick_precision as pp
    rows = [dict(particles=850, rate=0.05), dict(particles=150, rate=0.8)]
    assert pp.good_cut(rows) == round(pp.GOOD_FRAC * 0.8, 4)            # the 90th percentile by particles: the good class
    assert abs(pp.auc([2, 3, 4], [0, 1]) - 1.0) < 1e-9 and abs(pp.auc([1], [1]) - 0.5) < 1e-9


def test_user_threshold_wins_over_the_noise_floor():
    """The floors belong to the automatic threshold: a threshold the user sets keeps every candidate above it, in
    keep_for (Apply on the page, Live updates through job_write) and in eligible (the slider's counts) alike."""
    z = dict(score=np.array([5.0, 5.0, 1.5, 0.5]), local_std=np.ones(4), local_mean=np.zeros(4), inside=np.ones(4),
             noise_ok=np.array([1.0, 0.0, 0.0, 1.0], np.float32))
    auto = pt.keep_for(_Job(), dict(_Job.params, threshold=None), z, 2.0)[0]
    user = pt.keep_for(_Job(), dict(_Job.params, threshold=1.0), z, 2.0)[0]
    assert auto.tolist() == [True, False, False, False]
    assert user.tolist() == [True, True, True, False]
    elig = pt.eligible(_Job(), z)                                       # the slider: kept at t = elig & score >= t
    assert ((elig & (z["score"] >= 1.0)) == user).all()


def test_pick_jobs_user_threshold_and_rethreshold_ignore_the_noise_floor(tmp_path):
    """A Pick job (strong noise floor so that some candidates fall under it): automatic - none under the floor kept;
    the same micrographs with a threshold set at the start, by a re-threshold job and in place on the job (the page's
    Apply) - every eligible candidate above the threshold kept, under the floor or not."""
    from test_follow_resume import DIAM, _add_mic, _project
    rng = np.random.default_rng(3)
    prj, mc, ids = _project(tmp_path, 2)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    base = dict(diameter_a=DIAM, figures="none", region_filter=False, noise_floor=0.9)
    pk = pl.pick_job(prj, mc, pl.PickSettings(**base))
    pl.run(prj, [pk], log=lambda *a: None)
    z = prj.table(pk, "picks").read()
    keep, low, sc = np.asarray(z["keep"], bool), np.asarray(z["noise_ok"]) == 0, np.asarray(z["score"])
    assert low.any() and not (keep & low).any()                         # automatic: the floor holds
    # a threshold about the median of the low scores, in the widest gap between two of them: the slider's scores are
    # rounded to 4 decimals, so a threshold at a score (np.quantile) counted that candidate on one side or the other
    s = np.sort(sc[low])
    i = len(s) // 4 + int(np.argmax(np.diff(s[len(s) // 4:max(len(s) // 4 + 2, 3 * len(s) // 4)])))
    assert s[i + 1] - s[i] > 1e-4                                       # (else the rounding decides the side again)
    th = float(0.5 * (s[i] + s[i + 1]))
    want = pt.eligible(prj.job(pk.id), z) & (sc >= th)
    assert (want & low).any()

    def kept(j):
        return np.asarray(prj.table(j, "picks").read()["keep"], bool)
    pk2 = pl.pick_job(prj, mc, pl.PickSettings(**base, threshold=th))   # a threshold given at the start
    pl.run(prj, [pk2], log=lambda *a: None)
    assert np.array_equal(kept(pk2), want)
    re = pl.rethreshold(prj, prj.job(pk.id), threshold=th)              # a re-threshold job
    assert np.array_equal(kept(re), want)
    from celeris import jobview                                         # the page's slider before Apply: the same count
    st = jobview.pick_stats(prj, prj.job(pk.id))
    slider = int(((np.asarray(st["elig"]) > 0) & (np.asarray(st["score"]) >= th)).sum())
    pt.set_threshold(prj, prj.job(pk.id), th, choice="here")             # in place (the page's Apply)
    assert np.array_equal(kept(prj.job(pk.id)), want) and slider == int(want.sum())


def test_stain_defaults_turn_the_floors_off():
    from celeris import jobpresets, stain
    assert stain.DEFAULTS["Pick"]["noise_floor"] == 0.0 and stain.DEFAULTS["Pick"]["min_score"] == 0.0
    p = next(x for x in jobpresets.BUILTIN if x["type"] == "Pick" and x["name"] == "Negative stain")
    assert p["values"]["blob_shape"] == "disk" and p["values"]["noise_floor"] == 0.0 and p["values"]["min_score"] == 0.0


def test_select_without_a_threshold_takes_the_pickers_own():
    """picking.select(c) with no threshold always took the score histogram's mode, never the candidates' own automatic
    threshold (log_candidates' LOG_THRESHOLD, blob_auto_candidates' null threshold) nor the automatic blob noise
    floor: LoG scores [1, 1.5, 2.5] with a threshold of 2 kept all three. The job passes its thresholds explicitly
    (unchanged); a direct caller now gets the same picks."""
    from celeris.picking import Candidates, select
    z = np.zeros(3)
    c = Candidates(np.zeros((3, 2)), np.array([1.0, 1.5, 2.5]), z, z, default_threshold=2.0)
    assert list(select(c)) == [2]
    assert list(select(c, 1.2)) == [1, 2]                         # a threshold given wins
    c.noise_ok = np.array([True, True, False])
    assert list(select(c)) == [] and list(select(c, 1.2)) == [1, 2]   # the floor guards the automatic threshold only
    c2 = Candidates(np.zeros((3, 2)), np.array([1.0, 1.5, 2.5]), z, z)
    assert list(select(c2)) == [0, 1, 2]                          # no own threshold: the histogram's, as before
