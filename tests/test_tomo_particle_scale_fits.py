# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-particle amplitude scales and soft weights of the subtomogram refinement (TomoRefine3D particle_scale /
particle_weight): the fits alone, without a refinement (CPU, ~1 s; the refinements are in test_tomo_particle_scale.py):

- the scale fit: each half set normalised and shrunk on its own (a half's scales never depend on the other half's
  numbers), median 1, few / noisy tilts shrunk toward 1, the range clipped and the clipped share counted before
  clipping (the summary's scale_record takes that share, not a recount of the clipped values);
- the weight rule: a robust logistic of the fit within each series and half set;
- the settings' migration (version 6).
"""
import numpy as np
import torch

from celeris import tomo_refine as tf


# ------------------------------------------------------------------------------------------------ the fits alone
def test_scales_per_half_median_shrink_clip():
    rng = np.random.default_rng(0)
    n = 400
    half = np.repeat([0, 1], n // 2)
    a_true = rng.uniform(0.5, 1.5, n)
    den = np.full(n, 4.0e4)                            # information per particle (var of the raw fit 1 / (2 den))
    den[:20] = 0.002                                   # a few particles with almost no information (few tilts)
    num = a_true * den + rng.normal(0, 1, n) * np.sqrt(den / 2)
    a, info = tf.particle_scales(torch.as_tensor(num), torch.as_tensor(den), torch.as_tensor(half))
    a = a.numpy()
    for h in (0, 1):
        assert abs(np.median(a[half == h]) - 1.0) < 0.02, np.median(a[half == h])
    good = np.arange(n) >= 20
    for h in (0, 1):
        k = good & (half == h)
        assert np.corrcoef(a[k], a_true[k])[0, 1] > 0.99
    assert np.abs(a[:20] - 1.0).max() < 0.05, a[:20]  # no information: shrunk to 1
    assert 0.0 <= info["clipped_share"] <= 1.0 and info["p05"] < 1.0 < info["p95"]
    # a half's scales do not depend on the other half's numbers (normalised and shrunk per half set)
    num2, den2 = num.copy(), den.copy()
    num2[half == 1] *= 3.0
    den2[half == 1] *= 0.5
    a2, _ = tf.particle_scales(torch.as_tensor(num2), torch.as_tensor(den2), torch.as_tensor(half))
    assert np.array_equal(a2.numpy()[half == 0], a[half == 0])
    # clipped to SCALE_RANGE; non-finite / empty fits read 1
    num3 = num.copy()
    num3[25] = -50 * den[25]                           # anti-correlated
    num3[26] = 50 * den[26]
    den3 = den.copy()
    den3[27] = 0.0
    a3, info3 = tf.particle_scales(torch.as_tensor(num3), torch.as_tensor(den3), torch.as_tensor(half))
    lo, hi = tf.SCALE_RANGE
    assert np.isclose(float(a3[25]), lo) and np.isclose(float(a3[26]), hi) and float(a3[27]) == 1.0
    assert info3["clipped_share"] >= 2 / n


def test_weights_robust_logistic_per_series_and_half():
    rng = np.random.default_rng(1)
    n = 600
    ts = np.repeat([0, 1, 2], n // 3)
    half = np.tile([0, 1], n // 2)
    fit = rng.normal(0.1, 0.01, n) + 0.05 * ts          # series differ in their fit level: judged within a series
    fit[:30] = 0.02 + 0.05 * ts[:30]                    # junk: far below their series' median
    w, info = tf.particle_weights(fit, ts, torch.as_tensor(half))
    w = w.numpy()
    assert w.min() >= 0 and w.max() <= 1
    assert np.all(w[:30] < 0.05), w[:30]
    for t in range(3):
        k = (ts == t) & (np.arange(n) >= 30)
        assert 0.6 < np.median(w[k]) <= 0.99, (t, np.median(w[k]))   # at a series' median: 0.95
    assert 0 < info["mean"] < 1 and info["below_half"] > 0
    # one half's weights do not depend on the other's fits
    fit2 = fit.copy()
    fit2[half == 1] = rng.normal(0, 1, (half == 1).sum())
    w2, _ = tf.particle_weights(fit2, ts, torch.as_tensor(half))
    assert np.array_equal(w2.numpy()[half == 0], w[half == 0])


def test_settings_migrate_and_defaults():
    from celeris.jobspec import version_of
    s = tf.TomoRefine3DSettings()
    assert s.particle_scale is False and s.particle_weight == "off"
    assert version_of(tf.TomoRefine3DSettings) == 7      # (7: the within-half ref_denmod)
    old = tf.TomoRefine3DSettings.migrate(dict(sym="C6", drop_frac=0.2), 5)
    assert old["particle_scale"] is False and old["particle_weight"] == "off"
    kept = tf.TomoRefine3DSettings.migrate(dict(particle_scale=True, particle_weight="fit"), 5)
    assert kept["particle_scale"] is True and kept["particle_weight"] == "fit"


def test_summary_record_keeps_the_fits_clipped_share():
    lo, hi = tf.SCALE_RANGE
    num = torch.tensor([1.0, 1.0, 1.0, 1.0, 1e3, -1e3], dtype=torch.float64) * 1e4
    den = torch.full((6,), 1e4, dtype=torch.float64)
    a, info = tf.particle_scales(num, den, torch.tensor([0, 0, 0, 1, 1, 1]))
    assert info["clipped_share"] == round(2 / 6, 4)              # strictly outside the range before clipping
    rec = tf.scale_record(a, np.arange(6.0))
    assert "clipped_share" not in rec and rec["range"] == [lo, hi]   # (write_outputs keeps particle_scales' share)
    D = 1e10                                                     # (no shrinkage to speak of)
    a2, info2 = tf.particle_scales(torch.tensor([1.0, 1.0, 1.0, hi], dtype=torch.float64) * D,
                                   torch.full((4,), D, dtype=torch.float64), torch.tensor([0, 0, 0, 0]))
    assert abs(float(a2[3]) - hi) < 1e-3 and info2["clipped_share"] == 0.0   # at a bound, not beyond it: not clipped
