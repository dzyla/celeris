# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Detector defects and the local-motion model on synthetic data (GPU, seconds).

Defects: a hot pixel was already replaced by motion_correct; a dead column (no counts) and the gain's defect pixels
(0 / NaN) are too, while a dark region (a grid bar) is left alone. Motion model: the fitted local motion has zero mean
over the frames at every position (the frame-average convention), also when outlier patches are dropped from the fit.

    pytest -q tests/test_wpc_defects.py
"""
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import preprocess as pp

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


def test_dead_column_and_gain_defects_replaced_grid_bar_kept():
    rng = np.random.default_rng(0)
    n, ny, nx = 12, 256, 256
    lam = np.full((ny, nx), 2.0)
    lam[:, 200:240] = 0.0                                  # a grid bar: a dark region, not a defect
    fr = rng.poisson(lam, (n, ny, nx)).astype(np.uint8)
    fr[:, :, 50] = 0                                       # a dead column
    fr[:, 100, 100] = 200                                  # a hot pixel
    gain = np.ones((ny, nx), np.float32)
    gain[30, 30], gain[31, 31] = 0.0, np.nan               # defects marked in the gain
    mic = pp.motion_correct(fr, gain, 1.0, 1.0, align_apix=2.0, patches=0)
    m = mic.sum.cpu().numpy()
    good = m[:, :190].mean()
    assert m[:, 50].mean() > 0.7 * good, (m[:, 50].mean(), good)      # the dead column is filled in (the frame mean)
    assert np.isfinite(m).all()                            # a NaN in the gain made the whole micrograph NaN before
    assert abs(m[30, 30] - good) < 0.8 * good and abs(m[31, 31] - good) < 0.8 * good    # within the shot noise
    assert m[100, 100] < 3 * good                          # the hot pixel too
    assert m[:, 205:235].mean() < 0.1 * good               # the grid bar stays dark


def test_integers_that_are_not_counts_keep_their_pixels():
    """An integrating camera's image (20 ADU per electron) and raw counts with an 8 % pixel gain spread are integers
    whose spread the Poisson rule does not describe: it replaced 2.4 % and 7.2 % of their pixels. A real defect is
    still found; a plain counting movie keeps the Poisson rule's answer exactly."""
    g = torch.Generator().manual_seed(0)
    adu = (torch.poisson(torch.full((1024, 1024), 250.0), generator=g) * 20).numpy().astype(np.uint16)
    adu[500, 600] = 60000                                  # a hot pixel
    gain = (1 + 0.08 * torch.randn(1024, 1024, generator=g)).clamp_min(0.1)
    raw = torch.poisson(torch.full((1024, 1024), 5000.0) * gain, generator=g).numpy().astype(np.uint16)
    for img in (adu, raw):
        hot, _ = pp.frame_defects(img[None], None, "cpu")
        assert float(hot.float().mean()) < 1e-4, float(hot.float().mean())
    assert bool(pp.frame_defects(adu[None], None, "cpu")[0][500, 600])
    counts = torch.poisson(torch.full((8, 512, 512), 6.0), generator=g).numpy().astype(np.uint8)
    counts[:, 100, 100] = 40                               # hot
    counts[:, :, 7] = 0                                    # dead
    hot, _ = pp.frame_defects(counts, None, "cpu")
    tot = torch.as_tensor(counts.sum(0), dtype=torch.float32)
    mu = float(tot.median())
    rule = (tot > mu + 10 * np.sqrt(mu) + 10) | pp._dead_pixels(tot, tot > mu + 10 * np.sqrt(mu) + 10, mu)
    assert torch.equal(hot, rule) and bool(hot[100, 100]) and bool(hot[:, 7].all())


def test_dead_pixel_rule_spares_poisson_zeros():
    """Where few counts are expected a zero is normal: no pixel is called dead below 20 expected counts."""
    rng = np.random.default_rng(1)
    tot = torch.as_tensor(rng.poisson(5.0, (512, 512)).astype(np.float32))
    assert int(pp._dead_pixels(tot, torch.zeros_like(tot, dtype=torch.bool), 5.0).sum()) == 0
    tot = torch.as_tensor(rng.poisson(40.0, (512, 512)).astype(np.float32))
    assert int(pp._dead_pixels(tot, torch.zeros_like(tot, dtype=torch.bool), 40.0).sum()) == 0
    tot[7, :] = 0
    assert int(pp._dead_pixels(tot, torch.zeros_like(tot, dtype=torch.bool), 40.0)[7].sum()) == 512


def test_motion_model_has_no_static_warp():
    torch.manual_seed(0)
    n = 40
    t = torch.linspace(0, 1, n)
    g = torch.linspace(-0.8, 0.8, 5)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    cen = torch.stack([xx.flatten(), yy.flatten()], 1)

    def field(xy):
        x, y = xy[:, 0:1], xy[:, 1:2]
        f = torch.stack([4 * t[None] * (x + 0.5 * y * y) + 2 * t[None] ** 2 * x * y, 4 * t[None] * (-y + 0.7 * x * y)], -1)
        return f - f.mean(1, keepdim=True)                 # relative to the frame average, as patch_shifts measures

    r = field(cen) + 0.5 * torch.randn(len(cen), n, 2)
    for p in (0, 4, 8):                                     # patches on contamination: wild shifts on some frames
        r[p, ::3] += 8 * torch.randn(len(r[p, ::3]), 2)
    r = r - r.mean(1, keepdim=True)
    m = pp.MotionModel(cen, t, r)
    fine = torch.stack(torch.meshgrid(torch.linspace(-1, 1, 21), torch.linspace(-1, 1, 21), indexing="xy"), -1).reshape(-1, 2)
    model = m(fine, t)
    assert float(model.mean(1).norm(dim=1).max()) < 1e-4    # no time-independent part anywhere
    assert float((model - field(fine)).norm(dim=2).pow(2).mean().sqrt()) < 0.16          # 0.22 A with the static part


def _clean_gain(ny=384, nx=448, seed=3):
    """A realistic clean gain: a smooth sensor-wide gradient, a dim corner and 4 % pixel-to-pixel spread."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ny, 0:nx]
    g = (1 + 0.25 * xx / nx - 0.1 * yy / ny) * (1 + 0.04 * rng.standard_normal((ny, nx)))
    g[:40, :40] *= 0.6                                     # a dark corner: a region, not a defect
    return g.astype(np.float32)


def test_gain_outliers_found_clean_gain_flags_nothing():
    g = _clean_gain()
    # a clean gain: only its 0 / NaN pixels (none here) - motion correction stays as it was
    assert not bool(pp.gain_defects(g).any())
    bad = g.copy()
    bad[10, 300], bad[200, 50] = 0.0, np.nan               # marked defects
    bad[100, 100] *= 6.0                                   # a hot gain pixel
    bad[150, 151] *= 0.2                                   # a nearly dead one
    bad[:, 222] *= 4.0                                     # a whole column, beside which a defect would hide
    bad[60, 223] *= 3.0
    m, info = pp.gain_defects(bad, details=True)
    m = m.numpy()
    for y, x in ((10, 300), (200, 50), (100, 100), (150, 151), (60, 223)):
        assert m[y, x], (y, x)
    assert m[:, 222].all() and info["bad_columns"] == [222] and not info["bad_rows"]
    assert info["zero"] == 1 and info["not_finite"] == 1 and info["low"] == 1
    assert int(m.sum()) == 384 + 5                         # nothing else (the column holds none of the others)
    assert info["defects"] == int(m.sum()) and 0.035 < info["sd"] < 0.045
    # an inverted gain: the same pixels
    inv = pp._inverted(bad)
    assert np.array_equal(pp.gain_defects(inv).numpy(), m)


def test_clean_gain_motion_correct_unchanged_and_defects_replaced(monkeypatch, tmp_path):
    """A gain without outliers gives the same micrograph as the rule before (only 0 / non-finite pixels of the gain);
    a gain with outliers has them replaced in every frame (one mask with the movie's hot pixels), and the figure /
    summary report them."""
    rng = np.random.default_rng(1)
    n, ny, nx = 8, 256, 256
    g = _clean_gain(ny, nx)
    fr = rng.poisson(3.0 / g, (n, ny, nx)).astype(np.uint8)
    fr[:, 20, 20] = 90                                     # the movie's own hot pixel

    def old_rule(frames, gain, dev, gain_model=None):      # frame_defects as it was (gain: 0 / non-finite only)
        hot, gt = orig(frames, None, dev)
        gt = torch.as_tensor(np.ascontiguousarray(gain), device=dev)
        hot |= ~torch.isfinite(gt) | (gt <= 0)
        return hot, torch.where(torch.isfinite(gt), gt, torch.zeros_like(gt))
    orig = pp.frame_defects
    new = pp.motion_correct(fr, g, 1.0, 1.0, align_apix=2.0, patches=0)
    monkeypatch.setattr(pp, "frame_defects", old_rule)
    old = pp.motion_correct(fr, g, 1.0, 1.0, align_apix=2.0, patches=0)
    monkeypatch.setattr(pp, "frame_defects", orig)
    assert torch.equal(new.sum, old.sum) and torch.equal(new.sum_dw, old.sum_dw)
    assert np.array_equal(new.shifts, old.shifts)

    bad = g.copy()
    bad[128, 64] *= 25.0                                   # a gain pixel 25x its neighbours: a bright spot in every frame
    hot, _ = pp.frame_defects(fr, bad, "cpu")
    assert bool(hot[128, 64]) and bool(hot[20, 20]) and int(hot.sum()) == 2
    m = pp.motion_correct(fr, bad, 1.0, 1.0, align_apix=2.0, patches=0).sum.cpu().numpy()
    good = float(np.median(m))
    assert abs(m[128, 64] - good) < 0.8 * good             # within the shot noise, not 25 x

    from celeris import pipeline as pl

    class Job:
        id, name = 7, "007_motionctf_t"
        params = {"gain_defect_model": pp.GAIN_DEFECT_MODEL}

        def out(self, name):
            return str(tmp_path / ("j007_" + name))

        def find(self, name):
            p = tmp_path / ("j007_" + name)
            return str(p) if p.exists() else None
    j = Job()
    many = bad.copy()
    many[::7, ::5] = 0.0                                   # 1,900 defects: 2.9 % of the pixels
    rec = pl.gain_report(None, j, "/x/gain.mrc", many, "as is", log=lambda *a: None)
    assert rec["defects"] == int(pp.gain_defects(many).sum()) and (tmp_path / "j007_gain_defects.png").exists()
    assert (tmp_path / "j007_gain_defects.plot.json").exists()
    d, warn = pl.gain_defects_summary(j)
    assert d["defects"] == rec["defects"] and "defect pixels" in warn
    assert pl.gain_report(None, j, "/x/gain.mrc", many, "as is") is None          # once per job and gain
    (tmp_path / "j007_gain_defects.json").write_text('{"defects": 1, "share": 1e-6}', encoding="utf-8")
    d, warn = pl.gain_defects_summary(j)
    assert d["defects"] == 1 and warn == ""


def test_absurd_pixel_is_a_defect_and_the_micrograph_stays_finite():
    """One pixel of 7e31 in one frame of a float movie (EMPIAR-10146 has one): it wrecked the mean that chooses the
    rule, nothing was flagged and the micrograph came out NaN. Now it is a defect and the micrograph is finite; a movie
    without it flags the same pixels as before."""
    rng = np.random.default_rng(4)
    fr = rng.poisson(2.0, (12, 96, 96)).astype(np.float32)
    clean, _ = pp.frame_defects(fr, None, "cpu")
    bad = fr.copy()
    bad[5, 40, 50] = 7.27e31
    hot, _ = pp.frame_defects(bad, None, "cpu")
    assert bool(hot[40, 50]) and int(hot.sum()) == int(clean.sum()) + 1 - int(clean[40, 50])
    mic = pp.motion_correct(bad, None, 1.0, 1.0, align_apix=2.0, patches=0)
    assert bool(torch.isfinite(mic.sum).all()) and bool(torch.isfinite(mic.sum_dw).all())
    inf = fr.copy()
    inf[2, 10, 10] = np.inf
    assert bool(pp.frame_defects(inf, None, "cpu")[0][10, 10])


def test_run_of_absurd_gain_values_is_flagged_and_the_micrograph_stays_finite():
    """A gain holding a run of absurd values along a row (a deposited gain: 37 pixels at up to 7.6e31, 5 near
    1e-19): each one's neighbourhood mean held the others, so the neighbourhood test flagged 3 of them; frames x gain
    overflowed and every micrograph of the session drifted ~800 A with a failed CTF fit. Every one is a defect now, a
    clean gain still flags nothing, and the micrograph is finite with the drift of the movie without the run."""
    g = _clean_gain(256, 256)
    assert not bool(pp.gain_defects(g).any())
    bad = g.copy()
    bad[100, 60:97] = np.geomspace(1e20, 7.6e31, 37)          # a run of 37 absurd pixels
    bad[180, 10:15] = 1e-19                                  # and a run of absurdly small ones
    m, info = pp.gain_defects(bad, details=True)
    m = m.numpy()
    assert m[100, 60:97].all() and m[180, 10:15].all() and info["absurd"] == 42
    assert int(m.sum()) == 42 and info["high"] == 0 and info["low"] == 0   # (out of the means: no neighbour flagged)
    rng = np.random.default_rng(6)
    sh = np.cumsum(rng.normal(0, 0.6, (10, 2)), 0)
    base = rng.poisson(0.14 / g * 40, (256, 256)).astype(np.float32)
    fr = np.stack([np.roll(base, (int(round(y)), int(round(x))), (0, 1)) for y, x in sh])
    fr = rng.poisson(fr / 40 * 4).astype(np.uint8)
    ref = pp.motion_correct(fr, g, 1.0, 1.0, align_apix=2.0, patches=0)
    mic = pp.motion_correct(fr, bad, 1.0, 1.0, align_apix=2.0, patches=0)
    assert bool(torch.isfinite(mic.sum).all()) and bool(torch.isfinite(mic.sum_dw).all())
    assert np.abs(np.asarray(mic.shifts) - np.asarray(ref.shifts)).max() < 1.0


def test_absurd_rule_on_a_gain_with_few_positive_pixels_uses_their_exact_median():
    """A gain of zeros with three positive pixels (1, 1, 1e10): the median is that of every positive pixel, not of a
    sample drawn with replacement (seed 0 drew the 1e10 pixel twice: the two normal pixels became the defects)."""
    g = np.zeros((32, 32), np.float32)
    g[3, 3], g[10, 20], g[25, 7] = 1.0, 1.0, 1e10
    m, info = pp.gain_defects(g, details=True)
    m = m.numpy()
    assert m[25, 7] and not m[3, 3] and not m[10, 20] and info["absurd"] == 1


def test_all_nan_movie_refused_and_padded_float_movie_keeps_its_pixels():
    """A movie with no finite pixel is refused with a clear error (randint(0, 0) crashed); a float movie whose
    larger part is one constant value (zero padding / outside the beam: robust spread 0) flags neither the padding
    nor its ordinary lit pixels - before, every lit pixel was a 'defect' - but still a hot one."""
    with pytest.raises(ValueError):
        pp.frame_defects(np.full((3, 32, 32), np.nan, np.float32), None, "cpu")
    rng = np.random.default_rng(5)
    for fill in (0.0, 7.0):                          # zero padding (the sparse rule), a filled region (MAD 0)
        fr = np.full((10, 64, 64), fill, np.float32)
        fr[:, :24, :] = rng.normal(100.0, 10.0, (10, 24, 64)).astype(np.float32)   # 37.5 % lit
        fr[3, 5, 7] = 1e5
        hot, _ = pp.frame_defects(fr, None, "cpu")
        assert bool(hot[5, 7]) and int(hot.sum()) <= 3, (fill, int(hot.sum()))


def test_sparse_counting_movie_keeps_the_sparse_rule():
    """Median-0 counting movies (a tomography tilt) are judged by the sparse rule, not the constant-region
    rule: a pixel 6 counts over 8 frames of lambda 0.01 is hot (the constant-region rule would raise the bar to ~21)."""
    rng = np.random.default_rng(6)
    fr = rng.poisson(0.01, (8, 256, 256)).astype(np.float32)
    fr[:, 100, 100] = 0
    fr[:6, 100, 100] = 1
    hot, _ = pp.frame_defects(fr, None, "cpu")
    assert bool(hot[100, 100])


def test_inverted_gain_scale_ignores_absurd_pixels():
    """_inverted scaled the reciprocal gain by the gain's mean: a few absurd pixels (a real gain had 37 up to 7.6e31)
    put that mean at ~1e26 and every normal pixel of an inverted gain there, so frames overflowed float32 in the power
    spectrum. The scale comes from the pixels within GAIN_ABSURD_FACTOR of the median; a clean gain is scaled exactly
    as before (the plain mean)."""
    g = _clean_gain()
    clean = pp._inverted(g)
    ok = np.isfinite(g) & (g > 0)
    old = np.zeros_like(g)
    old[ok] = 1.0 / g[ok]
    old *= g[ok].mean() / old[ok].mean()
    assert np.array_equal(clean, old)                       # clean: unchanged
    bad = g.copy()
    bad[5, 5], bad[7, 9] = 7.6e31, 3e30
    inv = pp._inverted(bad)
    assert np.isfinite(inv).all()
    m = np.ones(bad.shape, bool)
    m[5, 5] = m[7, 9] = False
    np.testing.assert_allclose(np.median(inv[m]), np.median(clean[m]), rtol=1e-3)


def test_dead_subpixel_of_a_super_resolution_gain_is_a_defect():
    """A gain at twice the frames' size is 2 x 2 averaged: a dead (0) sub-pixel made a 0.75 pixel, inside
    gain_defects' limits - a 25 % dark pixel in every micrograph. Its block is a defect now, the gain plain or
    inverted; the other blocks are the mean as before."""
    import torch
    from celeris import preprocess as pp
    rng = np.random.default_rng(1)
    g = (1 + 0.03 * rng.standard_normal((128, 128))).astype(np.float32)
    g[40, 40] = 0.0
    for name in ("as is", "as is, inverted"):
        G = pp.oriented_gain(g, name, (64, 64))
        assert bool(pp.gain_defects(torch.as_tensor(G))[20, 20]), name
    G = pp.oriented_gain(g, "as is", (64, 64))
    assert np.isclose(G[10, 11], g[20:22, 22:24].mean())
