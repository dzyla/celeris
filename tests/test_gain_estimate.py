# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The fixed-pattern check and the gain estimated from the movies (gainest.py) on synthetic counting movies.

A detector with a known per-pixel sensitivity (pixel noise, column and row structure) under a smooth beam, a
different specimen in every movie: the estimate recovers the sensitivity; the check is silent on gain-corrected
movies and on a correct gain, flags uncorrected movies and a stale gain; a re-gain halfway through a session is found
as a change point near the right movie; movies of two frame sizes get a gain each. One MotionCtf run end to end with
gain estimate (summary keys, gain files, micrograph stats).

    pytest -q tests/test_gain_estimate.py       (CPU: CELERIS_DEVICE=cpu)
"""
import json
import math
import os

import numpy as np
import pytest
import torch

from celeris import gainest as ge
from celeris import gpu
from celeris import preprocess as pp

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

NY, NX = 192, 224


def sensitivity(seed, ny=NY, nx=NX, pix=0.06, col=0.03, row=0.01):
    r = np.random.default_rng(seed)
    s = 1 + pix * r.standard_normal((ny, nx)) + col * r.standard_normal(nx)[None, :] + row * r.standard_normal(ny)[:, None]
    return np.clip(s, 0.3, None)


def beam(ny=NY, nx=NX):
    y, x = np.mgrid[:ny, :nx]
    return 1.0 + 0.15 * np.cos((x - nx / 2) / nx * 2.0) * np.cos((y - ny / 2) / ny * 2.0)


def specimen(seed, ny=NY, nx=NX):
    """A different specimen per movie: smooth contrast (ice, particles) of a few % (not reproduced between movies)."""
    r = np.random.default_rng(10_000 + seed)
    f = np.fft.rfft2(r.standard_normal((ny, nx)))
    ky, kx = np.fft.fftfreq(ny)[:, None], np.fft.rfftfreq(nx)[None, :]
    f *= np.exp(-(ky ** 2 + kx ** 2) / (2 * 0.03 ** 2))
    x = np.fft.irfft2(f, s=(ny, nx))
    return 1 + 0.05 * x / x.std()


def movie(seed, s, frames=8, lam=3.0):
    """Counting frames (uint16) of one movie on a detector of sensitivity s."""
    r = np.random.default_rng(seed)
    rate = lam * s * beam(*s.shape) * specimen(seed, *s.shape)
    return r.poisson(rate[None].repeat(frames, 0)).astype(np.uint16)


def sums(seed, s, **kw):
    fr = movie(seed, s, **kw)
    hot, _, tot = pp.frame_defects(fr, None, gpu.default(), want_sum=True)
    return tot, hot


def check_of(n, s, gain=None, start=0):
    dev = gpu.default()
    c = None
    for m in range(start, start + n):
        tot, hot = sums(m, s)
        if c is None:
            c = ge.PatternCheck(tot.shape, 1, dev, gain is not None)
        c.add(tot, hot, None if gain is None else torch.as_tensor(gain, device=dev), m)
    return c


def dev_corr(a, b):
    """Correlation of two images' deviations from their own smooth background."""
    ta, tb = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    good = (ta > 0) & (tb > 0)
    da, db = ge.rel_dev(ta, good, ge.GAIN_SMOOTH_PX), ge.rel_dev(tb, good, ge.GAIN_SMOOTH_PX)
    keep = good & ge.interior(good.shape)
    return ge.pair_stats(da, db, keep)["r"]


def test_known_gain_recovered():
    s = sensitivity(1)
    G = ge.GroupSums((NY, NX), 60)
    for m in range(60):
        tot, hot = sums(m, s)
        G.add(tot, hot, m, m)
    g, info = ge.segment_gain(G.chunks, ge.recurring(G.flags, 60), counts_per_movie=24.0, n_movies=60,
                              dev=gpu.default())
    assert g.shape == (NY, NX) and abs(float(g[g > 0].mean()) - 1) < 1e-3
    r = dev_corr(1 / np.where(g > 0, g, 1), s)
    assert r > 0.9, r                                    # 1440 counts per pixel: noise 2.6 % against a 6.8 % pattern
    assert 5.0 < info["pattern_pct"] < 9.0 and info["weights"]["columns"] > 0.9
    # the expected residual (after shrinkage) is what is left against the truth
    q = np.where(g > 0, g * s, np.nan)
    keep = np.isfinite(q)
    keep[:16], keep[-16:], keep[:, :16], keep[:, -16:] = False, False, False, False
    left = 100 * np.nanstd(q[keep] / np.nanmean(q[keep]))
    assert left < 1.6 * info["residual_pct"] + 0.3, (left, info)


def test_estimate_fits_the_gpu_room_it_asks_for(monkeypatch):
    """segment_gain runs on the GPU when it has room for ESTIMATE_ARRAYS frame-sized float64 arrays (_compute_dev):
    each frame array is freed once used, so while rel_dev works (its own five arrays and _box's four) at most three
    others are held - the halves and their sum, later the three deviation maps (five before: ~14.5 arrays at the
    peak, past the room asked for). Counted on any device from the frames that call rel_dev; on a GPU the allocator's
    peak is measured too, at least one array inside the room (the count does not change the gain it makes)."""
    import inspect
    held, real = [], ge.rel_dev

    def counting(S, good, *a, **k):
        ids, f = set(), inspect.currentframe().f_back
        while f is not None and f.f_code.co_name in ("background", "segment_gain"):
            ids |= {id(v) for v in f.f_locals.values()
                    if torch.is_tensor(v) and v.dtype == torch.float64 and tuple(v.shape) == tuple(good.shape)}
            f = f.f_back if f.f_code.co_name != "segment_gain" else None
        held.append(len(ids))
        return real(S, good, *a, **k)
    dev = gpu.exact_device(gpu.default())                 # (the host for MPS: no float64 there, as _compute_dev)
    r = np.random.default_rng(7)
    s = 1 + 0.03 * r.standard_normal((LY, LX)) + 0.01 * r.standard_normal(LX)[None, :]
    chunks, bad = chunk_sums(s, lam=500.0), np.zeros(s.shape, bool)
    g0, _ = ge.segment_gain(chunks, bad, dev=dev)
    monkeypatch.setattr(ge, "rel_dev", counting)
    g1, _ = ge.segment_gain(chunks, bad, dev=dev)
    np.testing.assert_allclose(g1, g0, rtol=0, atol=1e-6)
    assert len(held) == 4 and max(held) <= 3, held       # (background's pass, the sum, the two halves)
    monkeypatch.setattr(ge, "rel_dev", real)
    if gpu.is_gpu(dev):
        ny, nx = 1024, 1536
        r = np.random.default_rng(8)
        s = 1 + 0.03 * r.standard_normal((ny, nx))
        chunks, bad = chunk_sums(s, lam=500.0), np.zeros(s.shape, bool)
        gpu.synchronize()
        base = gpu.memory_allocated(dev)
        gpu.reset_peak_memory_stats(dev)
        ge.segment_gain(chunks, bad, dev=dev)
        gpu.synchronize()
        peak = (gpu.max_memory_allocated(dev) - base) / (8 * ny * nx)
        print(f"segment_gain GPU peak: {peak:.2f} frame-sized float64 arrays (room asked for: {ge.ESTIMATE_ARRAYS})")
        assert peak < ge.ESTIMATE_ARRAYS - 1, peak


LY, LX = 384, 512                       # (the estimate's 129 px background box fits on both sides of a line)
LINES = {"one": {-1: 1.22, 0: 0.35, 1: 1.22},                    # a column at x0.35 between two at x1.22
         "pair": {-1: 1.22, 0: 0.35, 1: 0.41, 2: 1.23},          # two low between two bright (EMPIAR-13097's kind)
         "mild": {-1: 1.05, 0: 0.70, 1: 0.75, 2: 1.05}}          # within gain_defects' factor: corrected by the gain


def chunk_sums(s, lam=2000.0, k=4, seed=0):
    """k chunk sums (lam counts per pixel each, flat beam) on a detector of sensitivity s."""
    r = np.random.default_rng(seed)
    return [r.poisson(lam * s).astype(np.float32) for _ in range(k)]


@pytest.mark.parametrize("layout", sorted(LINES))
@pytest.mark.parametrize("axis", ["column", "row"])
def test_line_leaves_no_band_in_the_estimate(layout, axis):
    """A detector line with counts (no defect rule takes it) in the background box lowered the box mean of every
    pixel within 64 px of it, and the estimate corrected that 129 px band too low (0.6 % on EMPIAR-13097's pair, as
    measured there). Left out of the background mean, the band is gone; the line itself is still corrected (or, too
    far off, a defect of the gain that motion correction replaces)."""
    at = LX // 2
    s = np.ones((LY, LX))
    for k, v in LINES[layout].items():
        s[:, at + k] = v
    line = at + np.asarray(sorted(LINES[layout]))
    if axis == "row":
        s = np.ascontiguousarray(s.T)
    chunks = chunk_sums(s)
    S = torch.as_tensor(np.sum(chunks, 0), dtype=torch.float64, device=gpu.default())
    ones = torch.ones(S.shape, dtype=torch.bool, device=S.device)
    bg, cols, rows = ge.background(S, ones, lines=True)
    assert torch.equal(bg, ge.background(S, ones))
    flagged = (cols if axis == "column" else rows).cpu().numpy()
    assert flagged[line].all() and not (rows if axis == "column" else cols).any()
    out = ~bg.cpu().numpy()
    if axis == "row":
        out = out.T
    # the line out of the background mean; besides it at most the first pass's band edges (64 - 66 px off, where the
    # box takes in part of the cluster: left out, they cost nothing)
    assert out[:, line].all() and out.all(0).sum() <= len(line) + 4
    g, info = ge.segment_gain(chunks, np.zeros(s.shape, bool), dev=gpu.default())
    lo = info["background_left_out"]
    assert len(line) <= lo[axis + "s"] <= len(line) + 4 and lo[("row" if axis == "column" else "column") + "s"] == 0, lo
    q = g * s                                            # 1 where the gain is right
    if axis == "row":
        q = q.T
    c = q[16:-16].mean(0)
    band = np.setdiff1d(np.arange(at - 64, at + 65), line)
    side = np.r_[16:at - 80, at + 81:LX - 16]
    off = 100 * (c[band].mean() / c[side].mean() - 1)
    assert abs(off) < 0.05, off
    ref = c[np.r_[at - 8:at - 2, at + 4:at + 10]].mean()
    for x in line:
        dead = bool((q[:, x] == 0).all())
        assert dead or abs(c[x] / ref - 1) < 0.01, (x, c[x] / ref)
        assert not dead or s.min() < 0.5                 # (only the x0.35 / x0.41 columns are taken as defects)


def test_no_line_estimate_unchanged_by_the_background_rule(monkeypatch):
    """Without lines the background leaves out nothing that matters: the same gain as with every good pixel in the
    box mean, also with a super-resolution sensor's alternate columns and rows (each its own parity's median)."""
    r = np.random.default_rng(5)
    s = (1 + 0.03 * r.standard_normal((LY, LX)) + 0.01 * r.standard_normal(LX)[None, :]
         + 0.005 * r.standard_normal(LY)[:, None])
    s[:, 1::2] *= 1.07
    s[1::2, :] *= 0.95
    chunks, bad = chunk_sums(s, lam=500.0), np.zeros(s.shape, bool)
    g, info = ge.segment_gain(chunks, bad, dev=gpu.default())
    lo = info["background_left_out"]
    assert lo["columns"] == 0 and lo["rows"] == 0 and lo["pixels"] < 1e-4 * s.size, lo
    monkeypatch.setattr(ge, "background", lambda S, good, *a, **k: (        # (as before: every good pixel, no line)
        good, torch.zeros(good.shape[1], dtype=torch.bool, device=good.device),
        torch.zeros(good.shape[0], dtype=torch.bool, device=good.device)))
    g0, _ = ge.segment_gain(chunks, bad, dev=gpu.default())
    ok = (g > 0) & (g0 > 0)
    assert 100 * np.sqrt(np.mean((g[ok] / g0[ok] - 1) ** 2)) < 0.01


def test_background_mean_falls_back_where_little_is_left():
    """A box whose background holds less than BG_MIN_SHARE of its good pixels takes the mean of all of them."""
    S = torch.as_tensor(np.random.default_rng(3).poisson(100.0, (96, 96)), dtype=torch.float64)
    good = torch.ones(S.shape, dtype=torch.bool)
    d = ge.rel_dev(S, good, 33)
    assert torch.equal(ge.rel_dev(S, good, 33, torch.zeros_like(good)), d)
    assert torch.equal(ge.rel_dev(S, good, 33, good), d)
    bg = good.clone()
    bg[:, 40:44] = False                                 # (four columns out of the mean: their own values still evaluated)
    d2 = ge.rel_dev(S, good, 33, bg)
    box = S[32:65, 25:58]
    m = torch.cat([box[:, :15], box[:, 19:]], 1).mean()  # (pixel 48, 41: its box without columns 40 - 43)
    assert abs(float(d2[48, 41]) - float(S[48, 41] / m - 1)) < 1e-12
    assert abs(float(d[48, 41]) - float(S[48, 41] / box.mean() - 1)) < 1e-12
    assert torch.equal(d2[:, 80:], d[:, 80:])            # (boxes that do not reach those columns: as before)
    S2 = torch.arange(1.0, 65.0, dtype=torch.float64).reshape(8, 8)
    g2 = torch.ones(S2.shape, dtype=torch.bool)
    bg2 = torch.zeros_like(g2)
    bg2[0, 0] = True
    d3 = ge.rel_dev(S2, g2, 3, bg2)                      # (3 x 3 boxes, clipped: pixel 0, 0 has 4 pixels, 1 background)
    assert float(d3[0, 0]) == 0.0                        # a quarter: the background's mean (itself)
    assert torch.equal(d3[1:, 1:], ge.rel_dev(S2, g2, 3)[1:, 1:])      # 1 of 9: less, the mean of all


def estimate_q(s, noise=True, base=None):
    """The estimate from k chunk sums on a detector of sensitivity s: g x s (1 where the gain is right) and its info."""
    chunks = chunk_sums(s) if noise else [(2000.0 * s).astype(np.float32) for _ in range(4)]
    g, info = ge.segment_gain(chunks, np.zeros(s.shape, bool), base=base, dev=gpu.default())
    return g * s, g, info


def band_pct(c, at, line, side):
    """The mean of the column profile c over the 129 columns around `at` (the line's own left out) against `side`, %."""
    b = np.setdiff1d(np.arange(max(at - 64, 0), min(at + 65, c.size)), line)
    return 100 * (c[b].mean() / c[side].mean() - 1)


@pytest.mark.parametrize("axis", ["column", "row"])
def test_line_found_without_noise(axis):
    """Without counting noise (a simulated frame) the profiles' robust spread is 0: the line still leaves the
    background mean (LINE_FLOOR)."""
    at = LX // 2
    s = np.ones((LY, LX))
    s[:, at], s[:, at - 1], s[:, at + 1] = 0.35, 1.22, 1.22
    q, _, info = estimate_q(s if axis == "column" else np.ascontiguousarray(s.T), noise=False)
    c = (q if axis == "column" else q.T)[16:-16].mean(0)
    assert abs(band_pct(c, at, [at - 1, at, at + 1], np.r_[16:at - 80, at + 81:LX - 16])) < 0.05
    assert info["background_left_out"][axis + "s"] >= 3


def test_line_clusters_at_the_frame_edge():
    """Nine columns at the left edge and eight rows at the bottom (x0.8): a window centred or mirrored at the edge takes
    the cluster's own level for its median; the window moved inward does not - no band beside them, both corrected."""
    s = np.ones((LY, LX))
    s[:, :9] *= 0.8
    s[-8:, :] *= 0.8
    q, _, info = estimate_q(s)
    lo = info["background_left_out"]
    assert lo["columns"] >= 9 and lo["rows"] >= 8, lo
    c, r = q[16:-16].mean(0), q[:, 16:-16].mean(1)
    for prof, n, near, far in ((c, 9, np.arange(9, 73), np.r_[150:LX - 16]), (r, 8, np.arange(LY - 72, LY - 8),
                                                                              np.r_[16:LY - 150])):
        ref = prof[far].mean()
        assert abs(100 * (prof[near].mean() / ref - 1)) < 0.05, (n, prof[near].mean() / ref)
        cl = prof[:n] if prof is c else prof[-n:]
        assert np.abs(cl / ref - 1).max() < 0.01, (n, cl / ref)


@pytest.mark.parametrize("axis", ["column", "row"])
def test_line_in_the_border_corrected(axis):
    """A line in the frame's border (where no shrinkage weight is learned) and no other column pattern: corrected in
    full, as a line left out of the background (with the band gone the bulk's weight fell to ~0.2)."""
    s = np.ones((LY, LX))
    s[:, 5] = 0.7
    q, _, info = estimate_q(s if axis == "column" else np.ascontiguousarray(s.T))
    c = (q if axis == "column" else q.T)[16:-16].mean(0)
    ref = c[150:LX - 16].mean()
    assert abs(c[5] / ref - 1) < 0.01, c[5] / ref
    assert abs(100 * (c[6:70].mean() / ref - 1)) < 0.05


def test_lines_on_a_super_resolution_sensor():
    """Alternate columns 7 % apart and a line on an even and on an odd column: each column is judged against its own
    parity's median, so both are found; no band, both corrected, the parity pattern in the gain."""
    s = np.ones((LY, LX))
    s[:, 1::2] *= 1.07
    s[:, 150] *= 0.75
    s[:, 351] *= 0.75
    q, _, info = estimate_q(s)
    assert info["background_left_out"]["columns"] >= 2
    c = q[16:-16].mean(0)
    side = np.r_[16:86, 215:287, 416:LX - 16]
    for at in (150, 351):
        assert abs(band_pct(c, at, [at], side)) < 0.05, at
        assert abs(c[at] / c[side].mean() - 1) < 0.01, (at, c[at] / c[side].mean())
    assert abs(c[side[side % 2 == 1]].mean() / c[side[side % 2 == 0]].mean() - 1) < 0.002


@pytest.mark.parametrize("path", ["frames x base", "segment_gain base"])
def test_correction_on_a_base_gain_leaves_no_band(path):
    """gain_base: a base that corrects a line only in part, with defect (0) pixels - the correction estimated on top
    of it leaves no band and, times the base, corrects the line's neighbours; the base's defects stay defects. The job
    multiplies the frames by the base and estimates the correction alone (`estimate`, then `_times_base`);
    segment_gain's own base does both."""
    at = LX // 2
    s = np.ones((LY, LX))
    s[:, at], s[:, at - 1], s[:, at + 1] = 0.35, 1.22, 1.22
    base = np.ones((LY, LX), np.float32)
    base[:, at] = 2.0                                    # (the frames x base: the line at 0.7, its neighbours as read)
    base[100, 100:110] = 0
    if path == "frames x base":
        chunks = [(c * base).astype(np.float32) for c in chunk_sums(s)]
        g, _ = ge.segment_gain(chunks, np.zeros(s.shape, bool), dev=gpu.default())
        q = g * base * s
    else:
        q, g, _ = estimate_q(s, base=base)
    c = q[16:-16].mean(0)
    assert abs(band_pct(c, at, [at - 1, at, at + 1], np.r_[16:at - 80, at + 81:LX - 16])) < 0.05
    ref = c[np.r_[at - 8:at - 2, at + 3:at + 9]].mean()
    for x in (at - 1, at, at + 1):
        assert bool((q[:, x] == 0).all()) or abs(c[x] / ref - 1) < 0.01, (x, c[x] / ref)
    assert (g[100, 100:110] == 0).all()


@pytest.mark.parametrize("n", [100, 101])
def test_line_flags_at_both_ends_and_both_parities(n):
    """The line test's windows (own parity, moved inward at the ends; an even and an odd length): lines at the first
    and the last two entries are found and nothing else, with and without a super-resolution parity step."""
    r = np.random.default_rng(n)
    keep = torch.zeros(n, dtype=torch.bool)
    keep[16:-16] = True
    for step in (0.0, 0.07):
        v = 1e-3 * r.standard_normal(n) + step * (np.arange(n) % 2)
        v[[0, 1, n - 2, n - 1]] -= 0.3
        f = ge._stands_out(torch.as_tensor(v), keep, ge.LINE_SD).numpy()
        assert np.flatnonzero(f).tolist() == [0, 1, n - 2, n - 1], (step, np.flatnonzero(f))


def test_dense_lines_estimate():
    """Every third column x0.8: a third of the columns left out of the background, the rest makes it; the estimate
    corrects every column."""
    s = np.ones((LY, LX))
    s[:, ::3] = 0.8
    q, _, info = estimate_q(s)
    assert info["background_left_out"]["columns"] >= 0.9 * len(range(0, LX, 3))
    c = q[16:-16].mean(0)
    assert np.abs(c / c.mean() - 1).max() < 0.005


def test_check_silent_on_corrected_movies_and_correct_gain():
    flat = np.ones((NY, NX))
    v, msg = ge.verdict(ge.evaluate(check_of(24, flat), 24.0, "")["raw"], None, "")
    assert v == "corrected" and msg == ""
    s = sensitivity(2)
    res = ge.evaluate(check_of(24, s, gain=(1 / s).astype(np.float32)), 24.0, "/x/gain.mrc")
    assert res["verdict"] == "corrected" and res["message"] == "", res
    assert res["raw"]["rms_pct"] > 4 and res["corrected"]["rms_pct"] < 0.5


def test_uncorrected_movies_flagged():
    res = ge.evaluate(check_of(12, sensitivity(3)), 24.0, "")
    assert res["verdict"] == "uncorrected" and "not gain-corrected" in res["message"]
    assert res["raw"]["z"] > ge.MIN_Z and res["raw"]["rms_pct"] > ge.UNCORRECTED_PCT
    assert 0.7 < res["raw"]["noise_vs_poisson"] < 1.3      # Poisson counts: the halves' own noise is counting noise


def test_stale_gain_flagged():
    s = sensitivity(4)
    old = sensitivity(5)                                 # another session's gain: same columns? no - all different
    stale = (1 / (0.5 * s + 0.5 * old)).astype(np.float32)     # half right: a pattern left
    res = ge.evaluate(check_of(24, s, gain=stale), 24.0, "/x/gain.mrc")
    assert res["verdict"] == "residual", res
    wrong = (1 / old).astype(np.float32)                 # another detector's gain entirely: more pattern than without
    res = ge.evaluate(check_of(24, s, gain=wrong), 24.0, "/x/gain.mrc")
    assert res["verdict"] == "adds", res


def test_change_point_found():
    sA, sB = sensitivity(6), sensitivity(7)
    n, at = 48, 29                                       # a re-gain before movie 29
    G = ge.GroupSums((NY, NX), n)
    for m in range(n):
        tot, hot = sums(m, sA if m < at else sB)
        G.add(tot, hot, m, m)
    used = [k for k in range(G.K) if G.n[k]]
    sums_ = [torch.as_tensor(G.chunks[k], dtype=torch.float64) for k in used]
    good = torch.as_tensor(~ge.recurring(G.flags, n))
    for x in sums_:
        good &= x > 0
    devs = [ge.rel_dev(x, good) for x in sums_]
    cps = ge.change_points(devs, good & ge.interior(good.shape))
    assert len(cps) == 1 and cps[0]["ratio"] < 0.5, cps
    b = cps[0]["after_chunk"]
    members = [[i for i in range(n) if G.chunk_idx[i] == k] for k in used]
    first = ge._refine_boundary(G.maps, [i for k in range(b) for i in members[k]],
                                [i for k in range(b + 2, len(used)) for i in members[k]],
                                sorted(i for k in (b, b + 1) for i in members[k]))
    assert abs(G.ids[first] - at) <= 1, (first, at)
    # one detector all along: no change point
    G = ge.GroupSums((NY, NX), n)
    for m in range(n):
        tot, hot = sums(m, sA)
        G.add(tot, hot, m, m)
    devs = [ge.rel_dev(torch.as_tensor(G.chunks[k], dtype=torch.float64), good) for k in range(G.K)]
    assert ge.change_points(devs, good & ge.interior(good.shape)) == []


@pytest.mark.parametrize("at", [6, 42])
def test_change_point_in_the_first_or_last_chunk(at):
    """A re-gain after the session's first chunk or before its last (48 movies, 8 chunks of 6): a side of one chunk
    has no pair within it; it is found all the same (before: boundaries with >= 2 chunks each side only)."""
    sA, sB = sensitivity(6), sensitivity(7)
    n = 48
    G = ge.GroupSums((NY, NX), n)
    for m in range(n):
        tot, hot = sums(m, sA if m < at else sB)
        G.add(tot, hot, m, m)
    good = torch.as_tensor(~ge.recurring(G.flags, n))
    for x in G.chunks:
        good &= torch.as_tensor(x) > 0
    devs = [ge.rel_dev(torch.as_tensor(G.chunks[k], dtype=torch.float64), good) for k in range(G.K)]
    cps = ge.change_points(devs, good & ge.interior(good.shape))
    assert len(cps) == 1 and cps[0]["after_chunk"] == at // 6 - 1 and cps[0]["ratio"] < 0.5, cps


def test_check_add_windows_and_duplicates(monkeypatch):
    monkeypatch.setattr(ge, "CHECK_WINDOW", 8)

    class J:
        id = 9001
    got = []
    s = sensitivity(9)
    for m in list(range(8)) + [3, 8, 9]:                 # movie 3 made again: not counted twice
        tot, hot = sums(m, s)
        ge.check_add(J, tot, hot, None, m, tot.shape, 1.0, "", 24.0, lambda k, r, f: got.append((r["movies"], f)))
    assert got[-1] == (8, True) and (6, False) in got    # evaluated at 6, closed at the window's 8
    out = ge.check_flush(J, 24.0, "", lambda k, r, f: got.append((r["movies"], f)))
    assert out == [] and not any(k[0] == J.id for k in ge._checks)   # 2 movies in the new window: too few, dropped


def test_acquisition_order_and_sample():
    paths = [f"/d/FoilHole_1_Data_2_3_20250101_{h:02d}0000_fractions.tiff" for h in (9, 3, 7, 1)]
    assert ge.acquisition_order(paths, [10, 11, 12, 13]) == [13, 11, 12, 10]
    # SerialEM's _MonDD_HH.MM.SS (EMPIAR-10288's names), across a new year; the numbers in the names do not count
    sem = ["/d/CB1__00007_Feb19_01.02.03.tif", "/d/CB1__00002_Feb18_23.26.46.tif", "/d/CB1__00005_Feb19_00.59.59.tif"]
    assert ge.acquisition_order(sem, [1, 2, 3]) == [2, 3, 1]
    ny = ["/d/a_0001_Jan01_00.10.00.tif", "/d/a_0002_Dec31_23.50.00.tif", "/d/a_0003_Jan01_00.05.00.tif"]
    assert ge.acquisition_order(ny, [1, 2, 3]) == [2, 3, 1]
    assert ge.name_stamps(["/d/a_Feb19_01.02.03.tif", "/d/b.tif"]) is None
    assert ge.sample_even(list(range(1000)), 5) == [0, 250, 500, 749, 999]
    assert ge.sample_size(30, 200) == 30 and ge.sample_size(10_000, 200) == 200 and ge.sample_size(10_000, 1) == 2


def _write_movie(path, fr):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(fr.astype(np.uint16))
        m.voxel_size = 1.0


def _project(tmp_path, shapes, regain_at=None, n_each=12):
    from celeris import pipeline as pl
    from celeris.project import Project
    raw = tmp_path / "raw"
    raw.mkdir()
    paths, k = [], 0
    for shape in shapes:
        s1 = sensitivity(20 + k, *shape)
        s2 = sensitivity(40 + k, *shape)
        for i in range(n_each):
            s = s2 if regain_at is not None and i >= regain_at else s1
            p = raw / f"FoilHole_{k}_Data_1_2_20250101_{10 + k:02d}{i:02d}00_fractions.mrc"
            _write_movie(str(p), movie(100 * k + i, s, frames=6))
            paths.append(str(p))
        k += 1
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=18.0, gain=ge.ESTIMATE, patches=0, ctf="none",
                                                   junk_mask="off", figures="none"))
    return prj, imp, mc


def test_groups_split_by_shape(tmp_path):
    prj, imp, mc = _project(tmp_path, [(NY, NX), (128, 160)], n_each=6)
    rec = ge.estimate(prj, mc, log=lambda *a: None)
    keys = sorted(g["key"] for g in rec["groups"])
    assert keys == sorted([f"{NY}x{NX}", "128x160"]) and rec["movies_used"] == 12
    for g in rec["groups"]:
        f = prj.abs(g["segments"][0]["file"])
        assert os.path.exists(f) and pp.read_gain(f).shape == tuple(g["shape"])


def test_counts_per_movie_measured_not_from_the_dose(tmp_path):
    """The record's counts per frame pixel are the movies' own (counting frames), not dose x apix^2: EMPIAR-10288's
    50 e/A2 at 0.86 A says 37 per pixel, its K2 movies hold 33. Here the dose says 36, the movies hold ~18."""
    prj, imp, mc = _project(tmp_path, [(NY, NX)], n_each=6)
    prj.update_params(mc, dose_total=36.0)
    rec = ge.estimate(prj, prj.job(mc.id), log=lambda *a: None)
    fr = [pp.read_movie(p) for p in prj.movies(imp)["path"]]
    held = float(np.mean([f.sum(0).mean() for f in fr]))
    assert rec["counts_measured"] and rec["counts_per_movie_dose"] == pytest.approx(36.0)
    assert rec["counts_per_movie"] == pytest.approx(held, rel=0.02), (rec["counts_per_movie"], held)
    info = rec["groups"][0]["segments"][0]["info"]
    assert info["counts_per_pixel"] == pytest.approx(6 * held, rel=0.02)


def test_shape_missing_from_the_sample_estimated_when_met(tmp_path):
    prj, imp, mc = _project(tmp_path, [(NY, NX), (128, 160)], n_each=6)
    mv = prj.movies(imp)
    first = [int(i) for i in mv["id"][:6]]                 # the first shape's movies only
    rec = ge.estimate(prj, mc, first, log=lambda *a: None)
    assert [g["key"] for g in rec["groups"]] == [f"{NY}x{NX}"]
    other = prj.movie(int(mv["id"].iloc[-1]))
    fr = pp.read_movie(other["path"])
    g, f, info = ge.movie_gain(prj, mc, other, fr, log=lambda *a: None)
    assert g.shape == (128, 160) and info["gain_group"] == "128x160" and os.path.exists(prj.abs(f))
    rec = ge.read_record(mc)
    assert sorted(x["key"] for x in rec["groups"]) == sorted([f"{NY}x{NX}", "128x160"])


def test_regain_in_a_session_gets_two_gains(tmp_path, monkeypatch):
    prj, imp, mc = _project(tmp_path, [(NY, NX)], regain_at=13, n_each=24)
    prj.update_params(mc, gain_movies=16)                # 16 of 24 read: some movies near the change are not
    mc = prj.job(mc.id)
    rec = ge.estimate(prj, mc, log=lambda *a: None)
    g = rec["groups"][0]
    assert len(g["changes"]) == 1 and len(g["segments"]) == 2, g["changes"]
    order = ge.order_of(prj)
    wrong = []
    for k, m in enumerate(order):                        # every movie to its side - sampled or not
        mv = prj.movie(m)
        seg = ge._segment(rec, g["key"], m, prj, frames=pp.read_movie(mv["path"]))
        if seg["index"] != int(k >= 13):
            wrong.append(k)
    assert wrong == [], wrong
    s, warns = ge.summary(prj, mc)
    assert s["segments"] == 2 and any("changed during the session" in w for w in warns)


def test_live_step_estimates_late_and_remakes_only_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(ge, "LIVE_MIN_MOVIES", 6)
    prj, imp, mc = _project(tmp_path, [(NY, NX)], n_each=24)
    ids = [int(i) for i in prj.movies(imp)["id"]]
    log = lambda *a: None
    assert ge.live_step(prj, mc, ids[:5], log) == (False, [])          # too few yet
    assert ge.read_record(mc) is None
    ready, remake = ge.live_step(prj, mc, ids[:6], log)
    assert ready and remake == [] and ge.read_record(mc)["version"] == 1
    v1 = ge.read_record(mc)["groups"][0]["segments"][0]["file"]
    for m in ids[:6]:                                     # micrographs made with the first estimate
        p = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
        prj.add_micrograph(mc, m, p, 1.0, (NY, NX), meta=dict(gain_file=v1, gain_group=f"{NY}x{NX}"))
    assert ge.live_step(prj, mc, ids[:11], log) == (True, [])          # not doubled: kept as it is
    ready, remake = ge.live_step(prj, mc, ids[:12], log)
    rec = ge.read_record(mc)
    assert ready and rec["version"] == 2 and rec["movies_available"] == 12
    # 6 -> 12 movies of 18 e-/px: the two estimates differ by far more than REMAKE_PCT
    assert sorted(remake) == sorted(ids[:6])
    assert not os.path.exists(prj.abs(v1))                # the earlier estimate's file is gone


def test_motionctf_run_with_estimated_gain(tmp_path, monkeypatch):
    from celeris import pipeline as pl
    prj, imp, mc = _project(tmp_path, [(NY, NX)], n_each=16)
    prj.update_params(mc, gain_movies=8)
    pl.run(prj, [prj.job(mc.id)], log=lambda *a: None)
    s = prj.summary_of(prj.job(mc.id))
    est, fp = s["gain_estimated"], s["fixed_pattern"]
    assert est["movies_used"] == 8 and est["segments"] == 1 and est["residual_pct"] < est["groups"][0]["segments"][0]["pattern_pct"]
    # the check's corrected halves: only the 8 movies the estimate did not read (the others' noise is in the gain);
    # what they measure is what the estimate predicted it leaves (8 movies x 18 e-/px: ~5 % of a 6.8 % pattern)
    assert fp["verdict"] == "estimated" and fp["corrected_pct"] < fp["raw_pct"], fp
    assert 0.6 * est["residual_pct"] < fp["corrected_pct"] < 1.5 * est["residual_pct"], (fp, est)
    assert not any("fixed pattern" in w for w in s.get("warnings") or []), s.get("warnings")
    meta = json.loads(prj.micrographs(mc)["meta"].iloc[0])
    assert meta["gain_file"] == est["groups"][0]["segments"][0]["file"] and meta["gain_group"] == f"{NY}x{NX}"
    assert prj.job(mc.id).params["gain_orientation"] == "estimated"
    from celeris.gaincheck_api import card
    c = card(prj, prj.job(mc.id))
    assert c["estimate"]["groups"][0]["segments"][0]["exists"] and c["check"]["groups"]


def test_motionctf_check_flags_uncorrected_movies(tmp_path):
    from celeris import pipeline as pl
    prj, imp, mc = _project(tmp_path, [(NY, NX)], n_each=8)
    prj.update_params(mc, gain="")
    pl.run(prj, [prj.job(mc.id)], log=lambda *a: None)
    s = prj.summary_of(prj.job(mc.id))
    assert s["fixed_pattern"]["verdict"] == "uncorrected"
    assert any("probably not gain-corrected" in w for w in s["warnings"])
    line = pl.gain_line(s, prj.job(mc.id).params)
    assert line["warn"] and "not gain-corrected" in line["text"]


def test_gain_diff_pct():
    s = sensitivity(8)
    g = (1 / s).astype(np.float32)
    assert ge.gain_diff_pct(g, g) < 1e-6
    assert ge.gain_diff_pct(g, np.ones_like(g)) == pytest.approx(100 * np.std(s / s.mean()), rel=0.2)
    assert ge.gain_diff_pct(g, np.ones_like(g), 2) < ge.gain_diff_pct(g, np.ones_like(g), 1)
    assert math.isfinite(ge.gain_diff_pct(g, g * 1.01))


# ---- sparse counting frames (K2 super-resolution, EMPIAR-10025-like) and a gain with its own counting noise
SY, SX = 384, 448                                       # super-resolution frames; the check at bin 2: 192 x 224


def sparse_check(n, s_phys, sub=0.0, lam=0.05, frames=16, b=2, gain=None, seed=0):
    """A check of n movies of sparse counting frames (lam counts per super-resolution pixel and frame: ~0.8 per movie,
    95 % of the pixels 0 in a frame) on a detector of physical-pixel sensitivity s_phys (SY / 2, SX / 2) with a
    super-resolution sub-pixel pattern: odd rows (1 + sub) x even rows (a K2's quadrant assignment), at bin b."""
    rng = np.random.default_rng(seed)
    s = np.repeat(np.repeat(s_phys, 2, 0), 2, 1) * np.where(np.arange(SY)[:, None] % 2, 1 + sub, 1 - sub)
    dev = gpu.default()
    c = ge.PatternCheck((SY, SX), b, dev, gain is not None)
    g = None if gain is None else torch.as_tensor(gain, dtype=torch.float32, device=dev)
    for m in range(n):
        rate = lam * s * beam(SY, SX) * specimen(m, SY, SX)
        fr = rng.poisson(rate[None].repeat(frames, 0)).astype(np.uint8)
        hot, _, tot = pp.frame_defects(fr, None, dev, want_sum=True)
        c.add(tot, hot, g, m)
    return ge.evaluate(c, lam * frames, "" if gain is None else "/x/gain.mrc")


def test_sparse_flat_detector_reads_no_pattern():
    """At ~1 count per pixel per movie the halves' covariance holds no counting noise: a flat detector reads ~0 at the
    micrographs' pixel (bin 2), also with a 7 % super-resolution sub-pixel pattern (it bins away, as Fourier binning)."""
    flat = np.ones((SY // 2, SX // 2))
    for sub in (0.0, 0.07):
        res = sparse_check(40, flat, sub=sub)
        assert res["verdict"] == "corrected" and res["message"] == "", res
        assert res["raw"]["z"] < ge.MIN_Z and res["raw"]["rms_pct"] < 1.0, res["raw"]
    res = sparse_check(40, flat, sub=0.07, b=1)          # at the super-resolution pixel the sub-pixel pattern is real
    assert 6.0 < res["raw"]["rms_pct"] < 8.0 and res["raw"]["z"] > ge.MIN_Z, res["raw"]


def test_sparse_planted_pattern_found():
    s = np.clip(1 + 0.05 * np.random.default_rng(11).standard_normal((SY // 2, SX // 2)), 0.5, None)
    res = sparse_check(40, s, sub=0.07)
    assert res["verdict"] == "uncorrected" and res["raw"]["z"] > ge.MIN_Z, res["raw"]
    assert 4.3 < res["raw"]["rms_pct"] < 5.7, res["raw"]


def test_right_gain_with_its_own_counting_noise_not_alarmed():
    """EMPIAR-10025's case: the right gain (it describes the movies' pattern) made from few counts carries white noise of
    its own; the corrected movies read more pattern than the raw ones, but the gain is neither wrong nor stale: verdict
    noisy_gain, no warning while that noise is small next to a micrograph's counting noise; a very noisy gain warns."""
    s = sensitivity(12)
    r = np.random.default_rng(13).standard_normal(s.shape)
    res = ge.evaluate(check_of(24, s, gain=((1 / s) * (1 + 0.08 * r)).astype(np.float32)), 24.0, "/x/gain.mrc")
    c = res["corrected"]
    assert res["verdict"] == "noisy_gain" and res["message"] == "", res
    assert c["rms_pct"] > res["raw"]["rms_pct"] and c["match"] > 0.9 and c["left_pct"] < 1.0
    assert 7.0 < c["own_pct"] < 9.0 and c["own_vs_noise"] < ge.NOISY_GAIN
    v, msg = ge.verdict(res["raw"], dict(c, match=None), "/x/gain.mrc")   # (the corrected rms alone: a false alarm)
    assert v in ("residual", "adds") and msg
    res = ge.evaluate(check_of(24, s, gain=np.clip((1 / s) * (1 + 0.25 * r), 0.05, None).astype(np.float32)), 24.0,
                      "/x/gain.mrc")
    assert res["verdict"] == "noisy_gain" and "counting noise" in res["message"], res
    flipped = np.ascontiguousarray((1 / s)[::-1]).astype(np.float32)   # the right gain upside down: not the movies'
    res = ge.evaluate(check_of(24, s, gain=flipped), 24.0, "/x/gain.mrc")
    assert res["verdict"] == "adds" and res["corrected"]["match"] < ge.MATCH_MIN, res


def test_noisy_gain_short_window_and_corrected_movies():
    """A short window (6 movies, a weak 3 % detector pattern: raw z ~8) still reads the right noisy gain as such; movies
    gain-corrected already (no pattern of their own) with the gain applied again still read "adds"."""
    s = sensitivity(21, pix=0.03, col=0.0, row=0.0)
    g = ((1 / s) * (1 + 0.08 * np.random.default_rng(22).standard_normal(s.shape))).astype(np.float32)
    res = ge.evaluate(check_of(6, s, gain=g), 24.0, "/x/gain.mrc")
    assert res["raw"]["z"] < ge.MIN_Z and res["verdict"] == "noisy_gain" and res["message"] == "", res
    res = ge.evaluate(check_of(12, np.ones((NY, NX)), gain=(1 / sensitivity(4)).astype(np.float32)), 24.0, "/x/gain.mrc")
    assert res["verdict"] == "adds" and res["message"], res


def test_estimate_reports_progress_for_the_run_strip(tmp_path, monkeypatch):
    """The job page's run strip shows the gain estimate (movies read k of n, then the fit), not a silent wait."""
    import json
    from celeris import progress
    prj, imp, mc = _project(tmp_path, [(NY, NX)], n_each=6)
    seen, orig = [], progress._write

    def write(force=False):
        orig(True)
        with open(progress._path, encoding="utf-8") as f:
            seen.append(json.load(f))
    monkeypatch.setattr(progress, "_write", write)
    progress.begin(str(tmp_path / "progress.json"))
    try:
        progress.stages([("gain_read", "Gain: reading movies"), ("gain_fit", "Gain: fitting"),
                         ("movies", "Micrographs")])
        progress.stage("gain_read")
        ge.estimate(prj, mc, log=lambda *a: None)
    finally:
        progress.end()
    loops = [(d["stage"], d["loop"]["label"], d["loop"]["it"], d["loop"]["n"]) for d in seen if d.get("loop")]
    assert ("gain_read", "movies read for the gain", 6, 6) in loops
    fits = [(it, n) for st, lab, it, n in loops if lab == "fitting the gain" and st == "gain_fit"]
    assert fits and fits[-1] == (3, 3) and any(it == 1 for it, n in fits)    # change points, the gain, its file
    assert all(st == "gain_read" for st, lab, it, n in loops if lab.startswith("movies read"))


def test_estimate_beats_while_a_stage_without_a_loop_runs(tmp_path, monkeypatch):
    """A long fit (no loop of its own) logs a "[gain] still ..." line and rewrites progress.json
    every beat, so neither the run log nor the run strip's timer goes quiet; the stage moves on to the fit."""
    import json
    import time
    from celeris import progress
    prj, imp, mc = _project(tmp_path, [(NY, NX)], n_each=6)
    monkeypatch.setattr(progress, "LOG_BEAT_S", 0.05)
    real = ge.segment_gain

    def slow(*a, **k):
        time.sleep(0.4)
        return real(*a, **k)
    monkeypatch.setattr(ge, "segment_gain", slow)
    stamps, lines = [], []
    orig = progress._write

    def write(force=False):
        orig(force)
        if progress._path and os.path.exists(progress._path):
            with open(progress._path, encoding="utf-8") as f:
                d = json.load(f)
            stamps.append((d["stage"], d["t"]))
    monkeypatch.setattr(progress, "_write", write)
    progress.begin(str(tmp_path / "progress.json"))
    try:
        progress.stages([("gain_read", "Read"), ("gain_fit", "Fit"), ("movies", "Micrographs")])
        progress.stage("gain_read")
        ge.estimate(prj, mc, log=lines.append)
    finally:
        progress.end()
    assert sum("still making the gain" in x for x in lines) >= 3
    fit_t = sorted({t for st, t in stamps if st == "gain_fit"})
    assert len(fit_t) >= 4, fit_t                                  # progress.json refreshed inside the long stage


def test_estimate_holds_at_most_its_read_workers_and_gives_the_same_gain(tmp_path, monkeypatch):
    """The gain estimate decodes at most read_workers movies at once, the one in use counted (two read
    ahead while the caller holds one would be ~4 decoded movies - 5.3 GB on K2 TIFFs, killed in a 10 GB memory limit);
    one at a time (an out-of-memory retry, little memory) gives the same gain map."""
    import threading
    import weakref
    live, peak, lock = [0], [0], threading.Lock()
    real = ge._read_host

    def gone():
        with lock:
            live[0] -= 1

    def counted(path, params):                                # a decoded movie counted while anything refers to it
        fr = real(path, params)
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        weakref.finalize(fr, gone)
        return fr
    monkeypatch.setattr(ge, "_read_host", counted)
    maps = {}
    for w in (2, 1):
        (tmp_path / f"w{w}").mkdir()
        prj, imp, mc = _project(tmp_path / f"w{w}", [(NY, NX)], n_each=8)
        monkeypatch.setattr(ge, "read_workers", lambda params, w=w: w)
        peak[0] = live[0] = 0
        rec = ge.estimate(prj, mc, log=lambda *a: None)
        assert peak[0] <= w, (w, peak[0])
        maps[w] = pp.read_gain(prj.abs(rec["groups"][0]["segments"][0]["file"]))
    assert np.allclose(maps[1], maps[2], rtol=1e-6, atol=1e-6)


def test_tiff_header_key_reads_only_the_first_page(tmp_path, monkeypatch):
    """The frame shape of a TIFF movie comes from its first page: the page count walks every page's header (12 s a K2
    movie on a network disk, 4 min for a 20-movie sample)."""
    import tifffile
    p = str(tmp_path / "m.tif")
    tifffile.imwrite(p, np.zeros((5, 16, 24), np.uint8))
    seen = []
    real = tifffile.TiffPages.__len__
    monkeypatch.setattr(tifffile.TiffPages, "__len__", lambda self: seen.append(1) or real(self))
    assert ge._header_key(p, {}) == "16x24" and not seen
