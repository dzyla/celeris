# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The detector's fixed pattern in the movies themselves: a check in every MotionCtf run, and a gain reference
estimated from the movies (MotionCtf `gain` = "estimate").

A detector pixel's sensitivity is the same in every frame of every movie, so after summing many movies the per-pixel
mean holds that fixed pattern on top of counting noise; the specimen (different in every movie) and the illumination
(smooth) do not reproduce at the pixel level. Every statistic here is a relative deviation from a smooth background
(`rel_dev`: the per-pixel sum over a box mean of its neighbourhood, defect pixels left out), measured on two halves of
the movies (interleaved): the covariance of the two halves' deviations is the variance of the fixed pattern - counting
noise is independent between the halves and drops out, whatever the detector's noise model (Poisson, sub-Poisson
counting, integrating, data rescaled by the camera software). `pattern_rms` = sqrt(cov), relative to the mean.

Check (`PatternCheck`, every MotionCtf run, nearly free: the raw frame sum motion correction makes anyway, block-binned
to the micrographs' pixel size, added in float64 in host memory; windows of CHECK_WINDOW movies, evaluated at CHECK_MIN,
then at doublings and at the end of each window / run): the pattern of the frames as read (`raw`) and, with a gain,
of the frames times the gain (`corrected`). Verdicts (`verdict`): "corrected" (nothing to do), "uncorrected" (no gain
given, the movies carry a fixed pattern: probably not gain-corrected), "residual" (the given gain leaves a pattern:
stale or wrong gain), "adds" (the gain makes the pattern stronger than without it: wrong orientation, another
detector's gain, or movies corrected already), "noisy_gain" (the gain describes the movies' pattern, the rest is the
gain's own - its counting noise), "estimated" (a gain estimated here: residual vs its expected precision). A given
gain is compared with the movies' pattern itself (`gain_terms`: the share of it the gain describes, the part it
leaves, the gain's own part): the corrected rms alone mixes a wrong gain with a right one made from few counts
(EMPIAR-10025's gain file, 2.1 % as read, 4.2 % with it: its own white noise). Measured at the micrographs' pixel
size (block sums of round(bin) x round(bin) frame pixels): a super-resolution sub-pixel pattern a physical-pixel gain
cannot remove is binned away there, as Fourier binning does.

Estimate (`estimate`): movies sampled evenly over the session in acquisition order (file-name time stamp, else file
time, else import order), GAIN_MOVIES (job setting `gain_movies`), or all. Grouped by frame shape (acquisition mode: super-resolution / binning / EER upsampling give other shapes; the
job's EER grouping applies to all). Per group the raw frame sums go into GAIN_CHUNKS time-ordered chunks; change points
(a re-gain or a detector change mid-session) from the chunks' patterns (`change_points`: disattenuated correlation of
the deviations across a boundary vs within its sides, jackknifed over strips), the boundary placed movie by movie
(`_refine_boundary`: each movie's binned deviation map projected on the difference of the two sides' patterns); one
gain per segment. Per segment the sensitivity s = 1 + deviation (from a box mean that leaves out the detector's lines:
`background`), split into column means, row means and the pixel rest, each shrunk by its own reproducibility between
the two halves (w = cov / (cov + noise), the posterior mean under a Gaussian pattern: an estimate from few movies is
never worse than none in expectation; the lines left out of the box mean unshrunk); gain = 1 / s scaled to mean 1,
defects (pixels with no counts, the movies' hot / dead pixels - preprocess.frame_defects' rules - and
preprocess.gain_defects' outliers of the estimate) set to 0, which motion correction replaces. Written as MRC in the
job's data folder in the movies' own row order (flip_y not applied), so another job can take the file as its gain.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time

import numpy as np
import torch

from . import flocks as fcntl
from . import gpu, pathmap

ESTIMATE = "estimate"           # MotionSettings.gain: estimate the gain from the movies
OFF = "none"                    # MotionSettings.gain: no gain at all (a quick run) - none applied, no orientation search,
                                # no fixed-pattern check, no gain defect report; motion, dose weighting and CTF as usual


def gain_off(value) -> bool:
    """A MotionCtf gain setting that turns the gain off: exactly "none" (a job made before it with "None" or " none"
    named a file, and reads it as before). Readers of the job's movies apply no gain."""
    return value == OFF

# ------------------------------------------------------------------------------------------------ the statistics
SMOOTH_PX = 33                  # rel_dev: the background is the mean of a SMOOTH_PX x SMOOTH_PX box (micrograph pixels for
                                # the check, frame pixels for the estimate's GAIN_SMOOTH_PX) - illumination and ice vary
                                # over hundreds of pixels; the pattern the estimate keeps is the part finer than this
GAIN_SMOOTH_PX = 129            # the estimate's background box (frame pixels): coarser structure of the detector (read-out
                                # sections, the sensor's edges) stays in the gain, the beam's profile does not
LINE_SD = 6.0                   # the estimate's background (`background`): a column / row whose mean deviation stands out
                                # from its neighbours' by more than this many robust sd (and at least LINE_FLOOR: a frame
                                # without noise has a robust sd of 0), and a pixel this far out, is left out of the box mean;
                                # it stays in the estimate, a column / row unshrunk (segment_gain). Leaving a few too many
                                # out costs nothing: the mean of the rest is the same background
LINE_FLOOR = 1e-6
LINE_WIN = 17                   # ... its neighbours: the median of this many columns (rows) of its own parity around it
                                # (every other one, over 2 LINE_WIN - 1), the window moved inward at the frame's edges - a
                                # run of up to LINE_WIN - 1 adjacent lines stands out, at an edge too (not 9 lines of one
                                # parity two apart: they hold that parity's median); a smooth profile (the
                                # beam, the sensor's edges, the band a line leaves in a first pass) does not; a
                                # super-resolution sensor's alternate columns each meet their own parity (with both
                                # parities in the window a line on the brighter one moved its neighbours' median to the
                                # other's: 16 good columns left the background, a -0.46 % band)
BG_MIN_SHARE = 0.25             # rel_dev with a background: a box whose background holds less than this share of its good
                                # pixels takes the mean of all of them (a frame made of lines: as without the exclusion)
BORDER_PX = 16                  # pixels at the frame's edge left out of every statistic
CLIP_SD = 8.0                   # deviations beyond this many robust sd are clipped (a pixel the defect rules missed)
STRIPS = 16                     # jackknife over horizontal strips (noise of neighbouring pixels may correlate)
CHECK_MIN = 6                   # movies before the check says anything
CHECK_WINDOW = 200              # the check's window: evaluated and started again every this many movies (a long or live
                                # session is checked all along, and the accumulators stay small)
MIN_Z = 10.0                    # a pattern counts only this many jackknife standard errors above 0
UNCORRECTED_PCT = 4.0           # no gain given, pattern rms at least this (% of the mean, at the micrographs' pixel
                                # size): "probably not gain-corrected". Measured (64 movies or all): RELION's beta-gal
                                # tutorial movies (K2 counting) 6.7 % as read, 1.95 % with their gain; EMPIAR-10025
                                # (K2 super-resolution, bin 2) 2.1 % as read, 4.2 % with its gain (8.1 / 8.3 % at the
                                # super-resolution pixel: the sub-pixel pattern Fourier binning removes; the excess
                                # with the gain is the gain's own noise: NOISY_GAIN); four of our
                                # K3 sessions saved by EPU without a gain applied here 2.0 - 3.1 % (one with its own
                                # EPU gain file 2.1 -> 2.0 %: a pattern that gain does not describe). Missed: EMPIAR-10288
                                # (K2 counting, raw) 3.57 % reads "corrected"; kept at 4 (corrected K3 sessions reach 3.1 %),
                                # and that gain moved maps at fixed poses little (no gain 3.860 A, estimated 3.848 A, mean
                                # FSC 3.81-4.76 A 0.380 / 0.386) where the beta-gal tutorial's 6.7 % cost 0.43 A
RESIDUAL_PCT = 3.0              # a gain given (or estimated) leaves at least this: "residual" (matching gains left
                                # 1.95 % and 2.0 % above)
ADDS_FACTOR = 1.25              # ... and above this x the raw pattern: the gain "adds" pattern
MATCH_MIN = 0.3                 # gain_terms: a gain describing less than this share of the movies' own pattern is
                                # unrelated to it ("adds"); the right gain of EMPIAR-10025 (K2 super-resolution, bin 2)
                                # 0.64 (0.93 at the super-resolution pixel), mirrored in x 0.03, turned by 180 deg -0.005;
                                # beta-gal tutorial's gain 0.94, turned -0.002; EMPIAR-10288's deposited CountRef 0.23 - 0.25
                                # ("residual", rightly: on held-out movies 3.75 -> 3.65 % rms with it, 1.17 % with an estimate
                                # from 200 movies; maps at fixed poses mean FSC 0.381 vs 0.386)
MATCH_Z = 3.0                   # ... measured when the raw pattern has at least this jackknife z (real frames of
                                # millions of pixels: z 40 - 130 with 20 movies)
NOISY_GAIN = 0.25               # ... a gain that describes the pattern but carries its own (gain_terms own_pct, mostly
                                # the reference's own counting noise): "noisy_gain", a warning only when it adds at
                                # least this share to each micrograph's noise variance. EMPIAR-10025's gain file: own
                                # 4.2 % rms at bin 2 (8.4 % at the super-resolution pixel: white noise), 0.11 of a
                                # movie's variance; the gain file, no gain and a gain estimated from the movies gave the
                                # same maps (Reconstruct at fixed poses 3.90 / 3.91 / 3.92 A, 20 movies)
REPORT = "fixed_pattern.json"   # data/jNNN_fixed_pattern.json: the check's windows per frame shape


def block_sum(x: torch.Tensor, b: int) -> torch.Tensor:
    """Sum of b x b blocks (the frame cropped to whole blocks); b = 1: x itself."""
    if b <= 1:
        return x
    ny, nx = x.shape[0] // b * b, x.shape[1] // b * b
    return x[:ny, :nx].reshape(ny // b, b, nx // b, b).sum((1, 3))


def block_any(m: torch.Tensor, b: int) -> torch.Tensor:
    if b <= 1:
        return m
    ny, nx = m.shape[0] // b * b, m.shape[1] // b * b
    return m[:ny, :nx].reshape(ny // b, b, nx // b, b).any(3).any(1)


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    """Sum over the (2r + 1) x (2r + 1) box around each pixel, clipped at the edges (integral image, float64)."""
    H, W = x.shape
    dev = x.device
    c = torch.zeros(H + 1, W, dtype=torch.float64, device=dev)
    c[1:] = x.to(torch.float64).cumsum(0)
    i = torch.arange(H, device=dev)
    y = c[(i + r + 1).clamp(max=H)] - c[(i - r).clamp(min=0)]
    del c
    c = torch.zeros(H, W + 1, dtype=torch.float64, device=dev)
    c[:, 1:] = y.cumsum(1)
    del y
    j = torch.arange(W, device=dev)
    return c[:, (j + r + 1).clamp(max=W)] - c[:, (j - r).clamp(min=0)]


def rel_dev(S: torch.Tensor, good: torch.Tensor, win: int = SMOOTH_PX, bg: torch.Tensor | None = None) -> torch.Tensor:
    """S / (its mean over the win x win box of good pixels) - 1 on good pixels, 0 elsewhere (float64). bg: the pixels
    the mean is taken over (of the good ones; default all good) - a box where they hold less than BG_MIN_SHARE of
    its good pixels takes the mean of all good pixels."""
    S = S.to(torch.float64)
    good = good & torch.isfinite(S)
    S = torch.where(good, S, torch.zeros_like(S))         # (a NaN times 0 is NaN: it would spread through the sums)
    w = good.to(torch.float64)
    r = win // 2
    if bg is None:
        m = _box(S * w, r) / _box(w, r).clamp_min(1.0)
    else:
        wb = (bg & good).to(torch.float64)
        nb = _box(wb, r)
        m = _box(S * wb, r) / nb.clamp_min(1.0)
        del wb
        nb /= _box(w, r).clamp_min(1.0)                   # (the background's share of the box's good pixels)
        thin = nb < BG_MIN_SHARE
        del nb
        if bool(thin.any()):
            m = torch.where(thin, _box(S * w, r) / _box(w, r).clamp_min(1.0), m)
        del thin
    ok = good & (m > 0)
    return torch.where(ok, S / torch.where(ok, m, torch.ones_like(m)) - 1.0, torch.zeros_like(m))


def _stands_out(v: torch.Tensor, keep: torch.Tensor, k: float) -> torch.Tensor:
    """The entries of a profile v (columns or rows) that differ from the median of the LINE_WIN entries of their own
    parity around them (near the ends the window moved inward) by more than k robust sd of that difference over the
    entries in keep (and more than LINE_FLOOR)."""
    n, h = v.numel(), LINE_WIN // 2
    if n < 4 * h + 2 or int(keep.sum()) < 8:
        return torch.zeros(n, dtype=torch.bool, device=v.device)
    j = torch.arange(n, device=v.device)
    top = n - 1 - 4 * h                                   # (the last start of a window; starts keep j's parity)
    s0 = torch.where(j - 2 * h < 0, j % 2, j - 2 * h)
    s0 = torch.where(s0 > top, top - (top - j) % 2, s0)
    x = v - v[s0[:, None] + 2 * torch.arange(2 * h + 1, device=v.device)].median(1).values
    xs = x[keep]
    med = xs.median()
    sd = float(1.4826 * (xs - med).abs().median())
    return (x - med).abs() > max(k * sd, LINE_FLOOR)


def background(S: torch.Tensor, good: torch.Tensor, win: int = GAIN_SMOOTH_PX, k: float = LINE_SD, lines: bool = False):
    """The good pixels the estimate's background mean may take (rel_dev bg): not in a column or row that stands out
    from its neighbours (_stands_out on the column / row means of a first rel_dev pass, _components), not an outlier
    of the pixel rest. A line in the box mean moves the background of every pixel within win // 2 of it: EMPIAR-13097's
    Falcon columns 2619 - 2622 (+43 / -78 / -71 / +42 % in a first pass over two movies' frame sum) lowered the 129 px
    mean by 0.6 %, and the estimate corrected the 129 columns around them 0.6 % too low (two movies: -0.61 % in the
    gain x the frame sum, -0.03 % in the frame sum alone; ~0.8 % from 200 movies; with the lines left out -0.03 %).
    The lines themselves stay in the estimate. lines=True: (mask, the columns left out, the rows left out)."""
    d = rel_dev(S, good, win)
    c, r, e = _components(d, good)
    del d
    keep = good & interior(good.shape, dev=good.device)
    cols, rows = _stands_out(c, keep.any(0), k), _stands_out(r, keep.any(1), k)
    bg = good & ~cols[None, :] & ~rows[:, None]
    v = e[keep]
    if v.numel():
        v = v[gpu.sample(v.numel(), 1_000_000, 0, v.device)]
        med = v.median()
        sd = float(1.4826 * (v - med).abs().median())
        bg &= (e - med).abs() <= max(k * sd, LINE_FLOOR)
    return (bg, cols, rows) if lines else bg


def interior(shape, border: int = BORDER_PX, dev=None) -> torch.Tensor:
    m = torch.zeros(shape, dtype=torch.bool, device=dev)
    if shape[0] > 2 * border and shape[1] > 2 * border:
        m[border:-border, border:-border] = True
    return m


def _robust_sd(v: torch.Tensor) -> float:
    if not v.numel():
        return 0.0
    s = v[gpu.randint(0, v.numel(), (min(v.numel(), 1_000_000),), 0, v.device)]
    return float(1.4826 * (s - s.median()).abs().median())


def pair_stats(dA: torch.Tensor, dB: torch.Tensor, keep: torch.Tensor) -> dict:
    """Covariance, variances and correlation of two deviation maps on the kept pixels (clipped at CLIP_SD robust sd),
    with the covariance's jackknife standard error over STRIPS horizontal strips."""
    H = keep.shape[0]
    rows = torch.arange(H, device=keep.device)[:, None].expand_as(keep)
    strip = (rows * STRIPS // H)[keep]
    a, b = dA[keep], dB[keep]
    for v in (a, b):
        s = _robust_sd(v)
        if s > 0:
            v.clamp_(-CLIP_SD * s, CLIP_SD * s)
    n = torch.bincount(strip, minlength=STRIPS).to(torch.float64)
    sums = [torch.bincount(strip, weights=w, minlength=STRIPS) for w in (a, b, a * b, a * a, b * b)]
    del a, b, strip

    def stats(m):                                   # strips m (bool over STRIPS) -> cov, vA, vB
        N = float(n[m].sum())
        sa, sb, sab, saa, sbb = (float(s[m].sum()) for s in sums)
        ma, mb = sa / N, sb / N
        return sab / N - ma * mb, saa / N - ma * ma, sbb / N - mb * mb

    allm = torch.ones(STRIPS, dtype=torch.bool, device=n.device) & (n > 0)
    cov, va, vb = stats(allm)
    k = int(allm.sum())
    jk = []
    for i in range(STRIPS):
        if n[i] > 0:
            m = allm.clone()
            m[i] = False
            jk.append(stats(m)[0])
    jk = np.asarray(jk)
    se = float(math.sqrt((k - 1) / k * ((jk - jk.mean()) ** 2).sum())) if k > 1 else float("inf")
    r = cov / math.sqrt(va * vb) if va > 0 and vb > 0 else 0.0
    return dict(cov=cov, var_a=va, var_b=vb, r=r, se=se, z=cov / se if se > 0 else 0.0, pixels=int(n.sum()))


def pattern_stats(A: torch.Tensor, B: torch.Tensor, good: torch.Tensor, counts_a: float | None = None,
                  counts_b: float | None = None, win: int = SMOOTH_PX) -> dict:
    """The fixed pattern of two independent sums A, B of the same detector (each a per-pixel sum over its movies):
    rms_pct = 100 sqrt(cov(dev A, dev B)), the halves' correlation r and its z; noise_pct = the rms of one half's own
    (non-reproducing) part; counts_a / counts_b: the electrons per pixel each half holds (from the dose) - with them
    the noise in units of counting noise (noise_vs_poisson: ~1 for Poisson counts, < 1 for counting detectors with
    coincidence loss, any value for rescaled data)."""
    keep = good & interior(good.shape, dev=good.device)
    dA, dB = rel_dev(A, good, win), rel_dev(B, good, win)
    st = pair_stats(dA, dB, keep)
    del dA, dB
    cov = st["cov"]
    out = dict(rms_pct=round(100 * math.sqrt(max(cov, 0.0)), 4), r=round(st["r"], 5), z=round(st["z"], 1),
               noise_pct=round(100 * math.sqrt(max(0.5 * (st["var_a"] + st["var_b"]) - cov, 0.0)), 4),
               pixels=st["pixels"])
    if counts_a and counts_b and counts_a > 0 and counts_b > 0:
        exp = 0.5 * (1 / counts_a + 1 / counts_b)
        out["poisson_pct"] = round(100 * math.sqrt(exp), 4)
        out["noise_vs_poisson"] = round(max(0.5 * (st["var_a"] + st["var_b"]) - cov, 0.0) / exp, 3)
        out["counts_per_pixel"] = round(counts_a + counts_b, 1)
    return out


def gain_terms(A: torch.Tensor, B: torch.Tensor, G: torch.Tensor, good: torch.Tensor, raw: dict, n_half,
               win: int = SMOOTH_PX) -> dict:
    """How a given gain relates to the movies' own pattern, from the raw halves A, B and the gain's block sums G (all
    at the check's pixel). With p the movies' pattern (cov of the halves' deviations) and dG the gain's deviation from
    its smooth background, a matching gain has dG = -p (it is the reciprocal of the sensitivity); in general
    dG = -(a p + e), e the gain's own part, uncorrelated with the movies'. match a = -cov(dG, dRaw) / p^2 (1: the gain
    describes the movies' whole pattern, ~0: an unrelated gain - another detector, a wrong orientation -, < 0: the
    inverse); left_pct = |1 - a| p, the movies' pattern the gain leaves; own_pct = rms e = sqrt(var dG - a^2 p^2), the
    gain's own pattern the movies do not have: the counting noise of the reference itself (a white e that halves at
    twice the bin, as EMPIAR-10025's) or a pattern of another time. Counting noise drops out of every term (the
    gain is fixed; the halves' noise is independent of it and of each other). own_vs_noise = e^2 / (one movie's own
    per-pixel variance, from the halves' non-reproducing part): what the gain's own pattern adds to each micrograph's
    noise, noise-model free. The terms need a measurable raw pattern (z >= MATCH_Z, not MIN_Z: a short tail window of
    a weak detector's movies would otherwise fall back to the corrected rms alone, and a right but noisy gain read
    "adds"); without one only gain_pct."""
    ok = good & (G > 0)
    keep = ok & interior(ok.shape, dev=ok.device)
    dG = rel_dev(G, ok, win)
    out = dict(gain_pct=round(100 * math.sqrt(max(pair_stats(dG, dG, keep)["cov"], 0.0)), 4))
    if float((raw or {}).get("z") or 0) < MATCH_Z:
        return out
    dA, dB = rel_dev(A, ok, win), rel_dev(B, ok, win)
    st = pair_stats(dA, dB, keep)
    p2 = st["cov"]
    if p2 <= 0:
        return out
    cg = -0.5 * (pair_stats(dG, dA, keep)["cov"] + pair_stats(dG, dB, keep)["cov"])
    vg = pair_stats(dG, dG, keep)["cov"]
    del dA, dB, dG
    a = cg / p2
    own2 = max(vg - cg * cg / p2, 0.0)
    nh = 2.0 / (1.0 / max(n_half[0], 1) + 1.0 / max(n_half[1], 1))       # (movies per half, harmonic mean)
    per_movie = max(0.5 * (st["var_a"] + st["var_b"]) - p2, 0.0) * nh
    out.update(match=round(a, 4), left_pct=round(100 * abs(1 - a) * math.sqrt(p2), 4),
               own_pct=round(100 * math.sqrt(own2), 4),
               own_vs_noise=round(own2 / per_movie, 4) if per_movie > 0 else None)
    return out


def significant(st: dict | None) -> bool:
    return bool(st) and float(st.get("z") or 0) >= MIN_Z


def verdict(raw: dict | None, corrected: dict | None, gain: str, expected_pct: float | None = None) -> tuple[str, str]:
    """(verdict, a sentence) from the raw and the gain-corrected pattern (pattern_stats; corrected None without a
    gain). gain: "" / a file / ESTIMATE; expected_pct: an estimated gain's own expected residual (its precision).
    A given gain whose record holds gain_terms is judged by them: "adds" (it does not describe the
    movies' pattern and makes it stronger), "residual" (it leaves the movies' own pattern), "noisy_gain" (it describes
    it, the rest is the gain's own pattern - a warning only when that adds NOISY_GAIN of a micrograph's noise); older
    records by the corrected rms alone (EMPIAR-10025's right gain read "adds" there)."""
    if raw is None:
        return "unknown", ""
    rr = float(raw["rms_pct"])
    if not gain:
        if significant(raw) and rr >= UNCORRECTED_PCT:
            return "uncorrected", (
                f"no gain reference was given, but the movies carry a fixed detector pattern ({rr:.2g} % rms per pixel, "
                f"reproduced between two halves of the movies: r {raw['r']:.2g}): they are probably not gain-corrected. "
                f"Give their gain reference, or set the gain to estimate (from the movies)")
        return "corrected", ""
    if corrected is None:             # (an estimate from all the movies there are: none independent of it)
        return ("estimated" if gain == ESTIMATE else "unknown"), ""
    cr = float(corrected["rms_pct"])
    if gain == ESTIMATE:              # (a warning only when it leaves clearly more than its precision says)
        limit = 0.5 * rr if expected_pct is None else max(0.5 * rr, 1.5 * float(expected_pct) + 1.0)
        if significant(corrected) and cr >= RESIDUAL_PCT and cr > limit:
            return "estimated", (f"the estimated gain leaves a fixed pattern of {cr:.2g} % rms (without it {rr:.2g} %"
                                 + (f", expected from its precision {float(expected_pct):.2g} %" if expected_pct else "")
                                 + "): the detector may have changed in a way the estimate did not follow - check the "
                                   "gain card")
        return "estimated", ""
    a = corrected.get("match")
    if a is not None and significant(corrected) and cr >= RESIDUAL_PCT:     # (the gain's terms: gain_terms)
        a, left, own = float(a), float(corrected.get("left_pct") or 0), float(corrected.get("own_pct") or 0)
        ratio = corrected.get("own_vs_noise")
        if a < MATCH_MIN and cr >= ADDS_FACTOR * rr:
            return "adds", (f"the gain reference makes the movies' fixed pattern stronger ({cr:.2g} % rms per pixel with "
                            f"it, {rr:.2g} % without) and does not describe the movies' own pattern (it matches "
                            f"{max(0.0, 100 * a):.0f} % of it): it is in the wrong orientation, another detector's gain, or the "
                            f"movies are gain-corrected already - check the gain, or leave it out")
        if a < MATCH_MIN or left >= RESIDUAL_PCT:
            return "residual", (f"the gain reference leaves {left:.2g} % rms of the movies' fixed pattern (it describes "
                                f"{max(0.0, 100 * a):.0f} % of their {rr:.2g} %; {cr:.2g} % with the gain): a stale gain (another "
                                f"session) or the wrong one. A MotionCtf job with gain estimate and this gain as "
                                f"gain_base estimates a correction from the movies (the gain card)")
        if ratio is not None and float(ratio) >= NOISY_GAIN:
            return "noisy_gain", (f"the gain reference describes the movies' fixed pattern ({max(0.0, 100 * a):.0f} % of it) but "
                                  f"carries {own:.2g} % rms of its own that the movies do not have (its own counting "
                                  f"noise, or a pattern of another time): it adds {100 * float(ratio):.0f} % to each "
                                  f"micrograph's noise variance. A gain estimated from the movies (gain estimate, "
                                  f"with this gain as gain_base) does not carry it")
        return "noisy_gain", ""
    if significant(corrected) and cr >= max(RESIDUAL_PCT, ADDS_FACTOR * rr):
        return "adds", (f"the gain reference makes the movies' fixed pattern stronger ({cr:.2g} % rms per pixel with it, "
                        f"{rr:.2g} % without): it is in the wrong orientation, another detector's gain, or the movies are "
                        f"gain-corrected already - check the gain, or leave it out")
    if significant(corrected) and cr >= RESIDUAL_PCT:
        return "residual", (f"the gain reference leaves a residual fixed pattern ({cr:.2g} % rms per pixel; without it "
                            f"{rr:.2g} %): a stale gain (another session) or the wrong one. A MotionCtf job with gain "
                            f"estimate and this gain as gain_base estimates a correction from the movies (the gain card)")
    return "corrected", ""


# ------------------------------------------------------------------------------------- the check in every run
FLUSH_EVERY = 16                 # PatternCheck: float32 partial sums on the GPU folded into the float64 host sums this often


class PatternCheck:
    """Per-pixel sums of the raw frame sums (and frames x gain) of the movies of one frame shape, in two interleaved
    halves, block-binned by b, in float64 in host memory; between folds, float32 partial sums of at most FLUSH_EVERY
    movies on the frames' device (integer counts are exact there; a host float64 add of 14 Mpx took ~90 ms a movie,
    the GPU add ~2 ms); the union of the movies' defect pixels. One lock per check: a fold for an evaluation made by
    another GPU worker never meets an add."""

    def __init__(self, shape, b: int, dev=None, with_gain: bool = False):
        ny, nx = shape[0] // b, shape[1] // b
        self.b, self.n, self.nc = b, [0, 0], [0, 0]
        z = lambda: torch.zeros((ny, nx), dtype=torch.float64)
        self.R = [z(), z()]
        self.C = [z(), z()] if with_gain else None
        self.G = z() if with_gain else None   # the gain's block sums, summed over the movies in C (gain_terms)
        self.bad = torch.zeros((ny, nx), dtype=torch.bool)
        self.ids: list = []
        self._g = None                   # (R0, R1, C0, C1, bad, G) partial sums on the device
        self._since = 0
        self.lock = threading.Lock()

    def add(self, tot: torch.Tensor, hot: torch.Tensor, gain: torch.Tensor | None, movie_id=None,
            independent: bool = True):
        """independent False: a movie the gain was estimated from - in the raw sums only (its own counting noise is
        partly in the gain: the two corrected halves would anti-correlate)."""
        with self.lock:
            if self._g is None:
                z = torch.zeros(self.R[0].shape, dtype=torch.float32, device=tot.device)
                self._g = [z, z.clone(), z.clone(), z.clone(), torch.zeros(z.shape, dtype=torch.bool, device=tot.device),
                           z.clone()]
            k = (self.n[0] + self.n[1]) % 2
            t = tot.to(torch.float32)
            self._g[k] += block_sum(t, self.b)
            if self.C is not None and gain is not None and independent:
                kc = (self.nc[0] + self.nc[1]) % 2
                gt = gain.to(t.device, torch.float32)
                self._g[2 + kc] += block_sum(t * gt, self.b)
                self._g[5] += block_sum(gt, self.b)
                self.nc[kc] += 1
            self._g[4] |= block_any(hot | ~torch.isfinite(tot), self.b)
            self.n[k] += 1
            self._since += 1
            if movie_id is not None:
                self.ids.append(int(movie_id))
            if self._since >= FLUSH_EVERY:
                self._fold()

    def _fold(self):
        if self._g is None or not self._since:
            return
        h = [x.cpu() for x in self._g]
        for k in (0, 1):
            self.R[k] += h[k]
            if self.C is not None:
                self.C[k] += h[2 + k]
        if self.G is not None:
            self.G += h[5]
        self.bad |= h[4]
        for x in self._g:
            x.zero_()
        self._since = 0

    def flush(self):
        """Partial sums into the host sums, and the device's memory given back (an evaluation, the end of a window)."""
        with self.lock:
            self._fold()
            self._g = None

    @property
    def movies(self) -> int:
        return self.n[0] + self.n[1]


def merge(checks: list[PatternCheck]) -> PatternCheck:
    """Several GPU workers' checks of one job and shape as one."""
    for c in checks:
        c.flush()
    if len(checks) == 1:
        return checks[0]
    c0 = checks[0]
    out = PatternCheck((c0.bad.shape[0] * c0.b, c0.bad.shape[1] * c0.b), c0.b, None, c0.C is not None)
    for c in checks:
        for k in (0, 1):
            out.R[k] += c.R[k]
            if out.C is not None and c.C is not None:
                out.C[k] += c.C[k]
            out.n[k] += c.n[k]
            out.nc[k] += c.nc[k]
        if out.G is not None and c.G is not None:
            out.G += c.G
        out.bad |= c.bad
        out.ids += c.ids
    return out


def evaluate(c: PatternCheck, counts_per_movie: float | None, gain: str, dev=None) -> dict:
    """The check's numbers and verdict for what c holds (computed on dev, default the GPU): raw / corrected
    pattern_stats, verdict, message."""
    dev = gpu.exact_device(dev or gpu.default())         # (float64 statistics: the CPU on MPS)
    c.flush()
    R = [x.to(dev) for x in c.R]
    good = ~c.bad.to(dev)
    for x in R:
        good &= x > 0
    ca = cb = None
    if counts_per_movie:
        ca, cb = counts_per_movie * c.n[0] * c.b ** 2, counts_per_movie * c.n[1] * c.b ** 2
    raw = pattern_stats(R[0], R[1], good, ca, cb)
    del R
    cor = None
    if c.C is not None and min(c.nc) >= CHECK_MIN // 2:     # (movies independent of the gain: CHECK_MIN of them)
        C = [x.to(dev) for x in c.C]
        cc = [counts_per_movie * c.nc[k] * c.b ** 2 if counts_per_movie else None for k in (0, 1)]
        cor = pattern_stats(C[0], C[1], good & (C[0] > 0) & (C[1] > 0), cc[0], cc[1])
        cor["movies"] = sum(c.nc)
        del C
        if c.G is not None and gain != ESTIMATE:    # (an estimate's gains differ by segment: its own verdict)
            R = [x.to(dev) for x in c.R]
            cor.update(gain_terms(R[0], R[1], c.G.to(dev), good, raw, c.n))
            del R
    v, msg = verdict(raw, cor, gain)
    return dict(movies=c.movies, raw=raw, corrected=cor, verdict=v, message=msg, bin=c.b,
                first_movie=min(c.ids) if c.ids else None, last_movie=max(c.ids) if c.ids else None, t=time.time())


_checks: dict = {}               # (job id, frame shape) -> {device str: PatternCheck}
_cpm: dict = {}                  # (job id, frame shape) -> electrons per frame pixel per movie (the frames summed)
_seen: dict = {}                 # (job id, frame shape) -> movies this process's check has taken
_ck_lock = threading.RLock()


def check_bin(bin_: float) -> int:
    return max(1, int(round(bin_))) if bin_ >= 1.5 else 1


def check_add(job, tot, hot, gain, movie_id, shape, bin_: float, gain_kind: str, counts_per_movie: float | None,
              write, independent: bool = True) -> dict | None:
    """One movie's raw frame sum into its job's check (one PatternCheck per device and frame shape); at CHECK_MIN,
    each doubling and CHECK_WINDOW movies the check is evaluated and `write(key, result, final)` records it; at the
    window's end the sums start again. Returns the evaluation when one was made."""
    key = (job.id, tuple(int(x) for x in shape))
    dev = str(tot.device)
    with _ck_lock:                       # (the add too: a window another worker ends never loses this movie; GPU ms)
        per = _checks.setdefault(key, {})
        seen = _seen.setdefault(key, set())
        if movie_id is not None and int(movie_id) in seen:
            return None                  # (a micrograph made again - live remake: its noise would be in both halves)
        if dev not in per:
            per[dev] = PatternCheck(shape, check_bin(bin_), None, gain is not None)
        _cpm[key] = counts_per_movie
        per[dev].add(tot, hot, gain, movie_id, independent)
        if movie_id is not None:
            seen.add(int(movie_id))
        n = sum(x.movies for x in per.values())
        due = n >= CHECK_MIN and (n & (n - 1) == 0 or n in (CHECK_MIN, 3 * CHECK_MIN // 2) or n >= CHECK_WINDOW)
        if not due:
            return None
        final = n >= CHECK_WINDOW
        try:
            res = _evaluate_key(key, counts_per_movie, gain_kind, tot.device)
        finally:
            if final:                    # (an evaluation that failed does not keep the window open for ever)
                _checks.pop(key, None)
        write(key, res, final)
        return res


def _eval_dev(c: PatternCheck, dev):
    """The device an evaluation runs on: dev when it has room (~16 float64 arrays of the binned size), else the CPU (and
    always the CPU for MPS: no float64 there, gpu.exact_device)."""
    if dev is None or not gpu.is_gpu(dev):
        return dev
    dev = gpu.exact_device(dev)
    if not gpu.is_gpu(dev):
        return dev
    from .engine import gpu_free
    need = 16 * 8 * c.R[0].numel()
    try:
        return dev if gpu_free(dev) > need else torch.device("cpu")
    except Exception:                    # noqa: BLE001
        return torch.device("cpu")


def _evaluate_key(key, counts_per_movie, gain_kind, dev=None):
    m = merge(list(_checks[key].values()))
    d = _eval_dev(m, dev if dev is not None else gpu.default())
    return gpu.retry_on_oom(lambda: evaluate(m, _cpm.get(key, counts_per_movie), gain_kind, d),
                            lambda: evaluate(m, _cpm.get(key, counts_per_movie), gain_kind, torch.device("cpu")))


def check_flush(job, counts_per_movie: float | None, gain_kind: str, write) -> list[dict]:
    """At the end of a run: the job's partial windows (>= CHECK_MIN movies) evaluated and recorded; sums dropped."""
    out = []
    with _ck_lock:
        for key in [k for k in _checks if k[0] == job.id]:
            n = sum(x.movies for x in _checks[key].values())
            try:
                if n >= CHECK_MIN:
                    res = _evaluate_key(key, counts_per_movie, gain_kind)
                    write(key, res, True)
                    out.append(res)
            finally:
                _checks.pop(key, None)
                _seen.pop(key, None)
    return out


def check_drop(job_id: int):
    with _ck_lock:
        for key in [k for k in _checks if k[0] == job_id]:
            _checks.pop(key, None)


# ------------------------------------------------------------------------------------------ the gain estimate
FIT_PER_READ = 0.05             # the run strip's time left: the fit takes this share of the reading's time (7 s after 193 s
                                # for 20 K2 movies of 7676 x 7420 px, 38 frames, one segment, on a network disk)
GAIN_MOVIES = 200               # default movies the estimate reads (MotionSettings.gain_movies), whatever the dose: an
                                # estimate from N movies adds a fixed pattern of ~1/N of one micrograph's noise variance
                                # (its error is 1/(N c) per pixel at c counts per pixel and movie, a micrograph's noise
                                # 1/c). Held-out movies, EMPIAR-10288 (K2, 33 e/px a movie; residual / one movie's noise
                                # variance): 25 / 50 / 100 / 200 / 285 movies 0.021 / 0.014 / 0.008 / 0.0045 / 0.0032 (no
                                # gain 0.046, its CountRef 0.044); thinned to a quarter of the counts 0.009 / 0.007 /
                                # 0.005 / 0.0034 / 0.0027 - a lower dose needs no more movies. Fixed-pose Reconstruct
                                # (90,967 particles, mean FSC 3.81-4.76 A): no gain 0.380, CountRef 0.381, 25 / 50 / 100 /
                                # 200 / 285 movies 0.383 / 0.385 / 0.384 / 0.386 / 0.386; RELION's beta-gal tutorial (24
                                # movies, 26 e/px; 3,611 particles, 3.09-3.86 A): no gain 0.110 (3.53 A), gain file 0.369
                                # (3.10 A), 3 / 6 / 12 / 23 movies 0.236 / 0.303 / 0.343 / 0.359 (3.36 / 3.18 / 3.14 /
                                # 3.11 A). A floor of 2,500 e/px read 76 movies more at a quarter of
                                # the dose, and 400+ of EER / super-resolution sessions, for nothing measurable.
GAIN_MIN_MOVIES = 2             # an estimate needs two halves
LIVE_MIN_MOVIES = 20            # a live session starts estimating after this many movies (then at every doubling)
GAIN_CHUNKS = 8                 # time-ordered chunks of a group's movies (change points between them)
CHUNK_MIN = 3                   # ... of at least this many movies
MIN_SEGMENT = 4                 # a change point is kept only when each segment holds this many sampled movies (two
                                # halves of two movies: a segment's gain needs both)
MAP_PIXELS = 1_000_000          # per-movie deviation maps (boundary refinement) binned to about this many pixels
CHANGE_RATIO = 0.9              # change_points: disattenuated cross-correlation below this ...
CHANGE_Z = 5.0                  # ... and this many jackknife standard errors below 1
REMAKE_NOISE = 1.5              # live: ... or past this many times the two estimates' combined error (remake_needed).
                                # gain_movies caps every estimate from 200 movies on at 200 movies: EMPIAR-10288 at 400
                                # movies / h, 168 -> 336 -> 672 movies 1.16 / 1.31 % apart (expected residuals 1.28 /
                                # 1.19 / 1.19 %) remade 334 and 670 micrographs (every one, their picks and particles:
                                # a refinement round started on 334 of a selection's 190,024 particles), and would have
                                # at every doubling to the end; improvement sqrt(r_old^2 - r_new^2) 0.47 / 0.0 %
REMAKE_PCT = 1.0                # live: a micrograph made with an earlier estimate is made again when the two gains differ
                                # by at least this rms (%) at the micrographs' pixel size (RESIDUAL_PCT: what the check
                                # calls a residual pattern). The difference is mostly the earlier estimate's error, so it
                                # tracks the gain made: EMPIAR-10288 (bin 1) 20 -> 40 -> 80 -> 160 movies 1.59 / 1.43 /
                                # 1.19 % apart, expected improvement sqrt(res_old^2 - res_new^2) 1.60 / 1.43 / 1.16 %;
                                # micrographs are made again up to ~160 - 320 movies, then kept. Worth it where the
                                # pattern matters: beta-gal tutorial at fixed poses, estimates from 3 / 6 / 12 movies
                                # 3.36 / 3.18 / 3.14 A against 3.11 A from 23
EST_REPORT = "gain_estimate.json"


_EPU_STAMP = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})?(?!\d)")
_SEM_STAMP = re.compile(r"(?<![A-Za-z])(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(\d{1,2})_(\d{2})\.(\d{2})\.(\d{2})"
                        r"(?!\d)")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_mtimes: dict = {}               # path -> modification time (acquisition_order: a growing session stats new files only)


def name_stamps(paths: list[str]) -> list[str] | None:
    """Sortable acquisition times from the file names, or None unless every name has one: EPU's _YYYYMMDD_HHMMSS, or
    SerialEM's _MonDD_HH.MM.SS (no year: a session holding both December and January puts January to June in the next
    year)."""
    keys = []
    for p in paths:
        b = os.path.basename(p)
        m = _EPU_STAMP.search(b)
        if m is not None:
            keys.append(("e", "".join(g or "00" for g in m.groups())))
            continue
        m = _SEM_STAMP.search(b)
        if m is None:
            return None
        keys.append(("s", (_MONTHS.index(m.group(1)) + 1, int(m.group(2)), m.group(3) + m.group(4) + m.group(5))))
    if len({k[0] for k in keys}) > 1:                    # (both kinds in one session: no common clock)
        return None
    if keys and keys[0][0] == "s":
        months = {k[1][0] for k in keys}
        wrap = 12 in months and 1 in months
        return [f"{int(wrap and mo <= 6)}{mo:02d}{d:02d}{t}" for _, (mo, d, t) in keys]
    return [k[1] for k in keys]


def _mtime(p: str):
    t = _mtimes.get(p)
    if t is None:
        try:
            t = os.stat(pathmap.native(p)).st_mtime
        except OSError:
            return None
        if len(_mtimes) > 200_000:
            _mtimes.clear()
        _mtimes[p] = t
    return t


def acquisition_order(paths: list[str], ids: list[int]) -> list[int]:
    """Movie ids in acquisition order: a time stamp in the file name (name_stamps: EPU's, SerialEM's), else the file's
    modification time (unless the files all share one: copied), else the import order (ids)."""
    keys = name_stamps(paths)
    if keys is not None and len(set(keys)) > 1:
        return [i for _, _, i in sorted(zip(keys, ids, ids))]
    mt = [_mtime(p) for p in paths]
    if all(t is not None for t in mt) and (max(mt) - min(mt)) > 1.0:
        return [i for _, _, i in sorted(zip(mt, ids, ids))]
    return sorted(ids)


def sample_even(order: list[int], n: int) -> list[int]:
    """n of the movies spread evenly over the order (all if there are no more)."""
    if len(order) <= n:
        return list(order)
    pos = np.unique(np.round(np.linspace(0, len(order) - 1, n)).astype(int))
    return [order[p] for p in pos]


def sample_size(n_avail: int, n_default: int = GAIN_MOVIES) -> int:
    """Movies the estimate reads: n_default (GAIN_MOVIES: a number of movies, not of counts), all if fewer."""
    return min(max(GAIN_MIN_MOVIES, int(n_default)), n_avail)


def _map_bin(shape) -> int:
    return max(1, int(math.ceil(math.sqrt(shape[0] * shape[1] / MAP_PIXELS))))


class GroupSums:
    """One acquisition mode's sampled movies: time-ordered chunk sums (float32 on the host - integer counts are
    exact there below 2^24 per pixel, other frames to 1e-7, far below the counting noise), the union of their defect
    pixels and a small deviation map per movie (boundary refinement)."""

    def __init__(self, shape, n_movies: int):
        self.shape = tuple(shape)
        self.K = int(max(2, min(GAIN_CHUNKS, n_movies // CHUNK_MIN))) if n_movies >= 2 else 1
        self.n_planned = max(int(n_movies), 1)
        self.chunks = [np.zeros(self.shape, np.float32) for _ in range(self.K)]
        self.n = [0] * self.K
        self.flags = np.zeros(self.shape, np.uint16)  # movies in which frame_defects flagged the pixel
        self.ids: list = []                          # in time order, as added
        self.chunk_idx: list = []                    # each movie's chunk
        self.maps: list = []                         # float16 deviation maps, binned by _map_bin
        self.mb = _map_bin(self.shape)

    def chunk_of(self, rank: int) -> int:
        return min(self.K - 1, rank * self.K // self.n_planned)

    def add(self, tot: torch.Tensor, hot: torch.Tensor, movie_id: int, rank: int | None = None):
        """One movie (its rank among the group's sampled movies in time order: its chunk)."""
        c = self.chunk_of(len(self.ids) if rank is None else rank)
        self.chunks[c] += tot.to(torch.float32).cpu().numpy()
        self.n[c] += 1
        self.flags += (hot | ~torch.isfinite(tot)).cpu().numpy()
        S = block_sum(gpu.exact(tot), self.mb)                  # (float64: on the host for MPS)
        g = ~block_any(hot | ~torch.isfinite(tot), self.mb).to(S.device) & (S > 0)
        self.maps.append(rel_dev(S, g, _map_win(self.mb)).to(torch.float16).cpu().numpy())
        self.ids.append(int(movie_id))
        self.chunk_idx.append(c)


DEFECT_SHARE = 0.2              # a pixel frame_defects flags in at least this share of the sampled movies (and in 2) is
                                # a defect of the estimate: a detector's hot / dead pixel recurs; one movie's flag (or a
                                # low-sensitivity pixel with no count in one movie) does not - OR-ing every movie's flags
                                # marked 2,618 pixels of the beta-gal tutorial movies against the gain file's 7


def recurring(flags: np.ndarray, n: int) -> np.ndarray:
    """The pixels flagged in >= DEFECT_SHARE of n movies (and in >= 2, or in the only one)."""
    return flags >= max(min(2, n), int(math.ceil(DEFECT_SHARE * n)))


def _map_win(mb: int) -> int:
    return max(5, SMOOTH_PX // mb // 2 * 2 + 1)


def _on(x, dev):
    return torch.as_tensor(np.ascontiguousarray(x), device=dev)


ESTIMATE_ARRAYS = 14             # the GPU room segment_gain asks for, in frame-sized float64 arrays (_compute_dev). Its
# peak: three frame arrays held (the halves A, B and their sum S; later d, dA, dB - each freed once used) while
# rel_dev with a background mask holds five more and _box's work four: ~12.5 with the boolean masks
# (tests/test_gain_estimate.py measures it on a GPU). With A, B, S, d and dA all held while dB was made it was ~14.5,
# past this room (an out-of-memory error where the GPU had just that much free, or a process capped at it).


def _compute_dev(shape=None):
    """Where the estimate's statistics run: the GPU when it has room for ESTIMATE_ARRAYS frame-sized float64 arrays
    (K3 super-resolution: ~11 GB), else the CPU (slower, the same numbers; always on MPS: no float64 there)."""
    dev = gpu.exact_device(gpu.default())
    if shape is None or not gpu.is_gpu(dev):
        return dev
    from .engine import gpu_free
    try:
        return dev if gpu_free(dev) > ESTIMATE_ARRAYS * 8 * int(shape[0]) * int(shape[1]) else torch.device("cpu")
    except Exception:                    # noqa: BLE001
        return torch.device("cpu")


def change_points(devs: list[torch.Tensor], keep: torch.Tensor, lo: int = 0, hi: int | None = None) -> list[dict]:
    """Change points between time-ordered chunk deviation maps devs[lo:hi]: for each boundary, the mean covariance
    across it over the root of the mean covariances within each side (off-diagonal: counting noise drops out; a side of
    one chunk - a re-gain in the session's first or last chunk - takes the other side's; only at the session's ends: a
    lone chunk beside a change found already is the one the change runs through, part of each pattern) - ~1 for one
    pattern, less for two. The lowest one counts when below CHANGE_RATIO and CHANGE_Z
    jackknife standard errors below 1 (and the pattern within each side is itself significant); each side is searched
    again. Returns [{after_chunk, ratio, z}] in time order."""
    hi = len(devs) if hi is None else hi
    K = hi - lo
    if K < 4:
        return []
    H = keep.shape[0]
    rows = torch.arange(H, device=keep.device)[:, None].expand_as(keep)
    strip = (rows * STRIPS // H)[keep]
    X = torch.stack([d[keep] for d in devs[lo:hi]])                 # (K, P)
    for v in X:
        s = _robust_sd(v)
        if s > 0:
            v.clamp_(-CLIP_SD * s, CLIP_SD * s)
    X -= X.mean(1, keepdim=True)
    n = torch.bincount(strip, minlength=STRIPS).to(torch.float64)
    P = torch.zeros(STRIPS, K, K, dtype=torch.float64, device=X.device)
    for s in range(STRIPS):
        m = strip == s
        if m.any():
            Y = X[:, m]
            P[s] = Y @ Y.T
    del X

    def ratios(C):
        out = {}
        for b in range(1 if lo == 0 else 2, K if hi == len(devs) else K - 1):
            L, R = range(0, b), range(b, K)
            wl = [C[i, j] for i in L for j in L if i < j]
            wr = [C[i, j] for i in R for j in R if i < j]
            ac = [C[i, j] for i in L for j in R]
            x = float(np.mean(ac))
            vl = float(np.mean(wl)) if wl else None
            vr = float(np.mean(wr)) if wr else None
            vl = vr if vl is None else vl                # a first / last chunk alone: no pair within it - its pattern
            vr = vl if vr is None else vr                # taken as strong as the other side's (one detector, ~one rms)
            out[b] = (x / math.sqrt(vl * vr) if vl > 0 and vr > 0 else float("nan"), vl, vr)
        return out

    full = ratios((P.sum(0) / n.sum()).cpu().numpy())
    jk = []
    for s in range(STRIPS):
        if n[s] > 0:
            jk.append(ratios(((P.sum(0) - P[s]) / (n.sum() - n[s])).cpu().numpy()))
    best, bz = None, None
    for b, (r, vl, vr) in full.items():
        if not math.isfinite(r):
            continue
        v = np.asarray([j[b][0] for j in jk if math.isfinite(j[b][0])])
        k = len(v)
        se = math.sqrt((k - 1) / k * ((v - v.mean()) ** 2).sum()) if k > 1 else float("inf")
        z = (1 - r) / se if se > 0 else 0.0
        if best is None or r < full[best][0]:
            best, bz = b, z
    if best is None or not (full[best][0] < CHANGE_RATIO and bz >= CHANGE_Z):
        return []
    left = change_points(devs, keep, lo, lo + best)
    right = change_points(devs, keep, lo + best, hi)
    return left + [dict(after_chunk=lo + best - 1, ratio=round(full[best][0], 4), z=round(bz, 1))] + right


def side_maps(maps: list[np.ndarray], idx: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The mean deviation maps of two halves (alternate movies) of one side of a change (one movie: itself twice)."""
    a, b = idx[0::2], idx[1::2] or idx[0::2]
    return (np.mean([maps[i].astype(np.float32) for i in a], 0), np.mean([maps[i].astype(np.float32) for i in b], 0))


def side_score(d: np.ndarray, L: tuple, R: tuple) -> float:
    """~0 for a movie's deviation map d on the left side's pattern, ~1 on the right's: <d - L1, R2 - L2> over
    <R1 - L1, R2 - L2>, the two sides' halves crossed so that no map's own counting noise enters twice (with one
    mean per side, a side of few movies put every movie half way: a re-gain at 30 % of 24 movies was placed 4 early)."""
    den = float(((R[0] - L[0]) * (R[1] - L[1])).sum())
    return float(((d.astype(np.float32) - L[0]) * (R[1] - L[1])).sum()) / den if den > 0 else 0.0


def _refine_boundary(maps: list[np.ndarray], left: list[int], right: list[int], between: list[int]) -> int:
    """The first movie (index into maps) of the right side among the movies `between` the two sides' sure movies:
    each movie scored by side_score; the boundary is where the scores, in time order, best split into ~0 and ~1."""
    if not between:
        return right[0]
    L, R = side_maps(maps, left), side_maps(maps, right)
    s = [side_score(maps[i], L, R) for i in between]
    cost = [sum(v ** 2 for v in s[:t]) + sum((v - 1) ** 2 for v in s[t:]) for t in range(len(s) + 1)]
    t = int(np.argmin(cost))
    return between[t] if t < len(between) else right[0]


def _components(d: torch.Tensor, good: torch.Tensor):
    """A deviation map as column means + row means + the pixel rest (on good pixels)."""
    w = good.to(torch.float64)
    c = (d * w).sum(0) / w.sum(0).clamp_min(1)
    x = torch.where(good, d - c[None, :], torch.zeros_like(d))
    r = (x * w).sum(1) / w.sum(1).clamp_min(1)
    e = torch.where(good, x - r[:, None], torch.zeros_like(d))
    return c, r, e


def _shrink(a: torch.Tensor, b: torch.Tensor, keep=None, share_a: float = 0.5) -> tuple[float, float, float]:
    """(weight, signal variance, noise variance of the combined estimate) of two independent estimates of one
    pattern; share_a: a's share of the counts (the combined estimate is the counts-weighted mean: its noise is
    var(a - b) x share_a x share_b - a quarter for equal halves)."""
    if keep is not None:
        a, b = a[keep], b[keep]
    a = a - a.mean()
    b = b - b.mean()
    cov = float((a * b).mean())
    noise = float(((a - b) ** 2).mean()) * share_a * (1.0 - share_a)
    sig = max(cov, 0.0)
    w = sig / (sig + noise) if sig + noise > 0 else 0.0
    return w, sig, noise


def segment_gain(chunks: list[np.ndarray], bad: np.ndarray, base: np.ndarray | None = None,
                 counts_per_movie: float | None = None, n_movies: int = 0, dev=None, win: int = GAIN_SMOOTH_PX) -> tuple:
    """The gain (multiplicative, mean 1, defects 0; float32 (ny, nx)) of one segment's chunk sums, and its numbers:
    pattern rms and per-pixel noise of the unshrunk estimate (%), the shrinkage weights of columns / rows / pixels, the
    expected residual rms after shrinkage (%), counts per pixel. base: a gain the movies were multiplied by (a
    correction estimated on top of it; the result is base x correction)."""
    from . import preprocess as pp
    dev = gpu.exact_device(dev) if dev is not None else _compute_dev()     # (float64 work: the host for MPS)
    K = len(chunks)
    A = torch.zeros(chunks[0].shape, dtype=torch.float64, device=dev)
    B = torch.zeros_like(A)
    for k, c in enumerate(chunks):
        (A if k % 2 == 0 else B).add_(_on(c, dev).to(torch.float64))
    bt = _on(bad, dev)
    if base is not None:
        bg = _on(base, dev).to(torch.float64)
        bt = bt | ~torch.isfinite(bg) | (bg <= 0)
        A *= torch.nan_to_num(bg, 0.0)
        B *= torch.nan_to_num(bg, 0.0)
    good = ~bt & (A > 0) & (B > 0) & torch.isfinite(A) & torch.isfinite(B)
    if int(good.sum()) < 0.5 * good.numel():
        raise ValueError(f"a gain estimate needs counts in both halves of its movies on most pixels "
                         f"({int(good.sum()):,} of {good.numel():,} here)")
    sa = float(A[good].sum()) / max(float(A[good].sum() + B[good].sum()), 1e-30)
    S = A + B
    bg, lc, lr = background(S, good, win, lines=True)    # (lines left out of the box mean, kept in the estimate; one
    d = rel_dev(S, good, win, bg)                    # mask from the sum for the halves too: their shrinkage weights)
    del S                                            # (each frame array freed once used: ESTIMATE_ARRAYS)
    dA = rel_dev(A, good, win, bg)
    del A
    dB = rel_dev(B, good, win, bg)
    del B
    lc, lr = lc & good.any(0), lr & good.any(1)
    keep = good & interior(good.shape, dev=dev)
    info = dict(chunks=K, background_left_out=dict(columns=int(lc.sum()), rows=int(lr.sum()),
                                                   pixels=int((good & ~bg).sum())))
    del bg
    if K >= 2:
        cA, rA, eA = _components(dA, good)
        cB, rB, eB = _components(dB, good)
        del dA, dB
        colm = keep.any(0)
        rowm = keep.any(1)
        wc, sc, nc = _shrink(cA, cB, colm, sa)
        wr, sr, nr = _shrink(rA, rB, rowm, sa)
        we, se, ne = _shrink(eA, eB, keep, sa)
        del eA, eB
    else:
        wc = wr = we = 1.0
        sc = sr = se = nc = nr = ne = float("nan")
    c, r, e = _components(d, good)
    # a line (LINE_SD robust sd off its profile, its noise included: far above the noise) unshrunk - the bulk's weight
    # left a synthetic x0.7 column in the border (where no weight is learned) at 0.97 with a 0.2 % column pattern
    # around it, and at 0.74 with none once the line left the background (0.91 before: its band lifted wc); 1.00 now
    wcv = torch.where(lc, torch.ones_like(c), torch.full_like(c, wc))
    wrv = torch.where(lr, torch.ones_like(r), torch.full_like(r, wr))
    s = 1.0 + wcv[None, :] * c[None, :] + wrv[:, None] * r[:, None] + we * e
    del c, r, e, d, wcv, wrv
    s = torch.where(good, s, torch.ones_like(s))
    g = torch.where(good & (s > 0.05), 1.0 / s.clamp_min(0.05), torch.zeros_like(s))
    if base is not None:
        g = g * torch.nan_to_num(_on(base, dev).to(torch.float64), 0.0)
    m = float(g[good].mean()) if bool(good.any()) else 1.0
    g = (g / m).to(torch.float32)
    out_def = pp.gain_defects(g, model=1)      # (the pixel rule, as before: lines are found where the estimate is
                                                # applied - frame_defects with the job's gain_defect_model)
    g = torch.where(out_def, torch.zeros_like(g), g)
    res2 = (wc * nc + wr * nr + we * ne) if K >= 2 else float("nan")
    info.update(pattern_pct=round(100 * math.sqrt(max(sc + sr + se, 0)), 4) if K >= 2 else None,
                pixel_noise_pct=round(100 * math.sqrt(ne), 4) if K >= 2 else None,
                residual_pct=round(100 * math.sqrt(max(res2, 0)), 4) if K >= 2 else None,
                weights=dict(columns=round(wc, 4), rows=round(wr, 4), pixels=round(we, 4)),
                defects=int(out_def.sum()), defect_share=round(float(out_def.float().mean()), 7))
    if counts_per_movie and n_movies:
        info["counts_per_pixel"] = round(counts_per_movie * n_movies, 1)
        info["poisson_pct"] = round(100 / math.sqrt(counts_per_movie * n_movies), 4)
    g = g.cpu().numpy()
    del s, good, keep
    return g, info


def gain_diff_pct(g1: np.ndarray, g2: np.ndarray, b: int = 1) -> float:
    """rms (%) of the relative difference of two gains on pixels good in both, at block size b (the micrographs' pixel
    size: what a micrograph made with one instead of the other would differ by, as a fixed pattern)."""
    a, c = torch.as_tensor(g1, dtype=torch.float64), torch.as_tensor(g2, dtype=torch.float64)
    good = (a > 0) & (c > 0)
    if b > 1:
        wa, wc = block_sum(torch.where(good, a, 0.0), b), block_sum(torch.where(good, c, 0.0), b)
        good = ~block_any(~good, b)
        a, c = wa, wc
    if not bool(good.any()):
        return float("nan")
    q = a[good] / c[good]
    q = q / q.mean()
    return float(100 * (q - 1).pow(2).mean().sqrt())


# ------------------------------------------------------------------------------- the estimate as a job's step
_est_lock = threading.RLock()
_rec_cache: dict = {}            # record file -> (mtime, record)
_gain_files: dict = {}           # (absolute gain file, its mtime, flip) or ("base", file, mtime, model, shape, flip) -> gain array (and orientation)
_order_cache: dict = {}          # (project root, movie count) -> (acquisition order (ids), id -> place)
_maps_files: dict = {}           # (absolute maps file, its mtime) -> {name: array}


def counts_per_movie(params: dict) -> float | None:
    """Electrons per frame pixel per movie (all its frames), from the job's dose and pixel size; None if unknown."""
    d, a = float(params.get("dose_total") or 0), float(params.get("apix") or 0)
    return d * a * a if d > 0 and a > 0 else None


def record_path(job) -> str:
    return job.out(EST_REPORT)


def read_record(job) -> dict | None:
    f = job.find(EST_REPORT)
    if not f:
        return None
    try:
        mt = os.stat(f).st_mtime
        hit = _rec_cache.get(f)
        if hit and hit[0] == mt:
            return hit[1]
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        _rec_cache[f] = (mt, r)
        return r
    except (OSError, ValueError):
        return None


def _write_json(path: str, d: dict):
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(d, fh, default=float)
    pathmap.replace(tmp, path)
    _rec_cache.pop(path, None)


class _Flock:
    """An exclusive file lock (one job's estimate: parts of a cluster run, the processes of a live session)."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with _TLOCKS_LOCK:
            self.tl = _TLOCKS.setdefault(os.path.abspath(self.path), threading.Lock())
        self.tl.acquire()
        try:
            self.fh = open(self.path, "a")
            fcntl.flock(self.fh, fcntl.LOCK_EX)
        except BaseException:
            self.tl.release()
            raise
        return self

    def __exit__(self, *a):
        try:
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()
        finally:
            self.tl.release()


_TLOCKS: dict = {}              # path -> threading.Lock: threads of one process (beside the file lock)
_TLOCKS_LOCK = threading.Lock()


def _lock(job):
    return _Flock(os.path.join(job.data_path, ".gain_estimate.lock"))


def _ordered(project) -> tuple[list[int], dict]:
    """(the project's movie ids in acquisition order, id -> place in it); cached per movie count, files stat'ed once."""
    mv = project.movies()
    key = (project.root, len(mv))
    if key not in _order_cache:
        if len(_order_cache) > 4:
            _order_cache.clear()
        order = acquisition_order(mv["path"].tolist(), [int(i) for i in mv["id"]])
        _order_cache[key] = (order, {m: k for k, m in enumerate(order)})
    return _order_cache[key]


def order_of(project, ids: list[int] | None = None) -> list[int]:
    """The project's movies (or ids among them) in acquisition order (acquisition_order; cached per movie count)."""
    order = _ordered(project)[0]
    if ids is None:
        return order
    s = set(int(i) for i in ids)
    return [i for i in order if i in s]


def _order_how(paths: list[str]) -> str:
    k = name_stamps(paths) if paths else None
    if k is not None and len(set(k)) > 1:
        return "time stamps in the file names"
    try:
        mt = [os.stat(pathmap.native(x)).st_mtime for x in paths]
        if mt and max(mt) - min(mt) > 1.0:
            return "file times"
    except OSError:
        pass
    return "import order"


def _shape_key(shape) -> str:
    return f"{int(shape[0])}x{int(shape[1])}"


def _header_key(path: str, params: dict) -> str | None:
    from . import preprocess as pp
    from .jobview import _header
    h = _tiff_first_page(path) if path.lower().endswith((".tif", ".tiff")) else None
    if h is None:
        h = _header(path)
    if not h.get("ny"):
        return None
    up = int(params.get("eer_upsampling") or 1) if pp.is_eer(path) else 1
    return _shape_key((h["ny"] * up, h["nx"] * up))


def _tiff_first_page(path: str) -> dict | None:
    """The frame size of a TIFF movie from its first page only: the page count (jobview._header) walks every page's
    header - 12 s a movie for 38 pages of a K2 movie on a network disk (0.5 s for the first page alone), 4 min for
    a 20-movie sample - and the gain estimate needs the shape."""
    try:
        import tifffile
        from . import pathmap
        with tifffile.TiffFile(pathmap.native(path)) as t:
            pg = t.pages[0]
            return dict(ny=int(pg.shape[0]), nx=int(pg.shape[1]))
    except Exception:                                # noqa: BLE001 - the full header is tried next
        return None


def _read_host(path: str, params: dict):
    from . import preprocess as pp
    fr = pp.read_movie(path, **pp.eer_args(params), compact=True)   # (counts as uint8 where they fit: half the memory)
    if fr.ndim == 2 or len(fr) < 2:
        raise ValueError(f"{os.path.basename(path)}: a single image - a gain estimate needs movies")
    return fr


def _iter_read(paths, params, dev, workers: int = 2):
    """(index, (raw frame sum on dev, defect mask, frames) or the exception), in the order given, at most `workers`
    movies decoded at once on threads - the one handed out counted: the next is started only once the caller is done
    with it (two read ahead WHILE the caller holds one, with the caller's reference keeping a fourth, made
    ~4 decoded movies, 5.3 GB on K2 TIFFs, which a 10 GB memory limit killed in a fault replay). The estimate itself
    is the same (the same movies in the same order). All frames of each movie (first_frame / last_frame do not
    apply: more counts), in the movie's own row order (no flip_y)."""
    from concurrent.futures import ThreadPoolExecutor
    from . import preprocess as pp
    workers = max(1, int(workers))
    with ThreadPoolExecutor(workers) as ex:
        futs = {k: ex.submit(_read_host, paths[k], params) for k in range(min(workers - 1, len(paths)))}
        for k in range(len(paths)):
            if k + workers - 1 < len(paths):          # (in flight: this one and workers - 1 after it)
                futs[k + workers - 1] = ex.submit(_read_host, paths[k + workers - 1], params)
            try:
                fr = futs.pop(k).result()
                hot, _, tot = pp.frame_defects(fr, None, dev, want_sum=True)
                item = (k, (tot, hot, fr))
            except Exception as e:                   # noqa: BLE001 - an unreadable movie is left out of the estimate
                item = (k, e)
            fr = None
            yield item
            item = None                              # (the caller's movie released before the next is read)


GAIN_SMALL_HOST_B = 16e9    # a host memory (limit) below this: the gain estimate decodes one movie at a time (a live
                            # re-estimate from 40 K2 movies in a 10 GB limit took the chain from 3.5 to 4.9 GB beside
                            # 2D and ab initio: replay 11; 32 GB also slowed 16 - 32 GB
                            # workstations with room for two)


def read_workers(params: dict) -> int:
    """Movies the gain estimate decodes at once: 2, or 1 after an out-of-memory kill (oom_shrink), with less than
    4 GB of host memory to plan with (hostmem.available) or in a host memory (limit) under GAIN_SMALL_HOST_B."""
    if params.get("oom_shrink"):
        return 1
    try:
        from . import gpu, hostmem
        if hostmem.available() < 4e9 or 0 < gpu._ram()[1] < GAIN_SMALL_HOST_B:
            return 1
    except Exception:                                # noqa: BLE001
        pass
    return 2


def _base_gain(params: dict, fr, log) -> tuple[np.ndarray | None, str]:
    """The gain_base a correction is estimated on top of, oriented to these frames (preprocess.orient_gain)."""
    path = params.get("gain_base") or ""
    if not path:
        return None, ""
    from . import preprocess as pp
    model = pp.gain_orient_model(params)
    try:                                                 # (by the file itself: a base written again is read again)
        fa = pathmap.located(path)
        key = ("base", os.path.abspath(fa), os.stat(fa).st_mtime_ns, model, tuple(fr.shape[-2:]),
               bool(params.get("flip_y")))
    except OSError:
        key = ("base", path, None, model, tuple(fr.shape[-2:]), bool(params.get("flip_y")))
    with _est_lock:
        if key not in _gain_files:
            for k in [k for k in _gain_files if k[0] == "base" and k[1] == key[1] and k[2] != key[2]]:
                del _gain_files[k]                       # (an earlier version of this base file)
            g, name = pp.orient_gain(pp.read_gain(path), fr, log=log, return_name=True, model=model)
            if g is None:                                # (no orientation matched: the base is not applied)
                g = np.ones(fr.shape[-2:], np.float32)
            _gain_files[key] = (np.nan_to_num(g, nan=0.0), name)
        return _gain_files[key]


def estimate(project, job, ids: list[int] | None = None, log=print, version: int = 1, write: bool = True) -> dict:
    """The gain(s) of a MotionCtf job's movies (module docstring): a sample of `ids` (default: the job's Import movies)
    in acquisition order, grouped by frame shape, change points, one gain per segment written to maps/; the record
    (data/jNNN_gain_estimate.json) written and returned. The dose and pixel size give the precision numbers only."""
    p = job.params
    if ids is None:
        imp = project.ancestor(job, "Import")
        ids = [int(i) for i in project.movies(imp)["id"]] if imp is not None else []
    from . import progress as _prog                      # the job page's run strip and the run log's rhythm
    t0 = time.time()
    with _prog.working(log, "ordering the movies and reading the sampled movies' headers", "[gain]"):
        order = order_of(project, ids)
        if len(order) < GAIN_MIN_MOVIES:
            raise ValueError(f"a gain estimate needs at least {GAIN_MIN_MOVIES} movies ({len(order)} here)")
        cpm = counts_per_movie(p)
        pick = sample_even(order, sample_size(len(order), int(p.get("gain_movies") or GAIN_MOVIES)))
        pos = _ordered(project)[1]
        allp = project.movies().set_index("id")["path"]
        paths = {m: allp[m] for m in pick}
        plan: dict = {}                                  # group -> movies planned (header shapes: chunks by rank)
        for m in pick:
            k = _header_key(paths[m], p)
            plan[k] = plan.get(k, 0) + 1
        how = _order_how([paths[m] for m in pick[:50]])
    log(f"[gain] estimating the gain from {len(pick)} of {len(order)} movies spread over the session (order: {how})"
        + (f", ~{cpm * len(pick):.0f} e- per frame pixel" if cpm else ""))
    dev = _compute_dev()
    steps = _prog.Steps(len(pick), "movies read for the gain", last=_prog.current() == "gain_read") \
        if _prog.active() else None
    groups: dict = {}
    rank: dict = {}
    base_name, skipped, last_log = "", [], time.time()
    counted: list | None = [] if not p.get("gain_base") else None
    for k, got in _iter_read([paths[m] for m in pick], p, dev, workers=read_workers(p)):
        m = pick[k]
        if steps is not None:
            steps(k + 1)
        if isinstance(got, BaseException):
            skipped.append(f"{os.path.basename(paths[m])}: {type(got).__name__}: {got}")
            continue
        tot, hot, fr = got
        gk = _shape_key(tot.shape)
        if gk not in groups:
            groups[gk] = GroupSums(tot.shape, plan.get(gk) or plan.get(None) or len(pick))
        if p.get("gain_base"):
            bg, base_name = _base_gain(p, fr, log)
            tot = tot * torch.as_tensor(bg, device=tot.device)
        if counted is not None:                          # electrons per frame pixel, measured (counting frames)
            if np.issubdtype(np.asarray(fr[:1]).dtype, np.integer):
                ok = ~hot & torch.isfinite(tot)
                counted.append(float(tot[ok].mean()) if bool(ok.any()) else float("nan"))
            else:
                counted = None
        groups[gk].add(tot, hot, m, rank.get(gk, 0))
        rank[gk] = rank.get(gk, 0) + 1
        del tot, hot, fr, got
        if time.time() - last_log > 30:
            last_log = time.time()
            log(f"[gain] read {k + 1}/{len(pick)} movies ({time.time() - t0:.0f} s{steps.tail() if steps else ''})")
    if skipped:
        log(f"[gain] {len(skipped)} movies could not be read and are left out: " + "; ".join(skipped[:3]))
    if not groups:
        raise ValueError("no movie of the gain estimate's sample could be read" + (f" ({skipped[0]})" if skipped else ""))
    cpm_dose = cpm
    if counted and np.isfinite(counted).any():           # (the dose's number is the dose on the specimen: EMPIAR-10288,
        cpm = float(np.nanmean(counted))                 # K2 counting, 50 e/A2 at 0.86 A -> 37; the movies hold 33)
    rec = dict(version=version, made=time.time(), movies_available=len(order),
               movies_used=sum(len(G.ids) for G in groups.values()), counts_per_movie=cpm,
               counts_per_movie_dose=cpm_dose, counts_measured=cpm is not cpm_dose, order=how,
               base=p.get("gain_base") or "", base_orientation=base_name, smooth_px=GAIN_SMOOTH_PX, groups=[])
    if _prog.has_stage("gain_fit") and _prog.current() == "gain_read":
        _prog.stage("gain_fit")                          # (an estimate made later, in the movies stage, keeps that stage)
    fit = _prog.Steps(3 * len(groups), "fitting the gain", what="step", last=_prog.current() == "gain_fit") \
        if _prog.active() else None
    log(f"[gain] all {len(pick) - len(skipped)} movies read in {time.time() - t0:.0f} s; fitting the gain"
        + (f" of {len(groups)} frame shapes" if len(groups) > 1 else ""))
    for gk, G in sorted(groups.items(), key=lambda kv: -len(kv[1].ids)):
        grec, gmaps = _group_estimate(project, job, G, gk, pos, allp, cpm, version, dev, log, fit)
        if gmaps:                                        # (each group its own file: a group added later keeps the others')
            f = job.out(f"gain_estimate_v{version}_{gk}_maps.npz")
            np.savez_compressed(f, **gmaps)
            grec["maps_file"] = project.rel(f)
        if fit is not None:
            fit(fit.i + 1)                               # (the group's file written)
        rec["groups"].append(grec)
        groups[gk] = None                                # (its sums freed)
    rec["seconds"] = round(time.time() - t0, 1)
    if write:                                            # (_add_group merges its part into the record itself)
        _write_json(record_path(job), rec)
        with _prog.working(log, "drawing the gain figure", "[gain]"):
            _figure(project, job, rec, log)
    for g in rec["groups"]:
        for s in g["segments"]:
            i = s["info"]
            log(f"[gain] {g['key']} px" + (f", segment {s['index'] + 1}" if len(g["segments"]) > 1 else "")
                + f": {s['movies']} movies, pattern {i.get('pattern_pct')} % rms, per-pixel noise of the raw estimate "
                  f"{i.get('pixel_noise_pct')} %, expected residual after shrinkage {i.get('residual_pct')} %, "
                  f"{i.get('defects'):,} defect pixels")
        for c in g["changes"]:
            log(f"[gain] warning: the detector's pattern changed ({g['key']} px) between movies {c['between'][0]} and "
                f"{c['between'][1]} (cross-correlation {c['ratio']:.2f} of the within-segment one, z {c['z']}): a gain "
                f"per segment")
    log(f"[gain] estimated in {rec['seconds']:.0f} s")
    return rec


def _figure(project, job, rec, log):
    try:
        from .plots_preprocess import gain_estimate_figure
        imgs = {g["key"]: [_load_gain(project.abs(s["file"])) for s in g["segments"]] for g in rec["groups"]}
        gain_estimate_figure(job.out("gain_estimate.png"), rec, imgs, f"{job.name} · gain estimated from the movies")
    except Exception as e:                               # noqa: BLE001 - a figure never fails the job
        log(f"[gain] estimate figure skipped ({e!r})")


def _group_estimate(project, job, G: GroupSums, gk, pos, paths, cpm, version, dev, log, fit=None):
    """One frame shape's change points, segments and gain files (estimate); (group record, boundary maps). fit: the
    estimate's progress loop (3 steps a frame shape: change points, the segments' gains, the file; a segment beyond
    the first adds a step)."""
    from . import progress as _prog
    with _prog.working(log, f"searching the {gk} px frames for changes of the detector's pattern", "[gain]") as w:
        return _group_estimate_run(project, job, G, gk, pos, paths, cpm, version, dev, log, fit, w)


def _group_estimate_run(project, job, G, gk, pos, paths, cpm, version, dev, log, fit, w):
    used = [k for k in range(G.K) if G.n[k] > 0]
    changes, gmaps, cuts = [], {}, []
    corr = None
    if len(used) >= 4:
        mb = G.mb
        badb = block_any(torch.as_tensor(recurring(G.flags, len(G.ids)), device=dev), mb)
        sums = [block_sum(_on(G.chunks[k], dev).to(torch.float64), mb) for k in used]
        goodb = ~badb
        for s in sums:
            goodb &= s > 0
        devs = [rel_dev(s, goodb, _map_win(mb)) for s in sums]
        del sums
        keep = goodb & interior(goodb.shape, max(2, BORDER_PX // mb), dev)
        cps = change_points(devs, keep)
        corr = _chunk_corr(devs, keep)
        del devs
        members = [[i for i in range(len(G.ids)) if G.chunk_idx[i] == k] for k in used]
        bs = [c["after_chunk"] for c in cps]             # (time order: change_points returns left, self, right)
        last = 0
        for j, c in enumerate(cps):
            b = c["after_chunk"]                         # change between used chunks b and b + 1; each side's sure
            lo = bs[j - 1] + 2 if j else 0               # movies only up to the neighbouring change points (a side
            hi = bs[j + 1] if j + 1 < len(bs) else len(used)     # across another change would mix two patterns)
            left = [i for k in range(lo, b) for i in members[k]] or members[b]
            right = [i for k in range(b + 2, hi) for i in members[k]] or members[b + 1]
            between = sorted(i for k in (b, b + 1) for i in members[k])
            first = _refine_boundary(G.maps, left, right, between)
            if first - last < MIN_SEGMENT or len(G.ids) - first < MIN_SEGMENT:
                log(f"[gain] a change in {gk} px at movie {G.ids[first]} leaves a segment of fewer than {MIN_SEGMENT} "
                    f"sampled movies: not split there")
                continue
            last = first
            prev = max([i for i in range(len(G.ids)) if i < first], default=first)
            ci = len(changes)
            changes.append(dict(c, first_movie=G.ids[first], between=[G.ids[prev], G.ids[first]],
                                pos_from=pos[G.ids[prev]], pos_to=pos[G.ids[first]]))
            # each side's mean map: a movie between the two sampled ones across the change goes to the side it matches
            for side, idx in (("left", left), ("right", right)):
                for h, m in enumerate(side_maps(G.maps, idx)):
                    gmaps[f"{gk}_c{ci}_{side}{h}"] = m.astype(np.float16)
            cuts.append(first)
    bounds = list(zip([0] + sorted(cuts), sorted(cuts) + [len(G.ids)]))
    if fit is not None:
        fit.n += len(bounds) - 1                         # (a segment each: its movies read again, its gain made)
        fit(fit.i + 1)                                   # (change points done)
    segs = []
    for si, (a, b) in enumerate(bounds):
        mids = G.ids[a:b]
        w.text = f"making the gain of {gk} px" + (f", segment {si + 1} of {len(bounds)}" if len(bounds) > 1 else "")
        if len(bounds) == 1:
            chunks, bad = [G.chunks[k] for k in used], recurring(G.flags, len(G.ids))
        else:                                            # a segment's own halves: its movies read again (rare)
            chunks, bad = _reread(job, mids, paths, dev, log)
        g, info = segment_gain(chunks, bad, None, cpm, len(mids), _compute_dev(G.shape))
        if job.params.get("gain_base"):                  # (the correction times the base: the gain to use)
            g = _times_base(g, job.params, paths[mids[0]], log)
        f = job.out(f"gain_estimate_v{version}_{gk}" + (f"_s{si + 1}" if len(bounds) > 1 else "") + ".mrc")
        _write_mrc(f, g, job.params)
        segs.append(dict(index=si, file=project.rel(f), movies=len(mids), first_movie=mids[0], last_movie=mids[-1],
                         pos_from=pos[mids[0]], pos_to=pos[mids[-1]], info=info))
        del g, chunks
        if fit is not None:
            fit(fit.i + 1)
    return dict(key=gk, shape=list(G.shape), movies=len(G.ids), chunks=len(used), segments=segs, changes=changes,
                map_bin=G.mb, chunk_corr=corr, sample=[int(i) for i in G.ids]), gmaps


def _chunk_corr(devs, keep) -> list | None:
    """The chunks' pairwise correlations of their deviation maps (the figure: one block per segment)."""
    try:
        X = torch.stack([d[keep] for d in devs])
        X -= X.mean(1, keepdim=True)
        C = (X @ X.T) / X.shape[1]
        s = C.diagonal().clamp_min(1e-30).sqrt()
        return np.round((C / s[:, None] / s[None, :]).cpu().numpy(), 4).tolist()
    except Exception:                                    # noqa: BLE001 - a figure's numbers only
        return None


def _reread(job, mids, paths, dev, log):
    """Two interleaved halves (as two chunks) and the defects of one segment's movies, read again."""
    A = B = flags = None
    n = 0
    for k, got in _iter_read([paths[m] for m in mids], job.params, dev, workers=read_workers(job.params)):
        if isinstance(got, BaseException):
            continue
        tot, hot, fr = got
        if job.params.get("gain_base"):
            tot = tot * torch.as_tensor(_base_gain(job.params, fr, log)[0], device=tot.device)
        x = tot.to(torch.float32).cpu().numpy()
        if A is None:
            A, B, flags = np.zeros_like(x), np.zeros_like(x), np.zeros(x.shape, np.uint16)
        (A if k % 2 == 0 else B).__iadd__(x)
        flags += (hot | ~torch.isfinite(tot)).cpu().numpy()
        n += 1
        del tot, hot, fr, got                        # (this movie gone before the next is decoded: _iter_read)
    return [A, B], recurring(flags, n)


def _times_base(g, params, path, log):
    from . import preprocess as pp
    fr = pp.read_movie(path, **pp.eer_args(params), compact=True)   # (counts as uint8 where they fit: half the memory)
    bg = _base_gain(params, fr, log)[0]
    out = np.where(g > 0, g * bg, 0.0).astype(np.float32)
    ok = out > 0
    if ok.any():
        out[ok] /= out[ok].mean()
    return out


def _write_mrc(path: str, g: np.ndarray, params: dict):
    from .maputil import write_mrc
    write_mrc(path, np.asarray(g, np.float32), float(params.get("apix") or 1.0))


def _load_gain(path: str) -> np.ndarray:
    from . import preprocess as pp
    return pp.read_gain(path)


def _files_ok(project, rec) -> bool:
    return bool(rec.get("groups")) and all(os.path.exists(project.abs(s["file"])) for g in rec["groups"]
                                           for s in g["segments"])


def ensure(project, job, log=print) -> dict:
    """The job's gain estimate, made now (under the job's lock) if it has none: a batch run's first step. A job
    continued with new movies keeps its estimate (a new MotionCtf job estimates again)."""
    with _lock(job):
        rec = read_record(job)
        if rec is not None and _files_ok(project, rec):
            return rec
        return estimate(project, job, log=log, version=int((rec or {}).get("version", 0)) + 1)


def live_due(project, job, n: int, ending: bool = False) -> tuple[str | None, int]:
    """What live_step will do before a pass over n movies, for the Live card (no lock, no estimate): ("wait", need)
    while there are fewer than need movies for a first estimate, ("estimate", n) when it estimates now (the first, or
    again once the movies have doubled), (None, 0) when the estimate it has is used."""
    rec = read_record(job)
    if rec is None or not _files_ok(project, rec):
        need = GAIN_MIN_MOVIES if ending else LIVE_MIN_MOVIES
        return ("wait", need) if n < need else ("estimate", n)
    if n < 2 * max(int(rec.get("movies_available") or 0), _failed.get(job.id, 0)):
        return None, 0
    return "estimate", n


def live_step(project, job, ids: list[int], log=print, ending: bool = False) -> tuple[bool, list[int]]:
    """A live MotionCtf with gain estimate, before each pass over new movies: (ready, movies to make again). Not
    ready while fewer than LIVE_MIN_MOVIES movies have arrived. The estimate is made again from a fresh even sample
    whenever the movies have doubled since the last one (more precise; change points over the whole session so far).
    A micrograph made with an earlier estimate is made again only when its gain and the new one differ by at least
    REMAKE_PCT rms at the micrographs' pixel size; the others are kept. ending: the session is over - estimated from
    what there is (GAIN_MIN_MOVIES), so a short session's movies are made too."""
    with _lock(job):
        rec = read_record(job)
        if rec is None or not _files_ok(project, rec):
            if len(ids) < (GAIN_MIN_MOVIES if ending else LIVE_MIN_MOVIES):
                return False, []
            estimate(project, job, ids, log, version=int((rec or {}).get("version", 0)) + 1)
            return True, []
        if len(ids) < 2 * max(int(rec.get("movies_available") or 0), _failed.get(job.id, 0)):
            return True, []
        new = None
        try:                                             # (a better estimate is optional: the one there is works)
            new = estimate(project, job, ids, log, version=int(rec.get("version", 1)) + 1)
        except Exception as e:                           # noqa: BLE001 - out of memory on a shared GPU, a bad movie
            _failed[job.id] = len(ids)
            log(f"[gain] the new estimate failed ({type(e).__name__}: {e}); the one from "
                f"{rec.get('movies_available')} movies is kept (tried again when the movies have doubled)")
        if new is None:                                  # (out of the except block: what the failed estimate held
            gpu.release_after_oom()                      # on the GPU is freed before the live pass goes on)
            return True, []
    from . import progress as _prog
    with _prog.working(log, "comparing the new gain with the micrographs' gains", "[gain]"):
        remake, used = _remake(project, job, new, log, old=rec)
    _drop_files(project, rec, new, used)
    return True, remake


def _residuals(rec: dict | None) -> dict:
    """gain file -> its expected residual (%): a record's segments, and the files of earlier estimates that kept
    micrographs still name (carried in `residuals`)."""
    out = dict((rec or {}).get("residuals") or {})
    for g in (rec or {}).get("groups", []):
        for sg in g.get("segments", []):
            r = (sg.get("info") or {}).get("residual_pct")
            if r is not None:
                out[sg["file"]] = float(r)
    return out


def remake_needed(diff: float, res_old: float | None, res_new: float | None, moved: bool = False) -> bool:
    """A micrograph made with a gain of expected residual res_old is made again with one of res_new that differs from it
    by diff (% rms) when the difference is a real change: >= REMAKE_PCT, and either the new gain is that much better
    (expected improvement sqrt(res_old^2 - res_new^2) >= REMAKE_PCT: a larger sample) or the difference is past what
    the two estimates' errors explain (> REMAKE_NOISE x sqrt(res_old^2 + res_new^2): a re-gain, a new segment).
    moved: its movie is in another segment than the one its gain came from (a change point found since): past the
    errors once (> 1 x sqrt(...)) is enough. Residuals unknown: the difference alone."""
    if not diff >= REMAKE_PCT:
        return False
    if res_old is None or res_new is None:
        return True
    better = math.sqrt(max(res_old ** 2 - res_new ** 2, 0.0))
    err = math.sqrt(res_old ** 2 + res_new ** 2)
    return better >= REMAKE_PCT or diff > (1.0 if moved else REMAKE_NOISE) * err
    # (moved by the difference alone, a 20 -> 42-movie estimate of EMPIAR-10288 split at movie
    # 20 / 21 (cross-correlation 0.87 of the within-segment one; the deposition's re-gain is at 00826) and remade the
    # second segment's micrographs on a difference of 2.75 % rms - less than the two estimates' errors, 3.89 % - so
    # their particles were withdrawn under the running 2D and refinement for nothing measurable)


_failed: dict = {}               # job id -> movies when a live re-estimate failed (tried again at twice as many)
_regained: dict = {}             # job id -> movies made again for a re-gain (not only a better estimate): regained()


def _only_better(diff: float, res_old: float | None, res_new: float | None) -> bool:
    """A remake for a better estimate of the same gain (a larger sample, within the two estimates' errors), not a
    re-gain: then the old micrograph had the same gain's pattern, only noisier, and its picks stand."""
    if res_old is None or res_new is None:
        return False
    return (math.sqrt(max(res_old ** 2 - res_new ** 2, 0.0)) >= REMAKE_PCT
            and diff <= REMAKE_NOISE * math.sqrt(res_old ** 2 + res_new ** 2))


def regained(job_id: int) -> set:
    """The movies live_step's last remakes made again for a re-gain or a new segment (taken: cleared), whose old
    micrographs carried another gain's fixed pattern - their picks may hold pattern artefacts, so they are picked
    again (pipeline.remake_forget); the others keep their picks and particle uids."""
    return _regained.pop(job_id, set())


def _remake(project, job, new: dict, log, old: dict | None = None) -> tuple[list[int], set]:
    """(the job's micrographs whose recorded gain file differs from the one `new` gives their movie enough to make
    them again (remake_needed), the gain files the kept micrographs name - kept on disk: the next re-estimate compares
    them again; their residuals are carried in the new record's `residuals`)."""
    rows = project.micrographs(job)
    used: set = set()
    if not len(rows):
        return [], used
    res = dict(_residuals(old), **_residuals(new))

    def seg_index(rec, group, f):                # a gain file's place among its group's segments (None: not there)
        segs = next((g["segments"] for g in (rec or {}).get("groups", []) if g["key"] == group), [])
        return next((i for i, x in enumerate(segs) if x["file"] == f), None)
    b = check_bin(float(job.params.get("bin") or 1))
    diffs: dict = {}
    out, made_again = [], set()
    regain = _regained.setdefault(job.id, set())
    for r in rows.to_dict("records"):
        meta = r.get("meta")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta or "{}")
            except ValueError:
                meta = {}
        meta = meta or {}
        f_old = meta.get("gain_file")
        seg = _segment(new, meta.get("gain_group"), int(r["movie_id"]), project) if f_old else None
        if seg is None or seg["file"] == f_old:
            continue
        key = (f_old, seg["file"])
        if key not in diffs:
            try:
                diffs[key] = gain_diff_pct(_load_gain(project.abs(f_old)), _load_gain(project.abs(seg["file"])), b)
            except (OSError, ValueError):
                diffs[key] = float("inf")
        i_old = seg_index(old, meta.get("gain_group"), f_old)       # another segment than the one it was made in
        moved = i_old is not None and i_old != seg_index(new, meta.get("gain_group"), seg["file"])   # (a re-gain
        if remake_needed(diffs[key], res.get(f_old), res.get(seg["file"]), moved=moved):   # (a re-gain found since:
            out.append(int(r["movie_id"]))     # a difference past the estimates' errors)
            made_again.add(key)
            if moved or not _only_better(diffs[key], res.get(f_old), res.get(seg["file"])):
                regain.add(int(r["movie_id"]))  # (a re-gain: its picks are made again too - pipeline.remake_forget)
        else:
            used.add(f_old)
    for (a, c), d in diffs.items():
        ra, rc = res.get(a), res.get(c)
        why = "" if ra is None or rc is None else (
            f" (expected residuals {ra:.2f} -> {rc:.2f} %: {math.sqrt(max(ra ** 2 - rc ** 2, 0.0)):.2f} % better, "
            f"the two estimates' errors {math.sqrt(ra ** 2 + rc ** 2):.2f} %)")
        again = (a, c) in made_again
        log(f"[gain] {os.path.basename(a)} -> {os.path.basename(c)}: {d:.2f} % rms apart{why}"
            + (" - its micrographs are made again" if again else " - its micrographs are kept"))
    if used and any(f in res for f in used):        # (the kept micrographs' gains: compared at the next estimate)
        new["residuals"] = {f: res[f] for f in used if f in res}
        try:
            _write_json(record_path(job), new)
        except OSError:
            pass
    return out, used


def _drop_files(project, old: dict, new: dict, used: set = frozenset()):
    """An earlier estimate's gain files that neither the new one nor a kept micrograph names (`used`)."""
    keep = {s["file"] for g in new.get("groups", []) for s in g["segments"]} | set(used)
    keep |= {g.get("maps_file") for g in new.get("groups", [])}
    for g in old.get("groups", []):
        for f in [s["file"] for s in g["segments"]] + ([g["maps_file"]] if g.get("maps_file") else []):
            if f not in keep:
                try:
                    os.remove(project.abs(f))
                except OSError:
                    pass


def _segment(rec: dict, group: str | None, movie_id: int, project, frames=None) -> dict | None:
    """The segment of a group whose gain a movie takes: by its place in acquisition order; a movie between the last
    sampled movie before a change and the first after it goes to the side its own frames match (with frames)."""
    g = next((x for x in rec.get("groups", []) if x["key"] == group), None)
    if g is None:
        return None
    segs = g["segments"]
    if len(segs) == 1:
        return segs[0]
    p = _ordered(project)[1].get(int(movie_id))
    if p is None:
        return segs[-1]
    for ci, c in enumerate(g["changes"]):
        if p <= c["pos_from"]:
            return segs[ci]
        if p < c["pos_to"]:
            return segs[ci + (_classify(rec, g, ci, frames, project) if frames is not None else 0)]
    return segs[-1]


def _classify(rec, g, ci, frames, project) -> int:
    """0 / 1: the side of change ci a movie's own frames match (side_score of its deviation map)."""
    from . import preprocess as pp
    try:
        fa = project.abs(g["maps_file"])            # (by the file itself, as _gain_files: two projects' jobs share
        try:                                         # relative names; a file written again is read again)
            mk = (fa, os.stat(fa).st_mtime_ns)
        except OSError:
            mk = (fa, None)
        with _est_lock:
            mp = _maps_files.get(mk)
        if mp is None:
            with np.load(fa) as z:
                mp = {k: z[k] for k in z.files}
            with _est_lock:
                _maps_files[mk] = mp
                while len(_maps_files) > 4:              # (the latest few: one job's maps, or a few jobs')
                    del _maps_files[next(iter(_maps_files))]
        L = tuple(mp[f"{g['key']}_c{ci}_left{h}"].astype(np.float32) for h in (0, 1))
        R = tuple(mp[f"{g['key']}_c{ci}_right{h}"].astype(np.float32) for h in (0, 1))
        mb = int(g.get("map_bin") or 1)
        S = block_sum(gpu.exact(pp._frame_sum(frames, gpu.default())), mb)     # (float64: on the CPU for MPS)
        d = rel_dev(S, S > 0, _map_win(mb)).cpu().numpy().astype(np.float32)
        return int(side_score(d, L, R) >= 0.5)
    except Exception:                                    # noqa: BLE001 - by position then (the earlier side)
        return 0


def movie_gain(project, job, mv: dict, frames, log=print) -> tuple[np.ndarray, str, dict]:
    """(gain at the frames' shape as motion correction reads them - flip_y applied -, its file, {gain_group,
    gain_segment, gain_version}) for one movie of a MotionCtf job with gain estimate. A frame shape the estimate has
    no gain for (a mode its sample did not hold) is estimated now from that shape's movies."""
    rec = read_record(job)
    if rec is None or not _files_ok(project, rec):
        rec = ensure(project, job, log)
    flip = bool(job.params.get("flip_y"))
    gk = _shape_key(frames.shape[-2:])
    if not any(g["key"] == gk for g in rec["groups"]):
        rec = _add_group(project, job, gk, log)
    raw = frames[:, ::-1] if flip else frames                # (the record is in the movies' own row order)
    seg = _segment(rec, gk, int(mv["id"]), project, frames=raw)
    f = seg["file"]
    fa = project.abs(f)                                      # (cached by the file itself: two projects' jobs share
    try:                                                     # relative names; a file written again is read again)
        stamp = os.stat(fa).st_mtime_ns
    except OSError:
        stamp = None
    key = (fa, stamp, flip)
    with _est_lock:
        if key not in _gain_files:
            for k in [k for k in _gain_files if k[0] != "base"][:-4]:
                _gain_files.pop(k, None)
            g = _load_gain(project.abs(f))
            from . import preprocess as pp
            _gain_files[key] = pp.keep_gain(np.ascontiguousarray(g[::-1]) if flip else g)
        g = _gain_files[key]
    grp = next(x for x in rec["groups"] if x["key"] == gk)
    with _est_lock:
        sk = (fa, stamp, "sample")
        if sk not in _gain_files:
            _gain_files[sk] = set(int(i) for i in grp.get("sample") or [])
        sampled = int(mv["id"]) in _gain_files[sk]
    return g, f, dict(gain_group=gk, gain_segment=seg["index"], gain_version=rec.get("version"), gain_sampled=sampled)


def _add_group(project, job, gk: str, log) -> dict:
    """An estimate for a frame shape the sample did not hold: that shape's movies (found by their headers) estimated
    on their own and added to the job's record."""
    with _lock(job):
        rec = read_record(job)
        if any(g["key"] == gk for g in rec["groups"]):
            return rec
        mv = project.movies(project.ancestor(job, "Import"))
        ids = [int(r["id"]) for r in mv.to_dict("records") if _header_key(r["path"], job.params) == gk]
        if len(ids) < GAIN_MIN_MOVIES:
            raise ValueError(f"no estimated gain for frames of {gk} px, and too few such movies ({len(ids)}) for one")
        log(f"[gain] frames of {gk} px were not in the estimate's sample: their gain from {len(ids)} such movies")
        part = estimate(project, job, ids, log, int(rec.get("version", 1)), write=False)
        rec = dict(rec, groups=rec["groups"] + [g for g in part["groups"] if g["key"] == gk])
        _write_json(record_path(job), rec)
        _figure(project, job, rec, log)
        return rec


def expected_residual(job) -> float | None:
    """The largest expected residual (%) of a job's estimated gains, None without an estimate."""
    rec = read_record(job)
    v = [s["info"].get("residual_pct") for g in (rec or {}).get("groups", []) for s in g["segments"]]
    v = [x for x in v if x is not None]
    return max(v) if v else None


def summary(project, job) -> tuple[dict | None, list[str]]:
    """(summary key gain_estimated, warnings) of a MotionCtf job with gain estimate."""
    rec = read_record(job)
    if rec is None:
        return None, []
    warns, groups = [], []
    for g in rec.get("groups", []):
        segs = [dict(file=s["file"], movies=s["movies"], first_movie=s["first_movie"], last_movie=s["last_movie"],
                     **{k: s["info"].get(k) for k in ("pattern_pct", "pixel_noise_pct", "residual_pct",
                                                      "counts_per_pixel", "poisson_pct", "defects")})
                for s in g["segments"]]
        groups.append(dict(shape=g["key"], movies=g["movies"], segments=segs,
                           changes=[dict(first_movie=c["first_movie"], between=c["between"], ratio=c["ratio"], z=c["z"])
                                    for c in g["changes"]]))
        for c in g["changes"]:
            a, b = _stems(project, c["between"])
            warns.append(f"the detector's fixed pattern changed during the session (frames {g['key']} px) between {a} "
                         f"and {b} - a re-gain or a detector change: one gain is estimated for each segment (gain card)")
    res = [s["residual_pct"] for g in groups for s in g["segments"] if s.get("residual_pct") is not None]
    noise = [s["pixel_noise_pct"] for g in groups for s in g["segments"] if s.get("pixel_noise_pct") is not None]
    return dict(movies_used=rec.get("movies_used"), movies_available=rec.get("movies_available"), groups=groups,
                segments=sum(len(g["segments"]) for g in groups), version=rec.get("version"), order=rec.get("order"),
                base=rec.get("base") or None, residual_pct=max(res) if res else None,
                pixel_noise_pct=max(noise) if noise else None, seconds=rec.get("seconds")), warns


def _stems(project, ids):
    out = []
    for i in ids:
        try:
            out.append(project.movie(int(i))["stem"])
        except (KeyError, ValueError, LookupError, TypeError):
            out.append(str(i))
    return out
