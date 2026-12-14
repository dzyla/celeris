# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particles vs resolution (job ParticleCurve): the Rosenthal-Henderson plot of a refinement, measured.

Random subsets of a refinement's particles are reconstructed at their fixed poses across a log-spaced ladder of counts.
Each count's 1/d^2 (d from the fractional FSC 0.143 crossing, maputil.fsc_crossing) against ln N is a line of slope
m = 2 / B (Rosenthal & Henderson 2003: ln N = B / (2 d^2) + c). The job reports B with its uncertainty, how straight the
curve is, and the particles a table of target resolutions would take, each marked as interpolation or extrapolation.

What keeps the curve honest:
    - one mask (the full set's, or the user's) and the same corrected masked FSC, symmetry and box for every subset: a mask
      that changes with N would bend the curve;
    - a particle stays in the half it was aligned in, each half keeps its share of every subset;
    - several seeded draws per count, so a point shows its spread;
    - a count enters the fit only if every draw crossed below `nyquist_margin` x Nyquist and finer than `low_res_a`; the
      points left out are listed with the reason;
    - N counts particles (uids): the copies of a symmetry-expanded particle, in SymExpand's rows or a symmetry-expanded
      Subtract stack's images, are one particle and go together. Asymmetric units = N x asu_per_particle: only the line's
      intercept moves with them, B does not.

The accumulators are running sums. A draw is a random order of the particles, a ladder step inserts only the particles new
at that count (backproject(into=)) and every point solves a copy (Volume.solve completes the x = 0 plane in place, so a
solved accumulator must never be inserted into again), so a draw costs one pass of its largest count however many
counts it has; tests check the sum against a direct reconstruction of the same subset. The full set is reconstructed once,
first, for the mask. A pool of K disjoint groups shared between the draws (insert once, sum any subset) would cost one pass
in all, but needs K ~ N / N_min pairs of accumulators, 96 b^3 bytes each pair (~100 GB at box 300 for 38 groups): left out.
Memory: two running accumulators and one solving copy at a time, 1.1 GB + ~235 b^3 bytes at pad 2 (ab.refine_pad).

The poses of every subset were found with all particles, which keeps a small subset's map better than a refinement of
that subset alone could be. refine_subsets (off by default) refines the first draw's subsets locally, each half from its
own half map of that subset, to measure the size of this effect on a dataset (it stays a lower bound: they start at those
poses). FIXED_POSES_NOTE says what it found.

    j = particle_curve_job(project, particles=ref, poses=None, s=ParticleCurveSettings())
    run_particle_curve(project, j)
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .jobspec import params_of, settings_of
from .maputil import fsc_crossing
from .plotstyle import T, grid_y, plt, themed, title, warnings_text
from .project import CLASS_JOBS, Job, Project, logged

TARGETS_A = (8.0, 6.0, 5.0, 4.0, 3.5, 3.0, 2.5)      # the table's target resolutions (+ the user's target_a)
THRESHOLD = 0.143
MIN_FIT_COUNTS = 3                                   # counts it takes to fit a line
STRAIGHT_RATIO, FLAT_RATIO = 0.7, 0.25               # slope of the high-N part / low-N part: flattening below, flat below
SIGNIFICANT = 2.0                                    # ... when the two slopes differ by this many standard errors
LAST_GAIN = 0.5                                      # a last doubling gaining under this share of what the line says: flattening

# measured with refine_subsets: beta-gal (5,143) 250 particles 3.82 A fixed, 4.09 refined, B 115 +- 3 vs 98 +- 3; HCN1 (39,352)
# 5,465 particles 5.85 vs 6.68 A, 10,553 4.66 vs 5.97, B 233 +- 25 vs 221 +- 37
# (the size of the effect: 0.3 A at 250 particles on beta-gal, about 1 A at 400 - 10,000 on HCN1; B 115 -> 98 A^2 on
# beta-gal, within its error on HCN1)
FIXED_POSES_NOTE = ("Fixed poses: every subset keeps the poses found with all particles, so small subsets read finer than "
                    "a refinement of those subsets alone would, and the curve is optimistic at small particle counts. "
                    "Refine a subset on its own to measure the effect on these data.")
COUNT_NOTE = "N counts particles as given (after duplicates are removed), not asymmetric units or symmetry copies."


@dataclass
class ParticleCurveSettings:
    sym: str = ""                   # point-group symmetry imposed on every subset's map, the same for all; empty: the
                                    # symmetry of the job the poses come from (C1 for symmetry-expanded poses)
    classes: tuple = ()             # poses from a job with classes: only the particles of these 1-based classes ("job:class"
                                    # sets it); empty: all of them
    mask: str = "auto"              # the one mask of every FSC: "auto" (made once from the full set's map, as Reconstruct),
                                    # "none" (the soft particle sphere), a MaskCreate job or .mrc path
    target_a: float = 0.0           # a target resolution (A) added to the table of predicted particle numbers; 0: none
    n_counts: int = 8               # particle counts on the ladder, log-spaced up to the full set
    min_particles: int = 0          # smallest count; 0: automatic (1 % of the set, at least 250)
    draws: int = 3                  # random subsets per count (the full set has one)
    seed: int = 0                   # the random subsets (and the half split when the poses carry none)
    max_res_a: float = 0.0          # images and maps to Nyquist here (keeps the box within memory); 0: 0.75 x the
                                    # resolution of the job the poses come from, never finer than the particles' Nyquist
    low_res_a: float = 10.0         # counts crossing coarser than this (A) stay out of the fit: below it the spectrum of a
                                    # protein is not the falling exponential the line assumes
    nyquist_margin: float = 0.85    # counts crossing above this share of Nyquist stay out of the fit: the FSC is capped
                                    # there, and an interpolated crossing near the box's edge is not a measurement
    refine_subsets: bool = False    # also refine the first draw's subsets locally (each from its own half maps): measures
                                    # how much the fixed poses flatter small subsets. Costs refine_iters local
                                    # refinements per count
    refine_iters: int = 6           # iterations of each such refinement
    refine_perturb_deg: float = 3.0  # ... each starts from poses moved at random by about this (and shifts by half that in
                                    # A) with its maps low-passed to 8 A at least. Without it the poses do not move (beta-gal:
                                    # median 0.06 deg): a subset's reference holds those same poses, so nothing is measured
    pose_defocus: bool = True       # the poses job holds per-particle defocus (TemplateMatch): use it, as Reconstruct
    pad: int = 0                    # padding of the 3D spectra: 0 automatic (2 if it fits the GPU, else 1), 1 or 2
    diameter_a: float = 0.0         # particle diameter for the sphere / mask (0: from the extraction)
    gpus: str = "auto"              # GPUs: "auto" or a list like "0,2"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto, on, off


# ------------------------------------------------------------------------------------------------- ladder and draws
def ladder(n: int, n_counts: int = 8, min_particles: int = 0) -> list[int]:
    """Log-spaced particle counts from the smallest to n (always there), without repeats."""
    lo = int(min_particles) if min_particles else max(250, n // 100)
    lo = max(2, min(lo, n))
    k = max(2, int(n_counts))
    return sorted({int(round(v)) for v in np.exp(np.linspace(math.log(lo), math.log(n), k))} | {int(n)})


def particle_units(uid_rows: np.ndarray, half_rows: np.ndarray):
    """The particles behind pose rows: (per-row particle index, per-particle half). A particle whose rows lie in both
    half sets would join the halves: refused."""
    uids, unit = np.unique(np.asarray(uid_rows, np.int64), return_inverse=True)
    h = np.asarray(half_rows, np.int64)
    lo = np.full(len(uids), 2, np.int64)
    hi = np.full(len(uids), -1, np.int64)
    np.minimum.at(lo, unit, h)
    np.maximum.at(hi, unit, h)
    if (lo != hi).any():
        raise ValueError(f"{int((lo != hi).sum())} particles have copies in both half sets: subsets of them would join "
                         f"the two halves")
    return unit, lo


def draw_levels(half_units: np.ndarray, counts: list[int], draw: int, seed: int = 0) -> np.ndarray:
    """One draw: for each particle the first ladder step (index into counts) whose subset holds it. Random order within
    each half, every count takes its share from each half, so subsets are nested and the halves stay in proportion."""
    rng = np.random.default_rng([int(seed) + 11, int(draw)])
    h = np.asarray(half_units)
    n = len(h)
    level = np.zeros(n, np.int64)
    for k in (0, 1):
        idx = np.flatnonzero(h == k)
        order = idx[rng.permutation(len(idx))]
        want = [_share(c, len(idx), n) for c in counts]
        prev = 0
        for lv, w in enumerate(want):
            w = max(w, prev)
            level[order[prev:w]] = lv
            prev = w
        level[order[prev:]] = len(counts)       # (never: the last count is the full set when it is given)
    return level


def _share(count: int, in_half: int, n: int) -> int:
    return min(in_half, max(1, int(round(count * in_half / n))))


# ---------------------------------------------------------------------------------------------------------- the fit
def _ols(x, y) -> dict:
    """y = m x + c with the slope's standard error from the residuals (0 with two points)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    m = float(((x - xm) * (y - ym)).sum() / sxx) if sxx > 0 else 0.0
    c = ym - m * xm
    res = y - (m * x + c)
    df = len(x) - 2
    s = math.sqrt(float((res ** 2).sum()) / df) if df > 0 else 0.0
    tss = float(((y - ym) ** 2).sum())
    return dict(m=m, c=c, se_m=s / math.sqrt(sxx) if sxx > 0 else 0.0, s=s, xm=float(xm), ym=float(ym), sxx=sxx,
                r2=1 - float((res ** 2).sum()) / tss if tss > 0 else 1.0)


def _draw_slopes(table: dict, use: list[int]) -> np.ndarray:
    """The slope of each draw over the counts use (the full set shared)."""
    out = []
    for d in range(table["n_draws"]):
        x, y = [], []
        for n in use:
            v = table["y"][n]
            if len(v) == 1:
                x.append(math.log(n))
                y.append(v[0])
            elif d < len(v):
                x.append(math.log(n))
                y.append(v[d])
        if len(x) >= 2:
            out.append(_ols(x, y)["m"])
    return np.asarray(out, float)


def _slope_se(table: dict, use: list[int], line: dict) -> float:
    """Standard error of a slope: the scatter about the line and the draws' spread, added in quadrature."""
    sl = _draw_slopes(table, use)
    se_d = float(sl.std(ddof=1)) / math.sqrt(len(sl)) if len(sl) > 1 else 0.0
    return math.sqrt(line["se_m"] ** 2 + se_d ** 2)


OTHER_FSC = "measured by another FSC than the full set (mask too tight for the mask correction)"


def fit_curve(points: list[dict], box_a: float, box: int, low_res_a: float = 10.0, nyquist_margin: float = 0.85) -> dict:
    """The line through a curve. points: dict(n, draw, shell (fractional crossing)[, source]). A count is used when
    every draw crossed inside the limits and was measured by the same FSC as the largest count (source "masked" /
    "unmasked": the corrected masked FSC, or its unmasked fallback for a mask too tight for the mask correction - which
    of the two came back depends on the subset's noise, and the two are not one scale); rows say which were left out
    and why. Returns the counts' rows, the slope m, B = 2 / m
    with its standard error (None without a positive slope or with < MIN_FIT_COUNTS counts), and the slopes of the low-N
    and high-N parts (the middle count in both when their number is odd)."""
    nyq_k = box / 2.0
    lim_k = nyquist_margin * nyq_k
    counts = sorted({int(p["n"]) for p in points})
    table = dict(y={}, n_draws=max(1, max((sum(p["n"] == c for p in points) for c in counts), default=1)))
    rows = []
    src_full = {p.get("source", "masked") for p in points if p["n"] == counts[-1]} if counts else set()
    for c in counts:
        ks = np.array([p["shell"] for p in points if p["n"] == c], float)
        ds = box_a / np.maximum(ks, 1e-6)
        y = 1.0 / ds ** 2
        table["y"][c] = list(y)
        why = ""
        if {p.get("source", "masked") for p in points if p["n"] == c} != src_full:
            why = OTHER_FSC
        elif (ks >= lim_k).any():
            why = "near Nyquist"
        elif (ds > low_res_a).any():
            why = "too low resolution"
        rows.append(dict(n=c, d_a=float(box_a / math.sqrt(float(np.mean(ks ** 2)))), d_min_a=float(ds.min()),
                         d_max_a=float(ds.max()), d_each_a=[float(v) for v in ds], y=float(y.mean()),
                         y_sd=float(y.std(ddof=1)) if len(y) > 1 else 0.0, draws=len(ks), used=not why, excluded=why))
    use = [r["n"] for r in rows if r["used"]]
    out = dict(rows=rows, used_counts=use, left_out=[dict(n=r["n"], d_a=r["d_a"], why=r["excluded"]) for r in rows if not r["used"]],
               low_res_a=low_res_a, nyquist_a=2 * box_a / box, nyquist_limit_a=box_a / lim_k, m=None, b_a2=None, b_se_a2=None)
    if len(use) < MIN_FIT_COUNTS:
        out["why_no_fit"] = (f"only {len(use)} of {len(rows)} counts crossed between {low_res_a:g} A and "
                             f"{box_a / lim_k:.2f} A; a line needs {MIN_FIT_COUNTS}")
        return out
    y_of = {r["n"]: r["y"] for r in rows}
    x = [math.log(n) for n in use]
    line = _ols(x, [y_of[n] for n in use])
    se = _slope_se(table, use, line)
    out.update(m=line["m"], c=line["c"], se_m=se, r2=line["r2"], s=line["s"], xm=line["xm"], ym=line["ym"], sxx=line["sxx"],
               n_fit=len(use), y_lo=min(y_of[n] for n in use), y_hi=max(y_of[n] for n in use))
    if line["m"] > 0:
        out["b_a2"] = 2.0 / line["m"]
        out["b_se_a2"] = 2.0 * se / line["m"] ** 2
    else:
        out["why_no_fit"] = "1/d^2 does not rise with the number of particles over these counts"
    if len(use) >= 4:
        h = (len(use) + 1) // 2
        for name, part in (("low", use[:h]), ("high", use[-h:])):
            ln = _ols([math.log(n) for n in part], [y_of[n] for n in part])
            out[f"{name}_n"] = dict(counts=part, m=ln["m"], c=ln["c"], se_m=_slope_se(table, part, ln), xm=ln["xm"], ym=ln["ym"],
                                    b_a2=2.0 / ln["m"] if ln["m"] > 0 else None)
    return out


def predict(fit: dict, d_a: float, line: dict | None = None) -> float | None:
    """ln N at resolution d on the fitted line (or on line, one of its parts); None without a positive slope."""
    ln = line or fit
    m = ln.get("m")
    if not m or m <= 0:
        return None
    return (1.0 / d_a ** 2 - ln["c"]) / m


def target_table(fit: dict, n_full: int, targets=TARGETS_A, target_a: float = 0.0, nyquist_a: float | None = None) -> list[dict]:
    """Per target: N on the whole line with a +- 2 standard error range, N on the line of the high-N part, and whether
    the target is inside the measured range (interpolation) or outside it (extrapolation; never a measurement). Standard
    targets coarser than the smallest subset are left out (the data pass them at once). nyquist_a: the particles' own
    (past it: not reachable with these images, whatever N); default this job's box."""
    if not fit.get("m") or fit["m"] <= 0:
        return []
    m, se_m, n_fit = fit["m"], fit["se_m"], fit["n_fit"]
    hi = fit.get("high_n")
    out = []
    nyq = float(nyquist_a or fit["nyquist_a"])
    for d in sorted({float(v) for v in targets} | ({float(target_a)} if target_a else set()), reverse=True):
        y = 1.0 / d ** 2
        if y < fit["y_lo"] and d != float(target_a or 0):
            continue
        ln = predict(fit, d)
        se = math.sqrt((fit["s"] ** 2 / n_fit + (y - fit["ym"]) ** 2 * (se_m / m) ** 2)) / m
        ln_hi = predict(fit, d, hi) if hi else None
        out.append(dict(d_a=d, user=bool(target_a) and d == float(target_a), n=_exp(ln), n_lo=_exp(ln - 2 * se), n_hi=_exp(ln + 2 * se),
                        log10_n=round(ln / math.log(10), 2), n_high_part=_exp(ln_hi) if ln_hi is not None else None,
                        times_full=_exp(ln - math.log(n_full)),
                        kind="interpolation" if fit["y_lo"] <= y <= fit["y_hi"] else "extrapolation",
                        beyond_nyquist=d < nyq))
    return out


def _exp(v: float) -> float:
    return float(math.exp(min(v, 600.0)))


def _big(n: float) -> str:
    """A particle number in words a person can read."""
    if n >= 1e12:
        return f"{n:.1e}"
    if n >= 1e9:
        return f"{n / 1e9:.3g} billion"
    if n >= 1e6:
        return f"{n / 1e6:.3g} million"
    return f"{int(round(n, -2 if n >= 1000 else 0)):,}"


def _last_gain(fit: dict) -> dict | None:
    """The last doubling inside the fit: what it gained in 1/d^2 as a share of what the line says, and the shortfall in
    standard errors (the draws' spread at the count below it)."""
    rows = [r for r in fit["rows"] if r["used"]]
    if not fit.get("m") or fit["m"] <= 0 or len(rows) < 3:
        return None
    n1 = rows[-1]["n"]
    if rows[0]["n"] > n1 / 2:
        return None
    x = [math.log(r["n"]) for r in rows]
    x0 = math.log(n1 / 2)
    gain = rows[-1]["y"] - float(np.interp(x0, x, [r["y"] for r in rows]))
    want = fit["m"] * math.log(2)
    i = max(0, int(np.searchsorted(x, x0)) - 1)
    se = max(rows[i]["y_sd"], rows[min(i + 1, len(rows) - 1)]["y_sd"]) / math.sqrt(max(1, rows[i]["draws"]))
    return dict(share=gain / want, shortfall_se=(want - gain) / se if se > 0 else None)


def straightness(fit: dict) -> dict:
    """How straight the fitted curve is: slope(high N) / slope(low N) and what the last doubling gained against the line.
    label straight / flattening / flat / steepening / unknown, and a plain sentence."""
    lo, hi = fit.get("low_n"), fit.get("high_n")
    out = _straightness(lo, hi)
    gain = _last_gain(fit)
    if gain is not None:
        out["last_gain_share"] = gain["share"]
        clear = gain["shortfall_se"] is None or gain["shortfall_se"] >= SIGNIFICANT
        if clear and gain["share"] < LAST_GAIN and out["label"] in ("straight", "steepening", "unknown"):
            out["label"] = "flattening"
            out["text"] = (f"The curve flattens at its high end: the last doubling of the particles gained only "
                           f"{100 * max(gain['share'], 0):.0f} % of what the line through the counts predicts. Each new particle "
                           f"now helps less, so the extrapolations of the whole line are too hopeful. Flexibility, junk or mixed "
                           f"states are the usual causes; cleaning or classifying may gain more than collecting.")
    return out


def _straightness(lo, hi) -> dict:
    if not lo or not hi:
        return dict(label="unknown", ratio=None, significance=None,
                    text="Too few counts in the fit to say whether the curve is straight.")
    se = math.sqrt(lo["se_m"] ** 2 + hi["se_m"] ** 2)
    diff = lo["m"] - hi["m"]
    sig = abs(diff) / se if se > 0 else None
    ratio = hi["m"] / lo["m"] if lo["m"] > 0 else None
    clear = sig is None or sig >= SIGNIFICANT
    if lo["m"] <= 0:
        label, text = "unknown", "The curve does not rise over the low counts in the fit, so its shape says little."
    elif ratio < STRAIGHT_RATIO and clear:
        if ratio < FLAT_RATIO:
            label = "flat"
            text = ("The curve is flat at high N: extra particles are not helping. More data of the same kind will not "
                    "buy resolution; look at what limits the map first (flexibility, junk, mixed states, pose errors).")
        else:
            label = "flattening"
            text = ("The curve flattens at high N: each new particle helps less than the first ones did, so the "
                    "extrapolations of the whole line are too hopeful. Flexibility, junk or mixed states are the usual "
                    "causes; cleaning or classifying may gain more than collecting.")
    elif ratio > 1 / STRAIGHT_RATIO and clear:
        label = "steepening"
        text = ("The curve steepens at high N: the small subsets read finer than the line through the large ones, as "
                "fixed poses make them. Trust the high-N slope for extrapolation.")
    else:
        label = "straight"
        text = ("The curve is straight within its scatter: over these counts, particles buy resolution at a steady "
                "rate, so more of the same data should keep helping as the line says.")
    return dict(label=label, ratio=ratio, significance=sig, text=text)


def last_doubling(fit: dict) -> dict | None:
    """What the last doubling of the particles did, from the measured curve (interpolated in ln N), beside what the line
    says it should do."""
    rows = fit["rows"]
    if len(rows) < 2:
        return None
    n1 = rows[-1]["n"]
    if rows[0]["n"] > n1 / 2:
        return None
    y1 = rows[-1]["y"]
    y0 = float(np.interp(math.log(n1 / 2), [math.log(r["n"]) for r in rows], [r["y"] for r in rows]))
    out = dict(n_from=int(n1 // 2), n_to=int(n1), d_from_a=1 / math.sqrt(y0), d_to_a=1 / math.sqrt(y1))
    if fit.get("m") and fit["m"] > 0:
        y = y1 - fit["m"] * math.log(2)
        if y > 0:
            out["line_d_from_a"] = 1 / math.sqrt(y)
    return out


# ------------------------------------------------------------------------------------------------------- the figure
@themed
def curve_figure(path: str, fit: dict, tag: str = "", refined: dict | None = None, target: dict | None = None,
                 warnings: list | None = None):
    """1/d^2 against ln N: every draw, the counts' means with their spread, the fit line, points left out of the fit
    marked, the slopes of the low-N and high-N parts; the right axis reads Angstroms."""
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=False)
    fig.subplots_adjust(left=0.11, right=0.9, top=0.84, bottom=0.12)
    rows = fit["rows"]
    col = T.series[0]
    for used, label in ((True, "each draw"), (False, "left out of the fit")):
        xs = [math.log(r["n"]) for r in rows if r["used"] == used for _ in r["d_each_a"]]
        ys = [1 / d ** 2 for r in rows if r["used"] == used for d in r["d_each_a"]]
        if xs:
            ax.scatter(xs, ys, s=18 if used else 30, marker="o" if used else "x", color=col if used else T.series[1],
                       alpha=0.55 if used else 0.95, linewidths=0 if used else 1.3, label=label, zorder=3)
    xr = [math.log(r["n"]) for r in rows]
    for r in rows:
        x = math.log(r["n"])
        ax.plot([x, x], [1 / r["d_max_a"] ** 2, 1 / r["d_min_a"] ** 2], color=col if r["used"] else T.series[1], lw=1.2, alpha=0.8,
                zorder=2)
    ax.plot(xr, [r["y"] for r in rows], "o", ms=5.5, color=T.ink, label="mean per count", zorder=4)
    x_hi = max(xr)
    y_top = max(r["y"] for r in rows)
    if fit.get("m"):
        x0 = min(math.log(n) for n in fit["used_counts"])
        x1 = max(math.log(n) for n in fit["used_counts"])
        ax.plot([x0, x1], [fit["m"] * v + fit["c"] for v in (x0, x1)], "-", color=T.series[2], lw=2.0,
                label=(f"fit: B {fit['b_a2']:.0f} ± {fit['b_se_a2']:.0f} Å²" if fit.get("b_a2") else "fit"), zorder=5)
        x2 = x1 + 1.2
        if target and fit["m"] > 0:
            xt = math.log(max(target["n"], 1.0))
            if x1 < xt <= x1 + math.log(1000):
                x2 = xt
                ax.plot([xt], [1 / target["d_a"] ** 2], "D", ms=7, color=T.series[3], zorder=6,
                        label=f"target {target['d_a']:g} Å: {_big(target['n'])} ({target['kind']})")
                y_top = max(y_top, 1 / target["d_a"] ** 2)
        if x2 > x1:
            ax.plot([x1, x2], [fit["m"] * v + fit["c"] for v in (x1, x2)], "--", color=T.series[2], lw=1.2, label="the line extrapolated",
                    zorder=2)
            y_top = max(y_top, fit["m"] * x2 + fit["c"])
            x_hi = x2
        for key_, ls, lab in (("low_n", ":", "low-N part"), ("high_n", "-.", "high-N part")):
            p = fit.get(key_)
            if p:
                xa, xb = math.log(p["counts"][0]), math.log(p["counts"][-1])
                bt = f"B {p['b_a2']:.0f} Å²" if p.get("b_a2") else "no slope"
                ax.plot([xa, xb], [p["m"] * v + p["c"] for v in (xa, xb)], ls, color=T.ink2, lw=1.2, zorder=4,
                        label=f"{lab}: {bt}")
    if refined:
        rr = refined["rows"]
        ax.plot([math.log(r["n"]) for r in rr], [r["y"] for r in rr], "s--", ms=5, color=T.series[3], lw=1.0,
                label="subsets refined" + (f": B {refined['b_a2']:.0f} Å²" if refined.get("b_a2") else ""), zorder=4)
    x_lo = min(xr) - 0.25
    x_hi += 0.25
    y_lim = 1.08 * y_top
    # the limits of the fit
    ylo = 1 / fit["low_res_a"] ** 2
    yhi = 1 / fit["nyquist_limit_a"] ** 2
    ax.plot([x_lo, x_hi], [ylo, ylo], ":", color=T.ink3, lw=0.9, zorder=1)
    ax.text(x_lo + 0.03, ylo, f" {fit['low_res_a']:g} Å: fit's low-resolution limit", fontsize=7.5, color=T.ink3, va="bottom")
    if yhi <= y_lim:
        ax.plot([x_lo, x_hi], [yhi, yhi], ":", color=T.ink3, lw=0.9, zorder=1)
        ax.text(x_lo + 0.03, yhi, f" {fit['nyquist_limit_a']:.2f} Å: too near Nyquist for the fit", fontsize=7.5, color=T.ink3, va="bottom")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0, y_lim)
    ticks = [n for e in range(1, 13) for n in (10 ** e, 3 * 10 ** e) if x_lo <= math.log(n) <= x_hi]
    if len(ticks) < 3:
        ticks = sorted(set(ticks) | {r["n"] for r in rows[:: max(1, len(rows) // 3)]})
    ax.set_xticks([math.log(n) for n in ticks])
    ax.set_xticklabels([_tick(n) for n in ticks])
    ax.set_xlabel("particles N (ln N on a linear axis)")
    ax.set_ylabel("1/d² (1/Å²)")
    grid_y(ax)
    ax.legend(loc="lower right", fontsize=8)
    ax2 = ax.twinx()
    ax2.plot([x_lo, x_hi], [y_lim, y_lim], alpha=0)     # (plots.js draws an axes only with a mark in it)
    ax2.set_ylim(0, y_lim)
    ds = [d for d in (30, 20, 15, 12, 10, 8, 7, 6, 5, 4.5, 4, 3.5, 3.2, 3, 2.8, 2.6, 2.4, 2.2, 2, 1.8, 1.6, 1.5, 1.4, 1.2, 1)
          if 1 / d ** 2 <= y_lim]
    kept = []                                          # from the finest down: coarse ones crowd at the bottom (30 / 20 / 15 / 12 A
    for d in reversed(ds):                             # on top of each other)
        if not kept or 1 / kept[-1] ** 2 - 1 / d ** 2 >= 0.045 * y_lim:
            kept.append(d)
    ds = kept[::-1]
    ax2.set_yticks([1 / d ** 2 for d in ds])
    ax2.set_yticklabels([f"{d:g}" for d in ds])
    ax2.set_ylabel("resolution d (Å)")
    ax2.spines["right"].set_visible(True)
    head = f"Particles vs resolution · B {fit['b_a2']:.0f} ± {fit['b_se_a2']:.0f} Å²" if fit.get("b_a2") \
        else "Particles vs resolution · no line fitted"
    title(fig, head, f"{tag} · fixed poses, one mask · corrected masked FSC 0.143 (fractional crossing)")
    warnings_text(fig, list(warnings or []))
    fig.savefig(path)
    plt.close(fig)


def _tick(n: int) -> str:
    return f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:g}k" if n >= 1e3 else str(n)


# -------------------------------------------------------------------------------------------------------- reconstruct
class _Curve:
    """A set of images at fixed poses and what reconstructing a subset of them takes: running half accumulators per
    draw, a copy symmetrised and solved per point, the fractional FSC crossing in one mask."""

    def __init__(self, clf, img, A, t, half, ctf_rows, sym, pad, log=print):
        from . import abinitio as ab
        self.clf, self.A, self.t, self.half, self.ctf_rows = clf, A, t, half, ctf_rows
        self.idx = torch.as_tensor(img)
        self.sym, self.pad, self.gc, self.log = sym, pad, pad == 1, log
        self.dev, self.b, self.box_a = clf.dev, clf.bmax, clf.box_a
        self.ops = ab.symmetry_ops(sym).to(self.dev)
        self.resample = len(self.ops) > 1 and pad >= 2 and ab.SYM_RESAMPLE      # (else inserted at every operator)
        self.seconds = dict(insert=0.0, solve=0.0, fsc=0.0)
        self.last_source = "masked"         # which FSC the last crossing() read (masked / unmasked fallback)

    def running(self, n: int = 2) -> list:
        """Empty accumulators for a draw's running sums: one per value of half (two halves; sieve.py: four quarters)."""
        from . import abinitio as ab
        vols = [ab.Volume(self.b, self.dev, pad=self.pad, ft=torch.zeros(0, device=self.dev), grid_correct=self.gc)
                for _ in range(n)]
        for v in vols:
            v.clear()
        return vols

    def insert(self, vols: list, rows: np.ndarray, weight=None):
        """Add these pose rows' images to the running sums (weight -1: take them out again, sieve.py)."""
        from .reconstruct import backproject
        if not len(rows):
            return
        t0 = time.perf_counter()
        r = torch.as_tensor(rows)
        backproject(self.clf, self.idx[r], self.A[r], self.t[r], self.half[r], "C1" if self.resample else self.sym,
                    self.b, pad=self.pad, grid_correct=self.gc, ctf_p=None if self.ctf_rows is None else self.ctf_rows[r],
                    into=vols, weight=weight)
        self.seconds["insert"] += time.perf_counter() - t0

    def half_maps(self, vols: list, groups=None):
        """The real half maps of running sums: each solved on a copy, so the sums can go on (solve completes the x = 0
        plane in place, and inserting after that would count it twice). groups: per map the indices of the sums added
        for it (sieve.py: a half = its two quarters)."""
        from . import abinitio as ab
        from .reconstruct import solve_halves
        t0 = time.perf_counter()
        out = []
        for g in (groups or [(i,) for i in range(len(vols))]):
            v = vols[g[0]]
            w = ab.Volume(self.b, self.dev, pad=self.pad, ft=torch.zeros(0, device=self.dev), grid_correct=self.gc)
            w.acc, w._open = v.acc.clone(), any(vols[i]._open for i in g)
            for i in g[1:]:
                w.acc += vols[i].acc
            if self.resample:
                w.symmetrize(self.ops)
            solve_halves([w])
            w.free_acc()
            out.append(w.real())
            w.ft = None
        self.seconds["solve"] += time.perf_counter() - t0
        return out

    def crossing(self, h1, h2, mask) -> float:
        """The shell (fractional) where this subset's corrected masked FSC falls below 0.143."""
        from . import abinitio as ab
        t0 = time.perf_counter()
        f = ab.corrected_masked_fsc(h1, h2, mask)
        # which FSC came back (last_source): FSC bridge rule 2's unmasked fallback is another measurement than the
        # masked one, and depends on the subset's noise - fit_curve leaves such a count out of the line
        self.last_source = "unmasked" if (ab.fsc_info_of(f) or {}).get("source") == "unmasked" else "masked"
        k = fsc_crossing(f.nan_to_num(0).cpu().numpy(), THRESHOLD)
        self.seconds["fsc"] += time.perf_counter() - t0
        return float(k)

    def refine(self, rows: np.ndarray, h1, h2, mask, res_a: float, iters: int, perturb_deg: float = 0.0, seed: int = 0):
        """Local refinement of these rows from their own half maps (low-passed to 8 A at least), starting from poses moved
        at random by ~perturb_deg. Returns the refined half maps and the median angle (deg) to the poses they came from."""
        from . import abinitio as ab
        r = torch.as_tensor(rows)
        A0, t0 = self.A[r].clone(), self.t[r].clone()
        g = torch.Generator().manual_seed(int(seed) + 7)
        if perturb_deg > 0:
            axis = torch.randn(len(r), 3, generator=g)
            axis = axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-9)
            ang = torch.deg2rad(torch.tensor(float(perturb_deg))) * torch.randn(len(r), generator=g)
            K = torch.zeros(len(r), 3, 3)
            K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
            K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = axis[:, 2], -axis[:, 1], axis[:, 0]
            sa, ca = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
            A0 = (torch.eye(3)[None] + sa * K + (1 - ca) * (K @ K)) @ A0
            t0 = t0 + 0.5 * float(perturb_deg) * torch.randn(len(r), 2, generator=g)
        out = ab.refine_particles(self.clf, self.idx[r], A0, t0, [(h1, h2)], sym=self.sym, n_iter=int(iters),
                                  res_start=max(float(res_a), 8.0), box=self.b, half=self.half[r], solvent_mask=mask, pad=self.pad,
                                  grid_correct=self.gc, subpixel=True, log=lambda *a, **k: None)
        vols = out[-1][0]
        maps = [v.real() for v in vols]
        cosang = (((out[1].detach().cpu() * self.A[r].cpu()).sum((1, 2)) - 1) / 2).clamp(-1, 1)
        for v in vols:
            v.free_acc()
        return maps, float(torch.rad2deg(torch.arccos(cosang)).median())


def _pose_ctf(clf, img, poses, use: bool, log):
    """Reconstruct's per-particle defocus (TemplateMatch's poses): CTF rows for the pose rows, or None."""
    if not use or "defocus_u" not in poses or "defocus_v" not in poses:
        return None
    idx = torch.as_tensor(img)
    rows = clf.ctf_p[idx].clone().float()
    du, dv = np.asarray(poses["defocus_u"], np.float32), np.asarray(poses["defocus_v"], np.float32)
    ok = torch.as_tensor(np.isfinite(du) & np.isfinite(dv) & (du > 0) & (dv > 0))
    rows[ok, 0] = torch.as_tensor(du)[ok]
    rows[ok, 1] = torch.as_tensor(dv)[ok]
    if "defocus_angle" in poses:
        rows[ok, 2] = torch.as_tensor(np.asarray(poses["defocus_angle"], np.float32))[ok]
    log(f"[curve] per-particle defocus of the poses job for {int(ok.sum()):,} of {len(rows):,} rows")
    return rows


def resolve_sym(project: Project, s, q: Job) -> str:
    """The symmetry every subset gets: the settings', else the poses job's own (C1 when its rows are symmetry copies, or
    the group would be counted twice). Not detected: it is whatever the user chose for that job."""
    from . import jobs as jb
    from .jobinputs import _sym_from
    if str(s.sym or "").strip():
        return str(s.sym).strip().upper()
    if q.type == "SymExpand" or (q.type == "Subtract" and str(q.params.get("sym_expand") or "C1").upper() != "C1"):
        return "C1"
    return _sym_from(project, {"poses": q.id}, jb.registry()) or "C1"


def particle_curve_job(project: Project, particles, poses, s: ParticleCurveSettings, label: str = "") -> Job:
    """particles: the particle images, or a refinement (its particles and poses); poses: the job whose 3D poses are used
    (default: the particles job's). Same input conventions as Reconstruct."""
    from .jobinputs import holds
    from .jobs import mask_jobs
    from .reconstruct import default_poses
    p = project.job(particles)
    q = project.job(poses) if poses not in (None, "", 0) else default_poses(project, p)
    if q is None:
        raise ValueError(f"Particles vs resolution needs poses: {p.name} has none (give a refinement or another job with "
                         f"3D poses)")
    if "poses" not in holds(project, q):
        raise ValueError(f"{q.name} holds no 3D poses")
    if q.type == "ImportParticles" and q.status == "finished" and "rot" not in project.table(q, "particles").columns:
        raise ValueError(f"{q.name} has no 3D poses (its input had none)")
    if int(s.draws) < 1 or int(s.n_counts) < 3:
        raise ValueError("at least 1 draw per count and 3 counts")
    if not 0.3 <= float(s.nyquist_margin) <= 1.0:
        raise ValueError(f"nyquist_margin {s.nyquist_margin}: a share of Nyquist, 0.3 - 1")
    sym = resolve_sym(project, s, q)
    ins = [p, q] + mask_jobs(project, s.mask)
    ins = [j for i, j in enumerate(ins) if j.id not in [x.id for x in ins[:i]]]
    tag = f"{sym}_from{q.id:03d}" + (f"_cls{'-'.join(str(k) for k in s.classes)}" if s.classes else "")
    return project.new_job("ParticleCurve", dict(params_of(s), sym=sym, particles=p.id, poses=q.id), ins, label or tag)


def guinier_b(project: Project, qj: Job, classes=()) -> dict | None:
    """The map's Guinier B (Sharpen's, its fit to the map's amplitudes) when the poses' refinement has one: in-job
    sharpening, or the newest finished Sharpen job of it. A different number from this job's B, kept apart."""
    from .jobs import map_job
    mj = map_job(project, qj)
    sh = project.summary_of(mj).get("sharpened") or {}
    if len(classes) == 1 and isinstance(sh, dict):
        sh = sh.get(str(classes[0])) or {}
    if isinstance(sh, dict) and isinstance(sh.get("b_factor"), (int, float)):
        f = sh.get("guinier_fit") or {}
        return dict(b_a2=abs(float(sh["b_factor"])), job=mj.name, b_lower_a2=_abs(f.get("b_lower")), b_upper_a2=_abs(f.get("b_upper")))
    if classes:
        return None
    jobs = project.jobs("Sharpen")
    for r in reversed(list(jobs.itertuples())):
        if r.status != "finished":
            continue
        j = project.job(int(r.id))
        if j.params.get("refine") == mj.id:
            s = project.summary_of(j)
            b = s.get("b_factor_auto", s.get("b_factor"))
            if isinstance(b, (int, float)):
                return dict(b_a2=abs(float(b)), job=j.name)
    return None


def _abs(v):
    return abs(float(v)) if isinstance(v, (int, float)) else None


def full_set(project: Project, curve, mask_setting, diam: float, log=print, record: dict | None = None, rf=None,
             like=None):
    """Every row reconstructed once: its half maps, the one mask of every later point ("auto": made from this map as
    Reconstruct does; "none": the particle sphere; a MaskCreate job / .mrc) and the full set's fractional crossing.
    Returns (h1, h2, mask, mask source, crossing shell). record (dict): the automatic mask's check (jobs.report_mask).
    like: the map (job) the poses go with - a given mask is placed against it (jobs.load_mask)."""
    from . import abinitio as ab
    from .jobs import report_mask, solvent_mask_arg
    from .maputil import resolution_from_fsc
    b, box_a, dev = curve.b, curve.box_a, curve.dev
    apix = box_a / b
    full = curve.running()
    curve.insert(full, np.arange(len(curve.idx)))
    h1, h2 = curve.half_maps(full)
    for v in full:
        v.free_acc()
    del full
    sph = ab.sphere_mask(b, diam / 2 / apix, 3.0, dev)
    res_sph = resolution_from_fsc(ab.fsc_maps(h1 * sph, h2 * sph), box_a)
    # (subtract.images_frame) a MaskCreate job / .mrc: placed once about the region's centre, as the reconstruction is
    sm = solvent_mask_arg(project, mask_setting, b, apix, [0.5 * (h1 + h2) * sph], res_sph, diam, log=log, like=like,
                          rf=rf)
    mask_source = "auto"
    if isinstance(sm, str):                          # "auto": from this map, noise from its half maps (Refine3D's)
        try:
            rec = {} if record is None else record
            mask = report_mask(0.5 * (h1 + h2) * sph, apix, res_sph, h1, h2, diam, record=rec, log=log).float()
            if rec.get("kind") != "auto":
                mask_source = f"auto ({rec.get('kind')})"
        except Exception as e:                       # noqa: BLE001 - too noisy for a mask: the sphere
            log(f"[curve] no solvent mask ({e}): the particle sphere")
            mask, mask_source = sph, "sphere"
    elif sm is None:
        mask, mask_source = sph, "sphere"
    else:
        mask, mask_source = torch.as_tensor(sm).to(dev).float(), str(mask_setting)
    return h1, h2, mask, mask_source, curve.crossing(h1, h2, mask)


# ------------------------------------------------------------------------------------------------------------ the job
@logged
def run_particle_curve(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from .engine import release_cache
    from .jobs import _posed_particles, map_job, session_3d
    job = project.job(job)
    s = settings_of(job, ParticleCurveSettings)
    t_start = time.perf_counter()
    pj, qj = project.job(job.params["particles"]), project.job(job.params["poses"])
    src, poses, t0, half, n_dup, dist, img = _posed_particles(project, job, pj, qj, tuple(s.classes), log,
                                                              expand=qj.type not in CLASS_JOBS, with_img=True)
    warnings = []
    uid_rows = src.parts["celUid"].to_numpy(np.int64)[img]
    half_from = "poses"
    if half is None:
        half_from = "random"
        uu, inv = np.unique(uid_rows, return_inverse=True)
        half = (np.random.default_rng(int(s.seed) + 1).permutation(len(uu)) % 2)[inv]
        warnings.append(f"{qj.name} carries no half sets: a new random split, whose halves share the poses' history, so "
                        f"every crossing here can read too fine")
        log(f"[curve] half sets: a random split (seed {s.seed}); {qj.name} has none")
    half = np.asarray(half, np.int64)
    unit, half_units = particle_units(uid_rows, half)
    n = len(half_units)
    if min((half_units == 0).sum(), (half_units == 1).sum()) < 20:
        raise ValueError(f"{n} particles, {int((half_units == 0).sum())} / {int((half_units == 1).sum())} in the two half "
                         f"sets: too few for a curve")
    log(f"[curve] {n:,} particles ({len(img):,} pose rows, {len(np.unique(img)):,} images) of {pj.name} at the poses of "
        f"{qj.name}; half sets {int((half_units == 0).sum()):,} / {int((half_units == 1).sum()):,}")
    # images only to the band the curve can use
    sf = project.summary_of(map_job(project, qj)) if qj.status == "finished" else {}
    poses_res = sf.get("resolution_solvent_mask_a") or sf.get("resolution_a")
    max_res = float(s.max_res_a) or (0.75 * float(poses_res) if poses_res else 0.0)
    max_res = max(max_res, 2.0 * src.apix)
    ses, clf, _ = session_3d(project, job, src, s.diameter_a, max_res, s.gpus, log,
                             footprint=dict(local_reg=False))     # (its own peak, as its pad below)
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    capped = getattr(clf, "box_capped", None)
    apix = box_a / b
    diam = clf.p.diameter_a
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                           torch.as_tensor(poses["psi"])).float()
    t = torch.as_tensor(t0).float()
    from .subtract import frame_note, images_frame
    rf = images_frame(project, pj, qj, apix, b)     # a re-centring Subtract's images: the region's frame
    if rf is not None:
        t = rf.shifts(A, t)
        log(f"[curve] {frame_note(rf, qj)}")
    ctf_rows = _pose_ctf(clf, img, poses, s.pose_defocus, log)
    # (peak: two running accumulators, a copy, a solved spectrum, real()'s slabs = 1.1 GB + ~235 b^3 bytes at pad 2, as
    # Reconstruct; refine_subsets runs refine_particles too: both under refine_peak)
    pad = int(s.pad) if s.pad else ab.refine_pad(b, 1, dev)
    sym = str(job.params.get("sym") or s.sym or "C1").upper()
    curve = _Curve(clf, img, A, t, torch.as_tensor(half), ctf_rows, sym, pad, log=log)
    n_ops = len(curve.ops)
    rows_per_particle = len(img) / n
    counts = ladder(n, s.n_counts, s.min_particles)
    draws = max(1, int(s.draws))
    log(f"[curve] {sym}, box {b} at {apix:.4f} A/px (Nyquist {2 * apix:.2f} A), pad {pad}; counts "
        f"{', '.join(f'{c:,}' for c in counts)}; {draws} draw{'s' if draws > 1 else ''} per count")

    # the full set first: its crossing, the one mask of every point
    mask_rec = {}
    h1, h2, mask, mask_source, full_k = full_set(project, curve, s.mask, diam, log, record=mask_rec, rf=rf,
                                                     like=qj)
    ab._save_mrc(job.out("mask.mrc"), mask, apix)
    mask_share = float(mask.mean())
    mask_id = hashlib.sha1(mask.detach().cpu().numpy().tobytes()).hexdigest()[:12]
    points = [dict(n=n, draw=0, shell=full_k, d_a=box_a / max(full_k, 1e-6), source=curve.last_source)]
    log(f"[curve] all {n:,} particles: {box_a / max(full_k, 1e-6):.2f} A (mask {mask_source}, {100 * mask_share:.1f} % of the "
        f"box, {time.perf_counter() - t_start:.0f} s so far)")
    h_full = [h1.cpu(), h2.cpu()] if s.refine_subsets else None
    del h1, h2
    release_cache()

    # each draw's nested subsets: running sums, only the new particles inserted at each step
    refined_points, refine_rows, seconds_refine = [], [], 0.0
    for d in range(draws):
        level = draw_levels(half_units, counts, d, s.seed)
        lv_rows = level[unit]
        vols = curve.running()
        for lv, c in enumerate(counts[:-1]):
            curve.insert(vols, np.flatnonzero(lv_rows == lv))
            h1, h2 = curve.half_maps(vols)
            k = curve.crossing(h1, h2, mask)
            points.append(dict(n=c, draw=d, shell=k, d_a=box_a / max(k, 1e-6), source=curve.last_source))
            log(f"[curve] draw {d + 1} of {draws}: {c:,} particles {box_a / max(k, 1e-6):.2f} A "
                f"({time.perf_counter() - t_start:.0f} s)")
            if s.refine_subsets and d == 0:
                t1 = time.perf_counter()
                for v in vols:                       # room for the refinement
                    v.acc = v.acc.cpu()
                release_cache()
                rows = np.flatnonzero(lv_rows <= lv)
                maps, moved = curve.refine(rows, h1, h2, mask, box_a / max(k, 1e-6), s.refine_iters, s.refine_perturb_deg, s.seed)
                k2 = curve.crossing(maps[0], maps[1], mask)
                refined_points.append(dict(n=c, draw=0, shell=k2, d_a=box_a / max(k2, 1e-6), source=curve.last_source))
                refine_rows.append(dict(n=c, fixed_a=round(box_a / max(k, 1e-6), 3), refined_a=round(box_a / max(k2, 1e-6), 3),
                                        moved_deg=round(moved, 3)))
                log(f"[curve] ... refined: {box_a / max(k2, 1e-6):.2f} A, median {moved:.2f} deg from the full set's poses")
                del maps
                for v in vols:
                    v.acc = v.acc.to(dev)
                seconds_refine += time.perf_counter() - t1
            del h1, h2
            release_cache()
        for v in vols:
            v.free_acc()
        del vols
    if s.refine_subsets:
        t1 = time.perf_counter()
        hf = [x.to(dev) for x in h_full]
        maps, moved = curve.refine(np.arange(len(img)), hf[0], hf[1], mask, box_a / max(full_k, 1e-6), s.refine_iters, s.refine_perturb_deg, s.seed)
        k2 = curve.crossing(maps[0], maps[1], mask)
        refined_points.append(dict(n=n, draw=0, shell=k2, d_a=box_a / max(k2, 1e-6), source=curve.last_source))
        refine_rows.append(dict(n=n, fixed_a=round(box_a / max(full_k, 1e-6), 3), refined_a=round(box_a / max(k2, 1e-6), 3),
                                moved_deg=round(moved, 3)))
        log(f"[curve] ... all particles refined: {box_a / max(k2, 1e-6):.2f} A, median {moved:.2f} deg from the full set's poses")
        del maps, hf
        release_cache()
        seconds_refine += time.perf_counter() - t1
    ses.clf = clf = None
    curve.clf = None
    release_cache()

    # the line
    fit = fit_curve(points, box_a, b, s.low_res_a, s.nyquist_margin)
    straight = straightness(fit)
    table = target_table(fit, n, TARGETS_A, s.target_a, 2.0 * float(src.apix))
    last = last_doubling(fit)
    refined = None
    if refined_points:
        refined = fit_curve(refined_points, box_a, b, s.low_res_a, s.nyquist_margin)
    lim = fit["nyquist_limit_a"]
    if fit["rows"][-1]["excluded"] == "near Nyquist":
        warnings.append(f"The full set crossed at {fit['rows'][-1]['d_a']:.2f} A, too near Nyquist ({2 * apix:.2f} A) to count: its "
                        f"points are out of the fit. Set a finer max_res_a (more memory) to measure them.")
    other = [r["n"] for r in fit["rows"] if r["excluded"] == OTHER_FSC]
    if other or fit["rows"] and points[0].get("source") == "unmasked":
        warnings.append((f"The count{'s' if len(other) > 1 else ''} {', '.join(f'{c:,}' for c in other)} "
                         f"{'were' if len(other) > 1 else 'was'} measured by another FSC than the full set and left "
                         f"out of the line: " if other else "The full set was measured by the unmasked FSC: ")
                        + "the mask is too tight for the mask correction at some noise levels (the corrected FSC then "
                          "falls back to the unmasked one, a coarser scale). Use a looser mask.")
    if fit.get("why_no_fit"):
        warnings.append(f"No line fitted: {fit['why_no_fit']}.")
    if straight["label"] in ("flattening", "flat"):
        warnings.append(straight["text"])
    if qj.params.get("helical_rise_a") or pj.params.get("filament_width_a"):
        warnings.append("Helical particles: these maps are without the screw symmetry the refinement imposed, and "
                        "overlapping segments count as separate particles, so this B is not comparable with single-particle ones.")
    from . import validation as vl
    carried = vl.carried(project, qj)
    if carried and carried.get("status") == "compromised":
        warnings.append(f"The poses' half-set record says: {carried.get('summary')}")
    target = next((r for r in table if r["user"]), None) or next((r for r in table if r["kind"] == "extrapolation"), None)
    tag = f"{job.name} · {n:,} particles · {sym}"
    curve_figure(job.out("particle_curve.png"), fit, tag, refined=refined, target=target)
    _write_csv(job.out("curve.csv"), points, refined_points)
    gu = guinier_b(project, qj, tuple(s.classes))
    summ = dict(particles=int(n), pose_rows=int(len(img)), images=int(len(np.unique(img))), asu_per_particle=round(n_ops * rows_per_particle, 3),
                asymmetric_units=int(round(n * n_ops * rows_per_particle)), sym=sym, poses=qj.name, particles_job=pj.name,
                classes=list(s.classes), halves=half_from, half_counts=[int((half_units == 0).sum()), int((half_units == 1).sum())],
                duplicates_removed=int(n_dup), duplicate_distance_a=round(dist, 1), apix=round(apix, 4), box=int(b), pad=pad,
                nyquist_a=round(2 * apix, 3), mask=mask_source, mask_share=round(mask_share, 4), mask_id=mask_id,
                full_set_resolution_a=round(box_a / max(full_k, 1e-6), 3), poses_resolution_a=poses_res,
                b_a2=_round(fit.get("b_a2"), 1), b_se_a2=_round(fit.get("b_se_a2"), 1), slope=_round(fit.get("m"), 6),
                r2=_round(fit.get("r2"), 4),
                b_low_n_a2=_round((fit.get("low_n") or {}).get("b_a2"), 1), b_high_n_a2=_round((fit.get("high_n") or {}).get("b_a2"), 1),
                straightness=straight["label"], slope_ratio=_round(straight["ratio"], 3), slope_difference_se=_round(straight["significance"], 2),
                last_gain_share=_round(straight.get("last_gain_share"), 3),
                straightness_text=straight["text"], counts_used=fit["used_counts"], left_out=_rounded(fit["left_out"]),
                fit_limits_a=[round(lim, 2), s.low_res_a], rows=_rounded(fit["rows"]), targets=table, target_a=s.target_a, last_doubling=_rounded(last),
                guinier=gu, note_fixed_poses=FIXED_POSES_NOTE, note_count=COUNT_NOTE, draws=draws, seconds_insert=round(curve.seconds["insert"], 1),
                seconds_solve=round(curve.seconds["solve"], 1), seconds_fsc=round(curve.seconds["fsc"], 1),
                figures=["particle_curve.png"], poses_validation=carried, seconds=round(time.perf_counter() - t_start, 1),
                warnings=warnings)
    from .jobs import solvent_mask_summary
    solvent_mask_summary(summ, mask_rec)
    from .refinecore import box_capped_summary
    box_capped_summary(summ, capped, box_a)
    from .frames import frame_of, stamp
    fr_ = rf.record(project) if rf is not None else frame_of(project, qj)
    if fr_:                 # a region's frame: recorded, mask.mrc's header origin set (it opens on the consensus map)
        summ["frame"] = fr_
        stamp(job, fr_)
    if fit.get("why_no_fit"):
        summ["why_no_fit"] = fit["why_no_fit"]
    if refined is not None:
        summ["refined"] = dict(rows=refine_rows, b_a2=_round(refined.get("b_a2"), 1), b_se_a2=_round(refined.get("b_se_a2"), 1),
                               slope=_round(refined.get("m"), 6), iters=int(s.refine_iters), perturb_deg=s.refine_perturb_deg, seconds=round(seconds_refine, 1),
                               counts_used=refined["used_counts"])
    if fit.get("b_a2"):
        log(f"[curve] B {fit['b_a2']:.0f} +- {fit['b_se_a2']:.0f} A^2 from {len(fit['used_counts'])} counts; {straight['label']}; "
            f"low-N / high-N parts B {_txt(summ['b_low_n_a2'])} / {_txt(summ['b_high_n_a2'])} A^2")
    project.set_status(job, "finished", summ)
    release_cache()
    return summ


def _round(v, k):
    return None if v is None else round(float(v), k)


def _txt(v) -> str:
    return "-" if v is None else f"{v:.0f}"


def _rounded(v):
    """Summary tables to a sensible number of digits."""
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_rounded(x) for x in v]
    if isinstance(v, float):
        return round(v, 5)
    return v


def _write_csv(path: str, points: list[dict], refined: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        f.write("mode,particles,draw,shell,resolution_a\n")
        for mode, pts in (("fixed", points), ("refined", refined)):
            for p in sorted(pts, key=lambda q: (q["n"], q["draw"])):
                f.write(f"{mode},{p['n']},{p['draw']},{p['shell']:.4f},{p['d_a']:.4f}\n")


def key(s: dict) -> str:
    if s.get("b_a2") is None:
        return "no line fitted" if s else ""
    se = s.get("b_se_a2")
    return f"B {s['b_a2']:.0f}" + (f" ± {se:.0f}" if se is not None else "") + f" Å² · {s.get('straightness', '')}"


def spec():
    """The ParticleCurve entry of jobs.registry()."""
    from .jobs import _IMPORTED, _PARTICLES, _POSES_CLS, _TM
    from .jobspec import Input, JobSpec
    return JobSpec("ParticleCurve", "particles vs resolution: random subsets reconstructed at fixed poses in one mask; 1/d^2 against "
                   "ln N gives the Rosenthal-Henderson B, how straight the curve is, and the particles a target resolution takes",
                   ParticleCurveSettings,
                   (Input("particles", _PARTICLES, kind="particles",
                          doc="the particle images (an alignment job: its particles and poses; one class of it)"),
                    Input("poses", _POSES_CLS + _IMPORTED + _TM, optional=True, kind="poses",
                          doc="the 3D poses, matched by particle uid (default: the particles job's)")),
                   particle_curve_job, run_particle_curve, key=key, figures=("particle_curve.png",), holds=())
