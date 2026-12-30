# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Indexing of helical power spectra: candidate helical symmetries (rise, twist, point group about the axis) from the
layer lines of the summed power spectra of filament segments (helspectra.py), before any 3D map exists.

    lines = observed_lines(lg, dk, radius_a=90)          # lg: a stored log10 sum-of-power-spectra plane, axis vertical
    r = index_lines(lines, IndexSettings(rise_min_a=1, rise_max_a=30), res_a=8)
    r["families"][0]["generator"]                        # dict(rise_a, twist_deg, sym, score, explained, ...)
    r["families"][0]["coarse"]                           # coarse operators k x generator usable at res_a, each with
                                                         # its k fine candidates

The model (Klug, Crick & Wyckoff 1958; Diaz, Rice & Stokes 2010): a helix of subunits with rise p (A) and twist
Delta-phi (deg) has, in the Fourier transform of its projection, layer lines at heights

    Z(n, m) = n / P + m / p,      P = 360 p / Delta-phi (the pitch of the 1-start helix), n, m integers,

each line holding the Bessel function J_n(2 pi r R) of the subunits at radius r: its first maximum lies at
2 pi r R1 ~ x_n (x_n = the first zero of J_n', x_1 = 1.84, x_10 = 11.8, ~ n + 0.81 n^(1/3)). Only orders n that are
multiples of k occur with Ck symmetry about the axis. A power spectrum is the sum over azimuths and both sides of the
filament, so |n| and |Delta-phi| are measured, not their signs (the hand is not determined from 2D).

Steps:

1. Observed lines (observed_lines): the plane over its ring median (helspectra.plane), folded over +-Z and +-R (a
   power spectrum is centrosymmetric and J_n^2 even); per row Z the mean of the strongest tenth of its pixels, minus a
   running median over Z, in units of its robust sd; local maxima at z >= z_min are the lines (Z refined by a
   parabola). Per line its R profile over the rows beside it and R1 = its first maximum from the meridian (at least
   half its highest): x = 2 pi r_out R1 bounds the lowest Bessel order the line can hold (orders whose x_n exceeds
   1.15 x + one Fourier pixel cannot peak that close to the meridian). r_out = the filament's outer radius (from the
   class average's profile across the axis, or the Pick job's filament width).
2. Lattice (index_lines): every (p, |Delta-phi|, Ck) is scored by how well its lines explain the observed ones:
   + w_i for an observed line i matched (|Z(n, m) - Z_i| within 0.75 Fourier pixel) by an allowed order (multiple of
   k, within the line's bound), w_i = its z (at most 12); - 0.5 w_med per predicted low-order line (|n| <= 2, the
   meridional n = 0 lines included) below the highest observed line that is not observed; - 0.1 w_med per predicted
   line not observed (low orders included: an unseen low-order line costs 0.6 w_med in all) (|n| up to the highest order any observed line allows): a simpler lattice first. Candidates come
   from the strongest lines (every (n, m) assignment of the three strongest off-meridian lines gives Delta-phi at each
   rise: a = (Z_i - m / p) / n, exactly; a meridional line gives the rise m / Z_i), are scored exactly and refined
   by local grids at finer steps.
3. Families: a candidate whose screw is k x a better candidate's (or the reverse: the better one is the coarser) is
   listed in its family; each family gets its coarse operators (coarse_operators): k x generator, twist wrapped to
   (-180, 180], for the smallest k whose rise k p is coarser than the resolution given (a map's, or the data's), and
   the k up to the axial repeat with the smallest |k Delta-phi| (k subunits in about an integer number of turns:
   TMV's 16 x (1.408 A, 22.03 deg) = 22.5 A / -7.5 deg, 49 x = 69 A / -0.5 deg) - each with its k fine candidates
   (k p / k, (k Delta-phi + 360 m) / k, m = 0 .. k-1), which a HelicalSearch on a finer map scores (its coarse_*
   settings).

Read the result as a short list to try, not an answer: a power spectrum shows a few lines, several lattices can explain
them, and the Bessel bound depends on where the mass sits radially (r_out is an upper bound). TMV and MAVS numbers:
docs/wiki/helicalsearch.md "Indexing the power spectra".
"""
from __future__ import annotations

import json
import math
import os
import re
import warnings
from dataclasses import dataclass

import numpy as np

from .jobspec import stated_point_group                  # noqa: F401 - the stated group (also read from here)

TOL_PX = 0.75           # an observed line matches a predicted one within this many Fourier pixels
W_MAX = 12.0            # an observed line's weight: its z, at most this
LOW_ORDER = 2           # predicted lines of |n| <= this that are not observed are penalised ...
LOW_PENALTY = 0.5       # ... by this x the median weight
LINE_PENALTY = 0.1      # every other predicted line not observed, x the median weight
RADIUS_FRAC = 0.92      # the high orders' lines come from the outermost mass: at this x the outer radius ...
RADIUS_TOL = 0.05       # ... a candidate whose orders imply another radius loses the median weight per 5 % ...
RADIUS_CAP = 1.5        # ... at most this x the median weight
RADIUS_MIN_ORDER = 8    # (only lines of orders >= this: their first maximum is the outermost mass; a low order can
                        # come from inner mass when the outer terms interfere)


@dataclass
class IndexSettings:
    rise_min_a: float = 1.0         # rise range (A per subunit)
    rise_max_a: float = 30.0        # ...
    point_group: str = "C1"         # the point group about the axis, stated by the user (C1, C2, ...; a Dn indexes
                                    # as its Cn): only its lattices are generated - the group is never searched
    radius_a: float = 0.0           # the filament's outer radius (A); 0: from the class average (else the Pick's width)
    z_min: float = 3.5              # observed lines: at least this many robust sd above the running median
    n_lines: int = 14               # the strongest this many lines are used
    max_order: int = 30             # Bessel orders considered
    n_candidates: int = 12          # candidates kept (before families)
    distinct_lines: bool = False    # predicted lines counted by position (score_lattices distinct;
                                    # opt-in)
    max_seed_points: int = 0        # > 0: an index whose seed grid (seed_points) is larger is refused - the dashboard's
                                    # route sets it (a request's rise range and point groups set the work), a job not


# --------------------------------------------------------------------------------------------- Bessel orders
_XN: np.ndarray | None = None


def bessel_first_max(n_max: int = 60) -> np.ndarray:
    """x_n: the first maximum of |J_n(x)| (x_0 = 0, then the first zero of J_n')."""
    global _XN
    if _XN is None or len(_XN) <= n_max:
        from scipy.special import jnp_zeros
        _XN = np.array([0.0] + [float(jnp_zeros(n, 1)[0]) for n in range(1, max(n_max, 60) + 1)])
    return _XN


def order_range(r1: float, radius_a: float, dk: float, max_order: int, inner_frac: float = 0.5) -> tuple[int, int]:
    """The Bessel orders whose first maximum can lie at R1 (1/A) on a filament of outer radius radius_a, the mass of
    that line between inner_frac x radius_a and radius_a (R1 measured to a Fourier pixel): (n_min, n_max)."""
    xn = bessel_first_max(max_order)[:max_order + 1]
    px = 2.0 * math.pi * radius_a * dk
    x = 2.0 * math.pi * radius_a * r1
    hi = np.flatnonzero(xn <= 1.15 * x + px + 1e-9)
    lo = np.flatnonzero(xn >= inner_frac * (x - px) - 1e-9)
    n_hi = int(hi.max()) if len(hi) else 0
    n_lo = int(lo.min()) if len(lo) else n_hi
    return (max(1, min(n_lo, n_hi)) if x > px else 0), n_hi


# --------------------------------------------------------------------------------------------- 1. observed lines
def fold(a: np.ndarray) -> np.ndarray:
    """A centred plane (P, P; rows Z, columns R, centre P // 2) folded to (Z >= 0, R >= 0): nanmean of the four
    quadrants."""
    P = a.shape[-1]
    c = P // 2
    d = np.arange(min(c, P - c))
    p, m = c + d, c - d
    q = np.stack([a[np.ix_(p, p)], a[np.ix_(m, p)], a[np.ix_(p, m)], a[np.ix_(m, m)]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(q, 0)


def filament_radius(avg: np.ndarray, apix: float) -> float:
    """The outer radius (A) of a class average with its axis vertical: where the profile across the axis (columns, the
    median removed, both sides averaged) first falls below 5 % of its peak going out from its highest point (the
    edge of the projected density; TMV's 2D classes: 77 A of its 90 A - the CTF and the mask round the edge off, so the
    Pick job's filament width is preferred when there is one)."""
    a = np.asarray(avg, np.float64)
    p = a.mean(0)
    c = len(p) // 2
    n = min(c, len(p) - c)
    if n < 2:                                           # (a degenerate image: no profile across the axis)
        return 0.25 * a.shape[-1] * apix
    q = 0.5 * (p[c:c + n] + p[c - np.arange(n)])
    q = q - np.median(p)
    if q.max() <= 0:
        return 0.25 * a.shape[-1] * apix
    i0 = int(np.argmax(q))
    out = np.flatnonzero(q[i0:] < 0.05 * q.max())
    return float((i0 + (out[0] if len(out) else n - 1 - i0)) * apix)


DENSE_PCT = 20          # observed_lines(dense=True): the background's running percentile
DENSE_MIN = 4           # a map's side views: the dense rule when the plain one finds fewer lines than this


def observed_lines(lg: np.ndarray, dk: float, radius_a: float, z_min: float = 3.5, max_order: int = 30,
                   r_max: float | None = None, bg: bool = True, dense: bool = False) -> list[dict]:
    """The layer lines of a log10 power-spectrum plane (P, P) with the filament axis vertical (rows = Z): dicts
    Z (1/A), spacing_a (1/Z), z (strength in robust sd), r1 (1/A: the first maximum from the meridian), r_peak (the
    highest), meridional, n_max (step 1 of the module docstring), strongest first. dense: the background a running
    20th percentile and the rows' noise from the residuals below their median only (a map's side views: every layer
    line of the repeat is there, a third of the rows are lines; a running median and a two-sided spread count them as
    background and noise - TMV's helical map 033 read 0 lines)."""
    from .helspectra import plane
    a = plane(lg, bg, r_max) if bg else np.asarray(lg, np.float64)
    q = fold(a)                                           # (Z, R) >= 0
    nz, nr = q.shape
    prof = np.full(nz, np.nan)
    for i in range(nz):
        v = q[i, :]
        v = v[np.isfinite(v)]
        if len(v) >= 8:
            k = max(2, len(v) // 10)
            prof[i] = np.mean(np.partition(v, len(v) - k)[-k:])
    ok = np.isfinite(prof)
    if ok.sum() < 20:
        return []
    from scipy.ndimage import median_filter
    pf = np.where(ok, prof, np.nanmedian(prof))
    if dense:                                             # (lines in ~40 % of the rows lift a running median)
        from scipy.ndimage import percentile_filter
        base = percentile_filter(pf, DENSE_PCT, size=21, mode="nearest")
    else:
        base = median_filter(pf, size=21, mode="nearest")
    res = pf - base
    lo = 2                                                # the equator and its neighbour rows are not lines
    rr = res[lo:][ok[lo:]]
    med = np.median(rr)
    if dense and (rr < med).sum() >= 10:
        sd = 1.4826 * np.median(med - rr[rr < med]) or 1e-6
    else:
        sd = 1.4826 * np.median(np.abs(rr - med)) or 1e-6
    z = res / sd
    lines = []
    for i in range(lo + 1, nz - 1):
        if not ok[i] or z[i] < z_min or z[i] < z[i - 1] or z[i] < z[i + 1]:
            continue
        if i + 2 < nz and z[i] < z[i + 2] or z[i] < z[i - 2]:
            continue
        den = z[i - 1] - 2 * z[i] + z[i + 1]
        di = 0.5 * (z[i - 1] - z[i + 1]) / den if den < 0 else 0.0
        Z = (i + float(np.clip(di, -0.5, 0.5))) * dk
        rows = q[max(0, i - 1):i + 2]
        off = np.concatenate([q[max(0, i - 6):max(0, i - 3)], q[i + 4:i + 7]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = np.nanmean(rows, 0) - (np.nanmean(off, 0) if len(off) else 0.0)
        raw = np.nan_to_num(c, nan=0.0)
        c = np.convolve(raw, np.ones(3) / 3, mode="same")
        c[:3] = raw[:3]                                   # (near the meridian unsmoothed: J_1's zero at R = 0)
        cm = float(np.max(c)) if len(c) else 0.0
        if cm <= 0:
            continue
        r_peak = int(np.argmax(c))
        loc = [j for j in range(nr) if c[j] >= 0.5 * cm and (j == 0 or c[j] >= c[j - 1])
               and (j == nr - 1 or c[j] >= c[j + 1])]
        r1 = loc[0] if loc else r_peak
        merid = bool(raw[0] >= raw[1] >= raw[2] and raw[0] >= 0.5 * cm)
        lines.append(dict(Z=Z, spacing_a=round(1.0 / Z, 3), z=round(float(z[i]), 2), r1=r1 * dk, r_peak=r_peak * dk,
                          meridional=bool(merid),
                          **dict(zip(("n_min", "n_max"), (0, 0) if merid else
                                     order_range(r1 * dk, radius_a, dk, max_order)))))
    lines.sort(key=lambda l: -l["z"])
    return lines


# --------------------------------------------------------------------------------------------- 2. the lattice
def _wrap(t):
    return (np.asarray(t, np.float64) + 180.0) % 360.0 - 180.0


def score_lattices(lines: list[dict], dk: float, rise, twist, cn: int = 1, max_order: int = 30,
                   soft: bool = False, distinct: bool = False) -> dict:
    """Step 2's score of (rise, |twist|) arrays with Ccn: dict(score, explained (weight share of the observed lines
    matched), matched (L, n) bool, orders (L, n): each line's lowest order of the lattice (-1: none within the
    tolerance), predicted (lines of the lattice up to the highest observed one), missing (predicted, not observed)).

    A line is explained when the lattice puts a line there whose LOWEST order (the one that peaks nearest the meridian,
    so the one its first maximum R1 shows) lies in the line's range [n_min, n_max] (order_range); a lattice that puts
    a lower order there predicts the line's first maximum nearer the meridian than it is.

    distinct (opt-in, IndexSettings.distinct_lines): predicted lines are counted by position - several orders of the
    lattice landing within the tolerance of one another are one line. Without it each (order, m) is a line of its own,
    so a lattice whose orders coincide (a small twist: n twist / 360 rise within the tolerance for several n) is
    charged for the same unseen line several times."""
    r = np.asarray(rise, np.float64).reshape(-1)
    t = np.abs(np.asarray(twist, np.float64).reshape(-1))
    a = t / (360.0 * r)
    b = 1.0 / r
    L = len(lines)
    tol = TOL_PX * dk
    if not L or not len(r):                             # (no lines, or no candidates: nothing to score)
        z = np.zeros(len(r))
        return dict(score=z, explained=z, matched=np.zeros((0, len(r)), bool), orders=np.zeros((0, len(r)), int),
                    predicted=z, missing=z, missing_low=z)
    Zo = np.array([l["Z"] for l in lines])
    w = np.minimum(np.array([l["z"] for l in lines]), W_MAX)
    wm = float(np.median(w))
    n_hi = np.array([min(l["n_max"], max_order) for l in lines])
    n_lo = np.array([min(l.get("n_min", 0), max_order) for l in lines])
    zmax = float(Zo.max()) + 2 * dk
    orders = np.full((L, len(r)), -1, np.int64)
    best = np.full((L, len(r)), np.inf)
    top = int(min(max_order, max(n_hi.max(), LOW_ORDER) + 2))
    for n in range(0, top + 1, cn):                    # lowest order first: the first one landing is the line's
        for sgn in ((1,) if n == 0 else (1, -1)):
            x = Zo[:, None] - sgn * n * a[None, :]
            d = np.abs(x - b[None, :] * np.round(x / b[None, :]))
            new = (d <= tol) & (orders < 0)
            orders[new] = n
            best = np.where(new, d, best)
    inr = (orders >= n_lo[:, None]) & (orders <= n_hi[:, None])
    near = (orders >= 0) & ((orders == n_lo[:, None] - cn) | (orders == n_hi[:, None] + cn))
    if soft:
        h = np.exp(-0.5 * (np.where(orders >= 0, best, np.inf) / (0.5 * tol)) ** 2) * (inr + 0.3 * near)
    else:
        h = inr.astype(np.float64)
    explained = (w[:, None] * h).sum(0) / w.sum()
    # predicted lines up to zmax (|n| up to what any observed line allows); the low orders' ones not observed
    n_vis = int(max(n_hi.max(), LOW_ORDER))
    miss_low = np.zeros(len(r))
    npred = np.zeros(len(r))
    for n in range(0, n_vis + 1, cn):
        for sgn in ((1,) if n == 0 else (1, -1)):
            m_lo = np.ceil((1.5 * dk - sgn * n * a) / b)
            m_hi = np.floor((zmax - sgn * n * a) / b)
            npred += np.clip(m_hi - m_lo + 1, 0, None)
            if n > LOW_ORDER:
                continue
            for mm in range(int(m_lo.min()), int(m_hi.max()) + 1):
                Zp = sgn * n * a + mm * b
                ok = (mm >= m_lo) & (mm <= m_hi)
                seen = (np.abs(Zp[None, :] - Zo[:, None]) <= tol).any(0)
                miss_low += ok & ~seen
    if distinct:                   # (the unseen lines counted directly: two observed lines in one run left another
        npred, miss_low, miss = _distinct_lines(a, b, cn, n_vis, zmax, dk, tol, Zo)      # run unseen counted as seen)
    else:
        miss = np.clip(npred - (orders >= 0).sum(0), 0, None)
    score = (w[:, None] * h).sum(0) - LOW_PENALTY * wm * miss_low - LINE_PENALTY * wm * miss
    return dict(score=score, explained=explained, matched=inr, orders=orders, predicted=npred, missing=miss,
                missing_low=miss_low)


def _distinct_lines(a, b, cn: int, n_vis: int, zmax: float, dk: float, tol: float, Zo, chunk: int = 2000):
    """(predicted, missing low-order, missing) line counts per candidate (a = twist / 360 rise, b = 1 / rise) with the
    lines counted by position: the lattice's lines Z = +-n a + m b in (1.5 dk, zmax], n = 0 .. n_vis in steps of cn,
    merged when within tol of the one before (sorted); missing: the lines no observed line Zo is within tol of, of the
    ones holding an order <= LOW_ORDER (missing low-order) and of all."""
    C = len(a)
    npred, miss_low, miss = np.zeros(C), np.zeros(C), np.zeros(C)
    for i in range(0, C, chunk):
        aa, bb = a[i:i + chunk], b[i:i + chunk]
        Z, low = [], []
        for n in range(0, n_vis + 1, cn):
            for sgn in ((1,) if n == 0 else (1, -1)):
                m_lo = np.ceil((1.5 * dk - sgn * n * aa) / bb)
                m_hi = np.floor((zmax - sgn * n * aa) / bb)
                if not len(m_lo) or m_hi.max() < m_lo.min():
                    continue
                for mm in range(int(m_lo.min()), int(m_hi.max()) + 1):
                    ok = (mm >= m_lo) & (mm <= m_hi)
                    if ok.any():
                        Z.append(np.where(ok, sgn * n * aa + mm * bb, np.inf))
                        low.append(np.full(len(aa), n <= LOW_ORDER))
        if not Z:
            continue
        Z, low = np.stack(Z), np.stack(low)                       # (P, c): positions (inf: not predicted), low order
        o = np.argsort(Z, axis=0, kind="stable")
        Zs = np.take_along_axis(Z, o, 0)
        ls = np.take_along_axis(low, o, 0)
        fin = np.isfinite(Zs)
        first = fin.copy()                                          # the first of every run of lines within tol
        first[1:] &= (Zs[1:] - np.where(fin[:-1], Zs[:-1], -np.inf)) > tol
        npred[i:i + chunk] = first.sum(0)
        run = np.cumsum(first, 0) - 1                               # the run each position belongs to
        nrun = int(first.sum(0).max()) if first.size else 0
        seen = (np.abs(Zs[None] - np.asarray(Zo)[:, None, None]) <= tol).any(0) & fin
        cols = np.broadcast_to(np.arange(Zs.shape[1]), Zs.shape)
        has_low = np.zeros((max(nrun, 1), Zs.shape[1]), bool)
        any_seen = np.zeros_like(has_low)
        np.logical_or.at(has_low, (run[fin & ls], cols[fin & ls]), True)
        np.logical_or.at(any_seen, (run[seen], cols[seen]), True)
        miss_low[i:i + chunk] = (has_low & ~any_seen).sum(0)
        miss[i:i + chunk] = first.sum(0) - any_seen.sum(0)
    return npred, miss_low, miss


def _seeds(lines, dk, rise_range, cn, max_order):
    """Candidate (rise, |twist|) from the strongest lines (step 2 of the module docstring)."""
    lo, hi = rise_range
    Zo = [l for l in lines if not l["meridional"]][:3]
    zmax = max(l["Z"] for l in lines) + 2 * dk
    # rises: geometric steps small enough that the highest line moves < half the tolerance; plus the meridional ones
    step = 0.5 * TOL_PX * dk / zmax
    rises = np.exp(np.arange(math.log(lo), math.log(hi) + 1e-12, step))
    extra = []
    for l in lines:
        if l["meridional"]:
            for m in range(1, 1 + int(hi * l["Z"])):
                if lo <= m / l["Z"] <= hi:
                    extra.append(m / l["Z"])
    rises = np.concatenate([rises, np.array(extra)])
    R, T = [], []
    for l in Zo:
        n0 = max(cn, int(math.ceil(max(1, l.get("n_min", 1)) / cn)) * cn)
        for n in range(n0, min(l["n_max"], max_order) + 1, cn):
            # a = (Z - m b) / n for every m with 0 <= a <= b / 2 / ... (|twist| <= 180 / cn)
            for mm in range(-int(math.ceil(hi * zmax)) - 1, int(math.ceil(hi * zmax)) + 2):
                a = (l["Z"] - mm / rises) / n
                t = a * 360.0 * rises
                ok = (t >= 0) & (t <= 180.0 / cn + 1e-9)
                R.append(rises[ok])
                T.append(t[ok])
                a2 = (mm / rises - l["Z"]) / n                 # the line at Z = -n a + m b (the other sign of n)
                t2 = a2 * 360.0 * rises
                ok = (t2 >= 0) & (t2 <= 180.0 / cn + 1e-9)
                R.append(rises[ok])
                T.append(t2[ok])
    if not R:
        return np.zeros(0), np.zeros(0)
    R, T = np.concatenate(R), np.concatenate(T)
    # one per cell of (log rise, twist) at the steps' size
    key = np.stack([np.round(np.log(R) / step), np.round(T / 0.02)], 1)
    _, u = np.unique(key, axis=0, return_index=True)
    return R[u], T[u]


def seed_points(lines, dk, rise_range, cn, max_order) -> int:
    """How many (rise, twist) values _seeds computes for these lines: rises x orders x both signs x the m range. The
    work and the memory of an index grow with it (the rise range squared, the point groups)."""
    lo, hi = rise_range
    zmax = max(l["Z"] for l in lines) + 2 * dk
    step = 0.5 * TOL_PX * dk / zmax
    # (the meridional rises m / Z inside the window only, as _seeds takes them: all m up to hi Z refused narrow windows
    # of long rises)
    n_rise = int((math.log(hi) - math.log(lo)) / step) + 1 + sum(
        max(0, int(math.floor(hi * l["Z"])) - int(math.ceil(lo * l["Z"])) + 1) for l in lines if l["meridional"])
    n_m = 2 * int(math.ceil(hi * zmax)) + 3
    n_ord = 0
    for l in [l for l in lines if not l["meridional"]][:3]:
        n0 = max(cn, int(math.ceil(max(1, l.get("n_min", 1)) / cn)) * cn)
        n_ord += len(range(n0, min(l["n_max"], max_order) + 1, cn))
    return 2 * n_rise * n_m * n_ord


def _refine(lines, dk, r, t, cn, max_order, rise_range, distinct: bool = False):
    """Local grids around (r, t), finer and finer, on the soft score."""
    zmax = max(l["Z"] for l in lines) + 2 * dk
    tol = TOL_PX * dk
    nh = max(1, max(l["n_max"] for l in lines))
    dr = 0.5 * tol * r / zmax
    dt = 0.5 * tol * 360.0 * r / nh
    for _ in range(4):
        rr, tt = np.meshgrid(np.linspace(r - 2 * dr, r + 2 * dr, 9), np.linspace(t - 2 * dt, t + 2 * dt, 9),
                             indexing="ij")
        rr, tt = rr.reshape(-1), np.clip(tt.reshape(-1), 0.0, 180.0 / cn)
        keep = (rr >= rise_range[0]) & (rr <= rise_range[1])
        if not keep.any():
            break
        rr, tt = rr[keep], tt[keep]
        s = score_lattices(lines, dk, rr, tt, cn, max_order, soft=True, distinct=distinct)["score"]
        i = int(np.argmax(s))
        r, t = float(rr[i]), float(tt[i])
        dr, dt = dr / 3, dt / 3
    return r, t


def coarse_operators(rise_a: float, twist_deg: float, res_a: float, max_rise_a: float = 120.0, n_turn: int = 1,
                     cn: int = 1) -> list:
    """k x (rise, twist) usable at res_a: the smallest k with k rise >= res_a, and the k (<= max_rise_a / rise) with
    the smallest |k twist| wrapped (about an integer number of turns), each with its k fine candidates
    (rise_k / k, (twist_k + 360 j / cn) / k wrapped, j = 0 .. k-1: twist is defined modulo 360 / cn under Ccn; the
    true one is the j whose twist is twist_deg)."""
    out = []
    k_res = max(1, int(math.ceil(res_a / rise_a - 1e-9))) if res_a > 0 else 1
    ks = [k_res]
    k_hi = max(k_res, int(max_rise_a // rise_a))
    if k_hi > k_res:
        kk = np.arange(k_res + 1, k_hi + 1)
        tw = np.abs(_wrapn(kk * twist_deg, cn))       # (a turn under Ccn is 360 / cn: C2 10 A / 90 deg is whole at k 2)
        for j in np.argsort(tw, kind="stable")[:n_turn]:
            ks.append(int(kk[j]))
    for k in ks:
        rk, tk = k * rise_a, float(_wrapn(k * twist_deg, 1))     # (in (-180, 180]: -180 is refused as a choice)
        fine = [dict(rise_a=round(rk / k, 4), twist_deg=round(float(_wrapn((tk + 360.0 * m / cn) / k, cn)), 4))
                for m in range(k)]                    # (twist modulo 360 / cn: in (-180 / cn, 180 / cn])
        out.append(dict(k=k, rise_a=round(rk, 4), twist_deg=round(tk, 4), why="coarser than the resolution"
                        if k == k_res else "about an integer number of turns", fine=fine))
    return out


def _wrapn(t, cn: int = 1):
    """An angle (deg) into (-180 / cn, 180 / cn]: a helical twist under Ccn is defined modulo 360 / cn."""
    p = 360.0 / max(1, int(cn))
    x = (np.asarray(t, np.float64) + 0.5 * p) % p - 0.5 * p
    return np.where(np.isclose(x, -0.5 * p), 0.5 * p, x)


def _multiple(c: dict, g: dict) -> int:
    """k >= 2 when c's screw is k x g's (|twist| either sign; twists compared as a wrapped difference modulo 360 / cn,
    the point group's period), else 0."""
    k = int(round(c["rise_a"] / g["rise_a"]))
    if k < 2 or abs(k * g["rise_a"] - c["rise_a"]) > 0.01 * c["rise_a"]:
        return 0
    cn = int(g.get("cn") or c.get("cn") or 1)
    tol = max(0.3, 0.01 * abs(c["twist_deg"]))
    for s in (1, -1):
        if abs(float(_wrapn(k * s * g["twist_deg"] - c["twist_deg"], cn))) <= tol:
            return k
    return 0


def point_groups(s: IndexSettings) -> list[int]:
    """The Cn order indexed: the stated group's (C1, C6 ...; a Dn indexes as its Cn: the layer lines of a 2-fold
    across the axis are those of the Cn). A list of one - the group is the user's, never searched."""
    return [int(stated_point_group(getattr(s, "point_group", "C1"))[1:])]


def check_work(groups: list, dk: float, s: IndexSettings) -> int:
    """The seed lattices of one index, summed over its sets of lines (all segments and each class of a consensus) and
    its point groups; past s.max_seed_points (> 0) the index is refused before anything is computed. The limit was
    checked per set of lines: a consensus of five sets, each under it, did five times the stated work."""
    rr = (max(s.rise_min_a, 1e-3), s.rise_max_a)
    need = sum(seed_points(u, dk, rr, cn, s.max_order) for u in groups for cn in point_groups(s))
    cap = int(getattr(s, "max_seed_points", 0) or 0)
    if 0 < cap < need:
        raise ValueError(f"this index would try {need:.2g} lattices (the limit here is {cap:.2g}): narrow the rise "
                         "range or fix the point group, or run a Helical symmetry job with these settings")
    return need


def _generate(use: list[dict], dk: float, s: IndexSettings) -> list[dict]:
    """Step 2's candidates on one set of lines: seeds from the strongest lines, the best 40 per point group refined."""
    rr = (max(s.rise_min_a, 1e-3), s.rise_max_a)
    cands = []
    for cn in point_groups(s):
        R, T = _seeds(use, dk, rr, cn, s.max_order)
        if not len(R):
            continue
        sc = np.full(len(R), -np.inf)
        for i in range(0, len(R), 20000):
            sc[i:i + 20000] = score_lattices(use, dk, R[i:i + 20000], T[i:i + 20000], cn, s.max_order,
                                             distinct=s.distinct_lines)["score"]
        for i in np.argsort(-sc)[:40]:
            r, t = _refine(use, dk, float(R[i]), float(T[i]), cn, s.max_order, rr, s.distinct_lines)
            cands.append(dict(rise_a=r, twist_deg=t, cn=cn))
    return cands


def _dedupe(cands: list[dict]) -> list[dict]:
    out = []
    for c in cands:
        if not any(abs(o["rise_a"] - c["rise_a"]) <= 0.003 * c["rise_a"] and abs(o["twist_deg"] - c["twist_deg"]) <= 0.15
                   and o["cn"] == c["cn"] for o in out):
            out.append(c)
    return out


def _same_indexing(out: list[dict]) -> list[dict]:
    """Candidates (best first) without the copies of one lattice: the same point group and the same Bessel order on
    every line of every set of lines (`_orders`: all segments' and each class's - two lattices that read the summed
    spectrum alike and a class's lines differently are two), rise within 1 % and twist within 1 deg of a better one. _refine ends on a grid as wide as the lines'
    own tolerance, so two seeds of one lattice end a few tenths of a degree apart (past _dedupe's 0.15 deg): they were
    listed as two families - a tie warning between a lattice and itself, and copies in place of real alternatives
    among the candidates a map search takes."""
    kept = []
    for c in out:
        if not any(o["cn"] == c["cn"] and o.get("_orders", o["orders"]) == c.get("_orders", c["orders"])
                   and abs(o["rise_a"] - c["rise_a"]) <= 0.01 * c["rise_a"]
                   and abs(o["twist_deg"] - c["twist_deg"]) <= 1.0 for o in kept):
            kept.append(c)
    return kept


def _evaluate(c: dict, use: list[dict], dk: float, s: IndexSettings, r_edge: float) -> dict:
    """One candidate on one set of lines: score, explained share, orders, missing lines, the radius its high orders
    imply and rank_score (the score less the radius term)."""
    q = score_lattices(use, dk, [c["rise_a"]], [c["twist_deg"]], c["cn"], s.max_order, distinct=s.distinct_lines)
    orders = [int(o) for o in q["orders"][:, 0]]
    xn = bessel_first_max(s.max_order)
    wts = np.minimum(np.array([l["z"] for l in use]), W_MAX)
    wm = float(np.median(wts))
    # on lines of m != 0 an order shift by d (1 / rise' = 1 / rise + d / pitch, the pitch kept) predicts the same line
    # positions with every order n - m d: only where the lines peak (R1) tells those lattices apart, through the radius
    # their orders imply (x_n = 2 pi r R1)
    rs, ws = [], []
    for o, l, w_ in zip(orders, use, wts):
        if o >= RADIUS_MIN_ORDER and l["r1"] > 0:
            rs.append(xn[o] / (2 * math.pi * l["r1"]))
            ws.append(w_)
    if rs and r_edge > 0:
        o_ = np.argsort(rs)
        cw = np.cumsum(np.asarray(ws)[o_])
        r_eff = float(np.asarray(rs)[o_][np.searchsorted(cw, 0.5 * cw[-1])])
        dev = math.log(r_eff / (RADIUS_FRAC * r_edge))
    else:
        r_eff, dev = None, 0.0
    score = float(q["score"][0])
    return dict(score=score, explained=float(q["explained"][0]), lines_matched=int(q["matched"][:, 0].sum()),
                predicted=int(q["predicted"][0]), missing_low=int(q["missing_low"][0]), missing=int(q["missing"][0]),
                orders=orders, radius_implied_a=None if r_eff is None else round(r_eff, 1),
                rank_score=score - wm * min(RADIUS_CAP, abs(dev) / RADIUS_TOL), weight=float(wts.sum()))


def index_lines(lines: list[dict], dk: float, s: IndexSettings | None = None, res_a: float = 0.0,
                radius_a: float = 0.0, others: list | None = None) -> dict:
    """Steps 2-3 on observed lines: dict(candidates (best first), families [{generator, members, coarse}], lines).
    others: more groups' (lines, radius_a) - e.g. the largest classes beside all segments: candidates are generated on
    every group and ranked by the mean over the groups of rank_score / the group's line weight (a consensus: one
    group's lines can be few or one line's R1 smeared; MAVS, all segments: the 18 A line read |n| 3-8, in its
    classes 1)."""
    s = s or IndexSettings()
    groups = [(lines[:max(1, int(s.n_lines))], float(radius_a or 0.0))]
    groups += [(ln[:max(1, int(s.n_lines))], float(rd or 0.0)) for ln, rd in (others or [])]
    first = len(groups[0][0]) >= 2              # the first group (all segments) can be indexed itself
    used = [i for i, (u, _) in enumerate(groups) if len(u) >= 2]     # (0 = `lines`, k = others[k - 1])
    groups = [groups[i] for i in used]
    if not groups:                              # (used / lines_of: what index_spectra reports - no set of lines here)
        return dict(candidates=[], families=[], lines=lines, used=[], lines_of=0,
                    warnings=["fewer than two layer lines: nothing to index (more segments, or a finer grid)"])
    check_work([u for u, _ in groups], dk, s)
    cands = _dedupe([c for u, _ in groups for c in _generate(u, dk, s)])
    if not cands:
        return dict(candidates=[], families=[], lines=lines if first else groups[0][0], used=used, lines_of=used[0],
                    warnings=["no lattice explains the lines in the window"])
    use, r_edge = groups[0]
    out = []
    for c in cands:
        ev = [_evaluate(c, u, dk, s, r) for u, r in groups]
        c.update(ev[0])
        c["_orders"] = [e["orders"] for e in ev]        # (on every set of lines: _same_indexing)
        # the consensus: the classes' (not all segments', when there are classes) rank_score per line weight, each at
        # least 0 (a class whose lines no lattice explains does not decide)
        # (the first group left out for too few lines: every group here is a class - the largest took its place and
        # was dropped from its own consensus)
        cons = ev[1:] if len(ev) > 1 and first else ev
        c["consensus"] = float(np.mean([max(0.0, e["rank_score"] / max(e["weight"], 1e-9)) for e in cons]))
        if len(groups) > 1:
            c["groups_explained"] = [round(e["explained"], 3) for e in ev]
        out.append(c)
    wm = float(np.median(np.minimum(np.array([l["z"] for l in use]), W_MAX)))
    key = (lambda c: -c["consensus"]) if len(groups) > 1 else (lambda c: -c["rank_score"])
    out.sort(key=key)
    out = _same_indexing(out)
    best_cn = {}                                # each point group's best, kept past the cut (per_group)
    for c in out:
        best_cn.setdefault(c["cn"], c)
    head = out[:max(1, int(s.n_candidates)) * 3]
    out = head + [c for c in best_cn.values() if not any(c is h for h in head)]
    nyq = res_a or 0.0
    for c in out:
        tw = c["twist_deg"]
        spt = 360.0 / tw if tw > 1e-6 else math.inf
        c.update(rise_a=round(c["rise_a"], 4), twist_deg=round(tw, 4), sym=f"C{c['cn']}",
                 pitch_a=round(c["rise_a"] * spt, 2) if math.isfinite(spt) else None,
                 subunits_per_turn=round(spt, 3) if math.isfinite(spt) else None, score=round(c["score"], 3),
                 rank_score=round(c["rank_score"], 3), consensus=round(c["consensus"], 4),
                 explained=round(c["explained"], 3))
        c.pop("weight", None)
        c.pop("_orders", None)
    tie = (lambda a, b: a["consensus"] >= b["consensus"] - 0.03) if len(groups) > 1 else \
        (lambda a, b: a["rank_score"] >= b["rank_score"] - 0.5 * wm)
    fams = []
    for c in out:
        placed = False
        for f in fams:
            g = f["generator"]
            k = _multiple(c, g)
            if k and c["cn"] == g["cn"]:
                f["members"].append(dict(c, multiple=k))
                placed = True
                break
            k = _multiple(g, c)
            if k and c["cn"] == g["cn"] and tie(c, g):
                f["members"] = [dict(m, multiple=k * int(m.get("multiple") or 1)) for m in f["members"]]   # (were g's)
                f["members"].append(dict(g, multiple=k))
                f["generator"] = c
                placed = True
                break
        if not placed:
            fams.append(dict(generator=c, members=[]))
        if len(fams) >= s.n_candidates:
            break
    for i, f in enumerate(fams):
        g = f["generator"]
        f["rank"] = i + 1
        f["coarse"] = coarse_operators(g["rise_a"], g["twist_deg"], nyq, max(s.rise_max_a, 4 * g["rise_a"]) * 4,
                                       cn=g["cn"])
        for j, h in enumerate(fams[:i]):          # the same lines with other Bessel orders (same pitch)
            q = h["generator"]
            if g["pitch_a"] and q["pitch_a"] and abs(g["pitch_a"] - q["pitch_a"]) <= 0.01 * q["pitch_a"] \
                    and g["cn"] == q["cn"]:
                d = q["pitch_a"] * (1.0 / g["rise_a"] - 1.0 / q["rise_a"])
                if abs(d - round(d)) < 0.15 and round(d):
                    f["order_shift_of"] = dict(rank=j + 1, shift=int(round(d)))
                    break
    per_group = []
    for cn, c in sorted(best_cn.items()):
        rank = next((f["rank"] for f in fams if f["generator"] is c or any(
            m["rise_a"] == c["rise_a"] and m["twist_deg"] == c["twist_deg"] and m["cn"] == c["cn"]
            for m in f["members"])), None)
        per_group.append(dict(sym=c["sym"], cn=cn, rise_a=c["rise_a"], twist_deg=c["twist_deg"], pitch_a=c["pitch_a"],
                              explained=c["explained"], missing=c["missing"], score=c["score"],
                              rank_score=c["rank_score"], consensus=c["consensus"], family=rank))
    warnings = []
    if len(fams) > 1 and tie(fams[1]["generator"], fams[0]["generator"]):
        warnings.append("the two best candidates explain the lines about equally well: try both (a Helical "
                        "symmetry job with this index and a map scores them on the map)")
    if any("order_shift_of" in f for f in fams[:4]):
        warnings.append("candidates of the same pitch differ by one Bessel order on most lines and predict the same "
                        "line positions: they are told apart only by where the lines peak across the axis (the "
                        "filament radius): score them on a map")
    if fams and fams[0]["generator"]["explained"] < 0.7:
        warnings.append(f"the best lattice explains {100 * fams[0]['generator']['explained']:.0f} % of the lines' "
                        "weight: lines may be missing, or the rise lies outside the window")
    # lines / radius_a: the first set of lines that could be indexed (lines_of: 0 = `lines`, k = others[k - 1]) -
    # all segments', or with too few lines there the first class's, with that class's radius; used: every set scored
    return dict(candidates=out, families=fams, lines=lines if first else use, warnings=warnings, radius_a=r_edge or None,
                groups=len(groups), used=used, lines_of=used[0], per_group=per_group, point_groups=[f"C{n}" for n in point_groups(s)])


def candidate_list(res: dict, n: int = 8) -> list[dict]:
    """The index's generators as HelicalSearch seeds: (rise_a, twist_deg, sym), both hands."""
    out = []
    for f in res.get("families", [])[:n]:
        g = f["generator"]
        for s in (1, -1):
            out.append(dict(rise_a=g["rise_a"], twist_deg=s * g["twist_deg"], sym=g["sym"], rank=f["rank"]))
    return out


# --------------------------------------------------------------------------------------------- on a job's spectra
TOP_CLASSES = 4          # index_spectra's consensus: all segments and the largest this many classes ...
MIN_SHARE = 0.03        # ... each holding at least this share of the segments


def index_spectra(d: dict, group: int | None = None, s: IndexSettings | None = None, width_a: float | None = None,
                  res_a: float = 0.0) -> dict:
    """A stored helspectra result (helspectra.load) indexed: one group's sum of power spectra (group 0 = all segments,
    1.. the classes), or group None: the consensus of all segments and the largest TOP_CLASSES classes (index_lines
    others). width_a: the filament's width (A; the Pick job's) - its half is the radius when s.radius_a is 0; else the
    class average's edge."""
    s = s or IndexSettings()
    m = d["meta"]
    dk, apix = float(m["dk"]), float(m["apix"])
    counts = np.asarray(m["counts"], np.float64)
    if m.get("kind") == "map":          # a map's side views (helindexjob.py): the radius from its radial profile, and
        width_a = width_a or (2.0 * float(m["radius_a"]) if m.get("radius_a") else None)    # all azimuths together
        group = 0 if group is None else group
    if group is None:
        top = [int(g) for g in np.argsort(-counts[1:], kind="stable") + 1
               if counts[g] >= MIN_SHARE * max(counts[0], 1)][:TOP_CLASSES] if len(counts) > 1 else []
        gs = [0] + top                  # (all segments first: its lines are the ones shown; with classes the consensus
        #                                 is of the classes only: a sum over classes turned slightly differently smears
        #                                 the near-meridian peaks across R - MAVS, all: the 18 A line read |n| 3-8)
    else:
        gs = [int(group)]
    if any(not 0 <= g < len(d["sum_ps"]) for g in gs):
        raise ValueError(f"group {group}: the spectra hold groups 0 (all segments) .. {len(d['sum_ps']) - 1}")
    rads, lines = [], []
    for g in gs:
        rad = float(s.radius_a) or (0.5 * float(width_a) if width_a else filament_radius(d["avg"][g], apix))
        rads.append(rad)
        ln = observed_lines(d["sum_ps"][g], dk, rad, s.z_min, s.max_order)
        # a symmetrised map shows every line of its repeat (TMV 033: 0 lines by the plain rule, 25 by the dense one,
        # which ranked the synthetic C3 phantom's truth 5th instead of in the first 3: the plain rule first)
        if m.get("kind") == "map" and len(ln) < DENSE_MIN:
            ln = observed_lines(d["sum_ps"][g], dk, rad, s.z_min, s.max_order, dense=True)
        lines.append(ln)
    res = index_lines(lines[0], dk, s, res_a or float(m["nyquist_a"]), rads[0], list(zip(lines[1:], rads[1:])))
    # what is returned describes the sets of lines that were indexed: with too few lines in all segments' spectrum the
    # lines are a class's, and the radius, the group and the segment count were still all segments'
    used, k = res.pop("used", [0]), int(res.pop("lines_of", 0))
    res.update(radius_a=round(rads[k], 1), dk=dk, nyquist_a=float(m["nyquist_a"]), group=gs[0] if group is not None
               else "consensus", groups_used=[gs[i] for i in used], lines_group=gs[k], n=int(counts[gs[k]]),
               res_a=round(res_a or float(m["nyquist_a"]), 2))
    return res


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _dump(res, path: str) -> None:
    from .project import put_json
    put_json(path, res)


INDEX_VERSION = 2       # of the index's result, in index_job's cache name: raised when the same settings give another
                        # result (2: copies of one lattice merged, a consensus's own lines / radius / groups), so a
                        # result cached by earlier code is computed again and not shown as this code's


def index_job(project, job, tag: str | None = None, group: int | None = None, s: IndexSettings | None = None,
              res_a: float = 0.0) -> dict:
    """index_spectra on a job's stored spectra (helspectra.variants: the job's own first), cached beside them
    (data/NNN/helspectra/index_<tag>_g<group>_<settings>.json)."""
    from . import helspectra as hs
    s = s or IndexSettings()
    j = project.job(job)
    vs = hs.variants(project, j)
    if not vs:
        raise ValueError(f"{j.name}: no helical spectra yet (compute them on the Layer lines card)")
    v = next((x for x in vs if x["tag"] == tag), vs[0]) if tag else vs[0]
    key = json.dumps(dict(vars(s), res=res_a, version=INDEX_VERSION), sort_keys=True)
    import hashlib
    h = hashlib.sha1(key.encode()).hexdigest()[:10]
    path = os.path.join(hs.cache_dir(j), f"index_{v['tag']}_g{'c' if group is None else int(group)}_{h}.json")
    try:
        if os.path.getmtime(path) >= os.path.getmtime(v["path"]):
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
    except (OSError, ValueError):
        pass
    d = hs.load(v["path"])
    res = index_spectra(d, group, s, None if d["meta"].get("kind") == "map" else hs._width(project, j), res_a)
    res.update(job=j.name, tag=v["tag"], settings=vars(s))
    res = _clean(res)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        from .project import _atomic        # (a temporary name of its own: two requests for one index wrote one
        _atomic(path, lambda t: _dump(res, t))     # ".tmp" together and renamed each other's half-written file)
    except OSError:
        pass
    return res
