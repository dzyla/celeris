# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical symmetry search: give a map, get its helical symmetry (rise, twist, point group about the axis) as a ranked
list of candidate families, the map symmetrised with the best one, and the HelicalSearch job that does this on a job's
map (or an .mrc file).

    r = helical_search(vol, apix, HelicalSearchSettings(rise_min_a=1, rise_max_a=30))
    r["families"][0]["generator"]          # dict(rise_a, twist_deg, sym, score, coverage, ...)
    r["maps"][1]                           # the map (axis on z) symmetrised with family 1's generator

Method (helical.py has the pieces; the conventions are its: map z = the helical axis, twist > 0 right-handed):

1. Axis. "auto": pass 1 on the map moved so that the principal axis of its density is z and on the map as it is;
   then, with the best of pass 1's families, the axis put on z through the box centre by the correlation of the map
   with its own symmetrised copy (helical.align_axis from both frames, that hand only: the map is never mirrored), the
   search done again (pass 2), and again with pass 2's best until it holds; the next pass-1 families are tried when
   the result does not explain the map. A best screw that is nearly a translation (twist under 15 deg: TMV's
   16-subunit lattice point) fixes the axis only to about a degree: its alignment is polished by a simplex, its
   sub-multiples are scored, the axis is aligned again with a few of them, and a sub-multiple that symmetrises the
   map on its own axis as well as the best does is the helix; when none does the result says so (a warning).
   "z": the map's own z axis through the box centre.
2. The cylindrical (phi, z) autocorrelation C of the map (helical.CylindricalCorrelation: one FFT per radius,
   radii inner..outer, the central z_fraction). A screw (rise, twist) is scored at its steps k (twist, rise),
   k = 1..K, K = all steps within 75 % of the z extent ("score": the mean of C there, averaged over the Cn copies).
3. Candidates: (a) the local maxima of the one-step landscape C(twist, rise) over the window, each refined with
   more and more steps (helical._refine); (b) the sub-multiples (rise / m, (twist + 360 j / n) / m) of the best of
   those and of the strongest correlation peaks: on a C1 map the one-step landscape peaks at lattice points, not at
   the generator (TMV's C1 map: 16 x (1.40 A, -22.04 deg) = (22.4 A, 7.4 deg) scores 0.54 at one step, the generator
   0.25).
4. Ranking: the map's strongest correlation peaks off the origin (C(phi, z) local maxima above half the highest,
   z >= the smallest rise searched) are the lattice points the data show best; a candidate's "coverage" is the share
   of them (weighted by C) that are among its own steps k (twist, rise) (+ 360 m / n). The true helix covers them all;
   a multiple k g covers only every k-th step (TMV's 16 g: the 16-step peaks, not the 49-step one), a near-miss
   that happens to land on a strong peak every few steps covers those only. A finer lattice than the truth (g / 2)
   covers everything too, and so does a screw along a continuous groove whose step is small enough to pass near
   every peak (TMV's C1 map: 1.60 A / -25.1 deg = 8/7 g lies on the 1-start groove and scores 0.22, more than g's
   0.20). Those are told apart by "peaks": the share of a candidate's steps where C is higher than half a step either
   side along its own path (peak_fraction: 1.00 for TMV's g, 0.73 for the groove screw, 0.54 for g / 2).
   Rank = score x coverage x peaks. The best few are refined at their full number of steps (helical.refine_symmetry:
   exhaustive local grid; a continuation K = 1, 2, 4 ... drifts along a lattice ridge on blurred maps).
5. Families: each candidate that is k x a better-ranked candidate's screw (within the lag-0 peak's half width at
   every step) is listed as a member of that family ("16 x"), so the table shows the generator once with its
   multiples; a candidate that is a finer lattice than a family is listed as its own family with that note.
6. Point group: Cn about the axis from C(360 / m, 0) (rotations about the axis alone; "search": the largest m up to
   cn_max whose rotation, and every divisor's, correlates above half the strongest lattice peak), Dn from the
   correlation with the copy turned about a 2-fold axis perpendicular to z (CylindricalCorrelation(flip=True), every
   azimuth and height at once); the map is turned so that this 2-fold is x at z = 0 before Dn is imposed.
7. Check: the layer lines of the map's side view (helical.layer_lines, projection along y) ranked over the window
   independently (helical.layer_line_candidates with the Bessel bound from each line's radial peak), and each
   candidate's layer-line score with its percentile among that grid (|twist| only: one projection has no hand).
8. Output: the map with the axis on z, symmetrised with each of the best families' generators
   (helical.symmetrize_helical, central z_percentage), and its correlation with the input in the central part.

TMV (EMPIAR-13339): docs/wiki/helicalsearch.md.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import gpu
from . import helical as hx
from . import helmodel as hm
from .jobspec import params_of, settings_of, warn_mark
from .plotstyle import T, note, plt, themed, title, top
from .project import Job, Project, logged


@dataclass
class HelicalSearchSettings:
    map_path: str = ""              # an .mrc file instead of the map input (absolute, or relative to the project)
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    rise_min_a: float = 1.0         # rise range searched (A per subunit); below half a pixel is not searched
    rise_max_a: float = 30.0        # ... (at most 75 % of the map's usable z extent)
    twist_min_deg: float = -180.0   # twist range searched (deg per subunit; > 0 right-handed, RELION's sign)
    twist_max_deg: float = 180.0    # ...
    point_group: str = "search"     # about the helical axis: "search" (Cn up to cn_max, and Dn), or known: C1, Cn, Dn
    cn_max: int = 12                # search: the largest Cn tried
    axis: str = "auto"              # auto: the helical axis found (principal axis, then the symmetry correlation) and
                                    # put on z; z: the map's z axis through the box centre is the helical axis
    inner_radius_a: float = 0.0     # radii of the filament used by the search (A from the axis); inner: e.g. an empty
    outer_radius_a: float = 0.0     # lumen; outer 0: from the map's radial density profile
    z_fraction: float = 0.9         # central part of the box along the axis used by the search
    z_percentage: float = 0.3       # central part the symmetrised map is built from
    lowpass_a: float = 0.0          # low-pass the map before the search (A); 0: as it is. A rise below the map's
                                    # resolution cannot be seen (amyloids' 4.75 A needs better than ~4 A)
    n_candidates: int = 10          # rows of the candidate table
    maps: int = 3                   # symmetrised maps written: the best this many families (the first is map.mrc)
    halves: bool = True             # also symmetrise the input's half maps with the best candidate (when it has them;
                                    # the half maps are read either way: the second stage scores with them)
    model_score: bool = True        # second stage (helmodel.py): the map's layer lines indexed for more candidates, and
                                    # every candidate scored as z against random screws (each refined locally as the
                                    # candidates are; a ranking, not a p-value) by half map 1 symmetrised
                                    # against half map 2 (and back) and by a mock lattice of blobs shaped like the
                                    # map's subunit (fitted on one half map, scored on the other); ranked by the mock
                                    # model among the screws of one point group that symmetrise the halves as well as
                                    # the best. Beside a detected Cn the C1 search is scored too. Shown beside the
                                    # search's ranking; never imposed
    model_null: int = 24            # second stage: random screws (rise and twist within the window, each refined
                                    # locally) of the null, per point group (beside a detected Cn, C1 and Cn)
    layer_line_candidates: int = 6  # second stage: the layer-line index's best this many lattices (both hands) join
    index_candidates: int = 6       # with the index input (a filament Class2D / Extract with helical power spectra): its
                                    # best this many candidates (both hands) join the search's own, and the table says
                                    # which rows the index proposed (helindex.py). 0: the index is not used
    coarse_rise_a: float = 0.0      # a coarse operator k x (rise, twist) found at a lower resolution (A, deg; 0: none):
    coarse_twist_deg: float = 0.0   # its k fine candidates (rise / k, (twist + 360 m) / k, m = 0 .. k-1) are scored on
    coarse_k: int = 0               # this map and join the search; k 0: every k with rise / k >= rise_min_a
    then_refine: str = "off"        # after the search, queue the helical refinement of the map's particles with the
                                    # best candidate: "fine" (that symmetry), "coarse_first" (a coarse operator first -
                                    # the map's strongest lattice point coarser than its resolution -, then a
                                    # HelicalSearch on that map with it, then the fine refinement), "lattice" (the index
                                    # input's best candidate from a lattice start: no map used), "auto" (lattice when the
                                    # map is coarser than LATTICE_RES_A and an index is given; else coarse first when the
                                    # best rise is finer than half the map's resolution or the search was ambiguous;
                                    # else fine), "off"


# --------------------------------------------------------------------------------------------- the search
def _wrapn(a, n: int):
    """Angles to (-180 / n, 180 / n] (twist modulo the Cn rotations)."""
    p = 360.0 / n
    if torch.is_tensor(a):
        w = torch.remainder(a + 0.5 * p, p) - 0.5 * p
        return torch.where(w <= -0.5 * p + 1e-9, w + p, w)
    w = np.mod(np.asarray(a, np.float64) + 0.5 * p, p) - 0.5 * p
    w = np.where(w <= -0.5 * p + 1e-9, w + p, w)
    return float(w) if np.ndim(w) == 0 else w


def strong_peaks(cc: hx.CylindricalCorrelation, n: int, z_min_a: float, rel: float = 0.5, max_peaks: int = 40):
    """The map's strongest correlation peaks off the origin: local maxima of C(phi, z) (averaged over the n rotations
    about the axis) with z from z_min_a to the largest lag, phi in [0, 360 / n), at least rel x the highest:
    dict(phi_deg, z_a, c) (numpy, strongest first)."""
    dev = cc.dev
    dz = cc.apix / cc.up
    dp = 360.0 / (cc.up * cc.nphi)
    zz = torch.arange(max(z_min_a, dz), cc.max_lag_a + 1e-9, dz, device=dev)
    pp = torch.arange(0.0, 360.0 / n - 1e-9, dp, device=dev)
    if not len(zz) or not len(pp):
        return dict(phi_deg=np.zeros(0), z_a=np.zeros(0), c=np.zeros(0))
    C = torch.zeros(len(pp), len(zz), device=dev)
    for m in range(n):
        for i in range(0, len(pp), 256):
            P, Z = torch.meshgrid(pp[i:i + 256] + 360.0 * m / n, zz, indexing="ij")
            C[i:i + 256] += cc.at(P, Z)
    C /= n
    kp = max(3, int(round(cc.width_phi_deg / dp)) | 1)
    kz = max(3, int(round(cc.width_z_a / dz)) | 1)
    Cp = torch.cat([C[-(kp // 2):], C, C[:kp // 2]], 0)            # phi is circular
    mp = torch.nn.functional.max_pool2d(Cp[None, None], (kp, kz), 1, (0, kz // 2))[0, 0]
    pk = torch.nonzero((C >= mp) & (C >= rel * C.max()) & (C > 0))
    v = C[pk[:, 0], pk[:, 1]]
    o = torch.argsort(v, descending=True)[:max_peaks]
    pk, v = pk[o], v[o]
    return dict(phi_deg=pp[pk[:, 0]].cpu().numpy().astype(np.float64), z_a=zz[pk[:, 1]].cpu().numpy().astype(np.float64),
                c=v.cpu().numpy().astype(np.float64))


def coverage(rise, twist, H: dict, n: int, tol_z_a: float, tol_phi_deg: float) -> np.ndarray:
    """Share (weighted by C) of the strong peaks H that are steps k (twist, rise) (+ 360 m / n) of each candidate."""
    rise = np.asarray(rise, np.float64).reshape(-1, 1)
    twist = np.asarray(twist, np.float64).reshape(-1, 1)
    if not len(H["z_a"]):
        return np.ones(len(rise))
    z, p, w = H["z_a"][None], H["phi_deg"][None], H["c"][None]
    k = np.round(z / rise)
    tz = np.minimum(tol_z_a, 0.3 * rise)
    hit = (k >= 1) & (np.abs(k * rise - z) <= tz) & (np.abs(_wrapn(k * twist - p, n)) <= tol_phi_deg)
    return (hit * w).sum(1) / w.sum()


def _same_lattice_point(a: dict, b: dict, n: int, tol_z: float, tol_phi: float) -> bool:
    return (abs(a["rise_a"] - b["rise_a"]) <= min(tol_z, 0.1 * a["rise_a"])
            and abs(_wrapn(a["twist_deg"] - b["twist_deg"], n)) <= tol_phi / max(1, a["k_max"]) ** 0.5)


def _multiple_of(c: dict, g: dict, n: int, tol_z: float, tol_phi: float) -> int:
    """k >= 2 when c's screw is k x g's (every one of c's steps is one of g's), else 0."""
    k = int(round(c["rise_a"] / g["rise_a"]))
    if k < 2:
        return 0
    ok = (abs(k * g["rise_a"] - c["rise_a"]) <= min(tol_z, 0.1 * c["rise_a"])
          and abs(_wrapn(k * g["twist_deg"] - c["twist_deg"], n)) <= tol_phi)
    return k if ok else 0


def detect_cn(cc: hx.CylindricalCorrelation, cn_max: int, threshold: float) -> tuple[int, dict]:
    """The largest m <= cn_max whose rotation about the axis (and every divisor's) correlates above threshold:
    (n, {"Cm": C(360 / m, 0)})."""
    dev = cc.dev
    ms = list(range(2, max(2, int(cn_max)) + 1))
    s = cc.at(torch.tensor([360.0 / m for m in ms], device=dev), torch.zeros(len(ms), device=dev)).cpu().numpy()
    sc = {m: float(v) for m, v in zip(ms, s)}
    best = 1
    for m in ms:
        if all(sc[d] >= threshold for d in range(2, m + 1) if m % d == 0):
            best = m
    return best, {f"C{m}": round(v, 3) for m, v in sc.items()}


def dihedral_axis(cc: hx.CylindricalCorrelation, rise_a: float, n: int) -> dict:
    """The 2-fold axis perpendicular to z that fits best (cc built with flip=True): its azimuth (deg, in
    [0, 180 / n)) and height (A, in [0, rise / 2): the 2-fold axes of a helix repeat every half rise) and the
    correlation of the map with the copy turned about it."""
    dev = cc.dev
    pp = torch.arange(0.0, 180.0 / n, max(0.25, 0.25 * cc.width_phi_deg), device=dev)
    zz = torch.arange(0.0, 0.5 * rise_a + 1e-9, max(0.05, cc.apix / cc.up), device=dev)
    P, Z = torch.meshgrid(pp, zz, indexing="ij")
    f = torch.zeros_like(P)
    for m in range(n):                                    # the n 2-fold axes at 180 m / n are all there in Dn
        f += cc.flip_at(P + 180.0 * m / n, Z)
    f /= n
    i = int(torch.argmax(f))
    return dict(phi0_deg=round(float(P.reshape(-1)[i]), 3), z0_a=round(float(Z.reshape(-1)[i]), 3),
                cc=round(float(f.reshape(-1)[i]), 4))


def _row(c: dict, n: int, dihedral: bool) -> dict:
    tw = c["twist_deg"]
    spt = 360.0 / abs(tw) if abs(tw) > 1e-6 else math.inf
    return dict(rise_a=round(c["rise_a"], 4), twist_deg=round(tw, 4), sym=f"{'D' if dihedral else 'C'}{n}",
                handedness="right" if tw > 0 else "left" if tw < 0 else "none",
                score=round(c["score"], 4), coverage=round(c["coverage"], 3), peaks=round(c.get("peaks", 1.0), 3),
                rank_score=round(c["rank"], 4),
                k_max=int(c["k_max"]), subunits_per_turn=round(spt, 3) if math.isfinite(spt) else None,
                pitch_a=round(c["rise_a"] * spt, 2) if math.isfinite(spt) else None)


def _score(cc, rise, twist, n):
    """score (mean C over all steps) of many candidates at once (numpy in, numpy out)."""
    dev = cc.dev
    r = torch.as_tensor(np.asarray(rise, np.float64), dtype=torch.float32, device=dev)
    t = torch.as_tensor(np.asarray(twist, np.float64), dtype=torch.float32, device=dev)
    out = torch.empty(len(r), device=dev)
    K = cc.k_max(float(r.min())) if len(r) else 1
    ch = max(1, int(2e6 // (K * n)))
    for i in range(0, len(r), ch):
        out[i:i + ch] = cc.score(r[i:i + ch], t[i:i + ch], K, n)
    return out.cpu().numpy().astype(np.float64)


def peak_fraction(cc, rise, twist, n: int) -> np.ndarray:
    """Share of each candidate's steps k that are peaks along its own path: C(k step) above the mean of C half a step
    either side. The steps of a true helix are subunit positions with the gaps between subunits half a step away
    (TMV's C1 map: 1.00 for the generator); a screw along a continuous groove (the 1-start ridge of TMV's C1 map, any
    rise) correlates about as well half a step on (0.5), and so does a too-fine lattice (g / 2: 0.54) or an even
    multiple (2 g: 0.28)."""
    dev = cc.dev
    r = torch.as_tensor(np.asarray(rise, np.float64), dtype=torch.float32, device=dev).reshape(-1)
    t = torch.as_tensor(np.asarray(twist, np.float64), dtype=torch.float32, device=dev).reshape(-1)
    out = torch.empty(len(r), device=dev)
    if not len(r):
        return np.zeros(0)
    K = cc.k_max(float(r.min()))
    k = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    ch = max(1, int(1e6 // (K * n)))
    for i in range(0, len(r), ch):
        rr, tt = r[i:i + ch, None], t[i:i + ch, None]
        valid = (rr * (k + 0.5)) <= cc.max_lag_a

        def C(kk):
            return sum(cc.at(tt * kk + 360.0 * m / n, rr * kk) for m in range(n)) / n
        hit = (C(k) > 0.5 * (C(k - 0.5) + C(k + 0.5))) & valid
        out[i:i + ch] = hit.float().sum(1) / valid.float().sum(1).clamp_min(1)
    return out.cpu().numpy().astype(np.float64)


def search_pass(cc: hx.CylindricalCorrelation, rise_range, twist_range, n: int, n_candidates: int = 10,
                n_refine: int = 12, log=print, extra=None) -> dict:
    """One search on one correlation (steps 3-5 of the module docstring): dict(candidates (refined, best first, each
    with family / multiple / note), families, landscape (one-step C over the window), rise_axis, twist_axis,
    peaks (the strong peaks H), tolerances)."""
    dev = cc.dev
    lo = max(rise_range[0], 0.5 * cc.apix)
    hi = min(rise_range[1], cc.max_lag_a)
    if lo >= hi:
        raise ValueError(f"rise range {tuple(rise_range)} A: the map's usable z extent allows {lo:.2f}-{cc.max_lag_a:.0f} A")
    p = 360.0 / n
    tlo, thi = max(twist_range[0], -0.5 * p), min(twist_range[1], 0.5 * p)
    tol_z, tol_phi = cc.width_z_a, cc.width_phi_deg
    extra = list(extra or ())
    # (a) the one-step landscape and its peaks, each refined with more steps
    dz, dp = cc.apix / cc.up, 360.0 / (cc.up * cc.nphi)
    rr = torch.arange(lo, hi + 1e-9, dz, device=dev)
    tt = torch.arange(tlo, thi + 1e-9, dp, device=dev)
    S1 = torch.empty(len(rr), len(tt), device=dev)
    for i in range(0, len(rr), 64):
        R_, T_ = torch.meshgrid(rr[i:i + 64], tt, indexing="ij")
        S1[i:i + 64] = cc.score(R_, T_, 1, n).reshape(R_.shape)
    pk = hx._local_maxima(S1, 4 * n_candidates, size=max(3, int(round(cc.width_phi_deg / dp)) | 1))
    found = []
    for i, j in pk:
        r1, w1, s, K = hx._refine(cc, float(rr[i]), float(tt[j]), (lo, hi), (tlo, thi), n)
        found.append(dict(rise_a=r1, twist_deg=float(_wrapn(w1, n)), score_k1=float(S1[i, j]), source="landscape"))
    # the strong peaks: the lattice points the map shows best
    H = strong_peaks(cc, n, max(lo, 1.5 * cc.width_z_a))
    # (b) sub-multiples of the best landscape candidates and of the strongest peaks
    if found:
        sc = _score(cc, [f["rise_a"] for f in found], [f["twist_deg"] for f in found], n)
        for f, s in zip(found, sc):
            f["score"] = float(s)
    tops = sorted(found, key=lambda f: -f.get("score", 0))[:6]
    seeds = [(f["rise_a"], f["twist_deg"]) for f in tops] + list(zip(H["z_a"][:4], H["phi_deg"][:4]))
    sub = []
    for (R0, T0) in seeds:
        for m in range(2, int(R0 / lo) + 1):
            for j in range(m):
                t = float(_wrapn((T0 + p * j) / m, n))
                if tlo <= t <= thi and lo <= R0 / m <= hi:
                    sub.append((R0 / m, t, f"1/{m} of {R0:.2f} Å, {T0:.2f}°"))
    pool = found + [dict(rise_a=r, twist_deg=t, score_k1=float("nan"), source="sub-multiple", seed=s)
                    for r, t, s in sub]
    # (c) candidates from elsewhere (the power-spectrum index, a coarse operator's fine candidates), each refined
    for e in extra:
        r_, t_ = float(e["rise_a"]), float(_wrapn(e["twist_deg"], n))
        if lo <= r_ <= hi and tlo <= t_ <= thi:
            pool.append(dict(rise_a=r_, twist_deg=t_, score_k1=float("nan"), source=e.get("source", "given"),
                             seed=e.get("seed", ""), force=bool(e.get("force", True))))
    if not pool:
        return dict(candidates=[], families=[], landscape=S1.cpu().numpy(), rise_axis=rr.cpu().numpy(),
                    twist_axis=tt.cpu().numpy(), peaks=H, tol=(tol_z, tol_phi))
    R_ = np.array([c["rise_a"] for c in pool])
    T_ = np.array([c["twist_deg"] for c in pool])
    sc = _score(cc, R_, T_, n)
    cov = coverage(R_, T_, H, n, tol_z, 1.5 * tol_phi)            # lenient before refinement (drift with k)
    rank = sc * cov
    top = np.argsort(-rank)[:300]                               # the path's peaks for the best of them
    rank_top = rank[top] * peak_fraction(cc, R_[top], T_[top], n)
    order = top[np.argsort(-rank_top)]
    picked = []
    forced = [i for i, c in enumerate(pool) if c.get("force")]       # (the index's and a known k's: refined -
    fs = set(forced)                                                    # first, so the budget never cuts them off)
    order = np.r_[forced, [i for i in order.tolist() if i not in fs]].astype(np.int64)
    for i in order:                                             # the best n_refine distinct lattice points
        c = dict(pool[i], rise_a=float(R_[i]), twist_deg=float(T_[i]), k_max=cc.k_max(float(R_[i])))
        if any(_same_lattice_point(c, o, n, tol_z, tol_phi) for o in picked):
            continue
        picked.append(c)
        if len(picked) >= n_refine + sum(1 for o in picked if o.get("force")):
            break
    # refinement at the full number of steps
    refined = []
    for c in picked:
        r = hx.refine_symmetry(None, cc.apix, c["rise_a"], c["twist_deg"], f"C{n}", cc=cc,
                               rise_frac=0.02, twist_range_deg=min(1.0, max(0.1, 4 * tol_phi / max(1, c["k_max"]) ** 0.5)))
        c = dict(c, rise_a=float(r["rise_a"]), twist_deg=float(_wrapn(r["twist_deg"], n)), score=float(r["score"]),
                 k_max=int(r["k_max"]))
        if any(_same_lattice_point(c, o, n, tol_z, tol_phi) for o in refined):
            continue
        refined.append(c)
    rr_, tt_ = [c["rise_a"] for c in refined], [c["twist_deg"] for c in refined]
    cov = coverage(rr_, tt_, H, n, tol_z, tol_phi)
    pf = peak_fraction(cc, rr_, tt_, n)
    for c, v, f in zip(refined, cov, pf):
        c["coverage"], c["peaks"] = float(v), float(f)
        c["rank"] = c["score"] * c["coverage"] * c["peaks"]
    refined.sort(key=lambda c: -c["rank"])
    fams = families(refined, n, tol_z, tol_phi)
    return dict(candidates=refined, families=fams, landscape=S1.cpu().numpy(), rise_axis=rr.cpu().numpy(),
                twist_axis=tt.cpu().numpy(), peaks=H, tol=(tol_z, tol_phi))


def _nth(k: int) -> str:
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def families(cands: list[dict], n: int, tol_z: float, tol_phi: float) -> list[dict]:
    """Group candidates (best first) into families: a candidate whose screw is k x a family's generator joins it
    ("k x"); one whose k-th multiple is a family's generator and that covers the strong peaks as well and scores
    within 0.75 of it becomes that family's generator (the generator was found later than a multiple); otherwise it
    starts a family (noted when it is a finer lattice than a better family's). Sets c["family"] (1-based),
    c["multiple"] (1: the generator) and c["note"]; returns [dict(generator, members, rank)] best first."""
    fams = []
    for c in cands:
        c.setdefault("note", "")
        placed = False
        for f in fams:
            g = f["generator"]
            k = _multiple_of(c, g, n, tol_z, tol_phi)
            if k:
                f["members"].append(c)
                c["multiple"] = k
                placed = True
                break
            k = _multiple_of(g, c, n, tol_z, tol_phi)
            if k:
                if (c["coverage"] >= g["coverage"] - 0.02 and c["score"] >= 0.75 * g["score"]
                        and c.get("peaks", 1.0) >= 0.8):
                    f["members"].append(g)
                    g["multiple"] = k
                    f["generator"] = c
                    c["multiple"] = 1
                    placed = True
                    break
                c.setdefault("_finer", (f, k))
        if not placed:
            c["multiple"] = 1
            fams.append(dict(generator=c, members=[]))
    for f in fams:                                              # members re-expressed against the final generator
        g = f["generator"]
        for c in f["members"]:
            c["multiple"] = _multiple_of(c, g, n, tol_z, tol_phi) or c.get("multiple", 0)
        f["members"].sort(key=lambda c: c["multiple"])
        f["rank"] = max([g["rank"]] + [c["rank"] for c in f["members"]])
    fams.sort(key=lambda f: -f["rank"])
    for i, f in enumerate(fams):
        for c in [f["generator"]] + f["members"]:
            c["family"] = i + 1
    for f in fams:
        g = f["generator"]
        if "_finer" in g:
            f2, k = g["_finer"]
            g["note"] = f"a finer lattice than family {fams.index(f2) + 1}: every {_nth(k)} step is its generator"
    if fams:                                                    # other families landing on family 1's lattice
        g1 = fams[0]["generator"]
        for f in fams[1:]:
            g = f["generator"]
            if g["note"]:
                continue
            for q in range(2, 9):
                k = _multiple_of(dict(rise_a=q * g["rise_a"], twist_deg=q * g["twist_deg"]), g1, n, tol_z, tol_phi)
                if k:
                    g["note"] = (f"every {_nth(q)} step lands on family 1's lattice ({q} steps = {k} of family 1's "
                                 f"generator): a near-miss")
                    break
    for c in cands:
        c.pop("_finer", None)
    return fams


def _outer_radius(v: torch.Tensor, apix: float, z_fraction: float = 0.5) -> float:
    """The filament's outer radius (A) from the radial density profile of the central part of a map whose axis is z:
    where the density above the solvent level falls below 10 % of its peak, + 5 A."""
    bz, by, bx = v.shape
    h = max(1, int(0.5 * z_fraction * bz))
    sl = v[bz // 2 - h:bz // 2 + h].mean(0)
    y = torch.arange(by, device=v.device, dtype=torch.float32) - by // 2
    x = torch.arange(bx, device=v.device, dtype=torch.float32) - bx // 2
    r = torch.sqrt(y[:, None] ** 2 + x[None, :] ** 2).round().long()
    nr = int(min(by, bx) // 2)
    prof = torch.zeros(nr, device=v.device).index_add_(0, r[r < nr], sl[r < nr])
    cnt = torch.zeros(nr, device=v.device).index_add_(0, r[r < nr], torch.ones_like(sl[r < nr]))
    prof = (prof / cnt.clamp_min(1)).cpu().numpy()
    bg = float(np.median(prof[int(0.85 * nr):])) if nr > 8 else 0.0
    p = prof - bg
    if p.max() <= 0:
        return 0.45 * min(by, bx) * apix
    above = np.flatnonzero(p > 0.1 * p.max())
    return float(min((above.max() + 1) * apix + 5.0, 0.48 * min(by, bx) * apix))


def _cc_central(a: torch.Tensor, s: torch.Tensor, apix: float, z_percentage: float, outer_a: float | None) -> float:
    """Correlation of a map with its symmetrised copy in the central z_percentage, within the filament's radius."""
    bz = a.shape[0]
    h = max(1, int(0.5 * z_percentage * bz))
    x, y = gpu.exact(a[bz // 2 - h:bz // 2 + h]), gpu.exact(s[bz // 2 - h:bz // 2 + h])   # (float32 sums of ~1e7
    if outer_a:                                                                       # voxels: cc 1.01 on CPU)
        m = hx.cylinder_mask(x.shape, apix, outer_a, dev=x.device).double()
        x, y = x * m, y * m
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / ((x * x).sum().sqrt() * (y * y).sum().sqrt()).clamp_min(1e-12))


def _rz_matrix(phi_deg: float, dev) -> torch.Tensor:
    a = math.radians(phi_deg)
    return torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]], device=dev)


def side_view_layer_lines(v: torch.Tensor, apix: float, width_a: float) -> dict:
    """helical.layer_lines of the map's projection along y (the axis, z, along the image's x)."""
    img = v.sum(1).T.float().cpu().numpy()                       # (x across, z along)
    return hx.layer_lines(img, apix, width_a=width_a)


def coarse_candidates(s: HelicalSearchSettings, rise_min_a: float, ns=(1,), rise_max_a: float = float("inf"),
                      twist_range=(-180.0, 180.0)) -> list[dict]:
    """The fine candidates of the settings' coarse operator: rise_k / k, (twist_k + 360 j / n) / k for j = 0 .. k-1
    (twist is defined modulo 360 / n under Cn; every k with rise_k / k in [rise_min_a, rise_max_a] when coarse_k is 0),
    for each n in ns, within the twist window (after wrapping to the Cn range)."""
    R, T = float(s.coarse_rise_a or 0), float(s.coarse_twist_deg or 0)
    if R <= 0:
        return []
    ks = [int(s.coarse_k)] if int(s.coarse_k or 0) > 0 else list(range(1, max(1, int(R / max(rise_min_a, 0.1))) + 1))
    out = []
    for n in ns:
        for k in ks:
            if not rise_min_a <= R / k <= rise_max_a:
                continue
            for m in range(k):
                t = float(_wrapn((T + 360.0 * m / n) / k, n))
                if not twist_range[0] <= t <= twist_range[1]:
                    continue
                c = dict(rise_a=R / k, twist_deg=t, k=k, m=m, source=f"coarse {k} x",
                         seed=f"{R:g} A / {T:g} deg, k {k}, m {m}", force=len(ks) == 1)
                if not any(abs(o["rise_a"] - c["rise_a"]) < 1e-6 and abs(o["twist_deg"] - t) < 1e-6 for o in out):
                    out.append(c)
    return out


def _same_screw(a: dict, b: dict, n: int, tol_z: float, tol_phi: float) -> bool:
    return (abs(a["rise_a"] - b["rise_a"]) <= max(0.003 * b["rise_a"], 0.2 * min(tol_z, b["rise_a"]))
            and abs(_wrapn(a["twist_deg"] - b["twist_deg"], n)) <= max(0.3, 0.5 * tol_phi))


def score_list(cc: hx.CylindricalCorrelation, cands: list[dict], n: int) -> list[dict]:
    """Given candidates scored on a map's correlation (all steps: score, coverage of the strong peaks, peaks along
    the path, rank = their product), each refined first by refine_symmetry within 1 % / 0.3 deg, best first."""
    if not cands:
        return []
    H = strong_peaks(cc, n, 1.5 * cc.width_z_a)
    out = []
    for c in cands:
        r = hx.refine_symmetry(None, cc.apix, float(c["rise_a"]), float(_wrapn(c["twist_deg"], n)), f"C{n}", cc=cc,
                               rise_frac=0.01, twist_range_deg=0.3)
        out.append(dict({k: v for k, v in c.items() if k in ("k", "m", "rank", "source", "sym")},
                        rise_a=float(r["rise_a"]), twist_deg=float(_wrapn(r["twist_deg"], n)),
                        given_rise_a=round(float(c["rise_a"]), 4), given_twist_deg=round(float(c["twist_deg"]), 4)))
    R_ = np.array([c["rise_a"] for c in out])
    T_ = np.array([c["twist_deg"] for c in out])
    sc, cov, pf = _score(cc, R_, T_, n), coverage(R_, T_, H, n, cc.width_z_a, cc.width_phi_deg), \
        peak_fraction(cc, R_, T_, n)
    for c, a, b, f in zip(out, sc, cov, pf):
        c.update(rise_a=round(c["rise_a"], 4), twist_deg=round(c["twist_deg"], 4), score=round(float(a), 4),
                 coverage=round(float(b), 3), peaks=round(float(f), 3), rank_score=round(float(a * b * f), 4))
    out.sort(key=lambda c: -c["rank_score"])
    return out


def choose_coarse(cands: list[dict], given: list[dict], n: int, cc) -> list[dict]:
    """The coarse operator's fine candidates (score_list'ed), the chosen one first: every one of them is a sub-multiple
    of a lattice point the lower-resolution map showed, so the helix is among them; of those that cover the map's
    strong peaks (coverage >= 0.95 x the best coverage: a coarser candidate misses the peaks between its steps), the
    highest score, a candidate the power-spectrum index also proposed counting 10 % more. Not rank_score: its
    peaks term (steps that are peaks along the path) penalises a fine rise whose half steps the map cannot separate
    (TMV, the map refined with 16 x the generator: the generator 1.399 A / 22.05 deg covers 100 % of the peaks with
    peaks 0.62, the 8-fold 11.19 A / 176.4 deg 56 % with peaks 1.00 and the higher rank_score)."""
    if not cands:
        return cands
    cmax = max(c["coverage"] for c in cands)
    for c in cands:
        c["index_match"] = any(_same_screw(c, g, n, cc.width_z_a, cc.width_phi_deg) for g in given)
    ok = [c for c in cands if c["coverage"] >= 0.95 * cmax]
    ch = max(ok, key=lambda c: c["score"] * (1.1 if c["index_match"] else 1.0))
    ch["chosen"] = True
    return [ch] + [c for c in cands if c is not ch]


POLISH_TWIST_DEG = 15.0   # axis auto: the alignment with a screw whose twist is under this is polished (align_axis)
SUB_TRY = 3            # axis auto, a best screw with a twist under POLISH_TWIST_DEG: the best this many sub-multiples of the best screw get an axis alignment and a pass
SUB_CC = 0.9           # ... a sub-multiple whose symmetry correlation on its own axis is this x the best's (and its
SUB_PEAKS = 0.8        #     steps peaks along its path at least this often) is the helix, the best its multiple
SUB_MAX = 400          # ... of at most this many enumerated (finest rise: the window's lower end)


MODEL_FIELDS = ("cv_cc", "cv_z", "cv_tie", "mock_cc", "mock_z", "mock_line", "model_z", "model_rank", "ll_explained",
                "ll_index", "ll_rank")


def annotate_rows(rows: list[dict], model: dict, n: int, tol_z: float, tol_phi: float):
    """The second stage's scores (helmodel.second_stage) on the table's rows (the same screw)."""
    own = [c for c in model["ranked"] if int(c.get("n") or n) == n]
    for x in rows:
        # the pool's own screw first (the same rise / twist), else the nearest within the correlation peak
        m = next((c for c in own if abs(c["rise_a"] - x["rise_a"]) <= 1e-3 * x["rise_a"]
                  and abs(_wrapn(c["twist_deg"] - x["twist_deg"], n)) <= 0.01), None) \
            or next((c for c in own if _same_screw(x, c, n, tol_z, tol_phi)), None)
        if m is not None:
            x.update({k: _clean(m[k]) for k in MODEL_FIELDS if k in m})


def model_warnings(model: dict, g1: dict, n: int, tol_z: float, tol_phi: float) -> list[str]:
    """A warning when the second stage's best is not family 1's generator (nor a member of its family)."""
    if not model or not model.get("ranked"):
        return []
    b = model["ranked"][0]
    out = []
    c = model.get("control") or {}
    if c and c.get("above", 99) < 1.0:
        out.append(f"the best screw of the second stage scores no better than its rise without twist "
                   f"({c['rise_a']:.3f} A / 0 deg): the map changes little along its axis - its subunits are not "
                   f"resolved about the axis (or it is a stack of rings); no candidate here is supported")
    if int(b.get("n") or n) != n:
        return out
    if _same_screw(b, g1, n, tol_z, tol_phi):
        return out
    what = ("a multiple of family 1's generator" if _multiple_of(b, g1, n, tol_z, tol_phi) else
            "a finer lattice than family 1's generator" if _multiple_of(g1, b, n, tol_z, tol_phi) else
            "not on family 1's lattice")
    return out + [f"the second stage (model scores) ranks {b['rise_a']:.4f} A / {b['twist_deg']:.4f} deg first "
                  f"({what}; model z {b.get('model_z')}) against family 1's {g1['rise_a']:.4f} A / "
                  f"{g1['twist_deg']:.4f} deg: compare them in the table"]


PG_TURN_TOL = 1.0      # a C1 screw this close (subunits per turn) to the detected n is the Cn test's lookalike
                       # (11.85 per turn was detected as C11 on a phantom and on a real map: within 0.5 it was missed)
PG_CV_SD = 2.0         # ... and it symmetrises the halves better than every Cn screw by this many null sds


def point_group_warnings(model: dict, n: int, dihedral: bool = False) -> list[str]:
    """Beside a detected Cn (or Dn) the C1 search's screws were scored too (helical_search): a warning when a C1 screw
    with about n subunits per turn symmetrises the half maps better than every Cn screw by more than PG_CV_SD null sds
    (a C1 helix that passed the Cn test), or when the second stage ranks a C1 screw first at all."""
    if not model or n <= 1 or not model.get("ranked"):
        return []
    pg = f"{'D' if dihedral else 'C'}{n}"
    rk = model["ranked"]
    one = [c for c in rk if int(c.get("n") or n) == 1]
    cnn = [c for c in rk if int(c.get("n") or n) == n]
    if not one:
        return []
    out = []
    # the larger of the two point groups' null sds (each group's z is against its own null)
    by = model.get("null_by_group") or {}
    sds = [((by.get(g) or {}).get("cv") or {}).get("sd") for g in ("C1", f"C{n}")]
    sds = [x for x in sds if hm._finite(x)] or \
        [x for x in [((model.get("null") or {}).get("cv") or {}).get("sd")] if hm._finite(x)]
    sd = max(sds) if sds else None
    with_cv = [c for c in one if hm._finite(c.get("cv_cc"))]
    cnn_cv = [c for c in cnn if hm._finite(c.get("cv_cc"))]
    if sd and with_cv and cnn_cv:
        b1 = max(with_cv, key=lambda c: c["cv_cc"])
        bn = max(cnn_cv, key=lambda c: c["cv_cc"])
        turn = 360.0 / max(abs(b1["twist_deg"]), 1e-6)
        z = (b1["cv_cc"] - bn["cv_cc"]) / max(sd, 1e-6)
        if abs(turn - n) <= PG_TURN_TOL and z > PG_CV_SD:
            out.append(f"point group {pg} was detected, but the C1 screw {b1['rise_a']:.4f} A / {b1['twist_deg']:.4f} "
                       f"deg ({turn:.2f} subunits per turn) symmetrises the half maps better than every {pg} screw "
                       f"(cross-validated cc {b1['cv_cc']:.3f} vs {bn['cv_cc']:.3f}, {z:.1f} null sd): a C1 helix with "
                       f"about {n} subunits per turn passes the {pg} test - search again with point group C1")
            return out
    b = rk[0]
    if int(b.get("n") or n) == 1:
        out.append(f"the second stage (model scores) ranks the C1 screw {b['rise_a']:.4f} A / {b['twist_deg']:.4f} deg "
                   f"first, above the detected {pg}: compare them in the table (point group column)")
    return out


def translation_warnings(best: dict, n: int, rise_min_a: float, axis: dict) -> list[str]:
    """[a warning] when the best screw is nearly a translation (twist under POLISH_TWIST_DEG) with room for finer
    lattices in the window (rise >= 2 x the smallest searched) and the axis was found by the search (axis auto): such
    a lattice point is often a multiple of the helix (TMV's 16-subunit point 22.5 A / -7.5 deg, its 23 A groove), it
    pins the axis only to ~1 deg, and a fine lattice does not survive that. Its sub-multiples were tried
    (axis["sub_multiples"]); none gave a finer lattice."""
    if axis.get("mode") != "auto" or best["rise_a"] < 2.0 * max(rise_min_a, 1e-6):
        return []
    tw = abs(float(_wrapn(best["twist_deg"], n)))
    if tw >= POLISH_TWIST_DEG:
        return []
    sm = axis.get("sub_multiples") or {}
    return [f"the best screw ({best['rise_a']:.3f} A, {best['twist_deg']:.3f} deg) is nearly a translation along the "
            f"axis: it may be a multiple of a finer helix (a lattice point k x rise, k x twist), and it fixes the axis "
            f"only to about a degree, which hides a fine lattice. Of its sub-multiples "
            + (f"{sm.get('scored', 0)} were scored and none gave a finer lattice on its own axis" if sm else
               "none lies in the rise window")
            + ": search a map with its axis already on z (a helical refinement's), or use the layer-line index"]


def unresolved_warnings(best: dict, n: int, outer_radius_a: float, res_a: float) -> list[str]:
    """[a warning] when a map of resolution res_a (A; 0 / None: not known) does not resolve the nearest subunits of the
    best candidate's lattice (helical.subunit_spacing at SEARCH_RADIUS_FRAC x the outer radius; unresolved from
    SEARCH_RESOLVE x the spacing, the rule of a refinement's rise / twist search): the correlation is then a
    continuous ridge and the rise and twist read from it mean nothing. A fine rise alone is no reason: TMV's 1.40 A rise
    is found on a 4 A map, whose nearest subunits are 20 A apart. (A phantom of 4.8 A / 179.4 deg, nearest subunits
    9.6 A apart, low-passed to 10.6 A: best 2.0 A / -0.25 deg C2 with no warning before this.)"""
    if not res_a or not res_a > 0 or not outer_radius_a:
        return []
    sp = hx.subunit_spacing(best["rise_a"], best["twist_deg"], hx.SEARCH_RADIUS_FRAC * float(outer_radius_a), n)
    if res_a < hx.SEARCH_RESOLVE * sp:
        return []
    return [f"the map ({res_a:.1f} A) does not resolve the nearest subunits of the best candidate's lattice "
            f"({sp:.1f} A apart at {hx.SEARCH_RADIUS_FRAC:g} x the outer radius): its rise and twist are not determined "
            f"by this map (a correlation ridge, not lattice points) - search a finer map, or take a lattice point "
            f"this map does resolve (a coarse operator) and refine from it"]


def _clean(v):
    """JSON-safe: a non-finite float (a cv score of a rise the box cannot hold) as None, lists / dicts through."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    return v


def model_data(model: dict | None, top: int = 15) -> dict | None:
    """The second stage's result as candidates.json / the summary keep it: the best `top` screws (rounded), the nulls,
    the identity, the subunit, the layer lines and the layer-line index's candidates."""
    if not model:
        return None
    keep = ("rise_a", "twist_deg", "sym", "source", "family", "c1_family", "multiple") + MODEL_FIELDS
    ranked = []
    for c in model["ranked"][:top]:
        x = {k: c[k] for k in keep if k in c}
        x["rise_a"], x["twist_deg"] = round(float(x["rise_a"]), 4), round(float(x["twist_deg"]), 4)
        ranked.append(x)
    return _clean(dict(ranked=ranked, null=model["null"], null_by_group=model.get("null_by_group"),
                identity=model["identity"], control=model.get("control"), mock=model["mock"],
                lines=model["lines"], fourier=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}
                                               for c in model["fourier"]],
                null_screws=model["null_screws"], seconds=model["seconds"],
                seconds_per_candidate=model["seconds_per_candidate"], notes=model["notes"]))


def helical_search(vol, apix: float, s: HelicalSearchSettings | None = None, halves=None, log=print,
                   dev=None, seeds=None) -> dict:
    """The search of the module docstring on a map (numpy / torch, (z, y, x), cubic). halves: optional half maps,
    symmetrised like the map. Returns dict(families (dicts: generator + members, as table rows), rows (the
    candidate table, best first), best (row), sym, aligned (the map with its axis on z), maps {family: symmetrised},
    halves (the best's symmetrised halves or None), axis (how the map was moved), cn, dihedral, outer_radius_a,
    layer_lines, landscape (dict for the figure / page), coarse (the coarse operator's fine candidates scored, or
    None), index (the seeds given, each scored on the map), seconds, warnings). seeds: candidates from elsewhere
    (dicts rise_a, twist_deg, source, rank: helindex.candidate_list), added to every pass."""
    s = s or HelicalSearchSettings()
    log = log or (lambda *a: None)
    t0 = time.time()
    dev = dev or gpu.default()
    v = torch.as_tensor(np.asarray(vol) if not torch.is_tensor(vol) else vol, dtype=torch.float32).to(dev)
    warnings = []
    pg = str(s.point_group or "search").strip()
    search_pg = pg.lower() in ("search", "auto", "")
    n_known, dih_known = (1, False) if search_pg else hx.parse_point_group(pg)
    rise_range = (float(s.rise_min_a), float(s.rise_max_a))
    twist_range = (float(s.twist_min_deg), float(s.twist_max_deg))
    if rise_range[0] < 0.5 * apix:
        warnings.append(f"rises below half a pixel ({0.5 * apix:.2f} A) are not searched: resample the map to a finer "
                        f"pixel for them")
    res_a = float(s.lowpass_a) or None
    axis_mode = str(s.axis or "auto").strip().lower()
    axis = dict(mode=axis_mode, tilt_deg=0.0, offset_a=0.0)
    eye, zero = torch.eye(3, device=dev), torch.zeros(3, device=dev)
    frames = [("the map's z axis", eye, zero, v)]
    if axis_mode == "auto":                                     # pass 1 on the principal axis (and on z: a short
        vs = hx._lowpass(v, apix, res_a) if res_a else v        # filament's principal axis can be off by degrees)
        a, com = hx._principal_axis(vs)
        R0 = hx._rot_to(a)
        axis["principal_tilt_deg"] = round(math.degrees(math.acos(min(1.0, abs(float(a[2]))))), 2)
        frames.insert(0, ("the density's principal axis", R0, com, hx.moved_map(v, R0, com)))
    outer = float(s.outer_radius_a) or _outer_radius(frames[0][3], apix)
    given = [dict(x, source=x.get("source") or "index") for x in (seeds or [])]
    lo_r = max(rise_range[0], 0.5 * apix)
    ns_pool = (n_known,) if not search_pg else tuple(range(1, max(1, int(s.cn_max)) + 1)) if int(s.coarse_k or 0) > 0 \
        else (1,)
    fine = coarse_candidates(s, lo_r, ns_pool, rise_range[1], twist_range)
    extra = given + fine

    def one_pass(m, label):
        cc = hx.CylindricalCorrelation(m, apix, s.inner_radius_a, outer, s.z_fraction, res_a, dev=dev,
                                       flip=search_pg or dih_known)
        H1 = strong_peaks(cc, 1, max(rise_range[0], 1.5 * cc.width_z_a))
        top_c = float(H1["c"].max()) if len(H1["c"]) else 0.0
        thr = max(0.2, 0.5 * top_c)
        n_cn, cn_scores = detect_cn(cc, s.cn_max, thr)
        n = n_cn if search_pg else n_known
        r = search_pass(cc, rise_range, twist_range, n, s.n_candidates, log=log, extra=extra)
        r.update(cc=cc, n=n, cn_scores=cn_scores, cn_threshold=round(thr, 3), top_peak=top_c)
        if r["families"]:
            g = r["families"][0]["generator"]
            log(f"[helsearch] {label}: C{n}, best {g['rise_a']:.4f} A / {g['twist_deg']:.4f} deg (score "
                f"{g['score']:.3f}, covers {100 * g['coverage']:.0f} % of the strong peaks), {len(r['families'])} "
                f"families, {time.time() - t0:.0f} s")
        return r

    passes = [(one_pass(m, f"pass 1 on {name}" if axis_mode == "auto" else "search"), R_, c_, m)
              for name, R_, c_, m in frames]
    passes = [p for p in passes if p[0]["families"]]
    if not passes:
        raise ValueError("no helical symmetry candidate in the window: widen the rise / twist range")
    r, R_start, c_start, aligned = max(passes, key=lambda p: p[0]["families"][0]["rank"])
    if axis_mode == "auto":
        # the axis from the symmetry correlation of pass 1's best family; when pass 2 on that axis does not explain
        # the map (a tilted map can rank a wrong screw first in pass 1), the next families' generators are tried
        tried = []
        starts = [(R_, c_) for _, R_, c_, _ in frames]
        # pass 1's best families of both frames, best first (a tilted map's pass 1 can rank a wrong screw first)
        # (each frame's best first: on a tilted phantom the frame whose pass 1 ranked higher led, on the GPU, to a
        # screw along the groove - 19.1 A / 52.4 deg for 22 / 60 - that covers every strong peak)
        firsts = [(p[0]["families"][0]["rank"], p[0]["families"][0]["generator"], p[0]["n"]) for p in passes]
        rest = [(f["rank"], f["generator"], p[0]["n"]) for p in passes for f in p[0]["families"][1:3]]
        p1_seeds = (sorted(firsts, key=lambda t: -t[0]) + sorted(rest, key=lambda t: -t[0]))[:3]
        # one alignment and pass 2 per screw: seeds converging on the same screw asked for the same alignment again
        # (the same starts: the same result; a map at 5 A/px with a 2.6 A rise and C11 took ~180 s per alignment)
        done = {}
        for _, g, n1 in p1_seeds:
            for _ in range(3):              # the axis from a screw, the search on that axis, again with its best
                # from both starts (the principal axis of a short or tilted filament can be 10+ deg off and the
                # coordinate search then stops in a local optimum): the better symmetry correlation
                key = (float(g["rise_a"]), float(g["twist_deg"]), int(n1))
                if key not in done:
                    # (a screw that is nearly a translation hardly feels a tilt: its alignment is polished)
                    al = max((hx.align_axis(v, apix, g["rise_a"], g["twist_deg"], f"C{n1}", outer, s.z_percentage,
                                            res_a, log=log, both_hands=False, start=st_,
                                            polish=abs(float(_wrapn(g["twist_deg"], n1))) < POLISH_TWIST_DEG)
                              for st_ in starts),
                             key=lambda a: a["cc"])
                    done[key] = (al, one_pass(al["map"], f"pass 2 (axis on z by the symmetry correlation of "
                                                         f"{g['rise_a']:.3f} A, {g['twist_deg']:.3f} deg)"))
                al, r2 = done[key]
                if not r2["families"]:
                    break
                tried.append((r2, al))
                b2, n1 = r2["families"][0]["generator"], r2["n"]
                if abs(b2["rise_a"] - g["rise_a"]) < 0.005 * g["rise_a"] and \
                        abs(_wrapn(b2["twist_deg"] - g["twist_deg"], n1)) < 0.5:
                    break
                g = b2
            # stop early only on a map the screw explains almost fully (a phantom, a symmetrised map); otherwise every
            # seed is followed and the best rank kept (TMV's C1 map: symmetry correlation 0.62)
            if tried and tried[-1][0]["families"][0]["generator"]["coverage"] >= 0.95 and \
                    tried[-1][0]["families"][0]["generator"].get("peaks", 1.0) >= 0.9 and tried[-1][1]["cc"] >= 0.9:
                break
        if not tried:
            raise ValueError("no helical symmetry candidate on the aligned map")
        r, al = max(tried, key=lambda t: t[0]["families"][0]["rank"])
        # a finer lattice behind the best. A lattice point with a small twist (TMV's 16-subunit point, 22.5 A /
        # -7.5 deg) is nearly a translation: its symmetry correlation hardly feels a tilt of the axis, the alignment
        # with it ends up to ~1 deg off (polished; 1 - 2.5 deg before), and there the fine lattice it belongs to is
        # blurred and no pass finds it. For such a best, its sub-multiples (rise / k, (twist + 360 j / n) / k) are
        # scored on this frame; the axis is aligned again with a few of them (a fine screw pins it to ~0.1 deg), and
        # a pass on that axis that finds a finer lattice than the best is followed once more and joins the others
        g0, n0 = r["families"][0]["generator"], r["n"]
        if SUB_TRY > 0 and abs(float(_wrapn(g0["twist_deg"], n0))) < POLISH_TWIST_DEG:
            st_ = HelicalSearchSettings(coarse_rise_a=float(g0["rise_a"]), coarse_twist_deg=float(g0["twist_deg"]),
                                        coarse_k=0)
            subs = [c for c in coarse_candidates(st_, lo_r, (n0,), min(rise_range[1], r["cc"].max_lag_a), twist_range)
                    if c["k"] > 1][:SUB_MAX]
            ranked = score_list(r["cc"], subs, n0) if subs else []
            n_sub = 0
            finer = []                          # sub-multiples that are symmetries of the map on their own axis
            if ranked:
                # which of them: those that cover the frame's strong peaks, by score (choose_coarse's rule), then
                # the best rank
                cmax = max(c["coverage"] for c in ranked)
                cover = sorted((c for c in ranked if c["coverage"] >= 0.95 * cmax), key=lambda c: -c["score"])
                pick = cover[:SUB_TRY - 1] + [c for c in ranked if c not in cover[:SUB_TRY - 1]][:1]
                for c in pick:
                    # from the best's frame, and from its direction through the density's centre: a screw that is
                    # nearly a translation does not feel where across the box its axis runs, a real one does (the
                    # true 4.8 A / 179.4 deg of a noisy map: 0.80 from the 9.6 A / -1.2 deg frame, 0.94 on its axis)
                    cur, sts_ = c, [(al["R"], al["c_px"]), (al["R"], com)]
                    for _ in range(2):          # the axis from the candidate, then from what the pass there found
                        try:
                            al2 = max((hx.align_axis(v, apix, cur["rise_a"], cur["twist_deg"], f"C{n0}", outer,
                                                     s.z_percentage, res_a, log=log, both_hands=False, start=st2_)
                                       for st2_ in sts_), key=lambda a_: a_["cc"])
                        except ValueError:      # (a rise that does not fit the box's central part)
                            break
                        r2 = one_pass(al2["map"], f"pass on the axis of {cur['rise_a']:.3f} A, "
                                                  f"{cur['twist_deg']:.3f} deg (a sub-multiple of the best)")
                        if not r2["families"] or r2["n"] != n0:
                            break
                        # the finer screw is the helix when, on its own axis, it symmetrises the map as well as the
                        # best does (a true finer symmetry: the best is its multiple; a false one averages the density
                        # away), covers the strong peaks and its steps are peaks along its path (not a screw finer
                        # than the density's own period: peak_fraction ~0.5 there)
                        me = score_list(r2["cc"], [dict(cur, rise_a=cur["rise_a"], twist_deg=cur["twist_deg"])], n0)[0]
                        if cur["rise_a"] <= 0.75 * g0["rise_a"] and al2["cc"] >= SUB_CC * al["cc"] and \
                                me["peaks"] >= SUB_PEAKS and me["coverage"] >= 0.95:
                            finer.append((me, r2, al2))
                        b2 = r2["families"][0]["generator"]
                        if b2["rise_a"] > 0.75 * g0["rise_a"]:     # the same coarse point again: nothing finer found
                            break
                        tried.append((r2, al2))
                        n_sub += 1
                        if _same_screw(b2, cur, n0, r2["cc"].width_z_a, r2["cc"].width_phi_deg):
                            break
                        cur, sts_ = b2, [(al2["R"], al2["c_px"])]
            r, al = max(tried, key=lambda t: t[0]["families"][0]["rank"])
            if finer and r["families"][0]["generator"]["rise_a"] > 0.75 * g0["rise_a"]:
                # the passes still rank the coarse point first (noise: a 2 x lattice of a pseudo-2_1 helix): the
                # finest sub-multiple that is a symmetry stands, first in its own frame's table
                me, r, al = min(finer, key=lambda t: (round(t[0]["rise_a"], 3), -t[2]["cc"]))
                fam_ = r["families"]
                k_ = next((k for k, f in enumerate(fam_) if _same_screw(f["generator"], me, n0, r["cc"].width_z_a,
                                                                         r["cc"].width_phi_deg)), None)
                if k_ is None:
                    g_ = dict(rise_a=me["rise_a"], twist_deg=me["twist_deg"], score=me["score"], coverage=me["coverage"],
                              peaks=me["peaks"], rank=me["rank_score"], k_max=r["cc"].k_max(float(me["rise_a"])),
                              source="sub-multiple", multiple=1,
                              note="a sub-multiple of the search's best that symmetrises the map as well")
                    fam_.insert(0, dict(generator=g_, members=[], rank=g_["rank"]))
                else:
                    fam_.insert(0, fam_.pop(k_))
                    fam_[0]["generator"]["note"] = (fam_[0]["generator"].get("note", "") + " a sub-multiple of the "
                                                    "search's best that symmetrises the map as well").strip()
            axis["sub_multiples"] = dict(scored=len(ranked), frames=n_sub)
        aligned = al["map"]
        Rz = al["R"]
        axis.update(tilt_deg=round(math.degrees(math.acos(max(-1.0, min(1.0, abs(float(Rz[2, 2])))))), 2),
                    offset_a=round(float(torch.linalg.norm(al["c_px"][:2])) * apix, 2), cc=al["cc"],
                    R=np.round(Rz.cpu().numpy(), 6).tolist(), c_px=np.round(al["c_px"].cpu().numpy(), 3).tolist(),
                    tried=len(tried))
    cc, n = r["cc"], r["n"]
    fam = r["families"]
    fine = coarse_candidates(s, lo_r, (n,), min(rise_range[1], cc.max_lag_a), twist_range) if fine else []
    coarse = choose_coarse(score_list(cc, fine, n), given, n, cc) if fine else None
    search_best = None
    if coarse:                                  # the coarse operator's chosen fine candidate is family 1 (the helix is
        ch = coarse[0]                          # one of them; the search's own best is kept as search_best)
        i = next((i for i, f in enumerate(fam)
                  if _same_screw(f["generator"], ch, n, cc.width_z_a, cc.width_phi_deg)), None)
        if i != 0:
            g0 = fam[0]["generator"]
            search_best = dict(rise_a=round(g0["rise_a"], 4), twist_deg=round(g0["twist_deg"], 4),
                               score=round(g0["score"], 4), coverage=round(g0["coverage"], 3))
            if i is None:
                g = dict(rise_a=ch["rise_a"], twist_deg=ch["twist_deg"], score=ch["score"], coverage=ch["coverage"],
                         peaks=ch["peaks"], rank=ch["rank_score"], k_max=cc.k_max(float(ch["rise_a"])),
                         source=ch.get("source", "coarse"), multiple=1,
                         note=f"the coarse operator's fine candidate (k {ch.get('k')}, m {ch.get('m')})")
                fam.insert(0, dict(generator=g, members=[], rank=g["rank"]))
            else:
                fam.insert(0, fam.pop(i))
    best = fam[0]["generator"]
    # dihedral: a 2-fold axis perpendicular to z
    dih = None
    dihedral = False
    if search_pg or dih_known:
        dih = dihedral_axis(cc, best["rise_a"], n)
        # a helix of round blobs is nearly dihedral (C1 phantoms: 0.40 against lattice peaks of 0.70): a 2-fold
        # counts when it correlates nearly as well as the strongest lattice point
        dihedral = dih_known if not search_pg else dih["cc"] >= max(0.3, 0.75 * r["top_peak"])
        dih["detected"] = bool(dihedral)
    sym = f"{'D' if dihedral else 'C'}{n}"
    if dihedral:                                                # the 2-fold on x at z = 0
        R = _rz_matrix(dih["phi0_deg"], dev)
        aligned = hx.moved_map(aligned, R, torch.tensor([0.0, 0.0, dih["z0_a"] / apix], device=dev))
        axis["dihedral_frame"] = dict(phi0_deg=dih["phi0_deg"], z0_a=dih["z0_a"])
    hal = None                                                  # the half maps on the same frame
    if halves is not None:
        hal = []
        for h in halves:
            hv = torch.as_tensor(np.asarray(h) if not torch.is_tensor(h) else h, dtype=torch.float32).to(dev)
            if axis_mode == "auto":
                hv = hx.moved_map(hv, torch.as_tensor(axis["R"], device=dev, dtype=torch.float32),
                                  torch.as_tensor(axis["c_px"], device=dev, dtype=torch.float32))
            if dihedral:
                hv = hx.moved_map(hv, _rz_matrix(dih["phi0_deg"], dev),
                                  torch.tensor([0.0, 0.0, dih["z0_a"] / apix], device=dev))
            hal.append(hv)
    model = None
    c1_families = []
    if s.model_score:                                           # the second stage: every family's screws, the index's
        pool = [dict(rise_a=c["rise_a"], twist_deg=c["twist_deg"], source=c.get("source", ""), family=i + 1,
                     multiple=int(c.get("multiple", 1)))
                for i, f in enumerate(fam) for c in [f["generator"]] + f["members"]]
        for x in given:
            pool.append(dict(rise_a=float(x["rise_a"]), twist_deg=float(_wrapn(x["twist_deg"], n)),
                             source=x.get("source") or "index"))
        if search_pg and n > 1:
            # a C1 helix with about n subunits per turn passes the Cn test (its copies turned by 360 / n deg land
            # next to the subunits of the turn above or below when the rise is under the map's resolution along z):
            # the C1 search on the same frame joins the pool, and the half maps decide between the point groups
            try:
                cc1 = hx.CylindricalCorrelation(aligned, apix, s.inner_radius_a, outer, s.z_fraction, res_a, dev=dev,
                                                flip=True)
                r1 = search_pass(cc1, rise_range, twist_range, 1, s.n_candidates, log=log, extra=extra)
                c1_families = r1["families"]
                pool += [dict(rise_a=c["rise_a"], twist_deg=c["twist_deg"], n=1, c1_family=i + 1,
                              multiple=int(c.get("multiple", 1)), source="C1 search")
                         for i, f in enumerate(c1_families) for c in [f["generator"]] + f["members"][:3]]
                if c1_families:
                    g = c1_families[0]["generator"]
                    log(f"[helsearch] C{n} detected: the C1 search beside it, best {g['rise_a']:.4f} A / "
                        f"{g['twist_deg']:.4f} deg ({360 / max(abs(g['twist_deg']), 1e-6):.2f} subunits per turn), "
                        f"{len(c1_families)} families")
            except Exception as e:  # noqa: BLE001 - an extra source: the search's result stands
                warnings.append(f"the C1 search beside C{n} failed: {e}")
                log(f"[helsearch] warning: the C1 search beside C{n} failed: {e}")
        try:
            model = hm.second_stage(aligned, apix, pool, n, cc=cc, halves=hal, outer_a=outer,
                                    inner_a=float(s.inner_radius_a), z_percentage=s.z_percentage,
                                    z_fraction=s.z_fraction, rise_range=rise_range, twist_range=twist_range,
                                    n_null=int(s.model_null), n_fourier=int(s.layer_line_candidates), lowpass_a=res_a or 0.0,
                                    log=log, dev=dev)
        except Exception as e:  # noqa: BLE001 - a second opinion: never the job's failure, the search's result stands
            warnings.append(f"the second stage (model scores) failed: {e}")
            log(f"[helsearch] warning: the second stage failed: {e}")
    # the table: every family's generator and members, best family first
    rows = []
    for i, f in enumerate(fam):
        for c in [f["generator"]] + f["members"][:3]:          # (its smallest multiples: room for other families)
            row = _row(c, n, dihedral and i == 0)               # (the 2-fold found is family 1's)
            row.update(family=i + 1, multiple=int(c.get("multiple", 1)),
                       role="generator" if c is f["generator"] else f"{c.get('multiple', 0)} × generator",
                       note=c.get("note", ""), source=c.get("source", ""))
            rows.append(row)
    rows = rows[:max(1, int(s.n_candidates))]
    # layer lines: an independent ranking of |twist| / rise and each candidate's score in it
    ll = side_view_layer_lines(aligned, apix, 2 * outer)
    lo, hi = max(rise_range[0], 0.5 * apix), min(rise_range[1], cc.max_lag_a)
    step = max(0.25 * apix, (hi - lo) / 400)
    tmax = min(180.0 / n, max(abs(twist_range[0]), abs(twist_range[1])))
    grid_r, grid_t = (a.reshape(-1) for a in np.meshgrid(np.arange(lo, hi + 1e-9, step),
                                                           np.arange(0.05, tmax + 1e-9, 0.25), indexing="ij"))
    gs, gn = hx.layer_line_scores(ll, grid_r, grid_t, n_lines=8, max_order=20, cn=n)
    ll_top = []
    if gs is not None:
        ok = gn > 0
        o = np.flatnonzero(ok)[np.argsort(-gs[ok], kind="stable")][:10]
        ll_top = [dict(rise_a=round(float(grid_r[i]), 3), twist_abs_deg=round(float(grid_t[i]), 2),
                       score=round(float(gs[i]), 2)) for i in o]
        cs, _ = hx.layer_line_scores(ll, [x["rise_a"] for x in rows], [x["twist_deg"] for x in rows], n_lines=8,
                                     max_order=20, cn=n)
        for x, v_ in zip(rows, cs):
            x["layer_line_score"] = round(float(v_), 2)
            x["layer_line_pct"] = round(float(100.0 * (gs[ok] > v_).mean()), 2) if ok.any() else None   # share of
            #                                         the grid scoring higher (none scored: a window under 0.05 deg)
    # symmetrised maps: the best `maps` families' generators
    maps = {}
    for i, f in enumerate(fam[:max(1, int(s.maps))]):
        g = f["generator"]
        sm = hx.symmetrize_helical(aligned, apix, g["rise_a"], g["twist_deg"], f"{'D' if dihedral and i == 0 else 'C'}{n}",
                                   s.z_percentage, log=None)
        maps[i + 1] = sm
        cc_in = _cc_central(aligned, sm, apix, s.z_percentage, outer)
        for x in rows:
            if x["family"] == i + 1 and x["role"] == "generator":
                x["symmetry_cc"] = round(cc_in, 4)
                x["map"] = i + 1
    hs = None
    if hal is not None and s.halves:
        hs = [hx.symmetrize_helical(hv, apix, best["rise_a"], best["twist_deg"], sym, s.z_percentage, log=None)
              for hv in hal]
    for x in rows:                                              # which rows the index / the coarse operator proposed
        for sd in given:
            if _same_screw(x, sd, n, cc.width_z_a, cc.width_phi_deg):
                x["index_rank"] = int(sd.get("rank", 0)) or None
                break
        for sd in fine:
            if _same_screw(x, sd, n, cc.width_z_a, cc.width_phi_deg):
                x["coarse_m"] = sd["m"]
                break
    index = score_list(cc, given, n) if given else None
    if model is not None:
        annotate_rows(rows, model, n, cc.width_z_a, cc.width_phi_deg)
        warnings += point_group_warnings(model, n, dihedral)
        warnings += model_warnings(model, fam[0]["generator"], n, cc.width_z_a, cc.width_phi_deg)
    if coarse:
        b0 = coarse[0]
        log(f"[helsearch] the coarse operator {s.coarse_rise_a:g} A / {s.coarse_twist_deg:g} deg: of its "
            f"{len(coarse)} fine candidates {b0['rise_a']:.4f} A / {b0['twist_deg']:.4f} deg (k {b0.get('k')}, score "
            f"{b0['score']:.3f}, covers {100 * b0['coverage']:.0f} % of the strong peaks"
            + (", also the index's" if b0.get("index_match") else "") + ")")
    best_row = next(x for x in rows if x["family"] == 1 and x["role"] == "generator")
    best_row["sym"] = sym
    if best["coverage"] < 0.6:
        warnings.append(f"the best candidate explains only {100 * best['coverage']:.0f} % of the map's strongest "
                        f"correlation peaks: the symmetry may lie outside the window, or the map is not helical")
    warnings += unresolved_warnings(best_row, n, outer, float(s.lowpass_a or 0))
    warnings += translation_warnings(best_row, n, lo_r, axis)
    if len(fam) > 1 and fam[1]["rank"] > 0.9 * fam[0]["rank"]:
        g2 = fam[1]["generator"]
        warnings.append(f"family 2 ({g2['rise_a']:.3f} A, {g2['twist_deg']:.3f} deg) ranks nearly as high: compare "
                        f"their symmetrised maps")
    land = dict(values=r["landscape"], rise_axis=r["rise_axis"], twist_axis=r["twist_axis"],
                peaks=dict(phi_deg=r["peaks"]["phi_deg"].tolist(), z_a=r["peaks"]["z_a"].tolist(),
                           c=r["peaks"]["c"].tolist()))
    return dict(families=fam, rows=rows, best=best_row, sym=sym, n=n, cc=cc, aligned=aligned, maps=maps, halves=hs,
                axis=axis, coarse=coarse, index=index, search_best=search_best, model=model,
                cn=r["cn_scores"], cn_threshold=r["cn_threshold"], dihedral=dih, outer_radius_a=round(outer, 1),
                layer_lines=ll, layer_line_top=ll_top, landscape=land, width_z_a=round(cc.width_z_a, 3),
                width_phi_deg=round(cc.width_phi_deg, 3), z_extent_a=round(cc.z_extent_a, 1), apix=apix,
                seconds=round(time.time() - t0, 1), warnings=warnings)


# --------------------------------------------------------------------------------------------- figures
@themed
def landscape_figure(path: str, land: dict, rows: list[dict], title_: str = "Helical symmetry search"):
    """The one-step correlation over the window (rise vs twist), the candidates marked by family (number at the
    generator, small marks at its multiples)."""
    S, rr, tt = np.asarray(land["values"]), np.asarray(land["rise_axis"]), np.asarray(land["twist_axis"])
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    fig.subplots_adjust(left=0.1, right=0.97, top=top(fig, 0.75), bottom=0.12)
    if S.size:
        ax.imshow(S, origin="lower", aspect="auto", cmap=T.density, extent=(tt[0], tt[-1], rr[0], rr[-1]),
                  vmin=0, vmax=max(1e-3, float(np.nanquantile(S, 0.999))))
    for x in rows:
        col = T.series[(x["family"] - 1) % len(T.series)]
        gen = x["role"] == "generator"
        ax.plot([x["twist_deg"]], [x["rise_a"]], "o", ms=9 if gen else 5, mfc="none", mec=col, mew=1.6 if gen else 1.0,
                label=f"{x['family']}: {x['rise_a']:.3f} Å, {x['twist_deg']:.3f}°" if gen and x["family"] <= 4 else None)
        if gen:
            ax.annotate(str(x["family"]), (x["twist_deg"], x["rise_a"]), xytext=(6, 4), textcoords="offset points",
                        color=col, fontsize=9, fontweight="bold")
    ax.set_xlabel("twist (°)")
    ax.set_ylabel("rise (Å)")
    if rows:
        ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=T.ink2)
    title(fig, title_, "correlation of the map with its copy moved one screw step; circles: families (number at the "
                       "generator, small: its multiples)")
    fig.savefig(path, dpi=110)
    plt.close(fig)


@themed
def layer_line_figure(path: str, ll: dict, best: dict, n: int = 1, title_: str = "Layer lines"):
    """The side view's amplitude spectrum (log) and its layer-line profile, with the lines the best candidate allows
    (Z = (n_b twist / 360 + m) / rise; label: lowest Bessel order)."""
    A, Z, prof = np.asarray(ll["amplitude"]), np.asarray(ll["Z"]), np.asarray(ll["profile"])
    b = len(Z)
    zmax = float(Z.max())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    fig.subplots_adjust(left=0.07, right=0.98, top=top(fig, 0.75), bottom=0.13, wspace=0.22)
    Rax = (np.arange(b) - b // 2) / (b * ll["apix"])
    a1.imshow(np.log1p(A / max(np.median(A), 1e-12)), origin="lower", aspect="auto", cmap=T.density,
              extent=(Z[0], Z[-1], Rax[0], Rax[-1]))
    a1.set_xlim(0, zmax)
    a1.set_xlabel("Z along the axis (1/Å)")
    a1.set_ylabel("R across (1/Å)")
    a2.plot(Z[Z > 0], prof[Z > 0], color=T.ink2, lw=1.0)
    a2.set_xlabel("Z along the axis (1/Å)")
    a2.set_ylabel("amplitude summed across (rel.)")
    for zp in ll.get("peaks_z", [])[:8]:
        a2.axvline(zp, color=T.ink3, lw=0.6, ls=":")
    if best:
        r, t = best["rise_a"], abs(best["twist_deg"])
        lines = {}
        for nb in range(-20, 21):
            if nb % max(1, n):
                continue
            for m in range(-20, 21):
                z = (nb * t / 360.0 + m) / r
                if 0 < z <= zmax:
                    k = round(z * b * ll["apix"])
                    if k not in lines or abs(nb) < abs(lines[k][1]):
                        lines[k] = (z, nb)
        for z, nb in sorted(lines.values()):
            if abs(nb) <= 20:
                col = T.series[0] if abs(nb) <= 2 else T.series[1]
                a1.axvline(z, color=col, lw=0.6, alpha=0.6)
                a2.axvline(z, color=col, lw=0.8, alpha=0.7)
        note(a2, f"lines of {best['rise_a']:.3f} Å, {abs(best['twist_deg']):.3f}°\nblue: |n| ≤ 2, orange: higher "
                 f"orders\ndotted: observed", loc="upper right")
    title(fig, title_, "side view of the map (projection across the axis): its Fourier amplitudes and their sum per Z")
    fig.savefig(path, dpi=110)
    plt.close(fig)


@themed
def lags_figure(path: str, cc: hx.CylindricalCorrelation, rows: list[dict], n: int,
                title_: str = "Correlation at every screw step"):
    """C(k twist, k rise) against the axial lag k rise for the best families' generators: a true helix correlates
    at every step, a multiple only at its own."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    fig.subplots_adjust(left=0.1, right=0.97, top=top(fig, 0.75), bottom=0.14)
    gens = [x for x in rows if x["role"] == "generator"][:2]
    for i, x in enumerate(gens):
        K = cc.k_max(x["rise_a"])
        k = torch.arange(1, K + 1, device=cc.dev, dtype=torch.float32)
        c = torch.zeros(K, device=cc.dev)
        for m in range(n):
            c += cc.at(x["twist_deg"] * k + 360.0 * m / n, x["rise_a"] * k)
        c = (c / n).cpu().numpy()
        z = (k * x["rise_a"]).cpu().numpy()
        ax.plot(z, c, "o", ms=3.0 if K < 60 else 2.2, color=T.series[i], alpha=0.9,
                label=f"family {x['family']}: {x['rise_a']:.3f} Å, {x['twist_deg']:.3f}° (mean {x['score']:.3f})")
    ax.axhline(0, color=T.ink3, lw=0.6)
    ax.set_xlabel("axial lag k × rise (Å)")
    ax.set_ylabel("correlation")
    ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=T.ink2)
    title(fig, title_, "the map against its copy moved k screw steps, k = 1, 2, ...")
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- the job
THEN_REFINE = ("off", "fine", "coarse_first", "lattice", "auto")
LATTICE_RES_A = 10.0    # then_refine auto: a C1 map coarser than this does not show the lattice; with an index the
                        # refinement starts from the index's best lattice instead (MAVS, EMPIAR-10031: ab initio C1 of the
                        # thin segments refined to 14.9 A, the search there 2.86 A / -0.03 deg C2, nothing helical)


def helical_search_job(project: Project, map_in, index, s: HelicalSearchSettings, label: str = "") -> Job:
    """A HelicalSearch job on a job's map (map_in; "job:class" via s.cls) or s.map_path; index: a filament Class2D /
    Extract (or a Select of one) whose helical power spectra are indexed for candidates (helindex.py)."""
    params, ins = dict(params_of(s)), []
    if str(s.then_refine).lower() not in THEN_REFINE:
        raise ValueError(f"then_refine: one of {', '.join(THEN_REFINE)}")
    if (float(s.coarse_twist_deg or 0) or int(s.coarse_k or 0)) and not float(s.coarse_rise_a or 0) > 0:
        raise ValueError("coarse operator: give coarse_rise_a (and coarse_twist_deg)")
    if map_in in (None, "", 0):
        if not s.map_path:
            raise ValueError("helical symmetry search: give a map input or map_path")
    else:
        mj = project.job(map_in)
        ins.append(mj)
        params["map"] = mj.id
    if index not in (None, "", 0):              # (after the map: inputs[0] is the map job)
        ij = project.job(index)
        ins.append(ij)
        params["index"] = ij.id
    if not 0 < s.rise_min_a < s.rise_max_a:
        raise ValueError("rise range: 0 < rise_min_a < rise_max_a")
    if not -180.0 <= s.twist_min_deg < s.twist_max_deg <= 180.0:
        raise ValueError("twist range: -180 <= twist_min_deg < twist_max_deg <= 180")
    pg = str(s.point_group or "search").strip()
    if pg.lower() not in ("search", "auto", ""):
        hx.parse_point_group(pg)
    if str(s.axis).lower() not in ("auto", "z"):
        raise ValueError("axis: auto or z")
    return project.new_job("HelicalSearch", params, ins,
                           label or ("helsym" + (f"_on{params['map']:03d}" if "map" in params else "")))


def _strict(o):
    """o with every non-finite float as None (strict JSON)."""
    if isinstance(o, dict):
        return {k: _strict(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_strict(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def _write(path: str, v, apix: float):
    from .maputil import write_mrc
    write_mrc(path, v, apix)


def read_map_input(project: Project, job, s) -> dict:
    """The map a search reads: s.map_path, else the map job's (job.params["map"], class s.cls) with its half maps -
    voltools.job_maps' dict (map, half1, half2, apix, name, ...)."""
    from .voltools import _path, _read, job_maps
    if s.map_path:
        v, ap = _read(_path(project, s.map_path))
        return dict(map=v, half1=None, half2=None, apix=ap, name=os.path.basename(s.map_path), source=s.map_path)
    return job_maps(project, job.params["map"], s.cls)


def search_route(project: Project, job, s, inp: dict, seeds: list, index_info, index_warn, log=print) -> tuple[dict, dict]:
    """The search of a HelicalSearch (and of a HelicalSymmetry) on inp (read_map_input's dict) with the index's seeds:
    helical_search, then its files in the job's folder (map.mrc, aligned.mrc, familyNN_map.mrc, the symmetrised half
    maps, the figures, candidates.json). Returns (the summary, helical_search's result)."""
    from .plots3d import map_views_figure
    ap = inp["apix"]
    halves = [inp["half1"], inp["half2"]] if inp.get("half1") is not None and inp.get("half2") is not None else None
    log(f"[helsearch] {job.name}: {inp['name']}, box {inp['map'].shape[0]} at {ap:.4f} A/px; rise "
        f"{s.rise_min_a:g}-{s.rise_max_a:g} A, twist {s.twist_min_deg:g}..{s.twist_max_deg:g} deg, point group "
        f"{s.point_group}, axis {s.axis}")
    r = helical_search(inp["map"], ap, s, halves=halves, log=log, seeds=seeds)
    r["index_info"] = index_info
    if index_warn:
        r["warnings"].append(index_warn)
    best = r["best"]
    res_map = 0.0                                # the map job's own resolution, when its summary has one
    if not s.map_path and job.params.get("map") not in (None, "", 0):
        try:
            res_map = float(map_resolution(project, project.job(job.params["map"])) or 0.0)
        except (ValueError, KeyError, TypeError):
            res_map = 0.0
    if res_map > float(s.lowpass_a or 0):        # (a coarser low-pass was judged inside helical_search)
        r["warnings"] += unresolved_warnings(best, r["n"], r["outer_radius_a"], res_map)
    # maps: map.mrc = the best family's symmetrised map (a map job other jobs use), the input on the helical frame,
    # the other families' symmetrised maps
    _write(job.out("map.mrc"), r["maps"][1], ap)
    _write(job.out("aligned.mrc"), r["aligned"], ap)
    for f, m in r["maps"].items():
        if f > 1:
            _write(job.out(f"family{f:02d}_map.mrc"), m, ap)
    res_unmasked = None
    if r["halves"] is not None:
        for i, h in enumerate(r["halves"]):
            _write(job.out(f"half{i + 1}_unfil.mrc"), h, ap)
        from .abinitio import fsc_maps
        from .maputil import resolution_from_fsc as _res
        f = fsc_maps(r["halves"][0], r["halves"][1]).cpu().numpy()
        res_unmasked = round(_res(f, r["halves"][0].shape[0] * ap, 0.143), 2)
    # figures
    landscape_figure(job.out("landscape.png"), r["landscape"], r["rows"], f"{job.name} · helical symmetry of {inp['name']}")
    layer_line_figure(job.out("layer_lines.png"), r["layer_lines"], best, r["n"], f"{job.name} · layer lines")
    lags_figure(job.out("lags.png"), r["cc"], r["rows"], r["n"], f"{job.name} · correlation at every screw step")
    map_views_figure(job.out("map_views.png"), [r["aligned"].cpu().numpy(), r["maps"][1].cpu().numpy()],
                     ["input, axis on z", f"symmetrised: {best['rise_a']:.3f} Å, {best['twist_deg']:.3f}°, {r['sym']}"],
                     f"{job.name} · {inp['name']}")
    # the page's data: the table, the landscape (downsampled), the strong peaks
    land = r["landscape"]
    S = np.asarray(land["values"])
    sr, st = max(1, int(math.ceil(S.shape[0] / 300))), max(1, int(math.ceil(S.shape[1] / 400)))
    data = dict(rows=r["rows"], best=best, sym=r["sym"],
                landscape=dict(values=np.round(S[::sr, ::st], 4).tolist(),
                               rise_axis=np.round(land["rise_axis"][::sr], 4).tolist(),
                               twist_axis=np.round(land["twist_axis"][::st], 4).tolist(), peaks=land["peaks"]),
                layer_line_top=r["layer_line_top"], coarse=r["coarse"], index=r["index"], index_info=index_info,
                maps={str(f): ("map.mrc" if f == 1 else f"family{f:02d}_map.mrc") for f in r["maps"]},
                model=model_data(r.get("model")))
    with open(job.out("candidates.json"), "w", encoding="utf-8") as fh:
        json.dump(_strict(data), fh, allow_nan=False)                 # (the page parses it: no bare NaN)
    summ = dict(rise_a=best["rise_a"], twist_deg=best["twist_deg"], helical_sym=r["sym"],
                handedness=best["handedness"], subunits_per_turn=best["subunits_per_turn"], pitch_a=best["pitch_a"],
                score=best["score"], coverage=best["coverage"], symmetry_cc=best.get("symmetry_cc"),
                families=len(r["families"]), candidates=r["rows"], source=inp["name"],
                axis={k: v for k, v in r["axis"].items() if k not in ("R", "c_px")}, cn_scores=r["cn"],
                cn_threshold=r["cn_threshold"], dihedral=r["dihedral"], outer_radius_a=r["outer_radius_a"],
                layer_line_top=r["layer_line_top"][:5], apix=round(float(ap), 5), box=int(inp["map"].shape[0]),
                lag0_width=dict(z_a=r["width_z_a"], phi_deg=r["width_phi_deg"]), z_extent_a=r["z_extent_a"],
                search=dict(rise_a=[s.rise_min_a, s.rise_max_a], twist_deg=[s.twist_min_deg, s.twist_max_deg],
                            point_group=s.point_group, axis=s.axis),
                half_maps=r["halves"] is not None, seconds=round(r["seconds"], 1), warnings=r["warnings"])
    if res_unmasked is not None:
        summ["halves_fsc_unmasked_a"] = res_unmasked     # (the symmetrised halves; not the key numbers: rise first)
    if r["coarse"]:
        summ["coarse"] = dict(rise_a=s.coarse_rise_a, twist_deg=s.coarse_twist_deg, k=s.coarse_k,
                              best=r["coarse"][0], candidates=r["coarse"][:12])
        if r.get("search_best"):
            sb = r["search_best"]
            summ["search_best"] = sb
            summ["warnings"].append(f"without the coarse operator the search's best would be {sb['rise_a']:.4f} A, "
                                    f"{sb['twist_deg']:.4f} deg: family 1 is the coarse operator's fine candidate")
    if r["index"]:
        summ["index"] = dict(index_info or {}, scored=r["index"][:12])
    md = model_data(r.get("model"), 5)
    if md:
        summ["model"] = {k: md[k] for k in ("ranked", "null", "identity", "control", "mock", "seconds", "notes")}
    if r["axis"].get("R") is not None:
        summ["axis"]["R"], summ["axis"]["c_px"] = r["axis"]["R"], r["axis"]["c_px"]
    return summ, r


def log_search(job, r: dict, log=print):
    best = r["best"]
    log(f"[helsearch] {job.name}: {best['rise_a']:.4f} A, {best['twist_deg']:.4f} deg, {r['sym']} ({best['handedness']}"
        f"-handed, {best['subunits_per_turn']} per turn, pitch {best['pitch_a']} A); symmetrised map vs input "
        f"{best.get('symmetry_cc')}; {len(r['families'])} families ({r['seconds']:.0f} s)")
    for w in r["warnings"]:
        log(f"[helsearch] warning: {w}")


@logged
def run_helical_search(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, HelicalSearchSettings)
    seeds, index_info, index_warn = [], None, None
    if job.params.get("index") not in (None, "", 0) and int(s.index_candidates or 0) > 0:
        try:
            seeds, index_info = index_seeds(project, job.params["index"], s, log)
        except (ValueError, KeyError, OSError, RuntimeError) as e:     # an optional hint: the search goes on
            index_warn = f"the index input was not used: {e}"
            log(f"[helsearch] warning: {index_warn}")
    inp = read_map_input(project, job, s)
    summ, r = search_route(project, job, s, inp, seeds, index_info, index_warn, log)
    project.set_status(job, "finished", summ)
    if str(s.then_refine).lower() != "off" and job.params.get("map") not in (None, "", 0):
        then = None                              # (after finished: the follow-up takes what this job holds through its
        try:                                     # helix input, which needs a finished job)
            then = queue_then(project, project.job(job.id), s, r["best"], r, log)
        except Exception as e:                   # noqa: BLE001 - the search's result stands; the page offers it
            summ["warnings"].append(f"the follow-up refinement was not queued: {e}")
            log(f"[helsearch] warning: the follow-up refinement was not queued: {e}")
        if then:
            summ["then"] = then
        jj = project.job(job.id)                 # set_status's summary (its start-to-finish seconds) + the follow-up
        project.write_summary(jj, dict(project.summary_of(jj), warnings=summ["warnings"],
                                       **({"then": then} if then else {})))
    log_search(job, r, log)
    return summ


def seed_tags(j) -> tuple[str, ...]:
    """The layer-line indexes of a job that seed a map search: a HelicalIndex's of its segments and of its map; a
    HelicalSymmetry's of its segments only - the layer lines of its map are shown on its page, not used as seeds, so
    a search of a map alone computes what a HelicalSearch of that map computes."""
    return ("segments",) if j.type == "HelicalSymmetry" else ("segments", "map")


def index_file_seeds(j, s, log=print, chosen: dict | None = None, tags=("segments", "map")) -> tuple[list, dict]:
    """A job's layer-line indexes as seeds (helindexjob.INDEX_FILES in its folder, those of tags: of the segments and
    of the map), chosen (a symmetry the user chose there) first, each candidate in both hands, within the search's
    rise window; and what was read (job, lines, top, warnings, chosen)."""
    from . import helindex as hi
    from .helindexjob import INDEX_FILES
    seeds, top, warns, lines = [], [], [], 0
    h = chosen
    if h:
        for sg in (1, -1):
            seeds.append(dict(rise_a=h["rise_a"], twist_deg=sg * h["twist_deg"], sym=h["sym"], rank=0, source="index",
                              seed="chosen on " + j.name))
    for tag, name in INDEX_FILES.items():
        p = j.find(name) if tag in tags else None
        if not p:
            continue
        with open(p, encoding="utf-8") as fh:
            ix = json.load(fh)
        lines += len(ix.get("lines") or [])
        warns += [f"{tag}: {w}" for w in ix.get("warnings") or []]
        for x in hi.candidate_list(ix, int(s.index_candidates)):
            if s.rise_min_a <= x["rise_a"] <= s.rise_max_a:
                seeds.append(dict(x, source="index", seed=f"index ({tag}) #{x['rank']}"))
        top += [dict(rank=f["rank"], rise_a=f["generator"]["rise_a"], twist_deg=f["generator"]["twist_deg"],
                     sym=f["generator"]["sym"], source=tag) for f in (ix.get("families") or [])[:6]]
    log(f"[helsearch] candidates of {j.name}: " + ", ".join(
        f"{x['seed']} {x['rise_a']:.3f} A / {x['twist_deg']:.2f} deg {x['sym']}" for x in seeds[:6]))
    return seeds, dict(job=j.name, lines=lines, top=top, warnings=warns, chosen=h)


def _helical_index_seeds(project: Project, j, s: HelicalSearchSettings, log=print) -> tuple[list, dict]:
    """A HelicalIndex (or HelicalSymmetry) job's candidates as seeds: the symmetry chosen on its page first (never a
    HelicalSymmetry's best family), then its index of the segments and (a HelicalIndex's) of the map
    (index_file_seeds, seed_tags)."""
    from .helindexjob import chosen_only
    if j.status != "finished":
        raise ValueError(f"{j.name} has not finished")
    return index_file_seeds(j, s, log, chosen_only(j), seed_tags(j))


def index_seeds(project: Project, index, s: HelicalSearchSettings, log=print) -> tuple[list, dict]:
    """The index input's candidates (helindex.index_job on its stored spectra - computed from its images first when
    there are none - group 0, the search's rise window): helindex.candidate_list, and what was indexed."""
    from . import helindex as hi
    from . import helspectra as hs
    from .jobinputs import selection_origin
    j = project.job(index)
    if j.type in ("HelicalIndex", "HelicalSymmetry"):
        return _helical_index_seeds(project, j, s, log)
    if j.type == "Select":
        src = selection_origin(project, j)
        j = src if src is not None else j
    if not hs.variants(project, j):
        log(f"[helsearch] {j.name} has no helical power spectra: computing them from its images")
        hs.compute_job(project, j, 0.0, log=log)
    pg = str(s.point_group or "search").strip()
    ipg = "search" if pg.lower() == "search" else f"C{hx.parse_point_group(pg)[0]}"   # a known group: its lattices
    ix = hi.index_job(project, j, None, None, hi.IndexSettings(rise_min_a=max(0.5, s.rise_min_a),
                                                             rise_max_a=s.rise_max_a, point_group=ipg))
    seeds = hi.candidate_list(ix, int(s.index_candidates))
    for x in seeds:
        x.update(source="index", seed=f"index #{x['rank']}")
    fam = ix.get("families") or []
    log(f"[helsearch] index of {j.name}'s power spectra: {len(ix.get('lines') or [])} layer lines, "
        + ", ".join(f"#{f['rank']} {f['generator']['rise_a']:.3f} A / {f['generator']['twist_deg']:.2f} deg "
                    f"{f['generator']['sym']}" for f in fam[:4]))
    info = dict(job=j.name, lines=len(ix.get("lines") or []), radius_a=ix.get("radius_a"),
                top=[dict(rank=f["rank"], rise_a=f["generator"]["rise_a"], twist_deg=f["generator"]["twist_deg"],
                          sym=f["generator"]["sym"]) for f in fam[:6]], warnings=ix.get("warnings", []))
    return seeds, info


def map_resolution(project: Project, mj) -> float:
    """A map job's resolution (A) from its summary (0: not known)."""
    try:
        sm = project.summary_of(mj)
    except (KeyError, ValueError, OSError):
        return 0.0
    for k in ("resolution_a", "resolution_interp_a"):
        try:
            v = float(sm.get(k) or 0)
        except (TypeError, ValueError):
            v = 0.0
        if v > 0:
            return v
    return 0.0


TRANSLATION_DEG = 1.5    # a correlation peak turned by less than this (within the Cn range) is a translation along
#                          the axis, not a k-subunit screw: an exact repeat (TMV: 69.1 A = 49 subunits in 3 turns) lies
#                          on every lattice of that repeat (the 50 / 3 one too) and a pitch (23.3 A / 0.3 deg) on none, so
#                          neither tells lattices apart. An 8 A C1 map of TMV whose search returned 11.45 A / 0.02 deg
#                          held ONLY such peaks (19, all within 2 deg of 0); the coarse operator 23.28 A / 0.33 deg
#                          refined to 22.93 A / 0.02 deg, FSC to the deposited map 0.01
TRIAL_CANDIDATES = 3     # a lattice start from the index: its leading this many lattices go into the refinement's
#                          trials (Refine3D helical_candidates), the index's order alone does not decide


TRIAL_SAME = (0.01, 0.5)  # two index lattices within this (rise fraction, twist deg) are one start: a refinement's
#                           search (2 % / 1 deg per iteration) takes both to the same values (MAVS: the index's 5.0188 A /
#                           101.301 deg and 5.0428 / 101.268 refined to 5.057 / 101.206 and 5.061 / 101.201); TMV's 50 / 3
#                           and 49 / 3 lattices are 2.1 % and 0.44 deg apart and stay two


def is_translation(twist_deg: float, n: int = 1) -> bool:
    """A lattice point turned by less than TRANSLATION_DEG (wrapped to the Cn range): a translation along the axis."""
    return abs(_wrapn(float(twist_deg), n)) < TRANSLATION_DEG


def trial_candidates(top: dict | None, cands: list | None, n: int = TRIAL_CANDIDATES) -> str:
    """Refine3D helical_candidates for a lattice start from the index: its leading n distinct lattices ("rise / twist /
    sym; ..."), the plan's own (top) first; "" with fewer than two (nothing to decide)."""
    out = []
    for c in ([top] if top else []) + list(cands or []):   # (within TRIAL_SAME the refinement's own rise / twist search
        if c and not any(abs(c["rise_a"] - o["rise_a"]) <= TRIAL_SAME[0] * o["rise_a"] and   # joins them: one trial)
                         abs(abs(c["twist_deg"]) - abs(o["twist_deg"])) <= TRIAL_SAME[1] and
                         str(c.get("sym", "C1")).upper() == str(o.get("sym", "C1")).upper() for o in out):
            out.append(c)
    out = out[:max(1, int(n))]
    if len(out) < 2:
        return ""
    return "; ".join(f"{c['rise_a']:.4f} / {abs(c['twist_deg']):.4f} / {str(c.get('sym', 'C1')).upper()}" for c in out)


def coarse_k_for(rise_a: float, res_a: float) -> int:
    """The smallest k whose k x rise is coarser than res_a (1 when the rise already is)."""
    return max(1, int(math.ceil(res_a / rise_a - 1e-9))) if res_a > 0 and rise_a > 0 else 1


def coarse_operator(best: dict, res_a: float, peaks: dict | None, span_a: float, n: int = 1,
                    index_cands: list | None = None, prefer: list | None = None) -> dict | None:
    """The coarse operator a low-resolution map resolves: the strongest of its correlation peaks (lattice points: k
    subunits as one screw, a true symmetry of the helix whatever the generator) whose rise is coarser than res_a and
    that the refinement's central part (span_a) holds at least Z_STEPS_MIN times - k known when the peak is k x the
    best candidate, else 0 (the next search tries every k); without such a peak, k x the best candidate with the
    smallest k coarser than res_a. TMV's 8 A C1 map: 22.41 A / -7.56 deg = 16 x (1.408 A, 22.03 deg), within 0.04
    deg, while the search's best there was 1.856 A / 29.18 deg (the same pitch, a wrong rise). Peaks that are
    translations (is_translation) never count. With the 2D index's candidates (index_cands) only peaks on one of their
    lattices count, and None when there is none (another run on the same particles put the axis by an 11.5 A / 0.63 deg
    pseudo-screw, whose strongest peak 23.39 A / 0.72 deg is on no TMV lattice); prefer (the index's lattices when the
    operator was asked for whatever the index says): peaks on one of them first, any other screw peak else. None also
    when no screw peak is left and the best candidate itself is a translation, or lies on none of the preferred
    lattices (nothing to refine first)."""
    from .jobs import Z_STEPS_MIN
    hi = span_a / Z_STEPS_MIN if span_a > 0 else float("inf")
    if peaks and len(peaks.get("z_a") or []):
        z, p, c = (np.asarray(peaks[k_], np.float64) for k_ in ("z_a", "phi_deg", "c"))
        ok = np.asarray([i for i in np.flatnonzero((z >= res_a) & (z <= hi)) if not is_translation(p[i], n)], np.int64)
        on = lambda L: np.asarray([i for i in ok if index_multiple(dict(rise_a=float(z[i]), twist_deg=float(p[i])),
                                                                   L, n)], np.int64)
        if index_cands:
            ok = on(index_cands)
            if not len(ok):
                return None
        elif prefer and len(on(prefer)):
            ok = on(prefer)
        if len(ok):
            i = ok[np.argmax(c[ok])]
            R, T = float(z[i]), float(hx.wrap_deg(p[i]))
            k = int(round(R / best["rise_a"]))
            exact = k >= 1 and abs(k * best["rise_a"] - R) <= 0.01 * R and \
                abs(_wrapn(k * best["twist_deg"] - T, n)) <= 1.0
            return dict(k=k if exact else 0, rise_a=round(R, 4), twist_deg=round(T, 4), c=round(float(c[i]), 3),
                        source="map peak" + (f" = {k} x the best candidate" if exact else ""))
    if index_cands or is_translation(best["twist_deg"], n) or (prefer and not index_multiple(best, prefer, n)):
        return None                             # (k x a best that is on no index lattice is no lattice point either)
    k = coarse_k_for(best["rise_a"], res_a)
    return dict(k=k, rise_a=round(k * best["rise_a"], 4), twist_deg=round(float(hx.wrap_deg(k * best["twist_deg"])), 4),
                source=f"{k} x the best candidate")


def index_multiple(best: dict, cands: list, n: int = 1, k_max: int = 64) -> int:
    """k when best is k x one of the index's candidates (either hand: rise within 1 %, twist within 1 deg after
    wrapping to the Cn range), else 0 - is the search's best on the lattice the 2D index found?"""
    for g in cands or ():
        r, t = float(g["rise_a"]), float(g["twist_deg"])
        k = int(round(best["rise_a"] / r)) if r > 0 else 0
        if not 1 <= k <= k_max or abs(k * r - best["rise_a"]) > 0.01 * best["rise_a"]:
            continue
        if any(abs(_wrapn(k * h * t - best["twist_deg"], n)) <= 1.0 for h in (1, -1)):
            return k
    return 0


def plan_then(s: HelicalSearchSettings, best: dict, res_a: float, warnings: list, peaks: dict | None = None,
              span_a: float = 0.0, n: int = 1, index_top: dict | None = None, index_cands: list | None = None) -> dict:
    """What then_refine does after a search: dict(kind fine | coarse_first | lattice, k (0: unknown), rise_a,
    twist_deg, sym, why). auto: lattice from the index when the map is coarser than LATTICE_RES_A; with an index,
    fine only when the search's best is one of the index's lattices (index_multiple k 1), coarse first with the best
    as the operator when it is k > 1 x one, and from the map's strongest peak when it is on none (TMV's 8 A C1 map,
    two runs: the search's best 1.856 A / 29.18 deg and 11.51 A / 0.53 deg - neither on the index's lattice, the second
    passed "the map resolves the rise" and refined a wrong map); without an index coarse first when the best rise is
    finer than half the map's resolution or the search was ambiguous."""
    mode = str(s.then_refine).lower()
    auto = mode == "auto"
    if float(s.coarse_rise_a or 0) > 0 and mode in ("auto", "coarse_first"):
        mode = "fine"                           # (this search resolved a coarse operator already: no second round)
    why = f"then_refine {mode}"
    if mode == "auto" and index_top and res_a > LATTICE_RES_A:
        mode, why = "lattice", f"the map ({res_a:.1f} A) is coarser than {LATTICE_RES_A:g} A: the index's best lattice"
    def lattice(why_):
        """A lattice start from the index: its best lattice, or - nothing chosen by the user - its leading
        TRIAL_CANDIDATES in the refinement's trials (the index's order alone does not decide: TMV's 50 / 3 lattice
        ranked before the true 49 / 3 one, consensus 0.561 / 0.533, and refined to a wrong map at 3.65 A)."""
        tw = index_top["twist_deg"] if index_top.get("chosen") else abs(index_top["twist_deg"])   # (a choice: its hand)
        out = dict(kind="lattice", k=1, rise_a=index_top["rise_a"], twist_deg=tw, sym=index_top.get("sym", "C1"),
                   why=why_)
        cs = "" if index_top.get("chosen") else trial_candidates(index_top, index_cands)
        if cs:
            out.update(candidates=cs, why=why_ + f"; its leading {cs.count(';') + 1} lattices decided by trials")
        return out
    if mode == "lattice":
        if not index_top:
            raise ValueError("then_refine lattice needs the index input")
        return lattice(why)
    if mode == "auto" and index_cands:
        k = index_multiple(best, index_cands, n)
        if k == 1:
            mode, why = "fine", "the search's best is the index's lattice"
        elif k > 1:                              # k x an index lattice: a true lattice point, refined first as the coarse
            return dict(kind="coarse_first", k=k, rise_a=best["rise_a"], twist_deg=best["twist_deg"],   # operator
                        sym=best.get("sym", "C1"), why=f"the search's best is {k} x an index candidate",
                        coarse_from="the search's best")
        else:
            mode, why = "coarse_first", "the search's best is on none of the index's lattices"
    if mode == "auto":
        ambiguous = any("ranks nearly as high" in w or "explains only" in w for w in warnings)
        fine_ok = best["rise_a"] >= 0.5 * res_a or res_a <= 0
        mode = "fine" if fine_ok and not ambiguous else "coarse_first"
        why = ("the map resolves the rise" if mode == "fine" else
               f"the rise {best['rise_a']:.3f} A is finer than half the map's {res_a:.2f} A" if not fine_ok else
               "the search was ambiguous")
    if mode == "coarse_first":
        off_index = bool(index_cands) and not index_multiple(best, index_cands, n)
        co = coarse_operator(best, res_a, peaks, span_a, n, index_cands if off_index and auto else None,
                             prefer=index_cands)
        if co is None:                          # map and index agree on no lattice point (or the map shows only
            if index_top:                       # translations): the 2D index's lattices, decided by trials
                return lattice(why + "; no screw among the map's correlation peaks lies on an index lattice: the "
                               "index's best lattice")
            if is_translation(best["twist_deg"], n):
                why += ("; the map shows only translations along the axis (no twist resolved): the search's best is "
                        "not a helical symmetry - index the segments' layer lines (the index input) first")
                return dict(kind="fine", k=1, rise_a=best["rise_a"], twist_deg=best["twist_deg"],
                            sym=best.get("sym", "C1"), why=why, warning="the map resolves no twist: the symmetry "
                            "refined is a translation along the axis, not the helix's - give the search an index of "
                            "the segments' layer lines")
            raise ValueError("the map's correlation peaks lie on none of the index's lattices")
        if co["k"] == 1 and off_index:          # no lattice point of the map to refine first, and the search's best is
            if index_top:                       # on no index lattice: the index's lattices from a lattice start
                return lattice(why + "; no lattice point of the map coarser than its resolution: the index's best "
                               "lattice")
            g = index_cands[0]
            return dict(kind="fine", k=1, rise_a=g["rise_a"], twist_deg=g["twist_deg"],
                        sym=g.get("sym", "C1"), why=why + "; no lattice point of the map coarser than its resolution: "
                        "the index's best candidate")
        if co["k"] == 1:
            mode, why = "fine", f"{best['rise_a']:.3f} A is already coarser than the map's {res_a:.2f} A"
        else:
            return dict(kind="coarse_first", k=co["k"], rise_a=co["rise_a"], twist_deg=co["twist_deg"],
                        sym=best.get("sym", "C1"), why=why, coarse_from=co["source"])
    out = dict(kind="fine", k=1, rise_a=best["rise_a"], twist_deg=best["twist_deg"], sym=best.get("sym", "C1"),
               why=why)
    if is_translation(best["twist_deg"], n) and not float(s.coarse_rise_a or 0):
        out["warning"] = ("the search's best is a translation along the axis (no twist resolved in the map), not a "
                          "helical symmetry: give the search an index of the segments' layer lines")
    return out


def queue_then(project: Project, job, s: HelicalSearchSettings, best: dict, r: dict, log=print) -> dict | None:
    """then_refine: the helical Refine3D of the map job's particles (its poses) with the best candidate, or first k x
    it (coarse_first) followed by a HelicalSearch of that refinement's map with the coarse operator (then_refine fine,
    the same windows and index) - all queued now (the queue runs each when its input has finished)."""
    import dataclasses

    from .scheduler import queue_job
    if getattr(project, "remote", False):
        raise ValueError("on a cluster node no job is made: use the page's Use in refinement")
    for row in project.jobs().itertuples():    # a search run again (restart, resume) does not queue a second set
        try:
            p_ = json.loads(row.params or "{}")
        except (TypeError, ValueError):
            continue
        if p_.get("helical_from") == job.id and row.status not in ("failed", "cancelled", "deleted"):
            log(f"[helsearch] then: job {int(row.id):03d} made by this search before is still there: nothing queued")
            return dict(kind="already", refine=int(row.id))
    mj = project.job(job.params["map"])
    from .jobinputs import type_holds
    res = map_resolution(project, mj)
    top = ((r.get("index_info") or {}).get("top") or [None])[0]
    chosen = (r.get("index_info") or {}).get("chosen")     # a HelicalIndex input's chosen symmetry: the lattice's
    if chosen:
        top = dict(chosen, rank=0, chosen=True)       # (plan_then keeps a chosen twist's sign)
    if "poses" not in type_holds(mj.type):
        if not (top and str(s.then_refine).lower() in ("lattice", "auto")):
            raise ValueError(f"{mj.type} {mj.id:03d} holds no poses: refine from the page (Use in refinement)")
        s = dataclasses.replace(s, then_refine="lattice")   # (no particles at poses to refine: the index's lattice)
    if r.get("coarse"):                         # a coarse operator's fine candidates: one of them is the helix (a
        c0 = r["coarse"][0]                     # true lattice point's sub-multiples), so its best is refined
        best = dict(best, rise_a=c0["rise_a"], twist_deg=c0["twist_deg"])
    span = 0.3 * float(r["aligned"].shape[0]) * float(r.get("apix") or 0)     # (Refine3D's helical_z_percentage)
    cands = ([dict(chosen, rank=0)] if chosen else []) + list((r.get("index_info") or {}).get("top") or [])
    plan = plan_then(s, best, res, r.get("warnings") or [], r["landscape"].get("peaks"), span, r["n"], top, cands)
    ij0 = _lattice_source(project, job)
    if plan["kind"] == "lattice" and "poses" in type_holds(mj.type) and (
            ij0 is None or (ij0.type in ("HelicalIndex", "HelicalSymmetry") and
                            ij0.params.get("segments") in (None, "", 0))):
        g = top                                 # no segments to start a lattice from (a map-only index, or none but the
        plan = dict(kind="fine", k=1, rise_a=g["rise_a"], twist_deg=g["twist_deg"],     # job's own): the index's best
                    sym=g.get("sym", "C1"), why=plan["why"] + "; the index has no segments: its best at the map's "
                    "poses")
    if plan["kind"] == "lattice" and chosen:   # (the user's twist sign, not the index's |twist|)
        plan.update(rise_a=chosen["rise_a"], twist_deg=chosen["twist_deg"], sym=chosen["sym"], why=plan["why"] +
                    " (the symmetry chosen on the HelicalIndex job)")
    sett = refine_settings(dict(rise_a=plan["rise_a"], twist_deg=plan["twist_deg"], sym=plan["sym"]))
    helix = _held_by(project, job, plan) or (_held_by(project, project.job(job.params["index"]), plan)
                                             if plan["kind"] == "lattice" and chosen and
                                             job.params.get("index") not in (None, "", 0) else None)
    if plan["kind"] == "lattice":               # the index job's segments (its extraction), no poses, no map
        from .helspectra import extraction_of
        ij = _lattice_source(project, job)      # a Select keeps its classes only; a Class2D's are its extraction's
        if ij is None:
            raise ValueError("no index input and no segments: nothing to start a lattice from")
        if ij.type in ("HelicalIndex", "HelicalSymmetry"):   # (its segments input; an index of a map alone has none)
            if ij.params.get("segments") in (None, "", 0):
                raise ValueError(f"{ij.name} indexed a map only: no segments for a lattice start")
            ij = project.job(ij.params["segments"])
        pj = segment_particles_of(project, ij)
        if pj is None:
            raise ValueError(f"{ij.name}: no particle job of its segments found for a lattice start")
        ins = {"particles": pj.id, "poses": "none"}
        sett["helical_start"] = "lattice"
        if plan.get("candidates"):              # the index's leading lattices: the refinement's trials decide
            sett["helical_candidates"] = plan["candidates"]
    else:
        from .project import has_classes
        cls = int(s.cls or 0)
        if has_classes(mj) and not cls:         # the class job_maps searched: the one with most particles
            from .jobinputs import map_paths
            cls = int(map_paths(mj, 0, project).get("cls") or 0)
        ins = {"particles": f"{mj.id}:{cls}" if has_classes(mj) and cls else mj.id}
    if helix:                                   # the same values through the helix input: the refinement records
        ins["helix"] = helix                    # where they came from (and the job's choice is then theirs) - the
        from .helindexjob import chosen_of      # held values, the plan's twist sign
        h = chosen_of(project.job(helix))
        sett.update(helical_rise_a=h["rise_a"], helical_sym=h["sym"],
                    helical_twist_deg=math.copysign(abs(h["twist_deg"]), plan["twist_deg"] or 1.0))
    rf = queue_job(project, "Refine3D", ins, sett,
                   f"helical{'_coarse' if plan['kind'] == 'coarse_first' else '_lattice' if plan['kind'] == 'lattice' else ''}"
                   f"_of{job.id:03d}", params=dict(helical_from=job.id))
    plan.update(refine=rf.id, map_resolution_a=res or None)
    log(f"[helsearch] then: {rf.name} queued ({plan['kind']}: {plan['rise_a']:.4f} A / {plan['twist_deg']:.4f} deg "
        f"{plan['sym']}; {plan['why']})")
    if plan.get("warning"):
        log(f"[helsearch] warning: {plan['warning']}")
    if plan["kind"] == "coarse_first":
        s2 = dataclasses.replace(s, coarse_rise_a=plan["rise_a"], coarse_twist_deg=plan["twist_deg"],
                                 coarse_k=plan["k"], then_refine="fine", map_path="", cls=0)
        ins = {"map": rf.id}
        if job.params.get("index") not in (None, "", 0):
            ins["index"] = job.params["index"]
        if job.type == "HelicalSymmetry":       # the search again on the coarse map with the seeds this search had:
            from .helindexjob import INDEX_FILES    # its index input's and its own segments' candidates (seed_tags)
            if job.find(INDEX_FILES["segments"]):
                if "index" in ins:              # both: the segments indexed again beside the same index input
                    ins["segments"] = job.params["segments"]
                else:                           # this job as the index: its segments' candidates (and a choice)
                    ins["index"] = job.id
            s2 = dataclasses.replace(s2, scan="off", map_layer_lines=False)     # (no scan / map layer lines again)
        hs2 = queue_job(project, job.type, ins, {k: v for k, v in params_of(s2).items()
                                                 if k != "settings_version"},
                        f"fine_of{rf.id:03d}")
        plan["search"] = hs2.id
        log(f"[helsearch] then: {hs2.name} queued on {rf.name}'s map: the coarse operator's "
            + (f"{plan['k']} fine candidates" if plan["k"] else "fine candidates for every k") + ", then the fine "
            "refinement")
    return plan


def _lattice_source(project: Project, job):
    """The job a lattice start takes its segments from: the index input (a HelicalIndex / HelicalSymmetry - its
    segments input - or a 2D job of segments), else a HelicalSymmetry's own segments; None without either."""
    p = job.params or {}
    if p.get("index") not in (None, "", 0):
        return project.job(p["index"])
    if job.type == "HelicalSymmetry" and p.get("segments") not in (None, "", 0):
        return project.job(p["segments"])
    return None


def segment_particles_of(project: Project, ij):
    """The particles a lattice start refines for a 2D job of segments: a Class2D's own particles input (an Extract, a
    Select, a ParticleSets subset or join - not the extraction above them, which held more segments), a Select or a
    particle job itself, else the extraction holding its images; None when there is none."""
    from .helspectra import extraction_of
    if ij.type == "Class2D":
        p = (ij.params or {}).get("particles")
        if p not in (None, "", 0):
            try:
                return project.job(int(str(p).split(":")[0]) if str(p).split(":")[0].isdigit() else p)
            except (KeyError, ValueError):
                return None
        return None
    if ij.type in ("Select", "ParticleSets"):
        return ij
    return extraction_of(project, ij)


def _held_by(project: Project, job, plan: dict) -> int | None:
    """The job's id when the helical symmetry it holds (helindexjob.chosen_of: chosen, or a search's best family) is
    the plan's (rise within 1e-3 A, twist of either sign within 1e-3 deg, point group); else None."""
    from .helindexjob import chosen_of
    try:
        h = chosen_of(project.job(job.id))
    except (KeyError, ValueError):
        return None
    if h and abs(h["rise_a"] - plan["rise_a"]) < 1e-3 and abs(abs(h["twist_deg"]) - abs(plan["twist_deg"])) < 1e-3 \
            and str(h["sym"]).upper() == str(plan["sym"]).upper():
        return job.id
    return None


def key(s: dict) -> str:
    if not s.get("rise_a"):
        return ""
    return (f"{s['rise_a']:.3f} Å · {s['twist_deg']:.3f}° · {s.get('helical_sym', 'C1')}"
            + warn_mark(s))


def refine_settings(row: dict) -> dict:
    """Refine3D settings for a helical refinement with a candidate (a row of the table / the summary)."""
    return dict(helical_rise_a=row["rise_a"], helical_twist_deg=row["twist_deg"],
                helical_sym=row.get("sym", "C1"), helical_search=True)


def spec():
    """The HelicalSearch entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("HelicalSearch", "helical symmetry search on a map: rise, twist and the point group about the axis "
                   "(families of candidates), the map symmetrised with the best", HelicalSearchSettings,
                   (Input("map", (), optional=True, kind="map", doc="the job whose map is searched (or map_path)"),
                    Input("index", ("HelicalIndex", "Class2D", "Extract", "Select"), optional=True, kind="job",
                          doc="a HelicalIndex job (its chosen symmetry and its candidates), or filament segments "
                              "whose helical power spectra are indexed: their candidates join the search")),
                   helical_search_job, run_helical_search, key=key, holds=("map", "helix"),
                   figures=("landscape.png", "layer_lines.png", "lags.png", "map_views.png"))
