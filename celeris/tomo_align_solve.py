# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Tilt-series alignment (tomo_align.py), the geometry from landmark observations: linear solution, gauge, tilt
angles, bundle adjustment, its half-set check, the local warp."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "tomo_align")          # (this file's code runs in tomo_align's namespace: modparts.include)

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from .tomo_io import tilt_matrices


@dataclass
class Solution:
    psi: float                          # tilt-axis angle (deg)
    shifts: np.ndarray                  # (T, 2) Å
    points: np.ndarray                  # (M, 3) Å
    resid: np.ndarray                   # (n_obs,) Å residual distance of every observation used
    used: np.ndarray                    # (n_obs,) bool
    history: list = field(default_factory=list)
    dpsi: np.ndarray | None = None      # (T,) deg per-tilt tilt-axis angle on top of psi (refine_tilt_angles)
    dtheta: np.ndarray | None = None    # (T,) deg per-tilt tilt angle on top of the nominal one (zero mean)
    psi_bounds: tuple | None = None     # (lo, hi) deg: psi was searched inside these (bundle_adjust's psi_bounds)
    at_limit: bool = False              # psi ended within PSI_LIMIT_TOL of a bound: the axis may lie outside the range
    joined: list = field(default_factory=list)   # tilt groups sharing no landmark with the main one, placed by the
                                        # guide shifts (join_groups): per group its tilts and the 3D move (Å)

    def matrices(self, tilt_deg: np.ndarray) -> np.ndarray:
        """Tilt matrices (T, 3, 3) of the solution."""
        T = len(tilt_deg)
        z = np.zeros(T)
        return tilt_matrices(z, np.asarray(tilt_deg) + (z if self.dtheta is None else self.dtheta),
                             self.psi + (z if self.dpsi is None else self.dpsi))


def _sum_at(idx: np.ndarray, X: np.ndarray, n: int) -> np.ndarray:
    """out[k] = sum of X[i] over i with idx[i] == k, (n,) + X.shape[1:] (np.add.at's sums, in the same order, by
    bincount per component: np.add.at was a quarter of a bundle adjustment's time)."""
    X = np.asarray(X, np.float64)
    flat = X.reshape(len(X), -1)
    out = np.stack([np.bincount(idx, weights=flat[:, c], minlength=n) for c in range(flat.shape[1])], -1)
    return out.reshape((n,) + X.shape[1:])


def solve_linear(A2: np.ndarray, obs: np.ndarray, w: np.ndarray, M: int, T: int, ridge: float = 1e-6):
    """Weighted least squares for points (M, 3) and shifts (T, 2) given projection rows A2 (T, 2, 3) and observations
    obs (n, 4) = (m, t, u_x, u_y), the points eliminated (Schur complement: a 3 x 3 block per landmark, then a 2T x 2T
    system for the shifts); a small ridge fixes the gauge (minimum norm). Returns P, s and each residual (Å)."""
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    u = obs[:, 2:4]
    J = A2[t]                                                            # (n, 2, 3) d u / d P
    wJ = w[:, None, None] * J
    Hpp = _sum_at(m, np.einsum("nai,naj->nij", wJ, J), M) + ridge * np.eye(3)
    gp = _sum_at(m, np.einsum("nai,na->ni", wJ, u), M)
    hs = np.bincount(t, weights=w, minlength=T) + ridge                  # Hss = hs I (2 x 2 per tilt)
    gs = _sum_at(t, w[:, None] * u, T)
    Hinv = np.linalg.inv(Hpp)                                            # (M, 3, 3), batched: no threading
    S = np.zeros((T, 2, T, 2))
    S[np.arange(T), :, np.arange(T), :] = hs[:, None, None] * np.eye(2)
    # S -= Hsp Hpp^-1 Hps = sum over landmarks k of E_k F_k^T, E_k / F_k (2T, 3) = the rows B = wJ Hpp^-1 / wJ of its
    # observations added at their tilts: one product for all landmarks (a loop over landmarks with a (n_k, n_k)
    # block each took 0.07 s per solve at 270 landmarks x 55 tilts, ~100 solves per bundle adjustment)
    B = np.einsum("nai,nij->naj", wJ, Hinv[m])                           # (n, 2, 3)
    li = m * T + t

    def at_tilts(X):                                                     # (n, 2, 3) -> (2T, 3M), rows (t, a), cols (m, i)
        E = np.stack([np.bincount(li, weights=X[:, a, i], minlength=M * T) for a in range(2) for i in range(3)], -1)
        return E.reshape(M, T, 2, 3).transpose(1, 2, 0, 3).reshape(2 * T, 3 * M)
    S -= (at_tilts(B) @ at_tilts(wJ).T).reshape(T, 2, T, 2)
    bg = np.einsum("naj,nj->na", B, gp[m])                               # (n, 2): B gp of each observation's landmark
    rhs = gs - _sum_at(t, bg, T)
    # torch on the CPU: numpy's multi-threaded solve of a system this small took 0.9 s instead of 0.1 ms on a busy
    # machine (thread oversubscription)
    sv = torch.linalg.solve(torch.as_tensor(S.reshape(2 * T, 2 * T)), torch.as_tensor(rhs.reshape(-1))).numpy()
    sv = sv.reshape(T, 2)
    gq = gp - _sum_at(m, np.einsum("nai,na->ni", wJ, sv[t]), M)
    P = np.einsum("mij,mj->mi", Hinv, gq)
    r = np.einsum("nij,nj->ni", J, P[m]) + sv[t] - u
    return P, sv, np.linalg.norm(r, axis=1)


def regauge(P: np.ndarray, s: np.ndarray, A2: np.ndarray, ref: int, has: np.ndarray):
    """Gauge: mean landmark height 0 and zero shift at tilt `ref` (moves the points by d and the shifts by -A2 d)."""
    d = np.zeros(3)
    d[2] = -P[has, 2].mean() if has.any() else 0.0
    s = s - np.einsum("tij,j->ti", A2, d)
    # x, y: choose d so that s[ref] = 0 with d_z fixed: A2[ref][:, :2] d_xy = s[ref]
    dxy = np.linalg.lstsq(A2[ref][:, :2], s[ref], rcond=None)[0]
    d2 = np.array([dxy[0], dxy[1], 0.0])
    return P + d + d2, s - np.einsum("tij,j->ti", A2, d2)


def _drot(axis: str, deg: np.ndarray) -> np.ndarray:
    """Derivatives (T, 3, 3) of rot(axis, deg) per radian."""
    a = np.radians(np.asarray(deg, np.float64))
    c, s, z = np.cos(a), np.sin(a), np.zeros_like(a)
    m = {"y": [[-s, z, c], [z, z, z], [-c, z, -s]], "z": [[-s, -c, z], [c, -s, z], [z, z, z]]}[axis]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def refine_tilt_angles(obs: np.ndarray, w: np.ndarray, tilt_deg: np.ndarray, psi: float, M: int,
                       sigma_deg: float = 0.25, min_landmarks: int = 6, n_iter: int = 10, keep_psi: bool = False,
                       psi_bounds=None):
    """Per-tilt tilt-axis angle psi + dpsi_t and tilt angle theta_t + dtheta_t on top of a solved bundle (obs (n, 4)
    the observations used, w their weights): Gauss-Newton on each tilt's (dpsi, dtheta, shift) with the landmarks
    fixed, a Gaussian prior of sigma_deg on both angles (in units of the observations' own scatter), then the
    landmarks and shifts solved again, n_iter times. Tilts with fewer than min_landmarks observations keep the
    global angles. Gauge: dtheta has zero mean (a common tilt offset is a rotation of the volume), the mean of dpsi
    goes into psi (keep_psi: is dropped - psi stays as given, fit_psi off), kept inside psi_bounds (lo, hi) deg when
    given (the part of the mean beyond them dropped). Returns psi, dpsi (T,), dtheta (T,) in deg, P, s."""
    T = len(tilt_deg)
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    u = obs[:, 2:4]
    n_t = np.bincount(t, minlength=T)
    free = n_t >= min_landmarks
    dpsi, dth = np.zeros(T), np.zeros(T)
    lam = 1.0 / math.radians(sigma_deg) ** 2
    A2 = tilt_matrices(np.zeros(T), tilt_deg, np.full(T, psi))[:, :2]
    P, s, _ = solve_linear(A2, obs, w, M, T)
    for _ in range(n_iter):
        th = tilt_deg + dth
        ps = psi + dpsi
        Rz, Ry = tilt_matrices(np.zeros(T), np.zeros(T), ps), tilt_matrices(np.zeros(T), th, np.zeros(T))
        A = Rz @ Ry
        r = np.einsum("nij,nj->ni", A[t, :2], P[m]) + s[t] - u                      # (n, 2)
        sig2 = float((w[:, None] * r * r).sum() / max(1e-9, 2 * w.sum()))
        dA_psi = _drot("z", ps) @ Ry                                                # d A / d angle (per radian)
        dA_th = Rz @ _drot("y", th)
        J = np.stack([np.einsum("nij,nj->ni", dA_psi[t, :2], P[m]), np.einsum("nij,nj->ni", dA_th[t, :2], P[m]),
                      np.broadcast_to([1.0, 0.0], r.shape), np.broadcast_to([0.0, 1.0], r.shape)], -1)   # (n, 2, 4)
        H = np.zeros((T, 4, 4))
        g = np.zeros((T, 4))
        np.add.at(H, t, np.einsum("n,nai,naj->nij", w / sig2, J, J))
        np.add.at(g, t, np.einsum("n,nai,na->ni", w / sig2, J, r))
        x = np.c_[np.radians(dpsi), np.radians(dth)]
        H[:, 0, 0] += lam
        H[:, 1, 1] += lam
        g[:, :2] += lam * x
        step = -np.linalg.solve(H + 1e-9 * np.eye(4), g[..., None])[..., 0]
        step[~free, :2] = 0.0
        dpsi = dpsi + np.degrees(step[:, 0])
        dth = dth + np.degrees(step[:, 1])
        dth -= dth[free].mean() if free.any() else 0.0
        dth[~free] = 0.0
        mp = dpsi[free].mean() if free.any() else 0.0
        if keep_psi:
            psi_new = psi
        else:
            psi_new = psi + mp if psi_bounds is None else min(max(psi + mp, psi_bounds[0]), psi_bounds[1])
        psi, dpsi = psi_new, dpsi - mp
        dpsi[~free] = 0.0
        A2 = tilt_matrices(np.zeros(T), tilt_deg + dth, psi + dpsi)[:, :2]
        P, s, _ = solve_linear(A2, obs, w, M, T)
    return psi, dpsi, dth, P, s


MIN_TILT_OBS = 3                         # a tilt with fewer landmarks than this says little: its shift fits them
PSI_LIMIT_TOL = 0.05                     # deg: a psi this close to a bound of its search is reported at the limit


def tilt_groups(obs: np.ndarray, T: int) -> np.ndarray:
    """Connected groups of tilts by the landmarks they share: the components of the graph of landmarks and tilts with
    an edge per observation obs (n, >= 2) = (landmark, tilt, ...). Returns (T,) labels, 0 = the group with the most
    tilts (then the most observations), 1, 2, ... the others; -1 for a tilt without observations. Two groups share
    no landmark: the shifts of one against the other (a 3D move of its landmarks, 3 numbers) are not determined by
    the observations, so a solver returns whatever its gauge leaves there."""
    lab = np.full(T, -1)
    if not len(obs):
        return lab
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    ids, mi = np.unique(m, return_inverse=True)
    par = np.arange(len(ids) + T)                        # union-find: landmarks first, then tilts

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in zip(mi, len(ids) + t):
        ra, rb = root(a), root(b)
        if ra != rb:
            par[rb] = ra
    has = np.bincount(t, minlength=T) > 0
    roots = np.array([root(len(ids) + k) for k in range(T)])
    n_obs = np.bincount(t, minlength=T)
    keys = sorted({int(r) for r in roots[has]},
                  key=lambda r: (-int((has & (roots == r)).sum()), -int(n_obs[roots == r].sum()), r))
    for g, r in enumerate(keys):
        lab[has & (roots == r)] = g
    return lab


def in_main_group(obs: np.ndarray, T: int) -> np.ndarray:
    """(n,) bool: the observations on tilts of the main tilt group (tilt_groups 0). A solver that cannot place
    the other groups leaves their tilts out (filled as tilts without landmarks: fill_missing_tilts)."""
    if not len(obs):
        return np.zeros(0, bool)
    return tilt_groups(obs, T)[obs[:, 1].astype(int)] == 0


def join_groups(P: np.ndarray, s: np.ndarray, A2: np.ndarray, obs: np.ndarray, guide: np.ndarray):
    """Shifts of tilt groups that share no landmark with the main group (tilt_groups) placed by guide shifts (T, 2)
    Å (the tracker's chained shifts or the coarse ones): the main group's offset from the guide (a 3D move e, least
    squares over its tilts) is taken as the guide's gauge, and each other group moved by the 3D move d whose shifts
    s_t - A2_t d come closest to guide_t - A2_t e (its landmarks moved by d: residuals unchanged). Returns P, s and per
    moved group dict(tilts, move_a)."""
    T = len(s)
    lab = tilt_groups(obs, T)
    n_g = int(lab.max()) + 1 if (lab >= 0).any() else 0
    if n_g < 2:
        return P, s, []
    P, s = P.copy(), s.copy()
    guide = np.asarray(guide, np.float64)

    def fit3(tt, rhs):                                   # least-squares 3D move d with A2_t d = rhs_t over tilts tt
        return np.linalg.lstsq(A2[tt].reshape(-1, 3), rhs.reshape(-1), rcond=None)[0]
    t0 = np.flatnonzero(lab == 0)
    e = fit3(t0, guide[t0] - s[t0])
    out = []
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    for g in range(1, n_g):
        tg = np.flatnonzero(lab == g)
        d = fit3(tg, s[tg] - guide[tg] + np.einsum("tij,j->ti", A2[tg], e))
        s[tg] -= np.einsum("tij,j->ti", A2[tg], d)
        mg = np.unique(m[np.isin(t, tg)])
        P[mg] += d
        out.append(dict(tilts=[int(k) for k in tg], move_a=[round(float(x), 1) for x in d]))
    return P, s, out


def _robust_sigma(r: np.ndarray, t: np.ndarray, T: int) -> float:
    """The residuals' robust spread, without tilts of < MIN_TILT_OBS observations: a tilt's own shift fits a single
    observation exactly, those zeros pulled the median down, the real residuals then read as outliers and were dropped,
    which made more such tilts, down to "residual 0.00 Å" on 7 landmarks (one of our tilt series)."""
    n = np.bincount(t, minlength=T)[t]
    return 1.4826 * float(np.median(r[n >= MIN_TILT_OBS] if (n >= MIN_TILT_OBS).any() else r)) + 1e-6


def _search_axis(cost: Callable, psi: float, radius: float, use_curve: bool, *, bounds: tuple[float, float] | None = None) -> float:
    """Minimize weighted squared residuals for fixed observations and weights."""
    lo, hi = bounds if bounds is not None else (psi - radius, psi + radius)
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    evaluate = cost
    if use_curve:
        # Moving Rz(psi) to the observed coordinates rotates every image
        # point and shift by -psi. Isotropic weights and ridge are unchanged.
        # The linear fit's residual is then a linear combination of cos and
        # sin, so its squared norm has only the constant and second harmonic.
        f0, f45, f90 = cost(0.), cost(45.), cost(90.)
        mean = 0.5 * (f0 + f90)
        cosine, sine = 0.5 * (f0 - f90), f45 - mean

        def curve(angle: float) -> float:
            t = math.radians(2. * angle)
            return mean + cosine * math.cos(t) + sine * math.sin(t)

        evaluate = curve
    fa, fb = evaluate(a), evaluate(b)
    for _ in range(28):
        # Close calls can depend on rounding in the Schur solve. Switch
        # back for both candidates and all remaining steps, keeping the
        # same bracket, tie rule and iteration count.
        gap = abs(fa - fb)
        if evaluate is not cost and (not math.isfinite(gap) or gap <= 1e-12 * max(1., mean)):
            evaluate = cost
            fa, fb = cost(a), cost(b)
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = evaluate(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = evaluate(b)
    return 0.5 * (lo + hi)


def bundle_adjust(obs: np.ndarray, tilt_deg: np.ndarray, psi0: float, M: int, ref: int, psi_range: float = 4.0,
                  fit_psi: bool = True, n_irls: int = 6, outlier_sigma: float = 4.0, huber: float = 1.5,
                  angle_sigma_deg: float = 0.0, psi_bounds: tuple | None = None, guide: np.ndarray | None = None
                  ) -> Solution:
    """psi (golden-section search within psi0 +- psi_range, and never outside psi_bounds (lo, hi) deg - default psi0
    +- psi_range - however the later rounds re-centre; at_limit when it ends within PSI_LIMIT_TOL of a bound), shifts
    and points from observations obs (n, 4) = (landmark, tilt, u_x, u_y) Å; Huber reweighting, observations beyond
    outlier_sigma robust sigmas dropped. angle_sigma_deg > 0: then per-tilt angles about the solution
    (refine_tilt_angles, that prior). Tilt groups that share no landmark with the main group (tilt_groups) are placed
    by guide (T, 2) Å shifts (join_groups, listed in Solution.joined); without a guide such a solution is refused
    (ValueError): their shifts would be the solver's gauge, not a measurement."""
    T = len(tilt_deg)
    zeros = np.zeros(T)
    used = np.ones(len(obs), bool)
    w = np.ones(len(obs))
    hist = []

    def cost(psi, w, used):
        A2 = tilt_matrices(zeros, tilt_deg, np.full(T, psi))[:, :2]
        P, s, r = solve_linear(A2, obs[used], w[used], M, T)
        return float((w[used] * r * r).sum() / w[used].sum()), (A2, P, s, r)

    psi = psi0
    b_lo, b_hi = (psi0 - psi_range, psi0 + psi_range) if psi_bounds is None else (float(psi_bounds[0]),
                                                                                  float(psi_bounds[1]))
    for it in range(3):
        if fit_psi:
            lo, hi = psi - psi_range / (1 + 2 * it), psi + psi_range / (1 + 2 * it)
            lo, hi = max(lo, b_lo), min(hi, b_hi)        # (re-centred rounds never leave the bounds)
            if hi <= lo:
                lo = hi = min(max(psi, b_lo), b_hi)
            use_curve = os.environ.get("CELERIS_TOMO_AXIS_CURVE", "1") == "1"
            psi = _search_axis(lambda angle: cost(angle, w, used)[0], psi, psi_range, use_curve, bounds=(lo, hi))
        for _ in range(n_irls):
            c, (A2, P, s, r) = cost(psi, w, used)
            sig = _robust_sigma(r, obs[used, 1].astype(int), T)
            w[used] = np.minimum(1.0, huber * sig / np.maximum(r, 1e-9))
        r_all = np.full(len(obs), np.inf)
        r_all[used] = r
        bad = used & (r_all > outlier_sigma * sig)
        hist.append(dict(psi=psi, rms=float(np.sqrt(np.mean(r ** 2))), mean=float(np.mean(r)), dropped=int(bad.sum())))
        if not bad.any() and it > 0:
            break
        used &= ~bad
    c, (A2, P, s, r) = cost(psi, w, used)
    dpsi = dth = None
    if angle_sigma_deg > 0:
        psi, dpsi, dth, P, s = refine_tilt_angles(obs[used], w[used], tilt_deg, psi, M, angle_sigma_deg,
                                                  keep_psi=not fit_psi, psi_bounds=(b_lo, b_hi))
        A2 = tilt_matrices(zeros, tilt_deg + dth, psi + dpsi)[:, :2]
    joined = []
    if (tilt_groups(obs[used], T) > 0).any():
        if guide is None:
            lab = tilt_groups(obs[used], T)
            raise ValueError(f"tilt-series alignment: {int((lab > 0).sum())} of {T} tilts share no landmark with the "
                             "others, so their shifts against them are not determined.")
        P, s, joined = join_groups(P, s, A2, obs[used], guide)
    has = np.zeros(M, bool)
    has[np.unique(obs[used, 0].astype(int))] = True
    P, s = regauge(P, s, A2, ref, has)
    rr = np.full(len(obs), np.nan)
    pred = np.einsum("nij,nj->ni", A2[obs[:, 1].astype(int)], P[obs[:, 0].astype(int)]) + s[obs[:, 1].astype(int)]
    rr[:] = np.linalg.norm(pred - obs[:, 2:4], axis=1)
    if dpsi is not None:
        hist.append(dict(psi=psi, rms=float(np.sqrt(np.mean(rr[used] ** 2))), mean=float(np.mean(rr[used])),
                         dpsi_rms=float(np.sqrt(np.mean(dpsi ** 2))), dtheta_rms=float(np.sqrt(np.mean(dth ** 2)))))
    at_limit = bool((fit_psi or dpsi is not None) and min(abs(psi - b_lo), abs(psi - b_hi)) < PSI_LIMIT_TOL)
    return Solution(psi, s, P, rr, used, hist, dpsi, dth, (b_lo, b_hi), at_limit, joined)


def _thin_tilts(obs: np.ndarray, T: int) -> int:
    """Tilts with fewer than MIN_TILT_OBS observations."""
    n = np.bincount(obs[:, 1].astype(int), minlength=T) if len(obs) else np.zeros(T, int)
    return int((n < MIN_TILT_OBS).sum())


def _drop_sparse(obs: np.ndarray, T: int, M: int, min_fraction: float) -> np.ndarray:
    n = np.bincount(obs[:, 0].astype(int), minlength=M)
    keep = n >= max(3, min_fraction * T)
    return obs[keep[obs[:, 0].astype(int)]]


def adjustment_quality(obs: np.ndarray, used: np.ndarray, T: int) -> dict:
    """How well a bundle is determined: tilts with no / too few landmarks, tilts in groups sharing no landmark with
    the main group (tilts_unlinked: placed by guide shifts, not by the landmarks; a thin one counted as thin only, so
    the three counts add up to the tilts affected), observations per unknown (a shift per tilt, a position per
    landmark). A low residual means nothing when this is poor."""
    t, m = obs[used, 1].astype(int), obs[used, 0].astype(int)
    n = np.bincount(t, minlength=T)
    unknowns = 2 * int((n > 0).sum()) + 3 * len(np.unique(m))
    return dict(tilts_missing=int((n == 0).sum()), tilts_thin=int(((n > 0) & (n < MIN_TILT_OBS)).sum()),
                tilts_unlinked=int(((tilt_groups(obs[used], T) > 0) & (n >= MIN_TILT_OBS)).sum()),
                landmarks_per_tilt=float(np.median(n)), obs_per_unknown=round(2 * len(t) / max(1, unknowns), 2))


def fill_missing_tilts(shifts: np.ndarray, coarse: np.ndarray, obs: np.ndarray, used: np.ndarray, tilt_deg: np.ndarray):
    """A tilt without observations has no shift in the bundle (the solver's ridge leaves about 0, whatever the stage did):
    its coarse shift plus the correction of the tilts next to it in angle."""
    T = len(tilt_deg)
    has = np.bincount(obs[used, 1].astype(int), minlength=T) > 0
    out = shifts.copy()
    if has.any() and not has.all():
        o = np.argsort(tilt_deg)
        for c in range(2):
            out[o[~has[o]], c] = coarse[o[~has[o]], c] + np.interp(tilt_deg[o[~has[o]]], tilt_deg[o[has[o]]],
                                                                  (shifts - coarse)[o[has[o]], c])
    return out


def halves_check(obs: np.ndarray, groups: np.ndarray, tilt_deg: np.ndarray, psi: float, M: int, ref: int,
                 fit_psi: bool, angle_sigma_deg: float, seed: int = 0) -> dict:
    """How well the landmarks determine the alignment, without a reference: the landmarks split at random into two
    halves by `groups` (M,) (pieces of one followed patch share images: they go to the same half), each half adjusted
    alone, and the two solutions' shifts compared after the gauge (gauge_difference with the first half's angles).
    The rms difference is about twice the full solution's error (each half has half the landmarks). EMPIAR-10988
    TS_027 (thick lamella): halves 60+ Å apart where TS_026 agreed within 5 Å - a poorly determined alignment shows
    here, however small its residual."""
    T = len(tilt_deg)
    g = np.unique(groups)
    pick = np.random.default_rng(seed).permutation(len(g))
    half = np.zeros(M, int)
    half[np.isin(groups, g[pick[::2]])] = 1
    sols = []
    for h in (0, 1):
        keep = half[obs[:, 0].astype(int)] == h
        o = obs[keep, :4].copy()
        ids, inv = np.unique(o[:, 0], return_inverse=True)
        o[:, 0] = inv
        if len(ids) < 3 or (np.bincount(o[:, 1].astype(int), minlength=T) < MIN_TILT_OBS).sum() > T / 4:
            return dict(rms_a=None, why="too few landmarks in a half")
        if (tilt_groups(o, T) > 0).any():
            return dict(rms_a=None, why="a half's tilts fall into groups that share no landmark")
        sols.append(bundle_adjust(o, tilt_deg, psi, len(ids), ref, 1.0, fit_psi, angle_sigma_deg=angle_sigma_deg))
    _, diff = gauge_difference(sols[0].matrices(tilt_deg), sols[0].shifts, sols[1].shifts)
    e = np.hypot(diff[:, 0], diff[:, 1])
    return dict(rms_a=round(float(np.sqrt(np.mean(e ** 2))), 2), p90_a=round(float(np.percentile(e, 90)), 2),
                max_a=round(float(e.max()), 2), max_tilt=float(tilt_deg[int(np.argmax(e))]),
                psi=[round(float(x.psi), 2) for x in sols], per_tilt_a=[round(float(x), 1) for x in e])


HALVES_WARN_A = 6.0                      # halves_check: landmark halves further apart than this (rms, Å) are reported
                                         # (HIV TS_01 / TS_03 1.3 / 1.0, EMPIAR-10988 TS_026 2.2, TS_027 8.3 Å; raw TS_027
                                         # from our motion correction 15.3 Å)


# --------------------------------------------------------------------------------------------- local alignment
# A thick lamella is not rigid over the field of view: EMPIAR-10988 TS_027's landmarks on the left and right halves of
# the image, adjusted alone, gave alignments 23 Å rms apart (TS_026 3.6 Å, HIV TS_01 / TS_03 4.9 / 2.3 Å). Each tilt
# then gets a smooth image warp d_t (tomo_warp's natural spline through n x n control values over the tilt image),
# solved together with the landmarks and shifts: u = [A_t P]_xy + s_t + d_t(u), still linear in (P, s, d).
WARP_SIGMA_A = 15.0                      # prior sd of a control value (Å): smooth deformations of the whole volume look
                                         # like warps too (no landmark can tell), the prior keeps them out
WARP_GAIN = 0.03                         # warp_grid -1: a grid is taken when it lowers the held-out landmarks' rms
                                         # residual by at least this share
WARP_HOLDOUT = 0.25                      # share of the followed patches held out to choose the grid
WARP_MEAN_LAM = 100.0                    # penalty on each control value's mean over the tilts (observation weight units)


def solve_warp(A2: np.ndarray, obs: np.ndarray, w: np.ndarray, M: int, T: int, Wf: np.ndarray, lam: float,
               ridge: float = 1e-6):
    """solve_linear with a warp: u_i = A2_t P_m + s_t + sum_j Wf[i, j] c_tj (Wf (n, G) the field's weights at each
    observation, c_t (G, 2) Å) and the prior lam |c|^2 (lam in the observations' weight units: sigma_obs^2 /
    sigma_c^2). Returns P (M, 3), s (T, 2), c (T, G, 2) and each residual (Å); the gauge is the minimum norm (regauge
    it). The field is evaluated at the observed positions, the back-projection at the rigid model's: the same to
    first order in the field's gradient (a 15 Å field over a 4000 Å image: < 0.1 Å)."""
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    u = obs[:, 2:4]
    n, G = Wf.shape
    K = 2 + 2 * G
    J = A2[t]                                                           # (n, 2, 3)
    B = np.zeros((n, 2, K))                                             # d u / d q_t, q_t = (s, c_x, c_y)
    B[:, 0, 0] = B[:, 1, 1] = 1.0
    B[:, 0, 2:2 + G] = Wf
    B[:, 1, 2 + G:] = Wf
    wJ, wB = w[:, None, None] * J, w[:, None, None] * B
    Hpp = _sum_at(m, np.einsum("nai,naj->nij", wJ, J), M) + ridge * np.eye(3)
    gp = _sum_at(m, np.einsum("nai,na->ni", wJ, u), M)
    Hqq = _sum_at(t, np.einsum("nai,naj->nij", wB, B), T)
    Hqq[:, np.arange(K), np.arange(K)] += np.r_[ridge, ridge, np.full(2 * G, lam)]
    gq = _sum_at(t, np.einsum("nai,na->ni", wB, u), T)
    Hpq = np.einsum("nai,naj->nij", wJ, B)                              # (n, 3, K) per observation
    Hinv = np.linalg.inv(Hpp)
    S = np.zeros((T, K, T, K))
    S[np.arange(T), :, np.arange(T), :] = Hqq
    # S -= Hqp Hpp^-1 Hpq = sum over landmarks k of X_k^T Y_k, X_k / Y_k (3, T K) = Hpq / Hpp^-1 Hpq of its
    # observations added at their tilts: one product for all landmarks, as solve_linear's (a loop over landmarks
    # with np.add.at on a (n_k, n_k, K, K) block each was 0.8 - 1.6 s of a solve at 270 landmarks x 55 tilts)
    Lq = np.einsum("nij,njk->nik", Hinv[m], Hpq)                        # (n, 3, K)
    li = m * T + t

    def at_tilts(X):                                                    # (n, 3, K) -> (T K, 3 M), rows (t, a), cols (m, i)
        E = np.stack([np.bincount(li, weights=X[:, i, a], minlength=M * T) for i in range(3) for a in range(K)], -1)
        return E.reshape(M, T, 3, K).transpose(1, 3, 0, 2).reshape(T * K, 3 * M)
    S -= (torch.as_tensor(at_tilts(Hpq)) @ torch.as_tensor(at_tilts(Lq)).T).numpy().reshape(T, K, T, K)
    rhs = gq - _sum_at(t, np.einsum("nia,ni->na", Hpq, np.einsum("mij,mj->mi", Hinv, gp)[m]), T)
    # a field common to every tilt (a scale or turn of the whole volume against the images, which the points absorb)
    # is gauge: the control values' mean over the tilts is held at zero
    for a in range(2, K):
        S[:, a, :, a] += WARP_MEAN_LAM
    q = torch.linalg.solve(torch.as_tensor(S.reshape(T * K, T * K)), torch.as_tensor(rhs.reshape(-1))).numpy()
    q = q.reshape(T, K)
    gr = gp - _sum_at(m, np.einsum("nik,nk->ni", Hpq, q[t]), M)
    P = np.einsum("mij,mj->mi", Hinv, gr)
    pred = np.einsum("nij,nj->ni", J, P[m]) + np.einsum("nak,nk->na", B, q[t])
    c = np.stack([q[:, 2:2 + G], q[:, 2 + G:]], -1)                     # (T, G, 2)
    return P, q[:, :2], c, np.linalg.norm(pred - u, axis=1)


def _warp_weights(obs: np.ndarray, apix_img: float, shape: tuple, n: int) -> np.ndarray:
    from .tomo_warp import field_weights
    xy = obs[:, 2:4] / apix_img + np.array([shape[1] // 2, shape[0] // 2])
    return field_weights(xy, shape, n)


def _fit_points(A2, obs, s, d):
    """Each landmark's 3D position from its observations with the shifts s (T, 2) and per-observation warp
    displacements d (n, 2) fixed; residuals (n,)."""
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    y = obs[:, 2:4] - s[t] - d
    J = A2[t]
    M = m.max() + 1 if len(m) else 0
    H = np.zeros((M, 3, 3))
    g = np.zeros((M, 3))
    np.add.at(H, m, np.einsum("nai,naj->nij", J, J))
    np.add.at(g, m, np.einsum("nai,na->ni", J, y))
    P = np.linalg.solve(H + 1e-6 * np.eye(3), g[..., None])[..., 0]
    return np.linalg.norm(np.einsum("nij,nj->ni", J, P[m]) - y, axis=1)


def local_warp(obs: np.ndarray, groups: np.ndarray, A2: np.ndarray, T: int, apix_img: float, shape: tuple, grid: int,
               log=None, seed: int = 0) -> dict:
    """Per-tilt image warps solved with the landmarks (solve_warp) on the adjusted geometry A2 (T, 2, 3). grid -1:
    n = 2 and 3 tried on the landmarks of 1 - WARP_HOLDOUT of the followed patches (groups (M,): a patch's pieces stay
    together), each held-out landmark's position fitted with the shifts and warps fixed, and the grid kept whose
    held-out rms residual is lowest and at least WARP_GAIN below the rigid one's. Returns n (0: none), shifts (T, 2),
    c (T, G, 2), residuals and the held-out numbers."""
    obs = obs[:, :4]
    M = int(obs[:, 0].max()) + 1
    used_m = np.unique(obs[:, 0].astype(int))
    r0 = solve_warp(A2, obs, np.ones(len(obs)), M, T, np.zeros((len(obs), 1)), 1e6)[3]
    sig = 1.4826 * float(np.median(r0)) + 1e-3
    lam = (sig / WARP_SIGMA_A) ** 2
    out = dict(n=0, held_out={})
    cands = [grid] if grid > 0 else [2, 3]
    if grid < 0:
        g = np.unique(groups[used_m])
        test_g = np.random.default_rng(seed).permutation(len(g))[:max(1, int(round(WARP_HOLDOUT * len(g))))]
        test_m = np.isin(groups, g[test_g])
        tr = ~test_m[obs[:, 0].astype(int)]
        te = ~tr
        if tr.sum() < 20 or te.sum() < 20:
            return out
        rms = {}
        for n in [0] + cands:
            Wf = _warp_weights(obs, apix_img, shape, n) if n else np.zeros((len(obs), 1))
            o_tr = obs[tr]
            _, s_n, c_n, _ = solve_warp(A2, o_tr, np.ones(len(o_tr)), M, T, Wf[tr], lam if n else 1e6)
            d = np.einsum("ng,ngk->nk", Wf[te], c_n[obs[te, 1].astype(int)]) if n else np.zeros((te.sum(), 2))
            ot = obs[te].copy()
            ids, inv = np.unique(ot[:, 0], return_inverse=True)
            ot[:, 0] = inv
            r = _fit_points(A2, ot, s_n, d)
            r = np.minimum(r, 5 * sig)                               # outliers bounded
            rms[n] = float(np.sqrt(np.mean(r ** 2)))
        out["held_out"] = {str(k): round(v, 3) for k, v in rms.items()}
        best = min(cands, key=lambda k: rms[k])
        if rms[best] > (1 - WARP_GAIN) * rms[0]:
            if log:
                log(f"[tomo align] local warp: held-out landmarks {rms[0]:.2f} Å rigid, "
                    + ", ".join(f"{rms[k]:.2f} Å with {k} x {k}" for k in cands) + ": none")
            return out
        cands = [best]
    n = cands[0]
    Wf = _warp_weights(obs, apix_img, shape, n)
    w = np.ones(len(obs))
    for _ in range(3):                                                # Huber reweighting
        P, s_n, c_n, r = solve_warp(A2, obs, w, M, T, Wf, lam)
        sg = 1.4826 * float(np.median(r)) + 1e-6
        w = np.minimum(1.0, 1.5 * sg / np.maximum(r, 1e-9))
    mean = c_n.mean(1)                                                # the field's constant: into the shifts
    out.update(n=n, shifts=s_n + mean, c=c_n - mean[:, None], resid=r, points=P,
               rms_a=round(float(np.sqrt(np.mean((c_n - mean[:, None]) ** 2) * 2)), 2))
    if log:
        ho = out["held_out"]
        log(f"[tomo align] local warp {n} x {n}: control values {out['rms_a']:.1f} Å rms"
            + (f"; held-out landmarks {ho['0']:.2f} Å rigid, {ho[str(n)]:.2f} Å warped" if ho else ""))
    return out


def gauge_difference(A: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two alignments' shifts compared up to the gauge (a 3D move d of the volume: s -> s - A_xy d): the best d and
    the remaining per-tilt difference (T, 2) Å."""
    A2 = A[:, :2]
    D = A2.reshape(-1, 3)
    y = (s1 - s2).reshape(-1)
    d = np.linalg.lstsq(-D, y, rcond=None)[0]
    return d, (s1 - s2 + np.einsum("tij,j->ti", A2, d))
