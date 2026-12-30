# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""StatePathway (statepath.py), the grid: histograms of the coordinates per noise group, their deconvolution, the
smoothing chosen on held-out particles, free energies."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "statepath")          # (this file's code runs in statepath's namespace: modparts.include)

import math
from dataclasses import dataclass

import numpy as np

KB_KCAL = 0.0019872043          # Boltzmann constant, kcal / (mol K)
G_CAP = 12.0                    # free energies above this (kT) are not resolved: points where the density is ~0
MAX_POST_VAR = 0.9              # particles whose posterior variance is above this (prior units) carry almost nothing
                                # about the coordinate (views that do not see the change): left out of the density
SE_RULE = 1.0                   # smoothing: the smoothest within this many standard errors of the best held-out score
N_GROUPS = 12                   # noise groups of the deconvolution
SMOOTH_CANDIDATES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)     # EMS smoothing widths tried (grid points)
EQUILIBRIUM_NOTE = ("Free energies assume the particles were in equilibrium before vitrification and that cooling "
                    "froze that ensemble (equilibrium quench): G = -kT ln p, with p the deconvolved density of the "
                    "particles' latent coordinates. Populations and the barriers between basins are thermodynamic "
                    "statements under that assumption; they carry no direction - an equilibrium ensemble has no arrow "
                    "of time - and say nothing about rates beyond the barrier heights.")


def kt_kcal(temperature_k: float) -> float:
    return KB_KCAL * float(temperature_k)


# ================================================================================================ coordinates
def unshrink(ez: np.ndarray, post_var: np.ndarray, max_var: float = MAX_POST_VAR):
    """Posterior means E[z] and variances s^2 (prior N(0, 1) per dimension) -> the maximum-likelihood coordinates
    z_hat = E[z] / (1 - s^2), their noise variance s^2 / (1 - s^2), and which particles are kept (s^2 <= max_var in
    every dimension). Arrays (n, d)."""
    ez = np.asarray(ez, np.float64)
    s2 = np.clip(np.asarray(post_var, np.float64), 1e-6, 0.999)
    keep = (s2 <= max_var).all(1)
    zhat = ez / (1.0 - s2)
    var = s2 / (1.0 - s2)
    return zhat, var, keep


# ================================================================================================ the grid
@dataclass
class Grid:
    lo: np.ndarray                  # (d,) first grid point
    step: np.ndarray                # (d,) spacing
    n: tuple                        # points per dimension

    @property
    def d(self) -> int:
        return len(self.n)

    def axes(self) -> list:
        return [self.lo[k] + self.step[k] * np.arange(self.n[k]) for k in range(self.d)]

    def points(self) -> np.ndarray:
        """(prod n, d) coordinates of every grid point, C order."""
        g = np.meshgrid(*self.axes(), indexing="ij")
        return np.stack([x.ravel() for x in g], 1)

    def index(self, z: np.ndarray) -> np.ndarray:
        """Nearest grid point (flat index) of points z (m, d)."""
        z = np.atleast_2d(z)
        ii = [np.clip(np.round((z[:, k] - self.lo[k]) / self.step[k]).astype(int), 0, self.n[k] - 1) for k in range(self.d)]
        return np.ravel_multi_index(ii, self.n)

    def coord(self, flat) -> np.ndarray:
        ii = np.unravel_index(np.asarray(flat), self.n)
        return np.stack([self.lo[k] + self.step[k] * ii[k] for k in range(self.d)], -1)

    def to_dict(self) -> dict:
        return dict(lo=[float(x) for x in self.lo], step=[float(x) for x in self.step], n=list(self.n))


def default_points(d: int) -> int:
    return {1: 160, 2: 64}.get(d, 32)


def make_grid(z: np.ndarray, n: int | None = None, pad: float = 0.12) -> Grid:
    """A grid over the measured coordinates (0.3 - 99.7 percentiles per dimension, padded by `pad` of the width)."""
    z = np.atleast_2d(np.asarray(z, np.float64))
    d = z.shape[1]
    n = int(n or default_points(d))
    lo, hi = np.percentile(z, 0.3, axis=0), np.percentile(z, 99.7, axis=0)
    w = np.maximum(hi - lo, 1e-6)
    lo, hi = lo - pad * w, hi + pad * w
    step = (hi - lo) / (n - 1)
    return Grid(lo, step, (n,) * d)


def bin_linear(grid: Grid, z: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Cloud-in-cell histogram of points z (m, d) on the grid (points outside are put on the edge)."""
    z = np.atleast_2d(np.asarray(z, np.float64))
    m, d = z.shape
    w = np.ones(m) if weights is None else np.asarray(weights, np.float64)
    u = (z - grid.lo) / grid.step
    out = np.zeros(int(np.prod(grid.n)))
    i0 = np.floor(u).astype(int)
    f = u - i0
    for corner in range(2 ** d):
        idx, wt = [], w.copy()
        for k in range(d):
            b = (corner >> k) & 1
            ik = i0[:, k] + b
            wt = wt * (f[:, k] if b else 1.0 - f[:, k])
            idx.append(np.clip(ik, 0, grid.n[k] - 1))
        out += np.bincount(np.ravel_multi_index(idx, grid.n), weights=wt, minlength=out.size)
    return out.reshape(grid.n)


# ================================================================================================ deconvolution
@dataclass
class Groups:
    """Particles grouped by noise level: per group its members, its noise sd per dimension (grid units, the linear
    binning's own blur Delta^2 / 6 added)."""
    members: list
    sd_grid: np.ndarray             # (n_groups, d)
    var: np.ndarray                 # (n_groups, d) noise variance in coordinate units


def noise_groups(var: np.ndarray, grid: Grid, n_groups: int = N_GROUPS) -> Groups:
    var = np.atleast_2d(np.asarray(var, np.float64))
    tot = var.mean(1)
    q = np.quantile(tot, np.linspace(0, 1, n_groups + 1))
    lab = np.clip(np.searchsorted(q[1:-1], tot, side="right"), 0, n_groups - 1)
    members, sds, vs = [], [], []
    for g in range(n_groups):
        m = np.flatnonzero(lab == g)
        if not len(m):
            continue
        v = np.median(var[m], axis=0)
        members.append(m)
        vs.append(v)
        sds.append(np.sqrt(v / grid.step ** 2 + 1.0 / 6.0))
    return Groups(members, np.asarray(sds), np.asarray(vs))


def _blur(a: np.ndarray, sd) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    sd = np.broadcast_to(np.asarray(sd, np.float64), (a.ndim,))
    if not np.any(sd > 1e-3):
        return a
    return gaussian_filter(a, sd, mode="constant", truncate=4.0)


def histograms(grid: Grid, z: np.ndarray, groups: Groups, weights: np.ndarray | None = None) -> np.ndarray:
    """Per group the linear histogram of its members' measured coordinates (weights: e.g. bootstrap counts)."""
    return np.stack([bin_linear(grid, z[m], None if weights is None else weights[m]) for m in groups.members])


def deconvolve(hist: np.ndarray, groups: Groups, smooth: float = 1.0, iters: int = 300, w0: np.ndarray | None = None,
               tol: float = 1e-7) -> np.ndarray:
    """The density of the true coordinates on the grid (sums to 1) from the groups' histograms of measured ones:
    EM for the mixing weights of grid points under each group's Gaussian noise (Richardson-Lucy), every step followed
    by a Gaussian smoothing of `smooth` grid points (EMS). Mass the noise carries off the grid is accounted for."""
    shape = hist.shape[1:]
    tot = hist.sum()
    w = (np.full(shape, 1.0 / np.prod(shape)) if w0 is None else np.maximum(np.asarray(w0, np.float64), 1e-300))
    w = w / w.sum()
    norm = np.zeros(shape)
    for g in range(len(hist)):                      # the share of a grid point's mass a group's noise keeps on the grid
        norm += hist[g].sum() * _blur(np.ones(shape), groups.sd_grid[g])
    norm = np.maximum(norm / max(tot, 1e-300), 1e-12)
    for _ in range(int(iters)):
        acc = np.zeros(shape)
        for g in range(len(hist)):
            if hist[g].sum() <= 0:
                continue
            pred = _blur(w, groups.sd_grid[g])
            acc += _blur(hist[g] / np.maximum(pred, 1e-300), groups.sd_grid[g])
        new = w * acc / max(tot, 1e-300) / norm
        if smooth > 0:
            new = _blur(new, smooth)
        new = np.maximum(new, 0)
        new /= max(new.sum(), 1e-300)
        ch = float(np.abs(new - w).sum())
        w = new
        if ch < tol:
            break
    return w


def heldout_loglik(w: np.ndarray, hist: np.ndarray, groups: Groups, sd: bool = False):
    """Log-likelihood (per particle) of another set's measured coordinates (histograms per group) under the density
    w blurred by each group's noise; sd: also the standard deviation of the per-particle values."""
    ll, ll2, n = 0.0, 0.0, 0.0
    for g in range(len(hist)):
        if hist[g].sum() <= 0:
            continue
        lp = np.log(np.maximum(_blur(w, groups.sd_grid[g]), 1e-12))
        ll += float((hist[g] * lp).sum())
        ll2 += float((hist[g] * lp * lp).sum())
        n += float(hist[g].sum())
    m = ll / max(n, 1.0)
    if sd:
        return m, math.sqrt(max(ll2 / max(n, 1.0) - m * m, 0.0)), n
    return m


def _heldout_terms(w: np.ndarray, hist: np.ndarray, groups: Groups) -> tuple:
    """Per grid point and group: the log predicted density (blurred by the group's noise) and the counts."""
    lp = np.stack([np.log(np.maximum(_blur(w, groups.sd_grid[g]), 1e-12)) for g in range(len(hist))])
    return lp, hist


def choose_smoothing(grid: Grid, z: np.ndarray, groups: Groups, half: np.ndarray, iters: int = 200,
                     candidates=SMOOTH_CANDIDATES) -> dict:
    """The EMS smoothing width by two-fold cross-validation between the halves: fitted on one half, the other's
    measurements scored, both ways. The held-out likelihood of noisy measurements barely tells fine structure from
    noise (in 2D it preferred no smoothing, and the unsmoothed fit split one state into several), so the smoothest
    width whose score is within SE_RULE standard errors of the best is taken (the one-standard-error rule, Breiman et
    al. 1984), the error of the paired per-particle difference from the best."""
    hs = []
    for h in (0, 1):
        wts = (np.asarray(half) == h).astype(np.float64)
        hs.append(histograms(grid, z, groups, wts))
    terms = []
    for s in candidates:
        w0 = deconvolve(hs[0], groups, s, iters)
        w1 = deconvolve(hs[1], groups, s, iters)
        terms.append((_heldout_terms(w0, hs[1], groups)[0], _heldout_terms(w1, hs[0], groups)[0]))
    cnt = (hs[1], hs[0])
    n = float(hs[0].sum() + hs[1].sum())

    def mean(k):
        return sum(float((cnt[f] * terms[k][f]).sum()) for f in (0, 1)) / max(n, 1.0)
    lls = [mean(k) for k in range(len(candidates))]
    kb = int(np.argmax(lls))
    rows = []
    for k, s in enumerate(candidates):
        d = [terms[k][f] - terms[kb][f] for f in (0, 1)]
        m = sum(float((cnt[f] * d[f]).sum()) for f in (0, 1)) / max(n, 1.0)
        v = sum(float((cnt[f] * d[f] ** 2).sum()) for f in (0, 1)) / max(n, 1.0) - m * m
        rows.append(dict(smooth=float(s), heldout_loglik=round(lls[k], 6), diff=round(m, 6),
                         se=round(math.sqrt(max(v, 0.0) / max(n, 1.0)), 6)))
    ok = [r for r in rows if r["diff"] >= -SE_RULE * r["se"]]
    pick = max(ok, key=lambda r: r["smooth"])
    return dict(smooth=pick["smooth"], best=float(candidates[kb]), trials=rows)


def free_energy(w: np.ndarray, cap: float = G_CAP) -> np.ndarray:
    """G = -ln p (kT) relative to its minimum, capped at `cap`."""
    p = np.asarray(w, np.float64)
    g = -np.log(np.maximum(p / max(p.max(), 1e-300), 1e-300))
    return np.minimum(g, cap)
