# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Free-energy landscape and pathway of the states a heterogeneity model found: the StatePathway job ("Landscape and
pathway").

Input: a latent job (Modes3D, its ModeMaps, or Manifold3D) - each particle's coordinates in a latent space where the
map changes - optionally an atomic model and the user's anchors. Output: the population free energy over the
reproducible latent coordinates, its basins (states), the saddles between them, the minimum free-energy path, maps of
the states along that path, which chains' density each state holds (the input model docked once, one placement in
every state's map), and an order of the states (a direction only from the user's anchors). The models of the states
and what changes between them are a Model along a motion job on the states, queued by this job when it has a model
(one model-fitting path; jobs made by older versions fitted their own models along the route and keep them).

Physics and its assumption (docs/wiki/statepathway.md has the derivation). If the particles were in equilibrium at the
temperature T before vitrification and the cooling froze that ensemble without letting it relax (the
"equilibrium-quench" assumption; Fischer et al. 2010, Dashti et al. 2014; Bock & Grubmuller 2022 for how far cooling
may shift it), the share of particles at a latent point is the Boltzmann weight of the free energy there:

    G(z) = -kT ln p(z) + const

p(z) is the density of the TRUE coordinates. What the latent job gives is a noisy measurement of each particle's
coordinate, and a density of noisy measurements is the true density blurred by the noise: barriers come out lower and
minima shallower. Here:

  * Each coordinate's measurement noise. Modes3D's E-step gives the posterior of z_i under the prior N(0, I):
    Sigma_i = (I + M_i)^-1, E[z_i] = Sigma_i b_i, with M_i = Re(B_i^H D B_i) the precision the image carries about z_i.
    The maximum-likelihood coordinate and its noise follow from these alone: z_hat_i = M_i^-1 (I + M_i) E[z_i] =
    E[z_i] / (1 - s_i^2) and Var = M_i^-1 = s_i^2 / (1 - s_i^2) per dimension (s_i^2 the posterior variance; diagonal:
    `unshrink`). Modes3D jobs store s_i (columns mode_k_sd); for older ones the job runs that E-step
    once more with the Modes3D job's own maps (`modes.posterior_pass`) and checks that it gives back the stored
    coordinates. Manifold3D stores its variational posterior's sd (z_sd); the same relation is applied per dimension
    (exact only where the decoder is locally linear).
  * The density of the true coordinates on a grid by expectation-maximisation deconvolution with heteroscedastic
    Gaussian noise (the particles grouped by noise level; Richardson-Lucy steps per group, each followed by a small
    smoothing - EMS, Silverman et al. 1990; the noisy-measurement model of Bovy et al. 2011). The smoothing width is
    chosen by cross-validation between the gold-standard halves (fitted on one, scored on the other's measurements).
  * Errors: micrograph bootstrap (micrographs resampled with replacement - particles of one micrograph share ice,
    defocus and drift, so resampling particles would understate them) and the two halves fitted separately; an error
    is the larger of the bootstrap sd and half the difference between the halves.

States are the basins of G (persistence on the grid: a minimum is a state only if the barrier to its neighbour is at
least `min_barrier_kt` and twice its error, and it holds at least `min_population`); saddles are the lowest points
between neighbouring basins; the minimum free-energy path between two minima minimises the integral of exp(G / kT)
along it (Dijkstra on the grid; it crosses the lowest saddle and follows the valley floor). The basins' connection
graph is the minimum spanning tree of saddle heights: when it is a chain it gives the states' adjacency (e.g. B - A -
C) with the barrier each way. It gives no direction: an equilibrium ensemble has no arrow of time, and the same
populations arise whichever way the reaction runs. A direction comes only from the user (`anchor_state`, or a chain
whose density is in one end state only, `anchor_chain`).

Energies from models (older jobs' and their extras) are structural measures and are labelled so: the elastic-network
(ANM, Atilgan et al. 2001) strain energy of each state's model relative to the docked consensus, buried interface area
per chain pair (Shrake & Rupley 1973 dot surface) and clashes. None of them is a free energy.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np

from . import pathmap
from .jobspec import warn_mark
from .project import logged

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


def _minima(w: np.ndarray, min_barrier: float, min_population: float) -> list:
    """Grid points of the basins' minima (persistence, then the population / barrier floor without errors)."""
    G = free_energy(w)
    lab = significant_basins(w, G, persistence_basins(G, min_barrier)["labels"], None, None, min_barrier,
                             min_population, log=lambda *a, **k: None)
    nb = int(lab.max()) + 1 if (lab >= 0).any() else 0
    return [int(x) for x in basin_stats(w, G, lab, nb)["argmin"]] if nb else []


def reproducible_smoothing(grid: Grid, z: np.ndarray, groups: Groups, half: np.ndarray, start: float, iters: int,
                           min_barrier: float, min_population: float, candidates=SMOOTH_CANDIDATES,
                           tol_points: float = 0.0) -> dict:
    """The least smoothing, at or above the cross-validated one (start), at which the two halves, each fitted alone,
    find the same basins as all the particles together (as many, minima within tol_points grid points - default 6 %
    of the grid). The held-out likelihood alone kept the fine structure of a thin valley, where the minima along it
    are noise: one state came out as several. Returns {smooth, trials}; the largest candidate when none agrees."""
    tol = tol_points or max(2.0, 0.06 * max(grid.n))
    pts = np.array(np.unravel_index(np.arange(int(np.prod(grid.n))), tuple(grid.n))).T
    hs = [histograms(grid, z, groups, (np.asarray(half) == h).astype(np.float64)) for h in (0, 1)]
    full = hs[0] + hs[1]
    rows = []
    cands = [c for c in candidates if c >= start] or [max(candidates)]
    for s in cands:
        mins = [_minima(deconvolve(h, groups, s, iters), min_barrier, min_population) for h in (full, hs[0], hs[1])]
        same = len(mins[0]) == len(mins[1]) == len(mins[2])
        if same and mins[0]:
            for hm in mins[1:]:
                d = np.sqrt(((pts[mins[0]][:, None, :] - pts[hm][None, :, :]) ** 2).sum(2))
                same &= bool((d.min(1) <= tol).all() and (d.min(0) <= tol).all())
        rows.append(dict(smooth=float(s), basins=[len(m) for m in mins], agree=bool(same)))
        if same:
            return dict(smooth=float(s), trials=rows)
    return dict(smooth=float(cands[-1]), trials=rows, agreed=False)


def free_energy(w: np.ndarray, cap: float = G_CAP) -> np.ndarray:
    """G = -ln p (kT) relative to its minimum, capped at `cap`."""
    p = np.asarray(w, np.float64)
    g = -np.log(np.maximum(p / max(p.max(), 1e-300), 1e-300))
    return np.minimum(g, cap)


# ================================================================================================ basins
def _neighbour_offsets(shape, diagonal: bool = False) -> list:
    d = len(shape)
    offs = []
    import itertools
    for o in itertools.product((-1, 0, 1), repeat=d):
        if all(x == 0 for x in o):
            continue
        if not diagonal and sum(abs(x) for x in o) != 1:
            continue
        offs.append(np.array(o))
    return offs


def _neighbours(flat: int, shape, offs) -> list:
    idx = np.array(np.unravel_index(flat, shape))
    out = []
    for o in offs:
        q = idx + o
        if np.all(q >= 0) and np.all(q < np.array(shape)):
            out.append(int(np.ravel_multi_index(tuple(q), shape)))
    return out


def _neighbour_table(shape) -> list:
    """Per flat grid index its face neighbours' flat indices (lists, for the flooding loops)."""
    shape = tuple(int(x) for x in shape)
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    cols = []
    for ax in range(len(shape)):
        for s_ in (-1, 1):
            nb = np.full(shape, -1, np.int64)
            dst = [slice(None)] * len(shape)
            src = [slice(None)] * len(shape)
            if s_ == 1:
                dst[ax], src[ax] = slice(0, -1), slice(1, None)
            else:
                dst[ax], src[ax] = slice(1, None), slice(0, -1)
            nb[tuple(dst)] = idx[tuple(src)]
            cols.append(nb.ravel())
    t = np.stack(cols, 1)
    return [[int(q) for q in row if q >= 0] for row in t]


_NBR_CACHE: dict = {}


def seeded_basins(G: np.ndarray, seeds, cap: float = G_CAP) -> np.ndarray:
    """Labels of G's grid points by flooding from given minima (flat indices, basin k from seeds[k]): each point joins
    the basin it reaches over the lowest pass (priority flood at water level max(G), Meyer's marker watershed), so the
    boundary between two basins lies on G's own lowest pass between their seeds - the saddle of THIS G, wherever it
    is. Points at or above cap stay -1. Used to re-find every bootstrap replica's and half set's boundaries (frozen
    labels would keep the full fit's saddle and leave the boundary's own uncertainty out of the errors)."""
    import heapq
    shape = tuple(G.shape)
    if shape not in _NBR_CACHE:
        _NBR_CACHE.clear()
        _NBR_CACHE[shape] = _neighbour_table(shape)
    nbr = _NBR_CACHE[shape]
    flat = np.minimum(np.nan_to_num(G.ravel(), nan=cap, posinf=cap), cap).tolist()
    lab = [-1] * len(flat)
    heap = []
    for k, sd in enumerate(seeds):
        sd = int(sd)
        if 0 <= sd < len(flat) and lab[sd] < 0:
            lab[sd] = k
            heap.append((flat[sd], sd))
    heapq.heapify(heap)
    while heap:
        g, p = heapq.heappop(heap)
        k = lab[p]
        for q in nbr[p]:
            if lab[q] < 0 and flat[q] < cap:
                lab[q] = k
                heapq.heappush(heap, (max(flat[q], g), q))
    return np.asarray(lab, np.int64).reshape(shape)


def ambiguous_region(G: np.ndarray, labels: np.ndarray, a: int, b: int, saddle: int, within_kt: float) -> np.ndarray:
    """Flat indices of the points of basins a and b within within_kt of their saddle's free energy and joined to the
    saddle through such points: where the boundary could equally lie (a flat ridge makes this region wide). Its mass
    moved to either side bounds how far the boundary's placement alone can move the two populations."""
    shape = tuple(G.shape)
    if shape not in _NBR_CACHE:
        _NBR_CACHE.clear()
        _NBR_CACHE[shape] = _neighbour_table(shape)
    nbr = _NBR_CACHE[shape]
    flat, lab = G.ravel(), labels.ravel()
    floor = float(flat[saddle]) - float(within_kt)
    seen = {int(saddle)}
    todo = [int(saddle)]
    while todo:
        p = todo.pop()
        for q in nbr[p]:
            if q not in seen and lab[q] in (a, b) and flat[q] >= floor:
                seen.add(q)
                todo.append(q)
    return np.fromiter(seen, np.int64)


def persistence_basins(G: np.ndarray, min_barrier: float = 0.5, cap: float = G_CAP) -> dict:
    """Basins of G by persistence (points in increasing G; a new minimum starts a basin; where two basins meet, the
    one with the higher minimum is merged into the other when its barrier there is below min_barrier). Points at or
    above the cap stay unassigned (-1). Returns labels (shape of G, basin index or -1), minima (flat index per basin),
    saddles {(a, b): (G, flat index)} - the lowest point where basins a and b meet."""
    shape = G.shape
    flat = G.ravel()
    offs = _neighbour_offsets(shape)
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    lab = np.full(flat.size, -1, np.int64)
    minv = {}
    raw_saddles = []
    for p in np.argsort(flat, kind="stable"):
        p = int(p)
        if flat[p] >= cap:
            break
        roots = set()
        for q in _neighbours(p, shape, offs):
            if lab[q] >= 0:
                roots.add(find(int(lab[q])))
        if not roots:
            parent[p] = p
            minv[p] = flat[p]
            lab[p] = p
            continue
        rs = sorted(roots, key=lambda r: minv[r])
        keep = rs[0]
        lab[p] = keep
        for r in rs[1:]:
            if flat[p] - minv[r] < min_barrier:
                parent[r] = keep
            else:
                raw_saddles.append((float(flat[p]), p, keep, r))
    roots = sorted({find(int(x)) for x in lab if x >= 0}, key=lambda r: minv[r])
    rid = {r: k for k, r in enumerate(roots)}
    labels = np.array([rid[find(int(x))] if x >= 0 else -1 for x in lab], np.int64).reshape(shape)
    saddles = {}
    for g, p, a, b in raw_saddles:
        a, b = rid[find(a)], rid[find(b)]
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        if key not in saddles or g < saddles[key][0]:
            saddles[key] = (g, p)
    minima = [int(r) for r in roots]
    return dict(labels=labels, minima=minima, saddles=saddles)


def basin_saddles(G: np.ndarray, labels: np.ndarray) -> dict:
    """{(a, b): (G, flat index)}: for every pair of neighbouring basins the lowest of the two points of each touching
    pair of grid points (the boundary's lowest pass), from the labels."""
    shape = G.shape
    out = {}
    for ax in range(G.ndim):
        sl_a = [slice(None)] * G.ndim
        sl_b = [slice(None)] * G.ndim
        sl_a[ax] = slice(0, -1)
        sl_b[ax] = slice(1, None)
        la, lb = labels[tuple(sl_a)], labels[tuple(sl_b)]
        ga, gb = G[tuple(sl_a)], G[tuple(sl_b)]
        m = (la >= 0) & (lb >= 0) & (la != lb)
        if not m.any():
            continue
        idx_a = np.ravel_multi_index(np.nonzero(m), la.shape)
        coords = np.array(np.unravel_index(idx_a, la.shape))
        cb = coords.copy()
        cb[ax] += 1
        fa = np.ravel_multi_index(tuple(coords), shape)
        fb = np.ravel_multi_index(tuple(cb), shape)
        hv = np.maximum(ga[m], gb[m])
        pv = np.where(ga[m] >= gb[m], fa, fb)
        for a, b, h, p in zip(la[m], lb[m], hv, pv):
            key = (int(min(a, b)), int(max(a, b)))
            if key not in out or h < out[key][0]:
                out[key] = (float(h), int(p))
    return out


def basin_stats(w: np.ndarray, G: np.ndarray, labels: np.ndarray, nb: int) -> dict:
    flat_w, flat_g, flat_l = w.ravel(), G.ravel(), labels.ravel()
    pop = np.array([flat_w[flat_l == k].sum() for k in range(nb)])
    gmin = np.array([flat_g[flat_l == k].min() if (flat_l == k).any() else np.inf for k in range(nb)])
    argmin = np.array([np.flatnonzero(flat_l == k)[np.argmin(flat_g[flat_l == k])] if (flat_l == k).any() else -1
                       for k in range(nb)])
    return dict(pop=pop, gmin=gmin, argmin=argmin)


def relabel(labels: np.ndarray, mapping: dict) -> np.ndarray:
    out = labels.copy()
    for a, b in mapping.items():
        out[labels == a] = b
    keep = sorted({int(x) for x in np.unique(out) if x >= 0})
    rid = {k: i for i, k in enumerate(keep)}
    res = np.full_like(out, -1)
    for k, i in rid.items():
        res[out == k] = i
    return res


def _replica_barriers(G_r: np.ndarray, seeds) -> dict:
    """{((a, b), k): barrier from basin k over its saddle with its neighbour} in a replica's own landscape G_r, its
    basins flooded from the seeds (seeded_basins)."""
    lab = seeded_basins(G_r, seeds)
    flat, fl = G_r.ravel(), lab.ravel()
    gmin = {}
    for k in range(len(seeds)):
        m = fl == k
        gmin[k] = float(flat[m].min()) if m.any() else np.nan
    out = {}
    for (a, b), (g, _p) in basin_saddles(G_r, lab).items():
        out[((a, b), a)] = float(g) - gmin[a]
        out[((a, b), b)] = float(g) - gmin[b]
    return out


def significant_basins(w: np.ndarray, G: np.ndarray, labels: np.ndarray, G_boot: np.ndarray | None,
                       w_boot: np.ndarray | None, min_barrier: float, min_population: float, z_sig: float = 2.0,
                       log=print, G_half=None) -> np.ndarray:
    """Merge basins until every one holds >= min_population of the density and the barrier to its lowest neighbour
    (saddle - its minimum) is >= min_barrier and >= z_sig x that barrier's error (the larger of its bootstrap sd and
    half the difference between the two half sets' barriers, each half fitted on its own; in every replica and half
    the barrier is read at ITS OWN saddle, the basins flooded from the current minima: `seeded_basins`). The weakest
    offender goes first, into the neighbour across its lowest saddle; a basin with no neighbour (an island beyond the
    free-energy cap) below min_population is dropped (its points unassigned)."""
    labels = labels.copy()
    while True:
        nb = int(labels.max()) + 1
        if nb <= 1:
            return labels
        sad = basin_saddles(G, labels)
        st = basin_stats(w, G, labels, nb)
        reps_b = [_replica_barriers(gb, st["argmin"]) for gb in (G_boot if G_boot is not None else [])]
        reps_h = [_replica_barriers(gh, st["argmin"]) for gh in (G_half if G_half is not None else [])]
        worst, worst_score, into = None, None, None
        for k in range(nb):
            nbrs = [(v[0], (a if b == k else b), v[1]) for (a, b), v in sad.items() if k in (a, b)]
            if not nbrs:
                if st["pop"][k] < min_population:
                    score = (st["pop"][k] - min_population) * 50.0
                    if worst_score is None or score < worst_score:
                        worst, worst_score, into = k, score, -1
                continue
            gs, other, sp = min(nbrs)
            barrier = gs - st["gmin"][k]
            key_ = (min(k, other), max(k, other))
            bb = np.array([r.get((key_, k), np.nan) for r in reps_b], float)
            sd = float(np.nanstd(bb)) if np.isfinite(bb).sum() > 1 else 0.0
            if len(reps_h) == 2:
                bh = [r.get((key_, k), np.nan) for r in reps_h]
                if all(np.isfinite(bh)):
                    sd = max(sd, 0.5 * abs(bh[0] - bh[1]))
            thr = max(min_barrier, z_sig * sd)
            score = min(barrier - thr, (st["pop"][k] - min_population) * 50.0)
            if score < 0 and (worst_score is None or score < worst_score):
                worst, worst_score, into = k, score, other
        if worst is None:
            return labels
        log(f"[pathway] basin merged: {worst} into {into} (barrier or population below the threshold)")
        labels = relabel(labels, {worst: into})


# ================================================================================================ paths
def mfep(G: np.ndarray, a: int, b: int, grid: Grid | None = None, cap: float = 30.0) -> list:
    """Minimum free-energy path between grid points a and b (flat indices): Dijkstra on the grid graph (face and
    diagonal neighbours) with edge cost length x exp(G at the edge's midpoint), G in kT. Returns the flat indices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    shape = G.shape
    n = G.size
    step = np.ones(G.ndim) if grid is None else np.asarray(grid.step, np.float64)
    step = step / step.mean()
    gg = np.minimum(np.nan_to_num(G, nan=cap, posinf=cap), cap).ravel()
    rows, cols, vals = [], [], []
    idx = np.arange(n).reshape(shape)
    for o in _neighbour_offsets(shape, diagonal=True):
        src = [slice(max(0, -x), shape[k] - max(0, x)) for k, x in enumerate(o)]
        dst = [slice(max(0, x), shape[k] - max(0, -x)) for k, x in enumerate(o)]
        s_, d_ = idx[tuple(src)].ravel(), idx[tuple(dst)].ravel()
        ln = float(np.sqrt(((o * step) ** 2).sum()))
        cost = ln * np.exp(0.5 * (gg[s_] + gg[d_]))
        rows.append(s_)
        cols.append(d_)
        vals.append(cost)
    M = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    _, pred = dijkstra(M, indices=int(a), return_predecessors=True)
    path = [int(b)]
    while path[-1] != int(a):
        p = int(pred[path[-1]])
        if p < 0:
            return [int(a), int(b)]
        path.append(p)
    return path[::-1]


def spanning_tree(nb: int, saddles: dict) -> list:
    """Minimum spanning tree of the basins by saddle height (Kruskal): [(a, b, G_saddle, flat index)]."""
    parent = list(range(nb))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    out = []
    for (a, b), (g, p) in sorted(saddles.items(), key=lambda kv: kv[1][0]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            out.append((a, b, g, p))
    return out


def chain_order(nb: int, edges: list) -> list | None:
    """The basins in order along the tree when it is a chain (every degree <= 2, connected), else None."""
    if nb == 1:
        return [0]
    deg = np.zeros(nb, int)
    nbr = {k: [] for k in range(nb)}
    for a, b, *_ in edges:
        deg[a] += 1
        deg[b] += 1
        nbr[a].append(b)
        nbr[b].append(a)
    if len(edges) != nb - 1 or deg.max() > 2:
        return None
    ends = [k for k in range(nb) if deg[k] == 1]
    start = min(ends)
    order, prev = [start], None
    while len(order) < nb:
        cur = order[-1]
        nxt = [x for x in nbr[cur] if x != prev]
        prev = cur
        order.append(nxt[0])
    return order


def longest_chain(nb: int, edges: list) -> list:
    """The longest path (in basins) through the tree: the main route when the tree branches."""
    nbr = {k: [] for k in range(nb)}
    for a, b, *_ in edges:
        nbr[a].append(b)
        nbr[b].append(a)

    def far(s):
        dist, prev, todo = {s: 0}, {s: None}, [s]
        while todo:
            c = todo.pop()
            for x in nbr[c]:
                if x not in dist:
                    dist[x], prev[x] = dist[c] + 1, c
                    todo.append(x)
        e = max(dist, key=dist.get)
        p, out = e, []
        while p is not None:
            out.append(p)
            p = prev[p]
        return e, out[::-1]
    a, _ = far(0)
    _, path = far(a)
    return path


# ================================================================================================ the landscape
def landscape(zhat: np.ndarray, var: np.ndarray | None, half: np.ndarray | None, mic: np.ndarray | None,
              n_grid: int = 0, deconvolve_noise: bool = True, min_barrier: float = 0.5, min_population: float = 0.02,
              n_boot: int = 50, seed: int = 0, iters: int = 300, smooth: float | None = None, zh=None, zh_var=None,
              log=print, sensitivity_check: bool = True) -> dict:
    """The whole landscape from measured coordinates zhat (n, d) with noise variances var (n, d) (None: no
    deconvolution, the density of the measurements), half sets and micrographs (bootstrap units). zh / zh_var: each
    particle's coordinates in its own half set's model (Modes3D's half check), for the half-set estimates (else the
    halves' particles at the full model's coordinates). Returns grid, w
    (deconvolved density), G, G_obs (measurements' density), labels, basins (table), saddles, tree, order, the
    bootstrap and half-set estimates."""
    t0 = time.time()
    zhat = np.atleast_2d(np.asarray(zhat, np.float64))
    if zhat.shape[0] == 1 and zhat.shape[1] > 1 and (var is None or np.ndim(var) == 1):
        zhat = zhat.T
    n, d = zhat.shape
    rng = np.random.default_rng(seed)
    if var is None or not deconvolve_noise:
        var_ = np.zeros((n, d))
    else:
        var_ = np.atleast_2d(np.asarray(var, np.float64)).reshape(n, d)
    half = np.asarray(half) if half is not None else rng.permutation(n) % 2
    if mic is None:
        mic = np.arange(n)
    mic = np.asarray(mic)
    grid = make_grid(zhat, n_grid)
    groups = noise_groups(var_, grid)
    hist = histograms(grid, zhat, groups)
    if smooth is None:
        cv = choose_smoothing(grid, zhat, groups, half, iters=min(iters, 200))
        rep = reproducible_smoothing(grid, zhat, groups, half, cv["smooth"], min(iters, 200), min_barrier,
                                     min_population)
        cv.update(cross_validated=cv["smooth"], smooth=rep["smooth"], structure=rep["trials"])
        smooth = cv["smooth"]
    else:
        cv = dict(smooth=float(smooth), trials=[])
    w = deconvolve(hist, groups, smooth, iters)
    G = free_energy(w)
    # the measurements' own density (no deconvolution), the same smoothing: what one reads without the noise model
    obs = _blur(hist.sum(0), max(smooth, 0.5))
    obs = obs / max(obs.sum(), 1e-300)
    G_obs = free_energy(obs)
    pb = persistence_basins(G, min_barrier)
    labels = pb["labels"]
    # bootstrap over micrographs (warm starts) and the two halves fitted separately
    um, inv = np.unique(mic, return_inverse=True)
    G_boot, w_boot = [], []
    for b in range(int(n_boot)):
        cnt = np.bincount(rng.integers(0, len(um), len(um)), minlength=len(um)).astype(np.float64)
        # each replica from the flat start, as the full fit: a warm start from w would hand it w's own artefacts
        wb = deconvolve(histograms(grid, zhat, groups, cnt[inv]), groups, smooth, iters)
        w_boot.append(wb)
        G_boot.append(free_energy(wb))
    G_boot = np.asarray(G_boot) if G_boot else None
    w_boot = np.asarray(w_boot) if w_boot else None
    if zh is not None:
        zh = np.asarray(zh, np.float64).reshape(n, d)
        vh = np.zeros((n, d)) if zh_var is None or not deconvolve_noise else np.asarray(zh_var, np.float64).reshape(n, d)
        gh = noise_groups(vh, grid)
        w_half = [deconvolve(histograms(grid, zh, gh, (half == h).astype(np.float64)), gh, smooth, iters)
                  for h in (0, 1)]
    else:
        w_half = [deconvolve(histograms(grid, zhat, groups, (half == h).astype(np.float64)), groups, smooth, iters)
                  for h in (0, 1)]
    labels = significant_basins(w, G, labels, G_boot, w_boot, min_barrier, min_population, log=log,
                                G_half=[free_energy(wh) for wh in w_half])
    nb = int(labels.max()) + 1 if (labels >= 0).any() else 0
    if nb:
        # the states' final boundaries by the same flooding every replica's are found with (a saddle point itself
        # belongs to one side; persistence and flooding could put it on different sides)
        labels = seeded_basins(G, basin_stats(w, G, labels, nb)["argmin"])
    out = dict(grid=grid, w=w, G=G, G_obs=G_obs, labels=labels, smooth=cv, groups=groups, n=int(n), d=int(d),
               G_boot=G_boot, w_boot=w_boot, w_half=w_half, deconvolved=bool(var is not None and deconvolve_noise),
               min_barrier=float(min_barrier), min_population=float(min_population))
    out.update(describe(grid, w, G, labels, G_boot, w_boot, w_half, G_obs, min_barrier, min_population))
    if sensitivity_check:
        out["sensitivity"] = sensitivity(grid, hist, groups, iters, w, G, labels, out["saddles"], out["basins"], smooth,
                                         min_barrier, min_population)
    out["seconds"] = round(time.time() - t0, 1)
    log(f"[pathway] landscape: {d}D grid {'x'.join(map(str, grid.n))}, smoothing {smooth:g} grid points, {nb} "
        f"basin{'s' if nb != 1 else ''} ({out['seconds']:.0f} s)")
    return out


def _err(boot, h1, h2) -> float | None:
    """The larger of the bootstrap sd and half the difference between the halves (NaN entries left out)."""
    b = np.asarray([] if boot is None else boot, float)
    b = b[np.isfinite(b)]
    sd = float(np.std(b)) if len(b) > 1 else 0.0
    hv = [x for x in (h1, h2) if x is not None and np.isfinite(x)]
    return max(sd, 0.5 * abs(hv[0] - hv[1])) if len(hv) == 2 else (sd if len(b) > 1 else None)


def _replica(w_r: np.ndarray, seeds, nb: int) -> dict:
    """A bootstrap replica's or half set's own basins: flooded from the full fit's minima on its own G, so its
    boundaries (saddles) are where ITS landscape puts them. pop / gmin per basin, saddles {(a, b): (G, flat)}."""
    G_r = free_energy(w_r)
    lab = seeded_basins(G_r, seeds)
    st = basin_stats(w_r, G_r, lab, nb)
    return dict(G=G_r, labels=lab, pop=st["pop"], gmin=st["gmin"], saddles=basin_saddles(G_r, lab))


def _found(w_r, pts, seeds_pts, min_barrier, min_population, tol) -> bool:
    """Whether a replica's own basin analysis (persistence and the barrier / population floor, no error test) finds as
    many basins as the full fit, each within tol grid points of one of the full fit's minima."""
    mins = _minima(w_r, min_barrier, min_population)
    if len(mins) != len(seeds_pts):
        return False
    if not mins:
        return True
    d = np.sqrt(((seeds_pts[:, None, :] - pts[mins][None, :, :]) ** 2).sum(2))
    return bool((d.min(1) <= tol).all() and (d.min(0) <= tol).all())


def describe(grid: Grid, w, G, labels, G_boot, w_boot, w_half, G_obs=None, min_barrier: float = 0.5,
             min_population: float = 0.02) -> dict:
    """Basins (population, Delta G with errors, minimum and centre), saddles, the spanning tree, the order along it and
    the minimum free-energy path through it.

    Errors: every bootstrap replica and each half set gets its OWN basins (`_replica`: flooded from the full fit's
    minima on its own landscape), so where a replica puts the boundary between two states counts in the populations'
    and barriers' errors. Reading the replicas with the full fit's labels holds the boundary fixed
    and leaves that out: on a mitoribosome (two states on a flat ridge) 0.14 % against 1.4 % with the
    replicas' own boundaries. An error is the larger of the bootstrap sd and half the difference between the halves."""
    nb = int(labels.max()) + 1 if (labels >= 0).any() else 0
    st = basin_stats(w, G, labels, nb)
    lab = labels.ravel()
    pts = grid.points()
    seeds = [int(x) for x in st["argmin"]] if nb else []
    reps_b = [_replica(wb, seeds, nb) for wb in (w_boot if w_boot is not None else [])] if nb else []
    reps_h = [_replica(wh, seeds, nb) for wh in w_half] if nb else []
    ref = int(np.argmax(st["pop"])) if nb else 0
    basins = []
    for k in range(nb):
        m = lab == k
        ww = w.ravel()[m]
        core = m & (G.ravel() <= st["gmin"][k] + 1.0)
        centre = (pts[core] * w.ravel()[core, None]).sum(0) / max(w.ravel()[core].sum(), 1e-300)
        dg = -math.log(max(st["pop"][k], 1e-300) / max(st["pop"][ref], 1e-300))

        def dg_of(r):
            return -math.log(max(r["pop"][k], 1e-300) / max(r["pop"][ref], 1e-300))
        dg_h = [dg_of(r) for r in reps_h]
        dg_b = np.array([dg_of(r) for r in reps_b]) if reps_b else None
        pop_b = np.array([r["pop"][k] for r in reps_b]) if reps_b else None
        ph = [float(r["pop"][k]) for r in reps_h]
        basins.append(dict(
            index=k, population=float(st["pop"][k]),
            population_err=_err(pop_b, *ph) if len(ph) == 2 else _err(pop_b, None, None),
            population_halves=ph, population_boot_range=None if pop_b is None else
            [float(pop_b.min()), float(pop_b.max())],
            dG_kT=float(dg), dG_err_kT=_err(dg_b, *dg_h) if len(dg_h) == 2 else _err(dg_b, None, None),
            dG_halves_kT=dg_h,
            G_min_kT=float(st["gmin"][k]), minimum=[float(x) for x in pts[st["argmin"][k]]],
            centre=[float(x) for x in centre], grid_points=int(m.sum()), mass_sum=float(ww.sum())))
    sad = basin_saddles(G, labels)
    saddles = []
    for (a, b), (g, p) in sorted(sad.items()):
        def rd(r):
            v = r["saddles"].get((a, b))
            if v is None:
                return np.nan, np.nan, np.nan, np.full(grid.d, np.nan)
            return v[0], v[0] - r["gmin"][a], v[0] - r["gmin"][b], pts[v[1]]
        rb = [rd(r) for r in reps_b]
        rh = [rd(r) for r in reps_h]
        col = lambda rows, i: np.array([x[i] for x in rows], float) if rows else None     # noqa: E731
        hv = lambda i: [float(x[i]) for x in rh] if len(rh) == 2 else [None, None]          # noqa: E731
        pb = np.array([x[3] for x in rb], float) if rb else None
        ph_ = [np.asarray(x[3], float) for x in rh]
        pt_sd = None
        if pb is not None and np.isfinite(pb).all(1).sum() > 1:
            pt_sd = [float(v) for v in np.nanstd(pb, 0)]
        if len(ph_) == 2 and all(np.isfinite(x).all() for x in ph_):
            dh = 0.5 * np.abs(ph_[0] - ph_[1])
            pt_sd = [float(max(u, v)) for u, v in zip(pt_sd or [0.0] * grid.d, dh)]
        saddles.append(dict(a=a, b=b, G_kT=float(g), G_err_kT=_err(col(rb, 0), *hv(0)),
                            point=[float(x) for x in pts[p]], point_err=pt_sd, flat=int(p),
                            point_halves=[[float(v) for v in x] for x in ph_],
                            barrier_from_a_kT=float(g - st["gmin"][a]), barrier_from_a_err_kT=_err(col(rb, 1), *hv(1)),
                            barrier_from_b_kT=float(g - st["gmin"][b]), barrier_from_b_err_kT=_err(col(rb, 2), *hv(2)),
                            barrier_from_a_halves_kT=hv(1), barrier_from_b_halves_kT=hv(2)))
    tree = spanning_tree(nb, sad)
    order = chain_order(nb, tree)
    main = order if order is not None else (longest_chain(nb, tree) if nb else [])
    path_pts, frames = [], []
    for i, k in enumerate(main):
        if i == 0:
            frames.append(dict(kind="state", state=k, point=basins[k]["centre"]))
            continue
        a = main[i - 1]
        seg = mfep(G, st["argmin"][a], st["argmin"][k], grid)
        gseg = G.ravel()[seg]
        sp = seg[int(np.argmax(gseg))]
        path_pts += [pts[q].tolist() for q in (seg if not path_pts else seg[1:])]
        frames.append(dict(kind="saddle", between=[a, k], point=[float(x) for x in pts[sp]], G_kT=float(G.ravel()[sp])))
        frames.append(dict(kind="state", state=k, point=basins[k]["centre"]))
    if nb == 1:
        path_pts = [basins[0]["centre"]]
    obs_bar = None
    if G_obs is not None and nb >= 2:
        # the same states on the measurements' own density (no deconvolution), its own saddles: how much the noise
        # flattened them
        obs_bar = []
        lo = seeded_basins(G_obs, seeds)
        so = basin_stats(np.exp(-G_obs), G_obs, lo, nb)
        for (a, b), (g, _p) in sorted(basin_saddles(G_obs, lo).items()):
            obs_bar.append(dict(a=a, b=b, barrier_from_a_kT=float(g - so["gmin"][a]),
                                barrier_from_b_kT=float(g - so["gmin"][b])))
    tol = max(2.0, 0.06 * max(grid.n))
    gi = np.array(np.unravel_index(np.arange(int(np.prod(grid.n))), tuple(grid.n))).T
    sp_ = gi[seeds] if nb else np.zeros((0, grid.d))
    found_b = [_found(wb, gi, sp_, min_barrier, min_population, tol) for wb in (w_boot if w_boot is not None else [])]
    found_h = [_found(wh, gi, sp_, min_barrier, min_population, tol) for wh in w_half]
    unc = dict(method="replica_basins", bootstrap=len(reps_b), bootstrap_found=int(sum(found_b)),
               halves_found=[bool(x) for x in found_h],
               note="Each bootstrap replica (micrographs resampled) and each half set fitted alone gets its own basins: "
                    "the boundary between two states is re-found in each, so its uncertainty is in the errors. "
                    "bootstrap_found: replicas whose own analysis finds the same states (as many, minima in place).")
    return dict(basins=basins, saddles=saddles, tree=[dict(a=a, b=b, G_kT=float(g)) for a, b, g, _ in tree],
                order=order, main_route=main, frames=frames, path=path_pts, reference_state=ref,
                observed_barriers=obs_bar, uncertainty=unc)


def sensitivity(grid: Grid, hist, groups, iters: int, w, G, labels, saddles: list, basins: list, smooth: float,
                min_barrier: float, min_population: float) -> dict:
    """How the states depend on the job's own choices, measured on the full fit: the number of states at other
    barrier floors (min_barrier, no error test); the states and their populations at other smoothing widths (the
    boundaries flooded from the job's minima); and, per saddle, the populations if the boundary lay anywhere within
    0.25 / 0.5 kT of the saddle's free energy (the region `ambiguous_region`: on a flat ridge it is wide)."""
    nb = len(basins)
    seeds = [int(grid.index(np.asarray(b["minimum"])[None])[0]) for b in basins]
    mb = [dict(min_barrier_kt=float(x), states=len(_minima(w, x, min_population)))
          for x in sorted({0.25, 0.5, 0.75, 1.0, float(min_barrier)})]
    sm = []
    for x in sorted(set(SMOOTH_CANDIDATES) | {float(smooth)}):
        ws = w if abs(x - smooth) < 1e-9 else deconvolve(hist, groups, x, iters)
        gs = free_energy(ws)
        row = dict(smooth=float(x), states=len(_minima(ws, min_barrier, min_population)))
        if nb:
            pops = basin_stats(ws, gs, seeded_basins(gs, seeds), nb)["pop"]
            row["populations"] = [round(float(v), 4) for v in pops]
        sm.append(row)
    bd = []
    pop = [b["population"] for b in basins]
    wf, lf = w.ravel(), labels.ravel()
    for sd in saddles:
        a, b = sd["a"], sd["b"]
        for within in (0.25, 0.5):
            reg = ambiguous_region(G, labels, a, b, sd["flat"], within)
            ma = float(wf[reg][lf[reg] == a].sum())
            mbb = float(wf[reg][lf[reg] == b].sum())
            pts = grid.coord(reg)
            bd.append(dict(a=a, b=b, within_kT=within, points=int(len(reg)),
                           population_a=[round(pop[a] - ma, 4), round(pop[a] + mbb, 4)],
                           population_b=[round(pop[b] - mbb, 4), round(pop[b] + ma, 4)],
                           span=[[round(float(v), 3) for v in pts.min(0)], [round(float(v), 3) for v in pts.max(0)]]))
    return dict(min_barrier=mb, smoothing=sm, boundary=bd)


def assign(zhat: np.ndarray, var: np.ndarray, grid: Grid, w: np.ndarray, labels: np.ndarray, nb: int,
           chunk: int = 4096) -> np.ndarray:
    """Each particle's probability of each basin, (n, nb): the posterior over grid points given its measurement and
    noise (prior = the deconvolved density), summed per basin. Unassigned grid points (above the cap) count to none."""
    zhat = np.atleast_2d(zhat)
    n, d = zhat.shape
    var = np.maximum(np.atleast_2d(var).reshape(n, d), 1e-8)
    pts = grid.points()
    lw = np.log(np.maximum(w.ravel(), 1e-300))
    lab = labels.ravel()
    on = lw > -690
    pts, lw, lab = pts[on], lw[on], lab[on]
    onehot = np.zeros((len(lab), nb + 1))
    onehot[np.arange(len(lab)), np.where(lab >= 0, lab, nb)] = 1.0
    out = np.zeros((n, nb))
    # a measurement's noise below the grid's spacing is widened to it (the grid cannot place it more finely)
    var = np.maximum(var, (np.asarray(grid.step) ** 2)[None] / 4)
    for i in range(0, n, chunk):
        z, v = zhat[i:i + chunk], var[i:i + chunk]
        q = -0.5 * (((z[:, None, :] - pts[None]) ** 2) / v[:, None, :]).sum(2) + lw[None]
        q -= q.max(1, keepdims=True)
        e = np.exp(q)
        e /= e.sum(1, keepdims=True)
        out[i:i + chunk] = (e @ onehot)[:, :nb]
    return out


def direction(main: list, basins: list, anchor_state: int = 0, chain_presence: dict | None = None,
              anchor_chain: str = "", anchor_chain_end: str = "first") -> dict:
    """The order of the states along the main route and, only from the user's anchors, its direction. main: basin
    indices along the route; anchor_state: a state number (1-based, as the states table) the user says comes first;
    chain_presence: {chain: [present in state k (bool) per basin index]}; anchor_chain + anchor_chain_end: the end state
    holding that chain's density is the first / last. Returns {route (state numbers, either way round), directed,
    first, reason}."""
    nums = [b["number"] if "number" in b else b["index"] + 1 for b in basins]
    route = [nums[k] for k in main]
    out = dict(route=route, directed=False, first=None, reason="no anchor: the order of the states along the route is "
               "known, its direction is not (an equilibrium ensemble has no arrow of time)")
    if len(route) < 2:
        out["reason"] = "one state: no order"
        return out
    if anchor_state:
        if anchor_state not in route:
            out["reason"] = f"state {anchor_state} is not on the route"
            return out
        if anchor_state not in (route[0], route[-1]):
            out["reason"] = (f"state {anchor_state} lies inside the route, not at an end: it cannot be first, so the "
                             f"anchor does not fix a direction")
            return out
        r = route if route[0] == anchor_state else route[::-1]
        return dict(route=r, directed=True, first=anchor_state,
                    reason=f"direction from the user's anchor: state {anchor_state} comes first")
    if anchor_chain and chain_presence:
        pres = chain_presence.get(anchor_chain)
        if pres is None:
            out["reason"] = f"chain {anchor_chain} was not measured in the states' maps"
            return out
        ends = [main[0], main[-1]]
        raw = [pres[k] if k < len(pres) else None for k in ends]
        if any(v is None for v in raw):         # a state whose density could not be measured marks no end
            out["reason"] = (f"chain {anchor_chain}'s density was not measured in "
                             f"{'both end states' if all(v is None for v in raw) else 'one end state'}: "
                             f"it does not mark one end")
            return out
        has = [bool(v) for v in raw]
        if has[0] == has[1]:
            out["reason"] = (f"chain {anchor_chain}'s density is {'present' if has[0] else 'absent'} in both end states: "
                             f"it does not mark one end")
            return out
        with_ = route[0] if has[0] else route[-1]
        first = with_ if anchor_chain_end == "first" else (route[-1] if with_ == route[0] else route[0])
        r = route if route[0] == first else route[::-1]
        return dict(route=r, directed=True, first=first,
                    reason=f"direction from the user's anchor: the end state with chain {anchor_chain}'s density "
                           f"(state {with_}) comes {anchor_chain_end}")
    return out


# ================================================================================================ structure
RADII = dict(C=1.70, N=1.55, O=1.52, S=1.80, P=1.80, SE=1.90, MG=1.73, ZN=1.39, K=2.75, NA=2.27, CA=2.31, FE=1.47)
PROBE_A = 1.4
DOTS = 48                       # dot-surface points per atom (Shrake & Rupley)
CONTACT_A = 4.0                 # older jobs' extras: residues of two chains closer than this (heavy atoms, A) are in contact
ANM_CUTOFF_A = 15.0             # ... elastic-network springs between C-alpha / P atoms closer than this (A)


def _sphere_points(n: int = DOTS) -> np.ndarray:
    k = np.arange(n) + 0.5
    phi = np.pi * (1 + 5 ** 0.5) * k
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def heavy(m) -> np.ndarray:
    return ~np.isin(np.char.upper(np.asarray(m.element).astype(str)), ("H", "D"))


def _res_ids(m, keep):
    ch = np.asarray(m.chain).astype(str)[keep]
    return ch, np.char.add(np.char.add(ch, ":"), np.asarray(m.resseq).astype(str)[keep])


def chain_contacts(m, cutoff_a: float = 4.0) -> dict:
    """Residue pairs of different chains with heavy atoms closer than cutoff_a: {"A|B": {(residue of A, residue of B)}}."""
    from scipy.spatial import cKDTree
    keep = np.flatnonzero(heavy(m))
    xyz = np.asarray(m.xyz, np.float64)[keep]
    ch, rid = _res_ids(m, keep)
    pairs = cKDTree(xyz).query_pairs(cutoff_a, output_type="ndarray")
    out: dict = {}
    if not len(pairs):
        return out
    a, b = pairs[:, 0], pairs[:, 1]
    inter = ch[a] != ch[b]
    a, b = a[inter], b[inter]
    sw = ch[a] > ch[b]
    a, b = np.where(sw, b, a), np.where(sw, a, b)
    key = np.char.add(np.char.add(ch[a], "|"), ch[b])
    for k in np.unique(key):
        m_ = key == k
        out[str(k)] = set(zip(rid[a[m_]].tolist(), rid[b[m_]].tolist()))
    return out


def buried_area(m, near_a: float = 8.0, max_atoms: int = 400000) -> dict:
    """Buried surface area per chain pair (A^2, both sides summed): the solvent-accessible area (Shrake & Rupley 1973
    dot surface, probe 1.4 A, heavy atoms) of each chain alone that another chain covers, over the atoms within near_a
    of another chain (only those can be buried). A dot exposed in its own chain and inside an atom of another chain
    counts to the pair of that chain."""
    from scipy.spatial import cKDTree
    keep = np.flatnonzero(heavy(m))
    if len(keep) > max_atoms:
        return {}
    xyz = np.asarray(m.xyz, np.float64)[keep]
    ch = np.asarray(m.chain).astype(str)[keep]
    el = np.char.upper(np.asarray(m.element).astype(str)[keep])
    rad = np.array([RADII.get(e, 1.8) for e in el]) + PROBE_A
    names = sorted(set(ch.tolist()))
    cid = {c: k for k, c in enumerate(names)}
    ci = np.array([cid[c] for c in ch])
    tree = cKDTree(xyz)
    nb = tree.query(xyz, k=24, distance_upper_bound=near_a)[1]
    ok = nb < len(xyz)
    other = ((ci[np.where(ok, nb, 0)] != ci[:, None]) & ok).any(1)
    at = np.flatnonzero(other)
    out: dict = {}
    if not len(at):
        return out
    sph = _sphere_points()
    acc = np.zeros((len(names), len(names)))
    for s0 in range(0, len(at), 3000):
        a_ = at[s0:s0 + 3000]
        P = (xyz[a_, None, :] + rad[a_, None, None] * sph[None]).reshape(-1, 3)
        own = np.repeat(a_, len(sph))
        d, j = tree.query(P, k=12, distance_upper_bound=float(rad.max()))
        valid = j < len(xyz)
        jj = np.where(valid, j, 0)
        inside = valid & (d < rad[jj] - 1e-6) & (jj != own[:, None])
        same = inside & (ci[jj] == ci[own][:, None])
        diff = inside & ~same
        covered = ~same.any(1) & diff.any(1)
        if not covered.any():
            continue
        first = np.argmax(diff, axis=1)
        partner = ci[jj[np.arange(len(P)), first]]
        w = (4 * np.pi * rad[own] ** 2 / len(sph))
        np.add.at(acc, (ci[own][covered], partner[covered]), w[covered])
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v = acc[i, j] + acc[j, i]
            if v > 0:
                out[f"{names[i]}|{names[j]}"] = round(float(v), 1)
    return out


def network_nodes(m) -> np.ndarray:
    """Indices of the elastic network's nodes: C-alpha (protein) and P (nucleic acid) atoms."""
    nm = np.asarray(m.name).astype(str)
    return np.flatnonzero(np.isin(nm, ("CA", "P")) & heavy(m))


def anm_strain(ref_xyz: np.ndarray, xyz: np.ndarray, chains: np.ndarray, cutoff_a: float = 15.0) -> dict:
    """Elastic-network (ANM, Atilgan et al. 2001) strain energy of a structure relative to a reference: unit springs
    between nodes closer than cutoff_a in the reference, E = 1/2 sum (d - d0)^2 in A^2 (structural, spring constant 1:
    not a free energy). Per chain: each spring's energy shared by its two nodes' chains."""
    from scipy.spatial import cKDTree
    pairs = cKDTree(ref_xyz).query_pairs(cutoff_a, output_type="ndarray")
    if not len(pairs):
        return dict(total=0.0, per_chain={}, springs=0)
    i, j = pairs[:, 0], pairs[:, 1]
    e = 0.5 * (np.linalg.norm(xyz[i] - xyz[j], axis=1) - np.linalg.norm(ref_xyz[i] - ref_xyz[j], axis=1)) ** 2
    names, inv = np.unique(np.asarray(chains).astype(str), return_inverse=True)
    per = np.bincount(inv[i], 0.5 * e, len(names)) + np.bincount(inv[j], 0.5 * e, len(names))
    return dict(total=round(float(e.sum()), 2), springs=int(len(e)),
                per_chain={str(c): round(float(v), 2) for c, v in zip(names, per)})


def clashes(m, overlap_a: float = 1.0) -> int:
    """Heavy-atom pairs of different, non-consecutive residues closer than the sum of their radii (RADII, no probe)
    less overlap_a: a count. Without hydrogens 1.0 A of overlap leaves hydrogen bonds (N-O 2.9 A) out; MolProbity's
    all-atom clashscore counts hydrogens too, so the two are not comparable."""
    from scipy.spatial import cKDTree
    keep = np.flatnonzero(heavy(m))
    xyz = np.asarray(m.xyz, np.float64)[keep]
    el = np.char.upper(np.asarray(m.element).astype(str)[keep])
    rad = np.array([RADII.get(e, 1.8) for e in el])
    ch = np.asarray(m.chain).astype(str)[keep]
    num = np.array([int("".join(c for c in str(r) if c.isdigit() or c == "-") or 0) for r in np.asarray(m.resseq)[keep]])
    pairs = cKDTree(xyz).query_pairs(max(2 * float(rad.max()) - overlap_a, 0.1), output_type="ndarray")
    if not len(pairs):
        return 0
    i, j = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    near = (ch[i] == ch[j]) & (np.abs(num[i] - num[j]) <= 1)
    return int(((d < rad[i] + rad[j] - overlap_a) & ~near).sum())


def chain_zones(m, shape, apix: float, origin, radius_a: float = 3.0) -> dict:
    """Per chain the voxels (flat indices into a map of `shape`, z y x) within radius_a of its heavy atoms and nearer
    to them than to any other chain's: each atom visits the voxels of its own small cube (no grid-wide search; a
    ribosome in a 400^3 map in seconds)."""
    keep = np.flatnonzero(heavy(m))
    xyz = (np.asarray(m.xyz, np.float64)[keep] - np.asarray(origin, np.float64)[None]) / float(apix)   # voxel x, y, z
    ch = np.asarray(m.chain).astype(str)[keep]
    names, ci = np.unique(ch, return_inverse=True)
    shape = tuple(int(x) for x in shape)
    nz, ny, nx = shape
    r = float(radius_a) / float(apix)
    h = int(math.ceil(r))
    best_d = np.full(int(np.prod(shape)), np.inf, np.float32)
    best_c = np.full(int(np.prod(shape)), -1, np.int32)
    base = np.floor(xyz).astype(np.int64)
    rng_ = range(-h, h + 2)
    for ox in rng_:
        for oy in rng_:
            for oz in rng_:
                v = base + np.array([ox, oy, oz])
                d = np.sqrt(((v - xyz) ** 2).sum(1))
                ok = (d <= r) & (v[:, 0] >= 0) & (v[:, 0] < nx) & (v[:, 1] >= 0) & (v[:, 1] < ny) & (v[:, 2] >= 0) \
                    & (v[:, 2] < nz)
                if not ok.any():
                    continue
                f = (v[ok, 2] * ny + v[ok, 1]) * nx + v[ok, 0]
                dd, cc = d[ok].astype(np.float32), ci[ok]
                o = np.argsort(-dd, kind="stable")            # nearest last: fancy assignment keeps the last
                f, dd, cc = f[o], dd[o], cc[o]
                upd = dd < best_d[f]
                best_d[f[upd]] = dd[upd]
                best_c[f[upd]] = cc[upd]
    vox = np.flatnonzero(best_c >= 0)
    lab = best_c[vox]
    return {str(names[k]): vox[lab == k] for k in range(len(names)) if (lab == k).any()}


def chain_density(maps: list, zones: dict, ref: np.ndarray, min_voxels: int = 8) -> dict:
    """Per chain: the mean density in its zone in each map relative to the reference map (the latent model's mean),
    each map's ratios divided by their median over chains (so a map's overall scale does not count): {chain: [ratio
    per map]}. A ratio near 1: the chain's density is there as in the mean; near 0: absent. (Older jobs;
    new jobs measure presence on the states' own reconstructions: `core_occupancy`.)"""
    refm = {c: float(ref.ravel()[z].mean()) for c, z in zones.items() if len(z) >= min_voxels}
    refm = {c: v for c, v in refm.items() if v > 1e-12}
    out = {c: [] for c in refm}
    for v in maps:
        flat = np.asarray(v).ravel()
        r = {c: float(flat[zones[c]].mean()) / refm[c] for c in refm}
        med = float(np.median(list(r.values()))) if r else 1.0
        med = med if abs(med) > 1e-12 else 1.0
        for c in refm:
            out[c].append(r[c] / med)
    return out


def chain_names(path: str) -> dict:
    """Chain (auth_asym_id) -> its entity's description, from an mmCIF file (modelval.entity_names)."""
    from .modelval import entity_names
    return entity_names(path)


def frame_centre(shape, apix: float) -> np.ndarray:
    """The box centre (A, x y z) of a map of `shape` (z y x) at apix: voxel n // 2 along each axis."""
    return (np.asarray(shape, np.int64)[::-1] // 2) * float(apix)


PRESENT_LEVEL = 0.25            # a chain is "weak in every state" when its level never reaches this share of the typical chain's


def core_occupancy(models: list, maps: list, frame_shape, frame_apix: float, names: dict,
                   threshold: float = 0.5, min_voxels: int = 8) -> dict:
    """Which chains' density each state's own reconstruction holds. models[k]: state k's fitted model (A in the latent
    maps' frame, origin 0) or None; maps[k]: (volume, apix) of state k's core reconstruction (in the models' hand) or
    None (or a function returning it). The maps share the particle box's centre with the latent frame, so each model is moved by the difference of
    the box centres. Per state and chain: the mean density in the chain's zone of THAT state's model (it moves with
    the chain: a chain that only moves does not lose density), divided by the median over chains (level: 1 = a
    typical chain of that map). Per chain, relative = level / the chain's highest level over the states; present =
    relative >= threshold and level >= PRESENT_LEVEL. {chain: {name, level: [..], relative: [..], present: [..]}};
    states without a map: None entries."""
    nb = len(maps)
    lev = {}
    for k in range(nb):
        if maps[k] is None or models[k] is None:
            continue
        v, ap = maps[k]() if callable(maps[k]) else maps[k]       # (a loader: one large map in memory at a time)
        v = np.asarray(v, np.float32)
        m = models[k]
        from dataclasses import replace
        shift = frame_centre(v.shape, ap) - frame_centre(frame_shape, frame_apix)
        mk = replace(m, xyz=np.asarray(m.xyz, np.float64) + shift[None])
        zones = chain_zones(mk, v.shape, ap, (0.0, 0.0, 0.0))
        flat = v.ravel()
        raw = {c: float(flat[z].mean()) for c, z in zones.items() if len(z) >= min_voxels}
        pos = [x for x in raw.values() if x > 0]
        med = float(np.median(pos)) if pos else 1.0
        for c, x in raw.items():
            lev.setdefault(c, [None] * nb)[k] = x / med if med > 0 else None
    out = {}
    for c, row in lev.items():
        vals = [x for x in row if x is not None]
        top = max(vals) if vals else None
        rel = [None if x is None or not top or top <= 0 else x / top for x in row]
        pres = [None if x is None else bool(r is not None and r >= threshold and x >= PRESENT_LEVEL)
                for x, r in zip(row, rel)]
        out[c] = dict(name=names.get(c, ""), level=[None if x is None else round(float(x), 3) for x in row],
                      relative=[None if x is None else round(float(x), 3) for x in rel], present=pres)
    return out


def density_coefficients(mean: np.ndarray, basis_scaled: list, zones: dict, min_voxels: int = 8) -> dict:
    """A linear latent model's map at z is mean + sum_k z_k basis_k: each chain zone's mean density is then exactly
    linear in z, m_c(z) = m_c0 + sum_k z_k m_ck. {chain: [m_c0, m_c1, ...]} for zones of at least min_voxels; chains
    whose zone is not above the solvent in the mean map (m_c0 <= 5 % of the median) are left out."""
    fm = np.asarray(mean).ravel()
    fb = [np.asarray(b).ravel() for b in basis_scaled]
    co = {c: [float(fm[z].mean())] + [float(b[z].mean()) for b in fb] for c, z in zones.items() if len(z) >= min_voxels}
    pos = [v[0] for v in co.values() if v[0] > 0]
    med = float(np.median(pos)) if pos else 0.0
    return {c: v for c, v in co.items() if v[0] > 0.05 * med}


def density_curves(coef: dict, Z: np.ndarray) -> dict:
    """The chains' density along points Z (m, d) from density_coefficients: per chain raw(z) divided by the median
    over chains of raw(z) at the same point - the level of core_occupancy, 1 = a typical chain of that map, 0 = the
    solvent (the map's overall scale does not count, and a chain that is partly there in the mean map is not blown up
    by its own small mean). {chain: array (m,)}; a negative value means the linear model's map is below the solvent in
    that chain's zone there - extrapolation past where the model is physical."""
    Z = np.atleast_2d(np.asarray(Z, np.float64))
    keys = list(coef)
    if not keys:
        return {}
    C = np.asarray([coef[c] for c in keys], np.float64)               # (n_chain, 1 + d)
    raw = C[:, :1] + C[:, 1:1 + Z.shape[1]] @ Z.T                      # (n_chain, m)
    med = np.median(raw, axis=0)
    med = np.where(np.abs(med) > 1e-12, med, 1.0)
    rel = raw / med[None]
    return {c: rel[i] for i, c in enumerate(keys)}


def compare_structures(ref, new, contact_a: float = 4.0, anm_cutoff_a: float = 15.0, bsa_ref: dict | None = None,
                       bsa_new: dict | None = None, con_ref: dict | None = None, con_new: dict | None = None) -> dict:
    """What changes from model ref to model new (same atoms in the same order): rms (A), elastic-network strain
    (springs of ref, total A^2 and the rms change of a spring's length), contacts between chains (residue pairs
    formed / broken, chain pairs whose contacts change) and buried interface area per chain pair (median |change|,
    total, the largest changes). Precomputed buried areas / contacts may be passed (each costs ~1 min on a ribosome)."""
    xr, xn = np.asarray(ref.xyz, np.float64), np.asarray(new.xyz, np.float64)
    out = dict(rms_a=round(float(np.sqrt(((xr - xn) ** 2).sum(1).mean())), 3))
    nodes = network_nodes(ref)
    st = anm_strain(xr[nodes], xn[nodes], np.asarray(ref.chain).astype(str)[nodes], anm_cutoff_a)
    out["strain_total_a2"] = st["total"]
    out["springs"] = st["springs"]
    out["spring_rms_a"] = round(float(np.sqrt(2 * st["total"] / st["springs"])), 3) if st["springs"] else 0.0
    out["strain_top_chains"] = sorted(st["per_chain"].items(), key=lambda x: -x[1])[:10]
    cr = con_ref if con_ref is not None else chain_contacts(ref, contact_a)
    cn = con_new if con_new is not None else chain_contacts(new, contact_a)
    formed = broken = pairs = 0
    top = []
    for k in sorted(set(cr) | set(cn)):
        a, b = cr.get(k, set()), cn.get(k, set())
        if a ^ b:
            pairs += 1
            formed += len(b - a)
            broken += len(a - b)
            top.append(dict(pair=k, before=len(a), after=len(b), formed=len(b - a), broken=len(a - b)))
    top.sort(key=lambda x: -(x["formed"] + x["broken"]))
    out.update(contact_pairs_total=int(sum(len(v) for v in cr.values())), residue_pairs_formed=int(formed),
               residue_pairs_broken=int(broken), chain_pairs_changed=int(pairs), contacts_top=top[:15])
    br = bsa_ref if bsa_ref is not None else buried_area(ref)
    bn = bsa_new if bsa_new is not None else buried_area(new)
    if br or bn:
        keys = set(br) | set(bn)
        dlt = {k: bn.get(k, 0.0) - br.get(k, 0.0) for k in keys}
        out.update(buried_total_before_a2=round(float(sum(br.values())), 1), buried_total_after_a2=round(float(sum(bn.values())), 1),
                   buried_median_abs_change_a2=round(float(np.median(np.abs(list(dlt.values())))), 1) if dlt else 0.0,
                   buried_top=[dict(pair=k, before=round(br.get(k, 0.0), 1), after=round(bn.get(k, 0.0), 1),
                                    change_a2=round(v, 1)) for k, v in sorted(dlt.items(), key=lambda x: -abs(x[1]))[:15]])
    return out


def named_bodies(labels: np.ndarray, res: dict, names: dict, bodies: list | None = None, min_share: float = 0.1) -> dict:
    """The rigid bodies as named chains: per body every chain with residues in it (count, the share of that chain in
    this body), largest first; chains split between bodies (>= min_share of their residues in two or more)."""
    ch = np.asarray(res["chain"]).astype(str)
    out = []
    ids = [int(k) for k in sorted(set(np.asarray(labels).tolist())) if k >= 0]
    by = {b["domain"]: b for b in (bodies or [])}
    for k in ids:
        sel = labels == k
        cs, cnt = np.unique(ch[sel], return_counts=True)
        rows = []
        for c, n in sorted(zip(cs.tolist(), cnt.tolist()), key=lambda x: -x[1]):
            rows.append(dict(chain=c, name=names.get(c, ""), residues=int(n), share=round(n / max(int((ch == c).sum()), 1), 3)))
        b = by.get(k + 1, {})
        out.append(dict(body=k + 1, residues=int(sel.sum()), chains=rows, angle_deg=b.get("angle_deg"),
                        relative_to=b.get("relative_to")))
    split = []
    for c in dict.fromkeys(ch.tolist()):
        m = ch == c
        lab = np.asarray(labels)[m]
        lab = lab[lab >= 0]
        if not len(lab):
            continue
        sh = np.bincount(lab) / len(lab)
        if (sh >= min_share).sum() >= 2:
            split.append(dict(chain=c, name=names.get(c, ""),
                              shares={str(int(i) + 1): round(float(x), 3) for i, x in enumerate(sh) if x >= min_share}))
    return dict(bodies=out, split_chains=split)


def chain_motions_in_bodies(traj: np.ndarray, res: dict, labels: np.ndarray, names: dict, fa: int, fb: int) -> list:
    """Each chain's motion between frames fa and fb RELATIVE TO ITS OWN BODY (the body holding most of its residues,
    superposed first): what a chain does beyond the body it moves with. Measured against the largest
    chain instead, which itself spans two bodies on a ribosome, every small-subunit chain reads the
    body's own turn."""
    from . import modelmorph as mm
    ch = np.asarray(res["chain"]).astype(str)
    labels = np.asarray(labels)
    out = []
    for c in dict.fromkeys(ch.tolist()):
        sel = np.flatnonzero(ch == c)
        lab = labels[sel]
        lab = lab[lab >= 0]
        if len(sel) < 3 or not len(lab):
            continue
        body = int(np.bincount(lab).argmax())
        B = np.flatnonzero(labels == body)
        if len(B) < 3:
            continue
        m = mm.relative_motion(traj[fa][B], traj[fb][B], traj[fa][sel], traj[fb][sel])
        out.append(dict(chain=c, name=names.get(c, ""), body=body + 1, residues=int(len(sel)),
                        share_in_body=round(float((labels[sel] == body).mean()), 3),
                        angle_deg=round(float(m["angle_deg"]), 2), translation_a=round(float(m["translation_a"]), 2),
                        rms_after_fit_a=round(float(m["rms_after_fit_a"]), 2)))
    out.sort(key=lambda x: -x["angle_deg"])
    return out


def route_motion(ana: dict, labels_frames: list, x_frames: list, g_frames: list, kinds: list) -> dict:
    """Per frame of the route: each body's turn and shift relative to body 1 from the first frame, its residues' mean
    and 90th-percentile displacement, and all residues' median / 90th percentile / largest displacement - the motion
    against the route's position, for the route figure (no refit needed to draw it)."""
    disp = np.asarray(ana["disp0"], np.float64)                        # (F, R) from frame 0
    lab = np.asarray(ana["labels"])
    bodies = []
    for b in ana["bodies"]:
        k = b["domain"] - 1
        sel = lab == k
        rows = b["frames"]
        bodies.append(dict(body=b["domain"], residues=int(sel.sum()), relative_to=b["relative_to"],
                           angle_deg=[round(float(r["angle_deg"]), 3) for r in rows],
                           translation_a=[round(float(r["translation_a"]), 3) for r in rows],
                           disp_mean_a=[round(float(disp[f, sel].mean()), 3) if sel.any() else None for f in range(len(rows))],
                           disp_p90_a=[round(float(np.percentile(disp[f, sel], 90)), 3) if sel.any() else None
                                       for f in range(len(rows))]))
    return dict(frames=[dict(label=l_, kind=k_, x=round(float(x), 4), G_kT=None if g is None else round(float(g), 3))
                        for l_, x, g, k_ in zip(labels_frames, x_frames, g_frames, kinds)],
                bodies=bodies,
                residues=dict(disp_median_a=[round(float(np.median(r)), 3) for r in disp],
                              disp_p90_a=[round(float(np.percentile(r, 90)), 3) for r in disp],
                              disp_max_a=[round(float(r.max()), 3) for r in disp]),
                reference_frame=0)


def route_profile(L: dict, zhat: np.ndarray | None = None, max_points: int = 400) -> dict:
    """The free energy along the main route, for the route figure. 1D: the coordinate itself (every grid point); more
    dimensions: the arc length along the minimum free-energy path (L['path'], in the coordinates' units). Per point:
    the latent coordinates, G, its bootstrap sd, the measurements' own G (no deconvolution) and the state whose basin
    holds it (1-based; 0: none); the frames (states and saddles) at their positions on the same x, each saddle with its
    position's error (1D); the 1st-99th percentile range of the measured coordinates along x (`data_range`: outside
    it a linear model's maps are extrapolated)."""
    grid = L["grid"]
    G = np.asarray(L["G"], np.float64).ravel()
    lab = np.asarray(L["labels"]).ravel()
    G_obs = None if L.get("G_obs") is None else np.asarray(L["G_obs"], np.float64).ravel()
    G_sd = None if L.get("G_boot") is None else np.asarray(L["G_boot"], np.float64).std(0).ravel()
    if grid.d == 1:
        Z = grid.axes()[0][:, None]
        x = Z[:, 0]
        kind = "coordinate"
    else:
        P = np.asarray(L.get("path") or [], np.float64).reshape(-1, grid.d)
        if len(P) < 2:
            return {}
        Z = P
        x = np.concatenate([[0.0], np.cumsum(np.sqrt((np.diff(P, axis=0) ** 2).sum(1)))])
        kind = "arc_length"
    flat = grid.index(Z)
    if len(x) > max_points:
        keep = np.unique(np.linspace(0, len(x) - 1, max_points).round().astype(int))
        Z, x, flat = Z[keep], x[keep], flat[keep]

    def at(point):
        p = np.asarray(point, np.float64)
        return float(p[0]) if grid.d == 1 else float(x[int(np.argmin(((Z - p[None]) ** 2).sum(1)))])
    fr = []
    for f in L.get("frames") or []:
        row = dict(kind=f["kind"], x=round(at(f["point"]), 4), point=[round(float(v), 4) for v in f["point"]])
        if f["kind"] == "state":
            row["state"] = int(f["state"]) + 1
        else:
            a, b = f["between"]
            row["between"] = [int(a) + 1, int(b) + 1]
            sd_ = next((s_ for s_ in L.get("saddles") or [] if {s_["a"], s_["b"]} == {a, b}), None)
            if sd_ is not None and grid.d == 1 and sd_.get("point_err"):
                row["x_err"] = round(float(sd_["point_err"][0]), 4)
        fr.append(row)
    rng_ = None
    if zhat is not None and len(zhat):
        zz = np.atleast_2d(np.asarray(zhat, np.float64))
        if grid.d == 1:
            rng_ = [round(float(np.percentile(zz[:, 0], 1)), 4), round(float(np.percentile(zz[:, 0], 99)), 4)]
        else:
            # along the path: the stretch whose points lie inside every axis' 1-99 % range
            lo, hi = np.percentile(zz, 1, axis=0), np.percentile(zz, 99, axis=0)
            ins = ((Z >= lo[None]) & (Z <= hi[None])).all(1)
            if ins.any():
                rng_ = [round(float(x[ins].min()), 4), round(float(x[ins].max()), 4)]
    r4 = lambda a: [None if not np.isfinite(v) or v >= G_CAP - 1e-6 else round(float(v), 4) for v in a]   # noqa: E731
    return dict(kind=kind, x=[round(float(v), 4) for v in x], z=[[round(float(v), 4) for v in p] for p in Z],
                G=r4(G[flat]), G_sd=None if G_sd is None else [round(float(v), 4) for v in G_sd[flat]],
                G_obs=None if G_obs is None else r4(G_obs[flat]),
                state=[int(v) + 1 if v >= 0 else 0 for v in lab[flat]], frames=fr, data_range=rng_)


def route_data(M: dict, prof: dict, route_frames: list, n_density: int = 6) -> dict:
    """What the route figure draws besides G, kept so that it needs no refit: per frame of the route its position x
    (route_profile's), G there, each rigid body's turn and shift from the first frame and the residues' displacement
    (route_motion), the bodies named by their chains; for a linear latent model the chains' density along the whole
    profile (the n_density chains changing most inside the data's range), with where it is extrapolated."""
    out = dict(frames_res_a=M.get("frames_res_a"), fit_steps=M.get("fit_steps"))
    if not prof:
        return out
    x = np.asarray(prof["x"], np.float64)
    G = np.asarray([np.nan if v is None else v for v in prof["G"]], np.float64)
    ok = np.isfinite(G)
    fx = [f["x"] for f in prof.get("frames") or []]
    mo = M.get("motion")
    if mo and len(fx) == len(mo["labels_frames"]) and len(fx) >= 2:
        gx = [float(np.interp(v, x[ok], G[ok])) if ok.any() else None for v in fx]
        rm = route_motion(mo["ana"], mo["labels_frames"], fx, gx, mo["kinds"])
        named = {b["body"]: b for b in M.get("bodies_named") or []}
        for b in rm["bodies"]:
            nb_ = named.get(b["body"])
            b["chains"] = [] if nb_ is None else [dict(chain=c["chain"], name=c["name"], share=c["share"])
                                                  for c in nb_["chains"][:6]]
        out["motion"] = rm
    dr = M.get("density_route") or {}
    coef = dr.get("coefficients") or {}
    if coef and prof.get("z"):
        cur = density_curves(coef, np.asarray(prof["z"], np.float64))
        rng_ = prof.get("data_range")
        inside = (x >= rng_[0]) & (x <= rng_[1]) if rng_ else np.ones(len(x), bool)
        if not inside.any():
            inside = np.ones(len(x), bool)
        spread = {c: float(np.ptp(v[inside])) for c, v in cur.items()}
        pick = sorted(spread, key=lambda c: -spread[c])[:n_density]
        names = M.get("chain_names") or {}
        below = np.zeros(len(x), bool)
        for c in pick:
            below |= cur[c] < 0
        out["density"] = dict(
            chains=[dict(chain=c, name=names.get(c, ""), spread=round(spread[c], 3),
                         values=[round(float(v), 4) for v in cur[c]]) for c in pick],
            below_zero=_runs(x, below), outside_data=_runs(x, ~inside),
            note="each chain's mean density in its zone of the states' models, the median chain = 1 at every point; "
                 "exact for a linear latent model (its map is linear in the coordinates). Below 0 or outside the "
                 "data's 1-99 % range the map is extrapolated: the direction of the change, not a structure.")
    return out


def _runs(x: np.ndarray, m: np.ndarray) -> list:
    """[x_start, x_end] of each run of True in m along x."""
    out, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            out.append([round(float(x[i]), 4), round(float(x[j]), 4)])
            i = j + 1
        else:
            i += 1
    return out


def presence_of(models: dict | None, threshold: float = 0.5) -> dict | None:
    """{chain: [present in state k]} from a job's models' occupancy: `present` (newer jobs: the states'
    own reconstructions in zones of each state's own model) or, older jobs, the ratio per state >= threshold."""
    occ = (models or {}).get("occupancy") or {}
    out = {}
    for c, v in occ.items():
        if "present" in v:
            out[c] = [bool(x) for x in v["present"]]
        elif "states" in v:
            out[c] = [x is not None and x >= threshold for x in v["states"]]
    return out or None


CLASS_TABLE_NOTE = ("particles / share: the state's core, the particles whose probability of that state is at least "
                    "core_probability (the rest are between states or uncertain), share = core / all particles; "
                    "population: the landscape's mass in the basin (noise deconvolved), the headline number.")

ASSUMPTIONS = [
    dict(key="equilibrium", text="The populations are those of an equilibrium ensemble at the temperature before "
         "vitrification, quenched faster than the states exchange. Blotting, the air-water interface and cooling can "
         "shift them; the population ratio is what is measured, and a free-energy difference (-kT ln ratio) holds only "
         "under this assumption."),
    dict(key="coordinates", text="The coordinates are those of the latent model's reproducible modes. A mode can also "
         "follow defocus, ice, view or another nuisance (the artefact check of the Modes3D job), and conformations it "
         "does not resolve are summed into the same point."),
    dict(key="noise", text="Each particle's measurement noise is its posterior variance in the latent model (unshrunk "
         "to the prior's scale). The deconvolution, and with it the depth of the basins, rests on that noise model; "
         "without it (the dashed curve) dips are shallower."),
    dict(key="dip", text="A dip in the density between two states is not a kinetic barrier: rates need a pre-factor "
         "(diffusion along the coordinate) that these data do not measure, and a coordinate that misses the slow "
         "motion lowers it."),
    dict(key="maps", text="The maps along the route are the latent model's (mean plus its modes at that point, low-pass "
         "filtered). For a linear model the change is linear in the coordinate: past the data's range, or where a "
         "chain's density falls below zero, the map is extrapolated."),
    dict(key="models", text="A chain's presence is measured with one placement of the docked model in every state's "
         "map (low-passed to the latent maps' resolution): a chain that moves far from that placement reads weaker "
         "than it is. The models of the states (a Model along a motion job) are fitted with restraints: their angles "
         "and displacements are lower bounds of the motion in the maps."),
]


def _sensitivity_1based(sv: dict | None) -> dict | None:
    if not sv:
        return sv
    out = dict(sv)
    out["boundary"] = [dict(r, a=r["a"] + 1, b=r["b"] + 1) for r in sv.get("boundary") or []]
    return out


def _basins_1based(basins: list) -> list:
    return [dict({k: v for k, v in b.items() if k != "index"}, state=b["index"] + 1) for b in basins]


def _along(axes: list) -> str:
    labs = [a.get("label") or a.get("key") for a in axes]
    return labs[0].lower() if len(labs) == 1 else "the route over " + " and ".join(x.lower() for x in labs)


def _pct(x) -> str:
    return f"{100 * x:.1f} %"


def verdict(L: dict, rec_rows: list, M: dict | None = None, axis_label: str = "", unit: str = "particles") -> dict:
    """The one-line result at the top of the page, in plain words: how many states, their populations with errors
    (as a ratio, not a free energy), the density dip between neighbours, whether the half sets and the bootstrap find
    the same states, and which of the job's own choices would change the number of states. unit: what the populations
    are shares of ("symmetry copies" for a landscape over copies)."""
    what = "particle" if unit == "particles" else "copies'"
    B, S = L["basins"], L["saddles"]
    nb = len(B)
    unc = L.get("uncertainty") or {}
    sv = L.get("sensitivity") or {}
    along = axis_label or "the route"
    flags = []
    for r in sv.get("min_barrier") or []:
        if r["states"] != nb:
            flags.append(f"{r['states']} state{'s' if r['states'] != 1 else ''} at a dip floor of "
                         f"{r['min_barrier_kt']:g} kT")
    for r in sv.get("smoothing") or []:
        if r["states"] != nb:
            flags.append(f"{r['states']} state{'s' if r['states'] != 1 else ''} at a smoothing of {r['smooth']:g} "
                         f"grid points")
    if nb < 2:
        text = (f"One state along {along}: the {unit}' coordinates form a single basin at this precision; no order "
                f"or route.")
        return dict(text=text, states=nb, populations=[1.0] if nb else [], fragile=flags)
    pops = [b["population"] for b in B]
    errs = [b["population_err"] or 0.0 for b in B]
    parts = [f"state {k + 1} {_pct(p)} ± {100 * e:.1f}" for k, (p, e) in enumerate(zip(pops, errs))]
    ref = int(np.argmax(pops))
    ratio = " : ".join(f"{p / pops[ref]:.2f}" for p in pops)
    dips = []
    for sd in S:
        ea = sd.get("barrier_from_a_err_kT")
        eb = sd.get("barrier_from_b_err_kT")
        dips.append(f"{sd['barrier_from_a_kT']:.2f}" + (f" ± {ea:.2f}" if ea is not None else "") + f" kT from state "
                    f"{sd['a'] + 1}, {sd['barrier_from_b_kT']:.2f}" + (f" ± {eb:.2f}" if eb is not None else "")
                    + f" kT from state {sd['b'] + 1}")
    rep = []
    if unc.get("halves_found"):
        h = unc["halves_found"]
        rep.append("both half sets find them" if all(h) else
                   ("one half set finds them" if any(h) else "neither half set alone finds them"))
    if unc.get("bootstrap"):
        rep.append(f"{unc.get('bootstrap_found', 0)} of {unc['bootstrap']} bootstrap replicas do")
    text = (f"{nb} states along {along}: " + ", ".join(parts) + f" of the {unit} (ratio {ratio}). "
            f"The {what} density dips between them by " + "; ".join(dips) + "."
            + (" " + ("; ".join(rep)).capitalize() + "." if rep else "")
            + (" The number of states depends on the analysis' choices: " + "; ".join(flags) + "." if flags else ""))
    return dict(text=text, states=nb, populations=[round(p, 4) for p in pops], population_err=[round(e, 4) for e in errs],
                ratio=ratio, fragile=flags, replicas=rep)


def profile_density(coef: dict, prof: dict, chains: list | None = None) -> dict:
    """A linear model's chain densities (density_coefficients) along the route profile's points: {chain: [value per
    point]} for the given chains (default all), the median over chains = 1 at each point (density_curves)."""
    if not coef or not prof or not prof.get("z"):
        return {}
    keys = [c for c in (chains or list(coef)) if c in coef]
    cur = density_curves({c: coef[c] for c in coef}, np.asarray(prof["z"], np.float64))
    return {c: [round(float(v), 4) for v in cur[c]] for c in keys}


# ================================================================================================ the job
@dataclass
class StatePathwaySettings:
    modes: str = ""                     # Modes3D: the modes whose coordinates span the landscape ("1" or "1, 2"); empty:
                                        # every mode that reproduces between the half sets (at most 3)
    dims: int = 2                       # Manifold3D: the number of latent principal components used (1-3)
    allow_unreproducible: bool = False  # also use modes that do not reproduce between the half sets (noise: off)
    deconvolve: bool = True             # remove each particle's measurement noise from the density (off: the density
                                        # of the measured coordinates, whose barriers are lower and minima shallower)
    noise: str = "auto"                 # the measurement noise: "auto" (the posterior sd the latent job stored; a Modes3D
                                        # job without it: its E-step run again on the particles), "posterior" (always run
                                        # the E-step again), "stored" (the stored sd only: none, no deconvolution). Not
                                        # "halves" (no noise: no deconvolution)
    grid: int = 0                       # grid points per dimension (0: 160 in 1D, 64 in 2D, 32 in 3D)
    temperature_k: float = 277.0        # the sample's temperature before plunging (K), for kcal / mol (277 K: on ice)
    min_barrier_kt: float = 0.5         # a basin is a state when the barrier to its neighbour is at least this (kT) and
                                        # twice its bootstrap error
    min_population: float = 0.02        # ... and it holds at least this share of the particles
    bootstrap: int = 50                 # bootstrap rounds over micrographs (errors of populations, free energies, barriers)
    core_probability: float = 0.8       # a particle belongs to a state's core (reconstruction, table class) when its
                                        # probability of that basin is at least this
    reconstruct: bool = True            # gold-standard reconstruction of each state's core particles at their poses
    state_res_a: float = 0.0            # resolution limit of the reconstructions (A; 0: 2x the particles' pixel size)
    sym: str = "C1"                     # symmetry of the reconstructions
    model: str = ""                     # an atomic model for the states: a PDB id or a .pdb / .cif file; empty: the model
                                        # input's (a Fit model / Refine model job), or none
    chains: str = ""                    # only these chains of the model (e.g. "A, B"); empty: all
    compare_models: str = ""            # other models docked into the mean map the same way and scored (PDB ids or files,
                                        # comma-separated): which model the map supports
    elastic_weight: float = 1.0         # the models of the states (a Model along a motion job on this job's states, queued
                                        # when a model is given): weight of its elastic network
    iters: int = 200                    # ... its L-BFGS iterations per blur level and frame
    rigid_bodies: str = "2,4"           # ... its structural domains moved as rigid bodies first in each frame; "": off.
                                        # (Older jobs fitted the model themselves along the route - refine_res_a,
                                        # fit_steps, rigid_every_frame, contact_a, anm_cutoff_a: those jobs keep their
                                        # models; one fitting path now, Model along a motion's)
    occupancy_threshold: float = 0.5    # a chain's density is present in a state when its level there (its zone's mean
                                        # density over the median chain's) is at least this share of its highest level
                                        # over the states, and at least PRESENT_LEVEL (core_occupancy)
    anchor_state: int = 0               # the state (number in the states table) that comes first: gives the direction
                                        # (0: none - the order is known, the direction is not)
    anchor_chain: str = ""              # or: the chain whose density marks one end of the route (a ligand, a factor)
    anchor_chain_end: str = "first"     # the end state holding anchor_chain's density comes "first" or "last"
    seed: int = 0                       # bootstrap and random half sets
    gpus: str = "auto"                  # GPUs: "auto" (one free) or a list like "0"


LATENT_TYPES = ("Modes3D", "ModeMaps", "Manifold3D")
# a Modes3D mask that overlaps its own symmetry-rotated copies by more than this (mean over the expansion's operators)
# is not focused on one subunit: a whole-particle mask on copies sharing one image gives each particle's coordinates
# once per operator in rotated frames, so the landscape repeats the particle instead of measuring each subunit
FOCUS_OVERLAP = 0.5
COPIES_NOTE = ("The landscape is over symmetry copies: one point per copy (one subunit when the variability job's mask "
               "covers one subunit). Copies of one particle are not independent - they come from the same image - so "
               "they share their particle's half set, and the bootstrap over micrographs resamples them together; "
               "populations are shares of the copies, not of the particles.")


def mask_symmetry_overlap(mask: np.ndarray, group: str, max_box: int = 96) -> float | None:
    """How much a mask (z, y, x; box centre at n // 2, RELION's) covers its own copies under the non-identity operators
    of a point group: mean over them of sum(m S(m)) / sum(m^2). About 0 for a mask on one subunit away from the
    symmetry axes, about 1 for a mask on the whole symmetric particle. Strided to <= max_box voxels per side."""
    from scipy.ndimage import affine_transform
    from .abinitio import symmetry_ops
    m0 = np.asarray(mask, np.float32)
    f = max(1, int(np.ceil(max(m0.shape) / max_box)))
    m = np.ascontiguousarray(m0[::f, ::f, ::f], np.float64)
    den = float((m * m).sum())
    if den <= 0:
        return None
    c = np.array([s_ // 2 for s_ in m0.shape], np.float64) / f
    swap = np.eye(3)[::-1]                          # (x, y, z) operators on (z, y, x) arrays
    vals = []
    for S in symmetry_ops(group).double().numpy():
        if np.allclose(S, np.eye(3), atol=1e-6):
            continue
        R = swap @ S @ swap
        r = affine_transform(m, R, offset=c - R @ c, order=1, mode="constant", cval=0.0)
        vals.append(float((m * r).sum()) / den)
    return float(np.mean(vals)) if vals else None


def copies_check(project, v) -> dict:
    """What a StatePathway over a Modes3D job's symmetry copies says about them: {group (the expansion's point group,
    found in the poses' history), shared_image (the copies are one image each particle: a SymExpand, not a Subtract's
    own images per copy), mask (the Modes3D's own mask file), mask_overlap (mask_symmetry_overlap; None when not
    measured), focused, why_not_measured}."""
    from .modes import map_origin, shared_image_copies
    from .subtract import expansion_group
    q = v.params.get("poses")
    q = project.job(q) if q not in (None, "", 0) else None
    group = expansion_group(project, [], poses_job=q) if q is not None else "C1"
    out = dict(group=group, shared_image=bool(q is not None and shared_image_copies(project, q)), mask=None,
               mask_overlap=None, focused=None, why_not_measured=None)
    p = v.find("mask.mrc")
    if p:
        out["mask"] = project.rel(p)
    if group == "C1":
        out["why_not_measured"] = "the expansion's point group was not found in the poses' history"
    elif not p:
        out["why_not_measured"] = f"{v.name} has no mask.mrc"
    elif not out["shared_image"]:
        out["why_not_measured"] = ("each copy is an image of its own (a Subtract's per-copy images): the subtraction "
                                   "focuses the copies, not the mask")
    elif map_origin(p) is not None:
        out["why_not_measured"] = "the mask is in a region's frame (not about the symmetry axes)"
    else:
        from .maputil import read_mrc
        ov = mask_symmetry_overlap(read_mrc(p)[0], group)
        if ov is not None:
            out["mask_overlap"] = round(ov, 3)
            out["focused"] = bool(ov <= FOCUS_OVERLAP)
    return out


def _uid_halves(uid: np.ndarray, seed: int) -> np.ndarray:
    """A random half set (0 / 1) per particle, the same for all of its rows (symmetry copies)."""
    u, inv = np.unique(np.asarray(uid, np.int64), return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(u)) % 2)[inv.reshape(-1)]


def _modes_job(project, lj):
    return project.job(lj.params["modes3d"]) if lj.type == "ModeMaps" else lj


def parse_modes(text: str) -> list:
    t = str(text or "").replace(";", ",").replace(" ", ",")
    try:
        return sorted({int(x) for x in t.split(",") if x.strip()})
    except ValueError:
        raise ValueError(f"modes {text!r}: mode numbers such as 1 or 1, 2")


def coordinates(project, lj, s: StatePathwaySettings, log=print) -> dict:
    """The landscape's coordinates of every particle of a latent job: {kind, uid, z (n, d) as stored, var (n, d) or None
    (posterior variances), zh (n, d) half-model coordinates or None, half, movie, axes (one dict per dimension), left_out
    (dimensions not used and why), noise_source, need_pass, modes (Modes3D numbers, 1-based), pc (Manifold3D: axes,
    centre), latent (the job whose table / maps are read), warnings}."""
    from .latent import PROVIDERS
    warnings = []
    if lj.type in ("Modes3D", "ModeMaps"):
        from .modes import REPRODUCIBLE
        v = _modes_job(project, lj)
        vs = project.summary_of(v)
        ms = vs.get("modes") or []
        K = int(vs.get("n_modes") or len(ms))
        t = project.table(v, "particles").read()
        rep = [m["mode"] for m in ms if m.get("half_cc") is not None and m["half_cc"] >= REPRODUCIBLE]
        chosen = parse_modes(s.modes) or rep
        if any(k < 1 or k > K for k in chosen):
            raise ValueError(f"modes {chosen}: {v.name} has modes 1..{K}")
        bad = [k for k in chosen if k not in rep and ms[k - 1].get("half_cc") is not None]
        if bad and not s.allow_unreproducible:
            raise ValueError(f"mode{'s' if len(bad) > 1 else ''} {', '.join(map(str, bad))} of {v.name} "
                             f"{'do' if len(bad) > 1 else 'does'} not reproduce between the half sets (|cc| < "
                             f"{REPRODUCIBLE}): a landscape over noise; choose reproducible modes "
                             f"({', '.join(map(str, rep)) or 'none'}) or allow_unreproducible")
        if not chosen:
            raise ValueError(f"{v.name} has no mode that reproduces between the half sets: no landscape to measure")
        if len(chosen) > 3:
            warnings.append(f"modes {chosen[3:]} left out: at most 3 dimensions")
            chosen = chosen[:3]
        if bad:
            warnings.append(f"mode{'s' if len(bad) > 1 else ''} {', '.join(map(str, bad))} do not reproduce between "
                            f"the half sets: the landscape along {'them' if len(bad) > 1 else 'it'} is noise")
        z = np.stack([np.asarray(t[f"mode_{k}"], np.float64) for k in chosen], 1)
        var = None
        src = "none"
        if all(f"mode_{k}_sd" in t for k in chosen) and s.noise in ("auto", "stored"):
            var = np.stack([np.asarray(t[f"mode_{k}_sd"], np.float64) ** 2 for k in chosen], 1)
            src = "posterior (stored by the Modes3D job)"
        zh = zh_var = None
        if all(f"mode_{k}_half" in t for k in chosen):
            zh = np.stack([np.asarray(t[f"mode_{k}_half"], np.float64) for k in chosen], 1)
            if all(f"mode_{k}_half_sd" in t for k in chosen):
                zh_var = np.stack([np.asarray(t[f"mode_{k}_half_sd"], np.float64) ** 2 for k in chosen], 1)
        need_pass = s.deconvolve and var is None and s.noise in ("auto", "posterior")
        if s.noise == "posterior":
            need_pass, var, src = s.deconvolve, None, "none"
        uid = np.asarray(t["uid"], np.int64)
        copy = np.asarray(t["copy"], np.int64) if "copy" in t else None
        if copy is not None and "half" in t:     # symmetry copies: each row's own (its particle's) half, not by uid
            half = np.asarray(t["half"], np.float64) + 1
        else:
            half = PROVIDERS["Modes3D"]._half(project, v, uid)
        axes = [dict(key=f"mode_{k}", label=f"mode {k}", mode=k, half_cc=ms[k - 1].get("half_cc"),
                     display_res_a=ms[k - 1].get("display_res_a"), sd=ms[k - 1].get("sd")) for k in chosen]
        left = [dict(key=f"mode_{m['mode']}", why="not reproducible (half |cc| "
                     f"{m.get('half_cc')} < {REPRODUCIBLE})" if m["mode"] not in rep else "not chosen")
                for m in ms if m["mode"] not in chosen]
        return dict(kind="linear", latent=v, uid=uid, copy=copy, z=z, var=var, zh=zh, zh_var=zh_var, half=half,
                    movie=np.asarray(t["movie"], np.int64) if "movie" in t else None, axes=axes, left_out=left,
                    noise_source=src, need_pass=need_pass, modes=chosen, K=K, pc=None, warnings=warnings,
                    filter_res_a=float(vs.get("filter_res_a") or 8.0))
    if lj.type == "Manifold3D":
        from .manifold import AGREE, latent_pcs
        vs = project.summary_of(lj)
        t = project.table(lj, "particles").read()
        d = int(vs.get("latent_dim") or sum(1 for k in t if k.startswith("z_") and k[2:].isdigit()))
        Z = np.stack([np.asarray(t[f"z_{k}"], np.float64) for k in range(1, d + 1)], 1)
        ag = vs.get("agreement")
        if ag is not None and ag < AGREE and not s.allow_unreproducible:
            raise ValueError(f"{lj.name}'s half models agree poorly on how the particles differ (map-change correlation "
                             f"{ag:.2f} < {AGREE}): a landscape over noise; allow_unreproducible to measure it anyway")
        var1 = keep = None
        src = "none"
        if "z_sd" in t and s.deconvolve:
            sd = np.asarray(t["z_sd"], np.float64)
            # the variational posterior's sd (mean over dimensions) as the posterior sd of each dimension
            zz, var1, keep = unshrink(Z, np.repeat((sd ** 2)[:, None], d, 1))
            Z = zz
            if (~keep).any():                # (as a Modes3D landscape: their unshrunk coordinates, up to 1000 x E[z],
                warnings.append(f"{int((~keep).sum()):,} {'symmetry copies' if 'copy' in t else 'particles'} carry "
                                f"almost no information about the coordinates "      # tilted the PCA and stretched the grid)
                                f"(posterior variance > {MAX_POST_VAR} of the prior): left out of the latent PCA, the "
                                f"landscape and the state assignments (no state), as their unshrunk coordinates would "
                                f"stretch the grid")
            src = "variational posterior sd (z_sd, one value per particle)"
            var1 = var1[:, 0]
            if not keep.any():
                raise ValueError(f"no particle of {lj.name} carries information about its coordinates (posterior "
                                 f"variance > {MAX_POST_VAR} of the prior for every one)")
        k = max(1, min(3, int(s.dims or 2), d))
        fitted = Z if keep is None else Z[keep]      # the axes from the informative rows; every row projected on them
        pcs, Vt, c = latent_pcs(fitted, k)
        if len(fitted) < len(Z):
            pcs = ((Z - c) @ Vt.T).astype(np.float32)
        sv = np.linalg.svd(fitted - fitted.mean(0), compute_uv=False) ** 2
        share = sv / max(sv.sum(), 1e-300)
        var = None if var1 is None else np.repeat(var1[:, None], k, 1)
        uid = np.asarray(t["uid"], np.int64)
        # (a Subtract's per-copy images as its particles - what its refusal of shared-image copies recommends: one row
        # per (uid, copy), matched by both as a Modes3D's copies)
        copy = np.asarray(t["copy"], np.int64) if "copy" in t else None
        half = (np.asarray(t["half"], np.float64) + 1) if "half" in t else None
        axes = [dict(key=f"pc_{i + 1}", label=f"latent PC {i + 1}", variance_share=round(float(share[i]), 4),
                     agreement=ag) for i in range(k)]
        left = [dict(key=f"pc_{i + 1}", why=f"not used ({share[i] * 100:.1f} % of the latent variance)")
                for i in range(k, d)]
        warnings.append("Manifold3D is experimental; its latent coordinates are not unique (any smooth remapping fits the "
                        "same maps), so free energies along them depend on that parametrisation")
        return dict(kind="nonlinear", latent=lj, uid=uid, copy=copy, z=np.asarray(pcs, np.float64), var=var, zh=None, half=half,
                    movie=np.asarray(t["movie"], np.int64) if "movie" in t else None, axes=axes, left_out=left,
                    noise_source=src, need_pass=False, modes=None, K=d, pc=dict(Vt=Vt, c=c, unshrunk=var1 is not None),
                    warnings=warnings, filter_res_a=float(vs.get("filter_res_a") or 8.0), already_unshrunk=True,
                    keep=keep)
    raise ValueError(f"{lj.name}: the landscape needs a Modes3D, ModeMaps or Manifold3D job")


def latent_volume(project, C: dict, point) -> tuple:
    """The latent model's map at a landscape point (the chosen dimensions; the others at their mean, 0)."""
    from .latent import PROVIDERS
    p = np.asarray(point, np.float64)
    if C["kind"] == "linear":
        z = np.zeros(C["K"])
        for i, k in enumerate(C["modes"]):
            z[k - 1] = p[i]
        return PROVIDERS["Modes3D"].volume(project, C["latent"], z)
    z = C["pc"]["c"] + p @ C["pc"]["Vt"][:len(p)]
    return PROVIDERS["Manifold3D"].volume(project, C["latent"], z)


def _match(uid_src: np.ndarray, uid_tab: np.ndarray):
    """Positions in uid_tab of each uid_src (and whether found)."""
    o = np.argsort(uid_tab)
    pos = np.searchsorted(uid_tab[o], uid_src).clip(0, max(len(o) - 1, 0))
    ok = uid_tab[o[pos]] == uid_src
    return o[pos], ok


def run_posterior_pass(project, C, clf, idx, A, t, log=print) -> dict:
    """modes.posterior_pass with the Modes3D job's own maps put on its band's box; checks the recomputed coordinates
    against the stored ones (correlation per mode)."""
    import torch
    from .jobspec import settings_of
    from .maputil import read_mrc
    from .modes import Modes3DSettings, posterior_pass
    from .voltools import resample
    v = C["latent"]
    vs = settings_of(v, Modes3DSettings)
    vsum = project.summary_of(v)
    b = int(vsum.get("box") or clf.bmax)
    apix_b = clf.box_a / b
    mean, ap = read_mrc(v.find("mean.mrc"))
    ms = vsum.get("modes") or []
    dev = clf.dev

    def onbox(a):
        r, _ = resample(np.asarray(a, np.float32), ap, apix_b, box_out=b, dev=dev)
        return r.float()
    mean_b = onbox(mean)
    W = torch.stack([onbox(float(ms[k - 1]["sd"]) * read_mrc(v.find(f"mode_{k:02d}.mrc"))[0]) for k in range(1, C["K"] + 1)])
    log(f"[pathway] the E-step of {v.name}'s model again on {len(idx):,} particles (box {b}, {vs.filter_res_a:g} A): "
        f"each coordinate's posterior sd")
    r = posterior_pass(clf, idx, A, t, mean_b, W, vs.filter_res_a, vs.highpass_a, vs.per_particle_scale, log=log)
    return r


def _ckpt(job, name, **arrays):
    np.savez(job.out(name), **arrays)


def _posed_for(project, job, C, s, log):
    """The latent job's particles at their poses, ordered as C (rows of C kept that have a pose)."""
    from .modes import posed_rows
    v = C["latent"]
    classes = tuple(v.params.get("classes") or ())
    Q = posed_rows(project, job, v.params["particles"], v.params["poses"], classes, log)
    Q.like(C["latent"])                     # the latent job's frame (its grid's centre), as its maps have it
    if C.get("copy") is None:
        uid = Q.src.parts["celUid"].to_numpy(np.int64)[Q.img]
        if len(np.unique(uid)) < len(uid):
            raise ValueError(f"{v.name}'s poses are symmetry copies of the particles but its table has no copy "
                             f"column (a job made before {v.type} wrote it): run the {v.type} job again")
        row, ok = _match(uid, C["uid"])
    else:                                   # symmetry copies: each row by (uid, copy), its image loaded once (Q.img)
        from .jobs import match_rows
        u_, c_ = Q.uid_copy()
        if c_ is None:
            raise ValueError(f"{v.name} holds symmetry copies, but its poses job {Q.qj.name} gives one row per "
                             f"particle: the rows cannot be matched")
        row = match_rows(C["uid"], C["copy"], u_, c_)
        ok = row >= 0
    if not ok.any():
        raise ValueError(f"none of {v.name}'s particles have poses")
    sel = np.flatnonzero(ok)
    if len(sel) < len(ok):
        Q.subset(sel)
    return dict(pj=Q.pj, qj=Q.qj, src=Q.src, poses=Q.poses, t_start=Q.t_start, half=Q.half, row=row[sel],
                history=Q.history, posed=Q, img=Q.img)


def _session(project, job, P, s, max_res, log):
    from .jobs import session_3d
    v = P["src"]
    diam = 0.0
    return session_3d(project, job, v, diam, max(max_res, 2.0 * v.apix), s.gpus, log)


def state_pathway(project, job, s: StatePathwaySettings, log=print, session=None, posed=None) -> dict:
    """The work of a StatePathway job (files through job.out; summary returned). session: a function (project, job,
    posed, s, max_res, log) -> (ses, clf, info) replacing jobs.session_3d (tests, evaluation)."""
    import torch
    from . import progress
    from .jobs import _write_results, write_model_maps
    from .modelval import _jsonable
    t0 = time.time()
    progress.stages([("coords", "Coordinates"), ("landscape", "Landscape"), ("maps", "State maps"),
                     ("models", "Models"), ("outputs", "Figures and report")])
    progress.stage("coords")
    lj = project.job(job.params["latent"])
    C = coordinates(project, lj, s, log)
    warnings = list(C["warnings"])
    d = C["z"].shape[1]
    log(f"[pathway] {len(C['uid']):,} particles of {C['latent'].name}: {d}D landscape over "
        + ", ".join(a["label"] for a in C["axes"])
        + (f"; left out: {', '.join(x['key'] + ' (' + x['why'] + ')' for x in C['left_out'])}" if C["left_out"] else ""))
    need_session = s.reconstruct or C["need_pass"]
    P = ses = clf = None
    if need_session:
        P = (posed or _posed_for)(project, job, C, s, log)
        rows = P["row"]
    else:
        rows = np.arange(len(C["uid"]))
    z = C["z"][rows]
    var = None if C["var"] is None else C["var"][rows]
    zh = None if C["zh"] is None else C["zh"][rows]
    zh_var = None if C.get("zh_var") is None else C["zh_var"][rows]
    if zh is not None and zh_var is not None:
        zh, zh_var, _ = unshrink(zh, zh_var)
    half = C["half"][rows] if C["half"] is not None else None
    movie = C["movie"][rows] if C["movie"] is not None else None
    n = len(z)
    uid_r = C["uid"][rows]
    copy = None if C.get("copy") is None else np.asarray(C["copy"])[rows]
    cinfo = None
    boot_unit = movie               # what the bootstrap resamples: micrographs
    if copy is not None:            # symmetry copies: one point per copy, a particle's copies kept together
        cinfo = copies_check(project, C["latent"])
        n_part = int(len(np.unique(uid_r)))
        cinfo.update(rows=int(n), particles=n_part, per_particle=round(n / max(n_part, 1), 3), note=COPIES_NOTE)
        log(f"[pathway] {n:,} symmetry copies ({cinfo['group']}) of {n_part:,} particles: one point per copy; a "
            f"particle's copies share its half set and are resampled together (bootstrap over micrographs)")
        if movie is None:           # (bootstrap units: the particle, never the single copy; the table keeps none)
            boot_unit = np.unique(uid_r, return_inverse=True)[1].reshape(-1).astype(np.int64)
        if cinfo["focused"] is False:
            warnings.append(f"{C['latent'].name}'s mask is not focused on one subunit: it overlaps its own "
                            f"{cinfo['group']}-rotated copies by {cinfo['mask_overlap']:.2f} (mean over the operators; "
                            f"a mask on one subunit about 0). On symmetry copies of whole particles each particle is "
                            f"then counted once per operator in rotated frames, so the landscape repeats the particles "
                            f"rather than measuring each subunit: solve the modes with a mask on one subunit")
        elif cinfo["focused"] is None:
            log(f"[pathway] the mask's focus on one subunit was not measured: {cinfo['why_not_measured']}")
    state_res = s.state_res_a or 0.0
    A = tt = None
    if need_session:
        from .modes import _poses_tensors
        src = P["src"]
        max_res = state_res or 2.0 * src.apix
        if C["need_pass"]:              # the E-step reads the latent model's band: loaded at least that fine (a coarser
            pass_res = max(0.9 * C["filter_res_a"], 2.0 * src.apix)     # state_res_a left its spectra zero past it, and
            max_res = min(max_res, pass_res) if s.reconstruct else pass_res   # the recomputed coordinates moved the
            if state_res and state_res > max_res:                       # landscape); the maps still stop at state_res_a
                log(f"[pathway] particles loaded to {max_res:.1f} A for the posterior pass; the states' maps stop at "
                    f"state_res_a {state_res:g} A")
        ses, clf, info = (session or _session)(project, job, P, s, max_res, log)
        A, tt = _poses_tensors(P["poses"], P["t_start"])
        Q = P.get("posed")
        if Q is not None:               # the latent job's frame and images (a LocalRefine's region, its subtraction)
            A, tt = Q.tensors(clf.box_a / clf.bmax, clf.bmax)
            Q.subtract(clf, log)
            if Q.describe():
                log(f"[pathway] {Q.describe()}")
        if half is None and P["half"] is not None:
            half = np.asarray(P["half"]) + 1
    # the loaded image of each row: symmetry copies share their particle's image (loaded once)
    idx = torch.arange(n)
    if copy is not None and P is not None:
        if P.get("img") is None:
            raise ValueError("symmetry copies need each row's image index (img) from the posed particles")
        idx = torch.as_tensor(np.asarray(P["img"]))
    if C["need_pass"]:
        r = run_posterior_pass(project, C, clf, idx, A, tt, log)
        zp = np.asarray(r["z"])[:, np.asarray(C["modes"]) - 1].astype(np.float64)
        vp = np.asarray(r["z_var"])[:, np.asarray(C["modes"]) - 1].astype(np.float64)
        cc = [float(np.corrcoef(zp[:, i], z[:, i])[0, 1]) for i in range(d)]
        slope = [float(np.polyfit(z[:, i], zp[:, i], 1)[0]) for i in range(d)]
        log(f"[pathway] recomputed coordinates vs {C['latent'].name}'s: r " + ", ".join(f"{c:.4f}" for c in cc)
            + ", slope " + ", ".join(f"{x:.3f}" for x in slope))
        C["pass_check"] = dict(r=[round(c, 4) for c in cc], slope=[round(x, 4) for x in slope])
        if min(cc) < 0.95:
            warnings.append(f"the E-step run again gave coordinates that differ from {C['latent'].name}'s (r "
                            f"{min(cc):.3f} < 0.95): the measurement noise may be off")
        z, var = zp, vp
        C["noise_source"] = "posterior (the Modes3D model's E-step run again on the particles)"
        _ckpt(job, "posterior_pass.npz", z=zp, var=vp, uid=C["uid"][rows],
              **({} if copy is None else dict(copy=copy)))
    keep = None
    if C.get("already_unshrunk"):
        zhat, nvar = z, var
        keep = None if C.get("keep") is None else np.asarray(C["keep"])[rows]   # (Manifold3D: its rejected rows)
    elif var is not None:
        zhat, nvar, keep = unshrink(z, var)
        nvar = np.where(keep[:, None], nvar, np.inf)
        if (~keep).any():                    # (with or without deconvolution: `finite &= keep` below)
            warnings.append(f"{int((~keep).sum()):,} {'particles' if copy is None else 'symmetry copies'} carry "
                            f"almost no information about the coordinates "
                            f"(posterior variance > {MAX_POST_VAR} of the prior): left out of the landscape and the "
                            f"state assignments (no state), as their unshrunk coordinates would stretch the grid")
    else:
        zhat, nvar = z, None
    if not s.deconvolve:
        nvar = None
        warnings.append("no deconvolution: the density of the measured coordinates (barriers lower, minima shallower "
                        "than the true ones)")
    elif nvar is None:
        warnings.append("no measurement noise known for these coordinates: the landscape is the measurements' density")
    finite = np.isfinite(zhat).all(1) & (np.isfinite(nvar).all(1) if nvar is not None else True)
    if keep is not None:                            # (also without deconvolution: their unshrunk coordinates are up to
        finite &= keep                              # 1000 x E[z] and stretch the grid)
    if nvar is not None:
        finite &= (nvar < 1e6).all(1)
        nvar = np.where(np.isfinite(nvar), nvar, 1e6)
    use = np.flatnonzero(finite)
    progress.stage("landscape")
    hh = (np.asarray(half) - 1) if half is not None and np.isfinite(half).all() else None
    if hh is None and copy is not None:     # (no half sets known: a random one per particle, its copies together)
        hh = _uid_halves(uid_r, s.seed)
    L = landscape(zhat[use], None if nvar is None else nvar[use], None if hh is None else hh[use],
                  None if boot_unit is None else boot_unit[use], n_grid=s.grid, deconvolve_noise=nvar is not None,
                  min_barrier=s.min_barrier_kt, min_population=s.min_population, n_boot=s.bootstrap, seed=s.seed,
                  zh=None if zh is None else zh[use], zh_var=None if zh_var is None else zh_var[use], log=log)
    nb = len(L["basins"])
    kt = kt_kcal(s.temperature_k)
    prob = np.zeros((n, nb), np.float32)
    if nb:
        prob[use] = assign(zhat[use], nvar[use] if nvar is not None else np.zeros((len(use), d)), L["grid"], L["w"],
                           L["labels"], nb)
    core = np.where(prob.max(1) >= s.core_probability, prob.argmax(1), -1) if nb else np.full(n, -1)
    for k, b in enumerate(L["basins"]):
        b["number"] = k + 1
        b["core_particles"] = int((core == k).sum())
        b["dG_kcal"] = round(b["dG_kT"] * kt, 3)
        b["dG_err_kcal"] = None if b["dG_err_kT"] is None else round(b["dG_err_kT"] * kt, 3)
    log("[pathway] states: " + "; ".join(
        f"{b['number']}: {b['population'] * 100:.1f} ± {(b['population_err'] or 0) * 100:.1f} %, dG {b['dG_kT']:.2f} ± "
        f"{(b['dG_err_kT'] or 0):.2f} kT, core {b['core_particles']:,}" for b in L["basins"]))
    for sd_ in L["saddles"]:
        log(f"[pathway] saddle {sd_['a'] + 1}-{sd_['b'] + 1}: barrier {sd_['barrier_from_a_kT']:.2f} kT from "
            f"{sd_['a'] + 1}, {sd_['barrier_from_b_kT']:.2f} kT from {sd_['b'] + 1}")
    if nb < 2:
        warnings.append("one state: the landscape has a single basin at this precision (no path, no order)")
    # ---- maps: the latent model at each frame of the main route (states and saddles), differences from the mean
    progress.stage("maps")
    from .modes import surface_level, write_cxc
    fd = os.path.join(job.path, "frames")
    os.makedirs(fd, exist_ok=True)
    mean_map, mapix = latent_volume(project, C, np.zeros(d))
    morigin = np.zeros(3)
    frame_maps, frame_files = [], []
    route_frames = L["frames"] if L["frames"] else [dict(kind="state", state=k, point=b["centre"])
                                                    for k, b in enumerate(L["basins"])]
    for f, fr in enumerate(route_frames):
        vmap, _ = latent_volume(project, C, fr["point"])
        p = os.path.join(fd, f"frame_{f:02d}.mrc")
        project.write_mrc(p, vmap, mapix, "float16")
        frame_maps.append(vmap)
        frame_files.append(p)
        fr["file"] = project.rel(p)
        fr["label"] = (f"state {fr['state'] + 1}" if fr["kind"] == "state"
                       else f"saddle {fr['between'][0] + 1}-{fr['between'][1] + 1}")
    state_maps = []
    for k, b in enumerate(L["basins"]):
        vmap, _ = latent_volume(project, C, b["centre"])
        state_maps.append(vmap)
        project.write_mrc(os.path.join(fd, f"state{k + 1:02d}_latent.mrc"), vmap, mapix, "float16")
        project.write_mrc(os.path.join(fd, f"diff_state{k + 1:02d}.mrc"), vmap - mean_map, mapix, "float16")
    if frame_files:
        write_cxc(job.out("path.cxc"), frame_files, surface_level(mean_map))
    # reconstructions of the cores
    rec_rows = [None] * nb
    hh_r = None
    grid = None                     # the reconstructions' (box, pixel size, header origin)
    if s.reconstruct and nb:
        from .modes import reconstruct_groups
        from . import abinitio as ab
        b_ = ab.working_box(clf, n_acc=2, n_ft=2, log=log)
        apix_r = clf.box_a / b_
        grid = (b_, apix_r, None if P.get("posed") is None else P["posed"].origin_a(b_, apix_r))
        hh_r = hh if hh is not None else (np.random.default_rng(s.seed).permutation(n) % 2)
        rec = reconstruct_groups(clf, idx, A, tt, core, nb, hh_r, sym=s.sym, box=b_, log=log,
                                 res_cap_a=state_res if state_res and state_res > max_res else 0.0)
        from . import diagnostics as dg
        from .maputil import fsc_crossing, resolution_from_fsc
        for k, r in enumerate(rec):
            if r is None:
                continue
            write_model_maps(job, r["map"], r["mask"], r["h1"], r["h2"], apix_r, pre=f"class{k + 1:02d}_",
                             origin_a=grid[2])
            f_c = r["fsc"].cpu().numpy()
            f_u = r["fsc_unmasked"].cpu().numpy()
            # the FSC curves on file (classNN_fsc.json / .star / .xml), as every class job writes them
            dg.write_fsc(job.out(f"class{k + 1:02d}_fsc.json")[:-5],
                         dict(corrected=f_c, unmasked=f_u, sphere=r["fsc_sphere"].cpu().numpy()), clf.box_a,
                         resolution_a=round(float(r["resolution_a"]), 3), title=f"{job.name} state {k + 1}")
            sh = fsc_crossing(f_c)
            rec_rows[k] = dict(resolution_a=round(float(r["resolution_a"]), 2), apix=round(apix_r, 4), box=b_,
                               resolution_unmasked_a=round(float(resolution_from_fsc(f_u, clf.box_a)), 2),
                               resolution_interp_a=round(float(clf.box_a / sh), 2) if sh > 0 else None,
                               resolution_fsc05_a=round(float(resolution_from_fsc(f_c, clf.box_a, 0.5)), 2),
                               particles=int(r.get("particles", int((core == k).sum()))),
                               mask_share=round(float(r["mask"].float().mean()), 4),
                               fsc_file=project.rel(job.out(f"class{k + 1:02d}_fsc.json")),
                               fsc=[round(float(x), 4) for x in f_c])
            log(f"[pathway] state {k + 1}: {int((core == k).sum()):,} core particles, {r['resolution_a']:.2f} A "
                f"(unmasked {rec_rows[k]['resolution_unmasked_a']:.2f} A)")
        del rec
    for k in range(nb):
        if rec_rows[k] is None:
            from .modes import group_halves, group_skip
            why = group_skip(group_halves(core, hh_r, k)) if hh_r is not None else None
            write_latent_state(project, job, k, state_maps[k], mapix, grid, warnings, log, why=why)
    # ---- models
    progress.stage("models")
    PR = None                       # the input model docked once: which chains' density each state holds (no fit per
    with_model = bool(s.model.strip() or job.params.get("model_job") not in (None, "", 0))     # state: ModelMorph's)
    if with_model:
        PR = state_presence(project, job, s, C, L, mapix, morigin, mean_map, state_maps, rec_rows, log)
        warnings += PR.pop("warnings", [])
    # ---- direction
    dr = direction(L["main_route"], L["basins"], s.anchor_state, presence_of(PR), s.anchor_chain.strip(),
                   s.anchor_chain_end)
    log(f"[pathway] order: {' - '.join(map(str, dr['route'])) or '-'}; {dr['reason']}")
    # ---- Class3D comparison
    cmp_ = None
    if job.params.get("class3d") not in (None, "", 0):
        cmp_ = compare_classes(project, project.job(job.params["class3d"]), uid_r, prob, core, log, copy=copy)
    # ---- table: poses (if loaded), state probabilities, core state as cls (0-based; -1 none)
    progress.stage("outputs")
    cols = dict(cls=core.astype(np.int16), **{f"prob_{k + 1}": prob[:, k] for k in range(nb)},
                **{a["key"]: zhat[:, i].astype(np.float32) for i, a in enumerate(C["axes"])})
    if nvar is not None:
        cols.update({a["key"] + "_noise_sd": np.sqrt(np.maximum(nvar[:, i], 0)).astype(np.float32)
                     for i, a in enumerate(C["axes"])})
    if P is not None:
        ts = np.asarray(P["t_start"]) if tt is None else tt.numpy()     # (in the latent job's frame, with the maps)
        po = P["poses"]
        fit = po["fit"] if "fit" in po else (po["maxprob"] if "maxprob" in po else np.ones(n, np.float32))
        cols.update(rot=po["rot"].astype(np.float32), tilt=po["tilt"].astype(np.float32),
                    psi=po["psi"].astype(np.float32), shift_x_a=ts[:, 0].astype(np.float32),
                    shift_y_a=ts[:, 1].astype(np.float32), fit=np.asarray(fit).astype(np.float32))
        if hh is not None:
            cols["half"] = hh.astype(np.uint8)
        if copy is not None:        # one row per (uid, copy) at its image, as SymExpand / Class3D copies
            if "celCopy" not in P["src"].parts:
                cols["copy"] = copy.astype(np.int16)
            _write_results(project, job, P["src"], np.asarray(P["img"]), cols)
        else:
            _write_results(project, job, P["src"], np.arange(n), cols)
    else:
        if copy is not None:
            cols.update(copy=copy.astype(np.int16), **({} if hh is None else {"half": hh.astype(np.uint8)}))
        project.table(job, "particles").write(dict(uid=C["uid"][rows], **cols),
                                              movie if movie is not None else np.zeros(n, np.int64))
    # ---- the route: G along it, the motion of the models' bodies and (a linear model) the chains' density
    prof = route_profile(L, zhat[use])
    if PR is not None and prof:
        PR["route"] = route_data(PR, prof, route_frames)
    tag = f"{job.name} · {C['latent'].name} · {n:,} particles · {d}D · {s.temperature_k:g} K"
    if cinfo is not None:
        tag = (f"{job.name} · {C['latent'].name} · {n:,} symmetry copies of {cinfo['particles']:,} particles · {d}D · "
               f"{s.temperature_k:g} K")
    landscape_figure(job.out("landscape.png"), L, C["axes"], tag)
    states_figure(job.out("states.png"), L, rec_rows, kt, tag)       # (two states or more: one has nothing to compare)
    if prof and nb >= 2:                    # one state: the route is the landscape itself (the page draws it)
        route_figure(job.out("route.png"), prof, None if PR is None else PR.get("route"), C["axes"], tag)
    # ---- summary and report
    table = []
    for k, b in enumerate(L["basins"]):
        row = dict(cls=k + 1, particles=b["core_particles"], share=round(b["core_particles"] / max(n, 1), 4),
                   population=round(b["population"], 4),
                   population_err=None if b["population_err"] is None else round(b["population_err"], 4),
                   population_halves=[round(x, 4) for x in b.get("population_halves") or []],
                   population_boot_range=None if b.get("population_boot_range") is None else
                   [round(x, 4) for x in b["population_boot_range"]],
                   dG_kT=round(b["dG_kT"], 3), dG_err_kT=None if b["dG_err_kT"] is None else round(b["dG_err_kT"], 3),
                   dG_kcal=b["dG_kcal"], dG_err_kcal=b["dG_err_kcal"],
                   centre=[round(x, 3) for x in b["centre"]], resolution_a=None)
        if rec_rows[k] is not None:
            rr = rec_rows[k]
            row.update(resolution_a=rr["resolution_a"], resolution_solvent_mask_a=rr["resolution_a"],
                       resolution_unmasked_a=rr.get("resolution_unmasked_a"),
                       resolution_interp_a=rr.get("resolution_interp_a"), fsc_file=rr.get("fsc_file"))
        table.append(row)
    sad = [dict(a=x["a"] + 1, b=x["b"] + 1, G_kT=round(x["G_kT"], 3),
                G_err_kT=None if x.get("G_err_kT") is None else round(x["G_err_kT"], 3),
                barrier_from_a_kT=round(x["barrier_from_a_kT"], 3), barrier_from_b_kT=round(x["barrier_from_b_kT"], 3),
                barrier_from_a_err_kT=None if x["barrier_from_a_err_kT"] is None else round(x["barrier_from_a_err_kT"], 3),
                barrier_from_b_err_kT=None if x["barrier_from_b_err_kT"] is None else round(x["barrier_from_b_err_kT"], 3),
                point=[round(v, 3) for v in x["point"]],
                point_err=None if x.get("point_err") is None else [round(v, 3) for v in x["point_err"]])
           for x in L["saddles"]]
    obs = [dict(a=x["a"] + 1, b=x["b"] + 1, barrier_from_a_kT=round(x["barrier_from_a_kT"], 3),
                barrier_from_b_kT=round(x["barrier_from_b_kT"], 3)) for x in (L["observed_barriers"] or [])] or None
    summ = dict(latent=C["latent"].name, latent_kind=C["kind"], particles=int(n), used=int(len(use)), dims=d,
                axes=C["axes"], left_out=C["left_out"], noise_source=C["noise_source"],
                pass_check=C.get("pass_check"), deconvolved=L["deconvolved"], smoothing=L["smooth"]["smooth"],
                grid=L["grid"].to_dict(), temperature_k=s.temperature_k, kt_kcal=round(kt, 5),
                classes=nb, class_table=table, states=nb, saddles=sad,
                class_table_note=CLASS_TABLE_NOTE,
                core_probability=s.core_probability,
                tree=[dict(a=x["a"] + 1, b=x["b"] + 1, G_kT=round(x["G_kT"], 3)) for x in L["tree"]],
                route=dr["route"], directed=dr["directed"], first=dr["first"], direction_reason=dr["reason"],
                linear_order=L["order"] is not None,
                frames=[dict(kind=f["kind"], label=f["label"], point=[round(v, 3) for v in f["point"]],
                             file=f["file"]) for f in route_frames],
                observed_barriers=obs, reference_state=L["reference_state"] + 1 if nb else None,
                uncertainty=L.get("uncertainty"), sensitivity=_sensitivity_1based(L.get("sensitivity")),
                state_maps=[None if r is None else {k_: v for k_, v in r.items() if k_ != "fsc"} for r in rec_rows],
                verdict=verdict(L, rec_rows, None, axis_label=_along(C["axes"]),
                                **({} if cinfo is None else dict(unit="symmetry copies"))),
                assumptions=ASSUMPTIONS, equilibrium_note=EQUILIBRIUM_NOTE, no_arrow_note=NO_ARROW_NOTE,
                class3d=cmp_, seconds=0.0, warnings=warnings, version=2)
    if cinfo is not None:
        summ["copies"] = cinfo
    if PR is not None:
        summ["presence"] = PR
    if clf is not None and any(r is not None for r in rec_rows):   # state maps below the loaded box (GPU memory)
        from .refinecore import reduced_box_note, reduced_box_summary
        reduced_box_summary(summ, reduced_box_note(clf))
    # the half-set record of the states' reconstructions (none: the maps are the latent model's, nothing to assess)
    if any(r is not None for r in rec_rows) and P is not None:
        from . import validation as vl
        best_ = [r_["resolution_a"] for r_ in rec_rows if r_ is not None and r_.get("resolution_a")]
        vl.attach(project, job, summ, log=log, resolution_a=min(best_) if best_ else None, box_a=clf.box_a,
                  qj=P["qj"], pj=P["pj"], src=P["src"], half=hh_r, history=P.get("history"), fixed=True,
                  **({} if copy is None else dict(img=np.asarray(P["img"]))),
                  start=vl.start_info(project, kind="no reference"),
                  selection="FSC is selection-dependent: the states' cores come from coordinates of a latent model "
                            f"solved on both half sets together; {vl.CLASS_ADVICE}.")
    else:
        from .validation import not_assessed
        not_assessed(summ, "No reconstruction of the states' particles was made: the state maps are the latent model's "
                           "maps at the basins' centres, which have no half-set FSC of their own.")
    with open(job.out("landscape.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(dict(grid=L["grid"].to_dict(), G=np.round(L["G"], 4).tolist(),
                                 G_obs=np.round(L["G_obs"], 4).tolist(),
                                 G_sd=None if L["G_boot"] is None else np.round(L["G_boot"].std(0), 4).tolist(),
                                 labels=L["labels"].tolist(), path=L["path"], axes=C["axes"], route_profile=prof,
                                 points=np.round(zhat[use][:: max(1, len(use) // 20000)], 3).tolist())), f)
    with open(job.out("report.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(dict(summary=summ, basins=_basins_1based(L["basins"]), saddles=sad,
                                 smoothing=L["smooth"])), f)
    # the models of the states: one model-fitting path, Model along a motion on this job's states (queued, it starts
    # when this job has finished)
    if with_model and len(dr["route"]) >= 2:
        summ["models_job"], note = queue_state_models(project, job, s, log)
        if note:
            summ["models_note"] = note
    elif with_model:
        log("[pathway] one state: no motion to fit models along (the presence of the chains is measured)")
    summ["seconds"] = round(time.time() - t0, 1)
    if ses is not None:
        ses.clf = None
    return _jsonable(summ)


def set_anchor(project, job, anchor_state: int = 0, anchor_chain: str = "", anchor_chain_end: str = "first") -> dict:
    """The direction of a finished StatePathway job's route from the user's anchor, recomputed from its summary (no
    GPU, nothing else changes): anchor_state = a state the user says comes first (an end of the route; 0 clears),
    or anchor_chain + anchor_chain_end = the end state with that chain's density comes first / last. The anchor is
    kept in the job's parameters, so a rerun keeps it. Returns {route, directed, first, reason}."""
    job = project.job(job)
    if job.type != "StatePathway" or job.status != "finished":
        raise ValueError(f"{job.name}: a finished StatePathway job")
    if anchor_chain_end not in ("first", "last"):
        raise ValueError(f"anchor_chain_end {anchor_chain_end!r}: first or last")
    summ = dict(project.summary_of(job) or {})
    route = [int(x) for x in summ.get("route") or []]
    anchor_state = int(anchor_state or 0)
    if anchor_state and anchor_state not in [r["cls"] for r in summ.get("class_table") or []]:
        raise ValueError(f"state {anchor_state}: no such state")
    thr = float(job.params.get("occupancy_threshold", StatePathwaySettings.occupancy_threshold))
    nb = int(summ.get("states") or 0)
    presence = presence_of(summ.get("presence") or summ.get("models"), thr)
    basins = [dict(number=k + 1) for k in range(nb)]
    dr = direction([x - 1 for x in route], basins, anchor_state, presence, (anchor_chain or "").strip(),
                   anchor_chain_end)
    project.set_params(job, anchor_state=anchor_state, anchor_chain=(anchor_chain or "").strip(),
                       anchor_chain_end=anchor_chain_end)
    summ.update(route=dr["route"], directed=dr["directed"], first=dr["first"], direction_reason=dr["reason"])
    project.write_summary(job, summ)
    return dr


# ================================================================================================ older jobs
EXTRAS_VERSION = 1


def extras_dir(project, job) -> str:
    return os.path.join(project.root, "data", f"{project.job(job).id:03d}", "statepath")


def _path_coordinates(path_pdb: str) -> np.ndarray:
    """Every model's atom coordinates of a multi-model PDB file written by modelmorph.write_models_pdb, (F, N, 3)."""
    out, cur = [], []
    with open(path_pdb, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("ENDMDL"):
                out.append(np.asarray(cur, np.float64))
                cur = []
            elif ln.startswith(("ATOM", "HETATM")):
                try:
                    cur.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
                except ValueError:
                    continue
    if cur:
        out.append(np.asarray(cur, np.float64))
    n = min(len(x) for x in out) if out else 0
    return np.stack([x[:n] for x in out]) if out else np.zeros((0, 0, 3))


def extras(project, job, log=print) -> dict:
    """What a StatePathway job of an older version lacks, computed from its own files (CPU, no GPU, nothing of the job
    changed): the landscape again with every replica's and half's own boundaries (honest population and dip errors),
    the sensitivity to the job's choices, the verdict, the route profile; with models: chain names (from the model's
    source entry), presence on the states' reconstructions in zones of each state's own model, state-to-state changes
    against the fit's own, named bodies, chains within their bodies, the bodies' motion and (linear model) the chains'
    density along the route; the route and changes figures. Written to data/NNN/statepath/ (extras.json, route.png,
    changes.png and their plot.json)."""
    from .jobspec import settings_of
    from .modelval import _jsonable
    job = project.job(job)
    summ = dict(project.summary_of(job) or {})
    s = settings_of(job, StatePathwaySettings)
    out_dir = extras_dir(project, job)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    lj = project.job(job.params["latent"])
    C = coordinates(project, lj, s, log)
    axes = summ.get("axes") or C["axes"]
    t = project.table(job, "particles").read()
    uid = np.asarray(t["uid"], np.int64)
    n = len(uid)
    zhat = np.stack([np.asarray(t[a["key"]], np.float64) for a in axes], 1)
    nvar = None
    if all(a["key"] + "_noise_sd" in t for a in axes):
        nvar = np.stack([np.asarray(t[a["key"] + "_noise_sd"], np.float64) ** 2 for a in axes], 1)
    if C.get("copy") is None:
        row, ok = _match(uid, C["uid"])
    else:                                       # symmetry copies: rows by (uid, copy)
        from .jobs import match_rows
        if "copy" not in t:
            raise ValueError(f"{C['latent'].name} holds symmetry copies but {job.name}'s table has no copy column")
        row = match_rows(C["uid"], C["copy"], uid, np.asarray(t["copy"], np.int64))
        ok = row >= 0
        row = np.where(ok, row, 0)
    if "half" in t:
        half = np.asarray(t["half"], np.int64)
    elif C["half"] is not None:
        half = np.where(ok, np.asarray(C["half"])[row] - 1, 0)
    else:
        half = None if C.get("copy") is None else _uid_halves(uid, s.seed)
    movie = np.asarray(t["movie"], np.int64)
    zh = zh_var = None
    if C["zh"] is not None and ok.all():
        zh = np.asarray(C["zh"])[row]
        zh_var = None if C.get("zh_var") is None else np.asarray(C["zh_var"])[row]
        if zh_var is not None:
            zh, zh_var, _ = unshrink(zh, zh_var)
    finite = np.isfinite(zhat).all(1)
    if nvar is not None:
        finite &= np.isfinite(nvar).all(1) & (nvar < 1e6 - 1).all(1)
    use = np.flatnonzero(finite)
    log(f"[pathway] {job.name}: the landscape again from its {n:,} particles ({len(use):,} used)")
    L = landscape(zhat[use], None if nvar is None else nvar[use], None if half is None else half[use], movie[use],
                  n_grid=s.grid, deconvolve_noise=nvar is not None and bool(summ.get("deconvolved", True)),
                  min_barrier=s.min_barrier_kt, min_population=s.min_population, n_boot=s.bootstrap, seed=s.seed,
                  zh=None if zh is None else zh[use], zh_var=None if zh_var is None else zh_var[use], log=log)
    if abs(float(L["smooth"]["smooth"]) - float(summ.get("smoothing") or 0)) > 1e-9:
        log(f"[pathway] note: smoothing {L['smooth']['smooth']:g} here, {summ.get('smoothing')} in the job")
    nb = len(L["basins"])
    kt = kt_kcal(s.temperature_k)
    old = {r["cls"]: r for r in summ.get("class_table") or []}
    table = []
    for k, b in enumerate(L["basins"]):
        o = old.get(k + 1, {})
        table.append(dict(cls=k + 1, particles=o.get("particles"),
                          share=None if o.get("particles") is None else round(o["particles"] / max(n, 1), 4),
                          population=round(b["population"], 4),
                          population_err=None if b["population_err"] is None else round(b["population_err"], 4),
                          population_halves=[round(x, 4) for x in b.get("population_halves") or []],
                          population_boot_range=None if b.get("population_boot_range") is None else
                          [round(x, 4) for x in b["population_boot_range"]],
                          population_in_job=o.get("population"), population_err_in_job=o.get("population_err"),
                          dG_kT=round(b["dG_kT"], 3), dG_err_kT=None if b["dG_err_kT"] is None else round(b["dG_err_kT"], 3),
                          dG_kcal=round(b["dG_kT"] * kt, 3), resolution_a=o.get("resolution_a"),
                          centre=[round(x, 3) for x in b["centre"]]))
    sad = [dict(a=x["a"] + 1, b=x["b"] + 1, G_kT=round(x["G_kT"], 3),
                barrier_from_a_kT=round(x["barrier_from_a_kT"], 3), barrier_from_b_kT=round(x["barrier_from_b_kT"], 3),
                barrier_from_a_err_kT=None if x["barrier_from_a_err_kT"] is None else round(x["barrier_from_a_err_kT"], 3),
                barrier_from_b_err_kT=None if x["barrier_from_b_err_kT"] is None else round(x["barrier_from_b_err_kT"], 3),
                point=[round(v, 3) for v in x["point"]],
                point_err=None if x.get("point_err") is None else [round(v, 3) for v in x["point_err"]])
           for x in L["saddles"]]
    obs = [dict(a=x["a"] + 1, b=x["b"] + 1, barrier_from_a_kT=round(x["barrier_from_a_kT"], 3),
                barrier_from_b_kT=round(x["barrier_from_b_kT"], 3)) for x in (L["observed_barriers"] or [])] or None
    same = nb == int(summ.get("states") or 0)
    prof = route_profile(L, zhat[use])
    rec_rows = [None if not (old.get(k + 1) or {}).get("resolution_a") else dict(resolution_a=old[k + 1]["resolution_a"])
                for k in range(nb)]
    ex = dict(version=EXTRAS_VERSION, job=job.name, made=time.strftime("%Y-%m-%d %H:%M:%S"),
              states=nb, same_states=same, class_table=table, saddles=sad, observed_barriers=obs,
              uncertainty=L.get("uncertainty"), sensitivity=_sensitivity_1based(L.get("sensitivity")),
              smoothing=L["smooth"]["smooth"], route_profile=prof, assumptions=ASSUMPTIONS,
              class_table_note=CLASS_TABLE_NOTE)
    M = None
    mo = summ.get("models") or {}
    if mo and same:
        try:
            M = _model_extras(project, job, s, summ, C, L, log)
        except Exception as e:                              # noqa: BLE001 - the landscape part stands alone
            import traceback
            log(f"[pathway] the models' part failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            ex["models_error"] = f"{type(e).__name__}: {e}"
    ex["verdict"] = verdict(L, rec_rows, M, axis_label=_along(axes),
                            **({} if C.get("copy") is None else dict(unit="symmetry copies")))
    route_frames = [dict(label=f.get("label"), kind=f.get("kind")) for f in summ.get("frames") or []]
    if M is not None:
        if prof:
            M["route"] = route_data(M, prof, route_frames)
        ex["models"] = {k: v for k, v in M.items() if k != "motion"}
    tag = f"{job.name} · {C['latent'].name} · {n:,} particles · {len(axes)}D · {s.temperature_k:g} K (recomputed)"
    if prof and nb >= 2:
        route_figure(os.path.join(out_dir, "route.png"), prof, None if M is None else M.get("route"), axes, tag)
        ex["route_figure"] = project.rel(os.path.join(out_dir, "route.png"))
    if M is not None and changes_figure(os.path.join(out_dir, "changes.png"), M, L, tag):
        ex["changes_figure"] = project.rel(os.path.join(out_dir, "changes.png"))
    if job.params.get("class3d") not in (None, "", 0) and nb:
        try:
            prob = np.stack([np.asarray(t[f"prob_{k + 1}"], np.float32) for k in range(nb)], 1)
            ex["class3d"] = compare_classes(project, project.job(job.params["class3d"]), uid, prob,
                                            np.asarray(t["cls"], np.int64), log,
                                            copy=np.asarray(t["copy"], np.int64) if C.get("copy") is not None else None)
        except (KeyError, ValueError) as e:
            log(f"[pathway] Class3D comparison not made: {e}")
    ex["seconds"] = round(time.time() - t0, 1)
    tmp = os.path.join(out_dir, f"extras.json.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_jsonable(ex), f)
    pathmap.replace(tmp, os.path.join(out_dir, "extras.json"))
    log(f"[pathway] {job.name}: extras written ({ex['seconds']:.0f} s)")
    return ex


def _model_extras(project, job, s, summ, C, L, log=print) -> dict:
    """The models' part of extras() from the job's model files (states' models, path.pdb, model_trace.json)."""
    from . import modelmorph as mm
    from . import modelval as mv
    from .modelgeom import WATER
    from .modelrefine import input_model
    mo = summ.get("models") or {}
    nb = len(L["basins"])
    contact_a = float(job.params.get("contact_a") or CONTACT_A)
    anm_a = float(job.params.get("anm_cutoff_a") or ANM_CUTOFF_A)
    md = os.path.join(job.path, "models")
    states = [mv.read_model(os.path.join(md, f"state{k + 1:02d}.cif")) if os.path.exists(os.path.join(md, f"state{k + 1:02d}.cif"))
              else None for k in range(nb)]
    path, model = mv.resolve_model(project, s, job.params.get("model_job"), log=log)
    model = input_model(mv.select_chains(model, s.chains))
    model = mv.subset(model, np.flatnonzero(~np.isin(model.resname.astype(str), WATER)))
    names = mv.source_entity_names(project, path, model.chain)
    log(f"[pathway] chain names from {os.path.basename(path)}'s source: {sum(1 for v in names.values() if v)} of "
        f"{len(names)} named")
    pl = mo.get("placement") or {}
    placed = None
    if pl.get("shift_a") is not None:
        placed = mv.moved(model, np.eye(3), np.asarray(pl["shift_a"], np.float64))
    flipped = bool(mo.get("frames_mirrored"))
    out = dict(chain_names={c: names.get(c, "") for c in sorted(set(model.chain.tolist()))},
               frames_res_a=mo.get("frames_res_a"), fit_steps=mo.get("fit_steps", 1), states=mo.get("states"))
    mean_map, mapix = latent_volume(project, C, np.zeros(len(C["axes"])))
    same_atoms = lambda a, b: a is not None and b is not None and len(a) == len(b)        # noqa: E731
    cache = {}

    def measures(key, m):
        if key not in cache:
            cache[key] = (chain_contacts(m, contact_a), buried_area(m))
        return cache[key]
    route_states = list(L["main_route"])
    steps = []
    for a, b in zip(route_states[:-1], route_states[1:]):
        if same_atoms(states[a], states[b]):
            ca_, ba_ = measures(a, states[a])
            cb_, bb_ = measures(b, states[b])
            steps.append(dict(a=a + 1, b=b + 1, **compare_structures(states[a], states[b], contact_a, anm_a,
                                                                     ba_, bb_, ca_, cb_)))
            log(f"[pathway] state {a + 1} -> {b + 1}: rms {steps[-1]['rms_a']:.2f} A")
    sf = (mo.get("start_frame") or {}).get("frame")
    frames = summ.get("frames") or []
    start = None
    if sf and sf - 1 < len(frames) and frames[sf - 1].get("kind") == "state":
        lab = frames[sf - 1].get("label") or ""
        start = int(lab.split()[-1]) - 1 if lab.split()[-1].isdigit() else None
    if start is None and route_states:
        start = route_states[0]
    floor = None
    if placed is not None and start is not None and same_atoms(placed, states[start]):
        c0, b0 = measures("input", placed)
        ck, bk = measures(start, states[start])
        floor = dict(state=start + 1, **compare_structures(placed, states[start], contact_a, anm_a, b0, bk,
                                                           c0, ck))
    out["changes"] = dict(steps=steps, floor=floor,
                          clashes=dict(input=None if placed is None else clashes(placed),
                                       states=[None if m is None else clashes(m) for m in states]),
                          note="state to state along the route; floor = the docked input model against the state the "
                               "fit started in (how much fitting alone changes these measures)")
    # presence on the states' own reconstructions, in zones of each state's own model
    cores = []
    for k in range(nb):
        p_ = job.find(f"class{k + 1:02d}_map_nomask.mrc") or job.find(f"class{k + 1:02d}_map.mrc")
        cores.append(p_ if (summ.get("class_table") or [{}] * nb)[k].get("resolution_a") and p_ else None)

    def loader(p_, k):
        def f():
            if p_ is None:
                v, ap = latent_volume(project, C, L["basins"][k]["centre"])
            else:
                v, ap = read_map(p_)
            if flipped:
                from .voltools import flip_hand
                v = np.asarray(flip_hand(v))
            return v, ap
        return f
    out["occupancy"] = core_occupancy(states, [loader(cores[k], k) for k in range(nb)], mean_map.shape, mapix, names,
                                      s.occupancy_threshold)
    out["occupancy_source"] = ("the states' reconstructions" if any(cores) else
                               "the latent model's maps at the states' centres")
    out["occupancy_varying"] = varying_chains(out["occupancy"])
    if C["kind"] == "linear":
        try:
            out["density_route"] = linear_density(project, C, states + ([placed] if placed is not None else []),
                                                  mean_map.shape, mapix, np.zeros(3), flipped)
        except Exception as e:                              # noqa: BLE001
            log(f"[pathway] density along the route not measured: {e}")
    # the bodies along the route from the path's models (the job's own domains, from model_trace.json)
    pp = os.path.join(md, "path.pdb")
    if os.path.exists(pp):
        m0 = mv.read_pdb(pp)
        xyz = _path_coordinates(pp)
        if xyz.shape[0] >= 2 and xyz.shape[1] == len(m0):
            res = mm.residue_atoms(m0)
            traj = xyz[:, res["idx"]]
            domains = None
            tp = job.find("model_trace.json")
            if tp:
                with open(tp, encoding="utf-8") as f:
                    tr = json.load(f)
                tk = [str(k) for k in tr["residues"]["key"]]
                rk = res["key"].tolist()
                if len(tk) == len(rk) and all(a.split(":", 1)[-1] == b.split(":", 1)[-1] for a, b in zip(tk, rk)):
                    # path.pdb is PDB format: two-character chain ids come back cut to one (a mitoribosome's "bb"
                    # read as "b", merged with chain b); the trace has the same residues in the same order, with
                    # the model's own chain ids
                    res = dict(res, key=np.asarray(tk), chain=np.asarray([k.split(":", 1)[0] for k in tk]))
                dmap = {k: (d - 1 if d else -1) for k, d in zip(tr["residues"]["key"], tr.get("domain") or [])}
                if dmap:
                    domains = np.asarray([dmap.get(k, -1) for k in res["key"].tolist()], int)
                    if (domains < 0).all():
                        domains = None
                    elif (domains < 0).any():
                        # the trace holds a reduced residue set on a large model: every other residue takes its
                        # nearest traced neighbour's body (the job found the bodies on all residues)
                        from scipy.spatial import cKDTree
                        known = np.flatnonzero(domains >= 0)
                        _, near = cKDTree(traj[0][known]).query(traj[0][domains < 0])
                        domains[domains < 0] = domains[known[near]]
            ana = mm.motion_analysis(traj, res, domains, 4)
            fa, fb = ana["compared"]
            bodies = [dict(domain=b["domain"], relative_to=b["relative_to"], angle_deg=round(float(b["angle_deg"]), 2))
                      for b in ana["bodies"]]
            nbod = named_bodies(ana["labels"], res, names, bodies)
            out["bodies_named"], out["split_chains"] = nbod["bodies"], nbod["split_chains"]
            out["chain_motions"] = chain_motions_in_bodies(traj, res, ana["labels"], names, fa, fb)[:40]
            out["chain_motion_reference"] = ("each chain relative to its own rigid body (the body holding most of its "
                                             "residues)")
            out["max_displacement_a"] = round(float(ana["disp0"].max()), 2)
            out["motion"] = dict(ana=ana, labels_frames=[f.get("label") for f in frames],
                                 kinds=[f.get("kind") for f in frames], points=[f.get("point") for f in frames])
            del traj, xyz
    return out


NO_ARROW_NOTE = ("The states' order along the route comes from which basins share a saddle; an equilibrium ensemble "
                 "has no arrow of time, so the order has no direction unless the user anchors one end.")


def compare_classes(project, cj, uid, prob, core, log=print, copy=None) -> dict:
    """The states against a Class3D (or any class job) of the same particles: per class, the share of its particles in
    each state's core (and unassigned), and each state's share of each class. Reported, not forced to agree. copy:
    each row's symmetry copy (a landscape over copies): matched by (uid, copy) when the class job has copies too, else
    each copy takes its particle's class."""
    try:
        tab = project.table(cj, "particles")
        t = tab.read(["uid", "cls"] + (["copy"] if copy is not None and "copy" in tab.columns else []))
    except (KeyError, OSError, ValueError) as e:
        return dict(job=cj.name, error=str(e))
    if copy is None:
        row, ok = _match(np.asarray(uid, np.int64), np.asarray(t["uid"], np.int64))
    else:
        from .jobs import match_rows
        tc = np.asarray(t["copy"], np.int64) if "copy" in t else None
        row = match_rows(t["uid"], tc, np.asarray(uid, np.int64), None if tc is None else copy)
        ok = row >= 0
    cls = np.full(len(uid), -1)
    cls[ok] = np.asarray(t["cls"], np.int64)[row[ok]]
    ks = sorted(set(cls[ok].tolist()))
    nb = prob.shape[1]
    M = np.zeros((len(ks), nb + 1), int)
    for i, c in enumerate(ks):
        m = cls == c
        for k in range(nb):
            M[i, k] = int((core[m] == k).sum())
        M[i, nb] = int((core[m] < 0).sum())
    from math import log as ln
    # normalised mutual information of class and state over the cores: I / ((H_class + H_state) / 2), the arithmetic
    # mean of the two entropies (scikit-learn's default; 0 = independent, 1 = the same partition). Not divided
    # by the smaller entropy, which reads 1 whenever one partition refines the other.
    J = M[:, :nb].astype(float)
    tot = J.sum()
    nmi = None
    if tot > 0 and nb > 1 and len(ks) > 1:
        p = J / tot
        pc, ps = p.sum(1), p.sum(0)
        mi = sum(p[i, j] * ln(p[i, j] / (pc[i] * ps[j])) for i in range(len(ks)) for j in range(nb) if p[i, j] > 0)
        hc = -sum(x * ln(x) for x in pc if x > 0)
        hs = -sum(x * ln(x) for x in ps if x > 0)
        nmi = round(mi / max(0.5 * (hc + hs), 1e-12), 4)
    # each state's core: the class holding most of it, and that share
    best = []
    for k in range(nb):
        col = J[:, k]
        if col.sum() > 0:
            i = int(col.argmax())
            best.append(dict(state=k + 1, cls=int(ks[i]) + 1, share=round(float(col[i] / col.sum()), 4)))
    log(f"[pathway] vs {cj.name}: {int(ok.sum()):,} shared particles, normalised mutual information {nmi}")
    return dict(job=cj.name, shared=int(ok.sum()), classes=[int(c) + 1 for c in ks], counts=M.tolist(),
                columns=[f"state {k + 1}" for k in range(nb)] + ["unassigned"], nmi=nmi, best_class=best,
                nmi_definition="I(class; state) / ((H(class) + H(state)) / 2) over the states' cores: 0 independent, "
                               "1 the same partition")


def dock_model(project, job, s, C, mapix, morigin, mean_map, log=print) -> dict:
    """The input model (setting `model`, else the model input's) docked once into the latent model's mean map, or
    placed by its fit job: {path, model (as read, chains chosen, no waters), placed, names, flipped (it fits the
    mirrored map), out (the summary's record: model, atoms, chains, chain_names, frames_res_a, placement, consensus,
    frames_mirrored, compared), warnings}."""
    from . import modelmorph as mm
    from . import modelval as mv
    from .modelgeom import WATER
    from .modelrefine import input_model
    warnings = []
    mj = project.job(job.params["model_job"]) if job.params.get("model_job") not in (None, "", 0) else None
    path, model = mv.resolve_model(project, s, job.params.get("model_job"), log=log)
    model = input_model(mv.select_chains(model, s.chains))
    model = mv.subset(model, np.flatnonzero(~np.isin(model.resname.astype(str), WATER)))
    names = mv.source_entity_names(project, path, model.chain)
    res_frames = float(C["filter_res_a"])
    if C["kind"] == "linear":
        res_frames = max([res_frames] + [float(a.get("display_res_a") or res_frames) for a in C["axes"]])
    out = dict(model=os.path.basename(path), atoms=int(len(model)), chains=len(set(model.chain.tolist())),
               chain_names={c: names.get(c, "") for c in sorted(set(model.chain.tolist()))}, frames_res_a=res_frames)
    flipped = False
    if mj is not None and not s.model.strip():
        shift, src = mm.model_frame_shift(project, dict(source=C["latent"]), mj, (mean_map, mapix, morigin))
        placed = mv.moved(model, np.eye(3), shift) if np.abs(shift).max() > 1e-3 else model
        flipped = bool((project.summary_of(mj) or {}).get("hand_flipped") or mv.mirrored_fit(project, mj) is not None)
        out["placement"] = dict(how=f"{mj.name}'s fit, moved into the latent maps' frame ({src})",
                                shift_a=[round(float(x), 3) for x in shift])
    else:
        from .modelfit import fit_model
        log(f"[pathway] docking {os.path.basename(path)} ({len(model):,} atoms) into the mean map ({res_frames:.1f} A)")
        r = fit_model(model, mean_map, mapix, res_frames, morigin, search="global", log=log)
        placed, flipped = r["model"], bool(r["hand_flipped"])
        out["placement"] = dict(how="global search in the mean map (Fit model)", cc=round(float(r["cc"]), 4),
                                cc_other_hand=None if r["cc_other_hand"] is None else round(float(r["cc_other_hand"]), 4),
                                confidence=r.get("confidence"), hand_flipped=flipped)
    mean_t = mean_map
    if flipped:
        from .voltools import flip_hand
        mean_t = np.asarray(flip_hand(mean_map))
        warnings.append("the model fits the mirrored map better: its density is measured in the mirrored states' maps "
                        "(the reconstructions keep their own hand)")
    out["frames_mirrored"] = flipped
    q0 = mm.fit_quality(placed, mean_t, mapix, morigin, res_frames)
    out["consensus"] = dict(cc_mask=_r(q0["cc_mask"]), q_mean=_r(q0["q_mean"]))
    log(f"[pathway] consensus fit: CC_mask {q0['cc_mask']:.3f}, Q {q0['q_mean'] if q0['q_mean'] is not None else float('nan'):.3f}")
    # other models scored the same way
    cmp_ = []
    for spec in [x.strip() for x in s.compare_models.replace(";", ",").split(",") if x.strip()]:
        try:
            from .modelfit import fit_model
            from .voltools import flip_hand
            p2 = mv.model_source(project, spec, log=log)
            m2 = input_model(mv.read_model(p2))
            m2 = mv.subset(m2, np.flatnonzero(~np.isin(m2.resname.astype(str), WATER)))
            r2 = fit_model(m2, mean_map, mapix, res_frames, morigin, search="global", log=log)
            q2 = mm.fit_quality(r2["model"], np.asarray(flip_hand(mean_map)) if r2["hand_flipped"] else mean_map,
                                mapix, morigin, res_frames)
            cmp_.append(dict(model=spec, atoms=int(len(m2)), cc=round(float(r2["cc"]), 4), cc_mask=_r(q2["cc_mask"]),
                             q_mean=_r(q2["q_mean"]), hand_flipped=bool(r2["hand_flipped"])))
            log(f"[pathway] {spec}: fit cc {r2['cc']:.3f}, CC_mask {q2['cc_mask']:.3f}")
        except Exception as e:                                  # noqa: BLE001 - a comparison, not the job
            cmp_.append(dict(model=spec, error=str(e)[:300]))
    if cmp_:
        out["compared"] = [dict(model=os.path.basename(path), cc=out["placement"].get("cc"),
                                cc_mask=out["consensus"]["cc_mask"], q_mean=out["consensus"]["q_mean"], main=True)] + cmp_
    return dict(path=path, model=model, placed=placed, names=names, flipped=flipped, mean_t=mean_t, out=out,
                warnings=warnings)


def state_presence(project, job, s, C, L, mapix, morigin, mean_map, state_maps, rec_rows, log=print) -> dict:
    """Which chains' density each state's map holds, measured with ONE placement: the input model docked into the mean
    map (dock_model) and put unchanged into every state's map (its own reconstruction, else the latent model's map at
    the state's centre), each low-passed to the latent maps' resolution so a chain that moves a few A keeps its zone.
    Per state and chain (core_occupancy, the same model for every state): the mean density in the chain's zone over the
    median chain's (level), relative to the chain's highest level, present / absent (the occupancy_threshold rule, which
    anchor_chain reads); and chainsupport.measure's atom inclusion at the state map's contour, CC and verdict. No model
    is fitted per state: the models of the states are a Model along a motion job on this pathway (queued by the job).
    The summary's `presence`."""
    from dataclasses import replace
    import torch
    from .elastic import lowpass
    D = dock_model(project, job, s, C, mapix, morigin, mean_map, log)
    out, placed, flipped = D["out"], D["placed"], D["flipped"]
    if project is not None and getattr(job, "path", None):     # the page shows it in each state's map (state_scene)
        try:
            from . import modelval as mv
            md = os.path.join(job.path, "models")
            os.makedirs(md, exist_ok=True)
            mv.write_cif(os.path.join(md, "docked.cif"), placed, "docked", names=D["names"])
            out["file"] = project.rel(os.path.join(md, "docked.cif"))
            out["file_frame"] = DOCKED_FRAME
        except (OSError, ValueError) as e:
            log(f"[pathway] the docked model was not written: {e}")
    res_f = float(out["frames_res_a"])
    nb = len(L["basins"])
    core = []
    for k in range(nb):
        p_ = job.find(f"class{k + 1:02d}_map_nomask.mrc") or job.find(f"class{k + 1:02d}_map.mrc")
        core.append(p_ if rec_rows[k] is not None and p_ else None)
    support = [None] * nb

    def loader(p_, k):
        def f():
            if p_ is None:
                v, ap = np.asarray(state_maps[k], np.float32), mapix
            else:
                v, ap = read_map(p_)
            if flipped:
                from .voltools import flip_hand
                v = np.asarray(flip_hand(v))
            v = lowpass(torch.as_tensor(np.asarray(v, np.float32)), float(ap), max(res_f, 2.0 * float(ap))).numpy()
            try:                                    # (the same box-centre shift core_occupancy applies)
                from . import chainsupport as cs
                sh = frame_centre(v.shape, ap) - frame_centre(D["mean_t"].shape, mapix)
                mk = replace(placed, xyz=np.asarray(placed.xyz, np.float64) + sh[None])
                support[k] = cs.measure(v, mk, float(ap), (0.0, 0.0, 0.0), res_f, q=False, log=lambda *a, **k_: None)
            except Exception as e:                  # noqa: BLE001 - inclusion is shown beside the level, not the rule
                log(f"[pathway] state {k + 1}: atom inclusion not measured: {type(e).__name__}: {e}")
            return v, ap
        return f
    occ = core_occupancy([placed] * nb, [loader(core[k], k) for k in range(nb)], D["mean_t"].shape, mapix, D["names"],
                         s.occupancy_threshold)
    for c, v in occ.items():
        rows = [None if S_ is None else next((x for x in S_["chains"] if x["chain"] == c), None) for S_ in support]
        v["inclusion"] = [None if x is None else x.get("inclusion") for x in rows]
        v["cc"] = [None if x is None else x.get("cc") for x in rows]
        v["support"] = [None if x is None else x.get("verdict") for x in rows]
    out["occupancy"] = occ
    out["occupancy_source"] = (("the states' reconstructions" if any(core) else
                                "the latent model's maps at the states' centres")
                               + f", low-passed to {res_f:.1f} A, in zones of the docked input model (one placement)")
    out["occupancy_varying"] = varying_chains(occ)
    out["contours"] = [None if S_ is None else S_.get("contour") for S_ in support]
    for k in range(nb):
        gone = [c for c, v in occ.items() if v["present"][k] is False and any(v["present"])]
        log(f"[pathway] state {k + 1}: " + (f"absent {', '.join(gone[:12])}" if gone else "every chain's density there"))
    if C["kind"] == "linear":                      # the chains' density along the route, exactly
        try:
            out["density_route"] = linear_density(project, C, [placed], D["mean_t"].shape, mapix, morigin, flipped)
        except Exception as e:                      # noqa: BLE001 - a figure's data, not the job
            log(f"[pathway] density along the route not measured: {e}")
    out["warnings"] = D["warnings"]
    return out


DOCKED_FRAME = ("the latent model's maps (frames/), mirrored when frames_mirrored; coordinates in A from the map's first "
                "voxel (origin 0)")


def write_latent_state(project, job, k: int, vmap, mapix: float, grid, warnings: list, log=print,
                       why: str | None = None) -> str:
    """classNN_map.mrc of a state without a reconstruction of its own: the latent model's map at its centre. grid = the
    other states' reconstructions (box, pixel size, header origin): the map is resampled onto it (Fourier, about the
    centre voxel) and gets their origin, so every state's map is in one frame (a region job's reconstructions carry the
    region's origin) - ModelMorph's frames and the presence measurement read them alike; None: as the latent maps.
    why: why the core was not reconstructed (modes.group_skip: too few particles, or all in one half set)."""
    p = job.out(f"class{k + 1:02d}_map.mrc")
    if grid is None:
        project.write_mrc(p, vmap, mapix)
        return p
    from .voltools import resample
    b_, apix_r, origin = grid
    v, _ = resample(np.asarray(vmap, np.float32), mapix, apix_r, int(b_), dev="cpu")
    project.write_mrc(p, v.numpy(), apix_r, origin_a=origin)
    msg = (f"state {k + 1} has no reconstruction of its own ({why or 'too few core particles'}): its map is the latent "
           "model's at its centre (no half maps, so a Model along a motion on the states is not cross-validated)")
    warnings.append(msg)
    log(f"[pathway] {msg}")
    return p


STATE_MODEL_KEYS = ("elastic_weight", "iters", "rigid_bodies")    # the pathway's fit settings its models job takes


def queue_state_models(project, job, s, log=print) -> tuple:
    """The models of the states: a Model along a motion job on this pathway's states (their reconstructions along the
    route), queued now to run when this job has finished, with this job's model, chains and fit settings. (job name,
    None); (None, why) where no job could be made (a cluster node makes none) - the why goes into the summary
    (models_note), so the page says it, and into the log."""
    from . import modelmorph as mm
    try:
        if getattr(project, "remote", False):
            raise RuntimeError("this job ran on a cluster node, which makes no jobs")
        extra = {k: getattr(s, k) for k in STATE_MODEL_KEYS}
        new = mm.queue_states_job(project, job, job.params.get("model_job"), s.model, s.chains, extra)
        log(f"[pathway] the models of the states: {new.name} queued (Model along a motion on this job's states)")
        return new.name, None
    except Exception as e:                          # noqa: BLE001 - the pathway stands without its models
        why = (f"The models of the states were not queued ({e}): use Models of the states on this job's page to "
               "make the Model along a motion job.")
        log(f"[pathway] {why}")
        return None, why


def varying_chains(occ: dict, threshold: float = 0.75, n: int = 30) -> list:
    """Chains whose density is not the same in every state: present in some states and not others, or a relative level
    below threshold in some state; most absent first."""
    rows = []
    for c, v in occ.items():
        rel = [x for x in (v.get("relative") or []) if x is not None]
        pres = [x for x in (v.get("present") or []) if x is not None]
        if not rel:
            continue
        if min(rel) < threshold or (pres and len(set(pres)) > 1):
            rows.append(dict(chain=c, name=v.get("name", ""), relative=v.get("relative"), level=v.get("level"),
                             present=v.get("present"), min=round(float(min(rel)), 3)))
    rows.sort(key=lambda x: x["min"])
    return rows[:n]


def linear_density(project, C: dict, models: list, shape, apix: float, origin, flipped: bool) -> dict:
    """The chains' mean density along the route of a linear latent model, exactly: zones of the union of the given
    models (each chain where it sits in any state, so a chain that moves keeps its zone), zone means of the mean map and
    of each chosen mode (x its sd) -> density_coefficients. In the hand the models sit in."""
    from dataclasses import replace
    from .latent import PROVIDERS
    from .modelval import atom_fields
    from .voltools import flip_hand
    ms = [m for m in models if m is not None]
    if not ms:
        return {}
    u = replace(ms[0], **{f: np.concatenate([getattr(m, f) for m in ms]) for f in atom_fields(ms[0])})
    mean, basis, sd, _mask, _ap = PROVIDERS["Modes3D"]._arrays(project, C["latent"])
    bs = [float(sd[k - 1]) * np.asarray(basis[k - 1], np.float32) for k in C["modes"]]
    if flipped:
        mean = np.asarray(flip_hand(mean))
        bs = [np.asarray(flip_hand(b)) for b in bs]
    zones = chain_zones(u, np.asarray(mean).shape, apix, origin)
    coef = density_coefficients(mean, bs, zones)
    return dict(coefficients={c: [float(f"{x:.6g}") for x in v] for c, v in coef.items()}, modes=list(C["modes"]),
                zones="each chain's atoms in every state's model and the input (3 A)",
                note="m_c(z) = m_c0 + sum_k z_k m_ck exactly for a linear model; a value below zero means the model's "
                     "map is below zero in that chain's zone: extrapolation past where it is physical")


def model_frame_files(project, job, route_frames, mirrored_maps=None) -> list:
    """The route's frame files the models are drawn with (project-relative): frames/frame_NN.mrc, or with
    mirrored_maps (the frames mirrored, as the fit used them) frames/frame_NN_mirrored.mrc written from them."""
    if mirrored_maps is None:
        return [f["file"] for f in route_frames]
    out = []
    for f, (v, apix, _o) in zip(route_frames, mirrored_maps):
        p = os.path.join(project.root, f["file"]).replace(".mrc", "_mirrored.mrc")
        project.write_mrc(p, np.asarray(v), apix, "float16")
        out.append(project.rel(p))
    return out


def is_mirrored(project, job) -> bool:
    """Whether a StatePathway job's models sit in the mirrored frames: its summary says so (frames_mirrored), or -
    jobs made before it said - the warning it wrote, or its model job's fit was hand-flipped."""
    s = project.summary_of(job) or {}
    M = s.get("models") or s.get("presence") or {}
    if "frames_mirrored" in M:
        return bool(M["frames_mirrored"])
    if any("fits the mirrored map better" in str(w) for w in s.get("warnings") or []):
        return True
    pl = M.get("placement") or {}
    if "hand_flipped" in pl:
        return bool(pl["hand_flipped"])
    mj = (job.params or {}).get("model_job")
    if mj not in (None, "", 0):
        try:
            mjj = project.job(mj)
            from .modelval import mirrored_fit
            return bool((project.summary_of(mjj) or {}).get("hand_flipped") or mirrored_fit(project, mjj) is not None)
        except KeyError:
            return False
    return False


def model_view_frames(project, job) -> dict:
    """The frame maps the page shows the models in. A job that wrote its mirrored frames lists them in
    model_trace.json; an older job whose models sit in the mirrored frames gets them made now in its data folder
    (data/NNN/model_frames/, a cache: deleting it costs one rebuild). {maps: [project-relative paths], mirrored}."""
    import json as _json
    from .voltools import flip_hand
    tr_path = job.find("model_trace.json")
    if not tr_path or not os.path.exists(tr_path):
        raise ValueError(f"{job.name} has no models along the route")
    with open(tr_path, encoding="utf-8") as f:
        maps = list(_json.load(f).get("frame_maps") or [])
    if not is_mirrored(project, job) or all(m.endswith("_mirrored.mrc") for m in maps):
        return dict(maps=maps, mirrored=bool(maps) and all(m.endswith("_mirrored.mrc") for m in maps))
    d = os.path.join(job.data_path, "model_frames")
    os.makedirs(d, exist_ok=True)
    out = []
    for m in maps:
        src = os.path.join(project.root, m)
        dst = os.path.join(d, os.path.basename(m).replace(".mrc", "_mirrored.mrc"))
        if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
            v, apix = read_map(src)
            project.write_mrc(dst, np.asarray(flip_hand(v)), apix, "float16")
        out.append(project.rel(dst))
    return dict(maps=out, mirrored=True)


def _mrc_shape_apix(path: str) -> tuple:
    import mrcfile
    with mrcfile.open(path, permissive=True, header_only=True) as f:
        h = f.header
        return (int(h.nz), int(h.ny), int(h.nx)), float(f.voxel_size.x)


def state_scene(project, job, k: int) -> dict:
    """What the page's 3D view shows for state k (1-based): the state's map - its reconstruction, else the latent
    model's map at its centre - and the model that sits in it, on one grid, so the viewer draws them together.

    The model is the state's own (models/stateNN.cif of a job that fitted one per state), else the input model docked
    once into the latent model's mean map (models/docked.cif, DOCKED_FRAME). When the model fits the mirrored map
    (is_mirrored) the map is shown mirrored (flip_hand, as the fit used it); a model in the latent maps' frame is moved
    onto the reconstruction's grid by the difference of the box centres (core_occupancy's rule). What is made here (a
    mirrored map, a moved model) is cached in data/NNN/statepath_view/ and made again when its source is newer.
    {state, map, map_file, kind (reconstruction | latent), mirrored, resolution_a, model, model_file, model_how, note}:
    project-relative paths; model None when the job kept no model."""
    from . import modelval as mv
    from .voltools import flip_hand
    summ = project.summary_of(job) or {}
    table = summ.get("class_table") or []
    row = next((r for r in table if r.get("cls") == k), None)
    if row is None:
        raise ValueError(f"{job.name} has states 1 to {len(table)}: no state {k}")
    rec = job.find(f"class{k:02d}_map.mrc")
    lat = os.path.join(job.path, "frames", f"state{k:02d}_latent.mrc")
    src = rec or (lat if os.path.exists(lat) else None)
    if src is None:
        raise ValueError(f"{job.name}: no map of state {k} (classNN_map.mrc or frames/stateNN_latent.mrc)")
    kind = "reconstruction" if rec and row.get("resolution_a") else "latent"
    mirrored = is_mirrored(project, job)
    vd = os.path.join(job.data_path, "statepath_view")

    def fresh(dst, *srcs):
        return os.path.exists(dst) and all(os.path.getmtime(dst) >= os.path.getmtime(x) for x in srcs if x)
    shown = src
    if mirrored:
        os.makedirs(vd, exist_ok=True)
        shown = os.path.join(vd, os.path.basename(src).replace(".mrc", "_mirrored.mrc"))
        if not fresh(shown, src):
            v, ap = read_map(src)
            project.write_mrc(shown, np.asarray(flip_hand(v)), ap, "float16")
    out = dict(state=k, map=project.rel(shown), map_file=project.rel(src), kind=kind, mirrored=mirrored,
               resolution_a=row.get("resolution_a"), model=None, model_file=None, model_how=None, note=None)
    # the model and the frame its coordinates are in: "shown" (the shown map's array, origin 0) or "latent"
    M = summ.get("models") or {}
    PR = summ.get("presence") or {}
    mfile, frame, how, lat_ref = None, None, None, None
    st = next((x for x in M.get("states") or [] if x.get("state") == k), None)
    if st and st.get("file") and os.path.exists(os.path.join(project.root, st["file"])):
        mfile = os.path.join(project.root, st["file"])
        if st.get("refined") and kind == "reconstruction":
            frame, how = "shown", f"state {k}'s model, refined against its reconstruction"
        else:
            fi = (st.get("frame") or 0) - 1
            fr = (summ.get("frames") or [])
            lat_ref = os.path.join(project.root, fr[fi]["file"]) if 0 <= fi < len(fr) else (lat if os.path.exists(lat) else None)
            frame, how = "latent", f"state {k}'s model, fitted into the latent model's map at the state's centre"
    elif PR.get("file") and os.path.exists(os.path.join(project.root, PR["file"])):
        mfile = os.path.join(project.root, PR["file"])
        fr0 = summ.get("frames") or []         # (every latent map is on the mean map's grid)
        lat_ref = os.path.join(project.root, fr0[0]["file"]) if fr0 else (lat if os.path.exists(lat) else None)
        frame, how = "latent", "the input model docked once into the latent model's mean map (the same placement in every state)"
    if mfile is None:
        out["note"] = ("This job kept no model for its states." + (f" The models of the states are in {summ['models_job']}."
                                                                   if summ.get("models_job") else ""))
        return out
    shift = np.zeros(3)
    if frame == "latent" and lat_ref and os.path.exists(lat_ref) and shown != lat_ref:
        sh_s, ap_s = _mrc_shape_apix(shown)
        sh_l, ap_l = _mrc_shape_apix(lat_ref)
        shift = frame_centre(sh_s, ap_s) - frame_centre(sh_l, ap_l)
    org = np.asarray(mv._origin(shown, _mrc_shape_apix(shown)[1]), float)
    shift = shift + org
    view_model = mfile
    if np.abs(shift).max() > 1e-3:
        os.makedirs(vd, exist_ok=True)
        view_model = os.path.join(vd, f"state{k:02d}_model.cif")
        if not fresh(view_model, mfile, shown):
            m = mv.read_model(mfile)
            mv.write_cif(view_model, mv.moved(m, np.eye(3), shift), f"state{k:02d}")
    out.update(model=project.rel(view_model), model_file=project.rel(mfile), model_how=how)
    return out


def read_map(path):
    from .maputil import read_mrc
    return read_mrc(path)


def _r(x, nd: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


# ================================================================================================ figures
def landscape_figure(path: str, L: dict, axes: list, title_: str):
    from .plotstyle import themed
    themed(_draw_landscape)(path, L, axes, title_)


def _draw_landscape(path, L, axes, title_):
    from .plotstyle import T, grid_y, plt, title, top
    g = L["grid"]
    d = len(g.n)
    G = np.where(L["G"] >= G_CAP, np.nan, L["G"])
    if d == 1:
        x = g.axes()[0]
        fig, ax = plt.subplots(1, 1, figsize=(8.0, 4.2))
        fig.subplots_adjust(left=0.09, right=0.98, top=top(fig, 0.8), bottom=0.13)
        sd = L["G_boot"].std(0) if L["G_boot"] is not None else None
        lab = L["labels"]
        top_ = np.nanmax(G[np.isfinite(G)]) if np.isfinite(G).any() else 1.0
        ylim = (-0.6, min(G_CAP, top_ + 0.8))
        for k in range(int(lab.max()) + 1 if (lab >= 0).any() else 0):
            m = lab == k
            # a filled band, not axvspan: the page's interactive figure draws rectangles as opaque bars
            ax.fill_between(x, ylim[0], ylim[1], where=m, color=T.series[k % len(T.series)], alpha=0.10, lw=0)
            b = L["basins"][k]
            ax.text(b["minimum"][0], b["G_min_kT"] - 0.35, f"{k + 1}", ha="center", va="top", color=T.ink, fontsize=11,
                    fontweight="bold")
        Go = np.where(L["G_obs"] >= G_CAP, np.nan, L["G_obs"])
        ax.plot(x, Go - np.nanmin(Go), lw=1.2, ls="--", color=T.ink3, label="measured coordinates (no deconvolution)")
        if sd is not None:
            ax.fill_between(x, G - sd, G + sd, color=T.series[0], alpha=0.25, lw=0, label="± 1 sd (micrograph bootstrap)")
        ax.plot(x, G, lw=2.0, color=T.series[0], label="G(z), noise deconvolved")
        for h, (wh, ls) in enumerate(zip(L["w_half"], (":", "-."))):
            gh = -np.log(np.maximum(wh, 1e-300))
            gh = np.where(gh - gh.min() >= G_CAP, np.nan, gh - gh.min())
            ax.plot(x, gh, lw=1.0, ls=ls, color=T.series[2], alpha=0.9, label=f"half set {h + 1}, fitted alone")
        for s in L["saddles"]:
            ax.plot(s["point"][0], s["G_kT"], marker="v", ms=7, color=T.accent, ls="none")
        ax.set_xlabel(axes[0]["label"] + " (prior sd units)")
        ax.set_ylabel("G / kT")
        ax.set_ylim(*ylim)
        grid_y(ax)
        ax.legend(fontsize=7.5, loc="upper center", ncol=2)
    else:
        X, Y = g.axes()[0], g.axes()[1]
        Gs = G if d == 2 else np.nanmin(np.where(np.isnan(G), np.inf, G), axis=tuple(range(2, d)))
        Gs = np.where(np.isinf(Gs), np.nan, Gs) if d > 2 else Gs
        along = len(L["path"] or []) >= 2         # one state has no path: no empty "along the path" panel
        if along:
            fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
            fig.subplots_adjust(left=0.07, right=0.97, top=top(fig, 0.8), bottom=0.12, wspace=0.28)
        else:
            fig, axs = plt.subplots(1, 1, figsize=(6.4, 4.8), squeeze=False)
            axs = axs[0]
            fig.subplots_adjust(left=0.12, right=0.95, top=top(fig, 0.8), bottom=0.12)
        ax = axs[0]
        im = ax.contourf(X, Y, Gs.T, levels=np.arange(0, min(G_CAP, np.nanmax(Gs) + 0.5), 0.5), cmap=T.density.reversed())
        ax.contour(X, Y, Gs.T, levels=np.arange(0, min(G_CAP, np.nanmax(Gs) + 0.5), 1.0), colors=[T.ink3], linewidths=0.4)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label="G / kT" + (" (lowest over the other dimensions)" if d > 2 else ""))
        if along:
            p = np.asarray(L["path"])
            ax.plot(p[:, 0], p[:, 1], color=T.accent, lw=1.8, label="minimum free-energy path")
        for k, b in enumerate(L["basins"]):
            ax.plot(b["minimum"][0], b["minimum"][1], marker="o", ms=6, color=T.series[k % len(T.series)], ls="none")
            ax.text(b["minimum"][0], b["minimum"][1], f" {k + 1}", color=T.ink, fontsize=11, fontweight="bold")
        for s in L["saddles"]:
            ax.plot(s["point"][0], s["point"][1], marker="x", ms=7, color=T.accent, ls="none")
        ax.set_xlabel(axes[0]["label"])
        ax.set_ylabel(axes[1]["label"])
        ax.set_title("Free energy (deconvolved)")
        if along:
            a2 = axs[1]
            p = np.asarray(L["path"])
            s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            idx = [int(np.argmin(((g.points() - q) ** 2).sum(1))) for q in p]
            gp = L["G"].ravel()[idx]
            a2.plot(s_, gp, lw=2.0, color=T.series[0])
            if L["G_boot"] is not None:
                sd = L["G_boot"].reshape(len(L["G_boot"]), -1)[:, idx].std(0)
                a2.fill_between(s_, gp - sd, gp + sd, color=T.series[0], alpha=0.25, lw=0)
            a2.set_xlabel("distance along the path")
            a2.set_ylabel("G / kT")
            grid_y(a2)
            a2.set_title("Along the path")
    title(fig, "Free-energy landscape", title_)
    fig.savefig(path)
    plt.close(fig)


def states_figure(path: str, L: dict, rec_rows: list, kt: float, title_: str) -> bool:
    """The states side by side (populations, ratios, the core maps' resolutions). One state has nothing to set side by
    side: no file, False (the page's state table says it)."""
    if len(L.get("basins") or []) < 2:
        return False
    from .plotstyle import themed
    themed(_draw_states)(path, L, rec_rows, kt, title_)
    return True


def _draw_states(path, L, rec_rows, kt, title_):
    from .plotstyle import T, grid_y, plt, title, top
    B = L["basins"]
    res = [r["resolution_a"] if r else np.nan for r in rec_rows]
    with_res = bool(np.isfinite(np.asarray(res, float)).any())     # (no empty "not reconstructed" panel)
    fig, axs = plt.subplots(1, 3 if with_res else 2, figsize=(11.5 if with_res else 8.0, 3.8))
    fig.subplots_adjust(left=0.06 if with_res else 0.08, right=0.98, top=top(fig, 0.8), bottom=0.15, wspace=0.35)
    x = np.arange(1, len(B) + 1)
    cols = [T.series[k % len(T.series)] for k in range(len(B))]
    axs[0].bar(x, [b["population"] * 100 for b in B], yerr=[(b["population_err"] or 0) * 100 for b in B],
               color=cols, ecolor=T.ink2, capsize=3)
    for k, b in enumerate(B):
        if len(b.get("population_halves") or []) == 2:
            axs[0].plot([k + 0.8, k + 1.2], [b["population_halves"][0] * 100, b["population_halves"][1] * 100],
                        ls="none", marker="o", ms=3, color=T.ink)
    p0 = max(b["population"] for b in B)
    rat = [b["population"] / p0 for b in B]
    rer = [r * (b["dG_err_kT"] or 0.0) for r, b in zip(rat, B)]       # d(ratio) = ratio x d(ln ratio)
    axs[1].errorbar(x, rat, yerr=rer, ls="none", marker="o", color=T.series[0], capsize=3)
    axs[1].set_ylim(0, 1.15)
    if with_res:
        axs[2].bar(x, res, color=cols)
        axs[2].set_title("Core map resolution (Å)")
        axs[2].set_xlabel("state")
    axs[0].set_title("Population (%)")
    axs[0].set_xlabel("state")
    axs[1].set_title("Ratio to the largest state")
    axs[1].set_ylabel("ratio")
    axs[1].set_xlabel("state")
    for a in axs:
        a.set_xticks(x)
        grid_y(a)
    title(fig, "States", title_)
    fig.savefig(path)
    plt.close(fig)


def changes_figure(path: str, M: dict, L: dict, title_: str) -> bool:
    """The changes between the states as a figure of the panels that have something to show (changes_panels); none
    (one state, or no chain whose density or position changes): no file is written and False is returned."""
    if not changes_panels(M):
        return False
    from .plotstyle import themed
    themed(_draw_changes)(path, M, L, title_)
    return True


def changes_panels(M: dict | None) -> list:
    """The panels of the changes figure that hold data: "density" (chains whose density changes between the states),
    "steps" (state-to-state changes of the models) and "chains" (chains moving within their rigid body). A panel
    without data is left out (an empty axis with a note in it read as a broken figure)."""
    M = M or {}
    out = []
    if [v for v in M.get("occupancy_varying") or [] if isinstance(v, dict) and v.get("level")]:
        out.append("density")
    if (M.get("changes") or {}).get("steps"):
        out.append("steps")
    if M.get("chain_motions"):
        out.append("chains")
    return out


def _chain_label(c: str, name: str, n: int = 18) -> str:
    return c + (" " + name[:n] if name else "")


def _draw_changes(path, M, L, title_):
    """Presence of the chains whose density changes (each state's own reconstruction, in zones of its own model; cells
    drawn as they are, no interpolation), each step's change against the fit's own (noise floor), and the chains that
    move within their rigid body - each only when it has data (changes_panels)."""
    from .plotstyle import T, grid_y, plt, title, top
    kinds = changes_panels(M)
    ratios = {"density": 1.1, "steps": 1.0, "chains": 1.0}
    fig, axs = plt.subplots(1, len(kinds), figsize=(1.0 + 3.8 * len(kinds), 4.4), squeeze=False,
                            gridspec_kw=dict(width_ratios=[ratios[k] for k in kinds]))
    fig.subplots_adjust(left=0.1 if len(kinds) > 1 else 0.22, right=0.98, top=top(fig, 0.8), bottom=0.2, wspace=0.55)
    ax_of = dict(zip(kinds, axs[0]))
    if "density" in ax_of:
        ax = ax_of["density"]
        rows = [v for v in M.get("occupancy_varying") or [] if isinstance(v, dict) and v.get("level")][:14]
        names = [_chain_label(v["chain"], v.get("name", "")) for v in rows]
        mat = np.array([[np.nan if x is None else max(x, 0.0) for x in v["level"]] for v in rows], float)
        im = ax.imshow(mat, aspect="auto", cmap=T.density, vmin=0, vmax=1.2, interpolation="nearest")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xticks(range(mat.shape[1]))
        ax.set_xticklabels([str(k + 1) for k in range(mat.shape[1])])
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label="density / the typical chain's")
        for i, v in enumerate(rows):
            for k, pr in enumerate(v.get("present") or []):
                if pr is False:
                    ax.text(k, i, "absent", ha="center", va="center", fontsize=6.5, color=T.ink)
        ax.set_title(f"Chain density per state ({M.get('occupancy_source') or 'maps'})"[:60])
        ax.set_xlabel("state")
    if "steps" in ax_of:
        ax = ax_of["steps"]
        ch = M.get("changes") or {}
        steps, floor = ch.get("steps") or [], ch.get("floor")
        lab = [f"{x['a']}→{x['b']}" for x in steps] + (["fit alone"] if floor else [])
        rms = [x["rms_a"] for x in steps] + ([floor["rms_a"]] if floor else [])
        spr = [x["spring_rms_a"] for x in steps] + ([floor["spring_rms_a"]] if floor else [])
        xx = np.arange(len(lab))
        cols = [T.series[0]] * len(steps) + ([T.ink3] if floor else [])
        ax.bar(xx - 0.2, rms, width=0.4, color=cols, label="rms of all atoms")
        ax.bar(xx + 0.2, spr, width=0.4, color=[T.series[1]] * len(steps) + ([T.ink3] if floor else []),
               label="rms change of a 15 Å spring")
        ax.set_xticks(xx)
        ax.set_xticklabels(lab, fontsize=8)
        ax.set_ylabel("Å")
        ax.legend(fontsize=7)
        grid_y(ax)
        ax.set_title("State to state (grey: the fit alone)")
    if "chains" in ax_of:
        ax = ax_of["chains"]
        top_ = (M.get("chain_motions") or [])[:10]
        ax.barh(range(len(top_))[::-1], [c["angle_deg"] for c in top_], color=T.series[0])
        ax.set_yticks(range(len(top_))[::-1])
        ax.set_yticklabels([_chain_label(c["chain"], c["name"], 14) + f" (body {c['body']}, "
                            f"{100 * c['share_in_body']:.0f} %)" for c in top_], fontsize=7)
        ax.set_xlabel("turn within its body (°, a lower bound)")
        ax.set_title("Chains moving within their body")
    title(fig, "What changes between the states", title_)
    fig.savefig(path)
    plt.close(fig)


def route_figure(path: str, prof: dict, route: dict | None, axes: list, title_: str):
    from .plotstyle import themed
    themed(_draw_route)(path, prof, route, axes, title_)


def _draw_route(path, prof, route, axes, title_):
    """Along the route, on one x: the free energy (deconvolved, its bootstrap sd, the measurements' own density
    dashed; the states' basins shaded, frames marked), the rigid bodies' turn from the first frame (lower bounds),
    and for a linear latent model the chains' density (extrapolated stretches shaded)."""
    from .plotstyle import T, grid_y, plt, title, top
    mo = (route or {}).get("motion")
    de = (route or {}).get("density")
    n_ = 1 + bool(mo) + bool(de)
    hr = [1.35] + [1.0] * (n_ - 1)
    fig, axs = plt.subplots(n_, 1, figsize=(8.6, 2.5 + 2.1 * n_), sharex=True, gridspec_kw=dict(height_ratios=hr),
                            squeeze=False)
    axs = axs[:, 0]
    fig.subplots_adjust(left=0.1, right=0.86 if mo else 0.97, top=top(fig, 0.8), bottom=0.08 + 0.02 * (3 - n_),
                        hspace=0.18)
    x = np.asarray(prof["x"], float)
    G = np.asarray([np.nan if v is None else v for v in prof["G"]], float)
    ax = axs[0]
    top_ = float(np.nanmax(G)) if np.isfinite(G).any() else 1.0
    ylim = (-0.5, min(G_CAP, top_ + 0.8))
    st = np.asarray(prof["state"])
    for k in sorted(set(st.tolist()) - {0}):
        m = st == k
        ax.fill_between(x, ylim[0], ylim[1], where=m, color=T.series[(k - 1) % len(T.series)], alpha=0.10, lw=0)
    rng_ = prof.get("data_range")
    if rng_:
        for a_, b_ in ((x.min(), rng_[0]), (rng_[1], x.max())):
            if b_ > a_:
                ax.fill_between([a_, b_], ylim[0], ylim[1], color=T.ink3, alpha=0.12, lw=0)
    if prof.get("G_obs"):
        Go = np.asarray([np.nan if v is None else v for v in prof["G_obs"]], float)
        ax.plot(x, Go - np.nanmin(Go), lw=1.1, ls="--", color=T.ink3, label="measured coordinates (no deconvolution)")
    if prof.get("G_sd"):
        sd = np.asarray(prof["G_sd"], float)
        ax.fill_between(x, G - sd, G + sd, color=T.series[0], alpha=0.25, lw=0, label="± 1 sd (bootstrap)")
    ax.plot(x, G, lw=2.0, color=T.series[0], label="free energy, noise deconvolved")
    for f in prof.get("frames") or []:
        gx = float(np.interp(f["x"], x[np.isfinite(G)], G[np.isfinite(G)])) if np.isfinite(G).any() else 0.0
        if f["kind"] == "state":
            ax.plot(f["x"], gx, marker="o", ms=6, color=T.series[(f["state"] - 1) % len(T.series)], ls="none")
            # (above the minimum: below it, the lowest state's number sat on the x axis' ticks)
            ax.text(f["x"], gx + 0.35, str(f["state"]), ha="center", va="bottom", fontsize=11, fontweight="bold",
                    color=T.ink)
        else:
            ax.errorbar([f["x"]], [gx], xerr=[f.get("x_err") or 0.0], marker="v", ms=7, color=T.accent, ls="none",
                        capsize=3)
    ax.set_ylim(*ylim)
    ax.set_ylabel("G / kT")
    ax.set_title("Particle density along the route (as a free energy)")
    grid_y(ax)
    ax.legend(fontsize=7.5, loc="upper center", ncol=3)
    i = 1
    fx = [f["x"] for f in (mo or {}).get("frames") or []]
    if mo:
        a2 = axs[i]
        i += 1
        for j, b in enumerate(mo["bodies"]):
            if b["relative_to"].startswith("the map frame"):
                continue
            nm = ", ".join(c["chain"] for c in b.get("chains") or [])[:28]
            a2.plot(fx, b["angle_deg"], marker="o", ms=4, lw=1.6, color=T.series[j % len(T.series)],
                    label=f"body {b['body']}" + (f" ({nm})" if nm else ""))
        a3 = a2.twinx()
        a3.plot(fx, mo["residues"]["disp_p90_a"], lw=1.2, ls="--", color=T.ink3, marker="s", ms=3,
                label="residues, 90th percentile")
        a3.set_ylabel("displacement (Å)")
        a2.set_ylabel("turn from frame 1 (°)")
        a2.set_title(f"The model's bodies along the route (fitted at {(route or {}).get('frames_res_a') or 0:.0f} Å; "
                     f"lower bounds)")
        grid_y(a2)
        h1, l1 = a2.get_legend_handles_labels()
        h2, l2 = a3.get_legend_handles_labels()
        a2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    if de:
        a4 = axs[i]
        vals = [np.asarray(c["values"], float) for c in de["chains"]]
        lo = min(0.0, min(float(v.min()) for v in vals)) - 0.1 if vals else -0.1
        hi = max(1.2, max(float(v.max()) for v in vals) + 0.1) if vals else 1.2
        for a_, b_ in de.get("outside_data") or []:
            a4.fill_between([a_, b_], lo, hi, color=T.ink3, alpha=0.12, lw=0)
        for a_, b_ in de.get("below_zero") or []:
            a4.fill_between([a_, b_], lo, hi, color=T.accent, alpha=0.10, lw=0)
        for j, (c, v) in enumerate(zip(de["chains"], vals)):
            a4.plot(x, v, lw=1.5, color=T.series[j % len(T.series)], label=_chain_label(c["chain"], c["name"], 16))
        a4.plot([x.min(), x.max()], [1.0, 1.0], lw=0.8, color=T.ink3)
        a4.plot([x.min(), x.max()], [0.0, 0.0], lw=0.8, color=T.ink3, ls=":")
        a4.set_ylim(lo, hi)
        a4.set_ylabel("density / typical chain")
        a4.set_title("Chain density in the latent maps (shaded: extrapolated)")
        grid_y(a4)
        a4.legend(fontsize=7, loc="upper left", ncol=2)
    for f in fx:
        for a_ in axs[1:]:
            a_.axvline(f, lw=0.5, color=T.ink3, alpha=0.5)
    axs[-1].set_xlabel((axes[0]["label"] + " (prior sd units)") if prof.get("kind") == "coordinate"
                       else "distance along the minimum free-energy path")
    title(fig, "Along the route", title_)
    fig.savefig(path)
    plt.close(fig)


# ================================================================================================ registry
def state_pathway_job(project, latent, model_job=None, class3d=None, s: StatePathwaySettings = None, label: str = ""):
    """latent: a Modes3D / ModeMaps / Manifold3D job; model_job: optional Fit model / Refine model job holding the model
    in the consensus map; class3d: optional class job of the same particles to compare the states with."""
    from .jobspec import params_of
    from .modelval import is_pdb_id
    s = s or StatePathwaySettings()
    lj = project.job(latent)
    if lj.type not in LATENT_TYPES:
        raise ValueError(f"{lj.name}: the landscape needs a Modes3D, ModeMaps or Manifold3D job")
    vj = project.job(lj.params["modes3d"]) if lj.type == "ModeMaps" else lj
    # (a Modes3D over symmetry copies - a SymExpand's poses - gives a landscape over the copies: state_pathway)
    from .tomo_class2d import is_tomo
    if is_tomo(project, vj) and (s.reconstruct or s.noise == "posterior"):
        raise ValueError(f"{vj.name} is over subtomogram particles (tilt stacks): the landscape runs on its stored "
                         f"coordinates and their posterior sd (noise auto), with the states' maps from its model (mean "
                         f"+ modes) - set reconstruct off; a state's map from its tilt stacks: a Select of its class, "
                         f"then TomoReconstructParticle")
    if s.noise not in ("auto", "posterior", "stored"):
        raise ValueError(f"noise {s.noise!r}: auto, posterior or stored")
    from .jobspec import refuse
    if vj.type == "Manifold3D" and s.noise != "auto":                 # (its latent's own spread: noise never read)
        refuse(f"noise {s.noise}: a Manifold3D job's landscape uses the spread its fit stored (z_sd), "
               "whatever this setting says - leave noise auto")
    if s.anchor_chain_end not in ("first", "last"):
        raise ValueError(f"anchor_chain_end {s.anchor_chain_end!r}: first or last")
    if not 1 <= int(s.dims) <= 3:
        raise ValueError(f"dims {s.dims}: 1 to 3")
    parse_modes(s.modes)
    params, ins = dict(params_of(s), latent=lj.id), [lj]
    if model_job not in (None, "", 0):
        mj = project.job(model_job)
        params["model_job"] = mj.id
        ins.append(mj)
    if class3d not in (None, "", 0):
        cj = project.job(class3d)
        params["class3d"] = cj.id
        ins.append(cj)
    m = s.model.strip()
    tag = (m.upper() if is_pdb_id(m) else os.path.splitext(os.path.basename(m))[0]) if m else ""
    return project.new_job("StatePathway", params, ins, label or f"on{lj.id:03d}" + (f"_{tag}" if tag else ""))


@logged
def run_state_pathway(project, job, log=print) -> dict:
    from .jobspec import settings_of
    from .modelval import _jsonable
    job = project.job(job)
    s = settings_of(job, StatePathwaySettings)
    summ = state_pathway(project, job, s, log=log)
    try:
        from .engine import release_cache
        release_cache()
    except Exception:                                   # noqa: BLE001
        pass
    project.set_status(job, "finished", _jsonable(summ))
    return summ


def key(s: dict) -> str:
    if not s.get("states"):
        return ""
    t = s.get("class_table") or []
    out = f"{s['states']} state{'s' if s['states'] != 1 else ''} · " + " / ".join(
        f"{r['population'] * 100:.0f} %" for r in t[:4])
    if s.get("route") and len(s["route"]) > 1:
        out += " · " + " – ".join(map(str, s["route"])) + (" →" if s.get("directed") else "")
    return out + warn_mark(s)


def spec():
    """The StatePathway entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    from .modelval import MODEL_JOBS
    return JobSpec("StatePathway", "the free-energy landscape of a latent model's reproducible coordinates (measurement "
                   "noise deconvolved, errors from micrograph bootstrap and the half sets), its basins as states with "
                   "populations and free energies, the saddles and the minimum free-energy path between them, maps and "
                   "models of the states along the path and what changes between them; an order of the states, and a "
                   "direction only from the user's anchors",
                   StatePathwaySettings,
                   (Input("latent", LATENT_TYPES, doc="the latent model: a Modes3D (or one of its ModeMaps) or a "
                                                       "Manifold3D job"),
                    Input("model_job", MODEL_JOBS, optional=True, require=("model",), doc="a job holding the model fitted to the consensus "
                                                                     "map; or the model setting"),
                    Input("class3d", ("Class3D", "HeteroRefine"), optional=True,
                          doc="a 3D classification of the same particles: its classes compared with the states")),
                   state_pathway_job, run_state_pathway, key=key,
                   figures=("route.png", "landscape.png", "states.png", "changes.png"),
                   holds=("poses", "map", "halves", "classes"),   # poses: only those it wrote (jobinputs.pathway_poses)
                   particles_from="latent")    # (its states split the latent job's particles: their images)


def _main(argv=None):
    """python -m celeris.statepath extras ROOT JOB: extras() of an older job, in a process of its own (the page's
    request); its log beside its output in data/NNN/statepath/extras.log, a failure in extras.err."""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3 or argv[0] != "extras":
        print("usage: python -m celeris.statepath extras ROOT JOB")
        return 2
    from .project import Project
    prj = Project(argv[1])
    job = prj.job(argv[2])
    d = extras_dir(prj, job)
    os.makedirs(d, exist_ok=True)
    err = os.path.join(d, "extras.err")
    if os.path.exists(err):
        os.remove(err)
    try:
        extras(prj, job, log=lambda *a, **k: print(*a, flush=True))
    except Exception as e:                                  # noqa: BLE001 - recorded for the page
        import traceback
        with open(err, "w", encoding="utf-8") as f:
            f.write(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")
        traceback.print_exc()
        return 1
    return 0


def start_extras(project, job) -> dict:
    """Start extras() for a job in a process of its own (once: a running one is reported). {status, ...}"""
    import subprocess
    import sys
    job = project.job(job)
    st = extras_status(project, job, data=False)
    if st["status"] in ("running", "not_needed"):
        return st
    d = extras_dir(project, job)
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ)
    env["CELERIS_DEVICE"] = "cpu"
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = pkg + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with open(os.path.join(d, "extras.log"), "w", encoding="utf-8") as log_:
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        p = subprocess.Popen([sys.executable, "-m", "celeris.statepath", "extras", project.root, str(job.id)],
                             stdout=log_, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=child_env(env),
                             start_new_session=True)
    with open(os.path.join(d, "extras.pid"), "w", encoding="utf-8") as f:
        f.write(str(p.pid))
    return dict(status="running", pid=p.pid)


def extras_status(project, job, data: bool = True) -> dict:
    """A job's extras as the page reads them (never computed here): not_needed (a job made with them), ready (+ data),
    running (+ the log's last lines), failed (+ error) or none."""
    job = project.job(job)
    summ = project.summary_of(job) or {}
    if int(summ.get("version") or 1) >= 2:
        return dict(status="not_needed")
    d = extras_dir(project, job)
    pid = None
    try:
        with open(os.path.join(d, "extras.pid"), encoding="utf-8") as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        pass
    alive = False
    if pid:
        from .project import is_process_alive          # (not os.kill(pid, 0): on Windows that TerminateProcess-es it)
        alive = is_process_alive(pid)
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:     # a zombie (ended, not reaped) is not running
                alive = alive and f.read().split()[2] != "Z"
        except (OSError, IndexError):
            pass
    tail = []
    try:
        with open(os.path.join(d, "extras.log"), encoding="utf-8", errors="replace") as f:
            tail = f.read().splitlines()[-6:]
    except OSError:
        pass
    if alive:
        return dict(status="running", log=tail)
    if os.path.exists(os.path.join(d, "extras.err")):
        with open(os.path.join(d, "extras.err"), encoding="utf-8", errors="replace") as f:
            return dict(status="failed", error=f.read()[:4000], log=tail)
    p = os.path.join(d, "extras.json")
    if os.path.exists(p):
        if not data:
            return dict(status="ready")
        with open(p, encoding="utf-8") as f:
            return dict(status="ready", data=json.load(f))
    return dict(status="none")


if __name__ == "__main__":
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    raise SystemExit(_main())
