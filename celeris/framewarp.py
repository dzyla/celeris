# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reference-based frame warp for single particles (Polish `warp`): one smooth displacement field per micrograph,
fitted to the particles against their own half maps, on top of MotionCtf's patch motion; each particle's own track is
then a residual about that field, so a weak particle borrows from its neighbours.

The field: d(x, y, t) (Å) = tensor-product natural spline through n x n nodes over the micrograph (tomo_warp's spatial
weights) x T knots over the movie (the same spline in frame number), control values V (n * n, T, 2), the patch motion's
smooth counterpart at the resolution the map reaches (Warp's and M's image warp; Tegunov & Cramer 2019, Tegunov et al.
2021). Per particle and frame the data enter through a correlation surface

    S_bn(d) = Re sum_k G_bnk exp(2 pi i k.d),    G_bnk = X_bnk conj(C_k P_bk) a_nk / s2_nk x hw_k

the Polish log-likelihood (frame weights a / s2) as a function of the shift, tabulated once on a local grid (a separable
DFT: `surfaces`) and read by bicubic interpolation in the optimiser: the same phase ramps as `tomo_warp.TiltTerms.cross`,
~100 x less memory and time per evaluation (RELION's Bayesian polishing tabulates its correlations the same way). One
amplitude alpha per micrograph in closed form (profile likelihood).

Half sets: by default each half set gets its own field, from its own particles against its own half map, so nothing
fitted on one half moves the particles of the other (`per_half`). Grid sizes: a finer grid (n, then T) is kept when
particles left out of the fit gain likelihood (`select_field`: folds within a half set, as tomo_warp.fit_field); no
field at all when even the coarsest one gains nothing, so a field the data do not support stays exactly zero.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import _lbfgs
from .tomo_warp import field_weights, node_px, spline_weights


# ------------------------------------------------------------------------------------------------ correlation surfaces
def surface_grid(range_a: float, step_a: float, dev) -> torch.Tensor:
    """The shifts (Å) of a surface's axis, symmetric about 0 (an odd number, 0 included)."""
    m = max(1, int(math.ceil(range_a / step_a)))
    return torch.arange(-m, m + 1, device=dev, dtype=torch.float32) * step_a


def surfaces(G: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """S (..., P, P) on the grid g (P,) Å, rows dy, columns dx, of spectra G (..., Ky, Kx) with frequencies ky (Ky,),
    kx (Kx,) in 1/Å: S(dx, dy) = Re sum G exp(2 pi i (kx dx + ky dy)), as a separable DFT."""
    Ex = torch.exp(2j * math.pi * g[:, None].to(kx.dtype) * kx[None])              # (P, Kx)
    Ey = torch.exp(2j * math.pi * g[:, None].to(ky.dtype) * ky[None])              # (P, Ky)
    return (Ey @ (G @ Ex.T)).real


def rectangle(bi: int, box_a: float, res_a: float, dev):
    """Row and column indices of a half spectrum (bi, bi // 2 + 1) inside the square around |k| <= 1 / res_a, and their
    frequencies (1/Å): (rows, cols, ky, kx)."""
    K = min(bi // 2 - 1, int(math.ceil(box_a / res_a)))
    rows = torch.cat([torch.arange(0, K + 1, device=dev), torch.arange(bi - K, bi, device=dev)])
    cols = torch.arange(0, K + 1, device=dev)
    ky = torch.cat([torch.arange(0, K + 1, device=dev), torch.arange(-K, 0, device=dev)]).float() / box_a
    kx = cols.float() / box_a
    return rows, cols, ky, kx


class FrameTerms:
    """One micrograph's particles for the field and track fits: S (N, n, P, P) on the grid g (Å), S_lo the same at low
    resolution (the first steps of a fit, larger capture range), positions xy (N, 2) px of a frame of `shape` (ny, nx),
    half (N,), power P (N,) = sum wl a |C P|^2 (the likelihood's term in alpha^2)."""

    def __init__(self, S: torch.Tensor, g: torch.Tensor, xy, shape: tuple, half, P: torch.Tensor | None = None,
                 S_lo: torch.Tensor | None = None):
        self.S, self.g, self.S_lo = S, g, S if S_lo is None else S_lo
        self.xy = np.asarray(xy, np.float64).reshape(-1, 2)
        self.shape = tuple(shape)
        self.half = np.asarray(half)
        self.P = P
        self.N, self.n = S.shape[0], S.shape[1]
        self.range_a = float(g[-1])

    def alpha(self, sel=None) -> float:
        """The amplitude maximising alpha C(0) - alpha^2 P / 2 (clamped to 0.2 .. 3; 1 without P)."""
        if self.P is None:
            return 1.0
        s = torch.as_tensor(np.arange(self.N) if sel is None else sel, device=self.S.device)
        c0 = self.S[s, :, self.S.shape[2] // 2, self.S.shape[3] // 2].sum()
        return float(torch.clamp(c0 / self.P[s].sum().clamp_min(1e-30), 0.2, 3.0))

    def cross(self, d: torch.Tensor, sel=None, low: bool = False) -> torch.Tensor:
        """S_bn(d_bn) (m, n) for displacements d (m, n, 2) Å of the particles sel (index tensor; None: all)."""
        S = self.S_lo if low else self.S
        if sel is not None:
            S = S[sel]
        m, n = S.shape[:2]
        q = (d / self.range_a).reshape(m * n, 1, 1, 2).to(S.dtype)
        v = F.grid_sample(S.reshape(m * n, 1, S.shape[2], S.shape[3]), q, mode="bicubic", padding_mode="border",
                          align_corners=True)
        return v.reshape(m, n)


def build_terms(batches, bi: int, box_a: float, band: torch.Tensor, wl_full: torch.Tensor, a_full: torch.Tensor, xy,
                shape: tuple, half, res_a: float, range_a: float = 6.0, step_a: float = 0.0, lo_res_a: float = 0.0,
                dev=None) -> FrameTerms:
    """The terms of one micrograph from its batches (j, X (B, n, bi, bh), ref C P (B, bi, bh)): wl_full (n, bi, bh)
    likelihood weights (zero outside the band `band`, (bi, bh) bool), a_full the frame amplitudes a_n(k) (n, bi, bh)."""
    dev = dev or band.device
    step = step_a or max(0.2, res_a / 8)
    g = surface_grid(range_a, step, dev)
    rows, cols, ky, kx = rectangle(bi, box_a, res_a, dev)
    W = (wl_full * band[None])[:, rows][:, :, cols]                                 # (n, Ky, Kx)
    pw = (wl_full * a_full * band[None]).sum(0)                                     # (bi, bh)
    if lo_res_a:
        r2, c2, ky2, kx2 = rectangle(bi, box_a, lo_res_a, dev)
        lo = (ky2[:, None] ** 2 + kx2[None] ** 2) <= (1.0 / lo_res_a) ** 2
        W2 = (wl_full * band[None])[:, r2][:, :, c2] * lo[None]
    Ss, Sl, Ps = [], [], []
    for _j, X, ref in batches:
        G = X[:, :, rows][:, :, :, cols] * ref[:, rows][:, :, cols].conj()[:, None] * W[None]
        Ss.append(surfaces(G, ky, kx, g).cpu())
        del G
        if lo_res_a:
            G2 = X[:, :, r2][:, :, :, c2] * ref[:, r2][:, :, c2].conj()[:, None] * W2[None]
            Sl.append(surfaces(G2, ky2, kx2, g).cpu())
            del G2
        Ps.append(((ref.abs() ** 2) * pw[None]).sum((1, 2)).cpu())
        X = ref = None                  # (the batch's spectra go before the next batch is made)
    S = torch.cat(Ss).to(dev)
    return FrameTerms(S, g, xy, shape, half, torch.cat(Ps).to(dev), torch.cat(Sl).to(dev) if lo_res_a else None)


# ------------------------------------------------------------------------------------------------ the field
def time_weights(n_frames: int, T: int, dev=None) -> torch.Tensor:
    """(n_frames, T): frame values of a natural spline through T knots, uniform in frame number."""
    u = np.arange(n_frames) / max(n_frames - 1, 1)
    return torch.as_tensor(spline_weights(u, T), dtype=torch.float32, device=dev)


def field_values(V: np.ndarray, n: int, T: int, xy: np.ndarray, shape: tuple, n_frames: int) -> np.ndarray:
    """Displacements (m, n_frames, 2) Å of the field (n, T, V (n * n, T, 2)) at pixels xy (m, 2)."""
    W = field_weights(xy, shape, n)
    Wt = spline_weights(np.arange(n_frames) / max(n_frames - 1, 1), T)
    return np.einsum("mN,NTx,fT->mfx", W, np.asarray(V, np.float64), Wt)


def regrid(V: np.ndarray, n0: int, T0: int, n1: int, T1: int, shape: tuple) -> np.ndarray:
    """The field (n0, T0, V) on the grid (n1, T1): exact when the new grid is finer (grids up to 3 x 3; larger ones
    interpolate it)."""
    W = field_weights(node_px(shape, n1), shape, n0)
    Wt = spline_weights(np.linspace(0, 1, T1) if T1 > 1 else np.array([0.5]), T0)
    return np.einsum("MN,NTx,tT->Mtx", W, np.asarray(V, np.float64), Wt)


def fit_grid(tt: FrameTerms, n: int, T: int, sel: np.ndarray, start: np.ndarray | None = None, sigma_a: float = 2.0,
             sigma_mean_a: float = 10.0, iters: int = 30, alpha: float | None = None) -> np.ndarray:
    """Control values V (n * n, T, 2) Å maximising alpha sum_b sum_n S_bn(d(x_b, n)) of the particles sel (indices) minus
    the priors: |V - its mean over the nodes|^2 / (2 sigma_a^2), |mean|^2 / (2 sigma_mean_a^2). First on the low-resolution
    surfaces, then on the full ones."""
    dev = tt.S.device
    s = torch.as_tensor(sel, device=dev)
    W = torch.as_tensor(field_weights(tt.xy[sel], tt.shape, n), dtype=torch.float32, device=dev)
    Wt = time_weights(tt.n, T, dev)
    a = tt.alpha(sel) if alpha is None else alpha
    V0 = np.zeros((n * n, T, 2), np.float32) if start is None else np.asarray(start, np.float32)
    V = torch.tensor(V0, device=dev, requires_grad=True)
    for low in ((True, False) if tt.S_lo is not tt.S else (False,)):
        opt = torch.optim.LBFGS([V], lr=1.0, max_iter=iters, tolerance_grad=1e-7, tolerance_change=1e-9,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            d = torch.einsum("mN,NTx,fT->mfx", W, V, Wt)
            f = -a * tt.cross(d, s, low=low).sum()
            mean = V.mean(0)
            if n > 1 and sigma_a > 0:
                f = f + ((V - mean) ** 2).sum() / (2 * sigma_a ** 2)
            f = f + (mean ** 2).sum() / (2 * sigma_mean_a ** 2)
            f.backward()
            return f
        _lbfgs.minimize(opt, closure)
    return V.detach().cpu().numpy().astype(np.float64)


def _ladder(max_grid: int, knots: int) -> list:
    """Grids tried in order, coarse to fine: (n, T), n first at T = min(3, knots), then more knots at the n kept."""
    T0 = min(3, knots)
    return [(n, T0) for n in range(1, max_grid + 1)], [t for t in range(T0 + 1, knots + 1) if (t - T0) % 2 == 0]


def _gain(tt: FrameTerms, V: np.ndarray, n: int, T: int, sel: np.ndarray, alpha: float) -> float:
    """Log-likelihood of the particles sel at the field minus at no field (nats; the amplitude's power term cancels)."""
    dev = tt.S.device
    s = torch.as_tensor(sel, device=dev)
    d = torch.as_tensor(field_values(V, n, T, tt.xy[sel], tt.shape, tt.n), dtype=torch.float32, device=dev)
    with torch.no_grad():
        return alpha * float((tt.cross(d, s) - tt.cross(torch.zeros_like(d), s)).sum())


def select_field(tt: FrameTerms, sel: np.ndarray, max_grid: int = 3, knots: int = 3, sigma_a: float = 2.0,
                 folds: int = 3, min_gain: float = 0.0, seed: int = 0, min_particles: int = 10, iters: int = 30) -> dict:
    """The field of particles sel: grids tried coarse to fine, each scored on particles left out of its fit (`folds`
    folds, every particle left out once); a finer grid kept when the left-out particles gain more than min_gain nats over
    the grid kept so far. The grid kept is fitted again on all of them. No field (n = 0, V None) when no grid gains
    anything or there are too few particles.
    Returns dict(n, T, V, gains {(n, T): nats}, alpha, m = particles)."""
    sel = np.asarray(sel, np.int64)
    out = dict(n=0, T=0, V=None, gains={}, alpha=1.0, m=len(sel))
    if max_grid < 1 or len(sel) < max(min_particles, 2 * folds):
        return out
    alpha = tt.alpha(sel)
    out["alpha"] = alpha
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sel))
    parts = [sel[order[k::folds]] for k in range(folds)]
    grids, more_t = _ladder(max_grid, knots)
    fold_V = [None] * folds                                         # each fold's fit at the grid kept so far

    def score(n, T, prev):
        total, Vs = 0.0, []
        for k in range(folds):
            te = parts[k]
            tr = np.concatenate([parts[i] for i in range(folds) if i != k])
            st = None if prev is None else regrid(fold_V[k], prev[0], prev[1], n, T, tt.shape)
            V = fit_grid(tt, n, T, tr, st, sigma_a, iters=iters, alpha=alpha)
            Vs.append(V)
            total += _gain(tt, V, n, T, te, alpha)
        return total, Vs

    best, best_gain = None, 0.0
    for n, T in grids:                          # every n: a field with no mean over the micrograph gains nothing at n = 1
        g, Vs = score(n, T, best)
        out["gains"][(n, T)] = round(g, 2)
        if g > best_gain + min_gain:
            best, best_gain, fold_V = (n, T), g, Vs
    if best is None:
        return out
    for T in more_t:
        g, Vs = score(best[0], T, best)
        out["gains"][(best[0], T)] = round(g, 2)
        if g > best_gain + min_gain:
            best, best_gain, fold_V = (best[0], T), g, Vs
        else:
            break
    n, T = best
    st = regrid(fold_V[0], n, T, n, T, tt.shape)
    out.update(n=n, T=T, V=fit_grid(tt, n, T, sel, st, sigma_a, iters=iters, alpha=alpha), heldout_gain=round(best_gain, 2))
    return out


def fit_fields(tt: FrameTerms, per_half: bool = True, seed: int = 0, **kw) -> dict:
    """{half: select_field(...)} over the half sets (per_half), or {-1: one field of all the particles}."""
    if per_half:
        return {int(h): select_field(tt, np.flatnonzero(tt.half == h), seed=seed + int(h), **kw)
                for h in np.unique(tt.half)}
    return {-1: select_field(tt, np.arange(tt.N), seed=seed, **kw)}


def displacements(tt: FrameTerms, fields: dict) -> np.ndarray:
    """The field's displacement (N, n, 2) Å of each particle: its half set's field (or the shared one)."""
    d = np.zeros((tt.N, tt.n, 2), np.float32)
    for h, f in fields.items():
        if f.get("V") is None:
            continue
        k = np.arange(tt.N) if h == -1 else np.flatnonzero(tt.half == h)
        d[k] = field_values(f["V"], f["n"], f["T"], tt.xy[k], tt.shape, tt.n)
    return d


# ------------------------------------------------------------------------------------------------ residual tracks
def basis(n: int, dev) -> torch.Tensor:
    """Polish's track basis (n, 3): mean position, drift, curvature."""
    t = torch.linspace(0, 1, n, device=dev) - 0.5
    return torch.stack([torch.ones_like(t), t, t * t - 1.0 / 12], 1)


def fit_tracks(tt: FrameTerms, d_field: np.ndarray, sigmas, iters_lo: int = 50, iters: int = 70, lr: float = 0.15,
               alpha: float | None = None, frames=None) -> torch.Tensor:
    """Each particle's track about the field: coefficients c (N, 3, 2) Å on `basis`, prior N(0, sigmas (3,)^2), maximising
    alpha sum_n S_bn(field + track) (Adam, as Polish: low resolution first). Returns c on the host. sigmas 0: no track.
    frames: only these frames' data (indices; the others left out, to score the track on them)."""
    dev = tt.S.device
    Bs = basis(tt.n, dev)
    f = torch.as_tensor(d_field, device=dev, dtype=torch.float32)
    if not any(float(x) > 0 for x in sigmas):
        return torch.zeros((tt.N, 3, 2))
    prior = torch.tensor([float(x) ** -2 if float(x) > 0 else 1e8 for x in sigmas], device=dev)
    a = tt.alpha() if alpha is None else alpha
    c = torch.zeros((tt.N, 3, 2), device=dev, requires_grad=True)
    opt = torch.optim.Adam([c], lr=lr)
    for it in range(iters_lo + iters):
        d = f + torch.einsum("nk,bkx->bnx", Bs, c)
        ll = tt.cross(d, low=it < iters_lo)
        ll = ll.sum() if frames is None else ll[:, frames].sum()
        loss = -(a * ll - 0.5 * (c ** 2 * prior[None, :, None]).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return c.detach().cpu()


# ------------------------------------------------------------------------------------------------ joint fit (prototype)
def rotvec_matrix(v: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (m, 3, 3) of rotation vectors v (m, 3), radians."""
    K = torch.zeros((len(v), 3, 3), dtype=v.dtype, device=v.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    return torch.linalg.matrix_exp(K - K.transpose(1, 2))


class JointTerms:
    """One micrograph linearised about its current poses and defocus: the reference C P is r + sum_i q_i D_i for q = (three
    small rotations (deg), a defocus offset (100 Å)), so the likelihood is

        alpha sum_bn [S0_bn(d) + sum_i q_bi Si_bn(d)] - alpha^2 / 2 (P0_b + 2 q_b . Q_b + q_b' R_b q_b)

    with S0 and Si surfaces on the same grid, and d = field + track: pose, track, defocus and field in one objective, no
    projection in the optimiser. Valid for small q: refitted about the new values each round (run_polish)."""

    def __init__(self, tt: FrameTerms, Si: torch.Tensor, Q: torch.Tensor, Rm: torch.Tensor):
        self.tt, self.Si, self.Q, self.R = tt, Si, Q, Rm                  # (N, 4, n, P, P), (N, 4), (N, 4, 4)

    def ll(self, d: torch.Tensor, q: torch.Tensor, alpha: float, sel=None) -> torch.Tensor:
        """The per-particle log-likelihood of displacements d (m, n, 2) and q (m, 4) (particles sel, or all)."""
        tt = self.tt
        Si, Q, Rm, P0 = (self.Si, self.Q, self.R, tt.P) if sel is None else (self.Si[sel], self.Q[sel], self.R[sel], tt.P[sel])
        m, n = d.shape[:2]
        c = tt.cross(d, sel).sum(1)
        grid = (d / tt.range_a).reshape(m * n, 1, 1, 2).to(Si.dtype)
        P = Si.shape[-1]
        for i in range(Si.shape[1]):
            v = F.grid_sample(Si[:, i].reshape(m * n, 1, P, P), grid, mode="bicubic", padding_mode="border", align_corners=True)
            c = c + q[:, i] * v.reshape(m, n).sum(1)
        quad = P0 + 2 * (q * Q).sum(1) + (q[:, None] @ Rm @ q[:, :, None])[:, 0, 0]
        return alpha * c - 0.5 * alpha * alpha * quad


def build_joint(tt: FrameTerms, batches, bi: int, box_a: float, band: torch.Tensor, wl_full: torch.Tensor, a_full: torch.Tensor,
                res_a: float, derivative, dev) -> JointTerms:
    """batches: (j, X, ref); derivative(j) -> (B, 4, bi, bh) spectra d(C P) / d q."""
    rows, cols, ky, kx = rectangle(bi, box_a, res_a, dev)
    W = (wl_full * band[None])[:, rows][:, :, cols]
    pw = (wl_full * a_full * band[None]).sum(0)                                     # (bi, bh)
    Ss, Qs, Rs = [], [], []
    for j, X, ref in batches:
        D = derivative(j)
        Xr = X[:, :, rows][:, :, :, cols]
        Dr = D[:, :, rows][:, :, :, cols]
        Ss.append(torch.stack([surfaces(Xr * Dr[:, i].conj()[:, None] * W[None], ky, kx, tt.g) for i in range(D.shape[1])], 1).cpu())
        Qs.append(((ref[:, None].conj() * D).real * pw[None, None]).sum((2, 3)).cpu())
        Rs.append(torch.einsum("bikl,bjkl->bij", D.conj() * pw, D).real.cpu())
        del D, Xr, Dr
    return JointTerms(tt, torch.cat(Ss).to(dev), torch.cat(Qs).to(dev), torch.cat(Rs).to(dev))


def fit_joint(jt: JointTerms, V: np.ndarray | None, n: int, T: int, sel: np.ndarray, sigmas, sigma_rot: float = 0.5,
              sigma_df: float = 1.0, sigma_a: float = 2.0, iters: int = 200, lr: float = 0.05, c0=None) -> tuple:
    """Field (n, T, V), tracks c (m, 3, 2) and q (m, 4) of the particles sel together, by Adam from tracks c0 (m, 3, 2):
    priors as select_field's and fit_tracks', q ~ N(0, (sigma_rot deg, ..., sigma_df x 100 Å)^2). Returns (V, c, q) on
    the host."""
    tt = jt.tt
    dev = tt.S.device
    s = torch.as_tensor(sel, device=dev)
    a = tt.alpha(sel)
    Bs = basis(tt.n, dev)
    W = torch.as_tensor(field_weights(tt.xy[sel], tt.shape, max(n, 1)), dtype=torch.float32, device=dev)
    Wt = time_weights(tt.n, max(T, 1), dev)
    has_field = n > 0 and V is not None
    Vt = torch.tensor(np.asarray(V, np.float32) if has_field else np.zeros((1, 1, 2), np.float32), device=dev,
                      requires_grad=has_field)
    c = (torch.zeros((len(sel), 3, 2), device=dev) if c0 is None else torch.as_tensor(c0, device=dev).clone()).requires_grad_(True)
    q = torch.zeros((len(sel), 4), device=dev, requires_grad=True)
    pc = torch.tensor([float(x) ** -2 if float(x) > 0 else 1e8 for x in sigmas], device=dev)
    pq = torch.tensor([sigma_rot ** -2] * 3 + [sigma_df ** -2], device=dev)
    opt = torch.optim.Adam(([Vt] if has_field else []) + [c, q], lr=lr)
    for _ in range(iters):
        d = torch.einsum("nk,bkx->bnx", Bs, c)
        pri = 0.5 * (c ** 2 * pc[None, :, None]).sum() + 0.5 * (q ** 2 * pq[None]).sum()
        if has_field:
            d = d + torch.einsum("mN,NTx,fT->mfx", W, Vt, Wt)
            pri = pri + ((Vt - Vt.mean(0)) ** 2).sum() / (2 * sigma_a ** 2)
        loss = -jt.ll(d, q, a, s).sum() + pri
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (Vt.detach().cpu().numpy().astype(np.float64) if has_field else None), c.detach().cpu(), q.detach().cpu()


# ------------------------------------------------------------------------------------------------ figure
def field_figure(path, examples, rows, title_):
    from .plotstyle import themed
    themed(_draw_fields)(path, examples, rows, title_)


def _draw_fields(path, examples, rows, title_):
    """Top: one micrograph's field per half set as arrows from the movie's start to its end, about its mean drift, and
    the mean position. Bottom: the grid kept per half-micrograph; left-out particles' gain per micrograph; field rms."""
    from .plotstyle import T, grid_y, note, plt, title, top
    k = max(1, len(examples))
    fig, ax = plt.subplots(2, max(3, k), figsize=(5.2 * max(3, k), 8.6))
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.86), bottom=0.08, wspace=0.28, hspace=0.34)
    for a in ax[0]:
        a.set_visible(False)
    for a, e in zip(ax[0], examples):
        a.set_visible(True)
        xy, d = e["xy"], e["d"]                                   # (m, 2) px, (m, 2) A
        mag = e["mag"]
        a.quiver(xy[:, 0], xy[:, 1], d[:, 0] * mag, d[:, 1] * mag, angles="xy", scale_units="xy", scale=1,
                 color=T.series[e.get("series", 0)], width=0.004)
        a.set_aspect("equal")
        a.set_xlim(0, e["shape"][1])
        a.set_ylim(e["shape"][0], 0)
        a.set_title(e["label"], fontsize=10)
        a.set_xlabel("x (px)")
    ax[1, 0].bar([str(r[0]) for r in rows["grids"]], [r[1] for r in rows["grids"]], color=T.series[0])
    ax[1, 0].set(title="Grid kept per half set of a micrograph", xlabel="n x n x T", ylabel="count")
    gains = np.asarray(rows["gains"], np.float64)
    ax[1, 1].plot(np.arange(len(gains)), gains, "o", ms=3, color=T.series[1], mew=0)
    ax[1, 1].axhline(0, color=T.ink3, lw=1, ls="--")
    if len(gains):
        note(ax[1, 1], f"median {np.median(gains):.1f} nats", "upper right")
    ax[1, 1].set(title="Left-out particles' gain", xlabel="half set of a micrograph", ylabel="log-likelihood (nats)")
    rms = np.asarray(rows["rms"], np.float64)
    if len(rms):
        ax[1, 2].hist(rms, bins=min(40, max(5, len(rms) // 2)), color=T.series[2])
        note(ax[1, 2], f"median {np.median(rms):.2f} Å", "upper right")
    ax[1, 2].set(title="Field rms per half set of a micrograph", xlabel="Å", ylabel="count")
    for a in ax[1]:
        grid_y(a)
    for a in ax[1, 3:]:
        a.set_visible(False)
    title(fig, "Frame warp", title_)
    fig.savefig(path)
    plt.close(fig)
