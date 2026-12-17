# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Bayesian polishing's motion model (Polish `motion` "bayesian"): every particle moves on its own per-frame trajectory,
and neighbouring particles move alike. Zivanov, Nakane & Scheres 2019 (IUCrJ 6, 5-17; RELION's Bayesian polishing), run
the way cryoSPARC's Reference Based Motion Correction describes its workflow (hyperparameters cross-validated on a subset of
movies, empirical dose weights, then one pass over the movies).

Model, per micrograph and per half set (particles p = 1..M at positions x_p, Å; frames f = 0..n-1):

    d_p(f) = m_p + Q_p(f) - mean_f Q_p(f),     Q_p(f) = sum_{g < f} v_p(g)

the displacement (Å) of particle p in frame f from where MotionCtf's patch motion (and the frame warp, when on) puts it:
a mean offset m_p ~ N(0, sigma_c0^2) and velocities v(g) (M, 2) per frame interval with a Gaussian-process prior over the
particles, cov(v_p(g), v_q(g)) = s_v^2 exp(-|x_p - x_q| / sigma_div) (RELION's exponential kernel), and an acceleration
prior |v(g + 1) - v(g)|^2 / (2 s_a^2). s_v = sigma_vel x dose per frame, s_a = sigma_acc x dose per frame (RELION's
units: sigma_vel and sigma_acc in Å per e/Å^2 of dose, sigma_div in Å). The velocities live in the kernel's eigenbasis,
v(g) = s_v U sqrt(L) c(g) with c ~ N(0, I) (the scaled eigenbasis gives the coefficients an identity prior
covariance), truncated where the eigenvalues fall below `tol` x the largest: a large sigma_div leaves a few smooth modes over the micrograph (rigid at the limit), a small one every particle
on its own. In that basis |v(g + 1) - v(g)|^2 = s_v^2 sum_d L_d |c_d(g + 1) - c_d(g)|^2.

Data: the correlation surfaces of framewarp.FrameTerms (each particle's frame log-likelihood against its own half map's
CTF-modulated projection as a function of its shift, tabulated once; bicubic reads), times the micrograph's amplitude
alpha. MAP by L-BFGS, low-resolution surfaces first. Particles of all groups (micrograph x half set) in one solve: each
group's prior and data are its own, so the groups are independent problems summed. A GP never couples the two half sets
(groups are per half set), so each half's trajectories depend on its own particles' data and its own half map only.

Hyperparameters (`search`): RBMC's cross-validation - trajectories fitted on the low frequencies of each particle against
its own half map, scored on the high frequencies (a gap of shells between the two bands: windowed images leak into
neighbouring rings) against the OTHER half map, whose noise is independent of the particle's; the score is the
log-likelihood gain over no motion (nats). Coordinate search in log steps of 2, then sqrt(2), on a subset of movies.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F

from . import _lbfgs

DEFAULT_VEL, DEFAULT_DIV, DEFAULT_ACC = 0.5, 5000.0, 2.0      # RELION 3.0's defaults (s_vel, s_div, s_acc)
BOUNDS = dict(sigma_vel=(0.01, 20.0), sigma_div=(50.0, 1e5), sigma_acc=(0.01, 100.0))


@dataclass
class Hyper:
    sigma_vel: float = DEFAULT_VEL      # Å per e/Å^2: spread of a particle's velocity per frame interval
    sigma_div: float = DEFAULT_DIV      # Å: distance over which neighbours' velocities decorrelate (exp(-d / sigma_div))
    sigma_acc: float = DEFAULT_ACC      # Å per e/Å^2: spread of the velocity's change between intervals (0: no prior)

    def key(self):
        return (round(self.sigma_vel, 6), round(self.sigma_div, 3), round(self.sigma_acc, 6))

    def as_dict(self):
        return {k: float(f"{v:.4g}") for k, v in asdict(self).items()}


def gp_basis(xy_a: np.ndarray, sigma_div: float, tol: float = 1e-3, max_dims: int = 0) -> tuple:
    """B (M, D) = U sqrt(L) of the kernel exp(-|x_p - x_q| / sigma_div) over positions xy_a (M, 2) Å, eigenvalues L
    (D,) >= tol x the largest (at most max_dims, 0: no cap). B B^T approximates the kernel, B^T B = diag(L). Positions
    may have any number of coordinates (tomography: 3)."""
    xy = np.asarray(xy_a, np.float64)
    xy = xy.reshape(len(xy), -1) if xy.ndim > 1 else xy.reshape(-1, 2)
    M = len(xy)
    if M == 0:
        return np.zeros((0, 0), np.float32), np.zeros(0, np.float32)
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    K = np.exp(-d / max(float(sigma_div), 1e-6))
    L, U = np.linalg.eigh(K)
    L, U = L[::-1], U[:, ::-1]
    keep = L >= tol * max(L[0], 1e-12)
    if max_dims:
        keep[max_dims:] = False
    L, U = np.clip(L[keep], 0, None), U[:, keep]
    return (U * np.sqrt(L)[None]).astype(np.float32), L.astype(np.float32)


class Groups:
    """Independent motion problems solved together: group g = particles `sel` of FrameTerms `tt` (one half set of one
    micrograph) at positions xy_a (Å). Their surfaces are concatenated (Mtot, n, P, P); bases are padded per group."""

    def __init__(self, items: list, dev=None):
        """items: [(tt, sel (indices into tt), xy_a (len(sel), 2) Å)]. All tt on one grid g, the same frame count."""
        self.items = [(tt, np.asarray(sel, np.int64), np.asarray(xy, np.float64).reshape(-1, 2)) for tt, sel, xy in items
                      if len(sel)]
        if not self.items:
            raise ValueError("no particles")
        tt0 = self.items[0][0]
        self.dev = dev or tt0.S.device
        self.g, self.range_a, self.n = tt0.g, tt0.range_a, tt0.n
        Ss, Sl, al, gi, mi = [], [], [], [], []
        for k, (tt, sel, _) in enumerate(self.items):
            s = torch.as_tensor(sel, device=tt.S.device)
            Ss.append(tt.S[s])
            Sl.append(tt.S_lo[s])
            al.append(tt.alpha(sel))
            gi.append(np.full(len(sel), k))
            mi.append(np.arange(len(sel)))
        self.S = torch.cat(Ss).to(self.dev)
        self.S_lo = self.S if all(tt.S_lo is tt.S for tt, _, _ in self.items) else torch.cat(Sl).to(self.dev)
        self.G = len(self.items)
        self.sizes = np.array([len(s) for _, s, _ in self.items])
        self.Mmax = int(self.sizes.max())
        self.alpha_g = torch.tensor(al, device=self.dev, dtype=torch.float32)
        self.gidx = torch.as_tensor(np.concatenate(gi), device=self.dev)
        self.midx = torch.as_tensor(np.concatenate(mi), device=self.dev)
        self.alpha_p = self.alpha_g[self.gidx]
        self.Mtot = int(self.sizes.sum())
        self._bases = {}

    def basis(self, sigma_div: float, tol: float = 1e-3, max_dims: int = 0):
        """Padded bases (G, Mmax, Dmax) and eigenvalues (G, Dmax) of every group (cached per sigma_div)."""
        key = (round(float(sigma_div), 3), tol, max_dims)
        if key not in self._bases:
            bs = [gp_basis(xy, sigma_div, tol, max_dims) for _, _, xy in self.items]
            D = max(1, max(b.shape[1] for b, _ in bs))
            B = np.zeros((self.G, self.Mmax, D), np.float32)
            L = np.zeros((self.G, D), np.float32)
            for k, (b, l_) in enumerate(bs):
                B[k, :b.shape[0], :b.shape[1]] = b
                L[k, :len(l_)] = l_
            self._bases[key] = (torch.as_tensor(B, device=self.dev), torch.as_tensor(L, device=self.dev))
        return self._bases[key]

    def cross(self, d: torch.Tensor, low: bool = False, frames=None) -> torch.Tensor:
        """alpha x S_pn(d_pn) summed over frames (or the frames given), per particle (Mtot,)."""
        S = self.S_lo if low else self.S
        m, n = S.shape[:2]
        q = (d / self.range_a).reshape(m * n, 1, 1, 2).to(S.dtype)
        v = F.grid_sample(S.reshape(m * n, 1, S.shape[2], S.shape[3]), q, mode="bicubic", padding_mode="border",
                          align_corners=True).reshape(m, n)
        if frames is not None:
            v = v[:, frames]
        return self.alpha_p * v.sum(1)

    def split(self, d) -> list:
        """Per group, the rows of d (Mtot, ...) in the order of its sel."""
        out, at = [], 0
        for s in self.sizes:
            out.append(d[at:at + s])
            at += s
        return out

    def gather(self, per_group: list) -> np.ndarray:
        """The inverse of split: per-group arrays (in sel order) concatenated."""
        return np.concatenate(per_group)


def displacements(grp: Groups, m: torch.Tensor, C: torch.Tensor, B: torch.Tensor, s_v: float) -> torch.Tensor:
    """d (Mtot, n, 2) Å of mean offsets m (Mtot, 2) and eigen-coefficients C (G, n - 1, D, 2)."""
    V = s_v * torch.einsum("gmd,gfdx->gmfx", B, C)                                  # (G, Mmax, n - 1, 2)
    V = V[grp.gidx, grp.midx]                                                         # (Mtot, n - 1, 2)
    Q = torch.cat([torch.zeros_like(V[:, :1]), torch.cumsum(V, 1)], 1)               # (Mtot, n, 2)
    return m[:, None] + Q - Q.mean(1, keepdim=True)


def solve(grp: Groups, h: Hyper, dose_per_frame: float, sigma_c0: float = 1.0, d0=None, iters: tuple = (25, 40),
          frames=None, tol: float = 1e-3, max_dims: int = 0) -> np.ndarray:
    """MAP trajectories d (Mtot, n, 2) Å (the motion beyond d0, (Mtot, n, 2) offsets such as a frame-warp field) of every
    group under hyperparameters h: L-BFGS, iters[0] steps on the low-resolution surfaces, then iters[1] on the full ones.
    frames: only these frames' data (the others predicted: a left-out-frame check)."""
    dev = grp.dev
    B, L = grp.basis(h.sigma_div, tol, max_dims)
    s_v = float(h.sigma_vel) * dose_per_frame
    s_a = float(h.sigma_acc) * dose_per_frame
    n = grp.n
    off = torch.zeros((grp.Mtot, n, 2), device=dev) if d0 is None else torch.as_tensor(d0, device=dev, dtype=torch.float32)
    m = torch.zeros((grp.Mtot, 2), device=dev, requires_grad=True)
    C = torch.zeros((grp.G, max(n - 1, 1), B.shape[2], 2), device=dev, requires_grad=True)
    acc_w = (s_v / s_a) ** 2 * L[:, None, :, None] if s_a > 0 and n > 2 else None
    fr = None if frames is None else torch.as_tensor(frames, device=dev)
    for low, k in ((True, iters[0]), (False, iters[1])):
        if not k or (low and grp.S_lo is grp.S):
            continue
        opt = torch.optim.LBFGS([m, C], lr=1.0, max_iter=k, history_size=20, tolerance_grad=1e-6, tolerance_change=1e-9,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            d = off + displacements(grp, m, C, B, s_v)
            f = -grp.cross(d, low=low, frames=fr).sum()
            f = f + 0.5 * (m ** 2).sum() / sigma_c0 ** 2 + 0.5 * (C ** 2).sum()
            if acc_w is not None:
                f = f + 0.5 * (acc_w * (C[:, 1:] - C[:, :-1]) ** 2).sum()
            f.backward()
            return f
        _lbfgs.minimize(opt, closure)
    with torch.no_grad():
        return displacements(grp, m, C, B, s_v).cpu().numpy()


def gain(ev: Groups, d: np.ndarray, d0=None, frames=None, centre: bool = False) -> np.ndarray:
    """Per group, the log-likelihood gain (nats) of the eval surfaces at d (+ d0) over d0 alone (no extra motion).
    centre: d's mean over the frames removed first - the motion's shape alone, without the static offset (which the
    hyperparameters do not govern and which, fitted on a low band, only adds noise to a high-band score)."""
    dev = ev.dev
    if centre:
        d = d - d.mean(1, keepdims=True)
    base = torch.zeros((ev.Mtot, ev.n, 2), device=dev) if d0 is None else torch.as_tensor(d0, device=dev, dtype=torch.float32)
    fr = None if frames is None else torch.as_tensor(frames, device=dev)
    with torch.no_grad():
        g = ev.cross(base + torch.as_tensor(d, device=dev, dtype=torch.float32), frames=fr) - ev.cross(base, frames=fr)
    return torch.zeros(ev.G, device=dev).index_add_(0, ev.gidx, g).cpu().numpy()


def search(fit: Groups, ev: Groups, dose_per_frame: float, sigma_c0: float = 1.0, start: Hyper | None = None,
           steps=(2.0, math.sqrt(2.0)), max_evals: int = 60, iters: tuple = (25, 40), d0=None, log=None) -> tuple:
    """Hyperparameters maximising the cross-validated gain: trajectories fitted on `fit` (low band, own half map), scored on
    `ev` (high band, other half map; the same particles in the same order). Coordinate search in log space, each parameter
    moved by steps[0] while the score rises, then once more with steps[1]. Returns (best Hyper, rows: every evaluation
    dict(sigma_vel, sigma_div, sigma_acc, score))."""
    h = start or Hyper()
    rows, seen = [], {}

    def score(x: Hyper) -> float:
        if x.key() in seen:
            return seen[x.key()]
        d = solve(fit, x, dose_per_frame, sigma_c0, d0=d0, iters=iters)
        s = float(gain(ev, d, d0, centre=True).sum())
        seen[x.key()] = s
        rows.append(dict(x.as_dict(), score=round(s, 2)))
        if log:
            log(f"[bayes]   sigma_vel {x.sigma_vel:.3g}  sigma_div {x.sigma_div:.4g}  sigma_acc {x.sigma_acc:.3g}: "
                f"{s:.1f} nats")
        return s

    def moved(x: Hyper, name: str, f: float) -> Hyper | None:
        lo, hi = BOUNDS[name]
        v = getattr(x, name) * f
        if v < lo * 0.999 or v > hi * 1.001:
            return None
        y = Hyper(**asdict(x))
        setattr(y, name, v)
        return y

    best = score(h)
    for step in steps:
        changed = True
        while changed and len(rows) < max_evals:
            changed = False
            for name in ("sigma_div", "sigma_vel", "sigma_acc"):
                for f in (step, 1 / step):
                    y = moved(h, name, f)
                    while y is not None and len(rows) < max_evals:
                        s = score(y)
                        if s > best + 1e-6 * abs(best) + 1e-3:
                            h, best, changed = y, s, True
                            y = moved(h, name, f)
                        else:
                            break
    return h, rows


def project_quadratic(d: np.ndarray) -> np.ndarray:
    """Least-squares coefficients (N, 3, 2) of trajectories d (N, n, 2) on Polish's track basis (mean, drift,
    curvature): the table's track_cKX columns of a bayesian Polish."""
    n = d.shape[1]
    t = np.linspace(0, 1, n) - 0.5
    Bs = np.stack([np.ones_like(t), t, t * t - 1.0 / 12], 1)
    return np.einsum("kn,bnx->bkx", np.linalg.pinv(Bs), d)


def velocity_correlation(xy_a: np.ndarray, d: np.ndarray, groups: np.ndarray, bins=None) -> tuple:
    """Correlation of fitted per-frame velocities between pairs of particles of a group, by their distance (Å): what the
    GP's sigma_div describes (a figure panel). Returns (bin centres, correlation, pairs per bin)."""
    bins = np.array([0, 250, 500, 1000, 1500, 2000, 3000, 4000, 6000]) if bins is None else np.asarray(bins)
    num = np.zeros(len(bins) - 1)
    cnt = np.zeros(len(bins) - 1)
    for g in np.unique(groups):
        k = np.flatnonzero(groups == g)
        if len(k) < 2:
            continue
        v = np.diff(d[k], axis=1)                                                  # (m, n - 1, 2)
        v = v - v.mean(1, keepdims=True)
        v = v.reshape(len(k), -1)
        nv = np.sqrt((v ** 2).sum(1)) + 1e-12
        c = (v @ v.T) / (nv[:, None] * nv[None])
        dist = np.sqrt(((xy_a[k][:, None] - xy_a[k][None]) ** 2).sum(-1))
        iu = np.triu_indices(len(k), 1)
        b = np.digitize(dist[iu], bins) - 1
        ok = (b >= 0) & (b < len(num))
        np.add.at(num, b[ok], c[iu][ok])
        np.add.at(cnt, b[ok], 1)
    den = np.maximum(cnt, 1)
    return 0.5 * (bins[1:] + bins[:-1]), num / den, cnt


def solve_tilts(ccw: torch.Tensor, window_a: float, pid: np.ndarray, slot: np.ndarray, proj: torch.Tensor,
                ishift: torch.Tensor, groups: list, X: np.ndarray, dose_steps: np.ndarray, h: Hyper,
                sigma_c0: float = 1.0, iters: int = 40, tol: float = 1e-3, dev=None) -> torch.Tensor:
    """Tomography's motion across the tilts (TomoRefine3D `local_motion` "bayesian"): the same prior, one 3D trajectory
    per particle over its series' tilts in acquisition (dose) order, seen in each tilt image through its projection.

    ccw (m, P, P): every tilt image's log-likelihood as a function of a further 2D shift ([dy, dx] from -window_a to
    +window_a, about its current shift `ishift` (m, 2) Å); pid (m,) particle, slot (m,) the tilt's place in its series'
    dose order (0 .. n-1), proj (m, 2, 3) the tilt's projection (rows 0, 1 of A_t: a 3D displacement r of the particle
    moves its image by proj r). groups: [particle indices] (one series x half set each: a GP never joins the halves),
    X (n_part, 3) Å their positions, dose_steps (len(groups), n - 1) e/Å^2 between consecutive slots.

    r_p(t) = m_p + Q_p(t) - mean_t Q_p(t), Q_p = cumsum of velocities v_p(k) = sigma_vel x dose_k x [B c(k)]_p, B the
    kernel's eigenbasis over the particles' 3D positions, c ~ N(0, I), acceleration prior (sigma_vel / sigma_acc)^2
    L |c(k + 1) - c(k)|^2 / 2, m_p ~ N(0, sigma_c0^2): the 2D image shifts of one particle are not smooth over a
    dose-symmetric tilt order (a motion along z shows with the sign of sin(tilt)), its 3D motion is.
    Returns the new image shifts (m, 2) Å (= ishift + the shift the trajectory predicts there, at most window_a away)."""
    dev = dev or ccw.device
    m_img = len(pid)
    if m_img == 0 or not groups:
        return ishift.clone()
    n = int(slot.max()) + 1
    G = len(groups)
    sizes = np.array([len(g) for g in groups])
    Mmax = int(sizes.max())
    gp_of = np.full(len(X), -1, np.int64)
    loc_of = np.zeros(len(X), np.int64)
    bs = []
    for k, g in enumerate(groups):
        gp_of[g] = k
        loc_of[g] = np.arange(len(g))
        bs.append(gp_basis(X[g], h.sigma_div, tol))
    D = max(1, max(b.shape[1] for b, _ in bs))
    B = np.zeros((G, Mmax, D), np.float32)
    L = np.zeros((G, D), np.float32)
    for k, (b, l_) in enumerate(bs):
        B[k, :b.shape[0], :b.shape[1]] = b
        L[k, :len(l_)] = l_
    B = torch.as_tensor(B, device=dev)
    L = torch.as_tensor(L, device=dev)
    used = gp_of[pid] >= 0
    ii = np.flatnonzero(used)
    gi = torch.as_tensor(gp_of[pid[ii]], device=dev)
    li = torch.as_tensor(loc_of[pid[ii]], device=dev)
    si = torch.as_tensor(slot[ii], device=dev)
    npart = len(X)
    pin = torch.as_tensor(np.flatnonzero(gp_of >= 0), device=dev)
    Pm = proj.to(dev, torch.float32)[torch.as_tensor(ii, device=dev)]                # (k, 2, 3)
    Ic = ishift.to(dev, torch.float32)[torch.as_tensor(ii, device=dev)]
    W = ccw.to(dev, torch.float32)[torch.as_tensor(ii, device=dev)][:, None]          # (k, 1, P, P)
    sv = torch.as_tensor(np.asarray(dose_steps, np.float32) * float(h.sigma_vel), device=dev)   # (G, n - 1)
    if sv.shape[1] < n - 1:
        sv = torch.cat([sv, sv[:, -1:].expand(G, n - 1 - sv.shape[1])], 1)
    sv = sv[:, :max(n - 1, 1)]
    acc_w = ((float(h.sigma_vel) / float(h.sigma_acc)) ** 2 * L[:, None, :, None]
             if h.sigma_acc > 0 and n > 2 else None)
    m = torch.zeros((npart, 3), device=dev, requires_grad=True)
    C = torch.zeros((G, max(n - 1, 1), D, 3), device=dev, requires_grad=True)

    def predicted():
        V = torch.einsum("gmd,gkdx->gmkx", B, C) * sv[:, None, :, None]               # (G, Mmax, n - 1, 3)
        Q = torch.cat([torch.zeros_like(V[:, :, :1]), torch.cumsum(V, 2)], 2) if n > 1 else torch.zeros_like(V)
        Q = Q - Q.mean(2, keepdim=True)
        r = Q[gi, li, si] + m[torch.as_tensor(pid[ii], device=dev)]                    # (k, 3)
        return (Pm @ r[:, :, None])[:, :, 0]                                          # (k, 2) image shift of the motion

    opt = torch.optim.LBFGS([m, C], lr=1.0, max_iter=int(iters), history_size=20, tolerance_grad=1e-7,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        u = predicted()
        q = (u / float(window_a)).reshape(-1, 1, 1, 2)
        v = F.grid_sample(W, q, mode="bicubic", padding_mode="border", align_corners=True).reshape(-1)
        f = -v.sum() + 0.5 * (m[pin] ** 2).sum() / sigma_c0 ** 2 + 0.5 * (C ** 2).sum()
        if acc_w is not None:
            f = f + 0.5 * (acc_w * (C[:, 1:] - C[:, :-1]) ** 2).sum()
        f.backward()
        return f
    _lbfgs.minimize(opt, closure)
    out = ishift.clone().float()
    with torch.no_grad():
        u = predicted().clamp(-float(window_a), float(window_a)).cpu()
    out[torch.as_tensor(ii)] = Ic.cpu() + u
    return out
