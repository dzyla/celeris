# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-particle motion over a tilt series (TomoPolish `motion`): each particle's 3D trajectory over the dose-ordered
tilts, on top of the tilts' shifts / image warp - the Bayesian motion model of Zivanov et al. 2019 (single
particles) as Zivanov et al. 2022 apply it to tilt series, written here from the papers.

Model. Particle p (refined centre X_p, half set h_p) of a series whose enabled tilts, sorted by pre-exposure, are the
frames f = 0 .. F-1 (doses e_0 <= e_1 <= ...). Its displacement in frame f (Å, tomogram frame) is

    D_pf = T_pf - sum_g w_pg T_pg,      T_pf = sum_{j < f} (e_{j+1} - e_j) u_pj

u_pj its velocity between frames j and j + 1 (Å per e/Å^2), w_p uniform over the frames the particle has an image in:
the refined centre X_p stays its mean position (it is the position all its images agree on; a free 3D offset per
particle instead, refitted here, only added noise - `fit` gauge "offset"). In tilt t (frame f(t), matrix A_t) the
particle's image moves by

    d_pt = [A_t D_pf]_xy (+ V_t . w(x_pt), a residual of the tilt's warp field, with `fit` fields: off in TomoPolish -
           one field for both half sets, fitted with their trajectories, let one half's images move the other's)

Prior on the velocities of one half set in one series, per step j and axis: u_j ~ N(0, s_vel^2 K) with
K_pq = exp(-|X_p - X_q| / s_div) - neighbours move alike, distant particles independently (the exponential kernel of
the papers) - and, optionally, an acceleration term sum_j |u_{p,j+1} - u_pj|^2 / (2 s_acc^2). The velocities are
solved for in the basis of K's eigenvectors, u_j = s_vel U Lambda^(1/2) c_j, so the prior on the coefficients c is
N(0, I) (well conditioned for L-BFGS; modes with Lambda < 1e-5 Lambda_max dropped). Half sets never share a prior:
each half set's particles move by their own data and their own half map only (gold standard).

Likelihood. Per image: the correlation surface S_pt(d) = C_pt(c_pt + d) - C_pt(c_pt), C = Re sum_k hw conj(x) w m
e^{-2 pi i k.d} / s2 (tomo_warp.TiltTerms.cross: x the image cut afresh, m its own half map's projection, w the tilt's
CTF x dose weight, s2 the noise per shell) tabulated on a grid of offsets about the start c_pt (the tilt's field
from TomoPolish's first stage) and read by bicubic interpolation; the Gaussian log-likelihood of the image is
2 a_t S_pt(d_pt) + const, a_t = sum C / sum P of the tilt at the start (its amplitude).

The prior strengths are chosen by held-out tilts (`choose`): every second frame in dose order is left out, the
trajectories fitted on the others (the left-out frames' displacements are then the prior's interpolation between
their neighbours), and the left-out images' log-likelihood at those displacements compared with no motion. The
largest held-out gain chooses (s_vel, s_div), then s_acc; a gain under MIN_Z standard errors: no motion (all zero).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import _lbfgs

VEL_GRID = (0.025, 0.05, 0.1, 0.2, 0.4)     # s_vel tried (Å per e/Å^2)
DIV_GRID = (300.0, 1000.0, 3000.0, 10000.0)  # s_div tried (Å)
ACC_RATIOS = (1.0, 0.3, 0.1)                 # s_acc / s_vel tried after the best (s_vel, s_div) without it
S_POS = 5.0                                  # prior sd of the offsets (Å; fit gauge "offset" only)
MODE_FLOOR = 1e-5                            # eigenvalues kept: >= this x the largest
MAX_BLOCK = 12000                            # particles per prior block (larger half sets: split along x)
WALL = 100.0                                 # nats / Å^2 beyond 0.9 x the surfaces' range
MIN_Z = 3.0                                  # a held-out gain counts from this many standard errors above zero
MAX_CHUNK_BYTES = 1e9                        # band_surfaces: products of one chunk of particles at most (less when the
                                             # device has less room: work_bytes)
KERNEL_COPIES = 4                            # kernel_basis: n x n float64 arrays at once (K, the distances' and eigh's
                                             # work, U)


def relion_equivalent(sig_vel: float, sig_div: float, frame_dose: float, scaled_by_dose: bool = True) -> tuple:
    """(s_vel Å per e/Å^2, s_div Å) of this module for relion_tomo_align's --s_vel / --s_div at frame_dose e/Å^2 per
    tilt. The motion prior as published (Zivanov et al. 2022, Eqs. 38-42, with its exponential kernel, the one the
    RELION 5 tutorial uses): per-frame velocity covariance (sig_vel f)^2 exp(-|X_p - X_q| / (sig_div f)), velocities =
    basis x coefficients with the prior cost |x|^2 beside a data term of negative, noise-weighted cross-correlations
    - a coefficient variance of 1/2 where this module's prior is N(0, 1), if that data term is on the scale of a
    log-likelihood (an assumption). f = frame_dose unless --abs_params (then f = 1 and sig_vel is Å per frame), as
    RELION's own log shows (tests/test_tomo_motion_halves.py). So s_vel = sig_vel f / (frame_dose sqrt 2), s_div =
    sig_div f. The tutorial's 0.2 / 5000 at 3 e/Å^2: 0.141 Å per e/Å^2, 15,000 Å."""
    f = float(frame_dose) if scaled_by_dose else 1.0
    return float(sig_vel) * f / (float(frame_dose) * math.sqrt(2.0)), float(sig_div) * f


# ------------------------------------------------------------------------------------------------ surfaces
def offset_grid(range_a: float, step_a: float, dev) -> torch.Tensor:
    """Offsets (P,) Å of a surface's axis, symmetric about 0 (P odd)."""
    m = max(2, int(math.ceil(range_a / step_a)))
    return torch.arange(-m, m + 1, device=dev, dtype=torch.float32) * (range_a / m)


def work_bytes(dev) -> float:
    """Memory (bytes) a temporary of this module may take on dev: half of what engine.gpu_free plans for on a GPU, a
    quarter of the host's available memory on the CPU."""
    from . import gpu
    from .engine import _host_available, gpu_free
    return 0.5 * gpu_free(dev) if gpu.is_gpu(dev) else 0.25 * _host_available()


def band_surfaces(G: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, centre: torch.Tensor, g: torch.Tensor,
                  max_bytes: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """S_p(gx, gy) = C_p(c_p + (gx, gy)) - C_p(c_p) (n, P, P: rows gy, columns gx) and C_p(c_p) (n,) for
    C_p(d) = Re sum_k G_pk exp(-2 pi i k.d) (G (n, F) on band frequencies kx, ky (F,) 1/Å; centre c (n, 2) Å).
    max_bytes: the (m, F, P) products of one chunk of particles (None: MAX_CHUNK_BYTES, less on a fuller device -
    work_bytes)."""
    n, Fn = G.shape
    P = len(g)
    if max_bytes is None:
        max_bytes = min(MAX_CHUNK_BYTES, work_bytes(G.device))
    ph = -2 * math.pi * (centre[:, 0, None] * kx[None] + centre[:, 1, None] * ky[None])
    H = G * torch.polar(torch.ones_like(ph), ph)                                   # (n, F): C_p(c_p + d)'s spectrum
    c0 = H.real.sum(1)
    ex = torch.polar(torch.ones((Fn, P), device=G.device), -2 * math.pi * kx[:, None] * g[None])    # (F, P)
    ey = torch.polar(torch.ones((Fn, P), device=G.device), -2 * math.pi * ky[:, None] * g[None])
    out = torch.empty((n, P, P), device=G.device)
    step = max(1, int(max_bytes // max(Fn * P * 8 * 2, 1)))
    for a in range(0, n, step):
        b = min(n, a + step)
        M = H[a:b, :, None] * ey[None]                                             # (m, F, P): k, gy
        out[a:b] = torch.matmul(M.transpose(1, 2), ex).real                         # (m, gy, gx)
        del M
    return out.sub_(c0[:, None, None]), c0


# ------------------------------------------------------------------------------------------------ the data
class MotionData:
    """Every image of the fitted particles that has a surface: S (N, P, P) on the offsets g (P,), particle p (N,)
    (index into X), frame f (N,) (dose order in its series), tilt t (N,) (index into the job's tilts), amplitude a (N,),
    projection B (N, 2, 3) (rows 0, 1 of A_t), residual field weights Wf (N, 9) (the tilt's control grid, zero-padded).
    Per particle X (n, 3) Å, half (n,), series (n,); per series the doses of its frames (`doses`)."""

    def __init__(self, S, g, p, f, t, a, B, Wf, X, half, series, doses: dict, grid_n: np.ndarray, dev,
                 all_pf: tuple | None = None):
        self.dev = dev
        self.S, self.g = S, g
        self.range_a = float(g[-1])
        self.p = torch.as_tensor(np.asarray(p, np.int64), device=dev)
        self.f = torch.as_tensor(np.asarray(f, np.int64), device=dev)
        self.t = torch.as_tensor(np.asarray(t, np.int64), device=dev)
        self.p_np, self.f_np, self.t_np = np.asarray(p, np.int64), np.asarray(f, np.int64), np.asarray(t, np.int64)
        self.a = torch.as_tensor(np.asarray(a, np.float32), device=dev)
        self.B = torch.as_tensor(np.asarray(B, np.float32), device=dev)
        self.Wf = torch.as_tensor(np.asarray(Wf, np.float32), device=dev)
        self.X = np.asarray(X, np.float64)
        self.half = np.asarray(half, np.int64)
        self.series = np.asarray(series, np.int64)
        self.doses = {int(k): np.asarray(v, np.float64) for k, v in doses.items()}
        self.grid_n = np.asarray(grid_n, np.int64)                    # per job tilt: its control grid (0: no field)
        self.n = len(self.X)
        # every image of the particles (particle, frame) - with a surface or not (a tilt seen by too few particles):
        # the mean-position gauge is over all of them, as the displacements written are
        self.all_p, self.all_f = (self.p_np, self.f_np) if all_pf is None else \
            (np.asarray(all_pf[0], np.int64), np.asarray(all_pf[1], np.int64))
        self.F = max((len(v) for v in self.doses.values()), default=1)
        self.base = None        # (N, 2) Å: a displacement every read adds (TomoPolish: the volume warp's, under motion)

    def save(self, path: str) -> None:
        """The terms in one file (for trying other prior strengths without cutting the particles again)."""
        torch.save(dict(S=self.S.cpu(), g=self.g.cpu(), p=self.p_np, f=self.f_np, t=self.t_np, a=self.a.cpu().numpy(),
                        B=self.B.cpu().numpy(), Wf=self.Wf.cpu().numpy(), X=self.X, half=self.half, series=self.series,
                        doses=self.doses, grid_n=self.grid_n, all_p=self.all_p, all_f=self.all_f), path)

    @classmethod
    def load(cls, path: str, dev) -> "MotionData":
        from .safeload import torch_load
        d = torch_load(path, map_location=None)
        return cls(d["S"].to(dev), d["g"].to(dev), d["p"], d["f"], d["t"], d["a"], d["B"], d["Wf"], d["X"], d["half"],
                   d["series"], d["doses"], d["grid_n"], dev,
                   (d["all_p"], d["all_f"]) if "all_p" in d else None)

    def blocks(self):
        """(series, half, particle indices) of every prior block (a half set of a series; split along x when larger
        than MAX_BLOCK)."""
        out = []
        for s in np.unique(self.series):
            for h in np.unique(self.half):
                k = np.flatnonzero((self.series == s) & (self.half == h))
                if not len(k):
                    continue
                parts = max(1, int(math.ceil(len(k) / MAX_BLOCK)))
                k = k[np.argsort(self.X[k, 0], kind="stable")]
                for q in np.array_split(k, parts):
                    out.append((int(s), int(h), q))
        return out

    def ll(self, d: torch.Tensor, sel: torch.Tensor | None = None) -> torch.Tensor:
        """2 a S(d) (m,) of the images sel (index tensor; None: all) at displacements d (m, 2) Å."""
        S = self.S if sel is None else self.S[sel]
        a = self.a if sel is None else self.a[sel]
        if self.base is not None:
            d = d + (self.base if sel is None else self.base[sel])
        return self._sample(S, a, d)

    def _sample(self, S: torch.Tensor, a: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        q = (d / self.range_a).reshape(-1, 1, 1, 2).to(S.dtype)
        v = F.grid_sample(S[:, None], q, mode="bicubic", padding_mode="border", align_corners=True).reshape(-1)
        return 2 * a * v.float()


def kernel_basis(X: np.ndarray, s_div: float, dev) -> torch.Tensor:
    """L = U Lambda^(1/2) (n, r) of K = exp(-|X_p - X_q| / s_div) (modes >= MODE_FLOOR x the largest), so that
    u = L c with c ~ N(0, I) has covariance K. Made on dev when its free memory holds KERNEL_COPIES n x n float64
    arrays, else on the CPU (refused when the host has no room either: MAX_BLOCK sets n)."""
    from . import gpu
    from .engine import _host_available, gpu_free
    n = len(X)
    need = KERNEL_COPIES * 8.0 * n * n
    d = gpu.exact_device(dev)                                          # (float64: the CPU on MPS)
    if gpu.is_gpu(d) and gpu_free(d) < need:
        d = torch.device("cpu")
    if not gpu.is_gpu(d) and _host_available() < need:
        raise MemoryError(f"the motion prior of {n} particles needs {need / 1e9:.1f} GB ({KERNEL_COPIES} x {n}^2 "
                          f"float64), more than the GPU or the host has free")
    Xt = torch.as_tensor(X, dtype=torch.float64, device=d)
    K = torch.cdist(Xt, Xt).div_(-max(s_div, 1e-6)).exp_()        # in place (= exp(-|X_p - X_q| / s_div))
    try:
        lam, U = torch.linalg.eigh(K)
    except RuntimeError:                                           # (a GPU solver failure: the CPU)
        lam, U = torch.linalg.eigh(K.cpu())
    keep = lam >= MODE_FLOOR * float(lam.max())
    return (U[:, keep] * lam[keep].clamp_min(0).sqrt()[None]).float().to(dev)


# ------------------------------------------------------------------------------------------------ the fit
def gauge_weights(md: MotionData) -> torch.Tensor:
    """(n, F) weights of each particle's frames in its mean position: uniform over the frames it has an image in (the
    refined centre is the position all its images agree on; frames without an image weigh nothing). All its images
    count (md.all_p / all_f), also those on tilts without a surface."""
    W = torch.zeros((md.n, md.F), device=md.dev)
    W[torch.as_tensor(md.all_p, device=md.dev), torch.as_tensor(md.all_f, device=md.dev)] = 1.0
    return W / W.sum(1, keepdim=True).clamp_min(1)


def fit(md: MotionData, s_vel: float, s_div: float, s_acc: float = 0.0, train: np.ndarray | None = None,
        fields: bool = False, sigma_field: float = 10.0, iters: int = 300, bases: dict | None = None,
        gauge: str = "mean", log=None) -> dict:
    """Trajectories (and, fields, the tilts' residual warp) maximising the images' log-likelihood + the priors.
    fields is off by default (every caller): one field fitted with both half sets' trajectories lets one half's images
    move the other half's particles.
    gauge "mean": each trajectory relative to its mean over the particle's images (gauge_weights: the refined centre
    stays the particle's mean position, D = traj - mean); "offset": a free 3D offset per particle (prior N(0, S_POS^2))
    plus the trajectory from the first frame - on the tutorial's HIV CA offsets fitted on half of the tilts lowered the
    other half's log-likelihood below no change at all (a refit of what the refinement had already fitted: noise), so
    "mean" is the model. s_vel 0: no motion (D = 0; "offset": offsets alone). train (N,) bool: the images used (None:
    all). bases: {(block key, s_div): L} reused between calls. Returns dict(D (n, F, 3) Å per particle and frame,
    V (T, 9, 2) Å residual control values, loss).
    Without fields each half set is fitted by an optimisation of its own (its blocks, its particles' images): one
    L-BFGS over both half sets shared its step lengths, curvature pairs and stopping test between them, so a half
    set's trajectories moved (0.003 Å on the synthetic test) when only the other half set's images changed
    (tests/test_tomo_motion_halves.py); now they are a function of the half set's own terms alone (gold standard)."""
    blocks = md.blocks()
    bases = {} if bases is None else bases
    if fields:                                  # (one residual field for both half sets: one optimisation)
        return _fit_set(md, blocks, None if train is None else np.flatnonzero(train), s_vel, s_div, s_acc, fields,
                        sigma_field, iters, bases, gauge, log)
    img_half = md.half[md.p_np]
    out = None
    for h in np.unique(md.half):
        b_h = [b for b in blocks if b[1] == int(h)]
        k = img_half == h
        if train is not None:
            k = k & np.asarray(train, bool)
        o = _fit_set(md, b_h, np.flatnonzero(k), s_vel, s_div, s_acc, False, sigma_field, iters, bases, gauge, log,
                     rows=np.flatnonzero(md.half == h))
        if out is None:
            out = o
        else:                                   # (each run's D is zero outside its half set's particles)
            out = dict(D=out["D"] + o["D"], V=None, loss=out["loss"] + o["loss"])
    if out is None:
        out = dict(D=torch.zeros((md.n, md.F, 3), device=md.dev), V=None, loss=0.0)
    return out


def _fit_set(md: MotionData, blocks: list, sel_np: np.ndarray | None, s_vel: float, s_div: float, s_acc: float,
             fields: bool, sigma_field: float, iters: int, bases: dict, gauge: str, log=None,
             rows: np.ndarray | None = None) -> dict:
    """`fit` over the prior blocks `blocks` and the images sel_np (indices; None: all), one L-BFGS. rows: the particles
    this run may move (gauge "offset": their offsets; None: all); D is zero for every other particle."""
    dev = md.dev
    T = len(md.grid_n)
    sel = None if sel_np is None else torch.as_tensor(np.asarray(sel_np, np.int64), device=dev)
    co = torch.zeros((md.n, 3), device=dev, requires_grad=gauge == "offset")
    off_rows = None if rows is None else torch.as_tensor(np.asarray(rows, np.int64), device=dev)
    params = [co] if gauge == "offset" else []
    Wg = gauge_weights(md) if gauge == "mean" else None
    cs, Ls, steps = [], [], []
    for (s, h, idx) in blocks:
        e = md.doses[s]
        dE = torch.as_tensor(np.diff(e), dtype=torch.float32, device=dev)            # (F_s - 1,)
        if s_vel > 0 and len(e) > 1:
            key = (s, h, int(idx[0]), len(idx), float(s_div))
            if key not in bases:
                bases[key] = kernel_basis(md.X[idx], s_div, dev)
            L = bases[key]
            c = torch.zeros((len(e) - 1, L.shape[1], 3), device=dev, requires_grad=True)
            params.append(c)
        else:
            L = c = None
        cs.append(c)
        Ls.append(L)
        steps.append(dE)
    V = torch.zeros((T, 9, 2), device=dev, requires_grad=True) if fields else None
    if V is not None:
        params.append(V)
        node = torch.zeros((T, 9), device=dev)
        for t, n in enumerate(md.grid_n):
            node[t, :int(n) * int(n)] = 1.0
        multi = torch.as_tensor(md.grid_n > 1, device=dev)
    idx_t = [torch.as_tensor(idx, device=dev) for (_, _, idx) in blocks]
    p_img = md.p if sel is None else md.p[sel]
    f_img = md.f if sel is None else md.f[sel]
    B_img = md.B if sel is None else md.B[sel]
    if fields:
        t_img = md.t if sel is None else md.t[sel]
        W_img = md.Wf if sel is None else md.Wf[sel]
    # L-BFGS revisits the same images on every line-search evaluation.
    surfaces = md.S if sel is None else md.S[sel]
    weights = md.a if sel is None else md.a[sel]

    def displacements():
        """D (n, F, 3) and the velocities' prior terms."""
        D = torch.zeros((md.n, md.F, 3), device=dev)
        prior = 0.5 * ((co if off_rows is None else co[off_rows]) ** 2).sum() if gauge == "offset" else \
            torch.zeros((), device=dev)
        for c, L, dE, it in zip(cs, Ls, steps, idx_t):
            if c is None:
                continue
            u = s_vel * torch.einsum("pr,jrd->jpd", L, c)                            # (F_s - 1, n_b, 3)
            traj = torch.cumsum(dE[:, None, None] * u, 0)                           # frames 1 .. F_s - 1
            D = D.index_put((it[:, None], torch.arange(1, 1 + len(dE), device=dev)[None]),
                            traj.transpose(0, 1), accumulate=True)
            prior = prior + 0.5 * (c ** 2).sum()
            if s_acc > 0 and len(dE) > 1:
                prior = prior + ((u[1:] - u[:-1]) ** 2).sum() / (2 * s_acc ** 2)
        if gauge == "offset":
            cm = co if off_rows is None else torch.zeros_like(co).index_copy(0, off_rows, co[off_rows])
            D = D + S_POS * cm[:, None, :]
        else:
            D = D - (Wg[:, :, None] * D).sum(1, keepdim=True)
        return D, prior

    def image_d(D):
        d = torch.einsum("nij,nj->ni", B_img, D[p_img, f_img])
        if V is not None:
            d = d + (W_img[:, :, None] * V[t_img]).sum(1)
        return d

    # the objective per image, summed in float64: the sum over 10^5 - 10^6 images in float32 hid the first steps'
    # changes (L-BFGS stopped at once on an unchanged loss: HIV, offsets 0.01 Å)
    scale = 1.0 / max(1, len(p_img))
    from . import gpu
    wd = gpu.wide(dev)                                             # float64 (float32 on MPS)
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, max_eval=int(iters * 1.5), history_size=20,
                            tolerance_grad=1e-9, tolerance_change=1e-14, line_search_fn="strong_wolfe") if params else None
    R = 0.9 * md.range_a

    base = None if md.base is None else (md.base if sel is None else md.base[sel])

    def objective():
        D, prior = displacements()
        d = image_d(D)
        dr = d if base is None else d + base                       # (where the surfaces are read)
        f = -md._sample(surfaces, weights, dr).to(wd).sum() + prior.to(wd) + WALL * (torch.relu(dr.abs() - R) ** 2).to(wd).sum()
        if V is not None:
            Vn = V * node[:, :, None]
            f = f + 1e-6 * (Vn ** 2).sum().to(wd)
            if sigma_field > 0:                                     # (0: no prior on the spread, as fit_grid)
                mean = Vn.sum(1, keepdim=True) / node.sum(1).clamp_min(1)[:, None, None]
                spread = (((Vn - mean) * node[:, :, None]) ** 2).sum((1, 2))
                f = f + ((spread * multi).sum() / (2 * sigma_field ** 2)).to(wd)
        return f * scale

    def evaluate() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        f = objective()
        f.backward()
        # L-BFGS retains its first loss. Release its autograd graph before
        # capturing a later backward pass on a different stream.
        return f.detach()

    # Capture only the loss and gradient. The line search and stopping test
    # still run in L-BFGS, which updates the same parameter buffers in place.
    replay = None
    calls = 0

    def closure():
        nonlocal calls, replay
        calls += 1
        if calls == 4 and iters >= 12 and gpu.sm80_or_newer(dev) and not gpu.stream_capturing():
            with gpu.optional_kernel("motion objective graph", fallback_on_oom=True):
                replay = gpu.capture_tensor(dev, evaluate)
        return evaluate() if replay is None else replay()

    t0 = time.time()
    if params:
        _lbfgs.minimize(opt, closure)
    with torch.no_grad():
        loss = float(objective()) / scale
        D, _ = displacements()
    out = dict(D=D.detach(), V=None if V is None else (V * node[:, :, None]).detach(), loss=loss)
    if log is not None:
        log(f"[motion] fit s_vel {s_vel:g}, s_div {s_div:g}, s_acc {s_acc:g}: loss {loss:.1f} ({time.time() - t0:.1f} s)")
    return out


def image_displacements(md: MotionData, D: torch.Tensor, sel: torch.Tensor | None = None) -> torch.Tensor:
    """[A_t D_pf]_xy (m, 2) Å of the images sel (None: all)."""
    p, f, B = (md.p, md.f, md.B) if sel is None else (md.p[sel], md.f[sel], md.B[sel])
    return torch.einsum("nij,nj->ni", B, D[p, f])


def heldout_frames(md: MotionData) -> np.ndarray:
    """Training images (N,) bool: even frames in dose order (the odd ones held out)."""
    return md.f_np % 2 == 0


def heldout_score(md: MotionData, out: dict, test: np.ndarray) -> np.ndarray:
    """Log-likelihood (nats) per particle (n,) of its held-out images test (N,) bool at a fit's displacements (no
    field: the fits that choose the priors leave the tilts' warp as it is)."""
    sel = torch.as_tensor(np.flatnonzero(test), device=md.dev)
    with torch.no_grad():
        v = md.ll(image_displacements(md, out["D"], sel), sel)
        from . import gpu
        wd = gpu.wide(md.dev)
        return torch.zeros(md.n, dtype=wd, device=md.dev).index_add_(0, md.p[sel], v.to(wd)).cpu().numpy().astype(np.float64)


def gain_z(g: np.ndarray) -> float:
    """z of a held-out gain from its per-particle terms g (n,): sum g / (sd(g) sqrt(n)) over the particles that have
    held-out images (paired differences: the same images under two models)."""
    g = np.asarray(g, np.float64)
    g = g[g != 0]
    if len(g) < 3 or g.std() == 0:
        return 0.0
    return float(g.sum() / (g.std(ddof=1) * math.sqrt(len(g))))


def choose(md: MotionData, s_vel: float = 0.0, s_div: float = 0.0, s_acc: float = 0.0, log=print,
           iters: int = 300) -> dict:
    """The prior strengths by held-out frames: (s_vel, s_div) over VEL_GRID x DIV_GRID (or the given value), then
    s_acc over ACC_RATIOS x s_vel (or the given one), then each of the three not given moved by factors of 2 while
    the gain rises (a best value at a grid's edge is followed out); gains = held-out log-likelihood minus that of no
    motion. The best choice stands only when its gain is >= MIN_Z standard errors above zero (gain_z over the
    particles: the largest of some 30 noisy gains is positive by chance). Returns dict(s_vel, s_div, s_acc (0 = none),
    gain, z, table [(s_vel, s_div, s_acc, gain, z)], base) with s_vel 0 (and the best rejected one as `rejected`) when
    no choice gains enough."""
    tr = heldout_frames(md)
    te = ~tr
    cache = {}
    base = heldout_score(md, dict(D=torch.zeros((md.n, md.F, 3), device=md.dev)), te)      # no motion: zero
    table = []
    done, zs = {}, {}

    def gain(v, dv, a):
        key = (round(v, 6), round(dv, 3), round(a, 6))
        if key not in done:
            if dv not in cache:
                cache.clear()                                      # one s_div's bases at a time (GPU memory)
                cache[dv] = {}
            gp = heldout_score(md, fit(md, v, dv, a, train=tr, fields=False, iters=iters, bases=cache[dv]), te) - base
            g, z = float(gp.sum()), gain_z(gp)
            done[key] = g
            zs[key] = z
            table.append((v, dv, a, round(g, 2), round(z, 2)))
            log(f"[motion] held-out tilts: s_vel {v:g}, s_div {dv:g} Å, s_acc {a:g}: gain {g:+.1f} nats (z {z:.1f})")
        return done[key]

    acc0 = s_acc if s_acc > 0 else 0.0
    if s_vel > 0 and s_div > 0:                                    # both given: used as given, the gain reported
        g = gain(s_vel, s_div, acc0)
        z = zs[(round(s_vel, 6), round(s_div, 3), round(acc0, 6))]
        return dict(s_vel=s_vel, s_div=s_div, s_acc=acc0, gain=round(g, 2), z=round(z, 2), table=table,
                    base=round(float(base.sum()), 2), given=True)
    best = (0.0, 0.0, 0.0, 0.0)
    for dv in ((s_div,) if s_div > 0 else DIV_GRID):
        for v in ((s_vel,) if s_vel > 0 else VEL_GRID):
            g = gain(v, dv, acc0)
            if g > best[3]:
                best = (v, dv, acc0, g)
    if best[0] > 0 and s_acc <= 0:
        for r in ACC_RATIOS:
            g = gain(best[0], best[1], r * best[0])
            if g > best[3]:
                best = (best[0], best[1], r * best[0], g)
    if best[0] > 0:                                                # follow each free value out by factors of 2
        for which, free in ((0, s_vel <= 0), (1, s_div <= 0), (2, s_acc <= 0 and best[2] > 0)):
            if not free:
                continue
            for fac in (2.0, 0.5):
                for _ in range(3):
                    q = list(best[:3])
                    q[which] *= fac
                    g = gain(*q)
                    if g <= best[3]:
                        break
                    best = (q[0], q[1], q[2], g)
    z = zs.get((round(best[0], 6), round(best[1], 3), round(best[2], 6)), 0.0) if best[0] > 0 else 0.0
    out = dict(s_vel=best[0], s_div=best[1], s_acc=best[2], gain=round(float(best[3]), 2), z=round(z, 2), table=table,
               base=round(float(base.sum()), 2))
    if best[0] > 0 and z < MIN_Z:
        log(f"[motion] the best held-out gain ({best[3]:+.1f} nats) is {z:.1f} standard errors above zero (< {MIN_Z:g}): "
            "no motion")
        out.update(rejected=dict(s_vel=best[0], s_div=best[1], s_acc=best[2], gain=out["gain"], z=out["z"]),
                   s_vel=0.0, s_div=0.0, s_acc=0.0, gain=0.0, z=0.0)
    return out


# ------------------------------------------------------------------------------------------------ statistics
def displacement_stats(D: np.ndarray, pre: np.ndarray, img_p: np.ndarray, img_f: np.ndarray,
                       img_t: np.ndarray, B: np.ndarray) -> dict:
    """Per-particle image displacements about each tilt's mean ([A_t D]_xy minus the tilt's mean over its
    particles: what a per-tilt shift cannot do), RMS by pre-exposure terciles, and the 3D trajectories' RMS about each
    particle's mean position and in each particle's first frame - over the frames it has an image in only. img_*: every
    image (particle, frame, job tilt), B its projection rows, pre its tilt's pre-exposure."""
    img_p, img_f = np.asarray(img_p, np.int64), np.asarray(img_f, np.int64)
    d2 = np.einsum("nij,nj->ni", B, D[img_p, img_f])
    rel = d2.copy()
    for t in np.unique(img_t):
        k = img_t == t
        rel[k] -= rel[k].mean(0)
    mag = np.sqrt((rel ** 2).sum(1))
    edges = np.unique(np.r_[0, np.percentile(pre, [33, 67]), np.inf])
    terc = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (pre >= lo) & (pre < hi)
        if k.any():
            terc.append(dict(pre_from=round(float(lo), 1), pre_to=round(float(min(hi, pre.max())), 1),
                             rms_a=round(float(np.sqrt((mag[k] ** 2).mean())), 3)))
    seen = np.zeros(D.shape[:2], bool)                 # the frames each particle has an image in: only those count
    seen[img_p, img_f] = True
    has = seen.any(1)
    w = seen / np.maximum(seen.sum(1, keepdims=True), 1)
    Dm = D - (w[..., None] * D).sum(1, keepdims=True)
    first = D[np.arange(len(D)), seen.argmax(1)][has]    # each particle's first frame with an image
    return dict(about_tilt_mean_rms_a=round(float(np.sqrt((mag ** 2).mean())), 3), by_dose=terc,
                trajectory_rms_a=round(float(np.sqrt((Dm[seen] ** 2).sum(-1).mean())), 3),
                first_frame_rms_a=round(float(np.sqrt((first ** 2).sum(-1).mean())), 3) if len(first) else 0.0)
