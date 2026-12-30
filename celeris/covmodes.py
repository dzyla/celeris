# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes of variation from the covariance of the density (Modes3D method "covariance"): the second moments of the
particles' residuals are fitted by a low-rank covariance, its eigenvectors are the modes, and every particle's
coordinates follow from one weighted least-squares solve on that fixed basis. Outputs: the mean, unit-norm modes, their
sd, and every particle's coordinates and their sd (modes.solve returns them).

Model (particle i at its refined pose A_i, shift t_i, CTF_i, contrast scale a_i):

    x_i = a_i CTF_i P_i (mu + d_i) + n_i,       E[d_i] = 0,  Cov(d_i) = Sigma = U U^T  (U: voxels x K),

n_i white per Fourier shell (variance sigma^2(k)). The residual r_i = x_i - a_i CTF_i P_i mu, whitened per shell and
written as 2P real numbers rho_i (real and imaginary parts of the band's frequencies; of the kx = 0 column only ky > 0,
so no coefficient appears twice), has E[rho_i rho_i^T] = Q_i Sigma Q_i^T + I with Q_i = sigma^-1 a_i CTF_i P_i. The
covariance is the least-squares fit of the second moments (method of moments; Katsevich, Katsevich & Singer, SIAM J
Imaging Sci 8:126, 2015; Anden & Singer, SIAM J Imaging Sci 11:1441, 2018), in low-rank form and without the diagonal:

    L(U) = sum_i sum_{p != q} (rho_ip rho_iq - (B_i B_i^T)_pq)^2,      B_i = Q_i U  (2P x K).

Leaving out the diagonal (p = q) removes the noise from the objective altogether (white noise has no off-diagonal
second moment), so neither its level nor its bias from the heterogeneity enters the modes; the noise per shell only
sets the whitening. With b_i = B_i^T rho_i, G_i = B_i^T B_i and |B_ip|^2 the squared norm of row p,

    L = sum_i [ -2 |b_i|^2 + 2 sum_p rho_ip^2 |B_ip|^2 + |G_i|_F^2 - sum_p |B_ip|^4 ] + const,
    dL/dB_i = 4 [ B_i G_i - rho_i b_i^T + diag(rho_ip^2 - |B_ip|^2) B_i ],

so every gradient needs, per image, the K projections of U, K x K products and one back-projection of K values per
frequency (the adjoint of the projection). The projections sample the modes' Hermitian half-grid spectra stored
channels last (ft_half: each grid point's 2K values in one read), by splat.slices on a GPU (a Triton kernel; its
adjoint adds into the grid with atomics) or grid_sample elsewhere; the per-image gradients are written out
(plain_grad, weighted_grad: no autograd graph per batch). The target T_i = S^T M S is kept as three vectors and a 3 x 3
matrix (target), so its products with B_i are small batched matrix products. U is a real-space map per column, U =
Sym(lowpass(mask * V)): the solvent mask, the band limit and the user's symmetry are in the parametrisation (their
adjoint by autograd, once per pass). The fit:

  1. mean mu = an ordinary reconstruction of the particles (each image back-projected once, Wiener-regularised per
     shell, particle sphere); a_i = the least-squares coefficient of the whitened image on the whitened projection of
     mu (unit weights first for the noise, then whitened), so rho_i is orthogonal to that projection c_i; the modes'
     projections are taken orthogonal to c_i too and the noise's -c c^T enters the target: Cov(rho_i) =
     (I - c c^T)(B B^T + I)(I - c c^T). Without it the scale absorbed part of every mode that overlaps the mean.
  2. start: block power iteration (K + 4 random smooth masked maps, 3 passes) on the debiased second-moment operator
     Y = sum_i Q_i^T (rho_i rho_i^T - diag(rho_i^2)) Q_i X, preconditioned on both sides by the sampling density D(k)
     (the shell means of sum_i CTF_i^2 / sigma^2 over the 3D grid), Rayleigh-Ritz to K, scaled by an exact line search.
  3. plain fit: conjugate-gradient steps (Polak-Ribiere) on Delta = D^-1(dL/dV) (sum_i G_i)^-1 (left: the sampling
     density per shell; right: the data Gram of U - the scaled gradient of low-rank fits, so the rate does not depend
     on the modes' relative variances), each with an exact line search: L(V - alpha Delta) is a quartic in alpha whose
     coefficients one pass gives (projections of U and Delta, K x K products) - a pass over LINE_SUBSET (16,384)
     random particles, its sums scaled to all (sums over particles: the subset estimates the quartic and the shells'
     model power; the data's power per shell is fixed and taken from the start's full pass).
  4. weighted fit (WEIGHTED rounds): the same off-diagonal residual E_i = (rho rho^T + c c^T - B B^T)_off weighted by
     the plain fit's covariance, tr(E_i P_i E_i P_i), P_i = Sigma0_i^-1 = I - Y_i Y_i^T (Y = B0 (I + G0)^-1/2, in
     noise-scaled units) - the efficient weighting of a covariance fit (generalised method of moments, Hansen 1982):
     the plain fit counts the variance of the strong low-frequency signal into every cross product. Its quartic line
     search is exact too (quartic_weighted). The diagonal stays out, so the noise level still only scales.
  5. stopping: 10 % of the particles are held out (HOLDOUT); each stage stops where their marginal log-likelihood
     under N(0, diag(noise) + B B^T) is highest (PATIENCE 2). Fitted to its optimum the moment fit takes up noise
     (synthetic domain motion: the training likelihood rises while the held-out one falls). Then (REFIT) the whole
     fit again on every particle with the numbers of steps the held-out particles chose.
  6. modes = eigenvectors of U^T U in real space (unit norm, ordered by variance lambda_k, sd_k = sqrt(lambda_k), the
     largest voxel positive); the noise per shell re-estimated as the residual power less the model's.
  7. coordinates, one pass on the fixed basis W = (sd_k u_k): the posterior mean and variance under z ~ N(0, I),
     z_i = (I + B_i^T B_i)^-1 B_i^T rho_i, Var = diag (I + B_i^T B_i)^-1 (B_i = Q_i W) - a ridge solve, not iterated.

Tried and left out: per-image scalar weights 1 / (1 + g_i)^2 (synthetic domain motion: variance captured 0.917 ->
0.904); a weighted fit with the diagonal and an explicit noise term (the modes shrank step after step: the residual's
non-white remainder sat on the diagonal); stopping on the held-out particles' loss L instead of their likelihood (the
hard scene stopped after 4 steps, k-NN state accuracy 0.895).

The returned dict is modes.solve's (mean, basis, sd, z, z_var, scale, mask, sigma2, history ...), so Modes3D's files,
summary and per-particle columns, ModeMaps, the volume explorer, StatePathway, the mode check and MaskCreate's
variability read it unchanged.

Measured (docs/covariance-modes.md has the tables): synthetic domain motion (tests/test_modes.py scene, 3,000
particles) |r(z1, u)| 0.982, two states 100 % in a mixture, no motion halves |cc| <= 0.03; a harder synthetic
scene (50,000, 8 modes) k-NN state accuracy 0.957. EMPIAR-10076 (87,327, 8 modes, 8 A): k-NN of the published
major / minor classes 0.932 / 0.659, mixture ARI 0.535 / 0.442, 4 of 8 modes reproduce between the half sets;
EMPIAR-10180 (139,710, 10 A): canonical correlations with cryoDRGN's z 0.843 / 0.795.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from .clock import since
from .engine import TWO_PI, ctf_2d, freqs, has_bfactor, release_cache

N_POWER = 3             # block power iterations of the start
OVERSAMPLE = 4          # extra random maps in the start's block (Rayleigh-Ritz keeps the K best)
CG = True               # conjugate directions (else preconditioned steepest descent)
WEIGHTED = 1            # rounds of the weighted fit after the plain one (Sigma0^-1 on both sides, diagonal still out)
HOLDOUT = 0.1           # share of the particles held out of the fit: it stops where their likelihood is highest
HOLDOUT_MAX = 0         # ... at most this many when > 0 (they only rank the steps)
REFIT = True            # after the held-out particles chose the steps, the fit again on all particles (2x the time;
                        # without it the synthetic hard scene's held-out log-likelihood 3924.69 -> 3924.51)
PATIENCE = 2            # steps without a higher held-out log-likelihood before the fit stops
STAGE_TOL = 0.0         # a step counts as better only when its held-out gain exceeds this share of the stage's gain
LINE_SUBSET = 16384     # the line search's quartic and the shells' model power from this many random particles
PILOT_WEIGHT = 1.0      # the weighted fit's Sigma0 = I + w B0 B0^T (synthetic: w 0.2 held-out log-likelihood +0.36 /
                        # +0.06 nats per particle on the domain motion / easy scene; the real-data runs used 1)
GRAM_RIDGE = 1e-3       # the right preconditioner (sum_i G_i)^-1 regularised by this x its mean eigenvalue


# --------------------------------------------------------------------------------------------- real-space helpers
def _kernel(b: int, G: int, dev) -> torch.Tensor:
    """abinitio.Volume._kernel: sinc^2(x / G) per axis, the trilinear interpolation's real-space factor."""
    x = (torch.arange(b, device=dev, dtype=torch.float32) - b // 2) / G
    return torch.special.sinc(x) ** 2


def ft_stack(U: torch.Tensor, G: int, grid_correct: bool = True) -> torch.Tensor:
    """Real maps U (C, b, b, b) -> their spectra on the padded, centred grid as (2C, G, G, G) real / imaginary channels:
    abinitio.Volume.set_real for a stack, written with differentiable operations (the gradient of the moment fit is
    the adjoint of this and of the projection)."""
    C, b = U.shape[0], U.shape[1]
    dev = U.device
    pad = G // b
    if grid_correct:
        k = _kernel(b, G, dev)
        U = U / (k[:, None, None] * k[None, :, None] * k[None, None, :])
    pos = (torch.arange(b, device=dev) - b // 2) % G
    t = U.new_zeros((C, G, G, G))
    t = t.index_put((torch.arange(C, device=dev)[:, None, None, None], pos[None, :, None, None],
                     pos[None, None, :, None], pos[None, None, None, :]), U)
    f = torch.fft.fftn(t, dim=(1, 2, 3), norm="forward")
    f = torch.fft.fftshift(f, dim=(1, 2, 3)) * (b * pad ** 3)
    return torch.stack([f.real, f.imag], 1).reshape(2 * C, G, G, G)


def ft_half(U: torch.Tensor, G: int, grid_correct: bool = True) -> torch.Tensor:
    """ft_stack's spectra as the Hermitian half grid, channels last: (G, G, G // 2 + 1, 2C) float32, x >= 0 (index
    kx), y / z centred (index k + G / 2), the re / im of each map adjacent - half the memory, and each grid point's
    channels in one read (slices). Differentiable."""
    C, b = U.shape[0], U.shape[1]
    dev = U.device
    pad = G // b
    if grid_correct:
        k = _kernel(b, G, dev)
        U = U / (k[:, None, None] * k[None, :, None] * k[None, None, :])
    pos = (torch.arange(b, device=dev) - b // 2) % G
    t = U.new_zeros((C, G, G, G))
    t = t.index_put((torch.arange(C, device=dev)[:, None, None, None], pos[None, :, None, None],
                     pos[None, None, :, None], pos[None, None, None, :]), U)
    f = torch.fft.rfftn(t, dim=(1, 2, 3), norm="forward")
    del t
    f = torch.fft.fftshift(f, dim=(1, 2)) * (b * pad ** 3)
    return torch.view_as_real(f.permute(1, 2, 3, 0)).reshape(G, G, G // 2 + 1, 2 * C)


def _slices_torch(fth: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor,
                  w: torch.Tensor) -> torch.Tensor:
    """splat.slices by grid_sample (no Triton; differentiable): (n, C, 2P)."""
    G, H, C2 = fth.shape[0], fth.shape[2], fth.shape[3]
    n, P = len(A), len(kx)
    q = kx[None, :, None] * A[:, None, 0, :] + ky[None, :, None] * A[:, None, 1, :]        # A^T (kx, ky, 0)
    neg = q[..., 0] < 0
    q = torch.where(neg[..., None], -q, q)
    g = torch.stack([(q[..., 0] + 0.5) / H * 2 - 1, (q[..., 1] + G // 2 + 0.5) / G * 2 - 1,
                     (q[..., 2] + G // 2 + 0.5) / G * 2 - 1], -1).reshape(1, n, P, 1, 3)
    s = F.grid_sample(fth.permute(3, 0, 1, 2)[None], g, mode="bilinear", padding_mode="zeros",
                      align_corners=False)[0, ..., 0].reshape(C2 // 2, 2, n, P)
    im = torch.where(neg, -s[:, 1], s[:, 1])
    out = torch.stack([s[:, 0], im], -1) * w[None, :, :, None]
    return out.permute(1, 0, 2, 3).reshape(n, C2 // 2, 2 * P)


def slices(fth: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """w (n, P) x the central slices of the half-grid spectra fth (ft_half) at orientations A (n, 3, 3), frequencies
    kx / ky (P,) times the padding: (n, C, 2P) real, re / im interleaved. Not differentiable (slices_adjoint is the
    adjoint); splat's kernel on a GPU with Triton, else grid_sample."""
    from . import splat
    if splat.enabled(fth):
        try:
            return splat.slices(fth, A, kx, ky, w)
        except Exception as e:      # noqa: BLE001 - a kernel that does not compile or launch: the torch path
            splat.disable(e)
    with torch.no_grad():
        return _slices_torch(fth, A, kx, ky, w)


def slices_adjoint(grad: torch.Tensor, gout: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor,
                   w: torch.Tensor) -> torch.Tensor:
    """grad (G, G, H, 2C) += the adjoint of slices applied to gout (n, C, 2P) (in place)."""
    from . import splat
    if splat.enabled(grad, scatter=True):
        try:
            return splat.slices_adjoint(grad, gout, A, kx, ky, w)
        except Exception as e:      # noqa: BLE001
            splat.disable(e)
    with torch.enable_grad():
        x = torch.zeros_like(grad).requires_grad_(True)
        (_slices_torch(x, A, kx, ky, w) * gout).sum().backward()
    grad += x.grad
    return grad


def _rotate(v: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """out(r) = v(R r) for maps v (C, b, b, b) ((z, y, x) arrays, r = (x, y, z) about voxel b // 2), trilinear."""
    if torch.is_grad_enabled() and v.requires_grad:
        # recomputed in the backward pass: the sampling grid (12 b^3 bytes) is not kept per operator until then (I:
        # 59 grids, 21.6 GiB at box 320)
        from torch.utils.checkpoint import checkpoint
        return checkpoint(_rotate_now, v, R, use_reentrant=False)
    return _rotate_now(v, R)


def symmetrize(U: torch.Tensor, ops: list) -> torch.Tensor:
    """The mean of U over the operators (the identity and ops), accumulated one operator at a time."""
    out = U
    for S in ops:
        out = out + _rotate(U, S)
    return out / (1 + len(ops))


def _rotate_now(v: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    b = v.shape[-1]
    dev = v.device
    r = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    q = torch.stack([x, y, z], -1) @ R.to(dev).float().T                     # (b, b, b, 3): R r
    g = (q + b // 2 + 0.5) / b * 2 - 1
    return F.grid_sample(v[None], g[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def lowpass(v: torch.Tensor, apix: float, res_a: float) -> torch.Tensor:
    """masking._lowpass for a stack (C, b, b, b) (differentiable): cosine edge from 0.9 to 1.1 x 1 / res_a."""
    n = v.shape[-1]
    k = torch.fft.fftfreq(n, device=v.device) / apix
    kz = torch.fft.rfftfreq(n, device=v.device) / apix
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    k0 = 1.0 / res_a
    w = 0.5 * (1 + torch.cos(math.pi * torch.clamp((kk - 0.9 * k0) / (0.2 * k0), 0, 1)))
    return torch.fft.irfftn(torch.fft.rfftn(v, dim=(1, 2, 3)) * w, s=v.shape[1:], dim=(1, 2, 3))


def shell_filter(v: torch.Tensor, per_shell: torch.Tensor) -> torch.Tensor:
    """Each map of the stack (C, b, b, b) times per_shell[round(|k| in cycles per box)] in Fourier space."""
    n = v.shape[-1]
    k = torch.fft.fftfreq(n, device=v.device) * n
    kz = torch.fft.rfftfreq(n, device=v.device) * n
    sh = torch.round(torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)).long()
    f = per_shell.to(v.device)[sh.clamp_max(len(per_shell) - 1)]
    return torch.fft.irfftn(torch.fft.rfftn(v, dim=(1, 2, 3)) * f, s=v.shape[1:], dim=(1, 2, 3))


def quartic_min(c: np.ndarray, hi: float = math.inf) -> float:
    """argmin over [0, hi] of c[0] + c[1] a + c[2] a^2 + c[3] a^3 + c[4] a^4 (c[4] > 0: bounded below)."""
    c = np.asarray(c, np.float64)
    cand = [0.0] + ([hi] if math.isfinite(hi) else [])
    d = np.array([4 * c[4], 3 * c[3], 2 * c[2], c[1]])
    if np.any(np.abs(d) > 0):
        for r in np.roots(d if abs(d[0]) > 1e-300 else d[1:]):
            if abs(r.imag) < 1e-9 * max(1.0, abs(r.real)) and 0 < r.real < hi:
                cand.append(float(r.real))
    val = [np.polyval(c[::-1], a) for a in cand]
    return float(cand[int(np.argmin(val))])


# ----------------------------------------------------------------------------- the per-image objective (pure)
# Real whitened rows: rho (m, 2P), the modes' projections Bt = B^T (m, K, 2P), the pilot's Yt = Y^T (m, K, 2P). The
# target T is a list of rank-one terms (x, y, w), T = sum w x y^T; only its off-diagonal enters.
def target(rho, c, nu, isn=None):
    """The second-moment target of an image, T = rho rho^T less the noise's off-diagonal second moment after the
    projection, -(I - c c^T) N (I - c c^T) = c (N c)^T + (N c) c^T - (c^T N c) c c^T + diagonal (N = diag(nu); its
    diagonal is never used), as (S, M): T = S^T M S, S = (rho, u, v) (m, 3, 2P), M (m, 3, 3) symmetric. isn = 1 /
    sqrt(nu): the same in noise-scaled units (D = N^-1/2 on both sides: u = D c, v = D N c, the scalar c^T N c
    unchanged). Without scales c = 0 and T = rho rho^T."""
    sN = (nu * c * c).sum(1)                                  # c^T N c per image
    if isn is None:
        r, u, v = rho, c, nu * c
    else:
        r, u, v = rho * isn, c * isn, c / isn
    M = torch.zeros((len(rho), 3, 3), device=rho.device, dtype=rho.dtype)
    M[:, 0, 0] = 1.0
    M[:, 1, 1] = -sN
    M[:, 1, 2] = 1.0
    M[:, 2, 1] = 1.0
    return torch.stack([r, u, v], 1), M


def t_diag(T):
    """diag(T): (m, 2P)."""
    S, M = T
    return ((M @ S) * S).sum(1)


def t_contract(Bt, Ct, T):
    """<T, E E^T> for E = B - alpha C as (c0, c1, c2) per image: sum_k E_k^T T E_k."""
    S, M = T
    bS = Bt @ S.transpose(1, 2)                                 # (m, K, 3)
    bM = bS @ M
    c0 = (bM * bS).sum((1, 2))
    if Ct is None:
        return c0, 0.0, 0.0
    cS = Ct @ S.transpose(1, 2)
    return c0, -2 * (bM * cS).sum((1, 2)), ((cS @ M) * cS).sum((1, 2))


def t_rows(Yt, T):
    """(T Y)^T = (Y^T S^T) M S: (m, K, 2P)."""
    S, M = T
    return ((Yt @ S.transpose(1, 2)) @ M) @ S


def obj_plain(Bt, T):
    """Per image the off-diagonal objective sum_{p != q} (T - B B^T)_pq^2 less its constant, and G_i."""
    d = (Bt * Bt).sum(1)
    Gm = Bt @ Bt.transpose(1, 2)
    lin = t_contract(Bt, None, T)[0] - (t_diag(T) * d).sum(1)
    return -2 * lin + (Gm ** 2).sum((1, 2)) - (d * d).sum(1), Gm


def plain_grad(Bt, T, power: bool = False):
    """obj_plain with its gradient written out (no autograd): per image f (m,), G_i (m, K, K) and df / dBt (m, K, 2P),
    from dL/dB = 4 [B G - T B + diag(T_pp - |B_p|^2) B]. power: the quadratic form h = -(<T, B B^T> - sum_p T_pp
    |B_p|^2) / 2 of the start's operator instead (f = h, its gradient -(T B - diag(T_pp) B))."""
    d = (Bt * Bt).sum(1)
    tq = t_diag(T)
    TB = t_rows(Bt, T)                                                          # (T B)^T
    lin = (TB * Bt).sum((1, 2)) - (tq * d).sum(1)
    if power:
        return -0.5 * lin, None, -(TB - Bt * tq[:, None, :])
    Gm = Bt @ Bt.transpose(1, 2)
    f = -2 * lin + (Gm ** 2).sum((1, 2)) - (d * d).sum(1)
    return f, Gm, 4 * (Gm @ Bt - TB + Bt * (tq - d)[:, None, :])


def obj_weighted(Bt, T, Yt):
    """Per image tr(E P E P) less its constant (noise-scaled units), E = T - B B^T with the diagonal set to 0, P =
    I - Y Y^T: the plain off-diagonal objective - 2 |E Y|^2 + |Y^T E Y|^2. (m,), G_i."""
    f, Gm = obj_plain(Bt, T)
    d = (Bt * Bt).sum(1)
    tt = t_rows(Yt, T) - Yt * t_diag(T)[:, None, :]                         # (T_off Y)^T
    MY = (Bt @ Yt.transpose(1, 2)).transpose(1, 2) @ Bt - Yt * d[:, None, :]      # (M_off Y)^T, M = B B^T
    f = f + 4 * (tt * MY).sum((1, 2)) - 2 * (MY * MY).sum((1, 2))
    X = Yt @ MY.transpose(1, 2)
    tau = Yt @ tt.transpose(1, 2)
    return f - 2 * (tau * X).sum((1, 2)) + (X * X).sum((1, 2)), Gm


def weighted_grad(Bt, T, Yt):
    """obj_weighted with its gradient written out (no autograd): f (m,), G_i, df / dBt = -4 ((P E P)_off B)^T, from
    W = P B, E W = T W - diag(T) W - B (B^T W) + diag(|B_p|^2) W, P E W = E W - Y (Y^T E W) and the diagonal of
    P E P, -2 diag(Y (E Y)^T) + diag(Y (Y^T E Y) Y^T) (E has none)."""
    f, Gm = obj_weighted(Bt, T, Yt)
    d = (Bt * Bt).sum(1)[:, None, :]
    tq = t_diag(T)[:, None, :]

    def E_of(Xt):           # (E X)^T for X (2P, K): E = (T - B B^T) with the diagonal out
        return t_rows(Xt, T) + Xt * (d - tq) - (Xt @ Bt.transpose(1, 2)) @ Bt
    Wt = Bt - (Bt @ Yt.transpose(1, 2)) @ Yt
    EW = E_of(Wt)
    Zt = EW - (EW @ Yt.transpose(1, 2)) @ Yt
    EY = E_of(Yt)
    YEY = Yt @ EY.transpose(1, 2)
    dg = -2 * (Yt * EY).sum(1) + ((YEY @ Yt) * Yt).sum(1)
    return f, Gm, -4 * (Zt - Bt * dg[:, None, :])


def quartic_plain(Bt, Ct, T):
    """Per image the coefficients (m, 5) of the off-diagonal objective at B - alpha C (target T)."""
    M0 = Bt @ Bt.transpose(1, 2)
    BC = Bt @ Ct.transpose(1, 2)
    M1 = -(BC + BC.transpose(1, 2))
    M2 = Ct @ Ct.transpose(1, 2)
    q = t_diag(T)
    u = q - (Bt * Bt).sum(1)
    v = (Bt * Ct).sum(1)
    s_ = (Ct * Ct).sum(1)
    t0, t1, t2 = t_contract(Bt, Ct, T)
    out = torch.zeros((len(Bt), 5), device=gpu.exact_device(Bt.device), dtype=torch.float64)   # (MPS: on the host)
    # -2 <T, E E^T>, E = B - alpha C
    out[:, 0] += gpu.exact(-2 * t0)
    out[:, 1] += gpu.exact(-2 * t1)
    out[:, 2] += gpu.exact(-2 * t2)
    # |E^T E|_F^2
    out[:, 0] += gpu.exact((M0 * M0).sum((1, 2)))
    out[:, 1] += gpu.exact(2 * (M0 * M1).sum((1, 2)))
    out[:, 2] += gpu.exact((M1 * M1).sum((1, 2)) + 2 * (M0 * M2).sum((1, 2)))
    out[:, 3] += gpu.exact(2 * (M1 * M2).sum((1, 2)))
    out[:, 4] += gpu.exact((M2 * M2).sum((1, 2)))
    # - sum_p (u + 2 alpha v - alpha^2 s)^2 (the diagonal; its q^2 is a constant)
    out[:, 0] -= gpu.exact((u * u).sum(1) - (q * q).sum(1))
    out[:, 1] -= gpu.exact(4 * (u * v).sum(1))
    out[:, 2] -= gpu.exact(4 * (v * v).sum(1) - 2 * (u * s_).sum(1))
    out[:, 3] += gpu.exact(4 * (v * s_).sum(1))
    out[:, 4] -= gpu.exact((s_ * s_).sum(1))
    return out


def quartic_weighted(Bt, Ct, T, Yt):
    """Per image the coefficients (m, 5) of obj_weighted at B - alpha C (noise-scaled units): the plain part, and
    with MY(alpha) = M0' + alpha M1' + alpha^2 M2' (MY = (M_off Y)^T) and X = Y^T M_off Y = X0 + alpha X1 +
    alpha^2 X2, the terms 4 <t, MY> - 2 |MY|^2 - 2 <tau, X> + |X|^2."""
    out = quartic_plain(Bt, Ct, T)
    d0, d1, d2 = (Bt * Bt).sum(1), (Bt * Ct).sum(1), (Ct * Ct).sum(1)
    tt = t_rows(Yt, T) - Yt * t_diag(T)[:, None, :]
    Z0, Z1 = Bt @ Yt.transpose(1, 2), Ct @ Yt.transpose(1, 2)
    Ms = [Z0.transpose(1, 2) @ Bt - Yt * d0[:, None, :],
          -(Z0.transpose(1, 2) @ Ct + Z1.transpose(1, 2) @ Bt) + 2 * Yt * d1[:, None, :],
          Z1.transpose(1, 2) @ Ct - Yt * d2[:, None, :]]
    Xs = [Yt @ M.transpose(1, 2) for M in Ms]
    tau = Yt @ tt.transpose(1, 2)

    def ip(a, b_):
        return gpu.exact((a * b_).sum((1, 2)))
    for j in range(3):
        out[:, j] += 4 * ip(tt, Ms[j]) - 2 * ip(tau, Xs[j])
    for j in range(3):
        for k in range(3):
            out[:, j + k] += -2 * ip(Ms[j], Ms[k]) + ip(Xs[j], Xs[k])
    return out


# ---------------------------------------------------------------------------- images grouped by particle (tilts)
class Groups:
    """Rows (images) grouped by particle: gid (n_rows,) non-decreasing, the rows of a group contiguous. Tilt stacks:
    the T_p tilt images of particle p are T_p rows that share one density d_p (Cov(d_p) = Sigma), so the second-moment
    model holds for the concatenation of the particle's whitened residuals, rho_p = (rho_p1; ...; rho_pT) with
    E[rho_p rho_p^T] = B_p B_p^T + I, B_p = (B_p1; ...; B_pT). The fit takes each group's rows concatenated (the
    batch's groups zero-padded to its largest: a zero coefficient with a zero row of B adds nothing), so the per-image
    objective, its gradient and its quartic (target ... quartic_weighted) apply unchanged: B_p^T B_p = sum_t B_t^T
    B_t and B_p^T rho_p = sum_t B_t^T rho_t, and the diagonal left out is the particle's own (p = q over the
    concatenation: every cross-tilt product is kept, because the noise of two tilt images is independent)."""

    def __init__(self, gid):
        gid = np.asarray(gid, np.int64).reshape(-1)
        if len(gid) and np.any(np.diff(gid) < 0):
            raise ValueError("covmodes groups: the rows of a group must be contiguous, groups in order")
        cut = np.flatnonzero(np.diff(gid)) + 1 if len(gid) else np.zeros(0, np.int64)
        self.start = np.concatenate([[0], cut, [len(gid)]]).astype(np.int64) if len(gid) else np.zeros(1, np.int64)
        self.T = np.diff(self.start)
        self.n = len(self.T)
        self.tmax = int(self.T.max()) if self.n else 1

    def rows(self, u):
        """The row positions of groups u (a slice: a slice; else a LongTensor)."""
        if isinstance(u, slice):
            return slice(int(self.start[u.start]), int(self.start[u.stop]))
        u = np.asarray(u, np.int64)
        return torch.as_tensor(np.concatenate([np.arange(self.start[g], self.start[g + 1]) for g in u])
                               if len(u) else np.zeros(0, np.int64))

    def layout(self, u, L0: int, dev) -> "_Layout":
        T = self.T[u] if isinstance(u, slice) else self.T[np.asarray(u, np.int64)]
        return _Layout(T, L0, dev)


class _Layout:
    """One batch of groups: row r is slot si[r] of group gi[r]; cat / split between rows (m, ..., L0) and the
    groups' concatenations (g, ..., tmax L0)."""

    def __init__(self, T: np.ndarray, L0: int, dev):
        T = np.asarray(T, np.int64)
        self.g, self.tmax, self.L0 = len(T), int(T.max()) if len(T) else 1, int(L0)
        first = np.repeat(np.concatenate([[0], np.cumsum(T)[:-1]]), T)
        self.gi = torch.as_tensor(np.repeat(np.arange(len(T)), T), device=dev)
        self.si = torch.as_tensor(np.arange(int(T.sum())) - first, device=dev)
        self.valid = self.cat(torch.ones((int(T.sum()), L0), device=dev))
        self.observed = None            # (g, tmax L0) 1 / 0: the coefficients observed (images hook's valid), else None

    def observe(self, ok: torch.Tensor) -> None:
        """ok (m, L0 / 2) bool per image coefficient (the images hook's valid): those not observed count as padding."""
        self.observed = self.cat(ok.repeat_interleave(2, dim=1).float())
        self.valid = self.valid * self.observed

    def cat(self, x: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros((self.g, self.tmax) + tuple(x.shape[1:]))
        out[self.gi, self.si] = x
        out = out.movedim(1, -2)
        return out.reshape(out.shape[:-2] + (-1,))

    def split(self, y: torch.Tensor) -> torch.Tensor:
        return y.reshape(y.shape[:-1] + (self.tmax, self.L0)).movedim(-2, 1)[self.gi, self.si]

    def tile(self, v: torch.Tensor) -> torch.Tensor:
        return v.repeat(self.tmax)

    def per_row(self, a: torch.Tensor) -> torch.Tensor:
        return a[self.gi]


# ------------------------------------------------------------------------------------------------------- solver
def solve(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, n_comp: int = 3, filter_res_a: float = 8.0,
          n_iter: int = 12, lam: float = 0.01, sym: str = "C1", mask: torch.Tensor | None = None,
          highpass_a: float = 0.0, scale: bool = True, box: int | None = None, seed: int = 0, log=print,
          tag: str = "", grid_correct: bool | None = None, quiet_iters: bool = False, last: bool = False,
          tol: float = 1e-4, masked_images: bool = False, holdout: float = HOLDOUT, weighted: int = WEIGHTED,
          n_power: int = N_POWER, patience: int = PATIENCE, refit: bool = REFIT,
          pilot_weight: float = PILOT_WEIGHT, holdout_max: int = HOLDOUT_MAX, stage_tol: float = STAGE_TOL,
          line_subset: int = LINE_SUBSET, patience_weighted: int | None = None, groups=None, images=None,
          offset_steps: int = 0) -> dict:
    """The modes of particles idx (host indices of clf's loaded spectra) at orientations A (n, 3, 3) and model shifts
    t (n, 2) A by the low-rank moment fit (module docstring). Arguments and the returned dict as modes.solve (lam is
    the mean's regularisation there and not used here; n_iter: least-squares steps, each two passes; tol: stop when
    the subspace overlap with the step before is within tol of 1). masked_images: fit and coordinates on the images as
    alignment sees them (clf._fetch_align) instead of as loaded. holdout / holdout_max: the share (and, > 0, the
    largest number) of particles held out to stop each stage; patience / stage_tol: a stage stops after `patience`
    steps without a held-out gain larger than stage_tol x its gain so far (patience_weighted: the weighted stages'); refit: the fit again on all particles with
    the steps chosen; line_subset: particles of the line search's pass (0: all). groups (n,): the particle of every
    row (Groups: rows of one particle contiguous - a particle's tilt images share its coordinates; hold-out, scale,
    line subset, z and z_var are then per particle, in group order). images: a function (host indices j, device,
    box) -> (spectra, CTF) (m, b, b // 2 + 1) of those rows in place of clf's loaded spectra and ctf_2d (tilt
    stacks: each image's own CTF x dose weight), or (spectra, CTF, valid) with valid (m, b, b // 2 + 1) bool: the
    coefficients observed (needs groups; the hook sets spectra and CTF to 0 where valid is False - those count
    nowhere: not in the noise, the likelihood or the scale). offset_steps: conjugate-gradient steps of a mean offset e in the
    modes' parametrisation (whitened least squares on the residuals, before the start; 0: none)."""
    from .abinitio import Volume, envelope_diameter, sphere_mask, symmetry_ops
    from .masking import auto_mask
    from .modes import _finish_half, _free, _full_from_half, _splat, _symmetrize_half, stable_eigh, SYM_RESAMPLE
    from .progress import Steps
    dev, box_a = clf.dev, clf.box_a
    b = int(box or clf.bmax)
    if b < 6:   # the first nonzero shell must fit below the two-shell Nyquist margin
        raise ValueError(f"The {b}-pixel working box at {filter_res_a:g} A is too small for covariance modes, so "
                         "choose a finer resolution or a larger extraction box.")
    apix = box_a / b
    K, n = int(n_comp), len(idx)
    grp = Groups(groups) if groups is not None else None
    n_img = n
    if grp is not None:
        if grp.start[-1] != n_img:
            raise ValueError(f"covmodes groups: {grp.start[-1]} rows grouped, {n_img} given")
        n = grp.n                     # (per-particle quantities: hold-out, scale, weights, coordinates)
    k_hi = box_a / filter_res_a
    if k_hi > b / 2 - 2:
        log(f"[modes] filter resolution {filter_res_a:.1f} A is beyond the working box's Nyquist "
            f"({2 * apix:.1f} A): using {box_a / (b / 2 - 2):.1f} A")
        k_hi = b / 2 - 2
    res_lp = box_a / k_hi
    k_lo = max(1.0, box_a / highpass_a) if highpass_a and highpass_a > 0 else 1.0
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    # the band (modes.solve's) without the kx = 0 frequencies of negative ky: their Friedel mates are in the band, and
    # a coefficient counted twice would put the noise on the off-diagonal of the second moments
    dup = (fx[None, :] == 0) & (fy[:, None] < 0)
    band = (kr >= k_lo) & (kr <= min(b / 2 - 1, 1.1 * k_hi)) & ~dup
    P = int(band.sum())
    from .modes import empty_band
    empty_band(P, box_a, b, filter_res_a, highpass_a)
    shb = torch.round(kr[band]).long()
    nsh_b = int(kr.max()) + 2
    fxb = fx[None, :].expand(b, -1)[band]
    fyb = fy[:, None].expand(-1, len(fx))[band]
    ph = TWO_PI / box_a
    ops = symmetry_ops(sym).to(dev)
    Kp = K + OVERSAMPLE
    free = _free(dev)
    nonid = [S for S in ops.detach().cpu().float() if not torch.allclose(S, torch.eye(3))]
    if nonid:       # symmetrize's transients per call: one sampling grid (3 b^3) and three stacks of Kp maps
        free = max(free - 4.0 * b ** 3 * (3 + 3 * Kp) * 2, 0.25 * free)
    pad = 2 if (8 * b ** 3) * (4 * (Kp + 1) + 12) * 4 < 0.35 * free else 1
    gc = True if grid_correct is None else (bool(grid_correct) or pad == 1)
    V0 = Volume(b, dev, pad=pad, grid_correct=gc)
    G = V0.G
    chk = V0.centre_phase[band].conj()      # (image -> volume frame; real for an even box)
    sph = sphere_mask(b, max(clf.p.diameter_a, getattr(clf, "envelope_a", 0.0) or 0.0) / 2 / apix, 3.0, dev)
    resample = len(ops) > 1 and pad >= 2 and SYM_RESAMPLE
    ops_i = torch.eye(3, device=dev)[None] if resample else ops
    # particles per batch: data, CTF, the projections of 1 + K' maps with their autograd copies
    per = P * ((Kp + 1) * 8 * 10 + 160) + int(getattr(images, "row_bytes", 0) or 0)
    nb = int(max(32, min(8192, 0.2 * free / per)))
    A, t = A.float(), t.float()
    fetch = None if images is not None else (clf._fetch_align if masked_images and hasattr(clf, "_fetch_align")
                                             else clf._fetch)
    t0 = time.time()

    def load(r):
        """Images (band, unshifted, volume frame), CTF and orientations of rows r."""
        j = idx[r]
        ok = None
        if images is None:
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))[:, band]
            xf = fetch(j, dev, b)
        else:
            out_ = images(j, dev, b)
            xf, cf = out_[0], out_[1]
            ctf = cf[:, band]
            ok = out_[2][:, band] if len(out_) > 2 else None
        tt = t[r].to(dev)
        sh_ = torch.exp(1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None])) * chk   # unshifted, volume frame
        load.ok = ok
        return len(j), xf[:, band] * sh_, ctf, A[r].to(dev)

    def batches(sel=None):
        """(rows, m, images, CTF, orientations, layout) per batch of the particles (sel: of these positions only,
        sorted; rows: a slice, or the positions, into the per-particle arrays). Grouped rows: whole particles per
        batch, rows / m the particles' and layout their images' (_Layout); else layout None."""
        if grp is None:
            for i in range(0, n if sel is None else len(sel), nb):
                r = slice(i, min(i + nb, n)) if sel is None else sel[i:i + nb]
                m, x, ctf, AA = load(r)
                if load.ok is not None:
                    raise ValueError("covmodes: an images hook with a valid mask needs groups (one group per image is "
                                     "allowed)")
                yield r, m, x, ctf, AA, None
            return
        nbu = max(1, nb // grp.tmax)
        for i in range(0, n if sel is None else len(sel), nbu):
            u = slice(i, min(i + nbu, n)) if sel is None else sel[i:i + nbu]
            _, x, ctf, AA = load(grp.rows(u))
            lay = grp.layout(u, 2 * P, dev)
            if load.ok is not None:
                lay.observe(load.ok)
            yield u, lay.g, x, ctf, AA, lay

    kxp, kyp = fxb.float() * pad, fyb.float() * pad      # the band's frequencies on the padded grid

    def slc(fth, AA, w):
        """w (m, P) x the central slices of the half-grid spectra fth (ft_half) at AA: (m, C, 2P) real."""
        return slices(fth, AA, kxp, kyp, w)

    def shape_of(V):
        """The parametrisation U = Sym(lowpass(mask V)) of a stack (C, b, b, b)."""
        U = lowpass(V * mask, apix, res_lp)
        return symmetrize(U, nonid) if nonid else U

    # ---- 1. the mean: one back-projection pass (3 channels: data re / im, CTF^2), Wiener-regularised per shell
    acc = torch.zeros((G * G * (G // 2), 3), device=dev)
    conj = torch.tensor([1.0, -1.0, 1.0], device=dev)
    a_all = torch.ones(n)
    # per-image weights of the fit: 0 for the held-out particles (early stopping)
    hold = torch.zeros(n, dtype=torch.bool)
    if holdout > 0 and n >= 200:
        n_h = int(round(holdout * n)) if not holdout_max else min(int(round(holdout * n)), int(holdout_max))
        hold[torch.randperm(n, generator=torch.Generator().manual_seed(seed + 101))[:n_h]] = True
    w_all = (~hold).float()
    n_hold = int(hold.sum())
    for i, m, x, ctf, AA, _ in batches():
        vals = torch.cat([torch.view_as_real(ctf * x), (ctf * ctf)[..., None]], 2)
        for S_ in ops_i:
            _splat(acc, V0, AA @ S_, vals, band, conj)
        del vals, x, ctf
    _finish_half(acc, G, conj)
    if resample:
        _symmetrize_half(acc, G, ops, conj)
    sh3 = V0.shell_index().reshape(-1).long()
    nsh = int(sh3.max()) + 1
    cnt3 = torch.bincount(sh3, minlength=nsh).clamp_min(1).float()
    sh_h = sh3.view(G, G, G)[:, :, G // 2:].reshape(-1)
    w_h = torch.where(torch.arange(G // 2, device=dev) == 0, 1.0, 2.0).expand(G, G, -1).reshape(-1)
    del sh3
    H00 = acc[:, 2]
    m_sh = torch.zeros(nsh, device=dev).index_add_(0, sh_h, H00 * w_h) / cnt3        # CTF^2 density per shell
    sol = acc[:, :2] / (H00 + 0.02 * m_sh[sh_h] + 1e-6 * float(m_sh.max()))[:, None]
    del acc, H00
    ft_mean = _full_from_half(sol.T.reshape(1, 2, -1).contiguous(), G).view(2, G, G, G)
    del sol
    mean_raw = Volume(b, dev, pad=pad, ft=ft_mean, pre=False, grid_correct=gc).real()
    del ft_mean
    # the sphere holds the mean's density (abinitio.envelope_diameter), not only the 2D particle mask's diameter
    env_ = envelope_diameter(mean_raw, apix, clf.p.diameter_a)
    if env_ > max(clf.p.diameter_a, getattr(clf, "envelope_a", 0.0) or 0.0) + 2 * apix:
        clf.envelope_a = env_
        sph = sphere_mask(b, env_ / 2 / apix, 3.0, dev)
        log(f"[modes] the mean's density reaches {env_:.0f} A across: the sphere is {env_:.0f} A, the particle mask "
            f"{clf.p.diameter_a:.0f} A")
    mean_r = mean_raw * sph
    del mean_raw
    if mask is None:
        mask = auto_mask(mean_r, apix, lowpass_a=max(15.0, filter_res_a), extend_a=6.0, soft_a=8.0,
                         diameter_a=max(clf.p.diameter_a, getattr(clf, "envelope_a", 0.0) or 0.0))
        log(f"[modes] automatic mask: {float(mask.sum()) * apix ** 3 / 1e6:.2f} M A^3")
    mask = mask.to(dev).float()

    # ---- the contrast scales and the noise per shell against the mean: unit weights first, then whitened (the scale
    # is the residual's projection coefficient on the whitened mean projection, so the residual is orthogonal to it)
    ftm = ft_half(mean_r[None], G, gc)
    shb2 = shb.repeat_interleave(2)

    n_obs = [None]              # observed coefficients per shell (images hook with valid), from the scales' pass
    acc_dt = gpu.wide(dev) if grp is not None else torch.float32      # (the shells' sums: SPA as before)
    seen_all = torch.ones(n, dtype=torch.bool)     # particles with an observed coefficient (grouped, images hook)

    def fit_scales(rounds, sw):
        """rounds of the scales a (into a_all) and the noise per shell, the first whitened by sw (None: unit
        weights); returns (sigma2, sw). Grouped rows: sums in acc_dt (float64: a shell's count of a large tilt-stack
        set passes 2^24), a particle with no observed coefficient keeps scale 1 and stays out of the scales' mean."""
        for rnd in range(rounds):
            res_pow = torch.zeros(nsh_b, device=dev, dtype=acc_dt)
            res_cnt = torch.zeros(nsh_b, device=dev, dtype=acc_dt)
            obs2 = torch.zeros(nsh_b, device=dev, dtype=torch.int64)        # observed real components (grouped)
            for i, m, x, ctf, AA, lay in batches():
                CP0 = slc(ftm, AA, ctf)[:, 0]                                   # (m, 2P) real: CTF P mu
                mr = len(x)                                                     # (images: m particles' when grouped)
                xr = torch.view_as_real(x).reshape(mr, 2 * P)
                wq = 1.0 if sw is None else (sw * sw).repeat_interleave(2)
                if lay is not None:     # one scale per particle, over its images' concatenation
                    CP0, xr = lay.cat(CP0), lay.cat(xr)
                    wq = wq if sw is None else lay.tile(wq)
                a = torch.ones(m, device=dev)
                if scale:
                    a = ((wq * CP0 * xr).sum(1) / (wq * CP0 * CP0).sum(1).clamp_min(1e-30)).clamp(0.2, 5.0)
                if lay is not None and lay.observed is not None:
                    seen_ = lay.observed.sum(1) > 0
                    a = torch.where(seen_, a, torch.ones_like(a))
                    seen_all[i] = seen_.cpu()
                a_all[i] = a.cpu()
                r = xr - a[:, None] * CP0
                res_pow.index_add_(0, shb2 if lay is None else lay.tile(shb2), (r * r).sum(0).to(acc_dt))
                if lay is not None and lay.observed is not None:      # (observed coefficients only)
                    obs2.index_add_(0, lay.tile(shb2), lay.observed.sum(0).round().long())
                    res_cnt = (obs2.cpu().double() / 2).to(acc_dt).to(dev)     # (exact integers; float64 off MPS)
                    n_obs[0] = res_cnt
                else:
                    res_cnt.index_add_(0, shb, torch.full_like(shb, mr, dtype=acc_dt))
                del x, ctf, CP0, r, xr
            sigma2 = torch.where(res_cnt > 0, res_pow / res_cnt.clamp_min(1), torch.zeros_like(res_pow)).float()
            sw = torch.sqrt(2.0 / sigma2.clamp_min(1e-30)[shb])   # whitening of the real and imaginary parts (s^2 / 2)
        return sigma2, sw

    with torch.no_grad():
        sigma2, sw = fit_scales(2, None)
    if n_obs[0] is not None and not bool(seen_all.all()):
        log(f"[modes]{tag} {int((~seen_all).sum()):,} particles have no observed coefficient in the band: they "
            "carry no information (scale 1, out of the scales' mean)")
        abar = float(a_all[seen_all].mean()) if bool(seen_all.any()) else 1.0
        a_all = torch.where(seen_all, a_all, torch.full_like(a_all, abar))
    else:
        abar = float(a_all.mean())
    mean_r = mean_r * abar
    a_all = a_all / abar
    ftm = ft_half(mean_r[None], G, gc)
    # the sampling density per shell of the b box, whitened (m_sh: CTF^2 back-projected; per 3D voxel of the padded
    # grid, shells in cycles per box): the left preconditioner
    wsh = torch.zeros(nsh_b, device=dev)
    wsh[:len(sigma2)] = torch.where(sigma2 > 0, 2.0 / sigma2.clamp_min(1e-30), torch.zeros_like(sigma2))
    L = min(len(m_sh), nsh_b)
    dens = (m_sh[:L] * wsh[:L])
    inband = torch.zeros(L, dtype=torch.bool, device=dev)
    inband[torch.unique(shb[shb < L])] = True
    if grp is not None:                 # (a shell no image observes: no density, the floor's like the outside's; the
        inband &= dens > 0              # single-particle path as it was)
        if not bool(inband.any()):
            raise ValueError("covmodes: no image observes any frequency of the band (every weight is zero there)")
    dfloor = float(dens[inband].min()) if bool(inband.any()) else 1.0
    Dinv = 1.0 / torch.where(inband, dens, torch.full_like(dens, dfloor)).clamp_min(1e-30 + 1e-6 * dfloor)
    Dinv_sqrt = Dinv.sqrt()

    ftE = [None]                # the mean offset's half-grid spectrum (offset_steps), else None

    def residual(x, ctf, AA, lay=None, a=None):
        """The whitened residual and c (m, 2P) each. With per-particle scales: rho = (I - c c^T) S x (c: the unit
        whitened projection of the mean, S the whitening) = S (x - a CTF P mu), a fitted in the whitened metric; without
        them rho = S (x - CTF P mu) and c = 0 (nothing projected out: mean-like variation stays in the residual).
        lay: grouped rows - each particle's images concatenated (g, tmax 2P), c of unit norm over them all. With a
        mean offset e (offset_steps) its projection B(e) is taken out too (a: the scales, then needed)."""
        cm = slc(ftm, AA, ctf * sw)[:, 0]
        y = torch.view_as_real(x * sw).reshape(len(x), 2 * P)
        if lay is not None:
            cm, y = lay.cat(cm), lay.cat(y)
        if not scale:
            rho, c = y - cm, torch.zeros_like(cm)
        else:
            c = cm / cm.norm(dim=1, keepdim=True).clamp_min(1e-30)
            rho = y - (y * c).sum(1, keepdim=True) * c
        if ftE[0] is not None:
            rho = rho - mode_rows(ftE[0], AA, ctf, a, c, lay=lay)[:, 0]
        return rho, c

    def mode_rows(ftU, AA, ctf, a, c, raw=None, lay=None):
        """B_i^T: (m, Ch, 2P) real, the whitened projections of the stack's maps (ftU: their half-grid spectra), less
        their component along c (the fitted scale took the residual's: Cov(rho) = (I - c c^T)(Q Sigma Q^T + I)(I -
        c c^T)). raw: the whitened projections already made (the gradient pass's leaf; grouped: concatenated). lay:
        grouped rows, a per particle (B_p^T: (g, Ch, tmax 2P))."""
        if raw is None and lay is not None:
            raw = lay.cat(slc(ftU, AA, lay.per_row(a)[:, None] * ctf * sw))
        Bt = slc(ftU, AA, a[:, None] * ctf * sw) if raw is None else raw
        return Bt - (Bt @ c[:, :, None]) * c[:, None, :]

    def loglik(Bt, rho, nu, valid=None):
        """Marginal log-likelihood per image (m,) under Cov(rho) = diag(nu) + B B^T (nu: the noise per real component
        in whitened units), constants that do not depend on the model left out. valid (m, L): grouped rows, the
        coefficients that are not padding (the noise's log-determinant over these only)."""
        isn = torch.rsqrt(nu)
        r = rho * isn
        Bn = Bt * isn
        Gm = torch.eye(Bt.shape[1], device=dev) + Bn @ Bn.transpose(1, 2)
        bv = Bn @ r[:, :, None]
        quad = (r * r).sum(1) - (bv.transpose(1, 2) @ torch.linalg.solve(Gm, bv))[:, 0, 0]
        if valid is not None:
            return -0.5 * (quad + torch.logdet(Gm) + (torch.log(nu) * valid).sum(1))
        return -0.5 * (quad + torch.logdet(Gm) + torch.log(nu).sum())

    def pilot_rows(wt, AA, ctf, a, c, isn, lay=None):
        """Y_i^T = (I + G0_i)^-1/2 B0_i^T (m, K, 2P) in noise-scaled units (isn = 1 / sqrt(noise)): Sigma0_i^-1 =
        I - Y Y^T there, for the pilot's modes U0 (wt: their stacked spectra)."""
        Bt0 = mode_rows(wt, AA, ctf, a, c, lay=lay) * (isn * math.sqrt(pilot_weight))
        g, Vg = torch.linalg.eigh(Bt0 @ Bt0.transpose(1, 2))
        H = (Vg * torch.rsqrt(1 + g.clamp_min(0))[:, None, :]) @ Vg.transpose(1, 2)
        return H @ Bt0

    def grad_pass(V, kind: str, nu=None, wt=None):
        """kind "fit": L(U(V)) and dL/dV over the fitted particles, and (nu given) the held-out particles' mean
        marginal log-likelihood at U(V); "power": the debiased second-moment operator applied to U(V) (as the negative
        gradient of its quadratic form, -dh/dV with h = -(|b|^2 - sum rho^2 |B|^2) / 2). The noise's off-diagonal
        second moment after the projection, -c c^T, enters the target: + 2 sum_p c_p^2 |B_p|^2 less in L. Returns
        (value, gradient (C, b^3), sum_i G_i, held-out log-likelihood or nan)."""
        Vl = V.detach().requires_grad_(True)
        U = shape_of(Vl)
        ftU = ft_half(U, G, gc)
        fth = ftU.detach()
        gacc = torch.zeros_like(fth)                    # dL / d(half-grid spectra), added batch by batch (adjoint)
        tot, ll, nh = torch.zeros((), device=dev, dtype=gpu.wide(dev)), 0.0, 0
        Gs = torch.zeros((V.shape[0], V.shape[0]), device=dev)
        nu_ = nu if nu is not None else torch.ones(2 * P, device=dev)
        for i, m, x, ctf, AA, lay in batches():
            a = a_all[i].to(dev)
            wi = w_all[i].to(dev)
            nuL, nu_L = (nu, nu_) if lay is None else (None if nu is None else lay.tile(nu), lay.tile(nu_))
            with torch.no_grad():
                rho, c = residual(x, ctf, AA, lay, a)
                wB = (a if lay is None else lay.per_row(a))[:, None] * ctf * sw
                raw = slc(fth, AA, wB)
                if lay is not None:
                    raw = lay.cat(raw)
            Bt = mode_rows(None, AA, ctf, a, c, raw=raw)                      # (m, C, 2P)
            if nu is not None and n_hold:
                hi = torch.nonzero(hold[i]).flatten()                         # (host) the held-out rows
                if len(hi):
                    with torch.no_grad():
                        hd = hi.to(dev)
                        ll = ll + loglik(Bt[hd], rho[hd], nuL,
                                         None if lay is None else lay.valid[hd]).sum().to(tot.dtype)
                    nh += len(hi)
            with torch.no_grad():   # the gradients written out: no autograd graph per batch
                if wt is None:      # the plain objective and the start's operator
                    fi, Gm, gB = plain_grad(Bt, target(rho, c, nu_L), power=kind == "power")
                else:               # the weighted objective, in noise-scaled units
                    isn = torch.rsqrt(nu_L)
                    fi, Gm, gB = weighted_grad(Bt * isn, target(rho, c, nu_L, isn),
                                               pilot_rows(wt, AA, ctf, a, c, isn, lay))
                    gB = gB * isn
                if Gm is not None:
                    Gs += (wi[:, None, None] * Gm).sum(0)
                gB = gB * wi[:, None, None]
                gB = gB - (gB @ c[:, :, None]) * c[:, None, :]                 # through B = (I - c c^T) raw
                if lay is not None:
                    gB = lay.split(gB)                                         # (each image's rows of B_p)
                slices_adjoint(gacc, gB, AA, kxp, kyp, wB)
                tot += (wi * fi).sum().to(tot.dtype)
            del Bt, rho, c, x, ctf, raw, gB, fi
        ftU.backward(gacc)
        g = Vl.grad.detach()
        return float(tot), (-g if kind == "power" else g), Gs, (float(ll) / nh if nh else float("nan"))

    def precond(g):
        return shell_filter(g, Dinv)

    def heldout_ll(V, nu):
        """The held-out particles' mean marginal log-likelihood at U(V) (one pass over them, no gradient)."""
        ll, nh = 0.0, 0
        with torch.no_grad():
            ftU = ft_half(shape_of(V), G, gc)
            for i, m, x, ctf, AA, lay in batches(torch.nonzero(hold).flatten()):
                rho, c = residual(x, ctf, AA, lay, a_all[i].to(dev))
                Bt = mode_rows(ftU, AA, ctf, a_all[i].to(dev), c, lay=lay)
                ll += float(loglik(Bt, rho, nu if lay is None else lay.tile(nu),
                                   None if lay is None else lay.valid).sum())
                nh += m
                del Bt, rho, c, x, ctf
        return ll / nh if nh else float("nan")

    def line_pass(V, D, wt=None, sub=None):
        """Coefficients of the quartic L(V - alpha D) over the fitted particles (wt: of the weighted objective,
        noise-scaled by the last noise estimate) and, per shell, the model's power along the line
        (|E_p|^2 = |B_p|^2 - 2 alpha B_p C_p + alpha^2 |C_p|^2) and the data's (rho^2), all particles. sub: the
        positions of a random subset - its sums scaled to all particles (the line search's coefficients and the
        shells' power are sums over particles: a subset of LINE_SUBSET estimates them)."""
        co = np.zeros(5)
        mp = torch.zeros((3, nsh_b), device=dev, dtype=acc_dt)
        dp = torch.zeros(nsh_b, device=dev, dtype=acc_dt)
        nu_ = noise_share(*out_now[0])[shb].repeat_interleave(2) if out_now[0] is not None else \
            torch.ones(2 * P, device=dev)
        isn = torch.rsqrt(nu_)
        with torch.no_grad():
            ftU, ftD = ft_half(shape_of(V), G, gc), ft_half(shape_of(D), G, gc)
            for i, m, x, ctf, AA, lay in batches(sub):
                a = a_all[i].to(dev)
                wi = gpu.exact(w_all[i].to(dev))          # (the quartic's device: the host for MPS)
                rho, c = residual(x, ctf, AA, lay, a)
                Bt, Ct = mode_rows(ftU, AA, ctf, a, c, lay=lay), mode_rows(ftD, AA, ctf, a, c, lay=lay)
                v = (Bt * Ct).sum(1)
                s = (Ct * Ct).sum(1)
                shL, nuL, isnL = (shb2, nu_, isn) if lay is None else (lay.tile(shb2), lay.tile(nu_), lay.tile(isn))
                mp[0].index_add_(0, shL, (Bt * Bt).sum((0, 1)).to(acc_dt))
                mp[1].index_add_(0, shL, v.sum(0).to(acc_dt))
                mp[2].index_add_(0, shL, s.sum(0).to(acc_dt))
                dp.index_add_(0, shL, (rho * rho).sum(0).to(acc_dt))
                if wt is not None:
                    Yt = pilot_rows(wt, AA, ctf, a, c, isnL, lay)
                    qc = quartic_weighted(Bt * isnL, Ct * isnL, target(rho, c, nuL, isnL), Yt)
                    del Yt
                else:
                    qc = quartic_plain(Bt, Ct, target(rho, c, nuL))
                co += (wi[:, None] * qc).sum(0).cpu().numpy()
                del Bt, Ct, rho, c, x, ctf, qc
        if sub is not None:
            co *= float(w_all.sum()) / max(float(w_all[sub].sum()), 1e-30)
            mp *= n / len(sub)
            dp = dp_all[0]
        return co, mp.float(), dp.float()

    cnt2 = torch.zeros(nsh_b, device=dev).index_add_(0, shb.repeat_interleave(2),
                                                      torch.full((2 * P,), float(n_img), device=dev)) \
        if n_obs[0] is None else (2 * n_obs[0]).float()

    def noise_share(dp, model):
        """Per shell, the noise's share of the whitened power: data less model, within [0.3, 1] of the data's."""
        tot_ = dp / cnt2.clamp_min(1)
        return torch.where(cnt2 > 0, torch.minimum(torch.maximum((dp - model) / cnt2.clamp_min(1), 0.3 * tot_), tot_),
                           torch.ones_like(dp))

    def gram_eig(U):
        """Eigen-decomposition of U^T U in real space: (variances descending, unit-norm modes (K, b^3) with the
        largest-magnitude voxel positive)."""
        flat = U.reshape(U.shape[0], -1).float()
        Kc = len(flat)
        dg = flat.device if flat.device.type != "mps" else torch.device("cpu")      # (no float64 on MPS)
        fd = flat.to(dg)
        Gm = torch.zeros((Kc, Kc), dtype=torch.float64, device=dg)
        for k in range(Kc):     # the K x K products in float64 as reductions (an fp64 GEMM of this shape: 0.5 s)
            Gm[k, k:] = (fd[k:].double() * fd[k].double()).sum(1)
        Gm = Gm + torch.triu(Gm, 1).T
        ev, R = stable_eigh(Gm, "Gram matrix of the modes")
        o = torch.argsort(ev, descending=True)
        wd = gpu.wide(flat)                                    # (float64; float32 on MPS, cast before the move)
        ev, R = ev[o].clamp_min(0).to(wd).to(flat.device), R[:, o].to(wd).to(flat.device)
        lo = 1e-12 * float(ev[0]) + 1e-30                      # a direction U does not hold: no blow-up
        E = (R.T.float() @ flat) / ev.sqrt().clamp_min(math.sqrt(lo)).float()[:, None]
        for k in range(len(E)):
            if E[k, E[k].abs().argmax()] < 0:
                E[k] = -E[k]
        return ev.float(), E.float().reshape(U.shape)

    log(f"[modes]{tag} covariance fit: {n:,} particles ({n_hold:,} held out to stop the fit), {K} modes, band "
        f"{box_a / k_lo:.0f}-{box_a / k_hi:.1f} A ({P} frequencies), box {b} (pad {pad}), {sym}, batches of {nb}")
    steps = Steps(1 + n_iter * (1 + int(weighted)) * (1 + bool(refit)) + 1, f"Covariance{tag}",
                  log=log if quiet_iters else None, tag=f"[modes]{tag}",
                  every=0.0, what="step", last=last)
    # ---- 2. start: block power iteration on the debiased second-moment operator, preconditioned on both sides
    history = []

    # the line search's subset (all particles when there are few)
    line_sub = None
    if line_subset and n > line_subset:
        fit_pos = torch.nonzero(~hold).flatten()          # of the fitted particles (the quartic is their sum)
        pick = torch.randperm(len(fit_pos), generator=torch.Generator().manual_seed(seed + 202))[:int(line_subset)]
        line_sub = torch.sort(fit_pos[pick])[0]
    dp_all = [None]

    def start():
        X = lowpass(torch.randn((Kp, b, b, b), generator=torch.Generator().manual_seed(seed)).to(dev) * mask, apix,
                    res_lp)
        for it in range(n_power):
            Q, _ = gpu.qr(shape_of(X).reshape(Kp, -1).T)
            X = Q.T.reshape(Kp, b, b, b)
            Y = shell_filter(grad_pass(shell_filter(X, Dinv_sqrt), "power")[1], Dinv_sqrt)
            if it == n_power - 1:                       # Rayleigh-Ritz: the K best directions of span(X)
                T = gpu.exact(X.reshape(Kp, -1) @ Y.reshape(Kp, -1).T)
                ev, R = stable_eigh(T, "start's Rayleigh-Ritz matrix")
                o = torch.argsort(ev, descending=True)[:K]
                X = (R[:, o].T.float().to(X.device) @ X.reshape(Kp, -1)).reshape(K, b, b, b)
            else:
                X = Y
        V = shell_filter(X, Dinv_sqrt)
        V = V / shape_of(V).reshape(K, -1).norm(dim=1)[:, None, None, None].clamp_min(1e-30)
        # the start's scale: the exact minimum of L along V (V = 0 - alpha (-V))
        co, mp, dp = line_pass(torch.zeros_like(V), -V)
        dp_all[0] = dp
        al = quartic_min(co)
        log(f"[modes]{tag} start: power iteration ({n_power} passes), scale {al:.3g} ({since(t0):.1f}s)")
        return al * V, (dp, al * al * mp[2])

    # ---- 3. least squares: preconditioned, scaled conjugate-gradient steps with exact line search; each stage stops
    # where the held-out particles' marginal log-likelihood is highest (iterated to its optimum the plain fit takes up
    # noise: on the synthetic domain motion its training likelihood kept rising while the held-out one fell). Stage "plain": the unweighted off-diagonal objective; stage "weighted": the same residuals weighted
    # by the plain fit's covariance (Sigma0^-1 on both sides of each image's second moments, the efficient weighting;
    # the plain fit counts the strong low-frequency signal's variance into every cross product)
    out_now = [None]
    scores = []                 # every held-out score: stage, steps of the stage taken, mean log-likelihood

    def stage_fit(V, out, n_steps, stage, wt):
        """n_steps from V (wt: the weighted objective). Returns (V, (data, model power per shell), steps kept,
        held-out log-likelihood)."""
        E_prev = None
        g_prev = pg_prev = D_prev = None
        best, worse, first, ref = None, 0, None, None
        pat = patience if wt is None or patience_weighted is None else patience_weighted
        h0 = len(history)
        for it in range(n_steps):
            nu = noise_share(*out)[shb].repeat_interleave(2)
            tg = time.perf_counter()
            f0, g, Gs, hll = grad_pass(V, "fit", nu, wt)
            tg = time.perf_counter() - tg
            if n_hold:
                scores.append(dict(stage=stage, steps=len(history) - h0, loglik=round(hll, 4)))
                first = hll if first is None else first
                if best is None or hll > best[0]:
                    best = (hll, V, out, len(history))
                # a step that gains less than stage_tol x the stage's gain so far counts as no gain
                if ref is None or hll > ref + stage_tol * max(ref - first, 0.0):
                    ref, worse = max(hll, ref if ref is not None else hll), 0
                else:
                    worse += 1
                if worse >= pat:
                    break
            Gs = 0.5 * (Gs + Gs.T)
            ridge = GRAM_RIDGE * float(torch.diagonal(Gs).mean()) + 1e-30
            eye = torch.eye(K, device=gpu.exact_device(dev), dtype=torch.float64)          # (MPS: on the host)
            Gi = torch.linalg.inv(gpu.exact(Gs) + ridge * eye)
            Gi = Gi.float().to(dev)
            pg = (Gi @ precond(g).reshape(K, -1)).reshape(K, b, b, b)
            # nonlinear conjugate gradients (Polak-Ribiere+, restarted when not a descent direction): plain
            # preconditioned steps zig-zagged (step sizes alternating x 2.5, the overlap creeping to 1 - 3e-4 in 12)
            Dl = pg
            if CG and g_prev is not None:
                beta = max(0.0, float(((g - g_prev) * pg).sum()) / max(float((g_prev * pg_prev).sum()), 1e-300))
                Dl = pg + beta * D_prev
                if float((g * Dl).sum()) <= 0:
                    Dl = pg
            g_prev, pg_prev, D_prev = g, pg, Dl
            out_now[0] = out
            tl_ = time.perf_counter()
            co, mp, dp = line_pass(V, Dl, wt, line_sub)
            tl_ = time.perf_counter() - tl_
            al = quartic_min(co)
            V = V - al * Dl
            out = (dp, mp[0] - 2 * al * mp[1] + al * al * mp[2])
            lam_k, E = gram_eig(shape_of(V))
            ov = float(((E_prev.reshape(K, -1) @ E.reshape(K, -1).T) ** 2).sum() / K) if E_prev is not None \
                else float("nan")
            E_prev = E
            mnorm = float((mean_r * mask).norm())
            f1 = f0 + float(np.polyval(co[::-1], al) - co[0])    # the line search's decrease (a subset's estimate)
            history.append(dict(it=len(history) + 1, stage=stage,
                                sd_rel=[round(math.sqrt(float(x)) / max(mnorm, 1e-30), 5) for x in lam_k],
                                overlap=round(ov, 5), loss=round(f0, 4), loss_after=round(f1, 4),
                                heldout_loglik_before=round(hll, 4) if hll == hll else None, step=round(al, 5),
                                seconds=round(since(t0), 1), grad_s=round(tg, 2), line_s=round(tl_, 2)))
            steps(1 + len(history))
            if not quiet_iters:
                log(f"[modes]{tag} {stage} {it + 1}/{n_steps}: sd / |mean| "
                    + " ".join(f"{math.sqrt(float(x)) / mnorm * 100:.2f}%" for x in lam_k)
                    + (f", subspace overlap with the last {ov:.5f}" if ov == ov else "")
                    + f", loss {f0:.4g} -> {f1:.4g}"
                    + (f", held-out log-likelihood before {hll:.3f}" if hll == hll else "")
                    + f" (step {al:.3g}) ({since(t0):.1f}s{steps.tail()})")
            if ov == ov and 1 - ov < tol:
                break
        kept = len(history)
        if n_hold and best is not None and best[1] is not V:
            if worse < pat:
                # the stage ended on the step limit or the overlap tolerance: its last iterate has not been scored
                hll = heldout_ll(V, noise_share(*out)[shb].repeat_interleave(2))
                scores.append(dict(stage=stage, steps=kept - h0, loglik=round(hll, 4)))
                if hll > best[0]:
                    best = (hll, V, out, kept)
            if best[1] is not V:
                _, V, out, kept = best
                log(f"[modes]{tag} {stage}: the held-out particles' log-likelihood was highest after step {kept}: "
                    f"kept")
        return V, out, kept - h0, (best[0] if best is not None else float("nan"))

    def stages(V, out, counts=None, suffix=""):
        """The plain stage and `weighted` weighted ones (counts: their fixed numbers of steps); returns V, out and the
        steps each stage kept."""
        kept = []
        if n_iter <= 0:
            return V, out, kept
        names = [n_ + suffix for n_ in ["plain"] + [f"weighted {r + 1}" if weighted > 1 else "weighted"
                                                       for r in range(int(weighted))]]
        for k, name in enumerate(names):
            ns = n_iter if counts is None else counts[k]
            wt = None if k == 0 else ft_half(shape_of(V).detach(), G, gc)    # the pilot: the last stage's solution
            if ns > 0:
                V, out, c_, _ = stage_fit(V, out, ns, name, wt)
            else:
                c_ = 0
            kept.append(c_)
            del wt
        return V, out, kept

    def offset_fit(steps):
        """A mean offset e = Sym(lowpass(mask E)) (the modes' parametrisation) fitted to the residuals by least squares
        in the whitened metric, sum_i w_i |rho_i - B_i(e)|^2, by preconditioned conjugate gradients with exact steps
        (a quadratic): E[d_i] = e need not be 0 when the mean's back-projection and the images' model differ the same
        way in every particle. The moment fit then works on rho_i - B_i(e); without it such a shared difference becomes
        a mode whose coordinates are all alike (it is reproducible between the half sets)."""
        E = torch.zeros((1, b, b, b), device=dev)
        g_prev = pg_prev = D_prev = None
        f0 = None
        for it in range(int(steps)):
            El = E.detach().requires_grad_(True)
            fte = ft_half(shape_of(El), G, gc)
            fth = fte.detach()
            gacc = torch.zeros_like(fth)
            f = 0.0
            with torch.no_grad():
                for i, m, x, ctf, AA, lay in batches():
                    a = a_all[i].to(dev)
                    wi = w_all[i].to(dev)
                    rho, c = residual(x, ctf, AA, lay)
                    wB = (a if lay is None else lay.per_row(a))[:, None] * ctf * sw
                    raw = slc(fth, AA, wB)
                    Be = mode_rows(None, AA, ctf, a, c, raw=raw if lay is None else lay.cat(raw))
                    r = rho[:, None, :] - Be
                    f += float((wi * (r * r).sum((1, 2))).sum())
                    gB = -2 * r * wi[:, None, None]
                    gB = gB - (gB @ c[:, :, None]) * c[:, None, :]
                    slices_adjoint(gacc, gB if lay is None else lay.split(gB), AA, kxp, kyp, wB)
                    del rho, c, raw, Be, r, gB, x, ctf
            fte.backward(gacc)
            g = El.grad.detach()
            f0 = f if f0 is None else f0
            pg = precond(g)
            Dl = pg if g_prev is None else pg + max(0.0, float(((g - g_prev) * pg).sum())
                                                     / max(float((g_prev * pg_prev).sum()), 1e-300)) * D_prev
            if float((g * Dl).sum()) <= 0:
                Dl = pg
            g_prev, pg_prev, D_prev = g, pg, Dl
            # exact step: f(E - al D) = f - al <g, D> + al^2 sum_i w_i |B_i(D)|^2
            curv = 0.0
            with torch.no_grad():
                ftd = ft_half(shape_of(Dl), G, gc)
                for i, m, x, ctf, AA, lay in batches():    # (all particles: the step is exact, never a subset's)
                    a = a_all[i].to(dev)
                    _, c = residual(x, ctf, AA, lay)
                    Bd = mode_rows(ftd, AA, ctf, a, c, lay=lay)
                    curv += float((w_all[i].to(dev) * (Bd * Bd).sum((1, 2))).sum())
                    del Bd, c, x, ctf
            al = float((g * Dl).sum()) / max(2 * curv, 1e-300)
            E = E - al * Dl
        with torch.no_grad():
            e = shape_of(E)
        log(f"[modes]{tag} mean offset: {steps} steps, |e| / |mean| {float(e.norm() / (mean_r * mask).norm()):.4f}, "
            f"residual {f0:.6g} -> {f:.6g} (before the last step) ({since(t0):.1f}s)")
        return e

    hold_n0 = n_hold
    e_off = None
    if offset_steps and offset_steps > 0:
        e_off = offset_fit(offset_steps)
        ftE[0] = ft_half(e_off, G, gc)
    V, out = start()
    V_start, out_start = V, out
    V, out, kept = stages(V, out)
    if refit and n_hold:
        # the same numbers of steps again on every particle: the held-out tenth only chose where to stop
        log(f"[modes]{tag} again on all particles with the steps the held-out particles chose: {kept}")
        hold[:] = False
        w_all = torch.ones(n)
        n_hold = 0
        if line_sub is not None:         # every particle is fitted now: the line search's subset from all of them
            line_sub = torch.sort(torch.randperm(n, generator=torch.Generator().manual_seed(seed + 203))[
                :int(line_subset)])[0]
        V, out, _ = stages(V_start, out_start, kept, " (all particles)")     # from the same start
    stop_at = kept
    # ---- 4. the modes and the noise: per shell the whitened data power less the model's is the noise's share
    U = shape_of(V).detach()
    lam_k, basis = gram_eig(U)
    sd = lam_k.sqrt()
    sigma2 = sigma2 * noise_share(*out)[:len(sigma2)]
    sw = torch.sqrt(2.0 / sigma2.clamp_min(1e-30)[shb])
    # ---- 5. coordinates on the fixed basis W = sd u: posterior mean and variance under N(0, I)
    W = basis * sd.to(dev)[:, None, None, None]
    ftW = ft_half(W, G, gc)
    Z = torch.zeros((n, K))
    Zv = torch.zeros((n, K))
    eye = torch.eye(K, device=dev)
    with torch.no_grad():
        for i, m, x, ctf, AA, lay in batches():
            a = a_all[i].to(dev)
            rho, c = residual(x, ctf, AA, lay, a)
            Bt = mode_rows(ftW, AA, ctf, a, c, lay=lay)
            Sig = torch.linalg.inv(eye + Bt @ Bt.transpose(1, 2))
            Z[i] = (Sig @ (Bt @ rho[:, :, None]))[..., 0].cpu()
            Zv[i] = torch.diagonal(Sig, dim1=1, dim2=2).cpu()
            del Bt, rho, c, x, ctf, Sig
    steps(1 + n_iter * (1 + int(weighted)) * (1 + bool(refit)) + 1)
    release_cache()
    if e_off is not None:
        mean_r = mean_r + e_off[0]
    return dict(mean=mean_r, basis=basis, sd=sd.cpu(), z=Z, z_var=Zv, scale=a_all, mask=mask, b=b, apix=apix,
                box_a=box_a, mean_norm=float((mean_r * mask).norm()), history=history, sigma2=sigma2.cpu(),
                band_a=(box_a / k_lo, box_a / k_hi), seconds=round(time.time() - t0, 1), method="covariance",
                steps_kept=stop_at, heldout=int(hold_n0), heldout_scores=scores)


def marginal_loglik(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, res: dict, filter_res_a: float,
                    highpass_a: float = 0.0, scale: bool = True, diagnostics: bool = False) -> np.ndarray | dict:
    """Per particle the marginal log-likelihood of its image under a solve's linear model (res: modes.solve's or
    solve's dict - mean, basis, sd, sigma2): x = a CTF P (mu + W z) + noise, z ~ N(0, I), W = sd u, noise per shell
    res["sigma2"], a fitted against the mean's projection in the whitened metric (as solve). In whitened units, with
    the residual rho orthogonal to the mean's projection and B = Q W projected the same way:
    log p = -1/2 (|rho|^2 - b^T (I + G)^-1 b + log det(I + G)) - sum_p log(pi sigma_p^2) (b = B^T rho, G = B^T B).
    Held-out particles (not in the solve) compare two solvers' models fairly. diagnostics (ModeMaps kernel maps,
    covariance_reconstruction): return a dict instead - ll (n, K + 1) the log-likelihood of every prefix of the
    modes (column 0: the mean alone, column K: all of them, from one Cholesky factor per image), z / z_var the
    posterior means and variances of the coordinates."""
    from .abinitio import Volume
    dev, box_a = clf.dev, clf.box_a
    b = int(res["b"])
    k_hi = min(box_a / filter_res_a, b / 2 - 2)
    k_lo = max(1.0, box_a / highpass_a) if highpass_a and highpass_a > 0 else 1.0
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    dup = (fx[None, :] == 0) & (fy[:, None] < 0)
    band = (kr >= k_lo) & (kr <= min(b / 2 - 1, 1.1 * k_hi)) & ~dup
    P = int(band.sum())
    from .modes import empty_band
    empty_band(P, box_a, b, filter_res_a, highpass_a)
    shb = torch.round(kr[band]).long()
    fxb = fx[None, :].expand(b, -1)[band]
    fyb = fy[:, None].expand(-1, len(fx))[band]
    V0 = Volume(b, dev, pad=2, grid_correct=True)
    G = V0.G
    chk = V0.centre_phase[band].conj()      # (image -> volume frame; real for an even box)
    s2 = res["sigma2"].to(dev).float().clamp_min(1e-30)[shb]
    sw = torch.sqrt(2.0 / s2)
    W = res["basis"].to(dev) * res["sd"].to(dev)[:, None, None, None]
    K = len(W)
    fth = ft_half(torch.cat([res["mean"].to(dev)[None], W]), G, True)
    kxp, kyp = fxb.float() * 2, fyb.float() * 2
    const = -2.0 * float(torch.log(math.pi * s2).sum()) / 2      # each complex coefficient: two halves of pi sigma^2
    out = np.zeros(len(idx))
    if diagnostics:
        prefix = np.empty((len(idx), K + 1))
        codes = np.empty((len(idx), K), np.float32)
        variances = np.empty_like(codes)
    ph = TWO_PI / box_a
    eye = torch.eye(K, device=dev)
    with torch.no_grad():
        for i in range(0, len(idx), 1024):
            j = idx[i:i + 1024]
            m = len(j)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))[:, band]
            tt = t[i:i + 1024].to(dev).float()
            x = clf._fetch(j, dev, b)[:, band] * torch.exp(1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
            x = x * chk
            Pm = slices(fth, A[i:i + 1024].to(dev).float(), kxp, kyp, ctf * sw)     # (m, 1 + K, 2P), whitened
            c = Pm[:, 0]
            y = torch.view_as_real(x * sw).reshape(m, 2 * P)
            a = (y * c).sum(1) / (c * c).sum(1).clamp_min(1e-30) if scale else torch.ones(m, device=dev)
            if scale:
                a = a.clamp(0.2, 5.0)
            rho = y - a[:, None] * c
            cn = c / c.norm(dim=1, keepdim=True).clamp_min(1e-30)
            rho = rho - (rho * cn).sum(1, keepdim=True) * cn
            Bt = a[:, None, None] * Pm[:, 1:]
            Bt = Bt - (Bt @ cn[:, :, None]) * cn[:, None, :]
            Gm = eye + Bt @ Bt.transpose(1, 2)
            bv = Bt @ rho[:, :, None]
            if diagnostics:
                # Leading principal Cholesky blocks are the factors of the corresponding prefixes.
                L = torch.linalg.cholesky(Gm)
                q = torch.linalg.solve_triangular(L, bv, upper=False)
                gains = .5 * q[..., 0].to(gpu.wide(dev)).square() - L.diagonal(dim1=1, dim2=2).to(gpu.wide(dev)).log()
                prefix[i:i+m, 0] = (const - .5 * rho.square().sum(1)).cpu().numpy()
                prefix[i:i+m, 1:] = prefix[i:i+m, :1] + gains.cumsum(1).cpu().numpy()
                codes[i:i+m] = torch.cholesky_solve(bv, L)[..., 0].cpu().numpy()
                variances[i:i+m] = torch.cholesky_inverse(L).diagonal(dim1=1, dim2=2).cpu().numpy()
                continue
            quad = (rho * rho).sum(1) - (bv.transpose(1, 2) @ torch.linalg.solve(Gm, bv))[:, 0, 0]
            out[i:i + m] = (-0.5 * (quad + torch.logdet(Gm)) + const).cpu().numpy()
    if diagnostics:
        return dict(ll=prefix, z=codes, z_var=variances)
    return out
