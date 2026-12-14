# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EXPERIMENTAL research prototype (nothing in Celeris imports it; no job or setting uses it): uncertainty-aware pose
scoring (H1) and references without a particle group's own contribution (H2) for 3D refinement. The refinement loop that drives it on synthetic
and real particles: scripts/uncert_align_eval.py.

H1 - predictive scoring. The current score of a pose R (refine_particles' local search, half the log-likelihood):
    l0(R) = sum_k hw_k [Re(conj(x_k) a c_k e_k P_k(R)) - a^2 c_k^2 |P_k(R)|^2 / 2] / sigma2_k
treats the reference's slice P(R) as exact. Here the reference has an error of variance U(R k) at every frequency
(diagonal in Fourier space), so the image is x = a c e mu + n with Var(x_k) = V_k(R) = sigma2_k + a^2 c_k^2 U(R k):
    l1(R) = -1/2 sum_k hw_k [|x_k - a c_k e_k P_k(R)|^2 / V_k(R) + log V_k(R)].
U(k3) = w(|k|)^2 N_shell rho(k3) [+ (1 - w(|k|))^2 S_shell in mode "full"]: N_shell / S_shell the noise / signal power
of a half reference's slices in the shell (masked, unfiltered: from the two halves' difference / cross power), rho the
voxel's relative noise from its back-projection weight, rho = (den / (den + lam)^2) / <same over the shell's slice
points>, w the per-shell weight the reference was filtered by (sqrt(2 FSC / (1 + FSC))). A frequency the reference
holds poorly for this view (few particles there, a weak shell) counts less, and the score pays log V for it.

H2 - self-influence. A particle's own image is part of its half's reference (back-projected at its last pose), so its
noise correlates with its own reference at that pose. group_out(): the references of particle group g from the half's
accumulators minus the group's own (num - num_g, den - den_g), solved and filtered as the half's.

All functions work on abinitio.Volume grids (pad 2 or 1)."""
from __future__ import annotations

import math

import torch

from . import abinitio as ab
from .engine import freqs


def half_grid_volume(vals: torch.Tensor, b: int, dev, pad) -> ab.Volume:
    """A Volume whose spectrum's real part holds vals (G, G, H) - a real, Friedel-even quantity on the accumulators'
    half grid (x >= 0) - on the full grid (imaginary part 0). Its project() samples vals (times the centring checker:
    take .real * checker, or abs for a non-negative quantity)."""
    v = ab.Volume(b, dev, pad=pad, spectrum=False)
    G, H = v.G, v.G // 2
    v.acc = torch.zeros((G * G * H, 3), device=dev)
    v.acc[:, 0] = vals.reshape(-1).float()
    v.acc[:, 2] = 1.0
    v._open = False
    v.solve(0.0)
    v.acc = None
    return v


def shell_lambda(vol: ab.Volume, frac: float = 0.02) -> torch.Tensor:
    """The per-voxel regulariser _regularise_solve(frac) adds to den: frac x the shell's mean den (G, G, H)."""
    G, H = vol.G, vol.G // 2
    den = vol.den.view(G, G, H)
    sh = ab._shells_at(G, vol.pad, vol.dev, 0, G, half=True).long()
    n = int(sh.max()) + 1
    wx = torch.full((H,), 2.0, device=vol.dev)
    wx[0] = 1.0
    wv = wx.expand(G, G, H)
    s_num = torch.bincount(sh.reshape(-1), weights=(den * wv).reshape(-1), minlength=n)
    s_cnt = torch.bincount(sh.reshape(-1), weights=wv.reshape(-1), minlength=n)
    m = s_num / s_cnt.clamp_min(1)
    return frac * m[sh] + 1e-6 * float(m.max()) + 1e-30


def _slice_shell_means(vols, b: int, dev, n_rot: int = 96, seed: int = 0, cross: bool = False):
    """Per shell (cycles / box, rounded) of the 2D half plane: the mean over n_rot random views of |P|^2 of each
    Volume in vols (or, cross=True with two volumes, Re P1 conj P2 and |P1 - P2|^2 / 2)."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n_rot, 4, generator=g)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3).to(dev)
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    sh = torch.round(kr).long().reshape(-1)
    hw = torch.where(fx == 0, 0.5, 1.0)[None, :].expand(b, -1).reshape(-1)
    n = int(sh.max()) + 1
    cnt = torch.bincount(sh, weights=hw, minlength=n) * n_rot
    if cross:
        P1, P2 = (v.project(R).reshape(n_rot, -1) for v in vols)
        c = (P1 * P2.conj()).real
        d = 0.5 * (P1 - P2).abs() ** 2
        return [torch.bincount(sh, weights=(t * hw).sum(0), minlength=n) / cnt.clamp_min(1e-9) for t in (c, d)]
    out = []
    for v in vols:
        P = v.project(R).reshape(n_rot, -1)
        out.append(torch.bincount(sh, weights=(P.real.abs() * hw).sum(0), minlength=n) / cnt.clamp_min(1e-9))
    return out


class RefUncertainty:
    """U for the two half references of one iteration (H1). build(): halves = the two solved half Volumes (their
    accumulators still present: den), masked_raw = the two half maps masked as the references are but not filtered
    (Volumes, for N_shell and S_shell), w = the per-shell filter the references were weighted by (cycles / box b),
    mode "noise" (U = w^2 N rho) or "full" (+ (1 - w)^2 S). self.vols[h]: Volume of U for half h; self.stats: the
    per-shell numbers."""

    def __init__(self, vols, stats):
        self.vols = vols
        self.stats = stats

    @staticmethod
    def build(halves, masked_raw, w: torch.Tensor, mode: str = "noise", frac: float = 0.02, n_rot: int = 96):
        b, dev, pad = halves[0].b, halves[0].dev, halves[0].pad
        c_sh, d_sh = _slice_shell_means(masked_raw, b, dev, n_rot, cross=True)     # S (cross), N (half difference)
        n = len(c_sh)
        wf = torch.zeros(n, device=dev)
        k = min(n, len(w))
        wf[:k] = torch.as_tensor(w[:k], dtype=torch.float32, device=dev).nan_to_num(0)
        S = c_sh.clamp_min(0)
        N = d_sh
        out = []
        rho_means = []
        for v in halves:
            v._finish()
            G, H = v.G, v.G // 2
            den = v.den.view(G, G, H)
            lam = shell_lambda(v, frac)
            n0 = den / (den + lam) ** 2
            V0 = half_grid_volume(n0, b, dev, pad)
            m0 = _slice_shell_means([V0], b, dev, n_rot)[0]                       # the slices' shell mean of n0
            rho_means.append(m0)
            sh3 = ab._shells_at(G, pad, dev, 0, G, half=True).long().clamp(max=n - 1)
            rho = n0 / m0.clamp_min(1e-30)[sh3]
            u = (wf ** 2 * N)[sh3] * rho
            if mode == "full":
                u = u + ((1 - wf) ** 2 * S)[sh3]
            elif mode != "noise":
                raise ValueError(f"RefUncertainty mode {mode!r}: noise or full")
            out.append(half_grid_volume(u, b, dev, pad).projection_layout())
            del V0, rho, u, n0, lam
        return RefUncertainty(out, dict(S=S, N=N, w=wf))


def project_u(U: ab.Volume, A: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """U's slices at orientations A (n, 3, 3) on the frequencies keep: (n, P), real, >= 0."""
    return U.project(A, keep).abs()


def predictive_scores(P: torch.Tensor, Uq: torch.Tensor | None, x: torch.Tensor, ctf: torch.Tensor, e_t: torch.Tensor,
                      E: torch.Tensor, sigma2: torch.Tensor, hw: torch.Tensor, a: torch.Tensor | None = None):
    """Scores (n, J, S) of n particles at J orientations x S shift offsets (half the log-likelihood). P (n, J, F)
    slices of the reference, Uq (n, J, F) its variance there (None: the current score, V = sigma2), x (n, F) the
    particle, ctf (n, F), e_t (n, F) its stored shift's phase, E (S, F) the offsets' phases, sigma2 (F,) the noise,
    hw (F,) the half-plane weights, a (n,) contrast scales. With Uq: -1/2 sum hw [|x - a c e P|^2 / V + log V], V =
    sigma2 + a^2 c^2 U; without: sum hw [Re(conj(x) a c e P) - a^2 c^2 |P|^2 / 2] / sigma2 (the same up to terms that
    do not depend on the pose)."""
    a = torch.ones(x.shape[0], device=x.device) if a is None else a
    ac = a[:, None] * ctf                                                         # (n, F)
    q = hw * x.conj() * e_t * ac                                                  # (n, F)
    qE = q[:, :, None] * E.T[None]                                               # (n, F, S)
    if Uq is None:
        iv = (1.0 / sigma2)[None]
        cr = (P * iv[:, None]) @ qE                                               # (n, J, S)
        pw = (P.real ** 2 + P.imag ** 2) @ (hw * ac * ac * iv)[..., None]
        return cr.real - 0.5 * pw
    V = sigma2[None, None] + (ac * ac)[:, None] * Uq                             # (n, J, F)
    iV = 1.0 / V
    cr = ((P * iV) @ qE).real                                                     # (n, J, S)
    tx = iV @ (hw * (x.real ** 2 + x.imag ** 2))[..., None]                       # (n, J, 1)
    tp = ((P.real ** 2 + P.imag ** 2) * iV) @ (hw * ac * ac)[..., None]
    tl = (torch.log(V) * hw).sum(-1, keepdim=True)
    return cr - 0.5 * (tx + tp + tl)


def group_out(half: ab.Volume, group: ab.Volume, frac: float = 0.02) -> ab.Volume:
    """H2: a Volume solved from the half's accumulators minus the group's own (both made by insert with the same
    grid), regularised as _regularise_solve(frac)."""
    half._finish()
    group._finish()
    v = ab.Volume(half.b, half.dev, pad=half.pad, grid_correct=half.grid_correct, spectrum=False)
    v.acc = half.acc - group.acc
    v._open = False
    ab._regularise_solve(v, frac)
    return v


def angle_deg(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Rotation angle (deg) between A and B (n, 3, 3)."""
    tr = (A * B).sum((-1, -2))
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))


def mean_rotation(R: torch.Tensor) -> torch.Tensor:
    """The chordal L2 mean of rotations R (n, 3, 3) (SVD projection of their average)."""
    U, _, Vh = torch.linalg.svd(R.double().mean(0))
    D = torch.eye(3, dtype=torch.float64)
    D[2, 2] = torch.sign(torch.det(U @ Vh))
    return (U @ D @ Vh).float()


def shell_bands(b: int, box_a: float, bands) -> list:
    """Shell index ranges (lo, hi) of resolution bands [(lo_a, hi_a), ...] (A)."""
    return [(int(math.ceil(box_a / lo)), int(math.floor(box_a / hi))) for lo, hi in bands]
