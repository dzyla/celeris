# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes of variation of the density at fixed poses: continuous and discrete conformational heterogeneity as a few
principal modes of the particles' 3D density (Modes3D job), and maps along them or of clusters in their coordinates
(ModeMaps job). The method is probabilistic PCA solved by EM in Fourier space, after Punjani & Fleet, J Struct Biol
213:107702 (2021).

Model (particles at their refined poses A_i, shifts t_i and CTF):

    x_i = e(t_i) CTF_i a_i P_{A_i}(mu + sum_k z_ik W_k) + noise,     z_i ~ N(0, I),  noise per shell sigma^2(k)

mu is the mean map and W_1..W_K the modes (re-solved from the particles, so they are in the particles' own units; the
consensus map is not needed); a_i a per-particle scale (ice thickness, normalisation: fitted against the mean's
projection, so a pure change of contrast is not taken for a mode). EM:

  E-step  per particle, batched GEMMs: W_i = a_i CTF_i P_{A_i} W (projections of the K modes, frequencies of the band
          only), posterior precision I + Re(W_i^H D W_i) (D = 2 / sigma^2 per shell, half-plane counting), E[z_i] and
          E[z_i z_i^T].
  M-step  the mean and the K modes together: for every 3D Fourier voxel a (K+1) x (K+1) system
          sum_i a_i^2 E[z^ z^T] CTF^2 D  V = sum_i a_i E[z^] CTF D x_i   (z^ = (1, z)), accumulated by trilinear
          back-projection into the x >= 0 half of the grid (each image once; with symmetry the accumulators are then
          resampled over the operators, as Refine3D does) and solved voxel by voxel, regularised by lambda x the
          shell's mean weight. Then in real space: the modes masked (MaskCreate job / the refinement's solvent mask / an
          automatic one) and low-passed to the filter resolution, the mean to the particle sphere; the modes are
          rotated to their principal axes (orthogonal, ordered by variance - the prior is isotropic, so this changes
          nothing in the model) and the noise per shell re-estimated from the residuals.

Each iteration is one pass over the particles (the spectra the 2D engine holds, cropped to the band's box), so 200k
particles on a 24 GB card are a matter of the band box (8 A on a 340 A box: 98 px, 6 GB of fp16 spectra).
Reported per mode: sd (model standard deviation of the coordinate along the unit-norm mode, in map units, and relative
to the masked mean's norm), the standard deviation of the posterior means (shrunk towards 0 by the noise) and, from
two independent solves on the gold-standard halves, the correlation of the halves' modes matched to each mode, overall
and per Fourier shell (noise does not reproduce; |cc| >= 0.5 is "reproducible"). Figures show each mode low-passed to
where its halves agree.

Synthetic checks (tests/test_modes.py, 3000 particles, box 64, CTF, SNR ~0.4): a domain moving with a uniform
parameter -> |r(z_1, truth)| 0.98; two discrete states -> a two-cluster mixture recovers them (100 %); no motion ->
modes that do not reproduce between halves (|cc| <= 0.04).

Real data (our D2 set, 38.5k particles at the poses of a D2 Refine3D at 5.5 A, 8 A filter, RTX PRO 4000): an
unstructured sd of ~15 % of |mean| per mode (C1) whatever the data hold, so read the half-set |cc|, not the sd.
A known motion added to those particles (positive control, a 20-30 A domain moved by +-10-15 A) is found (|r| 0.88)
only once it carries ~10 % of the particle's density; at 2-6 % it stays below this noise floor. The analysis is a few
minutes per 40k particles (5 s per iteration at a 98 px band box, plus the two half solves); 192k particles: 25 s per
iteration, 6 GB of GPU memory besides the spectra (8 GB of fp16 spectra for 200k at this box). lambda 0.01-3 changes
neither the noise floor's structure nor the injected motion's recovery; 30 zeroes the modes.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from .clock import since
from .engine import TWO_PI, ctf_2d, freqs, has_bfactor, release_cache
from .maputil import read_mrc, resolution_from_fsc
from .maputil import write_mrc as maputil_write_mrc
from .project import logged


# --------------------------------------------------------------------------------------------- projector helpers
def _project(V0, ft: torch.Tensor, A: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Central slices of a stack of spectra ft (2C, G, G, G) (real / imag channels of C volumes, abinitio.Volume's
    grid) at orientations A (n, 3, 3), frequencies keep (b, bh) -> (n, C, P) complex, in the volume frame (the
    particle-frame spectrum is this times Volume.centre_phase)."""
    G, C = V0.G, ft.shape[0] // 2
    P = int(keep.sum())
    out = []
    chunk = max(1, 2_000_000 // max(P, 1))
    for i in range(0, len(A), chunk):
        q = V0._coords(A[i:i + chunk], keep)                                    # (m, P, 3)
        g = ((q + G // 2 + 0.5) / G * 2 - 1).reshape(1, len(q), P, 1, 3)
        s = F.grid_sample(ft[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        s = s.reshape(C, 2, len(q), P)
        out.append(torch.complex(s[:, 0], s[:, 1]).permute(1, 0, 2))
    return torch.cat(out) if out else torch.zeros((0, C, P), dtype=torch.complex64, device=ft.device)


SYM_RESAMPLE = True     # solve() at pad 2: symmetry by resampling the accumulators once per pass (False: every image
                        # splatted at each operator; C8 INX-6: 64 s per iteration, most of it the 8 splats)


# The accumulators of solve() hold the x >= 0 half of the grid (abinitio.Volume's layout): (G G H, Ch), index
# (z G + y) H + x, x = 0..H-1 (frequency x), y / z = frequency + G/2. A point with q_x < 0 goes in as its Friedel mate
# (-q, channels times conj), the x = 0 plane gets the mates of its own points once (_finish_half), and the full grid is
# the conjugate mirror (_full_from_half): the same sums as splatting every point and its mate into the full grid, at
# half the splatting and memory.
def _splat(acc: torch.Tensor, V0, A: torch.Tensor, vals: torch.Tensor, keep: torch.Tensor, conj: torch.Tensor):
    """Trilinear back-projection of per-frequency values vals (n, P, Ch) at orientations A into the half-grid acc
    (G G H, Ch); a point with negative x as its Friedel mate (channels times conj: -1 on imaginary parts)."""
    G, H = V0.G, V0.G // 2
    q = V0._coords(A, keep).reshape(-1, 3)
    v = vals.reshape(-1, vals.shape[-1])
    neg = q[:, 0] < 0
    q = torch.where(neg[:, None], -q, q)
    v = torch.where(neg[:, None], v * conj, v)
    p = q + torch.tensor([0.0, G // 2, G // 2], device=q.device)
    p0 = torch.floor(p)
    f = p - p0
    p0 = p0.long()
    # every point at all 8 corners: an out-of-grid corner adds weight 0 at index 0 (no boolean compaction: host syncs)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                ix, iy, iz = p0[:, 0] + dx, p0[:, 1] + dy, p0[:, 2] + dz
                wt = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                      * (f[:, 2] if dz else 1 - f[:, 2]))
                ok = (ix < H) & (iy >= 0) & (iy < G) & (iz >= 0) & (iz < G)
                acc.index_add_(0, torch.where(ok, (iz * G + iy) * H + ix, 0), v * torch.where(ok, wt, 0.0)[:, None])


def _mirror_yz(P: torch.Tensor) -> torch.Tensor:
    """P[(G - z) % G, (G - y) % G] for the leading (z, y) axes: the frequency -k of the centred index."""
    return torch.roll(torch.flip(P, (0, 1)), shifts=(1, 1), dims=(0, 1))


def _finish_half(acc: torch.Tensor, G: int, conj: torch.Tensor):
    """Complete the x = 0 plane of a half-grid accumulator: a point there also stands for its mate at (0, -y, -z)."""
    a0 = acc.view(G, G, G // 2, -1)[:, :, 0]
    a0 += _mirror_yz(a0.clone()) * conj


def _symmetrize_half(acc: torch.Tensor, G: int, ops: torch.Tensor, conj: torch.Tensor) -> torch.Tensor:
    """abinitio.Volume.symmetrize for a half-grid accumulator of any number of channels (conj: their signs for a
    Friedel mate): every channel at grid point p becomes the sum over the operators S of its trilinear sample at S p
    (negative x read as the mate) - inserting every image at A @ S, for one resampling of the grid."""
    H, dev = G // 2, acc.device
    Ch = acc.shape[1]
    src = acc.view(G, G, H, Ch).permute(3, 0, 1, 2).contiguous()          # (Ch, G, G, H)
    out = acc.view(G, G, H, Ch)
    ops = [S.to(dev) for S in ops.detach().cpu().float() if not torch.allclose(S, torch.eye(3))]
    r = torch.arange(G, device=dev, dtype=torch.float32) - G // 2
    rx = torch.arange(H, device=dev, dtype=torch.float32)
    cz = max(1, int(4e6 // (G * H)))
    sc = torch.tensor([2.0 / H, 2.0 / G, 2.0 / G], device=dev)
    off = torch.tensor([0.0, G // 2, G // 2], device=dev)
    sgn = conj.view(Ch, 1, 1, 1)
    for z0 in range(0, G, cz):
        zz = r[z0:z0 + cz]
        q = torch.stack(torch.broadcast_tensors(rx[None, None, :], r[None, :, None], zz[:, None, None]), -1)
        tot = torch.zeros((Ch,) + q.shape[:3], device=dev)
        for S in ops:
            qs = q @ S.T
            neg = qs[..., 0] < 0
            qs = torch.where(neg[..., None], -qs, qs)
            g = ((qs + off + 0.5) * sc - 1)[None]
            smp = F.grid_sample(src[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            tot += torch.where(neg[None], smp * sgn, smp)
        out[z0:z0 + cz] += tot.permute(1, 2, 3, 0)
    return acc


def _full_from_half(h: torch.Tensor, G: int) -> torch.Tensor:
    """(Cc, 2, G G H) half-grid spectra (real / imaginary) -> (Cc, 2, G^3) on the full grid (x index = frequency +
    G/2): x < 0 is the conjugate mirror of x > 0; the x = -G/2 plane stays 0 (outside the band)."""
    H = G // 2
    Cc = h.shape[0]
    hv = h.view(Cc, 2, G, G, H)
    out = torch.zeros((Cc, 2, G, G, G), device=h.device)
    out[..., H:] = hv
    m = _mirror_yz(hv[..., 1:].permute(2, 3, 4, 0, 1)).permute(3, 4, 0, 1, 2)    # (Cc, 2, G, G, H-1): -k of x = 1..H-1
    m[:, 1] = -m[:, 1]
    out[..., 1:H] = m.flip(-1)
    return out.view(Cc, 2, -1)


def _triu(C: int):
    return [(c, d) for c in range(C) for d in range(c, C)]


def upsample(v: torch.Tensor, b_out: int) -> torch.Tensor:
    """A real map Fourier-padded (or cropped) to b_out^3 over the same box in A, values kept."""
    from .abinitio import _to_box
    b = v.shape[0]
    return v if b == b_out else _to_box(v, b_out, v.device) * (b_out / b) ** 3


def stable_eigh(M: torch.Tensor, what: str = "matrix"):
    """Eigenvalues (ascending) and eigenvectors of a small symmetric matrix, robustly: float64, symmetrised, on the
    CPU (cuSOLVER's syevd has failed to converge on Gram matrices with nearly repeated eigenvalues); a non-finite
    entry raises a ValueError naming what it came from instead of the solver's 'failed to converge'; a solver
    failure retries with a relative jitter on the diagonal, then takes the SVD of M shifted to be positive
    semi-definite (M + |M| I: its singular vectors are M's eigenvectors, also for an indefinite M). Results on M's
    device in float64 (float32 on a device without float64, MPS)."""
    dev = M.device
    out = torch.float32 if dev.type == "mps" else torch.float64
    A = M.detach().cpu().double()
    A = 0.5 * (A + A.T)
    if not bool(torch.isfinite(A).all()):
        raise ValueError(f"non-finite values in the {what} ({int((~torch.isfinite(A)).sum())} of {A.numel()} "
                         "entries): the data or a previous step produced NaN / inf")
    eye = torch.eye(len(A), dtype=A.dtype)
    scale = float(A.abs().max()) or 1.0
    for jit in (0.0, 1e-12, 1e-9):
        try:
            ev, R = torch.linalg.eigh(A + jit * scale * eye)
            return (ev - jit * scale).to(dev, out), R.to(dev, out)
        except RuntimeError:            # torch.linalg.LinAlgError
            continue
    c = float(torch.linalg.matrix_norm(A, 2))
    U, S, _ = torch.linalg.svd(A + c * eye)     # positive semi-definite: SVD = eigen-decomposition
    ev = S - c
    o = torch.argsort(ev)
    return ev[o].to(dev, out), U[:, o].to(dev, out)


# ------------------------------------------------------------------------------------------------------- solver
def solve(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, n_comp: int = 3, filter_res_a: float = 8.0,
          n_iter: int = 20, lam: float = 0.01, sym: str = "C1", mask: torch.Tensor | None = None,
          highpass_a: float = 0.0, scale: bool = True, box: int | None = None, seed: int = 0, log=print,
          tag: str = "", grid_correct: bool | None = None, quiet_iters: bool = False, last: bool = False,
          method: str = "ppca", **cov_kw) -> dict:
    """Probabilistic PCA of particles idx (host indices of clf's loaded spectra) at orientations A (n, 3, 3) and model
    shifts t (n, 2) A. mask: real (b, b, b) at the working box (None: masking.auto_mask of the mean). Returns dict:
    mean (b^3), basis (K, b^3, unit norm), sd (K,) model sd along each unit component (map units), z (n, K) posterior
    means (prior sd units: frame alpha of the series is coordinate alpha), scale (n,), mask, b, apix, history.
    method "covariance": the same outputs from the low-rank moment fit of covmodes.solve (cov_kw: its own arguments;
    n_iter = its least-squares steps).
    Tilt stacks (subtomogram particles): clf a tomo_modes.TiltData, idx its particle rows, A and t None - every image
    of a particle at its own composite orientation and model shift (held by the TiltData), premultiplied (x = w^2 a
    P(mu + W z) + w n, tomo_refine's likelihood), one coordinate per particle from the sum of its images' terms
    (tilt_pass)."""
    tomo = bool(getattr(clf, "tilt_stacks", False))
    if method == "covariance" and tomo:
        raise ValueError("modes: method covariance is not implemented for tilt stacks (subtomogram particles): ppca")
    if method == "covariance":
        from .covmodes import solve as cov_solve
        return cov_solve(clf, idx, A, t, n_comp=n_comp, filter_res_a=filter_res_a, n_iter=n_iter, lam=lam, sym=sym,
                         mask=mask, highpass_a=highpass_a, scale=scale, box=box, seed=seed, log=log, tag=tag,
                         grid_correct=grid_correct, quiet_iters=quiet_iters, last=last, **cov_kw)
    if method != "ppca":
        raise ValueError(f"modes: method {method!r} is not one of ppca, covariance")
    from .abinitio import Volume, sphere_mask, symmetry_ops
    from .abinitio import envelope_diameter as ab_envelope
    from .masking import _lowpass, auto_mask
    dev, box_a = clf.dev, clf.box_a
    b = int(box or clf.bmax)
    apix = box_a / b
    K, n = int(n_comp), len(idx)
    k_hi = box_a / filter_res_a
    if k_hi > b / 2 - 2:
        log(f"[modes] filter resolution {filter_res_a:.1f} A is beyond the working box's Nyquist "
            f"({2 * apix:.1f} A): using {box_a / (b / 2 - 2):.1f} A")
        k_hi = b / 2 - 2
    k_lo = max(1.0, box_a / highpass_a) if highpass_a and highpass_a > 0 else 1.0
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    # the band: the model is band-limited (cosine edge of the real-space low-pass to 1.1 k_hi)
    band = (kr >= k_lo) & (kr <= min(b / 2 - 1, 1.1 * k_hi))
    P = int(band.sum())
    empty_band(P, box_a, b, filter_res_a, highpass_a)
    shb = torch.round(kr[band]).long()
    fxb = fx[None, :].expand(b, -1)[band]
    fyb = fy[:, None].expand(-1, len(fx))[band]
    hw = torch.where(fxb == 0, 0.5, 1.0)          # the kx = 0 column holds each coefficient and its Friedel mate
    ph = TWO_PI / box_a
    ops = symmetry_ops(sym).to(dev)
    C = K + 1
    T = C * (C + 1) // 2
    Ch = 2 * C + T
    if tomo:            # the images' spectra on the band in the volume frame, cached once (half solves reuse them)
        clf.prepare(b, band, Volume(b, dev, pad=1, spectrum=False).centre_phase[band].conj(), ph, fxb, fyb, log=log)
    # padding: accumulators (Ch), the stack of spectra and its transients per padded voxel
    free = _free(dev)
    pad = 2 if (8 * b ** 3) * (Ch + 4 * C + 8) * 4 < 0.35 * free else 1
    # gridding correction on: without it trilinear sampling and splatting each damp the map away from the centre
    # (sinc^2 per axis), the M-step's basis came back too weak for its own E-step and the coordinates grew to make up
    # for it (synthetic domain motion: sd of the posterior means 1.9, where an EM fixed point has <= 1; with it 0.83,
    # same |r| 0.98; per-particle scales 1.12 -> 1.03)
    gc = True if grid_correct is None else (bool(grid_correct) or pad == 1)
    V0 = Volume(b, dev, pad=pad, grid_correct=gc)
    G = V0.G
    chk = V0.centre_phase[band].conj()      # (image -> volume frame; real for an even box)
    sph = sphere_mask(b, max(clf.p.diameter_a, getattr(clf, "envelope_a", 0.0) or 0.0) / 2 / apix, 3.0, dev)
    sh3 = V0.shell_index().reshape(-1).long()
    nsh = int(sh3.max()) + 1
    cnt3 = torch.bincount(sh3, minlength=nsh).clamp_min(1).float()
    sh_h = sh3.view(G, G, G)[:, :, G // 2:].reshape(-1)                  # the accumulators' x >= 0 half
    w_h = torch.where(torch.arange(G // 2, device=dev) == 0, 1.0, 2.0).expand(G, G, -1).reshape(-1)
    del sh3
    # symmetry: each image splatted once and the accumulators resampled over the operators (pad 2, as
    # refine_particles); at pad 1 resampling is too coarse, every image is splatted at each operator
    resample = len(ops) > 1 and pad >= 2 and SYM_RESAMPLE
    ops_i = torch.eye(3, device=dev)[None] if resample else ops
    # particles per batch: projections, data, products (complex, C x P), the back-projected values (Ch x P, with
    # their trilinear transients) - a quarter of the free memory
    per = P * (C * 8 * 6 + Ch * 4 * 4 + 120)
    nb = int(max(32, min(8192, 0.25 * free / per)))
    if tomo:            # particles per batch: all the images of each
        nb = clf.particles_per_batch(per, free)
    else:
        A, t = A.float(), t.float()
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()

    post = {}                                   # the final E-step's posterior variances (statepath: measurement noise)

    def real_of(ft):
        return Volume(b, dev, pad=pad, ft=ft, pre=False, grid_correct=gc).real()

    def ft_of(v):
        vol = Volume(b, dev, pad=pad, grid_correct=gc)
        vol.set_real(v)
        return vol.ft

    def one_pass(stack, sig2b, accumulate: bool, estep: bool):
        """stack: (2Cs, G^3) spectra (mean + Ks basis) or None (accumulate the mean from the data alone); sig2b: noise
        power of each band frequency (None: unit weights)."""
        Cs = 1 if stack is None else stack.shape[0] // 2
        Ks = Cs - 1
        Cc = Cs if accumulate else 0
        Tc = Cc * (Cc + 1) // 2
        acc = torch.zeros((G * G * (G // 2), 2 * Cc + Tc), device=dev) if accumulate else None       # x >= 0 half
        conj = torch.ones(2 * Cc + Tc, device=dev)
        conj[1:2 * Cc:2] = -1
        pairs = _triu(Cc)
        w = hw * (2.0 / sig2b) if sig2b is not None else hw      # log p(x|z) = -sum_half |r|^2 / sigma^2
        res_pow = torch.zeros(int(kr.max()) + 2, device=dev)
        res_cnt = torch.zeros_like(res_pow)
        Z = torch.zeros((n, Ks)) if estep and Ks else None
        Zv = torch.zeros((n, Ks)) if estep and Ks else None       # posterior variances (diagonal of Sigma_i)
        S_all = torch.ones(n)
        for i in range(0, n, nb):
            j = idx[i:i + nb]
            m = len(j)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))[:, band]
            tt = t[i:i + nb].to(dev)
            AA = A[i:i + nb].to(dev)
            sh_ = torch.exp(1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None])) * chk   # unshifted, volume frame
            # the E-step (scale, coordinates, noise) on the images as alignment sees them, the accumulation on the
            # images as loaded (the 3D jobs: unmasked)
            masked = bool(getattr(getattr(clf, "p", None), "image_mask_a", 0))
            xs = (clf._fetch_align if masked else clf._fetch)(j, dev, b)[:, band] * sh_
            xr = clf._fetch(j, dev, b)[:, band] * sh_ if accumulate and masked else xs
            del sh_
            a = torch.ones(m, device=dev)
            Ez = torch.zeros((m, 0), device=dev)
            Ezz = torch.zeros((m, 0, 0), device=dev)
            if stack is not None:
                Pm = _project(V0, stack.view(-1, G, G, G), AA, band)                      # (m, Cs, P)
                CP0 = ctf * Pm[:, 0]
                if scale:
                    a = ((w * (CP0.conj() * xs).real).sum(1) / (w * CP0.abs() ** 2).sum(1).clamp_min(1e-30)).clamp(0.2, 5.0)
                r = xs - a[:, None] * CP0
                if Ks:
                    Wb = (a[:, None, None] * ctf[:, None]) * Pm[:, 1:]                   # (m, K, P)
                    Wr, Wi = Wb.real * w, Wb.imag * w
                    Mt = Wr @ Wb.real.transpose(1, 2) + Wi @ Wb.imag.transpose(1, 2)    # (m, K, K)
                    bv = Wr @ r.real[:, :, None] + Wi @ r.imag[:, :, None]                # (m, K, 1)
                    Sig = torch.linalg.inv(torch.eye(Ks, device=dev) + Mt)
                    Ez = (Sig @ bv)[:, :, 0]
                    Ezz = Sig + Ez[:, :, None] * Ez[:, None, :]
                    r = r - (Ez[:, :, None] * Wb).sum(1)
                    del Wb, Wr, Wi, Pm
                res_pow.index_add_(0, shb, (r.abs() ** 2).sum(0))
                res_cnt.index_add_(0, shb, torch.full_like(shb, m, dtype=torch.float32))
                del r, CP0
            if Z is not None:
                Z[i:i + nb] = Ez.cpu()
                if Ks and stack is not None:
                    Zv[i:i + nb] = torch.diagonal(Sig, dim1=1, dim2=2).cpu()
            S_all[i:i + nb] = a.cpu()
            if accumulate:
                zh = torch.cat([torch.ones((m, 1), device=dev), Ez], 1)                  # (m, C)
                S = torch.zeros((m, Cc, Cc), device=dev)
                S[:, 0, 0] = 1
                if Ks:
                    S[:, 0, 1:] = Ez
                    S[:, 1:, 0] = Ez
                    S[:, 1:, 1:] = Ezz
                St = torch.stack([S[:, c, d] for c, d in pairs], 1)                      # (m, T)
                base_c = ctf * w * xr
                base_r = ctf * ctf * w
                cv = torch.view_as_real((a[:, None] * zh)[:, None, :] * base_c[:, :, None]).reshape(m, P, 2 * Cc)
                rv = (a[:, None] ** 2 * St)[:, None, :] * base_r[:, :, None]
                vals = torch.cat([cv, rv], 2)
                del cv, rv, base_c, base_r
                for S_ in ops_i:
                    _splat(acc, V0, AA @ S_, vals, band, conj)
                del vals
            del xs, xr, ctf
        if accumulate:
            _finish_half(acc, G, conj)
            if resample:
                _symmetrize_half(acc, G, ops, conj)
        sigma2 = torch.where(res_cnt > 0, res_pow / res_cnt.clamp_min(1), torch.zeros_like(res_pow))
        if Zv is not None:
            post["var"] = Zv
        return acc, Z, S_all, sigma2

    def tilt_pass(stack, sig2b, accumulate: bool, estep: bool):
        """one_pass for tilt stacks (clf: tomo_modes.TiltData). An image x of particle p in tilt t is premultiplied,
        x = w^2 a_p e_t P_t(mu + W z_p) + w n (w = CTF x dose weight x scale, tomo_refine), so with D = 2 / sigma2 per
        shell (half-plane counting) and x moved to the volume frame: a_p = sum D Re(P0* x) / sum D w^2 |P0|^2 over the
        particle's images; the posterior precision I + sum_t sum_k D w^2 a^2 Re(P_k* P_l), the mean's right-hand side
        sum D a Re(P_k* (x - w^2 a P0)) - each image's terms summed per particle (index_add), so all its tilts pin one
        coordinate; the M-step accumulates D x and D w^2 at each image's composite orientation with its particle's
        moments; the noise per shell sum |x - w^2 model|^2 / sum w^2 (tomo_refine's)."""
        Cs = 1 if stack is None else stack.shape[0] // 2
        Ks = Cs - 1
        Cc = Cs if accumulate else 0
        Tc = Cc * (Cc + 1) // 2
        acc = torch.zeros((G * G * (G // 2), 2 * Cc + Tc), device=dev) if accumulate else None       # x >= 0 half
        conj = torch.ones(2 * Cc + Tc, device=dev)
        conj[1:2 * Cc:2] = -1
        pairs = _triu(Cc)
        w = hw * (2.0 / sig2b) if sig2b is not None else hw
        res_pow = torch.zeros(int(kr.max()) + 2, device=dev)
        res_cnt = torch.zeros_like(res_pow)
        Z = torch.zeros((n, Ks)) if estep and Ks else None
        Zv = torch.zeros((n, Ks)) if estep and Ks else None
        S_all = torch.ones(n)
        eye = torch.eye(max(Ks, 1), device=dev)[:Ks, :Ks]
        for i, m, lp, x, h, CC in clf.batches(idx, nb, dev):
            mi = len(lp)
            a = torch.ones(m, device=dev)
            Ez = torch.zeros((m, 0), device=dev)
            Ezz = torch.zeros((m, 0, 0), device=dev)
            Sig = None
            if stack is not None:
                Pm = _project(V0, stack.view(-1, G, G, G), CC, band)                      # (mi, Cs, P)
                P0 = Pm[:, 0]
                if scale:
                    num = torch.zeros(m, device=dev).index_add_(0, lp, (w * (P0.conj() * x).real).sum(1))
                    den = torch.zeros(m, device=dev).index_add_(0, lp, (w * h * P0.abs() ** 2).sum(1))
                    a = (num / den.clamp_min(1e-30)).clamp(0.2, 5.0)
                ai = a[lp]
                r = x - (ai[:, None] * h) * P0
                if Ks:
                    Q = ai[:, None, None] * Pm[:, 1:]                                      # (mi, K, P): a P_k
                    Qr, Qi = Q.real, Q.imag
                    wh = w * h
                    Mt = torch.zeros((m, Ks, Ks), device=dev).index_add_(
                        0, lp, (Qr * wh[:, None]) @ Qr.transpose(1, 2) + (Qi * wh[:, None]) @ Qi.transpose(1, 2))
                    bv = torch.zeros((m, Ks, 1), device=dev).index_add_(
                        0, lp, (Qr * w) @ r.real[:, :, None] + (Qi * w) @ r.imag[:, :, None])
                    Sig = torch.linalg.inv(eye + Mt)
                    Ez = (Sig @ bv)[:, :, 0]
                    Ezz = Sig + Ez[:, :, None] * Ez[:, None, :]
                    r = r - h * (Ez[lp][:, :, None] * Q).sum(1)
                    del Q, Qr, Qi, wh, Mt, bv
                res_pow.index_add_(0, shb, (r.abs() ** 2).sum(0))
                res_cnt.index_add_(0, shb, h.sum(0))
                del r, P0, Pm
            if Z is not None:
                Z[i:i + m] = Ez.cpu()
                if Ks and Sig is not None:
                    Zv[i:i + m] = torch.diagonal(Sig, dim1=1, dim2=2).cpu()
            S_all[i:i + m] = a.cpu()
            if accumulate:
                zh = torch.cat([torch.ones((m, 1), device=dev), Ez], 1)                  # (m, C)
                Sm = torch.zeros((m, Cc, Cc), device=dev)
                Sm[:, 0, 0] = 1
                if Ks:
                    Sm[:, 0, 1:] = Ez
                    Sm[:, 1:, 0] = Ez
                    Sm[:, 1:, 1:] = Ezz
                St = torch.stack([Sm[:, c, d] for c, d in pairs], 1)                    # (m, T)
                base_c = w * x
                base_r = w * h
                cv = torch.view_as_real((a[:, None] * zh)[lp][:, None, :] * base_c[:, :, None]).reshape(mi, P, 2 * Cc)
                rv = (a[:, None] ** 2 * St)[lp][:, None, :] * base_r[:, :, None]
                vals = torch.cat([cv, rv], 2)
                del cv, rv, base_c, base_r
                for S_ in ops_i:
                    _splat(acc, V0, CC @ S_, vals, band, conj)
                del vals
            del x, h, CC
        if accumulate:
            _finish_half(acc, G, conj)
            if resample:
                _symmetrize_half(acc, G, ops, conj)
        sigma2 = torch.where(res_cnt > 0, res_pow / res_cnt.clamp_min(1e-30), torch.zeros_like(res_pow))
        if Zv is not None:
            post["var"] = Zv
        return acc, Z, S_all, sigma2

    if tomo:
        one_pass = tilt_pass        # noqa: F811 (the same EM below, on tilt stacks)

    def m_solve(acc, Cc):
        """Per-voxel (Cc x Cc) systems on the half grid; returns spectra (Cc, 2, G^3) on the full grid."""
        pairs = _triu(Cc)
        num = acc[:, :2 * Cc].view(-1, Cc, 2)
        H00 = acc[:, 2 * Cc]
        # the shell means of the full grid: each x > 0 voxel stands for its mate too
        m_sh = torch.zeros(nsh, device=dev).index_add_(0, sh_h, H00 * w_h) / cnt3
        reg = m_sh[sh_h]
        eps = 1e-6 * float(m_sh.max())
        nv = len(acc)
        out = torch.empty((Cc, 2, nv), device=dev)
        step = max(1, int(2e6))
        for s0 in range(0, nv, step):
            sl = slice(s0, s0 + step)
            mm = min(step, nv - s0)
            H = torch.empty((mm, Cc, Cc), device=dev)
            for k, (c, d) in enumerate(pairs):
                H[:, c, d] = acc[sl, 2 * Cc + k]
                H[:, d, c] = acc[sl, 2 * Cc + k]
            H[:, 0, 0] += 0.02 * reg[sl] + eps
            for c in range(1, Cc):
                H[:, c, c] += lam * reg[sl] + eps
            out[:, :, sl] = torch.linalg.solve(H, num[sl]).permute(1, 2, 0)
        del H
        return _full_from_half(out, G)

    def basis_real(sol):
        Wr = torch.stack([_lowpass(real_of(sol[c].view(2, G, G, G)) * mask, apix, box_a / k_hi) for c in range(1, C)])
        return Wr

    def orthogonalise(Wr):
        flat = Wr.reshape(K, -1)
        ev, U = stable_eigh(flat @ flat.T, "Gram matrix of the modes")
        o = torch.argsort(ev, descending=True)
        flat = U[:, o].T.to(flat.dtype) @ flat
        for k in range(K):                       # sign: the largest-magnitude voxel positive
            if flat[k, flat[k].abs().argmax()] < 0:
                flat[k] = -flat[k]
        return flat.reshape(Wr.shape)

    def stack_of(mean_r, Wr):
        return torch.cat([ft_of(mean_r)] + [ft_of(w_) for w_ in Wr]).reshape(2 * (1 + len(Wr)), -1)

    # ---- the mean from the data alone, then the noise against it
    acc, _, _, _ = one_pass(None, None, True, False)
    sol = m_solve(acc, 1)
    del acc
    mean_raw = real_of(sol[0].view(2, G, G, G))
    # the sphere holds the mean's density (abinitio.envelope_diameter), not only the 2D particle mask's diameter
    env_ = ab_envelope(mean_raw, apix, clf.p.diameter_a)
    if env_ > max(clf.p.diameter_a, getattr(clf, "envelope_a", 0.0) or 0.0) + 2 * apix:
        clf.envelope_a = env_
        sph = sphere_mask(b, env_ / 2 / apix, 3.0, dev)
        log(f"[modes] the mean's density reaches {env_:.0f} A across: the sphere is {env_:.0f} A, the particle mask "
            f"{clf.p.diameter_a:.0f} A")
    mean_r = mean_raw * sph
    del sol, mean_raw
    if mask is None:
        mask = auto_mask(mean_r, apix, lowpass_a=max(15.0, filter_res_a), extend_a=6.0, soft_a=8.0,
                         diameter_a=max(clf.p.diameter_a, getattr(clf, "envelope_a", 0.0) or 0.0))
        log(f"[modes] automatic mask: {float(mask.sum()) * apix ** 3 / 1e6:.2f} M A^3")
    mask = mask.to(dev).float()
    st = torch.cat([ft_of(mean_r)]).reshape(2, -1)
    _, _, a0, sigma2 = one_pass(st, None, False, False)
    mean_r = mean_r * float(a0.mean())
    sig2b = sigma2.clamp_min(1e-30)[shb]
    # ---- random start: smooth noise in the mask, small next to the mean
    mnorm = float((mean_r * mask).norm())
    Wr = torch.stack([_lowpass(torch.randn((b, b, b), generator=g).to(dev) * mask, apix, box_a / k_hi) for _ in range(K)])
    Wr = orthogonalise(Wr)
    Wr = Wr / Wr.reshape(K, -1).norm(dim=1)[:, None, None, None] * 0.1 * mnorm
    history = []
    U_prev = None
    log(f"[modes]{tag} {n:,} particles, {K} modes, band {box_a / k_lo:.0f}-{box_a / k_hi:.1f} A ({P} "
        f"frequencies), box {b} (pad {pad}), {sym}, batches of {nb}")
    # quiet_iters (a start inside another job: Manifold3D, flex): one short line per pass with the time left, not the
    # modes' sizes
    from .progress import Steps
    steps = Steps(n_iter + 1, f"PPCA{tag}", log=log if quiet_iters else None, tag=f"[modes]{tag}", every=0.0, what="pass",
                  last=last)                     # last: the solve is its job's whole stage (Modes3D's progress strip)
    for it in range(n_iter):
        st = stack_of(mean_r, Wr)
        acc, _, a_it, sigma2 = one_pass(st, sig2b, True, True)
        del st
        sol = m_solve(acc, C)
        del acc
        # a (mu + W z) is unchanged by a -> c a, mu -> mu / c: the pass's mean scale goes into the maps, so the scales
        # stay at mean 1 (left alone, the regularised mean shrank every iteration and the scales ran off to the clamp)
        abar = float(a_it.mean())
        mean_r = real_of(sol[0].view(2, G, G, G)) * sph * abar
        Wr = orthogonalise(basis_real(sol)) * abar
        del sol
        sig2b = sigma2.clamp_min(1e-30)[shb]
        sd = Wr.reshape(K, -1).norm(dim=1)
        U = Wr.reshape(K, -1) / sd[:, None].clamp_min(1e-30)
        ov = float(((U_prev @ U.T) ** 2).sum() / K) if U_prev is not None else float("nan")
        U_prev = U
        mnorm = float((mean_r * mask).norm())
        history.append(dict(it=it + 1, sd_rel=[round(float(s) / max(mnorm, 1e-30), 5) for s in sd],
                            overlap=round(ov, 5), seconds=round(since(t0), 1)))
        steps(it + 1)
        if not quiet_iters:
            log(f"[modes]{tag} it {it + 1}/{n_iter}: sd / |mean| " + " ".join(f"{float(s) / mnorm * 100:.2f}%" for s in sd)
                + (f", subspace overlap with the last {ov:.4f}" if ov == ov else "") + f" ({since(t0):.1f}s{steps.tail()})")
    # ---- final E-step: every particle's coordinates on the final (orthogonal, ordered) basis
    st = stack_of(mean_r, Wr)
    _, Z, a, _ = one_pass(st, sig2b, False, True)
    steps(n_iter + 1)
    del st
    sd = Wr.reshape(K, -1).norm(dim=1)
    basis = Wr / sd[:, None, None, None].clamp_min(1e-30)
    release_cache()
    return dict(mean=mean_r, basis=basis, sd=sd.cpu(), z=Z, z_var=post.get("var"), scale=a, mask=mask, b=b, apix=apix,
                box_a=box_a,
                mean_norm=float((mean_r * mask).norm()), history=history, sigma2=sigma2.cpu(),
                band_a=(box_a / k_lo, box_a / k_hi), seconds=round(time.time() - t0, 1))


def posterior_pass(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, mean: torch.Tensor, W: torch.Tensor,
                   filter_res_a: float, highpass_a: float = 0.0, scale: bool = True, passes: int = 2,
                   log=print) -> dict:
    """The E-step of a finished Modes3D job's model again, over particles idx (host indices of clf's loaded spectra) at
    orientations A and shifts t: mean (b, b, b) and W (K, b, b, b) = sd_k u_k on the band's box b (the job's maps put
    on it with values kept: upsample). The noise per shell comes from the residuals of the pass before (the first pass:
    unit weights), as solve's iterations. Returns z (n, K) posterior means, z_var (n, K) posterior variances (diagonal
    of Sigma_i = (I + M_i)^-1), scale (n,), sigma2. statepath uses it for Modes3D jobs made before the job stored its
    posterior sd (columns mode_k_sd); z should give back the job's own coordinates (the caller checks)."""
    from .abinitio import Volume
    dev, box_a = clf.dev, clf.box_a
    b = int(mean.shape[0])
    K = int(W.shape[0])
    k_hi = min(box_a / filter_res_a, b / 2 - 2)
    k_lo = max(1.0, box_a / highpass_a) if highpass_a and highpass_a > 0 else 1.0
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= k_lo) & (kr <= min(b / 2 - 1, 1.1 * k_hi))
    P = int(band.sum())
    empty_band(P, box_a, b, filter_res_a, highpass_a)
    shb = torch.round(kr[band]).long()
    fxb = fx[None, :].expand(b, -1)[band]
    fyb = fy[:, None].expand(-1, len(fx))[band]
    hw = torch.where(fxb == 0, 0.5, 1.0)
    ph = TWO_PI / box_a
    free = _free(dev)
    pad = 2 if (8 * b ** 3) * (2 * (K + 1) + 8) * 4 < 0.35 * free else 1
    V0 = Volume(b, dev, pad=pad, grid_correct=True)
    G = V0.G
    chk = V0.centre_phase[band].conj()      # (image -> volume frame; real for an even box)

    def ft_of(v):
        vol = Volume(b, dev, pad=pad, grid_correct=True)
        vol.set_real(v.to(dev).float())
        return vol.ft
    stack = torch.cat([ft_of(mean)] + [ft_of(w) for w in W]).reshape(2 * (K + 1), -1)
    n = len(idx)
    per = P * ((K + 1) * 8 * 6 + 120)
    nb = int(max(32, min(8192, 0.25 * free / per)))
    A, t = A.float(), t.float()
    masked = bool(getattr(getattr(clf, "p", None), "image_mask_a", 0))
    sig2b = None
    Z = torch.zeros((n, K))
    Zv = torch.zeros((n, K))
    S = torch.ones(n)
    sigma2 = None
    t0 = time.time()
    for ps in range(max(1, int(passes))):
        w = hw * (2.0 / sig2b) if sig2b is not None else hw
        res_pow = torch.zeros(int(kr.max()) + 2, device=dev)
        res_cnt = torch.zeros_like(res_pow)
        for i in range(0, n, nb):
            j = idx[i:i + nb]
            m = len(j)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))[:, band]
            tt = t[i:i + nb].to(dev)
            sh_ = torch.exp(1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None])) * chk
            xs = (clf._fetch_align if masked else clf._fetch)(j, dev, b)[:, band] * sh_
            Pm = _project(V0, stack.view(-1, G, G, G), A[i:i + nb].to(dev), band)
            CP0 = ctf * Pm[:, 0]
            a = torch.ones(m, device=dev)
            if scale:
                a = ((w * (CP0.conj() * xs).real).sum(1) / (w * CP0.abs() ** 2).sum(1).clamp_min(1e-30)).clamp(0.2, 5.0)
            r = xs - a[:, None] * CP0
            Wb = (a[:, None, None] * ctf[:, None]) * Pm[:, 1:]
            Wr, Wi = Wb.real * w, Wb.imag * w
            Mt = Wr @ Wb.real.transpose(1, 2) + Wi @ Wb.imag.transpose(1, 2)
            bv = Wr @ r.real[:, :, None] + Wi @ r.imag[:, :, None]
            Sig = torch.linalg.inv(torch.eye(K, device=dev) + Mt)
            Ez = (Sig @ bv)[:, :, 0]
            r = r - (Ez[:, :, None] * Wb).sum(1)
            res_pow.index_add_(0, shb, (r.abs() ** 2).sum(0))
            res_cnt.index_add_(0, shb, torch.full_like(shb, m, dtype=torch.float32))
            Z[i:i + nb] = Ez.cpu()
            Zv[i:i + nb] = torch.diagonal(Sig, dim1=1, dim2=2).cpu()
            S[i:i + nb] = a.cpu()
            del Pm, CP0, Wb, Wr, Wi, Mt, bv, Sig, r, xs, ctf
        sigma2 = torch.where(res_cnt > 0, res_pow / res_cnt.clamp_min(1), torch.zeros_like(res_pow))
        sig2b = sigma2.clamp_min(1e-30)[shb]
        log(f"[modes] posterior pass {ps + 1}/{passes}: {n:,} particles, box {b}, {P} frequencies "
            f"({since(t0):.0f}s)")
    release_cache()
    return dict(z=Z.numpy(), z_var=Zv.numpy(), scale=S.numpy(), sigma2=sigma2.cpu().numpy(), b=b)


def _free(dev) -> float:
    from .abinitio import _free as f
    return f(dev)


def compare_bases(B1: torch.Tensor, B2: torch.Tensor) -> dict:
    """Two solves' unit-norm bases (K, b^3): per component of B1 the |cc| with its match in B2 (Hungarian on |cc|),
    and the overlap of the two K-dimensional subspaces (mean squared cosine of the principal angles: 1 identical, ~K /
    (number of voxels) for unrelated noise)."""
    from scipy.optimize import linear_sum_assignment
    K = len(B1)
    U1 = B1.reshape(K, -1)
    U2 = B2.reshape(K, -1).to(U1.device)
    U1 = U1 / U1.norm(dim=1, keepdim=True).clamp_min(1e-30)
    U2 = U2 / U2.norm(dim=1, keepdim=True).clamp_min(1e-30)
    cc = (U1 @ U2.T).abs().cpu().numpy()
    r, c = linear_sum_assignment(-cc)
    match = np.zeros(K)
    match[r] = cc[r, c]
    Q1, _ = gpu.qr(U1.T)
    Q2, _ = gpu.qr(U2.T)
    s = torch.linalg.svdvals(Q1.T @ Q2)
    return dict(cc=[round(float(v), 4) for v in match], subspace_overlap=round(float((s ** 2).mean()), 4))


# ------------------------------------------------------------------------------------------------- clustering
def gmm(X: np.ndarray, n_clusters: int, seed: int = 0, n_init: int = 5, n_iter: int = 200) -> dict:
    """Gaussian mixture (full covariances) by EM from k-means++ starts; the best of n_init by log-likelihood. Clusters
    are numbered by their mean along the first coordinate. Returns labels (n,), probs (n, C), means, covs, weights,
    loglik, bic."""
    X = np.asarray(X, np.float64)
    n, d = X.shape
    Cn = int(n_clusters)
    rng = np.random.default_rng(seed)
    best = None
    reg = 1e-6 * np.var(X, 0).mean() + 1e-12
    for _ in range(n_init):
        cen = [X[rng.integers(n)]]
        for _ in range(1, Cn):
            d2 = np.min([((X - c) ** 2).sum(1) for c in cen], 0)
            cen.append(X[rng.choice(n, p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(n)])
        mu = np.array(cen)
        cov = np.array([np.cov(X.T).reshape(d, d) + reg * np.eye(d) for _ in range(Cn)])
        pi = np.full(Cn, 1.0 / Cn)
        ll_old = -np.inf
        for _ in range(n_iter):
            lp = np.empty((n, Cn))
            for c in range(Cn):
                L = np.linalg.cholesky(cov[c])
                y = np.linalg.solve(L, (X - mu[c]).T)
                lp[:, c] = np.log(pi[c] + 1e-300) - 0.5 * (y ** 2).sum(0) - np.log(np.diag(L)).sum() \
                    - 0.5 * d * math.log(2 * math.pi)
            mx = lp.max(1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(lp - mx).sum(1))
            R = np.exp(lp - lse[:, None])
            ll = float(lse.sum())
            Nk = R.sum(0) + 1e-12
            pi = Nk / n
            mu = (R.T @ X) / Nk[:, None]
            for c in range(Cn):
                Y = X - mu[c]
                cov[c] = (R[:, c, None] * Y).T @ Y / Nk[c] + reg * np.eye(d)
            if ll - ll_old < 1e-7 * abs(ll):
                break
            ll_old = ll
        if best is None or ll > best["loglik"]:
            best = dict(probs=R, means=mu.copy(), covs=cov.copy(), weights=pi.copy(), loglik=ll)
    o = np.argsort(best["means"][:, 0])
    best = dict(probs=best["probs"][:, o], means=best["means"][o], covs=best["covs"][o], weights=best["weights"][o],
                loglik=best["loglik"])
    best["labels"] = best["probs"].argmax(1)
    n_par = Cn * (d + d * (d + 1) / 2) + Cn - 1
    best["bic"] = float(-2 * best["loglik"] + n_par * math.log(n))
    return best


def no_maps_warning(pops, kind: str) -> str:
    """The warning of a ModeMaps bins / clusters run that reconstructed no map: groups under 20 particles, or groups
    large enough whose particles are all in one half set (reconstruct_groups skips both)."""
    word = "bin" if kind == "bins" else "group"
    big = sum(1 for p_ in pops if p_ >= 20)
    if not big:
        return f"no {word} had 20 particles: no maps were reconstructed (fewer groups, or more particles)"
    return (f"no maps were reconstructed: {big} {word}{'s' if big != 1 else ''} of 20 or more particles "
            f"{'hold' if big != 1 else 'holds'} particles of one half set only (a gold-standard map needs both)"
            + (f"; the others had fewer than 20 particles" if big < len(pops) else ""))


def clusters_refusal(n: int, s, name: str) -> None:
    """ModeMaps clusters of fewer particles than clusters (at least 2) are refused with the count: one particle's sample
    covariance is NaN (Cholesky failed, or NaN probabilities on tilt stacks)."""
    if n < max(2, int(s.n_clusters)):
        raise ValueError(f"{n:,} particle{'s' if n != 1 else ''} with coordinates in {name}: {s.n_clusters} clusters "
                         f"need at least {max(2, int(s.n_clusters))} (fewer clusters, or kind series)")


def quantile_bins(v: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Bins of equal numbers of particles along a coordinate: (labels 0..n_bins-1, edges). Coordinates tied at a
    quantile (an inner edge equal to a value several particles share; edges that coincide are such a case) put every
    tied particle into the bin above the edge; then the bins are cut by rank instead (the order along the coordinate,
    ties in row order): equal counts. Without such a tie the bins are the quantile bins."""
    v = np.asarray(v)
    edges = np.quantile(v, np.linspace(0, 1, n_bins + 1))
    lab = np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, n_bins - 1)
    vals, cnt = np.unique(v, return_counts=True)
    if len(v) and np.isin(edges[1:-1], vals[cnt > 1]).any():    # (fewer particles than bins too: counts 1 or 0)
        lab = np.empty(len(v), np.int64)
        lab[np.argsort(v, kind="stable")] = (np.arange(len(v)) * n_bins) // len(v)
    return lab, edges


# ----------------------------------------------------------------------------------------------- reconstruction
MIN_GROUP = 20                      # particles a group needs for reconstruct_groups (from both half sets)


def group_skip(n_half) -> str | None:
    """Why reconstruct_groups makes no map of a group with n_half = (particles in half set 1, in half set 2); None: it
    makes one. The fallback maps' warnings (StatePathway, Manifold3D) say this reason."""
    n = int(n_half[0]) + int(n_half[1])
    if n < MIN_GROUP:
        return f"{n:,} particle{'s' if n != 1 else ''}, fewer than {MIN_GROUP}"
    if min(int(n_half[0]), int(n_half[1])) == 0:
        return f"{n:,} particles, all in half set {2 if int(n_half[0]) == 0 else 1} (a gold-standard map needs both)"
    return None


def group_halves(labels, half, k: int) -> list:
    """(particles of group k in half set 1, in half set 2); half 0 / 1 per particle."""
    h = np.asarray(half)[np.asarray(labels) == k]
    return [int((h == 0).sum()), int((h == 1).sum())]


def reconstruct_groups(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, labels: np.ndarray, n_groups: int,
                       half: np.ndarray, sym: str = "C1", box: int | None = None, log=print,
                       res_cap_a: float = 0.0) -> list[dict]:
    """Gold-standard reconstruction of each group of particles (labels 0..n_groups-1, -1 none) at fixed poses, one
    group at a time (two half volumes in memory): per group the FSC-weighted map, half maps, solvent mask (from the
    map), corrected masked FSC and resolution. res_cap_a > 0: nothing finer than it is inserted, and the FSC curves end
    there (shells past it hold no data: a mask's leakage there is not a measurement) - the maps of a job whose particles
    were loaded finer for another step (StatePathway's posterior pass, Manifold3D's model band) stop where it was asked;
    a box alone could not (working_box rounds it up: a 20 A cap on a 240 A box reached 16 A)."""
    from . import abinitio as ab
    dev, box_a = clf.dev, clf.box_a
    b = int(box or clf.bmax)
    apix = box_a / b
    fy, fx = freqs(b, dev)
    ph = TWO_PI / box_a
    ops = ab.symmetry_ops(sym).to(dev)
    pad = ab.auto_pad(b, 1, dev)
    gc = True                                   # gridding-corrected (Volume: reconstruction error 7.7 -> 3.1 %)
    bp = int(max(64, min(2048, 2e8 // (b * (b // 2 + 1) * 8))))
    sph = ab.sphere_mask(b, ab.mask_diameter(clf) / 2 / apix, 3.0, dev)
    labels = np.asarray(labels)
    half = torch.as_tensor(np.asarray(half)).long()
    out = []
    t0 = time.time()
    hn = half.numpy()
    kcap = min(b / 2 - 1, box_a / res_cap_a) if res_cap_a and res_cap_a > 0 else b / 2 - 1
    for k in range(n_groups):
        sel = np.flatnonzero(labels == k)
        nh = [int((hn[sel] == h).sum()) for h in (0, 1)]
        why = group_skip(nh)    # (one half map would be zeros: no FSC, no FSC-weighted map - as tomo_modes' groups)
        if why is not None:
            if len(sel) >= MIN_GROUP:
                log(f"[modes] group {k + 1}/{n_groups}: {why}: not reconstructed")
            out.append(None)
            continue
        vols = [ab.Volume(b, dev, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)]
        ops_i = None if ops is not None and len(ops) > 1 and pad >= 2 and ab.SYM_RESAMPLE else ops
        for v in vols:
            v.clear()
        for i in range(0, len(sel), bp):
            s = torch.as_tensor(sel[i:i + bp])
            j = idx[s]
            x = clf._fetch(j, dev, b)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
            tt = t[s].to(dev).float()
            xs = x * torch.exp(1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
            hh = half[s].to(dev)
            AA = A[s].to(dev).float()
            for h in (0, 1):
                m = hh == h
                if m.any():
                    vols[h].insert((xs * ctf)[m], (ctf * ctf)[m], AA[m], kmax=kcap, ops=ops_i)
        for v in vols:
            if ops_i is None:
                v.symmetrize(ops)       # once, instead of inserting every image |S| times (refine_particles' way)
            ab._regularise_solve(v, 0.02)
            v.free_acc()
        h1, h2 = vols[0].real(), vols[1].real()
        env_ = ab.envelope_diameter((h1 + h2) * 0.5, apix, ab.mask_diameter(clf))
        if env_ > ab.mask_diameter(clf) + 2 * apix:  # a group reaching past the sphere: it grows (later groups too)
            clf.envelope_a = env_
            sph = ab.sphere_mask(b, env_ / 2 / apix, 3.0, dev)
            log(f"[modes] group {k + 1}: the density reaches {env_:.0f} A across: the sphere is {env_:.0f} A")
        f_sph = _capped(ab.fsc_maps(h1 * sph, h2 * sph), kcap, b)
        avg = ab.Volume(b, dev, pad=pad, ft=0.5 * (vols[0].ft + vols[1].ft), pre=False, grid_correct=gc)
        avg.filter_shells(torch.sqrt((2 * f_sph / (1 + f_sph)).clamp(0, 1).nan_to_num(0)))
        vmap = (avg.real() * sph).nan_to_num(0)
        del avg, vols
        smask = ab.solvent_mask(vmap, apix)
        f_c = _capped(ab.corrected_masked_fsc(h1, h2, smask), kcap, b)
        res = ab.resolution_from_fsc(f_c, box_a)
        out.append(dict(map=vmap, h1=h1, h2=h2, mask=smask, fsc=f_c, fsc_unmasked=_capped(ab.fsc_maps(h1, h2), kcap, b),
                        fsc_sphere=f_sph, resolution_a=res, particles=int(len(sel))))
        log(f"[modes] group {k + 1}/{n_groups}: {len(sel):,} particles, {res:.2f} A ({since(t0):.1f}s)")
        release_cache()
    return out


def _capped(f: torch.Tensor, kcap: float, b: int) -> torch.Tensor:
    """An FSC curve (one value per shell) set to 0 past shell kcap, where reconstruct_groups inserted nothing; the
    curve as it is without a cap (kcap = b / 2 - 1)."""
    if kcap >= b / 2 - 1:
        return f
    f = f.clone()
    f[int(math.floor(kcap)) + 1:] = 0
    return f


# ---------------------------------------------------------------------------------------------- reproducibility
REPRODUCIBLE = 0.5      # half-set |cc| of a mode from which it counts as reproducible (noise: |cc| ~ 0-0.4 here)
# sd / |mean| of modes that did not reproduce on real data: our D2 set, 38k particles at 8 A (C1 14.5-16 %, D2 11-15 %);
# a reference line in the figures, not a law (synthetic noise-only particles, 3000 at SNR ~0.4 and 12 A: ~4 %)
NOISE_FLOOR = 0.15


def half_reproducibility(B: torch.Tensor, H1: torch.Tensor, H2: torch.Tensor, box_a: float,
                         thr: float = REPRODUCIBLE) -> dict:
    """Per mode of the full solve B (K, b^3): its match in each half's modes (Hungarian on |cc|, sign aligned to B),
    the |cc| of the two matched half modes, their correlation per Fourier shell and the resolution where it first
    falls below thr (maputil.resolution_from_fsc, as every FSC resolution; None: below thr at the first shell); plus
    the overlap of the halves' subspaces."""
    from scipy.optimize import linear_sum_assignment
    from .abinitio import fsc_maps
    K = len(B)
    U = B.reshape(K, -1)
    U = U / U.norm(dim=1, keepdim=True).clamp_min(1e-30)

    def matched(H):
        V = H.reshape(K, -1).to(U.device)
        V = V / V.norm(dim=1, keepdim=True).clamp_min(1e-30)
        cc = (U @ V.T).cpu().numpy()
        r, c = linear_sum_assignment(-np.abs(cc))
        o = np.empty(K, int)
        o[r] = c
        return [H[o[k]].to(U.device) * float(np.sign(cc[k, o[k]]) or 1.0) for k in range(K)]

    m1, m2 = matched(H1), matched(H2)
    cc, curves, res = [], [], []
    for k in range(K):
        a, c = m1[k], m2[k]
        cc.append(round(abs(float((a * c).sum() / (a.norm() * c.norm()).clamp_min(1e-30))), 4))
        f = fsc_maps(a, c).cpu().numpy()
        curves.append([round(float(x), 4) for x in f])
        res.append(round(resolution_from_fsc(f, box_a, thr), 2) if len(f) > 1 and f[1] >= thr else None)
    return dict(cc=cc, shell_cc=curves, res_a=res, subspace_overlap=compare_bases(H1, H2)["subspace_overlap"])


def display_res(half_cc, half_res_a, filter_res_a: float) -> list:
    """Per mode, the resolution it is shown at: where its halves agree for a reproducible mode (never finer than the
    filter), else the filter resolution (a mode of noise is not smoothed into something that looks like a motion)."""
    out = []
    for k in range(len(half_res_a or [])):
        r = half_res_a[k]
        ok = half_cc is not None and half_cc[k] >= REPRODUCIBLE and r
        out.append(round(max(float(r), filter_res_a), 2) if ok else float(filter_res_a))
    return out


def lowpass_modes(basis: np.ndarray, apix: float, res_a, filter_res_a: float) -> np.ndarray:
    """The modes low-passed for display to res_a (per mode; the filter resolution: unchanged)."""
    from .masking import _lowpass
    out = np.array(basis, np.float32, copy=True)
    for k in range(len(out)):
        r = res_a[k] if res_a and k < len(res_a) else filter_res_a
        if r and r > filter_res_a * 1.01:
            out[k] = _lowpass(torch.as_tensor(out[k]), apix, float(r)).numpy()
    return out


def voxel_variance(project, job) -> tuple[np.ndarray, float, dict]:
    """The variance the reproducible modes of a finished Modes3D job give each voxel: sum_k sd_k^2 u_k(x)^2 (u_k the
    unit-norm mode_kk.mrc, sd_k the model sd of its coordinate) - where the density changes most between particles
    (MaskCreate's variable / core masks). Modes with half-set |cc| >= REPRODUCIBLE count; a job without the half check
    uses every mode and says so. Returns (variance (b^3), pixel size, dict(modes, note)). Raises ValueError when no
    mode reproduces."""
    j = project.job(job)
    if j.type != "Modes3D":
        raise ValueError(f"{j.name} is a {j.type} job: the variability comes from a Modes3D job")
    if j.status != "finished":
        raise ValueError(f"{j.name} has not finished: its modes are not there yet")
    modes_ = project.summary_of(j).get("modes") or []
    checked = [m for m in modes_ if m.get("half_cc") is not None]
    if checked:
        used = [m for m in checked if abs(float(m["half_cc"])) >= REPRODUCIBLE]
        note = ""
        if not used:
            raise ValueError(f"no mode of {j.name} reproduces between the half sets (|cc| >= {REPRODUCIBLE}): its "
                             f"variance would be noise. Leave the variability input empty to use the local resolution")
    else:
        used, note = list(modes_), f"{j.name} was run without the half-set check: every mode used, none tested"
    var, apix = None, None
    for m in used:
        p = j.find(f"mode_{int(m['mode']):02d}.mrc")
        if p is None:
            raise ValueError(f"{j.name}: mode_{int(m['mode']):02d}.mrc is missing")
        u, apix = read_mrc(p)
        u = np.asarray(u, np.float64)
        add = float(m.get("sd") or 0.0) ** 2 * u * u
        var = add if var is None else var + add
    return var.astype(np.float32), float(apix), dict(modes=[int(m["mode"]) for m in used], note=note)


def status(cc) -> str:
    """The plain reproducibility tag of a mode."""
    if cc is None or cc != cc:
        return "not checked"
    return "reproducible" if cc >= REPRODUCIBLE else "not reproducible (noise)"


# ------------------------------------------------------------------------------------------------------- outputs
def series(mean: np.ndarray, basis: np.ndarray, sd: np.ndarray, k: int, n_frames: int = 20, rng: float = 2.0):
    """Frames of mean + alpha sd_k u_k, alpha from -rng to +rng (prior standard deviations of the coordinate)."""
    al = np.linspace(-rng, rng, n_frames)
    return [(float(a), mean + a * float(sd[k]) * basis[k]) for a in al]


def surface_level(v: np.ndarray, mask: np.ndarray | None = None) -> float:
    """A contour level for a map: the value enclosing about half of the mask's volume (or 5 % of the box)."""
    n = int(0.5 * mask.sum()) if mask is not None and mask.sum() > 0 else int(0.05 * v.size)
    return float(np.sort(v.ravel())[::-1][max(0, min(v.size - 1, n))])


def write_cxc(path: str, frames: list[str], level: float):
    """A ChimeraX script that opens the frames as a volume series and plays it back and forth. The frames are named
    relative to the script's folder (ChimeraX opens a script's files from there): a script in the job folder whose
    frames sit in maps/ or frames/ named them by their bare file names, which ChimeraX did not find."""
    here = os.path.dirname(os.path.abspath(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write("# ChimeraX: open this file (it plays the frames as a volume series)\n")
        f.write("open " + " ".join(os.path.relpath(os.path.abspath(p), here).replace(os.sep, "/") for p in frames)
                + " vseries true\n")
        f.write(f"volume #1 level {level:.6g} style surface\n")
        f.write("vseries play #1 loop true direction oscillate\n")


def write_series(out, mean, basis, sd, mask, apix, prefix: str, n_frames: int = 20, rng: float = 2.0,
                 modes=None, write_mrc=None) -> list[dict]:
    """Per mode (1-based numbers), the series mean + alpha sd u (float16 MRC frames, out(name) gives each path) and a
    .cxc to play it. Returns [{mode, frames: [...], cxc}]."""
    write_mrc = write_mrc or maputil_write_mrc
    res = []
    lvl = surface_level(mean, None if mask is None else mask)
    for k in (modes or range(1, len(basis) + 1)):
        names = []
        for f, (al, v) in enumerate(series(mean, basis, sd, k - 1, n_frames, rng)):
            p = out(f"{prefix}mode{k}_f{f:02d}.mrc")
            write_mrc(p, v, apix, "float16")
            names.append(p)
        cxc = os.path.join(os.path.dirname(names[0]), os.path.basename(names[0]).rsplit("_f00.mrc", 1)[0] + ".cxc")
        write_cxc(cxc, names, lvl)
        res.append(dict(mode=k, frames=names, cxc=cxc))
    return res


# ------------------------------------------------------------------------------------------------ figure helpers
AXIS_NAME = "zyx"        # maps are (z, y, x) arrays: a view along axis 0 looks down z


def view_axis(vols) -> int:
    """The axis along which the projections of these maps (a mode, or differences) have the most power."""
    vols = [np.asarray(v, np.float64) for v in (vols if isinstance(vols, (list, tuple)) else [vols])]
    return int(np.argmax([sum(float((v.sum(ax) ** 2).sum()) for v in vols) for ax in range(3)]))


def surface_view(v: np.ndarray, level: float, ax: int) -> np.ndarray:
    """The iso-surface of v at level seen along axis ax (viewer at index 0), shaded by its normal (light from the
    upper left) and dimmed with depth: values 0-1, NaN where a ray misses the surface. A shaded depth map, so the
    shape at a contour level reads without a 3D renderer."""
    from scipy import ndimage
    m = np.moveaxis(np.asarray(v, np.float32), ax, 0)
    above = m > level
    hit = above.any(0)
    if not hit.any():
        return np.full(m.shape[1:], np.nan)
    i = above.argmax(0)
    vi = np.take_along_axis(m, i[None], 0)[0]
    vp = np.take_along_axis(m, np.maximum(i - 1, 0)[None], 0)[0]
    depth = np.where(i > 0, i - 1 + (level - vp) / np.maximum(vi - vp, 1e-12), 0.0)
    far = float(depth[hit].max()) + 3.0
    d = ndimage.gaussian_filter(np.where(hit, depth, far), 0.7)
    gy, gx = np.gradient(d)
    nrm = np.stack([gx, gy, np.ones_like(d)])
    nrm /= np.sqrt((nrm ** 2).sum(0))
    light = np.array([-0.45, 0.55, 0.70])
    light /= np.linalg.norm(light)
    shade = np.clip((nrm * light[:, None, None]).sum(0), 0, 1)
    lo, hi = float(depth[hit].min()), float(depth[hit].max())
    cue = 1 - 0.35 * (depth - lo) / max(hi - lo, 1e-6)
    return np.where(hit, (0.22 + 0.78 * shade) * cue, np.nan)


def crop_views(mean: np.ndarray, *vols, mask: np.ndarray | None = None, margin: float = 0.06):
    """The maps cut to a cube about the box centre that holds the mask (> 0.5; without one the mean's top 10 % of
    voxels) plus a margin: the particle fills the panels instead of a third of them. Returns (mean, *vols, mask)."""
    b = mean.shape[0]
    sel = (mask > 0.5) if mask is not None and mask.shape == mean.shape else mean > float(np.quantile(mean, 0.9))
    idx = np.argwhere(sel)
    half = int(np.abs(idx - b // 2).max() + max(2, margin * b)) if len(idx) else b
    if half >= b // 2:
        return (mean, *vols, mask)
    sl = (slice(b // 2 - half, b // 2 + half + 1),) * 3
    cut = lambda v: None if v is None else (v[(slice(None),) + sl] if v.ndim == 4 else v[sl])  # noqa: E731
    return (mean[sl], *[cut(v) for v in vols], cut(mask))


def _silhouette(v: np.ndarray, level: float, ax: int) -> np.ndarray:
    """Outline of a map seen along ax: its projection above 15 % of its peak (what the projection panels show; the
    surface level of a generous mask gave outlines well outside the particle)."""
    p = np.asarray(v, np.float64).sum(ax)
    return (p > 0.15 * max(float(p.max()), 1e-30)).astype(np.float32)


def _outline(a, sil, color, lw=0.7, alpha=1.0):
    if sil.max() > 0 and sil.min() < 1:
        a.contour(sil, levels=[0.5], colors=[color], linewidths=lw, alpha=alpha, origin="lower")


def _surface_cmap():
    from .plotstyle import GRAY
    return GRAY.with_extremes(bad=(0, 0, 0, 0))


def _mode_label(k: int, sd_rel: float, cc, res_a=None):
    """Row label of a mode, its reproducibility tag and the tag's colour."""
    from .plotstyle import STATUS, T
    st = status(cc)
    lines = [f"mode {k}", f"sd {sd_rel * 100:.1f} % of |mean|"]
    lines.append(f"halves |cc| {cc:.2f}" if cc is not None and cc == cc else "halves not compared")
    if res_a:
        lines.append(f"shown to {res_a:.0f} Å")
    col = STATUS["good"] if st == "reproducible" else STATUS["serious"] if st.startswith("not repro") else T.ink2
    return "\n".join(lines), st, col


# ------------------------------------------------------------------------------------------------------- figures
def components_figure(path: str, mean: np.ndarray, basis: np.ndarray, sd: np.ndarray, sd_rel: list, half_cc,
                      title_: str, rng: float = 2.0, mask: np.ndarray | None = None, shown_res=None, numbers=None):
    """What moves: per mode (basis already low-passed for display) one row - projections of mean -/+ rng sd along the
    mode's strongest axis at matched contrast, their difference (diverging, symmetric) over the mean's outline, and
    where the mode lives (max projection of |mode| over the mean's silhouette)."""
    from .plotstyle import themed
    themed(_draw_components)(path, mean, basis, sd, sd_rel, half_cc, title_, rng, mask, shown_res, numbers)


def _draw_components(path, mean, basis, sd, sd_rel, half_cc, title_, rng, mask, shown_res, numbers):
    from .plotstyle import GRAY, T, image_axes, plt, title
    mean, basis, mask = crop_views(mean, basis, mask=mask)
    K = len(basis)
    numbers = numbers or list(range(1, K + 1))
    RH = 2.05
    H = RH * K + 0.95
    fig, axs = plt.subplots(K, 4, figsize=(10.5, H), squeeze=False)
    fig.subplots_adjust(left=0.2, right=0.99, top=1 - 0.95 / H, bottom=0.02, wspace=0.05, hspace=0.12)
    lvl = surface_level(mean, mask)
    for k in range(K):
        u = basis[k]
        ax = view_axis(u)
        pm = mean.sum(ax)
        lo = (mean - rng * sd[k] * u).sum(ax)
        hi = (mean + rng * sd[k] * u).sum(ax)
        vmin, vmax = np.percentile(np.concatenate([lo, hi]), [1, 99.7])
        sil = _silhouette(mean, lvl, ax)
        for j, im in enumerate((lo, hi)):
            axs[k, j].imshow(im, cmap=GRAY, vmin=vmin, vmax=vmax, origin="lower")
        d = hi - lo
        L = float(np.percentile(np.abs(d), 99.8)) or 1.0
        a = axs[k, 2]
        a.imshow(d, cmap=T.diverging_cmap, vmin=-L, vmax=L, origin="lower")
        _outline(a, sil, T.ink3, 0.6, 0.9)
        a.text(0.03, 0.03, f"peak change {L / max(float(np.abs(pm).max()), 1e-30) * 100:.1f} %\nof the mean's peak",
               transform=a.transAxes, fontsize=7, color=T.ink2, va="bottom")
        w = np.abs(u).max(ax)
        a = axs[k, 3]
        a.imshow(w, cmap=T.density, vmin=0, vmax=float(np.percentile(w, 99.8)) or 1.0, origin="lower")
        _outline(a, sil, T.ink2, 0.7, 0.9)
        for j in range(4):
            image_axes(axs[k, j])
        axs[k, 0].text(0.03, 0.97, f"view along {AXIS_NAME[ax]}", transform=axs[k, 0].transAxes, fontsize=7,
                       color=T.ink3, va="top")
        txt, st, col = _mode_label(numbers[k], sd_rel[k], None if half_cc is None else half_cc[k],
                                   None if shown_res is None else shown_res[k])
        y = 1 - (0.95 + RH * k + RH / 2) / H
        fig.text(0.012, y + 0.15 / H, txt, fontsize=8.5, color=T.ink, va="center", linespacing=1.35)
        fig.text(0.012, y - 0.6 / H, st, fontsize=8.5, color=col, va="center", fontweight="bold")
    heads = [f"mean − {rng:g} sd", f"mean + {rng:g} sd", "difference (+ minus −)\nred gained · blue lost",
             "where it changes\nmax |mode| (line: the mean)"]
    for j in range(4):
        axs[0, j].set_title(heads[j], fontsize=8, color=T.ink3, fontweight="normal", loc="center")
    title(fig, "What moves", title_)
    fig.savefig(path)
    plt.close(fig)


def frames_figure(path: str, mean: np.ndarray, basis: np.ndarray, sd: np.ndarray, sd_rel: list, half_cc,
                  title_: str, rng: float = 2.0, mask: np.ndarray | None = None, numbers=None, shown_res=None):
    """Per mode two rows of five frames at -rng, -rng/2, 0, +rng/2, +rng sd, the same view: the surface at the mean's
    contour level (the mean's outline drawn on every frame) and the frame minus the mean in projection (diverging,
    limits shared along the row), so the motion reads left to right."""
    from .plotstyle import themed
    themed(_draw_frames)(path, mean, basis, sd, sd_rel, half_cc, title_, rng, mask, numbers, shown_res)


def _draw_frames(path, mean, basis, sd, sd_rel, half_cc, title_, rng, mask, numbers, shown_res):
    from .plotstyle import T, image_axes, plt, title
    mean, basis, mask = crop_views(mean, basis, mask=mask)
    K = len(basis)
    numbers = numbers or list(range(1, K + 1))
    al = np.linspace(-rng, rng, 5)
    RH = 3.9
    H = RH * K + 0.95
    fig, axs = plt.subplots(2 * K, 5, figsize=(10.5, H), squeeze=False)
    fig.subplots_adjust(left=0.2, right=0.99, top=1 - 0.95 / H, bottom=0.02, wspace=0.04, hspace=0.12)
    lvl = surface_level(mean, mask)
    cm = _surface_cmap()
    for k in range(K):
        u = basis[k]
        ax = view_axis(u)
        sil = _silhouette(mean, lvl, ax)
        ssil = np.isfinite(surface_view(mean, lvl, ax)).astype(np.float32)
        frames = [mean + a * sd[k] * u for a in al]
        diffs = [(f - mean).sum(ax) for f in frames]
        L = max(float(np.percentile(np.abs(np.stack(diffs)), 99.8)), 1e-30)
        for j, (a_, f, d) in enumerate(zip(al, frames, diffs)):
            s_ = axs[2 * k, j]
            s_.imshow(surface_view(f, lvl, ax), cmap=cm, vmin=0, vmax=1, origin="lower")
            _outline(s_, ssil, T.series[1], 0.8)
            s_.set_title(("mean" if abs(a_) < 1e-9 else f"{a_:+g} sd"), fontsize=8, color=T.ink3,
                         fontweight="normal", loc="center")
            d_ = axs[2 * k + 1, j]
            d_.imshow(d, cmap=T.diverging_cmap, vmin=-L, vmax=L, origin="lower")
            _outline(d_, sil, T.ink3, 0.6, 0.9)
            image_axes(s_)
            image_axes(d_)
        axs[2 * k, 0].text(0.03, 0.97, f"surface, view along {AXIS_NAME[ax]}", transform=axs[2 * k, 0].transAxes,
                           fontsize=7, color=T.ink3, va="top")
        axs[2 * k + 1, 0].text(0.03, 0.97, "frame − mean (projection)", transform=axs[2 * k + 1, 0].transAxes,
                               fontsize=7, color=T.ink3, va="top")
        txt, st, col = _mode_label(numbers[k], sd_rel[k], None if half_cc is None else half_cc[k],
                                   None if shown_res is None else shown_res[k])
        y = 1 - (0.95 + RH * k + RH / 2) / H
        fig.text(0.012, y + 0.2 / H, txt, fontsize=8.5, color=T.ink, va="center", linespacing=1.35)
        fig.text(0.012, y - 0.55 / H, st, fontsize=8.5, color=col, va="center", fontweight="bold")
        fig.text(0.012, y - 0.85 / H, "orange line: the mean's surface", fontsize=7, color=T.ink3, va="center")
    title(fig, "Frames along each mode", title_)
    fig.savefig(path)
    plt.close(fig)


def density_share(u: np.ndarray, mean: np.ndarray, level: float, apix: float, near_a: float = 3.0) -> float:
    """Share of a mode's power (sum u^2) on the particle: inside the mean's surface at level, grown by near_a. The
    rest sits in solvent or at the mask's edge - artefacts rather than a change of the particle."""
    from scipy import ndimage
    on = ndimage.binary_dilation(np.asarray(mean) > level, iterations=max(1, int(round(near_a / apix))))
    p = np.asarray(u, np.float64) ** 2
    return float(p[on].sum() / max(p.sum(), 1e-300))


def projections_figure(path: str, mean: np.ndarray, basis: np.ndarray, sd: np.ndarray, sd_rel: list, half_cc,
                       title_: str, apix: float, rng: float = 2.0, mask: np.ndarray | None = None, numbers=None,
                       shown_res=None):
    """Where the differences are: per mode one row of the projected difference (mean + rng sd) - (mean - rng sd)
    along z, y and x, one diverging scale shared by all modes (amplitudes compare across rows), the mean's outline in
    each panel and the share of the mode's power on the particle (vs solvent / mask edge); last row the mean's
    projections for orientation."""
    from .plotstyle import themed
    themed(_draw_projections)(path, mean, basis, sd, sd_rel, half_cc, title_, apix, rng, mask, numbers, shown_res)


def _draw_projections(path, mean, basis, sd, sd_rel, half_cc, title_, apix, rng, mask, numbers, shown_res):
    from .plotstyle import GRAY, T, image_axes, plt, title
    share = [density_share(basis[k], mean, surface_level(mean, mask), apix) for k in range(len(basis))]
    mean, basis, mask = crop_views(mean, basis, mask=mask)
    K = len(basis)
    numbers = numbers or list(range(1, K + 1))
    lvl = surface_level(mean, mask)
    diffs = [[2 * rng * float(sd[k]) * basis[k].sum(ax) for ax in range(3)] for k in range(K)]
    L = max(float(np.percentile(np.abs(np.stack([d for row in diffs for d in row])), 99.8)), 1e-30)
    peak = max(float(np.abs(mean.sum(ax)).max()) for ax in range(3))
    sils = [_silhouette(mean, lvl, ax) for ax in range(3)]
    RH = 2.15
    H = RH * (K + 1) + 1.15
    fig, axs = plt.subplots(K + 1, 4, figsize=(10.5, H), squeeze=False,
                            gridspec_kw=dict(width_ratios=[1, 1, 1, 0.55]))
    fig.subplots_adjust(left=0.2, right=0.99, top=1 - 1.15 / H, bottom=0.02, wspace=0.06, hspace=0.12)
    for k in range(K):
        for ax in range(3):
            a = axs[k, ax]
            a.imshow(diffs[k][ax], cmap=T.diverging_cmap, vmin=-L, vmax=L, origin="lower")
            _outline(a, sils[ax], T.ink3, 0.6, 0.9)
            image_axes(a)
        b_ = axs[k, 3]
        b_.barh([1, 0], [share[k] * 100, (1 - share[k]) * 100], color=[T.series[0], T.ink3], height=0.6)
        for yy, val in ((1, share[k]), (0, 1 - share[k])):
            b_.text(min(val * 100 + 3, 70), yy, f"{val * 100:.0f} %", va="center", fontsize=7.5, color=T.ink2)
        b_.set_yticks([1, 0], ["on the\nparticle", "solvent /\nmask edge"], fontsize=7.5)
        b_.set_xlim(0, 100)
        b_.set_ylim(-0.6, 1.6)
        b_.tick_params(axis="x", labelsize=7)
        b_.spines["left"].set_visible(False)
        txt, st, col = _mode_label(numbers[k], sd_rel[k], None if half_cc is None else half_cc[k],
                                   None if shown_res is None else shown_res[k])
        y = 1 - (1.15 + RH * k + RH / 2) / H
        fig.text(0.012, y + 0.15 / H, txt, fontsize=8.5, color=T.ink, va="center", linespacing=1.35)
        fig.text(0.012, y - 0.62 / H, st, fontsize=8.5, color=col, va="center", fontweight="bold")
    for ax in range(3):
        a = axs[K, ax]
        a.imshow(mean.sum(ax), cmap=GRAY, origin="lower")
        image_axes(a)
    axs[K, 3].set_visible(False)
    fig.text(0.012, 1 - (1.15 + RH * K + RH / 2) / H, "the mean\n(orientation)", fontsize=8.5, color=T.ink,
             va="center")
    for ax in range(3):
        axs[0, ax].set_title(f"along {AXIS_NAME[ax]}", fontsize=8.5, color=T.ink3, fontweight="normal", loc="center")
    axs[0, 3].set_title("power of the mode", fontsize=8.5, color=T.ink3, fontweight="normal", loc="center")
    title(fig, "Where the modes change the map", title_)
    fig.text(0.012, 1 - 0.58 / H, f"(+{rng:g} sd) − (−{rng:g} sd) in projection, one scale for all modes "
             f"(±{L / peak * 100:.1f} % of the mean's peak projection); red gained · blue lost", fontsize=9,
             color=T.ink2, va="top")
    fig.savefig(path)
    plt.close(fig)


def write_gif(path: str, mean: np.ndarray, u: np.ndarray, sd: float, caption: str, rng: float = 2.0,
              n: int = 7, size: int = 224, mask: np.ndarray | None = None) -> str:
    """An animated GIF along one mode (mean + z sd u, z from -rng to +rng and back, 2n - 2 frames): the projections
    along z, y and x side by side at contrast fixed over the frames, and below them each frame minus the mean
    (diverging, one limit for all views and frames); a caption line on top. A fixed palette (128 greys, 126 steps of
    the diverging map, the background): no quantisation banding, ~1 MB. Dark theme colours (the page's default)."""
    ims = _mode_frames(mean, u, sd, caption, rng, n, size, mask)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=110, loop=0, optimize=True)
    return path


MP4_STEPS = 25          # frames from -rng to +rng in a mode's MP4 (the GIF's 7 kept it ~1 MB)
MP4_FPS = 20
MP4_CYCLES = 3          # (a video player does not loop by itself: -rng -> +rng -> -rng three times, ~7 s)


def write_mp4(path: str, mean: np.ndarray, u: np.ndarray, sd: float, caption: str, rng: float = 2.0,
              n: int = MP4_STEPS, size: int = 224, mask: np.ndarray | None = None, log=None) -> str | None:
    """The GIF's picture (write_gif) as an H.264 MP4 with finer steps along the mode (2n - 2 frames a cycle,
    MP4_CYCLES cycles at MP4_FPS): for slides and players that take no GIF. Encoded by studio_movie (ffmpeg on the
    PATH, else imageio-ffmpeg's); without one None, and the GIF stays the only movie."""
    import tempfile
    from . import studio_movie
    if not studio_movie.encoder()["encoder"]:
        if log:
            log(f"no ffmpeg here: {os.path.basename(path)} not written (the GIF has the same frames)")
        return None
    ims = _mode_frames(mean, u, sd, caption, rng, n, size, mask)
    with tempfile.TemporaryDirectory(prefix="modes_mp4_") as tmp:
        for i, im in enumerate(ims * MP4_CYCLES):
            im.convert("RGB").save(os.path.join(tmp, f"frame_{i:05d}.png"), compress_level=1)
        try:
            studio_movie.encode_dir(tmp, path, fps=MP4_FPS, quality="high")
        except (RuntimeError, ValueError, OSError) as e:
            if log:
                log(f"{os.path.basename(path)} not written: {e}")
            return None
    return path


def _mode_frames(mean, u, sd, caption, rng, n, size, mask) -> list:
    """write_gif's frames (palette images) along one mode: -rng -> +rng -> back, 2n - 2 of them."""
    from PIL import Image, ImageDraw, ImageFont
    from .plotstyle import _TOKENS, _theme
    th = _theme("dark")
    mean, u, _ = crop_views(mean, u, mask=mask)
    hexrgb = lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]  # noqa: E731
    pal = []
    for i in range(128):
        pal += [round(i * 255 / 127)] * 3
    pal += [int(round(c * 255)) for x in np.linspace(0, 1, 126) for c in th.diverging_cmap(x)[:3]]
    pal += hexrgb(_TOKENS["dark"]["plane"]) + hexrgb(_TOKENS["dark"]["surface"])      # 254 gap, 255 caption strip
    al = np.concatenate([np.linspace(-rng, rng, n), np.linspace(rng, -rng, n)[1:-1]])
    ends = [[(mean + a * sd * u).sum(ax) for ax in range(3)] for a in (-rng, rng)]
    lim = [np.percentile(np.concatenate([ends[0][ax], ends[1][ax]]), [1, 99.7]) for ax in range(3)]
    dl = max(max(float(np.abs(rng * sd * u.sum(ax)).max()) for ax in range(3)), 1e-30)
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:
        font = ImageFont.load_default()
    cap_h, gap = 26, 4
    W = 3 * size + 2 * gap

    ims = []
    for a in al:
        canvas = np.full((cap_h + 2 * size + gap, W), 254, np.uint8)
        canvas[:cap_h] = 255
        for ax in range(3):
            p = (mean + a * sd * u).sum(ax)
            g = np.clip((p - lim[ax][0]) / max(lim[ax][1] - lim[ax][0], 1e-30), 0, 1)[::-1]
            gi = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC))
            canvas[cap_h:cap_h + size, ax * (size + gap):ax * (size + gap) + size] = gi // 2
            d = np.clip(a * sd * u.sum(ax) / dl * 0.5 + 0.5, 0, 1)[::-1]
            di = np.asarray(Image.fromarray((d * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC))
            canvas[cap_h + size + gap:, ax * (size + gap):ax * (size + gap) + size] = 128 + (di.astype(np.int32)
                                                                                           * 125 // 255)
        im = Image.fromarray(canvas, "P")
        im.putpalette(pal)
        ImageDraw.Draw(im).text((6, 5), f"{caption} | z {a:+.1f} sd | views along z, y, x; below: frame - mean",
                                fill=127, font=font)
        ims.append(im)
    return ims


def variance_figure(path: str, sd_rel: list, half_cc, history: list, title_: str, warnings=(),
                    floor: float = NOISE_FLOOR):
    """Three panels: sd of each mode (% of |mean|; bars marked by reproducibility, the real-data noise floor as a
    line), the half-set |cc| of each mode (0.5 line) and convergence (subspace change per iteration, log scale)."""
    from .plotstyle import themed
    themed(_draw_variance)(path, sd_rel, half_cc, history, title_, list(warnings), floor)


def _draw_variance(path, sd_rel, half_cc, history, title_, warnings, floor):
    from .plotstyle import T, grid_y, plt, title, top, warnings_text
    K = len(sd_rel)
    nw = len(warnings)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10.5, 3.7 + 0.22 * nw))
    fig.subplots_adjust(left=0.07, right=0.98, top=top(fig, 0.8), bottom=(0.5 + 0.22 * nw) / fig.get_figheight(),
                        wspace=0.32)
    x = np.arange(1, K + 1)
    v = np.asarray(sd_rel) * 100
    for k in range(K):
        st = status(None if half_cc is None else half_cc[k])
        if st == "reproducible":
            a1.bar(x[k], v[k], width=0.62, color=T.series[0])
        elif st == "not checked":
            a1.bar(x[k], v[k], width=0.62, color=T.ink3)
        else:
            a1.bar(x[k], v[k], width=0.62, color="none", edgecolor=T.ink3, hatch="////", linewidth=1.0)
    a1.axhline(floor * 100, color=T.ink2, lw=1, ls="--")
    a1.text(K + 0.55, floor * 100, "noise floor, real data", ha="right", va="bottom", fontsize=7, color=T.ink2)
    a1.set_ylim(0, max(float(v.max()) if K else 0, floor * 100) * 1.3)
    a1.set_xlim(0.4, K + 0.6)
    tags = [{"reproducible": "reproducible", "not checked": ""}.get(status(None if half_cc is None else half_cc[k]),
                                                                     "noise") for k in range(K)]
    a1.set_xticks(x, [f"mode {k + 1}\n{tg}" for k, tg in enumerate(tags)], fontsize=8)
    a1.set_ylabel("sd along the mode (% of |mean|)")
    a1.set_title("Size")
    grid_y(a1)
    if half_cc is not None:
        c = np.asarray(half_cc, float)
        a2.bar(x, c, width=0.62, color=[T.series[0] if q >= REPRODUCIBLE else T.ink3 for q in c])
        a2.axhline(REPRODUCIBLE, color=T.ink2, lw=1, ls="--")
        a2.text(K + 0.55, REPRODUCIBLE, "reproducible above", ha="right", va="bottom", fontsize=7, color=T.ink2)
        a2.set_ylim(0, 1)
    else:
        a2.text(0.5, 0.5, "half sets not compared", transform=a2.transAxes, ha="center", color=T.ink2)
    a2.set_xlim(0.4, K + 0.6)
    a2.set_xticks(x)
    a2.set_xlabel("mode")
    a2.set_ylabel("|cc| between the half sets' modes")
    a2.set_title("Reproducibility")
    grid_y(a2)
    if history:
        it = [h["it"] for h in history]
        ov = np.array([1 - h["overlap"] if h["overlap"] == h["overlap"] else np.nan for h in history])
        a3.semilogy(it, np.clip(ov, 1e-8, None), color=T.series[0], lw=1.6)
        a3.set_xlabel("iteration")
        a3.set_ylabel("subspace change (1 − overlap)")
        grid_y(a3)
    a3.set_title("Convergence")
    title(fig, "Modes: size and reproducibility", title_)
    warnings_text(fig, warnings)
    fig.savefig(path)
    plt.close(fig)


def latent_figure(path: str, z: np.ndarray, title_: str, labels: np.ndarray | None = None, edges=None,
                  comp: int | None = None, centres=None, numbers=None, names=None):
    """Top: each coordinate standardised (z / sd) as a histogram with the standard normal drawn over it (one peak for
    a continuous or absent motion; two states show two); clusters drawn per cluster with their centres, bin edges as
    lines. Bottom: 2D densities of pairs (symmetric ranges), or the particles coloured by cluster."""
    from .plotstyle import themed
    themed(_draw_latent)(path, z, title_, labels, edges, comp, centres, numbers, names)


def _draw_latent(path, z, title_, labels, edges, comp, centres, numbers, names):
    from .plotstyle import T, grid_y, plt, title, top
    z = np.asarray(z, np.float64)
    n, K = z.shape
    numbers = numbers or list(range(1, K + 1))
    mu, sg = z.mean(0), np.maximum(z.std(0), 1e-12)
    zs = (z - mu) / sg
    pairs = [(0, 1), (0, 2), (1, 2)][: max(0, min(3, K * (K - 1) // 2))]
    ncol = max(min(K, 4), len(pairs), 1)
    fig, axs = plt.subplots(2 if pairs else 1, ncol, figsize=(3.3 * ncol, 6.6 if pairs else 3.3), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.8), bottom=0.08, wspace=0.3, hspace=0.38)
    for a in axs.ravel():
        a.set_visible(False)
    lim = float(np.clip(np.percentile(np.abs(zs), 99.7) * 1.1, 3.0, 8.0)) if n else 4.0
    xs = np.linspace(-lim, lim, 400)
    gauss = np.exp(-0.5 * xs ** 2) / math.sqrt(2 * math.pi)
    bins = np.linspace(-lim, lim, 81)
    bw = bins[1] - bins[0]
    labs = None if labels is None else np.asarray(labels)
    cen = None if centres is None else (np.asarray(centres, np.float64) - mu) / sg
    from .plotstyle import cat
    col = lambda L: cat(int(L))  # noqa: E731 - class k in colour k (ten, then again), all particles grey
    for k in range(min(K, ncol)):
        a = axs[0, k]
        a.set_visible(True)
        a.hist(zs[:, k], bins=bins, density=True, color=T.series[0] if labs is None else T.ink3, alpha=0.45 if labs is not None else 0.85,
               histtype="stepfilled")
        if labs is not None:
            for L in np.unique(labs):
                h, _ = np.histogram(zs[labs == L, k], bins=bins)
                a.stairs(h / (n * bw), bins, color=col(L), lw=1.2)
        a.plot(xs, gauss, color=T.ink, lw=1.2, label="standard normal")
        if cen is not None:
            for c_, row in enumerate(cen):
                a.axvline(row[k], color=col(c_), lw=1, ls=":")
        if edges is not None and comp == k:
            for e in (np.asarray(edges[1:-1]) - mu[k]) / sg[k]:
                a.axvline(e, color=T.series[1], lw=1)
        a.set_xlim(-lim, lim)
        a.set_xlabel(f"z{numbers[k]} / sd   (sd {z[:, k].std():.2f})")
        a.set_title(f"mode {numbers[k]}", fontsize=9.5)
        grid_y(a)
        if k == 0:
            a.legend(loc="upper right", fontsize=7.5)
    for c, (p, q) in enumerate(pairs):
        a = axs[1, c]
        a.set_visible(True)
        if labs is None:
            h, _, _ = np.histogram2d(zs[:, p], zs[:, q], bins=90, range=[[-lim, lim], [-lim, lim]])
            a.imshow(np.log1p(h.T), origin="lower", extent=[-lim, lim, -lim, lim], cmap=T.density, aspect="equal")
            if edges is not None and comp in (p, q):
                for e in (np.asarray(edges[1:-1]) - mu[comp]) / sg[comp]:
                    (a.axvline if comp == p else a.axhline)(e, color=T.series[1], lw=1)
        else:
            sub = np.random.default_rng(0).permutation(n)[:20000]
            for L in np.unique(labs):
                s = sub[labs[sub] == L]
                nm = names[int(L)] if names else f"cluster {int(L) + 1}"
                a.scatter(zs[s, p], zs[s, q], s=2, color=col(L), alpha=0.5, lw=0,
                          label=f"{nm} ({int((labs == L).sum()):,})")
            if cen is not None:
                for c_, row in enumerate(cen):
                    a.scatter([row[p]], [row[q]], s=70, marker="X", color=col(c_), edgecolors=T.ink, linewidths=0.8,
                              zorder=5)
            a.set_xlim(-lim, lim)
            a.set_ylim(-lim, lim)
            a.set_aspect("equal")
            if c == 0:
                a.legend(markerscale=4, fontsize=7.5, loc="upper left")
        a.axhline(0, color=T.grid, lw=0.6, zorder=0)
        a.axvline(0, color=T.grid, lw=0.6, zorder=0)
        a.set_xlabel(f"z{numbers[p]} / sd")
        a.set_ylabel(f"z{numbers[q]} / sd")
    title(fig, "Particle coordinates along the modes", title_)
    fig.savefig(path)
    plt.close(fig)


def groups_figure(path: str, maps: list, names: list, pops: list, res: list, title_: str, mask=None):
    """ModeMaps: every group's map (bins along a mode or clusters) as a surface at one shared contour level, the
    same view for all, and below it the group's map minus the population-weighted mean (projection, diverging,
    limits shared), so what differs between the groups reads along the row. No group with a map: no figure (False)."""
    from .plotstyle import themed
    if not any(m is not None and np.abs(np.asarray(m)).max() > 0 for m in maps):
        return False
    themed(_draw_groups)(path, maps, names, pops, res, title_, mask)
    return True


def _draw_groups(path, maps, names, pops, res, title_, mask):
    from .plotstyle import T, image_axes, plt, title
    ok = [i for i, m in enumerate(maps) if m is not None and np.abs(m).max() > 0]
    if ok:                                       # cut to the particle (all groups alike, from their weighted mean)
        w0 = np.asarray(pops, np.float64)
        avg0 = sum(w0[i] * maps[i] for i in ok) / max(sum(w0[i] for i in ok), 1e-30)
        cut = crop_views(avg0, np.stack([maps[i] for i in ok]), mask=mask)
        maps = list(maps)
        for j, i in enumerate(ok):
            maps[i] = cut[1][j]
        mask = cut[2]
    n = len(maps)
    w = np.asarray(pops, np.float64)
    avg = sum(w[i] * maps[i] for i in ok) / max(sum(w[i] for i in ok), 1e-30) if ok else np.zeros_like(maps[0])
    diffs = {i: maps[i] - avg for i in ok}
    ax = view_axis(list(diffs.values())) if diffs else 0
    lvl = surface_level(avg, mask)
    sil = _silhouette(avg, lvl, ax)
    ssil = np.isfinite(surface_view(avg, lvl, ax)).astype(np.float32)
    pd = {i: d.sum(ax) for i, d in diffs.items()}
    L = max([float(np.percentile(np.abs(d), 99.8)) for d in pd.values()] + [1e-30])
    H = 5.4
    fig, axs = plt.subplots(2, n, figsize=(max(2.1 * n, 7.2), H), squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 1.05 / H, bottom=0.75 / H, wspace=0.05, hspace=0.08)
    cm = _surface_cmap()
    tot = max(1, sum(pops))
    for i in range(n):
        a, b_ = axs[0, i], axs[1, i]
        if i in ok:
            a.imshow(surface_view(maps[i], lvl, ax), cmap=cm, vmin=0, vmax=1, origin="lower")
            _outline(a, ssil, T.series[1], 0.8)
            b_.imshow(pd[i], cmap=T.diverging_cmap, vmin=-L, vmax=L, origin="lower")
            _outline(b_, sil, T.ink3, 0.6, 0.9)
        image_axes(a)
        image_axes(b_)
        a.set_title(names[i], fontsize=9, color=T.ink, fontweight="bold", loc="center")
        r = res[i]
        b_.text(0.5, -0.04, f"{pops[i]:,} ({pops[i] / tot * 100:.0f} %)"
                + (f" · {r:.2f} Å" if r is not None and r == r else " · too few"),
                transform=b_.transAxes, ha="center", va="top", fontsize=8, color=T.ink2)
    axs[0, 0].text(0.03, 0.97, f"surface, view along {AXIS_NAME[ax]}", transform=axs[0, 0].transAxes, fontsize=7,
                   color=T.ink3, va="top")
    fig.text(0.012, 0.12 / H, "orange line: the mean's surface · grey line: the mean's projection", fontsize=7,
             color=T.ink3, va="bottom")
    axs[1, 0].text(0.03, 0.97, "map − mean (projection)\nred more · blue less", transform=axs[1, 0].transAxes,
                   fontsize=7, color=T.ink3, va="top")
    title(fig, "Maps of the groups", title_)
    fig.savefig(path)
    plt.close(fig)


# ========================================================================================================= jobs
@dataclass
class Modes3DSettings:
    n_modes: int = 3                # number of modes (K), solved together
    filter_res_a: float = 8.0       # finest resolution of the modes (A); the particles are loaded only to it
    highpass_a: float = 0.0         # frequencies coarser than this (A) are left out (0: none; e.g. 50 when ice or
                                    # normalisation gradients take the first mode)
    method: str = "ppca"            # ppca: probabilistic PCA by EM (Punjani & Fleet 2021); covariance: the low-rank
                                    # covariance of the density fitted to the residuals' second moments, its
                                    # eigenvectors the modes, coordinates by one ridge solve (covmodes.py)
    n_iter: int = 20                # EM iterations (ppca) / least-squares steps (covariance: 0 = its default 12)
    reg_lambda: float = 0.01        # regularisation: lambda x the shell's mean data weight added to every Fourier voxel
                                    # of the modes (larger: weaker modes where few views sample them; 0.01-3 made no
                                    # difference on real data, 30 zeroes them)
    sym: str = "C1"                 # symmetry imposed on the mean and the modes, the user's choice (C1: motions that
                                    # break the consensus symmetry are allowed)
    classes: tuple = ()             # poses from a Class3D / HeteroRefine: only the particles of these 1-based classes
    per_particle_scale: bool = True  # a contrast scale per particle, fitted against the mean (else ice thickness and
                                    # normalisation differences tend to become a mode)
    half_check: bool = True         # also solve each gold-standard half on its own and report how well every mode
                                    # reproduces between them (noise does not); figures show each mode low-passed to
                                    # where its halves agree; 2x the time
    max_particles: int = 0          # a random subset of this many particles (0: all)
    n_frames: int = 20              # frames of each mode's volume series (ChimeraX: open the .cxc)
    series_range: float = 2.0       # the series runs from -range to +range standard deviations of the coordinate
    diameter_a: float = 0.0         # particle diameter (A) for the mean's sphere mask (0: from the extraction)
    tilt_images: int = 0            # subtomogram particles (tilt stacks; tomo_modes.py): each particle's n tilt images
                                    # nearest 0 deg (0: all; 1: the particles as single 2D images)
    seed: int = 0                   # random seed (starting modes, subset)
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2" (two free), "all" (every free one) or a list like "0,2" (the solve runs on the first)
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                    # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting


def empty_band(P: int, box_a: float, b: int, filter_res_a: float, highpass_a: float) -> None:
    """Run-time refusal when the band holds no frequency of the working box (the batch size divided by it)."""
    if P <= 0:
        raise ValueError(f"no frequency of the {b}-px working box ({box_a:.0f} A) lies between the high-pass "
                         f"{highpass_a or 0:g} A and the filter resolution {filter_res_a:g} A (Nyquist "
                         f"{2 * box_a / b:.1f} A): make highpass_a coarser or 0, or filter_res_a finer")


def modes3d_job(project, particles, poses, mask, s: Modes3DSettings, label: str = ""):
    """particles: Extract / Polish / CtfRefine / Select job; poses: the Refine3D / HeteroRefine job whose orientations
    and shifts are used (matched by uid); mask: optional MaskCreate job (default: the refinement's solvent mask, else
    an automatic one from the mean)."""
    from .jobspec import params_of
    from .tomo_modes import check_input, tomo_particles
    p = project.job(particles)
    m = project.job(mask) if mask not in (None, "", 0) else None
    if s.n_modes < 1:
        raise ValueError("n_modes must be at least 1")
    if tomo_particles(project, p) is not None:       # subtomogram particles: the poses are their tilt-stack job's
        q = check_input(project, p)
        if poses not in (None, "", 0) and project.job(poses).id not in (q.id, p.id):
            raise ValueError(f"{p.name} holds subtomogram particles at the poses of {q.name}: Modes3D takes those "
                             f"(poses: from the particles job), not {project.job(poses).name}")
        if s.method != "ppca":
            raise ValueError("Modes3D on subtomogram particles: method ppca (the covariance fit reads single images)")
    else:
        q = project.job(poses)
    return project.new_job("Modes3D", dict(params_of(s), particles=p.id, poses=q.id, mask=m.id if m else None),
                           [p, q] + ([m] if m else []),
                           label or f"K{s.n_modes}_{s.filter_res_a:g}A_{s.sym}_on{p.id:03d}")


class Posed:
    """The particles of a fixed-pose heterogeneity job (Modes3D, ModeMaps, Manifold3D, StatePathway) at the poses of
    any job holding poses, in the frame those poses were refined in:

    rows     one per pose row: symmetry-expanded poses (a SymExpand job, a LocalRefine / Class3D of one) give one row
             per (uid, copy) whose image `img` (source index) is loaded once - the solves take idx = img
    frame    a re-centring Subtract's images (at its poses, a LocalRefine's of them, or the consensus refinement's
             own - consensus-frame poses whatever job holds them: subtract.recentred_frame): the maps,
             the mask and the shifts in the region's frame (box centre = the region's centre), as Class3D / Refine3D
             at those poses; the maps written carry the header origin that puts them on the consensus map
    images   a LocalRefine that subtracted the rest of the particle in memory (subtract_loaded): the same subtraction
             on the loaded images (its reference map's halves outside its focus mask, at the consensus poses the
             LocalRefine started from), so the variability is the region's, as the LocalRefine saw it
    mask     default: the poses job's own mask (a LocalRefine's focus mask, a refinement's solvent mask, a Subtract's
             region, a SymExpand's refinement's) in that frame
    halves   the poses job's half sets per row (validation record from jobs._posed_particles.half_history)
    """

    def __init__(self, project, job, pj, qj, src, poses, t_start, half, n_dup, dist, img, history):
        self.project, self.job, self.pj, self.qj = project, job, pj, qj
        self.src, self.poses, self.t_start, self.half = src, poses, np.asarray(t_start), half
        self.n_dup, self.dist, self.img, self.history = n_dup, dist, np.asarray(img, np.int64), history
        self._rf = {}
        self._grid = None       # the working box whose voxel grid the region's centre is rounded to (like())

    @property
    def n(self) -> int:
        return len(self.img)

    @property
    def expanded(self) -> bool:
        """Several rows share an image (symmetry copies of one particle)."""
        return len(np.unique(self.img)) < len(self.img)

    def copy(self):
        """Each row's copy number (symmetry expansion) when the source's images have none of their own, else None."""
        return np.asarray(self.poses["copy"]) if "copy" in self.poses and "celCopy" not in self.src.parts else None

    def keys(self) -> np.ndarray:
        """(uid, copy) per row, as one int64 key (row_keys: wraps for 63-bit uids - match with uid_copy)."""
        return row_keys(*self.uid_copy())

    def uid_copy(self) -> tuple:
        """(uid, copy or None) per row: what a per-row table (Modes3D's coordinates) is matched by (jobs.match_rows)."""
        uid = self.src.parts["celUid"].to_numpy(np.int64)[self.img]
        cp = self.copy()
        if cp is None and "celCopy" in self.src.parts:
            cp = self.src.parts["celCopy"].to_numpy(np.int64)[self.img]
        return uid, cp

    def idx(self) -> torch.Tensor:
        return torch.as_tensor(self.img)

    def frame(self, apix: float, b: int):
        """The region's frame (subtract.RecentredFrame) on a working grid of b voxels at apix, or None."""
        if (apix, b) not in self._rf:
            from .subtract import recentred_frame
            # particles: also a re-centring Subtract's images at the poses of a job made on other images (the
            # consensus refinement's own: solved in the consensus frame cut to the small box, the mean read 0.11
            # against the region, 0.97 at the Subtract's poses)
            self._rf[(apix, b)] = recentred_frame(self.project, self.qj, apix, b, particles=self.pj)
        return self._rf[(apix, b)]

    def like(self, job):
        """Shifts in the frame another job made from these poses (a ModeMaps / StatePathway of a Modes3D job): the
        region's centre rounded to that job's working grid (its summary's box), so the maps line up exactly."""
        b = (self.project.summary_of(self.project.job(job)) or {}).get("box")
        self._grid = int(b) if b else None
        return self

    def tensors(self, apix: float, b: int):
        """Orientations A (n, 3, 3) and shifts t (n, 2) A in the working frame."""
        A, t = _poses_tensors(self.poses, self.t_start)
        if self._grid:                              # (the same box size A, the centre on that job's voxel grid)
            apix, b = apix * b / self._grid, self._grid
        rf = self.frame(apix, b)
        return A, (t if rf is None else rf.shifts(A, t))

    def chain(self) -> list:
        """The poses job and, for poses a latent job passed on (ModeMaps / Manifold3D / StatePathway classes, a
        Modes3D's), the jobs behind them down to the refinement whose poses they are."""
        out, j = [self.qj], self.qj
        for _ in range(8):
            key = {"ModeMaps": "modes3d", "Modes3D": "poses", "Manifold3D": "poses", "StatePathway": "latent"}.get(j.type)
            if key is None or j.params.get(key) in (None, "", 0):
                break
            j = self.project.job(j.params[key])
            if j.type != "Modes3D":
                out.append(j)
        return out

    def default_mask(self):
        """(mask reference, description) of the poses job's own mask, or (None, None): its mask.mrc (a LocalRefine's
        focus mask, a refinement's solvent mask), a Subtract's region, its map job's (a SymExpand's refinement); for a
        latent job's classes the refinement's behind them (not across a region's frame: those poses are in it)."""
        from .jobs import map_job
        from .subtract import recentred_frame
        ch = self.chain()
        if len(ch) > 1 and recentred_frame(self.project, ch[-1], 1.0, 64) is not None:
            ch = ch[:1]
        for q in ch:
            if q.type == "Subtract" and q.params.get("mask") not in (None, "", 0) \
                    and q.params.get("mask_marks", "keep") == "keep":       # (remove: the mask marks what went)
                m = self.project.job(q.params["mask"])
                return m.id, f"{m.name} (the region {q.name} kept)"
            for j in (q, map_job(self.project, q)):
                p = j.find("mask.mrc")
                if p:
                    return p, f"{j.name} {'focus' if j.type == 'LocalRefine' else 'solvent'} mask"
        return None, None

    def load_mask(self, ref, b: int, apix: float) -> torch.Tensor:
        """A mask (MaskCreate job / any job holding one / .mrc; consensus frame) on the working grid and frame."""
        from .jobs import load_mask
        rf = self.frame(apix, b)
        if rf is None:
            from .frames import frame_of        # (the poses' maps' frame: a region-frame refinement's poses)
            return torch.as_tensor(load_mask(self.project, str(ref), b, apix, frame=frame_of(self.project, self.qj),
                                             like=self.qj))
        return rf.mask(self.project, str(ref))

    def mask(self, user_ref, b: int, apix: float):
        """(mask or None, description): the user's mask, else the poses job's own, else None (automatic)."""
        if user_ref not in (None, "", 0):
            return self.load_mask(user_ref, b, apix), self.project.job(user_ref).name
        ref, what = self.default_mask()
        if ref is None:
            return None, "automatic (from the mean)"
        return self.load_mask(ref, b, apix), what

    def region(self) -> dict | None:
        """The region frame of the working grid (frames.py record), or None: a re-centring Subtract's images at its
        poses (subtract.RecentredFrame), else the frame the poses job's maps are in (a Refine3D / Class3D made in a
        region's frame: its poses are that frame's)."""
        rf = next((r for r in self._rf.values() if r is not None), None)
        if rf is not None:
            return rf.record(self.project)
        from .frames import frame_of
        return frame_of(self.project, self.qj)

    def origin_a(self, b_out: int, a_out: float):
        """Header origin (x, y, z A) of a b_out^3 map at a_out about the working frame's centre that puts it on the
        consensus map (the map file of the refinement behind the re-centring Subtract, with its own header origin):
        None in the consensus frame."""
        from .frames import origin_for
        f = self.region()
        return None if f is None else origin_for(f, b_out, a_out)

    def summary(self, apix: float, b: int, origin=None) -> dict:
        """Summary keys: images, copies, frame (consensus / region: frames.py's record, with the maps' header origin),
        the half sets' source."""
        self.frame(apix, b)
        f = self.region()
        out = dict(images=int(len(np.unique(self.img))), poses_job=self.qj.name,
                   frame=dict(kind="consensus") if f is None else dict(
                       f, of=f.get("of") or self.qj.name,
                       origin_a=None if origin is None else [round(x, 2) for x in origin]),
                   halves_from=(self.history or {}).get("rule"))
        if self.expanded:
            out["copies"] = int(self.n)
        return out

    def describe(self) -> str:
        bits = []
        rf = next((r for r in self._rf.values() if r is not None), None)
        if rf is not None:
            bits.append(f"in the region's frame of {self.qj.name} (centre {rf.describe()} from the consensus centre)")
        if self.expanded:
            bits.append(f"{self.n:,} symmetry copies of {len(np.unique(self.img)):,} particles")
        return "; ".join(bits)

    def focus_job(self):
        """The LocalRefine whose in-memory subtraction these images need (its summary `subtracted`; also behind a
        latent job's classes), or None."""
        q = self.chain()[-1]
        if q.type != "LocalRefine":
            return None
        return q if (self.project.summary_of(q) or {}).get("subtracted") else None

    def subtract(self, clf, log=print):
        """The LocalRefine's in-memory signal subtraction (subtract.subtract_loaded with its reference, class and
        focus mask) on the loaded images, at the consensus poses it started from. Returns its statistics or None."""
        lj = self.focus_job()
        if lj is None:
            return None
        if self.expanded:
            raise ValueError(f"{lj.name} subtracted in memory, which needs one image per row")
        from .jobs import _posed_particles, map_job
        from .jobspec import settings_of
        from .project import has_classes
        from .subtract import LocalRefineSettings, subtract_loaded
        ls = settings_of(lj, LocalRefineSettings)
        from .jobs import whole_map_job      # (what the LocalRefine subtracted with: the whole particle's map)
        from .subtract import subtraction_map_job      # (a Sharpen / DensityModify reference: the refinement behind)
        rj = subtraction_map_job(self.project, lj.params.get("reference") or lj.params["poses"])
        cq = self.project.job(lj.params["poses"])
        keep = (getattr(_posed_particles, "half_history", None), getattr(_posed_particles, "filament_resplit", None))
        try:                                        # the consensus poses of these rows (the LocalRefine's start)
            src2, p2, t2, _, _, _, img2 = _posed_particles(self.project, self.job, self.pj, cq, (),
                                                           lambda *a, **k: None, expand=True)
        finally:
            _posed_particles.half_history, _posed_particles.filament_resplit = keep
        from .jobs import match_rows               # (by (uid, copy) pairs: uid * 4096 + copy wraps for 63-bit uids)
        c2 = np.asarray(p2["copy"]) if "copy" in p2 and "celCopy" not in src2.parts else (
            src2.parts["celCopy"].to_numpy(np.int64)[img2] if "celCopy" in src2.parts else None)
        r = match_rows(src2.parts["celUid"].to_numpy(np.int64)[img2], c2, *self.uid_copy())
        ok = r >= 0
        if not ok.all():
            raise ValueError(f"{int((~ok).sum()):,} particles have no pose in {cq.name}, the poses {lj.name} "
                             f"subtracted at")
        A_c, t_c = _poses_tensors({k: np.asarray(v)[r] for k, v in p2.items()}, np.asarray(t2)[r])
        ref_cls = 0
        if has_classes(rj):
            ref_cls = lj_class(self.project, lj, rj, cq, ls)
        half = self.half if self.half is not None else (np.random.default_rng(1).permutation(self.n) % 2)
        from .subtract import split_refusal
        why = split_refusal(self.project, rj, self.uid_copy()[0], half)
        if why:
            raise ValueError(why)
        log(f"[modes] {lj.name} subtracted the map outside its focus mask from the particles in memory: the same here")
        return subtract_loaded(self.project, clf, self.idx(), A_c, t_c, half, rj, ref_cls, lj.params["mask"], log=log,
                               removed_ref=(self.project.summary_of(lj).get("subtracted") or {}).get("removed_mask"))

    def subset(self, rows: np.ndarray):
        """Keep these rows (sorted), the source cut to their images."""
        rows = np.asarray(rows)
        img = self.img[rows]
        kept = np.unique(img)
        self.src.subset(kept)
        self.img = np.searchsorted(kept, img)
        self.poses = {k: np.asarray(v)[rows] for k, v in self.poses.items()}
        self.t_start = self.t_start[rows]
        self.half = None if self.half is None else np.asarray(self.half)[rows]


def map_origin(path):
    """A map file's header origin (x, y, z A) when it is not zero (a map in a region's frame: Modes3D on a re-centring
    Subtract's poses), else None."""
    if not path:
        return None
    import mrcfile
    with mrcfile.open(path, permissive=True, header_only=True) as m:
        o = tuple(float(x) for x in (m.header.origin.x, m.header.origin.y, m.header.origin.z))
    return o if any(o) else None


def shared_image_copies(project, poses_job) -> bool:
    """Whether a job's poses are symmetry copies sharing their particle's image (a SymExpand job, or a refinement /
    classification of one): jobs that take one image per particle (Manifold3D) refuse them at make."""
    q = project.job(poses_job)
    if q.type == "SymExpand":
        return True
    try:
        if "copy" not in project.table(q, "particles").columns:
            return False
    except (OSError, ValueError, KeyError):
        return False
    p = q.params.get("particles")
    if p in (None, "", 0) or (q.type == "Subtract" and q.params.get("revert")):   # (a revert: copies of the original image)
        return True
    from .jobinputs import images_of
    im = images_of(project, project.job(p))
    sub = im if im.type == "Subtract" else project.ancestor(im, ("Subtract",))
    return not (sub is not None and not sub.params.get("revert")
                and (project.summary_of(sub).get("copies") or 1) > 1)   # (own image per copy; a revert's share one)


def row_halves(P: Posed) -> np.ndarray:
    """Each row's gold-standard half: the poses job's, else a random split of the images (a particle's symmetry copies
    in one half)."""
    if P.half is not None:
        return np.asarray(P.half)
    return (np.random.default_rng(1).permutation(int(P.img.max()) + 1 if P.n else 0) % 2)[P.img]


def lj_class(project, lj, rj, cq, ls) -> int:
    """The class of reference rj whose map a LocalRefine lj subtracted (1-based): as it recorded it (its summary's
    subtracted.cls), its reference_class, else - jobs before the record - the class most of ITS particles had in the
    consensus poses cq, as run_local_refine chose it. Not the majority of a subset (a Modes3D on some of lj's
    particles: another class's map subtracted from them)."""
    sub = (project.summary_of(lj) or {}).get("subtracted") or {}
    if isinstance(sub, dict) and sub.get("cls"):
        return int(sub["cls"])
    if ls.reference_class:
        return int(ls.reference_class)
    from .jobs import match_rows
    try:
        mine = project.table(lj, "particles").read(["uid"])["uid"]
        tab = project.table(cq, "particles")
        c = tab.read(["uid", "cls"])
    except (OSError, ValueError, KeyError):
        return 1
    if "cls" not in c:
        return 1
    r = match_rows(c["uid"], None, mine)
    cl = np.asarray(c["cls"], np.int64)[r[r >= 0]]
    return int(np.bincount(cl).argmax()) + 1 if len(cl) else 1


def row_keys(uid, copy=None) -> np.ndarray:
    """One int64 key per (uid, copy): uid when there are no copies."""
    uid = np.asarray(uid, np.int64)
    if copy is None:
        return uid
    return uid * 4096 + np.asarray(copy, np.int64)


def posed_rows(project, job, particles, poses, classes, log, max_particles=0, seed=0) -> Posed:
    """The rows of a fixed-pose job (Posed): jobs._posed_particles with symmetry-expanded poses kept per copy,
    optionally a random subset of the rows."""
    from .jobs import _posed_particles
    pj, qj = project.job(particles), project.job(poses)
    src, poses_, t_start, half, n_dup, dist, img = _posed_particles(project, job, pj, qj, tuple(classes), log,
                                                                   expand=True)
    P = Posed(project, job, pj, qj, src, poses_, t_start, half, n_dup, dist, img,
              getattr(_posed_particles, "half_history", None))
    if max_particles and max_particles < P.n:
        P.subset(np.sort(np.random.default_rng(seed).choice(P.n, int(max_particles), replace=False)))
    return P


def _posed(project, job, particles, poses, classes, log, max_particles=0, seed=0):
    """jobs._posed_particles, optionally a random subset of them (one image per row; no frame, no subtraction)."""
    P = posed_rows(project, job, particles, poses, classes, log, max_particles, seed)
    if P.expanded:
        raise ValueError(f"{P.qj.name} holds symmetry copies of each particle: this job takes one image per particle")
    return P.pj, P.qj, P.src, P.poses, P.t_start, P.half, P.n_dup, P.dist


def _poses_tensors(poses, t_start):
    from .abinitio import euler_to_matrix
    A = euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                        torch.as_tensor(poses["psi"])).float()
    return A, torch.as_tensor(np.asarray(t_start)).float()


def _map_box(src_box: int, b: int, box_a: float, filter_res_a: float) -> int:
    """Box of the written maps: voxels of ~filter_res / 3 (smooth surfaces in ChimeraX), at most the particles' box."""
    return int(max(b, min(src_box, 2 * math.ceil(box_a / (filter_res_a / 3) / 2))))


def mode_outputs(out, mean, basis, sd, mask, apix, sd_rel, half_cc, shown_res, filter_res_a, tag, rng=2.0,
                 n_frames=20, modes=None, write_mrc=None, gif=True, mp4=True, log=None) -> dict:
    """The series, what-moves and frames figures and GIFs of modes (1-based numbers, default all) of a solve: basis
    unit-norm and unfiltered; each mode low-passed to shown_res for all of these. Frames: the reproducible modes
    (none: the first, labelled as noise); GIFs: every mode, those that do not reproduce named mode<k>_noise.gif, and the
    same as MP4 (mp4; mode<k>[_noise].mp4, when an ffmpeg is here)."""
    K = len(basis)
    modes = list(modes or range(1, K + 1))
    ci = np.asarray(modes) - 1
    disp = lowpass_modes(basis[ci], apix, [shown_res[i] for i in ci] if shown_res else None, filter_res_a)
    cc = None if half_cc is None else [half_cc[i] for i in ci]
    sr = [sd_rel[i] for i in ci]
    shown = None if shown_res is None else [shown_res[i] for i in ci]
    full = np.zeros_like(basis)
    full[ci] = disp
    ser = write_series(out, mean, full, sd, mask, apix, "series_", n_frames, rng, modes, write_mrc=write_mrc)
    components_figure(out("what_moves.png"), mean, disp, sd[ci], sr, cc, tag, rng, mask, shown, modes)
    projections_figure(out("projections.png"), mean, disp, sd[ci], sr, cc, tag, apix, rng, mask, modes, shown)
    rep = [j for j in range(len(modes)) if cc is not None and cc[j] >= REPRODUCIBLE] or [0]
    frames_figure(out("frames.png"), mean, disp[rep], sd[ci][rep], [sr[j] for j in rep],
                  None if cc is None else [cc[j] for j in rep], tag, rng, mask, [modes[j] for j in rep],
                  None if shown is None else [shown[j] for j in rep])
    gifs, movies = mode_movies(out, mean, disp, sd[ci], sr, cc, modes, rng, mask, gif=gif, mp4=mp4, log=log)
    return dict(series=ser, gifs=gifs, movies=movies)


def mode_movies(out, mean, disp, sd, sr, cc, modes, rng, mask, gif=True, mp4=True, log=None) -> tuple:
    """GIF and MP4 of each mode (disp: the modes as shown, sd / sr / cc per mode in that order): the ones that do not
    reproduce named mode<k>_noise and captioned as noise -> (gif paths, mp4 paths)."""
    gifs, movies = [], []
    for j, k in enumerate(modes):
        noise = cc is not None and cc[j] is not None and cc[j] < REPRODUCIBLE
        cap = (f"mode {k} · sd {sr[j] * 100:.1f} %"
               + (f" · halves |cc| {cc[j]:.2f}" if cc is not None and cc[j] is not None else "")
               + (f" · noise (half |cc| < {REPRODUCIBLE})" if noise else ""))
        name = f"mode{k}{'_noise' if noise else ''}"
        if gif:
            gifs.append(write_gif(out(f"{name}.gif"), mean, disp[j], float(sd[j]), cap, rng, mask=mask))
        if mp4:
            m = write_mp4(out(f"{name}.mp4"), mean, disp[j], float(sd[j]), cap, rng, mask=mask, log=log)
            if m:
                movies.append(m)
    return gifs, movies


def job_movies(project, job, log=print) -> list:
    """MP4s of a finished Modes3D job written before they were (its GIFs' pictures, from its mean, modes, mask and
    summary as the job showed them): files mode<k>[_noise].mp4 beside the GIFs, summary `movies`. Returns the paths."""
    from .jobspec import settings_of
    job = project.job(job)
    vs, vsum = settings_of(job, Modes3DSettings), project.summary_of(job)
    vm = vsum.get("modes") or []
    if not vm or not job.find("mean.mrc"):
        raise ValueError(f"{job.name}: no modes to show (a finished Modes3D job has mean.mrc and its modes)")
    mean, apix = read_mrc(job.find("mean.mrc"))
    modes = [int(m["mode"]) for m in vm]
    basis = np.stack([read_mrc(job.find(f"mode_{k:02d}.mrc"))[0] for k in modes])
    mask = read_mrc(job.find("mask.mrc"))[0] if job.find("mask.mrc") else None
    disp = lowpass_modes(basis, apix, [m.get("display_res_a") or vs.filter_res_a for m in vm], vs.filter_res_a)
    cc = [m.get("half_cc") for m in vm] if vm[0].get("half_cc") is not None else None
    _, movies = mode_movies(job.out, mean, disp, np.array([m["sd"] for m in vm], float), [m["sd_rel_mean"] for m in vm],
                            cc, modes, vs.series_range, mask, gif=False, mp4=True, log=log)
    if movies:
        summ = dict(vsum)
        summ["movies"] = [project.rel(m) for m in movies]
        project.write_summary(job, summ)
        log(f"{job.name}: {len(movies)} MP4 written ({', '.join(os.path.basename(m) for m in movies)})")
    return movies


def modes3d(project, job, s: Modes3DSettings, log=print) -> dict:
    """The work of a Modes3D job: files through job.out(...), the per-particle table in the job, the summary returned
    (not stored: run_modes3d does that)."""
    from .jobs import session_3d, _write_results
    from . import progress
    from .tomo_modes import tomo_modes3d, tomo_particles
    if tomo_particles(project, job.params["particles"]) is not None:     # tilt stacks (subtomogram particles)
        return tomo_modes3d(project, job, s, log=log)
    t0 = time.time()
    # the job page's run strip (progress.py); costs relative to the full solve as measured on a 51k-particle
    # set (3 modes, 8 A: full 273 s, each half 140 s, maps and checks 27 s)
    progress.stages([("load", "Load particles"), ("full", "All particles"),
                     *([("half1", "Half 1", ("full", 0.52)), ("half2", "Half 2", ("full", 0.52))] if s.half_check else []),
                     ("outputs", "Maps and checks", ("full", 0.1))])
    progress.stage("load")
    P = posed_rows(project, job, job.params["particles"], job.params["poses"], s.classes, log, s.max_particles, s.seed)
    if s.half_check:                 # (before loading: an empty half's solve is singular - torch.linalg.solve failed)
        nh = [int((np.asarray(row_halves(P)) == k).sum()) for k in (0, 1)]
        if min(nh) == 0:
            raise ValueError(f"the half check needs particles in both half sets ({nh[0]:,} / {nh[1]:,} here): more "
                             "particles (max_particles), or half_check off")
    pj, qj, src, n_dup, dist = P.pj, P.qj, P.src, P.n_dup, P.dist
    max_res = max(0.9 * s.filter_res_a, 2.0 * src.apix)
    ses, clf, info = session_3d(project, job, src, s.diameter_a, max_res, s.gpus, log)
    n, b, box_a = P.n, clf.bmax, clf.box_a
    apix = box_a / b
    A, t = P.tensors(apix, b)
    sub_info = P.subtract(clf, log)
    mask, mask_src = P.mask(job.params.get("mask"), b, apix)
    if P.describe():
        log(f"[modes] {P.describe()}")
    log(f"[modes] {n:,} particles of {pj.name} at the poses of {qj.name}; mask: {mask_src}")
    idx = P.idx()
    kw = dict(n_comp=s.n_modes, filter_res_a=s.filter_res_a, n_iter=s.n_iter, lam=s.reg_lambda, sym=s.sym,
              highpass_a=s.highpass_a, scale=s.per_particle_scale, seed=s.seed, log=log, last=True, method=s.method)
    if s.method == "covariance" and not s.n_iter:
        kw["n_iter"] = 12
    progress.stage("full")
    res = solve(clf, idx, A, t, mask=mask, **kw)
    t_solve = time.time() - t0
    mask = res["mask"]
    K = s.n_modes
    rep = None
    h = row_halves(P)                # written with the coordinates below: the split the half solves used
    if s.half_check:
        kept = {}
        rh = half_solves(clf, A, t, h, mask, kw, stages=True, keep=kept, idx=idx)
        rep = half_reproducibility(res["basis"], rh[0], rh[1], box_a)
        zh, zh_sd = half_coordinates(res["basis"], rh, kept, res["sd"].numpy(), n)
        del kept
        log(f"[modes] halves: per mode |cc| {rep['cc']}, agree to {rep['res_a']} A, subspace overlap "
            f"{rep['subspace_overlap']}")
        del rh
    progress.stage("outputs")
    # ---- files: maps on a finer grid than the band's box (smooth surfaces), unit-norm modes
    z, scl = res["z"].numpy(), res["scale"].numpy()
    b_out = _map_box(src.box, b, box_a, s.filter_res_a)
    a_out = box_a / b_out
    mean_o = upsample(res["mean"], b_out).cpu().numpy()
    basis_o = np.stack([upsample(res["basis"][k], b_out).cpu().numpy() for k in range(K)])
    nrm = np.sqrt((basis_o.reshape(K, -1).astype(np.float64) ** 2).sum(1))
    basis_o = (basis_o / np.maximum(nrm, 1e-30)[:, None, None, None]).astype(np.float32)
    sd_o = res["sd"].numpy() * nrm                       # mean + alpha sd u is the same map on either grid
    mask_o = upsample(mask, b_out).clamp(0, 1).cpu().numpy()
    origin = P.origin_a(b_out, a_out)                   # (the region's frame: where the maps sit on the consensus map)
    wmrc = functools.partial(project.write_mrc, origin_a=origin)
    wmrc(job.out("mean.mrc"), mean_o, a_out)
    wmrc(job.out("mask.mrc"), mask_o, a_out)
    for k in range(K):
        wmrc(job.out(f"mode_{k + 1:02d}.mrc"), basis_o[k], a_out)
    # per particle: the coordinates (posterior means), their posterior sd (the measurement noise statepath removes)
    # and, with the half check, the coordinates in the model of the particle's own half set
    zv = res.get("z_var")
    cols = {f"mode_{k + 1}": z[:, k].astype(np.float32) for k in range(K)}
    if zv is not None:
        cols.update({f"mode_{k + 1}_sd": np.sqrt(np.maximum(zv[:, k].numpy(), 0)).astype(np.float32) for k in range(K)})
    if rep is not None:
        cols.update({f"mode_{k + 1}_half": zh[:, k] for k in range(K)})
        cols.update({f"mode_{k + 1}_half_sd": zh_sd[:, k] for k in range(K)})
    if P.copy() is not None:
        cols["copy"] = P.copy().astype(np.int16)
    # each row's half set as the half solves had it: the poses job's table need not hold it (poses without halves get
    # row_halves' split; filament segments a split made again by filament) and mode_k_half is only meaningful with it
    cols["half"] = np.asarray(h).astype(np.uint8)
    _write_results(project, job, src, P.img, dict(**cols, scale=scl.astype(np.float32)))
    mnorm = float(np.sqrt(((mean_o.astype(np.float64) * mask_o) ** 2).sum()))
    sd_rel = [float(x) / max(mnorm, 1e-30) for x in sd_o]
    half_cc = rep["cc"] if rep else None
    shown = display_res(half_cc, rep["res_a"], s.filter_res_a) if rep else [float(s.filter_res_a)] * K
    warnings = []
    if half_cc:
        bad = [k + 1 for k in range(K) if half_cc[k] < REPRODUCIBLE]
        if bad:
            warnings.append(f"mode{'s' if len(bad) > 1 else ''} {', '.join(map(str, bad))} "
                            f"{'do' if len(bad) > 1 else 'does'} not reproduce between the half sets (|cc| < "
                            f"{REPRODUCIBLE}): noise rather than structure")
    last = res["history"][-1]["overlap"] if res["history"] else float("nan")
    if last == last and 1 - last > 1e-3:
        warnings.append(f"the modes still changed at the last iteration (1 - overlap {1 - last:.1e}): "
                        "more iterations")
    tag = f"{job.name} · {n:,} particles · {K} modes · {s.filter_res_a:g} Å · {s.sym}"
    outs = mode_outputs(job.out, mean_o, basis_o, sd_o, mask_o, a_out, sd_rel, half_cc, shown, s.filter_res_a, tag,
                        s.series_range, s.n_frames, write_mrc=wmrc, log=log)
    variance_figure(job.out("variance.png"), sd_rel, half_cc, res["history"], tag, warnings)
    latent_figure(job.out("latent.png"), z, tag)
    modes_ = [dict(mode=k + 1, sd=round(float(sd_o[k]), 6), sd_rel_mean=round(sd_rel[k], 5),
                   z_sd=round(float(z[:, k].std()), 4), half_cc=None if not half_cc else half_cc[k],
                   status=status(None if not half_cc else half_cc[k]), display_res_a=shown[k],
                   series=project.rel(outs["series"][k]["cxc"])) for k in range(K)]
    summ = dict(particles=int(n), n_modes=K, modes=modes_, filter_res_a=s.filter_res_a,
                reproducible=sum(m["status"] == "reproducible" for m in modes_),
                band_a=[round(x, 2) for x in res["band_a"]], sym=s.sym, mask=mask_src, box=b, apix=round(apix, 4),
                map_box=b_out, map_apix=round(a_out, 4), iterations=len(res["history"]), method=s.method,
                final_subspace_change=round(1 - last, 6) if last == last else None,
                half_check=rep, scale_sd=round(float(scl.std()), 4), duplicates_removed=n_dup,
                duplicate_distance_a=round(dist, 1), seconds_solve=round(t_solve, 1),
                seconds=round(since(t0), 1), history=res["history"], warnings=warnings,
                gifs=[project.rel(g_) for g_ in outs["gifs"]], movies=[project.rel(m_) for m_ in outs["movies"]],
                mean=project.rel(job.find("mean.mrc")),
                **P.summary(apix, b, origin), subtracted=sub_info)
    from .jobs import note_blanked
    note_blanked(clf, summ)                          # particles the loader set to zero
    from . import modecheck
    modecheck.attach(project, job, summ, log=log)    # is a mode an artefact: its coordinates vs the particles' values
    log("[modes] " + ", ".join(f"mode {m['mode']}: sd {m['sd_rel_mean'] * 100:.2f}% of |mean|"
                               + (f", halves |cc| {m['half_cc']:.2f} ({m['status']})" if m['half_cc'] is not None
                                  else "") for m in modes_) + f" ({summ['seconds']:.0f}s)")
    ses.clf = clf = None             # (the local name too: release_cache below frees
    release_cache()                  # nothing while it holds the spectra)
    return summ


def half_solves(clf, A, t, h, mask, kw: dict, stages: bool = False, keep: dict | None = None, idx=None) -> list:
    """The two gold-standard half solves of the half check (bases), each from its own random start: seed + 1 and
    seed + 2 - both reused the full solve's seed, a shared input to an independence test. stages: each
    half is a stage of the job's progress (half1 / half2: Modes3D). keep: a dict that receives each half's particles
    (sel), coordinates (z), posterior variances (z_var) and sd, keyed 0 / 1 (half_coordinates). idx: each row's image
    (symmetry copies share one; default: row i = image i)."""
    from . import progress
    out = []
    for hh in (0, 1):
        if stages:
            progress.stage(f"half{hh + 1}")
        sel = torch.as_tensor(np.flatnonzero(np.asarray(h) == hh))
        r = solve(clf, sel if idx is None else idx[sel], A[sel], t[sel], mask=mask, tag=f" half {hh + 1}",
                  **dict(kw, seed=int(kw.get("seed", 0)) + 1 + hh))
        out.append(r["basis"])
        if keep is not None:
            keep[hh] = dict(sel=sel.numpy(), z=r["z"].numpy(), z_var=None if r.get("z_var") is None else r["z_var"].numpy(),
                            sd=r["sd"].numpy())
    return out


def half_coordinates(B: torch.Tensor, H: list, kept: dict, sd_full: np.ndarray, n: int) -> tuple:
    """Every particle's coordinate in the model of its own half set, in the full solve's units: the half mode matched
    to each full mode (Hungarian on |cc|, sign aligned), the same amplitude along the mode (x f = sd_half / sd_full).
    Returns (z (n, K), sd (n, K)) - NaN where a particle was in neither half. The landscape's half-set estimates
    (statepath) are fitted on these: each half's coordinates from a model the other half never saw.
    z and sd are a posterior mean and sd under the unit prior of the FULL solve's units, as mode_k / mode_k_sd are, so
    that statepath.unshrink gives the measurement f E / (1 - s^2) with noise variance f^2 s^2 / (1 - s^2) (E, s^2 the
    half model's posterior): with v = f^2 s^2 / (1 - s^2), sd^2 = v / (1 + v) and z = f E / ((1 - s^2) (1 + v)).
    Scaling the half model's posterior mean and sd by f alone left the shrinkage 1 - s^2 of the half model's own
    prior in them, and unshrink divided by 1 - f^2 s^2 instead: at s^2 0.5 and f 1.1 that half's coordinates came
    out 1.27x too far (f measured on tests/test_modes.py's moving domain, 2,000 particles: 1.01 - 1.21 for the mode
    whose halves agree |cc| 0.72 - 0.94; its s^2 there is 0.01 - 0.06, so the error was under 1 %).
    Without posterior variances: f E, as before."""
    from scipy.optimize import linear_sum_assignment
    K = len(B)
    U = B.reshape(K, -1)
    U = U / U.norm(dim=1, keepdim=True).clamp_min(1e-30)
    z = np.full((n, K), np.nan, np.float32)
    sdv = np.full((n, K), np.nan, np.float32)
    for hh in (0, 1):
        if hh not in kept:
            continue
        V = H[hh].reshape(K, -1).to(U.device)
        V = V / V.norm(dim=1, keepdim=True).clamp_min(1e-30)
        cc = (U @ V.T).cpu().numpy()
        r, c = linear_sum_assignment(-np.abs(cc))
        o = np.empty(K, int)
        o[r] = c
        d = kept[hh]
        for k in range(K):
            f = float(np.sign(cc[k, o[k]]) or 1.0) * float(d["sd"][o[k]]) / max(float(sd_full[k]), 1e-30)
            if d.get("z_var") is None:
                z[d["sel"], k] = d["z"][:, o[k]] * f
                continue
            s2 = np.clip(np.asarray(d["z_var"][:, o[k]], np.float64), 0.0, 1.0 - 1e-6)
            v = f * f * s2 / (1.0 - s2)                  # the measurement's noise variance in the full solve's units
            z[d["sel"], k] = d["z"][:, o[k]] * f / ((1.0 - s2) * (1.0 + v))
            sdv[d["sel"], k] = np.sqrt(v / (1.0 + v))
    return z, sdv


@logged
def run_modes3d(project, job, log=print) -> dict:
    from .jobspec import settings_of
    job = project.job(job)
    summ = modes3d(project, job, settings_of(job, Modes3DSettings), log=log)
    project.set_status(job, "finished", summ)
    return summ


# ---------------------------------------------------------------------------------------------- ModeMaps job
KINDS = ("series", "bins", "clusters", "path")


@dataclass
class ModeMapsSettings:
    kind: str = "clusters"          # "series": a volume series along each mode (no particles read); "bins":
                                    # reconstructions of the particles in bins of equal size along one mode;
                                    # "clusters": a Gaussian mixture on the coordinates, one reconstruction per cluster;
                                    # "path": a volume series along a path through the coordinates (drawn in the volume
                                    # explorer, web/latent.js; no particles read)
    modes: tuple = ()               # 1-based modes used (empty: all); bins: the first one listed (else 1)
    n_clusters: int = 3             # clusters: number of mixture components (clusters)
    n_bins: int = 5                 # bins: bins along the mode (equal numbers of particles)
    n_frames: int = 20              # series: frames per mode
    series_range: float = 2.0       # series: from -range to +range standard deviations of the coordinate
    max_res_a: float = 0.0          # reconstructions: finest resolution loaded (0: Nyquist for clusters, the Modes3D
                                    # job's filter resolution for bins)
    sym: str = ""                   # reconstructions: symmetry, the user's choice (empty: the Modes3D job's)
    seed: int = 0                   # random seed (mixture starts)
    path: str = ""                  # path: the points it passes through, in mode coordinates (standard deviations of
                                    # the prior), one point per mode list: "z1 z2 z3; z1 z2 z3; ..." (missing ones 0)
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2" (two free), "all" (every free one) or a list like "0,2"


def path_modes_refusal(s) -> None:
    """kind path: the path's points give a coordinate for every mode, and its frames move along all of them - a mode
    list was accepted and had no effect (the form calls it "Modes used")."""
    if s.kind == "path" and tuple(s.modes or ()):
        raise ValueError(f"modes {', '.join(map(str, s.modes))}: a path moves along every mode its points give a "
                         "coordinate for (0: no move along that mode) - leave modes empty for kind path")


def mode_maps_job(project, modes3d_, s: ModeMapsSettings, label: str = ""):
    """Outputs of a Modes3D job: a series along each mode, reconstructions in bins along a mode, or of clusters in
    the particles' coordinates. Bins / clusters are classes like HeteroRefine's: Select takes them
    (jobs.select_classes) and Refine3D with poses=this job and classes=(k,) refines one."""
    import dataclasses
    from .jobspec import params_of
    v = project.job(modes3d_)
    if s.kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {s.kind!r}")
    from .symalign import applied_sym
    s = dataclasses.replace(s, sym=s.sym or applied_sym(project, v))
    if s.kind == "path":
        from .latent import parse_path
        parse_path(s.path, int(v.params.get("n_modes") or 1))
        path_modes_refusal(s)
    n = s.n_clusters if s.kind == "clusters" else s.n_bins if s.kind == "bins" else s.n_frames
    return project.new_job("ModeMaps", dict(params_of(s), modes3d=v.id, particles=v.params["particles"],
                                            poses=v.params["poses"]), [v],
                           label or f"{s.kind}{n}_on{v.id:03d}")


def mode_maps(project, job, s: ModeMapsSettings, log=print) -> dict:
    """The work of a ModeMaps job (files through job.out, summary returned)."""
    from . import abinitio as ab
    from . import plots3d
    from .jobs import _write_results, session_3d, write_model_maps
    from .jobspec import settings_of
    from .masking import _lowpass
    t0 = time.perf_counter()
    v = project.job(job.params["modes3d"])
    vs = settings_of(v, Modes3DSettings)
    vsum = project.summary_of(v)
    if not str(s.sym or "").strip():                 # (empty: the Modes3D job's - as make() resolves it; a queued job's
        from .symalign import applied_sym            # Change settings stores the empty field as given)
        s = dataclasses.replace(s, sym=applied_sym(project, v))
        log(f"[modes] symmetry: {s.sym} ({v.name}'s)")
    K = int(vsum.get("n_modes") or vs.n_modes)
    sel_modes = [int(c) for c in (s.modes or range(1, K + 1))]
    if any(c < 1 or c > K for c in sel_modes):
        raise ValueError(f"modes {sel_modes}: {v.name} has modes 1..{K}")
    vm = vsum.get("modes") or []
    half_cc = [m.get("half_cc") for m in vm] if vm and vm[0].get("half_cc") is not None else None
    if s.kind == "path":
        path_modes_refusal(s)
        return _path_maps(project, job, v, vs, vsum, s, K, log, t0)
    if s.kind == "series":
        mean, apix = read_mrc(v.find("mean.mrc"))
        basis = np.stack([read_mrc(v.find(f"mode_{k:02d}.mrc"))[0] for k in range(1, K + 1)])
        sd = np.array([m["sd"] for m in vm])
        mask = read_mrc(v.find("mask.mrc"))[0] if v.find("mask.mrc") else None
        outs = mode_outputs(job.out, mean, basis, sd, mask, apix, [m["sd_rel_mean"] for m in vm], half_cc,
                            [m.get("display_res_a") or vs.filter_res_a for m in vm], vs.filter_res_a,
                            f"{job.name} · {v.name}", s.series_range, s.n_frames, sel_modes,
                            write_mrc=functools.partial(project.write_mrc, origin_a=map_origin(v.find("mean.mrc"))), log=log)
        return dict(kind="series", modes3d=v.name, modes=sel_modes, n_frames=s.n_frames,
                    series=[project.rel(x["cxc"]) for x in outs["series"]],
                    gifs=[project.rel(g_) for g_ in outs["gifs"]], movies=[project.rel(m_) for m_ in outs["movies"]],
                    seconds=round(time.perf_counter() - t0, 1))
    from .tomo_modes import is_tomo, tomo_mode_maps
    if is_tomo(project, v):                         # subtomograms: the groups reconstructed from their tilt stacks
        return tomo_mode_maps(project, job, s, v, vs, vsum, K, sel_modes, log=log, t0=t0)
    # ---- the particles at their poses (rows as the Modes3D job had them: its frame, symmetry copies, subtraction),
    # with their coordinates (by uid and copy)
    P = posed_rows(project, job, v.params["particles"], v.params["poses"], vs.classes, log).like(v)
    pj, qj, src, n_dup = P.pj, P.qj, P.src, P.n_dup
    vh = P.history
    lat = project.table(v, "particles").read()
    from .jobs import match_rows                   # (by (uid, copy) pairs: uid * 4096 + copy wraps for 63-bit uids)
    u_, c_ = P.uid_copy()
    row = match_rows(lat["uid"], lat["copy"] if "copy" in lat else None, u_, c_ if "copy" in lat else None)
    ok = row >= 0
    if not ok.any():
        raise ValueError(f"none of the particles have coordinates in {v.name}")
    if not ok.all():                                 # the Modes3D job ran on a subset
        sel = np.flatnonzero(ok)
        P.subset(sel)
        row = row[sel]
    src, poses = P.src, P.poses
    Z = np.stack([lat[f"mode_{k}"][row] for k in range(1, K + 1)], 1).astype(np.float64)
    n = len(Z)
    extra, edges, g = {}, None, None
    if s.kind == "clusters":
        clusters_refusal(n, s, v.name)
        g = gmm(Z[:, np.asarray(sel_modes) - 1], s.n_clusters, seed=s.seed)
        labels, ng = g["labels"], s.n_clusters
        extra = {f"prob_{k + 1}": g["probs"][:, k].astype(np.float32) for k in range(ng)}
        names = [f"cluster {k + 1}" for k in range(ng)]
        log(f"[modes] {ng} clusters on modes {sel_modes}: "
            + ", ".join(f"{int((labels == k).sum()):,}" for k in range(ng)))
    else:
        labels, edges = quantile_bins(Z[:, sel_modes[0] - 1], s.n_bins)
        ng = s.n_bins
        names = [f"bin {k + 1}" for k in range(ng)]
    max_res = s.max_res_a or (2.0 * src.apix if s.kind == "clusters" else vs.filter_res_a)
    ses, clf, info = session_3d(project, job, src, vs.diameter_a, max(max_res, 2.0 * src.apix), s.gpus, log)
    if v.find("mean.mrc"):          # the 3D sphere holds the Modes3D mean's density (ab.envelope_diameter)
        try:
            mean_, mapix_ = read_mrc(v.find("mean.mrc"))
            clf.envelope_a = ab.envelope_diameter(torch.as_tensor(mean_), mapix_, clf.p.diameter_a)
        except Exception as e_:                     # noqa: BLE001 - the particle mask's sphere then
            log(f"[modes] mean map envelope not measured ({e_!r})")
    b = ab.working_box(clf, n_acc=2, n_ft=2, log=log)
    box_a = clf.box_a
    apix = box_a / b
    A, t = P.tensors(apix, b)
    sub_info = P.subtract(clf, log)
    if P.describe():
        log(f"[modes] {P.describe()}")
    # the Modes3D job's own split where it wrote one (the rows' halves its half solves had), else as it made them
    hh = np.asarray(lat["half"])[row].astype(np.int64) if "half" in lat else row_halves(P)
    rec = reconstruct_groups(clf, P.idx(), A, t, labels, ng, hh, sym=s.sym, box=b, log=log)
    origin = P.origin_a(b, apix)
    table, maps, res_g, fsc, set_warn = [], [], [], {}, []
    for k, r in enumerate(rec):
        nk = int((labels == k).sum())
        row_ = dict(cls=k + 1, particles=nk, share=round(nk / n, 4), resolution_a=None, resolution_solvent_mask_a=None,
                    coordinates_mean=[round(float(x), 3) for x in Z[labels == k].mean(0)] if nk else None)
        if r is None:
            maps.append(None)
            res_g.append(float("nan"))
            table.append(row_)
            continue
        write_model_maps(job, r["map"], r["mask"], r["h1"], r["h2"], apix, pre=f"class{k + 1:02d}_", origin_a=origin)
        from .fscset import class_numbers, report_halves       # the FSC set + directional FSC (cFAR)
        rep = report_halves(job.out, f"class{k + 1:02d}_", r["h1"], r["h2"], r["mask"], apix, f"{job.name} {names[k]}",
                            clf.p.diameter_a, corrected=r["fsc"], resolution_a=r["resolution_a"], log=log)
        set_warn += [f"{names[k]}: {w}" for w in rep.get("warnings", [])]
        row_.update(class_numbers(rep))
        fsc[k] = r["fsc"].cpu().numpy()
        # shown at the Modes3D filter resolution, all alike: the differences the modes were sought at
        maps.append(_lowpass(r["map"], apix, max(vs.filter_res_a, 2.2 * apix)).cpu().numpy())
        res_g.append(r["resolution_a"])
        row_.update(resolution_a=round(r["resolution_a"], 2), resolution_solvent_mask_a=round(r["resolution_a"], 2))
        table.append(row_)
    fit = poses["fit"] if "fit" in poses else (poses["maxprob"] if "maxprob" in poses else np.ones(n, np.float32))
    # the poses in this job's frame (the region's for a re-centring Subtract's images): its maps and poses go together,
    # as Class3D's at such poses
    ts = t.numpy()
    extra = dict(extra, **({"copy": P.copy().astype(np.int16)} if P.copy() is not None else {}))
    _write_results(project, job, src, P.img, dict(
        rot=poses["rot"].astype(np.float32), tilt=poses["tilt"].astype(np.float32), psi=poses["psi"].astype(np.float32),
        shift_x_a=ts[:, 0].astype(np.float32), shift_y_a=ts[:, 1].astype(np.float32), half=hh.astype(np.uint8),
        fit=np.asarray(fit).astype(np.float32), cls=labels.astype(np.int16),
        **{f"mode_{k}": Z[:, k - 1].astype(np.float32) for k in range(1, K + 1)}, **extra))
    tag = f"{job.name} · {v.name} · {n:,} particles · {s.kind} · {s.sym}"
    centres = np.array([Z[labels == k].mean(0) if (labels == k).any() else np.full(K, np.nan) for k in range(ng)])
    latent_figure(job.out("latent.png"), Z.astype(np.float32), tag, labels=labels if s.kind == "clusters" else None,
                  edges=edges, comp=None if edges is None else sel_modes[0] - 1,
                  centres=centres if s.kind == "clusters" else None, names=names)
    vmask = None
    if v.find("mask.mrc"):
        vmask = upsample(torch.as_tensor(read_mrc(v.find("mask.mrc"))[0]), b).clamp(0, 1).numpy()
    pops = [r_["particles"] for r_ in table]
    if not groups_figure(job.out("map_views.png"), maps, names, pops, res_g, tag, vmask):
        set_warn.append(no_maps_warning(pops, s.kind))
        log("[modes] " + set_warn[-1])
    curves = [(names[k], fsc[k]) for k in range(ng) if k in fsc][:3]
    if curves:
        plots3d.fsc_figure(job.out("fsc.png"), curves, box_a, apix, tag)
    if s.kind == "bins":                            # the bin maps as a series as well
        frames = [job.find(f"class{k + 1:02d}_map_nomask.mrc") for k in range(ng) if rec[k] is not None]
        ok_maps = [m_ for m_ in maps if m_ is not None]
        if frames:
            write_cxc(job.out("bins.mrc")[:-4] + ".cxc", frames, surface_level(ok_maps[0], vmask))
    summ = dict(kind=s.kind, modes3d=v.name, particles=int(n), modes=sel_modes, classes=len(table), class_table=table,
                sym=s.sym, cls_base=0,         # (the table's cls: 0-based; latent.page_classes reads it)
                box=b, apix=round(apix, 4), duplicates_removed=n_dup, seconds=round(time.perf_counter() - t0, 1),
                **P.summary(apix, b, origin), subtracted=sub_info, **({"warnings": set_warn} if set_warn else {}))
    if g is not None:
        summ.update(bic=round(g["bic"], 1), cluster_means=[[round(float(x), 3) for x in m] for m in g["means"]],
                    confident=int((g["probs"].max(1) > 0.9).sum()))
    else:
        summ["bin_edges"] = [round(float(x), 4) for x in edges]
    from .refinecore import reduced_box_note, reduced_box_summary
    if any(r_ is not None for r_ in rec):           # maps below the loaded box (GPU memory): a summary warning
        reduced_box_summary(summ, reduced_box_note(clf))
    from . import validation as vl
    best_ = [r_["resolution_a"] for r_ in table if r_.get("resolution_a")]
    vl.attach(project, job, summ, log=log, resolution_a=min(best_) if best_ else None, box_a=box_a, qj=qj, pj=pj, src=src,
              img=P.img, half=hh, history=vh, fixed=True, start=vl.start_info(project, kind="no reference"),
              selection=f"FSC is selection-dependent: the groups come from coordinates of modes solved on both half sets "
                        f"together; {vl.CLASS_ADVICE}.")
    from . import modecheck
    modecheck.attach(project, job, summ, log=log)    # the clusters / bins (and modes) vs the particles' values
    log("[modes] " + ", ".join(f"{names[r_['cls'] - 1]}: {r_['particles']:,} ({r_['resolution_a']} A)" for r_ in table))
    ses.clf = clf = None             # (the local name too: release_cache below frees
    release_cache()                  # nothing while it holds the spectra)
    return summ


def _path_maps(project, job, v, vs, vsum, s, K, log, t0) -> dict:
    """ModeMaps kind "path": frames mean + sum z_k sd_k u_k at n_frames points evenly spaced along the path (the modes
    low-passed as the series), float16 MRCs path_fNN.mrc and path.cxc to play them in ChimeraX."""
    from .latent import parse_path, resample_path
    vm = vsum.get("modes") or []
    mean, apix = read_mrc(v.find("mean.mrc"))
    basis = np.stack([read_mrc(v.find(f"mode_{k:02d}.mrc"))[0] for k in range(1, K + 1)])
    basis = lowpass_modes(basis, apix, [m.get("display_res_a") or vs.filter_res_a for m in vm], vs.filter_res_a)
    sd = np.array([m["sd"] for m in vm], np.float64)
    mask = read_mrc(v.find("mask.mrc"))[0] if v.find("mask.mrc") else None
    knots = parse_path(s.path, K)
    pts = resample_path(knots, max(2, int(s.n_frames)))
    names = []
    org = map_origin(v.find("mean.mrc"))
    for f, z in enumerate(pts):
        p = job.out(f"path_f{f:02d}.mrc")
        project.write_mrc(p, (mean + np.tensordot(z * sd, basis, 1)).astype(np.float32), apix, "float16", origin_a=org)
        names.append(p)
    cxc = os.path.join(os.path.dirname(names[0]), os.path.basename(names[0]).rsplit("_f00.mrc", 1)[0] + ".cxc")
    write_cxc(cxc, names, surface_level(mean, mask))
    half_cc = [m.get("half_cc") for m in vm]
    noise = [k + 1 for k in range(K) if half_cc[k] is not None and half_cc[k] < REPRODUCIBLE
             and float(np.ptp(pts[:, k])) > 0.25]
    warnings = [f"the path moves along mode{'s' if len(noise) > 1 else ''} {', '.join(map(str, noise))}, which "
                f"{'do' if len(noise) > 1 else 'does'} not reproduce between the half sets: that part is noise"] if noise else []
    log(f"[modes] path through {len(knots)} points of {v.name}: {len(names)} frames, ChimeraX: open {os.path.basename(cxc)}")
    return dict(kind="path", modes3d=v.name, modes=list(range(1, K + 1)), n_frames=len(names),
                path_points=[[round(float(x), 4) for x in p] for p in knots],
                frames_points=[[round(float(x), 4) for x in p] for p in pts], series=[project.rel(cxc)],
                seconds=round(time.perf_counter() - t0, 1), **({"warnings": warnings} if warnings else {}))


@logged
def run_mode_maps(project, job, log=print) -> dict:
    from .jobspec import settings_of
    job = project.job(job)
    summ = mode_maps(project, job, settings_of(job, ModeMapsSettings), log=log)
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    """Modes3D key numbers: modes, filter, how many reproduce, sd of the first ones (% of the mean)."""
    from .jobspec import _n, warn_mark
    m = s.get("modes") or []
    if not m or not isinstance(m[0], dict):
        return ""
    sd = " / ".join(f"{(x.get('sd_rel_mean') or 0) * 100:.1f}" for x in m[:3])
    rep = f" · {s['reproducible']} of {len(m)} reproducible" if s.get("half_check") else ""
    from .modecheck import mark
    return f"K{len(m)} · {_n(s.get('filter_res_a'), 0)} Å{rep} · sd {sd} %" + mark(s) + warn_mark(s)


def maps_key(s: dict) -> str:
    from .jobspec import _n
    from .project import class_table
    c = class_table(s)
    if s.get("kind") in ("series", "path"):
        return s["kind"] + (f" · {s['n_frames']} frames" if s.get("kind") == "path" and s.get("n_frames") else "")
    if not c:
        return ""
    best = min((x.get("resolution_a") or float("inf")) for x in c)
    from .modecheck import mark
    return f"{s.get('kind', '')} {len(c)}" + (f" · best {_n(best, 2)} Å" if best < float("inf") else "") + mark(s)


def main(argv=None) -> int:
    """python -m celeris.modes movies ROOT JOB [JOB ...]: MP4s of finished Modes3D jobs made before they were
    (job_movies; the project's files only, nothing run on a GPU)."""
    import argparse
    from .project import Project
    ap = argparse.ArgumentParser(prog="python -m celeris.modes", description=main.__doc__)
    ap.add_argument("what", choices=["movies"])
    ap.add_argument("root")
    ap.add_argument("jobs", nargs="+")
    a = ap.parse_args(argv)
    prj = Project(a.root)
    for j in a.jobs:
        job_movies(prj, int(j) if j.isdigit() else j)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
