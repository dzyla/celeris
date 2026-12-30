# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Membranes in tomograms, without a trained network: a multi-scale Hessian sheet detector, plate voting along each
sheet (a simplified tensor voting) to bridge gaps, a hysteresis threshold and connected surfaces kept by area. In the
spirit of TomoSegMemTV (Martinez-Sanchez et al. 2014: a local differential sheet measure refined by tensor voting
(Medioni et al. 2000), then hysteresis); the code is our own.

The model. A membrane at the voxel size of a binned tomogram (~10 A) is a sheet of dense matter about `thickness_a`
thick (a lipid bilayer 40-50 A, dark in Celeris / RELION / IMOD tomograms: polarity "dark" turns it bright first).
At a scale sigma the Hessian H of the Gaussian-smoothed tomogram has, at the sheet's middle, one large negative
eigenvalue (across the sheet, eigenvector n = the normal) and two near zero (along it); a dense blob has three
negative ones, a filament two. The sheet measure

    S_sigma = sigma^2 max(0, -l3 - max(|l1|, |l2|)) w_edge,   l1 >= l2 >= l3,
    w_edge  = 1 / (1 + (|grad . n| / (sigma |l3|) / edge)^2)

is zero for blobs and filaments; w_edge removes the response a step edge (the side of a large dense object, the
edge of a carbon film) gives beside itself, where the gradient along n is large (a sheet's middle has none). For a
sheet of uniform thickness w, sigma^2 S peaks at sigma ~ 0.52 w (a Gaussian profile of standard deviation w peaks at
sqrt(2) w); the scale used is sigma = w / 2, `scales` are factors of that sigma, and S = max over the scales
(n of the best). Plate voting (bridge_a > 0): each voxel's S is spread along the plane perpendicular to its n with
an anisotropic Gaussian (sigma bridge_a in the plane, `vote_normal` x thickness / 2 across it), the normals binned
softly into N_DIRS directions d (one FFT product each); the votes V_d at a voxel form a tensor T = sum_d V_d d d^T,
and the response is its plate saliency l1 - l2 (largest minus middle eigenvalue): high where the votes agree on one
normal (a membrane, gaps up to ~bridge_a filled), low where votes of many orientations meet (noise, the inside of
dense matter). Its first eigenvector is the voted normal. Thinning (`thin`): the response is kept only where it is
not lower one voxel either way along that normal (non-maximum suppression, as for edges), so a membrane is a surface
a voxel or two thick and the noise between membranes falls apart instead of joining them into a web; the labels are
widened again by ~0.3 x the thickness. The response is in units of the tomogram's noise.

Threshold. auto: the response of a phase-randomised copy of the tomogram's centre (the same power spectrum, no
sheets made of structure) - the threshold is NULL_FACTOR x the value its top NULL_SHARE of voxels exceed (dense
cellular matter makes sheet-like pieces the noise-only copy lacks); the user's value replaces it. Membranes = connected regions above `low_frac` x threshold that reach the threshold (hysteresis),
kept when their area (half the area of their mesh: a membrane is two-sided) is at least min_area_nm2. The response
is kept (data/NNN/Membranes/<name>_response.mrc), so a new threshold re-runs only the labelling and the meshes
(`set_threshold`, seconds per tomogram).

Missing wedge. With tilts to +-60 deg about y, a sheet whose normal lies within 30 deg of z (the top and bottom of a
vesicle, a lamella's surface) has its Fourier components in the missing wedge: it is weak or absent, and nothing
here fills it in (closing a vesicle over its caps would be a shape model). Each membrane's `normal_z_share` (share
of its mesh area facing within 30 deg of z) and the job's `wedge` numbers report it.

Outputs per tomogram (same grid, voxel size and header origin as the tomogram, so ChimeraX / IMOD overlay them):
data/NNN/Membranes/<name>_labels.mrc (int16: 0 background, k = membrane k of the table), <name>_response.mrc
(float16), jobs/NNN/meshes/<name>_mKKK.obj (Wavefront OBJ, A, x y z as the map's scene coordinates), table
data/jNNN_membranes.csv (and .json): area, response, bounding box, normal_z_share.

    R = sheet_response(vol, apix=10, thickness_a=45)                  # (z, y, x) float32, on the GPU in slabs
    lab, rows = segment(R, apix=10, threshold=t, low=0.5 * t, min_area_nm2=2000)
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import pathmap
from . import gpu
from .project import logged

N_DIRS = 24                     # plate voting: normal directions (Fibonacci points on the half sphere)
DIR_KAPPA = 6.0                 # soft binning of a normal into them: weight exp(kappa ((n . d)^2 - 1))
NULL_SHARE = 2e-4               # auto threshold: the null's (phase-randomised copy's) top share of voxels above it
NULL_FACTOR = 1.5               # ... times this: structure that is not membrane (dense cytoplasm, protein layers)
                                # also gives sheet-like pieces the noise-only copy does not have. Measured (thin, 45 A):
                                # S. pombe TS_026 crop vs its membrane annotation, factor 1 / 1.5 / 2: voxel precision
                                # 0.03 / 0.30 / 0.73, recall 0.51 / 0.23 / 0.12 (20 A); HIV VLPs (thickness 90 A)
                                # factor 1 / 1.5: labelled voxels near annotated shells 0.64 / 0.88, shells found 26 /
                                # 18 of 47
NULL_CROP = 192                 # ... computed on the tomogram's central crop of at most this many voxels per axis
WEDGE_COS = math.cos(math.radians(30.0))    # a normal within 30 deg of z: in the missing wedge (tilts to +-60 deg)
GOLD_UNIT_DENOISED = 1 / math.sqrt(2)   # a Denoise job's tomogram is in units of one raw half's noise (denoise.py):
                                        # the raw full tomogram's noise is 1 / sqrt(2) of them - the level the gold-bead
                                        # test (gold_sd) is measured against (sheet_response noise_sd)
BYTES_PER_VOXEL = 260           # GPU memory per slab voxel (filters, eigen-analysis, voting): sizes the slabs


# ------------------------------------------------------------------------------------------------ filters
def _kernels(sigma: float, dev):
    """1D Gaussian kernels for cross-correlation (conv3d): smoothing, first and second derivative (sum 1; slope 1 on
    a ramp; curvature 1 on x^2 / 2)."""
    r = max(1, int(math.ceil(4 * sigma)))
    u = torch.arange(-r, r + 1, device=gpu.exact_device(dev), dtype=torch.float64)    # (float64: the CPU on MPS)
    g0 = torch.exp(-u * u / (2 * sigma * sigma))
    g0 = g0 / g0.sum()
    g1 = u * g0                                       # correlation: sum_u w(u) f(x + u) = f'(x)
    g1 = g1 / (u * g1).sum()
    g2 = (u * u / sigma ** 4 - 1 / sigma ** 2) * g0
    g2 = g2 - g0 * g2.sum()
    g2 = g2 / (0.5 * u * u * g2).sum()
    return [k.float().to(dev) for k in (g0, g1, g2)], r


def _filt(x: torch.Tensor, k: torch.Tensor, r: int, axis: int) -> torch.Tensor:
    """x (Z, Y, X) cross-correlated with the 1D kernel k along axis (0 z, 1 y, 2 x), edges replicated."""
    shape = [1, 1, 1, 1, 1]
    shape[2 + axis] = k.numel()
    pad = [0, 0, 0, 0, 0, 0]
    pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
    t = torch.nn.functional.pad(x[None, None], pad, mode="replicate")
    return torch.nn.functional.conv3d(t, k.view(shape))[0, 0]


def eig_sym3(a, b, c, d, e, f):
    """Eigenvalues l1 >= l2 >= l3 of the symmetric 3 x 3 [[a, d, e], [d, b, f], [e, f, c]] (element-wise tensors,
    closed form: the trigonometric solution of the characteristic cubic) and the unit eigenvector of l3 (the cross
    product of two rows of H - l3 I with the largest norm)."""
    q = (a + b + c) / 3
    p1 = d * d + e * e + f * f
    a0, b0, c0 = a - q, b - q, c - q
    p2 = a0 * a0 + b0 * b0 + c0 * c0 + 2 * p1
    p = torch.sqrt(p2 / 6).clamp_min(1e-20)
    det = (a0 * (b0 * c0 - f * f) - d * (d * c0 - f * e) + e * (d * f - b0 * e)) / (p * p * p)
    phi = torch.acos((det / 2).clamp(-1, 1)) / 3
    l1 = q + 2 * p * torch.cos(phi)
    l3 = q + 2 * p * torch.cos(phi + 2 * math.pi / 3)
    l2 = 3 * q - l1 - l3
    # rows of M = H - l3 I
    r0 = (a - l3, d, e)
    r1 = (d, b - l3, f)
    r2 = (e, f, c - l3)

    def cross(u, v):
        return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    best, bn = None, None
    for u, v in ((r0, r1), (r0, r2), (r1, r2)):
        w = cross(u, v)
        n2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
        if best is None:
            best, bn = list(w), n2
        else:
            m = n2 > bn
            best = [torch.where(m, w[i], best[i]) for i in range(3)]
            bn = torch.where(m, n2, bn)
    s = torch.rsqrt(bn.clamp_min(1e-30))
    return l1, l2, l3, (best[0] * s, best[1] * s, best[2] * s)       # vector (x, y, z) components


def hessian_sheet(x: torch.Tensor, sigmas_vox, edge: float = 0.5):
    """Sheet measure S (Z, Y, X) and its normal (nx, ny, nz) of a bright-sheet volume x (Z, Y, X) on its device, the
    maximum over the scales sigmas_vox (voxels) of sigma^2 max(0, -l3 - max(|l1|, |l2|)) w_edge. Gaussian
    derivatives as products in Fourier space (one transform of x, edges replicated beyond 4 sigma: no wrap-around)."""
    r = max(1, int(math.ceil(4 * max(sigmas_vox))))
    Z, Y, X = x.shape
    xp = torch.nn.functional.pad(x[None, None], (r, r, r, r, r, r), mode="replicate")[0, 0]
    shp = xp.shape
    Fx = torch.fft.rfftn(xp)
    del xp
    dev = x.device
    wz = 2 * math.pi * torch.fft.fftfreq(shp[0], device=dev)[:, None, None]
    wy = 2 * math.pi * torch.fft.fftfreq(shp[1], device=dev)[None, :, None]
    wx = 2 * math.pi * torch.fft.rfftfreq(shp[2], device=dev)[None, None, :]
    w2 = wz * wz + wy * wy + wx * wx
    S = torch.zeros_like(x)
    N = torch.zeros((3,) + tuple(x.shape), device=dev, dtype=torch.float16)
    crop = (slice(r, r + Z), slice(r, r + Y), slice(r, r + X))

    def back(F, fac):
        return torch.fft.irfftn(F * fac, shp)[crop].contiguous()
    for sg in sigmas_vox:
        FG = Fx * torch.exp(-0.5 * sg * sg * w2)
        xx, yy, zz = back(FG, -wx * wx), back(FG, -wy * wy), back(FG, -wz * wz)
        xy, xz, yz = back(FG, -wx * wy), back(FG, -wx * wz), back(FG, -wy * wz)
        if edge > 0:
            gx, gy, gz = back(FG, 1j * wx), back(FG, 1j * wy), back(FG, 1j * wz)
        del FG
        l1, l2, l3, (nx, ny, nz) = eig_sym3(xx, yy, zz, xy, xz, yz)
        del xx, yy, zz, xy, xz, yz
        s = (-l3 - torch.maximum(l1.abs(), l2.abs())).clamp_min(0) * (sg * sg)
        if edge > 0:
            gn = (gx * nx + gy * ny + gz * nz).abs()
            ratio = gn / (sg * l3.abs()).clamp_min(1e-12) / edge
            s = s / (1 + ratio * ratio)
            del gx, gy, gz, gn, ratio
        del l1, l2, l3
        m = s > S
        S = torch.where(m, s, S)
        for i, comp in enumerate((nx, ny, nz)):
            N[i] = torch.where(m, comp.half(), N[i])
        del s, m, nx, ny, nz
    return S, N


def fib_dirs(n: int) -> np.ndarray:
    """n unit vectors spread over the half sphere z >= 0 (Fibonacci lattice): directions of normals (sign-free)."""
    i = np.arange(n) + 0.5
    z = 1 - i / n                                     # z in (0, 1]
    r = np.sqrt(1 - z * z)
    phi = i * math.pi * (3 - math.sqrt(5))
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def plate_vote(S: torch.Tensor, N: torch.Tensor, sigma_in: float, sigma_n: float, n_dirs: int = N_DIRS,
               kappa: float = DIR_KAPPA) -> tuple[torch.Tensor, torch.Tensor]:
    """Voting along the sheets: for each direction d (n_dirs over the half sphere), the share w_d of S whose normal
    is near d (soft bins, sum 1) convolved with a Gaussian of sigma_in in the plane perpendicular to d and sigma_n
    along d (voxels; zero-padded, no wrap-around): V_d(x) = the support at x from sheets of normal d through x. The
    votes form a tensor T = sum_d V_d d d^T; its plate saliency l1 - l2 (largest minus middle eigenvalue) is high
    where one normal dominates (a membrane) and low where votes of many orientations meet (noise, dense blobs), and
    its first eigenvector is the voted normal. Returns (saliency, normal (3, Z, Y, X) float16)."""
    dev = S.device
    p = int(math.ceil(3 * sigma_in))
    Z, Y, X = S.shape
    shp = (Z + 2 * p, Y + 2 * p, X + 2 * p)
    kz = torch.fft.fftfreq(shp[0], device=dev)[:, None, None]
    ky = torch.fft.fftfreq(shp[1], device=dev)[None, :, None]
    kx = torch.fft.rfftfreq(shp[2], device=dev)[None, None, :]
    k2 = kx * kx + ky * ky + kz * kz
    D = torch.as_tensor(fib_dirs(n_dirs), device=dev, dtype=torch.float32)
    nx, ny, nz = N[0].float(), N[1].float(), N[2].float()

    def w(d):
        return torch.exp(kappa * ((nx * d[0] + ny * d[1] + nz * d[2]) ** 2 - 1))
    tot = torch.zeros_like(S)
    for d in D:
        tot += w(d)
    Sn = S / tot.clamp_min(1e-12)
    del tot
    T = torch.zeros((6, Z, Y, X), device=dev)          # xx yy zz xy xz yz
    buf = torch.zeros(shp, device=dev)
    for d in D:
        buf[p:p + Z, p:p + Y, p:p + X] = Sn * w(d)
        F = torch.fft.rfftn(buf)
        kd = kx * d[0] + ky * d[1] + kz * d[2]
        F *= torch.exp(-2 * math.pi ** 2 * (sigma_n ** 2 * kd * kd + sigma_in ** 2 * (k2 - kd * kd)))
        V = torch.fft.irfftn(F, shp)[p:p + Z, p:p + Y, p:p + X].clamp_min(0)
        del F, kd
        dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
        for c, f in enumerate((dx * dx, dy * dy, dz * dz, dx * dy, dx * dz, dy * dz)):
            T[c].add_(V, alpha=f)
        del V
    del buf, Sn, nx, ny, nz
    # eigen-analysis of -T: its smallest eigenvalue is -l1, with T's first eigenvector
    m1, m2, m3, (vx, vy, vz) = eig_sym3(-T[0], -T[1], -T[2], -T[3], -T[4], -T[5])
    del T
    sal = (m2 - m3).clamp_min(0)                       # l1 - l2
    Nv = torch.stack([vx.half(), vy.half(), vz.half()])
    return sal, Nv


def ridge_thin(S: torch.Tensor, N: torch.Tensor, chunk: int = 32) -> torch.Tensor:
    """Non-maximum suppression across the sheet: S kept where it is not lower than S one voxel either way along the
    voxel's normal N (nx, ny, nz; trilinear), else 0 - a membrane becomes a surface one or two voxels thick, and the
    noise between membranes falls apart into small pieces instead of a web that the hysteresis connects."""
    Z, Y, X = S.shape
    dev = S.device
    src = S[None, None]
    out = torch.zeros_like(S)
    sc = torch.tensor([2.0 / max(X - 1, 1), 2.0 / max(Y - 1, 1), 2.0 / max(Z - 1, 1)], device=dev)
    gy, gx = torch.meshgrid(torch.arange(Y, device=dev, dtype=torch.float32),
                            torch.arange(X, device=dev, dtype=torch.float32), indexing="ij")
    for z0 in range(0, Z, chunk):
        z1 = min(Z, z0 + chunk)
        gz = torch.arange(z0, z1, device=dev, dtype=torch.float32)[:, None, None].expand(z1 - z0, Y, X)
        base = torch.stack([gx.expand(z1 - z0, Y, X), gy.expand(z1 - z0, Y, X), gz], -1)       # (x, y, z) voxels
        n = torch.stack([N[0, z0:z1].float(), N[1, z0:z1].float(), N[2, z0:z1].float()], -1)
        s = S[z0:z1]
        keep = torch.ones_like(s, dtype=torch.bool)
        for sgn in (1.0, -1.0):
            g = ((base + sgn * n) * sc - 1)[None]
            nb = torch.nn.functional.grid_sample(src, g, mode="bilinear", padding_mode="border",
                                                 align_corners=True)[0, 0]
            keep &= s >= nb
            del g, nb
        out[z0:z1] = torch.where(keep, s, torch.zeros_like(s))
        del base, n, keep
    return out


# ------------------------------------------------------------------------------------------------ response
@dataclass
class ResponseParams:
    thickness_a: float = 45.0
    scales: tuple = (0.7, 1.0, 1.4)
    polarity: str = "dark"
    bridge_a: float = 40.0
    vote_normal: float = 0.5
    edge: float = 0.5
    lowpass_a: float = 0.0
    clip: float = 3.0
    gold_sd: float = 5.0
    thin: bool = True


def robust_scale(v: np.ndarray) -> tuple[float, float]:
    """(median, 1.4826 x MAD) of a sample of a volume."""
    st = max(1, int(round((v.size / 2e6) ** (1 / 3))))
    smp = np.asarray(v[::st, ::st, ::st], np.float32).ravel()
    smp = smp[np.isfinite(smp)]
    med = float(np.median(smp))
    mad = float(np.median(np.abs(smp - med))) * 1.4826
    return med, (mad if mad > 0 else float(smp.std()) or 1.0)


def _lowpass(x: torch.Tensor, res_a: float, apix: float) -> torch.Tensor:
    """Gaussian low-pass: half amplitude at res_a."""
    sig = 0.1874 * res_a / apix                      # (sigma of the real-space Gaussian, as filterOf in the page)
    (g0, _, _), r = _kernels(sig, x.device)
    for ax in range(3):
        x = _filt(x, g0, r, ax)
    return x


def sheet_response(vol, apix: float, p: ResponseParams | None = None, dev=None, log=None, norm=None,
                   noise_sd: float | None = None) -> np.ndarray:
    """The membrane response (Z, Y, X) float32 of a tomogram (array or memory-mapped MRC data, (z, y, x)): normalised
    by its robust noise level, polarity applied, Hessian sheet measure, plate voting; in z slabs sized from
    engine.gpu_free (halos: the filters' and the voting's reach; on a full GPU cut in y and x too: response_blocks).
    norm: (median, sd) to use (a null copy: the tomogram's own). noise_sd: the noise level when it is known and the
    robust sd is not it (a denoised tomogram, in the raw halves' noise units: GOLD_UNIT_DENOISED) - the gold test is then gold_sd x max(sd, noise_sd), as on the
    raw tomogram; there the robust sd is the structure's spread, and membranes were taken for beads."""
    from .engine import _host_available, gpu_free
    p = p or ResponseParams()
    dev = dev or gpu.default()
    nz, ny, nx = vol.shape
    med, sd = norm or robust_scale(vol)
    gold_x = p.gold_sd * max(1.0, float(noise_sd or 0.0) / sd)     # (in units of sd, as x below)
    sign = -1.0 if p.polarity == "dark" else 1.0
    sig = [f * p.thickness_a / 2 / apix for f in p.scales]
    h1 = int(math.ceil(4 * max(sig))) + (int(math.ceil(0.75 * p.lowpass_a / apix)) if p.lowpass_a else 0)
    s_in = p.bridge_a / apix if p.bridge_a > 0 else 0.0
    h2 = int(math.ceil(3 * s_in)) if s_in else 0
    zs, ys, xs = response_blocks((nz, ny, nx), h1 + h2, h2, gpu_free(dev) if gpu.is_gpu(dev) else
                                 int(min(6e9, 0.5 * _host_available())))
    out = np.zeros((nz, ny, nx), np.float32)
    H = h1 + h2
    starts = [(z0, y0, x0) for z0 in range(0, nz, zs) for y0 in range(0, ny, ys) for x0 in range(0, nx, xs)]
    nsl = len(starts)
    for k, (z0, y0, x0) in enumerate(starts):
        z1, y1, x1 = min(nz, z0 + zs), min(ny, y0 + ys), min(nx, x0 + xs)
        a, b = max(0, z0 - H), min(nz, z1 + H)
        ya, yb, xa, xb = max(0, y0 - H), min(ny, y1 + H), max(0, x0 - H), min(nx, x1 + H)
        x = torch.as_tensor(np.asarray(vol[a:b, ya:yb, xa:xb], np.float32), device=dev)
        x = (x - med) * (sign / sd)
        if p.lowpass_a:
            x = _lowpass(x, p.lowpass_a, apix)
        bad = None
        if p.gold_sd > 0:                             # gold beads and their streaks: far beyond the noise
            sm = _lowpass(x, 2.5 * apix, apix)
            bad = sm.abs() > gold_x
            del sm
            if bool(bad.any()):
                rr = int(math.ceil(p.thickness_a / apix))
                bad = torch.nn.functional.max_pool3d(bad[None, None].float(), 2 * rr + 1, 1, rr)[0, 0] > 0
            else:
                bad = None
        if p.clip > 0:
            x = x.clamp(-p.clip, p.clip)
        S, N = hessian_sheet(x, sig, p.edge)
        del x
        if bad is not None:
            S = torch.where(bad, torch.zeros_like(S), S)
            del bad
        if s_in:
            S, N = plate_vote(S, N, s_in, p.vote_normal * p.thickness_a / 2 / apix)
        if p.thin:
            S = ridge_thin(S, N)
        del N
        out[z0:z1, y0:y1, x0:x1] = S[z0 - a:z1 - a, y0 - ya:y1 - ya, x0 - xa:x1 - xa].cpu().numpy()
        del S
        if log is not None and nsl > 1:
            log(f"  slab {k + 1} of {nsl} (z {z0}-{z1}" + (f", y {y0}-{y1}, x {x0}-{x1}" if ys < ny or xs < nx else "")
                + ")")
    return out


def response_blocks(shape, halo: int, pad: int, budget: float) -> tuple[int, int, int]:
    """The blocks (z, y, x voxels, halos not counted) sheet_response works in: z slabs of whole planes when the
    smallest (one plane + its halos of `halo` planes either side) fits the budget (bytes, BYTES_PER_VOXEL each, the
    planes padded by `pad` + 1 voxels per side for the voting), as many planes as fit; else blocks cut in y and x too
    (the same halo on every cut side), the largest cube-like core that fits."""
    nz, ny, nx = shape
    per = (ny + 2 * pad + 2) * (nx + 2 * pad + 2) * BYTES_PER_VOXEL
    zs = int(budget // per) - 2 * halo
    if zs >= 1:
        return min(nz, zs), ny, nx

    def cost(c):
        cz, cy, cx = min(nz, c), min(ny, c), min(nx, c)
        h = lambda c_, n: 2 * halo if c_ < n else 0                                   # noqa: E731
        return ((cz + 2 * halo) * (cy + h(cy, ny) + 2 * pad + 2) * (cx + h(cx, nx) + 2 * pad + 2) * BYTES_PER_VOXEL)
    lo, hi = 1, max(shape)
    if cost(1) > budget:
        raise MemoryError(f"the membrane response needs {cost(1) / 1e9:.1f} GB for its smallest block (halos of "
                          f"{halo} voxels), {budget / 1e9:.1f} GB free: a coarser voxel or a thinner membrane")
    while lo < hi:
        c = (lo + hi + 1) // 2
        lo, hi = (c, hi) if cost(c) <= budget else (lo, c - 1)
    return min(nz, lo), min(ny, lo), min(nx, lo)


def phase_randomised(v: np.ndarray, seed: int = 0) -> np.ndarray:
    """A copy with the same amplitude spectrum and random phases (Hermitian: real)."""
    rng = np.random.default_rng(seed)
    F = np.fft.rfftn(np.asarray(v, np.float32) - float(np.mean(v)))
    R = np.fft.rfftn(rng.standard_normal(v.shape).astype(np.float32))
    R /= np.maximum(np.abs(R), 1e-12)
    return np.fft.irfftn(np.abs(F) * R, v.shape, axes=(0, 1, 2)).astype(np.float32)


def central_crop(v, n: int = NULL_CROP):
    sl = tuple(slice(max(0, s // 2 - n // 2), max(0, s // 2 - n // 2) + min(s, n)) for s in v.shape)
    return np.asarray(v[sl], np.float32)


def border_margin(shape, apix: float, p: ResponseParams) -> tuple:
    """Voxels left out at each face: the largest filter's reach (replicated edges make edge sheets there) and 2 % of
    the axis (the tapered edge of a back-projection)."""
    r = int(math.ceil(2 * max(p.scales) * p.thickness_a / 2 / apix))
    return tuple(max(r, int(0.02 * n)) for n in shape)


def null_threshold(vol, apix: float, p: ResponseParams, dev=None, norm=None, share: float = NULL_SHARE) -> float:
    """The auto threshold: the response value a phase-randomised copy of the tomogram's centre exceeds in `share` of
    its voxels (inside the border margin). The copy is made of the clipped tomogram (as the response sees it), so
    gold beads do not lend it their power."""
    from dataclasses import replace
    med, sd = norm or robust_scale(vol)
    c = (central_crop(vol) - med) / sd
    if p.clip > 0:
        c = np.clip(c, -p.clip, p.clip)
    r = sheet_response(phase_randomised(c), apix, replace(p, gold_sd=0.0), dev, norm=(0.0, 1.0))
    m = border_margin(r.shape, apix, p)
    r = r[m[0]:r.shape[0] - m[0], m[1]:r.shape[1] - m[1], m[2]:r.shape[2] - m[2]]
    return NULL_FACTOR * float(np.quantile(r, 1 - share)) if r.size else float("inf")


# ------------------------------------------------------------------------------------------------ surfaces
def surface_nets(f: np.ndarray, level: float = 0.5):
    """Isosurface of f (Z, Y, X) at level by naive surface nets: one vertex per cell whose corners change sign (the
    mean of its edges' crossings), one quad (two triangles) per grid edge that changes sign, around the 4 cells
    sharing it, wound so the normal points from inside (f > level) out. Returns vertices (V, 3) in voxels (x, y, z)
    and triangles (T, 3). Pad f with outside values for a closed surface. Memory goes with the surface, not the box
    (cells by linear index: a membrane across a whole tomogram's bounding box)."""
    f = np.asarray(f, np.float32) - level
    Z, Y, X = f.shape
    cdim = np.array([Z - 1, Y - 1, X - 1], np.int64)
    lin = lambda c: (c[:, 0] * cdim[1] + c[:, 1]) * cdim[2] + c[:, 2]
    cells, pts, quads = [], [], []
    for ax in range(3):                                # edges along axis ax (0 z, 1 y, 2 x)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        a, b = f[tuple(lo)], f[tuple(hi)]
        ch = (a > 0) != (b > 0)
        idx = np.argwhere(ch)                          # edge start (z, y, x)
        if not len(idx):
            continue
        av, bv = a[ch], b[ch]
        del ch
        t = av / (av - bv)
        pt = idx.astype(np.float64)
        pt[:, ax] += t                                 # crossing (z, y, x)
        o = [q for q in range(3) if q != ax]           # the two other axes
        for du in (0, 1):
            for dv in (0, 1):
                c = idx.copy()
                c[:, o[0]] -= du
                c[:, o[1]] -= dv
                ok = (c[:, o[0]] >= 0) & (c[:, o[1]] >= 0) & (c[:, o[0]] < cdim[o[0]]) & \
                     (c[:, o[1]] < cdim[o[1]]) & (c[:, ax] < cdim[ax])
                cells.append(lin(c[ok]))
                pts.append(pt[ok])
        # quads: edges with all 4 cells inside the grid
        u, v = o
        ok = (idx[:, u] >= 1) & (idx[:, v] >= 1) & (idx[:, u] <= f.shape[u] - 2) & (idx[:, v] <= f.shape[v] - 2) & \
             (idx[:, ax] < cdim[ax])
        e = idx[ok]
        flip = av[ok] > 0                              # inside at the low end: normal along +ax
        cyc = []
        for du, dv in ((1, 1), (0, 1), (0, 0), (1, 0)):
            c = e.copy()
            c[:, u] -= du
            c[:, v] -= dv
            cyc.append(lin(c))
        quads.append((cyc, flip, ax, u, v))
    if not cells:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    cells = np.concatenate(cells)
    pts = np.concatenate(pts)
    uc, inv = np.unique(cells, return_inverse=True)
    n = np.bincount(inv, minlength=len(uc)).astype(np.float64)
    verts = np.stack([np.bincount(inv, weights=pts[:, k], minlength=len(uc)) for k in range(3)], 1) / n[:, None]
    tris = []
    for cyc, flip, ax, u, v in quads:
        ids = np.stack([np.searchsorted(uc, c) for c in cyc], 1)           # (E, 4) around the edge
        found = np.stack([uc[np.minimum(i, len(uc) - 1)] == c for i, c in zip(ids.T, cyc)], 1).all(1)
        ids, fl = ids[found], flip[found]
        # (u, v) cycle (+u+v, +v, 0, +u)-offsets: counter-clockwise about +ax when (ax, u, v) is right-handed
        right = (ax, u, v) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        # axes are (z, y, x) here and the output is (x, y, z): that mirror reverses the winding once more
        fwd = fl != right
        q = np.where(fwd[:, None], ids, ids[:, ::-1])
        tris.append(q[:, [0, 1, 2]])
        tris.append(q[:, [0, 2, 3]])
    T = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
    return verts[:, ::-1].copy(), T                    # (x, y, z)


def mesh_area(V: np.ndarray, T: np.ndarray) -> float:
    if not len(T):
        return 0.0
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def mesh_normals_z(V: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per triangle: area and |n_z| of its normal."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cr = np.cross(b - a, c - a)
    nrm = np.linalg.norm(cr, axis=1)
    return 0.5 * nrm, np.abs(cr[:, 2]) / np.maximum(nrm, 1e-12)


def write_obj(path: str, V: np.ndarray, T: np.ndarray, name: str = ""):
    """Wavefront OBJ (text, UTF-8: a series name may hold any character): vertices, then 1-based
    triangles."""
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(f"# Celeris membrane {name}: {len(V)} vertices, {len(T)} triangles, A\n")
        if name:
            fh.write(f"o {name}\n")
        np.savetxt(fh, V, fmt="v %.1f %.1f %.1f")
        np.savetxt(fh, T + 1, fmt="f %d %d %d")
    pathmap.replace(tmp, path)


def _component_mesh(lab: np.ndarray, k: int, sl, apix: float, origin):
    """The mesh of label k in its bounding box (smoothed by one voxel, level 0.5), vertices in A (x, y, z: voxel i at
    origin + i apix, as ChimeraX places the map)."""
    from scipy import ndimage
    sub = (lab[sl] == k).astype(np.float32)
    sub = np.pad(sub, 2)
    sub = ndimage.gaussian_filter(sub, 0.8)
    V, T = surface_nets(sub, 0.5)
    off = np.array([sl[2].start - 2, sl[1].start - 2, sl[0].start - 2], np.float64)
    return (V + off) * apix + np.asarray(origin, np.float64), T


def segment(R: np.ndarray, apix: float, threshold: float, low: float, min_area_nm2: float, margin=(0, 0, 0),
            origin=(0.0, 0.0, 0.0), thickness_a: float = 45.0, with_meshes: bool = True, thin: bool = True):
    """Hysteresis + connected surfaces of a response: regions above `low` that reach `threshold` (6-connected, or
    26-connected for a thinned response: `thin`, whose labels are then widened by about a third of the thickness),
    kept when their mesh area / 2 is at least min_area_nm2, numbered by area (largest first). Returns the label
    volume (int16), the table rows and the meshes {k: (V, T)} (A)."""
    from scipy import ndimage
    work = R.copy() if any(margin) else R
    if any(margin):
        mz, my, mx = margin
        work[:mz], work[R.shape[0] - mz:] = 0, 0
        work[:, :my], work[:, R.shape[1] - my:] = 0, 0
        work[:, :, :mx], work[:, :, R.shape[2] - mx:] = 0, 0
    keep = work >= low
    if low <= 0:                                     # (the zeroed border and zero response are never a membrane)
        keep &= work > 0
    lab, n = ndimage.label(keep, np.ones((3, 3, 3), bool) if thin else None)
    if not n:
        return np.zeros(R.shape, np.int16), [], {}
    seeds = np.zeros(n + 1, bool)
    seeds[lab[work >= threshold]] = True             # regions that reach the threshold
    seeds[0] = False
    cnt = np.bincount(lab.ravel(), minlength=n + 1)
    # area estimate before meshing: voxels / thickness of the kept band (generous: no mesh for the many small ones)
    est = cnt * apix ** 3 / (apix if thin else max(thickness_a, apix)) / 100.0
    cand = np.flatnonzero(seeds & (est >= 0.3 * min_area_nm2))
    objs = ndimage.find_objects(lab)
    if thin and len(cand):                             # a surface a voxel or two thick: widen it towards the
        ok = np.zeros(n + 1, bool)                     # membrane's thickness (the larger keep shared voxels)
        ok[cand] = True
        lab[~ok[lab]] = 0
        rad = max(1, int(round(0.3 * thickness_a / apix)))
        g = np.mgrid[-rad:rad + 1, -rad:rad + 1, -rad:rad + 1]
        ball = (g ** 2).sum(0) <= rad * rad + 1e-6
        for k in cand[np.argsort(-cnt[cand])]:
            sl = tuple(slice(max(0, q.start - rad), min(dim, q.stop + rad)) for q, dim in zip(objs[k - 1], lab.shape))
            sub = lab[sl]
            sub[ndimage.binary_dilation(sub == k, ball) & (sub == 0)] = k
            objs[k - 1] = sl
    rows, meshes, keep = [], {}, []
    for k in cand:
        sl = objs[k - 1]
        V, T = _component_mesh(lab, k, sl, apix, origin)
        area = mesh_area(V, T) / 2 / 100.0             # nm^2, one side
        if area < min_area_nm2:
            continue
        ta, nzv = mesh_normals_z(V, T)
        m = lab[sl] == k
        vals = R[sl][m]
        keep.append(k)
        rows.append(dict(old=int(k), area_nm2=round(area, 1), voxels=int(m.sum()),
                         response_mean=round(float(vals.mean()), 3), response_max=round(float(vals.max()), 3),
                         normal_z_share=round(float(ta[nzv > WEDGE_COS].sum() / max(ta.sum(), 1e-9)), 3),
                         bbox_a=[round(float(origin[0] + sl[2].start * apix), 1),
                                 round(float(origin[1] + sl[1].start * apix), 1),
                                 round(float(origin[2] + sl[0].start * apix), 1),
                                 round(float(origin[0] + (sl[2].stop - 1) * apix), 1),
                                 round(float(origin[1] + (sl[1].stop - 1) * apix), 1),
                                 round(float(origin[2] + (sl[0].stop - 1) * apix), 1)]))
        if with_meshes:
            meshes[int(k)] = (V, T)
    order = np.argsort([-r["area_nm2"] for r in rows])
    rows = [rows[i] for i in order]
    lut = np.zeros(n + 1, np.int16)
    out_meshes = {}
    for new, r in enumerate(rows, 1):
        lut[r["old"]] = new
        if r["old"] in meshes:
            out_meshes[new] = meshes[r["old"]]
        r["membrane"] = new
        del r["old"]
    return lut[lab], rows, out_meshes


# ------------------------------------------------------------------------------------------------ MembraneSegment job
@dataclass
class MembraneSegmentSettings:
    thickness_a: float = 45.0           # membrane thickness (Å): a lipid bilayer is 40-50 Å thick at a binned
                                        # tomogram's resolution; the Hessian scales follow it. A membrane with a
                                        # protein layer on it is thicker: HIV VLPs (bilayer + Gag, ~90 Å dark band)
                                        # 0 of 47 shells found at 45 Å, 20 of 47 at 90 Å
                                        # (records/benchmarks/untraced-rel-044.md)
    scales: tuple = (0.7, 1.0, 1.4)     # Hessian scales, as factors of thickness_a / 2 (the scale at which a sheet
                                        # of that width answers best); the best scale is kept per voxel
    polarity: str = "dark"              # dark: membranes darker than the solvent (Celeris, RELION and IMOD
                                        # tomograms: dense matter dark); bright: the other way
    lowpass_a: float = 0.0              # low-pass the tomogram first (Å, half amplitude; 0: none)
    bridge_a: float = 40.0              # plate voting: each voxel's sheet response is spread this far (Å, a
                                        # Gaussian's sigma) along its own plane, bridging gaps; 0: off
    edge: float = 0.5                   # step-edge suppression: lower is stricter about responses beside the edge
                                        # of a large dense object (0: off)
    thin: bool = True                   # thin the response to the middle of each sheet (non-maximum suppression
                                        # along its normal) before the threshold: noise between membranes falls
                                        # apart instead of joining them into a web
    threshold: float = 0.0              # response threshold (noise units); 0: automatic, from a phase-randomised
                                        # copy of the tomogram (the threshold changes on the job's page later)
    low_frac: float = 0.5               # hysteresis: regions above low_frac x threshold that reach the threshold
    min_area_nm2: float = 2000.0        # smallest membrane kept (nm², one side; a vesicle of 50 nm diameter has
                                        # 7,900 nm², of which the missing wedge leaves about 2 / 3)
    series: str = ""                    # tilt series to segment (names, comma-separated); empty: all
    meshes: bool = True                 # a surface mesh (Wavefront .obj, Å) of each membrane
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one


INPUT_TYPES = ("TomoReconstruct", "Denoise", "TomoDewedge")   # (Denoise / TomoDewedge of a TomoReconstruct job: its
                                                                # denoised / wedge-filled tomograms)


def _params(s) -> ResponseParams:
    return ResponseParams(thickness_a=float(s.thickness_a), scales=tuple(float(x) for x in s.scales),
                          polarity=s.polarity, bridge_a=float(s.bridge_a), edge=float(s.edge),
                          lowpass_a=float(s.lowpass_a), thin=bool(getattr(s, "thin", True)))


def check_settings(s: MembraneSegmentSettings):
    """The settings' refusals (make, and an edit of a queued job: scheduler._settings_checks)."""
    if s.polarity not in ("dark", "bright"):
        raise ValueError("polarity: dark or bright")
    if not s.scales or any(float(x) <= 0 for x in s.scales):
        raise ValueError("scales: positive factors of thickness_a / 2")
    if s.thickness_a <= 0:
        raise ValueError("thickness_a must be positive")
    if not 0 < float(s.low_frac) <= 1:              # (0: every voxel joined the zeroed border into one membrane)
        raise ValueError("low_frac: a fraction of the threshold above 0 and at most 1")


def membrane_job(project, tomograms, s: MembraneSegmentSettings, label: str = ""):
    from .jobspec import params_of
    from .tomojobs import ensure_types
    ensure_types()
    j = project.job(tomograms)
    if j.type not in INPUT_TYPES or (j.type in ("Denoise", "TomoDewedge") and not j.params.get("tomograms")):
        raise ValueError(f"MembraneSegment: tomograms must come from a Reconstruct tomograms job or a Denoise / "
                         f"TomoDewedge job of "
                         f"one, not {j.name}")
    check_settings(s)
    return project.new_job("MembraneSegment", dict(params_of(s), tomograms=j.id), [j],
                           label or f"{s.thickness_a:g}A")


def input_tomograms(project, job) -> list[dict]:
    """The tomograms a MembraneSegment job segments: per series its name, index, path, voxel size, the largest
    tilt angle (the wedge) and the alignment frame's z offset."""
    from .tomo_io import TiltSeriesSet
    j = project.job(job)
    src = project.job(int(j.params["tomograms"]))
    den = None
    if src.type in ("Denoise", "TomoDewedge"):       # its denoised / filled tomograms, on its TomoReconstruct's series
        den, src = src, project.job(int(src.params["tomograms"]))
    ts = TiltSeriesSet.load(project, src)
    want = [x.strip() for x in str(j.params.get("series") or "").split(",") if x.strip()]
    out = []
    for i, ser in enumerate(ts.series):
        t = ser.get("tomogram") or {}
        if not t.get("path") or (want and ser["name"] not in want):
            continue
        r = ts.rows(i)
        tilt = np.asarray(ts.tilts["tilt_deg"], np.float64)[r]
        en = np.asarray(ts.tilts["enabled"], bool)[r]
        mt = float(np.nanmax(np.abs(tilt[en]))) if en.any() else 60.0
        path, apix = project.abs(t["path"]), float(t.get("apix") or 0)
        if den is not None:
            path = os.path.join(den.data_path, "Tomograms", f"{ser['name']}.mrc")
            if not os.path.exists(path):
                continue
            apix = 0.0                                  # (from the file: a Denoise job may work on a coarser grid)
        out.append(dict(name=ser["name"], ts=i, path=path, apix=apix, max_tilt=mt,
                        z_offset_a=float(t.get("z_offset_a") or 0.0), job=(den or src).name,
                        noise_sd=GOLD_UNIT_DENOISED if den is not None else None,
                        filled=den is not None and den.type == "TomoDewedge"))
    if want:
        missing = sorted(set(want) - {o["name"] for o in out})
        if missing:
            raise ValueError(f"no tomogram of {', '.join(missing)} in {(den or src).name}")
    return out


def label_z_offset(project, job, name: str) -> float | None:
    """The z offset (Å) of the alignment frame a MembraneSegment job's labels of series `name` lie in: the tomogram it
    segmented (its series table, `z_offset_a`; jobs made before it was stored: its input's series record), None when
    neither is known. A consumer on another reconstruction of the series (another z offset, same extent) places the
    labels with this offset, not its own (they moved by the difference)."""
    return label_z_offsets(project, job, [name]).get(name)


def label_z_offsets(project, job, names=None) -> dict:
    """label_z_offset of several series: {name: z offset or None}, the job's table read once (and its inputs at most
    once, for series the table does not hold it for)."""
    j = project.job(job)
    out = {}
    for x in _per_from_files(j):
        if (names is None or x.get("name") in names) and x.get("z_offset_a") is not None:
            out[x["name"]] = float(x["z_offset_a"])
    missing = [n for n in (names or ()) if n not in out]
    if missing:
        try:
            for t in input_tomograms(project, j):
                if t["name"] in missing and t.get("z_offset_a") is not None:
                    out[t["name"]] = float(t["z_offset_a"])
        except (KeyError, ValueError, OSError):
            pass
    return {n: out.get(n) for n in (names if names is not None else out)}


def _paths(job, name: str) -> dict:
    d = os.path.join(job.data_path, "Membranes")
    return dict(dir=d, response=os.path.join(d, f"{name}_response.mrc"), labels=os.path.join(d, f"{name}_labels.mrc"),
                meshes=os.path.join(job.path, "meshes"))


def _read(path: str):
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        v = np.asarray(m.data, np.float32)
        apix = float(m.voxel_size.x) or 1.0
        o = m.header.origin
        origin = (float(o.x), float(o.y), float(o.z))
    return v, apix, origin


def _write_labels(path: str, lab: np.ndarray, apix: float, origin):
    import mrcfile
    tmp = path + f".tmp{os.getpid()}.mrc"
    with mrcfile.new(tmp, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(lab, np.int16))
        m.voxel_size = apix
        m.header.origin.x, m.header.origin.y, m.header.origin.z = origin
    pathmap.replace(tmp, path)


def wedge_missing(normals_x, normals_z, max_tilt: float) -> np.ndarray:
    """Normals whose Fourier direction falls in the missing wedge of tilts to +-max_tilt about y."""
    return np.degrees(np.arctan2(np.abs(normals_z), np.abs(normals_x))) > max_tilt


def _segment_series(project, job, t: dict, R: np.ndarray, apix: float, origin, s: MembraneSegmentSettings,
                    threshold: float, auto: float | None, log=print) -> dict:
    """Labels, meshes and table rows of one tomogram at a threshold (the cheap part, also for set_threshold)."""
    p = _params(s)
    t0 = time.perf_counter()
    lab, rows, meshes = segment(R, apix, threshold, s.low_frac * threshold, s.min_area_nm2,
                                margin=border_margin(R.shape, apix, p), origin=origin, thickness_a=s.thickness_a,
                                with_meshes=s.meshes, thin=p.thin)
    P = _paths(job, t["name"])
    _write_labels(P["labels"], lab, apix, origin)
    if os.path.isdir(P["meshes"]):
        for f in os.listdir(P["meshes"]):
            if re.fullmatch(re.escape(t["name"]) + r"_m\d{3,}\.obj", f):   # (not TS_more's)
                os.remove(os.path.join(P["meshes"], f))
    wedge_area = vis_area = 0.0
    for r in rows:
        k = r["membrane"]
        r["series"] = t["name"]
        if t.get("filled"):                          # (a TomoDewedge input: its missing wedge is predicted density)
            r["wedge_filled"] = True
        if k in meshes:
            V, T = meshes[k]
            os.makedirs(P["meshes"], exist_ok=True)
            fn = f"{t['name']}_m{k:03d}.obj"
            write_obj(os.path.join(P["meshes"], fn), V, T, f"{t['name']} membrane {k}")
            r["mesh"] = f"meshes/{fn}"
            a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
            cr = np.cross(b - a, c - a)
            ar = 0.5 * np.linalg.norm(cr, axis=1)
            miss = wedge_missing(cr[:, 0], cr[:, 2], t["max_tilt"])
            r["wedge_share"] = round(float(ar[miss].sum() / max(ar.sum(), 1e-9)), 3)
            wedge_area += float(ar[miss].sum())
            vis_area += float(ar[~miss].sum())
    area = float(sum(r["area_nm2"] for r in rows))
    log(f"[{job.name}] {t['name']}: {len(rows)} membranes, {area:,.0f} nm² at threshold {threshold:.3g}"
        f"{' (auto)' if auto is not None and abs(threshold - auto) < 1e-12 else ''} ({time.perf_counter() - t0:.1f} s)")
    return dict(name=t["name"], ts=t["ts"], wedge_filled=bool(t.get("filled")), membranes=len(rows),
                z_offset_a=None if t.get("z_offset_a") is None else float(t["z_offset_a"]),   # (the labels' frame)
                area_nm2=round(area, 1), threshold=round(threshold, 5),
                auto_threshold=None if auto is None else round(auto, 5), max_tilt=round(t["max_tilt"], 1),
                wedge_area_share=round(wedge_area / max(wedge_area + vis_area, 1e-9), 3), rows=rows)


def _write_table(project, job, per: list[dict]):
    rows = [r for x in per for r in x["rows"]]
    cols = ["series", "membrane", "area_nm2", "voxels", "response_mean", "response_max", "normal_z_share",
            "wedge_share", "bbox_a", "mesh"]
    p = job.out("membranes.csv")
    with open(p + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols[:8] + ["x0_a", "y0_a", "z0_a", "x1_a", "y1_a", "z1_a", "mesh"])
        for r in rows:
            w.writerow([r.get(c, "") for c in cols[:8]] + list(r.get("bbox_a") or [""] * 6) + [r.get("mesh", "")])
    pathmap.replace(p + ".tmp", p)
    q = job.out("membranes.json")
    with open(q + ".tmp", "w", encoding="utf-8") as f:
        json.dump(dict(series=[{k: v for k, v in x.items() if k != "rows"} for x in per], membranes=rows), f)
    pathmap.replace(q + ".tmp", q)


def _wedge_note(per: list[dict]) -> str:
    """What the membranes in the missing wedge are: absent from a tomogram, predicted in a wedge-filled one."""
    where = (f"membranes whose normal lies in the missing wedge (within "
             f"{90 - min((x['max_tilt'] for x in per), default=60):.0f}° of z in the xz plane: vesicle tops and bottoms, "
             "lamella surfaces)")
    if any(x.get("wedge_filled") for x in per):
        return (f"the input is wedge-filled (TomoDewedge): {where} are the network's prediction, not measured density - "
                "their part of each membrane's area and mesh (wedge_share, wedge_area_share) is predicted; measure "
                "areas on the raw or denoised tomograms")
    return f"{where} are weak or absent and are not filled in"


def _summary(per: list[dict], s, seconds: float | None, warnings: list[str], old: dict | None = None) -> dict:
    n = sum(x["membranes"] for x in per)
    area = sum(x["area_nm2"] for x in per)
    summ = dict(old or {})
    summ.update(tomograms=len(per), membranes=n, area_nm2=round(area, 1), thickness_a=s.thickness_a,
                wedge_filled=any(x.get("wedge_filled") for x in per),
                membranes_per_tomogram=round(n / max(1, len(per)), 1),
                series=[{k: v for k, v in x.items() if k != "rows"} for x in per][:200], warnings=warnings,
                wedge_note=_wedge_note(per))
    if seconds is not None:
        summ["seconds"] = round(seconds, 1)
        summ["seconds_per_tomogram"] = round(seconds / max(1, len(per)), 1)
    return summ


@logged
def run_membrane_segment(project, job, log=print) -> dict:
    from .jobspec import settings_of
    from . import progress
    from .engine import cap_memory
    job = project.job(job)
    s = settings_of(job, MembraneSegmentSettings)
    p = _params(s)
    dev = gpu.default()
    cap_memory(dev)
    tomos = input_tomograms(project, job)
    if not tomos:
        raise ValueError(f"{job.params.get('tomograms')}: no tomograms to segment")
    t_all = time.time()
    per, warnings = [], []
    steps = progress.Steps(len(tomos), "tomograms", log=log, tag=f"[{job.name}]", last=True)
    thresholds = dict(job.params.get("thresholds") or {})
    for i, t in enumerate(tomos):
        t0 = time.perf_counter()
        v, apix, origin = _read(t["path"])
        if t["apix"] and abs(apix - t["apix"]) > 1e-3 * t["apix"]:
            warnings.append(f"{t['name']}: the file's voxel size {apix:g} Å differs from the job's {t['apix']:g} Å")
        if apix > 0.6 * s.thickness_a:
            warnings.append(f"{t['name']}: voxels of {apix:g} Å are too coarse for {s.thickness_a:g} Å membranes")
        norm = robust_scale(v)
        R = sheet_response(v, apix, p, dev, log=log, norm=norm, noise_sd=t.get("noise_sd"))
        t1 = time.perf_counter()
        auto = null_threshold(v, apix, p, dev, norm=norm)
        del v
        P = _paths(job, t["name"])
        os.makedirs(P["dir"], exist_ok=True)
        from .maputil import write_mrc
        from .project import fits_float16
        write_mrc(P["response"], R, apix, "float16" if fits_float16(R) else "float32", origin_a=origin)
        thr = float(thresholds.get(t["name"]) or s.threshold or auto)
        log(f"[{job.name}] {t['name']}: response {R.shape[2]} x {R.shape[1]} x {R.shape[0]} at {apix:g} Å in "
            f"{t1 - t0:.1f} s, automatic threshold {auto:.3g} ({time.perf_counter() - t1:.1f} s)")
        x = _segment_series(project, job, t, R, apix, origin, s, thr, auto, log)
        x["seconds"] = round(time.perf_counter() - t0, 1)
        per.append(x)
        try:
            from .plots_tomo import membrane_figure
            lab = _read(P["labels"])[0].astype(np.int16)
            membrane_figure(job.out(f"membranes_{t['name']}.png"), _read(t["path"])[0], lab, apix,
                            title=f"{job.name} · {t['name']}", sub=f"{x['membranes']} membranes, "
                            f"{x['area_nm2']:,.0f} nm² · central slices")
        except Exception as e:                       # a figure never fails a job
            log(f"[{job.name}] figure: {e!r}")
        del R
        steps(i + 1)
    _write_table(project, job, per)
    project.set_params(job, auto_thresholds={x["name"]: x["auto_threshold"] for x in per}, membranes_rev=1)
    summ = _summary(per, s, time.time() - t_all, warnings)
    project.set_status(job, "finished", summ)
    return summ


def _per_from_files(job) -> list[dict]:
    p = job.find("membranes.json")
    if not p:
        return []
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    rows = d.get("membranes") or []
    per = d.get("series") or []
    for x in per:
        x["rows"] = [r for r in rows if r.get("series") == x["name"]]
    return per


_THR_LOCKS: dict = {}
_THR_LOCK = threading.Lock()


def set_threshold(project, job, threshold: float | None, series: str | None = None, log=None) -> dict:
    """A new threshold on the stored responses of one series (or all): labels, meshes, table and summary again, the
    same job (params thresholds {name: value}, membranes_rev + 1). threshold None or 0: back to automatic. One change
    at a time per job (a thread lock and a flock on data/NNN/.membranes.lock): two at once each read the table and
    wrote it back whole - one series' change and one revision were lost."""
    j = project.job(job)
    path = os.path.join(j.data_path, ".membranes.lock")
    with _THR_LOCK:
        tl = _THR_LOCKS.setdefault(path, threading.Lock())
    with tl:
        os.makedirs(j.data_path, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            from . import flocks as fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
            return _set_threshold(project, job, threshold, series, log)
        finally:
            os.close(fd)


def _set_threshold(project, job, threshold: float | None, series: str | None = None, log=None) -> dict:
    from .jobspec import settings_of
    j = project.job(job)
    if j.type != "MembraneSegment":
        raise ValueError(f"{j.name} is not a MembraneSegment job")
    if j.status != "finished":
        raise ValueError(f"{j.name} is {j.status}: the threshold changes once it has finished")
    s = settings_of(j, MembraneSegmentSettings)
    per = _per_from_files(j)
    names = [x["name"] for x in per]
    if series is not None and series not in names:
        raise ValueError(f"{j.name} has no series {series!r}")
    tomos = {t["name"]: t for t in input_tomograms(project, j)}
    thresholds = dict(j.params.get("thresholds") or {})
    autos = dict(j.params.get("auto_thresholds") or {})
    log = log or (lambda m: project.log(j, m) if hasattr(project, "log") else None)
    t0 = time.time()
    for k, x in enumerate(per):
        if series is not None and x["name"] != series:
            continue
        auto = autos.get(x["name"]) or x.get("auto_threshold")
        thr = float(threshold) if threshold else float(s.threshold or auto)
        if threshold:
            thresholds[x["name"]] = float(threshold)
        else:
            thresholds.pop(x["name"], None)
        P = _paths(j, x["name"])
        R, apix, origin = _read(P["response"])
        t = tomos.get(x["name"]) or dict(name=x["name"], ts=x["ts"], max_tilt=x.get("max_tilt", 60.0))
        if x.get("z_offset_a") is not None:          # (the frame it was segmented in: kept when its input file is gone
            t = dict(t, z_offset_a=x["z_offset_a"])  # or its record changed)
        y = _segment_series(project, j, t, R, apix, origin, s, thr, auto, log=lambda m: None)
        y["seconds"] = x.get("seconds")
        per[k] = y
    _write_table(project, j, per)
    project.set_params(j, thresholds=thresholds, membranes_rev=int(j.params.get("membranes_rev") or 1) + 1)
    summ = _summary(per, s, None, (project.summary_of(j) or {}).get("warnings") or [], old=project.summary_of(j))
    summ["threshold_changed_s"] = round(time.time() - t0, 1)
    project.write_summary(j, summ)
    return summ


# ------------------------------------------------------------------------------------------------ the page's data
def page_info(project, job, ts: int) -> dict | None:
    """What the tomogram page shows of a MembraneSegment job for series ts: its membranes, threshold (and the
    automatic one), the response's range for the slider; None for other jobs."""
    j = project.job(job)
    if j.type != "MembraneSegment":
        return None
    per = _per_from_files(j)
    x = next((x for x in per if x["ts"] == ts), None)
    if x is None:
        return dict(job=j.name, rev=int(j.params.get("membranes_rev") or 0), series=None)
    return dict(job=j.name, rev=int(j.params.get("membranes_rev") or 0), series=x["name"], threshold=x["threshold"],
                auto_threshold=x.get("auto_threshold"), membranes=x["rows"], area_nm2=x["area_nm2"],
                wedge_area_share=x.get("wedge_area_share"), max_tilt=x.get("max_tilt"),
                user=x["name"] in (j.params.get("thresholds") or {}))


def _view_labels(project, job, name: str, head: dict):
    """The label volume on the page's view volume of the tomogram (head: tomoview.view_volume's header - bin f, file
    shape and voxel; view voxel i covers file voxels i f .. i f + f - 1), nearest label by position in the alignment
    frame (voxel i at (i - n // 2) apix), so labels on a coarser grid (a binned Denoise input) land in place; cached
    per threshold revision."""
    j = project.job(job)
    rev = int(j.params.get("membranes_rev") or 0)
    P = _paths(j, name)
    f = int(head["bin"])
    nf, af = [int(x) for x in head["file_shape"]], float(head["apix_file"])
    nv = [int(x) for x in head["shape"]]
    key = f"{name}_b{f}_{'x'.join(map(str, nv))}_r{rev}"
    c = os.path.join(P["dir"], "view", key + ".npy")
    if os.path.exists(c) and os.path.getmtime(c) >= os.path.getmtime(P["labels"]):
        return np.load(c, mmap_mode="r")
    import mrcfile
    with mrcfile.mmap(P["labels"], permissive=True, mode="r") as m:
        al = float(m.voxel_size.x) or af
        nl = m.data.shape
        ix = [np.clip(np.round(((np.arange(v) * f + (f - 1) / 2) - n // 2) * af / al + l // 2).astype(int), 0, l - 1)
              for v, n, l in zip(nv, nf, nl)]
        lab = np.asarray(m.data[ix[0]][:, ix[1]][:, :, ix[2]], np.int16)
    os.makedirs(os.path.dirname(c), exist_ok=True)
    for old in os.listdir(os.path.dirname(c)):
        if re.fullmatch(re.escape(name) + r"_b\d+_[\dx]+_r\d+\.npy", old) and old != os.path.basename(c):
            try:
                os.remove(os.path.join(os.path.dirname(c), old))
            except OSError:
                pass
    tmp = f"{c}.{os.getpid()}_{threading.get_ident()}.part.npy"   # (two requests at once: each its own file)
    np.save(tmp, lab)
    pathmap.replace(tmp, c)
    return lab


PALETTE = [(60, 207, 224), (242, 179, 61), (229, 72, 77), (63, 179, 127), (157, 122, 229), (236, 131, 90),
           (91, 141, 239), (209, 107, 165), (139, 195, 74), (192, 161, 107)]      # tomoview.js CAT


def slice_png(project, job, ts: int, axis: str, index: int, thick: int, head: dict) -> bytes:
    """The membranes in one plane of the page's view volume (as tomoview.slice_png: axis z an xy plane, y xz, x yz
    transposed), RGBA: each membrane its colour, the rest transparent; thick: any membrane within the slab."""
    import io
    from PIL import Image
    x = page_info(project, job, ts)
    if not x or not x.get("series"):
        raise FileNotFoundError("no membranes of this series")
    lab = _view_labels(project, job, x["series"], head)
    ax = {"z": 0, "y": 1, "x": 2}[axis]
    n = lab.shape[ax]
    index = int(min(max(index, 0), n - 1))
    h = max(0, int(thick) // 2)
    sl = [slice(None)] * 3
    sl[ax] = slice(max(0, index - h), min(n, index + h + 1))
    a = np.asarray(lab[tuple(sl)]).max(ax)
    if axis == "x":
        a = a.T
    pal = np.zeros((len(PALETTE) + 1, 4), np.uint8)
    pal[1:, :3] = PALETTE
    pal[1:, 3] = 255
    rgba = pal[np.where(a > 0, (a - 1) % len(PALETTE) + 1, 0)]
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def points(project, job, ts: int, n: int = 40000, origin_view=None) -> dict:
    """Up to n points on the membranes of a series for the 3D view: voxel centres of each membrane's labels
    (sampled in proportion to its size, at least 200 each), in Å of the alignment frame (as the picks: voxel i at
    (i - n // 2) apix + z offset), with their membrane number."""
    x = page_info(project, job, ts)
    if not x or not x.get("series"):
        return dict(n=0)
    j = project.job(job)
    import mrcfile
    P = _paths(j, x["series"])
    c = os.path.join(P["dir"], "view", f"{x['series']}_pts_r{x['rev']}_{n}.npz")
    if os.path.exists(c) and os.path.getmtime(c) >= os.path.getmtime(P["labels"]):
        z = np.load(c)
        return dict(n=int(len(z["lab"])), xyz=np.round(z["xyz"], 1).tolist(), lab=z["lab"].tolist())
    with mrcfile.mmap(P["labels"], permissive=True, mode="r") as m:
        lab = np.asarray(m.data)
        apix = float(m.voxel_size.x) or 1.0
    t = next((t for t in input_tomograms(project, j) if t["name"] == x["series"]), {})
    zoff = float(t.get("z_offset_a") or 0.0)
    nz, ny, nx = lab.shape
    idx = np.flatnonzero(lab)
    rng = np.random.default_rng(0)
    if len(idx) > n:
        idx = np.sort(rng.choice(idx, n, replace=False))
    zz, yy, xx = np.unravel_index(idx, lab.shape)
    L = lab.ravel()[idx]
    xyz = np.c_[(xx - nx // 2) * apix, (yy - ny // 2) * apix, (zz - nz // 2) * apix + zoff].astype(np.float32)
    os.makedirs(os.path.dirname(c), exist_ok=True)
    np.savez(c + ".part.npz", xyz=xyz, lab=L.astype(np.int16))
    pathmap.replace(c + ".part.npz", c)
    return dict(n=int(len(L)), xyz=np.round(xyz, 1).tolist(), lab=L.astype(int).tolist())
