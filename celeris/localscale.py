# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Local scale of a map and maps modified by it, after OccuPy (Forsberg, Shah & Burt 2023,
doi:10.1038/s41467-023-41478-1): VolumeTools operations local_scale / amplify / attenuate, for viewing a map and
building into it by eye. A modified map holds no information its input lacks; it is not for refinement, FSC or
validation (measured: no gain as a map, as alignment references, for model
refinement or for docking).

The estimate (the paper's "occupancy mode", its eqs. 2-9):

  - the map is low-passed at `lp_a` (so that a resolution difference between regions does not read as a scale
    difference; the paper's synthetic test used 8 A);
  - S_i = max over a radial kernel V_i of the low-passed values / the full scale, clamped to [0, 1];
  - the kernel: a ball of k voxels across, k = the smallest odd integer larger than 2 lp_a / d (d the voxel size);
  - the full scale: the largest, over a sparse set of regions W_j (20^3 regions of 12^3 voxels spread evenly over the
    box), of the tau-th percentile of the low-passed values in that region; tau = tau_n, the positive root of
    x^n + x - 1 = 0 with n the number of voxels in the kernel (the percentile whose chance of being reached by the
    largest of n samples equals itself);
  - the solvent: a Gaussian fitted to the main peak of the map's histogram; the confidence C(v) of a voxel value v is
    the share of the histogram at v that the solvent Gaussian does not explain (the paper's eq. 20 as the ratio of the
    observed to the solvent model's probability, written here as 1 - solvent / observed, clamped to [0, 1]); values at
    or below the solvent peak get 0, and C does not decrease above it.

Modifications of a map F (the paper's eqs. 12, 13, 21, 23):

  - amplification: F x (C x min(S^(1/gamma - 1), cap) + 1 - C); gamma -> inf is the inverse filter F / S; `cap` is
    the largest factor any voxel gets (the paper has no cap: its confidence alone guards the solvent);
  - attenuation: F x (C x S^(gamma - 1) + 1 - C) (without the paper's noise refill, eq. 25).

kernel_a (> 0) sets the ball's diameter in A instead (k = the smallest odd integer larger than kernel_a / d). Without
the solvent guard (solvent_guard False) C is 1 everywhere: every voxel is modified, the solvent's noise too.

Computed on a grid binned to about lp_a / 3 per voxel (the low-passed map loses nothing there) and brought back to
the map's grid by trilinear interpolation; regions W_j and the kernel keep their size in A (12 voxels of `region_ref_a`
= 1 A: the paper's default at about 1 A per voxel). Each voxel's scale is relative to the map's own best region: two
half maps get two estimates, each from its own voxels only.

A local scale multiplies a region by a smooth factor. It cannot add information: a correlation, FSC or Q-score inside
a region where the factor is constant does not change. What it can change: the relative weight of regions (one
contour level for the whole map, a model refinement's density term, a reference's share of a particle's likelihood).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .voltools import fourier_resize

LP_A = 8.0              # low-pass of the map the scale is estimated from (A)
REGIONS = 20            # regions W_j along each axis (20^3 = 8000)
REGION_VOXELS = 12      # a region's edge (voxels of REGION_REF_A)
REGION_REF_A = 1.0      # (the paper's default region: 12^3 voxels at about 1 A per voxel)
GAMMA = 2.0             # gamma of the modifications (VolumeTools scale_gamma; the record's choice for maps)
CAP = 5.0               # amplification: largest factor of any voxel
BIN_PER_LP = 3.0        # the estimate's grid: lp_a / BIN_PER_LP per voxel (never finer than the map's)
HIST_BINS = 512


def tau_n(n: int) -> float:
    """The positive real root of x^n + x - 1 = 0 (the paper's eq. 8)."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid ** n + mid - 1 > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def kernel_size(lp_a: float, apix: float) -> int:
    """k: the smallest odd integer larger than 2 lp_a / apix (the paper's eq. 9)."""
    k = int(math.floor(2 * lp_a / apix)) + 1
    return k if k % 2 else k + 1


def ball_offsets(k: int) -> list[tuple[int, int, int]]:
    """Offsets of the radial kernel of k voxels across: |o| <= (k - 1) / 2."""
    r = (k - 1) / 2
    R = int(math.floor(r))
    return [(z, y, x) for z in range(-R, R + 1) for y in range(-R, R + 1) for x in range(-R, R + 1)
            if z * z + y * y + x * x <= r * r + 1e-6]


def max_filter_ball(x: torch.Tensor, k: int) -> torch.Tensor:
    """Maximum of x over a ball of k voxels across about each voxel (outside the box: -inf). Line maxima along the last
    axis of every needed half-width, then the maximum of their shifts over the ball's (z, y) offsets."""
    r = (k - 1) / 2
    R = int(math.floor(r))
    if R < 1:
        return x.clone()
    n0, n1, n2 = x.shape
    xp = F.pad(x[None, None], (R,) * 6, value=float("-inf"))[0, 0]         # (n0 + 2R, n1 + 2R, n2 + 2R)
    lines = {}
    pairs = []
    for dz in range(-R, R + 1):
        for dy in range(-R, R + 1):
            q = r * r - dz * dz - dy * dy
            if q < -1e-6:
                continue
            w = int(math.floor(math.sqrt(max(q, 0.0)) + 1e-6))
            pairs.append((dz, dy, w))
            lines.setdefault(w, None)
    a, b = xp.shape[0], xp.shape[1]
    flat = xp.reshape(a * b, 1, -1)
    for w in lines:
        m = F.max_pool1d(flat, 2 * w + 1, stride=1)                        # centre j + w
        lines[w] = m.reshape(a, b, -1)[:, :, R - w:R - w + n2]
    del flat
    out = torch.full_like(x, float("-inf"))
    for dz, dy, w in pairs:
        torch.maximum(out, lines[w][R + dz:R + dz + n0, R + dy:R + dy + n1], out=out)
    return out


def full_scale(x: torch.Tensor, tau: float, region: int, n_regions: int = REGIONS) -> float:
    """The largest tau-th percentile of x over n_regions^3 cubes of `region` voxels spread evenly over the box."""
    n = x.shape[0]
    region = max(2, min(int(region), n))
    starts = torch.unique(torch.round(torch.linspace(0, n - region, n_regions)).long()).to(x.device)
    o = torch.arange(region, device=x.device)
    iz = (starts[:, None] + o[None]).reshape(-1)
    s = len(starts)
    # (s, region) along each axis -> (s^3, region^3) values
    v = x[iz][:, iz][:, :, iz].reshape(s, region, s, region, s, region).permute(0, 2, 4, 1, 3, 5).reshape(s ** 3, -1)
    kth = max(1, min(v.shape[1], int(math.ceil(tau * v.shape[1]))))
    return float(v.float().kthvalue(kth, dim=1).values.max())


def solvent_confidence(x: torch.Tensor, bins: int = HIST_BINS, exclude: torch.Tensor | None = None) -> tuple:
    """(confidence function of a value, solvent (mean, sd)). The solvent Gaussian: centred at the histogram's mode, its
    sd from the values below the mode (the solvent's side of the main peak), its height matched at the mode; voxels with
    exclude > 0.5 are left out of the fit only (the paper's optional solvent definition). C(v) = 1 - solvent(v) /
    observed(v), clamped to [0, 1], 0 at or below the mode, never decreasing above it."""
    v = x.reshape(-1).float()
    if exclude is not None:
        v = v[(exclude.reshape(-1) <= 0.5)]
    lo, hi = float(v.min()), float(v.max())
    if not hi > lo:
        return (lambda y: torch.zeros_like(y)), (lo, 0.0)
    h = torch.histc(v, bins=bins, min=lo, max=hi)
    w = (hi - lo) / bins
    centres = lo + (torch.arange(bins, device=v.device, dtype=torch.float32) + 0.5) * w
    hs = F.avg_pool1d(h[None, None], 5, stride=1, padding=2, count_include_pad=False)[0, 0]
    im = int(hs.argmax())
    mu = float(centres[im])
    below = v[v < mu]
    sd = float(torch.sqrt(((below - mu) ** 2).mean())) if len(below) > 10 else float(v.std())
    sd = max(sd, w)
    g = torch.exp(-0.5 * ((centres - mu) / sd) ** 2)
    amp = float(hs[im]) / max(float(g[im]), 1e-12)
    # the observed histogram of the whole map (the solvent fit may have left voxels out)
    hall = torch.histc(x.reshape(-1).float(), bins=bins, min=lo, max=hi)
    scale_all = float(hall.sum()) / max(float(h.sum()), 1.0)
    hall = F.avg_pool1d(hall[None, None], 5, stride=1, padding=2, count_include_pad=False)[0, 0]
    c = (1.0 - amp * scale_all * g / hall.clamp_min(1e-12)).clamp(0, 1)
    c[centres <= mu] = 0.0
    c = torch.cummax(c, 0).values

    def conf(y: torch.Tensor) -> torch.Tensor:
        i = ((y.float() - lo) / w).floor().long().clamp(0, bins - 1)
        return c.to(y.device)[i]

    return conf, (mu, sd)


def _lowpass(x: torch.Tensor, apix: float, lp_a: float) -> torch.Tensor:
    """Low-pass at lp_a with a cosine edge one shell wide either side."""
    n = x.shape[0]
    k = torch.fft.fftfreq(n, device=x.device) * n
    kz = torch.arange(n // 2 + 1, device=x.device, dtype=torch.float32)
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    kc = n * apix / lp_a
    f = (0.5 + 0.5 * torch.cos(math.pi * ((kk - kc + 1) / 2).clamp(0, 1)))
    return torch.fft.irfftn(torch.fft.rfftn(x.float()) * f, s=x.shape)


def _upsample(s: torch.Tensor, n: int) -> torch.Tensor:
    """A map on an m^3 grid (fourier_resize's frame: centre voxel m // 2 <-> n // 2) at the n^3 grid's voxels."""
    m = s.shape[0]
    if m == n:
        return s
    i = torch.arange(n, device=s.device, dtype=torch.float32)
    j = (i - n // 2) * (m / n) + m // 2                                     # coordinate on the m grid
    u = 2 * j / (m - 1) - 1                                                  # align_corners=True normalisation
    gz, gy, gx = torch.meshgrid(u, u, u, indexing="ij")
    grid = torch.stack([gx, gy, gz], -1)[None]
    return F.grid_sample(s[None, None].float(), grid, mode="bilinear", padding_mode="border",
                         align_corners=True)[0, 0]


def estimate(x: torch.Tensor, apix: float, lp_a: float = LP_A, tau: float | None = None,
             n_regions: int = REGIONS, region_a: float = REGION_VOXELS * REGION_REF_A,
             exclude: torch.Tensor | None = None, binned: bool = True, kernel_a: float = 0.0,
             solvent_guard: bool = True) -> dict:
    """The local scale of map x (n^3, A per voxel apix). Returns dict(scale (n^3, [0, 1]), confidence (n^3, [0, 1]),
    full (the full-scale value), tau, k (kernel voxels across, on the estimate's grid), apix_est, solvent (mean, sd),
    lp_a). exclude: voxels left out of the solvent fit only. kernel_a: the kernel's diameter (A; 0: 2 lp_a, the
    paper's rule). solvent_guard False: confidence 1 everywhere."""
    if not lp_a > 0:
        raise ValueError("the local scale's low-pass must be positive (A)")
    x = x.float()
    n = x.shape[0]
    lpm = _lowpass(x, apix, lp_a)
    m = n
    if binned:
        m = min(n, max(16, 2 * int(math.ceil(n * apix * BIN_PER_LP / lp_a / 2))))
    xe = fourier_resize(lpm, m) if m != n else lpm
    ap = apix * n / m
    k = kernel_size(lp_a, ap) if not kernel_a or kernel_a <= 0 else kernel_size(kernel_a / 2.0, ap)
    nv = len(ball_offsets(k))
    t = tau_n(nv) if tau is None else float(tau)
    full = full_scale(xe, t, int(round(region_a / ap)), n_regions)
    if not full > 0:
        raise ValueError("the map has no positive full scale (empty or inverted map)")
    mx = max_filter_ball(xe, k)
    s = (mx / full).clamp(0, 1)
    s = _upsample(s, n).clamp(0, 1)
    conf, solv = solvent_confidence(lpm, exclude=exclude)
    c = conf(lpm) if solvent_guard else torch.ones_like(lpm)
    return dict(scale=s, confidence=c, full=full, tau=t, k=k, n_kernel=nv, apix_est=ap, solvent=solv, lp_a=lp_a)


def amplify_factor(est: dict, gamma: float = GAMMA, cap: float = CAP) -> torch.Tensor:
    """The voxel factor of amplification: C x min(S^(1/gamma - 1), cap) + 1 - C (gamma = inf: 1 / S)."""
    s, c = est["scale"], est["confidence"]
    e = -1.0 if not math.isfinite(gamma) else 1.0 / gamma - 1.0
    f = s.clamp_min(1e-6).pow(e).clamp(max=cap)
    return c * f + (1.0 - c)


def attenuate_factor(est: dict, gamma: float = GAMMA) -> torch.Tensor:
    """The voxel factor of attenuation: C x S^(gamma - 1) + 1 - C."""
    s, c = est["scale"], est["confidence"]
    return c * s.pow(gamma - 1.0) + (1.0 - c)


def modify(x: torch.Tensor, apix: float, mode: str = "amplify", gamma: float = GAMMA, cap: float = CAP,
           est: dict | None = None, source: torch.Tensor | None = None, **kw) -> tuple:
    """(modified map, estimate): x times the factor of `mode` (amplify / attenuate). The scale is estimated from
    `source` (default x: e.g. the unsharpened map while x is its sharpened version) unless `est` is given."""
    if est is None:
        est = estimate(x if source is None else source, apix, **kw)
    if mode == "amplify":
        f = amplify_factor(est, gamma, cap)
    elif mode == "attenuate":
        f = attenuate_factor(est, gamma)
    else:
        raise ValueError(f"mode {mode!r}: amplify or attenuate")
    return x.float() * f, est
