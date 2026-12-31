# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Local resolution from two half maps (blocres / RELION LocalRes style), on the GPU.

At points of a grid (stride px) inside the mask, both half maps are cut out in a cube of window_a and multiplied by a
smooth (Hann) sphere; the FSC of the two windows, shell by shell, crosses 0.143 at the local resolution (linear
interpolation between shells; from shell 2, two shells in a row below: window_crossing, FIRST_SHELL / SUSTAIN), and
each measured point takes the median of its 3 x 3 x 3 neighbours (SMOOTH_POINTS). The coarse grid is interpolated to
every voxel. Checked on synthetic half maps whose
resolution changes across the box (tests/test_localres.py: each region within 6% of its true resolution;
with a window of 5x the resolution the estimate is 5-7% too fine, at 6-7x 2-3%).

    localres(h1, h2, mask, apix, res_global) -> dict(map (b^3, A), filtered (b^3), window_a, stride, stats)

Estimates are approximate windowed FSCs, without randomized-phase correction. Windows smaller than 6x the measured
global resolution are withheld (NaN map, stats.assessed=False); shell brackets describe frequency discretization,
not calibrated confidence intervals. Weighted mean removal makes estimates insensitive to constant map offsets.

A coarse map on a fine grid whose default window does not fit memory_mb is measured on the half maps Fourier-cropped
to BIN_SAMPLES pixels per global resolution and interpolated back (stats binned_box); a window given that does not
fit returns unassessed with a note (NoRoom), never an error.

Near Nyquist: an estimate is clamped at Nyquist (2 apix), and the shells next to it are few; values within NYQUIST_BOUND
(1.1) x Nyquist are bounds, not measurements (stats at_bound: their share of the mask, nyquist_bound_a: the bound).

The window: about 7x the global resolution (at least 20 px and 20 A): smaller windows give noisier FSC curves (few
Fourier voxels per shell), larger ones average over a bigger region. Its surface reads coarser than its interior: a
window centred on the edge of density holds solvent noise too (a phantom whose core is 3.2 A everywhere, window 20 px:
5.5 / 4.2 / 3.3 / 2.9 A at 2-4 / 4-6 / 6-9 / > 9 px inside a tight mask), so small weak protrusions can read a few A
worse than the density around them. Multiplying the windows by the mask lessened it (4.6 / 3.8 / 3.2 / 2.9 A) but not
away, and is not done (a mask that cuts density correlates the halves at its edge). The filtered map is the average of the half
maps low-passed at each voxel to its local resolution (blend of maps low-passed at a ladder of resolutions).

Beyond the mask (beyond=True, the default): windows are measured too where the half maps hold density outside the
mask (BEYOND_*), and the solvent reads the window's size; the statistics stay those of the mask. With every
voxel outside the mask at the median instead, the weak, flexible density a refinement's mask leaves out was
filtered and sharpened at the median resolution: the "scattered" flexible parts of localres_filtered.mrc.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

from . import gpu
from .maputil import kgrid3
import torch.nn.functional as F

NYQUIST_BOUND = 1.1     # local values within this x Nyquist are bounds (the voxel is at or near Nyquist), not measured
# Beyond the mask: the windows are also measured wherever the half maps' average, low-passed to BEYOND_LOWPASS_A (or 3 x
# the global resolution), stands BEYOND_Z robust sd above the solvent outside the mask, and BEYOND_GROW_A around it;
# other points (solvent) read the coarsest value a window can measure (its size), not the median. A refinement's
# automatic mask leaves out the weakest, most flexible density: before, those voxels were given the median local
# resolution and the local filter sharpened them at it. Our complex (Refine3D 3.92 A, 360 px at 1.6 A, mask
# warned 11 % of the density outside it): 9 % of a docked model's C-alphas lay outside the mask (refined B 300, up to
# 77 A from it), all read 4.61 A (the median); measured, 5.9 / 7.2 / 10.5 A (10th / 50th / 90th percentile; their
# half maps' FSC in the model's mask 5.2 A). The filtered map there broke into fragments: 0.97 pieces of density per
# 100 such C-alphas at the contour that holds 90 % of the core's atoms, 0.14 measured (the same share inside the
# contour, 0.40 vs 0.42); core map-model FSC 6-4 A 0.7016 -> 0.7017. BEYOND_Z 3 and 5 gave the same numbers. Cost:
# 4.2 x the mask's points (138k vs 33k), localres 0.24 -> 0.66 s on an RTX 5090 shared with another job.
BEYOND_LOWPASS_A = 15.0
WINDOW_FACTOR = 7.0     # adaptive: each point's window = this x its own pass-1 resolution
ADAPT_STEP = 1.25       # adaptive: windows in bands this factor apart
ADAPT_MIN_A = 20.0      # adaptive: no window smaller than this (A) or min_window_px
BEYOND_Z = 4.0
# The crossing (window_crossing): shell 1 never counts - a window's mean is removed, and shell 1 (13 Fourier voxels of a
# 20 px window) holds what is left of it plus noise: in the homogeneous core of a 3.25 A map (Refine3D, 111,737
# particles, 1.32 A/px, window 20 px) its windowed FSC read -0.08 / -0.23 at points whose FSC stayed above 0.5 to 5 A,
# and the first crossing read the window's size, 26.4 A: compact "red" blobs inside the best-resolved density. A
# crossing also needs SUSTAIN shells in a row below the threshold (one noisy shell no longer ends the curve; the
# windowed FSC's noise sd per shell is ~0.35 / 0.24 / 0.19 / 0.14 / 0.11 at shells 1-5, independent of the window), and
# the measured points are then replaced by the median of their 3 x 3 x 3 coarse-grid neighbourhood (SMOOTH_POINTS 1,
# geometric median of the measured ones): a 2-shell window cannot tell a dip from the end of the signal, its
# neighbours can. Phantom (6CVM at 1.32 A/px, B 15 core / B 100 / B 260 regions, truth 3.20 / 5.28 / 8.79 A from each
# B's own corrected FSC; window 20 px, tight mask), old -> new: medians 2.99 / 5.46 / 7.63 -> 2.96 / 5.21 / 7.38 A,
# the core's interquartile range 0.54 -> 0.31 A, core voxels reading over 2x its median 5.8 % -> 0.4 %, pieces of
# them (>= 30 voxels) 108 -> 59 (the core reads 8 % finer than its truth either way: its density is above the map's
# average); the 3.25 A map: its blobs 23.8 / 26.4 A -> 2.94 / 2.85 A, mask median 3.74 -> 3.69 A. Pooling neighbouring
# shells instead read the core 3 % finer still; a larger window (32 px) smeared the B 100 region (+7 %).
FIRST_SHELL = 2         # crossings are counted from this shell on
SUSTAIN = 2             # shells in a row below the threshold
SMOOTH_POINTS = 1       # median over (2 r + 1)^3 measured coarse points; 0 = off
BEYOND_GROW_A = 8.0
BIN_SAMPLES = 4         # a window that does not fit the memory budget: the half maps are Fourier-cropped to this many
                        # pixels per global resolution (Nyquist = half of it) and measured there (window ~7 x 4 px)


def _window(d: int, dev) -> torch.Tensor:
    r = torch.arange(d, device=dev, dtype=torch.float32) - (d - 1) / 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2) / (d / 2)
    return torch.where(rr < 1, 0.5 + 0.5 * torch.cos(math.pi * rr), torch.zeros_like(rr))


def window_crossing(num: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, thr: float, first: int = FIRST_SHELL,
                    sustain: int = SUSTAIN) -> tuple[torch.Tensor, torch.Tensor]:
    """The windowed FSC's crossing of thr from its per-shell sums (B, nsh): (fractional shell, first shell below). The
    crossing is the first shell >= first that starts sustain shells in a row below thr (the last shell ends any run);
    without one, nsh - 1 (Nyquist)."""
    nsh = num.shape[1]
    fsc = num / (torch.sqrt(p1) * torch.sqrt(p2)).clamp_min(1e-30)
    fsc[:, 0] = 1.0                       # mean subtraction leaves the DC coefficient numerically zero
    below = fsc < thr
    below[:, :max(1, first)] = False
    run = below.clone()
    for j in range(1, sustain):
        run[:, :nsh - j] &= below[:, j:]
    run[:, -1] = True
    s1 = run.float().argmax(1).clamp_min(1)                                  # first shell of the crossing
    fa = fsc.gather(1, (s1 - 1)[:, None]).squeeze(1)
    fb = fsc.gather(1, s1[:, None]).squeeze(1)
    frac = ((fa - thr) / (fa - fb).clamp_min(1e-6)).clamp(0, 1)
    sf = (s1 - 1).float() + frac
    sf = torch.where(fb < thr, sf, torch.full_like(sf, nsh - 1.0))
    return sf, s1


def grid_median(g: torch.Tensor, r: int = 1, slab: int = 8) -> torch.Tensor:
    """Each measured point of a coarse grid (n, n, n; NaN = not measured) -> the median of the measured points in its
    (2r+1)^3 neighbourhood, in log resolution (the geometric median); unmeasured points stay NaN. In z slabs."""
    n = g.shape[0]
    k = 2 * r + 1
    p = F.pad(torch.log(g)[None, None], (r,) * 6, value=float("nan"))[0, 0]
    out = torch.empty_like(g)
    for z in range(0, n, slab):
        z1 = min(n, z + slab)
        nb = p[z:z1 + 2 * r].unfold(0, k, 1).unfold(1, k, 1).unfold(2, k, 1).reshape(z1 - z, n, n, -1)
        out[z:z1] = torch.exp(gpu.nanmedian(nb, -1))
    return torch.where(torch.isnan(g), g, out)


def default_window(res_global: float, apix: float, box: int) -> int:
    d = max(20, int(round(max(7 * res_global, 20.0) / apix)))
    d = min(d, box // 2)
    return min(d + (d % 2), box)


@lru_cache(maxsize=4)
def _shells(d: int, device: str):
    sh = torch.round(kgrid3(d, device)).long().reshape(-1)
    keep = torch.nonzero(sh < d // 2 + 1).flatten()
    return sh[keep], keep


class NoRoom(ValueError):
    """One window does not fit the working-memory budget (localres turns it into an unassessed result)."""


def _budget(dev, memory_mb: float) -> int:
    from .engine import gpu_free            # (the card's headroom, CELERIS_VRAM_GB, a shared GPU's share)
    return min(int(memory_mb * 1024 ** 2), max(0, int(gpu_free(dev) * 0.4)))


def _per_window(d: int) -> int:
    """Working bytes of one window of d px (the windows, their spectra, products; 2x headroom)."""
    return 2 * (16 * d ** 3 + 32 * len(_shells(d, "cpu")[0]))


def _batch_size(d: int, kept: int, dev, memory_mb: float, requested: int = 0) -> tuple[int, int]:
    """Bound windows plus temporary FFT/products with 2x workspace headroom.

    Available memory is sampled after persistent maps/grids are allocated. The budget
    applies to batch working arrays; persistent inputs/outputs are reported separately.
    """
    budget = _budget(dev, memory_mb)
    per_window = 2 * (16 * d ** 3 + 32 * kept)
    if budget < per_window:
        raise NoRoom(f"local-resolution window needs at least {per_window / 1024 ** 2:.1f} MiB working memory; "
                     "increase local_memory_mb or reduce the window")
    return max(1, min(requested or 2048, budget // per_window)), per_window


def _beyond_points(h1: torch.Tensor, h2: torch.Tensor, m: torch.Tensor, apix: float, res_global: float,
                   cen: torch.Tensor, nc: int, st: int) -> torch.Tensor | None:
    """Coarse-grid points outside the mask where the half maps hold density (BEYOND_*), grown by BEYOND_GROW_A; None
    without solvent to measure the noise in (no mask, or one filling the box)."""
    out = m < 0.01
    n_out = int(torch.count_nonzero(out))
    if n_out < 1000:
        return None
    b = h1.shape[0]
    lp_a = max(BEYOND_LOWPASS_A, 3 * res_global)
    s2 = kgrid3(b, h1.device).square_() / (b * apix) ** 2                   # |k|^2, 1/A^2
    a = torch.fft.irfftn(torch.fft.rfftn(0.5 * (h1 + h2)) * torch.exp(-2 * lp_a ** 2 * s2), s=h1.shape)   # Gaussian
    del s2
    # Flatten first so mask indexing needs one offset per selected voxel.
    vals = a.reshape(-1)[out.reshape(-1)]
    if n_out > 2_000_000:
        vals = vals[gpu.randint(0, n_out, (2_000_000,), 0, vals.device)]
    med = vals.median()
    sd = 1.4826 * (vals - med).abs().median()
    dens = (a[cen[:, 0], cen[:, 1], cen[:, 2]] - med > BEYOND_Z * sd).float().reshape(1, 1, nc, nc, nc)
    r = max(1, math.ceil(BEYOND_GROW_A / (st * apix)))
    return F.max_pool3d(dens, 2 * r + 1, stride=1, padding=r).reshape(-1) > 0


def _sample_grid(coarse: torch.Tensor, b: int, stride: int) -> torch.Tensor | None:
    """Interpolate a coarse volume in slabs with up to 64 MiB of sampling coordinates."""
    x = torch.arange(b, device=coarse.device, dtype=torch.float32) / stride / max(len(coarse) - 1, 1) * 2 - 1
    depth = max(1, (64 << 20) // (12 * b * b))
    full = coarse.new_empty((b, b, b)) if depth < b else None
    for z in range(0, b, depth):
        zz, yy, xx = torch.meshgrid(x[z:z + depth], x, x, indexing="ij")
        grid = torch.stack([xx, yy, zz], -1)[None]
        slab = F.grid_sample(coarse[None, None], grid, mode="bilinear", padding_mode="border",
                             align_corners=True)[0, 0]
        if full is None:
            return slab
        full[z:z + depth] = slab
        del grid, slab
    return full


def localres(h1: np.ndarray | torch.Tensor, h2: np.ndarray | torch.Tensor, mask: np.ndarray | torch.Tensor | None,
             apix: float, res_global: float, window_px: int = 0, stride: int = 0, thr: float = 0.143,
             filtered: bool = True, dev=None, batch: int = 0, memory_mb: float = 512.0, beyond: bool = True,
             adaptive: bool = False, adaptive_shrink: bool = False, min_window_px: float = 20,
             adaptive_max: float = 0.0, _binned: bool = False) -> dict:
    """beyond: also measure where the half maps hold density outside the mask, and give the solvent the window's size
    (BEYOND_*); False: the mask alone, other voxels the median (the mask job's own computation).

    adaptive (off; no job sets it): a second pass measures every point again with a window of WINDOW_FACTOR x its own
    first-pass value (bands ADAPT_STEP apart, at most adaptive_max x the first window when > 0; adaptive_shrink also
    lets windows shrink below the first one, to ADAPT_MIN_A / min_window_px). Measured on two-region
    phantoms (the test's B 60 / 250 halves of a 128 box, noise 0.3 / 0.6, and B 100 / 500, 60 / 600) the coarse
    region's error -6.0 / +4.8 / -10.0 / -9.1 % -> -3.1 / -2.2 / -8.2 / -6.7 % and its interquartile range 0.96 / 2.81 /
    1.53 / 2.99 -> 0.63 / 0.77 / 0.75 / 0.98 A, the fine region unchanged, all with the window of the measured global
    resolution (20 px: 3.7 x the coarse region's; given 4.5 A, a 32 px window, the plain pass was as close); shrinking
    gained nothing. On real maps the
    residues of a docked model read the same in every arm (their points keep the first window: Spearman with per-residue
    Q -0.6145 / -0.6133 CB1 042 + 6N4B, -0.4695 / -0.4696 HCN1 + 5U6O, -0.4251 / -0.4250 beta-gal + 6CVM), and only
    the weak edge of the mask changes - read finer, the grown windows (up to half the box) reaching into the core:
    beta-gal p95 6.86 -> 3.99 A (cap 1.5: 4.57), CB1 median 5.27 -> 4.38, HCN1 6.37 -> 5.63. Where a coarse region is
    thinner than 7 x its resolution the larger window mixes it with its neighbours, so it stays off."""
    dev = dev or gpu.default()
    from .mapfilter import finite_map
    h1 = finite_map(torch.as_tensor(h1, dtype=torch.float32, device=dev))
    h2 = finite_map(torch.as_tensor(h2, dtype=torch.float32, device=dev))
    if h1.ndim != 3 or len(set(h1.shape)) != 1 or h1.shape != h2.shape:
        raise ValueError("local resolution requires two half maps of the same cubic shape")
    if not np.isfinite([apix, res_global, memory_mb, thr, stride, batch]).all() or min(apix, res_global, memory_mb) <= 0 \
            or not 0 < thr < 1 or stride < 0 or batch < 0 or int(stride) != stride or int(batch) != batch:
        raise ValueError("invalid local-resolution pixel size, global resolution, memory budget or sampling")
    b = h1.shape[0]
    m = torch.ones_like(h1) if mask is None else finite_map(torch.as_tensor(mask, dtype=torch.float32, device=dev))
    if m.shape != h1.shape or bool(((m < 0) | (m > 1)).any()):
        raise ValueError("local-resolution mask must match the half maps and lie in [0, 1]")
    d = window_px or default_window(res_global, apix, b)
    if int(d) != d or not 4 <= d <= b:
        raise ValueError("local-resolution window must be an integer from 4 to the box size")
    d = int(d)
    st = stride or max(2, d // 6)
    adequate = d * apix >= 6 * res_global
    def unassessed(reason):
        stats = dict(assessed=False, method="windowed_fsc", phase_corrected=False, warnings=[reason],
                     median_a=None, p05_a=None, p25_a=None, p75_a=None, p95_a=None,
                     window_a=d * apix, window_px=d, stride_px=st, points=0, threshold=thr, at_nyquist=0.0,
                     at_bound=0.0, nyquist_a=round(2 * apix, 3), nyquist_bound_a=round(NYQUIST_BOUND * 2 * apix, 3),
                     hist_edges_a=[], hist_counts=[])
        out = dict(map=torch.full_like(h1, float("nan")), stats=stats)
        if filtered:
            out["filtered"] = local_filter(0.5 * (h1 + h2), torch.full_like(h1, res_global), apix)
        return out

    if not adequate:
        return unassessed(f"local-resolution window {d * apix:g} Å is smaller than 6 × the measured global resolution "
                          f"({res_global:g} Å); increase the box/window")
    if not window_px and not _binned and _per_window(d) > _budget(dev, memory_mb):
        # a coarse map on a fine grid (a 23 A map at box 512: a 234 px window, 785 MiB each): measured on the half maps
        # Fourier-cropped to BIN_SAMPLES pixels per global resolution - the window then ~7 x BIN_SAMPLES px - and the
        # map brought back to the box; the filtered map is made at the full box
        bb = max(32, int(math.ceil(BIN_SAMPLES * b * apix / res_global)))
        bb += bb % 2
        if bb < b:
            from .class3d import rebox

            def hm(v):                               # (voxel values kept)
                return rebox(v, bb, dev, values=True)
            from .masking import regrid                 # in rebox's frame (voxel b // 2 kept), as the half maps
            mc = regrid(m.float(), bb, centre=True).clamp(0, 1)
            sub = localres(hm(h1), hm(h2), mc, apix * b / bb, res_global, stride=0, thr=thr, filtered=False,
                           dev=dev, batch=batch, memory_mb=memory_mb, beyond=beyond, adaptive=adaptive,
                           adaptive_shrink=adaptive_shrink, min_window_px=min_window_px, adaptive_max=adaptive_max,
                           _binned=True)
            stats = sub["stats"]
            note = (f"measured on the half maps Fourier-cropped to {bb} px ({apix * b / bb:.2f} Å/px; a {d} px window at "
                    f"{apix:.3g} Å/px needs {_per_window(d) / 1024 ** 2:.0f} MiB, over the {memory_mb:g} MiB budget)")
            stats["warnings"] = list(stats.get("warnings") or []) + [note]
            stats["binned_box"], stats["binned_apix"] = bb, round(apix * b / bb, 4)
            if not stats.get("assessed"):
                out = dict(map=torch.full_like(h1, float("nan")), stats=stats)
                if filtered:
                    out["filtered"] = local_filter(0.5 * (h1 + h2), torch.full_like(h1, res_global), apix)
                return out
            full = regrid(sub["map"].float(), b, centre=True)
            out = dict(map=full, stats=stats)
            if filtered:
                out["filtered"] = local_filter(0.5 * (h1 + h2), full, apix, smooth_a=res_global)
            return out
    if not bool((m > 0.5).any()):
        return unassessed("local-resolution mask has no sampling support")
    # grid points (coarse) whose window centre lies inside the mask
    g = torch.arange(0, b, st, device=dev)
    nc = len(g)
    gz, gy, gx = torch.meshgrid(g, g, g, indexing="ij")
    cen = torch.stack([gz.reshape(-1), gy.reshape(-1), gx.reshape(-1)], 1)
    inside = m[cen[:, 0], cen[:, 1], cen[:, 2]] > 0.5
    if not bool(inside.any()):
        return unassessed("local-resolution grid misses the mask; reduce the sampling stride")
    n_mask = int(inside.sum())
    extra = _beyond_points(h1, h2, m, apix, res_global, cen, nc, st) if beyond else None
    if extra is not None:
        inside |= extra
    cin = cen[inside]

    def measure(c_all, d):
        """The windowed FSC crossing at the centres c_all with a window of d px: (resolution A, shell bracket A)."""
        win = _window(d, dev).reshape(-1)
        sh, keep = _shells(d, gpu.here(dev))       # Fourier shells of the window (rfftn of d^3; keyed by the GPU)
        nsh = d // 2 + 1
        # windows must stay in the box: centres within d/2 of the edge are clamped. Padding the half maps instead was
        # worse on maps whose resolution changes up to the edge (tests/test_localres.py: mean edge error 7 % clamped,
        # 19 % mirrored, 21 % zero-padded, 11 % with a tapered window): the step (zeros) or kink (mirror) the padding
        # puts in the shared signal correlates the halves at every frequency, so edge voxels read too fine.
        # Several centres at the faces clamp to the same patch. On the CPU
        # measure each distinct window once and restore the original sampling grid.
        cc = (c_all - d // 2).clamp_(0, b - d)
        inverse = None
        if cc.device.type == "cpu":
            key = (cc[:, 0] * b + cc[:, 1]) * b + cc[:, 2]
            key, inverse = torch.unique(key, return_inverse=True)
            cc = torch.stack((key // (b * b), key // b % b, key % b), 1)

        def windows(volume: torch.Tensor) -> torch.Tensor:
            return volume.unfold(0, d, 1).unfold(1, d, 1).unfold(2, d, 1)

        # Unfold creates views. Gather just the requested cubes, avoiding an
        # int64 index array with one entry per voxel in the batch.
        views = windows(h1), windows(h2)
        res = torch.empty(len(cc), device=dev)
        bs, per_window = _batch_size(d, len(sh), dev, memory_mb, batch)
        brackets = torch.empty_like(res)
        norm = win.sum()
        for i in range(0, len(cc), bs):
            c = cc[i:i + bs]
            indices = c.unbind(1)

            def windowed(view):
                p = view[indices].reshape(len(c), -1)
                mean = (p * win).sum(1, keepdim=True) / norm
                return p.sub_(mean).mul_(win).reshape(-1, d, d, d)

            p1, p2 = map(windowed, views)
            F1 = torch.fft.rfftn(p1, dim=(1, 2, 3)).reshape(len(c), -1).index_select(1, keep)
            F2 = torch.fft.rfftn(p2, dim=(1, 2, 3)).reshape(len(c), -1).index_select(1, keep)
            del p1, p2

            def shell_sum(x):
                return torch.zeros((len(c), nsh), device=dev).index_add_(1, sh, x)

            num = shell_sum((F1 * F2.conj()).real)
            p1, p2 = shell_sum(F1.abs() ** 2), shell_sum(F2.abs() ** 2)
            sf, s1 = window_crossing(num, p1, p2, thr)
            res[i:i + bs] = d * apix / sf.clamp_min(1.0)
            brackets[i:i + bs] = d * apix / (s1 - 1).clamp_min(1) - d * apix / s1
        if inverse is not None:
            res, brackets = res[inverse], brackets[inverse]
        return res.clamp(2 * apix, d * apix), brackets, bs, per_window

    try:
        res, brackets, batch_used, per_window = measure(cin, d)
    except NoRoom as e:                              # a note on the job, never a failed job (Sharpen's default local
        return unassessed(f"local resolution skipped: {e}")   # resolution on a coarse map at box 512 failed so)
    windows = {d: int(len(res))}
    if adaptive and len(res):
        # pass 2: each point again with a window of WINDOW_FACTOR x its own pass-1 value, in bands ADAPT_STEP apart
        lo_px = max(4, int(math.ceil(ADAPT_MIN_A / apix)), int(math.ceil(min_window_px)))
        want = (WINDOW_FACTOR * res / apix).clamp(lo_px, min(b // 2, adaptive_max * d) if adaptive_max > 0 else b // 2)
        band = torch.round(torch.log(want / d) / math.log(ADAPT_STEP)).long()
        if not adaptive_shrink:
            band = band.clamp_min(0)
        windows = {}
        for k in sorted(set(band.tolist())):
            sel = band == k
            dk = int(round(d * ADAPT_STEP ** k))
            dk = max(lo_px, min(dk + (dk % 2), b // 2 + (b // 2) % 2, b))
            if dk != d:
                r2, b2, _, _ = measure(cin[sel], dk)
                res[sel], brackets[sel] = r2, b2
            windows[dk] = windows.get(dk, 0) + int(sel.sum())
    batch = batch_used
    nyq = 2 * apix
    coarse = torch.full((nc ** 3,), float("nan"), device=dev)
    coarse[inside] = res
    if SMOOTH_POINTS:
        coarse = grid_median(coarse.reshape(nc, nc, nc), SMOOTH_POINTS).reshape(-1)
    # the solvent: the coarsest value a window measures (beyond), else (the mask alone) the median
    fill = d * apix if beyond else float(res.median()) if len(res) else res_global
    coarse = torch.nan_to_num(coarse, nan=fill).reshape(nc, nc, nc)
    # trilinear interpolation to every voxel (coarse point i sits at voxel i * st)
    full = _sample_grid(coarse, b, st)
    vals = full.reshape(-1)[m.reshape(-1) > 0.5]
    q = torch.quantile(vals[::max(1, math.ceil(len(vals) / 1_000_000))], torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=dev)) \
        if len(vals) else torch.full((5,), float("nan"))
    hist_edges = np.round(np.linspace(nyq, min(d * apix, 4 * max(res_global, nyq)), 41), 3)
    hist = np.histogram(vals.cpu().numpy(), bins=hist_edges)[0]
    stats = dict(assessed=True, method="windowed_fsc", phase_corrected=False,
                 uncertainty="shell bracket; not a calibrated confidence interval",
                 median_shell_bracket_a=float(brackets.median()) if len(brackets) else None,
                 batch_size=batch, estimated_batch_bytes=batch * per_window, memory_budget_mb=memory_mb,
                 warnings=["local FSC is windowed and not phase-randomization corrected; local estimates are approximate"],
                 median_a=round(float(q[2]), 2), p05_a=round(float(q[0]), 2), p25_a=round(float(q[1]), 2),
                 p75_a=round(float(q[3]), 2), p95_a=round(float(q[4]), 2), window_a=round(d * apix, 1),
                 window_px=d, stride_px=st, points=int(len(res)), points_beyond_mask=int(len(res)) - n_mask,
                 **(dict(windows_px={str(k): v for k, v in sorted(windows.items())}) if adaptive else {}),
                 threshold=thr,
                 at_nyquist=round(float((vals <= nyq * 1.02).float().mean()) if len(vals) else 0.0, 4),
                 at_bound=round(float((vals <= nyq * NYQUIST_BOUND).float().mean()) if len(vals) else 0.0, 4),
                 nyquist_a=round(nyq, 3), nyquist_bound_a=round(NYQUIST_BOUND * nyq, 3),
                 hist_edges_a=hist_edges.tolist(), hist_counts=hist.tolist())
    out = dict(map=full, stats=stats)
    if filtered:
        out["filtered"] = local_filter(0.5 * (h1 + h2), full, apix, smooth_a=res_global)
    return out


def interp_uniform(q: torch.Tensor, f: torch.Tensor, dx: float) -> torch.Tensor:
    """np.interp(q, dx * arange(len(f)), f, right=0.0) for q >= 0, on q's device: f at or below the first knot, 0 beyond the
    last, the last knot itself keeps its value."""
    x = q / dx
    i = x.floor().long().clamp(0, len(f) - 2)
    t = (x - i).clamp(0, 1)
    return torch.where(x > len(f) - 1, torch.zeros_like(t), f[i] * (1 - t) + f[i + 1] * t)


def _level_bounds(levels: np.ndarray | torch.Tensor, i: int) -> tuple:
    """Neighbours of level i in log resolution, including the two open ends."""
    c = math.log(levels[i])
    left = math.log(levels[i - 1]) if i > 0 else c - 1e9
    right = math.log(levels[i + 1]) if i + 1 < len(levels) else c + 1e9
    return left, c, right


def ladder_weight(lr: torch.Tensor, levels, i: int, wt: torch.Tensor | None = None, down: torch.Tensor | None = None,
                  below: torch.Tensor | None = None) -> torch.Tensor:
    """The weight of level i of a ladder (levels: increasing resolutions or low-passes, A) at every voxel of lr (the log
    of each voxel's own value): a hat in log units between the neighbouring levels, 1 below the first and above the
    last level, so the weights of all levels sum to 1 everywhere. wt / down / below: buffers (lr's shape) filled in
    place (local_filter keeps them across levels); returns wt."""
    wt = torch.empty_like(lr) if wt is None else wt
    down = torch.empty_like(lr) if down is None else down
    below = torch.empty_like(lr, dtype=torch.bool) if below is None else below
    n = len(levels)
    left, c, right = _level_bounds(levels, i)
    torch.le(lr, c, out=below)
    torch.sub(lr, left, out=wt).div_(max(c - left, 1e-9)).clamp_(0, 1)
    torch.sub(right, lr, out=down).div_(max(right - c, 1e-9)).clamp_(0, 1)
    torch.where(below, wt, down, out=wt)
    if i == 0:
        wt.masked_fill_(below, 1.0)
    if i == n - 1:
        wt.masked_fill_(lr >= c, 1.0)
    return wt


def local_filter(v: torch.Tensor, lres: torch.Tensor, apix: float, n_levels: int = 16, b_factor: float = 0.0,
                 fsc: np.ndarray | None = None, res_global: float = 0.0, smooth_a: float = 0.0,
                 floor_a: float = 0.0) -> torch.Tensor:
    """Each voxel of v low-passed to its local resolution: maps low-passed at a ladder of resolutions (cosine edge),
    linearly blended between the two levels bracketing the voxel's value. With fsc (the global corrected FSC per shell
    of the box, crossing 0.143 at res_global) every level is also sharpened by b_factor and weighted by sqrt(2 F / (1 +
    F)) of that FSC curve shifted to cross 0.143 at the level's resolution (a conservative approximation, not measured
    local-FSC weighting): without it sharpening lifts noise inside each voxel's limit hundreds of times (INX-6,
    EMPIAR-10291, B -220 A^2: the map fell apart into fragments). smooth_a: the log of lres smoothed by a Gaussian of
    this sd (A) first; floor_a: then no value finer than this (the callers' global resolution).

    Measured on a synthetic flexible domain (PDB 6CVM chain A, domain 5 turned about its hinge by random axes, angle
    sd 12 deg, under a mask that cuts it; the target is the truth low-passed to each region's half-map FSC). smooth_a
    = the global resolution: correlation with the target in the domain 0.902 -> 0.918, in the core 0.898 -> 0.904,
    core map-model FSC 6-3 A 0.691 -> 0.705; 2 x it blurred the core (FSC 0.634). Tried, no gain: the shifted global
    FSC replaced or capped by the mean local (windowed) FSC curve of each level's points (domain 0.894 / 0.905), the
    B-factor faded or scaled down for coarser levels (0.906 / 0.908), 8 or 32 levels (0.900 / 0.902); no B at all
    raised the domain (0.923) but lost the core (0.860, FSC 0.676)."""
    b = v.shape[0]
    from .mapfilter import finite_map
    finite_map(v)
    finite_map(lres)
    if lres.shape != v.shape or bool((lres <= 0).any()) or apix <= 0 or not math.isfinite(apix) or n_levels < 2 \
            or not (math.isfinite(smooth_a) and math.isfinite(floor_a)) or smooth_a < 0 or floor_a < 0:
        raise ValueError("invalid local filter resolution map, pixel size, smoothing, floor or number of levels")
    dev = v.device
    k = torch.fft.fftfreq(b, device=dev)
    kz = torch.fft.rfftfreq(b, device=dev)
    # every level's filter is a function of |k| alone: built on its distinct values and read back by index (the same
    # numbers as building it on the whole half spectrum, ~1 % of the elementwise work); k[j]^2 == k[b - j]^2 exactly, so
    # the distinct values are those of frequencies 0..b/2 along z and y, read back at |j|
    h = b // 2 + 1
    k = k[:h].abs()
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2) / apix   # 1/A
    kk, inv = torch.unique(kk, return_inverse=True)
    from . import splat
    inv = inv.int()
    arch = gpu.nvidia_arch(dev) if gpu.uses_cuda(v.device) and b >= 128 else None
    compact = (arch and arch[1][0] >= 8 and v.dtype == lres.dtype == torch.float32
               and not (v.requires_grad or lres.requires_grad) and b * b * h < 2**30 and splat.enabled(v))
    dense = None

    def filtered(ft: torch.Tensor, weights: torch.Tensor, dst: torch.Tensor | None = None) -> torch.Tensor:
        # Fold both full axes during the product. Keep the octant in the same
        # physical order as cuFFT so adjacent threads read adjacent indices.
        nonlocal inv, dense, compact
        if compact and (ft.is_contiguous() or ft.stride() == (b, 1, b * b)):
            try:
                if not ft.is_contiguous() and inv.is_contiguous():
                    inv = inv.permute(2, 0, 1).contiguous().permute(1, 2, 0)
                index = inv.contiguous() if ft.is_contiguous() else inv
                result = ft if dst is None else dst
                splat.octant_product(ft, index, weights.contiguous(), result)
                return result
            except Exception as e:
                gpu.kernel_fallback("local resolution product", e)
                compact = False
        if dense is None:
            j = torch.arange(b, device=dev)
            fold = torch.minimum(j, b - j)
            dense = inv[fold[:, None], fold[None, :]]
            compact = False
            inv = None
        return torch.mul(ft, weights[dense], out=dst)

    lr = torch.log(lres.clamp_min(1e-3))
    if smooth_a > 0:
        # the per-voxel choice of level from a smoother field (numbers in the docstring)
        g = torch.exp(-2 * math.pi ** 2 * (kk * smooth_a) ** 2)
        lr = torch.fft.irfftn(filtered(torch.fft.rfftn(lr), g), s=v.shape)
    if floor_a > 0:
        lr = lr.clamp_min(math.log(floor_a))
    Fv = torch.fft.rfftn(v)
    lo, hi = (math.exp(float(lr.min())), math.exp(float(lr.max()))) if smooth_a > 0 or floor_a > 0 else \
        (float(lres.min()), float(lres.max()))
    lo = max(lo, 2 * apix)                  # (from Nyquist; the end above it too - every value below Nyquist made a
    levels = np.geomspace(lo, max(hi, lo * 1.01), n_levels)     # falling ladder, ladder_weight's hats need it rising)
    out = torch.zeros_like(v)
    wsum = torch.zeros_like(v)
    if fsc is not None:
        f_glob = torch.as_tensor(np.nan_to_num(np.asarray(fsc, np.float64), nan=0.0), device=dev, dtype=torch.float32)

    def level_filter(kk, r):
        edge = 1 / r
        w = 0.5 + 0.5 * torch.cos(math.pi * ((kk - edge) / (0.15 * edge)).clamp(0, 1))
        w = torch.where(kk <= edge, torch.ones_like(kk), w)
        if fsc is not None and res_global:
            # the global FSC curve moved so it crosses 0.143 at r instead of res_global, read at every |k|
            f = interp_uniform(kk * r / res_global, f_glob, 1 / (b * apix)).clamp(0, 1)
            w = w * torch.sqrt(2 * f / (1 + f))
        from .mapfilter import sharpening_gain
        return sharpening_gain(kk.square(), b_factor, w)

    spec = torch.empty_like(Fv)
    on_gpu = gpu.is_gpu(dev)
    lp = None if on_gpu else torch.empty_like(v)
    fused = (on_gpu and v.dtype == lr.dtype == torch.float32 and v.is_contiguous()
             and not lr.requires_grad and splat.enabled(v))
    if fused:
        lr = lr.contiguous()
    wt = None
    for i, r in enumerate(levels):
        if on_gpu:
            # The inverse FFT allocates its own result even with out=. Release
            # the previous level first and process all frequencies in one call.
            lp = None
            w = level_filter(kk, r)
        else:
            # Stay below the CPU thread pool's parallelization threshold.
            w = torch.cat([level_filter(kk[a:a + 16384], r) for a in range(0, len(kk), 16384)])
        lp = torch.fft.irfftn(filtered(Fv, w, spec), s=v.shape, out=lp)
        if fused and lp.is_contiguous():
            try:
                splat.blend_level(lr, lp, out, wsum, *_level_bounds(levels, i), i == 0, i == n_levels - 1)
                continue
            except Exception as e:
                gpu.kernel_fallback("local resolution blend", e)
                fused = False
        if wt is None:
            down, wt, below = torch.empty_like(v), torch.empty_like(v), torch.empty_like(v, dtype=torch.bool)
        ladder_weight(lr, levels, i, wt, down, below)
        out += lp.mul_(wt)
        wsum += wt
    # The spectral workspace can go before the full-volume finite check.
    del spec, lp, Fv, inv, dense, lr
    return finite_map(out.div_(wsum.clamp_min_(1e-6)))
