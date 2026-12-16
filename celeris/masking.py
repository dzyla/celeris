# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Solvent masks for refinement and post-processing.

auto_mask: the map low-passed (to ~1.5 x its resolution, at least 8 A: lowpass_for), a threshold set from the solvent itself (mean + k
noise standard deviations of the low-passed map outside the particle; never below a small fraction of the peak), the
connected particle density kept (specks of noise and detached blobs below a share of the largest piece dropped),
then grown by `extend_a` and given a cosine edge `soft_a` along the exact (Euclidean) distance from it. Built on a
grid of ~lowpass/4 voxels (a mask has no finer detail) and interpolated to the map's grid in that grid's frame
(regrid: working voxel j at j x n / nb map voxels), so it is cheap enough to be recomputed every refinement iteration
(dynamic masking).

make_mask: the same with user choices on top: an explicit threshold, regions (spheres, boxes) to include or exclude,
segments to keep (segment_map: the masked density split around its strongest peaks; numbered in a figure), markers and
brush strokes (apply_edits: a domain cut out at its neck from a click, balls along a stroke), inversion.

mask_report: what a mask holds: volume, share of the box, the low-passed map's density outside it (a mask that cuts
the particle), its own correlation of phase-randomised half maps (a mask too sharp to trust), and the masked FSC.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


def _lowpass(v: torch.Tensor, apix: float, res_a: float) -> torch.Tensor:
    """Smooth low-pass (cosine edge over 10 % of the frequency) of a real map to res_a."""
    n = v.shape[0]
    k = torch.fft.fftfreq(n, device=v.device) / apix
    kz = torch.fft.rfftfreq(n, device=v.device) / apix
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    k0 = 1.0 / res_a
    w = torch.clamp((kk - 0.9 * k0) / (0.2 * k0), 0, 1)
    f = 0.5 * (1 + torch.cos(math.pi * w))
    return torch.fft.irfftn(torch.fft.rfftn(v) * f, s=v.shape)


def _resize(v: torch.Tensor, n: int) -> torch.Tensor:
    """Fourier crop of a real cube to n^3 <= its size (same box in A, values kept): real FFT, the low frequencies
    taken by index (a full complex FFT and shifted copies were 2 GB at 512^3)."""
    b = v.shape[0]
    if b == n:
        return v
    if n > b:
        raise ValueError("_resize only crops")
    ft = torch.fft.rfftn(v)
    h = n // 2
    keep = torch.cat([torch.arange(h, device=v.device), torch.arange(b - h, b, device=v.device)])
    ft = ft[keep][:, keep][:, :, :h + 1]
    return torch.fft.irfftn(ft, s=(n, n, n)) * (n / b) ** 3


# The frame of a working grid. _resize keeps voxel 0 where it is: working voxel j of an nb grid holds the map at
# j x n / nb map voxels (j x vox A, with map voxel i at i x apix). regrid resamples between grids of the same box in
# that frame: output voxel i reads input coordinate i x m / size (trilinear, clamped at the last voxel: a mask is ~0 at
# the box edge). F.interpolate(align_corners=False) reads (i + 0.5) m / size - 0.5 instead - the frame of grids whose
# voxels are the centres of equal cells (adaptive average pooling) - and with it every mask built on a working grid
# landed 0.5 (n / nb - 1) map voxels off along x, y and z (1.5 voxels at n / nb = 4).
# centre=True: the frame of abinitio._to_box / class3d.rebox (fftshift'ed crops: voxel m // 2 kept where it is), the
# same as _resize's for even boxes.
REGRID_SLAB = 1 << 24       # output voxels per slab of regrid's passes (64 MB of float32)


def grid_coords(size: int, m: int, centre: bool = False) -> np.ndarray:
    """Input coordinates (voxels of an m grid) of the size voxels of another grid over the same box: i x m / size
    (centre: m // 2 + (i - size // 2) x m / size)."""
    i = np.arange(size, dtype=np.float64)
    return (i - size // 2) * (m / size) + m // 2 if centre else i * (m / size)


def _lerp_index(size: int, m: int, device, dtype, centre: bool = False):
    x = np.clip(grid_coords(size, m, centre), 0, m - 1)
    i0 = np.minimum(np.floor(x).astype(np.int64), m - 1)
    i1 = np.minimum(i0 + 1, m - 1)
    return (torch.as_tensor(i0, device=device), torch.as_tensor(i1, device=device),
            torch.as_tensor(x - i0, device=device, dtype=dtype))


def regrid(v: torch.Tensor, size: int, centre: bool = False) -> torch.Tensor:
    """A cube (m^3) on a grid of size^3 voxels over the same box, in _resize's frame (see above; centre: _to_box's),
    trilinear. Up (size > m, _resize's frame): F.interpolate with align_corners=True on the cube padded by one
    repeated voxel at the far end of each axis, to size + 1 voxels - output voxel i then reads i x m / size exactly -
    returned as the size^3 view (memory as F.interpolate's own; separable lerps were 7x slower on the CPU). Down, or
    centre: separable linear interpolation, z first (only the planes it reads), then y and x."""
    m = v.shape[0]
    if m == size:
        return v
    if not v.is_floating_point():
        v = v.float()
    if size > m and not centre:
        p = F.pad(v[None, None], (0, 1, 0, 1, 0, 1), mode="replicate")
        out = F.interpolate(p, size=(size + 1,) * 3, mode="trilinear", align_corners=True)[0, 0]
        return out[:size, :size, :size]
    dev, dt = v.device, v.dtype
    i0, i1, w = _lerp_index(size, m, dev, dt, centre)
    out = torch.empty((size, size, size), device=dev, dtype=dt)
    step = max(1, REGRID_SLAB // max(m * m, size * size))
    for a in range(0, size, step):              # per slab of output planes: z, then y, then x
        b = min(size, a + step)
        s = torch.lerp(v.index_select(0, i0[a:b]), v.index_select(0, i1[a:b]), w[a:b, None, None])
        s = torch.lerp(s.index_select(1, i0), s.index_select(1, i1), w[:, None])
        out[a:b] = torch.lerp(s.index_select(2, i0), s.index_select(2, i1), w)
    return out


def nearest_index(x, size: int, m: int) -> np.ndarray:
    """The m-grid voxel nearest to coordinate x of a size grid over the same box: floor(x (m / size) + 0.5) in
    [0, m - 1], in grid_coords' order of operations (x m / size rounds some halves the other way: n 66, m 45).
    regrid_nearest and the mask editor's segment colours both use it."""
    return np.clip(np.floor(np.asarray(x, np.float64) * (m / size) + 0.5).astype(np.int64), 0, m - 1)


def regrid_nearest(v: torch.Tensor, size: int) -> torch.Tensor:
    """regrid for labels: the input voxel nearest to i x m / size (floor(x + 0.5): halves up, so the runs of output
    voxels per input voxel are regular; at most the last)."""
    m = v.shape[0]
    if m == size:
        return v
    idx = torch.as_tensor(nearest_index(np.arange(size), size, m), device=v.device)
    # (one gather: the same values as three index_selects, whose last - along the contiguous axis - took 2.7 - 5.5 s
    # on the CPU for a 256 - 512 px target, most of a MaskCreate job's make_mask)
    return v[idx[:, None, None], idx[None, :, None], idx[None, None, :]]


def solvent_stats(lp: torch.Tensor, apix: float, diameter_a: float | None) -> tuple[float, float]:
    """Mean and robust standard deviation of a low-passed map in its solvent: outside the particle's sphere
    (diameter_a; default 70 % of the box) and inside the box's inscribed sphere (the corners hold nothing measured)."""
    n = lp.shape[0]
    r = torch.arange(n, device=lp.device, dtype=torch.float32) - n // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2) * apix
    r_in = 0.5 * (diameter_a if diameter_a else 0.7 * n * apix)
    sel = (rr > r_in) & (rr < 0.5 * n * apix)
    if int(sel.sum()) < 1000:
        sel = rr > 0.4 * n * apix
    x = lp[sel]
    med = x.median()
    mad = (x - med).abs().median()
    return float(med), float(1.4826 * mad)


def _components(m: np.ndarray, keep_frac: float, info: dict | None = None, max_pieces: int = 0) -> np.ndarray:
    """The connected pieces of a binary map at least keep_frac of the largest one (and only the max_pieces largest of
    those, when > 0). info: pieces, pieces_kept, piece_voxels (the largest first, up to 12)."""
    # Empty planes cannot connect components. Cropping preserves their
    # scan order, which also breaks ties when max_pieces limits the set.
    bounds = np.s_[:]
    if m.ndim == 3 and m.size >= 64 ** 3:
        xy = m.any(axis=0)
        if not xy.any():
            if info is not None:
                info.update(pieces=0, pieces_kept=0, piece_voxels=[])
            return m
        occupied = (m.any(axis=(1, 2)), xy.any(axis=1), xy.any(axis=0))
        bounds = tuple(slice(v.argmax(), len(v) - v[::-1].argmax()) for v in occupied)
    core = m[bounds]
    lab, n = ndimage.label(core)
    if info is not None:
        info.update(pieces=int(n), pieces_kept=int(n), piece_voxels=[int(m.sum())] if n == 1 else [])
    if n <= 1:
        return m
    # bincount widens to machine integers. Omit the background first.
    sizes = np.bincount(lab[core] if core.dtype == np.bool_ else lab[core != 0])[1:]
    keep = np.flatnonzero(sizes >= keep_frac * sizes.max()) + 1
    if max_pieces > 0 and len(keep) > max_pieces:
        keep = keep[np.argsort(-sizes[keep - 1], kind="stable")[:max_pieces]]
    if info is not None:
        info["pieces_kept"] = int(len(keep))
        info["piece_voxels"] = [int(x) for x in np.sort(sizes)[::-1][:12]]
    accepted = np.zeros(n + 1, dtype=bool)
    accepted[keep] = True
    result = np.zeros(m.shape, dtype=bool)
    result[bounds] = accepted[lab]
    return result


def _soften(core: np.ndarray, vox: float, extend_a: float, soft_a: float, dist: bool = False):
    """Distance (A) from the binary core -> 1 within extend_a, cosine to 0 over soft_a beyond it. dist: also return
    that distance (the mask editor's margins)."""
    if not core.any():                  # scipy's transform of an image with no background measures from its corner
        d = np.full(core.shape, np.inf)
        out = np.zeros(core.shape, np.float32)
        return (out, d) if dist else out
    d = ndimage.distance_transform_edt(~core) * vox
    x = np.clip((d - extend_a) / max(soft_a, 1e-6), 0, 1)
    out = (0.5 * (1 + np.cos(np.pi * x))).astype(np.float32)
    return (out, d) if dist else out


def _soften_near(core: torch.Tensor, vox: float, extend_a: float, soft_a: float) -> torch.Tensor:
    """_soften on the core's device (a GPU): the same values (to float32 rounding, ~1e-7). The edge needs the distance
    only up to extend_a + soft_a (beyond it the mask is 0), so the squared distance to the core is taken over offsets
    within R = ceil((extend_a + soft_a) / vox) voxels per axis, by three 1D min-plus passes (z, y, x; separable for the
    squared Euclidean distance, exact wherever the true distance is <= R). The scipy transform of the whole grid was
    0.3 s of the 0.35 s of a 200^3 mask (two such masks per iteration in denmod.reference_prior)."""
    r = int(math.ceil((extend_a + soft_a) / vox)) + 1
    far = float(3 * (r + 1) ** 2)
    d2 = torch.where(core.bool(), 0.0, far).float()
    for ax in range(3):
        n = d2.shape[ax]
        out = d2.clone()
        for o in range(1, min(r, n - 1) + 1):
            o2 = float(o * o)
            a = out.narrow(ax, 0, n - o)
            torch.minimum(a, d2.narrow(ax, o, n - o) + o2, out=a)        # the core voxel o further along
            a = out.narrow(ax, o, n - o)
            torch.minimum(a, d2.narrow(ax, 0, n - o) + o2, out=a)        # ... o before
        d2 = out
    x = ((torch.sqrt(d2) * vox - extend_a) / max(soft_a, 1e-6)).clamp_(0, 1)
    return 0.5 * (1 + torch.cos(math.pi * x))


EDGE_VOXELS = 2.0      # make_mask: the soft edge is built on a grid of at least this many voxels per soft_a


def edge_grid(core: np.ndarray, vox: float, n: int, apix: float, soft_a: float) -> tuple[np.ndarray, float]:
    """(core, voxel A) on the grid the soft edge is built on: the working grid while its voxel is at most soft_a /
    EDGE_VOXELS, else the core brought (trilinear, cut at 0.5) to a grid of soft_a / 3 voxels, at most the map's own.
    The working grid's voxel is a quarter of the low-pass: for a coarse map it is larger than the whole edge, the core
    was binary on it and the edge only the interpolation of one working voxel - with extend 3 / soft 6 A the 0.95
    level lay 2.9 A (low-pass 22.5 A), 8 A (45 A) and 12 A (67.5 A) INSIDE the thresholded surface, and extend 0 /
    soft 2 gave the same mask as 3 / 6. Masks on a working voxel up to soft_a / EDGE_VOXELS are as before."""
    nb = core.shape[0]
    if soft_a <= 0 or vox <= soft_a / EDGE_VOXELS or nb >= n or not core.any():
        return core, vox
    nf = min(n, int(math.ceil(n * apix / (soft_a / 3) / 2)) * 2)
    if nf <= nb:
        return core, vox
    return (regrid(torch.as_tensor(core, dtype=torch.float32), nf) >= 0.5).numpy(), n * apix / nf


def _grid(n: int, apix: float, lowpass_a: float) -> tuple[int, float]:
    """Working grid for building a mask: voxels of ~lowpass/4, at most the map's."""
    nb = min(n, max(32, int(math.ceil(n * apix / (lowpass_a / 4) / 2)) * 2))
    return nb, n * apix / nb


def _noise_sd(d: torch.Tensor, a: torch.Tensor) -> float:
    """Robust standard deviation of a low-passed half difference d where the map a is not zero (noise_sigma's core;
    the mask editor measures its working grids with it too)."""
    sel = a.abs() > 1e-12 * a.abs().max()
    x = d[sel] if int(sel.sum()) > 1000 else d.reshape(-1)
    return float(1.4826 * (x - x.median()).abs().median())


def noise_sigma(h1: torch.Tensor, h2: torch.Tensor | None, nb: int, vox: float, lp_a: float) -> float:
    """Noise standard deviation of the low-passed average of two half maps: (h1 - h2) / 2 is pure noise with the
    statistics of the average, everywhere (also inside the particle, and in a map already masked to a sphere, whose
    solvent is zero), restricted to where the halves are not both zero. h2 None: h1 is that half difference."""
    d = _lowpass(_resize(h1.float() if h2 is None else 0.5 * (h1.float() - h2.float()), nb), vox, lp_a)
    a = d if h2 is None else _resize(0.5 * (h1.float() + h2.float()), nb)
    return _noise_sd(d, a)


LOWPASS_MIN_A = 8.0         # auto_mask's low-pass: 1.5 x the resolution, at least this ...
LOWPASS_BOX = 0.25          # ... and at most this share of the box (a wider one keeps no shape), never below 15 A.
# Older jobs capped the low-pass at 15 A: on a map coarser than 10 A the noise between 15 A and its resolution set
# the threshold (k noise sd measured at 15 A), so only the brightest density stayed - a C1 tube at 30 A (subtomograms at
# helical poses, box 144 at 5 A) kept one side of its wall: 4.5 % of the box, 69 % of the low-passed density outside,
# 16.7 A reported against 28.8 A in the sphere. At its own resolution (45 A) the same threshold keeps the whole wall:
# 20 % of the box, 0.6 % outside, 27.7 A. Maps finer than 10 A: the same low-pass as before, the same mask.


def lowpass_dynamic(res_a: float) -> float:
    """The low-pass of refine_particles' dynamic (and static) alignment masks: the rule before lowpass_for,
    min(15, max(8, 1.5 x res_a)). Those masks are made only below 15 A, where lowpass_for gives 15 - 22.5 A for maps at
    10 - 15 A and would change the masks and so the poses of SPA refinements (32 of 135 benchmark refinements ending
    near 3 A passed through that band); the report / final masks and the coarse-map paths (tomography, STA) use
    lowpass_for."""
    return min(15.0, max(LOWPASS_MIN_A, 1.5 * float(res_a)))


def lowpass_for(res_a: float, box_a: float) -> float:
    """auto_mask's low-pass (A) for a map of this resolution and box: 1.5 x res_a, at least LOWPASS_MIN_A, at most
    LOWPASS_BOX x the box but never below 15 A (the old cap: a map finer than 10 A keeps its old low-pass)."""
    return min(max(LOWPASS_MIN_A, 1.5 * float(res_a)), max(15.0, LOWPASS_BOX * float(box_a)))


def auto_mask(vmap: torch.Tensor, apix: float, res_a: float | None = None, lowpass_a: float | None = None,
              k_sigma: float = 6.0, min_frac: float = 0.03, extend_a: float = 3.0, soft_a: float = 6.0,
              keep_frac: float = 0.05, diameter_a: float | None = None, halves=None,
              info: dict | None = None, noise_sd: float | None = None) -> torch.Tensor:
    """Soft solvent mask of a real map (n^3, apix). res_a: the map's resolution (sets the low-pass to 1.5 x res_a,
    at least 8 A, at most a quarter of the box but never below 15 A: lowpass_for - maps finer than 10 A get the mask
    they always got; lowpass_a overrides). Threshold: k_sigma noise standard deviations above the solvent level, the
    noise from the half maps (halves=(h1, h2): their difference) or else from the solvent outside the particle; at
    least min_frac of the low-passed map's peak. noise_sd: that noise level already measured (noise_sigma of the same
    halves, grid and low-pass: two masks from one pair of halves measure it once). info (dict): filled with the
    numbers used."""
    n = vmap.shape[0]
    lp_a = lowpass_a or (lowpass_for(res_a, n * apix) if res_a else 12.0)
    nb, vox = _grid(n, apix, lp_a)
    v = _resize(vmap.float(), nb)
    lp = _lowpass(v, vox, lp_a)
    if noise_sd is not None:
        mu, sd = 0.0, float(noise_sd)
    elif halves is not None:        # (h1, h2), or (half difference, None)
        mu, sd = 0.0, noise_sigma(halves[0], halves[1], nb, vox, lp_a)
    else:
        mu, sd = solvent_stats(lp, vox, diameter_a)
    peak = float(lp.max())
    thr = max(mu + k_sigma * sd, mu + min_frac * (peak - mu))
    core = _components((lp > thr).cpu().numpy(), keep_frac, info)
    if gpu.is_gpu(vmap.device):     # the same edge on the GPU (_soften_near), ~10x faster than scipy's transform
        soft = _soften_near(torch.as_tensor(core, device=vmap.device), vox, extend_a, soft_a)
    else:
        soft = torch.as_tensor(_soften(core, vox, extend_a, soft_a), device=vmap.device)
    out = regrid(soft, n)
    if info is not None:
        info.update(lowpass_a=round(lp_a, 2), threshold=thr, threshold_sigma=round((thr - mu) / max(sd, 1e-12), 2),
                    threshold_of_peak=round((thr - mu) / max(peak - mu, 1e-12), 4),
                    threshold_frac_max=round(thr / max(peak, 1e-30), 4), extend_a=extend_a, soft_a=soft_a,
                    core_volume_a3=float(core.sum() * vox ** 3), working_grid=nb)
    return out.clamp(0, 1)


# ------------------------------------------------------------------------------------------------ the cut check
# A mask that cuts the particle - the safety net behind auto_mask's low-pass at the map's resolution (lowpass_for).
# Before that, auto_mask's threshold was k noise sd of the half maps' difference at a low-pass of at most 15 A; on a map
# whose resolution is coarser, the noise between the two resolutions set the threshold. A helical tube reconstructed in C1 at helical poses (box 144 at 5 A, FSC 0.143 of the half maps 30 A): the
# noise sd at 15 A was 13 % of the low-passed peak, so 5 sd = 0.65 of the peak; the tube wall varies 3 - 4 x around
# the circumference at a given height (the bright side turning with z), so only one side of each section stayed: 4.5 %
# of the box, 69 % of the low-passed density outside, the corrected FSC in that mask 16.7 A against 28.8 A in the sphere
# and 31.3 A unmasked. At the map's own resolution (low-pass 1.5 x 30 A, no 15 A cap) the same rule kept the whole
# wall: 20 % of the box, 0.6 % outside, 27.7 A. checked_auto_mask makes auto_mask's mask as before and keeps it when
# it passes the check (a compact particle's mask is the same tensor), else widens it step by step.
OUTSIDE_MAX = 0.02          # the share of the low-passed density beyond the mask's soft edge a mask may leave out
                            # (sharpen.postprocess's warning: the same rule)
OUTSIDE_LOWPASS_A = 15.0    # ... that density: the map low-passed to this (A), voxels above OUTSIDE_LEVEL of its peak
OUTSIDE_LEVEL = 0.15
OUTSIDE_EDGE = 0.05         # ... outside = where the mask is below this
# The guard: a mask that keeps little of the box or falls into many pieces is the shape of a cut (one side of a tube,
# blobs of the brightest density); such a mask passes only with at most GUARD_OUTSIDE outside, else it is widened like
# a cutting one (never written silently). A compact particle in a large box keeps a small share with ~0 outside
# (T20S Refine3D report masks 0 - 0.12 %): unchanged.
GUARD_SHARE = 0.08          # a mask holding less than this share of the box (sum of its values / voxels) ...
GUARD_PIECES = 5            # ... or this many separate pieces (mask >= 0.5 on the check's grid) or more ...
GUARD_OUTSIDE = 0.01        # ... may leave at most this share of the strong density outside it


class StrongDensity:
    """The map's strong low-passed density, made once for every mask a check compares with it: the map Fourier-cropped
    to auto_mask's working grid for OUTSIDE_LOWPASS_A (voxels of ~lowpass / 4: 3.75 A), low-passed there, voxels above
    OUTSIDE_LEVEL of its peak. outside(mask): the share of them where the mask (trilinear on that grid) is below
    OUTSIDE_EDGE. On the map's device; after an out-of-memory error there, on the CPU (`device` says which)."""

    def __init__(self, vmap: torch.Tensor, apix: float, res_a: float | None = None):
        v = torch.as_tensor(vmap)
        self.n = int(v.shape[0])
        # res_a (the map's resolution): a map coarser than 10 A is judged at auto_mask's low-pass for it (lowpass_for),
        # not 15 A - at 15 A the noise of a 37 A map fills 9 % of the box with "strong density" and every mask cuts it
        self.lowpass_a = max(OUTSIDE_LOWPASS_A, lowpass_for(res_a, self.n * apix)) if res_a else OUTSIDE_LOWPASS_A
        self.nb, self.vox = _grid(self.n, apix, self.lowpass_a)
        self.dens = gpu.retry_on_oom(lambda: self._make(v, self.nb, self.vox, self.lowpass_a),
                                     lambda: self._make(v.detach().cpu(), self.nb, self.vox, self.lowpass_a))
        self.device = self.dens.device
        self.count = self.dens.sum().clamp_min(1)

    @staticmethod
    def _make(v, nb, vox, lowpass_a=OUTSIDE_LOWPASS_A):
        lp = _lowpass(_resize(v.float(), nb), vox, lowpass_a)
        return lp > OUTSIDE_LEVEL * lp.max()

    def _grid_mask(self, mask: torch.Tensor, device=None) -> torch.Tensor:
        m = torch.as_tensor(mask).float().to(self.device if device is None else device)
        if m.shape[0] != self.nb:
            m = regrid(m, self.nb)
        return m

    def pieces(self, mask: torch.Tensor) -> int:
        """Separate pieces of the mask (>= 0.5, face-connected) on this grid."""
        from scipy import ndimage
        m = gpu.retry_on_oom(lambda: self._grid_mask(mask),             # (out of memory: regridded on the CPU)
                             lambda: self._grid_mask(torch.as_tensor(mask).detach().cpu(), device="cpu"))
        return int(ndimage.label((m >= 0.5).cpu().numpy())[1])

    def judge(self, mask: torch.Tensor, limit: float = OUTSIDE_MAX) -> dict:
        """The cut check of one mask: density_outside, box_share, pieces, suspect (small or in pieces: GUARD_*), the
        limit that applies (GUARD_OUTSIDE for a suspect mask), passes."""
        o = self.outside(mask)
        share = float(torch.as_tensor(mask).float().mean())
        pcs = self.pieces(mask)
        suspect = share < GUARD_SHARE or pcs >= GUARD_PIECES
        lim = min(limit, GUARD_OUTSIDE) if suspect else limit
        return dict(density_outside=o, box_share=share, pieces=pcs, suspect=suspect, limit=lim, passes=o <= lim)

    def outside(self, mask: torch.Tensor, along_z: bool = False) -> float:
        def on_cpu():
            self.dens, self.device = self.dens.cpu(), torch.device("cpu")
            self.count = self.count.cpu()
            return self._grid_mask(torch.as_tensor(mask).detach().cpu())
        m = gpu.retry_on_oom(lambda: self._grid_mask(mask), on_cpu)
        if along_z:
            m = m.amax(dim=0, keepdim=True).expand_as(m)
        return float((self.dens & (m < OUTSIDE_EDGE)).sum() / self.count)


def density_outside(vmap: torch.Tensor, mask: torch.Tensor, apix: float, along_z: bool = False,
                    res_a: float | None = None) -> float:
    """The share of the map's strong low-passed density (OUTSIDE_LOWPASS_A, above OUTSIDE_LEVEL of its peak) where the
    mask is below OUTSIDE_EDGE: a mask that cuts the particle (sharpening and mask_report use this rule; measured on
    the ~3.75 A working grid of StrongDensity). along_z: the mask taken as its maximum over z at each (y, x) (a helical
    mask: its taper beyond the central z_percentage is by design; what it must not cut is the filament's
    cross-section). res_a: the map's resolution (a map coarser than 10 A is judged at its own low-pass: StrongDensity)."""
    return StrongDensity(vmap, apix, res_a=res_a).outside(mask, along_z=along_z)


def cut_warning(rec: dict) -> str | None:
    """The warning of a checked mask's record (checked_auto_mask / check_given_mask), None when it passed as made."""
    k, o = rec.get("kind"), rec.get("density_outside")
    first = rec.get("density_outside_first", 0) * 100
    cut = (f"the automatic solvent mask cut the particle ({first:.1f} % of the low-passed density outside it"
           + (f"; the mask held {rec['first_box_share'] * 100:.1f} % of the box in {rec['first_pieces']} piece(s), and a "
              f"small or fragmented mask may leave at most {GUARD_OUTSIDE * 100:g} % outside" if rec.get("first_suspect")
              else "") + ")")
    if k == "auto widened":
        return (f"{cut}: widened ({rec['widened_by']}) until {o * 100:.1f} % lay outside; the resolution is measured "
                f"in the widened mask")
    if k == "sphere":
        why = rec.get("reason") or f"{cut} and no wider automatic mask held it"
        return (f"{why}: the resolution is measured in the soft sphere - give a mask (MaskCreate) for a masked "
                f"resolution")
    if k in ("given", "helical") and o is not None and o > OUTSIDE_MAX:
        what = "the helical mask's cross-section" if k == "helical" else "the given mask"
        return (f"{o * 100:.1f} % of the low-passed density lies outside {what}: it cuts the particle, and the "
                f"resolution in it reads finer than the particle's - make the mask larger")
    return None


def to_sphere(rec: dict, sphere: torch.Tensor | None, vmap: torch.Tensor, apix: float, reason: str,
              res_a: float | None = None) -> dict:
    """A checked record turned into the sphere fallback (a caller that drops its automatic mask after the check: nearly
    empty, or no mask at all): kind sphere, the reason, the sphere's own numbers, its warning - not a stale one."""
    rec.update(kind="sphere", reason=reason)
    rec.pop("widened_by", None)
    if sphere is not None:
        rec.update(density_outside=round(density_outside(vmap, sphere, apix, res_a=res_a), 4),
                   box_share=round(float(torch.as_tensor(sphere).float().mean()), 4))
    rec["warning"] = cut_warning(rec)
    return rec


def checked_auto_mask(vmap: torch.Tensor, apix: float, res_a: float | None = None, sphere: torch.Tensor | None = None,
                      record: dict | None = None, limit: float = OUTSIDE_MAX, **kw) -> torch.Tensor | None:
    """auto_mask(vmap, apix, res_a, **kw), checked: when more than `limit` of the low-passed density lies outside it
    (density_outside; a small or fragmented mask - GUARD_SHARE / GUARD_PIECES - may leave only GUARD_OUTSIDE) it is
    made again, wider, until the limit holds - first at twice its low-pass (at most a quarter of the box), then with 3
    and 2 noise sd (pieces down to
    1 % of the largest kept), then grown by half the low-pass; if none holds, `sphere` (the caller's soft sphere;
    None: returned as None - the caller uses its own). A mask that passes as made is returned as made (the same
    tensor: maps whose mask passes are unchanged). The strong density is made once (StrongDensity) for every try.
    record (dict): kind "auto" / "auto widened" / "sphere", density_outside (of the mask returned; the sphere's when it
    is that), density_outside_first, box_share, steps (each try: lowpass_a, k_sigma, extend_a, density_outside,
    box_share), widened_by, warning."""
    rec = {} if record is None else record
    info = {}
    m0 = auto_mask(vmap, apix, res_a=res_a, info=info, **kw)
    sd = StrongDensity(vmap, apix, res_a=res_a)
    j0 = sd.judge(m0, limit)
    o0 = j0["density_outside"]
    rec.update(kind="auto", density_outside=round(o0, 4), density_outside_first=round(o0, 4),
               box_share=round(j0["box_share"], 4), pieces=j0["pieces"], limit=round(j0["limit"], 4),
               lowpass_a=info.get("lowpass_a"), threshold_sigma=info.get("threshold_sigma"), steps=[])
    if j0["passes"]:
        return m0
    rec.update(first_box_share=round(j0["box_share"], 4), first_pieces=j0["pieces"], first_suspect=j0["suspect"])
    lp0 = float(info.get("lowpass_a") or 12.0)
    cap = max(15.0, LOWPASS_BOX * vmap.shape[0] * apix)  # (a low-pass wider than a quarter of the box keeps no shape)
    lp1 = min(2 * lp0, cap) if lp0 < 0.99 * cap else lp0
    k0 = float(kw.get("k_sigma", 6.0))
    ext0 = float(kw.get("extend_a", 3.0))
    base = {k: v for k, v in kw.items() if k not in ("lowpass_a", "k_sigma", "extend_a", "keep_frac")}
    tries = ([(lp1, k0, ext0, kw.get("keep_frac", 0.05), f"low-pass {lp1:.0f} A")] if lp1 > lp0 else []) + [
             (lp1, min(k0, 3.0), ext0, 0.01, f"low-pass {lp1:.0f} A, threshold 3 sd"),
             (lp1, min(k0, 2.0), ext0, 0.01, f"low-pass {lp1:.0f} A, threshold 2 sd"),
             (lp1, min(k0, 2.0), ext0 + 0.5 * lp1, 0.01, f"low-pass {lp1:.0f} A, threshold 2 sd, grown "
                                                          f"{ext0 + 0.5 * lp1:.0f} A")]
    for lp, k, ext, kf, why in tries:
        m = auto_mask(vmap, apix, lowpass_a=lp, k_sigma=k, extend_a=ext, keep_frac=kf, **base)
        j = sd.judge(m, limit)
        o = j["density_outside"]
        rec["steps"].append(dict(lowpass_a=round(lp, 2), k_sigma=k, extend_a=round(ext, 2), density_outside=round(o, 4),
                                 box_share=round(j["box_share"], 4), pieces=j["pieces"]))
        if j["passes"] and float(m.max()) >= 0.5:
            rec.update(kind="auto widened", density_outside=round(o, 4), box_share=round(j["box_share"], 4),
                       pieces=j["pieces"], widened_by=why, lowpass_a=round(lp, 2), threshold_sigma=k)
            rec["warning"] = cut_warning(rec)
            return m
    rec.update(kind="sphere")
    rec.pop("pieces", None)
    if sphere is not None:
        rec.update(density_outside=round(sd.outside(sphere), 4), box_share=round(float(sphere.mean()), 4))
    rec["warning"] = cut_warning(rec)
    return sphere


def check_given_mask(vmap: torch.Tensor, mask: torch.Tensor, apix: float, kind: str = "given",
                     record: dict | None = None, res_a: float | None = None) -> dict:
    """The cut check of a mask the job did not make (the user's: kept, a warning when it cuts) or a helical mask (its
    cross-section: along_z). Returns record: kind, density_outside, box_share, warning (when it cuts)."""
    rec = {} if record is None else record
    o = density_outside(vmap, mask, apix, along_z=kind == "helical", res_a=res_a)
    rec.update(kind=kind, density_outside=round(o, 4), box_share=round(float(torch.as_tensor(mask).float().mean()), 4),
               limit=OUTSIDE_MAX)
    w = cut_warning(rec)
    if w:
        rec["warning"] = w
    return rec


# ------------------------------------------------------------------------------------------------ mask tightening
# How a refinement's dynamic mask follows the resolution (refine_particles(mask_tighten=...), the `mask_tighten` setting
# of Refine3D / HeteroRefine / LocalRefine with a dynamic mask). "off" (default) is auto_mask as it always was: the map
# low-passed to 1.5 x the resolution at least 8 A, at most a quarter of the box but never below 15 A: masking.lowpass_for, a threshold of 5 noise standard deviations (at least 3 % of the
# peak), 3 A of ones and a 6 A cosine edge - the same mask at 3 A as at 5.3 A. The other modes change it once the map is
# finer than TIGHTEN_FROM_A and reach their tight end at TIGHTEN_TO_A (linear in the resolution between them):
#   edges        the same threshold and low-pass; the ones shrink 3 -> 1.5 A and the edge 6 -> 4.5 A
#   peak         cryoSPARC's dynamic mask: the map low-passed to the resolution itself, threshold 20 % of its peak (at
#                least 5 noise sd), 6 A of ones and an 8 A edge (its "near" 6 / "far" 14 A) at every resolution; it
#                tightens by itself as the map sharpens (the peak rises against weak and disordered density)
#   peak_edges   peak with the ones 6 -> 3 A and the edge 8 -> 5 A (near 6 -> 3, far 14 -> 8 A)
# Static check on finished refinements' half maps at their resolution (mask volume in M A^3 = sum of the mask's values,
# corrected masked FSC 0.143, share of the docked model's atoms where the mask is >= 0.99): CB1 in a micelle (3.55 A,
# 6N4B) off 0.78 / 3.55 A / 1.000, edges 0.66 / 3.51 / 0.984, peak 0.48 / 3.39 / 0.992 (the micelle left out),
# peak_edges 0.31 / 3.31 / 0.950 (1.2 % of the atoms under 0.5: it cuts protein); HCN1 (4.25 A, 5U6O) 1.30 / 1.18 /
# 1.37 / 1.13, FSC within 0.01 A; beta-gal (2.90 A, 6CVM) 1.27 / 1.07 (0.965) / 1.41 / 1.02, 2.90 / 2.89 / 2.91 / 2.89 A.
# The low-pass alone (1.5 x res down to 4.5 A instead of 8 A) moved the volume < 4 %: the edges and the threshold set
# it, so it is not a mode of its own. Refinements with each mode: jobs.Refine3DSettings.mask_tighten's comment.
TIGHTEN_MODES = ("off", "edges", "peak", "peak_edges")
TIGHTEN_FROM_A = 8.0        # the schedules start here (coarser maps: their start values) ...
TIGHTEN_TO_A = 3.0          # ... and reach their tight end here (finer maps: the tight end)
EDGES_START = (3.0, 6.0)    # "edges": (ones, cosine edge) in A at TIGHTEN_FROM_A = auto_mask's own
EDGES_TIGHT = (1.5, 4.5)    # ... at TIGHTEN_TO_A (1 / 4 A left 4-9 % of a docked model's atoms under 0.99)
PEAK_FRAC = 0.2             # "peak": threshold as a share of the low-passed map's peak (cryoSPARC's 0.2)
PEAK_START = (6.0, 8.0)     # ... (ones, edge): cryoSPARC's near 6 A, far 14 A
PEAK_TIGHT = (3.0, 5.0)     # "peak_edges" at TIGHTEN_TO_A: near 3 A, far 8 A


def tighten_mode(mode) -> str:
    """A mask_tighten setting checked: one of TIGHTEN_MODES ("" / None: "off")."""
    m = str(mode or "off").strip().lower()
    if m not in TIGHTEN_MODES:
        raise ValueError(f"mask_tighten {mode!r}: one of {', '.join(TIGHTEN_MODES)}")
    return m


def tighten_settings(res_a: float, mode: str = "off") -> dict:
    """auto_mask's keyword arguments (k_sigma, and lowpass_a / min_frac / extend_a / soft_a where the mode sets them)
    for a refinement's dynamic mask of a map at resolution res_a (A) - see "mask tightening" above. "off" gives
    {"k_sigma": 5.0}: the refinements' mask as it always was."""
    m = tighten_mode(mode)
    if m == "off":
        return dict(k_sigma=5.0)
    f = min(1.0, max(0.0, (TIGHTEN_FROM_A - float(res_a)) / (TIGHTEN_FROM_A - TIGHTEN_TO_A)))

    def lerp(a, b):
        return round(a + f * (b - a), 3)

    if m == "edges":
        return dict(k_sigma=5.0, extend_a=lerp(EDGES_START[0], EDGES_TIGHT[0]),
                    soft_a=lerp(EDGES_START[1], EDGES_TIGHT[1]))
    near, soft = PEAK_START if m == "peak" else (lerp(PEAK_START[0], PEAK_TIGHT[0]), lerp(PEAK_START[1], PEAK_TIGHT[1]))
    return dict(k_sigma=5.0, min_frac=PEAK_FRAC, lowpass_a=float(res_a), extend_a=near, soft_a=soft)


# ------------------------------------------------------------------------------------------------ user masks
def _region(n: int, apix: float, shape: dict, dev) -> torch.Tensor:
    """Boolean region of a sphere {"sphere": [x, y, z, r]} or box {"box": [x0, y0, z0, x1, y1, z1]} in A, map
    coordinates from the box corner (as ChimeraX shows them for a map at the origin: voxel i at i x apix), x fastest
    (array [z, y, x]). On a working grid (n = nb, apix = vox) voxel j sits at j x vox, _resize's frame."""
    c = torch.arange(n, device=dev, dtype=torch.float32) * apix
    z, y, x = c[:, None, None], c[None, :, None], c[None, None, :]
    if "sphere" in shape:
        cx, cy, cz, r = shape["sphere"]
        return (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r * r
    if "box" in shape:
        x0, y0, z0, x1, y1, z1 = shape["box"]
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)
    if "cylinder" in shape:                     # along z (a helix's axis): [x, y, r] or [x, y, r, z0, z1]
        c = list(shape["cylinder"])
        cx, cy, r = c[:3]
        z0, z1 = (c[3], c[4]) if len(c) >= 5 else (-math.inf, math.inf)
        return ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) & (z >= z0) & (z <= z1)
    raise ValueError(f"region {shape}: use {{'sphere': [x, y, z, r]}}, {{'box': [x0, y0, z0, x1, y1, z1]}} or "
                     f"{{'cylinder': [x, y, r, z0, z1]}} (A)")


def segment_map(vmap: torch.Tensor, apix: float, core: np.ndarray, vox: float, lp: torch.Tensor, n_max: int = 20,
                min_sep_a: float = 20.0, everywhere: bool = False) -> np.ndarray:
    """Split a binary core (working grid) into segments around the strongest peaks of the low-passed map lp that are
    at least min_sep_a apart (every core voxel joins its nearest peak): labels 1..k, 0 outside (everywhere: every
    voxel of the box labelled by its nearest peak, for colouring a map by segment)."""
    a = lp.cpu().numpy()
    a = np.where(core, a, -np.inf)
    size = max(3, int(round(min_sep_a / vox)) | 1)
    peaks = (a == ndimage.maximum_filter(a, size=size)) & core
    idx = np.argwhere(peaks)
    if not len(idx):
        return core.astype(np.int32)
    idx = idx[np.argsort(-a[tuple(idx.T)])][:n_max]
    seeds = np.zeros(core.shape, np.int32)
    seeds[tuple(idx.T)] = np.arange(1, len(idx) + 1)
    _, ind = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    lab = seeds[tuple(ind)]
    return lab.astype(np.int32) if everywhere else np.where(core, lab, 0).astype(np.int32)


# ------------------------------------------------------------------------------------------------ markers and strokes
# What a user points at on the map (the mask editor; or written by hand): A from the map's corner with voxel i at i x
# pixel size, as LocalRefine's fulcrum and the viewer's pick - on a working grid voxel j at j x vox (a Fourier crop keeps
# voxel 0 where it is), so a marker lands on the low-passed density it was placed on. Regions (above) use the same
# frame, and the finished mask is brought to the map's grid in it (regrid).
DOMAIN_MIN_A3 = 15000.0     # neither side of a cut is smaller than this (a 12 kDa domain at its threshold)
DOMAIN_POWER = 1.0          # a cut's cost: its conductance / (the smaller side's volume)^this. 2/3 (a neck's shape
                            # alone) stopped at a Fab's elbow more often: EMD-37137, a remove mark and keep marks 0.50 vs
                            # 0.97 IoU with the Fab; 1 prefers the larger domain. Taking the largest side within 1.5 - 2 x
                            # the lowest cost was worse (0.76 - 0.87)
DOMAIN_GROUNDS = 5          # a mark on one side only: this many far points tried as the other side
DOMAIN_NECK = 0.2           # a cut this costly or worse is no neck, the piece is one domain (real necks 0.004 - 0.06,
                            # a Gaussian blob 0.23; size-free cost, see _Net.sweep)
DOMAIN_CRUMB_A3 = 1500.0    # islands left by a cut under this volume go with what surrounds them
DOMAIN_SNAP_A = 25.0        # a domain marker this far from any density still seeds the nearest density
DOMAIN_FINE_VOXELS = 400000  # pieces larger than this are solved on 2 x their working grid

FORM_LISTS = "numbers separated by spaces; in a form field a comma or ';' starts the next entry"


def parse_marker(text) -> dict:
    """'remove domain x y z r' / 'keep sphere x y z r' (A) -> {action, mode, xyz, r}. Commas between the numbers count
    as spaces in an entry given whole; a form field splits on them (parse_erase)."""
    if isinstance(text, dict):
        return text
    p = str(text).replace(",", " ").split()
    try:
        action, mode, vals = p[0].lower(), p[1].lower(), [float(v) for v in p[2:]]
    except (IndexError, ValueError):
        action, mode, vals = "", "", []
    if action not in ("keep", "remove") or mode not in ("domain", "sphere") or len(vals) != 4 or vals[3] < 0:
        raise ValueError(f"marker {text!r}: use 'keep domain x y z r', 'remove domain x y z r', 'keep sphere x y z r' "
                         f"or 'remove sphere x y z r' (A from the map's corner; {FORM_LISTS})")
    return dict(action=action, mode=mode, xyz=vals[:3], r=vals[3])


def parse_stroke(text) -> dict:
    """'remove x y z r x y z r ...' / 'keep x y z r ...' (points + radii, A) -> {action, pts (k x 4 array)}."""
    if isinstance(text, dict):
        return text
    p = str(text).replace(",", " ").split()
    try:
        action, vals = p[0].lower(), [float(v) for v in p[1:]]
    except (IndexError, ValueError):
        action, vals = "", []
    if action not in ("keep", "remove") or not vals or len(vals) % 4:
        raise ValueError(f"stroke {text!r}: use 'remove x y z r x y z r ...' or 'keep x y z r ...' (A from the map's "
                         f"corner; {FORM_LISTS})")
    return dict(action=action, pts=np.asarray(vals, np.float64).reshape(-1, 4))


def parse_erase(text) -> dict:
    """'inside x y z r' / 'outside x y z r' (A from the map's corner, voxel i at i x pixel size) -> {side, xyz, r}: the
    map's density erased (set to 0) inside or outside that sphere before the mask is made. Commas between the numbers
    are read as spaces in an entry given whole (a Python list item, the editor's list), but a form field splits its
    entries on commas and ';' (jobspec.coerce), so there the numbers go by spaces - the error says so, as markers' and
    strokes' do."""
    if isinstance(text, dict):
        return text
    p = str(text).replace(",", " ").split()
    try:
        side, vals = p[0].lower(), [float(v) for v in p[1:]]
    except (IndexError, ValueError):
        side, vals = "", []
    if side not in ("inside", "outside") or len(vals) != 4 or vals[3] <= 0 or not all(map(math.isfinite, vals)):
        raise ValueError(f"erase {text!r}: use 'inside x y z r' or 'outside x y z r' (Å from the map's corner, r > 0; "
                         f"{FORM_LISTS})")
    return dict(side=side, xyz=vals[:3], r=vals[3])


def erased_voxels(nb: int, n: int, apix: float, erase=()) -> np.ndarray | None:
    """The working-grid voxels (nb^3, of a map of n^3 at apix) that an erase list sets to 0, or None for none:
    inside / outside each sphere (the union of what each erases, so their order does not matter). Working voxel j
    holds the map at its voxel j n / nb (_resize's crop keeps voxel 0; regrid brings the mask back in that frame), i.e.
    j x vox A from the corner with the map's voxel i at i x apix - the frame of markers (_ball), regions and the
    viewer's pick, so the density erased is the density inside the sphere where the user placed it. The editor's
    viewer hides the sphere on its own payload grid (web/erasegeom.js: shown voxel centres in that same Å frame)."""
    erase = [parse_erase(e) for e in erase]
    if not erase:
        return None
    c = np.arange(nb) * (n * apix / nb)
    out = np.zeros((nb, nb, nb), bool)
    for e in erase:
        sl, ball = sphere_voxels(c, e["xyz"], e["r"])
        if e["side"] == "inside":
            if sl is not None:
                out[sl] |= ball
        else:                                   # everything but the ball: the whole grid, the ball's box given back
            keep = np.zeros_like(out)
            if sl is not None:
                keep[sl] = ball
            out |= ~keep
    return out


def sphere_voxels(c: np.ndarray, xyz, r: float):
    """The voxels of a cube grid (voxel centres c along each axis, A) within r of xyz (x, y, z): (slices of its
    bounding box, boolean ball there; float32 distances on that box only - a whole 600^3 grid in float64 was 1.7 GB
    a sphere) or (None, None) when no centre is inside. web/erasegeom.js erase / paint (the editor's view and
    preview) make the same test."""
    c = np.asarray(c, np.float32)
    r = float(r)
    sl, ax = [], []
    for v in (xyz[2], xyz[1], xyz[0]):                                 # (z, y, x)
        lo, hi = np.searchsorted(c, v - r, "left"), np.searchsorted(c, v + r, "right")
        if hi <= lo:
            return None, None
        sl.append(slice(int(lo), int(hi)))
        ax.append((c[lo:hi] - np.float32(v)) ** 2)
    d2 = ax[0][:, None, None] + ax[1][None, :, None] + ax[2][None, None, :]
    return tuple(sl), d2 <= np.float32(r * r)


def erase_notes(erase, threshold: float) -> list:
    """A warning when the value erased density is set to (0) passes the threshold: a threshold at or below 0. The
    erased spheres still leave the mask (mask_core's `erased`), but so does nothing else: the solvent passes it too."""
    if erase and threshold <= 0:
        return [f"the threshold ({threshold:.4g}) is not above 0, the value erased density is set to: the solvent "
                "passes it too, so the mask is the box less the erased spheres"]
    return []


def erase_map(lp: torch.Tensor, zero: np.ndarray | None) -> torch.Tensor:
    """lp with the erased voxels (erased_voxels) set to 0, as a new tensor (lp itself unchanged). The map is erased
    after its low-pass, on the working grid: a sphere zeroed in the raw map and then low-passed leaves a soft dent
    whose rim (the neighbours' density smeared into it) still passes the threshold, and erasing before the low-pass
    would cost a whole-map FFT per sphere in the editor; zeroed after it, the removal is exactly the sphere, and every
    later step (threshold, pieces, segments, domain cuts, strokes, the soft edge) works on the erased map."""
    if zero is None:
        return lp
    out = lp.clone()
    out[torch.as_tensor(zero, device=lp.device)] = 0.0
    return out


def _ball(shape, vox: float, xyz, r: float):
    """The working-grid voxels of a ball (voxel j at j x vox; at least the voxel at its centre): (slices, squared
    distances in A^2 there, boolean ball there); None outside the grid."""
    c = np.asarray(xyz[::-1], np.float64) / vox                    # (z, y, x) in voxels
    rv = max(float(r) / vox, 0.5)
    lo = np.maximum(np.floor(c - rv).astype(int), 0)
    hi = np.minimum(np.ceil(c + rv).astype(int) + 1, shape)
    if np.any(hi <= lo):
        return None
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    z, y, x = (((np.arange(a, b) - cc) * vox) ** 2 for a, b, cc in zip(lo, hi, c))
    d2 = z[:, None, None] + y[None, :, None] + x[None, None, :]
    return sl, d2, d2 <= max(float(r), 0.5 * vox) ** 2


class _Net:
    """A piece of the core as a resistor network: voxels joined face to face, the conductance of a joint the cube of the
    lesser low-passed density of its two voxels (0.02 - 1 of the piece's 99th percentile above the threshold, in whole
    steps of 1 / 255: a preview and the job, whose low-passed maps differ by rounding, solve the same system). Thin or
    weak density resists; a domain joined to the rest by a neck has nearly one potential throughout."""

    def __init__(self, comp: np.ndarray, w: np.ndarray):
        from scipy import sparse
        self.comp, self.zz, self.n = comp, np.argwhere(comp), int(comp.sum())
        self.idx = np.full(comp.shape, -1, np.int64)
        self.idx[tuple(self.zz.T)] = np.arange(self.n)
        ii, jj, ww = [], [], []
        for ax in range(3):
            s0, s1 = [slice(None)] * 3, [slice(None)] * 3
            s0[ax], s1[ax] = slice(0, -1), slice(1, None)
            s0, s1 = tuple(s0), tuple(s1)
            i, j = self.idx[s0], self.idx[s1]
            sel = (i >= 0) & (j >= 0)
            ii.append(i[sel])
            jj.append(j[sel])
            ww.append(np.minimum(w[s0][sel], w[s1][sel]))
        self.i, self.j, self.w = np.concatenate(ii), np.concatenate(jj), np.concatenate(ww).astype(np.float64)
        a = sparse.coo_matrix((-self.w, (self.i, self.j)), shape=(self.n, self.n))
        a = a + a.T
        self.lap = (a - sparse.diags(np.asarray(a.sum(1)).ravel())).tocsr()

    def nearest(self, q) -> int:
        return int(np.argmin(((self.zz - np.asarray(q)) ** 2).sum(1)))

    def potential(self, ones, zeros, x0=None, tol: float = 1e-4) -> np.ndarray:
        """Laplace's equation with `ones` at 1 and `zeros` at 0 (conjugate gradients, Jacobi). Written out, products by
        np.sum: scipy's cg goes through threaded BLAS dots, on a busy machine 8 ms each instead of 0.1 (14 s vs 0.3 s per
        change at load 74 on 32 cores), and the same on every machine whatever its BLAS (saved job = preview)."""
        u = np.zeros(self.n)
        fixed = np.zeros(self.n, bool)
        fixed[zeros] = True
        fixed[ones] = True
        u[ones] = 1.0
        free = np.flatnonzero(~fixed)
        if not free.size:
            return u
        lf = self.lap[free][:, free]
        rhs = -(self.lap[free][:, np.flatnonzero(fixed)] @ u[fixed])
        inv = 1.0 / lf.diagonal()
        x = np.zeros(free.size) if x0 is None else x0[free].copy()
        r = rhs - lf @ x
        goal = (tol * np.sqrt(np.sum(rhs * rhs))) ** 2
        z = inv * r
        d = z.copy()
        rz = np.sum(r * z)
        for _ in range(3000):
            if np.sum(r * r) <= goal:
                break
            q = lf @ d
            step = rz / np.sum(d * q)
            x += step * d
            r -= step * q
            z = inv * r
            rz, last = np.sum(r * z), rz
            d = z + (rz / last) * d
        u[free] = x
        return u

    def sweep(self, u: np.ndarray, ones, zeros, vmin: float):
        """The best level of a potential as a cut (a sweep cut): voxels in order of falling potential, each prefix's cut
        conductance / min(its volume, the rest's)^DOMAIN_POWER, both sides >= vmin voxels, ones in and zeros out.
        (selected voxels, cost) or None."""
        order = np.argsort(-u, kind="stable")
        rank = np.empty(self.n, np.int64)
        rank[order] = np.arange(self.n)
        lo, hi = np.minimum(rank[self.i], rank[self.j]), np.maximum(rank[self.i], rank[self.j])
        d = np.zeros(self.n + 1)
        np.add.at(d, lo + 1, self.w)
        np.add.at(d, hi + 1, -self.w)
        cut = np.cumsum(d)[1:]
        v = np.arange(1, self.n + 1)
        m = np.minimum(v, self.n - v)
        cost = cut / np.maximum(m, 1) ** DOMAIN_POWER * self.n ** (DOMAIN_POWER - 2 / 3)    # size-free
        ok = m >= vmin
        ok[:int(rank[ones].max())] = False
        ok[int(rank[zeros].min()):] = False
        if not ok.any():
            return None
        c = np.where(ok, cost, np.inf)
        k = int(np.argmin(c))
        sel = np.zeros(self.n, bool)
        sel[order[:k + 1]] = True
        return sel, float(cost[k])


def _net_pair(comp: np.ndarray, a: np.ndarray, threshold: float):
    """The piece's network and one on 2 x its grid (to choose among far points and start the solves); s: its step."""
    top = float(np.percentile(a[comp], 99))
    q = np.round(255.0 * np.clip((a - threshold) / max(top - threshold, 1e-30), 0.02, 1.0)) / 255.0
    w = (q ** 3).astype(np.float32)

    def coarse(c, x):
        n = np.asarray(c.shape) // 2 * 2
        if np.any(n < 2):
            return None, None
        c, x = c[:n[0], :n[1], :n[2]], x[:n[0], :n[1], :n[2]]
        shape = (n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2)
        cc = c.reshape(shape).mean((1, 3, 5)) >= 0.5
        lab, m = ndimage.label(cc)
        if not m:
            return None, None
        cc = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        return cc, x.reshape(shape).mean((1, 3, 5))
    s = 1
    if int(comp.sum()) > DOMAIN_FINE_VOXELS:
        cc, x = coarse(comp, w)
        comp2, w = cc, x
        s = 2
    else:
        comp2 = comp
    fine = _Net(comp2, w)
    cc, x = coarse(comp2, w) if fine.n > 5000 else (None, None)
    return fine, (_Net(cc, x) if cc is not None and int(cc.sum()) > 200 else None), s


def _solve_side(fine: _Net, rough, ones, zeros, vmin: float):
    """A sweep cut of the potential between ones and zeros, the solve started from the coarse network's."""
    x0 = None
    if rough is not None:
        r1 = sorted({rough.nearest(q // 2) for q in fine.zz[ones]})
        r0 = sorted({rough.nearest(q // 2) for q in fine.zz[zeros]})
        if not set(r1) & set(r0):
            uc = rough.potential(r1, r0)
            g = np.zeros(rough.comp.shape)
            g[tuple(rough.zz.T)] = uc
            near = ndimage.distance_transform_edt(~rough.comp, return_distances=False, return_indices=True)
            q = np.minimum(fine.zz // 2, np.asarray(g.shape) - 1)
            x0 = g[tuple(near[:, q[:, 0], q[:, 1], q[:, 2]])]
    return fine.sweep(fine.potential(ones, zeros, x0), ones, zeros, vmin)


def _far_points(net: _Net, start, k: int) -> list:
    """k voxels spread over the network, each as far as can be from the marked voxels and the others (farthest points)."""
    d = ((net.zz - net.zz[start[0]]) ** 2).sum(1).astype(np.float64)
    for j in start[1:]:
        d = np.minimum(d, ((net.zz - net.zz[j]) ** 2).sum(1))
    out = []
    for _ in range(k):
        j = int(np.argmax(d))
        if d[j] <= 0:
            break
        out.append(j)
        d = np.minimum(d, ((net.zz - net.zz[j]) ** 2).sum(1))
    return out


def _one_side(fine: _Net, rough, ones, vmin: float, every: bool = False) -> list:
    """A mark with nothing given against it: the cut of lowest cost against any of DOMAIN_GROUNDS far points, with the
    mark on its smaller side if any cut has it so (a mark beside a neck has its own domain's tip among the far points:
    that cut has the rest of the map on the mark's side). every (keep marks, on a body more often than on a small domain):
    a smaller side only within 3 x the lowest cost - a patch of the body is no domain - and with the mark on the larger
    side, also the other cuts within 2 x its cost (a body with several Fabs: each its own cut). List of (selected voxels,
    cost, far point), the best first; empty: no cut."""
    net = rough if rough is not None else fine
    if rough is not None:
        o, vm = sorted({rough.nearest(q // 2) for q in fine.zz[ones]}), vmin / 8
    else:
        o, vm = list(ones), vmin
    found = []
    for z in _far_points(net, o, DOMAIN_GROUNDS):
        if z in o:
            continue
        r = net.sweep(net.potential(o, [z]), np.asarray(o), np.asarray([z]), vm)
        if r is not None:
            found.append(((int(r[0].sum()) * 2 > net.n, r[1]), z))
    if not found:
        return []
    low = min(f[0][1] for f in found)
    found.sort(key=lambda x: (every and x[0][1] > 3 * low, x[0]))   # a keep mark: not by a cut far worse than the best
    (big, c0), _ = found[0]
    if not (every and big):
        found = found[:1]
    out = []
    for (_, c), z in found:
        if c > 2 * c0:
            continue
        if net is not fine:
            z = fine.nearest(net.zz[z] * 2)
        if z in set(np.asarray(ones).tolist()):
            continue
        r = _solve_side(fine, rough, ones, np.asarray([z]), vmin)
        if r is not None:
            out.append((r[0], r[1], z))
    return out


def _no_crumbs(core: np.ndarray, out: np.ndarray, lab: np.ndarray, crumb: float) -> np.ndarray:
    """Small islands a level surface leaves in a piece it cut go with what surrounds them: removed islands of a piece
    still present come back, kept islands of a piece that lost voxels go. Whole small pieces stay as they were."""
    gone, m = ndimage.label(core & ~out)
    if m:
        v, first, sz = np.unique(gone, return_index=True, return_counts=True)
        here = set(np.unique(lab[out]).tolist())
        for j, f, c in zip(v.tolist(), first.tolist(), sz.tolist()):
            if j and c < crumb and int(lab.ravel()[f]) in here:
                out[gone == j] = True
    left, m = ndimage.label(out)
    if m:
        v, first, sz = np.unique(left, return_index=True, return_counts=True)
        whole = np.bincount(lab.ravel())
        for j, f, c in zip(v.tolist(), first.tolist(), sz.tolist()):
            if j and c < crumb and c != whole[lab.ravel()[f]]:
                out[left == j] = False
    return out


def domain_split(core: np.ndarray, lp: torch.Tensor, vox: float, threshold: float, markers, info: dict | None = None,
                 cache: dict | None = None):
    """The core with the domains marked 'remove' taken out and, when only 'keep' marks are given, everything but the
    domains marked. A piece of the core is a resistor network of its density (_Net); a domain is one side of the best
    cut through it - the level of the potential between the marks (a sweep cut), so its surface sits in a neck:
    - a remove mark and keep marks on one piece: each remove mark against all the keep marks (the union is taken out);
    - marks of one kind on a piece: each mark against far points of the piece (_one_side), no cut = its whole piece;
      a lone remove mark never takes the main body (the larger side of a cut, the largest piece without a neck): ignored
      with a note, so a click just past a neck does not empty the mask;
    - pieces with no mark stay, except when only keep marks exist (then everything unmarked goes).
    A mark's voxels are the density within its radius, the nearest density when none is. Tested on deposited Fab
    complexes against their models (scripts/maskmarker_eval.py). cache (dict): solved cuts, by the core, for a dragged
    marker to solve only itself."""
    out = core.copy()
    if not markers or not core.any():
        return out
    lab, _ = ndimage.label(core)
    a = lp.cpu().numpy()
    near = None
    marks: dict = {}
    notes = []
    for i, m in enumerate(markers):
        b = _ball(core.shape, vox, m["xyz"], m["r"])
        got = None if b is None else core[b[0]] & b[2]
        if got is None or not got.any():                # off the density: its nearest voxel, when near
            if near is None:
                near = ndimage.distance_transform_edt(~core, return_indices=True)
            c = np.clip(np.round(np.asarray(m["xyz"][::-1]) / vox).astype(int), 0, np.asarray(core.shape) - 1)
            d = float(near[0][tuple(c)]) * vox
            if d > m["r"] + DOMAIN_SNAP_A:
                notes.append(f"marker {i + 1} ({m['action']}) is {d:.0f} Å from the density: ignored")
                continue
            vv = np.asarray([[int(near[1][q][tuple(c)]) for q in range(3)]])
        else:
            vv = np.argwhere(got) + np.asarray([s.start for s in b[0]])
        for piece in np.unique(lab[tuple(vv.T)]):       # a ball across two pieces marks both
            marks.setdefault(int(piece), []).append((m["action"], vv[lab[tuple(vv.T)] == piece]))
    has_remove = any(x[0] == "remove" for v in marks.values() for x in v)
    auto = []
    key0 = None
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab[sl] == i
        here = marks.get(i, [])
        if not here:
            if marks and not has_remove:                # keep marks only: what is not marked goes
                out[sl] &= ~comp
            continue
        kinds = {x[0] for x in here}
        if kinds == {"keep"} and has_remove:            # a keep mark on a piece of its own: that piece stays
            continue
        o = np.asarray([s.start for s in sl])
        vmin = DOMAIN_MIN_A3 / vox ** 3
        ckey = None
        if cache is not None:
            import hashlib
            if key0 is None:                # (vox sets the cut's sizes)
                key0 = hash((core.tobytes(), round(float(threshold), 9), round(float(vox), 6)))
            # the density the cut is solved on: the piece's whole box (the coarse net averages 2 x 2 x 2 blocks, voxels
            # outside the core among them - an erase there changed the cut, not a key of the core's density)
            kd_ = hashlib.blake2b(np.ascontiguousarray(a[sl]).tobytes(), digest_size=16).digest()
            ckey = lambda v, against, kd_=kd_: (key0, i, kd_, v.tobytes(), against)
        fine, rough, step = None, None, 1

        def nets():
            nonlocal fine, rough, step
            if fine is None:
                fine, rough, step = _net_pair(comp, a[sl], threshold)
            return fine

        def ids(v):
            ii = fine.idx[tuple(np.minimum((v - o) // step, np.asarray(fine.comp.shape) - 1).T)]
            ii = ii[ii >= 0]
            return np.unique(ii) if ii.size else np.asarray([fine.nearest((v[0] - o) // step)])

        def to_voxels(sel):
            g = np.zeros(fine.comp.shape, bool)
            g[tuple(fine.zz[sel].T)] = True
            if step == 1:
                return g
            g = g.repeat(2, 0).repeat(2, 1).repeat(2, 2)
            f = np.zeros(comp.shape, bool)
            f[:g.shape[0], :g.shape[1], :g.shape[2]] = g
            return f & comp
        sel = np.zeros(comp.shape, bool)
        if len(kinds) == 2:
            keep = [x[1] for x in here if x[0] == "keep"]
            against = np.concatenate(keep).tobytes()
            for act, v in here:
                if act != "remove":
                    continue
                k = ckey(v, against) if ckey else None
                got = cache.get(k) if ckey else None
                if got is None:
                    nets()
                    z = np.unique(np.concatenate([ids(w) for w in keep]))
                    one = np.setdiff1d(ids(v), z)
                    r = _solve_side(fine, rough, one, z, vmin) if one.size and z.size else None
                    got = dict(sel=None if r is None else to_voxels(r[0]), cost=None if r is None else r[1])
                    if ckey:
                        cache[k] = got
                if got["sel"] is None:
                    notes.append("a remove marker cannot be divided from the keep markers: move them apart")
                else:
                    sel |= got["sel"]
            out[sl] &= ~(sel & comp)
            continue
        kind = kinds.pop()
        whole = False
        off = np.zeros(comp.shape, bool)                # keep marks on the larger side: the parts cut off them
        small = False
        for _, v in here:
            k = ckey(v, kind.encode()) if ckey else None
            got = cache.get(k) if ckey else None
            if got is None:
                nets()
                got = []
                for r in _one_side(fine, rough, ids(v), vmin, every=kind == "keep"):
                    if r[1] <= DOMAIN_NECK:
                        got.append(dict(sel=to_voxels(r[0]), cost=r[1], big=int(r[0].sum()) * 2 > fine.n,
                                        far=(fine.zz[r[2]] * step + o).tolist()))
                if ckey:
                    cache[k] = got
            if not got:
                whole = True
            for g in got:
                if kind == "remove" and g["big"]:           # a click a few A past a neck must not take the whole map
                    notes.append("a remove marker is on the main body, not on a domain cut off from it: ignored. Move it "
                                 "onto the domain, or place a keep marker on what must stay")
                    continue
                if kind == "keep" and g["big"]:
                    off |= ~g["sel"] & comp
                else:
                    sel |= g["sel"]
                    small = small or kind == "keep"
                auto.append(dict(action="keep" if kind == "remove" else "remove", cost=round(float(g["cost"]), 3),
                                 xyz=[round(float(x) * vox, 1) for x in g["far"][::-1]]))
        if whole and kind == "remove" and comp.sum() == np.bincount(lab.ravel())[1:].max():
            notes.append("no neck found around a remove marker on the main piece: ignored. Place a keep marker on what "
                         "must stay, or use a sphere marker or the brush")
        elif whole:
            notes.append(f"no neck found in the piece of a {kind} marker: its whole piece is one domain (place a marker "
                         "on the other side)")
            sel = comp
        if kind == "keep":
            sel = sel | (comp & ~off) if off.any() or not small else sel
            out[sl] &= sel | ~comp
        else:
            out[sl] &= ~(sel & comp)
    out = _no_crumbs(core, out, lab, DOMAIN_CRUMB_A3 / vox ** 3)
    if info is not None:
        info.update(auto_seeds=auto, edit_notes=notes)
    return out


def apply_edits(core: np.ndarray, lp: torch.Tensor, vox: float, threshold: float, markers=(), strokes=(),
                info: dict | None = None, cache: dict | None = None) -> np.ndarray:
    """Markers and strokes on a core. Spheres and strokes are ball sweeps in the order given (sphere markers first):
    remove clears, keep brings back the density above the threshold. They act twice: once before the domains, so a cut
    painted across a neck also separates them, and once after, so what was last painted wins over a domain."""
    markers = [parse_marker(m) for m in markers]
    strokes = [parse_stroke(s) for s in strokes]
    doms = [m for m in markers if m["mode"] == "domain"]
    sweeps = [(m["action"], [[*m["xyz"], m["r"]]]) for m in markers if m["mode"] == "sphere"]
    sweeps += [(s["action"], s["pts"].tolist()) for s in strokes]
    if not doms and not sweeps:
        return core
    a = lp.cpu().numpy()
    base = a > threshold
    v0 = int(core.sum())

    def paint(c):
        for act, pts in sweeps:
            for x, y, z, r in pts:
                b = _ball(c.shape, vox, (x, y, z), r)
                if b is None:
                    continue
                if act == "remove":
                    c[b[0]] &= ~b[2]
                else:
                    c[b[0]] |= b[2] & base[b[0]]
        return c
    out = paint(core.copy())
    if doms:
        out = paint(domain_split(out, lp, vox, threshold, doms, info, cache))
    if info is not None:
        info.update(edit_removed_voxels=v0 - int(out.sum()))
    return out


# ------------------------------------------------------------------------------------------------ local resolution
# A mask from a per-voxel map of how well each part is determined (MaskCreate local_res_mask; docs/wiki/maskcreate.md):
# the local resolution (A, larger = worse) or, from a Modes3D job, the variance its reproducible modes give each voxel
# (larger = more variable). Both read "larger = less solid", so one rule serves both:
#   core      inside the solvent mask, the best local_res_percent (50 %): values <= their percentile
#   variable  inside the solvent mask, the worst local_res_percent (30 %): values >= their (100 - p) percentile
#   whole     the map low-passed region by region to its own local resolution (the mask's low-pass L0 where the map is
#             at its median local resolution d~, L0 d / d~ where it is worse, at most WHOLE_MAX L0), each low-pass
#             measured in its own noise sd: weak, poorly resolved density a single low-pass leaves under the threshold
#             passes it at the low-pass that suits it
LOCAL_PURPOSES = ("off", "core", "variable", "whole")
LOCAL_PERCENT = {"core": 50.0, "variable": 30.0}     # the default share kept, % of the solvent mask's volume
WHOLE_MAX = 3.0         # "whole": the local low-pass at most this x the mask's own
WHOLE_STEP = 1.25       # ... a ladder of low-passes this ratio apart, blended per voxel (localres.ladder_weight)
WHOLE_REACH_A = 12.0    # ... the local resolution read up to this far from the plain mask's core (a refinement's own
                        # mask, where it was measured, lies extend + soft = 9 A beyond its threshold), the nearest such
                        # value further out (outside its mask a local-resolution map holds a fill value)


def values_on_grid(vals: np.ndarray, nb: int) -> np.ndarray:
    """A smooth per-voxel map of the map's box (local resolution, a variance; any cube size, same box in A) on a
    mask's working grid (nb^3): trilinear in _resize's frame (regrid), on the CPU in float32, so the job and
    the mask editor get the same numbers from the same file."""
    t = torch.as_tensor(np.ascontiguousarray(vals, dtype=np.float32))
    if t.shape[0] == nb:
        return t.numpy().copy()
    return regrid(t, nb).numpy()


def local_cut(values: np.ndarray, region: np.ndarray, purpose: str, percent: float = 0.0,
              cut: float = 0.0) -> tuple[float, float]:
    """(cut, share of the region kept in %): core keeps values <= cut, variable values >= cut. cut 0: the percentile
    of the region's values that keeps `percent` % (0: LOCAL_PERCENT) of its voxels."""
    v = values[region]
    if not v.size:
        raise ValueError("the solvent mask is empty: nothing to choose the local resolution's cut from")
    if not cut:
        p = float(percent or LOCAL_PERCENT[purpose])
        if not 0 < p < 100:
            raise ValueError(f"local_res_percent {p:g}: a share between 0 and 100 %")
        cut = float(np.percentile(v, p if purpose == "core" else 100.0 - p))
    kept = (v <= cut) if purpose == "core" else (v >= cut)
    return float(cut), 100.0 * float(kept.mean())


def local_select(region: np.ndarray, vox: float, local: dict, keep_frac: float = 0.05, max_pieces: int = 0,
                 fill_holes: bool = False, info: dict | None = None) -> np.ndarray:
    """core / variable: the part of the binary solvent core `region` (working grid) whose values (local["values"],
    the same grid) fall on the purpose's side of the cut (local_cut with local["percent"] / local["cut"]), its
    connected pieces of at least keep_frac of the largest (the max_pieces largest, > 0) and of at least
    local["min_a3"] A^3, holes filled within the region (fill_holes)."""
    purpose, vals = local["purpose"], local["values"]
    cut, pct = local_cut(vals, region, purpose, local.get("percent") or 0.0, local.get("cut") or 0.0)
    sel = region & ((vals <= cut) if purpose == "core" else (vals >= cut))
    sel = _components(sel, keep_frac, None, max_pieces)
    min_vox = float(local.get("min_a3") or 0.0) / vox ** 3
    dropped = 0
    if min_vox > 0 and sel.any():
        lab, k = ndimage.label(sel)
        sizes = np.bincount(lab.ravel())[1:]
        small = np.flatnonzero(sizes < min_vox) + 1
        dropped = int(len(small))
        if dropped:
            sel &= ~np.isin(lab, small)
    if fill_holes:
        sel = ndimage.binary_fill_holes(sel) & region
    if info is not None:
        info["_region"] = region
        v_in, v_rest = vals[sel], vals[region & ~sel]
        info.update(local_cut=cut, local_percent=round(pct, 2), local_region_voxels=int(region.sum()),
                    local_selected_voxels=int(sel.sum()), local_pieces=int(ndimage.label(sel)[1]) if sel.any() else 0,
                    local_small_dropped=dropped,
                    local_mean_inside=float(v_in.mean()) if v_in.size else None,
                    local_mean_outside=float(v_rest.mean()) if v_rest.size else None)
    return sel


def _erased_levels(level, zero: np.ndarray):
    """level_maps' level(L) with the erased voxels set to 0 in each low-passed map (its noise level as measured)."""
    def erased(L: float):
        lp, mu, sd = level(L)
        return erase_map(lp, zero), mu, sd
    return erased


def level_maps(avg_nb: torch.Tensor, dif_nb: torch.Tensor | None, vox: float):
    """level(L) -> (the map low-passed to L A, its noise level mu, sd) on a working grid: avg_nb the map (the halves'
    average) there, dif_nb their half difference (None: no half maps - the noise from the solvent outside the
    particle, as solvent_stats). The mask job and the editor give the same arrays."""
    def level(L: float):
        lp = _lowpass(avg_nb, vox, L)
        if dif_nb is not None:
            return lp, 0.0, _noise_sd(_lowpass(dif_nb, vox, L), avg_nb)
        mu, sd = solvent_stats(lp, vox, None)
        return lp, mu, sd
    return level


def whole_score(lp: torch.Tensor, vox: float, lp_a: float, mu: float, sd: float, values: np.ndarray,
                region: np.ndarray, level, info: dict | None = None) -> torch.Tensor:
    """"whole": the map low-passed region by region to its own local resolution, each low-pass in its own noise sd,
    in the units of lp (the map at the mask's low-pass lp_a with noise mu, sd): score = mu + (lp_L - mu_L) sd / sd_L,
    L(x) = min(WHOLE_MAX, max(1, d(x) / d~)) x lp_a, d the local resolution (values; read within WHOLE_REACH_A of
    the solvent core `region`, the nearest such value beyond), d~ its median in the core, blended between a ladder of low-passes
    (localres.ladder_weight); at least lp itself, so the mask holds everything the plain one does. level: level_maps'."""
    from .localres import ladder_weight
    if not region.any():
        return lp
    ref = float(np.median(values[region]))
    near = ndimage.distance_transform_edt(~region) * vox <= WHOLE_REACH_A      # measured there (a refinement's mask
    idx = ndimage.distance_transform_edt(~near, return_distances=False, return_indices=True)    # reaches past the core)
    v = values[tuple(idx)]
    L = np.clip(lp_a * v / max(ref, 1e-6), lp_a, WHOLE_MAX * lp_a).astype(np.float32)
    top = float(L.max())
    if info is not None:
        info.update(whole_reference_a=round(ref, 3), whole_lowpass_max_a=round(top, 2), _ext=v)
    if top <= lp_a * 1.001:
        if info is not None:
            info["whole_levels"] = 1
        return lp
    n = max(2, int(math.ceil(math.log(top / lp_a) / math.log(WHOLE_STEP))) + 1)
    levels = np.geomspace(lp_a, top, n)
    lr = torch.log(torch.as_tensor(L, device=lp.device))
    out = torch.zeros_like(lp)
    for i, Li in enumerate(levels):
        w = ladder_weight(lr, levels, i)
        if i == 0:
            out += w * lp
            continue
        lpi, mui, sdi = level(float(Li))
        out += w * (mu + (lpi - mui) * (sd / max(sdi, 1e-30)))
    if info is not None:
        info["whole_levels"] = int(n)
    return torch.maximum(lp, out)


LOCAL_HOWTO = ("a Refine3D / LocalRefine / HeteroRefine / Class3D with local_res on, or a Sharpen job of the map, makes "
               "one; a map with half maps gets one computed here")


def compute_local_resolution(h1, h2, apix: float, res_a: float) -> tuple[np.ndarray, dict]:
    """The local resolution of two half maps when no job wrote one: localres.localres inside the automatic mask
    (auto_mask with the halves' noise), both on the CPU - ~1 s for a 240^3 map (CB1, 3.5 A) - so the mask job and the
    mask editor, which run on the CPU, get the same map. Returns (map (A per voxel), its stats)."""
    from .localres import localres
    cpu = torch.device("cpu")
    t1 = torch.as_tensor(np.asarray(h1, np.float32) if not torch.is_tensor(h1) else h1.detach().float().cpu())
    t2 = torch.as_tensor(np.asarray(h2, np.float32) if not torch.is_tensor(h2) else h2.detach().float().cpu())
    m = auto_mask(0.5 * (t1 + t2), apix, res_a, halves=(t1, t2))
    out = localres(t1, t2, m, apix, res_a, filtered=False, dev=cpu, beyond=False)   # (whole_score reads near the mask)
    if not out["stats"]["assessed"]:
        raise ValueError("the local resolution of these half maps could not be measured ("
                         + "; ".join(out["stats"]["warnings"]) + ")")
    return out["map"].numpy(), out["stats"]


def local_values(project, src, cls: int, purpose: str, local_res_map: str = "", variability=None, halves=None,
                 apix: float = 1.0, res_a: float = 8.0, n: int = 0) -> dict:
    """The per-voxel values a local-resolution mask is made from, for the job (src, class cls) whose map is masked:
    dict(values (a cube of the map's box), kind, unit, source (in words), note).
    - variability (a Modes3D job; core / variable only): modes.voxel_variance, larger = more variable;
    - else the local resolution (A): local_res_map a job (its local-resolution map: jobinputs.local_resolution_path)
      or an .mrc path; empty: the map's own job's (or a Sharpen job of it), else computed from the half maps
      (halves: a callable giving (h1, h2), compute_local_resolution); a map without either is refused (LOCAL_HOWTO).
    The map's box in A must match (apix x n)."""
    from .jobinputs import local_resolution_path
    from .maputil import read_mrc
    note = ""
    if variability not in (None, "", 0, "0") and purpose in ("core", "variable"):
        from .modes import voxel_variance
        vals, ap, info = voxel_variance(project, variability)
        kind, unit = "variance", "map units²"
        source = f"variance of {project.job(variability).name}'s reproducible modes " + \
            ", ".join(str(k) for k in info["modes"])
        note = info["note"]
    else:
        kind, unit = "local resolution", "Å"
        ref = str(local_res_map or "").strip()
        path = None
        if ref and (ref.isdigit() or ":" in ref):
            from .jobinputs import parse_ref
            jr, k = parse_ref(ref)
            path = local_resolution_path(project.job(jr), int(k or 0), project)
            if path is None:
                raise ValueError(f"{project.job(jr).name} has no local-resolution map ({LOCAL_HOWTO})")
        elif ref:
            path = project.abs(ref)
        else:
            path = local_resolution_path(src, cls, project)
        if path is not None:
            vals, ap = read_mrc(path)
            source = project.rel(path) if hasattr(project, "rel") else str(path)
        else:
            hh = halves() if halves is not None else None
            if hh is None or hh[0] is None:
                raise ValueError(f"{src.name} has no local-resolution map and no half maps to measure one ("
                                 f"{LOCAL_HOWTO})")
            vals, st = compute_local_resolution(hh[0], hh[1], apix, res_a)
            ap = apix
            source = f"computed from {src.name}'s half maps (window {st['window_a']} Å)"
    vals = np.asarray(vals, np.float32)
    if vals.ndim != 3 or len(set(vals.shape)) != 1:
        raise ValueError(f"the {kind} map ({source}) is not a cube")
    if n and abs(vals.shape[0] * ap - n * apix) > 0.01 * n * apix:
        raise ValueError(f"the {kind} map ({source}) is {vals.shape[0] * ap:.1f} Å across, the map {n * apix:.1f} Å: "
                         f"not the same box")
    if not np.isfinite(vals).all():
        raise ValueError(f"the {kind} map ({source}) has values that are not numbers (not assessed?)")
    return dict(values=vals, kind=kind, unit=unit, source=source, note=note)


def prepare_local(lp: torch.Tensor, vox: float, threshold: float, lp_a: float, local: dict | None, mu: float,
                  sd: float, level=None, keep_frac: float = 0.05, fill_holes: bool = False,
                  info: dict | None = None) -> tuple[torch.Tensor, dict | None]:
    """What mask_core takes for a local-resolution mask: (the map to threshold, the selection for mask_core's
    `local`). whole: whole_score in place of lp, no selection; core / variable: lp and the selection as given; off /
    None: as without. info: the plain mask's core (local_plain_voxels) and whole_score's numbers. make_mask and the
    mask editor both call it."""
    if not local or local.get("purpose", "off") == "off":
        return lp, None
    if local["purpose"] in ("core", "variable"):
        return lp, local
    if local["purpose"] != "whole":
        raise ValueError(f"local_res_mask {local['purpose']!r}: one of {', '.join(LOCAL_PURPOSES)}")
    region = _components((lp > threshold).cpu().numpy(), keep_frac)
    if fill_holes:
        region = ndimage.binary_fill_holes(region)
    if info is not None:
        info.update(local_plain_voxels=int(region.sum()), _region=region)
    return whole_score(lp, vox, lp_a, mu, sd, local["values"], region, level, info), None


def mask_core(lp: torch.Tensor, vox: float, threshold: float, keep_frac: float = 0.05, max_pieces: int = 0,
              fill_holes: bool = False, segments=(), n_segments: int = 0, include=(), exclude=(), within=(),
              info: dict | None = None, markers=(), strokes=(), cache: dict | None = None, local: dict | None = None,
              erased: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """The binary core of a mask on its working grid (lp: the low-passed map there, vox A): lp above threshold, its
    connected pieces of at least keep_frac of the largest (the max_pieces largest, > 0), holes filled (fill_holes:
    cavities closed off from the solvent), with `local` (core / variable, prepare_local) its best- or worst-determined
    part (local_select: max_pieces then applies to that part), the segments kept (1-based numbers of segment_map with
    n_segments; empty: all), then limited to the `within` regions (all of them), the `exclude` regions taken out, the
    markers and strokes applied (apply_edits: domains cut at necks, ball sweeps), the `erased` voxels (erased_voxels)
    taken out after holes are filled and after the edits, and the `include` regions added.
    Returns (core, segment labels or None). make_mask and the dashboard's mask editor (maskedit.py) both build their
    masks with it, so a preview is the mask the job writes."""
    core = _components((lp > threshold).cpu().numpy(), keep_frac, info, 0 if local else max_pieces)
    if fill_holes:
        core = ndimage.binary_fill_holes(core)
    if local:
        if info is not None:
            info["local_plain_voxels"] = int(core.sum())
        core = local_select(core, vox, local, keep_frac, max_pieces, fill_holes, info)
    if erased is not None:          # the user's erasures win: a sphere erased inside the density is a closed cavity,
        core &= ~erased             # which fill_holes would close again (and a threshold <= 0 keep)
    labels = None
    if segments or n_segments:
        labels = segment_map(None, vox, core, vox, lp, n_max=n_segments or 12)   # (segments without a count: make_mask's
        #                                                                          12; n_max 0 labelled nothing)
        if segments:
            core = np.isin(labels, np.asarray(segments, int))
    nb, dev = lp.shape[0], lp.device
    for s in within:
        core &= _region(nb, vox, s, dev).cpu().numpy()
    for s in exclude:
        core &= ~_region(nb, vox, s, dev).cpu().numpy()
    if markers or strokes:
        core = apply_edits(core, lp, vox, threshold, markers, strokes, info, cache)
        if erased is not None:
            core &= ~erased
    for s in include:
        core |= _region(nb, vox, s, dev).cpu().numpy()
    return core, labels


def make_mask(vmap: torch.Tensor, apix: float, res_a: float | None = None, lowpass_a: float | None = None,
              threshold: float | None = None, k_sigma: float = 6.0, extend_a: float = 3.0, soft_a: float = 6.0,
              keep_frac: float = 0.05, include=(), exclude=(), segments=(), n_segments: int = 12,
              invert: bool = False, diameter_a: float | None = None, max_pieces: int = 0, fill_holes: bool = False,
              within=(), markers=(), strokes=(), local: dict | None = None, dif: torch.Tensor | None = None,
              erase=()):
    """A mask with user choices: threshold (map value of the low-passed map; None: automatic as auto_mask), regions
    to add (include: always in), remove (exclude) or keep it within (within), segments to keep (1-based numbers of
    segment_map; empty: all), the largest max_pieces pieces only, holes filled, markers and strokes (apply_edits),
    inversion (the mask of everything else, e.g. for signal subtraction) - mask_core. local: a local-resolution mask
    (prepare_local: dict(purpose core / variable / whole, values = a per-voxel map of the box, percent, cut, min_a3));
    dif: the half maps' half difference (vmap their average), the noise of every low-pass. erase: spheres of the map
    erased (parse_erase; set to 0 on the low-passed working map, erase_map) before everything else - after the automatic
    threshold, which is measured on the map as it is. Returns (mask (n^3), info, segment labels on the map's grid
    (n^3 int) or None)."""
    n = vmap.shape[0]
    dev = vmap.device
    lp_a = lowpass_a or (lowpass_for(res_a, n * apix) if res_a else 12.0)
    nb, vox = _grid(n, apix, lp_a)
    v_nb = _resize(vmap.float(), nb)
    lp = _lowpass(v_nb, vox, lp_a)
    dif_nb = None if dif is None else _resize(dif.float(), nb)
    mu, sd = (0.0, _noise_sd(_lowpass(dif_nb, vox, lp_a), v_nb)) if dif_nb is not None else \
        solvent_stats(lp, vox, diameter_a)
    peak = float(lp.max())
    thr = threshold if threshold is not None else max(mu + k_sigma * sd, mu + 0.03 * (peak - mu))
    zero = erased_voxels(nb, n, apix, erase)
    erased_a3 = 0.0 if zero is None else float((lp.cpu().numpy()[zero] > thr).sum() * vox ** 3)
    lp = erase_map(lp, zero)
    level = level_maps(v_nb, dif_nb, vox)
    if zero is not None:
        level = _erased_levels(level, zero)
    pieces = {}
    loc = None
    if local and local.get("purpose", "off") != "off":
        loc = dict(local, values=values_on_grid(local["values"], nb))
    lp_use, sel = prepare_local(lp, vox, thr, lp_a, loc, mu, sd, level, keep_frac, fill_holes, pieces)
    core, labels = mask_core(lp_use, vox, thr, keep_frac, max_pieces, fill_holes, segments, n_segments, include,
                             exclude, within, info=pieces, markers=markers, strokes=strokes, local=sel, erased=zero)
    core_e, vox_e = edge_grid(core, vox, n, apix, soft_a)
    soft = torch.as_tensor(_soften(core_e, vox_e, extend_a, soft_a), device=dev)
    out = regrid(soft, n)
    out = out.clamp(0, 1)
    if invert:
        out = 1 - out
    if labels is not None:
        labels = regrid_nearest(torch.as_tensor(labels, device=dev, dtype=torch.int32), n)
    info = dict(lowpass_a=round(lp_a, 2), threshold=float(thr), threshold_sigma=round((thr - mu) / max(sd, 1e-12), 2),
                extend_a=extend_a, soft_a=soft_a, core_volume_a3=float(core.sum() * vox ** 3), working_grid=nb,
                segments_kept=list(segments), include=list(include), exclude=list(exclude), within=list(within),
                invert=invert, pieces=pieces.get("pieces", 0), pieces_kept=pieces.get("pieces_kept", 0),
                markers=list(markers), n_strokes=len(strokes), auto_seeds=pieces.get("auto_seeds", []),
                edit_notes=pieces.get("edit_notes", []),
                edit_removed_a3=float(pieces.get("edit_removed_voxels", 0) * vox ** 3), erase=list(erase),
                erased_a3=erased_a3)
    info["local"] = local_numbers(pieces, core, vox, loc)
    return out, info, labels


def local_numbers(pieces: dict, core: np.ndarray, vox: float, loc: dict | None) -> dict | None:
    """The numbers of a local-resolution mask (make_mask's and the editor's): its core's volume against the plain
    mask's (A^3, %), the cut and share kept (core / variable), the values' mean inside / outside, whole's low-passes,
    and the histogram of the values in the plain mask (40 bins) for the figure and the editor."""
    if not loc:
        return None
    v3 = vox ** 3
    plain = pieces.get("local_plain_voxels", 0)
    out = dict(purpose=loc["purpose"], kind=loc.get("kind", "local resolution"), unit=loc.get("unit", "Å"),
               source=loc.get("source", ""), note=loc.get("note", ""), volume_a3=float(core.sum() * v3),
               plain_volume_a3=float(plain * v3),
               share_of_plain=float(core.sum() / plain) if plain else None)
    for k in ("local_cut", "local_percent", "local_mean_inside", "local_mean_outside", "local_pieces",
              "local_small_dropped", "whole_reference_a", "whole_lowpass_max_a", "whole_levels"):
        if k in pieces and pieces[k] is not None:
            out[k[6:] if k.startswith("local_") else k] = pieces[k]
    vals = loc["values"]
    region = pieces.pop("_region", None)
    if region is not None and region.any():
        v = vals[region]
        lo, hi = float(np.percentile(v, 0.5)), float(np.percentile(v, 99.5))
        if loc["purpose"] != "whole" and "local_cut" in pieces:
            lo, hi = min(lo, pieces["local_cut"]), max(hi, pieces["local_cut"])
        hi = hi if hi > lo else lo + 1e-6
        out.update(hist=np.histogram(np.clip(v, lo, hi), bins=40, range=(lo, hi))[0].tolist(), hist_lo=lo, hist_hi=hi,
                   median=float(np.median(v)))
        if loc["purpose"] == "whole":                 # the density whole adds against the plain mask
            added = core & ~region
            ext = pieces.pop("_ext", vals)              # outside the plain mask: the nearest value inside it
            out.update(added_a3=float(added.sum() * v3), mean_plain=float(v.mean()),
                       mean_added=float(ext[added].mean()) if added.any() else None)
    pieces.pop("_ext", None)
    return out



def mask_report(mask: torch.Tensor, apix: float, vmap: torch.Tensor | None = None, h1=None, h2=None,
                mw_kda: float | None = None) -> dict:
    """Numbers that say whether a mask is right: its volume (sum, and voxels fully inside), the volume a protein of
    mw_kda occupies (1.21 A^3/Da), the share of the 15 A low-passed map's strong density beyond its soft edge (a mask
    that cuts the particle), and with half maps: masked / corrected FSC and the randomised-phase FSC at the corrected
    resolution (the mask's own correlation; high = too sharp an edge)."""
    out = dict(volume_a3=float(mask.sum()) * apix ** 3, full_volume_a3=float((mask > 0.99).sum()) * apix ** 3,
               box_share=float(mask.mean()))
    if mw_kda:
        out["protein_volume_a3"] = mw_kda * 1000 * 1.21
        out["volume_over_protein"] = out["volume_a3"] / out["protein_volume_a3"]
    if vmap is not None:
        out["density_outside"] = density_outside(vmap, mask, apix)
    if h1 is not None and h2 is not None:
        from .abinitio import corrected_masked_fsc, resolution_from_fsc
        n = h1.shape[0]
        f_c, f_m, f_r, f_un, k_r = corrected_masked_fsc(h1, h2, mask, parts=True)
        r_c = resolution_from_fsc(f_c, n * apix)
        i = min(int(round(n * apix / r_c)), len(f_r) - 1)
        out.update(resolution_corrected_a=r_c, resolution_masked_a=resolution_from_fsc(f_m, n * apix),
                   resolution_unmasked_a=resolution_from_fsc(f_un, n * apix), randomised_fsc_at_res=float(f_r[i]),
                   fsc_corrected=f_c)
    return out


# ------------------------------------------------------------------------------------------------ MaskCreate job
from dataclasses import dataclass  # noqa: E402

from . import gpu
from .project import has_classes, logged  # noqa: E402


@dataclass
class MaskCreateSettings:
    cls: int = 0                    # a HeteroRefine / Class3D / ModeMaps: the class (1-based) whose map is masked
    lowpass_a: float = 0.0          # low-pass before thresholding (A); 0: 1.5 x the map's resolution, at least 8 A, at most a quarter of the box but never below 15 A: masking.lowpass_for
    threshold: float = 0.0          # threshold on the low-passed map (map units); 0: automatic, sigma_level x the noise
    sigma_level: float = 5.0        # automatic threshold: noise standard deviations (from the half-map difference)
    extend_a: float = 3.0           # the thresholded density grown by this (A) ...
    soft_a: float = 6.0             # ... then given a cosine edge this wide (A)
    keep_frac: float = 0.05         # connected pieces smaller than this share of the largest are dropped
    n_segments: int = 12            # the density split into this many segments around its strongest peaks (figure)
    segments: tuple = ()            # keep only these segments (numbers in the figure); empty: all
    include: tuple = ()             # regions always in: "sphere x y z r" or "box x0 y0 z0 x1 y1 z1" (A, from the box corner)
    exclude: tuple = ()             # regions taken out, same form (e.g. a detergent belt, a flexible domain)
    invert: bool = False            # the mask of everything else (e.g. for signal subtraction)
    max_pieces: int = 0             # keep only the largest this many connected pieces (0: every piece keep_frac keeps)
    fill_holes: bool = False        # close cavities inside the density (a channel, a cage's lumen) that the solvent cannot reach
    within: tuple = ()              # the mask limited to these regions, same form plus "cylinder x y r [z0 z1]" (along z)
    markers: tuple = ()             # clicked on the map: "remove domain x y z r", "keep domain x y z r" (the marked domain,
                                    # divided from the rest at the density's necks: a remove mark alone takes out its
                                    # domain, keep marks alone leave only theirs), "remove sphere ..."
                                    # or "keep sphere ..." (only that ball) (A from the map's corner, as the fulcrum; r:
                                    # the seed's or the sphere's radius)
    strokes: tuple = ()             # painted on the map, in order: "remove x y z r x y z r ..." or "keep x y z r ..."
                                    # (balls along the stroke: remove clears, keep brings back density above the threshold)
    erase: tuple = ()               # the map's density erased before the mask is made (the mask editor's Erase density):
                                    # "inside x y z r" sets the low-passed map to 0 inside that sphere, "outside x y z r"
                                    # everywhere outside it (A from the map's corner, voxel i at i x pixel size); the
                                    # automatic threshold is measured before erasing, everything after it on the erased map
    local_res_mask: str = "off"     # a mask from the local resolution (or a Modes3D input's variance): off; core = the
                                    # best-resolved part of the solvent mask (rigid core, focused refinement); variable =
                                    # the worst-resolved part (flexible or partly occupied: local resolution cannot tell
                                    # which); whole = the whole particle, each region low-passed to its own local
                                    # resolution before the threshold, so weak, poorly resolved density is kept (Modes3D)
    local_res_percent: float = 0.0  # core / variable: the share of the solvent mask kept (%); 0: 50 for core, 30 for
                                    # variable
    local_res_cut: float = 0.0      # core / variable: the cut itself instead (A of local resolution: core keeps <=,
                                    # variable >=; with a Modes3D input: its variance); 0: from the share
    local_res_min_a3: float = 10000.0   # core / variable: pieces of the chosen part smaller than this (A^3) are dropped
    local_res_map: str = ""         # the local-resolution map: empty = the map's own job's (or a Sharpen job of it), else
                                    # computed from its half maps; or a job number / .mrc path


def parse_region(text: str) -> dict:
    """'sphere x y z r', 'box x0 y0 z0 x1 y1 z1' or 'cylinder x y r [z0 z1]' (along z) (A; commas allowed) -> the dict
    make_mask takes."""
    parts = text.replace(",", " ").split()
    kind, vals = (parts[0].lower(), [float(v) for v in parts[1:]]) if parts else ("", [])
    if kind == "sphere" and len(vals) == 4:
        return {"sphere": vals}
    if kind == "box" and len(vals) == 6:
        return {"box": vals}
    if kind == "cylinder" and len(vals) in (3, 5):
        return {"cylinder": vals}
    raise ValueError(f"region {text!r}: use 'sphere x y z r', 'box x0 y0 z0 x1 y1 z1' or 'cylinder x y r [z0 z1]' (A)")


def mask_job(project, source, variability=None, s: MaskCreateSettings = None, label: str = ""):
    """source: the job whose map is masked; variability: optional Modes3D job whose reproducible modes' variance
    replaces the local resolution in a core / variable mask."""
    from .jobinputs import need
    from .jobspec import params_of
    if isinstance(variability, MaskCreateSettings):     # mask_job(project, source, settings, label) of older callers
        s, label, variability = variability, (s if isinstance(s, str) else label), None
    s = s or MaskCreateSettings()
    seg = [int(x) for x in (s.segments or ())]       # (else an empty or partial mask, unwarned)
    from .jobspec import refuse
    if seg and int(s.n_segments) < 1:
        refuse(f"segments {', '.join(map(str, seg))}: n_segments is {s.n_segments}, so the density is not split - "
               "set n_segments to at least the largest segment number")
    if seg and (max(seg) > int(s.n_segments) or min(seg) < 1):
        refuse(f"segments {', '.join(map(str, seg))}: the density is split into n_segments "
               f"({s.n_segments}) segments, numbered 1 - {int(s.n_segments)} in the figure - choose from those, or "
               "raise n_segments")
    src = need(project, source, who="MaskCreate")
    if has_classes(src) and not s.cls:
        raise ValueError(f"{src.name}: choose the class to mask (cls)")
    if s.local_res_mask not in LOCAL_PURPOSES:
        raise ValueError(f"local_res_mask {s.local_res_mask!r}: one of {', '.join(LOCAL_PURPOSES)}")
    if not 0 <= float(s.local_res_percent) < 100:
        raise ValueError(f"local_res_percent {s.local_res_percent:g}: a share between 0 and 100 %")
    var = None
    if variability not in (None, "", 0, "0"):
        var = project.job(variability)
        if var.type != "Modes3D":
            raise ValueError(f"variability: {var.name} is a {var.type} job, not a Modes3D job")
        if s.local_res_mask not in ("core", "variable"):
            raise ValueError("variability (a Modes3D job) sets a core or variable mask: choose local_res_mask core or "
                             "variable, or leave the input empty")
    for r in tuple(s.include) + tuple(s.exclude) + tuple(s.within):
        parse_region(r)
    for r in s.markers:
        parse_marker(r)
    for r in s.strokes:
        parse_stroke(r)
    for r in s.erase:
        parse_erase(r)
    tag = "auto" if not (s.segments or s.include or s.exclude or s.within or s.threshold or s.max_pieces
                         or s.fill_holes or s.markers or s.strokes or s.erase) else "custom"
    if s.local_res_mask != "off":
        tag = s.local_res_mask + ("_modes" if var is not None else "_locres")
    return project.new_job("MaskCreate", dict(params_of(s), map=src.id, variability=var.id if var else None),
                           [src] + ([var] if var else []),
                           label or f"{tag}_on{src.id:03d}" + (f"c{s.cls}" if s.cls else ""))


def _source_maps(project, src, cls: int):
    """(average map, half 1, half 2 or None, apix, resolution, origin) of any job's map (voltools.job_maps: a Sharpen
    job's half maps are its refinement's): the average of the half maps where there are two (unsharpened), else the
    map; origin (x, y, z A): the map's, which the mask keeps (an imported map's frame)."""
    from .voltools import job_maps
    jm = job_maps(project, src.id, cls)
    if jm["half1"] is not None:
        h1, h2 = torch.as_tensor(jm["half1"]), torch.as_tensor(jm["half2"])
        avg = 0.5 * (h1 + h2)
    else:
        avg, h1, h2 = torch.as_tensor(jm["map"]), None, None
    return avg, h1, h2, float(jm["apix"]), float(jm["resolution_a"] or 8.0), jm["origin"]


@logged
def run_mask(project, job, log=print) -> dict:
    import time as _t
    from .abinitio import _save_mrc
    from .jobspec import settings_of
    job = project.job(job)
    s = settings_of(job, MaskCreateSettings)
    src = project.job(job.params["map"])
    t0 = _t.time()
    dev = gpu.default()
    avg, h1, h2, apix, res, origin = _source_maps(project, src, s.cls)
    avg = avg.to(dev)
    halves = None if h1 is None else (h1.to(dev), h2.to(dev))
    n = avg.shape[0]
    lp_a = s.lowpass_a or lowpass_for(res, n * apix)
    nb, vox = _grid(n, apix, lp_a)
    lp = _lowpass(_resize(avg.float(), nb), vox, lp_a)
    mu, sd = (0.0, noise_sigma(halves[0], halves[1], nb, vox, lp_a)) if halves else solvent_stats(lp, vox, None)
    if s.threshold:
        thr = float(s.threshold)
    else:                                                # automatic: as auto_mask, noise from the half maps
        # measured on the map as it is, before `erase`: erasing all but the particle would leave no solvent to measure
        # (without half maps), and erasing a bright feature would lower the 3 %-of-the-peak floor
        thr = max(mu + s.sigma_level * sd, mu + 0.03 * (float(lp.max()) - mu))
    del lp
    local = None
    if s.local_res_mask != "off":
        local = local_values(project, src, s.cls, s.local_res_mask, s.local_res_map, job.params.get("variability"),
                             (lambda: (h1, h2)) if h1 is not None else None, apix, res, n)
        local.update(purpose=s.local_res_mask, percent=float(s.local_res_percent), cut=float(s.local_res_cut),
                     min_a3=float(s.local_res_min_a3))
        log(f"[mask] {s.local_res_mask} mask from the {local['kind']}: {local['source']}")
    m, info, labels = make_mask(avg, apix, lowpass_a=lp_a, threshold=thr, extend_a=s.extend_a, soft_a=s.soft_a,
                                keep_frac=s.keep_frac, include=[parse_region(r) for r in s.include],
                                exclude=[parse_region(r) for r in s.exclude], segments=tuple(s.segments),
                                n_segments=s.n_segments, invert=s.invert, max_pieces=int(s.max_pieces),
                                fill_holes=bool(s.fill_holes), within=[parse_region(r) for r in s.within],
                                markers=tuple(s.markers), strokes=tuple(s.strokes), local=local,
                                erase=tuple(s.erase),
                                dif=None if halves is None or local is None else 0.5 * (halves[0] - halves[1]))
    info["threshold_sigma"] = round((thr - mu) / max(sd, 1e-12), 2)     # in the noise sigma (half maps) that set it
    _save_mrc(job.out("mask.mrc"), m, apix, origin_a=origin)
    seg_info = []
    if labels is not None:
        _save_mrc(job.out("segments.mrc"), labels.float(), apix, origin_a=origin)
        lab = labels.cpu().numpy()
        c = np.arange(n) * apix                         # map voxel i at i x apix (the editor's centre_a, markers)
        for k in range(1, int(lab.max()) + 1):
            z, y, x = np.nonzero(lab == k)
            if len(z):
                seg_info.append(dict(segment=k, volume_a3=round(float(len(z) * apix ** 3)), centre_a=[
                    round(float(c[x].mean()), 1), round(float(c[y].mean()), 1), round(float(c[z].mean()), 1)]))
    shown = avg                                          # the map as erased: the figure and the density outside it
    if s.erase:
        shown = erase_map(avg, erased_voxels(n, n, apix, s.erase))
    rep = mask_report(m, apix, shown, *(halves or (None, None)))
    summ = dict(source=src.name, apix=round(apix, 4), box=n, volume_a3=round(rep["volume_a3"]),
                box_share=round(rep["box_share"], 4), density_outside=round(rep["density_outside"], 4),
                threshold=info["threshold"], threshold_sigma=info["threshold_sigma"], lowpass_a=info["lowpass_a"],
                extend_a=s.extend_a, soft_a=s.soft_a, segments=seg_info, segments_kept=list(s.segments),
                include=list(s.include), exclude=list(s.exclude), within=list(s.within), invert=s.invert,
                max_pieces=int(s.max_pieces), fill_holes=bool(s.fill_holes), pieces=info["pieces"],
                pieces_kept=info["pieces_kept"], seconds=round(_t.time() - t0, 1))
    if s.markers or s.strokes:
        summ.update(markers=list(s.markers), strokes=len(s.strokes), removed_a3=round(info["edit_removed_a3"]))
    if s.erase:
        summ.update(erase=list(s.erase), erased_a3=round(info["erased_a3"]))
    if halves:
        summ.update(resolution_corrected_a=round(rep["resolution_corrected_a"], 2),
                    resolution_unmasked_a=round(rep["resolution_unmasked_a"], 2),
                    randomised_fsc_at_res=round(rep["randomised_fsc_at_res"], 3))
    warnings = list(info["edit_notes"]) + erase_notes(s.erase, thr)
    if rep["density_outside"] > 0.02 and not (s.segments or s.exclude or s.within or s.max_pieces or s.invert
                                              or s.markers or s.strokes or s.erase
                                              or s.local_res_mask in ("core", "variable")):
        warnings.append(f"{rep['density_outside'] * 100:.1f} % of the low-passed density is outside the mask")
    if halves and rep["randomised_fsc_at_res"] > 0.2:
        warnings.append("the mask alone correlates phase-randomised half maps: widen soft_a")
    lo_ = info.get("local")
    if lo_:
        summ["local_res"] = local_summary(lo_)
        if local.get("note"):
            warnings.append(local["note"])
        if not lo_["volume_a3"]:
            warnings.append(f"the {s.local_res_mask} part is empty: raise local_res_percent or lower local_res_min_a3")
        if local["source"].startswith("computed"):     # measured here: kept with the mask (the viewer colours by it)
            _save_mrc(job.out("localres.mrc"), torch.as_tensor(local["values"]), apix, origin_a=origin)
    summ["warnings"] = warnings
    from .sample import volume_note                    # a hint: the mask against the sample's expected volume
    sv = None if s.invert else volume_note(project, rep["volume_a3"])
    if sv:
        summ["sample_volume"] = sv
    _figure(job.out("mask.png"), shown.cpu().numpy(), m.cpu().numpy(), None if labels is None else labels.cpu().numpy(),
            apix, f"{job.name} · {src.name} · {rep['volume_a3'] / 1e6:.2f} M Å³ · threshold {info['threshold_sigma']} σ"
            + (f" · {s.local_res_mask} ({lo_['kind']})" if lo_ else ""), lo_)
    project.set_status(job, "finished", summ)
    log(f"[mask] {job.name}: {rep['volume_a3'] / 1e6:.2f} M A^3 ({rep['box_share'] * 100:.1f}% of the box), "
        f"threshold {info['threshold_sigma']} sd, {len(seg_info)} segments" +
        (f", corrected FSC {summ['resolution_corrected_a']} A" if halves else ""))
    return summ


def local_summary(lo: dict) -> dict:
    """The summary's local_res: make_mask's local numbers rounded (volumes in A^3, the share of the plain mask in %)."""
    out = {}
    for k, v in lo.items():
        if isinstance(v, float):
            v = round(v) if k.endswith("_a3") else round(v, 4)
        out[k] = v
    if lo.get("share_of_plain") is not None:
        out["percent_of_plain"] = round(100 * lo["share_of_plain"], 1)
    return out


def _figure(path, vmap, mask, labels, apix, title_, local=None):
    from .plotstyle import themed
    themed(_draw)(path, vmap, mask, labels, apix, title_, local)


def _draw(path, vmap, mask, labels, apix, title_, local=None):
    """Top: central sections of the map with the mask's 0.5 contour (x, y, z). Middle: projections of the
    segments (each a colour, its number at its centre) - the numbers `segments` keeps. A local-resolution mask:
    below, the histogram of the values in the plain solvent mask with the cut and the side kept."""
    from .plotstyle import GRAY, T, norm_img, plt, title
    n = vmap.shape[0]
    rows = 3 if local and local.get("hist") else 2
    fig = plt.figure(figsize=(12, 8.6 if rows == 2 else 11.4))
    gs = fig.add_gridspec(rows, 3, height_ratios=[1, 1, 0.55][:rows])
    ax = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]
    fig.subplots_adjust(left=0.02 if rows == 2 else 0.05, right=0.98, top=0.9 if rows == 2 else 0.93, bottom=0.02
                        if rows == 2 else 0.05, wspace=0.05, hspace=0.12 if rows == 2 else 0.2)
    if rows == 3:
        _draw_local(fig.add_subplot(gs[2, :]), local, T)
    ext = [0, n * apix, 0, n * apix]
    secs = [(vmap[n // 2], mask[n // 2], "z section (x right, y up)"),
            (vmap[:, n // 2], mask[:, n // 2], "y section (x right, z up)"),
            (vmap[:, :, n // 2], mask[:, :, n // 2], "x section (y right, z up)")]
    for a, (im, mk, nm) in zip(ax[0], secs):
        a.imshow(norm_img(im, 1, 99.5), cmap=GRAY, origin="lower", extent=ext)
        a.contour(mk, levels=[0.5], colors=[T.series[1]], linewidths=1.2, origin="lower", extent=ext)
        a.set_title(nm, fontsize=9, fontweight="normal", loc="center")
        a.set_xticks([])
        a.set_yticks([])
    if labels is not None and labels.max() > 0:
        from matplotlib.colors import ListedColormap
        k = int(labels.max())
        cols = plt.get_cmap("tab20")(np.arange(k) % 20)
        cmap = ListedColormap(np.vstack([[0, 0, 0, 0], cols]))
        for i, (a, axis, nm) in enumerate(zip(ax[1], (0, 1, 2), ("along z", "along y", "along x"))):
            # the segment nearest the viewer along the axis: the last non-zero label
            lab = np.moveaxis(labels, axis, 0)
            nz = lab > 0
            last = np.where(nz.any(0), n - 1 - np.argmax(nz[::-1], axis=0), 0)
            top = np.take_along_axis(lab, last[None], 0)[0]
            a.imshow(norm_img(vmap.sum(axis), 1, 99.5), cmap=GRAY, origin="lower", extent=ext)
            a.imshow(top, cmap=cmap, vmin=0, vmax=k, origin="lower", extent=ext, alpha=0.55, interpolation="nearest")
            for s in range(1, k + 1):
                yy, xx = np.nonzero(top == s)
                if len(yy):
                    a.text((xx.mean() + 0.5) * apix, (yy.mean() + 0.5) * apix, str(s), color=T.ink, fontsize=10,
                           fontweight="bold", ha="center", va="center")
            a.set_title(f"segments, seen {nm}", fontsize=9, fontweight="normal", loc="center")
            a.set_xticks([])
            a.set_yticks([])
    else:
        for a in ax[1]:
            a.axis("off")
    title(fig, "Mask", title_)
    fig.savefig(path)
    plt.close(fig)


def _draw_local(a, lo: dict, T):
    """The values in the plain solvent mask (histogram), the cut, and the means inside / outside the chosen part."""
    h = np.asarray(lo["hist"], float)
    lo_, hi_ = lo["hist_lo"], lo["hist_hi"]
    edges = np.linspace(lo_, hi_, len(h) + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    w = edges[1] - edges[0]
    cut = lo.get("cut")
    if lo["purpose"] in ("core", "variable") and cut is not None:
        kept = mid <= cut if lo["purpose"] == "core" else mid >= cut
        a.bar(mid[~kept], h[~kept], width=w, color=T.ink3, alpha=0.5, label="rest of the solvent mask")
        a.bar(mid[kept], h[kept], width=w, color=T.series[1], alpha=0.85,
              label=f"{lo['purpose']}: {lo.get('percent', 0):.0f} % of it")
        a.axvline(cut, color=T.series[2], lw=1.6, label=f"cut {cut:.4g} {lo['unit']}")
        txt = (f"mean inside {lo.get('mean_inside', float('nan')):.3g}, outside {lo.get('mean_outside', float('nan')):.3g} "
               f"{lo['unit']}")
    else:
        a.bar(mid, h, width=w, color=T.series[1], alpha=0.8, label="plain solvent mask")
        a.axvline(lo.get("median", mid[len(mid) // 2]), color=T.series[2], lw=1.6,
                  label=f"median {lo.get('median', 0):.3g} {lo['unit']}: the mask's own low-pass")
        txt = (f"added {lo.get('added_a3', 0) / 1e3:.0f} k Å³ to {lo.get('plain_volume_a3', 0) / 1e3:.0f} k Å³; "
               f"low-pass up to {lo.get('whole_lowpass_max_a', 0):.1f} Å")
        if lo.get("mean_added") is not None:
            txt += f"; {lo['unit']} {lo['mean_plain']:.3g} in the plain mask, {lo['mean_added']:.3g} where added"
    a.set_xlabel(f"{lo['kind']} ({lo['unit']}) in the plain solvent mask")
    a.set_ylabel("voxels")
    a.set_title(txt, fontsize=9, fontweight="normal", loc="left")
    a.legend(fontsize=8, frameon=False, loc="upper right")
