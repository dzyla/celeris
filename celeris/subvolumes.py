# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subvolumes of tomograms: the missing-wedge mask of a particle in its reference frame, and integer 3D crops
(Fourier-binned) of many particles. The core of the subtomogram jobs (crop, alignment, averaging; Castaño-Díez et al. 2012).

Wedge in the tomogram frame. A tilt image measures the central Fourier plane perpendicular to its beam direction n_t
(x, y, z in the tomogram's frame); a frequency k is measured when a tilt plane passes through its direction
(dewedge.measured_mask: k . n_t changes sign over the tilts, or lies within half a Fourier voxel of one plane). A
Celeris tilt series has n_t = the third row of its tilt matrix Rz(ZRot) Ry(YTilt) Rx(XTilt) (dewedge.series_normals),
so a tilt t about y has n = (-sin t, 0, cos t) and the plane k_z = tan(t) k_x; ZRot does not move the beam. Dynamo's
`ftype` with its table's tilt ranges gives the same planes with the same signs (tests/test_subvolumes.py, against
dynamo_wedge_mask of Dynamo 1.1.591, type 1 at -54 / +66 deg: every voxel equal outside an even box's Nyquist
planes, the mirrored range 87 %):
    0  full coverage
    1  tilt about y, beam z, ymintilt..ymaxtilt (columns 14-15):  n(t) = (-sin t, 0, cos t)  = Ry(t)'s third row
    2  tilt about x, beam z, xmintilt..xmaxtilt (columns 16-17):  n(t) = (0, sin t, cos t)   = Rx(t)'s third row
    4  dual axis: the union of 1 and 2 (dynamo_wedge_mask given 'yrange' and 'xrange' apart gives this union; given
       one 4-value 'range' its output uses the y range for both axes)
Types 3 (cone), 5 (a mask file per particle) and 6 / 7 (beam along y) are refused. A continuous range needs only its
two extreme planes: k . n(t) = A cos(t - t0) has at most one zero over a range shorter than 180 deg, so k is inside
exactly when the dots at the two ends differ in sign. Dynamo's edge rule is strict: a k ON an extreme plane is not
measured (only the tilt axis, on both, is); dewedge.measured_mask instead gives every plane half a Fourier voxel's
thickness, which at box 32 adds 3.5 % of the voxels along the two edges. Ranges follow Dynamo's rule (`_range_mask`);
a Wedge with `normals` (a Celeris series' measured tilts, x tilt and per-tilt axes included) goes through
measured_mask, as TomoDewedge does.

Wedge in the particle's reference frame. The pose convention is Celeris's: a reference point r sits at tomogram point
x = X + M r (dynamo_io.dynamo_matrix: M maps the reference frame to the tomogram frame). A subvolume s cut at X is
ref(M^T (x - X)), so the reference-frame view of it is ref_est(r) = s(M r) = tomo_pick.rotate(s, M^T), and its
spectrum at reference frequency k is the subvolume's at M k. k is therefore measured when M k is, i.e. when
k . (M^T n_t) changes sign:

    wedge_mask(w, box, M)(k) = W_tomogram(M k)      normals M^T n_t      (= dewedge.turned_masks with R = M^T)

This is what Dynamo's averaging uses: dynamo_average turns each particle's tomogram-frame mask by dynamo_rot with the
inverse angles -[narot tilt tdrot] (tests: agreement with M, not with M^T). The alignment's other use - filtering
the template turned onto the particle by the particle's own wedge - is wedge_mask(w, box, None) on the turned
template's spectrum. M = None is the tomogram frame. Arrays are (z, y, x); masks are on the rfftn grid
(box, box, box // 2 + 1) of a box^3 cube, bool.

Crops (`crop_many`): dynamo_io.crop_cube at box * bin (the cube's voxel (box * bin) // 2 is the tomogram voxel
nearest to the centre, dynamo_io.nearest_voxel(c) = floor(c + 0.5) after a snap to 1/1024 voxel; dtcrop's rule), then
an exact Fourier crop to box (voltools.fourier_resize: values kept, voxel n // 2 -> box // 2 for even and odd boxes).
The residual c - nearest_voxel(c) (tomogram voxels;
/ bin in the output's) is the caller's to apply as a shift. A cube that leaves the tomogram is skipped, never padded.
Each cube's float32 mean is subtracted before the float16 store (a tomogram at mean 1e4, sd 10 kept 10 distinct
values in float16, cc 0.974; 1e5 became inf); a cube with a non-finite value or |v| > 6e4 after that raises (float16
holds 65504). normalise (the crop job's default, subvol_job.py): zero mean and unit sd in the box-edge shell
(edge_shell) in float32 before the store; batch: that many cubes Fourier-cropped and normalised at once
(fourier_crop_batch = voltools.fourier_resize per cube). release: the memory maps' pages given back as it goes
(release_pages: every RELEASE_BYTES of tomogram pages touched, and the output's after each batch, out of the resident
set; both files' pages out of the page cache at the end) - a 200^3 cube of an x-fastest map touches ~40k pages, and
403 of them on a 34 GB tomogram held 42 GB resident (5.8 GB with release). Dropping the page cache every few cubes
instead made neighbouring cubes read the disk again: 5-25x slower.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import dewedge, gpu
from .dynamo_io import crop_cube, nearest_voxel

SUPPORTED_FTYPES = (0, 1, 2, 4)
EDGE_EPS = 1e-5             # |k . n| / |k| below this = on the plane (float32 pose matrices: ~2e-7; `_range_mask`)
F16_MAX = 6e4               # largest |value| a cube may hold after its mean is removed (float16 max 65504)


@dataclass
class Wedge:
    """A particle's Fourier sampling: Dynamo's ftype and tilt ranges (degrees), or a Celeris series' beam
    directions `normals` (T, 3: x, y, z in the tomogram's frame; used instead of the ranges when given)."""
    ftype: int
    ymin: float
    ymax: float
    xmin: float
    xmax: float
    normals: np.ndarray | None = None


def _range_normals(lo: float, hi: float, axis: str, ftype: int) -> np.ndarray | None:
    """The two extreme planes' beam directions (2, 3) of a single-axis range, None for full coverage."""
    lo, hi = float(lo), float(hi)
    if lo <= -90.0 and hi >= 90.0:
        return None
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi or lo < -90.0 or hi > 90.0:
        raise ValueError("ftype %d: tilt range %g .. %g (degrees) is not a range within -90 .. 90" % (ftype, lo, hi))
    t = np.radians([lo, hi])
    s, c = np.sin(t), np.cos(t)
    if axis == "y":
        return np.stack([-s, np.zeros(2), c], 1)
    return np.stack([np.zeros(2), s, c], 1)


def wedge_normals(w: Wedge) -> list[np.ndarray] | None:
    """Sets of beam directions (each (T, 3), tomogram frame) whose measured regions are joined; None = full. A
    range gives its two extreme planes (module docstring)."""
    if w.normals is not None:
        n = np.asarray(w.normals, np.float64).reshape(-1, 3)
        if not len(n):
            raise ValueError("Wedge.normals is empty")
        return [n]
    ft = int(w.ftype)
    if ft == 0:
        return None
    if ft not in SUPPORTED_FTYPES:
        raise ValueError("Dynamo ftype %d is not supported (0 full, 1 tilt about y, 2 tilt about x, 4 dual; 3 cone, "
                         "5 per-particle mask files and 6 / 7 beam along y are not)" % ft)
    sets = []
    if ft in (1, 4):
        sets.append(_range_normals(w.ymin, w.ymax, "y", ft))
    if ft in (2, 4):
        sets.append(_range_normals(w.xmin, w.xmax, "x", ft))
    if any(s is None for s in sets):
        return None
    return sets


def _range_mask(shape, pairs, dev) -> torch.Tensor:
    """Dynamo's rule for a tilt range, on the rfftn grid: k is measured when it lies strictly between the two extreme
    planes (dots with their beam directions of opposite signs) or on both (the tilt axis); a k on one extreme plane
    is not (dynamo_wedge_mask agrees voxel for voxel at -45 / +45, where whole diagonals lie on those planes; the
    closed rule of dewedge.measured_from_dots kept them: 94 % agreement). Frequencies in Fourier voxels; pairs =
    beam directions (2, 3) per range, joined. Plane by plane in z, as measured_mask.

    "On a plane" is |k . n| <= EDGE_EPS |k|: the poses come from float32 matrices (abinitio.euler_to_matrix; ~1e-7
    per entry, so a k on a plane reads |k . n| ~ 2e-7 |k| either side), and float32 sums (MPS) add ~1e-7 |k|; 1e-5 |k|
    is 50x that. A lattice k off a plane by less than 1e-5 of its length (0.6 millidegree) is counted on it: at the
    boxes tested no such voxel exists, Dynamo agreement stays 1.0000 (tests)."""
    wd = gpu.wide(dev)
    ky = torch.fft.fftfreq(shape[1], device=dev, dtype=wd) * shape[1]
    kx = torch.fft.rfftfreq(shape[2], device=dev, dtype=wd) * shape[2]
    kz = torch.fft.fftfreq(shape[0], device=dev, dtype=wd) * shape[0]
    Y, X = torch.meshgrid(ky, kx, indexing="ij")
    R2 = X ** 2 + Y ** 2
    P = [torch.as_tensor(np.asarray(p, np.float64), dtype=wd, device=dev) for p in pairs]
    base = [(X[..., None] * p[:, 0] + Y[..., None] * p[:, 1]) for p in P]          # (ny, nxh, 2)
    out = torch.zeros((shape[0], shape[1], shape[2] // 2 + 1), dtype=torch.bool, device=dev)
    for z in range(shape[0]):
        for p, b in zip(P, base):
            d = b + kz[z] * p[:, 2]
            eps = EDGE_EPS * torch.sqrt(R2 + kz[z] ** 2)[..., None]
            d = torch.where(d.abs() <= eps, torch.zeros_like(d), d)
            out[z] |= (d[..., 0] * d[..., 1] < 0) | ((d[..., 0] == 0) & (d[..., 1] == 0))
    return out


def wedge_mask(w: Wedge, box: int, M=None, dev="cpu") -> torch.Tensor:
    """Measured Fourier components (bool, rfftn grid (box, box, box // 2 + 1)) of a box^3 subvolume in the particle's
    reference frame for pose M (3, 3; x = X + M r; None = the tomogram frame): W_tomogram(M k) (module docstring).
    Dynamo ranges by Dynamo's rule (`_range_mask`), a series' `normals` by dewedge.measured_mask (its planes with
    half a Fourier voxel's thickness: the same range reads a little wider at its two edges)."""
    sets = wedge_normals(w)
    shape = (int(box),) * 3
    if sets is None:
        return torch.ones((shape[0], shape[1], shape[2] // 2 + 1), dtype=torch.bool, device=dev)
    if M is not None:
        R = (M.detach().cpu().double().numpy() if isinstance(M, torch.Tensor) else np.asarray(M, np.float64))
        sets = [n @ R.reshape(3, 3) for n in sets]                 # rows (M^T n_t)^T = n_t^T M
    if w.normals is not None:
        return dewedge.measured_mask(shape, sets[0], dev)
    return _range_mask(shape, sets, dev)


def edge_shell(box: int, dev="cpu") -> torch.Tensor:
    """The box-edge shell of a box^3 cube (bool, z y x): voxels within max(2, box // 16) of a face - the background
    the crops are normalised on (33 % of the voxels at box 64; the particle sits about the centre)."""
    w = max(2, int(box) // 16)
    r = torch.arange(int(box), device=dev)
    e = (r < w) | (r >= int(box) - w)
    return e[:, None, None] | e[None, :, None] | e[None, None, :]


def fourier_crop_batch(v: torch.Tensor, m: int) -> torch.Tensor:
    """voltools.fourier_resize of each cube of a batch (B, n, n, n) -> (B, m, m, m): values kept, voxel n // 2 ->
    m // 2 (the same arithmetic, the three spatial axes at once)."""
    from .voltools import _resize_axis
    n = v.shape[-1]
    if m == n:
        return v.float().clone()
    dims = (-3, -2, -1)
    X = torch.fft.fftn(torch.fft.ifftshift(v.float(), dim=dims), dim=dims)
    for d in (1, 2, 3):
        X = _resize_axis(X, m, d)
    return torch.fft.fftshift(torch.fft.ifftn(X, dim=dims).real, dim=dims) * (m / n) ** 3


def crop_kept(shape_zyx, centres_vox_xyz: np.ndarray, big: int) -> np.ndarray:
    """Indices of the centres (N, 3: 0-based x, y, z voxels) whose cube of `big` voxels (crop_cube's start voxel
    nearest_voxel(c) - big // 2) lies inside a volume of shape (z, y, x); non-finite centres are not kept."""
    c = np.asarray(centres_vox_xyz, np.float64).reshape(-1, 3)
    ok = np.isfinite(c).all(1)
    lo = nearest_voxel(np.where(ok[:, None], c, 0.0)) - int(big) // 2
    n = np.array(tuple(shape_zyx)[::-1])                          # nx, ny, nz
    return np.flatnonzero(ok & (lo >= 0).all(1) & (lo + int(big) <= n).all(1))


RELEASE_BYTES = 512e6       # crop_many(release=True): a tomogram map's pages are given back after about this much


def release_pages(a, cache: bool = False) -> None:
    """Give back a numpy memory map's pages: flush when writable, madvise(MADV_DONTNEED) on the mapping (out of this
    process's resident set; still in the page cache, so a later touch is a minor fault); cache: also
    posix_fadvise(POSIX_FADV_DONTNEED) on its file (its clean pages out of the page cache - a later touch reads the
    disk). Any other array, or a platform without these calls, is left alone."""
    import mmap as _mmap
    import os as _os
    m = a
    while m is not None and not isinstance(m, np.memmap):
        m = getattr(m, "base", None)
    mm = getattr(m, "_mmap", None) if m is not None else None
    if mm is None:
        return
    try:
        if m.flags.writeable:
            m.flush()
        if hasattr(mm, "madvise") and hasattr(_mmap, "MADV_DONTNEED"):
            mm.madvise(_mmap.MADV_DONTNEED)
        fn = getattr(m, "filename", None)
        if cache and fn and hasattr(_os, "posix_fadvise"):
            fd = _os.open(fn, _os.O_RDONLY)
            try:
                _os.posix_fadvise(fd, 0, 0, _os.POSIX_FADV_DONTNEED)
            finally:
                _os.close(fd)
    except (OSError, ValueError):
        pass


def crop_many(tomo: np.ndarray, centres_vox_xyz: np.ndarray, box: int, bin: int = 1,
              dev="cpu", normalise: bool = False, invert: bool = False,
              batch: int = 1, out: np.ndarray | None = None,
              release: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Cubes (n_kept, box, box, box) float16 of tomo (z, y, x; a numpy array or memory map) about centres (N, 3:
    0-based x, y, z voxels of tomo): cut box * bin wide (integer crop, dynamo_io.crop_cube), Fourier-cropped by bin;
    and the indices of the centres kept (cubes leaving the tomogram are skipped). Each cube has its float32 mean
    removed; normalise: then zero mean and unit sd in the box-edge shell (edge_shell; a flat shell: mean only),
    invert: the sign turned - both in float32, before the float16 store. ValueError (naming the centre's index) when
    a cube holds a non-finite value or |v| > F16_MAX after that. `batch` cubes at a time on dev (Fourier crop and
    normalisation batched; the integer crops are copies of the memory map's region, one cube at a time). out: where
    the cubes go (a float16 array or memory map of (len(crop_kept(...)), box, box, box)); default a new array.
    release: give back tomo's memory-map pages every RELEASE_BYTES of pages touched and out's after each batch, and
    both files' page cache at the end (release_pages; no-ops for plain arrays)."""
    box, bin, batch = int(box), int(bin), max(1, int(batch))
    if box < 1 or bin < 1:
        raise ValueError("crop_many: box %d and bin %d must be >= 1" % (box, bin))
    c = np.asarray(centres_vox_xyz, np.float64).reshape(-1, 3)
    big = box * bin
    kept = crop_kept(tomo.shape, c, big)
    if out is None:
        out = np.empty((len(kept), box, box, box), np.float16)
    elif tuple(out.shape) != (len(kept), box, box, box):
        raise ValueError("crop_many: out has shape %s, the kept cubes need %s" % (tuple(out.shape),
                                                                                   (len(kept), box, box, box)))
    shell = edge_shell(box, dev) if normalise else None
    item = np.dtype(tomo.dtype).itemsize
    per = max(1, int(RELEASE_BYTES // (big * big * (big * item + 4096))))   # cubes between releases (pages touched)
    since = 0
    for j0 in range(0, len(kept), batch):
        ids = kept[j0:j0 + batch]
        cubes = np.empty((len(ids), big, big, big), np.float32)
        for b, i in enumerate(ids):
            cube = crop_cube(tomo, c[i], big)                      # a view of tomo: copied here
            if cube is None:
                raise ValueError("crop_many: the cube of centre %d leaves the tomogram" % i)
            cubes[b] = cube
            if not np.isfinite(cubes[b]).all():
                raise ValueError("crop_many: the cube of centre %d holds non-finite values" % i)
            cubes[b] -= np.float32(cubes[b].mean(dtype=np.float64))
            since += 1
            if release and since >= per:
                release_pages(tomo)
                since = 0
        v = torch.as_tensor(cubes, device=dev)
        if bin > 1:
            v = fourier_crop_batch(v, box)
        if normalise:
            wd = gpu.wide(v)                      # float64, float32 on MPS (no float64 there)
            s = v[:, shell]
            mu = s.mean(1, dtype=wd)
            sd = s.to(wd).std(1)
            sd = torch.where(sd > 0, sd, torch.ones_like(sd))
            v = ((v.to(wd) - mu[:, None, None, None]) / sd[:, None, None, None]).float()
        if invert:
            v = -v
        big_v = v.abs().amax((1, 2, 3)).cpu().numpy()
        for b in np.flatnonzero(~np.isfinite(big_v) | (big_v > F16_MAX)):
            raise ValueError("crop_many: the cube of centre %d holds |v| up to %.3g after its mean was removed "
                             "(float16 keeps |v| <= %g): rescale the tomogram" % (ids[b], big_v[b], F16_MAX))
        out[j0:j0 + len(ids)] = v.cpu().numpy()
        if release:
            release_pages(out)
    if release:
        release_pages(tomo, cache=True)
        release_pages(out, cache=True)
    return out, kept
