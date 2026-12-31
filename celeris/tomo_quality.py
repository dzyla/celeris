# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Quality of a tilt-series alignment, measured from the tilt images alone (no other program, no reference alignment):
the referee of TomoAlign's engines (tomo_align.ENGINES, `engine` auto).

Measures:
  feature_holdout   (a) leave-one-tilt-out prediction at compact features. Dense features (local maxima of the
                    tomogram's band-passed energy, or given positions: picks) are each reconstructed in a small box by
                    weighted back-projection from every tilt but k, masked by a sphere, projected into tilt k and
                    correlated with tilt k's image there, per frequency band; the summed cross-correlation of all
                    features also gives tilt k's offset from where the other tilts put the features.
  slab_holdout      the same leave-one-out with the whole slab (tomo_align.projection_match, score only): kept for
                    comparison - it does not see a smooth drift of the shifts with the tilt angle (below)
  axial_consistency (c) the common line of parallel projections about one tilt axis: every image row along the tilt axis
                    integrates one plane y = const of the specimen, so the profile along the axis of the aligned images
                    (summed across it, in a window of the specimen's x) is the same in every tilt; per tilt its
                    correlation with the other tilts' mean and its offset along the axis, in three strips across the
                    axis (a turn of the image moves the strips' offsets apart: the tilt-axis angle).
(b), the landmark halves, is tomo_align.halves_check; (d), averages of particles at fixed picks, is
scripts/tomo_align_engines.py.

Why compact features. In Fourier space a tilt image is a central section; an object of thickness D couples sections
within an angle of about 1 / (D k) at frequency k. For the whole slab of a lamella (D ~ 1600 Å) at 40 Å that is ~1.4
deg: the reconstruction without tilt k predicts it from its immediate neighbours only, so a shift error that changes
smoothly with the tilt angle - which neighbouring tilts share - is invisible to it (EMPIAR-10988 TS_027: whole-slab
held-out correlation 0.622 for our patch alignment, 0.610 for IMOD's, while ribosome averages at the same picks were
0.413 / 0.501). A compact feature of diameter d couples sections within 1 / (d k) (d = 320 Å, 40 Å: ~7 deg), and its
reconstruction from all other tilts is sharp only where they agree on one 3D position, so tilt k is tested against the
whole series at the scale of a particle - what sub-tomogram averaging needs.

Gauge: every measure is computed in the alignment's own frame (features found in its own tomogram), so a 3D move of the
volume (shifts s_t - [A_t d]_xy) changes nothing.
"""
from __future__ import annotations

from functools import lru_cache
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from . import gpu, splat

HOLDOUT_APIX = 10.0                      # feature_holdout: voxel / pixel (Å) of images and boxes
HOLDOUT_BOX = 32                         # box (voxels) around each feature; the mask is a sphere of 0.4 box
HOLDOUT_FEATURES = 240                   # features (at most)
HOLDOUT_BANDS_A = ((160.0, 80.0), (80.0, 40.0), (40.0, 25.0))  # resolution bands (Å) of the correlations
HOLDOUT_PRIMARY = 1                      # the band of the summary score
HOLDOUT_WEDGE_DEG = 0.0                  # tilts within this angle of the held-out one left out of its prediction too
HOLDOUT_MASK = 0.4                       # radius of the features' sphere (x box)
HOLDOUT_MAX_OFFSET = 4                   # feature_holdout: tilt offsets searched within this many pixels
FEATURE_APIX_FACTOR = 2.0                # features found in a tomogram at this many x the holdout pixel


def _load(im):
    return im() if callable(im) else im


# --------------------------------------------------------------------------------------------- geometry
def tilt_positions(A: np.ndarray, shifts: np.ndarray, X: np.ndarray, warps=None, warp_shape=None,
                   apix_img: float = 1.0) -> np.ndarray:
    """Image positions (T, N, 2) Å of points X (N, 3) Å: [A_t X]_xy + s_t, moved by each tilt's image warp (tomo_warp
    field over tilt images of warp_shape pixels at apix_img) where there is one."""
    u = np.einsum("tij,nj->tni", np.asarray(A, np.float64)[:, :2], np.asarray(X, np.float64)) + np.asarray(shifts)[:, None]
    if warps is not None and warp_shape is not None:
        from .tomo_warp import evaluate
        c = np.array([warp_shape[1] // 2, warp_shape[0] // 2], np.float64)
        for t, f in enumerate(warps):
            if f is not None:
                u[t] = u[t] + evaluate(f, u[t] / apix_img + c, warp_shape)
    return u


def triangulate(A: np.ndarray, shifts: np.ndarray, u: np.ndarray) -> np.ndarray:
    """3D points (N, 3) Å that best reproduce image positions u (T, N, 2) Å under geometry A (T, 3, 3), shifts (T, 2)
    (least squares over the tilts; NaN positions left out): a point of one alignment's frame placed in another's."""
    J = np.asarray(A, np.float64)[:, :2]
    y = np.asarray(u, np.float64) - np.asarray(shifts)[:, None]
    ok = np.isfinite(y).all(-1)                                               # (T, N)
    H = np.einsum("tn,tai,taj->nij", ok, J, J)
    g = np.einsum("tn,tai,tna->ni", ok, J, np.nan_to_num(y))
    return np.linalg.solve(H + 1e-9 * np.eye(3), g[..., None])[..., 0]


def z_rot_of(A: np.ndarray) -> np.ndarray:
    """Tilt-axis angle (deg) of RELION tilt matrices with x_tilt 0: A = Rz(psi) Ry(theta)."""
    A = np.asarray(A, np.float64)
    return np.degrees(np.arctan2(A[:, 1, 0], A[:, 0, 0]))


def _ramp_filter(img: torch.Tensor, apix: float, z_rot_deg: float, thickness_a: float) -> torch.Tensor:
    """Weighted back-projection's ramp perpendicular to the tilt axis, floored at 1 / thickness (tomo_reconstruct's
    TiltFilter), with no change of pixel size."""
    h, w = img.shape
    ky = torch.fft.fftfreq(h, d=apix, device=img.device)[:, None]
    kx = torch.fft.rfftfreq(w, d=apix, device=img.device)[None, :]
    a = math.radians(z_rot_deg)
    kp = (kx * math.cos(a) + ky * math.sin(a)).abs()
    wgt = kp.clamp_min(1.0 / thickness_a) * thickness_a
    wgt[0, 0] = 0.0
    return torch.fft.irfft2(torch.fft.rfft2(img) * wgt, s=(h, w))


def prepared(images, apix_img: float, apix: float, dev, highpass_a: float = 1000.0) -> list[torch.Tensor]:
    """Tilt images at apix (tomo_align.prepare), slow background removed, unit standard deviation."""
    from .tomo_align import prepare
    out = []
    for im in images:
        x = prepare(_load(im), apix_img, apix, dev)
        h, w = x.shape
        ky = torch.fft.fftfreq(h, d=apix, device=dev)[:, None]
        kx = torch.fft.rfftfreq(w, d=apix, device=dev)[None, :]
        k2 = (ky ** 2 + kx ** 2) * 2 * math.pi ** 2
        x = torch.fft.irfft2(torch.fft.rfft2(x) * (1 - torch.exp(-k2 * (0.1874 * highpass_a) ** 2)), s=(h, w))
        out.append(x / x.std().clamp_min(1e-12))
    return out


# --------------------------------------------------------------------------------------------- features
def _box_max(volume: torch.Tensor, radius: int) -> torch.Tensor:
    """Cube maximum via three line maxima, preserving the padded neighbourhood."""
    width = 2 * radius + 1
    x = volume[None, None]
    for axis in range(3):
        kernel = [1, 1, 1]
        kernel[axis] = width
        pad = [0, 0, 0]
        pad[axis] = radius
        x = Fn.max_pool3d(x, kernel, stride=1, padding=pad)
    return x[0, 0]


def find_features(ims: list[torch.Tensor], apix: float, A: np.ndarray, shifts: np.ndarray, thickness_a: float,
                  n: int, box_a: float, warps=None, warp_shape=None, apix_img: float = 1.0) -> np.ndarray:
    """Positions (n, 3) Å of dense compact features: the tomogram (weighted back-projection at apix of the images ims,
    themselves at apix) band-passed to 60 - 300 Å, its local energy, maxima at least box_a apart inside the specimen's
    slab and away from the edges, strongest first."""
    from .tomo_align import backproject_one, slab_of
    dev = ims[0].device
    T = len(ims)
    h, w = ims[0].shape
    nz = max(8, int(thickness_a / apix / 2) * 2)
    shape = (nz, h, w)
    vol = torch.zeros(shape, device=dev)
    zr = z_rot_of(A)
    for t in range(T):
        vol += backproject_one(_ramp_filter(ims[t], apix, zr[t], thickness_a), apix, A[t], shifts[t], shape)
    # band-pass in 3D: features of 60 - 300 Å
    f = torch.fft.rfftn(vol)
    del vol
    k2 = (torch.fft.fftfreq(nz, apix, device=dev)[:, None, None] ** 2 + torch.fft.fftfreq(h, apix, device=dev)[None, :, None] ** 2
          + torch.fft.rfftfreq(w, apix, device=dev)[None, None, :] ** 2) * 2 * math.pi ** 2
    f *= torch.exp(-k2 * (0.1874 * 60.0) ** 2) * (1 - torch.exp(-k2 * (0.1874 * 300.0) ** 2))
    v = torch.fft.irfftn(f, shape)
    del f, k2
    slab = slab_of(v, apix)
    k = max(3, int(round(0.25 * box_a / apix)) | 1)
    e = Fn.avg_pool3d((v * v)[None, None], k, stride=1, padding=k // 2)[0, 0] * slab[:, None, None]
    sep = max(1, int(round(0.5 * box_a / apix)))
    del v
    mx = _box_max(e, sep)
    keep = (e == mx) & (e > 0)
    m = int(math.ceil(0.75 * box_a / apix)) + 1
    keep[:, :m], keep[:, -m:], keep[:, :, :m], keep[:, :, -m:] = False, False, False, False
    iz, iy, ix = torch.nonzero(keep, as_tuple=True)
    val = e[iz, iy, ix]
    o = torch.argsort(val, descending=True)[:n]
    X = torch.stack([(ix[o].float() - w // 2) * apix, (iy[o].float() - h // 2) * apix, (iz[o].float() - nz // 2) * apix], -1)
    return X.cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------------------------- (a) feature holdout
def _box_offsets(B: int, apix: float, dev) -> torch.Tensor:
    r = (torch.arange(B, device=dev, dtype=torch.float32) - B // 2) * apix
    Z, Y, X = torch.meshgrid(r, r, r, indexing="ij")
    return torch.stack([X, Y, Z], -1).reshape(-1, 3)                     # (B^3, 3) Å, (x, y, z), z slowest


def _sample_at(img: torch.Tensor, xy_a: torch.Tensor, apix: float) -> torch.Tensor:
    """Bilinear values of img at positions (..., 2) Å from its centre (pixel n // 2), zero outside."""
    h, w = img.shape
    g = torch.stack([2 * (xy_a[..., 0] / apix + w // 2) / (w - 1) - 1, 2 * (xy_a[..., 1] / apix + h // 2) / (h - 1) - 1], -1)
    shp = g.shape[:-1]
    out = Fn.grid_sample(img[None, None], g.reshape(1, -1, 1, 2), align_corners=True, padding_mode="zeros")
    return out.reshape(shp)


@lru_cache(maxsize=None)
def _holdout_matches_grid_sample(device: torch.device | str) -> bool:
    """Check the installed CUDA grid sampler's rounding once per device."""

    # Mixed signs and fractional coordinates expose differences in FMA order.
    img = torch.arange(17 * 19, device=device, dtype=torch.float32).sin().reshape(17, 19)
    centers = torch.zeros((1, 2), device=device, dtype=img.dtype)
    offsets = torch.arange(514, device=device, dtype=img.dtype).cos().reshape(-1, 2) * 23
    expected = _sample_at(img, offsets[None], 2.7)
    actual = torch.zeros_like(expected)
    splat.holdout_update(img, centers, offsets, actual, 2.7, False)
    return torch.equal(actual, expected)


def feature_holdout(images, apix_img: float, A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray,
                    warps=None, warp_shape=None, apix: float = HOLDOUT_APIX, thickness_a: float = 3000.0,
                    n_features: int = HOLDOUT_FEATURES, box: int = HOLDOUT_BOX, bands=HOLDOUT_BANDS_A,
                    features: np.ndarray | None = None, held_out=None, device=None, ims=None, log=None,
                    feature_subset: np.ndarray | None = None, observe: int = 0, exclude: np.ndarray | None = None,
                    wedge_deg: float | None = None, mask_frac: float | None = None,
                    depth_window: tuple | None = None) -> dict:
    """(a): each held-out tilt k (default every tilt) predicted at compact features from the reconstruction of all
    other tilts (see the module's docstring). images (T arrays / callables at apix_img) or ims (prepared at apix);
    geometry A (T, 3, 3), shifts (T, 2) Å, image warps. features (n, 3) Å: given positions (picks), else found in the
    alignment's own tomogram. feature_subset: indices of the features scored (cross-validation against an engine that
    used the others). Returns per band the mean over held-out tilts of the mean feature correlation (`band_cc`), per
    tilt those values, its offset (Å; where tilt k's image puts the features relative to the others' prediction) and
    the number of features seen, the summary `score` (band HOLDOUT_PRIMARY), `high_tilt` (|tilt| > 30 deg) and
    `offset_rms_a`. observe > 0: also every feature's own offset in every tilt, searched within that many pixels, as
    landmark observations `_obs` (n, 5) = (feature, tilt, u_x, u_y, peak correlation) at the features `_X`.
    exclude (m, 3) Å: found features within half a box of these left out (the features an engine aligned by)."""
    t0 = time.time()
    dev = device or (ims[0].device if ims is not None else gpu.default())
    tilt_deg = np.asarray(tilt_deg, np.float64)
    T = len(tilt_deg)
    if ims is None:
        ims = prepared(images, apix_img, apix, dev)
    h, w = ims[0].shape
    A = np.asarray(A, np.float64)
    shifts = np.asarray(shifts, np.float64)
    box_a = box * apix
    if features is None:
        fa = FEATURE_APIX_FACTOR * apix
        small = [Fn.avg_pool2d(x[None, None], int(FEATURE_APIX_FACTOR))[0, 0] for x in ims] if FEATURE_APIX_FACTOR > 1 else ims
        X = find_features(small, fa, A, shifts, thickness_a, n_features + (0 if exclude is None else len(exclude)), box_a,
                          warps, warp_shape, apix_img)
        if exclude is not None and len(exclude):
            d = np.linalg.norm(X[:, None, :] - np.asarray(exclude, np.float64)[None], axis=-1).min(1)
            X = X[d > 0.5 * box_a][:n_features]
        if depth_window is not None and len(X) > 10:       # only features between these quantiles of their heights
            lo, hi = np.quantile(X[:, 2], depth_window)
            X = X[(X[:, 2] >= lo) & (X[:, 2] <= hi)]
    else:
        X = np.asarray(features, np.float64).reshape(-1, 3)
    if feature_subset is not None:
        X = X[np.asarray(feature_subset)]
    N = len(X)
    if N < 4:
        return dict(score=None, why=f"{N} features")
    u = tilt_positions(A, shifts, X, warps, warp_shape, apix_img)              # (T, N, 2) Å
    half = np.array([w // 2, h // 2]) * apix - (0.75 * box + 2) * apix
    inside = (np.abs(u) < half).all(-1)                                       # (T, N)
    dlt = _box_offsets(box, apix, dev)                                        # (B^3, 3)
    wedge_deg = HOLDOUT_WEDGE_DEG if wedge_deg is None else wedge_deg
    R = (HOLDOUT_MASK if mask_frac is None else mask_frac) * box * apix
    rr = dlt.norm(dim=1)
    mask3 = torch.clamp((R - rr) / (2 * apix) + 0.5, 0, 1).reshape(box, box, box)
    zr = z_rot_of(A)
    fil = [_ramp_filter(ims[t], apix, zr[t], thickness_a) for t in range(T)]
    At = torch.as_tensor(A, dtype=torch.float32, device=dev)
    ut = torch.as_tensor(u, dtype=torch.float32, device=dev)

    fused = False
    if (os.environ.get("CELERIS_TOMO_HOLDOUT", "1") == "1" and gpu.uses_cuda(ut.device)
            and not torch.are_deterministic_algorithms_enabled()):
        if gpu.sm80_or_newer(ut.device) and splat.enabled(ut):
            with gpu.optional_kernel("tilt holdout probe"):
                fused = _holdout_matches_grid_sample(ut.device)

    def update(dst: torch.Tensor, t: int, indices: torch.Tensor | None = None) -> None:
        nonlocal fused
        offsets = dlt @ At[t, :2].T
        centers = ut[t] if indices is None else ut[t][indices]
        if fused:
            try:
                splat.holdout_update(fil[t], centers, offsets, dst.view(len(dst), -1), apix, indices is not None)
                return
            except Exception as exc:
                gpu.kernel_fallback("tilt holdout", exc)
                fused = False
        samples = _sample_at(fil[t], centers[:, None, :] + offsets[None], apix).reshape_as(dst)
        if indices is None:
            dst.add_(samples)
        else:
            dst.sub_(samples)

    V = torch.zeros((N, box, box, box), device=dev)
    for t in range(T):
        update(V, t)
    # projection rays through the masked box for tilt k: camera frame q = (a, b, c) about the feature's image position,
    # box frame A_k^T q
    p = box
    pr = (torch.arange(p, device=dev, dtype=torch.float32) - p // 2) * apix
    nw = int(math.ceil(2 * R / apix)) + 1
    wr = (torch.arange(nw, device=dev, dtype=torch.float32) - nw // 2) * apix
    Qb, Qa, Qw = torch.meshgrid(pr, pr, wr, indexing="ij")                     # (p, p, nw): rows b (y), cols a (x)
    q = torch.stack([Qa, Qb, Qw], -1)                                          # camera frame (x, y, beam)
    pa, pb = torch.meshgrid(pr, pr, indexing="xy")                              # (p, p): x = pa, y = pb
    poff = torch.stack([pa, pb], -1)
    disc = torch.clamp((R - torch.sqrt(pa ** 2 + pb ** 2)) / (2 * apix) + 0.5, 0, 1)
    ky = torch.fft.fftfreq(p, d=apix, device=dev)[:, None]
    kx = torch.fft.rfftfreq(p, d=apix, device=dev)[None, :]
    kk = torch.sqrt(ky ** 2 + kx ** 2)
    hw = torch.ones_like(kk)
    hw[:, 1:(p - 1) // 2 + 1] = 2.0                                           # the half plane's other half
    bmask = [((kk >= 1 / lo) & (kk < 1 / hi)).float() * hw for lo, hi in bands]
    lo_all, hi_all = max(b[0] for b in bands), min(b[1] for b in bands)
    xband = ((kk >= 1 / lo_all) & (kk < 1 / hi_all)).float()
    held = range(T) if held_out is None else [int(k) for k in held_out]
    lim = HOLDOUT_MAX_OFFSET
    per_cc = np.full((T, len(bands)), np.nan)
    per_off = np.full((T, 2), np.nan)
    per_n = np.zeros(T, int)
    per_f = np.full((T, N), np.nan)                                           # each feature's correlation (primary band)
    obs = []
    from .tomo_align import _peak2d
    # Pack the ragged selections into one transfer. Keep only the small
    # peak windows and band scores across tilts, never the feature volumes.
    selected = [(k, np.flatnonzero(inside[k])) for k in held]
    selected = [(k, sel) for k, sel in selected if len(sel) >= 4]
    if not selected:
        return dict(score=None, why="no tilt with features inside")
    sizes = [len(sel) for _, sel in selected]
    indices = torch.as_tensor(np.concatenate([sel for _, sel in selected]), device=dev).split(sizes)
    scores, peaks, windows = [], [], []
    for (k, sel), si in zip(selected, indices):
        Vk = V[si]
        update(Vk, k, si)
        for t in np.flatnonzero((np.abs(tilt_deg - tilt_deg[k]) < wedge_deg) & (np.arange(T) != k)):
            update(Vk, int(t), si)                                               # the neighbours left out too
        Vk.mul_(mask3)
        X3 = q @ At[k]                                                         # A^T q: (p, p, nw, 3) box frame, Å
        g = (X3 / apix + box // 2) / ((box - 1) / 2) - 1                       # normalised (x, y, z)
        pred = Fn.grid_sample(Vk[:, None], g[None].expand(len(sel), -1, -1, -1, -1), align_corners=True,
                              padding_mode="zeros")[:, 0].sum(-1)              # (n, p, p)
        img = _sample_at(ims[k], ut[k][si][:, None, None, :] + poff[None], apix)   # (n, p, p)
        Pf = torch.fft.rfft2(pred * disc)
        If = torch.fft.rfft2(img * disc)
        cr = (Pf * If.conj()).real
        pp, ii = Pf.abs() ** 2, If.abs() ** 2
        for bm in bmask:
            num = (cr * bm).sum((1, 2))
            den = (torch.sqrt((pp * bm).sum((1, 2))) * torch.sqrt((ii * bm).sum((1, 2)))).clamp_min(1e-20)
            scores.append(num / den)
        # the tilt's offset: the features' band-limited cross-correlations summed (each feature at unit energy)
        # normalised: irfft2 sums the full plane / (p p); the norms are the full plane's (hw: the half plane's weights)
        nrm = (torch.sqrt((pp * xband * hw).sum((1, 2))) * torch.sqrt((ii * xband * hw).sum((1, 2)))).clamp_min(1e-20) / (p * p)
        cmf = torch.fft.fftshift(torch.fft.irfft2((If * Pf.conj() * xband) / nrm[:, None, None], s=(p, p)), dim=(-2, -1))
        cm = cmf.sum(0)
        c0 = p // 2
        part = cm[c0 - lim:c0 + lim + 1, c0 - lim:c0 + lim + 1]
        peaks.append(part.clone())
        if observe > 0:
            ol = int(observe)
            windows.append(cmf[:, c0 - ol:c0 + ol + 1, c0 - ol:c0 + ol + 1].contiguous())
        del Vk, pred, img, Pf, If, cm, cmf

    dy, dx, _ = _peak2d(torch.stack(peaks))
    if observe > 0:
        dyn, dxn, vn = _peak2d(torch.cat(windows))
        measured = torch.stack([dxn, dyn, vn], -1).cpu().numpy()
    offsets = torch.stack([dx, dy], -1).cpu().numpy()
    correlations = torch.cat(scores).cpu().numpy()
    start = 0
    for (k, sel), offset in zip(selected, offsets):
        end = start + len(sel)
        # Preserve the original contiguous NumPy mean per band and the
        # double-precision scaling of the aggregate tilt offset.
        rows = correlations[start * len(bands):end * len(bands)].reshape(len(bands), len(sel))
        per_cc[k] = [float(row.mean()) for row in rows]
        per_f[k, sel] = rows[HOLDOUT_PRIMARY]
        per_off[k] = offset.astype(np.float64) * apix
        per_n[k] = len(sel)
        if observe > 0:
            block = measured[start:end]
            obs.append(np.c_[sel, np.full(len(sel), k), u[k, sel] + block[:, :2] * apix, block[:, 2]])
        start = end
    ok = per_n > 0
    band_cc = [round(float(np.nanmean(per_cc[ok, b])), 4) for b in range(len(bands))]
    # the score's error: the features split in two (alternate ones), the halves' scores differ by about twice it
    halves = [float(np.nanmean(np.nanmean(per_f[ok][:, j::2], 1))) for j in (0, 1)]
    score_se = 0.5 * abs(halves[0] - halves[1])
    hi_t = ok & (np.abs(tilt_deg) > 30)
    off = np.hypot(per_off[ok, 0], per_off[ok, 1])
    out = dict(score=band_cc[HOLDOUT_PRIMARY], score_se=round(score_se, 4), band_cc=band_cc, bands_a=[list(b) for b in bands],
               high_tilt=round(float(np.nanmean(per_cc[hi_t, HOLDOUT_PRIMARY])), 4) if hi_t.any() else None,
               offset_rms_a=round(float(np.sqrt(np.mean(off ** 2))), 2), offset_median_a=round(float(np.median(off)), 2),
               features=int(N), tilts=int(ok.sum()), apix=apix, box=box, seconds=round(time.time() - t0, 1),
               per_tilt_cc=[[None if not np.isfinite(v) else round(float(v), 4) for v in r] for r in per_cc],
               per_tilt_offset_a=[[None if not np.isfinite(v) else round(float(v), 2) for v in r] for r in per_off],
               per_tilt_features=per_n.tolist())
    out["_X"] = X
    if observe > 0:
        out["_obs"] = np.concatenate(obs) if obs else np.zeros((0, 5))
    if log:
        log(f"[tomo quality] feature hold-out: {N} features, band cc " + ", ".join(
            f"{b[0]:g}-{b[1]:g} Å {c:.3f}" for b, c in zip(bands, band_cc)) + f", offsets {out['offset_rms_a']:.1f} Å rms "
            f"({out['seconds']:.1f} s)")
    return out


# --------------------------------------------------------------------------------------------- whole-slab holdout
def slab_holdout(images, apix_img: float, A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray,
                 apix: float = 20.0, thickness_a: float = 3000.0, device=None) -> dict:
    """Each tilt against the reprojection of the whole tomogram made without it (tomo_align.projection_match, score
    only; 40 - 400 Å at 20 Å pixels): mean, |tilt| > 30 deg mean, per tilt."""
    from .tomo_align import prepare, projection_match
    dev = device or gpu.default()
    ims = [prepare(_load(im), apix_img, apix, dev) for im in images]
    _, hh = projection_match(ims, apix, np.asarray(A), np.asarray(shifts), np.asarray(tilt_deg), thickness_a, 1, update=False)
    cc = hh["cc"]
    hi = np.abs(tilt_deg) > 30
    return dict(score=round(float(np.mean(cc)), 4), high_tilt=round(float(np.mean(cc[hi])), 4) if hi.any() else None,
                per_tilt=[round(float(x), 4) for x in cc])


# --------------------------------------------------------------------------------------------- (c) common line
AXIAL_APIX = 10.0
AXIAL_BAND_A = (400.0, 30.0)
AXIAL_STRIPS = 3


def _axial_warp(
    xy: torch.Tensor, field: tuple[int, np.ndarray], shape: tuple[int, ...], apix_img: float,
) -> torch.Tensor:
    """Apply a 2 × 2 displacement grid on the device, or evaluate a general spline on CPU."""
    from .tomo_warp import evaluate, grid_dims

    if (gpu.uses_cuda(xy.device) and xy.dtype == torch.float32 and grid_dims(field[0]) == (2, 2)
            and np.result_type(np.float32, apix_img) == np.float32 and not torch.are_deterministic_algorithms_enabled()):
        if not gpu.is_rocm() and splat.enabled(xy):
            with gpu.optional_kernel("axial displacement", fallback_on_oom=True):
                values = torch.as_tensor(field[1], dtype=torch.float64, device=xy.device).contiguous()
                return splat.axial_warp(xy, values, shape, apix_img)
    cpx = np.array([shape[1] // 2, shape[0] // 2])
    d = evaluate(field, xy.reshape(-1, 2).cpu().numpy() / apix_img + cpx, shape)
    return xy + torch.as_tensor(d, dtype=torch.float32, device=xy.device).reshape(xy.shape)


def axial_profiles(ims: list[torch.Tensor], apix: float, A: np.ndarray, shifts: np.ndarray, warps=None, warp_shape=None,
                   apix_img: float = 1.0, strips: int = AXIAL_STRIPS, z0_a: float = 0.0) -> torch.Tensor:
    """Per tilt the profiles (T, strips, L) along the tilt axis of the aligned images: image rows across the axis
    summed with a window over the specimen's x (cosine-stretched: x = (u - z0 sin theta) / cos theta for points at the
    specimen's height z0_a), one window per strip of x. Warps: the image read at the warped positions."""
    dev = ims[0].device
    T = len(ims)
    h, w = ims[0].shape
    A = np.asarray(A, np.float64)
    L = int(0.8 * min(h, w)) // 2 * 2
    Wx = int(0.9 * min(h, w)) // 2 * 2
    v = (torch.arange(L, device=dev, dtype=torch.float32) - L // 2) * apix
    ext = 0.5 * min(h, w) * apix                                              # the field's half width (Å)
    out = torch.zeros((T, strips, L), device=dev)
    c = (np.arange(strips) - (strips - 1) / 2) * (0.6 * ext) / max(1, strips - 1) * 2 if strips > 1 else np.zeros(1)
    sw = (0.6 * ext) / max(1, strips) * 1.2                                    # each strip's half width in x (Å)
    U = (torch.arange(Wx, device=dev, dtype=torch.float32) - Wx // 2) * apix
    V = v[:, None]
    centers = torch.as_tensor(c, dtype=torch.float32, device=dev)[:, None]
    for t in range(T):
        th = math.atan2(-A[t][2, 0], A[t][2, 2])
        ct = max(0.2, math.cos(th))
        # aligned frame (u across, v along the axis) -> image: [A (x, v, z0)]_xy + s, x = (u - z0 sin) / cos: the image
        # row sampled uniformly, the window over the specimen's x at the specimen's height
        X = (U - z0_a * math.sin(th)) / ct
        px = float(A[t][0, 0]) * X + float(A[t][0, 1]) * V + float(A[t][0, 2]) * z0_a + float(shifts[t][0])
        py = float(A[t][1, 0]) * X + float(A[t][1, 1]) * V + float(A[t][1, 2]) * z0_a + float(shifts[t][1])
        xy = torch.stack([px, py], -1)
        if warps is not None and warp_shape is not None and warps[t] is not None:
            xy = _axial_warp(xy, warps[t], warp_shape, apix_img)
        im = _sample_at(ims[t], xy, apix)                                      # (L, Wx)
        # The window is constant along each column.
        g = torch.clamp(1 - ((X - centers) / sw).abs(), 0, 1) ** 2
        out[t] = (im[None] * g[:, None, :]).sum(-1) / ct
    return out


def axial_consistency(images, apix_img: float, A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray,
                      warps=None, warp_shape=None, apix: float = AXIAL_APIX, band=AXIAL_BAND_A, device=None,
                      ims=None, z0_a: float = 0.0) -> dict:
    """(c): per tilt and strip, the band-passed profile along the tilt axis against the mean of the other tilts'
    (leave-one-out): correlation at zero offset and the offset of the 1D cross-correlation peak (Å along the axis).
    The strips' offsets differ by about (x_j - x_0) times a turn of the tilt's image (rad): `turn_deg` per tilt from
    their slope. Returns score (mean correlation), offset_rms_a, turn_rms_deg and per tilt values."""
    dev = device or (ims[0].device if ims is not None else gpu.default())
    if ims is None:
        ims = prepared(images, apix_img, apix, dev)
    tilt_deg = np.asarray(tilt_deg, np.float64)
    prof = axial_profiles(ims, apix, A, shifts, warps, warp_shape, apix_img, z0_a=z0_a)  # (T, S, L)
    T, S, L = prof.shape
    k = torch.fft.rfftfreq(L, d=apix, device=dev)
    k2 = k ** 2 * 2 * math.pi ** 2
    flt = torch.exp(-k2 * (0.1874 * band[1]) ** 2) * (1 - torch.exp(-k2 * (0.1874 * band[0]) ** 2))
    win = torch.hann_window(L, periodic=False, device=dev) ** 0.5
    F = torch.fft.rfft(prof * win, dim=-1) * flt
    tot = F.sum(0)
    lim = max(2, int(60.0 / apix))
    other = (tot - F) / (T - 1)
    cross = F * other.conj()
    num = cross.real.sum(-1)
    den = torch.sqrt((F.abs() ** 2).sum(-1) * (other.abs() ** 2).sum(-1)).clamp_min(1e-20)
    x = torch.fft.fftshift(torch.fft.irfft(cross, n=L, dim=-1), dim=-1)
    part = x[..., L // 2 - lim:L // 2 + lim + 1]
    ii = part.argmax(-1).clamp(1, part.shape[-1] - 2)
    a, b0, c_ = (part.gather(-1, (ii + shift)[..., None])[..., 0] for shift in (-1, 0, 1))
    d = a - 2 * b0 + c_
    frac = torch.where(d.abs() > 1e-12, 0.5 * (a - c_) / d, torch.zeros_like(d)).clamp(-1, 1)
    offsets = (ii.float() + frac - lim) * apix
    cc, off = torch.stack([num / den, offsets]).cpu().numpy().astype(np.float64)
    ext = 0.5 * min(ims[0].shape) * apix
    xs = (np.arange(S) - (S - 1) / 2) * (0.6 * ext) / max(1, S - 1) * 2
    turn = np.degrees(np.polyfit(xs, off.T, 1)[0]) if S > 1 else np.zeros(T)
    mo = off.mean(1)
    return dict(score=round(float(cc.mean()), 4), offset_rms_a=round(float(np.sqrt(np.mean(mo ** 2))), 2),
                turn_rms_deg=round(float(np.sqrt(np.mean(turn ** 2))), 3),
                per_tilt_cc=[round(float(x), 4) for x in cc.mean(1)], per_tilt_offset_a=[round(float(x), 2) for x in mo],
                per_tilt_turn_deg=[round(float(x), 3) for x in turn])


AXIS_CL_SPAN_DEG = 4.0                   # axis_by_common_line: the tilt-axis angles tried, this far either side of the start
AXIS_CL_STEP_DEG = 0.5                   # ... on this grid, each peak then placed by a parabola through its neighbours
AXIS_CL_BAND_A = AXIAL_BAND_A            # ... the profiles' band (Å)
AXIS_CL_ADOPT_DEG = 0.4                  # tomo_engines: a common-line axis this far from the landmarks' is adopted (nearer:
                                         # the landmarks' kept; turns of 0.26 / 0.38 deg on 13069 TS5 / TS10 lowered
                                         # their registration onto the deposited tomograms by 0.009 each, a 0.35 deg
                                         # turn on the simulated SIM_L1 helped, 6.3 -> 5.5 A: not consistent below 0.4;
                                         # adopted turns 0.45 - 1.42 deg all helped) ...
AXIS_CL_AGREE_DEG = 0.5                  # ... when the two halves of the field along the axis put it within this of each
                                         # other (two independent estimates; real series: within 0.02 - 0.26 deg on 5
                                         # series of 2 entries; simulated 2600 A fields with 450 blobs 340 A thick: the
                                         # peak 0.1 - 0.8 deg off, the halves apart by up to 2 deg)


def _peak(grid: np.ndarray, sc: np.ndarray) -> tuple[float, bool]:
    """(grid value of the maximum moved by a parabola through its neighbours, interior)."""
    k = int(np.argmax(sc))
    d = float(grid[k])
    interior = 0 < k < len(grid) - 1
    if interior:
        a, b, c = sc[k - 1], sc[k], sc[k + 1]
        den = a - 2 * b + c
        if den < 0:
            d += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) * float(grid[1] - grid[0])
    return d, interior


def axis_by_common_line(ims, apix: float, z_rot: np.ndarray, y_tilt: np.ndarray, shifts: np.ndarray,
                        tilt_deg: np.ndarray, span_deg: float = AXIS_CL_SPAN_DEG,
                        step_deg: float = AXIS_CL_STEP_DEG, band=None) -> dict:
    """The tilt-axis angle at which the aligned images' common line agrees best (axial_consistency's score), with the
    shifts and per-tilt angles held (z_rot (T,) all turned by the same angle). Every image row along the right axis
    integrates one plane of the specimen; along an axis turned by d a point at x across it moves along the axis by
    d x cos(theta), differently in each tilt, and the profiles stop agreeing (EMPIAR-11969 one series: score 0.49 at
    -2 deg, 0.64 at the peak; the score with the shifts held matched the one with the shifts matched again at each angle
    to 0.001). The same score on each half of the profiles (the two halves of the field along the axis) gives two
    independent peaks: their difference is the estimate's precision. ims: tomo_quality.prepared at apix. Returns psi
    (the mean z_rot at the peak), turn_deg (from the start), the scores at the start and at the peak, interior (the peak
    inside the span), halves_deg (the halves' turns), agree (both interior, within AXIS_CL_AGREE_DEG) and the grid."""
    z_rot = np.asarray(z_rot, np.float64)
    y_tilt = np.asarray(y_tilt, np.float64)
    from .tomo_io import tilt_matrices
    T = len(z_rot)
    n = int(round(span_deg / step_deg))
    grid = np.arange(-n, n + 1) * float(step_deg)
    lo, hi = band or AXIS_CL_BAND_A
    dev = ims[0].device

    def scores(d):
        """The leave-one-out profile correlation (axial_consistency's) on the whole profiles and on each half."""
        A = tilt_matrices(np.zeros(T), y_tilt, z_rot + d)
        prof = axial_profiles(ims, apix, A, shifts)                          # (T, S, L)
        L = prof.shape[-1]
        k = torch.fft.rfftfreq(L, d=apix, device=dev)
        k2 = k ** 2 * 2 * math.pi ** 2
        flt = torch.exp(-k2 * (0.1874 * hi) ** 2) * (1 - torch.exp(-k2 * (0.1874 * lo) ** 2))
        out = []
        for part in (slice(0, L), slice(0, L // 2), slice(L // 2, L)):
            x = torch.zeros_like(prof)
            m = part.stop - part.start
            x[..., part] = prof[..., part] * torch.hann_window(m, periodic=False, device=dev) ** 0.5
            F = torch.fft.rfft(x, dim=-1) * flt
            o = (F.sum(0, keepdim=True) - F) / (T - 1)
            num = (F * o.conj()).real.sum(-1)
            den = (torch.sqrt((F.abs() ** 2).sum(-1)) * torch.sqrt((o.abs() ** 2).sum(-1))).clamp_min(1e-20)
            out.append(float((num / den).mean()))
        return out

    sc = np.array([scores(d) for d in grid])                                  # (grid, 3)
    d, interior = _peak(grid, sc[:, 0])
    best = scores(d)[0] if d != grid[int(np.argmax(sc[:, 0]))] else float(sc[:, 0].max())
    if best < sc[:, 0].max():                         # the parabola's vertex scored lower than the grid point: keep that
        d, best = float(grid[int(np.argmax(sc[:, 0]))]), float(sc[:, 0].max())
    h1, i1 = _peak(grid, sc[:, 1])
    h2, i2 = _peak(grid, sc[:, 2])
    return dict(psi=round(float(np.mean(z_rot) + d), 3), turn_deg=round(d, 3), score=round(best, 4),
                score_start=round(float(sc[n, 0]), 4), interior=bool(interior),
                halves_deg=[round(h1, 3), round(h2, 3)],
                agree=bool(i1 and i2 and abs(h1 - h2) <= AXIS_CL_AGREE_DEG),
                grid=[[round(float(g), 2)] + [round(float(x), 4) for x in v] for g, v in zip(grid, sc)])


# --------------------------------------------------------------------------------------------- all of them
def score_alignment(images, apix_img: float, A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray, warps=None,
                    warp_shape=None, thickness_a: float = 3000.0, device=None, features=None, ims=None, log=None,
                    slab: bool = False, apix: float = HOLDOUT_APIX) -> dict:
    """(a) and (c) of one alignment (and the whole-slab hold-out with slab), without the per-tilt lists."""
    dev = device or gpu.default()
    if ims is None:
        ims = prepared(images, apix_img, apix, dev)
    out = {}
    fh = feature_holdout(None, apix_img, A, shifts, tilt_deg, warps, warp_shape, apix, thickness_a, ims=ims,
                         features=features, log=log, device=dev)
    out["holdout"] = fh
    z0 = float(np.median(fh["_X"][:, 2])) if "_X" in fh else 0.0           # the specimen's height in this frame
    out["axial"] = axial_consistency(None, apix_img, A, shifts, tilt_deg, warps, warp_shape, apix, ims=ims, device=dev,
                                     z0_a=z0)
    if slab:
        out["slab"] = slab_holdout(images, apix_img, A, shifts, tilt_deg, thickness_a=thickness_a, device=dev)
    return out


def brief(q: dict) -> dict:
    """The summary numbers of score_alignment (no per-tilt lists, no feature positions)."""
    out = {}
    for k, v in q.items():
        if isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in v.items() if not kk.startswith("per_tilt") and not kk.startswith("_")}
        else:
            out[k] = v
    return out
