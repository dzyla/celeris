# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Gold fiducials found in every tilt image of a series and erased: the bead pixels (with their Fresnel fringe) replaced
by noise of the surroundings, so the beads leave no streaks in the tomograms and no dark disks in particle images.

Detection (detect_series), on each tilt binned to about diameter / 20 (5 Å for 10 nm gold):
  1. candidates: minima of a band-pass (Gaussian 0.25 - 0.75 diameter, as tomo_align.bead_evidence) whose robust z
     over the tilt is >= CAND_Z, at least NMS_FRAC diameter apart (touching beads both kept), sub-pixel by a parabola;
     each with its contrast (contrast(): the share of the beam its core takes away, from the raw image's mean);
  2. 3D blobs (group_beads): a candidate's line of sight (the tilt's alignment) searched in depth for the point whose
     projections meet candidates of the most other tilts (within MATCH_FRAC x diameter); kept when seen in >= MIN_VIEWS
     tilts and >= MIN_SHARE of the tilts it projects into, its position re-fitted to those candidates (least squares).
     A gold bead is a sphere: the same dark disk in every tilt at the projection of one 3D point; texture, ice and
     lamella edges are not;
  3. gold (is_gold): a 3D blob whose median z over its tilts is >= BEAD_Z, whose mean patch (each tilt's patch on the
     pixels nearer it than any other candidate, own_region) has its half-depth radius within SIZE_RANGE x diameter and
     is round (BEAD_ROUND), and whose median contrast is >= CONTRAST_MIN (gold takes 0.28 - 0.66 of the beam in the
     RELION HIV tutorial; dense grains of a lamella pass too, but alone: a series with fewer than MIN_SERIES such
     blobs has none);
  4. a series with >= MIN_GOLD beads gets a second look with those beads erased from the working images: beads in
     touching clusters and beads overlapping others in some tilts come out alone; then single-tilt marks - a
     candidate no bead took whose patch correlates with the series' mean bead >= RESCUE_NCC (beads near the field's
     edge seen in a few tilts only).
Each bead is marked in every tilt it projects into (also where no candidate was found: beads hidden by dense matter
or outside the field), at the matched candidate where there is one, else at its projection with a disk wider by twice
the fit residual. The disk's radius: where the series' mean bead profile has come back from the dark core and its
bright Fresnel fringe to within FRINGE_FRAC of the core's depth, plus DILATE_PX working pixels (65 - 75 Å for 10 nm
gold at 1.35 Å / px).

Erasing (erase): per bead a square patch (4 mask radii); the ring between the mask and 2 mask radii (all disks left
out) gives a plane (the local mean and its slope) and a power spectrum (periodogram of the plane-subtracted ring,
radially averaged); the disk is filled with Gaussian noise of that spectrum on that plane. The noise is seeded per
tilt and image kind (noise_seed: tilt_uid, micrograph / even / odd): the same file is erased the same way by every
job, and the two half images get independent noise (their half tomograms share no filled signal).

Storage and readers (series_gold, tilt_marks, read_tilt): TomoReconstruct's erase_gold detects the beads per series
(auto: where TomoAlign's gold check passes) and writes gold_<series>.npz in its job (tilt_uid, x_a, y_a - Å from the
image centre, x = column, as the tilt geometry - and r_a per mark, the 3D beads); its series dict carries `gold` =
{mode, erase, beads, marks, file, diameter_a, mask_radius_a, ...}. Later jobs on its tomograms (TomoPick, then
TomoExtract with erase_gold auto) read the marks through `tilt_marks` and erase the same pixels with the same seed.
The raw images are never changed; TomoAlign reads them raw (it aligns on the beads).
"""
from __future__ import annotations

import hashlib
import math
import os
import threading
import time

import numpy as np
import torch

from . import pathmap
from . import gpu

CAND_Z = 5.0              # a tilt's candidate: band-pass robust z (dark blob of the bead's size) at least this
SEED_Z = 6.0              # ... and a candidate seeds a 3D bead search from this z
NMS_FRAC = 0.6            # candidates at least this x diameter apart (touching beads are one diameter apart)
MATCH_FRAC = 0.25         # a candidate is a bead's in a tilt when within this x diameter of its projection
MIN_VIEWS = 5             # a 3D bead: candidates in at least this many tilts ...
MIN_SHARE = 0.4           # ... and in at least this share of the tilts it projects into
BEAD_Z = 8.0              # gold: median z over the tilts a bead is seen in at least this
SIZE_RANGE = (0.25, 0.6) # ... its mean patch's half-depth radius within this x diameter (10 nm gold: 30-48 Å)
BEAD_ROUND = 0.88         # ... and round: the mean patch correlates with its radial average this well
CONTRAST_MIN = 0.1        # ... and takes away at least this share of the beam (contrast(); images with a mean):
                          # 10 nm gold 0.30 - 0.66 (RELION HIV tutorial), protein of its size a few percent
MIN_SERIES = 3            # fewer gold-like 3D blobs in a series than this: none (lone dark grains on lamellae)
MIN_GOLD = 6              # series with at least this many beads: also single-tilt marks (beads in a few tilts only) ...
RESCUE_NCC = 0.6          # ... a candidate correlating with the series' mean bead this well (within 0.6 diameter)
FRINGE_FRAC = 0.15        # mask radius: the mean bead profile within this share of the core depth beyond its fringe
DILATE_PX = 2             # ... plus this many working pixels
WORK_DIAM = 20.0          # working pixel = diameter / this, within WORK_APIX
WORK_APIX = (3.0, 8.0)
MODES = ("off", "auto", "on")   # erase_gold: auto = where the gold check (tomo_align.bead_evidence on the tilt nearest
                                # 0 deg, its BEAD_MIN / BEAD_NCC) passes


def work_apix(diameter_a: float, apix_img: float) -> float:
    """Pixel (Å) the beads are found at."""
    return max(apix_img, min(WORK_APIX[1], max(WORK_APIX[0], diameter_a / WORK_DIAM)))


# ------------------------------------------------------------------------------------------------ candidates
def _robust_z(f: torch.Tensor, margin: int) -> torch.Tensor:
    inner = f[margin:-margin, margin:-margin] if margin > 0 and min(f.shape) > 2 * margin + 4 else f
    v = inner.flatten()
    if v.numel() > 2_000_000:
        v = v[:: v.numel() // 1_000_000 + 1]
    med = v.median()
    mad = (v - med).abs().median() * 1.4826 + 1e-9
    return (med - f) / mad                                   # dark: positive


@torch.no_grad()
def tilt_candidates(img, apix_img: float, diameter_a: float, apix_w: float, dev, z_min: float = CAND_Z,
                    max_n: int = 600, prepared: bool = False) -> dict:
    """Dark blobs of the bead's size in one tilt: positions xy_a (n, 2) Å from the image centre (x = column), robust z
    (n,), and the prepared (binned, mean 0, edges tapered) image x on dev with its pixel apix_w (prepared: img is
    such an image already)."""
    from .tomo_align import bandpass, prepare
    mean0 = float("nan")
    if prepared:
        x = img.to(dev)
    else:
        img = img() if callable(img) else img
        mean0 = float(img.float().mean()) if torch.is_tensor(img) else float(np.mean(img, dtype=np.float64))
        x = prepare(img, apix_img, apix_w, dev)
    h, w = x.shape
    f = bandpass(x, apix_w, 0.75 * diameter_a, 0.25 * diameter_a)
    taper_px = int(math.ceil(0.05 * max(h, w)))               # prepare's cosine edge
    m = taper_px + int(math.ceil(0.5 * diameter_a / apix_w)) + 1
    z = _robust_z(f, m)
    sep = max(1, int(round(NMS_FRAC * diameter_a / apix_w)))
    mx = torch.nn.functional.max_pool2d(z[None, None], 2 * sep + 1, stride=1, padding=sep)[0, 0]
    keep = (z == mx) & (z >= z_min)
    keep[:m], keep[-m:], keep[:, :m], keep[:, -m:] = False, False, False, False
    ys, xs = torch.nonzero(keep, as_tuple=True)
    v = z[ys, xs]
    o = torch.argsort(v, descending=True)[:max_n]
    ys, xs, v = ys[o], xs[o], v[o]
    # sub-pixel: a parabola through the peak and its neighbours on each axis
    def off(a, b, c):
        d = a - 2 * b + c
        return torch.where(d.abs() > 1e-9, 0.5 * (a - c) / d, torch.zeros_like(d)).clamp(-0.5, 0.5)
    dy = off(z[ys - 1, xs], v, z[ys + 1, xs]) if len(ys) else ys.float()
    dx = off(z[ys, xs - 1], v, z[ys, xs + 1]) if len(ys) else xs.float()
    xy = torch.stack([(xs.float() + dx - w // 2) * apix_w, (ys.float() + dy - h // 2) * apix_w], -1)
    return dict(xy_a=xy.cpu().numpy().astype(np.float64), z=v.cpu().numpy().astype(np.float64), x=x, apix=apix_w,
                mean0=mean0)


def contrast(patches: np.ndarray, own: np.ndarray, mean0: float, apix_w: float, diameter_a: float) -> np.ndarray:
    """How much of the beam each blob takes away: (local level - core) / local intensity, the core = the mean within
    0.2 diameter, the local level = the median of its own pixels 0.8 - 1.2 diameters out, the local intensity = the
    image's mean (mean0: the prepared patches have it removed) + that level. Gold (10 nm) takes ~10 - 20 % of the
    beam; protein of its size a few percent. NaN for images without a positive mean (normalised input)."""
    n = len(patches)
    if not n or not mean0 > 0:
        return np.full(n, np.nan)
    s = patches.shape[-1]
    rr = np.hypot(*np.meshgrid(np.arange(s) - s // 2, np.arange(s) - s // 2)) * apix_w
    core = patches[:, rr <= 0.2 * diameter_a].mean(1)
    ring_m = (rr >= 0.8 * diameter_a) & (rr <= 1.2 * diameter_a)
    level = np.array([np.median(p[ring_m & o]) if (ring_m & o).any() else np.median(p[ring_m])
                      for p, o in zip(patches, own)])
    I = mean0 + level
    return np.where(I > 0, (level - core) / np.maximum(I, 1e-12), np.nan)


def _patches(x: torch.Tensor, xy_a: np.ndarray, apix: float, size: int) -> torch.Tensor:
    from .tomo_align import _patches as tp
    if not len(xy_a):
        return x.new_zeros(0, size, size)
    return tp(x, torch.as_tensor(xy_a, dtype=torch.float32, device=x.device), size, apix)


def own_region(xy_a: np.ndarray, idx: np.ndarray, apix_w: float, size: int, diameter_a: float) -> np.ndarray:
    """(len(idx), size, size) bool: the pixels of each candidate's patch nearer to it than to any other candidate of
    the tilt within 1.5 diameters (xy_a: all the tilt's candidates). A bead touching others keeps its own half of
    each neighbour's line, so its core and the near side of its fringe."""
    r = (np.arange(size) - size // 2) * apix_w
    off = np.stack(np.meshgrid(r, r, indexing="xy"), -1)              # (s, s, 2): x, y
    out = np.ones((len(idx), size, size), bool)
    if len(xy_a) < 2:
        return out
    for k, i in enumerate(idx):
        d = xy_a - xy_a[i]
        nb = np.flatnonzero((np.hypot(d[:, 0], d[:, 1]) < 1.5 * diameter_a) & (np.arange(len(xy_a)) != i))
        if not len(nb):
            continue
        own = np.hypot(off[..., 0], off[..., 1])
        for j in nb:
            out[k] &= own <= np.hypot(off[..., 0] - d[j, 0], off[..., 1] - d[j, 1])
    return out


def _radial(p: torch.Tensor, nbin: int) -> torch.Tensor:
    """Radial means (n, nbin) of patches (n, s, s) about their centre pixel (s // 2), 1-pixel bins."""
    s = p.shape[-1]
    r = torch.arange(s, device=p.device, dtype=torch.float32) - s // 2
    rr = torch.sqrt(r[:, None] ** 2 + r[None, :] ** 2).round().long().clamp(max=nbin)
    idx = rr.flatten()
    cnt = torch.bincount(idx, minlength=nbin + 1).float().clamp_min(1)
    out = torch.zeros(p.shape[0], nbin + 1, device=p.device)
    out.index_add_(1, idx, p.reshape(p.shape[0], -1))
    return (out / cnt)[:, :nbin]


# ------------------------------------------------------------------------------------------------ 3D beads
def _nearest_maps(cands: list, shape_w: tuple, apix_w: float, tol_a: float):
    """Per tilt: index of the nearest candidate (-1 none within tol) on a grid of tol / 2 pixels covering the image."""
    from scipy.ndimage import distance_transform_edt
    g = tol_a / 2.0
    H = int(math.ceil(shape_w[0] * apix_w / g)) + 2
    W = int(math.ceil(shape_w[1] * apix_w / g)) + 2
    maps = []
    for c in cands:
        lab = np.full((H, W), -1, np.int32)
        if len(c["xy_a"]):
            ix = np.clip(np.round(c["xy_a"][:, 0] / g + W // 2).astype(int), 0, W - 1)
            iy = np.clip(np.round(c["xy_a"][:, 1] / g + H // 2).astype(int), 0, H - 1)
            order = np.argsort(c["z"])                       # the strongest wins a shared cell
            lab[iy[order], ix[order]] = order
            d, (jy, jx) = distance_transform_edt(lab < 0, return_indices=True)
            lab = np.where(d * g <= tol_a, lab[jy, jx], -1)
        maps.append(lab)
    return maps, g, H, W


def _lookup(maps, g, H, W, uv: np.ndarray) -> np.ndarray:
    """uv (T, ..., 2) Å -> candidate index per tilt (-1: none within tol)."""
    out = np.full(uv.shape[:-1], -1, np.int32)
    ix = np.round(uv[..., 0] / g + W // 2).astype(np.int64)
    iy = np.round(uv[..., 1] / g + H // 2).astype(np.int64)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    for t, lab in enumerate(maps):
        o = ok[t]
        out[t][o] = lab[iy[t][o], ix[t][o]]
    return out


def _inside(uv: np.ndarray, half_a: np.ndarray, margin_a: float) -> np.ndarray:
    return (np.abs(uv[..., 0]) < half_a[1] - margin_a) & (np.abs(uv[..., 1]) < half_a[0] - margin_a)


def _triangulate(A2: np.ndarray, sh: np.ndarray, t: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Least-squares 3D point from observations uv (n, 2) in tilts t: min sum |A2_t X + s_t - uv|^2."""
    M = A2[t]                                                # (n, 2, 3)
    lhs = np.einsum("nij,nik->jk", M, M) + 1e-9 * np.eye(3)
    rhs = np.einsum("nij,ni->j", M, uv - sh[t])
    return np.linalg.solve(lhs, rhs)


def group_beads(cands: list, A: np.ndarray, sh: np.ndarray, tilt_deg: np.ndarray, half_a: np.ndarray,
                diameter_a: float, apix_w: float, shape_w: tuple, depth_a: float) -> list:
    """3D beads from per-tilt candidates: [{X (3,), seen: {tilt index: candidate index}, visible}]."""
    T = len(cands)
    tol = MATCH_FRAC * diameter_a
    maps, g, H, W = _nearest_maps(cands, shape_w, apix_w, tol)
    A2 = A[:, :2, :]
    zs = np.arange(-depth_a / 2, depth_a / 2 + 1e-6, max(tol * 0.75, 5.0))
    claimed = [np.zeros(len(c["z"]), bool) for c in cands]
    beads = []
    order = np.argsort(np.abs(tilt_deg), kind="stable")
    margin = 0.5 * diameter_a
    for t0 in order:
        c0 = cands[t0]
        for ci in np.argsort(-c0["z"]):
            if claimed[t0][ci] or c0["z"][ci] < SEED_Z:
                continue
            u = c0["xy_a"][ci]
            B, b = A2[t0][:, :2], A2[t0][:, 2]
            Binv = np.linalg.inv(B)
            Xxy = (Binv @ (u - sh[t0])[:, None]).T - (Binv @ b)[None, :] * zs[:, None]     # (Z, 2)
            X = np.c_[Xxy, zs]                                                           # (Z, 3)
            uv = np.einsum("tij,zj->tzi", A2, X) + sh[:, None, :]                        # (T, Z, 2)
            hit = _lookup(maps, g, H, W, uv)
            ins = _inside(uv, half_a, margin)
            free = np.zeros_like(hit, bool)
            for t in range(T):
                hh = hit[t] >= 0
                free[t][hh] = ~claimed[t][hit[t][hh]]
            score = (free & ins).sum(0)
            zi = int(np.argmax(score))
            if score[zi] < MIN_VIEWS:
                continue
            Xb = X[zi]
            for _ in range(3):                                # re-fit to the matched candidates, match again
                uvb = np.einsum("tij,j->ti", A2, Xb) + sh
                hb = _lookup(maps, g, H, W, uvb[:, None, :])[:, 0]
                ok = hb >= 0
                ok[ok] = ~np.array([claimed[t][hb[t]] for t in np.flatnonzero(ok)], bool)
                tt = np.flatnonzero(ok)
                if len(tt) < 3:
                    break
                obs = np.array([cands[t]["xy_a"][hb[t]] for t in tt])
                Xb = _triangulate(A2, sh, tt, obs)
            uvb = np.einsum("tij,j->ti", A2, Xb) + sh
            vis = _inside(uvb, half_a, margin)
            hb = _lookup(maps, g, H, W, uvb[:, None, :])[:, 0]
            seen = {int(t): int(hb[t]) for t in range(T) if hb[t] >= 0 and not claimed[t][hb[t]]}
            if len(seen) < MIN_VIEWS or len(seen) < MIN_SHARE * max(1, int(vis.sum())):
                continue
            for t, c in seen.items():
                claimed[t][c] = True
            beads.append(dict(X=Xb, seen=seen, visible=int(vis.sum())))
    return beads


# ------------------------------------------------------------------------------------------------ detection
def bead_shape(mean_patch: np.ndarray, apix_w: float, diameter_a: float) -> tuple[float, float, np.ndarray]:
    """A 3D blob's mean patch (over the tilts it is seen in, centred on it): the radius (Å) where its radial profile
    has come back to half the core's depth (linear between pixels), how round it is (correlation with its own radial
    average within 0.6 diameter) and the profile (background, the median beyond one diameter, subtracted)."""
    s = mean_patch.shape[-1]
    r = np.arange(s) - s // 2
    rr = np.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    ri = np.round(rr).astype(int)
    nb = s // 2
    prof = np.array([mean_patch[ri == k].mean() for k in range(nb)])
    out = rr >= diameter_a / apix_w
    prof = prof - (np.median(mean_patch[out]) if out.any() else 0.0)
    depth = prof[:2].mean()
    r_half = nb * apix_w
    if depth < 0:
        k = np.flatnonzero(prof > 0.5 * depth)
        if len(k) and k[0] > 0:
            j = int(k[0])
            f = (0.5 * depth - prof[j - 1]) / (prof[j] - prof[j - 1])
            r_half = (j - 1 + f) * apix_w
    m = rr <= 0.6 * diameter_a / apix_w
    sym = prof[np.minimum(ri, nb - 1)]
    a_ = mean_patch[m] - mean_patch[m].mean()
    c_ = sym[m] - sym[m].mean()
    rnd = float((a_ * c_).sum() / (np.sqrt((a_ * a_).sum()) * np.sqrt((c_ * c_).sum()) + 1e-12))
    return float(r_half), rnd, prof


def is_gold(z: float, r_half: float, rnd: float, diameter_a: float, con: float = float("nan")) -> bool:
    """A 3D blob is a gold bead: dark enough in the tilts it is seen in, of the bead's size, round, and taking away
    at least CONTRAST_MIN of the beam (where the images have an intensity scale)."""
    return bool(z >= BEAD_Z and SIZE_RANGE[0] * diameter_a <= r_half <= SIZE_RANGE[1] * diameter_a
                and rnd >= BEAD_ROUND and not con < CONTRAST_MIN)


def _blobs(groups: list, cands: list, A2: np.ndarray, sh: np.ndarray, apix_w: float, diameter_a: float) -> list:
    """Each 3D blob's mean patch, size, roundness, z and fit residual, and whether it is gold."""
    out = []
    for b in groups:
        tt = np.array(sorted(b["seen"]))
        P = np.stack([cands[t]["patch"][b["seen"][t]] for t in tt])
        M = np.concatenate([own_region(cands[t]["xy_a"], [b["seen"][t]], apix_w, P.shape[-1], diameter_a)
                            for t in tt]).astype(np.float64)
        P = P / (np.sqrt((P ** 2 * M).sum((1, 2), keepdims=True) / M.sum((1, 2), keepdims=True)) + 1e-9)
        zz = np.array([cands[t]["z"][b["seen"][t]] for t in tt])
        cc = np.array([cands[t]["contrast"][b["seen"][t]] for t in tt])
        con = float(np.nanmedian(cc)) if np.isfinite(cc).any() else float("nan")
        w = M.sum(0)
        mean = (P * M).sum(0) / np.maximum(w, 1e-9)                # neighbours' pixels left out tilt by tilt
        if (w == 0).any():
            mean[w == 0] = np.median(mean[w > 0])
        r_half, rnd, prof = bead_shape(mean, apix_w, diameter_a)
        obs = np.array([cands[t]["xy_a"][b["seen"][t]] for t in tt])
        res = np.linalg.norm(np.einsum("tij,j->ti", A2[tt], b["X"]) + sh[tt] - obs, axis=1)
        z = float(np.median(zz))
        out.append(dict(X=b["X"], seen=b["seen"], visible=b["visible"], views=len(tt), z=z, r_half=r_half,
                        round=rnd, contrast=con, profile=prof, mean=mean, resid_a=float(np.sqrt(np.mean(res ** 2))),
                        gold=is_gold(z, r_half, rnd, diameter_a, con)))
    return out


def _mask_radius(gold: list, apix_w: float, diameter_a: float) -> tuple[float, float, np.ndarray | None]:
    """The disk radius erased about each bead: where the kept beads' mean profile is back to within FRINGE_FRAC of the
    core's depth (past the bright Fresnel fringe), plus DILATE_PX working pixels; with the beads' median half-depth
    radius and the mean profile."""
    mask_r = 0.75 * diameter_a + DILATE_PX * apix_w
    if not gold:
        return mask_r, 0.0, None
    med_half = float(np.median([b["r_half"] for b in gold]))
    prof = np.mean([b["profile"] for b in gold], 0)
    depth = prof[:2].mean()
    if depth < 0:
        r_core = int(np.ceil(med_half / apix_w))
        far = np.abs(prof) < FRINGE_FRAC * abs(depth)
        r_end = next((r for r in range(r_core, len(prof)) if far[r:].all()), len(prof) - 1)
        mask_r = (r_end + DILATE_PX) * apix_w
    return float(mask_r), med_half, prof


def _bead_marks(marks: dict, gold: list, j0: int, cands: list, A2, sh, half_a, mask_r, med_half, resid):
    """Every tilt each bead projects into (any part of its disk inside the image): at the matched candidate, else at
    the projection with a disk wider by twice the fit residual."""
    for j, b in enumerate(gold):
        uv = np.einsum("tij,j->ti", A2, b["X"]) + sh
        rb = mask_r + max(0.0, b["r_half"] - med_half)
        for t in np.flatnonzero(_inside(uv, half_a, -rb)):
            c = b["seen"].get(int(t))
            p = cands[t]["xy_a"][c] if c is not None else uv[t]
            marks["t"].append(int(t))
            marks["x_a"].append(float(p[0]))
            marks["y_a"].append(float(p[1]))
            marks["r_a"].append(float(rb if c is not None else rb + 2 * resid))
            marks["bead"].append(j0 + j)
            marks["found"].append(c is not None)


@torch.no_grad()
def detect_series(images: list, apix_img: float, A: np.ndarray, sh: np.ndarray, tilt_deg: np.ndarray,
                  image_shape: tuple, diameter_a: float = 100.0, depth_a: float = 3000.0, device=None,
                  log=None) -> dict:
    """Gold beads of one tilt series (images: arrays / tensors / loaders of its tilts, in the order of A / sh /
    tilt_deg; image_shape (ny, nx) of the tilt images). Returns dict(beads (M, 3) Å, per bead z / r_half / round /
    views, marks {t (tilt index), x_a, y_a, r_a, bead (-1: a single-tilt mark), found} for every tilt each bead
    projects into, mask_radius_a, blobs (every 3D blob, for diagnostics), cands (per tilt), apix_w, profile)."""
    dev = device or gpu.default()
    T = len(images)
    apix_w = work_apix(diameter_a, apix_img)
    size = int(round(2.5 * diameter_a / apix_w / 2)) * 2 + 1
    half_a = np.array([image_shape[0], image_shape[1]], np.float64) * apix_img / 2
    tilt_deg = np.asarray(tilt_deg, np.float64)
    A2 = A[:, :2, :]

    means = []

    def look(xs, prepared):
        cands = []
        for k in range(T):
            c = tilt_candidates(xs[k], apix_img, diameter_a, apix_w, dev, prepared=prepared)
            c["patch"] = _patches(c["x"], c["xy_a"], apix_w, size).cpu().numpy()
            c["x"] = c["x"].cpu()
            if prepared:
                c["mean0"] = means[k]
            c["contrast"] = contrast(c["patch"], own_region(c["xy_a"], np.arange(len(c["z"])), apix_w, size,
                                                            diameter_a), c["mean0"], apix_w, diameter_a)
            cands.append(c)
        shape_w = tuple(cands[0]["x"].shape)
        groups = group_beads(cands, A, sh, tilt_deg, half_a, diameter_a, apix_w, shape_w, depth_a)
        return cands, _blobs(groups, cands, A2, sh, apix_w, diameter_a)

    # pass 1: candidates in every tilt, 3D blobs, gold beads
    cands, blobs = look(images, False)
    means = [c["mean0"] for c in cands]
    gold = [b for b in blobs if b["gold"]]
    if len(gold) < MIN_SERIES:
        for b in gold:
            b["gold"] = False
        gold = []
    mask_r, med_half, prof = _mask_radius(gold, apix_w, diameter_a)
    resid = float(np.sqrt(np.mean([b["resid_a"] ** 2 for b in gold]))) if gold else 0.0
    marks = dict(t=[], x_a=[], y_a=[], r_a=[], bead=[], found=[])
    _bead_marks(marks, gold, 0, cands, A2, sh, half_a, mask_r, med_half, resid)
    blobs2, rescued, rescue_ncc = [], 0, []
    if len(gold) >= MIN_GOLD:
        # pass 2, a second look with the beads found erased from the working images: beads in touching clusters
        # (one band-pass minimum between two or three beads) and beads that overlap others in some tilts come out
        # alone. 3D blobs again, then single-tilt marks: a candidate no blob took, z >= SEED_Z, contrast not below
        # CONTRAST_MIN, whose patch correlates with the series' own bead (the gold beads' mean patch) >= RESCUE_NCC
        # within 0.6 diameter (on its own_region) - beads seen in a few tilts only (at the field's edge at high tilt),
        # and beads of a 3D blob that failed the gold test as a whole (neighbours in its patches in some tilts).
        mt = np.asarray(marks["t"])
        mxy = np.c_[marks["x_a"], marks["y_a"]]
        mr = np.asarray(marks["r_a"])
        xs2 = [erase(cands[t]["x"].to(dev), mxy[mt == t], mr[mt == t], apix_w, seed=t) for t in range(T)]
        cands2, blobs2 = look(xs2, True)
        gold2 = [b for b in blobs2 if b["gold"]]
        _bead_marks(marks, gold2, len(gold), cands2, A2, sh, half_a, mask_r, med_half, resid)
        tmpl = np.mean([b["mean"] for b in gold], 0)
        s_ = tmpl.shape[-1]
        rr_ = np.hypot(*np.meshgrid(np.arange(s_) - s_ // 2, np.arange(s_) - s_ // 2))
        disk = rr_ <= 0.6 * diameter_a / apix_w
        taken = [set() for _ in range(T)]                    # candidates of gold beads (marked already)
        for b in gold2:
            for t, c in b["seen"].items():
                taken[t].add(c)
        for t in range(T):
            c = cands2[t]
            free = np.array([i for i in range(len(c["z"])) if i not in taken[t] and c["z"][i] >= SEED_Z], int)
            if not len(free):
                continue
            m = own_region(c["xy_a"], free, apix_w, s_, diameter_a) & disk
            pv = c["patch"][free]
            mn = m.sum((1, 2))
            pc = (pv - ((pv * m).sum((1, 2)) / mn)[:, None, None]) * m
            tc = (tmpl[None] - ((tmpl[None] * m).sum((1, 2)) / mn)[:, None, None]) * m
            ncc = (pc * tc).sum((1, 2)) / (np.sqrt((pc ** 2).sum((1, 2)) * (tc ** 2).sum((1, 2))) + 1e-12)
            rescue_ncc += [(t, float(c["xy_a"][i, 0]), float(c["xy_a"][i, 1]), float(c["z"][i]), float(v),
                            float(c["contrast"][i])) for i, v in zip(free, ncc)]
            for i in free[(ncc >= RESCUE_NCC) & ~(c["contrast"][free] < CONTRAST_MIN)]:
                marks["t"].append(t)
                marks["x_a"].append(float(c["xy_a"][i, 0]))
                marks["y_a"].append(float(c["xy_a"][i, 1]))
                marks["r_a"].append(float(mask_r))
                marks["bead"].append(-1)
                marks["found"].append(True)
                rescued += 1
        gold = gold + gold2
    marks = dict(t=np.asarray(marks["t"], np.int32), x_a=np.asarray(marks["x_a"], np.float32),
                 y_a=np.asarray(marks["y_a"], np.float32), r_a=np.asarray(marks["r_a"], np.float32),
                 bead=np.asarray(marks["bead"], np.int32), found=np.asarray(marks["found"], bool))
    res = dict(beads=np.array([b["X"] for b in gold]).reshape(-1, 3), bead_z=np.array([b["z"] for b in gold]),
               bead_r_half=np.array([b["r_half"] for b in gold]), bead_round=np.array([b["round"] for b in gold]),
               bead_views=np.array([b["views"] for b in gold], int), resid_a=resid, marks=marks,
               mask_radius_a=float(mask_r), apix_w=apix_w, diameter_a=float(diameter_a), profile=prof,
               n_candidates=[len(c["z"]) for c in cands], blobs=blobs + blobs2, rescued=rescued,
               second_pass=len(blobs2), rescue_ncc=np.asarray(rescue_ncc).reshape(-1, 6),
               cands=[dict(xy_a=c["xy_a"], z=c["z"]) for c in cands])
    if log is not None:
        log(f"{len(gold)} gold beads ({len(res['blobs']) - len(gold)} other 3D blobs left), {len(marks['t'])} marks "
            f"({rescued} in single tilts), mask radius {mask_r:.0f} Å")
    return res


# ------------------------------------------------------------------------------------------------ erasing
def noise_seed(tilt_uid: int, kind: str) -> int:
    """The fill's random seed for one tilt image: the same pixels for every reader of it, independent for its
    even / odd halves."""
    h = hashlib.sha256(f"{int(tilt_uid)}|{kind}".encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def erase(img, xy_a: np.ndarray, r_a: np.ndarray, apix: float, seed: int = 0, device=None):
    """img (ny, nx) with the disks (centres xy_a Å from the image centre, x = column; radii r_a Å) filled with noise of
    each disk's surroundings: a plane fitted to the ring between r and 2 r (other disks left out) plus Gaussian noise
    with the ring's radially averaged power spectrum. Returns the same type as img (numpy in, numpy out)."""
    as_np = not torch.is_tensor(img)
    if not len(xy_a):
        return img
    dev = device if device is not None else (img.device if torch.is_tensor(img) else torch.device("cpu"))
    x = torch.as_tensor(np.asarray(img) if as_np else img, device=dev)
    dtype = x.dtype
    x = x.float().clone()
    ny, nx = x.shape
    c = torch.as_tensor(np.asarray(xy_a, np.float64) / apix, dtype=torch.float32, device=dev)
    c = c + torch.tensor([nx // 2, ny // 2], dtype=torch.float32, device=dev)
    r = torch.as_tensor(np.asarray(r_a, np.float64) / apix, dtype=torch.float32, device=dev)
    rmax = float(r.max())
    S = int(2 ** math.ceil(math.log2(max(16, 4 * rmax + 4))))
    n = len(c)
    ci = torch.round(c).long()
    off = torch.arange(S, device=dev) - S // 2
    py = (ci[:, 1, None] + off[None, :])[:, :, None].expand(n, S, S)
    px = (ci[:, 0, None] + off[None, :])[:, None, :].expand(n, S, S)
    valid = (py >= 0) & (py < ny) & (px >= 0) & (px < nx)
    P = x[py.clamp(0, ny - 1), px.clamp(0, nx - 1)]                       # (n, S, S)
    gy, gx = py.float(), px.float()
    d_own = torch.sqrt((gx - c[:, 0, None, None]) ** 2 + (gy - c[:, 1, None, None]) ** 2)
    disk = (d_own <= r[:, None, None]) & valid
    # all disks in each patch (neighbours' too): never part of a ring - every (patch, disk) pair within reach at once
    cn, rn = c.cpu().numpy(), r.cpu().numpy()
    jj, kk = np.nonzero(np.abs(cn[:, None] - cn[None]).max(-1) < S / 2 + rn[None] + 1)
    hits = torch.zeros(n, S, S, device=dev)
    step = max(1, int(2 ** 24 // (S * S)))
    for a in range(0, len(jj), step):
        J = torch.as_tensor(jj[a:a + step], device=dev)
        K = torch.as_tensor(kk[a:a + step], device=dev)
        m = (gx[J] - c[K, 0, None, None]) ** 2 + (gy[J] - c[K, 1, None, None]) ** 2 <= r[K, None, None] ** 2
        hits.index_add_(0, J, m.float())
    anyd = hits > 0
    del hits
    ring = valid & ~anyd & (d_own <= 2 * r[:, None, None])
    w = ring.float()
    cnt = w.sum((1, 2))
    # plane a + b dx + c dy on the ring
    dx, dy = (gx - c[:, 0, None, None]) / S, (gy - c[:, 1, None, None]) / S
    F = torch.stack([torch.ones_like(dx), dx, dy], -1)                       # (n, S, S, 3)
    lhs = torch.einsum("nhwi,nhwj,nhw->nij", F, F, w) + 1e-6 * torch.eye(3, device=dev)
    rhs = torch.einsum("nhwi,nhw,nhw->ni", F, P, w)
    coef = torch.linalg.solve(lhs, rhs)
    plane = torch.einsum("nhwi,ni->nhw", F, coef)
    e = (P - plane) * w
    pw = torch.fft.rfft2(e).abs() ** 2 / cnt.clamp_min(1)[:, None, None]  # periodogram of the ring
    ky = torch.fft.fftfreq(S, device=dev)[:, None] * S
    kx = torch.fft.rfftfreq(S, device=dev)[None, :] * S
    kb = torch.sqrt(ky ** 2 + kx ** 2).round().long()
    nb = int(kb.max()) + 1
    idx = kb.flatten()
    num = torch.zeros(n, nb, device=dev).index_add_(1, idx, pw.reshape(n, -1))
    den = torch.bincount(idx, minlength=nb).float()
    ps = (num / den)[:, kb]                                               # (n, S, S//2+1) radially averaged
    gen = torch.Generator().manual_seed(int(seed) & ((1 << 63) - 1))
    g = torch.randn(n, S, S, generator=gen).to(dev)
    noise = torch.fft.irfft2(torch.fft.rfft2(g) * ps.sqrt(), s=(S, S))
    fill = plane + noise
    few = cnt < 50                                                        # no ring to speak of: the image's own level
    if few.any():
        fill[few] = float(x.mean())
    # write each disk's pixels; a pixel in two disks takes the first bead's fill (deterministic)
    sel = disk.reshape(-1)
    flat = (py.clamp(0, ny - 1) * nx + px.clamp(0, nx - 1)).reshape(-1)[sel]
    vals = fill.reshape(-1)[sel]
    bead = torch.arange(n, device=dev)[:, None, None].expand(n, S, S).reshape(-1)[sel]
    o = torch.argsort(flat * n + bead)
    flat, vals = flat[o], vals[o]
    first = torch.ones_like(flat, dtype=torch.bool)
    first[1:] = flat[1:] != flat[:-1]
    xf = x.reshape(-1)
    xf[flat[first]] = vals[first]
    out = xf.reshape(ny, nx).to(dtype)
    return out.cpu().numpy() if as_np else out


# ------------------------------------------------------------------------------------------------ jobs
_marks_cache: dict = {}
_marks_lock = threading.Lock()


def gold_check(img, apix_img: float, diameter_a: float, device=None) -> dict:
    """TomoAlign's gold check on one tilt (the one nearest 0 deg): bead_evidence plus whether it passes."""
    from .tomo_align import BEAD_MIN, BEAD_NCC, bead_evidence
    ev = bead_evidence(img, apix_img, diameter_a / 10.0, 8.0, device)
    return dict(ev, passes=bool(ev["n_strong"] >= BEAD_MIN and ev["ncc"] >= BEAD_NCC))


def _image_shape(project, src, i: int, row: int) -> tuple:
    shp = src.series[i].get("shape")
    if shp:
        return int(shp[0]), int(shp[1])
    import mrcfile
    with mrcfile.open(src.file(project, i, "micrograph", row), header_only=True, permissive=True) as m:
        return int(m.header.ny), int(m.header.nx)


def series_gold(project, job, src, i: int, mode: str, diameter_a: float = 100.0, depth_a: float = 4000.0,
                device=None, log=print) -> dict:
    """The gold beads of tilt series i of `src` (a TiltSeriesSet) for a job erasing them (mode auto / on): the gold
    check (auto: nothing more when it fails), detect_series on the raw micrographs, the marks written as the job's
    gold_<series>.npz (per mark tilt_uid, x_a, y_a, r_a, bead; the 3D beads; each tilt's micrograph path), and the
    series' record src.series[i]["gold"] = {mode, erase, beads, marks, single, mask_radius_a, diameter_a, file,
    check, why}. The record travels with the tilt series to every later job; read_tilt erases by it."""
    from .tomo_align import _mic_loader, mic_apix
    ser = src.series[i]
    t0 = time.time()
    rows, A, sh = src.geometry(i)
    tilt = np.asarray(src.tilts["tilt_deg"], np.float64)[rows]
    paths = [src.file(project, i, "micrograph", r) for r in rows]
    apix = mic_apix(project, src, i)
    loaders = [_mic_loader(p) for p in paths]
    chk = gold_check(loaders[int(np.argmin(np.abs(tilt)))], apix, diameter_a, device)
    rec = dict(mode=mode, erase=False, beads=0, marks=0, single=0, diameter_a=float(diameter_a), check=chk)
    if mode == "auto" and not chk["passes"]:
        rec["why"] = (f"no gold on the tilt nearest 0 deg ({chk['n_strong']} strong dark blobs, shapes agreeing "
                      f"{chk['ncc']:.2f})")
        ser["gold"] = rec
        log(f"{ser['name']}: {rec['why']} - nothing erased")
        return rec
    det = detect_series(loaders, apix, A, sh, tilt, _image_shape(project, src, i, rows[0]), diameter_a, depth_a,
                        device)
    mk = det["marks"]
    uid = np.asarray(src.tilts["tilt_uid"], np.int64)[rows]
    p = job.out(f"gold_{ser['name']}.npz")
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}.npz"
    np.savez(tmp, tilt_uid=uid[mk["t"]], x_a=mk["x_a"], y_a=mk["y_a"], r_a=mk["r_a"], bead=mk["bead"],
             beads=det["beads"].astype(np.float32), bead_z=det["bead_z"].astype(np.float32),
             tilt_uids=uid, micrograph=np.array([project.rel(x) for x in paths]))
    pathmap.replace(tmp, p)
    rec.update(erase=bool(len(mk["t"])), beads=int(len(det["beads"])), marks=int(len(mk["t"])),
               single=int(det["rescued"]), mask_radius_a=round(det["mask_radius_a"], 1), file=project.rel(p),
               seconds=round(time.time() - t0, 1))
    if not rec["erase"]:
        rec["why"] = "no gold beads found in 3D"
    ser["gold"] = rec
    log(f"{ser['name']}: " + (f"{rec['beads']} gold beads, {rec['marks']} disks of {rec['mask_radius_a']:g} Å to "
                              f"erase ({rec['single']} seen in single tilts), {rec['seconds']:g} s"
                              if rec["erase"] else "no gold beads found in 3D - nothing erased"))
    return rec


def series_marks(project, ser: dict) -> dict:
    """A series' gold marks by tilt_uid: {uid: (xy_a (n, 2), r_a (n,), micrograph path the marks were found on)};
    empty without a record that erases. Cached by file and modification time."""
    rec = ser.get("gold") or {}
    if not rec.get("erase") or not rec.get("file"):
        return {}
    p = project.abs(rec["file"])
    try:
        key = (p, os.path.getmtime(p))
    except OSError:
        return {}
    with _marks_lock:
        hit = _marks_cache.get(p)
        if hit is not None and hit[0] == key:
            return hit[1]
    z = np.load(p)
    tu, xy, r = z["tilt_uid"], np.c_[z["x_a"], z["y_a"]], z["r_a"]
    mic = dict(zip(z["tilt_uids"].tolist(), z["micrograph"].tolist()))
    out = {}
    for u in np.unique(tu):
        m = tu == u
        out[int(u)] = (xy[m].astype(np.float64), r[m].astype(np.float64), mic.get(int(u), ""))
    with _marks_lock:
        if len(_marks_cache) > 64:
            _marks_cache.clear()
        _marks_cache[p] = (key, out)
    return out


def tilt_marks(project, src, ts: int, row: int, ser: dict | None = None):
    """The gold marks to erase in one tilt (global row) of a tilt-series set: (xy_a, r_a) or None - none without a
    record (that of `ser`, default the set's own series), or when the tilt's micrograph is not the file the marks
    were found on."""
    m = series_marks(project, ser if ser is not None else src.series[ts])
    if not m:
        return None
    uid = int(np.asarray(src.tilts["tilt_uid"])[row])
    if uid not in m:
        return None
    xy, r, mic = m[uid]
    if mic and project.rel(src.file(project, ts, "micrograph", row)) != mic:
        return None
    return xy, r


def read_tilt(project, src, ts: int, kind: str, row: int, device=None, gold: bool = True) -> np.ndarray:
    """One tilt image (kind micrograph / even / odd; float32) with its gold beads erased when the series carries a
    record that says so (gold: False reads it raw). The noise is seeded by the tilt and kind (_seed), so every
    reader gets the same pixels and the even / odd images independent fills."""
    import mrcfile
    from .tomo_align import mic_apix
    with mrcfile.open(src.file(project, ts, kind, row), permissive=True) as m:
        img = np.asarray(m.data, np.float32)
    mk = tilt_marks(project, src, ts, row) if gold else None
    if mk is None:
        return img
    uid = int(np.asarray(src.tilts["tilt_uid"])[row])
    dev = device if device is not None else torch.device("cpu")
    out = erase(torch.as_tensor(img, device=dev), mk[0], mk[1], mic_apix(project, src, ts), seed=noise_seed(uid, kind),
                device=dev)
    return out.cpu().numpy()


def tilt_loader(project, src, ts: int, kind: str, row: int, device=None, gold: bool = True):
    """read_tilt as a callable (tomo_reconstruct.reconstruct reads its tilts one at a time)."""
    return lambda: read_tilt(project, src, ts, kind, row, device, gold)
