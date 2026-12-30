# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Tilt-series alignment (tomo_align.py), alignment against the reconstruction: back-projection of one tilt,
reprojection, the slab, projection matching, landmarks refined by reprojection."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "tomo_align")          # (this file's code runs in tomo_align's namespace: modparts.include)

import math

import numpy as np
import torch
import torch.nn.functional as Fn

from .tomo_align_images import _disk, _patches, _peak2d, match, soft_window
from .tomo_align_solve import gauge_difference


def backproject_one(image: torch.Tensor, apix: float, A: np.ndarray, shift_a, shape: tuple[int, int, int]) -> torch.Tensor:
    """tomo_reconstruct.backproject of one tilt, kept on the image's device (that one goes through host memory: on one of
    our series at 16 Å a 186 x 538 x 756 volume per tilt, most of a projection-matching pass's time)."""
    dev = image.device
    nz, ny, nx = shape
    h, w = image.shape
    a = torch.as_tensor(np.asarray(A, np.float32), device=dev)
    s = torch.as_tensor(np.asarray(shift_a, np.float32), device=dev)
    xs = (torch.arange(nx, device=dev, dtype=torch.float32) - nx // 2) * apix
    ys = (torch.arange(ny, device=dev, dtype=torch.float32) - ny // 2) * apix
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    u0 = (a[0, 0] * X + a[0, 1] * Y + s[0]) / apix + w // 2
    v0 = (a[1, 0] * X + a[1, 1] * Y + s[1]) / apix + h // 2
    out = torch.empty(shape, device=dev)
    im = image.to(torch.float32)[None, None]
    step = 32
    for z0 in range(0, nz, step):
        Z = (torch.arange(z0, min(nz, z0 + step), device=dev, dtype=torch.float32) - nz // 2) * apix
        u = u0[None] + (a[0, 2] / apix) * Z[:, None, None]
        v = v0[None] + (a[1, 2] / apix) * Z[:, None, None]
        g = torch.stack([2 * u / (w - 1) - 1, 2 * v / (h - 1) - 1], -1).reshape(1, -1, nx, 2)
        out[z0:z0 + len(Z)] = Fn.grid_sample(im, g, mode="bilinear", padding_mode="zeros",
                                              align_corners=True).reshape(len(Z), ny, nx)
        del u, v, g
    return out


def reproject(vol: torch.Tensor, apix: float, A: np.ndarray, shift_a, shape: tuple[int, int], z_weight=None) -> torch.Tensor:
    """Sum along the beam of a volume (nz, ny, nx; centre n // 2) through one tilt (A 3 x 3, shift Å): plane by plane
    an affine map onto the image (h, w). z_weight (nz,) weights the planes (the specimen's slab)."""
    dev = vol.device
    nz, ny, nx = vol.shape
    h, w = shape
    a = torch.as_tensor(np.asarray(A, np.float32), device=dev)
    s = torch.as_tensor(np.asarray(shift_a, np.float32), device=dev)
    Mi = torch.linalg.inv(a[:2, :2])
    vs = (torch.arange(h, device=dev, dtype=torch.float32) - h // 2) * apix - s[1]
    us = (torch.arange(w, device=dev, dtype=torch.float32) - w // 2) * apix - s[0]
    V, U = torch.meshgrid(vs, us, indexing="ij")
    X0 = Mi[0, 0] * U + Mi[0, 1] * V
    Y0 = Mi[1, 0] * U + Mi[1, 1] * V
    zs = (torch.arange(nz, device=dev, dtype=torch.float32) - nz // 2) * apix
    dz = Mi @ a[:2, 2]                                    # how the plane's image moves per Å of height
    out = torch.zeros((h, w), device=dev)
    step = 16
    for z0 in range(0, nz, step):
        z = zs[z0:z0 + step]
        gx = (X0[None] - dz[0] * z[:, None, None]) / apix + nx // 2
        gy = (Y0[None] - dz[1] * z[:, None, None]) / apix + ny // 2
        g = torch.stack([2 * gx / (nx - 1) - 1, 2 * gy / (ny - 1) - 1], -1)
        p = Fn.grid_sample(vol[z0:z0 + step, None], g, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
        if z_weight is not None:
            p = p * z_weight[z0:z0 + step, None, None]
        out += p.sum(0)
        del g, gx, gy, p
    return out / a[2, 2].abs().clamp_min(1e-3)            # a ray crosses each plane over apix / cos(tilt)


def slab_of(vol: torch.Tensor, apix: float, grow_a: float = 150.0) -> torch.Tensor:
    """Soft weights (nz,) on the planes holding the specimen: where the planes' variance stands above the background."""
    return slab_of_variance(vol.reshape(vol.shape[0], -1).var(1), apix, grow_a)


def slab_of_variance(v: torch.Tensor, apix: float, grow_a: float = 150.0) -> torch.Tensor:
    """slab_of from the planes' variance (nz,) alone (a tomogram built a few planes at a time)."""
    n = max(1, int(round(100.0 / apix)))
    v = Fn.avg_pool1d(v[None, None], 2 * n + 1, stride=1, padding=n)[0, 0]
    lo, hi = float(v.quantile(0.1)), float(v.max())
    keep = v > lo + 0.25 * (hi - lo)
    grow = max(1, int(round(grow_a / apix)))
    keep = Fn.max_pool1d(keep.float()[None, None], 2 * grow + 1, stride=1, padding=grow)[0, 0]
    return Fn.avg_pool1d(keep[None, None], 2 * n + 1, stride=1, padding=n)[0, 0]


def projection_match(images: list[torch.Tensor], apix: float, A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray,
                     thickness_a: float = 3000.0, n_iter: int = 3, lowpass_a: float = 0.0, max_step_a: float = 300.0,
                     update: bool = True, log=None, highpass_a: float = 400.0) -> tuple[np.ndarray, dict]:
    """Each tilt's shift against the reprojection of the tomogram made without it (no landmarks, so no free positions
    to fit noise): tilts from low to high angle, the volume kept up to date, n_iter passes. images: at apix, square.
    Returns the shifts and the mean held-out correlation of each pass (dict passes; cc, moved: the last pass per tilt).
    update False: the score only, shifts untouched."""
    from .tomo_reconstruct import TiltFilter, filter_tilt
    dev = images[0].device
    T = len(images)
    h, w = images[0].shape
    shifts = shifts.copy()
    shape = (max(8, int(thickness_a / apix / 2) * 2), h, w)
    z_rot = [math.degrees(math.atan2(A[t][1, 0], A[t][0, 0])) for t in range(T)]
    f = TiltFilter(thickness_a=thickness_a)
    lp = lowpass_a or 3 * apix
    fil = [filter_tilt(images[t], apix, apix, z_rot[t], f)[0] for t in range(T)]
    ky = torch.fft.fftfreq(h, d=apix, device=dev)[:, None]
    kx = torch.fft.rfftfreq(w, d=apix, device=dev)[None, :]
    k2 = (ky ** 2 + kx ** 2) * 2 * math.pi ** 2
    band = torch.exp(-k2 * (lp / 2) ** 2) * (1 - torch.exp(-k2 * highpass_a ** 2))
    win = soft_window(h, w, 0.1, dev)
    bp = lambda t: backproject_one(fil[t], apix, A[t], shifts[t], shape)
    target = [torch.fft.rfft2(images[t] * win) * band for t in range(T)]
    vol = torch.zeros(shape, device=dev)
    for t in range(T):
        vol += bp(t)
    order = np.argsort(np.abs(tilt_deg))
    lim = int(max_step_a / apix)
    hist = []
    for it in range(n_iter):
        w_z = slab_of(vol, apix)
        moved, cc = np.zeros(T), np.zeros(T)
        for t in order:
            t = int(t)
            b = bp(t)
            rest = vol - b
            r = reproject(rest, apix, A[t], shifts[t], (h, w), w_z)
            fr = torch.fft.rfft2(r * win) * band
            c = torch.fft.fftshift(torch.fft.irfft2(fr.conj() * target[t], s=(h, w)))
            nrm = (fr.abs().pow(2).sum().sqrt() * target[t].abs().pow(2).sum().sqrt()).clamp_min(1e-20) / (h * w) * 2
            part = c[h // 2 - lim:h // 2 + lim + 1, w // 2 - lim:w // 2 + lim + 1]
            dy, dx, v = _peak2d(part[None])
            d = np.array([float(dx[0]), float(dy[0])]) * apix
            moved[t], cc[t] = float(np.hypot(*d)), float(v[0] / nrm)
            if update:
                shifts[t] += d
                vol = rest + bp(t)
            del b, rest, r, fr, c
        hist.append(dict(moved_median=round(float(np.median(moved)), 2), moved_p90=round(float(np.percentile(moved, 90)), 2),
                         cc=round(float(np.mean(cc)), 4)))
        if log:
            log(f"[tomo align] projection matching at {apix:g} Å, pass {it + 1}: tilts moved {hist[-1]['moved_median']:.1f} Å "
                f"(90 % {hist[-1]['moved_p90']:.1f}), held-out correlation {hist[-1]['cc']:.3f}")
        if hist[-1]["moved_p90"] < 0.25 * apix or not update:
            break
    return shifts, dict(passes=hist, cc=cc, moved=moved)


REPROJ_APIX = 16.0                       # refine_by_reprojection: pixel (Å) of images and tomogram
REPROJ_PATCH = 48                        # ... patch (px) and its search radius (px)
REPROJ_SEARCH = 6


def refine_by_reprojection(images: list[torch.Tensor], apix: float, A: np.ndarray, shifts: np.ndarray,
                           tilt_deg: np.ndarray, thickness_a: float, rounds: int = 2, log=None,
                           highpass_a: float = 400.0) -> tuple[np.ndarray, dict]:
    """Each tilt's shift measured against the reprojection of the tomogram made without it, patch by patch: a grid
    of REPROJ_PATCH patches where the reprojection has content, each cross-correlated with the tilt image within
    REPROJ_SEARCH pixels, the tilt's correction the robust (Huber) mean of the patches' offsets. A reprojection holds
    the whole slab, so the content of every height moves as it should with the tilt - what a 2D patch tracked from
    tilt to tilt cannot do in a thick sample. images at apix (square). Returns the shifts and per round the median /
    90 % move and the patches' agreement (median distance of a patch's offset from the tilt's correction)."""
    from .tomo_reconstruct import TiltFilter, filter_tilt
    dev = images[0].device
    T = len(images)
    h, w = images[0].shape
    shifts = shifts.copy()
    shape = (max(8, int(thickness_a / apix / 2) * 2), h, w)
    z_rot = [math.degrees(math.atan2(A[t][1, 0], A[t][0, 0])) for t in range(T)]
    f = TiltFilter(thickness_a=thickness_a)
    fil = [filter_tilt(images[t], apix, apix, z_rot[t], f)[0] for t in range(T)]
    ky = torch.fft.fftfreq(h, d=apix, device=dev)[:, None]
    kx = torch.fft.rfftfreq(w, d=apix, device=dev)[None, :]
    k2 = (ky ** 2 + kx ** 2) * 2 * math.pi ** 2
    band = torch.exp(-k2 * (1.5 * apix) ** 2) * (1 - torch.exp(-k2 * highpass_a ** 2))
    bpf = lambda x: torch.fft.irfft2(torch.fft.rfft2(x) * band, s=(h, w))
    tgt = [bpf(images[t]) for t in range(T)]
    P, S = REPROJ_PATCH, REPROJ_SEARCH
    W = P + 2 * S
    m = W // 2 + 2
    ys = np.arange(m, h - m, P // 2)
    xs = np.arange(m, w - m, P // 2)
    cy, cx = np.meshgrid(ys, xs, indexing="ij")
    ctr = np.c_[(cx.ravel() - w // 2) * apix, (cy.ravel() - h // 2) * apix]       # Å from the image centre
    mask = _disk(P, 0.45 * P, dev)
    hist = []
    for rd in range(rounds):
        vol = torch.zeros(shape, device=dev)
        for t in range(T):
            vol += backproject_one(fil[t], apix, A[t], shifts[t], shape)
        w_z = slab_of(vol, apix)
        moved, spread = np.zeros(T), np.zeros(T)
        new = shifts.copy()
        for t in np.argsort(np.abs(tilt_deg)):
            t = int(t)
            rest = vol - backproject_one(fil[t], apix, A[t], shifts[t], shape)
            r = bpf(reproject(rest, apix, A[t], shifts[t], (h, w), w_z))
            del rest
            c = torch.as_tensor(ctr, device=dev, dtype=torch.float32)
            refs = _patches(r, c, P, apix)
            sd = refs.flatten(1).std(1)
            ok = (sd > 0.25 * sd.median()).cpu().numpy()
            if ok.sum() < 4:
                continue
            off, cc = match(refs[torch.as_tensor(ok, device=dev)], _patches(tgt[t], c[torch.as_tensor(ok, device=dev)], W,
                                                                             apix), mask)
            o = off.cpu().numpy() * apix
            cc = cc.cpu().numpy()
            good = (cc > 0.05) & (np.abs(o) < (S - 1) * apix).all(1)
            if good.sum() < 4:
                continue
            o = o[good]
            d = np.median(o, 0)
            for _ in range(5):                                   # Huber mean
                rr = np.linalg.norm(o - d, axis=1)
                sg = 1.4826 * np.median(rr) + 1e-6
                wt = np.minimum(1.0, 1.5 * sg / np.maximum(rr, 1e-9))
                d = (wt[:, None] * o).sum(0) / wt.sum()
            new[t] = shifts[t] + d
            moved[t], spread[t] = float(np.hypot(*d)), float(np.median(np.linalg.norm(o - d, axis=1)))
        del vol
        # the gauge: the reference tilt's shift stays (the volume is not moved as a whole)
        ref = int(np.argmin(np.abs(tilt_deg)))
        dd, _ = gauge_difference(A, new, shifts)
        new = new + np.einsum("tij,j->ti", A[:, :2], dd)
        shifts = new
        hist.append(dict(moved_median=round(float(np.median(moved)), 2), moved_p90=round(float(np.percentile(moved, 90)), 2),
                         patch_spread=round(float(np.median(spread)), 2)))
        if log:
            log(f"[tomo align] reprojection round {rd + 1} at {apix:g} Å: tilts moved {hist[-1]['moved_median']:.1f} Å "
                f"(90 % {hist[-1]['moved_p90']:.1f}), patches agree within {hist[-1]['patch_spread']:.1f} Å")
    return shifts, dict(rounds=hist)
