# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt-series alignment without external programs: cosine-stretched cross-correlation for the coarse shifts,
landmark tracking (gold fiducials, or texture patches when there are none) and a bundle adjustment of the landmarks'
3D positions, the per-tilt shifts and the tilt-axis angle.

Model (RELION 5, tomo_io): landmark P_m (Å, 3D) is seen in tilt t at u_mt = [Rz(psi) Ry(theta_t) P_m]_xy + s_t.
With the tilt angles fixed (nominal: a common offset of all tilt angles or an x tilt is a rotation of the volume,
not something landmarks can measure), u is linear in (P, s): the bundle adjustment is a weighted linear least
squares for P and s inside a 1D search for the tilt-axis angle psi, reweighted for robustness (Huber) with outlier
observations dropped. Gauge: the landmarks' mean height is the tomogram's centre, the shift of the tilt closest to
0 deg is zero. Then (refine_tilt_angles, ANGLE_SIGMA_DEG) each tilt's own tilt-axis angle and tilt angle about that
solution, with a Gaussian prior (a zero-mean tilt correction: the common part is a rotation of the volume): real
stages turn the image a little with the tilt (IMOD's solution for the RELION 5 tutorial: 85.03 .. 85.58 deg).

Steps (align_tilt_series):
  1. every tilt binned to apix (square pixels), band-passed
  2. coarse shifts: from the tilt nearest 0 deg outwards, each tilt stretched by cos(theta_near) / cos(theta)
     perpendicular to the tilt axis onto its neighbour and cross-correlated
  3. landmarks seeded on the 0-deg tilt (dark blobs of the fiducial size, refined against their mean; or high-variance
     patches), tracked outwards with predictions from the model fitted so far (each tilt's shift corrected by the
     median landmark offset first)
  4. bundle adjustment (psi, s_t, P_m), outliers dropped; landmarks re-measured at the model's predictions within a
     small window and adjusted again
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as Fn

from . import gpu
from .jobspec import params_of, settings_of
from .project import logged
from .tomo_io import rot, series_left_out, tilt_matrices
from .tomo_reconstruct import bin_image, taper


# --------------------------------------------------------------------------------------------- images
def prepare(img, apix: float, apix_out: float, device=None) -> torch.Tensor:
    """A tilt image at exactly apix_out Å per (square) pixel, centre at pixel (h//2, w//2) = the original's n // 2 (bin_image):
    Fourier-binned to about apix_out, then resampled (bilinear), mean 0, edges tapered."""
    dev = device or gpu.default()
    x = torch.as_tensor(np.asarray(img, np.float32) if not torch.is_tensor(img) else img, dtype=torch.float32, device=dev)
    ft, (py, px) = bin_image(x, apix, apix_out)
    ny, nx = ft.shape[0], 2 * (ft.shape[1] - 1)
    b = torch.fft.irfft2(ft, s=(ny, nx), norm="forward")
    H = int(round(x.shape[0] * apix / apix_out / 2)) * 2
    W = int(round(x.shape[1] * apix / apix_out / 2)) * 2
    ys = (torch.arange(H, device=dev, dtype=torch.float32) - H // 2) * apix_out / py + ny // 2
    xs = (torch.arange(W, device=dev, dtype=torch.float32) - W // 2) * apix_out / px + nx // 2
    gy, gx = torch.meshgrid(2 * ys / (ny - 1) - 1, 2 * xs / (nx - 1) - 1, indexing="ij")
    out = Fn.grid_sample(b[None, None], torch.stack([gx, gy], -1)[None], align_corners=True, padding_mode="border")[0, 0]
    return taper(out, 0.04)


def bandpass(img: torch.Tensor, apix: float, highpass_a: float, lowpass_a: float) -> torch.Tensor:
    """Gaussian band-pass, unit standard deviation: a Gaussian blur of sigma lowpass_a Å with the blur of sigma
    highpass_a removed (features between the two sizes)."""
    ny, nx = img.shape
    ky = torch.fft.fftfreq(ny, d=apix, device=img.device)[:, None]
    kx = torch.fft.rfftfreq(nx, d=apix, device=img.device)[None, :]
    k2 = (ky ** 2 + kx ** 2) * 2 * math.pi ** 2
    f = torch.exp(-k2 * lowpass_a ** 2) * (1 - torch.exp(-k2 * highpass_a ** 2))
    out = torch.fft.irfft2(torch.fft.rfft2(img) * f, s=(ny, nx))
    return out / out.std().clamp_min(1e-12)


def _sample(img: torch.Tensor, xy_a: torch.Tensor, apix: float) -> torch.Tensor:
    """Image values (bilinear) at positions xy_a (..., 2) Å from the image centre."""
    h, w = img.shape
    u = xy_a[..., 0] / apix + w // 2
    v = xy_a[..., 1] / apix + h // 2
    g = torch.stack([2 * u / (w - 1) - 1, 2 * v / (h - 1) - 1], -1)
    shp = g.shape[:-1]
    out = Fn.grid_sample(img[None, None], g.reshape(1, -1, 1, 2), align_corners=True, padding_mode="zeros")
    return out.reshape(shp)


def stretch_matrix(psi_deg: float, theta_from: float, theta_to: float) -> np.ndarray:
    """2x2 map of image positions (Å, about the image centre) of tilt `theta_from` onto tilt `theta_to` for points
    at height 0: Rz(psi) diag(cos theta_to / cos theta_from, 1) Rz(-psi)."""
    r = rot("z", psi_deg)[:2, :2]
    c = math.cos(math.radians(theta_to)) / max(1e-6, math.cos(math.radians(theta_from)))
    return r @ np.diag([c, 1.0]) @ r.T


def _peak2d(cc: torch.Tensor):
    """Sub-pixel peak (dy, dx) of fftshifted maps (n, h, w) relative to the centre, and the peak value."""
    n, h, w = cc.shape
    i = cc.reshape(n, -1).argmax(1)
    y, x = (i // w).clamp(1, h - 2), (i % w).clamp(1, w - 2)
    ar = torch.arange(n, device=cc.device)
    c0 = cc[ar, y, x]

    def para(m, p):
        d = m - 2 * c0 + p
        return torch.where(d.abs() > 1e-12, 0.5 * (m - p) / d, torch.zeros_like(d)).clamp(-1, 1)
    return y.float() + para(cc[ar, y - 1, x], cc[ar, y + 1, x]) - h // 2, \
        x.float() + para(cc[ar, y, x - 1], cc[ar, y, x + 1]) - w // 2, c0


def peak2d_quad(cc: torch.Tensor):
    """Sub-pixel peak (dy, dx) of fftshifted maps (n, h, w) relative to the centre, and the integer peak's value: the
    maximum of the 2D quadratic fitted (least squares) to the 3 x 3 around the integer maximum, its cross term
    included, so a peak whose axes are not the pixel axes is found where it is from whichever pixel is highest
    (_peak2d's parabola along the peak's row / column finds that row's / column's maximum). Clamped to +-1 px;
    where the fit is not a maximum (flat or saddle), _peak2d's value."""
    n, h, w = cc.shape
    i = cc.reshape(n, -1).argmax(1)
    y, x = (i // w).clamp(1, h - 2), (i % w).clamp(1, w - 2)
    ar = torch.arange(n, device=cc.device)
    o = torch.arange(-1, 2, device=cc.device)
    nb = gpu.exact(cc[ar[:, None, None], y[:, None, None] + o[None, :, None], x[:, None, None] + o[None, None, :]])
    gx = (nb[:, :, 2] - nb[:, :, 0]).sum(1) / 6
    gy = (nb[:, 2, :] - nb[:, 0, :]).sum(1) / 6
    hxx = (nb[:, :, 0] - 2 * nb[:, :, 1] + nb[:, :, 2]).sum(1) / 3
    hyy = (nb[:, 0, :] - 2 * nb[:, 1, :] + nb[:, 2, :]).sum(1) / 3
    hxy = (nb[:, 2, 2] - nb[:, 2, 0] - nb[:, 0, 2] + nb[:, 0, 0]) / 4
    det = hxx * hyy - hxy * hxy
    ok = (hxx < 0) & (det > 0)
    sd = torch.where(ok, det, torch.ones_like(det))
    sx = (-(hyy * gx - hxy * gy) / sd).clamp(-1, 1)
    sy = (-(hxx * gy - hxy * gx) / sd).clamp(-1, 1)
    py, px, c0 = _peak2d(cc)
    qy = gpu.back(gpu.exact(y) + sy - h // 2, py)          # (float64 on the host for MPS, back on py's device)
    qx = gpu.back(gpu.exact(x) + sx - w // 2, px)
    ok = ok.to(py.device)
    return torch.where(ok, qy, py), torch.where(ok, qx, px), c0


# --------------------------------------------------------------------------------------------- coarse
# Stages move: on FIB-milled lamellae (EMPIAR-11983 NAV_195) neighbouring tilts are 1,000 - 3,500 Å apart in the image
# (-21 -> -18 deg: (-2288, -1056) Å at masked NCC 0.43, closed by -18 -> -15 and -21 -> -15), and some tilts match
# nothing (+18: motion streaks, z <= 5.7). The chain of plain neighbour correlations within +-1500 Å picked wrong peaks
# there (the overlap of a far shift weighs less), every later tilt inherited them, the patch tracker's 160 Å search
# never found those tilts and fill_missing_tilts kept the wrong values (jumps of 200 - 480 Å). Now: masked NCC over the
# whole overlap (Padfield 2012), each tilt against COARSE_K tilts on either side in angle, placed from 0 deg outwards by
# the links that agree, then all agreeing links adjusted together; a tilt with no link is "unlinked" (does not follow).
COARSE_K = 4                             # each tilt correlated with this many next tilts in angle (skips bad ones)
COARSE_MIN_Z = 8.0                       # a link on its own: peak this many sd above the map's median (NAV_195 /
                                         # TS_045: noise peaks 4 - 7.5, links 8 - 36)
COARSE_WEAK_Z = 5.0                      # a weaker peak is a link when a triangle of links closes on it (TS_045's only
                                         # link across -21 / -18: -21 -> -15 at z 6 - 9, closed by -24 -> -21 -> -15)
COARSE_MIN_OVERLAP = 0.05                # shifts leaving less than this share of the field in common are not searched
                                         # (TS_045 -21 -> -15: 7.9 kÅ apart, the only link across, z 8.4)
COARSE_TOL_A = 80.0                      # links further than max(this, 10 px) from the agreed position are dropped
COARSE_TOL_FRAC = 0.04                   # ... plus this share of the shift for a triangle's closure (the stretch about the
                                         # image centre is off far from it: TS_045 -21 -> -15 -> -9 closes to 93 Å at 4.1 kÅ)
DARK_FRAC = 0.4                          # dark_mask: smoothed intensity below this x the median (milled edge, shadow)


def dark_mask(img: torch.Tensor, mean: float, apix: float, blur_a: float = 150.0) -> torch.Tensor:
    """Weights (h, w) 0 where a prepared image (mean removed: `mean` = the original mean) is dark - the lamella's milled
    edge or a shadow entering the field at high tilt, which otherwise rules the correlation -, 1 elsewhere, softened;
    all ones when the image has no positive mean (normalised input)."""
    if not mean > 0:
        return torch.ones_like(img)
    x = img + mean
    k = max(3, int(round(blur_a / apix)) | 1)
    m = Fn.avg_pool2d(x[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
    d = (m > DARK_FRAC * m.median()).float()
    return Fn.avg_pool2d(d[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]


def prepare_masked(img, apix: float, apix_out: float, device=None):
    """prepare() and dark_mask() of one tilt image (array, tensor or callable)."""
    img = img() if callable(img) else img
    mean = float(img.float().mean()) if torch.is_tensor(img) else float(np.mean(img, dtype=np.float64))
    x = prepare(img, apix, apix_out, device)
    return x, dark_mask(x, mean, apix_out)


def masked_ncc(a: torch.Tensor, ma: torch.Tensor, b: torch.Tensor, mb: torch.Tensor, min_overlap: float):
    """Normalised cross-correlation of b against a over their common masked area for every shift (Padfield 2012;
    zero-padded, so no wrap-around): maps (2h, 2w), fftshifted (shift 0 at the centre), of the NCC and of the overlap
    as a share of a's mask, both 0 where the overlap is below min_overlap. Peak at +t when b(x) = a(x - t)."""
    h, w = a.shape
    H, W = 2 * h, 2 * w
    F = lambda x: torch.fft.rfft2(x, s=(H, W))
    C = lambda A, B: torch.fft.fftshift(torch.fft.irfft2(A.conj() * B, s=(H, W)))
    fa, fma, fb, fmb = F(a * ma), F(ma), F(b * mb), F(mb)
    ov = C(fma, fmb)
    sa, sb = C(fma, fb), C(fa, fmb)
    o = ov.clamp_min(1.0)
    num = C(fa, fb) - sa * sb / o
    va = (C(F(a * a * ma), fmb) - sb * sb / o).clamp_min(1e-6)
    vb = (C(fma, F(b * b * mb)) - sa * sa / o).clamp_min(1e-6)
    r = num / (torch.sqrt(va) * torch.sqrt(vb))
    keep = ov >= min_overlap * float(ma.sum())
    return torch.where(keep, r, torch.zeros_like(r)), torch.where(keep, ov / float(ma.sum()), torch.zeros_like(ov))


def _pair_link(a, ma, b, mb, apix: float, min_overlap: float):
    """(tau (2,) Å, ncc, z) of b against a: the peak of masked_ncc x sqrt(overlap share) - an NCC over fewer pixels
    is noisier (its sd ~ 1 / sqrt(pixels)), so small overlaps would win by noise -, z over the searched part."""
    r, ov = masked_ncc(a, ma, b, mb, min_overlap)
    r = r * ov.clamp_min(0).sqrt()
    dy, dx, v = _peak2d(r[None])
    ok = r != 0
    vals = r[ok]
    if vals.numel() < 16:
        return np.zeros(2), 0.0, 0.0
    z = float((v[0] - vals.median()) / vals.std().clamp_min(1e-9))
    return np.array([float(dx[0]), float(dy[0])]) * apix, float(v[0]), z


def coarse_shifts(images: list[torch.Tensor], tilt_deg: np.ndarray, psi_deg: float, apix: float,
                  masks: list[torch.Tensor] | None = None, info: dict | None = None, k_next: int = COARSE_K,
                  min_z: float = COARSE_MIN_Z) -> np.ndarray:
    """Shifts (T, 2) Å of each tilt relative to the tilt nearest 0 deg, from links between tilts near in angle (the
    higher tilt stretched by cos(theta_i) / cos(theta_j) onto the lower one: points at height 0 coincide): masked NCC
    over the whole overlap, k_next tilts on either side. Placed from 0 deg outwards, each tilt where most of its links
    to tilts placed before it agree (weighted by their z), then every agreeing link adjusted together (least squares).
    A link: a peak of z >= min_z, or of z >= COARSE_WEAK_Z that a triangle of links closes on. A tilt with no link to
    the tilts placed before it is unlinked: its shift is its neighbour's, and info["unlinked"] lists it.
    info (optional dict) receives unlinked, anchor, links (i, j, z, residual Å, used, tau) and per-tilt best z."""
    T = len(images)
    tilt_deg = np.asarray(tilt_deg, np.float64)
    order = np.argsort(tilt_deg, kind="stable")
    i0 = int(order[np.argmin(np.abs(tilt_deg[order]))])
    pos = int(np.flatnonzero(order == i0)[0])
    h, w = images[0].shape
    dev = images[0].device
    masks = masks if masks is not None else [None] * T
    win = soft_window(h, w, 0.05, dev)
    ys = (torch.arange(h, device=dev, dtype=torch.float32) - h // 2) * apix
    xs = (torch.arange(w, device=dev, dtype=torch.float32) - w // 2) * apix
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    mk = [win if m is None else win * m for m in masks]
    links = {}                                         # (i, j): (M_ij, tau, ncc, z) with s_j = M_ij (s_i + tau)
    for k in range(T):
        i = int(order[k])
        for d in range(1, k_next + 1):
            if k + d >= T:
                break
            j = int(order[k + d])
            M = stretch_matrix(psi_deg, tilt_deg[i], tilt_deg[j])
            q = torch.stack([M[0, 0] * X + M[0, 1] * Y, M[1, 0] * X + M[1, 1] * Y], -1)
            b, mb = _sample(images[j], q, apix), _sample(mk[j], q, apix)
            tau, v, z = _pair_link(images[i], mk[i], b, mb, apix, COARSE_MIN_OVERLAP)
            links[(i, j)] = (M, tau, v, z)
    tol = max(COARSE_TOL_A, 10 * apix)

    def edge(a, b):
        """(M, c) of the link a -> b in either direction: s_b = M s_a + c."""
        if (a, b) in links:
            M, tau = links[(a, b)][:2]
            return M, M @ tau
        M, tau = links[(b, a)][:2]
        return np.linalg.inv(M), -tau
    weak = {e for e, v in links.items() if v[3] >= COARSE_WEAK_Z}
    rank = {int(t): k for k, t in enumerate(order)}
    ok = {e for e in weak if links[e][3] >= min_z}
    for (i, j) in weak - ok:                           # a weaker link a triangle of links closes on
        for t in range(T):
            if t in (i, j) or abs(rank[t] - rank[i]) > k_next or abs(rank[t] - rank[j]) > k_next:
                continue
            if (min(i, t, key=rank.get), max(i, t, key=rank.get)) not in weak or \
                    (min(t, j, key=rank.get), max(t, j, key=rank.get)) not in weak:
                continue
            M1, c1 = edge(i, t)
            M2, c2 = edge(t, j)
            _, c3 = edge(i, j)
            if np.linalg.norm(M2 @ c1 + c2 - c3) <= tol + COARSE_TOL_FRAC * np.linalg.norm(c3):
                ok.add((i, j))
                break
    best = np.zeros(T)
    for (i, j) in ok:
        z = links[(i, j)][3]
        best[i], best[j] = max(best[i], z), max(best[j], z)
    if best[i0] == 0 and best.any():                   # the tilt nearest 0 deg matches nothing: anchored on the next one
        good = np.flatnonzero(best > 0)
        i0 = int(good[np.argmin(np.abs(tilt_deg[good]) + 1e-6 * np.abs(good - i0))])
        pos = int(np.flatnonzero(order == i0)[0])

    def predict(i, j):
        """Position of j from placed i (either direction of the link)."""
        if (i, j) in links:
            M, tau, _, z = links[(i, j)]
            return M @ (s[i] + tau), z
        M, tau, _, z = links[(j, i)]
        return np.linalg.solve(M, s[i]) - tau, z

    s = np.zeros((T, 2))
    placed = np.zeros(T, bool)
    placed[i0] = True
    unlinked = []
    for side in (range(pos + 1, T), range(pos - 1, -1, -1)):
        for k in side:
            j = int(order[k])
            cand = []
            for d in range(1, k_next + 1):
                kk = k - d if k > pos else k + d          # tilts before it, toward 0 deg
                if not 0 <= kk < T:
                    continue
                i = int(order[kk])
                if placed[i] and ((i, j) in ok or (j, i) in ok):
                    cand.append(predict(i, j))
            if not cand:
                unlinked.append(j)
                continue
            P = np.array([c[0] for c in cand])
            Z = np.array([c[1] for c in cand])
            support = [(Z * (np.linalg.norm(P - P[a], axis=1) <= tol)).sum() for a in range(len(P))]
            a = int(np.argmax(support))
            agree = np.linalg.norm(P - P[a], axis=1) <= tol
            s[j] = (P[agree] * Z[agree, None]).sum(0) / Z[agree].sum()
            placed[j] = True
    # every link between placed tilts that agrees with the placement, adjusted together (s_i0 = 0)
    idx = {t: n for n, t in enumerate(np.flatnonzero(placed & (np.arange(T) != i0)))}
    rows, rhs, wts, used = [], [], [], []
    for (i, j), (M, tau, v, z) in links.items():
        if not (placed[i] and placed[j]) or (i, j) not in ok:
            continue
        e = s[j] - M @ (s[i] + tau)
        if np.linalg.norm(e) > tol:
            continue
        used.append((i, j))
        for c in range(2):
            row = np.zeros(2 * len(idx))
            if j in idx:
                row[2 * idx[j] + c] = 1.0
            if i in idx:
                row[2 * idx[i]:2 * idx[i] + 2] -= M[c]
            rows.append(row)
            rhs.append((M @ tau)[c])
            wts.append(min(z, 20.0))
    if idx and rows:
        A_ = np.array(rows) * np.sqrt(wts)[:, None]
        sol = np.linalg.lstsq(A_, np.array(rhs) * np.sqrt(wts), rcond=None)[0]
        for t, n in idx.items():
            if np.abs(A_[:, 2 * n:2 * n + 2]).sum() > 0:
                s[t] = sol[2 * n:2 * n + 2]
    for j in unlinked:                                 # the nearest placed tilt toward 0 deg (the old chain's start)
        k = int(np.flatnonzero(order == j)[0])
        step = -1 if k > pos else 1
        kk = k + step
        while 0 <= kk < T and not placed[order[kk]]:
            kk += step
        if 0 <= kk < T:
            s[j] = stretch_matrix(psi_deg, tilt_deg[order[kk]], tilt_deg[j]) @ s[order[kk]]
    if info is not None:
        info.update(unlinked=sorted(int(t) for t in unlinked), best_z=best, anchor=i0, shifts=s.copy(),
                    links=[(int(i), int(j), round(float(links[(i, j)][3]), 1),
                            round(float(np.linalg.norm(s[j] - links[(i, j)][0] @ (s[i] + links[(i, j)][1]))), 1),
                            (i, j) in ok, links[(i, j)][1].round(0).tolist()) for (i, j) in links])
    return s


def _coarse_note(cinfo: dict, tilt_deg: np.ndarray) -> str:
    u = cinfo.get("unlinked") or []
    return (f"; {len(u)} tilts match none of their neighbours (" + ", ".join(f"{tilt_deg[t]:+.0f}°" for t in u) + ")") \
        if u else ""


# --------------------------------------------------------------------------------------------- tilt axis from the images
# The nominal tilt axis (mdoc) belongs to the camera frame SerialEM displayed; movies saved as frames can be stored
# turned or mirrored against it (EMPIAR-10988's K2 TIFFs: the transpose of that frame turned 180 deg, so the axis
# sat at ~5 deg in the motion-corrected tilts, 79 deg from the mdoc's 84.7: no alignment can work from that start).
AXIS_APIX = 24.0                         # pixel (Å) of the axis search: content of 60 - 600 Å correlated
AXIS_TILTS = (15.0, 48.0)                # |tilt| range of the tilts compared with the one nearest 0 deg
AXIS_PAIRS = 8                           # at most this many of them
AXIS_STEP_DEG = 2.0                      # coarse grid over the half circle, then refined to ~0.1 deg
AXIS_CLEAR = 0.1                         # the nominal axis is replaced only when its score is this much (of the peak's
                                         # height above the median) below the found one's


def _ncc_peak(a: torch.Tensor, b: torch.Tensor) -> float:
    """Highest normalised cross-correlation of two equally sized, tapered, zero-mean images over all translations."""
    h, w = a.shape
    c = torch.fft.irfft2(torch.fft.rfft2(a).conj() * torch.fft.rfft2(b), s=(h, w))
    return float(c.max() / (torch.sqrt((a * a).sum()) * torch.sqrt((b * b).sum())).clamp_min(1e-20))


def axis_scores(images: list[torch.Tensor], tilt_deg: np.ndarray, apix: float, psi_deg) -> np.ndarray:
    """For each candidate tilt-axis angle: the mean peak correlation of the tilt nearest 0 deg with tilts at 15 - 48
    deg, each stretched by cos(theta) perpendicular to the candidate axis (points at height 0 then coincide, up to a
    translation). The right axis line maximises it; psi and psi + 180 stretch alike (they differ in the hand)."""
    tilt_deg = np.asarray(tilt_deg, np.float64)
    ref = int(np.argmin(np.abs(tilt_deg)))
    cand = np.flatnonzero((np.abs(tilt_deg - tilt_deg[ref]) >= AXIS_TILTS[0]) & (np.abs(tilt_deg) <= AXIS_TILTS[1]))
    if len(cand) > AXIS_PAIRS:                         # spread over both sides and the range
        want = np.r_[np.linspace(-AXIS_TILTS[1], -AXIS_TILTS[0], AXIS_PAIRS // 2), np.linspace(AXIS_TILTS[0], AXIS_TILTS[1],
                                                                                              AXIS_PAIRS // 2)]
        cand = np.unique([cand[np.argmin(np.abs(tilt_deg[cand] - x))] for x in want])
    if not len(cand):
        return np.full(len(np.atleast_1d(psi_deg)), np.nan)
    h, w = images[ref].shape
    dev = images[ref].device
    ys = (torch.arange(h, device=dev, dtype=torch.float32) - h // 2) * apix
    xs = (torch.arange(w, device=dev, dtype=torch.float32) - w // 2) * apix
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    win = soft_window(h, w, 0.2, dev)
    a = images[ref] * win
    a = (a - a.mean()) * win
    out = []
    for psi in np.atleast_1d(psi_deg):
        v = []
        for j in cand:
            M = stretch_matrix(float(psi), tilt_deg[ref], tilt_deg[j])
            q = torch.stack([M[0, 0] * X + M[0, 1] * Y, M[1, 0] * X + M[1, 1] * Y], -1)
            b = _sample(images[j], q, apix) * win
            v.append(_ncc_peak(a, (b - b.mean()) * win))
        out.append(float(np.mean(v)))
    return np.array(out)


def orient_axis(line_deg: float, tilt_deg: np.ndarray, psi_nominal: float, slopes: np.ndarray | None = None,
                hand: float = -1.0) -> tuple[float, str]:
    """Of the two tilt-axis angles of an axis line, psi and psi + 180 (the same stretch: they differ in the sign of the
    tilt, the hand), the one whose defocus gradient across the tilt axis grows with tan(tilt) as the hand says
    (slopes (T, 2): each tilt's defocus change per Å of image x / y; RELION: defocus = central + hand x depth, so the
    slope along Rz(psi) x rises with tan(tilt) for hand -1: tomo_preprocess.gradient_check), when its sign is clear;
    else the one nearer the nominal. Returns psi (deg, within 180 of the nominal) and how it was chosen."""
    tilt_deg = np.asarray(tilt_deg, np.float64)
    opts = [p - 360.0 * round((p - psi_nominal) / 360.0) for p in (line_deg, line_deg + 180.0)]
    near = min(opts, key=lambda p: abs(p - psi_nominal))
    if slopes is not None:
        sl = np.asarray(slopes, np.float64)
        ok = np.isfinite(sl).all(1) & (np.abs(tilt_deg) >= 10)
        if ok.sum() >= 4:
            a = math.radians(near)
            y = sl[ok, 0] * math.cos(a) + sl[ok, 1] * math.sin(a)         # along Rz(psi) x: across the axis
            x = np.tan(np.radians(tilt_deg[ok]))
            k = float((x * y).sum() / (x * x).sum())
            se = float(np.sqrt(((y - k * x) ** 2).sum() / max(1, ok.sum() - 1) / (x * x).sum()))
            if abs(k) > 3 * se:
                psi = near if (k > 0) == (hand < 0) else [p for p in opts if p != near][0]
                return psi, f"defocus gradient (slope {k:+.2f} +- {se:.2f} vs tan(tilt) at {near:.1f}, hand {hand:+g})"
    return near, "nearer the nominal"


def axis_to_use(axis: dict, psi_nominal: float, psi_range_deg: float) -> tuple[float, str] | None:
    """Whether the alignment starts from the axis the images show (find_tilt_axis' result) instead of the nominal one:
    (psi, why) or None. Another LINE, when it is further than psi_range_deg from the nominal and the nominal's line
    scores clearly worse (nominal_worse). The nominal's line with the other ORIENTATION (psi + 180: the sign of the
    tilt, the hand of the tomogram), when the defocus gradient decided it (orient_axis: slope clear at 3 standard
    errors) - both orientations score the same as lines, so nominal_worse never held for it and a nominal 180 deg off
    was kept (a z-mirrored tomogram), while TomoMotionCtf's check (tomo_axis.own_axis) turns it on the same
    evidence."""
    if not axis.get("found"):
        return None
    off = float(axis["off_nominal_deg"])
    if off > psi_range_deg and axis.get("nominal_worse"):
        return float(axis["psi"]), "its line scores clearly better"
    if str(axis.get("orientation", "")).startswith("defocus gradient") and abs(off - 180.0) <= psi_range_deg:
        turned = psi_nominal + (180.0 if float(axis["psi"]) > psi_nominal else -180.0)
        return float(turned), "the nominal's line, the other orientation by the defocus gradient"
    return None


def axis_image(img, apix_img: float, device=None) -> torch.Tensor:
    """A tilt image as the axis search compares it: at AXIS_APIX Å per pixel, band-passed to 600 - 60 Å (a few hundred
    pixels: TomoMotionCtf keeps one per tilt while it runs, so its axis check reads no tilt image again)."""
    sig = lambda a: 0.1874 * a                          # Gaussian sigma (Å) with half amplitude at a
    return bandpass(prepare(img, apix_img, AXIS_APIX, device or gpu.default()), AXIS_APIX, sig(600.0), sig(60.0))


def find_tilt_axis(images: list, apix_img: float, tilt_deg: np.ndarray, psi_nominal: float, device=None,
                   slopes: np.ndarray | None = None, hand: float = -1.0, log=None, prepared: bool = False) -> dict:
    """The tilt-axis angle from the images alone (axis_scores over the half circle, refined), oriented: of psi and
    psi + 180 the one whose defocus gradient across the tilts agrees with the hand (slopes (T, 2): each tilt's defocus
    change per Å of image x / y, from MotionCtf's defocus planes; used when its sign is clear), else the one nearer
    the nominal. Returns psi, the score there, at the nominal, the scores' spread and how the orientation was chosen.
    prepared: the images are axis_image's already (apix_img is then ignored)."""
    dev = device or gpu.default()
    tilt_deg = np.asarray(tilt_deg, np.float64)
    ims = [im if prepared else axis_image(im() if callable(im) else im, apix_img, dev) for im in images]
    grid = np.arange(0.0, 180.0, AXIS_STEP_DEG)
    sc = axis_scores(ims, tilt_deg, AXIS_APIX, grid)
    if not np.isfinite(sc).all():
        return dict(psi=float(psi_nominal), found=False, why="no tilts at 15 - 48 deg")
    k = int(np.argmax(sc))
    lo, hi = grid[k] - AXIS_STEP_DEG, grid[k] + AXIS_STEP_DEG       # golden section on the bracket
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = axis_scores(ims, tilt_deg, AXIS_APIX, [x1, x2])
    while hi - lo > 0.1:
        if f1 > f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = float(axis_scores(ims, tilt_deg, AXIS_APIX, [x1])[0])
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = float(axis_scores(ims, tilt_deg, AXIS_APIX, [x2])[0])
    line = (0.5 * (lo + hi)) % 180.0
    best = float(max(f1, f2))
    nom = float(axis_scores(ims, tilt_deg, AXIS_APIX, [psi_nominal % 180.0])[0])
    med = float(np.median(sc))
    mad = float(np.median(np.abs(sc - med))) * 1.4826 + 1e-9
    psi, how = orient_axis(line, tilt_deg, psi_nominal, slopes, hand)
    # the nominal is clearly worse when it loses a tenth of the peak's height above the median of all directions (the
    # score is flat near the peak: on simulated series within 1 deg it differs by < 1 % of that height)
    out = dict(psi=round(float(psi), 2), found=True, score=round(best, 4), score_nominal=round(nom, 4),
               score_median=round(med, 4), z=round((best - med) / mad, 1), orientation=how,
               off_nominal_deg=round(float(abs((psi - psi_nominal + 180) % 360 - 180)), 2),
               nominal_worse=bool(best - nom > AXIS_CLEAR * max(best - med, 1e-9)))
    if log:
        log(f"[tomo align] tilt axis from the images: {out['psi']:.2f} deg (score {best:.3f}, at the nominal "
            f"{psi_nominal:.2f}: {nom:.3f}, median {med:.3f}); orientation {how}")
    return out


# --------------------------------------------------------------------------------------------- landmarks
WIDE_SEARCH = (2, 4)                     # trackers: a tilt whose landmarks mostly miss within search_a is matched again in
                                         # windows this many times wider for its common offset (truth series at 1.8 kA:
                                         # the coarse shifts 160 - 240 A off at -57 / -60 deg, beyond the 160 A search,
                                         # those tilts kept 0 - 1 bead observations and the bundle drifted: 15.3 A rms
                                         # against truth, 2.1 A with every bead found there)


def _wide_offset(refs, image, ctr, p: int, S: int, apix: float, mask, min_ncc: float, need: int):
    """A tilt's common landmark offset (2,) Å from matches in windows WIDE_SEARCH times wider than the search: the
    median of those whose correlation passes min_ncc, once at least `need` do; None when no width gets there."""
    for f in WIDE_SEARCH:
        off, c = match(refs, _patches(image, ctr, p + 2 * f * S, apix), mask)
        off, c = off.cpu().numpy() * apix, c.cpu().numpy()
        g = c > min_ncc
        if g.sum() >= need:
            return np.median(off[g], axis=0)
    return None


def _patches(img: torch.Tensor, centres_a: torch.Tensor, size: int, apix: float, M: torch.Tensor | None = None):
    """Patches (n, size, size) around centres (n, 2) Å; M (2, 2) or (n, 2, 2) maps patch offsets (stretch)."""
    r = (torch.arange(size, device=img.device, dtype=torch.float32) - size // 2) * apix
    Y, X = torch.meshgrid(r, r, indexing="ij")
    off = torch.stack([X, Y], -1)                                        # (size, size, 2)
    if M is not None:
        off = torch.einsum("...ij,hwj->...hwi", M, off)
        if off.dim() == 3:
            off = off[None].expand(len(centres_a), -1, -1, -1)
    return _sample(img, centres_a[:, None, None, :] + off, apix)


def _disk(size: int, radius: float, dev) -> torch.Tensor:
    r = torch.arange(size, device=dev, dtype=torch.float32) - size // 2
    d = torch.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    return torch.clamp((radius - d) / 2.0 + 0.5, 0, 1)


def match(refs: torch.Tensor, windows: torch.Tensor, mask: torch.Tensor):
    """Normalised cross-correlation of reference patches (n, p, p) inside windows (n, W, W): the offset (n, 2) px
    (x, y) of the best match of each reference from the window centre and its correlation (n,)."""
    n, p, _ = refs.shape
    W = windows.shape[-1]
    rm = refs * mask
    rm = (rm - (rm.sum((1, 2), keepdim=True) / mask.sum()) * mask)
    rm = rm / rm.pow(2).sum((1, 2), keepdim=True).sqrt().clamp_min(1e-9)
    pad = lambda x: Fn.pad(x, (0, W - x.shape[-1], 0, W - x.shape[-2]))
    Fr = torch.fft.rfft2(pad(rm))
    Fm = torch.fft.rfft2(pad(mask[None].expand(n, -1, -1)))
    Fw, Fw2 = torch.fft.rfft2(windows), torch.fft.rfft2(windows ** 2)
    num = torch.fft.irfft2(Fr.conj() * Fw, s=(W, W))
    s1 = torch.fft.irfft2(Fm.conj() * Fw, s=(W, W))
    s2 = torch.fft.irfft2(Fm.conj() * Fw2, s=(W, W))
    var = (s2 - s1 * s1 / mask.sum()).clamp_min(1e-9)
    ncc = num / var.sqrt()
    valid = W - p + 1                                    # top-left offsets with the patch inside the window
    ncc = ncc[:, :valid, :valid]
    dy, dx, c = _peak2d(ncc)
    # the top-left offset (dy + valid//2, ...) -> the patch centre's offset from the window centre
    off_y = dy + valid // 2 + p // 2 - W // 2
    off_x = dx + valid // 2 + p // 2 - W // 2
    return torch.stack([off_x, off_y], -1), c


def seed_landmarks(img: torch.Tensor, apix: float, n: int, fiducial_a: float, patch: int, margin_a: float):
    """Landmark positions (n, 2) Å on a tilt: dark blobs of the fiducial diameter (fiducial_a > 0: a
    Laplacian-of-Gaussian at its radius, minima, at least 2 diameters apart) or the highest-variance patches."""
    h, w = img.shape
    if fiducial_a > 0:
        f = bandpass(img, apix, 0.75 * fiducial_a, 0.25 * fiducial_a)
        score = -f                                      # dark blobs
        sep = max(2, int(round(fiducial_a / apix)))     # one diameter apart
    else:
        f = bandpass(img, apix, patch * apix / 4, apix)
        kk = (patch // 2) | 1
        k = torch.ones(1, 1, kk, kk, device=img.device) / kk ** 2
        score = Fn.conv2d((f ** 2)[None, None], k, padding="same")[0, 0]
        sep = patch // 2
    mx = Fn.max_pool2d(score[None, None], 2 * sep + 1, stride=1, padding=sep)[0, 0]
    m = int(margin_a / apix)
    keep = (score == mx)
    keep[:m], keep[-m:], keep[:, :m], keep[:, -m:] = False, False, False, False
    ys, xs = torch.nonzero(keep, as_tuple=True)
    v = score[ys, xs]
    o = torch.argsort(v, descending=True)
    ys, xs, v = ys[o], xs[o], v[o]
    if fiducial_a > 0:                                 # beads stand out of the noise: robust z > 4 over all pixels
        inner = score[m:-m, m:-m] if m > 0 else score
        med = inner.median()
        mad = (inner - med).abs().median() * 1.4826 + 1e-9
        good = (v - med) / mad > 4
        if int(good.sum()) >= 5:
            ys, xs = ys[good], xs[good]
    ys, xs = ys[:n], xs[:n]
    return torch.stack([(xs.float() - w // 2) * apix, (ys.float() - h // 2) * apix], -1)


# --------------------------------------------------------------------------------------------- bundle adjustment
def bead_evidence(img, apix_img: float, fiducial_nm: float = 10.0, apix: float = 8.0, device=None) -> dict:
    """How bead-like the darkest blobs of a tilt (the one nearest 0 deg) are: blobs of the fiducial diameter found as
    seed_landmarks finds them; per blob its robust z (Laplacian-of-Gaussian score over all pixels) and the normalised
    correlation of its patch with the mean of the 20 strongest (gold: near-identical dark disks; texture: blobs of every
    shape). Returns n_strong (z > BEAD_Z), the median correlation of the strongest 20 and their median z."""
    dev = device or gpu.default()
    x = prepare(img() if callable(img) else img, apix_img, apix, dev)
    fid_a = fiducial_nm * 10.0
    p = max(8, int(round(2.5 * fid_a / apix / 2)) * 2)
    seeds = seed_landmarks(x, apix, 60, fid_a, p, (p / 2 + 2) * apix)
    if len(seeds) < 5:
        return dict(n_strong=0, ncc=0.0, z=0.0, blobs=int(len(seeds)))
    f = bandpass(x, apix, 0.75 * fid_a, 0.25 * fid_a)
    inner = f[p:-p, p:-p]
    med = inner.median()
    mad = (inner - med).abs().median() * 1.4826 + 1e-9
    ij = torch.round(seeds / apix + torch.tensor([x.shape[1] // 2, x.shape[0] // 2], device=dev)).long()
    z = ((med - f[ij[:, 1], ij[:, 0]]) / mad).cpu().numpy()
    top = np.argsort(-z)[:20]
    pt = _patches(bandpass(x, apix, 1.5 * fid_a, max(0.6 * apix, 0.1 * fid_a)), seeds[torch.as_tensor(top, device=dev)],
                  p, apix)
    mask = _disk(p, 0.45 * p, dev)
    v = (pt - (pt * mask).sum((1, 2), keepdim=True) / mask.sum()) * mask
    v = v / (v.pow(2).sum((1, 2), keepdim=True).sqrt() + 1e-9)
    tm = v.mean(0)
    tm = tm / (tm.norm() + 1e-9)
    ncc = (v * tm).sum((1, 2)).cpu().numpy()
    return dict(n_strong=int((z > BEAD_Z).sum()), ncc=round(float(np.median(ncc)), 3), z=round(float(np.median(z[top])), 2),
                blobs=int(len(seeds)))


BEAD_Z = 8.0                             # bead_evidence: a blob this far above the image's spread counts as strong
BEAD_MIN, BEAD_NCC = 6, 0.8              # gold: this many strong blobs whose shapes agree this well (RELION HIV TS_01:
                                         # 59 / 0.96; EMPIAR-10988 lamellae TS_026 / TS_027: 4 / 0.64, 1 / 0.64)


@dataclass
class Solution:
    psi: float                          # tilt-axis angle (deg)
    shifts: np.ndarray                  # (T, 2) Å
    points: np.ndarray                  # (M, 3) Å
    resid: np.ndarray                   # (n_obs,) Å residual distance of every observation used
    used: np.ndarray                    # (n_obs,) bool
    history: list = field(default_factory=list)
    dpsi: np.ndarray | None = None      # (T,) deg per-tilt tilt-axis angle on top of psi (refine_tilt_angles)
    dtheta: np.ndarray | None = None    # (T,) deg per-tilt tilt angle on top of the nominal one (zero mean)

    def matrices(self, tilt_deg: np.ndarray) -> np.ndarray:
        """Tilt matrices (T, 3, 3) of the solution."""
        T = len(tilt_deg)
        z = np.zeros(T)
        return tilt_matrices(z, np.asarray(tilt_deg) + (z if self.dtheta is None else self.dtheta),
                             self.psi + (z if self.dpsi is None else self.dpsi))


def _sum_at(idx: np.ndarray, X: np.ndarray, n: int) -> np.ndarray:
    """out[k] = sum of X[i] over i with idx[i] == k, (n,) + X.shape[1:] (np.add.at's sums, in the same order, by
    bincount per component: np.add.at was a quarter of a bundle adjustment's time)."""
    X = np.asarray(X, np.float64)
    flat = X.reshape(len(X), -1)
    out = np.stack([np.bincount(idx, weights=flat[:, c], minlength=n) for c in range(flat.shape[1])], -1)
    return out.reshape((n,) + X.shape[1:])


def solve_linear(A2: np.ndarray, obs: np.ndarray, w: np.ndarray, M: int, T: int, ridge: float = 1e-6):
    """Weighted least squares for points (M, 3) and shifts (T, 2) given projection rows A2 (T, 2, 3) and observations
    obs (n, 4) = (m, t, u_x, u_y), the points eliminated (Schur complement: a 3 x 3 block per landmark, then a 2T x 2T
    system for the shifts); a small ridge fixes the gauge (minimum norm). Returns P, s and each residual (Å)."""
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    u = obs[:, 2:4]
    J = A2[t]                                                            # (n, 2, 3) d u / d P
    wJ = w[:, None, None] * J
    Hpp = _sum_at(m, np.einsum("nai,naj->nij", wJ, J), M) + ridge * np.eye(3)
    gp = _sum_at(m, np.einsum("nai,na->ni", wJ, u), M)
    hs = np.bincount(t, weights=w, minlength=T) + ridge                  # Hss = hs I (2 x 2 per tilt)
    gs = _sum_at(t, w[:, None] * u, T)
    Hinv = np.linalg.inv(Hpp)                                            # (M, 3, 3), batched: no threading
    S = np.zeros((T, 2, T, 2))
    S[np.arange(T), :, np.arange(T), :] = hs[:, None, None] * np.eye(2)
    # S -= Hsp Hpp^-1 Hps = sum over landmarks k of E_k F_k^T, E_k / F_k (2T, 3) = the rows B = wJ Hpp^-1 / wJ of its
    # observations added at their tilts: one product for all landmarks (a loop over landmarks with a (n_k, n_k)
    # block each took 0.07 s per solve at 270 landmarks x 55 tilts, ~100 solves per bundle adjustment)
    B = np.einsum("nai,nij->naj", wJ, Hinv[m])                           # (n, 2, 3)
    li = m * T + t

    def at_tilts(X):                                                     # (n, 2, 3) -> (2T, 3M), rows (t, a), cols (m, i)
        E = np.stack([np.bincount(li, weights=X[:, a, i], minlength=M * T) for a in range(2) for i in range(3)], -1)
        return E.reshape(M, T, 2, 3).transpose(1, 2, 0, 3).reshape(2 * T, 3 * M)
    S -= (at_tilts(B) @ at_tilts(wJ).T).reshape(T, 2, T, 2)
    bg = np.einsum("naj,nj->na", B, gp[m])                               # (n, 2): B gp of each observation's landmark
    rhs = gs - _sum_at(t, bg, T)
    # torch on the CPU: numpy's multi-threaded solve of a system this small took 0.9 s instead of 0.1 ms on a busy
    # machine (thread oversubscription)
    sv = torch.linalg.solve(torch.as_tensor(S.reshape(2 * T, 2 * T)), torch.as_tensor(rhs.reshape(-1))).numpy()
    sv = sv.reshape(T, 2)
    gq = gp - _sum_at(m, np.einsum("nai,na->ni", wJ, sv[t]), M)
    P = np.einsum("mij,mj->mi", Hinv, gq)
    r = np.einsum("nij,nj->ni", J, P[m]) + sv[t] - u
    return P, sv, np.linalg.norm(r, axis=1)


def regauge(P: np.ndarray, s: np.ndarray, A2: np.ndarray, ref: int, has: np.ndarray):
    """Gauge: mean landmark height 0 and zero shift at tilt `ref` (moves the points by d and the shifts by -A2 d)."""
    d = np.zeros(3)
    d[2] = -P[has, 2].mean() if has.any() else 0.0
    s = s - np.einsum("tij,j->ti", A2, d)
    # x, y: choose d so that s[ref] = 0 with d_z fixed: A2[ref][:, :2] d_xy = s[ref]
    dxy = np.linalg.lstsq(A2[ref][:, :2], s[ref], rcond=None)[0]
    d2 = np.array([dxy[0], dxy[1], 0.0])
    return P + d + d2, s - np.einsum("tij,j->ti", A2, d2)


def _drot(axis: str, deg: np.ndarray) -> np.ndarray:
    """Derivatives (T, 3, 3) of rot(axis, deg) per radian."""
    a = np.radians(np.asarray(deg, np.float64))
    c, s, z = np.cos(a), np.sin(a), np.zeros_like(a)
    m = {"y": [[-s, z, c], [z, z, z], [-c, z, -s]], "z": [[-s, -c, z], [c, -s, z], [z, z, z]]}[axis]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def refine_tilt_angles(obs: np.ndarray, w: np.ndarray, tilt_deg: np.ndarray, psi: float, M: int,
                       sigma_deg: float = 0.25, min_landmarks: int = 6, n_iter: int = 10):
    """Per-tilt tilt-axis angle psi + dpsi_t and tilt angle theta_t + dtheta_t on top of a solved bundle (obs (n, 4)
    the observations used, w their weights): Gauss-Newton on each tilt's (dpsi, dtheta, shift) with the landmarks
    fixed, a Gaussian prior of sigma_deg on both angles (in units of the observations' own scatter), then the
    landmarks and shifts solved again, n_iter times. Tilts with fewer than min_landmarks observations keep the
    global angles. Gauge: dtheta has zero mean (a common tilt offset is a rotation of the volume), the mean of dpsi
    goes into psi. Returns psi, dpsi (T,), dtheta (T,) in deg, P, s."""
    T = len(tilt_deg)
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    u = obs[:, 2:4]
    n_t = np.bincount(t, minlength=T)
    free = n_t >= min_landmarks
    dpsi, dth = np.zeros(T), np.zeros(T)
    lam = 1.0 / math.radians(sigma_deg) ** 2
    A2 = tilt_matrices(np.zeros(T), tilt_deg, np.full(T, psi))[:, :2]
    P, s, _ = solve_linear(A2, obs, w, M, T)
    for _ in range(n_iter):
        th = tilt_deg + dth
        ps = psi + dpsi
        Rz, Ry = tilt_matrices(np.zeros(T), np.zeros(T), ps), tilt_matrices(np.zeros(T), th, np.zeros(T))
        A = Rz @ Ry
        r = np.einsum("nij,nj->ni", A[t, :2], P[m]) + s[t] - u                      # (n, 2)
        sig2 = float((w[:, None] * r * r).sum() / max(1e-9, 2 * w.sum()))
        dA_psi = _drot("z", ps) @ Ry                                                # d A / d angle (per radian)
        dA_th = Rz @ _drot("y", th)
        J = np.stack([np.einsum("nij,nj->ni", dA_psi[t, :2], P[m]), np.einsum("nij,nj->ni", dA_th[t, :2], P[m]),
                      np.broadcast_to([1.0, 0.0], r.shape), np.broadcast_to([0.0, 1.0], r.shape)], -1)   # (n, 2, 4)
        H = np.zeros((T, 4, 4))
        g = np.zeros((T, 4))
        np.add.at(H, t, np.einsum("n,nai,naj->nij", w / sig2, J, J))
        np.add.at(g, t, np.einsum("n,nai,na->ni", w / sig2, J, r))
        x = np.c_[np.radians(dpsi), np.radians(dth)]
        H[:, 0, 0] += lam
        H[:, 1, 1] += lam
        g[:, :2] += lam * x
        step = -np.linalg.solve(H + 1e-9 * np.eye(4), g[..., None])[..., 0]
        step[~free, :2] = 0.0
        dpsi = dpsi + np.degrees(step[:, 0])
        dth = dth + np.degrees(step[:, 1])
        dth -= dth[free].mean() if free.any() else 0.0
        dth[~free] = 0.0
        mp = dpsi[free].mean() if free.any() else 0.0
        psi, dpsi = psi + mp, dpsi - mp
        dpsi[~free] = 0.0
        A2 = tilt_matrices(np.zeros(T), tilt_deg + dth, psi + dpsi)[:, :2]
        P, s, _ = solve_linear(A2, obs, w, M, T)
    return psi, dpsi, dth, P, s


MIN_TILT_OBS = 3                         # a tilt with fewer landmarks than this says little: its shift fits them


def _robust_sigma(r: np.ndarray, t: np.ndarray, T: int) -> float:
    """The residuals' robust spread, without tilts of < MIN_TILT_OBS observations: a tilt's own shift fits a single
    observation exactly, those zeros pulled the median down, the real residuals then read as outliers and were dropped,
    which made more such tilts, down to "residual 0.00 Å" on 7 landmarks (one of our tilt series)."""
    n = np.bincount(t, minlength=T)[t]
    return 1.4826 * float(np.median(r[n >= MIN_TILT_OBS] if (n >= MIN_TILT_OBS).any() else r)) + 1e-6


def bundle_adjust(obs: np.ndarray, tilt_deg: np.ndarray, psi0: float, M: int, ref: int, psi_range: float = 4.0,
                  fit_psi: bool = True, n_irls: int = 6, outlier_sigma: float = 4.0, huber: float = 1.5,
                  angle_sigma_deg: float = 0.0) -> Solution:
    """psi (golden-section search within psi0 +- psi_range), shifts and points from observations obs (n, 4) =
    (landmark, tilt, u_x, u_y) Å; Huber reweighting, observations beyond outlier_sigma robust sigmas dropped.
    angle_sigma_deg > 0: then per-tilt angles about the solution (refine_tilt_angles, that prior)."""
    T = len(tilt_deg)
    zeros = np.zeros(T)
    used = np.ones(len(obs), bool)
    w = np.ones(len(obs))
    hist = []

    def cost(psi, w, used):
        A2 = tilt_matrices(zeros, tilt_deg, np.full(T, psi))[:, :2]
        P, s, r = solve_linear(A2, obs[used], w[used], M, T)
        return float((w[used] * r * r).sum() / w[used].sum()), (A2, P, s, r)

    psi = psi0
    for it in range(3):
        if fit_psi:
            lo, hi = psi - psi_range / (1 + 2 * it), psi + psi_range / (1 + 2 * it)
            g = (math.sqrt(5) - 1) / 2
            a, b = hi - g * (hi - lo), lo + g * (hi - lo)
            fa, fb = cost(a, w, used)[0], cost(b, w, used)[0]
            for _ in range(28):
                if fa < fb:
                    hi, b, fb = b, a, fa
                    a = hi - g * (hi - lo)
                    fa = cost(a, w, used)[0]
                else:
                    lo, a, fa = a, b, fb
                    b = lo + g * (hi - lo)
                    fb = cost(b, w, used)[0]
            psi = 0.5 * (lo + hi)
        for _ in range(n_irls):
            c, (A2, P, s, r) = cost(psi, w, used)
            sig = _robust_sigma(r, obs[used, 1].astype(int), T)
            w[used] = np.minimum(1.0, huber * sig / np.maximum(r, 1e-9))
        r_all = np.full(len(obs), np.inf)
        r_all[used] = r
        bad = used & (r_all > outlier_sigma * sig)
        hist.append(dict(psi=psi, rms=float(np.sqrt(np.mean(r ** 2))), mean=float(np.mean(r)), dropped=int(bad.sum())))
        if not bad.any() and it > 0:
            break
        used &= ~bad
    c, (A2, P, s, r) = cost(psi, w, used)
    dpsi = dth = None
    if angle_sigma_deg > 0:
        psi, dpsi, dth, P, s = refine_tilt_angles(obs[used], w[used], tilt_deg, psi, M, angle_sigma_deg)
        A2 = tilt_matrices(zeros, tilt_deg + dth, psi + dpsi)[:, :2]
    has = np.zeros(M, bool)
    has[np.unique(obs[used, 0].astype(int))] = True
    P, s = regauge(P, s, A2, ref, has)
    rr = np.full(len(obs), np.nan)
    pred = np.einsum("nij,nj->ni", A2[obs[:, 1].astype(int)], P[obs[:, 0].astype(int)]) + s[obs[:, 1].astype(int)]
    rr[:] = np.linalg.norm(pred - obs[:, 2:4], axis=1)
    if dpsi is not None:
        hist.append(dict(psi=psi, rms=float(np.sqrt(np.mean(rr[used] ** 2))), mean=float(np.mean(rr[used])),
                         dpsi_rms=float(np.sqrt(np.mean(dpsi ** 2))), dtheta_rms=float(np.sqrt(np.mean(dth ** 2)))))
    return Solution(psi, s, P, rr, used, hist, dpsi, dth)


# --------------------------------------------------------------------------------------------- tracking
# Per-tilt tilt-axis and tilt angles about the global solution (refine_tilt_angles), prior sigma in deg; 0: one tilt
# axis, nominal tilt angles. RELION 5 tutorial TS_01 / TS_03 (fiducials): held-out landmark residual 3.22 -> 2.63 /
# 3.25 -> 2.82 Å, the per-tilt axis follows IMOD's (corr 0.97 / 0.99), shifts vs IMOD unchanged (1.78 / 1.07 Å rms);
# the result hardly depends on sigma (0.1 - 1).
ANGLE_SIGMA_DEG = 0.25


@dataclass
class TomoAlignSettings:
    VERSION: ClassVar[int] = 4
    engine: str = "auto"                # alignment engine (tomo_engines): auto = gold (when beads are found), contours,
                                        # xcorr, grouped, features, sharpness, bundle and input (and progressive where no beads are
                                        # found: auto_progressive) run and refereed by the feature hold-out
                                        # (tomo_quality),
                                        # the best kept, every engine's scores in the summary; or one of gold, contours,
                                        # grouped, features, sharpness, bundle, reproject, projection, input (the input
                                        # series' own
                                        # alignment, e.g. TomoPolish's), progressive (projection matching against
                                        # reprojections of the nearby aligned tilts, Zheng et al. 2022; with gold beads
                                        # found the auto engines instead); classic = the single route of fiducial_nm /
                                        # patch_method
    auto_engines: tuple = ()            # engine auto: the engines run and compared (empty: gold, contours, xcorr,
                                        # grouped, features, sharpness - from the landmarks and from xcorr -, bundle and
                                        # input)
    bead_gate: bool = True              # progressive (as auto's candidate, listed in auto_engines or forced) never runs on
                                        # a series where the bead check (tomo_engines.beads_on_series: 2 of the 3 tilts
                                        # nearest 0 deg) finds gold; settings version 4, older jobs: off (progressive
                                        # then ran wherever asked, forced engine progressive switched to auto only after
                                        # a successful gold alignment)
    auto_progressive: bool = True       # engine auto with bead_gate on (tomo_engines: off, it never runs): a series
                                        # without gold beads (none found, or fiducial_nm 0) also
                                        # runs engine progressive as one more candidate of the referee (settings version
                                        # 4; older jobs: off). EMPIAR-10988 TS_027 (thick lamella, 617 ribosomes, bin 2):
                                        # chosen, 30.8 -> 23.1 A, band FSC 60-20 A 0.202 -> 0.501 (IMOD 22.3 A / 0.551);
                                        # TS_026: not chosen, unchanged (21.6 A / 0.388); a series the bead check finds gold
                                        # on never runs it (tomo_engines.beads_on_series)
    apix: float = 8.0                   # Å per pixel of the images the alignment works on (beads of 10 nm: 12 px)
    fiducial_nm: float = 10.0           # gold fiducial diameter (nm): the beads are tracked against their mean
                                        # image; 0: no fiducials, texture patches are tracked instead
    n_landmarks: int = 60               # landmarks seeded on the tilt nearest 0 deg (at most)
    patch_a: float = 0.0                # landmark patch size (Å); 0: 2.5 fiducial diameters, or 640 Å for patches
    search_a: float = 160.0             # search radius around the predicted position while tracking (Å)
    find_beads: bool = True             # fiducial_nm > 0: check the tilt nearest 0 deg for gold (bead_evidence); none:
                                        # aligned as without fiducials (EMPIAR-10988 lamellae tracked as "beads": 10 / 29
                                        # Å rms from IMOD's alignment, patches 3.5 Å on TS_026)
    patch_method: str = "landmarks"     # no fiducials: landmarks = texture patches tracked and adjusted (too few: projection
                                        # matching instead); projection = coarse shifts, then each tilt against the
                                        # reprojection of the others. Against an independent alignment (after the gauge):
                                        # patches (contours) 3.6 / 2.2 / 1.1 Å rms, projection 25 / 73 / 84 Å (EMPIAR-10988
                                        # TS_026 vs IMOD; RELION HIV TS_01 / TS_03 vs IMOD's fiducials, fiducial_nm 0).
                                        # Read by engine classic only (tomo_engines' candidates set their own)
    tracker: str = "contours"           # patches: contours = followed from tilt to tilt with a forward-backward check, seeded
                                        # again where they thin out, cut into pieces of contour_len tilts; seeded = seeded
                                        # once on the 0-deg tilt and followed to the ends. Read by engine classic (no
                                        # fiducials) and by _align_by_projection's fit_psi landmarks (engine projection,
                                        # auto's projection candidate); auto's classic candidate forces contours
    contour_len: int = 16               # contours: tilts per landmark piece (0: a followed patch is one landmark)
    contour_overlap: int = 4            # contours: tilts shared by consecutive pieces of a followed patch
    bead_seeds_nm: float = 10.0         # contours (patches without fiducial_nm): gold beads of this diameter found on the
                                        # tilt nearest 0 deg (bead_evidence) are followed too, each a whole landmark;
                                        # 0: patches only
    reproject_rounds: int = 0           # after the landmarks: rounds of each tilt's shift measured patch by patch against
                                        # the reprojection of the tomogram made without that tilt (refine_by_reprojection;
                                        # thick samples, where a 2D patch is no rigid point); 0: none. Read where tracker
                                        # is (auto's classic candidate forces 0)
    warp_grid: int = 0                  # local alignment: a smooth image warp per tilt (natural spline through n x n
                                        # control values, tomo_warp; used by TomoReconstruct and TomoExtract) solved with
                                        # the landmarks; -1: n = 2 or 3 when landmarks held out fit better with it,
                                        # else none; 0: none (default: no gain measured - EMPIAR-10988 TS_026 / TS_027
                                        # ribosome averages 0.395 / 0.409 rigid, 0.398 / 0.409 with 2 x 2, 0.395 / 0.390
                                        # with 3 x 3; HIV TS_01 / TS_03 vs IMOD 2.6 / 1.9 Å rigid, 2.8 / 1.7 Å 2 x 2);
                                        # 2, 3: that grid
    thickness_a: float = 3000.0         # projection: the volume reprojected (Å; only its specimen slab is used)
    specimen_thickness_a: float = 0.0   # engine progressive: the specimen's thickness (Å), the slab its references are
                                        # made in; 0: estimated from a 16 Å tomogram
    prog_control: str = "aretomo"       # engine progressive: settle = passes until the largest move is under half a
                                        # pixel, peaks searched within 200 Å; aretomo = the whole image searched, the
                                        # first pass kept, stop under 2 px, a pass that moved more than the last kept one
                                        # undone (Zheng et al. 2022; tomo_engines.PROG_AT_STOP_PX). EMPIAR-11983 neutral
                                        # split, 47 lamellae: better than settle on 31 / 34 of 47 series (mean / noise
                                        # fill, p 0.002 / 8e-5); with prog_reslab level with AreTomo2, not better (22 -
                                        # 28 of 48, p 0.5 / 0.9); EMPIAR-10988 TS_026 settle 80.9 A, aretomo + reslab
                                        # 28.1 A (IMOD 28.1). Default aretomo since settings version 4 (older: settle)
    prog_reslab: bool = True            # engine progressive: the slab's centre and thickness (unless
                                        # specimen_thickness_a) measured again after the first pass (with prog_control
                                        # aretomo: noise fill 34 of 47 better than settle, p 7e-5); on since settings
                                        # version 4 (older jobs: off)
    landmark_angles: bool = False       # projection: also each tilt's tilt-axis and tilt angle from the landmarks
                                        # tracked from the matched shifts (refine_tilt_angles, as with fiducials)
    fit_psi: bool = True                # solve the tilt-axis angle (else the nominal one is kept)
    axis_search: bool = True            # also look for the tilt axis in the images over the half circle (find_tilt_axis):
                                        # used instead of the nominal one when that is further off than psi_range_deg
                                        # (movies stored turned / mirrored against the mdoc's camera frame)
    psi_range_deg: float = 5.0          # searched around the nominal tilt-axis angle
    axis_consensus: bool = False        # the tilt axis is the microscope's, one for a session's series: the series
                                        # whose own axis stayed at the nominal (too few landmarks) or lies more than
                                        # AXIS_CONSENSUS_DEG from the median of the fitted ones are aligned again from
                                        # that median (axis refined within AXIS_CONSENSUS_RANGE only)
    min_ncc: float = 0.25               # weaker matches are not observations
    min_ncc_retry: float = 0.0          # > 0: patch tracking that leaves too few landmarks is tried once more with
                                        # matches down to this ncc (the forward-backward check still applies) before
                                        # projection matching. EMPIAR-11983 TS_056: matches' ncc median 0.15, 90 %
                                        # 0.22, so 0.25 kept 2 pieces; 0.15 kept 203 and fitted the axis 85.11 deg
                                        # (AreTomo2 85.12) where projection matching left the nominal 84.40
    retrack: bool = False               # tilts whose beads / patches the trackers lose because the coarse shift is off
                                        # by more than search_a are tracked again in wider windows (GOLD_WIDE,
                                        # WIDE_SEARCH),
                                        # and engine auto keeps a gold alignment whose beads are seen on every tilt
                                        # (tomo_engines.GOLD_FIRST). Truth series (records/benchmarks/
                                        # tomo-ctf-align.md): SIM_01 4.7 -> 2.1 A median with all 41 tilts kept,
                                        # held-out SIM_45 6.4 -> 2.1 (IMOD 4.4). Off by default: the
                                        # benchmark's downstream arms were not run
    min_fraction: float = 0.5           # landmarks seen in fewer of the tilts are dropped
    exclude: tuple = ()                 # tilts left out, as "TS_01:39" (series:ZValue) or a ZValue for every series
    max_tilt_deg: float = 0.0           # tilts beyond this angle left out (0: none)
    exclude_series: tuple = ()          # whole tilt series left out, by name or pattern (TS_046, NAV_*): shown and
                                        # passed on as not aligned, like a series no engine can align
    reject_tilts: str = "auto"          # auto: tilts that do not follow the series are left out and the series aligned
                                        # again without them, until none is left (at most REJECT_ROUNDS): a tilt that
                                        # matches none of its neighbours in the coarse correlation, covers less than
                                        # reject_coverage of the field of the tilt nearest 0 deg (the stage moved the area
                                        # out of view), or stands further than reject_jump_a out of line with its
                                        # neighbours after alignment; off: every tilt kept (only warned about)
    reject_jump_a: float = 150.0        # a tilt further out of line with its neighbours (tilt_jumps, Å) is left out:
                                        # good series reach 85 Å at most (RELION HIV TS_01 +54, IMOD's own alignment)
    reject_coverage: float = 0.5        # a tilt seeing less than this share of the area the tilt nearest 0 deg shows is
                                        # left out, at the coarse shifts or at the aligned ones (EMPIAR-11983 NAV_195's
                                        # +24 .. +57: 5 - 6 kÅ along the lamella edge, 0 - 21 %)
    reject_max_share: float = 0.5       # more tilts than this share to leave out: the series is not aligned (left out of
                                        # the later jobs, as a series no engine can align)
    gpus: str = "auto"                  # "auto": one free GPU; "any:n" / "all" / "0,2": the tilt series shared among
                                        # them, one at a time on each (multigpu.map_devices; the same alignments)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        """Version 1 (before engines): a job's stored parameters keep the single route its fiducial_nm /
        patch_method chose; version 2 (before reject_tilts): every tilt kept; version 3: auto without progressive,
        progressive with prog_control settle and prog_reslab off; partial values (presets, workflow rows
        written without a version) take the new default."""
        p = dict(params)
        if from_version < 2 and "tilts" in p:
            p.setdefault("engine", "classic")
        if from_version < 3 and "tilts" in p:     # a job made before tilts were left out automatically keeps all of them
            p.setdefault("reject_tilts", "off")
        if from_version < 4 and "tilts" in p:     # before progressive was a candidate of auto and ran AreTomo's control
            p.setdefault("auto_progressive", False)
            p.setdefault("bead_gate", False)
            p.setdefault("prog_control", "settle")
            p.setdefault("prog_reslab", False)
        return p


def track(images: list[torch.Tensor], tilt_deg: np.ndarray, psi: float, shifts: np.ndarray, apix: float,
          s: TomoAlignSettings, log=None):
    """Seed and track landmarks: observations (n, 5) = (landmark, tilt, u_x, u_y, ncc), the corrected shifts and the
    number of landmarks."""
    dev = images[0].device
    T = len(images)
    order = np.argsort(tilt_deg)
    ref = int(order[np.argmin(np.abs(tilt_deg[order]))])
    pos = int(np.flatnonzero(order == ref)[0])
    fid_a = s.fiducial_nm * 10.0
    patch_a = s.patch_a or (2.5 * fid_a if fid_a > 0 else 640.0)
    p = max(8, int(round(patch_a / apix / 2)) * 2)
    S = max(2, int(round(s.search_a / apix)))
    W = p + 2 * S
    mask = _disk(p, 0.45 * p, dev)
    h, w = images[0].shape
    margin = (p / 2 + 2) * apix
    seeds = seed_landmarks(images[ref], apix, s.n_landmarks, fid_a, p, margin + S * apix)
    M = len(seeds)
    if M < 3:
        raise ValueError(f"only {M} landmarks found on the 0-degree tilt")
    shifts = shifts.copy()
    # references: fiducial mode - the mean bead (refined twice); patch mode - each landmark's own patch
    refs0 = _patches(images[ref], seeds, p, apix)
    if fid_a > 0:
        for _ in range(2):
            tmpl = refs0.mean(0, keepdim=True).expand(M, -1, -1)
            off, c = match(tmpl, _patches(images[ref], seeds, W, apix), mask)
            seeds = seeds + off * apix
            refs0 = _patches(images[ref], seeds, p, apix)
        tmpl = refs0.mean(0)
    A2 = tilt_matrices(np.zeros(T), tilt_deg, np.full(T, psi))[:, :2]
    # landmark 3D positions: from the seed (height 0) at the reference tilt
    P = np.zeros((M, 3))
    P[:, :2] = np.linalg.solve(A2[ref][:, :2], (seeds.cpu().numpy() - shifts[ref]).T).T
    obs = [np.c_[np.arange(M), np.full(M, ref), seeds.cpu().numpy(), np.ones(M)]]
    last = {m: (ref, seeds[m]) for m in range(M)}         # each landmark's latest observation (tilt, position)
    seen = {m: [(ref, seeds.cpu().numpy()[m])] for m in range(M)}

    def refit(m):
        """Landmark m's 3D position from its observations (weak prior on height 0)."""
        rows, ys = [], []
        for t, u in seen[m]:
            rows.append(A2[t])
            ys.append(u - shifts[t])
        D = np.concatenate(rows + [np.array([[0, 0, 1e-3]])])
        y = np.concatenate(ys + [np.zeros(1)])
        P[m] = np.linalg.lstsq(D, y, rcond=None)[0]

    coarse = shifts.copy()
    for side in (range(pos + 1, T), range(pos - 1, -1, -1)):
        prev = ref
        # each side starts from the reference tilt: in patch mode a landmark's reference is its latest observation, and
        # after the first side that is the far end of the series (+40 deg vs -2 deg on the patch: 0 matches on real data)
        last = {m: (ref, seeds[m]) for m in range(M)}
        for k in side:
            t = int(order[k])
            # the coarse shifts are a chain: the correction found for the previous tilt carries over
            shifts[t] = coarse[t] + (shifts[prev] - coarse[prev])
            prev = t
            pred = np.einsum("ij,mj->mi", A2[t], P) + shifts[t]
            inside = (np.abs(pred[:, 0]) < w // 2 * apix - margin - S * apix) & \
                     (np.abs(pred[:, 1]) < h // 2 * apix - margin - S * apix)
            idx = np.flatnonzero(inside)
            if len(idx) == 0:
                continue
            if fid_a > 0:
                refs = tmpl[None].expand(len(idx), -1, -1)
            else:                                      # each landmark's patch in its latest tilt, stretched to t
                refs = []
                for m in idx:
                    tl, ul = last[m]
                    Mx = torch.as_tensor(stretch_matrix(psi, tilt_deg[t], tilt_deg[tl]), device=dev, dtype=torch.float32)
                    refs.append(_patches(images[tl], ul[None], p, apix, Mx)[0])
                refs = torch.stack(refs)
            ctr = torch.as_tensor(pred[idx], device=dev, dtype=torch.float32)
            off, c = match(refs, _patches(images[t], ctr, W, apix), mask)
            off, c = off.cpu().numpy() * apix, c.cpu().numpy()
            good = c > s.min_ncc
            if good.sum() >= 3:                        # the tilt's shift: the median landmark offset
                d = np.median(off[good], axis=0)
                shifts[t] += d
                off = off - d
            ok = good & (np.linalg.norm(off, axis=1) < 0.6 * S * apix)
            for j, m in enumerate(idx):
                if ok[j]:
                    u = np.einsum("ij,j->i", A2[t], P[m]) + shifts[t] + off[j]
                    obs.append(np.array([[m, t, u[0], u[1], c[j]]]))
                    seen[m].append((t, u))
                    last[m] = (t, torch.as_tensor(u, device=dev, dtype=torch.float32))
                    refit(m)
    obs = np.concatenate(obs)
    if log:
        log(f"[tomo align] {M} landmarks, {len(obs)} observations on {T} tilts (patch {p} px, search {S} px)")
    return obs, shifts, M, dict(patch=p, search=S, template=(tmpl.cpu().numpy() if fid_a > 0 else None), ref=ref)


# --------------------------------------------------------------------------------------------- contour tracking
# Texture patches without gold (tracker "contours"): what failed with patches seeded once on the 0-deg tilt and followed
# to the ends (tracker "seeded"; EMPIAR-10988 TS_027, diagnosed with scripts/tomo_align_diag.py): the highest-variance
# patches are lamella edges and contamination blobs (an edge lets the match slide along it), a landmark lost once is
# never replaced (26 of 60 left at -50 deg), and a patch of a thick lamella is not one rigid 3D point over 100 deg: its
# content lies at several heights, so its projection changes with the tilt (the tracked positions disagreed with IMOD's
# alignment by 4 - 41 Å per tilt, systematically, and measuring them again against the 0-deg patch found nothing at all).
# Instead (the idea of IMOD's patch tracking: short contours between neighbouring views): patches on a grid, scored by
# the structure tensor's smaller eigenvalue (texture in two directions, not an edge), each followed from tilt to tilt
# with its neighbouring tilt as the reference, kept only when matching back from the new position returns to the old
# one (forward-backward check), new patches seeded where the followed ones thinned out, and every followed track cut into
# pieces of contour_len tilts overlapping by contour_overlap (IMOD's patch tracking: 16 and 4), each piece its own 3D
# point in the adjustment.
MIN_CONTOUR = 5                          # pieces with fewer observations are left out
BACK_TOL_PX = 1.5                        # forward-backward check: matching back lands within this many pixels
RESEED_BELOW = 0.75                      # seed again where fewer than this share of the target is still followed
MAX_MISSES = 2                           # tilts in a row a patch may fail to match before it is given up
SEED_MAX_Z = 0.0                         # > 0: no seeds where the band-passed image's local power stands this many
                                         # robust sd above its median (contamination, lamella edges); 0: off


def corner_score(img: torch.Tensor, patch: int) -> torch.Tensor:
    """Smaller eigenvalue of the structure tensor averaged over half a patch (Shi & Tomasi): high where the image
    varies in two directions, low on edges (along which a match slides) and in flat areas."""
    gy, gx = torch.gradient(img)
    k = max(3, (patch // 2) | 1)
    pool = lambda x: Fn.avg_pool2d(x[None, None], k, stride=1, padding=k // 2, count_include_pad=False)[0, 0]
    jxx, jyy, jxy = pool(gx * gx), pool(gy * gy), pool(gx * gy)
    return (jxx + jyy) / 2 - torch.sqrt(((jxx - jyy) / 2) ** 2 + jxy ** 2)


def seed_cells(score: torch.Tensor, apix: float, cell: int, margin_px: int, taken_a: np.ndarray | None = None,
               floor: float = 0.25) -> np.ndarray:
    """One seed per grid cell (cell px wide) inside the margin: the cell's highest score, unless a followed patch
    (taken_a (n, 2) Å) lies in the cell or the cell's best is below floor x the median of the cells' bests (featureless
    areas: empty ice, carbon). Positions (k, 2) Å from the image centre."""
    h, w = score.shape
    ny, nx = (h - 2 * margin_px) // cell, (w - 2 * margin_px) // cell
    if ny < 1 or nx < 1:
        return np.zeros((0, 2))
    y0 = (h - ny * cell) // 2
    x0 = (w - nx * cell) // 2
    blk = score[y0:y0 + ny * cell, x0:x0 + nx * cell].reshape(ny, cell, nx, cell).permute(0, 2, 1, 3).reshape(ny, nx, -1)
    v, i = blk.max(-1)
    v, i = v.cpu().numpy(), i.cpu().numpy()
    keep = v > floor * np.median(v)
    if taken_a is not None and len(taken_a):
        cx = np.floor((taken_a[:, 0] / apix + w // 2 - x0) / cell).astype(int)
        cy = np.floor((taken_a[:, 1] / apix + h // 2 - y0) / cell).astype(int)
        ok = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
        keep[cy[ok], cx[ok]] = False
    gy, gx = np.nonzero(keep)
    ii = i[gy, gx]
    py = y0 + gy * cell + ii // cell
    px = x0 + gx * cell + ii % cell
    return np.c_[(px - w // 2) * apix, (py - h // 2) * apix].astype(np.float64)


def _grid_cell(h: int, w: int, margin_px: int, target: int) -> int:
    """Cell size (px) giving about 1.5 x target cells inside the margin."""
    area = max(1, (h - 2 * margin_px) * (w - 2 * margin_px))
    return max(4, int(math.sqrt(area / (1.5 * max(1, target)))))


def track_contours(images: list[torch.Tensor], tilt_deg: np.ndarray, psi: float, shifts: np.ndarray, apix: float,
                   s: TomoAlignSettings, log=None, rigid_seeds: np.ndarray | None = None):
    """Texture patches followed from each tilt to the next one outwards (see corner_score's section). rigid_seeds (k, 2)
    Å: patches on the tilt nearest 0 deg (gold beads) followed like the others but kept whole, one landmark each: a
    bead is a rigid point, and long tracks tie the series together. Observations (n, 5) =
    (piece, tilt, u_x, u_y, ncc), the corrected shifts, the number of pieces and info (patch, search, ref, tracks)."""
    dev = images[0].device
    T = len(images)
    order = np.argsort(tilt_deg)
    ref = int(order[np.argmin(np.abs(tilt_deg[order]))])
    pos = int(np.flatnonzero(order == ref)[0])
    patch_a = s.patch_a or 640.0
    p = max(8, int(round(patch_a / apix / 2)) * 2)
    S = max(2, int(round(s.search_a / apix)))
    W = p + 2 * S
    Sb = max(2, int(math.ceil(2 * BACK_TOL_PX)))
    Wb = p + 2 * Sb
    mask = _disk(p, 0.45 * p, dev)
    h, w = images[0].shape
    margin_px = int(p / 2 + S + 2)
    lim = np.array([w // 2, h // 2]) * apix - (p / 2 + S + 2) * apix
    target = max(8, int(s.n_landmarks))
    cell = _grid_cell(h, w, margin_px, target)
    scores = {}

    def score_of(t):
        if t not in scores:
            sc = corner_score(images[t], p)
            if SEED_MAX_Z > 0:
                k = max(3, (p // 2) | 1)
                e = Fn.avg_pool2d((images[t] ** 2)[None, None], k, stride=1, padding=k // 2, count_include_pad=False)[0, 0]
                med = e.median()
                z = (e - med) / ((e - med).abs().median() * 1.4826 + 1e-12)
                sc = torch.where(z > SEED_MAX_Z, torch.zeros_like(sc), sc)
            scores[t] = sc
        return scores[t]
    A2 = tilt_matrices(np.zeros(T), tilt_deg, np.full(T, psi))[:, :2]
    shifts = shifts.copy()
    coarse = shifts.copy()
    tracks: list[dict] = []                            # each: obs {tilt: (u (2,), ncc)}, the side it is followed on

    def start(t, xy, sides):
        for u in xy:
            tracks.append(dict(obs={t: (np.asarray(u, float), 1.0)}, sides=sides))

    if rigid_seeds is not None and len(rigid_seeds):
        start(ref, rigid_seeds, (1, -1))
        for tr in tracks:
            tr["rigid"] = True
    start(ref, seed_cells(score_of(ref), apix, cell, margin_px,
                          np.array([tr["obs"][ref][0] for tr in tracks]).reshape(-1, 2)), (1, -1))

    def predict(tr, t):
        """Where the track's feature should be in tilt t: from its 3D fit once it spans a few degrees, else its last
        position moved by the stretch onto t (height 0)."""
        ts = np.array(sorted(tr["obs"], key=lambda k: abs(tilt_deg[k] - tilt_deg[t])))[:8]
        if len(ts) >= 2 and np.ptp(tilt_deg[ts]) >= 3.0:
            D = np.concatenate([A2[k] for k in ts] + [np.array([[0, 0, 1e-3]])])
            y = np.concatenate([tr["obs"][k][0] - shifts[k] for k in ts] + [np.zeros(1)])
            P = np.linalg.lstsq(D, y, rcond=None)[0]
            return A2[t] @ P + shifts[t]
        k = int(ts[0])
        return stretch_matrix(psi, tilt_deg[k], tilt_deg[t]) @ (tr["obs"][k][0] - shifts[k]) + shifts[t]

    n_back = n_tried = 0
    for side, steps in ((1, range(pos + 1, T)), (-1, range(pos - 1, -1, -1))):
        for tr in tracks:
            tr["misses"] = 0
            tr["last"] = ref if ref in tr["obs"] and side in tr["sides"] else None
        prev = ref
        for k in steps:
            t = int(order[k])
            shifts[t] = coarse[t] + (shifts[prev] - coarse[prev])
            act = [tr for tr in tracks if side in tr["sides"] and tr["last"] is not None and tr["misses"] < MAX_MISSES]
            # seed again at the previous tilt where the followed patches thinned out
            if len(act) < RESEED_BELOW * target:
                taken = np.array([tr["obs"][tr["last"]][0] for tr in act if tr["last"] == prev]).reshape(-1, 2)
                xy = seed_cells(score_of(prev), apix, cell, margin_px, taken)
                n0 = len(tracks)
                start(prev, xy, (side,))
                for tr in tracks[n0:]:
                    tr["misses"], tr["last"] = 0, prev
                act = act + tracks[n0:]
            prev = t
            if not act:
                continue
            pred = np.array([predict(tr, t) for tr in act])
            inside = (np.abs(pred) < lim).all(1)
            idx = np.flatnonzero(inside)
            for j in np.flatnonzero(~inside):
                act[j]["last"] = None                  # left the field
            if not len(idx):
                continue
            la = np.array([act[j]["last"] for j in idx])
            u_la = np.array([act[j]["obs"][act[j]["last"]][0] for j in idx])
            refs = torch.empty((len(idx), p, p), device=dev)
            for a in np.unique(la):                    # references: each track's last observation, stretched onto t
                sel = np.flatnonzero(la == a)
                Mx = torch.as_tensor(stretch_matrix(psi, tilt_deg[t], tilt_deg[a]), device=dev, dtype=torch.float32)
                refs[torch.as_tensor(sel, device=dev)] = _patches(images[a], torch.as_tensor(u_la[sel], device=dev,
                                                                                           dtype=torch.float32), p, apix, Mx)
            ctr = torch.as_tensor(pred[idx], device=dev, dtype=torch.float32)
            off, c = match(refs, _patches(images[t], ctr, W, apix), mask)
            off, c = off.cpu().numpy() * apix, c.cpu().numpy()
            good = c > s.min_ncc
            need = max(3, (len(idx) + 1) // 2)
            if s.retrack and good.sum() < need and len(idx) >= 3:   # most missed: the tilt's offset from wider windows
                d = _wide_offset(refs, images[t], ctr, p, S, apix, mask, s.min_ncc, need)
                if d is not None:                      # (kept only when more patches match there)
                    ctr2 = torch.as_tensor(pred[idx] + d, device=dev, dtype=torch.float32)
                    off2, c2 = match(refs, _patches(images[t], ctr2, W, apix), mask)
                    off2, c2 = off2.cpu().numpy() * apix, c2.cpu().numpy()
                    if (c2 > s.min_ncc).sum() > good.sum():
                        shifts[t] += d
                        pred[idx] += d
                        off, c, good = off2, c2, c2 > s.min_ncc
            if good.sum() >= 3:                        # the tilt's shift: the median offset
                d = np.median(off[good], axis=0)
                shifts[t] += d
                pred[idx] += d
                off = off - d
            found = pred[idx] + off
            # forward-backward: the patch found in t, stretched back, must land on the reference position
            back = torch.empty((len(idx), p, p), device=dev)
            fnd = torch.as_tensor(found, device=dev, dtype=torch.float32)
            for a in np.unique(la):
                sel = np.flatnonzero(la == a)
                Mx = torch.as_tensor(stretch_matrix(psi, tilt_deg[a], tilt_deg[t]), device=dev, dtype=torch.float32)
                back[torch.as_tensor(sel, device=dev)] = _patches(images[t], fnd[torch.as_tensor(sel, device=dev)], p,
                                                                  apix, Mx)
            wins = torch.empty((len(idx), Wb, Wb), device=dev)
            for a in np.unique(la):
                sel = np.flatnonzero(la == a)
                wins[torch.as_tensor(sel, device=dev)] = _patches(images[a], torch.as_tensor(u_la[sel], device=dev,
                                                                                           dtype=torch.float32), Wb, apix)
            ob, cb = match(back, wins, mask)
            ob = ob.cpu().numpy()
            back_ok = np.linalg.norm(ob, axis=1) <= BACK_TOL_PX
            n_tried += int(good.sum())
            n_back += int((good & ~back_ok).sum())
            ok = good & back_ok & (np.linalg.norm(off, axis=1) < 0.8 * S * apix)
            for j, jj in enumerate(idx):
                tr = act[jj]
                if ok[j]:
                    tr["obs"][t] = (found[j], float(c[j]))
                    tr["last"], tr["misses"] = t, 0
                else:
                    tr["misses"] += 1
    # tracks cut into overlapping pieces, each its own landmark; the cuts staggered from track to track, so that no
    # tilt is a boundary of every piece
    rows, n_piece, piece_track = [], 0, []
    L = int(s.contour_len) if s.contour_len > 0 else T
    step = max(1, L - max(0, min(int(s.contour_overlap), L - 1)))
    rng = np.random.default_rng(0)
    for i_tr, tr in enumerate(tracks):
        ts = sorted(tr["obs"], key=lambda k: tilt_deg[k])
        if len(ts) < MIN_CONTOUR:
            continue
        first = -int(rng.integers(0, step)) if len(ts) > L and not tr.get("rigid") else 0
        if tr.get("rigid"):                            # one landmark: the whole track
            for k in ts:
                u, c = tr["obs"][k]
                rows.append([n_piece, k, u[0], u[1], c])
            n_piece += 1
            piece_track.append(i_tr)
            continue
        a = first
        while a < len(ts):
            part = ts[max(0, a):a + L]
            if len(part) >= MIN_CONTOUR:
                for k in part:
                    u, c = tr["obs"][k]
                    rows.append([n_piece, k, u[0], u[1], c])
                n_piece += 1
                piece_track.append(i_tr)
            if a + L >= len(ts):
                break
            a += step
    obs = np.array(rows, float).reshape(-1, 5)
    if log:
        log(f"[tomo align] {len(tracks)} patches followed ({sum(len(t['obs']) for t in tracks)} positions; "
            f"{n_back} of {n_tried} matches failed the forward-backward check), {n_piece} pieces of <= {L} "
            f"tilts, {len(obs)} observations on {T} tilts (patch {p} px, search {S} px)")
    return obs, shifts, n_piece, dict(patch=p, search=S, template=None, ref=ref, tracks=len(tracks),
                                      piece_track=np.asarray(piece_track, int))


def remeasure(images, obs_model: Solution, tilt_deg, apix, s: TomoAlignSettings, info: dict, M: int, radius_a: float):
    """All landmarks measured again in every tilt at the bundle model's predicted positions (search radius_a)."""
    dev = images[0].device
    T = len(images)
    p = info["patch"]
    S = max(2, int(round(radius_a / apix)))
    W = p + 2 * S
    mask = _disk(p, 0.45 * p, dev)
    A2 = obs_model.matrices(tilt_deg)[:, :2]
    pred = np.einsum("tij,mj->tmi", A2, obs_model.points) + obs_model.shifts[:, None]
    h, w = images[0].shape
    margin = (p / 2 + S + 2) * apix
    ref = info["ref"]
    out = []
    tmpl = info.get("template")
    if tmpl is not None:
        tmpl = torch.as_tensor(tmpl, device=dev)
    for t in range(T):
        inside = (np.abs(pred[t, :, 0]) < w // 2 * apix - margin) & (np.abs(pred[t, :, 1]) < h // 2 * apix - margin)
        idx = np.flatnonzero(inside)
        if not len(idx):
            continue
        if tmpl is not None:
            refs = tmpl[None].expand(len(idx), -1, -1)
        else:                                          # the landmark at the 0-deg tilt, stretched to this tilt
            Mx = torch.as_tensor(stretch_matrix(obs_model.psi, tilt_deg[t], tilt_deg[ref]), device=dev, dtype=torch.float32)
            refs = _patches(images[ref], torch.as_tensor(pred[ref, idx], device=dev, dtype=torch.float32), p, apix, Mx)
        off, c = match(refs, _patches(images[t], torch.as_tensor(pred[t, idx], device=dev, dtype=torch.float32), W, apix),
                       mask)
        off, c = off.cpu().numpy() * apix, c.cpu().numpy()
        ok = (c > s.min_ncc) & (np.linalg.norm(off, axis=1) < 0.8 * S * apix)
        u = pred[t, idx] + off
        out.append(np.c_[idx[ok], np.full(ok.sum(), t), u[ok], c[ok]])
    return np.concatenate(out) if out else np.zeros((0, 5))


GOLD_WIDE = True                         # beads: tilts left with fewer than MIN_TILT_OBS bead observations are tracked
                                         # again within twice search_a (truth series at 1.8 kA, 9 beads in view: -57 /
                                         # -60 deg kept 0 - 1 bead, the bundle drifted, 15.3 A rms against truth; 2.1 A
                                         # tracked within 320 A, every tilt with 4 - 6 beads)


def _thin_tilts(obs: np.ndarray, T: int) -> int:
    """Tilts with fewer than MIN_TILT_OBS observations."""
    n = np.bincount(obs[:, 1].astype(int), minlength=T) if len(obs) else np.zeros(T, int)
    return int((n < MIN_TILT_OBS).sum())


def _drop_sparse(obs: np.ndarray, T: int, M: int, min_fraction: float) -> np.ndarray:
    n = np.bincount(obs[:, 0].astype(int), minlength=M)
    keep = n >= max(3, min_fraction * T)
    return obs[keep[obs[:, 0].astype(int)]]


def no_landmark_stats(r) -> dict:
    """What a series aligned without landmarks reports instead of a landmark residual: held_out_cc (mean correlation
    of each tilt with the reprojection of the others, projection matching) and last_move_a (median shift update of
    the last pass, Å: how far the passes had settled, not a fit error). {} for a series with landmarks."""
    if len(r.obs) or "held_out_cc" not in r.info:
        return {}
    cc = np.asarray(r.info["held_out_cc"], np.float64)
    return dict(held_out_cc=round(float(np.nanmean(cc)), 3) if cc.size else None,
                last_move_a=round(float(np.median(r.resid_tilt)), 2) if len(r.resid_tilt) else None)


def job_key(s: dict) -> str:
    """The job list's key numbers: the landmark residual where series have landmarks (jobs before the landmark count
    was looked at: resid_mean_a with landmarks > 0), else the held-out correlation, else that there are none."""
    def n(v, d=0):
        try:
            return f"{float(v):,.{d}f}"
        except (TypeError, ValueError):
            return ""
    head = f"{n(s.get('tilt_series'))} ts"
    if s.get("resid_mean_a") is not None and (s.get("landmarks") or 0) > 0:
        return f"{head} · landmark resid {n(s.get('resid_mean_a'), 2)} Å"
    if s.get("held_out_cc") is not None:
        return f"{head} · no landmarks, held-out cc {n(s.get('held_out_cc'), 3)}"
    return f"{head} · no landmarks"


def summary_fit(per: list) -> dict:
    """The job's fit numbers over its series: resid_mean_a = the mean landmark residual of the series that have one
    (None when none has: a mean that mixed in the last shift updates of projection-matched series read low), and
    held_out_cc = the mean held-out correlation of the series aligned without landmarks (absent when there is none)."""
    rs = [p["resid_mean_a"] for p in per if p.get("resid_mean_a") is not None and p.get("landmarks")]
    cs = [p["held_out_cc"] for p in per if p.get("held_out_cc") is not None]
    out = dict(resid_mean_a=round(float(np.mean(rs)), 3) if rs else None)
    if cs:
        out.update(held_out_cc=round(float(np.mean(cs)), 3), series_without_landmarks=len(cs))
    return out


@dataclass
class AlignResult:
    psi: float
    shifts: np.ndarray                  # (T, 2) Å, RELION XShiftAngst / YShiftAngst
    points: np.ndarray                  # (M, 3) Å
    obs: np.ndarray                     # (n, 5) landmark, tilt, u_x, u_y, ncc
    resid: np.ndarray                   # (n,) Å: each observation's residual (no landmarks, obs empty: not a residual
    used: np.ndarray                    #   - projection matching puts its last pass's shift update per tilt here)
    resid_tilt: np.ndarray              # (T,) mean residual of each tilt's observations (no landmarks: as resid)
    coarse: np.ndarray                  # (T, 2) the coarse shifts
    info: dict
    z_rot: np.ndarray | None = None     # (T,) deg per-tilt tilt-axis angle (psi where not refined)
    y_tilt: np.ndarray | None = None    # (T,) deg tilt angles (nominal where not refined)
    warp: list | None = None            # (T,) per-tilt image warp (n, V (n * n, 2) Å, mean-zero nodes) or None
                                        # (tomo_warp; field over the tilt image of warp_shape pixels)
    warp_shape: tuple | None = None     # (ny, nx) pixels of the tilt images the warp is defined on


def adjustment_quality(obs: np.ndarray, used: np.ndarray, T: int) -> dict:
    """How well a bundle is determined: tilts with no / too few landmarks, observations per unknown (a shift per tilt, a
    position per landmark). A low residual means nothing when this is poor."""
    t, m = obs[used, 1].astype(int), obs[used, 0].astype(int)
    n = np.bincount(t, minlength=T)
    unknowns = 2 * int((n > 0).sum()) + 3 * len(np.unique(m))
    return dict(tilts_missing=int((n == 0).sum()), tilts_thin=int(((n > 0) & (n < MIN_TILT_OBS)).sum()),
                landmarks_per_tilt=float(np.median(n)), obs_per_unknown=round(2 * len(t) / max(1, unknowns), 2))


def fill_missing_tilts(shifts: np.ndarray, coarse: np.ndarray, obs: np.ndarray, used: np.ndarray, tilt_deg: np.ndarray):
    """A tilt without observations has no shift in the bundle (the solver's ridge leaves about 0, whatever the stage did):
    its coarse shift plus the correction of the tilts next to it in angle."""
    T = len(tilt_deg)
    has = np.bincount(obs[used, 1].astype(int), minlength=T) > 0
    out = shifts.copy()
    if has.any() and not has.all():
        o = np.argsort(tilt_deg)
        for c in range(2):
            out[o[~has[o]], c] = coarse[o[~has[o]], c] + np.interp(tilt_deg[o[~has[o]]], tilt_deg[o[has[o]]],
                                                                  (shifts - coarse)[o[has[o]], c])
    return out


def _enough(obs: np.ndarray, T: int, s: TomoAlignSettings, stage: str):
    """A tracking failure as what it is (it reached the job as NaN residuals, then an int(NaN) further on)."""
    n = len(np.unique(obs[:, 0])) if len(obs) else 0
    if n < 3:
        raise ValueError(f"tilt-series alignment failed: {n} landmarks left after {stage} ({len(obs)} observations on {T} "
                         f"tilts). Try a coarser apix, a larger patch_a or search_a, or a lower min_ncc (now {s.min_ncc:g}).")


COARSE_APIX, COARSE_LP = 16.0, 24.0      # projection route: tilts for the coarse shifts (Å per pixel, Gaussian sigma Å)
MIN_HELD_OUT_CC = 0.1                    # projection route: tilts agreeing less with the others are reported


def _align_by_projection(images, apix_img, tilt_deg, psi0, s: TomoAlignSettings, dev, t0, log) -> "AlignResult":
    """No landmarks: coarse shifts, tilt axis, then projection_match at 32 Å and at the working pixel (at most 16 Å)."""
    load = lambda im: im() if callable(im) else im
    raw = [load(im) for im in images]
    fine_a = max(s.apix, COARSE_APIX)
    fm = [prepare_masked(x, apix_img, fine_a, dev) for x in raw]
    fine, dark = [f[0] for f in fm], [f[1] for f in fm]
    low = [prepare(x, apix_img, 2 * fine_a, dev) for x in raw]
    del raw, fm
    T = len(fine)
    cinfo = {}
    coarse = coarse_shifts([bandpass(x, fine_a, 500.0, COARSE_LP) for x in fine], tilt_deg, psi0, fine_a, masks=dark,
                           info=cinfo)
    if log:
        log(f"[tomo align] coarse shifts: max {np.abs(coarse).max():.0f} Å" + _coarse_note(cinfo, tilt_deg)
            + f" ({time.time() - t0:.1f} s)")
    A = tilt_matrices(np.zeros(T), tilt_deg, np.full(T, psi0))
    sh, _ = projection_match(low, 2 * fine_a, A, coarse, tilt_deg, s.thickness_a, 4, log=log)
    psi, psi_from = psi0, "nominal"
    z_rot = tilts = None
    if s.fit_psi:
        # the tilt axis from landmarks tracked from these shifts: the held-out score is too flat in psi (RELION TS_01 /
        # TS_03: its best angle 2.5 / 3.0 deg from IMOD's, landmarks 0.05 / 0.01 deg); no usable landmarks: nominal
        try:
            lm = align_tilt_series(images, apix_img, tilt_deg, psi0, replace(s, patch_method="landmarks", warp_grid=0), dev, None,
                                   angle_sigma_deg=ANGLE_SIGMA_DEG if s.landmark_angles else 0.0, coarse=sh)
            if abs(lm.psi - psi0) < s.psi_range_deg - 0.05:
                psi, psi_from = lm.psi, f"{lm.info['landmarks']} landmarks"
                if s.landmark_angles:
                    z_rot, tilts = np.asarray(lm.z_rot, float), np.asarray(lm.y_tilt, float)
            else:
                psi_from = f"nominal (landmarks put it at the search limit, {lm.psi:.2f})"
        except ValueError as e:
            psi_from = f"nominal; landmarks: {str(e).split('; ')[0].split('. ')[0].replace('tilt-series alignment ', '')}"
        if log:
            log(f"[tomo align] tilt axis {psi:.2f} deg from {psi_from}")
    if z_rot is None:
        z_rot, tilts = np.full(T, psi), tilt_deg.copy()
    elif log:
        log(f"[tomo align] tilt angles from the landmarks: rms change {np.sqrt(np.mean((tilts - tilt_deg) ** 2)):.2f} deg, "
            f"tilt axis {z_rot.min():.2f} - {z_rot.max():.2f} deg")
    A = tilt_matrices(np.zeros(T), tilts, z_rot)
    sh, h = projection_match(fine, fine_a, A, sh, tilts, s.thickness_a, 3, max_step_a=8 * fine_a, log=log)
    weak = np.flatnonzero(h["cc"] < MIN_HELD_OUT_CC)
    z = np.zeros((0, 3))
    info = dict(seconds=time.time() - t0, landmarks=0, history=h["passes"], patch=0, search=0, template=None,
                ref=int(np.argmin(np.abs(tilt_deg))), held_out_cc=h["cc"], weak_tilts=weak.tolist(), psi_from=psi_from,
                coarse_unlinked=cinfo.get("unlinked", []), coarse_shifts=cinfo.get("shifts"),
                quality=dict(tilts_missing=0, tilts_thin=0, landmarks_per_tilt=0.0, obs_per_unknown=0.0))
    if log:
        log(f"[tomo align] psi {psi:.2f} deg, held-out correlation {h['cc'].mean():.3f} (lowest {h['cc'].min():.3f}), last moves "
            f"{np.median(h['moved']):.1f} Å, {info['seconds']:.1f} s")
    return AlignResult(psi, sh, z, np.zeros((0, 5)), h["moved"], np.ones(T, bool), h["moved"], coarse, info, z_rot, tilts)


def align_tilt_series(images: list, apix_img: float, tilt_deg: np.ndarray, psi0: float, s: TomoAlignSettings | None = None,
                      device=None, log=None, angle_sigma_deg: float = ANGLE_SIGMA_DEG, coarse=None,
                      slopes: np.ndarray | None = None, hand: float = -1.0) -> AlignResult:
    """Align one tilt series: images (T arrays / tensors / callables returning one) at apix_img Å, nominal tilt
    angles and tilt-axis angle. Returns psi, per-tilt z_rot / y_tilt (angle_sigma_deg > 0: refine_tilt_angles in the
    last adjustment), shifts (RELION convention) and the landmark model. coarse: starting shifts (T, 2) Å instead of the
    stretch correlation's."""
    s = s or TomoAlignSettings()
    dev = device or gpu.default()
    t0 = time.time()
    tilt_deg = np.asarray(tilt_deg, np.float64)
    axis = None
    if s.axis_search and s.fit_psi and coarse is None:
        axis = find_tilt_axis(images, apix_img, tilt_deg, psi0, dev, slopes, hand, log)
        take = axis_to_use(axis, psi0, s.psi_range_deg)
        if take is not None:
            if log:
                log(f"[tomo align] the nominal tilt axis {psi0:.2f} deg is {axis['off_nominal_deg']:.1f} deg from the one "
                    f"the images show ({take[0]:.2f}; {take[1]}): aligning from that one (movies stored turned or "
                    "mirrored against the mdoc's camera frame?)")
            psi0 = take[0]
            axis["used"] = True
            axis["used_why"] = take[1]
    beads = None
    if s.fiducial_nm > 0 and s.find_beads and coarse is None:
        beads = bead_evidence(images[int(np.argmin(np.abs(tilt_deg)))], apix_img, s.fiducial_nm, s.apix, dev)
        if not (beads["n_strong"] >= BEAD_MIN and beads["ncc"] >= BEAD_NCC):
            if log:
                log(f"[tomo align] no gold beads of {s.fiducial_nm:g} nm on the tilt nearest 0 deg ({beads['n_strong']} "
                    f"dark blobs stand out, their shapes agree {beads['ncc']:.2f}; gold: >= {BEAD_MIN}, >= {BEAD_NCC}): "
                    f"aligned without fiducials ({s.patch_method})")
            s = replace(s, fiducial_nm=0.0)
            beads["used"] = False
        else:
            beads["used"] = True
    method = "fiducials" if s.fiducial_nm > 0 else "projection" if s.patch_method == "projection" else "patches"
    if method == "projection":
        r = _align_by_projection(images, apix_img, tilt_deg, psi0, s, dev, t0, log)
    elif method == "patches" and coarse is None:
        try:
            try:
                r = _align_by_landmarks(images, apix_img, tilt_deg, psi0, s, dev, t0, log, angle_sigma_deg, coarse)
            except ValueError as e0:               # low-contrast series: weaker matches, still checked both ways
                if not (0 < s.min_ncc_retry < s.min_ncc):
                    raise
                if log:
                    log(f"[tomo align] patches: {str(e0).split('. ')[0]}; tracked again with matches down to ncc "
                        f"{s.min_ncc_retry:g}")
                r = _align_by_landmarks(images, apix_img, tilt_deg, psi0, replace(s, min_ncc=s.min_ncc_retry), dev,
                                        time.time(), log, angle_sigma_deg, coarse)
                r.info["min_ncc"] = s.min_ncc_retry
        except ValueError as e:                    # too few patches followed: each tilt against the others' reprojection
            if log:
                log(f"[tomo align] patches: {e}; aligned by projection matching instead")
            r = _align_by_projection(images, apix_img, tilt_deg, psi0, s, dev, time.time(), log)
            cc = float(np.mean(r.info["held_out_cc"]))
            if cc < 2 * MIN_HELD_OUT_CC:             # nothing in the images to align by: the tracking's error stands
                raise ValueError(f"{e} Projection matching instead: held-out correlation {cc:.3f}.") from None
            method, r.info["fallback"] = "projection", str(e).split(". ")[0]
    else:
        r = _align_by_landmarks(images, apix_img, tilt_deg, psi0, s, dev, t0, log, angle_sigma_deg, coarse)
    r.info.update(axis=axis, beads=beads, method=method)
    return r


def halves_check(obs: np.ndarray, groups: np.ndarray, tilt_deg: np.ndarray, psi: float, M: int, ref: int,
                 fit_psi: bool, angle_sigma_deg: float, seed: int = 0) -> dict:
    """How well the landmarks determine the alignment, without a reference: the landmarks split at random into two
    halves by `groups` (M,) (pieces of one followed patch share images: they go to the same half), each half adjusted
    alone, and the two solutions' shifts compared after the gauge (gauge_difference with the first half's angles).
    The rms difference is about twice the full solution's error (each half has half the landmarks). EMPIAR-10988
    TS_027 (thick lamella): halves 60+ Å apart where TS_026 agreed within 5 Å - a poorly determined alignment shows
    here, however small its residual."""
    T = len(tilt_deg)
    g = np.unique(groups)
    pick = np.random.default_rng(seed).permutation(len(g))
    half = np.zeros(M, int)
    half[np.isin(groups, g[pick[::2]])] = 1
    sols = []
    for h in (0, 1):
        keep = half[obs[:, 0].astype(int)] == h
        o = obs[keep, :4].copy()
        ids, inv = np.unique(o[:, 0], return_inverse=True)
        o[:, 0] = inv
        if len(ids) < 3 or (np.bincount(o[:, 1].astype(int), minlength=T) < MIN_TILT_OBS).sum() > T / 4:
            return dict(rms_a=None, why="too few landmarks in a half")
        sols.append(bundle_adjust(o, tilt_deg, psi, len(ids), ref, 1.0, fit_psi, angle_sigma_deg=angle_sigma_deg))
    _, diff = gauge_difference(sols[0].matrices(tilt_deg), sols[0].shifts, sols[1].shifts)
    e = np.hypot(diff[:, 0], diff[:, 1])
    return dict(rms_a=round(float(np.sqrt(np.mean(e ** 2))), 2), p90_a=round(float(np.percentile(e, 90)), 2),
                max_a=round(float(e.max()), 2), max_tilt=float(tilt_deg[int(np.argmax(e))]),
                psi=[round(float(x.psi), 2) for x in sols], per_tilt_a=[round(float(x), 1) for x in e])


HALVES_WARN_A = 6.0                      # halves_check: landmark halves further apart than this (rms, Å) are reported
                                         # (HIV TS_01 / TS_03 1.3 / 1.0, EMPIAR-10988 TS_026 2.2, TS_027 8.3 Å; raw TS_027
                                         # from our motion correction 15.3 Å)


# --------------------------------------------------------------------------------------------- local alignment
# A thick lamella is not rigid over the field of view: EMPIAR-10988 TS_027's landmarks on the left and right halves of
# the image, adjusted alone, gave alignments 23 Å rms apart (TS_026 3.6 Å, HIV TS_01 / TS_03 4.9 / 2.3 Å). Each tilt
# then gets a smooth image warp d_t (tomo_warp's natural spline through n x n control values over the tilt image),
# solved together with the landmarks and shifts: u = [A_t P]_xy + s_t + d_t(u), still linear in (P, s, d).
WARP_SIGMA_A = 15.0                      # prior sd of a control value (Å): smooth deformations of the whole volume look
                                         # like warps too (no landmark can tell), the prior keeps them out
WARP_GAIN = 0.03                         # warp_grid -1: a grid is taken when it lowers the held-out landmarks' rms
                                         # residual by at least this share
WARP_HOLDOUT = 0.25                      # share of the followed patches held out to choose the grid
WARP_MEAN_LAM = 100.0                    # penalty on each control value's mean over the tilts (observation weight units)


def solve_warp(A2: np.ndarray, obs: np.ndarray, w: np.ndarray, M: int, T: int, Wf: np.ndarray, lam: float,
               ridge: float = 1e-6):
    """solve_linear with a warp: u_i = A2_t P_m + s_t + sum_j Wf[i, j] c_tj (Wf (n, G) the field's weights at each
    observation, c_t (G, 2) Å) and the prior lam |c|^2 (lam in the observations' weight units: sigma_obs^2 /
    sigma_c^2). Returns P (M, 3), s (T, 2), c (T, G, 2) and each residual (Å); the gauge is the minimum norm (regauge
    it). The field is evaluated at the observed positions, the back-projection at the rigid model's: the same to
    first order in the field's gradient (a 15 Å field over a 4000 Å image: < 0.1 Å)."""
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    u = obs[:, 2:4]
    n, G = Wf.shape
    K = 2 + 2 * G
    J = A2[t]                                                           # (n, 2, 3)
    B = np.zeros((n, 2, K))                                             # d u / d q_t, q_t = (s, c_x, c_y)
    B[:, 0, 0] = B[:, 1, 1] = 1.0
    B[:, 0, 2:2 + G] = Wf
    B[:, 1, 2 + G:] = Wf
    wJ, wB = w[:, None, None] * J, w[:, None, None] * B
    Hpp = np.zeros((M, 3, 3))
    np.add.at(Hpp, m, np.einsum("nai,naj->nij", wJ, J))
    Hpp += ridge * np.eye(3)
    gp = np.zeros((M, 3))
    np.add.at(gp, m, np.einsum("nai,na->ni", wJ, u))
    Hqq = np.zeros((T, K, K))
    np.add.at(Hqq, t, np.einsum("nai,naj->nij", wB, B))
    Hqq[:, np.arange(K), np.arange(K)] += np.r_[ridge, ridge, np.full(2 * G, lam)]
    gq = np.zeros((T, K))
    np.add.at(gq, t, np.einsum("nai,na->ni", wB, u))
    Hpq = np.einsum("nai,naj->nij", wJ, B)                              # (n, 3, K) per observation
    Hinv = np.linalg.inv(Hpp)
    S = np.zeros((T, K, T, K))
    S[np.arange(T), :, np.arange(T), :] = Hqq
    rhs = gq.copy()
    for k in range(M):
        sel = np.flatnonzero(m == k)
        if not len(sel):
            continue
        L = np.einsum("ij,njk->nik", Hinv[k], Hpq[sel])                 # (n_k, 3, K)
        blk = np.einsum("pia,qib->pqab", Hpq[sel], L)                   # (n_k, n_k, K, K)
        tt = t[sel]
        np.add.at(S, (tt[:, None], slice(None), tt[None, :], slice(None)), -blk)
        np.add.at(rhs, tt, -np.einsum("pia,i->pa", Hpq[sel], Hinv[k] @ gp[k]))   # (a tilt seen twice: both)
    # a field common to every tilt (a scale or turn of the whole volume against the images, which the points absorb)
    # is gauge: the control values' mean over the tilts is held at zero
    for a in range(2, K):
        S[:, a, :, a] += WARP_MEAN_LAM
    q = torch.linalg.solve(torch.as_tensor(S.reshape(T * K, T * K)), torch.as_tensor(rhs.reshape(-1))).numpy()
    q = q.reshape(T, K)
    gr = gp.copy()
    np.add.at(gr, m, -np.einsum("nik,nk->ni", Hpq, q[t]))
    P = np.einsum("mij,mj->mi", Hinv, gr)
    pred = np.einsum("nij,nj->ni", J, P[m]) + np.einsum("nak,nk->na", B, q[t])
    c = np.stack([q[:, 2:2 + G], q[:, 2 + G:]], -1)                     # (T, G, 2)
    return P, q[:, :2], c, np.linalg.norm(pred - u, axis=1)


def _warp_weights(obs: np.ndarray, apix_img: float, shape: tuple, n: int) -> np.ndarray:
    from .tomo_warp import field_weights
    xy = obs[:, 2:4] / apix_img + np.array([shape[1] // 2, shape[0] // 2])
    return field_weights(xy, shape, n)


def _fit_points(A2, obs, s, d):
    """Each landmark's 3D position from its observations with the shifts s (T, 2) and per-observation warp
    displacements d (n, 2) fixed; residuals (n,)."""
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    y = obs[:, 2:4] - s[t] - d
    J = A2[t]
    M = m.max() + 1 if len(m) else 0
    H = np.zeros((M, 3, 3))
    g = np.zeros((M, 3))
    np.add.at(H, m, np.einsum("nai,naj->nij", J, J))
    np.add.at(g, m, np.einsum("nai,na->ni", J, y))
    P = np.linalg.solve(H + 1e-6 * np.eye(3), g[..., None])[..., 0]
    return np.linalg.norm(np.einsum("nij,nj->ni", J, P[m]) - y, axis=1)


def local_warp(obs: np.ndarray, groups: np.ndarray, A2: np.ndarray, T: int, apix_img: float, shape: tuple, grid: int,
               log=None, seed: int = 0) -> dict:
    """Per-tilt image warps solved with the landmarks (solve_warp) on the adjusted geometry A2 (T, 2, 3). grid -1:
    n = 2 and 3 tried on the landmarks of 1 - WARP_HOLDOUT of the followed patches (groups (M,): a patch's pieces stay
    together), each held-out landmark's position fitted with the shifts and warps fixed, and the grid kept whose
    held-out rms residual is lowest and at least WARP_GAIN below the rigid one's. Returns n (0: none), shifts (T, 2),
    c (T, G, 2), residuals and the held-out numbers."""
    obs = obs[:, :4]
    M = int(obs[:, 0].max()) + 1
    used_m = np.unique(obs[:, 0].astype(int))
    r0 = solve_warp(A2, obs, np.ones(len(obs)), M, T, np.zeros((len(obs), 1)), 1e6)[3]
    sig = 1.4826 * float(np.median(r0)) + 1e-3
    lam = (sig / WARP_SIGMA_A) ** 2
    out = dict(n=0, held_out={})
    cands = [grid] if grid > 0 else [2, 3]
    if grid < 0:
        g = np.unique(groups[used_m])
        test_g = np.random.default_rng(seed).permutation(len(g))[:max(1, int(round(WARP_HOLDOUT * len(g))))]
        test_m = np.isin(groups, g[test_g])
        tr = ~test_m[obs[:, 0].astype(int)]
        te = ~tr
        if tr.sum() < 20 or te.sum() < 20:
            return out
        rms = {}
        for n in [0] + cands:
            Wf = _warp_weights(obs, apix_img, shape, n) if n else np.zeros((len(obs), 1))
            o_tr = obs[tr]
            _, s_n, c_n, _ = solve_warp(A2, o_tr, np.ones(len(o_tr)), M, T, Wf[tr], lam if n else 1e6)
            d = np.einsum("ng,ngk->nk", Wf[te], c_n[obs[te, 1].astype(int)]) if n else np.zeros((te.sum(), 2))
            ot = obs[te].copy()
            ids, inv = np.unique(ot[:, 0], return_inverse=True)
            ot[:, 0] = inv
            r = _fit_points(A2, ot, s_n, d)
            r = np.minimum(r, 5 * sig)                               # outliers bounded
            rms[n] = float(np.sqrt(np.mean(r ** 2)))
        out["held_out"] = {str(k): round(v, 3) for k, v in rms.items()}
        best = min(cands, key=lambda k: rms[k])
        if rms[best] > (1 - WARP_GAIN) * rms[0]:
            if log:
                log(f"[tomo align] local warp: held-out landmarks {rms[0]:.2f} Å rigid, "
                    + ", ".join(f"{rms[k]:.2f} Å with {k} x {k}" for k in cands) + ": none")
            return out
        cands = [best]
    n = cands[0]
    Wf = _warp_weights(obs, apix_img, shape, n)
    w = np.ones(len(obs))
    for _ in range(3):                                                # Huber reweighting
        P, s_n, c_n, r = solve_warp(A2, obs, w, M, T, Wf, lam)
        sg = 1.4826 * float(np.median(r)) + 1e-6
        w = np.minimum(1.0, 1.5 * sg / np.maximum(r, 1e-9))
    mean = c_n.mean(1)                                                # the field's constant: into the shifts
    out.update(n=n, shifts=s_n + mean, c=c_n - mean[:, None], resid=r, points=P,
               rms_a=round(float(np.sqrt(np.mean((c_n - mean[:, None]) ** 2) * 2)), 2))
    if log:
        ho = out["held_out"]
        log(f"[tomo align] local warp {n} x {n}: control values {out['rms_a']:.1f} Å rms"
            + (f"; held-out landmarks {ho['0']:.2f} Å rigid, {ho[str(n)]:.2f} Å warped" if ho else ""))
    return out


BEAD_REMEASURE = True                    # contours with gold: the beads measured again against their mean image (HIV
                                         # TS_01 / TS_03 vs IMOD's fiducial alignment 2.5 / 1.3 -> 2.2 / 1.1 Å; patches
                                         # alone 2.6 / 1.9, the seeded tracker 2.0 / 1.5)


def _remeasure_beads(ims, obs, sol, info, rigid, tilt_deg, s, M, angle_sigma_deg, log):
    """The gold beads of a contour alignment (whole tracks, the first len(rigid) followed patches) measured again in
    every tilt at the model's predictions against their mean image within 2.5 pixels, as the fiducial route does - a
    patch followed from tilt to tilt drifts a little from its start, a bead against its mean image does not - and the
    bundle adjusted again."""
    fa = s.bead_seeds_nm * 10.0
    pb = max(8, int(round(2.5 * fa / s.apix / 2)) * 2)
    bb = [bandpass(x, s.apix, 1.5 * fa, max(0.6 * s.apix, 0.1 * fa)) for x in ims]
    ref = info["ref"]
    pt = np.asarray(info["piece_track"])
    bead_ids = np.flatnonzero(pt < len(rigid))
    if len(bead_ids) < 3:
        return obs, sol
    A2 = sol.matrices(tilt_deg)[:, :2]
    pos0 = A2[ref] @ sol.points[bead_ids].T + sol.shifts[ref][:, None]
    refs = _patches(bb[ref], torch.as_tensor(pos0.T, device=bb[ref].device, dtype=torch.float32), pb, s.apix)
    sub = replace(sol, points=sol.points[bead_ids])
    sb = replace(s, fiducial_nm=s.bead_seeds_nm, min_ncc=s.min_ncc)
    new = remeasure(bb, sub, tilt_deg, s.apix, sb, dict(patch=pb, template=refs.mean(0).cpu().numpy(), ref=ref),
                    len(bead_ids), 2.5 * s.apix)
    if len(new) < 3 * len(bead_ids):
        return obs, sol
    new[:, 0] = bead_ids[new[:, 0].astype(int)]
    keep = ~np.isin(obs[:, 0].astype(int), bead_ids)
    obs2 = np.concatenate([obs[keep], new])
    sol2 = bundle_adjust(obs2[:, :4], tilt_deg, sol.psi, M, ref, 1.0, s.fit_psi, angle_sigma_deg=angle_sigma_deg)
    if log:
        log(f"[tomo align] {len(bead_ids)} beads measured again against their mean image: {len(new)} observations, "
            f"residual mean {np.nanmean(sol2.resid[sol2.used]):.2f} Å")
    return obs2, sol2


def _align_by_landmarks(images, apix_img, tilt_deg, psi0, s: TomoAlignSettings, dev, t0, log, angle_sigma_deg, coarse):
    """Fiducials or texture patches tracked, then bundle adjustment (align_tilt_series)."""
    ims, dark = [], []
    shape_img = None
    for im in images:
        im = im() if callable(im) else im
        shape_img = shape_img or tuple(int(x) for x in np.shape(im))
        x, m = prepare_masked(im, apix_img, s.apix, dev)
        ims.append(x)
        dark.append(m)
    fid_a = s.fiducial_nm * 10.0
    patch_a = s.patch_a or (2.5 * fid_a if fid_a > 0 else 640.0)
    if fid_a > 0:                                      # beads kept sharp, the background flattened
        bp = [bandpass(x, s.apix, 1.5 * fid_a, max(0.6 * s.apix, 0.1 * fid_a)) for x in ims]
    else:
        bp = [bandpass(x, s.apix, patch_a / 4, 0.6 * s.apix) for x in ims]
    coarse_in = [bandpass(x, s.apix, 500.0, 1.5 * s.apix) for x in ims]
    t1 = time.time()
    cinfo = {}
    if coarse is None:
        coarse = coarse_shifts(coarse_in, tilt_deg, psi0, s.apix, masks=dark, info=cinfo)
    del coarse_in
    if log:
        log(f"[tomo align] coarse shifts: max {np.abs(coarse).max():.0f} Å" + _coarse_note(cinfo, tilt_deg)
            + f" ({time.time() - t1:.1f} s)")
    T = len(ims)
    contours = fid_a <= 0 and s.tracker == "contours"
    rigid = None
    if contours:
        if s.bead_seeds_nm > 0:                        # gold on the grid: the beads followed as rigid landmarks too
            o_ = np.argsort(tilt_deg)                    # track_contours' reference tilt (ties broken alike)
            ref0 = int(o_[np.argmin(np.abs(tilt_deg[o_]))])
            ev = bead_evidence(ims[ref0], s.apix, s.bead_seeds_nm, s.apix, dev)
            if ev["n_strong"] >= BEAD_MIN and ev["ncc"] >= BEAD_NCC:
                fa = s.bead_seeds_nm * 10.0
                pb = max(8, int(round(2.5 * fa / s.apix / 2)) * 2)
                p_c = max(8, int(round(patch_a / s.apix / 2)) * 2)
                mg = (p_c / 2 + 2 + max(2, int(round(s.search_a / s.apix)))) * s.apix
                rigid = seed_landmarks(bandpass(ims[ref0], s.apix, 1.5 * fa, max(0.6 * s.apix, 0.1 * fa)), s.apix,
                                       s.n_landmarks, fa, pb, mg).cpu().numpy()
                if log:
                    log(f"[tomo align] gold on the tilt nearest 0 deg ({ev['n_strong']} beads stand out, shapes agreeing "
                        f"{ev['ncc']:.2f}): {len(rigid)} of them followed as whole landmarks with the patches")
        obs, shifts, M, info = track_contours(bp, tilt_deg, psi0, coarse, s.apix, s, log, rigid)
    else:
        obs, shifts, M, info = track(bp, tilt_deg, psi0, coarse, s.apix, s, log)
        obs = _drop_sparse(obs, T, M, s.min_fraction)
        thin = _thin_tilts(obs, T)
        if fid_a > 0 and thin and GOLD_WIDE and s.retrack:   # beads lost on some tilts: tracked again with a search
            s2 = replace(s, search_a=2 * s.search_a)   # twice as wide, kept when it leaves fewer such tilts (GOLD_WIDE)
            try:
                o2, sh2, M2, i2 = track(bp, tilt_deg, psi0, coarse, s.apix, s2, None)
                o2 = _drop_sparse(o2, T, M2, s.min_fraction)
                thin2 = _thin_tilts(o2, T)
            except (ValueError, gpu.OutOfMemoryError):   # (fewer seeds inside the wider margin, or no memory for the
                                                           # wider windows: the first pass stands)
                thin2 = thin
            if log:
                log(f"[tomo align] beads on fewer than {MIN_TILT_OBS} of them on {thin} tilts: searched within "
                    f"{s2.search_a:.0f} Å, {thin2} such tilts" + ("; kept" if thin2 < thin else "; not kept"))
            if thin2 < thin:
                obs, shifts, M, info = o2, sh2, M2, i2
    _enough(obs, T, s, "tracking")
    sol = bundle_adjust(obs[:, :4], tilt_deg, psi0, M, info["ref"], s.psi_range_deg, s.fit_psi)
    if log:
        log(f"[tomo align] first adjustment: psi {sol.psi:.2f}, residual mean {np.nanmean(sol.resid[sol.used]):.1f} Å, "
            f"{sol.used.sum()} of {len(obs)} observations")
    if contours:                                       # pieces of neighbouring tilts: no 0-deg references to measure again
        sol = bundle_adjust(obs[:, :4], tilt_deg, sol.psi, M, info["ref"], 1.0, s.fit_psi, angle_sigma_deg=angle_sigma_deg)
        if rigid is not None and len(rigid) >= 3 and BEAD_REMEASURE:
            obs, sol = _remeasure_beads(ims, obs, sol, info, rigid, tilt_deg, s, M, angle_sigma_deg, log)
    for radius in (() if contours else (4 * np.nanmedian(sol.resid[sol.used]) + 2 * s.apix, 2.5 * s.apix)):
        new = _drop_sparse(remeasure(bp, sol, tilt_deg, s.apix, s, info, M, radius), T, M, s.min_fraction)
        if len(np.unique(obs[sol.used, 0])) >= 6 and 2 * len(np.unique(new[:, 0])) < len(np.unique(obs[sol.used, 0])):
            # a narrower search that loses most landmarks (residuals near its radius, one of our series' 20 Å on a 40 Å search:
            # 7 of 28 left, each fitted exactly, "residual 0") is worse than the wider one's solution
            if log:
                log(f"[tomo align] searching within {radius:.0f} Å left {len(np.unique(new[:, 0]))} landmarks: the previous "
                    "solution is kept")
            break
        obs = new
        _enough(obs, T, s, "measuring again")
        sol = bundle_adjust(obs[:, :4], tilt_deg, sol.psi, M, info["ref"], 1.0, s.fit_psi,
                            angle_sigma_deg=angle_sigma_deg)
    rt = np.array([np.mean(sol.resid[sol.used & (obs[:, 1] == t)]) if (sol.used & (obs[:, 1] == t)).any() else np.nan
                   for t in range(T)])
    if contours:
        try:
            hv = halves_check(obs[sol.used], info["piece_track"], tilt_deg, sol.psi, M, info["ref"], s.fit_psi,
                              angle_sigma_deg)
        except Exception as e:                        # a measure never fails the alignment
            hv = dict(rms_a=None, why=repr(e)[:200])
        info["halves"] = hv
        if log and hv.get("rms_a") is not None:
            log(f"[tomo align] landmark halves aligned alone: {hv['rms_a']:.1f} Å rms apart (90 % {hv['p90_a']:.1f}, "
                f"at most {hv['max_a']:.1f} Å at {hv['max_tilt']:+.0f}°)")
    info.update(seconds=time.time() - t0, landmarks=int(len(np.unique(obs[sol.used, 0]))), history=sol.history,
                quality=adjustment_quality(obs, sol.used, T), coarse_unlinked=cinfo.get("unlinked", []),
                coarse_shifts=cinfo.get("shifts"))
    q = info["quality"]
    if q["tilts_missing"] + q["tilts_thin"] > T / 4 or q["obs_per_unknown"] < 1.5:
        raise ValueError(f"tilt-series alignment under-determined: {q['tilts_missing']} of {T} tilts without landmarks, "
                         f"{q['tilts_thin']} with fewer than {MIN_TILT_OBS}, {q['obs_per_unknown']} observations per unknown; "
                         f"its residual ({np.mean(sol.resid[sol.used]):.2f} Å) means nothing.")
    if s.reproject_rounds > 0:
        ra = max(s.apix, REPROJ_APIX)
        low = [prepare(im() if callable(im) else im, apix_img, ra, dev) for im in images]
        A_sol = sol.matrices(tilt_deg)
        sh, rh = refine_by_reprojection(low, ra, A_sol, fill_missing_tilts(sol.shifts, coarse, obs, sol.used, tilt_deg),
                                        tilt_deg, s.thickness_a, s.reproject_rounds, log)
        del low
        info["reprojection"] = rh
        sol.shifts = sh
        # the landmarks' residuals under the moved shifts (their 3D positions fitted again), for the job's numbers
        ou = obs[sol.used]
        ids, inv = np.unique(ou[:, 0], return_inverse=True)
        o2 = ou[:, :4].copy()
        o2[:, 0] = inv
        rr = np.full(len(obs), np.nan)
        rr[np.flatnonzero(sol.used)] = _fit_points(A_sol[:, :2], o2, sh, np.zeros((len(o2), 2)))
        sol.resid = rr
        rt = np.array([np.nanmean(rr[sol.used & (obs[:, 1] == t)]) if (sol.used & (obs[:, 1] == t)).any() else np.nan
                       for t in range(T)])
    warp = None
    if s.warp_grid != 0 and q["tilts_missing"] == 0 and q["tilts_thin"] == 0 and s.reproject_rounds <= 0:
        try:
            grp = info.get("piece_track")
            grp = np.arange(M) if grp is None else grp
            lw = local_warp(obs[sol.used], grp, sol.matrices(tilt_deg)[:, :2], T, apix_img, shape_img, s.warp_grid, log)
        except Exception as e:                        # the rigid alignment stands
            lw = dict(n=0, error=repr(e)[:200])
            if log:
                log(f"[tomo align] local warp failed: {e!r}")
        info["warp"] = {k: v for k, v in lw.items() if k in ("n", "held_out", "rms_a", "error")}
        if lw.get("n"):
            # solve_warp's gauge is the minimum norm: back to the alignment's (landmarks' mean height 0, the reference
            # tilt's shift 0), else the tomogram's origin moves with the warp
            A2w = sol.matrices(tilt_deg)[:, :2]
            has = np.zeros(len(lw["points"]), bool)
            has[np.unique(obs[sol.used, 0].astype(int))] = True
            sol.points, sol.shifts = regauge(lw["points"], lw["shifts"], A2w, info["ref"], has)
            warp = [(lw["n"], lw["c"][k]) for k in range(T)]
            rr = np.full(len(obs), np.nan)
            rr[np.flatnonzero(sol.used)] = lw["resid"]
            sol.resid = rr
            rt = np.array([np.nanmean(rr[sol.used & (obs[:, 1] == t)]) if (sol.used & (obs[:, 1] == t)).any() else np.nan
                           for t in range(T)])
    sol.shifts = fill_missing_tilts(sol.shifts, coarse, obs, sol.used, tilt_deg)
    if log:
        log(f"[tomo align] psi {sol.psi:.2f} deg, {info['landmarks']} landmarks, residual mean "
            f"{np.nanmean(sol.resid[sol.used]):.2f} Å (rms {np.sqrt(np.nanmean(sol.resid[sol.used] ** 2)):.2f}), "
            f"{info['seconds']:.1f} s")
    z_rot = sol.psi + (np.zeros(T) if sol.dpsi is None else sol.dpsi)
    y_tilt = tilt_deg + (np.zeros(T) if sol.dtheta is None else sol.dtheta)
    return AlignResult(sol.psi, sol.shifts, sol.points, obs, sol.resid, sol.used, rt, coarse, info, z_rot, y_tilt,
                       warp, shape_img)


# --------------------------------------------------------------------------------------------- projection matching
def soft_window(h: int, w: int, frac: float, dev) -> torch.Tensor:
    """1 inside, cosine to 0 over frac of each side (taper() also removes the mean: of ones, everything)."""
    def e(n):
        r = torch.arange(n, device=dev, dtype=torch.float32)
        return torch.sin(0.5 * math.pi * torch.clamp(torch.minimum(r, n - 1 - r) / max(1.0, frac * n), max=1.0)) ** 2
    return e(h)[:, None] * e(w)[None, :]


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


def gauge_difference(A: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two alignments' shifts compared up to the gauge (a 3D move d of the volume: s -> s - A_xy d): the best d and
    the remaining per-tilt difference (T, 2) Å."""
    A2 = A[:, :2]
    D = A2.reshape(-1, 3)
    y = (s1 - s2).reshape(-1)
    d = np.linalg.lstsq(-D, y, rcond=None)[0]
    return d, (s1 - s2 + np.einsum("tij,j->ti", A2, d))


# --------------------------------------------------------------------------------------------- aligned views, jumps
def aligned_view(img: torch.Tensor, apix: float, z_rot_deg: float, shift_a, A: np.ndarray | None = None,
                 shape: tuple[int, int] | None = None) -> torch.Tensor:
    """A tilt image (at apix, centre n // 2) in the aligned frame: output pixel (u, v) Å (centre n // 2, tilt axis along
    y) read at Rz(z_rot) (u, v) + shift - the usual aligned stack (IMOD's newstack -xform). With A (3 x 3) at
    [A (u, v, 0)]_xy + shift instead: the tilt's view of the z = 0 plane, stretched by 1 / cos(tilt) across the axis,
    in which a well-aligned series' tilts agree (tilt_jumps)."""
    dev = img.device
    h, w = img.shape
    H, W = shape or (h, w)
    if A is None:
        c, s_ = math.cos(math.radians(z_rot_deg)), math.sin(math.radians(z_rot_deg))
        m = torch.tensor([[c, -s_], [s_, c]], device=dev)
    else:
        m = torch.as_tensor(np.asarray(A, np.float32)[:2, :2], device=dev)
    sh = torch.as_tensor(np.asarray(shift_a, np.float32), device=dev)
    v = (torch.arange(H, device=dev, dtype=torch.float32) - H // 2) * apix
    u = (torch.arange(W, device=dev, dtype=torch.float32) - W // 2) * apix
    V, U = torch.meshgrid(v, u, indexing="ij")
    x = (m[0, 0] * U + m[0, 1] * V + sh[0]) / apix + w // 2
    y = (m[1, 0] * U + m[1, 1] * V + sh[1]) / apix + h // 2
    g = torch.stack([2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1], -1)[None]
    return Fn.grid_sample(img.float()[None, None], g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]


JUMP_APIX, JUMP_LOWPASS_A, JUMP_HIGHPASS_A = 10.0, 40.0, 500.0
# tilts further out of line than this are named in a warning: RELION's IMOD fiducial alignments of TS_01 / TS_03 have
# medians of 2.4 / 1.5 Å and one tilt at 85 Å (TS_01 +54); projection matching lost TS_01's / TS_03's +57 / +60 tilts
# (~200 - 440 Å) without a low held-out correlation
MIN_TILTS = 3                   # enabled tilts a series needs to be aligned (fewer: left out, the job goes on)
JUMP_WARN_A = 50.0


def tilt_jumps(images: list, apix_img: float, A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray,
               apix: float = JUMP_APIX, lowpass_a: float = JUMP_LOWPASS_A, highpass_a: float = JUMP_HIGHPASS_A,
               max_jump_a: float = 500.0, device=None) -> dict:
    """How far each aligned tilt jumps out of line with its neighbours by angle. Consecutive tilts' views of the z = 0
    plane (aligned_view with A: the cos stretch included) are cross-correlated between highpass_a and lowpass_a (half
    amplitude there): the peak's offset is the step between them. A specimen centred off z = 0 slides smoothly (its
    height times the change of tan(tilt)); that one height, fitted to all pairs, is taken out. What is left still
    slides smoothly where the content lies at several heights (gold on both ice surfaces: RELION's TS_01 steps
    ~25 Å at every tilt with no tilt out of line) or the tilt angles are a little off, so the jump of a tilt is its
    position against the line through its two neighbours, (step in - step out) / 2: one tilt moved by e reads e there
    and e / 2 at its neighbours, a smooth slide nothing (the end tilts: against the line through the next two).
    Returns per tilt (T,) jump_a (Å) and its x / y, step_a (the offset to the tilt before it on its side of the
    lowest one; NaN there), the fitted height and the jumps' median / p90 / max."""
    dev = device or gpu.default()
    T = len(images)
    ims = [prepare(im() if callable(im) else im, apix_img, apix, dev) for im in images]
    h, w = ims[0].shape
    win = soft_window(h, w, 0.15, dev)
    sig = lambda a: 0.1874 * a                          # Gaussian sigma (Å) with half amplitude at a
    views = []
    for t in range(T):
        x = bandpass(aligned_view(ims[t], apix, 0.0, shifts[t], A=A[t]) * win, apix, sig(highpass_a), sig(lowpass_a))
        views.append(torch.fft.rfft2(x * win))
    order = np.argsort(tilt_deg)
    ref = int(np.argmin(np.abs(tilt_deg)))
    k_ref = int(np.flatnonzero(order == ref)[0])
    lim = int(max_jump_a / apix)
    d = np.full((T, 2), np.nan)
    for k in range(T):
        if k == k_ref:
            continue
        t, p = int(order[k]), int(order[k - 1] if k > k_ref else order[k + 1])     # toward the lowest tilt
        c = torch.fft.fftshift(torch.fft.irfft2(views[p].conj() * views[t], s=(h, w)))
        part = c[h // 2 - lim:h // 2 + lim + 1, w // 2 - lim:w // 2 + lim + 1]
        dy, dx, _ = _peak2d(part[None])
        d[t] = [float(dx[0]) * apix, float(dy[0]) * apix]
    # parallax of a height z0: a point at (X, Y, z0) appears at (X, Y) + z0 inv(A2) A[:2, 2] in a tilt's view
    par = np.stack([np.linalg.solve(A[t][:2, :2], A[t][:2, 2]) for t in range(T)])
    dp = np.full((T, 2), np.nan)
    for k in range(T):
        if k != k_ref:
            t, p = int(order[k]), int(order[k - 1] if k > k_ref else order[k + 1])
            dp[t] = par[t] - par[p]
    ok = np.isfinite(d[:, 0])
    z0 = float((dp[ok] * d[ok]).sum() / max((dp[ok] ** 2).sum(), 1e-12))
    r = d - z0 * dp
    # steps in angle order: D[k] = position of order[k + 1] - position of order[k]
    D = np.stack([r[order[k + 1]] if k + 1 > k_ref else -r[order[k]] for k in range(T - 1)]) if T > 1 \
        else np.zeros((0, 2))
    e = np.full((T, 2), np.nan)
    for k in range(T):
        if 0 < k < T - 1:
            e[order[k]] = (D[k - 1] - D[k]) / 2
        elif T >= 3:
            e[order[k]] = D[1] - D[0] if k == 0 else D[-1] - D[-2]
    mag = np.hypot(e[:, 0], e[:, 1])
    step = np.hypot(r[:, 0], r[:, 1])
    nan = lambda f, x: float(f(x)) if np.isfinite(x).any() else float("nan")
    return dict(jump_a=mag, jump_xy_a=e, step_a=step, step_xy_a=r, raw_xy_a=d, height_a=z0,
                p90_a=nan(lambda x: np.nanpercentile(x, 90), mag), max_a=nan(np.nanmax, mag),
                median_a=nan(np.nanmedian, mag), step_median_a=nan(np.nanmedian, step),
                step_p90_a=nan(lambda x: np.nanpercentile(x, 90), step))


# --------------------------------------------------------------------------------------------- tilts left out
AXIS_CONSENSUS_MIN = 5                   # axis_consensus: at least this many series with a fitted axis
AXIS_CONSENSUS_DEG = 1.5                 # ... a fitted axis further than max(this, 4 robust sd) from their median is
                                         # an outlier (one microscope: EMPIAR-11983's AreTomo2 axes 84.3 - 85.8 deg)
AXIS_CONSENSUS_RANGE = 1.0               # ... the series aligned again refine the axis within +- this (deg)


def axis_consensus(per: list[dict], fit_psi: bool = True) -> tuple[float | None, dict]:
    """The session's tilt axis from the series' alignment records (stats: psi, psi_nominal, psi_from): the median of
    the axes fitted (not left at the nominal), and the series to align again from it {name: why}."""
    if not fit_psi:
        return None, {}
    nominal = lambda p: (str(p.get("psi_from", "")).startswith("nominal")
                         or abs(float(p["psi"]) - float(p["psi_nominal"])) < 0.01)
    fitted = np.array([float(p["psi"]) for p in per if not nominal(p)])
    if len(fitted) < AXIS_CONSENSUS_MIN:
        return None, {}
    # angles on the circle (psi and psi + 360 are the same axis, psi + 180 the other orientation): the median of the
    # axes unwrapped about their circular mean - a plain median of 0.3 / 0.4 / 359.6 / 359.7 deg was 180, and every
    # series was aligned again from the opposite orientation
    off = lambda a, c: (np.asarray(a, np.float64) - c + 180.0) % 360.0 - 180.0
    t = np.radians(fitted)
    ref = float(np.degrees(np.arctan2(np.sin(t).mean(), np.cos(t).mean())))
    c = ref + float(np.median(off(fitted, ref)))
    near = float(fitted[np.argmin(np.abs(off(fitted, c)))])
    c = near + float(off(c, near))                   # in the fitted values' own range (0 - 360 or -180 - 180)
    tol = max(AXIS_CONSENSUS_DEG, 4 * 1.4826 * float(np.median(np.abs(off(fitted, c)))))
    redo = {}
    for p in per:
        d = abs(float(off(float(p["psi"]), c)))
        if nominal(p):
            redo[p["name"]] = f"axis left at the nominal {float(p['psi']):.2f} deg"
        elif d > tol:
            redo[p["name"]] = f"axis {float(p['psi']):.2f} deg, {d:.1f} deg from the others'"
    return c, redo


REF_NEAR = 5                             # reject_tilts: the reference field from one of the 5 tilts nearest 0 deg
REJECT_ROUNDS = 3                        # reject_tilts: align, leave out, align again - at most this many times again


def field_coverage(A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray, shape_a: tuple, n: int = 24,
                   ref: int | None = None) -> np.ndarray:
    """Share (T,) of the area a reference tilt (default: the one nearest 0 deg) shows (its field at height 0) that
    each aligned tilt shows too:
    points of the plane z = 0 on an n x n grid over the reference tilt's image, projected into each tilt
    ([A X]_xy + shift), inside its image (shape_a = (height, width) Å, centred). 1 for every tilt of a series whose
    stage kept the area in view (a high tilt sees a wider strip of the plane, not a narrower one)."""
    T = len(tilt_deg)
    ref = int(np.argmin(np.abs(tilt_deg))) if ref is None else int(ref)
    hh, ww = shape_a[0] / 2, shape_a[1] / 2
    g = np.linspace(-1, 1, n) * (1 - 1.0 / n)
    U = np.stack(np.meshgrid(g * ww, g * hh, indexing="xy"), -1).reshape(-1, 2)
    X = np.linalg.solve(A[ref][:2, :2], (U - shifts[ref]).T).T          # the reference's field in the plane z = 0
    out = np.zeros(T)
    for t in range(T):
        u = X @ A[t][:2, :2].T + shifts[t]
        out[t] = float(np.mean((np.abs(u[:, 0]) <= ww) & (np.abs(u[:, 1]) <= hh)))
    return out


def reject_candidates(tilt_deg: np.ndarray, jump_a: np.ndarray, coverage: np.ndarray, unlinked, s,
                      ref: int | None = None) -> dict:
    """Tilts (index: why) that do not follow the series (reject_tilts): matched by none of their neighbours in the
    coarse correlation, showing less than s.reject_coverage of the reference tilt's area, or out of line with their
    neighbours by more than s.reject_jump_a - only where the jump is the largest of the tilt and its two neighbours in
    angle (one tilt moved by e reads e there and about e / 2 at its neighbours). The reference tilt (default: the one
    nearest 0 deg) is kept unless it matches nothing."""
    T = len(tilt_deg)
    ref = int(np.argmin(np.abs(tilt_deg))) if ref is None else int(ref)
    out = {}
    for t in unlinked or ():
        out[int(t)] = "matches none of its neighbours (coarse correlation)"
    for t in np.flatnonzero(np.asarray(coverage) < s.reject_coverage):
        if t != ref:
            out.setdefault(int(t), f"shows {100 * coverage[t]:.0f} % of the area of the {tilt_deg[ref]:+.0f}° tilt (moved "
                                   "out of the field)")
    j = np.nan_to_num(np.asarray(jump_a, np.float64), nan=0.0)
    o = np.argsort(tilt_deg)
    for k in range(T):
        t = int(o[k])
        if t == ref or j[t] <= s.reject_jump_a:
            continue
        if all(j[t] >= j[o[kk]] for kk in (k - 1, k + 1) if 0 <= kk < T):   # (a neighbour left out now may be the
                                                                            # cause: the next round measures again)
            out.setdefault(t, f"{JUMP_WHY} by {j[t]:.0f} Å")
    return out


JUMP_WHY = "out of line with its neighbours"     # reject_candidates' reason for a jump (the only one given back)


# --------------------------------------------------------------------------------------------- TomoAlign job
def _mic_loader(path: str):
    def load():
        import mrcfile
        with mrcfile.open(path, permissive=True) as m:
            return np.asarray(m.data, np.float32)
    return load


def _image_shape(path: str) -> tuple:
    import mrcfile
    with mrcfile.open(path, header_only=True, permissive=True) as m:
        return int(m.header.ny), int(m.header.nx)


def _input_alignments(src) -> dict:
    """Per series of an aligned input (an imported alignment, TomoPolish's particle-refined one) its geometry: rows,
    y_tilt, z_rot, shifts, warps (engine input). Series with an x tilt or missing values are left out."""
    from .tomo_io import ALIGN_COLUMNS
    from .tomo_warp import read_warp
    out = {}
    if not all(k in src.tilts for k in ALIGN_COLUMNS):
        return out
    for i, ser in enumerate(src.series):
        if not ser.get("aligned"):
            continue
        rows = src.rows(i)
        rows = rows[np.asarray(src.tilts["enabled"])[rows]]
        col = lambda k: np.asarray(src.tilts[k], np.float64)[rows]
        xt = col("x_tilt")
        g = dict(rows=np.asarray(rows), y_tilt=col("y_tilt"), z_rot=col("z_rot"), shifts=np.c_[col("x_shift_a"),
                                                                                                 col("y_shift_a")],
                 warps=read_warp(src, rows), method=(ser.get("alignment") or {}).get("method", "input"))
        if np.isfinite(g["y_tilt"]).all() and np.isfinite(g["shifts"]).all() and np.all(np.nan_to_num(np.abs(xt)) < 1e-3):
            out[i] = g
    return out


def _as_result(g: dict, k: np.ndarray, tilt_deg: np.ndarray, shape: tuple) -> "AlignResult":
    """An input alignment (rows k of _input_alignments' entry) as an AlignResult for the referee."""
    T = len(k)
    w = [g["warps"][j] for j in k]
    sh = g["shifts"][k]
    z = g["z_rot"][k]
    info = dict(method="input", input_method=g.get("method"), landmarks=0, seconds=0.0,
                quality=dict(tilts_missing=0, tilts_thin=0, landmarks_per_tilt=0.0, obs_per_unknown=0.0))
    return AlignResult(float(np.median(z)), sh, np.zeros((0, 3)), np.zeros((0, 5)), np.zeros(T), np.ones(T, bool),
                       np.zeros(T), sh.copy(), info, z, g["y_tilt"][k], w if any(x is not None for x in w) else None,
                       tuple(shape) if any(x is not None for x in w) else None)


def mic_apix(project, ts_set, ts: int) -> float:
    """Pixel size of a series' tilt images: recorded, else the first micrograph's header."""
    ser = ts_set.series[ts]
    if ser.get("mic_apix"):
        return float(ser["mic_apix"])
    import mrcfile
    r = ts_set.rows(ts)[0]
    with mrcfile.open(ts_set.file(project, ts, "micrograph", r), header_only=True, permissive=True) as m:
        return float(m.voxel_size.x)


def tomo_align_job(project, tilts, picks=None, s: TomoAlignSettings | None = None, label: str = ""):
    from .tomojobs import ensure_types
    ensure_types()
    if isinstance(picks, TomoAlignSettings):          # (project, tilts, settings, label): before the picks input
        picks, s, label = None, picks, (s if isinstance(s, str) else label)
    s = s or TomoAlignSettings()
    j = project.job(tilts)
    pk = project.job(picks) if picks else None
    tag = s.engine if s.engine != "classic" else (f"fid{s.fiducial_nm:g}nm" if s.fiducial_nm > 0 else "patches"
                                                  if s.patch_method == "landmarks" else "projection")
    return project.new_job("TomoAlign", dict(params_of(s), tilts=j.id, picks=pk.id if pk else None), [j] + ([pk] if pk else []),
                           label or tag)


def _picks_positions(project, job_id, src, i: int, rows: np.ndarray):
    """Image positions (T, n, 2) Å, in the tilts `rows` of series i of src, of the particles of a TomoPick job (in the
    frame of the alignment its tomogram was made from: projected with that alignment's geometry, warps included),
    matched to src's tilts by tilt uid (else ZValue); None when the series is not among the picks."""
    from .tomo_io import TiltSeriesSet, tilt_matrices
    from .tomo_pick import load_picks
    from .tomo_quality import tilt_positions
    from .tomo_warp import read_warp
    pj = project.job(job_id)
    picks = load_picks(project, pj, keep_only=True)
    ps = TiltSeriesSet.load(project, pj)
    names = [x["name"] for x in ps.series]
    name = src.series[i]["name"]
    if name not in names or names.index(name) not in picks:
        return None
    k = names.index(name)
    c = picks[k]
    X = np.c_[c["x_a"], c["y_a"], c["z_a"]].astype(np.float64)
    pr = ps.rows(k)
    key = "tilt_uid" if "tilt_uid" in ps.tilts and "tilt_uid" in src.tilts else "z_value"
    want = np.asarray(src.tilts[key])[rows]
    have = np.asarray(ps.tilts[key])[pr]
    idx = [int(pr[np.flatnonzero(have == v)[0]]) if (have == v).any() else -1 for v in want]
    col = lambda nm: np.array([np.nan if j < 0 else float(ps.tilts[nm][j]) for j in idx])
    A = tilt_matrices(np.nan_to_num(col("x_tilt")), col("y_tilt"), col("z_rot"))
    sh = np.c_[col("x_shift_a"), col("y_shift_a")]
    w = read_warp(ps, np.array([max(j, 0) for j in idx]))
    w = [None if j < 0 else f for j, f in zip(idx, w)]
    shape = _image_shape(ps.file(project, k, "micrograph", pr[0])) if any(f is not None for f in w) else None
    bad = (np.array(idx) < 0) | ~np.isfinite(col("y_tilt")) | ~np.isfinite(col("z_rot")) | ~np.isfinite(sh).all(1)
    u = tilt_positions(np.nan_to_num(A), np.nan_to_num(sh), X, w if shape else None, shape, mic_apix(project, ps, k))
    u[bad] = np.nan                                  # tilts the picks' alignment does not have (or did not align)
    return u


def skipped_engine_warnings(per: list) -> list:
    """Job warnings for engines a series could not run for want of resources (tomo_engines.run_engines'
    engine_skipped: the progressive engine out of GPU memory), shown whatever the engine setting."""
    return [f"{p['name']}: {k} engine skipped: {v}" for p in per for k, v in (p.get("engine_skipped") or {}).items()]


@logged
def run_tomo_align(project, job, log=print) -> dict:
    """Every tilt series aligned (tomo_stream.run: one pass, or passes as a Live session's input grows; the series an
    earlier run of this job aligned are kept, tomo_stream.Carry)."""
    from .tomo_stream import run
    return run(project, job, lambda: _align_pass(project, project.job(job), log), log)


def _align_pass(project, job, log=print) -> dict:
    from .tomo_io import (ALIGN_COLUMNS, TiltSeriesSet, _apply_exclude, image_frame_angles, note_angles,
                          write_relion_tilt_series)
    from .tomo_stream import Carry
    from .plots_tomo import align_figure
    s = settings_of(job, TomoAlignSettings)
    src = TiltSeriesSet.load(project, job.params["tilts"])
    angles = image_frame_angles(project, src, reader=job, log=lambda m: log(f"[{job.name}] {m}"))   # (its RELION
    # star and every later job's angles in the image frame)
    carry = Carry(project, job, src, log, settings=s)
    if carry.unchanged:
        return {k: v for k, v in project.summary_of(job).items() if k != "live"}
    _apply_exclude(src, s.exclude)
    if s.max_tilt_deg > 0:
        src.tilts["enabled"] &= np.abs(src.tilts["tilt_deg"]) <= s.max_tilt_deg
    n = len(src.tilts["ts"])
    given = _input_alignments(src)                   # the input's own alignment (engine input), before it is cleared
    src0 = TiltSeriesSet.load(project, job.params["tilts"])
    for k in ALIGN_COLUMNS + ("resid_a", "jump_a", "step_a"):
        src.tilts[k] = np.full(n, np.nan, np.float32)
    carry.apply(src)                                 # (the series aligned before: as they were)
    todo = list(carry.todo)
    t0 = time.time()
    per = []
    warps = {}
    from . import progress
    steps = progress.Steps(len(src.series), "tilt series", log=log, tag=f"[{job.name}]", what="tilt series")
    from .tomo_live import LiveTilts                 # the series aligned so far, for the job page (tomoview)
    live = LiveTilts(job, src, unfinished=lambda d: {k: v for k, v in d.items() if k not in ("aligned", "alignment")},
                     log=lambda m: log(f"[{job.name}] {m}"))
    failed = []                                      # (series, why): left unaligned, the job goes on with the others
    psi_over = {}                                    # axis_consensus: series aligned again from the session's axis
    enabled0 = np.asarray(src.tilts["enabled"]).copy()
    jump_warns = []                                  # series whose tilts still jump after reject_tilts (join)
    def one(i):
        """Series i aligned (a worker's: several GPUs align a series each, multigpu.map_devices; its rejection
        rounds stay inside it): dict(fail=why, alignment=...) or the result for `join`. Columns of the series' own
        rows are written here (rows of different series never overlap)."""
        ser = src.series[i]
        live.start(i)
        rows = src.rows(i)
        en = rows[np.asarray(src.tilts["enabled"])[rows]]
        if series_left_out(ser["name"], s.exclude_series):
            why = "left out by hand (exclude_series)"
            log(f"[{job.name}] {ser['name']}: {why}")
            steps.skip_unit(i)
            return dict(fail=why, alignment=dict(failed=why, excluded=True))
        if "micrograph" not in ser.get("files", {}):
            steps.skip_unit(i)
            why = "no tilt images (run motion correction first, or import a RELION MotionCorr / CtfFind star)"
            log(f"[{job.name}] {ser['name']}: {why}: left out")
            return dict(fail=why, alignment=dict(failed=why))
        if len(en) < MIN_TILTS:                      # (1 - 2 tilts "aligned" to shifts of NaN or a thousand Å, and
            steps.skip_unit(i)                       # the job's statistics then failed every series)
            why = f"{len(en)} tilt{'' if len(en) == 1 else 's'} enabled: an alignment needs at least {MIN_TILTS}"
            log(f"[{job.name}] {ser['name']}: {why}: left out")
            return dict(fail=why, alignment=dict(failed=why))
        psi0 = float(ser.get("axis_deg", np.nanmedian(src.tilts["axis_deg"][rows])))
        if i in psi_over:
            log(f"[{job.name}] {ser['name']}: {len(en)} tilts, aligned again from the session's tilt axis "
                f"{psi_over[i]:.2f}° (nominal {psi0:.2f}°)")
            psi0 = psi_over[i]
        else:
            log(f"[{job.name}] {ser['name']}: {len(en)} tilts, nominal tilt axis {psi0:.2f}°")
        apix_i = mic_apix(project, src, i)
        shape = _image_shape(src.file(project, i, "micrograph", en[0]))
        sa = s                                       # the settings this series is aligned with
        if s.axis_search and ser.get("axis_evidence"):
            # TomoMotionCtf checked this series' axis from its images against the whole set's (tomo_axis): a search
            # on one series here is weaker and slower (EMPIAR-11983 on a TomoMotionCtf without that check: 6 of 48
            # lamellae moved 10 - 35 deg off the set's -84.4, or to the other hand)
            sa = replace(s, axis_search=False)
            log(f"[{job.name}] {ser['name']}: tilt axis as TomoMotionCtf decided it from the images, not searched again")
        if i in psi_over:
            sa = replace(sa, axis_search=False, psi_range_deg=AXIS_CONSENSUS_RANGE)

        bead_memo = {}                               # the series' bead check: once gold, gold in every later round

        def align(en):
            """The series aligned on the tilts en: (result, engine table or None, image paths, nominal tilts)."""
            paths = [src.file(project, i, "micrograph", r) for r in en]
            tilts = src.tilts["tilt_deg"][en].astype(np.float64)
            slopes = np.c_[src.column("slope_x")[en], src.column("slope_y")[en]] if "slope_x" in src.tilts else None
            if s.engine == "classic":
                return align_tilt_series([_mic_loader(p) for p in paths], apix_i, tilts, psi0, sa, log=log,
                                         slopes=slopes, hand=float(ser.get("hand", -1))), None, paths, tilts
            from .tomo_engines import run_engines
            dose = np.asarray(src.tilts["pre_exposure"], np.float64)[en] if "pre_exposure" in src.tilts else None
            inp = None
            if i in given:
                g = given[i]
                k = np.searchsorted(g["rows"], en)
                if np.array_equal(g["rows"][np.clip(k, 0, len(g["rows"]) - 1)], en):
                    inp = _as_result(g, k, tilts, shape)
            pu = None
            if job.params.get("picks"):
                pu = _picks_positions(project, job.params["picks"], src0, i, en)
                if pu is not None:
                    log(f"[{job.name}] {ser['name']}: {pu.shape[1]} picked particles: half move the particle-driven "
                        "engines, the other half are the referee's features")
            r, table = run_engines([_mic_loader(p) for p in paths], apix_i, tilts, psi0, sa, log=log, slopes=slopes,
                                   hand=float(ser.get("hand", -1)), dose=dose, image_shape=shape,
                                   input_alignment=inp, picks_u=pu, beads=bead_memo.get("check"))
            if (r.info.get("bead_check") or {}).get("found"):
                bead_memo["check"] = r.info["bead_check"]
            return r, table, paths, tilts

        def jumps(r, paths, tilts):
            try:                                     # what stepping through the aligned tilts shows
                return tilt_jumps([_mic_loader(p) for p in paths], apix_i,
                                  tilt_matrices(np.zeros(len(tilts)), r.y_tilt, r.z_rot), r.shifts, tilts)
            except Exception as e:                   # a measure never fails the job
                log(f"[{job.name}] jumps: {e!r}")
                return None

        en0, rejected, rej_rows = en.copy(), [], []  # rejected: tilts left out by reject_tilts, with the reason
        fov = (shape[0] * apix_i, shape[1] * apix_i)

        def take(cand, tilts, rnd):
            """Leave the tilts cand {index into en: why} out (or fail the series above reject_max_share)."""
            nonlocal en
            if len(rejected) + len(cand) > s.reject_max_share * len(en0):
                raise ValueError(
                    f"{len(rejected) + len(cand)} of {len(en0)} tilts do not follow the series (more than "
                    f"reject_max_share {s.reject_max_share:g}): " + ", ".join(
                        f"{tilts[k]:+.0f}° {w}" for k, w in sorted(cand.items(), key=lambda x: tilts[x[0]])))
            for k, why in sorted(cand.items(), key=lambda x: tilts[x[0]]):
                rejected.append(dict(z_value=int(src.tilts["z_value"][en[k]]), tilt_deg=round(float(tilts[k]), 2),
                                     why=why, round=rnd + 1))
                rej_rows.append(int(en[k]))
            log(f"[{job.name}] {ser['name']}: {len(cand)} tilts do not follow the series, left out and the "
                "series aligned again: " + "; ".join(f"{tilts[k]:+.0f}° {w}" for k, w in
                                                     sorted(cand.items(), key=lambda x: tilts[x[0]])))
            keep = np.ones(len(en), bool)
            keep[list(cand)] = False
            src.tilts["enabled"][en[~keep]] = False
            en = en[keep]

        rounds, stats_warn = [], []
        try:
            for rnd in range(REJECT_ROUNDS + 1):
                r, table, paths, tilts = align(en)
                jm = jumps(r, paths, tilts)
                rounds.append(dict(r=r, table=table, paths=paths, tilts=tilts, jm=jm, en=en.copy(), n=len(rejected)))
                if s.reject_tilts == "off" or rnd == REJECT_ROUNDS:
                    break
                Af = tilt_matrices(np.zeros(len(tilts)), r.y_tilt, r.z_rot)
                cs = r.info.get("coarse_shifts")         # the fine stage can pull a tilt seeing another area back over
                if cs is not None:                       # the field (NAV_195 +24..+57: coarse 5 - 6 kÅ away, 6 % in
                    cs = np.asarray(cs, np.float64)      # view; fine 96 %): the smaller of the two
                    Ac = tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), float(np.median(r.z_rot))))
                cover = lambda ref: np.minimum(field_coverage(Af, r.shifts, tilts, fov, ref=ref),
                                               field_coverage(Ac, cs, tilts, fov, ref=ref) if cs is not None else 1.0)
                # the reference field: of the REF_NEAR tilts nearest 0 deg the one most others share (TS_096: its 0 deg
                # tilt sat apart, every other tilt showed 40 - 46 % of it and agreed with the rest)
                near = np.argsort(np.abs(tilts), kind="stable")[:REF_NEAR]
                covs = {int(k): cover(int(k)) for k in near}
                ref = max(covs, key=lambda k: (np.median(covs[k]), -abs(tilts[k])))
                cov = covs[ref]
                cand = reject_candidates(tilts, jm["jump_a"] if jm else np.full(len(tilts), np.nan), cov,
                                         r.info.get("coarse_unlinked"), s, ref=ref)
                if os.environ.get("CELERIS_TOMO_REJECT_DEBUG"):     # (diagnostic: each round's per-tilt shared field
                    o_ = np.argsort(tilts)                           # and jump in the run log, in tilt order)
                    log("  reject debug: " + " ".join(
                        f"{tilts[k]:+.0f}:{100 * cov[k]:.0f}%/{(jm['jump_a'][k] if jm else np.nan):.0f}" for k in o_)
                        + f" unlinked {r.info.get('coarse_unlinked')}")
                if not cand:
                    break
                take(cand, tilts, rnd)
            worst = [x["jm"]["max_a"] if x["jm"] and np.isfinite(x["jm"]["max_a"]) else np.inf for x in rounds]
            best = int(np.argmin(worst))
            if best < len(rounds) - 1 and worst[best] < worst[-1]:
                # leaving tilts out only moved the jumps to others (EMPIAR-11983 TS_057 on the cluster: +54 / +66 out at 825 Å,
                # then +42 / +63 at 782, +39 / +60 at 577, then +57 jumped 886 Å): the round with the smallest largest
                # jump is kept and the tilts left out for a jump after it come back (by the 90 % jump TS_042 kept a
                # 252 Å tilt). A tilt left out after it because it shows another area or matches none of its
                # neighbours stays out: aligned with the kept round (it was in that alignment) but not enabled - the
                # gap it leaves makes its neighbours' jumps larger, so the round without it often reads a larger
                # largest jump (EMPIAR-11983 NAV_189: +39° at 49 % of the field, 24 Å with it vs 166 Å without)
                b = rounds[best]
                later = range(b["n"], len(rejected))
                back = [k for k in later if rejected[k]["why"].startswith(JUMP_WHY)]
                stay = [k for k in later if k not in back]
                src.tilts["enabled"][np.asarray([rej_rows[k] for k in back], int)] = True
                log(f"[{job.name}] {ser['name']}: alignment {best + 1} of {len(rounds)} kept (largest jump "
                    f"{worst[best]:.0f} Å, the last {worst[-1]:.0f} Å: later rounds moved the jumps to other tilts); back: "
                    + (", ".join("%+.0f°" % rejected[k]["tilt_deg"] for k in back) or "none")
                    + ("; still left out: " + ", ".join("%+.0f° (%s)" % (rejected[k]["tilt_deg"], rejected[k]["why"])
                                                        for k in stay) if stay else ""))
                keep = list(range(b["n"])) + stay
                rejected[:], rej_rows[:] = [rejected[k] for k in keep], [rej_rows[k] for k in keep]
                en = b["en"]
                r, table, paths, tilts, jm = b["r"], b["table"], b["paths"], b["tilts"], b["jm"]
            if s.reject_tilts == "auto" and jm and np.nanmax(jm["jump_a"]) > s.reject_jump_a:
                jump_warn = (f"{ser['name']}: tilts still out of line by up to {np.nanmax(jm['jump_a']):.0f} Å after "
                                "leaving tilts out (" + ", ".join("%+.0f°" % tilts[k] for k in np.flatnonzero(
                                    np.nan_to_num(jm["jump_a"]) > s.reject_jump_a)) + "): check this series")
                stats_warn.append(jump_warn)
        except ValueError as e:                      # one series no engine can align never fails the others
            src.tilts["enabled"][en0] = True
            why = str(e)[:400]
            log(f"[{job.name}] {ser['name']}: not aligned, left out of the later jobs: {why}")
            return dict(fail=why, alignment=dict(failed=why))
        src.tilts["x_tilt"][en] = 0.0
        src.tilts["y_tilt"][en] = r.y_tilt
        src.tilts["z_rot"][en] = r.z_rot
        src.tilts["x_shift_a"][en], src.tilts["y_shift_a"][en] = r.shifts[:, 0], r.shifts[:, 1]
        # a landmark residual only where landmarks were fitted: a projection-matched series has its last pass's
        # shift update in resid (below a quarter pixel by the stopping rule, whatever the fit), an input / correlation
        # alignment zeros - neither is reported as a residual
        has_lm = len(r.obs) > 0
        src.tilts["resid_a"][en] = r.resid_tilt if has_lm else np.nan
        warps[i] = {int(row): (r.warp[k] if r.warp is not None else None) for k, row in enumerate(en)}
        used = r.used
        stats = dict(psi=round(float(r.psi), 3), psi_nominal=psi0, z_rot_range=[round(float(r.z_rot.min()), 3),
                                                                          round(float(r.z_rot.max()), 3)],
                     tilt_offset_rms=round(float(np.sqrt(np.mean((r.y_tilt - tilts) ** 2))), 3),
                     landmarks=r.info["landmarks"],
                     quality=r.info["quality"], weak_tilts=len(r.info.get("weak_tilts", ())),
                     observations=len(r.obs) and int(used.sum()),
                     resid_mean_a=round(float(np.mean(r.resid[used])), 3) if has_lm else None,
                     resid_rms_a=round(float(np.sqrt(np.mean(r.resid[used] ** 2))), 3) if has_lm else None,
                     seconds=round(r.info["seconds"], 1))
        stats.update(no_landmark_stats(r))
        if "psi_from" in r.info:
            stats["psi_from"] = r.info["psi_from"]
        if r.info.get("halves"):
            stats["halves"] = {k: v for k, v in r.info["halves"].items() if k != "per_tilt_a"}
        if r.info.get("warp"):
            stats["warp"] = r.info["warp"]
        if table is not None:
            stats["engine"] = r.info.get("engine")
            stats["engines"] = {k: {kk: vv for kk, vv in v.items()} for k, v in table.items()}
            stats["poorly_determined"] = bool(r.info.get("poorly_determined"))
            if r.info.get("engine_errors"):
                stats["engine_errors"] = r.info["engine_errors"]
            if r.info.get("engine_skipped"):
                stats["engine_skipped"] = r.info["engine_skipped"]
            if isinstance(r.info.get("model"), dict):
                stats["bundle_model"] = dict(r.info["model"], mag_pct_range=r.info.get("mag_pct_range"))
            elif r.info.get("model"):
                stats["grouped_model"] = dict(model=r.info["model"], candidates=r.info.get("candidates"))
            if r.info.get("two_surfaces"):
                stats["two_surfaces"] = r.info["two_surfaces"]
        ax = r.info.get("axis") or {}
        if ax.get("found"):
            stats["axis_images"] = dict(psi=ax["psi"], score=ax["score"], score_nominal=ax["score_nominal"],
                                        orientation=ax["orientation"], used=bool(ax.get("used")))
        if rejected:
            stats["rejected"] = rejected
        if stats_warn:
            stats["jump_warning"] = stats_warn[0]
        if jm is not None:
            src.tilts["jump_a"][en] = jm["jump_a"]
            src.tilts["step_a"][en] = jm["step_a"]
            stats.update(jump_median_a=round(jm["median_a"], 1), jump_p90_a=round(jm["p90_a"], 1),
                         jump_max_a=round(jm["max_a"], 1), jump_max_tilt=float(tilts[int(np.nanargmax(jm["jump_a"]))]) if np.isfinite(jm["jump_a"]).any() else float("nan"),
                         jump_height_a=round(jm["height_a"], 0), step_median_a=round(jm["step_median_a"], 1),
                         step_p90_a=round(jm["step_p90_a"], 1),
                         jumping=[float(tilts[k]) for k in np.flatnonzero(np.nan_to_num(jm["jump_a"]) > JUMP_WARN_A)])
            log(f"[{job.name}] {ser['name']}: aligned tilts out of line with their neighbours {jm['median_a']:.1f} Å "
                f"median, {jm['p90_a']:.1f} Å 90 %, {jm['max_a']:.1f} Å at most (tilt {stats['jump_max_tilt']:+.0f}°); "
                f"steps between neighbours {jm['step_median_a']:.1f} Å median"
                + (f"; {len(rejected)} tilts left out (" + ", ".join("%+.0f°" % x["tilt_deg"] for x in rejected) + ")"
                   if rejected else ""))
        method = r.info.get("engine") or r.info.get("method") or ("fiducials" if s.fiducial_nm > 0 else "patches"
                                                                  if s.patch_method == "landmarks" else "projection")
        stats["method"] = method
        if r.info.get("beads"):
            stats["beads"] = r.info["beads"]
        if r.info.get("fallback"):
            stats["fallback"] = r.info["fallback"]
        return dict(en=en, r=r, tilts=tilts, used=used, stats=stats)

    def join(i, o):
        """On the calling thread, in series order: the series' record, files, figure and live page."""
        ser = src.series[i]
        if "fail" in o:
            failed.append((ser["name"], o["fail"]))
            ser["aligned"] = False
            ser["alignment"] = o["alignment"]
            live.finish(i)
            return
        en, r, tilts, used, stats = o["en"], o["r"], o["tilts"], o["used"], o["stats"]
        ser["aligned"] = True
        ser["alignment"] = dict(stats)
        if len(r.obs):
            np.savez(job.out(f"landmarks_{ser['name']}.npz"), rows=en, points=r.points, obs=r.obs, resid=r.resid,
                     used=r.used, coarse=r.coarse, psi=r.psi)
        try:
            align_figure(job.out(f"align_{ser['name']}.png"), tilts, r.shifts, r.coarse, r.resid_tilt, r.points[
                np.unique(r.obs[used, 0].astype(int)) if len(r.obs) else []], r.psi, stats["resid_mean_a"],
                title=f"{job.name} · {ser['name']}", last_move_a=stats.get("last_move_a"),
                held_out_cc=stats.get("held_out_cc"))
        except Exception as e:                       # a figure never fails a job
            log(f"[{job.name}] figure: {e!r}")
        per.append(dict(name=ser["name"], **stats))
        if stats.get("jump_warning"):
            jump_warns.append(stats["jump_warning"])
        live.finish(i)

    from .multigpu import UnitLog, describe, map_devices
    devs = gpu.job_devices(getattr(s, "gpus", "auto"))
    if len(devs) > 1:
        log(f"[{job.name}] {len(src.series)} tilt series on {describe(devs)}, one at a time on each")
    steps.workers = len(devs)                        # (time left: several series at a time)
    for i, ser in enumerate(src.series):             # (series that do no work, known now: not in the mean series' time)
        if series_left_out(ser["name"], s.exclude_series) or "micrograph" not in ser.get("files", {}) or i not in todo:
            steps.skip_unit(i)
        if i not in todo:                            # kept: its record as the earlier run made it
            al = ser.get("alignment") or {}
            if ser.get("aligned"):
                per.append(dict(name=ser["name"], **al))
                if al.get("jump_warning"):
                    jump_warns.append(al["jump_warning"])
            else:
                failed.append((ser["name"], al.get("failed", "not aligned")))
            live.finish(i)
    log = UnitLog(log)                               # a worker's lines (one(i), the engines) name its tilt series
    ready, nxt = {}, [0]

    def took(i, o):                                  # results in series order, whichever worker finished first
        ready[i] = o
        while nxt[0] < len(todo) and todo[nxt[0]] in ready:
            join(todo[nxt[0]], ready.pop(todo[nxt[0]]))
            nxt[0] += 1
            steps(len(src.series) - len(todo) + nxt[0])
    steps(len(src.series) - len(todo))
    map_devices(devs, todo, lambda dev, i: one(i), done=took,
                label=lambda i: src.series[i]["name"], log=log, steps=steps)
    cons, redo = axis_consensus(per, s.fit_psi) if s.axis_consensus else (None, {})
    names_todo = {src.series[i]["name"] for i in todo}
    redo = {k: v for k, v in redo.items() if k in names_todo}       # (series kept from before stay as they are)
    axis_note = None
    if redo:
        idx = [i for i, ser in enumerate(src.series) if ser["name"] in redo]
        log(f"[{job.name}] session tilt axis {cons:.2f}° (median of {len(per) - len(redo)} series' fitted axes): "
            f"{len(idx)} series aligned again from it: " + "; ".join(f"{n} ({w})" for n, w in redo.items()))
        axis_note = dict(axis_deg=round(cons, 3), realigned={n: w for n, w in redo.items()})
        for i in idx:
            psi_over[i] = cons
            src.tilts["enabled"][src.rows(i)] = enabled0[src.rows(i)]
        per[:] = [p for p in per if p["name"] not in redo]
        jump_warns[:] = [w for w in jump_warns if not any(w.startswith(f"{n}:") for n in redo)]
        map_devices(devs, idx, lambda dev, i: one(i), done=join, label=lambda i: src.series[i]["name"], log=log)
        order = {ser["name"]: k for k, ser in enumerate(src.series)}
        per.sort(key=lambda p: order[p["name"]])
        for p in per:
            if p["name"] in redo:
                p["axis_consensus"] = dict(axis_deg=round(cons, 3), why=redo[p["name"]])
    if failed and not per:
        raise ValueError("no tilt series could be aligned: " + "; ".join(f"{n}: {w}" for n, w in failed[:5]))
    from .tomo_warp import write_warp
    fields = {}
    for v in warps.values():
        fields.update(v)
    rows_all = np.concatenate([src.rows(i) for i in todo]) if todo else np.zeros(0, int)
    write_warp(src, {int(rr): fields.get(int(rr)) for rr in rows_all})     # an input's warp never carries over
    carry.stamp(src)                                                       # (kept rows: theirs from before)
    src.save(job)
    live.remove()
    write_relion_tilt_series(project, src, os.path.join(job.path, "relion"))
    summ = dict(tilt_series=len(src), tilts=int(np.asarray(src.tilts["enabled"]).sum()),
                **summary_fit(per),
                landmarks=int(np.sum([p["landmarks"] for p in per])), series=per[:50],
                methods=sorted({p["method"] for p in per}),
                aligned=len(per), not_aligned=[dict(name=n, why=w) for n, w in failed],
                rejected_tilts=int(sum(len(p.get("rejected", ())) for p in per)),
                rejected={p["name"]: p["rejected"] for p in per if p.get("rejected")},
                axis_consensus=axis_note,
                seconds=round(time.time() - t0, 1), warnings=[
                    f"{p['name']}: {len(p['rejected'])} tilts do not follow the series and are left out: "
                    + ", ".join("%+.0f° (%s)" % (x["tilt_deg"], x["why"]) for x in p["rejected"]) for p in per
                    if p.get("rejected")] + jump_warns + [
                    f"{len(failed)} of {len(src.series)} tilt series could not be aligned and are left out of the "
                    "later jobs: " + ", ".join(n for n, _ in failed[:12]) + (" ..." if len(failed) > 12 else "")
                    + " (each one's reason is in the run log and the summary's not_aligned)"] * bool(failed)
                + [f"{p['name']}: only {p['landmarks']} landmarks"
                                                               for p in per if p["landmarks"] < 8 and
                                                               p["method"] not in ("projection", "input")]
                + [f"{p['name']}: no gold beads found ({p['beads']['n_strong']} strong dark blobs, shapes agreeing "
                   f"{p['beads']['ncc']:.2f}): aligned without fiducials ({p['method']})" for p in per
                   if p.get("beads") and not p["beads"]["used"]]
                + [f"{p['name']}: too few image patches could be followed ({p['fallback']}): aligned by projection "
                   "matching" for p in per if p.get("fallback")]
                + [f"{p['name']}: {p['weak_tilts']} tilts agree poorly with the others (held-out correlation < "
                   f"{MIN_HELD_OUT_CC:g})" for p in per if p["weak_tilts"]]
                + [f"{p['name']}: {p['quality']['tilts_missing'] + p['quality']['tilts_thin']} tilts with fewer than "
                   f"{MIN_TILT_OBS} landmarks: their shifts are poorly measured" for p in per
                   if p["quality"]["tilts_missing"] + p["quality"]["tilts_thin"] > 0]
                + [f"{p['name']}: the landmarks' two random halves, adjusted alone, give alignments "
                   f"{p['halves']['rms_a']:.0f} Å rms apart: the alignment is poorly determined (a thick or bending "
                   "sample, too few landmarks at some tilts); check the tomogram"
                   + (f" (the best of {len(p['engines'])} engines, {p['engine']})" if p.get("engines") else "") for p in per
                   if (p.get("halves") or {}).get("rms_a") is not None and p["halves"]["rms_a"] > HALVES_WARN_A]
                + [f"{p['name']}: alignment engines that failed: " + "; ".join(f"{k} ({v.split('. ')[0]})" for k, v in
                                                                          p["engine_errors"].items())
                   for p in per if p.get("engine_errors") and s.engine != "auto"]
                + skipped_engine_warnings(per)
                + [f"{p['name']}: tilts out of line with their neighbours by more than {JUMP_WARN_A:g} Å: "
                   + ", ".join(f"{t:+.0f}°" for t in p["jumping"]) for p in per if p.get("jumping")]
                + [f"{p['name']}: the nominal tilt axis {p['psi_nominal']:.1f} deg is far from the one the images show "
                   f"({p['axis_images']['psi']:.1f} deg): aligned from that one; check the movies' orientation against "
                   "the mdoc (psi or psi + 180, the hand: " + p["axis_images"]["orientation"] + ")"
                   for p in per if p.get("axis_images", {}).get("used")]
                + [f"{p['name']}: tilt axis left at the nominal {p['psi']:.2f} deg ({p['psi_from']})" for p in per
                   if s.fit_psi and str(p.get("psi_from", "")).startswith("nominal") and "axis_consensus" not in p]
                + [f"{p['name']}: aligned again from the session's tilt axis {p['axis_consensus']['axis_deg']:.2f} deg "
                   f"({p['axis_consensus']['why']}); now {p['psi']:.2f} deg" for p in per if "axis_consensus" in p])
    note_angles(summ, angles)
    return summ
