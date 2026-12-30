# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Tilt-series alignment (tomo_align.py), image pieces: tilt images prepared and band-passed, sampling, the stretch
between two tilts, correlation peaks, patches and their match, landmark seeds, the soft window."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "tomo_align")          # (this file's code runs in tomo_align's namespace: modparts.include)

import math

import numpy as np
import torch
import torch.nn.functional as Fn

from . import gpu
from .tomo_io import rot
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


# --------------------------------------------------------------------------------------------- projection matching
def soft_window(h: int, w: int, frac: float, dev) -> torch.Tensor:
    """1 inside, cosine to 0 over frac of each side (taper() also removes the mean: of ones, everything)."""
    def e(n):
        r = torch.arange(n, device=dev, dtype=torch.float32)
        return torch.sin(0.5 * math.pi * torch.clamp(torch.minimum(r, n - 1 - r) / max(1.0, frac * n), max=1.0)) ** 2
    return e(h)[:, None] * e(w)[None, :]
