# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tomograms from aligned tilt series: weighted back-projection on the GPU (RELION 5 geometry), even / odd half
tomograms from the even / odd frame sums, optional CTF phase flip or deconvolution (Warp / IsoNet's Wiener-like
filter) at each tilt's local defocus: the tilted specimen plane's height changes the defocus across the image
(defocus_slope, rlnTomoHand), so the image is filtered at several defoci and blended pixel by pixel.

Geometry (RELION 5, tomo_io.tilt_matrices): a point X (Å, from the tomogram centre) is seen in tilt image t at
    x = [Rz(ZRot) Ry(YTilt) Rx(XTilt) X]_xy + (XShiftAngst, YShiftAngst)        (Å from the image centre, pixel n/2)
Every voxel is projected into every tilt and the filtered tilt images are sampled there (bilinear), slab by slab.
The input is any job holding a tilt series; a TomoCtfRefine / TomoPolish correction is reconstructed with its refined
shifts, image warp (each voxel's position in the tilt moved by the field), tilt rotations, defocus and left-out tilts
(CORRECTED_TILTS, tilt_corrections).

Weighting: each tilt is Fourier-binned to about the voxel size (exact Fourier downsampling; the image's own pixel
size per axis is kept, the projection maps Å to that pixel), edges tapered, multiplied by the ramp |k_perp|
perpendicular to the tilt axis (floored at 1 / thickness, the frequency spacing of the slab, so the lowest
frequencies are not lost) and a cosine roll-off to Nyquist (or lowpass_a).

    vol = reconstruct(images, apix_img, A, shifts_a, shape=(nz, ny, nx), apix=10.0)
"""
from __future__ import annotations

import math
import os
import time
from typing import ClassVar
from dataclasses import dataclass

import numpy as np
import torch

from . import gpu, scratch
from .engine import Optics, ctf_2d, gpu_free
from .preprocess import crop_half
from .project import logged


# ------------------------------------------------------------------------------------------------ images
def binned_size(n: int, apix: float, apix_out: float) -> int:
    """Even size of an axis of n pixels of apix Å Fourier-binned to about apix_out."""
    return max(2, int(round(n * apix / apix_out / 2)) * 2)


def bin_image(img: torch.Tensor, apix: float, apix_out: float) -> tuple[torch.Tensor, tuple[float, float]]:
    """Fourier binning of (ny, nx) to about apix_out: the half spectrum (norm="forward") and the pixel size (y, x)
    in Å (each axis exact: apix * n / n_out). The binned image's centre pixel (my // 2, mx // 2) is the input's
    (ny // 2, nx // 2), the tilt-image centre of the geometry (RELION 5's tilt-series geometry: pixel int(n / 2);
    tomo_extract.project_px). A Fourier crop keeps pixel 0, so the binned centre is the input's n / 2: for an odd axis
    the content is moved half an input pixel by a phase ramp (even axes: untouched). Without it the tomogram and the
    alignment of an odd-sized series lay half an input pixel from where extraction cuts (161 x 159 images at 10 Å:
    a point 4.6 / -6.3 Å off in the tomogram)."""
    ny, nx = img.shape
    my, mx = binned_size(ny, apix, apix_out), binned_size(nx, apix, apix_out)
    ft = torch.fft.rfft2(img.float(), norm="forward")
    if my <= ny and mx <= nx:
        ft = crop_half(ft, my, mx)
    else:                                            # finer than the image: zero-pad the spectrum
        out = ft.new_zeros(my, mx // 2 + 1)
        w = min(mx, nx) // 2 + 1
        if my <= ny:                                 # rows cropped: my / 2 from each end (my is even)
            top = bot = my // 2
        else:                                        # rows padded: every source row - an odd axis has one more
            top, bot = (ny + 1) // 2, ny // 2        # non-negative frequency than negative ones
        out[:top, :w], out[my - bot:, :w] = ft[:top, :w], ft[ny - bot:, :w]
        ft = out
    if ny % 2:                                       # exp(-2 pi i k d / my), d = my / (2 ny) binned pixels
        k = torch.fft.fftfreq(my, d=1.0 / my, device=ft.device)[:, None]
        ft = ft * torch.polar(torch.ones_like(k), -math.pi * k / ny)
    if nx % 2:
        k = torch.fft.rfftfreq(mx, d=1.0 / mx, device=ft.device)[None, :]
        ft = ft * torch.polar(torch.ones_like(k), -math.pi * k / nx)
    return ft, (apix * ny / my, apix * nx / mx)


def taper(img: torch.Tensor, frac: float = 0.05) -> torch.Tensor:
    """Mean-subtracted image with its edges rolled off to zero (cosine over frac of each side): no ramp-filter
    ringing from the edge of the field of view."""
    ny, nx = img.shape

    def w(n):
        r = torch.arange(n, device=img.device, dtype=torch.float32)
        e = torch.clamp(torch.minimum(r, n - 1 - r) / max(1.0, frac * n), max=1.0)
        return torch.sin(0.5 * math.pi * e) ** 2
    x = img - img.mean()
    return x * w(ny)[:, None] * w(nx)[None, :]


def freq_grid(ny: int, nx: int, py: float, px: float, dev):
    """Frequencies (1/Å) of an rfft2 grid of (ny, nx) pixels of (py, px) Å: ky (ny, 1), kx (1, nx//2+1)."""
    ky = torch.fft.fftfreq(ny, d=py, device=dev)[:, None]
    kx = torch.fft.rfftfreq(nx, d=px, device=dev)[None, :]
    return ky, kx


def ctf_image(ky, kx, du: float, dv: float, angle: float, optics: Optics) -> torch.Tensor:
    """RELION-convention CTF (engine.ctf_2d) on a frequency grid in 1/Å of any shape."""
    p = torch.tensor([[du, dv, angle, 0.0, 0.0, 1.0]], device=ky.device, dtype=torch.float32)
    return ctf_2d(p, optics, ky[:, 0], kx[0], 1.0)[0]


def deconv_filter(k, ctf, apix: float, strength: float = 1.0, falloff: float = 1.0, highpass_nyquist: float = 0.02):
    """The deconvolution filter (Wiener-like, CTF-based) of a tilt image at frequencies k (1/Å) for the given strength,
    falloff and high-pass.

    Tegunov & Cramer 2019: w = CTF / (CTF^2 + 1 / SNR), SNR(k) = 10^(3 strength) exp(-100 falloff q / apix) H(q),
    q = k / Nyquist (at most 1), H = 1 - cos(pi min(q / highpass_nyquist, 1)): 0 at k = 0, 2 from q = highpass_nyquist
    on (tests/data/cleanroom/deconv_filter.npz). SNR is floored at 1e-12, so the filter at k = 0 is ~ CTF x 1e-12."""
    work = torch.promote_types(torch.promote_types(k.dtype, ctf.dtype), torch.float32)   # (float16: no underflow)
    q = torch.clamp(k.to(work) * (2.0 * float(apix)), max=1.0)
    rise = 2.0 * torch.sin(0.5 * math.pi * torch.clamp(q / float(highpass_nyquist), max=1.0)) ** 2   # = 1 - cos
    snr = (10.0 ** (3.0 * float(strength))) * torch.exp(-100.0 * float(falloff) * q / float(apix)) * rise
    snr = snr.clamp_min(1e-12)
    c = ctf.to(work)
    return (c / (c * c + 1.0 / snr)).to(ctf.dtype)


@dataclass
class TiltFilter:
    """How each tilt image is weighted before back-projection."""
    thickness_a: float = 3000.0        # slab thickness: the ramp is floored at 1 / thickness
    lowpass_a: float = 0.0             # cosine roll-off from 1.25 x to this resolution (0: to Nyquist)
    ctf: str = "none"                  # none | flip (phase flip at the tilt's defocus) | deconv (Wiener-like)
    deconv_strength: float = 1.0
    deconv_falloff: float = 1.0
    weighting: str = "ramp"            # ramp (weighted back-projection) | none (simple back-projection) | sirt_like
                                       # (the ramp windowed as sirt_iterations SIRT iterations: sirt_like_filter)
    sirt_iterations: int = 10          # sirt_like: the number of SIRT iterations the window stands for
    local_defocus: bool = True         # ctf != none: the defocus of each strip parallel to the tilt axis (the tilted
                                       # specimen plane's height there, defocus_slope), not one for the whole image.
                                       # One simulated 60 deg tilt, 768 Å wide, beyond 8 Å: cc 0.74 -> 0.86 (wrong
                                       # hand 0.40). TS_01 half tomograms at 5 Å voxels: +0.001 .. +0.002 at
                                       # 20-10 Å for either hand (its high tilts, 90-120 e/Å^2, carry little
                                       # high-resolution signal): physically right, not measurable there
    dose_weight: bool = False          # tilts weighted by exp(-exposure / 2 Ne(k)) (normalised over the tilts at
                                       # every frequency: dose_filter; TomoReconstruct: on when the tilts have their
                                       # exposures). TS_01 half tomograms at 10 Å voxels, 40-30 / 25-20 Å: 0.243 ->
                                       # 0.260 / 0.125 -> 0.145; at 5 Å, 20-16 / 11-10 Å: 0.048 -> 0.058 /
                                       # 0.043 -> 0.049


def defocus_slope(A: np.ndarray, hand: float) -> np.ndarray:
    """Defocus change (Å per Å of image position, (T, 2) for x, y from the image centre) across tilt images of tilt
    matrices A (T, 3, 3): the specimen plane z = 0 seen at image position p has camera height
    z(p) = A[2, :2] A[:2, :2]^-1 p (p from the image centre: the CTF fits are of the image centre), and RELION's
    defocus there is the central defocus + hand x z (RELION 5's convention, Burt et al. 2024; rlnTomoHand)."""
    A = np.asarray(A, np.float64).reshape(-1, 3, 3)
    return float(hand) * np.einsum("ti,tij->tj", A[:, 2, :2], np.linalg.inv(A[:, :2, :2]))


def critical_exposure(k, kv: float = 300.0):
    """Grant & Grigorieff (2015) critical exposure (e/Å^2) at frequency k (1/Å), as preprocess.dose_weights (voltage:
    preprocess.exposure_voltage_factor)."""
    from .preprocess import exposure_voltage_factor
    ne = 0.245 * k.clamp_min(1e-4).pow(-1.665) + 2.81
    f = exposure_voltage_factor(kv)
    return ne if f == 1.0 else f * ne


def dose_filter(k: torch.Tensor, exposure: np.ndarray, kv: float = 300.0) -> torch.Tensor:
    """Per-tilt frequency weights (T, *k.shape) exp(-N_t / 2 Ne(k)) for exposures N_t (e/Å^2, each tilt's pre-exposure as
    RELION and the particles; a dose common to all tilts cancels in the scaling), scaled so that they average 1 over the
    tilts at every frequency: high-exposure tilts weigh less where radiation damage has taken their signal, the
    overall spectrum of the tomogram stays as it was."""
    ne = critical_exposure(k, kv)
    e = np.asarray(exposure, np.float64)
    e = torch.as_tensor(e - e.min(), dtype=torch.float32, device=k.device).view(-1, *[1] * k.dim())
    # (relative: the same weights, without exp underflowing at high exposure; subtracted in float64 on the host)
    q = torch.exp(-e / (2 * ne[None]))
    return q / q.mean(0, keepdim=True).clamp_min(1e-12)


def sirt_like_filter(nu, alpha: float, k: int):
    """Zeng (2012)'s windowed ramp: one filtered back-projection with this filter along each projection line equals
    k Landweber (SIRT-type) iterations x <- x + alpha_L A^T (p - A x) from x = 0, where A^T A has the transfer
    c / |nu| and alpha = c alpha_L: H_k(nu) = |nu| [1 - (1 - alpha / |nu|)^k], the sum of the iterations' geometric
    series (Zeng's Eq. 5 with the 1 / r point response of A^T A; IMOD's tilt FakeSIRTiterations documents the same
    form). One iteration is a plain back-projection (H = alpha), many tend to the ramp. The series diverges where
    |nu| < alpha / 2 (|1 - alpha / |nu|| > 1): |nu| is floored at alpha (there 1 - alpha / |nu| = 0, H = alpha), so H
    is finite everywhere, rises with |nu| and never exceeds the ramp. The equivalence holds where A^T A is
    shift-invariant, 1 / |nu|: with a missing wedge only inside the measured region (Zeng names limited angles as
    outside the method), so approximately (tests/test_tomo_sirt.py: 2D Landweber; scripts/sirt_eval.py: 3D SIRT)."""
    nu = torch.as_tensor(nu).abs().clamp_min(alpha)
    return nu * (1.0 - (1.0 - alpha / nu) ** int(k))


def sirt_alpha(thickness_a: float, cos_tilt: float = 1.0, range_rad: float = 1.0) -> float:
    """The window's alpha (1/Å) of one tilt for the usual SIRT normalisation (ASTRA, TomoPy: each ray's residual divided
    by its length through the slab, thickness / cos(tilt), each voxel's update by the number of tilts N): the
    normalised A^T A has the transfer cos(tilt) / (range x thickness x |k|) inside the measured region, range = N x the
    tilt step (radians), so alpha = cos(tilt) / (range x thickness); at most 1 / thickness (the ramp's floor converges
    in one iteration, and the window is stable down to that floor)."""
    t = max(float(thickness_a), 1.0)
    return min(1.0 / t, abs(float(cos_tilt)) / (max(float(range_rad), 1e-3) * t))


def tilts_without_ctf(ts_set, rows) -> np.ndarray:
    """(len(rows),) bool: the tilts (rows of ts_set.tilts) whose defocus U / V or astigmatism angle is not a number (a
    RELION star with an empty value) - in a series with CTF columns they would put NaN into images and maps."""
    rows = np.asarray(rows, np.int64)
    ok = np.ones(len(rows), bool)
    for c in ("defocus_u", "defocus_v", "defocus_angle"):
        ok &= np.isfinite(np.asarray(ts_set.column(c), np.float64)[rows])
    return ~ok


def no_ctf_why(ts_set, rows, bad) -> str:
    """For the refusals that name tilts without CTF values: " (N of them: ...)" when TomoMotionCtf's fit measured
    no defocus there (its ctf_failed column), else ""."""
    f = np.asarray(ts_set.column("ctf_failed", default=0.0), np.float64)[np.asarray(rows, np.int64)]
    n = int(((np.nan_to_num(f) > 0) & np.asarray(bad, bool)).sum())
    if not n:
        return ""
    return (f" ({n} of them: TomoMotionCtf's fit measured no defocus there - its log and warnings say why and what "
            "to change)")


def tilt_range(A: np.ndarray) -> tuple[np.ndarray, float]:
    """(|cos tilt| per tilt, angular range = N x the tilt step in radians) of tilt matrices A (T, 3, 3): the beam
    directions in the specimen frame, A[2, :], lie on a great circle about the tilt axis; their angles along it,
    sorted, give the step (median) and the extent."""
    A = np.asarray(A, np.float64).reshape(-1, 3, 3)
    d = A[:, 2, :]
    cos = np.abs(d[:, 2])
    if len(d) < 2:
        return cos, math.pi
    n = np.linalg.svd(d, full_matrices=True)[2][-1]                   # normal of the beam directions' great circle
    #                                                                   (full: with two tilts the thin SVD has no null row)
    u = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(u) < 1e-6:
        return cos, math.pi
    u /= np.linalg.norm(u)
    th = np.sort(np.arctan2(d @ u, d[:, 2]))
    step = float(np.median(np.diff(th)))
    return cos, float(min(math.pi, max(np.ptp(th) + step, 1e-3)))


def filter_tilt(img: torch.Tensor, apix: float, apix_out: float, z_rot_deg: float, f: TiltFilter,
                ctf: tuple | None = None, optics: Optics | None = None, slope=None,
                weight: torch.Tensor | None = None,
                sirt_alpha_a: float | None = None) -> tuple[torch.Tensor, tuple[float, float]]:
    """One tilt image binned to about apix_out and weighted for back-projection: (ny, nx) real image and its pixel
    size (y, x). ctf = (defocus_u, defocus_v, angle) for f.ctf != none, at the image centre; slope (2,) the defocus
    change per Å of image position (defocus_slope) for f.local_defocus: the image is filtered at the defocus of
    nodes spaced so that the CTF phase changes by at most pi / 4 between neighbours at the highest frequency kept,
    and the filtered images blended linearly by each pixel's defocus. weight: an extra frequency weight (dose).
    f.weighting sirt_like: the ramp times Zeng's window for f.sirt_iterations (sirt_like_filter) at sirt_alpha_a
    (1/Å, at most 1 / thickness; default 1 / thickness), on the ramp's scale (1 at its floor)."""
    ft, (py, px) = bin_image(taper(img.float()), apix, apix_out)
    ny = ft.shape[0]
    nx = 2 * (ft.shape[1] - 1)
    ky, kx = freq_grid(ny, nx, py, px, ft.device)
    k = torch.sqrt(ky ** 2 + kx ** 2)
    w = torch.ones_like(k)
    if f.weighting not in ("ramp", "none", "sirt_like"):
        raise ValueError(f"weighting: ramp, none or sirt_like, not {f.weighting!r}")
    if f.weighting in ("ramp", "sirt_like"):
        a = math.radians(z_rot_deg)                  # image direction perpendicular to the tilt axis: Rz(ZRot) x
        kp = (kx * math.cos(a) + ky * math.sin(a)).abs()
        th = max(f.thickness_a, 1.0)
        kp = kp.clamp_min(1.0 / th)
        if f.weighting == "sirt_like":
            al = min(float(sirt_alpha_a), 1.0 / th) if sirt_alpha_a else 1.0 / th
            w = sirt_like_filter(kp, al, max(1, int(f.sirt_iterations))) * th
        else:
            w = kp * th                              # 1 at the floor
    nyq = 0.5 / max(py, px)
    hi = 1.0 / f.lowpass_a if f.lowpass_a > 0 else nyq
    lo = 0.8 * hi
    roll = torch.where(k <= lo, torch.ones_like(k), 0.5 * (1 + torch.cos(math.pi * ((k - lo) / (hi - lo)).clamp(0, 1))))
    w = w * roll
    if weight is not None:
        w = w * weight
    w[0, 0] = 0.0                                    # the mean is set by taper() (0): no constant offset
    if f.ctf == "none" or ctf is None or optics is None:
        return torch.fft.irfft2(ft * w, s=(ny, nx), norm="forward"), (py, px)
    if f.ctf not in ("flip", "deconv"):
        raise ValueError(f"ctf: none, flip or deconv, not {f.ctf!r}")

    def ctf_filter(ddf):
        c = ctf_image(ky, kx, ctf[0] + ddf, ctf[1] + ddf, ctf[2], optics)
        return torch.sign(c) if f.ctf == "flip" else deconv_filter(k, c, max(py, px), f.deconv_strength,
                                                                    f.deconv_falloff)
    if not f.local_defocus or slope is None or not np.any(slope):
        return torch.fft.irfft2(ft * w * ctf_filter(0.0), s=(ny, nx), norm="forward"), (py, px)
    ys = (torch.arange(ny, device=ft.device, dtype=torch.float32) - ny // 2) * py
    xs = (torch.arange(nx, device=ft.device, dtype=torch.float32) - nx // 2) * px
    d = float(slope[0]) * xs[None, :] + float(slope[1]) * ys[:, None]            # defocus offset of every pixel
    d0, d1 = float(d.min()), float(d.max())
    step = 1.0 / (4 * optics.wavelength * hi * hi)   # pi lambda step k^2 = pi / 4 at the highest frequency
    n = int(min(64, max(1, math.ceil((d1 - d0) / step))))
    if n == 1:
        return torch.fft.irfft2(ft * w * ctf_filter(0.5 * (d0 + d1)), s=(ny, nx), norm="forward"), (py, px)
    nodes = np.linspace(d0, d1, n + 1)
    h = nodes[1] - nodes[0]
    out = torch.zeros((ny, nx), device=ft.device)
    for dn in nodes:                                 # partition of unity: hat functions of the pixel's defocus
        b = (1 - (d - float(dn)).abs() / h).clamp_min(0)
        out += b * torch.fft.irfft2(ft * w * ctf_filter(float(dn)), s=(ny, nx), norm="forward")
    return out, (py, px)


# ------------------------------------------------------------------------------------------- back-projection
WARP_MAP = 33                            # a tilt's image warp sampled on this many points per side (a smooth spline)


def warp_maps(warps, warp_shape: tuple, apix_img: float, dev):
    """Per tilt the displacement map (2, WARP_MAP, WARP_MAP) Å of its image warp (tomo_warp field (n, V) or None)
    over the tilt image (warp_shape pixels at apix_img), or None; and the image's half extent (x, y) in Å."""
    from .tomo_warp import evaluate
    ny, nx = warp_shape
    gx, gy = np.linspace(0, nx - 1, WARP_MAP), np.linspace(0, ny - 1, WARP_MAP)
    Y, X = np.meshgrid(gy, gx, indexing="ij")
    xy = np.c_[X.reshape(-1), Y.reshape(-1)]
    out = []
    for f in warps:
        if f is None:
            out.append(None)
            continue
        d = evaluate(f, xy, warp_shape).reshape(WARP_MAP, WARP_MAP, 2)
        out.append(torch.as_tensor(np.moveaxis(d, -1, 0)[None], dtype=torch.float32, device=dev))
    return out, ((nx - 1) / 2 * apix_img, (ny - 1) / 2 * apix_img, (nx // 2 - (nx - 1) / 2) * apix_img,
                 (ny // 2 - (ny - 1) / 2) * apix_img)


def backproject(images: list[torch.Tensor], pix: list[tuple[float, float]], A: np.ndarray, shifts_a: np.ndarray,
                shape: tuple[int, int, int], apix: float, device=None, offset_a=(0.0, 0.0, 0.0),
                log=None, warps=None) -> np.ndarray:
    """Sum over tilts of the (filtered) images sampled at every voxel's projection: (nz, ny, nx) float32 on the host,
    divided by the number of tilts. images[t] (h, w) of pix[t] = (py, px) Å; A (T, 3, 3) tilt matrices; shifts_a
    (T, 2) Å; voxel (iz, iy, ix) at X = ((ix - nx/2), (iy - ny/2), (iz - nz/2)) apix + offset_a (x, y, z) Å.
    warps: (maps, extent) of warp_maps: each tilt's image position moved by its warp, [A X]_xy + s + d([A X]_xy + s)."""
    dev = device or gpu.default()
    nz, ny, nx = shape
    T = len(images)
    out = np.zeros(shape, np.float32)
    xs = (torch.arange(nx, device=dev, dtype=torch.float32) - nx // 2) * apix + float(offset_a[0])
    ys = (torch.arange(ny, device=dev, dtype=torch.float32) - ny // 2) * apix + float(offset_a[1])
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    At = torch.as_tensor(np.asarray(A, np.float32), device=dev)
    st = torch.as_tensor(np.asarray(shifts_a, np.float32), device=dev)
    ims = [im.to(dev, torch.float32)[None, None] for im in images]
    per = ny * nx * 4 * 5                            # grid (2) + output + accumulator + temporaries per slice
    slab = max(1, min(nz, int(0.5 * gpu_free(dev) / per) if gpu.is_gpu(dev) else 16))
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        Z = ((torch.arange(z0, z1, device=dev, dtype=torch.float32) - nz // 2) * apix + float(offset_a[2]))
        acc = torch.zeros((z1 - z0, ny, nx), device=dev)
        for t in range(T):
            h, w = ims[t].shape[-2:]
            py, px = pix[t]
            a = At[t]
            qx = (a[0, 0] * X + a[0, 1] * Y + st[t, 0])[None] + a[0, 2] * Z[:, None, None]
            qy = (a[1, 0] * X + a[1, 1] * Y + st[t, 1])[None] + a[1, 2] * Z[:, None, None]
            if warps is not None and warps[0][t] is not None:
                hx, hy, ox, oy = warps[1]
                gq = torch.stack([(qx + ox) / hx, (qy + oy) / hy], -1).reshape(1, -1, nx, 2)
                d = torch.nn.functional.grid_sample(warps[0][t], gq, mode="bilinear", padding_mode="border",
                                                    align_corners=True).reshape(2, *qx.shape)
                qx, qy = qx + d[0], qy + d[1]
                del gq, d
            u = qx / px + w // 2
            v = qy / py + h // 2
            g = torch.stack([2 * u / (w - 1) - 1, 2 * v / (h - 1) - 1], -1).reshape(1, -1, nx, 2)
            acc += torch.nn.functional.grid_sample(ims[t], g, mode="bilinear", padding_mode="zeros",
                                                   align_corners=True).reshape(z1 - z0, ny, nx)
            del u, v, g, qx, qy
        out[z0:z1] = (acc / T).cpu().numpy()
        del acc
        if log is not None and nz > slab:
            from .multigpu import unit_progress
            if not unit_progress(log, z1 / nz, f"{nz} slices", "[tomo]"):
                log(f"[tomo] slices {z0}-{z1} of {nz}")
    return out


def reconstruct(images, apix_img: float, A: np.ndarray, shifts_a: np.ndarray, shape: tuple[int, int, int],
                apix: float, z_rot_deg=None, filt: TiltFilter | None = None, ctfs=None, optics: Optics | None = None,
                device=None, offset_a=(0.0, 0.0, 0.0), log=None, hand: float = -1.0, exposure=None, warps=None,
                warp_shape=None) -> np.ndarray:
    """Weighted back-projection of tilt images (a list of 2D arrays / tensors, or callables returning one, read one
    at a time) at apix_img Å; A (T, 3, 3), shifts_a (T, 2) Å, z_rot_deg (T,) tilt-axis angle per tilt for the ramp
    (default: from A), ctfs (T, 3) defocus u, v, angle (image centre) for a CTF filter, hand (rlnTomoHand) for its
    local defocus, exposure (T,) e/Å^2 (pre-exposure of each tilt) for filt.dose_weight, warps (T,) each tilt's image
    warp (tomo_warp (n, V) or None) over tilt images of warp_shape (ny, nx) pixels. Returns (nz, ny, nx) float32."""
    dev = device or gpu.default()
    filt = filt or TiltFilter()
    T = len(images)
    if z_rot_deg is None:
        z_rot_deg = [math.degrees(math.atan2(A[t][1, 0], A[t][0, 0])) for t in range(T)]
    slopes = defocus_slope(A, hand) if ctfs is not None and filt.local_defocus else None
    if filt.dose_weight and exposure is None:
        raise ValueError("dose_weight needs the tilts' exposure")
    ims, pix = [], []
    dw = None
    alphas = [None] * T
    if filt.weighting == "sirt_like":                # SIRT's normalisation per tilt: sirt_alpha
        cos, rng = tilt_range(A)
        alphas = [sirt_alpha(filt.thickness_a, c, rng) for c in cos]
    for t in range(T):
        im = images[t]() if callable(images[t]) else images[t]
        im = torch.as_tensor(np.asarray(im, np.float32) if not torch.is_tensor(im) else im, device=dev)
        if filt.dose_weight:
            ny, nx = (binned_size(n, apix_img, apix) for n in im.shape)
            if dw is None or dw.shape[1:] != (ny, nx // 2 + 1):
                ky, kx = freq_grid(ny, nx, apix_img * im.shape[0] / ny, apix_img * im.shape[1] / nx, dev)
                dw = dose_filter(torch.sqrt(ky ** 2 + kx ** 2), exposure,
                                 optics.voltage_kv if optics is not None else 300.0)
        x, p = filter_tilt(im, apix_img, apix, float(z_rot_deg[t]), filt,
                           None if ctfs is None else tuple(float(v) for v in ctfs[t]), optics,
                           None if slopes is None else slopes[t], None if dw is None else dw[t], alphas[t])
        ims.append(x)
        pix.append(p)
        del im
    wm = None
    if warps is not None and any(f is not None for f in warps):
        wm = warp_maps(warps, tuple(warp_shape), apix_img, dev)
    return backproject(ims, pix, A, shifts_a, shape, apix, dev, offset_a, log, wm)


# ------------------------------------------------------------------------------------------- forward projection
def project_volume(vol, apix: float, A: np.ndarray, shifts_a: np.ndarray, image_shape: tuple[int, int],
                   apix_img: float | None = None, device=None, step: float = 1.0) -> np.ndarray:
    """Line integrals of a volume (nz, ny, nx) at apix Å through tilt geometries A (T, 3, 3), shifts_a (T, 2): images
    (T, h, w) at apix_img (default apix), each pixel x the sum along the beam of the volume at A^T (x - s, w) - the
    model tomo_reconstruct inverts (simulated tilt series, reprojections)."""
    dev = device or gpu.default()
    apix_img = apix_img or apix
    v = torch.as_tensor(np.asarray(vol, np.float32), device=dev)[None, None]
    nz, ny, nx = v.shape[-3:]
    h, w = image_shape
    depth = math.sqrt(nx ** 2 + ny ** 2 + nz ** 2) * apix
    nw = int(math.ceil(depth / (step * apix)))
    ws = (torch.arange(nw, device=dev, dtype=torch.float32) - nw // 2) * step * apix
    us = (torch.arange(w, device=dev, dtype=torch.float32) - w // 2) * apix_img
    vs = (torch.arange(h, device=dev, dtype=torch.float32) - h // 2) * apix_img
    out = np.zeros((len(A), h, w), np.float32)
    rows = max(1, int(2e7 // (nw * w)))
    for t in range(len(A)):
        a = torch.as_tensor(np.asarray(A[t], np.float32), device=dev)
        s = torch.as_tensor(np.asarray(shifts_a[t], np.float32), device=dev)
        for r0 in range(0, h, rows):
            V, U = torch.meshgrid(vs[r0:r0 + rows], us, indexing="ij")
            q = torch.stack([(U - s[0])[..., None].expand(-1, -1, nw), (V - s[1])[..., None].expand(-1, -1, nw),
                             ws.expand(V.shape[0], w, nw)], -1)                       # camera frame (Å)
            X = q @ a                                                                 # A^T q: specimen frame
            g = torch.stack([(X[..., 0] / apix + nx // 2) / ((nx - 1) / 2) - 1,
                             (X[..., 1] / apix + ny // 2) / ((ny - 1) / 2) - 1,
                             (X[..., 2] / apix + nz // 2) / ((nz - 1) / 2) - 1], -1)
            smp = torch.nn.functional.grid_sample(v, g[None], align_corners=True, padding_mode="zeros")
            out[t, r0:r0 + V.shape[0]] = (smp[0, 0].sum(-1) * step * apix).cpu().numpy()
    return out


# ------------------------------------------------------------------------------------------- TomoReconstruct job
@dataclass
class TomoReconstructSettings:
    apix: float = 10.0                  # voxel size (Å): tomograms for looking and picking are binned
    thickness_a: float = 3000.0         # slab thickness (Å) around the alignment's centre (the landmarks' mean height)
    size_a: tuple = ()                  # (x, y) extent in Å; empty: the tilt images' field of view (field)
    field: str = "axis"                 # size_a empty: axis = the tilt images' extents in the tomogram's frame (the
                                        # tilt axis along y: width and height swapped when the axis lies nearer the
                                        # images' x, field_of_view); image = the images' (x, y) as they are (jobs
                                        # made before settings version 2: a rectangular detector with the axis near
                                        # 90 deg lost the field along the axis)
    z_offset_a: float = 0.0             # moves the slab's centre in z (Å)
    halves: bool = True                 # also the even / odd half tomograms (from the even / odd frame sums, where
                                        # the tilt images have them): for denoising and a resolution check
    half_split: str = "frames"          # frames: the halves from the even / odd frame sums; tilts: from the even /
                                        # odd tilts in angle order (for tilt series without frames, e.g. stacks). Tilt
                                        # halves have the same missing wedge but share signal only below the frequency
                                        # where neighbouring tilts' planes stop overlapping, ~1 / (specimen thickness x
                                        # twice the tilt step): beyond it they hold different planes (EMPIAR-10045 at
                                        # 10 Å: the halves' FRC 100-21 Å -0.0004), not one signal with independent noise
    ctf: str = "none"                   # none | flip (phase flip at each tilt's defocus) | deconv (Wiener
                                        # deconvolution after Tegunov & Cramer 2019 and Liu et al. 2022: higher contrast
                                        # for looking and picking)
    deconv_strength: float = 1.0        # deconv: 10^(3 x strength) is the SNR at low resolution
    deconv_falloff: float = 1.0         # deconv: how fast the assumed SNR falls with resolution
    lowpass_a: float = 0.0              # low-pass (Å) on top of the roll-off to Nyquist (0: none)
    weighting: str = "sirt_like"        # ramp (weighted back-projection) | sirt_like (the ramp windowed so that one
                                        # back-projection gives the look of sirt_iterations SIRT iterations, Zeng 2012:
                                        # low frequencies as the ramp, finer detail damped - more contrast, less
                                        # noise; approximate with a missing wedge) | none (simple back-projection).
                                        # For looking, segmenting and picking (TomoPick's cutoff auto is its null
                                        # cut-off here; EMPIAR-10988 TS_026 ribosomes, best F1 0.649 vs ramp 0.589);
                                        # TomoExtract reads the tilt images, so subtomogram averaging is unaffected.
                                        # Deposited CZ portal tomograms look SIRT-like: 11 public series at 10 Å, the
                                        # same tilts under the deposited alignment, share of the 600-25 Å power in
                                        # 600-200 Å deposited 0.008-0.090, ramp 0.002-0.050 (1.8-12x less), ribosome
                                        # contrast-to-noise at the annotated picks 1.2-4.0x less; of the sirt_like
                                        # iterations tried (10/30/100 on 8, 5/10/20 on 3) 20 / 30 / 100 the closest on
                                        # 3 / 3 / 5 series by both measures (5 of them between that count and the
                                        # ramp). Not the alignment (TomoAlign's: the same shares and contrast), the
                                        # ramp's floor (1 / 500 Å: 0.0020-0.0032 -> 0.0056-0.0078, 3 series) or CTF
                                        # flip: the ramp itself.
                                        # Default sirt_like 30 (not ramp): picking on the same tilts, 12
                                        # public series with annotated ribosomes (deposited alignment, 10 Å, picks
                                        # within 140 Å, best F1 over the threshold), ramp -> sirt_like 30: template
                                        # matching -0.007 .. +0.105 (better on 10 of 12), the pretrained network
                                        # -0.037 .. +0.072 (9 of 12), blob +0.034 .. +0.240 (12 of 12); the 5 lower
                                        # values within the F1's binomial spread (72-451 annotations). Reconstruction
                                        # and template-matching times unchanged
    sirt_iterations: int = 30           # sirt_like: the SIRT iterations it stands for (more: closer to the ramp;
                                        # the usual SIRT normalisation, sirt_alpha). 30: deposited tomograms' look (20 -
                                        # 100 closest) and picking as good as 10 (template / pretrained best F1 within
                                        # 0.032 of 10 on the 11 series with both)
    dtype: str = "float16"              # tomograms on disk: float16 (half the space) or float32
    exclude_series: tuple[str, ...] = () # whole tilt series left out, by name or pattern (TS_046, NAV_*): shown and
                                        # passed on as not aligned (no tomogram)
    gpus: str = "auto"                  # "auto": one free GPU; "any:n" / "all" / "0,2": the tilt series shared among
                                        # them, one at a time on each (multigpu.map_devices; the same tomograms)
    erase_gold: str = "off"             # gold fiducials erased from the tilts before back-projection (goldmask): off,
                                        # auto (where TomoAlign's gold check passes on the tilt nearest 0 deg), on.
                                        # Each bead is found as a 3D point (the same dark round disk in every tilt) and
                                        # its disk, fringe included, filled with noise of its surroundings in every tilt
                                        # it projects into: no streaks in the tomogram. The raw tilts are kept; the
                                        # marks go with the tilt series (TomoExtract's own erase_gold can erase them
                                        # too). Off by default: no measured gain at 1.8x the time with halves (HIV, 3
                                        # series: 41.6 -> 75.8 s) - template-matching scores at RELION's particles
                                        # unchanged (ratio 0.997 - 1.000), no pick within a bead diameter of a bead
                                        # either way; MembraneSegment 15 of 28 annotated shells either way (26 of 28
                                        # with its own bead mask off; raw: 23, with 18 more membranes elsewhere); the
                                        # halves' cc 60-20 Å 0.357 -> 0.256 (the beads' streaks are shared by both
                                        # halves; also 250 Å from any bead 0.32 -> 0.26). Gold-free lamellae
                                        # (EMPIAR-10988, -11983) with on: nothing erased
    gold_nm: float = 10.0               # gold bead diameter (nm)

    VERSION: ClassVar[int] = 2          # 2: field (jobs before it: image, the box they were made with)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        p = dict(params)
        if from_version < 2:
            p.setdefault("field", "image")
        return p


def tomo_reconstruct_job(project, tilts, s: TomoReconstructSettings, label: str = ""):
    from .jobspec import params_of
    from .tomojobs import ensure_types
    ensure_types()
    j = project.job(tilts)
    if s.ctf not in ("none", "flip", "deconv"):
        raise ValueError("ctf: none, flip or deconv")
    if s.half_split not in ("frames", "tilts"):
        raise ValueError("half_split: frames or tilts")
    if s.weighting not in ("ramp", "sirt_like", "none"):
        raise ValueError("weighting: ramp, sirt_like or none")
    if s.weighting == "sirt_like" and int(s.sirt_iterations) < 1:
        raise ValueError("sirt_iterations: at least 1")
    if s.erase_gold not in ("off", "auto", "on"):
        raise ValueError("erase_gold: off, auto or on")
    return project.new_job("TomoReconstruct", dict(params_of(s), tilts=j.id), [j],
                           label or f"{s.apix:g}apx" + (f"_{s.ctf}" if s.ctf != "none" else "")
                           + (f"_sirt{int(s.sirt_iterations)}" if s.weighting == "sirt_like" else ""))


def tilt_filter_of(s: TomoReconstructSettings) -> TiltFilter:
    """The tilt filter of a TomoReconstruct job's settings (dose weighting is set per series from its exposures)."""
    return TiltFilter(thickness_a=s.thickness_a, lowpass_a=s.lowpass_a, ctf=s.ctf, deconv_strength=s.deconv_strength,
                      deconv_falloff=s.deconv_falloff, dose_weight=True, weighting=getattr(s, "weighting", "ramp"),
                      sirt_iterations=int(getattr(s, "sirt_iterations", 10)))


def half_correlation(h1: np.ndarray, h2: np.ndarray, apix: float, lo_a: float = 60.0, hi_a: float = 20.0,
                     margin: float = 0.15) -> float:
    """Correlation of two half tomograms between lo_a and hi_a (central region, without `margin` of each side)."""
    sl = tuple(slice(int(margin * n), n - int(margin * n)) for n in h1.shape)

    def band(v):
        v = np.asarray(v[sl], np.float32)
        f = np.fft.rfftn(v)
        k = np.sqrt(np.fft.fftfreq(v.shape[0], apix)[:, None, None] ** 2 + np.fft.fftfreq(v.shape[1], apix)[None, :, None] ** 2
                    + np.fft.rfftfreq(v.shape[2], apix)[None, None, :] ** 2)
        f *= (k >= 1 / lo_a) & (k <= 1 / hi_a)
        return np.fft.irfftn(f, v.shape, axes=(0, 1, 2))
    a, b = band(h1), band(h2)
    return float((a * b).sum() / (np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())))


def _spectral_half_correlation(
    a: np.ndarray, b: np.ndarray, apix: float, dev: torch.device | str, lo_a: float = 60.0, hi_a: float = 20.0,
) -> float:
    """Parseval correlation of two cropped real volumes. Count omitted conjugates twice."""
    d, h, w = a.shape

    def spectrum(x: np.ndarray) -> torch.Tensor:
        return torch.fft.rfftn(torch.as_tensor(x, device=dev, dtype=torch.float64))

    fa, fb = spectrum(a), spectrum(b)
    # Use NumPy frequency bins as in half_correlation, including both band edges.
    kz, ky, kx = (torch.as_tensor(freq ** 2, device=dev) for freq in
                  (np.fft.fftfreq(d, apix), np.fft.fftfreq(h, apix), np.fft.rfftfreq(w, apix)))
    weights = torch.full_like(kx, 2.)
    weights[0] = 1.
    if w % 2 == 0:
        weights[-1] = 1.
    sums = torch.zeros(5, dtype=torch.float64, device=dev)
    # Bound the scratch arrays independently of volume depth.
    step = max(1, (1 << 20) // (h * len(kx)))
    for start in range(0, d, step):
        z = slice(start, start + step)
        k = (kz[z, None, None] + ky[None, :, None] + kx).sqrt_()
        scale = ((k >= 1 / lo_a) & (k <= 1 / hi_a)) * weights
        for j, (x, y) in enumerate(((fa, fb), (fa, fa), (fb, fb))):
            product = (x[z].conj() * y[z]).real
            sums[j] += (product * scale).sum()
            if j:
                sums[j + 2] += (product * weights).sum()
    # Near-empty bands are sensitive to leakage from stronger frequencies.
    # Signal the caller to use the original transform in this case.
    cross, aa, bb, total_a, total_b = sums.tolist()
    if aa <= 1e-6 * total_a or bb <= 1e-6 * total_b:
        return float("nan")
    return cross / math.sqrt(aa * bb)


def _reported_half_correlation(h1: np.ndarray, h2: np.ndarray, apix: float, dev: torch.device | str) -> float:
    """Only the job's three-decimal summary uses the spectral shortcut."""
    center = tuple(slice(int(.15 * n), n - int(.15 * n)) for n in h1.shape)
    a, b = h1[center], h2[center]
    if (str(dev).split(":")[0] == "cuda" and not gpu.is_rocm() and a.size >= 1 << 20
            and a.size * 64 <= gpu_free(dev)):
        try:
            score = _spectral_half_correlation(a, b, apix, dev)
            # FFT and reduction order can change the last digits. Recheck
            # near a rounding boundary or for a degenerate band.
            if math.isfinite(score) and abs(score - round(score, 3)) < 0.000498:
                return round(score, 3)
        except gpu.OutOfMemoryError:
            pass
    return round(half_correlation(h1, h2, apix), 3)


# tilt series that correct another one from a subtomogram refinement (TomoCtfRefine, TomoPolish: tomo_ctfrefine). Their
# tilt series holds the corrected values in the same columns and files as any other - per-tilt shifts (x / y_shift_a,
# warp mean included), image warp (warp_n, warp_x0.. / warp_y0..: tomo_warp, applied in backproject as TomoExtract
# moves particle positions), tilt rotations (x_tilt / y_tilt / z_rot), defocus and astigmatism (defocus_u / _v /
# _angle, with the extraction's hand), tilts left out (enabled) and re-summed tilt images (frame_motion: the series'
# files) - so the reconstruction is the same code for every input; tilt_corrections only says what the tomogram took
# from them. (A TomoAlign made on such a series aligns it again - its own shifts, its own warp: no note.)
CORRECTED_TILTS = ("TomoCtfRefine", "TomoPolish")


def _changed(t, col, rows, tol=1e-6) -> int:
    """Tilts among rows whose column col (a correction's record: polish_dx_a, ctf_refine_delta_a ...) is non-zero."""
    if col not in t:
        return 0
    v = np.nan_to_num(np.asarray(t[col], np.float64)[rows])
    return int((np.abs(v) > tol).sum())


def tilt_corrections(project, tilts_job, src, s) -> dict | None:
    """What a tomogram made from a corrected tilt series (CORRECTED_TILTS) takes from it, and what it does not, from
    the corrections the series records (TomoPolish's polish_* columns, TomoCtfRefine's ctf_refine_* columns, warp_n,
    frame_model: also an earlier correction the series descends from), counted over the tilts of the series this job
    reconstructs (aligned, not left out): a dict for the summary (source, type, applied, not_applied), None for any
    other input."""
    if tilts_job.type not in CORRECTED_TILTS:
        return None
    t = src.tilts
    ts = np.asarray(t["ts"])
    made = [i for i, ser in enumerate(src.series) if ser.get("aligned")]
    en = np.asarray(t["enabled"], bool) if "enabled" in t else np.ones(len(ts), bool)
    inside = np.isin(ts, made)
    rows = np.flatnonzero(inside & en)
    applied, not_applied = [], []
    n = max(_changed(t, "polish_dx_a", rows), _changed(t, "polish_dy_a", rows))
    if n:
        applied.append(f"per-tilt shift corrections on {n} tilts")
    n = max(_changed(t, c, rows) for c in ("polish_wx_deg", "polish_wy_deg", "polish_wz_deg"))
    if n:
        applied.append(f"tilt rotations on {n} tilts")
    n = int((np.asarray(t["warp_n"])[rows] > 0).sum()) if "warp_n" in t else 0
    if n:
        applied.append(f"image warp on {n} tilts (each voxel's position in the tilt moved by the field, as an "
                       f"extraction moves particle positions)")
    n = int((np.asarray(t["frame_model"])[rows] >= 1).sum()) if "frame_model" in t else 0
    if n:
        applied.append(f"re-summed tilt images of {n} tilts (frame motion)")
    k = int(((~en) & inside).sum())
    if k:
        applied.append(f"{k} tilts the series leaves out")
    ddf = np.zeros(len(ts), bool)
    for c in ("ctf_refine_delta_a", "ctf_refine_astig_a", "polish_ddf_a"):
        if c in t:
            ddf |= np.abs(np.nan_to_num(np.asarray(t[c], np.float64))) > 1e-6
    ndf = int(ddf[rows].sum())
    astig = _changed(t, "ctf_refine_astig_a", rows) > 0
    what = "refined defocus" + (" and astigmatism" if astig else "") + f" on {ndf} tilts"
    if ndf and s.ctf != "none":
        applied.append(f"{what} (ctf {s.ctf})")
    elif ndf:
        not_applied.append(f"{what}: ctf is none (flip or deconv uses it)")
    sc = np.asarray(t["ctf_scale"], np.float64)[rows] if "ctf_scale" in t else np.ones(0)
    if _changed(t, "ctf_bfactor", rows) or np.any(np.isfinite(sc) & (np.abs(sc - 1) > 1e-6)):
        not_applied.append("per-tilt amplitude scales / B-factors (ctf_scale, ctf_bfactor): weights of subtomogram "
                           "averaging, not of a tomogram")
    if tilts_job.params.get("motion") or _changed(t, "motion_rms_a", rows):
        not_applied.append("per-particle motion: it moves particles, not tilt images (TomoExtract cuts at it)")
    if not applied:
        applied.append("no per-tilt correction recorded in the series: reconstructed as its alignment")
    return dict(source=tilts_job.name, type=tilts_job.type, applied=applied, not_applied=not_applied)


def field_of_view(nx: int, ny: int, apix: float, z_rot_deg, rule: str = "axis") -> tuple:
    """A tomogram's default (x, y) extent in Å from its tilt images (nx x ny pixels of apix Å). The tomogram's frame
    has the tilt axis along y, and a tilt image is that frame turned by its in-plane angle ZRot (x_image = Rz(ZRot)
    x_tomogram at tilt 0): with the axis near the image's x (ZRot nearer +-90 deg than 0 / 180) the image's width
    lies along the tomogram's y. rule "axis": the image's extents, swapped then; "image": (nx, ny) as they are - a
    K3 series (5760 x 4092) with the axis at 86.9 deg got a 1440 x 1024 tomogram where the data cover 1024 x 1440:
    29 % of the field along the axis cut off and empty wings across it (EMPIAR-13735 Train-A549-Mito-Nu; square
    detectors are the same either way)."""
    a = np.radians(np.asarray(z_rot_deg, np.float64).reshape(-1))
    a = a[np.isfinite(a)]
    turned = rule != "image" and len(a) > 0 and float(np.mean(np.abs(np.sin(a)))) > float(np.mean(np.abs(np.cos(a))))
    return (ny * apix, nx * apix) if turned else (nx * apix, ny * apix)


def _reconstruct_series(project, job, s, src, i: int, filt, dev, log=print) -> dict:
    """Series i's tomogram (and its halves) on dev, written: {info (None: not made), tomo, per, warnings, vol}."""
    from .tomo_align import mic_apix
    ser = src.series[i]
    warnings = []
    if not ser.get("aligned"):                       # (TomoAlign leaves a series it cannot align unaligned)
        warnings.append(f"{ser['name']}: not aligned - no tomogram")
        log(f"[{job.name}] {ser['name']}: not aligned - left out")
        return dict(info=None, warnings=warnings)
    rows, A, sh = src.geometry(i)
    apix_img = mic_apix(project, src, i)
    shp = ser.get("shape")
    if not shp:
        import mrcfile
        with mrcfile.open(src.file(project, i, "micrograph", rows[0]), header_only=True, permissive=True) as m:
            shp = [int(m.header.ny), int(m.header.nx)]
    size = tuple(float(v) for v in s.size_a) if s.size_a else \
        field_of_view(shp[1], shp[0], apix_img, src.column("z_rot")[rows], getattr(s, "field", "axis"))
    shape = (max(2, int(round(s.thickness_a / s.apix / 2)) * 2), int(round(size[1] / s.apix / 2)) * 2,
             int(round(size[0] / s.apix / 2)) * 2)
    ctfs = None
    if s.ctf != "none":
        if not ser.get("ctf"):
            raise ValueError(f"{ser['name']}: ctf={s.ctf} needs the tilts' CTF (TomoMotionCtf or a RELION CtfFind star)")
        bad = tilts_without_ctf(src, rows)
        if bad.any():
            raise ValueError(f"{ser['name']}: ctf={s.ctf}, but {int(bad.sum())} tilts have no CTF values (tilt angles "
                             f"{', '.join(f'{a:g}' for a in np.asarray(src.tilts['tilt_deg'])[rows][bad][:6])})"
                             f"{no_ctf_why(src, rows, bad)}: leave "
                             f"them out (TomoAlign exclude), give their defocus, or set ctf none")
        ctfs = np.c_[src.column("defocus_u")[rows], src.column("defocus_v")[rows], src.column("defocus_angle")[rows]]
    optics = Optics(ser["kv"], ser["cs_mm"], ser["amp_contrast"])
    z_rot = src.column("z_rot")[rows]
    exposure = src.column("pre_exposure")[rows]          # RELION's convention, as the particles (dose_filter: relative)
    filt.dose_weight = bool(np.isfinite(exposure).all() and np.ptp(exposure) > 0)
    kinds = [("micrograph", "", None)]
    have_halves = all(k in ser.get("files", {}) and all(ser["files"][k][int(np.flatnonzero(src.rows(i) == r)[0])]
                                                        for r in rows) for k in ("even", "odd"))
    split = getattr(s, "half_split", "frames")
    if s.halves and split == "tilts" and len(rows) < 4:
        warnings.append(f"{ser['name']}: {len(rows)} tilts - too few to split into even / odd tilt halves")
    if s.halves and split == "tilts" and len(rows) >= 4:
        order = np.argsort(np.asarray(src.tilts["tilt_deg"])[rows], kind="stable")   # every other tilt by angle
        kinds += [("micrograph", "_half1", np.sort(order[0::2])), ("micrograph", "_half2", np.sort(order[1::2]))]
    elif s.halves and have_halves and split != "tilts":
        kinds += [("even", "_half1", None), ("odd", "_half2", None)]
    elif s.halves and split != "tilts":
        warnings.append(f"{ser['name']}: no even / odd tilt images - no half tomograms (half_split tilts makes "
                        "them from the even / odd tilts)")
    paths = [os.path.join(job.data_path, "Tomograms", f"{ser['name']}{suf}.mrc") for _, suf, _ in kinds]
    disk, host = tomogram_bytes(shape, s.dtype, len(kinds), paths)
    have = _host_room()
    if host > have:
        raise ValueError(f"{ser['name']}: the tomogram{'s' if len(kinds) > 1 else ''} of {shape[2]} x {shape[1]} x "
                         f"{shape[0]} voxels need about {host / 1e9:.1f} GB of memory and {have / 1e9:.1f} GB is "
                         "available: reconstruct at a larger apix, a smaller thickness_a or size_a"
                         + (", or with halves off" if len(kinds) > 1 else ""))
    from . import hostmem
    with scratch.promise(job.data_path, disk, f"the tomograms of {ser['name']} in {job.name}",
                         "free space on that disk, or reconstruct at a larger apix, a smaller thickness_a"
                         + (" or with halves off" if len(kinds) > 1 else "")):
        tok = hostmem.reserve(host, f"tomograms of {ser['name']}")
        try:
            return _reconstruct_kinds(project, job, s, src, i, ser, rows, A, sh, apix_img, shp, shape, ctfs, optics,
                                      z_rot, exposure, kinds, paths, filt, dev, warnings, log)
        finally:
            hostmem.release(tok)


def tomogram_bytes(shape, dtype: str, n_kinds: int, paths=()) -> tuple[int, int]:
    """(disk, host memory) bytes of a series' tomograms: n_kinds volumes of shape at dtype on disk, less the files at
    paths they replace; in memory every volume held as float32 until the series is done, with the halves' band
    correlation (about 11 bytes a voxel, measured) or a float16 copy for the write (2) on top."""
    v = int(np.prod([int(x) for x in shape]))
    per = 2 if str(dtype) == "float16" else 4
    old = sum(os.path.getsize(p) for p in paths if os.path.isfile(p))
    return max(0, n_kinds * (v * per + 1024) - old), v * (4 * n_kinds + (11 if n_kinds > 1 else 2))


def _host_room() -> float:
    from .engine import _host_available
    return _host_available()


def _reconstruct_kinds(project, job, s, src, i, ser, rows, A, sh, apix_img, shp, shape, ctfs, optics, z_rot, exposure,
                       kinds, paths, filt, dev, warnings, log) -> dict:
    out = {}
    t0 = time.time()
    from . import goldmask
    mode = getattr(s, "erase_gold", "off")
    ser.pop("gold", None)                            # (an input's record: this job's tomograms decide it again)
    if mode != "off":
        goldmask.series_gold(project, job, src, i, mode, 10.0 * getattr(s, "gold_nm", 10.0),
                             max(4000.0, 1.5 * s.thickness_a), dev, log=lambda m: log(f"[{job.name}] {m}"))
    from .tomo_warp import read_warp
    warps = read_warp(src, rows)
    if not any(f is not None for f in warps):
        warps = None
    for (kind, suf, sub), p in zip(kinds, paths):
        k = np.arange(len(rows)) if sub is None else sub                   # (tilt split: this half's tilts)
        loaders = [goldmask.tilt_loader(project, src, i, kind, r, dev) for r in rows[k]]
        vol = reconstruct(loaders, apix_img, A[k], sh[k], shape, s.apix, z_rot[k], filt,
                          None if ctfs is None else ctfs[k], optics, device=dev,
                          offset_a=(0.0, 0.0, s.z_offset_a), hand=float(ser.get("hand", -1)),
                          exposure=exposure[k], warps=None if warps is None else [warps[x] for x in k],
                          warp_shape=tuple(shp))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        project.write_mrc(p, vol, s.apix, s.dtype)
        if not suf:                                  # the job page's view of it, from the values in memory (the
            from .tomoview import write_view         # dashboard read the file back the first time: 4-11 s for a
            write_view(project, p, vol, s.apix)      # 148 MB tomogram on an NFS share)
        out[{"": "micrograph", "_half1": "even", "_half2": "odd"}[suf]] = (project.rel(p), vol)
        log(f"[{job.name}] {ser['name']}{suf}: {shape[2]} x {shape[1]} x {shape[0]} at {s.apix:g} Å "
            f"({time.time() - t0:.1f} s)")
    vol = out["micrograph"][1]
    hc = _reported_half_correlation(out["even"][1], out["odd"][1], s.apix, dev) if "even" in out else None
    info = dict(path=out["micrograph"][0], half1=out.get("even", (None,))[0], half2=out.get("odd", (None,))[0],
                apix=s.apix, shape=list(shape), binning=s.apix / apix_img,
                size_px=[int(round(shape[2] * s.apix / apix_img)), int(round(shape[1] * s.apix / apix_img)),
                         int(round(shape[0] * s.apix / apix_img))], z_offset_a=s.z_offset_a, ctf=s.ctf)
    tomo = dict(binning=info["binning"], size_px=info["size_px"], tomogram=project.abs(info["path"]),
                half1=project.abs(info["half1"]) if info["half1"] else "",
                half2=project.abs(info["half2"]) if info["half2"] else "")
    per = dict(name=ser["name"], shape=list(shape), seconds=round(time.time() - t0, 1),
               half_cc_20_60=hc)
    if ser.get("gold"):
        per["gold_beads"] = ser["gold"]["beads"] if ser["gold"]["erase"] else 0
    if gpu.is_gpu(dev):
        gpu.empty_cache()
    return dict(info=info, tomo=tomo, per=per, warnings=warnings, vol=vol)


@logged
def run_tomo_reconstruct(project, job, log=print) -> dict:
    """The tomograms, one tilt series at a time on each of the job's GPUs (its gpus setting: gpu.job_devices,
    multigpu.map_devices - a series' tomogram is the same on any of them); figures, the job page's live file and the
    tables on this thread. tomo_stream.run: one pass, or passes as a Live session's input grows; the tomograms an
    earlier run of this job made are kept (tomo_stream.Carry)."""
    from .tomo_stream import run
    return run(project, job, lambda: _reconstruct_pass(project, project.job(job), log), log)


def _reconstruct_pass(project, job, log=print) -> dict:
    import copy
    from .tomo_stream import Carry
    from .jobspec import settings_of
    from .multigpu import UnitLog, describe, map_devices
    from .plots_tomo import tomo_figure
    from .tomo_io import TiltSeriesSet, image_frame_angles, note_angles, series_left_out, write_relion_tilt_series
    s = settings_of(job, TomoReconstructSettings)
    src = TiltSeriesSet.load(project, job.params["tilts"])
    angles = image_frame_angles(project, src, reader=job, log=lambda m: log(f"[{job.name}] {m}"))
    carry = Carry(project, job, src, log, settings=s)
    if carry.unchanged:
        return {k: v for k, v in project.summary_of(job).items() if k != "live"}
    filt = tilt_filter_of(s)
    t_all = time.time()
    per, tomos, warnings = [], {}, []
    from . import progress
    from .tomo_live import LiveTilts                 # the tomograms made so far, for the job page (tomoview)
    live = LiveTilts(job, src, unfinished=lambda d: {k: v for k, v in d.items() if k != "tomogram"},
                     log=lambda m: log(f"[{job.name}] {m}"))
    keep_rec = {i: carry.prev.series[k] for i, k in carry.done.items()}
    carry.apply(src)
    todo = list(carry.todo)
    for i, ser in enumerate(src.series):
        if i in keep_rec:
            continue
        for k in ("tomogram", "tomogram_stats", "gold"):     # an input's records (a corrected series descends from the
            ser.pop(k, None)                         # tomograms its particles were picked in): this job's own or none
        if ser.get("aligned") and series_left_out(ser["name"], s.exclude_series):
            ser["aligned"] = False                   # (by hand: shown and passed on as a series not aligned)
            ser["alignment"] = dict(ser.get("alignment") or {}, failed="left out by hand (exclude_series)", excluded=True)
    corr = tilt_corrections(project, project.job(job.params["tilts"]), src, s)
    if corr is not None and corr != project.summary_of(job).get("tilt_corrections"):   # (once, not every live pass)
        log(f"[{job.name}] corrected tilt series of {corr['source']}: applied " + "; ".join(corr["applied"])
            + ("" if not corr["not_applied"] else "; not applied: " + "; ".join(corr["not_applied"])))
    devs = gpu.job_devices(getattr(s, "gpus", "auto"))
    if len(devs) > 1:
        log(f"[{job.name}] {len(src.series)} tilt series on {describe(devs)}, one at a time on each")
    steps = progress.Steps(len(src.series), "tomograms", log=log, tag=f"[{job.name}]", last=True, what="tomogram",
                           workers=len(devs))
    ulog = UnitLog(log)                              # each worker's lines name its tilt series

    for i, ser in enumerate(src.series):             # (series without an alignment do no work: not in the mean)
        if not ser.get("aligned") or i not in todo:
            steps.skip_unit(i)
    res = {}
    for i in keep_rec:                               # made before: as they were
        ser = src.series[i]
        info = ser.get("tomogram")
        if info:
            res[i] = dict(info=info, per=ser.get("tomogram_stats") or dict(name=ser["name"], shape=info.get("shape"),
                                                                          half_cc_20_60=None),
                          warnings=[], tomo=dict(binning=info.get("binning"), size_px=info.get("size_px"),
                                                 tomogram=project.abs(info["path"]),
                                                 half1=project.abs(info["half1"]) if info.get("half1") else "",
                                                 half2=project.abs(info["half2"]) if info.get("half2") else ""))
        else:
            res[i] = dict(info=None, warnings=[])
        live.finish(i)

    def work(dev, i):
        live.start(i)
        return _reconstruct_series(project, job, s, src, i, copy.copy(filt), dev, ulog)

    def took(i, r):
        ser = src.series[i]
        res[i] = r
        if r.get("info") is not None:
            try:
                tomo_figure(job.out(f"tomo_{ser['name']}.png"), r.pop("vol"), s.apix, title=f"{job.name} · {ser['name']}")
            except Exception as e:                   # a figure never fails a job
                log(f"[{job.name}] figure: {e!r}")
            ser["tomogram"] = r["info"]
            ser["tomogram_stats"] = r["per"]
        r.pop("vol", None)
        live.finish(i)
        steps(len(res))
    map_devices(devs, todo, work, done=took, label=lambda i: src.series[i]["name"], log=ulog, steps=steps)
    for i in range(len(src.series)):                 # (in series order, whichever GPU finished first)
        r = res[i]
        warnings += r["warnings"]
        if r.get("info") is not None:
            tomos[src.series[i]["name"]] = r["tomo"]
            per.append(r["per"])
    if not per:
        raise ValueError("no tilt series is aligned: " + "; ".join(warnings[:5]))
    carry.stamp(src)
    src.save(job)
    live.remove()
    write_relion_tilt_series(project, src, os.path.join(job.path, "relion"), tomograms=tomos, warns=warnings)
    gold = [ser["gold"] for ser in src.series if ser.get("tomogram") and ser.get("gold")]
    summ = dict(tomograms=len(per), apix=s.apix, shape=per[0]["shape"] if per else None, series=per[:50],
                half_cc_20_60=(round(float(np.mean([p["half_cc_20_60"] for p in per])), 3)
                               if per and all(p["half_cc_20_60"] is not None for p in per) else None),
                seconds=round(time.time() - t_all, 1), warnings=warnings)
    if corr is not None:
        summ["tilt_corrections"] = corr
    note_angles(summ, angles)
    if filt.weighting != "ramp":
        summ["weighting"] = filt.weighting + (f" ({filt.sirt_iterations} iterations)"
                                              if filt.weighting == "sirt_like" else "")
    if gold:
        summ["gold"] = dict(series_erased=sum(bool(g["erase"]) for g in gold), series=len(gold),
                            beads=sum(g["beads"] for g in gold if g["erase"]),
                            marks=sum(g["marks"] for g in gold if g["erase"]))
    return summ

