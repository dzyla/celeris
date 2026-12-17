# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Local regularisation of refinement references from one half map's own statistics (Refine3D / LocalRefine /
Reconstruct `local_reg`; docs/local-regularisation.md).

The problem. A uniform refinement weights each half map's reference by one global curve per frequency shell
(sqrt(2 FSC / (1 + FSC))): an ordered core and a disordered region - a detergent micelle, a flexible domain - get the
same weight, so the reference keeps the disordered region's high-frequency noise and the pose search fits it.

The model. A half map h is the structure s plus reconstruction error n. Split h into band-pass components
h_j = F^-1[phi_j(k) F h] with a partition of unity in log |k| (raised-cosine bands, centres k_j a factor BAND_RATIO
apart; Burt & Adelson 1983). Within band j, n is modelled as Gaussian with a variance N_j that does not depend on the
position inside the mask; the signal has a local power S_j(x), large where the structure is ordered at that resolution
and ~0 where it is not.

  - local power: P_j(x) = (G_j * h_j^2)(x), G_j a normalised Gaussian window of sigma WINDOW x the band's wavelength
    1 / k_j. E P_j = S_j + N_j, and under noise alone its relative standard deviation is sqrt(2 / K_j), K_j the
    effective number of independent samples in the window, computed from the band's autocorrelation rho_j and the
    window: 1 / K_j = sum_r (G_j * G_j)(r) rho_j(r)^2 (~100 x WINDOW^3 for quarter-octave bands, the same in every band);
  - noise, NOISE "fsc" (default): N_j = sum_x m^2 [F^-1(phi_j sqrt(1 - FSC) F(m h))]^2 / sum_x m^2 - the masked half
    map's band power times the noise share 1 - FSC(k) of the global corrected FSC (one per-shell curve, as the uniform
    weighting uses); "solvent": N_j = median(h_j^2) / 0.4549 over the solvent (outside the mask, inside the region the
    images cover; 0.4549 = the median of chi^2 with one degree of freedom). The solvent underestimates the error inside
    the particle: on HCN1 at fixed poses the half-map difference had 1.5-2.9x more power per band (8-4.4 A) in the
    particle's region than in the solvent (pose and model errors are where the density is), so "solvent" left the
    micelle's mid-resolution noise in the references;
  - the local half-map SNR by the method of moments, the noise fluctuation taken out (positive-part James-Stein,
    Stein 1981; Efron & Morris 1973): s_j(x) = max(P_j(x) / N_j - 1 - KAPPA sqrt(2 / K_j), 0);
  - the gain: a half map of SNR s has FSC s / (1 + s); the two halves' average has SNR 2 s, Wiener weight
    q = 2 s / (1 + 2 s), and the uniform reference weight is sqrt(q). g_j(x) = q_j(x)^POWER (POWER 1: the Wiener /
    posterior-mean weight; 0.5: the uniform reference's weighting at the local SNR) - the local Wiener filter with a
    known noise level (Lee 1980), band by band;
  - the reference: x_out(x) = w_0 * x_0 + sum_j g_j(x) x_j(x), x_0 the band below LO_A with the global weight w_0.

Each half is regularised from its own map: the local power is that half's alone, and the other half enters only
through one global per-shell curve (the FSC: noise level, low band). This function has no candidate filters and no
comparison of filtered maps with an independent reconstruction; only the held-out power choice (heldout.py: LocalRefine
local_reg_choose "heldout", abinitio.refine_particles(local_reg_heldout=)) runs it once per candidate POWER (1, 4, 6,
9) and scores the candidate references of one half by that half's own held-out particles, never against the other
half's map. With density-modified references (`weights`: the modified map's
cross-validated FSC) the gains are measured on the raw half, where the noise model holds, and the SNR is scaled by the
modification's per-shell gain rho_j = SNR_cv(k_j) / SNR_images(k_j) (at most RHO_MAX) before it is applied to the
modified map.

Measured (map-model band mean, Refine3D from a map, High resolution settings without -> with this at its defaults, see
docs/local-regularisation.md for every arm): HCN1 0.571 -> 0.621, CB1 0.526 -> 0.556, beta-gal 0.670 -> 0.669;
0.2-0.3 s per half per iteration at box 240-256.
"""
from __future__ import annotations

from typing import Any
import math
import os
import threading
from functools import cache, partial

import torch

from . import gpu, splat
from .mapfilter import rfft_radius as _kk

LO_A = 25.0          # bands coarser than this (A): the global weight, no local decision (every region has signal there)
BAND_RATIO = 2 ** 0.25    # centre frequency ratio of neighbouring bands (a quarter octave)
WINDOW = 1.0         # sigma of the local power window, in units of the band's wavelength (K ~ 100 samples)
POWER = 1.0          # gain = (2 s / (1 + 2 s)) ** POWER: 1 the Wiener weight, 0.5 the uniform reference's form
KAPPA = 3.0          # standard errors of the local power subtracted from the SNR estimate (noise alone: gain ~0)
RHO_MAX = 20.0       # the largest SNR gain of a density-modified map over the raw half credited to its bands
NOISE = "fsc"        # the noise level per band: "fsc" (inside the mask, from the FSC) or "solvent"
CHI2_MEDIAN = 0.45494   # median of chi^2 with 1 degree of freedom
# the bands below the top one worked on a cropped grid (local_regularise: same result to float rounding, ~37 % less FFT
# volume in a beta-gal box-450 Refine3D); CELERIS_LOCALREG_CROP=0: off
CROP_BANDS = os.environ.get("CELERIS_LOCALREG_CROP", "1").strip().lower() not in ("0", "off", "no", "false")
MIN_NOISE_VOXELS = 2000


def band_centres(n: int, apix: float, k_top: float, lo_a: float = LO_A, ratio: float = BAND_RATIO) -> list:
    """Centre frequencies (cycles per box) of the bands: k_0 = box / lo_a (the low band: everything below it), then
    a factor `ratio` apart up to the first centre at or beyond k_top (at most Nyquist)."""
    box_a = n * apix
    k0 = max(2.0, box_a / lo_a)
    top = max(min(k_top, n / 2), k0 * ratio)
    ks = [k0]
    while ks[-1] < top - 1e-6:
        ks.append(ks[-1] * ratio)
    return ks


def band_coordinate(kk: torch.Tensor, ks: list) -> torch.Tensor:
    """u = ln(k / k_0) / ln ratio on grid kk: band_filter's coordinate, the same for every band of ks."""
    ratio = ks[1] / ks[0] if len(ks) > 1 else 2.0
    return torch.log(kk.clamp_min(1e-6) / ks[0]) / math.log(ratio)


def band_filter(kk: torch.Tensor, ks: list, j: int, u: torch.Tensor | None = None) -> torch.Tensor:
    """Band j of the partition of unity on grid kk: cos^2 in u = ln k / ln ratio between neighbouring centres; band 0
    is 1 below its centre, the last band 1 above its centre (a later low-pass ends it). u: band_coordinate(kk, ks)
    made once by a caller that asks for every band (the same values)."""
    if u is None:
        u = band_coordinate(kk, ks)
    d = u - j
    w = torch.cos(0.5 * math.pi * d.clamp(-1, 1)) ** 2
    if j == 0:
        w = torch.where(d < 0, torch.ones_like(w), w)
    if j == len(ks) - 1:
        w = torch.where(d > 0, torch.ones_like(w), w)
    return w


def _gauss_spec(kk: torch.Tensor, n: int, sigma_px: float) -> torch.Tensor:
    """The spectrum of a normalised Gaussian of sigma voxels (periodic box)."""
    return (math.pi * sigma_px * kk).div_(n).square_().mul_(-2).exp_()


def _masked_power(
    yn: torch.Tensor, mask: torch.Tensor | None, iv: torch.Tensor | None, mask_squared: torch.Tensor | None,
    norm: float = 1.0,
    *, fused: bool = True,
) -> torch.Tensor:
    """Consume a disposable band. An omitted mask square requests fused weighting."""
    if (fused and mask_squared is None and yn.dtype == torch.float32 and yn.numel() < 2**31
            and all(t is None or (t.dtype == yn.dtype and t.shape == yn.shape
                                  and t.is_contiguous() and not t.requires_grad)
                    for t in (yn, mask, iv))):
        with gpu.optional_kernel("masked noise power", fallback_on_oom=True):
            splat.masked_power_inplace(yn, mask, iv, norm)
            return yn
    if norm != 1.0:
        yn = yn * norm if yn.requires_grad else yn.mul_(norm)
    power = yn.square_() if mask_squared is None and not yn.requires_grad else yn.square()
    if iv is not None:
        power = power * iv
    if mask is None:
        return power
    return power * (mask * mask if mask_squared is None else mask_squared)


def _band_layout(ft: torch.Tensor, n: int, limit: int = 2 ** 30) -> bool:
    """FP32 complex pairs in conventional or cuFFT-transposed rfftn order."""
    return (ft.dtype == torch.complex64 and not ft.requires_grad and ft.numel() < limit
            and ft.shape == (n, n, n // 2 + 1) and (ft.is_contiguous() or ft.stride() == (n, 1, n * n)))


def _smooth_spectrum(
    ft: torch.Tensor, kk: torch.Tensor | None, n: int, sigma_px: float, fused: bool,
    k2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Consume a fresh rfftn result. No other reader needs its unfiltered values."""
    if fused and (kk is None or kk.dtype == torch.float32) and _band_layout(ft, n):
        with gpu.optional_kernel("local Gaussian smoothing", fallback_on_oom=True):
            splat.gaussian_inplace(ft, n, math.pi * sigma_px, k2)
            return ft
    if kk is None:
        kk = _kk(n, ft.device)
    weight = _gauss_spec(kk, n, sigma_px)
    return ft.mul_(weight) if weight.dtype == ft.real.dtype and not ft.requires_grad else ft * weight


def effective_samples(phi: torch.Tensor, n: int, sigma_px: float, kk: torch.Tensor) -> float:
    """K: the number of independent samples the window's local power of band-limited Gaussian noise rests on, so that
    var(P) / (E P)^2 = 2 / K. For y with autocorrelation rho (rho(0) = 1) and P = G * y^2, var P = 2 N^2 sum_r
    (G * G)(r) rho(r)^2."""
    rho = torch.fft.irfftn(phi * phi, s=(n, n, n))
    rho.div_(rho.reshape(-1)[0].clamp_min(1e-30))
    gg = torch.fft.irfftn(_gauss_spec(kk, n, sigma_px * math.sqrt(2.0)), s=(n, n, n))   # G * G (normalised)
    # Both inverse FFT results are private. Keep the original multiplication order.
    inv = float(gg.mul_(rho).mul_(rho).sum())
    return 1.0 / max(inv, 1e-12)


_BAND_K: dict = {}           # band_samples' memo: (n, device, dtypes, k_0, ratio, j, last band, sigma) -> K
_BAND_K_LOCK = threading.Lock()
_BAND_K_BUSY: dict = {}      # key -> Event of the thread computing it (the others wait: one computation per key)
BAND_K_MAX = 512


def band_samples(phi: torch.Tensor | None, kk: torch.Tensor | None, ks: list, j: int, n: int, sigma_px: float,
                 *, make_filter=None, device=None, make_grid=None) -> float:
    """Cache effective sample counts across halves and iterations, building missing grids and filters lazily.
    A band's shape depends on the first centre, ratio, index and last-band flag, so different cutoffs can
    share interior bands. Both dtypes affect rounding. Concurrent misses share one computation per key."""
    ratio = ks[1] / ks[0] if len(ks) > 1 else 2.0
    device = kk.device if kk is not None else device
    grid_dtype = kk.dtype if kk is not None else torch.float32
    dtype = grid_dtype if phi is None else phi.dtype
    key = (int(n), str(device), str(grid_dtype), str(dtype), float(ks[0]), float(ratio), int(j),
           j == len(ks) - 1, float(sigma_px))
    while True:
        with _BAND_K_LOCK:
            K = _BAND_K.get(key)
            if K is not None:
                return K
            ev = _BAND_K_BUSY.get(key)
            if ev is None:
                ev = _BAND_K_BUSY[key] = threading.Event()
                break
        ev.wait()                    # another thread computes it; on its failure this one tries
    try:
        if kk is None:
            kk = make_grid()
        if phi is None:
            phi = make_filter(kk, j)
        K = effective_samples(phi, n, sigma_px, kk)
        with _BAND_K_LOCK:
            if len(_BAND_K) >= BAND_K_MAX:
                _BAND_K.clear()
            _BAND_K[key] = K
        return K
    finally:
        with _BAND_K_LOCK:
            _BAND_K_BUSY.pop(key, None)
        ev.set()


def _fast_even(m: float) -> int:
    """The smallest even size >= m whose prime factors are 2, 3, 5 and 7 (fast FFT lengths)."""
    m = int(math.ceil(m))
    m += m % 2
    while True:
        r = m
        for p in (2, 3, 5, 7):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 2


def _band_grid(n: int, k_up: float) -> int:
    """The grid (m^3) a band with upper edge k_up (cycles per box) is worked on: m / 2 > 2 k_up + 4, so the band's
    square - times a gridding-correction variance map (its spectrum within 2 cycles per box) - is sampled exactly;
    n when that saves little (m > 0.8 n)."""
    m = _fast_even(4 * k_up + 10)
    return m if m <= 0.8 * n else n


def _resize_band(ft: torch.Tensor, n: int) -> torch.Tensor | None:
    """One pass over the destination, including the zeros. Keep offsets within signed int32."""
    m = ft.shape[0]
    if (not gpu.uses_cuda(ft.device) or ft.is_conj() or ft.is_neg()
            or min(n, m) % 2 or min(n, m) < 2 or max(n, m) ** 2 * (max(n, m) // 2 + 1) >= 2**31
            or not _band_layout(ft, m, limit=2**31)):
        return None
    if gpu.sm80_or_newer(ft.device) and splat.enabled(ft):
        with gpu.optional_kernel("local band resize", fallback_on_oom=True):
            return splat.resize_band(ft, n)
    return None


def _copy_band(src: torch.Tensor, dst: torch.Tensor, h: int) -> torch.Tensor:
    """Copy the four wrapped quadrants and the nonnegative last axis without index grids."""
    for a in (slice(h), slice(-h, None)):
        for b in (slice(h), slice(-h, None)):
            dst[a, b, :h + 1].copy_(src[a, b, :h + 1])
    return dst


def _crop(F: torch.Tensor, m: int) -> torch.Tensor:
    """Cut to an even grid. Zero all three Nyquist planes to preserve Hermitian symmetry."""
    if m >= len(F):
        return F
    resized = _resize_band(F, m)
    if resized is not None:
        return resized
    h = m // 2
    out = _copy_band(F, F.new_empty((2 * h, 2 * h, h + 1)), h)
    out[h] = out[:, h] = out[:, :, h] = 0
    return out


def _pad(F: torch.Tensor, n: int) -> torch.Tensor:
    """Embed the spectrum in zeros, keeping the negative Nyquist planes of the wrapped axes."""
    if len(F) >= n:
        return F
    resized = _resize_band(F, n)
    if resized is not None:
        return resized
    return _copy_band(F, F.new_zeros((n, n, n // 2 + 1)), len(F) // 2)


# cuFFT can choose a different reduction order for a shorter batch.
# Check each grid pair once before using it for subsequent bands.
_PRUNED_PLANS: dict = {}


def _pruned_inverse(ft: torch.Tensor, n: int, lib: Any) -> torch.Tensor:
    """Unnormalised inverse on an enlarged grid, skipping all-zero frequency planes."""
    m = ft.shape[0]
    h = m // 2
    # Fill only the h+1 occupied planes. As in _pad, the wrapped axes
    # retain their negative Nyquist samples.
    planes = ft.new_zeros((h + 1, n, n))
    _copy_band(ft, planes.movedim(0, 2), h)
    xy = torch.fft.ifft2(planes, norm="forward")
    del planes
    rows = ft.new_empty((n, n, n // 2 + 1))
    rows[:, :, :h + 1].copy_(xy.movedim(0, 2))
    rows[:, :, h + 1:].zero_()
    del xy
    # A height-one C2R plan consumes the disposable rows without cloning.
    out = torch.empty((n, n, n), device=ft.device, dtype=torch.float32)
    from . import cufft
    cufft._exec(lib, cufft.CUFFT_C2R, rows.view(n * n, 1, -1), out, 1, n)
    return out


def _try_pruned_inverse(ft: torch.Tensor, n: int) -> torch.Tensor | None:
    """Use only for small crops where a shorter batch saves work and passes a first-use comparison."""
    m = ft.shape[0]
    key = (ft.device, m, n)
    if (n < 400 or n % 2 or m < 2 or m % 2 or 5 * m > 2 * n or ft.dtype != torch.complex64
            or ft.requires_grad or ft.shape != (m, m, m // 2 + 1) or not _PRUNED_PLANS.get(key, True)):
        return None
    from . import cufft
    lib = cufft._usable(ft.movedim(2, 0))
    if lib is None:
        return None
    # Compute the reference first so the additional live memory during
    # the check is one output beside the smaller transform.
    reference = None
    if key not in _PRUNED_PLANS:
        reference = torch.fft.irfftn(_pad(ft, n), s=(n,) * 3, norm="forward")
    # cuFFT writes scratch storage only. The fallback can still reconstruct from ft.
    with gpu.optional_kernel("pruned band inverse", fallback_on_oom=True):
        candidate = _pruned_inverse(ft, n, lib)
        if reference is None or torch.equal(candidate, reference):
            _PRUNED_PLANS[key] = True
            return candidate
    _PRUNED_PLANS[key] = False
    return reference


def _resample(F: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """The real map of spectrum F (rfftn of an n^3 map, or already cut) on the m^3 grid: Fourier-cropped, values kept."""
    return torch.fft.irfftn(_crop(F, m), s=(m, m, m)).mul_((m / n) ** 3)


def noise_region(n: int, dev, mask: torch.Tensor | None = None, diameter_px: float = 0.0,
                 cover: float = 0.46) -> torch.Tensor:
    """The voxels holding reconstruction noise only: outside the solvent mask (soft mask < 1e-3) - or, without one,
    outside the particle's sphere - and inside a sphere of `cover` x the box (the images' window covers it; the box
    corners and edges are left out)."""
    r = torch.arange(n, device=dev, dtype=torch.float32) - n // 2
    rr = (r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2).sqrt_()
    inside = rr < cover * n
    if mask is not None:
        return inside & (mask.to(dev).float() < 1e-3)
    return inside & (rr > (0.5 * diameter_px + 3.0 if diameter_px > 0 else 0.35 * n))


def _snr_ratio(weights, fsc, k: float, rho_max: float = 20.0) -> float:
    """rho at shell k: the SNR of the per-shell weights (a density-modified map's cross-validated FSC) over the images'
    (FSC / (1 - FSC) each), linear between shells, within 0.5 - 20 (1 where either is ~0)."""
    if weights is None or fsc is None:
        return 1.0
    w = torch.as_tensor(weights).float().cpu().nan_to_num(0).clamp(0, 0.999)
    f = torch.as_tensor(fsc).float().cpu().nan_to_num(0).clamp(0, 0.999)
    m = min(len(w), len(f))
    if m < 2:
        return 1.0
    i0 = int(min(max(math.floor(k), 0), m - 2))
    a = k - i0
    wi = float(w[i0] * (1 - a) + w[i0 + 1] * a)
    fi = float(f[i0] * (1 - a) + f[i0 + 1] * a)
    if fi < 0.02 or wi < 0.02:
        return 1.0
    return float(min(max((wi / (1 - wi)) / (fi / (1 - fi)), 0.5), rho_max))


def _weight_curve(f: torch.Tensor, dev: torch.device | str) -> torch.Tensor:
    f = torch.as_tensor(f, device=dev).float().nan_to_num(0).clamp(0, 1)
    return torch.sqrt(2 * f / (1 + f))


def _shell_weight(kk: torch.Tensor, f, fused=False) -> torch.Tensor:
    """The uniform reference weight sqrt(2 f / (1 + f)) of per-shell curve f on grid kk (linear between shells, 0
    beyond the last)."""
    w = _weight_curve(f, kk.device)
    if fused and w.ndim == 1 and len(w) and not w.requires_grad:
        with gpu.optional_kernel("local shell interpolation", fallback_on_oom=True):
            return splat.shell_curve(kk, w, linear=True)
    i0 = kk.floor().long().clamp(max=len(w) - 1)
    a = kk - i0
    out = w[i0] * (1 - a) + w[(i0 + 1).clamp(max=len(w) - 1)] * a
    return out.masked_fill_(~(kk < len(w) - 1), 0)


def _gain_indices(mask: torch.Tensor | None, x: torch.Tensor, *, empty_is_all: bool = True) -> torch.Tensor | None:
    """Flat offsets in boolean selection order. None averages the whole volume."""
    if mask is None:
        return None
    indices = _offsets(mask > 0.5, x)
    if (empty_is_all and not len(indices)) or len(indices) == mask.numel():
        return None
    return indices


def _offsets(mask: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    dtype = torch.int32 if gpu.uses_cuda(x.device) and mask.numel() < 2**31 else torch.long
    return mask.flatten().nonzero().flatten().to(device=x.device, dtype=dtype)


def _band_resolution(indices: torch.Tensor | None, ks: list, box_a: float) -> torch.Tensor:
    """Expand exact band numbers after releasing the FFT workspaces."""
    table = box_a / torch.tensor(ks, device=indices.device, dtype=torch.float32)
    return _lookup_bands(indices, table)


def _lookup_bands(indices: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(indices, dtype=table.dtype)
    # index_select accepts int32. Bound the temporary conversion to 16 MiB.
    chunk = 1 << 22
    for src, dst in zip(indices.view(-1).split(chunk), result.view(-1).split(chunk)):
        torch.index_select(table, 0, src.int(), out=dst)
    return result


def gridding_inverse_variance(axis: torch.Tensor) -> torch.Tensor:
    """Shared by both halves. Keep both reciprocal roundings of the variance path."""
    if (gpu.sm80_or_newer(axis.device) and axis.dtype == torch.float32
            and axis.is_contiguous() and not axis.requires_grad and 0 < axis.numel() ** 3 < 2**31
            and splat.enabled(axis)):
        with gpu.optional_kernel("gridding inverse variance", fallback_on_oom=True):
            return splat.gridding_iv(axis)
    variance = 1.0 / (axis[:, None, None] * axis[None, :, None] * axis[None, None, :]) ** 2
    return 1.0 / variance.float().clamp_min(1e-6)


def local_regularise(x: torch.Tensor, apix: float, res_a: float, h: torch.Tensor | None = None,
                     mask: torch.Tensor | None = None, fsc=None, weights=None, k_top: float | None = None,
                     diameter_a: float = 0.0, var_map: torch.Tensor | None = None, lo_a: float = LO_A,
                     ratio: float = BAND_RATIO, window: float = WINDOW, power: float = POWER, kappa: float = KAPPA,
                     rho_max: float = RHO_MAX, noise: str = NOISE, gain: str = "wiener",
                     info: dict | None = None, fsc_info: dict | None = None, *,
                     summary_fields: set[str] | None = None, build_map: bool = True,
                     inverse_variance: torch.Tensor | None = None) -> torch.Tensor | None:
    """x (n^3, apix) regularised region by region from the statistics of half map h (default x; h is the raw half map
    when x is its density-modified version). mask: the solvent mask (its outside is h's noise region); fsc: the
    images' half-map FSC per shell (the low band's weight; with weights, the SNR the gains are scaled from); weights:
    x's own per-shell FSC (a density-modified map's cross-validated FSC); k_top: the highest frequency to regularise
    (cycles per box; default Nyquist - the caller low-passes after); var_map: the relative noise variance per voxel
    (1 / K(x)^2 of a gridding-corrected reconstruction; None: stationary). Pass inverse_variance instead to reuse precomputed
    clamped inverse weights across halves. Returns the regularised map; info gets the
    noise per band, the effective samples, a local resolution map (A: the finest band whose gain is >= 0.5) and its
    distribution in the mask. fsc_info (default: the fsc tensor's own, abinitio.fsc_info_of): an fsc that is the
    unmasked fallback of a mask too tight for the mask correction (FSC bridge rule 2) does not set the noise inside
    the mask (its 1 - FSC is the whole box's noise share, not the masked half's): noise "fsc" then becomes the
    solvent estimator (info noise_from).

    Refinement can request just the resolution map plus selected summary_fields:
    "gain_mask" for the per-band mask means, "signal_fraction" for graded
    masking and evidence checks. "band_ids" allows the refinement loop
    to keep an exact index and lookup table in place of the dense map.
    The default still fills the complete report.
    Set build_map=False to collect statistics without synthesising the filtered map.
    In that case the return value is None."""
    full_report = info is not None and summary_fields is None
    need_gain = full_report or (info is not None and "gain_mask" in summary_fields)
    need_fraction = full_report or (info is not None and "signal_fraction" in summary_fields)
    n = x.shape[0]
    dev = x.device
    box_a = n * apix
    h = x if h is None else h
    shape = (n, n, n // 2 + 1)
    fused = (gpu.sm80_or_newer(dev) and torch.get_default_dtype() == torch.float32
             and math.prod(shape) < 2**31 and splat.enabled(x))
    k_top = n / 2 if k_top is None else float(k_top)
    ks = band_centres(n, apix, k_top, lo_a, ratio)

    def filter_at(grid: torch.Tensor, j: int) -> torch.Tensor:
        if fused and len(ks) > 1:
            with gpu.optional_kernel("local regularization band", fallback_on_oom=True):
                return splat.band_filter(grid, ks[0], math.log(ks[1] / ks[0]), j, j == len(ks) - 1)
        return band_filter(grid, ks, j)

    # Compute cache misses with one shared grid, before allocating any spectra.
    samples = None
    if fused:
        sample_grid = cache(partial(_kk, n, dev))
        samples = {j: band_samples(None, None, ks, j, n, window * n / ks[j],
                                   make_filter=filter_at, device=dev, make_grid=sample_grid)
                   for j in range(1, len(ks))}
        sample_grid.cache_clear()

    Fh = torch.fft.rfftn(h.float())
    Fx = Fh if h is x or not build_map else torch.fft.rfftn(x.float())
    iv = inverse_variance
    if var_map is not None:
        if iv is not None:
            raise ValueError("supply only one of var_map and inverse_variance")
        iv = 1.0 / var_map.to(dev).float().clamp_min(1e-6)
    if gain not in ("wiener", "hard"):
        raise ValueError("local_reg gain must be 'wiener' or 'hard'")
    sfrac, sw = None, 0.0           # the signal fraction: mean gain of the bands between 2 x res_a and res_a
    if noise not in ("solvent", "fsc"):
        raise ValueError("local_reg noise must be 'solvent' or 'fsc'")
    if noise == "fsc" and (mask is None or fsc is None):
        noise = "solvent"
    src_ = (fsc_info if fsc_info is not None else getattr(fsc, "fsc_info", None)) or {}
    if noise == "fsc" and src_.get("source") == "unmasked":
        noise = "solvent"
        if info is not None:
            info["noise_from"] = "solvent: the FSC is the unmasked fallback of a mask too tight for the mask correction"
    if noise == "solvent" or full_report:
        # Every band samples the same voxels in row-major order.
        region = _offsets(noise_region(n, dev, mask, diameter_a / apix if diameter_a else 0.0), x)
        if region.numel() < MIN_NOISE_VOXELS:
            region = _offsets(noise_region(n, dev), x)
    if noise == "fsc":
        mk = mask.to(dev).float()
        m2 = mk * mk
        m2sum = m2.sum().clamp_min(1e-12)
        Fm = torch.fft.rfftn(h.float() * mk)
        f_ = torch.as_tensor(fsc, device=dev).float().nan_to_num(0).clamp(0, 1)

        noise_curve = torch.sqrt(1 - f_)

        def _nshare(k_):
            if fused and noise_curve.ndim == 1 and len(noise_curve) and not noise_curve.requires_grad:
                with gpu.optional_kernel("local noise shells", fallback_on_oom=True):
                    return splat.shell_curve(k_, noise_curve, linear=False)
            i_ = k_.round().long().clamp(max=len(f_) - 1)
            return torch.where(k_ < len(f_) - 1, noise_curve[i_], torch.ones_like(k_))
        nshare = None  # full grid only, after releasing the cropped spectra
    # Crop the existing half spectra directly for each small band. Only
    # the mask and variance transforms need separate cropped storage.
    grids = {j: _band_grid(n, ks[j + 1]) for j in range(1, len(ks) - 1)} if CROP_BANDS and noise == "fsc" else {}
    grids = {j: m_ for j, m_ in grids.items() if m_ < n}
    if grids:
        m_max = max(grids.values())
        last_crop = max(grids)
        F2_c = _crop(torch.fft.rfftn(m2), m_max)                  # the mask's square (Parseval: the noise level)
        m2_mean = float(m2.mean())
        Fi_c = None if iv is None else _crop(torch.fft.rfftn(iv), m_max)

    if noise == "fsc" and fused and not mk.requires_grad:
        # The cropped levels use F2_c. Recompute the square while weighting
        # full-size noise bands instead of keeping another volume live.
        m2 = None

    products = fused and len(ks) > 1 and _band_layout(Fh, n) and _band_layout(Fx, n)
    if products and noise == "fsc":
        products = (_band_layout(Fm, n) and noise_curve.ndim == 1
                    and len(noise_curve) > 0 and not noise_curve.requires_grad)
        noise_curve = noise_curve.contiguous()
    # Fused products and Gaussian smoothing derive radii from one-dimensional
    # coordinates. Only the torch path needs a persistent dense grid.
    kk = None if products else _kk(n, dev)
    k2 = splat.squared_axis(n, dev) if products else None

    def product(
        ft: torch.Tensor, phi: torch.Tensor | None, j: int, with_noise: bool = False,
        *, grid: torch.Tensor | None = None, axis: torch.Tensor | None = k2,
    ) -> torch.Tensor:
        """Use the same radial band and noise weights on cropped and full grids."""
        nonlocal nshare, products, kk
        if products:
            curve = noise_curve if with_noise else None
            if j == 0 and low_curve is not None:
                curve = _weight_curve(low_curve, dev).contiguous()
                if curve.ndim != 1 or not len(curve) or curve.requires_grad:
                    grid = _kk(n, dev)
                    return ft * filter_at(grid, j) * _shell_weight(grid, low_curve, fused)
            try:
                return splat.band_product(ft, axis, ks[0], math.log(ks[1] / ks[0]), j,
                                          j == len(ks) - 1, curve)
            except Exception as exc:
                gpu.kernel_fallback("local band product", exc)
                products = False
                kk = _kk(n, dev)
        if grid is None:
            grid = kk if len(ft) == n else _kk(len(ft), dev)
        result = ft * (filter_at(grid, j) if phi is None else phi)
        if j == 0 and low_curve is not None:
            return result * _shell_weight(grid, low_curve, fused)
        if with_noise:
            if len(ft) != n:
                return result * _nshare(grid)
            if nshare is None:
                nshare = _nshare(grid)
            result = result * nshare
        return result

    low_curve = weights if weights is not None else fsc
    out = torch.fft.irfftn(product(Fx, None, 0), s=x.shape) if build_map else None
    # Finest band with gain >= 0.5. An exact index suffices while the FFT
    # buffers are live. Frequencies and the reported resolution stay FP32.
    compact = fused and len(ks) <= 256
    k_res = None
    if info is not None:
        k_res = (torch.zeros(x.shape, device=dev, dtype=torch.uint8) if compact else
                 torch.full(x.shape, ks[0], device=dev, dtype=Fh.real.dtype))
    # Invariant across bands. Avoid copying the same two curves to the CPU each time.
    curves = (weights, fsc)
    if weights is not None and fsc is not None:
        curves = tuple(torch.as_tensor(c).float().cpu() for c in curves)
    gain_indices = _gain_indices(mask, x) if need_gain else None

    reuse = build_map and Fx is Fh
    bands = []
    for j in range(1, len(ks)):
        phi = None if products else filter_at(kk, j)
        sig_px = window * n / ks[j]
        K = samples[j] if samples is not None else band_samples(phi, kk, ks, j, n, sig_px)
        # Let the gain kernel normalize disposable inverse FFTs while
        # reading them. Keep FFT and crop scales separately rounded.
        defer = (noise == "fsc" and fused and products and gain == "wiener" and power == 1
                 and (iv is None or (iv.dtype == torch.float32 and not iv.requires_grad)))
        norm = "forward" if defer else "backward"
        power_norm = 1.0 / n**3 if defer else 1.0
        band_norm = 1.0
        mj = grids.get(j, n)
        yx = None
        axis = k2
        if mj < n:
            # The cropped band is below half the grid Nyquist frequency, so
            # its square fits too. Estimate noise with the cropped mask power.
            c_ = (mj / n) ** 3
            # Share one frequency axis between both products and smoothing.
            axis = splat.squared_axis(mj, dev) if products else None
            kc = None if products else _kk(mj, dev)
            phic = None if products else filter_at(kc, j)
            ivc = None if Fi_c is None else _resample(Fi_c, n, mj)

            def cropped_power(ft: torch.Tensor, with_noise: bool) -> torch.Tensor:
                band = product(_crop(ft, mj), phic, j, with_noise, grid=kc, axis=axis)
                y = torch.fft.irfftn(band, s=(mj,) * 3)
                del band
                return _masked_power(y, None, ivc, None, c_, fused=fused)

            e = cropped_power(Fh, False)
            yn2 = cropped_power(Fm, True)
            N = float((yn2 * _resample(F2_c, n, mj)).mean()) / max(m2_mean, 1e-12)
            del yn2, ivc, phic
            if j == last_crop:
                del F2_c, Fi_c
        else:
            if noise == "fsc":
                yn = torch.fft.irfftn(product(Fm, phi, j, with_noise=True), s=x.shape, norm=norm)
                N = float(_masked_power(yn, mk, iv, m2, power_norm).sum() / m2sum)
                del yn
            yh = torch.fft.irfftn(product(Fh, phi, j), s=x.shape, norm="backward" if reuse else norm)
            if defer and not reuse:
                e = _masked_power(yh, None, iv, None, power_norm)
            else:
                e = yh * yh if iv is None else yh * yh * iv
            yx = yh if reuse else None
            del yh
            if reuse or not build_map:
                phi = None
            if noise != "fsc":
                N = float(torch.median(_selected(e, region))) / CHI2_MEDIAN
            kc = kk  # product() can create the grid on a kernel fallback.

        if not N > 0:
            del e, phi, yx
            kc = axis = None
            continue
        # Smooth on the working grid. Reconstruct on the original grid,
        # skipping the zero planes only for a verified unnormalised plan.
        Fe = torch.fft.rfftn(e)
        del e
        Fe = _smooth_spectrum(Fe, kc, mj, sig_px * mj / n if mj < n else sig_px, fused, axis)
        kc = axis = None
        P = _try_pruned_inverse(Fe, n) if mj < n and defer else None
        if P is None:
            Fe = _pad(Fe, n)  # No-op for the full grid.
            P = torch.fft.irfftn(Fe, s=x.shape, norm=norm)
        del Fe
        rho = _snr_ratio(*curves, ks[j], rho_max)
        bias = kappa * math.sqrt(2.0 / K)
        track_fraction = need_fraction and box_a / (2 * res_a) <= ks[j] <= box_a / res_a
        g = None
        accumulated = False
        level = j if compact else ks[j]
        fuse_gain = (fused and gain == "wiener" and power == 1 and not P.requires_grad
                     and P.dtype == torch.float32 and P.is_contiguous() and P.numel() < 2**31)
        if build_map and yx is None:
            filtered = product(Fx, phi, j)
            phi = None
            yx = torch.fft.irfftn(filtered, s=x.shape, norm=norm if fuse_gain else "backward")
            band_norm = power_norm if fuse_gain else 1.0
            del filtered
        del phi
        if fuse_gain:
            # P is a disposable inverse FFT. Once its gain is computed, only
            # diagnostics need to read that gain outside the synthesis kernel.
            combine = build_map and all(t.is_contiguous() and not t.requires_grad
                                        and t.shape == P.shape and t.dtype == P.dtype for t in (yx, out))
            try:
                g = splat.local_gain(P, N, bias, rho, level, k_res,
                                     synthesis=(yx, out) if combine else None, keep_gain=need_gain or track_fraction,
                                     scale=1.0 / c_ if mj < n else 1.0,
                                     power_norm=power_norm, band_norm=band_norm)
                accumulated = combine
            except Exception as exc:
                gpu.kernel_fallback("local Wiener gain", exc)
                fused = False
        if g is None and not accumulated:
            # The inverse belongs to this band. Keep each scaling and subtraction separately rounded.
            if defer:
                P.mul_(power_norm)
            if mj < n:
                P.div_(c_)
            P.div_(N).sub_(1.0).sub_(bias).clamp_min_(0).mul_(rho)
            if P.requires_grad:
                g = 2 * P / (1 + 2 * P)
            else:
                P.mul_(2)
                g = P.div_(1 + P)
            if gain == "hard":
                g.sub_(0.143).div_(0.5 - 0.143).clamp_(0, 1)
            elif power != 1:
                g.pow_(power)
            if k_res is not None:
                k_res.masked_fill_(g >= 0.5, level)
        del P
        if track_fraction:
            sfrac = g.clone() if sfrac is None else sfrac.add_(g)
            sw += 1.0
        if build_map and not accumulated:
            if band_norm != 1.0:
                yx.mul_(band_norm)
            reuse_band = not (yx.requires_grad or g.requires_grad) and g.dtype == yx.dtype
            out += yx.mul_(g) if reuse_band else g * yx
        if need_gain:
            gm = float(_selected(g, gain_indices).mean())
            band = dict(res_a=round(box_a / ks[j], 2), gain_mask=round(gm, 3))
            if full_report:
                band.update(noise=N, samples=round(K, 1), rho=round(rho, 3),
                            gain_noise=round(float(_selected(g, region).mean()), 4))
            bands.append(band)
        del g, yx
    if full_report:
        # Sample offsets before gathering the masked map.
        sample = gpu.sample(x.numel() if gain_indices is None else len(gain_indices), 1_000_000, 0, dev)
        if gain_indices is not None:
            sample = gain_indices[sample]
    del gain_indices
    # Signal smoothing needs FFT workspace, but no longer reads the input spectra.
    del Fx, Fh, iv
    if noise == "fsc":
        del Fm, m2, nshare
    if info is not None:
        if compact and len(ks) <= 16 and not full_report and "band_ids" in summary_fields:
            info["band_ids"] = k_res
            info["band_table"] = box_a / torch.tensor(ks, device=dev, dtype=torch.float32)
        else:
            res_map = _band_resolution(k_res, ks, box_a) if compact else box_a / k_res
            info["res_map_a"] = res_map
        del k_res
        if need_gain:
            info["bands"] = bands
        if sfrac is not None:
            spectrum = torch.fft.rfftn(sfrac.div_(sw))
            del sfrac
            smoothed = _smooth_spectrum(spectrum, kk, n, res_a / apix, fused, k2)
            info["signal_fraction"] = torch.fft.irfftn(smoothed, s=x.shape).clamp(0, 1)
            del spectrum, smoothed
        if full_report:
            q = _percentiles(res_map.flatten().index_select(0, sample))
            info.update(res_p05_a=float(q[0]), res_median_a=float(q[1]), res_p95_a=float(q[2]),
                        noise_voxels=region.numel(), window=window, power=power, kappa=kappa,
                        lo_a=lo_a, ratio=ratio)
    return out


def take_resolution(infos: list) -> tuple[torch.Tensor, None] | tuple[torch.Tensor, torch.Tensor]:
    """Consume both reports after stats. Retain the last pair in one byte per voxel."""
    a, b = infos
    if all("band_ids" in info for info in infos):
        # Each table has at most 16 entries. Average in FP32 before the
        # original report cast, with a distinct code for every pair.
        left, right = a.pop("band_table"), b.pop("band_table")
        table = (0.5 * (left[:, None] + right)).half().flatten()
        codes = a.pop("band_ids").mul_(len(right)).add_(b.pop("band_ids"))
        return codes, table

    def dense(info: dict) -> torch.Tensor:
        if "band_ids" in info:
            return _lookup_bands(info.pop("band_ids"), info.pop("band_table"))
        return info.pop("res_map_a")

    return gpu.host_volume((0.5 * (dense(a) + dense(b))).half()), None


def host_resolution(report: tuple[torch.Tensor, None] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    values, table = report
    return values if table is None else gpu.host_volume(_lookup_bands(values, table))


def _percentiles(values: torch.Tensor) -> torch.Tensor:
    return torch.quantile(values, torch.tensor([0.05, 0.5, 0.95], device=values.device))


def _selected(x: torch.Tensor, indices: torch.Tensor | None) -> torch.Tensor:
    flat = x.flatten()
    return flat if indices is None else flat.index_select(0, indices)


def _resolution(info: dict, indices: torch.Tensor | None) -> torch.Tensor | None:
    if "band_ids" in info:
        return _lookup_bands(_selected(info["band_ids"], indices), info["band_table"])
    if info.get("res_map_a") is not None:
        return _selected(info["res_map_a"], indices).float()


def stats(infos: list, mask: torch.Tensor, res_a: float) -> dict:
    """One iteration's summary from the two halves' infos: percentiles of the mean local resolution map in the mask
    (> 0.5), the share at the global resolution or finer and at twice it or coarser, and the halves' agreement (Pearson
    r of their local resolution maps in the mask: each made from its own half alone)."""
    first = infos[0]
    indices = _gain_indices(mask, first.get("band_ids", first.get("res_map_a")))

    c0, c1 = (_resolution(info, indices) for info in infos)
    c = 0.5 * (c0 + c1)
    sub = gpu.sample(len(c), 1_000_000, 0, c.device)
    q = _percentiles(c[sub])
    a, b_ = c0 - c0.mean(), c1 - c1.mean()
    r = float((a * b_).sum() / ((a * a).sum().sqrt() * (b_ * b_).sum().sqrt()).clamp_min(1e-12))
    return dict(p05_a=round(float(q[0]), 2), median_a=round(float(q[1]), 2), p95_a=round(float(q[2]), 2),
                res_a=round(float(res_a), 3), at_global_pct=round(float((c <= 1.05 * res_a).float().mean()) * 100, 1),
                coarse_pct=round(float((c >= 2 * res_a).float().mean()) * 100, 1), halves_r=round(r, 3),
                gain_mask=[b["gain_mask"] for b in infos[0]["bands"]],
                bands_a=[b["res_a"] for b in infos[0]["bands"]])


def membrane_evidence(info: dict, mask: torch.Tensor, res_a: float) -> dict:
    """How much of the solvent mask holds density without signal at the current resolution - a detergent micelle, a
    nanodisc, a flexible domain - from ONE half's local_regularise info (res_map_a and signal_fraction of that half
    alone; Refine3D's membrane "auto" decides each half from its own). In the mask (> 0.5): coarse_pct = share whose
    local resolution is 2 x res_a or coarser, low_signal_pct = share whose signal fraction (the gain of the bands
    between 2 x res_a and res_a) is below 0.25, signal_mean = its mean, mask_voxels."""
    sel = mask > 0.5
    if not bool(sel.any()):
        return {}
    out = dict(res_a=round(float(res_a), 3), mask_voxels=int(sel.sum()))
    r = info.get("res_map_a")
    if r is not None:
        c = r[sel].float()
        out["coarse_pct"] = round(float((c >= 2 * res_a).float().mean()) * 100, 1)
        out["median_a"] = round(float(c.median()), 2)
    f = info.get("signal_fraction")
    if f is not None:
        f = f[sel].float()
        out["low_signal_pct"] = round(float((f < 0.25).float().mean()) * 100, 1)
        out["signal_mean"] = round(float(f.mean()), 3)
    return out


def half_evidence(x: torch.Tensor, apix: float, res_a: float, mask: torch.Tensor, fsc, k_top: float | None = None,
                  diameter_a: float = 0.0, **opts) -> dict:
    """membrane_evidence of one half map: regularised alone (local_regularise with its info; the map it returns is
    not used) in the solvent mask with the images' FSC - only that half's map and the permitted channels (the mask,
    the FSC curve)."""
    info = {}
    local_regularise(x, apix, res_a, mask=mask, fsc=fsc, k_top=k_top, diameter_a=diameter_a, info=info, **opts)
    return membrane_evidence(info, mask, res_a)
