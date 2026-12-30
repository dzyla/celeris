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

import math
import os
import threading

import torch

from . import gpu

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


def _kk(n: int, dev) -> torch.Tensor:
    """|k| (cycles per box) on the rfftn grid of an n^3 map."""
    k = torch.fft.fftfreq(n, device=dev) * n
    kz = torch.fft.rfftfreq(n, device=dev) * n
    return torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)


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
    return torch.exp(-2 * (math.pi * sigma_px * kk / n) ** 2)


def effective_samples(phi: torch.Tensor, n: int, sigma_px: float, kk: torch.Tensor) -> float:
    """K: the number of independent samples the window's local power of band-limited Gaussian noise rests on, so that
    var(P) / (E P)^2 = 2 / K. For y with autocorrelation rho (rho(0) = 1) and P = G * y^2, var P = 2 N^2 sum_r
    (G * G)(r) rho(r)^2."""
    rho = torch.fft.irfftn(phi * phi, s=(n, n, n))
    rho = rho / rho.reshape(-1)[0].clamp_min(1e-30)
    gg = torch.fft.irfftn(_gauss_spec(kk, n, sigma_px * math.sqrt(2.0)), s=(n, n, n))   # G * G (normalised)
    inv = float((gg * rho * rho).sum())
    return 1.0 / max(inv, 1e-12)


_BAND_K: dict = {}           # band_samples' memo: (n, device, dtypes, k_0, ratio, j, last band, sigma) -> K
_BAND_K_LOCK = threading.Lock()
_BAND_K_BUSY: dict = {}      # key -> Event of the thread computing it (the others wait: one computation per key)
BAND_K_MAX = 512


def band_samples(phi: torch.Tensor, kk: torch.Tensor, ks: list, j: int, n: int, sigma_px: float) -> float:
    """effective_samples of band j of ks (phi = band_filter(kk, ks, j)) with a window of sigma_px, computed once per
    process: it depends only on the grid and the band (not on the map), and local_regularise needs it for every band
    of both halves in every iteration (two n^3 inverse FFTs and a sum each: ~20 ms at box 450, 220 calls in a
    7-iteration beta-gal Refine3D). band_filter's band j is set by k_0, the ratio, j and whether it is the last band,
    so a lower k_top shares the rest; the grid's and the band's dtypes are part of the key (float64 differs in the 7th
    digit). Threads that miss the same key at once compute it once (the others wait); the memo holds BAND_K_MAX."""
    ratio = ks[1] / ks[0] if len(ks) > 1 else 2.0
    key = (int(n), str(kk.device), str(kk.dtype), str(phi.dtype), float(ks[0]), float(ratio), int(j),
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


def _crop(F: torch.Tensor, m: int) -> torch.Tensor:
    """An rfftn spectrum of an n^3 map cut to the frequencies of an m^3 grid (m even, m <= n), its Nyquist planes
    (+-m / 2 on any axis) zero: a symmetric low-pass of a map that is not band-limited (one of +-m / 2 alone broke the
    spectrum's Hermitian symmetry); a band-limited map is unchanged."""
    n = F.shape[0]
    if m >= n:
        return F
    h = m // 2
    idx = torch.cat([torch.arange(h), torch.arange(n - h, n)]).to(F.device)
    out = F.index_select(0, idx).index_select(1, idx)[:, :, :h + 1].clone()
    out[h] = 0
    out[:, h] = 0
    out[:, :, h] = 0
    return out


def _pad(F: torch.Tensor, n: int) -> torch.Tensor:
    """_crop's inverse: an m^3 grid's rfftn spectrum placed in an n^3 grid's (zeros beyond)."""
    m = F.shape[0]
    if m >= n:
        return F
    h = m // 2
    idx = torch.cat([torch.arange(h), torch.arange(n - h, n)]).to(F.device)
    out = F.new_zeros((n, n, n // 2 + 1))
    out[idx[:, None], idx[None, :], :h + 1] = F
    return out


def _resample(F: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """The real map of spectrum F (rfftn of an n^3 map, or already cut) on the m^3 grid: Fourier-cropped, values kept."""
    return torch.fft.irfftn(_crop(F, m), s=(m, m, m)) * (m / n) ** 3


def noise_region(n: int, dev, mask: torch.Tensor | None = None, diameter_px: float = 0.0,
                 cover: float = 0.46) -> torch.Tensor:
    """The voxels holding reconstruction noise only: outside the solvent mask (soft mask < 1e-3) - or, without one,
    outside the particle's sphere - and inside a sphere of `cover` x the box (the images' window covers it; the box
    corners and edges are left out)."""
    r = torch.arange(n, device=dev, dtype=torch.float32) - n // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    inside = rr < cover * n
    if mask is not None:
        return inside & (mask.to(dev).float() < 1e-3)
    if diameter_px > 0:
        return inside & (rr > 0.5 * diameter_px + 3.0)
    return inside & (rr > 0.35 * n)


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


def _shell_weight(kk: torch.Tensor, f) -> torch.Tensor:
    """The uniform reference weight sqrt(2 f / (1 + f)) of per-shell curve f on grid kk (linear between shells, 0
    beyond the last)."""
    f = torch.as_tensor(f, device=kk.device).float().nan_to_num(0).clamp(0, 1)
    w = torch.sqrt(2 * f / (1 + f))
    i0 = kk.floor().long().clamp(max=len(w) - 1)
    a = kk - i0
    out = w[i0] * (1 - a) + w[(i0 + 1).clamp(max=len(w) - 1)] * a
    return torch.where(kk < len(w) - 1, out, torch.zeros_like(out))


def local_regularise(x: torch.Tensor, apix: float, res_a: float, h: torch.Tensor | None = None,
                     mask: torch.Tensor | None = None, fsc=None, weights=None, k_top: float | None = None,
                     diameter_a: float = 0.0, var_map: torch.Tensor | None = None, lo_a: float = LO_A,
                     ratio: float = BAND_RATIO, window: float = WINDOW, power: float = POWER, kappa: float = KAPPA,
                     rho_max: float = RHO_MAX, noise: str = NOISE, gain: str = "wiener",
                     info: dict | None = None, fsc_info: dict | None = None) -> torch.Tensor:
    """x (n^3, apix) regularised region by region from the statistics of half map h (default x; h is the raw half map
    when x is its density-modified version). mask: the solvent mask (its outside is h's noise region); fsc: the
    images' half-map FSC per shell (the low band's weight; with weights, the SNR the gains are scaled from); weights:
    x's own per-shell FSC (a density-modified map's cross-validated FSC); k_top: the highest frequency to regularise
    (cycles per box; default Nyquist - the caller low-passes after); var_map: the relative noise variance per voxel
    (1 / K(x)^2 of a gridding-corrected reconstruction; None: stationary). Returns the regularised map; info gets the
    noise per band, the effective samples, a local resolution map (A: the finest band whose gain is >= 0.5) and its
    distribution in the mask. fsc_info (default: the fsc tensor's own, abinitio.fsc_info_of): an fsc that is the
    unmasked fallback of a mask too tight for the mask correction (FSC bridge rule 2) does not set the noise inside
    the mask (its 1 - FSC is the whole box's noise share, not the masked half's): noise "fsc" then becomes the
    solvent estimator (info noise_from)."""
    n = x.shape[0]
    dev = x.device
    box_a = n * apix
    h = x if h is None else h
    kk = _kk(n, dev)
    k_top = n / 2 if k_top is None else float(k_top)
    ks = band_centres(n, apix, k_top, lo_a, ratio)
    Fh = torch.fft.rfftn(h.float())
    Fx = Fh if h is x else torch.fft.rfftn(x.float())
    iv = None if var_map is None else 1.0 / var_map.to(dev).float().clamp_min(1e-6)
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
    # the noise region is read by the solvent estimator and by info (each band's gain there, its size): not made for
    # a caller that asks for the map alone with the noise from the FSC (the report's regularised halves)
    region = None
    if noise == "solvent" or info is not None:
        region = noise_region(n, dev, mask, diameter_a / apix if diameter_a else 0.0)
        if int(region.sum()) < MIN_NOISE_VOXELS:      # a mask filling the box: the outer shell of the covered sphere
            region = noise_region(n, dev, None, 0.0)
    if noise == "fsc":
        mk = mask.to(dev).float()
        m2 = mk * mk
        Fm = torch.fft.rfftn(h.float() * mk)
        f_ = torch.as_tensor(fsc, device=dev).float().nan_to_num(0).clamp(0, 1)

        def _nshare(k_):
            i_ = k_.round().long().clamp(max=len(f_) - 1)
            return torch.where(k_ < len(f_) - 1, torch.sqrt(1 - f_[i_]), torch.ones_like(k_))
        nshare = _nshare(kk)
    # (CROP_BANDS) the bands below the top one on a cropped grid: what each needs there, cut once from the full spectra
    grids = {j: _band_grid(n, ks[j + 1]) for j in range(1, len(ks) - 1)} if CROP_BANDS and noise == "fsc" else {}
    grids = {j: m_ for j, m_ in grids.items() if m_ < n}
    if grids:
        m_max = max(grids.values())
        Fh_c, Fm_c = _crop(Fh, m_max), _crop(Fm, m_max)
        F2_c = _crop(torch.fft.rfftn(m2), m_max)                  # the mask's square (Parseval: the noise level)
        m2_mean = float(m2.mean())
        Fi_c = None if iv is None else _crop(torch.fft.rfftn(iv), m_max)
    # the low band: the global weight (every region holds signal there)
    u_kk = band_coordinate(kk, ks)                    # (every band's filter from it: one logarithm of the grid)
    phi0 = band_filter(kk, ks, 0, u_kk)
    w0 = _shell_weight(kk, fsc) if fsc is not None else torch.ones_like(kk)
    if weights is not None:
        w0 = _shell_weight(kk, weights)
    out = torch.fft.irfftn(Fx * phi0 * w0, s=x.shape)
    del phi0, w0
    # (info) the finest band with gain >= 0.5 (cycles per box), each band's mean gain in the mask and the noise region
    k_res = torch.full_like(out, ks[0]) if info is not None else None
    sel = mask > 0.5 if info is not None and mask is not None and bool((mask > 0.5).any()) else None
    same = Fx is Fh                 # x is h: band j of x is band j of h (made once where both are on the full grid)
    bands = []
    for j in range(1, len(ks)):
        phi = band_filter(kk, ks, j, u_kk)
        yx = None
        sig_px = window * n / ks[j]
        mj = grids.get(j, n)
        if mj < n:
            # band j is band-limited below ks[j + 1] and its square below twice that < mj / 2: its components, their
            # squares and the windowed power are exact on the mj^3 grid; P comes back by zero padding (the window's
            # spectrum at mj / 2 is negligible); N by Parseval with the mask's square cut to mj
            c_ = (mj / n) ** 3
            kc = _kk(mj, dev)
            phic = band_filter(kc, ks, j)
            ivc = None if Fi_c is None else _resample(Fi_c, n, mj)
            yh = torch.fft.irfftn(_crop(Fh_c, mj) * phic, s=(mj,) * 3) * c_
            e = yh * yh if ivc is None else yh * yh * ivc
            yn = torch.fft.irfftn(_crop(Fm_c, mj) * phic * _nshare(kc), s=(mj,) * 3) * c_
            yn2 = yn * yn if ivc is None else yn * yn * ivc
            N = float((yn2 * _resample(F2_c, n, mj)).mean()) / max(m2_mean, 1e-12)
            del yh, yn, yn2, ivc
            K = band_samples(phi, kk, ks, j, n, sig_px)
            if not N > 0:
                del e, phi
                continue
            P = torch.fft.irfftn(_pad(torch.fft.rfftn(e) * _gauss_spec(kc, mj, sig_px * mj / n), n), s=x.shape)
            P.div_(c_)
            del e, kc, phic
        else:
            P = None
        if P is None:
            if noise == "fsc":
                # the noise inside the mask: the masked half map's band power times the noise share 1 - FSC per shell
                # (before the half's own band: its arrays never sit beside that band's)
                yn = torch.fft.irfftn(Fm * phi * nshare, s=x.shape)
                # (with a gridding-correction variance map the local power is in units of var: so is the noise)
                yn2 = yn * yn if iv is None else yn * yn * iv
                N = float((yn2 * m2).sum() / m2.sum().clamp_min(1e-12))
                del yn2
                del yn
            yh = torch.fft.irfftn(Fh * phi, s=x.shape)
            e = yh * yh if iv is None else yh * yh * iv
            if same:
                yx = yh             # (kept for the output: the same transform was made a second time)
            del yh
            if noise != "fsc":
                N = float(torch.median(e[region])) / CHI2_MEDIAN
            K = band_samples(phi, kk, ks, j, n, sig_px)
            if not N > 0:
                del e, phi
                continue
            Fe = torch.fft.rfftn(e)
            del e                   # (before the window's transform: e is not held beside its spectrum and P)
            Fe *= _gauss_spec(kk, n, sig_px)
            P = torch.fft.irfftn(Fe, s=x.shape)
            del Fe
        rho = _snr_ratio(weights, fsc, ks[j], rho_max)
        # s = (P / N - 1 - kappa sqrt(2 / K)) clamped at 0, x rho; q = 2 s / (1 + 2 s) - in P's memory, the same
        # operations in the same order (no box-sized temporaries: five per band before)
        s = P.div_(N).sub_(1.0).sub_(kappa * math.sqrt(2.0 / K)).clamp_min_(0).mul_(rho)
        del P
        q = s.mul_(2)                 # the local FSC of the two halves' average this SNR implies: 2 s / (1 + 2 s)
        q.div_(1 + q)
        if gain == "hard":            # kept whole where the local SNR supports it (q >= 0.5), dropped below q 0.143
            g = q.sub_(0.143).div_(0.5 - 0.143).clamp_(0, 1)
        else:
            g = q if power == 1.0 else q ** power
        del s, q
        if info is not None and box_a / (2 * res_a) <= ks[j] <= box_a / res_a:
            sfrac = g.clone() if sfrac is None else sfrac + g
            sw += 1.0
        if yx is None:
            yx = torch.fft.irfftn(Fx * phi, s=x.shape)
        out += yx.mul_(g)
        del yx, phi
        if info is not None:
            k_res.masked_fill_(g >= 0.5, ks[j])
            gm = float(g[sel].mean()) if sel is not None else float(g.mean())
            bands.append(dict(res_a=round(box_a / ks[j], 2), noise=N, samples=round(K, 1), rho=round(rho, 3),
                              gain_mask=round(gm, 3), gain_noise=round(float(g[region].mean()), 4)))
        del g
    if info is not None:
        res_map = box_a / k_res
        rsel = res_map[sel] if sel is not None else res_map.reshape(-1)
        rsel = rsel[gpu.sample(len(rsel), 1_000_000, 0, dev)]
        q = torch.quantile(rsel, torch.tensor([0.05, 0.5, 0.95], device=dev))
        if sfrac is not None:
            info["signal_fraction"] = torch.fft.irfftn(torch.fft.rfftn(sfrac / sw) * _gauss_spec(
                kk, n, res_a / apix), s=x.shape).clamp(0, 1)
        info.update(res_map_a=res_map, res_p05_a=float(q[0]), res_median_a=float(q[1]), res_p95_a=float(q[2]),
                    bands=bands, noise_voxels=int(region.sum()), window=window, power=power, kappa=kappa,
                    lo_a=lo_a, ratio=ratio)
    return out


def stats(infos: list, mask: torch.Tensor, res_a: float) -> dict:
    """One iteration's summary from the two halves' infos: percentiles of the mean local resolution map in the mask
    (> 0.5), the share at the global resolution or finer and at twice it or coarser, and the halves' agreement (Pearson
    r of their local resolution maps in the mask: each made from its own half alone)."""
    sel = mask > 0.5
    if not bool(sel.any()):
        sel = torch.ones_like(mask, dtype=torch.bool)
    c0, c1 = infos[0]["res_map_a"][sel].float(), infos[1]["res_map_a"][sel].float()
    c = 0.5 * (c0 + c1)
    sub = gpu.sample(len(c), 1_000_000, 0, c.device)
    q = torch.quantile(c[sub], torch.tensor([0.05, 0.5, 0.95], device=c.device))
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
