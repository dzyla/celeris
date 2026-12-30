# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Template matching (celeris.tm2d), the search itself: the search space (orientations over the asymmetric unit,
defocus planes, the cascade's steps, the detection threshold), the per-pick statistics and columns, whitening, the
templates and their CTF rows, the memory budget, the whole-micrograph searches (exhaustive, per defocus plane, through
a low-rank basis), the site searches (sieve maxima, screen, local search, refinement) and the final picks. Moved
from celeris/tm2d.py (pure move); celeris.tm2d re-exports every name.
"""
from __future__ import annotations

import dataclasses
import math
import os
import shutil
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from . import cufft, gpu
from .abinitio import Volume, euler_to_matrix, local_rotations, rotz, sphere_directions, symmetry_ops
from .engine import Optics, ctf_2d, freqs
from .preprocess import _grid, crop_half
from .project import Project

if TYPE_CHECKING:
    from .tm2d import TemplateMatchSettings


# ---------------------------------------------------------------------------------------------- search space
def asym_directions(step_deg: float, sym: str = "C1") -> tuple[torch.Tensor, torch.Tensor]:
    """Viewing directions about step_deg apart (Fibonacci sphere) inside one asymmetric unit of the point group:
    (rot, tilt) deg. A and A S (S in the group) give the same image, and A S views along S^T d (d = A^T e_z = the
    third row of A), so of every orbit {S^T d} the direction with the largest projection on a generic axis is kept:
    an exact fundamental domain, the Fibonacci points' uniformity kept."""
    rot, tilt = sphere_directions(step_deg)
    if sym.upper() in ("C1", ""):
        return rot, tilt
    r, t = torch.deg2rad(rot.double()), torch.deg2rad(tilt.double())
    d = torch.stack([t.sin() * r.cos(), t.sin() * r.sin(), t.cos()], 1)          # (n, 3)
    ops = symmetry_ops(sym).double()                                               # (S, 3, 3), identity first
    orbit = torch.einsum("sji,nj->nsi", ops, d)                                     # S^T d
    u = torch.tensor([0.2311, 0.4865, 0.8426], dtype=torch.float64)
    u = u / u.norm()
    keep = (orbit @ u).argmax(1) == 0
    return rot[keep], tilt[keep]


def orientations(step_deg: float, psi_step: float, sym: str = "C1") -> torch.Tensor:
    """Rotation matrices (n, 3, 3) of the search: the asymmetric unit's directions x every in-plane angle."""
    rot, tilt = asym_directions(step_deg, sym)
    n_psi = max(1, int(round(360.0 / psi_step)))
    psi = torch.arange(n_psi, dtype=torch.float32) * (360.0 / n_psi)
    R = rot[:, None].expand(-1, n_psi).reshape(-1)
    T = tilt[:, None].expand(-1, n_psi).reshape(-1)
    P = psi[None, :].expand(len(rot), -1).reshape(-1)
    return euler_to_matrix(R, T, P)


def defocus_planes(range_a: float, step_a: float) -> np.ndarray:
    if range_a <= 0 or step_a <= 0:
        return np.zeros(1)
    n = int(math.floor(range_a / step_a + 1e-6))
    return np.arange(-n, n + 1) * float(step_a)


def cascade_step_for(diameter_a: float, sieve_res_a: float, cap: float = 6.5) -> float:
    """The cascade's sieve step (deg): half a step moves the particle's edge (diameter / 2 from the centre) by 0.75 x
    the sieve's resolution (60S, 342 A at 8 A: 4.0 deg), at most cap (beta-gal, 198 A: 6.5). The sieve's grid limits
    the recall: lamellae (EMPIAR-11544) images 105 + 138, our exhaustive detections found at 5.0 / 4.5 / 4.0 deg:
    0.916 / 0.957 / 0.970 (the shallowest depth tercile 0.885 / 0.930 / 0.959), sieve 31 / 42 / 59 s on an RTX
    2080 Ti; a lower screen_z or a wider middle stage gained 0 - 2 of 810 (at 5.0 deg the true pose's sieve z is
    ~1.3 above the nearest grid orientation's)."""
    if not diameter_a or diameter_a <= 0:
        return cap
    return float(min(cap, math.degrees(1.49 * sieve_res_a / (0.5 * diameter_a))))


def sieve_step_for(diameter_a: float, sieve_res_a: float, cap: float = 6.5) -> float:
    """The sieve's angular step (deg) for a particle of this diameter: a turn by half the step moves its edge
    (diameter / 2 from the centre) by 0.7 x the sieve's resolution, at most cap (beta-gal, 198 A at 8 A: 6.5 deg; the
    60S ribosome, 342 A: 3.75 deg)."""
    if not diameter_a or diameter_a <= 0:
        return cap
    return float(min(cap, math.degrees(1.4 * sieve_res_a / (0.5 * diameter_a))))


def depth_grid(range_a: float, res_a: float, wavelength_a: float, n: int = 0) -> np.ndarray:
    """Defocus offsets (A) a search at res_a tries so a particle anywhere in +-range_a is within half a spacing of
    one: n planes (0: the fewest odd number at most res^2 / wavelength apart - the CTF phase error pi lambda dz k^2
    then stays <= pi / 2 at res_a midway between two planes), evenly over the range with the central plane among them
    for an odd n. 1 (or no range): the central plane."""
    if range_a <= 0 or n == 1:
        return np.zeros(1)
    if n <= 0:
        sp = res_a * res_a / wavelength_a
        n = 2 * max(0, int(math.ceil(range_a / sp - 0.5))) + 1
    if n == 1:
        return np.zeros(1)
    step = 2.0 * range_a / n
    return -range_a + step * (np.arange(n) + 0.5)


def threshold_for(n_pixels: float, n_trials: float, false_positives: float = 1.0) -> float:
    """z at which false_positives of n_pixels x n_trials independent N(0, 1) values are expected above it (cisTEM:
    sqrt(2) erfcinv(2 / (pixels x trials)))."""
    from scipy.special import erfcinv
    p = min(0.5, max(false_positives, 1e-12) / max(n_pixels * n_trials, 1.0))
    return float(math.sqrt(2.0) * erfcinv(2.0 * p))


# ---------------------------------------------------------------------------------------------- per-pick statistics
# Columns every pick carries besides its z (score), cc, local_mean / local_std (picks table) - the statistics of the
# search at the pick (Zhang, Grant & Grigorieff 2026 filter picks by such numbers: their 2DTM p-value from z and SNR, the
# mean and spread of the correlation over the orientations at the pick) and its micrograph's CTF fit and ice:
#   snr          the best correlation over the noise level of a correlation: the micrograph is whitened to unit variance
#                per pixel and every template has unit norm, so a correlation on noise is N(0, 1) and snr = cc (cisTEM's
#                SNR divides its MIP by the correlation's standard deviation over the whole search; at a particle the
#                per-pixel sd is larger - 3-4 on the synthetic test - which lowers z but not snr)
#   search_mean  the mean of the correlation over the sampled orientations x defocus planes at the pick's pixel (= local_mean)
#   search_sd    their standard deviation (z = (cc - search_mean) / search_sd)
#   log_p        -log10 p, p = max(p_N(z), p_N(snr)), p_N(t) = 1 - (1 - Q(t))^N, Q the standard normal upper tail and N
#                the trials per pixel (orientations x defocus planes). Celeris's own definition, not cisTEM's 2DTM
#                p-value (Zhang et al. 2025 fit the joint noise distribution of probit-transformed z and SNR): p_N(t) is
#                the chance that the best of N independent N(0, 1) correlations at one pixel reaches t - neighbouring
#                orientations are correlated, so the effective N is smaller and p_N conservative; the maximum of the
#                two p's is an intersection-union test, valid whatever the dependence between z and SNR (a pick is
#                significant only when both statistics are). Expected false picks per micrograph at this score:
#                pixels x p, so log_p >= log10(pixels / false_positives) is the z threshold's rule when snr >= z.
#   ctf_fit_res, ctf_failed, ice_ring, ice_share, ice_a   the micrograph's (MotionCtf; ice_a: A above the thinnest ice of
#                the MotionCtf job's micrographs, preprocess.relative_thickness)
STAT_COLUMNS = ("snr", "log_p", "search_mean", "search_sd")
MIC_COLUMNS = ("ctf_fit_res", "ctf_failed", "ice_ring", "ice_share", "ice_a")
PICK_COLUMNS = STAT_COLUMNS + MIC_COLUMNS            # (Extract copies them into its particles: filtersel / ParticleSets)
COLUMN_NAMES = {"score": "z-score", "snr": "SNR (best correlation / the micrograph's noise sd)",
                "log_p": "-log10 p (z and SNR combined)", "search_mean": "mean correlation over orientations at the pick",
                "search_sd": "sd of the correlation over orientations at the pick", "cc": "best correlation",
                "ctf_fit_res": "CTF fit of the micrograph (A)", "ctf_failed": "untrusted CTF fit (1)",
                "ice_ring": "water ring of the micrograph (%)", "ice_share": "ice area of the micrograph (region map)",
                "ice_a": "ice thickness of the micrograph (A above the thinnest)",
                "defocus_offset": "depth: defocus offset (A)", "region": "P(ice) at the pick"}


def log_p_max(t, n_trials: float) -> np.ndarray:
    """-log10 of p_N(t) = 1 - (1 - Q(t))^N (the best of N independent N(0, 1) values reaching t), stable in the tails."""
    from scipy.special import log_ndtr
    t = np.asarray(t, np.float64)
    n = max(float(n_trials), 1.0)
    lq = log_ndtr(-t)                                  # ln Q(t)
    with np.errstate(over="ignore", invalid="ignore"):
        lp = np.where(lq + np.log(n) < -7.0, np.log(n) + lq,            # p ~ N Q (relative error < 1e-3)
                      np.log(np.clip(-np.expm1(n * np.log1p(-np.exp(np.minimum(lq, -1e-300)))), 1e-300, 1.0)))
    return -lp / np.log(10.0)


def match_statistics(cc, mean, sd, n_trials: float, sd_ref: float = 1.0) -> dict:
    """Per pick: snr, log_p, search_mean, search_sd (see STAT_COLUMNS) from its best correlation cc, the mean / sd of
    the correlation over the trials at its pixel and the trials per pixel. sd_ref: the noise sd of a correlation (1:
    the whitened micrograph's)."""
    cc, mean, sd = (np.asarray(v, np.float64) for v in (cc, mean, sd))
    sd_ref = max(float(sd_ref), 1e-12)
    z = (cc - mean) / np.maximum(sd, 1e-12)
    snr = cc / sd_ref
    lp = np.minimum(log_p_max(z, n_trials), log_p_max(snr, n_trials))
    return dict(snr=snr.astype(np.float32), log_p=lp.astype(np.float32), search_mean=mean.astype(np.float32),
                search_sd=sd.astype(np.float32))


_MIC_VALUES: dict = {}                               # (root, job id) -> (catalog signature, mic_values)


def mic_values(project: Project, mic_job) -> dict:
    """movie id -> its micrograph's MIC_COLUMNS (NaN where unknown) from the MotionCtf job's catalog rows. Kept per
    job until its micrograph rows change (count, latest and summed write times: one indexed aggregate), so a page
    poll does not read and parse every micrograph row again."""
    jid = int(mic_job.id if hasattr(mic_job, "id") else mic_job)
    try:
        with project._db() as c:
            sig = tuple(c.execute("SELECT COUNT(*), MAX(created), TOTAL(created) FROM micrographs WHERE job_id=?",
                                  (jid,)).fetchone())
    except Exception:                                 # noqa: BLE001 - read them below
        sig = None
    key = (os.path.abspath(project.root), jid)
    hit = _MIC_VALUES.get(key)
    if sig is not None and hit is not None and hit[0] == sig:
        return hit[1]
    out = _mic_values(project, jid)
    if sig is not None:
        if len(_MIC_VALUES) > 32:
            _MIC_VALUES.clear()
        _MIC_VALUES[key] = (sig, out)
    return out


def _mic_values(project: Project, mic_job) -> dict:
    import json
    mi = project.micrographs(mic_job)
    if not len(mi):
        return {}
    meta = []
    for m in mi["meta"]:
        try:
            meta.append(json.loads(m) if isinstance(m, str) else (m or {}))
        except ValueError:
            meta.append({})

    def num(k):
        return np.array([np.nan if d.get(k) is None else float(d[k]) for d in meta], np.float64)
    res = np.asarray(mi["ctf_fit_res"], np.float64)
    failed = np.array([1.0 if d.get("ctf_failed") else 0.0 for d in meta])
    ice_a = np.full(len(mi), np.nan)
    try:
        from .preprocess import ICE_MFP_A, relative_thickness
        mfp = project.job(mic_job).params.get("ice_mfp_a", ICE_MFP_A)
        ice_a = relative_thickness(num("exposure_e_a2"), mfp)
    except Exception:                                 # noqa: BLE001 - no exposures: no thickness
        pass
    cols = dict(ctf_fit_res=res, ctf_failed=failed, ice_ring=num("ice_ring"), ice_share=num("ice_share"), ice_a=ice_a)
    return {int(m): {k: float(v[i]) for k, v in cols.items()} for i, m in enumerate(mi["movie_id"].astype(int))}


def stat_columns(z: dict, n_trials: float, mics: dict | None = None) -> dict:
    """The PICK_COLUMNS a picks table lacks (TemplateMatch jobs made before they were stored), made from what it holds:
    search_sd = (cc - local_mean) / score, snr = cc, the micrograph values from mics (mic_values) by its movie column.
    Returns only the columns added."""
    out = {}
    n = len(z["score"])
    if any(c not in z for c in STAT_COLUMNS) and {"cc", "local_mean", "score"} <= set(z):
        cc = np.asarray(z["cc"], np.float64)
        mu = np.asarray(z["local_mean"], np.float64)
        sc = np.asarray(z["score"], np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            sd = np.where(np.abs(sc) > 1e-6, (cc - mu) / sc, np.nan)
        st = match_statistics(cc, mu, sd, n_trials)
        out.update({k: v for k, v in st.items() if k not in z})
    if mics is not None and "movie" in z and any(c not in z for c in MIC_COLUMNS):
        mv = np.asarray(z["movie"], np.int64)
        for c in MIC_COLUMNS:
            if c not in z:
                out[c] = np.array([mics.get(int(m), {}).get(c, np.nan) for m in mv], np.float32) if n else \
                    np.zeros(0, np.float32)
    return out


def nice_up(n: int) -> int:
    """The smallest FFT-friendly even size (2^a 3^b 5^c) >= n."""
    from .picking import NICE
    n = int(math.ceil(n))
    return next((b for b in NICE if b >= n and b % 2 == 0), n + n % 2)


def smooth_sizes(n: int, span: float = 1.12, k: int = 4) -> list[int]:
    """The k smallest even 2^a 3^b 5^c 7^d sizes in [n, span x n] (at least the smallest one >= n)."""
    n = int(math.ceil(n))
    out = []
    m = n + n % 2
    while len(out) < k and (m <= span * n or not out):
        r = m
        for p in (2, 3, 5, 7):
            while r % p == 0:
                r //= p
        if r == 1:
            out.append(m)
        m += 2
    return out


_GRIDS: dict = {}


def fft_grid(my: int, mx: int, dev) -> tuple[int, int]:
    """The padded grid (Ny, Nx) for whole-micrograph correlations: of the 2-3-5-7-smooth even sizes up to 12 % above
    each side, the pair whose batched inverse transform is fastest on this device (timed once per shape). An
    unpadded side with a large prime factor runs cuFFT's slow path: the binned lamella micrograph's 1084 x 1526
    (4 x 271, 2 x 7 x 109) took 233 of the sieve's ~370 us per template on an RTX 4500 Ada; on an RTX 5090 its
    inverse transform 72 us vs 45 - 48 at 1092 x 1536 / 1152 x 1536."""
    key = (str(dev), my, mx)
    if key in _GRIDS:
        return _GRIDS[key]
    ys, xs = smooth_sizes(my), smooth_sizes(mx)
    best = (ys[0], xs[0])
    if gpu.is_gpu(dev) and (len(ys) > 1 or len(xs) > 1):
        try:
            tbest = float("inf")
            for Ny in ys:
                for Nx in xs:
                    X = torch.zeros((8, Ny, Nx // 2 + 1), dtype=torch.complex64, device=dev)
                    torch.fft.irfft2(X, s=(Ny, Nx))
                    gpu.synchronize(dev)
                    t0 = time.perf_counter()
                    for _ in range(3):
                        torch.fft.irfft2(X, s=(Ny, Nx))
                    gpu.synchronize(dev)
                    dt = (time.perf_counter() - t0) * (1 + 0.02 * ((Ny * Nx) / (ys[0] * xs[0]) - 1))
                    del X
                    if dt < tbest:
                        tbest, best = dt, (Ny, Nx)
        except Exception:                            # noqa: BLE001 - out of memory or no timer: the smallest
            best = (ys[0], xs[0])
    _GRIDS[key] = best
    return best


# ---------------------------------------------------------------------------------------------- micrograph
@dataclass
class Whitened:
    image: torch.Tensor                 # (ny, nx) whitened, unit variance, white protein (dark particles negated)
    apix: float                         # its pixel size (A), along y
    dk: float                           # spacing of the whitening curve (1/A)
    curve: torch.Tensor                 # 1 / sqrt(radial power spectrum) per shell of dk
    inside: tuple                       # (x0, x1, y0, y1) the real area (padded borders excluded), px of image
    apix_x: float = 0.0                 # along x (each size rounds to even pixels on its own)

    def xy_a(self, yx: np.ndarray) -> np.ndarray:
        """Positions (n, 2) in px of the image, (y, x), as (x, y) in A."""
        return yx[:, ::-1] * np.array([self.apix_x, self.apix])

    def to(self, yx: np.ndarray, other: "Whitened") -> np.ndarray:
        """Positions in px of this image, (y, x), in px of another binning of the micrograph (nearest)."""
        return np.round(yx * np.array([self.apix / other.apix, self.apix_x / other.apix_x])).astype(np.int64)


def whiten(mic: torch.Tensor, apix: float, work_apix: float, dark: bool = True, bounds=None) -> Whitened:
    """The micrograph Fourier-binned to ~work_apix and whitened: its spectrum divided by the square root of its
    radially averaged power (lightly smoothed over shells), so the noise is white with unit variance per pixel.
    bounds: the area searched ((x0, x1, y0, y1) in mic's pixels; None: picking.valid_bounds of mic - a decoy copy is
    searched over its micrograph's, tmfdr)."""
    from .picking import valid_bounds
    ny, nx = mic.shape
    wa = max(apix, work_apix)
    my, mx = int(round(ny * apix / wa / 2)) * 2, int(round(nx * apix / wa / 2)) * 2
    # an odd width at the micrograph's own sampling rounded up (95 -> 96): its spectrum has one column fewer than that
    # grid (index_add_ size error on every micrograph) - the width alone is held at the input's (an odd height
    # rounded up ran: its sampling is kept as it was)
    mx = min(mx, nx - nx % 2)
    wa = apix * ny / my
    x = mic.float()
    Fm = crop_half(torch.fft.rfft2(x - x.mean(), norm="forward"), my, mx)
    ky, kx = _grid(my, mx, wa, mic.device)
    kr = torch.sqrt(ky * ky + kx * kx)
    dk = 1.0 / (max(my, mx) * wa)
    idx = torch.round(kr / dk).long()
    n = int(idx.max()) + 1
    p = Fm.real ** 2 + Fm.imag ** 2
    w = torch.ones_like(p)
    w[:, 0] = 0.5                                      # the kx = 0 column holds each frequency and its mate
    # shell sums in a fixed order: on a GPU index_put_(accumulate=True) (sorted sums) - index_add_'s float atomics there
    # summed in another order every run, so the whitened image, and every score after it, differed run to run (z by
    # ~1e-6, candidates near the cut-off came and went: 2,328 / 2,330 on one lamella image); on the CPU index_add_
    # (sequential there; index_put_'s accumulate is the one with atomics on the CPU)
    ii = idx.reshape(-1)
    if mic.device.type == "mps":                       # (MPS: index_put_'s accumulate adds with atomics too - the
        iic = ii.cpu()                                 # whitened image differed run to run: on the CPU, in order)

        def shells(v):
            return torch.zeros(n).index_add_(0, iic, v.cpu()).to(mic.device)
    elif gpu.is_gpu(mic.device):
        def shells(v):
            return torch.zeros(n, device=mic.device).index_put_((ii,), v, accumulate=True)
    else:
        def shells(v):
            return torch.zeros(n, device=mic.device).index_add_(0, ii, v)
    cnt = shells(w.reshape(-1))
    psd = shells((p * w).reshape(-1)) / cnt.clamp_min(1e-9)
    k = torch.tensor([1.0, 2.0, 3.0, 2.0, 1.0], device=mic.device) / 9
    psd = F.conv1d(F.pad(psd[None, None], (2, 2), mode="replicate"), k[None, None])[0, 0]
    curve = 1.0 / torch.sqrt(psd.clamp_min(psd[1:].max() * 1e-12))
    curve[0] = 0.0
    Fw = Fm * curve[idx]
    img = torch.fft.irfft2(Fw, s=(my, mx), norm="forward")
    x0, x1, y0, y1 = valid_bounds(mic) if bounds is None else (int(v) for v in bounds)
    s = my / ny
    inside = (int(x0 * s), int(math.ceil(x1 * s)), int(y0 * s), int(math.ceil(y1 * s)))
    # unit variance in the area searched: a padded border (valid_bounds: flat or repeated rows) holds little of the
    # whitened image's variance, and scaled over the whole image the noise inside read above 1 (borders of 10 % of
    # each side: 1.24) - every correlation, and so the snr column, with it. No border: the whole image, as before.
    core = img[max(0, inside[2]):min(my, inside[3]), max(0, inside[0]):min(mx, inside[1])]
    if core.numel() < 4 or core.shape == img.shape:
        core = img
    img = img / core.std().clamp_min(1e-12)
    if dark:
        img = -img
    return Whitened(img, wa, dk, curve, inside, apix * nx / mx)


# ---------------------------------------------------------------------------------------------- templates
def prepare_map(vol: np.ndarray, apix: float, b: int, work_apix: float, res_a: float, diameter_a: float = 0.0,
                mask: bool = True, omit: tuple = (), dev=None, sym: str = "C1",
                weight=None) -> tuple[torch.Tensor, torch.Tensor | None, float]:
    """The template map at work_apix in a b^3 box: solvent-masked (masking.auto_mask), the omitted sphere zeroed
    (soft edge; at every symmetry copy of its centre), times weight (a (b, b, b) tensor or a function of (b, work_apix,
    dev) giving one: tmomit's omitted atoms), low-passed to res_a. Returns (map, its mask, diameter from the mask (A))."""
    from .jobs import map_to_box
    from .masking import auto_mask
    dev = dev or gpu.default()
    v = map_to_box(np.asarray(vol, np.float32), apix, b, work_apix).to(dev)
    m = None
    if mask:
        try:
            m = auto_mask(v, work_apix, res_a=max(res_a, 4.0), diameter_a=diameter_a or None).to(dev).float()
        except Exception:                            # noqa: BLE001 - a map auto_mask cannot handle: a soft sphere
            m = None
    zz, yy, xx = torch.meshgrid(*(torch.arange(b, device=dev, dtype=torch.float32) - b // 2,) * 3, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy + zz * zz) * work_apix
    if m is None:
        r = 0.5 * (diameter_a or 0.8 * b * work_apix)
        m = torch.clamp((r + 6.0 - rr) / 6.0, 0, 1)
    diam = float(2 * rr[m > 0.5].max()) if bool((m > 0.5).any()) else diameter_a
    v = v * m
    if omit:
        v = v * omit_weight_sym(b, work_apix, omit, sym, dev)
    if weight is not None:
        v = v * (weight(b, work_apix, dev) if callable(weight) else torch.as_tensor(weight, device=dev).float())
    v = lowpass3d(v, work_apix, res_a)
    return v, m, diam


def omit_weight(b: int, apix: float, omit: tuple, dev) -> torch.Tensor:
    """1 outside, 0 inside the omitted sphere (x, y, z, radius) A from the box centre, a 2 A soft edge."""
    x, y, z, r = (float(v) for v in omit)
    zz, yy, xx = torch.meshgrid(*(torch.arange(b, device=dev, dtype=torch.float32) - b // 2,) * 3, indexing="ij")
    d = torch.sqrt((xx * apix - x) ** 2 + (yy * apix - y) ** 2 + (zz * apix - z) ** 2)
    return torch.clamp((d - r) / 2.0, 0, 1)


def lowpass3d(v: torch.Tensor, apix: float, res_a: float, edge: float = 0.1) -> torch.Tensor:
    """Cosine-edged low-pass to res_a (the edge from (1 - edge) / res_a to 1 / res_a)."""
    n = v.shape[0]
    f = torch.fft.fftfreq(n, d=apix, device=v.device)
    fz = torch.fft.rfftfreq(n, d=apix, device=v.device)
    k = torch.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + fz[None, None, :] ** 2)
    return torch.fft.irfftn(torch.fft.rfftn(v) * _lp(k, res_a, edge), s=v.shape)


def _lp(k: torch.Tensor, res_a: float, edge: float = 0.1) -> torch.Tensor:
    k1, k0 = 1.0 / res_a, (1.0 - edge) / res_a
    return torch.where(k <= k0, 1.0, torch.where(k >= k1, 0.0, 0.5 + 0.5 * torch.cos(math.pi * (k - k0) / (k1 - k0))))


class Templates:
    """Projections of a template Volume at orientations A, times the CTF at given defocus planes, the micrograph's
    whitening curve and the band (res_a, no DC), each scaled to zero mean and unit norm in real space (b x b)."""

    def __init__(self, vol: Volume, apix: float, res_a: float, optics: Optics, wh: Whitened, bfactor: float = 0.0):
        self.vol, self.b, self.apix, self.optics = vol, vol.b, apix, optics
        # (a negative setting means "from the micrograph" - Search.template_b resolves it; here it is none)
        self.res_a, self.wh, self.bfactor = res_a, wh, max(0.0, float(bfactor))
        bfactor = self.bfactor
        dev = vol.dev
        self.fy, self.fx = freqs(self.b, dev)
        kr = torch.sqrt(self.fy[:, None] ** 2 + self.fx[None, :] ** 2) / (self.b * apix)
        idx = torch.round(kr / wh.dk).long().clamp(max=len(wh.curve) - 1)
        filt = wh.curve.to(dev)[idx] * _lp(kr, res_a, 0.05)
        if bfactor:
            filt = filt * torch.exp(-bfactor * kr * kr / 4)
        filt[0, 0] = 0.0
        self.filt = filt

    def ctf(self, ctf_p: torch.Tensor) -> torch.Tensor:
        """(n_df, b, bh): the CTF of each row of ctf_p (n_df, 6) times the filter."""
        return ctf_2d(ctf_p.to(self.vol.dev).float(), self.optics, self.fy, self.fx, self.b * self.apix,
                      bfactor=False) * self.filt

    def make(self, A: torch.Tensor, C: torch.Tensor, dtype=None) -> torch.Tensor:
        """Real templates (n, n_df, b, b) for orientations A (n, 3, 3) and filters C (n_df, b, bh) from ctf(); made in
        place where it can (one filter: the projections multiplied in place). dtype (float16): returned at that
        precision, scaled and converted in one pass - the mean is not subtracted there, the filter has no DC (filt[0,
        0] = 0: every template's mean is zero to rounding), which saves three of the five passes over the float32
        templates the screen stage made per site (lamella crop, RTX 4500 Ada: make 6.5 of the screen's 8.8 s)."""
        if C.shape[0] == 1:                            # (the filter applied inside the projection kernel)
            X = project(self.vol, A, scale=C[0])[:, None]
        else:
            P = project(self.vol, A)
            X = P[:, None] * C[None]
            del P
        t = torch.fft.irfft2(X, s=(self.b, self.b), norm="forward")
        del X
        if dtype is not None and dtype != t.dtype:
            nrm = torch.linalg.vector_norm(t, dim=(-2, -1), keepdim=True).clamp_min_(1e-12)
            if t.device.type == "mps":                 # (torch 2.15's MPS has no float32 / float32 -> float16 out=
                return t.div_(nrm).to(dtype)           # kernel: "div_true_strided_half_float"; the same numbers)
            out = torch.empty(t.shape, dtype=dtype, device=t.device)
            return torch.div(t, nrm, out=out)
        t -= t.mean((-2, -1), keepdim=True)
        t /= t.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        return t

    def bytes_per(self, n_df: int) -> int:
        """GPU memory make() needs per orientation (projection, filtered spectra, the irfft's copy, the templates)."""
        bh = self.b // 2 + 1
        return int(self.b * bh * 8 * (1 + 2 * n_df) + n_df * self.b * self.b * 4 * 1.5)


# ---------------------------------------------------------------------------------------------- template envelope
# bfactor < 0 (TemplateMatchSettings): the template's B-factor from each micrograph's own power spectrum. The
# particle's signal falls off with the data's envelope a(k) (dose, motion, detector, radiation damage) and the
# matched filter carries that envelope: a template made as the map is (B 0) weights the high resolution too much.
# The Thon rings measure it: E|F(k)|^2 = N(|k|) + A T(|k|) exp(-B |k|^2 / 2) CTF^2(k) on the search's working grid
# (N a smooth background, T the template's radially averaged power - a template blurred or sharpened already gives a
# B relative to it -, CTF^2 at the micrograph's fit), (N, A) by least squares, B by the likelihood of the power
# (exponential) on a grid. Neither picks nor scores enter. ENV_DDF: a defocus offset first (a fit 100 - 400 A off left
# its rings out of phase at 5 - 8 A and read as a high B); then the CTF^2 averaged over a specimen thickness t
# (McMullan et al. 2015; ENV_T): where thickness explains the fading rings, as on lamellae and cells, the B left is
# small or negative and the template stays as it is (B is never below 0: a template is not sharpened). No rings above
# the background (ENV_MIN_DLL): 0. Measured (records/benchmarks/tm2d-template-envelope.md; deposited picks, Ada):
# held-out apoferritin, 16 images, cascade recall 0.405 -> 0.519, precision 0.854 -> 0.845, 10.4 -> 15.9 s (the
# near-miss step has more candidates), Fast search 0.192 -> 0.255 at 0.65 -> 0.70 s; panel apoferritin 0.708 -> 0.833
# (precision 0.834 -> 0.824), a C8 channel 0.105 -> 0.138 (0.438 -> 0.393), 80S 0.986 -> 1.0; lamellae and cells B 0,
# the same picks; false picks on phase-randomised copies 2 -> 6 of 53 (cascade), 0 -> 2 (Fast).
ENV_RES_LO = 10.0                      # A: the fit's band starts here (below: solvent and ice contrast, not the particle's)
ENV_RES_HI = 4.2                       # A: ... ends here (the water ring of vitreous ice lies at 3.4 - 3.9 A) or at res_a
ENV_DDF = np.arange(-600.0, 601.0, 100.0)      # A: defocus offsets tried (thin specimen)
ENV_B = np.arange(-100.0, 401.0, 20.0)         # A^2: the B grid (refined by a parabola)
ENV_T = np.arange(0.0, 3001.0, 250.0)          # A: specimen thicknesses tried
ENV_MIN_DLL = 12.0                     # log-likelihood the rings must gain over a smooth spectrum (2 dll = chi^2(1) at 1e-6)


def template_power(vol_map: torch.Tensor, apix: float) -> tuple[torch.Tensor, float]:
    """The template's power per Fourier shell of its own grid (float64) and the shell width (1/A)."""
    b = vol_map.shape[0]
    dev = gpu.exact_device(vol_map.device)
    V = torch.fft.rfftn(vol_map.to(dev).double())
    f = torch.fft.fftfreq(b, d=apix, device=dev).double()
    fh = torch.fft.rfftfreq(b, d=apix, device=dev).double()
    k = torch.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + fh[None, None, :] ** 2)
    dk = 1.0 / (b * apix)
    i = torch.round(k / dk).long().reshape(-1)
    n = int(i.max()) + 1
    m = torch.full((b // 2 + 1,), 2.0, dtype=torch.float64, device=dev)     # (a half spectrum: each column but the
    m[0] = 1.0                                                              # first and an even box's last stands
    if b % 2 == 0:                                                          # for itself and its mate)
        m[-1] = 1.0
    m = m.expand(b, b, -1).reshape(-1)
    pw = (V.real ** 2 + V.imag ** 2).reshape(-1) * m
    cnt = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, i, m)
    return torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, i, pw) / cnt.clamp_min(1), dk


def envelope_bfactor(mic: torch.Tensor, apix: float, work_apix: float, ctf: tuple, optics: Optics, tpow: tuple,
                     res_a: float, nu: int = 128, nc: int = 16) -> dict:
    """The template B-factor for this micrograph (the comment above): b (>= 0, what the search uses), the fitted
    value, the defocus offset and thickness of the best model, and the log-likelihood gains of the rings over a smooth
    spectrum (dll_rings) and of the thickness over a thin specimen (dll_t). ctf: (du, dv, angle, phase deg); tpow:
    template_power of the search's template."""
    du, dv, ang, ph = (float(v) for v in ctf)
    out = dict(b=0.0, fit=None, ddf=0.0, t=0.0, dll_rings=0.0, dll_t=0.0)
    hi = max(ENV_RES_HI, float(res_a))
    if du + dv <= 0 or hi >= ENV_RES_LO or getattr(optics, "no_ctf", False):
        return out
    # the physical CTF (its rings), whatever the images' correction: phase flipping, CTF-multiplied or refocused
    # images keep their own CTF in the search, not here
    optics = dataclasses.replace(optics, phase_flip=False, premultiplied=False, refocus=())
    dev = gpu.exact_device(mic.device)
    ny, nx = mic.shape
    wa = max(apix, work_apix)
    my, mx = int(round(ny * apix / wa / 2)) * 2, int(round(nx * apix / wa / 2)) * 2
    mx = min(mx, nx - nx % 2)
    wa, wx = apix * ny / my, apix * nx / mx
    x = mic.float()
    Fm = crop_half(torch.fft.rfft2(x - x.mean(), norm="forward"), my, mx).to(dev)
    fy = torch.fft.fftfreq(my, d=wa, device=dev)
    fx = torch.fft.rfftfreq(mx, d=wx, device=dev)
    u = fy[:, None] ** 2 + fx[None, :] ** 2
    u0, u1 = 1.0 / ENV_RES_LO ** 2, 1.0 / hi ** 2
    sel = (u >= u0) & (u <= u1)
    sel[:, 0] = False                                  # the kx = 0 column holds each frequency and its mate: left out
    us = u[sel].double()
    ps = (Fm.real ** 2 + Fm.imag ** 2)[sel].double()
    del Fm, x
    if len(us) < 1000 or not float(ps.mean()) > 0:
        return out
    iu = ((us - u0) / (u1 - u0) * nu).long().clamp(0, nu - 1)
    Tsh, dk = tpow
    Tsh = Tsh.to(dev)
    lam = optics.wavelength
    span = u1 - u0
    # the background's hat functions in |k|^2, two CTF periods (1 / (lambda defocus) in |k|^2) apart
    sp = min(max(2.0 / (lam * max(1000.0, 0.5 * (du + dv))), span / 16), span / 3)
    knots = torch.linspace(u0, u1, int(math.ceil(span / sp)) + 1, device=dev, dtype=torch.float64)
    Bg = torch.as_tensor(ENV_B, device=dev, dtype=torch.float64)

    def bins(c):
        """Mean power, count, |k|^2 and CTF^2 per (|k|^2, CTF^2) bin."""
        b = iu * nc + (c * nc).long().clamp(0, nc - 1)
        nb = nu * nc
        z = lambda v: torch.zeros(nb, dtype=torch.float64, device=dev).index_add_(0, b, v)   # noqa: E731
        n = z(torch.ones_like(us))
        ok = n > 0
        n = n[ok]
        U = z(us)[ok] / n
        kb = torch.sqrt(U) / dk
        j = kb.floor().long().clamp(0, len(Tsh) - 2)
        w = (kb - j).clamp(0, 1)
        T = Tsh[j] * (1 - w) + Tsh[j + 1] * w
        return n, z(ps)[ok] / n, U, z(c)[ok] / n, T / T.mean().clamp_min(1e-300)

    def fit(n, P, U, G):
        """Log-likelihood of P = hats(U) @ c + A G (G: (m,) or (g, m) ring terms; A >= 0), by reweighted least squares."""
        H = (1 - (U[:, None] - knots[None]).abs() / (knots[1] - knots[0])).clamp_min(0)
        G = G[None] if G.dim() == 1 else G
        X = torch.cat([H[None].expand(len(G), -1, -1), G[..., None]], 2)              # (g, m, K + 1)
        mu = P[None].expand(len(G), -1).clone()
        floor = max(float(P.min()), 1e-6 * float(P.mean())) * 1e-3   # (a bin of zero power: no zero weight)
        for _ in range(4):
            w = n[None] / mu.clamp_min(floor) ** 2
            M = X.transpose(1, 2) @ (X * w[..., None])
            r = X.transpose(1, 2) @ (w * P[None])[..., None]
            M = M + torch.eye(M.shape[-1], device=dev, dtype=M.dtype) * (1e-10 * M.diagonal(dim1=1, dim2=2).mean(1))[:, None, None]
            coef = torch.linalg.solve(M, r)[..., 0]
            neg = coef[:, -1] < 0
            if bool(neg.any()):                       # A < 0 is no CTF: those take the background alone
                Mh = M[:, :-1, :-1]
                coef = torch.where(neg[:, None], torch.cat([torch.linalg.solve(Mh, r[:, :-1])[..., 0],
                                                            torch.zeros_like(coef[:, -1:])], 1), coef)
            mu = (X @ coef[..., None])[..., 0].clamp_min(floor)
        return -(n[None] * (torch.log(mu) + P[None] / mu)).sum(1)

    rows = torch.tensor([[du + d, dv + d, ang, ph, 0.0, 1.0] for d in ENV_DDF], dtype=torch.float32, device=dev)
    best = None
    for i in range(len(rows)):
        c = (ctf_2d(rows[i:i + 1], optics, fy, fx, 1.0, bfactor=False)[0][sel].double() ** 2)
        n, P, U, C, T = bins(c)
        L = fit(n, P, U, T[None] * torch.exp(-Bg[:, None] * U[None] / 2) * C[None])
        if best is None or float(L.max()) > best[0]:
            best = (float(L.max()), i, (n, P, U, C, T))
    n, P, U, C, T = best[2]
    ll_thin = best[0]
    ll0 = float(fit(n, P, U, torch.zeros_like(U))[0])
    tg = torch.as_tensor(ENV_T, device=dev, dtype=torch.float64)
    xi = math.pi * lam * tg[:, None] * U[None]
    sinc = torch.where(xi > 1e-9, torch.sin(xi) / xi.clamp_min(1e-12), torch.ones_like(xi))
    ct = 0.5 * (1 - sinc * (1 - 2 * C)[None])                                                # (t, m)
    G = (T[None, None] * torch.exp(-Bg[:, None, None] * U[None, None] / 2) * ct[None]).reshape(-1, len(U))
    L = fit(n, P, U, G).reshape(len(Bg), len(tg)).cpu().numpy()
    ib, it = np.unravel_index(int(np.argmax(L)), L.shape)
    B = float(ENV_B[ib])
    if 0 < ib < len(ENV_B) - 1:                       # a parabola through the best B and its neighbours
        y0, y1, y2 = L[ib - 1, it], L[ib, it], L[ib + 1, it]
        den = y0 - 2 * y1 + y2
        if den < 0:
            B += float(np.clip(0.5 * (y0 - y2) / den, -1, 1)) * float(ENV_B[1] - ENV_B[0])
    dll = float(L[ib, it]) - ll0
    out.update(fit=round(B, 1), ddf=float(ENV_DDF[best[1]]), t=float(ENV_T[it]), dll_rings=round(dll, 1),
               dll_t=round(float(L[ib, it]) - max(ll_thin, float(L[:, 0].max())), 1))
    if dll >= ENV_MIN_DLL:
        out["b"] = round(float(min(max(B, 0.0), ENV_B[-1])), 1)
    return out


def ctf_rows(du: float, dv: float, angle: float, dz: np.ndarray, ph: float = 0.0) -> torch.Tensor:
    """CTF rows (engine.ctf_2d's six columns) of the defocus planes dz; ph: the micrograph's phase-plate shift (deg)."""
    dz = torch.as_tensor(np.asarray(dz, np.float32))
    o = torch.ones_like(dz)
    return torch.stack([du + dz, dv + dz, angle * o, float(ph or 0.0) * o, 0 * o, o], 1)


# ---------------------------------------------------------------------------------------------- memory
# The searches size every batch from a working budget (budget()): engine.gpu_free (free memory less the headroom,
# under CELERIS_VRAM_GB) when the Search is made, at most WORK_BYTES - larger batches are no faster. Before, memory
# grew with the card (FFT batches from a quarter of all free memory, templates in 512-orientation chunks x every plane)
# and with sites x box^2 (every site's patches at once, a float32 copy of each GEMM block and of its square). Beta-gal
# (3838 x 3710, box 144 / 128, 395,760 orientations x 13 planes; scripts/tm2d_vram.py, peak allocated / reserved):
# fast 2.83 / 3.30 -> 2.57 / 2.80 GB (RTX 5080), 2.24 / 2.73 -> 2.18 / 2.38 GB (RTX PRO 4000, 24 GB); exhaustive
# 3.73 / 4.45 -> 2.60 / 3.49 GB (RTX 5080, 9 GB free), 5.30 / 5.81 -> 2.53 / 3.21 GB (RTX PRO 4000); the same time,
# the same picks (z within 4e-6 relative).
WORK_BYTES = int(float(os.environ.get("CELERIS_TM_WORK_GB") or 4.0) * 1e9)
_ONE_PASS = os.environ.get("CELERIS_TM_ONE_PASS", "1") != "0"
_PLANES = os.environ.get("CELERIS_TM_PLANES", "1") != "0"   # exhaustive: planes on the micrograph's grid
# fast / sieve with unwrapped_score: the site statistic's mean / sd from templates on the unwrapped box (PaddedBand)
_UNWRAPPED_STATS = os.environ.get("CELERIS_TM_UNWRAPPED_STATS", "1") != "0"
LOG_S = 180.0               # an exhaustive search logs its progress this often (hours per micrograph on a slow GPU)


def budget(dev, cap: int = WORK_BYTES) -> int:
    """Bytes the search plans for its working buffers on dev now."""
    if not gpu.is_gpu(dev):
        return int(min(cap, 2e9))
    from .engine import gpu_free
    return int(max(2.5e8, min(cap, gpu_free(dev))))


# ---------------------------------------------------------------------------------------------- full search
def _batch(dev, Ny: int, Nx: int, b: int, work: int | None = None) -> int:
    """Templates per FFT batch: each holds its padded spectrum (multiplied in place), the inverse transform's copy and
    cuFFT's work area (complex, Ny x (Nx/2 + 1)) and its correlation map (real, Ny x Nx) - in 60 % of the budget,
    at most 64."""
    if not gpu.is_gpu(dev):
        return 8
    per = Ny * (Nx // 2 + 1) * 8 * 3 + Ny * Nx * 4 * 2
    return int(max(1, min(64, 0.6 * (work or budget(dev)) // per)))


def _check_triton() -> bool:
    if os.environ.get("CELERIS_TM_TRITON", "1") == "0":
        return False
    # If host has no C compiler on Windows or when using XPU backend,
    # Triton JIT cannot compile its driver extension utils and fails.
    if not (os.environ.get("CC") or shutil.which("cl") or shutil.which("gcc") or shutil.which("clang")) and (
        os.name == "nt" or gpu.kind() == "xpu"      # (kind() asked last: this runs at import, the dashboard's too)
    ):
        return False
    try:
        import triton
        return True
    except Exception:
        return False


_TRITON = _check_triton()
_REDUCE = None


def _reduce_kernel():
    """Triton kernel: per pixel of the (my, mx) corner of a batch of correlation maps (B, Ny, Nx), the batch's best
    trial merged into the running max / argmax (and, SECOND, the running best trial far in orientation from the best:
    quaternion |dot| < ca2), the sum and sum of squares added to running float32 sums - one read of the maps and one
    pass over the per-pixel state. In torch the reductions read the maps three times and the second-best bookkeeping
    gathered quaternions of every pixel (on an RTX 5090, 52 of 133 us per sieve template). None without Triton."""
    global _REDUCE
    if not _TRITON:
        return None
    if _REDUCE is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def kern(cc, mxv, arg, mx2, arg2, Q, a1, a2, scl, B, NyNx, Nx, mx, n, off, n_df, ca2,
                     STATS: tl.constexpr, SECOND: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
                p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = p < n
                src = (p // mx) * Nx + p % mx
                best = tl.full([BLOCK], -3.0e38, tl.float32)
                k = tl.zeros([BLOCK], dtype=tl.int32)
                s = tl.zeros([BLOCK], dtype=tl.float32)
                q = tl.zeros([BLOCK], dtype=tl.float32)
                for j in range(B):
                    v = tl.load(cc + j * NyNx + src, mask=m, other=0.0)
                    if SCALE:
                        v = v * tl.load(scl + j)
                    up = v > best
                    best = tl.where(up, v, best)
                    k = tl.where(up, j, k)
                    s += v
                    q += v * v
                ti = k + off
                cur = tl.load(mxv + p, mask=m, other=0.0)
                ca = tl.load(arg + p, mask=m, other=0)
                up = best > cur
                if SECOND:
                    o1 = (ti // n_df) * 4
                    o0 = (ca // n_df) * 4
                    d = tl.load(Q + o1, mask=m, other=0.0) * tl.load(Q + o0, mask=m, other=0.0)
                    d += tl.load(Q + o1 + 1, mask=m, other=0.0) * tl.load(Q + o0 + 1, mask=m, other=0.0)
                    d += tl.load(Q + o1 + 2, mask=m, other=0.0) * tl.load(Q + o0 + 2, mask=m, other=0.0)
                    d += tl.load(Q + o1 + 3, mask=m, other=0.0) * tl.load(Q + o0 + 3, mask=m, other=0.0)
                    far = tl.abs(d) < ca2
                    m2 = tl.load(mx2 + p, mask=m, other=0.0)
                    g2 = tl.load(arg2 + p, mask=m, other=0)
                    to2 = up & far                 # a new, distant best: the old best becomes the second
                    m2 = tl.where(to2, cur, m2)
                    g2 = tl.where(to2, ca, g2)
                    nb = (best <= cur) & far & (best > m2)
                    m2 = tl.where(nb, best, m2)
                    g2 = tl.where(nb, ti, g2)
                    tl.store(mx2 + p, m2, mask=m)
                    tl.store(arg2 + p, g2, mask=m)
                tl.store(mxv + p, tl.where(up, best, cur), mask=m)
                tl.store(arg + p, tl.where(up, ti, ca), mask=m)
                if STATS:
                    tl.store(a1 + p, tl.load(a1 + p, mask=m, other=0.0) + s, mask=m)
                    tl.store(a2 + p, tl.load(a2 + p, mask=m, other=0.0) + q, mask=m)
            _REDUCE = kern
        except Exception:                            # noqa: BLE001
            _REDUCE = False
    return _REDUCE or None


_RMUL = None


def _rmul_kernel():
    """Triton kernel: out = w x y for a complex y (as float pairs) and a real w of its shape (each w read once per
    pair); None without Triton."""
    global _RMUL
    if not _TRITON:
        return None
    if _RMUL is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def kern(y, w, out, n2, BLOCK: tl.constexpr):
                f = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = f < n2
                v = tl.load(y + f, mask=m, other=0.0)
                c = tl.load(w + f // 2, mask=m, other=0.0)
                tl.store(out + f, v * c, mask=m)
            _RMUL = kern
        except Exception:                            # noqa: BLE001
            _RMUL = False
    return _RMUL or None


def _rmul(y: torch.Tensor, w: torch.Tensor, out: torch.Tensor):
    """out = y x w (complex64 y and out, float32 w of the same shape; all contiguous): one read of each, no casts
    (torch's complex x real product runs its casting kernel)."""
    global _TRITON
    kern = _rmul_kernel() if gpu.is_gpu(y.device) and _TRITON else None
    if kern is not None:
        try:
            n2 = 2 * y.numel()
            BLOCK = 2048
            gpu.launch(kern, (triton_cdiv(n2, BLOCK),), y.device)(torch.view_as_real(y), w, torch.view_as_real(out), n2,
                                                                   BLOCK=BLOCK)
            return out
        except Exception as e:                       # noqa: BLE001
            gpu.kernel_fallback("the template-matching product (tm2d)", e)
            _TRITON = False
    torch.mul(torch.view_as_real(y), w[..., None], out=torch.view_as_real(out))
    return out


def _reduce(cc: torch.Tensor, my: int, mx: int, mxv: torch.Tensor, arg: torch.Tensor, off: int, a1: torch.Tensor,
            a2: torch.Tensor, stats: bool = True, second: tuple | None = None, scale: torch.Tensor | None = None):
    """Merge a batch of correlation maps cc (B, Ny, Nx, rows may be padded: unit stride along x only; trials off ..
    off + B - 1, the (my, mx) corner used) into the
    running per-pixel state, in place: max mxv and its trial arg; with stats the sum / sum of squares into a1 / a2;
    second = (mx2, arg2, Q, n_df, ca2): the best trial whose orientation (quaternions Q of trial // n_df) is more than
    the angle of cos(angle / 2) = ca2 from the best one's (tracked batch by batch, so approximate); scale (B,) float32:
    map j is cc[j] x scale[j] (a template's norm applied here, not as a pass over its spectrum). _reduce_kernel on a
    GPU, torch otherwise (the same values up to float32 summation order)."""
    global _TRITON
    kern = _reduce_kernel() if gpu.is_gpu(cc.device) and _TRITON and cc.stride(-1) == 1 else None
    if kern is not None:
        try:
            B, Ny, Nx = cc.shape
            n = my * mx
            if second is not None:
                mx2, arg2, Q, n_df, ca2 = second
            else:
                mx2, arg2, Q, n_df, ca2 = mxv, arg, mxv, 1, 0.0
            BLOCK = 512
            go = gpu.launch(kern, (triton_cdiv(n, BLOCK),), cc.device)
            sc = scale.contiguous() if scale is not None else mxv
            go(cc, mxv, arg, mx2, arg2, Q, a1, a2, sc, B, cc.stride(0), cc.stride(1), mx, n, int(off), int(n_df),
               float(ca2), STATS=bool(stats), SECOND=second is not None, SCALE=scale is not None, BLOCK=BLOCK)
            return
        except Exception as e:                       # noqa: BLE001
            gpu.kernel_fallback("the template-matching reduction (tm2d)", e)
            _TRITON = False
    c = cc[:, :my, :mx]
    if scale is not None:
        c = c * scale[:, None, None]
    bm, bi = c.max(0)
    if stats:
        a1 += c.sum(0)
        if _ONE_PASS:                             # sum of squares in one read of cc (no squared copy written)
            a2 += torch.linalg.vector_norm(c, dim=0).square_()
        else:
            a2 += c.square().sum(0)
    up = bm > mxv
    if second is not None:                        # the best trial far from the best one
        mx2, arg2, Q, n_df, ca2 = second
        ti = (bi + off).long()
        far = (Q[ti // n_df] * Q[arg.long() // n_df]).sum(-1).abs() < ca2
        to2 = up & far                             # a new, distant best: the old best becomes the second
        torch.where(to2, mxv, mx2, out=mx2)
        torch.where(to2, arg, arg2, out=arg2)
        nb = ~up & far & (bm > mx2)
        torch.where(nb, bm, mx2, out=mx2)
        torch.where(nb, ti.int(), arg2, out=arg2)
    torch.where(up, bm, mxv, out=mxv)
    torch.where(up, (bi + off).int(), arg, out=arg)


def search_full(wh: Whitened, tm: Templates, A: torch.Tensor, ctf_p: torch.Tensor, chunk: int = 0,
                log=None, work: int | None = None, progress=None, second_deg: float = 0.0,
                stats_every: int = 1, gemm_fwd: bool = False) -> dict:
    """Every orientation (A) x defocus plane (ctf_p rows) against the whole micrograph: the template zero-padded to
    the micrograph (FFT-friendly size), correlated by FFT. Per pixel of the micrograph: max, its trial (orientation
    index x n_df + plane), mean and std over all trials, z = (max - mean) / std. The templates are made per chunk of
    orientations (chunk: 0 = from the budget, a quarter of it) and correlated in batches (_batch). log: a line every
    LOG_S seconds (orientations done, time left); progress(fraction done) after every chunk. second_deg > 0: also the
    best trial at least that far (in orientation) from the best one, per pixel (max2 / arg2; tracked batch by batch,
    so approximate): a particle seen at a pixel where another particle's shoulder wins keeps its orientation there.
    stats_every k > 1: the mean and sd from every k-th batch of trials only (a uniform subset; a sieve's z needs no
    more). gemm_fwd: each template's transform on the padded grid as an rfft along x and a matrix product along y
    (the template's b rows only), not a zero-padded FFT.
    (Tried: the y correlation as GEMMs over the x frequencies with each column's Hankel matrix, then one transform
    along x - the same maps, but 91 vs 74 us per sieve template on an RTX 5090, 432 vs 250 on an RTX 2080 Ti.)"""
    m = wh.image
    dev = tm.vol.dev
    work = work or budget(dev)
    my, mx = m.shape
    b = tm.b
    c = b // 2
    Ny, Nx = fft_grid(my, mx, dev)
    mp = torch.zeros((Ny, Nx), device=dev)
    mp[:my, :mx] = m.to(dev)
    M = torch.fft.rfft2(mp)
    ky = torch.fft.fftfreq(Ny, device=dev)[:, None]
    kx = torch.fft.rfftfreq(Nx, device=dev)[None, :]
    # conj of the centring phase (the template centred at 0) and the inverse transform's 1 / (Ny Nx)
    MR = M * (torch.exp(-2j * math.pi * (ky * c + kx * c)) / (Ny * Nx))
    del M, mp
    C = tm.ctf(ctf_p)
    n_df = len(ctf_p)
    mxv = torch.full((my, mx), -1e30, device=dev)
    arg = torch.zeros((my, mx), dtype=torch.int32, device=dev)
    s1 = torch.zeros((my, mx), device=dev, dtype=gpu.wide(dev))
    s2 = torch.zeros((my, mx), device=dev, dtype=gpu.wide(dev))
    a1 = torch.zeros((my, mx), device=dev)
    a2 = torch.zeros((my, mx), device=dev)
    B = _batch(dev, Ny, Nx, b, work)
    if not chunk:
        chunk = int(max(1, min(512, 0.25 * work // (tm.bytes_per(n_df) + n_df * b * b * 4))))
    if second_deg > 0:
        Q = quaternions(A.cpu()).float().contiguous().to(dev)
        ca2 = math.cos(math.radians(second_deg) / 2)
        mx2 = torch.full((my, mx), -1e30, device=dev)
        arg2 = torch.zeros((my, mx), dtype=torch.int32, device=dev)
    if gemm_fwd:                                      # conj of the DFT along y of b rows: (Ny, b)
        xd = gpu.exact_device(dev)                     # (float64 phases: on the CPU for MPS)
        Ec = torch.exp(2j * math.pi * torch.outer(torch.arange(Ny, device=xd, dtype=torch.float64),
                                                  torch.arange(b, device=xd, dtype=torch.float64)) / Ny).to(torch.complex64).to(dev)
    Nh = Nx // 2 + 1
    Xb = torch.empty((min(B, len(A) * n_df), Ny, Nh), dtype=torch.complex64, device=dev)   # the maps, in place
    one = cufft.available(Xb)
    pad = None if gemm_fwd else torch.zeros((len(Xb), Ny, Nx), device=dev)    # the templates zero-padded (r2c)
    t0 = time.perf_counter()
    t_log = t0
    n_acc = 0
    n_stat = 0
    pace = gpu.Pace(dev)
    for i in range(0, len(A), chunk):
        t = tm.make(A[i:i + chunk], C).reshape(-1, b, b)           # trial index = orientation x n_df + plane
        for j in range(0, len(t), B):
            tb = t[j:j + B]
            nb = len(tb)
            if gemm_fwd:                              # each template's spectrum made and transformed in turn (in L2)
                R = gpu.conj_(torch.fft.rfft(tb, n=Nx, dim=-1))
                if one:
                    for k in range(nb):
                        torch.matmul(Ec, R[k], out=Xb[k]).mul_(MR)
                        cufft.c2r_inplace(Xb[k:k + 1], Ny, Nx)
                else:
                    torch.matmul(Ec, R, out=Xb[:nb]).mul_(MR)
                del R
            else:
                pc = pad[:nb]
                if n_acc:                             # (the corner written before: zero again)
                    pc.zero_()
                pc[:, :b, :b] = tb
                cufft.r2c(pc, out=Xb[:nb])
                gpu.conj_(Xb[:nb]).mul_(MR)
                if one:
                    for k in range(nb):
                        cufft.c2r_inplace(Xb[k:k + 1], Ny, Nx)
            if one:                                   # MR carries 1 / (Ny Nx)
                cc = torch.view_as_real(Xb[:nb]).view(nb, Ny, 2 * Nh)[..., :Nx]
            else:
                cc = torch.fft.irfft2(Xb[:nb], s=(Ny, Nx), norm="forward")
            stat = n_acc % stats_every == 0
            _reduce(cc, my, mx, mxv, arg, i * n_df + j, a1, a2, stat,
                    (mx2, arg2, Q, n_df, ca2) if second_deg > 0 else None)
            if stat:
                n_stat += len(cc)
            n_acc += 1
            pace.mark()                               # a bounded queue (several GPUs, one thread each)
            if n_acc % 64 == 0:                       # float32 partial sums, folded into float64 now and then
                s1 += a1
                s2 += a2
                a1.zero_()
                a2.zero_()
            del cc
        del t
        done_ = min(len(A), i + chunk)
        if progress is not None:
            progress(done_ / len(A))
        if log is not None and time.perf_counter() - t_log >= LOG_S:
            t_log = time.perf_counter()
            el = t_log - t0
            log(f"{done_:,} of {len(A):,} orientations x {n_df} planes ({el:.0f} s, {done_ * n_df / el:.0f} trials/s, "
                f"~{el * (len(A) - done_) / done_ / 60:.0f} min left)")
    s1 += a1
    s2 += a2
    del a1, a2, MR, Xb, pad
    N = len(A) * n_df
    Ns = max(n_stat, 1)
    mean = (s1 / Ns).float()
    sd = torch.sqrt((s2 / Ns - (s1 / Ns) ** 2).clamp_min(1e-12)).float()
    del s1, s2
    out = dict(max=mxv, arg=arg, mean=mean, std=sd, z=(mxv - mean) / sd, n_trials=N)
    if second_deg > 0:
        out.update(max2=mx2, arg2=arg2, z2=(mx2 - mean) / sd)
    return out


PLANES_SHARE = 0.35         # search_planes: the planes' tables (CTF x filter, norms, micrograph products) in this share
                            # of the working budget; more planes than fit are searched in groups


def plane_group(n_df: int, Ny: int, Nh: int, work: int) -> int:
    """Defocus planes search_planes holds at once: each plane's tables are its CTF x filter (4 bytes per frequency,
    with a complex copy while the products are made: 8), its norm weights (4) and its product with the micrograph's
    spectrum (8) - 24 bytes x Ny x Nh, in PLANES_SHARE of the budget; at least one."""
    return int(max(1, min(n_df, PLANES_SHARE * work // (24 * Ny * Nh))))


def search_planes(wh: Whitened, tm: Templates, A: torch.Tensor, ctf_p: torch.Tensor, chunk: int = 0,
                  log=None, work: int | None = None, progress=None) -> dict:
    """search_full with the defocus planes applied on the micrograph's grid: each orientation's projection is
    zero-padded and transformed once, and every plane's template is that spectrum times the plane's CTF and the
    whitening filter (precomputed with the micrograph's spectrum: one complex product per plane), normalised by
    Parseval - so a trial costs one inverse transform instead of a forward and an inverse. The templates are the
    projection convolved with each plane's CTF point spread over the whole micrograph (search_full's are cut to the
    template box first: the same up to the CTF's delocalised tails beyond the box). Same outputs as search_full.
    The planes' tables grow with planes x grid: when they do not fit PLANES_SHARE of the budget (plane_group), the
    planes are searched in groups, every orientation projected again per group (the same maximum, trial indices
    and sums; 41 planes on a 1440 x 1440 grid held 0.76 GB at a 0.3 GB budget before)."""
    m = wh.image
    dev = tm.vol.dev
    work = work or budget(dev)
    my, mx = m.shape
    b = tm.b
    Ny, Nx = fft_grid(my, mx, dev)
    Nh = Nx // 2 + 1
    mp = torch.zeros((Ny, Nx), device=dev)
    mp[:my, :mx] = m.to(dev)
    c = b // 2
    fy = torch.fft.fftfreq(Ny, device=dev)
    fx = torch.fft.rfftfreq(Nx, device=dev)
    MR = torch.fft.rfft2(mp) * torch.exp(-2j * math.pi * (fy[:, None] * c + fx[None, :] * c))
    del mp
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / tm.apix
    idx = torch.round(kr / wh.dk).long().clamp(max=len(wh.curve) - 1)
    filt = wh.curve.to(dev)[idx] * _lp(kr, tm.res_a, 0.05)
    if tm.bfactor:
        filt = filt * torch.exp(-tm.bfactor * kr * kr / 4)
    filt[0, 0] = 0.0
    del kr, idx
    n_df = len(ctf_p)
    G = plane_group(n_df, Ny, Nh, work)
    hw = torch.full((Nh,), 2.0, device=dev)
    hw[0] = 1.0
    if Nx % 2 == 0:
        hw[-1] = 1.0
    mxv = torch.full((my, mx), -1e30, device=dev)
    arg = torch.zeros((my, mx), dtype=torch.int32, device=dev)
    s1 = torch.zeros((my, mx), device=dev, dtype=gpu.wide(dev))
    s2 = torch.zeros((my, mx), device=dev, dtype=gpu.wide(dev))
    a1 = torch.zeros((my, mx), device=dev)
    a2 = torch.zeros((my, mx), device=dev)
    B = int(min(G, _batch(dev, Ny, Nx, b, work)))
    per = Ny * Nh * 8 * 3 + b * b * 4                 # one orientation's padded spectrum (+ the transform's copies)
    if not chunk:
        chunk = int(max(1, min(64, 0.15 * work // per)))
    # scratch reused by every batch: each plane's product transformed where it lies (cufft.c2r_inplace) right after it
    # is made, while it is in the L2 cache - 13 planes one at a time 2.9 ms per orientation vs 4.0 for one batched C2R
    # (RTX 4500 Ada, 1764^2; scripts/tm2d_kernel_bench.py micro) - then one reduction over the batch; a template's norm
    # goes into the reduction (_reduce scale), not over its spectrum; the projections zero-padded on a kept grid
    # (cufft.r2c, no padding copies)
    Xb = torch.empty((B, Ny, Nh), dtype=torch.complex64, device=dev)
    one = cufft.available(Xb)
    Yb = torch.empty((Ny, Nh), dtype=torch.complex64, device=dev) if one else None
    pad = torch.zeros((min(chunk, len(A)), Ny, Nx), device=dev)
    t0 = time.perf_counter()
    t_log = t0
    n_acc = 0
    pace = gpu.Pace(dev)
    n_groups = triton_cdiv(n_df, G)
    for gi, g0 in enumerate(range(0, n_df, G)):
        W = ctf_2d(ctf_p[g0:g0 + G].to(dev).float(), tm.optics, fy, fx, tm.apix, bfactor=False) * filt   # (g, Ny, Nh)
        g = len(W)
        W2 = (W * W * hw).reshape(g, -1).T.contiguous() / (Ny * Nx)                             # (N, g): norms
        if one:          # each plane's product as W_j x (MR conj(P)) / (Ny Nx): the real W_j read per plane (half
            Wr = W.div_(Ny * Nx).contiguous()        # the bytes of a complex table) and MR conj(P) kept in L2
            MRW = None
        else:
            MRW = W.to(torch.complex64).mul_(MR).div_(Ny * Nx)                                    # (g, Ny, Nh)
        del W
        for i in range(0, len(A), chunk):
            P = tm.vol.project(A[i:i + chunk].to(dev))
            p = torch.fft.irfft2(P, s=(b, b), norm="forward")
            del P
            pc = pad[:len(p)]
            if i or gi:                               # (the corner written before: zero again, cuFFT may use x)
                pc.zero_()
            pc[:, :b, :b] = p
            del p
            Pp = cufft.r2c(pc)                                                                    # (c, Ny, Nh)
            inv = torch.rsqrt((torch.view_as_real(Pp).square().sum(-1).reshape(len(Pp), -1) @ W2).clamp_min(1e-30))
            Pp = gpu.conj_(Pp)
            for o in range(len(Pp)):
                for j in range(0, g, B):
                    nb = min(B, g - j)
                    if one:                           # Wr carries 1 / (Ny Nx)
                        if j == 0:
                            torch.mul(MR, Pp[o], out=Yb)
                        for k in range(nb):
                            _rmul(Yb, Wr[j + k], Xb[k])
                            cufft.c2r_inplace(Xb[k:k + 1], Ny, Nx)
                        cc = torch.view_as_real(Xb[:nb]).view(nb, Ny, 2 * Nh)[..., :Nx]
                    else:
                        cc = torch.fft.irfft2(torch.mul(MRW[j:j + nb], Pp[o], out=Xb[:nb]), s=(Ny, Nx), norm="forward")
                    _reduce(cc, my, mx, mxv, arg, (i + o) * n_df + g0 + j, a1, a2, scale=inv[o, j:j + nb])
                    del cc
                    n_acc += 1
                    pace.mark()
                    if n_acc % 64 == 0:
                        s1 += a1
                        s2 += a2
                        a1.zero_()
                        a2.zero_()
            del Pp, inv
            done_ = min(len(A), i + chunk)
            frac = (gi + done_ / len(A)) / n_groups
            if progress is not None:
                progress(frac)
            if log is not None and time.perf_counter() - t_log >= LOG_S:
                t_log = time.perf_counter()
                el = t_log - t0
                log(f"{done_:,} of {len(A):,} orientations x {g} planes"
                    + (f" (planes {g0 + 1}-{g0 + g} of {n_df})" if n_groups > 1 else "")
                    + f" ({el:.0f} s, {frac * len(A) * n_df / el:.0f} trials/s, ~{el * (1 - frac) / max(frac, 1e-9) / 60:.0f} min left)")
        del W2, MRW
        if one:
            del Wr
    del Xb, Yb, pad
    s1 += a1
    s2 += a2
    del a1, a2, MR, filt
    N = len(A) * n_df
    mean = (s1 / N).float()
    sd = torch.sqrt((s2 / N - (s1 / N) ** 2).clamp_min(1e-12)).float()
    del s1, s2
    return dict(max=mxv, arg=arg, mean=mean, std=sd, z=(mxv - mean) / sd, n_trials=N)


def find_peaks(z: torch.Tensor, min_dist_px: float, floor: float, inside: tuple, edge_px: float = 0,
               max_peaks: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Local maxima of a score map (>= floor, at least min_dist_px apart by true distance, inside the real area less
    edge_px): integer (y, x) (n, 2) and their sub-pixel offsets (n, 2) (parabola per axis), best first."""
    from .picking import dedup
    h, w = z.shape
    k = 2 * max(1, int(min_dist_px / math.sqrt(2))) + 1
    peak = (z == F.max_pool2d(z[None, None], k, 1, k // 2)[0, 0]) & (z >= floor)
    x0, x1, y0, y1 = inside
    e = int(math.ceil(edge_px))
    msk = torch.zeros_like(peak)
    msk[max(1, y0 + e):min(h - 1, y1 - e), max(1, x0 + e):min(w - 1, x1 - e)] = True
    peak &= msk
    yx = torch.nonzero(peak)
    s = z[yx[:, 0], yx[:, 1]]
    o = torch.argsort(s, descending=True)
    yx, s = yx[o], s[o]

    def para(m_, c_, p_):
        d = m_ - 2 * c_ + p_
        return torch.where(d.abs() > 1e-9, 0.5 * (m_ - p_) / d, torch.zeros_like(d)).clamp(-0.5, 0.5)
    y, x = yx[:, 0], yx[:, 1]
    oy = para(z[y - 1, x], s, z[y + 1, x])
    ox = para(z[y, x - 1], s, z[y, x + 1])
    yx_np = yx.cpu().numpy()
    sub = torch.stack([oy, ox], 1).cpu().numpy()
    keep = dedup(yx_np[:, ::-1] + sub[:, ::-1], -np.arange(len(yx_np)), min_dist_px)
    yx_np, sub = yx_np[keep], sub[keep]
    if max_peaks and len(yx_np) > max_peaks:
        yx_np, sub = yx_np[:max_peaks], sub[:max_peaks]
    return yx_np, sub


def quaternions(A: torch.Tensor) -> torch.Tensor:
    """Unit quaternions (n, 4) of rotation matrices (n, 3, 3); |q1 . q2| = cos(angle between them / 2)."""
    dev = A.device
    m = gpu.exact(A)                                 # (float64; on the CPU for MPS)
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    w = torch.sqrt((1 + t).clamp_min(1e-12)) / 2
    x = torch.sqrt((1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]).clamp_min(0)) / 2
    y = torch.sqrt((1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2]).clamp_min(0)) / 2
    z = torch.sqrt((1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]).clamp_min(0)) / 2
    x = torch.copysign(x, m[:, 2, 1] - m[:, 1, 2])
    y = torch.copysign(y, m[:, 0, 2] - m[:, 2, 0])
    z = torch.copysign(z, m[:, 1, 0] - m[:, 0, 1])
    q = torch.stack([w, x, y, z], 1)
    return (q / q.norm(dim=1, keepdim=True)).float().to(dev)


def orient_peaks(z: torch.Tensor, q: torch.Tensor, radius_px: float, alpha_deg: float, floor: float, inside: tuple,
                 max_peaks: int = 0, plain3: bool = True) -> np.ndarray:
    """Local maxima of a z-map in (x, y, orientation): pixels >= floor that are 3 x 3 maxima and that no better pixel
    within radius_px with a best orientation within alpha_deg of theirs (q: (h, w, 4) quaternions of each pixel's best
    orientation) beats - two particles overlapping in projection (at different depths, other orientations) stay two
    sites, while a particle's own shoulder (shifted, nearly the same orientation) is suppressed. Integer (y, x), best
    first. Lamellae (EMPIAR-11544, 8 A sieve at 6.5 deg): sites within 8 A of 99 % of the particles, plain maxima at
    the same spacing 62 %."""
    h, w = z.shape
    peak = z >= floor
    if plain3:                                       # 3 x 3 maxima only (plain3 False: by orientation there too)
        peak &= z == F.max_pool2d(z[None, None], 3, 1, 1)[0, 0]
    x0, x1, y0, y1 = inside
    msk = torch.zeros_like(peak)
    msk[max(1, y0):min(h - 1, y1), max(1, x0):min(w - 1, x1)] = True
    yx = torch.nonzero(peak & msk)
    zc = z[yx[:, 0], yx[:, 1]]
    o = torch.argsort(zc, descending=True)
    yx, zc = yx[o], zc[o]
    ca = math.cos(math.radians(alpha_deg) / 2)
    R = int(radius_px)
    zp = F.pad(z, (R, R, R, R), value=-1e9)
    qp = F.pad(q.permute(2, 0, 1), (R, R, R, R)).permute(1, 2, 0)
    # A candidate's survival depends on the maps only (not on the other candidates), so with max_peaks the candidates
    # are judged best first in blocks until enough survive: an exhaustive z-map's per-pixel noise maximum (~5.4 for 20 M
    # trials) lies above min_z, so its 3 x 3 maxima >= min_z were every ~10th pixel (EMPIAR-11544, half an image:
    # ~400k sites refined at the end - out of memory after hours of search)
    blk = len(yx) if not max_peaks else max(4 * max_peaks, 20000)
    out = []
    n_alive = 0
    for b0 in range(0, len(yx), max(blk, 1)):
        yb, zb = yx[b0:b0 + blk], zc[b0:b0 + blk]
        qc = q[yb[:, 0], yb[:, 1]]
        alive = torch.ones(len(yb), dtype=torch.bool, device=z.device)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                if (dy == 0 and dx == 0) or dy * dy + dx * dx > R * R:
                    continue
                yy, xx = yb[:, 0] + dy + R, yb[:, 1] + dx + R
                better = zp[yy, xx] > zb
                alive &= ~(better & ((qp[yy, xx] * qc).sum(1).abs() >= ca))
        out.append(yb[alive])
        n_alive += int(alive.sum())
        if max_peaks and n_alive >= max_peaks:
            break
    yx = torch.cat(out) if out else yx[:0]
    if max_peaks and len(yx) > max_peaks:
        yx = yx[:max_peaks]
    return yx.cpu().numpy()


# ---------------------------------------------------------------------------------------------- fast search
def _patches(img: torch.Tensor, yx: np.ndarray, b: int, r: int, dtype) -> torch.Tensor:
    """Patches (n_sites, (2r+1)^2, b*b) of img centred at each site (y, x) + every shift in [-r, r]^2 (zeros off
    the image): row k of a site = shift (k // (2r+1) - r, k % (2r+1) - r)."""
    c = b // 2
    p = c + r + 1
    mp = F.pad(img[None, None], (p, p, p, p))[0, 0]
    L = b + 2 * r
    yt = torch.as_tensor(yx, device=img.device)       # (a tensor already on the device: no copy - a host array is a
    ys = yt[:, 0].long() - c - r + p                   # copy that waits for the GPU's queue)
    xs = yt[:, 1].long() - c - r + p
    ar = torch.arange(L, device=img.device)
    big = mp[(ys[:, None, None] + ar[None, :, None]), (xs[:, None, None] + ar[None, None, :])]   # (n, L, L)
    u = big.to(dtype).unfold(1, b, 1).unfold(2, b, 1)                         # (n, 2r+1, 2r+1, b, b)
    return u.reshape(len(yx), (2 * r + 1) ** 2, b * b)


def search_sites(wh: Whitened, tm: Templates, A: torch.Tensor, ctf0: torch.Tensor, yx: np.ndarray, r: int,
                 chunk: int = 2048, log=None, work: int | None = None) -> dict:
    """Every orientation A x defocus plane (the rows of ctf0: one, the central plane, or a few) against the patches at
    the sites (+ shifts up to r px): per row (site, shift) max, its trial (orientation x n_df + plane), mean and std
    over the trials - the full search's per-pixel statistics at those pixels - as one GEMM per chunk of templates (fp16
    on a GPU; max of the fp16 products, sums in float32 -> float64). Within the budget (work): the patches of every
    site at once when they fit in 35 % of it, else blocks of sites cut again for every chunk of templates; the chunk
    of templates and the GEMM's rows sized to the rest."""
    dev = tm.vol.dev
    work = work or budget(dev)
    b = tm.b
    dt = torch.float16 if gpu.is_gpu(dev) else torch.float32
    es = 2 if dt == torch.float16 else 4
    ns, nsh = len(yx), (2 * r + 1) ** 2
    img = wh.image.to(dev)
    per_site = nsh * b * b * es + (b + 2 * r) ** 2 * 4 * 2          # its patches, and the float32 cut they come from
    blk = int(max(1, min(ns, 0.5 * work // per_site)))
    n_df = len(ctf0)
    # orientations per chunk (templates = chunk x n_df, at most ~chunk): the bytes estimate is per orientation with
    # all its planes already (dividing by n_df again made chunks of 8 orientations x 13 planes: GEMMs too thin)
    chunk = int(max(8, min(max(64, chunk // n_df), 0.25 * work // (tm.bytes_per(n_df) + n_df * b * b * es))))
    chunk = chunk // 64 * 64 if chunk >= 64 else chunk // 8 * 8
    yx = torch.as_tensor(yx, device=dev)
    X = _patches(img, yx, b, r, dt).reshape(ns * nsh, b * b) if blk >= ns else None
    R = ns * nsh
    rows = int(max(1024, 0.25 * work // (chunk * n_df * es + 16)))
    mxv = torch.full((R,), -1e30, device=dev)
    arg = torch.zeros(R, dtype=torch.long, device=dev)
    s1 = torch.zeros(R, device=dev, dtype=gpu.wide(dev))
    s2 = torch.zeros(R, device=dev, dtype=gpu.wide(dev))
    C = tm.ctf(ctf0)
    t0 = time.perf_counter()
    pace = gpu.Pace(dev)
    for i in range(0, len(A), chunk):
        t = tm.make(A[i:i + chunk], C, dt).reshape(-1, b * b)            # row = orientation x n_df + plane
        for s0 in range(0, ns, blk):
            Xb = X if X is not None else _patches(img, yx[s0:s0 + blk], b, r, dt).reshape(-1, b * b)
            o0 = 0 if X is not None else s0 * nsh
            for r0 in range(0, len(Xb), rows):
                cc = Xb[r0:r0 + rows] @ t.T
                sl = slice(o0 + r0, o0 + r0 + len(cc))
                bm, bi = cc.max(1)
                bm = bm.float()
                up = bm > mxv[sl]
                mxv[sl] = torch.where(up, bm, mxv[sl])
                arg[sl] = torch.where(up, bi + i * n_df, arg[sl])
                s1[sl] += cc.sum(1, dtype=torch.float32).to(s1.dtype)
                s2[sl] += torch.linalg.vector_norm(cc, dim=1, dtype=torch.float32).to(s2.dtype) ** 2
                del cc
                pace.mark()
            if X is None:
                del Xb
        del t
        if log is not None and (i // chunk) % max(1, 102400 // chunk) == max(1, 102400 // chunk) - 1:
            log(f"[tm] sites: {i + chunk:,} of {len(A):,} orientations ({time.perf_counter() - t0:.0f} s)")
    del X
    N = len(A) * n_df
    mean = (s1 / N).float()
    sd = torch.sqrt((s2 / N - (s1 / N) ** 2).clamp_min(1e-12)).float()
    sh = lambda v: v.reshape(ns, nsh)                 # noqa: E731
    return dict(max=sh(mxv), arg=sh(arg), mean=sh(mean), std=sh(sd), z=sh((mxv - mean) / sd), n_trials=N, nsh=nsh,
                n_df=n_df)


_SLICE = None                                       # the Triton central-slice kernel (False: unavailable)
_SLICE_DTYPE = torch.float16 if os.environ.get("CELERIS_TM_SLICE_FP16", "1") != "0" else torch.float32


def triton_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _slice_kernel():
    """A Triton kernel sampling a Volume's spectrum (interleaved re, im: (G, G, G, 2)) trilinearly at the band's
    frequencies of every orientation - Volume.project on the masked points, with the gather of each point's 8 corners
    done in one pass (grid_sample's two channels are two gathers per corner); None when Triton is not there."""
    global _SLICE
    if not _TRITON:
        return None
    if _SLICE is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def kern(vol, A, kx, ky, chk, sc, out, K, G, half, pad, BLOCK: tl.constexpr, PAIRED: tl.constexpr,
                     SCALED: tl.constexpr):
                t = tl.program_id(0)
                offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
                m = offs < K
                fx = tl.load(kx + offs, mask=m, other=0.0)
                fy = tl.load(ky + offs, mask=m, other=0.0)
                a = A + t * 9
                qx = (fx * tl.load(a + 0) + fy * tl.load(a + 3)) * pad + half
                qy = (fx * tl.load(a + 1) + fy * tl.load(a + 4)) * pad + half
                qz = (fx * tl.load(a + 2) + fy * tl.load(a + 5)) * pad + half
                x0 = tl.floor(qx)
                y0 = tl.floor(qy)
                z0 = tl.floor(qz)
                wx, wy, wz = qx - x0, qy - y0, qz - z0
                ix, iy, iz = x0.to(tl.int32), y0.to(tl.int32), z0.to(tl.int32)
                re = tl.zeros([BLOCK], dtype=tl.float32)
                im = tl.zeros([BLOCK], dtype=tl.float32)
                for dz in tl.static_range(2):
                    jz = iz + dz
                    w_z = wz if dz == 1 else 1.0 - wz
                    for dy in tl.static_range(2):
                        jy = iy + dy
                        w_y = wy if dy == 1 else 1.0 - wy
                        for dx in tl.static_range(2):
                            jx = ix + dx
                            w = w_z * w_y * (wx if dx == 1 else 1.0 - wx)
                            ok = m & (jx >= 0) & (jx < G) & (jy >= 0) & (jy < G) & (jz >= 0) & (jz < G)
                            if PAIRED:                 # (re, im) fp16 as one 32-bit word: one load, the same values
                                v = tl.load(vol + ((jz * G + jy) * G + jx), mask=ok, other=0)
                                vr = (v & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
                                vi = ((v >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
                                re += w * vr.to(tl.float32)
                                im += w * vi.to(tl.float32)
                            else:
                                idx = ((jz * G + jy) * G + jx) * 2
                                re += w * tl.load(vol + idx, mask=ok, other=0.0).to(tl.float32)
                                im += w * tl.load(vol + idx + 1, mask=ok, other=0.0).to(tl.float32)
                c = tl.load(chk + offs, mask=m, other=0.0)
                o = (t * K + offs) * 2
                if SCALED:                         # (the checker's sign first, then the filter: the product's order)
                    f = tl.load(sc + offs, mask=m, other=0.0)
                    tl.store(out + o, (re * c) * f, mask=m)
                    tl.store(out + o + 1, (im * c) * f, mask=m)
                else:
                    tl.store(out + o, re * c, mask=m)
                    tl.store(out + o + 1, im * c, mask=m)
            _SLICE = kern
        except Exception:                            # noqa: BLE001 - no Triton: grid_sample (Volume.project)
            _SLICE = False
    return _SLICE or None


SLICE_POINTS = 8                                    # band masks whose points a Volume keeps for the slice kernel


def _slice_points(vol: Volume, pts: dict, keep: torch.Tensor | None) -> tuple:
    """(kx, ky, checker, keep) of the frequencies the slice kernel samples - the whole half plane (keep None) or a
    band mask's points - kept in pts by the mask object (the entry holds the mask, so its id is not given to another
    one while it is there). At most SLICE_POINTS masks: every micrograph makes new band masks (Band: one per stage of
    the cascade), and each entry holds three GPU arrays of the band's size - without the limit a job of thousands of
    micrographs kept them all (GPU memory growing by the band's size per micrograph until the job ended)."""
    key = None if keep is None else id(keep)
    if key not in pts:
        if keep is None:
            kx = vol.fx[None, :].expand(vol.b, -1).reshape(-1)
            ky = vol.fy[:, None].expand(-1, len(vol.fx)).reshape(-1)
            chk = vol.checker.reshape(-1)
        else:
            _, kx, ky, chk, _, _ = vol._masked(keep)[:6]
        for old in [k for k in pts if k is not None][:max(0, len(pts) - SLICE_POINTS + 1)]:
            del pts[old]                              # (the oldest first; the whole half plane stays)
        pts[key] = (kx.float().contiguous(), ky.float().contiguous(), chk.float().contiguous(), keep)
    return pts[key]


def project(vol: Volume, A: torch.Tensor, keep: torch.Tensor | None = None,
            scale: torch.Tensor | None = None) -> torch.Tensor:
    """Volume.project (complex (n, b, b//2+1), or (n, K) at the frequencies of the boolean mask keep): on a GPU with
    Triton by _slice_kernel from an interleaved fp16 copy of the spectrum (cached on the Volume; projections within
    ~1.5e-4 of grid_sample's; 8 A, b 96: 3.1M vs 0.37M templates/s, 3.5 A, b 240: 200k vs 55k), else grid_sample.
    scale: a real filter on the same frequencies ((b, b//2+1), or (K,) with keep) the projections are multiplied by -
    inside the kernel where it can (an even box: the same products as multiplying afterwards, one pass fewer over the
    projections), else afterwards."""
    global _TRITON
    kern = _slice_kernel() if gpu.is_gpu(vol.dev) and _TRITON and vol.mag is None else None
    if kern is None:
        P = vol.project(A.to(vol.dev), keep)
        return P if scale is None else P.mul_(scale)
    cache = getattr(vol, "_tm_slice", None)
    if cache is None or cache[0] is not vol.ft:
        cache = (vol.ft, vol.ft.permute(1, 2, 3, 0).contiguous().to(_SLICE_DTYPE), {})
        vol._tm_slice = cache
    _, il, pts = cache
    # fp16: each point's (re, im) read as one 32-bit word (the 8 corners' 16 loads become 8; bit-identical
    # projections; RTX 4500 Ada, 20,000 orientations: b 96 whole half plane 9.9 -> 8.1 ms, b 120 band 11.1 -> 10.5,
    # b 240 band unchanged - there the gathers wait for memory)
    paired = il.dtype == torch.float16
    src = il.view(torch.int32) if paired else il
    kx, ky, chk, _ = _slice_points(vol, pts, keep)
    K = len(kx)
    fused = scale is not None and vol.cres is None
    sc = scale.reshape(-1).float().contiguous() if fused else chk
    A = A.to(vol.dev).float().contiguous()
    out = torch.empty((len(A), K, 2), device=vol.dev)
    try:
        for i in range(0, len(A), 65535):                # the launch grid's second-axis limit is on the points
            a = A[i:i + 65535]
            BLOCK = 256
            go = gpu.launch(kern, (len(a), triton_cdiv(K, BLOCK)), out.device)
            go(src, a, kx, ky, chk, sc, out[i:i + len(a)], K, vol.G, vol.G // 2,
               float(vol.pad), BLOCK=BLOCK, PAIRED=paired, SCALED=fused)
        P = torch.view_as_complex(out)
        if vol.cres is not None:                         # an odd box: the residual centring phase (abinitio.Volume)
            P = P * (vol.cres.reshape(-1) if keep is None else vol._masked(keep)[6])
        P = P.reshape(len(A), vol.b, vol.b // 2 + 1) if keep is None else P
        return P.mul_(scale) if scale is not None and not fused else P
    except Exception as e:                           # noqa: BLE001
        gpu.kernel_fallback("template projection (tm2d)", e)
        _TRITON = False
        P = vol.project(A.to(vol.dev), keep)
        return P if scale is None else P.mul_(scale)


_VECTORS = None


def _vectors_kernel():
    """Triton kernel: per (orientation t, plane j) the band vector [Re, Im](P_t C_j) / |P_t C_j|_w in fp16 (two
    passes over the K points: the weighted norm, then the scaled values); None without Triton."""
    global _VECTORS
    if not _TRITON:
        return None
    if _VECTORS is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def kern(P, C, W, out, K, nd, BLOCK: tl.constexpr):
                t = tl.program_id(0)
                j = tl.program_id(1)
                acc = tl.zeros([BLOCK], dtype=tl.float32)
                for k0 in range(0, K, BLOCK):
                    o = k0 + tl.arange(0, BLOCK)
                    m = o < K
                    pr = tl.load(P + (t * K + o) * 2, mask=m, other=0.0)
                    pi = tl.load(P + (t * K + o) * 2 + 1, mask=m, other=0.0)
                    c = tl.load(C + j * K + o, mask=m, other=0.0)
                    w = tl.load(W + o, mask=m, other=0.0)
                    acc += w * c * c * (pr * pr + pi * pi)
                inv = 1.0 / tl.sqrt(tl.maximum(tl.sum(acc, axis=0), 1e-30))
                row = (t * nd + j) * 2 * K
                for k0 in range(0, K, BLOCK):
                    o = k0 + tl.arange(0, BLOCK)
                    m = o < K
                    pr = tl.load(P + (t * K + o) * 2, mask=m, other=0.0)
                    pi = tl.load(P + (t * K + o) * 2 + 1, mask=m, other=0.0)
                    c = tl.load(C + j * K + o, mask=m, other=0.0) * inv
                    tl.store(out + row + o, (pr * c).to(tl.float16), mask=m)
                    tl.store(out + row + K + o, (pi * c).to(tl.float16), mask=m)
            _VECTORS = kern
        except Exception:                            # noqa: BLE001
            _VECTORS = False
    return _VECTORS or None


class Band:
    """The frequencies the templates carry (the filter's non-zero half-plane points: the disc to res_a, no DC) and
    their half-plane weights (2, the kx = 0 and kx = b/2 columns 1), for correlations in Fourier space: a real
    template t (b x b, unit norm) and a patch x correlate as b sum_k w Re(X conj T) / |T|_w with X, T their rfft2
    (norm "forward") on these points - Parseval, the b-periodic template of Templates.make exactly, without its inverse
    transform; the defocus planes are products with the CTF on the same points."""

    def __init__(self, tm: Templates):
        self.tm = tm
        b = tm.b
        self.keep = tm.filt != 0
        fx = tm.fx[None, :].expand(b, -1)
        w = torch.where((fx == 0) | ((b % 2 == 0) & (fx == b // 2)), 1.0, 2.0)
        self.w = w[self.keep]                                                       # (K,)
        self.K = int(self.keep.sum())
        self.kidx = torch.nonzero(self.keep.reshape(-1))[:, 0]   # flat indices (a boolean index waits for the GPU)
        self.filt = tm.filt[self.keep]

    def project(self, A: torch.Tensor) -> torch.Tensor:
        """(n, K) complex projections on the band (project())."""
        return project(self.tm.vol, A, self.keep)

    def ctf(self, ctf_p: torch.Tensor) -> torch.Tensor:
        """(n_df, K): each plane's CTF times the filter on the band."""
        return self.tm.ctf(ctf_p)[:, self.keep]

    def templates(self, A: torch.Tensor, C: torch.Tensor, dtype=torch.float16) -> torch.Tensor:
        """(n x n_df, 2K) real vectors [Re T, Im T] / |T|_w of orientations A x planes C (n_df, K): row = orientation
        x n_df + plane."""
        global _TRITON
        P = self.project(A)                                                         # (n, K) complex
        kern = _vectors_kernel() if dtype == torch.float16 and gpu.is_gpu(P.device) and _TRITON else None
        if kern is not None:                       # one pass: products, norms, fp16 vectors (the torch ops below
            try:
                n, nd, K = len(P), len(C), self.K       # read and wrote the (n, n_df, K) products ~6 times)
                out = torch.empty((n * nd, 2 * K), dtype=dtype, device=P.device)
                if n:
                    Cr = C.real.float().contiguous() if C.is_complex() else C.float().contiguous()
                    go = gpu.launch(kern, (n, nd), out.device)
                    go(torch.view_as_real(P).contiguous(), Cr, self.w.float().contiguous(), out, K, nd,
                       BLOCK=512)
                return out
            except Exception as e:                   # noqa: BLE001
                gpu.kernel_fallback("template vectors (tm2d)", e)
                _TRITON = False
        T = P[:, None, :] * C[None]                                                 # (n, n_df, K)
        del P
        nrm = torch.rsqrt(((T.real ** 2 + T.imag ** 2) * self.w).sum(-1, keepdim=True).clamp_min(1e-30))
        T = T * nrm
        return torch.cat([T.real, T.imag], -1).reshape(-1, 2 * self.K).to(dtype)

    def patches(self, img: torch.Tensor, yx: np.ndarray, r: int, dtype=torch.float16,
                work: int | None = None) -> torch.Tensor:
        """(n_sites x (2r+1)^2, 2K) real vectors b w [Re X, Im X] of the patches at the sites + shifts (_patches' rows).
        work: bytes the temporaries of one pass may take (the float32 patches, their spectra, the band's values
        selected and weighted: patch_bytes per patch); None: up to ~1 GB of float32 patches per pass."""
        b = self.tm.b
        nsh = (2 * r + 1) ** 2
        out = torch.empty((len(yx) * nsh, 2 * self.K), dtype=dtype, device=img.device)
        wb = (self.w * b)[None]
        g = max(1, int(2.5e8 // (nsh * b * b)))                  # sites per pass (~1 GB of float32 patches)
        if work is not None:
            g = max(1, min(g, int(work // (nsh * self.patch_bytes()))))
        yt = torch.as_tensor(yx, device=img.device)
        for i in range(0, len(yx), g):
            x = _patches(img, yt[i:i + g], b, r, torch.float32).reshape(-1, b, b)
            X = torch.fft.rfft2(x, norm="forward").reshape(len(x), -1).index_select(1, self.kidx) * wb
            del x
            o = i * nsh
            out[o:o + len(X), :self.K] = X.real.to(dtype)
            out[o:o + len(X), self.K:] = X.imag.to(dtype)
            del X
        return out

    def patch_bytes(self) -> int:
        """Bytes of one patch's temporaries in patches(): float32 b x b, its rfft2 (complex64 b x (b/2 + 1)), the band's
        values selected and weighted (2 x complex64 K)."""
        b = self.tm.b
        return b * b * 4 + b * (b // 2 + 1) * 8 + 2 * self.K * 8


class _BoxB:
    """What Templates reads of its Volume (box and device) for templates on a larger box than the Volume's."""

    def __init__(self, b: int, dev):
        self.b, self.dev = b, dev


class PaddedBand(Band):
    """A Band on a box B larger than the template's (tm.b): each projection is made in the template box, zero-padded
    to B in real space and transformed there, so the CTF and the whitening filter act on B x B (unwrapped_scores'
    template, the exhaustive mode's in a box that holds the CTF's spread) instead of wrapping around the template box.
    Patches and correlations as Band's, on B."""

    def __init__(self, tm: Templates, B: int):
        self.vol_b, self.b0 = tm.vol, tm.b
        tmB = Templates(_BoxB(int(B), tm.vol.dev), tm.apix, tm.res_a, tm.optics, tm.wh, tm.bfactor)
        super().__init__(tmB)

    def project(self, A: torch.Tensor) -> torch.Tensor:
        b, B = self.b0, self.tm.b
        o = B // 2 - b // 2
        real = torch.fft.irfft2(project(self.vol_b, A), s=(b, b), norm="forward")
        big = torch.zeros((len(real), B, B), device=real.device)
        big[:, o:o + b, o:o + b] = real
        del real
        return torch.fft.rfft2(big, norm="forward").reshape(len(big), -1).index_select(1, self.kidx)


_MM32 = True                                          # False: this torch has no fp16 x fp16 -> float32 product


def _mm32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b with float32 results for fp16 operands (torch.mm out_dtype): an fp16 result rounds every product to 1 /
    2048 of its size, and cuBLAS may reduce long inner dimensions in fp16 - the same correlation came out up to 1 fp16
    ulp (4e-3 at values ~4) different with the rows batched otherwise, on an RTX 2080 Ti and an RTX PRO 4500
    Blackwell alike, against 7e-5 - 2e-4 with float32 results, at the same speed (inner dimension 13,000 - 30,000).
    Other dtypes, or a torch without out_dtype: the plain product."""
    global _MM32
    if _MM32 and a.dtype == torch.float16 and b.dtype == torch.float16:
        try:
            return torch.mm(a, b, out_dtype=torch.float32)
        except (TypeError, RuntimeError, NotImplementedError) as e:   # (no out_dtype here: the fp16 product from now on)
            if gpu.device_oom(e):
                raise
            _MM32 = False
    return a @ b


def search_sites_f(wh: Whitened, tm: Templates, A: torch.Tensor, ctf0: torch.Tensor, yx: np.ndarray, r: int,
                   chunk: int = 2048, log=None, work: int | None = None, band: Band | None = None) -> dict:
    """search_sites in Fourier space (Band): the same per-row statistics (max, its trial, mean and std over every
    orientation x plane), the templates only projected on the band and multiplied by each plane's CTF - no inverse
    transforms - and the GEMM's inner dimension the band's 2K real values (pi / 4 of b^2 at res = 2 x pixel)."""
    dev = tm.vol.dev
    work = work or budget(dev)
    band = band or Band(tm)
    # (MPS: no fp16 x fp16 -> float32 product, _mm32; fp16 results there rounded the site maxima by ~1e-2 and with the
    # batching: float32 vectors)
    dt = torch.float16 if gpu.is_gpu(dev) and torch.device(dev).type != "mps" else torch.float32
    es = 2 if dt == torch.float16 else 4
    K2 = 2 * band.K
    ns, nsh = len(yx), (2 * r + 1) ** 2
    img = wh.image.to(dev)
    n_df = len(ctf0)
    per_site = nsh * K2 * es                  # the band vectors kept (Band.patches makes them ~1 GB at a time)
    blk = int(max(1, min(ns, 0.4 * work // per_site)))
    # templates per chunk: the projections (complex K), the planes' products and the fp16 vectors
    per_t = band.K * 8 * (1 + 2 * n_df) + n_df * K2 * es
    chunk = int(max(8, min(max(64, chunk // n_df), 0.25 * work // per_t)))      # orientations (x n_df templates)
    chunk = chunk // 64 * 64 if chunk >= 64 else chunk // 8 * 8
    yx = torch.as_tensor(yx, device=dev)
    pw = int(0.3 * work)                       # the patches' temporaries per pass (Band.patches; next to t and Xb)
    X = band.patches(img, yx, r, dt, work=pw) if blk >= ns else None
    R = ns * nsh
    rows = int(max(1024, 0.25 * work // (chunk * n_df * 4 + 16)))         # (the products in float32: _mm32)
    mxv = torch.full((R,), -1e30, device=dev)
    arg = torch.zeros(R, dtype=torch.long, device=dev)
    s1 = torch.zeros(R, device=dev, dtype=gpu.wide(dev))
    s2 = torch.zeros(R, device=dev, dtype=gpu.wide(dev))
    C = band.ctf(ctf0)
    t0 = time.perf_counter()
    pace = gpu.Pace(dev)
    for i in range(0, len(A), chunk):
        t = band.templates(A[i:i + chunk], C, dt)                         # row = orientation x n_df + plane
        for s0 in range(0, ns, blk):
            Xb = X if X is not None else band.patches(img, yx[s0:s0 + blk], r, dt, work=pw)
            o0 = 0 if X is not None else s0 * nsh
            for r0 in range(0, len(Xb), rows):
                cc = _mm32(Xb[r0:r0 + rows], t.T)
                sl = slice(o0 + r0, o0 + r0 + len(cc))
                bm, bi = cc.max(1)
                bm = bm.float()
                up = bm > mxv[sl]
                mxv[sl] = torch.where(up, bm, mxv[sl])
                arg[sl] = torch.where(up, bi + i * n_df, arg[sl])
                s1[sl] += cc.sum(1, dtype=torch.float32).to(s1.dtype)
                s2[sl] += torch.linalg.vector_norm(cc, dim=1, dtype=torch.float32).to(s2.dtype) ** 2
                del cc
                pace.mark()
            if X is None:
                del Xb
        del t
        if log is not None and (i // chunk) % max(1, 102400 // chunk) == max(1, 102400 // chunk) - 1:
            log(f"[tm] sites: {i + chunk:,} of {len(A):,} orientations ({time.perf_counter() - t0:.0f} s)")
    del X
    N = len(A) * n_df
    mean = (s1 / N).float()
    sd = torch.sqrt((s2 / N - (s1 / N) ** 2).clamp_min(1e-12)).float()
    sh = lambda v: v.reshape(ns, nsh)                 # noqa: E731
    return dict(max=sh(mxv), arg=sh(arg), mean=sh(mean), std=sh(sd), z=sh((mxv - mean) / sd), n_trials=N, nsh=nsh,
                n_df=n_df)


# ---------------------------------------------------------------------------------------------- low-rank sieve
# search_svd: the whole-micrograph correlations of a template set through a basis of K components (the leading
# eigenvectors of the templates' Gram matrix): K correlation maps, then per trial a K-term combination at every pixel,
# fused with the running maximum (_svd_max_kernel) so no map of a trial is ever written.
SVD_BT, SVD_BP, SVD_BK = 128, 128, 64               # the fused kernel's tiles: trials, pixels, components
_SVD_ACC16 = os.environ.get("CELERIS_TM_SVD_ACC16", "1") != "0"
_SVDMAX: dict = {}                                    # (second, acc16) -> kernel (False: unavailable)
_SVD_CONFIG: dict = {}                                # device name -> (num_warps, num_stages) that compiled
_SVD_OFF = False                                      # every launch config of the sieve kernel failed: matrix products
                                                      # for it from then on (the other Triton kernels keep _TRITON)


def _svd_max_kernel(second: bool, acc16: bool):
    """Triton kernel: for a tile of SVD_BP pixels, every trial's correlation c = A U (A: (T, Kp) coefficients, U:
    (Kp, P) basis maps, fp16) in tiles of SVD_BT trials by tensor-core dots (fp32 sums; acc16: each SVD_BK block of
    components summed in fp16, the blocks in fp32 - 1.3x on an RTX 5090. Its error on values of sd ~1 (the scale of a
    unit-norm template's correlation with the unit-variance image): median 5e-4, max 3e-3 at values up to 6 on an RTX
    PRO 4500 Blackwell, about 3x that on an RTX 2080 Ti; fp32 sums within 1e-5 on both. The sieve only proposes sites,
    each scored again exactly), each tile's best trial merged into the running max / argmax and (second) the best trial
    far in orientation from the best one, as _reduce_kernel does per batch. The state lives in registers and is written
    once. None without Triton."""
    key = (bool(second), bool(acc16))
    if not _TRITON or _SVD_OFF:
        return None
    if key not in _SVDMAX:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def kern(Acf, U, Q, mxv, arg, mx2, arg2, T, Kp, P, ldu, n_df, ca2,
                     SECOND: tl.constexpr, ACC16: tl.constexpr, BT: tl.constexpr, BP: tl.constexpr,
                     BK: tl.constexpr):
                pid = tl.program_id(0)
                offs_p = pid * BP + tl.arange(0, BP)
                pm = offs_p < P
                po = offs_p.to(tl.int64)
                rk = tl.arange(0, BK)
                best = tl.full([BP], -3.0e38, tl.float32)
                bi = tl.zeros([BP], dtype=tl.int32)
                m2 = tl.full([BP], -3.0e38, tl.float32)
                g2 = tl.zeros([BP], dtype=tl.int32)
                q0 = tl.zeros([BP], dtype=tl.float32)
                q1 = tl.zeros([BP], dtype=tl.float32)
                q2 = tl.zeros([BP], dtype=tl.float32)
                q3 = tl.zeros([BP], dtype=tl.float32)
                for t0 in range(0, T, BT):
                    offs_t = t0 + tl.arange(0, BT)
                    arow = Acf + offs_t.to(tl.int64)[:, None] * Kp
                    acc = tl.zeros([BT, BP], dtype=tl.float32)
                    for k0 in range(0, Kp, BK):
                        kk = k0 + rk
                        a = tl.load(arow + kk[None, :])                  # rows padded to a multiple of BT
                        u = tl.load(U + kk.to(tl.int64)[:, None] * ldu + po[None, :])   # ldu >= the tiles' end
                        if ACC16:
                            acc += tl.dot(a, u, out_dtype=tl.float16).to(tl.float32)
                        else:
                            acc += tl.dot(a, u)
                    acc = tl.where((offs_t < T)[:, None], acc, -3.0e38)
                    tb, ti = tl.max(acc, axis=0, return_indices=True)     # (one reduction: max and its first index)
                    ti = ti.to(tl.int32) + t0
                    up = tb > best
                    if SECOND:
                        o = (ti // n_df) * 4
                        p0 = tl.load(Q + o)
                        p1 = tl.load(Q + o + 1)
                        p2 = tl.load(Q + o + 2)
                        p3 = tl.load(Q + o + 3)
                        far = tl.abs(p0 * q0 + p1 * q1 + p2 * q2 + p3 * q3) < ca2
                        to2 = up & far                     # a new, distant best: the old best becomes the second
                        m2 = tl.where(to2, best, m2)
                        g2 = tl.where(to2, bi, g2)
                        nb = (tb <= best) & far & (tb > m2)
                        m2 = tl.where(nb, tb, m2)
                        g2 = tl.where(nb, ti, g2)
                        q0 = tl.where(up, p0, q0)
                        q1 = tl.where(up, p1, q1)
                        q2 = tl.where(up, p2, q2)
                        q3 = tl.where(up, p3, q3)
                    best = tl.where(up, tb, best)
                    bi = tl.where(up, ti, bi)
                tl.store(mxv + offs_p, best, mask=pm)
                tl.store(arg + offs_p, bi, mask=pm)
                if SECOND:
                    tl.store(mx2 + offs_p, m2, mask=pm)
                    tl.store(arg2 + offs_p, g2, mask=pm)
            _SVDMAX[key] = kern
        except Exception:                            # noqa: BLE001
            _SVDMAX[key] = False
    return _SVDMAX[key] or None


def svd_fused(dev) -> bool:
    """The low-rank sieve pays only with the fused kernel (a GPU with Triton); otherwise the cascade runs search_full
    (its matrix-product fallback would form every trial's map). The kernel is compiled and launched once on a tiny
    problem here (per device), so a compiler that fails is found before a micrograph depends on it."""
    if not (gpu.is_gpu(dev) and _TRITON and _svd_max_kernel(True, _SVD_ACC16) is not None):
        return False
    z = torch.zeros((SVD_BT, SVD_BK), dtype=torch.float16, device=dev)
    name = str(z.device)
    if name not in _SVD_CONFIG:
        try:
            u = torch.zeros((SVD_BK, SVD_BP), dtype=torch.float16, device=dev)
            m, a = torch.empty(SVD_BP, device=dev), torch.empty(SVD_BP, dtype=torch.int32, device=dev)
            q = torch.zeros((1, 4), device=dev)
            _svd_max(z, u, SVD_BP, 1, m, a, (m.clone(), a.clone(), q, 1, 0.5), int(1e7))
        except Exception as e:                       # noqa: BLE001
            gpu.kernel_fallback("the low-rank sieve (tm2d)", e)
            return False
    return name in _SVD_CONFIG


def _svd_max_torch(Acf, U, P, T, mxv, arg, second, work):
    """_svd_max_kernel's result by matrix products and _reduce (tiles of SVD_BT trials: the same second-best
    bookkeeping): the CPU path and the kernel's reference."""
    mxv.fill_(-3.0e38)
    arg.zero_()
    if second is not None:
        second[0].fill_(-3.0e38)
        second[1].zero_()
    Kp = U.shape[0]
    # pixel blocks: their float32 basis maps and SVD_BT trials' maps in a quarter of the budget
    pc = int(max(1, min(P, 0.25 * work // ((Kp + SVD_BT) * 4))))
    for p0 in range(0, P, pc):
        p1 = min(P, p0 + pc)
        n = p1 - p0
        Uf = U[:, p0:p1].float()
        rows = int(max(1, min(T, (0.125 * work // max(n * 4, 1)) // SVD_BT))) * SVD_BT
        dummy = torch.zeros(1, n, device=U.device)
        mv, av = mxv[p0:p1].view(1, n), arg[p0:p1].view(1, n)
        sec = None if second is None else (second[0][p0:p1].view(1, n), second[1][p0:p1].view(1, n)) + tuple(second[2:])
        for t0 in range(0, T, rows):
            cc = Acf[t0:min(T, t0 + rows)].float() @ Uf
            for j in range(0, len(cc), SVD_BT):
                _reduce(cc[j:j + SVD_BT].reshape(-1, 1, n).contiguous(), 1, n, mv, av, t0 + j, dummy, dummy, False, sec)
            del cc
        del Uf


def _svd_max(Acf, U, P, T, mxv, arg, second=None, work=None):
    """Per pixel p < P (columns of U, row stride U.stride(0) >= P rounded up to SVD_BP) the max / argmax over the
    T trials of Acf @ U, and
    with second = (mx2, arg2, Q, n_df, ca2) the best trial far in orientation from the best one; written into the
    flat float32 / int32 views mxv, arg (and mx2, arg2). The fused kernel on a GPU, matrix products otherwise."""
    global _SVD_OFF
    dev = U.device
    kern = _svd_max_kernel(second is not None, _SVD_ACC16) \
        if gpu.is_gpu(dev) and _TRITON and not _SVD_OFF and U.dtype == torch.float16 else None
    if kern is not None:
        mx2, arg2, Q, n_df, ca2 = second if second is not None else (mxv, arg, mxv, 1, 0.0)
        name = str(dev)
        cfgs = [_SVD_CONFIG[name]] if name in _SVD_CONFIG else [(8, 3), (8, 2), (4, 2)]
        err = None
        for nw, ns in cfgs:                           # 3 stages need 96 KB of shared memory (older cards: 64 KB)
            try:
                go = gpu.launch(kern, (triton_cdiv(P, SVD_BP),), Acf.device)
                go(Acf, U, Q, mxv, arg, mx2, arg2, int(T), int(Acf.shape[1]), int(P),
                                               int(U.stride(0)), int(n_df), float(ca2), SECOND=second is not None,
                                               ACC16=_SVD_ACC16, BT=SVD_BT, BP=SVD_BP, BK=SVD_BK, num_warps=nw,
                                               num_stages=ns)
                _SVD_CONFIG[name] = (nw, ns)
                return
            except Exception as e:                   # noqa: BLE001 - out of shared memory: fewer stages
                err = e
                continue
        gpu.kernel_fallback("the low-rank sieve (tm2d)", err)
        _SVD_OFF = True                               # this kernel only: _reduce / _slice / _vectors kernels stay on
    _svd_max_torch(Acf, U, P, T, mxv, arg, second, work or budget(dev))


def svd_basis(band: "Band", A: torch.Tensor, C: torch.Tensor, energy: float, work: int, k_max: int = 0) -> dict:
    """The templates of orientations A x planes C (Band.templates, rows orientation x n_df + plane) in the Euclidean
    coordinates y = sqrt(w) [Re T, Im T] / |T|_w (|y| = 1 = the real-space template's norm): their Gram matrix, its
    leading eigenvectors E holding `energy` of the summed energy (K of them, padded to a multiple of SVD_BK), and each
    template's coefficients Acf = Y E (fp16 on a GPU, rows padded to a multiple of SVD_BT). Also lam = the column sums
    of Acf^2 and abar = the column sums of Acf (each pixel's sum and sum of squares over the trials follow from them),
    and the captured share of the energy. None when the coefficients would take more than half of work."""
    dev = band.w.device
    dt = torch.float16 if gpu.is_gpu(dev) else torch.float32
    es = 2 if dt == torch.float16 else 4
    n_df = len(C)
    D = 2 * band.K
    N = len(A) * n_df
    sw = torch.sqrt(band.w).repeat(2).to(dt)
    per_t = band.K * 8 * (1 + 2 * n_df) + n_df * D * es * 2
    chunk = int(max(64, min(8192, 0.2 * work // per_t)))
    G = torch.zeros((D, D), device=dev)
    for i in range(0, len(A), chunk):
        Y = band.templates(A[i:i + chunk], C, dt).mul_(sw)
        G += (Y.T @ Y).float()
        del Y
    # float32 on a GPU (7,200^2: 0.35 s on an RTX 5090), float64 on the CPU; MPS: on the CPU (no eigh / float64)
    try:
        ev, E = torch.linalg.eigh(G.to(gpu.exact_device(dev)).double() if not gpu.is_gpu(dev) or dev.type == "mps"
                                  else G)
    except torch.linalg.LinAlgError:                 # float32 on the GPU did not converge (a rod-shaped template
        ev, E = torch.linalg.eigh(G.cpu().double())  # at 8 A: "ill-conditioned"; job failed): float64 on the CPU
    del G
    ev_all = ev.flip(0).clamp_min(0)
    ev, E = ev_all.float().to(dev), E.flip(1).float().to(dev)
    cum = torch.cumsum(ev, 0) / ev.sum().clamp_min(1e-30)
    if float(energy) >= 1.0:
        # every component: the float32 share reached 1.0 while components with energy were left (energy 1.0 kept 764
        # or 789 of them by the thread count of the BLAS that summed G, and the basis search differed from search_full
        # by 0.0021 or 0.0007: tests/test_tm2d.py's CPU tolerance). The share in float64 on the host keeps them all.
        # A share below 1 (the default 0.98) keeps the float32 rule, so its basis is unchanged.
        cum = (torch.cumsum(ev_all.double().cpu(), 0) / ev_all.double().cpu().sum().clamp_min(1e-300))
        K = int(torch.searchsorted(cum, torch.tensor(1.0, dtype=cum.dtype)).item()) + 1
    else:
        K = int(torch.searchsorted(cum, torch.tensor(float(energy), device=dev, dtype=cum.dtype)).item()) + 1
    K = min(K, D, k_max or D)
    Kp = triton_cdiv(K, SVD_BK) * SVD_BK
    Tp = triton_cdiv(N, SVD_BT) * SVD_BT
    if Tp * Kp * es > 0.5 * work:                      # the coefficients would not fit: the caller searches plainly
        return None
    Ek = torch.zeros((D, Kp), device=dev, dtype=dt)
    Ek[:, :K] = E[:, :K].to(dt)
    Acf = torch.zeros((Tp, Kp), device=dev, dtype=dt)
    for i in range(0, len(A), chunk):
        Y = band.templates(A[i:i + chunk], C, dt).mul_(sw)
        Acf[i * n_df:i * n_df + len(Y)] = Y @ Ek
        del Y
    wd = gpu.wide(dev)
    lam = torch.zeros(Kp, device=dev, dtype=wd)
    abar = torch.zeros(Kp, device=dev, dtype=wd)
    rows = int(max(SVD_BT, min(65536, 0.05 * work // (Kp * 8))))     # (a float32 copy and its square)
    for i in range(0, N, rows):
        a = Acf[i:min(N, i + rows)].float()
        lam += a.square().sum(0).to(wd)
        abar += a.sum(0).to(wd)
    return dict(E=E[:, :K].contiguous(), K=K, Kp=Kp, Acf=Acf, lam=lam.float(), abar=abar.float(), N=N,
                captured=float(cum[K - 1]))


def basis_templates(band: "Band", E: torch.Tensor) -> torch.Tensor:
    """Real templates (K, b, b) of unit norm whose correlation with an image is the coefficient's: u_k with
    <u_k, t> = <e_k, y(t)> for every template t of the band (half spectrum e_k / (b sqrt(w)) on its points)."""
    b = band.tm.b
    K = E.shape[1]
    sw = torch.sqrt(band.w).repeat(2)
    V = (E.T / (b * sw)).float()                                              # (K, D)
    H = torch.zeros((K, b, b // 2 + 1), dtype=torch.complex64, device=E.device)
    H[:, band.keep] = torch.complex(V[:, :band.K], V[:, band.K:])
    return torch.fft.irfft2(H, s=(b, b), norm="forward")


def search_svd(wh: Whitened, tm: Templates, A: torch.Tensor, ctf_p: torch.Tensor, work: int | None = None,
               second_deg: float = 0.0, energy: float = 0.98, k_max: int = 0, info: dict | None = None) -> dict:
    """search_full through a low-rank basis of the templates (svd_basis): the K basis templates correlated with the
    micrograph by FFT (in strips of rows, so their maps fit the budget), then every trial's map = its K coefficients
    times the basis maps, maximised per pixel inside the fused kernel (_svd_max) - the trials' maps are never
    written. The mean and sd per pixel come from the coefficients: sum_j c_j = abar . U, sum_j c_j^2 = sum_k lam_k
    U_k^2 (the basis is orthogonal, so Acf^T Acf is diagonal). Each trial's map is its template's projection on the
    basis: on noise its sd is sqrt(captured share) and a matching particle's peak the share, so z falls by
    1 - sqrt(share) (energy 0.98: ~1 %). Same outputs as search_full (max / arg / mean / std / z, max2 / arg2 / z2)
    and `captured` (the share); z and z2 are the basis maps' own scores, std is the exact maps' sd estimated as the
    basis maps' / sqrt(share) (for exact templates scored against this pixel's statistics: lamella image 105, ratio
    to the exact sd 0.986 - 0.992 at the 1st - 99th percentile at share 0.98, mean within 4e-4 sd); info gets K, the
    share, the strips and stage times."""
    m = wh.image
    dev = tm.vol.dev
    work = work or budget(dev)
    my, mx = m.shape
    b = tm.b
    c = b // 2
    t0 = time.perf_counter()
    band = Band(tm)
    C = band.ctf(ctf_p)
    n_df = len(C)
    D = 2 * band.K
    # the Gram matrix, its eigenvectors and eigh's workspace (~3 D^2 floats), then the coefficients: a template box
    # too large for the budget (D 7,200 for the lamellae's sieve: 0.6 GB) is searched plainly
    fits = 12 * D * D <= 0.5 * work and (svd_fused(dev) or not gpu.is_gpu(dev))   # (a GPU without the kernel: plain)
    bs = svd_basis(band, A, C, energy, work, k_max) if fits else None
    if bs is None:
        if info is not None:
            info.update(fallback="search_full")
        return search_full(wh, tm, A, ctf_p, work=work, second_deg=second_deg, gemm_fwd=True)
    K, Kp, Acf, N = bs["K"], bs["Kp"], bs["Acf"], bs["N"]
    u = basis_templates(band, bs["E"])
    tim = dict(basis=0.0, maps=0.0, max=0.0)

    def lap(key, t):                                  # stage times for info (synchronised only then)
        if info is not None:
            gpu.synchronize(dev)
            tim[key] += time.perf_counter() - t
        return time.perf_counter()
    t1 = lap("basis", t0)
    dt = Acf.dtype
    es = 2 if dt == torch.float16 else 4
    Ny, Nx = fft_grid(my, mx, dev)
    mp = torch.zeros((Ny, Nx), device=dev)
    mp[:my, :mx] = m.to(dev)
    # strips of rows: their basis maps (Kp x rows x mx) in a third of the budget
    left = max(work * 0.35 - Acf.numel() * es, work * 0.1)
    H = int(max(8, min(my, left // (Kp * mx * es))))
    n_st = triton_cdiv(my, H)
    H = triton_cdiv(my, n_st)
    Hs = smooth_sizes(H + b - 1)[0]
    # rows aligned and padded to whole pixel tiles: the kernel loads them unmasked (a masked load of a row length
    # that is no multiple of 16 is split into scalar loads: 177 vs 240 TFLOPS on an RTX 5090)
    Ub = torch.zeros((Kp, triton_cdiv(H * mx, SVD_BP) * SVD_BP), device=dev, dtype=dt)
    kx = torch.fft.rfftfreq(Nx, device=dev)[None, :]
    ph = torch.exp(-2j * math.pi * kx * c) / (Hs * Nx)
    B = _batch(dev, Hs, Nx, b, int(work * 0.4))
    mxv = torch.empty((my, mx), device=dev)
    arg = torch.empty((my, mx), dtype=torch.int32, device=dev)
    second = None
    if second_deg > 0:
        mx2 = torch.empty((my, mx), device=dev)
        arg2 = torch.empty((my, mx), dtype=torch.int32, device=dev)
        Q = quaternions(A.cpu()).float().contiguous().to(dev)
        ca2 = math.cos(math.radians(second_deg) / 2)
    s1 = torch.empty((my, mx), device=dev)
    s2 = torch.empty((my, mx), device=dev)
    lam, abar = bs["lam"][:K], bs["abar"][:K]
    pace = gpu.Pace(dev)
    for st in range(n_st):
        y0 = st * H
        h = min(H, my - y0)
        P = h * mx
        rows = (y0 - c + torch.arange(h + b - 1, device=dev)) % Ny     # the full grid's rows, as search_full reads them
        S = torch.zeros((Hs, Nx), device=dev)
        S[:h + b - 1] = mp[rows]
        MS = torch.fft.rfft2(S) * ph
        del S
        for k0 in range(0, K, B):
            T = gpu.conj_(torch.fft.fft(torch.fft.rfft(u[k0:k0 + B], n=Nx, dim=-1), n=Hs, dim=-2)).mul_(MS)
            cc = torch.fft.irfft2(T, s=(Hs, Nx), norm="forward")     # (not cufft.c2r: the low-rank basis is stored
            # at float16, where the in-place plan's last-bit differences flipped roundings - z up to 0.004 apart, 2 of 605
            # lamella picks at the threshold; this path is not where the time goes)
            del T
            Ub[k0:k0 + len(cc), :P] = cc[:, :h, :mx].reshape(len(cc), -1).to(dt)
            del cc
            pace.mark()
        del MS
        sl = slice(y0 * mx, y0 * mx + P)
        s1v, s2v = s1.view(-1)[sl], s2.view(-1)[sl]
        s1v.zero_()
        s2v.zero_()
        for k0 in range(0, K, 64):                     # sums over the trials from the coefficients
            Uf = Ub[k0:min(K, k0 + 64), :P].float()
            s1v += abar[k0:k0 + len(Uf)] @ Uf
            s2v += lam[k0:k0 + len(Uf)] @ Uf.square()     # (not in place: .float() of a float32 store is itself)
            del Uf
        t1 = lap("maps", t1)
        sec = None if second_deg <= 0 else (mx2.view(-1)[sl], arg2.view(-1)[sl], Q, n_df, ca2)
        _svd_max(Acf, Ub, P, N, mxv.view(-1)[sl], arg.view(-1)[sl], sec, work)
        pace.mark()
        t1 = lap("max", t1)
    if info is not None:
        info.update(K=K, captured=round(bs["captured"], 5), strips=n_st,
                    stage_s={k: round(v, 2) for k, v in tim.items()})
    del Ub, Acf, mp
    mean = s1 / N
    sd = torch.sqrt((s2 / N - mean * mean).clamp_min(1e-12))
    del s1, s2
    f = max(bs["captured"], 1e-6)
    out = dict(max=mxv, arg=arg, mean=mean, std=sd / math.sqrt(f), z=(mxv - mean) / sd, n_trials=N, captured=f)
    if second_deg > 0:
        out.update(max2=mx2, arg2=arg2, z2=(mx2 - mean) / sd)
    return out


def _para(m_, c_, p_):
    """Offset (-0.5..0.5) of a parabola's vertex through three equally spaced values."""
    d = m_ - 2 * c_ + p_
    return torch.where(d.abs() > 1e-9, 0.5 * (m_ - p_) / d, torch.zeros_like(d)).clamp(-0.5, 0.5)


def _dedup_orient(xy: np.ndarray, A: torch.Tensor, z: np.ndarray, dist: float, deg: float) -> np.ndarray:
    """Indices (sorted) of the sites kept when, best first, a site within dist (A) of a kept one with an orientation
    within deg of it is dropped (the same particle found twice; two overlapping particles differ in orientation)."""
    if not len(z):
        return np.zeros(0, np.int64)
    from scipy.spatial import cKDTree
    o = np.argsort(-z)
    q = quaternions(A[torch.as_tensor(o, device=A.device)].cpu()).numpy()
    xs = xy[o]
    ca = math.cos(math.radians(deg) / 2)
    pr = cKDTree(xs).query_pairs(dist, output_type="ndarray")                  # (i, j), i < j: i the better
    if len(pr):
        pr = pr[np.abs((q[pr[:, 0]] * q[pr[:, 1]]).sum(1)) >= ca]
    return np.sort(o[_greedy_keep(len(o), pr)])


def _greedy_keep(n: int, pairs: np.ndarray) -> np.ndarray:
    """Keep mask of n items ranked best first when, in rank order, an item is dropped if a kept better item is paired
    with it (pairs (i, j), i < j) - the sequential greedy suppression, in rounds over the pairs (each round settles
    at least the best unsettled item: a Python loop over 300k sites took 1 s per image)."""
    state = np.zeros(n, np.int8)                       # 0 open, 1 kept, -1 dropped
    if not len(pairs):
        return np.ones(n, bool)
    i, j = pairs[:, 0], pairs[:, 1]
    while True:
        open_ = state == 0
        if not open_.any():
            break
        state[j[(state[i] == 1) & open_[j]]] = -1      # a kept better item drops it
        blocked = np.zeros(n, bool)
        blocked[j[(state[i] == 0) & (state[j] == 0)]] = True      # an open better item still might
        state[(state == 0) & ~blocked] = 1
    return state == 1


def final_picks(xy_a: np.ndarray, A: torch.Tensor, z: np.ndarray, md: float, deg: float = 15.0,
                dz: np.ndarray | None = None, depth_a: float = 0.0) -> np.ndarray:
    """Boolean keep of the picks (best first): a pick closer than md to a better one is dropped when its orientation
    is within deg of the better one's (the same particle found twice); one closer than md / 2 whatever its orientation
    (with dz and depth_a > 0: only when its centre - image position and defocus offset (depth) - is also closer than
    depth_a to the better one's in 3D).
    Particles overlapping in projection at other depths keep their own picks: on the lamellae (EMPIAR-11544, image
    105) a plain md (137 A) dropped 25 of the 175 exhaustive detections, md / 2 none (the deposited MIP peaks are
    maxima in squares of 137 A: at least 68 A apart); on image 111, 7 of its 509 were dropped by md / 2 for a better
    exhaustive detection 27 - 61 A away and 300 - 700 A deeper or higher (the full statistic at both within 0.02 of
    the cascade's z): two particles. Pairs between md / 2 and md with other orientations stay whatever their depths:
    the deposited maxima of squares of 137 A hold pairs that close, and refined depths are not precise enough to call
    them one particle."""
    keep = np.zeros(len(z), bool)
    if not len(z):
        return keep
    k = _dedup_orient(xy_a, A, z, md, deg)
    if dz is None or depth_a <= 0:
        from .picking import dedup
        k = k[dedup(xy_a[k], z[k], 0.5 * md)]
    else:
        from scipy.spatial import cKDTree
        o = k[np.argsort(-z[k], kind="stable")]
        xs, ds = xy_a[o], np.asarray(dz, np.float64)[o]
        alive = np.ones(len(o), bool)
        for i, js in enumerate(cKDTree(xs).query_ball_point(xs, 0.5 * md)):
            if not alive[i] or len(js) < 2:
                continue
            js = np.asarray(js)
            js = js[js > i]
            d3 = np.sqrt(((xs[js] - xs[i]) ** 2).sum(1) + (ds[js] - ds[i]) ** 2)    # centre to centre in 3D
            alive[js[d3 < depth_a]] = False
        k = o[alive]
    keep[k] = True
    return keep


def pose_angles(A: np.ndarray, B: np.ndarray, ops: np.ndarray | None = None) -> np.ndarray:
    """Rotation angle (deg) between poses A[i] and B[i] (n, 3, 3), the smallest over the symmetry's equivalent poses
    B S (ops (S, 3, 3); None: C1)."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    M = np.einsum("nji,njk->nik", A, B)                                   # A^T B
    ops = np.eye(3)[None] if ops is None else np.asarray(ops, np.float64)
    tr = np.einsum("nik,ski->ns", M, ops)                                 # trace(A^T B S)
    return np.degrees(np.arccos(np.clip((tr.max(1) - 1) / 2, -1, 1)))


def drop_ghosts(xy_a: np.ndarray, z: np.ndarray, keep: np.ndarray, r_a: float, A=None, deg: float = 0.0,
                ops=None, any_a: float = 0.0) -> tuple[np.ndarray, int, int]:
    """keep without the weaker of any two kept picks closer than r_a in the image whose poses A (n, 3, 3) agree within
    deg up to the symmetry ops (deg 0: whatever their poses), and of any two closer than any_a whatever their poses -
    in both cases whatever their depths (a particle found again at another depth: see
    TemplateMatchSettings.ghost_xy_a / ghost_any_xy_a); and how many were dropped as the same position and pose, and
    as the same position alone (a pick both rules would drop counts as the first)."""
    keep = np.asarray(keep, bool).copy()
    r_pose, r_pos = (r_a, any_a) if deg > 0 else (0.0, max(r_a, any_a))
    if max(r_pose, r_pos) <= 0 or keep.sum() < 2:
        return keep, 0, 0
    from scipy.spatial import cKDTree
    k = np.nonzero(keep)[0]
    o = k[np.argsort(-np.asarray(z)[k], kind="stable")]
    tree = cKDTree(np.asarray(xy_a, np.float64)[o])
    pairs = {}                                                            # (i, j), i < j: i the stronger -> pose rule
    if r_pos > 0:
        pairs.update((p, False) for p in map(tuple, tree.query_pairs(r_pos, output_type="ndarray").tolist()))
    if r_pose > 0:
        pr = tree.query_pairs(r_pose, output_type="ndarray")
        if len(pr):
            An = (A.cpu().numpy() if torch.is_tensor(A) else np.asarray(A))[o]
            pairs.update((p, True) for p in map(tuple, pr[pose_angles(An[pr[:, 0]], An[pr[:, 1]], ops) < deg].tolist()))
    alive = np.ones(len(o), bool)
    n_pose = n_pos = 0
    for (i, j), same_pose in sorted(pairs.items()):
        if alive[i] and alive[j]:
            alive[j] = False
            n_pose, n_pos = n_pose + same_pose, n_pos + (not same_pose)
    keep[o[~alive]] = False
    return keep, n_pose, n_pos


def grid_nearest(Qgrid: torch.Tensor, A: torch.Tensor, k: int) -> torch.Tensor:
    """Indices (n, k) of the k grid orientations (quaternions Qgrid (N, 4)) nearest each rotation A (n, 3, 3)."""
    q = quaternions(A.cpu()).to(Qgrid.device)
    out = torch.empty((len(q), k), dtype=torch.long, device=Qgrid.device)
    c = max(1, int(2e8 // max(len(Qgrid), 1)))
    for i in range(0, len(q), c):
        out[i:i + c] = (q[i:i + c] @ Qgrid.T).abs_().topk(k, dim=1).indices
    return out


def perturbations(step_deg: float, n: int, psi_step: float, n_psi: int) -> torch.Tensor:
    """Small rotations (m, 3, 3) applied in the image frame (D @ A): a (2n+1)^2 grid of out-of-plane tilts of step_deg
    times 2 n_psi + 1 in-plane angles psi_step apart; the identity among them."""
    D = local_rotations(step_deg, n)
    ps = torch.arange(-n_psi, n_psi + 1, dtype=torch.float32) * psi_step
    return (rotz(ps)[:, None] @ D[None]).reshape(-1, 3, 3)


def screen_sites(img: torch.Tensor, tm: Templates, yx: np.ndarray, parent: torch.Tensor, Agrid: torch.Tensor,
                 D: torch.Tensor, r: int, C: torch.Tensor, work: int | None = None) -> dict:
    """local_search for starting orientations on a grid (parent (n, s): indices into Agrid, -1 = none), the
    templates shared: every perturbation D @ Agrid[p] (x the planes of C (n_df, b, bh)) is made once per distinct
    parent p (real space, Templates.make) and correlated with the real-space patches of all its sites (a gather, no
    transform). Returns per site and start (n, s) the best correlation (-inf for none), pixel offset, orientation and
    plane, and per site the best start's."""
    dev = img.device
    n, ns_ = parent.shape
    b, n_df, m = tm.b, len(C), len(D)
    P = (2 * r + 1) ** 2
    dt = torch.float16 if gpu.is_gpu(dev) else torch.float32
    es = 2 if dt == torch.float16 else 4
    D = D.to(dev).float()
    pid = torch.arange(n * ns_, device=dev)                         # pair = site x ns + start
    par = parent.reshape(-1).to(dev)
    ok = par >= 0
    pid, par = pid[ok], par[ok]
    o = torch.argsort(par)
    pid, par = pid[o], par[o]
    uniq, cnt = torch.unique_consecutive(par, return_counts=True)
    first = torch.cumsum(cnt, 0) - cnt
    work = work or budget(dev)
    J = m * n_df
    ub = int(max(1, min(4096, 0.3 * work // (J * (b * b * (es + 4 * 1.5) + b * (b // 2 + 1) * 16)))))
    pb = int(max(1, min(8192, 0.3 * work // ((J + P) * b * b * es + P * J * 4 + (b + 2 * r) ** 2 * 8))))
    cc_p = torch.full((n * ns_,), -1e30, device=dev)
    k_p = torch.zeros(n * ns_, dtype=torch.long, device=dev)
    j_p = torch.zeros(n * ns_, dtype=torch.long, device=dev)
    yx_t = torch.as_tensor(yx, device=dev)
    fc = first.cpu().numpy()
    cn = cnt.cpu().numpy()
    for u0 in range(0, len(uniq), ub):
        u1 = min(u0 + ub, len(uniq))
        U = uniq[u0:u1]
        T = tm.make((D[None] @ Agrid[U][:, None]).reshape(-1, 3, 3), C, dt).reshape(len(U), J, b * b)
        a, z = int(fc[u0]), int(fc[u1 - 1] + cn[u1 - 1])
        for q0 in range(a, z, pb):
            q1 = min(z, q0 + pb)
            pp = pid[q0:q1]
            loc = torch.searchsorted(U, par[q0:q1])                    # each pair's parent among the batch's
            X = _patches(img, yx_t[pp // ns_], b, r, dt).reshape(len(pp), P, b * b)
            cc = torch.bmm(X, T[loc].transpose(1, 2)).float()            # (pairs, P, J)
            del X
            v, i = cc.reshape(len(pp), -1).max(1)
            del cc
            cc_p[pp], k_p[pp], j_p[pp] = v, i // J, i % J
        del T
    w = 2 * r + 1
    cc_p, k_p, j_p = cc_p.reshape(n, ns_), k_p.reshape(n, ns_), j_p.reshape(n, ns_)
    par2 = parent.to(dev).clamp(min=0)
    A_p = D[j_p // n_df] @ Agrid[par2]                              # (n, s, 3, 3)
    best, start = cc_p.max(1)
    ar = torch.arange(n, device=dev)
    kb = k_p[ar, start]
    return dict(cc=best, dy=kb // w - r, dx=kb % w - r, A=A_p[ar, start], plane=j_p[ar, start] % n_df, start=start,
                cc_s=cc_p, dy_s=k_p // w - r, dx_s=k_p % w - r, A_s=A_p, plane_s=j_p % n_df)


def local_search(img: torch.Tensor, band: Band, yx: np.ndarray, A0: torch.Tensor, D: torch.Tensor, r: int,
                 C: torch.Tensor, batch: int = 0, work: int | None = None) -> dict:
    """At each site (y, x) of img (the band's grid) and its starting orientation A0 (n, 3, 3): every perturbation D
    (m, 3, 3) of it (D @ A0) x every defocus plane of C (n_df, K) x every pixel within r - per-site templates, one
    batched GEMM per batch of sites. Returns per site the best correlation, its pixel offset (dy, dx), orientation and
    plane index, and the correlations of that template at the (2r+1)^2 pixels (sub-pixel position). A0 (n, s, 3, 3):
    s starting orientations per site, each perturbed by D."""
    dev = img.device
    if A0.dim() == 3:
        A0 = A0[:, None]
    ns_ = A0.shape[1]
    D = D.to(dev).float()
    D = D[None].expand(ns_, -1, -1, -1).reshape(-1, 3, 3)                       # (s m, 3, 3)
    start = torch.arange(ns_, device=dev).repeat_interleave(len(D) // ns_)        # each candidate's start
    n, m, n_df = len(yx), len(D), len(C)
    P = (2 * r + 1) ** 2
    K2 = 2 * band.K
    dt = torch.float16 if gpu.is_gpu(dev) else torch.float32
    per = m * n_df * K2 * 2 + m * band.K * 8 * (1 + n_df) + P * (K2 * 2 + band.tm.b ** 2 * 12) + P * m * n_df * 4
    batch = batch or int(max(1, min(4096, 0.4 * (work or budget(dev)) // per)))
    best = torch.empty(n, device=dev)
    kpix = torch.empty(n, dtype=torch.long, device=dev)
    jbest = torch.empty(n, dtype=torch.long, device=dev)
    grid = torch.empty((n, P), device=dev)
    want_row = m == 1 or m * n_df <= 64                # (one orientation: the defocus parabola reads every plane)
    row = torch.empty((n, m * n_df), device=dev) if want_row else None
    A0 = A0.to(dev).float()
    yt = torch.as_tensor(yx, device=dev)
    for s in range(0, n, batch):
        a = A0[s:s + batch][:, start]                                            # (nb, s m, 3, 3)
        nb = len(a)
        cand = (D[None] @ a).reshape(-1, 3, 3)                                   # (nb m, 3, 3)
        T = band.templates(cand, C, dt).reshape(nb, m * n_df, K2)               # row j = perturbation x n_df + plane
        X = band.patches(img, yt[s:s + nb], r, dt).reshape(nb, P, K2)
        cc = torch.bmm(X, T.transpose(1, 2)).float()                             # (nb, P, m n_df)
        del T, X
        v, i = cc.reshape(nb, -1).max(1)
        best[s:s + nb] = v
        kpix[s:s + nb] = i // (m * n_df)
        jbest[s:s + nb] = i % (m * n_df)
        grid[s:s + nb] = cc.gather(2, (i % (m * n_df))[:, None, None].expand(-1, P, 1))[:, :, 0]
        if want_row:
            row[s:s + nb] = cc.gather(1, (i // (m * n_df))[:, None, None].expand(-1, 1, m * n_df))[:, 0]
        del cc
    jd = jbest // n_df
    A = D[jd] @ A0[torch.arange(n, device=dev), start[jd]]
    w = 2 * r + 1
    return dict(cc=best, dy=kpix // w - r, dx=kpix % w - r, A=A, plane=jbest % n_df, grid=grid, k=kpix,
                start=start[jd], row=row)


# What site_z / screen_z / mid_z were tuned on: the 60S ribosome (342 A) on the 30 lamella images of EMPIAR-11544, a
# 3.5 A search with a threshold of 7.72. stage_expect gives a particle at that threshold z 6.25 at the sieve's 8 A and
# 6.86 at the middle stage's 6 A (medians; 28 of the 30 images 5.9 - 6.5 and all 6.7 - 7.0; the two images with a
# defocus under 1,400 A 5.1 and 5.5 at 8 A), and beta-galactosidase (12 micrographs, threshold 7.43) 5.85 / 6.32 -
# the two sets the fixed values were measured on. The reference is 0.9 x the lamellae's medians, below both sets: on
# them the cuts stay as tuned (lowering them 6 % on beta-galactosidase doubled the sites and added 0.7 s to 1.8 s per
# micrograph for 5 more of 2,452 particles). A 120 A pseudo-atomic test particle (threshold 6.95): 5.5 / 6.4; a 60 A
# one (6.81): 3.7 / 4.2 - its projections correlate 0.74 with each other at 8 A (the 60S: 0.02), so most of its
# correlation is in every trial's mean
STAGE_REF = dict(sieve=5.6, mid=6.2)
STAGE_FLOOR = 3.0           # scaled stage cuts are not lowered below this (the sieve's z-map at noise: median ~4)


def band_ratios(tm: Templates, ctf_p: torch.Tensor, res_list: tuple, n: int = 64, seed: int = 0) -> list:
    """For each resolution in res_list: the share of a matching particle's correlation that the frequencies to that
    resolution hold - sqrt(power of the whitened, CTF-modulated template to 1 / res over its power to tm.res_a), the
    rms over n random orientations (ctf_p: one CTF row). A stage of the cascade working at that resolution sees an
    at-threshold particle at about this share of the threshold (less what its coarser grid loses)."""
    from scipy.spatial.transform import Rotation
    dev = tm.vol.dev
    A = torch.as_tensor(Rotation.random(n, random_state=seed).as_matrix(), dtype=torch.float32, device=dev)
    T = project(tm.vol, A) * tm.ctf(ctf_p[:1])[0]                               # (n, b, bh)
    fx = tm.fx[None, :].expand(tm.b, -1)
    w = torch.where((fx == 0) | ((tm.b % 2 == 0) & (fx == tm.b // 2)), 1.0, 2.0)
    pw = (T.real ** 2 + T.imag ** 2) * w
    kr = torch.sqrt(tm.fy[:, None] ** 2 + tm.fx[None, :] ** 2) / (tm.b * tm.apix)
    tot = pw.sum((-2, -1)).clamp_min(1e-30)
    return [float(torch.sqrt(((pw * (kr <= 1.0 / r)).sum((-2, -1)) / tot).mean())) for r in res_list]


def stage_expect(tm: Templates, ctf_p: torch.Tensor, res_list: tuple, thr: float, n: int = 128, seed: int = 0) -> list:
    """The z a particle at the threshold of the full search is expected to show at a stage working to each resolution
    of res_list. At the particle's pixel a stage correlates templates of every orientation: the matching one gives S,
    another one S x rho (rho: the correlation of two orientations' templates in the stage's band) plus noise, so
    z = S (1 - mean rho) / sqrt(1 + S^2 var rho). S at the full band follows from z = thr there; at a stage it is
    that times the band's share (band_ratios). mean / var of rho from n random orientations' whitened, CTF-modulated
    templates. A small or featureless particle has similar projections at low resolution (mean rho large): its
    stage z is lower than the band's share alone says."""
    from scipy.spatial.transform import Rotation
    dev = tm.vol.dev
    A = torch.as_tensor(Rotation.random(n, random_state=seed).as_matrix(), dtype=torch.float32, device=dev)
    T = (project(tm.vol, A) * tm.ctf(ctf_p[:1])[0]).reshape(n, -1)
    fx = tm.fx[None, :].expand(tm.b, -1)
    w = torch.where((fx == 0) | ((tm.b % 2 == 0) & (fx == tm.b // 2)), 1.0, 2.0).reshape(-1)
    kr = (torch.sqrt(tm.fy[:, None] ** 2 + tm.fx[None, :] ** 2) / (tm.b * tm.apix)).reshape(-1)
    off = ~torch.eye(n, dtype=torch.bool, device=dev)

    def stats(keep):
        Y = T[:, keep] * torch.sqrt(w[keep])
        nrm = torch.sqrt((Y.real ** 2 + Y.imag ** 2).sum(1))
        Y = Y / nrm[:, None].clamp_min(1e-20)
        G = (Y.real @ Y.real.T + Y.imag @ Y.imag.T)[off]
        return nrm, float(G.mean()), float(G.var())
    n_f, m_f, v_f = stats(kr <= 1.0 / tm.res_a + 1e-9)
    S_f = thr / math.sqrt(max((1.0 - m_f) ** 2 - thr * thr * v_f, 1e-6))
    out = []
    for r in res_list:
        n_s, m_s, v_s = stats(kr <= 1.0 / r)
        share = float(torch.sqrt(((n_s / n_f.clamp_min(1e-20)) ** 2).mean()))
        S = share * S_f
        out.append(dict(z=S * (1.0 - m_s) / math.sqrt(1.0 + S * S * v_s), share=share, rho=m_s, rho_sd=math.sqrt(v_s)))
    return out


def scaled_cuts(s: TemplateMatchSettings, z_sieve: float, z_mid: float, ref: dict | None = None) -> dict:
    """site_z, screen_z, mid_z for this search (TemplateMatchSettings.stage_cuts "scaled"): each setting times
    z / z_ref (z_sieve, z_mid: stage_expect's z at the sieve's and the middle stage's resolution; ref: STAGE_REF), at
    most the setting itself and at least STAGE_FLOOR (or the setting when that is lower)."""
    ref = ref or STAGE_REF
    out = {}
    for key, z, zr in (("site_z", z_sieve, ref["sieve"]), ("screen_z", z_sieve, ref["sieve"]), ("mid_z", z_mid, ref["mid"])):
        v = float(getattr(s, key))
        out[key] = float(max(min(v, STAGE_FLOOR), min(v, v * z / max(zr, 1e-9))))
    return out


def unwrapped_box(tm: Templates, diameter_a: float, defocus_a: float, cap: float = 3.0) -> int:
    """The box (px, even, FFT-friendly) holding the particle and what the CTF at defocus_a spreads of it at the
    search's resolution on both sides (lambda x defocus / resolution each), at least the template box and at most cap
    x it."""
    spread = tm.optics.wavelength * abs(float(defocus_a)) / tm.res_a
    return int(min(nice_up(cap * tm.b), max(tm.b, nice_up((diameter_a + 2.0 * spread) / tm.apix))))


def unwrapped_scores(wh: Whitened, tm: Templates, yx: np.ndarray, A: torch.Tensor, ctf_p: torch.Tensor, box: int,
                     work: int | None = None) -> torch.Tensor:
    """Correlations (n, 9) of each site's template - orientation A[i], CTF row ctf_p[i] - with the micrograph at the
    3 x 3 pixels about yx[i] (row k: shift (k // 3 - 1, k % 3 - 1)), the template made as search_planes makes it: the
    projection zero-padded to `box` pixels before the CTF and the whitening filter, zero mean, unit norm. The templates
    of Templates.make / Band are the same product in the template box, periodic there: the signal the CTF spreads
    beyond the box is cut and comes back in at the opposite edge."""
    dev = tm.vol.dev
    b, B = tm.b, int(box)
    n = len(yx)
    out = torch.empty((n, 9), device=dev)
    if not n:
        return out
    fy, fx = freqs(B, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / (B * tm.apix)
    idx = torch.round(kr / wh.dk).long().clamp(max=len(wh.curve) - 1)
    filt = wh.curve.to(dev)[idx] * _lp(kr, tm.res_a, 0.05)
    if tm.bfactor:
        filt = filt * torch.exp(-tm.bfactor * kr * kr / 4)
    filt[0, 0] = 0.0
    o = B // 2 - b // 2
    img = wh.image.to(dev)
    yt = torch.as_tensor(np.asarray(yx), device=dev)
    A = A.to(dev).float()
    ctf_p = ctf_p.to(dev).float()
    # per site: its padded projection and spectrum, the template, the 9 patches of the micrograph (float32)
    chunk = int(max(1, min(1024, 0.3 * (work or budget(dev)) // (B * B * 4 * 16))))
    for s0 in range(0, n, chunk):
        P = project(tm.vol, A[s0:s0 + chunk])          # (as Templates.make projects)
        m_ = len(P)
        big = torch.zeros((m_, B, B), device=dev)
        big[:, o:o + b, o:o + b] = torch.fft.irfft2(P, s=(b, b), norm="forward")
        del P
        C = ctf_2d(ctf_p[s0:s0 + m_], tm.optics, fy, fx, B * tm.apix, bfactor=False) * filt
        t = torch.fft.irfft2(torch.fft.rfft2(big, norm="forward") * C, s=(B, B), norm="forward")
        del big, C
        t -= t.mean((-2, -1), keepdim=True)
        t /= t.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        x = _patches(img, yt[s0:s0 + m_], B, 1, torch.float32)                 # (m, 9, B B)
        out[s0:s0 + m_] = torch.bmm(x, t.reshape(m_, B * B, 1))[:, :, 0]
        del x, t
    return out


def refine_sites(wh: Whitened, tm: Templates, A0: torch.Tensor, ctf_p: torch.Tensor, dz: np.ndarray, yx: np.ndarray,
                 step: float, psi_step: float, levels: int = 2, chunk: int = 0, work: int | None = None,
                 dz0: np.ndarray | None = None) -> dict:
    """Local refinement at each site's best pixel: orientations about A0 (n, 3, 3) at half and quarter steps
    (3 x 3 out of plane x 3 in plane, at the site's current defocus), every defocus plane at the best orientation
    after the first level, and the pixel among the 3 x 3 around the site; sub-pixel position by a parabola through
    the final template's correlations. Returns per site the best correlation, orientation (n, 3, 3), defocus offset
    and sub-pixel (dy, dx) from the site. dz0: each site's starting defocus offset (the plane its search found it at;
    None: the central plane)."""
    dev = tm.vol.dev
    b = tm.b
    n = len(A0)
    # sites per chunk: the largest evaluation is 27 orientations x 1 plane or 1 x n_df planes per site
    J = max(27, len(dz))
    work = work or budget(dev)
    chunk = chunk or int(max(4, min(256, 0.3 * work // (J * tm.bytes_per(1)))))
    # the sites' patches (n, 9, b b) float32: kept for every evaluation while they fit a quarter of the budget, else
    # cut again per chunk of sites (the same values). Kept whatever their size, an exhaustive search's max_sites
    # (5,000) sites held 8.4 GB at a box of 216 px (2.9 GB at 128) at its very end, outside the budget
    img = wh.image.to(dev)
    yt = torch.as_tensor(np.asarray(yx), device=dev)
    X = _patches(img, yt, b, 1, torch.float32) if n * 9 * b * b * 4 <= 0.25 * work else None
    Cf = tm.ctf(ctf_p)                                                          # (n_df, b, bh)
    i0 = int(np.argmin(np.abs(dz)))
    ar = torch.arange(n, device=dev)
    A = A0.to(dev).float().clone()
    dfi = torch.full((n,), i0, dtype=torch.long, device=dev)
    if dz0 is not None and len(dz) > 1:
        dfi = torch.as_tensor(np.abs(np.asarray(dz0, np.float64)[:, None] - np.asarray(dz)[None]).argmin(1), device=dev)

    def evaluate(Ac, Cs):
        """Ac (n, J, 3, 3), Cs (n, D, b, bh) filters per site -> correlations (n, J, D, 9)."""
        J, D = Ac.shape[1], Cs.shape[1]
        out = []
        for s in range(0, n, chunk):
            a = Ac[s:s + chunk]
            m_ = len(a)
            P = tm.vol.project(a.reshape(-1, 3, 3)).reshape(m_, J, b, b // 2 + 1)
            t = torch.fft.irfft2(P[:, :, None] * Cs[s:s + chunk][:, None], s=(b, b), norm="forward")
            del P
            t -= t.mean((-2, -1), keepdim=True)
            t /= t.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            x = X[s:s + m_] if X is not None else _patches(img, yt[s:s + m_], b, 1, torch.float32)
            cc = torch.bmm(x, t.reshape(m_, J * D, b * b).transpose(1, 2))                # (m, 9, J D)
            del x, t
            out.append(cc.reshape(m_, 9, J, D).permute(0, 2, 3, 1))
        return torch.cat(out)

    def para(m_, c_, p_):
        d = m_ - 2 * c_ + p_
        return torch.where(d.abs() > 1e-9, 0.5 * (m_ - p_) / d, torch.zeros_like(d)).clamp(-0.5, 0.5)
    cc = evaluate(A[:, None], Cf[dfi][:, None])                                 # the starting point
    best, cc_best = cc[:, 0, 0, 4], cc[:, 0, 0]
    dfrac = torch.zeros_like(best)
    for lv in range(levels):
        st, ps = step / 2 ** (lv + 1), psi_step / 2 ** (lv + 1)
        D = (rotz(torch.tensor([-ps, 0.0, ps]))[:, None] @ local_rotations(st, 1)[None]).reshape(-1, 3, 3).to(dev)
        cand = D[None] @ A[:, None]                                             # perturbations in the image frame
        cc = evaluate(cand, Cf[dfi][:, None])[:, :, 0]                          # (n, J, 9)
        m_, j = cc[:, :, 4].max(1)
        up = m_ > best
        best = torch.where(up, m_, best)
        A = torch.where(up[:, None, None], cand[ar, j], A)
        cc_best = torch.where(up[:, None], cc[ar, j], cc_best)
        if lv == 0 and len(dz) > 1:                   # every defocus plane at the best orientation
            cc = evaluate(A[:, None], Cf[None].expand(n, -1, -1, -1))[:, 0]    # (n, n_df, 9)
            v = cc[:, :, 4]
            m_, di = v.max(1)
            up = m_ > best
            best = torch.where(up, m_, best)
            dfi = torch.where(up, di, dfi)
            cc_best = torch.where(up[:, None], cc[ar, di], cc_best)
            # between the planes: a parabola through the best plane and its neighbours
            lo, hi = (dfi - 1).clamp(min=0), (dfi + 1).clamp(max=len(dz) - 1)
            inner = (dfi > 0) & (dfi < len(dz) - 1)
            dfrac = torch.where(inner, para(v[ar, lo], v[ar, dfi], v[ar, hi]), torch.zeros_like(best))
    # the best of the 3 x 3 pixels, sub-pixel by parabolas
    g = cc_best.reshape(n, 3, 3)
    pk_v, pk_i = cc_best.max(1)
    best = torch.maximum(best, pk_v)
    oy, ox = pk_i // 3 - 1, pk_i % 3 - 1
    cen = g[:, 1, 1]
    sy = torch.where(oy == 0, para(g[:, 0, 1], cen, g[:, 2, 1]), oy.float())
    sx = torch.where(ox == 0, para(g[:, 1, 0], cen, g[:, 1, 2]), ox.float())
    dzt = torch.as_tensor(np.asarray(dz), device=dev, dtype=torch.float32)
    step_dz = float(np.diff(dz).mean()) if len(dz) > 1 else 0.0
    return dict(cc=best, A=A, dz=dzt[dfi] + dfrac * step_dz, dy=sy, dx=sx)
# ---------------------------------------------------------------------------------------------- baited check
def omit_weight_sym(b: int, apix: float, omit: tuple, sym: str, dev) -> torch.Tensor:
    """omit_weight at the sphere and every symmetry copy of its centre (the template must lack the region in
    every asymmetric unit, else the symmetric search sees it in the others)."""
    x, y, z, r = (float(v) for v in omit)
    w = torch.ones((b, b, b), device=dev)
    for S in symmetry_ops(sym):
        c = S.double() @ torch.tensor([x, y, z], dtype=torch.float64)
        w = w * omit_weight(b, apix, (float(c[0]), float(c[1]), float(c[2]), r), dev)
    return w
