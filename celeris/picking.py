# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle picking and extraction on the GPU.

Blob picking: the micrograph is Fourier-binned to ~diameter/16 per pixel, phase-flipped with its CTF, inverted
if particles are dark (cryo), band-passed, and correlated with a soft disk of the particle diameter (normalised
cross-correlation over a window 1.4x the disk, so contrast alone does not score). Local maxima at least
min_dist apart are candidates; each carries features (score, local standard deviation, large-scale mean) used to
threshold and to reject contamination (carbon, ice). The candidates and their scores are kept, so a threshold can
change without picking again.

    cand = blob_candidates(mic, apix, diameter_a=160, ctf=fit, optics=optics)
    keep = select(cand)                       # automatic threshold + contamination filter
    imgs = extract(mic, apix, cand.xy_a[keep], box=suggest_box(160 * 1.5, apix))

Template picking: the same prepared micrograph correlated with templates - 2D class averages or projections of a
3D map (white protein, as the engine writes them) - each at n in-plane rotations, normalised over the template's
circular window; a position's score is the best template and rotation. Same peaks, features and thresholds as the
blob picker, plus the index of the best template.

    t, ta = templates_from_map(vol, vol_apix, n_dirs=40)          # or class averages (n, b, b) and their pixel size
    cand = template_candidates(mic, apix, 140, t, ta, ctf=fit, optics=optics)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from . import gpu
from .preprocess import _grid, _shift_phase, crop_half

NICE = sorted({2 ** a * 3 ** b * 5 ** c for a in range(1, 11) for b in range(3) for c in range(3)
               if 32 <= 2 ** a * 3 ** b * 5 ** c <= 1024})


def box_for(particle_a: float, defocus_a: float, res_a: float = 4.0, wavelength_a: float = 0.0197) -> float:
    """Box edge (A) that holds the particle and its CTF-delocalised signal up to res_a: a point of the particle
    spreads by lambda * defocus / d at resolution d, on both sides; at least 1.5 x the particle.
    T20S (150 A long, 1.7 um defocus, 4 A): 320 A."""
    return max(1.5 * particle_a, particle_a + 2 * wavelength_a * defocus_a / res_a)


def suggest_box(box_a: float, apix: float) -> int:
    """Smallest FFT-friendly even box (px) of at least box_a."""
    n = math.ceil(box_a / apix)
    return next((b for b in NICE if b >= n and b % 2 == 0), n + n % 2)        # (NICE ends at 1024: even n above)


def source_box(box: int, apix: float, out_apix: float | None) -> int:
    """Box (px, even) cut at pixel size apix that extract() Fourier-crops to box px at about out_apix."""
    f = (out_apix or apix) / apix
    return int(math.ceil(box * f / 2 - 1e-6)) * 2


def binned_apix(box: int, apix: float, out_apix: float | None) -> float:
    """The exact pixel size of extract()'s particles: source_box x apix / box (the requested out_apix rounded to an
    even source box; e.g. 2.0054 for 2.0 A/px from a 1.3 A/px micrograph at box 128)."""
    return source_box(box, apix, out_apix) * apix / box


def ctf_sign(ny: int, nx: int, apix: float, du: float, dv: float, ang_deg: float, optics, dev,
             phase_deg: float = 0.0) -> torch.Tensor:
    """sign(CTF) on an rfft2 grid (ny, nx//2+1), RELION convention (as engine.ctf_2d)."""
    return torch.sign(ctf_value(ny, nx, apix, du, dv, ang_deg, optics, dev, phase_deg))


def ctf_value(ny: int, nx: int, apix: float, du: float, dv: float, ang_deg: float, optics, dev,
              phase_deg: float = 0.0) -> torch.Tensor:
    """CTF on an rfft2 grid (ny, nx//2+1), RELION convention (as engine.ctf_2d), no envelope; phase_deg: a phase
    plate's shift (the micrograph's `phase_shift`, deg)."""
    ky, kx = _grid(ny, nx, apix, dev)
    s2 = ky * ky + kx * kx
    a = torch.atan2(ky.expand_as(s2), kx.expand_as(s2))
    df = 0.5 * (du + dv) + 0.5 * (du - dv) * torch.cos(2 * (a - math.radians(ang_deg)))
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    q0 = optics.q0
    chi = math.pi * lam * df * s2 - 0.5 * math.pi * cs * lam ** 3 * s2 * s2 + math.atan(q0 / math.sqrt(1 - q0 * q0)) + math.radians(phase_deg)
    return torch.sin(chi)


class WorkApix(float):
    """The pixel size of a Fourier-binned micrograph. Each axis rounds to even pixels on its own, so a non-square one
    has two: the float is y's, used for what is about the same either way (filters, radii, template sizes; apart by
    0.4 % at most on a K3 micrograph), .x is x's, for positions (xy_to_px, xy_to_a): with y's, picks at the far edge of
    5760 x 4092 were 21 A off at 200 A. Square: the same number."""

    def __new__(cls, y: float, x: float | None = None):
        self = super().__new__(cls, y)
        self.x = float(y) if x is None else float(x)
        return self


def xy_to_px(xy_a, wa) -> np.ndarray:
    """Positions (n, 2) x, y in A -> px of the binned image with pixel size wa (a WorkApix, or one float for both)."""
    xy = np.asarray(xy_a)
    return xy / np.array([getattr(wa, "x", wa), float(wa)], np.result_type(xy.dtype, np.float32))


def xy_to_a(xy_px, wa) -> np.ndarray:
    """Positions (n, 2) x, y in px of the binned image with pixel size wa -> A."""
    xy = np.asarray(xy_px)
    return xy * np.array([getattr(wa, "x", wa), float(wa)], np.result_type(xy.dtype, np.float32))


def prepare(mic: torch.Tensor, apix: float, diameter_a: float, ctf=None, optics=None, dark: bool = True,
            work_apix: float | None = None):
    """Binned, phase-flipped, band-passed micrograph with white particles: (image, its pixel size: a WorkApix)."""
    ny, nx = mic.shape
    wa = max(apix, work_apix or diameter_a / 16)
    my = min(int(round(ny * apix / wa / 2)) * 2, ny // 2 * 2)    # (never past an odd image: picknet.prepare)
    mx = min(int(round(nx * apix / wa / 2)) * 2, nx // 2 * 2)
    wa = WorkApix(apix * ny / my, apix * nx / mx)
    F = crop_half(torch.fft.rfft2(mic.float(), norm="forward"), my, mx)
    if ctf is not None and optics is not None:
        F = F * ctf_sign(my, mx, wa, ctf.defocus_u, ctf.defocus_v, ctf.angle, optics, mic.device,
                         getattr(ctf, "phase_shift", 0.0) or 0.0)
    ky, kx = _grid(my, mx, wa, mic.device)
    k2 = ky * ky + kx * kx
    hp = 1 - torch.exp(-k2 * (2 * diameter_a) ** 2)                 # remove gradients beyond ~2 diameters
    lp = torch.exp(-k2 * (diameter_a / 8) ** 2)                      # smooth below ~diameter/8
    F = F * hp * lp * (-1.0 if dark else 1.0)
    F[0, 0] = 0
    img = torch.fft.irfft2(F, s=(my, mx), norm="forward")
    return img / img.std().clamp_min(1e-9), wa


@dataclass
class Candidates:
    xy_a: np.ndarray            # (n, 2) position in A from the micrograph origin (x = column, y = row)
    score: np.ndarray           # normalised cross-correlation with the disk
    local_std: np.ndarray       # standard deviation in the window, relative to the micrograph median
    local_mean: np.ndarray      # mean over ~2 diameters, in micrograph standard deviations
    work: dict = field(default_factory=dict)   # the binned image and score map, for figures
    template: np.ndarray | None = None         # template picking: index of the best template
    default_threshold: float | None = None     # blob_auto_candidates: this micrograph's threshold from its null
    shape: str = ""                            # blob_auto_candidates: the shape it chose
    shape_counts: dict | None = None           # ... and every shape's number in the vote (shape_choice)
    size_a: np.ndarray | None = None           # log_candidates: the diameter (A) each candidate answered most at
    null: dict | None = None                   # blob_auto_candidates: tops of the noise copies, peaks above them
    null_score: np.ndarray | None = None       # blob_auto_candidates: peak scores of the phase-randomised copies (its
                                               # shape), pooled over null_copies of them
    null_copies: int = 1                       # ... how many copies null_score pools (counts per copy: / null_copies)
    raw: np.ndarray | None = None              # blob_auto_candidates: the plain correlation at each candidate (_raw_scores)
    null_raw: np.ndarray | None = None         # ... and at the copies' peaks
    noise_ok: np.ndarray | None = None         # blob_auto_candidates noise_floor: candidates above the copy's floor
    learned_ok: np.ndarray | None = None       # automatic blob learned_confirm: candidates below the automatic threshold
                                               # that the general learned picker picks too (confirmed), kept with it


def _conv(img_ft, ker, shape):
    """Circular convolution of an image (its rfft2) with a centred kernel of the same shape."""
    return torch.fft.irfft2(img_ft * torch.fft.rfft2(torch.fft.ifftshift(ker)), s=shape)


def blob_candidates(mic: torch.Tensor, apix: float, diameter_a: float, ctf=None, optics=None, dark: bool = True,
                    min_dist_frac: float = 0.5, keep_maps: bool = False) -> Candidates:
    img, wa = prepare(mic, apix, diameter_a, ctf, optics, dark)
    dev, (h, w) = img.device, img.shape
    yy = (torch.arange(h, device=dev) - h // 2).float()[:, None] * wa
    xx = (torch.arange(w, device=dev) - w // 2).float()[None, :] * wa
    rr = torch.sqrt(yy * yy + xx * xx)
    r = diameter_a / 2
    disk = torch.sigmoid((r - rr) / (0.08 * r))
    win = (rr <= 1.4 * r).float()
    nwin = float(win.sum())
    t = (disk - (disk * win).sum() / nwin) * win
    t = t / t.norm()
    Fi = torch.fft.rfft2(img)
    num = _conv(Fi, t, (h, w))
    mu = _conv(Fi, win, (h, w)) / nwin
    var = (_conv(torch.fft.rfft2(img * img), win, (h, w)) / nwin - mu * mu).clamp_min(1e-6)
    ncc = num / torch.sqrt(var * nwin)
    return _candidates(img, Fi, ncc, var, rr, wa, diameter_a, min_dist_frac, keep_maps)


BLOB_SHAPES = {"disk 1.0": ("disk", 1.0), "disk 0.8": ("disk", 0.8), "disk 0.6": ("disk", 0.6), "disk 0.4": ("disk", 0.4),
               "ring 0.75": ("ring", 0.75), "ring 0.5": ("ring", 0.5)}
BLOB_FDR = 0.75             # null-peak ratio of the automatic threshold (peaks of a phase-randomised copy per real peak
                            # above it): generous, 2D cleans up. Not a false-discovery rate: the copy keeps the
                            # particles' power (simulated, at 0.75: 0.05 - 0.89 of the picks false by noise colour,
                            # picks on 10 of 12 empty micrographs). At 0.5
                            # every lost particle was at the threshold (the region / local-std filters and
                            # the 0.5 x diameter suppression removed none); 0.75, chosen on the tuning sets (recall
                            # +.08 - .14), held out: bgal recall .31 -> .55 (precision .63 -> .61, 0.90 x the truth),
                            # ours .55 -> .64, HCN1 10081 .78 -> .83, 10345 .62 -> .69 (precision .47 -> .40);
                            # 1.0 or more kept 3 - 9 x the truth
BLOB_KEEP = 4.0             # the threshold is the lower of BLOB_FDR's and the best BLOB_KEEP x E peaks
                            # (excess_threshold). The ratio rule kept 0.85 - 1.4 x the truth; 2D classification removes
                            # extra junk, not missed particles (beta-gal tutorial 3,980 picks 3.16 A, 5,100 3.09 A).
                            # Odd-micrograph halves, recall / picks per truth, ratio 0.75 -> keep 4: tuning t20s .75 ->
                            # .89 (1.4 -> 2.2 x), 10017 .62 -> .80 (0.85 -> 1.4 x), 10005 .56 -> .66 (1.0 -> 1.6 x),
                            # ours .62 -> .78 (1.4 -> 2.7 x); good-class recall after Class2D K50 .57 -> .70 / .40
                            # -> .46 / .53 -> .63 (keep 3: .64 / .46 / .53; 5: .75 / .38 / .62, purity falling);
                            # held out bgal .55 -> .66 (0.90 -> 1.16 x), ours .64 -> .78, HCN1 10081 .83 -> .90
                            # (1.7 -> 4.1 x), 10345 .69 -> .81 (1.7 -> 3.6 x); good-class recall .47 -> .61 / .56 ->
                            # .71 / .75 -> .84, 10345 .58 -> .51 (lost: 3.5 x the truth; keep 3 .61). Numbers and
                            # downstream tables in docs/picking-benchmark.md. Keep 3 - 8 by the truth's
                            # class selection: precision as before at every keep, held-out recall .59 (ratio) / .64 / .67
                            # / .66 / .60 at 3 / 4 / 6 / 8. autoselect keeps every class on 10081 (map-model band .545 ->
                            # .433 at keep 4), so more than 4 needs a user's class choice.
                            # Empty micrographs (phase-randomised copies) as before (+0 - 10 %): E is rarely significant.
BLOB_EXCESS_Z = 3.0         # an excess counts where it is >= z x sqrt(R + N) (Poisson noise of the two counts)
# A micrograph with no candidate above the highest peak of BLOB_NOISE_COPIES phase-randomised copies of itself: its
# picks are not told from noise (white noise: 80 % of micrographs, the chance 1 - 1 / (copies + 1)) - a WARNING
# (Candidates.null, the Pick job's noise_picks.jsonl and summary), never a threshold. As a threshold (only peaks above
# the copies kept) it emptied our set E's empty holes with contaminated edges (5,433 -> 1,799 picks on 41; 3 of every
# peak above: 179) but removed real particles as often as junk: true picks lost bgal 0 / 358 of 2,845 (above 1 / 3),
# our held-out micrographs 478 / 1,134 of 10,713 (flagged micrographs with 5 - 118 curated particles), dev 207 / 506 of 3,616,
# 10017 0 / 705; the picks it removed were as often true as the ones it kept (ours 26 vs 28 %). Flagged by the
# warning (no peak above): our set E empty 25 of 41; our held-out micrographs 21 of 300 (median 9 curated particles), dev 7 of 100;
# bgal, T20S, 10005, 10017, 10081, 10345 none.
BLOB_NOISE_COPIES = 4
# BLOB_NULL_COPIES phase-randomised copies, their peaks pooled (counts per copy), make the null of the shape vote, both
# threshold rules and the noise floor; each micrograph draws its own (seed: pipeline.noise_seed of its name). One copy
# drawn with the same seed for every micrograph moved a job's picks by +-15 % with the draw (half range over 20 draws:
# beta-gal 24 micrographs 14.8 %, C-10005 14.4 %, C-10345c 7.8 %, ours 9.6 %; the beta-gal vote went to disk 0.6 in
# 5 of 20): the same phases gave every micrograph nearly the same copy, so its luck did not average out. Per-micrograph
# draws, half range at 1 / 2 / 4 / 8 copies: beta-gal 4.4 / 10.2 / 9.6 / 1.9 % (the vote 0.4 vs 0.6 is close: it flipped
# in 0 / 1 / 2 / 0 of 20 draws, 1 / 1 / 3 / 0 of 40 in a vote-only probe), C-10005 2.4 / 1.9 / 1.6 / 0.8, C-10345c 1.9 /
# 1.6 / 1.7 / 1.3, ours 3.8 / 3.9 / 2.2 / 2.4; dense sets (C-10017, C-10081) <= 0.9 % with any. F1 at d/2 (mean of
# 20 draws), one shared copy -> 8 per micrograph: C-10005 .567 -> .569, C-10345c .455 -> .463, ours .597 -> .608,
# C-10017 / C-10081 unchanged; beta-gal disk 0.4 draws .659 -> .653 (picks -4 %: one copy's noise lifted the excess E;
# all 20 draws .677 -> .653, the 5 shared draws voting disk 0.6 had .733). GPU time per micrograph (RTX PRO 6000, <= 4
# A/px): voting micrographs (6 shapes) 35 -> 117 ms (beta-gal), 97 -> 323 ms (C-10017); the rest 15 -> 24, 38 -> 65 ms
# (a job: +9 - 27 ms per micrograph, plus 0.6 - 1.8 s for the 8 voting micrographs).
# A vote by summed counts over the 8 micrographs instead of the majority flipped more (beta-gal 10 / 40 at 1 copy).
# Copies 0 - 3 are also the warning's (BLOB_NOISE_COPIES). scripts/blob_null_copies_eval.py.
BLOB_NULL_COPIES = 8
# Two floors under the automatic blob threshold (Pick settings noise_floor / min_score, settings version 4;
# scripts/pick_precision.py probe on the EMPIAR panel's 100 micrographs per entry, kept picks against the deposited
# particles within d/2). The score is a z over the score map's
# local statistics, so a weak peak of empty ice between particles scores like a particle; and where the copy holds few
# peaks (10028: 280 A ribosomes) the automatic rule kept every candidate (threshold ~0).
# - BLOB_NOISE_FLOOR: keep a candidate only when its plain correlation with the shape reaches this quantile of the
#   copy's peaks' (_raw_scores). Precision / recall 0 -> 0.3: 10345 .284 / .947 -> .291 / .947, 10025 .363 / .804 ->
#   .370 / .796, 10216 .528 / .921 -> .639 / .912, 10028 .329 / .996 -> .735 / .996, 10097 .335 / .963 -> .341 / .962,
#   10671 .118 / .901 -> .120 / .900, 10444 .096 / .994 -> .099 / .994. 0.35 / 0.4 cost 10025 1.5 / 2.7 points of
#   recall, 0.5 6.6 (its dense T20S fields: the copy keeps their power).
# - BLOB_MIN_SCORE: the automatic threshold is at least this z. Alone: 10028 .329 -> .782, 10216 .528 -> .619, others
#   +.000 - .006, recall -0.0 - -0.5 points; 2.0 cost 10025 3.3 points.
# Both chosen on the panel itself (no held-out set): the margin to a 2-point recall loss is the guard.
BLOB_NOISE_FLOOR = 0.3
BLOB_MIN_SCORE = 1.75


# Extreme artefacts in the prepared image (artefact_mask): a pixel at >= ARTEFACT_Z robust standard deviations, or a
# local rms over a quarter diameter >= ARTEFACT_RMS. Reference particles of six sets (EMPIAR-10204, C-10005, C-10017,
# C-10081, C-10345c, one of our data sets; <= 40 micrographs each) reach |z| 11.3 and local rms 6.1 at most (99.9 %: 10.4 /
# 5.3); the ~50 A ice crystals of the beta-gal tutorial micrographs |z| 41 - 55, 8 - 14 % of the band's power on 0.1 % of
# the area.
ARTEFACT_Z = 16.0
ARTEFACT_RMS = 8.0
ARTEFACT_GROW_Z = 3.0                   # ... grown over the pixels >= this connected to them


def artefact_mask(img: torch.Tensor, wa, diameter_a: float) -> torch.Tensor | None:
    """Pixels of a prepared image (prepare) that belong to an extreme artefact - an ice crystal, an ethane drop, a
    carbon edge -, in robust standard deviations of the image (median, 1.4826 MAD): pixels at |z| >= ARTEFACT_Z or
    with a local rms (over a disk of a quarter diameter) >= ARTEFACT_RMS, and the pixels at |z| >= ARTEFACT_GROW_Z
    connected to them (the whole artefact: one masked in part left its rest's edges against zeros), grown by one
    pixel. None when there is none (ARTEFACT_Z 0: off)."""
    if not ARTEFACT_Z or ARTEFACT_Z <= 0:
        return None
    dev, (h, w) = img.device, img.shape
    v = img.flatten()[:: max(1, img.numel() // 200000)]
    med = v.median()
    sd = ((v - med).abs().median() * 1.4826).clamp_min(1e-12)
    z = ((img - med) / sd).abs()
    yy = (torch.arange(h, device=dev) - h // 2).float()[:, None] * wa
    xx = (torch.arange(w, device=dev) - w // 2).float()[None, :] * getattr(wa, "x", wa)
    disk = (torch.sqrt(yy * yy + xx * xx) <= diameter_a / 4).float()
    # z clamped at 4 ARTEFACT_Z before squaring: one pixel there alone gives a local rms >= ARTEFACT_RMS over a disk of
    # <= 64 px (d/4 at d/16 px: 49), and an unclamped spot of 1e5 sd spread float32 FFT roundoff over the whole field
    zc = z.clamp_max(4 * ARTEFACT_Z)
    rms = (_conv(torch.fft.rfft2(zc * zc), disk / disk.sum(), (h, w)).clamp_min(0)).sqrt()
    seed = (z >= ARTEFACT_Z) | (rms >= ARTEFACT_RMS)
    if not bool(seed.any()):
        return None
    from scipy import ndimage
    grow = ((z >= ARTEFACT_GROW_Z) | seed).cpu().numpy()
    lab, _ = ndimage.label(grow)
    hit = np.unique(lab[seed.cpu().numpy()])
    m = torch.as_tensor(np.isin(lab, hit[hit > 0]), device=dev)
    return torch.nn.functional.max_pool2d(m.float()[None, None], 3, 1, 1)[0, 0] > 0


def blob_shape(kind_f, rr, r):
    """Blob template on a centred radius grid, zero mean over its window of 1.4 r; f is a fraction of the radius r."""
    kind, f = kind_f
    t = torch.sigmoid((f * r - rr) / (0.08 * r)) if kind == "disk" else torch.exp(-0.5 * ((rr - f * r) / (0.2 * r)) ** 2)
    win = (rr <= 1.4 * r).float()
    return (t - (t * win).sum() / win.sum()) * win


def fdr_threshold(score: np.ndarray, null: np.ndarray, alpha: float, copies: int = 1) -> tuple[float, int]:
    """Lowest score above which null peaks are at most alpha x the real ones, and how many real peaks that keeps.
    copies: null pools the peaks of that many noise copies (its counts per copy: / copies)."""
    o = np.sort(score)[::-1]
    if not len(o):
        return float("inf"), 0
    fp = (len(null) - np.searchsorted(np.sort(null), o)) / max(1, int(copies))
    ok = np.nonzero(fp <= alpha * np.arange(1, len(o) + 1))[0]
    return (float(o[ok[-1]]), int(ok[-1]) + 1) if len(ok) else (float("inf"), 0)


def excess_threshold(score: np.ndarray, null: np.ndarray, keep: float | None = None, z: float | None = None,
                     copies: int = 1) -> float:
    """Score of the best keep x E real peaks, E = the most by which the real peaks above a score outnumber the null's
    (max over t of R(t) - N(t), counted only where it is z x sqrt(R + N) above zero; a lower bound on the particles:
    the null keeps their power); inf when it nowhere is (an empty or a sparse micrograph: fdr_threshold decides).
    copies: null pools the peaks of that many noise copies (N per copy: / copies; the significance test as for one)."""
    keep = BLOB_KEEP if keep is None else keep
    z = BLOB_EXCESS_Z if z is None else z
    o = np.sort(score)[::-1]
    if not len(o) or keep <= 0:
        return float("inf")
    real = np.arange(1, len(o) + 1)
    ex = real - (len(null) - np.searchsorted(np.sort(null), o)) / max(1, int(copies))
    ex = ex[ex >= z * np.sqrt(2 * real - ex)]                       # R + N = 2R - (R - N)
    if not len(ex) or ex.max() <= 0:
        return float("inf")
    return float(o[min(len(o), max(1, round(keep * float(ex.max())))) - 1])


def _count_rule(xy, score, null, copies, diameter_a, alpha=0.25):
    """The vote before SHAPE_RULE "evidence": peaks a whole diameter apart above the score where the copies' peaks are
    alpha x the real ones."""
    k = score >= fdr_threshold(score, null, alpha, copies)[0]
    return int(dedup(xy[k], score[k], diameter_a).sum())


def shape_evidence(score: np.ndarray, null: np.ndarray, copies: int = 1) -> float:
    """How clearly a shape's peaks stand above the noise copies' on one micrograph: the largest, over score levels t,
    of (R(t) - N(t)) / sqrt(R(t) + N(t) + 1) - real peaks above t less the copies' per copy, over the Poisson spread
    of the two counts (excess_threshold's test statistic). 0: nowhere more real peaks than null ones."""
    o = np.sort(score)[::-1]
    if not len(o):
        return 0.0
    real = np.arange(1, len(o) + 1)
    n = (len(null) - np.searchsorted(np.sort(null), o)) / max(1, int(copies))
    return float(max(0.0, ((real - n) / np.sqrt(real + n + 1)).max()))


# How a Pick job's first micrographs choose its blob shape (pipeline.SHAPE_VOTES of them).
# "count" (before): each micrograph votes for the shape with the most peaks a diameter apart above its 25 % null ratio,
# the majority wins. "evidence": each micrograph gives every shape its shape_evidence, the sums choose.
# scripts/blob_shape_eval.py on 35 sets of deposited particles (EMPIAR entries, <= 40 micrographs each, every shape
# picked alone with the job's thresholds, floors and filters; scored on the micrographs that did not vote; recall of
# the deposited particles within d/4, d/2, median distance of the matched picks), loss against each set's best shape:
# count mean 0.026 (d/4) / 0.028 (d/2), worst 0.27, 5 sets above 0.05; evidence 0.009 / 0.008, worst 0.09, 2 sets.
# Changed sets (count -> evidence, recall d/4, d/2, distance): EMPIAR-10204 beta-galactosidase disk 0.4 -> disk 0.6,
# 0.551 -> 0.819, 0.617 -> 0.827, 24.5 -> 10.1 A (the small disk sits on the lobes of the particle: more peaks above the
# null, off centre, and fewer of them past the job's noise floor); 10184 ring 0.5 -> disk 0.6, 0.285 -> 0.454, 0.432 ->
# 0.691; 10387 disk 1.0 -> ring 0.5, 0.143 -> 0.284, 0.271 -> 0.470; 10590 ring 0.5 -> disk 0.4, 0.624 -> 0.665, 0.788
# -> 0.820; 10081 disk 0.4 -> disk 0.6, 0.951 -> 0.954, 0.979 -> 0.977, 16.4 -> 11.2 A; 10028 disk 0.8 -> ring 0.5, 0.996
# -> 0.992, 0.996 -> 0.997; 11057 ring 0.5 -> disk 0.8, 0.470 -> 0.470, 0.530 -> 0.503; the other 28 the same shape.
# Over 10 noise draws (scripts/blob_null_copies_eval.py --rule, 12 of the sets, 40 micrographs): beta-gal count disk 0.4
# in 10 of 10 (recall d/2 0.668, d/4 0.599, 23.7 A), evidence disk 0.6 in 9, disk 0.4 in 1 (mean 0.807, 0.790, 11.3 A:
# the two shapes' sums differ by 1.5 %, so the choice is close; the seeded draw of a Pick job gives disk 0.6); the count
# vote changed with the draw on 10081 (5 / 5), 10387 (2 / 4 / 4), 10590 (8 / 2), 11057 (8 / 1 / 1), the evidence sums on
# none of those (10 / 10 / 10 / 9); within one shape the recall's sd over draws is 0.000 - 0.005. The one set below its
# count result beyond that: 10028, d/4 0.995 -> 0.991 (d/2 0.995 -> 0.996, 24.8 -> 26.3 A, a 280 A particle).
# A micrograph of white noise alone: at most 1.6 over the shapes (BLOB_EXCESS_Z 3 is excess_threshold's bar); a floor
# of 2 or 3 under each micrograph's evidence changed no set's shape, 4 lost two weak sets (10669, 11051): no floor.
# Tried on the same dumps, worse than evidence sums: peaks a whole diameter apart (beta-gal back to disk 0.4), the
# excess over (R + N + 1)^p with p 0.6 - 1 (0.016 - 0.033; 0.4 as 0.5), the majority of per-micrograph evidence
# (beta-gal still disk 0.4: 0.015, worst 0.27), summed counts (0.022), the excess E alone (0.018 summed), counts above the noise floor (as
# count), the picks the job's threshold keeps (0.037 - 0.075), plain-correlation counts (0.025 - 0.036), peaks another
# shape confirms within d/8 or d/4 (0.020 - 0.037).
SHAPE_RULES = {"count": (_count_rule, "majority"),
               "evidence": (lambda xy, score, null, copies, d: round(shape_evidence(score, null, copies), 4), "sum")}
SHAPE_RULE = "evidence"


def shape_choice(per: dict, diameter_a: float, rule: str | None = None) -> tuple[str, dict]:
    """One micrograph's say in the shape: per = {shape: (xy_a, score, pooled null scores, copies)} of its candidates
    with each shape; (its own best shape - the first of equals -, every shape's number by SHAPE_RULES[rule])."""
    f = SHAPE_RULES[rule or SHAPE_RULE][0]
    counts = {name: f(xy, score, null, copies, diameter_a) for name, (xy, score, null, copies) in per.items()}
    return max(counts, key=counts.get), counts


def shape_vote(votes: dict, counts: dict, rule: str | None = None) -> dict:
    """votes with one more micrograph's shape_choice counts added: its numbers summed per shape (rule "evidence"), or
    one vote for its best shape ("count")."""
    out = dict(votes or {})
    if SHAPE_RULES[rule or SHAPE_RULE][1] == "sum":
        for name, v in counts.items():
            out[name] = round(float(out.get(name, 0)) + float(v), 4)
    elif counts:
        best = max(counts, key=counts.get)
        out[best] = out.get(best, 0) + 1
    return out


def shape_voted(micrographs: list, rule: str | None = None) -> str:
    """The shape a list of micrographs' shape_choice counts chooses."""
    votes = {}
    for counts in micrographs:
        votes = shape_vote(votes, counts, rule)
    return max(votes, key=votes.get)


def blob_auto_candidates(mic: torch.Tensor, apix: float, diameter_a: float, ctf=None, optics=None, dark: bool = True,
                         min_dist_frac: float = 0.5, keep_maps: bool = False, fdr: float = BLOB_FDR,
                         shapes: dict | None = None, keep: float | None = None,
                         noise_copies: int = BLOB_NOISE_COPIES, noise_floor: float = 0.0,
                         min_score: float = 0.0, null_copies: int | None = None, seed: int = 0,
                         artefacts: bool = True) -> Candidates:
    """Blob picking with no number to tune. Each shape's score is its correlation over the score map's own mean and
    standard deviation in ~6 diameters around (the local normalised cross-correlation divides by the image's variance
    in the window, so a particle lowers its own score: AP 0.13 -> 0.16 on 10017, 0.18 -> 0.26 on
    10005, 0.45 -> 0.48 on T20S with the same disk). The best shape differs by particle and by dataset (T20S ring 0.75
    AP 0.54, disk 0.6 0.06; 10017 disk 0.6 0.63, ring 0.75 0.01), so the micrograph itself chooses it: the shape
    whose peaks stand most clearly above a phase-randomised copy's (same power spectrum, no particles): shape_choice,
    SHAPE_RULE; a Pick job sums its first micrographs' numbers (.shape_counts, pipeline._vote_shape). Threshold: the lower of fdr null peaks per real one on that
    copy (fdr_threshold) and the best keep x as many peaks as the real ones outnumber the copy's by at most
    (excess_threshold; keep 0: fdr alone); numbers in docs/picking-benchmark.md. The copy is null_copies copies
    (BLOB_NULL_COPIES) with their peaks pooled and counted per copy, drawn from seed + k (k < null_copies; gpu.randn,
    the same on every device): a Pick job passes each micrograph its own seed (pipeline.noise_seed).
    .null = {tops, above}: the highest peak of each of noise_copies copies (0: none; the null's own copies where it
    has that many) and the candidates above them all; above 0 = picks not told from noise (BLOB_NOISE_COPIES: a
    warning, the threshold does not use it).
    noise_floor q > 0: .noise_ok = the candidates whose plain correlation with the shape (not over the score map's local
    statistics) reaches the q-quantile of the copy's peaks' (_raw_scores) - the local normalisation lifts peaks of empty
    ice to particle scores; min_score > 0: the automatic threshold is at least this (z units). Both 0: neither floor.
    An extreme artefact (artefact_mask: an ice crystal, a carbon edge) is set to the background in the image scored and
    in the one the copies take their spectrum from: the copies spread its power over the micrograph and raised both
    thresholds everywhere. artefacts False: no artefact mask (a denoised micrograph, pickon.py: its robust standard
    deviation is the little noise left, so particles reach artefact levels; not measured there)."""
    img, wa = prepare(mic, apix, diameter_a, ctf, optics, dark)
    dev, (h, w) = img.device, img.shape
    yy = (torch.arange(h, device=dev) - h // 2).float()[:, None] * wa
    xx = (torch.arange(w, device=dev) - w // 2).float()[None, :] * wa
    rr = torch.sqrt(yy * yy + xx * xx)
    r = diameter_a / 2
    Fo = torch.fft.rfft2(img)
    # an extreme artefact (an ice crystal, an ethane drop, a carbon edge: artefact_mask) set to the background (0) in
    # the image that is scored and whose spectrum makes the noise copies, so its power is neither spread over the whole
    # micrograph by the copies nor in the local statistics around it; the features (local std / mean) see it as it is
    mask = artefact_mask(img, wa, diameter_a) if artefacts else None
    amp = 1.0
    if mask is None:
        Fi = Fo
    else:
        Fi = torch.fft.rfft2(img * (~mask))
        amp = 1.0 / math.sqrt(max(0.05, 1.0 - float(mask.float().mean())))   # the copies' power per pixel as the rest's
    # (the noise drawn on the CPU, gpu.randn: a CUDA generator's numbers depend on the GPU model, and so did the picks)
    copies = max(1, int(BLOB_NULL_COPIES if null_copies is None else null_copies))
    def noise_copy(k):
        return amp * Fi.abs() * torch.exp(1j * torch.angle(torch.fft.rfft2(gpu.randn((h, w), (int(seed) + k) % 2 ** 32,
                                                                                      dev))))
    Fns = [noise_copy(k) for k in range(copies)]
    around = (rr <= 3 * diameter_a).float()
    Fb, nb = torch.fft.rfft2(torch.fft.ifftshift(around)), float(around.sum())
    win = (rr <= 1.4 * r).float()
    nwin = float(win.sum())
    mu = _conv(Fo, win, (h, w)) / nwin
    var = (_conv(torch.fft.rfft2(img * img), win, (h, w)) / nwin - mu * mu).clamp_min(1e-6)

    def z_of(F, tf):
        num = torch.fft.irfft2(F * tf, s=(h, w))
        m1 = torch.fft.irfft2(torch.fft.rfft2(num) * Fb, s=(h, w)) / nb
        m2 = torch.fft.irfft2(torch.fft.rfft2(num * num) * Fb, s=(h, w)) / nb
        # over the local deviation: a floor at its median or one global value makes the empty ice score lower but loses
        # on all four tuning sets (AP T20S .54 -> .53 / .47, 10017 .58 -> .58 / .54, 10005 .52 -> .04)
        return (num - m1) / (m2 - m1 * m1).clamp_min(1e-12).sqrt()

    def copy_peaks(F, tf):                           # (over the area the micrograph's own peaks are taken from: null
        return _candidates(img, F, z_of(F, tf).clamp_min(1e-6), var, rr, wa, diameter_a, min_dist_frac, False,
                           exclude=mask)             # peaks in a masked artefact counted false positives it cannot have)

    per, kept = {}, {}
    for name, sh in (shapes or BLOB_SHAPES).items():
        tf = torch.fft.rfft2(torch.fft.ifftshift(blob_shape(sh, rr, r)))
        z = z_of(Fi, tf)
        c = _candidates(img, Fo, z.clamp_min(1e-6), var, rr, wa, diameter_a, min_dist_frac, False, exclude=mask)
        cns = [copy_peaks(Fn, tf) for Fn in Fns]
        nu = np.concatenate([cn.score for cn in cns])                 # the copies' peaks pooled (BLOB_NULL_COPIES)
        per[name], kept[name] = (c.xy_a, c.score, nu, copies), (z, nu, cns, tf)
    name, counts = shape_choice(per, diameter_a)
    z, nu, cns, tf_best = kept[name]
    del kept
    c = _candidates(img, Fo, z.clamp_min(1e-6), var, rr, wa, diameter_a, min_dist_frac, keep_maps, exclude=mask)
    th = min(fdr_threshold(c.score, nu, fdr, copies)[0], excess_threshold(c.score, nu, keep, copies=copies))
    c.default_threshold = th if np.isfinite(th) else float(c.score.max()) + 1 if len(c.score) else 0.0
    if min_score > 0:
        c.default_threshold = max(c.default_threshold, float(min_score))
    c.shape, c.shape_counts = name, counts
    c.null_score, c.null_copies = nu, copies
    c.raw, c.null_raw = _raw_scores(Fi, Fns, tf_best, (h, w), wa, diameter_a, c.xy_a, [cn.xy_a for cn in cns])
    if noise_floor > 0:
        c.noise_ok = c.raw >= (float(np.quantile(c.null_raw, noise_floor)) if len(c.null_raw) else -np.inf)
    if noise_copies and len(c.score):                # the warning of BLOB_NOISE_COPIES (thresholds unchanged): copy k
        tops = []                                    # is the null's copy k where it pooled that many
        for k in range(noise_copies):
            sk = cns[k].score if k < copies else copy_peaks(noise_copy(k), tf_best).score
            tops.append(float(sk.max()) if len(sk) else -np.inf)
        c.null = dict(tops=[round(t, 4) for t in tops], above=int((c.score > max(tops)).sum()))
    return c


CONFIRM_R = 0.25            # x diameter: a learned pick this close confirms a blob candidate (learned_confirm)
CONFIRM_AGREE = 0.0         # > 0: only on a micrograph where the learned picker confirms at least this share of the
CONFIRM_MIN = 5             # picks the automatic threshold keeps (and at least this many are kept). 0:
#                             no such check - the rule taken through 2D classification (records/benchmarks/
#                             picking-crowded-threshold.md door5_4; the 0.4 check, door5_4g4, was measured offline only)


def confirmed(xy_a: np.ndarray, learned_xy: np.ndarray, diameter_a: float, r: float = CONFIRM_R) -> np.ndarray:
    """Which positions have one of the learned picker's picks (learned_xy, A) within r x diameter_a."""
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    lx = np.asarray(learned_xy, np.float64).reshape(-1, 2)
    if not len(xy) or not len(lx):
        return np.zeros(len(xy), bool)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(lx).query(xy, k=1)
    return d <= r * float(diameter_a)


def learned_ok(confirmed_: np.ndarray, score: np.ndarray, kept: np.ndarray, min_score: float = 0.0) -> np.ndarray:
    """The column learned_ok of the automatic blob's learned confirmation: the confirmed candidates scoring at least
    min_score (0: no floor). With CONFIRM_AGREE > 0 only on a micrograph where the learned picker confirms at least
    that share of the picks the automatic threshold keeps (kept; at least CONFIRM_MIN of them) - where it sees other
    particles than the blob picker it confirms nothing; CONFIRM_AGREE 0 (the default): no such check."""
    c, k = np.asarray(confirmed_, bool), np.asarray(kept, bool)
    if CONFIRM_AGREE > 0 and (k.sum() < CONFIRM_MIN or (c & k).sum() < CONFIRM_AGREE * k.sum()):
        return np.zeros(len(c), bool)
    return c & (np.asarray(score, np.float64) >= (float(min_score) if min_score and min_score > 0 else -np.inf))


def _raw_scores(Fi, Fns, tf, shape, wa, diameter_a, xy, xy_null):
    """The shape's plain correlation (not over its local statistics) at the peaks of the micrograph and of its
    phase-randomised copies (Fns, xy_null: one per copy; pooled), both in robust standard deviations of the
    micrograph's own correlation map (the copies have the same power spectrum): low where the local normalisation
    lifted a peak of empty ice."""
    h, w = shape
    num = torch.fft.irfft2(Fi * tf, s=(h, w))
    e = max(1, int(math.ceil(diameter_a / 2 / wa)))
    inner = num[e:h - e, e:w - e] if h > 2 * e + 4 and w > 2 * e + 4 else num
    v = inner.flatten()[:: max(1, inner.numel() // 200000)]
    med = v.median()
    sd = ((v - med).abs().median() * 1.4826).clamp_min(1e-12)

    def at(m, p):
        if not len(p):
            return np.zeros(0, np.float32)
        ix = torch.as_tensor(np.clip(np.round(p[:, 0] / getattr(wa, "x", wa)), 0, w - 1).astype(np.int64), device=m.device)
        iy = torch.as_tensor(np.clip(np.round(p[:, 1] / float(wa)), 0, h - 1).astype(np.int64), device=m.device)
        return ((m[iy, ix] - med) / sd).cpu().numpy().astype(np.float32)
    return at(num, xy), np.concatenate([at(torch.fft.irfft2(Fn * tf, s=(h, w)), p) for Fn, p in zip(Fns, xy_null)])


# LoG without a largest diameter: diameters from diameter_a to 1.25 x it. AP on the tuning sets (t20s / our D2 tuning micrographs / 10017 /
# 10005; scripts/picking/log_tune.py): 1.0-1.25 x .21 / .40 / .51 / .35 (mean .367), 1.0-1.5 .368, 0.9-1.25 .364,
# 0.8-1.2 .341, 1.0-1.0 .367; scales below the diameter fire on the particles' edges (0.6-1.0: .01 - .58)
LOG_RANGE = 1.25
LOG_STEP = 1.08             # LoG: ratio of neighbouring scales (sigma)
# default threshold (robust sd): kept / truth on the tuning sets 0.91 / 1.80 / 0.95 / 1.46 x at 2.0 (generous, as the
# automatic blob's; 2.5: 0.54 / 1.17 / 0.69 / 0.93 x). A phase-randomised copy (the automatic blob's null) does not
# work here: a linear filter's peaks on the copy are as tall as the particles' (our held-out D2 micrographs: thresholds at 50 % false
# peaks: z 4.6 - 14, 0.05 x truth kept)
LOG_THRESHOLD = 2.0


def log_candidates(mic: torch.Tensor, apix: float, diameter_a: float, diameter_max_a: float = 0.0, ctf=None, optics=None,
                   dark: bool = True, min_dist_frac: float = 0.5, keep_maps: bool = False) -> Candidates:
    """Laplacian-of-Gaussian picking, as RELION's autopick LoG: the binned, phase-flipped, band-passed micrograph (white
    particles) filtered with the scale-normalised LoG, -s^2 lap(G_s), at diameters from diameter_a to diameter_max_a
    (0: LOG_RANGE x diameter_a; a disk of diameter d answers most at s = d / (2 sqrt 2)), the best scale per pixel kept.
    Score = that response in robust standard deviations (median, 1.4826 MAD over the micrograph inside half the largest
    diameter from its edge): RELION's threshold and upper threshold are in the same units (it uses mean / sd). Peaks over
    position (the scales' maximum) min_dist_frac x diameter_a apart, with the blob picker's features; default_threshold
    LOG_THRESHOLD; .size_a = each candidate's best diameter. As RELION's, it picks noise on empty ice (white noise: peaks
    median z 2.1, max 5): the region filter and 2D classification take those out."""
    from .engine import gpu_free
    dmin = float(diameter_a)
    dmax = max(dmin, float(diameter_max_a) or LOG_RANGE * dmin)
    img, wa = prepare(mic, apix, dmax, ctf, optics, dark, work_apix=dmin / 16)
    dev, (h, w) = img.device, img.shape
    n = 1 if dmax <= dmin * 1.001 else max(2, int(math.ceil(math.log(dmax / dmin) / math.log(LOG_STEP))) + 1)
    diam = torch.as_tensor(np.geomspace(dmin, dmax, n), dtype=torch.float32, device=dev)
    sig = diam / (2 * math.sqrt(2))
    ky, kx = _grid(h, w, wa, dev)
    k2 = ky * ky + kx * kx
    Fi = torch.fft.rfft2(img)
    # scales in batches sized from free memory: per scale a kernel (real), its product with the image (complex) and
    # the filtered image (real), ~16 bytes per Fourier pixel; at most a quarter of what is free
    per = 16 * h * (w // 2 + 1) + 1
    chunk = int(max(1, min(n, gpu_free(dev) // 4 // per))) if gpu.is_gpu(dev) else n
    best = torch.full((h, w), -float("inf"), device=dev)
    arg = torch.zeros((h, w), dtype=torch.long, device=dev)
    for i in range(0, n, chunk):
        s2 = (sig[i:i + chunk] ** 2)[:, None, None]
        K = s2 * (4 * math.pi ** 2) * k2 * torch.exp(-2 * math.pi ** 2 * s2 * k2)    # -s^2 lap(G_s), Fourier
        R = torch.fft.irfft2(Fi[None] * K, s=(h, w))
        m, j = R.max(0)
        upd = m > best
        best, arg = torch.where(upd, m, best), torch.where(upd, j + i, arg)
        del K, R
    e = int(math.ceil(dmax / 2 / wa))
    inner = best[e:h - e, e:w - e] if h > 2 * e + 4 and w > 2 * e + 4 else best
    med = inner.median()
    mad = (inner - med).abs().median().clamp_min(1e-12) * 1.4826
    z = (best - med) / mad
    yy = (torch.arange(h, device=dev) - h // 2).float()[:, None] * wa
    xx = (torch.arange(w, device=dev) - w // 2).float()[None, :] * wa
    rr = torch.sqrt(yy * yy + xx * xx)
    win = (rr <= 0.7 * dmin).float()
    nwin = float(win.sum())
    mu = _conv(Fi, win, (h, w)) / nwin
    var = (_conv(torch.fft.rfft2(img * img), win, (h, w)) / nwin - mu * mu).clamp_min(1e-6)
    c = _candidates(img, Fi, z, var, rr, wa, dmin, min_dist_frac, keep_maps, extra=arg)
    c.size_a = diam.cpu().numpy()[c.template] if len(c.score) else np.zeros(0, np.float32)
    c.template = None
    c.default_threshold = LOG_THRESHOLD
    c.shape = "log"
    return c


def _candidates(img, Fi, ncc, var, rr, wa, diameter_a, min_dist_frac, keep_maps, extra=None,
                exclude=None, rescored=None) -> Candidates:
    """Peaks of a score map (sub-pixel, min_dist_frac x diameter apart) with their features. extra: a map whose value
    at each peak is returned as .template. exclude: pixels where no peak is taken (an artefact set to the background:
    its flat score would be a grid of peaks). rescored: a map of corrected scores: the candidates are found and spaced
    on ncc, where the correction's examples were measured, and returned with their corrected scores, best first (peaks of
    the corrected map itself lay beside the particles and displaced them: AP 0.48 against 0.69 on a crowded set)."""
    dev, (h, w) = img.device, img.shape
    r = diameter_a / 2
    big = (rr <= diameter_a).float()                                # ~2 diameters across
    mean_big = _conv(Fi, big, (h, w)) / float(big.sum())
    # minimum distance between picks (min_dist_frac x diameter, circular): local maxima over the square inscribed
    # in that circle, then greedy suppression by true distance, best score first (_spaced below)
    md = min_dist_frac * diameter_a
    k = 2 * max(1, int(md / wa / math.sqrt(2))) + 1
    # A square maximum is separable: two linear passes instead of k*k comparisons per pixel.
    pooled = torch.nn.functional.max_pool2d(ncc[None, None], (1, k), 1, (0, k // 2))
    pooled = torch.nn.functional.max_pool2d(pooled, (k, 1), 1, (k // 2, 0))[0, 0]
    peak = (ncc == pooled) & (ncc > 0)
    if exclude is not None:
        peak &= ~exclude
    e = max(1, int(math.ceil(r / wa)))
    peak[:e], peak[-e:], peak[:, :e], peak[:, -e:] = False, False, False, False
    yx = torch.nonzero(peak)
    sd = var.sqrt()
    s = ncc[yx[:, 0], yx[:, 1]]
    o = torch.argsort(s, descending=True)
    yx, s = yx[o], s[o]
    # sub-pixel position: parabola through the score map
    def para(m, c, p):
        d = m - 2 * c + p
        return torch.where(d.abs() > 1e-9, 0.5 * (m - p) / d, torch.zeros_like(d)).clamp(-0.5, 0.5)
    y, x = yx[:, 0], yx[:, 1]
    oy = para(ncc[y - 1, x], s, ncc[y + 1, x])
    ox = para(ncc[y, x - 1], s, ncc[y, x + 1])
    xy = torch.stack([(x.float() + ox) * getattr(wa, "x", wa), (y.float() + oy) * wa], 1)
    keep = torch.as_tensor(dedup(xy.cpu().numpy(), -np.arange(len(xy)), md), device=dev)   # xy is best first
    xy, y, x, s = xy[keep], y[keep], x[keep], s[keep]
    if rescored is not None:
        s = rescored[y, x]
        o = torch.argsort(s, descending=True, stable=True)
        xy, y, x, s = xy[o], y[o], x[o], s[o]
    inner = sd[e:-e, e:-e] if h > 2 * e and w > 2 * e else sd
    med = inner.median().clamp_min(1e-6)
    work = dict(image=img.cpu().numpy(), score=(ncc if rescored is None else rescored).cpu().numpy(),
                apix=wa) if keep_maps else {}
    return Candidates(xy.cpu().numpy(), s.cpu().numpy(), (sd[y, x] / med).cpu().numpy(),
                      mean_big[y, x].cpu().numpy(), work, None if extra is None else extra[y, x].cpu().numpy())


def window_features(img: torch.Tensor, wa, diameter_a: float, xy_a: np.ndarray,
                    window: float = 1.4) -> tuple[np.ndarray, np.ndarray]:
    """(local_std, local_mean) at positions xy_a (A) of a prepared image (prepare / picknet.prepare: its pixel wa), as
    _candidates computes them for its peaks: the standard deviation in a window of `window` radii (1.4: blob, LoG,
    DeepPick; 1.2: templates) over the median of the image's, and the mean over ~2 diameters. pick_on denoised
    (pickon.py) takes them from the raw micrograph: on a denoised one empty ice has little variance, and the
    contamination filters (max_std, max_mean) were set on raw."""
    dev, (h, w) = img.device, img.shape
    if not len(xy_a):
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    yy = (torch.arange(h, device=dev) - h // 2).float()[:, None] * wa
    xx = (torch.arange(w, device=dev) - w // 2).float()[None, :] * wa
    rr = torch.sqrt(yy * yy + xx * xx)
    r = diameter_a / 2
    Fi = torch.fft.rfft2(img)
    win = (rr <= window * r).float()
    nwin = float(win.sum())
    mu = _conv(Fi, win, (h, w)) / nwin
    sd = (_conv(torch.fft.rfft2(img * img), win, (h, w)) / nwin - mu * mu).clamp_min(1e-6).sqrt()
    big = (rr <= diameter_a).float()
    mean_big = _conv(Fi, big, (h, w)) / float(big.sum())
    e = max(1, int(math.ceil(r / wa)))
    inner = sd[e:-e, e:-e] if h > 2 * e and w > 2 * e else sd
    med = inner.median().clamp_min(1e-6)
    px = np.round(xy_to_px(np.asarray(xy_a, np.float64), wa)).astype(np.int64)
    x = torch.as_tensor(px[:, 0].clip(0, w - 1), device=dev)
    y = torch.as_tensor(px[:, 1].clip(0, h - 1), device=dev)
    return (sd[y, x] / med).cpu().numpy(), mean_big[y, x].cpu().numpy()


def _resample(imgs: torch.Tensor, apix: float, wa: float) -> torch.Tensor:
    """(n, b, b) Fourier-resampled from apix to about wa per pixel (even box)."""
    b = imgs.shape[-1]
    nb = max(8, int(round(b * apix / wa / 2)) * 2)
    F = torch.fft.rfft2(imgs.float(), norm="forward")
    if nb < b:
        F = crop_half(F, nb, nb)
    elif nb > b:
        G = torch.zeros(len(imgs), nb, nb // 2 + 1, dtype=F.dtype, device=F.device)
        h = b // 2
        p = h + (b % 2)                              # non-negative rows (an odd box: 0..h; even: 0..h-1, Nyquist with
        G[:, :p, :h + 1], G[:, -h:, :h + 1] = F[:, :p], F[:, -h:]     # the negative ones as before - an odd box's
        F = G                                                         # row h was left out, half a cosine there lost)
    return torch.fft.irfft2(F, s=(nb, nb), norm="forward")


def templates_from_map(vol, apix: float, n_dirs: int = 40, wa: float | None = None, dev=None) -> tuple[np.ndarray, float]:
    """Projections of a map (white protein) along n_dirs directions spread evenly over the sphere (a projection
    and its opposite are mirror images, which in-plane rotation does not produce): (n_dirs, b, b), pixel size.
    Binned to wa (if given) first: picking needs low resolution only. dev: "cpu" for the dashboard's previews."""
    from .abinitio import _rotate_volumes
    dev = gpu.default() if dev is None else dev
    v = torch.as_tensor(np.asarray(vol), dtype=torch.float32, device=dev)
    if wa and wa > apix * 1.2:                                       # Fourier-bin the volume
        b = v.shape[0]
        nb = int(round(b * apix / wa / 2)) * 2
        F = torch.fft.fftshift(torch.fft.fftn(v))
        c, h = b // 2, nb // 2
        v = torch.fft.ifftn(torch.fft.ifftshift(F[c - h:c + h, c - h:c + h, c - h:c + h])).real
        apix = apix * b / nb
    i = np.arange(n_dirs) + 0.5
    z = 1 - 2 * i / n_dirs
    ph = np.pi * (1 + 5 ** 0.5) * i
    d = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1)
    R = []
    for u in d:                                                      # rotation taking the direction u to z
        a = np.cross(u, [0, 0, 1.0])
        sa, ca = np.linalg.norm(a), u[2]
        if sa < 1e-8:
            R.append(np.eye(3) if ca > 0 else np.diag([1.0, -1, -1]))
            continue
        k = a / sa
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R.append(np.eye(3) + sa * K + (1 - ca) * K @ K)
    R = torch.tensor(np.array(R), dtype=torch.float32, device=dev)
    out = torch.cat([_rotate_volumes(v, R[j:j + 16]).sum(1) for j in range(0, len(R), 16)])   # sum over z
    return out.cpu().numpy(), apix


def _rotate2d(t: torch.Tensor, angles_deg: torch.Tensor) -> torch.Tensor:
    """(n, b, b) -> (n * len(angles), b, b): every template at every angle (bilinear), about pixel b // 2 (the template's
    centre; a rotation about the grid's own centre, (b - 1) / 2 px, moved it by up to 1 px in x and y)."""
    n, b, _ = t.shape
    a = torch.deg2rad(angles_deg.float().to(t.device))
    c, s = torch.cos(a), torch.sin(a)
    th = torch.zeros(len(a), 2, 3, device=t.device)
    th[:, 0, 0], th[:, 0, 1], th[:, 1, 0], th[:, 1, 1] = c, -s, s, c
    p0 = (b // 2 + 0.5) / b * 2 - 1                                 # pixel b // 2 in grid units
    th[:, 0, 2], th[:, 1, 2] = p0 * (1 - c + s), p0 * (1 - s - c)
    g = torch.nn.functional.affine_grid(th, (len(a), 1, b, b), align_corners=False)
    x = t[:, None].expand(n, len(a), b, b).reshape(n * len(a), 1, b, b)
    g = g[None].expand(n, *g.shape).reshape(n * len(a), b, b, 2)
    return torch.nn.functional.grid_sample(x, g, align_corners=False, padding_mode="zeros")[:, 0]


def template_candidates(mic: torch.Tensor, apix: float, diameter_a: float, templates, template_apix: float,
                        ctf=None, optics=None, dark: bool = True, min_dist_frac: float = 0.5,
                        angle_step: float = 0.0, keep_maps: bool = False, batch: int = 96, score_transform=None,
                        template_ctf: bool = False) -> Candidates:
    """Candidates scored by the best normalised cross-correlation with any template at any in-plane angle.
    templates: (n, b, b) white protein (2D class averages or map projections) at template_apix; angle_step 0: the
    arc of one working pixel at the particle's edge (~6 deg). template_ctf: the templates multiplied by |CTF| of the
    micrograph (which is phase-flipped), so they carry its CTF's amplitude as the particles do. score_transform: the
    corrected scores of the candidates, as a map (_candidates rescored; it may not change the map it is given)."""
    img, wa = prepare(mic, apix, diameter_a, ctf, optics, dark, work_apix=diameter_a / 20)
    cf = (ctf, optics) if template_ctf and ctf is not None and optics is not None else None
    ncc, var, rr, Fi, template = template_score_maps(img, wa, diameter_a, templates, template_apix, angle_step, batch,
                                                     ctf_filter=cf)
    new = score_transform(img, wa, ncc, var, rr, Fi) if score_transform is not None else None
    return _candidates(img, Fi, ncc, var, rr, wa, diameter_a, min_dist_frac, keep_maps, extra=template, rescored=new)


def template_score_maps(img: torch.Tensor, wa: float, diameter_a: float, templates, template_apix: float,
                        angle_step: float = 0.0, batch: int = 96, shared_stats=None, ctf_filter=None, at=None):
    """Match an already prepared image: score, variance, radius, image spectrum and winning template maps.

    Shared by template picking and the boxer so multiple banks use the same prepared image. A discriminative
    score can be applied before peak selection, allowing a particle beside a stronger rejected object to survive.
    at: (h, w) bool, the pixels whose score is wanted; the others are -inf (a few positions: much less work).
    """
    dev, (h, w) = img.device, img.shape
    t = _resample(torch.as_tensor(np.asarray(templates), dtype=torch.float32, device=dev), template_apix, wa)
    tb = t.shape[-1]
    # the micrograph's filters, so templates and image have the same spectrum shape
    ky, kx = _grid(tb, tb, wa, dev)
    k2 = ky * ky + kx * kx
    filt = (1 - torch.exp(-k2 * (2 * diameter_a) ** 2)) * torch.exp(-k2 * (diameter_a / 8) ** 2)
    t = torch.fft.irfft2(torch.fft.rfft2(t) * filt, s=(tb, tb))
    r = diameter_a / 2
    step = angle_step or float(np.clip(math.degrees(wa / r), 3.0, 15.0))
    t = _rotate2d(t, torch.arange(0, 360, step))
    if ctf_filter is not None:     # |CTF| of the micrograph (phase-flipped, amplitudes kept), applied after the rotations:
        c, o = ctf_filter          # an astigmatic CTF stays fixed in the micrograph's frame for every in-plane angle
        ac = ctf_value(tb, tb, float(wa), c.defocus_u, c.defocus_v, c.angle, o, dev,
                       getattr(c, "phase_shift", 0.0) or 0.0).abs()
        t = torch.fft.irfft2(torch.fft.rfft2(t) * ac, s=(tb, tb))
    # every template in the same circular window (radius 0.6 x diameter), zero mean and unit norm inside it
    yy = (torch.arange(tb, device=dev) - tb // 2).float()[:, None] * wa
    xx = (torch.arange(tb, device=dev) - tb // 2).float()[None, :] * wa
    rw = 0.6 * diameter_a
    # (a template box smaller than the window clips it: the image's mean / variance below are taken over the same
    # clipped support, symmetric about the centre - over the whole circle, divided by the clipped count, a constant
    # added to the image changed every score)
    m = (tb - 1 - tb // 2) * wa
    inside = lambda y, x: ((y * y + x * x) <= rw * rw) & (y.abs() <= m) & (x.abs() <= m)    # noqa: E731
    win_t = inside(yy, xx).float()
    nwin = float(win_t.sum())
    t = (t - (t * win_t).sum((1, 2), keepdim=True) / nwin) * win_t
    t = t / t.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None]
    if shared_stats is None:
        yy = (torch.arange(h, device=dev) - h // 2).float()[:, None] * wa
        xx = (torch.arange(w, device=dev) - w // 2).float()[None, :] * wa
        rr = torch.sqrt(yy * yy + xx * xx)
        win = inside(yy, xx).float()
        Fi = torch.fft.rfft2(img)
        mu = _conv(Fi, win, (h, w)) / nwin
        var = (_conv(torch.fft.rfft2(img * img), win, (h, w)) / nwin - mu * mu).clamp_min(1e-6)
    else:
        var, rr, Fi = shared_stats     # banks with the same box, pixel size and circular window
    best, arg = _template_match(img, t, batch) if at is None else _template_match_at(img, t, at)
    ncc = best / torch.sqrt(var * nwin)
    n_rot = len(torch.arange(0, 360, step))
    return ncc, var, rr, Fi, arg // n_rot


def _template_match_at(img: torch.Tensor, templates: torch.Tensor, at: torch.Tensor | None = None):
    """_template_match at the pixels `at` only, -inf elsewhere (None: at every pixel): their windows against the
    templates, one matrix product. Same values (circular at the micrograph's edges)."""
    (h, w), tb, dev = img.shape, templates.shape[-1], img.device
    best = img.new_full((h * w,), -float("inf"))
    arg = torch.zeros(h * w, dtype=torch.long, device=dev)
    iy, ix = torch.nonzero((templates != 0).any(0), as_tuple=True)   # (zero outside the circular window)
    px = torch.arange(h * w, device=dev) if at is None else torch.nonzero(at.reshape(-1)).flatten()
    if not len(iy):
        best[px] = 0.0
        return best.view(h, w), arg.view(h, w)
    c, e = tb // 2, tb - 1 - tb // 2                                 # the micrograph with its wrapped border
    pad = img[torch.arange(-c, h + e, device=dev) % h][:, torch.arange(-c, w + e, device=dev) % w]
    W, flat = pad.shape[1], pad.reshape(-1)
    # identical templates once, each answer the first one's number (a matrix product can score equal columns apart)
    U, inv = torch.unique(templates[:, iy, ix], dim=0, return_inverse=True)
    first = torch.full((len(U),), len(inv), dtype=torch.long, device=dev).scatter_reduce_(
        0, inv, torch.arange(len(inv), device=dev), "amin")
    T, off = U.T.contiguous(), iy * W + ix
    # windows at a time: what stays in a processor's cache; on a GPU 32 MiB
    chunk = max(1, (32 << 20) // (4 * max(T.shape))) if gpu.is_gpu(dev) else 2048
    for i in range(0, len(px), chunk):
        p = px[i:i + chunk]
        m, k = (flat[(p // w * W + p % w)[:, None] + off] @ T).max(1)
        best[p], arg[p] = m, first[k]
    return best.view(h, w), arg.view(h, w)


def _template_match(img: torch.Tensor, templates: torch.Tensor, batch: int = 96):
    """Best circular correlation and template index at every pixel: FFT tiles on a GPU, one matrix product on a
    processor (same values; 2 cores of a Threadripper 9955WX, four real sets: 1.8 - 2.9 times faster)."""
    return _template_match_fft(img, templates, batch) if gpu.is_gpu(img.device) else _template_match_at(img, templates)


def _template_match_fft(img: torch.Tensor, templates: torch.Tensor, batch: int = 96):
    """Best circular correlation and template index, using overlapping FFT tiles.

    Only the valid part of each tile is kept; the halo wraps at the micrograph's edges, matching the full-image
    FFT exactly. Compact template FFTs replace a full micrograph-sized buffer for every rotated template.
    Template/patch products are bounded independently of micrograph size and of the number of templates.
    """
    from .engine import gpu_free
    from scipy.fft import next_fast_len
    h, w = img.shape
    tb = templates.shape[-1]
    tile = next_fast_len(max(128, 2 * tb), real=True)
    step = tile - tb + 1
    ny, nx = (h + step - 1) // step, (w + step - 1) // step
    # Limit the working FFT products to 128 MiB (less when sharing a busy GPU).
    budget = min(128 << 20, gpu_free(img.device) // 4) if gpu.is_gpu(img.device) else 64 << 20
    per = 16 * tile * tile
    pairs = max(1, budget // per)
    chunk = max(1, min(int(batch), 64, len(templates), pairs))
    patches = max(1, min(8, pairs // chunk))
    best = img.new_full((ny * nx, step, step), -float("inf"))
    arg = torch.zeros((ny * nx, step, step), dtype=torch.long, device=img.device)
    iy = torch.arange(tile, device=img.device) - tb // 2
    ix = torch.arange(tile, device=img.device) - tb // 2
    # Each image tile is transformed once. The spectra scale with image area, rather than area * templates.
    spectra = []
    for j in range(0, ny * nx, patches):
        ids = torch.arange(j, min(j + patches, ny * nx), device=img.device)
        yy = (ids[:, None] // nx * step + iy) % h
        xx = (ids[:, None] % nx * step + ix) % w
        spectra.append(torch.fft.rfft2(gpu.gather_patches(img, yy[:, :, None], xx[:, None, :])))
    for i in range(0, len(templates), chunk):
        ft = torch.fft.rfft2(templates[i:i + chunk], s=(tile, tile)).conj()
        for j, fi in zip(range(0, ny * nx, patches), spectra):
            cc = torch.fft.irfft2(ft[:, None] * fi[None], s=(tile, tile))
            m, k = cc[..., :step, :step].max(0)
            old = best[j:j + len(fi)]
            upd = m > old
            old.copy_(torch.where(upd, m, old))
            old_arg = arg[j:j + len(fi)]
            old_arg.copy_(torch.where(upd, k + i, old_arg))
            del cc
    def untile(a):
        return a.reshape(ny, nx, step, step).permute(0, 2, 1, 3).reshape(ny * step, nx * step)[:h, :w]
    return untile(best), untile(arg)


DEDUP_PAIRS = 4                  # dedup: up to this many pairs within the distance per point, all pairs are queried at once


def dedup(xy: np.ndarray, score: np.ndarray, dist: float) -> np.ndarray:
    """Mask of points kept: greedy, best score first, none closer than dist to a kept one."""
    from scipy.spatial import cKDTree
    keep = np.ones(len(xy), bool)
    if len(xy) < 2 or dist <= 0:
        return keep
    tree = cKDTree(xy)
    order = np.argsort(-np.asarray(score), kind="stable")
    # peaks of a score map are local maxima: few pairs within dist, often none. Then every pair in one query and the
    # greedy pass over the points that have a neighbour - the same mask as a tree query per kept point, which was most
    # of a blob picking's host time (25 calls a micrograph). Crowded points (more than DEDUP_PAIRS pairs a point) keep
    # the query per kept point: its cost goes with the points kept, not with the pairs
    if tree.count_neighbors(tree, dist) - len(xy) <= 2 * DEDUP_PAIRS * len(xy):
        pairs = tree.query_pairs(dist, output_type="ndarray")
        if not len(pairs):
            return keep
        near: dict = {}
        for a, b in pairs.tolist():
            near.setdefault(a, []).append(b)
            near.setdefault(b, []).append(a)
        for i in order[np.isin(order, np.fromiter(near, np.int64, len(near)))].tolist():
            if keep[i]:
                keep[near[i]] = False
        return keep
    for i in order:
        if keep[i]:
            for j in tree.query_ball_point(xy[i], dist):
                if j != i:
                    keep[j] = False
    return keep


def valid_bounds(img: torch.Tensor, frac: float = 0.2) -> tuple[int, int, int, int]:
    """The micrograph without its padded border: (x0, x1, y0, y1), px, half-open. Columns / rows at the edges that
    barely differ from their neighbour (mean |difference| < frac x the median) are padding - micrographs aligned
    elsewhere often fill the shifted-out edge by repeating the last row / column (CryoPPP EMPIAR-10017: 68-107 px on
    every side, picked as stripes that 2D classified into stripe classes)."""
    x = img.float()
    dc = (x[:, 1:] - x[:, :-1]).abs().mean(0)
    dr = (x[1:] - x[:-1]).abs().mean(1)

    def run(d):
        bad = (d < frac * d.median()).cpu().numpy()
        a = int(np.argmin(bad)) if not bad.all() else len(bad)
        b = int(np.argmin(bad[::-1])) if not bad.all() else len(bad)
        return a, b
    (ca, cb), (ra, rb) = run(dc), run(dr)
    nx, ny = x.shape[1], x.shape[0]
    return ca, nx - cb, ra, ny - rb


def auto_threshold(score: np.ndarray) -> float:
    """Generous score threshold: the mode of the candidate scores (smoothed histogram). Below it the candidates
    are mostly noise maxima; above it particles take over, mixed with some background that 2D classification
    removes. EMPIAR-10025 (dense T20S, 120 A blob): ~14k picks on 19 micrographs, 80 % of the 10k particles of
    cryoSPARC's refined set (whose own blob/template picks were cleaned by 2D)."""
    if len(score) < 20:
        return float(np.min(score)) if len(score) else 0.0
    h, e = np.histogram(score, bins=40)
    h = np.convolve(h, np.ones(3) / 3, mode="same")
    i = int(np.argmax(h))
    return float(0.5 * (e[i] + e[i + 1]))


def select(c: Candidates, threshold: float | None = None, max_std: float = 2.0, max_mean: float = 3.0,
           upper: float | None = None, learned: bool | None = None):
    """Indices of candidates kept: threshold <= score <= upper (None: no upper limit), and not in high-variance (carbon
    edge, ice crystal) or extreme-mean (thick ice, carbon) regions. threshold None: the candidates' own automatic one
    (default_threshold: blob_auto_candidates' null threshold, log_candidates' LOG_THRESHOLD) with the automatic blob
    noise floor (noise_ok), else the histogram's mode (auto_threshold) - as the Pick job, which passes its thresholds.
    learned (None: when threshold is None): the candidates the learned picker confirmed (learned_ok) are kept below
    the threshold too - a caller passing the automatic threshold itself says True."""
    own = threshold is None and c.default_threshold is not None
    th = (c.default_threshold if own else auto_threshold(c.score)) if threshold is None else threshold
    # (at float64, as pickthreshold.keep_for re-flags the stored float32 scores: a float32 array against a Python
    # float compares at float32 - 10.0 >= 10.0000001 - and the first keep and every re-flag after it disagreed)
    sc = np.asarray(c.score, np.float32).astype(np.float64)
    above = sc >= float(th)
    if (threshold is None if learned is None else learned) and c.learned_ok is not None:
        above |= np.asarray(c.learned_ok, bool)              # confirmed by the learned picker (learned_confirm)
    ok = above & (c.local_std <= max_std) & (np.abs(c.local_mean) <= max_mean)
    if threshold is None and c.noise_ok is not None:
        ok &= np.asarray(c.noise_ok, bool)
    if upper is not None and upper > 0:
        ok &= sc <= float(upper)
    return np.flatnonzero(ok)


from .particleimage import ICE_BG_MIN, ice_at        # noqa: E402,F401 - (names kept for their users)


def extract(mic: torch.Tensor, apix: float, xy_a: np.ndarray, box: int, out_apix: float | None = None,
            dark: bool = True, diameter_a: float | None = None, ice=None, refocus=None,
            src_box: int | None = None) -> np.ndarray:
    """Particles (n, b, b) float32 cut at the (sub-pixel) positions, white protein, normalised to zero mean and
    unit standard deviation over the background (outside 0.55 diameter, or outside 0.8 of the box radius).
    out_apix > apix: Fourier-binned to about that pixel size (box is then in output pixels; the exact pixel size is
    binned_apix(box, apix, out_apix)). ice = (P(ice) map (h, w), (height_a, width_a) it covers): the background
    statistics from the ring's ice pixels only (P >= 0.5) where they are at least ICE_BG_MIN of the ring (Extract
    junk_mask "on"). refocus = (window, rows (n, 6) CTF rows, optics): EXPERIMENTAL CTF refocusing (engine
    refocus_images) - each particle is cut in a window of `window` x the box, normalised there,
    multiplied by its plain CTF and only the centre box kept (not windowed, not whitened: the loader does both), so
    the box holds the signal the CTF spread up to (window - 1) / 2 boxes beyond it. src_box: the window (micrograph
    px, even, >= box) cut and Fourier-cropped to box, instead of the one source_box derives from out_apix (an Extract
    job's src_box: the pixel size is then src_box x apix / box)."""
    from . import particleimage as pim
    if int(box) % 2:                       # (an even source window cropped to an odd box puts the centre between
        raise ValueError(f"box {box} px: extraction cuts even boxes only "      # pixels: half a pixel off)
                         "(an odd box would move the particle centre by half a pixel)")
    dev = mic.device
    bi = source_box(box, apix, out_apix)                                  # box at the micrograph pixel size
    if src_box is not None:
        if int(src_box) % 2 or int(src_box) < int(box):
            raise ValueError(f"src_box {src_box} px: an even window of at least the box ({box} px)")
        bi = int(src_box)
    out_apix = bi * apix / box                                              # exact pixel size of the result
    box_keep = box
    if refocus is not None:                # the same pixel size: window x both the box and its source box
        win, rf_rows, rf_opt = refocus
        box, bi = int(win) * box, int(win) * bi
        rf_rows = pim.refocus_rows(rf_rows, dev)
    out = np.empty((len(xy_a), box_keep, box_keep), np.float32)    # (host memory, chunk by chunk: all the particles
    bg = pim.background_ring(box, out_apix or apix, diameter_a, dev)
    for sl, p in pim.cut_windows(mic, apix, xy_a, bi, box, dark):
        p = pim.normalise(p, bg, None if ice is None else pim.ice_at(ice, np.asarray(xy_a)[sl], box, out_apix))
        if refocus is not None:
            p = pim.refocus_cut(p, rf_rows[sl], rf_opt, out_apix, box_keep)
        out[sl] = p.float().cpu().numpy()                           # on the device were 8.4 GB for 8,000 of 512 px)
    return out


def match(xy_a: np.ndarray, ref_a: np.ndarray, radius_a: float):
    """Greedy one-to-one matching of picks to reference positions within radius: (matched pick mask,
    matched reference mask)."""
    from scipy.spatial import cKDTree
    mp, mr = np.zeros(len(xy_a), bool), np.zeros(len(ref_a), bool)
    if not len(xy_a) or not len(ref_a):
        return mp, mr
    d, j = cKDTree(ref_a).query(xy_a, k=1, distance_upper_bound=radius_a)
    for i in np.argsort(d):
        if np.isfinite(d[i]) and not mr[j[i]]:
            mp[i], mr[j[i]] = True, True
    return mp, mr
