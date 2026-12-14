# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Protein contrast (white or dark) of particle images from outside a project, decided from their CTF-restored
average: ImportParticles invert auto (importparticles._flip_sign) and the engine's polarity auto on files read
directly (Classifier2D._check_polarity). A project's own stacks are never guessed (Extract writes white protein).

Rule ("outer edge"): the images (each normalised by its own background) are averaged with their CTFs restored (Wiener,
floor WIENER_EPS x amplitude contrast^2 per image; phase-flipped input: |CTF|), low-passed to LOWPASS_A, and read as a
radial profile out to the background. White protein steps DOWN going outward across the particle's outer boundary
(to the background, or into the dark undershoot a restoration without its lowest frequencies leaves outside it);
dark protein steps up. The edge strength at radius r is -dp/dr x sqrt(r); the strongest edge of each sign is found
anywhere inside the background radius (no particle size needed), and the outer edge's sign must be EDGE_MARGIN x
the strongest edge of the other sign, in the whole sample and in each of SUBSETS random parts of it, else
undetermined (the caller asks for the contrast).

Why not the strongest ring (the earlier rule): the restored (or phase-flipped) average of a large particle
lacks its lowest frequencies, so its dark undershoot just outside the particle is the strongest ring. Case c01 (a 950 A
virus with a dense core, 1,572 A box): rings +5.8 inside / -9.0 outside -> read dark, negated, every map dark. The
disk-minus-annulus contrast tried next needs the true size: right at the given radius R on 10 sets, wrong at 1.5 R on 4.
Edge ratios (white / dark in the whole sample, weakest of 8 parts; size given) on 11 public sets, all white as stored:
c01 1.99 (1.91), 250 A capsid 1.74 (1.64), ribosomes 2.66 (2.40) and 5.69 (4.27), RNA-protein complex 3.08 (2.53),
nanodisc transporter 6.79 (5.33), D7 barrel 1.63 (1.51), GPCR in a micelle 2.41 (2.23), D2 enzyme 3.64 (2.93), ion
channel 9.23 (7.56), helical segments 6.47 (5.59); negated, the inverses; 44 / 44 decisions right
(scripts/import_contrast_eval.py). The same edge rule on the
phase-flipped average: D7 barrel 0.97 (wrong), c01 1.27; without the sqrt(r) weight the barrel 0.89 (wrong)."""
from __future__ import annotations

import numpy as np
import torch

EDGE_MARGIN = 1.3       # the outer edge must be this many times the strongest edge of the other sign (real sets 1.63
#                         - 9.2 in the whole sample, >= 1.51 in every part)
SUBSETS = 8             # ... in every one of these random parts of the sample too (parts of >= MIN_PART images)
MIN_PART = 10
WIENER_EPS = 0.1        # restoration floor per image, x max(amplitude contrast, 0.05)^2
LOWPASS_A = 30.0
MIN_SD = 3.0            # the average's strongest ring below this (background sd): no particle seen - undetermined


def parts(n: int, seed: int = 0) -> np.ndarray:
    """Which random part (0 .. k-1) each of n images is in; k = SUBSETS, fewer for small samples (0 parts: none)."""
    k = min(SUBSETS, n // MIN_PART)
    if k < 2:
        return np.full(n, -1)
    return np.random.default_rng(seed).permutation(n) % k


def restored(num: torch.Tensor, den: torch.Tensor, n: int, q0: float, box_a: float) -> torch.Tensor:
    """The CTF-restored, low-passed average image (b2 x b2, the particle at the centre) from sum(CTF x spectrum),
    sum(CTF^2) over n images (rfft half spectra, norm="forward")."""
    from .engine import freqs
    b2 = int(num.shape[-2])
    fy, fx = freqs(b2, num.device)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    avg = num / (den + WIENER_EPS * max(float(q0), 0.05) ** 2 * max(n, 1))
    return torch.fft.irfft2(avg * torch.exp(-0.5 * (kr / (box_a / LOWPASS_A)) ** 2), s=(b2, b2), norm="forward")


def radial(img: torch.Tensor, a2: float, bg_lo: float, bg_hi: float = float("inf"), rmax: float | None = None):
    """(radii (A, ring centres), profile in background sd, z image): the image about its background ring bg_lo -
    bg_hi (too few pixels: beyond 0.9 of the half box), sampled every a2 out to rmax (default bg_lo)."""
    img = img.detach().float().cpu()
    b2 = img.shape[-1]
    H = 0.5 * b2 * a2
    r2 = torch.arange(b2, dtype=torch.float32) - b2 // 2
    rr = torch.sqrt(r2[:, None] ** 2 + r2[None, :] ** 2) * a2
    bgm = (rr >= bg_lo) & (rr <= bg_hi)
    if int(bgm.sum()) < 10:
        bgm = rr >= 0.9 * H
    bg = img[bgm]
    z = (img - bg.mean()) / bg.std().clamp_min(1e-12)
    top = min(bg_lo, H) if rmax is None else rmax
    xs = np.arange(0.0, top, a2)
    p = [float(z[(rr >= x) & (rr < x + a2)].mean()) if bool(((rr >= x) & (rr < x + a2)).any()) else np.nan
         for x in xs]
    return xs + 0.5 * a2, np.asarray(p), z


MIN_POINTS = 4          # the profile needs this many radii inside the background radius, else undetermined
RATIO_CAP = 1e3         # ratios recorded / shown at most this (an edge of one sign alone: no opposite edge)


def edges(x: np.ndarray, p: np.ndarray, rmax: float) -> tuple[float, float, float, float]:
    """(white edge, its radius, dark edge, its radius): the largest -dp/dr x sqrt(r) (a step down going outward) and
    the largest +dp/dr x sqrt(r) at radii <= rmax; all 0 when fewer than MIN_POINTS radii are there."""
    ok = np.isfinite(p) & (x <= rmax)
    x, p = x[ok], p[ok]
    if len(x) < MIN_POINTS:
        return 0.0, 0.0, 0.0, 0.0
    g = -np.gradient(p, x) * np.sqrt(x)
    i, j = int(np.argmax(g)), int(np.argmin(g))
    return max(float(g[i]), 0.0), float(x[i]), max(float(-g[j]), 0.0), float(x[j])


def edge_ratio(w: float, d: float) -> float:
    """White / dark edge, capped at RATIO_CAP either way; NaN when neither edge is there (a profile too short or flat
    decides nothing - it once read 0 / 0 as dark)."""
    if not (w > 0 or d > 0):
        return float("nan")
    return float(min(max(w / max(d, 1e-12), 1.0 / RATIO_CAP), RATIO_CAP))


def decide(nums: list, dens: list, counts: list, q0: float, box_a: float, bg_lo: float,
           bg_hi: float = float("inf"), info: dict | None = None) -> bool | None:
    """True (protein dark), False (white) or None (undetermined) from per-part sums: nums[k] = sum(CTF x spectrum),
    dens[k] = sum(CTF^2), counts[k] = images, for k parts (one part: no subset check). info gets the numbers; a part
    without an edge (NaN) agrees with neither sign."""
    info = {} if info is None else info
    n = int(sum(counts))
    b2 = int(nums[0].shape[-2])
    a2 = box_a / b2
    H = 0.5 * box_a
    rmax = min(bg_lo, H)
    img = restored(sum(nums), sum(dens), n, q0, box_a)
    x, p, z = radial(img, a2, bg_lo, bg_hi)
    w, rw, d, rd = edges(x, p, rmax)
    sub = []
    if len(nums) > 1:
        for nu, de, c in zip(nums, dens, counts):
            xs, ps, _ = radial(restored(nu, de, int(c), q0, box_a), a2, bg_lo, bg_hi)
            ws, _, ds, _ = edges(xs, ps, rmax)
            sub.append(edge_ratio(ws, ds))
    fin = p[np.isfinite(p)]
    hi, lo = (float(fin.max()), float(fin.min())) if len(fin) else (0.0, 0.0)
    ratio = edge_ratio(w, d)
    fs = [s for s in sub if np.isfinite(s)]
    info.update(edge_white=round(w, 3), edge_white_a=round(rw, 1), edge_dark=round(d, 3), edge_dark_a=round(rd, 1),
                edge_ratio=round(ratio, 2) if np.isfinite(ratio) else None, profile_max=round(hi, 2),
                profile_min=round(lo, 2), subsets=len(sub), subsets_without_edge=len(sub) - len(fs),
                subset_ratio_min=(round(min(fs), 2) if fs else None) if sub else None,
                subset_ratio_max=(round(max(fs), 2) if fs else None) if sub else None)
    info["_profile"] = (x, p)
    info["_z"] = z
    if max(hi, -lo) < MIN_SD:
        info["reason"] = f"no particle in the average (strongest ring {max(hi, -lo):.1f} background sd, < {MIN_SD:g})"
        return None
    if not np.isfinite(ratio):
        info["reason"] = (f"the radial profile is too short or flat to show an edge (fewer than {MIN_POINTS} radii "
                          "inside the background, or no slope)")
        return None
    if ratio >= EDGE_MARGIN and all(s > 1.0 for s in sub):          # (NaN parts fail both tests)
        return False
    if ratio <= 1.0 / EDGE_MARGIN and all(s < 1.0 for s in sub):
        return True
    info["reason"] = (f"the outer edge is not clear: white / dark needs >= {EDGE_MARGIN:g} or <= {1 / EDGE_MARGIN:.2f} "
                      "in the whole sample, and the same side in every part of it")
    return None
