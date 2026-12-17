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

from collections.abc import Callable, Sequence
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
from .tomo_io import read_tilt_image, rot, series_left_out, tilt_matrices
from .tomo_reconstruct import bin_image, taper
from . import modparts

modparts.include(__name__, (                    # the parts' code runs here, in this module's namespace
    "tomo_align_images", "tomo_align_coarse", "tomo_align_solve", "tomo_align_track", "tomo_align_reproject",
    "tomo_align_checks"))
# (the parts' names, in this namespace already: stated for readers and linters)
from .tomo_align_images import (
    prepare, bandpass, _sample, stretch_matrix, _peak2d, peak2d_quad, WIDE_SEARCH, _wide_offset, _patches, _disk,
    match, seed_landmarks, soft_window)
from .tomo_align_coarse import (
    COARSE_K, COARSE_MIN_Z, COARSE_WEAK_Z, COARSE_MIN_OVERLAP, COARSE_TOL_A, COARSE_TOL_FRAC, DARK_FRAC, dark_mask,
    prepare_masked, masked_ncc, _pair_link, coarse_shifts, _coarse_note)
from .tomo_align_solve import (
    _search_axis, Solution, _sum_at, solve_linear, regauge, _drot, refine_tilt_angles, MIN_TILT_OBS, _robust_sigma, bundle_adjust,
    _thin_tilts, _drop_sparse, adjustment_quality, fill_missing_tilts, halves_check, HALVES_WARN_A, WARP_SIGMA_A,
    WARP_GAIN, WARP_HOLDOUT, WARP_MEAN_LAM, solve_warp, _warp_weights, _fit_points, local_warp, gauge_difference)
from .tomo_align_track import (
    track, MIN_CONTOUR, BACK_TOL_PX, RESEED_BELOW, MAX_MISSES, SEED_MAX_Z, corner_score, seed_cells, _grid_cell,
    track_contours, remeasure)
from .tomo_align_reproject import (
    backproject_one, reproject, slab_of, slab_of_variance, projection_match, REPROJ_APIX, REPROJ_PATCH,
    REPROJ_SEARCH, refine_by_reprojection)
from .tomo_align_checks import (
    aligned_view, JUMP_APIX, JUMP_LOWPASS_A, JUMP_HIGHPASS_A, MIN_TILTS, JUMP_WARN_A, tilt_jumps,
    AXIS_CONSENSUS_MIN, AXIS_CONSENSUS_DEG, AXIS_CONSENSUS_RANGE, axis_consensus, REF_NEAR, REJECT_ROUNDS,
    field_coverage, reject_candidates, JUMP_WHY)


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
                                        # chosen, 30.8 -> 23.1 A, band FSC 60-20 A 0.202 -> 0.501 (IMOD 22.3 A / 0.551
                                        # in that run; the 0.4.4 chain, 964 particles: 23.11 A for every alignment,
                                        # band FSC 0.493 vs IMOD 0.551 / 0.529 rigid,
                                        # records/data/tilt-alignment-progressive-vs-imod-044.json);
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
    axis_common_line: bool = True       # without gold (with fit_psi): the tilt-axis angle the landmarks gave is checked
                                        # against the common line of the aligned images (tomo_quality.
                                        # axis_by_common_line, +-4 deg); a peak at least AXIS_CL_ADOPT_DEG away on which
                                        # the field's two halves agree is adopted when the patches aligned at it put the
                                        # peak there again, and every engine starts from it. Landmarks on few short patch
                                        # tracks put the axis 0.5 - 1.5 deg off (EMPIAR-11969 one crowded series 83.24
                                        # against 84.65 - 84.73: tomogram against the deposited one cc 0.20, at 84.4
                                        # 0.64, AreTomo2's 0.63; a simulated 2500 A slab without gold: 0.69 deg off,
                                        # 17 - 20 A median from the true projections, 7.9 A at the common line's axis)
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
    exclude: tuple[str, ...] = ()       # tilts left out, as "TS_01:39" (series:ZValue) or a ZValue for every series
    max_tilt_deg: float = 0.0           # tilts beyond this angle left out (0: none)
    exclude_series: tuple[str, ...] = () # whole tilt series left out, by name or pattern (TS_046, NAV_*): shown and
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


GOLD_WIDE = True                         # beads: tilts left with fewer than MIN_TILT_OBS bead observations are tracked
                                         # again within twice search_a (truth series at 1.8 kA, 9 beads in view: -57 /
                                         # -60 deg kept 0 - 1 bead, the bundle drifted, 15.3 A rms against truth; 2.1 A
                                         # tracked within 320 A, every tilt with 4 - 6 beads)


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
                      slopes: np.ndarray | None = None, hand: float = -1.0, *, _landmark_cache=None) -> AlignResult:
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
    cache_args = {} if _landmark_cache is None else {"cache": _landmark_cache}
    if s.fiducial_nm > 0 and s.find_beads and coarse is None:
        # the same check as the engines' (tomo_engines.beads_on_series: the tilts nearest 0 deg, a blank or noisy one
        # neither hides beads nor makes them); the evidence of the first tilt it looked at is kept for the messages
        from .tomo_engines import beads_on_series
        bs = beads_on_series(images, apix_img, tilt_deg, s, dev)
        beads = dict({k: v for k, v in bs["tilts"][0].items() if k != "hit"}, tilts=bs["tilts"])
        if not bs["found"]:
            if log:
                log(f"[tomo align] no gold beads of {s.fiducial_nm:g} nm on the tilts nearest 0 deg "
                    f"({sum(x['hit'] for x in bs['tilts'])} of {len(bs['tilts'])} looked at show them; nearest: "
                    f"{beads['n_strong']} dark blobs stand out, their shapes agree {beads['ncc']:.2f}; gold: "
                    f">= {BEAD_MIN}, >= {BEAD_NCC}): aligned without fiducials ({s.patch_method})")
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
                r = _align_by_landmarks(images, apix_img, tilt_deg, psi0, s, dev, t0, log, angle_sigma_deg, coarse, **cache_args)
            except ValueError as e0:               # low-contrast series: weaker matches, still checked both ways
                if not (0 < s.min_ncc_retry < s.min_ncc):
                    raise
                if log:
                    log(f"[tomo align] patches: {str(e0).split('. ')[0]}; tracked again with matches down to ncc "
                        f"{s.min_ncc_retry:g}")
                r = _align_by_landmarks(images, apix_img, tilt_deg, psi0, replace(s, min_ncc=s.min_ncc_retry), dev,
                                        time.time(), log, angle_sigma_deg, coarse, **cache_args)
                r.info["min_ncc"] = s.min_ncc_retry
        except ValueError as e:                    # too few patches followed: each tilt against the others' reprojection
            if log:
                log(f"[tomo align] patches: {e}; aligned by projection matching instead")
            r = _align_by_projection(images, apix_img, tilt_deg, psi0, s, dev, time.time(), log)
            cc = float(np.mean(r.info["held_out_cc"]))
            if cc < 2 * MIN_HELD_OUT_CC:             # nothing in the images to align by: the tracking's error stands
                raise ValueError(f"{e} Projection matching instead: held-out correlation {cc:.3f}.") from None
            method, r.info["fallback"] = "projection", str(e).split(". ")[0]
    elif beads is not None and beads.get("used"):
        try:
            r = _align_by_landmarks(images, apix_img, tilt_deg, psi0, s, dev, t0, log, angle_sigma_deg, coarse)
        except ValueError as e:                    # gold seen near 0 deg but not followed (the tracker seeds on the
            if log:                                # tilt nearest 0 deg: a blank one has no beads): as without gold
                log(f"[tomo align] fiducials: {str(e).split('. ')[0]}; aligned without fiducials ({s.patch_method})")
            beads["used"], beads["tracking_failed"] = False, str(e)[:200]
            r = align_tilt_series(images, apix_img, tilt_deg, psi0, replace(s, fiducial_nm=0.0, axis_search=False),
                                  device, log, angle_sigma_deg, coarse, slopes, hand)
            method = r.info.get("method", method)
    else:
        r = _align_by_landmarks(images, apix_img, tilt_deg, psi0, s, dev, t0, log, angle_sigma_deg, coarse, **cache_args)
    r.info.update(axis=axis, beads=beads, method=method)
    return r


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
    sol2 = bundle_adjust(obs2[:, :4], tilt_deg, sol.psi, M, ref, 1.0, s.fit_psi, angle_sigma_deg=angle_sigma_deg,
                         psi_bounds=sol.psi_bounds, guide=sol.shifts)
    if log:
        log(f"[tomo align] {len(bead_ids)} beads measured again against their mean image: {len(new)} observations, "
            f"residual mean {np.nanmean(sol2.resid[sol2.used]):.2f} Å")
    return obs2, sol2


def _landmark_inputs(
    images: Sequence[np.ndarray | Callable], apix_img: float, tilt_deg: np.ndarray, psi0: float, apix: float,
    dev: torch.device | str, coarse: np.ndarray | None, cache: dict | None,
) -> tuple:
    """Share only within one series. Both trackers start from the same masked images and shifts."""
    key = (psi0, apix)
    if cache is not None and coarse is None and key in cache:
        return cache[key]
    ims, dark = [], []
    shape_img = None
    for im in images:
        im = im() if callable(im) else im
        shape_img = shape_img or tuple(int(x) for x in np.shape(im))
        x, m = prepare_masked(im, apix_img, apix, dev)
        ims.append(x)
        dark.append(m)
    cinfo = {}
    if coarse is None:
        coarse_in = [bandpass(x, apix, 500.0, 1.5 * apix) for x in ims]
        coarse = coarse_shifts(coarse_in, tilt_deg, psi0, apix, masks=dark, info=cinfo)
        if cache is not None:
            cache.clear()
            cache[key] = ims, shape_img, coarse, cinfo
    return ims, shape_img, coarse, cinfo


def _align_by_landmarks(images, apix_img, tilt_deg, psi0, s: TomoAlignSettings, dev, t0, log, angle_sigma_deg, coarse,
                        cache=None):
    """Fiducials or texture patches tracked, then bundle adjustment (align_tilt_series)."""
    t1 = time.time()
    ims, shape_img, coarse, cinfo = _landmark_inputs(images, apix_img, tilt_deg, psi0, s.apix, dev, coarse, cache)
    if log:
        log(f"[tomo align] coarse shifts: max {np.abs(coarse).max():.0f} Å" + _coarse_note(cinfo, tilt_deg)
            + f" ({time.time() - t1:.1f} s including preparation)")
    fid_a = s.fiducial_nm * 10.0
    patch_a = s.patch_a or (2.5 * fid_a if fid_a > 0 else 640.0)
    if fid_a > 0:                                      # beads kept sharp, the background flattened
        bp = [bandpass(x, s.apix, 1.5 * fid_a, max(0.6 * s.apix, 0.1 * fid_a)) for x in ims]
    else:
        bp = [bandpass(x, s.apix, patch_a / 4, 0.6 * s.apix) for x in ims]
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
            except Exception as e:                        # noqa: BLE001 - fewer seeds inside the wider margin, or no
                if not (isinstance(e, ValueError) or gpu.device_oom(e)):  # memory for the wider windows (gpu.device_oom):
                    raise                                 # the first pass stands
                thin2 = thin
            if log:
                log(f"[tomo align] beads on fewer than {MIN_TILT_OBS} of them on {thin} tilts: searched within "
                    f"{s2.search_a:.0f} Å, {thin2} such tilts" + ("; kept" if thin2 < thin else "; not kept"))
            if thin2 < thin:
                obs, shifts, M, info = o2, sh2, M2, i2
    _enough(obs, T, s, "tracking")
    # the tilt axis never leaves psi0 +- psi_range_deg in any adjustment; tilt groups sharing no landmark placed by
    # the tracker's chained shifts (bundle_adjust guide), never left where the solver's gauge puts them
    bounds = (psi0 - s.psi_range_deg, psi0 + s.psi_range_deg)
    chain = np.asarray(shifts, np.float64).copy()
    sol = bundle_adjust(obs[:, :4], tilt_deg, psi0, M, info["ref"], s.psi_range_deg, s.fit_psi, psi_bounds=bounds,
                        guide=chain)
    if log:
        log(f"[tomo align] first adjustment: psi {sol.psi:.2f}, residual mean {np.nanmean(sol.resid[sol.used]):.1f} Å, "
            f"{sol.used.sum()} of {len(obs)} observations")
    if contours:                                       # pieces of neighbouring tilts: no 0-deg references to measure again
        sol = bundle_adjust(obs[:, :4], tilt_deg, sol.psi, M, info["ref"], 1.0, s.fit_psi, angle_sigma_deg=angle_sigma_deg,
                            psi_bounds=bounds, guide=chain)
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
                            angle_sigma_deg=angle_sigma_deg, psi_bounds=bounds, guide=chain)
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
    info["psi_at_limit"] = bool(sol.at_limit)
    info["psi_bounds"] = [float(bounds[0]), float(bounds[1])]
    info["joined_groups"] = sol.joined
    if q["tilts_missing"] + q["tilts_thin"] + q["tilts_unlinked"] > T / 4 or q["obs_per_unknown"] < 1.5:
        raise ValueError(f"tilt-series alignment under-determined: {q['tilts_missing']} of {T} tilts without landmarks, "
                         f"{q['tilts_thin']} with fewer than {MIN_TILT_OBS}, {q['tilts_unlinked']} sharing no landmark "
                         f"with the others, {q['obs_per_unknown']} observations per unknown; "
                         f"its residual ({np.mean(sol.resid[sol.used]):.2f} Å) means nothing.")
    if log and q["tilts_unlinked"]:
        log(f"[tomo align] warning: {q['tilts_unlinked']} of {T} tilts share no landmark with the others; their shifts "
            "against them come from the tracking's chained shifts, not from the landmarks (check those tilts)")
    if log and sol.at_limit:
        log(f"[tomo align] warning: the tilt axis {sol.psi:.2f} deg is at the edge of the searched range "
            f"({bounds[0]:.2f} - {bounds[1]:.2f} deg); check the nominal tilt axis or widen psi_range_deg")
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
    if (s.warp_grid != 0 and q["tilts_missing"] == 0 and q["tilts_thin"] == 0 and q["tilts_unlinked"] == 0
            and s.reproject_rounds <= 0):     # (the warp's own solve would lose the unlinked groups' placement)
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


# --------------------------------------------------------------------------------------------- TomoAlign job
def _mic_loader(path: str):
    def load():
        return read_tilt_image(path)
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
        if r.info.get("axis_common_line"):
            stats["axis_common_line"] = {k: v for k, v in r.info["axis_common_line"].items() if k != "grid"}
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
    relion_warns = []                      # (used tilts with no defocus: not a number in RELION's files)
    write_relion_tilt_series(project, src, os.path.join(job.path, "relion"), warns=relion_warns)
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
                   f"({p['axis_consensus']['why']}); now {p['psi']:.2f} deg" for p in per if "axis_consensus" in p]
                + relion_warns)
    note_angles(summ, angles)
    return summ
