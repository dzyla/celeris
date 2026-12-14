# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filaments in tomograms (TomoPick mode "filament"): an oriented line filter, filaments traced along it in 3D, and
segments placed along each filament with its local direction as the pose prior - the 3D counterpart of filament.py's
bar tracer for micrographs.

The line measure. The tomogram is put in units of its robust noise (median, 1.4826 MAD), made dense = bright (polarity
"dark" for a reconstruction of micrographs), gold beads and their streaks masked (> GOLD_SD after a GOLD_RES_A
low-pass, dilated by a width) and clipped at +-CLIP. For each direction d of a Fibonacci half sphere (DIR_STEP_DEG
apart, at most max_elev_deg + 20 out of the specimen plane) the filter

    K_d(k) = s_p^2 k_perp^2 exp(-s_p^2 k_perp^2 / 2 - s_l^2 k_par^2 / 2),   s_p = SIGMA_ACROSS w, s_l = SIGMA_ALONG w,

(the Laplacian across d of a Gaussian elongated along d; k_par = k . d, k_perp its complement, w the width in voxels)
responds to a bright line along d; each direction's response is put in units of its own noise (median, 1.4826 MAD over
the central crop: the missing wedge gives the noise more power along z, which would otherwise favour steep
directions), and L = max over d (>= 0), A = the best d. In z / y / x blocks on the GPU (membranes.response_blocks).
On RPE1 actin (CZ cryoET Data Portal dataset 10002, its manual segmentation) annotated voxels against voxels six away:
AUC 0.937 (directions over the whole half sphere), where the Hessian's line measure (two large curvatures across, one
small along) reached 0.69 - the missing wedge flattens one of the two curvatures across a filament.

Tracing. The score of a direction c at a point p is the line evidence along a bar, T(p, c) = mean over the bar of
L(x) (A(x) . c)^2 (a crossing filament's voxels, axis across c, do not count), as a z against the same bars in a null
(`Field.z`: mean and sd of N_RANDOM bars along the axis at random points of the null's Field). The null is a
phase-randomised copy of the tomogram's centre measured in the tomogram's units (`null_field`): the same amplitude
spectrum, filaments' power included, without their continuity. Seeds are local maxima of L (a window of a width) whose
bars both ways along their own axis score >= SEED_Z, strongest first. From each, the filament is followed both ways in
steps of STEP_FRAC x width: the bar ahead (BAR_WIDTHS widths) is scored at directions within the bend limit of the
current one (filament_bend_deg per width) - straight on unless turning scores STRAIGHT_TOL better -, the point after
the step is re-centred across the filament (up to ACROSS x width, a short bar centred there), and the trace goes on
while that short bar scores >= LOW_Z (gaps up to GAP_WIDTHS widths: crossings), until it leaves the tomogram or runs
into a filament already traced at a similar direction (`Occupancy`: within SAME_FRAC x width and SAME_DEG - a filament
crossing it at a larger angle, or running beside it a width away, is free). Ends within half a width of an earlier
trace are trimmed, weak ends cut back to TRIM_FRAC x the trace's median score, short traces dropped.

Three tests the 2D tracer does not need. Sheets: membranes (and a filament perpendicular to the tilt axis, which the
missing wedge smears into a sheet along z) also give line responses in the sheet's plane. `sheet_ratio` moves a short
bar across the trace to one side by SHEET_STEPS widths along 8 directions; on a sheet containing the trace's direction
some move keeps most of the score (vesicle rims and smeared filaments: median ratio 0.4-0.93), off it every move loses
it (phantom filaments 0.06-0.16). Stretches of >= 2 tests at >= SHEET_RATIO are cut out of a trace, and the pieces
between them are kept only when their median ratio is below PIECE_RATIO and they are long enough. In a dense bundle
(bundles=True) filaments stacked along z merge the same way, so the moves stay within BUNDLE_MOVE_ELEV of the
specimen plane (and seeds start at BUNDLE_SEED_Z); membranes standing across the plane then pass. Height: the tilts
cover the plane across a filament over an angle (`wedge_cover_deg`: 120 deg along the tilt axis for +-60 deg tilts,
0 perpendicular to it); a trace covered over less than MIN_COVER_DEG has no height in the data and is dropped.
Elevation: noise elongated along z by the missing wedge reads as short steep filaments; traces steeper than
max_elev_deg (default MAX_ELEV_DEG) out of the specimen plane are dropped. Then side lobes (a trace within SHADOW_NEAR
widths of a stronger one, parallel, under SHADOW_RATIO of its score) are dropped and each trace is smoothed.

Score and threshold. A filament's score is the median z of its short bars; a threshold keeps or drops whole filaments.
The automatic one (`auto_threshold`) is where about one filament of the null is expected in a volume the tomogram's
size: the null's own traces scored the same way, an exponential tail fitted above their lowest, at least KEEP_Z. On
phantoms (filament_sim.py: tubes of 60 Å at 10 Å voxels, missing wedge +-60 deg, CTF at 2.5 µm defocus, noise 8-16 x
the filaments' image sd) the null has no seed >= SEED_Z, so the threshold is KEEP_Z; a phase-randomised copy of a
tomogram with parallel filaments (a stress fibre) keeps their parallel texture, so the threshold is conservative there.
On RPE1's stress fibre (a 170 x 400 x 400 crop at 13.48 Å, 70 Å width, bundles=True) the automatic threshold (6.2)
kept traces within one width of 1 % of the annotated actin voxels; at 3.5, 24 %, with 43 % of the segments within half
a width of the annotation (a lower bound: not every filament is annotated). There the strongest traces were chains of
dense particles above the bundle, and annotated actin scored lower (median 3.4).

Each segment (`filament_picks`): segments every filament_step_a along the smoothed trace, the filament's score, its
filament id (the picks' object column `sphere`), its half set (every filament in one half; filaments whose segments
come within LINK widths of each other - crossing or touching, so sharing images - in the same half:
`filament_halves`), and its pose as RELION 5 gives filament subtomograms: the subtomogram frame Ms has its z axis along
the filament (a random angle about it: the helical phase is not known) turned 90 deg about y, so the particle pose Mp
starts at (rot, tilt, psi) = (0, 90, 0) with priors tilt 90, psi 0, and Ms Mp e_z = the filament's direction (the
map's z axis, the helical axis, along the filament). TomoRefine3D's sigma_tilt_deg / sigma_psi_deg keep the axis near
it (the direction's sign is arbitrary: psi_flip allows psi + 180, the other polarity).

    fil = trace_filaments(tomo, width_a=70)                     # tomo: tomo_pick.Tomogram
    th = auto_threshold(fil.stats["null_scores"], fil.stats["null_volume_share"])
    cols, th, info = filament_picks("TS_01", tomo, fil, step_a=35, first_id=0, threshold=th)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from . import gpu

SIGMA_ACROSS = 0.5             # oriented filter: Gaussian sigma across the filament (x width) ...
SIGMA_ALONG = 1.5              # ... and along it. RPE1 actin (70 Å at 13.48 Å voxels), annotated core vs voxels 6 away:
                               # AUC 0.91 at 0.5 / 1-2 (0.89 at 0.35 / 1), the Hessian's line measure 0.69 at its best
                               # scale (and 0.76 with both curvatures across required: the missing wedge flattens one)
DIR_STEP_DEG = 12.0            # spacing of the filter directions (the filter's angular width is ~ atan(0.5 / 1.5))
CLIP = 3.0                     # the tomogram clipped at +- this many noise sd before the Hessian
GOLD_SD = 6.0                  # gold beads: voxels beyond this many noise sd after a GOLD_RES_A low-pass masked with a
GOLD_RES_A = 40.0              # width around them (filaments at -2 to -3 sd stay; at 25 Å and 5 sd whole phantom
                               # filaments were masked)
SEED_Z = 5.0                   # seeds: both half bars along the seed's axis score >= this
LOW_Z = 2.5                    # a trace goes on while its short bar scores >= this
KEEP_Z = 4.0                   # filaments kept by default: median short-bar score >= this
STEP_FRAC = 0.25               # trace step (x width)
BAR_WIDTHS = 2.0               # the bar ahead that chooses the direction (x width)
SHORT_WIDTHS = 1.0             # the centred bar that re-centres and scores (x width)
ACROSS = 0.4                   # re-centring looks this far across (x width)
GAP_WIDTHS = 1.5               # a trace bridges weak stretches up to this long (x width): crossings
STRAIGHT_TOL = 0.05            # a trace turns only when that scores better than straight on by this share
SAME_FRAC, SAME_DEG = 0.5, 15.0     # occupancy: a trace within this x width of a traced filament at a similar
                                    # direction is that filament
SHADOW_NEAR, SHADOW_RATIO = 2.0, 0.6    # side lobes: beside a stronger trace (x width), under this x its score
ARRAY_TOL = 0.25               # _drop_shadows(array_only): a third trace beyond the weaker one of a pair makes the pair
                               # array members when its gap is within this share of the pair's (two regular gaps) and
                               # the weaker one is no side lobe of it either. Simulated P (8 maps, 10 ridges): 0.84 /
                               # 1.1 / 1.4 widths apart, peaks 0.5-0.9: 9-10 / 10 / 10 followed (the same without the
                               # guard; old rules 6-8 / 6-8 / 9-10); peaks 0.3-0.9: 6-9 (7-10 without, 4-8 old). Hollow
                               # tubes (walls +-0.4 widths, 0.8 / 0.45; 3 maps each): alone, beside a solid tube 1-2
                               # widths away on either side, beside a hollow tube 1-1.2 widths away, crossed at 30-60
                               # deg - the ideal count in every map. Two hollow tubes 1.6 widths apart in one orientation
                               # (walls 0.45): 3 traces in 3 of 8 maps, against 2 in 8 of 8 with the old rules - the
                               # outer weak wall's median reaches 0.603 of its neighbour's, over SHADOW_RATIO, most
                               # likely because the narrower direction filter (DIR_FRAC) raises a weak wall's median;
                               # with walls 0.4 both 2 in 8 of 8. Crossed at 15 deg 3 (old rules too). A third trace on either side of the pair: peaks 0.3-0.9 7-10, but those two
                               # hollow tubes 3 in every map
TRIM_FRAC = 0.5                # ends cut back to where the score (mean over a width) reaches this x the median
MIN_WIDTHS = 3.0               # shortest filament by default (x width)
SHEET_STEPS = (0.75, 1.5, 2.25)   # sheet test: moves across a trace to one side (x width) ...
SHEET_RATIO = 0.35             # ... a point keeping this share of its score at every move along one direction is on
                               # a sheet; stretches of a trace on one are cut out. Phantoms at noise 8-16 (4
                               # tomograms): filaments' median point 0.08-0.16, at most 0.18 of a filament's points
                               # >= 0.35; vesicle rims and wedge-smeared filaments' median points 0.4-0.93
BUNDLE_MOVE_ELEV = 40.0        # bundles=True: the sheet test's moves at most this far out of the specimen plane. A
                               # stack of filaments along z, merged by the missing wedge's elongation (RPE1's stress
                               # fibre: ~15 widths deep, ~2 widths apart), reads as a sheet along z; so does a membrane
                               # standing across the specimen plane (a vesicle's equator), which then is not caught
BUNDLE_SEED_Z = 3.0            # bundles=True: seeds from this z (filaments packed in a bundle score lower: on RPE1's
                               # stress fibre annotated actin traces had median scores 2.9-4.2, seeds >= 5 reached
                               # 327 points of a 170 x 400 x 400 crop, >= 3 2,013)
SHEET_TESTS = ("full", "plane", "off")   # sheet test: moves in every direction / within BUNDLE_MOVE_ELEV of the
                               # specimen plane / none (trace_field `sheet`)
PIECE_RATIO = 0.2              # a trace's piece between sheet stretches is kept when its median ratio is below this
                               # (phantom filaments' pieces 0.06-0.15, the gaps of vesicle-rim traces 0.29-0.30)
MAX_ELEV_DEG = 50.0            # traces steeper than this out of the specimen plane dropped (the missing wedge elongates
                               # noise and density along z: on phantoms every false trace ran within 40 deg of z)
MIN_COVER_DEG = 45.0           # a trace whose cross-section the tilts cover over less than this angle (median over
                               # the trace; the tilt planes' directions within the plane across it, of 180 deg) is
                               # dropped: its height is not in the data. Tilts +-60 about y: 120 deg along y, 61 at 20
                               # deg from x, 48 at 15, 0 along x (the missing wedge's limit)
LINK = 1.0                     # half sets: filaments closer than this x width share one
MAX_SEEDS = 20000              # strongest local maxima of L scored as seeds
N_RANDOM = 4000                # random bars for the robust z
BYTES_PER_VOXEL = 64           # GPU memory per block voxel of the line measure (spectrum, one filter, its response)


# ------------------------------------------------------------------------------------------------ line measure
def directions(step_deg: float = DIR_STEP_DEG, max_elev_deg: float = 90.0) -> np.ndarray:
    """Unit directions (n, 3) (x, y, z) over the half sphere z >= 0 (a Fibonacci lattice, about step_deg apart), at
    most max_elev_deg out of the xy plane."""
    n_half = max(8, int(round(2 * math.pi / math.radians(step_deg) ** 2)))
    i = np.arange(n_half) + 0.5
    z = i / n_half                                         # uniform in z on the half sphere
    phi = math.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    D = np.c_[r * np.cos(phi), r * np.sin(phi), z]
    return D[z <= math.sin(math.radians(min(90.0, max_elev_deg))) + 1e-9]


class _Bank:
    """The oriented filters on one block's Fourier grid: for a direction d, the Laplacian across d of a Gaussian
    elongated along it, K_d(k) = s_p^2 k_perp^2 exp(-s_p^2 k_perp^2 / 2 - s_l^2 k_par^2 / 2) (a bright line along d
    of diameter ~ 2 s_p gives a positive response, integrated over ~ +-2 s_l along it)."""

    def __init__(self, shape, s_p: float, s_l: float, dev):
        Z, Y, X = shape
        self.shape = shape
        self.kz = 2 * math.pi * torch.fft.fftfreq(Z, device=dev)[:, None, None]
        self.ky = 2 * math.pi * torch.fft.fftfreq(Y, device=dev)[None, :, None]
        self.kx = 2 * math.pi * torch.fft.rfftfreq(X, device=dev)[None, None, :]
        self.k2 = self.kz * self.kz + self.ky * self.ky + self.kx * self.kx
        self.s_p, self.s_l = s_p, s_l

    def response(self, F, d) -> torch.Tensor:
        kpar = self.kx * float(d[0]) + self.ky * float(d[1]) + self.kz * float(d[2])
        kp2 = (self.k2 - kpar * kpar).clamp_min(0)
        sp2 = self.s_p * self.s_p
        K = (kp2 * sp2) * torch.exp(-0.5 * sp2 * kp2 - 0.5 * self.s_l * self.s_l * kpar * kpar)
        return torch.fft.irfftn(F * K, self.shape)


def _prepare(blk, med: float, sd: float, sign: float, apix: float, width_a: float, clip: float, gold_sd: float, dev):
    """A block normalised (robust noise units, polarity: dense bright), gold beads found (mask or None), clipped."""
    from .membranes import _lowpass
    x = (blk.to(dev, torch.float32) if torch.is_tensor(blk) else torch.as_tensor(np.asarray(blk, np.float32),
                                                                                    device=dev))
    x = (x - med) * (sign / sd)
    bad = None
    if gold_sd > 0:                               # gold beads and their streaks: far beyond the noise
        sm = _lowpass(x, max(GOLD_RES_A, 2.5 * apix), apix)
        bad = sm.abs() > gold_sd
        del sm
        if bool(bad.any()):
            rr = max(1, int(math.ceil(width_a / apix)))
            bad = torch.nn.functional.max_pool3d(bad[None, None].float(), 2 * rr + 1, 1, rr)[0, 0] > 0
        else:
            bad = None
    if clip > 0:
        x = x.clamp(-clip, clip)
    if bad is not None:
        x = torch.where(bad, torch.zeros_like(x), x)
    return x, bad


def direction_scales(x: torch.Tensor, D: np.ndarray, s_p: float, s_l: float) -> np.ndarray:
    """(median, 1.4826 MAD) of each direction's response over a (prepared) volume x, (n, 2): the units of the line
    measure. Per direction, so the missing wedge's z-elongated noise (more power along z) does not favour steep
    directions."""
    bank = _Bank(tuple(x.shape), s_p, s_l, x.device)
    F = torch.fft.rfftn(x)
    m = int(math.ceil(2 * max(s_p, s_l)))
    sl = tuple(slice(min(m, n // 4), n - min(m, n // 4)) for n in x.shape)
    out = np.zeros((len(D), 2))
    for i, d in enumerate(D):
        r = bank.response(F, d)[sl].flatten()
        st = max(1, r.numel() // 400000)
        r = r[::st]
        med = r.median()
        out[i] = float(med), max(float(1.4826 * (r - med).abs().median()), 1e-9)
    return out


def line_response(vol, apix: float, width_a: float, polarity: str = "dark", clip: float = CLIP,
                  gold_sd: float = GOLD_SD, max_elev_deg: float = 90.0, dev=None, norm=None, scales=None,
                  log=None):
    """The line measure L (Z, Y, X) float32 and its direction A (3, Z, Y, X) int8 ((x, y, z) x 127) of a tomogram
    ((z, y, x) array, tensor or memory-mapped data): normalised by its robust noise level (norm: (median, sd) to
    use), polarity applied (dense bright), gold beads masked, clipped, then L = max over directions d of the oriented
    filter's response in units of that direction's noise (`direction_scales` of the central crop, or `scales`), A =
    the best d. Directions over the half sphere at most max_elev_deg + 20 out of the plane; in blocks sized from the
    free memory (membranes.response_blocks, halos of the filters' reach). Returns (L, A, scales)."""
    from .engine import _host_available, gpu_free
    from .membranes import NULL_CROP, central_crop, response_blocks, robust_scale
    from . import membranes
    dev = dev or gpu.default()
    nz, ny, nx = vol.shape
    if norm is None:
        smp = vol.detach().float().cpu().numpy() if torch.is_tensor(vol) else vol
        norm = robust_scale(smp)
    med, sd = norm
    sign = -1.0 if polarity == "dark" else 1.0
    w = width_a / apix
    s_p, s_l = SIGMA_ACROSS * w, SIGMA_ALONG * w
    D = directions(DIR_STEP_DEG, min(90.0, max_elev_deg + 20.0))
    if scales is None:
        c = central_crop(vol.detach().float().cpu().numpy() if torch.is_tensor(vol) else vol, NULL_CROP // 3 * 2)
        xc, _ = _prepare(c, med, sd, sign, apix, width_a, clip, gold_sd, dev)
        scales = direction_scales(xc, D, s_p, s_l)
        del xc
    halo = int(math.ceil(3 * max(s_p, s_l))) + 1
    budget = gpu_free(dev) if gpu.is_gpu(dev) else int(min(6e9, 0.5 * _host_available()))
    keep_bpv = membranes.BYTES_PER_VOXEL
    try:
        membranes.BYTES_PER_VOXEL = BYTES_PER_VOXEL
        zs, ys, xs = response_blocks((nz, ny, nx), halo, 0, budget)
    finally:
        membranes.BYTES_PER_VOXEL = keep_bpv
    L = np.zeros((nz, ny, nx), np.float32)
    A = np.zeros((3, nz, ny, nx), np.int8)
    Dq = torch.as_tensor(np.round(D * 127), dtype=torch.int8)
    starts = [(z0, y0, x0) for z0 in range(0, nz, zs) for y0 in range(0, ny, ys) for x0 in range(0, nx, xs)]
    for k, (z0, y0, x0) in enumerate(starts):
        z1, y1, x1 = min(nz, z0 + zs), min(ny, y0 + ys), min(nx, x0 + xs)
        a, b = max(0, z0 - halo), min(nz, z1 + halo)
        ya, yb, xa, xb = max(0, y0 - halo), min(ny, y1 + halo), max(0, x0 - halo), min(nx, x1 + halo)
        x, bad = _prepare(vol[a:b, ya:yb, xa:xb], med, sd, sign, apix, width_a, clip, gold_sd, dev)
        bank = _Bank(tuple(x.shape), s_p, s_l, dev)
        F = torch.fft.rfftn(x)
        del x
        best = torch.zeros(bank.shape, device=dev)
        idx = torch.zeros(bank.shape, device=dev, dtype=torch.int16)
        for i, d in enumerate(D):
            r = (bank.response(F, d) - float(scales[i, 0])) / float(scales[i, 1])
            m = r > best
            best = torch.where(m, r, best)
            idx = torch.where(m, torch.full_like(idx, i), idx)
            del r, m
        del F
        if bad is not None:
            best = torch.where(bad, torch.zeros_like(best), best)
        sl = (slice(z0 - a, z1 - a), slice(y0 - ya, y1 - ya), slice(x0 - xa, x1 - xa))
        L[z0:z1, y0:y1, x0:x1] = best[sl].cpu().numpy()
        A[:, z0:z1, y0:y1, x0:x1] = Dq[idx[sl].long().cpu()].permute(3, 0, 1, 2).numpy()
        del best, idx, bad
        if log is not None and len(starts) > 1:
            log(f"  line measure: block {k + 1} of {len(starts)}")
    return L, A, scales


# ------------------------------------------------------------------------------------------------ tracing
def _perp(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to the unit vector d and to each other."""
    t = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d, t)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _cone(d: np.ndarray, max_deg: float, rings: int = 2, per_ring: int = 8) -> np.ndarray:
    """Directions within max_deg of d: d itself, then rings at k max_deg / rings (k = 1..rings), per_ring x k each."""
    out = [d]
    if max_deg > 0:
        e1, e2 = _perp(d)
        for k in range(1, rings + 1):
            th = math.radians(max_deg * k / rings)
            n = per_ring * k
            ph = 2 * math.pi * np.arange(n) / n + (0.5 * k)
            v = (math.cos(th) * d[None]
                 + math.sin(th) * (np.cos(ph)[:, None] * e1[None] + np.sin(ph)[:, None] * e2[None]))
            out.extend(v)
    return np.asarray(out, np.float64)


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)
    return math.degrees(math.acos(float(np.clip(c, -1, 1))))


class Field:
    """The line measure L (Z, Y, X) and axis A (3, Z, Y, X int8, (x, y, z) x 127) on the host, with the bar scores
    the tracer reads: T(p, c) = mean over a bar of L (a . c)^2 (L trilinear, the axis of the nearest voxel: an
    eigenvector's sign is arbitrary, so it is not interpolated), as a z: (T - mean) / sd of N_RANDOM bars of the same
    kind at random points along the axis there - of a null Field (`stats`: a phase-randomised copy of the tomogram,
    `null_field`) or of this one. Points p are voxel coordinates (x, y, z)."""

    def __init__(self, L: np.ndarray, A: np.ndarray, width_px: float, seed: int = 0, margin_px: float = 0.0,
                 stats: dict | None = None):
        self.L, self.A = L, A
        self.shape = L.shape
        self.w = float(width_px)
        self.margin = float(margin_px)
        self.stats = stats if stats is not None else self.own_stats(seed)

    def own_stats(self, seed: int = 0) -> dict:
        """Mean and standard deviation of each bar kind at N_RANDOM random points, along the axis there (most of the
        null's voxels have L = 0, so its median and MAD are 0: no robust scale)."""
        rng = np.random.default_rng(seed)
        out = {}
        nz, ny, nx = self.shape
        for name, length, centred in (("bar", BAR_WIDTHS * self.w, False), ("short", SHORT_WIDTHS * self.w, True)):
            m = min(length + 1, 0.45 * min(self.shape))
            P = np.c_[rng.uniform(m, nx - 1 - m, N_RANDOM), rng.uniform(m, ny - 1 - m, N_RANDOM),
                      rng.uniform(m, nz - 1 - m, N_RANDOM)]
            D = self.axis(P)
            v = self.raw(P, D, length, centred)
            out[name] = (float(np.mean(v)), max(float(np.std(v)), 1e-12))
        return out

    def _samples(self, P, D, length, centred):
        n = max(3, int(math.ceil(length / 0.5)) + 1)
        t = np.linspace(-0.5 * length if centred else 0.0, 0.5 * length if centred else length, n)
        Q = P[:, None, :] + t[None, :, None] * D[:, None, :]                  # (m, n, 3) x y z
        return Q

    def raw(self, P, D, length, centred=False) -> np.ndarray:
        """Bar scores of points P (m, 3) along directions D (m, 3) (unit), not normalised."""
        from scipy import ndimage
        P, D = np.asarray(P, np.float64).reshape(-1, 3), np.asarray(D, np.float64).reshape(-1, 3)
        Q = self._samples(P, D, length, centred)
        m, n, _ = Q.shape
        q = Q.reshape(-1, 3)
        nz, ny, nx = self.shape
        lv = ndimage.map_coordinates(self.L, [q[:, 2], q[:, 1], q[:, 0]], order=1, mode="constant", cval=0.0)
        iz = np.clip(np.rint(q[:, 2]).astype(np.int64), 0, nz - 1)
        iy = np.clip(np.rint(q[:, 1]).astype(np.int64), 0, ny - 1)
        ix = np.clip(np.rint(q[:, 0]).astype(np.int64), 0, nx - 1)
        a = self.A[:, iz, iy, ix].astype(np.float32).T / 127.0                  # (m n, 3)
        dd = np.repeat(D, n, axis=0)
        c2 = np.einsum("ij,ij->i", a, dd) ** 2
        return (lv * c2).reshape(m, n).mean(1)

    def z(self, P, D, kind: str = "bar") -> np.ndarray:
        """z of bars ("bar": BAR_WIDTHS widths ahead of P; "short": SHORT_WIDTHS widths centred on P)."""
        length = (BAR_WIDTHS if kind == "bar" else SHORT_WIDTHS) * self.w
        med, mad = self.stats[kind]
        return (self.raw(P, D, length, centred=kind == "short") - med) / mad

    def axis(self, P) -> np.ndarray:
        """The axis (unit, (x, y, z)) at the nearest voxel of each point (m, 3)."""
        P = np.asarray(P, np.float64).reshape(-1, 3)
        nz, ny, nx = self.shape
        iz = np.clip(np.rint(P[:, 2]).astype(np.int64), 0, nz - 1)
        iy = np.clip(np.rint(P[:, 1]).astype(np.int64), 0, ny - 1)
        ix = np.clip(np.rint(P[:, 0]).astype(np.int64), 0, nx - 1)
        a = self.A[:, iz, iy, ix].astype(np.float64).T
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)

    def inside(self, p) -> bool:
        nz, ny, nx = self.shape
        m = self.margin
        return (m <= p[0] <= nx - 1 - m) and (m <= p[1] <= ny - 1 - m) and (m <= p[2] <= nz - 1 - m)


class Occupancy:
    """Traced filaments by position and direction (a hash of cells of the radius): `similar(p, c)` - a traced point
    within the radius whose direction is within tol_deg of c (sign-free) - is the same filament; a filament crossing
    at a larger angle, or running beside it a width away, is free (filament.Occupancy's rule in 3D)."""

    def __init__(self, radius_px: float, tol_deg: float = SAME_DEG):
        self.r = float(radius_px)
        self.cos = math.cos(math.radians(tol_deg))
        self.cells: dict = {}
        self.runs = 0                                    # pieces added

    def _key(self, p):
        return tuple(np.floor(np.asarray(p) / self.r).astype(np.int64))

    def add(self, pts: np.ndarray):
        self.runs += 1
        if len(pts) < 2:
            return
        d = np.gradient(np.asarray(pts, np.float64), axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        for p, v in zip(pts, d):
            self.cells.setdefault(self._key(p), []).append((np.asarray(p, np.float64), v))

    def _near(self, p):
        k = self._key(p)
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for q, v in self.cells.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                        if np.sum((q - p) ** 2) <= self.r * self.r:
                            yield q, v

    def similar(self, p, c) -> bool:
        p = np.asarray(p, np.float64)
        return any(abs(float(v @ c)) >= self.cos for _, v in self._near(p))

    def near_any(self, p) -> bool:
        return next(self._near(np.asarray(p, np.float64)), None) is not None


def seeds(F: Field, z_seed: float = SEED_Z, max_seeds: int = MAX_SEEDS) -> np.ndarray:
    """Seeds: local maxima of L over a window of a width, inside the margin, the strongest max_seeds by L, kept where
    both half bars along their own axis score >= z_seed; (n, 4) rows (x, y, z, score) strongest first."""
    k = 2 * max(1, int(round(0.5 * F.w))) + 1
    Lt = torch.as_tensor(F.L)
    pooled = torch.nn.functional.max_pool3d(Lt[None, None], k, 1, k // 2)[0, 0]
    peak = ((Lt == pooled) & (Lt > 0)).numpy()
    zz, yy, xx = np.nonzero(peak)
    del pooled, peak
    P = np.c_[xx, yy, zz].astype(np.float64)
    ok = np.array([F.inside(p) for p in P], bool) if len(P) else np.zeros(0, bool)
    P = P[ok]
    if not len(P):
        return np.zeros((0, 4))
    v = F.L[P[:, 2].astype(int), P[:, 1].astype(int), P[:, 0].astype(int)]
    o = np.argsort(-v, kind="stable")[:max_seeds]
    P = P[o]
    D = F.axis(P)
    zs = np.minimum(F.z(P, D), F.z(P, -D))
    keep = zs >= z_seed
    P, zs = P[keep], zs[keep]
    o = np.argsort(-zs, kind="stable")
    return np.c_[P[o], zs[o]]


def _follow(F: Field, p0: np.ndarray, d0: np.ndarray, occ: Occupancy, max_bend_deg: float, why: list | None = None,
            z_low: float = LOW_Z) -> tuple[np.ndarray, np.ndarray]:
    """Points (x, y, z) followed from p0 both ways along d0 (see the module docstring) and each point's short-bar z."""
    w = F.w
    step = STEP_FRAC * w
    kw = max(1, int(round(1.0 / STEP_FRAC)))
    turn = max_bend_deg * STEP_FRAC                              # the most one step may turn
    g = np.linspace(-ACROSS * w, ACROSS * w, 5)
    U, V = np.meshgrid(g, g, indexing="ij")
    U, V = U.ravel(), V.ravel()
    max_gap = GAP_WIDTHS * w
    max_steps = int(4 * sum(F.shape) / step) + 10
    halves = []
    for sgn in (1.0, -1.0):
        p = np.asarray(p0, np.float64).copy()
        d = sgn * np.asarray(d0, np.float64)
        hist = [d]
        pts, scs, low, gap = [], [], [], 0.0
        for _ in range(max_steps):
            C = _cone(d, turn)
            sc = F.z(np.repeat(p[None], len(C), 0), C)
            top = float(sc.max())
            ok = sc >= top - STRAIGHT_TOL * abs(top)
            ang = C @ d
            j = int(np.flatnonzero(ok)[np.argmax(ang[ok])])                # straight on unless turning scores better
            c = C[j]
            q = p + step * c
            e1, e2 = _perp(c)
            Q = q[None] + U[:, None] * e1[None] + V[:, None] * e2[None]
            s2 = F.z(Q, np.repeat(c[None], len(Q), 0), "short")
            k = int(np.argmax(s2))
            bp, bs = Q[k], float(s2[k])
            if not F.inside(bp):
                if why is not None:
                    why.append("edge")
                break
            if occ.similar(bp, c):
                if why is not None:
                    why.append("traced")
                break
            nd = (bp - p) / max(np.linalg.norm(bp - p), 1e-9) + c
            nd /= np.linalg.norm(nd)
            if len(hist) >= kw:                                  # no sharper turn over a width
                ref = hist[-kw]
                a = _angle_deg(nd, ref)
                if a > max_bend_deg:
                    ax = np.cross(ref, nd)
                    if np.linalg.norm(ax) > 1e-9:
                        ax /= np.linalg.norm(ax)
                        t = math.radians(max_bend_deg)
                        nd = math.cos(t) * ref + math.sin(t) * np.cross(ax, ref)
            hist.append(nd)
            p, d = bp, nd
            if bs < z_low:
                gap += step
                low.append((p.copy(), bs))
                if gap > max_gap:
                    if why is not None:
                        why.append("low")
                    break
            else:
                for lp, ls in low:
                    pts.append(lp)
                    scs.append(ls)
                low, gap = [], 0.0
                pts.append(p.copy())
                scs.append(bs)
        halves.append((pts, scs))
    s0 = float(F.z(p0[None], d0[None], "short")[0])
    P = halves[1][0][::-1] + [np.asarray(p0, np.float64)] + halves[0][0]
    S = halves[1][1][::-1] + [s0] + halves[0][1]
    return np.asarray(P), np.asarray(S)


def smooth(pts: np.ndarray, sigma_px: float, spacing_px: float) -> np.ndarray:
    """A polyline (n, k) resampled at even arc length and smoothed along it (Gaussian, ends kept by point reflection:
    filament._smooth in any dimension)."""
    from scipy import ndimage
    pts = np.asarray(pts, np.float64)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if d[-1] < 2 * spacing_px:
        return pts
    s = np.arange(0, d[-1] + 1e-9, spacing_px)
    q = np.stack([np.interp(s, d, pts[:, i]) for i in range(pts.shape[1])], 1)
    sg = sigma_px / spacing_px
    k = min(len(q) - 1, int(math.ceil(3 * sg)))
    qp = np.concatenate([2 * q[0] - q[k:0:-1], q, 2 * q[-1] - q[-2:-k - 2:-1]]) if k > 0 else q
    sm = np.stack([ndimage.gaussian_filter1d(qp[:, i], sg, mode="nearest") for i in range(q.shape[1])], 1)
    return sm[k:k + len(q)]


def _trim_weak(pts: np.ndarray, sc: np.ndarray, step_px: float, width_px: float, frac: float = TRIM_FRAC):
    """Ends cut back to where the score (mean over a width) reaches frac x the trace's median."""
    if len(pts) < 3:
        return pts, sc
    k = max(1, int(round(width_px / max(step_px, 1e-6))))
    vs = np.convolve(sc, np.ones(k) / k, mode="same") if len(sc) > k else sc
    ok = vs >= frac * float(np.median(sc))
    if not ok.any():
        return pts[:0], sc[:0]
    i0, i1 = int(np.argmax(ok)), len(ok) - int(np.argmax(ok[::-1]))
    return pts[i0:i1], sc[i0:i1]


def _trim_near(pts: np.ndarray, sc: np.ndarray, occ: Occupancy):
    """Ends within the occupancy radius of an earlier trace (any direction) trimmed: a filament ending on another's
    side, a spur into a crossing one."""
    i0, i1 = 0, len(pts)
    while i0 < i1 and occ.near_any(pts[i0]):
        i0 += 1
    while i1 > i0 and occ.near_any(pts[i1 - 1]):
        i1 -= 1
    return pts[i0:i1], sc[i0:i1]


def _drop_shadows(traces: list, scores: list, width_px: float, min_sep: float = 0.0, array_only: bool = False) -> list:
    """Indices of traces kept: a trace with most of its points within SHADOW_NEAR widths of a stronger one, parallel
    (within 20 deg), scoring under SHADOW_RATIO x its median, is a side lobe (filament._drop_shadows in 3D). With
    min_sep > 0 such a trace is a side lobe only when it runs closer than min_sep widths to the stronger one (the
    median distance of its close parallel points): a neighbour in a packed array is kept, and the threshold decides it
    by its own score. With array_only that holds only in a regular array (`_array_beyond`): a third parallel trace on
    the far side of the weaker one, its gap within ARRAY_TOL of the pair's, and the weaker one not a side lobe of it
    too - two unequal walls of one hollow tube, 0.8-1 widths apart, stay one filament (see ARRAY_TOL for when not)."""
    from scipy.spatial import cKDTree
    med = [float(np.median(s)) if len(s) else -np.inf for s in scores]
    dirs = []
    for t in traces:
        d = np.gradient(t, axis=0) if len(t) > 1 else np.ones_like(t)
        dirs.append(d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9))
    trees = {}

    def tree(j):
        if j not in trees:
            trees[j] = cKDTree(traces[j])
        return trees[j]

    def across(i, j):
        """i's close points parallel to j: their offsets from j across j's axis (k, 3), or an empty array."""
        dist, nn = tree(j).query(traces[i])
        cp = (dist <= SHADOW_NEAR * width_px) & (np.abs(np.einsum("ij,ij->i", dirs[i], dirs[j][nn]))
                                                 >= math.cos(math.radians(20)))
        v = traces[i][cp] - traces[j][nn[cp]]
        u = dirs[j][nn[cp]]
        return v - np.einsum("ij,ij->i", v, u)[:, None] * u, float(np.mean(cp))

    def array_beyond(i, j, v_ij):
        """A parallel trace beyond i (away from j) at a gap within ARRAY_TOL of i - j's, i not its side lobe."""
        n = np.median(v_ij, axis=0)
        s = float(np.linalg.norm(n))
        if s <= 0:
            return False
        n = n / s
        for k in range(len(traces)):
            if k in (i, j) or len(traces[k]) < 2:
                continue
            v, share = across(k, i)
            if share <= 0.5 or not len(v):
                continue
            o = float(np.median(v @ n))                      # signed: > 0 = on the far side of i from j
            if o > 0 and abs(o - s) <= ARRAY_TOL * s and not med[i] < SHADOW_RATIO * med[k]:
                return True
        return False

    order = np.argsort(med)[::-1]
    kept = []
    for i in order:
        shadow = False
        for j in kept:
            v, share = across(i, j)
            d = float(np.median(np.linalg.norm(v, axis=1))) if len(v) else None
            if min_sep > 0 and d is not None and d >= min_sep * width_px and (not array_only or array_beyond(i, j, v)):
                continue
            if share > 0.5 and med[i] < SHADOW_RATIO * med[j]:
                shadow = True
                break
        if not shadow:
            kept.append(i)
    return sorted(kept)


def sheet_ratio(F: Field, P: np.ndarray, D: np.ndarray, n_dirs: int = 8, max_move_elev_deg: float = 90.0) -> np.ndarray:
    """Per point (P (m, 3), direction D (m, 3)) the share of its short-bar score a line along D keeps when moved
    across D by each of SHEET_STEPS widths to one side, along one of n_dirs directions perpendicular to D (the
    worst move, the best side and direction): ~1 on a sheet that contains D (a membrane; a filament the missing wedge
    smeared into a sheet along z, whose height is not in the data), ~0.1 on a filament (the moves leave it on every
    side; a membrane it lies on keeps it only if the membrane carries most of its score)."""
    P, D = np.asarray(P, np.float64).reshape(-1, 3), np.asarray(D, np.float64).reshape(-1, 3)
    m = len(P)
    if not m:
        return np.zeros(0)
    here = np.maximum(F.raw(P, D, SHORT_WIDTHS * F.w, centred=True), 1e-9)
    E = np.array([_perp(d) for d in D])                                        # (m, 2, 3)
    best = np.zeros(m)
    zmax = math.sin(math.radians(max_move_elev_deg)) + 1e-6
    for j in range(n_dirs):
        ang = math.pi * j / n_dirs
        e = math.cos(ang) * E[:, 0] + math.sin(ang) * E[:, 1]
        use = np.abs(e[:, 2]) <= zmax
        if not use.any():
            continue
        for sgn in (1.0, -1.0):
            t = sgn * np.asarray(SHEET_STEPS) * F.w
            Q = (P[:, None, :] + t[None, :, None] * e[:, None, :]).reshape(-1, 3)
            v = F.raw(Q, np.repeat(D, len(t), 0), SHORT_WIDTHS * F.w, centred=True).reshape(m, len(t))
            best = np.where(use, np.maximum(best, v.min(1) / here), best)
    return best


def _off_sheets(F: Field, P: np.ndarray, sc: np.ndarray, min_len_px: float, rejected: Occupancy,
                move_elev_deg: float = 90.0) -> list:
    """The pieces of a trace that are not on a sheet (`sheet_ratio` >= SHEET_RATIO, tested every width; a sheet
    stretch is at least two widths long, so one noisy test does not cut a filament), each at least min_len_px long
    and with a median ratio below PIECE_RATIO (the gaps between a vesicle rim's sheet stretches are not lines); the
    sheet stretches go to `rejected` (seeds near them are not traced again)."""
    k = max(1, int(round(1.0 / STEP_FRAC)))
    D = np.gradient(P, axis=0)[::k]
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
    r = sheet_ratio(F, P[::k], D, max_move_elev_deg=move_elev_deg)
    on = r >= SHEET_RATIO
    on = on & (np.r_[on[1:], False] | np.r_[False, on[:-1]])          # stretches of >= 2 tests
    if not on.any() and np.median(r) < PIECE_RATIO:
        return [(P, sc)]
    full = np.repeat(on, k)[:len(P)]
    out = []
    edges = np.flatnonzero(np.diff(np.r_[0, (~full).astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= 2 and float(np.sum(np.linalg.norm(np.diff(P[a:b], axis=0), axis=1))) >= min_len_px \
                and np.median(r[a // k:(b - 1) // k + 1]) < PIECE_RATIO:
            out.append((P[a:b], sc[a:b]))
    edges = np.flatnonzero(np.diff(np.r_[0, full.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        rejected.add(P[a:b])
    return out


def default_beams(max_tilt_deg: float = 60.0, step_deg: float = 3.0) -> np.ndarray:
    """Beam directions (T, 3) (x, y, z) of a tilt series about y from -max_tilt_deg to +max_tilt_deg (the tomogram
    frame of tomo_reconstruct / RELION 5: the specimen's tilt axis is y)."""
    t = np.radians(np.arange(-max_tilt_deg, max_tilt_deg + 1e-6, step_deg))
    return np.c_[np.sin(t), np.zeros_like(t), np.cos(t)]


def wedge_cover_deg(D: np.ndarray, beams: np.ndarray) -> np.ndarray:
    """Per direction D (m, 3) the angle (deg, of 180) over which the tilts measure the plane across it: tilt t fills
    the central plane perpendicular to its beam n_t, which meets the plane across D along n_t x D; the cover is 180
    less the largest gap between those directions. A filament's cross-section is resolved in the directions covered
    and smeared along the others (along x, perpendicular to the tilt axis y: every n_t x D is y, cover 0)."""
    D = np.asarray(D, np.float64).reshape(-1, 3)
    B = np.asarray(beams, np.float64).reshape(-1, 3)
    out = np.zeros(len(D))
    for i, d in enumerate(D):
        e1, e2 = _perp(d / max(np.linalg.norm(d), 1e-12))
        u = np.cross(B, d)
        n = np.linalg.norm(u, axis=1)
        u = u[n > 1e-6]
        if len(u) < 2:
            continue
        a = np.sort(np.mod(np.degrees(np.arctan2(u @ e2, u @ e1)), 180.0))
        out[i] = 180.0 - float(np.max(np.diff(np.r_[a, a[0] + 180.0])))
    return out


@dataclass
class Traced:
    """Filaments of one tomogram: smoothed traces (voxel x, y, z), each point's short-bar z, the filament's score
    (median z), and counts for the log."""
    traces: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    score: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cover: np.ndarray = field(default_factory=lambda: np.zeros(0))    # median wedge_cover_deg of each trace
    width_px: float = 0.0
    stats: dict = field(default_factory=dict)


def elevation_deg(pts: np.ndarray) -> float:
    """Angle of a trace's principal direction out of the xy plane (the specimen plane)."""
    q = np.asarray(pts, np.float64)
    if len(q) < 2:
        return 0.0
    v = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]
    return math.degrees(math.asin(min(1.0, abs(float(v[2])))))


def sheet_test_for(sheet: str | None, bundles: bool) -> str:
    """The sheet test a trace uses: sheet as given (one of SHEET_TESTS), or for None / "auto" the default rule - "plane"
    with bundles, else "full". The specimen plane is the tomogram's xy plane and "plane" moves at most
    BUNDLE_MOVE_ELEV (40 deg) out of it: a membrane tilted further than that from xy is no longer caught, so a lamella
    tilted that far needs a tomogram turned onto the lamella first."""
    t = ("plane" if bundles else "full") if sheet in (None, "", "auto") else str(sheet)
    if t not in SHEET_TESTS:
        raise ValueError(f"sheet test {sheet!r}: auto or one of {', '.join(SHEET_TESTS)}")
    return t


def seed_z_for(z_seed: float | None, bundles: bool) -> float:
    """The seeds' z: z_seed as given, or for None / 0 the default rule - BUNDLE_SEED_Z with bundles, else SEED_Z. A given
    value below LOW_Z (where a trace stops) is refused: such a seed would start a trace that ends at once."""
    if z_seed is None or float(z_seed) == 0.0:
        return BUNDLE_SEED_Z if bundles else SEED_Z
    z = float(z_seed)
    if not z >= LOW_Z:
        raise ValueError(f"seed z {z_seed}: at least {LOW_Z:g} (where a trace stops), or 0 for the default "
                         f"({SEED_Z:g}; {BUNDLE_SEED_Z:g} with dense bundles)")
    return z


def trace_field(F: Field, max_bend_deg: float = 20.0, min_len_px: float | None = None, z_seed: float = SEED_Z,
                z_low: float = LOW_Z, max_elev_deg: float = MAX_ELEV_DEG, beams=None, bundles: bool = False,
                log=None, sheet: str | None = None) -> Traced:
    """Filaments traced on a Field (see the module docstring); beams: the tilts' beam directions in the tomogram
    frame (default_beams: +-60 deg about y); bundles: the sheet test moves only near the specimen plane
    (BUNDLE_MOVE_ELEV); sheet: the sheet test, one of SHEET_TESTS (None: "plane" with bundles, else "full"). Flat
    tubes side by side with others stacked above them in a thick specimen read as a sheet when the test moves out of
    the plane (the missing wedge joins the layers along z): "plane" or "off" keeps them, and "off" also keeps
    membranes lying in the plane."""
    sheet = sheet_test_for(sheet, bundles)
    w = F.w
    beams = default_beams() if beams is None else np.asarray(beams, np.float64)
    no_z = 0
    covers = []
    occ = Occupancy(SAME_FRAC * w)
    S = seeds(F, z_seed)
    raw, raw_sc = [], []
    stops = {}
    steep = 0
    rejected = Occupancy(SAME_FRAC * w)
    sin_max = math.sin(math.radians(min(90.0, max_elev_deg)))
    for x, y, zv, s in S:
        p0 = np.array([x, y, zv])
        d0 = F.axis(p0)[0]
        if max_elev_deg < 90 and abs(d0[2]) > sin_max:
            continue
        if occ.similar(p0, d0) or occ.near_any(p0) or rejected.near_any(p0):
            continue
        why = []
        P, sc = _follow(F, p0, d0, occ, max_bend_deg, why, z_low)
        for r in why:
            stops[r] = stops.get(r, 0) + 1
        P, sc = _trim_weak(P, sc, STEP_FRAC * w, w)
        P, sc = _trim_near(P, sc, occ)
        if len(P) < 2:
            continue
        length = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        if length < (MIN_WIDTHS * w if min_len_px is None else min_len_px):
            continue
        pieces = [(P, sc)] if sheet == "off" else \
            _off_sheets(F, P, sc, min_len_px if min_len_px is not None else MIN_WIDTHS * w, rejected,
                        BUNDLE_MOVE_ELEV if sheet == "plane" else 90.0)
        for P, sc in pieces:
            if max_elev_deg < 90 and elevation_deg(P) > max_elev_deg:
                steep += 1
                continue
            k = max(1, int(round(1.0 / STEP_FRAC)))
            Dp = np.gradient(P, axis=0)[::k]
            cover = float(np.median(wedge_cover_deg(Dp, beams)))
            if cover < MIN_COVER_DEG:
                no_z += 1
                rejected.add(P)
                continue
            occ.add(P)
            raw.append(P)
            raw_sc.append(sc)
            covers.append(cover)
    kept = _drop_shadows(raw, raw_sc, w) if raw else []
    out = Traced(width_px=w)
    for i in kept:
        out.traces.append(smooth(raw[i], w, STEP_FRAC * w))
        out.scores.append(raw_sc[i])
    out.score = np.array([float(np.median(s)) for s in out.scores])
    out.cover = np.array([covers[i] for i in kept])
    sheets = rejected.runs - no_z
    out.stats = dict(seeds=int(len(S)), traced=len(raw), side_lobes=len(raw) - len(kept), steep=steep, sheets=sheets,
                     no_height=no_z, stops=stops)
    if log is not None:
        log(f"  {len(S)} seeds, {len(raw)} filaments traced; dropped: {len(raw) - len(kept)} side lobes, {sheets} on "
            f"sheets, {steep} steeper than {max_elev_deg:g} deg, {no_z} across the tilt axis (no height in the data)")
    return out


# ------------------------------------------------------------------------------------------------ segments
def segments(trace: np.ndarray, step_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Segment centres every step_px along a smoothed trace (n, 3) and the unit direction there."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(trace, axis=0), axis=1))]
    if d[-1] <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    n = int(math.floor(d[-1] / step_px)) + 1
    s = (d[-1] - (n - 1) * step_px) / 2 + step_px * np.arange(n)             # centred on the trace
    P = np.stack([np.interp(s, d, trace[:, i]) for i in range(3)], 1)
    g = np.gradient(trace, axis=0)
    g = np.stack([np.interp(s, d, g[:, i]) for i in range(3)], 1)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    return P, g


def axis_poses(z_dirs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """RELION subtomogram angles (n, 3) whose frame has its z axis along z_dirs (unit, (x, y, z) in the tomogram), a
    random angle about it, turned +90 deg about y (tomo_pick.sphere_poses' construction): with the particle pose
    (0, 90, 0), Ms Mp e_z = z_dirs."""
    from .tomo_pick import euler
    z = np.asarray(z_dirs, np.float64).reshape(-1, 3)
    n = len(z)
    if not n:
        return np.zeros((0, 3), np.float32)
    from .tomogeom import oriented_poses
    return oriented_poses(z, rng.uniform(0, 360, n))


def touching_groups(X: np.ndarray, fid: np.ndarray, link_a: float) -> np.ndarray:
    """Group id (n,) per pick: objects (fid) whose picks come within link_a of each other's form one group (its id:
    the least object id in it)."""
    from scipy.spatial import cKDTree
    X = np.asarray(X, np.float64)
    fid = np.asarray(fid, np.int64)
    ids = np.unique(fid)
    parent = {int(i): int(i) for i in ids}

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    if len(X) > 1 and len(ids) > 1:
        for a, b in cKDTree(X).query_pairs(link_a, output_type="ndarray"):
            ra, rb = root(int(fid[a])), root(int(fid[b]))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return np.array([root(int(f)) for f in fid], np.int64)


# Does a cut need a gap? Boxes of 32 px of pure noise every 2 / 4 / 8 / 16 px along a line (200 boxes, one
# orientation - every overlap is shared density; 40 trials), the mean FSC of the two halves' averages over shells
# 4 - 14 in a soft sphere: cut in the middle with no gap -0.009 / -0.010 / -0.009 / +0.002, with a gap of one box
# -0.007 / -0.009 / -0.010 / +0.001 (standard errors 0.004 - 0.011: the same), where alternating boxes read +0.136
# / -0.061 / +0.006 / 0.000 and random halves -0.034 / -0.042 / +0.005 / +0.005 (shared noise, its sign set by the
# step). So the cut has no gap and drops no pick.
CUT_EVIDENCE = "a contiguous cut: half maps of pure noise correlate as with a gap of one box (within 0.002, s.e. 0.01)"
CUT_RATIO = 0.5        # cut_for_balance: a job's smaller half set below this x the larger one has an object cut
#                        (tomo_extract.HALF_WARN_RATIO: the halves TomoExtract warns about)
CUT_MIN = 8            # ... an object of fewer kept picks than this is not cut
CUT_MAX = 8            # ... at most this many objects of a job are cut


def balance_tables(tables: dict, link_a: float, start=(0.0, 0.0), names: dict | None = None, obj: dict | None = None,
                   log=None) -> list:
    """cut_for_balance on a job's picks tables {series: columns (x_a, y_a, z_a, sphere, subset, keep)}, their subset
    columns changed in place (obj {series: object ids}: instead of the sphere column); logs each cut. Returns the
    cuts with the series' key (and name)."""
    keys = [k for k in tables if len(tables[k]["x_a"])]
    ser = []
    for k in keys:
        c = tables[k]
        c["subset"] = np.array(c["subset"], np.int8)
        ser.append((np.c_[c["x_a"], c["y_a"], c["z_a"]].astype(np.float64),
                    np.asarray(c["sphere"] if obj is None else obj[k], np.int64), c["subset"],
                    np.asarray(c["keep"], bool)))
    cuts = cut_for_balance(ser, link_a, start)
    for c in cuts:
        k = keys[c["series"]]
        c["series"] = (names or {}).get(k, k)
        if log is not None:
            log(f"[halves] {c['series']}: one object holds {c['picks']:,} picks and whole objects cannot balance the "
                f"half sets: cut in two across its long axis, {c['moved']:,} picks to the other half set")
    return cuts


def cut_for_balance(series: list, link_a: float, start=(0.0, 0.0), ratio: float = CUT_RATIO) -> list:
    """The half sets of a job whose whole objects cannot balance them (one filament, one membrane or one bundle holds
    most of the picks: by filament_halves all of it is in one half and the other half set is empty or small). series:
    [(X (n, 3) Å, object id (n,), half (n,) int8 1 / 2 - changed in place, keep (n,) bool)] per tilt series; start:
    kept picks other series of the job hold in the two halves. While the smaller half holds less than ratio x the
    larger: the largest group of touching objects (touching_groups) in the larger half is cut in two across its long
    axis (the first principal axis of its picks) and the far part - as many kept picks as bring the halves level, at
    most half of the group - goes to the other half set. The parts are contiguous, so only picks within a box of the
    cut have a neighbour in the other half set (as tomo_pick.split_dominant cuts a sphere that holds most of a
    series): measured on boxes of pure noise along a line, the half maps of a contiguous cut correlate no more than
    those of a cut with a gap of one box, where alternating or random halves of the same boxes correlate strongly
    (CUT_EVIDENCE). Returns [dict(series (index), group, picks, moved)] of the cuts."""
    tot = [float(start[0]), float(start[1])]
    grps = []
    for X, obj, half, keep in series:
        grps.append(touching_groups(X, obj, link_a) if len(obj) else np.zeros(0, np.int64))
        for h in (0, 1):
            tot[h] += float(np.sum(np.asarray(keep, bool) & (np.asarray(half) == h + 1)))
    cuts, done = [], set()
    while len(cuts) < CUT_MAX and min(tot) < ratio * max(tot):
        big = int(tot[1] > tot[0])
        best = None                                          # (kept picks, series, group) of the larger half
        for i, ((X, obj, half, keep), grp) in enumerate(zip(series, grps)):
            k = np.asarray(keep, bool) & (np.asarray(half) == big + 1)
            if not k.any():
                continue
            g, c = np.unique(grp[k], return_counts=True)
            for gi, ci in zip(g.tolist(), c.tolist()):
                if (i, gi) not in done and (best is None or ci > best[0]):
                    best = (ci, i, gi)
        if best is None or best[0] < CUT_MIN:
            break
        n_g, i, gi = best
        done.add((i, gi))
        X, obj, half, keep = series[i]
        idx = np.flatnonzero((grps[i] == gi) & (np.asarray(half) == big + 1))
        P = np.asarray(X, np.float64)[idx]
        P = P - P.mean(0)
        ax = np.linalg.svd(P, full_matrices=False)[2][0]
        order = idx[np.argsort(P @ ax, kind="stable")]
        kept = np.cumsum(np.asarray(keep, bool)[order][::-1])[::-1]     # kept picks from each position to the far end
        want = min(n_g // 2, int(round((tot[big] - tot[1 - big]) / 2)))
        if want < 1:
            break
        at = int(np.searchsorted(-kept, -want, side="left"))           # the first position with <= want kept from it on
        at = min(max(at, 1), len(order) - 1)
        far = order[at:]
        moved = int(np.sum(np.asarray(keep, bool)[far]))
        half[far] = 2 - big                                            # (the other half's number: 1 or 2)
        tot[big] -= moved
        tot[1 - big] += moved
        cuts.append(dict(series=i, group=int(gi), picks=int(n_g), moved=moved))
    return cuts


def filament_halves(X: np.ndarray, fid: np.ndarray, link_a: float, weight=None, start: list | None = None) -> np.ndarray:
    """Half sets (1 / 2) of filament segments (X (n, 3) Å, filament id per segment): filaments whose segments come
    within link_a of each other's (crossing, touching) form one group, every group in one half - the larger groups
    first, each to the half with less so far (tomo_pick.sphere_halves' balance), size = the sum of weight (default 1
    per segment; filament_picks: the kept ones, so the halves balance what is extracted). start: [half 1, half 2]
    sizes the job's earlier tilt series already put into the halves, updated in place - a job gives the same list to
    every series, so the balance is the job's: with each series balanced alone the largest group of every series went
    to half 1 (one membrane, sphere or bundle per tomogram: every particle of the job in half 1, none in half 2)."""
    wt = np.ones(len(fid)) if weight is None else np.asarray(weight, np.float64)
    grp = touching_groups(X, fid, link_a)
    g, inv = np.unique(grp, return_inverse=True)
    size = np.bincount(inv, weights=wt, minlength=len(g))
    cnt = np.bincount(inv, minlength=len(g))
    out = np.zeros(len(grp), np.int8)
    tot = [0.0, 0.0] if start is None else start
    for k in np.lexsort((g, -cnt, -size)):
        h = int(tot[1] < tot[0])
        out[inv == k] = h + 1
        tot[h] += float(size[k])
    return out


def null_field(vol, apix: float, width_a: float, polarity: str = "dark", norm=None, dev=None, seed: int = 0,
               scales=None, max_elev_deg: float = MAX_ELEV_DEG, crop: int | None = None) -> "Field":
    """The Field of a phase-randomised copy of the tomogram's centre (membranes.central_crop, clipped as the line
    measure sees it, so gold beads do not lend it their power), measured in the tomogram's own units (scales): the
    same amplitude spectrum - filaments' power included - without their continuity. Its bars give the scores' null
    (`Field.stats`) and its traces the auto threshold."""
    from .membranes import NULL_CROP, central_crop, phase_randomised, robust_scale
    v = vol.detach().float().cpu().numpy() if torch.is_tensor(vol) else vol
    med, sd = norm or robust_scale(v)
    c = (central_crop(v, crop or NULL_CROP) - med) / sd
    c = np.clip(c * (-1.0 if polarity == "dark" else 1.0), -CLIP, CLIP)
    L, A, _ = line_response(phase_randomised(c, seed), apix, width_a, "bright", gold_sd=0.0, dev=dev, norm=(0.0, 1.0),
                            scales=scales, max_elev_deg=max_elev_deg)
    w = width_a / apix
    return Field(L, A, w, seed=seed, margin_px=0.5 * w)


def trace_filaments(tomo, width_a: float, max_bend_deg: float = 20.0, min_length_a: float = 0.0,
                    polarity: str = "dark", margin_a: float = 0.0, dev=None, seed: int = 0, log=None,
                    null: bool = True, max_elev_deg: float = MAX_ELEV_DEG, beams=None, bundles: bool = False,
                    z_seed: float | None = None, sheet: str | None = None) -> Traced:
    """Filaments of a tomogram (tomo_pick.Tomogram): line measure, Field scored against the null (a phase-randomised
    copy; null=False: the tomogram's own bars), traces (voxel coordinates of tomo). The null's own traces (scored the
    same way) are in stats["null_scores"], the share of the tomogram's volume it covers in
    stats["null_volume_share"]. beams: the tilts' beam directions (wedge_cover_deg); bundles: dense bundles (the sheet
    test within the specimen plane, BUNDLE_MOVE_ELEV; seeds from BUNDLE_SEED_Z); z_seed: the seeds' z (None: SEED_Z,
    or BUNDLE_SEED_Z with bundles); sheet: the sheet test (trace_field; None: "plane" with bundles, else "full")."""
    from .membranes import robust_scale
    a = float(np.mean(tomo.apix))
    dev = dev or tomo.data.device
    v = tomo.data.detach().float().cpu().numpy() if torch.is_tensor(tomo.data) else tomo.data
    norm = robust_scale(v)
    L, A, scales = line_response(tomo.data, a, width_a, polarity, dev=dev, norm=norm, max_elev_deg=max_elev_deg,
                                 log=log)
    w = width_a / a
    z_seed = seed_z_for(z_seed, bundles)
    min_len = (min_length_a / a) if min_length_a > 0 else None
    N = null_field(v, a, width_a, polarity, norm, dev, seed, scales, max_elev_deg) if null else None
    F = Field(L, A, w, seed=seed, margin_px=max(0.5 * w, margin_a / a), stats=N.stats if N is not None else None)
    out = trace_field(F, max_bend_deg, min_len, z_seed, max_elev_deg=max_elev_deg, beams=beams, bundles=bundles,
                      log=log, sheet=sheet)
    out.stats.update(bar=[round(x, 6) for x in F.stats["bar"]], short=[round(x, 6) for x in F.stats["short"]])
    if N is not None:
        nt = trace_field(N, max_bend_deg, min_len, z_seed, max_elev_deg=max_elev_deg, beams=beams, bundles=bundles,
                         sheet=sheet)
        out.stats.update(null_scores=[round(float(x), 2) for x in nt.score],
                         null_volume_share=round(float(np.prod(N.shape)) / float(np.prod(F.shape)), 4))
    return out


def auto_threshold(null_scores, volume_ratio: float, floor: float = KEEP_Z) -> float:
    """The filament score expected to be exceeded by about one filament of the null in a volume the tomogram's size:
    the null's trace scores s (traced in a phase-randomised copy of volume_ratio x the tomogram's volume) with an
    exponential tail above their minimum s0 (scale b = mean(s - s0)), t = s0 + b ln(n / volume_ratio); at least floor
    and, when the copy is as large as the tomogram, above its best trace."""
    s = np.sort(np.asarray(null_scores, np.float64))
    if not len(s):
        return float(floor)
    r = min(1.0, max(float(volume_ratio), 1e-6))
    s0 = float(s[0])
    b = max(float(np.mean(s - s0)), 0.25)
    t = s0 + b * math.log(max(len(s) / r, 1.0))
    if r >= 1.0:
        t = max(t, float(s[-1]) + 1e-3)
    return float(max(floor, t))


def filament_picks(name: str, tomo, fil: Traced, step_a: float, first_id: int = 0, threshold: float | None = None,
                   seed: int = 0, link: float = LINK, half_start: list | None = None) -> tuple[dict, float, dict]:
    """The picks table (tomo_pick.picks_table columns) of a tomogram's filaments: segments every step_a, the
    filament's score on every segment, filament id first_id + i in the object column `sphere`, half sets by group
    of touching filaments, subtomogram poses along the filaments and priors (tilt 90, psi 0); keep = the filament's
    score >= threshold (None: KEEP_Z). Returns (columns, threshold, info) - info as tomo_pick._keep_series'."""
    from .tomo_pick import picks_table
    a = float(np.mean(tomo.apix))
    rng = np.random.default_rng(seed)
    Xs, Ds, sc, fid = [], [], [], []
    for i, (t, s) in enumerate(zip(fil.traces, fil.score)):
        P, D = segments(t, step_a / a)
        if not len(P):
            continue
        idx = np.c_[P[:, 2], P[:, 1], P[:, 0]]                                  # (z, y, x) voxels
        Xs.append(tomo.to_angstrom(idx))
        Ds.append(D)
        sc.append(np.full(len(P), s, np.float32))
        fid.append(np.full(len(P), first_id + i, np.int32))
    if not Xs:
        cols = picks_table(name, np.zeros((0, 3)), np.zeros(0))
        th = KEEP_Z if threshold is None else float(threshold)
        return cols, th, dict(candidates=0, above=0, picks=0, threshold=th, how="auto" if threshold is None
                              else "given", filaments=len(fil.traces), filaments_kept=0)
    X, D, sc, fid = np.concatenate(Xs), np.concatenate(Ds), np.concatenate(sc), np.concatenate(fid)
    n = len(X)
    th = KEEP_Z if threshold is None else float(threshold)
    keep = sc >= th
    sub = axis_poses(D, rng)
    half = filament_halves(X, fid, link * fil.width_px * a, keep, start=half_start)   # (the job's balance so far)
    cols = picks_table(name, X, sc, sub, np.tile([0.0, 90.0, 0.0], (n, 1)), np.tile([90.0, 0.0], (n, 1)), fid, half,
                       salt="filament")
    cols["keep"] = keep
    nf = len(fil.traces)
    nk = int(np.sum(fil.score >= th))
    return cols, th, dict(candidates=n, above=int(keep.sum()), picks=int(keep.sum()), threshold=th,
                          how="auto" if threshold is None else "given", filaments=nf, filaments_kept=nk)
