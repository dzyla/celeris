# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filament picking: tracing filaments on a micrograph and placing helical segments along them.

Three ways to the same segments (picks-table columns below; Extract, helical Refine3D, the RELION export and the
gold-standard halves by filament read them alike):
    tracing     filament_candidates (a Pick job with filament_width_a): the bar tracer below
    by hand     filamentpick.py (FilamentPick job): clicked start / bend points / end -> curve() -> segments_along()
    network     filamentnet.py (FilamentNet job): a U-Net's axis probability traced by trace_stack, as the bar score

The micrograph, with its slow variation taken out (flatten: a mean step between opposite edges otherwise wrapped
around into a strong straight 'filament' along a border), is prepared as for particle picking (picking.prepare:
Fourier-binned to ~width / 10 per pixel, phase-flipped with its CTF, white protein, band-passed around the filament
width), weighted by |CTF| once more (the matched filter) and low-passed to the bar's scale, then correlated (zero-padded:
no wrap-around at the edges) with an oriented bar at n_angles in-plane angles over 180 deg: a solid-cylinder profile
across (width_a), length_a (4 widths) along, zero mean and unit norm in its window. Each half of the bar is scored on
its own and the position's score is sqrt(2) x the smaller (a bar centred beside a filament and crossing it with one end
does not score), in units of the micrograph's typical local noise (not each position's own variance: a filament's
contrast raises it and the score then peaks on a halo beside the filament), then as a robust z over the micrograph
(median, 1.4826 MAD of the best-angle score). trace_stack works orientation by orientation: seeds are the local maxima
of the score over position and angle >= SEED_Z (seeds_3d: two filaments crossing at one pixel are two seeds at their
own angles); from each, the filament is followed in both directions in steps of a quarter width: at each step the bar
scores at angles within max_bend_deg (per width, also over the last width as a whole) of the current direction and at
offsets across it (up to 0.4 width, parabolic peak) choose the next point - straight on unless turning scores
clearly better -, so a crossing filament at another angle is not taken, until the score stays below LOW_Z for more than
a width, the trace leaves the micrograph's real area (less edge_a, half a width), or it runs into a filament already
traced at a similar angle (Occupancy: within half a width and SAME_DEG of a traced filament's own direction - a
filament crossing it at 30 deg or more, or running beside it a width away, is free; the old tracer blocked a whole
width around every trace at any angle within 30 deg, so side-by-side and shallow-crossing filaments were never traced). Its ends are then continued to the
filament's ends (_extend_halves: the half bar ahead still overlaps the filament where the trace stopped, its score is
linear in that overlap). Ends of a trace within half a width of an earlier trace are trimmed, traces shorter than
min_length_a or lying on earlier ones (OWN_WIDTHS) dropped, and traces running within 2 widths of a
stronger one at under 0.6 of its score, each scored at
its own direction (side lobes of the CTF-filtered image), dropped. Each trace is smoothed
(Gaussian along its length, sigma = one width, ends kept by point reflection) and segment centres are placed every
step_a along it (RELION's inter-box distance; usually a whole number of rises, or ~10-30 % of the box), each with:
    psi_prior_deg   RELION's _rlnAnglePsiPrior: the in-plane angle at which the map's z axis (the helical axis)
                    projects along the filament - image = A @ volume with A = euler(rot, 90, psi) puts the axis at
                    (-cos psi, sin psi) (x = column, y = row), so psi = atan2(dy, -dx) of the trace direction
                    (psi_from_direction). The trace direction is arbitrary, so the polarity is not known: refinement
                    tries psi and psi + 180 (RELION's psi flip ratio 0.5) and keeps one polarity per filament.
    filament_id     1-based within the micrograph (RELION's _rlnHelicalTubeID).
    track_len_a     distance along the filament from its first segment (_rlnHelicalTrackLengthAngst).
    bend_deg        change of direction over one step_a (sharply bent segments can be dropped).
    score           the filament's score (median of its segments' seg_score): every traced filament is a candidate
                    and a threshold keeps or drops whole filaments (select, the Pick page, pipeline.rethreshold).
    seg_score       the segment's own score; edge: the share of its filament's length that looks like a step edge
                    (flank_asymmetry on edge_image: carbon / ice edges; > MAX_EDGE not kept).

    fc = filament_candidates(mic, apix, width_a=100, step_a=44, ctf=fit, optics=optics)
    keep = select(fc)                                   # filaments scoring >= KEEP_Z, not edges, not in thick ice
    cols = fc.columns()                                 # the Pick job's picks table columns

TMV (EMPIAR-13339, 236 micrographs, vs the 10,948 segments of a 2.32 A helical refinement made from the old tracer's
picks, within half a 28 A step; scripts/filament_eval.py): the old tracer (stopped a width and more short of every end
and edge, never traced a filament crossing a traced one) 13,360 segments; this one 17,879 (recall of the refined set
0.98); of its 5,629 segments beyond the refined set 86 % fall in TMV 2D classes (K = 30, 8 A; the refined set's own
98.6 %): filaments the old tracer missed or cut short. 0.06 s per micrograph.

Gold standard: segments of one filament overlap and share noise-free signal, so all segments of a filament must be in
the same half set (half_sets), from extraction through refinement and post-processing; otherwise the FSC is inflated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy import ndimage

from . import gpu
from . import picking as pk
from .plotstyle import T, image_axes, norm_img, plt, themed, title, top
from .preprocess import _grid


def psi_from_direction(dx, dy):
    """psi prior (deg, (-180, 180]) of a filament running along (dx, dy) in the micrograph (x = column, y = row):
    the angle at which a side view (tilt 90) projects the map's z axis along it (see the module docstring)."""
    return np.degrees(np.arctan2(np.asarray(dy, np.float64), -np.asarray(dx, np.float64)))


def direction_from_psi(psi_deg):
    """Unit vector(s) (dx, dy) along which the helical axis projects at in-plane angle psi."""
    p = np.radians(np.asarray(psi_deg, np.float64))
    return np.stack([-np.cos(p), np.sin(p)], -1)


@dataclass
class FilamentCandidates(pk.Candidates):
    psi_prior_deg: np.ndarray | None = None     # (n,) see the module docstring
    filament_id: np.ndarray | None = None       # (n,) 1-based per micrograph
    track_len_a: np.ndarray | None = None       # (n,) A along the filament
    bend_deg: np.ndarray | None = None          # (n,) direction change over one step
    seg_score: np.ndarray | None = None         # (n,) the segment's own score (score: its filament's median of them)
    edge: np.ndarray | None = None              # (n,) share of its filament's length like an edge (flank_asymmetry)
    piece: np.ndarray | None = None             # (n,) the piece of its filament (0, 1, ... along it: cut_at_junk)
    traces: list = field(default_factory=list)  # per filament: smoothed polyline (m, 2) A
    thresholds: tuple = ()                      # (follow, seed) score thresholds used for tracing
    default_threshold: float = float("nan")     # the filament score select() keeps by default
    step_a: float = float("nan")                # the segment step the segments were placed at (A)

    def columns(self) -> dict:
        """The Pick job's picks-table columns (project.add_picks: xy_a, the features and the filament columns)."""
        out = dict(xy_a=self.xy_a, score=self.score, local_std=self.local_std, local_mean=self.local_mean,
                   psi_prior_deg=self.psi_prior_deg, filament_id=self.filament_id, track_len_a=self.track_len_a,
                   bend_deg=self.bend_deg)
        if self.seg_score is not None:
            out["seg_score"] = self.seg_score
        if self.edge is not None:
            out["edge"] = self.edge
        if self.piece is not None:
            out["piece"] = self.piece
        return out

    def subset(self, idx) -> "FilamentCandidates":
        """These segments only (e.g. select()'s), the traces of their filaments kept."""
        idx = np.asarray(idx, np.int64)
        f = lambda v: None if v is None else np.asarray(v)[idx]          # noqa: E731
        fids = np.unique(self.filament_id[idx]) if len(idx) else []
        return FilamentCandidates(self.xy_a[idx], self.score[idx], self.local_std[idx], self.local_mean[idx],
                                  self.work, None, psi_prior_deg=f(self.psi_prior_deg),
                                  filament_id=f(self.filament_id), track_len_a=f(self.track_len_a),
                                  bend_deg=f(self.bend_deg), seg_score=f(self.seg_score), edge=f(self.edge),
                                  piece=f(self.piece),
                                  traces=[self.traces[int(i) - 1] for i in fids if 0 < int(i) <= len(self.traces)],
                                  thresholds=self.thresholds, default_threshold=self.default_threshold,
                                  step_a=self.step_a)


def kernel_axes(size: int, step: float, angles_deg, dev) -> tuple:
    """The coordinates along (u) and across (v) a line at each angle, on a size x size kernel grid centred at
    size // 2 with pixels `step` apart: two (n, size, size) float32 tensors on dev. Computed in float64 on the CPU
    and a coordinate that is zero but for rounding set to zero: kernels with a hard edge at u = 0 (the half bars) are
    then the same on every device. Computed in float32 on the device, the pixels of the line across the centre fell
    on either side of u = 0 by the rounding of cos / sin and of the sum (fused on a GPU): at 45, 90 and 135 deg a
    GPU's half bars held other pixels than a CPU's, and the bar score of one prepared micrograph (the images equal to
    5e-6 of their standard deviation) differed by up to 1.5 x its standard deviation between the two (3 robust z;
    simulated filaments, 100 A wide at 10 A per pixel), with other seeds, trace ends and short traces as a result."""
    c = (np.arange(size, dtype=np.float64) - size // 2) * float(step)
    yy, xx = np.meshgrid(c, c, indexing="ij")
    a = np.deg2rad(np.asarray(angles_deg, np.float64))[:, None, None]
    u = xx * np.cos(a) + yy * np.sin(a)
    v = -xx * np.sin(a) + yy * np.cos(a)
    tiny = 1e-9 * max(float(np.abs(c).max()), float(step))
    u[np.abs(u) < tiny] = 0.0
    v[np.abs(v) < tiny] = 0.0
    return (torch.as_tensor(u, dtype=torch.float32, device=dev), torch.as_tensor(v, dtype=torch.float32, device=dev))


def bar_templates(width_a: float, length_a: float, wa: float, angles_deg: np.ndarray, size: int, dev,
                  half: int = 0) -> tuple:
    """Zero-mean, unit-norm bar templates (n, size, size), centred at size // 2, and their window size (pixels):
    a solid cylinder's projected profile across (width_a), flat along (length_a, soft ends), inside a window twice the
    width across. half +1 / -1: only the half of the bar ahead of / behind the centre (along the angle)."""
    u, v = kernel_axes(size, wa, angles_deg, dev)         # along the bar, across
    R = 0.5 * width_a
    prof = torch.sqrt((R * R - v * v).clamp_min(0)) / R
    along = torch.sigmoid((0.5 * length_a - u.abs()) / (0.1 * width_a))
    win = ((v.abs() <= width_a) & (u.abs() <= 0.5 * length_a + 0.2 * width_a)).float()
    if half:
        win = win * (half * u >= 0).float()
    t = prof * along * win
    nwin = win.sum((1, 2), keepdim=True)
    t = (t - (t * win).sum((1, 2), keepdim=True) / nwin) * win
    t = t / t.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None]
    return t, float(nwin.mean())


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return ndimage.map_coordinates(img, [np.asarray(y, np.float64), np.asarray(x, np.float64)], order=1, mode="nearest")


def _sin_chi(ny: int, nx: int, apix: float, du: float, dv: float, ang_deg: float, optics, dev,
             phase_deg: float = 0.0) -> torch.Tensor:
    """sin(chi) on an rfft2 grid, RELION convention (picking.ctf_sign without the sign); phase_deg: a phase plate's
    shift (the micrograph's phase_shift)."""
    ky, kx = _grid(ny, nx, apix, dev)
    s2 = ky * ky + kx * kx
    a = torch.atan2(ky.expand_as(s2), kx.expand_as(s2))
    df = 0.5 * (du + dv) + 0.5 * (du - dv) * torch.cos(2 * (a - math.radians(ang_deg)))
    lam, cs, q0 = optics.wavelength, optics.cs_mm * 1e7, optics.q0
    chi = math.pi * lam * df * s2 - 0.5 * math.pi * cs * lam ** 3 * s2 * s2 + math.atan(q0 / math.sqrt(1 - q0 * q0)) \
        + math.radians(phase_deg)
    return torch.sin(chi)


def ctf_weighted(img: torch.Tensor, wa: float, ctf, optics) -> torch.Tensor:
    """A phase-flipped image (picking.prepare) filtered once more by |CTF|: with the flip, the CTF applied twice (the
    matched filter for white noise - frequencies near the CTF's zeros hold noise only); unit standard deviation."""
    h, w = img.shape
    c = _sin_chi(h, w, wa, ctf.defocus_u, ctf.defocus_v, ctf.angle, optics, img.device,
                 phase_deg=float(getattr(ctf, "phase_shift", 0.0) or 0.0)).abs()
    out = torch.fft.irfft2(torch.fft.rfft2(img) * c, s=(h, w))
    return out / out.std().clamp_min(1e-12)


def _correlate(img: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Correlation of an image (h, w) with kernels (n, s, s) centred at s // 2: (n, h, w), out[y, x] = sum_u img[y + u]
    K[u]. The image is zero-padded by half a kernel first, so the score near an edge never wraps around to the other
    edge (a filament along the left edge scored with the right edge's pixels)."""
    h, w = img.shape
    s = K.shape[-1]
    p = s // 2 + 1
    H, W = h + 2 * p, w + 2 * p
    big = torch.zeros(H, W, device=img.device, dtype=torch.float32)
    big[p:p + h, p:p + w] = img
    Kb = torch.zeros(K.shape[0], H, W, device=img.device, dtype=torch.float32)
    Kb[:, :s, :s] = K
    Kb = torch.roll(Kb, (-(s // 2), -(s // 2)), dims=(-2, -1))
    out = torch.fft.irfft2(torch.fft.rfft2(big)[None] * torch.fft.rfft2(Kb).conj(), s=(H, W))
    return out[:, p:p + h, p:p + w]


def _lowpass(img: torch.Tensor, wa: float, sigma_a: float) -> torch.Tensor:
    h, w = img.shape
    ky, kx = _grid(h, w, wa, img.device)
    return torch.fft.irfft2(torch.fft.rfft2(img) * torch.exp(-2 * math.pi ** 2 * sigma_a ** 2 * (ky * ky + kx * kx)),
                            s=(h, w))


def _score_stack(img: torch.Tensor, wa: float, width_a: float, length_a: float, n_angles: int, halves: bool = True,
                 keep_halves: list | None = None):
    """Correlation of the image, low-passed to the bar's scale (Gaussian, sigma width / 8: a filament's texture is
    noise to a smooth bar), with the bar at every angle, normalised by the micrograph's typical local variance (the
    median over discs of the bar's half length): (n_angles, h, w), the angles (deg, [0, 180)) and the local variance
    map. Not normalised by each position's own variance, as the blob picker is: a filament's own contrast raised the
    variance on its axis, and the score peaked on a halo beside it (simulated filaments). halves: each half of the bar
    scored on its own, sqrt(2) x the smaller (a bar centred beside a filament and crossing it with one end does not
    score); False: the whole bar. keep_halves: a list that gets each half's own score (the half towards the angle,
    then the other), in the same units as the result / sqrt(2)."""
    dev, (h, w) = img.device, img.shape
    img = _lowpass(img, wa, width_a / 8)
    angles = np.arange(n_angles) * 180.0 / n_angles
    size = int(2 * math.ceil(0.6 * max(length_a, 2 * width_a) / wa) + 1)
    yy = (torch.arange(h, device=dev) - h // 2).float()[:, None] * wa
    xx = (torch.arange(w, device=dev) - w // 2).float()[None, :] * wa
    disc = ((yy * yy + xx * xx) <= (0.5 * max(length_a, 2 * width_a)) ** 2).float()
    nd = float(disc.sum())
    Fi = torch.fft.rfft2(img)
    mu = pk._conv(Fi, disc, (h, w)) / nd
    var = (pk._conv(torch.fft.rfft2(img * img), disc, (h, w)) / nd - mu * mu).clamp_min(1e-6)
    v0 = float(var.median())
    out = None
    for half in ((1, -1) if halves else (0,)):    # both halves of the bar must score: a bar that crosses a filament
        t, nwin = bar_templates(width_a, length_a, wa, angles, size, dev, half)   # with one end does not
        num = _correlate(img, t) / math.sqrt(v0 * nwin)
        if keep_halves is not None:
            keep_halves.append(num)
        out = num if out is None else torch.minimum(out, num)
    return out * (math.sqrt(2.0) if halves else 1.0), angles, var


def _robust(m: np.ndarray, e: int) -> tuple[float, float]:
    """Median and robust standard deviation (1.4826 MAD) of a map away from its edges (e px)."""
    core = m[e:m.shape[0] - e, e:m.shape[1] - e] if min(m.shape) > 4 * e else m
    med = float(np.median(core))
    return med, max(1.4826 * float(np.median(np.abs(core - med))), 1e-3)


def _in(p, bounds) -> bool:
    x0, x1, y0, y1 = bounds
    return x0 <= p[0] <= x1 and y0 <= p[1] <= y1


class Occupancy:
    """Where filaments have been traced, by direction: occ[a, y, x] is set within radius_px of a trace point whose
    direction is within tol_deg of angle bin a (n bins over 180 deg), near[y, x] within radius_px at any direction.
    A filament crossing a traced one at another angle is therefore free where they overlap, and a filament running
    beside a traced one (a width away, radius half a width) is free too: only a second trace of the same filament
    (or one merging into it) meets its own direction there."""

    def __init__(self, n_angles: int, shape: tuple, radius_px: float, tol_deg: float | None = None):
        self.na, (self.h, self.w) = n_angles, shape
        self.da = 180.0 / n_angles
        self.r = float(radius_px)
        self.tol = float(SAME_DEG if tol_deg is None else tol_deg)
        self.occ = np.zeros((n_angles, *shape), bool)
        self.near = np.zeros(shape, bool)

    def _bin(self, ang_deg: float) -> int:
        return int(round((ang_deg % 180.0) / self.da)) % self.na

    def similar(self, p, ang_deg: float) -> bool:
        """Is p within the radius of a trace running within tol of ang_deg?"""
        xi, yi = int(round(p[0])), int(round(p[1]))
        if not (0 <= xi < self.w and 0 <= yi < self.h):
            return False
        return bool(self.occ[self._bin(ang_deg), yi, xi])

    def near_any(self, pts: np.ndarray) -> np.ndarray:
        """Per point (m, 2) px: within the radius of any trace."""
        iy = np.clip(np.round(pts[:, 1]).astype(int), 0, self.h - 1)
        ix = np.clip(np.round(pts[:, 0]).astype(int), 0, self.w - 1)
        return self.near[iy, ix]

    def stamp(self, pts: np.ndarray):
        """Mark a trace (polyline px, x = column) at its local directions."""
        if len(pts) < 2:
            return
        d = np.gradient(np.asarray(pts, np.float64), axis=0)
        ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
        r = int(math.ceil(self.r))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = (yy * yy + xx * xx) <= self.r * self.r
        nb = int(math.floor(self.tol / self.da))
        for (x, y), a in zip(pts, ang):
            xi, yi = int(round(x)), int(round(y))
            y0, y1, x0, x1 = max(0, yi - r), min(self.h, yi + r + 1), max(0, xi - r), min(self.w, xi + r + 1)
            if y0 >= y1 or x0 >= x1:
                continue
            sub = disk[y0 - yi + r:y1 - yi + r, x0 - xi + r:x1 - xi + r]
            self.near[y0:y1, x0:x1] |= sub
            b = self._bin(a)
            for j in range(b - nb, b + nb + 1):
                self.occ[j % self.na, y0:y1, x0:x1] |= sub


def _similar_band(vis, p, ang_deg: float, tol: float = 30.0) -> bool:
    """Is p inside an earlier trace's band running at an angle within tol of ang_deg? vis: an Occupancy (its own
    tolerance), or an angle map (deg, -1 where no trace)."""
    if isinstance(vis, Occupancy):
        return vis.similar(p, ang_deg)
    h, w = vis.shape
    xi, yi = int(round(p[0])), int(round(p[1]))
    if not (0 <= xi < w and 0 <= yi < h):
        return False
    va = vis[yi, xi]
    return bool(va >= 0 and abs(((va - ang_deg) + 90) % 180 - 90) < tol)


def _trace(S: np.ndarray, angles: np.ndarray, seed, t_low: float, width_px: float, step_px: float,
           max_bend_deg: float, vis_ang, bounds, max_gap_px: float, a0: float | None = None,
           why: list | None = None, straight_tol: float = 0.0, bend_per_width: float | None = None) -> list:
    """Points (x, y) px followed from a seed (at angle a0, default its best) in both directions (see the module
    docstring). why: gets each half's stop reason and place ('edge', 'traced' - ran into a trace at a similar
    angle -, 'low', 'loop' - back on its own path). bend_per_width: the most the direction may change over one width (deg; the steps' own limit,
    max_bend_deg per step, is quantised by the stack's angles)."""
    na, h, w = S.shape
    kw = max(1, int(round(width_px / step_px)))
    da = 180.0 / na
    y0, x0 = seed
    if a0 is None:
        a0 = angles[int(np.argmax(S[:, y0, x0]))]
    nb = max(1, int(math.ceil(max_bend_deg / da)))
    # across: up to ACROSS x width each way per step (a filament a width away is not reached in one step)
    offs = np.linspace(-ACROSS * width_px, ACROSS * width_px, 9)
    halves = []
    # a closed curve (a ring, a vesicle rim scored as a filament) has no edge, no earlier trace (this trace is stamped
    # only when it ends) and no gap: the loop never ended. A trace stops when it comes back onto its own path - a
    # cell of half a width it was in more than 4 widths of steps ago (the other half: once past the seed's first 2
    # widths), in a similar direction ('loop') - and after max_steps whatever it meets (a spiral inside a ring of 3
    # widths never returns onto itself)
    own, n_own = {}, 0
    cell = max(1.0, SAME_FRAC * width_px)
    max_steps = int(4 * (h + w) / max(step_px, 1e-6)) + 1
    for sgn in (1.0, -1.0):
        p = np.array([x0, y0], np.float64)
        n_half = 0
        th = math.radians(a0) + (0 if sgn > 0 else math.pi)
        pts, gap, low_run, hist = [], 0.0, [], [th]
        while True:
            d = np.array([math.cos(th), math.sin(th)])
            nrm = np.array([-d[1], d[0]])
            q = p + step_px * d
            ia = int(round(math.degrees(th) / da)) % na
            cand = [(ia + j) % na for j in range(-nb, nb + 1)]
            qx, qy = q[0] + offs * nrm[0], q[1] + offs * nrm[1]
            per = []                                            # per candidate angle: (score, point)
            # every candidate angle's line across in one lookup (the angle index exact: bilinear in (y, x) only)
            sa = ndimage.map_coordinates(S, [np.repeat(np.asarray(cand, np.float64), len(offs)),
                                             np.tile(np.asarray(qy, np.float64), len(cand)),
                                             np.tile(np.asarray(qx, np.float64), len(cand))],
                                         order=1, mode="nearest").reshape(len(cand), len(offs))
            for j, s in zip(cand, sa):
                k = int(np.argmax(s))
                o = offs[k]
                if 0 < k < len(s) - 1:                          # the peak between the offsets (parabola)
                    dn = s[k - 1] - 2 * s[k] + s[k + 1]
                    if dn < -1e-12:
                        o += float(np.clip(0.5 * (s[k - 1] - s[k + 1]) / dn, -0.5, 0.5)) * (offs[1] - offs[0])
                per.append((float(s[k]), q + o * nrm, angles[j]))
            top = max(v[0] for v in per)
            # straight on unless turning scores clearly better (straight_tol of the score): in background a trace
            # otherwise turns by the most it may at every step, from blob to blob
            best, bp, ba = min((v for v in per if v[0] >= top - straight_tol * abs(top)),
                               key=lambda v: abs(((v[2] - math.degrees(th)) + 90) % 180 - 90))
            if not _in(bp, bounds):
                if why is not None:
                    why.append(("edge", p.copy()))
                break
            if _similar_band(vis_ang, bp, ba):                                 # another trace, at a similar angle
                if why is not None:
                    why.append(("traced", p.copy()))
                break
            # the new direction: the step taken, pulled towards the bar's angle (sign kept)
            stp = bp - p
            tb = math.radians(ba)
            vb = np.array([math.cos(tb), math.sin(tb)])
            if vb @ d < 0:
                vb = -vb
            nd = stp / max(np.linalg.norm(stp), 1e-9) + vb
            th = math.atan2(nd[1], nd[0])
            if bend_per_width is not None and len(hist) >= kw:      # no sharper turn over a width (a corner where
                ref = hist[-kw]                                      # a filament meets another at a junction)
                dth = (th - ref + math.pi) % (2 * math.pi) - math.pi
                lim = math.radians(bend_per_width)
                if abs(dth) > lim:
                    th = ref + math.copysign(lim, dth)
            hist.append(th)
            p = bp
            n_own += 1
            n_half += 1
            ck = (int(p[0] // cell), int(p[1] // cell))
            was = own.get(ck)
            if was is None:
                own[ck] = (n_own, math.degrees(th), sgn)
            elif abs(((math.degrees(th) - was[1]) + 90) % 180 - 90) < SAME_DEG and \
                    (n_own - was[0] > 4 * kw if was[2] == sgn else was[0] > 2 * kw):
                if why is not None:
                    why.append(("loop", p.copy()))
                break
            if n_half > max_steps:
                if why is not None:
                    why.append(("loop", p.copy()))
                break
            if best < t_low:
                gap += step_px
                low_run.append(p.copy())
                if gap > max_gap_px:
                    if why is not None:
                        why.append(("low", pts[-1].copy() if pts else np.array([x0, y0], np.float64)))
                    break
            else:
                pts.extend(low_run)
                low_run, gap = [], 0.0
                pts.append(p.copy())
        halves.append(pts)
    return halves[1][::-1] + [np.array([x0, y0], np.float64)] + halves[0]


def _extend(pts: np.ndarray, E: np.ndarray, angles: np.ndarray, t_ext: float, width_px: float, step_px: float,
            bounds, vis_ang: np.ndarray, max_px: float) -> np.ndarray:
    """A trace continued from each end along its direction while the short bar (one width long, scored whole) still
    sees the filament (E >= t_ext at the trace's angle, within 0.3 width across): the long bar's halves stop scoring
    about half a bar before the filament ends (or the micrograph's edge), so the traced filament ended short."""
    if len(pts) < 2:
        return pts
    na = E.shape[0]
    da = 180.0 / na
    offs = np.linspace(-0.3 * width_px, 0.3 * width_px, 7)
    out = [p for p in pts]
    for end in (0, 1):
        seq = out if end else out[::-1]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(seq[::-1]), axis=0), axis=1))]
        k = int(np.searchsorted(L, width_px))                       # direction over the last width of the trace
        k = min(max(k, 1), len(seq) - 1)
        d = seq[-1] - seq[-1 - k]
        if np.linalg.norm(d) < 1e-6:
            continue
        d = d / np.linalg.norm(d)
        p, added, run = seq[-1].copy(), [], 0.0
        while run < max_px:
            nrm = np.array([-d[1], d[0]])
            q = p + step_px * d
            ang = math.degrees(math.atan2(d[1], d[0])) % 180
            ia = int(round(ang / da)) % na
            best, bp = -np.inf, None
            for j in ((ia - 1) % na, ia, (ia + 1) % na):
                s = _bilinear(E[j], q[0] + offs * nrm[0], q[1] + offs * nrm[1])
                i = int(np.argmax(s))
                if s[i] > best:
                    best, bp = float(s[i]), q + offs[i] * nrm
            if best < t_ext or not _in(bp, bounds) or _similar_band(vis_ang, bp, ang):
                break
            st = bp - p
            d = 0.8 * d + 0.2 * st / max(np.linalg.norm(st), 1e-9)       # mostly straight on
            d = d / np.linalg.norm(d)
            p = bp
            added.append(p.copy())
            run += step_px
        if added:
            out = (out + added) if end else (added[::-1] + out)
    return np.asarray(out)


def _extend_halves(pts: np.ndarray, Hp: np.ndarray, Hm: np.ndarray, angles: np.ndarray, half_len_px: float,
                   width_px: float, step_px: float, bounds, vis_ang: np.ndarray) -> np.ndarray:
    """A trace of the half-bar tracer continued to each filament end: the trace stops where the half of the bar ahead
    leaves the filament (the score is the smaller half's), about half a bar before the end. There the half ahead
    still overlaps the filament over the remaining length y, and its score is linear in that overlap: y = half_len x
    (its score / the full score), the full score being the upper quartile of the halves along the trace. Estimated from the
    points of the trace's last half bar (median) and the trace continued straight that far (inside bounds, not into a
    trace at a similar angle)."""
    if len(pts) < 3:
        return pts
    na = Hp.shape[0]
    da = 180.0 / na
    d_all = np.gradient(pts, axis=0)
    ang_all = np.degrees(np.arctan2(d_all[:, 1], d_all[:, 0])) % 180
    ia_all = np.round(ang_all / da).astype(int) % na
    full = np.minimum(np.array([_bilinear(Hp[j], [x], [y])[0] for j, (x, y) in zip(ia_all, pts)]),
                      np.array([_bilinear(Hm[j], [x], [y])[0] for j, (x, y) in zip(ia_all, pts)]))
    F = float(np.percentile(full, 75))           # the full score: the trace's own ends score lower (median: overshoot)
    if not F > 0:
        return pts
    out = [p for p in pts]
    for end in (0, 1):
        seq = np.asarray(out if end else out[::-1])
        back = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seq[::-1], axis=0), axis=1))]   # distance from the end
        k = min(max(int(np.searchsorted(back, width_px)), 1), len(seq) - 1)
        d = seq[-1] - seq[-1 - k]
        if np.linalg.norm(d) < 1e-6:
            continue
        d = d / np.linalg.norm(d)
        th = math.degrees(math.atan2(d[1], d[0]))
        ia = int(round((th % 180) / da)) % na
        ahead = Hp if math.cos(math.radians(th - angles[ia])) > 0 else Hm      # the half towards the end
        est = []
        for i in np.flatnonzero(back <= 0.5 * half_len_px)[:12]:
            p = seq[len(seq) - 1 - i]
            h = max(_bilinear(ahead[(ia + dj) % na], [p[0]], [p[1]])[0] for dj in (-1, 0, 1))
            est.append(half_len_px * float(np.clip(h / F, 0, 1)) - back[i])
        ext = float(np.clip(np.median(est) - 0.25 * width_px, 0, half_len_px)) if est else 0.0   # (a quarter width
        # short of the estimate: it is noisy, and a box centred on the very end is half empty)
        added, p, run = [], seq[-1].copy(), 0.0
        while run + step_px <= ext + 1e-9:
            q = p + step_px * d
            if not _in(q, bounds) or _similar_band(vis_ang, q, th % 180):
                break
            p, run = q, run + step_px
            added.append(p.copy())
        if added:
            out = (out + added) if end else (added[::-1] + out)
    return np.asarray(out)


def _smooth(pts: np.ndarray, sigma_px: float, spacing_px: float) -> np.ndarray:
    """Polyline resampled at even arc length and smoothed along it."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if d[-1] < 2 * spacing_px:
        return pts
    s = np.arange(0, d[-1] + 1e-9, spacing_px)
    q = np.stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])], 1)
    sg = sigma_px / spacing_px
    # padded by point reflection about each end (a straight end stays where it is: with repeated end points the
    # smoothing pulled each end in by ~0.4 sigma)
    k = min(len(q) - 1, int(math.ceil(3 * sg)))
    qp = np.concatenate([2 * q[0] - q[k:0:-1], q, 2 * q[-1] - q[-2:-k - 2:-1]]) if k > 0 else q
    sm = np.stack([ndimage.gaussian_filter1d(qp[:, i], sg, mode="nearest") for i in (0, 1)], 1)
    return sm[k:k + len(q)]


def _drop_shadows(traces: list, smax: np.ndarray, width_px: float, near: float = 2.5, ratio: float = 0.7,
                  S: np.ndarray | None = None, angles: np.ndarray | None = None, stats: dict | None = None) -> list:
    """Traces that run beside a stronger one (most of their points within near x width of it, at an angle within
    20 deg) scoring under ratio x its median score: the side lobes of the bar's response to a strong filament
    (the CTF-filtered image rings beside it), not filaments. Two real filaments side by side score alike. With the
    stack S (and its angles) each trace is scored at its own direction (a crossing filament's score does not count
    for it), else on smax. Returns the indices kept."""
    from scipy.spatial import cKDTree
    if S is not None:
        med = []
        for t in traces:
            d = np.gradient(t, axis=0)
            med.append(float(np.median(_stack_at(S, angles, t, d))))
    else:
        med = [float(np.median(_bilinear(smax, t[:, 0], t[:, 1]))) for t in traces]
    dirs = []
    for t in traces:
        d = np.gradient(t, axis=0)
        dirs.append(np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180)
    order = np.argsort(med)[::-1]
    kept = []
    for i in order:
        shadow = False
        for j in kept:
            dist, nn = cKDTree(traces[j]).query(traces[i])
            close = dist <= near * width_px
            par = np.abs((dirs[i] - dirs[j][nn] + 90) % 180 - 90) <= 20
            if np.mean(close & par) > 0.5 and med[i] < ratio * med[j]:
                shadow = True
                break
        if shadow and stats is not None:
            stats.setdefault("shadows", []).append(traces[i])
        if not shadow:
            kept.append(i)
    return sorted(kept)


def _stamp(vis_ang: np.ndarray, pts: np.ndarray, radius_px: float, angle: float | None = None):
    """Mark the band around a trace (the trace's local angle, deg in [0, 180); or the given angle)."""
    h, w = vis_ang.shape
    r = int(math.ceil(radius_px))
    if angle is None:
        dd = np.diff(pts, axis=0, prepend=pts[:1])
        dd[0] = dd[1] if len(dd) > 1 else (1.0, 0.0)
        ang = np.degrees(np.arctan2(dd[:, 1], dd[:, 0])) % 180
    else:
        ang = np.full(len(pts), float(angle))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (yy * yy + xx * xx) <= radius_px * radius_px
    for (x, y), a in zip(pts, ang):
        xi, yi = int(round(x)), int(round(y))
        y0, y1, x0, x1 = max(0, yi - r), min(h, yi + r + 1), max(0, xi - r), min(w, xi + r + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        sub = disk[y0 - yi + r:y1 - yi + r, x0 - xi + r:x1 - xi + r]
        vis_ang[y0:y1, x0:x1][sub] = a


def seeds_3d(S: np.ndarray, width_px: float, t_seed: float, bounds) -> np.ndarray:
    """Seeds of an oriented stack S (n_angles, h, w): its local maxima over position (a window of a width) and angle
    (the neighbouring angles, wrapping at 180 deg) scoring >= t_seed, inside bounds, strongest first: (n, 3) rows
    (angle index, y, x). Two filaments crossing at one pixel are two maxima at different angles; one filament gives
    maxima a width apart along it."""
    St = np.asarray(S, np.float32)
    k = 2 * max(1, int(round(0.5 * width_px))) + 1
    A = np.maximum(np.maximum(St, np.roll(St, 1, 0)), np.roll(St, -1, 0))      # the neighbouring angles (wrapping)
    # the window's maximum by scipy's separable filter, -inf outside the image as max_pool2d pads: the same seeds
    # (torch's max_pool2d on the host took 2.2 of FilamentNet's 3.4 s per micrograph at k 17, max_pool3d 10 x that)
    pooled = ndimage.maximum_filter(A, size=(1, k, k), mode="constant", cval=-np.inf)
    peak = (St == pooled) & (St >= t_seed)
    aa, yy, xx = np.nonzero(peak)
    x0, x1, y0, y1 = bounds
    ok = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    aa, yy, xx = aa[ok], yy[ok], xx[ok]
    o = np.argsort(-S[aa, yy, xx], kind="stable")
    return np.stack([aa[o], yy[o], xx[o]], 1)


def _trim_weak_ends(pts: np.ndarray, S: np.ndarray, angles: np.ndarray, width_px: float, step_px: float,
                    frac: float) -> np.ndarray:
    """A trace with its ends cut back to where its own score (S at its direction, mean over a width) reaches frac x
    the trace's median: a trace that ran off a filament's end through weak background (blob to blob, within the gap
    allowed) is cut back to the filament."""
    d = np.gradient(pts, axis=0)
    v = _stack_at(S, angles, pts, d)
    k = max(1, int(round(width_px / max(step_px, 1e-6))))
    vs = np.convolve(v, np.ones(k) / k, mode="same") if len(v) > k else v
    ok = vs >= frac * float(np.median(v))
    if not ok.any():
        return pts[:0]
    i0, i1 = int(np.argmax(ok)), len(ok) - int(np.argmax(ok[::-1]))
    return pts[i0:i1]


ACROSS = 0.4           # a trace step looks this far across (x width; 0.25: off the axis of wavy filaments,
                       # simulated amyloid precision 0.55 vs 0.68)
STRAIGHT_TOL = 0.05    # a trace turns only when that scores better than straight on by more than this share
SAME_FRAC = 0.5        # a second trace within this x width of a traced filament, at a similar angle, is that filament
OWN_WIDTHS = 0.5       # a trace with less than this (x width) of its length outside the traced filaments is one of them
                       # (a share of the length instead dropped filaments crossing a dense bundle)
SAME_DEG = 15.0        # ... and within this angle of it (a crossing at 30 deg is two filaments; 25: split there)
SHADOW_NEAR, SHADOW_RATIO = 2.0, 0.6      # side lobes: beside a stronger trace (within this x width) under this x
                                          # its score (a real filament touching another lies a width away and
                                          # scores alike)


def trace_stack(S: np.ndarray, angles: np.ndarray, width_px: float, step_px: float, t_seed: float, t_low: float,
                bounds, E: np.ndarray | None = None, t_ext: float | None = None, max_bend_deg: float = 20.0,
                min_len_px: float = 0.0, max_gap_px: float | None = None, max_ext_px: float | None = None,
                max_failed: int = 200, extender=None, stats: dict | None = None,
                shadows: tuple = (SHADOW_NEAR, SHADOW_RATIO), trim_frac: float = 0.0,
                straight_tol: float = STRAIGHT_TOL, trim_stack: np.ndarray | None = None) -> list:
    """Filaments traced on an oriented score stack S (n_angles, h, w; numpy; any units - the bar's robust z, or a
    probability map's mean along lines), orientation by orientation: seeds at the local maxima of S over position and
    angle >= t_seed (seeds_3d: a filament crossing another at the same pixel is its own seed), strongest first, each
    followed both ways at its own angle while the score stays >= t_low (gaps of up to max_gap_px, default a width),
    turning at most max_bend_deg per width - so at a crossing the trace keeps its direction and passes through, and
    each filament keeps its own id -, stopping where it runs into a filament already traced at a similar angle
    (Occupancy: within SAME_FRAC x width, so a filament running beside a traced one a width away is traced on its
    own); then continued from its ends on E (a short-bar stack, >= t_ext) up to max_ext_px (default 2.5 widths) - or
    by extender(pts, occupancy) instead. Segment centres stay inside bounds (x0, x1, y0, y1 px). Ends within half a
    width of an earlier trace (a filament ending on another's side, a spur into a crossing one) are trimmed, traces
    shorter than min_len_px or lying on earlier ones (OWN_WIDTHS) dropped, side lobes beside a stronger trace
    dropped (shadows: (near x width, score ratio); None keeps every trace). trim_frac > 0: ends cut back to where the trace's own score (on trim_stack,
    default S) reaches trim_frac x its median (_trim_weak_ends). stats: gets the seeds (angle index, y, x, fate), the traces' stop reasons and
    places, the traces dropped (short / shadows). Returns the traces as smoothed polylines (m, 2) px (x, y)."""
    na, h, w = S.shape
    max_gap_px = width_px if max_gap_px is None else max_gap_px
    max_ext_px = 2.5 * width_px if max_ext_px is None else max_ext_px
    seeds = seeds_3d(S, width_px, t_seed, bounds)
    occ = Occupancy(na, (h, w), SAME_FRAC * width_px)
    tried = np.zeros((h, w), bool)              # seeds whose trace was too short (not tried again; they block nothing)
    traces = []
    failed = 0
    bend_step = max_bend_deg * step_px / width_px
    st = stats if stats is not None else {}
    st.update(seeds=[], stops=[], short=[], shadows=[])
    for ai, y, x in seeds:
        a0 = float(angles[ai])
        # a seed on a traced filament at a similar angle is that filament; at another angle, one crossing it
        if tried[y, x] or occ.similar((x, y), a0):
            st["seeds"].append((int(ai), int(y), int(x), "tried" if tried[y, x] else "traced"))
            continue
        if failed >= max_failed:                # the rest are noise peaks
            break
        why = []
        pts = np.array(_trace(S, angles, (int(y), int(x)), t_low, width_px, step_px, bend_step, occ, bounds,
                              max_gap_px, a0=a0, why=why, straight_tol=straight_tol,
                              bend_per_width=max_bend_deg))
        # ends within half a width of a traced filament (any angle) are spurs or overlaps: trimmed
        inb = occ.near_any(pts)
        if inb.all():
            pts = pts[:0]
        elif inb.any():
            i0, i1 = int(np.argmin(inb)), len(inb) - int(np.argmin(inb[::-1]))
            pts = pts[i0:i1]
        if trim_frac > 0 and len(pts) > 2:
            pts = _trim_weak_ends(pts, S if trim_stack is None else trim_stack, angles, width_px, step_px, trim_frac)
        if extender is not None and len(pts) > 1:
            pts = extender(pts, occ)
        elif E is not None and len(pts) > 1:
            pts = _extend(pts, E, angles, t_ext if t_ext is not None else t_low, width_px, step_px, bounds, occ,
                          max_ext_px)
        steps = np.linalg.norm(np.diff(pts, axis=0), axis=1) if len(pts) > 1 else np.zeros(0)
        L = float(steps.sum())
        # a seed across a filament's own width starts a trace that turns along it, inside it all the way: the same
        # filament again (it blocks no other seed here: one may belong to a filament crossing at another angle)
        if L >= min_len_px and L > 0 and steps[~occ.near_any(0.5 * (pts[1:] + pts[:-1]))].sum() < OWN_WIDTHS * width_px:
            failed += 1
            st["seeds"].append((int(ai), int(y), int(x), "traced"))
            continue
        if L < min_len_px:
            r = int(math.ceil(0.25 * width_px))
            tried[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = True
            failed += 1
            st["seeds"].append((int(ai), int(y), int(x), "short"))
            if len(pts) > 1:
                st["short"].append(pts)
            continue
        failed = 0
        st["seeds"].append((int(ai), int(y), int(x), "seed"))
        st["stops"] += why
        sm_pts = _smooth(pts, width_px, 0.5 * step_px)
        occ.stamp(sm_pts)
        traces.append(sm_pts)
    if not traces:
        return []
    if shadows is None:
        return traces
    keep = _drop_shadows(traces, None, width_px, shadows[0], shadows[1], S=S, angles=angles, stats=st)
    return [traces[i] for i in keep]


def flatten(mic: torch.Tensor, apix: float, width_a: float) -> torch.Tensor:
    """The micrograph minus its slow variation (Gaussian, sigma 4 widths, computed with mirrored edges): the Fourier
    filters after it then see no step where a micrograph's opposite edges differ (a carbon edge on one side made the
    wrapped-around border a strong straight 'filament' along the other)."""
    ny, nx = mic.shape
    wb = max(apix, 0.5 * width_a)
    my, mx = max(8, int(round(ny * apix / wb))), max(8, int(round(nx * apix / wb)))
    small = gpu.adaptive_avg_pool(mic.float()[None, None], (my, mx))[0, 0]
    sig = 4.0 * width_a / (apix * ny / my)
    p = int(min(math.ceil(3 * sig), my - 1, mx - 1))
    big = torch.nn.functional.pad(small[None, None], (p, p, p, p), mode="reflect")[0, 0]
    H, W = big.shape
    ky = torch.fft.fftfreq(H, device=mic.device)[:, None]
    kx = torch.fft.rfftfreq(W, device=mic.device)[None, :]
    bl = torch.fft.irfft2(torch.fft.rfft2(big) * torch.exp(-2 * math.pi ** 2 * sig ** 2 * (ky * ky + kx * kx)), s=(H, W))
    bl = bl[p:p + my, p:p + mx]
    return mic.float() - torch.nn.functional.interpolate(bl[None, None], size=(ny, nx), mode="bilinear",
                                                         align_corners=False)[0, 0]


def edge_image(mic: torch.Tensor, apix: float, shape: tuple, width_a: float, dark: bool = True) -> np.ndarray:
    """The micrograph as flank_asymmetry looks at it: Fourier-cropped to shape (the tracer's grid), no CTF correction
    and no high-pass at the filament's scale (the band-passed image the bar scores turns a step edge into a symmetric
    ridge), low-passed (Gaussian, sigma width / 4), slow gradients beyond ~8 widths taken out, protein white."""
    from .preprocess import crop_half
    h, w = shape
    wa = apix * mic.shape[0] / h
    F = crop_half(torch.fft.rfft2(mic.float(), norm="forward"), h, w)
    ky, kx = _grid(h, w, wa, mic.device)
    k2 = ky * ky + kx * kx
    F = F * torch.exp(-2 * math.pi ** 2 * (width_a / 4) ** 2 * k2) * (1 - torch.exp(-k2 * (8 * width_a) ** 2))
    F[0, 0] = 0
    out = torch.fft.irfft2(F, s=(h, w), norm="forward") * (-1.0 if dark else 1.0)
    return (out / out.std().clamp_min(1e-12)).cpu().numpy()


def flank_asymmetry(img: np.ndarray, trace: np.ndarray, width_px: float, others: list = ()) -> float:
    """How much of a trace looks like an edge (a carbon or ice edge, a grid bar's) rather than a filament: the share
    of its length where the image's two flanks (0.65 - 1.0 width either side of the axis, averaged over a width along
    the trace) differ by more than 1.5 x the axis' contrast against their mean. A filament has the same background on
    both sides; at a step edge where the bar fits on the bright side the ratio is ~2 all along. Flanks lying on
    another trace (others: polylines, px; a filament of a bundle, or one crossing) are not counted, nor are traces
    with fewer than a third of their points left: 0."""
    if len(trace) < 3:
        return 0.0
    d = np.gradient(trace, axis=0)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    sp = float(np.median(np.linalg.norm(np.diff(trace, axis=0), axis=1))) or 1.0
    sg = max(0.5 * width_px / sp, 0.5)

    def mean_at(o):
        v = np.mean([_bilinear(img, trace[:, 0] + t * n[:, 0], trace[:, 1] + t * n[:, 1]) for t in o], 0)
        return ndimage.gaussian_filter1d(v, sg, mode="nearest")
    L = mean_at(np.linspace(-1.0, -0.65, 4) * width_px)
    R = mean_at(np.linspace(0.65, 1.0, 4) * width_px)
    C = mean_at(np.linspace(-0.15, 0.15, 3) * width_px)
    ok = np.ones(len(trace), bool)
    if len(others):
        from scipy.spatial import cKDTree
        tree = cKDTree(np.concatenate(others))
        for s in (-0.85, 0.85):
            ok &= tree.query(trace + s * width_px * n)[0] > 0.6 * width_px
    if ok.sum() < len(trace) / 3:
        return 0.0
    edge = np.abs(L - R) > 1.5 * np.abs(C - 0.5 * (L + R))
    return float(edge[ok].mean())


def track_pieces(fid, track, step_a: float, gap: float = 1.5) -> np.ndarray:
    """The piece of its filament each segment lies on (0, 1, ... along it): a filament cut at contamination is one
    filament (one filament_id) whose track length jumps across each gap; a new piece starts where the track length is
    more than gap steps past the segment before it along the filament. Rows without a filament (fid <= 0): 0. For
    drawing and redrawing a filament piece by piece, never straight across a gap."""
    fid = np.asarray(fid, np.float64).reshape(-1)
    track = np.asarray(track, np.float64).reshape(-1)
    out = np.zeros(len(fid), np.int64)
    if not len(fid) or not np.isfinite(step_a) or step_a <= 0:
        return out
    ok = np.isfinite(fid) & (fid > 0) & np.isfinite(track)
    r = np.flatnonzero(ok)
    if not len(r):
        return out
    r = r[np.lexsort((track[r], fid[r]))]
    new = np.r_[True, (fid[r][1:] != fid[r][:-1]) | (np.diff(track[r]) > float(gap) * float(step_a))]
    first = np.r_[True, fid[r][1:] != fid[r][:-1]]
    c = np.cumsum(new)
    out[r] = c - np.maximum.accumulate(np.where(first, c, 0))
    return out


def place_segments(traces: list, step_px: float) -> list:
    """Segment centres every step_px along each trace (px), centred on the trace (equal leftovers at both ends): per
    trace (xy (n, 2) px, unit directions (n, 2), arc length from the first segment (n,) px, bend over one step
    (n,) deg)."""
    out = []
    for tr in traces:
        tr = np.asarray(tr, np.float64).reshape(-1, 2)
        st = np.linalg.norm(np.diff(tr, axis=0), axis=1)
        if len(tr) > 1 and (st <= 1e-9).any():        # coincident points (no direction between them): one kept
            tr = tr[np.r_[True, st > 1e-9]]
            st = st[st > 1e-9]
        d = np.r_[0, np.cumsum(st)]
        L = d[-1]
        n_seg = int(math.floor(L / step_px)) + 1
        s0 = 0.5 * (L - (n_seg - 1) * step_px)
        s = s0 + np.arange(n_seg) * step_px
        px, py = np.interp(s, d, tr[:, 0]), np.interp(s, d, tr[:, 1])
        if len(tr) > 1:
            tx, ty = np.gradient(tr[:, 0], d), np.gradient(tr[:, 1], d)
        else:
            tx, ty = np.ones(1), np.zeros(1)
        dx, dy = np.interp(s, d, tx), np.interp(s, d, ty)
        nn = np.maximum(np.hypot(dx, dy), 1e-9)
        ang = np.unwrap(np.arctan2(dy, dx))
        b = np.degrees(np.abs(np.gradient(ang))) if n_seg > 1 else np.zeros(1)
        out.append((np.stack([px, py], 1), np.stack([dx / nn, dy / nn], 1), s - s0, b))
    return out


def _stack_at(S: np.ndarray, angles: np.ndarray, xy_px: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """The score of S at points at the angle of their direction (best of the nearest three angles)."""
    na = S.shape[0]
    ia = np.round((np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0])) % 180) / (180.0 / na)).astype(int) % na
    out = np.full(len(xy_px), -np.inf)
    for dj in (-1, 0, 1):
        j = (ia + dj) % na
        for a in np.unique(j):
            k = j == a
            out[k] = np.maximum(out[k], _bilinear(S[a], xy_px[k, 0], xy_px[k, 1]))
    return out


def _joined(pieces: list) -> np.ndarray:
    """The pieces of one filament as one polyline (m, 2), a NaN row between pieces (drawn as gaps)."""
    if len(pieces) == 1:
        return pieces[0]
    gap = np.full((1, 2), np.nan)
    return np.concatenate([x for q in pieces for x in (np.asarray(q, np.float64), gap)][:-1])


def candidates_from_traces(traces: list, S: np.ndarray, angles: np.ndarray, wa: float, step_a: float,
                           img: torch.Tensor, width_a: float, edge: list | None = None,
                           default_threshold: float = 0.0, thresholds: tuple = (), work: dict | None = None,
                           origin: list | None = None) -> FilamentCandidates:
    """FilamentCandidates of traces (px polylines on the stack's grid, wa A/px): segments every step_a, each with
    seg_score = S at its position and angle, score = its filament's median seg_score (a threshold keeps or drops
    whole filaments), the features of picking.select (local_std, local_mean) from the prepared image. origin
    (cut_at_junk's): the pieces of one trace cut at junk are one filament - one filament id, track lengths along the
    trace (the gap between pieces in them), one score (the median over all its pieces) and edge (their
    segment-weighted mean), so the pieces stay together in a half split; traces (per filament) hold its pieces
    joined by a NaN row."""
    h, w = S.shape[1:]
    org = list(origin) if origin is not None else [(i, 0.0) for i in range(len(traces))]
    par = [o[0] for o in org]
    fil_of = {p_: k + 1 for k, p_ in enumerate(dict.fromkeys(par))}       # parents in order: ids 1..
    xy, psi, fid, track, bend, scr, pce = [], [], [], [], [], [], []
    step_px = step_a / wa
    n_of: dict = {}                                       # pieces of each trace so far: a piece's index along it
    for i, (p, dr, s, b) in enumerate(place_segments(traces, step_px)):
        pce.append(np.full(len(p), n_of.get(par[i], 0)))
        n_of[par[i]] = n_of.get(par[i], 0) + 1
        sc = _stack_at(S, angles, p, dr)
        L = float(np.sum(np.linalg.norm(np.diff(np.asarray(traces[i]), axis=0), axis=1))) if len(traces[i]) > 1 else 0.0
        s0 = 0.5 * (L - (len(p) - 1) * step_px)          # (place_segments' first segment along the piece)
        xy.append(pk.xy_to_a(p, wa))
        psi.append(psi_from_direction(dr[:, 0], dr[:, 1]))
        fid.append(np.full(len(p), fil_of[par[i]]))
        track.append(org[i][1] + s0 + s)                 # along the trace it comes from (px; made 0-based below)
        bend.append(b)
        scr.append(sc)
    fids = np.concatenate(fid) if fid else np.zeros(0, np.int64)
    tr_ = np.concatenate(track) if track else np.zeros(0)
    sc_ = np.concatenate(scr) if scr else np.zeros(0)
    fsc_, edg_ = np.zeros(len(fids)), np.zeros(len(fids))
    for f in np.unique(fids):
        k = fids == f
        tr_[k] -= tr_[k].min()
        fsc_[k] = float(np.median(sc_[k]))
        pieces = [i for i in range(len(traces)) if fil_of[par[i]] == f]
        if edge is not None:
            n_ = np.array([np.count_nonzero(fid[i] == f) for i in pieces], np.float64)
            edg_[k] = float(np.sum(n_ * np.array([float(edge[i]) for i in pieces])) / max(n_.sum(), 1.0))
    track = [tr_ * wa]
    fsc, edg, fid = [fsc_], [edg_], [fids]
    cat = lambda a, dt=np.float64: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)   # noqa: E731
    xy_a = np.concatenate(xy) if xy else np.zeros((0, 2))
    # features as the particle picker's (picking.select's contamination filters)
    dev = img.device
    yy = (torch.arange(h, device=dev) - h // 2).float()[:, None] * wa
    xx = (torch.arange(w, device=dev) - w // 2).float()[None, :] * wa
    disc = ((yy * yy + xx * xx) <= width_a ** 2).float()
    Fi = torch.fft.rfft2(img)
    mu = pk._conv(Fi, disc, (h, w)) / float(disc.sum())
    sd = (pk._conv(torch.fft.rfft2(img * img), disc, (h, w)) / float(disc.sum()) - mu * mu).clamp_min(1e-6).sqrt()
    e = int(math.ceil(0.5 * width_a / wa)) + 1
    med_sd = float(sd[e:-e, e:-e].median()) if min(h, w) > 4 * e else float(sd.median())
    gx, gy = pk.xy_to_px(xy_a, wa).T if len(xy_a) else (np.zeros(0), np.zeros(0))
    local_std = _bilinear((sd / med_sd).cpu().numpy(), gx, gy) if len(xy_a) else np.zeros(0)
    local_mean = _bilinear(mu.cpu().numpy(), gx, gy) if len(xy_a) else np.zeros(0)
    return FilamentCandidates(xy_a, cat(fsc), local_std, local_mean, work or {}, None,
                              psi_prior_deg=cat(psi), filament_id=cat(fid, np.int64), track_len_a=cat(track),
                              bend_deg=cat(bend), seg_score=cat(scr), edge=cat(edg), piece=cat(pce, np.int64),
                              step_a=float(step_a),
                              traces=[_joined([pk.xy_to_a(traces[i], wa) for i in range(len(traces))
                                               if fil_of[par[i]] == f]) for f in range(1, len(fil_of) + 1)],
                              thresholds=thresholds,
                              default_threshold=float(default_threshold))


# Traces are cut where they lie on contamination of the micrograph's region map (regions.py; ~17 A pixels). Measured on
# a type IVb pilus set (128 micrographs, 75 A wide, 15 A step; label: the segments a user's chain of 2D selections and a
# helical refinement kept, 24.6 % of all): kept on contamination 8.8 %, on the map's edge halo around it ~15 %, within a
# width of junk 25 %, farther 29 % - so no margin and not the edge class. Pick arms vs no cut: all junk classes with a
# one-width margin lost 26.5 % of the refined segments; contamination only, no margin, 6.8 % (4.0 points on it), while
# removing 72.8 % of the segments of junk 2D classes. Refined segments on contamination are no better than random others
# at fixed poses (4,865 each: 3.54 vs 3.50 A). records/benchmarks/filament-junk.md.
JUNK_MARGIN = 0.0      # x width: a trace is cut this far before it reaches JUNK_CLASSES (0: where it lies on them)
JUNK_CLASSES = ("contamination",)    # the region-map classes a trace is cut at
JUNK_DENSE = 0.125      # cut_at_junk checks each trace every this x the map's pixel (at most 1 working px): a
                        # straight piece between two clean vertices can cross a junk pixel's corner, and a segment centre
                        # interpolated there lies on junk (10 of 427,323 segments of the pilus set when only vertices were
                        # checked; 0 with the dense points' boxes, outside the one map not believed)


def cut_at_junk(traces: list, wa: float, regions, width_px: float, min_len_px: float,
                margin: float = JUNK_MARGIN, stats: dict | None = None, origin: list | None = None) -> list:
    """Traces (polylines (m, 2) px on a grid of wa A/px) without their stretches on JUNK_CLASSES of the micrograph's
    region map, or within margin x width of them (regions: a regions.RegionMap; None: the traces as they are): each
    trace is checked every JUNK_DENSE map pixel along it (each point's small box) and cut there, its pieces (those points) kept when at least
    min_len_px long (the tracer's own minimum), so no segment is placed on contamination. A map that is not believed
    (RegionMap.trusted) is not used (stats untrusted). An untouched trace is returned as the same array.
    stats: gets the counts cut (traces touched), dropped (traces with no piece left) and pieces. origin: a list that
    gets, per trace returned, (index of the trace it comes from, arc length (px) of its start along that trace) - the
    pieces of one trace are one filament (candidates_from_traces: one filament id, track lengths along the trace)."""
    st = stats if stats is not None else {}
    st.update(cut=0, dropped=0, pieces=0, untrusted=False)
    if origin is not None:
        origin.clear()
        origin.extend((i, 0.0) for i in range(len(traces)))
    if regions is None or not traces:
        return traces
    if not regions.trusted():
        st["untrusted"] = True
        return traces
    h = min(1.0, JUNK_DENSE * min(float(regions.apix_x), float(regions.apix_y)) / float(wa))
    dense, arcs = [], []
    for t in traces:
        t = np.asarray(t, np.float64).reshape(-1, 2)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t, axis=0), axis=1))]
        g = np.arange(0.0, d[-1], h)                  # the points every h, less those at a vertex (within rounding:
        j = np.clip(np.searchsorted(d, g), 1, len(d) - 1)            # coincident points have no direction)
        g = g[np.minimum(np.abs(g - d[j - 1]), np.abs(g - d[j])) > 1e-6 * h] if len(t) > 1 else g
        s = np.unique(np.r_[g, d]) if len(t) > 1 else d
        dense.append(np.stack([np.interp(s, d, t[:, 0]), np.interp(s, d, t[:, 1])], 1) if len(t) > 1 else t)
        arcs.append(s)
    lens = [len(q) for q in dense]
    pts = pk.xy_to_a(np.concatenate(dense), wa)
    # each point's box of side h (smaller than a map pixel): a junk pixel touching it holds one of its corners, and
    # the piece between two neighbouring points lies in their boxes - so no centre placed along a piece is on junk
    o = 0.5 * h * float(wa)
    dj = np.min([regions.junk_distance(pts + np.array([sx * o, sy * o]), classes=JUNK_CLASSES)
                 for sx in (-1, 1) for sy in (-1, 1)], 0)
    far = np.split(dj > margin * width_px * float(wa), np.cumsum(lens)[:-1])
    out, org = [], []
    for i, (t, q, s, ok) in enumerate(zip(traces, dense, arcs, far)):
        if ok.all():
            out.append(t)
            org.append((i, 0.0))
            continue
        st["cut"] += 1
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))     # runs of points away from junk
        kept = 0
        for i0, i1 in zip(edges[::2], edges[1::2]):
            if i1 - i0 > 1 and float(s[i1 - 1] - s[i0]) >= min_len_px:
                out.append(q[i0:i1].astype(np.asarray(t).dtype))
                org.append((i, float(s[i0])))
                kept += 1
        st["pieces"] += kept
        st["dropped"] += kept == 0
    if origin is not None:
        origin[:] = org
    return out


SEED_Z = 5.0           # bar tracer: seeds at >= this robust z of the best-angle bar score (stored; the keep threshold
                       # below decides which filaments are kept, so a lower threshold later finds more without tracing)
LOW_Z = 2.5            # ... followed while >= this
KEEP_Z = 4.0           # default threshold on a filament's score (median robust z of its segments)
MAX_EDGE = 0.7         # filaments with more of their length like an edge (flank_asymmetry) are not kept


def filament_candidates(mic: torch.Tensor, apix: float, width_a: float, step_a: float, ctf=None, optics=None,
                        dark: bool = True, length_a: float | None = None, n_angles: int = 36,
                        threshold: float | None = None, min_length_a: float | None = None,
                        max_bend_deg: float = 20.0, keep_maps: bool = False, edge_a: float | None = None,
                        extend: bool = True, seed_z: float = SEED_Z, ctf_weight: bool = True, regions=None,
                        stats: dict | None = None) -> FilamentCandidates:
    """Filaments of diameter width_a traced on a micrograph (A/px apix) and segment centres every step_a along
    them (see the module docstring). Scores are robust z of the bar score over the micrograph (median, 1.4826 MAD of
    the best-angle score): seeds at >= seed_z, followed while >= LOW_Z, ends continued to the filament's ends
    (_extend_halves: from the score of the bar's half ahead);
    every traced filament is a candidate, its segments' score = the filament's median z; default_threshold (KEEP_Z,
    or threshold) is the one select() keeps by. length_a: the bar's length (default 4 x width: simulated 22 A / 60
    deg filaments, 100 A wide, at 1.5 um defocus, signal / noise of the bar score 6.7 at 2 x width, 11.1 at 4 x; a
    400 A bar on a filament bent 2 deg per 100 A strays 7 A from it). With a CTF the phase-flipped micrograph is
    weighted by |CTF| once more (ctf_weighted; same filaments: 6.7 -> 9.8 at 2 x width). min_length_a: shortest
    trace kept (default max(3 x width, 2 x step)). max_bend_deg: the most a trace turns over one filament width.
    edge_a: segment centres at least this far inside the micrograph's real area (default half a width; the old
    tracer stopped a width and a bit from it). extend: continue the ends (_extend_halves). regions: the micrograph's
    region map (regions.RegionMap): traces cut where they lie on contamination (cut_at_junk). stats: gets
    cut_at_junk's counts."""
    length_a = length_a or 4.0 * width_a
    min_length_a = min_length_a if min_length_a is not None else max(3.0 * width_a, 2.0 * step_a)
    edge_a = 0.5 * width_a if edge_a is None else edge_a
    keep_th = KEEP_Z if threshold is None else float(threshold)
    seed_z = min(seed_z, keep_th)
    mic = flatten(mic, apix, width_a)
    img, wa = pk.prepare(mic, apix, width_a, ctf, optics, dark, work_apix=width_a / 10)
    if ctf is not None and optics is not None and ctf_weight:
        img = ctf_weighted(img, wa, ctf, optics)
    halves = []
    S, angles, _ = _score_stack(img, wa, width_a, length_a, n_angles, keep_halves=halves)
    h, w = img.shape
    e = int(math.ceil(0.5 * width_a / wa)) + 1
    sm = S.max(0)[0].cpu().numpy()
    med, sd = _robust(sm, e)
    Z = ((S - med) / sd).cpu().numpy()
    vx0, vx1, vy0, vy1 = pk.valid_bounds(img)
    ep = edge_a / wa
    bounds = (vx0 + ep, vx1 - 1 - ep, vy0 + ep, vy1 - 1 - ep)
    width_px, step_px = width_a / wa, max(1.0, 0.25 * width_a / wa)
    ext = None
    if extend:
        Hp, Hm = (x.cpu().numpy() for x in halves)
        ext = lambda pts, vis: _extend_halves(pts, Hp, Hm, angles, 0.5 * length_a / wa, width_px,    # noqa: E731
                                              step_px, bounds, vis)
    traces = trace_stack(Z, angles, width_px, step_px, seed_z, LOW_Z, bounds, None, None, max_bend_deg,
                         min_length_a / wa, extender=ext)
    origin: list = []
    traces = cut_at_junk(traces, wa, regions, width_px, min_length_a / wa, stats=stats, origin=origin)
    lp = edge_image(mic, apix, img.shape, width_a, dark)
    edge = [flank_asymmetry(lp, t, width_px, traces[:i] + traces[i + 1:]) for i, t in enumerate(traces)]
    work = dict(image=img.cpu().numpy(), score=Z.max(0), apix=wa) if keep_maps else {}
    return candidates_from_traces(traces, Z, angles, wa, step_a, img, width_a, edge, keep_th, (LOW_Z, seed_z), work,
                                  origin=origin)


def select(c: FilamentCandidates, threshold: float | None = None, max_std: float | None = None,
           max_mean: float = 3.0, max_bend_deg: float | None = None, max_edge: float | None = MAX_EDGE) -> np.ndarray:
    """Indices of segments kept: those of filaments scoring >= threshold (None: the candidates' default_threshold;
    a segment's score is its filament's), not edges (flank asymmetry <= max_edge; None: not tested), not in
    extreme-mean regions (thick ice, carbon: picking.select's filter) and, if given, local standard deviation <=
    max_std and bend <= max_bend_deg over one step. picking.auto_threshold is not used (it assumes mostly noise
    candidates), nor picking's max_std of 2 by default: a filament raises its own local standard deviation
    (simulated ones: 2.5 - 4.8 x the micrograph's median at noise 1 - 0.5)."""
    ok = np.abs(c.local_mean) <= max_mean
    th = c.default_threshold if threshold is None else threshold
    if th is not None and np.isfinite(th):
        ok &= np.asarray(c.score, np.float32).astype(np.float64) >= float(th)   # (float64: as keep_for re-flags)
    if max_edge is not None and c.edge is not None:
        ok &= c.edge <= max_edge
    if max_std is not None:
        ok &= c.local_std <= max_std
    if max_bend_deg is not None:
        ok &= c.bend_deg <= max_bend_deg
    return np.flatnonzero(ok)


FILAMENT_JOBS = ("Pick", "FilamentPick", "FilamentNet", "ReviewPicks")    # jobs whose picks can be filament segments


def is_filament_job(job) -> bool:
    """A picking job whose picks are filament segments (a filament width set)."""
    return job is not None and float(job.params.get("filament_width_a") or 0) > 0


def polylines(xy_a: np.ndarray, filament_id: np.ndarray, track_len_a: np.ndarray, step_a: float | None = None,
              max_gap: float = 2.5) -> list:
    """The filaments of segments as polylines (m, 2) A through consecutive segments of each filament id (ordered by
    track length), split where neighbours are more than max_gap steps apart (segments removed in between)."""
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    fid, tr = np.asarray(filament_id), np.asarray(track_len_a, np.float64)
    out = []
    for f in np.unique(fid):
        k = np.flatnonzero(fid == f)
        k = k[np.argsort(tr[k], kind="stable")]
        st = step_a or (float(np.median(np.diff(tr[k]))) if len(k) > 1 else 1.0)
        cut = np.flatnonzero(np.diff(tr[k]) > max_gap * max(st, 1e-6)) + 1
        out += [xy[q] for q in np.split(k, cut) if len(q)]
    return out


def job_filaments(project, job, kept: bool = True) -> dict:
    """movie id -> filament polylines (A) of a job: a picking job's (kept) segments, or a particle job's (Select,
    Extract, Class2D, a refinement, ...: its particles at their picked positions in the extraction they descend from)
    grouped by filament id. Raises ValueError when the job's particles carry no filament ids."""
    job = project.job(job)
    if job.type in FILAMENT_JOBS + ("ManualPick", "DeepPick", "TemplateMatch"):
        z = project.table(job, "picks").read()
        if "filament_id" not in z:
            raise ValueError(f"{job.name} holds no filament segments")
        k = (np.asarray(z["keep"]) > 0) if kept else np.ones(len(z["movie"]), bool)
        k &= np.asarray(z["filament_id"]) > 0
        mv, xy = z["movie"][k], np.stack([z["x_a"][k], z["y_a"][k]], 1)
        fid, tr = z["filament_id"][k], z["track_len_a"][k]
    else:
        ex = job if job.type == "Extract" else project.ancestor(job, ("Extract",))
        if ex is None:
            raise ValueError(f"{job.name} has no extraction to take segment positions from")
        t = project.table(ex, "particles")
        if "filament_id" not in t.columns:
            raise ValueError(f"{job.name}'s particles are not filament segments")
        if job.type == "Extract":
            uids = None
        elif job.type == "Select":
            uids = project.selected_uids(job)
        else:
            uids = np.unique(project.table(job, "particles").read(["uid"])["uid"])
        z = t.read(["uid", "x_a", "y_a", "filament_id", "track_len_a"])
        k = np.ones(len(z["uid"]), bool) if uids is None else np.isin(z["uid"], uids)
        mv, xy = z["movie"][k], np.stack([z["x_a"][k], z["y_a"][k]], 1)
        fid, tr = z["filament_id"][k], z["track_len_a"][k]
    out = {}
    for m in np.unique(mv):
        s = mv == m
        out[int(m)] = polylines(xy[s], fid[s], tr[s])
    return out


def curve(points, spacing: float) -> np.ndarray:
    """A smooth curve through clicked points (m, 2) sampled every ~spacing along it: a straight line for two points,
    a centripetal Catmull-Rom spline through them for more (it passes through every point and forms no cusps or loops
    between unevenly spaced ones; it can swing slightly past a straight run before a bend: through (0,0), (1,0), (2,0),
    (3,1) it reaches y = -0.057)."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]
    p = p[keep]
    if len(p) < 2:
        return p
    if len(p) == 2:
        L = float(np.linalg.norm(p[1] - p[0]))
        t = np.linspace(0, 1, max(2, int(math.ceil(L / spacing)) + 1))[:, None]
        return p[0] + t * (p[1] - p[0])
    q = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    out = []
    for i in range(1, len(q) - 2):
        p0, p1, p2, p3 = q[i - 1], q[i], q[i + 1], q[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** 0.5
        n = max(2, int(math.ceil(np.linalg.norm(p2 - p1) / spacing)) + 1)
        t = np.linspace(t1, t2, n)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
        out.append(c if not out else c[1:])
    return np.concatenate(out)


def segments_along(points_a, step_a: float) -> dict:
    """Segments every step_a along a hand-drawn filament (clicked points, A; curve() through them): xy_a (n, 2),
    psi_prior_deg, track_len_a, bend_deg - centred, as on a traced filament (place_segments)."""
    c = curve(points_a, max(0.5, step_a / 8))
    if len(c) < 2:
        return dict(xy_a=np.zeros((0, 2)), psi_prior_deg=np.zeros(0), track_len_a=np.zeros(0), bend_deg=np.zeros(0))
    (xy, dr, s, b), = place_segments([c], step_a)
    return dict(xy_a=xy, psi_prior_deg=psi_from_direction(dr[:, 0], dr[:, 1]), track_len_a=s, bend_deg=b)


def rasterize(lines_px: list, shape: tuple, radius_px: float) -> np.ndarray:
    """A boolean map (h, w) of the pixels within radius_px of polylines (px, x = column)."""
    h, w = shape
    m = np.zeros((h, w), bool)
    r = int(math.ceil(radius_px))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = yy * yy + xx * xx <= radius_px * radius_px + 1e-9
    for q in lines_px:
        q = np.asarray(q, np.float64).reshape(-1, 2)
        if len(q) > 1:
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            s = np.arange(0, d[-1] + 1e-9, 0.5)
            q = np.stack([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])], 1)
        for x, y in np.round(q).astype(int):
            y0, y1, x0, x1 = max(0, y - r), min(h, y + r + 1), max(0, x - r), min(w, x + r + 1)
            if y0 < y1 and x0 < x1:
                m[y0:y1, x0:x1] |= disk[y0 - y + r:y1 - y + r, x0 - x + r:x1 - x + r]
    return m


def half_sets(filament_key, seed: int = 1) -> np.ndarray:
    """Gold-standard halves (0 / 1 per segment) with every filament in one half: filaments in a random order, each to
    the half with fewer segments so far. filament_key: (n,) or (n, k) per segment (e.g. micrograph id and
    filament_id: filament ids are per micrograph)."""
    key = np.asarray(filament_key)
    key = key.reshape(len(key), -1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    order = np.random.default_rng(seed).permutation(len(cnt))
    tot = [0, 0]
    half_of = np.zeros(len(cnt), np.int64)
    for f in order:
        hh = int(tot[1] < tot[0])
        half_of[f] = hh
        tot[hh] += cnt[f]
    return half_of[inv]


COLLINEAR_PSI_DEG = 15.0     # collinear_filaments: two pieces' directions within this
COLLINEAR_SLOPE = 0.15       # ... and the one's segment within half a step + this x the distance along of the other's axis


def collinear_filaments(filament_key, xy, psi_deg, reach: float, group=None) -> tuple[np.ndarray, int]:
    """Filaments of one micrograph that are pieces of one line, joined into one group: one physical filament traced
    (or picked) as two tubes with a gap. Segments of the two pieces nearer than a box length share pixels along the
    axis exactly as neighbours within one tube do, and after the screw symmetry is imposed that shared noise
    correlates the half maps (noise strips cut into two tubes in opposite halves: mean FSC of the symmetrised halves
    0.06 at low shells against 0.02), so the pieces belong in one half. Two segments of different filaments join them
    when they are within reach (the box length, in xy's units), their directions (psi_deg: the psi prior, axis
    (-cos psi, sin psi)) agree within COLLINEAR_PSI_DEG either way round, and each lies within half a segment step +
    COLLINEAR_SLOPE x the distance along of the other's axis - filaments side by side (a raft) stay apart.
    group: groups already made (touching_filaments') to start from. Returns (group per segment, filaments joined)."""
    from scipy.spatial import cKDTree
    key = np.asarray(filament_key).reshape(len(filament_key), -1)
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    psi = np.radians(np.asarray(psi_deg, np.float64).reshape(-1))
    ax = np.stack([-np.cos(psi), np.sin(psi)], 1)
    if group is None:
        fil = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
    else:
        fil = np.unique(np.asarray(group), return_inverse=True)[1].reshape(-1)
    nf = int(fil.max()) + 1 if len(fil) else 0
    if not reach > 0 or nf < 2:
        return fil, 0
    parent = np.arange(nf)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    steps = []
    o_ = np.argsort(fil, kind="stable")
    for j in np.split(o_, np.flatnonzero(np.diff(fil[o_])) + 1)[:2000]:
        if len(j) > 1:
            steps.append(cKDTree(xy[j]).query(xy[j], k=2)[0][:, 1])
    steps = np.concatenate(steps) if steps else np.zeros(0)
    steps = steps[steps > 0]
    step = float(np.median(steps)) if len(steps) else 0.0
    cos_tol = math.cos(math.radians(COLLINEAR_PSI_DEG))
    joined = 0
    mic = key[:, 0]
    for m in np.unique(mic):
        i = np.flatnonzero(mic == m)
        if len(np.unique(fil[i])) < 2:
            continue
        pr = cKDTree(xy[i]).query_pairs(float(reach), output_type="ndarray")
        if not len(pr):
            continue
        a, b = i[pr[:, 0]], i[pr[:, 1]]
        dif = fil[a] != fil[b]
        a, b = a[dif], b[dif]
        if not len(a):
            continue
        d = xy[b] - xy[a]
        par = np.abs((ax[a] * ax[b]).sum(1)) >= cos_tol
        ok = par
        for u in (ax[a], ax[b]):                          # the offset across each one's axis
            along = np.abs((d * u).sum(1))
            lat = np.abs(d[:, 0] * -u[:, 1] + d[:, 1] * u[:, 0])
            ok = ok & (lat <= 0.5 * step + COLLINEAR_SLOPE * along)
        for x, y in zip(a[ok], b[ok]):
            rx, ry = root(fil[x]), root(fil[y])
            if rx != ry:
                parent[max(rx, ry)] = min(rx, ry)
                joined += 1
    grp = np.asarray([root(f) for f in range(nf)])
    return grp[fil], joined


def split_groups(parts, rows=None, box_a: float = 0.0) -> tuple[np.ndarray, dict]:
    """The groups a new gold-standard split of filament segments keeps together, as (n, 2) keys (micrograph, group):
    (micrograph, tube), tubes that touch (touching_filaments) and - with psi priors, track lengths and the box length
    box_a (A) - tubes that are collinear pieces of one filament (collinear_filaments; the coordinates' scale from the
    segment step in the track lengths). parts: a RELION-format table (celMovie or rlnMicrographName, rlnHelicalTubeID,
    optional rlnCoordinateX / Y, rlnAnglePsiPrior, rlnHelicalTrackLengthAngst); rows: the rows used (None: all).
    Returns (keys, dict(touching, collinear) - pairs joined, collinear_assessed - True when collinear pieces could be
    looked for: the columns, a box length and at least 3 track steps to scale the coordinates)."""
    import pandas as pd
    if rows is not None:
        rows = np.asarray(rows, np.int64)
        u, inv = np.unique(rows, return_inverse=True)
        if len(u) < len(rows):      # an image in several rows (symmetry copies): the groups of the distinct images -
            k, info = split_groups(parts, u, box_a)     # a copy at distance 0 is no segment step
            return k[inv.reshape(-1)], info
    rows = slice(None) if rows is None else rows

    def col(c, typ, fill):
        return pd.to_numeric(parts[c], errors="coerce").fillna(fill).to_numpy(typ)[rows]
    tube = col("rlnHelicalTubeID", np.int64, -1)
    if "celMovie" in parts:
        mic = col("celMovie", np.int64, -1)
    elif "rlnMicrographName" in parts:
        mic = pd.factorize(parts["rlnMicrographName"].astype(str))[0].astype(np.int64)[rows]
    else:
        mic = np.zeros(len(tube), np.int64)
    key = np.stack([mic, tube], 1)
    info = dict(touching=0, collinear=0, collinear_assessed=False)
    if not ("rlnCoordinateX" in parts and "rlnCoordinateY" in parts) or not len(tube):
        return key, info
    xy = np.stack([col("rlnCoordinateX", np.float64, 0.0), col("rlnCoordinateY", np.float64, 0.0)], 1)
    grp, info["touching"] = touching_filaments(key, xy)
    if box_a > 0 and "rlnAnglePsiPrior" in parts and "rlnHelicalTrackLengthAngst" in parts:
        tr = col("rlnHelicalTrackLengthAngst", np.float64, np.nan)
        fil = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
        o = np.lexsort((tr, fil))
        same = fil[o][1:] == fil[o][:-1]
        da = np.diff(tr[o])[same]                           # the step in A (track) and in the coordinates' units
        dx = np.linalg.norm(np.diff(xy[o], axis=0), axis=1)[same]
        good = np.isfinite(da) & (da > 0) & (dx > 0)
        if good.sum() >= 3:
            scale = float(np.median(dx[good]) / np.median(da[good]))
            info["collinear_assessed"] = True
            grp, info["collinear"] = collinear_filaments(key, xy, col("rlnAnglePsiPrior", np.float64, 0.0),
                                                         box_a * scale, group=grp)
    return np.stack([mic, grp], 1), info


def parts_halves(parts, seed: int = 1, box_a: float = 0.0):
    """Half sets (0 / 1 per row) of a RELION-format particle table of filament segments, every filament - (micrograph,
    rlnHelicalTubeID), touching ones and (box_a, the box length in A, given) collinear pieces together: split_groups -
    in one half; None without tube ids. The micrograph is celMovie (a project's particles), else rlnMicrographName,
    else one for all rows (tube ids then join across micrographs: larger groups, never a filament split)."""
    if parts is None or "rlnHelicalTubeID" not in parts or not len(parts):
        return None
    return half_sets(split_groups(parts, None, box_a)[0], seed)


def touching_filaments(filament_key, xy, frac: float = 0.5) -> tuple[np.ndarray, int]:
    """Filaments of one micrograph whose segments come closer than frac x the median segment step (along a filament)
    joined into one group: the same filament picked twice (EMPIAR-10230's PHF and SF lists hold ~8 % such segments,
    the same pixels under two tube ids) or two filaments crossing. Their images share pixels, so they must sit in one
    gold-standard half. filament_key: (n, k) with the micrograph id first; xy (n, 2) micrograph coordinates. Returns
    (group per segment (n,), filaments joined)."""
    from scipy.spatial import cKDTree
    key = np.asarray(filament_key).reshape(len(filament_key), -1)
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    _, fil = np.unique(key, axis=0, return_inverse=True)
    fil = fil.reshape(-1)
    nf = int(fil.max()) + 1 if len(fil) else 0
    parent = np.arange(nf)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    steps = []                           # the step: each segment's nearest other segment of its own filament
    o_ = np.argsort(fil, kind="stable")
    groups = np.split(o_, np.flatnonzero(np.diff(fil[o_])) + 1)
    for j in groups[:2000]:              # (a sample of filaments is plenty for a median)
        if len(j) > 1:
            d, _ = cKDTree(xy[j]).query(xy[j], k=2)
            steps.append(d[:, 1])
    steps = np.concatenate(steps) if steps else np.zeros(0)
    steps = steps[steps > 0]
    if not len(steps):
        return fil, 0
    r = frac * float(np.median(steps))
    joined = 0
    mic = key[:, 0]
    for m in np.unique(mic):
        i = np.flatnonzero(mic == m)
        if len(np.unique(fil[i])) < 2:
            continue
        pr = cKDTree(xy[i]).query_pairs(r, output_type="ndarray")
        for a, b in pr:
            ra, rb = root(fil[i[a]]), root(fil[i[b]])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
                joined += 1
    grp = np.asarray([root(f) for f in range(nf)])
    return grp[fil], joined


def tube_mask(box: int, psi_deg, width_px: float, soft_px: float = 2.0) -> np.ndarray:
    """(n, box, box) soft masks of the tube (the filament along psi through the box centre, width_px wide)."""
    d = direction_from_psi(np.atleast_1d(psi_deg))
    c = np.arange(box) - box // 2
    yy, xx = np.meshgrid(c, c, indexing="ij")
    v = np.abs(xx[None] * d[:, 1, None, None] - yy[None] * d[:, 0, None, None])     # distance across the axis
    e = np.clip((v - 0.5 * width_px) / max(soft_px, 1e-6), 0, 1)
    return (0.5 * (1 + np.cos(np.pi * e))).astype(np.float32)


NORM_MIN_BG = 0.02      # normalize_segments: at least this share of the box's disk (and 32 px) beside the tube
#                         to measure a background on; fewer - a box too tight for the filament - keep the image


def normalize_segments(imgs: np.ndarray, psi_deg, width_px: float, info: dict | None = None) -> np.ndarray:
    """Segments normalised to zero mean, unit standard deviation over the background beside the tube (more than
    0.6 width from the axis, inside the box's inscribed circle) - picking.extract's background ring holds the
    filament itself where it leaves the box. An image with too little background beside the tube (NORM_MIN_BG: a box
    too tight for the filament) or a flat one keeps its input normalisation (picking.extract's); info (a dict, given)
    gets no_background = how many."""
    x = np.asarray(imgs, np.float32)
    n, b, _ = x.shape
    psi = np.broadcast_to(np.atleast_1d(np.asarray(psi_deg, np.float64)), (n,))
    c = np.arange(b) - b // 2
    disk = (np.sqrt(c[:, None] ** 2 + c[None, :] ** 2) < 0.48 * b).astype(np.float32)
    axis = c.astype(np.float32)
    out = np.empty_like(x)
    min_bg = max(32.0, NORM_MIN_BG * float(disk.sum()))
    directions = direction_from_psi(psi).astype(np.float32)
    # Bound each worker's temporary mask to 2 MiB or one image. NumPy
    # vectorizes the pixel operations and releases the GIL for large arrays.
    chunk = max(1, (1 << 19) // (b * b))

    def normalize(i: int) -> int:
        rows = slice(i, i + chunk)
        xi, dst = x[rows], out[rows]
        d = directions[rows]
        # Multiply each coordinate just once, then broadcast across the box.
        dx = d[:, 1, None] * axis
        dy = d[:, 0, None] * axis
        bg = dx[:, None, :] - dy[:, :, None]
        np.abs(bg, out=bg)
        np.greater(bg, 0.6 * width_px, out=bg)
        bg *= disk
        cnt = bg.sum((1, 2), dtype=np.float64)
        denom = np.maximum(cnt, 1)
        m1 = np.einsum("nij,nij->n", xi, bg, dtype=np.float64) / denom
        # Reuse the destination for the squared image. Keep the original
        # float32 square and float64 moment reductions in the same order.
        np.square(xi, out=dst)
        m2 = np.einsum("nij,nij->n", dst, bg, dtype=np.float64) / denom
        sd = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
        ok = (cnt >= min_bg) & (sd > 1e-6)
        np.subtract(xi, m1.astype(np.float32)[:, None, None], out=dst)
        dst /= np.where(ok, sd, 1.0).astype(np.float32)[:, None, None]
        if not ok.all():
            np.copyto(dst, xi, where=~ok[:, None, None])
        return int((~ok).sum())

    starts = range(0, n, chunk)
    workers = min(4, torch.get_num_threads(), len(starts))
    if workers > 1 and x.size >= 4 << 20:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            kept = sum(pool.map(normalize, starts))
    else:
        kept = sum(map(normalize, starts))
    if info is not None:
        info["no_background"] = kept
    return out


# --------------------------------------------------------------------------- simulation (tests, benchmarks)
def simulate_filaments(shape: tuple[int, int], apix: float, rise_a: float, twist_deg: float, unit: np.ndarray,
                       n_filaments: int = 6, length_a: tuple[float, float] = (800.0, 1600.0),
                       max_curvature_deg_per_100a: float = 2.0, sigma_a: float = 3.0, noise: float = 1.0,
                       defocus_a: float | None = 15000.0, optics=None, seed: int = 0, dev=None,
                       layout: list | None = None):
    """A micrograph (ny, nx) with filaments: the helix of `unit` (helical frame, A; helical.helix_points) along arcs
    of constant curvature, each subunit projected analytically at its side-view pose (image = A @ r, A = euler(rot,
    90, psi) with psi = psi_from_direction of the local filament direction; rot advances with the twist), protein
    dark (minus the projection, times the CTF -sin(chi) if defocus_a), plus white noise of standard deviation
    `noise` x the filaments' mean projected density (the projection low-passed to 20 A, median on the axes) per
    pixel. Returns (mic tensor, truth) - truth: per filament its axis inside the micrograph every 10 A 'path_a'
    (m, 2), there psi 'psi_deg' (m,) and arc length from the filament's middle 's_a' (m,), and its 'length_a'.
    layout: the filaments given instead of random ones, each dict(centre_a=(x, y), angle_deg, length_a,
    curvature_deg_per_100a=0) (crossings, filaments running off the micrograph, ...)."""
    from .abinitio import euler_to_matrix
    from .engine import Optics
    dev = dev or gpu.default()
    optics = optics or Optics(300.0, 2.7, 0.07)
    rng = np.random.default_rng(seed)
    ny, nx = shape
    unit = np.asarray(unit, np.float64).reshape(-1, 3)
    pts2, truth = [], []
    for f in range(len(layout) if layout is not None else n_filaments):
        L = rng.uniform(*length_a)
        kap = math.radians(rng.uniform(-1, 1) * max_curvature_deg_per_100a) / 100.0     # rad / A
        th0 = rng.uniform(0, 2 * math.pi)
        c0 = np.array([rng.uniform(0.15, 0.85) * nx * apix, rng.uniform(0.15, 0.85) * ny * apix])
        if layout is not None:
            g = layout[f]
            L, th0, c0 = float(g["length_a"]), math.radians(g["angle_deg"]), np.asarray(g["centre_a"], np.float64)
            kap = math.radians(g.get("curvature_deg_per_100a", 0.0)) / 100.0
        s = np.arange(-0.5 * L, 0.5 * L, rise_a)
        th = th0 + kap * s
        # arc: c(s) = c0 + integral of (cos th, sin th) ds
        ss = np.linspace(-0.5 * L, 0.5 * L, 4001)
        tt = th0 + kap * ss
        cx = c0[0] + np.concatenate([[0], np.cumsum(np.cos(tt[1:]) * np.diff(ss))])
        cy = c0[1] + np.concatenate([[0], np.cumsum(np.sin(tt[1:]) * np.diff(ss))])
        cx -= np.interp(0, ss, cx) - c0[0]
        cy -= np.interp(0, ss, cy) - c0[1]
        px, py = np.interp(s, ss, cx), np.interp(s, ss, cy)
        psi = psi_from_direction(np.cos(th), np.sin(th))
        n_s = len(s)
        As = euler_to_matrix(torch.full((n_s,), rng.uniform(0, 360)), torch.full((n_s,), 90.0),
                             torch.as_tensor(psi, dtype=torch.float32)).double().numpy()
        for j, A in enumerate(As):
            a = math.radians(j * twist_deg)
            ca, sa = math.cos(a), math.sin(a)
            u = np.stack([ca * unit[:, 0] - sa * unit[:, 1], sa * unit[:, 0] + ca * unit[:, 1], unit[:, 2]], 1)
            im = u @ A.T                                       # image coordinates of the subunit's points
            pts2.append(np.stack([px[j] + im[:, 0], py[j] + im[:, 1]], 1))
        keep = (cx > 0) & (cx < nx * apix) & (cy > 0) & (cy < ny * apix)
        sel = np.flatnonzero(keep)[::max(1, int(round(10.0 / (L / 4000))))]
        truth.append(dict(path_a=np.stack([cx[sel], cy[sel]], 1), s_a=ss[sel], length_a=L,
                          psi_deg=psi_from_direction(np.cos(tt[sel]), np.sin(tt[sel]))))
    P = np.concatenate(pts2)
    # splat (bilinear) and blur with the Gaussian: the projection of Gaussian blobs
    img = torch.zeros(ny * nx, device=dev, dtype=gpu.wide(dev))
    x, y = P[:, 0] / apix, P[:, 1] / apix
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for dx_, dy_, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx_, y0 + dy_
        ok = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
        img.index_add_(0, torch.as_tensor(yi[ok] * nx + xi[ok], device=dev),
                        torch.as_tensor(wt[ok], dtype=img.dtype, device=dev))
    img = img.view(ny, nx).float()
    ky, kx = _grid(ny, nx, apix, dev)
    Fp = torch.fft.rfft2(img) * torch.exp(-2 * math.pi ** 2 * sigma_a ** 2 * (ky * ky + kx * kx))
    Fm = -Fp * (_sin_chi(ny, nx, apix, defocus_a, defocus_a, 0.0, optics, dev) if defocus_a else 1.0)
    clean = torch.fft.irfft2(Fm, s=(ny, nx))
    g = torch.Generator(device="cpu").manual_seed(seed)
    # the filaments' mean projected density: the projection low-passed to 20 A, its value on the axes
    lp = torch.fft.irfft2(Fp * torch.exp(-2 * math.pi ** 2 * 10.0 ** 2 * (ky * ky + kx * kx)), s=(ny, nx))
    path = np.concatenate([t["path_a"] for t in truth]) / apix
    on = lp[torch.as_tensor(path[:, 1].round().astype(int).clip(0, ny - 1)),
            torch.as_tensor(path[:, 0].round().astype(int).clip(0, nx - 1))]
    sig = float(on.median())
    mic = clean + noise * sig * torch.randn(ny, nx, generator=g).to(dev)
    return mic, truth


def recall(c: FilamentCandidates, truth: list, tol_a: float, psi_tol_deg: float,
           extent_a: tuple[float, float] | None = None, edge_a: float = 0.0, end_a: float = 0.0) -> dict:
    """Scores of traced segments against simulated filaments (simulate_filaments' truth): recall = share of the true
    axis points (every 10 A; those within edge_a of the micrograph's edges, extent_a = (width, height) A, left out)
    with a segment centre within hypot(tol_a, step / 2), recall_interior the same without the end_a at each end of a
    filament; precision = share of segments within tol_a of a true axis;
    their median distance; psi error (mod 180) of those segments; true filaments split over several traces, traces
    over several filaments, true filaments missed."""
    from scipy.spatial import cKDTree
    path = np.concatenate([t["path_a"] for t in truth])
    tpsi = np.concatenate([t["psi_deg"] for t in truth])
    tid = np.concatenate([np.full(len(t["path_a"]), i) for i, t in enumerate(truth)])
    inner = np.ones(len(path), bool)
    if extent_a is not None and edge_a > 0:
        inner = ((path[:, 0] >= edge_a) & (path[:, 0] <= extent_a[0] - edge_a) & (path[:, 1] >= edge_a)
                 & (path[:, 1] <= extent_a[1] - edge_a))
    out = dict(segments=int(len(c.xy_a)), filaments=int(len(c.traces)), true_filaments=len(truth))
    if not len(c.xy_a):
        return dict(out, precision=0.0, recall=0.0)
    d, j = cKDTree(path).query(c.xy_a)
    good = d <= tol_a
    err = np.abs((c.psi_prior_deg - tpsi[j] + 90) % 180 - 90)
    out.update(precision=float(good.mean()), median_dist_a=float(np.median(d[good])) if good.any() else None,
               psi_err_median_deg=float(np.median(err[good])) if good.any() else None,
               psi_err_p95_deg=float(np.percentile(err[good], 95)) if good.any() else None,
               psi_ok=float((err[good] <= psi_tol_deg).mean()) if good.any() else 0.0)
    # recall: true axis points (the part away from the micrograph edges) covered by a segment within
    # max(tol, step / 2) along the axis
    tree = cKDTree(c.xy_a)
    if np.isfinite(c.step_a) and c.step_a > 0:   # the step the segments were placed at (a selection's spacing would
        step = float(c.step_a)                   # read a cut filament's gap as a step); candidates made without it:
    else:                                        # their median move along a filament
        step = float(np.median(np.diff(c.track_len_a)[np.diff(c.filament_id) == 0])) if len(c.xy_a) > 1 else tol_a
    dd, _ = tree.query(path[inner])
    hit = dd <= math.hypot(tol_a, 0.5 * step)
    out["recall"] = float(hit.mean())
    # the same without the filaments' own ends (end_a of each: a segment needs both halves of the bar to score)
    if "s_a" in truth[0]:
        s = np.concatenate([np.abs(t["s_a"]) - 0.5 * t["length_a"] for t in truth])[inner]
        far = s < -end_a
        out["recall_interior"] = float(hit[far].mean()) if far.any() else None
    # one trace per true filament: true filaments touched by more than one trace (split), traces on several (merged)
    pairs = {(int(tid[jj]), int(f)) for jj, f, g_ in zip(j, c.filament_id, good) if g_}
    per_true = np.bincount([p[0] for p in pairs], minlength=len(truth))
    per_trace = np.bincount([p[1] for p in pairs])
    out.update(split=int((per_true > 1).sum()), merged=int((per_trace > 1).sum()), missed=int((per_true == 0).sum()))
    return out


# --------------------------------------------------------------------------- figure
@themed
def filaments_figure(path: str, c: FilamentCandidates, title_: str = "Filaments", step_draw: int = 1,
                     keep: np.ndarray | None = None, score_label: str = "bar score, robust z"):
    """The prepared micrograph (keep_maps=True) with the traces and segment centres, and the score map. keep: the
    segments kept (default select(c)); filaments not kept are drawn dashed and grey."""
    im, sc, wa = c.work["image"], c.work["score"], c.work["apix"]
    kept = np.zeros(len(c.xy_a), bool)
    kept[select(c) if keep is None else keep] = True
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=top(fig, 0.7), bottom=0.02, wspace=0.03)
    axs[0].imshow(norm_img(im), cmap="gray")
    lo = min(float(c.thresholds[0]), float(np.max(sc)) - 1e-6) if c.thresholds else None
    axs[1].imshow(sc, cmap=T.density, vmin=lo)
    n_kept = 0
    for i, tr in enumerate(c.traces):
        k = c.filament_id == i + 1
        on = bool(kept[k].any())
        n_kept += on
        col = T.series[i % len(T.series)] if on else T.ink3
        tr = pk.xy_to_px(tr, wa)
        for ax in axs:
            ax.plot(tr[:, 0], tr[:, 1], color=col, lw=1.0, alpha=0.8, ls="-" if on else "--")
        if on:
            seg = pk.xy_to_px(c.xy_a[k & kept], wa)[::step_draw]
            axs[0].plot(seg[:, 0], seg[:, 1], "o", ms=2.5, color=col)
    for ax in axs:
        image_axes(ax)
    th = c.default_threshold
    title(fig, title_, f"{n_kept} of {len(c.traces)} filaments kept, {int(kept.sum())} segments; {score_label}"
          + (f": followed >= {c.thresholds[0]:.3g}, seeds >= {c.thresholds[1]:.3g}" if c.thresholds else "")
          + (f", filaments kept >= {th:.3g}" if th is not None and np.isfinite(th) else ""))
    fig.savefig(path, dpi=110)
    plt.close(fig)
