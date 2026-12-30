# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Membranes in single-particle micrographs: vesicle bilayers traced as curves, for
picking relative to the membrane and for removing the membrane from particle images. The 2D analogue of
membranes.py (tomograms); the code is our own.

The model. A lipid bilayer seen edge-on in a phase-flipped micrograph is two dense lines (the head-group layers)
`bilayer_a` apart (~35-40 A; 37 A on our membrane-vesicle data set, from the radial profile of a vesicle) with the less
dense acyl chains between them. On the micrograph binned to bilayer_a / WORK_DIVISOR per pixel, phase-flipped and
band-passed (`prepare`), a matched filter (`bilayer_response`) correlates the image with n_dirs oriented kernels:
two Gaussian lines (sigma `leaflet_a`) bilayer_a apart across the normal theta_d, under a Gaussian window (sigma
`along_a`) along the membrane, zero-mean and of unit norm; the response is the best kernel's correlation and theta_d
its normal. It is put in units of a null - the same filter on a copy of the image with its radially averaged
amplitude spectrum and random phases (`phase_randomised`; each frequency's own amplitude kept the detector's axis
pattern, which came back as straight stripes scored above the membranes). The generic Hessian ridge measure of
membranes.py did not separate a vesicle's rim from the textured, protein-rich background of those micrographs
(rim at 0.3-0.65 of the null's top 0.1 %); the two-line filter put most of the rim above it.

Stick voting (as membranes.py's plate voting, in 2D): each pixel's positive z is spread along its own tangent by an
anisotropic Gaussian (sigma `bridge_a` along, `leaflet_a` across), the tangents binned softly into N_DIRS directions
(one FFT product each); the votes V_d form a tensor T = sum_d V_d t_d t_d^T whose stick saliency l1 - l2 is high
where the votes agree on one direction (a membrane: gaps up to ~bridge_a filled) and low where short pieces of many
directions meet (protein texture, noise). Thinning keeps the saliency where it is not lower one pixel either way
along the voted normal, so a membrane becomes a curve a pixel or two wide.

Threshold: NULL_FACTOR x the saliency the top NULL_SHARE of the null copy's thinned pixels exceed (the user's value
replaces it); curves = connected thinned pixels above `low` x threshold that reach the threshold (hysteresis), kept
when longer than `min_length_a`; pixels the caller vetoes (`veto`: the region map's carbon edges and film) are left
out first. Each point is moved to the saliency's sub-pixel maximum along its normal (a parabola through three samples).

Sides and normals. Each curve gets an outward direction: a circle fitted to its points (algebraic fit) when the
curve bends (it spans at least MIN_ARC_DEG of the circle with a radial rms under a quarter of the radius and under
MAX_RMS_BILAYERS x the bilayer: sides "circle"), the outward normal pointing away from the centre; a shorter arc that still bows one way (at least
MIN_SAGITTA_A off its chord, more than twice its radial rms: "concave") away from its fitted centre too; else (a
straight piece: "density", not decided) the side with the lower projected density within `side_probe_a` is the
outside. `decided` (circle / concave) is what Pick membrane along's signed offset needs. Every pixel of the binned micrograph then has the signed distance to the nearest
membrane point (positive outside) and that point's outward normal angle: what picking relative to the membrane and
the particles' in-plane angle prior use.

    mm = trace(mic, apix, ctf, optics)                          # MembraneMap (mic's device; ~0.1 s at 5760 x 4092)
    d, ang, cid = mm.near(xy_a)                                 # signed distance (A, + outside), normal angle (deg), curve
    np.savez_compressed(path, **mm.full.compact())              # every curve; load(path) = select() + the distance map
    mm2 = select(load_all(path), 1.5, 500.0)                    # other curves at a stricter peak / length: no tracing

Whole vesicles (`TraceParams.vesicles`, on): a vesicle's rim is often too faint or too crowded with protein for stick voting
to follow it all round (pieces of 150-370 A), but the whole ring carries many times that evidence. vesiclefit.py adds it up:
every pixel with a bilayer response votes along its normal for the circle centres it could lie on (a circle accumulator
per radius, 140-3000 A), each maximum is checked round the whole rim (the strongest aligned answer of the filter within
14 A of the contour, every 14 A), refined (circle; an ellipse only when it explains the rim clearly better), snapped
onto the bilayer's ridge and kept as one closed contour (sides "circle", outward normals) when its rim score reaches
VESICLE_OBJECTIVE; a ring inside a stronger vesicle's lumen (the protein's texture) or one that runs on another's rim is
dropped (vesiclefit.dedupe). The contour is the whole closed curve, gaps bridged; only what lies outside the micrograph's
valid area or in the veto is left out. Plain curves running along it are its side lobes (`grouped`, as _group_arcs).

Selection without tracing (the Pick page's membrane threshold and least length): trace_all keeps every curve grown at
the hysteresis's lower level (low x threshold) and at least STORE_MIN_LENGTH_A long, each with its peak (highest
saliency / threshold), median saliency and length, and the side-lobe pairs; select(factor, length) keeps the curves
whose peak reaches factor (>= low) and length the least length, strongest first, side lobes of a kept stronger curve
left out - trace()'s own rules, so a selection is the trace those two values would have given.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from . import gpu

N_DIRS = 16                    # stick voting: tangent directions over 180 deg
FILTER_DIRS = 24               # bilayer filter: kernel orientations over 180 deg (7.5 deg apart)
DIR_KAPPA = 4.0                # soft binning of a tangent into them: weight exp(kappa (cos^2(theta - theta_d) - 1))
NULL_SHARE = 1e-3              # threshold: the null's top share of thinned pixels above it ...
NULL_FACTOR = 1.5              # ... times this
MIN_ARC_DEG = 40.0             # a curve spanning at least this much of its fitted circle: sides from the circle
MIN_SAGITTA_A = 30.0           # a shorter arc: sides from its concavity when it bows at least this much (A) off its
                               # chord, by more than twice its radial rms (a curve that bends one way); else undecided
MAX_RMS_BILAYERS = 0.5         # circle / concave sides only for a curve within this many bilayer thicknesses (rms) of
                               # its fitted circle (real vesicle arcs: 4-12 A; a wavy edge: 30-70 A)
MAX_RADIUS_A = 20000.0         # ... and a fitted radius at most this (a straighter piece: sides from the density)
WORK_DIVISOR = 8.0             # work pixel = max(apix, bilayer_a / this)
STORE_MIN_LENGTH_A = 100.0     # the full map (trace_all) keeps every curve at least this long, whatever its peak:
                               # select() then shows / hides curves by peak (x the threshold) and length with no tracing
GROUP_FLOOR = 0.35             # _group_arcs: fragments are thinned pixels above this x threshold (no seed needed) ...
GROUP_MIN_FRAG_A = 100.0       # ... at least this long
GROUP_GAP_A = 350.0            # a fragment joins a group when its nearest point is within this of the group's ...
GROUP_RMS_A = 6.0              # ... and the group's circle fit (radial rms) stays under this
GROUP_RADIUS_A = (150.0, 1500.0)   # the joint circle's radius range (small vesicles)
GROUP_MIN_LENGTH_A = 400.0     # a group is kept with at least this traced length (fragments, kept curves included) ...
GROUP_MEDIAN = 0.4             # ... a median thinned saliency of its new fragments >= this x threshold (its peak, as
                               # select() reads it, = that median / GROUP_MEDIAN) ...
GROUP_MIN_ARC_DEG = 60.0       # ... spanning at least this much of its circle, and at least two pieces
GROUP_FILL_A = 250.0           # gaps along the group's circle up to this are filled where the bilayer filter answers
GROUP_FILL_Z = 1.0             # (its z, as saliency() normalises it, > this within GROUP_FILL_NEAR_A)
GROUP_FILL_NEAR_A = 15.0


@dataclass
class TraceParams:
    bilayer_a: float = 37.0            # distance between the bilayer's two head-group lines (A)
    leaflet_a: float = 8.0             # Gaussian width (sigma, A) of each line in the filter
    along_a: float = 60.0              # filter window along the membrane (sigma, A)
    dark: bool = True                  # membrane denser than the solvent shows dark (cryo); False for negative stain
    bridge_a: float = 150.0            # stick voting reach along a membrane (A): gaps up to about this are bridged
    threshold: float | None = None     # saliency threshold (units of the null's noise); None: from the null copy
    low: float = 0.5                   # hysteresis: curves grow down to low x threshold
    min_length_a: float = 300.0        # curves shorter than this are dropped (select: every curve down to
                                       # STORE_MIN_LENGTH_A is kept in the full map, so this can change without tracing)
    select: float = 1.0                # curves kept whose peak saliency reaches this x the threshold (>= low: every curve
                                       # grown at low x threshold is in the full map; Pick membrane_threshold)
    side_probe_a: float = 200.0        # straight pieces: density compared on both sides out to this distance
    max_dist_a: float = 2000.0         # distance maps are cut here
    group_arcs: bool = True            # faint fragments of one vesicle's outline joined by a common circle (_group_arcs)
    vesicles: bool = True              # whole vesicles from the circle accumulator (vesiclefit, _vesicle_curves)


def work_apix(apix: float, bilayer_a: float) -> float:
    return max(float(apix), float(bilayer_a) / WORK_DIVISOR)


# ------------------------------------------------------------------------------------------------ the image
def prepare(mic: torch.Tensor, apix: float, bilayer_a: float, ctf=None, optics=None, dark: bool = True):
    """The micrograph binned to work_apix, phase-flipped (when a CTF is given), band-passed from ~40 x the bilayer
    down to ~bilayer / 3, dense matter bright, unit variance: (image, picking.WorkApix)."""
    from . import picking as pk
    from .preprocess import crop_half
    ny, nx = mic.shape
    wa = work_apix(apix, bilayer_a)
    my, mx = int(round(ny * apix / wa / 2)) * 2, int(round(nx * apix / wa / 2)) * 2
    wa = pk.WorkApix(apix * ny / my, apix * nx / mx)
    F = crop_half(torch.fft.rfft2(mic.float(), norm="forward"), my, mx)
    if ctf is not None and optics is not None and not getattr(optics, "no_ctf", False) \
            and (ctf.defocus_u or 0) + (ctf.defocus_v or 0) > 0:
        F = F * pk.ctf_sign(my, mx, wa, ctf.defocus_u, ctf.defocus_v, ctf.angle, optics, mic.device,
                             getattr(ctf, "phase_shift", 0.0) or 0.0)
    ky = torch.fft.fftfreq(my, d=float(wa), device=mic.device)[:, None]
    kx = torch.fft.rfftfreq(mx, d=float(wa), device=mic.device)[None, :]
    k2 = ky * ky + kx * kx
    F = F * (1 - torch.exp(-k2 * (40 * bilayer_a) ** 2)) * torch.exp(-k2 * (bilayer_a / 3) ** 2)
    F = F * (-1.0 if dark else 1.0)
    F[0, 0] = 0
    img = torch.fft.irfft2(F, s=(my, mx), norm="forward")
    img = img - img.median()
    s = 1.4826 * (img - img.median()).abs().median()
    return img / s.clamp_min(1e-9), wa


def phase_randomised(img: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Noise with the image's radially averaged amplitude spectrum and random phases (Hermitian through irfft2)."""
    H, W = img.shape
    F = torch.fft.rfft2(img)
    ky = torch.fft.fftfreq(H, device=img.device)[:, None] * H
    kx = torch.fft.rfftfreq(W, device=img.device)[None, :] * H
    shell = torch.sqrt(ky * ky + kx * kx).round().long().clamp_max(H)
    amp = F.abs().flatten()
    rad = torch.zeros(H + 1, device=img.device).index_add_(0, shell.flatten(), amp * amp)
    cnt = torch.zeros(H + 1, device=img.device).index_add_(0, shell.flatten(), torch.ones_like(amp))
    A = torch.sqrt(rad / cnt.clamp_min(1))[shell]
    g = torch.Generator(device="cpu").manual_seed(seed)
    ph = torch.rand(F.shape, generator=g).to(img.device) * (2 * math.pi)
    out = torch.fft.irfft2(A * torch.exp(1j * ph), s=img.shape)
    return out * (img.std() / out.std().clamp_min(1e-12))


# ------------------------------------------------------------------------------------------------ bilayer filter
def bilayer_kernel(n_dirs: int, sep_px: float, leaflet_px: float, along_px: float, size: int, dev) -> torch.Tensor:
    """(n_dirs, size, size) zero-mean, unit-norm kernels: two Gaussian lines (sigma leaflet_px) sep_px apart across
    the normal theta_d = d pi / n_dirs, under a Gaussian window (sigma along_px) along the membrane. The across profile
    is zero-mean within +-(sep / 2 + 3 leaflet), so a uniform slope or one wide bar answers less than two lines."""
    c = size // 2
    y, x = torch.meshgrid(torch.arange(size, device=dev, dtype=torch.float32) - c,
                          torch.arange(size, device=dev, dtype=torch.float32) - c, indexing="ij")
    out = []
    half = 0.5 * sep_px + 3 * leaflet_px
    for d in range(n_dirs):
        t = d * math.pi / n_dirs
        u = x * math.cos(t) + y * math.sin(t)              # across (along the normal)
        v = -x * math.sin(t) + y * math.cos(t)             # along the membrane
        prof = torch.exp(-0.5 * ((u - 0.5 * sep_px) / leaflet_px) ** 2) \
            + torch.exp(-0.5 * ((u + 0.5 * sep_px) / leaflet_px) ** 2)
        w = torch.exp(-0.5 * (v / along_px) ** 2) * (u.abs() <= half).float()
        k = prof * w
        k = k - w * (k.sum() / w.sum())
        out.append(k / k.norm().clamp_min(1e-12))
    return torch.stack(out)


def bilayer_response(img: torch.Tensor, wa: float, sep_a: float, leaflet_a: float, along_a: float,
                     n_dirs: int = FILTER_DIRS):
    """The best of n_dirs oriented bilayer kernels per pixel and its normal angle (radians, [0, pi)); correlations as
    FFT products on a reflect-padded copy."""
    H, W = img.shape
    sep, lf, al = sep_a / float(wa), leaflet_a / float(wa), along_a / float(wa)
    size = int(2 * math.ceil(max(3 * al, 0.5 * sep + 3 * lf)) + 1)
    r = size // 2
    xp = torch.nn.functional.pad(img[None, None], (r, r, r, r), mode="reflect")[0, 0]
    shp = xp.shape
    Fx = torch.fft.rfft2(xp)
    best = torch.full_like(img, -float("inf"))
    ang = torch.zeros_like(img)
    ks = bilayer_kernel(n_dirs, sep, lf, al, size, img.device)
    kp = torch.zeros(shp, device=img.device)
    for d in range(n_dirs):
        kp.zero_()
        kp[:size, :size] = ks[d]
        c = torch.fft.irfft2(Fx * torch.conj(torch.fft.rfft2(torch.roll(kp, (-r, -r), (0, 1)))), s=shp)[r:r + H, r:r + W]
        m = c > best
        best = torch.where(m, c, best)
        ang = torch.where(m, torch.full_like(ang, d * math.pi / n_dirs), ang)
    return best, ang


# ------------------------------------------------------------------------------------------------ voting, thinning
def stick_vote(R: torch.Tensor, ang_n: torch.Tensor, sigma_along: float, sigma_across: float,
               n_dirs: int = N_DIRS, kappa: float = DIR_KAPPA):
    """Votes along each pixel's tangent (perpendicular to its normal ang_n): the stick saliency l1 - l2 of the vote
    tensor and the voted normal angle (radians, [0, pi))."""
    H, W = R.shape
    dev = R.device
    p = int(math.ceil(3 * sigma_along))
    shp = (H + 2 * p, W + 2 * p)
    ky = torch.fft.fftfreq(shp[0], device=dev)[:, None]
    kx = torch.fft.rfftfreq(shp[1], device=dev)[None, :]
    tang = ang_n + 0.5 * math.pi
    thetas = [d * math.pi / n_dirs for d in range(n_dirs)]

    def w(t):
        return torch.exp(kappa * (torch.cos(tang - t) ** 2 - 1))
    tot = sum(w(t) for t in thetas)
    Rn = R / tot.clamp_min(1e-12)
    Txx, Tyy, Txy = torch.zeros_like(R), torch.zeros_like(R), torch.zeros_like(R)
    buf = torch.zeros(shp, device=dev)
    for t in thetas:
        buf[p:p + H, p:p + W] = Rn * w(t)
        F = torch.fft.rfft2(buf)
        c, s = math.cos(t), math.sin(t)
        ka = kx * c + ky * s                         # frequency along the tangent
        kc = -kx * s + ky * c                        # across
        F *= torch.exp(-2 * math.pi ** 2 * (sigma_along ** 2 * ka * ka + sigma_across ** 2 * kc * kc))
        V = torch.fft.irfft2(F, s=shp)[p:p + H, p:p + W].clamp_min(0)
        Txx.add_(V, alpha=c * c)
        Tyy.add_(V, alpha=s * s)
        Txy.add_(V, alpha=c * s)
    df = torch.sqrt((0.5 * (Txx - Tyy)) ** 2 + Txy * Txy)
    t_ang = 0.5 * torch.atan2(2 * Txy, Txx - Tyy)    # first eigenvector: the voted tangent
    return 2 * df, torch.remainder(t_ang + 0.5 * math.pi, math.pi)


def _sample(S: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    H, W = S.shape
    g = torch.stack([x * (2.0 / max(W - 1, 1)) - 1, y * (2.0 / max(H - 1, 1)) - 1], -1)
    return torch.nn.functional.grid_sample(S[None, None], g.reshape(1, 1, -1, 2), mode="bilinear",
                                           padding_mode="border", align_corners=True).reshape(x.shape)


def thin(S: torch.Tensor, ang_n: torch.Tensor) -> torch.Tensor:
    """S kept where it is not lower than S one pixel either way along the normal (bilinear), else 0."""
    H, W = S.shape
    gy, gx = torch.meshgrid(torch.arange(H, device=S.device, dtype=torch.float32),
                            torch.arange(W, device=S.device, dtype=torch.float32), indexing="ij")
    nx, ny = torch.cos(ang_n), torch.sin(ang_n)
    keep = (S >= _sample(S, gx + nx, gy + ny)) & (S >= _sample(S, gx - nx, gy - ny))
    return torch.where(keep, S, torch.zeros_like(S))


def saliency(img: torch.Tensor, wa: float, p: TraceParams, norm: tuple | None = None, with_response: bool = False):
    """(stick saliency, voted normal angle, (mean, sd) of the filter used to put it in z units) of a prepared image;
    norm: that (mean, sd), else the image's own. with_response: also the filter's z (not clamped) and normal angles."""
    B, A = bilayer_response(img, wa, p.bilayer_a, p.leaflet_a, p.along_a)
    if norm is None:
        norm = (float(B.mean()), float(B.std()))
    zraw = (B - norm[0]) / max(norm[1], 1e-12)
    z = zraw.clamp_min(0)
    sal, an = stick_vote(z, A, p.bridge_a / float(wa), p.leaflet_a / float(wa))
    return (sal, an, norm, zraw, A) if with_response else (sal, an, norm)


# ------------------------------------------------------------------------------------------------ curves
@dataclass
class MembraneMap:
    """A micrograph's traced membranes. Points at the work pixel (x, y in A from the micrograph's corner, as picks),
    their outward normal angle (deg, image x towards y) and curve index; per curve its length, fitted circle and how
    its sides were decided; dist (h, w) the signed distance (A, + outside) to the nearest membrane point and nidx the
    index of that point (-1 beyond max_dist_a)."""
    wa: float
    wa_x: float
    shape: tuple
    xy_a: np.ndarray                   # (n, 2) float32
    normal_deg: np.ndarray             # (n,) float32, outward
    curve: np.ndarray                  # (n,) int32
    saliency: np.ndarray               # (n,) float32
    curves: list = field(default_factory=list)     # dicts: n, length_a, cx_a, cy_a, radius_a, arc_deg, rms_a, sides
    threshold: float = 0.0
    dist: np.ndarray | None = None     # (h, w) float16
    nidx: np.ndarray | None = None     # (h, w) int32
    bilayer_a: float = 37.0
    lobes: np.ndarray | None = None    # (k, 2) int32: (curve, stronger curve) pairs where the first runs along the
                                       # second as the filter's side lobe (dropped by select when the second is kept)
    floor: float = 1.0                 # the full map holds every curve with peak >= floor x threshold ...
    floor_length_a: float = 300.0      # ... and length >= this (files traced by older versions: the kept curves only)
    sel: tuple = (1.0, 300.0)          # (peak factor, min length A) the map's curves were selected with (load())

    def near(self, xy_a: np.ndarray):
        """For positions (m, 2) in A: (signed distance A (+ outside; nan where no membrane within max_dist_a), the
        outward normal angle (deg) of the nearest membrane point, its curve index (-1: none)). The distance is along
        that point's normal (exact for a locally straight membrane, unlike the map's quantised one)."""
        xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
        m = len(xy)
        d = np.full(m, np.nan, np.float32)
        ang = np.full(m, np.nan, np.float32)
        cid = np.full(m, -1, np.int32)
        if self.dist is None or not len(self.xy_a) or not m:
            return d, ang, cid
        h, w = self.shape
        ix = np.clip(np.round(xy[:, 0] / self.wa_x).astype(int), 0, w - 1)
        iy = np.clip(np.round(xy[:, 1] / self.wa).astype(int), 0, h - 1)
        k = self.nidx[iy, ix]
        ok = k >= 0
        kk = k[ok]
        dv = xy[ok] - self.xy_a[kk]
        nrm = np.deg2rad(self.normal_deg[kk].astype(np.float64))
        along_n = dv[:, 0] * np.cos(nrm) + dv[:, 1] * np.sin(nrm)
        dist = np.hypot(dv[:, 0], dv[:, 1])
        # beyond a curve's end the nearest point is its end, and the distance the Euclidean one
        tang = np.abs(-dv[:, 0] * np.sin(nrm) + dv[:, 1] * np.cos(nrm))
        end = tang > 1.5 * max(self.wa, self.wa_x)
        d[ok] = np.where(end, np.where(along_n >= 0, dist, -dist), along_n)
        ang[ok] = self.normal_deg[kk]
        cid[ok] = self.curve[kk]
        return d, ang, cid

    def compact(self) -> dict:
        lob = np.zeros((0, 2), np.int32) if self.lobes is None else np.asarray(self.lobes, np.int32).reshape(-1, 2)
        return dict(wa=np.float32(self.wa), wa_x=np.float32(self.wa_x), shape=np.asarray(self.shape, np.int32),
                    xy_a=self.xy_a.astype(np.float32), normal_deg=self.normal_deg.astype(np.float32),
                    curve=self.curve.astype(np.int32), saliency=self.saliency.astype(np.float16),
                    threshold=np.float32(self.threshold), bilayer_a=np.float32(self.bilayer_a),
                    curves=np.asarray([_curve_row(c) for c in self.curves], np.float32).reshape(-1, len(CURVE_COLS)),
                    lobes=lob, floor=np.float32(self.floor), floor_length_a=np.float32(self.floor_length_a),
                    sel=np.asarray(self.sel, np.float32))

    def summary(self) -> dict:
        L = [c["length_a"] for c in self.curves]
        return dict(curves=len(self.curves), length_a=round(float(sum(L)), 1),
                    closed=sum(1 for c in self.curves if c.get("arc_deg", 0) >= 300),
                    threshold=round(float(self.threshold), 3))


CURVE_COLS = ("n", "length_a", "cx_a", "cy_a", "radius_a", "arc_deg", "rms_a", "sides", "contrast", "saliency", "peak",
              "grouped")
# saliency: the curve's median thinned saliency / the threshold; peak: its maximum / the threshold (select keeps a curve
# whose peak reaches its factor - the hysteresis rule: a curve must reach the threshold somewhere); grouped: 1 for a curve
# joined from several pieces (_group_arcs; ranks before every plain curve in _strength_order, so a weak plain curve
# lying along it is its side lobe and goes where it is kept - at a lower threshold they would show the same membrane
# twice); 0 otherwise
SIDES = {"circle": 0, "density": 1, "none": 2, "concave": 3}
DECIDED = ("circle", "concave")     # sides from the curvature: outward is away from the curve's centre


def _curve_row(c: dict) -> list:
    return [float(SIDES.get(c.get("sides"), 2)) if k == "sides" else float(bool(c.get(k))) if k == "grouped"
            else float(c.get(k, np.nan)) for k in CURVE_COLS]


def from_compact(c: dict, max_dist_a: float = 2000.0, distance: bool = True) -> MembraneMap:
    """The map a compact() dict holds as it is (a full map: every stored curve; select() keeps some). Files from before
    the full maps (no "floor"): their curves are the ones kept then (floor 1, 300 A), each curve's peak from its points."""
    curves = []
    names = {v: k for k, v in SIDES.items()}
    sal = np.asarray(c["saliency"], np.float32)
    cur = np.asarray(c["curve"], np.int32)
    th = float(c["threshold"])
    for i, row in enumerate(np.asarray(c.get("curves", np.zeros((0, len(CURVE_COLS)))))):
        d = dict(zip(CURVE_COLS, (float(v) for v in row)))
        d["sides"] = names.get(int(d["sides"]), "none")
        d["grouped"] = int(np.nan_to_num(d.get("grouped", 0.0)) > 0)      # (files before the column: 0)
        if not np.isfinite(d.get("peak", np.nan)):           # (an older file: from its points' saliency)
            s_ = sal[cur == i]
            d["peak"] = float(s_.max() / th) if len(s_) and th > 0 else float("nan")
        curves.append(d)
    old = "floor" not in c
    mm = MembraneMap(float(c["wa"]), float(c["wa_x"]), tuple(int(v) for v in c["shape"]),
                     np.asarray(c["xy_a"], np.float32), np.asarray(c["normal_deg"], np.float32), cur, sal, curves,
                     th, bilayer_a=float(c.get("bilayer_a", 37.0)),
                     lobes=np.asarray(c.get("lobes", np.zeros((0, 2))), np.int32).reshape(-1, 2),
                     floor=1.0 if old else float(c["floor"]),
                     floor_length_a=300.0 if old else float(c["floor_length_a"]),
                     sel=tuple(float(v) for v in np.asarray(c.get("sel", (1.0, 300.0))).ravel()[:2]))
    if distance:
        _distance_map(mm, max_dist_a)
    return mm


def load_all(path: str) -> MembraneMap:
    """Every curve a Membranes file holds (no distance map): what select() chooses from."""
    with np.load(path) as z:
        return from_compact({k: z[k] for k in z.files}, distance=False)


def load(path: str, threshold: float | None = None, min_length_a: float | None = None) -> MembraneMap:
    """A Membranes file's curves as selected (select): with the factor / length given, else those it was saved with
    (Pick: the job's membrane_threshold / membrane_min_length_a for that micrograph when it was traced or last changed)."""
    full = load_all(path)
    return select(full, full.sel[0] if threshold is None else threshold,
                  full.sel[1] if min_length_a is None else min_length_a)


def extras(path: str) -> dict:
    """The arrays a Pick job saved beside the curves (score_map / score_wa: Pick along's scoring image)."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k.startswith("score_")}


def select(mm: MembraneMap, threshold: float = 1.0, min_length_a: float = 300.0,
           max_dist_a: float = 2000.0) -> MembraneMap:
    """The curves of a full map (trace_all) kept at a peak factor (x the map's threshold) and a least length: a curve
    stays when its peak reaches threshold and it is at least min_length_a long, strongest first (median saliency), and
    not the side lobe of a stronger curve kept (mm.lobes) - the rules trace() applies, so a micrograph's curves change
    with these two values without tracing again. Curves are renumbered in their stored order; the distance map made."""
    th, ml = float(threshold), float(min_length_a)
    n = len(mm.curves)
    ok = np.array([c.get("peak", 0.0) >= th - 1e-6 and c.get("length_a", 0.0) >= ml - 1e-6 for c in mm.curves], bool) \
        if n else np.zeros(0, bool)
    stronger = {}
    for a, b in (mm.lobes if mm.lobes is not None else np.zeros((0, 2), np.int32)):
        stronger.setdefault(int(a), []).append(int(b))
    kept = set()
    for i in _strength_order(mm.curves):
        if ok[i] and not any(j in kept for j in stronger.get(i, ())):
            kept.add(i)
    keep = sorted(kept)
    new = {old: k for k, old in enumerate(keep)}
    pts = np.isin(mm.curve, keep) if len(mm.curve) else np.zeros(0, bool)
    out = MembraneMap(mm.wa, mm.wa_x, mm.shape, mm.xy_a[pts], mm.normal_deg[pts],
                      np.array([new[int(c)] for c in mm.curve[pts]], np.int32), mm.saliency[pts],
                      [dict(mm.curves[i]) for i in keep], mm.threshold, bilayer_a=mm.bilayer_a,
                      lobes=np.zeros((0, 2), np.int32), floor=mm.floor, floor_length_a=mm.floor_length_a, sel=(th, ml))
    out.full_index = np.asarray(keep, np.int32)             # each kept curve's index in the full map
    _distance_map(out, max_dist_a)
    return out


def _strength_order(curves: list) -> list:
    """Curve indices strongest first: grouped curves (`grouped`: one vesicle's pieces joined) before plain ones, then
    median saliency, ties by index. Grouped first: their pieces are the weak plain curves' pixels (stored below the
    threshold), so where both are kept at a lower Pick membrane threshold the plain one is the grouped curve's side lobe
    and goes; a grouped curve never lies within a side lobe's reach of the curves trace() keeps (_group_arcs leaves
    those out), so at the trace's own values nothing changes."""
    return sorted(range(len(curves)), key=lambda i: (not curves[i].get("grouped"),
                                                     -float(curves[i].get("saliency", 0.0)), i))


def _circle_fit(xy: np.ndarray):
    """Algebraic (Kasa) circle fit: (cx, cy, r, rms of the radial residual)."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0))
    res = np.hypot(x - cx, y - cy) - r
    return float(cx), float(cy), r, float(np.sqrt(np.mean(res * res)))


def _arc_deg(xy: np.ndarray, cx: float, cy: float) -> float:
    """How much of the circle (deg) the points cover: 360 minus the largest gap between their polar angles."""
    a = np.sort(np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx))
    if len(a) < 2:
        return 0.0
    gaps = np.diff(np.r_[a, a[0] + 2 * math.pi])
    return float(math.degrees(2 * math.pi - gaps.max()))


def _distance_map(mm: MembraneMap, max_dist_a: float = 2000.0):
    """dist / nidx at the work pixel from the points (Euclidean distance transform), signed by the nearest point's
    outward normal."""
    from scipy import ndimage
    h, w = mm.shape
    if not len(mm.xy_a):
        mm.dist = np.full((h, w), np.nan, np.float16)
        mm.nidx = np.full((h, w), -1, np.int32)
        return
    ix = np.clip(np.round(mm.xy_a[:, 0] / mm.wa_x).astype(int), 0, w - 1)
    iy = np.clip(np.round(mm.xy_a[:, 1] / mm.wa).astype(int), 0, h - 1)
    lab = np.full((h, w), -1, np.int64)
    lab[iy, ix] = np.arange(len(ix))
    dist, (jy, jx) = ndimage.distance_transform_edt(lab < 0, sampling=(mm.wa, mm.wa_x), return_indices=True)
    k = lab[jy, jx].astype(np.int32)
    gy, gx = np.mgrid[0:h, 0:w]
    dx, dy = gx * mm.wa_x - mm.xy_a[k, 0], gy * mm.wa - mm.xy_a[k, 1]
    nrm = np.deg2rad(mm.normal_deg[k].astype(np.float32))
    sgn = np.where(dx * np.cos(nrm) + dy * np.sin(nrm) >= 0, 1.0, -1.0)
    far = dist > max_dist_a
    k[far] = -1
    mm.dist = np.where(far, np.nan, sgn * dist).astype(np.float16)
    mm.nidx = k


def _orient(pts_a: np.ndarray, nang: np.ndarray, img: np.ndarray, wa: float, wa_x: float, p: TraceParams):
    """Outward normals (deg) for one curve's points, and the curve's record."""
    n = len(pts_a)
    cx, cy, r, rms = _circle_fit(pts_a)
    arc = _arc_deg(pts_a, cx, cy) if r < MAX_RADIUS_A else 0.0
    nvec = np.c_[np.cos(nang), np.sin(nang)]
    rec = dict(n=n, cx_a=cx, cy_a=cy, radius_a=r, arc_deg=arc, rms_a=rms)
    sag = r * (1 - math.cos(math.radians(min(arc, 180.0)) / 2)) if r < MAX_RADIUS_A else 0.0
    tight = rms <= MAX_RMS_BILAYERS * p.bilayer_a      # (a wavy line fits a large circle loosely: not a vesicle)
    if arc >= MIN_ARC_DEG and rms < 0.25 * r and tight:
        flip = ((pts_a - np.array([cx, cy])) * nvec).sum(1) < 0
        rec["sides"] = "circle"
    elif sag >= MIN_SAGITTA_A and rms < 0.5 * sag and tight:
        flip = ((pts_a - np.array([cx, cy])) * nvec).sum(1) < 0
        rec["sides"] = "concave"
    else:          # the side with lower projected density (the prepared image: dense = bright) is outside
        ref = 0.5 * math.atan2(np.sin(2 * nang).mean(), np.cos(2 * nang).mean())
        back = np.cos(nang - ref) < 0           # (nang is a line's angle mod pi: a near-vertical membrane's points
        nang = np.where(back, nang + math.pi, nang)     # split 0 / pi, probing and flipping both sides at once)
        nvec = np.c_[np.cos(nang), np.sin(nang)]
        h, w = img.shape
        sp = sm = 0.0
        steps = np.linspace(0.25, 1.0, 4) * p.side_probe_a
        for s in steps:
            for sgn in (1, -1):
                q = pts_a + sgn * s * nvec
                ix = np.clip(np.round(q[:, 0] / wa_x).astype(int), 0, w - 1)
                iy = np.clip(np.round(q[:, 1] / wa).astype(int), 0, h - 1)
                v = float(img[iy, ix].mean())
                if sgn > 0:
                    sp += v
                else:
                    sm += v
        flip = np.full(n, sp > sm)          # + side denser: + is inside, flip every normal
        rec["sides"] = "density"
        rec["contrast"] = abs(sp - sm) / len(steps)
    ang = np.where(flip, nang + math.pi, nang)
    return np.degrees(np.remainder(ang, 2 * math.pi)).astype(np.float32), rec


def trace(mic: torch.Tensor, apix: float, ctf=None, optics=None, p: TraceParams | None = None,
          veto=None, keep_image: bool = False) -> MembraneMap:
    """Trace the membranes of one micrograph (on its device): the curves trace_all finds, selected at p.select x the
    threshold and p.min_length_a (select). veto: a boolean map (any size, resampled to the work grid; True = not a
    membrane: carbon edges, film) or None. keep_image: the prepared image and the thinned saliency are attached as
    .image / .response (figures). The full map is .full (what a Pick job saves: its threshold and least length then
    change with no tracing)."""
    p = p or TraceParams()
    full = trace_all(mic, apix, ctf, optics, p, veto, keep_image)
    mm = select(full, p.select, p.min_length_a, p.max_dist_a)
    full.sel = mm.sel
    mm.full = full
    if keep_image:
        mm.image, mm.response = full.image, full.response
    return mm


def trace_all(mic: torch.Tensor, apix: float, ctf=None, optics=None, p: TraceParams | None = None,
              veto=None, keep_image: bool = False) -> MembraneMap:
    """Every curve of one micrograph a selection could keep: the thinned saliency's connected pixels above low x the
    threshold (hysteresis's lower level), at least min(p.min_length_a, STORE_MIN_LENGTH_A) long, whatever their peak
    (curves' "peak" = their highest saliency / the threshold; trace() kept those reaching 1), with the side-lobe pairs
    (lobes) instead of dropping them. No distance map (select makes one)."""
    from scipy import ndimage
    from . import picking as pk
    p = p or TraceParams()
    img, wa = prepare(mic, apix, p.bilayer_a, ctf, optics, p.dark)
    S, an, norm, zresp, Aresp = saliency(img, wa, p, with_response=True)
    if p.threshold is None:
        Sn, ann, _ = saliency(phase_randomised(img), wa, p, norm=None)
        Tn = thin(Sn, ann)
        v = Tn[Tn > 0]
        th = float(NULL_FACTOR * torch.quantile(v[:: max(1, v.numel() // 1_000_000)].float(), 1 - NULL_SHARE)) \
            if v.numel() else float("inf")
    else:
        th = float(p.threshold)
    T = thin(S, an)
    Sc, Tc, an_c = S.cpu().numpy(), T.cpu().numpy(), an.cpu().numpy()
    x0, x1, y0, y1 = pk.valid_bounds(img)
    e = int(math.ceil(p.bilayer_a / float(wa)))
    valid = np.zeros_like(Tc, bool)
    valid[y0 + e:y1 - e, x0 + e:x1 - e] = True
    if veto is not None:
        v = np.asarray(veto, bool)
        zy, zx = Tc.shape[0] / v.shape[0], Tc.shape[1] / v.shape[1]
        valid &= ~ndimage.zoom(v.astype(np.uint8), (zy, zx), order=0, grid_mode=True, mode="nearest")[:Tc.shape[0], :Tc.shape[1]].astype(bool) \
            if v.shape != Tc.shape else ~v
    lo = (Tc >= p.low * th) & valid
    lab, nl = ndimage.label(lo, structure=np.ones((3, 3)))
    h, w = Tc.shape
    imgc = img.cpu().numpy()
    pts, nrm, cur, sal, curves = [], [], [], [], []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        if sl is None:
            continue
        sub = lab[sl] == i + 1
        yy, xx = np.nonzero(sub)
        yy, xx = yy + sl[0].start, xx + sl[1].start
        if len(xx) * float(wa) < min(p.min_length_a, STORE_MIN_LENGTH_A) - 1e-6:
            continue
        a = an_c[yy, xx].astype(np.float64)
        # sub-pixel: the saliency's maximum along the normal (parabola through -1, 0, +1)
        c, s = np.cos(a), np.sin(a)
        tx, ty = torch.as_tensor(np.r_[xx + c, xx - c], device=S.device, dtype=torch.float32), \
            torch.as_tensor(np.r_[yy + s, yy - s], device=S.device, dtype=torch.float32)
        sp, sm = np.split(_sample(S, tx, ty).cpu().numpy().astype(np.float64), 2)
        s0 = Sc[yy, xx].astype(np.float64)
        den = sp + sm - 2 * s0
        off = np.where(den < 0, np.clip(0.5 * (sm - sp) / np.where(den < 0, den, -1), -0.5, 0.5), 0.0)
        pa = np.c_[(xx + off * c) * wa.x, (yy + off * s) * float(wa)]
        ang, rec = _orient(pa, a, imgc, float(wa), wa.x, p)
        rec["length_a"] = float(len(xx) * float(wa))
        rec["saliency"] = float(np.float32(np.median(Tc[yy, xx]) / th))    # (float32 / float16 as the file keeps
        rec["peak"] = float(np.float32(Tc[yy, xx].max() / th))             # them: a loaded map selects the same)
        pts.append(pa)
        nrm.append(ang)
        cur.append(np.full(len(xx), len(curves), np.int32))
        sal.append(Tc[yy, xx].astype(np.float16).astype(np.float32))
        curves.append(rec)
    if p.vesicles:
        for Q, ang_, sv, rec in _vesicle_curves(zresp, Aresp, wa, valid, p):
            pts.append(Q.astype(np.float64))
            nrm.append(ang_)
            cur.append(np.full(len(Q), len(curves), np.int32))
            sal.append(sv)
            curves.append(rec)
    if p.group_arcs:
        _group_arcs(pts, nrm, cur, sal, curves, Tc, valid, th, img, wa, p)
    lobes = _side_lobe_pairs(pts, curves, p.bilayer_a)
    cat = (lambda L, sh, dt: np.concatenate(L).astype(dt) if L else np.zeros(sh, dt))
    f32 = (lambda x: float(np.float32(x)))           # (the values as the file keeps them: a loaded map is the same map)
    mm = MembraneMap(f32(wa), f32(wa.x), (h, w), cat(pts, (0, 2), np.float32), cat(nrm, (0,), np.float32),
                     cat(cur, (0,), np.int32), cat(sal, (0,), np.float32), curves, f32(th), bilayer_a=f32(p.bilayer_a),
                     lobes=lobes, floor=float(p.low), floor_length_a=min(float(p.min_length_a), STORE_MIN_LENGTH_A))
    if keep_image:
        mm.image, mm.response = imgc, Tc
    return mm


VESICLE_OBJECTIVE = 2.04       # a vesicle's rim score (vesiclefit: mean clipped z x sqrt(share seen)) that reads peak 1: just
                               # above the best of 819 candidates on phase-randomised copies of 36 micrographs (1.91)
VESICLE_CONTRAST = 1.5         # a rim that answers less than this (z units) more than the contours 40-70 A beside it counts less
VESICLE_FLOOR = 0.58           # stored down to this peak (x VESICLE_OBJECTIVE), at most VESICLE_MAX per micrograph
VESICLE_MAX = 30
VESICLE_VOTE_FLOOR = 0.006     # accumulator maxima below this are not examined (null copies top out near 0.010)
VESICLE_MIN_COVERAGE = 0.4


def _vesicle_curves(zresp, Aresp, wa, valid, p: TraceParams):
    """Closed contours of the vesicles vesiclefit finds (the circle accumulator on the bilayer response, rim checked all
    round): a list of (points A (n, 2), outward normal deg, saliency, record). Each is a curve of sides "circle" (outward
    from the vesicle's centre), `grouped` so that plain curves running along it are its side lobes; peak = rim score /
    VESICLE_OBJECTIVE, so Pick's membrane threshold selects them like any curve. Samples outside the valid area (the
    border, the veto) are left out of the contour."""
    from . import vesiclefit as vf
    from scipy import ndimage
    wy, wx = float(wa), float(wa.x)
    cands = vf.find_vesicles(zresp, Aresp, wy, valid, vote_floor=VESICLE_VOTE_FLOOR)
    cands = [c for c in cands if c["coverage"] >= VESICLE_MIN_COVERAGE and c["objective"] >= VESICLE_FLOOR * VESICLE_OBJECTIVE
             and c["objective"] * min(1.0, max(c["contrast"], 0.0) / VESICLE_CONTRAST) >= VESICLE_FLOOR * VESICLE_OBJECTIVE]
    cands = vf.dedupe(cands, wy)[:VESICLE_MAX]
    out = []
    h, w = valid.shape
    for c in cands:
        P_, ang_r = vf.rim_points(c, wy, wy)
        px, py = P_[:, 0], P_[:, 1]
        nx, ny = np.cos(ang_r), np.sin(ang_r)
        ix, iy = np.round(px).astype(int), np.round(py).astype(int)
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ok[ok] = valid[iy[ok], ix[ok]]
        if ok.sum() * wy < STORE_MIN_LENGTH_A:
            continue
        Q = np.c_[px[ok] * wx, py[ok] * wy]
        ang_ = np.degrees(np.remainder(np.arctan2(ny[ok], nx[ok]), 2 * math.pi)).astype(np.float32)
        peak = c["objective"] / VESICLE_OBJECTIVE * min(1.0, max(c["contrast"], 0.0) / VESICLE_CONTRAST)
        r = 0.5 * (c["a"] + c["b"]) * wy
        arc = 360.0 * float(ok.mean())
        rec = dict(n=int(ok.sum()), cx_a=c["cx"] * wx, cy_a=c["cy"] * wy, radius_a=r, arc_deg=arc,
                   rms_a=0.5 * abs(c["a"] - c["b"]) * wy, sides="circle", length_a=float(ok.sum() * wy),
                   saliency=float(np.float32(peak)), peak=float(np.float32(peak)), grouped=1)
        out.append((Q, ang_, np.full(len(Q), peak, np.float16).astype(np.float32), rec))
    return out


def _group_arcs(pts, nrm, cur, sal, curves, Tc, valid, th, img, wa, p: TraceParams):
    """Small vesicles whose outline the tracer finds only in pieces. A rough, protein-decorated vesicle (our
    membrane-vesicle data set: R 250-500 A, the protein a picker wants on its rim) answers the bilayer filter almost as
    well as a clean one (median z 4.0 vs 5.3 at hand-checked rims), but its stick saliency breaks into pieces of 150-370 A
    whose peaks stay under the seed threshold (median 0.74 x vs 1.17 x on clean arcs); a piece that short fits no circle,
    so it is neither seeded nor given sides. Here: anchors = the curves trace() keeps at p.select / p.min_length_a;
    fragments = connected thinned pixels above GROUP_FLOOR x th not within a side lobe's reach of an anchor,
    >= GROUP_MIN_FRAG_A; groups grown greedily (anchors and the longest fragments first) by the
    fragment nearest to the group (within GROUP_GAP_A) that keeps the joint circle tight (GROUP_RMS_A, GROUP_RADIUS_A);
    a group of >= 2 pieces, >= GROUP_MIN_LENGTH_A, its new fragments' median >= GROUP_MEDIAN x th, spanning >=
    GROUP_MIN_ARC_DEG becomes one curve (sides "circle" from the joint circle) of its new fragments plus the circle's
    points in gaps up to GROUP_FILL_A where the bilayer filter answers (z > GROUP_FILL_Z within GROUP_FILL_NEAR_A).
    Appended to pts / nrm / cur / sal / curves in place (grouped = 1, peak = median / GROUP_MEDIAN, so select() at
    p.select keeps it when the median reaches GROUP_MEDIAN; ranked before every plain curve: _strength_order); other
    curves are not changed. Its fragments overlap the weak plain curves stored below the threshold: a weak plain curve
    with SIDE_LOBE_SHARE of its points along a kept grouped curve is that curve's side lobe and goes (select), so a lower
    Pick membrane threshold shows the vesicle once. The fill stays out of a kept curve's side-lobe reach as the fragments
    do, so no plain curve trace() keeps is a grouped curve's side lobe: trace()'s plain curves are those it gives
    without grouping (checked on 27 micrographs), and duplicated rim length, as share of the held-out micrographs'
    traced length, is 0.2 % at Pick membrane threshold 1 and 0.6. select()'s least length applies too: a group
    that only fills a gap of a kept curve is often shorter than 300 A and kept only at a lower Pick least length. On 7
    hand-checked rough vesicles (outlines marked by hand) the share of outline traced rose 0.20 -> 0.56, no point of the
    plain curves' clean arcs lost; the same rule on phase-randomised copies of those micrographs (at the real
    threshold) added 0.03 um of curve per micrograph. On 27 held-out micrographs of the same set it added 0.11 um per
    micrograph to the plain curves' 0.52 um (0.015 um on their phase-randomised copies). Known false positive: a
    ring grouped inside a larger traced vesicle (an inner lamella, a contained vesicle or noise along the lumen's
    texture) - 3 of the 27, two of them not decidable by eye."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    wy, wx = float(wa), float(wa.x)
    taken = np.zeros_like(valid)
    anchors = [P for P, c in zip(pts, curves)
               if c.get("peak", 0.0) >= p.select - 1e-6 and c.get("length_a", 0.0) >= p.min_length_a - 1e-6]
    for P in anchors:
        taken[np.clip(np.round(P[:, 1] / wy).astype(int), 0, taken.shape[0] - 1),
              np.clip(np.round(P[:, 0] / wx).astype(int), 0, taken.shape[1] - 1)] = True
    # not within a side lobe's reach of an anchor (the filter's parallel answers, _side_lobe_pairs)
    taken = ndimage.binary_dilation(taken, iterations=max(2, int(math.ceil(SIDE_LOBE_BILAYERS * p.bilayer_a / wy))))
    lab, _ = ndimage.label((Tc >= GROUP_FLOOR * th) & valid & ~taken, structure=np.ones((3, 3)))
    frags = []                                           # (points A, saliency / th)
    for i, sl in enumerate(ndimage.find_objects(lab)):
        if sl is None:
            continue
        yy, xx = np.nonzero(lab[sl] == i + 1)
        if len(xx) * wy < GROUP_MIN_FRAG_A:
            continue
        yy, xx = yy + sl[0].start, xx + sl[1].start
        frags.append((np.c_[xx * wx, yy * wy].astype(np.float64), Tc[yy, xx] / th))
    if len(frags) < 1:
        return
    # pieces: anchors (not changed) then fragments, longest first
    pieces = [(P.astype(np.float64), None) for P in anchors] + frags
    order = sorted(range(len(pieces)), key=lambda k: (k >= len(anchors), -len(pieces[k][0])))
    used, Bz, new = set(), None, []
    for k0 in order:
        if k0 in used or k0 < len(anchors) and pieces[k0][1] is None and len(pieces[k0][0]) * wy < GROUP_MIN_FRAG_A:
            continue
        G, P = [k0], pieces[k0][0]
        used.add(k0)
        while True:
            t = cKDTree(P)
            cand = sorted((float(t.query(pieces[j][0][:: max(1, len(pieces[j][0]) // 16)])[0].min()), j)
                          for j in range(len(pieces)) if j not in used and pieces[j][1] is not None)
            add = None
            for d, j in cand:
                if d > GROUP_GAP_A:
                    break
                cx, cy, r, rms = _circle_fit(np.r_[P, pieces[j][0]])
                if GROUP_RADIUS_A[0] <= r <= GROUP_RADIUS_A[1] and rms < GROUP_RMS_A:
                    add = j
                    break
            if add is None:
                break
            G.append(add); used.add(add); P = np.r_[P, pieces[add][0]]
        fr = [j for j in G if pieces[j][1] is not None]
        if len(G) < 2 or not fr:
            for j in G:                                  # not a group: its fragments may still join another
                if pieces[j][1] is not None and j != k0:
                    used.discard(j)
            continue
        cx, cy, r, rms = _circle_fit(P)
        a = np.sort(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
        arc = math.degrees(2 * math.pi - np.diff(np.r_[a, a[0] + 2 * math.pi]).max())
        s_new = np.concatenate([pieces[j][1] for j in fr])
        if len(P) * wy < GROUP_MIN_LENGTH_A or float(np.median(s_new)) < GROUP_MEDIAN or arc < GROUP_MIN_ARC_DEG \
                or not (GROUP_RADIUS_A[0] <= r <= GROUP_RADIUS_A[1]) or rms >= GROUP_RMS_A:
            for j in fr:
                used.discard(j)
            continue
        Q = np.concatenate([pieces[j][0] for j in fr])
        # fill: the circle in the gaps near the group's arcs, where the bilayer filter answers
        if Bz is None:
            B, _ = bilayer_response(img, wa, p.bilayer_a, p.leaflet_a, p.along_a)
            Bz = ((B - B.mean()) / B.std().clamp_min(1e-12)).cpu().numpy()
            rr = max(1, int(math.ceil(GROUP_FILL_NEAR_A / wy)))
            Bz = ndimage.maximum_filter(Bz, size=2 * rr + 1)
        tt = np.linspace(-math.pi, math.pi, max(36, int(2 * math.pi * r / 10.0)), endpoint=False)
        C = np.c_[cx + r * np.cos(tt), cy + r * np.sin(tt)]
        gap = cKDTree(P).query(C)[0]
        h, w = Bz.shape
        ix, iy = np.round(C[:, 0] / wx).astype(int), np.round(C[:, 1] / wy).astype(int)
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ix, iy = np.clip(ix, 0, w - 1), np.clip(iy, 0, h - 1)
        # (not within an anchor's side-lobe reach either: a fill there runs beside a kept curve, and with grouped curves
        # ranked first it would drop that curve as its side lobe)
        fill = (gap > GROUP_FILL_NEAR_A) & (gap <= GROUP_FILL_A) & inside & valid[iy, ix] & ~taken[iy, ix] \
            & (Bz[iy, ix] > GROUP_FILL_Z)
        Q = np.r_[Q, C[fill]]
        out_ang = np.degrees(np.remainder(np.arctan2(Q[:, 1] - cy, Q[:, 0] - cx), 2 * math.pi)).astype(np.float32)
        s_pts = np.r_[np.concatenate([pieces[j][1] for j in fr]), np.full(int(fill.sum()), np.nan)] * th
        med = float(np.median(s_new))
        # outward normals: away from the joint circle's centre (sides "circle", DECIDED); saliency / peak rounded as
        # trace_all rounds them (a loaded map selects as at trace time)
        rec = dict(n=len(Q), cx_a=cx, cy_a=cy, radius_a=r, arc_deg=arc, rms_a=rms, sides="circle",
                   length_a=float(len(Q) * wy), saliency=float(np.float32(med)),
                   peak=float(np.float32(med / GROUP_MEDIAN)), grouped=1)
        sv = np.nan_to_num(s_pts, nan=med * th).astype(np.float16).astype(np.float32)
        new.append((Q, out_ang, sv, rec))
    for Q, ang, sv, rec in new:
        pts.append(Q.astype(np.float64))
        nrm.append(ang)
        cur.append(np.full(len(Q), len(curves), np.int32))
        sal.append(sv)
        curves.append(rec)



SIDE_LOBE_BILAYERS = 1.3      # a curve running within this many bilayer thicknesses of a stronger one ...
SIDE_LOBE_SHARE = 0.5          # ... over at least this share of its points is the filter's side lobe: dropped


def _side_lobe_pairs(pts: list, curves: list, bilayer_a: float) -> np.ndarray:
    """The two-line filter answers a bilayer also one line-spacing to either side (weaker): (i, j) pairs where curve i
    has SIDE_LOBE_SHARE of its points within SIDE_LOBE_BILAYERS x bilayer_a of curve j, j the stronger
    (_strength_order: grouped curves first, then median saliency). select() drops i when j is kept - as trace() did with the kept curves, strongest first."""
    if len(curves) < 2:
        return np.zeros((0, 2), np.int32)
    from scipy.spatial import cKDTree
    r = SIDE_LOBE_BILAYERS * bilayer_a
    order = _strength_order(curves)
    rank = {i: k for k, i in enumerate(order)}
    lo = [p_.min(0) - r for p_ in pts]
    hi = [p_.max(0) + r for p_ in pts]
    trees = {}
    out = []
    for i in range(len(curves)):
        for j in range(len(curves)):
            if rank[j] >= rank[i] or np.any(lo[i] > hi[j]) or np.any(hi[i] < lo[j]):
                continue
            if j not in trees:
                trees[j] = cKDTree(pts[j])
            if np.mean(trees[j].query(pts[i], distance_upper_bound=r)[0] < np.inf) >= SIDE_LOBE_SHARE:
                out.append((i, j))
    return np.asarray(out, np.int32).reshape(-1, 2)


# ------------------------------------------------------------------------------------------------ picking
PICK_MODES = ("off", "trace", "avoid", "outside", "inside", "along")
VETO_CLASSES = ("film", "edge")      # region-map classes no membrane is traced in (a carbon edge is a straight dense line)


def veto_from_regions(rm) -> np.ndarray:
    """(h, w) bool on the region map's grid: film or edge (regions.CLASSES), widened by one pixel."""
    from scipy import ndimage
    from .regions import CLASSES
    c = rm.classes()
    v = np.isin(c, [CLASSES.index(k) for k in VETO_CLASSES])
    return ndimage.binary_dilation(v, iterations=1)


def distance_range(mode: str, bilayer_a: float, diameter_a: float, lo: float = 0.0, hi: float = 0.0) -> tuple:
    """(nearest, farthest) distance (A) of a pick's centre from the membrane's middle for Pick membrane outside /
    inside / along (0 = the default: half the bilayer + half the diameter, half the bilayer + the diameter)."""
    lo = float(lo) if lo and lo > 0 else 0.5 * bilayer_a + 0.5 * diameter_a
    hi = float(hi) if hi and hi > 0 else 0.5 * bilayer_a + diameter_a
    return lo, max(hi, lo)


def pick_columns(mm: MembraneMap, xy_a: np.ndarray, mode: str, diameter_a: float, lo: float = 0.0,
                 hi: float = 0.0) -> dict:
    """Per-candidate columns membrane_dist_a (signed, + outside; nan: no membrane within its map's reach),
    membrane_normal_deg (outward normal of the nearest membrane point), membrane_curve, membrane_decided (1: that
    curve's outward side from its curvature, `DECIDED`; 0: from the density or no membrane), and membrane_ok (1 kept by the
    mode: avoid - not centred on a membrane; outside / inside - within the distance range on that side; else 1)."""
    d, ang, cid = mm.near(xy_a)
    n = len(d)
    ok = np.ones(n, bool)
    if mode == "avoid":
        ok = ~(np.abs(d) < 0.5 * mm.bilayer_a + 0.25 * diameter_a)       # nan compares False: kept
    elif mode in ("outside", "inside"):
        a, b = distance_range(mode, mm.bilayer_a, diameter_a, lo, hi)
        s = d if mode == "outside" else -d
        ok = (s >= a) & (s <= b)
    dec = np.array([c.get("sides") in DECIDED for c in mm.curves] + [False], bool)[cid]      # cid -1: the False
    return dict(membrane_dist_a=d.astype(np.float32), membrane_normal_deg=ang.astype(np.float32),
                membrane_curve=cid.astype(np.float32), membrane_decided=dec.astype(np.float32),
                membrane_ok=ok.astype(np.float32))


def along_points(mm: MembraneMap, offset_a: float, step_a: float, undecided: str = "drop") -> tuple:
    """Points every ~step_a along each curve (greedy: the most salient first, none closer than step_a), moved offset_a
    along their outward normal (negative: inwards). A curve whose outward side is not decided by its curvature
    (`DECIDED`): undecided "drop" leaves it out when offset_a != 0, "both" places its points on both sides (the copy
    on the minus side with its normal turned round, so the normal points from the membrane to the pick either way),
    "keep" uses the density side. Returns (xy_a (n, 2), normal_deg (n,), curve (n,), decided (n,) bool)."""
    from . import picking as pk
    if undecided not in ("drop", "both", "keep"):
        raise ValueError(f"membrane undecided: {undecided!r} (drop, both or keep)")
    if not len(mm.xy_a):
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32), np.zeros(0, bool)
    xs, ns, cs, ds = [], [], [], []
    for ci in range(len(mm.curves)):
        s = np.flatnonzero(mm.curve == ci)
        if not len(s):
            continue
        dec = mm.curves[ci].get("sides") in DECIDED
        if not dec and offset_a != 0 and undecided == "drop":
            continue
        k = s[pk.dedup(mm.xy_a[s].astype(np.float64), mm.saliency[s].astype(np.float64), step_a)]
        nd = mm.normal_deg[k].astype(np.float64)
        sides = [1.0, -1.0] if (not dec and offset_a != 0 and undecided == "both") else [1.0]
        for sg in sides:
            nr = np.deg2rad(nd)
            xs.append(mm.xy_a[k] + sg * offset_a * np.c_[np.cos(nr), np.sin(nr)])
            ns.append(np.remainder(nd + (0.0 if sg > 0 else 180.0), 360.0))
            cs.append(np.full(len(k), ci, np.int32))
            ds.append(np.full(len(k), dec))
    if not xs:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32), np.zeros(0, bool)
    return (np.concatenate(xs).astype(np.float32), np.concatenate(ns).astype(np.float32), np.concatenate(cs),
            np.concatenate(ds))


def along_scored(mm: MembraneMap, smap: np.ndarray, wa_y: float, wa_x: float, offset_a: float, step_a: float,
                 undecided: str = "drop") -> tuple:
    """Pick membrane "along"'s candidates from a micrograph's curves and its scoring image smap (the picking image -
    binned to (wa_y, wa_x) A per pixel, phase-flipped, band-passed, protein white - smoothed over a quarter diameter,
    unit sd; float16 as a Pick job keeps it): along_points, each scored by smap at its pixel relative to the other
    candidates of its curve (robust z: median, 1.4826 MAD). Pure numpy, so a changed offset / step / side is computed
    from a Pick job's files with no image. Returns (xy_a, score, normal_deg, curve, decided)."""
    xy, nrm, cur, dec = along_points(mm, float(offset_a or 0.0), float(step_a), undecided)
    if len(xy):
        H, W = smap.shape
        ix = np.clip(np.round(xy[:, 0] / np.float32(wa_x)).astype(int), 0, W - 1)
        iy = np.clip(np.round(xy[:, 1] / np.float32(wa_y)).astype(int), 0, H - 1)
        score = np.asarray(smap, np.float32)[iy, ix].astype(np.float32)
        for ci in np.unique(cur):                    # relative to the curve's own median at this distance: next
            k = cur == ci                            # to a membrane the band-pass leaves a trough (synthetic: -3 sd)
            med = np.median(score[k])
            score[k] = (score[k] - med) / max(1.4826 * float(np.median(np.abs(score[k] - med))), 1e-3)
    else:
        score = np.zeros(0, np.float32)
    return xy.astype(np.float32), score.astype(np.float32), nrm.astype(np.float32), cur, dec


# ------------------------------------------------------------------------------------------------ subtraction
SUBTRACT_HALF_A = 65.0         # the model reaches this far from the membrane's middle (A) ...
SUBTRACT_TAPER_A = 15.0        # ... falling to 0 by a cosine over the last this many A
SUBTRACT_BASE_A = 30.0         # the background: the profile's levels in this many A beyond half_a on each side (our
                               # vesicle set: within 50 A the CTF's first fringes at +-42 A set the levels and
                               # the band came out brighter than both sides; 50 -> 65 A keeps those fringes inside)
SUBTRACT_SEGMENT_A = 400.0     # one profile per this length of membrane
SUBTRACT_BIN_A = 1.0           # profile bins (A)
SUBTRACT_CLIP = 2.5            # profile: pixels further than this many sd from their bin's mean left out (proteins)


def _segments(mm: MembraneMap, segment_a: float) -> np.ndarray:
    """Segment index per membrane point: points grouped about centres ~segment_a apart along each curve (greedy
    centres, every point to its nearest centre of the same curve)."""
    from scipy.spatial import cKDTree
    from . import picking as pk
    seg = np.zeros(len(mm.xy_a), np.int64)
    base = 0
    for ci in range(len(mm.curves)):
        s = np.flatnonzero(mm.curve == ci)
        if not len(s):
            continue
        cen = mm.xy_a[s][pk.dedup(mm.xy_a[s].astype(np.float64), mm.saliency[s].astype(np.float64), segment_a)]
        _, j = cKDTree(cen).query(mm.xy_a[s])
        seg[s] = base + j
        base += len(cen)
    return seg


def membrane_model(mic: torch.Tensor, apix: float, mm: MembraneMap, half_a: float = SUBTRACT_HALF_A,
                   taper_a: float = SUBTRACT_TAPER_A, segment_a: float = SUBTRACT_SEGMENT_A,
                   bin_a: float = SUBTRACT_BIN_A, base_a: float = SUBTRACT_BASE_A,
                   info: dict | None = None) -> torch.Tensor:
    """The membranes' own image in the micrograph (its pixel grid and device), to subtract. For every pixel within
    half_a of a traced membrane: its signed distance d along the nearest membrane point's normal and that point's
    segment (~segment_a of membrane). Per segment, the mean micrograph value in bins of d (bin_a; pixels beyond
    SUBTRACT_CLIP sd of their bin left out: proteins on the membrane), measured out to half_a + base_a, is the profile;
    the background is a ramp between its mean levels in the base_a beyond half_a on the inner and the outer side
    (inside a vesicle the projected caps add a level: the outer level alone left a step half_a inside the membrane
    that 2D classes aligned on; levels taken within the band sat on the CTF's fringes); the model is the profile less
    that ramp at each pixel's d (linear between bins) times a cosine taper to 0 at half_a. The CTF's fringes of the membrane within half_a are in the profile (measured, not modelled).
    info: filled with segments, pixels, the profiles' rms."""
    dev = mic.device
    H, W = mic.shape
    model = torch.zeros((H, W), device=dev, dtype=torch.float32)
    if mm.nidx is None or not len(mm.xy_a):
        return model
    seg = torch.as_tensor(_segments(mm, segment_a), device=dev)
    pts = torch.as_tensor(mm.xy_a, device=dev, dtype=torch.float32)
    nrm = torch.deg2rad(torch.as_tensor(mm.normal_deg, device=dev, dtype=torch.float32))
    nid = torch.as_tensor(mm.nidx, device=dev)                       # nearest point per work pixel (-1: far)
    h, w = mm.shape
    meas_a = half_a + base_a
    nb = int(round(meas_a / bin_a))
    nbins = 2 * nb + 1
    nseg = int(seg.max()) + 1
    wd = gpu.wide(dev)                               # (MPS has no float64: float32 there)
    num = torch.zeros(nseg * nbins, device=dev, dtype=wd)
    den = torch.zeros_like(num)
    sq = torch.zeros_like(num)
    rows = max(1, int(4_000_000 // W))
    passes = []
    for y0 in range(0, H, rows):                     # pass 1: distances, segments, sums per (segment, bin)
        y1 = min(H, y0 + rows)
        yy = (torch.arange(y0, y1, device=dev, dtype=torch.float32)[:, None] + 0.0).expand(y1 - y0, W)
        xx = torch.arange(W, device=dev, dtype=torch.float32)[None, :].expand(y1 - y0, W)
        iy = ((yy * apix) / mm.wa).round().long().clamp(0, h - 1)
        ix = ((xx * apix) / mm.wa_x).round().long().clamp(0, w - 1)
        k = nid[iy, ix]
        ok = k >= 0
        kk = k.clamp_min(0)
        dx, dy = xx * apix - pts[kk, 0], yy * apix - pts[kk, 1]
        c, s = torch.cos(nrm[kk]), torch.sin(nrm[kk])
        d = dx * c + dy * s
        t = (-dx * s + dy * c).abs()
        ok &= (d.abs() < meas_a) & (t < 2 * max(mm.wa, mm.wa_x))      # beyond a curve's end: not modelled
        b = (d / bin_a).round().long() + nb
        flat = seg[kk] * nbins + b
        v = mic[y0:y1].float()
        idx, val = flat[ok], v[ok].to(wd)
        num.index_add_(0, idx, val)
        sq.index_add_(0, idx, val * val)
        den.index_add_(0, idx, torch.ones_like(val))
        passes.append((y0, y1, ok, flat, d))
    mean = num / den.clamp_min(1)
    sd = torch.sqrt((sq / den.clamp_min(1) - mean * mean).clamp_min(0))
    num.zero_()
    den.zero_()
    for y0, y1, ok, flat, d in passes:               # pass 2: means without the outliers
        v = mic[y0:y1].float().to(wd)
        keep = ok & ((v - mean[flat.clamp(0, len(mean) - 1)]).abs() <= SUBTRACT_CLIP * sd[flat.clamp(0, len(sd) - 1)])
        num.index_add_(0, flat[keep], v[keep])
        den.index_add_(0, flat[keep], torch.ones_like(v[keep]))
    prof = (num / den.clamp_min(1)).view(nseg, nbins).float()
    cnt = den.view(nseg, nbins)
    ok_c = cnt > 0                                   # background: a ramp from the inner side's level to the outer's

    def level(sel):
        w = (sel[None] & ok_c).float()
        return (prof * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1), w.sum(1, keepdim=True) > 0
    dist = (torch.arange(nbins, device=dev) - nb).float() * bin_a
    outer = dist >= half_a
    lv_out, has_out = level(outer)
    lv_in, has_in = level(outer.flip(0))
    lv_in, lv_out = torch.where(has_in, lv_in, lv_out), torch.where(has_out, lv_out, lv_in)
    c = half_a + base_a / 2                          # (the two windows' middles)
    base = lv_in + (lv_out - lv_in) * ((dist + c) / (2 * c))[None]
    prof = torch.where(ok_c, prof - base, torch.zeros_like(prof))
    for y0, y1, ok, flat, d in passes:               # the model at each pixel: linear between bins, tapered
        fb = d / bin_a + nb
        b0 = fb.floor().long().clamp(0, nbins - 2)
        f = (fb - b0).clamp(0, 1)
        sg = flat // nbins
        sg = sg.clamp(0, nseg - 1)
        val = prof[sg, b0] * (1 - f) + prof[sg, b0 + 1] * f
        ad = d.abs()
        tap = torch.where(ad <= half_a - taper_a, torch.ones_like(ad),
                          0.5 * (1 + torch.cos(math.pi * ((ad - (half_a - taper_a)) / taper_a).clamp(0, 1))))
        model[y0:y1] = torch.where(ok & (ad < half_a), val * tap, torch.zeros_like(val))
    if info is not None:
        info.update(segments=nseg, pixels=int(sum(int(o.sum()) for _, _, o, _, _ in passes)),
                    profile_rms=round(float(prof[cnt.sum(1) > 0].pow(2).mean().sqrt()), 4) if nseg else 0.0)
    return model
