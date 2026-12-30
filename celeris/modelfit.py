# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Rigid-body fitting of an atomic model into a map, and the FitModel job ("Fit model into map").

    r = fit_model(model, vol, apix, resolution_a=3.5, copies="auto")   # modelval.Model, map (z, y, x), pixel size
    r["model"]            the model placed in the map's frame (A; the frame of the map's origin): every copy, chains
                          renamed A, B, ... when there are several
    r["R"], r["d"]        x_map = R x_model + d (the first copy);  r["hand_flipped"]: it fits the mirrored map
    r["copies"]           per copy: R, d, cc, z, overlap with the others, its model
    r["solutions"]        every distinct placement (copies of a subunit are distinct; chain swaps merge), r["confidence"]

Frame: positions p in A about the map's centre voxel n // 2 (the convention of voltools: resampling keeps that voxel);
an atom at map-frame x is at p = x - origin - (n // 2) apix. The fitted transform acts on the model's coordinates about
their centroid c: p = R (x - c) + T.

1. Global search (exhaustive over rotations, FFT over translations): the map and the model map at a search
   resolution (search_res_a; default 8 A, or the map's resolution when coarser) on a grid of 1/3 of it; rotations on a
   super-Fibonacci grid over SO(3) (Alexa 2022) of angular_step_deg (default from the model's size: the step that moves
   its outermost atom by about 1.2 x the search resolution at 8 A, finer for coarser maps, 6-15 deg); for each rotation
   the local (normalised) correlation of the rotated model map with the map, inside the model map's envelope, at every
   translation at once (Roseman 2003: the map's mean and variance under the moving envelope from two more FFTs). Each
   rotation keeps its 3 best local maxima over translations. cascade (auto / on / off; auto = on for a model of >=
   CASCADE_MIN_ELEMENTS resolution elements at the coarse resolution): coarse to fine - every rotation of a 2x coarser
   grid at 2x the search resolution (1 / 8 of the rotations on 1 / 8 of the voxels), the rotations cascade_keep keeps
   (the best by score, those out of the noise, the best few at every site), then only the grid's rotations within 1.5
   coarse steps of a kept one (the coarse grid's covering radius) plus a uniform sample (the noise) and the null
   scores' starting rotations, scored exactly as the full search scores them; every rotation when those cover half
   the grid.
2. Local refinement (ChimeraX fitmap's correlation about the mean, envelope on): the model map's points above the
   level that encloses 1.5 x the model's volume, the map sampled there (trilinear) and correlated about the means;
   all six parameters (rotation as a rotation vector scaled by the radius of gyration, so that one unit moves atoms by
   ~1 A; the shift) by gradient steps (Adam, decaying step) from the best distinct search peaks and from random starts,
   coarse to fine: the search resolution, an intermediate one, the map's resolution on its own grid (the best distinct
   placements of each hand within FINAL_RANGE of its best, so that the map's level decides). Optionally a scale (the
   map's pixel size relative to the model) and, after the whole model, each chain on its own.
3. Hand: the search is repeated on the mirrored map (z about the centre voxel, voltools.flip_hand); the better hand
   wins and both scores are reported.
4. Placements: the refined candidates are distinct when their C-alphas differ (mean nearest-neighbour distance above
   max(2 A, 0.3 x the search resolution), so a homo-oligomer placed with its chains permuted is one); the map's point
   group (RELION frames about the centre voxel) or a helical map job's screw labels the best one's mates. Noise: the MAD
   of the per-rotation search scores.
5. Copies (copies = n or auto): L = the placements in score order that overlap none before them (share of C-alphas
   within CLASH_A <= MAX_OVERLAP). n: the first n. auto: the split of L where its last copy stands most sigmas above the
   next placement (>= Z_COPY, every copy >= COPY_CC_FRACTION of the best; the end of L is compared with the noise's
   median: a crowded map). More copies than the first candidates held: new searches with the copies found taken out of
   the map (MAX_ROUNDS); with a point group, the best one's symmetry mates are candidates too. All copies are refined
   together at the map's resolution, each kept CLASH_A from the others' C-alphas (a quadratic penalty).
   Confidence: the separation of the best placement from the best one that is neither a copy nor a mate, in sigmas:
   unique (>= 3), probable (>= 1.5), ambiguous.

Measured (scripts/modelfit_bench.py: one chain, a domain, or a trimmed (15 %) poly-Ala model with 1 A noise, from
random poses, into deposited maps as they are and low-passed; the error is the C-alpha RMSD to the nearest deposited
copy; RTX 5090 shared): 6CVM chain A in EMD-7770 (beta-gal, D2, searched as C1) 4 / 4 copies at 1.9, 8 and 12 A, 0.04 /
0.33 / 0.6 A, 3-11 s; 6KFH chain A in EMD-9973 (INX-6, C8, detergent micelle) 8 / 8 copies at 3.6 and 8 A, 0.06 /
0.23 A, 4-6 s. Before (one copy, 2.5 x res search): INX-6 and the beta-gal TIM barrel at 8 and 12 A 0 / 3 (45-56 A off).
INX-6 at 12 A (C1 search): every start placed (1.3 A), 6-8 of the 8 copies (all 8 with C8 given). Fails: the beta-gal
TIM barrel (residues 334-627) at 12 A - its search score is below a wrong place's and no peak lands on it. ChimeraX
fitmap's random search (100 placements, cam, contour at the model's volume) placed 4 of the same 42 probes (2.5-330 s);
ours 40 of 42. fitmap refinement from our INX-6 fits moves them 0.06 A (3.6 A map) and 0.09 A (8 A; 0.24 -> 0.17 A from
the deposited place). Synthetic (tests/test_modelfit.py): rotation error 0.03 deg, centroid
0.001 A; C2 / C4 / D2 copies within 0.01 A, a C3 trimer at 12 A within 0.16 A.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged
from . import pathmap

PHI_SF = math.sqrt(2.0)
CLASH_A = 3.5           # C-alphas of two copies closer than this clash (a joint fit keeps them apart)
CLASH_W = 1.0           # the clash penalty's weight against the correlation (per C-alpha, A^2)
SEARCH_RES_A = 8.0      # the global search's resolution (the map's own when coarser)
Z_COPY = 3.0            # copies = auto: the last copy this many sigmas (the search's noise) above the best other placement
COPY_CC_FRACTION = 0.6  # ... and scores at least this share of the best placement's correlation
MAX_OVERLAP = 0.1       # placements sharing more than this share of their C-alphas (within CLASH_A) overlap
FINAL_PER_HAND = 6      # distinct placements per hand refined to the map's resolution before the best is chosen
FINAL_RANGE = 0.9       # ... those scoring at least this share of the hand's best at the search level
MASK_A = 3.0            # a copy taken out of the map for the next search: its atoms' surroundings to 3 A + 0.15 x the
                        # search resolution (0.5 x res + 1.5 A also wiped the neighbouring subunits of INX-6 at 12 A)
NULL_MIN = 8            # refined random starts off the copies the noise needs ...
NULL_DRAWS = 3          # ... drawing up to this many batches of 32 (else the grid's per-rotation scores)
Z_HAND = 3.0            # hands closer than this many sigmas (the refined wrong placements' spread) are not decided
MAX_ROUNDS = 6          # searches with the copies found so far taken out of the map
# coarse-to-fine global search (global_search cascade, cascade_stage1; FitModel `cascade`)
CASCADE_RES = 2.0       # stage 1 at this many times the search's resolution (on a grid of a third of it) ...
CASCADE_STEP = 2.0      # ... and this many times its rotation step (about 1 / 8 of the rotations on 1 / 8 of the voxels)
CASCADE_STEP_MAX = 25.0 # (deg)
CASCADE_PIXEL = 1 / 3.0 # stage 1's pixel: this share of its resolution
CASCADE_PER_ROT = 5     # positions (local maxima) per coarse rotation
CASCADE_TOP = 64        # coarse rotations kept: the best this many by their best score ...
CASCADE_TOP_SHARE = 0.02  # ... at least this share of the coarse grid,
CASCADE_Z = 3.0         # ... every one this many robust sigmas above the coarse grid's median,
CASCADE_SITE_Z = 3.0    # ... and at each site (positions within half the model's radius) out of the noise by this much
CASCADE_SITE_K = 8      # its best this many rotations
CASCADE_SITES = 400     # (sites at most)
CASCADE_RHO = 1.5       # stage 2: every grid rotation within this many coarse steps of a kept coarse rotation (the
                        # grid's covering radius: a random rotation lies up to 1.47 steps from it, 0.8 on average)
CASCADE_SAMPLE = 512    # ... and a uniform sample of this many grid rotations for the noise (median / MAD)
CASCADE_SEED = 7
CASCADE_FULL_SHARE = 0.5  # stage 2 over more than this share of the grid: every rotation (the full search)
CASCADE_MIN_ELEMENTS = 25  # cascade auto: on for a model of at least this many resolution elements at the coarse
                        # stage's resolution (18 A^3 per heavy atom / res^3: ~5,700 heavy atoms at a 16 A coarse
                        # stage). A smaller model is a blob there and its true placement can rank below wrong ones (a
                        # gap-junction subunit, 2,600 atoms, in its micelle: rank 109 - 475 of 434 - 3,454 coarse
                        # rotations at 16 A; copies lost in 14 of 18 runs with the cascade on)
PSI_SF = 1.533751168755204288118041


def _dev():
    return gpu.default() if gpu.available() else torch.device("cpu")


# --------------------------------------------------------------------------------------------- rotations
def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternions (n, 4) as (x, y, z, w) -> rotation matrices (n, 3, 3)."""
    q = q / q.norm(dim=1, keepdim=True)
    x, y, z, w = q.unbind(1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def rotation_grid(n: int) -> torch.Tensor:
    """n rotations spread evenly over SO(3): super-Fibonacci spirals (Alexa 2022), (n, 3, 3) float64."""
    s = torch.arange(n, dtype=torch.float64) + 0.5
    r = torch.sqrt(s / n)
    R = torch.sqrt(1.0 - s / n)
    a = 2 * math.pi * s / PHI_SF
    b = 2 * math.pi * s / PSI_SF
    q = torch.stack([r * torch.sin(a), r * torch.cos(a), R * torch.sin(b), R * torch.cos(b)], 1)
    return quat_to_matrix(q)


def rotations_for_step(step_deg: float) -> int:
    """Grid size whose covering radius is about step_deg / 2 ... step_deg (the measured largest distance of a random
    rotation to the grid is ~0.75 step): pi / (t - sin t) rotations lie within t of one another on average."""
    t = math.radians(step_deg)
    return int(math.ceil(math.pi / (t - math.sin(t))))


def rotvec(w: torch.Tensor) -> torch.Tensor:
    """Rotation vectors (n, 3, radians) -> matrices (n, 3, 3) (Rodrigues; differentiable, safe at 0)."""
    th2 = (w * w).sum(1, keepdim=True)
    th = torch.sqrt(th2 + 1e-24)
    k = w / th
    K = torch.zeros(len(w), 3, 3, dtype=w.dtype, device=w.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - K.transpose(1, 2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    I = torch.eye(3, dtype=w.dtype, device=w.device)[None]
    return I + s * K + (1 - c) * (K @ K)


def angle_between(R1, R2) -> float:
    """Rotation angle (deg) of R1^T R2."""
    R = np.asarray(R1, np.float64).T @ np.asarray(R2, np.float64)
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


# --------------------------------------------------------------------------------------------- maps
def lowpass(v: torch.Tensor, apix: float, res_a: float) -> torch.Tensor:
    """A raised-cosine low-pass of a cubic map: 1 below 0.85 / res, 0 above 1.15 / res."""
    n = v.shape[0]
    from .maputil import kgrid3
    k = kgrid3(n, v.device) / (n * apix)                   # 1/A
    f0, f1 = 0.85 / res_a, 1.15 / res_a
    w = 0.5 + 0.5 * torch.cos(math.pi * ((k - f0) / (f1 - f0)).clamp(0, 1))
    return torch.fft.irfftn(torch.fft.rfftn(v) * w, s=v.shape)


def _resized(v: torch.Tensor, apix: float, a: float) -> tuple[torch.Tensor, float]:
    """v Fourier-resized to about pixel a (the centre voxel n // 2 stays the centre): (map, the pixel reached)."""
    from .voltools import fourier_resize
    n = v.shape[0]
    m = max(8, int(round(n * apix / a)))
    m += m % 2
    if m >= n:
        return v, apix
    return fourier_resize(v, m), n * apix / m


SYM_CHECK_CC = 0.5      # the asymmetric-unit search needs each operator's copy of the map (at the search's pixel and
                        # resolution, in the density) to correlate this well with it: a stated point group about the
                        # centre voxel in RELION's frame. Synthetic C4 / D2 maps: 0.994 centred, -0.05 - 0.05 with the
                        # axis 2 or 13 A off the centre (a 2 A shift along a D2 2-fold keeps that one: 0.994)


def point_group_check(V: torch.Tensor, apix: float, ops, res_a: float) -> dict:
    """How well the map holds the point group ops (rotations about the centre voxel n // 2, the asymmetric-unit search's
    frame): the map Fourier-resized to res_a / 3 and low-passed to res_a, each operator's copy (voltools.transform_map,
    out(x) = V(S x)) correlated with it over the density (voltools.body_mask). {cc per operator, cc_min, used}. On
    V's device (voltools' helpers otherwise move a CPU map to the default GPU)."""
    from .voltools import body_mask, edge_value, transform_map
    Vg, a = _resized(V - edge_value(V), apix, max(apix, res_a / 3.0))
    Vg = lowpass(Vg, a, res_a)
    body = body_mask(Vg, dev=Vg.device)
    x = Vg[body] - Vg[body].mean()
    ccs = []
    for S in ops:
        cp = transform_map(Vg, np.asarray(S, np.float32), upsample=1, dev=Vg.device)
        y = cp[body] - cp[body].mean()
        ccs.append(round(float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-12)), 4))
    cmin = min(ccs) if ccs else 1.0
    return dict(cc=ccs, cc_min=cmin, used=bool(cmin >= SYM_CHECK_CC))


def _heavy(m) -> np.ndarray:
    return ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))


def _resnum(m) -> np.ndarray:
    """Each atom's residue number as an integer (insertion codes dropped; unreadable: its position)."""
    out = np.arange(len(m.xyz))
    for i, s in enumerate(np.asarray(m.resseq).astype(str)):
        s = s.strip()
        j = 1 if s[:1] == "-" else 0
        while j < len(s) and s[j].isdigit():
            j += 1
        try:
            out[i] = int(s[:j])
        except ValueError:
            pass
    return out


def _model_cube(model, y: np.ndarray, a: float, res_a: float, pad_a: float, dev) -> tuple[torch.Tensor, int]:
    """The model map of atoms at y (A about their centroid) on a cube of pixel a with the centroid at voxel m // 2,
    low-passed to res_a: (map, m)."""
    from dataclasses import replace
    from .modelval import model_map
    r = float(np.linalg.norm(y, axis=1).max()) if len(y) else 1.0
    m = int(math.ceil(2 * (r + pad_a) / a)) + 2
    m += m % 2
    mm = replace(model, xyz=np.asarray(y, np.float64))
    v = model_map(mm, m, a, origin_a=(-(m // 2) * a,) * 3, b_add=max(10 * a * a, 1.0), hydrogens=False, dev=dev)
    return lowpass(v, a, res_a), m


def _points(m: int, dev) -> torch.Tensor:
    c = torch.arange(m, device=dev, dtype=torch.float32) - m // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return torch.stack([x, y, z], -1).reshape(-1, 3)


# --------------------------------------------------------------------------------------------- global search
def asymmetric_unit(Rs: torch.Tensor, ops) -> torch.Tensor:
    """The rotations of a grid in one asymmetric unit of a point group acting on the left (a placement (R, T) and
    (S R, S T) are one placement in a map with that symmetry about its centre): those no S R of which lies nearer the
    identity (trace larger), the Voronoi cell of the identity in each orbit - 1 / |G| of the grid."""
    if not ops:
        return torch.ones(len(Rs), dtype=torch.bool, device=Rs.device)
    tr = Rs.diagonal(dim1=1, dim2=2).sum(-1)
    keep = torch.ones(len(Rs), dtype=torch.bool, device=Rs.device)
    for S in ops:
        St = torch.as_tensor(np.asarray(S), dtype=Rs.dtype, device=Rs.device)
        keep &= torch.einsum("ij,nji->n", St, Rs) <= tr + 1e-6
    return keep


def _max_filter3(x: torch.Tensor, k: int) -> torch.Tensor:
    """The maximum of x (B, n, n, n) over the k^3 cube about each voxel (k odd; beyond the edge: nothing) - the values
    of F.max_pool3d(x, k, 1, k // 2) exactly. On the CPU one axis at a time (the maximum over a cube is the maximum
    over z of the maxima over y of the maxima over x) by element-wise maxima of the array with itself shifted by 1 ..
    k // 2 voxels each way: 3 (k - 1) vectorised passes instead of torch's pooling loop over k^3 neighbours (99 maps of
    64^3, k 5, 3 threads: 0.12 s instead of 1.27 s; half of a global search's time on the CPU was the pooling)."""
    if gpu.is_gpu(x.device):
        return F.max_pool3d(x[:, None], k, 1, k // 2)[:, 0]
    for d in (1, 2, 3):
        n = x.shape[d]
        out = x.clone()
        for s in range(1, min(k // 2, n - 1) + 1):
            a, b = [slice(None)] * 4, [slice(None)] * 4
            a[d], b[d] = slice(0, n - s), slice(s, n)
            a, b = tuple(a), tuple(b)
            torch.maximum(out[a], x[b], out=out[a])         # out[i] = max(out[i], x[i + s])
            torch.maximum(out[b], x[a], out=out[b])         # out[i + s] = max(out[i + s], x[i])
        x = out
    return x


class _Correlator:
    """The global search's correlation at one resolution: the map Fourier-resized to a third of res_a and low-passed to
    it, cropped to the density's box (+ the model's reach, padded so that no correlation wraps), and the model map with
    its envelope. run(Rs, per_rot): for each rotation the local (normalised) correlation of the rotated model map with
    the map inside the envelope at every translation at once (Roseman 2003: the map's mean and variance under the moving
    envelope from two more FFTs); the best per_rot local maxima over translations."""

    def __init__(self, V: torch.Tensor, apix: float, model, res_a: float, region=None, pixel_frac: float = 1 / 3.0):
        from .engine import gpu_free
        from .voltools import edge_value
        dev = V.device
        self.dev = dev
        keep = _heavy(model)
        xyz = model.xyz[keep]
        c = xyz.mean(0)
        y = xyz - c
        self.c = c
        self.rad = rad = float(np.linalg.norm(y, axis=1).max())
        self.res_a = res_a
        a0 = max(apix, res_a * pixel_frac) if pixel_frac != 1 / 3.0 else max(apix, res_a / 3.0)
        Vg, a = _resized(V - edge_value(V), apix, a0)
        Vg = lowpass(Vg, a, res_a)
        self.a = a
        self.Ng = Ng = Vg.shape[0]
        M, m = _model_cube(model, model.xyz - c, a, res_a, 0.6 * res_a, dev)
        W = (M > 0.02 * M.max()).float()
        self.m = m
        # the part of the map the model can lie in: the density's bounding box (+ the model's radius), on a grid that
        # fits the model map; the rest of a big box is solvent
        thr = float(Vg.mean() + 1.5 * Vg.std())
        occ = Vg > thr
        if region is not None:
            rg = _resized(region.float(), apix, a0)[0]
            occ = occ & (rg > 0.5)
        lo, hi = np.zeros(3, int), np.full(3, Ng - 1)
        if bool(occ.any()):
            idx = torch.nonzero(occ)
            lo, hi = idx.min(0).values.cpu().numpy(), idx.max(0).values.cpu().numpy()        # z, y, x
        margin = int(math.ceil(0.5 * rad / a)) + 2
        lo, hi = np.maximum(lo - margin, 0), np.minimum(hi + margin, Ng - 1)
        # the crop: no correlation may wrap around (the FFT's correlation is circular; a template at the crop's edge
        # read the density on the other side - up to 112 px the whole map was the crop, beyond it the density's box).
        # The map content a template centred in lo..hi sees, C0..C1 (within its half width h of them, inside the map:
        # outside it, zeros - the solvent level, the map's edge value taken off), starts the crop; N > hi + h - C0 and
        # > C1 - lo + h on every axis keeps an aliased position off that content. Then a 2-3-5-7-smooth size
        from .tm2d import smooth_sizes
        h = m // 2 + 1
        C0, C1 = np.maximum(lo - h, 0), np.minimum(hi + h, Ng - 1)
        self.N = N = smooth_sizes(max(int(np.max(np.maximum(hi + h - C0, C1 - lo + h))) + 1, m))[0]
        self.o = o = C0.astype(int)                             # crop start (z, y, x) in the full grid
        Vc = torch.zeros((N, N, N), device=dev)
        src = [slice(max(0, o[k]), min(Ng, o[k] + N)) for k in range(3)]
        dst = [slice(s.start - o[k], s.stop - o[k]) for k, s in enumerate(src)]
        Vc[tuple(dst)] = Vg[tuple(src)]
        allowed = torch.zeros((N, N, N), dtype=torch.bool, device=dev)
        inner = [slice(max(0, lo[k] - o[k]), min(N, hi[k] - o[k] + 1)) for k in range(3)]
        allowed[tuple(inner)] = True
        if region is not None:
            rc = torch.zeros((N, N, N), device=dev)
            rc[tuple(dst)] = rg[tuple(src)]
            allowed &= rc > 0.5
        self.allowed = allowed
        # the positions' box inside the crop (lo..hi): the scores are normalised, masked, pooled and ranked there only
        self.inner = tuple(inner)
        self.inner0 = [int(sl.start) for sl in inner]
        self.FT = torch.fft.rfftn(Vc)
        self.FT2 = torch.fft.rfftn(Vc * Vc)
        vin = Vc[Vc > thr]
        var_ref = float(vin.var()) if vin.numel() > 10 else float(Vc.var())
        W_sum = float(W.sum())
        self.floor = 0.05 * W_sum * var_ref
        del Vc, Vg
        k = torch.fft.fftfreq(N, device=dev) * N
        kh = torch.arange(N // 2 + 1, device=dev, dtype=torch.float32)
        self.ramp = torch.exp(2j * math.pi * (m // 2) * (k[:, None, None] + k[None, :, None] + kh[None, None, :]) / N)
        self.P = _points(m, dev)
        self.per = int(max(1, min(256, (0.5 * gpu_free(dev) if gpu.is_gpu(dev) else 2e9) // (72 * N ** 3 + 40 * m ** 3))))
        self.pool = 2 * max(1, int(round(0.5 * res_a / a))) + 1     # local maxima at least ~ the resolution apart
        self.M5, self.W5 = M[None, None], W[None, None]
        self.MW5 = torch.stack([M, W])[None]                    # (1, 2, m, m, m): both sampled in one call

    def run(self, Rs: torch.Tensor, per_rot: int = 3, log=print):
        """Rotations Rs (n, 3, 3) on the device: (best local correlations (n, per_rot) tensor, their positions (n,
        per_rot, 3): the model centroid in A about the map's centre voxel)."""
        N, m, P, ramp, FT, FT2 = self.N, self.m, self.P, self.ramp, self.FT, self.FT2
        floor, pool = self.floor, self.pool
        iz, iy, ix = self.inner
        z0, y0, x0 = self.inner0
        allowed = self.allowed[iz, iy, ix]
        nz, ny, nx = allowed.shape
        dev = self.dev
        nr = len(Rs)
        per_rot = max(1, int(per_rot))
        best = torch.empty(nr, per_rot, device=dev)
        arg = torch.empty(nr, per_rot, dtype=torch.long, device=dev)
        MW5 = self.MW5
        neg = torch.tensor(-2.0, device=dev)

        def scores(i, B):                                   # rotations i..i+B-1: the best per_rot of each
            R = Rs[i:i + B]
            q = P[None] @ R                                 # (B, m^3, 3): R^T p, as rows
            g = ((q + m // 2 + 0.5) / m * 2 - 1).reshape(B, m, m, m, 3)
            TW = F.grid_sample(MW5.expand(B, 2, m, m, m), g, align_corners=False)
            Tm, Wm = TW[:, 0], TW[:, 1]
            del q, g
            sw = Wm.sum((1, 2, 3), keepdim=True).clamp_min(1e-6)
            mu = (Tm * Wm).sum((1, 2, 3), keepdim=True) / sw
            Tn = Wm * (Tm - mu)
            dm = torch.sqrt((Tn * (Tm - mu)).sum((1, 2, 3))).clamp_min(1e-12)
            del Tm
            Fm = torch.fft.rfftn(Tn, s=(N, N, N)) * ramp
            Fw = torch.fft.rfftn(Wm, s=(N, N, N)) * ramp
            del Tn, Wm
            num = torch.fft.irfftn(FT[None] * Fm.conj(), s=(N, N, N))[:, iz, iy, ix]
            del Fm
            s1 = torch.fft.irfftn(FT[None] * Fw.conj(), s=(N, N, N))[:, iz, iy, ix]
            s2 = torch.fft.irfftn(FT2[None] * Fw.conj(), s=(N, N, N))[:, iz, iy, ix]
            del Fw
            vt = (s2 - s1 * s1 / sw).clamp_min(floor)
            del s1, s2
            lcc = num / (dm[:, None, None, None] * torch.sqrt(vt))
            del num, vt
            lcc = torch.where(allowed[None], lcc, neg)
            if per_rot > 1:                                 # local maxima only
                # the cube's maximum as three maxima along the axes (the same values: 3 x pool instead of pool^3 taps)
                mx, h_ = lcc[:, None], pool // 2
                mx = F.max_pool3d(mx, (pool, 1, 1), 1, (h_, 0, 0))
                mx = F.max_pool3d(mx, (1, pool, 1), 1, (0, h_, 0))
                mx = F.max_pool3d(mx, (1, 1, pool), 1, (0, 0, h_))[:, 0]
                lcc = torch.where(lcc >= mx, lcc, neg)
                del mx
            v_, j_ = lcc.reshape(B, -1).topk(min(per_rot, nz * ny * nx), dim=1)
            if v_.shape[1] < per_rot:                       # (fewer positions than maxima asked for)
                pad = per_rot - v_.shape[1]
                v_ = torch.cat([v_, neg.expand(B, pad)], 1)
                j_ = torch.cat([j_, j_[:, :1].expand(B, pad)], 1)
            jz, jy, jx = j_ // (ny * nx), (j_ // nx) % ny, j_ % nx       # index in the inner box -> in the crop
            return v_, ((jz + z0) * N + (jy + y0)) * N + (jx + x0)

        def keep(i, B, bj):
            best[i:i + B], arg[i:i + B] = bj
        # a batch that runs out of memory anyway (other allocations on the card since it was sized): halved
        done = gpu.in_batches(scores, keep, nr, self.per)
        if done < self.per:
            log(f"[fit] global search: out of GPU memory with {self.per} rotations per batch, continued with {done}")
        arg = arg.cpu().numpy()
        tz, ty, tx = np.unravel_index(arg, (N, N, N))
        full = np.stack([tx, ty, tz], -1) + self.o[::-1][None, None]  # x, y, z index in the resized map
        return best, (full - self.Ng // 2) * self.a


def search_step(res_a: float, rad: float) -> float:
    """The global search's rotation step (deg): the step that moves the outermost atom (rad A from the centroid) by
    ~1.2 x the search resolution at 8 A; finer below 8 A (k (8 / res)^2: weaker maps need it - INX-6 at 12 A: 1 of 3
    starts missed every subunit at 15 deg, none at 8 deg), at about the same cost (the grid shrinks as res^3 while the
    rotations grow as res^3); 6 - 15 deg."""
    k = 1.2 * min(1.0, (SEARCH_RES_A / res_a) ** 2)
    return float(np.clip(math.degrees(k * res_a / max(rad, 1.0)), 6.0, 15.0))


def null_draws(nr: int, n: int = 32, seed: int = 0) -> np.ndarray:
    """The grid rotations _null_scores starts from in batch `seed` (indices into a grid of nr)."""
    rng = np.random.default_rng(seed)
    return rng.choice(nr, size=min(n, nr), replace=False)


def near_rotations(Rk: torch.Tensor, Rs: torch.Tensor, rho_deg: float, chunk: int = 4096, ops=None) -> torch.Tensor:
    """Mask (len(Rs),): the rotations of Rs within rho_deg of one of Rk (angle of Rk^T R: trace >= 1 + 2 cos rho).
    ops: the map's point-group rotations other than the identity (asymmetric_unit's): also within rho_deg of a
    symmetry mate S Rk - the same placement, and the only neighbours of a kept rotation across the unit's boundary."""
    out = torch.zeros(len(Rs), dtype=torch.bool, device=Rs.device)
    if not len(Rk):
        return out
    thr = 1.0 + 2.0 * math.cos(math.radians(rho_deg)) - 1e-6
    Rk = Rk.to(Rs.dtype)
    mates = [None] + [torch.as_tensor(np.asarray(S), dtype=Rs.dtype, device=Rs.device) for S in (ops or [])]
    for S in mates:
        Rm = Rk if S is None else torch.einsum("ab,kbc->kac", S, Rk)
        for i in range(0, len(Rm), chunk):
            tr = torch.einsum("kij,nij->kn", Rm[i:i + chunk], Rs)  # trace((S Rk)^T R)
            out |= (tr >= thr).any(0)
    return out


def cascade_keep(best: np.ndarray, T: np.ndarray, rad: float, res_a: float, z_keep: float = 0.0,
                 top: int = 0, site_k: int = 0) -> np.ndarray:
    """The coarse stage's rotations kept for the fine one (indices): best (n, per_rot) local correlations at T (n,
    per_rot, 3) A. Kept: (1) the top rotations by their best score (CASCADE_TOP, at least 2 % of the grid);
    (2) every rotation whose best score stands z_keep (CASCADE_Z) robust sigmas (median / MAD of the rotations' best
    scores) above the median; (3) at each site - the positions of the local maxima, merged within half the model's
    radius (at least the resolution) - its CASCADE_SITE_K best rotations, for every site whose best score is out of the
    noise by CASCADE_SITE_Z: copies at other sites, and a weaker site the best rotations all missed."""
    z_keep = z_keep or CASCADE_Z
    top = top or CASCADE_TOP
    site_k = site_k or CASCADE_SITE_K
    n = len(best)
    b0 = best[:, 0]
    med, sig = _sigma(b0)
    keep = np.zeros(n, bool)
    keep[np.argsort(-b0)[:max(top, int(math.ceil(CASCADE_TOP_SHARE * n)))]] = True
    keep |= b0 >= med + z_keep * sig
    # sites: pairs in descending score; a pair farther than r from every site's first pair opens a site
    flat = best.reshape(-1)
    order = np.argsort(-flat)
    order = order[flat[order] >= med + CASCADE_SITE_Z * sig]
    r = max(res_a, 0.5 * rad)
    cen, cnt = [], []
    Tf = T.reshape(-1, 3)
    for f in order:
        t = Tf[f]
        i = int(f) // best.shape[1]
        if cen:
            d = np.linalg.norm(np.asarray(cen) - t, axis=1)
            j = int(np.argmin(d))
            if d[j] < r:
                if cnt[j] < site_k and not keep[i]:
                    keep[i] = True
                    cnt[j] += 1
                elif cnt[j] < site_k:
                    cnt[j] += 1
                continue
        if len(cen) >= CASCADE_SITES:
            continue
        cen.append(t)
        cnt.append(1)
        keep[i] = True
    return np.flatnonzero(keep)


def global_search(V: torch.Tensor, apix: float, model, res_a: float, step_deg: float = 0.0, region=None,
                  per_rot: int = 3, point_ops=None, cascade=False, log=print) -> dict:
    """Every rotation of the grid, every translation by FFT (local correlation in the model map's envelope).
    V: the map (n^3, background subtracted or not) on the device. Returns rotations (n_r, 3, 3), score (n_r,), T (n_r, 3:
    the model centroid's position, A about V's centre voxel), the search's pixel and step, seconds; per_rot > 1: also
    the best per_rot local maxima over translations of each rotation (score_all (n_r, per_rot), T_all (n_r, per_rot, 3):
    copies of a subunit at several sites, a site the best translation of a rotation missed). point_ops: the map's
    point-group rotations other than the identity (about the map's centre): only the rotations of one asymmetric unit
    are searched (asymmetric_unit); the other copies are their symmetry mates.

    cascade (True, "auto" or False): coarse to fine (cascade_stage1): every rotation of a grid CASCADE_STEP x coarser at
    CASCADE_RES x the resolution, then only the grid's rotations near the coarse ones kept (cascade_keep), scored as
    here. "auto": only for a model large enough to stand out at the coarse stage's resolution (cascade_elements >=
    CASCADE_MIN_ELEMENTS: a large domain or more at an 8 A search; small models are searched in full). When the kept
    rotations' neighbourhoods cover more than CASCADE_FULL_SHARE of the grid, every rotation is scored (the full search).
    A coarse-to-fine result has R / score / T = a uniform sample of the grid's rotations (the noise: median / MAD, null
    starts), R_all / score_all / T_all = every rotation scored (the peaks), null_starts = the rotations and positions
    _null_scores starts from in its first NULL_DRAWS batches - the same draws as the full grid's -, `cascade` (the
    stages' sizes and seconds) and `coarse` (the coarse stage's rotations, scores, positions and the indices kept)."""
    t0 = time.perf_counter()
    dev = V.device
    C = _Correlator(V, apix, model, res_a, region)
    step = step_deg or search_step(res_a, C.rad)
    nr = rotations_for_step(step)
    Rs = rotation_grid(nr).float().to(dev)
    n_full = nr
    if point_ops:
        Rs = Rs[asymmetric_unit(Rs, point_ops)]
        nr = len(Rs)
    a, N = C.a, C.N
    if cascade == "auto":
        cascade = cascade_elements(model, res_a) >= CASCADE_MIN_ELEMENTS
    info = None
    if cascade:
        idx, info, stage1 = cascade_stage1(V, apix, model, res_a, step, region, point_ops, Rs, C, log=log)
        if idx is not None:
            b2, T2 = C.run(Rs[torch.as_tensor(idx, device=dev)], per_rot, log=log)
            sc = b2.cpu().double().numpy()
            pos = {int(j): k for k, j in enumerate(idx)}
            sample = info.pop("_sample")
            srow = np.array([pos[int(j)] for j in sample])
            Rcpu = Rs.cpu().double()
            nulls = {}
            for s_ in range(NULL_DRAWS):
                d_ = null_draws(nr, 32, s_)
                nulls[s_] = (Rcpu[d_], T2[np.array([pos[int(j)] for j in d_]), 0])
            out = dict(R=Rcpu[sample], score=sc[srow, 0], T=T2[srow, 0], R_all=Rcpu[idx], score_all=sc, T_all=T2,
                       null_starts=nulls, pixel_a=a, step_deg=step, rotations=nr, rotations_grid=n_full, grid=N,
                       res_a=res_a, centroid=C.c, seconds=round(time.perf_counter() - t0, 2), cascade=info,
                       coarse=stage1)
            log(f"[fit] global search, coarse to fine: {info['rotations']:,} rotations ({info['step_deg']:.1f} deg) at "
                f"{info['res_a']:.1f} A, {info['kept']:,} kept; then {len(idx):,} of {nr:,} rotations ({step:.1f} deg"
                + (f"; one asymmetric unit of {n_full:,}" if point_ops else "") + f") x {N}^3 translations at "
                f"{res_a:.1f} A ({a:.2f} A/px): best local correlation {sc.max():.3f} ({out['seconds']} s)")
            return out
        info.pop("_sample", None)
    best, T_all = C.run(Rs, per_rot, log=log)
    sc = best.cpu().double().numpy()
    out = dict(R=Rs.cpu().double(), score=sc[:, 0], T=T_all[:, 0], score_all=sc, T_all=T_all, pixel_a=a, step_deg=step,
               rotations=nr, rotations_grid=n_full, grid=N, res_a=res_a, centroid=C.c,
               seconds=round(time.perf_counter() - t0, 2))
    if info is not None:
        out["cascade"] = info
    log(f"[fit] global search: {nr:,} rotations ({step:.1f} deg"
        + (f"; one asymmetric unit of {n_full:,}" if point_ops else "") + f") x {N}^3 translations at {res_a:.1f} A "
        f"({a:.2f} A/px): best local correlation {best.max():.3f} ({out['seconds']} s)"
        + ("" if info is None else "; the region mask leaves no position on the coarse search's grid, so every rotation "
           "was scored" if info.get("coarse_empty") else
           f"; the coarse search kept {info['kept']:,} of {info['rotations']:,} rotations, whose neighbourhoods cover "
           f"{100 * info['fine_share']:.0f} % of the grid, so every rotation was scored"))
    return out


def cascade_elements(model, res_a: float) -> float:
    """The model's volume (18 A^3 per heavy atom) in resolution elements of the coarse stage (CASCADE_RES x res_a)^3."""
    return 18.0 * float(_heavy(model).sum()) / (CASCADE_RES * res_a) ** 3


def cascade_stage1(V: torch.Tensor, apix: float, model, res_a: float, step: float, region, point_ops, Rf: torch.Tensor,
                   C2, log=print):
    """The coarse stage of a coarse-to-fine global search (as TemplateMatch's sieve before its finer stages): every
    rotation of a grid CASCADE_STEP x coarser than the search's (step) at CASCADE_RES x its resolution, on a grid of
    CASCADE_PIXEL of that, each rotation's CASCADE_PER_ROT best positions; the rotations cascade_keep keeps. Returns
    (the indices of the search grid Rf's rotations to score: every one within CASCADE_RHO coarse steps of a kept one, a
    uniform sample of CASCADE_SAMPLE for the noise and the null scores' starting rotations; None when those cover more
    than CASCADE_FULL_SHARE of the grid), info (with "_sample": the sample's indices), the coarse scores. A placement
    the full search finds is found as well when its rotation's coarse neighbourhood is kept."""
    t0 = time.perf_counter()
    dev = V.device
    nr = len(Rf)
    res_c = CASCADE_RES * res_a
    step_c = min(CASCADE_STEP_MAX, CASCADE_STEP * step)
    C1 = _Correlator(V, apix, model, res_c, region, CASCADE_PIXEL)
    nc = rotations_for_step(step_c)
    Rc = rotation_grid(nc).float().to(dev)
    nc_full = nc
    if point_ops:
        Rc = Rc[asymmetric_unit(Rc, point_ops)]
        nc = len(Rc)
    b1, T1 = C1.run(Rc, CASCADE_PER_ROT, log=log)
    b1 = b1.cpu().double().numpy()
    kept = cascade_keep(b1, T1, C2.rad, res_c)
    g1 = C1.N
    del C1
    near = near_rotations(Rc[torch.as_tensor(kept, device=dev)], Rf, CASCADE_RHO * step_c, ops=point_ops)
    # the noise's sample and the null starts' rotations (the full search's draws: null_draws on the same grid)
    rng = np.random.default_rng(CASCADE_SEED)
    sample = np.unique(np.concatenate([rng.choice(nr, size=min(CASCADE_SAMPLE, nr), replace=False)]
                                      + [null_draws(nr, 32, s) for s in range(NULL_DRAWS)]))
    sel = near.cpu().numpy()
    sel[sample] = True
    idx = np.flatnonzero(sel)
    info = dict(res_a=round(res_c, 2), step_deg=round(step_c, 2), rotations=nc, rotations_grid=nc_full, grid=g1,
                kept=int(len(kept)), fine=int(len(idx)), fine_share=round(len(idx) / max(1, nr), 4),
                sample=int(len(sample)), stage1_s=round(time.perf_counter() - t0, 2),
                best_coarse=round(float(b1.max()), 4), _sample=sample)
    stage1 = dict(R=Rc.cpu().double(), score_all=b1, T_all=T1, kept=kept)
    if float(b1.max()) <= -1.5:
        # no position allowed at the coarse pixel (a region mask of a few voxels of the search's own grid): the
        # coarse scores rank nothing, so every rotation is scored
        info["full"] = info["coarse_empty"] = True
        return None, info, stage1
    if len(idx) > CASCADE_FULL_SHARE * nr:
        info["full"] = True
        return None, info, stage1
    return idx, info, stage1


def peaks(g: dict, keep: int = 12, rot_deg: float = 0.0, shift_a: float = 0.0) -> list:
    """The best (rotation, translation) peaks of a global search, distinct in pose (rotation more than rot_deg apart or
    the centroid more than shift_a away): [(score, R, T)]."""
    rot_deg = rot_deg or 2.0 * g["step_deg"]
    shift_a = shift_a or g["res_a"]
    sc = g.get("score_all", g["score"][:, None])
    Ta = g.get("T_all", g["T"][:, None])
    flat = sc.reshape(-1)
    order = np.argsort(-flat)[:max(400, 40 * keep)]
    out = []
    for f in order:
        i, k = divmod(int(f), sc.shape[1])
        if flat[f] <= -1.5:
            break
        R, T = g.get("R_all", g["R"])[i].numpy(), Ta[i, k]
        if any(np.linalg.norm(T - T2) < shift_a and angle_between(R, R2) < rot_deg for _, R2, T2 in out):
            continue
        out.append((float(flat[f]), R, T))
        if len(out) == keep:
            break
    return out


# --------------------------------------------------------------------------------------------- local refinement
class Level:
    """One resolution of the local refinement: the map on its grid, the model map's envelope points (A about the
    model centroid) with their values. score(R, T) = correlation about the mean of the model map's values with the map
    sampled at R y + T (ChimeraX fitmap: envelope, correlation about the mean)."""

    def __init__(self, V: torch.Tensor, apix: float, model, y: np.ndarray, res_a: float, pixel_a: float = 0.0,
                 max_points: int = 1_500_000, cache: dict | None = None, seed: int = 0):
        from .voltools import edge_value
        dev = V.device
        a0 = pixel_a or max(apix, res_a / 3.0)
        key = (round(res_a, 3), round(a0, 4))
        if cache is not None and key in cache:
            self.V, self.a = cache[key]
        else:
            Vl, a = _resized(V - edge_value(V), apix, a0)
            self.V, self.a = lowpass(Vl, a, res_a), a
            if cache is not None:
                cache[key] = (self.V, self.a)
        self.N = self.V.shape[0]
        self.res = res_a
        M, m = _model_cube(model, y, self.a, res_a, 0.5 * res_a, dev)
        n_heavy = int(_heavy(model).sum())
        want = int(1.5 * 18.0 * n_heavy / self.a ** 3)
        flat = M.reshape(-1)
        want = max(64, min(want, int(flat.numel() * 0.9)))
        level = float(torch.topk(flat, want).values[-1])
        sel = torch.nonzero(flat >= level).squeeze(1)
        if len(sel) > max_points:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            sel = sel[torch.randperm(len(sel), generator=gen)[:max_points].to(dev)]
        self.y = _points(m, dev)[sel] * self.a                 # A about the centroid
        self.w = flat[sel]
        self.wc = self.w - self.w.mean()
        self.wn = self.wc / self.wc.norm().clamp_min(1e-12)
        self.rg = float(torch.sqrt((self.y * self.y).sum(1).mean()))
        self.V5 = self.V[None, None]

    def sample(self, R: torch.Tensor, T: torch.Tensor, scale=None) -> torch.Tensor:
        y = self.y if scale is None else self.y[None] * scale[:, None, None]
        p = (y @ R.transpose(1, 2) if scale is not None else self.y[None] @ R.transpose(1, 2)) + T[:, None]
        g = ((p / self.a + self.N // 2 + 0.5) / self.N * 2 - 1).reshape(len(R), 1, 1, -1, 3)
        return F.grid_sample(self.V5.expand(len(R), 1, self.N, self.N, self.N), g, align_corners=False)[:, 0, 0, 0]

    def score(self, R: torch.Tensor, T: torch.Tensor, scale=None) -> torch.Tensor:
        v = self.sample(R, T, scale)
        vc = v - v.mean(1, keepdim=True)
        return (vc @ self.wn) / vc.norm(dim=1).clamp_min(1e-12)


def refine(level: Level, R0, T0, steps: int = 80, scale: bool = False, lr0: float = 0.0, lr1: float = 0.0,
           batch: int = 16, avoid=None, ca=None, clash_a: float = CLASH_A, scale0: float = 1.0):
    """Local refinement of poses (R0 (B, 3, 3), T0 (B, 3) A) at one level: Adam on the rotation vector (times the radius
    of gyration: A at the model's surface) and the shift, the step decaying from lr0 (default 0.25 x the level's
    resolution) to lr1 (0.004 x). scale: also a scale factor of the model about its centroid. avoid: C-alphas of other
    copies (A about the centre voxel; one array for all poses, or a list with one per pose) that the model's C-alphas
    ca (A about its centroid) keep clash_a away from (a quadratic penalty: rigid copies that do not overlap). scale0: the
    model scaled by this about its centroid (fixed; the refined scale multiplies it). Returns R, T, cc, s."""
    dev = level.V.device
    R0 = torch.as_tensor(np.asarray(R0), dtype=torch.float32, device=dev).reshape(-1, 3, 3)
    T0 = torch.as_tensor(np.asarray(T0), dtype=torch.float32, device=dev).reshape(-1, 3)
    lr0 = lr0 or 0.25 * level.res
    lr1 = lr1 or 0.004 * level.res
    rg = max(level.rg, 1.0)
    outs = []
    per_pose = isinstance(avoid, (list, tuple))
    if avoid is not None:
        batch = 1 if per_pose else batch
        cat = torch.as_tensor(np.asarray(ca), dtype=torch.float32, device=dev)
    for b0 in range(0, len(R0), batch):
        Rb, Tb = R0[b0:b0 + batch], T0[b0:b0 + batch]
        B = len(Rb)
        av = None
        if avoid is not None:
            a_ = avoid[b0] if per_pose else avoid
            if a_ is not None and len(a_):
                av = torch.as_tensor(np.asarray(a_), dtype=torch.float32, device=dev)
                reach = float(cat.norm(dim=1).max()) + 2 * clash_a
                near = (av[None] - Tb[:, None]).norm(dim=2).min(0).values < reach
                av = av[near] if bool(near.any()) else None
        w = torch.zeros(B, 3, device=dev, requires_grad=True)
        t = torch.zeros(B, 3, device=dev, requires_grad=True)
        s = torch.zeros(B, device=dev, requires_grad=True)
        prm = [w, t] + ([s] if scale else [])
        opt = torch.optim.Adam(prm, lr=lr0, betas=(0.8, 0.95))
        for k in range(steps):
            lr = lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * k / max(1, steps - 1)))
            for gr in opt.param_groups:
                gr["lr"] = lr
            R = rotvec(w / rg) @ Rb
            sc = scale0 * (1 + s / rg) if scale else (None if scale0 == 1 else torch.full((B,), scale0, device=dev))
            cc = level.score(R, Tb + t, sc)
            loss = -cc.sum()
            if av is not None:
                p = (cat[None] if sc is None else cat[None] * sc[:, None, None]) @ R.transpose(1, 2) + (Tb + t)[:, None]
                d = torch.cdist(p, av[None].expand(B, -1, -1))
                loss = loss + CLASH_W * (F.relu(clash_a - d) ** 2).sum() / len(cat)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            R = rotvec(w / rg) @ Rb
            sc = scale0 * (1 + s / rg) if scale else (None if scale0 == 1 else torch.full((B,), scale0, device=dev))
            cc = level.score(R, Tb + t, sc)
            outs.append((R.cpu().double().numpy(), (Tb + t).cpu().double().numpy(), cc.cpu().double().numpy(),
                         (sc.cpu().double().numpy() if sc is not None else np.ones(B))))
    return tuple(np.concatenate([o[k] for o in outs]) for k in range(4))


# --------------------------------------------------------------------------------------------- solutions
def placed(y: np.ndarray, R, T) -> np.ndarray:
    return np.asarray(y) @ np.asarray(R).T + np.asarray(T)


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    """Mean nearest-neighbour distance between two point sets, both ways (A)."""
    from scipy.spatial import cKDTree
    return 0.5 * (float(cKDTree(b).query(a)[0].mean()) + float(cKDTree(a).query(b)[0].mean()))


def group_solutions(cands: list, ca: np.ndarray, sym_ops, thr_a: float) -> list:
    """cands: dicts with R, T, cc, flipped (sorted best first) -> groups [dict(best=cand, members=[...], sym_copies=k)]:
    a candidate joins a group when its C-alphas lie on the group best's (directly: chains permuted, or after one of
    the map's symmetry operators about the centre: (S, t), p -> S p + t)."""
    ops = [(np.eye(3), np.zeros(3))] + [(np.asarray(S, np.float64), np.asarray(t, np.float64)) for S, t in (sym_ops or [])
                                        if not (np.allclose(S, np.eye(3)) and np.allclose(t, 0))]
    Ss = np.stack([o[0] for o in ops])
    ts = np.stack([o[1] for o in ops])
    groups = []
    for c in cands:
        pc = placed(ca, c["R"], c["T"])
        cen = pc.mean(0)
        moved_c = Ss @ cen + ts                       # where each operator puts the candidate's centroid
        hit = None
        for g in groups:
            if g["best"]["flipped"] != c["flipped"]:
                continue
            pb = g["xyz"]
            # the same atom set has the same centroid: only operators that bring the centroids together are tried
            near = np.flatnonzero(np.linalg.norm(moved_c - pb.mean(0), axis=1) < 2 * thr_a)
            for k in near:
                if chamfer(pc @ Ss[k].T + ts[k], pb) < thr_a:
                    hit = (g, int(k))
                    break
            if hit:
                break
        if hit:
            hit[0]["members"].append(c)
            if hit[1] > 0:
                hit[0]["sym_copies"] += 1
        else:
            groups.append(dict(best=c, members=[c], sym_copies=0, xyz=pc))
    return groups


def _sigma(x: np.ndarray) -> tuple[float, float]:
    med = float(np.median(x))
    return med, max(1e-6, 1.4826 * float(np.median(np.abs(x - med))))


# --------------------------------------------------------------------------------------------- the whole fit
def overlap(a: np.ndarray, b: np.ndarray, d: float = CLASH_A) -> float:
    """The share of the points a within d of a point of b (C-alphas of two placements: > ~0.1, they overlap)."""
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return 0.0
    a, b = np.asarray(a), np.asarray(b)
    ca_, cb_ = a.mean(0), b.mean(0)                 # bounding spheres apart: nothing to look up
    if np.linalg.norm(ca_ - cb_) > np.linalg.norm(a - ca_, axis=1).max() + np.linalg.norm(b - cb_, axis=1).max() + d:
        return 0.0
    return float((cKDTree(b).query(a, distance_upper_bound=d)[0] < d).mean())


def _symmetry(sym: str, helical, n: int, apix: float) -> list:
    """The map's symmetry as operators (S, t) about the centre voxel, p -> S p + t: the point group (RELION frames) and,
    for a helical map, the screw copies along z that stay in the box. The identity is first and the point group's
    operators without a screw move come before every screw copy (fit_model reads ops[0] as the placement itself and
    ops[1:n] as the n-fold point group's mates)."""
    ops = [(np.eye(3), np.zeros(3))]
    if sym and str(sym).upper() not in ("C1", "", "NONE", "AUTO"):
        from .abinitio import symmetry_ops
        ops = [(S, np.zeros(3)) for S in symmetry_ops(str(sym)).double().numpy()]
    if helical and helical[0] and float(helical[0]) > 0:
        rise, twist = float(helical[0]), float(helical[1])
        kmax = min(400, int(math.ceil(n * apix / rise)))
        scr = []
        for k in sorted(range(-kmax, kmax + 1), key=lambda k: (abs(k), k)):     # 0, -1, 1, -2, 2, ...
            a = math.radians(k * twist)
            Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
            scr.append((Rz, np.array([0.0, 0.0, k * rise])))
        ops = [(Rz @ S, t) for Rz, t in scr for S, _ in ops]
    return ops


def _null_scores(level: Level, g: dict, n: int = 32, seed: int = 0) -> tuple:
    """Local optima from random starts: random rotations of the search grid at their best translation, refined like
    the peaks (R, T, cc) - more wrong placements for the noise the peaks are compared with (z)."""
    if n == 32 and seed in (g.get("null_starts") or {}):       # a coarse-to-fine search: the full grid's draws
        R0, T0 = g["null_starts"][seed]
        R, T, cc, _ = refine(level, R0.numpy(), T0, steps=60)
        return R, T, cc
    rng = np.random.default_rng(seed)
    nr = len(g["score"])
    idx = rng.choice(nr, size=min(n, nr), replace=False)
    R, T, cc, _ = refine(level, g["R"][idx].numpy(), g["T"][idx], steps=60)
    return R, T, cc


def _masked(V: torch.Tensor, apix: float, xyz_list, radius_a: float) -> torch.Tensor:
    """V with the density near these placed atoms (A about the centre voxel) set to the solvent level: the copies found
    so far taken out, so that a new search finds the next ones."""
    from .modelval import Model, model_mask
    from .voltools import edge_value
    n = V.shape[0]
    xyz = np.concatenate([np.asarray(x) for x in xyz_list]) if xyz_list else np.zeros((0, 3))
    if not len(xyz):
        return V
    m = Model(xyz=xyz, element=np.array(["C"] * len(xyz)), b=np.zeros(len(xyz), np.float32),
              occ=np.ones(len(xyz), np.float32), name=np.array(["CA"] * len(xyz)), resname=np.array(["ALA"] * len(xyz)),
              chain=np.array(["A"] * len(xyz)), resseq=np.array(["1"] * len(xyz)), het=np.zeros(len(xyz), bool))
    mk = model_mask(m, n, apix, origin_a=(-(n // 2) * apix,) * 3, radius_a=radius_a, soft_a=0.5 * radius_a, dev=V.device)
    bg = edge_value(V)
    return bg + (V - bg) * (1 - mk)


def cascade_mode(x):
    """FitModel's cascade setting as global_search takes it: "auto", True (on) or False (off)."""
    if isinstance(x, bool):
        return x
    v = str(x).strip().lower()
    if v in ("auto", ""):
        return "auto"
    if v in ("on", "true", "1", "yes"):
        return True
    if v in ("off", "false", "0", "no"):
        return False
    raise ValueError(f"cascade {x!r}: auto, on or off")


def fit_model(model, vol, apix: float, resolution_a: float = 0.0, origin_a=(0.0, 0.0, 0.0), search: str = "global",
              search_res_a: float = 0.0, angular_step_deg: float = 0.0, check_hand: bool = True, sym: str = "C1",
              region=None, per_chain: bool = False, refine_scale: bool = False, n_candidates: int = 0,
              helical=None, copies=1, starts=None, z_min: float = 0.0, asym_search: bool = True, cascade="auto",
              log=print) -> dict:
    """Fit model (modelval.Model, any frame) into vol (z, y, x) at apix (origin_a: the map's origin, x y z A).
    search "global" (every orientation) or "local" (the model already about in place in the map's frame). copies: 1, n,
    or "auto" (every distinct, non-overlapping placement scoring z_min (default Z_COPY) above the noise): that many
    copies placed and refined together without clashes. starts: placements to refine instead of a search ([{R, T,
    flipped}], R / T as in solutions: x = R (x_model - centroid) + T, A about the centre voxel). Returns the placed
    model (all copies, chains renamed), R / d (x_map = R x + d, the first copy), copies, solutions, confidence."""
    from dataclasses import replace
    from .voltools import flip_hand
    t0 = time.perf_counter()
    dev = _dev()
    V0 = torch.as_tensor(np.asarray(vol, np.float32), device=dev)
    n = V0.shape[0]
    origin = np.asarray(origin_a, np.float64)
    centre_a = origin + (n // 2) * apix
    res = float(resolution_a) if resolution_a and resolution_a > 0 else max(4.0, 3 * apix)
    res = max(res, 2.0 * apix)
    # the search at 8 A (high-resolution maps: fast and smooth enough) or at the map's own resolution - never coarser
    # than the map (a 14 A search of an 8 A map lost INX-6 and a beta-gal domain)
    res_g = search_res_a or max(SEARCH_RES_A, res)
    res_g = max(res_g, res)
    auto = isinstance(copies, str)
    n_want = 0 if auto else max(1, int(copies))
    z_min = z_min or Z_COPY
    keep = _heavy(model)
    xyz = np.asarray(model.xyz, np.float64)
    c = xyz[keep].mean(0)
    y = xyz - c
    ca_sel = (np.asarray(model.name).astype(str) == "CA") & keep
    if ca_sel.sum() < 3:
        ca_sel = keep
    ca = y[ca_sel]
    if len(ca) > 4000:
        # every k-th residue by its number: the same residues in every chain. A stride over the concatenated chains
        # sampled the chains of a homo-oligomer on different residues (6CVM: 1,023-residue chains, k 2), so a copy on
        # another chain's atoms - a symmetry mate, chains swapped - read 3.8 A away: not the same placement (chamfer),
        # not overlapping (2 copies of the whole tetramer in EMD-7770, every atom twice)
        k = int(math.ceil(len(ca) / 4000))
        pick = _resnum(model)[ca_sel] % k == 0
        ca = ca[pick] if pick.sum() >= 3 else ca[::k]
    sym_ops = _symmetry(sym, helical, n, apix)
    n_sym = len(_symmetry(sym, None, n, apix))
    # a point group (no helix): the search over one asymmetric unit of rotations (asymmetric_unit), the other copies as
    # the best's symmetry mates; the mirrored map has the mirrored group D S D (D: z -> -z, flip_hand's)
    D = np.diag([1.0, 1.0, -1.0])
    pops = {fl: ([(D @ S @ D if fl else S) for S, _ in _symmetry(sym, None, n, apix)[1:]]
                 if asym_search and n_sym > 1 and not helical else None) for fl in (False, True)}
    fit_warnings, sym_check = [], None
    if pops[False] and not starts:
        # the unit is one only when the map holds the group about its centre voxel (a VolumeTools shift or crop of a
        # symmetric map keeps its job's symmetry, the axis elsewhere): checked, else the full search
        sym_check = point_group_check(V0, apix, pops[False], res_g)
        if not sym_check["used"]:                 # as C1: no unit, no mates, no grouping by the group
            pops = {False: None, True: None}
            sym_ops, n_sym = [(np.eye(3), np.zeros(3))], 1
            fit_warnings.append(f"the map does not hold {sym} about the box centre in RELION's frame (each operator's "
                                f"copy correlates {sym_check['cc_min']:.2f} at least with the map, < {SYM_CHECK_CC}): "
                                f"the symmetry is not about the box centre, so every orientation was searched instead "
                                f"of one asymmetric unit, and copies come from the search, not from {sym}")
            log(f"[fit] {fit_warnings[-1]}")
    ncand = n_candidates or (16 if n_want == 1 else max(32, 2 * max(n_want, n_sym) + 8))
    timings = {}
    if starts:
        hands = sorted({bool(s.get("flipped", False)) for s in starts})
        search = "given"
    else:
        hands = [False, True] if check_hand and search == "global" else [False]
    cache = {False: {}, True: {}}
    maps = {False: V0}
    if True in hands:
        maps[True] = flip_hand(V0)
    reg = None if region is None else torch.as_tensor(np.asarray(region, np.float32), device=dev)
    res_mid = math.sqrt(res_g * res) if res_g > 1.3 * res else res
    casc = cascade_mode(cascade)
    cands, dists, nulls = [], {}, {}
    for fl in hands:
        V = maps[fl]
        L1 = None
        if search == "global":
            rg_ = None if reg is None else (flip_hand(reg) if fl else reg)
            g = global_search(V, apix, model, res_g, angular_step_deg, rg_, point_ops=pops[fl], cascade=casc, log=log)
            timings[f"search{'_mirror' if fl else ''}_s"] = g["seconds"]
            dists[fl] = g
            st_ = peaks(g, ncand)
            if not st_:                         # (every position masked out: np.stack of nothing before)
                empty = reg is not None and not bool((reg > 0.5).any())        # (the mask itself, not the search)
                raise ValueError("Fit model: " + (
                    "the region mask keeps no voxel above 0.5 (an empty mask): give a mask that covers the subunit's "
                    "density" if empty else
                    "the search found no candidate placement" + (
                        f" inside the region mask (it may be too small for the {g['pixel_a']:.1f} A search pixels)"
                        if reg is not None else " in the map") +
                    " - check that the map holds density (not a constant or empty map) and that the model belongs in it"))
            R0 = np.stack([s[1] for s in st_])
            T0 = np.stack([s[2] for s in st_])
            lcc0 = [s[0] for s in st_]
        elif search == "given":
            mine = [s for s in starts if bool(s.get("flipped", False)) == fl]
            R0 = np.stack([np.asarray(s["R"], np.float64) for s in mine])
            T0 = np.stack([np.asarray(s["T"], np.float64) for s in mine])
            lcc0 = [None] * len(mine)
        else:
            R0 = np.eye(3)[None]
            T0 = (c - centre_a)[None]
            lcc0 = [None]
        t1 = time.perf_counter()
        L1 = Level(V, apix, model, y, res_g, cache=cache[fl])
        R1, T1, cc1, _ = refine(L1, R0, T0, steps=60 if search == "global" else 100)
        for i in range(len(R1)):
            cands.append(dict(R=R1[i], T=T1[i], cc_search=float(cc1[i]), flipped=fl, lcc=lcc0[i], given=i
                              if search == "given" else None))
        if search == "global":
            nulls[fl] = _null_scores(L1, g)
        timings[f"refine_search_level{'_mirror' if fl else ''}_s"] = round(time.perf_counter() - t1, 2)
    cands.sort(key=lambda d: -d["cc_search"])
    thr = max(2.0, 0.3 * res_g)
    groups = group_solutions(cands, ca, sym_ops, thr)
    # the best few groups (both hands) to the map's resolution: which hand, and the best placement
    t2 = time.perf_counter()
    finals = []
    lev3 = {}

    def level3(fl):
        if fl not in lev3:
            lev3[fl] = Level(maps[fl], apix, model, y, res, pixel_a=max(apix, min(res / 3.0, 1.5 * apix)), cache=cache[fl])
        return lev3[fl]

    for fl in hands:
        # the best distinct placements of this hand within FINAL_RANGE of its best (the search level can misrank them:
        # a beta-gal domain at 12 A scored 0.538 at a wrong place and 0.518 in place, 0.502 vs 0.527 at the map's level)
        mine = [gg for gg in groups if gg["best"]["flipped"] == fl]
        gs = [gg for gg in mine[:FINAL_PER_HAND] if gg["best"]["cc_search"] >= FINAL_RANGE * mine[0]["best"]["cc_search"]]
        if search == "given":
            gs = [gg for gg in groups if gg["best"]["flipped"] == fl][:1]
        if not gs:
            continue
        R = np.stack([gg["best"]["R"] for gg in gs])
        T = np.stack([gg["best"]["T"] for gg in gs])
        if res_mid < 0.97 * res_g:
            L2 = Level(maps[fl], apix, model, y, res_mid, cache=cache[fl])
            R, T, _, _ = refine(L2, R, T, steps=60)
        R, T, cc3, s3 = refine(level3(fl), R, T, steps=100, scale=refine_scale)
        for k, gg in enumerate(gs):
            gg["best"].update(R=R[k], T=T[k], cc=float(cc3[k]), scale=float(s3[k]))
            finals.append(gg)
    timings["refine_final_s"] = round(time.perf_counter() - t2, 2)
    if not finals:                          # (a hand's best below zero: FINAL_RANGE x it dropped the best itself)
        best_s = max((gg["best"]["cc_search"] for gg in groups), default=float("nan"))
        hs = {bool(gg["best"]["flipped"]) for gg in groups}           # (search local / given: one hand scored)
        where = "in either hand" if len(hs) > 1 else "in the mirrored hand" if hs == {True} else "in the map's hand"
        raise ValueError(f"Fit model: no placement correlates positively with the map (best local correlation "
                         f"{best_s:.3f} {where}): check that the map is the right one with positive density "
                         "(protein bright) and that the model belongs in it")
    finals.sort(key=lambda gg: -gg["best"]["cc"])
    win = finals[0]["best"]
    flipped = bool(win["flipped"])
    other = next((gg["best"] for gg in finals if gg["best"]["flipped"] != flipped), None)
    # every distinct placement in the winning hand: the refined search peaks, refined random starts (more local optima,
    # so that there are enough wrong placements for the noise) and, with a point group, the best one's symmetry mates;
    # copies of a subunit stay distinct here (no symmetry merging)
    t4 = time.perf_counter()
    L1w = Level(maps[flipped], apix, model, y, res_g, cache=cache[flipped])
    places = []

    def add(R_, T_, cc_, source):
        pc = placed(ca, R_, T_)
        cen = pc.mean(0)
        for p in places:
            if np.linalg.norm(cen - p["cen"]) < 2 * thr and chamfer(pc, p["xyz"]) < thr:
                p["members"] += 1
                # the better-scoring member stands for the placement (not the best's own, refined at the map's
                # resolution): a compact model turned wrongly in the right place is "the same" by C-alpha chamfer, and
                # a symmetry mate merged into such a search peak kept the peak's low score (a D2 subunit's 4th copy
                # lost with the asymmetric-unit search)
                if float(cc_) > p["cc_search"] and p is not places[0]:
                    p.update(R=np.asarray(R_, np.float64), T=np.asarray(T_, np.float64), cc_search=float(cc_),
                             source=source, xyz=pc, cen=cen)
                return p
        p = dict(R=np.asarray(R_, np.float64), T=np.asarray(T_, np.float64), cc_search=float(cc_), source=source,
                 xyz=pc, cen=cen, members=1)
        places.append(p)
        return p

    best = add(win["R"], win["T"], win["cc_search"], "given" if search == "given" else "search")
    best["cc"] = float(win["cc"])
    for cd in sorted([cd for cd in cands if cd["flipped"] == flipped], key=lambda d: -d["cc_search"]):
        add(cd["R"], cd["T"], cd["cc_search"], "given" if search == "given" else "search")
    if flipped in nulls:
        Rn, Tn, ccn = nulls[flipped]
        for k in np.argsort(-ccn):
            add(Rn[k], Tn[k], ccn[k], "random start")
    # the winning hand's symmetry: in the mirrored map the mirrored operators (equal for Cn / Dn about z)
    wops = [(D @ S @ D, D @ t) for S, t in sym_ops] if flipped else sym_ops
    if n_sym > 1 and search == "global":           # the best placement's symmetry mates (map centred on the axes)
        Rs = np.stack([S @ best["R"] for S, _ in wops[1:n_sym]])
        Ts = np.stack([S @ best["T"] + t for S, t in wops[1:n_sym]])
        Rr, Tr, ccr, _ = refine(L1w, Rs, Ts, steps=40, lr0=0.1 * res_g)
        for k in range(len(Rr)):
            add(Rr[k], Tr[k], ccr[k], "symmetry")
    for p in places:                                # related to the best by the map's symmetry
        p["sym_of_best"] = None
        for k, (S, t) in enumerate(wops):
            if k and chamfer(p["xyz"], best["xyz"] @ S.T + t) < thr:
                p["sym_of_best"] = k
                break

    # the noise the refined scores are judged against: refined random starts (the same level and refinement as the
    # placements) that did not end on a copy or one of the best one's symmetry mates - wrong placements. The grid's
    # per-rotation scores are another scale (unrefined LCC): a synthetic 400-residue model at 8 A read grid median 0.598
    # / sigma 0.044 while its refined wrong placements stood at 0.767 / 0.012, so a typical wrong placement read 3.8
    # sigma - a false copy
    null_draws = [nulls[flipped]] if flipped in nulls else []
    noise_cache = {}

    def noise_of(acc):
        """(median, sigma (MAD), count, source) of the refined random starts that did not end on a placement of acc or a
        symmetry mate of the best (those found a copy: no wrong placement); another 32 random starts while fewer than
        NULL_MIN are left (NULL_DRAWS batches in all), else the grid's per-rotation scores."""
        if not null_draws:
            return (None, None, 0, None)
        key_ = tuple(sorted(id(q) for q in acc))
        if key_ in noise_cache:
            return noise_cache[key_]
        taken = [q["xyz"] for q in acc] + [q["xyz"] for q in places if q.get("sym_of_best") is not None]
        while True:
            vals = []
            for Rn_, Tn_, ccn_ in null_draws:
                for k in range(len(ccn_)):
                    pk = placed(ca, Rn_[k], Tn_[k])
                    cen = pk.mean(0)
                    if not any(np.linalg.norm(cen - q.mean(0)) < 2 * thr and chamfer(pk, q) < thr for q in taken):
                        vals.append(float(ccn_[k]))
            if len(vals) >= NULL_MIN or len(null_draws) >= NULL_DRAWS:
                break
            null_draws.append(_null_scores(L1w, dists[flipped], seed=len(null_draws)))
        if len(vals) >= NULL_MIN:
            m_, s_ = _sigma(np.asarray(vals))
            out = (m_, s_, len(vals), "refined random starts (MAD)")
        else:
            m_, s_ = _sigma(dists[flipped]["score"])
            out = (m_, s_, len(vals), "per-rotation search scores (MAD; too few refined random starts off the copies)")
        noise_cache[key_] = out
        return out

    def select(med_s, sig_s):
        """Copies: the best placement, then the next ones in order of score that overlap none before them (L). copies
        = n: the first n. auto: the split of L into copies and the rest where the last copy stands most sigmas (of the
        noise) above the best of the rest - at least z_min, every copy at least COPY_CC_FRACTION of the best.
        Returns (copies, the score of the best placement that is not a copy, the split's z, L)."""
        L = [best]
        for p in sorted(places, key=lambda d: -d["cc_search"]):
            if p is not best and max(overlap(p["xyz"], q["xyz"]) for q in L) <= MAX_OVERLAP:
                L.append(p)
        sc = [p["cc_search"] for p in L]
        k_auto, z_auto = 1, None
        if sig_s:
            zs = []
            for k in range(1, len(L) + 1):
                if sc[k - 1] < COPY_CC_FRACTION * sc[0]:
                    break
                # against the next placement when it stands out of the noise itself (a copy-like placement not
                # taken), else against the noise's median: the next one is then one of the wrong placements (the
                # last split - a crowded map, every placement that overlaps none a copy - too). The gap to the best
                # wrong placement alone read 2.3 sigma for 3 subunits of INX-6 at 12 A (0.566 vs 0.448, the wrong
                # placements 0.347 +- 0.052): one copy instead of 8
                nxt = sc[k] if k < len(L) and sc[k] >= med_s + z_min * sig_s else med_s
                zs.append((sc[k - 1] - nxt) / sig_s)
            ok = [k for k in range(1, len(zs) + 1) if zs[k - 1] >= z_min]
            if ok:
                k_auto = max(ok, key=lambda k: zs[k - 1])
                z_auto = zs[k_auto - 1]
            elif zs:
                z_auto = zs[0]
        k = min(n_want, len(L)) if n_want else k_auto
        return L[:k], (sc[k] if len(L) > k else med_s), z_auto, L, k_auto

    def settle():
        """select() with the noise of the wrong placements. Random starts that end on copies are no wrong placements,
        and those of copies not found yet would make the noise (a C4 map: the refined starts on the other subunits
        read sigma 0.13): the copies are first chosen against the grid's noise, then again against the refined random
        starts that ended on none of the copies chosen so far, until they agree. Returns select()'s values and the
        noise."""
        grid = _sigma(dists[flipped]["score"]) if flipped in dists else (None, None)
        out = select(*grid)
        nz = (grid[0], grid[1], 0, "per-rotation search scores (MAD)") if grid[1] else (None, None, 0, None)
        seen = {id(q): q for q in out[0]}
        for _ in range(4):
            nz_ = noise_of(list(seen.values()))
            if nz_[1] is None:
                break
            nz = nz_
            new = select(nz[0], nz[1])
            same = [id(q) for q in new[0]] == [id(q) for q in out[0]]
            out = new
            if same:
                break
            seen.update({id(q): q for q in out[0]})
        return out + (nz,)

    rounds = 0
    if search == "given":
        accepted = ([best] + [p for p in places if p is not best])[:max(1, n_want)]
        ref, z_split, n_like, nz = None, None, len(accepted), (None, None, 0, None)
    else:
        accepted, ref, z_split, _, n_like, nz = settle()
        # more searches with the copies found taken out of the map: while copies are missing (n), or after copies were
        # found (auto: more may lie beyond the first candidates)
        while search == "global" and n_want != 1 and rounds < MAX_ROUNDS and (
                (n_want and len(accepted) < n_want) or (not n_want and len(accepted) > 1)):
            rounds += 1
            Vm = _masked(maps[flipped], apix, [placed(y[keep], p["R"], p["T"]) for p in accepted], MASK_A + 0.15 * res_g)
            g2 = global_search(Vm, apix, model, res_g, angular_step_deg,
                               None if reg is None else (flip_hand(reg) if flipped else reg), point_ops=pops[flipped],
                               cascade=casc, log=log)
            st2 = peaks(g2, ncand)
            Lm = Level(Vm, apix, model, y, res_g)
            R2, T2, _, _ = refine(Lm, np.stack([s[1] for s in st2]), np.stack([s[2] for s in st2]), steps=60)
            # scored in the whole map again (the masked map lowers the score of a copy next to one taken out)
            Rf, Tf, ccf, _ = refine(L1w, R2, T2, steps=30, lr0=0.05 * res_g)
            del Vm, Lm
            n0 = len(places)
            for k in range(len(Rf)):
                add(Rf[k], Tf[k], ccf[k], f"search {rounds + 1}")
            for p in places[n0:]:
                p["sym_of_best"] = None
            before = len(accepted)
            accepted, ref, z_split, _, n_like, nz = settle()
            if len(accepted) <= before:
                break
    # each placement's z: sigmas (of the wrong placements' spread) above the best placement that is not a copy
    nmed, nsig = ref, nz[1]
    for p in places:
        p["z"] = None if nmed is None or not nsig else (p["cc_search"] - nmed) / nsig
        p["overlap_best"] = overlap(p["xyz"], best["xyz"]) if p is not best else 1.0
        p["overlap"] = 0.0 if any(p is q for q in accepted) else max(overlap(p["xyz"], q["xyz"]) for q in accepted)
    timings["copies_s"] = round(time.perf_counter() - t4, 2)
    placements = accepted
    # all copies refined together at the map's resolution: each with the others' C-alphas kept CLASH_A away
    t5 = time.perf_counter()
    # refine_scale: one scale for every copy (the map's pixel size), the best placement's
    sc0 = float(win.get("scale", 1.0)) if refine_scale else 1.0
    cas = ca * sc0
    if len(placements) > 1:
        L3 = level3(flipped)
        R = np.stack([p["R"] for p in placements])
        T = np.stack([p["T"] for p in placements])
        # each later copy refined with the copies before it kept away: alone, a placement that only touched the first
        # copy's density slid onto it (a whole D2 tetramer in its D2 map, searched as C1: copy 2 ended on copy 1, same cc,
        # and RefineModel started from 3,224 clashes)
        for k in range(1, len(R)):
            prev = np.concatenate([placed(cas, R[j], T[j]) for j in range(k)])
            Rr, Tr, _, _ = refine(L3, R[k:k + 1], T[k:k + 1], steps=80, avoid=[prev], ca=ca, scale0=sc0)
            R[k], T[k] = Rr[0], Tr[0]
        for _ in range(2):
            pcs = [placed(cas, R[k], T[k]) for k in range(len(R))]
            avoid = [np.concatenate([pcs[j] for j in range(len(R)) if j != k]) for k in range(len(R))]
            R, T, ccs, _ = refine(L3, R, T, steps=40, lr0=0.05 * res, avoid=avoid, ca=ca, scale0=sc0)
        # the refined copies checked again: one that ended on an earlier copy (C-alphas shared above MAX_OVERLAP: the
        # avoid term is soft) or, with copies auto, lost its density (below COPY_CC_FRACTION of the first) is not a copy;
        # copies = n keeps a weak n-th copy that overlaps none (the user asked for n)
        kept = [0]
        for k in range(1, len(R)):
            pk = placed(ca, R[k], T[k])
            ov = max(overlap(pk, placed(ca, R[j], T[j])) for j in kept)
            if ov > MAX_OVERLAP or (not n_want and ccs[k] < COPY_CC_FRACTION * ccs[0]):
                log(f"[fit] copy {k + 1} dropped after the joint refinement: "
                    + (f"{100 * ov:.0f} % of its C-alphas on another copy" if ov > MAX_OVERLAP
                       else f"cc {ccs[k]:.3f} < {COPY_CC_FRACTION} x {ccs[0]:.3f}"))
                placements[k]["overlap"] = float(ov)
                continue
            kept.append(k)
        for k, p in enumerate(placements):
            p.update(R=R[k], T=T[k], cc=float(ccs[k]))
        placements = [placements[k] for k in kept]
        timings["copies_refine_s"] = round(time.perf_counter() - t5, 2)
    else:
        placements[0]["cc"] = float(win["cc"])
    for p in placements:
        p["scale"] = sc0
    # per-chain rigid bodies (the first copy)
    chain_moves = []
    yy = placed(y * sc0, placements[0]["R"], placements[0]["T"])                # A about the centre voxel
    if per_chain and len(placements) == 1:
        t3 = time.perf_counter()
        ch = np.asarray(model.chain).astype(str)
        cache_f = cache[flipped]
        for cid in list(dict.fromkeys(ch)):
            sel = ch == cid
            if (sel & keep).sum() < 50:
                continue
            from .modelval import subset as _subset
            sub = _subset(model, sel)                  # every field (a fixed list left altloc at full length)
            cc_ = yy[sel & keep].mean(0)
            Lc = Level(maps[flipped], apix, sub, yy[sel] - cc_, res, pixel_a=max(apix, min(res / 3.0, 1.5 * apix)),
                       cache=cache_f)
            before = float(Lc.score(torch.eye(3, device=dev)[None], torch.as_tensor(cc_[None], dtype=torch.float32,
                                                                                     device=dev))[0])
            Rc, Tc, ccc, _ = refine(Lc, np.eye(3)[None], cc_[None], steps=80, lr0=0.1 * res)
            yy[sel] = placed(yy[sel] - cc_, Rc[0], Tc[0])
            chain_moves.append(dict(chain=cid, atoms=int(sel.sum()), cc_before=round(before, 4),
                                    cc_after=round(float(ccc[0]), 4), rotation_deg=round(angle_between(np.eye(3), Rc[0]), 2),
                                    shift_a=round(float(np.linalg.norm(Tc[0] - cc_)), 2)))
        timings["per_chain_s"] = round(time.perf_counter() - t3, 2)
    R_all = np.asarray(placements[0]["R"]) * sc0
    d = centre_a + np.asarray(placements[0]["T"]) - R_all @ c
    # confidence: the gap between the best placement and the best one that is not one of its copies (taken, or a
    # symmetry mate), in sigmas of the noise
    conf = dict(level="", separation_sigma=None, z_best=None)
    order = [best] + sorted([p for p in places if p is not best], key=lambda d: -d["cc_search"])
    if search == "global":
        med, sig = _sigma(dists[flipped]["score"])
        rivals = [p for p in order[1:] if not any(p is q for q in placements) and p["sym_of_best"] is None]
        s1 = best["cc_search"]
        s2 = rivals[0]["cc_search"] if rivals else None
        sgm = nsig or sig
        sep = None if s2 is None else (s1 - s2) / sgm
        # z_best: the best grid score against the grid's own spread (both unrefined); the separation and every refined
        # score against the refined wrong placements
        # (the best grid score of the peaks that refined into the best placement: the placement stands for whichever
        # of them refined best, by 1e-4, and that one's own grid score can be a third of the best)
        lccs = [float(m_["lcc"]) for m_ in finals[0]["members"] if m_.get("lcc") is not None]
        z = (max(lccs) - med) / sig if lccs else (s1 - med) / sig
        conf.update(level="unique" if sep is None or sep >= 3 else "probable" if sep >= 1.5 else "ambiguous",
                    separation_sigma=None if sep is None else round(sep, 2), z_best=round(z, 2), sigma=round(sgm, 5),
                    median=None if nz[0] is None else round(nz[0], 4), grid_median=round(med, 4),
                    grid_sigma=round(sig, 5), best_search=round(s1, 4),
                    second_search=None if s2 is None else round(s2, 4), copies_like=n_like,
                    noise=nz[3] or "per-rotation search scores (MAD)", noise_placements=nz[2])
    # the solutions list: distinct placements, the best first, what became of each
    for k, p in enumerate(order):
        p["sol"] = k
    n_show = max(12, max(p["sol"] for p in placements) + 4)
    n_mates = sum(p["sym_of_best"] is not None for p in places)
    out_sols = []
    for p in order[:n_show]:
        cp = next((j for j, q in enumerate(placements) if q is p), None)
        status = ("best" if p is best else "copy") if cp is not None else (
            "symmetry mate of the best" if p["sym_of_best"] is not None else
            "overlaps a copy" if p["overlap"] > MAX_OVERLAP else
            "below the threshold" if not n_want and p["z"] is not None else "")
        out_sols.append(dict(cc_search=round(p["cc_search"], 4), cc=round(p["cc"], 4) if "cc" in p else None,
                             z=None if p["z"] is None else round(p["z"], 2), flipped=flipped,
                             copy=None if cp is None else cp + 1, symmetry_of_best=p["sym_of_best"],
                             overlap_best=round(p["overlap_best"], 3), overlap=round(p["overlap"], 3), status=status,
                             source=p["source"], members=p["members"], symmetry_copies=n_mates if p is best else 0,
                             R=np.round(p["R"], 6).tolist(), T=np.round(p["T"], 3).tolist(),
                             rotation=np.round(p["R"], 6).tolist(), centroid_a=np.round(p["T"] + centre_a, 2).tolist()))
    # copies: the assembled model, chains renamed A, B, ... (a copy of a several-chain model: its chains in turn)
    cps = []
    parts = []
    names = _chain_names(model, len(placements))
    for k, p in enumerate(placements):
        yk = yy if k == 0 else placed(y * sc0, p["R"], p["T"])
        mk = replace(model, xyz=yk + centre_a, chain=names[k], **_renamed_records(model, names[k]))
        parts.append(mk)
        Rk = np.asarray(p["R"]) * sc0                  # x_map = Rk x + d: the scale in the matrix, as transform.json
        own = list(dict.fromkeys(np.asarray(model.chain).astype(str).tolist()))
        new = list(dict.fromkeys(names[k].tolist()))
        cps.append(dict(copy=k + 1, chains=new, from_chains=dict(zip(new, own)) if len(new) == len(own) else None,
                        cc=round(float(p.get("cc", float("nan"))), 4), cc_search=round(float(p["cc_search"]), 4),
                        z=None if p.get("z") is None else round(float(p["z"]), 2), source=p.get("source", "search"),
                        solution=None if p.get("sol") is None else int(p["sol"]) + 1,
                        R=np.round(Rk, 6).tolist(), d=np.round(centre_a + np.asarray(p["T"]) - Rk @ c, 4).tolist(),
                        T=np.round(np.asarray(p["T"]), 3).tolist(), model=mk))
    for k in range(len(cps)):                       # clashes with the other copies after the joint refinement
        me = placed(cas, placements[k]["R"], placements[k]["T"])
        others = [placed(cas, placements[j]["R"], placements[j]["T"]) for j in range(len(cps)) if j != k]
        cps[k]["overlap"] = round(max([overlap(me, o) for o in others] or [0.0]), 3)
    # copies that fit distinctly less well than the first: named, never dropped (the density of a related chain - a
    # complex of homologous subunits - takes the model well above the noise, and the split of copies from the rest
    # is then taken after them); the confidence of such a fit is not "unique"
    weak = weaker_copies(cps, conf.get("sigma"))
    if weak:
        conf["copies_weaker"] = weak
        if conf.get("level") == "unique":
            conf["level"] = "probable"
        w = (f"cop{'ies' if len(weak) > 1 else 'y'} {', '.join(str(k) for k in weak)} fit{'' if len(weak) > 1 else 's'} "
             f"distinctly less well than copy 1 (cc {', '.join('%.2f' % cps[k - 1]['cc'] for k in weak)} against "
             f"{cps[0]['cc']:.2f}): the density there may be a related but different chain - check "
             f"{'them' if len(weak) > 1 else 'it'}, or give copies = {weak[0] - 1}")
        fit_warnings.append(w)
        log(f"[fit] {w}")
    fitted = parts[0] if len(parts) == 1 else _concat(parts)
    total = round(time.perf_counter() - t0, 2)
    log(f"[fit] best: cc {win['cc']:.4f} at {res:.2f} A{' in the MIRRORED map' if flipped else ''}"
        + (f" (other hand {other['cc']:.4f})" if other else "")
        + (f"; confidence {conf['level']} (separation {conf['separation_sigma']} sigma, z {conf['z_best']})"
           if conf["level"] else "")
        + (f"; {len(cps)} copies (cc " + ", ".join("%.3f" % x["cc"] for x in cps) + ")" if len(cps) > 1 else "")
        + f" ({total} s)")
    return dict(model=fitted, R=R_all, d=d, cc=win["cc"], cc_other_hand=None if other is None else other["cc"],
                hand_flipped=flipped, scale=sc0, solutions=out_sols, confidence=conf,
                chains=chain_moves, timings=dict(timings, total_s=total), res_a=res, search_res_a=res_g,
                search=dists.get(flipped), search_other=dists.get(not flipped), centroid=c, copies=cps,
                copies_auto=len(cps) if auto else None, symmetry_check=sym_check, warnings=fit_warnings,
                search_rounds=rounds + (1 if search == "global" else 0),
                null=None if nz[1] is None else dict(median=nz[0], sigma=nz[1], placements=nz[2], source=nz[3],
                                                      reference=nmed))


def _chain_names(model, k: int) -> list:
    """Chain ids for k copies of model: its own for one copy; else A, B, ... in turn over every chain of every copy
    (then a..z, 0..9, then two letters)."""
    ch = np.asarray(model.chain).astype(str)
    if k <= 1:
        return [ch]
    import itertools
    import string
    one = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)
    pool = itertools.chain(one, ("".join(p) for p in itertools.product(string.ascii_uppercase, repeat=2)))
    own = list(dict.fromkeys(ch))
    out = []
    for _ in range(k):
        mp = {c_: next(pool) for c_ in own}
        out.append(np.array([mp[c_] for c_ in ch]))
    return out


def _renamed_records(model, chain) -> dict:
    """{ss, links} of the model with its chains renamed to `chain` (per atom): the disulfide pairs ("chain:number")
    and the user's links ("chain:number:atom") follow their residues - kept under the input's ids, a copy's records
    named chains it no longer had and were left out of fitted.cif (or named another copy's residues). A record with
    an end on a residue the model does not hold (a chain left out by `chains`) is dropped: renamed, it would join
    two of the copy's own residues."""
    ren = {}
    for a, b in zip(np.asarray(model.chain).astype(str), np.asarray(chain).astype(str)):
        ren.setdefault(a.strip(), b.strip())
    held = {f"{c.strip()}:{r.strip()}" for c, r in zip(np.asarray(model.chain).astype(str),
                                                       np.asarray(model.resseq).astype(str))}
    res_of = lambda k: ":".join(str(k).split(":")[:2])                      # noqa: E731
    key = lambda k: f"{ren[str(k).split(':', 1)[0]]}:{str(k).split(':', 1)[1]}"   # noqa: E731
    ss = [tuple(key(x) for x in pr) for pr in model.ss if all(res_of(x) in held for x in pr)] \
        if model.ss else model.ss
    links = [[key(lk[0]), key(lk[1]), *lk[2:]] for lk in model.links
             if res_of(lk[0]) in held and res_of(lk[1]) in held] if getattr(model, "links", None) else None
    return dict(ss=ss, links=links)


def _concat(parts: list):
    """One Model of several: the per-atom arrays joined; the model-level lists (Model.ss, disulfide residue-key
    pairs) joined in order without repeats, None when no part has one."""
    from dataclasses import fields, replace
    f0 = parts[0]
    out = {}
    for f in fields(f0):
        vals = [getattr(p, f.name) for p in parts]
        if all(isinstance(v, np.ndarray) for v in vals):
            out[f.name] = np.concatenate(vals)
        elif all(v is None or isinstance(v, (list, tuple)) for v in vals):
            got = [tuple(x) for v in vals if v for x in v]
            out[f.name] = list(dict.fromkeys(got)) if any(v is not None for v in vals) else None
        else:
            raise TypeError(f"_concat: field {f.name} of mixed kinds")
    return replace(f0, **out)


# --------------------------------------------------------------------------------------------- the job
@dataclass
class FitModelSettings:
    model: str = ""                 # the atomic model: a PDB id (e.g. 6CVM; downloaded from the RCSB / PDBe) or a .pdb /
                                    # .cif file (absolute, or relative to the project)
    assembly: str = ""              # PDB id: a biological assembly (1, 2, ...) instead of the deposited model
    chains: str = ""                # fit only these chains (e.g. "A, B"); empty: the whole model
    drop_chains: str = ""           # leave these chains of the model out (e.g. "B, C": partners the map does not hold);
                                    # auto: dock the whole model, measure each placed chain (chainsupport.py: CC, atom
                                    # inclusion, Q), then dock again without the chains absent in every copy. The job
                                    # always reports the per-chain numbers and the suggestion (summary chain_support)
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    map_path: str = ""              # an .mrc file instead of the map input (absolute, or relative to the project)
    resolution_a: float = 0.0       # the map's resolution: the final fit and the report use it; 0: the map job's. A
                                    # map without one: the fit assumes 4 A (fit_resolution_a) and the report grades
                                    # nothing on it (the half maps' FSC when there are half maps, else "not graded")
    search: str = "global"          # global: every orientation and position; local: the model is already about in place
                                    # (in the map's frame), refine it only
    copies: str = "auto"            # copies of the model to place: auto (every distinct placement far above the noise
                                    # that does not overlap the ones taken: a subunit of an oligomer n times), or a
                                    # number; the copies are refined together without clashes, chains renamed A, B, ...
    from_fit: int = 0               # place these solutions of an earlier Fit model job instead of searching (same model)
    solutions: str = ""             # ... their numbers in its solutions list, e.g. "1, 3, 4"
    search_res_a: float = 0.0       # resolution of the global search; 0: 8 A, or the map's resolution when coarser
    angular_step_deg: float = 0.0   # rotation step of the global search; 0: from the model's size (6 - 15 deg)
    cascade: str = "auto"           # global search coarse to fine: every rotation of a 2x coarser grid at 2x the search
                                    # resolution first, then only the rotations near the best of those at the search's
                                    # own step and resolution (every rotation when those would cover half of them).
                                    # auto: for a large model (a big domain or more at an 8 A search), where it is
                                    # several times faster;
                                    # on: always; off: every rotation of the full grid
    check_hand: bool = True         # also search the mirrored map: says which hand the map has
    sym: str = "auto"               # the map's point group, so that symmetry-related placements count as one solution;
                                    # auto: the map job's symmetry
    region: str = ""                # place the model inside this mask only (a Create mask job or .mrc): one subunit of a
                                    # larger map
    per_chain: bool = False         # after the whole model, each chain refined as a rigid body of its own
    refine_scale: bool = False      # also refine the model's scale: a map pixel size off by a few percent (reported)
    candidates: int = 0             # search peaks refined per hand; 0: 16 for one copy, more for several
    validate: bool = True           # the full model-vs-map report of the fitted model (FSC, CCs, Q-scores, geometry)
    q_scores: bool = True           # report: Q-scores per atom and residue
    morph: str = "off"              # after docking, change the model's shape to fit the map: "refine" = RefineModel's morph
                                    # (rigid bodies - the model's structural domains, then its chains - with a translation
                                    # search, then a smooth shift field, at the morph resolution) followed by its full
                                    # refinement (blur levels, weight trials, rotamers, B factors); "morph" = the morph with
                                    # its geometry relaxed, no refinement (quick, at the morph resolution); "off": rigid
                                    # only. fitted.cif is then the result, fitted_rigid.cif the docked model
    morph_resolution_a: float = 0.0 # the morph's resolution (A); 0: max(8, 2 x the map's resolution)
    morph_domains: str = "auto"     # the morph's rigid bodies: auto (structural domains across chains, then each chain
                                    # and the domains of large chains), chains, domains, none (the shift field only)
    morph_half: str = "auto"        # the map the morph (and refinement) fits: auto = half map 1 when the map job has half
                                    # maps (the other half then measures overfitting: CC_mask / Q / FSC work vs free), else
                                    # the full map; 1 or 2: that half; full: the full map (not cross-validated)
    morph_final_full: bool = True   # after the cross-validated morph, morph (and refine) the docked model again against the
                                    # full map and write that (the work / free numbers stay those of the half fit, a test
                                    # of the procedure: that fit is written as fitted_halfN.cif; the written model
                                    # itself is not cross-validated - its report says work_free_test "not tested"). On by
                                    # default: a half map has half the signal, so the half fit is
                                    # less accurate (synthetic hinge, mean angle error full -> half 1: 0.07 -> 0.10 ...
                                    # 1.13 -> 1.81 deg; 6CVM / EMD-7770 refine 0.195 -> 0.201 A); the half fit stays as the
                                    # over-fitting check
    truncate: str = "off"           # after the fit (and morph): off; cb: side chains removed past CB; ca: a CA trace
                                    # (sidechains.truncate; fitted_untruncated.cif keeps the whole model)
    truncate_res_a: float = 0.0     # truncate only residues whose local resolution is coarser than this (A; the map job's
                                    # local-resolution map); 0: every residue


def fit_model_job(project: Project, map_in, s: FitModelSettings, label: str = "") -> Job:
    from .modelval import is_pdb_id
    if not s.model:
        raise ValueError("Fit model into map: give the model (a PDB id such as 6CVM, or a .pdb / .cif file)")
    if s.search not in ("global", "local"):
        raise ValueError(f"search {s.search!r}: global or local")
    cascade_mode(s.cascade)
    parse_copies(s.copies)
    morph_mode(s.morph)
    from .modelrefine import check_truncate
    check_truncate(s.truncate, s.truncate_res_a, False, "Fit model into map")
    if s.from_fit and not str(s.solutions).strip():
        raise ValueError("Fit model into map: from_fit needs the solutions to place (e.g. 1, 3, 4)")
    ins, params = [], dict(params_of(s))
    if map_in in (None, "", 0):
        if not s.map_path:
            raise ValueError("Fit model into map: give a map input or map_path")
    else:
        from .jobinputs import need
        mj = need(project, map_in, who="FitModel")
        ins.append(mj)
        params["map"] = mj.id
    from .jobs import mask_jobs
    ins += [j for j in mask_jobs(project, s.region) if j.id not in [x.id for x in ins]]
    if s.from_fit:
        ins.append(project.job(int(s.from_fit)))
    m = s.model.strip()
    tag = (m.upper() if is_pdb_id(m) else os.path.splitext(os.path.basename(m))[0]) + (f"_asm{s.assembly}" if s.assembly else "")
    return project.new_job("FitModel", params, ins, label or (tag + (f"_in{params['map']:03d}" if "map" in params else "")))


def _np(v):
    return v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)


WEAK_COPY_FRACTION, WEAK_COPY_SIGMA = 0.9, 2.0     # a copy under this share of the first copy's score and this many
                                                   # sigmas of the noise below it: distinctly weaker


def weaker_copies(cps: list, sigma) -> list:
    """The numbers (1-based) of the copies that fit distinctly less well than the first: the search score under
    WEAK_COPY_FRACTION of copy 1's and, when the noise's sigma is known, at least WEAK_COPY_SIGMA sigmas below it.
    Copies of one molecule in one map score alike (two per cent apart in the cases measured); a chain placed on the
    density of a related chain scores 15 - 25 % lower."""
    if len(cps) < 2:
        return []
    s1 = float(cps[0]["cc_search"])
    out = []
    for cp in cps[1:]:
        sk = float(cp["cc_search"])
        if sk < WEAK_COPY_FRACTION * s1 and (not sigma or s1 - sk >= WEAK_COPY_SIGMA * float(sigma)):
            out.append(int(cp["copy"]))
    return out


def copies_warning(conf: dict, placed: int, copies_setting) -> str | None:
    """The warning for one placement when several non-overlapping ones fit about as well (conf: the search's
    confidence, copies_like). With copies auto the job already looked for them and kept one: the advice is then to give
    the number (the earlier text sent the user to the setting already in use)."""
    like = conf.get("copies_like") or 1
    if placed != 1 or like <= 1:
        return None
    if parse_copies(copies_setting) == "auto":
        return (f"{like} placements that do not overlap fit about as well as the best, but copies auto kept one: the model "
                f"may be one subunit of an oligomer whose other copies scored under the acceptance test - give copies = "
                f"{like} (or tick them in the solutions) and check them")
    return (f"{like} placements that do not overlap fit about as well as the best: the model is probably one subunit of an "
            f"oligomer - Copies = auto places them all (or tick them in the solutions)")


def parse_copies(v):
    """The copies setting: "auto" or a number >= 1."""
    t = str(v if v is not None else "auto").strip().lower()
    if t in ("", "auto", "0"):
        return "auto"
    try:
        k = int(float(t))
    except ValueError:
        raise ValueError(f"copies {v!r}: auto or a number") from None
    if k < 1:
        raise ValueError(f"copies {v!r}: auto or a number >= 1")
    return k


def chosen_solutions(project: Project, s) -> list:
    """The placements of an earlier fit chosen by number (from_fit, solutions): [{R, T, flipped, number}]."""
    j = project.job(int(s.from_fit))
    f = j.find("solutions.json")
    if not f:
        raise ValueError(f"job {j.name} has no solutions.json (a finished Fit model job)")
    with open(f, encoding="utf-8") as fh:
        d = json.load(fh)
    sols = d.get("solutions") or []
    want = [int(x) for x in str(s.solutions).replace(",", " ").split() if x.strip()]
    out = []
    for k in want:
        if not 1 <= k <= len(sols) or "R" not in sols[k - 1]:
            raise ValueError(f"solution {k} is not in {j.name} (it has {len(sols)})")
        x = sols[k - 1]
        out.append(dict(R=np.asarray(x["R"]), T=np.asarray(x["T"]), flipped=bool(x.get("flipped")), number=k))
    m0 = d.get("model") or {}
    if m0 and (m0.get("model"), m0.get("assembly", ""), m0.get("chains", ""), m0.get("drop_chains", "")) != (
            s.model, s.assembly, s.chains, m0.get("drop_chains", "") if "drop_chains" not in m0 else s.drop_chains):
        raise ValueError(f"the solutions of {j.name} are of {m0.get('model')} (chains {m0.get('chains') or 'all'}): use "
                         f"the same model")
    return out


def _trace_ca(model, R, T, centroid, centre_a, origin, apix) -> list:
    """C-alphas (or P) of the model placed by (R, T) as map-file voxel coordinates (x, y, z flattened); a chain break
    or a gap > 4.6 A as a NaN triple (the page draws a polyline per piece)."""
    nm = np.asarray(model.name).astype(str)
    sel = (nm == "CA") | (nm == "P")
    if not sel.any():
        return []
    p = (np.asarray(model.xyz)[sel] - centroid) @ np.asarray(R).T + np.asarray(T) + centre_a
    v = (p - np.asarray(origin)) / apix
    ch = np.asarray(model.chain).astype(str)[sel]
    out = []
    for i in range(len(v)):
        if i and (ch[i] != ch[i - 1] or np.linalg.norm(p[i] - p[i - 1]) > (8.0 if nm[sel][i] == "P" else 4.6)):
            out += [None, None, None]
        out += [round(float(x), 2) for x in v[i]]
    return out


def _target(project: Project, job: Job, s: FitModelSettings) -> dict:
    """The map to fit into: arrays, pixel size, origin (A), half maps, symmetry, resolution, local resolution."""
    from .importmap import _cube, _header
    from .modelval import _origin, map_extras
    if s.map_path:
        p = project.abs(s.map_path)
        v, ap, o = _header(p)
        v, o, padded = _cube(v, o, ap)
        return dict(map=v, apix=ap, origin=np.asarray(o, float), half1=None, half2=None, sym=None, res=None,
                    source=p, localres=None, contour=None, padded=padded, name=os.path.basename(p), helical=None,
                    helical_sym=None)
    from .voltools import _read, job_maps
    jm = job_maps(project, job.params["map"], s.cls)
    ex = map_extras(project, job.params["map"], s.cls)
    lr = None
    if ex["localres"]:
        lv, la = _read(ex["localres"])
        lr = lv if lv.shape == jm["map"].shape and abs(la - jm["apix"]) < 1e-3 * jm["apix"] else None
    from .jobinputs import parse_ref
    mj = project.job(parse_ref(job.params["map"])[0])
    ms = project.summary_of(mj) if mj.status == "finished" else {}
    from .helparams import class_value, summary_record      # (a HeteroRefine class: that class's rise and twist)
    hel = summary_record(ms, jm["cls"])
    rise = hel.get("rise_a") or class_value(mj.params, "helical_rise_a", jm["cls"]) or (ms.get("rise_a") if mj.type in ("HelicalSearch", "HelicalSymmetry") else 0)
    twist = hel.get("twist_deg") or class_value(mj.params, "helical_twist_deg", jm["cls"]) or (ms.get("twist_deg") if mj.type in ("HelicalSearch", "HelicalSymmetry") else 0)
    from .voltools import cube_origin
    # a helical refinement keeps sym C1: the point group about its axis is its helical_sym (the summary's helical.sym)
    hsym = str(hel.get("sym") or (mj.params or {}).get("helical_sym") or ms.get("helical_sym") or "").strip().upper()
    return dict(map=jm["map"], apix=jm["apix"], origin=cube_origin(jm["source"], jm["apix"], jm["map"].shape[0]),
                half1=jm["half1"], half2=jm["half2"], sym=jm["sym"], res=jm["resolution_a"] or ex["resolution_a"],
                source=jm["source"], localres=lr, contour=ex["contour"], padded=False, name=jm["name"],
                helical=(float(rise), float(twist)) if rise and float(rise) > 0 else None,
                helical_sym=hsym if rise and float(rise) > 0 and hsym not in ("", "C1") else None)


# the map the fitted model sits in (its box and frame; mirrored when the model fits the mirrored map, padded when the
# map was padded to a cube): always written, a hard link to the input's map file when unchanged, so it is one download
# beside fitted.cif. Older jobs wrote map_hand_flipped.mrc / map_target.mrc only when changed.
FITTED_INTO = "map_fitted_into.mrc"
OLD_FITTED_INTO = ("map_hand_flipped.mrc", "map_target.mrc")


def fitted_into_file(job, own_only: bool = False) -> str | None:
    """The map a FitModel job's model sits in: its map_fitted_into.mrc, an older job's map_hand_flipped.mrc /
    map_target.mrc, else (own_only False) the input map file its summary names (the map was used as it is)."""
    for n in (FITTED_INTO,) + OLD_FITTED_INTO:
        p = job.find(n)
        if p:
            return p
    if own_only:
        return None
    try:
        with open(os.path.join(job.path, "summary.json"), encoding="utf-8") as f:
            m = json.load(f).get("map")
    except (OSError, ValueError):
        return None
    if not m:
        return None
    p = pathmap.join(job.root, m)
    return p if os.path.isfile(p) else None


def _link_or_copy(src: str, dst: str):
    """dst = src's content: a hard link (no space) where the file system allows, else a copy."""
    import shutil
    tmp = f"{dst}.tmp{os.getpid()}"
    try:
        if os.path.lexists(tmp):
            os.remove(tmp)
        os.link(os.path.realpath(src), tmp)
    except OSError:
        shutil.copyfile(src, tmp)
    pathmap.replace(tmp, dst)


def fitted_names(project, path: str, model, fitted) -> dict:
    """What each chain of the fitted model is (the input's entity names, followed back to its source entry when its file
    does not say): copies renamed A, B, ... take the names of the chains they copy (fitted atom j is input atom
    j mod n)."""
    from . import modelval as mv
    try:
        src = mv.source_entity_names(project, path, model.chain)
        if not any(src.values()) or len(model) == 0 or len(fitted) % len(model):
            return {}
        out = {}
        mc = np.asarray(model.chain).astype(str)
        for j, c in enumerate(np.asarray(fitted.chain).astype(str)):
            out.setdefault(c, src.get(mc[j % len(mc)], ""))
        return out
    except Exception:                                   # noqa: BLE001 - names are a convenience
        return {}


@logged
def run_fit_model(project: Project, job, log=print) -> dict:
    from . import modelval as mv
    from .maputil import write_mrc
    from .voltools import flip_hand
    job = project.job(job)
    s = settings_of(job, FitModelSettings)
    t0 = time.time()
    path = mv.model_source(project, s.model, s.assembly, log=log)
    model, plddt_b = mv.plddt_as_b(path, mv.read_model(path))    # a prediction's pLDDT column -> B, as RefineModel:
    if plddt_b:                                                   # its model maps (CC_mask) and fitted.cif's B
        log(f"[fit] {os.path.basename(path)} is a predicted model ({plddt_b['source']}): pLDDT (mean "
            f"{plddt_b['plddt_mean']}) read as B (mean {plddt_b['b_mean']} A^2)")
    from . import chainsupport as cs
    drop_auto = str(s.drop_chains or "").strip().lower() == "auto"
    model = cs.split(model, s.chains, "" if drop_auto else s.drop_chains)
    if drop_auto and s.from_fit:
        raise ValueError("drop_chains auto docks again without the absent chains: not with solutions of another fit "
                         "(from_fit); name the chains to drop instead")
    tg = _target(project, job, s)
    apix, n = tg["apix"], tg["map"].shape[0]
    res = s.resolution_a or tg["res"] or 0.0
    sym = (tg["sym"] or "C1") if str(s.sym).lower() == "auto" else (s.sym or "C1")
    if str(s.sym).lower() == "auto" and str(sym).upper() == "C1" and tg.get("helical") and tg.get("helical_sym"):
        sym = str(tg["helical_sym"]).upper()        # (a helical refinement's sym stays C1: its point group about the
    region = None                                   # axis is its helical_sym, as RefineModel's symmetry map reads it)
    if s.region:
        from .jobs import load_mask
        region = load_mask(project, s.region, n, apix, like=tg.get("source") or job.params.get("map"))
    log(f"[fit] {os.path.basename(path)}: {len(model):,} atoms in {len(np.unique(model.chain.astype(str)))} chain(s) "
        f"into {tg['name']} ({n} px at {apix:.4f} A/px, {sym}"
        + (f", helical {tg['helical'][0]:.4f} A / {tg['helical'][1]:.4f} deg" if tg["helical"] and str(s.sym).lower() == "auto" else "")
        + f", resolution {res or 'unknown'} A)")
    if str(s.truncate or "off").lower() != "off" and s.truncate_res_a and tg["localres"] is None:
        raise ValueError(f"truncate_res_a {s.truncate_res_a:g}: the map job has no local-resolution map; truncate every "
                         "residue with truncate_res_a 0")
    copies = parse_copies(s.copies)
    starts = chosen_solutions(project, s) if s.from_fit else None
    if starts:
        copies = len(starts)
        log(f"[fit] placing solutions {', '.join(str(x['number']) for x in starts)} of job {int(s.from_fit):03d}")
    def dock(mdl):
        return fit_model(mdl, tg["map"], apix, res, tg["origin"], s.search, s.search_res_a, s.angular_step_deg,
                         s.check_hand, sym, region, s.per_chain, s.refine_scale, s.candidates,
                         helical=tg["helical"] if str(s.sym).lower() == "auto" else None, copies=copies, starts=starts,
                         cascade=s.cascade, log=log)

    def support(rr):                               # each placed chain against the map it sits in (before any morph)
        try:
            vv = _np(flip_hand(tg["map"])) if rr["hand_flipped"] else _np(tg["map"])
            S_ = cs.for_placed(rr["model"], rr.get("copies"), vv, apix, tg["origin"], res or rr["res_a"],
                               contour=tg["contour"] or None, log=log)
            log("[fit] " + cs.text(S_).replace("\n", "\n[fit] "))
            return S_
        except Exception as e:                     # noqa: BLE001 - the numbers never stop a fit
            log(f"[fit] chain support not measured: {type(e).__name__}: {e}")
            return None
    r = dock(model)
    chain_sup, dropped_auto = support(r), None
    if drop_auto:
        drop = cs.resolve_drop("auto", chain_sup)
        if drop:
            first = cs.summary(chain_sup)
            log(f"[fit] drop_chains auto: {', '.join(drop)} absent in every copy (cc {r['cc']:.4f} with them): docking "
                f"again without them")
            cc_with = round(float(r["cc"]), 4)
            model = cs.split(model, "", drop)
            r = dock(model)
            chain_sup = support(r)
            dropped_auto = dict(dropped=drop, cc_with_them=cc_with, cc_without=round(float(r["cc"]), 4), before=first)
        else:
            dropped_auto = dict(dropped=[], note="every chain has density in at least one copy: nothing dropped")
    fitted = r["model"]
    names = fitted_names(project, path, model, fitted)
    warnings = list(r.get("warnings") or [])        # (the search's own: a point group the map does not hold)
    vol, src, h1, h2, lr = tg["map"], tg["source"], tg["half1"], tg["half2"], tg["localres"]
    flipped_vol = _np(flip_hand(vol)) if r["hand_flipped"] else None
    morph_summary = None
    mode = morph_mode(s.morph)
    work_half = 0                                   # the half map the written model was fitted against alone
    if mode != "off":
        mv.write_cif(job.out("fitted_rigid.cif"), fitted, name=job.name + "_rigid", names=names)
        mv.write_pdb(job.out("fitted_rigid.pdb"), fitted)
        v_fit = flipped_vol if flipped_vol is not None else _np(vol)
        halves = [None if x is None else (_np(flip_hand(x)) if r["hand_flipped"] else _np(x)) for x in (h1, h2)]
        wh = morph_work_half(s.morph_half, halves[0] is not None and halves[1] is not None)
        rigid_model = fitted
        if wh:
            work, free = (halves[0], halves[1]) if wh == 1 else (halves[1], halves[0])
            fitted, morph_summary, mw = morph_into_map(rigid_model, work, apix, tg["origin"], res or r["res_a"], s,
                                                       log=log, free=free, work_half=wh, full=v_fit)
            work_half = wh
            morph_summary["cross_validation"].update(written_model=True, of="the written model (fitted.cif)")
            if s.morph_final_full:
                # the half fit is a test of the procedure (same settings, one half's data: Brown et al. 2015's half-map
                # refinement); the written model is fitted to the full map, so neither half is free for IT - its own
                # report says work_free_test "not tested" (work_half 0). The test fit is written beside it.
                tf = f"fitted_half{wh}"
                mv.write_cif(job.out(tf + ".cif"), fitted, name=job.name + f"_half{wh}", names=names)
                mv.write_pdb(job.out(tf + ".pdb"), fitted)
                log(f"[fit] the docked model morphed again against the full map (morph_final_full); the work / free "
                    f"numbers are those of the test fit to half map {wh} ({tf}.cif), not of the written model")
                fitted, ms_full, mw2 = morph_into_map(rigid_model, v_fit, apix, tg["origin"], res or r["res_a"], s,
                                                      log=log)
                ms_full["cross_validation"] = dict(
                    morph_summary["cross_validation"], written_model=False,
                    of=f"a test fit with the same settings to half map {wh} alone ({tf}.cif), not the written model",
                    note=f"a test of the procedure: measured on the fit to half map {wh} ({tf}.cif); the written model "
                         f"(fitted.cif) was then fitted to the full map, so it is not cross-validated itself")
                morph_summary, mw = ms_full, mw + mw2
                work_half = 0
        else:
            fitted, morph_summary, mw = morph_into_map(rigid_model, v_fit, apix, tg["origin"], res or r["res_a"], s,
                                                       log=log)
            morph_summary["cross_validation"] = dict(
                tested=False, note="not cross-validated: " + ("morph_half full" if str(s.morph_half).strip().lower()
                                                              == "full" else "the map job has no half maps"))
        warnings += mw
    trunc = None
    if str(s.truncate or "off").lower() != "off":
        from . import sidechains as sc
        mv.write_cif(job.out("fitted_untruncated.cif"), fitted, name=job.name + "_untruncated", names=names)
        lr_t = lr if lr is None or not r["hand_flipped"] else _np(flip_hand(lr))
        fitted, trunc = sc.apply_truncation(fitted, s.truncate, lr_t, apix, tg["origin"], s.truncate_res_a, log=log)
    mv.write_cif(job.out("fitted.cif"), fitted, name=job.name, names=names)
    mv.write_pdb(job.out("fitted.pdb"), fitted, log=log)
    if r["hand_flipped"]:
        if r["cc_other_hand"] is not None:
            warnings.append(f"the model fits the MIRRORED map (cc {r['cc']:.3f} vs {r['cc_other_hand']:.3f} in the map "
                            f"as it is): the map is the mirror image of the model's hand - flip the map (Map tools, "
                            f"flip hand) so that both have the same hand. The fitted model is placed in the mirrored "
                            f"map ({FITTED_INTO})")
        else:                               # (a mirrored solution reused from an earlier fit: the hand is not tested)
            warnings.append(f"the placement reused from an earlier fit is in the MIRRORED map (cc {r['cc']:.3f}); the "
                            f"map as it is was not scored here, so this job says nothing about the map's hand. The "
                            f"fitted model is placed in the mirrored map ({FITTED_INTO})")
        vol = flipped_vol
        h1, h2, lr = (None if x is None else _np(flip_hand(x)) for x in (h1, h2, lr))
        src = job.out(FITTED_INTO)
        _write_with_origin(src, vol, apix, tg["origin"])
    elif tg["padded"]:
        src = job.out(FITTED_INTO)
        _write_with_origin(src, vol, apix, tg["origin"])
    else:                                           # the input map as it is: the same file, beside the model
        try:
            _link_or_copy(src, job.out(FITTED_INTO))
        except OSError as e:
            log(f"[fit] could not put the map beside the model ({e}): it is {src}")
    hand_z = None
    if r["cc_other_hand"] is not None:
        # the hands' difference against the refined wrong placements' spread (0.03 in cc without it: a local search)
        sg = (r.get("null") or {}).get("sigma")
        hand_z = (r["cc"] - r["cc_other_hand"]) / sg if sg else None
        if (hand_z < Z_HAND) if hand_z is not None else abs(r["cc"] - r["cc_other_hand"]) < 0.03:
            warnings.append(f"the two hands fit about equally (cc {r['cc']:.3f} vs {r['cc_other_hand']:.3f}"
                            + (f", {hand_z:.1f} sigma of the wrong placements' spread" if hand_z is not None else "")
                            + "): the hand is not decided at this resolution")
    conf = r["confidence"]
    cps = r.get("copies") or []
    w_copies = copies_warning(conf, len(cps), s.copies)
    if w_copies:
        warnings.append(w_copies)
    elif conf.get("level") == "ambiguous":
        warnings.append(f"another placement scores nearly as well (separation {conf['separation_sigma']} sigma): "
                        f"check the solutions, or restrict the search (region, chains)")
    if r["cc"] < 0.4:
        cal = None if not morph_summary else (morph_summary.get("cc_mask_morphed_atom_radius")
                                              if morph_summary.get("cc_mask_morphed_atom_radius") is not None
                                              else morph_summary.get("cc_mask_morphed"))
        if morph_summary and (cal or 0) >= 0.5:          # (0.5 set on the atom-radius CC: modelval.cc_calibrated)
            log(f"[fit] the docked model correlated poorly with the map (cc {r['cc']:.2f}); after the {mode} CC_mask "
                f"{morph_summary['cc_mask_morphed']:.3f}: the model's conformation differs from the map's")
        else:
            warnings.append(f"the docked model correlates poorly with the map (cc {r['cc']:.2f}"
                            + (f"; CC_mask {morph_summary['cc_mask_morphed']} after the {mode}" if morph_summary else "")
                            + "): is it the right model, resolution and pixel size?")
    if s.refine_scale and abs(r["scale"] - 1) > 0.005:
        warnings.append(f"the model fits best scaled by {r['scale']:.4f}: the map's pixel size is about "
                        f"{apix / r['scale']:.4f} A, not {apix:.4f} A")
    M = np.concatenate([np.asarray(r["R"]), np.asarray(r["d"])[:, None]], 1)
    tr = dict(matrix=np.round(M, 6).tolist(), rotation_deg=round(angle_between(np.eye(3), r["R"] / (r["scale"] or 1)), 3),
              translation_a=np.round(r["d"], 3).tolist(), hand_flipped=r["hand_flipped"], scale=r["scale"],
              chimerax=("view matrix models #1," + ",".join(f"{x:.6f}" for x in M.reshape(-1))),
              note="x_map = R x_model + d (A, in the map's frame: its origin)")
    cps = r.get("copies") or []
    if len(cps) > 1:                                # every copy's transform (the first is the one above)
        # chains: the copy's chains in fitted.cif; from_chains: each one's chain id in the input model
        tr["copies"] = [dict(copy=x["copy"], chains=x["chains"], from_chains=x.get("from_chains"),
                             matrix=np.round(np.concatenate([np.asarray(x["R"]), np.asarray(x["d"])[:, None]], 1),
                                             6).tolist()) for x in cps]
    if r["chains"]:
        tr["per_chain_note"] = ("fitted.cif's chains were then refined each on its own (chain_moves in the summary): "
                                "the matrix places the whole model before that")
    with open(job.out("transform.json"), "w", encoding="utf-8") as f:
        json.dump(tr, f, indent=1)
    from .modelval import _jsonable
    sd = r["search"]
    centre_a = np.asarray(tg["origin"]) + (n // 2) * apix
    sols_out = [dict(x, number=i + 1) for i, x in enumerate(r["solutions"])]
    cp_out = [{k: v for k, v in x.items() if k != "model"} for x in cps]
    with open(job.out("solutions.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(dict(
            solutions=sols_out, copies=cp_out, confidence=conf, chains=r["chains"],
            histogram=None if sd is None else dict(zip(("counts", "edges"), (lambda he: (he[0], np.round(he[1], 5)))(
                np.histogram(sd["score"], bins=60)))),
            rotations=None if sd is None else sd["rotations"], step_deg=None if sd is None else sd["step_deg"],
            search_res_a=r["search_res_a"], null=r.get("null"), z_copy=Z_COPY, copies_setting=str(s.copies),
            model=dict(model=s.model, assembly=s.assembly, chains=s.chains, drop_chains=s.drop_chains), hand_flipped=r["hand_flipped"],
            # C-alpha traces of the solutions (map-file voxels; null breaks a chain) for the page's preview
            traces=[_trace_ca(model, x["R"], x["T"], r["centroid"], centre_a, tg["origin"], apix)
                    for x in r["solutions"]])), f)
    if sd is not None:
        search_figure(job.out("search.png"), sd["score"], r["search_other"]["score"] if r["search_other"] else None,
                      r["solutions"], conf, r["hand_flipped"], f"{job.name} · {os.path.basename(path)}")
    rel = (lambda p: pathmap.rel(p, project.root) if str(p).startswith(str(project.root)) else p)
    summ = dict(model=rel(path), map=rel(src), atoms=int(len(fitted)),
                chains=int(len(np.unique(fitted.chain.astype(str)))), cc=round(r["cc"], 4),
                cc_other_hand=None if r["cc_other_hand"] is None else round(r["cc_other_hand"], 4),
                hand_flipped=r["hand_flipped"], hand_z=None if hand_z is None else round(hand_z, 2),
                fit_resolution_a=round(r["res_a"], 2),
                search_res_a=round(r["search_res_a"], 2),
                search_cascade=None if not sd or not sd.get("cascade") else {
                    k: v for k, v in sd["cascade"].items() if not str(k).startswith("_")},
                sym=sym, confidence=conf.get("level"),
                separation_sigma=conf.get("separation_sigma"), z_best=conf.get("z_best"),
                solutions=len(r["solutions"]),
                symmetry_copies=r["solutions"][0]["symmetry_copies"] if r["solutions"] else 0,
                rotation_deg=tr["rotation_deg"], translation_a=tr["translation_a"], scale=round(r["scale"], 5),
                fit_seconds=r["timings"]["total_s"], timings=r["timings"], chain_moves=r["chains"],
                origin_a=[float(x) for x in tg["origin"]], box=n, apix=round(apix, 5), copies=len(cps),
                copies_setting=str(s.copies), copies_cc=[x["cc"] for x in cps],
                copies_overlap_max=max([x.get("overlap", 0.0) for x in cps] or [0.0]),
                from_fit=int(s.from_fit) or None, morph=morph_summary)
    if trunc is not None:
        summ["truncation"] = trunc
    if plddt_b:
        summ["plddt_as_b"] = plddt_b
    summ["report_map"] =("the full map; FSC work / free on the half maps (the model was morphed against half map "
                          f"{work_half} alone)" if work_half else "the full map")
    if s.validate:
        # a rigid fit into the full map is no work / free test (work_half 1 would grade one); a morph against one
        # half map alone is
        # res 0: the map has no resolution (no setting, none from the map job). The fit assumed one (r["res_a"]: 4 A),
        # but the report does not grade on a guess: it takes the half maps' own FSC, else says "not graded"
        rep = mv.report(vol, fitted, apix, tg["origin"], h1, h2, res, work_half, 3.0, s.q_scores, lr,
                        tg["contour"], True, log=log, ccd=mv.project_ccd(project, log))
        rs = rep["summary"]
        summ.update({k: v for k, v in rs.items() if k not in summ and k != "seconds"})
        summ["report_seconds"] = rs.get("seconds")
        if tg["contour"]:
            summ["contour_source"] = "EMDB recommended"
        warnings += [w for w in mv.warnings_for(rs) if "Fit model" not in w]
        rep["summary"] = dict(rs, **{k: summ[k] for k in ("cc", "hand_flipped", "confidence")})
        if len(cps) > 1:                            # per copy: its chains' correlation and Q-score in the report
            byc = {c_["chain"]: c_ for c_ in rep.get("chains") or []}
            for x in cps:
                cs_ = [byc[c_] for c_ in x["chains"] if c_ in byc]
                wsum = sum(c_.get("residues") or 0 for c_ in cs_) or 1
                for key_ in ("cc", "q"):
                    vals = [(c_.get(key_), c_.get("residues") or 0) for c_ in cs_ if c_.get(key_) is not None]
                    x[f"report_{key_}"] = round(sum(v * w for v, w in vals) / wsum, 4) if vals else None
            summ["copies_q"] = [x.get("report_q") for x in cps]
            with open(job.out("solutions.json"), encoding="utf-8") as f:
                dd = json.load(f)
            dd["copies"] = _jsonable([{k: v for k, v in x.items() if k != "model"} for x in cps])
            with open(job.out("solutions.json"), "w", encoding="utf-8") as f:
                json.dump(dd, f)
        mv.write_report(project, job, rep, job.out("fitted.cif"), src, apix, tg["origin"],
                        f"{job.name} · {os.path.basename(path)}")
        mv.write_trace(job.out("model_trace.json"), fitted, apix, tg["origin"], rel(src), rep)
    else:
        mm = mv.model_map(fitted, n, apix, tg["origin"])
        write_mrc(job.out(mv.MODEL_MAP_FILE), lowpass(mm, apix, r["res_a"]), apix, origin_a=tg["origin"])
        mv.write_trace(job.out("model_trace.json"), fitted, apix, tg["origin"], rel(src), None)
    if r.get("symmetry_check"):
        summ["symmetry_check"] = r["symmetry_check"]
    if chain_sup is not None:                       # the placed chains (before any morph) against the map: chain chips
        summ["chain_support"] = cs.summary(chain_sup)
        sug = chain_sup.get("suggest_input") or []
        if sug and not drop_auto:
            warnings.append(f"chain{'s' if len(sug) > 1 else ''} {', '.join(sug)} of the model have no density in the map "
                            f"(per-chain CC / atom inclusion far below the best chain's): drop them with drop_chains and fit again, "
                            f"or delete them in the editor")
    if dropped_auto is not None:
        summ["drop_chains_auto"] = dropped_auto
    summ["warnings"] = warnings
    summ["seconds"] = round(time.time() - t0, 1)
    for w in warnings:
        log(f"[fit] warning: {w}")
    project.set_status(job, "finished", _jsonable(summ))
    return summ


def morph_mode(v) -> str:
    """The morph setting: off / morph / refine (True, "on" and "true" - jobs made while it was a switch - are morph)."""
    t = str(v).strip().lower()
    if t in ("", "off", "false", "0", "no", "none"):
        return "off"
    if t in ("refine", "morph"):
        return t
    if t in ("true", "on", "1", "yes"):
        return "morph"
    raise ValueError(f"morph {v!r}: off, morph or refine")


def morph_work_half(v, have_halves: bool) -> int:
    """The morph_half setting: the half map (1 / 2) the morph fits, 0 the full map. auto: 1 with half maps, else 0."""
    t = str(v if v is not None else "auto").strip().lower()
    if t in ("", "auto"):
        return 1 if have_halves else 0
    if t in ("full", "0", "none", "off"):
        return 0
    if t in ("1", "2"):
        if not have_halves:
            raise ValueError(f"morph_half {v}: the map job has no half maps (auto or full)")
        return int(t)
    raise ValueError(f"morph_half {v!r}: auto, 1, 2 or full")


def morph_into_map(model, vol, apix: float, origin, res_a: float, s: FitModelSettings, log=print, free=None,
                   work_half: int = 0, full=None) -> tuple:
    """The docked model's shape fitted to the map with RefineModel's code (one morph, one refinement in the package):
    "refine" = modelrefine.refine_model(morph="on"): morphfit.morph_model (rigid bodies with a translation search, then the
    smooth shift field at the morph resolution r_m) and the refinement after it; "morph" = morphfit.morph_model alone, the
    geometry relaxed before and after it (as refine_model does around it). Hydrogens are dropped (restraints.build).
    Returns (model, summary, warnings): the summary has CC_mask and mean Q at the map's resolution before and after
    (modelmorph.fit_quality), the residues moved, the morph's record and the geometry. free: vol is one half map
    (work_half 1 / 2) and this the other: the summary's cross_validation holds CC_mask / Q on both before and after and
    the masked FSC of each half with the model (modelval.validate's FSC_work / FSC_free); full: the full map, for the
    record of which map the numbers are on."""
    from . import gpu
    from . import modelmorph as mm
    from . import modelrefine as mr
    from . import modelval as mv
    from . import morphfit
    t0 = time.perf_counter()
    res_a = float(res_a or 4.0)
    mode = morph_mode(s.morph)
    v = np.asarray(vol, np.float32)
    rm = morphfit.morph_resolution(res_a, s.morph_resolution_a)
    log(f"[fit] {'morph and refinement' if mode == 'refine' else 'morph'} of the docked model: morph at {rm:.1f} A "
        f"(bodies {s.morph_domains}), map resolution {res_a:.2f} A")
    main, parked = mv.park_for_refinement(model)       # (restraints.build takes one position per atom)
    if parked is not None:
        log(f"[fit] {mv.parked_note(parked)}")
    if mode == "refine":
        r = mr.refine_model(main, v, apix, res_a, origin, morph="on", morph_res=s.morph_resolution_a,
                            morph_domains=s.morph_domains, log=log,
                            extra=lambda T, x0, dev: mm.restraint_terms(T, x0, dev, mm.SS_WEIGHT, mm.REFERENCE_WEIGHT)[0])
        out, rs_ = r["model"], r["summary"]
        rec, geo, w = rs_.get("morph") or {}, rs_["final"], rs_.get("map_weight")
    else:
        from . import restraints as rs
        dev = mv._dev()
        if gpu.is_gpu(dev):
            from .engine import cap_memory
            cap_memory(dev)
        T = rs.build(main)
        log(f"[fit] {rs.describe(T)}")
        energy = mr.Energy(T, dev)
        # the input's helix / strand H-bonds and reference pairs as restraints (modelmorph.SS_WEIGHT /
        # REFERENCE_WEIGHT; off by default) through Energy.extra: the field stage's energy.geom includes them
        energy.extra, rcount = mm.restraint_terms(T, T.x0, dev, mm.SS_WEIGHT, mm.REFERENCE_WEIGHT)
        if energy.extra is not None:
            log(f"[fit] morph restraints: {rcount['ss_hbonds']:,} H-bonds, {rcount['reference_pairs']:,} reference pairs")
        x = mr.lbfgs(energy, torch.as_tensor(T.x0, device=dev), None, 0.0, 50)
        x0_, held = x, mr._untether(energy)                # (waters and ions move with their domain, untethered)
        try:
            x, rec = morphfit.morph_model(energy, x, v, apix, origin, res_a, s.morph_resolution_a, s.morph_domains, "on",
                                          T=T, log=log)
        finally:
            energy.x_tether = held
        mr._retether(energy, T, x0_, x, held, bool(rec.get("ran") and not rec.get("undone")))
        x = mr.lbfgs(energy, x, None, 0.0, 25)               # the links between bodies mended (refine_model's step)
        geo, w = mr.validate_fast(mr.rated(energy.tt, x), x), None
        out = _with_xyz(mv.subset(T.model, np.arange(T.n)), x.detach().cpu().numpy())
        if gpu.is_gpu(dev):
            gpu.empty_cache()
    unparked = None
    if parked is not None:
        ss, unparked = getattr(out, "ss", None), {}
        out = mv.unpark(out, parked, unparked)
        out.ss = ss
        log(f"[fit] {mv.parked_note(parked, unparked)}")
    rec = {k: v_ for k, v_ in rec.items() if k not in ("residue_shift", "chains")}
    # the docked model's atoms that the result has (restraints.build drops hydrogens and may drop more), matched by
    # chain, residue, name and altloc: the rigid model scored the same way and the moves measured atom for atom
    i_in, i_out = _matched_atoms(model, out)
    rigid = mv.subset(model, i_in)
    q0 = mm.fit_quality(rigid, v, apix, origin, res_a, log=log)
    q1 = mm.fit_quality(out, v, apix, origin, res_a, log=log)
    d = np.linalg.norm(out.xyz[i_out] - rigid.xyz, axis=1)
    rnd = (lambda x_: None if x_ is None else round(float(x_), 4))
    summ = dict(mode=mode, cc_mask_rigid=rnd(q0["cc_mask"]), cc_mask_morphed=rnd(q1["cc_mask"]),
                cc_mask_morphed_atom_radius=rnd(q1.get("cc_mask_atom_radius")),
                q_rigid=rnd(q0["q_mean"]), q_morphed=rnd(q1["q_mean"]),
                moved_rms_a=round(float(np.sqrt((d ** 2).mean())), 3) if len(d) else None,
                moved_max_a=round(float(d.max()), 2) if len(d) else None, morph_resolution_a=round(rm, 2),
                domains=s.morph_domains, ran=bool(rec.get("ran")), undone=bool(rec.get("undone")),
                moved_over_3a=rec.get("moved_over_3a"), residues=rec.get("residues"),
                local_cc_before=rec.get("fit_before"), local_cc_after=rec.get("fit_after"),
                rigid=[{k: x_[k] for k in ("set", "bodies", "kept", "rms_a", "max_a") if k in x_} for x_ in rec.get("rigid") or []],
                map_weight=w, bond_rmsd=rnd(geo.get("bond_rmsd")), angle_rmsd=rnd(geo.get("angle_rmsd")),
                rama_outliers_pct=rnd(geo.get("rama_outliers_pct")), rotamer_outliers_pct=rnd(geo.get("rotamer_outliers_pct")),
                clash_score_riding=rnd(geo.get("contact_score_riding", geo.get("clash_score"))),    # (restraints.validate's riding-hydrogen count)
                resolution_a=round(res_a, 2), atoms=int(len(out)),
                seconds=round(time.perf_counter() - t0, 1))
    summ["fitted_against"] = f"half map {work_half}" if work_half else "the full map"
    warns = []
    if unparked is not None:
        summ["alternate_conformers"] = unparked
        if unparked.get("dropped"):
            warns.append(mv.parked_note(parked, unparked))
    if free is not None:
        cv = cross_validation(rigid, out, v, free, apix, origin, res_a, work_half, q0, q1, log=log)
        summ["cross_validation"] = cv
        summ["seconds"] = round(time.perf_counter() - t0, 1)
        log(f"[fit] {mode} against half map {work_half}: CC_mask work {cv['cc_mask_work_rigid']} -> "
            f"{cv['cc_mask_work']}, free {cv['cc_mask_free_rigid']} -> {cv['cc_mask_free']}; FSC work - free "
            f"{cv['fsc_work_minus_free_rigid']} -> {cv['fsc_work_minus_free']}")
        if cv["gain_work"] is not None and cv["gain_free"] is not None and cv["gain_work"] > 0.005 and cv["gain_free"] < 0:
            warns.append(f"the {mode} raised CC_mask on the half map it fitted ({cv['gain_work']:+.3f}) and lowered it on "
                         f"the other ({cv['gain_free']:+.3f}): it fitted that half's noise - fitted_rigid.cif is the "
                         f"docked model")
    log(f"[fit] {mode}: CC_mask {summ['cc_mask_rigid']} -> {summ['cc_mask_morphed']}, Q {summ['q_rigid']} -> "
        f"{summ['q_morphed']} ({summ['fitted_against']}), residues moved > 3 A: {summ['moved_over_3a']}, bonds "
        f"{summ['bond_rmsd']} A, angles {summ['angle_rmsd']} deg ({summ['seconds']} s)")
    if q0["cc_mask"] is not None and q1["cc_mask"] is not None and q1["cc_mask"] < q0["cc_mask"] - 0.005:
        warns.append(f"the {mode} lowered CC_mask ({q0['cc_mask']:.3f} -> {q1['cc_mask']:.3f}): the docked model is "
                     f"fitted_rigid.cif")
    if rec.get("undone"):
        warns.append("the morph lowered the local correlation and was undone: the docked model's shape is kept")
    return out, summ, warns


def cross_validation(before, after, work, free, apix: float, origin, res_a: float, work_half: int, q_before=None,
                     q_after=None, log=print) -> dict:
    """A fit to one half map (work) against the other (free), before and after: CC_mask and mean Q on each half at
    res_a (modelmorph.fit_quality) and the masked FSC of each half with the model's map, its mean difference up to the
    halves' FSC 0.143 (modelval.validate's FSC_work / FSC_free, the work half passed as half 1). A fit that moved the
    model to the work half's noise gains on work and not on free. q_before / q_after: fit_quality on work already
    computed."""
    from . import modelmorph as mm
    from . import modelval as mv
    rnd = (lambda x_: None if x_ is None else round(float(x_), 4))
    qb = q_before or mm.fit_quality(before, work, apix, origin, res_a, log=log)
    qa = q_after or mm.fit_quality(after, work, apix, origin, res_a, log=log)
    fb = mm.fit_quality(before, free, apix, origin, res_a, log=log)
    fa = mm.fit_quality(after, free, apix, origin, res_a, log=log)
    quiet = (lambda *a, **k: None)
    vb = mv.validate(work, before, apix, work, free, origin, 3.0, 1, q=False, log=quiet)["summary"]
    va = mv.validate(work, after, apix, work, free, origin, 3.0, 1, q=False, log=quiet)["summary"]
    other = 3 - work_half if work_half in (1, 2) else 2
    gw = None if qa["cc_mask"] is None or qb["cc_mask"] is None else qa["cc_mask"] - qb["cc_mask"]
    gf = None if fa["cc_mask"] is None or fb["cc_mask"] is None else fa["cc_mask"] - fb["cc_mask"]
    return dict(tested=True, work=f"half map {work_half}", free=f"half map {other}",
                cc_mask_work_rigid=rnd(qb["cc_mask"]), cc_mask_work=rnd(qa["cc_mask"]),
                cc_mask_free_rigid=rnd(fb["cc_mask"]), cc_mask_free=rnd(fa["cc_mask"]),
                q_work_rigid=rnd(qb["q_mean"]), q_work=rnd(qa["q_mean"]), q_free_rigid=rnd(fb["q_mean"]),
                q_free=rnd(fa["q_mean"]), gain_work=rnd(gw), gain_free=rnd(gf),
                fsc_work_0_5_a=va.get("work_masked_0.5_a"), fsc_free_0_5_a=va.get("free_masked_0.5_a"),
                fsc_work_minus_free=va.get("work_minus_free_mean"), fsc_work_minus_free_rigid=vb.get("work_minus_free_mean"),
                note="CC_mask and Q at the fit's resolution on each half map; FSC work - free: the masked model-map FSC "
                     "of the work half minus the free half's, mean up to the halves' FSC 0.143 (0 for a model fitted to "
                     "neither: the rigid fit's value is the baseline)")


def _atom_keys(m) -> list:
    alt = np.asarray(getattr(m, "altloc", None) if getattr(m, "altloc", None) is not None else [""] * len(m)).astype(str)
    return list(zip(np.asarray(m.chain).astype(str), np.asarray(m.resseq).astype(str), np.asarray(m.resname).astype(str),
                    np.asarray(m.name).astype(str), alt))


def _matched_atoms(a, b) -> tuple[np.ndarray, np.ndarray]:
    """Indices (in a, in b) of the atoms both models hold (chain, residue number, residue name, atom name, altloc), in
    b's order."""
    at = {}
    for i, k in enumerate(_atom_keys(a)):
        at.setdefault(k, i)
    pairs = [(at[k], j) for j, k in enumerate(_atom_keys(b)) if k in at]
    if not pairs:
        return np.zeros(0, int), np.zeros(0, int)
    ia, ib = (np.asarray(x, int) for x in zip(*pairs))
    return ia, ib


def _with_xyz(model, xyz):
    """A copy of model with these coordinates."""
    from . import modelval as mv
    m = mv.subset(model, np.arange(len(model)))
    m.xyz = np.asarray(xyz, np.float64).copy()
    return m


def _write_with_origin(path: str, v, apix: float, origin):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(np.asarray(v), np.float32))
        m.voxel_size = apix
        m.header.origin.x, m.header.origin.y, m.header.origin.z = (float(x) for x in origin)


def _search_draw(path, score, other, sols, conf, flipped, title_):
    from .plotstyle import T, grid_y, note, plt, title, top
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    fig.subplots_adjust(left=0.1, right=0.97, top=top(fig, 0.75), bottom=0.14)
    allv = score if other is None else np.concatenate([score, other])
    bins = np.linspace(float(allv.min()), float(allv.max()), 70)
    ax.hist(score, bins=bins, color=T.series[0], alpha=0.85, label="mirrored map" if flipped else "map as it is")
    if other is not None:
        ax.hist(other, bins=bins, color=T.series[1], alpha=0.6, label="map as it is" if flipped else "mirrored map")
    ax.set_yscale("log")
    for k, s_ in enumerate([x for x in sols if x["flipped"] == flipped][:3]):
        ax.axvline(s_["cc_search"], color=T.series[2] if k == 0 else T.ink3, lw=1.4 if k == 0 else 0.9,
                   ls="-" if k == 0 else (0, (3, 3)))
    ax.set_xlabel("local correlation (best translation of each rotation)")
    ax.set_ylabel("rotations")
    grid_y(ax)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    if conf.get("level"):
        note(ax, f"confidence: {conf['level']}\nseparation {conf.get('separation_sigma')} σ\nbest z {conf.get('z_best')}")
    title(fig, "Global search", title_)
    fig.savefig(path)
    plt.close(fig)


def search_figure(path, score, other, sols, conf, flipped, title_):
    from .plotstyle import themed
    return themed(_search_draw)(path, score, other, sols, conf, flipped, title_)


def key(s: dict) -> str:
    if s.get("cc") is None:
        return ""
    out = f"cc {s['cc']:.3f}"
    if (s.get("copies") or 1) > 1:
        out += f" · {s['copies']} copies"
    if s.get("q_mean") is not None:
        out += f" · Q {s['q_mean']:.2f}"
    if s.get("confidence"):
        out += f" · {s['confidence']}"
    if s.get("hand_flipped"):
        out += " · mirrored map"
    if s.get("morph"):
        out += " · refined" if (s["morph"] or {}).get("mode") == "refine" else " · morphed"
    return out + warn_mark(s)


def spec():
    """The FitModel entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("FitModel", "an atomic model (PDB id or file) fitted into a map as a rigid body: global search over "
                   "orientations and positions (FFT), local refinement, the hand, symmetry-equivalent solutions, a "
                   "confidence, then the model-vs-map report", FitModelSettings,
                   (Input("map", (), optional=True, kind="map", doc="the map the model is fitted into (or map_path)"),),
                   fit_model_job, run_fit_model, key=key,
                   figures=("search.png", "model_fsc.png", "residue_scores.png", "ramachandran.png"),
                   holds=("model",))
