# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""De novo 3D initial model from a Celeris classification (PyTorch).

Stage 1 (classes): the 2D class averages are few and clean, so every class is matched against projections of
the current volume over the whole sphere and all in-plane angles (one GEMM), the volume is rebuilt from the
classes at their best orientations, and this is repeated from low to higher resolution. Several random starts,
the best-scoring one wins.

Stage 2 (particles): each particle starts at its class's orientation composed with its own 2D in-plane angle
and shift, and is then refined by a local search (out-of-plane tilt, in-plane angle, shift) against CTF-modulated
projections; gold-standard half maps, FSC-weighted filtering, resolution from the half-map FSC.

Geometry (RELION convention): a 3D orientation is a matrix A (Euler ZYZ rot, tilt, psi); image coordinates are
A @ volume coordinates, so the 2D frequency k = (kx, ky) samples the volume spectrum at A^T (kx, ky, 0).
Volumes are (z, y, x) arrays; spectra are rfft2/fftn with norm="forward", as in the 2D engine.
"""
from __future__ import annotations

from typing import TYPE_CHECKING
import copy
import math
import os
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from . import _orientation_search as panelscan
from . import _phase_replay, gpu, splat
from .clock import since
from .engine import TWO_PI, ctf_2d, freqs, has_bfactor, gpu_free, rot_grid, soft_circle, upsample2, release_cache
from .engine import box_for_memory, gpu_free_alone, ordered_batch_budget
from .maputil import resolution_from_fsc  # noqa: F401 - ab.resolution_from_fsc
from .maputil import bridge_dip, bridge_rule, kgrid3, tight_mask_dip
from .maputil import write_mrc as _save_mrc
from .fscset import rise_guard
from .validation import align_shell
from .validation import ref_shared_shells as vl_shared_shells

if TYPE_CHECKING:
    from .engine import Classifier2D

try:
    from . import _cpu
except ImportError:
    _cpu = None

# A job may set LIVE = fn(stage, it, n_iter, maps, res, apix, counts=None, extra=None, fsc=None, angles=None): called
# with the current maps (real space, one per model) after every class-stage start, projection-matching round, refinement iteration and 3D
# classification iteration - the dashboard's live view (live.live_maps). counts: particles per model (None: one model, or
# unknown). maps is None when LIVE.due(stage, it, n_iter) says no snapshot is wanted (history only: the maps are not
# made; fsc / angles are then not given either). fsc: {curves: per model the half-map FSC per shell (None: not
# measured), box_a}; angles: _angle_hist of the current poses. It must be quick; failures are ignored.
LIVE = None

# Tests / diagnostics: TRACE = fn(event, data) is called by refine_particles at its scoring steps ("iteration": the
# references, noise spectrum and fixed per-particle scales every search of that iteration uses; "local": one batch of
# the local search's best poses, their log-likelihoods and, with marginalisation, the scored support). None: off.
TRACE = None

# Research only (scripts/soft_insert_eval.py), consumed by the next refine_particles call and reset to None there.
# RESUME = dict(step=, sigma2=, pscale=, fsc=[per model], mask=[per model or None]): the first search starts from a
# converged refinement's state (its step, noise spectrum, contrast scales, FSC weights and mask) instead of a fresh
# one, so one iteration from that refinement's final half maps and poses is a "frozen" E-step + reconstruction.
# START_JITTER = (deg, A, seed): every starting pose turned by a random rotation (rotation-vector components
# N(0, deg^2)) and shifted by N(0, A^2) per axis - paired seeds for run-to-run noise.
RESUME = None
START_JITTER = None
# SOFT_NOISE = "best": soft_mass's noise spectrum and contrast scales from the best pose's residual, as without
# soft insertion, instead of the support's posterior moments.
SOFT_NOISE = None
# refine_particles' soft support (soft_mass): per particle the kept hypotheses' flat index j x Sh + s on the local grid
# (K,) and weights, the E-step's starting pose (A0, t0); the grid's rotations Rc (J, 3, 3) and shifts sg (Sh, 2)
_SOFT_KEYS = ("j", "w", "A0", "t0", "Rc", "sg")
# refine_particles relax_more: a relaxed iteration in which more than this share of a half set's particles changed copy
# has not finished breaking the symmetry in that half - one more relaxed iteration follows. (Not "and fewer than the
# iteration before": while a half breaks, its share rises - synthetic pseudo-C3 on a GPU: 29 % -> 42 % -> 8 % -> 0.2 %.)
# A particle's copy = the operator its best hypothesis was searched under (not the operator nearest its pose's move: a
# local move of 1-2 steps about a C12+ axis passes half-way to the next copy: C24, 6 deg steps, moves uniform over the
# 3^3 local grid, 13 % of unmoved particles read as moved)
RELAX_MORE_FRAC = 0.05
SOFT_FINAL_MASS = 0.99    # refine_particles soft_final: the share of each particle's local posterior its last iterations insert
# (research, off) refine_particles soft_final 1: the last hard pass (over every particle, the second at the finest step)
# keeps the soft support and the last reconstruction is made from it - no soft iteration of its own (its E-step and the
# hard reconstruction before it). CELERIS_SOFT_FROM_LAST=1 turns it on (read at import). 5-15 % faster, but lower on the
# models: paired runs (RTX PRO 4500 Blackwell, base / repeat / this, map-model band 1, one docking) SIR 0.3245 /
# 0.3233 / 0.3206, CNGA1 0.6495 / 0.6499 / 0.6485; CB1 resolution 3.636 / 3.641 / 3.699 A
# (paired gate runs): the soft weights of the pass one reconstruction earlier.
SOFT_FROM_LAST = os.environ.get("CELERIS_SOFT_FROM_LAST", "0") == "1"


def grid_sample_1(inp: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """F.grid_sample(inp[None], g, bilinear, zeros, align_corners False)[0] for one volume inp (C, D, H, W) and one grid
    g (1, n, ...). PyTorch's CPU kernel shares its work out over the batch only, so one volume ran on one core (CPU
    Refine3D: half of its compute in the projections, 4 cores busy 1); on the CPU the grid is cut into a batch of
    torch.get_num_threads() pieces of the same volume (expand: no copy). Each point is the same interpolation:
    bit-identical (tests/test_cpu_grid_sample.py; 0.193 -> 0.055 s on 4 cores for 2 x 256^3, 2 M points). GPUs as before.
    Under autograd with a volume or grid that needs gradients (DoseCalib on the CPU): the plain call - the backward of
    an expanded volume allocates one gradient volume per piece (a 1 GB grid, 32 threads: ~32 GB)."""
    n = torch.get_num_threads() if inp.device.type == "cpu" else 1
    if torch.is_grad_enabled() and (inp.requires_grad or g.requires_grad):
        n = 1                    # autograd: the expanded batch's backward would make n copies of the volume's gradient
    m = g.shape[1]
    if n <= 1 or m < 2 * n:
        return F.grid_sample(inp[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    k = -(-m // n)
    if k * n > m:
        g = torch.cat([g, g.new_zeros((1, k * n - m) + tuple(g.shape[2:]))], 1)
    gn = g.reshape((n, k) + tuple(g.shape[2:]))
    s = F.grid_sample(inp[None].expand((n,) + tuple(inp.shape)), gn, mode="bilinear", padding_mode="zeros",
                      align_corners=False)                                   # (n, C, k, ...)
    s = s.transpose(0, 1).reshape((inp.shape[0], k * n) + tuple(s.shape[3:]))
    return s[:, :m]


def _trace(event: str, **data):
    if TRACE is not None:
        TRACE(event, data)


class _Prof:
    """Section timer of refine_particles (CELERIS_PROFILE_3D=1, diagnostics): each named section's time with the
    device synchronised before and after (so the sections serialise: the total is a little longer than without), summed
    over the GPU threads (GPU-seconds). Off: every section is a no-op. refine_particles.last_profile holds the totals
    per iteration."""

    def __init__(self):
        import threading
        self.on = os.environ.get("CELERIS_PROFILE_3D", "") not in ("", "0")
        self.mem = os.environ.get("CELERIS_PROFILE_3D", "") == "mem"     # also each section's peak GPU memory (GB)
        self.t, self.n, self.peak = {}, {}, {}
        self._lock = threading.Lock()

    def __call__(self, name: str, dev=None):
        return _ProfSection(self, name, dev) if self.on else _NO_SECTION

    def add(self, name: str, dt: float):
        with self._lock:
            self.t[name] = self.t.get(name, 0.0) + dt
            self.n[name] = self.n.get(name, 0) + 1

    def take(self) -> dict:
        with self._lock:
            out = {k: round(v, 2) for k, v in sorted(self.t.items(), key=lambda kv: -kv[1])}
            out.update({"mem." + k: round(v / 1e9, 2) for k, v in self.peak.items()})
            self.t, self.n, self.peak = {}, {}, {}
        return out


class _NoSection:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_NO_SECTION = _NoSection()


class _ProfSection:
    def __init__(self, prof, name, dev):
        self.p, self.name, self.dev = prof, name, dev

    def __enter__(self):
        if gpu.available():
            gpu.synchronize(self.dev)
            if self.p.mem:
                gpu.reset_peak_memory_stats(self.dev or gpu.default())
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if gpu.available():
            gpu.synchronize(self.dev)
            if self.p.mem:
                pk = gpu.max_memory_allocated(self.dev or gpu.default())
                with self.p._lock:
                    self.p.peak[self.name] = max(self.p.peak.get(self.name, 0), pk)
        self.p.add(self.name, time.perf_counter() - self.t0)
        return False


def posterior_scale() -> float:
    """Factor on the 3D scores before they become posteriors (refine_particles' marginalisation weights and soft
    multi-model posteriors). The 3D score c - p / 2 on sigma2 = E|N(k)|^2 is HALF the complex-Gaussian
    log-likelihood (the 2D engine's 2 CC - d and RELION's are the full one), so
    these posteriors are tempered: T = 2 against the full likelihood. 1 (default) keeps that, as the marginalisation
    and RESCUE_GAIN were tuned at this scale; CELERIS_LL_FULL=1 (A/B comparisons only) gives 2 = the full
    likelihood's posterior. Adoption thresholds (+3.0, RESCUE_GAIN) and PosePrior stay in the half units either way."""
    return 2.0 if os.environ.get("CELERIS_LL_FULL", "") not in ("", "0") else 1.0


CLASS_MIN = 40              # particles a class needs: two half maps of 20 (pooled counts, as the earlier floor's)
CLASS_CORE_SHARE = 0.01     # a class under this share of the particles is kept only for a consistently assigned core
CLASS_CORE_POST = 0.9       # a consistent member: in the class before and after the iteration's search, or with
#                             posterior >= this against the best other live class (T = 1 here)
# (r045 F1: the old floor, max(50, 1 %) of the particles, deleted a 0.8 % second protein the global search had sorted
#  80 / 80 - F1 1.0 -> 0.016 at 10,000 particles, and 4,999 particles at 500,000. A share is the wrong unit: a class
#  needs particles for its two half maps; under 1 % it must also hold them consistently - a class that only collects
#  particles as likely elsewhere (posteriors near 1 / K) is still merged, as before.)


def class_floor(size: int, core: int, n: int) -> str | None:
    """Why a class of a multi-model classification is retired, or None when it is kept. size: its particles (or
    rows); core: those of them assigned consistently (HeteroRefine: in the class before and after the iteration's
    search, or posterior >= CLASS_CORE_POST against the best other class; Class3D's report: the posterior); n:
    all particles. One rule in counts, pooled over both half sets as the earlier floor was (a particle statistic, no
    half's map): a class needs CLASS_MIN particles (two half maps), and a class under CLASS_CORE_SHARE of the set
    needs CLASS_MIN consistent members."""
    if size < CLASS_MIN:
        return f"fewer than {CLASS_MIN}, too few for two half maps"
    if size < CLASS_CORE_SHARE * n and core < CLASS_MIN:
        return f"under {CLASS_CORE_SHARE:.0%} of the set with fewer than {CLASS_MIN} assigned consistently"
    return None


def _marg_legacy() -> bool:
    """CELERIS_MARG_LEGACY=1 (A/B comparisons only): marginalisation's earlier bookkeeping - the support
    moved with the sub-pixel shift, scale and noise at the best pose."""
    return os.environ.get("CELERIS_MARG_LEGACY", "") not in ("", "0")


# The dynamic solvent mask of each half's alignment reference is made from that half alone, with an edge at least
# REF_MASK_SOFT_RES x the current resolution (tests/test_refine_honesty.py). One mask from
# both halves' average, edged at 6 A, multiplied into both references gave them shared content past their own FSC
# (pure-noise particles from a 15 A start: half references' FSC at 11.4 A 0.04 before the mask, 0.41 after), the
# noise particles aligned to it and the half maps themselves came to agree past the start (unmasked FSC 11.0 A,
# reported 9.2 A). Per-half masks alone: unmasked 13.5 A; with the soft edge 15.1 A. On images with signal the maps
# were as good as before (box 64: masked FSC to the truth 8.15 / 8.25 A, high SNR poses 1.52 / 1.49 deg). The
# report's and the FSC's mask stay the one mask of the average. Fixed masks (static, a user's) are shared as given.
REF_MASK_SOFT_RES = 1.5


def _ref_mask_legacy() -> bool:
    """CELERIS_REF_MASK_LEGACY=1 (A/B comparisons only): both halves' references masked by the one dynamic mask of
    their average (the earlier rule)."""
    return os.environ.get("CELERIS_REF_MASK_LEGACY", "") not in ("", "0")


def _soft_pose_support(logits, probabilities, mass, max_points):
    """Smallest descending prefix holding mass of the local posterior, capped at max_points.
    Gather the stable softmax already used for diagnostics: exp(top_logit - logsumexp(logits)) loses precision
    when all logits have a large common offset. Return indices, renormalised weights, retained mass and mask."""
    indices = logits.topk(max_points, dim=1).indices
    weights = probabilities.gather(1, indices).nan_to_num(0.0)
    before = F.pad(weights[:, :-1].cumsum(1), (1, 0))
    keep = (before < mass) & (weights > 0)
    keep[:, 0] = True
    weights = weights * keep
    retained = weights.sum(1)
    return indices, weights / retained.clamp_min(1e-30)[:, None], retained, keep


ANGLE_BINS = (18, 36)        # the live angular distribution: tilt 0..180 and rot -180..180 degrees, 10 degree bins


def _angle_hist(A: torch.Tensor, w: torch.Tensor | None = None) -> dict:
    """The orientations A (n, 3, 3), weighted by w (n) or one each, as a (tilt, rot) histogram for the live view:
    {tilt_bins, rot_bins, counts (rows = tilt), n, coverage (share of the sphere with any orientation, by solid angle),
    half_in (the smallest share of the sphere holding half of them, densest bins first: 0.5 uniform, small = preferred
    orientation)}."""
    nt, nr = ANGLE_BINS
    rot, tilt, _ = matrix_to_euler(A.detach().reshape(-1, 3, 3).float().cpu())
    w = torch.ones(len(rot)) if w is None else torch.as_tensor(w, dtype=torch.float32).reshape(-1).cpu()
    it = (tilt / 180 * nt).long().clamp(0, nt - 1)
    ir = ((rot + 180) / 360 * nr).long().clamp(0, nr - 1)
    h = torch.zeros(nt * nr).index_add_(0, it * nr + ir, w).reshape(nt, nr)
    edges = torch.linspace(0, math.pi, nt + 1)
    area = (torch.cos(edges[:-1]) - torch.cos(edges[1:]))[:, None].expand(nt, nr) / (2 * nr)   # share of the sphere
    tot = float(h.sum())
    dens = h / area.clamp_min(1e-12)
    order = torch.argsort(dens.reshape(-1), descending=True)
    cw = torch.cumsum(h.reshape(-1)[order], 0)
    k = int(torch.searchsorted(cw, torch.tensor(0.5 * tot)).clamp(max=len(cw) - 1))
    return dict(tilt_bins=nt, rot_bins=nr, counts=[[round(float(x), 1) for x in row] for row in h], n=round(tot, 1),
                coverage=round(float(area[h > 0].sum()), 3),
                half_in=round(float(area.reshape(-1)[order[:k + 1]].sum()), 3) if tot > 0 else None)


def _live(stage, it, n_iter, vols, res, apix, counts=None, extra=None, fsc=None, box_a=None, poses=None, pose_w=None):
    """vols: per model a Volume, a pair of half Volumes (averaged) or a real map (tensor). extra: more values for this
    step's history entry (a helical refinement's rise / twist per half). fsc: per model the half-map FSC per shell
    (tensor, None: not measured) with box_a, the box in A; poses: the current orientations (n, 3, 3) with pose_w their
    weights (a class's particles) - poses sent only with a snapshot (the page's angular distribution), the FSC with every
    step (live.py keeps one curve per iteration for the page's live FSC)."""
    if LIVE is None:
        return

    def real(v):
        if torch.is_tensor(v):
            return v
        if isinstance(v, (list, tuple)):        # halves (a 3D classification's two references may be one object)
            if torch.is_tensor(v[0]):       # real halves already computed for the mask
                return (v[0] + v[1]).mul_(0.5)
            return v[0].real() if v[0] is v[1] else (v[0].real() + v[1].real()).mul_(0.5)
        return v.real()
    try:
        due = getattr(LIVE, "due", None)
        maps = [real(v) for v in vols] if due is None or due(stage, it, n_iter) else None
        kw = {} if counts is None else dict(counts=[int(c) for c in counts])
        if extra:
            kw["extra"] = extra
        if fsc is not None and box_a:                # every step's (the page keeps each iteration's curve: live.py)
            kw["fsc"] = dict(box_a=round(float(box_a), 3), curves=[
                None if f is None else [round(float(x), 3) for x in torch.as_tensor(f).float().cpu().tolist()] for f in fsc])
        if maps is not None and poses is not None and len(poses):
            kw["angles"] = _angle_hist(poses, pose_w)
        LIVE(stage, it, n_iter, maps, res, apix, **kw)
    except Exception:                                # noqa: BLE001 - a live view never stops a job
        pass


# --------------------------------------------------------------------------- geometry
def euler_to_matrix(rot, tilt, psi) -> torch.Tensor:
    """RELION Euler angles (deg, tensors of shape (n,)) -> (n, 3, 3)."""
    r, t, p = (torch.deg2rad(torch.as_tensor(v, dtype=torch.float32)) for v in (rot, tilt, psi))
    cos_r, sin_r, cos_t, sin_t, cos_p, sin_p = r.cos(), r.sin(), t.cos(), t.sin(), p.cos(), p.sin()
    # A = Rz(psi) Ry(tilt) Rz(rot) (coordinate rotations, Heymann et al. 2005); its third row is the viewing direction
    view = torch.stack([sin_t * cos_r, sin_t * sin_r, cos_t], -1)
    row0 = torch.stack([cos_p * cos_t * cos_r - sin_p * sin_r, cos_p * cos_t * sin_r + sin_p * cos_r,
                        -cos_p * sin_t], -1)
    row1 = torch.stack([-sin_p * cos_t * cos_r - cos_p * sin_r, -sin_p * cos_t * sin_r + cos_p * cos_r,
                        sin_p * sin_t], -1)
    return torch.stack([row0, row1, view], -2)


def matrix_to_euler(A: torch.Tensor):
    """(n, 3, 3) -> RELION (rot, tilt, psi) in degrees."""
    dev = A.device
    A = gpu.exact(A)              # (float64; on the CPU for MPS)
    tilt = torch.atan2(torch.hypot(A[:, 2, 0], A[:, 2, 1]), A[:, 2, 2])   # (acos loses tilts below ~0.03 deg)
    rot = torch.atan2(A[:, 2, 1], A[:, 2, 0])
    psi = torch.atan2(A[:, 1, 2], -A[:, 0, 2])
    degen = torch.abs(torch.sin(tilt)) < 1e-6   # tilt 0 or 180: only rot+-psi is defined
    if degen.any():
        rot = torch.where(degen, torch.zeros_like(rot), rot)
        flat = torch.where(A[:, 2, 2] > 0, torch.atan2(-A[:, 1, 0], A[:, 0, 0]),   # tilt 0: psi + rot; tilt 180:
                           torch.atan2(A[:, 1, 0], -A[:, 0, 0]))                    # psi - rot (RELION's split)
        psi = torch.where(degen, flat, psi)
    return tuple(torch.rad2deg(v).float().to(dev) for v in (rot, tilt, psi))


def rotz(a_deg: torch.Tensor) -> torch.Tensor:
    """In-plane rotations (n, 3, 3) about the viewing axis."""
    a = torch.deg2rad(torch.as_tensor(a_deg, dtype=torch.float32))
    c, s, z, o = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def sphere_directions(step_deg: float) -> torch.Tensor:
    """Near-uniform viewing directions (Fibonacci sphere), about step_deg apart -> RELION (rot, tilt) in deg."""
    n = max(12, int(round(4 * math.pi / math.radians(step_deg) ** 2)))
    i = torch.arange(n, dtype=torch.float64) + 0.5
    tilt = torch.arccos(1 - 2 * i / n)
    rot = (math.pi * (1 + 5 ** 0.5) * i) % TWO_PI
    return torch.rad2deg(rot).float(), torch.rad2deg(tilt).float()


def local_rotations(step_deg: float, n: int = 1) -> torch.Tensor:
    """Small rotations about the x and y axes (out-of-plane tilts) on a (2n+1)^2 grid of step step_deg, (J, 3, 3)."""
    a = torch.arange(-n, n + 1, dtype=torch.float32) * math.radians(step_deg)
    ax, ay = torch.meshgrid(a, a, indexing="ij")
    ax, ay = ax.reshape(-1), ay.reshape(-1)
    o, z = torch.ones_like(ax), torch.zeros_like(ax)
    Rx = torch.stack([torch.stack([o, z, z], -1), torch.stack([z, ax.cos(), -ax.sin()], -1),
                      torch.stack([z, ax.sin(), ax.cos()], -1)], -2)
    Ry = torch.stack([torch.stack([ay.cos(), z, ay.sin()], -1), torch.stack([z, o, z], -1),
                      torch.stack([-ay.sin(), z, ay.cos()], -1)], -2)
    return Rx @ Ry


def _axis_rot(axis, deg: float) -> torch.Tensor:
    """Rotation by deg about a unit axis (Rodrigues)."""
    k = torch.tensor(axis, dtype=torch.float64)
    k = k / k.norm()
    K = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=torch.float64)
    a = math.radians(deg)
    return torch.eye(3, dtype=torch.float64) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def _close_group(gens: list, order: int) -> torch.Tensor:
    """Every product of the generators (the group they generate), identity first; checked against its order."""
    ops = [torch.eye(3, dtype=torch.float64)]
    i = 0
    while i < len(ops):
        for g in gens:
            m = g @ ops[i]
            if not any(torch.allclose(m, o, atol=1e-6) for o in ops):
                ops.append(m)
        i += 1
        if len(ops) > order:
            break
    if len(ops) != order:
        raise RuntimeError(f"point group closure gave {len(ops)} operators, expected {order}")
    return torch.stack(ops).float()


# T / O / I: generators in RELION's frames (its documented symmetry conventions; tests/test_symmetry.py checks two
# operators of each tested group as relion_refine --sym G --print_symmetry_ops prints them, which generate the group,
# and the group's order): T a 3-fold on z and a 2-fold in the y-z plane, O a 4-fold on z and a 3-fold on (1, 1, 1), I (= I2, Crowther 222) 2-folds on x, y, z and the 5-folds nearest z in the x-z plane, I1 (no
# Crowther 222) the same with the 5-folds nearest z in the y-z plane (cryoSPARC's I), I3 / I4 (the "52" settings) a
# 5-fold on z and a 2-fold in the x-z plane at -x / +x
_POLY = {"T": ([((0, 0, 1), 120), ((0, 0.816496581, 0.577350269), 180)], 12),
         "O": ([((0, 0, 1), 90), ((1, 1, 1), 120)], 24),
         "I": ([((0, 0, 1), 180), ((0.525731112, 0, 0.850650808), 72)], 60)}
_POLY["I2"] = _POLY["I"]
_POLY["I1"] = ([((1, 0, 0), 180), ((0.850650808, 0, 0.525731112), 72)], 60)
_POLY["I3"] = ([((0, 0, 1), 72), ((-0.525731112, 0, 0.850650808), 180)], 60)
_POLY["I4"] = ([((0, 0, 1), 72), ((0.525731112, 0, 0.850650808), 180)], 60)


def symmetry_ops(sym: str) -> torch.Tensor:
    """Rotation matrices (S, 3, 3) of point group Cn / Dn / T / O / I (RELION axis conventions: Cn about z, the D
    2-fold about x; T, O, I (I2), I1, I3 and I4 as in _POLY)."""
    sym = sym.upper().strip()
    if sym in _POLY:
        gens, order = _POLY[sym]
        if sym not in _OPS_CACHE:
            _OPS_CACHE[sym] = _close_group([_axis_rot(a, d) for a, d in gens], order)
        return _OPS_CACHE[sym].clone()
    kind, n = sym[0], int(sym[1:] or 1) if sym[1:].isdigit() or not sym[1:] else -1
    if kind not in "CD" or n < 1:
        raise ValueError(f"symmetry {sym!r} not supported (Cn, Dn, T, O, I, I1 - I4)")
    ops = [rotz(torch.tensor([360.0 * i / n]))[0] for i in range(n)]
    if kind == "D":
        flip = torch.diag(torch.tensor([1.0, -1.0, -1.0]))  # 2-fold about x
        ops += [o @ flip for o in ops]
    return torch.stack(ops)


_OPS_CACHE: dict = {}


# --------------------------------------------------------------------------- Fourier volume
_SHELLS: dict = {}
_SHELL_COUNTS: dict = {}


def _shells_at(G: int, pad: int, dev, z0: int, z1: int, x0: int = 0, x1: int | None = None,
               half: bool = False) -> torch.Tensor:
    """_shells' values for planes z0..z1 (and x0..x1) of the centred G^3 grid (half: of the x >= 0 half grid
    (G, G, G // 2), x from 0 - acc_shells'), made on the spot: the same numbers in slabs, without the G^3 int32 cache
    (1.5 GB at G 720) and its transients."""
    r = (torch.arange(G, device=dev, dtype=torch.float32) - G // 2) ** 2
    x1 = (G // 2 if half else G) if x1 is None else x1
    rx = r[G // 2 + x0:G // 2 + x1] if half else r[x0:x1]
    return torch.round(torch.sqrt(r[z0:z1, None, None] + r[None, :, None] + rx[None, None, :]) / pad).int()


def _shell_power(v: "Volume", n: int) -> torch.Tensor:
    """Mean power per shell (n shells, cycles / box b) of a volume's spectrum, in slabs of z."""
    G, wd = v.G, gpu.wide(v.dev)
    P = torch.zeros(n, device=v.dev, dtype=wd)
    C = torch.zeros(n, device=v.dev, dtype=wd)
    s = gpu.limit_batch(v.dev, max(1, int(16e6 // (G * G))), G * G * 16)
    for z0 in range(0, G, s):
        z1 = min(G, z0 + s)
        sh = _shells_at(G, v.pad, v.dev, z0, z1).long().flatten()
        p = (v.ft[0, z0:z1].to(wd) ** 2 + v.ft[1, z0:z1].to(wd) ** 2).flatten()
        k_ = sh < n
        P.index_add_(0, sh[k_], p[k_])
        C.index_add_(0, sh[k_], torch.ones_like(p[k_]))
    return P / C.clamp_min(1)


def match_class_power(refs, live, b: int, cap: float = 10.0) -> list:
    """refs[m] = [half 0, half 1] Volumes of model m: for each half, every live model's spectrum scaled per shell (b // 2
    + 1 shells) to the geometric mean of the live models' power in that shell of that half (phases unchanged; a shell a
    model has no power in stays empty; factors at most cap). Only one half's maps enter each half's factors. Returns
    the factors [[per half] per live model] (float32 tensors), for the record and tests."""
    live = [m for m in live if len(refs[m]) == 2]
    out = [[None, None] for _ in live]
    if len(live) < 2:
        return out
    for h in (0, 1):
        pw = [_shell_power(refs[m][h], b // 2 + 1) for m in live]
        has = torch.stack([p > 1e-30 for p in pw]).all(0)       # (a shell past one model's band: not matched there)
        gm = torch.stack([p.clamp_min(1e-30).log() for p in pw]).mean(0).exp()
        for i, m in enumerate(live):
            f = torch.where(has, (gm / pw[i].clamp_min(1e-30)).sqrt(), (pw[i] > 1e-30).to(gm.dtype)).clamp(max=cap)
            refs[m][h].filter_shells(f.float())
            out[i][h] = f.float()
    return out


def drop_shells():
    """_shells' cached grids dropped (made again when asked for): on an out-of-memory fallback, so the pad-2 grid
    (G^3 int32: 4 GiB at box 512) is not held into the pad-1 retry."""
    _SHELLS.clear()
    _SHELL_COUNTS.clear()


def _shells(G: int, pad: int, dev) -> torch.Tensor:
    """Cached int32 shell index (cycles per unpadded box) of a centred G^3 grid (int64 would cost 8 bytes/voxel)."""
    key = (G, pad, str(dev))
    g = _SHELLS.get(key)            # (one read: drop_shells on another thread may clear the dict between two)
    if g is None:
        r = (torch.arange(G, device=dev, dtype=torch.float32) - G // 2) ** 2
        g = _SHELLS[key] = torch.round(torch.sqrt(r[:, None, None] + r[None, :, None] + r[None, None, :]) / pad).int()
    return g


def _smooth(n: int) -> bool:
    """n has no prime factor above 7 (a fast FFT length)."""
    for f in (2, 3, 5, 7):
        while n % f == 0:
            n //= f
    return n == 1


def grid_size(b: int, pad: float) -> int:
    """The padded grid G of a Volume of box b at padding pad: pad x b for an integer pad (as always: pad 1 and 2 are
    unchanged); for a fractional pad (1.5) the smallest even 2-3-5-7 size >= pad x b (box 384 / 448 / 512 at 1.5:
    576 / 672 / 768 exactly). Idempotent: grid_size(b, grid_size(b, p) / b) is the same G (Volume.on, copies)."""
    if float(pad).is_integer():
        return int(pad) * b
    n = max(b, math.ceil(pad * b - 1e-6))
    n += n % 2
    while not _smooth(n):
        n += 2
    return n


# Volume.solve's slab of x (voxels): each slab's temporaries (the shells, the weights, the quotient and its mirror) are
# ~10 slab-sized arrays - at 32M (the earlier slab) 1.3 GB beside the two half maps at box 360, the solve's peak. Every
# voxel is computed by itself, so the slab size changes no number (tests/test_volume_memory.py)
SOLVE_SLAB = 8e6


@dataclass
class _ReferenceWindow:
    cube: torch.Tensor
    source: torch.Tensor
    lowpass_args: tuple | None
    checked_map: torch.Tensor | None


class Volume:
    """A 3D spectrum on a 2x zero-padded, centred grid, in the units of the 2D particle spectra (box b): the
    central slice at orientation A, times the centring phase, is the projection's rfft2 (norm="forward").
    Memory: the spectrum is 64 b^3 bytes; the insert() accumulators (another 96 b^3) exist only on volumes that
    receive data. Other paddings: pad 1 (G = b), or a fractional pad (1.5: G = grid_size(b, 1.5), even and 2-3-5-7;
    8 G^3 bytes the spectrum, 6 G^3 the accumulators) - every operation works in pad = G / b.
    Projection error against a direct DFT (gridding-corrected, below 0.9 Nyquist, box 48, atoms to 0.3 x the box;
    scripts/projection_accuracy.py): pad 1 / 1.25 / 1.5 / 1.75 / 2 9.3 / 5.5 / 3.7 / 2.7 / 2.1 %; it grows with the
    particle's extent in the box (atoms within 0.15 / 0.25 / 0.35 / 0.45 x the box, box 40: pad 1 2.0 / 7.7 / 18.8 /
    36.5 %, 1.5 0.9 / 3.2 / 7.3 / 13.2 %, 2 0.5 / 1.8 / 3.9 / 7.0 %) - the interpolation's aliasing is the periodic
    copies of the map, so a particle small in its box (large boxes, chosen for CTF delocalisation) loses little at
    pad 1. At pad 1.5 those copies fold half a box away (to the image's edges, outside the particle), at 1 and 2 onto
    it."""

    _CHUNK_POINTS = 4_000_000

    def __init__(self, b: int, dev, pad: int = 2, ft: torch.Tensor | None = None, pre: bool = False,
                 grid_correct: bool = False, spectrum: bool = True):
        """spectrum=False (and no ft): no spectrum yet - a volume that only receives insertions (another GPU's share
        of a back-projection), its spectrum made by solve(); a zero spectrum is 64 b^3 bytes (3 GB at box 360)."""
        if float(pad).is_integer() and (int(pad) * b) % 2:
            # an odd padded grid (pad 1, odd box; a fractional pad's grid is always even): the half-grid accumulators (G // 2 columns), the Friedel mirror and the
            # fftshift indices assume an even G; such a volume is made at pad 2 (odd boxes are rare: a map's own box in
            # Projections, an odd TomoExtract crop)
            pad = 2
        G = grid_size(b, pad)
        # pad = G / b exactly (the grid's frequency step per cycle of the box: coordinates k x pad, shells r / pad,
        # the transforms' scale b pad^3); an int for the integer pads, so pad 1 and 2 are computed as before
        self.b, self.pad, self.G, self.dev = b, (int(pad) if float(pad).is_integer() else G / b), G, dev
        # gridding correction: trilinear interpolation in the spectrum multiplies the real-space map by sinc^2(x / G)
        # per axis (0.81 at the box edge for pad 2, 0.41 for pad 1), both when projecting (sampling) and when
        # reconstructing (splatting). set_real divides it out beforehand (pre: the spectrum holds the divided map,
        # real() multiplies it back); real() of a reconstruction divides it out. Simulated 96^3 blobs: projection error
        # vs pad 4 10 % -> 3.5 % (pad 2; pad 1 20 %), reconstruction error 7.7 % -> 3.1 % (pad 2), 25 % -> 11 % (pad 1).
        # Off by default (ab initio, its low-resolution stages: the test object's wrong-basin rate went up with it);
        # the high-resolution refinements turn it on (refine_particles(grid_correct=True)).
        self.grid_correct = grid_correct
        self.pre = pre
        self.mag = None             # 2x2 magnification (optics.py): the volume is sampled at M (kx, ky) of each image
                                    # frequency (anisotropic magnification); the image-centring phase stays on k
        # real, imag channels; index = frequency + G/2
        self.ft = (torch.zeros((2, G, G, G), device=dev) if spectrum else None) if ft is None else ft
        self.cl = False             # set_real writes the spectrum in the projection layout (projection_layout)
        self.acc = None             # insert() accumulators (G G G/2, 3): numerator (re, im) and weight (den)
        self.nch = 3                # (4: also the noise variance per unit noise power, sum of each point's squared
        #                             value weight x trilinear weight^2 - ref_denmod's noise groups; refdenmod.combine_groups)
        self._mcache = []           # (mask, its masked frequencies) for the last few masks (_masked)
        self._kcache = {}           # kmax (or a ring (lo, hi)) -> frequency mask of insert()
        fy, fx = freqs(b, dev)
        self.fy, self.fx = fy, fx
        # the image-centring phase exp(-2 pi i k c / b) with the centre c = b // 2 (the images' and the maps' centre):
        # (-1)^(kx + ky) for an even box (the fused kernels take this real checker); for an odd box the checker times
        # cres = exp(i pi (kx + ky) / b) - without it every projection of an odd box was half a pixel off in x and y
        # and its back-projection likewise (a 17^3 Gaussian's projection 31 % off in relative L2)
        self.checker = (1 - 2 * ((fy[:, None].long() + fx[None, :].long()) % 2)).float()
        self.cres = None if b % 2 == 0 else \
            torch.polar(torch.ones_like(self.checker), math.pi * (fy[:, None] + fx[None, :]) / b)
        # insert(): the kx = 0 column of a half spectrum holds each frequency and its Friedel mate, which insertion adds
        # once more (the mates of every point, implicitly): half weight there, so every frequency counts once (it
        # counted twice; checked against a full-spectrum insertion, tests/test_wpa_reconstruction.py)
        self.hw = torch.where(fx == 0, 0.5, 1.0)[None, :].expand(b, -1)
        self.kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)

    @property
    def ft(self):
        """Mutable full spectrum. Expand a reference window or compact solve on first direct access."""
        if self._window is not None:
            window = self._window
            try:
                self.set_real(window.source)
                if window.lowpass_args is not None:
                    lowpass(self, *window.lowpass_args)
            except Exception:
                # A smaller batch can retry without losing the reference.
                self._window, self._ft = window, None
                raise
        if self._half is not None:
            try:
                self.ft = splat.friedel(self._half, rows=self._row_offsets)
            except Exception as e:
                gpu.kernel_fallback("expand solved spectrum", e)
                G, H = self.G, self.G // 2
                out = self._half.new_empty((2, G, G, G))
                if self._row_offsets is None:
                    out[..., H:] = self._half
                else:
                    # Unpack one plane at a time on the fallback path.
                    starts = self._row_offsets
                    x = torch.arange(H, device=out.device)
                    for z in range(G):
                        rows = starts[z * G:(z + 1) * G + 1]
                        ix = rows[:-1, None] + x
                        vals = self._half[:, ix.clamp_max(self._half.shape[1] - 1)]
                        out[:, z, :, H:] = torch.where(ix < rows[1:, None], vals, 0.)
                out[..., 0] = 0
                step = max(1, int(SOLVE_SLAB // (G * G)))
                for lo in range(1, H, step):
                    hi = min(H, lo + step)
                    src = out[..., H + lo:H + hi].permute(1, 2, 3, 0)
                    dst = out[..., H - hi + 1:H - lo + 1]
                    dst.copy_(self._mirror_yz(src).flip(2).permute(3, 0, 1, 2))
                    dst[1].neg_()
                self.ft = out
        return self._ft

    @ft.setter
    def ft(self, value: torch.Tensor | None) -> None:
        self._ft, self._half, self._window = value, None, None
        self._row_offsets = self._row_width = None

    def has_spectrum(self) -> bool:
        return self._ft is not None or self._half is not None or self._window is not None

    @property
    def centre_phase(self) -> torch.Tensor:
        """(b, b//2+1): an image's spectrum = the central slice times this (real for an even box, complex for odd)."""
        return self.checker if self.cres is None else self.checker * self.cres

    # ---- real space <-> spectrum
    def _kernel(self) -> torch.Tensor:
        """sinc^2(pi x / G) for the b voxels of one axis (x from the centre): the trilinear interpolation's
        real-space factor per axis."""
        x = (torch.arange(self.b, device=self.dev, dtype=torch.float32) - self.b // 2) / self.G
        return torch.special.sinc(x) ** 2

    def _fft_slab(self) -> int:
        # Bound two complex work buffers to about 32 MiB on CPU to improve cache reuse.
        elements = 2 << 20 if torch.device(self.dev).type == "cpu" else 16_000_000
        return max(1, elements // (self.G * self.G))

    @staticmethod
    def _grid_weights(k: torch.Tensor, start: int, count: int) -> torch.Tensor:
        return k[start:start + count, None, None] * k[None, :, None] * k[None, None, :]

    def set_real(self, vol: torch.Tensor):
        """vol: (b, b, b) real map, centre at b/2. The forward transform axis by axis into the padded grid, in slabs
        (at once it held ~4 G^3 complex arrays). The two intermediate transforms are kept inside the spectrum's own
        (real, imag) array, each slab written over the part of it that was just read (axis 2: [:, i, :b, :], axis 1:
        [:, i, :, :], axis 0 writes slab j of axis 1 after reading it): the peak is the spectrum plus slabs (8 G^3 +
        ~0.5 GB), not the spectrum plus a b G^2 and a b^2 G complex array (pad 2: 64 + 32 b^3 bytes - a Polish at a
        488 box ran out of memory building its second half map). The same transforms of the same numbers: the same
        spectrum."""
        b, G, dev = self.b, self.G, self.dev
        vol = vol.to(dev).float()
        fuse = True
        factors = None
        if self.grid_correct:
            k = self._kernel()
            # Only large cubes made the full pre-corrected input the peak.
            if (b >= 400 and vol.shape == (b, b, b) and vol.is_contiguous() and not vol.is_neg()
                    and not vol.requires_grad and splat.enabled(vol)):
                factors = k
            else:
                vol = vol / (k[:, None, None] * k[None, :, None] * k[None, None, :])
        s = gpu.limit_batch(dev, self._fft_slab(), G * G * 24)
        self.ft = None
        ft = torch.empty((1, 2, G, G, G), device=dev, memory_format=torch.channels_last_3d)[0] if self.cl else \
            torch.empty((2, G, G, G), device=dev)
        # Both layouts expose the same two float components on the last axis.
        dst = ft.movedim(0, -1)

        def prepare(src: torch.Tensor, tmp: torch.Tensor, dim: int, start: int) -> None:
            nonlocal fuse
            # Place nonnegative coordinates first and negative ones last.
            # Only the gap between them is padding. Copy before overwriting src.
            if dim == 2 and factors is not None:
                if fuse:
                    try:
                        splat.corrected_slab(src, factors, tmp, start)
                        return
                    except Exception as e:
                        gpu.kernel_fallback("grid-corrected FFT input", e)
                        fuse = False
                src = src / self._grid_weights(factors, start, len(src))
            buf = tmp if dim == 2 else torch.view_as_real(tmp)
            mid = b // 2
            buf.narrow(dim, 0, b - mid).copy_(src.narrow(dim, mid, b - mid))
            buf.narrow(dim, b - mid, G - b).zero_()
            buf.narrow(dim, G - mid, mid).copy_(src.narrow(dim, 0, mid))

        # cuFFT returns unnormalised values. Fold its FP32 normalisation into the
        # shift copy. The last axis still rounds normalisation before the box scale.
        scale_copy = not vol.requires_grad and gpu.nvidia_arch(dev) is not None

        def axis(src: torch.Tensor, out: torch.Tensor, dim: int, scale: float | None = None, start: int = 0) -> None:
            tmp = torch.empty(out.shape[:3], dtype=torch.complex64, device=dev)
            prepare(src, tmp, dim, start)
            norm = "backward" if scale_copy and scale is None else "forward"
            t = torch.fft.fft(tmp, dim=dim, norm=norm)
            del tmp
            if not scale_copy and scale is not None:
                t.mul_(scale)
            shift = G // 2
            t = torch.view_as_real(t)
            for pos, source, size in ((0, G - shift, shift), (shift, 0, G - shift)):
                src_part = t.narrow(dim, source, size)
                dst_part = out.narrow(dim, pos, size)
                if scale_copy:
                    torch.mul(src_part, 1.0 / G if scale is None else scale, out=dst_part)
                else:
                    dst_part.copy_(src_part)

        for i in range(0, b, s):
            axis(vol[i:i + s], dst[i:min(i + s, b), :b], 2, start=i)
            gpu.finish_mps_batch(dev)
        del vol
        for i in range(0, b, s):
            slab = dst[i:min(i + s, b)]
            axis(slab[:, :b], slab, 1)
            gpu.finish_mps_batch(dev)
        for j in range(0, G, s):
            slab = dst[:, j:j + s]
            axis(slab[:b], slab, 0, b * self.pad ** 3)
            gpu.finish_mps_batch(dev)
        self.ft = ft
        self.pre = self.grid_correct

    def real(self, slab=None, *, shifted_slab=None, _workspace=None) -> torch.Tensor:
        """The real-space map (b^3): the inverse transform done axis by axis, keeping only the central b of each
        axis after its transform, in slabs (the whole padded grid at once held ~4 complex G^3 arrays: 4 GB at box 256,
        out of memory beside a refinement). Axes 0 and 1 are transformed together in slabs of axis 2 (they do not mix
        its columns), so the only full-size intermediate is the (b, b, G) result of both (16 b^3 bytes at pad 2); axis 0
        done first into a (b, G, G) array, as before, held 32 b^3 more (1.5 GB at box 360, the peak of the
        refinement's mask / FSC step and of its final map) for the same transforms of the same numbers.
        slab: kk (spectrum column indices along axis 2) -> those columns as a complex (G, G, len(kk)) array, instead
        of the spectrum's own (merged_real: a map of two spectra without their sum's spectrum).
        shifted_slab(start, width) supplies the same data already in inverse FFT order."""
        b, G, dev = self.b, self.G, self.dev
        if (slab is None and shifted_slab is None and self._window is not None
                and self._window.checked_map is not None):
            return self._window.checked_map.clone()
        support = None
        pack = False
        if slab is None and shifted_slab is None:
            def slab(kk):
                ft = self.ft  # A failed compact kernel expands the spectrum only once.
                return torch.complex(ft[0, :, :, kk], ft[1, :, :, kk])

            if self._half is not None:
                support = self._row_width

                def shifted_slab(start: int, width: int) -> torch.Tensor:
                    return splat.friedel(self._half, start, width, rows=self._row_offsets)
            else:
                ft = self.ft
                pack = (G % 2 == 0 and ft.dtype == torch.float32 and not ft.requires_grad
                        and (G >= 64 if ft.device.type == "cpu" else G >= 256 and gpu.is_gpu(dev)))
        idx = (torch.arange(G, device=dev) + G // 2) % G             # ifftshift as an index
        pack_rows = b >= 256 and gpu.nvidia_arch(dev) is not None
        if not pack_rows:
            c = (torch.arange(b, device=dev) - b // 2) % G
        s = gpu.limit_batch(dev, self._fft_slab(), G * G * 24)
        rows = s
        if shifted_slab is not None and G == 2 * b and b >= 320 and gpu.nvidia_arch(dev):
            # At pad 2 the final axis needs a real b³ output plus a complex
            # (rows,b,G) slab. Spend that space on wider aligned batches
            # for the first two axes (two complex slabs plus a half crop).
            rows = min(rows, 16)
            budget = (b + 4 * rows) // 20
            s = max(s, min(budget, 32)) // 8 * 8
        elif pack and pack_rows and G == 2 * b and b >= 384:
            # Two complex G² slabs per column fit in the original final
            # axis budget of one real b³ map plus a complex (rows,b,G)
            # slab. Align to eight columns and cap final-axis scratch.
            s = min(32, (b + 4 * rows) // 128 * 8)
            rows = min(rows, 12)
        mid = b // 2
        out2 = _workspace
        if out2 is None:
            out2 = torch.empty((b, b, G), dtype=torch.complex64, device=dev)
        for k in range(0, G, s):                                     # axes 0 and 1, slabs of axis 2
            # After ifftshift both signs of these columns are exactly zero.
            # The first two axes never mix columns.
            if support is not None and support <= k and k + s <= G - support + 1:
                out2[:, :, k:k + s].zero_()
                continue
            lo = (k + G // 2) % G
            hi = lo + min(s, G - k)
            if shifted_slab is not None:
                try:
                    x = shifted_slab(k, hi - lo)
                except Exception as e:
                    if slab is None:  # the caller handles a failed streamed transform
                        raise
                    gpu.kernel_fallback("merged Fourier slab", e)
                    shifted_slab = None
                    x = slab(idx[k:k + s]).to(dev)[idx][:, idx]
            elif pack:
                # Each quadrant is a plain slice. Shift both axes while combining
                # channels, without two extra slab gathers or a full-grid roll.
                x = torch.empty((G, G, hi - lo), dtype=torch.complex64, device=dev)
                first, last = slice(None, G // 2), slice(G // 2, None)
                halves = ((first, last), (last, first))
                for z, iz in halves:
                    for y, iy in halves:
                        torch.complex(ft[0, iz, iy, lo:hi], ft[1, iz, iy, lo:hi], out=x[z, y, :G - lo])
                        if hi > G:  # One slab can wrap across the spectral boundary.
                            torch.complex(ft[0, iz, iy, :hi - G], ft[1, iz, iy, :hi - G], out=x[z, y, G - lo:])
            else:
                x = slab(idx[k:k + s]).to(dev)[idx][:, idx]
            x = torch.fft.ifft(x, dim=0, norm="forward")
            if pack_rows:
                # Crop the first axis while packing contiguous rows for the
                # second cuFFT. The transpose back only changes strides.
                rows_first = x.transpose(1, 2)
                x = torch.cat((rows_first[G - mid:], rows_first[:b - mid])).transpose(1, 2)
                del rows_first
            else:
                x = x[c]
            # The centred crop consists of the final mid entries and the
            # first b-mid entries. Write both directly to the next buffer.
            tmp = torch.fft.ifft(x, dim=1, norm="forward")
            out2[:, :mid, k:k + s].copy_(tmp[:, G - mid:])
            out2[:, mid:, k:k + s].copy_(tmp[:, :b - mid])
            del x, tmp
            gpu.finish_mps_batch(dev)
        v = torch.empty((b, b, b), device=dev)
        if (self.grid_correct and G == 2 * b and 256 <= b <= 1024 and gpu.sm80_or_newer(dev)
                and not out2.requires_grad and splat.enabled(out2)):
            # The reference loop overwrites every slab, even after a partial launch.
            with gpu.optional_kernel("inverse crop"):
                k = self._kernel()
                for i in range(0, b, rows):
                    tmp = torch.fft.ifft(out2[i:i + rows], dim=2, norm="forward")
                    splat.inverse_crop(tmp, v[i:i + rows], k, i, self.pre)
                    del tmp
                return v
        for i in range(0, b, rows):                                  # axis 2
            tmp = torch.fft.ifft(out2[i:i + rows], dim=2, norm="forward").real
            v[i:i + rows, :, :mid].copy_(tmp[:, :, G - mid:])
            v[i:i + rows, :, mid:].copy_(tmp[:, :, :b - mid])
            del tmp
            gpu.finish_mps_batch(dev)
        del out2
        v /= (b * self.pad ** 3)
        if self.grid_correct:
            k = self._kernel()
            # Undo set_real's pre-correction, or divide out the splatting factor.
            step = rows if v.device.type == "cpu" else b
            correct = torch.Tensor.mul_ if self.pre else torch.Tensor.div_
            for start in range(0, b, step):
                correct(v[start:start + step], self._grid_weights(k, start, step))
        return v

    def shell_index(self) -> torch.Tensor:
        return _shells(self.G, self.pad, self.dev)

    def projection_layout(self) -> "Volume":
        """The spectrum's real and imaginary parts interleaved in memory (channels-last, same values and shape): its
        projections read each trilinear corner's two numbers together, ~25 % faster at pad 2 (box 360 on an RTX 5090:
        0.0105 -> 0.0078 ms per projection at k <= 135). For volumes that are mainly projected (refinement
        references); every other operation works on it as before, and set_real keeps it (no copy is made then).
        Returns itself."""
        self.cl = True
        if self.ft is not None and self.ft.dim() == 4 and self.ft.stride(0) != 1:
            self.ft = self.ft[None].contiguous(memory_format=torch.channels_last_3d)[0]
        return self

    # ---- slices
    def _masked(self, keep: torch.Tensor):
        """The frequencies of the boolean mask keep (b, bh): (flat indices, kx, ky, checker, half weight, count, cres -
        the odd box's residual centring phase there, None for an even box), cached per mask object (boolean indexing
        waits for the GPU; refinements use one mask for thousands of calls)."""
        for k_, v_ in self._mcache:
            if k_ is keep:
                return v_
        flat = torch.nonzero(keep.reshape(-1).to(self.dev)).squeeze(1)
        kx = self.fx[None, :].expand(len(self.fy), -1).reshape(-1)[flat]
        ky = self.fy[:, None].expand(-1, len(self.fx)).reshape(-1)[flat]
        v_ = (flat, kx, ky, self.checker.reshape(-1)[flat], self.hw.reshape(-1)[flat], len(flat),
              None if self.cres is None else self.cres.reshape(-1)[flat])
        self._mcache = [(keep, v_)] + self._mcache[:3]
        return v_

    def _coords(self, A: torch.Tensor, keep: torch.Tensor | None = None, kz: torch.Tensor | None = None):
        """Grid coordinates (x, y, z) of the 2D half-plane frequencies at orientations A: (n, b, bh, 3), or
        (n, P, 3) for the frequencies selected by the boolean mask keep (b, bh). kz (with keep: (P,), the selected
        frequencies' own values): each frequency lifted off the central plane by kz (cycles / box) along the beam,
        A^T (kx, ky, kz) - the curved Ewald sphere (insert(kz=))."""
        fy, fx = self.fy, self.fx
        At = A.to(self.dev).transpose(1, 2)            # columns: volume axes in image coordinates
        if keep is None:
            kx, ky = fx[None, None, :, None], fy[None, :, None, None]
            if self.mag is not None:
                M = self.mag
                kx, ky = M[0, 0] * kx + M[0, 1] * ky, M[1, 0] * kx + M[1, 1] * ky
            q = kx * At[:, None, None, :, 0] + ky * At[:, None, None, :, 1]   # A^T (kx, ky, 0)
            if kz is not None:
                q = q + kz.to(self.dev)[None, :, :, None] * At[:, None, None, :, 2]
        else:
            _, kx, ky = self._masked(keep)[:3]
            kx, ky = kx[None, :, None], ky[None, :, None]
            if self.mag is not None:
                M = self.mag
                kx, ky = M[0, 0] * kx + M[0, 1] * ky, M[1, 0] * kx + M[1, 1] * ky
            q = kx * At[:, None, :, 0] + ky * At[:, None, :, 1]
            if kz is not None:
                q = q + kz[None, :, None] * At[:, None, :, 2]
        return q * self.pad

    def _stream_reference(
        self, source: torch.Tensor, k_max: float | None = None, res_a: float | None = None,
        box_a: float | None = None,
    ) -> torch.Tensor | None:
        """Make a projection window and the full low-pass validation map together.

        Transform x once. For each x slab, finish the other two axes,
        keep the central cube and immediately invert all frequencies.
        The full G³ spectrum is never resident. A later wider request
        still uses the original source and filter via the ft property.
        With k_max=None only the filtered real map is needed. A zero
        radius masks all projection stores in filter_slab. With res_a=None
        only the unfiltered projection window is needed after masking.
        """
        b, G, dev = self.b, self.G, self.dev
        radius = 0 if k_max is None else math.ceil(k_max * self.pad) + 3
        if (self.pad != 2 or b % 2 or not 384 <= b <= 512 or 2 * radius > G * 0.8
                or not self.cl or source.requires_grad or source.is_neg()
                or source.dtype != torch.float32 or not source.is_contiguous() or source.shape != (b, b, b)
                or torch.are_deterministic_algorithms_enabled() or not splat.enabled(source, score=True)
                or not gpu.sm80_or_newer(dev)):
            return None

        cube = source.new_empty((2 * radius,) * 3, dtype=torch.complex64)
        rows = source.new_empty((b, b, G), dtype=torch.complex64)
        factors = self._kernel() if self.grid_correct else None
        mid = b // 2
        step = int(16e6 // (G * G))
        for i in range(0, b, step):
            src = source[i:i + step]
            tmp = torch.empty_like(rows[i:i + step])
            if factors is not None:
                splat.corrected_slab(src, factors, tmp, i)
            else:
                tmp[:, :, :mid].copy_(src[:, :, mid:])
                tmp[:, :, mid:G - mid].zero_()
                tmp[:, :, G - mid:].copy_(src[:, :, :mid])
            torch.mul(torch.fft.fft(tmp, dim=2), 1. / G, out=rows[i:i + step])
            del tmp
        weights = source.new_ones(G) if res_a is None else _lowpass_weights(self, res_a, box_a).roll(G // 2)

        def filtered(start: int, width: int) -> torch.Tensor:
            # Keep x in inverse FFT order. Centre the spatial inputs on
            # y and z independently, preserving set_real's FP32 rounding.
            x = rows[:, :, start:start + width]
            y = x.new_empty((b, G, width))
            y[:, :mid].copy_(x[:, mid:])
            y[:, mid:G - mid].zero_()
            y[:, G - mid:].copy_(x[:, :mid])
            t = torch.fft.fft(y, dim=1)
            del y
            z = x.new_empty((G, G, width))
            torch.mul(t[mid:], 1. / G, out=z[:mid])
            z[mid:G - mid].zero_()
            torch.mul(t[:mid], 1. / G, out=z[G - mid:])
            del t
            ft = torch.fft.fft(z, dim=0, norm="forward").contiguous()
            splat.filter_slab(ft, weights, cube, start, b * self.pad ** 3)
            return ft

        self.pre = self.grid_correct
        if res_a is None:
            # Only x columns in [-radius, radius) can contribute to the cube.
            # Use narrower slabs when the retained cube already exceeds
            # the (b,b,G) complex workspace. Otherwise cap slabs at 192 MiB.
            width = 8 if cube.numel() > rows.numel() else 24
            for start, end in ((0, radius), (G - radius, G)):
                for k in range(start, end, width):
                    filtered(k, min(width, end - k))
            checked = args = None
        else:
            # Each forward slab is consumed before real writes that same range.
            checked = self.real(shifted_slab=filtered, _workspace=rows)
            args = (res_a, box_a)
        if radius:
            self._window = _ReferenceWindow(torch.view_as_real(cube).movedim(-1, 0), source, args, None)
        return checked

    def _window_reference(
        self, source: torch.Tensor, k_max: float, lowpass_args: tuple | None = None,
        checked_map: torch.Tensor | None = None,
    ) -> None:
        """Keep the central cube for alignment and the exact input for any full-grid read."""
        if (self.G < 384 or self.G % 2 or self.pad != 2 or not self.cl or source.requires_grad
                or gpu.nvidia_arch(self.dev) is None or not splat.enabled(self.ft, score=True)):
            return
        # Include both trilinear neighbours and room for roundoff in rotations.
        radius = math.ceil(k_max * self.pad) + 3
        if radius * 2 > self.G * 0.8:
            return
        start = self.G // 2 - radius
        core = slice(start, self.G - start)
        try:
            cube = self.ft[:, core, core, core].movedim(0, -1).contiguous().movedim(-1, 0)
        except gpu.OutOfMemoryError:
            return
        self._window = _ReferenceWindow(cube, source, lowpass_args, checked_map)
        self._ft = None

    def _projection_storage(self) -> torch.Tensor | None:
        return self._window.cube if self._window is not None else self.ft

    def _window_grid(self, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor) -> tuple[torch.Tensor, int] | None:
        """Bound each rotated component by the frequency norm times its matrix column norm."""
        if self._window is not None and len(kx) and A.numel():
            cube = self._window.cube
            limit = cube.shape[-1] // 2 - 2
            norms = A[..., :2, :].float().square().sum(-2)
            if bool((kx.square() + ky.square()).amax() * norms.amax() <= limit ** 2):
                return cube, (self.G - cube.shape[-1]) // 2
        return None

    def _projection_grid(self, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor) -> tuple[torch.Tensor, int]:
        return self._window_grid(A, kx, ky) or (self.ft, 0)

    def score_local(self, A: torch.Tensor, keep: torch.Tensor, rows: torch.Tensor, q: torch.Tensor, c2: torch.Tensor,
                    ex: torch.Tensor, ey: torch.Tensor, checked=None):
        """refine_particles' local-search scores of rows (R,) at orientations A (R, J, 3, 3) without the slices in
        memory (splat.score): cross (R, J, 9) = Re sum_p P q ex^ax ey^ay over the 3 x 3 shift grid, power (R, J) =
        sum_p |P|^2 c2, P the slice at the frequencies of keep; q, c2 (n, P) per particle of the batch."""
        kx, ky, chk = self._kxy(keep)
        cr = self._masked(keep)[6]
        if cr is not None:                               # odd box: the residual centring phase on the particle side
            q = q * cr
        # Keep a single small permutation per reference. Reordering the FP32
        # sums can change the final bits, so preserve the original reduction
        # when deterministic algorithms are requested.
        order = None
        if (len(kx) >= 4096 and len(rows) * A.shape[1] >= 1024 and self._projection_storage().dtype == torch.float32
                and not torch.are_deterministic_algorithms_enabled() and gpu.nvidia_arch(self.dev) is not None):
            flat = self._masked(keep)[0]
            order = self._tile_order(flat, keep.shape[1])
        A = A.to(self.dev)
        ft, origin = checked or self._projection_grid(A, kx, ky)
        return splat.score(ft, A, rows.to(self.dev).long(), q, c2, kx, ky, chk, ex, ey,
                           order=order, origin=origin)

    def soft_moments(self, A, keep, weights, phases, best_j, checked=None):
        """Posterior mean, expected power and best slice without storing every candidate's projection.
        The caller checks kernel availability (the same devices and spectrum layout as score_local)."""
        kx, ky, chk = self._kxy(keep)
        ft, origin = checked or self._projection_grid(A, kx, ky)
        mean, power, best = splat.soft_moments(ft, A, weights, phases, best_j, kx, ky, chk, origin=origin)
        if self.cres is not None:
            cr = self._masked(keep)[6]
            mean, power, best = mean * cr, power * cr.abs().square(), best * cr
        return mean, power, best

    def _kxy(self, keep: torch.Tensor | None):
        """The 2D frequencies of keep (all of the half plane: None) as the fused kernels take them: (kx, ky) times the
        padding, after the magnification, and the checkerboard."""
        if keep is None:
            kx = self.fx[None, :].expand(len(self.fy), -1).reshape(-1)
            ky = self.fy[:, None].expand(-1, len(self.fx)).reshape(-1)
            chk = self.checker.reshape(-1)
        else:
            _, kx, ky, chk = self._masked(keep)[:4]
        if self.mag is not None:
            M = self.mag
            kx, ky = M[0, 0] * kx + M[0, 1] * ky, M[1, 0] * kx + M[1, 1] * ky
        return kx * self.pad, ky * self.pad, chk

    def _cpu_project(self, A: torch.Tensor, keep: torch.Tensor | None) -> torch.Tensor | None:
        """A direct two-channel slice, without the per-point coordinate and sampling tensors."""
        ft = self.ft
        if (ft is None or ft.device.type != "cpu" or ft.dtype != torch.float32 or ft.requires_grad or ft.is_neg()
                or self.pad not in (1, 2) or self.G > 1024 or self.cres is not None or self.mag is not None
                or A.dtype != torch.float32 or A.requires_grad or A.is_neg() or A.shape[1:] != (3, 3)):
            return None
        channels_last = ft.stride(0) == 1
        data = ft.movedim(0, -1) if channels_last else ft
        if not data.is_contiguous():
            return None
        kx, ky, checker = self._kxy(keep)
        if len(A) * len(kx) < 16384 or kx.dtype != torch.float32 or ky.dtype != torch.float32:
            return None
        out = torch.empty((len(A), len(kx), 2), dtype=torch.float32, device="cpu")
        if not _cpu.project(data.numpy(), A.contiguous().numpy(), kx.contiguous().numpy(),
                                ky.contiguous().numpy(), checker.contiguous().numpy(), out.numpy(),
                                self.G, channels_last, torch.get_num_threads()):
            return None
        result = torch.view_as_complex(out)
        return result if keep is not None else result.reshape(len(A), self.b, self.b // 2 + 1)

    def project(self, A: torch.Tensor, keep: torch.Tensor | None = None, kz: torch.Tensor | None = None,
                *, _checked=None) -> torch.Tensor:
        """Projection spectra at orientations A (n, 3, 3): (n, b, b//2+1), or (n, P) for the frequencies in keep.
        Chunked so that a few million points are sampled at a time (the fused kernel of splat.py: all at once). kz
        ((b, bh), or (P,) with keep; cycles / box): each frequency sampled off the central plane by kz along the beam -
        a cap of the Ewald sphere (_coords; the torch path). Only pass _checked for a subset of the same
        angles and frequencies already bounded by _local_window_grid."""
        ft = self._projection_storage()
        if (kz is None and ft is not None and ft.dtype == torch.float32
                and not (ft.requires_grad or A.requires_grad) and splat.enabled(ft)):
            try:
                kx, ky, chk = self._kxy(keep)
                A = A.to(self.dev)
                ft, origin = _checked or self._projection_grid(A, kx, ky)
                out = splat.project(ft, A, kx, ky, chk, origin=origin)
                if self.cres is not None:
                    out = out * (self.cres.reshape(-1) if keep is None else self._masked(keep)[6])
                return out if keep is not None else out.reshape(len(A), self.b, self.b // 2 + 1)
            except Exception as e:     # noqa: BLE001 - the torch path from now on
                # out of memory (gpu.is_oom: the allocator's error or the RuntimeError a kernel's launcher raises) is
                # not a kernel failure: the caller takes less, with the same kernel (the torch path needs more)
                if gpu.is_oom(e):
                    raise
                splat.disable(e)
                print(f"[3d] fused projection kernel unavailable ({e}): torch path", flush=True)
        if _cpu is not None and A.device.type == "cpu" and kz is None:
            direct = self._cpu_project(A, keep)
            if direct is not None:
                return direct
        out = []
        G = self.G
        if keep is None:
            P, chk = self.b * (self.b // 2 + 1), self.centre_phase
        else:
            _, _, _, chk, _, P, cr = self._masked(keep)
            chk = chk if cr is None else chk * cr
        chunk = max(1, self._CHUNK_POINTS // max(P, 1))
        for i in range(0, len(A), chunk):
            q = self._coords(A[i:i + chunk], keep, kz)
            g = ((q + G // 2 + 0.5) / G * 2 - 1).reshape(1, len(q), -1, 1, 3)
            s = grid_sample_1(self.ft, g)
            out.append(torch.complex(s[0], s[1]).reshape(q.shape[:-1]) * chk)
            gpu.finish_mps_batch(self.dev)
        if not out:
            shape = (0, self.b, self.b // 2 + 1) if keep is None else (0, P)
            return torch.zeros(shape, dtype=torch.complex64, device=self.dev)
        return torch.cat(out)

    # ---- reconstruction accumulators: the x >= 0 half of the grid only (RELION's layout). An image point at q with
    # q_x < 0 goes in as its Friedel mate (-q, conj); the x = 0 plane then gets the mates of its own points once
    # (_finish), and solve() writes the full grid with the x < 0 half as the conjugate mirror. Half the memory of
    # full-grid accumulators and half the splatting (each point once, not with its mate). One (G G H, 3) array (num re,
    # num im, den): each trilinear corner is one index_add_ of all three.
    @property
    def num(self):
        return None if self.acc is None else self.acc[:, :2]

    @property
    def den(self):
        return None if self.acc is None else self.acc[:, 2]

    @property
    def var(self):
        """(nch 4) per grid point the sum of every inserted point's squared value weight x its trilinear weight^2: the
        numerator's noise variance per unit noise power of the images when the inserted points are independent (one
        image coefficient inserted more than once - marginalised supports, side bands, symmetry copies - is correlated
        and counted as if it were not: refdenmod.combine_groups)."""
        return None if self.acc is None or self.nch < 4 else self.acc[:, 3]

    def _acc(self):
        if self.acc is None:
            G, H = self.G, self.G // 2
            self.acc = torch.zeros((G * G * H, self.nch), device=self.dev)
            self._open = False                  # points inserted since the x = 0 plane was completed

    def insert(self, x: torch.Tensor, w: torch.Tensor, A: torch.Tensor, kmax: float, ops: torch.Tensor | None = None,
               kz: torch.Tensor | None = None, v2: torch.Tensor | None = None):
        """Accumulate spectra x (n, b, bh) (already CTF-multiplied: x*ctf) with weights w (n, b, bh) (e.g. ctf^2)
        at orientations A, trilinear (with their Friedel mates, implicitly); frequencies beyond kmax (cycles/box) are
        skipped. ops: symmetry operators S (each image is also inserted at A @ S). Chunked to ~4M points per pass.
        kz (b, bh): every frequency inserted off the central plane by kz (cycles / box) along the beam (one Ewald
        sphere side band, reconstruct.backproject(ewald=)); None: the plane. v2 (n, b, bh; nch 4 only): each point's
        squared value weight |x / image|^2 (the noise variance it carries per unit noise power), added with the
        trilinear weight squared."""
        self._acc()
        keep = self._band(kmax)
        if self._masked(keep)[5] == 0:          # (a ring without frequencies)
            return
        if self.nch > 3 and v2 is None:
            raise ValueError("a noise-variance Volume (nch 4) needs each point's squared value weight (v2)")
        v2 = v2 if self.nch > 3 else None
        kzf = None if kz is None else kz.to(self.dev).reshape(-1)[self._masked(keep)[0]].float()
        if self._insert_fused(x, w, A, keep, ops, kzf, v2):
            return
        if ops is not None and len(ops) > 1:
            S = len(ops)
            A = (A[:, None] @ ops[None]).reshape(-1, 3, 3)
            x, w = x.repeat_interleave(S, 0), w.repeat_interleave(S, 0)
            v2 = None if v2 is None else v2.repeat_interleave(S, 0)
        P = self._masked(keep)[5]
        chunk = max(1, 4_000_000 // max(P, 1))
        for i in range(0, len(A), chunk):
            self._insert(x[i:i + chunk], w[i:i + chunk], A[i:i + chunk], keep, kzf,
                         None if v2 is None else v2[i:i + chunk])
            gpu.finish_mps_batch(self.dev)
        self._open = True

    def insert_support(self, x: torch.Tensor, ctf: torch.Tensor, rows: torch.Tensor, A: torch.Tensor, t: torch.Tensor,
                       wv: torch.Tensor, wd: torch.Tensor, kmax: float, ph: float, ops: torch.Tensor | None = None) -> bool:
        """Particles rows of the batch x (n, b, bh) (images, not shifted) with CTF ctf (n, b, bh), each inserted at the
        K points of its support: x ctf exp(i ph (fx tx + fy ty)) wv_k at rotation A_k (n, K, 3, 3) with shift t_k
        (n, K, 2) A, weight ctf^2 wd_k (wd 0: left out) - K insert() calls of the shifted, weighted images, made by
        splat.py's kernel without them (no image copies, shifts or half-set selections in memory). ops: every point
        also at A_k @ S. False: the kernel is not available here (the caller inserts with insert())."""
        if not splat.enabled(x, scatter=True):
            return False
        if self._masked(self._band(kmax))[5] == 0:     # (a ring without frequencies: nothing to insert)
            return True
        xb, c2, kx, ky, fxk, fyk = self._support_data(x, ctf, kmax)
        G, H = self.G, self.G // 2
        added = False          # once a launch has added to acc, the torch path would insert those operators again
        try:
            for S in ([None] if ops is None or len(ops) < 2 else list(ops.to(self.dev).float())):
                splat.insert_support(self.acc, xb, c2, rows.to(self.dev).long(), A if S is None else A @ S, t, wv, wd,
                                     kx, ky, fxk, fyk, ph, G, H)
                added = True
        except Exception as e:
            # out of memory (gpu.is_oom: the allocator's error, or the RuntimeError the kernel's launcher and cuBLAS
            # raise) is not a kernel failure - A @ S, the launch: the torch path needs more
            if added or gpu.is_oom(e):
                raise
            splat.disable(e)
            print(f"[3d] fused insertion kernel unavailable ({e}): torch path", flush=True)
            return False
        self._open = True
        return True

    def _band(self, kmax):
        """The frequencies insert() takes: |k| <= kmax (cycles / box), or lo < |k| <= hi for kmax = (lo, hi) - a ring
        of shells, so that insertions at kmax lo and then at (lo, hi) are the insertion at hi. Cached per kmax."""
        keep = self._kcache.get(kmax)
        if keep is None:
            keep = (self.kr <= kmax) if not isinstance(kmax, tuple) else ((self.kr > kmax[0]) & (self.kr <= kmax[1]))
            if len(self._kcache) > 8:
                self._kcache.clear()
            self._kcache[kmax] = keep
        return keep

    def _tile_order(self, flat: torch.Tensor, width: int) -> torch.Tensor:
        """Reuse one 8x8 frequency permutation across batches of the same band."""
        cached = getattr(self, "_frequency_order", None)
        if cached is None or cached[0] is not flat or cached[2] != width:
            tile = (flat // (8 * width)) * width + (flat % width) // 8
            order = torch.argsort(tile, stable=True)
            if flat.numel() <= 2**31 - 1:
                order = order.int()
            cached = self._frequency_order = (flat, order, width)
        return cached[1]

    def _support_data(self, x, ctf, kmax, *, spatial=False):
        """Band-limited, centred particle spectra shared by the support insertion kernels."""
        self._acc()
        keep = self._band(kmax)
        flat, fxk, fyk, chk, hwk, _, cr = self._masked(keep)
        kx, ky, _ = self._kxy(keep)
        n = len(x)
        if cr is not None:                                   # odd box: image -> volume frame is conj(centring phase)
            chk = chk * cr.conj()
        if spatial and len(flat) >= 8192:
            # Permute the small index arrays before gathering any particle data.
            order = self._tile_order(flat, keep.shape[1])
            flat, fxk, fyk, chk, hwk, kx, ky = (v.index_select(0, order) for v in (flat, fxk, fyk, chk, hwk, kx, ky))
        if (cr is None and gpu.uses_cuda(x.device) and x.dtype == torch.complex64 and ctf.dtype == torch.float32
                and x.shape == ctf.shape and x.shape[1:] == keep.shape and n * flat.numel() >= (1 << 22)
                and x.device == ctf.device == flat.device and x.is_contiguous() and ctf.is_contiguous()
                and not (x.is_conj() or x.is_neg() or ctf.is_neg() or x.requires_grad or ctf.requires_grad)
                and chk.dtype == hwk.dtype == torch.float32 and not (chk.requires_grad or hwk.requires_grad)
                and gpu.sm80_or_newer(x.device) and splat.enabled(x)):
            with gpu.optional_kernel("support packing"):
                xb, c2 = splat.pack_support(x, ctf, flat, chk, hwk)
                return xb, c2, kx, ky, fxk, fyk
        c = ctf.reshape(n, -1)[:, flat]
        xb = x.reshape(n, -1)[:, flat]
        if (xb.dtype == torch.complex64 and c.dtype == hwk.dtype == torch.float32
                and not (xb.requires_grad or c.requires_grad or chk.requires_grad or hwk.requires_grad)):
            # Both gathers are private copies. Reuse them for the two kernel operands.
            xb.mul_(c).mul_(chk * hwk)
            c2 = c.square_().mul_(hwk)
        else:
            xb = xb * c * (chk * hwk)
            c2 = c.float().square() * hwk
        return xb, c2, kx, ky, fxk, fyk

    def insert_soft(self, x, ctf, rows, A, t, wv, wd, weights, sg, kmax, ph, ops=None) -> bool:
        """Insert packed (particle, rotation) rows, summing their posterior-weighted shifts in the kernel.
        x / ctf are the original batch; rows maps each packed row to its particle. A / t / wv / wd are packed;
        weights (R, Sh) contains the shift posterior, wd includes its sum. False: use the torch path."""
        if not splat.enabled(x, scatter=True):
            return False
        xb, c2, kx, ky, fxk, fyk = self._support_data(x, ctf, kmax, spatial=True)
        phases = torch.exp(1j * ph * (sg[:, 0, None] * fxk + sg[:, 1, None] * fyk))
        added = False
        try:
            for S in ([None] if ops is None or len(ops) < 2 else list(ops.to(self.dev).float())):
                splat.insert_soft(self.acc, xb, c2, rows, A if S is None else A @ S, t, wv, wd,
                                  weights, phases, kx, ky, fxk, fyk, ph, self.G, self.G // 2)
                added = True
        except Exception as e:
            # (out of memory - gpu.is_oom: the allocator's error or the RuntimeError a kernel's launcher raises - is
            # not a kernel failure)
            if added or gpu.is_oom(e):
                raise
            splat.disable(e)
            print(f"[3d] fused soft insertion kernel unavailable ({e}): torch path", flush=True)
            return False
        self._open = True
        return True

    def _insert_fused(self, x, w, A, keep, ops, kz=None, v2=None) -> bool:
        """insert() by splat.py's kernel (each point's 8 corners added in place; every operator of ops without
        copies of the images; kz (P,): insert()'s side-band lift of the kept frequencies). False: not available
        here, the torch path runs."""
        if not splat.enabled(self.acc, scatter=True):
            return False
        G, H = self.G, self.G // 2
        flat, _, _, chk, hwk, P, cr = self._masked(keep)
        kx, ky, _ = self._kxy(keep)
        if cr is not None:
            chk = chk * cr.conj()
        A = A.to(self.dev).float()
        Ss = [None] if ops is None or len(ops) < 2 else list(ops.to(self.dev).float())
        kzp = None if kz is None else kz * self.pad
        if P >= 8192 and len(A) >= 32:
            order = self._tile_order(flat, keep.shape[1])
            flat, kx, ky, chk, hwk = (v.index_select(0, order) for v in (flat, kx, ky, chk, hwk))
            if kzp is not None:
                kzp = kzp.index_select(0, order)
        chunk = max(1, 16_000_000 // max(P, 1))
        added = False          # a failure after any launch added to acc: the torch path would insert those points again
        try:
            for i in range(0, len(A), chunk):
                v = x[i:i + chunk].reshape(-1, x.shape[-2] * x.shape[-1])[:, flat]
                ww = w[i:i + chunk].reshape(-1, w.shape[-2] * w.shape[-1])[:, flat].float()
                if v.dtype == torch.complex64 and hwk.dtype == torch.float32 and chk.dtype in (torch.float32, torch.complex64):
                    # Advanced indexing allocated private copies for this chunk.
                    v.mul_(chk * hwk)
                    ww.mul_(hwk)
                else:
                    v, ww = v * (chk * hwk), ww * hwk
                vv = None if v2 is None else \
                    v2[i:i + chunk].reshape(-1, v2.shape[-2] * v2.shape[-1])[:, flat].float() * hwk
                for S in Ss:
                    splat.insert(self.acc, v, ww, A[i:i + chunk] if S is None else A[i:i + chunk] @ S, kx, ky, G, H, kzp,
                                 v2=vv)
                    added = True
                del v, ww
        except Exception as e:
            # (added - it was i > 0: a failure at the second operator of the first chunk fell back silently; out of
            # memory, gpu.is_oom - the allocator's error, or the RuntimeError the kernel's launcher raises - is not a
            # kernel failure: the torch path needs more)
            if added or gpu.is_oom(e):
                raise
            splat.disable(e)
            print(f"[3d] fused insertion kernel unavailable ({e}): torch path", flush=True)
            return False
        self._open = True
        return True

    def _insert(self, x, w, A, keep, kz=None, v2=None):
        G, H = self.G, self.G // 2
        flat, _, _, chk, hwk, _, cr = self._masked(keep)
        if cr is not None:
            chk = chk * cr.conj()
        q = self._coords(A, keep, kz).reshape(-1, 3)        # (n P, 3)
        v = (x.reshape(len(x), -1)[:, flat] * (chk * hwk)).reshape(-1)
        ww = (w.reshape(len(w), -1)[:, flat] * hwk).float().reshape(-1)
        neg = q[:, 0] < 0                                   # into the x >= 0 half as the Friedel mate
        q = torch.where(neg[:, None], -q, q)
        val = torch.cat([torch.view_as_real(torch.where(neg, v.conj(), v).resolve_conj()), ww[:, None]], 1)  # (nP, 3)
        vv = None if v2 is None else (v2.reshape(len(v2), -1)[:, flat] * hwk).float().reshape(-1)
        del v, ww, neg
        p = q + torch.tensor([0.0, G // 2, G // 2], device=q.device)
        p0 = torch.floor(p)
        f = p - p0
        p0 = p0.long()
        # every point at all 8 corners: an out-of-grid corner adds weight 0 at index 0 (boolean compaction waited for
        # the GPU 16 times per chunk). The per-axis weights, in-grid tests and the base index are made once, not per
        # corner (the same sums; box 360: 0.078 -> 0.057 ms per image at pad 1, 0.112 -> 0.090 at pad 2 on an RTX 5090 -
        # the scattered additions themselves take ~0.06)
        ix0, iy0, iz0 = p0[:, 0], p0[:, 1], p0[:, 2]
        okx = (ix0 < H, ix0 + 1 < H)
        oky = ((iy0 >= 0) & (iy0 < G), (iy0 >= -1) & (iy0 + 1 < G))
        okz = ((iz0 >= 0) & (iz0 < G), (iz0 >= -1) & (iz0 + 1 < G))
        wx, wy, wz = (1 - f[:, 0], f[:, 0]), (1 - f[:, 1], f[:, 1]), (1 - f[:, 2], f[:, 2])
        base = (iz0 * G + iy0) * H + ix0
        del p, p0, f, q
        for dz in (0, 1):
            for dy in (0, 1):
                wzy, okzy = wz[dz] * wy[dy], okz[dz] & oky[dy]
                for dx in (0, 1):
                    ok = okzy & okx[dx]
                    idx = torch.where(ok, base + ((dz * G + dy) * H + dx), 0)
                    wt = torch.where(ok, wzy * wx[dx], 0.0)
                    if vv is None:
                        self.acc.index_add_(0, idx, val * wt[:, None])
                    else:                   # (nch 4: the squared value weight with the trilinear weight squared)
                        self.acc.index_add_(0, idx, torch.cat([val * wt[:, None], (vv * wt * wt)[:, None]], 1))

    @staticmethod
    def _mirror_yz(P: torch.Tensor) -> torch.Tensor:
        """P[(G - z) % G, (G - y) % G] for the leading (z, y) axes: the frequency -k of the centred index."""
        return torch.roll(torch.flip(P, (0, 1)), shifts=(1, 1), dims=(0, 1))

    def _finish(self):
        """Complete the x = 0 plane: a point there also stands for its mate at (0, -y, -z) (conjugate)."""
        if self.acc is None or not self._open:
            return
        G, H = self.G, self.G // 2
        a0 = self.acc.view(G, G, H, self.acc.shape[1])[:, :, 0]
        n0 = a0.clone()
        m0 = self._mirror_yz(n0)
        a0[..., 0] = n0[..., 0] + m0[..., 0]
        a0[..., 1] = n0[..., 1] - m0[..., 1]
        a0[..., 2:] = n0[..., 2:] + m0[..., 2:]
        self._open = False

    def symmetrize(self, ops: torch.Tensor):
        """Symmetrise the accumulators by the point-group operators ops (|S|, 3, 3), in place: each grid point p of
        the half spectrum gets the sum over the operators S (identity included) of the accumulators (numerator and
        weight) at S p - what inserting every image once per operator would give, to interpolation accuracy.

        The x = 0 plane is completed first (_finish). A rotated point with kx < 0 is read at its Friedel mate -S p with
        the numerator conjugated (weight as is); off-grid points are read by trilinear interpolation of the 8 grid
        neighbours, and a neighbour outside the grid (or past the half spectrum's last column) adds nothing. The group
        is closed, so S p and S^T p run over the same points.

        Cost: only grid points within the radius of the accumulators' non-zero entries (+ 2, the reach of a trilinear
        read) are computed - |S p| = |p|, so a point further out reads zeros only; the identity is added as it is. The
        results are kept compactly (the values of the points computed; each slab's indices are found again at
        write-back) and written back at the end, in slabs of z: at most one more copy of the accumulator's values, when
        the data fill the grid."""
        if self.acc is None:
            return
        self._finish()
        ops = ops.to(self.dev, torch.float32).reshape(-1, 3, 3)
        if len(ops) == 0:
            return
        G, H, dev = self.G, self.G // 2, self.dev
        src = self.acc                                    # read only until every slab is done
        eye = torch.eye(3, device=dev)
        rot = [S for S in ops if not bool((S == eye).all())]
        n_id = len(ops) - len(rot)
        fused = (src.shape[1] == 3 and src.is_contiguous() and src.dtype == torch.float32 and not src.requires_grad
                 and not ops.requires_grad and splat.enabled(src))
        if fused and splat.axial_symmetry(src, rot, G, n_id):
            return
        cy = torch.arange(G, device=dev, dtype=torch.float32) - G // 2            # z, y: index i -> frequency i - G/2
        cx = torch.arange(H, device=dev, dtype=torch.float32)                      # x: index j -> kx = j
        half = torch.tensor([0.0, G // 2, G // 2], device=dev)
        nz = max(1, int(4_000_000 // (G * H)))
        a4 = src.view(G, G, H, src.shape[1])
        r2y = cy[None, :, None] ** 2 + cx[None, None, :] ** 2                    # (1, G, H)
        r2max = -1.0
        for z0 in range(0, G, nz):                                                  # radius of the non-zero entries
            nzr = (a4[z0:z0 + nz] != 0).any(-1)
            if bool(nzr.any()):
                r2max = max(r2max, float((cy[z0:z0 + nz, None, None] ** 2 + r2y)[nzr].max()))
        if r2max < 0:
            return                                                                  # all zero: nothing to do
        reach2 = (math.sqrt(r2max) + 2.0) ** 2
        if _SYM_KERNEL_STATE["on"] and SYM_KERNEL and splat.enabled(src):
            # the same sum, point by point in the same order (to float rounding), in one kernel (splat.symmetrize): no per-corner
            # index / value arrays (one accumulator array filled to b / 2 - 1, one GPU: D7 at G 576 3.85 s by the loop
            # below, 0.10 s here; D2 / C4 at G 512 0.66 / 0.03 s; I at G 512 13.6 / 1.6 s)
            try:
                rot_ = torch.stack(rot) if rot else torch.zeros((0, 3, 3), device=dev)
                new_ = splat.symmetrize(src, rot_, n_id, G, H, reach2)
                self.acc.copy_(new_)
                del new_
                return
            except Exception as e:  # noqa: BLE001 - (this kernel not available here: the loop below from now on)
                # out of memory (gpu.is_oom: also the RuntimeError the kernel's launcher raises) is not a kernel
                # failure - the kernel fills a second accumulator array: the loop below for this call only, which
                # computes the points within the data's radius; the kernel stays on
                if not gpu.is_oom(e):
                    _SYM_KERNEL_STATE["on"] = False
                    gpu.kernel_fallback("symmetrisation by resampling (splat.symmetrize)", e)

        def slab(z0):                                                               # the slab's points within reach
            inside = (cy[z0:min(G, z0 + nz), None, None] ** 2 + r2y) <= reach2     # (nz, G, H)
            return torch.nonzero(inside.reshape(-1)).reshape(-1)                    # flat, from the slab's start

        done = []                                                                   # values per slab (None: no point)
        for z0 in range(0, G, nz):
            flat = slab(z0)
            if len(flat) == 0:
                done.append(None)
                continue
            iz, rem = flat // (G * H), flat % (G * H)
            pts = torch.stack([cx[rem % H], cy[rem // H], cy[z0 + iz]], 1)          # (m, 3) as (x, y, z)
            flat = flat + z0 * G * H
            tot = src[flat] * float(n_id)
            for S in rot:
                # S p, row-wise, in float32 as given: no snapping to grid lines (a point a rounding error past the
                # grid's low edge, z or y index -1e-7, keeps only the in-grid neighbour's share - the behaviour
                # record tests/data/cleanroom/volume_symmetrize.npz holds)
                q = pts @ S.T
                if fused and q.dtype == torch.float32:
                    try:
                        part = splat.symmetry_sample(src, q, G)
                    except Exception as e:
                        gpu.kernel_fallback("symmetry sampling", e)
                        fused = False
                    else:
                        tot += part
                        del part, q
                        continue
                neg = q[:, 0] < 0
                q = torch.where(neg[:, None], -q, q) + half
                i0 = torch.floor(q)
                f = q - i0
                i0 = i0.long()
                part = torch.zeros_like(tot)
                for dz in (0, 1):
                    jz = i0[:, 2] + dz
                    wz = f[:, 2] if dz else 1 - f[:, 2]
                    okz = (jz >= 0) & (jz < G)
                    for dy in (0, 1):
                        jy = i0[:, 1] + dy
                        wzy = wz * (f[:, 1] if dy else 1 - f[:, 1])
                        okzy = okz & (jy >= 0) & (jy < G)
                        for dx in (0, 1):
                            jx = i0[:, 0] + dx
                            ok = okzy & (jx >= 0) & (jx < H)
                            w = wzy * (f[:, 0] if dx else 1 - f[:, 0])
                            v = src[torch.where(ok, (jz * G + jy) * H + jx, 0)]
                            # (a masked read: an out-of-grid neighbour adds exactly 0, also when entry 0 is not finite)
                            part += torch.where(ok[:, None], v * w[:, None], 0.0)
                part[:, 1] = torch.where(neg, -part[:, 1], part[:, 1])             # read at -S p: conjugate
                tot += part
                del q, neg, i0, f, part
                gpu.finish_mps_batch(dev)
            done.append(tot)
            del pts, flat
        self.acc.zero_()
        for z0, tot in zip(range(0, G, nz), done):
            if tot is not None:
                self.acc[slab(z0) + z0 * G * H] = tot
        del done

    def rotate(self, S: torch.Tensor):
        """The map turned by the rotation S about its centre, in place: ft(u) <- ft(S^T u), trilinear on the padded
        grid (as a projection samples it), so that project(B) afterwards is project(B @ S) before. In slabs of z."""
        G, dev = self.G, self.dev
        St = S.to(dev).float().T
        r = torch.arange(G, device=dev, dtype=torch.float32) - G // 2
        new = torch.empty_like(self.ft)
        cz = max(1, int(8e6 // (G * G)))
        for z0 in range(0, G, cz):
            q = torch.stack(torch.broadcast_tensors(r[None, None, :], r[None, :, None], r[z0:z0 + cz, None, None]), -1)
            g = ((q @ St.T + G // 2 + 0.5) / G * 2 - 1)[None]                  # (x, y, z) of S^T u, grid_sample's units
            new[:, z0:z0 + cz] = F.grid_sample(self.ft[None], g, mode="bilinear", padding_mode="zeros",
                                               align_corners=False)[0]
        self.ft = new

    def clear(self):
        if self.acc is None:
            self._acc()  # Already zero-filled.
            return
        self.acc.zero_()
        self._open = False

    def keep_within(self, kmax: float):
        """The accumulators' grid points beyond kmax shells set to 0 - those add_acc(kmax=) would not add (+ one grid
        point, where the trilinear insertion of a point at kmax still adds), in slabs."""
        if self.acc is None:
            return
        G, H = self.G, self.G // 2
        a = self.acc.view(G, G, H, -1)
        r = (torch.arange(G, device=self.acc.device, dtype=torch.float32) - G // 2) ** 2
        rx = torch.arange(H, device=self.acc.device, dtype=torch.float32) ** 2
        lim = (float(kmax) * self.pad + 1.0) ** 2
        cz = max(1, int(8e6 // (G * H)))
        for z0 in range(0, G, cz):
            out = (r[z0:z0 + cz, None, None] + r[None, :, None] + rx[None, None, :]) > lim
            a[z0:z0 + cz].masked_fill_(out[..., None], 0)

    def add_acc(self, other: "Volume", kmax: float | None = None):
        """Add another volume's accumulators (same grid, any device: another GPU's share of a back-projection).
        kmax: only its grid points within kmax shells (cycles per box; + one grid point, where the trilinear
        insertion of a point at kmax still adds), in slabs."""
        if other.acc is None:
            return
        self._acc()
        k_ = min(self.acc.shape[1], other.acc.shape[1])      # (a noise-group Volume's 4th channel: not into a 3-channel one)
        if kmax is None:
            if k_ == self.acc.shape[1] == other.acc.shape[1]:
                self.acc += other.acc.to(self.dev)
            else:
                self.acc[:, :k_] += other.acc[:, :k_].to(self.dev)
        else:
            G, H = self.G, self.G // 2
            a, o = self.acc.view(G, G, H, -1)[..., :k_], other.acc.view(G, G, H, -1)[..., :k_]
            r = (torch.arange(G, device=self.dev, dtype=torch.float32) - G // 2) ** 2
            rx = torch.arange(H, device=self.dev, dtype=torch.float32) ** 2
            lim = (float(kmax) * self.pad + 1.0) ** 2
            cz = max(1, int(8e6 // (G * H)))
            for z0 in range(0, G, cz):
                keep = (r[z0:z0 + cz, None, None] + r[None, :, None] + rx[None, None, :]) <= lim
                a[z0:z0 + cz] += o[z0:z0 + cz].to(self.dev) * keep[..., None]
        self._open = self._open or other._open

    def on(self, dev) -> "Volume":
        """This spectrum on device dev (itself when it is there already): projections on another GPU."""
        if torch.device(dev) == torch.device(self.dev):
            return self
        v = Volume(self.b, dev, pad=self.pad, ft=self.ft.to(dev), pre=self.pre, grid_correct=self.grid_correct)
        v.mag = None if self.mag is None else self.mag.to(dev)
        return v

    def free_acc(self):
        self.acc = None

    def acc_shells(self) -> torch.Tensor:
        """Shell index (cycles per unpadded box) of the accumulators' half grid (G, G, G//2), x from 0."""
        return self.shell_index()[:, :, self.G // 2:]

    def solve(self, reg: torch.Tensor | float, *, compact=False):
        """ft = num / (den + reg) on the half grid, the x < 0 half its conjugate mirror; reg: scalar or per-shell (in
        cycles/box b) tensor. With compact=True, the compiled path stores only x >= 0. real() and
        merged_real() reconstruct its conjugate samples as they pack FFT input. Accessing ft explicitly
        materializes the full writable spectrum. Assigning ft discards the compact copy.
        A packed half stores two flat channels with shared row offsets. Each row
        ends after its last nonzero accumulator triplet, preserving interior holes."""
        self._finish()
        G, H = self.G, self.G // 2
        den = self.den.view(G, G, H)
        num = self.num.view(G, G, H, 2)
        self.ft = None
        if (self.pad in (1, 2) and gpu.is_gpu(self.dev) and torch.is_tensor(reg) and reg.ndim == 1 and reg.numel()
                and reg.device == self.acc.device and self.acc.dtype == reg.dtype == torch.get_default_dtype() == torch.float32
                and self.acc.is_contiguous() and reg.is_contiguous() and not (reg.requires_grad or self.acc.requires_grad)
                and splat.enabled(self.acc)):
            if (compact and 512 <= G <= 1024 and gpu.nvidia_arch(self.dev)
                    and os.environ.get("CELERIS_SOLVE_ROWS", "1") != "0"):
                try:
                    layout = splat.solve_rows(self.acc, reg, G)
                    if layout is not None:
                        offsets, size, width = layout
                        packed = self.acc.new_empty((2, size))
                        splat.solve_grid(self.acc, reg, packed, self.pad, rows=offsets)
                        self._half, self._row_offsets, self._row_width = packed, offsets, width
                        self.pre = False
                        return
                except gpu.OutOfMemoryError:
                    raise
                except Exception as exc:
                    packed = offsets = layout = None
                    gpu.kernel_fallback("packed solve", exc)
            out = torch.empty((2, G, G, H if compact else G), device=self.dev)
            try:
                splat.solve_grid(self.acc, reg, out, self.pad)
            except Exception as e:
                gpu.kernel_fallback("volume solve", e)
                del out
            else:
                if compact:
                    self._half = out
                else:
                    self.ft = out
                self.pre = False
                return
        out = torch.zeros((2, G, G, G), device=self.dev)
        cx = gpu.limit_batch(self.dev, max(1, int(SOLVE_SLAB // (G * G))), G * G * 32)
        for x0 in range(0, H, cx):
            x1 = min(H, x0 + cx)
            d = den[:, :, x0:x1] + (reg[_shells_at(G, self.pad, self.dev, 0, G, x0, x1, half=True).clamp(max=len(reg) - 1)]
                                    if torch.is_tensor(reg) else reg)
            v = (num[:, :, x0:x1] / d[..., None]).permute(3, 0, 1, 2)            # (2, G, G, cx): x = x0 .. x1-1
            out[:, :, :, H + x0:H + x1] = v
            # x < 0: ft(-x, -y, -z) = conj ft(x, y, z), for x >= 1 (index H - x)
            lo = max(x0, 1)
            if lo < x1:
                m = self._mirror_yz(v[:, :, :, lo - x0:].permute(1, 2, 3, 0)).permute(3, 0, 1, 2)
                m[1] = -m[1]
                out[:, :, :, H - x1 + 1:H - lo + 1] = m.flip(3)
            del d, v
            gpu.finish_mps_batch(self.dev)
        self.ft = out
        self.pre = False
        self.last_reg = reg             # (the regulariser this spectrum was solved with: refdenmod.noise_from_groups)

    def filter_shells(self, f: torch.Tensor):
        """Multiply the spectrum by a per-shell factor f (cycles/box b), in slabs of z (the whole grid's shell indices
        and factors at once were 3 GB of transients at G 720)."""
        G = self.G
        f = f.to(self.dev)
        s = gpu.limit_batch(self.dev, max(1, int(16e6 // (G * G))), G * G * 16)
        for z0 in range(0, G, s):
            z1 = min(G, z0 + s)
            self.ft[:, z0:z1] *= f[_shells_at(G, self.pad, self.dev, z0, z1).clamp(max=len(f) - 1)][None]
            gpu.finish_mps_batch(self.dev)


# How the FSC counts the half spectrum (rfftn: kx >= 0). "half" (the default): every stored coefficient once - as
# RELION's FSC curves count it, and every Celeris number so far. "full": each coefficient for itself and
# its Friedel mate (weight 2) except the kx = 0 and, for an even box, kx = n / 2 planes, whose mates are stored
# themselves (weight 1) - the FSC of the whole spectrum, the same for any axis order (the half count weighs the kx = 0
# plane half as much as other directions: an anisotropic synthetic's shell-10 FSC read 0.231 or 0.140 with the axes
# permuted). The directional FSC (diagnostics.directional_fsc_3d) and the 3D regularisers already use
# the full weights. CELERIS_FSC_WEIGHT=full or weight="full" (fsc_maps, corrected_masked_fsc) selects it; the
# measured difference on real maps is in docs/fsc-weighting.md.
FSC_WEIGHTS = ("half", "full")


def fsc_weight_mode(weight: str | None = None) -> str:
    """The FSC weighting: weight if given, else CELERIS_FSC_WEIGHT, else "half"."""
    w = (weight or os.environ.get("CELERIS_FSC_WEIGHT") or "half").strip().lower()
    if w not in FSC_WEIGHTS:
        raise ValueError(f"FSC weighting {w!r}: one of {', '.join(FSC_WEIGHTS)}")
    return w


def _full_weights(n: int, offsets: torch.Tensor) -> torch.Tensor:
    """Count both Friedel mates except at zero and the Nyquist plane."""
    kx = offsets % (n // 2 + 1)
    return torch.where((kx == 0) | (2 * kx == n), 1., 2.)


def fsc_maps(a: torch.Tensor, b: torch.Tensor, weight: str | None = None) -> torch.Tensor:
    """Fourier shell correlation of two real maps (b, b, b), per shell (cycles/box); weight: fsc_weight_mode."""
    if gpu.large_mps_volume(a.device, a.shape[0]):
        return fsc_maps(a.cpu(), b.cpu(), weight).to(a.device)
    fa, fb = torch.fft.rfftn(a), torch.fft.rfftn(b)
    return _fsc_spectra(fa, fb, *_fsc_plan(a, b)[:2], weight=weight)


def _rounded_shells(n: int, dev: torch.device | str, dtype: torch.dtype, *,
                    transposed: bool = False) -> torch.Tensor:
    """Nearest shell at each rFFT voxel, in logical order or cuFFT storage order."""
    if (128 <= n and n * n * (n // 2 + 1) < 2**31 and torch.get_default_dtype() == torch.float32
            and gpu.nvidia_arch(dev) is not None and splat.enabled(torch.empty(0, device=dev))):
        with gpu.optional_kernel("FSC shell grid"):
            return splat.fsc_grid(n, dev, dtype, transposed)
    full = torch.round(kgrid3(n, dev)).to(dtype)
    return full.movedim(2, 0).contiguous().movedim(0, 2) if transposed else full


def _fsc_shells(
    n: int, dev: torch.device | str, full: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Selected shell IDs, flat offsets in logical FFT order and the dense grid."""
    if full is None:
        full = _rounded_shells(n, dev, torch.int32 if torch.device(dev).type == "cpu" else torch.long)
    flat = full.flatten()
    offsets = torch.nonzero(flat < n // 2 + 1).flatten()
    if flat.device.type == "cpu" and flat.numel() < 2**31:
        offsets = offsets.int()
    return flat.index_select(0, offsets), offsets, full


def _fsc_plan(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Use dense shell IDs for fused sums or reusable offsets for indexed sums."""
    n = len(a)
    if (n >= 64 and n < 32768 and a.dtype == b.dtype == torch.float32 and not (a.requires_grad or b.requires_grad)
            and gpu.is_gpu(a.device) and not torch.are_deterministic_algorithms_enabled()
            and splat.enabled(a, scatter=True)):
        # Store shell numbers in the common rfftn output order (x, z, y).
        full = _rounded_shells(n, a.device, torch.int16, transposed=True)
        return full, None, full
    return _fsc_shells(n, a.device)


def _fsc_spectra(fa: torch.Tensor, fb: torch.Tensor, sh: torch.Tensor, m: torch.Tensor | None,
                 weight: str | None = None) -> torch.Tensor:
    """fsc_maps from the two maps' rfftn spectra and _fsc_shells; weight: fsc_weight_mode."""
    n = fa.shape[0]
    full = fsc_weight_mode(weight) == "full"
    if m is None:
        if (fa.shape == fb.shape == sh.shape and fa.device == fb.device == sh.device
                and fa.dtype == fb.dtype == torch.complex64 and fa.stride() == fb.stride()
                and (fa.is_contiguous() or fa.stride() == (n, 1, n*n))
                and not (fa.is_conj() or fb.is_conj() or fa.requires_grad or fb.requires_grad)):
            with gpu.optional_kernel("FSC shell sums", fallback_on_oom=True):
                return _fsc_ratio(*splat.fsc_sums(fa, fb, sh, full))
        sh, m, _ = _fsc_shells(n, fa.device, sh)
        sh = sh.long()

    # Stream CPU gathers through a bounded working set. Keep accelerator
    # reductions in one pass so the spread over atomic bins never changes.
    tile = 1 << 17 if fa.device.type == "cpu" else len(m)

    def add(total: torch.Tensor | None, values: torch.Tensor) -> torch.Tensor:
        if w is not None:
            values = values * w
        if total is None:
            total = values.new_zeros(n // 2 + 1)
        return gpu.bin_add(total, 0, ids, values)

    cross = pa = pb = None
    for ids, offsets in zip(sh.split(tile), m.split(tile)):
        x, y = (ft.flatten().index_select(0, offsets) for ft in (fa, fb))
        w = _full_weights(n, offsets) if full else None
        cross = add(cross, (x * y.conj()).real)
        pa = add(pa, x.abs().square())
        pb = add(pb, y.abs().square())
    return _fsc_ratio(cross, pa, pb)


def _fsc_ratio(cross: torch.Tensor, pa: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
    # sqrt(pa) sqrt(pb), not sqrt(pa pb): the float32 product overflows for maps of large values (~1e6 at 64^3:
    # the low shells read 0 and the resolution 21 A instead of 4.3 A)
    return cross / (torch.sqrt(pa) * torch.sqrt(pb)).clamp_min(1e-30)


def merged_real(v0: Volume, v1: Volume, f: torch.Tensor | None = None, dev=None) -> torch.Tensor:
    """The real-space map of the spectrum (v0.ft + v1.ft) / 2 times the per-shell factor f (cycles / box b; None: 1),
    made slab by slab inside Volume.real without that spectrum: the same numbers as Volume(ft=(v0.ft + v1.ft) * 0.5)
    with filter_shells(f), then real() - refine_particles' final map in its earlier form, whose third padded spectrum beside
    the two halves (8 G^3 bytes: 3 GB at box 360) was the run's peak. dev: where the map is made (v0's device by
    default; the CPU when the GPU has no room)."""
    dev = v0.dev if dev is None else dev
    G, pad = v0.G, v0.pad
    out = Volume(v0.b, dev, pad=pad, pre=v0.pre, grid_correct=v0.grid_correct, spectrum=False)
    compact = v0._half is not None and v1._half is not None
    a, c = (v0._half, v1._half) if compact else (v0.ft, v1.ft)
    rows = (v0._row_offsets, v1._row_offsets) if compact else (None, None)
    expected = (2, G, G, G // 2 if compact else G)
    valid = all(x.shape == expected if index is None else x.ndim == 2 and x.shape[0] == 2
                and index.numel() == G * G + 1 and index.device == x.device
                for x, index in zip((a, c), rows))
    r = (torch.arange(G, device=dev, dtype=torch.float32) - G // 2) ** 2
    f = None if f is None else f.to(dev)

    def slab(kk):
        a, c = v0.ft, v1.ft
        kd = kk.to(a.device)
        fs = None
        if f is not None:           # filter_shells' factor at these columns (_shells_at's expression)
            fs = f[torch.round(torch.sqrt(r[:, None, None] + r[None, :, None] + r[kk.to(dev)][None, None, :]) / pad)
                   .int().clamp(max=len(f) - 1)]
        x = []
        for p in (0, 1):            # (real and imaginary parts one at a time: the slab's temporaries halved)
            y = a[p][:, :, kd].to(dev) + c[p][:, :, kd].to(dev)
            y.mul_(0.5)
            if fs is not None:
                y *= fs
            x.append(y)
        return torch.complex(x[0], x[1])
    shifted = None
    if (G >= 128 and G % 2 == 0 and pad in (1, 2) and gpu.is_gpu(dev)
            and a.device == c.device == r.device and valid
            and (f is None or (f.ndim == 1 and f.numel()))
            and all(t.dtype == torch.float32 and t.is_contiguous() and not t.requires_grad
                    for t in (a, c, f) if t is not None) and splat.enabled(a)):
        def shifted(start: int, width: int) -> torch.Tensor:
            if any(index is not None for index in rows):
                return splat.merge_slab(a, c, f, pad, start, width, rows=rows)
            return splat.merge_slab(a, c, f, pad, start, width)
    return out.real(slab, shifted_slab=shifted)


def fsc(a: Volume, b: Volume) -> torch.Tensor:
    """Unmasked FSC of two half reconstructions, per shell (cycles/box b)."""
    return fsc_maps(a.real(), b.real())


def masked_fsc(a: Volume, b: Volume, mask: torch.Tensor) -> torch.Tensor:
    """FSC of two half reconstructions after multiplying both by a real-space mask (e.g. the soft particle sphere):
    solvent noise outside the particle no longer dilutes the correlation (a loose-mask FSC)."""
    return fsc_maps(a.real() * mask, b.real() * mask)


class RefShare:
    """refine_particles' check of one model's alignment references in one iteration (validation.ref_shared_shells):
    per half, the reference as aligned to (real map) and the half map it was made from times that reference's mask;
    each kept as its rfftn coefficients in shells 1 .. k_top only (the alignment band). Shell sums use float64,
    on the host by default or on the GPU with sufficient headroom. result(): FSC of the
    references, FSC of the masked halves, the shells' coefficient counts x the masks' effective volume fraction
    ((sum m^2)^2 / (N sum m^4), the geometric mean of the two masks')."""

    def __init__(self, n: int, k_top: int, dev, *, resident=False):
        sh = _rounded_shells(n, dev, torch.int32).reshape(-1)
        self.sel = torch.nonzero((sh >= 1) & (sh <= k_top)).squeeze(1)
        # Up to 1 GiB of complex64 coefficients for the four maps. Keep
        # room for the real maps, FFTs and a bounded shell reduction.
        self.resident = bool(resident and gpu.sm80_or_newer(dev) and not torch.are_deterministic_algorithms_enabled()
                             and 32_768 <= len(self.sel) <= 33_554_432 and gpu_free(dev) > 32 * n ** 3)
        self.sh = sh[self.sel]
        if not self.resident:
            self.sh = self.sh.cpu()
        self.k_top, self.n = int(k_top), n
        self.ref, self.half, self.frac = [], [], []

    def _coef(self, x: torch.Tensor) -> torch.Tensor:
        ft = torch.fft.rfftn(x.float())
        # take reads logical flat indices even when the FFT axes are strided.
        if gpu.nvidia_arch(x.device) is not None:
            coef = torch.take(ft, self.sel)
            return coef if self.resident else coef.cpu()
        return ft.reshape(-1)[self.sel].cpu()

    def add(self, ref_real: torch.Tensor, half_real: torch.Tensor, mask: torch.Tensor):
        self.add_reference(ref_real)
        self.add_half(half_real, mask)

    def add_reference(self, ref_real: torch.Tensor) -> None:
        self.ref.append(self._coef(ref_real))

    def add_half(self, half_real: torch.Tensor, mask: torch.Tensor) -> None:
        mk = mask.float()
        self.half.append(self._coef(half_real * mk))
        m2 = mk * mk
        self.frac.append(float(m2.sum()) ** 2 / max(float((m2 * m2).sum()) * mk.numel(), 1e-30))

    def _fsc(self, a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
        nb = self.k_top + 1
        if self.resident:
            cr, pa, pb = torch.zeros(3, nb, dtype=torch.float64, device=a.device)
            # Keep the original reduction for small grids. On larger grids
            # limit the temporary FP64 products and spread indices per call.
            tile = (1 << 20) if len(a) > 8_388_608 else len(a)
            for shell, x, y in zip(self.sh.split(tile), a.split(tile), b.split(tile)):
                gpu.bin_add(cr, 0, shell, (x * y.conj()).real.double())
                gpu.bin_add(pa, 0, shell, x.abs().square().double())
                gpu.bin_add(pb, 0, shell, y.abs().square().double())
            return (cr / (pa.sqrt() * pb.sqrt()).clamp_min(1e-300)).cpu().numpy()
        cr, pa, pb = torch.zeros(3, nb, dtype=torch.float64)
        # Keep the original complex product whole. Splitting it changes
        # rounding at the boundaries of vectorized CPU loops.
        cross = (a * b.conj()).real
        tile = 1 << 20
        for shells, xy, x, y in zip(self.sh.split(tile), cross.split(tile), a.split(tile), b.split(tile)):
            cr.index_add_(0, shells, xy.double())
            pa.index_add_(0, shells, x.abs().square().double())
            pb.index_add_(0, shells, y.abs().square().double())
        return (cr / (pa.sqrt() * pb.sqrt()).clamp_min(1e-300)).cpu().numpy()

    def result(self) -> dict | None:
        if len(self.ref) != 2:
            return None
        cnt = torch.bincount(self.sh, minlength=self.k_top + 1).cpu().numpy().astype(np.float64)
        frac = math.sqrt(max(self.frac[0], 0.0) * max(self.frac[1], 0.0))
        ref, half, ne = self._fsc(*self.ref), self._fsc(*self.half), cnt * frac
        if self.resident:
            # The GPU keeps FP64 sums but changes their order and can round
            # complex products differently. Recheck borderline decisions with
            # the ordered CPU reductions, including non-finite curves.
            if (not np.isfinite(ref + half).all() or
                    vl_shared_shells(ref - 1e-6, half, ne) != vl_shared_shells(ref + 1e-6, half, ne)):
                self.sh = self.sh.cpu()
                self.ref = [v.cpu() for v in self.ref]
                self.half = [v.cpu() for v in self.half]
                self.resident = False
                ref, half = self._fsc(*self.ref), self._fsc(*self.half)
        return dict(f_ref=ref, f_half=half, n_eff=ne, mask_frac=frac)


_NOISE: dict = {}                  # phase_noise's one entry: (shape, seed) -> [volumes]
_NOISE_END: dict = {}              # (shape, seed) -> (volumes phase_noise drew, its generator's state after them)
_NOISE_LOCK = __import__("threading").Lock()
NOISE_CACHE_BYTES = 4 << 30        # phase_noise keeps at most this much (and <= 1/10 of the free host memory): box 450, n_rand 4 = 2.9 GB


_REPORT_DRAWS = ContextVar("report_draws", default=None)


@contextmanager
def report_draws(half: torch.Tensor | None) -> Iterator[None]:
    """Reuse the existing CPU draws on one device for the duration of a single report.

    Allow up to a fifth of the gap below the earlier allocation peak. The
    remaining space is for FFTs, masks and directional statistics. Never
    initiate CPU sampling or hold the streaming reader's volumes here.
    """
    dev = half.device if torch.is_tensor(half) else None
    copies = {}
    if gpu.sm80_or_newer(dev):
        budget = min(4 << 30, (gpu.max_memory_allocated(dev) - gpu.memory_allocated(dev)) // 5,
                     gpu_free(dev) // 8)
        with _NOISE_LOCK:
            draws = _NOISE.get((tuple(half.shape), 0), ())[:8]
        # A smaller refinement peak can leave room for only part of the
        # sequence. Earlier draws are also used by the short diagnostics.
        if draws and draws[0].nbytes <= budget:
            try:
                for draw in draws:
                    if draw.nbytes > budget:
                        break
                    copies[draw] = draw.to(dev, non_blocking=True)
                    budget -= draw.nbytes
            except gpu.OutOfMemoryError:
                copies.clear()
            if not copies:  # leave the exception handler before releasing cached blocks
                gpu.release_after_oom()
    token = _REPORT_DRAWS.set(copies)
    try:
        yield
    finally:
        _REPORT_DRAWS.reset(token)


def _noise_on(draw: torch.Tensor, dev: torch.device | str) -> torch.Tensor:
    copies = _REPORT_DRAWS.get()
    if copies and draw in copies and copies[draw].device == dev:
        return copies[draw]
    return draw.to(dev)


def _noise_budget() -> float:
    """The bytes phase_noise keeps: NOISE_CACHE_BYTES, at most 1/10 of the free host memory."""
    from .engine import _host_available
    return min(NOISE_CACHE_BYTES, 0.1 * _host_available())


def prefetch_fsc_noise(pool: Executor, box: int, dev: torch.device | str | None = None) -> None:
    """Warm the default corrected FSC cache while a GPU refinement prepares its references.

    phase_noise serializes producers and readers. Its usual budget check runs again
    under the lock. A failed warmup leaves the normal on-demand path available.
    """
    count = 8  # two halves for each of corrected_masked_fsc's four draws
    if count * 4 * box ** 3 <= _noise_budget():
        if dev is not None and _phase_replay.eligible((box,) * 3, 0, count, dev):
            pool.submit(_phase_replay.prepare, box ** 3)
        else:
            pool.submit(phase_noise, (box,) * 3, 0, count)


def _fsc_noise(
    shape: tuple[int, ...], seed: int, count: int, dev: torch.device | str,
) -> list[torch.Tensor] | _NoiseDraws | _phase_replay.Draws:
    """Generate the CPU sequence where its Fourier transform will run."""
    if _phase_replay.eligible(shape, seed, count, dev) and 8 * 4 * math.prod(shape) <= _noise_budget():
        replay = _phase_replay.draws(shape, count, dev)
        if replay is not None:
            return replay
    return phase_noise(shape, seed, count)


def phase_noise(shape: tuple[int, ...], seed: int, count: int) -> list[torch.Tensor] | _NoiseDraws:
    """The first `count` standard normal volumes of torch.Generator("cpu").manual_seed(seed), drawn in sequence - the
    phase-randomisation noise of corrected_masked_fsc and diagnostics.directional_fsc_3d. The draws are the same on every
    call (fixed seed), and drawing them took 0.46 s of the 0.55 s of a box-256 corrected FSC (1.27 of 1.48 s at 360),
    once per model and iteration in refine_particles / Class3D: the last shape's volumes are kept on the host (one
    entry, NOISE_CACHE_BYTES at most), so the numbers are bit for bit those drawn anew. Over that budget (decided before
    anything is drawn) a _NoiseDraws: each volume drawn when it is used, at most two held (host memory under
    a cgroup cap)."""
    count = max(1, int(count))
    key = (tuple(int(x) for x in shape), int(seed))
    with _NOISE_LOCK:
        have = _NOISE.get(key)
        if have is not None and len(have) >= count:
            return have[:count]
        # Make room before sampling a new grid. A caller may still own a slice of
        # the old list, but the cache itself need never hold two sets of volumes.
        _NOISE.clear()
        size = count * 4 * math.prod(key[0])
        if size > _noise_budget():
            return _NoiseDraws(key, count)
        g = torch.Generator(device="cpu").manual_seed(seed)
        end = _NOISE_END.get(key)
        if have and end is not None and end[0] == len(have):
            g.set_state(end[1])
            vols = list(have)
        else:
            vols = []
        remaining = count - len(vols)
        batch = _phase_replay.parallel_draws(key[0], remaining, g)
        vols.extend(batch if batch is not None else (torch.randn(key[0], generator=g) for _ in range(remaining)))
        _NOISE_END.clear()
        _NOISE_END[key] = (count, g.get_state())
        _NOISE[key] = vols
        return vols


class _NoiseDraws:
    """phase_noise's volumes over its budget: volume i drawn when asked for, in the generator's sequence (going back
    starts the sequence again from the seed), the last two kept - a caller's pair (2i, 2i + 1) - and nothing else. All
    of them drawn at once were 2 x n_rand x 4 b^3 bytes (2.9 GB at box 450) outside every budget, each corrected FSC:
    with the particle store sized from a 15 GB limit, what pushed a Refine3D of 88,636 particles at box 450 over it."""

    def __init__(self, key: tuple, count: int):
        self.key, self.count = key, int(count)
        self._g, self._next, self._kept = None, 0, {}

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(self.count))]
        i = int(i) + (self.count if int(i) < 0 else 0)
        if not 0 <= i < self.count:
            raise IndexError(i)
        if i in self._kept:
            return self._kept[i]
        if self._g is None or i < self._next:
            self._g, self._next = torch.Generator(device="cpu").manual_seed(self.key[1]), 0
        self._kept = {j: x for j, x in self._kept.items() if j == i - 1}    # (before the next one is drawn)
        v = None
        while self._next <= i:
            v = None                                    # (one passed over is freed before the next is drawn)
            v = torch.randn(self.key[0], generator=self._g)
            self._next += 1
        self._kept[i] = v
        return v

    def __iter__(self):
        for i in range(self.count):
            yield self[i]


def drop_kept_noise(noise) -> None:
    """Let a _NoiseDraws' held volumes go (drawn again when asked for); a list within the budget is left as it is."""
    if isinstance(noise, _NoiseDraws):
        noise._kept = {}


def randomise_from(f_un: torch.Tensor) -> int:
    """The shell k_r phase randomisation starts from: the first shell from 1 on where the unmasked FSC is below 0.8 (the
    0.8 of relion_postprocess's --randomize_at_fsc; phase randomisation: Chen et al. 2013) - here the last shell if
    none, and never shell 0: it holds one coefficient per map, the mean, whose "correlation" is +1 or -1 by the two
    signs (0 for zero-mean maps) and says nothing of where the signal ends. With shell 0 counted, half maps whose means
    differ in sign (zero-mean maps: an import, a mean taken out) read k_r = 0: every shell randomised, FSC_random ~ 0,
    so the first correction did nothing, the tight-mask check (maputil.tight_mask_dip, k_r >= 1) never ran, and the
    curve was the masked FSC down to the second correction's shell - another resolution for the same maps (a
    band-limited phantom in a 1.3 % mask: 10.67 A as is, 12.0 A with the means' signs made to differ, 8.35 A without
    the second correction; tests/test_wpa_fsc.py).
    diagnostics.directional_fsc_3d has always set shell 0 to 1 before its search."""
    below = torch.nonzero(f_un[1:] < 0.8)
    return int(below[0]) + 1 if len(below) else len(f_un) - 1


# The first shells a correction randomises - past k_r (the first correction) and at k_l, k_l + 1 (the second, LEAK_TH) -
# hold the leakage of the intact shells below them; where the halves share signal there and the mask cuts into
# density, leakage and signal add coherently in the real halves but not in the randomised ones, and the formula
# (f_m - f_r) / (1 - f_r) dips and then climbs back over several shells. One of our data sets (box 256 at 1.32 A/px, C1,
# a focus mask through connected density: 17.6 % of the low-passed density outside it): k_r 15 (22.5 A), masked FSC
# 0.94 - 0.95 over shells 16 - 23, corrected 0.52 / 0.63 / 0.76 / 0.81 / 0.84 / 0.88 / 0.90 / 0.91 (f_r 0.89 falling
# to 0.50); relion_postprocess on the same halves and mask the same one shell later (0.58 / 0.71 / 0.77 at 17 - 19);
# second correction at k_l 84 (4.02 A) 0.30 / 0.47 / 0.49 where the first gave 0.57 / 0.54 / 0.52. These curves weight
# the references and the final map (sqrt(2 F / (1 + F))): a dip is a notch filter at that shell. fill_recovering
# raises such a dip to the value the curve recovers to: in the first correction's window (k_r + 1 up to the first
# local maximum, at most to first_dip_end - the first shell where f_r falls below DIP_FR) and in the second's (k_l,
# k_l + 1, the maximum taken up to k_l + LEAK_RECOVER), each shell at or above LEAK_TH and below that value goes up
# to it, never above the curve before that correction (the masked FSC; the first correction's curve). The curve after
# the dip is a later, lower bound of an FSC that falls with resolution: the fill never reads finer than the curve
# measures one shell further. Shells below LEAK_TH are never raised (the bridge rule and leak_dip decide those), so no
# 0.143 crossing moves and the tight-mask flag is as before. A real fall at k_r (nothing shared past it) does not climb
# back and is left alone.
# Measured (scripts/fsc_dip_eval.py): that set's curve now 0.908 over shells 16 - 22 and 0.494 at 84 - 85, headline 3.188 A (interpolated 3.174) and the phase-randomisation-only 3.188 A unchanged. Its mask's edge sets the
# dip: the mask binarised at 0.5 with an outward cosine edge of 2 / 4 / 8 / 12 / 16 px, first dip 0.36 / 0.33 / 0.21 /
# 0.12 / 0.06 deep over 7 / 7 / 4 / 3 / 2 shells, second 0.18 / 0.17 / 0.15 / 0.14 / 0.13, resolution 3.22 / 3.22 / 3.22
# / 3.28 / 3.31 A (a wider edge: shallower dips, more solvent noise); the core phantom below, edges 1 / 3 / 6 / 10 px,
# deepest dip 0.12 / 0.14 / 0.11 / 0.06. Phantoms of scripts/fsc_leakage_truth_eval.py (box 96, 4 seeds; smooth fall, hard low-pass, shared
# 15 A, a 3-shell gap and a cliff right past k_r, each in loose / auto / tight / cut masks) and a rigid core with a
# low-passed domain under a mask on the core alone (edges 1 - 10 px): every 0.143 crossing as before. Tight mask,
# smooth fall: the filled shells' mean |error| to the truth 0.068 -> 0.032. Masks cut into density: against the truth of
# the masked average vs the whole (unmasked) map 0.13 -> 0.20 (fall) and 0.39 -> 0.44 (core, 3 px edge) - that truth
# counts the density cut away and lies 0.3 - 0.5 below every corrected curve there -, against the masked average vs
# the masked map 0.17 -> 0.12. A true 3-shell gap past k_r is hidden in the curve (tight 0.49 -> 0.81 from the truth;
# its crossing was already 25.8 for 7.3 shells before). Beta-gal 4,452 (Refine3D from the same start, auto mask and a
# mask cutting 20 % of the density): resolution 3.01 / 2.98 A either way, map-model (6CVM, 4 - 3 A) 0.6561 -> 0.6559
# and 0.6567 -> 0.6566: neutral.
DIP_FR = 0.3            # the first correction's fill window ends at the first shell past k_r with f_r below this
LEAK_RECOVER = 3        # the second correction's fill looks for the recovery up to k_l + this
FILL_DIPS = False       # fill_recovering in corrected_masked_fsc(s) when the caller does not say (fill=None). Off: on
                        # held-out Refine3D (EMPIAR-10309, A2A receptor - mini-Gs - Nb35, C1, 30 A start, defaults, one
                        # seed, RTX 4500 Ada) the fill moved the run from iteration 2 on (reported 12.35 -> 10.7 A, the
                        # dynamic mask then grown twice) and the map-model FSC fell 0.267 -> 0.231 (band 5.14 - 4.11 A;
                        # docked per map 0.414 -> 0.364; seed spread 0.008); beta-gal had been neutral. The curve that
                        # weights references, sets the alignment band and grows the mask stays the formula's.


def first_dip_end(f_r: torch.Tensor, k_r: int) -> int:
    """The last shell of the first correction's fill window: the first shell past k_r whose randomised-phase FSC is
    below DIP_FR (the curve's last shell if none)."""
    r = f_r.detach().cpu().double()
    for j in range(int(k_r) + 1, len(r)):
        if bool(r[j] < DIP_FR):
            return j
    return len(r) - 1


def fill_recovering(f: torch.Tensor, cap: torch.Tensor, start: int, end: int, stop: int | None = None) -> tuple:
    """(curve, filled shells): f with a recovering dip from shell `start` raised (comment above DIP_FR). p = the first
    local maximum of f in start .. end (f[p + 1] <= f[p], or end); each shell i in start .. min(p, stop) - 1 with
    LEAK_TH <= f[i] < f[p] becomes min(f[p], cap[i]) when that is higher. NaN shells end the search and are not
    changed. f itself is not modified."""
    n = len(f)
    start, end = int(start), min(int(end), n - 1)
    if start < 1 or start >= end:
        return f, []
    c = f.detach().cpu().double().tolist()
    cp = cap.detach().cpu().double().tolist()
    p = start
    while p < end and math.isfinite(c[p + 1]) and c[p + 1] > c[p]:
        p += 1
    top = c[p]
    last = p if stop is None else min(int(stop), p)
    filled, out = [], None
    for i in range(start, last):
        v = c[i]
        if not (math.isfinite(v) and LEAK_TH <= v < top):
            continue
        new = min(top, cp[i]) if math.isfinite(cp[i]) else top
        if new > v:
            if out is None:
                out = f.clone()
            out[i] = new
            filled.append(i)
    return (f if out is None else out), filled


def relion_randomised(n: int, k_r: int, dev) -> torch.Tensor:
    """Which coefficients of the rfftn grid (n, n, n // 2 + 1) of an n^3 map corrected_masked_fsc(relion=True)
    phase-randomises (bool): every coefficient whose exact radius |k| (cycles per box) is k_r or more, whatever shell
    index it rounds to."""
    # integer frequencies, compared squared: exact (a float32 radius of an integer point can round below k_r)
    k = torch.fft.fftfreq(n, d=1.0 / n, device=dev).round().long()
    kx = torch.arange(n // 2 + 1, device=dev)
    return (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2) >= k_r * k_r


def relion_corrected_from(k_r: int) -> int:
    """The first shell where corrected_masked_fsc(relion=True) applies the correction formula (below it: the masked
    FSC): k_r + 2, i.e. the masked FSC is kept through shell k_r + 1, as relion_postprocess's corrected curve reads."""
    return int(k_r) + 2


def _fsc_workspace(dev: torch.device | str, voxels: int, buffers: int) -> bool:
    """Reserve FP32 volumes below the prior peak with four more free for FFT scratch."""
    return (gpu.max_memory_allocated(dev) - gpu.memory_allocated(dev) >= 4 * buffers * voxels
            and gpu_free(dev) >= 4 * (buffers + 4) * voxels)


def _noise_fft_reader(dev: torch.device, mask: torch.Tensor, count: int) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Overlap a host draw with the previous draw's phase and mask operations.

    Keep one staging volume only when the full FSC working set fits
    under both the earlier peak and the current uncached memory budget.
    Report draws may already reside on the device.
    """
    if count < 2 or _REPORT_DRAWS.get() or mask.numel() < 128 ** 3:
        return None
    if not gpu.sm80_or_newer(dev) or mask.dtype != torch.float32:
        return None
    # The two input spectra and shell IDs are already live. Allow nine
    # more real volumes for staging, masked spectra and FFT workspace.
    # Keep the driver budget conservative even when blocks are cached.
    if not _fsc_workspace(dev, mask.numel(), 9):
        return None
    main, side = gpu.current_stream(dev), gpu.stream(dev)
    if side is None:
        return None
    buf = None

    def transform(draw: torch.Tensor) -> torch.Tensor:
        nonlocal buf
        if draw.dtype != torch.float32 or draw.shape != mask.shape or draw.device.type != "cpu":
            return torch.fft.rfftn(_noise_on(draw, dev))
        if buf is None:
            buf = torch.empty_like(draw, device=dev)
            side.wait_stream(main)  # the allocator may have reused a block from main
        try:
            with gpu.on_stream(side):
                buf.copy_(draw, non_blocking=True)
        finally:
            main.wait_stream(side)
        spectrum = torch.fft.rfftn(buf)
        # Only the forward FFT reads buf. The next copy can start as
        # soon as it finishes, before the remaining transforms.
        side.wait_stream(main)
        return spectrum

    return transform


def _randomised_spectrum(ft: torch.Tensor, ph: torch.Tensor, replace: torch.Tensor | None) -> torch.Tensor:
    """Apply the phase of a disposable noise FFT, optionally only above a cutoff."""
    reuse = ft.shape == ph.shape and ft.dtype == ph.dtype and not (ft.requires_grad or ph.requires_grad)
    if (reuse and replace is not None and gpu.uses_cuda(ft.device) and ft.dtype == torch.complex64
            and replace.dtype == torch.bool and ft.device == ph.device == replace.device
            and ft.ndim == 3 and ft.shape == replace.shape and ft.stride() == ph.stride()
            and (ft.stride() == replace.stride() or replace.is_contiguous())
            and ft.numel() < 2**30 and not (ft.is_conj() or ph.is_conj() or ft.is_neg() or ph.is_neg())
            and (ft.is_contiguous() or ft.stride() == (ft.size(1), 1, ft.size(0) * ft.size(1)))
            and not torch.are_deterministic_algorithms_enabled() and splat.enabled(ft)):
        if gpu.sm80_or_newer(ft.device):
            with gpu.optional_kernel("FSC phase randomisation"):
                splat.phase_product(ft, ph, replace)
                return ph
    ph.div_(ph.abs().clamp_min_(1e-30))
    randomized = torch.mul(ft.abs(), ph, out=ph if reuse else None)
    if replace is None:
        return randomized
    return torch.where(replace, randomized, ft, out=randomized if reuse else None)


def _randomised_curves(
    fts: Sequence[torch.Tensor],
    mask: torch.Tensor,
    noise: Sequence[torch.Tensor] | _NoiseDraws | _phase_replay.Draws,
    selections: Sequence[torch.Tensor],
    shells: tuple[torch.Tensor, torch.Tensor | None],
    weight: str | None,
    like: torch.Tensor,
    *,
    nested: bool = False,
) -> list[torch.Tensor]:
    """Apply one or two randomisation cutoffs to the same phase draws.
    With nested=True each selection must be a subset of the preceding selection.
    """
    totals = [torch.zeros_like(like) for _ in selections]
    pairs = len(noise) // 2
    read = None
    if isinstance(noise, (list, _NoiseDraws)) and all(ft.dtype == torch.complex64 for ft in fts):
        read = _noise_fft_reader(fts[0].device, mask, pairs)
    for i in range(pairs):
        first = []
        for j, ft in enumerate(fts):
            draw = noise[2 * i + j]
            ph = read(draw) if read else torch.fft.rfftn(_noise_on(draw, ft.device))
            shape = draw.shape
            del draw
            # A higher cutoff only restores original coefficients. Unordered
            # cutoffs need the complete randomized spectrum until the last one.
            first_cut = nested or len(selections) == 1
            randomized = _randomised_spectrum(ft, ph, selections[0] if first_cut else None)
            del ph
            for k, replace in enumerate(selections):
                last = k == len(selections) - 1
                spectrum = randomized
                if k or not first_cut:
                    reuse = (nested or last) and not (ft.requires_grad or randomized.requires_grad)
                    spectrum = torch.where(replace, randomized, ft, out=randomized if reuse else None)
                if last:
                    del randomized
                half = torch.fft.irfftn(spectrum, s=shape)
                del spectrum
                if half.dtype == mask.dtype and half.shape == mask.shape:
                    half.mul_(mask)
                else:
                    half = half * mask
                # Retain only the transformed half for the later comparison.
                masked = torch.fft.rfftn(half)
                del half
                if j == 0:
                    first.append(masked)
                else:
                    totals[k] += _fsc_spectra(first[k], masked, *shells, weight=weight)
                    first[k] = None
                del masked
    return [total.div_(pairs) for total in totals]




def corrected_masked_fsc(h1: torch.Tensor, h2: torch.Tensor, mask: torch.Tensor, seed: int = 0, parts: bool = False,
                         k_r: int | None = None, n_rand: int = 4, weight: str | None = None, bridge=True,
                         info: dict | None = None, fallback_window: torch.Tensor | None = None, note: bool = True,
                         leakage=None, relion: bool = False, fill: bool | None = None,
                         shared_k: float | None = None, leak_k: int | None = None):
    """Masked FSC of two real half maps corrected for the correlation a (tight) mask creates by itself (RELION
    PostProcess): from the shell k_r where the unmasked FSC drops below 0.8, the half maps' phases are randomised
    (whole shells, as the FSC counts them), the maps masked again, and FSC_true = (FSC_masked - FSC_random) /
    (1 - FSC_random) from shell k_r + 1 on. Shell k_r keeps the masked FSC (RELION also leaves its first randomised
    shell): the mask spreads correlation from the intact shell below into it, FSC_random is close to FSC_masked there
    and the formula dips (beta-gal: 0.97 -> 0.72); that shell's FSC is ~0.8, far from 0.143. Correcting from k_r + 3
    instead reported a simulated map whose FSC falls from 1 to 0 at k_r 3 shells too fine (RELION's k_r + 2 reads it
    one shell too fine: tests/test_wpa_fsc.py).
    The formula still dips right past k_r where the masked halves share signal there and the mask cuts into density
    (the leakage of the intact shells and the shared signal past k_r add coherently in the real halves, not in the
    randomised ones): a dip that the curve then leaves again, above 0.143, is not a measurement. fill_recovering
    raises such shells (k_r + 1 up to the shell with the largest value before f_r falls below DIP_FR) to the value
    the curve recovers to, never above the masked FSC, and lists them in the info as dip_filled (comment above
    DIP_FR: numbers); shells below 0.143 are never raised. fill: apply it (None: FILL_DIPS, off - inside a
    refinement the filled curve changed the run: comment at FILL_DIPS).
    relion: relion_postprocess's correction (fscset.relion_curve): the coefficients relion_randomised(n, k_r)
    randomised, the correction from shell relion_corrected_from(k_r) on (the masked FSC below it), no second
    correction and no fill.
    Against relion_postprocess 5.0.1 (4 random seeds) on the same halves and mask: the focus mask above DIP_FR, beta-gal
    4,452 in its auto mask and in a mask cutting 20 % of the density: largest difference per shell 0.027 - 0.051 /
    0.014 - 0.023 / 0.015 - 0.024 (0.021 / 0.016 / 0.015 against RELION's 4-seed mean: its one draw per run), the same
    resolution as RELION's seeds (3.188 vs 3.188 - 3.218; 3.063 vs 3.034 - 3.124; 3.034 vs 3.034 A); before (the
    headline's first correction) 0.42 apart at shell k_r + 1 on the focus mask.
    The random phases are those of white noise's transform (Hermitian: the kz = 0 plane of independent random phases
    lost 64 % of its power in irfftn), and FSC_random is the mean of n_rand draws (seeds seed, seed + 1, ...): one draw
    put the 0.143 crossing of a beta-gal map (EMPIAR-10204) at 2.99 / 2.99 / 2.99 / 3.08 A for seeds 0-3 (the corrected FSC near
    the crossing varied by 0.004-0.01 between draws).
    Past k_r, where the mask alone still correlates the randomised halves strongly (FSC_random >= maputil.F_R_SKIP
    0.66), the formula divides a small difference by 1 - FSC_random <= 1/3 and does not measure: with a tight mask cut
    into strong density it dipped to 0.142 one shell past k_r (22.5 A) on a 3.25 A map, which was read as the
    resolution and set the refinement's alignment band. bridge: the FSC bridge rule (maputil.bridge_dip) - True:
    the rule in force (maputil.bridge_rule(): the job's own, else BRIDGE_RULE 2), 1 / 2: that rule, False: none.
    Rule 1 replaces such a run, when one of its shells is below 0.143 and the first two measured shells after it are
    at or above it, by the line from shell k_r to the first measured shell. Rule 2 never bridges: such a dip flags
    the mask (maputil.TIGHT_MASK) and the curve returned is the unmasked FSC - for the reported resolution and for a
    refinement's alignment band and weights alike (RELION's postprocess falls back the same way) - with the computed
    masked curve in the info (computed_curve, computed_shell) and the masked FSC of the halves high-passed at k_r over
    the dip as a diagnostic (computed for a flagged dip only). The decision travels with the curve: the returned curve carries it
    as attribute fsc_info (maputil.bridge_dip's info: rule, k_r, span, status, high_passed_fsc; fsc_info_of reads
    it; reports use it instead of a correction of their own), and info (a dict) receives it too. parts' f_m and f_r
    are unchanged (maputil.bridged_shells finds rule 1's bridged shells from them). fallback_window: a broad soft
    window (a helix: fscset.face_taper - its untapered FSC reads the box faces' step as signal) whose own corrected FSC
    is rule 2's fallback instead of the unmasked one.
    parts: also return (masked, randomised, unmasked FSC, k_r). k_r: randomise from this shell instead (e.g. one shell
    for two maps compared in one mask: the unmasked FSC of a whole map says little about a small masked region).
    On a GPU without room for its arrays (~40 n^3 bytes: shells, both spectra, one randomisation draw) it runs on the
    CPU with the same numbers (the phases are drawn on the CPU anyway): a box-450 Refine3D on a 24 GB Apple M4 Pro
    failed here at iteration 5 with 11.6 GB of its own state on the GPU. weight: fsc_weight_mode (half / full).
    note: record a rule-2 fallback (maputil.note_fallback; False: a trial whose caller records it or measures in
    another mask instead - measurable_mask). leakage: the second (LEAK_TH) correction's version for this call
    (maputil.leakage_version: 0 / False none, True / a number / text that version); None: the one in force
    (maputil.fsc_leakage_version: a job's own, FSC_LEAKAGE outside any job; fscset.relion_curve asks for 0).
    shared_k: the band (shells) the two halves share by construction - leak_dip leaves no dip shell inside it out; None:
    the shared_band_scope in force (maputil.shared_band_shell), 0: none.
    leak_k: the second correction randomised from this shell instead of this pair's own unmasked LEAK_TH crossing
    (with k_r: several curves that form one ratio randomised on the same shells - denmod.cross_validated)."""
    n = h1.shape[0]
    dev = h1.device
    if gpu.large_mps_volume(dev, n) or (gpu.is_gpu(dev) and 40 * n ** 3 > _fsc_free(dev, n)):
        cpu = torch.device("cpu")
        r = corrected_masked_fsc(h1.to(cpu), h2.to(cpu), mask.to(cpu), seed, parts, k_r, n_rand, weight, bridge=bridge,
                                 info=info, fallback_window=None if fallback_window is None else fallback_window.to(cpu),
                                 note=note, leakage=leakage, relion=relion, fill=fill, shared_k=shared_k, leak_k=leak_k)
        if parts:
            out = tuple(x.to(dev) if torch.is_tensor(x) else x for x in r)
            return (keep_fsc_info(out[0], r[0]),) + out[1:]
        return keep_fsc_info(r.to(dev), r)
    sh, m, full = _fsc_plan(h1, h2)     # (the shells and the half maps' spectra made once for all the FSCs here)
    shells = (sh, m)
    weight = fsc_weight_mode(weight)
    fill = FILL_DIPS if fill is None else bool(fill)
    fts = [torch.fft.rfftn(h) for h in (h1, h2)]
    f_un = _fsc_spectra(*fts, *shells, weight=weight)
    if k_r is None:
        k_r = randomise_from(f_un)
    rand = relion_randomised(n, k_r, h1.device) if relion else (full >= k_r)
    full = None
    f_m = _fsc_spectra(torch.fft.rfftn(h1 * mask), torch.fft.rfftn(h2 * mask), *shells, weight=weight)
    # Preserve the CPU sequence on every device (a CUDA generator's stream differs from the CPU's
    # for one seed, and with 3 draws a count's ParticleCurve resolution moved across low_res_a: B 135 on the CPU, 145 on
    # CUDA from the same images)
    noise = _fsc_noise(tuple(h1.shape), seed, 2 * max(1, int(n_rand)), dev)
    from .maputil import leakage_version
    leak_ver = 0 if relion else leakage_version(leakage)
    k_l = None
    if leak_ver:
        below = torch.nonzero(f_un[k_r + 1:] < LEAK_TH)
        offset = int(below[0]) if len(below) else 0
        if offset > 0:
            k_l = offset + k_r + 1
        if leak_k is not None:
            k_l = int(leak_k) if int(leak_k) > k_r + 1 else None
    # The second cutoff depends only on the unmasked FSC. Share each host
    # transfer and noise FFT when there is space for one more real half.
    together = k_l is not None and gpu.is_gpu(dev) and _fsc_free(dev, n) > 48 * n ** 3
    args = (fts, mask, noise)
    if together:
        rand2 = (sh if m is None else _fsc_shells(n, dev)[2]) >= k_l
        f_r, f_r2 = _randomised_curves(*args, (rand, rand2), shells, weight, f_m, nested=True)
        del rand2
    else:
        f_r, = _randomised_curves(*args, (rand,), shells, weight, f_m)
    f = f_m.clone()
    hi = torch.arange(len(f), device=f.device) >= (relion_corrected_from(k_r) if relion else k_r + 1)
    f[hi] = (f_m[hi] - f_r[hi]) / (1 - f_r[hi]).clamp_min(1e-6)
    binfo = {}
    if relion:
        leakage = 0
    elif fill:
        f, filled = fill_recovering(f, f_m, k_r + 1, first_dip_end(f_r, k_r))
        if filled:
            binfo["dip_filled"] = filled
    if bridge is not False and bridge is not None:
        rule = bridge_rule() if bridge is True else int(bridge)
        f_hp = None
        if rule != 1 and tight_mask_dip(f, f_r, k_r) is not None:
            # a diagnostic beside the flag: the masked FSC of the halves high-passed at k_r (the shells the
            # randomisation replaces), without the correlation the mask carries up from below k_r
            hp = [torch.fft.rfftn(torch.fft.irfftn(ft * rand, s=h1.shape) * mask) for ft in fts]
            f_hp = _fsc_spectra(*hp, *shells, weight=weight)
            del hp
        f_fb = f_un
        if rule != 1 and fallback_window is not None and tight_mask_dip(f, f_r, k_r) is not None:
            # the window is a broad soft mask of its own: its FSC corrected too (the window alone spreads a sharp
            # fall's signal past it - a helix band-limited at 4.2 A read 3.45 A tapered, 4.2 A corrected in it)
            f_fb = corrected_masked_fsc(h1, h2, fallback_window, seed=seed, n_rand=n_rand, weight=weight, bridge=False,
                                        leakage=leakage, shared_k=shared_k)
            binfo["fallback"] = FALLBACK_WINDOW_TEXT
        c, span = bridge_dip(f, f_r, k_r, rule=rule, f_hp=f_hp, info=binfo, f_un=f_fb)
        if span is not None or binfo.get("source") == "unmasked":
            f = torch.as_tensor(c, dtype=f.dtype, device=f.device)
        if binfo.get("source") == "unmasked" and note:     # never silent (maputil.note_fallback)
            from .maputil import note_fallback
            note_fallback(binfo, n)
    else:
        binfo.update(rule=0, k_r=k_r, span=None, status=None)
    if binfo.get("source") != "unmasked" and leak_ver:
        if k_l is not None:
            if not together:
                rand2 = (sh if m is None else _fsc_shells(n, dev)[2]) >= k_l
                f_r2, = _randomised_curves(*args, (rand2,), shells, weight, f_m)
                del rand2
            f2 = (f_m - f_r2) / (1 - f_r2).clamp_min(1e-6)
            drop_kept_noise(noise)                  # (not held beside the judge's own draws)
            dinfo, judged = {}, []
            dip = leak_dip(f2, k_l, leak_ver,
                           null=lambda: leak_null_rms(h1, h2, mask, shells, weight, at=(k_l + 2, k_l + 3)),
                           judge=lambda: leak_judge_curve(f_m, f_r2, n_rand, fts, k_l, mask, shells, weight, seed,
                                                          tuple(h1.shape)),
                           info=dinfo, judged=judged, shared_k=shared_k)
            if judged:                                  # (a two-shell dip passed on LEAK_DIP_DRAWS draws: that curve)
                f2 = judged[0]
            filled2 = []
            if FILL_DIPS if fill is None else fill:
                f2, filled2 = fill_recovering(f2, f, k_l, min(k_l + LEAK_RECOVER, len(f2) - 1), stop=k_l + 2)
            low = (torch.arange(len(f), device=f.device) >= k_l) & (f2 < f) & ~dip
            if bool(low.any()):
                f = torch.where(low, f2, f)
            binfo.update(leak_k=k_l, leak_shells=int(low.sum()), **dinfo)
            if filled2:
                binfo["leak_dip_filled"] = filled2
    binfo["leak_version"] = leak_ver if binfo.get("source") != "unmasked" else 0
    if info is not None:
        info.update(binfo)
    f.fsc_info = binfo
    f.fsc_random = f_r           # (the randomised-phase and masked FSCs behind it, for measurable_mask: not in the
    f.fsc_masked = f_m           # info, a dict)
    return (f, f_m, f_r, f_un, k_r) if parts else f


# corrected_masked_fsc: RELION's correction randomises from the shell where the unmasked FSC drops below 0.8, so the
# correlation of the shells below the 0.143 crossing that a tight mask carries past it is never subtracted when they
# lie under 0.8 - all of them for maps that never reach 0.8 (pure-noise halves sharing a 15 A start, box 64, a 3 % mask:
# 10.5 A reported, unmasked 14.8 A). A second correction randomises from the first shell where the unmasked FSC falls
# below LEAK_TH (k_l: every shell the halves share above it intact) and from that shell on the curve keeps the lower
# value. Static halves sharing a 15 A low-pass under noise, box 64 at 2.5 A/px, 3 % mask
# (tests/test_fsc_leakage.py): 13.3 -> 16.0 A (FSC_RULE relion; first_below 12.3 -> 14.6 A, interpolated 12.4 -> 14.7 A;
# unmasked 16.0 A), the same with version 2. Randomising from the last shell above LEAK_TH instead (one shell earlier)
# left the static case at 13.3 A. The first randomised shells are corrected too, except where they dip (leak_dip): the
# mask spreads the intact shells' correlation into shells k_l and k_l + 1 as into RELION's first randomised shells, and
# a dip there that the curve leaves again is not a measurement.
# Version 1 (maputil.FSC_LEAKAGE_VERSIONS) judged each of the two shells by its own next two, so a dip spanning both
# kept its first shell. Version 2 also leaves out a dip of both shells, but only when the curve recovers clearly after
# it: shells k_l + 2 and k_l + 3 above LEAK_TH by more than LEAK_DIP_Z x the mask's null spread there (leak_null_rms:
# the larger of the halves' own null - (h1 - h2) x mask against (h1 + h2) x mask, its spread over +-3 shells - and
# white noise in the mask, white_fsc_sd), because in masks with few independent samples per shell noise makes
# the same pattern. The test is made on the second correction's curve from LEAK_DIP_DRAWS draws (leak_judge_curve; the
# job's own n_rand draws extended, so the same as n_rand = 16), asked only when the job's own curve shows the pattern:
# with 4 draws the recovery shells moved by ~0.02 with the seed, the whole margin, and the decision followed the seed.
# A dip that passes is left out and that 16-draw curve is the one kept; one that does not keeps the job's own curve
# and version 1's rule, so on halves where no dip passes version 2 reads exactly as version 1. The white-noise floor
# is computed from the mask's own spectrum (white_fsc_sd: exact, no draws; kept per mask); it was the rms of white
# pairs, which left it +-15 % with the seed at 16 pairs (the reference pair below 1.60 - 2.54, one seed of ten
# rejected), +-7 % at 64. Cost, for a curve with the pattern only (it recurs on every call for that map and mask:
# each refinement iteration and model, the FSC set's masks, Sharpen, Class3D's classes): the LEAK_DIP_DRAWS - n_rand
# more draws use the job's own noise sequence, drawn once on the CPU and kept as int16 phases (extra_phases), and on
# the CPU their FSC sums are one sparse product (_shell_sum_matrix). On 16 CPU threads (a shared machine; normal call =
# a corrected FSC with both corrections, n_rand 4; two runs): box 192 normal 0.55 s, the pattern's extra 1.1 - 1.3 s
# on the first call and 0.5 - 0.65 s after (1.9 - 2.2 x a normal call; the reference pair 0.46 - 0.51 s with version
# 1, 1.6 - 2.0 s first, 0.9 - 1.0 s after); box 256 normal 1.6 - 1.9 s, extra 3.6 - 3.7 / 1.5 - 1.6 s (1.85 - 1.97 x);
# box 360 normal 6.4 - 6.7 s, extra 10.0 - 10.9 / 4.6 - 4.7 s (1.7 x). Before: 64 white pairs and the draws, none
# kept, +16 s at box 256 and +45 s at box 360 on every call. On a GPU the draws' phases are copied there (47 MB a volume
# at box 360) and the FFTs run there: an RTX 5090, box 360, normal 1.3 - 1.5 s, the pattern's call 6.3 s the first time
# (CPU draws) and 1.48 s after.
# The spread is never below the white spread (white_fsc_sd: 0.98 - 1.03 x the sd of 1000 white pairs) but can be above
# it: against Monte-Carlo spreads of white halves in the same masks it reads 0.94 - 1.0 x at box 64 (k 12 / 22, within
# that check's own error) and 0.96 - 2.2 x at box 256 at small k (the halves' local spread reads high there). So the
# "z" in fsc_info's leak_dip_two is a ratio to it, LEAK_DIP_Z 1.6 is ~1.6 true spreads at box 64 (where it was chosen)
# and more at large boxes (genuine dips then fall back to version 1's rule: the safe side). With the 4-pair floor of
# the first version of this test the spread read 25 - 30 % low at box 64 (1.6 was then ~1.2 true spreads).
# The case it was made for, a reference half-map pair (box 192 at 2.149 A/px, a mask of 2.2 % of the box; k_l 43,
# second-correction curve 0.037 / 0.139 / 0.186 / 0.217 at shells 43 - 46 for seed 0): none 7.80 A (interpolated;
# 7.93 A by FSC_RULE relion); version 1 9.65 A (9.82 A) on 8 of 10 seeds that share no draws (0, 4, ..., 36), 7.93 -
# 7.97 A on the 2 where the curve has a one-shell dip; version 2 7.93 - 8.05 A on all 10 (and on seeds 1 - 9: 17 of 17),
# the 13 two-shell dips at ratios 1.71 - 2.63, all left out. With 4 draws and 4 white pairs version 2 had read 7.9 -
# 8.1 A on 7 of the 10 and 9.65 A on 3 (dips rejected at 1.01 - 1.40; seed 0 1.81: 8.01 A). A map of the same particles refined here read 7.85 A in that mask; the
# ~0.2 A of version 2 against none is the second correction past the dip (0.186 / 0.217 at shells 45 / 46 for RELION's
# 0.334 / 0.322), not the dip.
# Synthetic halves at box 64, read more than a shell finer than the curve with no dip left out (scripts/
# fsc_leak_dip_eval.py; tests/test_fsc_leakage.py has one null condition and a seed-stability case):
#   - choosing LEAK_DIP_Z (seeds 5000 - 5099 and 6000 - 6099, so these are in-sample): null halves (a low-pass to 15 or
#     12 A under noise, nothing shared past it; soft spheres of 0.3 - 3 % of the box; 8 conditions, each 100 seeds
#     twice - one condition reached the second correction on 69 and 73 of them): version 1 6 / 6 / 7 / 4 / 1 / 5 / 4 /
#     7 and 8 / 5 / 13 / 4 / 2 / 10 / 4 / 1 (0.5 % 15 A, 0.7 %, 0.5 % 12 A, 1 %, 3 %, 0.3 %, 0.7 % 12 A, 0.5 % lower
#     noise); every two-shell dip left out (the pattern alone, judged on 16 draws) 12 / 9 / 10 / 4 / 1 / 11 / 4 / 13 and
#     11 / 8 / 15 / 5 / 2 / 14 / 7 / 4; version 2 exactly version 1's counts in all 16. Two-shell dips of null halves
#     recovered to at most 0.77 spreads on 16 draws (43 dips; 1.35 on 4 draws). Halves sharing signal to Nyquist in a
#     0.7 % mask (60 seeds): read as RELION's correction alone (within a shell) 46 times with version 1, 57 with
#     version 2 (58 for the pattern alone); 12 signal dips, 1.39 - 5.19, one (1.39) rejected. Scaled by the
#     correction's gain 1 / (1 - f_r) the null and signal ratios overlapped on 4 draws (0.74 vs 0.77), so the spread
#     is not.
#   - held out (seeds 9000+ / 12000+; soft spheres of 0.3 - 0.7 %, a 1:1:3 ellipsoid, a mask from the
#     particle, a hard-edged sphere, a more compact particle; boxes 64 and 96; 16 null conditions with a second
#     correction): version 2 exactly version 1's counts in all 16 (59 in all; the pattern alone more in 13, e.g. 2 vs
#     8, 3 vs 10); null dips at most 1.30 on 16 draws (39 dips; 1.43 on 4). Halves with signal (box 64 spheres 0.5 /
#     0.7 %, the hard sphere, noise 4 and 6; box 96 0.5 / 0.7 %; box 128 0.7 %; 317 maps): read more than a shell
#     coarser than RELION's correction alone 24 times with version 1, 7 with version 2, never more in a condition; the
#     smallest signal dip 1.56 (rejected: version 1's rule), the next 2.15.
#   - LEAK_DIP_Z stays 1.6: the tuning nulls alone (<= 0.77 on 16 draws) would allow ~1.0, but held-out nulls reached
#     1.30; the margin is null 0.77 / 1.30 against signal 1.39 / 1.56 (both rejected), the reference pair 1.71 - 2.63.
#     (Counts and ratios with the white floor from white_fsc_sd; with the 64 pairs every count was the same and the
#     ratios 0.76 / 1.27, 1.39 / 1.56, 1.76 - 2.90.)
# At box 128 (k_l ~22, 0.5 % and 1 % masks) neither version read null halves finer: the exposure grows as fewer
# Fourier samples per shell fall in the mask (small k_l, small mask), so coarse maps in tight masks (binned, stain,
# subtomogram averages) are where the versions differ. Real half maps in their own masks (beta-gal 5k / 10k / 20k / 80k
# / 153k, box 320, masks 2.1 %; T20S D7 3.4 %; our C3 set 1.1 % before and after CtfRefine; each at the job's own
# bridge rule, remeasured): version 2 = version 1 on all 8 (no two-shell dip); version 1 vs none: unchanged on 6, the two 1.1 % masks 2.965 -> 2.987 A and 2.882 -> 2.902 A.
# On for jobs that store it (maputil.fsc_leakage_version: job parameter fsc_leakage = the version, 1 or 2; a job made
# before the parameter: none; CELERIS_FSC_LEAKAGE overrides: maputil). Jobs with fsc_relion also report RELION's
# correction alone beside it (fsc_relion, fscset.relion_curve "corrected_relion"): relion_postprocess's number, 0.01 -
# 0.15 A finer on HIV CA half maps in RELION's mask; on phantoms in tight masks this correction tracks the truth and
# RELION's alone reads finer than it (scripts/fsc_leakage_truth_eval.py).
LEAK_TH = 0.143
LEAK_DIP_Z = 1.6        # version 2's two-shell dip: its two recovery shells above LEAK_TH by more than this x the null
LEAK_NULL_HW = 3        # spread (leak_null_rms over +-LEAK_NULL_HW shells)
LEAK_DIP_DRAWS = 16     # draws of the second correction's randomised FSC behind a two-shell decision (comment above)


def two_shell_dip(f2: torch.Tensor, k_l: int) -> bool:
    """Whether the second correction's curve has version 2's two-shell pattern: shells k_l and k_l + 1 below LEAK_TH,
    k_l + 2 and k_l + 3 at or above it (NaN is neither)."""
    n = len(f2)
    if not (0 <= k_l and k_l + 3 < n):
        return False
    c = f2[k_l:k_l + 4].detach().cpu().double().tolist()     # (to the host first: MPS has no float64)
    return c[0] < LEAK_TH and c[1] < LEAK_TH and c[2] >= LEAK_TH and c[3] >= LEAK_TH


_PHASES: dict = {}                 # extra_phases' one entry: (shape, seed) -> [int16 phase angles of volumes 0, 1, ...]
PHASE_SCALE = 32767 / math.pi      # int16 per radian: steps of 1e-4 rad


def _phase_of(v: torch.Tensor) -> torch.Tensor:
    return (torch.fft.rfftn(v).angle() * PHASE_SCALE).round().to(torch.int16)


def _phase_draws(key: tuple, first: int, count: int):
    """(i, int16 phases of volume i) for i = first .. count - 1 of torch.Generator("cpu").manual_seed(seed)'s sequence,
    one at a time: the generator resumed from phase_noise's end when that drew exactly `first` volumes (_NOISE_END),
    else the volumes before `first` drawn again and dropped."""
    end = _NOISE_END.get(key)
    if end is not None and end[0] == first:
        g = torch.Generator(device="cpu")
        g.set_state(end[1])
        start = first
    else:
        g = torch.Generator(device="cpu").manual_seed(key[1])
        start = 0
    for i in range(start, count):
        v = torch.randn(key[0], generator=g)
        if i >= first:
            yield i, _phase_of(v)
        del v


def extra_phases(shape: tuple, seed: int, first: int, count: int):
    """The phases (rfftn angles, int16 at PHASE_SCALE) of phase_noise(shape, seed)'s volumes first .. count - 1, drawn
    in sequence on the CPU as phase_noise draws them, so the same numbers on every device (to the 1e-4 rad steps): an
    iterable of them in order. Kept for the last (shape, seed) when they fit phase_noise's budget: an int16 angle per
    rfftn voxel is a quarter of a float32 volume's bytes (24 volumes of a box 360 1.1 GB, box 450 2.2 GB), and drawing
    them (randn 0.12 s, rfftn and angle 0.05 s a volume at box 360 on 16 CPU threads) is most of a two-shell decision's
    first call. Over the budget (estimated before anything is drawn: count - first volumes) they are drawn one at a
    time as the caller uses them and not kept - one pair in memory, as the draws before the cache. Entries below
    `first` of a kept list are None until a call asks for them (a later call with a smaller `first` refills them)."""
    key = (tuple(int(x) for x in shape), int(seed))
    first, count = int(first), int(count)
    per = 2 * key[0][0] * key[0][1] * (key[0][2] // 2 + 1)
    with _NOISE_LOCK:
        have = _PHASES.get(key, [])
        if len(have) >= count and all(x is not None for x in have[first:count]):
            return have[first:count]
        kept = sum(1 for x in have if x is not None)
        if (count - first + kept) * per > _noise_budget():
            if kept and (count - first) * per <= _noise_budget():
                _PHASES.clear()                     # (the old entry makes room for this one)
                have, kept = [], 0
            else:
                return (x for _, x in _phase_draws(key, first, count))
        out = list(have[:count]) + [None] * max(0, count - len(have))
        for i, x in _phase_draws(key, first, count):
            if out[i] is None:
                out[i] = x
        _PHASES.clear()
        _PHASES[key] = out
        return out[first:count]


_SHELL_SUMS: dict = {}             # _shell_sum_matrix's one entry: (n, weight mode) -> sparse CSR matrix


def _shell_sum_matrix(n: int, weight: str | None):
    """(n // 2 + 1) x (all rfftn voxels of an n^3 map) CSR matrix on the CPU summing the voxels of each shell (values:
    _fsc_spectra's weights): one sparse product sums cross and powers of all shells at once - 6 vs 17 ms a pair at box
    192, 79 vs 149 ms at 360 on 16 threads (index_add over the shells' voxels serialises on few bins)."""
    key = (int(n), fsc_weight_mode(weight))
    with _NOISE_LOCK:
        if key in _SHELL_SUMS:
            return _SHELL_SUMS[key]
    sh, cols, full = _fsc_shells(n, torch.device("cpu"))
    cols = cols.long()
    w = _full_weights(n, cols) if key[1] == "full" else torch.ones(len(cols))
    order = torch.argsort(sh, stable=True)
    nb = n // 2 + 1
    crow = torch.zeros(nb + 1, dtype=torch.long)
    crow[1:] = torch.cumsum(torch.bincount(sh, minlength=nb), 0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # ("sparse CSR support is in beta")
        S = torch.sparse_csr_tensor(crow, cols[order], w[order].float(), (nb, full.numel()), check_invariants=False)
    with _NOISE_LOCK:
        _SHELL_SUMS.clear()
        _SHELL_SUMS[key] = S
    return S


def more_randomised(fts: list, k0: int, masks: list, shells: tuple, weight, seed: int, have: int, total: int,
                    shape: tuple) -> list:
    """[sum over draws have .. total - 1 of the FSC of the halves (spectra fts) phase-randomised from shell k0, in each
    mask] - the draws corrected_masked_fsc's randomisation would make with n_rand = total (its volumes 2 have ..
    2 total - 1, from extra_phases: kept, so a later call on this grid draws nothing; their angles in steps of 1e-4 rad,
    so the sums differ from n_rand = total's at the 1e-4 level). Each half = its spectrum below k0 (one inverse FFT per
    call) + the amplitudes from k0 with the draw's phases. On the CPU the FSC's sums are one sparse product
    (_shell_sum_matrix; the float sums of _fsc_spectra in another order: within 1e-7), on a GPU _fsc_spectra."""
    dev = fts[0].device
    have, total = int(have), int(total)
    hi = _rounded_shells(shape[0], dev, torch.int32) >= k0
    amp = [torch.where(hi, ft.abs(), 0) for ft in fts]
    low = [torch.fft.irfftn(torch.where(hi, 0, ft), s=shape) for ft in fts]
    del hi
    S = None if gpu.is_gpu(dev) else _shell_sum_matrix(shape[0], weight)
    ang = iter(extra_phases(tuple(shape), seed, 2 * have, 2 * total))

    def fsc(fa, fb):
        if S is None:
            return _fsc_spectra(fa, fb, *shells, weight=weight)
        x, y = torch.view_as_real(fa).reshape(-1, 2), torch.view_as_real(fb).reshape(-1, 2)
        st = torch.empty(len(x), 3)
        torch.mul(x[:, 0], y[:, 0], out=st[:, 0]).addcmul_(x[:, 1], y[:, 1])
        torch.mul(x[:, 0], x[:, 0], out=st[:, 1]).addcmul_(x[:, 1], x[:, 1])
        torch.mul(y[:, 0], y[:, 0], out=st[:, 2]).addcmul_(y[:, 1], y[:, 1])
        o = S @ st
        return o[:, 0] / (torch.sqrt(o[:, 1]) * torch.sqrt(o[:, 2])).clamp_min(1e-30)

    acc = None
    for i in range(have, total):
        r = []
        for j in range(2):
            a = next(ang).to(dev, non_blocking=True).float().mul_(1 / PHASE_SCALE)
            p = torch.polar(amp[j], a)
            del a
            x = torch.fft.irfftn(p, s=shape)
            del p
            r.append(x.add_(low[j]))
        if len(masks) == 1:
            got = [fsc(torch.fft.rfftn(r[0].mul_(masks[0])), torch.fft.rfftn(r[1].mul_(masks[0])))]
        else:
            got = [fsc(torch.fft.rfftn(r[0] * mk), torch.fft.rfftn(r[1] * mk)) for mk in masks]
        acc = got if acc is None else [x + y for x, y in zip(acc, got)]
        del r
    return acc


def leak_judge_curve(f_m: torch.Tensor, f_r2: torch.Tensor, n_rand: int, fts: list, k_l: int, mask: torch.Tensor,
                     shells: tuple, weight, seed: int, shape: tuple) -> torch.Tensor:
    """The second correction's curve from LEAK_DIP_DRAWS draws (f_r2: the mean of the first n_rand, extended by
    more_randomised; the same as with n_rand = LEAK_DIP_DRAWS) - the curve version 2's two-shell decision is made on
    (leak_dip judge=)."""
    have = max(1, int(n_rand))
    if have < LEAK_DIP_DRAWS:
        more = more_randomised(fts, k_l, [mask], shells, weight, seed, have, LEAK_DIP_DRAWS, shape)[0]
        f_r2 = (f_r2 * have + more) / LEAK_DIP_DRAWS
    return (f_m - f_r2) / (1 - f_r2).clamp_min(1e-6)


_WHITE_SD: dict = {}               # white_fsc_sd's one entry: _mask_key -> {shell: spread}


def _mask_key(mask: torch.Tensor) -> tuple:
    """A content key of a mask: shape and the blake2b hash of its float32 bytes (box 360: 0.3 s on the CPU). Sums and
    first moments alone were not unique: a centred 9 x 9 x 9 cube and a 3 x 9 x 27 slab of ones matched and the slab got
    the cube's floor, 15 % off."""
    import hashlib
    b = mask.detach().to("cpu", torch.float32).contiguous().numpy()
    return tuple(mask.shape), hashlib.blake2b(b, digest_size=16).hexdigest()


def white_fsc_sd(mask: torch.Tensor, ks) -> dict:
    """{shell k: the standard deviation of the FSC of two independent white-noise maps multiplied by mask, in shell k}
    (shells as _fsc_shells: round(|k|) over the whole sphere), exact for Gaussian noise to first order in the
    denominators: Var = sum_{k, k' in S} |W(k - k')|^2 / (|S| W(0))^2, W = FT(mask^2), computed as sum_r R(r) h_S(r)^2
    with R the autocorrelation of mask^2 and h_S(r) = sum_{k in S} exp(i k r) - one FFT pair for R, one inverse FFT per
    shell (the variance of the cross term over the product of the powers' means; the half grid's counting of the
    kx = 0 plane and "full" weights not modelled). Against the rms of Monte-Carlo pairs in the same masks: 1000 pairs,
    box 64, soft spheres of 0.3 - 3 %: within 2 % at shells 8 - 20, 3 - 7 % below that rms smoothed over +-3 shells
    (the floor before: 64 pairs, smoothed); 400 pairs, box 48, 1 %: within 10 % from shell 6 (11 % high at shell 4); a
    reference half-map pair's mask (2.2 % of the box) at the shells of its two-shell dip 0.0197 / 0.0193, 256 pairs
    smoothed the same. Computed on the CPU in float64 (~48 n^3 bytes: 2.1 GB at box 360, 6 GB at 512 - not on a GPU
    that a refinement fills; the same numbers on every device) and kept for the last mask (_mask_key: its bytes'
    hash): static masks, Sharpen and the FSC set's repeated calls compute it once (box 360: 0.8 s on 16 CPU threads)."""
    n = mask.shape[0]
    ks = tuple(int(k) for k in ks)
    fp = _mask_key(mask)
    have = _WHITE_SD.get(fp, {})
    need = [k for k in ks if k not in have]
    if need:
        m2 = mask.detach().cpu().double() ** 2
        R = torch.fft.irfftn(torch.fft.rfftn(m2).abs() ** 2, s=m2.shape)
        w0 = float(m2.sum())
        del m2
        full = _rounded_shells(n, "cpu", torch.int32)
        for k in need:
            h = torch.fft.irfftn((full == k).double(), s=mask.shape).mul_(float(n) ** 3)
            cnt = float(h.reshape(-1)[0])
            have[k] = float(torch.sqrt((R * h).mul_(h).sum().clamp_min(0))) / max(cnt * w0, 1e-30)
            del h
        del R
        _WHITE_SD.clear()
        _WHITE_SD[fp] = have
    return {k: have[k] for k in ks}


def leak_null_rms(h1: torch.Tensor, h2: torch.Tensor, mask: torch.Tensor, shells: tuple, weight: str | None = None,
                  at=None) -> np.ndarray:
    """The per-shell spread of an FSC without common signal in this mask (leak_dip's yardstick; numpy): the larger of
    the half maps' own null - the FSC of (h1 - h2) x mask against (h1 + h2) x mask, as corrected_masked_fscs' nulls,
    its spread over +-LEAK_NULL_HW shells about its local mean (fscset._local_spread) - and the spread of white noise
    in the mask (white_fsc_sd, at the shells `at`; None: every shell). Not divided by the correction's gain
    1 / (1 - f_r) (LEAK_DIP_Z)."""
    from .fscset import _local_spread
    d = _fsc_spectra(torch.fft.rfftn((h1 - h2) * mask), torch.fft.rfftn((h1 + h2) * mask), *shells, weight=weight)
    rms = _local_spread(np.nan_to_num(d.cpu().double().numpy()), LEAK_NULL_HW)
    ks = range(len(rms)) if at is None else [k for k in at if 0 <= k < len(rms)]
    white = np.zeros(len(rms))
    for k, v in white_fsc_sd(mask, ks).items():
        white[k] = v
    return np.maximum(rms, white)


def leak_dip(f2: torch.Tensor, k_l: int, version: int | None = None, null=None, info: dict | None = None,
             judge=None, judged: list | None = None, shared_k: float | None = None) -> torch.Tensor:
    """The dip of the first randomised shells in the second correction's curve: shells within k_l .. k_l + 1 below
    LEAK_TH whose next two shells are at or above it again (as at RELION's k_r, the mask spreads the intact shells'
    correlation into them) - not a measurement, corrected_masked_fsc does not take them (taken, a 2.92 A map in a
    1.1 % mask read 3.35 A). A dip further out, or a curve that stays below LEAK_TH, is taken (the lower value: no
    bridge). version None: maputil.leakage_version(True).
    Version 1 judged each of the two shells by its own next two, so a dip spanning both kept its first shell. Version
    2 leaves out such a two-shell dip too, but only when both shells after it lie above LEAK_TH by more than LEAK_DIP_Z
    x the mask's null spread there (null: per-shell numpy array, or a callable giving it - leak_null_rms -, asked only
    for such a dip; None: no spread, the pattern alone); otherwise as version 1 (the comment above LEAK_TH has the
    numbers). judge: a callable giving the curve of LEAK_DIP_DRAWS draws (leak_judge_curve) on which the two-shell
    test is made, asked only when f2 shows the pattern: shells k_l .. k_l + 1 are left out only if that curve recovers
    after them - k_l + 2 and k_l + 3 above LEAK_TH by more than LEAK_DIP_Z x the spread - whatever it reads at k_l + 1
    (more draws can lift k_l + 1 just over LEAK_TH; None: the test on f2); judged (a list) then receives that curve,
    which the caller uses in place of f2. A rejected dip keeps f2, the job's own draws, and version 1's rule: on null
    halves version 2 reads as version 1 unless a dip passes. info receives leak_dip (the shells left out) and, for a two-shell dip, leak_dip_two
    (z of the weaker recovery shell on the judged curve, None without a null or without the pattern there; accepted
    or not; draws: LEAK_DIP_DRAWS with a judge).
    shared_k: the band (shells) the halves share by construction (maputil.shared_band_scope; None: the scope in force,
    0: none): a dip shell at or below it is never left out - there the recovery after it can be the mask spreading that
    shell's own shared content, which its randomisation took out of the reference (info: leak_dip_in_band, the shells
    kept so)."""
    if shared_k is None:
        from .maputil import shared_band_shell
        shared_k = shared_band_shell()
    if version is None:
        from .maputil import leakage_version
        version = leakage_version(True)
    n = len(f2)
    nxt = torch.stack([torch.roll(f2, -1), torch.roll(f2, -2)]).min(0).values
    dip = (f2 < LEAK_TH) & (nxt >= LEAK_TH)
    near = torch.zeros_like(dip)
    near[k_l:k_l + 2] = True
    dip = dip & near
    dip[-2:] = False                                    # (version 1's rule, kept as it was)
    # (a two-shell dip starting inside the shared band: not judged - its first shell is kept, so no curve of more draws
    # replaces the job's own; the single-shell rule below leaves out no shell of the band either)
    two = version >= 2 and two_shell_dip(f2, k_l)
    if two and shared_k and k_l <= float(shared_k) + 1e-6:
        two = False
        if info is not None:
            info["leak_dip_two_in_band"] = True
    if two:
        g = f2 if judge is None else judge()
        c = g.detach().cpu().double().tolist()
        sd = null() if callable(null) else null
        if sd is None:
            z, ok = None, True
        else:
            sd = np.asarray(sd, np.float64)
            z = min((c[j] - LEAK_TH) / max(float(sd[j]), 1e-9) for j in (k_l + 2, k_l + 3))
            ok = z > LEAK_DIP_Z                         # (NaN: not)
        if ok:
            dip = dip.clone()
            dip[k_l] = True
            if judge is not None and judged is not None:
                judged.append(g)
        if info is not None:
            info["leak_dip_two"] = dict(z=None if z is None else round(float(z), 2), accepted=bool(ok),
                                        draws=None if judge is None else LEAK_DIP_DRAWS)
    if shared_k and bool(dip.any()):
        band = torch.arange(n, device=dip.device) <= float(shared_k) + 1e-6
        if bool((dip & band).any()):
            if info is not None:
                info["leak_dip_in_band"] = [int(i) for i in torch.nonzero(dip & band).reshape(-1).tolist()]
            dip = dip & ~band
    if info is not None:
        info["leak_dip"] = [int(i) for i in torch.nonzero(dip).reshape(-1).tolist()]
    return dip


def corrected_masked_fscs(h1: torch.Tensor, h2: torch.Tensor, masks: list, seed: int = 0, n_rand: int = 4,
                          weight: str | None = None, bridge=1, infos: list | None = None,
                          leakage: bool | int | str | None = None, nulls: list | None = None,
                          fill: bool | None = None, shared_k: float | None = None) -> list:
    """corrected_masked_fsc for several masks of the same two half maps, sharing what does not depend on the mask: the
    half maps' spectra, the unmasked FSC and its randomisation shell k_r, and each draw's phase-randomised maps (and
    the leakage correction's). Each curve is the one corrected_masked_fsc(h1, h2, mask, seed, n_rand=n_rand,
    weight=weight, bridge=bridge) returns (tests/test_mask_edge.py checks it); bridge 1 (rule 1) or False only: rule
    2's unmasked fallback is never made, so every curve is measured in its own mask (fscset.mask_edge_check: the FSC
    of a region). infos: a list that receives each curve's bridge decision (dict). leakage: the second (LEAK_TH)
    correction on / off or its version (maputil.leakage_version: True = the version in force, else FSC_LEAKAGE); None:
    the version in force, as corrected_masked_fsc. nulls: a list that receives, per mask,
    dict(fsc = the FSC of (h1 - h2) x mask against (h1 + h2) x mask, f_r = the randomised maps' FSC in the mask (the
    draws' mean), k_r): the difference holds the halves' noise only, independent of the sum when both halves carry
    the same noise power, and both are symmetrised as the half maps are, so its spread per shell is the null of an FSC
    in that mask for any point group or helical screw (fscset.mask_edge_check). On a GPU without room for ~48 n^3
    bytes it runs on the CPU (the curves come back on h1's device, the nulls stay on the CPU)."""
    if bridge not in (1, False, None):
        raise ValueError("corrected_masked_fscs: bridge 1 or False (rule 2 replaces the curve by the unmasked FSC)")
    n = h1.shape[0]
    dev = h1.device
    if gpu.large_mps_volume(dev, n) or (gpu.is_gpu(dev) and 48 * n ** 3 > _fsc_free(dev, n)):
        cpu = torch.device("cpu")
        r = corrected_masked_fscs(h1.to(cpu), h2.to(cpu), [m.to(cpu) for m in masks], seed, n_rand, weight, bridge,
                                  infos, leakage, nulls, fill=fill, shared_k=shared_k)
        return [keep_fsc_info(x.to(dev), x) for x in r]
    sh, m_, full = _fsc_plan(h1, h2)
    shells = (sh, m_)
    weight = fsc_weight_mode(weight)
    nr = max(1, int(n_rand))
    fts = [torch.fft.rfftn(h) for h in (h1, h2)]
    f_un = _fsc_spectra(*fts, *shells, weight=weight)
    k_r = randomise_from(f_un)
    noise = _fsc_noise(tuple(h1.shape), seed, 2 * nr, dev)
    from .maputil import leakage_version
    k_l = None
    leak_ver = leakage_version(leakage)
    if leak_ver:                                        # (corrected_masked_fsc's second correction, the same shell)
        below = torch.nonzero(f_un[k_r + 1:] < LEAK_TH)
        k_l = int(below[0]) + k_r + 1 if len(below) else None
        if k_l is not None and k_l <= k_r + 1:
            k_l = None

    def randomised(k0):
        """[FSC of the phase-randomised halves in each mask] for phases randomised from shell k0, the mean of the
        draws corrected_masked_fsc makes (the same noise volumes)."""
        rand = full >= k0
        acc = [torch.zeros(len(f_un), device=dev) for _ in masks]
        for i in range(nr):
            r = []
            for j, ft in enumerate(fts):
                ph = torch.fft.rfftn(_noise_on(noise[2 * i + j], dev))
                ph = _randomised_spectrum(ft, ph, rand)
                r.append(torch.fft.irfftn(ph, s=h1.shape))
                del ph
            for q, mk in enumerate(masks):
                acc[q] += _fsc_spectra(torch.fft.rfftn(r[0] * mk), torch.fft.rfftn(r[1] * mk), *shells, weight=weight)
            del r
        return [a / nr for a in acc]

    f_rs = randomised(k_r)
    f_r2s = randomised(k_l) if k_l is not None else [None] * len(masks)
    full = None
    if nulls is not None:
        dif, tot = h1 - h2, h1 + h2
        for mk, f_r in zip(masks, f_rs):
            nulls.append(dict(fsc=_fsc_spectra(torch.fft.rfftn(dif * mk), torch.fft.rfftn(tot * mk), *shells,
                                               weight=weight), f_r=f_r, k_r=k_r))
        del dif, tot
    out = []
    for mk, f_r, f_r2 in zip(masks, f_rs, f_r2s):
        f_m = _fsc_spectra(torch.fft.rfftn(h1 * mk), torch.fft.rfftn(h2 * mk), *shells, weight=weight)
        binfo = {}
        f = f_m.clone()
        hi = torch.arange(len(f), device=f.device) > k_r
        f[hi] = (f_m[hi] - f_r[hi]) / (1 - f_r[hi]).clamp_min(1e-6)
        if FILL_DIPS if fill is None else fill:                                   # (as corrected_masked_fsc)
            f, filled = fill_recovering(f, f_m, k_r + 1, first_dip_end(f_r, k_r))
            if filled:
                binfo["dip_filled"] = filled
        if bridge == 1:
            c, span = bridge_dip(f, f_r, k_r, rule=1, info=binfo)
            if span is not None:
                f = torch.as_tensor(c, dtype=f.dtype, device=f.device)
        else:
            binfo.update(rule=0, k_r=k_r, span=None, status=None)
        if f_r2 is not None:
            f2 = (f_m - f_r2) / (1 - f_r2).clamp_min(1e-6)
            drop_kept_noise(noise)                  # (not held beside the judge's own draws)
            dinfo, judged = {}, []
            dip = leak_dip(f2, k_l, leak_ver,
                           null=lambda mk=mk: leak_null_rms(h1, h2, mk, shells, weight, at=(k_l + 2, k_l + 3)),
                           judge=lambda mk=mk, f_m=f_m, f_r2=f_r2: leak_judge_curve(f_m, f_r2, nr, fts, k_l, mk, shells,
                                                                                    weight, seed, tuple(h1.shape)),
                           info=dinfo, judged=judged, shared_k=shared_k)
            if judged:                                  # (as corrected_masked_fsc)
                f2 = judged[0]
            filled2 = []
            if FILL_DIPS if fill is None else fill:
                f2, filled2 = fill_recovering(f2, f, k_l, min(k_l + LEAK_RECOVER, len(f2) - 1), stop=k_l + 2)
            low = (torch.arange(len(f), device=f.device) >= k_l) & (f2 < f) & ~dip
            if bool(low.any()):
                f = torch.where(low, f2, f)
            binfo.update(leak_k=k_l, leak_shells=int(low.sum()), **dinfo)
            if filled2:
                binfo["leak_dip_filled"] = filled2
        binfo["leak_version"] = leak_ver
        f.fsc_info = binfo
        if infos is not None:
            infos.append(binfo)
        out.append(f)
    return out


FALLBACK_WINDOW_TEXT = "the box's face-tapered window, phase-randomisation corrected"


def fsc_info_of(curve) -> dict | None:
    """The bridge decision a corrected curve carries (corrected_masked_fsc's fsc_info), or None."""
    return getattr(curve, "fsc_info", None)


def keep_fsc_info(new, old):
    """new (a copy / conversion of the curve old, a tensor) with old's fsc_info; returns new."""
    i = fsc_info_of(old)
    if i is not None and torch.is_tensor(new):
        new.fsc_info = i
        for a_ in ("fsc_random", "fsc_masked"):
            r = getattr(old, a_, None)
            if r is not None:
                setattr(new, a_, r.to(new.device) if torch.is_tensor(r) else r)
    return new


# A small particle in a large box. The half maps' noise is concentrated on the particle (haemoglobin below: the half
# difference's 12 - 24 A band has 3.9x the standard deviation at the centre that it has 100 A out); the phase-
# randomised halves of corrected_masked_fsc spread it, and the randomised shells, over the whole box, and a mask
# holding a few % of it keeps that share of their power but all of the correlation it carries up from the intact
# shells below k_r. So f_r overstates the mask's own correlation in f_m, and the correction subtracts too much
# wherever f_r is not small (tests/test_small_particle_mask.py: synthetic halves with such noise; white noise of the
# same power per shell does not show it).
# EMPIAR-10250 haemoglobin (64 kDa, ~65 A across, box 192 at 1.117 A/px = 214 A, 20,000 particles, C1, from 6NBC at
# 20 A; the final halves of a default Refine3D): the dynamic auto mask (2.1 % of the box, ~2.7 x the protein's volume,
# not cut into the density) has f_r 0.98 > f_m 0.96 at k_r - 1, where nothing is randomised, and f_r 0.66 - 0.90 over
# six shells past k_r (12, 17.9 A). Corrected FSC by the mask's extension (auto_mask extend_a 3 / 6 / 9 / 12 / 15 / 21
# / 30 / 40 A, 2.1 - 19 % of the box) at 16.5 A: 0.12 / 0.40 / 0.61 / 0.73 / 0.78 / 0.79 / 0.77 / 0.76, at 10.2 A:
# -0.09 / 0.14 / 0.28 / 0.30 / 0.29 / 0.26 / 0.21 / 0.17 - rising with the mask up to ~12 A of extension, where a
# correct correction falls (more solvent noise); first shell below 0.143 at 16.5 / 10.72 / 8.58 / 8.58 / 8.58 / 8.58 /
# 8.94 / 8.94 A, f_r at that shell 0.90 / 0.43 / 0.08 / 0.04 .. 0.02. The refinement aligned at 10.7 - 11.3 A for 8 of
# 10 iterations and reported 11.29 A (rule 2's unmasked fallback at the end; map vs 6NBC FSC 0.5 / 0.143 10.2 / 8.3 A).
# measurable_mask grows the dynamic auto mask in MASK_GROW_STEP_A steps, at most MASK_GROW_MAX_A (the extension then
# 21 A from the threshold surface: about cryoSPARC's loose mask), while the curve's crossing is decided by the
# correction - rule 2's fallback, or f_r >= F_R_CROSS at the first shell below 0.143 - and takes the first extension
# whose crossing is not (the curves are not monotone in the extension: a greedy stop at the first coarser step ended
# at 10.7 A); none: the mask and curve as before. Where f_r is below F_R_CROSS at the crossing (every refinement near
# its resolution: the crossing lies far past k_r) the mask is the mask as before, its curve the call as before.
# Measured (3 replicates each, identical to 0.02 A): haemoglobin from 6NBC reported 11.29 -> 7.94 A, map vs 6NBC FSC
# 0.5 / 0.143 10.23 / 8.52 -> 10.09 / 6.64 A (mask grown 9 A, ~4.6 % of the box; a static mask: 9.75 / 7.02 A); from
# InitialModel's map 9.32 -> 9.75 A reported, 11.57 / 7.56 -> 11.94 / 7.36 A. Beta-gal 3,980 (box 450, D2): the gate
# never fires, 3.11 A, same bands, maps equal within 2e-8.
# The trigger also needs the bias's own sign (BIAS_MIN): a crossing set by the correction alone fires on ordinary
# particles whose FSC falls steeply right past k_r (a refinement's first masked iterations from a merged, low-passed
# start: both halves share it up to the low-pass edge; binned data near Nyquist). One shell below k_r nothing is
# randomised, so f_r there differs from f_m only by what the mask spreads from the randomised shells above; noise
# concentrated on the particle and spread over the box by the randomisation makes it higher (haemoglobin's final
# halves, default mask: f_r - f_m +0.009 .. +0.014 at k_r - 1), uniform noise leaves it lower (beta-gal 3,980 at
# 3.11 A: -0.013 .. -0.023). Without it the trigger fired on synthetic halves sharing one map to a 20 A edge (every
# particle size tried) and once on beta-gal from a 20 A merged start (bias -0.010); with it neither grew, binned CB1
# (box 64, 3.87 A/px) never triggered.
MASK_GROW_STEP_A = 3.0
MASK_GROW_MAX_A = 18.0
F_R_CROSS = 0.2
BIAS_MIN = 0.0


def mask_grow_on() -> bool:
    """measurable_mask's switch: on unless CELERIS_MASK_GROW=0 (refine_particles' mask_grow=None and jobs.report_mask
    read it; there is no job setting)."""
    return os.environ.get("CELERIS_MASK_GROW", "1").strip() != "0"


def _crossing_shell(f, thr: float = 0.143) -> int | None:
    """The first shell (>= 1) below thr of a curve, or None."""
    c = torch.as_tensor(f).float().nan_to_num(-1.0)
    below = torch.nonzero(c[1:] < thr)
    return int(below[0]) + 1 if len(below) else None


def _mask_decides(f, f_r, info: dict, k_r: int) -> bool:
    """Whether a corrected curve's 0.143 crossing is decided by the mask correction: rule 2's unmasked fallback, or
    the randomised-phase FSC at the first shell below 0.143 (past k_r) >= F_R_CROSS."""
    if info.get("source") == "unmasked":
        return True
    if f_r is None or k_r is None:
        return False
    k = _crossing_shell(f)
    return k is not None and k > k_r and k < len(f_r) and float(f_r[k]) >= F_R_CROSS


def _mask_bias(f) -> float | None:
    """f_r - f_m one shell below k_r of a corrected_masked_fsc curve (its fsc_random / fsc_masked / fsc_info), or None:
    > 0 is the sign of noise concentrated on the particle that the randomised halves spread over the box."""
    fr, fm, k = getattr(f, "fsc_random", None), getattr(f, "fsc_masked", None), (fsc_info_of(f) or {}).get("k_r")
    if fr is None or fm is None or k is None or not 1 <= k <= len(fr):
        return None
    return float(fr[k - 1] - fm[k - 1])


def measurable_mask(make, h1: torch.Tensor, h2: torch.Tensor, mask: torch.Tensor, extend_a: float, first=None,
                    step_a: float = MASK_GROW_STEP_A, max_a: float = MASK_GROW_MAX_A, note_kept: bool = True, **kw):
    """(mask, corrected FSC, record) for an automatic solvent mask. first: the corrected masked FSC of h1 / h2 in mask
    (corrected_masked_fsc with note=False), else measured here (kw passed on). When its 0.143 crossing is decided by
    the mask correction (_mask_decides) and the bias shows (_mask_bias > BIAS_MIN), make(extend_a + j step_a),
    j = 1, 2, ... (at most max_a added) are measured and the first whose crossing the correction does not decide is
    returned with its curve; when none is, or the bias does not show, mask and its curve as they were. A rule-2
    unmasked fallback kept is recorded (maputil.note_fallback; note_kept=False: the caller measures again in the mask
    returned and records it then), as without this step. record: None when the crossing
    was not decided by the correction; else dict(bias, tried (the extensions were measured), grown_a (the extension
    added, 0: none), extend_a, k_r, cross (first shells below 0.143 of the masks measured), f_r (randomised-phase FSC
    there), share (their shares of the box), fallback (the kept curve is the unmasked fallback))."""
    n = h1.shape[0]
    f = first if first is not None else corrected_masked_fsc(h1, h2, mask, note=False, **kw)
    info = fsc_info_of(f) or {}
    k_r = info.get("k_r")
    if not _mask_decides(f, getattr(f, "fsc_random", None), info, k_r):
        return mask, f, None

    def note(rec_, f_, mk_):
        k_, fr_ = _crossing_shell(f_), getattr(f_, "fsc_random", None)
        rec_["cross"].append(k_)
        rec_["f_r"].append(round(float(fr_[k_]), 3) if k_ is not None and fr_ is not None and k_ < len(fr_) else None)
        rec_["share"].append(round(float(mk_.mean()), 4))

    bias = _mask_bias(f)
    rec = dict(bias=None if bias is None else round(bias, 4), tried=False, grown_a=0.0, extend_a=float(extend_a),
               k_r=k_r, cross=[], f_r=[], share=[], fallback=info.get("source") == "unmasked")
    note(rec, f, mask)
    if bias is not None and bias > BIAS_MIN:
        rec["tried"] = True
        j = 1
        while j * step_a <= max_a + 1e-6:
            mk = make(float(extend_a) + j * step_a)
            f2 = corrected_masked_fsc(h1, h2, mk, note=False, **kw)
            note(rec, f2, mk)
            i2 = fsc_info_of(f2) or {}
            if not _mask_decides(f2, getattr(f2, "fsc_random", None), i2, i2.get("k_r")):
                rec.update(grown_a=j * step_a, extend_a=float(extend_a) + j * step_a, fallback=False)
                return mk, f2, rec
            del mk, f2
            j += 1
    if rec["fallback"] and note_kept:
        from .maputil import note_fallback
        note_fallback(info, n)           # (never silent, as without this step)
    return mask, f, rec


def sphere_mask(b: int, radius_px: float, edge_px: float, dev) -> torch.Tensor:
    """A soft sphere (raised-cosine edge), built in place: one b^3 array at a time (the expression form held five; at
    box 800 that was 10 GB beside a refinement and ran out of memory - AAV2, EMPIAR-10202, on a 32 GB card)."""
    r = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    r2 = r * r
    m = (r2[:, None] + r2[None, :])[:, :, None] + r2[None, None, :]
    m.sqrt_().neg_().add_(radius_px + edge_px).div_(max(edge_px, 1e-3)).clamp_(0, 1)
    return m.mul_(math.pi).cos_().mul_(-0.5).add_(0.5)


# The 3D sphere of a refinement / reconstruction / classification (its references, the region its automatic solvent
# mask is made in, the maps without a solvent mask) holds the density the map has, not the 2D particle mask's
# diameter (1.25 x Extract's particle size): an elongated complex longer than that came out with its ends cut flat
# (an elongated 1.4 MDa complex, 250 A particle size, 312 A sphere: 11 % of the density outside the mask, the map zero beyond 176 A).
# envelope_diameter measures it: the map low-passed to ENVELOPE_RES_A, the region above ENVELOPE_K robust sd of the
# box's outer shell (or 5 % of the peak), its pieces >= 5 % of the largest, the largest radius + ENVELOPE_MARGIN_A.
ENVELOPE_RES_A = 20.0
ENVELOPE_K = 5.0
ENVELOPE_MARGIN_A = 15.0


def envelope_diameter(vol: torch.Tensor, apix: float, diameter_a: float = 0.0, res_a: float = ENVELOPE_RES_A,
                      k_sigma: float = ENVELOPE_K, margin_a: float = ENVELOPE_MARGIN_A) -> float:
    """The diameter (A) of the centred sphere that holds a map's density: max(diameter_a, 2 x (the largest radius of
    the low-passed density above the noise + margin_a)), at most the box less 10 voxels (the sphere's 3 px edge
    inside the box). vol: real (n, n, n), any device. On a coarse grid (res_a / 3 A per voxel): a few ms."""
    v = torch.as_tensor(vol).float()
    n = v.shape[0]
    cap = (n - 10) * apix
    m = int(min(n, max(32, 2 * math.ceil(n * apix / (res_a / 3.0) / 2))))
    F = torch.fft.rfftn(v)
    if m < n:                                       # exact Fourier crop to m^3
        h = m // 2
        F = torch.cat([F[:h], F[n - h:]], 0)
        F = torch.cat([F[:, :h], F[:, n - h:]], 1)[:, :, :h + 1]
    am = n * apix / m
    k = torch.fft.fftfreq(m, d=am, device=v.device)
    kz = torch.fft.rfftfreq(m, d=am, device=v.device)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    sig = (1.0 / res_a) / math.sqrt(2 * math.log(2))            # Gaussian: half amplitude at 1 / res_a
    lp = torch.fft.irfftn(F * torch.exp(-k2 / (2 * sig ** 2)), s=(m, m, m))
    r = torch.arange(m, device=v.device, dtype=torch.float32) - m // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    shell = lp[(rr >= 0.42 * m) & (rr < 0.5 * m)]
    if not shell.numel() or not bool(torch.isfinite(lp).all()):
        return float(min(max(diameter_a, 0.0), cap)) if diameter_a else cap
    med = shell.median()
    sd = 1.4826 * (shell - med).abs().median()
    thr = med + torch.maximum(k_sigma * sd, 0.05 * (lp.max() - med))
    region = (lp > thr).cpu().numpy()
    if not region.any():
        return float(min(diameter_a, cap)) if diameter_a else cap
    from .masking import _components
    region = _components(region, 0.05)
    if not region.any():
        return float(min(diameter_a, cap)) if diameter_a else cap
    r_max = float(rr.cpu().numpy()[region].max()) * am
    return float(min(max(diameter_a, 2.0 * (r_max + margin_a)), cap))


def mask_diameter(clf) -> float:
    """The 3D sphere diameter (A) for clf's maps: its measured envelope (clf.envelope_a, set by the 3D jobs from the
    map) when larger than the 2D particle mask's diameter."""
    return max(float(clf.p.diameter_a), float(getattr(clf, "envelope_a", 0.0) or 0.0))


# late_rescue: candidates from a search over all orientations at LATE_RESCUE_RES A with shifts +-LATE_RESCUE_SHIFT A
# about the current centre, the best rescue_topk polished at <= 6 A and decided at the CURRENT alignment resolution
# (the early rescues decide at 8 A or coarser, where the likelihood does not separate close views). A 6 A search
# instead of 8 A: HCN1 band 0.585 vs 0.586 at 1.6x the time. A 12 A search instead of 8 A (from the
# start map alone, late_rescue_iters (7,); HCN1 39k map-model FSC 4.5-3.6 A against one fixed fit of 5U6O): 0.6403 vs
# 0.6417 at 146 vs 323 s (no late rescue 0.6274, 102 s); iterations 7 and 9: 0.6446 vs 0.6469 at 188 vs 544 s. Shifts
# +-18 A instead of 6: 0.6407 at 244 s (our D2 set: the same), so 6 stays.
LATE_RESCUE_RES = 12.0
LATE_RESCUE_SHIFT = 6.0
# The late rescue's wide search on a grid LATE_RESCUE_STEP_SCALE x global_step(LATE_RESCUE_RES): it only lists the
# candidates that the polish (at half that step, at <= 6 A) and the decision at the current resolution score again.
# 1.25 (half the orientations; the polish neighbourhood and the distinct-candidate spacing scale with it) halves the
# search: regression guard, RTX PRO 4500 Blackwell, one late rescue 44 -> 31 s (G5) and 32-35 -> 22-25 s (G3);
# map-model band 1 within the repeat spread on the four map-start cases (G5's repeats spread 0.003 on that card),
# ~0.001 lower on G3, G5 and two held-out sets. 1.5 lost 0.003 on G5 (under every base repeat); shifts on half the grid
# (r_res / 2 instead of / 3: 9 instead of 16 offsets) lost 0.005 on G5.
LATE_RESCUE_STEP_SCALE = 1.25
# CELERIS_LATE_RESCUE_DISTINCT (default 2; 0 = off) 1: a late rescue takes a found pose only in another basin - further than
# LATE_RESCUE_MIN_DEG from the current pose (any symmetry copy) or LATE_RESCUE_MIN_A in shift; a better pose nearby is the
# local search's - and one that moved fewer than LATE_RESCUE_STEP_SHARE of the particles leaves the angular step as it
# was (else every rescue sets it back to 1.5 deg). 2: the same, and a run that kept its step does not converge before the
# iteration at which the step set back would have had its second pass at the finest step. 0: off.
# 1: RNA cage better, two held-out sets worse (an unmerged study; record retired: no rerun script);
# 2: a held-out mask test (RNA cage +0.015, six held-out sets -0.0012..+0.0024, the two where 1 failed -0.0017 / -0.0013, guard within 0.0017)
LATE_RESCUE_MIN_DEG = 5.0
LATE_RESCUE_MIN_A = 4.0
LATE_RESCUE_STEP_SHARE = 0.02
LATE_RESCUE_DISTINCT = int(os.environ.get("CELERIS_LATE_RESCUE_DISTINCT") or 2)


def rescue_distinct(A0: torch.Tensor, t0: torch.Tensor, A1: torch.Tensor, t1: torch.Tensor, ops: torch.Tensor,
                    min_deg: float = LATE_RESCUE_MIN_DEG, min_a: float = LATE_RESCUE_MIN_A) -> torch.Tensor:
    """(n,) bool: pose (A1, t1) lies further than min_deg from (A0, t0) - the smallest angle over the symmetry copies
    A0 S - or further than min_a in shift. A (n, 3, 3), t (n, 2) (A), ops (S, 3, 3); on A0's device."""
    dev = A0.device
    A1 = A1.to(dev).float()
    tr = torch.full((A0.shape[0],), -3.0, device=dev)
    for S in ops.to(dev).float():
        tr = torch.maximum(tr, torch.einsum("nxy,nxy->n", A1, A0.float() @ S))
    return (tr < 1 + 2 * math.cos(math.radians(min_deg))) | ((t1.to(dev).float() - t0.float()).norm(dim=1) > min_a)


def kept_step_until(it: int, step_min: float, reset: float = 1.5) -> int:
    """The iteration (1-based) at which a step set to `reset` at iteration it, halved every iteration, has its second
    pass at step_min: a run that kept its step at iteration it converges no earlier (LATE_RESCUE_DISTINCT 2)."""
    return it + max(0, math.ceil(math.log2(max(reset / step_min, 1.0)) - 1e-6)) + 1


FSC_SPHERE_SCALE = 1.2   # fsc_sphere: the FSC sphere's inner radius / the particle radius (diameter_a / 2). The sphere at
                         # the particle radius itself (3 px edge) cut the density of a particle that fills its stated
                         # size, and that edge correlated the halves: 8 A data read 5.2 A. Phase
                         # randomisation removes the leakage from below its randomisation shell, not that of the shells
                         # between it and the band edge: corrected, the particle sphere still read 7.1 A at high noise
                         # (synthetic halves), 1.2 x the radius 7.7 A - the auto mask's 7.7 A.


def fsc_sphere(b: int, diameter_a: float, apix: float, dev) -> torch.Tensor:
    """The soft sphere a half-map FSC is measured in when there is no solvent mask (refine_particles with mask none,
    Class3D's classes, jobs.sphere_fsc): 1 to FSC_SPHERE_SCALE x the particle radius (at most half the box less the
    edge), a 3 px cosine edge. Use it with corrected_masked_fsc."""
    r = min(FSC_SPHERE_SCALE * diameter_a / 2 / apix, b / 2 - 4.0)
    return sphere_mask(b, r, 3.0, dev)


def _lowpass_weights(vol: Volume, res_a: float, box_a: float) -> torch.Tensor:
    k = box_a / res_a
    r = (torch.arange(vol.G, device=vol.dev, dtype=torch.float32) - vol.G // 2) / vol.pad
    return torch.exp(-0.5 * (r / max(k, 1.0)) ** 2 * math.log(2) * 2)


def lowpass(vol: Volume, res_a: float, box_a: float):
    """Gaussian low-pass, half amplitude at res_a (separable, in place)."""
    g = _lowpass_weights(vol, res_a, box_a)
    ft = vol.ft
    if (vol.G >= 128 and ft.shape == (2, vol.G, vol.G, vol.G) and ft.dtype == torch.float32
            and not ft.requires_grad and not ft.is_neg() and (ft.is_contiguous() or ft.movedim(0, -1).is_contiguous())
            and splat.enabled(ft)):
        try:
            splat.lowpass(ft, g)
        except Exception as e:
            gpu.kernel_fallback("separable volume low-pass", e)
        else:
            torch.autograd.graph.increment_version(ft)
            return
    vol.ft *= g[None, :, None, None]
    vol.ft *= g[None, None, :, None]
    vol.ft *= g[None, None, None, :]


def center_of_mass(v: torch.Tensor) -> torch.Tensor:
    b = v.shape[0]
    r = torch.arange(b, device=v.device, dtype=torch.float32) - b // 2
    p = v.clamp_min(0)
    tot = p.sum().clamp_min(1e-12)
    return torch.stack([(p.sum((0, 1)) * r).sum(), (p.sum((0, 2)) * r).sum(), (p.sum((1, 2)) * r).sum()]) / tot  # x, y, z


def rotate_images(ft: torch.Tensor, b: int, angles: torch.Tensor) -> torch.Tensor:
    """Half spectra (K, b, bh) -> (K, R, b, bh): each image rotated counter-clockwise by every angle
    (rot_a(projection at A) = projection at rotz(a) @ A)."""
    up = upsample2(ft, b)                          # (K, 2b, 2b) real
    grid = rot_grid(angles.to(ft.device), b, 2 * b)  # (R, b, b, 2)
    out = []
    for k in range(len(up)):
        img = F.grid_sample(up[k][None, None].expand(len(angles), 1, 2 * b, 2 * b), grid, align_corners=False)[:, 0]
        out.append(torch.fft.rfft2(img, norm="forward"))
    return torch.stack(out)


def half_plane_weight(fx: torch.Tensor, band: torch.Tensor) -> torch.Tensor:
    """Weight of each frequency of a half spectrum's band (b, b//2+1 mask) in a log-likelihood over the whole spectrum:
    the kx = 0 column holds every frequency there and its Friedel mate (the same number, conjugated), so half (as the
    2D engine's hw). Summed without it that column counted twice: noisy poses of a simulated particle (band to 24 px,
    3000 particles) erred by 1.40 / 1.85 deg rms in psi / tilt against 1.36 / 1.80 with it, no bias either way. An even
    box's Nyquist column kx = b/2 holds both mates too (-b/2 is the same frequency): half as well (engine.half_weights).
    The refinement band stops at b/2 - 1, so only a scorer whose res_a reaches Nyquist reads it (one sample)."""
    fxb, b = fx[None, :].expand(band.shape)[band], int(band.shape[0])
    both = (fxb == 0) | (fxb == b // 2) if b % 2 == 0 else fxb == 0
    return torch.where(both, 0.5, 1.0)


def half_plane_scale(x: torch.Tensor, m: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Least-squares scale a of x ~ a m over the whole plane from half-spectrum bands (..., F), w = half_plane_weight:
    sum w Re(conj(x) m) / sum w |m|^2 per row. Without w the kx = 0 column, which holds each frequency and its mate,
    counted twice in both sums: the same estimate on average, with those frequencies weighted double."""
    return ((x.conj() * m).real * w).sum(-1) / ((m.real ** 2 + m.imag ** 2) * w).sum(-1).clamp_min(1e-20)


def half_plane_corr(x: torch.Tensor, m: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Normalised correlation of x and m over the whole plane from half-spectrum bands (..., F), w =
    half_plane_weight; denominators sqrt(p1) sqrt(p2)."""
    px, pm = ((x.real ** 2 + x.imag ** 2) * w).sum(-1), ((m.real ** 2 + m.imag ** 2) * w).sum(-1)
    return ((x.conj() * m).real * w).sum(-1) / (px.sqrt() * pm.sqrt()).clamp_min(1e-12)


def _band(b: int, dev, box_a: float, lo_a: float, hi_a: float) -> torch.Tensor:
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    return (kr >= box_a / lo_a) & (kr <= box_a / hi_a)


def normaliser_ops(ops: torch.Tensor, sym: str):
    """Indices of the operators S of ops with S H S^T = H, H the point group sym (the normaliser of H among ops), or
    None when every one is (H = C1, or H normal in the group). Half-set registration of a relaxation to H may turn half 2
    only by these: any other moves H's axes."""
    H = symmetry_ops(str(sym or "C1")).double()
    if len(H) < 2:
        return None
    O = torch.as_tensor(ops).double()
    keep = []
    for i, S in enumerate(O):
        C = S @ H @ S.T                                                 # (|H|, 3, 3) conjugates
        d = (C[:, None] - H[None]).abs().amax((-1, -2)).amin(1)         # each conjugate's distance to H
        if float(d.max()) < 1e-4:
            keep.append(i)
    return None if len(keep) == len(O) else torch.as_tensor(keep, dtype=torch.long)


def relax_half_operator(v0: Volume, v1: Volume, ops: torch.Tensor, kmax: float, n_dirs: int = 300,
                        kmin: float = 1.0):
    """The symmetry operator S of ops under which half map v1 agrees best with v0: correlation of the slices
    v0.project(B) and v1.project(B @ S) over n_dirs fixed random orientations B, frequencies kmin to kmax (cycles / box).
    Returns (index into ops, the correlations). v1.rotate(ops[k]) then puts v1 in v0's frame, and a pose A against v1
    is A @ ops[k]^T against v0."""
    dev = v0.dev
    g = torch.Generator().manual_seed(0)
    B = euler_to_matrix(torch.rand(n_dirs, generator=g) * 360 - 180,
                        torch.rad2deg(torch.arccos(torch.rand(n_dirs, generator=g) * 2 - 1)),
                        torch.rand(n_dirs, generator=g) * 360 - 180).float().to(dev)
    keep = (v0.kr <= kmax) & (v0.kr >= kmin)
    p0 = v0.project(B, keep)
    n0 = p0.abs().pow(2).sum()
    ccs = []
    for S in ops.to(dev).float():
        p1 = v1.project(B @ S, keep)
        ccs.append(float((p0.conj() * p1).real.sum() / (n0.sqrt() * p1.abs().pow(2).sum().sqrt()).clamp_min(1e-30)))
    return int(np.argmax(ccs)), ccs


def asymmetric_agreement(v0: Volume, v1: Volume, ops: torch.Tensor, kmin: float, kmax: float, n_dirs: int = 300,
                         control: bool = False):
    """How well two half maps agree on what breaks a symmetry: the correlation, over n_dirs fixed random projections
    B and frequencies kmin to kmax (cycles / box), of each half's projection minus the mean of its projections at
    B S over the operators S (= the projection of the half symmetrised over ops). Near 0 when the halves' asymmetric
    parts are noise or lie in different copies; positive when each half put the same feature in the same copy.
    control: also the mean correlation with half 2's asymmetric part through each other copy (returns (r, control)).
    The mean over B S of a projection is the copy average only up to resampling - a part both halves share without
    any asymmetry the data hold."""
    dev = v0.dev
    g = torch.Generator().manual_seed(1)
    B = euler_to_matrix(torch.rand(n_dirs, generator=g) * 360 - 180,
                        torch.rad2deg(torch.arccos(torch.rand(n_dirs, generator=g) * 2 - 1)),
                        torch.rand(n_dirs, generator=g) * 360 - 180).float().to(dev)
    keep = (v0.kr <= kmax) & (v0.kr >= kmin)
    ops = ops.to(dev).float()
    a = []
    for v in (v0, v1):
        p = v.project(B, keep)
        p = p - torch.stack([v.project(B @ S, keep) for S in ops]).mean(0)
        a.append(p)
    num = (a[0].conj() * a[1]).real.sum()
    den = (a[0].abs().pow(2).sum().sqrt() * a[1].abs().pow(2).sum().sqrt()).clamp_min(1e-30)
    r = float(num / den)
    if not control or len(ops) < 2:
        return r
    # control: half 2's asymmetric part seen through each other copy S (projections at B S) - what is alike in both
    # halves without breaking the symmetry the same way (the copy average's interpolation) correlates there too
    pc = []
    p1 = v1.project(B, keep)
    m1 = torch.stack([v1.project(B @ S, keep) for S in ops]).mean(0)
    for S in ops[1:]:
        b_ = v1.project(B @ S, keep) - m1
        pc.append(float((a[0].conj() * b_).real.sum() / (a[0].abs().pow(2).sum().sqrt()
                                                          * b_.abs().pow(2).sum().sqrt()).clamp_min(1e-30)))
    del p1
    return r, float(np.mean(pc))


def _slab_totals(vol: Volume, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reuse a pair of flat buffers and the geometric counts, never the data sums."""
    G, H = vol.G, vol.G // 2
    acc = vol.acc
    # Retain only a few KiB per grid. A different stream must not read a
    # count vector before the last slab's reduction has finished.
    key = (acc.device, gpu.current_stream(acc.device), G, vol.pad, n)
    counts = _SHELL_COUNTS.get(key)
    total = acc.new_zeros(n, dtype=torch.float64)
    if counts is None:
        copies = torch.zeros_like(total)
    # Keep the same whole-plane slab boundaries and FP32 bincounts as torch.
    slab = min(len(acc), max(1, 16_000_000 // (G * H)) * G * H)
    bins = acc.new_empty(slab, dtype=torch.int32)
    weights = acc.new_empty(slab)
    for start in range(0, len(acc), slab):
        length = min(slab, len(acc) - start)
        sh, w = bins[:length], weights[:length]
        splat.shell_inputs(acc, sh, w, start, G, vol.pad)
        total += gpu.weighted_bins(sh, weights=w, minlength=n)
        if counts is None:
            w.fill_(2)
            w[::H].fill_(1)
            copies += gpu.weighted_bins(sh, weights=w, minlength=n)
    if counts is None:
        if len(_SHELL_COUNTS) >= 16:
            _SHELL_COUNTS.clear()
        counts = _SHELL_COUNTS[key] = copies
    return total, counts


def _shell_totals(vol: Volume, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    G, H = vol.G, vol.G // 2
    supported = (vol.pad in (1, 2) and 64 <= G <= 1024 and G % 2 == 0
                 and vol.acc.shape == (G * G * H, 3) and vol.acc.dtype == torch.float32
                 and vol.acc.is_contiguous() and not vol.acc.requires_grad
                 and not torch.are_deterministic_algorithms_enabled() and gpu.sm80_or_newer(vol.dev))
    # FP64 atomics change summation order relative to FP32 bincount. Keep this opt-in.
    if supported and G >= 256 and os.environ.get("CELERIS_GLUON_SHELLS") == "1" and splat.enabled(vol.acc):
        with gpu.optional_kernel("Gluon regularization shell sums", fallback_on_oom=True):
            from .gluon_shell import shell_totals
            return shell_totals(vol.acc, G, int(vol.pad), n)
    if supported and splat.enabled(vol.acc):
        with gpu.optional_kernel("regularization shell inputs", fallback_on_oom=True):
            return _slab_totals(vol, n)
    return _torch_shell_totals(vol, n)


def _torch_shell_totals(vol: Volume, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    G, H = vol.G, vol.G // 2
    # the half grid: a voxel with x > 0 also stands for its mirror (counted twice, as on the full grid). Per-shell sums
    # in slabs of z (the whole grid's indices and weights at once: ~4 GB of transients at G 720)
    wx = torch.full((H,), 2.0, device=vol.dev)
    wx[0] = 1.0
    den = vol.den.view(G, G, H)
    s_num = torch.zeros(n, device=vol.dev, dtype=gpu.wide(vol.dev))
    s_cnt = torch.zeros(n, device=vol.dev, dtype=gpu.wide(vol.dev))
    sz = gpu.limit_batch(vol.dev, max(1, int(16e6 // (G * H))), G * H * 32)
    for z0 in range(0, G, sz):
        z1 = min(G, z0 + sz)
        sh = _shells_at(G, vol.pad, vol.dev, z0, z1, half=True).reshape(-1).long()
        wv = wx.repeat((z1 - z0) * G)
        s_num += gpu.weighted_bins(sh, weights=den[z0:z1].reshape(-1) * wv, minlength=n).to(s_num.dtype)
        s_cnt += gpu.weighted_bins(sh, weights=wv, minlength=n).to(s_num.dtype)
        gpu.finish_mps_batch(vol.dev)
    return s_num, s_cnt


def _regularise_solve(vol: Volume, frac: float = 0.05, fsc: torch.Tensor | None = None, tau2_fudge: float = 1.0,
                      *, compact: bool = False) -> None:
    """num / (den + frac * mean den of the shell): damps sparsely sampled Fourier voxels. fsc (the half maps' FSC per
    shell, cycles / box b): the Wiener / MAP regulariser instead (RELION's tau2 term), mean den x (1 - FSC) / (T FSC) per
    shell - the half map's noise-to-signal ratio from SSNR = FSC / (1 - FSC) - so a voxel weighs its data by how well
    it is sampled against how much signal the shell holds; never less than frac x mean den. The regulariser (this
    half's own den and the FSC curve only) is kept as vol.noise_reg: what ref_denmod's noise sample is solved with."""
    reg = own_regulariser(vol, frac, fsc, tau2_fudge)
    vol.solve(reg, compact=compact)
    vol.noise_reg = reg


def own_regulariser(vol: Volume, frac: float = 0.05, fsc: torch.Tensor | None = None,
                    tau2_fudge: float = 1.0) -> torch.Tensor:
    """_regularise_solve's regulariser per shell, from this volume's own accumulators (its den) and an FSC curve."""
    vol._acc()                    # a volume nothing was inserted into (a class's empty half set): a zero map
    vol._finish()
    G, H = vol.G, vol.G // 2
    if G <= 1024 and not G % 2 and vol.pad in (1, 2):
        # The far corner determines the last shell. At these sizes integer
        # squared radii are exact in float32 and half-way ties round to even.
        n = round(math.sqrt(2 * H**2 + (H - 1)**2) / vol.pad) + 1
    else:
        n = int(_shells_at(G, vol.pad, vol.dev, 0, 1, H - 1, H, half=True).max()) + 1
    s_num, s_cnt = _shell_totals(vol, n)
    m = (s_num / s_cnt.clamp_min(1)).float()
    lam = frac * m
    if fsc is not None:
        f = torch.zeros(n, device=vol.dev)
        k = min(n, len(fsc))
        f[:k] = torch.as_tensor(fsc[:k], dtype=torch.float32, device=vol.dev).nan_to_num(0)
        f = f.clamp(1e-3, 0.999)
        lam = torch.maximum(lam, m * (1 - f) / (tau2_fudge * f))
    return lam + 1e-6 * m.max() + 1e-30         # + 1e-30: an empty volume solves to 0, not 0 / 0


def shell_scaled_solve(vol: Volume):
    """The back-projected sums divided by ONE number per shell, the shell's mean weight (the sampling density averaged
    over the shell), not voxel by voxel: num / (mean den of the shell). Applies a covariance operator to a map with
    the sampling density as a per-shell preconditioner (Class3D's variability start)."""
    vol._acc()
    vol._finish()
    G, H = vol.G, vol.G // 2
    n = int(_shells_at(G, vol.pad, vol.dev, 0, 1, H - 1, H, half=True).max()) + 1
    wx = torch.full((H,), 2.0, device=vol.dev)
    wx[0] = 1.0
    den = vol.den.view(G, G, H)
    s_num = torch.zeros(n, device=vol.dev, dtype=gpu.wide(vol.dev))
    s_cnt = torch.zeros(n, device=vol.dev, dtype=gpu.wide(vol.dev))
    sz = gpu.limit_batch(vol.dev, max(1, int(16e6 // (G * H))), G * H * 32)
    for z0 in range(0, G, sz):
        z1 = min(G, z0 + sz)
        sh = _shells_at(G, vol.pad, vol.dev, z0, z1, half=True).reshape(-1).long()
        wv = wx.repeat((z1 - z0) * G)
        s_num += gpu.weighted_bins(sh, weights=den[z0:z1].reshape(-1) * wv, minlength=n).to(s_num.dtype)
        s_cnt += gpu.weighted_bins(sh, weights=wv, minlength=n).to(s_num.dtype)
        gpu.finish_mps_batch(vol.dev)
    m = (s_num / s_cnt.clamp_min(1)).float()
    for z0 in range(0, G, sz):
        z1 = min(G, z0 + sz)
        sh = _shells_at(G, vol.pad, vol.dev, z0, z1, half=True).reshape(-1).long()
        den[z0:z1] = m[sh].view(den[z0:z1].shape).to(den.dtype)
    vol.solve(1e-6 * float(m.max()) + 1e-30)


class NonFiniteMapError(RuntimeError):
    """A reconstruction's half map holds NaN / inf: no map, FSC or resolution may be made from it."""


def require_finite_halves(models, what: str = "refinement", detail=""):
    """Refuse non-finite half maps before anything is written: models = per model a pair of half maps (Volumes or
    tensors; None skipped); detail: text (or a function making it, called only on failure) for the message. A NaN half
    map gives NaN FSCs (the final map's nan_to_num hides it), so the job fails here, saying where, before any map, FSC
    or resolution is written. One reduction per slab of each half (a NaN / inf anywhere makes the sum non-finite): no
    full-size temporary - x.sum(dtype=float64) of a whole spectrum made a float64 copy of it first (16 GB at pad 2, box
    512: out of memory at the end of a refinement that had fitted; 7 GB at pad 1.5)."""
    bad = []
    for m, pair in enumerate(models):
        for h, v in enumerate(pair or ()):
            # Conjugating and reflecting finite values preserves finiteness.
            # Count invalid values on the full grid only for error reporting.
            compact = isinstance(v, Volume) and v._half is not None
            x = v
            if isinstance(v, Volume):
                x = v._half if compact else v.ft
            if x is None:
                continue
            x = torch.view_as_real(x) if x.is_complex() else x
            d = max(range(x.dim()), key=lambda i: x.shape[i]) if x.dim() else 0
            per = max(1, x.numel() // max(1, x.shape[d]) if x.dim() else 1)
            slabs = x.split(max(1, (1 << 24) // per), dim=d) if x.dim() else (x,)
            tot = torch.zeros((), dtype=gpu.wide(x), device=x.device)
            for s_ in slabs:
                tot += s_.sum(dtype=tot.dtype)
            if bool(torch.isfinite(tot)):
                continue
            if compact:
                x = v.ft
                # A packed half was two flat channels. Its previous slab
                # length no longer bounds the expanded four-dimensional grid.
                slabs = x.split(max(1, (1 << 24) // (2 * v.G ** 2)), dim=1)
            n_bad = sum(int((~torch.isfinite(s_)).sum()) for s_ in slabs)
            bad.append(f"model {m + 1} half {h + 1}: {n_bad:,} of {x.numel():,} values")
    if bad:
        detail = detail() if callable(detail) else detail
        raise NonFiniteMapError(f"{what}: non-finite (NaN / inf) half maps - {'; '.join(bad)}. The reconstruction failed "
                                f"numerically" + (f" ({detail})" if detail else "") + "; no map, FSC or resolution is "
                                f"written from it.")


# ref_denmod's noise groups and the particle scales. The scales are fitted per image against the half's own reference:
# on pure noise they weight up what resembles it, noise both groups share, which a split weighted by them cannot see.
# "shrunk" (default): each scale shrunk to 1 by its own estimate's variance 1 / (2 pw) against its half set's spread of
# scales beyond it (scale_reliability; empirical Bayes, k (a - 1) + 1: on pure noise k ~ 0, CB1 k ~ 0.45); "unit": scale
# 1; "raw": the half map's scales.
# Honesty harness (tests/test_refine_honesty _run, F = ref_denmod, pure-noise cases passed of 40 over seeds 0-19,
# phantoms all within the bar): local searches only raw 16 / 20 (seeds 0-9), unit 38 / 40, shrunk 37 / 40; with rescues
# raw 15 / 20, unit 37 / 40, shrunk 37 / 40; the product file's seed-0 masked case: raw 14.9 / unit 13.7 (fails) / shrunk
# passes. Map-model band (RTX 5090, split 1-3): CB1 raw .6448 / .6443 / .6403, unit -.0083, shrunk -.0065 (3 of 3 above
# unit); HCN1 split 1 raw .7097, unit .7093, shrunk .7103; beta-gal .5531 all. Scales fitted on 12 A and coarser only
# kept CB1 (.6452) but failed honesty (local 14 / 20, rescues 15 / 20). Each half's own median and spread:
# F local-only 20 / 20, with rescues 19 / 20 (seeds 0-9), CB1 split 1 / 2 .6401 / .6356. CELERIS_NOISE_GROUP_SCALES
# overrides.
NOISE_GROUP_SCALES = "shrunk"


NOISE_GROUP_MODES = ("shrunk", "unit", "raw")
VE_CAP = 25.0     # scale_reliability: a scale's estimate variance counted at most this much in the half's mean (a
#                   particle with almost no signal in the band does not swamp the others' spread)


def half_medians(a: torch.Tensor, half: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """(2,) each half set's median of a over its valid particles (valid: the scale estimates to count - those fitted,
    with a finite precision; >= 1e-6; a half without any: 1, never the other half's) - the particle scales'
    normalisation, each half from its own particles."""
    out = []
    for h in (0, 1):
        sel = (half == h) if valid is None else ((half == h) & valid)
        out.append(a[sel].median().clamp_min(1e-6).float() if bool(sel.any())
                   else torch.tensor(1.0, device=a.device))
    return torch.stack(out).float()


def scale_reliability(ps: torch.Tensor, raw: torch.Tensor, pw: torch.Tensor, med, half: torch.Tensor) -> torch.Tensor:
    """Each particle's scale reliability k in [0, 1] for ref_denmod's noise groups (empirical Bayes): its estimate's
    variance v_e = 1 / (2 pw med^2) (med: its half's median, a number or (2,) by half; pw: the fit's curvature, the
    half log-likelihood's - exact for a fixed pose under the Gaussian noise model; with marginalised poses the expected
    complete-data curvature, an approximation: the hypotheses reuse the same noisy image; the scales clipped to
    [0.2, 5] and VE_CAP change the moment estimate a little too) against the spread
    of its half set's scales beyond their estimates, v_s = max(0, var(a) - mean(min(v_e, VE_CAP))) over that half's
    valid particles only - the other half's scales never enter -, k = v_s / (v_s + v_e). Invalid particles (a raw
    scale or precision not finite, pw <= 0) and halves with fewer than two valid ones: k = 0 (unit scale); so is a
    resumed run's particle until its scale is fitted again (RESUME carries the scales, not their precision)."""
    ps, raw, pw = ps.float(), raw.float(), pw.float()
    k = torch.zeros_like(ps)
    hv = torch.as_tensor(half).to(ps.device).long().reshape(-1)
    m = torch.as_tensor(med, dtype=torch.float32, device=ps.device).reshape(-1)
    m = m.expand(2) if m.numel() == 1 else m
    mr = m[hv]
    valid = torch.isfinite(raw) & torch.isfinite(pw) & (pw > 0) & torch.isfinite(mr) & (mr > 0)
    ve = torch.where(valid, 1.0 / (2.0 * pw.clamp_min(1e-30) * mr * mr), torch.full_like(ps, float("inf")))
    valid &= torch.isfinite(ve)
    for h in (0, 1):
        sel = valid & (hv == h)
        if int(sel.sum()) < 2:
            continue
        ps_s, ve_s = gpu.exact(ps[sel]), gpu.exact(ve[sel])          # (float64; on the CPU for MPS)
        vs = (ps_s.var() - ve_s.clamp(max=VE_CAP).mean()).clamp_min(0.0)
        kk = (vs / (vs + ve_s)).nan_to_num(0.0).clamp(0.0, 1.0)
        k[sel] = gpu.back(kk, k)
    return k


def _group_scales(ps: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    mode = os.environ.get("CELERIS_NOISE_GROUP_SCALES", NOISE_GROUP_SCALES).strip().lower()
    if mode not in NOISE_GROUP_MODES:
        raise ValueError(f"CELERIS_NOISE_GROUP_SCALES {mode!r}: one of {', '.join(NOISE_GROUP_MODES)}")
    if mode == "raw":
        return ps
    if mode == "shrunk":
        return 1.0 + k * (ps - 1.0)
    return torch.ones_like(ps)


def register_screws(hr: dict) -> tuple[list, list]:
    """helical_registers' screw per half set: ([rise half 1, half 2], [twist half 1, half 2]) - each half's own (a
    single number: both, as given)."""
    r, w = hr["rise"], hr["twist"]
    r = [float(x) for x in r] if isinstance(r, (list, tuple)) else [float(r)] * 2
    w = [float(x) for x in w] if isinstance(w, (list, tuple)) else [float(w)] * 2
    return r, w


def _class_means(vols, live_, z, half, M, dev):
    """refine_particles, several models: ({model: [half map 1, half map 2]}, [mean of half 1, mean of half 2]) of the
    live models' solved half Volumes - each half's mean weighted by that half's own populations (the halves stay
    apart)."""
    rl_ = {m_: [v.real() for v in vols[m_]] for m_ in live_}
    mean_ = []
    for h in (0, 1):
        w_m = torch.bincount(z[(half == h).to(z.device)].to(dev).long(), minlength=M).float()
        w_m = torch.stack([w_m[m_] for m_ in live_])
        w_m = w_m / w_m.sum().clamp_min(1.0)
        mean_.append(sum(w_m[q_] * rl_[m_][h] for q_, m_ in enumerate(live_)))
    return rl_, mean_




def _real_space_constraints(vol: Volume, mask: torch.Tensor, positive: bool, center: bool):
    v = vol.real() * mask
    if positive:
        v = v.clamp_min(0)
    if center:
        com = torch.round(center_of_mass(v)).long()
        v = torch.roll(v, shifts=(-int(com[2]), -int(com[1]), -int(com[0])), dims=(0, 1, 2)) * mask
    vol.set_real(v)
    return v


# --------------------------------------------------------------------------- stage 1: class averages
def classes_to_volume(cls_ft: torch.Tensor, pops: torch.Tensor, box_a: float, diameter_a: float, sym: str = "C1",
                      n_starts: int = 8, res_start: float = 40.0, res_end: float = 15.0, n_iter: int = 30,
                      seed: int = 0, n_models: int = 1, keep_top: int = 1, log=print):
    """Initial model(s) from 2D class averages (spectra (K, b, bh) at the classification box; populations (K,)).
    With n_models > 1 every class is also assigned to the model that explains it best (soft, then hard).
    Returns (list of Volumes at box b1, class orientations (M, K, 3, 3) in every model's frame,
    per-class correlation (K,), model of each class (K,), the keep_top best starts as a list of (score, Volumes,
    orientations))."""
    dev = cls_ft.device
    K, b0 = cls_ft.shape[0], cls_ft.shape[1]
    M = max(1, int(n_models))
    b1 = min(b0, int(math.ceil(2 * box_a / res_end / 2)) * 2 + 2)
    from .engine import ft_resize
    X = ft_resize(cls_ft, b1)
    bh1 = b1 // 2 + 1
    ops = symmetry_ops(sym).to(dev)
    mask = sphere_mask(b1, diameter_a / 2 / (box_a / b1), 2.0, dev)
    w_cls = (pops / pops.max()).float().to(dev)
    g = torch.Generator().manual_seed(seed)
    best = None
    starts = []                                               # retained (score, vols, Ak) in rank order
    t0 = time.time()
    # rotated copies of the classes for the finest step used (coarser steps take every n-th)
    step_min = max(2.0, math.degrees(res_end / diameter_a))
    R = int(round(360 / step_min))
    angles = torch.arange(R, dtype=torch.float32) * 360 / R
    Xr = rotate_images(X, b1, angles)                         # (K, R, b1, bh)
    kk_all = torch.arange(K, device=dev)
    for start in range(n_starts):
        zk = (torch.randperm(K, generator=g) % M).to(dev)     # balanced random split of the classes
        A0 = euler_to_matrix(torch.rand(K, generator=g) * 360, torch.rand(K, generator=g) * 180,
                             torch.rand(K, generator=g) * 360).to(dev)
        vols = []
        for m in range(M):
            vol = Volume(b1, dev)
            sel = zk == m
            vol.insert(X[sel] * w_cls[sel, None, None], w_cls[sel, None, None].expand(-1, b1, bh1).contiguous(),
                       A0[sel], kmax=box_a / res_start, ops=ops)
            _regularise_solve(vol)
            lowpass(vol, res_start, box_a)
            _real_space_constraints(vol, mask, positive=True, center=True)
            vols.append(vol)
        wz = torch.full((M, K), 1.0 / M, device=dev)
        previous_res = None
        for it in range(n_iter):
            f = it / max(n_iter - 1, 1)
            res = res_start * (res_end / res_start) ** min(1.0, f * 1.3)
            # The schedule holds the final resolution for several rounds.
            # Only the volume projections change once the grid is fixed.
            if res != previous_res:
                previous_res = res
                step = max(step_min, math.degrees(res / diameter_a))
                rot, tilt = sphere_directions(step)
                Ad = euler_to_matrix(rot, tilt, torch.zeros_like(rot)).to(dev)
                band = _band(b1, dev, box_a, 2 * res_start, res)
                every = max(1, int(round(step / (360 / R))))
                ri = torch.arange(0, R, every, device=dev)
                Xb = Xr[:, ri][:, :, band]                        # (K, R', F)
                Xb = (Xb / Xb.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)).reshape(-1, Xb.shape[-1]).conj()
            # Hard assignments use only the winners. Keep topk(16) for
            # identical tie handling, but skip the full-row median.
            hard = f > 0.66
            tops, tis, meds = [], [], []
            for m in range(M):
                Pb = vols[m].project(Ad, band)
                Pb = Pb / Pb.abs().pow(2).sum(1, keepdim=True).sqrt().clamp_min(1e-12)
                ccf = (Xb @ Pb.T).real.reshape(K, -1)         # (K, R' * D)
                top, ti = ccf.topk(16, dim=1)
                tops.append(top)
                tis.append(ti)
                if not hard:
                    meds.append(ccf.median(1).values)
                del ccf, Pb
            top_m = torch.stack(tops)                         # (M, K, 16)
            beta = 3.0 + 60.0 * f ** 2
            if M > 1:                                         # which model explains each class
                bm = top_m[:, :, 0]                           # (M, K)
                if hard:
                    wz = F.one_hot(bm.argmax(0), M).T.float()
                else:
                    peak = bm.max(0).values
                    spread_z = (peak - torch.stack(meds).mean(0)).clamp_min(1e-4)
                    wz = torch.softmax((bm - peak) / spread_z * beta * 2, dim=0)
            for m in range(M):
                top, ti = tops[m], tis[m]
                if hard:
                    w = torch.zeros_like(top)
                    w[:, 0] = 1
                else:
                    spread = (top[:, :1] - meds[m][:, None]).clamp_min(1e-4)
                    w = torch.softmax((top - top[:, :1]) / spread * beta, dim=1)
                w = w * wz[m][:, None]
                kk = kk_all[:, None].expand_as(ti)
                r_i, d_i = ri[ti // len(Ad)], ti % len(Ad)
                tis[m] = (ti, r_i, d_i)                       # (also for a model no class chose this iteration)
                sel = w > 1e-3
                if int(sel.sum()) == 0:                       # no class chose this model: it keeps its last map
                    continue
                vols[m].clear()
                imgs = Xr[kk[sel], r_i[sel]]
                ww = (w[sel] * w_cls[kk[sel]])[:, None, None]
                vols[m].insert(imgs * ww, ww.expand(-1, b1, bh1).contiguous(), Ad[d_i[sel]], kmax=box_a / res, ops=ops)
                _regularise_solve(vols[m])
                lowpass(vols[m], res, box_a)
                _real_space_constraints(vols[m], mask, positive=it < n_iter // 2, center=True)
        zk = top_m[:, :, 0].argmax(0)                         # (K,)
        cc_k = top_m[zk, kk_all, 0]
        score = float((cc_k * w_cls).sum() / w_cls.sum())
        sizes = gpu.weighted_bins(zk, weights=w_cls * float(pops.max()), minlength=M).round().long().tolist()
        log(f"[3d] start {start + 1}/{n_starts}: class agreement {score:.3f}"
            + (f", particles per model {sizes}" if M > 1 else "") + f" ({since(t0):.1f}s)")
        if M > 1 and min(sizes) == 0:
            score -= 1.0                                      # a start that left a model empty is not a split
        Ak = torch.empty((M, K, 3, 3), device=dev)           # each class's best orientation in every model
        for m in range(M):
            _, r_i, d_i = tis[m]
            Ak[m] = rotz(-angles[r_i[:, 0].cpu()]).to(dev) @ Ad[d_i[:, 0]]   # class = P(rotz(-a) Ad)
        # The volumes include padded spectra and accumulators. Keep only
        # the requested starts, with the original stable order for ties.
        starts.append((score, vols, Ak))
        starts.sort(key=lambda x: -x[0])
        if keep_top >= 0:
            del starts[keep_top:]
        if best is None or score > best[0]:
            best = (score, vols, Ak, cc_k.clone(), zk.clone())
        _live("classes", start + 1, n_starts, vols, [res_end] * M, box_a / b1, counts=sizes if M > 1 else None,
              poses=Ak[zk, torch.arange(K, device=zk.device)], pose_w=w_cls)
    log(f"[3d] best start: class agreement {best[0]:.3f} (per class {' '.join(f'{x:.2f}' for x in best[3].tolist())})"
        + (f"; classes per model {torch.bincount(best[4], minlength=M).tolist()}" if M > 1 else ""))
    return best[1], best[2], best[3], best[4], starts[:keep_top]


# --------------------------------------------------------------------------- stage 2: particles
def auto_pad(b: int, n_vol: float, dev, per_vol: float = 56) -> int:
    """Padding of 3D spectra: 2 if n_vol reconstructions (~per_vol (2b)^3 bytes each with half-grid accumulators,
    references and batch arrays: measured 7.4 GB peak for beta-gal at box 256) fit in 90 % of the free memory
    (gpu_free already keeps a reserve), else 1 (gridding-corrected; box 512 in 16 GB). Pad 1 costs accuracy away from
    the centre: beta-gal box 256 unmasked FSC 3.70 -> 3.93 A (masked unchanged). refine_particles, Reconstruct, Sieve,
    ParticleCurve and Best micrographs take refine_pad (a measured peak) instead."""
    return 2 if n_vol * per_vol * (2 * b) ** 3 < 0.9 * _free(dev) else 1


# refine_particles' peak per model at pad 2, in (2b)^3 bytes: two half-grid accumulators (6 G^3 bytes each) and two
# spectra (8 G^3) at the solve - the references are the half maps' spectra, not copies, and the solved halves' spectra
# are freed before the alignment. Measured 10.9 GB at box 360 (29.3 (2b)^3; RTX 5090, C3, marginalize 4, rescue,
# ref_denmod) against 15.4 GB before (41); the batch arrays are sized from what is left.
# Measured again (25,174 particles, C3, marginalize 4, local_reg + ref_denmod, CELERIS_PROFILE_3D=mem; store in host RAM
# except at 260): the solve's peak 6.46 (1.4 of it the store on the GPU) / 8.47 / 9.62 GB at boxes 260 / 324 / 340 =
# ~1.1 GB + 217 b^3 bytes (27 (2b)^3); the local_reg + ref_denmod references 5.57 / 7.76 / 8.90 GB = 1.1 GB + ~196 b^3
# (LOCAL_REG_B3), at pad 1 5.04 GB at 324 (the prior and the local statistics do not shrink with the padding). Before
# the solved halves' spectra were freed ahead of them they held two more padded spectra: 12.11 GB at 324 (324 b^3 =
# 40 (2b)^3), out of memory under a 12 GB cap with the estimate at 32. The rescue's blocks are sized from free memory.
REFINE_BYTES = 32
# refine_particles' paddings, largest first: the automatic choice (refine_pad) and the out-of-memory fallback take the
# first that fits. A fractional pad works everywhere (Volume, grid_size: 1.5 = G 576 / 672 / 768 at box 384 / 448 / 512;
# refine_particles(pad=1.5)) but is not in this list - measured against pad 1 where pad 2 does not fit, it
# gained nothing. Projections (box 48, scripts/projection_accuracy.py): 3.7 % error vs 9.3 % (pad 1) / 2.1 % (pad 2).
# Whole-run peak GPU memory (scripts/refine_pad_bench.py, PAD_SHARE below) at box 448: 7.2 / 10.6 / 18.1 GB, 512:
# 10.7 / 15.8 / ~27 GB at pad 1 / 1.5 / 2; iteration time within 10 % of pad 1's. Maps, Refine3D from the same start,
# map-model mean (per-job docking; scripts/refine_presets_eval.py), pad 2 / 1.5 / 1:
#   beta-gal 3,965 at box 450 (0.885 A, D2, 6CVM 3.5-2.8 A; on a 24 GB card the automatic choice was pad 1, RTX 5090):
#     default 0.494 / 0.498 / 0.502 (60 / 55 / 40 s), High resolution 0.509 / 0.534 / 0.535 (88 / 79 / 83 s)
#   HCN1 39,352 at box 256 (1.3 A, C4, 5U6O 4.5-3.6 A; RTX PRO 4000): default 0.523, 0.519 / 0.508, 0.507 /
#     0.506, 0.507 (two runs each; fixed fit 0.460, 0.456 / 0.440, 0.439 / 0.444, 0.445), Membrane or flexible 0.668 /
#     0.669 / 0.664 (fixed fit 0.668 / 0.656 / 0.659)
# Pad 2 helps HCN1's default arm (+0.015); pad 1.5 recovers none of it. In a box twice the particle (the large boxes
# that do not fit at pad 2) the interpolation's aliasing falls outside the particle (Volume's docstring) and pad 1 is as
# good. Put 1.5 in here (2, 1.5, 1) to have it: refine_pad, the fallback and their tests take the list as it is.
REFINE_PADS = (2, 1)
# the share of the pad-2 peak that scales with the padded grid: scripts/refine_pad_bench.py (simulated particles, C1,
# store in host RAM, RTX 5090, CELERIS_PROFILE_3D=mem) peak of a whole run at boxes 384 / 448 / 512, pad 1 / 1.5 / 2:
# 4.55 / 6.70 / 11.57, 7.20 / 10.62 / 18.11, 10.72 / 15.82 / (out of memory on 28 GB) GB = ~18.6 G^3 + ~55 b^3 bytes
# (the corrected masked FSC's ~40 b^3 the largest fixed part): 0.73 of pad 2's peak scales with G^3
PAD_SHARE = 0.73
# what does not scale with the box: cuFFT plans, batch arrays, the allocator's blocks - refine_particles' solve 1.1 GB +
# 217 b^3 (above); fixed-pose reconstruction (Reconstruct's back-projection, solve, corrected FSC and map, simulated
# particles, store excluded, RTX 5090) 2.75 / 5.20 / 8.79 GB at boxes 192 / 256 / 320
# = 1.1 GB + 235 b^3, ParticleCurve 2.69 / 5.07 GB at 192 / 256, Sieve (four quarter accumulators and the scorer) 3.49
# / 6.92 / 12.10 GB at 192 / 256 / 320 = 1.0 GB + 354 b^3 (SIEVE_SHARE). Before, these jobs took auto_pad's 448 b^3
# (Sieve 717, ParticleCurve 314 - under its own peak at box 192: 381) and Refine3D 256 b^3 without this term. On a 24 GB
# card (RTX PRO 4000, automatic pad, 4,000 simulated particles): Reconstruct pad 2 to box ~415 (was ~350; box 400 peak
# 16.4 GB, 412 17.9 of 19.0 estimated; 424 pad 1), ParticleCurve the same (412: 16.6 GB), Sieve to ~370 (was ~300; box
# 364 17.1 of 18.4 estimated, 376 pad 1); Refine3D's limit ~7 px lower than without REFINE_FIXED.
REFINE_FIXED = 1.1e9
SIEVE_SHARE = 1.4           # the Sieve's peak per b^3 over refine_particles' (354 / 256)
LOCAL_REG_B3 = 200          # b^3 bytes at pad 2 while local_reg / ref_prior make the references (above)
# refine_particles' own peak with one model at pad 2 (b^3 bytes, local regularisation included), measured after the
# reductions (Volume.real without its (b, G, G) intermediate, solve in smaller slabs, the final map without a
# merged spectrum, both halves regularised before their references are made):
# Refine3D's defaults (local_reg, insertion final, rescues), simulated particles, RTX 4500 Ada
# under CELERIS_VRAM_GB - pad 2 needs 7.5 GB at box 320 (7.0: out of memory) and 10.5 at 360 (10.0: out of memory),
# 188 / 195 b^3 above REFINE_FIXED; before them more than 9.0 / 12 GB. The older terms above (32 (2b)^3 = 256 b^3,
# LOCAL_REG_B3) stay the estimate of several models, of a reference prior (ref_denmod: not measured again) and of the
# fixed-pose jobs' share.
REFINE_ONE_B3 = 210.0
# the active set's reconstruction (refine_particles active_set, kept_insert): its own pair of half-grid accumulators
# (6 G^3 bytes each: complex64 sums and float32 weights over the G x G x (G/2 + 1) half grid) made beside the half maps'
# while the changed insertions go in - 96 b^3 at pad 2. Not in REFINE_ONE_B3 (measured without one); refine_pad leaves
# it out (an active set's step past it falls to pad 1 by the out-of-memory fallback). Two RC Live panel sessions (box
# 450, D2, 51-92k particles, 32 GB cards, 27.2-27.8 GiB allowed): every round chose pad 2 by refine_peak (20.2 GB) and
# ran out of memory in kept_insert ("tried to allocate 4.07 GiB", one accumulator at G 900).
ACTIVE_KEPT_G3 = 12.0
OOM_MIN_BP = 16             # refine_particles' out-of-memory fallback: back-projection batches halved down to this


def refine_peak(b: int, M: int, pad: float = 2, local_reg: bool = False, prior: bool = False,
                share: float = 1.0, own: bool = False, active: bool = False) -> float:
    """refine_particles' estimated peak (bytes) at padding pad: REFINE_FIXED plus the solve's - M models x
    REFINE_BYTES (2b)^3 at pad 2, of which PAD_SHARE scales with the padded grid G^3 and the rest with b^3 - or the
    references' with local regularisation / a reference prior (LOCAL_REG_B3 b^3 at pad 2, of which ~95 b^3 scales with
    (G / 2b)^3: 5.04 GB at pad 1 vs 7.76 at pad 2, box 324), whichever is larger. share: a fixed-pose job's peak per
    b^3 over this one (Reconstruct, ParticleCurve 1; Sieve SIEVE_SHARE), so the same particles get the same pad.
    own: refine_particles' own choice with one model and no reference prior - REFINE_ONE_B3 b^3 at pad 2 (local
    regularisation included), measured after the memory reductions; the fixed-pose jobs and the loader's working box
    keep the older estimate (not measured again). active: with an active set (Refine3D large_set / active_set) - its
    reconstruction keeps a pair of half-grid accumulators of its own beside the half maps' (ACTIVE_KEPT_G3)."""
    g3 = (grid_size(b, pad) / (2.0 * b)) ** 3
    kept = ACTIVE_KEPT_G3 * float(grid_size(b, pad)) ** 3 if active else 0.0
    if own and M == 1 and not prior and share == 1.0:
        return REFINE_FIXED + REFINE_ONE_B3 * b ** 3 * (PAD_SHARE * g3 + 1 - PAD_SHARE) + kept
    per = M * REFINE_BYTES * 8.0 * b ** 3 * (PAD_SHARE * g3 + 1 - PAD_SHARE)
    if (local_reg or prior) and M == 1:
        per = max(per, (LOCAL_REG_B3 - 95.0 + 95.0 * g3) * b ** 3)
    return REFINE_FIXED + share * per + kept


def refine_pad(b: int, M: int, dev, local_reg: bool = False, prior: bool = False, share: float = 1.0,
               own: bool = False):
    """refine_particles' automatic padding (own; and Reconstruct's, Sieve's, ParticleCurve's: share): the first of
    REFINE_PADS (2, then 1) whose estimated peak (refine_peak) fits in 90 % of the free memory, else the last. The
    peak's own estimate; an error past it is the fallback's (refine_particles, Reconstruct: the next pad; the store in
    host RAM, smaller batches)."""
    free = 0.9 * _free(dev)
    for p in REFINE_PADS[:-1]:
        if refine_peak(b, M, p, local_reg, prior, share, own=own) < free:
            return p
    return REFINE_PADS[-1]


def backprojection_batch(b: int, dev) -> int:
    """Particles per batch in refinement and Reconstruct. Allow for a dozen spectra per particle (CTF,
    phases, shifted copies, weights and insertion inputs) on the display GPU."""
    spectrum = b * (b // 2 + 1) * 8
    return gpu.limit_batch(dev, int(max(64, min(2048, 2e8 // spectrum))), 12 * spectrum)


def _is_oom(e: BaseException) -> bool:
    """An out-of-memory error (gpu.is_oom: the allocator's, cuFFT / cuBLAS failing to allocate their work areas, the
    RuntimeError a kernel's launcher raises, every backend's wording) - one rule for the kernel fallbacks, which let
    it through, and the retries, which must catch what those let through."""
    return gpu.is_oom(e)


def _oom_record(e: BaseException, it: int, n_iter: int, dev) -> dict:
    """What refine_particles' fallback records of an out-of-memory error: the iteration (1-based; "final": the last
    reconstruction), where (the innermost Celeris function), the memory allowed (the error's own number, else what
    this process may use: CELERIS_VRAM_GB / the card) and the error's first line."""
    msg = str(e).strip().split("\n")[0]
    tb, where = e.__traceback__, ""
    pkg = os.path.dirname(os.path.abspath(__file__)) + os.sep
    while tb is not None:
        if os.path.abspath(tb.tb_frame.f_code.co_filename).startswith(pkg):
            where = tb.tb_frame.f_code.co_name
        tb = tb.tb_next
    tb = None
    import re
    m = re.search(r"([\d.]+) GiB allowed", msg)
    if m:
        allowed = f"{float(m.group(1)):.2f} GiB allowed"
    elif gpu.is_gpu(dev):
        allowed = f"{(gpu_free(dev) + gpu.memory_reserved(dev)) / 2 ** 30:.2f} GiB for this process"
    else:
        allowed = "host memory"
    final = it >= n_iter
    return dict(iteration="final" if final else it + 1, iteration_text="the final reconstruction" if final else
                f"iteration {it + 1}", where=where, allowed=allowed, error=msg[:300])


def _pad_record(pad, how: str, b: int, dev) -> dict:
    """refine_particles.last_pad: the padding, how it was set (given / automatic / out-of-memory step), the box and the
    GPU's memory in GB (None on the CPU)."""
    gb = None
    try:
        if gpu.is_gpu(dev):
            gb = round(gpu.total_memory(dev) / 1e9, 1)
    except Exception:           # (a record, never a failure)
        gb = None
    return dict(pad=pad, how=how, box=int(b), gpu_gb=gb)


def _note_pad(rec: dict):
    """refine_particles.last_pad = rec; refine_particles.min_pad = the smallest-padding record since a job's loading
    stage reset it to None (refinecore.load): a job of several engine passes (Refine3D's symmetry_check pass, a
    per-class pass) reports the smallest."""
    refine_particles.last_pad = rec
    cur = getattr(refine_particles, "min_pad", None)
    if cur is None or rec["pad"] < cur["pad"]:
        refine_particles.min_pad = dict(rec)


def _oom_step_text(step: str) -> str:
    return {"pad 1": "continuing at pad 1 (3D spectra without padding, gridding-corrected: a little less accurate away "
                     "from the box centre)",
            "pad 1.5": "continuing at pad 1.5 (3D spectra padded 1.5x, gridding-corrected)",
            "store in host RAM": "continuing with the particle spectra in host RAM"}.get(step, f"continuing with {step}")


def _store_written(clf) -> bool:
    """Every particle row of clf's store written (the loader has finished): only then may the store move."""
    return int(getattr(clf, "_n_loaded", 0)) >= int(getattr(clf, "N", 0))


class _IterState:
    """refine_particles' state at the start of an iteration, kept so that an iteration that ran out of GPU memory is done
    again from where it started: the per-particle tensors (poses, models, scales, scores, noise, the marginalisation's
    support) as host copies (no GPU memory held), the iteration-level values and lists, the lengths of the histories it
    appends to, the helical symmetry state and both random generators. restore() puts the side effects back (histories
    cut, helical state, search-limit counts, random states, the envelope) and returns the values to rebind."""
    TENSORS = ("A", "t", "z", "pscale", "pscale_new", "pscale_pw", "pscale_k", "score", "wpart", "pose_sd", "post",
               "sigma2", "marg_w", "marg_D",
               "marg_dt", "marg_mass", "sig_g")
    VALUES = ("step", "settled", "converged", "floor_hit", "prev_step", "T0", "env", "ewald",
              "step_min", "sm_rec")
    LISTS = ("res", "fscs", "sph_raw", "cur_masks", "kmax_used", "kmax_h", "fsc_kh", "k_band", "alive")

    @staticmethod
    def _host(x):
        if torch.is_tensor(x):
            # A device transfer owns fresh storage. CPU snapshots must
            # also be independent of later in-place updates.
            data = x.detach()
            host = gpu.host_volume(data) if gpu.uses_cuda(x.device) else data.to("cpu", copy=True)
            return ("t", host, x.device)
        if isinstance(x, (list, tuple)):
            return ("l", type(x), [_IterState._host(y) for y in x])
        return ("v", x)

    @staticmethod
    def _mask_host(x: torch.Tensor | None) -> tuple:
        """Store only occupied rows of a sparse solvent mask. Bit tests preserve even negative zero."""
        if (torch.is_tensor(x) and x.ndim == 3 and x.dtype == torch.float32 and x.is_contiguous()
                and x.numel() >= 128 ** 3 and gpu.nvidia_arch(x.device) is not None):
            try:
                rows = x.detach().view(-1, x.shape[-1])
                lo, hi = torch.aminmax(rows.view(torch.int32), dim=1)
                keep = torch.nonzero((lo | hi) != 0).flatten()
                if len(keep) * 3 <= len(rows):
                    return ("mask", rows.index_select(0, keep).cpu(), x.device, keep.cpu(), x.shape)
            except gpu.OutOfMemoryError:
                pass  # Snapshotting still works with no room for the gather.
        return _IterState._host(x)

    @staticmethod
    def _back(s):
        if s[0] == "mask":
            # Restore on the host so a retry needs only the final mask on device.
            rows = s[1].new_zeros(s[4])
            rows.view(-1, s[4][-1]).index_copy_(0, s[3], s[1])
            return rows.to(s[2])
        if s[0] == "t":
            return s[1].to(s[2], copy=True)
        if s[0] == "l":
            return s[1](_IterState._back(y) for y in s[2])
        return s[1]

    def __init__(self, state: dict, clf, history: list, iters, guarded: list, profile: list, limits, hels, dev):
        self.s = {k: self._host(v) for k, v in state.items() if k != "cur_masks"}
        self.s["cur_masks"] = ("l", list, [self._mask_host(x) for x in state["cur_masks"]])
        self.clf, self.history, self.iters, self.guarded, self.profile, self.limits = \
            clf, history, iters, guarded, profile, limits
        self.n_hist = len(history)
        self.last = dict(history[-1]) if history else None
        self.n_iters = {k: len(v) for k, v in iters.items()} if iters is not None else None
        self.n_guarded, self.n_profile = len(guarded), len(profile)
        self.limits_copy = dict(limits) if limits else None
        self.hels = list(hels or ())
        self.hel = [(h.rise_a, h.twist_deg, list(h.halves_sym), list(h.dihedral_axes), len(h.history),
                     dict(h.lock_record)) for h in self.hels]
        self.envelope = getattr(clf, "envelope_a", None)
        self.dev = dev
        self.rng = (torch.get_rng_state(), gpu.get_rng_state(dev))

    def restore(self) -> dict:
        del self.history[self.n_hist:]
        if self.last is not None:
            self.history[-1] = dict(self.last)
        if self.iters is not None:
            for k, n_ in self.n_iters.items():
                del self.iters[k][n_:]
        del self.guarded[self.n_guarded:]
        del self.profile[self.n_profile:]
        if self.limits_copy is not None:
            self.limits.clear()
            self.limits.update(self.limits_copy)
        for h, (ra, tw, hs, da, nh, lr) in zip(self.hels, self.hel):
            h.rise_a, h.twist_deg, h.halves_sym, h.dihedral_axes = ra, tw, list(hs), list(da)
            del h.history[nh:]
            h.lock_record.clear()
            h.lock_record.update(lr)
        if self.envelope is not None:
            self.clf.envelope_a = self.envelope
        torch.set_rng_state(self.rng[0])
        gpu.set_rng_state(self.rng[1], self.dev)
        # _back already rebuilds each list, including nested starting maps.
        return {k: self._back(v) for k, v in self.s.items()}


def mask_at_box(mask: torch.Tensor, b: int, dev) -> torch.Tensor:
    """A mask of another box over the same field of view at box b, voxel values kept ((b / b1)^3 over _to_box, which
    alone scales them by (b1 / b)^3: a soft sphere 64 -> 96 came out with a maximum of 0.30), within 0 .. 1."""
    b1 = mask.shape[0]
    if b1 == b:
        return mask.to(dev).float().clamp(0, 1)
    return (_to_box(mask.to(dev).float(), b, dev) * (b / b1) ** 3).clamp(0, 1)


def _to_box(init, b: int, dev) -> torch.Tensor:
    """Real map of a Volume (or a real map itself), Fourier-cropped/padded to box b."""
    r = init.to(dev).float() if torch.is_tensor(init) else init.real()
    b1 = r.shape[0]
    if b1 == b:
        return r
    from .voltools import _centered_fft, _center_real
    spectrum = _centered_fft(r)
    del r
    resized = _box_spectrum(spectrum, b)
    del spectrum
    real = torch.fft.ifftn(resized).real
    del resized
    return _center_real(real)


def _box_spectrum(spectrum: torch.Tensor, b: int) -> torch.Tensor:
    """Resize a full complex grid without folding either Nyquist plane."""
    b1 = len(spectrum)
    if max(b, b1) < 160:
        # On small maps a single centred crop/pad costs fewer launches.
        left = b // 2 - b1 // 2
        centred = F.pad(torch.fft.fftshift(spectrum), (left, b - b1 - left) * 3)
        resized = torch.fft.ifftshift(centred)
    else:
        # Keep frequencies from -floor(n/2) to ceil(n/2)-1. Only the
        # negative Nyquist plane survives for even n. In FFT order these
        # are the eight corners, at identical offsets from both ends.
        from itertools import product
        n = min(b, b1)
        q = n // 2
        sides = (slice(0, n - q), slice(-q, None)) if q else (slice(0, n),)
        resized = spectrum.new_empty((b,) * 3)
        if b > b1:
            resized.zero_()
        for block in product(sides, repeat=3):
            resized[block].copy_(spectrum[block])
    return resized


def _start_at(init, b: int, dev) -> torch.Tensor:
    """A start map (a real map or a Volume, in the units of the particle spectra at its own box) at box b in those units
    at b: Fourier-cropped / padded and x (b / b1)^2 (class3d.rebox's rule: a map of box b1 projects to spectra b1 / b
    times those of the same voxel values at b). Without the factor InitialModel's starts from its smaller class-stage /
    projection-matching boxes began (b_s / b)^2 too weak (0.12 - 0.44 of the data's scale; the first global searches favoured views of
    high projected power: orientation consistency 0.910 / 0.919 / 0.890 -> 0.916 / 0.939 / 0.903 on three seeds)."""
    r = init.to(dev).float() if torch.is_tensor(init) else init.real()
    b1 = r.shape[0]
    return _to_box(r, b, dev) * ((b / b1) ** 2 if b1 != b else 1.0)


_PARALLEL = [0]      # shares running on several GPUs at once (on_devices)


def _group_noise_add(rpg: torch.Tensor, rcg: torch.Tensor, g_r: torch.Tensor, r_sh: torch.Tensor,
                     cnt: torch.Tensor) -> None:
    """refine_particles' noise_groups: a batch's residual power per particle and shell (r_sh) and its shells' pixel
    counts (cnt: per shell, or per particle and shell) added to its groups' sums (rows g_r), in place - undone with the
    batch on out of memory."""
    rpg.index_add_(0, g_r, r_sh.to(rpg.dtype))
    rcg.index_add_(0, g_r, (cnt[None].expand(len(g_r), -1) if cnt.dim() == 1 else cnt).to(rcg.dtype))


def _free(dev, release: bool = True) -> float:
    """Free memory on dev (bytes) after releasing PyTorch's cached blocks. While on_devices runs shares concurrently
    nothing is released (another thread's kernels may still use blocks its tensors just returned to the cache: unmapped,
    an illegal memory access); the cached blocks count as free instead. release False: the same reading without the
    release, also outside on_devices (a caller that only sizes a step: no synchronising cache flush per call)."""
    if not gpu.is_gpu(dev):
        return 8e9
    if _PARALLEL[0] or not release:
        return float(gpu_free(dev) + gpu.memory_reserved(dev) - gpu.memory_allocated(dev))
    release_cache()
    return float(gpu_free(dev))                 # CELERIS_VRAM_GB caps it


def _fsc_free(dev: torch.device | str, n: int) -> float:
    return _budget_for(dev, 48 * n ** 3)


def _budget_for(dev: torch.device | str, limit: float) -> float:
    """Skip the synchronizing flush only when uncached memory already permits the largest choice."""
    if gpu.nvidia_arch(dev) is not None:
        # gpu_free subtracts the reserve and applies user and sharing caps.
        # Do not count fragmented cached blocks towards the threshold.
        free = gpu_free(dev)
        if free > limit:
            return free
    return _free(dev)


def _box_free(dev) -> float:
    """working_box's reading of dev's free memory (_free)."""
    return _free(dev)


def _box_alone(dev, free: float) -> float:
    """working_box's reading with the memory other processes hold on dev counted free (engine.gpu_free_alone; = free on
    the CPU)."""
    return float(gpu_free_alone(dev, free)) if gpu.is_gpu(dev) else free


def working_box(clf, n_acc: int, n_ft: int, log=print, max_box: int = 0, hint: str = "", upto: int = 0) -> int:
    """Largest even box <= the loaded working box (and <= max_box, if set) whose 3D volumes fit on the GPU. Per
    b^3: a padded volume with accumulators 160 bytes (n_acc of them), a spectrum-only volume 64 bytes (n_ft), FFT
    transients ~320; plus 1.5 GB for particle batches. Data that would not fit is never pushed to (WSL: swapped)
    host memory. Records clf.working_box_cut (None, or why the box is below the loaded one: max_box / gpu_gb) for the
    job's summary warning (refinecore.reduced_box_summary). A box that only other programs' GPU memory would lower is
    waited for, then refused (engine.box_for_memory, GpuMemoryShort; hint: the job's own way to a smaller box). upto:
    the largest box the caller will use (its maps' own resolution: no reduction, nothing recorded or waited for
    above it)."""
    per = n_acc * 160 + n_ft * 64 + 320
    b = min(int(clf.bmax), int(upto)) if upto and upto > 0 else int(clf.bmax)
    loaded = b
    cut = dict(loaded=loaded)
    if max_box and max_box < b:                      # the user's cap (memory, speed): Nyquist coarser accordingly
        b = max(32, int(max_box) // 2 * 2)
        cut["max_box"] = b
        log(f"[3d] maps at most {b} px (max_box): Nyquist {2 * clf.box_a / b:.1f} A instead of "
            f"{2 * clf.box_a / loaded:.1f} A")
    bmax = b
    b, free = box_for_memory(bmax, lambda x: (per * x ** 3 + 1.5e9) / 0.85, lambda: _box_free(clf.dev),
                             lambda f: _box_alone(clf.dev, f), smallest=32, dev=clf.dev, what="the 3D working box",
                             box_a=clf.box_a, hint=hint, log=log)
    if b < bmax:
        cut["gpu_gb"] = round(free / 1e9, 1)
        log(f"[3d] GPU memory: {free / 1e9:.1f} GB free -> 3D working box {b} px instead of {bmax} "
            f"(Nyquist {2 * clf.box_a / b:.1f} A instead of {2 * clf.box_a / bmax:.1f} A)")
    try:
        clf.working_box_cut = dict(cut, box=int(b)) if b < loaded else None
    except AttributeError:                           # (a stand-in that takes no attributes)
        pass
    return b


def _batch_ctf(clf: Classifier2D, indices: torch.Tensor, dev: torch.device | str) -> torch.Tensor:
    """Queue uploads of gathered rows on the consumer stream. Keep downloads synchronous."""
    rows = clf.ctf_p[indices]
    return rows.to(dev, non_blocking=rows.device.type == "cpu")


def _kband(clf, kmax: float) -> dict:
    """The kmax keyword of clf._fetch / _fetch_align (cycles per box: the caller uses no frequency beyond it) for a
    packed particle store (Params.store_bits: only those frequencies are read and sent); other stores and stand-ins:
    none."""
    return {"kmax": float(kmax)} if getattr(clf, "_packed", None) is not None else {}


def _devices(clf) -> list:
    return list(getattr(clf, "devs", None) or [clf.dev])


def on_devices(clf, n: int, work, min_share: int = 2000) -> list:
    """Run work(lo, hi, dev) over contiguous shares of range(n), one thread per GPU of clf (clf.devs; one share when
    there is one GPU or few items). Returns the results in share order. GPU work from several threads runs
    concurrently; each share uses its own device's memory."""
    devs = _devices(clf)
    k = max(1, min(len(devs), n // max(1, min_share)))
    if k == 1:                          # (its device current, as a worker thread's: Triton launches on the current one)
        with gpu.use(devs[0]):
            return [work(0, n, devs[0])]
    cuts = [round(n * i / k) for i in range(k + 1)]
    out, errs = [None] * k, []
    from .multigpu import warm_up
    warm_up(devs[:k])                   # torch's lazy linalg loader is not thread-safe (multigpu.warm_up)

    from .gpulock import chain, current_chain
    tok = current_chain()                # (the workers work for the caller's job: its GPU leases are theirs)

    def run(i):
        try:
            with gpu.use(devs[i]), chain(tok):
                out[i] = work(cuts[i], cuts[i + 1], devs[i])
                gpu.synchronize(devs[i])
        except BaseException as e:      # noqa: BLE001 - re-raised in the caller's thread
            errs.append(e)

    import contextvars
    import threading
    # each worker in a copy of the caller's context: the job's FSC bridge rule and fallback record (maputil scopes)
    th = [threading.Thread(target=contextvars.copy_context().run, args=(run, i)) for i in range(k)]
    _PARALLEL[0] += 1
    try:
        for x in th:
            x.start()
        for x in th:
            x.join()
    finally:
        _PARALLEL[0] -= 1
    if errs:
        # raised with no reference cycle left: each error's traceback holds its worker's frame, whose closure holds
        # errs and out - kept, the failed worker's and the finished workers' GPU tensors waited for the cyclic
        # collector, and a caller's out-of-memory retry (refine_particles, Reconstruct) ran beside them
        err = errs[0]
        errs.clear()
        out.clear()
        try:
            raise err
        finally:
            err = None
    return out


def _cat_to(parts: list, dev):
    """Concatenate per-share results (tensors or tuples of tensors, first axis = items) on dev."""
    if isinstance(parts[0], torch.Tensor):
        return torch.cat([p.to(dev) for p in parts])
    return tuple(torch.cat([p[i].to(dev) for p in parts]) for i in range(len(parts[0])))


# refine_particles(global_method="beam") runs fastsearch.beam_search only at alignment resolutions finer than this
# (A); coarser, the grid's whole band is a few hundred frequencies and its search is cheaper (CB1, 91k particles, 6 A:
# grid 10.3 s, beam 21 s on an RTX 5090), and a particle moves there only when the grid's pose scores 3 above its own
# (the grid's rule). Finer, every particle takes the beam search's pose. Map-model FSC, Refine3D from a map with
# global_every 10 (scripts/refine_presets_eval.py, RTX 5090; none / grid / beam): HCN1 4.5-3.6 A 0.654 / 0.642 /
# 0.629, beta-gal 3.5-2.8 A 0.490 / 0.453 / 0.491, CB1 4.0-3.3 A 0.596 / 0.579 / 0.612. The +3 rule on the beam passes
# too moves ~0.1 % of particles and reads as none (0.652 / 0.485 / 0.591).
BEAM_FROM_A = 5.0


def global_search_multi(clf, idx, A, t, refs, half, res_a, step_deg, sigma2=None, particle_scales=None, **kw):
    """global_search with the particles shared among clf's GPUs (refs copied to each); results on clf.dev."""
    particle_scales = _search_particle_scales(particle_scales, len(idx), clf.dev)
    def work(lo, hi, d):
        return global_search(clf, idx[lo:hi], A[lo:hi], t[lo:hi], [r.on(d) for r in refs], half[lo:hi], res_a, step_deg,
                             None if sigma2 is None else sigma2.to(d), dev=d,
                             particle_scales=None if particle_scales is None else particle_scales[lo:hi], **kw)
    return _cat_to(on_devices(clf, len(idx), work), clf.dev)


def score_poses_multi(clf, idx, A, t, refs, half, res_a, sigma2=None, particle_scales=None, block: int | None = None,
                      reduce=None, **kw):
    """score_poses with the particles shared among clf's GPUs; results (ll (n, J), shifts (n, J, 2)) on the host.
    The particles go in blocks sized from the free GPU memory: score_poses holds a block's candidate poses, scores, best
    offsets and shifts on its GPU (~64 bytes per candidate and particle) - a rescue of 757k particles x 459 candidates
    asked for 11.7 GB at once and failed on a 16 GB card (a Refine3D of one of our data sets). block: particles per block (None: from
    memory). A and t may be made per block (anything with .shape and [lo:hi]: _Cands). reduce(ll, ts, lo, hi) -> a tuple
    of tensors: applied to each block's results on the host, the blocks' tuples concatenated instead of (ll, shifts) -
    the (n, J) tables are never held whole (a rescue of 865k particles held 25 GB of them on the host)."""
    n = len(idx)
    particle_scales = _search_particle_scales(particle_scales, n, clf.dev)
    J = int(A.shape[1])
    devs = _devices(clf)
    polish = (reduce is not None and isinstance(A, _Cands) and isinstance(t, _CandShifts)
              and A.base.device.type == A.R.device.type == t.base_t.device.type == "cpu"
              and A.base.dtype == A.R.dtype == t.base_t.dtype == torch.float32
              and not torch.is_autocast_enabled("cpu") and not torch.is_autocast_enabled()
              and not any(x.requires_grad for x in (A.base, A.R, t.base_t))
              and not torch.are_deterministic_algorithms_enabled()
              and all(gpu.nvidia_arch(d) is not None for d in devs))
    if block is None:
        # Bound each worker's rotation table even on large cards. Keep
        # enough particles to distribute the block with on_devices.
        if polish:
            per_device = max(1024 if len(devs) == 1 else 2000, (1 << 19) // J)
            free = min(_budget_for(d, 5 * 64 * J * per_device) for d in devs)
        else:
            free = min(_free(d) for d in devs)
        rows = int(max(2048, 0.2 * free / (64 * J)))
        block = (min(rows, per_device) if polish else rows) * len(devs)
        if reduce is not None:
            # Host storage for the poses, scores, shifts and copies across all workers.
            block = min(block, max(2048, int(REDUCE_BLOCK_BYTES // (64 * J))))
    out_ll, out_t = [], []
    for b0 in range(0, n, block):
        b1 = min(n, b0 + block)

        def work(lo, hi, d, b0=b0):
            lo, hi = lo + b0, hi + b0
            if polish:
                poses = A.on_device(lo, hi, d)
                shifts = t.base_t[lo:hi].to(d).repeat_interleave(t.n_r, dim=1)
            else:
                poses, shifts = A[lo:hi], t[lo:hi]
            return score_poses(clf, idx[lo:hi], poses, shifts, [r.on(d) for r in refs], half[lo:hi], res_a,
                               sigma2=None if sigma2 is None else sigma2.to(d), dev=d,
                               particle_scales=None if particle_scales is None else particle_scales[lo:hi], **kw)
        ll, ts = _cat_to(on_devices(clf, b1 - b0, work), "cpu")
        if reduce is not None:
            out_ll.append(reduce(ll, ts, b0, b1))
            continue
        out_ll.append(ll)
        out_t.append(ts)
    if reduce is not None:
        return tuple(torch.cat(x) for x in zip(*out_ll))
    return torch.cat(out_ll), torch.cat(out_t)


class _Cands:
    """Candidate poses R[j] @ base[i, k] (particle i, base pose k, local rotation j: index k * len(R) + j), made per
    block of particles when score_poses_multi reads [lo:hi] - the (n, K x R, 3, 3) table is never held whole. The same
    values as (R[None, None] @ base[:, :, None]).reshape(n, -1, 3, 3)."""

    def __init__(self, base: torch.Tensor, R: torch.Tensor):
        self.base, self.R = base, R
        self.shape = (base.shape[0], base.shape[1] * R.shape[0], 3, 3)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, s):
        b = self.base[s]
        return (self.R[None, None] @ b[:, :, None]).reshape(b.shape[0], -1, 3, 3)

    def on_device(self, lo: int, hi: int, dev: torch.device | str) -> torch.Tensor:
        """Upload only base poses and rotations. Match CPU 3x3 matmul's separate FP32 products and sums."""
        left = self.R.to(dev)[None, None]
        right = self.base[lo:hi].to(dev)[:, :, None]
        out = left[..., 0, None] * right[..., None, 0, :]
        for i in (1, 2):
            out.add_(left[..., i, None] * right[..., None, i, :])
        return out.reshape(hi - lo, -1, 3, 3)

    def pick(self, lo: int, hi: int, j: torch.Tensor) -> torch.Tensor:
        """Rows lo..hi, candidate j (m, ...) of each: R[j % nR] @ base[i, j // nR], without the block's whole table."""
        nr = self.R.shape[0]
        b = self.base[lo:hi]
        ar = torch.arange(hi - lo).view(-1, *([1] * (j.dim() - 1)))
        return self.R[j % nr] @ b[ar, j // nr]


class _CandShifts:
    """Each base pose's shift repeated for its len(R) local rotations (as _Cands), made per block."""

    def __init__(self, base_t: torch.Tensor, n_r: int):
        self.base_t, self.n_r = base_t, n_r
        self.shape = (base_t.shape[0], base_t.shape[1] * n_r, 2)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, s):
        b = self.base_t[s]
        return b[:, :, None].expand(-1, -1, self.n_r, -1).reshape(b.shape[0], -1, 2)


def _best_of(cands):
    """score_poses_multi reduce: each particle's best candidate (log-likelihood, pose, shift)."""
    def red(ll, ts, lo, hi):
        k = ll.argmax(1)
        ar = torch.arange(hi - lo)
        return ll.max(1).values, cands.pick(lo, hi, k), ts[ar, k]
    return red


def _search_particle_scales(scales, n: int, dev):
    """Fixed image contrast, one value per row (not a per-hypothesis amplitude fit)."""
    if scales is None:
        return None
    a = torch.as_tensor(scales, device=dev, dtype=torch.float32)
    if a.shape != (n,) or not bool(torch.isfinite(a).all()) or not bool((a > 0).all()):
        raise ValueError("particle_scales must have one finite positive value per particle")
    return a


def _mm(a: torch.Tensor, b: torch.Tensor, tf32: bool) -> torch.Tensor:
    """a @ b (2D, float32) at the precision asked for, per call: tf32 on CUDA = tf32mm.mm (a Triton kernel on TF32
    tensor cores, float32 accumulation; no process-wide switch is touched, so no other thread's products change);
    else float32 (torch.mm; Celeris keeps PyTorch's TF32 switch off: celeris/__init__.py). The searches' candidate
    lists use tf32 (global_search's rescue search, RESCUE_TF32; fastsearch); their power terms and every decision are
    float32."""
    if tf32 and a.is_cuda:
        from . import tf32mm
        return tf32mm.mm(a, b)
    return torch.mm(a, b)


def _global_scan_kept(Xs, C2, Pk, P2k, hc, S, sel, scaled, lp_Ah, topk, tops, bests, tf32=False, h0=0, c16=None):
    """global_search's scan of one chunk of m particles over every orientation of the grid, against the projections
    kept for its half set: Pk = [Re P; Im P] (2F, H), P2k = |P|^2 (F, H). Xs (S m, F): the particles' weighted spectra
    at each of the S offsets (offset-major), C2 (m, F). Re<X, P> = [Re X, -Im X] . [Re P; Im P]: one GEMM per chunk of
    hc orientations. Updates tops = (top_ll, top_h, top_s) (topk > 1) or bests = (best_ll, best_h, best_s) at rows sel,
    as the chunked loop of global_search does. tf32: the cross-term GEMM on TF32 tensor cores (the power term stays
    float32). h0: the grid index of Pk's first column (a block of the grid; lp_Ah is the block's). c16 (topk 1):
    (Pk / sp in float16, sp, T) - global_search's cand16: the T best orientations per particle by the float16 scan
    (each at its best offset), then their float32 scores at every offset (_scan_candidates)."""
    m = len(sel)
    H = Pk.shape[1]
    Xc = torch.cat([Xs.real, -Xs.imag], 1)                                              # (S m, 2F)
    dev = Xc.device
    if c16 is not None and topk == 1:
        _scan_candidates(Xc, C2, Pk, P2k, hc, S, sel, scaled, lp_Ah, bests, h0, *c16)
        return
    for c in range(0, H, hc):
        c1 = min(H, c + hc)
        gpu.finish_mps_batch(dev)
        pw = _mm(C2, P2k[:, c:c1], False).mul_(0.5)                                     # (m, Hc)
        ll = _mm(Xc, Pk[:, c:c1], tf32)                                                 # (S m, Hc)
        sb = None
        if S > 1:
            # the best offset of each orientation first, then the power term (and prior) on (m, Hc): both are the same
            # for every offset and what follows is monotone in the cross term (float rounding included), so the scores
            # are those of subtracting first; the (S m, Hc) array is read once instead of three times (the scan of a
            # HeteroRefine without poses, 69 offsets: ~40 % of its time went to those passes)
            ll, sb = ll.view(S, m, -1).max(0)                                           # (m, Hc)
        if scaled:
            ll = ll.clamp_min(0) ** 2 / (4 * pw.clamp_min(1e-30))
        else:
            ll.sub_(pw)
        if lp_Ah is not None:
            ll.add_(lp_Ah[c:c1])
        if topk > 1:
            top_ll, top_h, top_s = tops
            v, k = torch.topk(torch.cat([top_ll[sel], ll], 1), topk, dim=1)
            hh = torch.cat([top_h[sel], torch.arange(h0 + c, h0 + c1, device=dev).expand(m, -1)], 1)
            top_ll[sel], top_h[sel] = v, hh.gather(1, k)
            if sb is not None:
                top_s[sel] = torch.cat([top_s[sel], sb], 1).gather(1, k)
            continue
        best_ll, best_h, best_s = bests
        v, k = ll.max(1)
        upd = v > best_ll[sel]
        best_ll[sel[upd]] = v[upd]
        best_h[sel[upd]] = k[upd] + c + h0
        if sb is not None:
            best_s[sel[upd]] = sb.gather(1, k[:, None])[:, 0][upd]


def _scan_candidates(Xc, C2, Pk, P2k, hc, S, sel, scaled, lp_Ah, bests, h0, P16, sp, T):
    """_global_scan_kept with candidates (global_search cand16): the cross terms of every orientation and offset on
    float16 tensor cores (Xc and Pk scaled into float16's range), each orientation at its best offset, the power term
    and prior in float32; the T best orientations per particle kept and scored again in float32 at every offset
    (cross = [Re X, -Im X] . [Re P; Im P], power and prior as the scan's); the best of them updates bests."""
    m = len(sel)
    H = Pk.shape[1]
    T = int(min(T, H))
    dev = Xc.device
    sx = Xc.abs().amax().clamp_min(1e-30)
    X16 = (Xc / sx).half()
    f = float(sx * sp)
    tv = torch.full((m, T), -float("inf"), device=dev)
    th = torch.zeros((m, T), dtype=torch.long, device=dev)
    for c in range(0, H, hc):
        c1 = min(H, c + hc)
        pw = _mm(C2, P2k[:, c:c1], False).mul_(0.5)                                     # (m, Hc)
        ll = torch.mm(X16, P16[:, c:c1]).view(S, m, -1).amax(0).float().mul_(f)       # (m, Hc)
        ll = ll.clamp_min(0) ** 2 / (4 * pw.clamp_min(1e-30)) if scaled else ll.sub_(pw)
        if lp_Ah is not None:
            ll.add_(lp_Ah[c:c1])
        tv, k = torch.topk(torch.cat([tv, ll], 1), T, dim=1)
        th = torch.cat([th, torch.arange(c, c1, device=dev).expand(m, -1)], 1).gather(1, k)
        del ll, pw
    X16 = tv = None
    hk = th.reshape(-1)
    cr = torch.bmm(Pk[:, hk].T.reshape(m, T, -1), Xc.view(S, m, -1).permute(1, 2, 0))        # (m, T, S)
    pw = 0.5 * torch.bmm(P2k[:, hk].T.reshape(m, T, -1), C2[:, :, None])                     # (m, T, 1)
    ll = cr.clamp_min(0) ** 2 / (4 * pw.clamp_min(1e-30)) if scaled else cr - pw
    if lp_Ah is not None:
        ll = ll + lp_Ah[th][..., None]
    v, k = ll.reshape(m, -1).max(1)
    best_ll, best_h, best_s = bests
    upd = v > best_ll[sel]
    best_ll[sel[upd]] = v[upd]
    best_h[sel[upd]] = th.gather(1, (k // S)[:, None])[:, 0][upd] + h0
    best_s[sel[upd]] = (k % S)[upd]


VIEW_LIMIT_MIN_SHARE = 0.5      # global_grid(refine=True): directions refined until this share of the whole grid's


def global_grid(step_deg: float, ops: torch.Tensor | None = None, tilt_limit=0.0, dev="cpu",
                refine: bool = False) -> torch.Tensor:
    """global_search's orientations (H, 3, 3): Fibonacci view directions x in-plane angles about step_deg apart, one
    asymmetric unit of ops (asymmetric_unit, a quarter-step margin), and with tilt_limit (a number or a ViewLimit) only
    the views in its band (tilt_inside; Rz(psi) A keeps A's third row, so the in-plane angle never changes a pose's
    tilt). refine: when fewer than VIEW_LIMIT_MIN_SHARE of the whole grid's directions are left (share f), the
    direction step becomes step x sqrt(f) (at least step / 8; in-plane angles at step_deg), so a narrow cap keeps about
    as many hypotheses as an unlimited search - never more - instead of one or two directions (the rescue's 11-17 deg
    step at 30 A); none left: ValueError."""
    rot, tilt = sphere_directions(step_deg)
    R = int(round(360 / step_deg))
    psi = torch.arange(R, dtype=torch.float32) * 360 / R
    Ad = euler_to_matrix(rot, tilt, torch.zeros_like(rot))
    if (_is_limit(tilt_limit) or tilt_limit) and refine:
        ds = step_deg
        keep = tilt_inside(Ad, tilt_limit)
        f = tilt_limit.share() if _is_limit(tilt_limit) else tilt_share(tilt_limit)     # (any copy counting)
        if f < VIEW_LIMIT_MIN_SHARE:
            ds = max(step_deg / 8, step_deg * math.sqrt(f))
            r_, t_ = sphere_directions(ds)
            Ad = euler_to_matrix(r_, t_, torch.zeros_like(r_))
            keep = tilt_inside(Ad, tilt_limit)
        Ad = Ad[keep]
        if not len(Ad):
            raise ValueError(f"the view limit leaves no viewing direction of a {ds:.2f} deg grid: widen it")
    Ah = asymmetric_unit((rotz(psi)[:, None] @ Ad[None]).reshape(-1, 3, 3).to(dev), ops, step_deg / 4)
    if (_is_limit(tilt_limit) or tilt_limit) and not refine:
        Ah = Ah[tilt_inside(Ah, tilt_limit)]
    return Ah


_GRID_KEPT: dict = {}           # _search_grid: the last grid made per device


def _search_grid(step_deg: float, ops, tilt_limit, dev) -> torch.Tensor:
    """global_search's grid: global_grid(step_deg, ops, tilt_limit, dev, refine=True), the last one made on each device
    kept while the next search asks for the same step and operators without a view limit (the same tensor: read only).
    InitialModel's projection-matching rounds search the same grid ~250 times a run; making it took 22 ms a call, 5.5 s
    of a 121 s run (4,452 particles, D2, RTX PRO 4500 Blackwell)."""
    if _is_limit(tilt_limit) or tilt_limit:
        return global_grid(step_deg, ops, tilt_limit, dev, refine=True)
    key = (float(step_deg), None if ops is None else tuple(ops.detach().reshape(-1).cpu().tolist()))
    kept = _GRID_KEPT.get(str(dev))
    if kept is None or kept[0] != key:
        kept = (key, global_grid(step_deg, ops, 0.0, dev, refine=True))
        _GRID_KEPT[str(dev)] = kept
    return kept[1]


def _global_scan_blocks(clf, idx, A, t, refs, half, res_a, b, box_a, band, fy, fx, ph, isig, Ah, H, hb, hc, npc,
                        proj_chunk, S, sh, Es, scales, scaled, ori_prior, lp_Ah, topk, dev, top_ll, top_h, top_s,
                        best_ll, best_h, best_s, cur_ll, t_in, tf32=False):
    """global_search's loop without kept projections (the same chunks, products and merges, in the same order), with
    each block of hb orientations' projections made once per half set and kept as P.real, P.imag and |P|^2 (hb, F);
    a chunk's operands are the slices of the block, made as that loop makes them from a fresh projection. Returns
    global_search's results."""
    at = band.flatten().nonzero()[:, 0]
    fyb, fxb = fy[at // len(fx)], fx[at % len(fx)]
    for h in (0, 1):
        sel_h = torch.nonzero(half.to(dev) == h).squeeze(1)
        if not len(sel_h):
            continue
        for o0 in range(0, H, hb):
            o1 = min(H, o0 + hb)
            Pre = Pim = Pab = None
            Pre = torch.empty((o1 - o0, int(band.sum())), device=dev)
            Pim = torch.empty_like(Pre)
            Pab = torch.empty_like(Pre)
            for c in range(o0, o1, proj_chunk):
                e_ = min(o1, c + proj_chunk)
                P = refs[h].project(Ah[c:e_], band)                                            # (Hc, F)
                Pre[c - o0:e_ - o0], Pim[c - o0:e_ - o0], Pab[c - o0:e_ - o0] = P.real, P.imag, P.abs() ** 2
                del P
            for p0 in range(0, len(sel_h), npc):
                sel = sel_h[p0:p0 + npc]
                j = idx[sel.cpu()]
                x = clf._fetch_align(j, dev, b, **_kband(clf, box_a / res_a)).flatten(1).index_select(1, at)
                ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a,
                             bfactor=has_bfactor(clf.ctf_p), at=at)
                tt = t_in[sel]
                e_t = torch.exp(-1j * ph * (fxb[None] * tt[:, 0, None] + fyb[None] * tt[:, 1, None]))
                X = (x.conj() * e_t * ctf) * isig
                C2 = (ctf * ctf) * isig
                if scales is not None:
                    a = scales[sel, None]
                    X, C2 = X * a, C2 * a.square()
                del x, e_t, ctf
                if o0 == 0:
                    P = refs[h].project(A[sel], band)
                    c_, p_ = (X * P).real.sum(1), (C2 * P.abs() ** 2).sum(1)
                    cur_ll[sel] = c_.clamp_min(0) ** 2 / (2 * p_.clamp_min(1e-30)) if scaled else c_ - 0.5 * p_
                    if ori_prior is not None:
                        cur_ll[sel] = cur_ll[sel] + ori_prior(A[sel])
                    del P
                Xs = X if sh is None else (X[None] * Es[:, None]).reshape(S * len(sel), -1)
                Xr = [Xs.real.contiguous()]
                Xi = [Xs.imag.contiguous()]
                del X, Xs
                for c in range(o0, o1, hc):
                    gpu.finish_mps_batch(dev)
                    c1 = min(o1, c + hc)
                    Pr, Pi = Pre[c - o0:c1 - o0].T.contiguous(), Pim[c - o0:c1 - o0].T.contiguous()
                    pw = 0.5 * _mm(C2, Pab[c - o0:c1 - o0].clone().T, False)     # (a fresh operand as that loop's: the same
                                                                          # BLAS path, bit for bit)
                    if S > 1:
                        c_ = _mm(Xr[0], Pr, tf32).sub_(_mm(Xi[0], Pi, tf32)).view(S, len(sel), -1)   # (S, m, Hc)
                        c_, sb = c_.max(0)      # the best offset first (as _global_scan_kept)        # (m, Hc)
                        ll = c_.clamp_min(0) ** 2 / (4 * pw.clamp_min(1e-30)) if scaled else c_ - pw
                        if lp_Ah is not None:
                            ll = ll + lp_Ah[None, c:c + hc]
                        del c_
                        if topk > 1:
                            v, k = torch.topk(torch.cat([top_ll[sel], ll], 1), topk, dim=1)
                            hh = torch.cat([top_h[sel], torch.arange(c, c + ll.shape[1], device=dev).expand(len(sel), -1)], 1)
                            ss = torch.cat([top_s[sel], sb], 1)
                            top_ll[sel], top_h[sel], top_s[sel] = v, hh.gather(1, k), ss.gather(1, k)
                            continue
                        v, k = ll.max(1)
                        upd = v > best_ll[sel]
                        best_ll[sel[upd]] = v[upd]
                        best_h[sel[upd]] = k[upd] + c
                        best_s[sel[upd]] = sb.gather(1, k[:, None])[:, 0][upd]
                        continue
                    ll = _mm(Xr[0], Pr, tf32) - _mm(Xi[0], Pi, tf32)                       # (n_chunk, Hc)
                    ll = ll.clamp_min(0) ** 2 / (4 * pw.clamp_min(1e-30)) if scaled else ll - pw
                    if lp_Ah is not None:
                        ll = ll + lp_Ah[None, c:c + hc]
                    if topk > 1:
                        v, k = torch.topk(torch.cat([top_ll[sel], ll], 1), topk, dim=1)
                        hh = torch.cat([top_h[sel], torch.arange(c, c + ll.shape[1], device=dev).expand(len(sel), -1)], 1)
                        top_ll[sel], top_h[sel] = v, hh.gather(1, k)
                        continue
                    v, k = ll.max(1)
                    upd = v > best_ll[sel]
                    best_ll[sel[upd]] = v[upd]
                    best_h[sel[upd]] = k[upd] + c
            Pre = Pim = Pab = None
    gpu.finish_mps_batch(dev)
    if topk > 1:
        if sh is not None:
            return Ah[top_h], top_ll, cur_ll, t_in[:, None] + sh[top_s]
        return Ah[top_h], top_ll, cur_ll
    if sh is not None:
        return Ah[best_h], best_ll, cur_ll, t_in + sh[best_s]
    return Ah[best_h], best_ll, cur_ll


def _global_scan_kept_blocks(clf, idx, A, t, refs, half, res_a, b, box_a, band, fy, fx, ph, isig, Ah, H, hb, hc, npc,
                             proj_chunk, S, sh, Es, scales, scaled, ori_prior, lp_Ah, topk, dev, top_ll, top_h, top_s,
                             best_ll, best_h, best_s, cur_ll, t_in, tf32):
    """global_search's kept-projection loop (Pk = [Re P; Im P], P2k = |P|^2, _global_scan_kept, its precision tf32)
    over blocks of hb orientations, each made once per half set. Returns global_search's results."""
    Fb = int(band.sum())
    tops = (top_ll, top_h, top_s) if topk > 1 else None
    for h in (0, 1):
        sel_h = torch.nonzero(half.to(dev) == h).squeeze(1)
        if not len(sel_h):
            continue
        for o0 in range(0, H, hb):
            o1 = min(H, o0 + hb)
            Pk = P2k = None
            Pk = torch.empty((2 * Fb, o1 - o0), device=dev)
            P2k = torch.empty((Fb, o1 - o0), device=dev)
            for c in range(o0, o1, proj_chunk):
                e_ = min(o1, c + proj_chunk)
                P = refs[h].project(Ah[c:e_], band)                                            # (Hc, F)
                Pk[:Fb, c - o0:e_ - o0], Pk[Fb:, c - o0:e_ - o0] = P.real.T, P.imag.T
                P2k[:, c - o0:e_ - o0] = (P.real ** 2 + P.imag ** 2).T
                del P
            for p0 in range(0, len(sel_h), npc):
                sel = sel_h[p0:p0 + npc]
                j = idx[sel.cpu()]
                x = clf._fetch_align(j, dev, b, **_kband(clf, box_a / res_a))
                ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
                tt = t_in[sel]
                e_t = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
                X = (x.conj() * e_t * ctf)[:, band] * isig
                C2 = (ctf * ctf)[:, band] * isig
                if scales is not None:
                    a = scales[sel, None]
                    X, C2 = X * a, C2 * a.square()
                del x, e_t, ctf
                if o0 == 0:
                    P = refs[h].project(A[sel], band)
                    c_, p_ = (X * P).real.sum(1), (C2 * P.abs() ** 2).sum(1)
                    cur_ll[sel] = c_.clamp_min(0) ** 2 / (2 * p_.clamp_min(1e-30)) if scaled else c_ - 0.5 * p_
                    if ori_prior is not None:
                        cur_ll[sel] = cur_ll[sel] + ori_prior(A[sel])
                    del P
                Xs = X if sh is None else (X[None] * Es[:, None]).reshape(S * len(sel), -1)
                _global_scan_kept(Xs, C2, Pk, P2k, hc, S, sel, scaled, None if lp_Ah is None else lp_Ah[o0:o1], topk,
                                  tops, (best_ll, best_h, best_s), tf32, o0)
                del X, Xs
            Pk = P2k = None
    gpu.finish_mps_batch(dev)
    if topk > 1:
        if sh is not None:
            return Ah[top_h], top_ll, cur_ll, t_in[:, None] + sh[top_s]
        return Ah[top_h], top_ll, cur_ll
    if sh is not None:
        return Ah[best_h], best_ll, cur_ll, t_in + sh[best_s]
    return Ah[best_h], best_ll, cur_ll


def global_search(clf, idx: torch.Tensor, A: torch.Tensor | None, t: torch.Tensor | None, refs,
                  half: torch.Tensor | None, res_a: float,
                  step_deg: float, sigma2: torch.Tensor | None = None, box: int | None = None, log=print,
                  topk: int = 1, shifts: torch.Tensor | None = None, scaled: bool = False, dev=None, particle_scales=None,
                  ops: torch.Tensor | None = None, ori_prior=None, tf32: bool = False, tilt_limit=0.0,
                  cache_free: bool | None = None, blocks: bool = True, cand16: int = 0, *, _grid_cache=None, _real_sgd=False):
    """Exhaustive orientation search (whole sphere x all in-plane angles, shift kept) of particles against the
    half-set references refs = [ref_half0, ref_half1], as two GEMMs per chunk of orientations:
    ll = Re<ctf conj(x) e_t, P> / sigma2 - 0.5 <ctf^2 / sigma2, |P|^2>. Returns (best A (n, 3, 3), best ll (n,),
    ll at the current pose (n,)); with topk > 1 the best topk orientations (n, topk, 3, 3) and their ll (n, topk).
    For an unplaced batch, pass A, t and half all as None and a single reference. This searches
    about the origin and returns None for the current-pose score.
    shifts: (S, 2) offsets (A) added to each particle's shift, searched with every orientation (projections computed
    once, one GEMM per offset): a fourth value, the best shifts (n, 2) - with topk > 1 the shift of each of the topk
    hypotheses (n, topk, 2).
    scaled: each hypothesis with its best contrast scale a >= 0 (a per-particle scale): max_a a c - a^2 p / 2 =
    c^2 / 2p for c = Re<ctf conj(x) e_t, P> / sigma2 > 0, p = <ctf^2 / sigma2, |P|^2>; without it a faint particle
    scores views with weak projections higher (the -p / 2 term), whatever its true view. dev: the GPU to work on (refs
    must be there; default clf.dev). particle_scales: fixed positive contrast per input row; scores become
    a * cross - a^2 * power / 2, including the current-pose score. Exclusive with scaled=True, which profiles a.
    None preserves the unit-scale objective. No refinement default is changed by this helper option.
    ops: the point group's operators (symmetry_ops) - only orientations of one asymmetric unit are searched
    (asymmetric_unit; pair with global_step(n_ops=len(ops)) for a finer step at the same cost).
    tf32: the cross terms on TF32 tensor cores (with kept projections, GLOBAL_KEEP_PROJ) - for a search whose candidates
    are scored again in float32 before anything is decided (the rescue's); its scores are not float32 scores, so never
    compare them with one (a +3 adoption threshold).
    tilt_limit: RELION's --limit_tilt as a number, or a viewlimit.ViewLimit (tilt_inside): the grid's orientations
    outside the band are left out before the scan, its directions refined while few are left (global_grid refine);
    the current-pose score is not masked. 0: the whole sphere.
    cache_free: how the chunks are sized - True from the free memory with PyTorch's cached blocks counted as free (no
    release: _free(release=False)), False after releasing them (_free's default). None (callers): True, and on running
    out of GPU memory the whole search again with False (from scratch: the results of the first attempt are dropped).
    Why: each release waits for the GPU and unmaps every cached block, which the next steps map again; InitialModel's
    projection-matching rounds call this ~290 times a run, and the releases took 7.7 s of a 103 s InitialModel (D2, 4,452 particles, RTX
    PRO 6000); without them the A5000 ran it in 103.0 / 102.9 s against 124.9 / 123.9 s (diagnostic runs, not the idle
    protocol). Cached blocks a large allocation cannot use (fragmentation, a backend without expandable segments) make
    the first attempt run out of memory, not the search fail. Inside on_devices' shares the cached blocks always count
    as free (_free), so there no second attempt is made.
    cand16: with kept projections on a CUDA GPU and topk 1, the scan in float16 on tensor cores keeps this many
    candidate orientations per particle (each at its best offset), then scores those candidates again in float32 at
    every offset and takes the best (_global_scan_kept); 0: the float32 scan. The poses are the float32 scan's unless
    a particle's float32 best is not among its cand16 best float16 scores (HeteroRefine without poses, 8,000
    particles x 69 offsets, 16 candidates: 0 poses and 0 offsets differ, scores within 1e-8; 4.0x faster)."""
    args_ = dict(locals())
    if cache_free is None:
        kw_ = dict(locals())
        del kw_["cache_free"], kw_["args_"]
        if _PARALLEL[0]:
            return global_search(**kw_, cache_free=True)
        try:
            return gpu.retry_on_oom(
                lambda: global_search(**kw_, cache_free=True), lambda: global_search(**kw_, cache_free=False),
                on_oom=lambda e: log("[3d] global search: out of GPU memory with the cached blocks counted as free; "
                                     "searching again after releasing them"), catch=_is_oom)
        except RuntimeError as e:
            if not gpu.is_mps_watchdog(e, dev or clf.dev):
                raise
        log("[3d] macOS stopped the GPU during the global search, retrying with smaller batches")
        return global_search(**kw_, cache_free=False)
    dev = dev or clf.dev
    if scaled and particle_scales is not None:
        raise ValueError("choose fixed particle_scales or scaled=True (profiled contrast), not both")
    box_a, b = clf.box_a, box or clf.bmax
    n = len(idx)
    unplaced = A is None
    if unplaced and (t is not None or half is not None or len(refs) != 1):
        raise ValueError("an unplaced batch needs one reference and no shifts or half assignments")
    scales = _search_particle_scales(particle_scales, n, dev)
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= box_a / res_a)
    at = band.flatten().nonzero()[:, 0]
    fyb, fxb = fy[at // len(fx)], fx[at % len(fx)]
    ph = TWO_PI / box_a
    isig = torch.ones(int(band.sum()), device=dev) if sigma2 is None else 1.0 / sigma2[torch.round(kr[band]).long()]
    isig = isig * half_plane_weight(fx, band)
    Ah = _search_grid(step_deg, ops, tilt_limit, dev)                                                  # (H, 3, 3)
    H = len(Ah)
    if not H:
        raise ValueError(f"global search: no orientation of the {step_deg:.1f} deg grid inside the view limit")
    lp_Ah = ori_prior(Ah) if ori_prior is not None else None
    shape = (n, topk) if topk > 1 else (n,)
    results = (torch.full(shape, -torch.inf, device=dev), torch.zeros(shape, dtype=torch.long, device=dev),
               torch.zeros(shape, dtype=torch.long, device=dev))
    S = 1 if shifts is None else len(shifts)
    if shifts is not None:
        sh = shifts.to(dev).float()
        Es = torch.exp(-1j * ph * (sh[:, 0, None] * fxb[None] + sh[:, 1, None] * fyb[None]))        # (S, F)
    cur_ll = None if unplaced else torch.zeros(n, device=dev)
    if not unplaced:
        A, t = A.to(dev), t.to(dev)
    Fb = len(at)
    free = ordered_batch_budget(dev)
    if free is None:
        free = _free(dev, release=not cache_free)
    npc = int(max(256, min(n, 0.1 * free / (Fb * 12 + b * (b // 2 + 1) * 40))))
    npc = max(64, npc // S) if S > 1 else npc       # each offset's spectra and scores
    # ... but never more than the offsets' stacked spectra and their real / imaginary copies fit in a quarter of the free
    # memory (16 B a point): the floor of 64 particles x 450 offsets of a 3.5 A band asked for 1.3 GB on an 11 GB card
    # (InitialModel band high, a 41 A shift range: EMPIAR-11673)
    npc = max(1, min(npc, int(0.25 * free / max(1, S * Fb * 16))))
    hc = int(max(256, min(H, 0.15 * free / (npc * S * 20 + Fb * 24))))   # orientations per chunk (scores + projections)
    # the grid's projections made once per half set and kept ([re; im] (2F, H) and |P|^2 (F, H): 12 bytes a point) when
    # they fit in a quarter of the free memory: the loop below otherwise projects the whole grid again for every chunk
    # of particles, and with S offsets a chunk holds only ~64 particles (GLOBAL_KEEP_PROJ)
    c16 = int(cand16) if (cand16 and topk == 1 and not tf32 and torch.device(dev).type == "cuda") else 0
    keep_proj = GLOBAL_KEEP_PROJ and H * Fb * (12 + 4 * bool(c16)) <= 0.25 * free     # (+ the float16 copy)
    if not keep_proj:
        c16 = 0
    if keep_proj:
        left = free - H * Fb * (12 + 4 * bool(c16))
        hc = int(min(H, GLOBAL_KEEP_HC))
        # per particle: the full half-plane grids while its spectra are made, its S offsets' [re, -im] rows and two
        # (S, hc) score arrays
        npc = int(max(16, min(n, 0.3 * left / (b * (b // 2 + 1) * 40 + S * Fb * 8 + S * hc * 4 * 3))))
        # (the same bound as above on what is left: the shifted spectra Xs and their [re, -im] copy, 16 B a point; the
        # floor of 16 particles x 437 offsets x 2,500 points was 280 MB on its own)
        npc = max(1, min(npc, int(0.25 * left / max(1, S * Fb * 16))))
    hc = gpu.limit_batch(dev, hc, Fb * 24)
    npc = gpu.limit_batch(dev, npc, b * (b // 2 + 1) * 40 + S * Fb * 8 + S * hc * 20)
    if not cache_free and gpu.is_mps(dev):          # the retry: fewer particles and orientations in each product
        npc, hc = max(1, min(n, npc) // 2), max(1, min(H, hc) // 2)
    proj_chunk = hc if gpu.is_mps(dev) else 8192
    # (GLOBAL_KEEP_BLOCKS) a grid whose projections do not fit in a quarter of the free memory: the path below as it is
    # (the same chunks of particles and of hc orientations, the same products and merges in the same order: the same
    # results, ties too), with each block of orientations' projections made once and kept - Re P, Im P and |P|^2, 12
    # bytes a point, hb a multiple of hc in a quarter of the free memory - instead of again for every chunk of ~64
    # particles. The late rescue's 12 A search of a 153k-particle D2 set (box 320, 24 GB card) spent most of its 298 s
    # projecting. Out of memory while the blocks are held: the search again without them (blocks=False).
    # With tf32 (the rescue's search, RESCUE_TF32) the blocks are scanned as the whole kept grid is
    # (_global_scan_kept: one [Re; Im] GEMM per hc orientations on TF32, the power term float32), so the search has the
    # same precision whether or not its grid fits: refine_C (153k beta-gal, D2, box 320) on a 24 GB RTX PRO 4000, the late
    # rescue's search 298 -> 135 s and 308 -> 146 s.
    hb, kept_blocks = H, False
    if not keep_proj and blocks and GLOBAL_KEEP_PROJ and GLOBAL_KEEP_BLOCKS and tf32:
        hck = gpu.limit_batch(dev, int(min(H, GLOBAL_KEEP_HC)), Fb * 24)
        if not cache_free and gpu.is_mps(dev):
            hck = max(1, min(H, hck) // 2)
        hbk = int(0.25 * free // (Fb * 12))
        hck = max(1, min(hck, hbk))          # (a quarter of the memory under one chunk: smaller chunks, the same scan)
        hbk = hbk // hck * hck
        if hck <= hbk < H:
            hb, hc, kept_blocks = hbk, hck, True
            left = free - hb * Fb * 12
            npc = int(max(16, min(n, 0.3 * left / (b * (b // 2 + 1) * 40 + S * Fb * 8 + S * hc * 4 * 3))))
            npc = gpu.limit_batch(dev, npc, b * (b // 2 + 1) * 40 + S * Fb * 8 + S * hc * 20)
            if not cache_free and gpu.is_mps(dev):
                npc = max(1, min(n, npc) // 2)
    if not kept_blocks and not keep_proj and blocks and GLOBAL_KEEP_PROJ and GLOBAL_KEEP_BLOCKS and H > hc:
        hb = int(0.25 * free // (Fb * 12)) // hc * hc
        hb = hb if hb >= hc else H
    blocked = hb < H
    if blocked and not unplaced:
        best_ll, best_h, best_s = results
        top_ll, top_h, top_s = results
        try:
            return (_global_scan_kept_blocks if kept_blocks else _global_scan_blocks)(
                clf, idx, A, t, refs, half, res_a, b, box_a, band, fy, fx, ph, isig, Ah, H, hb, hc, npc, proj_chunk, S,
                sh if shifts is not None else None, Es if shifts is not None else None, scales, scaled, ori_prior, lp_Ah,
                topk, dev, top_ll if topk > 1 else None, top_h if topk > 1 else None, top_s if topk > 1 else None,
                best_ll, best_h, best_s, cur_ll, t, tf32)
        except Exception as e:                      # noqa: BLE001 - out of memory only; the rest re-raised
            if not _is_oom(e):
                raise
        # (outside the handler: its traceback would hold the blocks' tensors through the search again; and this
        # attempt's grid, priors, shift phases, device copies and results let go before the search makes them anew)
        results = top_ll = top_h = top_s = best_ll = best_h = best_s = cur_ll = None
        Ah = lp_Ah = Es = sh = isig = band = kr = fy = fx = A = t = scales = None
        _GRID_KEPT.pop(str(dev), None)          # (the kept grid too: the search again makes its own)
        log(f"[3d] global search: out of GPU memory with the grid's projections kept in blocks of {hb}; searching "
            f"again without them")
        return global_search(**dict(args_, blocks=False))
    Pk = P2k = P16 = None
    same_ref = not unplaced and refs[0] is refs[1]
    for h in range(1 if unplaced else 2):
        sel_h = torch.arange(n, device=dev) if unplaced else torch.nonzero(half.to(dev) == h).squeeze(1)
        stream = False
        if keep_proj:
            if not len(sel_h):
                continue
            # Single-shift searches often have the largest orientation grids.
            # Stream those too, retaining only one packed row per particle.
            panels = (gpu.sm80_or_newer(dev) and not tf32 and not c16
                      and not torch.are_deterministic_algorithms_enabled())
            stream = panels and not same_ref and hc == 8192 and panelscan._stream_projections(len(sel_h), S, H, hc, npc)
            if stream:
                # Keep the GEMM dimensions and top-k merge order unchanged.
                panel_phases = Es if panelscan._defer_shifts(len(sel_h), S, npc) else None
                batches = []
            elif Pk is None:
                if panels and S > 1:
                    Pk = torch.empty((H, 2 * Fb), device=dev).T
                else:
                    Pk = torch.empty((2 * Fb, H), device=dev)
                P2k = torch.empty((Fb, H), device=dev)
                for c in range(0, H, proj_chunk):
                    tile = slice(c, c + proj_chunk)
                    if (panels and H >= 8192 and Pk.dtype == torch.float32 and
                            panelscan._direct_panel(refs[h], Ah[tile], band, S == 1, (Pk[:, tile], P2k[:, tile])) is not None):
                        continue
                    P = refs[h].project(Ah[tile], band)                                            # (Hc, F)
                    Pk[:Fb, tile], Pk[Fb:, tile] = P.real.T, P.imag.T
                    P2k[:, tile] = (P.real ** 2 + P.imag ** 2).T
                    del P
                if c16:                 # (cand16) the float16 copy for the candidates' scan, scaled into its range
                    sp16 = Pk.abs().amax().clamp_min(1e-30)
                    P16 = ((Pk / sp16).half(), sp16, c16)
        for p0 in range(0, len(sel_h), npc):
            sel = sel_h[p0:p0 + npc]
            j = idx[p0:p0 + npc] if unplaced else idx[sel.cpu()]
            x = clf._fetch_align(j, dev, b, **_kband(clf, box_a / res_a)).flatten(1).index_select(1, at)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a,
                         bfactor=has_bfactor(clf.ctf_p), at=at)
            if unplaced:
                X = (x.conj() * ctf) * isig
            else:
                tt = t[sel]
                e_t = torch.exp(-1j * ph * (fxb[None] * tt[:, 0, None] + fyb[None] * tt[:, 1, None]))
                X = (x.conj() * e_t * ctf) * isig
                del e_t
            C2 = (ctf * ctf) * isig
            if scales is not None:
                a = scales[sel, None]
                X, C2 = X * a, C2 * a.square()
            del x, ctf
            if not unplaced:
                P = refs[h].project(A[sel], band)
                c_, p_ = (X * P).real.sum(1), (C2 * P.abs() ** 2).sum(1)
                cur_ll[sel] = c_.clamp_min(0) ** 2 / (2 * p_.clamp_min(1e-30)) if scaled else c_ - 0.5 * p_
                if ori_prior is not None:
                    cur_ll[sel] = cur_ll[sel] + ori_prior(A[sel])
                del P
            if P16 is not None or (keep_proj and torch.are_deterministic_algorithms_enabled()):
                Xs = X if shifts is None else (X[None] * Es[:, None]).reshape(S * len(sel), -1)
                _global_scan_kept(Xs, C2, Pk, P2k, hc, S, sel, scaled, lp_Ah, topk,
                                  results if topk > 1 else None, results, tf32, 0, P16)
                continue
            if keep_proj and stream:
                rows = X if panel_phases is not None else panelscan._scan_rows(X, Es if shifts is not None else None)
                batches.append((rows, C2, sel))
                del rows, X, C2
                continue
            if keep_proj:
                panelscan._global_scan_kept(X, C2, Pk, P2k, hc, S, sel, scaled, lp_Ah,
                                              results, tf32, phases=Es if shifts is not None else None)
                del X
                continue
            Xs = X if shifts is None else (X[None] * Es[:, None]).reshape(S * len(sel), -1)
            Xr, Xi = Xs.real.contiguous(), Xs.imag.contiguous()
            del X, Xs
            current = tuple(tensor[sel] for tensor in results)
            for c in range(0, H, hc):
                gpu.finish_mps_batch(dev)
                P = refs[h].project(Ah[c:c + hc], band)
                power = _mm(C2, P.abs().square().T, False)
                cross = _mm(Xr, P.real.T.contiguous(), tf32) - _mm(Xi, P.imag.T.contiguous(), tf32)
                prior = None if lp_Ah is None else lp_Ah[c:c + hc]
                current = panelscan._reduce_tile(current, cross, power, S, scaled, prior, c)
                del P, cross, power
            for dst, value in zip(results, current):
                dst[sel] = value
            del Xr, Xi
        if keep_proj and stream:
            paired = False
            # global_grid is psi-major. An even number of in-plane angles
            # pairs column j with j + H/2 only before symmetry filtering.
            if (_real_sgd and unplaced and scaled and topk > 1 and S in (21, 25)
                    and ops is None and lp_Ah is None and not (_is_limit(tilt_limit) or tilt_limit)
                    and round(360 / step_deg) % 2 == 0 and H % 2 == 0
                    and type(refs[h]) is Volume and refs[h].cres is None
                    and not torch.is_autocast_enabled() and not torch.are_deterministic_algorithms_enabled()
                    and torch.get_float32_matmul_precision() == "highest"
                    and os.environ.get("CELERIS_HALF_TURN") in ("1", "rescore") and splat.enabled(Ah)):
                with gpu.optional_kernel("half-turn scan"):
                    trial = tuple(t.clone() for t in results)
                    panelscan._half_turn_scan(batches, refs[h], Ah, band, hc, S, trial, phases=panel_phases)
                    results = trial
                    paired = True
            if not paired:
                panelscan._scan_panels(batches, refs[h], Ah, band, hc, S, scaled, lp_Ah, results,
                                       phases=panel_phases)
            del batches
        elif keep_proj and not same_ref:
            Pk = P2k = P16 = None
    scores, orientations, offsets = results
    poses = Ah[orientations], scores, cur_ll
    if shifts is None:
        return poses
    delta = sh[offsets]
    if not unplaced:
        delta = (t[:, None] if topk > 1 else t) + delta
    return (*poses, delta)


def _shift_grid3(sh: torch.Tensor) -> float | None:
    """The step d when the offsets sh (S, 2) are the 3 x 3 grid {-d, 0, d}^2 in meshgrid "xy" order (x fastest, the
    order splat.score's shift index s = (ay + 1) 3 + ax + 1 uses), else None."""
    if sh.shape != (9, 2):
        return None
    d = float(sh[8, 0])
    if d <= 0:
        return None
    g = torch.tensor([-d, 0.0, d])
    ref = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
    return d if torch.allclose(sh.float().cpu(), ref, atol=1e-5 * max(1.0, d)) else None


def _pose_band(b: int, dev: torch.device | str, radius: float, sigma2: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """One row-major selection shared by pose shifts, noise weights, spectra and CTF."""
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= radius)
    bix = band.flatten().nonzero().squeeze(1)
    fxb, fyb = fx[bix % len(fx)], fy[bix // len(fx)]
    isig = torch.ones(len(bix), device=dev) if sigma2 is None else 1.0 / sigma2[kr.flatten()[bix].round().long()]
    return fy, fx, band, bix, fxb, fyb, isig * torch.where(fxb == 0, 0.5, 1.0)


def _pose_batch(dev: torch.device | str, n: int, per_row: float) -> int:
    free = _budget_for(dev, n * per_row / 0.15)
    return gpu.limit_batch(dev, int(max(1, min(n, 0.15 * free / per_row))), per_row)


def _score_poses_fused(clf, idx, A, t, refs, half, res_a, sigma2, b, sh, d3, dev, particle_scales, ori_prior, K):
    """score_poses for a 3 x 3 offset grid of step d3 by splat.score: every (particle, shift block) a row whose
    weighted spectrum q = conj(x) e_t CTF / sigma2 (x the particle's scale) is scored against its J / K rotations;
    K = 1: t (n, 2), one shift per particle."""
    box_a = clf.box_a
    n, J = A.shape[:2]
    Jk = J // K
    scales = _search_particle_scales(particle_scales, n, dev)
    fy, fx, band, bix, fxb, fyb, isig = _pose_band(b, dev, box_a / res_a, sigma2)
    ph = TWO_PI / box_a
    ex, ey = torch.exp(-1j * ph * d3 * fxb), torch.exp(-1j * ph * d3 * fyb)
    Fb = len(bix)
    sh = sh.to(dev).float()
    # per particle: its full half-plane grids while the band spectra are made, K rows of (q, c2), the scores
    npc = _pose_batch(dev, n, b * (b // 2 + 1) * 40 + K * Fb * 16 + J * 64)
    ll = torch.full((n, J), -float("inf"), device=dev)
    bs = torch.zeros((n, J), dtype=torch.long, device=dev)
    A, t = A.to(dev), t.to(dev)
    tb = t.reshape(n, K, Jk, 2)[:, :, 0] if t.dim() == 3 else t[:, None]                    # (n, K, 2)
    for h in (0, 1):
        sel_h = torch.nonzero(half.to(dev) == h).squeeze(1)
        for p0 in range(0, len(sel_h), npc):
            sel = sel_h[p0:p0 + npc]
            m = len(sel)
            j = idx[sel.cpu()]
            x = clf._fetch_align(j, dev, b, **_kband(clf, box_a / res_a)).flatten(1)[:, bix]               # (m, F)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a,
                         bfactor=has_bfactor(clf.ctf_p), at=bix)
            cis = ctf * isig
            c2 = ctf * cis
            if scales is not None:
                a = scales[sel, None]
                cis, c2 = cis * a, c2 * a.square()
            tt = tb[sel]                                                                         # (m, K, 2)
            e_t = torch.exp(-1j * ph * (fxb * tt[..., 0, None] + fyb * tt[..., 1, None]))       # (m, K, F)
            q = (x.conj()[:, None] * e_t * cis[:, None]).reshape(m * K, Fb)
            c2r = c2[:, None].expand(m, K, Fb).reshape(m * K, Fb)
            del x, ctf, e_t, cis
            rows = torch.arange(m * K, device=dev)
            cross, pw = refs[h].score_local(A[sel].reshape(m * K, Jk, 3, 3), band, rows, q, c2r, ex, ey)
            v = (cross - 0.5 * pw[..., None]).reshape(m, J, 9)
            if ori_prior is not None:
                v = v + ori_prior(A[sel])[..., None]
            ll[sel], bs[sel] = v.max(-1)
            del q, c2r, cross, pw, v
    return ll, (t if t.dim() == 3 else t[:, None, :]) + sh[bs]


def score_poses(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, refs, half: torch.Tensor, res_a: float,
                sigma2: torch.Tensor | None = None, box: int | None = None, shifts: torch.Tensor | None = None,
                dev=None, particle_scales=None, ori_prior=None, t_blocks: int = 0):
    """Log-likelihood of given candidate orientations per particle (same objective as global_search), each with the
    best of a grid of shift offsets. A: (n, J, 3, 3); t: (n, 2) shifts (A), or (n, J, 2) one per candidate; shifts: (S, 2)
    offsets (A) added to t (None: t only). Returns ll (n, J) and the best shift (n, J, 2) (A). dev: as global_search.
    particle_scales: fixed positive contrast per row (None: unit scale), as in global_search.
    t_blocks: with t (n, J, 2), the candidates come in this many consecutive blocks of one shift each (the rescue's
    polish: each hypothesis' shift x its local rotations) - lets the fused kernel score them (0: unknown).
    A 3 x 3 offset grid (with t (n, 2), or t in t_blocks blocks) is scored by splat.score as the local search is - each
    slice scored where it is sampled, never stored (SCORE_POSES_FUSED); the same scores up to float32 summation order."""
    dev = dev or clf.dev
    box_a, b = clf.box_a, box or clf.bmax
    n, J = A.shape[:2]
    d3 = _shift_grid3(shifts) if (SCORE_POSES_FUSED and shifts is not None) else None
    if d3 is not None and (t.dim() == 2 or (t_blocks > 0 and J % t_blocks == 0)) and refs[0].ft is not None \
            and refs[0].ft.dtype == torch.float32 and splat.enabled(refs[0].ft, score=True):
        try:
            return _score_poses_fused(clf, idx, A, t, refs, half, res_a, sigma2, b, shifts, d3, dev, particle_scales,
                                      ori_prior, t_blocks if t.dim() == 3 else 1)
        except Exception as e:     # noqa: BLE001 - the torch path from now on
            # out of memory (gpu.is_oom: the allocator's error or the RuntimeError a kernel's launcher raises) is
            # not a kernel failure: the caller takes less, with the same kernel (the torch path needs more)
            if gpu.is_oom(e):
                raise
            splat.disable(e)
            print(f"[3d] fused scoring kernel unavailable ({e}): torch path", flush=True)
    scales = _search_particle_scales(particle_scales, n, dev)
    fy, fx, band, bix, fxb, fyb, isig = _pose_band(b, dev, box_a / res_a, sigma2)
    ph = TWO_PI / box_a
    sh = torch.zeros(1, 2, device=dev) if shifts is None else shifts.to(dev).float()
    Es = torch.exp(-1j * ph * (sh[:, 0, None] * fxb + sh[:, 1, None] * fyb))
    Fb = len(bix)
    npc = _pose_batch(dev, n, J * Fb * 8 * 4 + len(sh) * Fb * 8 + b * (b // 2 + 1) * 40)
    ll = torch.full((n, J), -float("inf"), device=dev)
    bs = torch.zeros((n, J), dtype=torch.long, device=dev)
    A, t = A.to(dev), t.to(dev)
    for h in (0, 1):
        sel_h = torch.nonzero(half.to(dev) == h).squeeze(1)
        for p0 in range(0, len(sel_h), npc):
            sel = sel_h[p0:p0 + npc]
            j = idx[sel.cpu()]
            x = clf._fetch_align(j, dev, b, **_kband(clf, box_a / res_a)).flatten(1).index_select(1, bix)
            ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p), at=bix)
            tt = t[sel]
            P = refs[h].project(A[sel].reshape(-1, 3, 3), band).reshape(len(sel), J, -1)    # (m, J, F)
            if t.dim() == 3:        # a shift per candidate: on the projections (Re<conj x e_t, P> = Re<conj x, e_t P>)
                X = (x.conj() * ctf) * isig
                P = P * torch.exp(-1j * ph * (fxb[None, None] * tt[:, :, 0, None] + fyb[None, None] * tt[:, :, 1, None]))
            else:
                e_t = torch.exp(-1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
                X = (x.conj() * e_t * ctf) * isig                    # (m, F)
                del e_t
            C2 = (ctf * ctf) * isig
            if scales is not None:
                a = scales[sel, None]
                X, C2 = X * a, C2 * a.square()
            del x, ctf
            pw = 0.5 * torch.einsum("mf,mjf->mj", C2, P.real ** 2 + P.imag ** 2)
            # every shift offset at once: one batched GEMM (m, J, F) @ (m, F, S) (a loop of einsums over the offsets
            # was 2x slower)
            v = torch.matmul(P, (X[:, None, :] * Es[None]).transpose(1, 2)).real - pw[..., None]   # (m, J, S)
            if ori_prior is not None:
                v = v + ori_prior(A[sel].to(dev))[..., None]
            ll[sel], bs[sel] = v.max(-1)
            del P, X, C2, v
    return ll, (t if t.dim() == 3 else t[:, None, :]) + sh[bs]


def distinct_candidates(A: torch.Tensor, t: torch.Tensor, ops: torch.Tensor, k: int, min_deg: float,
                        min_shift: float, dev=None) -> torch.Tensor:
    """Greedy non-maximum suppression of per-particle candidate poses sorted best first: A (n, C, 3, 3), t (n, C, 2).
    A candidate is dropped when an already kept one is within min_deg (any symmetry-equivalent orientation) AND within
    min_shift A. Returns indices (n, k) into C of the kept ones (best first; padded with the best when fewer)."""
    n, C = A.shape[:2]
    if dev is not None:                            # (each block moved to dev: not every particle's candidates at once)
        return torch.cat([distinct_candidates(A[i:i + 2048].to(dev), t[i:i + 2048].to(dev), ops, k, min_deg, min_shift)
                          for i in range(0, n, 2048)])
    dev = A.device
    if n > 2048:                                   # (n, C, C) closeness for every particle at once does not fit
        return torch.cat([distinct_candidates(A[i:i + 2048], t[i:i + 2048], ops, k, min_deg, min_shift)
                          for i in range(0, n, 2048)])
    # cos-like closeness: trace(A_i^T A_j S) = sum(A_i * (A_j S)) for every operator S (A S is the same pose of a
    # symmetric map), max over S
    tr = torch.full((n, C, C), -3.0, device=dev)
    for S in ops.to(dev).float():
        tr = torch.maximum(tr, torch.einsum("nixy,njxy->nij", A, A @ S))
    close = (tr >= 1 + 2 * math.cos(math.radians(min_deg))) & (torch.cdist(t, t) <= min_shift)
    return _greedy_distinct(close, k)


def _greedy_distinct(close: torch.Tensor, k: int) -> torch.Tensor:
    """Choose the first surviving candidate, then suppress its later neighbours."""
    n, count = close.shape[:2]
    if not k:
        return torch.empty((n, 0), device=close.device, dtype=torch.long)
    live = torch.ones((n, count), dtype=torch.int8, device=close.device)
    rank = torch.arange(count, device=close.device)
    out = []
    for i in range(k):
        # First 1 in score order, or 0 (pad with the best) for an exhausted row.
        j = live.argmax(1, keepdim=True)
        out.append(j)
        if i + 1 < k:
            # Read close[later, chosen] exactly as the forward scan did.
            # Threshold rounding can make the two directions differ.
            clashes = close.gather(2, j[:, :, None].expand(-1, count, 1)).squeeze(-1)
            live.masked_fill_(clashes | (rank <= j), 0)
    return torch.cat(out, dim=1)


def global_step(res_a: float, diameter_a: float, max_hyp: float = 2.0e5, n_ops: int = 1) -> float:
    """Angular step of a global search: the resolution-limited step res/diameter, but coarse enough that the whole
    sphere x all in-plane angles (8 pi^2 / step^3 orientations, step in radians) stays below max_hyp. A global search only has to
    find the right basin (local refinement follows); without the cap a 300 A particle at 12 A needs 1.2M
    orientations per particle (one of our data sets at 4 A ran > 40 min). n_ops: the point group's order when the search covers only
    one asymmetric unit (global_search ops=): the same number of hypotheses buys an n_ops^(1/3) finer step."""
    return max(2.0, math.degrees(res_a / diameter_a),
               math.degrees((8 * math.pi ** 2 / (max_hyp * max(1, n_ops))) ** (1 / 3)))


def asymmetric_unit(Ah: torch.Tensor, ops: torch.Tensor | None, margin_deg: float = 0.0) -> torch.Tensor:
    """The orientations of a grid Ah (H, 3, 3) inside one fundamental domain of the point group (A ~ A g for g in
    ops: the same projection of a symmetric map): A is kept when g = 1 maximises trace(A g M) over the group for a
    fixed generic rotation M (every orbit {A g} has exactly one such member), so a near-uniform grid of SO(3) becomes
    a near-uniform grid of SO(3) / G with 1 / |G| of its points. margin_deg: also the points within about this angle
    outside the domain (a seam between the domain and a mate's leaves no hole wider than the grid's own; T at 9 deg:
    largest gap 8.6 deg without, 6.8 with a quarter step - the full grid 7.0 - for 6-20 % more points). ops None or
    C1: Ah unchanged."""
    if ops is None or len(ops) < 2:
        return Ah
    M = euler_to_matrix(torch.tensor([17.3]), torch.tensor([41.9]), torch.tensor([73.1]))[0].to(Ah)
    gM = ops.to(Ah) @ M                                                           # (S, 3, 3)
    # trace(A g M) = 1 + 2 cos(angle(A g M)): a turn of A by a moves it by at most 2 sin(angle) a <= 2 a
    eps = 2 * math.radians(margin_deg)
    keep = torch.zeros(len(Ah), dtype=torch.bool, device=Ah.device)
    for c in range(0, len(Ah), 200000):
        tr = torch.einsum("hij,gji->hg", Ah[c:c + 200000], gM)
        keep[c:c + 200000] = tr[:, 0] >= tr.amax(1) - eps                          # ops[0] is the identity
    return Ah[keep]


# --------------------------------------------------------------------------- view-direction limits (limit_tilt)
TILT_EDGE_DEG = 0.05        # a pose moved into the band lands this far inside its edge (float32 matrices)


def _is_limit(x) -> bool:
    return hasattr(x, "allowed")                 # a viewlimit.ViewLimit (a number: limit_tilt_deg)


def tilt_limit_check(limit_deg: float, *op_sets) -> float:
    """limit_deg (RELION's --limit_tilt) validated: 0 < |X| < 90, else ValueError; 0: off. Returns it as a float. Any
    point group is accepted (op_sets kept for older callers): a pose counts as inside when any of its symmetry copies
    is (viewlimit.py) - for Cn / Dn and this symmetric band that is the band itself; under T / O / I a wide band may
    exclude nothing (refine_particles says so)."""
    x = float(limit_deg or 0.0)
    if x == 0.0:
        return 0.0
    from .viewlimit import edges
    edges(x)
    return x


def tilt_inside(A: torch.Tensor, limit) -> torch.Tensor:
    """(...) bool: poses A (..., 3, 3) whose viewing direction lies in the band (cos tilt = A[2, 2], RELION's second
    Euler angle). limit: a number X (RELION's --limit_tilt: X > 0 keeps tilt in [X, 180 - X], X < 0 keeps tilt <= |X|
    or >= 180 - |X|; the pose as stored) or a viewlimit.ViewLimit (its own edges, any symmetry copy counting); 0: all."""
    if _is_limit(limit):
        return limit.allowed(A)
    c = A[..., 2, 2].abs()
    if limit > 0:
        return c <= math.cos(math.radians(limit)) + 1e-5
    if limit < 0:
        return c >= math.cos(math.radians(-limit)) - 1e-5
    return torch.ones_like(c, dtype=torch.bool)


def tilt_share(limit) -> float:
    """The share of the sphere of view directions the band keeps (cos X for X > 0, 1 - cos |X| for X < 0; a ViewLimit:
    its edges', each pose as stored)."""
    if _is_limit(limit):
        return limit.share_c1()
    if not limit:
        return 1.0
    c = math.cos(math.radians(abs(limit)))
    return c if limit > 0 else 1.0 - c


def snap_tilt(A: torch.Tensor, limit) -> tuple[torch.Tensor, torch.Tensor]:
    """Poses A (..., 3, 3) outside the band moved to its nearest edge (TILT_EDGE_DEG inside), rot and psi kept: the
    smallest turn that brings the viewing direction into the band (a ViewLimit: in the symmetry copy nearest it).
    Returns (A', moved (...) bool)."""
    if _is_limit(limit):
        A2, moved = limit.snap(A)
        return A2, moved.to(A.device)
    out = tilt_inside(A, limit)
    out = ~out
    if not limit or not bool(out.any()):
        return A, out
    sh = A.shape
    Af = A.reshape(-1, 3, 3)
    w = torch.nonzero(out.reshape(-1)).squeeze(1)
    rot, tilt, psi = matrix_to_euler(Af[w])
    # (the margin never crosses 90: a side band narrower than twice it puts the pose at 90, inside)
    x = min(abs(limit) + TILT_EDGE_DEG, 90.0) if limit > 0 else max(abs(limit) - TILT_EDGE_DEG, 0.0)
    upper = tilt > 90.0
    tilt_new = torch.where(upper, torch.full_like(tilt, 180.0 - x), torch.full_like(tilt, x))
    Af = Af.clone()
    Af[w] = euler_to_matrix(rot, tilt_new, psi).to(Af)
    return Af.reshape(sh), out


class TiltLimitPrior:
    """limit_tilt as a pose prior for score_poses (ori_prior=): 0 inside the band, -inf outside, plus an optional base
    prior (anti_trap's OrientationPrior). limit: a number or a viewlimit.ViewLimit. The global search drops the grid's
    rows outside instead (global_search tilt_limit), and the local search masks its hypotheses."""

    def __init__(self, limit, base=None):
        self.limit = limit if _is_limit(limit) else float(limit)
        self.base = base

    def to(self, dev):
        if self.base is not None:
            self.base = self.base.to(dev)
        return self

    def __call__(self, A_c: torch.Tensor) -> torch.Tensor:
        lp = torch.zeros(A_c.shape[:-2], device=A_c.device).masked_fill(~tilt_inside(A_c, self.limit), -float("inf"))
        if self.base is not None:
            lp = lp + self.base(A_c).to(lp.device)
        return lp


def _mask_keep(ll: torch.Tensor, ex: torch.Tensor) -> torch.Tensor:
    """ll (nb, M, J, Sh) with the hypotheses ex (broadcast to it) at -inf - except where that leaves a particle and model
    with no finite hypothesis while it had one (the view limit meeting another exclusion: helical priors, a max_angle
    cone): such a row keeps its scores, so its best pose is a scored one, not index 0 of an all -inf row."""
    out = ll.masked_fill(ex, -float("inf"))
    dead = ~torch.isfinite(out).flatten(2).any(-1) & torch.isfinite(ll).flatten(2).any(-1)        # (nb, M)
    return torch.where(dead[:, :, None, None], ll, out)          # (no host sync: the batch loop's rule)


def _view_weights(A: torch.Tensor, cap: float) -> torch.Tensor:
    """Rebalance preferred orientation: particles in over-populated viewing directions (~10 deg bins) are
    down-weighted so no bin counts more than cap x the median occupied bin (AbinitioParams.rebalance); tests/test_rebalance.py
    test_view_weights_cap."""
    rot, tilt = sphere_directions(10.0)
    th, ph = torch.deg2rad(tilt), torch.deg2rad(rot)
    bins = torch.stack([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()], -1).to(A.device)
    k = (A[:, 2, :] @ bins.T).argmax(1)                                # viewing direction = third row
    cnt = torch.bincount(k, minlength=len(bins)).float()
    lim = cap * cnt[cnt > 0].median()
    return (lim / cnt[k]).clamp(max=1.0)


def _view_gamma_weights(A: torch.Tensor, gamma: float, sym: str = "C1") -> torch.Tensor:
    """EXPERIMENTAL (Refine3D rebalance): rebalance.orientation_weights of the poses A, (median density / density) **
    gamma, mean 1. Measured worse than none (docs/preferred-orientation.md)."""
    from .rebalance import orientation_weights
    rot, tilt, _ = matrix_to_euler(A.cpu())
    w = orientation_weights(rot.numpy(), tilt.numpy(), sym=sym, gamma=float(gamma), smooth_deg=10.0)
    return torch.as_tensor(w, device=A.device, dtype=torch.float32)


def view_coverage(A: torch.Tensor, sym: str = "C1") -> dict:
    """How the viewing directions spread over the sphere, in ~10 deg bins: the fraction of bins with a real share of
    the particles and the share of particles in the busiest 10 % of bins. Every particle counts at all its
    symmetry-equivalent directions, so the histogram covers the whole sphere for any group (folding each to its
    nearest copy put C8's uniform views at 0 % occupied and a top + side band at 100 %). A map from a narrow range of
    views is smeared along the missing directions, whatever its FSC says."""
    ops = symmetry_ops(sym).to(A.device).float()
    rot, tilt = sphere_directions(10.0)
    th, ph = torch.deg2rad(tilt), torch.deg2rad(rot)
    bins = torch.stack([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()], -1).to(A.device)
    d = A[:, 2, :].float()                                    # viewing direction in the map frame
    cnt = torch.zeros(len(bins), device=A.device)
    for S in ops:                                             # the direction of A @ S is d @ S
        for i in range(0, len(d), 65536):
            cnt += torch.bincount(((d[i:i + 65536] @ S) @ bins.T).argmax(1), minlength=len(bins)).float()
    # a direction counts if it holds at least a quarter of what a uniform spread would give (with 10^5+ particles a
    # few strays land everywhere)
    expect = cnt.sum() / len(bins)
    occ = float((cnt >= 0.25 * expect).float().mean())
    top = torch.sort(cnt, descending=True).values
    share = float(top[:max(1, len(bins) // 10)].sum() / cnt.sum().clamp_min(1))
    return dict(occupied=round(occ, 3), top10_share=round(share, 3))


def solvent_mask(vmap: torch.Tensor, apix: float, lowpass_a: float = 15.0, dilate_a: float = 4.0,
                 soft_a: float = 6.0) -> torch.Tensor:
    """Automatic soft solvent mask: map low-passed to lowpass_a, thresholded at 15% of its maximum,
    dilated by dilate_a and given a cosine edge of soft_a (both in A)."""
    b = vmap.shape[0]
    dev = vmap.device
    kk = kgrid3(b, dev, half=False)
    lp = torch.fft.ifftn(torch.fft.fftn(vmap) * torch.exp(-0.5 * (kk / (b * apix / lowpass_a)) ** 2)).real
    m = (lp > 0.15 * lp.max()).float()[None, None]
    for _ in range(int(round(dilate_a / apix))):                       # grow by one voxel per step
        m = F.max_pool3d(m, 3, 1, 1)
    out, shell = m.clone(), m
    n_s = max(1, int(round(soft_a / apix)))
    for i in range(n_s):
        shell = F.max_pool3d(shell, 3, 1, 1)
        out = torch.maximum(out, shell * (0.5 + 0.5 * math.cos(math.pi * (i + 1) / (n_s + 1))))
    return out[0, 0]


def rescue_cut(score: torch.Tensor, dgrp: torch.Tensor, frac: float) -> tuple:
    """The rescue's choice of the worst-fitting particles: (each defocus group's median fit, the frac quantile of the
    fits relative to their group's median); a particle is searched again when score / median[its group] <= the cut.
    Both from every particle (both half sets: a pooled particle statistic, the rescue fraction - a common search
    setting); each particle's own score decides. (Its own function: tests/test_fscadd_isolation.py
    replays it as a permitted channel.)"""
    med = torch.ones(int(dgrp.max()) + 1, dtype=score.dtype, device=score.device)
    for g_ in range(len(med)):
        sg_ = dgrp == g_
        if sg_.any():
            med[g_] = score[sg_].median().clamp_min(1e-6)
    return med, torch.quantile(score / med[dgrp], frac)


def pooled_residual_spectrum(res_pow: torch.Tensor, res_cnt: torch.Tensor, sigma2: torch.Tensor) -> torch.Tensor:
    """noise_model "residual": the noise spectrum for the next search, every particle's residual power per shell
    (res_pow / res_cnt, both half sets: a pooled particle statistic, a common search setting);
    shells without residuals keep sigma2. (Its own function: tests/test_fscadd_isolation.py replays it as a
    permitted channel.)"""
    return torch.where(res_cnt > 0, res_pow / res_cnt.clamp_min(1), sigma2)


def noise_spectrum(clf, idx: torch.Tensor, half: torch.Tensor | None = None, box: int | None = None, n_per_half: int = 2000,
                   trim: float = 0.05, min_pixels: int = 12, floor: float = 1e-3, skip: torch.Tensor | None = None,
                   log=print):
    """(skip: rows left out - refine_particles' held-out particles.) A noise power per shell (index = round(|k|), cycles / box, as the residual spectrum refine_particles fits; the
    shell value is the mean |x|^2 per Fourier pixel), measured on the images before any search or reference.

    Deterministic sample: in each half set the particles sorted by defocus, n_per_half of them evenly spaced (no random
    numbers, and it spans the defocus range, hence the micrographs). Power is read from the background: the real-space
    image outside the particle radius, normalised by the mean square of that window, then multiplied by the mean square
    of the window alignment reads the images through (_fetch_align), so it is in the units of the images the likelihood
    scores. Images loaded with the particle mask (image_mask_a 0) or a particle filling the box (background < 5 %) have
    no background: the whole image's power instead, which includes the signal at low frequency (source "image").
    A signal far above a real particle's leaks into the background by its CTF delocalisation (tests/test_noise_start.py).
    Robust: per shell a mean over particles without the top and bottom `trim` (outliers: carbon, ice, an edge of a
    neighbour). Shells with under min_pixels Fourier pixels take the nearest outer good shell's value; nothing goes under
    floor x the median, so an empty shell cannot blow up its weight.

    Pooling the halves: the spectrum is the mean of each half's own. It cannot carry one half's map to the other: it
    is one phase-free real number per shell, read outside the particle and without any reference; the halves' spectra
    are in info for checking. (The residual spectrum later iterations use is pooled too.)
    Returns (sigma2 (shells), info: source, particles, per-half spectra, largest ratio between the halves)."""
    dev = clf.dev
    box_a, b = clf.box_a, box or clf.bmax
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    sh = torch.round(kr).long().reshape(-1)
    ns = int(kr.max()) + 2
    idx = torch.as_tensor(idx).long()
    half = torch.zeros(len(idx), dtype=torch.long) if half is None else torch.as_tensor(half).long().cpu()
    dfz = clf.ctf_p[idx, :2].mean(1).cpu().float()
    r_px = clf.radius_a / (box_a / b)
    # the images hold the loader's window already: the background cut is applied on top, the mean squares count both
    im_ = clf.p.image_mask_a
    w_load = (soft_circle(b, 0.85 * b / 2, 0.15 * b / 2, dev) if im_ < 0 else
              soft_circle(b, im_ / 2 / (box_a / b), 0.05 * b, dev) if im_ > 0 else torch.ones(b, b, device=dev))
    cut = 1 - soft_circle(b, r_px, 0.05 * b, dev)
    w_al = soft_circle(b, 1.5 * r_px, 0.05 * b, dev) * w_load
    bg_share = float(((cut * w_load) ** 2).mean())
    source = "background" if clf.p.image_mask_a and bg_share >= 0.05 else "image"
    gain = float((w_al * w_al).mean()) / bg_share if source == "background" else 1.0
    pix = torch.bincount(sh, minlength=ns)
    spectra, used = [], 0
    for h in sorted(set(half.tolist())):
        k_ = torch.nonzero((half == h) & (torch.zeros_like(half, dtype=torch.bool) if skip is None
                                          else torch.as_tensor(skip).bool().to(half.device)).logical_not()).squeeze(1)
        k_ = k_[torch.argsort(dfz[k_], stable=True)]
        k_ = k_[torch.as_tensor(np.linspace(0, len(k_) - 1, min(n_per_half, len(k_))).round().astype(np.int64))]
        used += len(k_)
        pw = []
        for i in range(0, len(k_), 256):
            j = idx[k_[i:i + 256]]
            if source == "background":
                x = torch.fft.rfft2(torch.fft.irfft2(clf._fetch(j, dev, b), s=(b, b), norm="forward") * cut, norm="forward")
            else:
                x = clf._fetch_align(j, dev, b)
            pw.append((torch.zeros(len(j), ns, device=dev).index_add_(1, sh, (x.abs() ** 2).flatten(1))
                       / pix.clamp_min(1)).cpu())
        pw = torch.sort(torch.cat(pw).double(), dim=0).values
        c_ = int(math.floor(trim * len(pw)))
        spectra.append(pw[c_:len(pw) - c_].mean(0) * gain)
    s2 = torch.stack(spectra).mean(0)
    good = (pix.cpu() >= min_pixels) & (s2 > 0)
    if not good.any():
        raise ValueError("noise_spectrum: no shell with power: the images are empty")
    g_ = good.clone()
    g_[b // 2 + 1:] = False                     # the corners beyond Nyquist may be empty (a band-limited stack)
    fl = floor * float(s2[g_ if g_.any() else good].median())
    val = s2[good][-1]
    for k in range(ns - 1, -1, -1):
        if good[k]:
            val = s2[k]
        else:
            s2[k] = val
    s2 = s2.clamp_min(fl)
    ratio = 1.0
    if len(spectra) == 2:
        g_ = good & (spectra[0] > 0) & (spectra[1] > 0)
        ratio = float(torch.exp((spectra[0][g_] / spectra[1][g_]).log().abs().max()))
    info = dict(source=source, particles=used, background_share=round(bg_share, 3), halves_max_ratio=round(ratio, 3),
                sigma2=[float(f"{float(v):.4g}") for v in s2],
                halves=[[float(f"{float(v):.4g}") for v in sp] for sp in spectra])
    at = [max(2, int(round(b / 2 * f))) for f in (0.1, 0.25, 0.5, 0.75, 1.0)]
    log(f"[3d] starting noise spectrum from the {source} of {used:,} images (a deterministic sample by defocus; the "
        f"background window keeps {bg_share * 100:.0f} % of the image): sigma2 at "
        + ", ".join(f"{box_a / k:.1f} A {float(s2[k]):.3g}" for k in at)
        + f"; the halves' spectra differ by at most x {ratio:.2f}")
    return s2.float().to(dev), info


def particle_sgd(clf, idx: torch.Tensor, t: torch.Tensor, init: Volume, sym: str = "C1", n_iter: int = 30,
                 res_start: float = 30.0, res_end: float = 12.0, batch: int = 2000, eta: float = 0.5, seed: int = 0,
                 topk: int = 1, positive: float = 0.5, log=print):
    """positive: the share of the first rounds whose batch map is clamped to >= 0 (AbinitioParams.sgd_positive).
    Minibatch projection matching on the particles: each round, a random batch of particles is searched over all
    orientations against the current map, the map is moved part of the way (eta) towards the batch's reconstruction
    (exponential averaging, V = (1 - eta) V + eta V_batch: the averaging step of online / stepwise EM, Cappé and
    Moulines 2009, applied to reconstructed maps),
    and the resolution goes from res_start to res_end. Thousands of particles constrain the structure far more than a few class averages, and batch noise lets it leave a wrong
    start. Runs on a small box (Nyquist ~ res_end / 2). Returns (Volume, orientations of all particles (n, 3, 3))."""
    dev = clf.dev
    box_a, diam = clf.box_a, clf.p.diameter_a
    bs = min(clf.bmax, int(math.ceil(2 * box_a / (res_end / 1.2) / 2)) * 2)
    n = len(idx)
    ops = symmetry_ops(sym).to(dev)
    mask = sphere_mask(bs, diam / 2 / (box_a / bs), 2.0, dev)
    V = Volume(bs, dev)
    V.set_real(_start_at(init, bs, dev))
    lowpass(V, res_start, box_a)
    fy, fx = freqs(bs, dev)
    ph = TWO_PI / box_a
    g = torch.Generator().manual_seed(seed + 11)
    t = t.to(dev).float()
    zeros = torch.zeros(n, dtype=torch.long)
    kr_i = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().reshape(-1)
    nsh = int(kr_i.max()) + 2
    sh_i, cnt_i = kr_i, torch.bincount(kr_i, minlength=nsh).float().clamp_min(1)
    sigma2 = None
    t0 = time.time()
    for it in range(n_iter):
        f = it / max(n_iter - 1, 1)
        res = res_start * (res_end / res_start) ** f
        step = global_step(res, diam)
        sel = torch.randperm(n, generator=g)[:batch]
        j = idx[sel]
        if topk > 1:
            # soft poses: the batch's own power spectrum as the noise model (at low SNR a particle is mostly noise),
            # each particle inserted at its topk orientations weighted by their posterior probability
            if sigma2 is None:
                xs_ = clf._fetch(j[:1024], dev, bs)
                sigma2 = gpu.weighted_bins(sh_i, weights=(xs_.abs() ** 2).mean(0).reshape(-1), minlength=nsh)
                sigma2 = (sigma2 / cnt_i).clamp_min(1e-12)
                del xs_
            Ab, llb, _ = global_search(clf, j, torch.eye(3).expand(len(j), 3, 3), t[sel.to(dev)], [V, V],
                                       zeros[:len(j)], res, step, sigma2=sigma2, box=bs, topk=topk)
            wb = torch.softmax(llb, 1)                                                  # (nb, topk)
        else:
            Ab, _, _ = global_search(clf, j, torch.eye(3).expand(len(j), 3, 3), t[sel.to(dev)], [V, V],
                                     zeros[:len(j)], res, step, box=bs)
            Ab, wb = Ab[:, None], torch.ones(len(j), 1, device=dev)
        Vb = Volume(bs, dev)
        for i in range(0, len(j), 1024):
            jj = j[i:i + 1024]
            x = clf._fetch(jj, dev, bs)
            ctf = ctf_2d(_batch_ctf(clf, jj, dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))
            tt = t[sel[i:i + 1024].to(dev)]
            xs = x * torch.exp(1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
            for q in range(Ab.shape[1]):
                wq = wb[i:i + 1024, q, None, None]
                Vb.insert(xs * ctf * wq, ctf * ctf * wq, Ab[i:i + 1024, q], kmax=min(bs / 2 - 1, box_a / res + 2), ops=ops)
        _regularise_solve(Vb, 0.05)
        Vb.free_acc()
        lowpass(Vb, res, box_a)
        _real_space_constraints(Vb, mask, positive=f < positive, center=True)
        V.ft = (1 - eta) * V.ft + eta * Vb.ft
        lowpass(V, res, box_a) if it == 0 else None
        _live("sgd", it + 1, n_iter, [V], [res], box_a / bs, poses=Ab[:, 0])
    # every particle's orientation in the final map
    A, _, _ = global_search(clf, idx, torch.eye(3).expand(n, 3, 3), t, [V, V], zeros, res_end,
                            global_step(res_end, diam), box=bs)
    log(f"[3d] particle projection matching: {n_iter} rounds of {min(batch, n)} particles, {res_start:.0f} -> {res_end:.0f} A "
        f"({since(t0):.1f}s)")
    return V, A


START_TIE = 0.02    # judge_starts: cross-validated fits closer than this (relative) are a tie, broken by the 2D classes


def judge_starts(clf, idx: torch.Tensor, vols, A: torch.Tensor, t: torch.Tensor, sym: str, rs, prm, b: int, hf,
                 seed: int = 0, n_sub: int = 5000, class_score=None, log=print):
    """The class route's map (vols, its poses A and shifts t) against a map from a random start and the particles alone
    (sgd3d: the same projection matching as InitialModel start "particles", then every particle placed in it). Each gets the short
    refinement the class-stage candidates get (global search + 2 local iterations on up to n_sub particles, the same
    ones, their own half split) and the one whose particles fit the half map they were not in better (cross_fit over
    one band for both) is kept; fits within START_TIE of each other are a tie, and then the map whose projections match
    the 2D classes better (class_score(map, apix): mapcheck's angular cc) is kept. EMPIAR panel (W2): 10028 fits 0.323 /
    0.353 and 0.323 / 0.357 (the particle route right both times), 10216 (near-spherical, O) 0.2946 / 0.2988 and
    0.3005 / 0.2997 - the second chose the wrong class-route map; the final maps' angular cc there 0.58 wrong / 0.72
    right. Returns (vols, A, t, record) - the chosen route's, record = fits, chosen, seconds.
    The 2D class averages can agree with a wrong map (few views, a near-spherical particle, junk classes): the
    particles are the independent judge."""
    from . import sgd3d
    t0 = time.perf_counter()
    log("[3d] start check: a second map from a random start and the particles alone (InitialModel start "
        "\"particles\"), judged against the class route's by the particles")
    Vp = sgd3d._symmetric_start(clf, idx, sym, rs, seed + 7, log=log)
    Ap, tp, _ = sgd3d._place(clf, idx, Vp, rs, log=log)
    cand = [("classes", vols, A, t), ("particles", [Vp], Ap.to(A.device), tp.to(t.device).to(t.dtype))]
    sub = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed))[:n_sub]
    outs = []
    for name, v_, A_, t_ in cand:
        o = refine_particles(clf, idx[sub], A_[sub.to(A_.device)], t_[sub.to(t_.device)], v_, sym=sym, n_iter=3,
                             res_start=prm.res_start, n_local=prm.n_local, box=b, half=hf(idx[sub]),
                             global_res=max(prm.global_res, 15.0), global_at=(1,), log=lambda *a: None)
        outs.append((o[1], o[2], o[6][0], o[5][0]))
    r_cmp = max(12.0, max(o[3] for o in outs))
    fits = [float(cross_fit(clf, idx[sub], o[0], o[1], o[2], r_cmp, b, seed=seed, half=hf(idx[sub])).mean())
            for o in outs]
    agree = None
    mv = [sum(h.real().float() for h in o[2]) / len(o[2]) for o in outs]
    try:                    # do the two routes give one structure? (either hand: ab initio cannot tell)
        from .voltools import align_maps
        al = align_maps(mv[1], mv[0], clf.box_a / b, check_hand=True, res_a=max(r_cmp, 15.0), log=lambda *a: None)
        agree = round(float(al["score"]), 4)
    except Exception as e:                       # noqa: BLE001 - a diagnostic never fails the run
        log(f"[3d] start check: the two maps were not compared ({type(e).__name__}: {e})")
    pick = int(np.argmax(fits))
    by, ccs = "particles' fit", None
    if class_score is not None and abs(fits[1] - fits[0]) < START_TIE * max(abs(fits[0]), abs(fits[1]), 1e-9):
        try:
            ccs = [float(class_score(m, clf.box_a / b)) for m in mv]
            pick, by = int(np.argmax(ccs)), "2D classes (the fits tie)"
        except Exception as e:                   # noqa: BLE001
            log(f"[3d] start check: the 2D classes were not compared ({type(e).__name__}: {e})")
    del outs
    rec = dict(fit_classes=round(fits[0], 5), fit_particles=round(fits[1], 5), band_a=round(r_cmp, 1),
               chosen=cand[pick][0], chosen_by=by, particles=int(len(sub)), seconds=round(time.perf_counter() - t0, 1),
               map_agreement=agree, **({"class_cc_classes": round(ccs[0], 4), "class_cc_particles": round(ccs[1], 4)}
                                       if ccs else {}))
    if sgd3d._best_of_starts.last:              # the random starts asked for / run for the particle route's map
        rec["starts"] = sgd3d._best_of_starts.last
    log(f"[3d] start check: cross-validated fit at {r_cmp:.1f} A of {len(sub):,} particles - class route "
        f"{fits[0]:.4f}, random start {fits[1]:.4f}"
        + (f"; 2D classes' angular cc {ccs[0]:.3f} / {ccs[1]:.3f}" if ccs else "")
        + f": the {cand[pick][0]} route's map is kept (by the {by}); the two maps agree to "
        f"{agree} (aligned, either hand) ({rec['seconds']:.0f}s)")
    return cand[pick][1], cand[pick][2], cand[pick][3], rec


def cross_fit(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, halves, res_a: float, box: int,
              n_max: int = 8000, seed: int = 0, half=None) -> torch.Tensor:
    """Normalised correlation (per particle, a fixed random subset of n_max) of particles with the projection of the half map they did NOT go into (the
    half split of refine_particles), at their poses A, t, over frequencies up to res_a. Comparable between maps
    only at the same res_a: a correlation over a lower band is higher for any map, and a particle compared with
    a map it helped build agrees with it whatever the map is."""
    dev, box_a, b = clf.dev, clf.box_a, box
    n = len(idx)
    half = (torch.randperm(n, generator=torch.Generator().manual_seed(1)) % 2 if half is None else  # (the split the
            torch.as_tensor(half).long()).to(dev)                                                    # maps were made in)
    sub = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 5))[:n_max].to(dev)
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= box_a / res_a)
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    ph = TWO_PI / box_a
    hpw = half_plane_weight(fx, band)
    A, t = A.to(dev).float(), t.to(dev).float()
    out = torch.empty(len(sub), device=dev)
    for i in range(0, len(sub), 1024):
        s = sub[i:i + 1024]
        j = idx[s.cpu()]
        x = clf._fetch_align(j, dev, b, **_kband(clf, box_a / res_a))[:, band]
        ctf = ctf_2d(_batch_ctf(clf, j, dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p))[:, band]
        e_t = torch.exp(-1j * ph * (fxb * t[s, 0, None] + fyb * t[s, 1, None]))
        mdl = torch.empty_like(x)
        for h in (0, 1):
            k = torch.nonzero(half[s] == h).squeeze(1)
            if len(k):
                mdl[k] = halves[1 - h].project(A[s[k]], band)
        mdl = mdl * ctf * e_t
        out[i:i + 1024] = half_plane_corr(x, mdl, hpw)
    return out


def _apply_ref_prior(fn, maps: list, it: int, ctx: dict):
    """refine_particles' ref_prior hook on the two maps that are about to become the half sets' alignment references
    (real b^3, maps[h] = half h's; ctx["halves"] = maps, for per-shell statistics only). Returns (maps, weights, changed):
    each half's map (the input tensor where the hook returned None or it), the per-shell curve to weight it by instead
    of the images' FSC (None: that FSC), and whether any map changed. A hook marked single_half with an `apply` method
    (denmod.reference_prior: each half from its own map) is handed the maps and the caller's context as they are, and
    gives no half the other's map (no ctx["halves"]). Two bands (membrane_auto: ctx k_al_halves / fsc_halves): a
    hook called per half reads its half's band and curve as ctx["k_al"] / ctx["fsc"]; a single_half hook gets both
    lists and no ctx["k_al"]."""
    two_ = ctx.get("k_al_halves") is not None
    if getattr(fn, "single_half", False) is True and callable(getattr(fn, "apply", None)):
        return fn.apply(list(maps), it, {k: v for k, v in ctx.items() if not (two_ and k == "k_al")})
    ctx = dict(ctx, halves=maps)
    out, wts = [], []
    for h, x in enumerate(maps):
        r = fn(x, h, it, ctx if not two_ else dict(ctx, k_al=ctx["k_al_halves"][h], fsc=ctx["fsc_halves"][h]))
        w = None
        if isinstance(r, tuple):
            r, w = r
        out.append(x if r is None else r)
        wts.append(w)
    return out, wts, any(o is not x for o, x in zip(out, maps))


def local_search_grid(step: float, n_local: int, pose_window: float, pose_fine: int, shift_per_deg, box_a: float,
                      b: int, dev):
    """refine_particles' local search grid at angular step `step`: (nr, ns, Rc (J, 3, 3) applied on the left of a pose,
    ts (2 ns + 1,) the shifts per axis (A), sg (Sh, 2) A)."""
    nr_ = max(0, int(round(pose_window * n_local * pose_fine)))
    ns_ = max(1, int(round(pose_window * pose_fine)))
    Rl = local_rotations(step / pose_fine, nr_).to(dev)       # ((2n+1)^2, 3, 3) out-of-plane
    dpsi = torch.arange(-nr_, nr_ + 1, dtype=torch.float32) * (step / pose_fine)
    Rc = (rotz(dpsi).to(dev)[:, None] @ Rl[None]).reshape(-1, 3, 3)   # (J, 3, 3) applied on the left: A' = Rc @ A
    gs_ = torch.arange(-ns_, ns_ + 1, dtype=torch.float32, device=dev) / pose_fine
    if shift_per_deg:   # a region of radius r: a turn of `step` moves its edge by r step (in rad)
        ts = gs_ * max(0.1 * box_a / b, step * shift_per_deg)
    else:
        ts = gs_ * (box_a / b) * max(LOCAL_SHIFT_MIN_PX, step / 3)
    sx, sy = torch.meshgrid(ts, ts, indexing="xy")
    return nr_, ns_, Rc, ts, torch.stack([sx.reshape(-1), sy.reshape(-1)], 1)


class PosePrior:
    """Gaussian priors on a local refinement's poses (refine_particles(prior=...); as RELION's
    sigma_ang / sigma_offset): every hypothesis of the local search scores
    log-likelihood - angle^2 / 2 sigma_deg^2 - |t - t_c|^2 / 2 sigma_a^2, the angle between the hypothesis and the
    prior's centre orientation and the distance of its shift from the centre shift (A). Centres: the starting poses,
    or (recentre_rot / recentre_shift) the poses at the start of every iteration - then the search limits
    (max_angle / max_shift) are re-centred there too.
    Units: refine_particles' scores are half the Gaussian log-likelihood of the unmasked spectrum (half-plane sum of
    Re(x* m) - |m|^2 / 2 over the per-coefficient noise power) and the alignment window keeps a share f of the box's
    independent pixels, so the log-prior enters divided by 2 f (as multibody's ll_scale).
    ops (S, 3, 3), e.g. the symmetry relaxation's copies: the angle is to the nearest copy cA @ S of the centre, so a
    copy search is not penalised for moving to another copy of the starting pose."""

    def __init__(self, clf, A0: torch.Tensor, t0: torch.Tensor, b: int, sigma_deg: float = 0.0, sigma_a: float = 0.0,
                 recentre_rot: bool = False, recentre_shift: bool = False, ops: torch.Tensor | None = None,
                 centre_A: torch.Tensor | None = None, centre_t: torch.Tensor | None = None):
        self.sigma_deg, self.sigma_a = float(sigma_deg or 0), float(sigma_a or 0)
        self.recentre_rot, self.recentre_shift = bool(recentre_rot), bool(recentre_shift)
        # centres: the starting poses, or given ones (LocalRefine prior_centre "origin": where a chain of local
        # refinements started); the search limits stay about the starting poses
        self.cA = (A0 if centre_A is None else torch.as_tensor(centre_A).to(A0.device)).detach().clone().float()
        self.ct = (t0 if centre_t is None else torch.as_tensor(centre_t).to(t0.device)).detach().clone().float()
        self.ops = None if ops is None or len(ops) < 2 else torch.as_tensor(ops).float()
        r_px = (1.5 if clf.p.image_mask_a else 1.0) * clf.radius_a / (clf.box_a / b)
        self.f = min(1.0, math.pi * r_px * r_px / (b * b))
        self.w = 1.0 / (2.0 * self.f)

    @classmethod
    def build(cls, prior, clf, A0, t0, b):
        if prior is None or isinstance(prior, cls):
            return prior
        return cls(clf, A0, t0, b, **dict(prior))

    def recentre(self, A: torch.Tensor, t: torch.Tensor, limit_A, limit_t):
        """At the start of an iteration (A, t: the current poses, (n, 3, 3), (n, 2)): the centres and the limits."""
        if self.recentre_rot:
            self.cA = A.detach().clone()
            limit_A = None if limit_A is None else A.detach().clone().to(limit_A.device)
        if self.recentre_shift:
            self.ct = t.detach().clone()
            limit_t = None if limit_t is None else t.detach().clone().to(limit_t.device)
        return limit_A, limit_t

    def log_prior_rows(self, Ac: torch.Tensor, tt: torch.Tensor, sg: torch.Tensor, rows: torch.Tensor, d) -> torch.Tensor:
        """(nb, J, Sh) log-prior of one model's hypotheses Ac (nb, J, 3, 3) x shifts tt (nb, 2) + sg (Sh, 2) of the
        particles `rows` (any rows, not a range: local_reg_heldout's scores)."""
        cA_, ct_ = self.cA, self.ct
        try:
            self.cA, self.ct = cA_[rows.to(cA_.device)], ct_[rows.to(ct_.device)]
            return self.log_prior(Ac[:, None], tt[:, None], sg, 0, len(rows), d)[:, 0]
        finally:
            self.cA, self.ct = cA_, ct_

    def log_prior(self, Ac: torch.Tensor, tt: torch.Tensor, sg: torch.Tensor, i: int, i2: int, d) -> torch.Tensor:
        """(nb, M, J, Sh) log-prior (score units) of hypotheses Ac (nb, M, J, 3, 3) x shifts tt (nb, M, 2) + sg (Sh, 2)
        of particles i..i2."""
        nb, M, J = Ac.shape[:3]
        out = torch.zeros((nb, M, J, len(sg)), device=d)
        if self.sigma_deg > 0 and self.ops is not None:     # to the nearest copy of the centre
            cS = self.cA[i:i2].to(d)[:, None] @ self.ops.to(d)[None]                                 # (nb, S, 3, 3)
            tr = torch.einsum("nmjab,nsab->nmjs", Ac, cS).amax(-1)                                    # (nb, M, J)
            ang = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
            out += (-0.5 * self.w / self.sigma_deg ** 2) * (ang * ang)[..., None]
        elif self.sigma_deg > 0:
            tr = (Ac * self.cA[i:i2].to(d)[:, None, None]).sum((-1, -2))                              # (nb, M, J)
            ang = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
            out += (-0.5 * self.w / self.sigma_deg ** 2) * (ang * ang)[..., None]
        if self.sigma_a > 0:
            dsh = tt[:, :, None, :] + sg[None, None] - self.ct[i:i2].to(d)[:, None, None]             # (nb, M, Sh, 2)
            out += (-0.5 * self.w / self.sigma_a ** 2) * (dsh * dsh).sum(-1)[:, :, None, :]
        return out


SYM_RESAMPLE = True      # refine_particles: symmetry by resampling the accumulators (False: insert at every operator)
SYM_KERNEL = True        # Volume.symmetrize by splat.symmetrize where the kernels run (False: the torch loop everywhere)
_SYM_KERNEL_STATE = {"on": True}     # (off for the process after the kernel failed once)
ALIGN_RES_RULE = "worst"   # (research) several models: the alignment band of the worst live model (default) or "best";
                           # "best_fsc": the best one's band, each model's reference weighted by its own half-set FSC
                           # (sqrt(2 FSC / (1 + FSC)), as one model's is): a class contributes little past its own
                           # resolution instead of the band being cut at the worst class's; "near_best": the worst
                           # live model among those within ALIGN_NEAR x the best one's resolution (a class far coarser -
                           # junk, a decoy - no longer sets everyone's band; classes of similar resolution keep the
                           # common band of the worst, so none wins particles by being better resolved)
ALIGN_NEAR = 1.5           # (research) ALIGN_RES_RULE "near_best": the factor
HALF_STARTS = True       # refine_particles: inits may give a model's two half maps, (h1, h2)
FAST_STEPS = True        # refine_particles (one model, no search limits): the step halves every iteration once the poses settle, and the
                         # refinement stops at step_min when they no longer move (False: halve after < 30 % moved)
POSE_FLOOR = 0.0         # refine_particles (FAST_STEPS), off: > 0 stops the step halving once the median particle's pose
                         # posterior over the local grid (shifts summed) is this wide - its standard deviation per rotation
                         # axis, in steps (flat over the 3 x 3 x 3 grid 0.82, a Gaussian of sigma 1 / 0.7 / 0.5 steps 0.74 /
                         # 0.65 / 0.46). CB1 91k (marginalize 4, ref_denmod; 0.59 at 2.56 deg, 0.72 at 1.28): floor 0.6 / 0.65
                         # stopped at 1.28 deg, 317 / 231 s vs 308 s, half-map 3.89 vs 3.97 A but map-model band 0.441 vs
                         # 0.463 - the finer steps the posterior calls noise still improved the map. CELERIS_POSE_FLOOR
STEP_MIN_AUTO_SD = 0.4   # refine_particles(step_min_auto=True), the min_step_deg "auto" setting: a pass at the finest step
                         # whose median pose posterior over the local grid is narrower than this (sd per rotation axis, in
                         # steps: flat 0.82, POSE_FLOOR) halves the finest step once more, down to STEP_MIN_AUTO_FLOOR: the
                         # poses are then more precise than the grid. Measured (a cluster node, RTX 4500 Ada, pad 2; map-model
                         # FSC mean in the model's mask against one fixed fit): apoferritin 15,514 O at 0.7755 A/px (1.95 A),
                         # from a Reconstruct's poses and half maps, sd 0.29 at 0.5 deg: High resolution preset, finest step
                         # 0.5 / 0.25 / 0.125 deg: 1.945 / 1.940 / 1.942 A, 7A4M 2.4-1.9 A 0.6963 / 0.7012 / 0.7004, 216 /
                         # 350 / 350 s; Standard 0.5 / 0.25: 1.964 / 1.961 A, 0.6816 / 0.6837, 149 / 188 s. Beta-gal 4,452
                         # D2 at 1.24 A/px (2.95 A), sd 0.51 at 0.5 deg: High resolution 0.5 / 0.25 / 0.125: 2.949 / 2.952 /
                         # 2.952 A, 6CVM 3.5-2.8 A 0.5541 / 0.5516 / 0.5487 - finer lost. degrees(res / diameter) did not
                         # separate the two (0.71 deg both: 1.95 / 156 A, 2.95 / 239 A); the posterior did. At 0.5 deg on
                         # the guard's sets: T20S 0.59, HCN1 0.79, CB1 0.80, INX-6 0.77, beta-gal 0.46-0.53 (none below
                         # 0.4); apoferritin at 0.25 deg 0.60. auto itself: apoferritin High resolution 0.25 chosen at
                         # iteration 6, 1.940 A, 0.7011, 296 s; Standard 0.25, 0.6836; beta-gal 0.5 kept, the 0.5 run exactly
STEP_MIN_AUTO_FLOOR = 0.25   # ... the finest step auto goes to (0.125 on apoferritin: 0.7004 vs 0.7012 at 0.25, same time)


def step_min_record(rec: dict, steps_run: list, res_a: float, diameter_a: float) -> dict:
    """refine_particles.last_step_min (summary key step_min of the refinement jobs): the setting, whether auto was
    applied (and if not, why: not_applied), the finest step a pass ran at (used), the passes that made it finer, the
    pose posterior at the finest step, and why in words. steps_run: the step of every pass. res_a / diameter_a /
    angle: the last resolution and the particle diameter, degrees(res / diameter) - for reference (the rule does not
    use it)."""
    auto = bool(rec.get("auto"))
    ran = min(steps_run) if steps_run else None
    # used = the finer step only when a pass ran at it; else the step set (or auto's base)
    finer_ran = bool(rec["finer"]) and ran is not None and ran < rec["base"] * 0.999
    out = dict(rec, used=round(float(ran if finer_ran else rec["base"]), 4))
    if auto:
        out.update(threshold_sd_steps=STEP_MIN_AUTO_SD, floor=STEP_MIN_AUTO_FLOOR)
    if res_a and diameter_a and res_a == res_a:
        out.update(res_a=round(float(res_a), 3), diameter_a=round(float(diameter_a), 1),
                   res_angle_deg=round(math.degrees(float(res_a) / float(diameter_a)), 3))
    sd, base = out.get("sd_at_min"), out["base"]
    if out.get("not_applied"):
        out["why"] = f"auto: {out['not_applied']}"
    elif not auto:
        out["why"] = f"set to {base:g} deg"
    elif out["finer"] and not finer_ran:
        f = out["finer"][0]
        out["why"] = (f"auto: at {f['step']:g} deg the median pose posterior was {f['posterior_sd_steps']:.2f} steps wide "
                      f"(below {STEP_MIN_AUTO_SD:g}), but no pass ran at the finer step before the refinement ended: "
                      f"{base:g} deg used")
    elif out["finer"]:
        f = out["finer"][0]
        out["why"] = (f"auto: at {f['step']:g} deg the median pose posterior was {f['posterior_sd_steps']:.2f} steps wide "
                      f"(below {STEP_MIN_AUTO_SD:g}): the poses were more precise than the grid, so the finest step went to "
                      f"{out['used']:g} deg")
        if sd is not None:
            out["why"] += f" (posterior there {sd:.2f} steps)"
    elif sd is not None:
        out["why"] = (f"auto: {base:g} deg kept - the median pose posterior at that step was {sd:.2f} steps wide (not "
                      f"below {STEP_MIN_AUTO_SD:g}): a finer grid would resolve noise")
    else:
        out["why"] = f"auto: {base:g} deg (the refinement did not reach its finest step, or its pose posterior was not measured)"
    return out
FINAL_TO_NYQUIST = True  # refine_particles: the last reconstruction inserts every shell to one Fourier pixel below
                         # Nyquist, b / 2 - 1 (the name says Nyquist; the shell at b / 2 stays empty) (False: the band of
                         # the iterations, 1.3 x the resolution + 6 shells; the half maps are then empty past it)
HELICAL_FINAL_TO_NYQUIST = True  # ... helical refinements too (False: the band of the iterations, for comparisons)
# Research switch, off unless CELERIS_CLIMB is set: how fast the
# iterations' reconstruction band climbs. "" = 1.3 x the resolution + 6 shells (as always); "grow:G" = G x the
# resolution + 6; "full:N" = every shell to b / 2 - 1 from the reconstruction of pass N on (cryoSPARC's way; before it
# the 1.3 x band); "fsc" = the shell where the last FSC, extrapolated (ln SNR linear in k^2 over its falling part),
# would cross 0.143, + 6 (never below the 1.3 x band, never past 2.5 x the measured band). The alignment band still
# follows the measured resolution (1.15 x + 3); only its measurement is no longer capped by the last band.
# Research use only: the switch is process-wide, read once at import, and applies to every refinement this process
# runs, old jobs included - set it per process, never in a dashboard's environment. Unset: the standard path plus a few
# tensor-free Python checks per reconstruction (not measured).


def _switch_number(name: str, key: str, v: str) -> float:
    """A research switch's numeric value, finite, or a clear error."""
    try:
        x = float(v)
    except ValueError:
        raise ValueError(f"{name}: {key}:{v!r} - the value is not a number") from None
    if not math.isfinite(x):
        raise ValueError(f"{name}: {key}:{v!r} - the value must be finite")
    return x


def parse_climb(value: str) -> tuple:
    """(CLIMB research switch) a CELERIS_CLIMB value checked whole: ("", None) unset, ("grow", G > 0), ("full", N a
    positive integer), ("fsc", None); anything else raises ValueError."""
    v = (value or "").strip()
    if not v:
        return "", None
    kind, sep, val = v.partition(":")
    kind, val = kind.strip(), val.strip()
    if kind == "grow":
        if not sep or not val:
            raise ValueError(f"CELERIS_CLIMB={v!r}: grow needs a factor, e.g. grow:2")
        g = _switch_number("CELERIS_CLIMB", kind, val)
        if g <= 0:
            raise ValueError(f"CELERIS_CLIMB={v!r}: the growth factor must be above 0")
        return "grow", g
    if kind == "full":
        if not sep or not val:
            raise ValueError(f"CELERIS_CLIMB={v!r}: full needs a pass number, e.g. full:2")
        if not val.isdigit() or int(val) < 1:
            raise ValueError(f"CELERIS_CLIMB={v!r}: the pass number must be a positive integer")
        return "full", int(val)
    if kind == "fsc":
        if sep:
            raise ValueError(f"CELERIS_CLIMB={v!r}: fsc takes no value")
        return "fsc", None
    raise ValueError(f"CELERIS_CLIMB={v!r}: unknown mode (grow:G, full:N or fsc)")


CLIMB = os.environ.get("CELERIS_CLIMB", "").strip()
CLIMB_MODE = parse_climb(CLIMB)


def climb_band(fsc, b: int, box_a: float, res_a: float, align_factor: float = 1.0, it: int = 0,
               mode: str = "") -> float:
    """(CLIMB research switch) the iterations' reconstruction band, in shells, for the reconstruction of pass `it`
    (1-based) after a measured resolution res_a (curve `fsc`, zero past the shells the last reconstruction inserted)."""
    kb = 1.3 * align_factor * box_a / res_a + 6
    kind, val = parse_climb(mode)
    if kind == "grow":
        kb = val * align_factor * box_a / res_a + 6
    elif kind == "full":
        if it >= val:
            kb = b / 2 - 1
    elif kind == "fsc" and fsc is not None:
        f = np.asarray(fsc.detach().float().cpu().numpy() if torch.is_tensor(fsc) else fsc, np.float64)
        nz = np.flatnonzero(f != 0)
        ke = int(nz[-1]) if len(nz) else 0
        k = np.arange(ke + 1)
        f = f[:ke + 1]
        sel = (k >= max(3, 0.4 * ke)) & (f > 0.2) & (f < 0.98)
        if sel.sum() >= 4:
            y = np.log(f[sel] / (1 - f[sel]))
            slope, icpt = np.polyfit(k[sel].astype(np.float64) ** 2, y, 1)
            if slope < 0:
                kx = math.sqrt(max(0.0, (icpt - math.log(0.143 / 0.857)) / -slope))
                kb = max(kb, min(2.5 * max(ke, 1), kx + 6))
    return min(b / 2 - 1, kb)
# Research switch, off unless CELERIS_STEPCHAIN is set: the local
# search's step chain. Comma-separated: "div:D" - once the poses settle the step is divided by D per iteration instead
# of 2 (FAST_STEPS); "cross:S" - at steps <= S deg the local rotation grid is the 7-point axial stencil (the centre and
# +-1 step about each axis) instead of the 3 x 3 x 3 cube (27); "edge:S" - at steps <= S the cube without its 8
# corners (19); one-model searches with the plain grid only.
# Research use only, as CLIMB above: process-wide, read once at import, applies to old jobs run in this process; set
# per process, never in a dashboard's environment. Unset: a few tensor-free Python checks per pass (not measured).


def parse_stepchain(value: str) -> dict:
    """(STEPCHAIN research switch) a CELERIS_STEPCHAIN value checked whole: comma-separated key:value options, each
    key once, values finite - div > 1, cross > 0, edge > 0; {} unset; anything else raises ValueError."""
    v = (value or "").strip()
    out = {}
    if not v:
        return out
    for tok in v.split(","):
        tok = tok.strip()
        if not tok:
            raise ValueError(f"CELERIS_STEPCHAIN={v!r}: an empty option")
        k, sep, x = tok.partition(":")
        k, x = k.strip(), x.strip()
        if k not in ("div", "cross", "edge"):
            raise ValueError(f"CELERIS_STEPCHAIN={v!r}: unknown option {k!r} (div:D, cross:S, edge:S)")
        if not sep or not x:
            raise ValueError(f"CELERIS_STEPCHAIN={v!r}: {k} needs a value, e.g. {k}:{'3' if k == 'div' else '0.5'}")
        if k in out:
            raise ValueError(f"CELERIS_STEPCHAIN={v!r}: {k} given twice")
        f = _switch_number("CELERIS_STEPCHAIN", k, x)
        if k == "div" and f <= 1:
            raise ValueError(f"CELERIS_STEPCHAIN={v!r}: the divisor must be above 1 (the step must shrink)")
        if k != "div" and f <= 0:
            raise ValueError(f"CELERIS_STEPCHAIN={v!r}: {k} must be a step above 0 deg")
        out[k] = f
    return out


STEPCHAIN = os.environ.get("CELERIS_STEPCHAIN", "").strip()
STEPCHAIN_OPTS = parse_stepchain(STEPCHAIN)


def stepchain_opt(key: str, default: float = 0.0, chain: str | None = None) -> float:
    """(STEPCHAIN research switch) the value of one of its options, default when absent."""
    return (STEPCHAIN_OPTS if chain is None else parse_stepchain(chain)).get(key, default)
SYM_GLOBAL = True        # refine_particles: global and rescue searches cover one asymmetric unit of the point group
                         # (asymmetric_unit), not all of SO(3) |G| times over. Same maxima where the step is limited by the
                         # resolution (most searches): beta-gal 30k D2 from a map, rescue search 14 -> 4 s, run 640 -> 596 s
                         # (same RTX 4500 Ada), > 20 deg off 10.4 -> 9.6 %, map-model mean 3.5-2.8 A 0.692 -> 0.688 (the
                         # repeat-to-repeat spread of that number is ~0.003-0.008); inert on C1
MAP_START_TOPK = 8       # jobs._search_from_map (a start from a map alone): > 1 keeps this many distinct hypotheses of the
                         # global search per particle and polishes each at the first iteration's alignment band (no
                         # finer than the shared band the validation record states); 1: the single best grid pose.
                         # 8 vs 1 (same GPU type): beta-gal 30k D2, 6CVM map-model mean 3.5-2.8 A 0.688 -> 0.695 / 0.698
                         # (a repeat), > 20 deg off our 153k refinement 9.6 -> 9.2 %, 596 -> 521 s; CB1 91k C1 from
                         # an earlier map (ref016), 6N4B 4.5-3.6 A 0.335 -> 0.363 / 0.355, 4.23 -> 4.17 A, same time
RESCUE_GAIN = 3.0        # refine_particles: a rescue's pose is taken when its log-likelihood after polishing exceeds the
                         # current pose's (polished the same way) by this much - in the 3D score's units, half the
                         # log-likelihood (posterior_scale), so 6 nats of the full likelihood; the global search's
                         # adoption takes the same margin (the helical polarity choice its own + 3.0). 1.0 was
                         # worse: beta-gal map-model 0.698 -> 0.685, CB1 0.355 -> 0.331 (more poses moved, > 20 deg
                         # off the reference about the same)
GLOBAL_KEEP_PROJ = os.environ.get("CELERIS_GLOBAL_KEEP", "1") != "0"
                         # global_search: the grid's projections made once per half set and kept for every chunk of
                         # particles (when H x F x 12 bytes fit in a quarter of the free memory), scored by one GEMM per
                         # chunk; False: projected again for every chunk of particles (with S shift offsets ~64 particles
                         # a chunk). Same scores up to float32 summation order.
GLOBAL_KEEP_HC = 8192    # ... orientations per GEMM of that path
GLOBAL_KEEP_BLOCKS = os.environ.get("CELERIS_GLOBAL_KEEP_BLOCKS", "1") != "0"
                         # global_search: a grid whose kept projections do not fit kept in blocks of orientations
                         # (0: projected again for every chunk of particles, as before)
RESCUE_TF32 = os.environ.get("CELERIS_RESCUE_TF32", "0") != "0"
REDUCE_BLOCK_BYTES = 1e9   # score_poses_multi(reduce=...): host bytes of one block's scores and shifts at most
RESCUE_HOOK = None        # f(dict(it, w, take, current, found)) at each rescue (checks: the decisions of two codes)
                         # refine_particles: the rescue's search (rescue_topk > 1) with its cross-term GEMM on TF32 tensor
                         # cores (global_search tf32; 2.5x an RTX PRO 4000's float32 GEMM rate, the power term stays
                         # float32): it only lists candidates, which the polish scores again in float32 before any pose
                         # is taken. EMPIAR-10489 85k (6,000 particles, 30 A, 49 offsets, top 64): the best candidate
                         # the same for 99.98 %, the top-64 sets 99.97 % the same; 1.83 -> 1.11 ms a particle
SCORE_POSES_FUSED = os.environ.get("CELERIS_SCORE_FUSED", "1") != "0"
                         # score_poses: a 3 x 3 offset grid scored by splat.score (rescue polish / fine stages)
RESCUE_CROP = True       # (CELERIS_RESCUE_CROP=0: off, read at each rescue)
                         # refine_particles: the rescue works at a Fourier-cropped box (its finest band, 8 A or the
                         # alignment's, + 4 shells) with references cropped to it, not the full box: the same frequencies
                         # are scored, each particle's FFTs, CTF and shift grids are (b / b_r)^2 smaller
ALT_CACHE_CPU = False    # tests: anneal_basins alt_cache (kept insertions) on the CPU too (else GPU only)
# ref_denmod (denmod.reference_prior): each half's noise sample (refdenmod.noise_from_groups) needs that half's particles
# back-projected in two fixed groups of physical particles (refdenmod.group_of of noise_keys) by the half map's own
# operator (supports, weights, particle scales, band, Ewald side bands). refine_particles inserts each half's particles
# into its two groups instead of the half map, which is then their sum, when the next reference will be
# density-modified and the memory allows (and not with active-set kept or anneal-cached insertions); otherwise (and with
# CELERIS_REFDENMOD_NOISE_PASS=separate) the groups alone are back-projected by the same code when the noise is asked for.
NOISE_GROUPS_PREDICT = 1.5      # groups made in the half maps' pass while the last resolution is within this factor of
                                # the prior's from_a (it applies at <= from_a after this reconstruction's FSC; a crossing
                                # iteration makes them in a pass of their own)


def _noise_groups_in_pass() -> bool:
    return os.environ.get("CELERIS_REFDENMOD_NOISE_PASS", "").strip().lower() not in ("separate", "0", "off")


def _noise_groups_room(d, need: float) -> bool:
    """Whether device d has `need` bytes free for ref_denmod's four noise-group accumulators beside the back-projection
    (the CPU: always)."""
    return not gpu.is_gpu(d) or _free(d, release=False) >= need


def _noise_rows(sel, hh, gk, h: int, g: int):
    """(refine_particles' back-projection, ref_denmod) the rows of a batch that go into half h's noise group g: those
    of sel (already of half h: hh) in group g (gk: refdenmod.group_of of each row's physical particle)."""
    return sel & (gk == g)


KEPT_HOST_SHARE = 0.5    # accumulators kept on the host between reconstructions (active_set keep, alt_cache): kept only
                         # when the pairs together fit in this share of the host memory available when they are first
                         # kept (engine._host_available: a cgroup limit's), else every particle is inserted at each
                         # reconstruction (the same map). A pair is kept_bytes(G): 8.7 GB at a working box of 450 px,
                         # pad 2


def kept_bytes(G: int) -> float:
    """Host bytes of a pair of kept accumulators (two Volume.acc on a G grid: G^2 (G / 2) x 3 float32)."""
    return 2.0 * G * G * (G // 2) * 12


def kept_host_room(need: float, more: float = 0.0) -> bool:
    """Whether kept accumulators of need bytes, beside `more` bytes already promised, fit in the host memory: at most
    KEPT_HOST_SHARE of engine._host_available()."""
    from . import engine
    return need + more <= KEPT_HOST_SHARE * engine._host_available()
ANNEAL_HOOK = None       # refine_particles (diagnostics, anneal_basins): ANNEAL_HOOK(it, dict(A, t, ll, w, main, T))
POSE_HOOK = None         # refine_particles (diagnostics): called after every iteration's search as POSE_HOOK(it, A (n, 3, 3),
                         # t (n, 2), history row) - e.g. to score the poses against known ones per iteration

LOCAL_SHIFT_MIN_PX = 0.25  # local translation grid follows angular sampling down to a quarter pixel


def _subpixel_pose_terms(x, projection, ctf, phase, delta, fx, fy, ph, weights):
    """Interpolate the shift. Posterior scale estimates omit the single-pose cross term."""
    phase = phase * torch.exp(-1j * ph * (fx * delta[:, 0, None] + fy * delta[:, 1, None]))
    cross = None if weights is None else (x.conj() * projection * ctf * phase * weights).real.sum(1)
    return phase, cross


def _joint_shift_peak(grid):
    """Fit a 2D quadratic to a 3x3 log-likelihood neighbourhood; return x/y offsets and validity."""
    gx = (grid[..., 1, 2] - grid[..., 1, 0]) * 0.5
    gy = (grid[..., 2, 1] - grid[..., 0, 1]) * 0.5
    xx = grid[..., 1, 0] - 2 * grid[..., 1, 1] + grid[..., 1, 2]
    yy = grid[..., 0, 1] - 2 * grid[..., 1, 1] + grid[..., 2, 1]
    xy = (grid[..., 2, 2] - grid[..., 2, 0] - grid[..., 0, 2] + grid[..., 0, 0]) * 0.25
    det = xx * yy - xy.square()
    dx = (xy * gy - yy * gx) / det.clamp_min(1e-12)
    dy = (xy * gx - xx * gy) / det.clamp_min(1e-12)
    offset = torch.stack((dx, dy), -1)
    valid = (xx < 0) & (yy < 0) & (det > 1e-12) & torch.isfinite(offset).all(-1)
    return offset.clamp(-0.5, 0.5), valid


# refine_particles arguments that take effect with one model only (with several they are logged and left out). The
# refinement jobs read this (refinecore.several_models_unsupported): a multi-class job does not offer the settings
# behind them. Lifting a limit in refine_particles = taking its argument out of this list.
ONE_MODEL_ONLY = ("ref_prior", "local_reg", "local_reg_opts", "marginalize", "soft_mass", "soft_max", "soft_final",
                  "noise_groups", "pose_temperature", "particle_weights", "particle_weights_from_a")


# _membrane_decide's local regularisation of each half map (localreg.half_evidence): its band maps' peak,
# b^3 bytes (box 320, pad 2: ~2.2 GB beside the two padded spectra) with room to spare - less free memory than
# this parks the spectra in host RAM for the check
MEMBRANE_FREE_B3 = 100


def graded_reference(x: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor, apix: float, band_a: float) -> tuple:
    """(reference, mask) of a graded alignment mask: x x mask x weight (weight = floor + (1 - floor) x the region's
    signal fraction, measured between 2 x res and res). band_a > 0: the part the weight removes, x x mask x
    (1 - weight), is added back through a Gaussian low-pass whose amplitude is 1/2 at 1 / band_a - a gradual roll-off,
    not a cutoff: below 1 / band_a most of it comes back, above it a falling share - so a region without signal at
    the current resolution keeps part of its low-resolution shape in the reference. The mask returned is mask x
    weight (the RefShare check)."""
    gm = mask * weight
    ref = x * gm
    if band_a > 0:
        n = x.shape[-1]
        fz = torch.fft.fftfreq(n, d=apix, device=x.device)
        fx = torch.fft.rfftfreq(n, d=apix, device=x.device)
        k2 = fz[:, None, None] ** 2 + fz[None, :, None] ** 2 + fx[None, None, :] ** 2
        g = torch.exp(-math.log(2.0) * k2 * band_a ** 2)
        del k2
        ref = ref + torch.fft.irfftn(torch.fft.rfftn((x * (mask - gm)).float()) * g, s=x.shape)
        del g
    return ref, gm


def _stored_spectrum(v: Volume) -> torch.Tensor | None:
    """Inspect a spectrum without expanding the conjugate half."""
    return v._half if isinstance(v, Volume) and v._half is not None else getattr(v, "ft", None)


def _move_spectrum(v: Volume, dev: torch.device | str) -> None:
    if isinstance(v, Volume) and v._half is not None:
        index = v._row_offsets
        v._half, v._row_offsets = v._half.to(dev), None if index is None else index.to(dev)
    else:
        v.ft = v.ft.cpu() if dev == "cpu" else v.ft.to(dev)


def _park_spectra(vols, need: float):
    """The spectra of vols (Volumes on one GPU) moved to host RAM when less than need bytes are free on that GPU and the
    host has room for them (reserved in the host ledger, hostmem.py, while they are there); returns (the GPU to bring
    them back to, the reservation) for _unpark_spectra, or None when nothing moved. The same numbers come back (a copy
    each way)."""
    dev = getattr(vols[0], "dev", None)
    if dev is None or not gpu.is_gpu(dev) or _free(dev, release=False) >= need \
            or any(_stored_spectrum(v) is None for v in vols):
        return None
    from . import hostmem
    from .engine import _host_available
    size = sum(x.numel() * x.element_size() for x in map(_stored_spectrum, vols))
    size += sum(v._row_offsets.nbytes for v in vols if isinstance(v, Volume) and v._row_offsets is not None)
    if _host_available() < 2 * size + 2e9:
        return None
    parked = (dev, hostmem.reserve(size, "3D half spectra parked in host RAM"))
    try:
        for v in vols:
            _move_spectrum(v, "cpu")
    except BaseException:
        _unpark_spectra(vols, parked)           # (the ones already moved go back: none is left on the host)
        raise
    return parked


def _unpark_spectra(vols, parked):
    """The spectra _park_spectra moved (parked: its return) back on their GPU, the host reservation given back."""
    if parked is None:
        return
    from . import hostmem
    dev, tok = parked
    try:
        for v in vols:
            if _stored_spectrum(v) is not None and _stored_spectrum(v).device.type == "cpu":
                _move_spectrum(v, dev)
    finally:
        hostmem.release(tok)


def _membrane_settles(mem: dict, ann, ann_n: int) -> bool:
    """membrane_auto settle (research, off): once decided, while annealed iterations are still to come, the graded
    alignment mask of the halves that detected waits for the iterations after them (mem["waits"] set; the extra
    iterations are added whatever the halves decided). True when it does."""
    if int(mem.get("settle") or 0) > 0 and (mem.get("apply") or {}).get("mask_floor") is not None \
            and ann is not None and ann_n < ann["n"]:
        mem["waits"] = True
        return True
    return False


def _membrane_floors(local_reg_opts: dict | None, mem: dict) -> dict:
    """local_reg_opts with membrane_auto's graded alignment mask for the halves that detected: mask_floor_halves /
    mask_band_halves, each half's own - the apply's floor and roll-off where that half detected, the run's own
    elsewhere (nothing of one half's decision reaches the other's reference)."""
    ap = mem.get("apply") or {}
    lro = local_reg_opts or {}
    own_f, own_b = float(lro.get("mask_floor", 1.0)), float(lro.get("mask_band", 0.0))
    det = mem.get("detected_halves") or [False, False]
    return dict(lro, mask_floor_halves=[float(ap["mask_floor"]) if d else own_f for d in det],
                mask_band_halves=[float(ap.get("mask_band") or own_b) if d else own_b for d in det])


def _check_membrane_auto(options: dict | None) -> None:
    # The engine copies its inputs into the decision record. Accept only detector controls, never old results.
    if options:
        unknown = options.keys() - {"at_a", "key", "threshold", "apply", "probe", "settle", "settle_mask"}
        if unknown:
            raise ValueError(f"Remove unsupported membrane_auto options: {', '.join(sorted(map(str, unknown)))}")
        # each half applies its own decision to its own half alone: its graded alignment mask and its alignment /
        # reconstruction band (align_factor: each half aligns, and is inserted, in its own band). The switch of
        # local_reg acts on both halves together and is not decided here.
        shared = set((options.get("apply") or {}).keys()) - {"mask_floor", "mask_band", "align_factor"}
        if shared:
            raise ValueError(f"membrane_auto applies per half: remove {', '.join(sorted(map(str, shared)))} from apply")


def _band_halves(align_h: list, box_a: float, al_res: float, b: int) -> list:
    """Each half's alignment band (last shell) from its band factor align_h[h]: align_shell at 1, else
    1.15 x factor x box / res + 3 (refine_particles align_factor)."""
    def one(af):
        return align_shell(box_a, al_res, b) if af == 1.0 else min(b / 2 - 1, 1.15 * af * box_a / al_res + 3)
    if align_h[0] == align_h[1]:
        k = one(align_h[0])
        return [k, k]
    return [one(af) for af in align_h]


def _search_band(kr, fy, fx, sg, sigma2, b: int, ph: float, k_al: float, coarse: float, two: bool) -> tuple:
    """The local search's band arrays for alignment band k_al (refine_particles; ph = 2 pi / box): the band mask, its
    frequencies, the shift grid's phases, shells, noise weights, size, and (two stages) the low band's mask and
    selection."""
    band = (kr >= 1) & (kr <= k_al)
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    E = torch.exp(-1j * ph * (sg[:, 0, None] * fxb[None] + sg[:, 1, None] * fyb[None]))        # (Sh, F)
    shb = torch.round(kr[band]).long()
    isig = 1.0 / sigma2[shb] * half_plane_weight(fx, band)
    Fb = int(band.sum())
    band_lo = band & (kr <= coarse * k_al) if two else None
    lo_sel = (kr[band] <= coarse * k_al) if two else None
    return band, fyb, fxb, E, shb, isig, Fb, band_lo, lo_sel


def _membrane_band(align_halves: list, mem: dict) -> list:
    """Each half's band factor (align_factor) after membrane_auto's decision: the apply's where that half detected,
    its own elsewhere (one half's decision never sets the other half's band)."""
    ap = (mem.get("apply") or {}).get("align_factor")
    det = mem.get("detected_halves") or [False, False]
    return [float(ap) if ap is not None and d else float(a) for a, d in zip(align_halves, det)]


def _membrane_decide(mem: dict, halves, mask, fsc, res_a: float, box_a: float, b: int, k_al, env: float, it: int,
                     log) -> None:
    """refine_particles' membrane "auto" step (membrane_auto): EACH HALF decides from its own solved map
    (localreg.half_evidence in the solvent mask with the images' FSC - the half's map and the permitted channels
    only), and each half applies its own decision to its own reference (mem["detected_halves"]); half 2's map never
    enters half 1's decision. On the first call: mem pending -> False, detected (either half), evidence (per half),
    iteration; every call's evidence in mem["trace"] while probing. k_al: the alignment band (one, or each half's)."""
    from . import localreg as lreg
    key, thr = mem.get("key", "low_signal_pct"), float(mem.get("threshold", 30.0))
    evs = []
    k_h = list(k_al) if isinstance(k_al, (list, tuple)) else [k_al, k_al]
    for h in (0, 1):
        x = halves[h].real()
        # the evidence reads only the real map: the two padded spectra wait in host RAM when the GPU has no room for
        # the regularisation's band maps beside them (box 320 under an 8 GB cap: this check was the refinement's peak)
        parked = _park_spectra(halves, MEMBRANE_FREE_B3 * b ** 3)
        try:
            evs.append(lreg.half_evidence(x, box_a / b, res_a, mask, fsc, k_top=min(b / 2, 1.25 * k_h[h]),
                                          diameter_a=env))
        finally:
            _unpark_spectra(halves, parked)
        del x
    vals = [ev.get(key) for ev in evs]
    rec = dict(iteration=it + 1, halves=evs)
    mem["trace"].append(rec)
    if mem["pending"]:
        hits = [v is not None and v >= thr and not mem.get("probe") for v in vals]
        mem.update(pending=False, evidence=evs, iteration=it + 1, detected_halves=hits, detected=any(hits))
        mem["why"] = (" / ".join(f"half {h + 1}: {v:g} %" for h, v in enumerate(vals))
                      + f" of the solvent mask held density without signal at {res_a:.1f} A (iteration {it + 1}; "
                      + f"threshold {thr:g} %, each half decides for its own reference)"
                      if all(v is not None for v in vals) else "not measured at this resolution")
        on_ = [h + 1 for h, d in enumerate(hits) if d]
        log(f"[3d] membrane / flexible particle check: {mem['why']}" + (
            f" - membrane settings on from here for half {' and '.join(map(str, on_))}: "
            + ", ".join(f"{k_} {v_}" for k_, v_ in (mem.get("apply") or {}).items()) if on_ else ""))
    elif mem.get("probe"):
        log(f"[3d] membrane / flexible probe: {rec}")


def _coarse_sample_run(kw: dict):
    """refine_particles with coarse_sample: the rows put in an order with a random sample of coarse_sample particles
    first, refine_particles run on them with _coarse_rows (its early iterations then search and reconstruct from
    rows [0, sample) only), and every per-particle result - the returned poses and the refine_particles.last_*
    arrays - put back in the caller's order. The half split is the one refine_particles makes without the option
    (or the one given), carried with the rows."""
    log, n, ns = kw["log"], len(kw["idx"]), int(kw["coarse_sample"])
    inits = kw["inits"]
    M_ = len(inits) if isinstance(inits, (list, tuple)) else 1
    until = int(kw["coarse_until"] or 0) or (max(kw["rescue_at"]) if kw["rescue_frac"] > 0 and kw["rescue_at"]
                                               else int(kw["settle_from"]))
    why = ("several models" if M_ > 1 or kw["soft"] or kw["z"] is not None else
           "helical symmetry" if kw["helical"] is not None else
           "search limits" if (kw["limit_A"] is not None or kw["max_angle"] is not None or kw["limit_tilt"]) else
           "pose priors" if kw["prior"] is not None else "noise groups" if kw["noise_groups"] is not None else
           "seed starts" if kw["seed_starts"] is not None else
           "symmetry relaxation" if (kw["relax_ops"] is not None and kw["relax_iters"] > 0) else
           "annealed marginalisation" if kw["anneal_basins"] else
           "held-out power choice" if kw["local_reg_heldout"] is not None and kw["local_reg_heldout"] is not False
           and kw["local_reg"] else
           f"{n} particles, not more than twice the sample" if n <= 2 * ns else
           "no iteration before the first one over every particle" if until < 2 else
           f"its first iteration over every particle ({until}) is after the last ({kw['n_iter']})"
           if until > int(kw["n_iter"]) else None)
    kw.update(coarse_sample=0)
    if why:
        log(f"[3d] coarse_sample not used: {why}")
        return refine_particles(**kw)
    half = kw["half"]
    if half is None:        # refine_particles' own split, so the halves are those of the run without the option
        half = torch.randperm(n, generator=torch.Generator().manual_seed(1)) % 2
    half = torch.as_tensor(half).long().cpu()
    pick = torch.zeros(n, dtype=torch.bool)
    pick[torch.randperm(n, generator=torch.Generator().manual_seed(7))[:ns]] = True
    perm = torch.cat([torch.nonzero(pick).squeeze(1), torch.nonzero(~pick).squeeze(1)])
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n)

    def fw(x):
        return x[perm.to(x.device)] if torch.is_tensor(x) else x[perm.numpy()]
    kw.update(idx=fw(torch.as_tensor(kw["idx"])), A=fw(kw["A"]), t=fw(kw["t"]), half=half[perm],
              coarse_until=until, _coarse_rows=ns)
    if kw.get("noise_keys") is not None:        # (each row's physical particle travels with its row)
        kw.update(noise_keys=fw(torch.as_tensor(kw["noise_keys"])))
    log(f"[3d] coarse_sample: iterations 1-{until - 1} search and reconstruct from {ns:,} of the {n:,} particles "
        f"(random, seed 7); every particle from iteration {until}")
    maps, A_, t_, z_, fscs_, res_, vols_ = refine_particles(**kw)

    def back(x):
        if torch.is_tensor(x) and x.dim() > 0 and x.shape[0] == n:
            return x[inv.to(x.device)]
        if isinstance(x, np.ndarray) and x.ndim > 0 and x.shape[0] == n:
            return x[inv.numpy()]
        if isinstance(x, dict):
            return {k_: back(v_) for k_, v_ in x.items()}
        return x
    for k_ in [k_ for k_ in vars(refine_particles) if k_.startswith("last_")]:
        setattr(refine_particles, k_, back(getattr(refine_particles, k_)))
    it_ = getattr(refine_particles, "last_iters", None)
    if isinstance(it_, dict):   # (iter_stats: lists of per-particle arrays, one per iteration; not the FSC curves)
        refine_particles.last_iters = {k_: [back(a_) for a_ in v_] if k_ in ("angle", "shift", "fit") else v_
                                       for k_, v_ in it_.items()}
    return maps, back(A_), back(t_), back(z_), fscs_, res_, vols_


def _restores_ctf_b(fn):
    """refine_particles(particle_weights=True) puts each particle's B into clf.ctf_p[:, 4] while it runs: given back
    as it was on every way out, an exception included (callers such as the helical candidate trials catch errors and
    use the same clf again)."""
    import functools

    @functools.wraps(fn)
    def wrapper(clf, *args, **kwargs):
        saved = clf.ctf_p[:, 4].clone() if kwargs.get("particle_weights") else None
        try:
            return fn(clf, *args, **kwargs)
        finally:
            if saved is not None:
                clf.ctf_p[:, 4] = saved
    return wrapper


def _local_window_grid(
    refs: Sequence[Volume], band: torch.Tensor, poses: torch.Tensor, rotations: torch.Tensor, batch: int,
) -> tuple:
    """Check both cropped references once for the exact hypotheses used by this worker."""
    # Bound the temporary pose table and preserve each batch's matmul shape.
    # A failed bound leaves each projection free to use the full reference.
    if (len(poses) <= batch or len(poses) * len(rotations) > 200_000
            or any(ref._window is None for ref in refs)):
        return None, (None, None)
    try:
        angles = torch.cat([rotations[None, None] @ part.to(rotations.device)[:, :, None]
                            for part in poses.split(batch)])
        grids = tuple(ref._window_grid(angles, *ref._kxy(band)[:2]) for ref in refs)
        if all(grids):
            return angles, grids
    except gpu.OutOfMemoryError:
        pass
    return None, (None, None)


@_restores_ctf_b
def refine_particles(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, inits, z: torch.Tensor | None = None,
                     sym: str = "C1", n_iter: int = 8, res_start: float = 15.0, step_start: float | None = None, step_cap: float | None = None,
                     batch: int = 256, n_local: int = 1, step_scale: float | None = None, global_at: tuple = (),
                     global_res: float = 12.0, global_method: str = "grid", global_low_weight: float = 1.0,
                     drop_frac: float = 0.0, rebalance: float = 0.0, view_gamma: float = 0.0,
                     anti_trap: float = 0.0,
                     box: int | None = None, relax_ops: torch.Tensor | None = None, relax_iters: int = 0,
                     relax_register_res: float = 0.0, helical_registers: dict | None = None, relax_loo: int = 0,
                     relax_more: int = 0,
                     step_min: float = 0.5, step_min_auto: bool | str = False, settle_from: int = 1,
                     ref_prior=None,
                     half: torch.Tensor | None = None, soft: bool = False, solvent_mask=None,
                     solvent_from_a: float = 15.0, pad: float | None = None, grid_correct: bool = False,
                     particle_scale: bool = False, wiener: float = 0.0,
                     particle_weights: bool = False, particle_weights_from_a: float = 4.0,
                     max_angle: float | None = None, max_shift: float | None = None,
                     limit_A: torch.Tensor | None = None, limit_t: torch.Tensor | None = None,
                     limit_tilt: float = 0.0,
                     shift_per_deg: float | None = None, iter_stats: bool = False, subpixel: bool = False,
                     late_rescue: tuple = (), late_rescue_frac: float = 1.0,
                     marginalize: int = 0, noise_model: str = "residual",
                     rescue_frac: float = 0.0, rescue_at: tuple = (), rescue_cross: bool = False, rescue_shift: float = 24.0,
                     rescue_res: float = 15.0, rescue_topk: int = 1, coarse: float = 0.0, coarse_keep: int = 8,
                     helical=None, prior=None, focus=None, solvent_within=None, ref_level_window=None, noise_keys=None,
                     mask_tighten: str = "off",
                     mask_grow: bool | None = None, noise_start: bool = False, ewald: float | str = 0.0, regulariser: str = "fixed",
                     local_reg: bool = False, local_reg_opts: dict | None = None, align_factor: float = 1.0,
                     noise_groups=None, noise_group_prior: float = 50.0, seed_starts=None,
                     pose_fine: int = 1, pose_window: float = 1.0, soft_mass: float = 0.0, soft_max: int = 1024,
                     pose_temperature: float = 0.0, soft_final: int = 0, membrane_auto: dict | None = None,
                     anneal_basins=None, active_set=None, coarse_sample: int = 0,
                     coarse_until: int = 0, _coarse_rows: int = 0, class_diff: bool = False, class_prior=False,
                     class_power: str = "own",
                     shared_pose: str = "", shared_keep: int = 1, align_rule: str | None = None,
                     early_stop: float = 0.0, hold_classes: int = 0, class_labels0: torch.Tensor | None = None,
                     local_reg_heldout: dict | None = None, log=print, *, consume_inits: bool = False):
    """Local refinement of particle orientations A and shifts t (A, model shift) against CTF-modulated projections,
    gold-standard halves (half: (n,) 0/1 per particle, e.g. the split of the refinement the poses come from - a
    particle must stay in the half it was aligned or polished against; default a random split, seed 1). inits:
    starting Volume or list of M Volumes. With consume_inits=True the caller hands over a disposable list.
    The engine clears that list after preparing its own starting maps, even if later iterations fail.
    A: (n, 3, 3) or, with several models, the pose in every model's own frame (n, M, 3, 3); t: (n, 2) or (n, M, 2); z: (n,) starting model. Each iteration
    refines the pose in every model and puts the particle in the model that fits best.
    relax_ops: symmetry operators of the group the start map was solved in; for the first relax_iters iterations
    the local search also covers every symmetry-related copy of each pose (RELION's relaxed symmetry), so a
    particle can move to the copy that matches an asymmetric feature; a refinement started from a symmetric map
    otherwise stays symmetric. relax_register_res (A): the half-to-half registration of the relaxed copies compares
    only the shells coarser than this (the resolution the halves' common start was low-passed to: what they shared
    before they were refined apart); 0: every shell up to the current resolution.
    relax_more (with relax_ops): up to this many relaxed iterations beyond relax_iters, one at a time, while a half set
    has not settled on its copies (more than RELAX_MORE_FRAC of its particles changed copy in the last relaxed
    iteration). Each one adds an iteration (n_iter), so the C1 iterations after it stay as many.
    relax_loo (with relax_ops, one model, no helix; >= 2): from the second iteration each particle's copy is chosen
    first, scored at A S for every S of relax_ops against references made without its fold of the particles (this many
    random folds) - its own noise out of the reference - and the local search then refines about that copy alone.
    helical_registers (helical, one model): {"k", "rise", "twist", "vote"} - the helix relaxed to the k-multiple of its
    screw (helical's rise / twist are k x these): every iteration each segment is scored at its k registers (the screw
    moves by j subunits, helical.screw_move_poses) and takes the best - vote "filament": the one its filament's
    segments agree on (helical.register_vote), "segment": its own - and half 2 is moved to half 1's register
    (helical.screw_map) on the shells coarser than relax_register_res.
    global_at: iterations (1-based) before which every particle also gets an exhaustive orientation search at
    global_res (single model); a particle takes the global pose if it fits better than its current one.
    global_method "grid" (that search: every orientation of the grid over the whole band) or "beam"
    (fastsearch.beam_search: the grid screened at a coarse band, the best candidates refined coarse to fine with their
    shifts; every particle takes the pose found, so a start pose fitted to the old reference's noise is not favoured;
    "bounded", its earlier name, runs it too); global_low_weight: the beam search's weight of the band coarser than
    10 A in its final choice.
    settle_from (FAST_STEPS): the first iteration (1-based) whose pass may count as settled, so the step keeps its
    starting size until then (jobs.MAP_START_SETTLE: Refine3D from a map alone).
    step_min: the finest angular step (deg). step_min_auto (the min_step_deg setting "auto"): a pass at the finest step
    whose median pose posterior is narrower than STEP_MIN_AUTO_SD steps halves it once more, down to
    STEP_MIN_AUTO_FLOOR, if a pass is still to come; refine_particles.last_step_min records the step used and why. Not
    applied (recorded as not_applied) with several models, search limits, helical priors, limit_tilt, pose priors,
    anti_trap or step_scale: the posterior is measured after those limits and priors (or not at all with M > 1), which
    narrow it for reasons other than the data's precision. A string: auto asked for but not applied, the string says
    why (LocalRefine: refinecore.step_min_value).
    drop_frac: the worst-fitting fraction of particles (normalised fit, compared within defocus groups) is left out
    of the reconstructions; scores are recomputed every iteration, so particles can come back.
    rebalance: > 0 caps over-represented viewing directions at rebalance x the median direction in the
    reconstructions (preferred orientation).
    view_gamma / anti_trap (EXPERIMENTAL, Refine3D rebalance / anti_trap; both measured worse than off,
    docs/preferred-orientation.md): view_gamma > 0 weights each particle by rebalance.orientation_weights (median
    density / density) ** view_gamma in the reconstructions; anti_trap > 0 adds rebalance.OrientationPrior (alpha
    anti_trap, annealed to 0.2 x over the iterations, one model only) to every pose score of the search.
    soft (several models): every particle goes into every model weighted by its posterior probability over the
    models (each at its own pose there), as Scheres 2012; the temperature starts where the typical particle is ~60/40
    and falls to 1 over the first half of the iterations - 1 on the 3D score, which is half the log-likelihood, so a
    posterior tempered at T = 2 against the full likelihood, not the true posterior (posterior_scale). Off:
    each particle in its best model
    only. refine_particles.last_post holds the final posteriors (n, M).
    solvent_mask: "auto" - a solvent mask made from each model's current map every iteration once it is better than
    solvent_from_a (masking.auto_mask, noise from the half maps; a dynamic mask) - or a fixed mask (b^3
    tensor, or a list of one per model). It replaces the particle sphere for the FSC that sets the resolution and weights the references (then
    corrected by phase randomisation, as it is tight), for flattening the references' solvent, and for the final map:
    the references lose the solvent noise and keep more of the signal. refine_particles.last_masks holds the last
    one per model (None: the sphere), last_mask model 1's.
    pad: padding of the 3D spectra (None: refine_pad - 2 if the peak at pad 2 fits in 90 % of the free memory, else 1:
    box 512 in 16 GB; a fractional pad such as 1.5 may be given: Volume, REFINE_PADS). grid_correct: gridding
    correction of every volume (Volume; pads below 2 always have it). Out of GPU memory
    in an iteration (the start, any iteration, the last reconstruction), the iteration is done again from the state it
    started with one step down - the next pad of REFINE_PADS (pad 2 -> pad 1), then the packed particle store from the GPU to host RAM, then
    back-projection batches halved to OOM_MIN_BP - and logged; refine_particles.last_memory_fallback lists the steps
    (iteration, where, memory allowed, pad before, step; [] when none), and the merged final map is made on the CPU if
    the GPU has no room for it. The error reaches the caller only when no step is left.
    ewald (+1 / -1, 0 off): every reconstruction with the Ewald sphere's curvature corrected - each image inserted as
    its two single side bands on the sphere's caps (reconstruct.backproject's docstring), with marginalize at every
    support point. "both" (one model, hard poses, the last reconstruction to b / 2 - 1): the
    iterations flat, the last reconstruction made flat, +1 and -1, each measured (corrected FSC) in the last
    iteration's mask, and the best in the top band kept (ewald.compare); refine_particles.last_ewald = dict(report=
    ewald.compare's, curves={sign: FSC}); else None.
    marginalize (one model, hard poses): each particle is inserted at its this many best poses of the local search,
    weighted by their posterior (pose marginalisation; tempered at T = 2 against the full likelihood, as
    the 3D score is half of it - posterior_scale), instead of only at the best one; 0: off. The
    support is kept where it was scored (absolute rotations and shifts: the sub-pixel shift of the best pose does not
    move it), and the noise spectrum (the expected residual sum_k w_k |x - a m_k|^2) and the contrast scale (sum w a-numerator / sum w denominator) are its
    posterior moments; refine_particles.last_support holds it (A, t, w (n, K), mass: the retained share of the scored
    local posterior - of the evaluated grid only, not of all orientations).
    class_diff (RESEARCH, several models, no focus mask): each model's alignment / scoring reference per half = the
    models' mean in that half (weighted by its particles, FSC-weighted by the mean's half-set FSC) + the model's
    difference from it filtered by that difference's own half-set FSC (Wiener: 2 FSC / (1 + FSC)); the several-model
    references are otherwise the half maps unfiltered, whose noise - different in every model - enters every class
    comparison at every frequency (class3d.classify diff_filter).
    class_power (several models): "own" - each model's references as reconstructed; "match" - before every pose search
    and class choice each half's references are brought to one power per shell (the live models' geometric mean in
    that half; phases unchanged, nothing from the other half): a model whose map holds less power (fewer particles, or
    a mixture of states washed out) then no longer wins the low-contrast particles by its smaller power term, so the
    models are told apart by their structure. HeteroRefine sets it for helical classes.
    class_prior (several models): each particle's model by its best score plus half the log of the models' shares (the
    score is half the log-likelihood): the models' populations as their prior (Class3D's E-step has it); with soft
    models the same prior enters the posterior weights. From the second iteration (the first one's noise spectrum is
    a placeholder without scale).
    shared_pose (RESEARCH, several models; "" off): ONE local search per particle and iteration instead of one per
    model. "mean": the hypotheses around the particle's pose (its current model's) are scored against the models' mean
    reference (each half's own mean by its populations, FSC-weighted by the mean's half-set FSC; with a focus mask the
    composite); "class": against the particle's current model's reference. The shared_keep best rotations of that
    search are then scored in every model: shared_keep 1 - every model's score is the one at the search's best
    rotation and shift (the same pose for every model: no model gains by a search of its own); > 1 - the log-sum of the
    posterior over those rotations and the shift grid (pose_temperature's scale), and the pose is the best of them in
    the model chosen. Every model then holds that one pose. In relaxed iterations (relax_ops) the one search covers
    every symmetry-related copy. Not with helical models, two search stages (coarse), soft models or a global search
    (global_at).
    align_rule (several models; None: ALIGN_RES_RULE): the common alignment band - "worst", "best", "best_fsc",
    "near_best" as ALIGN_RES_RULE, or "mean" (with class_diff): the resolution of the models' mean (its two halves'
    FSC in the particle sphere, 0.143), since class_diff damps each model's difference by its own FSC.
    early_stop (several models; 0 off): the refinement ends after a pass at the finest step in which fewer than this
    share of the particles changed model and the median pose change is under half the step (no rescue, global search
    or relaxed iteration still to come); refine_particles.last_early_stop: the iteration it ended after, or None.
    class_labels0 (several models; None off): the start classes (n,), instead of z (True: z itself is them). The first pass's references are
    then those classes' half maps at the given poses (each half set its own, reconstructed before the first search -
    the alignment band from their FSC, class_diff with an FSC to filter by) instead of the start maps, the starting
    noise spectrum is the images' measured one (as noise_start), and with class_prior the first pass has the prior
    too. class_prior may be the K shares (a sequence) instead of True: the first pass's prior with class_labels0 (later
    passes: the classes' current shares, as with True).
    hold_classes N (several models, z given; 0 off): the first N passes search the poses and keep every particle in
    the model it was given. The first pass scores against the start maps - one map per model (no half sets: class_diff
    has no FSC to filter by), a placeholder noise spectrum and no populations as prior - so a small, noisier class
    loses particles there whatever the classes were made by.
    EXPERIMENTAL, all off by default:
    pose_fine f: the local grid subdivided f times inside the same bounds (rotations step / f apart, shifts ts / f;
    no sub-pixel parabola then: that needs the 3 x 3 grid). pose_window w: the local search's half-widths w x n_local
    x step (rotations) and w x ts (shifts), at the same spacing (points per side round(w n_local f) and round(w f)).
    soft_mass q (one model, hard model choice, not helical, no Ewald; replaces marginalize): each particle inserted
    at the fewest local hypotheses (at most soft_max) holding the share q of its scored local posterior, the kept
    weights renormalised to 1; the shifts of one rotation are one insertion (their phase ramps summed with the
    weights); noise spectrum and contrast scale are the support's posterior moments, as with marginalize.
    pose_temperature T (> 0): marginalisation / soft weights softmax(score x 2 / T) against the full likelihood (the
    score is half of it: T = 2 is the default, posterior_scale).
    soft_final N (one model, hard model choice, not helical, no Ewald): once the hard refinement ends (n_iter reached or
    converged), N more iterations at its last step whose E-steps keep the soft support (share soft_mass, else
    SOFT_FINAL_MASS; it replaces marginalize there); the final reconstruction, FSC and maps come from the last of them.
    soft_final 1 is the research's "frozen" arm (Part 4) run inside the refinement. refine_particles.last_soft_final:
    the iteration it started after, its step, the iterations and their seconds (None: not reached). Every run records the posterior mass (at that
    temperature) on the local grid's outer rotations and outer shifts per iteration (history "edge_mass").
    local_reg (one model): below solvent_from_a each half's reference is regularised region by region
    from that half's own statistics (localreg.local_regularise: band-pass components, the band's noise inside the
    mask from the FSC, local SNR in a window per band, gain 2 s / (1 + 2 s)) instead of the global FSC weight;
    local_reg_opts: its keyword arguments (window, power, kappa, noise, rho_max, gain; and here: mask_floor - the
    references' mask times floor + (1 - floor) x each region's signal fraction, the micelle's weight in the alignment
    -, mask_band - > 0: what that weight removes added back through a Gaussian low-pass with amplitude 1/2 at
    1 / (mask_band x res) (graded_reference) -, stats, noise_region). With ref_prior (stage "half") the
    gains are measured on the raw half and applied to the modified map, its SNR scaled by the modified map's
    per-shell weights. refine_particles.last_lr / last_lr_map: the last statistics and local resolution map (A).
    local_reg_heldout (with local_reg, one model, not helical): the local regularisation's power chosen each iteration
    and half by the likelihood of held-out particles of that half (heldout.py: a free set left out of the
    reconstructions, each free image's held-out sector left out of its search) among local_reg_heldout["powers"]
    (default heldout.POWERS), frozen once a half chose the same for local_reg_heldout["stable"] iterations (each half on its own), the
    free particles then back in every reconstruction (also before the run's last search when it is still open); keys
    frac / n_max: the free set's size, groups: each row's physical particle (default idx). Local searches only (no
    global or rescue searches); while the choice is open the particle-weight fit waits.
    refine_particles.last_heldout: the choices, their scores and the frozen powers (None: not run).
    membrane_auto (one model, not helical; Refine3D membrane "auto"): the first iteration whose resolution is finer
    than membrane_auto["at_a"] with a solvent mask measures, in each half's own map, how much of the mask holds
    density without signal at that resolution (localreg.half_evidence). A half whose value at membrane_auto["key"]
    reaches membrane_auto["threshold"] turns on membrane_auto["apply"] (only per-half settings: its graded alignment
    mask, mask_floor / mask_band, and its band, align_factor) for its own reference, search and insertion for the
    rest of the run; the other half's map never enters that decision. Halves with different bands are searched once
    each (refine_particles.last_align_bands: each half's alignment shell per iteration). "probe" measures and logs every eligible iteration without applying settings.
    refine_particles.last_membrane holds the decision (detected = either half, detected_halves, evidence per half,
    iteration, apply) or None without membrane_auto. Refine3D reports the settings used under membrane.applied.
    noise_groups (EXPERIMENTAL; one model, residual noise): (n,) group of every row (e.g. its micrograph): the local
    search weights each particle's shells by its group's residual noise spectrum, shrunk towards the global one with
    noise_group_prior particles' weight (the global and rescue searches keep the global spectrum).
    align_factor (EXPERIMENTAL): the alignment band's last shell 1.15 x align_factor x box / res + 3 (and the
    iterations' reconstruction band 1.3 x align_factor x box / res + 6) instead of align_factor 1.
    ref_prior (one model): a hook on the alignment references only, ref_prior(x, h, it, ctx) -> x', (x', fsc) or None
    (unchanged): x = half h's map (real b^3) about to become its reference - ctx["stage"] "half": the solved half map
    (before the uniform path's FSC weighting or the local regularisation). ctx: halves (both maps of
    that stage: per-shell statistics only, no voxel of the other half may enter x'), mask (the solvent mask in use, else
    the sphere), fsc (the images' FSC), res, apix, box_a, k_al. fsc: weight x' by sqrt(2 fsc / (1 + fsc)) instead of
    the images' FSC (uniform path; local_reg: the modified map's SNR gain). The reconstructions, their FSC and the resolution are never
    touched (denmod.reference_prior: density-modified references, Refine3D ref_denmod).
    subpixel: shifts between grid points, at most half a step away. At the centre of the 3 x 3 shift grid, a joint
    quadratic fit includes x/y coupling when its Hessian is negative definite. Otherwise the separate axis fits
    are used where each axis has an interior maximum. The grid step stops at a quarter pixel.
    iter_stats: also keep, per iteration, every model's FSC curve and every particle's angular change (deg, in its
    model), shift change (A) and fit: refine_particles.last_iters = dict(fsc=[[curve per model] per iteration],
    angle / shift / fit=[(n,) float16 per iteration]) - how far poses still move, which particles keep jumping.
    particle_scale: a contrast scale a_i per particle (RELION's scale correction is per
    group): the model of a particle is a_i x its CTF-weighted projection - ice thickness and dose change the contrast -
    used in the pose search (a_i cross - a_i^2 power / 2) and the reconstruction (a_i x, a_i^2 CTF^2), re-estimated
    every iteration at the best pose (noise-weighted least squares over the alignment band; median 1, 0.2 - 5).
    Every scoring route uses the same fixed a_i: the local search, the global search and its current-pose score, the
    rescue's search and polishing of current and found poses, and the helical prior search, register and polarity
    scores (score_poses / global_search particle_scales) - one model, so their scores compare.
    refine_particles.last_scale holds it.
    particle_weights (one model): from the first iteration whose resolution is finer than particle_weights_from_a, every
    reconstruction (and the next pose search) uses a relative B-factor per particle, fitted at its current pose against
    the map of the other quarter of its own half set and shrunk toward the population (pweights.fit): the envelope
    exp(-B |k|^2 / 4) on its CTF (clf.ctf_p's B column, put back at the end). refine_particles.last_pweights: the last
    fit's B per row and every fit's summary (None when off or never reached).
    wiener: > 0 - the half reconstructions regularised by the previous iteration's FSC (Wiener / MAP, RELION's tau2 with
    this fudge factor; _regularise_solve), and the references then used as they are (they hold the FSC weighting);
    0 - a fixed 2 % of the shell's mean weight, references and the final map weighted by sqrt(2 FSC / (1 + FSC)).
    regulariser: "fixed" (above), the only one (a Wiener term measured from both halves' voxels, "sampling", was
    removed: it reached the alignment references - ValueError).
    max_angle (deg) / max_shift (A) (one model; local refinement, e.g. focused on a masked region): only poses within
    this angle of limit_A (n, 3, 3) and shifts within this distance of limit_t (n, 2) (default: the starting poses) are
    searched - local searches with hard limits.
    limit_tilt (deg; RELION's --limit_tilt, 0 off), or a viewlimit.ViewLimit (its own two edges): only viewing
    directions in a band are searched - X > 0 the side views, tilt in [X, 180 - X]; X < 0 the top and bottom views,
    tilt <= |X| or >= 180 - |X| (tilt_inside; cos tilt = A[2, 2], RELION's second Euler angle), in every model's frame,
    a pose inside when any copy in the point group (sym; helical: its group about the axis) is. Every search keeps to
    it: the global and rescue grids lose their rows outside, refined while few are left (global_grid refine), the
    rescue's polishing, the local search (marginalisation, two-stage, relaxed-symmetry copies), the helical search within
    the priors and the polarity flips score hypotheses outside at -inf (a row the limit alone would empty keeps its
    scores: _mask_keep). A starting pose outside is first moved to the nearest allowed view (snap_tilt: rot and psi
    kept), before max_angle's cone and PosePrior are centred; with one model, not helical, no max_angle and no global
    search at iteration 1, the moved ones are searched again over the allowed views in the first iteration (kept when
    they fit better than at the edge); a pose found outside later (symmetry relaxation) is moved back before the next
    search. Helical: refused only when no tilt of 90 +- helical tilt range is allowed. refine_particles.
    last_search_limits: the record (viewlimit.ViewLimit.record + snapped, searched_again(_took), moved_back,
    end_outside; None when off).
    shift_per_deg: shift step per degree of angular step (A; default: half a pixel per 1.5 deg, at least half a pixel);
    for a focused region of radius r, r pi / 180 (a turn of one step moves its edge by one shift step).
    helical (one model): a helical.HelicalRefine - the screw symmetry imposed on each half map after every solve (and
    on the start), cylinder masks (the references: over the whole box; the FSC and the final maps: tapered beyond the
    central z_percentage; they replace solvent_mask and the sphere), the poses kept within the tilt / psi priors and
    the shift across the axis, shifts along it wrapped into +-rise / 2, per-filament polarity voting, a search within
    the priors (rot over 360, both polarities) instead of the whole-sphere one at global_at, rise / twist refined every
    iteration within the run's bounds (helical.py's module docstring). No rescue searches, no local regularisation.
    refine_particles.last_helical holds it with its per-iteration history.
    prior (one model): a PosePrior or its keyword arguments (sigma_deg, sigma_a, recentre_rot, recentre_shift) -
    Gaussian priors on the orientation and shift about the starting poses (or the poses at the start of each
    iteration, which then also re-centres max_angle / max_shift) added to every local-search score.
    noise_keys (n,): each row's physical particle (rows of symmetry copies that read images of their own, LocalRefine
    height_defocus: the same key), ref_prior's noise groups split by it (refdenmod.group_of); None: idx.
    ref_level_window (b^3, a fixed mask: LocalRefine's focus): the window ref_prior's noise level is read in (the two
    halves' FSC in it, one number per shell; denmod.reference_prior), instead of the particle sphere.
    solvent_within (with solvent_mask="auto"): every dynamic mask is multiplied by this (b^3) mask, and it is the mask
    while the resolution is coarser than solvent_from_a (a focused refinement's dynamic mask stays in its region).
    mask_tighten (with solvent_mask="auto"): how the dynamic mask follows the resolution (masking.tighten_settings:
    "off" as always - low-pass 1.5 x res at least 8 A, at most a quarter of the box but never below 15 A: masking.lowpass_for, 3 A of ones, a 6 A edge; "edges", "peak" (cryoSPARC's dynamic
    mask), "peak_edges"). Every iteration's dynamic mask is in the history ("mask": per model its volume a3 (A^3, the
    sum of its values) and the low-pass, edges and threshold it was made with).
    mask_grow (with solvent_mask="auto", mask_tighten "off", no solvent_within, not helical; None: mask_grow_on(), on
    unless CELERIS_MASK_GROW=0 - no job setting): when the dynamic mask's 0.143 crossing is decided by the mask
    correction (rule 2's unmasked fallback, or the randomised-phase FSC >= F_R_CROSS at the first shell below 0.143)
    and the bias shows (f_r > f_m one shell below k_r: _mask_bias > BIAS_MIN; a mask small against the box, noise on
    the particle), the auto mask is made again with extend_a + MASK_GROW_STEP_A, + 2 steps ... (at most
    MASK_GROW_MAX_A more) and the first extension whose crossing the correction does not decide is the iteration's
    mask (references and each half's reference mask, FSC, band, weights, the final map's mask); the history's mask
    record then has grown_a, and "grow" (bias, tried, grown_a) whenever the crossing was decided. When no extension
    qualifies the mask and its curve are as made and the model is not tried again in this run. Otherwise the mask,
    its curve and the memory in use are as before (the average and difference are made again only for the trials).
    mask_tighten modes other than "off" are not grown (their masks are meant tighter; not measured together).
    EMPIAR-10250 haemoglobin (64 kDa, box 214 A): numbers at MASK_GROW_STEP_A.
    noise_start: the first iteration's noise spectrum from the images (noise_spectrum), not ones; noise_model "white" keeps
    its ones. Later iterations use the residual spectrum either way. refine_particles.last_noise_start holds the
    estimate and, against it, the first iteration's residual spectrum (None when off).
    seed_starts (one helical model with lock_iters, a cylinder or lattice start): more start poses ((n, 3, 3) each) for
    the same start map. A and each of them run through the joined iterations alone (iteration 0 to lock_iters, from the
    same state and random generators: each trial is exactly the start of a run from that start); the one whose
    particles fit best (mean normalised fit of the best pose in the last joined pass, the score drop_frac uses) goes
    on from where its trial ended, the others are dropped (histories as from that start alone).
    refine_particles.last_seed_trials: per start (A first) its fit, the merged map of its last joined iteration (host)
    and chosen; None without seed_starts.
    anneal_basins (one model, hard model choice, not helical, no Ewald, no search limits; off by default): annealed
    multi-basin marginalisation - an int (the first that many iterations), True, or a dict over annealmarg.DEFAULTS.
    Before the local search of each of its iterations every particle gets the k best distinct poses of the beam
    global search over all orientations and a wide shift range plus its current pose (fastsearch.basin_candidates;
    each half set against its own reference), with weights exp(2 (l - l_max) / T) at the iteration's temperature
    (annealmarg.basin_weights; T falls from t_start to t_end = 2, the local marginalisation's). The particle's pose
    becomes its best candidate and is refined by the local search as always; the next back-projection inserts the
    particle there (its local support, with marginalize) with that candidate's weight and at every other candidate
    with its weight (weights under prune left out), so the next references are the M-step of a posterior with several
    modes and no particle commits to one basin while the references are still coarse. Later iterations are unchanged.
    The noise spectrum and contrast scales stay the local search's (the best candidate's). refine_particles.last_anneal:
    per annealed iteration its temperature, band, seconds and the weights' statistics.
    active_set (one model, hard model choice, not helical, no Ewald, no search limits or pose priors; off by default):
    a share in (0, 1), True, or a dict over activeset.DEFAULTS (activeset.py's docstring). After the first pass at the
    finest step, where two or more passes over every particle could follow (n_iter), a probe searches one block of a
    random partition of the particles; the others keep their pose, scored support, contrast scale and fit, and the
    noise spectra and the median of the contrast scales stay those of the last full pass. The half maps' accumulators
    are kept between the reconstructions (on the host) and the one after the probe takes out the insertions that
    changed and puts in the new ones (activeset.delta). The half maps' FSC in one mask and band before and after the
    probe, scaled to all particles, decides: above `gain` the other particles are searched too (the rest of the pass)
    and another probe follows, for at most as many passes as n_iter left; else the hard refinement ends (a soft final
    iteration follows as always). Any iteration with a global search, rescue or annealed search covers every particle.
    refine_particles.last_active: the probes' judgements, the passes and the reconstructions' insertions.
    Returns (maps (M, b, b, b), A (n, 3, 3), t (n, 2) in the chosen model, z, fsc (M, shells), resolutions (M,),
    half Volumes [[h0, h1] per model]); maps are multiplied by the solvent mask (the sphere / a helix's cylinder
    without one). refine_particles.last_maps_nomask (per model, host) holds the same maps before the solvent mask -
    in the particle sphere (a helix: its cylinder) only, as Reconstruct's map_nomask - for the map_nomask files.
    coarse_sample (one model, no helical symmetry, search limits, priors, noise groups, seed starts or held-out power
    choice; sets of more than twice the sample): the iterations before coarse_until (1-based; 0: the last rescue iteration, without
    rescues settle_from) search and reconstruct from a random sample of this many particles only; the others keep
    their starting poses (the search before this call) until that iteration, whose rescue and local search cover
    every particle (_coarse_sample_run; the gold-standard split is the one without the option)."""
    _check_membrane_auto(membrane_auto)
    if int(coarse_sample or 0) > 0 and not _coarse_rows:
        return _coarse_sample_run(dict(locals()))
    from .masking import tighten_mode
    mask_tighten = tighten_mode(mask_tighten)       # an unknown mode fails here, not after the first iterations
    if mask_grow is None:
        mask_grow = mask_grow_on()
    if global_method == "bounded":                  # the beam search's earlier name (jobs, scripts and calls before)
        global_method = "beam"
    if global_method not in ("grid", "beam"):
        raise ValueError(f"global_method {global_method!r}: 'grid' or 'beam'")
    if mask_tighten != "off" and isinstance(solvent_mask, str):
        log(f"[3d] dynamic mask tightening: {mask_tighten}")
    dev = clf.dev
    box_a, diam = clf.box_a, clf.p.diameter_a
    b = box or clf.bmax
    refine_particles.last_lr = refine_particles.last_lr_map = None
    refine_particles.last_smallest_oom = None    # (set when out of memory at the smallest footprint ends the call)

    lr_report = None
    refine_particles.last_active_status = None
    reg_keep_ = normaliser_ops(relax_ops, sym) if relax_ops is not None and len(relax_ops) > 1 else None
    # the last shell the half-to-half symmetry registration (relax_ops) compared - an agreement it maximised, so a
    # half-set check of the result must not count those shells (jobs.focus_shared_shell); 0: no registration ran
    refine_particles.last_relax_kmax = 0.0
    refine_particles.last_cross_rescue = None      # (rescue_cross) per rescue: rows moved, the class found, the gain
    refine_particles.last_early_stop = None        # (early_stop) the iteration the refinement ended after
    refine_particles.last_shared_pose = None       # (shared_pose) per iteration: mode, rotations kept, seconds
    refine_particles.last_class_power = dict(mode=class_power, passes=0)    # passes: reference builds matched
    refine_particles.last_helical_registers = None
    refine_particles.last_maps_nomask = None     # (set with the final maps: a failed call leaves none behind)
    # membrane "auto": decided once, from the job's own half maps (below, before the references of that iteration)
    mem_ = None if membrane_auto is None else dict(membrane_auto, pending=True, trace=[])
    # each half's band factor (align_factor): the alignment band and the iterations' reconstruction band of that half.
    # The same for both but where membrane_auto's decision differs between the halves (each half then searches and
    # is inserted in its own band: the local search then runs once per half)
    align_h = [float(align_factor), float(align_factor)]
    k_al_h = [None, None]       # each half's alignment band (last shell) in this iteration
    refine_particles.last_align_bands = []      # ... per iteration, as the references and the search used it
    est_half = [None]           # (two bands) the half whose pass the local search is running (None: both at once)
    refine_particles.last_membrane = None if mem_ is None else dict(
        detected=None, why=f"not measured: the refinement never reached {mem_.get('at_a', 0):g} A with a solvent mask")
    prof = _Prof()                                   # CELERIS_PROFILE_3D=1: section times per iteration
    if str(regulariser or "fixed").lower() != "fixed":
        raise ValueError(f"regulariser {regulariser!r}: only 'fixed' (the sampling-aware Wiener term, measured from both "
                         f"halves, was removed)")
    refine_particles.last_profile = []
    refine_particles.last_graded_band = 0            # graded references built with local_reg_opts mask_band > 0
    # per iteration and model: the shells where the alignment references agreed beyond their halves (RefShare,
    # validation.ref_shared_shells), the band checked and both curves - the half-set record's run_shared
    refine_particles.last_ref_shared = ref_share = []
    # ... and every call's since the job began (refinecore.run_shared_reset): a job with several calls (symmetry
    # fallback, relaxed passes, per-class refinements) reports them all
    if not hasattr(refine_particles, "ref_shared_runs"):
        refine_particles.ref_shared_runs = []
    call_ = refine_particles.ref_share_call = getattr(refine_particles, "ref_share_call", 0) + 1
    if prof.on:
        gpu.reset_peak_memory_stats(dev)
    n = len(idx)
    if consume_inits and not isinstance(inits, list):
        raise TypeError("consume_inits requires a disposable list of starting maps")
    inits = inits if isinstance(inits, (list, tuple)) else [inits]
    bp_n = backprojection_batch(b, dev)
    M = len(inits)
    cp_shares_ = None               # (class_prior as K shares: the first pass's prior with class_labels0)
    if class_prior is not None and not isinstance(class_prior, (bool, int)):
        cp_shares_ = torch.as_tensor(class_prior, dtype=torch.float32).flatten()
        if len(cp_shares_) != len(inits) or bool((cp_shares_ < 0).any()) or float(cp_shares_.sum()) <= 0:
            raise ValueError(f"class_prior: True / False or one share per model ({len(inits)}), none negative")
        cp_shares_ = cp_shares_ / cp_shares_.sum()
        class_prior = True
    if class_labels0 is not None:
        if len(inits) < 2:
            raise ValueError("class_labels0: needs several models")
        if class_labels0 is True:       # (a harness cannot hand over the labels: z, as the job gives it)
            if z is None:
                raise ValueError("class_labels0 True: the start classes are z, which was not given")
            class_labels0 = z
        z = torch.as_tensor(class_labels0).long()
        if z.shape != (len(idx),) or int(z.min()) < 0 or int(z.max()) >= len(inits):
            raise ValueError(f"class_labels0: one model (0 .. {len(inits) - 1}) per particle")
        noise_start = True
    z0_given_ = z is not None       # (hold_classes: the classes were given)
    z = torch.zeros(n, dtype=torch.long, device=dev) if z is None else z.clone().to(dev).long()
    ops = symmetry_ops(sym).to(dev)
    g_ops = ops if SYM_GLOBAL and len(ops) > 1 else None     # global / rescue searches over one asymmetric unit
    if half is None:
        half = torch.randperm(n, generator=torch.Generator().manual_seed(1)) % 2
    half = torch.as_tensor(half).long().cpu()
    # (local_reg_heldout) the free set: particles of each half left out of its reconstructions while local_reg's power
    # is chosen by their likelihood (heldout.py); each free image's search does not read its held-out sector
    free_rows = fhold_ = lr_ho_ = ho_sig_ = None
    ho_res_ = {}                            # (local_reg_heldout) per device: each half's residual power and counts
    import threading as _thr
    ho_lock_ = _thr.Lock()
    refine_particles.last_heldout = None
    refine_particles.last_heldout_inserted = []     # (iteration, free rows in its reconstruction, free rows)
    refine_particles.last_free = None               # (the free set's rows, when there was one)
    refine_particles.last_heldout_groups = []       # (iteration, free rows in its in-pass noise groups)
    refine_particles.last_heldout_inserted_halves = []   # (iteration, [free rows of half 1, half 2 in its reconstruction], [free rows])
    if local_reg_heldout is not None and local_reg_heldout is not False and local_reg and len(inits) == 1 \
            and helical is None:
        from . import heldout as ho_
        cfg_ = dict(local_reg_heldout) if isinstance(local_reg_heldout, dict) else {}
        if rescue_frac > 0 or tuple(rescue_at) or tuple(global_at) or tuple(late_rescue):
            raise ValueError("local_reg_heldout: local searches only (the rescue and global searches read the held-out "
                             "sectors)")
        grp_ho_ = cfg_.get("groups")
        grp_ho_ = idx.cpu() if grp_ho_ is None else torch.as_tensor(np.asarray(grp_ho_, np.int64))
        if len(grp_ho_) != n:
            raise ValueError(f"local_reg_heldout groups: {len(grp_ho_)} values for {n} rows")
        free_rows = ho_.select_free(grp_ho_, half, float(cfg_.get("frac", ho_.FREE_FRAC)),
                                    int(cfg_.get("n_max", ho_.FREE_MAX)))
        if int((free_rows & (half == 0)).sum()) and int((free_rows & (half == 1)).sum()):
            fhold_ = fhold0_ = ho_.HoldOut(grp_ho_, free_rows, b)
            free0_ = free_rows.clone()
            refine_particles.last_free = free0_.clone()
            lr_ho_ = ho_.PowerChoice(cfg_.get("powers", ho_.POWERS), int(cfg_.get("stable", ho_.STABLE)))
            # every read of a free image (any search, fit or noise estimate) without its held-out sector while the
            # choice is open: one place for every reader (heldout.HeldOutImages; the scorer reads clf.raw)
            clf = ho_.HeldOutImages(clf, idx, fhold0_, lambda: fhold_ is not None)
            log(f"[3d] local_reg power chosen by held-out particles among {list(lr_ho_.powers)}: "
                f"{int((free_rows & (half == 0)).sum())} / {int((free_rows & (half == 1)).sum())} rows of the half "
                f"sets left out of the reconstructions until the choice holds for {lr_ho_.stable} iterations")
        else:
            free_rows = None
            log("[3d] local_reg power not chosen by held-out particles: too few particles in a half set")
    def release_free(halves):
        """(local_reg_heldout) the free particles of these halves back in (their choice is frozen): each half on its
        own, nothing of the other half read - the other half's free particles stay out until its own choice is frozen."""
        nonlocal free_rows, fhold_
        if free_rows is None:
            return
        fr_ = free_rows.clone()
        for h_ in halves:
            fr_ &= (half != h_)
        free_rows = fr_ if bool(fr_.any()) else None
        fhold_ = None if free_rows is None else fhold0_
        fhold0_.set_active(torch.zeros_like(free0_) if free_rows is None else free_rows)

    lr_its = tuple(int(x) for x in late_rescue)          # late rescues (1-based iterations)
    lr_frac = min(1.0, max(0.0, float(late_rescue_frac)))
    cr_ = int(_coarse_rows or 0)            # (coarse_sample) rows [0, cr_) are the sample (_coarse_sample_run)

    def cs_e(it_):
        """The rows [0, n_e) the E-step of iteration it_ (0-based) searches: the sample before coarse_until."""
        return cr_ if (cr_ and it_ + 1 < coarse_until) else n
    bp_rows = n                             # the rows [0, bp_rows) the next back-projection inserts
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    ph = TWO_PI / box_a
    mask = sphere_mask(b, diam / 2 / (box_a / b), 3.0, dev)
    A, t = A.clone().to(dev).float(), t.clone().to(dev).float()
    if A.dim() == 3:
        A = A[:, None].expand(n, M, 3, 3).contiguous()
    if t.dim() == 2:
        t = t[:, None].expand(n, M, 2).contiguous()
    ew_both = isinstance(ewald, str) and ewald.strip().lower() == "both"
    refine_particles.last_ewald = None
    refine_particles.last_ewald_flat = set()    # insertion paths that put images in flat although ewald was set
    if ew_both:                 # the iterations flat; the last reconstruction tries both signs (below)
        ewald = 0.0
        why_not = ("several models" if M > 1 or soft else "marginalize (the last reconstruction's three arms are made "
                   "at hard poses)" if marginalize > 1
                   else "a Wiener refinement (its last reconstruction stays in the iterations' band)"
                   if not (FINAL_TO_NYQUIST and not wiener) else
                   "a helical refinement (the three reconstructions are not screw-symmetrised)" if helical is not None
                   else "")
        if why_not:
            log(f"[3d] Ewald sphere correction both: not with {why_not}: flat")
            ew_both = False
        else:
            log("[3d] Ewald sphere correction both: the iterations flat, the last reconstruction made flat, +1 and -1 "
                "and the best kept (corrected masked FSC in the top band)")
    ewald = float(ewald or 0.0)
    if ewald:
        log(f"[3d] Ewald sphere correction: side bands at {'+' if ewald > 0 else '-'}lambda k^2 / 2"
            + (f" (marginalize {marginalize}: every support point's two side bands)" if marginalize > 1 else ""))
    # helical: one HelicalRefine per model (its own rise / twist / point group / radii); the per-segment data (psi
    # priors, filaments, track, ranges, priors, class unit) are the first one's
    hels = None if helical is None else (list(helical) if isinstance(helical, (list, tuple)) else [helical])
    hel = None if hels is None else hels[0]
    refine_particles.last_helical = hel
    refine_particles.last_helicals = hels
    shared_pose = str(shared_pose or "")
    if shared_pose not in ("", "mean", "class"):
        raise ValueError(f"shared_pose {shared_pose!r}: '', 'mean' or 'class'")
    if shared_pose:
        no_ = [w_ for w_, c_ in (("one model", M == 1), ("helical models", hel is not None),
                                 ("two search stages (coarse)", coarse > 0), ("soft models", bool(soft)),
                                 ("a global search (global_at)", bool(tuple(global_at or ())))) if c_]
        if no_:
            raise ValueError(f"shared_pose: not with {', '.join(no_)}")
        if int(shared_keep) < 1:
            raise ValueError(f"shared_keep {shared_keep!r}: 1 or more")
    if class_power not in ("own", "match"):
        raise ValueError(f"class_power {class_power!r}: 'own' or 'match'")
    if align_rule not in (None, "worst", "best", "best_fsc", "near_best", "mean"):
        raise ValueError(f"align_rule {align_rule!r}: worst, best, best_fsc, near_best or mean")
    if class_power == "match" and M > 1:
        log("[3d] class references: each half's references brought to one power per shell before every pose search "
            "and class choice")
    if align_rule == "mean" and not (class_diff and M > 1):
        raise ValueError("align_rule mean: needs class_diff and several models")
    if int(hold_classes or 0) < 0 or (hold_classes and (M == 1 or not z0_given_)):
        raise ValueError(f"hold_classes {hold_classes!r}: 0 or more passes, with several models and their classes (z)")
    if early_stop and not 0 < float(early_stop) < 1:
        raise ValueError(f"early_stop {early_stop!r}: a share of the particles between 0 and 1 (0: off)")
    hel_gp = hel_tref = hel_nb = hel_track = hel_fil = None
    hel_folds = None                 # helical_registers loo: each segment's fold (by filament)
    hel_pw, hel_pc = False, None
    hel_masks = None
    if hel is not None:
        from . import helical as hx
        if len(hels) != M:
            raise ValueError(f"helical refinement of {M} models needs {M} HelicalRefine (got {len(hels)})")
        hel_masks = [hx.helical_masks(b, box_a / b, h_.outer_a, h_.inner_a, h_.z_percentage, dev) for h_ in hels]
        mask = hel_masks[0][0]
        solvent_mask = hel_masks[0][1] if M == 1 else [hm_[1] for hm_ in hel_masks]
        if local_reg or rescue_frac > 0 or lr_its:
            log("[helical] no local regularisation or rescue searches in helical refinement")
        local_reg, rescue_frac, lr_its = False, 0.0, ()
        if M > 1 and (hel.register or hel.smooth):
            log("[helical] register and neighbour-centred priors are for one model: off in helical classification")
            hel.register = hel.smooth = False
        if hel.psi_prior is not None:
            hel_gp = hx.prior_direction(np.asarray(hel.psi_prior), dev)
        n_snap = 0
        for m_ in range(M):
            A0_, ns_ = hx.snap_to_priors(A[:, m_], hel.psi_prior, hel.tilt_range_deg, hel.psi_range_deg)
            A[:, m_] = A0_.to(dev)
            n_snap = max(n_snap, ns_)
        hel_tref = t[:, 0].clone()
        # neighbours along each filament (register candidates, smoothness priors); prior weight as PosePrior's
        if hel.filament is not None and hel.track is not None and (hel.register or hel.smooth):
            hel_nb = torch.as_tensor(hx.neighbour_table(hel.filament, hel.track, 2, float(getattr(hel, "step_a", 0) or 0)),
                                     device=dev)
            hel_track = torch.as_tensor(np.asarray(hel.track, np.float64), dtype=torch.float32, device=dev)
            hel_fil = torch.as_tensor(np.unique(np.asarray(hel.filament), return_inverse=True)[1].reshape(-1), device=dev)
        hel_pw = hel.sigma_tilt_deg > 0 or hel.sigma_psi_deg > 0 or hel.sigma_perp_a > 0 or (
            hel.smooth and hel.sigma_phase_deg > 0 and hel_nb is not None)
        r_px_ = (1.5 if clf.p.image_mask_a else 1.0) * clf.radius_a / (box_a / b)
        hel_w = 1.0 / (2.0 * min(1.0, math.pi * r_px_ * r_px_ / (b * b)))
        for m_, h_ in enumerate(hels):
            log(f"[helical] {f'class {m_ + 1}: ' if M > 1 else ''}rise {h_.rise_a:.4f} A, twist {h_.twist_deg:.4f} deg, "
                f"{h_.sym} about the axis, outer diameter {2 * (h_.outer_a or 0.45 * box_a):.0f} A")
        log(f"[helical] priors: tilt 90 +- {hel.tilt_range_deg:g} deg" + (
            f", psi +- {hel.psi_range_deg:g} deg" if hel_gp is not None else "")
            + f", across the axis +- {hel.perp_range_a:g} A; {n_snap} of {n} poses moved into them"
            + (f"; classes per {hel.class_unit}" + (f" ({hel.class_window_a:g} A)" if hel.class_unit == "window" else "")
               if M > 1 and hel.filament is not None else ""))
    # the FSC's sphere without a solvent mask (corrected): wider than the particle's, never its cut edge
    def initial_fsc_mask(diameter: float) -> torch.Tensor | None:
        # For fixed and dynamic masks the wider sphere is only a fallback.
        if hel is not None:
            return mask
        return fsc_sphere(b, diameter, box_a / b, dev) if solvent_mask is None else None

    fmask = initial_fsc_mask(diam)

    def fallback_mask() -> torch.Tensor | None:
        nonlocal fmask
        if fmask is None:
            fmask = fsc_sphere(b, env, box_a / b, dev)
        return fmask

    trials = None                   # seed_starts: every start through the joined iterations, the best goes on
    refine_particles.last_seed_trials = None
    if seed_starts:
        if hel is None or M != 1 or not hels[0].lock_iters or hels[0].lock_iters >= n_iter:
            raise ValueError("seed_starts are for one helical model whose lock_iters are below n_iter")
        starts_ = [A[:, 0].clone().cpu()]
        for S_ in seed_starts:
            S_ = torch.as_tensor(S_).float()
            if tuple(S_.shape) != (n, 3, 3):
                raise ValueError(f"a seed start holds {tuple(S_.shape)} poses, not ({n}, 3, 3)")
            S_, _ = hx.snap_to_priors(S_.to(dev), hel.psi_prior, hel.tilt_range_deg, hel.psi_range_deg)
            starts_.append(S_.float().cpu())
        trials = dict(end=int(hels[0].lock_iters), starts=starts_, k=0, done=[], base=None, chosen=None)
        log(f"[helical] {len(starts_)} starts, each through the {trials['end']} joined iterations alone; the one whose "
            "segments fit best goes on")

    def hel_ref_mask(m):
        """The mask of model m's references and final map: its helical cylinder (else the solvent mask / sphere)."""
        if hel is not None:
            return hel_masks[m][0]
        return mask if cur_masks[m] is None else cur_masks[m]

    def ref_mask(m, h):
        """The mask of half h's alignment reference of model m: that half's own dynamic mask when one was made this
        iteration (REF_MASK_SOFT_RES), else hel_ref_mask(m)."""
        if hel is None and ref_masks[m] is not None:
            return ref_masks[m][h]
        return hel_ref_mask(m)

    def hel_impose(m, search: bool, joined: bool = False):
        """The screw symmetry imposed on both halves of model m (Volumes, solved); with search, each half's rise /
        twist refined first on its own unsymmetrised map - in the joined iterations (joined: the halves aligned to
        their mean and are averaged after this) once on the mean of the two, both halves given the result. The last
        reconstruction (to b / 2 - 1): no search, the reported maps' oversampling (helical.SLAB_UP_FINAL)."""
        out = []
        hm = hels[m]
        search = search and not final_rec[0]
        rb_, tb_ = hm.bounds()          # (the whole run's bounds: RELION's helical_rise_min / _max, twist_min / _max)
        if search and joined:
            r_ = 0.5 * (vols[m][0].real() + vols[m][1].real())
            rs = hx.refine_symmetry(r_, box_a / b, *hx.mean_symmetry(hm.halves_sym), hm.sym, hm.inner_a,
                                    hm.outer_a or None, hm.search_rise_frac, hm.search_twist_deg,
                                    rise_bounds=rb_, twist_bounds=tb_)
            del r_
            hm.halves_sym = [(rs["rise_a"], rs["twist_deg"])] * 2
            out = [rs, dict(seconds=0.0, at_bound=[])]
        for h, v in enumerate(vols[m]):
            r_ = v.real()
            # The screw average reads only the real map and replaces this
            # spectrum. Free it before allocating the oversampled slab.
            v.ft = None
            if search and not joined:
                rs = hx.refine_symmetry(r_, box_a / b, *hm.halves_sym[h], hm.sym, hm.inner_a,
                                        hm.outer_a or None, hm.search_rise_frac, hm.search_twist_deg,
                                        rise_bounds=rb_, twist_bounds=tb_)
                hm.halves_sym[h] = (rs["rise_a"], rs["twist_deg"])
                out.append(rs)
            # (Dn: about the 2-fold nearest x at z = 0, found again on each half every time - the map drifts; the
            # last pass, with noise to b / 2 - 1, keeps the last iteration's axis)
            ax_ = hm.dihedral_axes[h] if final_rec[0] and hm.dihedral_axes[h] is not None else "find"
            v.set_real(hx.symmetrize_reported(r_, box_a / b, *hm.halves_sym[h], hm.sym, hm.z_percentage,
                                              final=final_rec[0], log=log, outer_a=None, dihedral_axis=ax_))
            if hx.symmetrize_helical.last_dihedral_axis is not None:
                hm.dihedral_axes[h] = hx.symmetrize_helical.last_dihedral_axis
            del r_
        if search:
            (r1, w1), (r2, w2) = hm.halves_sym
            at_ = sorted(set(out[0].get("at_bound", [])) | set(out[1].get("at_bound", [])))
            log(f"[helical] {f'class {m + 1} ' if M > 1 else ''}symmetry {'of the joined halves' if joined else 'per half'}: rise {r1:.4f} / {r2:.4f} A, twist "
                f"{w1:.4f} / {w2:.4f} deg (halves differ {abs(r1 - r2):.4f} A, {abs(w1 - w2):.4f} deg; searched "
                f"+-{100 * hm.search_rise_frac:g} % / +-{hm.search_twist_deg:g} deg about the last values within "
                f"{rb_[0]:.3f} - {rb_[1]:.3f} A, {tb_[0]:.2f} - {tb_[1]:.2f} deg; "
                f"{out[0]['seconds'] + out[1]['seconds']:.1f} s)" + (f"; at the bound: {', '.join(at_)}" if at_ else ""))
            # the last AT_BOUND_LAST searches' bounds (jobs.search_warnings warns): a search pressing on a bound
            # alternates on and just off it (EMPIAR-13411 from 86 deg: 12 of 20 iterations on, the last one off)
            hm.bound_recent = (list(getattr(hm, "bound_recent", None) or []) + [at_])[-hx.AT_BOUND_LAST:]
            hm.at_bound = sorted(set().union(*map(set, hm.bound_recent)))
    ar_n = torch.arange(n, device=dev)
    # limit_tilt: the views searched (viewlimit.py). A number is RELION's --limit_tilt in the refinement's point group
    # (helical: its group about the axis); starting poses outside move to the nearest allowed view before the local
    # limits (max_angle's cone, PosePrior) are centred on them
    tl_ = limit_tilt if _is_limit(limit_tilt) else float(limit_tilt or 0.0)
    refine_particles.last_search_limits = None
    refine_particles.last_start_A = None
    tl_research = tl_prefer = None
    if tl_:
        from .viewlimit import ViewLimit
        if not _is_limit(tl_):
            tl_ = ViewLimit.of(tilt_limit_check(tl_), hels[0].sym if hel is not None else sym)
        tl_.to(dev)
        if hel is not None and not tl_.overlaps(90.0 - hel.tilt_range_deg, 90.0 + hel.tilt_range_deg):
            raise ValueError(f"the view limit ({tl_.describe()}) leaves no tilt within the helical tilt range 90 +- "
                             f"{hel.tilt_range_deg:g} deg: widen one of them")
        tl_prefer = None if hel is None else (90.0 - hel.tilt_range_deg, 90.0 + hel.tilt_range_deg)
        moved_ = torch.zeros(n, dtype=torch.bool)
        for m_ in range(M):
            A_, mv_ = tl_.snap(A[:, m_], prefer=tl_prefer)
            A[:, m_] = A_.to(dev)
            moved_ |= mv_.cpu()
        n_snap_ = int(moved_.sum())
        refine_particles.last_start_A = A[:, 0].clone().cpu() if n_snap_ else None   # (LocalRefine's angle change)
        again_ = M == 1 and hel is None and n_snap_ > 0 and 1 not in tuple(global_at) and max_angle is None
        tl_research = torch.nonzero(moved_).squeeze(1) if again_ else None
        refine_particles.last_search_limits = dict(
            tl_.record(), snapped=n_snap_, snapped_share=round(n_snap_ / max(1, n), 4),
            searched_again=int(n_snap_ if again_ else 0), searched_again_took=0, moved_back=0)
        log(f"[3d] view directions limited (limit_tilt {tl_.x:g} deg): {tl_.describe()}; {n_snap_} of {n} starting "
            f"poses moved into it" + (", to be searched again over the views inside it in the first iteration" if again_
                                      else ""))
        sh_ = tl_.share()
        if sh_ > 0.999:
            log(f"[3d] view limit: in {tl_.sym} every view has a symmetry copy inside the limit - it excludes nothing")
        if relax_ops is not None and relax_iters > 0 and tl_.lo != 180.0 - tl_.hi:
            log("[3d] view limit: edges that differ with symmetry relaxation - the relaxed copies are judged in "
                f"{tl_.sym}, so a copy the relaxation picks outside the edges is moved back to them")
        if n_snap_ > 0.05 * n and not global_at and not again_:
            log(f"[3d] warning: {n_snap_ / n * 100:.0f}% of the starting poses lay outside the band and were moved to its "
                f"edge; a global search (global_iters >= 1) finds their best pose inside it")
    limited = max_angle is not None or max_shift is not None
    if limited:
        if M > 1:
            raise ValueError("search limits (max_angle / max_shift) are for one model")
        limit_A = (A[:, 0] if limit_A is None else torch.as_tensor(limit_A).float()).to(dev).clone()
        limit_t = (t[:, 0] if limit_t is None else torch.as_tensor(limit_t).float()).to(dev).clone()
        cos_lim = 1 + 2 * math.cos(math.radians(max_angle)) - 1e-4 if max_angle is not None else None
    pz = PosePrior.build(prior, clf, A[:, 0], t[:, 0], b)     # Gaussian pose priors (local refinement), or None
    if pz is not None and global_at:
        raise ValueError("pose priors are about the starting poses: not with a global search (global_iters / "
                         "global_search off)")
    if pz is not None and M > 1 and not bool((A == A[:, :1]).all()):
        # several models: one centre per particle (each model's prior about the same pose), so the models must start
        # from the same poses (no global search before)
        raise ValueError("pose priors with several models need every model to start from the same pose")
    if focus is not None:
        if M < 2:
            raise ValueError("a focus mask compares models: it needs several")
        focus = torch.as_tensor(focus).float().to(dev).clamp(0, 1)
    pad_how_ = "given" if pad is not None else "automatic"
    if pad is None:
        lr_ = local_reg or bool(mem_ and (mem_.get("apply") or {}).get("local_reg"))
        pad = refine_pad(b, M, dev, local_reg=lr_, prior=ref_prior is not None, own=True)
        if pad < 2:
            log(f"[3d] box {b}: 3D spectra " + ("without padding (pad 1" if pad == 1 else f"padded {pad:g}x (grid "
                f"{grid_size(b, pad)}") + ", gridding-corrected) to fit the GPU (pad 2 needs about "
                f"{refine_peak(b, M, 2, lr_, ref_prior is not None, own=True) / 1e9:.1f} GB, "
                f"{_free(dev, release=False) / 1e9:.1f} GB free)")
    pad = int(pad) if float(pad).is_integer() else float(pad)
    gc = grid_correct or pad < 2
    vols = [[Volume(b, dev, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)] for _ in range(M)]
    # the padding the refinement ran at - the grid's own (an odd box asked at pad 1 is made at pad 2), the smallest
    # after any out-of-memory step down: a job's half-set record is at most unknown at pad 1 (refinecore.close_summary,
    # validation.PAD1_TEXT)
    _note_pad(_pad_record(vols[0][0].pad, pad_how_, b, dev))
    # a model's start: one map for both halves, or its two half maps (h1, h2) - a continued refinement whose halves
    # stay independent from the first iteration on
    v_init = [[_start_at(h, b, dev) for h in v] if isinstance(v, (list, tuple)) else [_start_at(v, b, dev)] * 2
              for v in inits]
    refine_particles.last_start_scales = None
    refine_particles.last_start_warnings = []
    if local_reg_heldout is not None and local_reg_heldout is not False and M == 1:
        # (local_reg_heldout) each half's start on its own kept particles' scale - the caller fits none (LocalRefine):
        # least squares of that half's start map to them at their poses, the sign kept and warned about as
        # refinecore.scale_start does, so neither the free images nor the other half enter a half's first search
        from . import refinecore as rc_
        scs_ = []
        for h_ in (0, 1):
            kr_ = torch.nonzero((half == h_) & (torch.zeros_like(half, dtype=torch.bool) if free_rows is None
                                                 else ~free_rows)).squeeze(1)
            if not len(kr_):
                scs_.append(1.0)
                continue
            v_, _, sc_ = rc_.scale_start(clf, idx[kr_], A[kr_.to(A.device), 0], t[kr_.to(t.device), 0], v_init[0][h_],
                                         b, float(res_start), f"half {h_ + 1}'s start map at its own particles' poses",
                                         log, refine_particles.last_start_warnings)
            v_init[0][h_] = v_
            scs_.append(float(sc_))
            log(f"[3d] half {h_ + 1}'s start scaled by {sc_:.4g} to its own kept particles")
            del v_
        refine_particles.last_start_scales = scs_
    if consume_inits:
        inits.clear()
    # the 3D sphere (references, the region of the automatic solvent mask, maps without one) holds the start map's
    # density, not only the 2D particle mask's diameter (envelope_diameter); it grows with the maps every iteration
    env = diam

    def envelope_masks(diameter: float) -> tuple[torch.Tensor, torch.Tensor | None]:
        apix = box_a / b
        return sphere_mask(b, diameter / 2 / apix, 3.0, dev), initial_fsc_mask(diameter)

    def grow_envelope(maps_, why):
        nonlocal env, mask, fmask
        if hel is not None:
            return
        try:
            e_ = max([env] + [envelope_diameter(x_, box_a / b, diam) for x_ in maps_])
        except Exception as e:                       # noqa: BLE001 - keep the sphere as it is
            log(f"[3d] map envelope not measured ({e!r})")
            return
        if e_ > env + 2 * box_a / b:
            env = e_
            mask, fmask = envelope_masks(env)
            log(f"[3d] the density reaches {env:.0f} A across ({why}): the 3D sphere is {env:.0f} A, the particle "
                f"mask {diam:.0f} A")
        clf.envelope_a = env

    grow_envelope([v_[0] for v_ in v_init], "start map")
    res = [res_start] * M
    res_meas = [res_start] * M      # the halves' own FSC resolution (res: the alignment's, lock_res_a when joined)
    fscs = [None] * M
    sph_raw = [False] * M      # fscs[m] was measured in the sphere (a dynamic mask's iterations above solvent_from_a)
    alive = [True] * M                    # a model that loses (almost) all its particles is retired (class_floor)
    retired_ = []                         # (each retired class: its particles then, the iteration, why)
    refine_particles.last_retired = retired_
    wpart = torch.ones(n, device=dev)     # per-particle reconstruction weight (dropped particles 0, rebalancing < 1)
    if free_rows is not None:             # (local_reg_heldout) the free set in none of the reconstructions (weight 0:
        wpart = wpart * (~free_rows).to(dev).float()    # the half maps, their noise groups, the weight fit) until freed
    pscale = torch.ones(n, device=dev)    # per-particle contrast scale (particle_scale)
    pscale_new = torch.ones(n, device=dev)
    pscale_pw = torch.zeros(n, device=dev)  # each scale's precision: its estimate's variance is 1 / (2 pw) (half log-lik.)
    pscale_k = torch.zeros(n, device=dev)   # (ref_denmod's noise groups) how much of each scale they take: its
    #                                         reliability (empirical Bayes shrinkage to 1; NOISE_GROUP_SCALES)
    score = torch.zeros(n, device=dev)    # normalised fit of the best pose (for dropping particles)
    # marginalisation: the K best local hypotheses as a rotation relative to the best pose and a shift relative to the
    # stored shift (absolute: where each was scored), and their weights
    marg = marginalize if (marginalize > 1 and M == 1 and not soft) else 0
    marg_D = marg_dt = marg_w = marg_mass = None
    legacy_marg = _marg_legacy()
    ll_post = posterior_scale()     # 1: posteriors at T = 2 against the full likelihood (as tuned); see posterior_scale
    # (EXPERIMENTAL) the weights' factor on the half-likelihood scores: 2 / T, or posterior_scale's
    tf = 2.0 / float(pose_temperature) if pose_temperature and pose_temperature > 0 else ll_post
    pose_fine = max(1, int(pose_fine))
    soft_on = bool(soft_mass and soft_mass > 0)
    try:
        ew_now_ = float(ewald)
    except (TypeError, ValueError):
        ew_now_ = 0.0
    if soft_on and (M > 1 or soft or helical is not None or ew_both or ew_now_ != 0.0):
        log("[3d] soft_mass needs one model, hard model choice, no helical symmetry and no Ewald correction: off")
        soft_on = False
    if soft_on and marg:
        log(f"[3d] soft_mass {soft_mass:g} replaces marginalize {marg}")
        marg = 0
    soft_sup = None             # the last E-step's soft support (dict of tensors), read by the next back-projection
    soft_final = max(0, int(soft_final or 0))
    if soft_final and (M > 1 or soft or helical is not None or ew_both or ew_now_ != 0.0):
        log("[3d] soft_final needs one model, hard model choice, no helical symmetry and no Ewald correction: off")
        soft_final = 0
    soft_from = None            # (soft_final) the iteration whose E-step was the first soft one
    soft_last_used = False      # (soft_final, SOFT_FROM_LAST) the last hard pass's soft support made the last reconstruction
    soft_step_try = None
    # annealed multi-basin marginalisation (anneal_basins): the candidates of the last annealed E-step - poses A (n, K,
    # 3, 3), shifts (n, K, 2), weights of the candidates other than the particle's pose (n, K), its pose's weight (n,)
    from . import annealmarg as _am
    ann = _am.settings(anneal_basins)
    if ann is not None and (M > 1 or soft or helical is not None or ew_both or ew_now_ != 0.0 or soft_on
                            or max_angle is not None or max_shift is not None):
        if not ann["auto"]:
            log("[3d] anneal_basins needs one model, hard model choice, no helical symmetry, no Ewald correction, no "
                "soft_mass and no search limits: off")
        ann = None
    ann_sup = ann_pw = ann_amb = None
    ann_n = 0                   # annealed iterations done
    ann_probed = False          # the sample's test (probe) ran and kept the option on
    ann_held = 0                # kept iterations so far
    ann_cache = {}              # (alt_cache) rows: what the kept accumulators hold; acc: the two accumulators (host)
    refine_particles.last_anneal = None if ann is None else []
    if ann is not None:
        log(f"[3d] annealed multi-basin marginalisation: {ann['n']} iterations"
            f"{' (' + str(list(ann['at'])) + ')' if ann['at'] else ''}, temperatures "
            f"{[round(x_, 2) for x_ in ann['temps']]}, {int(ann['k'])} candidates"
            f"{', kept to the end' if ann['hold'] else ''}"
            f"{'; only if the poses are not decided at its first search' if float(ann['max_decided']) < 1 else ''}"
            f"{(', then with %d iterations' % int(ann['extend_to'])) if int(ann['extend_to']) > n_iter else ''}")
    # active sets (active_set; activeset.py): the block each pass at the finest step searches, the kept accumulators
    from . import activeset as _as
    act = _as.settings(active_set)
    # what the active set did and why not (refine_particles.last_active_status: jobs' summaries report it)
    why_ = [w_ for c_, w_ in ((M > 1, "several models"), (soft, "soft model choice"), (helical is not None, "helical"),
                              (ew_both or ew_now_ != 0.0, "Ewald correction"), (soft_on, "soft_mass"),
                              (limited, "search limits"), (pz is not None, "pose priors"), (bool(tl_), "view limits"),
                              (anti_trap > 0, "anti_trap"), (bool(particle_weights), "particle weights"),
                              (free_rows is not None, "held-out power choice"),
                              (act is not None and n < int(act["min_particles"]), "fewer particles than its minimum"))
            if c_] if act is not None else []
    refine_particles.last_active_status = None if act is None else dict(used=not why_, why_not=why_)
    if act is not None and (M > 1 or soft or helical is not None or ew_both or ew_now_ != 0.0 or soft_on or limited
                            or pz is not None or tl_ or anti_trap > 0 or particle_weights or free_rows is not None
                            or n < int(act["min_particles"])):
        if n >= int(act["min_particles"]):
            # (its kept insertions would keep the old weights)
            log("[3d] active_set off: it needs one model, hard model choice, no helical symmetry, no Ewald correction, "
                "no soft_mass, no search limits, no pose priors, no particle weights and no held-out power choice")
        else:
            log(f"[3d] active sets: {n} particles (fewer than {int(act['min_particles'])}): every pass searches every "
                f"particle")
        act = None
    act_blk = None if act is None else _as.blocks(half, act["blocks"], int(act["seed"])).to(dev)
    act_k = 0                   # partial passes done
    act_next = False            # the next local search is expected to be a partial one (its reconstruction is kept)
    act_cache = {}              # (keep) acc: the two kept accumulators (host); rec: what they hold (activeset.delta)
    act_med = None              # the last full pass's median contrast scale
    act_part = None             # this pass's rows (None: every particle) and their weights
    act_force = torch.zeros(n, dtype=torch.bool, device=dev)    # its pose was set outside the local search since then
    act_judge = dict(mask=None, band=None, f=None, k=-1, done=False, cap=1, passes=0, share=1.0, few=False)
    act_last = None             # the kind of the last partial pass: probe / rest / soft
    act_rest = False            # the next partial pass searches the particles the probe left out
    act_b = 0                   # blocks used (probes and soft blocks)
    refine_particles.last_active = None if act is None else []
    if act is not None:
        log(f"[3d] active sets: after the first pass at the finest step each pass searches {act['share']:.0%} of the "
            f"particles first (a probe); the others follow only while the probe raises the half maps' FSC"
            f"{'; the half maps accumulators are kept between reconstructions' if act['keep'] else ''}")
    soft_t0, soft_rp0 = None, time.time()
    conv_from = 0               # (LATE_RESCUE_DISTINCT 2) no convergence before this iteration
    n_stop = n_iter             # the iteration whose reconstruction is the last (soft_final moves it on)
    # (relax_more) relaxed iterations still to add, and the largest per-half share of particles that changed copy in
    # each relaxed iteration so far
    relax_left = int(relax_more or 0) if relax_ops is not None and len(relax_ops) > 1 and relax_iters > 0 else 0
    relax_sw = []
    copy_k = None               # (symmetry relaxation) the copies this iteration's E-step chose: set before it
    refine_particles.last_soft_final = None
    refine_particles.last_soft = None
    refine_particles.last_support = None
    dfz = clf.ctf_p[idx, :2].mean(1)      # defocus, to compare fits within defocus groups
    dgrp = torch.bucketize(dfz, torch.quantile(dfz, torch.linspace(0, 1, 9)[1:-1])).to(dev)
    sigma2 = None
    refine_particles.last_noise_start = None
    if noise_start and noise_model == "residual":
        # (local_reg_heldout: without the free set - their held-out coefficients would weight the first search)
        sigma2, refine_particles.last_noise_start = noise_spectrum(clf, idx, half, box=b, skip=free_rows, log=log)
    elif noise_start:
        log(f"[3d] noise_start ignored: noise_model {noise_model!r} keeps sigma2 at 1")
    post = F.one_hot(z, M).float()       # posterior over models (one-hot unless soft)
    grp = None                            # noise_groups: per-row group, its count, the groups' spectra (made later)
    sig_g = None
    if noise_groups is not None and M == 1 and noise_model == "residual":
        grp = torch.as_tensor(np.unique(np.asarray(noise_groups), return_inverse=True)[1].reshape(-1)).long()
        n_grp = int(grp.max()) + 1
        log(f"[3d] noise spectra per group: {n_grp} groups, {n / n_grp:.0f} particles each on average, shrunk towards "
            f"the global spectrum with {noise_group_prior:g} particles' weight")
    T0 = None
    step_min = float(step_min)
    # (step_min_auto) the finest step as set, the passes that made it finer, the last pose posterior seen at it
    sm_rec = dict(setting="auto" if step_min_auto else round(step_min, 4), base=round(step_min, 4), finer=[],
                  sd_at_min=None)
    if isinstance(step_min_auto, str):          # auto asked for, not applied by the job type (the reason)
        sm_rec["not_applied"], step_min_auto = step_min_auto, False
    elif step_min_auto:
        # the pose posterior (pose_sd) is measured on the likelihood after the hard limits and priors below, so they
        # narrow it for reasons other than the data's precision; with several models it is not measured at all
        off_ = [w_ for w_, on_ in (("not measured: several models", M > 1), ("search limits", limited),
                                   ("helical priors", hel is not None), ("limit_tilt", bool(tl_)),
                                   ("pose priors", pz is not None), ("anti_trap orientation prior", anti_trap > 0),
                                   ("step_scale schedule", step_scale is not None)) if on_]
        if off_:
            sm_rec["not_applied"] = (f"not applied ({', '.join(off_)}: the pose posterior does not measure the data's "
                                     f"precision there): the finest step stays {step_min:g} deg")
            step_min_auto = False
            log(f"[3d] finest step auto: {sm_rec['not_applied']}")
    sm_rec["auto"] = bool(step_min_auto)
    refine_particles.last_step_min = None

    def finer_step_min(step_, psd, it_):
        """A pass at the finest step (its median pose posterior sd psd, in steps): remembered, and with step_min_auto a
        posterior narrower than STEP_MIN_AUTO_SD halves the finest step once more (not below STEP_MIN_AUTO_FLOOR)."""
        nonlocal step_min
        if step_ > step_min * 1.001 or psd != psd:
            return
        sm_rec["sd_at_min"] = round(float(psd), 3)
        # (not on the last pass: no pass would run at the finer step)
        if step_min_auto and psd < STEP_MIN_AUTO_SD and step_min / 2 >= STEP_MIN_AUTO_FLOOR * 0.999 and it_ + 1 < n_stop:
            step_min /= 2
            sm_rec["finer"].append(dict(it=it_ + 1, step=round(step_, 3), posterior_sd_steps=round(float(psd), 3)))
            sm_rec["sd_at_min"] = None
            log(f"[3d] finest step auto: at {step_:.2f} deg the median pose posterior is {psd:.2f} steps wide (below "
                f"{STEP_MIN_AUTO_SD:g}): the poses are finer than the grid, the finest step is now {step_min:g} deg")
    step = step_start or max(1.0, math.degrees(res_start / diam))
    if step_cap and not step_start and step > max(step_min, step_cap):
        # poses from a refinement that ended at a finer step (jobs.continued_step): the search starts near that step,
        # not at the one the starting resolution gives - an iteration costs the same at any step
        log(f"[3d] the poses come from a refinement that ended at a finer step: the search starts at "
            f"{max(step_min, step_cap):.2f} deg, not {step:.2f}")
        step = max(step_min, step_cap)
    t0 = time.time()
    history = []                          # per iteration: alignment limit, step, share moved, resolution after it
    iters = dict(fsc=[], angle=[], shift=[], fit=[]) if iter_stats else None   # iter_stats: per iteration
    kmax_used = [float(b)] * M            # highest shell inserted in the last reconstruction (the larger half's)
    kmax_h = [[float(b), float(b)] for _ in range(M)]   # ... each half's (its own band: align_h)
    fsc_kh = [[float(b), float(b)] for _ in range(M)]   # ... each half's band of the reconstruction fscs[m] measured

    def fsc_half(m_, h_):
        """Model m_'s FSC curve as half h_'s reference weights read it: past half h_'s own band of the reconstruction
        it was measured on the shells hold only the mask's leak (zero, as with one band) - never cut at the other
        half's band. The curve itself where the halves' bands agree."""
        f_ = fscs[m_]
        if f_ is None or fsc_kh[m_][0] == fsc_kh[m_][1]:
            return f_
        f_ = keep_fsc_info(f_.clone(), f_)
        f_[int(fsc_kh[m_][h_]) + 1:] = 0
        return f_

    def two_bands(m_=0) -> bool:
        """Whether the halves' bands differ now: alignment or the reconstruction the FSC was measured on."""
        return k_al_h[0] != k_al_h[1] or fsc_kh[m_][0] != fsc_kh[m_][1]
    fsc_guarded = []                      # iterations whose FSC rose again past its crossing (fscset.rise_guard)
    k_band = [float(b)] * M               # the iterations' band (1.3 x the resolution + 6 shells): the final map's
    #                                       FSC weights stop there, as when the last reconstruction stopped there too
    # the last reconstruction (n_iter reached, or converged) inserts every shell to one Fourier pixel below Nyquist
    # (b / 2 - 1; RELION inserts to b / 2): the half maps the jobs write and measure hold data in every shell but the
    # last one or two (the shell at b / 2 and the corners past it). Stopped at the band, the shells past it held only
    # what the box crop and the masks leak from below, correlated between the halves: a LocalRefine (our D2 set, a
    # focus mask across the D2 particle's density) reported tight / loose FSC rising to 0.08 / 0.24 at Nyquist from
    # half maps empty past 3.5 A. Not with wiener (its regulariser empties those shells again). Helical too (the
    # last pass keeps the symmetry the iterations refined, no search on maps with noise to Nyquist):
    # stopped at the band, the shells past it held only what symmetrize_helical made from the in-band signal, the same
    # in both halves (MAVS: corrected FSC 0.54 at Nyquist from data to 2.4 A).
    full_final = FINAL_TO_NYQUIST and not wiener and (helical is None or HELICAL_FINAL_TO_NYQUIST)
    final_rec = [False]

    # symmetry by one resampling of the accumulators after the back-projection instead of |S| insertions per image
    # (C8: ~8x less splatting); at pad 2 the two agree within 4 %, at pad 1 the resampling costs low-frequency accuracy
    sym_after = len(ops) > 1 and pad >= 2 and SYM_RESAMPLE

    climb_kb = {}

    def insert_kmax(m, h=None):
        """(highest shell model m's back-projection inserts, the iterations' band) for half h (None: the larger of
        the two halves' bands): the band reaches beyond the current resolution, so the FSC can grow; the last
        reconstruction inserts every shell (full_final)."""
        af_ = max(align_h) if h is None else align_h[h]
        kb = min(b / 2 - 1, 1.3 * af_ * box_a / res[m] + 6)
        if CLIMB and hel is None:       # (research switch: how fast the band climbs; one value per reconstruction)
            key_ = (it, m, res[m], af_, h)
            if key_ not in climb_kb:
                if any(k_[:3] != key_[:3] for k_ in climb_kb):
                    climb_kb.clear()
                climb_kb[key_] = climb_band(fscs[m] if h is None else fsc_half(m, h), b, box_a, res[m], af_, it=it,
                                            mode=CLIMB)
                log(f"[3d] climb {CLIMB}: the reconstruction of pass {it} inserts to {box_a / climb_kb[key_]:.2f} A "
                    f"(1.3 x band {box_a / min(b / 2 - 1, 1.3 * af_ * box_a / res[m] + 6):.2f} A)")
            kb = climb_kb[key_]
        return (b / 2 - 1 if final_rec[0] else kb), kb

    def insert_kmax_h(m):
        """insert_kmax of both halves: [(kmax, kb) of half 1, of half 2] (one call when their bands are the same)."""
        if align_h[0] == align_h[1]:
            return [insert_kmax(m)] * 2
        return [insert_kmax(m, 0), insert_kmax(m, 1)]

    def drop_kept():
        # Keep "off" across retries. A probe without kept sums has no baseline FSC to compare against.
        act_cache.pop("acc", None)
        act_cache.pop("rec", None)

    # (ref_denmod) each half's two noise groups inserted in the back-projection itself (NOISE_GROUPS_PREDICT): on, the
    # devices' group volumes, then per half the combined groups (refdenmod.combine_groups) or the Bypass they raised,
    # and what they were made from (own_noise_ uses them only for the same rows, poses and grid)
    from . import refdenmod as _rdm
    grp_ = {}
    bp_snap_ = {}                   # the rows, poses and grid of the last back-projection of the half maps
    noise_paths = refine_particles.last_noise_paths = []   # per noise sample: "in-pass" or "separate"
    keys_ = (idx if noise_keys is None else torch.as_tensor(noise_keys)).cpu()   # each row's physical particle

    def noise_groups_wanted(kept_, alt_) -> bool:
        if not _noise_groups_in_pass() or ref_prior is None or not getattr(ref_prior, "single_half", False):
            return False
        if grp_block[0] == it:          # (their scatter ran out of memory in this iteration: the plain pass)
            return False
        fa_ = getattr(ref_prior, "from_a", None)
        if fa_ is None or M != 1 or kept_ or alt_ is not None or fscs[0] is None \
                or not float(res[0]) <= float(fa_) * NOISE_GROUPS_PREDICT:
            return False
        if it == n_stop or converged:       # the last reconstruction: no reference is made from it
            return False
        if relax_ops is not None and len(relax_ops) > 1 and it <= relax_iters:     # half 2 turned after it
            return False
        return helical_registers is None

    def noise_groups_new(d):
        """Four empty group Volumes (half x group) on device d, or None when they would take the memory the half maps'
        back-projection and the rest of the iteration need (that GPU's groups then go to own_noise_'s own pass)."""
        G_ = vols[0][0].G
        acc_ = G_ * G_ * (G_ // 2) * 16
        spec_ = b * (b // 2 + 1) * 8
        need_ = 4 * acc_ + (0 if torch.device(d) == torch.device(dev) else 2 * acc_) + 12 * spec_ * bp_n + 2e9
        if not _noise_groups_room(d, need_):
            grp_["on"] = False
            grp_.setdefault("why", f"{4 * acc_ / 2 ** 30:.1f} GB of GPU memory not free on {d}")
            return None
        try:
            gv_ = [[Volume(b, d, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)] for _ in (0, 1)]
            for p_ in gv_:
                for v_ in p_:
                    v_.nch = 4          # (+ the numerator's noise variance: refdenmod.combine_groups)
                    v_.clear()
            return gv_
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            grp_["on"] = False
            grp_.setdefault("why", "out of GPU memory")
            return None

    def noise_groups_finish(parts_):
        """After the back-projection: the devices' groups added on the master (in share order, as
        reconstruct.backproject), symmetrised as it does, each half's two combined (refdenmod.combine_groups) and kept
        - on the GPU when it has room, else in host memory - until own_noise_ takes them."""
        gvs_ = [p_[2] for p_ in parts_]
        if not grp_.get("on") or not gvs_ or any(g_ is None for g_ in gvs_):
            why_ = grp_.get("why")
            only_ = grp_.get("only")
            grp_.clear()
            grp_["why"] = why_ or "not made"
            if why_ and not grp_note[0] and not only_:
                grp_note[0] = True
                log(f"[3d] density-modified references: the noise groups in a back-projection of their own ({why_})")
            return
        try:
            gm_ = next(g_ for g_ in gvs_ if torch.device(g_[0][0].dev) == torch.device(dev))
            for g_ in gvs_:
                if g_ is not gm_:
                    for h_ in (0, 1):
                        for k_ in (0, 1):
                            gm_[h_][k_].add_acc(g_[h_][k_])
            del gvs_
            for h_, p_ in enumerate(gm_):       # (as the kept accumulators give the half maps their band: add_acc's)
                if grp_.get("kept_band") and float(kmax_h[0][h_]) < b / 2 - 1 - 1e-6:
                    for v_ in p_:
                        v_.keep_within(float(kmax_h[0][h_]))
            if grp_["sym_after"]:
                for p_ in gm_:
                    for v_ in p_:
                        v_.symmetrize(grp_["ops"])
            q_ = []
            for h_ in (0, 1):
                try:
                    q_.append(_rdm.combine_groups(gm_[h_][0], gm_[h_][1], seed=_rdm.stream_seed("noise", int(it), h_)))
                except _rdm.Bypass as e:
                    for v_ in gm_[h_]:
                        v_.free_acc()
                    e.__traceback__ = None          # (a kept traceback keeps the groups' accumulators alive)
                    q_.append(e)
            del gm_
            held_ = sum(int(v_.acc.numel()) * 4 for v_ in q_ if isinstance(v_, Volume))
            if gpu.is_gpu(dev) and held_ and _free(dev) < 2 * held_ + 4e9:
                from . import engine as engine_
                if held_ > KEPT_HOST_SHARE * engine_._host_available():
                    raise gpu.OutOfMemoryError("no room for the noise groups on the GPU or the host")
                for v_ in q_:
                    if isinstance(v_, Volume):
                        v_.acc = v_.acc.cpu()
            grp_.update(q=q_, wok_all=grp_["wok"], A0=A[:, 0].clone(), t0=t[:, 0].clone(), half0=half.clone(),
                        pad=vols[0][0].pad, G=vols[0][0].G)
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            grp_.clear()
            grp_["why"] = "out of GPU memory"
            if not grp_note[0]:
                grp_note[0] = True
                log("[3d] density-modified references: the noise groups in a back-projection of their own (out of "
                    "memory)")

    def same_as_made(snap_, ok_, h_):
        """Whether half h_'s rows, their poses and the grid now are those snap_ (a back-projection's) was made with -
        half h_'s own data only (the other half's poses may move after, e.g. symmetry relaxation's operator)."""
        if not snap_ or snap_["pad"] != vols[0][0].pad or snap_["G"] != vols[0][0].G:
            return False
        was_ = snap_["wok_all"] & (snap_["half0"].cpu() == h_)
        now_ = ok_ & (half.cpu() == h_)
        if not torch.equal(was_, now_):
            return False
        r_ = torch.nonzero(now_).squeeze(1)
        return torch.equal(snap_["A0"][r_.to(snap_["A0"].device)], A[r_.to(A.device), 0]) and \
            torch.equal(snap_["t0"][r_.to(snap_["t0"].device)], t[r_.to(t.device), 0])

    def noise_groups_take(h_, ok_):
        """Half h_'s combined groups (moved back to the GPU) or the Bypass their combination raised; None when not
        made, or when the rows / poses / grid differ from those they were made with."""
        q_ = grp_.get("q")
        if q_ is None or q_[h_] is None:
            return None
        if not same_as_made(grp_, ok_, h_):
            q_[h_] = None
            return None
        pre_, q_[h_] = q_[h_], None
        if isinstance(pre_, Volume) and pre_.acc is not None and pre_.acc.device != torch.device(pre_.dev):
            pre_.acc = pre_.acc.to(pre_.dev)
        return pre_

    grp_note = [False]
    grp_block = [None]                  # the iteration whose in-pass noise groups ran out of memory

    def backproject():
        # A failed scatter may have written only some of its corners. Restart with empty accumulators,
        # including the optional incremental sums, instead of inserting a batch twice or changing padding.
        nonlocal bp_n
        while True:
            try:
                return backproject_once()
            except Exception as e:  # noqa: BLE001
                if _is_oom(e) and grp_.get("on") and not grp_.get("only") and grp_block[0] != it:
                    # out of memory with ref_denmod's four group accumulators beside the half maps: the same
                    # back-projection again without them (the groups by a pass of their own when the references are
                    # made) - never a smaller padding for them
                    grp_.clear()
                    grp_block[0] = it
                    gpu.empty_cache()
                    if not grp_note[0]:
                        grp_note[0] = True
                        log("[3d] density-modified references: the noise groups in a back-projection of their own (out "
                            "of memory beside the half maps)")
                    continue
                if not isinstance(e, RuntimeError) or bp_n <= 1 or not gpu.is_mps_watchdog(e, dev):
                    raise
            bp_n = max(1, min(bp_n, bp_rows) // 2)
            for key in ("acc", "rows", "band"):     # keep a memory refusal ("off") across retries
                ann_cache.pop(key, None)
            drop_kept()
            log(f"[3d] macOS stopped the GPU during back-projection, retrying with {bp_n} particles per batch")

    def backproject_once(groups_only=False):
        if groups_only:                 # (the noise groups alone: no half map, kept or cached insertion touched)
            kept, host_new_ = False, 0.0
            alt = alt_new = va0 = alt_ring = None
            k_alt_h = [k_[0] for k_ in insert_kmax_h(0)]
            k_alt = max(k_alt_h)
        else:
            grp_.clear()
            for vm in vols:
                for v in vm:
                    v.clear()
            # (active_set keep) every particle's own insertion kept from the last reconstruction: only the particles whose
            # insertion changed are inserted (activeset.delta; kept_insert below)
            kept = bool(act is not None and act["keep"] and not act_cache.get("off") and M == 1 and not soft
                        and soft_sup is None and not ewald and (act_next or act_cache.get("rec") is not None))
            host_new_ = 0.0                 # kept accumulators promised in this reconstruction, not yet on the host
            if kept and act_cache.get("rec") is None:
                need_ = kept_bytes(vols[0][0].G)
                if gpu.is_gpu(dev) and _free(dev) < 1.5 * need_:
                    kept = False
                    act_cache["off"] = True
                    log(f"[3d] active sets: {need_ / 2 ** 30:.1f} GB of GPU memory for the kept accumulators is not free - "
                        f"every particle inserted at each reconstruction")
                elif not kept_host_room(need_):     # (kept on the host between the reconstructions, on any device)
                    kept = False
                    act_cache["off"] = True
                    log(f"[3d] active sets: {need_ / 2 ** 30:.1f} GB of host memory for the kept accumulators is not free "
                        f"- every particle inserted at each reconstruction")
                else:
                    host_new_ = need_
            if not kept:
                drop_kept()
            # (anneal_basins alt_cache) the other candidates' insertions kept from the last reconstruction: only the rows
            # whose weight changed are inserted, into accumulators of their own (annealmarg.alt_delta)
            # (their band is this reconstruction's: kept insertions of a narrower band get the ring of shells between the
            # two inserted as well, of a wider band are made again - a crop of the accumulators is not the insertion of a
            # narrower band, the trilinear gridding carries frequencies across the cut)
            alt = alt_new = va0 = alt_ring = None
            k_alt_h = [k_[0] for k_ in insert_kmax_h(0)]       # (each half's band; alt_ring: each half's ring)
            k_alt = max(k_alt_h)
            alt_reset = [False, False]  # a half whose band narrowed while the other's did not: its rows inserted again
            if ann_sup is not None and ann is not None and ann.get("alt_cache") and (gpu.is_gpu(dev) or ALT_CACHE_CPU) \
                    and not ann_cache.get("off"):
                # two more accumulators on the master while it back-projects (beside the half maps' two)
                need_ = kept_bytes(vols[0][0].G)
                if _free(dev) < 1.5 * need_:
                    ann_cache.clear()
                    ann_cache["off"] = True
                    log(f"[3d] other candidates: {need_ / 2 ** 30:.1f} GB of GPU memory for their kept insertions is not free "
                        f"- every one inserted at each reconstruction")
            if ann_sup is not None and ann is not None and ann.get("alt_cache") and not ann_cache.get("off") \
                    and ann_cache.get("acc") is None:
                # kept on the host between the reconstructions, on any device: checked while none are held there, beside
                # the active set's pair promised in this reconstruction
                need_ = kept_bytes(vols[0][0].G)
                if not kept_host_room(need_, host_new_):
                    ann_cache.clear()
                    ann_cache["off"] = True
                    log(f"[3d] other candidates: {need_ / 2 ** 30:.1f} GB of host memory for their kept insertions is not "
                        f"free - every one inserted at each reconstruction")
            if ann_sup is None or ann is None or not ann.get("alt_cache") or M != 1 or ewald or ann_cache.get("off"):
                off_ = ann_cache.get("off")
                ann_cache.clear()
                if off_:
                    ann_cache["off"] = True
            else:
                ps_ = pscale.to(dev).float().reshape(-1)
                wv_ = (wpart.to(dev).float() * ps_)[:, None] * ann_sup[2]
                c_band = ann_cache.get("band")          # (each half's)
                c_h = [None, None] if c_band is None else list(c_band)
                nar_ = [c_h[h_] is None or k_alt_h[h_] < c_h[h_] - 1e-6 for h_ in (0, 1)]
                if ann_cache.get("rows") is not None and all(nar_):
                    ann_cache.pop("rows", None)          # a narrower band: every row inserted again
                    ann_cache.pop("acc", None)
                elif ann_cache.get("rows") is not None:
                    if any(nar_):           # (one half's band narrowed: that half's rows, alone, inserted again)
                        cr_ = list(ann_cache["rows"])
                        hv_ = half.to(cr_[3].device).long()
                        cut_ = sum((hv_ == h_) for h_ in (0, 1) if nar_[h_]).bool()
                        cr_[2], cr_[3] = cr_[2].masked_fill(cut_[:, None], 0.0), cr_[3].masked_fill(cut_[:, None], 0.0)
                        ann_cache["rows"] = tuple(cr_)
                        alt_reset = list(nar_)
                        del hv_, cr_, cut_
                    if any(k_alt_h[h_] > c_h[h_] + 1e-6 for h_ in (0, 1) if not nar_[h_]):
                        # a wider one: the kept rows in the shells between
                        alt_ring = [(float(c_h[h_]), ann_cache["rows"]) if not nar_[h_] and k_alt_h[h_] > c_h[h_] + 1e-6
                                    else None for h_ in (0, 1)]
                alt, alt_new, n_alt = _am.alt_delta(ann_cache.get("rows"), ann_sup[0], ann_sup[1], wv_, wv_ * ps_[:, None],
                                                    float(ann["alt_tol"]))
                n_all = int((ann_sup[2] > 0).sum())
                if ann_cache.get("rows") is not None:
                    # most rows moved (a new candidate search): taking the old ones out and putting the new ones in costs
                    # more than inserting every row once into accumulators made anew - decided for each half from its
                    # own rows (a pooled count would let one half's rows decide how the other's are inserted)
                    hv_ = half.to(alt[3].device).long()
                    nz_ = (alt[3] != 0).sum(1)
                    hall_ = (ann_sup[2] > 0).sum(1).to(hv_.device)
                    new_h = [int(nz_[hv_ == h_].sum()) > int(hall_[hv_ == h_].sum()) for h_ in (0, 1)]
                    if all(new_h):
                        ann_cache.pop("rows", None)
                        ann_cache.pop("acc", None)
                        alt_ring = None
                        alt_reset = [False, False]
                        alt, alt_new, n_alt = _am.alt_delta(None, ann_sup[0], ann_sup[1], wv_, wv_ * ps_[:, None],
                                                            float(ann["alt_tol"]))
                    elif any(new_h):        # (that half's rows, alone, inserted anew)
                        cr_ = list(ann_cache["rows"])
                        cut_ = sum((hv_.to(cr_[3].device) == h_) for h_ in (0, 1) if new_h[h_]).bool()
                        cr_[2], cr_[3] = cr_[2].masked_fill(cut_[:, None], 0.0), cr_[3].masked_fill(cut_[:, None], 0.0)
                        ann_cache["rows"] = tuple(cr_)
                        alt_reset = [alt_reset[h_] or new_h[h_] for h_ in (0, 1)]
                        if alt_ring is not None:
                            alt_ring = [None if new_h[h_] else alt_ring[h_] for h_ in (0, 1)]
                        alt, alt_new, n_alt = _am.alt_delta(ann_cache["rows"], ann_sup[0], ann_sup[1], wv_,
                                                            wv_ * ps_[:, None], float(ann["alt_tol"]))
                        del cr_, cut_
                    del hv_, nz_, hall_
                if refine_particles.last_anneal:
                    refine_particles.last_anneal[-1].update(alt_rows=n_all, alt_inserted=n_alt, alt_band=round(float(k_alt), 3))
                log(f"[3d] other candidates: {n_alt} insertions for {n_all} kept rows (the rest as inserted before, "
                    f"weights within {float(ann['alt_tol']):g})")
                del wv_, ps_
                # the kept accumulators (the master's; other GPUs add their shares' rows to them afterwards)
                va0 = [Volume(b, dev, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)]
                for h_, v_ in enumerate(va0):
                    if ann_cache.get("acc") is not None and not alt_reset[h_]:
                        v_.acc = ann_cache["acc"][h_].to(dev)
                        v_._open = True
                    else:
                        v_.clear()
                # the host copies dropped once on the GPU (with what they hold: a retry of this reconstruction inserts every
                # row again), so the host never holds the old pair beside the new one made below
                ann_cache.pop("acc", None)
                ann_cache.pop("rows", None)

        if groups_only or noise_groups_wanted(kept, alt):
            grp_.clear()
            # (the half maps' own decision: inserted per operator, or resampled once after - an odd box asked at pad 1
            # is made at pad 2, and the groups must not resample what was inserted at every operator)
            grp_.update(on=True, ops=ops.to(dev), sym_after=bool(sym_after),
                        wok=(wpart.cpu() > 0) & (torch.arange(n) < int(bp_rows)), only=bool(groups_only),
                        kept_band=bool(groups_only and bp_snap_.get("kept_band")))
            if lr_ho_ is not None:      # (local_reg_heldout) which of the free set the noise groups hold
                refine_particles.last_heldout_groups.append((it, int((grp_["wok"] & free0_).sum())))

        # (ref_denmod in-pass groups) the half map is the sum of its two groups only without particle scales (the
        # groups take shrunk or unit scales); with scales the half map gets its own insertion beside them
        grp_sum_ = not bool(particle_scale)

        def bp(lo, hi, d):
            """Particles lo..hi inserted on GPU d: into vols on the master, else into this GPU's own accumulators
            (added to the master's afterwards). With grp_ on (ref_denmod's noise groups) each half's particles go into
            the half's two group accumulators (the half map's operator, particle scales shrunk to 1 by their
            reliability: NOISE_GROUP_SCALES) - instead of the half's,
            which is then their sum, when there are no particle scales; beside it otherwise; groups_only: into the
            groups alone. The groups are returned third."""
            if groups_only:
                vd = None
            elif torch.device(d) == torch.device(dev):
                vd = vols
            else:
                vd = [[Volume(b, d, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)] for _ in range(M)]
            va = None
            gv = noise_groups_new(d) if grp_.get("on") else None
            if groups_only and gv is None:
                return vd, va, None
            if alt is not None:
                if torch.device(d) == torch.device(dev):
                    va = va0
                else:
                    va = [Volume(b, d, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)]
                    for v_ in va:
                        v_.clear()
            fy_d, fx_d = fy.to(d), fx.to(d)
            ops_d = None if sym_after else ops.to(d)
            # Ewald sphere correction (reconstruct.backproject's side bands): z offset of every frequency, cycles / box
            zeta_d = (float(ewald) * clf.optics.wavelength * (fy_d[:, None] ** 2 + fx_d[None, :] ** 2) / (2.0 * box_a)
                      if ewald else None)

            eful_ = {}

            def ins_soft(vol, xf, cf, fyv, fxv, sel, wp, ps, kmax, ops_, i, i2):
                """(EXPERIMENTAL soft_mass) particles sel inserted at their soft support: per (particle, rotation of the
                local grid) one image x e(t0) sum_s W_s e(s) with weight ctf^2 sum_s W_s, at Rc_j @ A0."""
                rows = torch.nonzero(sel).squeeze(1)
                if not len(rows):
                    return
                if zeta_d is not None:               # (no side bands here: said in the summary's ewald record)
                    refine_particles.last_ewald_flat.add("soft_mass")
                Rc_s, sg_s = soft_sup["Rc"].to(d), soft_sup["sg"].to(d)
                Sh_, J_ = len(sg_s), len(Rc_s)
                jj = soft_sup["j"][i:i2].to(d)[rows].long()
                ww = soft_sup["w"][i:i2].to(d)[rows]
                if J_ * Sh_ <= 4096:
                    # Small grids: direct binning avoids sorting every retained hypothesis with torch.unique.
                    dense = torch.zeros((len(rows), J_ * Sh_), device=d).scatter_add_(1, jj, ww).reshape(-1, Sh_)
                    uq = torch.nonzero(dense.sum(1) > 0).squeeze(1)
                    G = dense[uq]
                else:
                    # Wide research grids stay sparse: memory proportional to the retained support, not J * Sh.
                    on_ = ww > 0
                    rr = torch.arange(len(rows), device=d)[:, None].expand_as(jj)[on_]
                    key = rr * J_ + jj[on_] // Sh_
                    uq, inv = torch.unique(key, return_inverse=True)
                    G = torch.zeros((len(uq), Sh_), device=d).index_put_((inv, (jj[on_] % Sh_)), ww[on_], accumulate=True)
                pr, pj = uq // J_, uq % J_
                t0 = soft_sup["t0"][i:i2].to(d)[rows]
                A0 = soft_sup["A0"][i:i2].to(d)[rows]
                w1 = (wp[rows] * ps.reshape(-1)[rows])
                w2 = (wp[rows] * ps.reshape(-1)[rows] ** 2)
                if vol.insert_soft(xf, cf, rows[pr], Rc_s[pj] @ A0[pr], t0[pr], w1[pr],
                                   w2[pr] * G.sum(1), G, sg_s, kmax, ph, ops_):
                    return
                if "E" not in eful_:
                    eful_["E"] = torch.exp(1j * ph * (fxv[None, None, :] * sg_s[:, 0, None, None]
                                                      + fyv[None, :, None] * sg_s[:, 1, None, None])).reshape(Sh_, -1)
                Ef = eful_["E"]
                bb, bh_ = xf.shape[1], xf.shape[2]
                per_row = bb * bh_ * 8 * 8
                budget = ordered_batch_budget(d)
                if budget is None:
                    budget = _budget_for(d, 2048 * per_row)
                pc = int(max(16, min(2048, budget / per_row)))
                pc = gpu.limit_batch(d, pc, per_row)
                for c0 in range(0, len(uq), pc):
                    g_, r_, j_ = G[c0:c0 + pc], pr[c0:c0 + pc], pj[c0:c0 + pc]
                    rw_ = rows[r_]
                    tr_ = t0[r_]
                    ek = (g_.to(torch.complex64) @ Ef).reshape(len(g_), bb, bh_) * torch.exp(
                        1j * ph * (fxv[None, None, :] * tr_[:, 0, None, None] + fyv[None, :, None] * tr_[:, 1, None, None]))
                    c_ = cf[rw_]
                    vol.insert(xf[rw_] * ek * c_ * w1[r_][:, None, None],
                               c_ * c_ * (w2[r_] * g_.sum(1))[:, None, None], Rc_s[j_] @ A0[r_], kmax=kmax, ops=ops_,
                               v2=None if vol.nch < 4 else (ek * c_ * w1[r_][:, None, None]).abs() ** 2)
                    del ek, c_

            def ins_support(vol, xf, cf, fyv, fxv, sel, AA, tt, wp, ps, mw, mD, mdt, kmax, ops_):
                """Particles sel inserted at every point of their scored support (rotation mD_k @ AA, shift tt + mdt_k),
                weighted by its posterior mw_k. Points at the
                same rotation (the same local-grid orientation, scored at other shifts) are one insertion of
                x sum_k w_k e_k (the shifts' phase ramps, weighted) with weight sum_k w_k ctf^2 - the same sums as one
                insertion each, as insertion is linear in the image at a fixed orientation; points under 1e-3 left out,
                as before. With splat.py's kernel: every point inserted on its own (no shifted image copies)."""
                mw = torch.where(mw > 1e-3, mw, torch.zeros_like(mw))
                nb_ = mw.shape[0]
                ps1 = ps.reshape(-1)
                if zeta_d is None and vol.insert_support(xf, cf, torch.nonzero(sel).squeeze(1), mD @ AA[:, None],
                                                         tt[:, None] + mdt, wp[:, None] * ps1[:, None] * mw,
                                                         wp[:, None] * (ps1 * ps1)[:, None] * mw, kmax, ph, ops_):
                    return
                cq = sbw = None
                if zeta_d is not None:      # Ewald: every support point's two side bands, as the hard-pose insertion
                    from .ewald import sideband_weight
                    rq = clf.ctf_p[j].to(d).clone()
                    rq[:, 3] += 90.0
                    cq = ctf_2d(rq, clf.optics, fyv, fxv, box_a, bfactor=has_bfactor(clf.ctf_p))
                    sbw = sideband_weight(rq, clf.optics, fyv, fxv, box_a, diam, cf, cq)
                    del rq
                # lead[:, k]: the first support point with point k's rotation (itself if none before it has it)
                lead = torch.arange(marg, device=mw.device).repeat(nb_, 1)
                for k in range(1, marg):
                    for k2 in range(k):
                        same = (mD[:, k] == mD[:, k2]).flatten(1).all(1) & (lead[:, k] == k)
                        lead[:, k] = torch.where(same, torch.full_like(lead[:, k], k2), lead[:, k])
                for k in range(marg):
                    grp = (lead == k).float() * mw                                          # (nb, K): k's group
                    wk = grp.sum(1)
                    sk = sel & (wk > 0)
                    if not sk.any():
                        continue
                    Ak = mD[:, k] @ AA
                    ek = 0
                    for k2 in range(k, marg):
                        if k2 > k and not bool((grp[:, k2] > 0).any()):
                            continue
                        tk = tt + mdt[:, k2]
                        ek = ek + grp[:, k2, None, None] * torch.exp(1j * ph * (fxv[None, None, :] * tk[:, 0, None, None]
                                                                              + fyv[None, :, None] * tk[:, 1, None, None]))
                    w3 = wp[sk][:, None, None]
                    # (a noise-group Volume: each point's squared value weight, nch 4)
                    vk_ = None if vol.nch < 4 else (ek[sk] if torch.is_tensor(ek) else torch.ones_like(cf[sk])).abs() \
                        ** 2 * (w3 * ps[sk]) ** 2
                    if zeta_d is None:
                        vol.insert((xf * ek * cf)[sk] * (w3 * ps[sk]),
                                   (cf * cf)[sk] * (w3 * wk[sk][:, None, None] * ps[sk] ** 2), Ak[sk], kmax=kmax, ops=ops_,
                                   v2=None if vk_ is None else vk_ * cf[sk] ** 2)
                        continue
                    xk = (xf * ek)[sk] * (w3 * ps[sk])
                    w2 = sbw[sk] * (w3 * wk[sk][:, None, None] * ps[sk] ** 2)
                    c_, q_ = cf[sk], cq[sk]
                    vb_ = None if vk_ is None else vk_ * 0.25 * (c_ * c_ + q_ * q_)
                    vol.insert(xk * (0.5 * (c_ + 1j * q_)), w2, Ak[sk], kmax=kmax, ops=ops_, kz=zeta_d, v2=vb_)
                    vol.insert(xk * (0.5 * (c_ - 1j * q_)), w2, Ak[sk], kmax=kmax, ops=ops_, kz=-zeta_d, v2=vb_)
                    del xk, w2, c_, q_
            def ins_alt(vol, xf, cf, fyv, fxv, sel, Aa, ta, wp, ps, aw, kmax, ops_):
                """(anneal_basins) particles sel inserted at their other candidate poses Aa (nb, K, 3, 3), shifts ta
                (nb, K, 2), with the weights aw (nb, K; 0: left out)."""
                if zeta_d is not None:               # (no side bands here: said in the summary's ewald record)
                    refine_particles.last_ewald_flat.add("anneal_basins")
                ps1 = ps.reshape(-1)
                if vol.insert_support(xf, cf, torch.nonzero(sel).squeeze(1), Aa, ta, wp[:, None] * ps1[:, None] * aw,
                                      wp[:, None] * (ps1 * ps1)[:, None] * aw, kmax, ph, ops_):
                    return
                for k in range(aw.shape[1]):
                    sk = sel & (aw[:, k] > 0)
                    if not sk.any():
                        continue
                    tk = ta[sk, k]
                    ek = torch.exp(1j * ph * (fxv[None, None, :] * tk[:, 0, None, None] + fyv[None, :, None] * tk[:, 1, None, None]))
                    w3 = (wp[sk] * aw[sk, k])[:, None, None]
                    vol.insert(xf[sk] * ek * cf[sk] * (w3 * ps[sk]), (cf * cf)[sk] * (w3 * ps[sk] ** 2), Aa[sk, k],
                               kmax=kmax, ops=ops_, v2=None if vol.nch < 4 else (cf[sk] * w3 * ps[sk]) ** 2)
            def ins_rows(vol, xf, cf, fyv, fxv, sel, Ar, tr, wv, wd, kmax, ops_):
                """(anneal_basins alt_cache) particles sel inserted at the rows Ar (nb, R, 3, 3), tr (nb, R, 2) with
                value weights wv and weights wd (nb, R; any sign, wd 0: left out)."""
                if zeta_d is not None:               # (no side bands here: said in the summary's ewald record)
                    refine_particles.last_ewald_flat.add("anneal_basins")
                if vol.insert_support(xf, cf, torch.nonzero(sel).squeeze(1), Ar, tr, wv, wd, kmax, ph, ops_):
                    return
                for k in range(wd.shape[1]):
                    sk = sel & (wd[:, k] != 0)
                    if not sk.any():
                        continue
                    tk = tr[sk, k]
                    ek = torch.exp(1j * ph * (fxv[None, None, :] * tk[:, 0, None, None] + fyv[None, :, None] * tk[:, 1, None, None]))
                    vol.insert(xf[sk] * ek * cf[sk] * wv[sk, k][:, None, None], (cf * cf)[sk] * wd[sk, k][:, None, None],
                               Ar[sk, k], kmax=kmax, ops=ops_)
            # the highest frequency this back-projection inserts (a packed store reads no further): the models' band,
            # every shell at the last reconstruction - the same expression as the insertion's kmax below
            k_read = (b / 2 - 1 if grp_.get("kept_band") else float(kmax_used[0])) if groups_only else \
                max(k_[0] for m in range(M) for k_ in insert_kmax_h(m))   # (kept: inserted to b / 2 - 1, as the kept
                #                                                             accumulators; two bands: the wider)
            if alt is not None:
                k_read = max(k_read, k_alt)
            for i in range(lo, hi, bp_n):
                i2 = min(i + bp_n, hi)
                j = idx[i:i2]
                with prof("bp.fetch", d):
                    x = clf._fetch(j, d, b, **_kband(clf, k_read))
                with prof("bp.ctf", d):
                    ctf = ctf_2d(clf.ctf_p[j].to(d), clf.optics, fy_d, fx_d, box_a, bfactor=has_bfactor(clf.ctf_p))
                zz = z[i:i2].to(d)
                sec_ = prof("bp.insert", d)
                sec_.__enter__()
                hh = half[i:i2].to(d)
                wp = wpart[i:i2].to(d)
                ps = pscale[i:i2].to(d)[:, None, None]
                # (ref_denmod) the noise groups go in with their scales shrunk to 1 by each scale's reliability
                # (NOISE_GROUP_SCALES): the scales are fitted per image against the half's own reference, so on noise
                # they weight up what resembles it - noise both groups share, which a split weighted by them cannot see
                ps_g = ps if gv is None else _group_scales(ps, pscale_k[i:i2].to(d)[:, None, None])   # (groups only)
                if groups_only:
                    ps = ps_g
                pp = post[i:i2].to(d)
                At, tt_all = A[i:i2].to(d), t[i:i2].to(d)
                arl = torch.arange(i2 - i, device=d)
                if marg_w is not None:
                    mw_, mD_, mdt_ = marg_w[i:i2].to(d), marg_D[i:i2].to(d), marg_dt[i:i2].to(d)
                wp_all = wp
                if ann_sup is not None:      # (anneal_basins) the particle's pose with its weight, the others below
                    aA_, at_, aw_, a0_ = (x_[i:i2].to(d) for x_ in ann_sup[:4])
                    wp = wp * a0_
                # splat.py's kernel shifts and weights each particle in place (central plane only: with Ewald side
                # bands the shifted images go through insert(kz=), whose fused kernel lifts them)
                fz = [splat.enabled(x, scatter=True) and zeta_d is None]
                xsl = [None]
                if not soft:
                    tt, AA = tt_all[arl, zz], At[arl, zz]
                    if not fz[0]:
                        xsl[0] = x * torch.exp(1j * ph * (fx_d[None, None, :] * tt[:, 0, None, None] + fy_d[None, :, None] * tt[:, 1, None, None]))
                # (ref_denmod) each row's noise group, by its physical particle (noise_keys)
                gk = None if gv is None else _rdm.group_of(keys_[i:i2]).to(d)
                for m in range(M):
                    if groups_only:             # the band the half maps were inserted to (kept: to b / 2 - 1, cropped after)
                        kmh_ = [b / 2 - 1 if grp_.get("kept_band") else float(kmax_h[0][h_]) for h_ in (0, 1)]
                        kmax = max(kmh_)
                    else:
                        kbh_ = insert_kmax_h(m)         # (each half's band: the same but after membrane_auto)
                        kmh_ = [k_[0] for k_ in kbh_]
                        kmax, kb = max(kmh_), max(k_[1] for k_ in kbh_)
                        kmax_used[m], k_band[m] = kmax, kb
                        kmax_h[m] = list(kmh_)
                    if soft:     # every particle at its pose in this model, weighted by its posterior
                        tt, AA = tt_all[:, m], At[:, m]
                        if not fz[0]:
                            xsl[0] = x * torch.exp(1j * ph * (fx_d[None, None, :] * tt[:, 0, None, None] + fy_d[None, :, None] * tt[:, 1, None, None]))

                    def put(vol, sel, ps=ps):
                        """Particles sel into vol by the half maps' operator (support, weights, band, Ewald; scales ps:
                        a noise group's are 1)."""
                        if soft_sup is not None:    # (soft_mass) every particle at its soft support
                            ins_soft(vol, x, ctf, fy_d, fx_d, sel, wp, ps, kmax, ops_d, i, i2)
                            return
                        if marg_w is not None:     # every particle at its K best poses, weighted by their posterior
                            ins_support(vol, x, ctf, fy_d, fx_d, sel, AA, tt, wp, ps, mw_, mD_, mdt_, kmax, ops_d)
                            return
                        if fz[0]:
                            w1_ = wp * (pp[:, m] if soft else 1.0) * ps.reshape(-1)
                            if vol.insert_support(x, ctf, torch.nonzero(sel).squeeze(1), AA[:, None], tt[:, None],
                                                  w1_[:, None], (w1_ * ps.reshape(-1))[:, None], kmax, ph, ops_d):
                                return
                            fz[0] = False
                        if xsl[0] is None:
                            xsl[0] = x * torch.exp(1j * ph * (fx_d[None, None, :] * tt[:, 0, None, None] + fy_d[None, :, None] * tt[:, 1, None, None]))
                        xs = xsl[0]
                        w3 = (wp[sel] * (pp[sel, m] if soft else 1.0))[:, None, None]
                        if zeta_d is None:
                            vol.insert((xs * ctf)[sel] * (w3 * ps[sel]), (ctf * ctf)[sel] * (w3 * ps[sel] ** 2),
                                       AA[sel], kmax=kmax, ops=ops_d,
                                       v2=None if vol.nch < 4 else (ctf[sel] * w3 * ps[sel]) ** 2)
                        else:            # the two side bands on the sphere's caps (weights: ewald.sideband_weight)
                            from .ewald import sideband_weight
                            rq = clf.ctf_p[j].to(d)[sel].clone()
                            rq[:, 3] += 90.0
                            cq = ctf_2d(rq, clf.optics, fy_d, fx_d, box_a, bfactor=has_bfactor(clf.ctf_p))
                            c_, wsc = ctf[sel], w3 * ps[sel]
                            w2 = sideband_weight(rq, clf.optics, fy_d, fx_d, box_a, diam, c_, cq) * (w3 * ps[sel] ** 2)
                            vb_ = None if vol.nch < 4 else 0.25 * (c_ * c_ + cq * cq) * wsc ** 2
                            vol.insert(xs[sel] * (0.5 * (c_ + 1j * cq)) * wsc, w2, AA[sel], kmax=kmax, ops=ops_d,
                                       kz=zeta_d, v2=vb_)
                            vol.insert(xs[sel] * (0.5 * (c_ - 1j * cq)) * wsc, w2, AA[sel], kmax=kmax, ops=ops_d,
                                       kz=-zeta_d, v2=vb_)
                            del rq, cq, c_, w2

                    for h in (0, 1):
                        # where this half's rows go: its half map, or its two noise groups (_noise_rows) - which, with
                        # particle scales, take their rows beside the half map (unit scales: not its sum)
                        tg_ = [(vd[m][h], None)] if gv is None else \
                            ([(vd[m][h], None)] if not grp_sum_ and not groups_only else []) \
                            + [(gv[h][g_], g_) for g_ in (0, 1)]
                        kmax = kmh_[h]                  # (this half's band: put and the insertions below read it)
                        if alt is not None:
                            dA_, dt_, dv_, dd_ = (x_[i:i2].to(d) for x_ in alt)
                            sa_ = (hh == h) & (dd_ != 0).any(1)
                            if sa_.any():
                                ins_rows(va[h], x, ctf, fy_d, fx_d, sa_, dA_, dt_, dv_, dd_, k_alt_h[h], ops_d)
                            del dA_, dt_, dv_, dd_
                            if alt_ring is not None and alt_ring[h] is not None:     # the kept rows in the shells the
                                dA_, dt_, dv_, dd_ = (x_[i:i2].to(d) for x_ in alt_ring[h][1])   # band has grown by
                                sa_ = (hh == h) & (dd_ != 0).any(1)
                                if sa_.any():
                                    ins_rows(va[h], x, ctf, fy_d, fx_d, sa_, dA_, dt_, dv_, dd_,
                                             (alt_ring[h][0], k_alt_h[h]), ops_d)
                                del dA_, dt_, dv_, dd_
                        elif ann_sup is not None:
                            sa_ = (hh == h) & (wp_all > 0) & (aw_.sum(1) > 0)
                            if sa_.any():
                                for vol_, g_ in tg_:
                                    s_ = sa_ if g_ is None else _noise_rows(sa_, hh, gk, h, g_)
                                    if s_.any():
                                        ins_alt(vol_, x, ctf, fy_d, fx_d, s_, aA_, at_, wp_all, ps if g_ is None else ps_g,
                                                aw_, kmax, ops_d)
                        if kept:        # (active_set keep) the particles' own insertions: kept_insert
                            continue
                        sel = (hh == h) & (wp > 0) & ((pp[:, m] > 1e-3) if soft else (zz == m))
                        if not sel.any():
                            continue
                        for vol_, g_ in tg_:
                            s_ = sel if g_ is None else _noise_rows(sel, hh, gk, h, g_)
                            if g_ is None or s_.any():
                                put(vol_, s_, ps if g_ is None else ps_g)
                sec_.__exit__()
            if gv is not None and not groups_only and grp_sum_:      # the half = the sum of its two groups
                for h_ in (0, 1):
                    vd[0][h_].add_acc(gv[h_][0])
                    vd[0][h_].add_acc(gv[h_][1])
            return vd, va, gv

        def kept_insert():
            """(active_set keep) the particles' own insertions from the kept accumulators: the particles whose insertion
            changed since the accumulators were made are taken out as they were inserted and put in as they are now
            (activeset.delta), to b / 2 - 1; the half maps get the accumulators' shells of this reconstruction's band."""
            k_keep = b / 2 - 1
            if ewald:                                # (no side bands here: said in the summary's ewald record)
                refine_particles.last_ewald_flat.add("active_set")
            ps_ = pscale.to(dev).float().reshape(-1)
            w_ = wpart.to(dev).float() * (ann_sup[3].to(dev).float() if ann_sup is not None else 1.0)
            if marg_w is not None:
                mw_ = torch.where(marg_w > 1e-3, marg_w, torch.zeros_like(marg_w))
                Ar_, tr_ = marg_D @ A[:, 0][:, None], t[:, 0][:, None] + marg_dt
            else:
                mw_ = torch.ones((n, 1), device=dev)
                Ar_, tr_ = A[:, 0][:, None], t[:, 0][:, None]
            wv_ = (w_ * ps_)[:, None] * mw_
            rows, dA, dT, dV, dD, rec_new, info = _as.delta(act_cache.get("rec"), Ar_, tr_, wv_, wv_ * ps_[:, None],
                                                            rebuild=float(act["rebuild"]))
            del Ar_, tr_, wv_, mw_, w_, ps_
            kv = [Volume(b, dev, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)]
            for h_, v_ in enumerate(kv):
                if act_cache.get("acc") is not None and not info["rebuilt"]:
                    v_.acc = act_cache["acc"][h_].to(dev)
                    v_._open = True
                else:
                    v_.clear()
            # the host copies dropped once on the GPU (with what they hold: a retry of this reconstruction makes them
            # anew), so the host never holds the old pair beside the new one made below
            drop_kept()
            rows_c = rows.cpu()

            def bpk(lo, hi, d):
                if torch.device(d) == torch.device(dev):
                    vk = kv
                else:
                    vk = [Volume(b, d, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)]
                    for v_ in vk:
                        v_.clear()
                fy_d, fx_d = fy.to(d), fx.to(d)
                ops_d = None if sym_after else ops.to(d)
                for i in range(lo, hi, bp_n):
                    i2 = min(i + bp_n, hi)
                    j = idx[rows_c[i:i2].to(idx.device)]
                    with prof("bp.fetch", d):
                        x = clf._fetch(j, d, b, **_kband(clf, k_keep))
                    with prof("bp.ctf", d):
                        ctf = ctf_2d(clf.ctf_p[j].to(d), clf.optics, fy_d, fx_d, box_a, bfactor=has_bfactor(clf.ctf_p))
                    with prof("bp.insert", d):
                        hh = half[rows_c[i:i2]].to(d)
                        a_, t_, v_, d_ = (q_[i:i2].to(d) for q_ in (dA, dT, dV, dD))
                        for h in (0, 1):
                            sel = (hh == h) & (d_ != 0).any(1)
                            if not sel.any():
                                continue
                            if vk[h].insert_support(x, ctf, torch.nonzero(sel).squeeze(1), a_, t_, v_, d_, k_keep, ph,
                                                    ops_d):
                                continue
                            for k in range(d_.shape[1]):
                                sk = sel & (d_[:, k] != 0)
                                if not sk.any():
                                    continue
                                tk = t_[sk, k]
                                ek = torch.exp(1j * ph * (fx_d[None, None, :] * tk[:, 0, None, None]
                                                          + fy_d[None, :, None] * tk[:, 1, None, None]))
                                vk[h].insert(x[sk] * ek * ctf[sk] * v_[sk, k][:, None, None],
                                             (ctf * ctf)[sk] * d_[sk, k][:, None, None], a_[sk, k], kmax=k_keep, ops=ops_d)
                return vk

            for vk in (on_devices(clf, len(rows), bpk) if len(rows) else []):
                if vk is not kv:
                    for h in (0, 1):
                        kv[h].add_acc(vk[h])
            kbh_ = insert_kmax_h(0)             # (each half's band)
            kmax_used[0], k_band[0] = max(k_[0] for k_ in kbh_), max(k_[1] for k_ in kbh_)
            kmax_h[0] = [k_[0] for k_ in kbh_]
            for h in (0, 1):
                kmax = kbh_[h][0]
                vols[0][h].add_acc(kv[h], kmax=None if kmax >= k_keep - 1e-6 else kmax)
            act_cache["acc"] = [v_.acc.cpu() for v_ in kv]
            act_cache["rec"] = rec_new
            return info

        if groups_only:                 # the noise groups alone, kept until own_noise_ takes them
            with prof("bp.noise_groups_only"):
                noise_groups_finish(on_devices(clf, bp_rows, bp))
            return None
        with prof("bp.shares"):
            parts_bp = on_devices(clf, bp_rows, bp) if not kept or alt is not None or ann_sup is not None else []
            info = kept_insert() if kept else None
        sec_ = prof("bp.add_sym")
        sec_.__enter__()
        for vd, va, _ in parts_bp:
            if vd is not vols:                       # another GPU's share
                for m in range(M):
                    for h in (0, 1):
                        vols[m][h].add_acc(vd[m][h])
        if alt is not None:
            for vd, va, _ in parts_bp:
                if va is not None and va is not va0:
                    for h in (0, 1):
                        va0[h].add_acc(va[h])
            for h in (0, 1):
                vols[0][h].add_acc(va0[h])
            # kept on the host between the reconstructions (two accumulators: 3 x the volume's size)
            ann_cache["acc"] = [v_.acc.cpu() for v_ in va0]
            ann_cache["rows"] = alt_new
            ann_cache["band"] = list(k_alt_h)
            va0 = alt_ring = None
        if "on" in grp_:
            with prof("bp.noise_groups_finish"):
                noise_groups_finish(parts_bp)
        if ref_prior is not None and getattr(ref_prior, "single_half", False):    # (what the half maps were made from)
            bp_snap_.clear()
            bp_snap_.update(wok_all=(wpart.cpu() > 0) & (torch.arange(n) < int(bp_rows)), A0=A[:, 0].clone(),
                            t0=t[:, 0].clone(), half0=half.clone(), pad=vols[0][0].pad, G=vols[0][0].G,
                            # (active sets' kept accumulators alone: every particle inserted as it is now, to b / 2 - 1,
                            # the band cropped - the groups' own pass does the same; with other candidates' cache or
                            # annealed alternatives, weights within tolerances: an operator a new pass cannot repeat)
                            kept_band=bool(kept and alt is None and ann_sup is None),
                            cached=bool((kept and ann_sup is not None) or alt is not None))
        parts_bp = None
        for vm in (vols if sym_after else []):
            for v in vm:
                v.symmetrize(ops)
        sec_.__exit__()
        # Flush symmetrize's final writes before publishing a successful reconstruction or starting the solve.
        gpu.finish_mps_batch(dev)
        if info is not None:
            if refine_particles.last_active is not None:
                refine_particles.last_active.append(dict(reconstruction=True, inserted=info["changed"],
                                                         rebuilt=info["rebuilt"], n=n))
            log("[3d] active sets: " + (f"the kept accumulators made from {info['changed']} particles"
                                        if info["rebuilt"] else
                                        f"{info['changed']} of {n} particles' insertions replaced in the kept "
                                        f"accumulators"))

    refs = None
    cur_masks = [None] * M          # per model: solvent mask in use (solvent_mask), else the particle sphere
    ref_masks = [None] * M          # per model: each half's own dynamic mask for its reference (REF_MASK_SOFT_RES), or None
    grow_stop = [False] * M         # per model: measurable_mask found no extension once (not tried again in this run)
    settled = converged = False     # FAST_STEPS: the poses have settled at the starting step / at step_min
    floor_hit = False               # FAST_STEPS + POSE_FLOOR: the step stopped halving (pose posterior wider than it)
    pose_floor = float(os.environ.get("CELERIS_POSE_FLOOR", POSE_FLOOR))
    prev_step = None                # the previous iteration's step (a second pass at the same step)
    pose_sd = torch.full((n,), float("nan"), device=dev)    # per particle: posterior sd over the local grid (steps)
    # out of GPU memory in an iteration (a small or capped GPU): the iteration is done again one step down to a smaller
    # footprint (oom_step: pad 1, the particle store in host RAM, smaller back-projection batches) from the state it
    # started with (_IterState), and the job says so (refine_particles.last_memory_fallback); only when no smaller step
    # is left does the error reach the caller. Without an out-of-memory error nothing changes.
    def oom_left() -> bool:
        pk_ = getattr(clf, "_packed", None)
        return pad > REFINE_PADS[-1] or bp_n > OOM_MIN_BP or (pk_ is not None and pk_.on_gpu() and _store_written(clf))

    def oom_step():
        """One step down to a smaller GPU footprint (the first that applies): the next padding of REFINE_PADS (2 -> 1.5
        -> 1; gridding-corrected, the symmetry inserted per operator: the resampling needs pad 2), the packed particle
        store from the GPU(s) to
        pinned host RAM, the back-projection's batches halved (to OOM_MIN_BP). Returns its key, None if none is left.
        The volumes are made again at the new padding (empty: the iteration done again fills them)."""
        nonlocal pad, gc, sym_after, vols, bp_n
        smaller = [p_ for p_ in REFINE_PADS if p_ < pad]
        if smaller:
            pad, gc = smaller[0], True
            sym_after = False
            vols = [[Volume(b, dev, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)] for _ in range(M)]
            _note_pad(_pad_record(vols[0][0].pad, "out-of-memory step", b, dev))
            return f"pad {pad:g}"
        pk_ = getattr(clf, "_packed", None)
        if pk_ is not None and pk_.on_gpu() and _store_written(clf):
            try:
                if pk_.to_host(log=log):
                    return "store in host RAM"
            except RuntimeError as e:           # no pinned host memory for it: the next step
                log(f"[3d] particle spectra not moved to host RAM ({e!r})")
        if bp_n > OOM_MIN_BP:
            bp_n = max(OOM_MIN_BP, bp_n // 2)
            return f"back-projection batches of {bp_n}"
        return None

    mem_fb = []
    refine_particles.last_memory_fallback = mem_fb
    oom_ = snap_ = None

    def state_now():
        """The state at the start of this iteration (_IterState): an out-of-memory retry's, a seed trial's."""
        return _IterState(dict(A=A, t=t, z=z, pscale=pscale, pscale_new=pscale_new, pscale_pw=pscale_pw,
                               pscale_k=pscale_k, score=score, wpart=wpart,
                               pose_sd=pose_sd, post=post, sigma2=sigma2, marg_w=marg_w, marg_D=marg_D, marg_dt=marg_dt,
                               marg_mass=marg_mass, sig_g=sig_g, limit_A=limit_A if limited else None,
                               soft_sup=None if soft_sup is None else [soft_sup[k_] for k_ in _SOFT_KEYS],
                               ann_sup=ann_sup, ann_pw=ann_pw, ann_amb=ann_amb, ann_n=ann_n,
                               ann=None if ann is None else dict(ann), ann_probed=ann_probed,
                               ann_log=len(refine_particles.last_anneal or ()), n_iter=n_iter, n_stop=n_stop,
                               relax_iters=relax_iters, relax_left=relax_left, relax_sw=list(relax_sw),
                               pz_cA=pz.cA if pz is not None else None, pz_ct=pz.ct if pz is not None else None,
                               step=step, settled=settled, converged=converged, floor_hit=floor_hit,
                               prev_step=prev_step, T0=T0, env=env, ewald=ewald,
                               step_min=step_min, sm_rec=copy.deepcopy(sm_rec),
                               res=res, fscs=fscs, sph_raw=sph_raw, cur_masks=cur_masks, kmax_used=kmax_used,
                               kmax_h=kmax_h, fsc_kh=fsc_kh, align_h=list(align_h), mem_s=copy.deepcopy(mem_),
                               n_graded=refine_particles.last_graded_band,
                               lro_s=copy.deepcopy(local_reg_opts),
                               lmem_s=copy.deepcopy(getattr(refine_particles, "last_membrane", None)),
                               n_bands=len(refine_particles.last_align_bands),
                               k_band=k_band, alive=alive, v_init=v_init,
                               tl_research=tl_research, ann_held=ann_held, res_meas=list(res_meas),
                               soft_state=(soft_from, soft_t0, soft_on, soft_mass, soft_last_used),
                               ho=None if lr_ho_ is None else (lr_ho_.state(), free_rows, ho_sig_)),
                          clf=clf, history=history, iters=iters, guarded=fsc_guarded,
                          profile=refine_particles.last_profile, limits=refine_particles.last_search_limits,
                          hels=hels, dev=dev)

    def trial_done():
        """Seed trial k has run its joined iterations: its fit, map, state and history entries kept; then the next start
        from the base state (iteration 0), or - after the last - the lists cut back to the base and the best trial's
        entries put in, its state to restore (iteration end + 1). Returns (state, iteration)."""
        k_, base_, done_ = trials["k"], trials["base"], trials["done"]
        fit_ = float(score.float().mean())
        map_ = trials.pop("map", None)
        cp_ = dict(history=[dict(x) for x in history[base_.n_hist:]],
                   last=dict(history[base_.n_hist - 1]) if base_.n_hist else None,
                   iters=None if iters is None else {k: list(v[base_.n_iters[k]:]) for k, v in iters.items()},
                   guarded=list(fsc_guarded[base_.n_guarded:]),
                   profile=list(refine_particles.last_profile[base_.n_profile:]),
                   hel=list(hels[0].history[base_.hel[0][4]:]))
        done_.append(dict(state=state_now(), copies=cp_, fit=fit_, map=map_, seconds=round(since(t0), 1)))
        log(f"[helical] start {k_ + 1} of {len(trials['starts'])}: mean fit {fit_:.4f} after {trials['end']} joined "
            f"iterations ({since(t0):.0f} s)")
        if k_ + 1 < len(trials["starts"]):
            trials["k"] = k_ + 1
            return base_, 0
        best_ = max(range(len(done_)), key=lambda i_: done_[i_]["fit"])
        trials["chosen"] = best_
        base_.restore()                 # the histories back to the start, then the chosen trial's entries in them
        c_ = done_[best_]["copies"]
        if c_["last"] is not None:
            history[base_.n_hist - 1] = c_["last"]
        history.extend(c_["history"])
        if iters is not None:
            for k, v in c_["iters"].items():
                iters[k].extend(v)
        fsc_guarded.extend(c_["guarded"])
        refine_particles.last_profile.extend(c_["profile"])
        hels[0].history.extend(c_["hel"])
        refine_particles.last_seed_trials = [dict(start=i_, fit=d_["fit"], map=d_["map"], seconds=d_["seconds"],
                                                  chosen=i_ == best_)
                                             for i_, d_ in enumerate(done_)]
        st_b = done_[best_]["state"]
        for d_ in done_:
            d_["state"] = d_["copies"] = None
        log(f"[helical] start {best_ + 1} fits best (mean fit " + " / ".join(f"{d_['fit']:.4f}" for d_ in done_)
            + "): it goes on")
        return st_b, trials["end"] + 1

    global RESUME, START_JITTER, SOFT_NOISE
    resume_, jit_, soft_noise_ = RESUME, START_JITTER, SOFT_NOISE     # (research hooks: consumed by this call)
    RESUME = START_JITTER = SOFT_NOISE = None
    if jit_ is not None:
        g_ = torch.Generator().manual_seed(int(jit_[2]))
        w_ = torch.randn((n, 3), generator=g_, dtype=torch.float64) * math.radians(float(jit_[0]))
        th_ = w_.norm(dim=1).clamp_min(1e-12)
        k_ = w_ / th_[:, None]
        Kx_ = torch.zeros((n, 3, 3), dtype=torch.float64)
        Kx_[:, 0, 1], Kx_[:, 0, 2], Kx_[:, 1, 2] = -k_[:, 2], k_[:, 1], -k_[:, 0]
        Kx_ = Kx_ - Kx_.transpose(1, 2)
        R_ = (torch.eye(3, dtype=torch.float64)[None] + th_.sin()[:, None, None] * Kx_
              + (1 - th_.cos())[:, None, None] * (Kx_ @ Kx_)).float().to(dev)
        A = R_[:, None] @ A
        t = t + (torch.randn((n, 2), generator=g_) * float(jit_[1])).to(dev)[:, None]
        log(f"[3d] research: start poses jittered by {jit_[0]:g} deg / {jit_[1]:g} A per axis (seed {jit_[2]})")
        del g_, w_, th_, k_, Kx_, R_
    if resume_ is not None:
        if resume_.get("step") is not None:
            step = float(resume_["step"])
        if resume_.get("sigma2") is not None:
            sigma2 = torch.as_tensor(resume_["sigma2"]).float().to(dev).clone()
        if resume_.get("pscale") is not None:
            ps_ = resume_["pscale"]
            if isinstance(ps_, tuple):      # (uids, scales): matched to the rows by uid (resume_["uids"]); others 1
                u_, v_ = (np.asarray(x) for x in ps_)
                o_ = np.argsort(u_)
                ru_ = np.asarray(resume_["uids"])
                k_ = np.clip(np.searchsorted(u_[o_], ru_), 0, len(u_) - 1)
                hit_ = u_[o_][k_] == ru_
                ps_ = np.where(hit_, v_[o_][k_], 1.0)
                log(f"[3d] research: contrast scales of {int(hit_.sum())} of {len(ru_)} rows given")
            pscale = torch.as_tensor(ps_).float().to(dev).clone()
            assert len(pscale) == n, (len(pscale), n)
        log(f"[3d] research: first search from a given state (step {step:g} deg"
            + (", noise spectrum" if resume_.get("sigma2") is not None else "")
            + (", contrast scales" if resume_.get("pscale") is not None else "")
            + (", mask" if resume_.get("mask") is not None else "") + ")")
    pw_state = dict(base=None, last=None, history=[])
    refine_particles.last_pweights = None
    if particle_weights and (M != 1 or anneal_basins is not None or helical is not None):
        # helical: segments of one filament overlap, so image-wise quarters would score a segment against its own
        # neighbours, and the quarter maps carry no screw
        why_pw = ("with one model only" if M != 1 else "not with anneal_basins" if anneal_basins is not None
                  else "not with helical refinement")
        log(f"[3d] particle_weights: {why_pw} - off")
        particle_weights = False
        refine_particles.last_pweights = dict(applied=False, reason=why_pw)

    def fit_weights(it_):
        """(particle_weights) a relative B per particle at the current poses, put into clf.ctf_p's B column."""
        from . import pweights as pw_
        if pw_state["base"] is None:
            pw_state["base"] = clf.ctf_p[:, 4].clone()
        base_ = pw_state["base"]
        rows_ = clf.ctf_p[idx.cpu()].clone().float()
        rows_[:, 4] = base_[idx.cpu()]
        w_ = pw_.fit(clf, idx.cpu(), A[:, 0].cpu(), t[:, 0].cpu(), half, sym, ctf_rows=rows_, res_a=float(res[0]),
                     mask=cur_masks[0], diameter_a=diam, weight=wpart.cpu(), log=log)
        if w_ is None:
            return
        bi_ = torch.as_tensor(pw_.per_image(idx.cpu().numpy(), w_["b"]))
        clf.ctf_p[:, 4] = base_
        clf.ctf_p[idx.cpu(), 4] = base_[idx.cpu()] + bi_
        pw_state["last"] = w_
        pw_state["history"].append(dict(pw_.summary(w_), iteration=int(it_)))

    it = 0
    full_ = None                # (active_set) the set's arrays while a block's stand in for them
    while it <= n_stop:
        ref_masks = [None] * M  # a retry must rebuild both halves even if one was already consumed
        mask_halves = None  # scoped to one reconstruction, including a retry after OOM
        back_, it_back = (snap_, it) if oom_ is not None else (None, it)
        if trials is not None and oom_ is None and trials["chosen"] is None and it == trials["end"] + 1:
            back_, it_back = trial_done()
        if back_ is not None:
            # what the failed attempt held (its references, half maps, local regularisation and prior maps) is
            # released, the state put back as it was at the iteration's start (out of memory: and one step down
            # taken; a seed trial: the next start's or the chosen one's)
            if full_ is not None:
                # (active_set) the failed attempt was a block's pass: the set's own indices, halves, groups and count
                # back. The set's poses, scales and marginalisation arrays the record holds are let go here, before
                # the restore allocates them again from the snapshot (they were held until after it: twice the
                # per-particle state on the GPU at the moment an out-of-memory retry starts)
                idx, half, grp, n = (full_[k_] for k_ in ("idx", "half", "grp", "n"))
                full_ = llm_all = blk_ = None
            refs = r = rm = hr_ = hp_ = f_ = var_ = src_ = pri_ = h1_ = h2_ = avg_ = dif_ = mft_ = None
            mrefs = mean_sh_ = cd_pre_ = None
            h1_e = h2_e = rrefs_ = r_ = v_ = infos = parts_ = lrs_ = None
            f_c_ = i_c_ = best_ = ref_c_ = gm_c_ = rmk_c_ = terms_ = sc_h_ = None     # (local_reg_heldout: a failed choice's candidates)
            ref_masks = [None] * M          # (each half's dynamic reference mask: None at an iteration's start, made again)
            ref_masks_ = None               # (its default arguments hold the masked average and half difference)
            rmk_ = g_ = checked_ = rv_ = None
            comp_ = reals_ = cmask_ = None          # (focus: the failed attempt's composite references' parts)
            # (relax_loo / helical registers: a fold's half volumes and references; class_diff: the classes' maps and
            # filtered means; a late rescue's cropped references)
            vf_ = rf_ = dref_ = rl_ = mean_ = mf_ = srefs_ = None
            v = vm = None                           # (loop variables over the volumes: a failed pad-2 Volume)
            if oom_ is not None:                    # released before the restore allocates its tensors again (and the
                if any(p_ < pad for p_ in REFINE_PADS):     # shells grid cached at the failed padding); the volumes
                    vols = None                     # too when oom_step makes them again at a smaller padding
                drop_shells()
                gpu.release_after_oom()
            # (anneal alt_cache) the kept insertions are not part of the restored state - an out-of-memory step may
            # change the padding, and their grid with it: let go before the restore allocates, every row inserted again
            ann_off_ = ann_cache.get("off")
            ann_cache.clear()
            if ann_off_:
                ann_cache["off"] = True
            st_ = back_.restore()
            (A, t, z, pscale, pscale_new, pscale_pw, pscale_k, score, wpart, pose_sd, post, sigma2, marg_w,
             marg_D, marg_dt, marg_mass, sig_g) = (st_[k_] for k_ in _IterState.TENSORS)
            if limited:
                limit_A = st_["limit_A"]
            if pz is not None:
                pz.cA, pz.ct = st_["pz_cA"], st_["pz_ct"]
            # These two spheres are immutable until the envelope grows. Helical masks
            # are fixed for the whole run. Save the diameter instead of two b³ host copies.
            if hel is None and env != st_["env"]:
                mask, fmask = envelope_masks(st_["env"])
            (step, settled, converged, floor_hit, prev_step, T0, env, ewald, step_min, sm_rec) = \
                (st_[k_] for k_ in _IterState.VALUES)
            sm_rec = copy.deepcopy(sm_rec)          # (a snapshot may be restored again: a seed trial's)
            for k_, l_ in (("res", res), ("fscs", fscs), ("sph_raw", sph_raw), ("cur_masks", cur_masks),
                           ("kmax_used", kmax_used), ("kmax_h", kmax_h), ("fsc_kh", fsc_kh), ("k_band", k_band),
                           ("alive", alive)):
                l_[:] = st_[k_]
            # (membrane_auto) the decision, each half's band and floor as they were: a decision made in the failed
            # attempt is made again
            align_h[:] = st_["align_h"]
            if mem_ is not None:
                mem_.clear()
                mem_.update(copy.deepcopy(st_["mem_s"]))
            local_reg_opts = copy.deepcopy(st_["lro_s"])
            refine_particles.last_membrane = copy.deepcopy(st_["lmem_s"])
            refine_particles.last_graded_band = st_["n_graded"]
            del refine_particles.last_align_bands[st_["n_bands"]:]
            if v_init is None and st_["v_init"] is not None:
                v_init = st_["v_init"]
            if st_.get("ho") is not None:           # (local_reg_heldout) the choice, the free set and its noise as they were
                lr_ho_.set_state(st_["ho"][0])
                free_rows, ho_sig_ = st_["ho"][1], st_["ho"][2]
                fhold_ = None if free_rows is None else fhold0_
                fhold0_.set_active(torch.zeros_like(free0_) if free_rows is None else free_rows)
                refine_particles.last_heldout = (lr_ho_.summary() if lr_ho_.history or any(
                    x_ is not None for x_ in lr_ho_.halves) else None)      # (a freeze without evidence too)
            soft_sup = None if st_.get("soft_sup") is None else dict(zip(_SOFT_KEYS, st_["soft_sup"]))
            # (soft_final) as at the iteration's start: a soft support taken by the failed attempt's pass is not kept
            soft_from, soft_t0, soft_on, soft_mass, soft_last_used = st_.get(
                "soft_state", (soft_from, soft_t0, soft_on, soft_mass, soft_last_used))
            ann_sup, ann_pw, ann_amb = st_.get("ann_sup"), st_.get("ann_pw"), st_.get("ann_amb")
            ann_n = st_.get("ann_n", 0)
            # (the annealing's schedule and gate as they were: a retry of the iteration that tested or extended it)
            ann, ann_probed = st_.get("ann"), st_.get("ann_probed", False)
            ann = None if ann is None else dict(ann)
            if refine_particles.last_anneal is not None:
                del refine_particles.last_anneal[st_.get("ann_log", 0):]
            n_iter, n_stop = st_.get("n_iter", n_iter), st_.get("n_stop", n_stop)
            relax_iters, relax_left = st_.get("relax_iters", relax_iters), st_.get("relax_left", relax_left)
            relax_sw = list(st_.get("relax_sw", relax_sw))
            # (view limit) the rows still to be searched again inside the band: the failed attempt cleared them, and
            # its poses are back at the band's edge. The kept iterations' count and the halves' own resolutions as
            # they were, too (a failed attempt had counted / measured)
            tl_research, ann_held = st_.get("tl_research"), st_.get("ann_held", ann_held)
            res_meas[:] = st_.get("res_meas", res_meas)
            st_ = None
            if act is not None:         # (active_set) the kept accumulators and the sweep's state are not part of the
                act = None              # restored state: the run goes on without the option
                refine_particles.last_active_status = dict(used=False, why_not=["state restored after running out of "
                                                                                "GPU memory"])
                act_cache.clear()
                act_part, act_next = None, False
            if oom_ is None:                # (out of memory: released before the restore, above)
                release_cache()
            if oom_ is not None:
                pad_was = pad
                step_ = oom_step()
                if step_ is None:       # (a step was left when it failed, but could not be taken: no pinned host RAM)
                    raise gpu.OutOfMemoryError(f"{oom_['error']} (refine_particles: no smaller GPU footprint left)")
                mem_fb.append(dict(oom_, pad_before=pad_was, step=step_))
                log(f"[3d] out of GPU memory at pad {pad_was} ({oom_['allowed']}) in {oom_['iteration_text']}: "
                    f"{_oom_step_text(step_)}; {oom_['iteration_text']} done again")
                oom_ = None
            else:
                it = it_back
                if it == 0:             # the next seed trial: the base state with its start poses
                    A = trials["starts"][trials["k"]].to(dev, A.dtype)[:, None].contiguous()
        if soft_final and soft_from is None and it > 0 and (it == n_stop or converged) \
                and (trials is None or trials["chosen"] is not None):
            # (soft_final) the hard refinement has ended: this iteration's reconstruction is not the last; its E-step and
            # the next soft_final - 1 keep the soft support at the last step, and the last of them is reconstructed
            soft_from, soft_t0 = it, time.time()
            n_stop, converged = it + soft_final, False
            soft_on = True
            soft_mass = soft_mass if soft_mass and soft_mass > 0 else SOFT_FINAL_MASS
            if marg:
                log(f"[3d] soft_final replaces marginalize {marg} in its iterations")
                marg, marg_w, marg_D, marg_dt, marg_mass = 0, None, None, None, None
            log(f"[3d] soft_final: the hard refinement ended after iteration {it}; {soft_final} more at step {step:g} deg "
                f"with soft insertion (share {soft_mass:g} of each particle's local posterior), the last reconstruction "
                f"from them")
        # Release the previous retry snapshot before copying the next one.
        back_ = snap_ = None
        snap_ = state_now()
        if trials is not None and it == 0 and trials["base"] is None:
            trials["base"] = snap_
        try:
            lr_it = None
            n_e = cs_e(it)                  # (coarse_sample) this iteration's E-step: rows [0, n_e)
            bp_rows = cs_e(it - 1) if it > 0 else n     # and its reconstruction: the rows the last E-step searched
            if tl_ and it > 0:
                # a pose the last pass left outside the limit (a symmetry relaxation's copy, a row whose every hypothesis
                # another exclusion and the limit together removed: _mask_keep) back to its nearest edge before it is
                # inserted into the maps or searched again - no reconstruction and no final pose lies outside it
                mb_ = 0
                for m_ in range(M):
                    A_, mv_ = tl_.snap(A[:, m_], prefer=tl_prefer)
                    if bool(mv_.any()):
                        A[:, m_] = A_.to(dev)
                        mb_ += int(mv_.sum())
                        if marg and not legacy_marg and m_ == 0 and marg_w is not None:    # its scored support was elsewhere
                            wm_ = torch.nonzero(mv_.reshape(-1)).squeeze(1).to(dev)
                            marg_w[wm_] = F.one_hot(torch.zeros(len(wm_), dtype=torch.long, device=dev), marg).float()
                            marg_D[wm_] = torch.eye(3, device=dev)
                            marg_dt[wm_] = 0.0
                if mb_:
                    refine_particles.last_search_limits["moved_back"] += mb_
                    log(f"[3d] view limit: {mb_} poses outside it moved back to its edge")
            # ---- reconstruct halves, FSC, filter

            def hel_window():
                """A helix's box z faces tapered (fscset.face_taper): FSC bridge rule 2's unmasked fallback as the
                reported unmasked curve; None for a single particle."""
                if hel is None:
                    return None
                from .fscset import face_taper
                return face_taper(b, box_a / b, dev)
            refs = r = rm = None        # the last alignment's references (also bound to the loop variables that built them)
            mrefs = None                # (shared_pose mean: the search's references)
            release_cache()    # and cached batch blocks are not needed while the halves are back-projected
            # At a plain start the two references are independent. Build the second
            # spectrum only once the first is ready for projection.
            window_refs = (class_labels0 is None and M == 1 and hel is None and TRACE is None and pad == 2 and b >= 192
                           and len(_devices(clf)) == 1 and gpu.nvidia_arch(dev) is not None)
            defer_start = (window_refs and it == 0 and n_stop > 0 and not converged and resume_ is None
                           and fscs[0] is None and focus is None)
            if it == 0 and class_labels0 is not None:
                v_init = None
            if it == 0 and class_labels0 is None:
                if not defer_start:
                    for m in range(M):
                        for h in (0, 1):
                            vols[m][h].set_real(v_init[m][h])
                    v_init = None
                if hel is not None:
                    for m in range(M):
                        hel_impose(m, False)
                if resume_ is not None and resume_.get("mask") is not None:
                    # (research) the given refinement's mask, and the FSC weights and alignment band of the start halves
                    # in it (as a dynamic-mask iteration measures them), for the first search
                    for m in range(M):
                        mk_ = resume_["mask"][m]
                        if mk_ is not None:
                            mk_ = torch.as_tensor(mk_).float()
                            cur_masks[m] = mask_at_box(mk_, b, dev)
                        h1_, h2_ = vols[m][0].real(), vols[m][1].real()
                        fscs[m] = corrected_masked_fsc(h1_, h2_, cur_masks[m] if cur_masks[m] is not None else fallback_mask(),
                                                       fallback_window=hel_window())
                        del h1_, h2_
                        res[m] = max(resolution_from_fsc(fscs[m], box_a, rule="first_below"), 2.2 * box_a / b)
                        sph_raw[m] = False
                        log(f"[3d] research: start halves {res[m]:.2f} A in the given mask (alignment band "
                            f"{box_a / align_shell(box_a, res[m], b):.2f} A)")
            else:
                final_rec[0] = full_final and (it == n_stop or converged)
                if particle_weights and res[0] == res[0] and res[0] <= particle_weights_from_a and free_rows is None:
                    # (local_reg_heldout: not while a free set is out - the fit reads every image's whole spectrum and
                    # pools both halves' statistics (its B floor, its edges): LocalRefine runs without weights)
                    fit_weights(it)
                if ew_both and final_rec[0]:
                    # Ewald both: the last reconstruction flat, +1 and -1 at the final poses, each solved and measured in
                    # the last iteration's mask (one mask for all three), the best by the corrected FSC in the top band
                    from . import ewald as ewald_mod
                    m_e = cur_masks[0] if cur_masks[0] is not None else fallback_mask()
                    e_curves = {}
                    for s_e in (0.0, 1.0, -1.0):
                        t_e = time.time()
                        ewald = s_e
                        backproject()
                        for v in vols[0]:
                            _regularise_solve(v, 0.02)
                        h1_e, h2_e = vols[0][0].real(), vols[0][1].real()
                        e_curves[s_e] = ewald_mod.measure_arm(h1_e, h2_e, m_e)
                        del h1_e, h2_e
                        log(f"[3d] Ewald {ewald_mod.label(s_e)}: reconstructed and measured in {time.time() - t_e:.1f} s")
                    e_curves = ewald_mod.one_support(e_curves, log)     # (never a masked arm against an unmasked one)
                    e_rep = ewald_mod.compare(e_curves, box_a, mask_fraction=float(m_e.float().mean()), sym_order=len(ops))
                    ewald = float(e_rep["sign"])
                    refine_particles.last_ewald = dict(report=e_rep, curves=e_curves)
                    log(f"[3d] {e_rep['text']}")
                if lr_ho_ is not None:      # (local_reg_heldout) which of the free set this reconstruction holds
                    refine_particles.last_heldout_inserted.append(
                        (it, int(((wpart.cpu() > 0) & free0_).sum()), int(free0_.sum())))
                    refine_particles.last_heldout_inserted_halves.append(
                        (it, [int(((wpart.cpu() > 0) & free0_ & (half == h_)).sum()) for h_ in (0, 1)],
                         [int((free0_ & (half == h_)).sum()) for h_ in (0, 1)]))
                backproject()
                sec_ = prof("solve")
                sec_.__enter__()
                mask_rec = [None] * M       # per model: this iteration's dynamic mask (volume, settings), else None
                for m in range(M):
                    for hq_, v in enumerate(vols[m]):
                        _regularise_solve(v, 0.02, fsc=fsc_half(m, hq_) if wiener > 0 else None, tau2_fudge=wiener or 1.0,
                                          compact=M == 1 and v.G >= 256 and (local_reg or hel is not None))
                        v.free_acc()    # 3/2 of the volume's size; made again by the next back-projection (box 256:
                                        # 3.2 GB for two halves that sat idle through the alignment)
                    sec_.__exit__()
                    sec_ = prof("mask_fsc")
                    sec_.__enter__()
                    if relax_ops is not None and len(relax_ops) > 1 and it <= relax_iters and alive[m]:
                        # symmetry relaxation: each half breaks the symmetry on its own, and the copy it settles in is
                        # arbitrary (any of |S| equivalent frames). Halves in different frames average two placements of
                        # the asymmetric feature and leave the poses of one half S off (test_relax_from_user_symmetry: half
                        # sets 99 % right each, in frames 120 deg apart: 0.50 of the poses right). Half 2 is turned into
                        # half 1's frame (map and poses) after every relaxed iteration: a choice of one of |S| operators
                        # at low resolution, no signal shared between the halves.
                        kc_ = min(b // 2, box_a / max(res[m], 2.2 * box_a / b, float(relax_register_res or 0)))
                        # only operators that keep the imposed subgroup H (sym) in place, S H S^T = H: one outside
                        # H's normaliser turns half 2's H axis off z (I -> C5: 10 of the 12 copies), and the
                        # H-symmetric reconstruction then smears it
                        reg_ops_ = relax_ops if reg_keep_ is None else relax_ops[reg_keep_]
                        k_, ccs_ = relax_half_operator(vols[m][0], vols[m][1], reg_ops_, kc_)
                        if reg_keep_ is not None:
                            k_ = int(reg_keep_[k_])
                            ccs_ = {int(reg_keep_[i_]): c_ for i_, c_ in enumerate(ccs_)}
                        refine_particles.last_relax_kmax = max(refine_particles.last_relax_kmax, float(kc_))
                        if k_ != 0:
                            S_ = relax_ops[k_].to(dev).float()
                            vols[m][1].rotate(S_)
                            h1_ = torch.nonzero(half == 1).squeeze(1).to(dev)
                            A[h1_, m] = A[h1_, m] @ S_.T.to(A.dtype)
                            if limited:                     # what is centred on a pose follows it
                                limit_A[h1_] = limit_A[h1_] @ S_.T
                            if pz is not None:
                                pz.cA[h1_.to(pz.cA.device)] = pz.cA[h1_.to(pz.cA.device)] @ S_.T.to(pz.cA.device)
                            log(f"[3d] symmetry relaxation: half set 2 turned into half set 1's frame by operator {k_ + 1} "
                                f"of {len(relax_ops)} (correlation {ccs_[k_]:.3f} vs {ccs_[0]:.3f} as it was)")
                    if hel is not None and alive[m]:   # before the masks and the FSC: the halves compared as symmetric maps
                        # the trigger is the resolution the halves reached (res_meas): in the joined iterations res
                        # is the declared lock_res_a (12 A), so with lock_iters 8 of 10 iterations the search never ran
                        # (EMPIAR-13411 024: rise / twist as given throughout, halves at 7.3 A from iteration 2)
                        # Every iteration (RELION's helical_symmetry_search), within the run's bounds (hm_.bounds()),
                        # unless search_below_a is set. Searching only below 10 A and only once the map resolves the
                        # lattice's nearest subunits guards an unbounded search (it slid along the ridge: tau rise
                        # 4.75 -> 1.2 A); bounded, the ridge ends at the bound: a note, not a skip
                        hm_ = hels[m]
                        sp_ = hx.subunit_spacing(*hx.mean_symmetry(hm_.halves_sym),
                                                 hx.SEARCH_RADIUS_FRAC * (hm_.outer_a or 0.45 * box_a),
                                                 hx.parse_point_group(hm_.sym)[0])
                        go_ = hm_.search and (not hm_.search_below_a or res_meas[m] < hm_.search_below_a)
                        hm_.unresolved = None
                        if go_ and res_meas[m] >= hx.SEARCH_RESOLVE * sp_:
                            hm_.unresolved = (round(float(res_meas[m]), 2), round(float(sp_), 1))
                            if not getattr(hm_, "_ridge_logged", False):
                                hm_._ridge_logged = True
                                log(f"[helical] note: at {res_meas[m]:.1f} A the map does not resolve the nearest "
                                    f"subunits of the helical lattice ({sp_:.1f} A apart): the rise / twist search there "
                                    f"follows a ridge of nearly equal scores, held within its bounds; its values mean "
                                    f"something below {hx.SEARCH_RESOLVE * sp_:.1f} A")
                        hel_impose(m, go_, joined=bool(hm_.lock_iters and it <= hm_.lock_iters))
                        if helical_registers is not None and M == 1:
                            # half 2 moved to half 1's register: the screw move by j subunits under which the halves agree
                            # best on the shells coarser than relax_register_res (what their common start shared)
                            hr_ = helical_registers
                            kk_ = int(hr_["k"])
                            r0_, w0_ = (x_[1] for x_ in register_screws(hr_))     # (half 2's own screw moves it)
                            kc_ = min(b // 2, box_a / max(res[m], 2.2 * box_a / b, float(relax_register_res or 0)))
                            v0r_, v1r_ = vols[m][0].real(), vols[m][1].real()
                            msk_ = hel_masks[m][1] if hel_masks is not None else None

                            def _lp(x_):
                                f_ = torch.fft.rfftn(x_)
                                kz_ = torch.fft.fftfreq(x_.shape[0], device=x_.device) * x_.shape[0]
                                ky_ = torch.fft.fftfreq(x_.shape[1], device=x_.device) * x_.shape[1]
                                kx_ = torch.fft.rfftfreq(x_.shape[2], device=x_.device) * x_.shape[2]
                                kr_ = torch.sqrt(kz_[:, None, None] ** 2 + ky_[None, :, None] ** 2 + kx_[None, None, :] ** 2)
                                y_ = torch.fft.irfftn(f_ * (kr_ <= kc_), s=x_.shape)
                                return y_ * msk_ if msk_ is not None else y_
                            a_ = _lp(v0r_)
                            ccs_ = []
                            sj_ = lambda j0: j0 if j0 <= kk_ // 2 else j0 - kk_      # the shortest move, same register
                            for j_ in range(kk_):
                                c_ = _lp(hx.screw_map(v1r_, box_a / b, r0_, w0_, sj_(j_)))
                                ccs_.append(float((a_ * c_).sum() / (a_.norm() * c_.norm()).clamp_min(1e-30)))
                            j_ = int(np.argmax(ccs_))
                            refine_particles.last_relax_kmax = max(refine_particles.last_relax_kmax, float(kc_))
                            if j_ != 0:
                                vols[m][1].set_real(hx.screw_map(v1r_, box_a / b, r0_, w0_, sj_(j_)))
                                h1_ = torch.nonzero(half == 1).squeeze(1).to(dev)
                                An_, tn_ = hx.screw_move_poses(A[h1_, m], t[h1_, m], r0_, w0_, sj_(j_))
                                A[h1_, m], t[h1_, m] = An_.to(A.dtype), tn_.to(t.dtype)
                                log(f"[helical] registers: half set 2 moved by {sj_(j_)} subunit{'s' if abs(sj_(j_)) > 1 else ''} into half "
                                    f"set 1's register (correlation {ccs_[j_]:.3f} vs {ccs_[0]:.3f} as it was)")
                            del v0r_, v1r_, a_
                    fixed_ = (solvent_mask[m] if isinstance(solvent_mask, (list, tuple)) else solvent_mask) \
                        if not isinstance(solvent_mask, str) else None          # a fixed mask (one, or one per model)
                    if fixed_ is None and solvent_within is not None and res[m] >= solvent_from_a:
                        fixed_ = solvent_within                                 # dynamic, focused: the region until then
                    # The envelope and the FSC use the same solved maps, including on sphere-only iterations.
                    h1_, h2_ = vols[m][0].real(), vols[m][1].real()
                    if alive[m] and hel is None and not (solvent_mask is not None
                                                         and (fixed_ is not None or res[m] < solvent_from_a)):
                        # no solvent mask this iteration (mask none, or a dynamic mask's iterations above solvent_from_a):
                        # the sphere is the references' only mask, so it follows the map too
                        grow_envelope([(h1_ + h2_) * 0.5], f"iteration {it}")
                    if solvent_mask is not None and alive[m] and (fixed_ is not None or res[m] < solvent_from_a):
                        from .masking import _grid, auto_mask, lowpass_dynamic, noise_sigma, tighten_settings
                        if fixed_ is None:              # the sphere follows the map (the auto mask is made inside it)
                            grow_envelope([(h1_ + h2_) * 0.5], f"iteration {it}")
                        if fixed_ is not None:
                            cur_masks[m] = torch.as_tensor(fixed_).to(dev).float()
                        else:                   # the masked average and half difference, once each (box 512: memory)
                            cur_masks[m] = None
                            kw_ = None
                            avg_ = (h1_ + h2_).mul_(0.5).mul_(mask)
                            # the noise from the whole box: masked to the sphere, the low-passed difference is ~0 over
                            # most of it, its MAD ~0, and the threshold fell to the 3 % of peak floor (one of our data sets mask 1.21 vs
                            # 1.12 M A^3 with the noise measured; cryoSPARC's 1.04)
                            dif_ = (h1_ - h2_).mul_(0.5)

                            def ref_masks_(kw0_):
                                # each half's reference: a mask of its own map, edged at >= REF_MASK_SOFT_RES x res
                                # (threshold from the average's noise, dif_, as the average's mask: lower than one
                                # half's own noise by sqrt 2, so a looser mask - with the half's own noise the noise
                                # test read 13.6 A, unmasked 14.2 A, against 14.9 / 15.5 A. Kept in float16 until the
                                # references are made: two masks of box^3 x 2 bytes per model beside the halves)
                                kwh_ = dict(kw0_, soft_a=max(float(kw0_.get("soft_a", 6.0)), REF_MASK_SOFT_RES * res[m]))
                                try:
                                    ref_masks[m] = []
                                    for hh_ in (h1_, h2_):
                                        mh_ = auto_mask(hh_ * mask, box_a / b, res_a=res[m],
                                                        diameter_a=env, **kwh_)
                                        if solvent_within is not None:
                                            mh_ = mh_ * torch.as_tensor(solvent_within, dtype=torch.float32, device=dev)
                                        ref_masks[m].append(mh_.half())
                                        del mh_
                                except Exception as e:      # (the average's mask then, as before)
                                    ref_masks[m] = None
                                    log(f"[3d] model {m + 1}: no mask of each half's own this iteration ({e}); both "
                                        f"references in the average's")
                            try:
                                minfo_ = {}         # mask_tighten: masking.tighten_settings (off: k_sigma 5, as before)
                                kw_ = tighten_settings(res[m], mask_tighten)
                                # the low-pass as it always was (masking.lowpass_dynamic, the 15 A cap), not auto_mask's
                                # lowpass_for: these masks steer the alignment, and at 10 - 15 A the new rule changed the
                                # masks and poses of SPA refinements; peak modes set their own (the resolution)
                                kw_.setdefault("lowpass_a", lowpass_dynamic(res[m]))
                                # Only edge widths vary between masks and growth attempts.
                                # Each uses the same low-passed whole-box half difference.
                                mask_box_, mask_vox_ = _grid(b, box_a / b, kw_["lowpass_a"])
                                kw_["noise_sd"] = noise_sigma(dif_, None, mask_box_, mask_vox_, kw_["lowpass_a"])
                                cur_masks[m] = auto_mask(avg_, box_a / b, res_a=res[m],
                                                         diameter_a=env, info=minfo_, **kw_)
                                if solvent_within is not None:
                                    cur_masks[m] = cur_masks[m] * torch.as_tensor(solvent_within, dtype=torch.float32, device=dev)
                                if hel is None and not _ref_mask_legacy():
                                    ref_masks_(kw_)
                                # the history's record: the mask's volume (sum of its values, A^3) and how it was made
                                mask_rec[m] = dict(a3=round(float(cur_masks[m].sum()) * (box_a / b) ** 3),
                                                   **{k_: minfo_[k_] for k_ in ("lowpass_a", "extend_a", "soft_a",
                                                                                "threshold_sigma", "threshold_of_peak")})
                            except Exception as e:      # a class too small / noisy for a mask: the sphere this time
                                log(f"[3d] model {m + 1}: no solvent mask this iteration ({e})")
                            del avg_, dif_
                        # the sphere when the mask failed: corrected too (its edge across density correlates the halves)
                        grow_ok_ = (fixed_ is None and cur_masks[m] is not None and kw_ is not None and mask_grow
                                    and hel is None and solvent_within is None and mask_tighten == "off"
                                    and not grow_stop[m])
                        fscs[m] = corrected_masked_fsc(h1_, h2_, cur_masks[m] if cur_masks[m] is not None else fallback_mask(),
                                                       fallback_window=hel_window(), note=not grow_ok_)
                        if grow_ok_:
                            # a crossing the mask correction decides, with the sign of its bias (a small particle in
                            # a large box): the mask grown while it does (measurable_mask); else as before. The
                            # masked average and half difference are made again only then (memory as before)
                            ext0_ = float(kw_.get("extend_a", 3.0))
                            made_ = {}

                            def mk_(e_, kw0_=kw_):
                                if not made_:
                                    made_["avg"] = (h1_ + h2_).mul_(0.5).mul_(mask)
                                return auto_mask(made_["avg"], box_a / b, res_a=res[m],
                                                 diameter_a=env, **dict(kw0_, extend_a=e_))
                            try:
                                mg_, fg_, grow_ = measurable_mask(mk_, h1_, h2_, cur_masks[m], ext0_, first=fscs[m])
                                if grow_ is not None:
                                    mask_rec[m] = dict(mask_rec[m] or {}, grow=dict(bias=grow_["bias"],
                                                       tried=grow_["tried"], grown_a=grow_["grown_a"]))
                                if grow_ is not None and grow_["grown_a"]:
                                    cur_masks[m], fscs[m] = mg_, fg_
                                    kw_ = dict(kw_, extend_a=grow_["extend_a"])
                                    if not _ref_mask_legacy():
                                        ref_masks_(kw_)
                                    mask_rec[m].update(a3=round(float(cur_masks[m].sum()) * (box_a / b) ** 3),
                                                       extend_a=grow_["extend_a"], grown_a=grow_["grown_a"])
                                if grow_ is not None and grow_["tried"]:
                                    gx_ = ", ".join("-" if k_ is None else f"{box_a / k_:.2f} A (f_r {r_ if r_ is not None else float('nan'):.2f})"
                                                    for k_, r_ in zip(grow_["cross"], grow_["f_r"]))
                                    if not grow_["grown_a"]:
                                        grow_stop[m] = True     # (not tried again in this run: its cost, every iteration)
                                    log(f"[3d] {f'model {m + 1}: ' if M > 1 else ''}the dynamic mask's 0.143 "
                                        f"crossing is set by the mask correction (a mask small against the box, "
                                        f"f_r - f_m {grow_['bias']:+.3f} below k_r): "
                                        + (f"grown by {grow_['grown_a']:g} A ({100 * grow_['share'][0]:.1f} -> "
                                           f"{100 * float(cur_masks[m].mean()):.1f} % of the box)" if grow_["grown_a"]
                                           else "no extension up to "
                                                f"{ext0_ + MASK_GROW_MAX_A:g} A measures it; the mask as made, not "
                                                f"tried again in this run")
                                        + f"; first shell below 0.143 by {MASK_GROW_STEP_A:g} A step from "
                                          f"{ext0_:g} A: {gx_}" + (" - the unmasked FSC" if grow_["fallback"] else ""))
                            except Exception as e:      # the mask and its curve as made
                                log(f"[3d] model {m + 1}: growing the dynamic mask failed ({e}); the mask as made")
                                fi_ = fsc_info_of(fscs[m]) or {}
                                if fi_.get("source") == "unmasked":
                                    from .maputil import note_fallback
                                    note_fallback(fi_, h1_.shape[0])
                            made_.clear()
                        # Single-model local regularisation uses these same unmodified
                        # maps again after the FSC. Helical locking can replace spectra.
                        sph_raw[m] = False
                    elif solvent_mask is None and alive[m]:
                        # no solvent mask (mask none): fsc_sphere (1.2 x the particle radius), corrected by phase
                        # randomisation - the sphere at the particle's radius cut its density, and that edge alone
                        # correlated the halves (8 A data read 5.2 A)
                        fscs[m] = corrected_masked_fsc(h1_, h2_, fallback_mask(),
                                                       fallback_window=hel_window())
                        sph_raw[m] = False
                    else:
                        # a dynamic mask's iterations coarser than solvent_from_a: fsc_sphere with the mask correction, as
                        # mask none. As the uncorrected sphere at the particle radius this control read, from
                        # iteration 1 on, 0.27 - 0.41 at shells 10 - 13 of pure-noise halves whose spectra
                        # correlated 0.02 - 0.14 there (the sphere and the box edge cut the start's shared density), so
                        # the alignment band grew on noise (190 A noise in a 243 A box from a 30 A start: C1 13.5 A,
                        # C4 8.1 A "verified"; corrected 22.1 / 20.3 A, unknown). sph_raw still says "this iteration
                        # ran in the sphere" (read after the last iteration)
                        fscs[m] = corrected_masked_fsc(h1_, h2_, fallback_mask(),
                                                       fallback_window=hel_window())
                        sph_raw[m] = True
                    if alive[m] and local_reg and M == 1 and hel is None and act is None:
                        mask_halves = [h1_, h2_]
                    del h1_, h2_
                    # shells beyond the reconstruction limit hold only what the mask leaks from lower shells (correlated
                    # between the halves): not signal. With two bands (membrane_auto) past the wider one here; each
                    # half's reference weights cut the curve at its own band (fsc_half). The crossing the resolution
                    # is read from lies inside both bands (each >= 1.3 x the alignment shell + 6)
                    fscs[m][int(kmax_used[m]) + 1:] = 0
                    fsc_kh[m] = list(kmax_h[m])
                    # helical: a curve that rises again past its crossing (content both halves were given) does not weight
                    # the references with its shells after the crossing (fscset.rise_guard; the band - first_below - is the
                    # same either way). Not single-particle refinements (as before) nor joined iterations (discarded)
                    g_ = None
                    if hel is not None and not (hels[m].lock_iters and it <= hels[m].lock_iters):
                        fscs[m], g_ = rise_guard(fscs[m], box_a=box_a)
                    if g_ is not None:
                        fsc_guarded.append(dict(it=it, model=m + 1, **g_))
                        log(f"[3d] {f'model {m + 1}: ' if M > 1 else ''}the FSC rises again past its crossing "
                            f"(5-shell mean {g_['peak']:.2f} at {g_['at_a']:.2f} A): shells past {g_['cut_a']:.2f} A left out "
                            f"of the FSC weights")
                    # (the alignment band's control: the first shell below 0.143, as always - not a reported number.
                    # The curves above follow the job's FSC bridge rule: rule 2, a mask too tight for the correction ->
                    # the unmasked FSC, never a bridged curve; rule 1 for jobs made before it.)
                    fi_ = fsc_info_of(fscs[m])
                    if fi_ and fi_.get("source") == "unmasked":
                        log(f"[3d] {f'model {m + 1}: ' if M > 1 else ''}mask too tight for the mask correction (dip "
                            f"at {box_a / max(fi_['span'][0], 1):.1f} - {box_a / max(fi_['span'][1], 1):.1f} A): "
                            f"alignment band and FSC weights from the unmasked FSC "
                            f"({resolution_from_fsc(fscs[m], box_a, rule='first_below'):.2f} A; the masked corrected "
                            f"curve reads {box_a / max(float(fi_['computed_shell']), 1.0):.2f} A) - never a bridged "
                            f"curve: the band goes no finer than the unmasked FSC supports")
                    res[m] = max(resolution_from_fsc(fscs[m], box_a, rule="first_below"), 2.2 * box_a / b)
                    res_meas[m] = res[m]
                    if hel is not None and hels[m].lock_iters and it <= hels[m].lock_iters:
                        # (no lock: a start reconstructed at iteration 0 - class_labels0 - keeps its two halves)
                        # a start without features: halves searched on their own settle in different (rot, z) frames of
                        # the lattice, FSC ~0 and the FSC weights flatten the references (see HelicalRefine.lock_iters)
                        log(f"[helical] lock {it}/{hels[m].lock_iters}: FSC of the halves {res[m]:.1f} A; both align to their "
                            f"mean to {hels[m].lock_res_a:g} A")
                        mft_ = 0.5 * (vols[m][0].ft + vols[m][1].ft)
                        vols[m][0].ft, vols[m][1].ft = mft_, mft_.clone()
                        fscs[m], res[m] = None, float(hels[m].lock_res_a)
                        hels[m].lock_record.update(iters=int(hels[m].lock_iters), declared_res_a=float(hels[m].lock_res_a),
                                                   final_joined=bool(it == n_stop or converged))
                sec_.__exit__()
                # (active_set) the judge of the hard passes: the half maps' FSC in one mask and one band (those of the
                # reconstruction before the first probe), after every reconstruction of that phase. After a probe (a
                # block's pass) its gain, scaled to the whole set, says whether the other particles are searched
                # as well (the rest of the pass) or the poses have converged
                if act is not None and M == 1 and act_cache.get("rec") is not None and soft_sup is None \
                        and soft_from is None and not soft_on and it < n_stop and not converged \
                        and not act_judge["done"] and vols[0][0].ft is not None \
                        and (act_judge["k"] != act_k or act_k == 0):
                    if act_judge["mask"] is None:
                        act_judge["mask"] = (cur_masks[0] if cur_masks[0] is not None else fallback_mask()).clone()
                        k1_ = int(min(b // 2 - 1, round(1.1 * box_a / res[0])))
                        act_judge["band"] = (max(2, int(round(0.6 * k1_))), k1_)
                    fj_ = masked_fsc(vols[0][0], vols[0][1], act_judge["mask"])
                    k0_, k1_ = act_judge["band"]
                    f_now = float(fj_[k0_:k1_ + 1].mean())
                    del fj_
                    f_was, act_judge["k"] = act_judge["f"], act_k
                    act_judge["f"] = f_now
                    if act_judge["few"]:
                        # the rule of the passes over every particle, on the searched share: under 15 % of them left
                        # the grid centre - the refinement without the option would end here too
                        act_judge["done"], act_rest = True, False
                        log(f"[3d] active sets: under 15 % of the particles searched left the grid centre: the poses "
                            f"have converged")
                        if refine_particles.last_active is not None:
                            refine_particles.last_active.append(dict(few=True, fsc=round(f_now, 5), done=True))
                    elif act_last == "rest":
                        act_judge["passes"] += 1
                        if act_judge["passes"] >= act_judge["cap"]:
                            act_judge["done"] = True
                            log(f"[3d] active sets: {act_judge['passes']} passes over every particle since the first "
                                f"probe, as many as the iterations allow: the hard refinement ends")
                    elif act_last == "probe":
                        g_ = (f_now - f_was) / max(1e-6, act_judge["share"])
                        more_ = g_ > float(act["gain"]) if act["judge"] else True
                        act_judge["done"] = not more_
                        act_rest = bool(more_)
                        log(f"[3d] active sets: after the probe ({act_judge['share']:.0%} of the particles) the half "
                            f"maps' FSC at {box_a / k1_:.2f}-{box_a / k0_:.2f} A is {f_now:.4f} ({f_now - f_was:+.4f}; "
                            f"{g_:+.4f} scaled to all particles): "
                            + ("the other particles are searched as well" if more_ else
                               f"under {float(act['gain']):g}, the poses have converged"))
                        if refine_particles.last_active is not None:
                            refine_particles.last_active.append(dict(probe=act_judge["passes"] + 1, fsc=round(f_now, 5),
                                                                     gain=round(g_, 5), done=not more_))
                    if act_judge["done"]:
                        # the hard refinement has ended: this reconstruction is made again as the last one, or the
                        # soft final iteration follows
                        converged, n_stop, act_next = True, it, False
                        continue
                if history:
                    history[-1]["res"] = [round(r, 3) if alive[m] else None for m, r in enumerate(res)]
                    history[-1]["seconds"] = round(since(t0), 1)
                    if any(r_ is not None for r_ in mask_rec):     # the dynamic mask made from these maps
                        history[-1]["mask"] = mask_rec
                    if iters is not None:      # the FSC of the poses found in that iteration
                        iters["fsc"].append([None if f is None else f.cpu().numpy().astype(np.float32) for f in fscs])
                if trials is not None and trials["chosen"] is None and it == trials["end"]:
                    h1_t, h2_t = vols[0][0].real(), vols[0][1].real()   # a seed trial's map: its last joined one
                    trials["map"] = (0.5 * (h1_t + h2_t)).float().cpu()
                    del h1_t, h2_t
                pops_ = torch.bincount(z, minlength=M).tolist() if M > 1 else None      # the particles in these maps
                hx_live = None if hel is None or M > 1 else dict(helical=dict(   # (the page's rise / twist per step)
                    rise_a=[round(r_, 5) for r_, _ in hels[0].halves_sym],
                    twist_deg=[round(w_, 5) for _, w_ in hels[0].halves_sym],
                    joined=bool(hels[0].lock_iters and it <= hels[0].lock_iters)))
                _live("refine", it, n_stop, [mask_halves or vols[m] for m in range(M) if alive[m]], [res[m] for m in range(M) if alive[m]],
                      box_a / b, counts=None if pops_ is None else [pops_[m] for m in range(M) if alive[m]],
                      extra=hx_live or dict(envelope_a=float(env)),
                      fsc=[fscs[m] for m in range(M) if alive[m]], box_a=box_a,
                      poses=A[:, 0] if M == 1 else A[torch.arange(len(z), device=z.device), z])
            if it == n_stop or converged:
                mask_halves = None
                break
            A_prev, t_prev = A.clone(), t.clone()      # how far this iteration moves each pose (log, history)
            ori_prior = None
            if anti_trap > 0 and M == 1:
                from .rebalance import OrientationPrior
                rot_c, tilt_c, _ = matrix_to_euler(A[:, 0].cpu())
                f_it = it / max(1, n_iter - 1)
                anneal = max(0.2, 1.0 - 0.7 * f_it)
                ori_prior = OrientationPrior(rot_c, tilt_c, sym=sym, alpha=anti_trap * anneal, dev=dev)
            # the rescue's candidate scoring (score_poses): limit_tilt as a prior, -inf outside the band
            sc_prior = TiltLimitPrior(tl_, ori_prior) if tl_ else ori_prior
            live = [m for m in range(M) if alive[m]]
            # all models are compared at the same resolution (the worst live one), so a model with more particles
            # (a cleaner reconstruction) does not win particles just for being less noisy
            # (the best class's band instead, RELION's rule, tied on EMPIAR-10230 tau: 0.679 vs 0.687 of segments in the
            # deposited class, 8,015-segment pilot 0.566 vs 0.616)
            al_res = max(res[m] for m in live) if M > 1 else res[0]
            rule_ = align_rule or ALIGN_RES_RULE
            cd_pre_ = None              # (align_rule mean) the models' half maps and means, made here for the band
            if M > 1 and rule_ in ("best", "best_fsc"):   # (research) the best live model's band for all
                al_res = min(res[m] for m in live)
            elif M > 1 and rule_ == "near_best":
                r0_ = min(res[m] for m in live)
                al_res = max(res[m] for m in live if res[m] <= ALIGN_NEAR * r0_)
            elif M > 1 and rule_ == "mean" and it > 0:
                # the band of the models' mean (each half's own, by its populations): its two halves' FSC in the
                # particle sphere. Never finer than the best model's own resolution.
                live_ = [m_ for m_ in live if vols[m_][0].ft is not None]
                if len(live_) > 1:
                    cd_pre_ = _class_means(vols, live_, z, half, M, dev)
                    f_m = fsc_maps(cd_pre_[1][0] * mask, cd_pre_[1][1] * mask).nan_to_num(0).clamp(0, 0.999)
                    al_res = min(al_res, max(min(res[m] for m in live),
                                             resolution_from_fsc(f_m, box_a), 2.2 * box_a / b))
                    del f_m
            # align with frequencies somewhat beyond the current resolution (FSC weighting damps their noise);
            # stopping exactly at it makes the resolution self-limiting
            # (each half's band: align_h - one band but after membrane_auto decided differently in the two halves;
            # k_al is then the wider of the two wherever one number is needed, k_al_h[h] each half's own)
            k_al_h = _band_halves(align_h, box_a, al_res, b)
            k_al = max(k_al_h)
            if (mem_ is not None and (mem_["pending"] or mem_.get("probe")) and M == 1 and hel is None
                    and fscs[0] is not None and cur_masks[0] is not None and res[0] < float(mem_.get("at_a", 8.0))):
                _membrane_decide(mem_, vols[0], cur_masks[0], fscs[0], res[0], box_a, b, k_al_h, env, it, log)
                if mem_["pending"] is False and not mem_.get("applied_done"):
                    ap_ = mem_.get("apply") or {}
                    if _membrane_settles(mem_, ann, ann_n):
                        # (membrane_auto settle) annealed iterations are still to come: the graded mask waits for the
                        # last of them, and the run has that many iterations more - whatever the halves decided (the
                        # run's length is common to both halves: never a half's decision)
                        n_iter, n_stop = n_iter + int(mem_["settle"]), n_stop + int(mem_["settle"])
                        log(f"[3d] graded alignment mask: waits for the last annealed iteration; {n_iter} iterations "
                            f"instead of {n_iter - int(mem_['settle'])}")
                    elif mem_.get("detected") and ap_.get("mask_floor") is not None:
                        local_reg_opts = _membrane_floors(local_reg_opts, mem_)
                    if mem_.get("detected") and ap_.get("align_factor") is not None:
                        # each half that detected aligns, and is inserted, in the wider band from here on; the other
                        # half keeps its own (two bands: the local search then runs once per half)
                        align_h[:] = _membrane_band(align_h, mem_)
                        mem_["align_factor_halves"] = list(align_h)
                        k_al_h = _band_halves(align_h, box_a, al_res, b)
                        k_al = max(k_al_h)
                    mem_["applied_done"] = True
                refine_particles.last_membrane = {k_: v_ for k_, v_ in mem_.items()
                                                  if k_ not in ("pending", "applied_done") and (
                                                      k_ != "trace" or mem_.get("probe"))}
            if mem_ is not None and mem_.get("waits") and (ann is None or ann_n >= ann["n"]):
                mem_["waits"], mem_["mask_from"] = False, it + 1
                if mem_.get("settle_mask", True):
                    local_reg_opts = _membrane_floors(local_reg_opts, mem_)
                    log(f"[3d] graded alignment mask on from iteration {it + 1}")
                refine_particles.last_membrane.update(waits=False, mask_from=it + 1 if mem_.get("settle_mask", True) else None)
            refine_particles.last_align_bands.append(list(k_al_h))
            for h_ in (hels or ()):
                if h_.lock_iters and it <= h_.lock_iters:     # what the joined iterations really aligned to
                    h_.lock_record.update(passes=it + 1, finest_align_a=round(min(
                        h_.lock_record.get("finest_align_a", float("inf")), box_a / k_al), 2))
            sec_ = prof("refs")
            sec_.__enter__()
            refs = []
            # what the references share beyond their halves, measured (validation.ref_shared_shells; RefShare; summary
            # ref_shared, not the record: validation.REF_SHARE_APPLIED): per model, each reference as aligned to and the
            # half it was made from in that reference's mask
            k_sh_ = int(min(b // 2 - 1, math.floor(k_al)))
            share_ = {m_: None for m_ in range(M) if alive[m_] and vols[m_][0].has_spectrum() and fscs[m_] is not None}
            for l_ in (ref_share, refine_particles.ref_shared_runs):    # (an iteration done again: its rows go)
                l_[:] = [e_ for e_ in l_ if (e_.get("call"), e_["it"]) != (call_, it)]

            def share_add(m_, ref_real=None, half_real=None, mk_=None):
                """Record a half and its reference together or at separate points in the same iteration.
                Failed measurements never fail the refinement."""
                if m_ not in share_:
                    return
                try:
                    if share_[m_] is None:
                        share_[m_] = RefShare(b, k_sh_, dev, resident=M == 1)
                    if half_real is not None:
                        share_[m_].add_half(half_real() if callable(half_real) else half_real, mk_)
                    if ref_real is not None:
                        checked = ref_real() if callable(ref_real) else ref_real
                        share_[m_].add_reference(checked)
                        return checked
                except Exception as e:  # noqa: BLE001 - (out of memory: the record says the check was not made)
                    share_.pop(m_, None)
                    log(f"[3d] {f'model {m_ + 1}: ' if M > 1 else ''}references vs halves not compared this iteration "
                        f"({type(e).__name__})")
            # ref_prior (e.g. density modification): on the alignment references only, never on the reconstructions
            pctx_ = None if ref_prior is None or M > 1 or fscs[0] is None else dict(
                mask=mask if cur_masks[0] is None else cur_masks[0], fsc=fscs[0], res=res[0], apix=box_a / b, box_a=box_a,
                k_al=k_al)
            if pctx_ is not None and two_bands():
                # (two bands) each half's own band and its curve cut at its own reconstruction band (_apply_ref_prior
                # gives a hook only its half's)
                pctx_.update(k_al_halves=list(k_al_h), fsc_halves=[fsc_half(0, 0), fsc_half(0, 1)])
            if pctx_ is not None:
                # fixed geometry for a prior that works from one half (denmod.reference_prior): the particle mask's
                # diameter as configured (not the envelope grown from the two halves' average), a solvent mask the
                # job holds fixed, a fixed focus region, the gridding kernel's noise scale
                fx_ = solvent_mask is not None and not isinstance(solvent_mask, str) and cur_masks[0] is not None
                pctx_.update(diameter_a=float(diam), fixed_mask=cur_masks[0] if fx_ else None,
                             within=None if solvent_within is None else
                             torch.as_tensor(solvent_within, dtype=torch.float32, device=dev),
                             level_window=None if ref_level_window is None else
                             torch.as_tensor(ref_level_window, dtype=torch.float32, device=dev))
                if gc:
                    k1p_ = vols[0][0]._kernel()
                    pctx_["var_map"] = 1.0 / (k1p_[:, None, None] * k1p_[None, :, None] * k1p_[None, None, :]) ** 2

                noise_z_ = {}           # (each half's sample, once made: a retry asks again)

                def own_noise_(h_):
                    """Half h_'s own noise realisation (refdenmod.noise_from_groups): its particles (those in this
                    reconstruction) in two fixed groups of physical particles, back-projected by the half map's own
                    operator, solved with the half's own regulariser (noise_reg: never one measured from both halves)
                    - no particle and no number of the other half. Made once per half and iteration (a second call -
                    the parallel halves' out-of-memory retry - gets a copy)."""
                    from . import refdenmod as rdm_
                    if h_ in noise_z_:              # (kept in host memory)
                        z0_, fs_ = noise_z_[h_]
                        z1_ = z0_.to(dev)
                        z1_.filled_share = fs_
                        return z1_
                    # the rows this reconstruction inserted: [0, bp_rows) (a coarse-sampled iteration: its sample),
                    # with a reconstruction weight
                    in_ = torch.zeros(len(half), dtype=torch.bool)
                    in_[:int(bp_rows)] = True
                    ok_ = (wpart.cpu() > 0) & in_
                    rows_ = torch.nonzero((half.cpu() == h_) & ok_).squeeze(1)
                    g_ = rdm_.group_of(keys_[rows_])
                    if min(int((g_ == 0).sum()), int((g_ == 1).sum())) < 10:
                        raise rdm_.Bypass(f"{len(rows_)} particles in the half: too few for its own noise estimate")
                    reg_ = getattr(vols[0][h_], "noise_reg", None)
                    # the half map's own reconstruction is the reference: its rows and poses then (a groups' pass made
                    # for the other half after a registration moved this one would pass its own snapshot)
                    if not same_as_made(bp_snap_, ok_, h_):
                        raise rdm_.Bypass("the poses or rows changed after the half maps were made: no noise sample "
                                          "by their operator")
                    pre_ = noise_groups_take(h_, ok_)     # the groups made with the half map, if made
                    if pre_ is not None:
                        noise_paths.append("separate" if grp_.get("only") else "in-pass")
                    else:
                        if bp_snap_.get("cached"):
                            raise rdm_.Bypass("the half map holds insertions kept from earlier reconstructions (active "
                                              "sets / other candidates): no noise sample by its operator")
                        noise_paths.append("separate")
                        with prof("refs.noise_pass"):
                            backproject_once(groups_only=True)
                        pre_ = noise_groups_take(h_, ok_)
                        if pre_ is None:
                            raise rdm_.Bypass(f"the noise groups were not made ({grp_.get('why') or 'not made'})")
                    if reg_ is None:
                        raise rdm_.Bypass(rdm_.NO_REG)
                    if isinstance(pre_, rdm_.Bypass):
                        raise pre_
                    with prof("refs.noise_solve"):
                        z_ = rdm_.solve_noise(pre_, reg_, kmax=float(kmax_h[0][h_]))
                    if hel is not None:     # the screw the half map got (hel_impose: its rise / twist and 2-fold axis)
                        hm_ = hels[0]
                        ax_ = hm_.dihedral_axes[h_]
                        if hx.parse_point_group(hm_.sym)[1] and ax_ is None:
                            raise rdm_.Bypass("the half map's dihedral axis is not known: no noise sample by its screw")
                        z_ = torch.as_tensor(hx.symmetrize_reported(z_, box_a / b, *hm_.halves_sym[h_], hm_.sym,
                                                                    hm_.z_percentage, final=False, outer_a=None,
                                                                    dihedral_axis=ax_), device=z_.device)
                    z_.filled_share = getattr(pre_, "filled_share", 0.0)
                    noise_z_[h_] = (z_.detach().cpu(), z_.filled_share)
                    return z_
                pctx_["noise"] = own_noise_
            if lr_ho_ is not None and free_rows is not None and it + 1 >= n_stop:
                # (local_reg_heldout) the choice still open before the run's last search: kept as it stands, the free
                # particles back in, so that search reads their whole spectra and the final reconstruction holds them
                fz_ = lr_ho_.freeze_last(it + 1, float((local_reg_opts or {}).get("power", 1.0)))
                release_free(lr_ho_.last_new)
                refine_particles.last_heldout = lr_ho_.summary()
                log(f"[3d] local_reg power {fz_[0]:g} / {fz_[1]:g} kept before the last search "
                    f"({lr_ho_.frozen_why}); the held-out particles back in from it")
            use_lr = (local_reg and M == 1 and hel is None and fscs[0] is not None
                      and res[0] < solvent_from_a)
            if not use_lr:
                mask_halves = None
            if use_lr:
                # local regularisation (localreg.py): each half's reference from its own statistics - band by band, the
                # band's noise in the mask, the local SNR in a window - instead of the global FSC weight
                from . import localreg as lreg
                with prof("refs.local_reg"):
                    hr_ = mask_halves or [vols[0][0].real(), vols[0][1].real()]
                    mask_halves = None
                    # the solved halves' spectra are not read again before the next back-projection (the references are
                    # made from hr_): freed before the prior and the new references, not after them - they held two
                    # padded spectra beside the two new ones (box 324, pad 2: 4.4 GB; out of memory under a 12 GB cap)
                    for v in vols[0]:
                        v.ft = None
                    hw_ = [None, None]
                    hp_ = hr_
                    if pctx_ is not None:
                        hp_, hw_, _ = _apply_ref_prior(ref_prior, hr_, it, dict(pctx_, stage="half"))
                    # Only the gridding kernel is shared. Each half still estimates its own noise.
                    iv_ = lreg.gridding_inverse_variance(vols[0][0]._kernel()) if gc else None
                    msk_ = mask if cur_masks[0] is None else cur_masks[0]
                    lro_ = dict(local_reg_opts or {})
                    # the noise region: outside the solvent mask, or (a focused refinement: the rest of the particle lies
                    # outside its mask) outside the particle's sphere
                    nm_ = None if lro_.pop("noise_region", "mask") == "sphere" else cur_masks[0]
                    # stats "modified" (with ref_prior): the gains from the modified map's own local power, its noise from
                    # its own per-shell weights (the cross-validated FSC), instead of from the raw half scaled by rho
                    own_ = lro_.pop("stats", "raw") == "modified"
                    mfl_ = float(lro_.pop("mask_floor", 1.0))      # < 1: graded alignment mask (EXPERIMENTAL)
                    # (membrane auto) each half's own floor, from its own decision
                    mflh_ = [float(v_) for v_ in (lro_.pop("mask_floor_halves", None) or (mfl_, mfl_))]
                    mbd_ = float(lro_.pop("mask_band", 0.0))       # > 0: ... rolled off below 1 / (mask_band x res)
                    mbdh_ = [float(v_) for v_ in (lro_.pop("mask_band_halves", None) or (mbd_, mbd_))]
                    infos = [{}, {}]
                    refs.append([])
                    # both halves regularised before either reference spectrum is made: the regularisation's band maps
                    # (box-sized) never sit beside a padded spectrum (8 G^3 bytes; made one after the other, the second half's
                    # sat beside the first reference). Each half's from its own inputs: the same numbers
                    lrs_ = []
                    # (local_reg_heldout) the power: the run's (local_reg_power), or the frozen held-out choice
                    p0_ = float(lro_.get("power", 1.0))
                    p_use_ = tuple(p0_ if lr_ho_ is None or lr_ho_.half_frozen(h_) is None else lr_ho_.half_frozen(h_)
                                   for h_ in (0, 1))       # (each half's own frozen power, else the run's)
                    # Only the final report reaches disk. Allow one byte per
                    # voxel across iterations when GPU memory is plentiful.
                    defer_report = gpu.nvidia_arch(dev) and _free(dev, release=False) > 256 * b**3
                    report_fields = []
                    for h in (0, 1):
                        mod_ = own_ and hw_[h] is not None
                        # stats() reads band means from the first half only.
                        fields = {"gain_mask"} if h == 0 else set()
                        if defer_report:
                            fields.add("band_ids")
                        if mflh_[h] < 1.0:
                            fields.add("signal_fraction")
                        report_fields.append(fields)
                        lrs_.append(lreg.local_regularise(hp_[h], box_a / b, res[0], h=None if mod_ else hr_[h],
                                                          mask=nm_, fsc=hw_[h] if mod_ else fsc_half(0, h),
                                                          weights=None if mod_ or hw_[h] is fscs[0] else hw_[h],
                                                          k_top=min(b / 2, 1.25 * k_al_h[h]), diameter_a=env,
                                                          inverse_variance=iv_, info=infos[h], summary_fields=fields,
                                                          **dict(lro_, power=float(p_use_[h]))))
                    if lr_ho_ is not None and free_rows is not None and ho_sig_ is not None:
                        # (local_reg_heldout; from the first search on: each half's own noise spectrum) each half's power chosen among the candidates by the likelihood of that
                        # half's free images (their held-out sectors) under the reference each candidate gives, made
                        # as the E-step's reference and searched on the E-step's grid with its priors and limits;
                        # only the half's own data and its own noise spectrum. One candidate map at a time: the best
                        # kept
                        from . import heldout as ho_
                        _, _, Rc_ho_, _, sg_ho_ = local_search_grid(step, n_local, pose_window, pose_fine,
                                                                    shift_per_deg, box_a, b, dev)
                        chosen_, scores_ = [], []
                        with prof("refs.local_reg_heldout"):
                            for h in (0, 1):
                                if lr_ho_.half_frozen(h) is not None:   # (this half has chosen: its power stands)
                                    chosen_.append(lr_ho_.half_frozen(h))
                                    scores_.append([float("nan")] * len(lr_ho_.powers))
                                    continue
                                mod_ = own_ and hw_[h] is not None
                                rows_ = torch.nonzero(free_rows & (half == h)).squeeze(1)
                                if len(rows_) > ho_.FREE_MAX:          # (expanded copies: rows, not particles)
                                    rows_ = rows_[torch.linspace(0, len(rows_) - 1, ho_.FREE_MAX).long()]
                                rd_ = rows_.to(dev)
                                rmk_c_ = ref_mask(0, h)
                                sig_h_ = ho_sig_[h]

                                def terms_(i_, i2_, Ac_, tt_, _r=rd_):
                                    """The E-step's log-priors and hard limits of these rows' hypotheses - centred as
                                    the next search centres them (re-centring: on the current poses)."""
                                    r_ = _r[i_:i2_]
                                    out_ = torch.zeros((len(r_), Ac_.shape[1], len(sg_ho_)), device=dev)
                                    rot_now_ = pz is not None and pz.recentre_rot
                                    sh_now_ = pz is not None and pz.recentre_shift
                                    if pz is not None:
                                        cA_, ct_ = pz.cA, pz.ct
                                        try:
                                            if rot_now_:
                                                pz.cA = A[:, 0].detach().float()
                                            if sh_now_:
                                                pz.ct = t[:, 0].detach().float()
                                            out_ = out_ + pz.log_prior_rows(Ac_, tt_, sg_ho_.to(dev), r_, dev)
                                        finally:
                                            pz.cA, pz.ct = cA_, ct_
                                    if limited and max_angle is not None:
                                        lA_ = (A[r_.to(A.device), 0] if rot_now_ else limit_A[r_.to(limit_A.device)]).to(dev)
                                        tr_ = (Ac_ * lA_[:, None]).sum((-1, -2))
                                        out_ = out_.masked_fill(~(tr_ >= cos_lim)[..., None], -math.inf)
                                    if limited and max_shift is not None:
                                        lt_ = (t[r_.to(t.device), 0] if sh_now_ else limit_t[r_.to(limit_t.device)]).to(dev)
                                        dsh_ = tt_[:, None, :] + sg_ho_.to(dev)[None] - lt_[:, None]
                                        out_ = out_.masked_fill(~(dsh_.norm(dim=-1) <= max_shift + 1e-3)[:, None, :],
                                                                -math.inf)
                                    if tl_:                     # the view limit, after the others (as the E-step)
                                        ex_ = (~tilt_inside(Ac_[:, None], tl_))[:, 0][..., None]
                                        out_ = _mask_keep(out_[:, None], ex_[:, None])[:, 0]
                                    return out_

                                best_ = (lrs_[h], dict(infos[h]))
                                sc_h_, best_ll_ = [], -math.inf
                                for p_ in lr_ho_.powers:
                                    if p_ == p0_:
                                        f_c_, i_c_ = lrs_[h], infos[h]
                                    else:
                                        i_c_ = {}
                                        f_c_ = lreg.local_regularise(
                                            hp_[h], box_a / b, res[0], h=None if mod_ else hr_[h], mask=nm_,
                                            fsc=hw_[h] if mod_ else fsc_half(0, h),
                                            weights=None if mod_ or hw_[h] is fscs[0] else hw_[h],
                                            k_top=min(b / 2, 1.25 * k_al_h[h]), diameter_a=env, inverse_variance=iv_,
                                            info=i_c_, summary_fields=report_fields[h], **dict(lro_, power=p_))
                                    if mflh_[h] < 1.0 and "signal_fraction" in i_c_:
                                        # (graded alignment mask) the reference as the E-step gets it
                                        ref_c_, gm_c_ = graded_reference(f_c_, rmk_c_,
                                                                         mflh_[h] + (1.0 - mflh_[h]) * i_c_["signal_fraction"],
                                                                         box_a / b, mbdh_[h] * float(res[0]))
                                        gm_c_ = None
                                    else:
                                        ref_c_ = f_c_ * rmk_c_
                                    ll_ = ho_.free_loglik(clf.raw, idx[rows_.to(idx.device)], A[rd_, 0], t[rd_, 0],
                                                          pscale[rd_], sig_h_, ref_c_, b, box_a, k_al_h[h], Rc_ho_,
                                                          sg_ho_, dev, fhold_, rows_, terms=terms_, pad=pad,
                                                          grid_correct=gc)
                                    ref_c_ = None
                                    sc_h_.append(ll_)
                                    if math.isfinite(ll_) and ll_ > best_ll_:
                                        best_ll_, best_ = ll_, (f_c_, i_c_)
                                    del f_c_, i_c_
                                ch_h_ = ho_.PowerChoice.best(sc_h_, lr_ho_.powers)
                                if ch_h_ is not None and ch_h_ != p0_:          # else the run's power stays
                                    lrs_[h], infos[h] = best_
                                chosen_.append(ch_h_)
                                scores_.append(sc_h_)
                                del best_, terms_
                                rmk_c_ = None
                        froze_ = lr_ho_.record(it + 1, chosen_, scores_)
                        refine_particles.last_heldout = lr_ho_.summary()
                        log("[3d] local_reg power by held-out particles: " + ", ".join(
                            f"half {h + 1} {'no evidence' if c_ is None else f'{c_:g}'}"
                            + (" (kept)" if lr_ho_.half_frozen(h) is not None else "") for h, c_ in enumerate(chosen_))
                            + f" (scores per power {[[round(x, 3) if x == x else None for x in s_] for s_ in scores_]})")
                        if lr_ho_.last_new:         # (each half's own choice frozen: its free particles back in)
                            new_h_ = list(lr_ho_.last_new)
                            release_free(new_h_)
                            log("[3d] local_reg power " + " / ".join(f"{lr_ho_.half_frozen(h_):g} (half {h_ + 1})"
                                                                     for h_ in new_h_)
                                + " kept for the rest of the run; that half's held-out particles back in from the "
                                  "next search")
                    del hp_, iv_                   # (hr_: each half beside its reference for the RefShare check)
                    # Finish the local-resolution report before allocating the two padded spectra.
                    lr_it = lreg.stats(infos, msk_, res[0])
                    refine_particles.last_lr = lr_it
                    lr_report = lreg.take_resolution(infos)
                    for h in (0, 1):
                        f_, lrs_[h] = lrs_[h], None
                        r = Volume(b, dev, pad=pad, grid_correct=gc, spectrum=False)
                        r.cl = True
                        rmk_ = ref_mask(0, h)       # this half's own dynamic mask (REF_MASK_SOFT_RES), else msk_
                        if mflh_[h] < 1.0 and "signal_fraction" in infos[h]:
                            # a graded alignment mask: the mask times floor + (1 - floor) x the region's signal fraction
                            g_, rmk_ = graded_reference(f_, rmk_, mflh_[h] + (1.0 - mflh_[h]) * infos[h]["signal_fraction"],
                                                        box_a / b, mbdh_[h] * float(res[0]))
                            refine_particles.last_graded_band += int(mbdh_[h] > 0)
                        else:
                            g_ = f_ * rmk_
                        # Finish the masked half before building the padded reference.
                        share_add(0, half_real=hr_[h], mk_=rmk_)
                        hr_[h] = None
                        # The half and its masked coefficients are complete.
                        # Drop its private mask before the inverse FFT workspace.
                        del rmk_
                        if ref_masks[0] is not None:
                            ref_masks[0][h] = None
                        del f_
                        infos[h].pop("signal_fraction", None)
                        rescue_due = (rescue_frac > 0 and it + 1 in rescue_at) or it + 1 in lr_its
                        checked_ = None
                        if window_refs and 0 in share_:
                            with gpu.optional_kernel("streamed alignment reference", fallback_on_oom=True):
                                checked_ = r._stream_reference(g_, k_al_h[h], box_a / k_al_h[h], box_a)
                        if checked_ is not None:
                            share_add(0, ref_real=checked_)
                            if rescue_due:
                                r._window.checked_map = checked_
                            refs[0].append(r)
                        else:
                            r.set_real(g_)
                            if h or not window_refs:
                                g_ = None
                            lowpass(r, box_a / k_al_h[h], box_a)
                            checked_ = share_add(0, ref_real=r.real)
                            refs[0].append(r.projection_layout())
                            if g_ is not None:
                                r._window_reference(g_, k_al_h[h], (box_a / k_al_h[h], box_a),
                                                    checked_ if rescue_due else None)
                        del g_, checked_
                    del hr_
                    if it == 1 or it == n_iter - 1:
                        log(f"[3d] local regularisation: local resolution in the mask {lr_it['p05_a']:.1f} / "
                            f"{lr_it['median_a']:.1f} / {lr_it['p95_a']:.1f} A (5 / 50 / 95 %), {lr_it['at_global_pct']:.0f}% "
                            f"at the global resolution or finer, halves agree r = {lr_it['halves_r']:.2f}")
                    infos = None
            pri_ = None
            if pctx_ is not None and not use_lr:
                src_ = [v.real() for v in vols[0]]
                with prof("refs.prior"):
                    pri_ = _apply_ref_prior(ref_prior, src_, it, dict(pctx_, stage="half"))
                pri_ = None if not pri_[2] and all(w_ is None for w_ in pri_[1]) else \
                    ([None if o is x else o for o, x in zip(pri_[0], src_)], pri_[1])
                del src_
            grp_.clear()                # (the noise groups of this reconstruction: used, or not needed)
            comp_ = reals_ = cmask_ = None
            if focus is not None and not use_lr:
                # focused classification: outside the focus mask every model's reference is the models' mean (weighted
                # by their particles), so the models differ - and compete for a particle - only inside the mask, while
                # each particle is still aligned on the whole map (the rest of its density, common to every model, is
                # in effect subtracted at its current pose)
                live_ = [m_ for m_ in range(M) if alive[m_] and vols[m_][0].ft is not None]
                reals_ = {m_: [v.real() for v in vols[m_]] for m_ in live_}
                comp_ = []
                for h in (0, 1):            # each half's mean from that half's own populations: the halves stay apart
                    w_m = torch.bincount(z[(half == h).to(z.device)].to(dev).long(), minlength=M).float()
                    w_m = torch.stack([w_m[m_] for m_ in live_])
                    w_m = w_m / w_m.sum().clamp_min(1.0)
                    comp_.append(sum(w_m[q_] * reals_[m_][h] for q_, m_ in enumerate(live_)))
                del w_m
                # one mask for every model's reference (the union of theirs): a model's own solvent mask would make the
                # references differ outside the focus mask again
                cmask_ = torch.stack([hel_ref_mask(m_) for m_ in live_]).amax(0)
            dref_ = None
            mean_sh_ = None             # (shared_pose mean) each half's mean of the models, as the search aligns to it
            if (class_diff or shared_pose == "mean") and M > 1 and focus is None and not use_lr:
                live_ = [m_ for m_ in range(M) if alive[m_] and vols[m_][0].ft is not None]
                if len(live_) > 1:
                    rl_, mean_ = cd_pre_ if cd_pre_ is not None else _class_means(vols, live_, z, half, M, dev)
                    f_m = fsc_maps(mean_[0] * mask, mean_[1] * mask).nan_to_num(0).clamp(0, 0.999)
                    wm_ = torch.sqrt((2 * f_m / (1 + f_m)).clamp(0, 1))

                    def filt_(x_, w_):
                        V_ = Volume(b, dev, pad=pad)
                        V_.set_real(x_)
                        V_.filter_shells(w_)
                        return V_.real()
                    mf_ = [filt_(mean_[h], wm_) for h in (0, 1)]
                    if shared_pose == "mean":
                        mean_sh_ = mf_
                    if class_diff:
                        dref_ = {}
                        for m_ in live_:
                            f_d = fsc_maps((rl_[m_][0] - mean_[0]) * mask, (rl_[m_][1] - mean_[1]) * mask)
                            f_d = f_d.nan_to_num(0).clamp(0, 0.999)
                            wd_ = 2 * f_d / (1 + f_d)
                            dref_[m_] = [mf_[h] + filt_(rl_[m_][h] - mean_[h], wd_) for h in (0, 1)]
                    del rl_, mean_, mf_
            cd_pre_ = None
            if shared_pose == "mean" and comp_ is not None:
                mean_sh_ = comp_            # (focus mask) the composite: every model's reference outside the mask
            mrefs = None                    # (shared_pose mean) the search's two references (one per half set)
            if mean_sh_ is not None:
                live_ = [m_ for m_ in range(M) if alive[m_]]
                mk_ = cmask_ if cmask_ is not None else torch.stack([hel_ref_mask(m_) for m_ in live_]).amax(0)
                mrefs = []
                for h in (0, 1):
                    r = Volume(b, dev, pad=pad, grid_correct=gc)
                    r.cl = True
                    r.set_real(mean_sh_[h])
                    lowpass(r, box_a / k_al_h[h], box_a)
                    _real_space_constraints(r, mk_, positive=False, center=False)
                    mrefs.append(r.projection_layout())
                del mk_
            mean_sh_ = None
            for m in (range(M) if not use_lr else ()):
                rm = []
                if (comp_ is not None and m in reals_) or (dref_ is not None and m in dref_):
                    share_.pop(m, None)     # (references pooled with the other models': not compared with its halves)
                for h, v in enumerate(vols[m]):
                    if defer_start:
                        v.set_real(v_init[m][h])
                    hv_ = None
                    if m in share_:
                        try:
                            hv_ = v.real()
                        except Exception as e:  # noqa: BLE001 - (the measurement only: not made this iteration)
                            share_.pop(m, None)
                            log(f"[3d] {f'model {m + 1}: ' if M > 1 else ''}references vs halves not compared this "
                                f"iteration ({type(e).__name__})")
                    # the half map's spectrum becomes the reference (not a copy): nothing reads the solved halves again
                    # before the next back-projection solves them anew (their spectra freed below) - at box 360, pad 2,
                    # 6 GB less held through the alignment, so pad 2 fits a 24 GB card
                    r = Volume(b, dev, pad=pad, ft=v.ft, pre=v.pre, grid_correct=gc)
                    r.cl = True                         # its set_real below writes the projection layout (no copy)
                    v.ft = None
                    if comp_ is not None and m in reals_:
                        r.set_real(focus * reals_[m][h] + (1.0 - focus) * comp_[h])
                    if dref_ is not None and m in dref_:
                        r.set_real(dref_[m][h])
                    w_ = fsc_half(m, h)
                    if pri_ is not None:
                        if pri_[0][h] is not None:
                            r.set_real(pri_[0][h])
                        if pri_[1][h] is not None and pri_[1][h] is not fscs[m]:
                            w_ = torch.as_tensor(pri_[1][h], dtype=torch.float32, device=dev)
                    if w_ is not None and (M == 1 or rule_ == "best_fsc") and not wiener:
                        r.filter_shells(torch.sqrt((2 * w_ / (1 + w_)).clamp(0, 1).nan_to_num(0)))
                    lowpass(r, box_a / k_al_h[h], box_a)
                    mk_ = cmask_ if (comp_ is not None and m in reals_) else ref_mask(m, h)
                    rv_ = _real_space_constraints(r, mk_, positive=False, center=False)
                    if hv_ is not None:
                        share_add(m, rv_, hv_, mk_)
                    rm.append(r.projection_layout())
                    if defer_start and h == 0:
                        r._window_reference(rv_, k_al)
                    del rv_, mk_, hv_
                refs.append(rm)
            if M > 1 and class_power == "match" and not use_lr:
                # each half's references at one power per shell: the models compete by their structure, not by how
                # much power their maps hold
                match_class_power(refs, [m_ for m_ in range(M) if alive[m_]], b)
                refine_particles.last_class_power["passes"] += 1

            if defer_start:
                v_init = None
            for m_, sc_ in share_.items():
                try:
                    r_ = None if sc_ is None else sc_.result()
                except Exception as e:  # noqa: BLE001 - (the measurement only)
                    r_ = None
                    log(f"[3d] references vs halves not compared this iteration ({type(e).__name__})")
                if r_ is None:
                    continue
                sh_ = vl_shared_shells(r_["f_ref"], r_["f_half"], r_["n_eff"])
                e_new = dict(call=call_, it=it, model=m_ + 1, k_top=k_sh_, shells=sh_,
                             mask_frac=round(r_["mask_frac"], 4), f_ref=[round(float(x_), 4) for x_ in r_["f_ref"]],
                             f_half=[round(float(x_), 4) for x_ in r_["f_half"]])
                for l_ in (ref_share, refine_particles.ref_shared_runs):   # (an iteration done again: its last pass)
                    l_[:] = [e_ for e_ in l_ if (e_.get("call"), e_["it"], e_["model"]) != (call_, it, m_ + 1)]
                    l_.append(e_new)
                if sh_:
                    log(f"[3d] {f'model {m_ + 1}: ' if M > 1 else ''}the alignment references agree more than their "
                        f"masked half maps in {len(sh_)} shell{'s' if len(sh_) > 1 else ''} up to {box_a / max(sh_):.1f} A "
                        f"(shell {max(sh_)})")
            share_ = sc_ = r_ = None
            pri_ = comp_ = reals_ = cmask_ = dref_ = None
            ref_masks = [None] * M          # made again with the next iteration's halves (and only then)
            for vm in vols:                 # the solved halves' spectra are not read again until the next solve replaces them
                for v in vm:
                    v.ft = None
            sec_.__exit__()
            if TRACE is not None:
                _trace("iteration", it=it, refs=refs, sigma2=sigma2, scales=pscale.clone() if particle_scale else None, k_al=k_al,
                       k_al_halves=list(k_al_h),
                       al_res=al_res, b=b, half=half)
            # ---- global re-search: particles that inherited a wrong pose (mixed 2D classes) can jump
            if (it + 1) in global_at and hel is not None and hel_gp is not None:
                # helical: within the priors (rot over 360 / n, tilt and psi ranges, both polarities), shifts across the
                # axis and +-rise / 2 along it; never coarser than 15 A (a start without features - a cylinder - reports
                # ~25 A after its first iterations, and a search at that resolution kept it featureless). Several models
                # (helical classification): every segment searched in every model, each in its own frame and lattice
                g_res = max(global_res, min(al_res, 15.0))
                for h_ in hels:
                    if h_.lock_iters and it <= h_.lock_iters:
                        h_.lock_record["finest_align_a"] = round(min(h_.lock_record["finest_align_a"], g_res), 2)
                g_step = max(2.0, math.degrees(g_res / diam))
                pp_ = np.asarray(hel.psi_prior)
                ch_ = 512
                fk_ = None if hel.filament is None else \
                    torch.as_tensor(np.unique(np.asarray(hel.filament), return_inverse=True)[1].reshape(-1))
                for m_ in [q_ for q_ in range(M) if alive[q_]]:
                    tg = time.perf_counter()
                    hm_ = hels[m_]
                    n_ax = hx.parse_point_group(hm_.sym)[0]
                    gs_ = max(g_res / 4, box_a / b)
                    ng_ = int(math.floor(max(hel.perp_range_a, 0.5 * hm_.rise_a) / gs_ + 1e-6))
                    g1_ = torch.arange(-ng_, ng_ + 1, dtype=torch.float32) * gs_
                    gsh_ = torch.stack(torch.meshgrid(g1_, g1_, indexing="xy"), -1).reshape(-1, 2)
                    # per segment the best pose of each polarity (along / against the prior direction) and its score
                    best_ = {s_: (torch.full((n,), -float("inf")), torch.zeros(n, 3, 3), torch.zeros(n, 2)) for s_ in (1, -1)}
                    cur_ = torch.zeros(n)
                    for c0 in range(0, n, ch_):
                        c1 = min(n, c0 + ch_)
                        # (tilt +- 3 steps, psi +- 2 at most: the traced direction is good to ~1 deg, side views ~90; the
                        # local search covers the rest of the ranges)
                        cand = hx.prior_candidates(pp_[c0:c1], g_step, min(hel.tilt_range_deg, 3 * g_step),
                                                   min(hel.psi_range_deg, 2 * g_step), g_step, n_ax)
                        cand = torch.cat([A[c0:c1, m_].cpu()[:, None], cand], 1)             # the current pose first
                        if hm_.scan_start:      # (a start from poses without a helical record: their tilt and psi
                            # kept, rot over the whole turn - the grid above holds tilt 90 +- 3 steps only)
                            cand = torch.cat([cand, hx.start_rot_scan(A[c0:c1, m_].cpu(), g_step, n_ax)], 1)
                        ll_, tb_ = score_poses_multi(clf, idx[c0:c1], cand, t[c0:c1, m_].cpu(), refs[m_], half[c0:c1],
                                                     g_res, sigma2=sigma2, box=b, shifts=gsh_, particle_scales=pscale[c0:c1])
                        ll_, tb_ = ll_.cpu(), tb_.cpu()
                        if tl_:                 # (the current pose, candidate 0, is inside: moved back above)
                            ll_ = ll_.masked_fill(~tilt_inside(cand, tl_).cpu(), -float("inf"))
                        cur_[c0:c1] = ll_[:, 0]
                        along_ = (cand[..., :2, 2] * hel_gp[c0:c1].cpu()[:, None]).sum(-1) >= 0          # (m, J)
                        ar_ = torch.arange(c1 - c0)
                        for s_, ok_ in ((1, along_), (-1, ~along_)):
                            v_, k_ = ll_.masked_fill(~ok_, -float("inf")).max(1)
                            best_[s_][0][c0:c1], best_[s_][1][c0:c1], best_[s_][2][c0:c1] = v_, cand[ar_, k_], tb_[ar_, k_]
                        del cand, ll_, tb_
                    # the polarity: per filament from the summed score differences of its segments (one segment's choice
                    # is often noise while the map is still weakly polar; counting segments left mixed filaments), else
                    # per segment
                    dl_ = (best_[1][0] - best_[-1][0]).nan_to_num(0.0, posinf=1e6, neginf=-1e6).double()
                    # (a view limit can leave one polarity of a segment no pose: that segment's side is decided by it, and
                    # it does not weigh in its filament's sum)
                    one_ = torch.isfinite(best_[1][0]) != torch.isfinite(best_[-1][0])
                    if fk_ is not None:
                        dl_ = torch.zeros(int(fk_.max()) + 1, dtype=torch.float64).index_add_(
                            0, fk_, torch.where(one_, torch.zeros_like(dl_), dl_))[fk_]
                    pos_ = torch.where(one_, torch.isfinite(best_[1][0]), dl_ >= 0)
                    v_ = torch.where(pos_, best_[1][0], best_[-1][0])
                    pol_now = hx.polarity(A[:, m_].cpu(), hel_gp.cpu()) > 0
                    take = (v_ > cur_ + 3.0) | (pol_now != pos_)
                    sel_ = torch.nonzero(take).squeeze(1)
                    if len(sel_):
                        ps_ = pos_[sel_][:, None]
                        A[sel_.to(dev), m_] = torch.where(ps_[:, :, None], best_[1][1][sel_], best_[-1][1][sel_]).to(dev)
                        t[sel_.to(dev), m_] = torch.where(ps_, best_[1][2][sel_], best_[-1][2][sel_]).to(dev)
                    log(f"[helical] {f'class {m_ + 1}: ' if M > 1 else ''}search within the priors at {g_res:.0f} A "
                        f"({g_step:.1f} deg, {len(gsh_)} shifts): {len(sel_) / n * 100:.1f}% of particles took a new pose, "
                        f"{int((pol_now != pos_).sum())} turned round ({time.perf_counter() - tg:.1f}s)")
                step = max(step, g_step / 2)
                floor_hit = False           # a coarser grid again: the posterior floor is found anew
            elif M == 1 and (it + 1) in global_at:
                g_res = max(global_res, al_res)
                g_step = global_step(g_res, diam, n_ops=len(g_ops) if g_ops is not None else 1)
                tg = time.perf_counter()
                gs_ = slice(0, n_e)         # (coarse_sample: before coarse_until, the sample's rows)
                beam_ = global_method == "beam" and g_res < BEAM_FROM_A
                if beam_:
                    from . import fastsearch as fs_
                    Ag, llg, llc, tg_ = fs_.beam_search_multi(
                        clf, idx[:n_e], A[gs_, 0], t[gs_, 0], refs[0], half[:n_e], g_res, g_step, sigma2, box=b,
                        log=log, particle_scales=pscale[gs_], ops=g_ops, ori_prior=ori_prior, tilt_limit=tl_,
                        opts=fs_.BeamOptions(low_weight=float(global_low_weight)))
                    # every candidate came from the whole grid and the polish: the pose found is taken (no margin for
                    # the start pose, whose score against this reference includes its fit to the reference's noise)
                    take = torch.ones(n_e, dtype=torch.bool, device=Ag.device)
                    t[gs_, 0] = tg_.to(t.device)
                else:
                    Ag, llg, llc = global_search_multi(clf, idx[:n_e], A[gs_, 0], t[gs_, 0], refs[0], half[:n_e], g_res,
                                                       g_step, sigma2, box=b, log=log, particle_scales=pscale[gs_], ops=g_ops,
                                                       ori_prior=ori_prior, tilt_limit=tl_)
                    # adopt the global pose only if it is clearly better (a few units of log-likelihood): grid noise
                    # between equivalent poses must not move particles around
                    take = llg > llc + RESCUE_GAIN
                if take.any():
                    Ae_ = A[gs_, 0]             # (a view: the assignment below writes into A)
                    Qs = Ag[take].transpose(1, 2)[:, None] @ (Ae_[take][:, None] @ ops[None])   # vs every equivalent pose
                    d = torch.rad2deg(torch.arccos(((Qs.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))).min(1).values
                    Ae_[take] = Ag[take]
                    del Ae_
                    big = d > 3 * g_step
                    log(f"[3d] {'beam ' if beam_ else ''}global search at {g_res:.0f} A "
                        f"({g_step:.1f} deg): {float(take.float().mean()) * 100:.1f}% of particles "
                        f"{'took the pose found' if beam_ else 'improved'}, {float(big.float().sum()) / n_e * 100:.1f}% moved to a different view "
                        f"({time.perf_counter() - tg:.1f}s)")
                step = max(step, g_step / 2)                                 # resume local search around the new poses
                floor_hit = False           # a coarser grid again: the posterior floor is found anew
            elif M > 1 and hel is None and (it + 1) in global_at:
                # several models (HeteroRefine): every particle searched again in every live model, each against that
                # model's half references (grid search, a pose taken when it scores 3 above the current one); the
                # class is then chosen by the next E-step as always
                g_res = max(global_res, al_res)
                g_step = global_step(g_res, diam, n_ops=len(g_ops) if g_ops is not None else 1)
                tg = time.perf_counter()
                moved_ = []
                for m_ in [q_ for q_ in range(M) if alive[q_]]:
                    Ag, llg, llc = global_search_multi(clf, idx[:n_e], A[:n_e, m_], t[:n_e, m_], refs[m_], half[:n_e],
                                                       g_res, g_step, sigma2, box=b, log=log,
                                                       particle_scales=pscale[:n_e], ops=g_ops, ori_prior=ori_prior,
                                                       tilt_limit=tl_)
                    take = llg > llc + RESCUE_GAIN
                    if take.any():
                        Ae_ = A[:n_e, m_]
                        Ae_[take] = Ag[take].to(Ae_.dtype)
                        A[:n_e, m_] = Ae_
                    moved_.append(float(take.float().mean()) * 100)
                log(f"[3d] global search at {g_res:.0f} A ({g_step:.1f} deg) in every class: "
                    + ", ".join(f"{p_:.1f}%" for p_ in moved_) + f" of particles improved "
                    f"({time.perf_counter() - tg:.1f}s)")
                step = max(step, g_step / 2)
                floor_hit = False
            due_ = hold_ = ann_act = False
            if ann is not None and M == 1:
                if ann_n < ann["n"]:
                    due_ = ((it + 1) in ann["at"]) if ann["at"] else (al_res <= float(ann["from_res_a"]))
                    # (the weights are likelihood ratios: not before the noise spectrum is measured - the first
                    # iteration of a run without noise_start scores with a spectrum of ones)
                    due_ = due_ and (sigma2 is not None or noise_model != "residual" or bool(ann["at"]))
                hold_ = not due_ and bool(ann["hold"]) and ann_n >= ann["n"] and ann_sup is not None
                if not due_ and not hold_:
                    ann_sup = None          # (its last support went into this iteration's reconstruction)
                if hold_:                   # (rescore_every) the kept candidates stay as they are in the other iterations
                    ann_held += 1
                    ann_act = (ann_held - 1) % max(1, int(ann["rescore_every"])) == 0
            ann_act = due_ or (hold_ and ann_act)
            # (active_set) a pass at the finest step after the first one there searches one block of the particles;
            # the others keep what their last search gave them (pose, support, scale, fit, kept candidates' weights)
            act_part = None
            if (act is not None and it > 0 and step_scale is None and FAST_STEPS and settled and not soft_on
                    and (step <= step_min * 1.001 or floor_hit) and prev_step is not None and abs(step - prev_step) < 1e-6
                    and not due_ and TRACE is None and (trials is None or trials["chosen"] is not None)
                    and it + 1 >= relax_iters and (not marg or marg_w is not None) and act_med is not None
                    and it + 1 > conv_from
                    and (act_k > 0 or n_iter - it >= 2) and cs_e(it - 1) >= n):
                # (the first block's pass only where two or more passes over every particle would follow: with one
                # left the sweep has nothing to save; coarse_sample: only after a pass over every particle)
                if act_rest:            # the rest of the pass: the particles the probe left out
                    rr_ = torch.nonzero(act_blk != (act_b - 1) % act["blocks"]).squeeze(1)
                    act_part = (rr_, torch.full((len(rr_),), n / max(1, len(rr_)), device=dev))
                else:
                    fm_ = act_force         # (and the particles whose pose was set outside the local search)
                    act_part = _as.pick(act_blk, act_b, act["blocks"], fm_ if bool(fm_.any()) else None)
                if len(act_part[0]) < 1 or len(act_part[0]) >= n:
                    act_part = None
            if ann_act and due_ and ann_n == 0 and (float(ann["min_shared"]) > 0 or float(ann["max_decided"]) < 1) \
                    and n > 4 * int(ann["probe"]):
                # (probe) the search on a random sample first: where nearly every particle of it has one candidate
                # with all the weight there is nothing to share, and the search of the whole set (about a
                # millisecond per particle), the kept candidates and their insertions would cost time for the map of
                # the run without the option - which this run then is
                from . import fastsearch as fs_
                tp_ = time.perf_counter()
                T_ = float(ann["temps"][0])
                a_res = max(al_res, float(ann["res_a"] or 0.0), float(ann["min_res_a"] or 0.0))
                a_step = global_step(a_res, diam, n_ops=len(g_ops) if g_ops is not None else 1)
                sp_ = torch.randperm(n, generator=torch.Generator().manual_seed(7))[:int(ann["probe"])].sort().values
                sd_ = sp_.to(dev)
                _, _, lp_, _ = fs_.basin_candidates(
                    clf, idx[sp_], A[sd_, 0], t[sd_, 0], refs[0], half[sp_] if half.device.type == "cpu" else half[sd_],
                    a_res, a_step, sigma2, particle_scales=pscale[sd_], k=int(ann["k"]), min_deg=float(ann["min_deg"]),
                    min_shift=float(ann["min_shift"]), shift_radius_a=float(ann["shift_radius_a"]),
                    shift_step_a=float(ann["shift_step_a"]), shift_res_a=max(a_res, float(ann["shift_res_a"])),
                    shift_step_deg=float(ann["shift_step_deg"]), far_frac=float(ann["far_frac"]),
                    far_margin=float(ann["far_margin"]), ops=g_ops, ori_prior=ori_prior, tilt_limit=tl_, box=b, log=log,
                    opts=_am.search_options(ann))
                wp_ = _am.basin_weights(lp_, T_, float(ann["prune"]))
                shared_ = float((1.0 - wp_.max(1).values).mean())
                np_ = float((wp_ > 0).sum(1).float().mean())
                dec_s = float(_am.basin_weights(lp_, 2.0, 0.0).max(1).values.median())
                dec_sn = _am.decided(dec_s, int(ann["k"]))
                del lp_, wp_, sd_
                if float(ann["max_decided"]) < 1 and dec_sn >= float(ann["max_decided"]):
                    log(f"[3d] annealed basins at {a_res:.1f} A: in a sample of {len(sp_)} particles the median "
                        f"particle's best candidate holds {dec_s:.2f} of its weight (T = 2; {dec_sn:.2f} of the way "
                        f"from equal weights to one pose, at least {float(ann['max_decided']):g}): the poses are "
                        f"decided - the option is off for this run ({time.perf_counter() - tp_:.0f}s)")
                    refine_particles.last_anneal.append(dict(it=it + 1, skipped=True, reason="decided",
                                                             decided=round(dec_s, 3), decided_share=round(dec_sn, 3),
                                                             sample=int(len(sp_)), res_a=round(a_res, 2),
                                                             seconds=round(time.perf_counter() - tp_, 1)))
                    ann = ann_sup = None
                    due_ = hold_ = ann_act = False
                elif shared_ < float(ann["min_shared"]):
                    log(f"[3d] annealed basins at {a_res:.1f} A: in a sample of {len(sp_)} particles the candidates other "
                        f"than the best hold {shared_:.3f} of a particle's weight on average ({np_:.2f} poses per "
                        f"particle; under {float(ann['min_shared']):g}): the poses are decided and there is nothing to "
                        f"share - the option is off for this run ({time.perf_counter() - tp_:.0f}s)")
                    refine_particles.last_anneal.append(dict(it=it + 1, skipped=True, reason="decided",
                                                             shared=round(shared_, 4), n_poses=round(np_, 2),
                                                             sample=int(len(sp_)), res_a=round(a_res, 2),
                                                             seconds=round(time.perf_counter() - tp_, 1)))
                    ann = ann_sup = None
                    due_ = hold_ = ann_act = False
                else:
                    log(f"[3d] annealed basins: in a sample of {len(sp_)} particles the candidates other than the best "
                        f"hold {shared_:.3f} of a particle's weight on average ({np_:.2f} poses per particle; the "
                        f"median particle's best {dec_s:.2f} at T = 2, {dec_sn:.2f} decided): every particle is searched "
                        f"({time.perf_counter() - tp_:.0f}s)")
                    ann_probed = True
            if ann_act:
                from . import fastsearch as fs_
                ta_ = time.perf_counter()
                T_ = float(ann["temps"][ann_n]) if due_ else float(ann["t_end"])
                a_res = max(al_res, float(ann["res_a"] or 0.0), float(ann["min_res_a"] or 0.0))
                a_step = global_step(a_res, diam, n_ops=len(g_ops) if g_ops is not None else 1)
                sub_ = ann_rs = None
                if ann_amb is not None and float(ann["ambiguous"]) > 0 and ann_n > 0:
                    sub_ = torch.nonzero(ann_amb).squeeze(1)
                st_a = dict(keep_far=True) if ANNEAL_HOOK is not None else {}
                n_s = int(ann["searches"] or 0)
                if ann_sup is not None and (hold_ or (n_s > 0 and ann_n >= n_s)):
                    # the kept candidates and the current pose scored again against this iteration's references
                    # ((active_set) a block's pass: the block's particles only; the others keep their weights)
                    ann_rs = act_part[0] if (act_part is not None and hold_) else None
                    sl_ = slice(None) if ann_rs is None else ann_rs
                    sc_ = slice(None) if ann_rs is None else ann_rs.cpu()
                    Ac_ = torch.cat([A[sl_, 0][:, None], ann_sup[0][sl_]], 1)
                    tc_ = torch.cat([t[sl_, 0][:, None], ann_sup[1][sl_]], 1)
                    vc_ = torch.isfinite(ann_sup[4][sl_]) & ((ann_sup[2][sl_] > 0) if hold_ else True)   # (hold: pruned ones gone)
                    vc_ = torch.cat([torch.ones((len(vc_), 1), dtype=torch.bool, device=dev), vc_], 1)
                    Ar_, tr_, lr_ = fs_.rescore_candidates_multi(
                        clf, idx[sc_], Ac_, tc_, vc_, refs[0], half[sc_], a_res,
                        0.0 if hold_ else float(ann["final_step_deg"]), sigma2,
                        particle_scales=pscale[sl_], box=b, ori_prior=ori_prior)
                    Ak_, tk_, lk_, cur_ = fs_.merge_candidates(Ar_, tr_, lr_, A[sl_, 0], t[sl_, 0], g_ops, int(ann["k"]),
                                                               float(ann["min_deg"]), float(ann["min_shift"]))
                    st_a["rescored"] = True
                    del Ac_, tc_, vc_, Ar_, tr_, lr_
                elif sub_ is None:
                    Ak_, tk_, lk_, cur_ = fs_.basin_candidates(
                        clf, idx, A[:, 0], t[:, 0], refs[0], half, a_res, a_step, sigma2, particle_scales=pscale,
                        k=int(ann["k"]), min_deg=float(ann["min_deg"]), min_shift=float(ann["min_shift"]),
                        shift_radius_a=float(ann["shift_radius_a"]), shift_step_a=float(ann["shift_step_a"]),
                        shift_res_a=max(a_res, float(ann["shift_res_a"])), shift_step_deg=float(ann["shift_step_deg"]),
                        far_frac=float(ann["far_frac"]), far_margin=float(ann["far_margin"]), ops=g_ops,
                        ori_prior=ori_prior, tilt_limit=tl_, box=b, log=log, stats=st_a,
                        opts=_am.search_options(ann))
                else:
                    K_ = int(ann["k"])
                    Ak_ = A[:, 0][:, None].repeat(1, K_, 1, 1)
                    tk_ = t[:, 0][:, None].repeat(1, K_, 1)
                    lk_ = torch.full((n, K_), -float("inf"), device=dev)
                    lk_[:, 0] = 0.0
                    cur_ = torch.zeros((n, K_), dtype=torch.bool, device=dev)
                    cur_[:, 0] = True
                    if len(sub_):
                        sc_ = sub_.cpu()
                        r_ = fs_.basin_candidates(
                            clf, idx[sc_], A[sub_, 0], t[sub_, 0], refs[0], half[sc_] if half.device.type == "cpu" else half[sub_],
                            a_res, a_step, sigma2, particle_scales=pscale[sub_],
                            k=K_, min_deg=float(ann["min_deg"]), min_shift=float(ann["min_shift"]),
                            shift_radius_a=float(ann["shift_radius_a"]), shift_step_a=float(ann["shift_step_a"]),
                            shift_res_a=max(a_res, float(ann["shift_res_a"])), shift_step_deg=float(ann["shift_step_deg"]),
                            far_frac=float(ann["far_frac"]), far_margin=float(ann["far_margin"]), ops=g_ops,
                            ori_prior=ori_prior, tilt_limit=tl_, box=b, log=log, stats=st_a,
                        opts=_am.search_options(ann))
                        Ak_[sub_], tk_[sub_], lk_[sub_], cur_[sub_] = r_
                far_ = st_a.pop("_far", None)
                st_a.pop("keep_far", None)
                # how decided the poses are: the median particle's largest weight at T = 2 (the local marginalisation's
                # temperature, whatever this iteration's). Below min_decided at the first search the refinement is
                # not finding the particles' poses and sharing them among candidates only spreads noise: the option
                # is turned off for this run and the poses stay as they were (annealmarg.DEFAULTS)
                dec_ = float(_am.basin_weights(lk_, 2.0, 0.0).max(1).values.median())
                dec_n = _am.decided(dec_, int(ann["k"]))
                if due_ and ann_n == 0 and dec_n < float(ann["min_decided"]):
                    log(f"[3d] annealed basins at {a_res:.1f} A: the median particle's best candidate holds {dec_:.2f} of "
                        f"its weight (T = 2; {dec_n:.2f} of the way from equal weights to one pose, under "
                        f"{float(ann['min_decided']):g}): the poses are not decided well enough "
                        f"to share particles among candidates - the option is off for this run "
                        f"({time.perf_counter() - ta_:.0f}s)")
                    refine_particles.last_anneal.append(dict(it=it + 1, skipped=True, decided=round(dec_, 3),
                                                             decided_share=round(dec_n, 3),
                                                             res_a=round(a_res, 2),
                                                             seconds=round(time.perf_counter() - ta_, 1)))
                    ann = ann_sup = None
                    del Ak_, tk_, lk_, cur_
                    due_ = hold_ = ann_act = False
                elif (due_ and ann_n == 0 and not ann_probed and float(ann["max_decided"]) < 1
                      and dec_n >= float(ann["max_decided"])):
                    # (a set too small for the sample: max_decided on the search itself)
                    log(f"[3d] annealed basins at {a_res:.1f} A: the median particle's best candidate holds {dec_:.2f} of "
                        f"its weight (T = 2; {dec_n:.2f} of the way from equal weights to one pose, at least "
                        f"{float(ann['max_decided']):g}): the poses are decided - the option is off for this run "
                        f"({time.perf_counter() - ta_:.0f}s)")
                    refine_particles.last_anneal.append(dict(it=it + 1, skipped=True, reason="decided",
                                                             decided=round(dec_, 3), decided_share=round(dec_n, 3),
                                                             res_a=round(a_res, 2),
                                                             seconds=round(time.perf_counter() - ta_, 1)))
                    ann = ann_sup = None
                    del Ak_, tk_, lk_, cur_
                    due_ = hold_ = ann_act = False
                elif due_ and ann_n == 0 and float(ann["min_shared"]) > 0:
                    # (a set too small for the sample: the same test on the search itself)
                    sh_ = float((1.0 - _am.basin_weights(lk_, T_, float(ann["prune"])).max(1).values).mean())
                    if sh_ < float(ann["min_shared"]):
                        log(f"[3d] annealed basins at {a_res:.1f} A: the candidates other than the best hold {sh_:.3f} of "
                            f"a particle's weight on average (under {float(ann['min_shared']):g}): the poses are "
                            f"decided and there is nothing to share - the option is off for this run "
                            f"({time.perf_counter() - ta_:.0f}s)")
                        refine_particles.last_anneal.append(dict(it=it + 1, skipped=True, reason="decided",
                                                                 shared=round(sh_, 4), res_a=round(a_res, 2),
                                                                 seconds=round(time.perf_counter() - ta_, 1)))
                        ann = ann_sup = None
                        del Ak_, tk_, lk_, cur_
                        due_ = hold_ = ann_act = False
            if ann_act and due_ and ann_n == 0 and int(ann["extend_to"]) > n_iter and n_stop == n_iter:
                # (extend_to) the option stays on: more iterations, the annealed ones to the new one before the last
                n_old = n_iter
                n_iter = n_stop = int(ann["extend_to"])
                more_ = bool(ann["at"]) and ann["at"][-1] == n_old - 1
                if more_:
                    ann["at"] = tuple(ann["at"]) + tuple(range(n_old, n_iter))
                    ann["n"] = len(ann["at"])
                    ann["temps"] = _am.schedule(ann["n"], float(ann["t_start"]), float(ann["t_end"]))
                    T_ = float(ann["temps"][0])
                log(f"[3d] the poses are not decided: {n_iter} iterations instead of {n_old}"
                    f"{f', the candidates searched again to iteration {n_iter - 1}' if more_ else ''}")
            if ann_act:
                pr_ = float(ann["hold_prune"] if hold_ and ann["hold_prune"] else ann["prune"])
                wk_ = _am.basin_weights(lk_, T_, pr_)
                if due_ and float(ann["single_above"]) > 0:
                    # decided particles keep their best candidate alone (lk_ is best first)
                    one_ = wk_.max(1).values >= float(ann["single_above"])
                    lk_[:, 1:] = lk_[:, 1:].masked_fill(one_[:, None], -float("inf"))
                    cur_[:, 1:] &= ~one_[:, None]
                    wk_ = _am.basin_weights(lk_, T_, pr_)
                    st_a["single"] = round(float(one_.float().mean()), 4)
                    del one_
                sl_ = slice(None) if ann_rs is None else ann_rs       # (active_set: the rows scored, None: all)
                ar_s = torch.arange(len(lk_), device=dev)
                has_c = cur_.any(1)
                ci_ = cur_.float().argmax(1)
                ll_c = torch.where(has_c, lk_[ar_s, ci_], torch.full_like(lk_[:, 0], -float("inf")))
                main_ = torch.where(has_c & (lk_[:, 0] - ll_c <= float(ann["adopt"])), ci_, torch.zeros_like(ci_))
                Am_, tm_ = Ak_[ar_s, main_], tk_[ar_s, main_]
                Qs = Am_.transpose(1, 2)[:, None] @ (A[sl_, 0][:, None] @ ops[None])
                d_ = torch.rad2deg(torch.arccos(((Qs.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))).min(1).values
                ds_ = (tm_ - t[sl_, 0]).norm(dim=1)
                A[sl_, 0], t[sl_, 0] = Am_, tm_
                act_force[sl_] |= ~(has_c & (main_ == ci_))      # (active_set) a pose that jumped to another candidate
                w0_ = wk_[ar_s, main_]
                wa_ = wk_.clone()
                wa_[ar_s, main_] = 0.0
                if not ann["insert_others"]:
                    wa_.zero_()
                wmax_ = wk_.max(1).values
                if ann_rs is None:
                    ann_sup = [Ak_, tk_, wa_, w0_, lk_]
                    ann_amb = wmax_ < float(ann["ambiguous"]) if float(ann["ambiguous"]) > 0 else None
                else:                   # the block's rows into copies (the kept insertions' record reads the old ones)
                    ann_sup = [x_.clone() for x_ in ann_sup]
                    for x_, v_ in zip(ann_sup, (Ak_, tk_, wa_, w0_, lk_)):
                        x_[ann_rs] = v_
                    if ann_amb is not None:
                        ann_amb[ann_rs] = wmax_ < float(ann["ambiguous"])
                last_ = due_ and ann_n + 1 == ann["n"]
                if last_ and float(ann["peak_weight"]) > 0:
                    pk_ = _am.basin_weights(lk_, float(ann["t_end"]), 0.0).max(1).values
                    ann_pw = pk_.clamp(0, 1) ** float(ann["peak_weight"])
                    ann_pw = ann_pw / ann_pw.mean().clamp_min(1e-6)
                rec_ = dict(it=it + 1, hold=hold_, T=round(T_, 3), res_a=round(a_res, 2), step_deg=round(a_step, 2),
                            searched=(n if sub_ is None else int(len(sub_))) if ann_rs is None else int(len(ann_rs)),
                            n_poses=round(float((wk_ > 0).sum(1).float().mean()), 2),
                            top_weight_median=round(float(wmax_.median()), 3), decided=round(dec_, 3),
                            decided_share=round(dec_n, 3),
                            top_weight_q10=round(float(torch.quantile(wmax_[::max(1, len(wmax_) // 100000)], 0.1)), 3),
                            pose_weight_median=round(float(w0_.median()), 3),
                            moved_10deg=round(float((d_ > 10).float().mean()), 4),
                            moved_8a=round(float((ds_ > 8).float().mean()), 4),
                            seconds=round(time.perf_counter() - ta_, 1), **st_a)
                refine_particles.last_anneal.append(rec_)
                log(f"[3d] {'kept' if hold_ else 'annealed'} basins at {a_res:.1f} A ({a_step:.1f} deg), T {T_:.2f}: {rec_['n_poses']:.2f} poses "
                    f"per particle, largest weight median {rec_['top_weight_median']:.2f} (10 % below "
                    f"{rec_['top_weight_q10']:.2f}), {rec_['moved_10deg'] * 100:.1f}% moved > 10 deg, "
                    f"{rec_['moved_8a'] * 100:.1f}% > 8 A, {st_a.get('far', 0)} searched about a second centre "
                    f"({rec_['seconds']:.0f}s)")
                if ANNEAL_HOOK is not None:
                    ANNEAL_HOOK(it + 1, dict(A=Ak_, t=tk_, ll=lk_, w=wk_, main=main_, T=T_, far=far_))
                if due_:
                    ann_n += 1
                    step = max(step, float(ann["final_step_deg"]))  # the local search resumes around the candidates
                    floor_hit = False
            if tl_research is not None and len(tl_research):
                # the starting poses the view limit moved to its edge: searched over the views inside it (the global
                # search's grid within the limit), the pose found kept when it fits better than the one at the edge
                w_ = tl_research
                tl_research = None
                g_res = max(global_res, al_res)
                g_step = global_step(g_res, diam, n_ops=len(g_ops) if g_ops is not None else 1)
                tg = time.perf_counter()
                Ag, llg, llc = global_search_multi(clf, idx[w_], A[w_, 0], t[w_, 0], refs[0], half[w_], g_res, g_step, sigma2,
                                                   box=b, log=log, particle_scales=pscale[w_], ops=g_ops, ori_prior=ori_prior,
                                                   tilt_limit=tl_)
                take = (llg > llc).cpu()
                if take.any():
                    A[w_[take].to(dev), 0] = Ag[take.to(Ag.device)].to(dev)
                refine_particles.last_search_limits["searched_again_took"] = int(take.sum())
                log(f"[3d] view limit: the {len(w_)} poses moved to its edge searched over the views inside it at "
                    f"{g_res:.0f} A ({g_step:.1f} deg): {int(take.sum())} took the pose found, the rest stay at the edge "
                    f"({time.perf_counter() - tg:.1f}s)")
            # ---- rescue: the worst-fitting particles searched again over all orientations AND a wide shift range
            sec_ = prof("rescue")
            sec_.__enter__()
            late_ = (it + 1) in lr_its
            # (anneal_basins rescue False) an iteration that searched or kept candidates needs no rescue: the search
            # covered every orientation and the shift range, and the kept candidates hold the alternatives
            ann_no_rescue = ann is not None and not ann["rescue"] and (due_ or hold_)
            if late_ and ann_no_rescue and (M == 1 or focus is not None) and it > 0:
                log(f"[3d] late rescue at iteration {it + 1} not run: the annealed candidates already cover every "
                    f"orientation and the shift range")
            # (rescue_cross, research) several models without a focus mask: every particle against EVERY class's references
            cross_ = bool(rescue_cross) and M > 1 and focus is None and not late_
            xb_ = None                  # (rescue_cross) per particle: best current-pose fit and best found pose over the classes
            if (M == 1 or focus is not None or cross_) and ((rescue_frac > 0 and (it + 1) in rescue_at) or late_) and it > 0 and not ann_no_rescue:
                tr_ = time.perf_counter()
                med_, cut_ = rescue_cut(score, dgrp, lr_frac if late_ else rescue_frac)
                rel_ = score / med_[dgrp]
                w_ = torch.nonzero(rel_ <= cut_).squeeze(1).cpu()
                if n_e < n:         # (coarse_sample) the sample only
                    w_ = w_[w_ < n_e]
                w_all_ = w_
                moved_n_ = 0            # particles that took a pose found by this rescue (every group)
                # focused (several models): each class's particles against that class's references (identical to the
                # others' outside the focus mask); one model: model 0
                groups_ = [(0, w_all_)] if M == 1 else [(m_, w_all_ if cross_ else w_all_[z[w_all_.to(z.device)].cpu() == m_])
                                                        for m_ in range(M) if alive[m_]]
                for mm_, w_ in groups_:
                    if len(w_) == 0:
                        continue
                    r_res = max(LATE_RESCUE_RES if late_ else rescue_res, al_res)
                    p_res = al_res if late_ else max(al_res, 8.0)     # (late: candidates decided at the current resolution)
                    rescue_shift_ = LATE_RESCUE_SHIFT if late_ else rescue_shift
                    rb_, rrefs_ = b, refs[mm_]
                    if RESCUE_CROP and os.environ.get("CELERIS_RESCUE_CROP", "1") != "0":     # every band of the rescue (r_res, m_res, p_res) lies inside p_res + 4 shells
                        rb_ = min(b, 2 * int(math.ceil(box_a / p_res)) + 8)
                        if rb_ < b:
                            rrefs_ = []
                            for r_ in refs[mm_]:
                                v_ = Volume(rb_, dev, pad=2, grid_correct=True, spectrum=False)
                                v_.set_real(_to_box(r_, rb_, dev) * (rb_ / b) ** 2)     # projections in the images' units
                                rrefs_.append(v_.projection_layout())
                    # the late rescue's wide search (r_res) on a box of its own: its scores need only r_res + 4 shells, and
                    # its box was the one of the decision at the current resolution (our C3 set, 3.3 A: box 254, the 12 A search
                    # 92 of 119 s; on a box of 78 45 of 73 s, the same poses: 3.256 A, 8.9 % > 5 deg from cryoSPARC's either
                    # way). Not for the early rescues: there it saved nothing and moved the results a little (guard CB1
                    # -0.004, T20S +0.001 map-model band: a different path, not a better one)
                    sb_, srefs_ = rb_, rrefs_
                    if late_ and RESCUE_CROP and os.environ.get("CELERIS_RESCUE_CROP", "1") != "0":
                        sb_ = min(rb_, 2 * int(math.ceil(box_a / r_res)) + 8)
                        if sb_ < rb_:
                            srefs_ = []
                            for r_ in refs[mm_]:
                                v_ = Volume(sb_, dev, pad=2, grid_correct=True, spectrum=False)
                                v_.set_real(_to_box(r_, sb_, dev) * (sb_ / b) ** 2)
                                srefs_.append(v_.projection_layout())
                    Rp_ = (rotz(torch.arange(-2, 3, dtype=torch.float32) * 1.5)[:, None] @ local_rotations(1.5, 2)[None]).reshape(-1, 3, 3)
                    gp_ = torch.arange(-3.0, 3.01, 1.5)
                    fine_ = torch.stack(torch.meshgrid(gp_, gp_, indexing="xy"), -1).reshape(-1, 2)
                    if rescue_topk > 1:      # the first polish leaves ~ +-s1/4 and +-g1/4: a 3 x 3 x 3 rotation, 3 x 3 shift grid
                        Rp_ = (rotz(torch.tensor([-1.5, 0.0, 1.5]))[:, None] @ local_rotations(1.5, 1)[None]).reshape(-1, 3, 3)
                        gp_ = torch.tensor([-1.5, 0.0, 1.5])
                        fine_ = torch.stack(torch.meshgrid(gp_, gp_, indexing="xy"), -1).reshape(-1, 2)
                        # coarse to fine: the right pose is often not the single best on a coarse grid at low resolution (one of our data sets:
                        # our likelihood prefers cryoSPARC's pose for 57% of the misassigned particles at 30 A, 85% at 10 A), so
                        # keep the best rescue_topk (orientation, shift) hypotheses of a cheap wide search, polish each with the
                        # current pose at ~12 A, and the best 3 at p_res
                        s1_ = global_step(r_res, diam, n_ops=len(g_ops) if g_ops is not None else 1)
                        if late_:       # (a coarser wide grid: its candidates are polished and decided again)
                            s1_ = s1_ * LATE_RESCUE_STEP_SCALE
                        g1_ = max(3.0, r_res / 3)       # r_res / 5: same poses and maps, the search 2x slower (HCN1 = EMPIAR-10081, and one of our data sets)
                        gg_ = torch.arange(-rescue_shift_, rescue_shift_ + 0.01, g1_)
                        wide_ = torch.stack(torch.meshgrid(gg_, gg_, indexing="xy"), -1).reshape(-1, 2)
                        # (CELERIS_LATE_POLISH=K[:search], research) a late rescue keeps K candidates, and with
                        # :search polishes them at its search resolution on the search's box
                        kq_, pol_s_ = rescue_topk, False
                        if late_ and os.environ.get("CELERIS_LATE_POLISH"):
                            lp_ = os.environ["CELERIS_LATE_POLISH"].split(":")
                            kq_, pol_s_ = max(2, int(lp_[0])), "search" in lp_[1:]
                        Ak_, _, _, tk_ = global_search_multi(clf, idx[w_], A[w_, mm_], t[w_, mm_], srefs_, half[w_], r_res, s1_, sigma2,
                                                       box=sb_, log=log, shifts=wide_, topk=4 * kq_,
                                                       particle_scales=pscale[w_], ops=g_ops, ori_prior=ori_prior,
                                                       tf32=RESCUE_TF32, tilt_limit=tl_)
                        ts_ = [time.perf_counter() - tr_]
                        # neighbours of one basin crowd the top of the list: keep rescue_topk distinct ones
                        kk_ = distinct_candidates(Ak_, tk_, ops, kq_, 2 * s1_, 2 * g1_, dev=dev).cpu()
                        ar0_ = torch.arange(len(w_))[:, None]
                        Ak_ = Ak_[ar0_.to(Ak_.device), kk_.to(Ak_.device)].cpu()             # (indexed where they are: not
                        tk_ = tk_[ar0_.to(tk_.device), kk_.to(tk_.device)].cpu()             # all 4 x K copied to the host)
                        Ac_ = torch.cat([A[w_, mm_].cpu()[:, None], Ak_.cpu()], 1)               # (w, K+1): current first
                        tc_ = torch.cat([t[w_, mm_].cpu()[:, None], tk_.cpu()], 1)
                        Ak_ = tk_ = kk_ = None
                        m_res = max(al_res, min(6.0, r_res)) if late_ else max(al_res, min(12.0, r_res))
                        if pol_s_:
                            m_res = max(al_res, r_res)
                        h1_ = s1_ / 2
                        R1_ = (rotz(torch.tensor([-h1_, 0.0, h1_]))[:, None] @ local_rotations(h1_, 1)[None]).reshape(-1, 3, 3)
                        o1_ = torch.tensor([-g1_ / 2, 0.0, g1_ / 2])
                        off1_ = torch.stack(torch.meshgrid(o1_, o1_, indexing="xy"), -1).reshape(-1, 2)
                        nK_, nR_ = Ac_.shape[1], len(R1_)
                        # (the K x 27 neighbours of every particle's candidates made, scored and reduced to the best
                        # neighbour of each candidate one block of particles at a time: _Cands / reduce)
                        nb_ = _Cands(Ac_, R1_)

                        def red1_(ll, ts, lo, hi, nb_=nb_):
                            m_ = hi - lo
                            ll, ts = ll.reshape(m_, nK_, nR_), ts.reshape(m_, nK_, nR_, 2)
                            v1, k1 = ll.max(2)                                                 # best neighbour per candidate
                            ar, kr = torch.arange(m_)[:, None], torch.arange(nK_)[None]
                            return v1, nb_.pick(lo, hi, kr * nR_ + k1), ts[ar, kr, k1]
                        v1_, A1_, t1_ = score_poses_multi(clf, idx[w_], nb_, _CandShifts(tc_, nR_), srefs_ if pol_s_ else rrefs_,
                                                          half[w_], m_res, sigma2=sigma2, box=sb_ if pol_s_ else rb_,
                                                          shifts=off1_, particle_scales=pscale[w_],
                                                          ori_prior=sc_prior, t_blocks=nK_, reduce=red1_)
                        ts_.append(time.perf_counter() - tr_)
                        ar_ = torch.arange(len(w_))[:, None]
                        top3 = torch.topk(v1_[:, 1:], min(3, nK_ - 1), dim=1).indices + 1      # best 3 new candidates
                        Ag = A1_[ar_, top3]
                        tg = t1_[ar_, top3]
                        v1_ = A1_ = t1_ = Ac_ = tc_ = nb_ = None
                        nb_ = _Cands(Ag, Rp_)
                        found = score_poses_multi(clf, idx[w_], nb_, _CandShifts(tg, len(Rp_)), rrefs_, half[w_], p_res,
                                                  sigma2=sigma2, box=rb_, shifts=fine_, particle_scales=pscale[w_],
                                                  ori_prior=sc_prior, t_blocks=Ag.shape[1], reduce=_best_of(nb_))
                        Ag = tg = nb_ = None
                        ts_.append(time.perf_counter() - tr_)
                    else:
                        gg_ = torch.arange(-rescue_shift_, rescue_shift_ + 0.01, 3.0)
                        wide_ = torch.stack(torch.meshgrid(gg_, gg_, indexing="xy"), -1).reshape(-1, 2)
                        Ag, _, _, tg = global_search_multi(clf, idx[w_], A[w_, mm_], t[w_, mm_], rrefs_, half[w_], r_res,
                                                     max(6.0, global_step(r_res, diam)), sigma2, box=rb_, log=log, shifts=wide_,
                                                     particle_scales=pscale[w_], ops=g_ops, ori_prior=ori_prior,
                                                     tilt_limit=tl_)
                        found = None
                        ts_ = []
                    # both the current pose and the found one polished at a finer resolution (1.5 deg, +-3 A), the found one
                    # adopted only if clearly better there
                    pol = []
                    for Ac_, tc_ in ((A[w_, mm_].cpu(), t[w_, mm_].cpu()),) + ((((Ag.cpu(), tg.cpu())),) if found is None else ()):
                        nb_ = _Cands(Ac_[:, None], Rp_)               # (made per block, as Rp_[None] @ Ac_[:, None])
                        pol.append(score_poses_multi(clf, idx[w_], nb_, tc_, rrefs_, half[w_], p_res, sigma2=sigma2, box=rb_,
                                                     shifts=fine_, particle_scales=pscale[w_], ori_prior=sc_prior,
                                                     reduce=_best_of(nb_)))
                    nb_ = Ac_ = tc_ = None
                    if found is not None:
                        pol.append(found)
                    if cross_:
                        # the decision waits for every class: a pose is taken when the best pose found in ANY class
                        # fits clearly better than the particle's current pose does in its best class
                        c_ll, f_ll = pol[0][0].detach().cpu().float(), pol[1][0].detach().cpu().float()
                        f_A, f_t = pol[1][1].detach().cpu(), pol[1][2].detach().cpu()
                        if xb_ is None:
                            xb_ = dict(cur=c_ll.clone(), ll=f_ll.clone(), A=f_A.clone(), t=f_t.clone(),
                                       m=torch.full((len(w_),), mm_, dtype=torch.long))
                        else:
                            up_ = f_ll > xb_["ll"]
                            xb_["ll"][up_], xb_["A"][up_], xb_["t"][up_], xb_["m"][up_] = f_ll[up_], f_A[up_], f_t[up_], mm_
                            xb_["cur"] = torch.maximum(xb_["cur"], c_ll)
                        log(f"[3d] cross-class rescue: class {mm_ + 1} searched by all {len(w_)} particles at {r_res:.0f} A "
                            f"({time.perf_counter() - tr_:.1f}s)")
                        rrefs_ = srefs_ = r_ = v_ = None
                        continue
                    take = pol[1][0] > pol[0][0] + RESCUE_GAIN
                    near_ = 0
                    if late_ and LATE_RESCUE_DISTINCT and take.any():
                        dis_ = rescue_distinct(A[w_, mm_], t[w_, mm_], pol[1][1], pol[1][2], ops).to(take.device)
                        near_ = int((take & ~dis_).sum())
                        take = take & dis_
                    moved_n_ += int(take.sum())
                    if RESCUE_HOOK is not None:              # (tests / checks: what the rescue decided)
                        RESCUE_HOOK(dict(it=it + 1, w=w_, take=take, current=pol[0], found=pol[1]))
                    if take.any():
                        wt = w_[take]
                        nA_ = pol[1][1][take].to(A.dtype).to(A.device)
                        nt_ = pol[1][2][take].to(t.dtype).to(t.device)
                        for q_ in (range(M) if M > 1 else (0,)):       # (focused: every class takes the pose found)
                            A[wt, q_] = nA_
                            t[wt, q_] = nt_
                        if pz is not None and focus is not None:   # (focused) the prior about the pose found
                            pz.cA[wt.to(pz.cA.device)] = nA_.to(pz.cA.device).float()
                            pz.ct[wt.to(pz.ct.device)] = nt_.to(pz.ct.device).float()
                        act_force[wt.to(dev)] = True
                    frac_ = lr_frac if late_ else rescue_frac
                    who_ = f"all {len(w_)} particles" if frac_ >= 1 else f"the worst-fitting {frac_ * 100:.0f}% ({len(w_)})"
                    # where in the fit ranking the moved particles were (evidence for rescue_frac < 1): their share among the
                    # worst-fitting 10 / 30 / 50 % of all particles
                    worst_ = ""
                    if take.any() and frac_ >= 1:
                        rk_ = rel_.cpu()[w_[take]]
                        worst_ = " (" + " / ".join(f"{float((rk_ <= torch.quantile(rel_.cpu(), q_)).float().mean()) * 100:.0f}"
                                                   for q_ in (0.1, 0.3, 0.5)) + " % of them among the worst-fitting 10 / 30 / 50 %)"
                    log(f"[3d] rescue{' (late, decided at %.1f A)' % p_res if late_ else ''}: {who_} screened over all "
                        f"orientations at {r_res:.0f} A with shifts +-{rescue_shift_:.0f} A"
                        f"{f', best {kq_} polished' if rescue_topk > 1 else ''}; {int(take.sum())} "
                        f"({float(take.float().mean()) * 100:.1f}%) fit clearly better than their pose and took the new one"
                        f"{f' ({near_} better within {LATE_RESCUE_MIN_DEG:g} deg and {LATE_RESCUE_MIN_A:g} A of their pose left to the local search)' if near_ else ''}"
                        f"{worst_}, the rest kept theirs "
                        f"({time.perf_counter() - tr_:.1f}s{'; search / polish / fine done at ' + ' / '.join(f'{x:.0f}' for x in ts_) + 's' if ts_ else ''}"
                        f"{f'; box {rb_}' if rb_ < b else ''}{f', search box {sb_}' if sb_ < rb_ else ''})")
                    rrefs_ = srefs_ = r_ = v_ = None     # (r_ / v_: a reference and its cropped copy, held to the next solve otherwise)
                if cross_ and xb_ is not None:
                    take = xb_["ll"] > xb_["cur"] + RESCUE_GAIN
                    wt = w_all_[take]
                    moved_n_ = int(take.sum())
                    if moved_n_:
                        nA_, nt_ = xb_["A"][take].to(A.dtype).to(A.device), xb_["t"][take].to(t.dtype).to(t.device)
                        for q_ in range(M):                    # (one particle, one pose: every class takes it)
                            A[wt, q_] = nA_
                            t[wt, q_] = nt_
                        act_force[wt.to(dev)] = True
                    rec_ = dict(it=it + 1, rows=wt.clone(), cls=xb_["m"][take].clone(), gain=(xb_["ll"] - xb_["cur"])[take].clone(),
                                screened=int(len(w_all_)))
                    refine_particles.last_cross_rescue = (getattr(refine_particles, "last_cross_rescue", None) or []) + [rec_]
                    log(f"[3d] cross-class rescue: all {len(w_all_)} particles screened over all orientations against every "
                        f"class at {r_res:.0f} A; {moved_n_} ({100 * moved_n_ / max(len(w_all_), 1):.1f}%) fit a pose found "
                        f"clearly better than their pose in any class and took it, per class found "
                        f"{torch.bincount(xb_['m'][take], minlength=M).tolist()} ({time.perf_counter() - tr_:.1f}s)")
                    xb_ = None
                pol = found = take = Ag = tg = None  # (and the rescue's tables: held to the end of the round otherwise)
                if late_ and LATE_RESCUE_DISTINCT and moved_n_ < LATE_RESCUE_STEP_SHARE * max(n_e, 1):
                    if LATE_RESCUE_DISTINCT == 2:
                        conv_from = max(conv_from, min(n_iter, kept_step_until(it + 1, step_min)))
                    log(f"[3d] late rescue: {moved_n_} particles ({100 * moved_n_ / max(n_e, 1):.1f}%) moved, under "
                        f"{100 * LATE_RESCUE_STEP_SHARE:g}%: the angular step stays {step:.2f} deg"
                        f"{f', every particle searched to iteration {conv_from}' if conv_from else ''}")
                else:
                    step = max(step, 1.5)
                    floor_hit = False       # a coarser grid again: the posterior floor is found anew
                # (min_step_deg auto: a finest step auto already halved stays halved - the step comes down to it again)
            sec_.__exit__()
            # ---- helical: register candidates (the lattice phase the neighbours along the filament predict) and the
            # centres of the Gaussian priors (fixed: 90 / psi prior / start; smooth: the neighbours')
            hel_reg_ = None
            if hel is not None and (hel.register or hel_pw):
                # each segment by its own half set's screw (a filament lies in one half: its neighbours too)
                rh_ = torch.tensor([float(r_) for r_, _ in hel.halves_sym], device=dev)
                wh_ = torch.tensor([float(w_) for _, w_ in hel.halves_sym], device=dev)
                hv_ = half.to(dev).long()
                hsym_ = (rh_[hv_], wh_[hv_])                       # (n,) rise and twist per segment
                n_ax_ = hx.parse_point_group(hel.sym)[0]

                def nc_halves():
                    out_ = [hx.neighbour_centres(A[:, 0], t[:, 0], hel_tref, hel_nb, hel_track, float(rh_[h_]),
                                                 float(wh_[h_]), fil=hel_fil, n_axis=n_ax_) for h_ in (0, 1)]
                    one_ = hv_ == 1
                    return {k_: torch.where(one_.view(-1, *([1] * (v_.dim() - 1))), out_[1][k_], v_)
                            for k_, v_ in out_[0].items()}
                nc_ = None if hel_nb is None else nc_halves()
                if hel.register and nc_ is not None:
                    tr_ = time.perf_counter()
                    th_ = nc_["theta"]
                    tc_ = torch.where(nc_["valid"], nc_["theta_cand"], th_[:, None])        # no candidate: the pose itself
                    # (only another register: a quarter twist off or more; small moves are the local search's)
                    need_ = (nc_["valid"] & (hx._wrap(tc_ - th_[:, None]).abs() > 0.25 * hsym_[1].abs()[:, None])).any(1)
                    w_ = torch.nonzero(need_).squeeze(1).cpu()
                    ts_r = torch.tensor([-0.5, 0.0, 0.5]) * (box_a / b)
                    sr_ = torch.stack(torch.meshgrid(ts_r, ts_r, indexing="xy"), -1).reshape(-1, 2)
                    took_ = 0
                    for c0 in range(0, len(w_), 1024):
                        ww = w_[c0:c0 + 1024]
                        wd = ww.to(dev)
                        cand = torch.cat([A[wd, 0][:, None], hx.register_candidates(A[wd, 0], t[wd, 0], tc_[wd],
                                                                                    hsym_[0][wd], hsym_[1][wd])], 1).cpu()
                        ll_, tb_ = score_poses_multi(clf, idx[ww], cand, t[wd, 0].cpu(), refs[0], half[ww], al_res,
                                                     sigma2=sigma2, box=b, shifts=sr_, particle_scales=pscale[ww])
                        ll_, tb_ = ll_.cpu(), tb_.cpu()
                        v_, k_ = ll_[:, 1:].max(1)
                        tk_ = v_ > ll_[:, 0] + 1.0
                        if tk_.any():
                            ar_ = torch.arange(len(ww))[tk_]
                            A[wd[tk_.to(dev)], 0] = cand[ar_, k_[tk_] + 1].to(dev)
                            t[wd[tk_.to(dev)], 0] = tb_[ar_, k_[tk_] + 1].to(dev)
                            took_ += int(tk_.sum())
                        del cand, ll_, tb_
                    hel_reg_ = dict(tried=int(len(w_)), took=took_)
                    log(f"[helical] register: {len(w_)} segments off their neighbours' lattice phase scored there, {took_} "
                        f"({took_ / n * 100:.1f}%) moved ({time.perf_counter() - tr_:.1f}s)")
                    if took_:
                        nc_ = nc_halves()
                if hel_pw:
                    if hel.smooth and nc_ is not None:
                        some_ = nc_["n_ok"] > 0                # no neighbour of the same polarity: the fixed centres
                        hel_pc = dict(tilt=torch.where(some_, nc_["tilt"], torch.zeros_like(nc_["tilt"])),
                                      g=torch.where(some_[:, None], nc_["g"], hel_gp if hel_gp is not None else nc_["g"]),
                                      perp=torch.where(some_, nc_["perp"], torch.zeros_like(nc_["perp"])),
                                      theta=nc_["theta_pred"] if hel.sigma_phase_deg > 0 else None,
                                      theta_w=nc_["theta_ok"].float(), sym=torch.stack(hsym_, 1))
                    else:
                        g0_ = hel_gp if hel_gp is not None else A[:, 0, :2, 2] / A[:, 0, :2, 2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        hel_pc = dict(tilt=torch.zeros(n, device=dev), g=g0_.to(dev), perp=torch.zeros(n, device=dev),
                                      theta=None, sym=torch.stack(hsym_, 1))
                nc_ = None
            # ---- symmetry relaxation with held-out references: each particle's copy chosen against references
            # without its fold, then the local search about that copy only (Class3D's loo_folds)
            if relax_ops is not None and len(relax_ops) > 1 and int(relax_loo or 0) >= 2 and it > 0 and it < relax_iters \
                    and M == 1 and hel is None:
                from .reconstruct import backproject as bp_rows_, solve_halves as solve_rows_
                trl_ = time.perf_counter()
                nf_ = int(relax_loo)
                fl_np_ = np.zeros(n, np.int64)                  # folds dealt within each half set
                rng_l_ = np.random.default_rng(11)
                for h_ in (0, 1):
                    ids_ = np.flatnonzero(half.cpu().numpy() == h_)
                    fl_np_[ids_[rng_l_.permutation(len(ids_))]] = np.arange(len(ids_)) % nf_
                fl_ = torch.as_tensor(fl_np_)
                ops_l = relax_ops.float().cpu()
                ll_c = torch.zeros(n, len(ops_l))
                tb_c = torch.zeros(n, len(ops_l), 2)
                ts_c = torch.tensor([-0.5, 0.0, 0.5]) * (box_a / b)
                sg_c = torch.stack(torch.meshgrid(ts_c, ts_c, indexing="xy"), -1).reshape(-1, 2)
                for f_ in range(nf_):
                    out_ = torch.nonzero(fl_ == f_).squeeze(1)
                    kp_ = torch.nonzero(fl_ != f_).squeeze(1)
                    if not len(out_):
                        continue
                    vf_ = bp_rows_(clf, idx[kp_], A[kp_.to(dev), 0], t[kp_.to(dev), 0], half[kp_].to(dev), sym=sym,
                                   b=b, pad=pad, grid_correct=gc)
                    solve_rows_(vf_)
                    rf_ = []
                    for h in (0, 1):
                        r_ = Volume(b, dev, pad=pad, grid_correct=gc)
                        r_.set_real(vf_[h].real() * ref_mask(0, h))
                        fh_ = fsc_half(0, h)
                        if fh_ is not None and not wiener:
                            r_.filter_shells(torch.sqrt((2 * fh_ / (1 + fh_)).clamp(0, 1).nan_to_num(0)))
                        lowpass(r_, box_a / k_al_h[h], box_a)
                        rf_.append(r_.projection_layout())
                    del vf_
                    for c0 in range(0, len(out_), 4096):
                        sl_ = out_[c0:c0 + 4096]
                        A_ = A[sl_.to(dev), 0].cpu()
                        cand_ = A_[:, None] @ ops_l[None]
                        l_, tb_ = score_poses_multi(clf, idx[sl_], cand_, t[sl_.to(dev), 0].cpu(), rf_, half[sl_], al_res,
                                                    sigma2=sigma2, box=b, shifts=sg_c, particle_scales=pscale[sl_],
                                                    ori_prior=sc_prior)         # (limit_tilt, as every search)
                        ll_c[sl_], tb_c[sl_] = l_.cpu(), tb_.cpu()
                    del rf_
                kb_ = ll_c.argmax(1)
                arn_ = torch.arange(n)
                A[:, 0] = (A[:, 0].cpu() @ ops_l[kb_]).to(A.dtype).to(A.device)
                t[:, 0] = tb_c[arn_, kb_].to(t.dtype).to(t.device)
                log(f"[3d] symmetry relaxation: each particle's copy chosen against references without its fold "
                    f"({nf_} folds): {float((kb_ != 0).float().mean()) * 100:.1f}% moved to another copy "
                    f"({time.perf_counter() - trl_:.1f}s)")
            # ---- helical sub-symmetry relaxation: each segment scored at its k registers, the filament's tied together
            if hel is not None and helical_registers is not None and M == 1:
                hr_ = helical_registers
                kk_ = int(hr_["k"])
                rh_, wh_ = register_screws(hr_)          # (each half set's own screw: its segments move by it)
                trg_ = time.perf_counter()
                jj_ = torch.arange(kk_, dtype=torch.float32)
                Rjh_ = torch.stack([hx._rz(-jj_ * w_) for w_ in wh_])               # (2, k, 3, 3)
                r0h_ = torch.tensor(rh_, dtype=torch.float32)
                ts_g = torch.tensor([-0.5, 0.0, 0.5]) * (box_a / b)
                sg_ = torch.stack(torch.meshgrid(ts_g, ts_g, indexing="xy"), -1).reshape(-1, 2)
                ll_r = torch.zeros(n, kk_)
                tb_r = torch.zeros(n, kk_, 2)

                def _score_rows(rows_, refs_):
                    for c0 in range(0, len(rows_), 4096):
                        sl_ = rows_[c0:c0 + 4096]
                        A_ = A[sl_.to(dev), 0].cpu()
                        t_ = t[sl_.to(dev), 0].cpu()
                        g_ = A_[:, :2, 2]
                        hs_ = half[sl_].cpu().long()
                        cand_ = A_[:, None] @ Rjh_[hs_]
                        tc_ = t_[:, None, :] - (jj_[None, :] * r0h_[hs_][:, None])[..., None] * g_[:, None, :]
                        l_, tb_ = score_poses_multi(clf, idx[sl_], cand_, tc_, refs_, half[sl_],
                                                    max(al_res, float(hr_.get("res_a") or 0)), sigma2=sigma2,
                                                    box=b, shifts=sg_, particle_scales=pscale[sl_])
                        ll_r[sl_], tb_r[sl_] = l_.cpu(), tb_.cpu()
                nf_ = int(hr_.get("loo") or 0)
                if nf_ >= 2 and it > 0:
                    # each segment scored against references made without its fold - folds by filament, so a filament's
                    # segments are out together: the reference then holds none of the segment's own noise, which
                    # otherwise keeps every segment in whatever register it was first given (Class3D's loo_folds)
                    from .reconstruct import backproject as bp_rows_, solve_halves as solve_rows_
                    if hel_folds is None:       # folds by filament, dealt within each half set (no fold takes all
                        fk_ = np.unique(np.asarray(hel.filament) if hel.filament is not None else np.arange(n),
                                        return_inverse=True)[1].reshape(-1)          # of a half's filaments)
                        hv_ = half.cpu().numpy().astype(np.int64)
                        nfil_ = int(fk_.max()) + 1
                        fh_ = np.zeros(nfil_, np.int64)
                        fh_[fk_] = hv_
                        rng_ = np.random.default_rng(int(hr_.get("seed", 0)) + 7)
                        pf_ = np.zeros(nfil_, np.int64)
                        per_half_ = []
                        for h_ in (0, 1):
                            ids_ = np.flatnonzero(fh_ == h_)
                            per_half_.append(len(ids_))
                            pf_[ids_[rng_.permutation(len(ids_))]] = np.arange(len(ids_)) % max(nf_, 1)
                        if min(per_half_) < 2 * nf_:                 # too few filaments in a half: fewer folds
                            nf_ = max(2, min(per_half_) // 2) if min(per_half_) >= 4 else 0
                            for h_ in (0, 1):
                                ids_ = np.flatnonzero(fh_ == h_)
                                pf_[ids_] = np.arange(len(ids_)) % max(nf_, 1)
                        hel_folds = torch.as_tensor(pf_[fk_]) if nf_ else torch.zeros(n, dtype=torch.long) - 1
                    ksym_ = [(kk_ * rh_[h], float(hx.wrap_deg(kk_ * wh_[h]))) for h in (0, 1)]
                    rest_ = torch.nonzero(hel_folds < 0).squeeze(1)     # (no folds: too few filaments per half)
                    if len(rest_):
                        _score_rows(rest_, refs[0])
                    for f_ in range(int(hel_folds.max()) + 1):
                        out_ = torch.nonzero(hel_folds == f_).squeeze(1)
                        if not len(out_):
                            continue
                        kp_ = torch.nonzero(hel_folds != f_).squeeze(1)
                        vf_ = bp_rows_(clf, idx[kp_], A[kp_.to(dev), 0], t[kp_.to(dev), 0], half[kp_].to(dev),
                                          sym="C1", b=b, pad=pad, grid_correct=gc)
                        solve_rows_(vf_)
                        rf_ = []
                        for h in (0, 1):
                            x_ = hx.symmetrize_helical(vf_[h].real(), box_a / b, *ksym_[h], hel.sym,
                                                       z_percentage=hel.z_percentage, outer_a=hel.outer_a or None,
                                                       dihedral_axis=(hel.dihedral_axes or [None, None])[h])
                            r_ = Volume(b, dev, pad=pad, grid_correct=gc)
                            r_.set_real(torch.as_tensor(x_, device=dev) * hel_ref_mask(0))
                            if fscs[0] is not None and not wiener:
                                r_.filter_shells(torch.sqrt((2 * fscs[0] / (1 + fscs[0])).clamp(0, 1).nan_to_num(0)))
                            lowpass(r_, box_a / k_al_h[h], box_a)
                            rf_.append(r_.projection_layout())
                        del vf_
                        _score_rows(out_, rf_)
                        del rf_
                else:
                    _score_rows(torch.arange(n), refs[0])
                dev_r_ = (ll_r - ll_r.mean(1, keepdim=True)).abs()
                spread_ = float(dev_r_.median())
                hc_ = half.cpu().long()
                spread_h_ = torch.stack([dev_r_[hc_ == h_].median() if bool((hc_ == h_).any()) else dev_r_.median()
                                         for h_ in (0, 1)])[hc_][:, None]   # (each half's own spread)
                if it == 0:
                    # a start map with the full screw scores every register of a segment alike up to interpolation, and
                    # a tie broken the same way everywhere keeps the full screw's average for ever: Gumbel noise on the
                    # scale of the registers' own spread breaks it (a start that already holds the alternation keeps
                    # most choices); the data decide from the next iteration on
                    gm_ = torch.Generator().manual_seed(int(hr_.get("seed", 0)) + 1)
                    ll_r = ll_r - spread_h_ * torch.log(-torch.log(torch.rand(ll_r.shape, generator=gm_).clamp_min(1e-12)))
                gA_ = A[:, 0, :2, 2].cpu()
                a0_ = (t[:, 0].cpu() * gA_).sum(1) / (gA_ * gA_).sum(1).clamp_min(1e-6)
                if str(hr_.get("vote", "filament")) == "filament" and hel.filament is not None and hel.track is not None:
                    jsel_, over_ = hx.register_vote(ll_r, a0_, hel.track, hel.filament, r0h_[half.cpu().long()], kk_,
                                                    sin_tilt=gA_.norm(dim=1))
                else:
                    jsel_, over_ = ll_r.argmax(1), None
                ar_ = torch.arange(n)
                A[:, 0] = (A[:, 0].cpu() @ Rjh_[half.cpu().long(), jsel_.cpu()]).to(A.dtype).to(A.device)
                t[:, 0] = tb_r[ar_, jsel_].to(t.dtype).to(t.device)
                refine_particles.last_register_j = jsel_.clone()       # (this iteration's choice per segment)
                mv_ = float((jsel_ != 0).float().mean())
                refine_particles.last_helical_registers = dict(k=kk_, moved=round(mv_, 4), overruled=None if over_ is None
                                                               else round(over_, 4), vote=str(hr_.get("vote", "filament")))
                log(f"[helical] registers: every segment scored at its {kk_} registers, {mv_ * 100:.1f}% moved to another"
                    + ("" if over_ is None else f" ({over_ * 100:.1f}% by their filament's vote against their own best)")
                    + f", registers' median spread {spread_:.3g}"
                    + f" ({time.perf_counter() - trg_:.1f}s)")
            # ---- local search
            if pz is not None:      # pose priors (and with re-centring, the limits) about this iteration's start
                limit_A, limit_t = pz.recentre(A[:, 0], t[:, 0], limit_A if limited else None, limit_t if limited else None)
            if step_scale is not None:     # (a step from the resolution: min_step_deg auto is not applied with it)
                step = max(step_min, step_scale * math.degrees(al_res / diam))
            # (pose_fine / pose_window, EXPERIMENTAL: nr_ rotation points per side step / f apart, ns_ shift points per
            # side ts / f apart; f = w = 1: n_local and the 3 x 3 shift grid as always)
            nr_, ns_, Rc, ts, sg = local_search_grid(step, n_local, pose_window, pose_fine, shift_per_deg, box_a, b, dev)
            # each hypothesis' place on the grid (tilt about x, about y, psi; in steps): Rc's order, psi slowest
            g1_ = torch.arange(-nr_, nr_ + 1, dtype=torch.float32)
            Cg = torch.stack(torch.meshgrid(g1_, g1_, g1_, indexing="ij"), -1)[..., [1, 2, 0]].reshape(-1, 3).to(dev)
            sc_cross_, sc_edge_ = (stepchain_opt("cross"), stepchain_opt("edge")) if STEPCHAIN else (0.0, 0.0)
            if STEPCHAIN and nr_ == 1 and pose_fine == 1 and M == 1 and relax_ops is None \
                    and step <= max(sc_cross_, sc_edge_) * 1.001:
                # (research switch) the axial stencil (7) or the cube without its corners (19): the centre stays the
                # middle row, so jc below is its index
                keep_ = (Cg != 0).sum(1) <= (1 if step <= sc_cross_ * 1.001 else 2)
                Rc, Cg = Rc[keep_.to(Rc.device)], Cg[keep_]
                log(f"[3d] step chain {STEPCHAIN}: pass {it + 1} at {step:.2f} deg searches {len(Rc)} rotations")
            xo = relax_ops is not None and it < relax_iters and not (int(relax_loo or 0) >= 2 and it > 0 and M == 1
                                                                    and hel is None)
            J0 = len(Rc)
            J = J0 * (len(relax_ops) if xo else 1)
            jc = (J0 // 2) * (len(relax_ops) if xo else 1)                 # index of the unperturbed pose
            if xo:
                ops_x = relax_ops.to(dev).float()
            Sh = len(sg)
            shift_step = float(ts[2] - ts[1]) if Sh == 9 else None
            if sigma2 is None:
                sigma2 = torch.ones(int(kr.max()) + 2, device=dev)
            # two stages (coarse > 0): every hypothesis scored on the band's low frequencies (up to coarse x k_al), the
            # coarse_keep best orientations on all of it
            two = coarse > 0 and J > coarse_keep
            band, fyb, fxb, E, shb, isig, Fb, band_lo, lo_sel = _search_band(kr, fy, fx, sg, sigma2, b, ph, k_al, coarse, two)
            if act_part is not None and (xo or not (step <= step_min * 1.001 or floor_hit)):
                act_part = None         # (a rescue put the step back: every particle is searched)
            if act_part is not None and act_k == 0:
                # at most as many passes over every particle (probe + rest) as the iterations left allow, or `sweeps`;
                # they run to their end
                act_judge["cap"] = int(act["sweeps"]) if int(act["sweeps"]) > 0 else max(1, n_iter - it)
                n_stop = max(n_stop, it + 2 * act_judge["cap"])
            full_ = None
            if act_part is not None:
                # the per-particle arrays the search reads and writes become the block's (estep indexes them by its
                # own range); put back, with the block's results, after the search
                rw_ = act_part[0]
                rc_ = rw_.cpu()
                full_ = dict(A=A, t=t, z=z, idx=idx, half=half, pscale=pscale, score=score, pscale_new=pscale_new,
                             pscale_pw=pscale_pw,
                             pose_sd=pose_sd, grp=grp, marg_D=marg_D, marg_dt=marg_dt, marg_w=marg_w, marg_mass=marg_mass,
                             llm_all=llm_all, n=n)
                A, t, z = A[rw_], t[rw_], z[rw_]
                idx, half = idx[rw_.to(idx.device)], half[rc_]
                pscale, score, pscale_new, pscale_pw = pscale[rw_], score[rw_], pscale_new[rw_], pscale_pw[rw_]
                pose_sd = torch.full((len(rw_),), float("nan"), device=dev)
                grp = None if grp is None else grp[rw_.to(grp.device)]
                n = len(rw_)
            llm_all = torch.zeros((n, M), device=dev)
            act_off = torch.zeros(n, device=dev)        # per searched particle: off the grid centre (rotation, shift: 1/2 each)
            # (symmetry relaxation) per searched particle and model, the copy (index into relax_ops) its best hypothesis
            # was searched under (RELAX_MORE_FRAC)
            copy_k = torch.zeros((n, M), dtype=torch.long, device=dev) if xo else None
            copy_id = int(relax_ops.diagonal(dim1=-2, dim2=-1).sum(-1).argmax()) if xo else 0
            if marg:
                marg_D = torch.eye(3, device=dev).repeat(n, marg, 1, 1)
                marg_dt = torch.zeros((n, marg, 2), device=dev)
                marg_w = torch.zeros((n, marg), device=dev)
                marg_mass = torch.ones(n, device=dev)
            # (EXPERIMENTAL soft_mass) this E-step's support; an iteration with symmetry relaxation or two search stages
            # inserts the best pose only
            # (anneal_basins soft_confirm) with one soft final iteration to come and the poses at the finest step for
            # the second pass or later, this E-step keeps the soft support as well: if the pass shows the poses
            # converged, its support is the final reconstruction's and the soft iteration is not run (below)
            soft_try = (soft_final == 1 and soft_from is None and not soft_on and M == 1 and ann is not None
                        and act is None
                        and bool(ann["soft_confirm"]) and ann_sup is not None and step_scale is None and FAST_STEPS
                        and not limited and settled and step <= step_min * 1.001 and prev_step is not None
                        and abs(step - prev_step) < 1e-6 and it + 1 < n_iter and it + 1 >= relax_iters
                        and (trials is None or trials["chosen"] is not None) and not xo and not two)
            # (soft_final 1, SOFT_FROM_LAST: research, off) a refinement whose iterations end with this pass: the last
            # hard pass, over every particle at the finest step it searched at before (where the soft iteration would
            # search), keeps the soft support too; its support makes the last reconstruction and the soft iteration
            # (its E-step and the hard reconstruction before it) is not run. The soft iteration's E-step would score
            # against the maps one reconstruction later: at the finest step's second pass the poses have stopped moving
            # (median change 0.00 - 0.04 deg in the last hard pass of 100k-particle runs). A pass that ends up not
            # being the last (the iterations extended after it) goes on as a hard one; its scale and noise came from
            # the soft support's moments, as the soft iteration's do.
            soft_last = bool(SOFT_FROM_LAST and not soft_try and soft_final == 1 and soft_from is None and not soft_on
                             and M == 1 and it + 1 == n_stop and not marg and (ann is None or ann_sup is None)
                             and full_ is None and n_e >= n and step_scale is None and FAST_STEPS and not limited
                             and settled and step <= step_min * 1.001 and not floor_hit and prev_step is not None
                             and abs(step - prev_step) < 1e-6 and it + 1 >= relax_iters
                             and (trials is None or trials["chosen"] is not None) and not xo and not two)
            if soft_last:
                soft_try = True
                soft_step_try = step
            if soft_try:
                soft_mass = soft_mass if soft_mass and soft_mass > 0 else SOFT_FINAL_MASS
                soft_t0_try = time.time()
            soft_it = (soft_on or soft_try) and not xo and not two
            marg_mom = bool(marg) and not legacy_marg and not soft_try      # the support whose moments give noise and scale
            sup_new = None
            if soft_it:
                K_s = int(min(max(1, soft_max), J * Sh))
                sup_new = dict(j=torch.zeros((n, K_s), dtype=torch.int32, device=dev),
                               w=torch.zeros((n, K_s), device=dev), A0=torch.zeros((n, 3, 3), device=dev),
                               t0=torch.zeros((n, 2), device=dev), Rc=Rc.clone(), sg=sg.clone())
                soft_stat = torch.zeros((n, 4), device=dev)      # kept mass (before renormalising), points, rotations, ESS
            # the posterior mass on the grid's outer rotations / outer shifts (at the weights' temperature)
            edge_rot = (Cg.abs() == nr_).any(1) if nr_ > 0 else torch.ones(len(Cg), dtype=torch.bool, device=dev)
            gi_ = torch.arange(Sh, device=dev)
            edge_sh = ((gi_ // (2 * ns_ + 1) - ns_).abs() == ns_) | ((gi_ % (2 * ns_ + 1) - ns_).abs() == ns_)
            edge_m = torch.full((n, 2), float("nan"), device=dev)

            lpi_ = None
            # (the first pass's noise spectrum is a placeholder without scale; with class_labels0 it is the images'
            # measured one, and the first pass has the prior too: the shares given, else the start classes')
            if class_prior and M > 1 and (it > 0 or (class_labels0 is not None
                                                     and refine_particles.last_noise_start is not None)):
                # in the scores' units: half the log-likelihood of the unmasked spectrum, of which the alignment
                # window holds a share f_pix of the independent pixels - so log(share) / (2 f_pix), as PosePrior's
                # priors (0.5 log(share) alone weighed the prior f_pix times too little)
                r_px_ = (1.5 if clf.p.image_mask_a else 1.0) * clf.radius_a / (box_a / b)
                f_pix_ = min(1.0, math.pi * r_px_ * r_px_ / (b * b))
                sh_ = cp_shares_.to(dev) if (it == 0 and cp_shares_ is not None) else \
                    torch.bincount(z.to(dev).long(), minlength=M).float() / max(n, 1)
                lpi_ = torch.log(sh_ + 1e-4 / M) / (2.0 * f_pix_)
            refine_particles.last_lpi = None if lpi_ is None else lpi_.cpu()

            def estep(lo, hi, d):
                """The local search of particles lo..hi on GPU d (references copied there); poses, scores and model
                choices written into the master arrays. Returns (moved, switched, residual power, counts) of the share."""
                refs_d = [[r.on(d) for r in rm] for rm in refs]
                # (shared_pose) one search per particle this pass: against the models' mean ("mean"; a pass without
                # one - a single live model with solved halves - searches the current model's reference) or the
                # particle's current model's
                shp_ = bool(shared_pose) and M > 1 and not two
                mrefs_d = None if not (shp_ and shared_pose == "mean" and mrefs is not None) else [r.on(d) for r in mrefs]
                T_sh = min(max(1, int(shared_keep)), J)
                hold_ = M > 1 and it < int(hold_classes or 0)   # (hold_classes) this pass keeps the given classes
                band_d, fy_d, fx_d = band.to(d), fy.to(d), fx.to(d)
                fyb_d, fxb_d, E_d, isig_d, shb_d, Rc_d, sg_d = (v_.to(d) for v_ in (fyb, fxb, E, isig, shb, Rc, sg))
                Cg_d = Cg.to(d)
                edge_rot_d, edge_sh_d = edge_rot.to(d), edge_sh.to(d)
                # splat.py's fused scoring (one model, one search stage): the 3 x 3 shift grid as ex^ax ey^ay
                storage = refs[0][0]._projection_storage() if M == 1 and not two and Sh == 9 else None
                fused_sc = (storage is not None and storage.dtype == torch.float32
                            and splat.enabled(storage.new_zeros(1, device=d), score=True))
                del storage
                if fused_sc:
                    ds_ = shift_step
                    ex_d = torch.exp(-1j * ph * ds_ * fxb_d)
                    ey_d = torch.exp(-1j * ph * ds_ * fyb_d)
                bix_d = torch.nonzero(band_d.reshape(-1)).squeeze(1)      # band by index: boolean indexing waits for the GPU
                if two:
                    blo_d, lo_d = band_lo.to(d), lo_sel.to(d)
                    nlo = int(blo_d.sum())
                ops_d = ops_x.to(d) if xo else None
                gp_d = None if hel_gp is None else hel_gp.to(d)
                tref_d = None if hel is None else hel_tref.to(d)
                pc_d = None if hel_pc is None else {k_: (v_.to(d) if torch.is_tensor(v_) else v_) for k_, v_ in hel_pc.items()}
                ori_prior_d = ori_prior.to(d) if ori_prior is not None else None

                def hel_prior(Ac_, i, i2):
                    """Helical Gaussian priors of hypotheses Ac_ x shifts tt + sg (nb, M, J, Sh)."""
                    c_ = {k_: (v_[i:i2] if torch.is_tensor(v_) else v_) for k_, v_ in pc_d.items()}
                    return hx.helical_log_prior(Ac_, tt[:, :, None, :] + sg_d[None, None], tref_d[i:i2], c_, hel, hel_w)
                # residual power and counts per shell in the wide type: a float32 sum stops taking a batch's count
                # once a shell holds ~2^33 coefficients (particles x pixels of the shell)
                wd_ = gpu.wide(d)
                rp, rc = torch.zeros(len(sigma2), device=d, dtype=wd_), torch.zeros(len(sigma2), device=d, dtype=wd_)
                hpw_d = half_plane_weight(fx, band).to(d)
                if grp is not None:
                    rpg = torch.zeros((n_grp, len(sigma2)), device=d, dtype=wd_)
                    rcg = torch.zeros((n_grp, len(sigma2)), device=d, dtype=wd_)
                    cnt_sh_d = torch.zeros(len(sigma2), device=d).index_add_(0, shb_d, torch.ones_like(shb_d, dtype=torch.float32))
                    sgg_d = None if sig_g is None else sig_g.to(d)
                ch_, sw_ = torch.zeros((), device=d), torch.zeros((), dtype=torch.long, device=d)   # read once at the end
                ar_m = torch.arange(M, device=d)
                # particles per search batch: projections, CTF-weighted copies and products (~4 complex arrays of
                # M x J x F per particle) must fit in a quarter of the free memory
                per = M * J * Fb * 8 * 4 + M * J * Sh * 8
                if shp_:        # one search (J slices) and every model at the kept rotations
                    per = (J + M * T_sh) * Fb * 8 * 4 + M * J * 9 * 4 + (J + M * T_sh) * Sh * 8
                budget = ordered_batch_budget(d)
                free = _free(d) if budget is None else budget
                bt = gpu.limit_batch(d, int(max(8, min(batch, free / 4 / per))), per)
                angles, grids = None, (None, None)
                if fused_sc and not xo and not shp_:
                    angles, grids = _local_window_grid(refs_d[0], band_d, A[lo:hi], Rc_d, bt)
                i = lo
                while i < hi:
                    i2 = min(i + bt, hi)
                    # what a batch changes in place, kept so that a batch that runs out of GPU memory is undone and done
                    # again in smaller batches (a small card - 8 GB laptops - or memory another program took since bt was
                    # sized); the per-particle outputs it only overwrites need no copy
                    undo_ = (A[i:i2].clone(), t[i:i2].clone(), z[i:i2].clone(), ch_.clone(), sw_.clone(), rp.clone(),
                             rc.clone()) + ((rpg.clone(), rcg.clone()) if grp is not None else ())
                    gpu.finish_mps_batch(d)     # commit the undo copies separately from the work they protect
                    try:
                        j = idx[i:i2]
                        nb = len(j)
                        by_h = [torch.nonzero(half[i:i2] == h).squeeze(1).to(d, non_blocking=True) for h in (0, 1)]   # on the host
                        # (two bands: one half's pass in its own band) the rows of that half: only theirs count
                        # in the pass's sums (the other half's rows are searched in their own pass)
                        kr_ = None if est_half[0] is None else (half[i:i2] == est_half[0]).to(d)
                        kp_ = rh_ = kpf_ = None
                        if fhold_ is not None:   # (local_reg_heldout) a free image's held-out sector: not searched
                            rows_h_ = torch.arange(i, i2) if full_ is None else rc_[i:i2]   # (zeroed by the reads -
                            if bool(fhold_.active[rows_h_.cpu().long()].any()):    # heldout.HeldOutImages, before the
                                kpf_ = fhold_.keep(rows_h_, d)                       # alignment circle - and after it); a
                            rows_h_ = None                                           # batch of released rows needs none
                        with prof("e.fetch", d):
                            x = clf._fetch_align(j, d, b, **_kband(clf, k_al)).flatten(1)[:, bix_d]           # (nb, F)
                        with prof("e.ctf", d):
                            ctf = ctf_2d(clf.ctf_p[j].to(d), clf.optics, fy_d, fx_d, box_a,
                                         bfactor=has_bfactor(clf.ctf_p), at=bix_d)
                        if kpf_ is not None:
                            kp_ = kpf_.flatten(1)[:, bix_d]
                            kpf_ = None
                            x, ctf = x * kp_, ctf * kp_
                        # copies, not views: A[i:i2] and t[i:i2] are overwritten with the new poses below and the
                        # trace reads the starting ones after that (`.to(d)` of a slice already on d is the slice
                        # itself: on the master it read the new ones, on another GPU the starting ones; the sub-pixel
                        # terms below, tests/test_multigpu_refine.py)
                        Ai = A[i:i2].to(d, copy=True)
                        zc_ = ar0_ = j0_ = s0_ = None
                        if shp_:    # one pose per particle - its current model's: the same hypotheses for every model
                            zc_ = z[i:i2].to(d).long()
                            ar0_ = torch.arange(nb, device=d)
                            Ai = Ai[ar0_, zc_][:, None].expand(-1, M, -1, -1).contiguous()
                        if angles is not None:
                            Ac = angles[i-lo:i2-lo]
                        elif xo:   # around every symmetry-related copy of the pose: (nb, M, J0 * S, 3, 3)
                            Ac = (Rc_d[None, None, :, None] @ (Ai[:, :, None, None] @ ops_d[None, None, None])).reshape(
                                nb, M, J, 3, 3)
                        else:
                            Ac = Rc_d[None, None] @ Ai[:, :, None]     # (nb, M, J, 3, 3): around the pose in each model
                        tt = t[i:i2].to(d, copy=True)                                                               # (nb, M, 2)
                        if shp_:
                            tt = tt[ar0_, zc_][:, None].expand(-1, M, -1).contiguous()
                        ps_i = pscale[i:i2].to(d)
                        aa = ps_i[:, None, None, None]                                                              # contrast scale

                        def outside(Ac_):
                            """Hypotheses beyond the angular / shift limits around the starting pose (not searched)."""
                            okm = torch.ones((nb, M, Ac_.shape[2], Sh), dtype=torch.bool, device=d)
                            if max_angle is not None:      # trace(Ac limit_A^T) = 1 + 2 cos(angle between them)
                                tr = (Ac_ * limit_A[i:i2].to(d)[:, None, None]).sum((-1, -2))                      # (nb, M, J)
                                okm &= (tr >= cos_lim)[..., None]
                            if max_shift is not None:
                                dsh = tt[:, :, None, :] + sg_d[None, None] - limit_t[i:i2].to(d)[:, None, None]     # (nb, M, Sh, 2)
                                okm &= (dsh.norm(dim=-1) <= max_shift + 1e-3)[:, :, None, :]
                            return ~okm

                        def hel_out(Ac_):
                            """Helical: hypotheses outside the tilt / psi priors or farther across the axis than allowed
                            (nb, M, J, Sh); a particle with every hypothesis outside keeps them all."""
                            ex = hx.prior_excluded(Ac_, None if gp_d is None else gp_d[i:i2][:, None, None, :],
                                                   hel.tilt_range_deg, hel.psi_range_deg)[..., None]
                            ex = ex | hx.perp_excluded(Ac_, tt[:, :, None, :] + sg_d[None, None], tref_d[i:i2], hel.perp_range_a)
                            return ex & ~ex.flatten(1).all(1)[:, None, None, None]

                        def tilt_out(Ac_):
                            """limit_tilt: hypotheses outside the band (nb, M, J, 1); applied by _mask_keep after the other
                            exclusions, so a particle (model) they and it would leave without a hypothesis keeps its scores
                            (its pose is moved inside before every search: a safeguard)."""
                            return (~tilt_inside(Ac_, tl_))[..., None]

                        def project(Ac_, bmask, nf):
                            J_ = Ac_.shape[2]
                            P_ = torch.empty((nb, M, J_, nf), dtype=torch.complex64, device=d)
                            for m in range(M):
                                for h in (0, 1):
                                    sel = by_h[h]
                                    if len(sel):
                                        P_[sel, m] = refs_d[m][h].project(Ac_[sel, m].reshape(-1, 3, 3), bmask).reshape(len(sel), J_, -1)
                            return P_

                        def proj_rows(Ab):
                            """Slices at Ab (nb, K, 3, 3), each particle against its half's reference (one model): (nb, K, F)."""
                            out_ = torch.empty((nb, Ab.shape[1], Fb), dtype=torch.complex64, device=d)
                            for h in (0, 1):
                                sel = by_h[h]
                                if len(sel):
                                    out_[sel] = refs_d[0][h].project(Ab[sel].reshape(-1, 3, 3), band_d).reshape(len(sel), Ab.shape[1], -1)
                            return out_

                        # the CTF and the noise weights go on the particle side: with the projections P,
                        # cross = Re P @ (conj(x) e_t ctf isig E)^T, power = |P|^2 @ (ctf^2 isig) - no (nb, M, J, F) products of
                        # CTF-weighted projections (CP and conj(x) e_t CP isig took ~2x the time and 43 % more peak memory)
                        isr_ = isig_d
                        if grp is not None and sgg_d is not None:     # each particle's group spectrum
                            isr_ = hpw_d / sgg_d[grp[i:i2].to(d)][:, shb_d]                                      # (nb, F)
                        cis = ctf * isr_                                                                            # (nb, F)
                        c2i = ctf * cis

                        def scores(P_, x_, e_, E_, cis_, c2i_):
                            """(cross (nb, M, J, Sh), power (nb, M, J)) of projections P_ (nb, M, J, F)."""
                            q_ = x_.conj()[:, None] * e_ * cis_[:, None]                                            # (nb, M, F)
                            cr_ = (P_ @ (q_[..., None] * E_.T[None, None])).real
                            pw_ = (torch.view_as_real(P_).pow(2).sum(-1) @ c2i_[:, None, :, None])[..., 0]
                            return cr_, pw_

                        jmap = None
                        if two:
                            e1 = torch.exp(-1j * ph * (fxb_d[lo_d] * tt[..., 0, None] + fyb_d[lo_d] * tt[..., 1, None]))
                            c1, p1 = scores(project(Ac, blo_d, nlo), x[:, lo_d], e1, E_d[:, lo_d], cis[:, lo_d], c2i[:, lo_d])
                            l1 = aa * c1 - 0.5 * aa * aa * p1[..., None]
                            del c1, p1, e1
                            if limited:
                                l1 = l1.masked_fill(outside(Ac), -float("inf"))
                            if hel is not None:
                                l1 = l1.masked_fill(hel_out(Ac), -float("inf"))
                            if tl_:
                                l1 = _mask_keep(l1, tilt_out(Ac))
                            if hel is not None:
                                if pc_d is not None:
                                    l1 = l1 + hel_prior(Ac, i, i2)
                            if pz is not None:
                                l1 = l1 + pz.log_prior(Ac, tt, sg_d, i, i2, d)
                            if ori_prior_d is not None:
                                l1 = l1 + ori_prior_d(Ac)[..., None]
                            jmap = l1.amax(-1).topk(coarse_keep, dim=-1).indices                                    # (nb, M, T)
                            del l1
                            Ac = Ac.gather(2, jmap[..., None, None].expand(-1, -1, -1, 3, 3))
                        elif shp_:
                            # (shared_pose) the search: every hypothesis against one reference per particle
                            with prof("e.shared", d):
                                e1 = torch.exp(-1j * ph * (fxb_d * tt[:, :1, 0, None] + fyb_d * tt[:, :1, 1, None]))
                                P1 = torch.empty((nb, 1, J, Fb), dtype=torch.complex64, device=d)
                                for h in (0, 1):
                                    if mrefs_d is not None:
                                        sel = by_h[h]
                                        if len(sel):
                                            P1[sel, 0] = mrefs_d[h].project(Ac[sel, 0].reshape(-1, 3, 3),
                                                                            band_d).reshape(len(sel), J, -1)
                                        continue
                                    for m_s in range(M):
                                        sel = by_h[h][zc_[by_h[h]] == m_s]
                                        if len(sel):
                                            P1[sel, 0] = refs_d[m_s][h].project(Ac[sel, 0].reshape(-1, 3, 3),
                                                                              band_d).reshape(len(sel), J, -1)
                                c1, p1 = scores(P1, x, e1, E_d, cis, c2i)
                                l1 = aa * c1 - 0.5 * aa * aa * p1[..., None]                                   # (nb, 1, J, Sh)
                                del c1, p1, e1, P1
                                if limited:
                                    l1 = l1.masked_fill(outside(Ac)[:, :1], -float("inf"))
                                if tl_:
                                    l1 = _mask_keep(l1, tilt_out(Ac)[:, :1])
                                if pz is not None:
                                    l1 = l1 + pz.log_prior(Ac[:, :1], tt[:, :1], sg_d, i, i2, d)
                                s0_ = l1.reshape(nb, -1).argmax(1) % Sh         # the search's best shift
                                jmap = l1[:, 0].amax(-1).topk(T_sh, dim=-1).indices                            # (nb, T): best first
                                j0_ = jmap[:, 0]
                                jmap = jmap[:, None].expand(-1, M, -1).contiguous()
                                del l1
                                Ac = Ac.gather(2, jmap[..., None, None].expand(-1, -1, -1, 3, 3))
                        Jx = Ac.shape[2]
                        # shift hypotheses t + sg: model = exp(-i ph f.(t+s)) ctf P
                        e_t = torch.exp(-1j * ph * (fxb_d * tt[..., 0, None] + fyb_d * tt[..., 1, None]))         # (nb, M, F)
                        P = None
                        if fused_sc:    # splat.py: each slice scored where it is sampled, never stored
                            try:
                                with prof("e.project", d):
                                    q_ = x.conj() * e_t[:, 0] * cis
                                    cross = torch.empty((nb, 1, Jx, Sh), device=d)
                                    pw = torch.empty((nb, 1, Jx), device=d)
                                    for h in (0, 1):
                                        sel = by_h[h]
                                        if len(sel):
                                            cross[sel, 0], pw[sel, 0] = refs_d[0][h].score_local(Ac[sel, 0], band_d, sel, q_,
                                                                                                 c2i, ex_d, ey_d, grids[h])
                                    del q_
                            except Exception as e_:     # noqa: BLE001 - the torch path from now on
                                # out of memory (gpu.is_oom: the allocator's error, or the RuntimeError a
                                # kernel's launcher raises) is not a kernel failure: the batch is done again
                                # smaller, with the same kernel (the torch path needs more memory, not less)
                                if gpu.is_oom(e_):
                                    raise
                                splat.disable(e_)
                                print(f"[3d] fused scoring kernel unavailable ({e_}): torch path", flush=True)
                                fused_sc = False
                        if not fused_sc:
                            with prof("e.project", d):
                                P = project(Ac, band_d, Fb)                                                         # (nb, M, J, F)
                            with prof("e.scores", d):
                                cross, pw = scores(P, x, e_t, E_d, cis, c2i)                                        # (nb, M, J, Sh), (nb, M, J)
                        sec_e = prof("e.select", d)
                        sec_e.__enter__()
                        ll = (aa * cross - 0.5 * aa * aa * pw[..., None])                                           # (nb, M, J, Sh)
                        if limited:     # hypotheses beyond the angular / shift limits around the starting pose are not searched
                            ll = ll.masked_fill(outside(Ac), -float("inf"))
                        if hel is not None:
                            ll = ll.masked_fill(hel_out(Ac), -float("inf"))
                        if tl_:         # limit_tilt: view directions outside the band are not searched
                            ll = _mask_keep(ll, tilt_out(Ac))
                        if hel is not None:
                            if pc_d is not None:
                                ll = ll + hel_prior(Ac, i, i2)
                        if pz is not None:      # Gaussian pose priors (PosePrior)
                            ll = ll + pz.log_prior(Ac, tt, sg_d, i, i2, d)
                        if ori_prior_d is not None:
                            ll = ll + ori_prior_d(Ac)[..., None]
                        posterior_grid = None
                        if M == 1 and not xo and jmap is None:
                            # the pose posterior's width on the local grid: rotations (shifts summed), sd per axis in steps
                            pr_ = torch.softmax(ll[:, 0].logsumexp(-1), -1)                                       # (nb, J)
                            mu_ = pr_ @ Cg_d
                            pose_sd[i:i2] = ((pr_ @ (Cg_d * Cg_d) - mu_ * mu_).sum(-1).clamp_min(0) / 3).sqrt().to(dev) \
                                / pose_fine                                     # (in steps of the coarse grid)
                            # the posterior's mass on the outer rotations and on the outer shifts of the window
                            pf_ = torch.softmax((ll[:, 0] * tf).reshape(nb, -1), -1).reshape(nb, Jx, Sh)
                            edge_m[i:i2, 0] = (pf_.sum(-1) * edge_rot_d).sum(-1).to(dev)
                            edge_m[i:i2, 1] = (pf_.sum(1) * edge_sh_d).sum(-1).to(dev)
                            if soft_it:
                                posterior_grid = pf_.reshape(nb, -1)
                            del pr_, mu_, pf_
                        ll = ll.reshape(nb, M, -1)
                        llm, bjs = ll.max(-1)                                                                       # best pose per model
                        if shp_ and Jx == 1:
                            # (shared_pose) every model at the search's pose: its rotation and its shift
                            bjs = s0_[:, None].expand(-1, M).contiguous()
                            llm = ll.gather(2, bjs[..., None])[..., 0]
                        elif shp_:
                            # ... or over the kept rotations and their shifts: the posterior's log-sum per model (no
                            # best-of per model); the pose is the best of them in the model chosen
                            llm = (ll * tf).logsumexp(-1) / tf
                        if not all(alive):
                            llm[:, [m for m in range(M) if not alive[m]]] = -float("inf")
                        if shp_ and Jx > 1:
                            bm = zc_ if hold_ else (llm.argmax(1) if lpi_ is None else (llm + lpi_.to(d)[None]).argmax(1))
                            bjs = ll[ar0_, bm].argmax(-1)[:, None].expand(-1, M).contiguous()
                        bj, bs = bjs // Sh, bjs % Sh                                                                # (nb, M)
                        bm = llm.argmax(1) if lpi_ is None else (llm + lpi_.to(d)[None]).argmax(1)
                        if hold_:
                            bm = z[i:i2].to(d).long()
                        llm_all[i:i2] = llm.to(dev)
                        ar = torch.arange(nb, device=d)
                        if marg:                      # the K best hypotheses (the first is the best), relative to the best
                            lk, ik = ll[:, 0].topk(marg, dim=1)
                            jk_, sk_ = ik // Sh, ik % Sh
                            Ak_ = Ac[ar[:, None], 0, jk_]                                                          # (nb, K, 3, 3)
                            tk_ = tt[:, 0, None] + sg_d[sk_]                                                       # (nb, K, 2)
                            wk_ = torch.softmax(lk * tf, dim=1)       # tempered posterior, T = 2 / ll_post
                            marg_D[i:i2] = (Ak_ @ Ak_[:, :1].transpose(-1, -2)).to(dev)
                            marg_w[i:i2] = wk_.to(dev)
                            # the share of the scored local posterior the K keep (within the evaluated grid only: A01)
                            marg_mass[i:i2] = torch.exp((lk * tf).logsumexp(1)
                                                        - (ll[:, 0] * tf).logsumexp(1)).nan_to_num(1.0).to(dev)
                        Ws_ = None
                        if soft_it:
                            # (EXPERIMENTAL soft_mass) the fewest hypotheses holding soft_mass of the scored posterior
                            iks_, wks_, km_, keep_ = _soft_pose_support(ll[:, 0], posterior_grid, soft_mass, K_s)
                            Ws_ = torch.zeros_like(posterior_grid).scatter_(1, iks_, wks_).reshape(nb, Jx, Sh)
                            nrot_ = (Ws_.sum(2) > 0).sum(1)
                            soft_stat[i:i2] = torch.stack([km_, keep_.sum(1).float(), nrot_.float(),
                                                           1.0 / (wks_ ** 2).sum(1).clamp_min(1e-30)], 1).to(dev)
                            sup_new["j"][i:i2] = iks_.int().to(dev)
                            sup_new["w"][i:i2] = wks_.to(dev)
                            sup_new["A0"][i:i2] = Ai[:, 0].to(dev)
                            sup_new["t0"][i:i2] = tt[:, 0].to(dev)
                            del iks_, wks_, keep_, km_, nrot_
                        posterior_grid = None
                        A[i:i2] = Ac[ar[:, None], ar_m[None], bj].to(dev)
                        t_new = tt + sg_d[bs]
                        t_grid = t_new.clone() if TRACE is not None else None
                        if subpixel and Sh == 9:       # parabola through the 3 shift log-likelihoods along x and along y
                            lg = ll.reshape(nb, M, Jx, 3, 3)[ar[:, None], ar_m[None], bj]                            # (nb, M, y, x)
                            iy, ix = bs // 3, bs % 3
                            ds = shift_step
                            for ax, ic in ((0, ix), (1, iy)):            # t[..., 0] is x (grid columns), t[..., 1] is y (rows)
                                line = lg[ar[:, None], ar_m[None], iy, :] if ax == 0 else lg[ar[:, None], ar_m[None], :, ix]
                                l0, l1, l2 = line[..., 0], line[..., 1], line[..., 2]
                                curv = l0 - 2 * l1 + l2
                                off = (0.5 * (l0 - l2) / curv.clamp(max=-1e-9)).clamp(-0.5, 0.5)
                                ok = (ic == 1) & (curv < 0) & torch.isfinite(off)
                                t_new[:, :, ax] += torch.where(ok, off, torch.zeros_like(off)) * ds
                            joint, valid = _joint_shift_peak(lg)
                            valid &= bs == 4
                            t_joint = tt + sg_d[bs] + joint * ds
                            t_new = torch.where(valid[..., None], t_joint, t_new)
                        if shp_:    # (the sub-pixel step is the chosen model's: every model holds the one pose)
                            t_new = t_new[ar, bm][:, None].expand(-1, M, -1).contiguous()
                        t[i:i2] = t_new.to(dev)
                        if marg:
                            # each support point's shift relative to the stored (sub-pixel) shift: the back-projection's
                            # t + dt is where it was scored. (Relative to the grid's best, as before, the whole support moved
                            # with the sub-pixel step while keeping the weights of the grid: the mixture's mean shift overshot.)
                            marg_dt[i:i2] = (tk_ - (tk_[:, :1] if legacy_marg else t_new[:, 0, None])).to(dev)
                        if TRACE is not None:
                            _trace("local", lo=i, hi=i2, kept_half=est_half[0], k_al=float(k_al), n_band=int(Fb),  # (two bands:
                                   #                                                      only that half's rows kept)
                                   A=Ac[ar[:, None], ar_m[None], bj][:, 0].clone(), t_grid=t_grid[:, 0],
                                   t=t_new[:, 0].clone(), ll=llm[:, 0].clone(), scales=ps_i.clone(),
                                   grid=None if (jmap is not None or xo) else dict(
                                       ll=ll.reshape(nb, M, Jx, Sh)[:, 0], Cg=Cg_d, sg=sg_d, fine=pose_fine, nr=nr_,
                                       ns=ns_, step=step, tf=tf, A0=Ai[:, 0], t0=tt[:, 0]),
                                   support=None if not marg else dict(A=Ak_.clone(), t=tk_.clone(), w=wk_.clone(),
                                                                      ll=lk.clone()))
                        sec_e.__exit__()
                        sec_e = prof("e.resid", d)
                        sec_e.__enter__()
                        sw_ += (bm != z[i:i2].to(d)).sum() if kr_ is None else ((bm != z[i:i2].to(d)) & kr_).sum()
                        z[i:i2] = bm.to(dev)
                        if copy_k is not None:
                            copy_k[i:i2] = ((bj if jmap is None else jmap[ar[:, None], ar_m[None], bj])
                                            % len(relax_ops)).to(dev)
                        bj, bs = bj[ar, bm], bs[ar, bm]
                        bjo = bj if jmap is None else jmap[ar, bm, bj]                  # index on the full local grid
                        if pose_fine == 1 and nr_ == n_local and Sh == 9:
                            off_ = ((bjo != jc).float() + (bs != Sh // 2).float()) / 2
                        else:   # (pose_fine / pose_window) off the centre = nearer another coarse grid point
                            cgb_ = Cg_d[bjo // (len(relax_ops) if xo else 1)]
                            ns1_ = 2 * ns_ + 1
                            sgb_ = torch.stack([bs // ns1_ - ns_, bs % ns1_ - ns_], 1)
                            off_ = (((cgb_.abs() * 2) > pose_fine).any(1).float()
                                    + ((sgb_.abs() * 2) > pose_fine).any(1).float()) / 2
                        ch_ += off_.sum() if kr_ is None else (off_ * kr_).sum()
                        act_off[i:i2] = off_.to(dev)
                        # residual power for the noise model
                        H_ = p2_ = None
                        if P is None and Ws_ is not None and soft_noise_ != "best":
                            # Fused scores need a second pass for the posterior moments, now the weights are known.
                            # Stream slices in the kernel: only (nb, F) moments, never the (nb, J, F) projection stack.
                            try:
                                H_ = torch.empty_like(x)
                                p2_ = torch.empty_like(x.real)
                                Pb = torch.empty_like(x)
                                for h in (0, 1):
                                    sel = by_h[h]
                                    if len(sel):
                                        H_[sel], p2_[sel], Pb[sel] = refs_d[0][h].soft_moments(
                                            Ac[sel, 0], band_d, Ws_[sel], E_d, bj[sel], grids[h])
                            except Exception as e_:     # noqa: BLE001 - the torch path from now on
                                # out of memory (gpu.is_oom: the allocator's error, or the RuntimeError a
                                # kernel's launcher raises) is not a kernel failure: the batch is done again
                                # smaller, with the same kernel (the torch path needs more memory, not less)
                                if gpu.is_oom(e_):
                                    raise
                                splat.disable(e_)
                                print(f"[3d] fused posterior moments unavailable ({e_}): torch path", flush=True)
                                H_ = p2_ = None
                                fused_sc = False
                                P = project(Ac, band_d, Fb)
                        if P is None:
                            Pk = proj_rows(Ak_) if marg_mom else None
                            if H_ is None:
                                Pb = Pk[:, 0] if Pk is not None else proj_rows(Ac[ar, 0, bj][:, None])[:, 0]
                        else:
                            Pb = P[ar, bm, bj]
                            Pk = P[ar[:, None], 0, jk_] if marg_mom else None
                        phase = e_t[ar, bm] * E_d[bs]
                        if subpixel and Sh == 9:
                            # Contrast scale, score and residual noise at the iteration's starting shift tt: delta =
                            # t_new - (t_new + s) (-s but for rounding) takes back the best grid point's step s: phase ~ e_t.
                            # The one-GPU path computes this value (its tt a view of t, overwritten with t_new above);
                            # a share taking the stored sub-pixel pose instead, delta = t_new - (tt + s), made two GPUs
                            # disagree with one in every particle's scale. Every share computes the one-GPU value,
                            # bit for bit. The sub-pixel pose is not adopted: with it
                            # pure noise refined from a 15 A start reports 13.0 A (tests/test_refine_honesty_cpu.py,
                            # local_reg, seed 2; 15.5 A at the starting shift) - a change for its own validation.
                            delta = t_new[ar, bm] - (t_new[ar, bm] + sg_d[bs])
                            phase, best_cross = _subpixel_pose_terms(x, Pb, ctf, phase, delta,
                                                                    fxb_d, fyb_d, ph, isr_)
                        else:
                            best_cross = cross[ar, bm, bj, bs]
                        mdl = Pb * ctf * phase * ps_i[:, None]
                        score[i:i2] = half_plane_corr(x, mdl, hpw_d).to(dev)
                        if marg_mom:
                            # the posterior moments of the scored support (the M-step's): scale = sum w cross / sum w power,
                            # residual E_q |x - a m|^2 = sum_k w_k |x - a m_k|^2 - not the best candidate's, which leaves out the
                            # posterior spread (and not |x - a E_q m|^2, which leaves out its variance)
                            pscale_new[i:i2] = ((wk_ * cross[ar[:, None], 0, jk_, sk_]).sum(1)
                                                / (wk_ * pw[ar[:, None], 0, jk_]).sum(1).clamp_min(1e-30)).to(dev)
                            pscale_pw[i:i2] = (wk_ * pw[ar[:, None], 0, jk_]).sum(1).to(dev)
                            ce_ = ctf * e_t[:, 0] * ps_i[:, None]
                            r2 = torch.zeros_like(x.real)
                            for k_ in range(marg):
                                r2 += wk_[:, k_, None] * (x - Pk[:, k_] * ce_ * E_d[sk_[:, k_]]).abs() ** 2
                            del ce_
                        elif Ws_ is not None and soft_noise_ != "best":
                            # (soft_mass) the support's posterior moments, rotation by rotation on the dense weights:
                            # sum_js W |x - a c P_j e_t E_s|^2 = |x|^2 - 2 a c Re(x* e_t sum_s E_s sum_j W_js P_j)
                            #                                   + a^2 c^2 sum_j W_j |P_j|^2   (sum W = 1)
                            Wj_ = Ws_.sum(2)                                                                    # (nb, J)
                            pscale_new[i:i2] = ((Ws_ * cross[:, 0]).sum((1, 2))
                                                / (Wj_ * pw[:, 0]).sum(1).clamp_min(1e-30)).to(dev)
                            pscale_pw[i:i2] = (Wj_ * pw[:, 0]).sum(1).to(dev)
                            if H_ is None:
                                G_ = torch.matmul(Ws_.transpose(1, 2).to(torch.complex64), P[:, 0])           # (nb, Sh, F)
                                H_ = (G_ * E_d[None]).sum(1)
                                del G_
                                p2_ = torch.matmul(Wj_[:, None, :], torch.view_as_real(P[:, 0]).pow(2).sum(-1))[:, 0]
                            a1_ = ps_i[:, None]
                            r2 = (x.abs() ** 2 - 2 * a1_ * ctf * (x.conj() * e_t[:, 0] * H_).real
                                  + (a1_ * ctf) ** 2 * p2_).clamp_min(0)
                            del Wj_, H_, p2_, a1_
                        else:
                            pscale_new[i:i2] = (best_cross / pw[ar, bm, bj].clamp_min(1e-30)).to(dev)   # LS scale at the pose
                            pscale_pw[i:i2] = pw[ar, bm, bj].to(dev)
                            r2 = (x - mdl).abs() ** 2
                        kpho_ = kp_ is not None         # (local_reg_heldout's keep mask in this batch)
                        if kr_ is not None:     # (one half's pass: the other half's rows are not its residuals)
                            r2 = r2 * kr_[:, None]
                            kp_ = (torch.ones_like(r2) if kp_ is None else kp_) * kr_[:, None]
                        rp.index_add_(0, shb_d, r2.sum(0).to(wd_))
                        # (local_reg_heldout: a free image's held-out coefficients are no residual - not counted)
                        rc.index_add_(0, shb_d, torch.full_like(shb_d, nb, dtype=wd_) if kp_ is None
                                      else kp_.sum(0).to(wd_))
                        if grp is not None:
                            # per particle and shell first (one index_add along the frequencies), then per group:
                            # an atomic add per particle and frequency was 2.5x the refinement's time on 91k particles
                            g_r = grp[i:i2].to(d)
                            r_sh = torch.zeros((nb, len(sigma2)), device=d).index_add_(1, shb_d, r2.float())
                            _group_noise_add(rpg, rcg, g_r, r_sh, cnt_sh_d if kp_ is None else torch.zeros(
                                (nb, len(sigma2)), device=d).index_add_(1, shb_d, kp_.float()))
                            del g_r, r_sh
                        if kpho_:
                            # (local_reg_heldout) each half's own residual spectrum: the held-out scores' noise model
                            # (nothing of the other half in a half's choice); added last, once the batch is done
                            rh_ = torch.zeros((2, 2, len(sigma2)), device=d)
                            for h_ in (0, 1):
                                sel_ = by_h[h_]
                                if len(sel_) and (kr_ is None or h_ == est_half[0]):
                                    rh_[h_, 0].index_add_(0, shb_d, r2[sel_].sum(0).float())
                                    rh_[h_, 1].index_add_(0, shb_d, kp_[sel_].sum(0).float())
                            sel_ = None
                        kp_ = None
                        sec_e.__exit__()
                        P = Pb = Pk = cross = pw = ll = e_t = mdl = r2 = x = ctf = cis = c2i = Ac = isr_ = Ws_ = None
                        gpu.finish_mps_batch(d)
                        if rh_ is not None:     # (local_reg_heldout) once the batch is done: a retried batch adds once
                            with ho_lock_:
                                ho_res_[str(d)] = rh_ if str(d) not in ho_res_ else ho_res_[str(d)] + rh_.to(
                                    ho_res_[str(d)].device)
                            rh_ = None
                    except RuntimeError as e:
                        watchdog = gpu.is_mps_watchdog(e, d)
                        # (gpu.is_oom: also the RuntimeError a kernel's launcher raises for out of memory, which the
                        # fused scoring above lets through - the batch is halved, as for the allocator's error)
                        if not watchdog and not gpu.is_oom(e):
                            raise
                        # the batch's arrays go first (the allocator has already returned its cached blocks and retried)
                        P = Pb = Pk = cross = pw = ll = l1 = lg = e_t = mdl = r2 = x = ctf = cis = c2i = Ac = Ws_ = H_ = p2_ = None
                        # ... and every other local the batch made: a local of this frame outlives the error's traceback
                        # and was held into the smaller batch (the full posterior grid after an error in the soft
                        # support, G_ after a late one). Every name the batch's code assigns is here, but for the
                        # state kept across batches (ch_, sw_, fused_sc) and sec_e, k_ (tests/test_refine_oom.py
                        # test_every_local_of_a_local_search_batch_is_cleared_on_out_of_memory reads the code)
                        j = nb = by_h = h = sel = Ai = tt = ps_i = aa = q_ = e1 = c1 = p1 = jmap = Jx = None
                        posterior_grid = llm = bjs = bj = bjo = bs = bm = ar = lk = ik = jk_ = sk_ = Ak_ = tk_ = None
                        wk_ = iks_ = wks_ = km_ = keep_ = nrot_ = t_new = t_grid = iy = ix = ds = ax = ic = None
                        line = l0 = l2 = curv = off = ok = joint = valid = t_joint = off_ = cgb_ = ns1_ = sgb_ = None
                        phase = delta = best_cross = ce_ = Wj_ = G_ = a1_ = g_r = r_sh = pr_ = mu_ = pf_ = isr_ = None
                        angles, grids = None, (None, None)
                        kp_ = rows_h_ = rh_ = sel_ = h_ = kpf_ = zc_ = ar0_ = j0_ = s0_ = P1 = m_s = kr_ = kpho_ = None
                        if bt <= 1 or (watchdog and i2 - i <= 1):
                            raise
                        A[i:i2], t[i:i2], z[i:i2] = undo_[:3]
                        ch_, sw_, rp, rc = undo_[3:7]
                        if grp is not None:          # (the groups' sums too: an error after their add counted it twice)
                            rpg, rcg = undo_[7:]
                        undo_ = None
                        bt = max(1, (i2 - i if watchdog else bt) // 2)
                        if watchdog:
                            log(f"[3d] macOS stopped the GPU in the local search, retrying with {bt} particles per batch")
                        else:
                            log(f"[3d] GPU out of memory in the local search: particles {i}-{i2} again, {bt} per batch")
                        continue
                    undo_ = None
                    i = i2
                if grp is not None:
                    return float(ch_), int(sw_), rp, rc, rpg, rcg
                return float(ch_), int(sw_), rp, rc

            z_it0 = z.clone()
            ho_res_.clear()
            with prof("estep"):
                if k_al_h[0] == k_al_h[1]:
                    parts_ = on_devices(clf, min(n_e, n), estep)     # (active_set: n is the block's here)
                else:
                    # two bands - membrane_auto decided differently in the two halves: the local search
                    # runs once per half, every particle searched in that half's band exactly as in a run where both
                    # halves had it (the same batches), and each half keeps its own particles' results (the other
                    # half's put back after its pass) - nothing of one half's band reaches the other half's poses
                    out_ = dict(A=A, t=t, z=z, pose_sd=pose_sd, edge_m=edge_m, llm_all=llm_all, act_off=act_off,
                                score=score, pscale_new=pscale_new, pscale_pw=pscale_pw, copy_k=copy_k)
                    if marg:
                        out_.update(marg_D=marg_D, marg_dt=marg_dt, marg_w=marg_w, marg_mass=marg_mass)
                    if sup_new is not None:
                        out_.update({"sup_" + k_: sup_new[k_] for k_ in ("j", "w", "A0", "t0")}, soft_stat=soft_stat)
                    out_ = {k_: v_ for k_, v_ in out_.items() if v_ is not None}
                    rows0_ = {k_: v_.clone() for k_, v_ in out_.items()}    # (not snap_: the retry's _IterState)
                    first_ = None
                    parts_ = []
                    try:
                        for h_s in (0, 1):
                            if h_s == 1:
                                first_ = {k_: v_.clone() for k_, v_ in out_.items()}
                                for k_, v_ in out_.items():
                                    v_.copy_(rows0_[k_])
                            k_al = k_al_h[h_s]
                            band, fyb, fxb, E, shb, isig, Fb, band_lo, lo_sel = _search_band(
                                kr, fy, fx, sg, sigma2, b, ph, k_al, coarse, two)
                            est_half[0] = h_s
                            try:
                                parts_ += on_devices(clf, min(n_e, n), estep)
                            finally:
                                est_half[0] = None
                        for k_, v_ in out_.items():
                            s0_ = (half == 0).to(v_.device)
                            v_[s0_] = first_[k_][s0_]
                    finally:
                        out_ = rows0_ = first_ = None
                    k_al = max(k_al_h)
                    band, fyb, fxb, E, shb, isig, Fb, band_lo, lo_sel = _search_band(kr, fy, fx, sg, sigma2, b, ph, k_al,
                                                                                      coarse, two)
            sec_ = prof("post")
            sec_.__enter__()
            changed = sum(p_[0] for p_ in parts_)
            switched = sum(p_[1] for p_ in parts_)
            if n_e < n:             # (coarse_sample) the sample's shares stand for the set's
                changed, switched = changed * n / n_e, switched * n / n_e
            act_info = None
            if full_ is not None:
                # (active_set) the block's results into the set's arrays; the share off the grid centre extrapolated
                # from the block (activeset.pick's weights)
                blk_ = dict(A=A, t=t, z=z, score=score, pscale_new=pscale_new, pscale_pw=pscale_pw,
                            pose_sd=pose_sd,
                            marg_D=marg_D,
                            marg_dt=marg_dt, marg_w=marg_w, marg_mass=marg_mass, llm_all=llm_all)
                (A, t, z, idx, half, pscale, score, pscale_new, pose_sd, grp, marg_D, marg_dt, marg_w, marg_mass,
                 llm_all, n, pscale_pw) = (full_[k_] for k_ in (
                    "A", "t", "z", "idx", "half", "pscale", "score", "pscale_new", "pose_sd", "grp", "marg_D", "marg_dt",
                    "marg_w", "marg_mass", "llm_all", "n", "pscale_pw"))
                A[rw_], t[rw_], z[rw_] = blk_["A"], blk_["t"], blk_["z"]
                score[rw_], pscale_new[rw_], pose_sd[rw_] = blk_["score"], blk_["pscale_new"], blk_["pose_sd"]
                pscale_pw[rw_] = blk_["pscale_pw"]
                llm_all[rw_] = blk_["llm_all"]
                if copy_k is not None:      # (symmetry relaxation) the particles not searched kept their copy
                    ck_ = torch.full((n, M), copy_id, dtype=torch.long, device=dev)
                    ck_[rw_] = copy_k
                    copy_k = ck_
                if marg:
                    marg_D[rw_], marg_dt[rw_], marg_w[rw_], marg_mass[rw_] = (blk_[k_] for k_ in (
                        "marg_D", "marg_dt", "marg_w", "marg_mass"))
                z_it0 = z.clone()
                act_info = dict(searched=int(len(rw_)), off_centre=round(changed / max(1, len(rw_)), 4))
                changed = min(float(n), _as.extrapolate(act_off, act_part[1]))
                act_force[rw_] = False
                act_k += 1
                if act_rest:
                    act_rest, act_last = False, "rest"
                else:
                    act_last = "probe"
                    act_judge["share"] = len(rw_) / max(1, n)
                    act_b += 1
                if act_cache.get("rec") is None:
                    # no kept accumulators (keep off, or no memory for them): no judge - the rest always follows, and
                    # the passes end with the iterations they stand for
                    if act_last == "probe":
                        act_rest = True
                    else:
                        act_judge["passes"] += 1
                        if act_judge["passes"] >= act_judge["cap"]:
                            n_stop = it + 1
                act_info["kind"] = act_last
                blk_ = full_ = None
            else:
                act_force.zero_()
            hel_cls_ = None
            if M > 1 and hel is not None and hel.filament is not None and hel.class_unit != "segment":
                # helical classification: a filament (or a stretch of it, class_unit "window") is one class - the evidence
                # of its segments summed (hx.filament_class_evidence; overlapping segments share their data, so the sum is
                # divided by the overlap); every segment then takes its unit's class, at its own pose in that class
                ev_ = llm_all.clone()
                ev_[:, [m for m in range(M) if not alive[m]]] = -float("inf")
                llm_all = hx.filament_class_evidence(ev_, hel.filament, hel.track, hel.class_unit, hel.class_window_a,
                                                     hel.class_overlap).to(dev)
                z_seg_ = ev_.argmax(1)
                z = llm_all.argmax(1)
                switched = int((z != z_it0).sum())
                hel_cls_ = dict(segments_against=round(float((z_seg_ != z).float().mean()), 4))
                del ev_, z_seg_
            res_pow = sum(p_[2].to(dev) for p_ in parts_).float()      # (summed wide, per device and here)
            res_cnt = sum(p_[3].to(dev) for p_ in parts_).float()
            if grp is not None:
                rpg_ = sum(p_[4].to(dev) for p_ in parts_).float()
                rcg_ = sum(p_[5].to(dev) for p_ in parts_).float()
            parts_ = None
            marg_info = None
            if marg:
                smp_ = gpu.sample(n, 100000, it, dev)
                qs_ = torch.tensor([0.1, 0.5, 0.9], device=dev)
                q_ = torch.quantile(marg_w[smp_, 0], qs_)
                qm_ = torch.quantile(marg_mass[smp_], qs_)
                ess_ = float((1.0 / (marg_w[smp_] ** 2).sum(1).clamp_min(1e-12)).median())
                # insertions per particle in the back-projection: the distinct rotations among the points it inserts
                w_s, D_s = marg_w[smp_] > 1e-3, marg_D[smp_]
                ins_ = torch.zeros(len(smp_), device=dev)
                for k_ in range(marg):
                    dup_ = torch.zeros(len(smp_), dtype=torch.bool, device=dev)
                    for k2_ in range(k_):
                        dup_ |= w_s[:, k2_] & (D_s[:, k_] == D_s[:, k2_]).flatten(1).all(1)
                    ins_ += (w_s[:, k_] & ~dup_).float()
                ins_ = float(ins_.mean())
                marg_info = dict(best_weight=[round(float(v), 3) for v in q_], retained_mass=[round(float(v), 3) for v in qm_],
                                 ess_median=round(ess_, 2), insertions=round(ins_, 2), temperature=round(2.0 / tf, 3))
                log(f"[3d] marginalisation: weight of the best of {marg} poses 10 / 50 / 90 % {float(q_[0]):.2f} / "
                    f"{float(q_[1]):.2f} / {float(q_[2]):.2f}; share of the scored local posterior kept "
                    f"{float(qm_[0]):.2f} / {float(qm_[1]):.2f} / {float(qm_[2]):.2f}, effective poses (median) {ess_:.2f}, "
                    f"insertions per particle {ins_:.2f}")
            edge_info = soft_info = None
            okm_ = torch.isfinite(edge_m[:, 0])
            if bool(okm_.any()):
                e_ = edge_m[okm_]
                e_ = e_[gpu.sample(len(e_), 100000, it, dev)]
                qe_ = torch.quantile(e_, torch.tensor([0.5, 0.9], device=dev), dim=0)
                edge_info = dict(rot=[round(float(qe_[0, 0]), 4), round(float(qe_[1, 0]), 4)],
                                 shift=[round(float(qe_[0, 1]), 4), round(float(qe_[1, 1]), 4)],
                                 mean=[round(float(e_[:, 0].mean()), 4), round(float(e_[:, 1].mean()), 4)],
                                 temperature=round(2.0 / tf, 3))
                del e_, qe_
            del okm_
            soft_sup = sup_new
            if sup_new is not None:
                ss_ = soft_stat[gpu.sample(n, 100000, it, dev)]
                qs_ = torch.quantile(ss_, torch.tensor([0.1, 0.5, 0.9], device=dev), dim=0)
                soft_info = dict(mass=float(soft_mass), max_points=int(K_s), temperature=round(2.0 / tf, 3),
                                 kept_mass=[round(float(v), 4) for v in qs_[:, 0]],
                                 points=[int(v) for v in qs_[:, 1]], rotations=[int(v) for v in qs_[:, 2]],
                                 ess=[round(float(v), 1) for v in qs_[:, 3]],
                                 at_cap=round(float(((ss_[:, 1] >= K_s) & (ss_[:, 0] < soft_mass)).float().mean()), 4))
                log(f"[3d] soft insertion (share {soft_mass:g} of the local posterior at T = {2.0 / tf:g}, at most {K_s} "
                    f"points): kept share 10 / 50 / 90 % {soft_info['kept_mass'][0]:.3f} / {soft_info['kept_mass'][1]:.3f} / "
                    f"{soft_info['kept_mass'][2]:.3f}, points {soft_info['points'][1]} (rotations {soft_info['rotations'][1]}), "
                    f"effective points {soft_info['ess'][1]:.1f} (medians), at the cap {soft_info['at_cap']:.1%}")
                del ss_, qs_
            sup_new = None
            # (on the plain 3 x 3 x 3 grid the outer shell is 26 of 27 rotations: its mass says nothing, so no log line)
            if edge_info is not None and (pose_fine > 1 or pose_window != 1.0):
                log(f"[3d] posterior on the window's edge (T = {2.0 / tf:g}): outer rotations median {edge_info['rot'][0]:.3f} "
                    f"(90 % {edge_info['rot'][1]:.3f}), outer shifts {edge_info['shift'][0]:.3f} ({edge_info['shift'][1]:.3f}); "
                    f"grid {2 * nr_ + 1}^3 rotations {step / pose_fine:.3f} deg apart x {Sh} shifts "
                    f"{float(ts[1] - ts[0]) if len(ts) > 1 else 0:.3f} A apart")
            if M > 1:
                lm = llm_all.clone()
                lm[:, [m for m in range(M) if not alive[m]]] = -float("inf")
                if soft:
                    if T0 is None:   # the typical particle starts near 60/40
                        top2 = lm.topk(2, dim=1).values
                        T0 = max(1.0, float((top2[:, 0] - top2[:, 1]).nan_to_num(0).median()) * ll_post / 0.4)
                    f_ = min(1.0, it / max(1.0, n_iter / 2))
                    # class_prior: the classes' shares in the soft weights too (lpi_ in the scores' units)
                    post = torch.softmax((lm + (0.0 if lpi_ is None else lpi_[None])) * ll_post / T0 ** (1 - f_),
                                         dim=1)
                else:
                    post = F.one_hot(z, M).float()
            # (active_set: a block's pass leaves the noise spectra and the scales' median as the last full pass made them)
            if noise_model == "residual" and act_info is None:       # "white": sigma2 stays 1 (diagnostic)
                if it == 0 and refine_particles.last_noise_start is not None:   # the estimate vs the residual it stands in for
                    g_ = (res_cnt > 0) & (res_pow > 0)
                    g_[:2] = False
                    r_ = (sigma2[g_] / (res_pow[g_] / res_cnt[g_])).float().cpu()
                    refine_particles.last_noise_start.update(
                        first_residual=[float(f"{float(v):.4g}") for v in (res_pow / res_cnt.clamp_min(1)).cpu()],
                        start_over_residual=[round(float(x), 3) for x in torch.quantile(r_, torch.tensor([0.05, 0.5, 0.95]))])
                    log("[3d] starting noise spectrum / first iteration's residual spectrum in the alignment band: 5 / 50 / 95 % "
                        + " / ".join(f"{x:.2f}" for x in refine_particles.last_noise_start["start_over_residual"]))
                sigma2 = pooled_residual_spectrum(res_pow, res_cnt, sigma2)
            if particle_scale:
                a_ = pscale_new.nan_to_num(1.0)
                hv_ = half.to(a_.device).long()
                ok_a_ = torch.isfinite(pscale_new) & torch.isfinite(pscale_pw) & (pscale_pw > 0)    # (fitted estimates)
                # each half set's scales about its OWN median (half_medians: no number of the other half's particles)
                if n_e < n:         # (coarse_sample) the sample's scales, about the sample's medians; the others stay 1
                    act_med = half_medians(a_[:n_e], hv_[:n_e], ok_a_[:n_e])
                    pscale[:n_e] = (a_[:n_e] / act_med[hv_[:n_e]]).clamp(0.2, 5.0)
                elif act_info is None:
                    act_med = half_medians(a_, hv_, ok_a_)
                    pscale = (a_ / act_med[hv_]).clamp(0.2, 5.0)
                else:
                    pscale[rw_] = (a_[rw_] / act_med[hv_[rw_]]).clamp(0.2, 5.0)
                # (ref_denmod) each scale's reliability (scale_reliability, each half set from its own particles):
                # the noise groups take k (a - 1) + 1 - on pure noise k ~ 0 (unit scales), CB1 ~ 0.45
                pscale_k = scale_reliability(pscale, pscale_new, pscale_pw, act_med, half)
                q_ = torch.quantile(pscale[gpu.sample(n, 100000, it, dev)], torch.tensor([0.05, 0.5, 0.95], device=dev))
                if it == 0 or it == n_iter - 1:
                    qk_ = torch.quantile(pscale_k[gpu.sample(n, 100000, it, dev)], torch.tensor([0.05, 0.5, 0.95],
                                                                                                device=dev))
                    log(f"[3d] per-particle scale: 5 / 50 / 95 % {float(q_[0]):.2f} / {float(q_[1]):.2f} / {float(q_[2]):.2f}"
                        f"; its reliability k {float(qk_[0]):.2f} / {float(qk_[1]):.2f} / {float(qk_[2]):.2f}")
                refine_particles.last_scale_k = float(pscale_k.mean())
            elif act_info is None:
                act_med = 1.0
            if act_info is None:
                sigma2[res_cnt == 0] = sigma2[res_cnt > 0][-1] if (res_cnt > 0).any() else 1.0
            if ho_res_:             # (local_reg_heldout) each half's own residual spectrum; a shell without its own
                rh_ = sum(v_.to(dev) for v_ in ho_res_.values())        # residuals is not scored (NaN), never pooled
                ho_sig_ = [torch.where(rh_[h_, 1] > 0, rh_[h_, 0] / rh_[h_, 1].clamp_min(1),
                                       torch.full_like(rh_[h_, 0], float("nan"))).clamp_min(1e-30)
                           for h_ in (0, 1)]
                del rh_
            else:
                ho_sig_ = None
            if grp is not None and act_info is None:
                # each group's residual spectrum, shrunk towards the global one with noise_group_prior particles' weight (a
                # particle adds one count per Fourier voxel of the shell: the pseudo-count is the prior x voxels per shell)
                if k_al_h[0] == k_al_h[1]:
                    vox_ = (res_cnt / max(n, 1)).clamp_min(1e-6)
                else:               # (two bands) per shell, the particles whose band reaches it
                    hn_ = half[:n].to(dev)
                    n_sh_ = sum(int((hn_ == h_).sum()) * (torch.bincount(
                        torch.round(kr[(kr >= 1) & (kr <= k_al_h[h_])]).long().to(dev),
                        minlength=len(res_cnt)) > 0).float() for h_ in (0, 1))
                    vox_ = (res_cnt / n_sh_.clamp_min(1)).clamp_min(1e-6)
                    del hn_, n_sh_
                tau_ = noise_group_prior * vox_
                sig_g = ((rpg_ + tau_[None] * sigma2[None]) / (rcg_ + tau_[None])).clamp_min(1e-12)
                sig_g[:, res_cnt == 0] = sigma2[None, res_cnt == 0].expand(n_grp, -1)
                if it == 0 or it == n_iter - 1:
                    band_ = (res_cnt > 0).nonzero().flatten()
                    rel_ = (sig_g[:, band_] / sigma2[None, band_]).mean(1)
                    q_ = torch.quantile(rel_.float(), torch.tensor([0.05, 0.5, 0.95], device=rel_.device))
                    log(f"[3d] noise per group / global in the alignment band: 5 / 50 / 95 % {float(q_[0]):.2f} / "
                        f"{float(q_[1]):.2f} / {float(q_[2]):.2f}")
                del rpg_, rcg_
            for m in range(M):
                if not (alive[m] and M > 1 and sum(alive) > 1):        # never the last one
                    continue
                in_m_ = z == m
                pop_m_ = int(in_m_.sum())           # (now: an earlier class's merge may have grown it)
                core_n_ = pop_m_
                if CLASS_MIN <= pop_m_ < CLASS_CORE_SHARE * n:
                    oth_ = [q for q in range(M) if alive[q] and q != m]
                    lo_ = (llm_all[:, m] - llm_all[:, oth_].amax(1)) * ll_post      # log-odds against the best other
                    conf_ = int((in_m_ & (lo_ >= math.log(CLASS_CORE_POST / (1 - CLASS_CORE_POST)))).sum())
                    # members that kept the class through this iteration's search (z_it0: before it; after a global
                    # search, its classes): a real minority stays, a class collecting particles at random does not
                    core_n_ = max(conf_, int((in_m_ & (z_it0 == m)).sum()))
                why_ = class_floor(pop_m_, core_n_, n)
                if why_ is None:
                    if pop_m_ < max(50, 0.01 * n):
                        log(f"[3d] 3D class {m + 1} holds {pop_m_} particles, {core_n_} of them assigned consistently: "
                            f"kept")
                else:
                    alive[m] = False
                    log(f"[3d] 3D class {m + 1} kept only {pop_m_} particles ({why_}): merged into the others")
                    retired_.append(dict(cls=m + 1, particles=pop_m_, iteration=it + 1, why=why_))
                    if pop_m_:                        # its particles go to the live model that fits them best
                        others = torch.tensor([q for q in range(M) if alive[q]], device=dev)
                        sel = z == m
                        z[sel] = others[llm_all[sel][:, others].argmax(1)]
                    post[:, m] = 0
                    post = post / post.sum(1, keepdim=True).clamp_min(1e-12)
            pops = torch.bincount(z, minlength=M).tolist()
            # per particle, in its (new) model: the angle and shift this iteration moved it ("moved" only counts
            # particles whose best hypothesis is not the centre: after each halving of the step most find a neighbour
            # half a coarse step away, so it alternates ~75 % / ~25 % without saying how far)
            Q = A_prev[ar_n, z].transpose(1, 2) @ A[ar_n, z]
            # the smallest angle over the symmetry-related poses (A g: same projection): a C3 particle the rescue moved by
            # 120 deg has not changed its pose (the log said 90% 124 deg)
            tr = torch.einsum("nij,kji->nk", Q, ops.to(Q.dtype)).amax(1) if len(ops) > 1 else Q.diagonal(dim1=-2, dim2=-1).sum(-1)
            d_ang = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
            d_sh = (t[ar_n, z] - t_prev[ar_n, z]).norm(dim=-1)
            cp_sw = None
            if copy_k is not None and n_e == n:
                # (symmetry relaxation) per half set, the share of particles whose best hypothesis (in the model they
                # took) was another copy of the pose: an operator of relax_ops that is not the identity
                moved_ = (copy_k[ar_n, z] != copy_id).cpu()
                hv_ = half.cpu()
                cp_sw = [float(moved_[hv_ == h_].float().mean()) if bool((hv_ == h_).any()) else 0.0 for h_ in (0, 1)]
                del moved_
            copy_k = None
            d_ang_all, d_sh_all = d_ang, d_sh         # (iter_stats: one value per particle)
            if n_e < n:             # (coarse_sample) the sample's moves; the others NaN in the per-particle record
                d_ang, d_sh = d_ang[:n_e], d_sh[:n_e]
                d_ang_all, d_sh_all = d_ang_all.clone(), d_sh_all.clone()
                d_ang_all[n_e:], d_sh_all[n_e:] = float("nan"), float("nan")
            del Q, A_prev, t_prev
            ch = dict(change_deg=round(float(d_ang.median()), 3), change_p90_deg=round(float(d_ang.quantile(0.9)), 3),
                      shift_change_a=round(float(d_sh.median()), 3), shift_change_p90_a=round(float(d_sh.quantile(0.9)), 3))
            # median over every particle with a posterior (min_step_deg auto decides on it). With active_set /
            # coarse_sample only the searched particles have one (the others NaN): the median is theirs - under
            # active_set the particles still moving, whose posterior is wider, which errs towards keeping the step
            psd_ = float(pose_sd.nanmedian()) if bool(torch.isfinite(pose_sd).any()) else float("nan")
            pose_sd.fill_(float("nan"))
            if psd_ == psd_:
                ch["posterior_sd_steps"] = round(psd_, 3)
            if cp_sw is not None:
                ch["copy_changed"] = [round(c_, 4) for c_ in cp_sw]
            log(f"[3d] particles it {it + 1}/{n_stop}: align {al_res:.2f} A, step {step:.2f} deg, "
                f"pose change median {ch['change_deg']:.2f} deg (90%: {ch['change_p90_deg']:.1f}), shift "
                f"{ch['shift_change_a']:.2f} A, {changed / n * 100:.0f}% off the grid centre"
                + (f", pose posterior sd {psd_:.2f} steps" if psd_ == psd_ else "") + (f", {switched / n * 100:.1f}% switched model, per model {pops}" if M > 1 else "")
                + (f", mean max posterior {float(post.max(1).values.mean()):.3f}" if soft and M > 1 else "")
                + (f"; coarse sample: {n_e:,} particles searched" if n_e < n else "")
                + (f"; active set ({act_info['kind']}): {act_info['searched']} particles searched "
                   f"({act_info['off_centre'] * 100:.0f}% of them off the centre)" if act_info is not None else "")
                + f" ({since(t0):.1f}s)")
            if cp_sw is not None:
                relax_sw.append(max(cp_sw))
                more_ = it + 1 == relax_iters and relax_left > 0 and n_stop == n_iter and relax_sw[-1] > RELAX_MORE_FRAC
                log(f"[3d] symmetry relaxation: {cp_sw[0]:.1%} / {cp_sw[1]:.1%} of half sets 1 / 2 changed copy"
                    + ("; one more relaxed iteration (a half set has not settled on its copies)" if more_ else ""))
                if more_:
                    relax_left -= 1
                    relax_iters += 1
                    n_iter = n_stop = n_iter + 1
            if act_info is not None and refine_particles.last_active is not None:
                refine_particles.last_active.append(dict(it=it + 1, **act_info))
            history.append(dict(it=it + 1, **({"active": act_info} if act_info is not None else {}),
                                **({"coarse_sample": int(n_e)} if n_e < n else {}), align_res=round(al_res, 3), step=round(step, 3), moved=round(changed / n, 4),
                                # (two bands, membrane_auto: each half's alignment band, A)
                                **({"align_band_a": [round(box_a / k_, 3) for k_ in k_al_h]}
                                   if k_al_h[0] != k_al_h[1] else {}),
                                switched=round(switched / n, 4), pops=pops, **ch, 
                                **({"local_reg": lr_it} if lr_it is not None else {}),
                                **({"marginalization": marg_info} if marg_info is not None else {}),
                                **({"edge_mass": edge_info} if edge_info is not None else {}),
                                **({"soft": soft_info} if soft_info is not None else {}),
                                **({"soft_final": True} if soft_from is not None else {}),
                                **({"max_posterior": round(float(post.max(1).values.mean()), 4)} if M > 1 else {})))
            if shared_pose and M > 1:
                history[-1]["shared_pose"] = dict(mode=shared_pose if (shared_pose == "class" or mrefs is not None)
                                                  else "class", keep=int(min(max(1, int(shared_keep)), J)))
                refine_particles.last_shared_pose = (refine_particles.last_shared_pose or []) + [
                    dict(it=it + 1, **history[-1]["shared_pose"])]
            if POSE_HOOK is not None:
                POSE_HOOK(it + 1, A[ar_n, z], t[ar_n, z], history[-1])
            if iters is not None:
                iters["angle"].append(d_ang_all.cpu().numpy().astype(np.float16))
                iters["shift"].append(d_sh_all.cpu().numpy().astype(np.float16))
                fit_ = score.cpu().numpy().astype(np.float16)
                if n_e < n:         # (coarse_sample: the rows not searched have no fit this iteration)
                    fit_ = fit_.copy()
                    fit_[n_e:] = np.nan
                iters["fit"].append(fit_)
            if hel is not None:
                # (after the pose statistics: a wrap changes rot by the twist, a flip turns the pose round; neither is a
                # move of the search). Several models: per model, each segment's pose there (classification)
                per_ = []
                fk_ = None if hel.filament is None else \
                    torch.as_tensor(np.unique(np.asarray(hel.filament), return_inverse=True)[1].reshape(-1))
                for m_ in range(M):
                    hm_ = hels[m_]
                    hinfo = dict(rise_a=[round(r_, 5) for r_, _ in hm_.halves_sym],
                                 twist_deg=[round(w_, 5) for _, w_ in hm_.halves_sym])
                    if not alive[m_]:
                        per_.append(hinfo)
                        continue
                    if m_ == 0 and hel_reg_ is not None:
                        hinfo["register"] = hel_reg_
                    if any(a_ is not None for a_ in hm_.dihedral_axes):
                        hinfo["dihedral_axis"] = [None if a_ is None else [round(x_, 3) for x_ in a_]
                                                  for a_ in hm_.dihedral_axes]
                    if hel.vote and hel_gp is not None and fk_ is not None:
                        # each filament's polarity from its segments' evidence: in a filament whose segments disagree,
                        # every segment is scored at its pose and turned round (rot searched), evidence = the best score
                        # along the prior direction minus the best against it, summed per filament (hx.filament_polarity:
                        # a clear segment outweighs several unsure ones - counting segments let a wrong majority win; ties
                        # by the count, then +1); the segments against it are turned round to their best flipped pose
                        pol_ = hx.polarity(A[:, m_], hel_gp).cpu()
                        nf_ = int(fk_.max()) + 1
                        npos_ = torch.zeros(nf_).index_add_(0, fk_, (pol_ > 0).float())
                        cnt_ = torch.bincount(fk_, minlength=nf_).float()
                        mixed_ = ((npos_ > 0) & (npos_ < cnt_))[fk_]
                        w_ = torch.nonzero(mixed_).squeeze(1)
                        tf_ = time.perf_counter()
                        ev_ = torch.zeros(n, dtype=torch.float64)
                        Af_, tf2_ = torch.zeros(len(w_), 3, 3), torch.zeros(len(w_), 2)
                        okf_ = torch.ones(len(w_), dtype=torch.bool)       # a flipped pose inside the view limit exists
                        for c0 in range(0, len(w_), 512):
                            ww = w_[c0:c0 + 512]
                            wd = ww.to(dev)
                            cand = torch.cat([A[wd, m_][:, None], hx.flip_candidates(A[wd, m_], max(1.0, step))], 1).cpu()
                            ll_, tb_ = score_poses_multi(clf, idx[ww], cand, t[wd, m_].cpu(), refs[m_], half[ww], al_res,
                                                         sigma2=sigma2, box=b, shifts=sg.cpu(), particle_scales=pscale[ww])
                            ll_, tb_ = ll_.cpu(), tb_.cpu()
                            if tl_:
                                ll_[:, 1:] = ll_[:, 1:].masked_fill(~tilt_inside(cand[:, 1:], tl_).cpu(), -float("inf"))
                            vf_, k_ = ll_[:, 1:].max(1)
                            ar_ = torch.arange(len(ww))
                            fin_ = torch.isfinite(vf_)
                            okf_[c0:c0 + len(ww)] = fin_
                            ev_[ww] = torch.where(fin_, pol_[ww].double() * (ll_[:, 0] - vf_).double(),
                                                  torch.zeros(len(ww), dtype=torch.float64))
                            Af_[c0:c0 + len(ww)], tf2_[c0:c0 + len(ww)] = cand[ar_, k_ + 1], tb_[ar_, k_ + 1]
                            del cand, ll_, tb_
                        flip = torch.as_tensor(hx.vote_polarity(pol_, hel.filament, ev_))
                        fw_ = flip[w_] & okf_                               # (only mixed filaments' segments are flipped)
                        if fw_.any():
                            A[w_[fw_].to(dev), m_] = Af_[fw_].to(dev)
                            t[w_[fw_].to(dev), m_] = tf2_[fw_].to(dev)
                            if marg and not legacy_marg:      # a turned segment's scored support was the other polarity's
                                wf_ = w_[fw_].to(dev)
                                marg_w[wf_] = F.one_hot(torch.zeros(len(wf_), dtype=torch.long, device=dev), marg).float()
                                marg_D[wf_] = torch.eye(3, device=dev)
                                marg_dt[wf_] = 0.0
                        w_ = w_[fw_]
                        hinfo["flipped"] = int(len(w_))
                        if len(w_):
                            log(f"[helical] {f'class {m_ + 1}: ' if M > 1 else ''}polarity: {len(w_)} segments "
                                f"({len(w_) / n * 100:.1f}%) against their filament's majority turned round "
                                f"({time.perf_counter() - tf_:.1f}s)")
                    kk_ = torch.zeros(n, device=dev)
                    for h_ in (0, 1):               # shifts along the axis into +-rise / 2 (each half with its own symmetry)
                        sel_ = torch.nonzero(half.to(dev) == h_).squeeze(1)
                        if len(sel_):
                            A[sel_, m_], t[sel_, m_], kk_[sel_] = hx.wrap_axial(A[sel_, m_], t[sel_, m_],
                                                                                *hm_.halves_sym[h_])
                    hinfo["wrapped"] = round(float((kk_ != 0).float().mean()), 4)
                    if M > 1:
                        hinfo["segments"] = int(pops[m_])
                    hm_.history.append(dict(it=it + 1, **hinfo))
                    per_.append(hinfo)
                hinfo = dict(per_[0])
                if M > 1:
                    hinfo["classes"] = per_
                    if hel_cls_ is not None:
                        hinfo.update(hel_cls_)
                history[-1]["helical"] = hinfo
            act_next = False
            if soft_from is not None:
                pass            # (soft_final) its iterations keep the hard refinement's last step
            elif step_scale is None and FAST_STEPS and M == 1 and not limited:
                # (not with search limits: a focused refinement's poses travel several steps at one step size - the
                # domain of tests/test_subtract.py stayed at the consensus resolution when the step halved every time)
                # once the poses settle (< 30 % off the grid centre), halve the step every iteration: after a halving most
                # particles move to a neighbour of the finer grid (where they already were, to within the old step), and a
                # second pass at the same step moved them ~0 (INX-6 C8: median 0.03 deg, 15-22 % moved, the resolution
                # unchanged; one pass of 10 was 48 s). At step_min, a pass with < 15 % moved ends the refinement, unless
                # a global / rescue / symmetry-relaxation iteration is still to come.
                # POSE_FLOOR: the step also stops halving where the poses' posterior on the local grid is as wide as the
                # grid (median particle): a finer grid only resolves noise (112k particles at 0.94 A/px, marginalize 4: the
                # best of 4 poses weighed 0.25 - flat - from step 0.59 down to 0.25 deg, four iterations at ~205 s each
                # that left the map at 2.79 A) - off by default, see POSE_FLOOR. CELERIS_STILL_STOP=1: a second pass at the
                # same step whose median pose change is under half a step has converged as well as < 15 % off the grid
                # centre (with marginalisation that share stays at 15-30 % while the median change is ~0.04 deg); off: on
                # CB1 it saved one of 9 iterations and lost 0.007 map-model band (0.457 vs 0.463)
                if settled:
                    finer_step_min(step, psd_, it)
                at_min = step <= step_min * 1.001 or floor_hit
                later = [a for a in tuple(global_at) + lr_its
                         + (tuple(rescue_at) if rescue_frac > 0 and not (ann is not None and not ann["rescue"]
                                                                         and ann_sup is not None) else ())
                         + ((it + 2,) if ann is not None and ann_n < ann["n"] else ()) if a > it + 1]
                still = prev_step is not None and abs(step - prev_step) < 1e-6 and ch["change_deg"] < 0.5 * step \
                    and (os.environ.get("CELERIS_STILL_STOP", "0") == "1"
                         or (ann is not None and bool(ann["still_stop"]) and ann_sup is not None))
                # (active_set) every particle searched once more since the first pass at this step: the sweep is done
                # (active_set: once the probes have begun, their judge ends the hard refinement, or the iterations, or
                # this rule on the particles a probe or a rest searched - no more passes than without the option)
                if act_k > 0 and act_info is not None and at_min and changed / n < 0.15 and act["judge"]:
                    act_judge["few"] = True
                    if act_cache.get("rec") is None:        # (no kept accumulators: no judge to end it there)
                        act_rest, n_stop = False, it + 1
                # (coarse_sample: not before the first pass over every particle - those before it search and
                # reconstruct the sample only, and the run ended on them)
                if at_min and settled and act_k == 0 and (changed / n < 0.15 or still) and not later \
                        and it + 1 >= max(relax_iters, conv_from) \
                        and it + 1 < n_iter and (trials is None or trials["chosen"] is not None) \
                        and not (cr_ and it + 1 < coarse_until):
                    if free_rows is not None and lr_ho_ is not None:
                        # (local_reg_heldout) not with the free set still out: the choice is kept as it stands and the
                        # free particles go back in; the run may stop after a search of their whole spectra
                        fz_ = lr_ho_.freeze_last(it + 1, float((local_reg_opts or {}).get("power", 1.0)))
                        release_free(lr_ho_.last_new)
                        refine_particles.last_heldout = lr_ho_.summary()
                        log(f"[3d] poses converged with the held-out choice open: local_reg power {fz_[0]:g} / "
                            f"{fz_[1]:g} kept ({lr_ho_.frozen_why}), the held-out particles back in for one more search")
                    else:
                        converged = True
                        log(f"[3d] poses converged at the finest step ({step:g} deg): no more iterations needed "
                            f"({it + 1} of {n_iter})")
                prev_step = step
                settled = settled or (changed / n < 0.3 and it + 1 >= settle_from)
                if settled and not floor_hit and step > step_min * 1.001 and pose_floor > 0 and psd_ == psd_ \
                        and psd_ >= pose_floor:
                    floor_hit = True
                    log(f"[3d] the pose posterior is as wide as the grid (median sd {psd_:.2f} steps of {step:.2f} deg, "
                        f"floor {pose_floor:g}): the step stays at {step:.2f} deg")
                    history[-1]["step_floor"] = round(step, 3)
                if settled and not floor_hit:
                    step = max(step_min, step / (stepchain_opt("div", 2.0) if STEPCHAIN else 2.0))
                # (active_set) the next pass is expected to search a block: its reconstruction keeps the accumulators
                act_next = bool(act is not None and settled and not converged and it + 1 < n_stop and it + 2 > conv_from
                                and (act_k > 0 or n_iter - (it + 1) >= 2)
                                and (step <= step_min * 1.001 or floor_hit) and abs(step - prev_step) < 1e-6
                                and not [a for a in later if a == it + 2] and act_med is not None
                                and cs_e(it) >= n)    # (coarse_sample: no probe before a pass over every particle)
            elif step_scale is None and changed / n < 0.3:
                if early_stop and M > 1 and step <= step_min * 1.001 and switched / n < float(early_stop) \
                        and ch["change_deg"] < 0.5 * step and it + 1 < n_iter and it + 1 >= relax_iters \
                        and not [a for a in tuple(global_at) + (tuple(rescue_at) if rescue_frac > 0 else ())
                                 + tuple(late_rescue) if a > it + 1]:
                    converged = True
                    refine_particles.last_early_stop = it + 1
                    history[-1]["early_stop"] = True
                    log(f"[3d] classes and poses settled at the finest step ({step:g} deg): {switched / n:.2%} of the "
                        f"particles changed model, median pose change {ch['change_deg']:.2f} deg; no more iterations "
                        f"needed ({it + 1} of {n_iter})")
                finer_step_min(step, psd_, it)
                step = max(step_min, step / 2)
            if soft_try:
                # (soft_last) still the last pass, at the step the soft iteration would search at (a finer finest step
                # chosen after it, or more iterations: the soft iteration runs as before)
                last_ = soft_last and (converged or it + 1 == n_stop) and abs(step - soft_step_try) < 1e-6
                if (converged and not soft_last or last_) and soft_sup is not None:
                    # the pass that showed the poses converged was a soft one: the last reconstruction is made from it
                    soft_from, soft_t0 = it, soft_t0_try
                    n_stop, converged, soft_on = it + 1, False, True
                    if marg:
                        marg, marg_w, marg_D, marg_dt, marg_mass = 0, None, None, None, None
                    history[-1]["soft_final"] = True
                    if soft_last:
                        soft_last_used = True
                        log(f"[3d] soft_final: the last pass (iteration {it + 1}, step {step:g} deg) kept the soft support "
                            f"(share {soft_mass:g} of each particle's local posterior): the last reconstruction is made "
                            f"from it, without a soft iteration of its own")
                    else:
                        log(f"[3d] soft_final: the pass that showed the poses converged (iteration {it + 1}) kept the "
                            f"soft support (share {soft_mass:g} of each particle's local posterior): the last "
                            f"reconstruction is made from it")
                else:
                    soft_sup = None         # not converged (or no support): the hard refinement goes on
            wpart = torch.ones(n, device=dev)
            if ann_pw is not None:      # (anneal_basins peak_weight) undecided particles count less
                wpart = wpart * ann_pw
            if drop_frac > 0:
                rel = torch.empty_like(score)        # fit relative to particles of similar defocus
                for g_ in range(int(dgrp.max()) + 1):
                    sel = dgrp == g_
                    if sel.any():
                        rel[sel] = score[sel] / score[sel].median().clamp_min(1e-6)
                wpart[rel < torch.quantile(rel, drop_frac)] = 0
            if rebalance > 0:
                wpart = wpart * _view_weights(A[ar_n, z], rebalance)
            if view_gamma > 0:      # EXPERIMENTAL (Refine3D rebalance): continuous weights, measured worse than none
                wpart = wpart * _view_gamma_weights(A[ar_n, z], view_gamma, sym=sym)
            if free_rows is not None:       # (local_reg_heldout) the free set out of the next reconstruction too
                wpart = wpart * (~free_rows).to(wpart.device).float()
            sec_.__exit__()
            if prof.on:
                pr_ = dict(prof.take(), peak_gb=round(gpu.max_memory_allocated(dev) / 1e9, 2), pad=pad)
                gpu.reset_peak_memory_stats(dev)
                refine_particles.last_profile.append(dict(it=it + 1, **pr_))
                log(f"[profile] it {it + 1}: " + ", ".join(f"{k} {v}" for k, v in pr_.items()) + " (s)")
        except Exception as e_:                 # noqa: BLE001 - only out of memory is caught; the rest re-raised
            if not _is_oom(e_):
                raise
            if not oom_left():
                log(f"[3d] out of GPU memory at the smallest footprint (pad {pad}, back-projection batches of {bp_n}"
                    + (", particle spectra in host RAM" if getattr(clf, "_packed", None) is not None else "") + ")")
                # the working box, its size in A and the resolution reached (the finest of the models' current
                # estimates): Refine3D runs again at a smaller working box from them (jobs_refine3d._refine3d_fitting)
                fin_ = [float(r_) for r_ in res if r_ is not None and math.isfinite(float(r_))]
                refine_particles.last_smallest_oom = dict(box=int(b), box_a=float(box_a), iteration=it + 1,
                                                          res_a=min(fin_) if fin_ else float("nan"))
                raise
            oom_ = _oom_record(e_, it, n_iter, dev)
            continue
        it += 1
    if prof.on:
        pr_ = dict(prof.take(), peak_gb=round(gpu.max_memory_allocated(dev) / 1e9, 2), pad=pad)
        refine_particles.last_profile.append(dict(it="final", **pr_))
        log("[profile] final reconstruction: " + ", ".join(f"{k} {v}" for k, v in pr_.items()) + " (s)")
    # non-finite half maps: fail before the caller makes a map, FSC or resolution of them (the final map's nan_to_num
    # below would hide them)
    require_finite_halves(vols, "3D refinement", lambda: (
        f"after {len(history)} of {n_iter} iterations; non-finite poses: "
        f"{int((~torch.isfinite(A)).flatten(1).any(1).sum())} orientations, "
        f"{int((~torch.isfinite(t)).flatten(1).any(1).sum())} shifts of {n} particles"))
    # a run that ended in the sphere (a dynamic mask never reached solvent_from_a, or its last iteration read
    # coarser): its older dynamic mask dropped; the curve is the iteration's own corrected one in fsc_sphere
    for m in range(M):
        if sph_raw[m] and fscs[m] is not None and alive[m]:
            if cur_masks[m] is not None:
                # a dynamic mask whose last iteration ran in the sphere after masked ones (the masked one read coarser
                # than solvent_from_a): cur_masks still holds the last masked iteration's mask, made from older halves
                # (up to 8 iterations on the EMPIAR panel). Reset here, after the loop only - inside it that mask
                # feeds the next alignment: the run ends as one that never left the sphere (final map in the sphere,
                # last_mask None), so the jobs report in a mask made from the final map (jobs.report_mask). Kept, it
                # would give resolution_a the sphere's number while mask.mrc / fsc.json used the old mask, and runs ending
                # on a masked iteration the mask's (EMPIAR-10671 C1 at 10-18 A: 11-12.5 vs 16.6-18.7 A by the
                # parity of the last iteration). Halves, poses and res are unchanged.
                log(f"[3d] {f'model {m + 1}: ' if M > 1 else ''}the last iteration ran in the sphere (the masked one "
                    f"before read coarser than {solvent_from_a:g} A): its older dynamic mask is not kept for the final "
                    f"map; the report uses a solvent mask made from the final map")
                cur_masks[m] = None
            # (its curve is already the corrected one in fsc_sphere, measured when the iteration ran: not measured again
            # here, where a later model may have widened the shared fmask - grow_envelope)
            sph_raw[m] = False
    # final maps: average of halves, FSC-weighted
    maps, nomask = [], [None] * M
    for m in range(M):
        if fscs[m] is None or not alive[m]:
            res[m] = float("nan")
        def final_map(d_):
            """Model m's merged map, made on d_ (the GPU; the host after out of memory there)."""
            f_ = None
            if fscs[m] is not None and not wiener:
                fw_ = fscs[m].clone()
                fw_[int(k_band[m]) + 1:] = 0          # the map as before: noise past the iterations' band left out
                f_ = torch.sqrt((2 * fw_ / (1 + fw_)).clamp(0, 1).nan_to_num(0))
            mk_ = hel_ref_mask(m)
            # the halves' mean, FSC-weighted, without its own padded spectrum (merged_real: slab by slab)
            r_ = merged_real(vols[m][0], vols[m][1], f_, d_).to(dev)
            map_ = (r_ * mk_).nan_to_num(0)
            # (last_maps_nomask) the same map before the solvent mask: in the particle sphere (a helix: its cylinder)
            nomask[m] = gpu.host_volume(r_.mul_(mk_ if hel is not None else mask).nan_to_num_(0))
            return map_
        on_host = False
        try:
            maps.append(final_map(dev))
        except Exception as e_:                 # noqa: BLE001 - only out of memory: the merged map on the host
            if not _is_oom(e_) or not gpu.is_gpu(dev):
                raise
            mem_fb.append(dict(_oom_record(e_, n_iter, n_iter, dev), iteration="final map", pad_before=pad,
                               step="final map on the CPU"))
            on_host = True
        if on_host:                             # (out of the except: what the GPU attempt held is released first)
            drop_shells()
            gpu.release_after_oom()
            log(f"[3d] out of GPU memory at pad {pad} ({mem_fb[-1]['allowed']}) merging the half maps: the final map "
                f"made on the CPU")
            maps.append(final_map("cpu"))
    # the reported resolution of the same final curves (maputil.FSC_RULE: RELION's by default); `res` (returned) stays
    # the alignment control's rule, which callers feed back as a next stage's start (res_start, low-pass)
    # (not held at 1.1 x Nyquist: a crossing that close to Nyquist is reported as measured and flagged by the job,
    # `nyquist_note` - holding it there read T20S's 2.71 A corrected crossing as 2.89 A)
    rep = [resolution_from_fsc(fscs[m], box_a) if fscs[m] is not None and res[m] == res[m]
           else res[m] for m in range(M)]
    refine_particles.last_res_reported = rep
    fscs = [f if f is not None else torch.zeros(b // 2 + 1, device=dev) for f in fscs]
    unmasked = [resolution_from_fsc(fsc(vols[m][0], vols[m][1]), box_a) if alive[m] and fscs[m] is not None
                else float("nan") for m in range(M)]
    log(f"[3d] final resolution (FSC 0.143, {'soft sphere mask, corrected' if all(c is None for c in cur_masks) else 'solvent mask, corrected'}) {' / '.join(f'{r:.1f}' if r == r else 'merged' for r in rep)} A"
        f" (unmasked {' / '.join(f'{r:.1f}' if r == r else '-' for r in unmasked)} A), {since(t0):.1f}s")
    if lr_report is not None:
        refine_particles.last_lr_map = lreg.host_resolution(lr_report)
        del lr_report
    refine_particles.last_weights = wpart.cpu()   # read by run(): which particles the final maps used
    refine_particles.last_score = score.cpu()
    refine_particles.last_scale = pscale.cpu()
    if pw_state["base"] is not None:                # (particle_weights) clf's CTF table as it was given
        clf.ctf_p[:, 4] = pw_state["base"]
    if pw_state["last"] is not None:
        refine_particles.last_pweights = dict(b=pw_state["last"]["b"], history=pw_state["history"])
    elif particle_weights:
        why_pw = (f"never applied: the refinement did not reach {particle_weights_from_a:g} A, or no fit succeeded "
                  f"(a quarter of a half set too small, or no room on the GPU)")
        log(f"[3d] particle_weights: {why_pw}")
        refine_particles.last_pweights = dict(applied=False, reason=why_pw)
    if marg and marg_w is not None:                 # the last E-step's scored support, absolute (in the chosen model)
        refine_particles.last_support = dict(A=(marg_D @ A[ar_n, z][:, None]).cpu(),
                                             t=(t[ar_n, z][:, None] + marg_dt).cpu(), w=marg_w.cpu(),
                                             mass=marg_mass.cpu())
    refine_particles.last_half = half.cpu()          # gold-standard half set of every particle (0 / 1)
    refine_particles.last_sigma2 = None if sigma2 is None else sigma2.cpu()   # the last search's noise spectrum
    # (soft_mass) the last E-step's support - what the final back-projection inserted (_SOFT_KEYS)
    refine_particles.last_soft = None if soft_sup is None else {k_: v_.cpu() for k_, v_ in soft_sup.items()}
    if soft_from is not None:       # (soft_final) what it cost against the hard iterations before it
        refine_particles.last_soft_final = dict(
            after_iteration=int(soft_from), iterations=int(it - soft_from), step_deg=round(float(step), 3),
            mass=float(soft_mass), seconds=round(time.time() - soft_t0, 1), hard_seconds=round(soft_t0 - soft_rp0, 1),
            **({"from_last_pass": True} if soft_last_used else {}))
    refine_particles.last_history = history
    refine_particles.last_step_min = step_min_record(sm_rec, [h_["step"] for h_ in history if "step" in h_],
                                                     min(res_meas), diam)
    if sm_rec["auto"] and n_iter > 0:
        log(f"[3d] finest step {refine_particles.last_step_min['why']}")
    refine_particles.last_iters = iters
    refine_particles.last_post = post.cpu()
    # (an iteration redone after running out of memory restores alive: only the classes retired in the end)
    refine_particles.last_retired = [r_ for r_ in retired_ if not alive[r_["cls"] - 1]]
    refine_particles.last_ll = llm_all.cpu() if n_iter > 0 else None   # per model, best pose, last pass
    refine_particles.last_mask = cur_masks[0]
    refine_particles.last_masks = cur_masks      # per model (None: the sphere)
    refine_particles.last_kmax = list(kmax_used)     # per model: last shell inserted into the returned half maps
    refine_particles.last_fsc_guard = fsc_guarded
    refine_particles.last_kband = list(k_band)       # per model: the iterations' band (the final map's weights)
    refine_particles.last_maps_nomask = nomask       # per model: the final map without the solvent mask (host)
    if tl_:                                          # (the last search's poses: inside unless a fallback row kept one out)
        refine_particles.last_search_limits["end_outside"] = int((~tl_.allowed(A[ar_n, z])).sum())
    return torch.stack(maps), A[ar_n, z], t[ar_n, z], z, torch.stack(fscs), res, vols


def classify3d(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, n_models: int, res_a: float,
               sym: str = "C1", n_iter: int = 20, z0: torch.Tensor | None = None, seed: int = 0,
               expand_ops: torch.Tensor | None = None, box: int | None = None, half: torch.Tensor | None = None,
               log=print):
    """3D classification at fixed poses (from a consensus refinement), class3d.classify with the ab initio settings:
    M models seeded from random particle subsets (or the labels z0), soft assignment (posterior over models, no
    class priors), every model low-passed to the same resolution res_a.
    expand_ops: operators R of a (pseudo-)symmetry of the consensus map (S, 3, 3): each particle is also tried at
    A @ R (equally good for the consensus, not for a model that breaks the symmetry) and keeps its best per model.
    half: (n,) gold-standard half of each particle - the split the poses were refined with (default a random one).
    Returns (maps (M, b, b, b), z (n,), posteriors (n, M), per-model half-map resolution, half maps [[h1, h2] per
    model, each with .real()], poses (n, 3, 3))."""
    from .class3d import classify
    dev = clf.dev
    b = box or clf.bmax
    r = classify(clf, idx, A, t, n_models, res_a, half=half, sym=sym, n_iter=n_iter, z0=z0, seed=seed, init="random",
                 reg_t=None, soft=True, priors=False, ll_scale=0.5, relax_ops=expand_ops, final_box=b, log=log)
    classify3d.last_history = r.history          # per iteration: class sizes, half-map resolution (class3d.classify)
    zero = torch.zeros((b, b, b))
    maps = torch.stack([(m if m is not None else zero) for m in r.maps]).to(dev)
    halves = [[_RealMap(h[0] if h else zero, dev), _RealMap(h[1] if h else zero, dev)] for h in r.halves]
    return maps, r.z.to(dev), r.post.to(dev), r.res, halves, r.A.to(dev)


class _RealMap:
    """A half map where code expects a half Volume (only .real() is used)."""

    def __init__(self, v: torch.Tensor, dev):
        self.v, self.dev = v, dev

    def real(self) -> torch.Tensor:
        return self.v.to(self.dev)

    def free_acc(self):
        pass


def _class_poses(A: torch.Tensor, kp: torch.Tensor, psi: torch.Tensor, K: int) -> torch.Tensor:
    """Orientation of each 2D class from its particles' 3D orientations: undo each particle's in-plane angle
    (particle = rot_psi(class)) and take the member whose class pose agrees best with the others (a medoid)."""
    Ac = rotz(-psi.float()).to(A.device) @ A                  # class-frame orientation implied by each particle
    out = torch.eye(3, device=A.device).repeat(K, 1, 1)
    for k in range(K):
        m = torch.nonzero(kp.to(A.device) == k).squeeze(1)
        if not len(m):
            continue
        c = Ac[m[torch.randperm(len(m), generator=torch.Generator().manual_seed(k))[:200]]]   # (seeded: repeatable)
        tr = (c[:, None].transpose(-1, -2) @ c[None]).diagonal(dim1=-2, dim2=-1).sum(-1)   # cos-like agreement
        out[k] = c[int(tr.sum(1).argmax())]
    return out


def particle_poses(cls_A: torch.Tensor, labels: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    """Particle orientation from its class orientation and 2D in-plane angle: particle = rot_psi(class)."""
    return rotz(psi.float()).to(cls_A.device) @ cls_A[labels.to(cls_A.device)]


# --------------------------------------------------------------------------- driver + report
LOW_BOX_FROM_A = 8.0    # abinitio.run's particle stage aligns its first iterations on a box with Nyquist ~5 A only when it
                        # starts at this resolution or coarser (InitialModel band "high" starts at ~4.2 A: the full box)


@dataclass
class AbinitioParams:
    sym: str = "C1"                 # point group imposed from the start (Cn, Dn)
    n_starts: int = 8               # random starts of the class stage; the best-agreeing one is kept
    class_res_start: float = 40.0   # class stage: resolution schedule (A) ...
    class_res_end: float = 15.0
    class_iter: int = 30            # ... over this many iterations
    n_iter: int = 12                # particle stage: local-refinement iterations
    res_start: float = 15.0         # particle stage: starting alignment resolution (A); then from the half-map FSC
    n_local: int = 1                # local search half-width (grid of (2n+1)^2 tilts x (2n+1) in-plane angles)
    global_iters: int = 3           # global orientation search of every particle in the first n iterations (0 = off)
    global_res: float = 12.0        # ... at the current resolution, but not finer than this (A)
    sgd_iter: int = 30              # particle projection matching rounds after the class stage (0 = off: refine the class model)
    sgd_batch: int = 2000           # ... particles per round (at most a quarter of the particles, at least 500)
    sgd_res: float = 12.0           # ... final resolution (A) of the projection-matching stage (it starts at 30 A)
    sgd_topk: int = 8               # ... soft poses: each particle at its best k orientations, posterior-weighted
                                    # (noise from the batch's power spectrum). Hard (1) locks in a wrong start: one of our data sets
                                    # C3 within 10 deg of cryoSPARC 76 -> 89%, map vs reference FSC 0.5 11.1 -> 9.0 A
                                    # (3 seeds); another of our C3 sets equal; +5 s
    sgd_positive: float = 0.5       # ... share of its first rounds whose batch map is clamped to >= 0. The particle start's
                                    # projection matching uses 0.1 (sgd3d.RandomStart.positive: the clamp pulls a right start to a round
                                    # blob on noisy data); the class route's stays 0.5 until it is measured there too
    sgd_candidates: int = 1         # with particle projection matching on: > 1 gives that many best class-stage starts the short particle
                                    # refinement of check_starts before the projection matching, the one the particles fit best goes
                                    # on (1, as before: only the best class agreement survives the class stage, though
                                    # the class averages can prefer a wrong map). Not yet measured
    relax_from: str = ""            # C1 run of a pseudo-symmetric particle: solve with this symmetry (the user's choice,
                                    # e.g. "C3"), then refine in C1 from it. One of our data sets (C3) C1 vs cryoSPARC poses: 89-90%
                                    # within 10 deg, map vs reference 8.9-9.3 A; direct C1 47-72%, 21-25 A
    relax_iters: int = 4            # ... the first n C1 iterations search every symmetry-related copy of each pose
                                    # (the halves joined in one frame after each). Synthetic pseudo-C3 (the test): 0.75-0.93
                                    # of poses right after 3 (a half 63-96 % in its copy), 0.97-0.99 after 4 (the default;
                                    # not yet measured on real data). Up to as many more while a half set still changes
                                    # copies (refine_particles relax_more): on the CPU after 4 a half stood at 65-78 %
                                    # in its copy in 3 of 5 runs (consistency 0.81-0.88), the numerical path deciding;
                                    # with relax_more 0.99 on two CPUs and the GPU
    check_starts: int = 3           # without projection matching: the best n class-stage starts each get a short particle refinement; the one
                                    # the particles fit best is kept (1 = trust the class agreement)
    drop_frac: float = 0.1          # worst-fitting fraction of particles left out of the reconstruction (0 = keep all)
    rebalance: float = 0.0          # > 0: cap crowded viewing directions at this x the median direction (preferred orientation)
    solvent_mask: str = "auto"      # particle refinement: dynamic solvent mask once better than 15 A ("auto", as Refine3D),
                                    # or the particle sphere only ("sphere")
    n_models: int = 1               # 3D classes: >1 adds a 3D classification of the particles at the consensus poses
    max_box: int = 0                # largest 3D map (px) - less GPU memory, faster; 0: the 2D run's working box
    seed_rounds: int = 2            # seeds "independent": rounds of (projection matching per map on its particles, every particle
                                    # searched against every map). Simulated mixtures (box 64, 4000 particles, noise 3),
                                    # particles sorted right, seeds 0 / 1 / 2: 2 structures consensus 55 / 52 / 55 %,
                                    # independent 94 / 56 / 59 % (1 round: 81 % at seed 0); 3 structures consensus
                                    # 46 / 75 / 60 %, independent 72 / 58 / 61 % (3 rounds: 60 % at seed 0). Large
                                    # spread from the class stage's split of the classes: best-of-n attempts would help
    seeds: str = "consensus"        # ... n_models > 1: "consensus" (one map, then classified at its poses) or
                                    # "independent" (every model from its own share of the 2D classes, then the
                                    # particles refined against all of them: heterogeneous data)
    class3d_res: float = 10.0       # ... with every class filtered to this resolution (A) (or the consensus one if worse)
    class3d_iter: int = 20          # ... for at most this many iterations
    seed: int = 0


def write_star_poses(path: str, src, idx: np.ndarray, A: torch.Tensor, t: torch.Tensor, model=None):
    """RELION particle .star of particles idx (rows of src.parts) with their 3D poses: rlnAngleRot/Tilt/Psi from the
    orientation matrices (RELION convention, checked against Refine3D: image = A @ volume), rlnOrigin = -t (A)."""
    from .star import write_star
    rot, tilt, psi = matrix_to_euler(A.cpu())
    df = src.parts.iloc[np.asarray(idx)].reset_index(drop=True)
    df["rlnAngleRot"], df["rlnAngleTilt"], df["rlnAnglePsi"] = rot.numpy(), tilt.numpy(), psi.numpy()
    tt = t.cpu().numpy()
    df["rlnOriginXAngst"], df["rlnOriginYAngst"] = -tt[:, 0], -tt[:, 1]
    if model is not None:
        df["rlnClassNumber"] = np.asarray(model).astype(int) + 1
    blocks = {k: v for k, v in src.blocks.items() if k != "particles"}
    blocks["particles"] = df
    write_star(path, blocks)


MIN_START_CLASSES = 3   # the class stage (classes_to_volume: the class averages matched as projections of a map grown
                        # from random orientations) refuses fewer populated 2D classes: one or two views do not
                        # determine a 3D map. jobs.check_start_classes refuses such an InitialModel when it is made, as
                        # soon as its classes are known, not only when it runs


def run(clf, result, outdir: str, prm: AbinitioParams | None = None, classes=None, log=print, src=None,
        start: dict | None = None, half_of=None, particle_check=None) -> dict:
    """Ab initio from a Session result: its class averages (all populated classes, or the boolean mask `classes`)
    and the particles in those classes. Writes maps, figures, poses and summary.json to outdir.
    start (sgd3d.run_particles: particles without a 2D run; result is then a stand-in): the maps and poses to refine
    instead of the class stage and its projection matching - vols, A (n, 3, 3) or (n, M, 3, 3), t (n, 2) or (n, M, 2), z (several
    models), Ak (stand-in class poses), seconds (time so far), views(A, t, sel) (the images of the reprojection figure).
    half_of(idx) -> the gold-standard half (0 / 1) of the particles at global indices idx, or None (each refinement's
    seeded random split): filament segments split by filament (jobs.filament_halves), so overlapping segments of one
    filament never feed both half maps. particle_check (an sgd3d.RandomStart): a map from a random start and the
    particles alone is made too, and the particles decide between it and the class route's map (judge_starts; summary
    "start_check")."""
    import json
    import os
    prm = prm or AbinitioParams()
    from .jobs_initial import seeds_refusal
    seeds_refusal(prm.seeds)                        # (seeds joint: refused, never run as another route)
    os.makedirs(outdir, exist_ok=True)
    dev = clf.dev
    box_a, diam = clf.box_a, clf.p.diameter_a
    M = max(1, int(prm.n_models))
    b = working_box(clf, n_acc=max(2, 2 * M), n_ft=max(2, M), log=log, max_box=prm.max_box,
                    hint=", or set Largest map size (max_box) to make the maps at a smaller box")
    pops = torch.as_tensor(np.asarray(result.pops), device=dev, dtype=torch.float32)
    keep = pops > 0
    if classes is not None:
        keep &= torch.as_tensor(np.asarray(classes), dtype=torch.bool, device=dev)
    if int(keep.sum()) < MIN_START_CLASSES:
        raise ValueError(f"ab initio from 2D classes needs at least {MIN_START_CLASSES} classes with particles (the first "
                         f"map is built from their different views); {int(keep.sum())} given: choose at least "
                         f"{MIN_START_CLASSES} classes showing different views, or start from the particles")
    cls_ft = torch.fft.rfft2(torch.as_tensor(np.asarray(result.images), device=dev, dtype=torch.float32), norm="forward")
    log(f"[3d] ab initio from {'the projection-matching map' if start else str(int(keep.sum())) + ' classes'} ({prm.sym}), working box "
        f"{b} ({box_a / b:.2f} A/px)")
    M = max(1, int(prm.n_models))
    kmap = torch.full((len(pops),), -1, dtype=torch.long)
    kmap[keep.cpu()] = torch.arange(int(keep.sum()))
    lab = torch.as_tensor(np.asarray(result.labels)).long()
    ok = (lab >= 0) & (kmap[lab.clamp_min(0)] >= 0)
    idx = torch.as_tensor(np.asarray(result.idx))[ok]
    kp = kmap[lab[ok]]
    psi_p, off_p = torch.as_tensor(np.asarray(result.psi))[ok], torch.as_tensor(np.asarray(result.offsets))[ok]
    timing = dict(classes=0.0, sgd=start["seconds"] if start else 0.0, particles=0.0)
    judged = {}

    def class_score(vol, apix_v):
        """mapcheck's angular cc of the used 2D classes against a map (judge_starts' tie-break)."""
        from . import mapcheck
        ims = np.asarray(result.images)
        return mapcheck.explain_classes(vol.cpu().numpy() if torch.is_tensor(vol) else vol, apix_v, ims,
                                        box_a / ims.shape[-1], pops.cpu().numpy(), keep.cpu().numpy(),
                                        dev=dev)["kept_cc_nonradial"]

    def hf(i):
        """The given split of these particles (None: refine_particles' own)."""
        h = None if half_of is None else half_of(i)
        return None if h is None else torch.as_tensor(np.asarray(h), dtype=torch.long).cpu()
    hf(idx)                                     # (first: the split is made on every particle of this run)

    def consensus(sym: str, quiet: bool = False, sel: torch.Tensor | None = None):
        """Class stage -> (candidate starts judged by the particles) -> particle projection matching -> local refinement.
        sel: run on these particles only (indices into idx)."""
        lg = (lambda *a: None) if quiet else log
        idx_, kp_, psi_, off_ = (idx, kp, psi_p, off_p) if sel is None else (idx[sel], kp[sel], psi_p[sel], off_p[sel])
        t0 = time.perf_counter()
        if start is not None:
            vols0, Ak, cc, starts = start["vols"], start["Ak"], torch.zeros(0), []
        else:
            vols0, Ak, cc, _, starts = classes_to_volume(cls_ft[keep], pops[keep], box_a, diam, sym=sym,
                                                         n_starts=prm.n_starts, res_start=prm.class_res_start,
                                                         res_end=prm.class_res_end, n_iter=prm.class_iter, seed=prm.seed,
                                                         n_models=1, log=lg,
                                                         keep_top=max(1, prm.sgd_candidates) if prm.sgd_iter > 0
                                                         else max(1, prm.check_starts))
        gpu.synchronize()
        timing["classes"] += time.perf_counter() - t0
        vols_cls = vols0
        if start is not None and start.get("halves") is not None:
            vols0 = [tuple(start["halves"])]     # the start's gold-standard halves: each half set goes on from its own map
        if clf._n_loaded < clf.N:   # the class stage needs no particles; it ran while they were still streaming in
            log(f"[3d] waiting for particles to finish loading ({clf._n_loaded}/{clf.N})")
        clf._wait_loaded(clf.N)
        clf.ensure_polarity()       # the 2D result may have been restored from disk, with no 2D run in this session
        t0 = time.perf_counter()
        if len(starts) > 1:
            # the class averages can prefer a wrong model (few views, pseudo-symmetry): let the particles decide.
            # Short refinement (global search + 2 local iterations) of each candidate on up to 5000 particles.
            g = torch.Generator().manual_seed(prm.seed)
            sub = torch.randperm(len(idx_), generator=g)[:5000]
            outs = []
            for c_i, (c_score, c_vols, c_Ak) in enumerate(starts):
                o = refine_particles(clf, idx_[sub], particle_poses(c_Ak[0], kp_[sub], psi_[sub]), off_[sub], c_vols,
                                     sym=sym, n_iter=3, res_start=prm.res_start, n_local=prm.n_local, box=b,
                                     half=hf(idx_[sub]),
                                     global_res=max(prm.global_res, 15.0), global_at=(1,), log=lambda *a: None)
                outs.append((o[1], o[2], o[6][0], o[5][0]))
            # judged like the symmetry relaxation: each particle against the half map it was not in, all
            # candidates over the same band (a candidate's own fit is higher the blurrier it is)
            r_cmp = max(12.0, max(o[3] for o in outs))
            fits = [float(cross_fit(clf, idx_[sub], o[0], o[1], o[2], r_cmp, b, seed=prm.seed,
                                    half=hf(idx_[sub])).mean()) for o in outs]
            for c_i, (c_score, _, _) in enumerate(starts):
                lg(f"[3d] candidate start {c_i + 1}: class agreement {c_score:.3f}, cross-validated fit at "
                   f"{r_cmp:.1f} A {fits[c_i]:.4f} ({outs[c_i][3]:.1f} A)")
            del outs
            pick = int(np.argmax(fits))
            vols0, Ak = starts[pick][1], starts[pick][2]
            if pick:
                lg(f"[3d] particles prefer candidate {pick + 1} over the best class agreement")
        A0 = particle_poses(Ak[0], kp_, psi_) if start is None else start["A"]
        Ak = Ak[0]
        if prm.sgd_iter > 0 and start is None:
            # the class averages constrain the structure only weakly (a wrong model can match a few dozen
            # projections); stochastic global matching of the particles themselves settles it
            Vs, A0 = particle_sgd(clf, idx_, off_, vols0[0], sym=sym, n_iter=prm.sgd_iter, res_end=prm.sgd_res,
                                  batch=min(prm.sgd_batch, max(500, len(idx_) // 4)), seed=prm.seed,
                                  topk=prm.sgd_topk, positive=prm.sgd_positive, log=lg)
            vols0 = [Vs]
            Ak = _class_poses(A0, kp_, psi_, len(Ak))      # class orientations follow the particles (figures)
        if particle_check is not None and start is None and sel is None:
            vols0, A0, off_, rec = judge_starts(clf, idx_, vols0, A0, off_, sym, particle_check, prm, b, hf,
                                                seed=prm.seed, class_score=class_score, log=lg)
            judged.update(rec)
            if rec.get("chosen") == "particles":
                Ak = _class_poses(A0, kp_, psi_, len(Ak))
        gpu.synchronize()
        timing["sgd"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        common = dict(sym=sym, n_local=prm.n_local, drop_frac=prm.drop_frac, rebalance=prm.rebalance, log=lg,
                      solvent_mask=None if prm.solvent_mask == "sphere" else prm.solvent_mask)
        n_fine = min(prm.n_iter, 4)
        b_lo = min(b, int(math.ceil(2 * box_a / 5.0 / 2)) * 2)          # Nyquist ~5 A: enough below ~8 A
        if prm.n_iter > n_fine and b_lo < b - 8 and prm.res_start >= LOW_BOX_FROM_A:
            # early iterations align at 8-15 A: run them on a smaller box (projection and reconstruction cost
            # ~ box^2 per particle), then the last iterations at the full box
            lo = refine_particles(clf, idx_, A0, off_, vols0, n_iter=prm.n_iter - n_fine, res_start=prm.res_start,
                                  box=b_lo, global_res=prm.global_res, half=hf(idx_),
                                  global_at=tuple(range(1, prm.global_iters + 1)), **common)
            # each half set goes on from its own (unfiltered) half map, in the same split: a start from the merged
            # map would share the halves' signal to res_start, and InitialModel's halves feed half_maps_start
            h_lo = tuple(v.real() for v in lo[6][0])
            half_lo = refine_particles.last_half
            for v in lo[6][0]:
                v.free_acc()
            out = refine_particles(clf, idx_, lo[1], lo[2], [h_lo], n_iter=n_fine, half=half_lo,
                                   res_start=max(lo[5][0], 2.2 * box_a / b), box=b, **common)
        else:
            out = refine_particles(clf, idx_, A0, off_, vols0, n_iter=prm.n_iter, res_start=prm.res_start, box=b,
                                   global_res=prm.global_res, global_at=tuple(range(1, prm.global_iters + 1)),
                                   half=hf(idx_), **common)
        gpu.synchronize()
        timing["particles"] += time.perf_counter() - t0
        return vols_cls, Ak, cc, out

    def independent_models(sym: str):
        """n_models > 1, seeds "independent": every model is built by the class stage from its own share of the 2D
        classes (a random balanced split, its own random orientations; the start whose models explain the classes
        best kept) - not one consensus map split afterwards, which starts every class from the same structure. Then
        the particles refine against all models, each weighted by its posterior over them (soft)."""
        t0 = time.perf_counter()
        if start is not None:
            vols0, Ak_m, cc_, zk_ = start["vols"], start["Ak"], torch.zeros(0), torch.zeros(int(keep.sum()), dtype=torch.long)
        else:
            vols0, Ak_m, cc_, zk_, _ = classes_to_volume(cls_ft[keep], pops[keep], box_a, diam, sym=sym,
                                                         n_starts=prm.n_starts, res_start=prm.class_res_start,
                                                         res_end=prm.class_res_end, n_iter=prm.class_iter, seed=prm.seed,
                                                         n_models=M, keep_top=1, log=log)
        gpu.synchronize()
        timing["classes"] += time.perf_counter() - t0
        clf._wait_loaded(clf.N)
        clf.ensure_polarity()
        t0 = time.perf_counter()
        A0 = torch.stack([particle_poses(Ak_m[m], kp, psi_p) for m in range(M)], 1) if start is None else start["A"]  # (n, M, 3, 3)
        z0 = zk_.to(kp.device)[kp] if start is None else start["z"]
        log(f"[3d] {M} independent starting maps from {int(keep.sum())} classes: particles per map "
            f"{torch.bincount(z0, minlength=M).tolist()}")
        # each map refined by particle projection matching on its own particles (first those of its classes), then every particle
        # searched against every map and moved to the one it fits best; twice, so the maps and the split improve
        # together (the class stage alone left the maps at ~25 A and the refinement never got going: 2 different
        # structures 72 % sorted right, 3 of them 43 %)
        Vm = list(vols0)
        g_res = max(prm.global_res, prm.sgd_res)
        step = global_step(g_res, diam)
        zero = torch.zeros(len(idx), dtype=torch.long)
        for rnd in range(prm.seed_rounds if start is None else 0):
            t0 = time.perf_counter()
            for m in range(M):
                sel = torch.nonzero(z0 == m).squeeze(1)
                if prm.sgd_iter > 0 and len(sel) >= 200:
                    Vm[m], _ = particle_sgd(clf, idx[sel], off_p[sel], Vm[m], sym=sym,
                                            n_iter=prm.sgd_iter if rnd == 0 else max(4, prm.sgd_iter // 2),
                                            res_end=prm.sgd_res, batch=min(prm.sgd_batch, max(500, len(sel) // 4)),
                                            seed=prm.seed + 7 * rnd + m, topk=prm.sgd_topk, positive=prm.sgd_positive, log=log)
            timing["sgd"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            lls = []
            for m in range(M):
                Ag, llg, _ = global_search(clf, idx, A0[:, m], off_p, [Vm[m], Vm[m]], zero, g_res, step, box=Vm[m].b,
                                           log=lambda *a: None)
                A0[:, m] = Ag.to(A0.device)
                lls.append(llg.to(A0.device))
            z_new = torch.stack(lls, 1).argmax(1).to(z0.device)
            moved = float((z_new != z0).float().mean())
            z0 = z_new
            timing["particles"] += time.perf_counter() - t0
            log(f"[3d] round {rnd + 1}: every particle against every map: per map {torch.bincount(z0, minlength=M).tolist()}, "
                f"{moved * 100:.0f}% changed map")
        t0 = time.perf_counter()
        out = refine_particles(clf, idx, A0, off_p if start is None else start["t"], Vm, z=z0, sym=sym,
                               n_iter=prm.n_iter, res_start=prm.res_start, half=hf(idx),
                               n_local=prm.n_local, box=b, soft=True, drop_frac=prm.drop_frac, rebalance=prm.rebalance,
                               solvent_mask=None if prm.solvent_mask == "sphere" else prm.solvent_mask, log=log)
        gpu.synchronize()
        timing["particles"] += time.perf_counter() - t0
        return vols0, _class_poses(out[1], kp, psi_p, int(keep.sum())), cc_, zk_, out

    relaxed_from = prm.relax_from.upper() if prm.relax_from and prm.sym.upper() == "C1" else None
    if relaxed_from == "C1":
        relaxed_from = None
    independent = M > 1 and prm.seeds == "independent" and not relaxed_from
    zk_ind = None
    if independent:
        vols_cls, Ak, cc, zk_ind, (maps, A, t, z, fs, res, vols) = independent_models(prm.sym)
    else:
        vols_cls, Ak, cc, (maps, A, t, z, fs, res, vols) = consensus(relaxed_from or prm.sym)
    if relaxed_from:
        # pseudo-symmetric particle (the user's choice): C1 matching has several near-equivalent wrong answers.
        # Solved with the symmetry imposed (well constrained), then refined without it; the first relax_iters
        # iterations search every symmetry-related copy of each pose, so a feature that breaks the symmetry appears.
        log(f"[3d] {relaxed_from} map: {res[0]:.2f} A; refining in C1 (symmetry relaxation)")
        for v in vols[0]:
            v.free_acc()
        Vg = Volume(b, dev)
        Vg.set_real(maps[0])
        lowpass(Vg, max(res[0], 8.0), box_a)
        t0 = time.perf_counter()
        maps, A, t, z, fs, res, vols = refine_particles(
            clf, idx, A, t, Vg, sym="C1", n_iter=prm.n_iter, res_start=max(res[0], 8.0), n_local=prm.n_local, box=b,
            half=hf(idx),
            drop_frac=prm.drop_frac, rebalance=prm.rebalance, relax_ops=symmetry_ops(relaxed_from),
            relax_iters=prm.relax_iters, relax_more=prm.relax_iters,
            solvent_mask=None if prm.solvent_mask == "sphere" else prm.solvent_mask, log=log)
        gpu.synchronize()
        timing["particles"] += time.perf_counter() - t0
        Ak = _class_poses(A, kp, psi_p, len(Ak))
    used = refine_particles.last_weights > 0
    nomask = refine_particles.last_maps_nomask       # the maps before the solvent mask (map_nomask.mrc)
    consensus_map = maps[0]
    # (consensus.mrc of several models: the consensus before its solvent mask, kept before classify3d replaces maps)
    consensus_nomask = consensus_map if nomask is None or nomask[0] is None else nomask[0].to(consensus_map.device)
    cov = view_coverage(A, relaxed_from or prm.sym)
    cov["warning"] = (cov["occupied"] < 0.3 or cov["top10_share"] > 0.6)
    log(f"[3d] views: {cov['occupied'] * 100:.0f}% of directions occupied, busiest 10% hold "
        f"{cov['top10_share'] * 100:.0f}% of particles" + (" -- WARNING: narrow range of views, the map is smeared "
        "along the missing directions; include classes with other views if there are any" if cov["warning"] else ""))
    unmasked_res = resolution_from_fsc(fsc(vols[0][0], vols[0][1]), box_a)   # comparable to RELION's "without masking"
    rep = list(getattr(refine_particles, "last_res_reported", None) or res)  # the reported rule's (res: alignment's)
    rep = rep if len(rep) == len(res) else list(res)
    zk = zk_ind.to(dev) if zk_ind is not None else torch.zeros(len(Ak), dtype=torch.long, device=dev)
    t0 = time.perf_counter()
    consensus = None
    if M > 1 and not independent:   # the consensus's own numbers, before its halves make way for the classes'
        dm0 = getattr(refine_particles, "last_masks", None)
        cmask0 = dm0[0] if dm0 is not None and dm0[0] is not None else solvent_mask(consensus_map, box_a / b)
        r_sol0 = resolution_from_fsc(corrected_masked_fsc(vols[0][0].real(), vols[0][1].real(), cmask0), box_a)
        # no dynamic mask at the end (mask "sphere", never below solvent_from_a, or a last iteration in the sphere):
        # the headline is the solvent-mask number, as for one model
        consensus = dict(resolution_a=round(rep[0] if dm0 is not None and dm0[0] is not None else r_sol0, 2),
                         resolution_unmasked_a=round(unmasked_res, 2),
                         resolution_solvent_mask_a=round(r_sol0, 2), particles_used=int(used.sum()))
    if M > 1 and not independent:   # heterogeneity: 3D classification at the consensus poses, all classes alike
        # a (pseudo-)symmetric particle sits in one of its symmetry-related poses at random, so a difference that
        # breaks the symmetry lands in a different place per particle: classify over the group's poses (the
        # relaxed consensus is in the symmetry frame, so the group's standard operators apply)
        xops = symmetry_ops(relaxed_from).to(dev) if relaxed_from else None
        if relaxed_from:
            log(f"[3d] 3D classification relaxed over the {len(xops)} {relaxed_from}-related poses")
        cres = max(res[0], prm.class3d_res)
        half_c = getattr(refine_particles, "last_half", None)   # the consensus's split, kept by the classes
        half_c = half_c if half_c is not None and len(half_c) == len(idx) else None
        for v in vols[0]:
            v.free_acc()
        maps, z, post, res, vols, A = classify3d(clf, idx, A, t, M, cres, sym=prm.sym, n_iter=prm.class3d_iter,
                                                 seed=prm.seed, expand_ops=xops, box=b, half=half_c, log=log)
        nomask = None                                         # (classify3d's maps: in the particle sphere)
        rep = list(res)                                       # (class3d's final resolutions are the reported rule's)
        cmask = fsc_sphere(b, diam, box_a / b, dev)          # corrected, wider than the particle
        fs = torch.stack([corrected_masked_fsc(vols[m][0].real(), vols[m][1].real(), cmask) for m in range(M)])
        vols_cls = vols_cls * M
    gpu.synchronize()
    timing["particles"] += time.perf_counter() - t0
    t1, t2 = timing["classes"], timing["sgd"] + timing["particles"]
    apix = box_a / b
    pops_m = torch.bincount(z, minlength=M).tolist()
    order = sorted(range(M), key=lambda m: -pops_m[m])        # model 1 = most particles
    solvent, res_solv, fsc_solv = [], {}, {}
    for r, m in enumerate(order):
        sfx = "" if M == 1 else f"_{r + 1}"
        dm = getattr(refine_particles, "last_masks", None)
        smask = dm[m] if dm is not None and len(dm) == M and dm[m] is not None else solvent_mask(maps[m], apix)
        solvent.append(smask)
        if M > 1 and pops_m[m]:           # each class's corrected solvent-masked FSC (the table of the classes)
            fsc_solv[m] = corrected_masked_fsc(vols[m][0].real(), vols[m][1].real(), smask).cpu().numpy()
            res_solv[m] = resolution_from_fsc(torch.as_tensor(fsc_solv[m]), box_a)
        nm_ = maps[m] if nomask is None or nomask[m] is None else nomask[m].to(maps[m].device)
        _save_mrc(os.path.join(outdir, f"map{sfx}.mrc"), nm_ * smask, apix)          # automatic solvent mask
        _save_mrc(os.path.join(outdir, f"map_nomask{sfx}.mrc"), nm_, apix)
        _save_mrc(os.path.join(outdir, f"mask{sfx}.mrc"), smask, apix)
        for h in (0, 1):
            _save_mrc(os.path.join(outdir, f"half{h + 1}_unfil{sfx}.mrc"), vols[m][h].real().nan_to_num(0), apix)
        vc = vols_cls[min(m, len(vols_cls) - 1)]
        _save_mrc(os.path.join(outdir, f"from_classes{sfx}.mrc"), vc.real(), box_a / vc.b)
    if M > 1:   # map.mrc / from_classes.mrc = the largest model, so single-model consumers keep working
        import shutil
        shutil.copy(os.path.join(outdir, "map_1.mrc"), os.path.join(outdir, "map.mrc"))
        shutil.copy(os.path.join(outdir, "from_classes_1.mrc"), os.path.join(outdir, "from_classes.mrc"))
    rank = torch.empty(M, dtype=torch.long)
    rank[torch.tensor(order)] = torch.arange(M)
    rot, tilt, psi = matrix_to_euler(A.cpu())
    np.savez(os.path.join(outdir, "poses.npz"), idx=idx.numpy(), rot=rot.numpy(), tilt=tilt.numpy(), psi=psi.numpy(),
             shift_a=t.cpu().numpy(), model=rank[z.cpu()].numpy(), used=used.numpy(),
             fit=refine_particles.last_score.numpy())
    fsc_unmasked = fsc(vols[order[0]][0], vols[order[0]][1])
    dm_ = getattr(refine_particles, "last_masks", None)
    no_dyn_mask = dm_ is not None and len(dm_) == M and dm_[order[0]] is None   # the headline's model ended unmasked
    fsc_solvent = corrected_masked_fsc(vols[order[0]][0].real(), vols[order[0]][1].real(), solvent[0])
    tag = f"{len(idx):,} particles · {prm.sym}" + (f" (relaxed from {relaxed_from})" if relaxed_from else "")
    if M > 1:   # per class: solvent mask, corrected (an empty class: the sphere)
        curves = [(f"3D class {r + 1}", fsc_solv[m] if m in fsc_solv else fs[m].cpu().numpy())
                  for r, m in enumerate(order)]
    else:
        # (fs: the refinement's own FSC - the corrected solvent-masked one when it used a solvent mask)
        curves = [("refinement's mask" if prm.solvent_mask == "auto" else "soft sphere mask", fs[0].cpu().numpy()),
                  ("no mask", fsc_unmasked.cpu().numpy()), ("solvent mask", fsc_solvent.cpu().numpy())]
    if src is not None and getattr(src, "parts", None) is not None:
        u = used.numpy()
        mdl = rank[z.cpu()].numpy()
        write_star_poses(os.path.join(outdir, "particles.star"), src, idx.numpy()[u], A[torch.as_tensor(u, device=A.device)],
                         t[torch.as_tensor(u, device=t.device)], mdl[u] if M > 1 else None)
        if (~u).any():
            write_star_poses(os.path.join(outdir, "particles_dropped.star"), src, idx.numpy()[~u],
                             A[torch.as_tensor(~u, device=A.device)], t[torch.as_tensor(~u, device=t.device)])
        log(f"[3d] particles.star: {int(u.sum())} particles with 3D poses (RELION convention, this map's frame)")
    from . import diagnostics
    vstats = diagnostics.angular_stats(A, relaxed_from or prm.sym)
    diagnostics.write_views(os.path.join(outdir, "views.json"), rot.numpy(), tilt.numpy(), vstats)
    radius = diagnostics.particle_radius(solvent[0], apix, box_a)       # angular distribution for ChimeraX
    diagnostics.write_angdist_bild(os.path.join(outdir, "angdist.bild"), rot.numpy(), tilt.numpy(), box_a, radius)
    if M > 1:
        mdl_all = rank[z.cpu()].numpy()
        for r_ in range(M):
            sel = mdl_all == r_
            diagnostics.write_angdist_bild(os.path.join(outdir, f"angdist_{r_ + 1}.bild"), rot.numpy()[sel],
                                           tilt.numpy()[sel], box_a, radius)
    fsc_data = dict(corrected=fsc_solvent.cpu().numpy(), unmasked=fsc_unmasked.cpu().numpy(),
                    sphere_masked=fs[order[0]].cpu().numpy())
    for r_, m in enumerate(order if M > 1 else []):
        fsc_data[f"class{r_ + 1}_sphere_masked"] = fs[m].cpu().numpy()
        if m in fsc_solv:
            fsc_data[f"class{r_ + 1}"] = fsc_solv[m]
    diagnostics.write_fsc(os.path.join(outdir, "fsc"), fsc_data, box_a,
                          resolution_a=round(resolution_from_fsc(fsc_solvent, box_a), 3), title=tag)
    if start is not None:       # no class averages: rough averages of the particles by viewing direction, largest model
        imgs_, pops_, Ak = start["views"](A, t, (z == order[0]).cpu())
        result, keep = SimpleNamespace(images=imgs_, pops=pops_), torch.ones(len(pops_), dtype=torch.bool)
    reproj_cc = _figures(outdir, clf, result, keep, Ak, [maps[m] for m in order], curves, rot, tilt, box_a, b, tag,
                         vstats, particle_views=start is not None)
    if consensus is not None:   # the consensus before the classification: unmasked (consensus.mrc), masked, its mask
        _save_mrc(os.path.join(outdir, "consensus.mrc"), consensus_nomask, apix)
        _save_mrc(os.path.join(outdir, "consensus_map.mrc"), consensus_nomask * cmask0, apix)
        _save_mrc(os.path.join(outdir, "consensus_mask.mrc"), cmask0, apix)
    from dataclasses import asdict
    summary = dict(params=asdict(prm), particles=int(len(idx)), classes=0 if start else int(keep.sum()),
                   seconds_classes=round(t1, 1), start="particles" if start else "classes",
                   seconds_particles=round(t2, 1), apix=round(apix, 3), box=b,
                   # no solvent mask during the refinement: the corrected solvent-mask number is the headline
                   # (also a dynamic mask whose run ended without one: its last_masks entry None)
                   resolution_a=round(resolution_from_fsc(fsc_solvent, box_a) if (M == 1 and prm.solvent_mask == "sphere")
                                      or no_dyn_mask else rep[order[0]], 2),
                   resolution_unmasked_a=round(unmasked_res if M == 1 else resolution_from_fsc(fsc_unmasked, box_a), 2),
                   fsc_mask="soft sphere of the particle diameter",
                   resolution_solvent_mask_a=round(resolution_from_fsc(fsc_solvent, box_a), 2),
                   particles_used=int(used.sum()), particles_dropped=int((~used).sum()),
                   relaxed_from=relaxed_from, seconds_sgd=round(timing["sgd"], 1), view_coverage=cov,
                   scf=vstats["scf"], warnings=vstats["warnings"],
                   fsc=[round(float(x), 4) for x in fs[order[0]].cpu()], box_a=round(box_a, 2),
                   fsc_unmasked=[round(float(x), 4) for x in fsc_unmasked.cpu()],
                   fsc_solvent=[round(float(x), 4) for x in fsc_solvent.cpu()],
                   reprojection_cc=[round(x, 3) for x in reproj_cc], seconds_total=round(t1 + t2, 1),
                   class_agreement=[round(float(x), 3) for x in cc], **({"start_check": judged} if judged else {}),
                   **((start or {}).get("record") or {}),
                   models=[dict(model=r + 1, particles=pops_m[m], classes=int((zk == m).sum()),
                                resolution_a=round(rep[m], 2) if rep[m] == rep[m] else None,
                                **({"resolution_solvent_mask_a": round(res_solv[m], 2) if m in res_solv else None}
                                   if M > 1 else {}))
                           for r, m in enumerate(order)])
    if M > 1 and not independent:   # model 1 = most particles: the classification's history in that numbering
        summary["consensus"] = consensus
        summary["class_history"] = [dict(h, **{k: [h[k][m] for m in order] for k in ("pops", "weights", "res")
                                               if k in h}) for h in getattr(classify3d, "last_history", [])]
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    models = " / ".join(f"{x['resolution_a'] or 'merged'} A ({x['particles']})" for x in summary["models"])
    log(f"[3d] wrote {outdir}: {models}, {t1:.1f}s classes + {timing['sgd']:.1f}s projection matching + "
        f"{timing['particles']:.1f}s particles")
    return summary


def _figures(outdir, clf, result, keep, Ak, maps, fsc_curves, rot, tilt, box_a, b, title, view_stats=None,
             particle_views=False):
    """Reprojections of the (first) map at the class orientations, then the PNG figures (plots3d)."""
    from . import plots3d
    dev = clf.dev
    V = Volume(b, dev)
    V.set_real(maps[0])
    P = torch.fft.irfft2(V.project(Ak.to(dev)), s=(b, b), norm="forward").cpu().numpy()
    del V
    kk = keep.cpu().numpy()
    imgs = np.asarray(result.images)[kk]
    b2 = imgs.shape[-1]
    if b2 != b:   # class images are at the 2D working box: bring the reprojections to it
        Pt = torch.fft.rfft2(torch.as_tensor(P))
        from .engine import ft_resize
        P = torch.fft.irfft2(ft_resize(Pt, b2), s=(b2, b2)).numpy()
    labels = [f"#{k + 1}" for k in np.nonzero(kk)[0]]
    return plots3d.write_all(outdir, class_imgs=imgs, reproj=P, pops=np.asarray(result.pops)[kk], class_labels=labels,
                             maps=[m.cpu().numpy() for m in maps],
                             map_labels=["map"] if len(maps) == 1 else [f"3D class {i + 1}" for i in range(len(maps))],
                             fsc_curves=fsc_curves, box_a=box_a, apix=box_a / b, rot=rot.numpy(), tilt=tilt.numpy(),
                             title=title, view_stats=view_stats, particle_views=particle_views)


# --------------------------------------------------------------------------- volume rotation (map comparison)
def _rotate_volumes(v: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """v (b, b, b) sampled at R @ r for each R (n, 3, 3) -> (n, b, b, b) (rotation of the map by R^T)."""
    b = v.shape[0]
    c = torch.arange(b, device=v.device, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    r = torch.stack([x, y, z], -1).reshape(-1, 3)
    out = []
    for i in range(0, len(R), 64):
        p = (r[None] @ R[i:i + 64].transpose(1, 2)).reshape(-1, b, b, b, 3)
        g = (p + b // 2 + 0.5) / b * 2 - 1
        out.append(F.grid_sample(v[None, None].expand(len(p), 1, b, b, b), g, align_corners=False)[:, 0])
    return torch.cat(out)



def nyquist_note(resolution_a, apix: float) -> str | None:
    """A warning when a reported resolution lies within 1.1 x Nyquist (2.2 x the pixel): the FSC is cut off by the
    pixel size there and the number is a bound, not a measurement (finer data would read finer)."""
    try:
        r = float(resolution_a)
    except (TypeError, ValueError):
        return None
    if r == r and apix and r <= 2.2 * float(apix) + 1e-6:
        return (f"the resolution ({r:.2f} A) is within 1.1 x Nyquist ({2 * float(apix):.2f} A at {float(apix):.3f} A/px): "
                f"limited by the pixel size, a bound rather than a measurement - re-extract at a finer pixel size to "
                f"measure further")
    return None
