# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram averaging (celeris.tomo_refine): the pieces of the refinement. Local shifts and per-tilt motion,
scale and pose priors (tilt, psi, rotation, start), the noise update, held-out checks, the global search over
rotations, helical symmetry (wrap, impose, polarity, the axis fit), particle scales and weights, and the references
from each half's own map. Moved from celeris/tomo_refine.py (pure move); celeris.tomo_refine re-exports every name.
"""
from __future__ import annotations

from typing import TYPE_CHECKING
import math

import numpy as np
import torch

from . import abinitio as ab
from . import gpu, splat
from .engine import TWO_PI, freqs, gpu_free
from .tomo_refine_set import POSE_JOBS, TomoSet

if TYPE_CHECKING:
    from .abinitio import Volume


# ------------------------------------------------------------------------------------------------ refinement
def _noise_start(S: TomoSet, b: int, dev, n_img: int = 4000) -> torch.Tensor:
    """sigma2 per shell (cycles / box) from images: sum |x|^2 / sum w^2 (the images being mostly noise)."""
    fy, fx = freqs(b, dev)
    sh = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().reshape(-1)
    ns = int(sh.max()) + 1
    num, den = torch.zeros(ns, device=dev), torch.zeros(ns, device=dev)
    for a in np.linspace(0, max(S.m - 256, 0), max(1, min(S.m, n_img) // 256)).astype(np.int64):
        e = min(S.m, int(a) + 256)
        x = S.spectra(int(a), e, dev, b)
        w = S.weights(int(a), e, dev, b)
        num.index_add_(0, sh, (x.abs() ** 2).sum(0).reshape(-1))
        den.index_add_(0, sh, (w * w).sum(0).reshape(-1))
    s2 = num / den.clamp_min(1e-12)
    s2 = torch.where(den > 1e-6 * den.max(), s2, torch.zeros_like(s2))
    good = s2 > 0
    if good.any():
        s2[~good] = s2[good][-1]
    else:
        s2[:] = 1.0
    return s2


def local_shifts(S: TomoSet, ccw: torch.Tensor, radius_a: float, apix: float) -> torch.Tensor:
    """Per-image shift corrections (m, 2) Å: per tilt and half set, each image's window of cross-correlation (ccw
    (m, 2W+1, 2W+1), [dy, dx] from -W) summed with its neighbours' (particles within radius_a in that tilt's image,
    Gaussian weights of sigma radius / 2), peak refined by a parabola; 0 where the peak is at the window's edge."""
    from concurrent.futures import ThreadPoolExecutor
    W = (ccw.shape[1] - 1) // 2
    X = refined_positions(S)
    pid = S.pid.numpy()
    xy = np.einsum("nij,nj->ni", S.At.double().numpy()[:, :2], X[pid])        # image positions (Å) of every image
    half = S.half.numpy()[pid]
    out = np.zeros((S.m, 2))
    c = ccw.numpy().reshape(S.m, -1)

    def solve(k: np.ndarray) -> None:
        if len(k):
            out[k] = _neighbour_peaks(xy[k], c[k], radius_a, W, apix)

    groups = (np.flatnonzero((S.tilt_row == r) & (half == h)) for r in np.unique(S.tilt_row) for h in (0, 1))
    workers = min(8, torch.get_num_threads(), max(1, S.m // 4096))
    if workers == 1:
        for group in groups:
            solve(group)
    else:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(solve, groups))
    return torch.as_tensor(out, dtype=torch.float32)


def _neighbour_peaks(pos: np.ndarray, windows: np.ndarray, radius: float, W: int, apix: float) -> np.ndarray:
    """Each CSR row stores one tilt image's neighbours in detector input order."""
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist
    from scipy.sparse import csr_matrix

    n = len(pos)
    # Short rows are faster to scan in compiled distance blocks. For large
    # groups use the tree to avoid scanning the entire tilt for each image.
    tree = cKDTree(pos) if n > 4096 else None
    windows = windows.astype(np.float64, copy=False)
    out = np.empty((n, 2))
    batch = max(1, (1 << 18) // n)  # at most 2 MiB of FP64 distances per worker, or one row
    for start in range(0, n, batch):
        rows = slice(start, start + batch)
        if tree is None:
            dist = cdist(pos[rows], pos, "sqeuclidean")
            mask = dist <= radius ** 2
            counts = mask.sum(1)
            flat = np.flatnonzero(mask)
            indices = flat % n
            d2 = dist.ravel()[flat]
        else:
            pairs = tree.query_ball_point(pos[rows], radius, return_sorted=True)
            counts = np.fromiter(map(len, pairs), dtype=np.intp, count=len(pairs))
            indices = np.concatenate(pairs)
            delta = pos[indices] - np.repeat(pos[rows], counts, axis=0)
            d2 = (delta ** 2).sum(1)
        weights = np.exp(-0.5 * d2 / (0.5 * radius) ** 2)
        matrix = csr_matrix((weights, indices, np.r_[0, counts.cumsum()]), shape=(len(counts), n))
        out[rows] = _window_peaks(matrix @ windows, W, apix)
    return out


def tilt_slots(S: TomoSet) -> tuple:
    """Each image's place in its series' dose order (m,), and per series the dose between consecutive places
    {ts: (n - 1,) e/A^2}: the tilts of a series sorted by pre-exposure."""
    ts_img = np.asarray(S.ts)[S.pid.numpy()]
    dose = S.dose.numpy().astype(np.float64)
    slot = np.zeros(S.m, np.int64)
    steps = {}
    for t in np.unique(ts_img):
        k = np.flatnonzero(ts_img == t)
        rows, first = np.unique(S.tilt_row[k], return_index=True)
        dr = dose[k[first]]
        order = np.argsort(dr, kind="stable")
        rank = np.empty(len(rows), np.int64)
        rank[order] = np.arange(len(rows))
        slot[k] = rank[np.searchsorted(rows, S.tilt_row[k])]
        steps[t] = np.clip(np.diff(dr[order]), 1e-3, None)
    return slot, steps


def tilt_motion(S: TomoSet, ccw: torch.Tensor, window_a: float, hyper, dev) -> torch.Tensor:
    """New per-image shifts (m, 2) Å from bayesmotion.solve_tilts (local_motion "bayesian"): one group per series and
    half set, each half set solved on its own - nothing of one half set moves the other's particles."""
    from . import bayesmotion as bm
    h = hyper or bm.Hyper(0.2, 5000.0, 2.0)
    slot, steps = tilt_slots(S)
    n = int(slot.max()) + 1
    half = S.half.numpy()
    X = refined_positions(S)
    out = S.ishift.clone()
    pid = S.pid.numpy()
    ts = np.asarray(S.ts)
    for hv in (0, 1):
        groups, dsteps = [], []
        for t in np.unique(ts):
            g = np.flatnonzero((ts == t) & (half == hv))
            if len(g):
                groups.append(g)
                st_ = steps.get(t, np.zeros(0))
                pad = np.full(max(n - 1, 1), float(st_.mean()) if len(st_) else 1.0)
                pad[:len(st_)] = st_[:len(pad)]
                dsteps.append(pad)
        if not groups:
            continue
        k = torch.as_tensor(half[pid] == hv)
        sub = np.flatnonzero(k.numpy())                 # this half set's images only: the other's never enter its solve
        new = bm.solve_tilts(ccw[sub], window_a, pid[sub], slot[sub], S.At[sub][:, :2, :], S.ishift[sub], groups, X,
                             np.stack(dsteps), h, dev=dev)
        out[torch.as_tensor(sub)] = new
    return out


def limit_origins(off: torch.Tensor, off0: torch.Tensor, max_offset_a: float) -> torch.Tensor:
    """Origins off (n, 3) Å moved onto the ball of radius max_offset_a about off0 where they lie outside it (0: no
    limit, off as it is)."""
    if not max_offset_a or max_offset_a <= 0:
        return off
    d = off - off0.to(off)
    r = d.norm(dim=-1, keepdim=True)
    return off0.to(off) + d * (max_offset_a / r.clamp_min(1e-12)).clamp(max=1.0)


def absorb_local_shifts(S: TomoSet, off0: torch.Tensor | None = None, max_offset_a: float = 0.0) -> torch.Tensor:
    """Gauge of the per-image shifts: the 3D translation u (subtomogram frame, Å) per particle that best explains its
    images' shifts (least squares: ishift_t ~ [A_t Ms u]_xy) moves into its origin (off - u: the model shift
    -[A_t Ms o]_xy + ishift_t stays the same), so the shifts keep only what one 3D position cannot - otherwise the
    origin and the shifts drift together over the iterations. max_offset_a > 0 (with off0, the run's starting
    origins): the origin moves at most to the ball of that radius about off0 (limit_origins) and the rest of u is
    rejected - taken out of the shifts all the same - so neither the origin nor the shifts carry a particle past the
    limit the search keeps (without it, local motion on a tube surface walked origins 418 Å over a run). Returns the
    origin move (n,) Å; S.absorb_limited = particles whose move the limit cut."""
    pid = S.pid
    B = (S.At @ S.Ms[pid])[:, :2].double()                      # (m, 2, 3)
    ish = S.ishift.double()
    N = torch.zeros((S.n, 3, 3), dtype=torch.float64).index_add_(0, pid, B.transpose(1, 2) @ B)
    r = torch.zeros((S.n, 3), dtype=torch.float64).index_add_(0, pid, (B.transpose(1, 2) @ ish[:, :, None])[:, :, 0])
    lam = 1e-6 * N.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
    u = torch.linalg.solve(N + lam[:, None, None] * torch.eye(3, dtype=torch.float64), r[:, :, None])[:, :, 0]
    o_old = S.off.double()
    o_new = o_old - u
    S.absorb_limited = 0
    if max_offset_a and max_offset_a > 0 and off0 is not None:
        lim = limit_origins(o_new, off0.double(), max_offset_a)
        S.absorb_limited = int(((lim - o_new).norm(dim=1) > 1e-6).sum())
        o_new = lim
    S.off = o_new.float()
    S.ishift = (ish - (B @ u[pid][:, :, None])[:, :, 0]).float()
    return (o_old - o_new).norm(dim=1).float()


def _parabola(y, j):
    """Subpixel offset at a peak, for one line or a batch of lines."""
    left, centre, right = y[j - 1], y[j], y[j + 1]
    curvature = left - 2 * centre + right
    step = np.divide(0.5 * (left - right), curvature, out=np.zeros_like(centre, dtype=np.float64), where=curvature < 0)
    return step.clip(-0.5, 0.5)


def _window_peaks(windows: np.ndarray, W: int, apix: float) -> np.ndarray:
    """Refine interior maxima along x and y. Edge peaks have zero correction."""
    side = 2 * W + 1
    peak = windows.argmax(1)
    y, x = np.divmod(peak, side)
    rows = np.flatnonzero((x > 0) & (x < 2 * W) & (y > 0) & (y < 2 * W))
    j = peak[rows]
    centre = windows[rows, j]
    out = np.zeros((len(peak), 2))
    for axis, (coord, stride) in enumerate(((x, 1), (y, side))):
        left, right = windows[rows, j - stride], windows[rows, j + stride]
        out[rows, axis] = (coord[rows] - W + _parabola((left, centre, right), 1)) * apix
    return out


def _tilt_deg(M: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.arccos(M[..., 2, 2].clamp(-1, 1)))


# a reference's contrast is not judged from the images at the start: maps have the matter white (EMDB, RELION, every map
# Celeris makes) and TomoExtract's stacks have it white too (invert on, RELION's -CTF x the tilt image), so the reference
# is used as it is (inverted on dark stacks, or with invert_reference). At the picks' poses the least-squares scale
# cannot tell: EMPIAR-10164 (24,447 particles on spheres, the tutorial's reference, 1,000 particles, 30 Å) +0.00067
# (2.4 standard errors) and -0.000135 / +0.000197 in two runs at 300 particles; the picks lie ~35 Å off the reference's
# centre along the normal (the scale of its in-plane mean, moved along z: +12 standard errors at -30 Å, -6.3 at -60 Å,
# +2.5 at 0), and the in-plane angle is unknown. At each run's final poses the scale is +0.011 (z +25) from the
# reference as given and -0.009 (z -25) from the inverted one: either start makes its own poses fit. Against EMD-4015
# (immature HIV-1 CA-SP1, independent) the map from the reference as given correlates +0.49 (40-12 Å), the one from the
# inverted reference -0.42 (+0.22 at best elsewhere): the inversion the scale chose by chance gave a wrong map
CONTRAST_Z = 3.0             # a scale this many standard errors below 0 (on the sign used) is reported as a warning


def start_scale(a: float, z: float, sign: int = 1, log=print) -> tuple[float, str | None]:
    """The reference's scale for a refinement's start and a warning: |a| (scale_to_data) with the sign the conventions
    give (sign: +1 = the reference's matter white on white stacks; -1 = dark stacks or invert_reference). A scale
    CONTRAST_Z standard errors (z) against that sign is reported, not acted on: at start poses that are picks it measures
    little (the note above CONTRAST_Z)."""
    sign = -1 if sign < 0 else 1
    used = sign * (abs(a) if a else 1.0)
    w = None
    if a * sign < 0 and abs(z) >= CONTRAST_Z:
        w = (f"the reference fits the images at the start poses with the other contrast (scale {a:.3g}, {abs(z):.1f} "
             "standard errors): it was used " + ("inverted (dark stacks or invert_reference)" if sign < 0 else
                                                 "as it is (white matter, as the stacks)") + " - if the reference "
             "has the matter dark (an average of a tomogram that was not inverted), set invert_reference; at picks' "
             "poses (no in-plane angle, centre off along the normal) this scale is weak evidence")
        log(f"[tomo 3d] warning: {w}")
    else:
        log(f"[tomo 3d] reference contrast: {'inverted' if sign < 0 else 'as it is'} (scale at the start poses "
            f"{a:.3g}, {z:+.1f} standard errors)")
    return used, w


def scale_to_data(S: TomoSet, vol: torch.Tensor, b: int, res_a: float, dev, sigma2=None, n_part: int = 300,
                  stats: dict | None = None, parts=None) -> float:
    """Least-squares scale a of a reference map against the images at the current poses (data ~ a x the map's
    projections), over the band 1 .. res_a: a < 0 means the map has the other contrast. stats: filled with z = a over
    its standard error from the particles' spread - at poses that say nothing yet (picks on spheres, any in-plane
    angle) a's sign is a coin toss. parts: the particles (indices) it is measured on - a half map's own half set's
    (refine: a start of two half maps); None: all."""
    V = ab.Volume(b, dev, pad=2)
    V.set_real(vol.to(dev))
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= S.box_a / res_a)
    isig = ab.half_plane_weight(fx, band) * (1.0 if sigma2 is None else (1.0 / sigma2[torch.round(kr[band]).long()]))
    ph = TWO_PI / S.box_a            # (the kx = 0 column half: each frequency of the plane once in both sums)
    num = den = 0.0
    nums = []
    sel = np.arange(S.n) if parts is None else np.asarray(parts, np.int64)
    for p in sel[np.linspace(0, len(sel) - 1, min(len(sel), n_part)).astype(np.int64)]:
        i0, i1 = int(S.start[p]), int(S.start[p + 1])
        x = S.spectra(i0, i1, dev, b)[:, band]
        w = S.weights(i0, i1, dev, b)[:, band]
        t = S.shifts(i0, i1, dev)
        e = torch.exp(-1j * ph * (fx[None, :].expand_as(kr)[band][None] * t[:, 0, None]
                                  + fy[:, None].expand_as(kr)[band][None] * t[:, 1, None]))
        P = V.project(S.composite(i0, i1, dev), band) * e
        nums.append(float(((x.conj() * P).real * isig).sum()))
        num += nums[-1]
        den += float((w * w * P.abs() ** 2 * isig).sum())
    if stats is not None:
        q = np.asarray(nums)
        se = float(q.std(ddof=1)) * np.sqrt(len(q)) if len(q) > 2 else float("inf")
        stats["z"] = num / se if se > 0 else 0.0
    return num / max(den, 1e-30)


def tilt_log_prior(dt_deg, sigma_deg: float):
    """The tilt prior in the units of refine()'s score. That score, Re(P* x e) / sigma^2 - |P|^2 w^2 / (2 sigma^2) on
    premultiplied stacks, is HALF the log-likelihood (checked against the full likelihood on simulated stacks; as the SPA 3D score,
    abinitio.posterior_scale), so the log prior -(dt / sigma)^2 / 2 enters halved too: -(dt / sigma)^2 / 4. Added at
    full weight the prior would act as sigma / sqrt(2): 10 deg would behave as 7.1 deg."""
    return -0.25 * (dt_deg / sigma_deg) ** 2


def _psi_deg(M: torch.Tensor) -> torch.Tensor:
    """RELION psi of pose matrices (abinitio.matrix_to_euler: atan2(M12, -M02)); defined while the tilt is away from
    0 / 180 deg, as it is near a filament's tilt prior 90."""
    return torch.rad2deg(torch.atan2(M[..., 1, 2], -M[..., 0, 2]))


def psi_log_prior(dpsi_deg, sigma_deg: float, flip: bool = True):
    """The psi prior in refine()'s units (half the log-likelihood: as tilt_log_prior): -(d / sigma)^2 / 4, d the psi
    difference wrapped to [-180, 180); flip: also about psi + 180 (d wrapped to [-90, 90): a traced filament's
    direction has no sign, RELION's rlnAnglePsiFlipRatio 0.5)."""
    period = 180.0 if flip else 360.0
    d = torch.remainder(dpsi_deg + 0.5 * period, period) - 0.5 * period
    return -0.25 * (d / sigma_deg) ** 2


def rot_change(M0: torch.Tensor, M: torch.Tensor, ops: torch.Tensor | None = None) -> torch.Tensor:
    """The rot prior's difference (deg, in [-180, 180]) from start poses M0 to poses M ((..., 3, 3), broadcast): the
    turn about the map's own z axis in the move R = M0^T M - its twist in a swing-twist split (the swing tilts the axis,
    the twist turns about it), 2 atan2(q_z, q_w) of its quaternion = atan2(R01 - R10, R00 + R11), with the sign of the
    change of RELION rot (M0 @ rotz(a): -a). Measured on the move, it does not depend on the start pose: Euler rot is
    not defined at tilt 0 / 180 (template picks, Mp = I: atan2(0, 0) read every spin as rot 0) and the twist is exact
    for every candidate of the global search (Rz(phi) Ry(theta) Rz(-phi) Rz(omega): omega, whatever theta and phi).
    ops (symmetry_ops: M @ g is the same pose): the move to the nearest copy - those whose z axis lies nearest the
    start's, the smallest turn among them (Cn: the turn modulo 360 / n, as the global search samples spins over
    [0, 360 / n) only; Dn: the 2-fold copy when the axis turned over). A move that turns the axis over (more than 90
    deg from the start's for every copy) leaves no turn about it to measure (the twist is undefined at a half turn of
    the axis): 180, the farthest."""
    R = M0.transpose(-1, -2) @ M
    if ops is None or len(ops) < 2:
        ops = torch.eye(3)[None]
    ops = ops.to(device=R.device, dtype=R.dtype)
    cz = R[..., 2, :] @ ops[:, :, 2].T                                   # (..., n_ops): (R g)[2, 2], the axis kept
    near = cz >= cz.amax(-1, keepdim=True) - 1e-4
    R2 = R[..., :2, :]
    best = None
    for i in range(len(ops)):
        Q = R2 @ ops[i, :, :2]                                            # (R g)[:2, :2]
        d = torch.rad2deg(torch.atan2(Q[..., 0, 1] - Q[..., 1, 0], Q[..., 0, 0] + Q[..., 1, 1]))
        d = torch.where(near[..., i], d, torch.full_like(d, float("inf")))
        best = d if best is None else torch.where(d.abs() < best.abs(), d, best)
    return torch.where(cz.amax(-1) < 0, torch.full_like(best, 180.0), best)


def rot_log_prior(drot_deg, sigma_deg: float):
    """The rot prior in refine()'s units (half the log-likelihood: as tilt_log_prior): -(d / sigma)^2 / 4, d the turn
    about the map's z axis since the start (rot_change), wrapped to [-180, 180). Keeps a particle's turn about its own
    axis near its start: helical sub-particles (one element of a screw) would otherwise slide round the tube onto the
    next element."""
    d = torch.remainder(drot_deg + 180.0, 360.0) - 180.0
    return -0.25 * (d / sigma_deg) ** 2


def rotvec_deg(R: torch.Tensor) -> torch.Tensor:
    """Rotation vectors (..., 3) in degrees of rotations R (..., 3, 3): R = exp([v]x), |v| the angle (< 180 deg)."""
    dev = R.device
    R = gpu.exact(R)
    tr = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    a = torch.arccos(((tr - 1) / 2).clamp(-1, 1))
    w = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    f = torch.where(a > 1e-6, a / (2 * torch.sin(a).clamp_min(1e-12)), torch.full_like(a, 0.5))
    return torch.rad2deg(w * f[..., None]).float().to(dev)


def exp_rotvec_deg(v: torch.Tensor) -> torch.Tensor:
    """Rotations (..., 3, 3) of rotation vectors v (..., 3) in degrees (Rodrigues; rotvec_deg's inverse)."""
    dev = v.device
    v = torch.deg2rad(gpu.exact(v))
    a = v.norm(dim=-1)
    k = v / a.clamp_min(1e-12)[..., None]
    z = torch.zeros_like(a)
    K = torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1),
                     torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)
    s, c = torch.sin(a)[..., None, None], (1 - torch.cos(a))[..., None, None]
    return (torch.eye(3, dtype=torch.float64, device=v.device) + s * K + c * (K @ K)).float().to(dev)


def _shifted_spectra(
    q: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, d: torch.Tensor | None, ph: float,
    phases: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return translated spectra and, on the eager path, the phase grid for reuse."""
    if phases is not None:
        return q[:, :, None] * phases, phases
    # Small grids cost less to keep than to regenerate for the winning model.
    if (gpu.uses_cuda(q.device) and q.dtype == torch.complex64 and not q.is_conj() and d.ndim == 3
            and d.shape[:2] == (len(q), 2) and fx.shape == fy.shape == (q.size(1),)
            and 2**20 <= q.numel() * d.size(2) < 2**30 and all(t.dtype == torch.float32 for t in (d, fx, fy))
            and all(t.device == q.device and t.is_contiguous() and not t.is_neg() and not t.requires_grad
                    for t in (q, fx, fy, d))):
        if gpu.sm80_or_newer(q.device) and splat.enabled(q):
            with gpu.optional_kernel("local shift grid"):
                return splat.shifted_spectra(q, fx, fy, d, ph), None
    phase = fx[None, :, None] * d[:, 0, None, :] + fy[None, :, None] * d[:, 1, None, :]
    phases = -1j * ph * phase
    del phase
    phases.exp_()
    return q[:, :, None] * phases, phases


class LocalProjections:
    """One image batch of a local rotation and translation search, shared by refinement and classification."""

    _SCORE_BYTES = 2 << 30

    def __init__(
        self, ref: Volume, Ms: torch.Tensor, Mp: torch.Tensor, At: torch.Tensor, lp: torch.Tensor,
        rotations: torch.Tensor, shifts: torch.Tensor, band: torch.Tensor | None, origins: torch.Tensor, fx: torch.Tensor,
        fy: torch.Tensor, ph: float,
    ) -> None:
        # Compose in this order to preserve the original FP32 rounding.
        poses = Ms[:, None] @ rotations[None] @ Mp[:, None]
        views = At[:, None] @ poses[lp]
        self.P = ref.project(views.reshape(-1, 3, 3), band).reshape(len(At), len(rotations), len(fx))
        del views, poses
        self.origin_to_image = -(At @ Ms[lp])[:, :2, :]
        self.d = self.origin_to_image @ shifts.T                 # (images, 2, shifts)
        self.fx, self.fy, self.ph = fx, fy, ph
        self.phase = self._phase(origins)
        self.grid = None

    def _phase(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.exp(-1j * self.ph * (self.fx * xy[:, :1] + self.fy * xy[:, 1:2]))

    def score(self, q: torch.Tensor, w2i: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
        """Image log likelihoods for every rotation and shift, optionally scaled by particle amplitude."""
        # Split only the image axis so each dot product sees all its frequencies.
        # The shifted spectra and projection powers are live at different times.
        m, rotations, frequencies = self.P.shape
        size = m * frequencies * max(8 * self.d.shape[-1], 4 * rotations)
        if size <= self._SCORE_BYTES or not gpu.sm80_or_newer(q.device):
            return self._score(self.P, self.d, q, w2i, scale, cache=True)

        # Balance the slices to avoid a tiny final matrix multiply.
        batch = math.ceil(m / math.ceil(size / self._SCORE_BYTES))
        scores = []
        for i in range(0, m, batch):
            rows = slice(i, i + batch)
            amplitude = None if scale is None else scale[rows]
            scores.append(self._score(self.P[rows], self.d[rows], q[rows], w2i[rows], amplitude))
        return torch.cat(scores)

    def _score(
        self, P: torch.Tensor, d: torch.Tensor | None, q: torch.Tensor, w2i: torch.Tensor,
        scale: torch.Tensor | None,
        *, cache: bool = False,
    ) -> torch.Tensor:
        spectra, grid = _shifted_spectra(q, self.fx, self.fy, d, self.ph, self.grid if cache else None)
        if cache:
            self.grid = grid
        del grid
        cross = (P @ spectra).real
        del spectra
        power = (splat.complex_power(P) @ w2i[:, :, None])[..., 0]
        if scale is None:
            return cross - 0.5 * power[..., None]
        return cross * scale[:, None, None] - 0.5 * (scale * scale)[:, None, None] * power[..., None]

    def model(self, rotation: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        """Gather the selected projections. The fused path only materializes the winning phases."""
        rows = torch.arange(len(self.P), device=self.P.device)
        phase = self._phase(self.d[rows, :, shift]) if self.grid is None else self.grid[rows, :, shift]
        return self.P[rows, rotation] * self.phase * phase


def local_posterior(ll: torch.Tensor, rv: torch.Tensor, sg: torch.Tensor, keep: int, tf: float = 1.0) -> dict:
    """The pose posterior on one particle's local grid (refine marginalize). ll (nb, J, S): refine()'s score (half
    the log-likelihood, priors included, -inf outside max_offset_a) of the J grid rotations x S origin offsets; rv
    (J, 3): the rotations' vectors (deg, rotvec_deg); sg (S, 3): the origin offsets (Å); tf: the factor on the score
    before the softmax (abinitio.posterior_scale: 1 = T 2 against the full likelihood, as Refine3D's marginalize).
    Returns p (nb, J, S) the posterior over the grid; mean_rot (nb, 3) deg, mean_off (nb, 3) Å its mean (rotation in
    the tangent space at the grid centre); sd_rot (nb,) deg (rms over the three axes), sd_off (nb,) Å; the support =
    the `keep` rotations of most posterior mass, each with all S origins: j (nb, K), w (nb, K, S) renormalised to
    1 over the support; mass (nb,) the share of the grid's posterior the support holds; ess (nb,) its effective
    number of grid points 1 / sum w^2."""
    nb, J, Sn = ll.shape
    K = max(1, min(int(keep), J))
    p = torch.softmax((ll * tf).reshape(nb, -1), -1).reshape(nb, J, Sn)
    pj, ps = p.sum(2), p.sum(1)                                           # (nb, J), (nb, S)
    rv, sg = rv.to(p), sg.to(p)
    mr, mo = pj @ rv, ps @ sg
    sd_r = ((pj @ (rv * rv)) - mr * mr).sum(-1).clamp_min(0).div(3).sqrt()
    sd_o = ((ps @ (sg * sg)) - mo * mo).sum(-1).clamp_min(0).div(3).sqrt()
    pk, jk = pj.topk(K, dim=1)
    w = p[torch.arange(nb, device=p.device)[:, None], jk]                 # (nb, K, S)
    mass = pk.sum(1)
    w = w / mass.clamp_min(1e-30)[:, None, None]
    ess = 1.0 / (w * w).sum((1, 2)).clamp_min(1e-30)
    return dict(p=p, mean_rot=mr, mean_off=mo, sd_rot=sd_r, sd_off=sd_o, j=jk, w=w, mass=mass, ess=ess)


def pose_angle_deg(M0: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """The angle (deg) of the turn from poses M0 to poses M ((..., 3, 3), broadcast): arccos((tr(M0^T M) - 1) / 2).
    The local search's moves are small, so no symmetry copy is nearer than the pose itself."""
    tr = (M0 * M).sum((-2, -1))                       # tr(M0^T M)
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))


def _rx_ry(ax_deg: torch.Tensor, ay_deg: torch.Tensor) -> torch.Tensor:
    """Rx(ax) Ry(ay) (n, 3, 3), angles in deg: abinitio.local_rotations' out-of-plane grid at any angles."""
    ax, ay = torch.deg2rad(ax_deg.float()), torch.deg2rad(ay_deg.float())
    o, z = torch.ones_like(ax), torch.zeros_like(ax)
    Rx = torch.stack([torch.stack([o, z, z], -1), torch.stack([z, ax.cos(), -ax.sin()], -1),
                      torch.stack([z, ax.sin(), ax.cos()], -1)], -2)
    Ry = torch.stack([torch.stack([ay.cos(), z, ay.sin()], -1), torch.stack([z, o, z], -1),
                      torch.stack([-ay.sin(), z, ay.cos()], -1)], -2)
    return Rx @ Ry


def start_log_prior(d, sigma: float):
    """The pose priors about the start (refine's sigma_angle / sigma_origin_a) in refine()'s units (half the
    log-likelihood: as tilt_log_prior): -(d / sigma)^2 / 4, d the turn (deg) or the origin's distance (Å)."""
    return -0.25 * (d / sigma) ** 2


def noise_update(sigma2: torch.Tensor, rp: torch.Tensor, rc: torch.Tensor) -> torch.Tensor:
    """The noise power per shell after a search: rp / rc (residual power over summed w^2) where the shell was
    measured (rc > 1e-6 of its largest); unmeasured shells finer than the first measured one take the last measured
    shell's value (the band's edge, for a band that grows), those coarser keep their earlier values (align_lo_a: the
    high-passed band leaves the coarse shells out)."""
    new = torch.where(rc > 0, rp / rc.clamp_min(1e-30), sigma2)
    ok = rc > 1e-6 * rc.max()
    if ok.any():
        idx = torch.nonzero(ok).squeeze(1)
        k = torch.arange(len(new), device=new.device)
        new[~ok & (k > idx[0])] = new[idx[-1]].clone()     # (a view of new: torch 2.12 refuses the overlap)
        lo = ~ok & (k < idx[0])
        new[lo] = sigma2[lo]
    return new


def heldout_split(S) -> torch.Tensor:
    """step_rule heldout's split of each particle's tilt images into two sets: (m,) bool, True for the images of even
    dose rank within their particle (rank by pre-exposure, ties in stack order), so each set spans the whole dose
    range and both hold about half of the particle's images."""
    dose = np.asarray(S.dose.numpy() if torch.is_tensor(S.dose) else S.dose, np.float64)
    pid = np.asarray(S.pid.numpy() if torch.is_tensor(S.pid) else S.pid, np.int64)
    order = np.lexsort((np.arange(len(pid)), dose, pid))          # by particle, then dose, then stack order
    rank = np.empty(len(pid), np.int64)
    rank[order] = np.arange(len(pid)) - np.asarray(S.start, np.int64)[pid[order]]
    return torch.as_tensor(rank % 2 == 0)


def heldout_gain(llA: torch.Tensor, llB: torch.Tensor, scA: torch.Tensor, scB: torch.Tensor,
                 centre: int, both: torch.Tensor | None = None) -> torch.Tensor:
    """step_rule heldout: each particle's cross-validated gain of its move ((nb,) from (nb, K) scores over K grid
    points; centre: the index of the current pose). llA / llB: the scores of the two image sets (+ the priors) that
    choose each set's best point; scA / scB: the scores the held-out set rates it by (the same, or those of the finer
    shells, heldout_from_a). Gain = scB(best of A) - scB(centre) + scA(best of B) - scA(centre): > 0 when what one set
    finds the other confirms; noise alone gives a negative expectation (each set's best is partly its own noise).
    both (nb,) bool: the particles with images in both sets; the others (one tilt image) get -inf - nothing holds out
    a move of theirs, so they keep their poses."""
    jA, jB = llA.argmax(1), llB.argmax(1)
    ar = torch.arange(len(jA), device=llA.device)
    g = (scB[ar, jA] - scB[:, centre]) + (scA[ar, jB] - scA[:, centre])
    return g if both is None else g.masked_fill(~both, -float("inf"))


def global_rotations(step_deg: float, cone_deg: float, spin_deg: float = 360.0) -> torch.Tensor:
    """Candidate rotations G (n, 3, 3) for the global search, applied in the map's own frame (Mp <- Mp @ G): the map's
    z axis tilted by up to cone_deg, in directions on a Fibonacci cap of spacing ~step_deg (cone >= 180: the whole
    sphere), times spins about the map's z axis every ~step_deg over [0, spin_deg) (360 / n for an n-fold axis on z:
    the other spins are symmetry copies). Each direction (theta, phi) is Rz(phi) Ry(theta) Rz(-phi), so a spin means the
    same in-plane angle whichever way the axis leans; the first row is the identity."""
    st = math.radians(max(step_deg, 0.5))
    cone = math.radians(min(max(cone_deg, 0.0), 180.0))
    n_dir = max(1, int(round(2 * math.pi * (1 - math.cos(cone)) / (st * st)))) if cone > 0 else 1
    i = torch.arange(n_dir, dtype=torch.float64)
    z = 1 - (1 - math.cos(cone)) * (i + 0.5) / n_dir if n_dir > 1 else torch.ones(1, dtype=torch.float64)
    th = torch.arccos(z.clamp(-1, 1))
    ph = i * math.pi * (3 - math.sqrt(5))
    if n_dir > 1:
        th = torch.cat([torch.zeros(1, dtype=torch.float64), th[1:]])        # the current axis itself, exactly
    c, s = th.cos(), th.sin()
    o, zz = torch.ones_like(c), torch.zeros_like(c)
    Ry = torch.stack([torch.stack([c, zz, s], -1), torch.stack([zz, o, zz], -1), torch.stack([-s, zz, c], -1)], -2)
    Rz = ab.rotz(torch.rad2deg(ph).float()).double()
    D = Rz @ Ry @ Rz.transpose(1, 2)
    n_spin = max(1, int(round(spin_deg / max(step_deg, 0.5))))
    spins = ab.rotz(torch.arange(n_spin, dtype=torch.float32) * (spin_deg / n_spin)).double()
    return (D[:, None] @ spins[None]).reshape(-1, 3, 3).float()


def spin_range(sym: str) -> float:
    """In-plane angles about the map's z axis that are not symmetry copies (deg): 360 / n for Cn / Dn, 360 otherwise."""
    s = (sym or "C1").strip().upper()
    if s[:1] in ("C", "D") and s[1:].isdigit() and int(s[1:]) > 0:
        return 360.0 / int(s[1:])
    return 360.0


GLOBAL_BATCH_ROTATIONS = 2048     # rotations a particle batch of the global search is sized for (the rest: chunks)
GLOBAL_WINDOW = True              # the global search's correlation on the origins' window only (False: the whole FFT)


FINAL_TO_NYQUIST = True  # refine(): the last reconstruction inserts every shell to one Fourier pixel below Nyquist,
# b / 2 - 1 (False: the iterations' band,
# 1.3 x the resolution + 6 shells, as before - the half maps then hold nothing past it). Empty shells are not noise: the
# box crop of the padded reconstruction and the gridding correction leak the halves' shared in-band signal into them,
# the same in both halves and in every map of the same object, so half1_unfil / half2_unfil read an unmasked FSC that
# rose from just past the band to 0.4 at Nyquist (a tomography sub-particle set: band to 10.1 A, FSC 0.10 at 9.3 A,
# 0.42 at 5 A, shell power past the band 1e-3 - 1e-4 of the band's; refined maps of different particles correlated there
# 0.14 - 0.34). As abinitio.FINAL_TO_NYQUIST (refine_particles); not with wiener (its regulariser
# empties those shells again); the returned map keeps the band (its FSC weights stop there).


def _global_chunk(m: int, F: int, bp: int, Ng: int, dev, win=None) -> int:
    """Rotations of the global search scored at once for m images: their projections, the correlation grids and the
    origin samples in a quarter of the free GPU memory (at least 1). A whole-sphere search at 7.5 deg is ~35k
    rotations: all at once, even one particle's tilts needed 8 GB for the inverse FFT alone (EMPIAR-11983).
    win (_shift_window): the correlation on the origins' window only - its dense band and two DFT stages."""
    per = m * (F * 8 * 3 + _grid_bytes(bp, win) * 2 + Ng * 4 * 3)
    free = gpu_free(dev) if gpu.is_gpu(dev) else 4e9
    return int(max(1, 0.25 * free / max(per, 1)))


def _grid_bytes(bp: int, win=None) -> int:
    """Bytes per image and rotation of the global search's correlation: the bp x bp grid and its inverse FFT, or the
    window's dense band (complex), its first DFT stage (real and imaginary) and the window (float32)."""
    if win is None:
        return bp * (bp // 2 + 1) * 8 + bp * bp * 4
    R, C, nw = win["R"], win["C"], win["nw"]
    return R * C * 8 + 2 * R * nw * 4 * 2 + nw * nw * 4


def _shift_window(fxb, fyb, u0, bp: int):
    """The correlation grid's positions the global search reads (u0 (m, 2, Ng): the lower corner of each origin's
    bilinear cell, x and y), as one square window n_lo .. n_lo + nw - 1 on both axes, and the DFT matrices that give the
    inverse FFT's values there directly: f(nx, ny) = Re sum_ky e^{2 pi i ky ny / bp} sum_kx c_kx H(ky, kx)
    e^{2 pi i kx nx / bp}, c = 1 at kx = 0 and 2 elsewhere - irfft2's values for the half spectrum H (norm forward; the
    band holds no Nyquist column). Origins within +-40 Å at 4.3 Å per grid step read 21 x 21 of a 180 x 180 grid: the
    two DFTs are ~0.12 M complex products per image and rotation against the FFT's ~2.4 M flops and its grid's memory
    traffic. HIV de novo (preset *De novo from picks (bin 6)*, 20,880 particles, RTX 5090): global iterations 39 / 93 /
    159 / 157 / 155 s -> 25 / 39 / 83 / 84 / 84 s, the job 668 -> 379 s, the same 16.2 Å map and poses (median 0.000°,
    99 % within 0.87°: float near-ties). None (the FFT) when the window is not much smaller than the grid."""
    if not GLOBAL_WINDOW or u0.numel() == 0:
        return None
    n_lo = int(u0.min())
    nw = int(u0.max()) + 2 - n_lo                              # (+1: the cell's upper corner)
    if 2 * nw > bp:
        return None
    dev = fxb.device
    kx = torch.round(fxb).long()
    ky = torch.round(fyb).long()
    Ky, Kx = int(ky.abs().max()), int(kx.max())
    R, C = 2 * Ky + 1, Kx + 1
    rc = (ky + Ky) * C + kx                                    # each band frequency's place in the dense (R, C) block
    hd = gpu.exact_device(dev)                                 # the phases in float64 (on the host for MPS)
    nn = torch.arange(n_lo, n_lo + nw, device=hd, dtype=torch.float64)
    cx = torch.where(torch.arange(C, device=hd) == 0, 1.0, 2.0).double()
    ax = 2 * math.pi * torch.arange(C, device=hd, dtype=torch.float64)[:, None] * nn[None] / bp        # (C, nw)
    Ex = torch.polar(cx[:, None].expand(C, nw).contiguous(), ax).to(torch.complex64).to(dev)
    ay = 2 * math.pi * nn[:, None] * torch.arange(-Ky, Ky + 1, device=hd, dtype=torch.float64)[None] / bp    # (nw, R)
    Ey = torch.cat([torch.cos(ay), -torch.sin(ay)], 1).float().to(dev)                               # (nw, 2R)
    return dict(n_lo=n_lo, nw=nw, R=R, C=C, rc=rc, Ex=Ex, Ey=Ey)


def _window_spectrum(H: torch.Tensor, win: dict, x: torch.Tensor | None = None) -> torch.Tensor:
    """Pack a frequency band, optionally multiplying each projection by its image."""
    width = win["R"] * win["C"]
    if x is not None:
        m, rotations, freqs = H.shape
        if (gpu.uses_cuda(H.device) and H.is_contiguous() and H.dtype == x.dtype == torch.complex64
                and x.device == H.device and x.shape == (m, freqs)
                and 2**18 <= H.numel() and max(H.numel(), m * rotations * width) < 2**30
                and not any(t.requires_grad or t.is_neg() or t.is_conj() for t in (H, x))
                and not torch.are_deterministic_algorithms_enabled() and not torch.is_autocast_enabled()
                and gpu.sm80_or_newer(H.device) and splat.enabled(H)):
            with gpu.optional_kernel("tomography window spectrum"):
                return splat.tomo_spectrum(x, H, win["rc"], width)
        H = (x[:, None, :] * H).reshape(m * rotations, freqs)
    D = torch.zeros((len(H), width), dtype=torch.complex64, device=H.device)
    D[:, win["rc"]] = H
    return D


def _window_correlation(H: torch.Tensor, win: dict, x: torch.Tensor | None = None) -> tuple[torch.Tensor, int, int]:
    """Inverse DFT on the origin window. H is a band or, with x, a batch of projections."""
    R, C, nw = win["R"], win["C"], win["nw"]
    D = _window_spectrum(H, win, x)
    N = len(D)
    T1 = (D.reshape(N * R, C) @ win["Ex"]).reshape(N, R, nw)            # sum over kx: (N, ky, nx)
    del D
    T1 = torch.cat([T1.real, T1.imag], 1)                               # (N, 2R, nx)
    return torch.matmul(win["Ey"], T1), win["n_lo"], nw               # Re sum over ky: (N, ny, nx)


def global_limit_a(grid_a: float, max_offset_a: float) -> float:
    """How far the global search may move an origin from its start: its grid's reach, within max_offset_a when set -
    a global search that moved an origin past max_offset_a left every local candidate after it at -inf (argmax then
    took the first, an arbitrary pose)."""
    return min(grid_a, max_offset_a) if max_offset_a > 0 else grid_a


def _sample_origins(f: torch.Tensor, u0: torch.Tensor, fr: torch.Tensor, bp: int, win: dict | None) -> torch.Tensor:
    """Read candidate shifts from a bounded window or a periodic FFT grid."""
    shape = (*f.shape[:2], fr.size(2))
    x, y = u0.unbind(1)
    if win is not None:
        nw, n_lo = win["nw"], win["n_lo"]
        # _shift_window includes the upper corner of every bilinear cell.
        if (gpu.uses_cuda(f.device) and f.is_contiguous() and f.dtype == fr.dtype == torch.float32
                and not (f.requires_grad or fr.requires_grad or f.is_neg() or fr.is_neg())
                and 2**18 <= math.prod(shape) < 2**31 and max(f.numel(), fr.numel()) < 2**31
                and not torch.are_deterministic_algorithms_enabled() and gpu.sm80_or_newer(f.device) and splat.enabled(f)):
            with gpu.optional_kernel("tomography origin samples"):
                index = ((y - n_lo) * nw + x - n_lo).int().contiguous()
                return splat.tomo_origins(f, index, fr.contiguous(), nw)
    cross = torch.zeros(shape, device=f.device)
    for dy in (0, 1):
        for dx in (0, 1):
            wt = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1])     # (m, Ng)
            if win is None:
                idx = ((y + dy) % bp) * bp + (x + dx) % bp
            else:
                idx = (y + dy - n_lo) * nw + (x + dx - n_lo)
            cross += torch.gather(f, 2, idx[:, None].expand(shape)) * wt[:, None, :]
    return cross


def _global_best(S: "TomoSet", ref, p0: int, p1: int, dev, b: int, band, bix, fxb, fyb, isig_full, hw, Gm, og,
                 bp: int, sigma_tilt: float, ph: float, off0=None, limit_a: float = 0.0, chunk: int = 0,
                 sigma_psi: float = 0.0, psi_flip: bool = True, split: int = 0, groups: dict | None = None,
                 sigma_rot: float = 0.0, rot0=None, rot_ops=None, scales=None, extra: dict | None = None):
    """Exhaustive search of one batch of particles: every candidate rotation Mp @ G (Gm) with every origin offset of the
    grid og (Ng, 3; Å, subtomogram frame, about the current origin), all tilts scored together; limit_a > 0: only
    origins within limit_a of off0 (the batch's starting origins, (nb, 3)), so repeated searches do not walk away from
    the pick. The cross term over the origins comes from one inverse FFT per image and rotation (the band of conj(x) P
    / sigma2 placed on a bp-sized grid:
    the correlation as a function of the image shift, sampled bilinearly at each origin's projected shift
    -[A_t Ms o]_xy), so its cost hardly grows with the number of origins. Score = refine()'s (half the
    log-likelihood: cross - |P|^2 w^2 / 2, over sigma2, half weight on the kx = 0 column) + the tilt and psi priors and
    sigma_rot > 0: the rot prior about the batch's start poses rot0 ((nb, 3, 3), as off0; rot_change with the symmetry
    copies rot_ops).
    The rotations are scored in chunks (chunk; 0: as many as fit in memory, _global_chunk), keeping each particle's best
    so far; the best pose's projections are made once more at the end. Ties keep the earliest candidate, as one pass.
    split > 0 (helical polarity): the candidates before index split and those from it on are two groups (the two
    polarities of a filament segment's axis); groups (a dict) is filled with each group's best: ll (2, nb), Mp (2, nb,
    3, 3), o (2, nb, 3) - so that a filament's segments can vote on its polarity before each takes its best pose.
    scales (nb,): the particles' amplitudes a_p (refine particle_scale): score a_p cross - a_p^2 |P|^2 w^2 / 2, models
    a_p w^2 P; extra (a dict): filled with mdl0, the unit models P e (m, F) at the best poses (the scale fit's).
    Returns (Mp_new (nb, 3, 3), o_new (nb, 3), moved (nb,) bool, mdl (m, F) the model of every image at its best pose,
    x (m, F), w (m, F))."""
    nb = p1 - p0
    i0, i1 = int(S.start[p0]), int(S.start[p1])
    m = i1 - i0
    lp = (S.pid[i0:i1] - p0).to(dev)
    x = S.spectra(i0, i1, dev, b).flatten(1)[:, bix]                          # (m, F)
    w = S.weights(i0, i1, dev, b).flatten(1)[:, bix]
    F = x.shape[1]
    G = len(Gm)
    Ng = og.shape[0]
    Mp0 = S.Mp[p0:p1].to(dev)
    Ms_b = S.Ms[p0:p1].to(dev)
    At = S.At[i0:i1].to(dev)
    t = S.shifts(i0, i1, dev)
    e = torch.exp(-1j * ph * (fxb[None] * t[:, 0, None] + fyb[None] * t[:, 1, None]))   # (m, F) current shifts
    pix = ((torch.round(fyb).long() % bp) * (bp // 2 + 1) + torch.round(fxb).long())
    D = -(At @ Ms_b[lp])[:, :2, :]                                            # (m, 2, 3): origin (Å) -> image shift
    d = D @ og.T                                                              # (m, 2, Ng) Å
    u = -d / (S.box_a / bp)                                                   # grid position of each shift (x, y)
    u0 = torch.floor(u)
    fr = u - u0
    u0 = u0.long()
    xe = x.conj() * e * isig_full
    w2 = w * w * isig_full * hw
    w2r = w2.repeat_interleave(2, dim=1)[:, :, None]                          # (m, 2F, 1): real, imaginary
    far = None
    if limit_a > 0 and off0 is not None:
        far = (S.off[p0:p1].to(dev)[:, None] + og[None] - off0.to(dev)[:, None]).norm(dim=-1) > limit_a + 1e-3
        far[:, 0] = False                                                     # (the current origin stays possible)
    tp = S.tilt_prior[p0:p1].to(dev)[:, None] if sigma_tilt > 0 else None
    pp = S.psi_prior[p0:p1].to(dev)[:, None] if sigma_psi > 0 else None
    rp = rot0.to(dev)[:, None] if sigma_rot > 0 and rot0 is not None else None
    win = _shift_window(fxb, fyb, u0, bp)
    ai_ = None if scales is None else torch.as_tensor(scales, dtype=torch.float32).to(dev)[lp]     # (m,)
    cg = int(chunk) if chunk and chunk > 0 else _global_chunk(m, F, bp, Ng, dev, win=win)
    best_ll = torch.full((nb,), -float("inf"), device=dev)
    best_idx = torch.zeros(nb, dtype=torch.long, device=dev)
    grp_ll = torch.full((2, nb), -float("inf"), device=dev) if split > 0 else None
    grp_idx = torch.zeros((2, nb), dtype=torch.long, device=dev) if split > 0 else None
    for g0 in range(0, G, cg):
        Gc = Gm[g0:g0 + cg]
        Gn = len(Gc)
        Mc = Mp0[:, None] @ Gc[None]                                          # (nb, Gn, 3, 3) candidate Mp
        C = At[:, None] @ (Ms_b[:, None] @ Mc)[lp]                            # (m, Gn, 3, 3)
        P = ref.project(C.reshape(-1, 3, 3), band).reshape(m, Gn, F)
        del C
        # |P|^2 w^2 / sigma2: one square and one batched GEMM over the interleaved real and imaginary parts
        pw = torch.bmm(torch.view_as_real(P).reshape(m, Gn, 2 * F).square(), w2r)[..., 0]     # (m, Gn)
        # cross term at every image shift: f(n) = sum over the whole plane of H(k) e^{2 pi i k n / bp}; the score's
        # half spectrum with half weight on kx = 0 is half of that sum
        if win is not None:      # only the shifts the origins reach: f on that window by two small DFTs (GEMMs)
            f, _, nw = _window_correlation(P, win, xe)
            f = f.reshape(m, Gn, nw * nw)
            del P
        else:
            grid = torch.zeros((m * Gn, bp * (bp // 2 + 1)), dtype=torch.complex64, device=dev)
            grid[:, pix] = (xe[:, None, :] * P).reshape(m * Gn, F)
            del P
            f = torch.fft.irfft2(grid.reshape(m * Gn, bp, bp // 2 + 1), s=(bp, bp), norm="forward").reshape(m, Gn, bp * bp)
            del grid
        cross = _sample_origins(f, u0, fr, bp, win)
        del f
        if ai_ is not None:
            ll = torch.zeros((nb, Gn, Ng), device=dev).index_add_(
                0, lp, 0.5 * cross * ai_[:, None, None] - 0.5 * (ai_ * ai_)[:, None, None] * pw[..., None])
        else:
            ll = torch.zeros((nb, Gn, Ng), device=dev).index_add_(0, lp, 0.5 * cross - 0.5 * pw[..., None])
        del cross, pw
        if tp is not None:
            dt = _tilt_deg(Mc) - tp
            ll = ll + tilt_log_prior(dt, sigma_tilt).nan_to_num(0)[..., None]
        if pp is not None:
            ll = ll + psi_log_prior(_psi_deg(Mc) - pp, sigma_psi, psi_flip).nan_to_num(0)[..., None]
        if rp is not None:
            ll = ll + rot_log_prior(rot_change(rp, Mc, rot_ops), sigma_rot).nan_to_num(0)[..., None]
        if far is not None:
            ll = ll.masked_fill(far[:, None, :], -float("inf"))
        v, k = ll.reshape(nb, -1).max(1)
        better = v > best_ll                                                  # strict: an earlier chunk keeps a tie
        best_ll = torch.where(better, v, best_ll)
        best_idx = torch.where(better, k + g0 * Ng, best_idx)
        if grp_ll is not None:                                                # each polarity group's best too
            gid = torch.arange(g0, g0 + Gn, device=dev) >= split
            for g_ in (0, 1):
                sel_ = torch.nonzero(gid == bool(g_)).squeeze(1)
                if not len(sel_):
                    continue
                vg, kg = ll[:, sel_].reshape(nb, -1).max(1)
                jg = sel_[kg // Ng] + g0
                bg = vg > grp_ll[g_]
                grp_ll[g_] = torch.where(bg, vg, grp_ll[g_])
                grp_idx[g_] = torch.where(bg, jg * Ng + kg % Ng, grp_idx[g_])
        del ll, Mc
    bj, bs = best_idx // Ng, best_idx % Ng
    Mp_new = Mp0 @ Gm[bj]
    o_new = S.off[p0:p1].to(dev) + og[bs]
    Cb = At @ (Ms_b @ Mp_new)[lp]                                             # (m, 3, 3) the best pose of each image
    Pb = ref.project(Cb, band).reshape(m, F)
    db = (D @ og[bs][lp][:, :, None])[..., 0]                                 # (m, 2) the best origin's image shift
    Eb = torch.exp(-1j * ph * (fxb[None] * db[:, 0, None] + fyb[None] * db[:, 1, None]))
    mdl = w * w * Pb * e * Eb
    if ai_ is not None:
        mdl = mdl * ai_[:, None]
    if extra is not None:
        extra["mdl0"] = Pb * e * Eb
    moved = (bj != 0) | (og[bs].norm(dim=1) > 1e-6)
    if grp_ll is not None and groups is not None:
        gj, gs = grp_idx // Ng, grp_idx % Ng
        groups.update(ll=grp_ll, Mp=torch.stack([Mp0 @ Gm[gj[g_]] for g_ in (0, 1)]),
                      o=torch.stack([S.off[p0:p1].to(dev) + og[gs[g_]] for g_ in (0, 1)]))
    return Mp_new, o_new, moved, mdl, x, w


# ------------------------------------------------------------------------------------------------ helical
# Helical subtomogram averaging (refine(helical=HelicalRefine), TomoRefine3D / TomoReconstructParticle helical_*): the
# map's z axis is the helical axis (filament picks: Ms Mp e_z along the traced filament), as in the single-particle
# helical refinement (helical.py), whose pieces are used unchanged: the screw imposed on each half map in real space
# (symmetrize_reported), the cylinder masks (helical_masks), the per-half rise / twist search (refine_symmetry) within
# the run's bounds (HelicalRefine.bounds), the per-filament polarity vote (filament_polarity) and the joined first
# iterations from a featureless start (HelicalRefine.lock_iters). The axial wrap is the 3D form of wrap_axial: with
# V(Rz(twist) r + rise e_z) = V(r), the poses (Mp, o) and (Mp Rz(k twist), o - k rise a), a = Mp e_z the axis in the
# subtomogram frame, give the same particle for every integer k (checked by projection in tests/test_tomo_helical.py:
# the other sign of the twist there correlates 0.70 at k = 1).
def helical_wrap(Mp: torch.Tensor, off: torch.Tensor, off0: torch.Tensor, half: torch.Tensor, halves_sym):
    """Origins wrapped along the helical axis into +-rise / 2 of their start: k = round(((o - o0) . a) / rise),
    o <- o - k rise a, Mp <- Mp Rz(k twist) (a = Mp e_z; each half with its own (rise, twist)). Returns (Mp, off, k)."""
    from .helical import _rz
    a = Mp[:, :, 2]
    # (one lookup by half set: a Python loop over every particle was 0.58 s an iteration at 300,000 particles)
    hv = torch.as_tensor(half).long().cpu()
    rise = torch.tensor([float(r_) for r_, _ in halves_sym], dtype=off.dtype)[hv]
    twist = torch.tensor([float(w_) for _, w_ in halves_sym], dtype=off.dtype)[hv]
    k = torch.round(((off - off0) * a).sum(1) / rise)
    return Mp @ _rz(k * twist).to(Mp.dtype), off - (k * rise)[:, None] * a, k


def record_symmetry(halves_sym) -> tuple[float, float]:
    """The (rise, twist) a helical refinement's record states beside the halves' own: between the two (the twists on
    the circle, helical.mean_symmetry - the plain mean of 179.95 and -179.75 deg is 0.1 deg, a screw nobody refined);
    one entry: it."""
    from .helical import mean_symmetry
    hs = [(float(r_), float(w_)) for r_, w_ in halves_sym]
    r, w = mean_symmetry(hs) if len(hs) == 2 else hs[0]
    return float(r), float(w)


def helical_impose(vols, hel, apix: float, search: bool = False, joined: bool = False, final: bool = False,
                   log=print) -> list:
    """The screw symmetry imposed on both half Volumes (solved), each with its own (rise, twist) in
    hel.halves_sym; search: those refined first (refine_symmetry within hel.bounds()) - on the mean of the halves while
    they are joined (both given the result), else each on its own unsymmetrised map. final: the reported maps'
    oversampling (helical.SLAB_UP_FINAL). Returns the searches' results (empty without search)."""
    from . import helical as hx
    out = []
    rb, tb = hel.bounds()
    # the score over the central z_percentage only: a subtomogram's density fades towards the box's ends (the circle the
    # tilt images are cropped to makes a spherical envelope), and lags reaching there biased the rise (synthetic 1-start
    # tube at the true poses, true 7.0 Å / 30°: z fraction 0.9 found 7.27 / 7.12 Å in the two halves, 0.3 7.01 / 7.01 Å;
    # the twist within 0.01° either way)
    kw = dict(rise_bounds=rb, twist_bounds=tb, z_fraction=min(0.9, max(hel.z_percentage, 0.1)))
    if search and joined:
        r_ = 0.5 * (vols[0].real() + vols[1].real())
        rs = hx.refine_symmetry(r_, apix, *hx.mean_symmetry(hel.halves_sym), hel.sym, hel.inner_a,
                                hel.outer_a or None, hel.search_rise_frac, hel.search_twist_deg, **kw)
        hel.halves_sym = [(rs["rise_a"], rs["twist_deg"])] * 2
        out = [rs, dict(rs, seconds=0.0)]               # (the second half: the same result, its scores too)
        del r_
    for h, v in enumerate(vols):
        r_ = v.real()
        if search and not joined:
            rs = hx.refine_symmetry(r_, apix, *hel.halves_sym[h], hel.sym, hel.inner_a, hel.outer_a or None,
                                    hel.search_rise_frac, hel.search_twist_deg, **kw)
            hel.halves_sym[h] = (rs["rise_a"], rs["twist_deg"])
            out.append(rs)
        ax = hel.dihedral_axes[h] if final and hel.dihedral_axes[h] is not None else "find"
        v.set_real(hx.symmetrize_reported(r_, apix, *hel.halves_sym[h], hel.sym, hel.z_percentage, final=final,
                                          log=None, outer_a=None, dihedral_axis=ax))
        if hx.symmetrize_helical.last_dihedral_axis is not None:
            hel.dihedral_axes[h] = hx.symmetrize_helical.last_dihedral_axis
        del r_
    if search:
        (r1, w1), (r2, w2) = hel.halves_sym
        at = sorted(set(out[0].get("at_bound", [])) | set(out[1].get("at_bound", [])))
        hel.last_scores = [dict(score=round(float(r_["score"]), 5), score_start=round(float(r_["score_start"]), 5))
                           for r_ in out]
        hel.bound_recent = (list(hel.bound_recent or []) + [at])[-hx.AT_BOUND_LAST:]
        hel.at_bound = sorted(set().union(*map(set, hel.bound_recent)))
        log(f"[tomo helical] symmetry {'of the joined halves' if joined else 'per half'}: rise {r1:.4f} / {r2:.4f} Å, "
            f"twist {w1:.4f} / {w2:.4f}° (bounds {rb[0]:.3f} - {rb[1]:.3f} Å, {tb[0]:.2f} - {tb[1]:.2f}°)"
            + (f"; at the bound: {', '.join(at)}" if at else ""))
    return out


def helical_polarity(S: TomoSet, groups: dict, Mp_ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Each filament's polarity from its segments' global-search scores (helical.filament_polarity: the sign of the
    summed per-segment differences between the best pose along the start's axis direction and the best against it,
    ties by count); every segment then takes its best pose of that polarity. groups: refine()'s gathered
    _global_best groups (ll (2, n), Mp (2, n, 3, 3), o (2, n, 3), host); Mp_ref (n, 3, 3): the start's poses (their
    axis Mp_ref e_z is +1). Particles of no object (-1) are filaments of one segment. Returns (Mp, off, info)."""
    from .helical import filament_polarity
    n = S.n
    a0 = Mp_ref[:, :, 2]
    pol_g = torch.stack([torch.where((groups["Mp"][g][:, :, 2] * a0).sum(1) >= 0, 1, -1) for g in (0, 1)])   # (2, n)
    ll = groups["ll"]
    own = torch.where(ll[1] > ll[0], 1, 0)                                    # each segment's own best group
    pol = pol_g[own, torch.arange(n)]
    ev = torch.where(pol_g[0] > 0, ll[0] - ll[1], ll[1] - ll[0])              # for +1 over -1
    obj = np.asarray(getattr(S, "obj", np.full(n, -1)), np.int64)
    # (series, object, half): a filament split between the half sets votes once per half - no decision of one half
    # set uses the other's images
    key = np.stack([np.asarray(S.ts, np.int64), np.where(obj >= 0, obj, -1 - np.arange(n)),
                    np.asarray(S.half.cpu() if torch.is_tensor(S.half) else S.half, np.int64)], 1)
    fil = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
    target = torch.as_tensor(filament_polarity(pol.numpy(), fil, ev.numpy()))
    g = torch.where(pol_g[0] == target, 0, 1)
    ar = torch.arange(n)
    nf = int(len(np.unique(fil)))
    turned = int((g != own).sum())
    return groups["Mp"][g, ar].clone(), groups["o"][g, ar].clone(), dict(
        filaments=nf, turned=turned, reversed_filaments=int(len(np.unique(fil[(target < 0).numpy()]))))


# ------------------------------------------------------------------------------------------------ particle scales
SCALE_RANGE = (0.2, 5.0)     # particle_scales: the range a scale is clipped to (Refine3D particle_scale's)
SCALE_TAU_MIN = 0.02         # ... the least spread of the true scales the shrinkage assumes (sd about 1)
PWEIGHT_CENTRE_Z = -1.0      # particle_weights: the robust z of the fit (within its series and half set) at weight 0.5
PWEIGHT_AT_MEDIAN = 0.95     # ... the weight at the median fit (z = 0); z = -2 then has 1 - this (0.05)
PWEIGHT_MIN_GROUP = 10       # ... a series' particles of one half set fewer than this: the half set's statistics


def particle_scales(num, den, half) -> tuple[torch.Tensor, dict]:
    """Per-particle amplitude scales from the scale fit's sums (refine particle_scale; the model of particle p's tilt
    image t is a_p w_t^2 P_t, one a_p for all its tilts): the least-squares scale num / den, num = sum over its tilts
    and the alignment band of Re(conj(x) e P) / sigma2, den = sum w^2 |P|^2 / sigma2 (half plane, half weight on
    kx = 0: the score's terms, the score being half the log-likelihood, so the fit's variance is 1 / (2 den)). Per
    half set on its own (gold standard: the sums are taken against the half's own reference - with refine's
    join_halves_a only at finer shells than it, where the references are the halves' own; while a helical
    refinement's halves are locked they are one map, as its validation record says): divided by the half's
    median (median 1), then shrunk toward 1 by the normal-normal posterior mean 1 + (a - 1) tau^2 / (tau^2 + v), v the
    fit's variance (few or noisy tilts: large v, a near 1), tau^2 the spread of the true scales (robust variance of
    the fits less their median v, at least SCALE_TAU_MIN^2); then clipped to SCALE_RANGE. A particle without a finite
    fit (den 0) reads 1. Returns ((n,) float32 host, info: p05 / median / p95, clipped_share, tau per half)."""
    num = np.asarray(torch.as_tensor(num).cpu().double().numpy(), np.float64)
    den = np.asarray(torch.as_tensor(den).cpu().double().numpy(), np.float64)
    hv = np.asarray(torch.as_tensor(half).cpu().numpy())
    n = len(num)
    a = np.ones(n, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = num / den
    ok = np.isfinite(raw) & (den > 0)
    tau = []
    for h in (0, 1):
        k = ok & (hv == h)
        if k.sum() < 2:
            tau.append(None)
            continue
        med = float(np.median(raw[k]))
        if not med > 0:                      # (no positive signal in this half: its scales stay 1)
            tau.append(None)
            continue
        r = raw[k] / med
        v = 1.0 / (2.0 * den[k] * med * med)
        mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        t2 = max(mad * mad - float(np.median(v)), SCALE_TAU_MIN ** 2)
        a[k] = 1.0 + (r - 1.0) * t2 / (t2 + v)
        tau.append(round(math.sqrt(t2), 4))
    lo, hi = SCALE_RANGE
    clipped = (a < lo) | (a > hi)
    a = np.clip(a, lo, hi)
    q = np.percentile(a, [5, 50, 95]) if n else np.ones(3)
    return torch.as_tensor(a, dtype=torch.float32), dict(
        p05=round(float(q[0]), 4), median=round(float(q[1]), 4), p95=round(float(q[2]), 4),
        clipped_share=round(float(clipped.mean()) if n else 0.0, 4), not_fitted=int((~ok).sum()), tau=tau)


def particle_weights(fit, ts, half) -> tuple[torch.Tensor, dict]:
    """Soft per-particle reconstruction weights (refine particle_weight "fit"), the soft form of drop_frac: within each
    tilt series and half set (fewer than PWEIGHT_MIN_GROUP particles there: the half set's statistics), the robust z of
    each particle's fit (normalised correlation with its model at its best pose in the alignment band: drop_frac's
    measure), z = (fit - median) / (1.4826 MAD), mapped by the logistic o = 1 / (1 + exp(-(z - PWEIGHT_CENTRE_Z) / s)),
    s such that the median fit has PWEIGHT_AT_MEDIAN: 0.5 one robust sd below the median, 0.95 at it, 0.05 two below.
    Above the median nothing is weighted up. Each half from its own fits only. Returns ((n,) float32 host, info)."""
    fit = np.asarray(fit, np.float64)
    ts = np.asarray(ts)
    hv = np.asarray(torch.as_tensor(half).cpu().numpy())
    w = np.ones(len(fit), np.float64)
    s_ = -PWEIGHT_CENTRE_Z / math.log(PWEIGHT_AT_MEDIAN / (1 - PWEIGHT_AT_MEDIAN))

    def stats(v):
        v = v[np.isfinite(v)]
        if not len(v):
            return None
        m = float(np.median(v))
        d = 1.4826 * float(np.median(np.abs(v - m)))
        return (m, d) if d > 0 else None
    for h in (0, 1):
        kh = hv == h
        whole = stats(fit[kh])
        for t in np.unique(ts[kh]):
            k = kh & (ts == t)
            st = stats(fit[k]) if k.sum() >= PWEIGHT_MIN_GROUP else whole
            if st is None:
                continue
            z = (fit[k] - st[0]) / st[1]
            w[k] = np.where(np.isfinite(z), 1.0 / (1.0 + np.exp(-(z - PWEIGHT_CENTRE_Z) / s_)), 0.0)
    rule = (f"logistic of the fit's robust z within each tilt series and half set: 0.5 at z {PWEIGHT_CENTRE_Z:g}, "
            f"{PWEIGHT_AT_MEDIAN:g} at the median")
    return torch.as_tensor(w, dtype=torch.float32), dict(
        mean=round(float(w.mean()) if len(w) else 1.0, 4), below_half=round(float((w < 0.5).mean()) if len(w) else 0.0, 4),
        p05=round(float(np.percentile(w, 5)) if len(w) else 1.0, 4), rule=rule)


# ------------------------------------------------------------------------------------------------ per-tilt fits
def own_half_references(project, job, S: TomoSet, b: int, dev, apix: float | None = None, pad: int = 2):
    """A refinement's half maps (half1_unfil / half2_unfil at box b) in its mask, each times sqrt(2 FSC / (1 + FSC)):
    the references of the per-tilt fits (TomoCtfRefine, TomoPolish), each particle against its own half's (gold
    standard); apix: their pixel size (default: the stacks' box at b). Returns ([Volume, Volume], fsc)."""
    h1, h2, mask = half_maps_at(project, job, S, b, dev, apix)
    return references_from_halves(h1, h2, mask, dev, pad)


def references_from_halves(h1: torch.Tensor, h2: torch.Tensor, mask: torch.Tensor, dev, pad: int = 2) -> tuple:
    """own_half_references' references from two real half maps and a mask (b^3): each in the mask times
    sqrt(2 FSC / (1 + FSC)). Returns ([Volume, Volume], fsc)."""
    b = int(h1.shape[-1])
    h1, h2, mask = h1.to(dev), h2.to(dev), mask.to(dev)
    f = ab.fsc_maps(h1 * mask, h2 * mask)
    wf = torch.sqrt((2 * f / (1 + f)).clamp(0, 1).nan_to_num(0))
    refs = []
    for h in (h1, h2):
        V = ab.Volume(b, dev, pad=pad, grid_correct=True, spectrum=False)
        V.cl = gpu.sm80_or_newer(dev)
        V.set_real(h * mask)
        V.filter_shells(wf)
        refs.append(V)
    return refs, f


def half_maps_at(project, job, S: TomoSet, b: int, dev, apix: float | None = None) -> tuple:
    """A refinement's half1_unfil / half2_unfil and mask (clamped to 0..1) at box b (pixel size apix, default the
    stacks' box at b)."""
    from .maputil import read_mrc
    from .jobs import map_to_box
    job = project.job(job)
    if job.type not in POSE_JOBS:
        raise ValueError(f"{job.name}: needs a TomoRefine3D / TomoReconstructParticle job (its half maps and poses)")
    maps = []
    for name in ("half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc"):
        p = job.find(name)
        if p is None:
            raise ValueError(f"{job.name} has no {name}")
        v_, ap_ = read_mrc(p)
        maps.append(map_to_box(v_, ap_, b, apix or S.box_a / b).to(dev))
    return maps[0], maps[1], maps[2].clamp(0, 1)


def half_offset_a(h1: torch.Tensor, h2: torch.Tensor, mask: torch.Tensor, apix: float) -> np.ndarray:
    """Translation (x, y, z Å of the map frame) of half map h2 against h1 (h2(r) = h1(r - d)): the peak of their
    cross-correlation in the mask, sub-pixel by a parabola along each axis. Gold-standard halves drift apart as a
    whole on small sets (each half its own gauge): the fits that compare images with the OTHER half map
    (TomoCtfRefine dose_bfactor) register it first."""
    a = gpu.exact(h1 * mask)
    c = gpu.exact(h2 * mask)
    cc = torch.fft.irfftn(torch.conj(torch.fft.rfftn(a)) * torch.fft.rfftn(c), s=a.shape)
    n = a.shape
    i = np.unravel_index(int(cc.argmax()), n)
    d = []
    for ax in range(3):                                          # (z, y, x) array axes
        idx = list(i)
        v = []
        for o in (-1, 0, 1):
            idx[ax] = (i[ax] + o) % n[ax]
            v.append(float(cc[tuple(idx)]))
        den = v[0] - 2 * v[1] + v[2]
        sub = 0.5 * (v[0] - v[2]) / den if den < 0 else 0.0
        k = i[ax] if i[ax] <= n[ax] // 2 else i[ax] - n[ax]
        d.append((k + float(np.clip(sub, -0.5, 0.5))) * apix)
    return np.array([d[2], d[1], d[0]])


def band_of(b: int, box_a: float, lo_a: float, hi_a: float, dev) -> torch.Tensor:
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    return (kr >= max(1.0, box_a / max(lo_a, 1e-6))) & (kr <= min(b / 2 - 1, box_a / hi_a))


def refined_positions(S: TomoSet) -> np.ndarray:
    """Particle centres X - Ms o (n, 3) Å in the alignment frame."""
    P = S.tp.particles
    X = np.c_[P["x_a"], P["y_a"], P["z_a"]][S.index].astype(np.float64)
    return X - np.einsum("nij,nj->ni", S.Ms.double().numpy(), S.off.double().numpy())
AXIS_MAX_DEG = 8.0       # an axis fit tilting the map more than this is not applied (warned): not a small correction
AXIS_MAX_FRAC = 0.25     # ... nor one moving it across the axis by more than this x the filament's outer radius
AXIS_MIN_GAIN = 1e-3     # ... nor one raising the symmetry correlation by less than this, or than AXIS_MIN_GAIN_FRAC
AXIS_MIN_GAIN_FRAC = 0.1  # x its shortfall from 1 (1 - cc): a map already on z is not moved by noise (simulated tube:
#                           a screw 2.5 % off moved the axis 3.5 Å for 0.936 -> 0.939 and the map lost 0.03 against the
#                           truth; a true 2° tilt gained 0.947 -> 0.972)
AXIS_AGREE_DEG = 0.5     # the two halves' fitted axes are warned about when their directions differ by more than this
AXIS_AGREE_PX = 1.0      # ... or their positions across the axis by more than this many working pixels


def move_poses(Mp: torch.Tensor, off: torch.Tensor, R: torch.Tensor, c_a: torch.Tensor):
    """The poses for a map moved as out(r) = vol(R r + c) (helical.moved_map; c in Å, (x, y, z)): (Mp R, o - Mp c) -
    the tomographic form of transform_poses (A R, t + (A c)_xy), and of helical_wrap for a screw step (R = Rz(k twist),
    c = k rise e_z). Projections of the moved map at the moved poses are those of the map at the old ones."""
    R = R.to(Mp.dtype).cpu()
    c = c_a.to(off.dtype).cpu()
    return Mp @ R, off - Mp @ c


def fit_helical_axis(maps, hel, apix: float, res_a: float, log=print) -> list[dict]:
    """The helical axis of each map (a list of real maps, one per half; one map: both halves) fitted by align_axis
    (two tilts and two offsets across the axis, coordinate search from the box's z axis, the hand kept) with the screw
    hel.axis_screw or each half's own (hel.halves_sym), on the map Fourier-cropped to a pixel of res_a / 3 and
    low-passed to res_a. Returns per map dict(R, c_a (Å, x y z), tilt_deg, offset_a, cc (fitted), cc_start (the axis
    as it was), applied): out(r) = map(R r + c); not applied when it does not raise the correlation or moves the axis
    by more than AXIS_MAX_DEG / AXIS_MAX_FRAC x the outer radius."""
    from . import helical as hx
    out = []
    b = maps[0].shape[-1]
    box_a = b * apix
    wa = max(apix, res_a / 3.0)
    bw = min(b, max(24, 2 * int(round(0.5 * box_a / wa))))
    aw = box_a / bw
    for h, m in enumerate(maps):
        r, w = hel.axis_screw or hel.halves_sym[min(h, len(hel.halves_sym) - 1)]
        v = fourier_crop(m.float(), bw) if bw < b else m.float()
        eye = torch.eye(3, device=v.device)
        zero = torch.zeros(3, device=v.device)
        vl = hx._lowpass(v, aw, res_a)
        cc0 = float(hx.symmetry_cc(vl, aw, r, w, hel.sym, hel.z_percentage, hel.outer_a or None))
        al = hx.align_axis(v, aw, r, w, hel.sym, hel.outer_a or None, hel.z_percentage, res_a=res_a, log=None,
                           both_hands=False, start=(eye, zero))
        R = al["R"].float()
        c_a = al["c_px"].float() * aw
        n_ = hx.parse_point_group(hel.sym)[0]
        per_ = 360.0 / max(int(n_), 1)
        no_twist = abs(((float(w) + 0.5 * per_) % per_) - 0.5 * per_) < 0.5
        cc_fit = float(al["cc"])
        if no_twist:                 # a screw without twist (a groove alone) holds for any axis position: only the
            c_a = torch.zeros(3, device=R.device)    # tilt fitted, the axis keeps its place (simulated: 36 Å drift)
            cc_fit = float(hx.symmetry_cc(hx.moved_map(vl, R.to(vl.device), torch.zeros(3, device=vl.device)), aw, r, w,
                                          hel.sym, hel.z_percentage, hel.outer_a or None))
        a = R[:, 2]                                       # the old map's axis direction in the new frame's z
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(a[2])))))
        perp = c_a - (c_a @ a) * a                        # the move across the axis
        off_a = float(perp.norm())
        need = max(AXIS_MIN_GAIN, AXIS_MIN_GAIN_FRAC * (1.0 - cc0))
        ok = (cc_fit > cc0 + need and tilt <= AXIS_MAX_DEG
              and off_a <= AXIS_MAX_FRAC * (hel.outer_a or 0.45 * box_a))
        out.append(dict(R=R.cpu(), c_a=c_a.cpu(), tilt_deg=round(tilt, 3), offset_a=round(off_a, 2),
                        tilts_deg=list(al["tilt_deg"]), cc=round(cc_fit, 4), cc_start=round(cc0, 4),
                        offset_fitted=not no_twist,
                        screw=[round(float(r), 5), round(float(w), 5)], applied=bool(ok), work_apix=round(aw, 3)))
    if log:
        for h, q in enumerate(out):
            log(f"[tomo helical] axis of {'the map' if len(out) == 1 else f'half {h + 1}'} with the screw "
                f"{q['screw'][0]:g} Å / {q['screw'][1]:g}°: {q['tilt_deg']:.2f}° off z, {q['offset_a']:.1f} Å across; "
                f"symmetry correlation {q['cc_start']:.3f} -> {q['cc']:.3f}"
                + ("" if q["applied"] else " - not applied"))
    return out


def place_axis(maps, hel, apix: float, res_a: float, log=print, scan: bool = False) -> tuple:
    """The helical axis placed ONCE for both half sets: each half map's axis is fitted (fit_helical_axis) and kept in
    the record only; the move applied to both halves - or to neither - is the fit of their mean map (one map: its fit),
    so the halves stay in one frame and share only these four low-resolution parameters, as they share a start.
    scan: hypotheses are compared on the result, so the job's own screw may not place the axis (every hypothesis would
    be judged on H0's axis): only helical_axis_screw does; without it nothing is fitted. Returns (fit applied or None,
    record, warnings)."""
    ws = []
    if scan and not hel.axis_screw:
        w = ("the helical axis is not fitted: hypotheses are compared on it, and placing it with the job's own rise / "
             "twist would favour that hypothesis - give helical_axis_screw (a screw every hypothesis shares, e.g. the "
             "groove alone \"pitch / 0\") to fit it, or put the axis on z beforehand")
        return None, dict(applied=False, placement="not fitted (hypotheses compared without helical_axis_screw)"), [w]
    who = (f"helical_axis_screw {hel.axis_screw[0]:g} Å / {hel.axis_screw[1]:g}°" if hel.axis_screw else
           "the job's own rise / twist (each half's for its fit, their mean for the shared one)")
    per = fit_helical_axis(maps, hel, apix, res_a, log=log) if len(maps) == 2 else []
    if len(maps) == 2:
        if hel.axis_screw is None:                  # the mean map with the halves' mean screw
            from .helical import mean_symmetry
            saved = hel.halves_sym
            hel.halves_sym = [mean_symmetry(saved)] * 2
        com = fit_helical_axis([0.5 * (maps[0] + maps[1])], hel, apix, res_a, log=log)[0]
        if hel.axis_screw is None:
            hel.halves_sym = saved
    else:
        com = fit_helical_axis(maps, hel, apix, res_a, log=log)[0]
    aw = com["work_apix"]
    if not com["applied"] and com["tilt_deg"] > AXIS_MAX_DEG:
        ws.append(f"the helical axis fitted {com['tilt_deg']:.1f}° off z and {com['offset_a']:.0f} Å across it - beyond "
                  f"{AXIS_MAX_DEG:g}° / {AXIS_MAX_FRAC:g} of the radius, not applied to either half: put the map's "
                  "axis on z first (a Helical symmetry job on the map)")
    if per:
        a1, a2 = per[0]["R"][:, 2], per[1]["R"][:, 2]
        d = math.degrees(math.acos(max(-1.0, min(1.0, float(a1 @ a2)))))
        dc = float((per[0]["c_a"] - per[1]["c_a"]).norm())
        if d > AXIS_AGREE_DEG or dc > AXIS_AGREE_PX * aw:
            ws.append(f"the two half maps' own helical axes differ by {d:.2f}° and {dc:.1f} Å (the axis of their mean "
                      + ("was applied to both" if com["applied"] else "was not applied") + "): the axis is not well "
                      "defined by these data or by this screw")
    rec = dict(applied=bool(com["applied"]), placement=who, shared=_fit_record(com),
               per_half=[_fit_record(q) for q in per])
    return (com if com["applied"] else None), rec, ws


def _fit_record(q: dict) -> dict:
    """An axis fit for a summary (no tensors)."""
    return {k: v for k, v in q.items() if k not in ("R", "c_a")} | dict(axis=[round(float(x), 5) for x in q["R"][:, 2]],
                                                                       shift_a=[round(float(x), 2) for x in q["c_a"]])


def apply_axis(S, fit: dict) -> None:
    """Every particle's pose (both half sets) moved by one axis fit (move_poses)."""
    Mp, off = move_poses(S.Mp, S.off, fit["R"], fit["c_a"])
    S.Mp, S.off = Mp.to(S.Mp.dtype), off.to(S.off.dtype)


def _note_axis(hel, rec, ws, log) -> None:
    hel.axis_record = rec
    for w_ in ws:
        hel.warnings.append(w_)
        log(f"[tomo helical] warning: {w_}")
    sh = rec.get("shared") or {}
    if sh and sh.get("cc", 1.0) < START_CC_WARN:      # (after the fit)
        w_ = (f"the starting map agrees poorly with its own screw-symmetrised copy on its fitted axis (cc "
              f"{sh['cc']:.2f} < {START_CC_WARN}): the rise / twist may not be its symmetry")
        hel.warnings.append(w_)
        log(f"[tomo helical] warning: {w_}")
START_CC_WARN = 0.5          # a helical start map whose screw-symmetrised copy correlates less is warned about


def fourier_crop(v: torch.Tensor, b_new: int) -> torch.Tensor:
    """A cubic map Fourier-cropped to b_new (same field of view, pixel b / b_new times larger; exact downsampling)."""
    b = v.shape[-1]
    if b_new >= b:
        return v
    F_ = torch.fft.fftshift(torch.fft.fftn(v), dim=(0, 1, 2))
    lo = b // 2 - b_new // 2
    F_ = F_[lo:lo + b_new, lo:lo + b_new, lo:lo + b_new]
    return torch.fft.ifftn(torch.fft.ifftshift(F_, dim=(0, 1, 2))).real * (b_new / b) ** 3
