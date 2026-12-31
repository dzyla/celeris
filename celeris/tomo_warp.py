# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-tilt image warp and per-image shifts for tilt-series particles (the bridge from TomoRefine3D's local motion and
TomoPolish's fields to a re-extraction at the corrected positions).

Image warp: in tilt t the particle at tilt-image pixel (x, y) is displaced by d_t(x, y) (Å) from where the alignment
puts it; d_t is a smooth field over the tilt image, independent per tilt: a tensor-product natural cubic spline
through nx x ny control values on a uniform grid spanning the image (n = 1: one shift; n = 2: bilinear; n = 3: a
cubic with a bend; Warp's per-tilt image grid, GridMovement, is the same kind of field - M's is 6 x 4). A grid is an
int n (n x n) or a pair (nx, ny), nx nodes along the image's x, at most MAX_NODES per axis; TomoPolish fits square
grids up to MAX_GRID, TomoImport's alignment_grids stores M's own node counts. Stored in the tilt series as columns:

    warp_n                       control nodes along x per tilt (0: none)
    warp_m                       control nodes along y (0 or no column: warp_n, a square grid - every job written
                                 before non-square grids)
    warp_x0.., warp_y0..         control values (Å), row-major (y, x), mean zero over the nodes - the field's constant
                                 part lives in the tilt's alignment shift (x_shift_a, y_shift_a), so tomograms see it;
                                 as many columns as the largest grid needs (9 for 3 x 3)

TomoExtract cuts each particle at [A_t X]_xy + s_t + d_t(x, y) (+ the picks' own per-image shifts: TomoRefine3D's
ishifts/, `image_shifts`), so the CTF x dose weight is applied about the corrected centre before the crop.

Fit (`fit_field`): per tilt, the particles' uncropped spectra x on a band against their own half maps' projections m
times w = CTF x dose (TomoPolish cuts them; tomo_ctfrefine.tilt_particles), as the Gaussian log-likelihood with one
amplitude a per tilt: 2 a sum_p C_p(d_p) - a^2 sum_p P_p, C_p(d) = Re sum_k G_pk exp(-2 pi i k.d) with
G = hw conj(x) w m / s2, P = sum hw |w m|^2 / s2 (hw: the half plane's weight). Displacements enter as exact phase
ramps on the band (no re-cutting in the optimiser), a in closed form (profile likelihood (sum C)^2 / sum P), the
control values by L-BFGS with a Gaussian prior on their spread about their mean (sigma_a). Grids 1 -> 2 -> 3 are
fitted on 80 % of the particles (both half sets) and a finer grid kept only when the other 20 % gain likelihood;
the chosen grid is then fitted on all.

Joint defocus (TomoPolish `joint_defocus`): the tilt's defocus changed by dz with the field (and rotation) in one fit
(Warp/M fit them together; TomoCtfRefine fits defocus alone, at the positions it is given): the CTF sin(chi) at
chi + pi lambda dz s^2 is w cos(pi lambda dz s^2) + q sin(..) with q the CTF a quarter period on, so the terms are G
and Gq = hw conj(x) q m / s2 and the power's parts per particle in bins of s^2; dz is kept when held-out particles gain.

Tilt rotation (`fit_field(rotate=True)`, TomoPolish `tilt_rotation`): the tilt's matrix turned by a small rotation,
A_t' = R(w) A_t, moves a particle at Y = A_t X (Å, the tilted frame: Y_z its depth along the beam) by
[w x Y]_xy = (w_y Y_z - w_z Y_y, w_z Y_x - w_x Y_z): w_x, w_y move particles in proportion to their depth, which no
field over the tilt image can do (a tilt-angle error, an x tilt), w_z turns the image about its centre. w (3, rad)
is fitted with the chosen field under a Gaussian prior (sigma_w) and kept when the held-out particles gain.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from . import gpu

MAX_GRID = 3            # TomoPolish's own fits: square grids 1 .. MAX_GRID (its held-out ladder)
MAX_NODES = 8           # any stored grid: at most this many nodes per axis
WX = [f"warp_x{j}" for j in range(MAX_NODES * MAX_NODES)]
WY = [f"warp_y{j}" for j in range(MAX_NODES * MAX_NODES)]


def grid_dims(n) -> tuple[int, int]:
    """(nx, ny) of a grid given as n (n x n) or (nx, ny)."""
    if isinstance(n, (tuple, list, np.ndarray)):
        return int(n[0]), int(n[1])
    return int(n), int(n)


def grid_of(nx: int, ny: int):
    """The grid (nx, ny) as stored in a field: an int for a square one (every field before non-square grids)."""
    return int(nx) if int(nx) == int(ny) else (int(nx), int(ny))


def grid_size(n) -> int:
    nx, ny = grid_dims(n)
    return nx * ny


def parse_dims(spec) -> tuple[int, int]:
    """(nx, ny) of "6x4" / "6 x 4" / "3" / 3 / (6, 4); ValueError outside 1 .. MAX_NODES."""
    if isinstance(spec, str):
        parts = [p for p in spec.lower().replace("×", "x").replace(" ", "").split("x") if p]
        if len(parts) not in (1, 2) or not all(p.isdigit() for p in parts):
            raise ValueError(f"warp grid {spec!r}: nodes as 'NX x NY' (e.g. 6x4) or one number")
        nx, ny = int(parts[0]), int(parts[-1])
    else:
        nx, ny = grid_dims(spec)
    if not (1 <= nx <= MAX_NODES and 1 <= ny <= MAX_NODES):
        raise ValueError(f"warp grid {nx} x {ny}: 1 to {MAX_NODES} nodes per axis")
    return nx, ny


AUTO_LONG_NODES = 6     # warp_grid "auto": nodes along the tilt image's longer side (M's 6 x 4 on 4 k x 6 k images)


def grid_label(n) -> str:
    """"3" for a square grid, "6x4" for nx x ny."""
    nx, ny = grid_dims(n)
    return str(nx) if nx == ny else f"{nx}x{ny}"


def max_dims(spec, shape: tuple) -> tuple[int, int]:
    """The largest grid (nx, ny) of a warp_grid setting for a tilt image of shape (ny, nx): "auto" = AUTO_LONG_NODES
    along the longer side and the other side in proportion (at least 2), else parse_dims."""
    if isinstance(spec, str) and spec.strip().lower() == "auto":
        ny_px, nx_px = shape
        lo = max(2, int(round(AUTO_LONG_NODES * min(nx_px, ny_px) / max(nx_px, ny_px, 1))))
        return (AUTO_LONG_NODES, lo) if nx_px >= ny_px else (lo, AUTO_LONG_NODES)
    return parse_dims(spec)


def grid_ladder(spec, shape: tuple) -> list:
    """The grids fit_field tries for a warp_grid setting on an image of shape (ny, nx): 1, then k = 2 .. K (K the
    larger node count) with ceil(k N / K) nodes along an axis of N (at least 2), duplicates dropped - "3x3": 1, 2, 3
    (the square ladder); "6x4": 1, 2, (3, 2), (4, 3), (5, 4), (6, 4). Square grids as ints."""
    NX, NY = max_dims(spec, shape)
    K = max(NX, NY)
    out = [1]
    for k in range(2, K + 1):
        g = tuple(min(N, max(2 if N >= 2 else 1, -(-k * N // K))) for N in (NX, NY))
        g = grid_of(*g)
        if g not in out:
            out.append(g)
    return out


# ------------------------------------------------------------------------------------------------ the spline
def spline_weights(u, n: int) -> np.ndarray:
    """Weights (q, n) of a natural cubic spline through n values at u_j = j / (n - 1) on [0, 1], evaluated at u (q,)
    (clamped to [0, 1]): f(u) = weights @ values. n = 1: constant, n = 2: linear."""
    u = np.clip(np.asarray(u, np.float64).reshape(-1), 0.0, 1.0)
    if n <= 1:
        return np.ones((len(u), 1))
    if n == 2:
        return np.c_[1 - u, u]
    h = 1.0 / (n - 1)
    # second derivatives M of the spline of each unit vector: natural (M_0 = M_n-1 = 0), tridiagonal system inside
    A = np.zeros((n - 2, n - 2))
    for i in range(n - 2):
        A[i, i] = 2 * h / 3                                         # (h_i + h_i+1) / 3
        if i > 0:
            A[i, i - 1] = h / 6
        if i < n - 3:
            A[i, i + 1] = h / 6
    R = np.zeros((n - 2, n))                                        # right side: (y_i+1 - 2 y_i + y_i-1) / h
    for i in range(n - 2):
        R[i, i], R[i, i + 1], R[i, i + 2] = 1 / h, -2 / h, 1 / h
    M = np.zeros((n, n))
    M[1:-1] = np.linalg.solve(A, R)
    j = np.minimum((u / h).astype(int), n - 2)
    t = u - j * h
    a, b = (h - t) / h, t / h
    W = np.zeros((len(u), n))
    r = np.arange(len(u))
    W[r, j] += a
    W[r, j + 1] += b
    c2 = ((h - t) ** 3 / (6 * h) - h * (h - t) / 6)[:, None]
    c3 = (t ** 3 / (6 * h) - h * t / 6)[:, None]
    W += c2 * M[j] + c3 * M[j + 1]
    return W


def field_weights(xy_px: np.ndarray, shape: tuple, n) -> np.ndarray:
    """Weights (P, nx * ny) of a grid's control values (n: n x n, or (nx, ny); row-major y, x) at tilt-image pixels
    xy_px (P, 2) of an image of shape (ny, nx)."""
    xy = np.asarray(xy_px, np.float64).reshape(-1, 2)
    ny, nx = shape
    gx, gy = grid_dims(n)
    wx = spline_weights(xy[:, 0] / max(nx - 1, 1), gx)
    wy = spline_weights(xy[:, 1] / max(ny - 1, 1), gy)
    return (wy[:, :, None] * wx[:, None, :]).reshape(len(xy), gx * gy)


def node_px(shape: tuple, n) -> np.ndarray:
    """Pixel positions (nx * ny, 2) of a grid's control points (n: n x n, or (nx, ny); row-major y, x)."""
    ny, nx = shape
    kx, ky = grid_dims(n)
    gx = np.linspace(0, nx - 1, kx) if kx > 1 else np.array([(nx - 1) / 2])
    gy = np.linspace(0, ny - 1, ky) if ky > 1 else np.array([(ny - 1) / 2])
    Y, X = np.meshgrid(gy, gx, indexing="ij")
    return np.c_[X.reshape(-1), Y.reshape(-1)]


# ------------------------------------------------------------------------------------------------ storage
def read_warp(ts_set, rows) -> list:
    """[(grid, V (nx * ny, 2) Å) or None] of tilts rows (global rows of ts_set.tilts); grid an int n for a square
    grid, else (nx, ny)."""
    rows = np.asarray(rows, np.int64)
    if "warp_n" not in ts_set.tilts:
        return [None] * len(rows)
    nn = np.nan_to_num(np.asarray(ts_set.tilts["warp_n"], np.float64)[rows])      # (NaN: a series joined to a
    mm = (np.nan_to_num(np.asarray(ts_set.tilts["warp_m"], np.float64)[rows])       # table with warps, written
          if "warp_m" in ts_set.tilts else nn)                                    # before warp_n was an int column)
    out = []
    for r, n, m in zip(rows, nn, mm):
        n, m = int(n), int(m)
        if n <= 0:
            out.append(None)
            continue
        m = m if m > 0 else n
        V = np.c_[[float(ts_set.tilts[WX[j]][r]) for j in range(n * m)], [float(ts_set.tilts[WY[j]][r]) for j in range(n * m)]]
        out.append((grid_of(n, m), V))
    return out


def write_warp(ts_set, fields: dict) -> None:
    """Sets the warp columns of tilts {global row: (grid, V) or None}; other rows keep theirs. As many value columns
    as the largest grid needs (at least those the table has); warp_m only once a grid is not square (a table of
    square grids stays as it was written before non-square grids)."""
    T = len(ts_set.tilts["ts"])
    nn = np.asarray(ts_set.tilts["warp_n"], np.int32).copy() if "warp_n" in ts_set.tilts else np.zeros(T, np.int32)
    mm = np.asarray(ts_set.tilts["warp_m"], np.int32).copy() if "warp_m" in ts_set.tilts else nn.copy()
    need = max([grid_size(f[0]) for f in fields.values() if f is not None] + [0])
    have = sum(1 for c in WX if c in ts_set.tilts)
    K = max(need, have, 1)
    if K > len(WX):
        raise ValueError(f"image warp of {need} nodes: at most {MAX_NODES} x {MAX_NODES}")
    cols = {c: (np.asarray(ts_set.tilts[c], np.float32).copy() if c in ts_set.tilts else np.zeros(T, np.float32))
            for c in WX[:K] + WY[:K]}
    for r, f in fields.items():
        for c in cols:
            cols[c][r] = 0.0
        if f is None:
            nn[r] = mm[r] = 0
            continue
        g, V = f
        nx, ny = parse_dims(g)
        nn[r], mm[r] = nx, ny
        for j in range(nx * ny):
            cols[WX[j]][r], cols[WY[j]][r] = V[j, 0], V[j, 1]
    ts_set.set_column("warp_n", nn, np.int32)
    if "warp_m" in ts_set.tilts or np.any((mm != nn) & (nn > 0)):
        ts_set.set_column("warp_m", np.where(nn > 0, mm, 0).astype(np.int32), np.int32)
    for c, v in cols.items():
        ts_set.set_column(c, v)


def evaluate(field, xy_px: np.ndarray, shape: tuple) -> np.ndarray:
    """Displacements (P, 2) Å of one tilt's field (n, V) (None: zeros) at pixels xy_px (P, 2)."""
    xy = np.asarray(xy_px, np.float64).reshape(-1, 2)
    if field is None:
        return np.zeros((len(xy), 2))
    n, V = field
    return field_weights(xy, shape, n) @ np.asarray(V, np.float64)


def warp_shifts(ts_set, rows, xy_px: np.ndarray, shape: tuple) -> np.ndarray:
    """Displacements (T, P, 2) Å of tilts rows (global) at their particles' pixels xy_px (T, P, 2)."""
    xy = np.asarray(xy_px, np.float64)
    out = np.zeros(xy.shape)
    for t, f in enumerate(read_warp(ts_set, rows)):
        if f is not None:
            out[t] = evaluate(f, xy[t], shape)
    return out


def _nests(k: int, K: int) -> bool:
    """A natural spline on k nodes is one on K nodes (per axis): k <= 2 (constant, linear) or its knots among K's."""
    return k <= 2 or (K - 1) % (k - 1) == 0


def compose_dims(old_grid, new_grid) -> tuple[tuple[int, int], bool]:
    """The (nx, ny) nodes compose puts old + new on, and whether that holds the sum exactly: per axis the fewest nodes
    (<= MAX_NODES) on which both fields' splines nest, else the larger count (least squares along that axis only)."""
    dims, exact = [], True
    for a, b in zip(grid_dims(old_grid), grid_dims(new_grid)):
        K = next((K for K in range(max(a, b), MAX_NODES + 1) if _nests(a, K) and _nests(b, K)), None)
        if K is None:
            K, exact = max(a, b), False
        dims.append(K)
    return (dims[0], dims[1]), exact


def compose(old, new, shape: tuple):
    """The field old + new (compose_dims): exact on a grid that holds both when there is one within MAX_NODES per axis
    (a constant or linear field is held by any grid, a 3-node one by 5 or 7 nodes ...; square grids <= 3 as before);
    an axis without one gets the larger node count and the sum is fitted by least squares on 4 points per node interval
    (approximate along that axis only: a 3 x 3 TomoPolish field on M's 6 x 4 import goes on 6 x 7 nodes, exact in y).
    Callers note the approximate ones (compose_dims)."""
    if old is None:
        return new
    if new is None:
        return old
    (kx, ky), exact = compose_dims(old[0], new[0])
    g = grid_of(kx, ky)
    if exact:
        nodes = node_px(shape, g)
        return g, evaluate(old, nodes, shape) + evaluate(new, nodes, shape)
    pts = node_px(shape, (4 * (kx - 1) + 1 if kx > 1 else 1, 4 * (ky - 1) + 1 if ky > 1 else 1))
    W = field_weights(pts, shape, g)
    return g, np.linalg.lstsq(W, evaluate(old, pts, shape) + evaluate(new, pts, shape), rcond=None)[0]


def split_mean(field):
    """(constant (2,) Å, field with mean-zero control values or None)."""
    if field is None:
        return np.zeros(2), None
    n, V = field
    m = np.asarray(V, np.float64).mean(0)
    return m, ((n, np.asarray(V, np.float64) - m) if grid_size(n) > 1 else None)


def _shift_table(project, job) -> tuple[dict, np.ndarray] | None:
    """{(uid, tilt_uid): row} and the shifts (rows, 2) Å of a job's ishifts/ table (None: no table)."""
    import os
    job = project.job(job)
    if not os.path.isdir(os.path.join(job.path, "ishifts")):
        return None
    z = project.table(job, "ishifts").read()
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(z["uid"], z["tilt_uid"]))}
    return key, np.c_[z["dx_a"], z["dy_a"]].astype(np.float64)


def _carried_table(project, job) -> tuple[dict, np.ndarray] | None:
    """The per-image shifts a refinement's extraction cut its images at (its ptilts' ishift_dx_a / ishift_dy_a: a
    re-extraction at an earlier refinement's local shifts or motion; None: none, or an extraction made before the
    columns)."""
    from .tomo_refine import POSE_JOBS, extraction_of
    job = project.job(job)
    if job.type not in POSE_JOBS:
        return None
    z = project.table(extraction_of(project, job), "ptilts").read()
    if "ishift_dx_a" not in z or not np.any(np.asarray(z["ishift_dx_a"])) and not np.any(np.asarray(z["ishift_dy_a"])):
        return None
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(z["uid"], z["tilt_uid"]))}
    return key, np.c_[z["ishift_dx_a"], z["ishift_dy_a"]].astype(np.float64)


def _grid(tables, uids, tilt_uids) -> np.ndarray | None:
    tables = [t for t in tables if t is not None]
    if not tables:
        return None
    out = np.zeros((len(tilt_uids), len(uids), 2))
    for key, d in tables:
        for t, tu in enumerate(np.asarray(tilt_uids)):
            for p, u in enumerate(np.asarray(uids)):
                i = key.get((int(u), int(tu)))
                if i is not None:
                    out[t, p] += d[i]
    return out


def image_shifts(project, job, uids: np.ndarray, tilt_uids: np.ndarray, carried: bool = True) -> np.ndarray | None:
    """The per-image shifts (Å) of a refinement's particles uids (P,) in tilts tilt_uids (T,) -> (T, P, 2): its own
    (TomoRefine3D local motion: ishifts/) plus, carried, the shifts its extraction cut the images at (an earlier
    refinement's, or a TomoPolish motion's - the stacks are centred there, the refinement's own are relative to them;
    lost before the ptilts columns existed); a TomoPolish with motion: its table (the totals). None when there are none."""
    job = project.job(job)
    own = _shift_table(project, job)
    return _grid([own, _carried_table(project, job) if carried else None], uids, tilt_uids)


def pair_shifts(project, job, uid: np.ndarray, tilt_uid: np.ndarray) -> np.ndarray:
    """A job's ishifts/ (Å) for images (uid, tilt_uid) pairs (m,) -> (m, 2), zero where it has none."""
    tab = _shift_table(project, job)
    out = np.zeros((len(uid), 2))
    if tab is None:
        return out
    key, d = tab
    k = np.array([key.get((int(a), int(b)), -1) for a, b in zip(uid, tilt_uid)], np.int64)
    out[k >= 0] = d[k[k >= 0]]
    return out


def _volume_warp_on(spec) -> bool:
    try:
        from .tomo_volwarp import parse_grid
        return parse_grid(spec) is not None
    except ValueError:
        return False


def _lineage_has(project, tilts, jid: int) -> bool:
    """Whether job jid is the tilt series `tilts` or one of its TomoPolish / TomoCtfRefine inputs (`tilts` params)."""
    j, seen = (project.job(tilts) if tilts not in (None, "", 0) else None), set()
    while j is not None and j.id not in seen and j.type in ("TomoPolish", "TomoCtfRefine"):
        if j.id == jid:
            return True
        seen.add(j.id)
        nxt = j.params.get("tilts")
        j = project.job(nxt) if nxt not in (None, "", 0) else None
    return False


def _carries(project, picks, pol, depth: int = 0) -> bool:
    """Whether the refinement `picks` was refined from images cut at the TomoPolish pol's per-image positions: its
    extraction had local_shifts on, tilts through pol, and picks pol was fitted on (motion_job) - or picks that
    themselves carry pol's positions (a later round). image_shifts then adds them as the carried shifts
    (_carried_table), so an extraction with these picks applies them."""
    from .jobspec import settings_of
    from .tomo_extract import TomoExtractSettings
    from .tomo_refine import POSE_JOBS, extraction_of
    if depth > 20 or picks in (None, "", 0):
        return False
    pk = project.job(picks)
    if pk is None or pk.type not in POSE_JOBS:
        return False
    ex = extraction_of(project, pk)
    if ex is None or not settings_of(ex, TomoExtractSettings).local_shifts:
        return False
    if not _lineage_has(project, ex.params.get("tilts"), pol.id):
        return False
    mj = motion_job(project, ex.params.get("tilts"), ex.params.get("picks"))
    return (mj is not None and mj.id == pol.id) or _carries(project, ex.params.get("picks"), pol, depth + 1)


def unapplied_fields(project, tilts, picks, local_shifts: bool):
    """A warning (str) when the nearest TomoPolish in the lineage of the tilt series `tilts` that holds per-image
    positions (warp_halves, motion or a volume warp: ishifts/, not the tilt series' columns) is not applied by an
    extraction with these picks / local_shifts, else None. Applied means local_shifts on and either picks = the
    refinement that TomoPolish was fitted on (motion_job finds that very job, not an older one) or picks refined from
    an extraction that cut at its positions (_carries: a second round, through the carried shifts). Such an
    extraction otherwise cuts at the input alignment (plus any warp the tilt series itself holds). Only the nearest
    such polish is checked: an older one's positions are what that polish was itself cut at."""
    import os
    if tilts in (None, "", 0):
        return None
    j, seen = project.job(tilts), set()
    while j is not None and j.id not in seen and j.type in ("TomoPolish", "TomoCtfRefine"):
        seen.add(j.id)
        p = j.params
        if j.type == "TomoPolish" and (p.get("warp_halves") or p.get("motion") or _volume_warp_on(p.get("volume_warp"))) \
                and os.path.isdir(os.path.join(j.path, "ishifts")):
            what = "per-half-set image warps (warp_halves)" if p.get("warp_halves") else \
                "per-particle positions (motion / volume warp)"
            if local_shifts and picks not in (None, "", 0):
                mj = motion_job(project, tilts, picks)
                if (mj is not None and mj.id == j.id) or _carries(project, picks, j):
                    return None
            ref = project.job(p.get("stacks")).name
            why = "local_shifts is off" if not local_shifts else \
                f"the picks are neither {ref}, the refinement it was fitted on, nor refined from particles cut at them"
            return (f"{j.name} holds {what} per particle image, which this extraction does not apply ({why}): the "
                    f"particles are cut at the input alignment. To cut at them use local_shifts on with picks = "
                    f"{ref} or a refinement of particles extracted at them")
        nxt = p.get("tilts")
        j = project.job(nxt) if nxt not in (None, "", 0) else None
    return None


def motion_job(project, tilts, stacks):
    """The TomoPolish with per-particle motion, a volume warp (tomo_volwarp) or per-half-set image warps (warp_halves)
    fitted on the refinement `stacks` in the
    lineage of the tilt series `tilts` (that job, or an earlier one given as its `tilts`, e.g. a TomoCtfRefine on a
    motion polish), else None: its ishifts/ are the particles' per-image positions (totals) for that refinement."""
    import os
    if tilts in (None, "", 0) or stacks in (None, "", 0):
        return None
    sid = project.job(stacks).id
    j, seen = project.job(tilts), set()
    while j is not None and j.id not in seen and j.type in ("TomoPolish", "TomoCtfRefine"):
        seen.add(j.id)
        if j.type == "TomoPolish" and (j.params.get("motion") or _volume_warp_on(j.params.get("volume_warp"))
                                       or j.params.get("warp_halves")) and \
                int(j.params.get("stacks") or 0) == sid and \
                os.path.isdir(os.path.join(j.path, "ishifts")):
            return j
        nxt = j.params.get("tilts")
        j = project.job(nxt) if nxt not in (None, "", 0) else None
    return None


# ------------------------------------------------------------------------------------------------ the fit
def holdout_split(half: np.ndarray, frac: float = 0.2, seed: int = 0) -> np.ndarray:
    """Held-out flags (n,): frac of each half set's particles, at random (fixed seed)."""
    half = np.asarray(half)
    rng = np.random.default_rng(seed)
    ho = np.zeros(len(half), bool)
    for h in np.unique(half):
        k = np.flatnonzero(half == h)
        ho[rng.choice(k, int(round(frac * len(k))), replace=False)] = True
    return ho


def rotation_jacobian(Y: np.ndarray) -> np.ndarray:
    """d [w x Y]_xy / dw (n, 2, 3) for positions Y (n, 3) Å in the tilted frame: (Å per rad)."""
    Y = np.asarray(Y, np.float64)
    J = np.zeros((len(Y), 2, 3))
    J[:, 0, 1], J[:, 0, 2] = Y[:, 2], -Y[:, 1]
    J[:, 1, 0], J[:, 1, 2] = -Y[:, 2], Y[:, 0]
    return J


def rotation_matrix(w) -> np.ndarray:
    """R(w) = exp([w]x) (Rodrigues), w (3,) rad."""
    w = np.asarray(w, np.float64)
    a = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if a < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + math.sin(a) / a * K + (1 - math.cos(a)) / a ** 2 * K @ K


def zyx_angles(M: np.ndarray) -> tuple[float, float, float]:
    """(x_tilt, y_tilt, z_rot) deg with M = Rz(z_rot) Ry(y_tilt) Rx(x_tilt) (tomo_io.tilt_matrices), |y_tilt| < 90."""
    M = np.asarray(M, np.float64)
    b = math.atan2(-M[2, 0], math.hypot(M[2, 1], M[2, 2]))
    return math.degrees(math.atan2(M[2, 1], M[2, 2])), math.degrees(b), math.degrees(math.atan2(M[1, 0], M[0, 0]))


def _cross(g: torch.Tensor, d: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor) -> torch.Tensor:
    ph = -2 * math.pi * (d[:, 0, None] * kx[None] + d[:, 1, None] * ky[None])
    return (g.real * torch.cos(ph) - g.imag * torch.sin(ph)).sum(1)


class _ShiftCorrelation(torch.autograd.Function):
    """Recompute phases in backward instead of saving two particle-by-frequency arrays."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, g: torch.Tensor, d: torch.Tensor, kx: torch.Tensor,
        ky: torch.Tensor,
    ) -> torch.Tensor:
        from . import splat
        ctx.save_for_backward(g, d, kx, ky)
        return splat.tilt_cross(g, d, kx, ky)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: torch.Tensor) -> tuple:
        from . import splat
        g, d, kx, ky = ctx.saved_tensors
        higher = torch.is_grad_enabled()
        if not higher and not grad.is_neg():
            with gpu.optional_kernel("tilt correlation gradient"):
                return None, splat.tilt_cross(g, d, kx, ky, grad.contiguous()), None, None
        with torch.enable_grad():
            result = torch.autograd.grad(_cross(g, d, kx, ky), d, grad, create_graph=higher)
        return None, result[0], None, None


class TiltTerms:
    """One tilt's particles on the band: G (n, F) complex = hw conj(x) w m / s2, P (n,) = sum hw |w m|^2 / s2,
    frequencies kx, ky (F,) 1/Å, positions xy (n, 2) tilt-image px, image shape; Y (n, 3) Å the particles in the
    tilted frame (A_t X), for a tilt rotation."""

    def __init__(self, G: torch.Tensor, P: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, xy: np.ndarray,
                 shape: tuple, Y: np.ndarray | None = None, defocus: dict | None = None):
        self.G, self.P, self.kx, self.ky = G, P, kx, ky
        self.xy, self.shape = np.asarray(xy, np.float64), shape
        self.J = None if Y is None else torch.as_tensor(rotation_jacobian(Y), dtype=torch.float32, device=G.device)
        # a defocus change dz of the whole tilt (TomoPolish joint_defocus): the CTF w sin -> w cos(c dz s^2) + q sin(..)
        # (q: the CTF a quarter period on, c = pi lambda): Gq = hw conj(x) q m / s2 on the same frequencies, and the
        # power's three parts per particle in NB_DF bins of s^2 (Pw, Pwq, Pq: (n, NB_DF)) at the bins' s^2 (s2b)
        self.df = defocus
        if defocus is not None:
            self.Gq = defocus["Gq"]
            self.c_s2 = (math.pi * defocus["lam"] * (kx ** 2 + ky ** 2))         # (F,) rad per Å of defocus
            self.c_s2b = math.pi * defocus["lam"] * defocus["s2b"]               # (NB_DF,)

    def cross(self, d: torch.Tensor, sel: torch.Tensor | None = None, G: torch.Tensor | None = None,
              dz: torch.Tensor | None = None, Gq: torch.Tensor | None = None) -> torch.Tensor:
        """C_p(d_p) (n,) for displacements d (n, 2) Å (of the particles sel, or all; G: their rows of self.G, taken
        once by the caller); dz (Å, a 0-d tensor): with the tilt's defocus changed by dz (Gq: their rows of
        self.Gq)."""
        if G is None:
            G = self.G if sel is None else self.G[sel]
        if dz is not None:
            if Gq is None:
                Gq = self.Gq if sel is None else self.Gq[sel]
            a = self.c_s2 * dz
            G = G * torch.cos(a)[None] + Gq * torch.sin(a)[None]
        if (gpu.uses_cuda(G.device) and 2**16 <= G.numel() < 2**30 and G.ndim == 2 and d.shape == (len(G), 2)
                and d.dtype == torch.float32 and d.is_contiguous() and not d.is_neg() and d.device == G.device
                and self._can_fuse(G)):
            with gpu.optional_kernel("tilt correlation"):
                return _ShiftCorrelation.apply(G, d, self.kx, self.ky)
        return _cross(G, d, self.kx, self.ky)

    def _can_fuse(self, g: torch.Tensor) -> bool:
        from . import splat
        return (g.dtype == torch.complex64 and not g.is_conj() and self.kx.shape == self.ky.shape == (g.size(-1),)
                and self.kx.dtype == self.ky.dtype == torch.float32
                and all(t.device == g.device and t.is_contiguous() and not t.requires_grad and not t.is_neg()
                        for t in (g, self.kx, self.ky))
                and not torch.are_deterministic_algorithms_enabled() and not torch.is_autocast_enabled()
                and gpu.sm80_or_newer(g.device) and splat.enabled(g, score=True))

    def power(self, sel: torch.Tensor | None = None, dz: torch.Tensor | None = None) -> torch.Tensor:
        """sum_p P_p of the particles sel (all: None) at a defocus change dz (Å; None: 0)."""
        if dz is None:
            return self.P.sum() if sel is None else self.P[sel].sum()
        f = self.df
        a = self.c_s2b * dz
        c, s_ = torch.cos(a), torch.sin(a)
        pw, pwq, pq = ((v if sel is None else v[sel]).sum(0) for v in (f["Pw"], f["Pwq"], f["Pq"]))
        return (pw * c * c + 2 * pwq * c * s_ + pq * s_ * s_).sum()

    def peak(self, max_shift_a: float, step_a: float = 0.5, sel: np.ndarray | None = None) -> np.ndarray:
        """The one shift (2,) Å within max_shift_a maximising sum_p C_p (of the particles sel, bool; all: None) on a
        grid of step_a."""
        g = np.arange(-max_shift_a, max_shift_a + 1e-6, step_a)
        dev = self.G.device
        Gs = (self.G if sel is None else self.G[torch.as_tensor(np.flatnonzero(sel), device=dev)]).sum(0)
        best, arg = -np.inf, (0.0, 0.0)
        gx = torch.as_tensor(g, dtype=torch.float32, device=dev)
        if (gpu.uses_cuda(Gs.device) and 2 <= len(g) <= 513 and Gs.ndim == 1 and 0 < len(g) * Gs.numel() < 2**27
                and self._can_fuse(Gs)):
            from . import splat
            with gpu.optional_kernel("tilt peak"):
                # Three rows reuse the same spectrum with at most three real
                # panels live. Transfer the small score grid just once.
                grid = torch.cartesian_prod(gx, gx).flip(1).contiguous()
                scores = torch.cat([splat.tilt_cross(Gs, d, self.kx, self.ky)
                                    for d in grid.split(3 * len(g))]).view(len(g), len(g))
                y2 = torch.as_tensor(g ** 2, device=dev, dtype=gx.dtype)
                scores.masked_fill_(gx.square()[None] + y2[:, None] > max_shift_a ** 2 + 1e-6, -torch.inf)
                # A NaN row never beats the previous winner. Ties keep the first y, then x.
                values = scores.cpu().numpy()
                values[np.isnan(values).any(1)] = -np.inf
                i, j = np.unravel_index(values.argmax(), values.shape)
                return np.array((g[j], g[i]) if values[i, j] > -np.inf else arg)
        for dy in g:
            ph = -2 * math.pi * (gx[:, None] * self.kx[None] + float(dy) * self.ky[None])
            c = (Gs.real[None] * torch.cos(ph) - Gs.imag[None] * torch.sin(ph)).sum(1)
            c = torch.where(gx.abs() ** 2 + dy ** 2 <= max_shift_a ** 2 + 1e-6, c, torch.full_like(c, -float("inf")))
            j = int(torch.argmax(c))
            if float(c[j]) > best:
                best, arg = float(c[j]), (float(g[j]), float(dy))
        return np.array(arg)


def _profile(C: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """max_a 2 a C - a^2 P = C^2 / P (C > 0; 0 otherwise)."""
    return torch.where(C > 0, C * C / P.clamp_min(1e-30), torch.zeros_like(C))


DZ_UNIT = 100.0                 # the defocus change's scale in the optimiser (Å)
NB_DF = 256                     # bins of s^2 for the power at a defocus change


def fit_grid(tt: TiltTerms, n: int, sel: np.ndarray, start: np.ndarray, sigma_a: float, iters: int = 40,
             w0: np.ndarray | None = None, sigma_w: float = 0.0, dz0: float | None = None, sigma_dz: float = 0.0):
    """Control values V (n * n, 2) Å maximising the profile log-likelihood of the particles sel (bool, n) minus the
    prior sum_j |V_j - mean V|^2 / (2 sigma_a^2), from V = start (n * n, 2). Returns (V, the particles' amplitude a).
    w0 (3,) rad given (tt.J set): a tilt rotation w fitted with the field from w0 under the prior |w|^2 / (2
    sigma_w^2); returns (V, a, w). dz0 (Å) given (tt.df set): the tilt's defocus change dz fitted with them under
    dz^2 / (2 sigma_dz^2); returns (V, a, w or None, dz)."""
    dev = tt.G.device
    s = torch.as_tensor(np.flatnonzero(sel), device=dev)
    W = torch.as_tensor(field_weights(tt.xy[sel], tt.shape, n), dtype=torch.float32, device=dev)
    V = torch.tensor(np.asarray(start, np.float32), device=dev, requires_grad=True)
    rot = w0 is not None
    params = [V]
    if rot:
        Js = tt.J[s]
        w = torch.tensor(np.asarray(w0, np.float32) * 1e3, device=dev, requires_grad=True)   # mrad: one scale
        params.append(w)
    dfz = dz0 is not None
    Gqs = None
    if dfz:
        z = torch.tensor(float(dz0) / DZ_UNIT, device=dev, requires_grad=True)
        params.append(z)
        Gqs = tt.Gq[s]
    Pt = tt.P[s].sum()
    Gs = tt.G[s]
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, tolerance_grad=1e-9,
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def disp():
        d = W @ V
        return d + Js @ (w * 1e-3) if rot else d

    def terms():
        if not dfz:
            return tt.cross(disp(), G=Gs).sum(), Pt
        dz = z * DZ_UNIT
        return tt.cross(disp(), G=Gs, dz=dz, Gq=Gqs).sum(), tt.power(s, dz)

    def closure():
        opt.zero_grad()
        C, Pz = terms()
        f = -_profile(C, Pz)
        if grid_size(n) > 1 and sigma_a > 0:
            f = f + ((V - V.mean(0)) ** 2).sum() / (2 * sigma_a ** 2)
        if rot and sigma_w > 0:
            f = f + ((w * 1e-3) ** 2).sum() / (2 * sigma_w ** 2)
        if dfz and sigma_dz > 0:
            f = f + (z * DZ_UNIT) ** 2 / (2 * sigma_dz ** 2)
        f.backward()
        return f
    opt.step(closure)
    with torch.no_grad():
        C, Pz = terms()
        a = float(C / Pz.clamp_min(1e-30))
    Gs = Gqs = None
    V = V.detach().cpu().numpy().astype(np.float64)
    w_ = w.detach().cpu().numpy().astype(np.float64) * 1e-3 if rot else None
    if dfz:
        return V, a, w_, float(z.detach()) * DZ_UNIT
    if rot:
        return V, a, w_
    return V, a


def displacements(tt: TiltTerms, n: int, V: np.ndarray, sel: np.ndarray | None = None,
                  w: np.ndarray | None = None) -> np.ndarray:
    """The particles' displacements (m, 2) Å: the field (n, V) at their positions plus the tilt rotation w's."""
    xy = tt.xy if sel is None else tt.xy[sel]
    d = evaluate((n, V), xy, tt.shape)
    if w is not None and tt.J is not None:
        J = tt.J.cpu().numpy().astype(np.float64)
        d = d + (J if sel is None else J[sel]) @ np.asarray(w, np.float64)
    return d


def heldout_ll(tt: TiltTerms, n: int, V: np.ndarray, a: float, sel: np.ndarray, w: np.ndarray | None = None,
               dz: float | None = None) -> float:
    """Log-likelihood 2 a sum C - a^2 sum P of the particles sel at the field (n, V) (and tilt rotation w, defocus
    change dz Å) with the training amplitude a."""
    dev = tt.G.device
    s = torch.as_tensor(np.flatnonzero(sel), device=dev)
    d = torch.as_tensor(displacements(tt, n, V, sel, w), dtype=torch.float32, device=dev)
    with torch.no_grad():
        if dz is None:
            C, Pz = float(tt.cross(d, s).sum()), float(tt.P[s].sum())
        else:
            dzt = torch.tensor(float(dz), device=dev)
            C, Pz = float(tt.cross(d, s, dz=dzt).sum()), float(tt.power(s, dzt))
    return 2 * a * C - a * a * Pz


def mixed_split(n: int, seed: int = 0) -> np.ndarray | None:
    """A random split (n,) 0 / 1 of a tilt's particles into two sets of equal size, whatever their half sets (fixed
    seed; None below 4 particles). The half sets are split by position or by object (TomoExtract's x halves, tubes,
    spheres), so they lie in different parts of the tilt image: where the displacement varies over the image each half
    set wants another shift and neither gains on the other, though a shift is there. confirm_shift on this split is
    the control that tells the two apart (each particle is still compared with its own half map)."""
    if n < 4:
        return None
    m = np.zeros(n, np.float32)
    m[np.random.default_rng(seed).permutation(n)[::2]] = 1.0
    return m


def confirm_shift(tt: TiltTerms, half2: np.ndarray | None, n: int = 1, sigma_a: float = 10.0,
                  max_shift_a: float = 20.0) -> tuple[bool, list, str]:
    """Whether the tilt's shift (its field on grid n) is confirmed by the half sets: fitted on each half set's
    particles alone (from that half's own peak, then grid 1, then grid n) and scored on the OTHER half's - the
    log-likelihood 2 a (C(d) - C(0)) gained over no shift there, a the fitting half's amplitude - both gains > 0 (as
    TomoCtfRefine's offset_check for a defocus offset). half2 (n,) 1 for half set 2, 0 for half set 1
    (tomo_ctfrefine.half_indicator), None when one half set alone sees the tilt. Returns (ok, [gain fitted on half 1,
    on half 2] in nats, reason "" / "halves" (one half set alone) / "no_gain")."""
    if half2 is None:
        return False, [], "halves"
    h2 = np.asarray(half2) > 0.5
    zero = np.zeros((1, 2))
    gains = []
    for mine in (~h2, h2):
        other = ~mine
        d0 = tt.peak(max_shift_a, sel=mine)
        V1, a = fit_grid(tt, 1, mine, d0[None], sigma_a)
        if np.hypot(*V1[0]) > max_shift_a * 1.5:                   # ran off: the half's peak
            V1 = d0[None].astype(np.float64)
        V = V1
        if grid_size(n) > 1:
            V, _ = fit_grid(tt, n, mine, evaluate((1, V1), node_px(tt.shape, n), tt.shape), sigma_a)
        if not a > 0:                                              # no signal in this half: nothing to confirm with
            gains.append(float("nan"))
            continue
        gains.append(float(heldout_ll(tt, n, V, a, other) - heldout_ll(tt, 1, zero, a, other)))
    ok = all(g > 0 for g in gains)                                 # (NaN: not > 0)
    return ok, [round(g, 3) for g in gains], "" if ok else "no_gain"


def fit_field(tt: TiltTerms, holdout: np.ndarray, max_grid: int = 3, sigma_a: float = 10.0, max_shift_a: float = 20.0,
              min_heldout: int = 5, rotate: bool = False, sigma_w: float = math.radians(0.5),
              sigma_dz: float = 0.0, half2: np.ndarray | None = None, confirm: bool = False,
              only_confirmed: bool = False, ladder: list | None = None, random_split: bool = False) -> dict:
    """The tilt's field: grids 1, 2, ... max_grid fitted on the particles not held out, a finer grid kept when the
    held-out particles' log-likelihood rises; the chosen grid refitted on all. Returns dict(n, V, gains (held-out ll
    of each grid minus no shift, nats), a). rotate (tt.Y given): a tilt rotation w fitted with the chosen grid, kept
    when the held-out particles gain (w (3,) rad, zero otherwise; rot_gain: its held-out gain over the field alone).
    tt.df set (TomoPolish joint_defocus): the tilt's defocus change dz (Å) fitted with the chosen field (and rotation)
    under dz ~ N(0, sigma_dz^2), kept when the held-out particles gain (dz 0 otherwise; dz_gain: its gain).
    confirm (TomoPolish): the tilt's shift / field on the chosen grid against no correction tested by the half sets
    (confirm_shift, half2 the particles' half-set indicator: a zero-mean warp is tested as a field, not as its mean
    shift): confirmed, why, half_gains in the result. only_confirmed (TomoPolish confirm_shifts): a tilt it is not
    confirmed for returns no displacement - n 1, V 0, w 0 (its input shift and warp stay; a joint defocus change dz,
    kept by its own held-out test, stays too). ladder (grid_ladder: TomoPolish warp_grid): the grids tried after one
    shift, in order, each from the best so far, and the one the held-out particles gain most on kept (every rung is
    fitted: a finer grid can gain where the one before it did not); without it grids 2 .. max_grid, stopping at the
    first that does not gain (as before warp_grid). A result's grid (n, the gains' keys) is an int for a square grid,
    else (nx, ny). random_split (TomoPolish confirm_shifts since settings 4): what only_confirmed keeps is decided by
    the same test on a random split of the tilt's particles (mixed_split; result `applied`, its gains in
    mixed_gains for every tilt), the half-set test is still run and recorded (confirmed, half_gains). The half sets
    lie in different parts of the image, so the half-set test fails a field that varies over it; applying only what
    it confirmed lost on EMPIAR-13735 and EMPIAR-10164, the random split's choice lost less (wiki tomoctfrefine)."""
    if confirm:
        res = fit_field(tt, holdout, max_grid, sigma_a, max_shift_a, min_heldout, rotate, sigma_w, sigma_dz,
                        ladder=ladder)
        ok, hg, why = confirm_shift(tt, half2, res["n"], sigma_a, max_shift_a)
        res.update(confirmed=bool(ok), why=why, half_gains=hg, applied=bool(ok))
        if not ok or random_split:                                 # the control on a split not tied to position
            ok_m, mg, _ = confirm_shift(tt, mixed_split(len(tt.xy)), res["n"], sigma_a, max_shift_a)
            res.update(mixed_gains=mg)
            if random_split:
                res.update(applied=bool(ok_m))
        if not res["applied"] and only_confirmed:  # the displacement goes; a defocus change passed its own test
            res.update(n=1, V=np.zeros((1, 2)), w=np.zeros(3))
        return res
    n_all = len(tt.xy)
    tr = ~holdout
    use_ho = int(holdout.sum()) >= min_heldout and int(tr.sum()) >= min_heldout
    if not use_ho:
        tr = np.ones(n_all, bool)
    d0 = tt.peak(max_shift_a)
    V1, a1 = fit_grid(tt, 1, tr, d0[None], sigma_a)
    if np.hypot(*V1[0]) > max_shift_a * 1.5:                       # ran off: the grid's peak
        V1 = d0[None].astype(np.float64)
    gains = {}
    best_n, best_V, best_ll = 1, V1, None
    if use_ho:
        ll0 = heldout_ll(tt, 1, np.zeros((1, 2)), a1, holdout)
        best_ll = heldout_ll(tt, 1, V1, a1, holdout)
        gains[1] = best_ll - ll0
        rungs = [g for g in ladder if grid_size(g) > 1] if ladder is not None else list(range(2, max_grid + 1))
        for n in rungs:
            start = evaluate((best_n, best_V), node_px(tt.shape, n), tt.shape)
            Vn, an = fit_grid(tt, n, tr, start, sigma_a)
            ll = heldout_ll(tt, n, Vn, a1, holdout)
            gains[n] = ll - ll0
            if ll > best_ll:
                best_n, best_V, best_ll = n, Vn, ll
            elif ladder is None:
                break
    # the chosen grid on all particles
    allp = np.ones(n_all, bool)
    w, rot_gain = np.zeros(3), None
    w_keep = None
    if rotate and tt.J is not None and use_ho:
        Vr, ar, wr = fit_grid(tt, best_n, tr, best_V, sigma_a, w0=np.zeros(3), sigma_w=sigma_w)
        rot_gain = heldout_ll(tt, best_n, Vr, a1, holdout, wr) - best_ll
        if rot_gain > 0:
            best_V, best_ll, w_keep = Vr, best_ll + rot_gain, wr
    dz_gain = None
    if tt.df is not None and use_ho:                             # joint defocus: kept when held-out particles gain
        Vz, _, wz, dz = fit_grid(tt, best_n, tr, best_V, sigma_a, w0=w_keep, sigma_w=sigma_w, dz0=0.0,
                                 sigma_dz=sigma_dz)
        dz_gain = heldout_ll(tt, best_n, Vz, a1, holdout, wz, dz=dz) - best_ll
        if dz_gain > 0:
            V, a, w_, dz = fit_grid(tt, best_n, allp, Vz, sigma_a, w0=wz, sigma_w=sigma_w, dz0=dz,
                                    sigma_dz=sigma_dz)
            return dict(n=best_n, V=V, a=a, w=np.zeros(3) if w_ is None else w_, dz=dz,
                        dz_gain=round(float(dz_gain), 2),
                        rot_gain=None if rot_gain is None else round(float(rot_gain), 2),
                        gains={k: round(float(v), 2) for k, v in gains.items()})
    if w_keep is not None:
        V, a, w = fit_grid(tt, best_n, allp, best_V, sigma_a, w0=w_keep, sigma_w=sigma_w)
        return dict(n=best_n, V=V, a=a, w=w, rot_gain=round(float(rot_gain), 2), dz=0.0,
                    dz_gain=None if dz_gain is None else round(float(dz_gain), 2),
                    gains={k: round(float(v), 2) for k, v in gains.items()})
    V, a = fit_grid(tt, best_n, allp, best_V, sigma_a)
    if grid_size(best_n) == 1 and np.hypot(*V[0]) > max_shift_a * 1.5:
        V = best_V
    return dict(n=best_n, V=V, a=a, w=w, rot_gain=None if rot_gain is None else round(float(rot_gain), 2), dz=0.0,
                dz_gain=None if dz_gain is None else round(float(dz_gain), 2),
                gains={k: round(float(v), 2) for k, v in gains.items()})
