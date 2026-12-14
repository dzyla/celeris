# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Simulated tomograms of hollow filaments in crowded scenes (tests/test_tomo_filnet.py, scripts/tomo_filnet_eval.py):
hollow tubes along known paths - a few apart with a crossing pair, dense parallel arrays (touching, ~1.1 widths
apart), two arrays stacked in z crossing each other, a two-layer bundle packed hexagonally - with a vesicle and gold
beads as decoys, projected at a +-60 deg tilt series with the CTF of the tilted plane and noise, and back-projected
(filament_sim's model: tomo_reconstruct.project_volume / reconstruct). All lengths in units of the filament width w
(voxels); paths are voxel coordinates (x, y, z) of the volume."""
import numpy as np

from celeris.engine import Optics
from celeris.tomo_io import tilt_matrices
from celeris.tomo_reconstruct import TiltFilter, project_volume, reconstruct
from filament_sim import HAND, PSI, TILTS, dense, line
from tomo_sim import ctf_gradient_series

SCENES = ("sparse", "array", "layers", "bundle")


def hollow_tubes(shape, paths, width_px, wall_frac=0.18, value=1.0, edge=0.6):
    """Hollow tubes (outer diameter width_px, wall wall_frac x width) along the paths, dense = bright, soft edges."""
    from celeris.tomo_filnet import _near
    vol = np.zeros(shape, np.float32)
    r_out = 0.5 * width_px
    r_in = r_out - wall_frac * width_px
    for p in paths:
        V, d = _near(shape, dense(p)[:, ::-1], r_out + edge)
        v = np.clip((r_out - d) / edge + 0.5, 0, 1) * np.clip((d - r_in) / edge + 0.5, 0, 1)
        cur = vol[V[:, 0], V[:, 1], V[:, 2]]
        vol[V[:, 0], V[:, 1], V[:, 2]] = np.maximum(cur, value * v.astype(np.float32))
    return vol


def _dir(deg, elev=0.0):
    a, e = np.radians(deg), np.radians(elev)
    return np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])


def _clip_to_box(p0, p1, shape, m):
    """The segment p0-p1 (x, y, z) cut to the box less a margin m (None when nothing is left)."""
    nz, ny, nx = shape
    lo, hi = np.array([m, m, m]), np.array([nx - 1 - m, ny - 1 - m, nz - 1 - m], float)
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if not lo[i] <= p0[i] <= hi[i]:
                return None
            continue
        a, b = (lo[i] - p0[i]) / d[i], (hi[i] - p0[i]) / d[i]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    if t1 - t0 <= 0:
        return None
    return p0 + t0 * d, p0 + t1 * d


def _array(shape, w, centre, deg, n, spacing, length, z_off=0.0, elev=0.0, stagger=0.0, rng=None):
    """n parallel filaments in a plane (spacing x w apart across, length x w long) about centre, at an in-plane angle;
    stagger: random shifts along the axis (x w)."""
    d = _dir(deg, elev)
    across = np.array([-np.sin(np.radians(deg)), np.cos(np.radians(deg)), 0.0])
    out = []
    for i in range(n):
        c = np.asarray(centre, float) + (i - (n - 1) / 2) * spacing * w * across + np.array([0, 0, z_off])
        if stagger and rng is not None:
            c = c + rng.uniform(-stagger, stagger) * w * d
        seg = _clip_to_box(c - 0.5 * length * w * d, c + 0.5 * length * w * d, shape, 0.6 * w)
        if seg is not None and np.linalg.norm(seg[1] - seg[0]) > 3 * w:
            out.append(line(seg[0], seg[1]))
    return out


def scene_paths(kind: str, shape, w: float, seed: int = 0):
    """Filament paths of a scene (see the module docstring)."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    zc = nz / 2
    c = np.array([nx / 2, ny / 2, zc])
    if kind == "sparse":
        paths = []
        for k in range(4):
            deg = rng.uniform(0, 180)
            cc = np.array([rng.uniform(0.25, 0.75) * nx, rng.uniform(0.25, 0.75) * ny, zc + rng.uniform(-0.6, 0.6) * w])
            paths += _array(shape, w, cc, deg, 1, 1, rng.uniform(6, 12), elev=rng.uniform(-12, 12))
        deg = rng.uniform(0, 180)                                     # a crossing pair (touching, in one plane)
        paths += _array(shape, w, c, deg, 1, 1, 12) + _array(shape, w, c, deg + rng.uniform(50, 80), 1, 1, 12)
        return paths
    if kind == "array":
        deg = rng.uniform(0, 180)
        paths = _array(shape, w, c, deg, 7, rng.uniform(1.05, 1.2), 14, stagger=1.5, rng=rng)
        side = c + np.array([0.0, 0.0, 0.0]) + 0.38 * min(nx, ny) * np.array([np.cos(np.radians(deg + 90)),
                                                                             np.sin(np.radians(deg + 90)), 0])
        return paths + _array(shape, w, side, deg + rng.uniform(30, 60), 1, 1, 10)
    if kind == "layers":
        deg = rng.uniform(0, 180)
        dz = 0.6 * w
        return (_array(shape, w, c, deg, 5, 1.12, 13, z_off=-dz, stagger=1.0, rng=rng)
                + _array(shape, w, c, deg + rng.uniform(35, 90), 5, 1.12, 13, z_off=dz, stagger=1.0, rng=rng))
    if kind == "bundle":
        deg = rng.uniform(0, 180)
        dz = 0.5 * 0.95 * w
        return (_array(shape, w, c, deg, 5, 1.08, 14, z_off=-dz, stagger=1.0, rng=rng)
                + _array(shape, w, c + 0.54 * w * np.array([-np.sin(np.radians(deg)), np.cos(np.radians(deg)), 0]),
                         deg, 4, 1.08, 14, z_off=dz, stagger=1.0, rng=rng))
    raise ValueError(kind)


def decoys(shape, w: float, rng, vesicle=True, n_gold=12):
    """A vesicle (radius 2 widths, membrane 0.12 w) away from the middle and gold beads (radius 0.15 w, 6x a tube
    wall's density)."""
    nz, ny, nx = shape
    vol = np.zeros(shape, np.float32)
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    if vesicle:
        r = min(2.0 * w, 0.45 * nz)
        cx, cy = rng.choice([0.15, 0.85]) * nx, rng.choice([0.15, 0.85]) * ny
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - nz / 2) ** 2)
        vol += np.exp(-0.5 * ((d - r) / (0.12 * w / 2.355)) ** 2).astype(np.float32)
    rb = max(1.0, 0.15 * w)
    for _ in range(n_gold):
        cx, cy, cz = rng.uniform(rb + 2, nx - rb - 2), rng.uniform(rb + 2, ny - rb - 2), rng.uniform(rb + 2, nz - rb - 2)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2)
        vol += 6.0 * np.clip(rb + 0.5 - d, 0, 1).astype(np.float32)
    return vol


def simulate_scene(kind: str, shape=(40, 128, 128), apix: float = 28.0, width_a: float = 340.0, noise: float = 4.0,
                   seed: int = 0, with_decoys: bool = True, defocus: float = 40000.0, tilts=TILTS, paths=None,
                   device="cpu"):
    """(tomogram (nz, ny, nx) float32 WBP, paths (voxels x, y, z)): the scene's hollow filaments (+ decoys), images
    = minus line integrals x the tilted plane's CTF + Gaussian noise of `noise` x the filaments' images' sd."""
    rng = np.random.default_rng(seed + 7919)
    w = width_a / apix
    paths = scene_paths(kind, shape, w, seed) if paths is None else paths
    fil = hollow_tubes(shape, paths, w)
    vol = fil + (decoys(shape, w, rng) if with_decoys else 0)
    A = tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), PSI))
    shifts = np.zeros((len(tilts), 2))
    im = int(1.15 * max(shape[1], shape[2]))

    def images(v):
        out = -project_volume(v, apix, A, shifts, (im, im), device=device)
        if defocus:
            out = ctf_gradient_series(out, apix, A, shifts, [(defocus, defocus, 0.0)] * len(tilts),
                                      Optics(300.0, 2.7, 0.1), HAND, levels=8)
        return out
    ims = images(vol)
    sd = float(images(fil).std()) if with_decoys else float(ims.std())
    ims = ims + rng.normal(0, noise * sd, ims.shape).astype(np.float32)
    tomo = reconstruct(list(np.asarray(ims, np.float32)), apix, A, shifts, shape, apix,
                       filt=TiltFilter(thickness_a=shape[0] * apix), device=device)
    return np.asarray(tomo, np.float32), paths


def score_filaments(picks_xyz, fid, paths, tol_px: float, found: float = 0.5):
    """filament_sim.match plus the number of paths found (recall of the path >= found)."""
    from filament_sim import match
    if not len(picks_xyz):
        return dict(recall=0.0, precision=0.0, found=0, paths=len(paths), picks=0)
    r, p, per = match(picks_xyz, fid, paths, tol_px)
    n = sum(1 for x in per if x is not None and x[2] >= found)
    return dict(recall=round(r, 3), precision=round(p, 3), found=n, paths=len(paths), picks=int(len(picks_xyz)))
