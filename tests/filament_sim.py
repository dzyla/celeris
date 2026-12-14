# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Simulated tomograms with filaments of known paths (tests/test_tomo_filament.py):
solid tubes along polylines (straight, bent, crossing, steep), optionally with membranes (a vesicle shell, a flat
sheet) and blobs as decoys, projected at a tilt series' geometry (tomo_reconstruct.project_volume, RELION 5), the CTF
of the tilted plane (tomo_sim.ctf_gradient_series), noise, and back-projected (tomo_reconstruct.reconstruct): the
tomogram has the missing wedge and the CTF of a real one. Coordinates: voxels (x, y, z) of the volume; Å in the
alignment frame as tomo_pick.Tomogram.to_angstrom."""
import numpy as np

from celeris.engine import Optics
from celeris.tomo_io import tilt_matrices
from celeris.tomo_reconstruct import TiltFilter, project_volume, reconstruct
from tomo_sim import ctf_gradient_series

TILTS = np.arange(-60, 61, 3.0)
PSI = 85.0
HAND = -1


def arc(c, r, a0, a1, z0, z1, n=200):
    """Points of an arc in xy (centre c, radius r, angles a0..a1 deg) rising linearly from z0 to z1."""
    a = np.radians(np.linspace(a0, a1, n))
    return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.linspace(z0, z1, n)]


def line(p0, p1, n=200):
    return np.linspace(np.asarray(p0, float), np.asarray(p1, float), n)


def dense(path, spacing=0.25):
    """A polyline resampled every `spacing` voxels."""
    path = np.asarray(path, np.float64)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s = np.arange(0, d[-1] + 1e-9, spacing)
    return np.stack([np.interp(s, d, path[:, i]) for i in range(3)], 1)


def tubes(shape, paths, width_px, value=1.0, edge=0.6):
    """Solid tubes of diameter width_px along the paths (voxels x, y, z), dense = bright, soft edge."""
    from scipy.spatial import cKDTree
    nz, ny, nx = shape
    vol = np.zeros(shape, np.float32)
    zz, yy, xx = np.mgrid[:nz, :ny, :nx]
    P = np.c_[xx.ravel(), yy.ravel(), zz.ravel()].astype(np.float64)
    for p in paths:
        d, _ = cKDTree(dense(p)).query(P, distance_upper_bound=width_px)
        d = np.minimum(d, width_px).reshape(shape)
        vol = np.maximum(vol, value * np.clip((0.5 * width_px - d) / edge + 0.5, 0, 1).astype(np.float32))
    return vol


def membranes(shape, centre, radius, thickness, plane_z=None, value=1.0):
    """A vesicle shell (and optionally a flat sheet at z = plane_z) of the given thickness (voxels)."""
    nz, ny, nx = shape
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    d = np.sqrt((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (zz - centre[2]) ** 2)
    vol = value * np.exp(-0.5 * ((d - radius) / (thickness / 2.355)) ** 2)
    if plane_z is not None:
        vol = np.maximum(vol, value * np.exp(-0.5 * ((zz - plane_z + 0 * xx + 0 * yy) / (thickness / 2.355)) ** 2))
    return vol.astype(np.float32)


def blobs(shape, n, radius, value, rng, margin=8):
    nz, ny, nx = shape
    vol = np.zeros(shape, np.float32)
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    for _ in range(n):
        c = (rng.uniform(margin, nx - margin), rng.uniform(margin, ny - margin), rng.uniform(margin, nz - margin))
        d = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2 + (zz - c[2]) ** 2)
        vol += value * np.clip(radius + 0.5 - d, 0, 1)
    return vol


def default_paths(shape, perpendicular=False):
    """Filaments in a (nz, ny, nx) volume, the tilt axis along y (tilt_matrices: YTilt about the specimen's y): a
    straight one 20 deg from the axis rising 8 voxels, a bent one (an arc turning 70 deg), two crossing at 60 deg in one
    plane (touching), a steep one (35 deg out of the plane); perpendicular=True adds one along x (perpendicular to the
    tilt axis in the plane: no information on its height reaches the tomogram - the missing wedge's limit)."""
    nz, ny, nx = shape
    zc = nz / 2

    def along(c, deg, half, dz=0.0, elev=0.0):
        a, e = np.radians(deg), np.radians(elev)
        d = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
        c = np.array([c[0], c[1], c[2]], float)
        return line(c - half * d, c + half * d)
    out = [along((0.17 * nx, ny / 2, zc - 4), 20, 0.42 * ny),
           arc((0.42 * nx + 110, ny / 2, 0), 110, 145, 215, zc + 3, zc + 3),
           along((0.68 * nx, 0.5 * ny, zc), 30, 0.32 * ny),
           along((0.68 * nx, 0.5 * ny, zc), -30, 0.32 * ny),
           along((0.9 * nx, 0.3 * ny, zc), 45, 15, elev=35)]
    if perpendicular:
        out.append(line((14, 0.9 * ny, zc), (nx - 14, 0.9 * ny, zc)))
    return out


def simulate_images(shape=(48, 160, 160), apix=10.0, width_a=60.0, paths=None, noise=1.0, decoys=False,
                    filaments=True, defocus=25000.0, seed=0, tilts=TILTS, perpendicular=False):
    """(tilt images (n, im, im) float32, A (n, 3, 3), shifts (n, 2) Å, paths (voxels), the noiseless volume). The
    images are minus the line integrals (dense = dark), times the CTF of the tilted plane, plus Gaussian noise of
    `noise` x the standard deviation of the filaments' images (the same noise with filaments=False: the control)."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    w = width_a / apix
    paths = default_paths(shape, perpendicular) if paths is None else paths
    fil = tubes(shape, paths, w)
    vol = fil if filaments else np.zeros(shape, np.float32)
    if decoys:
        vol = vol + membranes(shape, (0.25 * nx, 0.3 * ny, nz / 2), 22, 4.0, plane_z=None, value=1.0)
        vol = vol + blobs(shape, 25, 3.0, 0.8, rng)
    A = tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), PSI))
    shifts = np.zeros((len(tilts), 2))
    im = int(1.15 * max(ny, nx))

    def images(v):
        out = -project_volume(v, apix, A, shifts, (im, im))
        if defocus:
            out = ctf_gradient_series(out, apix, A, shifts, [(defocus, defocus, 0.0)] * len(tilts),
                                      Optics(300.0, 2.7, 0.1), HAND, levels=8)
        return out
    ims = images(vol)
    sd = float((ims if filaments and not decoys else images(fil)).std())     # noise: x the filaments' images' sd
    ims = ims + rng.normal(0, noise * sd, ims.shape).astype(np.float32)
    return np.asarray(ims, np.float32), A, shifts, paths, vol


def simulate_tomogram(shape=(48, 160, 160), apix=10.0, width_a=60.0, paths=None, noise=1.0, decoys=False,
                      filaments=True, defocus=25000.0, seed=0, tilts=TILTS, perpendicular=False):
    """(tomogram (nz, ny, nx) float32 WBP, paths (voxels), the noiseless volume) of simulate_images' tilt series."""
    ims, A, shifts, paths, vol = simulate_images(shape, apix, width_a, paths, noise, decoys, filaments, defocus, seed,
                                                 tilts, perpendicular)
    nz = shape[0]
    tomo = reconstruct(list(ims), apix, A, shifts, shape, apix, filt=TiltFilter(thickness_a=nz * apix), device="cpu")
    return tomo, paths, vol


def match(picks_xyz, fid, paths, tol_px):
    """(recall, precision, per path (dominant filament id, its share of the path, the path's recall)): recall = share
    of the paths' points (every 0.25 voxel) within tol_px of the polyline through a filament's picks (in order);
    precision = share of picks within tol_px of a path. All in voxels."""
    from scipy.spatial import cKDTree
    picks_xyz = np.asarray(picks_xyz, np.float64)
    truth = [dense(p) for p in paths]
    allt = np.concatenate(truth)
    prec = float(np.mean(cKDTree(allt).query(picks_xyz)[0] <= tol_px)) if len(picks_xyz) else 0.0
    lines = []
    for f in np.unique(fid):
        q = picks_xyz[fid == f]
        if len(q) > 1:
            lines.append((dense(q, 0.25), f))
        elif len(q):
            lines.append((q, f))
    if not lines:
        return 0.0, prec, [None] * len(paths)
    L = np.concatenate([l for l, _ in lines])
    F = np.concatenate([np.full(len(l), f) for l, f in lines])
    tree = cKDTree(L)
    rec_n, tot, dom = 0, 0, []
    for t in truth:
        d, j = tree.query(t)
        ok = d <= tol_px
        rec_n += int(ok.sum())
        tot += len(t)
        if ok.any():
            ids, cnt = np.unique(F[j[ok]], return_counts=True)
            dom.append((int(ids[np.argmax(cnt)]), round(float(cnt.max()) / len(t), 3), round(float(ok.mean()), 3)))
        else:
            dom.append(None)
    return rec_n / max(tot, 1), prec, dom
