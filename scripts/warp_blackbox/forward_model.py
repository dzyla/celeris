# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reference forward model written from the black-box measurements (records/benchmarks/warp-blackbox-spec.md).

3D point (Angstrom, relative to the tomogram centre) -> 2D position (Angstrom, relative to the image centre) in each
tilt, for a tilt-series XML as WarpTools writes it. Written only from measured behaviour of WarpTools ts_eval_model,
ts_reconstruct and ts_export_particles; analyze.py tests it against every measured case.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- rotations (spec section 2)
def rot_x(a_deg):
    """Right-handed rotation about x: y' = y cos a - z sin a, z' = y sin a + z cos a."""
    a = np.radians(a_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a_deg):
    """The tilt's sense: x' = x cos a - z sin a, z' = x sin a + z cos a (= a right-handed rotation about y by -a)."""
    a = np.radians(a_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def rot_z(a_deg):
    """Right-handed rotation about z: x' = x cos a - y sin a, y' = x sin a + y cos a."""
    a = np.radians(a_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def tilt_matrix(tilt, axis, level_x=0.0, level_y=0.0):
    """M = Rz(axis) . Ry(tilt) . Ry(level_y) . Rx(level_x), rightmost applied first (spec 2.2)."""
    return rot_z(axis) @ rot_y(tilt) @ rot_y(level_y) @ rot_x(level_x)


def angle_matrix(gx, gy, gz):
    """GridAngle rotation G = Rz(gz) . Ry_rh(gy) . Rx(gx), right-handed rotations (Ry_rh(a) = rot_y(-a)); it
    multiplies M from the left in the particle orientation and does not move positions (spec 4)."""
    return rot_z(gz) @ rot_y(-gy) @ rot_x(gx)


# ---------------------------------------------------------------- grids (spec section 3)
def natural_cardinal(n, u):
    """Weights (len(u) x n) of the natural cubic spline through n equally spaced knots on [0, 1], evaluated at u;
    outside [0, 1] the end cubic pieces continue (no clamping). n = 1: constant; n = 2: linear."""
    u = np.atleast_1d(np.asarray(u, float))
    if n == 1:
        return np.ones((len(u), 1))
    knots = np.linspace(0, 1, n)
    from scipy.interpolate import CubicSpline
    w = np.empty((len(u), n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1
        w[:, i] = CubicSpline(knots, e, bc_type="natural", extrapolate=True)(u)
    return w


def cubic_grid(values, u, v, w):
    """values (Depth, Height, Width); u, v, w normalised coordinates (arrays of equal length)."""
    d, h, wd = values.shape
    Wu, Wv, Ww = natural_cardinal(wd, u), natural_cardinal(h, v), natural_cardinal(d, w)
    return np.einsum("zyx,px,py,pz->p", values, Wu, Wv, Ww)


def linear_weights(n, u):
    """Linear interpolation weights on n equally spaced nodes over [0, 1]: below 0 the first segment continues
    (extrapolation), at or above 1 the last node's value holds (spec 3.3)."""
    u = np.atleast_1d(np.asarray(u, float))
    w = np.zeros((len(u), n))
    if n == 1:
        w[:] = 1
        return w
    idx = u * (n - 1)
    i0 = np.clip(np.floor(idx), 0, n - 1).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    t = idx - i0
    t = np.where(i0 == n - 1, 0.0, t)
    r = np.arange(len(u))
    np.add.at(w, (r, i0), 1 - t)
    np.add.at(w, (r, i1), t)
    return w


def linear_grid4(values, u, v, w, t):
    """values (Duration, Depth, Height, Width)."""
    dt, d, h, wd = values.shape
    return np.einsum("tzyx,px,py,pz,pt->p", values, linear_weights(wd, u), linear_weights(h, v),
                     linear_weights(d, w), linear_weights(dt, t))


# ---------------------------------------------------------------- the forward model (spec section 5)
def _arr(xml, key, T, fill=0.0):
    v = xml.get(key)
    return np.full(T, fill, float) if v is None else np.asarray(v, float)


def time_of_dose(dose):
    """Volume-warp time coordinate: (dose - min) / (max - min) over all tilts of the XML, used or not (spec 3.3)."""
    dose = np.asarray(dose, float)
    rng = dose.max() - dose.min()
    return (dose - dose.min()) / rng if rng > 0 else np.zeros_like(dose)


def project(points, xml, image_dims_a, volume_dims_a, orientations=False):
    """points (P x 3) Angstrom from the tomogram centre -> (P x T x 2) Angstrom from the image centre.
    xml: dict with per-tilt arrays angles, axis, offset_x, offset_y, dose; scalars level_x, level_y; grids
    movement_x / movement_y (D, H, W), volume_x / _y / _z (Dt, D, H, W), angle_x / _y / _z (D, H, W); missing
    entries are zero. image_dims_a (W, H), volume_dims_a (X, Y, Z) in Angstrom. orientations=True also returns the
    (P x T x 3 x 3) particle rotation (for a particle with zero Euler angles)."""
    P = np.asarray(points, float)
    ang = np.asarray(xml["angles"], float)
    T = len(ang)
    axis, ox, oy = _arr(xml, "axis", T), _arr(xml, "offset_x", T), _arr(xml, "offset_y", T)
    dose = xml.get("dose")
    tdose = time_of_dose(np.arange(T) if dose is None else dose)
    W, H = image_dims_a
    VX, VY, VZ = volume_dims_a
    tk = np.arange(T) / max(T - 1, 1)                 # tilt index in XML order, normalised (movement, angle grids)
    u3, v3, w3 = P[:, 0] / VX + 0.5, P[:, 1] / VY + 0.5, P[:, 2] / VZ + 0.5
    out = np.zeros((len(P), T, 2))
    rots = np.zeros((len(P), T, 3, 3))
    for i in range(T):
        Q = P.copy()
        for c, key in enumerate(("volume_x", "volume_y", "volume_z")):
            if xml.get(key) is not None:
                Q[:, c] += linear_grid4(np.asarray(xml[key], float), u3, v3, w3, np.full(len(P), tdose[i]))
        M = tilt_matrix(ang[i], axis[i], xml.get("level_x", 0.0), xml.get("level_y", 0.0))
        q = (Q @ M.T)[:, :2]
        q[:, 0] += ox[i]
        q[:, 1] += oy[i]
        uu, vv = q[:, 0] / W + 0.5, q[:, 1] / H + 0.5
        shift = np.zeros_like(q)
        for c, key in enumerate(("movement_x", "movement_y")):
            if xml.get(key) is not None:
                shift[:, c] = cubic_grid(np.asarray(xml[key], float), uu, vv, np.full(len(P), tk[i]))
        out[:, i] = q - shift
        if orientations:
            # GridAngle: x and y both normalised by the tomogram's X extent (spec 4.2)
            g = [np.zeros(len(P)) if xml.get(k) is None else
                 cubic_grid(np.asarray(xml[k], float), (P[:, 0] + VX / 2) / VX, (P[:, 1] + VY / 2) / VX,
                            np.full(len(P), tk[i]))
                 for k in ("angle_x", "angle_y", "angle_z")]
            for p in range(len(P)):
                rots[p, i] = angle_matrix(g[0][p], g[1][p], g[2][p]) @ M
    return (out, rots) if orientations else out


def euler_matrix(rot, tilt, psi):
    """Rotation matrix of RELION-convention (ZYZ) Euler angles in degrees, as WarpTools writes them."""
    a, b, g = np.radians([rot, tilt, psi])
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array([[cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb],
                     [-sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb],
                     [sc, ss, cb]])
