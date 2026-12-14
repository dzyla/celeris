# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""WarpTools tilt-series geometry, written from the black-box specification alone.

Source: records/benchmarks/warp-blackbox-spec.md ("the spec"; WarpTools 2.0.0 measured as a black box) and
its measurement record records/data/warp-blackbox-fixtures.json (112 cases). Section numbers below ("spec
2.2") refer to the spec. No other program's code was used.

What is here (numpy, vectorised over points and tilts; lengths Angstrom, angles degrees):
- `TiltSeries`: the parameters of one tilt-series XML (per-tilt arrays in XML order, level angles, grids) plus the
  image and tomogram sizes, which come from the settings, not the XML (spec 1). `TiltSeries.from_dict` takes the
  fixture layout, `read_tilt_series_xml` the XML fields the spec names.
- `project`: 3D point -> 2D position in every tilt (spec 2.3, 3.2-3.4, 5), optionally the depth q_z (spec 2.4).
- `particle_rotations` / `particle_euler`: orientation of a particle with zero input angles (spec 4.2).
- `natural_cubic_weights`, `multilinear_weights`, `eval_cubic_grid`, `eval_multilinear_grid`: grid evaluation (spec
  3.2, 3.3, 3.5).
- Conventions: tomogram voxels (1.2), image pixels (1.3), STAR coordinates (1.4), defocus (2.4).
- Import rules: mdoc -> XML lists (6.1), IMOD .xf / .tlt -> XML lists (6.2).

Outside the measured domain the functions refuse (ValueError) rather than pick a rule: see spec 8 and the docstrings.
"""
from __future__ import annotations

import dataclasses
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TIE_ULPS = 64           # |D / (2 a) - (n + 1/2)| <= TIE_ULPS x eps x D / (2 a) is a rounding tie of the tomogram size
#                         (spec 1.2): only floating-point error of an exact tie (D = px x apix) falls inside
ROTATION_TOL = 1e-5     # an .xf matrix further than this from [[c, -s], [s, c]] is not a pure rotation (spec 6.2);
#                         covers the 7 decimals .xf files are written with, not a real scale or shear

PER_TILT = ("angles", "dose", "use", "axis", "offset_x", "offset_y")
CUBIC_GRIDS = ("movement_x", "movement_y", "angle_x", "angle_y", "angle_z")     # [Depth][Height][Width]
VOLUME_GRIDS = ("volume_x", "volume_y", "volume_z")                              # [Duration][Depth][Height][Width]
XML_ARRAYS = {"angles": "Angles", "dose": "Dose", "use": "UseTilt", "axis": "AxisAngle",
              "offset_x": "AxisOffsetX", "offset_y": "AxisOffsetY"}
XML_GRIDS = {"movement_x": "GridMovementX", "movement_y": "GridMovementY",
             "angle_x": "GridAngleX", "angle_y": "GridAngleY", "angle_z": "GridAngleZ",
             "volume_x": "GridVolumeWarpX", "volume_y": "GridVolumeWarpY", "volume_z": "GridVolumeWarpZ"}


# ---------------------------------------------------------------- rotations (spec 2.2)

def rot_x(a) -> np.ndarray:
    """Rx(a) of spec 2.2 (right-handed about x), a in degrees; array input gives (..., 3, 3)."""
    a = np.radians(np.asarray(a, dtype=float))
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def rot_y(a) -> np.ndarray:
    """Ry(a) of spec 2.2: [[cos a, 0, -sin a], [0, 1, 0], [sin a, 0, cos a]] - a right-handed rotation by -a."""
    a = np.radians(np.asarray(a, dtype=float))
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, -s], -1), np.stack([z, o, z], -1), np.stack([s, z, c], -1)], -2)


def rot_z(a) -> np.ndarray:
    """Rz(a) of spec 2.2 (right-handed about z), a in degrees; array input gives (..., 3, 3)."""
    a = np.radians(np.asarray(a, dtype=float))
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def tilt_matrices(angles, axis_angles, level_x: float = 0.0, level_y: float = 0.0) -> np.ndarray:
    """M_k = Rz(AxisAngle_k) Ry(Angle_k) Ry(LevelAngleY) Rx(LevelAngleX), (T, 3, 3) (spec 2.2; rightmost first).

    The pivot is the tomogram centre. Evidence: fixture group "geometry", 36 cases, max residual 0.0006 A.
    """
    angles = np.atleast_1d(np.asarray(angles, dtype=float))
    axis = np.broadcast_to(np.asarray(axis_angles, dtype=float), angles.shape)
    return rot_z(axis) @ rot_y(angles) @ rot_y(level_y) @ rot_x(level_x)


def euler_matrix(rot, tilt, psi) -> np.ndarray:
    """RELION-convention (ZYZ) Euler matrix, E = Rz(-psi) Ry(tilt) Rz(-rot) in the matrices of spec 2.2 (spec 4.2)."""
    return rot_z(-np.asarray(psi, dtype=float)) @ rot_y(tilt) @ rot_z(-np.asarray(rot, dtype=float))


def euler_from_matrix(R) -> np.ndarray:
    """(rot, tilt, psi) in degrees with euler_matrix(rot, tilt, psi) = R; R (..., 3, 3) -> (..., 3).

    The triple WarpTools prints (spec 4.2): tilt in [0, 180]; rot, psi in (-180, 180] (an exact -180 is given as
    +180); at tilt 0 or 180 rot = 0 and psi holds the in-plane angle. Example: Rz(10) Ry(-3) -> (180, 3, 170).
    Evidence: 5135 printed triples of the fixture's angle / combined cases (1035 with tilt > 90; 10 at tilt 0 and 10
    at tilt 180). Near +-180 a printed value can still differ by the 360 wrap within rounding.
    """
    R = np.asarray(R, dtype=float)
    sin_t = np.hypot(R[..., 2, 0], R[..., 2, 1])
    tilt = np.degrees(np.arctan2(sin_t, R[..., 2, 2]))
    lock = sin_t <= 64 * np.finfo(float).eps        # tilt 0 / 180 up to roundoff only
    rot = np.where(lock, 0.0, np.degrees(np.arctan2(R[..., 2, 1], R[..., 2, 0])))
    psi = np.degrees(np.arctan2(R[..., 1, 2], -R[..., 0, 2]))
    # tilt 0: E = Rz(-psi - rot); tilt 180: E = Rz(rot - psi) diag(-1, 1, -1). With rot = 0 psi is read from row 0.
    psi_lock0 = np.degrees(np.arctan2(R[..., 0, 1], R[..., 0, 0]))
    psi_lock180 = np.degrees(np.arctan2(R[..., 0, 1], -R[..., 0, 0]))
    psi = np.where(lock, np.where(R[..., 2, 2] > 0, psi_lock0, psi_lock180), psi)
    rot, psi = (np.where(x <= -180.0, x + 360.0, x) for x in (rot, psi))     # (-180, 180]: -180 is printed as +180
    return np.stack([rot, tilt, psi], -1)


# ---------------------------------------------------------------- grid evaluation (spec 3.2, 3.3, 3.5)

def _spline_operator(n: int) -> np.ndarray:
    """(n, n) matrix S with m = S y: second derivatives of the natural cubic spline on n equal nodes (spec 3.5)."""
    S = np.zeros((n, n))
    if n < 3:
        return S
    h = 1.0 / (n - 1)
    A = 4.0 * np.eye(n - 2) + np.eye(n - 2, k=1) + np.eye(n - 2, k=-1)
    C = np.zeros((n - 2, n))
    for j in range(1, n - 1):
        C[j - 1, j - 1:j + 2] = (1.0, -2.0, 1.0)
    S[1:-1] = np.linalg.solve(A, C) * (6.0 / h ** 2)
    return S


def natural_cubic_weights(c, n: int) -> np.ndarray:
    """Weights B (..., n) with s(c) = B @ y for the natural cubic interpolating spline on n nodes at j / (n - 1).

    Spec 3.5: m_0 = m_{n-1} = 0, m_{j-1} + 4 m_j + m_{j+1} = 6 (y_{j-1} - 2 y_j + y_{j+1}) / h^2; segment
    j = floor(c / h) clamped to 0..n-2, so outside [0, 1] the end pieces continue (no clamping). n = 2: linear
    interpolation and extrapolation; n = 1: the constant.
    """
    c = np.asarray(c, dtype=float)
    if n < 1:
        raise ValueError("a grid axis needs at least one node")
    if n == 1:
        return np.ones(c.shape + (1,))
    if n == 2:                               # m = 0: the line through both nodes, also outside [0, 1]
        return np.stack([1.0 - c, c], -1)
    h = 1.0 / (n - 1)
    j = np.clip(np.floor(c / h), 0, n - 2).astype(np.intp)
    a = (j + 1) * h - c                      # t_{j+1} - t
    b = c - j * h                            # t - t_j
    S = _spline_operator(n)
    cm0 = a ** 3 / (6 * h) - a * h / 6       # coefficient of m_j
    cm1 = b ** 3 / (6 * h) - b * h / 6       # coefficient of m_{j+1}
    B = cm0[..., None] * S[j] + cm1[..., None] * S[j + 1]
    eye = np.eye(n)
    return B + (a / h)[..., None] * eye[j] + (b / h)[..., None] * eye[j + 1]


def multilinear_weights(c, n: int) -> np.ndarray:
    """Weights (..., n) of the volume-warp linear rule along one axis (spec 3.3).

    f = c (n - 1); i0 = clamp(floor(f), 0, n - 1); i1 = min(i0 + 1, n - 1); w = f - i0; i0 = n - 1 -> the last node
    (c >= 1 holds the last value), otherwise (1 - w) node[i0] + w node[i1] (c < 0 extrapolates the first segment).
    """
    c = np.asarray(c, dtype=float)
    if n < 1:
        raise ValueError("a grid axis needs at least one node")
    f = c * (n - 1)
    i0 = np.clip(np.floor(f), 0, n - 1).astype(np.intp)
    i1 = np.minimum(i0 + 1, n - 1)
    w = f - i0
    last = i0 == n - 1
    eye = np.eye(n)
    W = (1 - w)[..., None] * eye[i0] + w[..., None] * eye[i1]
    return np.where(last[..., None], eye[n - 1], W)


def eval_cubic_grid(grid, u, v, t) -> np.ndarray:
    """Tensor-product natural cubic spline of a [Depth][Height][Width] grid at (u: Width, v: Height, t: Depth).

    u, v, t broadcast together; the result has their broadcast shape (spec 3.2, 3.5; the order of the axes does not
    matter, the value is linear in each axis's weights).
    """
    g = np.asarray(grid, dtype=float)
    if g.ndim != 3:
        raise ValueError(f"a cubic grid is [Depth][Height][Width], got {g.ndim} dimensions")
    u, v, t = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (u, v, t)))
    nd, nh, nw = g.shape
    return np.einsum("...d,...h,...w,dhw->...", natural_cubic_weights(t, nd), natural_cubic_weights(v, nh),
                     natural_cubic_weights(u, nw), g, optimize=True)


def eval_multilinear_grid(grid, u, v, s, tau) -> np.ndarray:
    """Multilinear value of a [Duration][Depth][Height][Width] grid at (u: Width, v: Height, s: Depth, tau: Duration).

    Spec 3.3 per-axis rule (`multilinear_weights`); inputs broadcast together.
    """
    g = np.asarray(grid, dtype=float)
    if g.ndim != 4:
        raise ValueError(f"a volume grid is [Duration][Depth][Height][Width], got {g.ndim} dimensions")
    u, v, s, tau = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (u, v, s, tau)))
    nr, nd, nh, nw = g.shape
    return np.einsum("...r,...d,...h,...w,rdhw->...", multilinear_weights(tau, nr), multilinear_weights(s, nd),
                     multilinear_weights(v, nh), multilinear_weights(u, nw), g, optimize=True)


# ---------------------------------------------------------------- the tilt series

@dataclasses.dataclass
class TiltSeries:
    """Parameters of one WarpTools tilt-series XML (spec 2.1, 3.1, 5).

    Per-tilt arrays are in XML order (length T, every tilt, used or not). Grids are None when absent (= zero); cubic
    grids are [Depth][Height][Width], volume warps [Duration][Depth][Height][Width]. `image_dims_a` (W, H) and
    `volume_dims_a` (DX, DY, DZ) are raw image pixels x unbinned pixel size and settings tomo_dimensions x unbinned
    pixel size (spec 1): the XML's ImageDimensionsAngstrom / VolumeDimensionsAngstrom are not these. `dose` None =
    no Dose list. `grid_ctf_um` is a constant GridCTF (spec 2.4; spatial / temporal GridCTF grids were not measured).
    """
    angles: np.ndarray
    image_dims_a: tuple
    volume_dims_a: tuple
    dose: np.ndarray | None = None
    use: np.ndarray | None = None
    axis: np.ndarray | None = None
    offset_x: np.ndarray | None = None
    offset_y: np.ndarray | None = None
    level_x: float = 0.0
    level_y: float = 0.0
    movement_x: np.ndarray | None = None
    movement_y: np.ndarray | None = None
    angle_x: np.ndarray | None = None
    angle_y: np.ndarray | None = None
    angle_z: np.ndarray | None = None
    volume_x: np.ndarray | None = None
    volume_y: np.ndarray | None = None
    volume_z: np.ndarray | None = None
    grid_ctf_um: float = 0.0
    movie_paths: tuple | None = None

    def __post_init__(self):
        self.angles = _per_tilt(self.angles, "angles", float)
        T = self.angles.size
        if T == 0:
            raise ValueError("a tilt series needs at least one tilt")
        for name in ("axis", "offset_x", "offset_y"):
            val = getattr(self, name)
            setattr(self, name, np.zeros(T) if val is None else _per_tilt(val, name, float))
        self.use = np.ones(T, bool) if self.use is None else _per_tilt(self.use, "use", bool)
        if self.dose is not None:
            self.dose = _per_tilt(self.dose, "dose", float)
        for name in PER_TILT:
            val = getattr(self, name)
            if val is not None and val.size != T:
                raise ValueError(f"{name} has {val.size} values for {T} tilts")
        if self.movie_paths is not None:
            self.movie_paths = tuple(str(x) for x in self.movie_paths)
            if len(self.movie_paths) != T:
                raise ValueError(f"movie_paths has {len(self.movie_paths)} entries for {T} tilts")
        for name in CUBIC_GRIDS + VOLUME_GRIDS:
            val = getattr(self, name)
            if val is not None:
                val = np.asarray(val, dtype=float)
                want = 3 if name in CUBIC_GRIDS else 4
                if val.ndim != want or 0 in val.shape:
                    raise ValueError(f"{name} must be a non-empty {want}-dimensional grid, got shape {val.shape}")
                setattr(self, name, val)
        self.image_dims_a = tuple(float(x) for x in self.image_dims_a)
        self.volume_dims_a = tuple(float(x) for x in self.volume_dims_a)
        if len(self.image_dims_a) != 2 or len(self.volume_dims_a) != 3:
            raise ValueError("image_dims_a is (W, H) and volume_dims_a (DX, DY, DZ), in Angstrom")
        if min(self.image_dims_a + self.volume_dims_a) <= 0:
            raise ValueError("image and tomogram sizes must be positive")
        self.level_x, self.level_y = float(self.level_x), float(self.level_y)
        self.grid_ctf_um = float(self.grid_ctf_um)

    @property
    def n_tilts(self) -> int:
        return int(self.angles.size)

    @classmethod
    def from_dict(cls, xml: dict, image_dims_a, volume_dims_a) -> "TiltSeries":
        """From the fixture layout (spec 9): keys angles, dose, use, axis, offset_x/_y, level_x/_y, grids; absent = 0."""
        known = (set(PER_TILT) | {"level_x", "level_y", "grid_ctf_um", "movie_paths"} | set(CUBIC_GRIDS)
                 | set(VOLUME_GRIDS))
        unknown = set(xml) - known
        if unknown:
            raise ValueError(f"unknown tilt-series keys: {sorted(unknown)}")
        return cls(image_dims_a=image_dims_a, volume_dims_a=volume_dims_a, **xml)

    def tilt_time(self) -> np.ndarray:
        """t_k = k / (T - 1), the XML index normalised (spec 3.2, 4.2; disabled tilts keep their index).

        T = 1 is outside the measured domain (spec 5): refused here; callers whose grids have a single node along the
        tilt axis do not need t.
        """
        T = self.n_tilts
        if T < 2:
            raise ValueError("k / (T - 1) is undefined for a single-tilt series (not measured, spec 5 / 8)")
        return np.arange(T) / (T - 1)

    def dose_time(self) -> np.ndarray:
        """tau_k = (Dose_k - min Dose) / (max Dose - min Dose) over all T tilts, used or not (spec 3.3).

        Disabled tilts count at both ends (spec 3.3: disabling the maximum-dose, the minimum-dose, both or the
        second-lowest tilt all fit). No Dose list or all doses equal: not measured (spec 5, 8), refused.
        """
        if self.dose is None:
            raise ValueError("the volume-warp time needs a Dose list (no Dose list was not measured, spec 5)")
        lo, hi = float(self.dose.min()), float(self.dose.max())
        if hi <= lo:
            raise ValueError("all doses are equal: the volume-warp time is undefined (not measured, spec 5 / 8)")
        return (self.dose - lo) / (hi - lo)

    def matrices(self) -> np.ndarray:
        """M_k for every tilt, (T, 3, 3) (spec 2.2)."""
        return tilt_matrices(self.angles, self.axis, self.level_x, self.level_y)

    def _depth_coord(self, grid) -> np.ndarray:
        return np.zeros(self.n_tilts) if grid.shape[0] == 1 else self.tilt_time()

    def volume_warp(self, points) -> np.ndarray:
        """w_k(P) = (warpX, warpY, warpZ), (N, T, 3), Angstrom added to P before any rotation (spec 3.3).

        Coordinates u = X / DX + 1/2, v = Y / DY + 1/2, s = Z / DZ + 1/2 (tomogram size), time tau_k (`dose_time`);
        multilinear with the spec's extrapolation (first segment continued below 0, last node held from 1).
        """
        P = _points(points)
        T = self.n_tilts
        w = np.zeros((P.shape[0], T, 3))
        grids = (self.volume_x, self.volume_y, self.volume_z)
        if all(g is None for g in grids):
            return w
        DX, DY, DZ = self.volume_dims_a
        u, v, s = (P[:, 0] / DX + 0.5)[:, None], (P[:, 1] / DY + 0.5)[:, None], (P[:, 2] / DZ + 0.5)[:, None]
        for c, g in enumerate(grids):
            if g is None:
                continue
            tau = np.zeros(T) if g.shape[0] == 1 else self.dose_time()
            w[:, :, c] = eval_multilinear_grid(g, u, v, s, tau[None, :])
        return w

    def movement(self, x_pre, y_pre) -> np.ndarray:
        """m = (GridMovementX, GridMovementY) at the pre-movement position, (N, T, 2) for (N, T) inputs (spec 3.2).

        u = x_pre / W + 1/2, v = y_pre / H + 1/2 (image size), t = k / (T - 1) (XML index); natural cubic, end pieces
        continued outside [0, 1].
        """
        x_pre, y_pre = np.asarray(x_pre, dtype=float), np.asarray(y_pre, dtype=float)
        W, H = self.image_dims_a
        out = np.zeros(x_pre.shape + (2,))
        for c, g in enumerate((self.movement_x, self.movement_y)):
            if g is not None:
                out[..., c] = eval_cubic_grid(g, x_pre / W + 0.5, y_pre / H + 0.5, self._depth_coord(g))
        return out

    def angle_grids(self, points) -> np.ndarray:
        """(gx, gy, gz) in degrees, (N, T, 3): GridAngleX / Y / Z by natural cubic splines (spec 4.2).

        u = (X + DX/2) / DX, v = (Y + DY/2) / DX (both over the tomogram X size), t = k / (T - 1); X, Y of the input
        point P, not of the volume-warped P + w (spec 4.2: P fits the combined cases to 2.0e-6, P + w misses by
        0.0025-0.0139).
        """
        P = _points(points)
        DX, DY, _ = self.volume_dims_a
        u, v = ((P[:, 0] + DX / 2) / DX)[:, None], ((P[:, 1] + DY / 2) / DX)[:, None]
        out = np.zeros((P.shape[0], self.n_tilts, 3))
        for c, g in enumerate((self.angle_x, self.angle_y, self.angle_z)):
            if g is not None:
                out[..., c] = eval_cubic_grid(g, u, v, self._depth_coord(g)[None, :])
        return out


def _per_tilt(val, name: str, dtype) -> np.ndarray:
    arr = np.asarray(val, dtype=dtype)
    if arr.ndim > 1:
        raise ValueError(f"{name} is one value per tilt, got shape {arr.shape}")
    return np.atleast_1d(arr)


def _points(points) -> np.ndarray:
    P = np.asarray(points, dtype=float)
    if P.ndim == 1:
        P = P[None, :]
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"points are (N, 3) Angstrom from the tomogram centre, got shape {P.shape}")
    return P


# ---------------------------------------------------------------- forward model (spec 2.3, 3.4, 5)

def _rigid(series: TiltSeries, points) -> np.ndarray:
    """q = M_k (P + w_k(P)), (N, T, 3) (spec 2.3)."""
    P = _points(points)
    return np.einsum("tij,ntj->nti", series.matrices(), P[:, None, :] + series.volume_warp(P))


def project(series: TiltSeries, points, *, depth: bool = False):
    """2D positions (N, T, 2), Angstrom from the image centre, of points (N, 3) Angstrom from the tomogram centre.

    Spec 2.3 / 3.4 / 5: q = M_k (P + w_k(P)); pre = (q_x + AxisOffsetX_k, q_y + AxisOffsetY_k); xy = pre - m(pre, k).
    Dense over all T tilts in XML order; tilts with UseTilt False are computed too (ts_eval_model leaves them out:
    mask with `series.use`). depth=True also returns q_z (N, T), larger q_z = larger defocus (spec 2.4).
    Evidence: all 112 fixture cases (max residual 0.0039 A against the 0.005 A tolerance).
    """
    q = _rigid(series, points)
    x_pre = q[..., 0] + series.offset_x[None, :]
    y_pre = q[..., 1] + series.offset_y[None, :]
    xy = np.stack([x_pre, y_pre], -1) - series.movement(x_pre, y_pre)
    return (xy, q[..., 2]) if depth else xy


def defocus_u(series: TiltSeries, points) -> np.ndarray:
    """Per-particle defocusU (Angstrom), (N, T): GridCTF (um) x 1e4 + q_z (spec 2.4).

    Only defocusU with a constant GridCTF was measured; defocusV, the astigmatism angle and spatial / temporal GridCTF
    grids were not, so they are not provided.
    """
    return series.grid_ctf_um * 1e4 + _rigid(series, points)[..., 2]       # q_z needs no movement grid


def particle_rotations(series: TiltSeries, points) -> np.ndarray:
    """Rotation (N, T, 3, 3) printed for a particle with zero input Euler angles: R_k = G M_k (spec 4.2).

    G = Rz(gz) Ry(-gy) Rx(gx) (Ry of spec 2.2, so Ry(-gy) is a right-handed rotation by gy) with the GridAngle values
    of `TiltSeries.angle_grids`. GridAngle grids change no position (spec 4.1). Non-zero input particle angles were
    not measured: no such argument is offered.
    """
    g = series.angle_grids(points)
    G = rot_z(g[..., 2]) @ rot_y(-g[..., 1]) @ rot_x(g[..., 0])
    return G @ series.matrices()[None]


def particle_euler(series: TiltSeries, points) -> np.ndarray:
    """(rot, tilt, psi) degrees, (N, T, 3), of `particle_rotations` (RELION ZYZ) in the branch WarpTools prints
    (spec 4.2, `euler_from_matrix`)."""
    return euler_from_matrix(particle_rotations(series, points))


def project_fixture(points_a, xml: dict, image_dims_a, volume_dims_a, orientations: bool = False):
    """Adapter for scripts/warp_blackbox/check_fixtures.py: f(points, xml, image_dims_a, volume_dims_a, orientations).

    Returns positions (P, T, 2) and, with orientations=True, rotation matrices (P, T, 3, 3), over all T tilts.
    """
    series = TiltSeries.from_dict(xml, image_dims_a, volume_dims_a)
    pos = project(series, points_a)
    return (pos, particle_rotations(series, points_a)) if orientations else pos


# ---------------------------------------------------------------- pixel conventions (spec 1)

def tomogram_shape(volume_dims_a, a: float, *, tie: str | None = None) -> tuple:
    """Voxels per axis of a reconstruction at pixel size a: N_c = 2 round(D_c / (2 a)), round half to even (spec 1.2).

    Ties (D_c / (2 a) = n + 1/2, up to floating-point error of D = px x apix) go to the even one of n, n + 1: measured
    on 10 of 10 ties (170.5 -> 170, 171.5 -> 172, 67.5 -> 68, 257.5 -> 258, ...). tie=None and tie="even" are that
    rule; tie="down" (always n) is kept for callers of the earlier signature and is not WarpTools' rule. Values within
    TIE_ULPS of a half-integer count as ties (D = px x apix carries floating-point error of that size).
    """
    if tie not in (None, "down", "even"):
        raise ValueError("tie is None, 'down' or 'even'")
    out = []
    for D in np.asarray(volume_dims_a, dtype=float).reshape(-1):
        r = D / (2 * a)
        n = math.floor(r)
        if abs(r - n - 0.5) <= TIE_ULPS * np.finfo(float).eps * max(r, 1.0):
            out.append(2 * (n if tie == "down" or n % 2 == 0 else n + 1))
        else:
            out.append(2 * int(math.floor(r + 0.5)))
    return tuple(out)


def voxel_from_centered(points, volume_dims_a, a: float) -> np.ndarray:
    """Voxel index v_c = (P_c + D_c / 2) / a (integer index = voxel centre; centre at D / 2, not N a / 2; spec 1.2)."""
    return (np.asarray(points, dtype=float) + np.asarray(volume_dims_a, dtype=float) / 2) / a


def centered_from_voxel(voxels, volume_dims_a, a: float) -> np.ndarray:
    """P_c = v_c a - D_c / 2 (spec 1.2)."""
    return np.asarray(voxels, dtype=float) * a - np.asarray(volume_dims_a, dtype=float) / 2


def pixel_from_centered(xy, image_px, apix: float) -> np.ndarray:
    """(col, row) = (width_px / 2 + x / apix, height_px / 2 + y / apix): zero-based, integer = pixel centre, MRC row
    order with no y flip (spec 1.3). Image pixels at a binned size a' use the same rule with a' (spec 1.5)."""
    return np.asarray(image_px, dtype=float) / 2 + np.asarray(xy, dtype=float) / apix


def centered_from_pixel(colrow, image_px, apix: float) -> np.ndarray:
    """(x, y) = ((col - width_px / 2) apix, (row - height_px / 2) apix) (spec 1.3)."""
    return (np.asarray(colrow, dtype=float) - np.asarray(image_px, dtype=float) / 2) * apix


def centered_from_star(coords_px, coords_angpix: float, volume_dims_a) -> np.ndarray:
    """P = c a_c - D / 2 for rlnCoordinateX/Y/Z in pixels at --coords_angpix a_c (spec 1.4).

    Limit: measured with coords_angpix 4 and output_angpix 4 only; exported boxes put P at pixel box / 2 (even box).
    """
    return np.asarray(coords_px, dtype=float) * coords_angpix - np.asarray(volume_dims_a, dtype=float) / 2


def star_from_centered(points, coords_angpix: float, volume_dims_a) -> np.ndarray:
    """c = (P + D / 2) / a_c, the inverse of `centered_from_star` (spec 1.4)."""
    return (np.asarray(points, dtype=float) + np.asarray(volume_dims_a, dtype=float) / 2) / coords_angpix


# ---------------------------------------------------------------- reading the XML fields the spec names (spec 2.1, 3.1)

def _floats(text: str) -> np.ndarray:
    return np.array([float(x) for x in re.split(r"[\s,]+", (text or "").strip()) if x], dtype=float)


def _list_lines(text: str) -> list:
    """A per-tilt list element's text: one value per line (spec 3.1)."""
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _line_floats(text: str) -> np.ndarray:
    vals = _list_lines(text)
    try:
        return np.array([float(x) for x in vals], dtype=float)
    except ValueError:
        raise ValueError(f"a per-tilt list holds one number per line, got {vals[:3]}") from None


def _bools(text: str) -> np.ndarray:
    vals = _list_lines(text)
    bad = [x for x in vals if x.lower() not in ("true", "false")]
    if bad:
        raise ValueError(f"UseTilt values must be True / False, got {bad[:3]}")
    return np.array([x.lower() == "true" for x in vals], dtype=bool)


def _read_grid(el: ET.Element, volume: bool) -> np.ndarray:
    """A grid element (spec 3.1): Width / Height / Depth [/ Duration], dense Node children X Y Z [W] Value."""
    try:
        dims = [int(el.attrib[k]) for k in (("Duration",) if volume else ()) + ("Depth", "Height", "Width")]
    except KeyError as e:
        raise ValueError(f"{el.tag} has no {e.args[0]} attribute (spec 3.1)") from None
    for m in ("MarginX", "MarginY", "MarginZ"):
        if float(el.attrib.get(m, 0) or 0) != 0:
            raise ValueError(f"{el.tag} has {m} = {el.attrib[m]}: non-zero margins were not measured (spec 8)")
    if min(dims) < 1:
        raise ValueError(f"{el.tag} has an empty axis: {dims}")
    g = np.full(dims, np.nan)
    seen = np.zeros(dims, bool)
    idx_keys = (("W",) if volume else ()) + ("Z", "Y", "X")
    for node in el.findall("Node"):
        try:
            idx = tuple(int(node.attrib[k]) for k in idx_keys)
            val = float(node.attrib["Value"])
        except KeyError as e:
            raise ValueError(f"{el.tag} node without {e.args[0]} (spec 3.1)") from None
        if any(i < 0 or i >= n for i, n in zip(idx, dims)):
            raise ValueError(f"{el.tag} node {idx} outside the grid {dims}")
        if seen[idx]:
            raise ValueError(f"{el.tag} has node {idx} twice: duplicate nodes were not measured (spec 3.1)")
        seen[idx] = True
        g[idx] = val
    if not seen.all():
        raise ValueError(f"{el.tag} is sparse ({int(seen.sum())} of {seen.size} nodes): not measured (spec 3.1)")
    return g


def _unset(g: np.ndarray) -> bool:
    """An unset grid is written 1 x 1 x 1 (x 1) with one node of value 0 (spec 3.1)."""
    return g.size == 1 and float(g.flat[0]) == 0.0


def read_tilt_series_xml(source, image_dims_a, volume_dims_a) -> TiltSeries:
    """TiltSeries from a WarpTools tilt-series XML (path or text): a geometry reader of the fields the spec names.

    source: a path, the file's bytes, or its text (UTF-8, a byte-order mark allowed; spec 3.1).
    Layout (spec 3.1): scalars and vectors are attributes of the root `<TiltSeries>` (vectors comma + space
    separated) - LevelAngleX / LevelAngleY are read (spec 2.2); per-tilt lists are child elements whose text holds one
    value per line - Angles, Dose, UseTilt (True / False), AxisAngle, AxisOffsetX, AxisOffsetY, MoviePath; grids
    GridMovementX/Y, GridAngleX/Y/Z (Width Height Depth + margins), GridVolumeWarpX/Y/Z (Width Height Depth
    Duration) with `<Node X Y Z [W] Value>` children placed by their index attributes (any node order; spec 3.1), and
    GridCTF (defocus in um, constant only, spec 2.4). An unset grid (1 x 1 x 1, value 0) is read as absent. A missing
    list or grid takes the defaults of spec 5 (zero; every tilt used; no Dose list).
    image_dims_a / volume_dims_a are the settings sizes (raw image pixels and tomo_dimensions x unbinned pixel size,
    spec 1); the XML's ImageDimensionsAngstrom / VolumeDimensionsAngstrom are ignored, as by ts_eval_model (spec 1).
    Refused (not measured, spec 8): sparse or duplicate grid nodes, non-zero grid margins, a GridCTF that varies.
    Not read: `<CTF>` parameters (not used by the spec), the other grids (GridCTFDefocusDelta, GridDoseBfacs, ...),
    FOVFraction, MagnificationCorrection (no effect on ts_eval_model positions or, at 1.02 / 0 / 0 / 1, on 2D export
    positions; its effect on ts_reconstruct is not resolved), AreAnglesInverted and PlaneNormal (no effect on
    ts_eval_model positions at the values probed; reconstruction not tested).
    Scope: the point model of spec 5. Settings --bin (pre-binning), ts_reconstruct's own position sampling and
    residuals (spec 7, 8) and odd raw-size reconstructions at the raw pixel size are outside it.
    """
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif isinstance(source, Path) or not str(source).lstrip("\ufeff \t\r\n").startswith("<"):
        data = Path(source).read_bytes()                 # expat reads the BOM and the declared encoding
    else:
        data = str(source).lstrip("\ufeff").encode("utf-8")
    root = ET.fromstring(data)
    if root.tag != "TiltSeries":
        found = root.find(".//TiltSeries")
        if found is None:
            raise ValueError(f"no <TiltSeries> element (root is <{root.tag}>)")
        root = found
    kw: dict = {"level_x": float(root.attrib.get("LevelAngleX", 0) or 0),
                "level_y": float(root.attrib.get("LevelAngleY", 0) or 0)}
    for key, tag in XML_ARRAYS.items():
        el = root.find(tag)
        if el is not None:                   # a present list is used as it is (an empty one fails the length check)
            kw[key] = _bools(el.text) if key == "use" else _line_floats(el.text)
    if "angles" not in kw:
        raise ValueError("the tilt series has no Angles list")
    el = root.find("MoviePath")
    if el is not None:
        kw["movie_paths"] = tuple(_list_lines(el.text))
    for key, tag in XML_GRIDS.items():
        el = root.find(tag)
        if el is not None:
            g = _read_grid(el, volume=key in VOLUME_GRIDS)
            if not _unset(g):
                kw[key] = g
    el = root.find("GridCTF")
    if el is not None:
        g = _read_grid(el, volume=False)
        if np.ptp(g) != 0:
            raise ValueError("GridCTF varies over its nodes: spatial / temporal GridCTF grids were not measured "
                             "(spec 2.4, 8)")
        kw["grid_ctf_um"] = float(g.flat[0])
    return TiltSeries(image_dims_a=image_dims_a, volume_dims_a=volume_dims_a, **kw)


# ---------------------------------------------------------------- import rules (spec 6)

_AXIS_RE = re.compile(r"Tilt\s+axis\s+angle\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", re.I)


def read_mdoc(text: str) -> tuple:
    """(TiltAngle per section in file order, header "Tilt axis angle" or None) from mdoc text (spec 6.1).

    The header is the part before the first `[ZValue` section; each `[ZValue = n]` section's `TiltAngle = x` is
    one tilt, in the order of the file (the acquisition index of spec 6.1).
    """
    head, _, body = text.partition("[ZValue")
    m = _AXIS_RE.search(head)
    axis = float(m.group(1)) if m else None
    angles = []
    for sec in re.split(r"^\s*\[ZValue[^\]]*\]", "[ZValue" + body if body else "", flags=re.M)[1:]:
        hit = re.search(r"^\s*TiltAngle\s*=\s*(\S+)", sec, flags=re.M)
        if hit is None:
            raise ValueError("an mdoc section has no TiltAngle")
        angles.append(float(hit.group(1)))
    return np.array(angles, dtype=float), axis


def import_mdoc(tilt_angles, tilt_exposure: float, axis_angle: float | None = None, *, invert: bool = True,
                override_axis: float | None = None) -> dict:
    """XML lists that ts_import writes from mdoc values (spec 6.1); arrays in XML order.

    tilt_angles: mdoc TiltAngle in mdoc order (the acquisition index = position in the mdoc; spec 6.1 notes that mdoc
    order, ZValue and DateTime were not separated). Rows are sorted by mdoc TiltAngle ascending; Angle = -TiltAngle
    (invert, the default) or TiltAngle (--dont_invert); Dose = acquisition index x tilt_exposure (PriorRecordDose is not
    used); AxisAngle = the header's "Tilt axis angle" (axis_angle; None = the header has none, which gives 0), or
    override_axis (--override_axis) when given.
    Refused: equal tilt angles (sort order of ties not measured).
    Returns {"angles", "dose", "axis", "order"} with order[k] = the mdoc position of XML row k.
    """
    t = np.asarray(tilt_angles, dtype=float).reshape(-1)
    if t.size == 0:
        raise ValueError("no tilts")
    if np.unique(t).size != t.size:
        raise ValueError("equal mdoc tilt angles: the order ts_import gives ties was not measured (spec 6.1)")
    axis = override_axis if override_axis is not None else (0.0 if axis_angle is None else axis_angle)
    order = np.argsort(t, kind="stable")
    return {"angles": -t[order] if invert else t[order].copy(),
            "dose": order.astype(float) * float(tilt_exposure),
            "axis": np.full(t.size, float(axis)),
            "order": order}


def read_xf(text: str) -> np.ndarray:
    """IMOD .xf rows (T, 6): a11 a12 a21 a22 dx dy (six finite numbers per non-empty line)."""
    rows = [_floats(line) for line in text.splitlines() if line.strip()]
    if any(r.size != 6 for r in rows):
        raise ValueError(".xf rows must have 6 numbers")
    out = np.array(rows, dtype=float).reshape(-1, 6)
    if not np.isfinite(out).all():
        raise ValueError(".xf holds a value that is not finite")
    return out


def read_tlt(text: str) -> np.ndarray:
    """IMOD .tlt: one finite angle per non-empty line."""
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if any(len(r) != 1 for r in rows):
        raise ValueError(".tlt lines must hold one angle each")
    out = np.array([float(r[0]) for r in rows], dtype=float)
    if not np.isfinite(out).all():
        raise ValueError(".tlt holds a value that is not finite")
    return out


def import_imod_alignments(xf, tlt, alignment_angpix: float) -> dict:
    """XML lists that ts_import_alignments writes from IMOD .xf + .tlt (spec 6.2); rows in XML order.

    With xf row [cos phi, -sin phi, sin phi, cos phi, dx, dy] (R, shift d in pixels at alignment_angpix a):
    Angle_k = tlt_k (no sign change), AxisAngle_k = -phi_k, (AxisOffsetX, AxisOffsetY)_k = -R_k^T d_k a.
    Refused: matrices with scaling or shear (not measured): |R - rotation| > ROTATION_TOL (the rounding of the
    written decimals); the accepted rotation itself, not the rounded matrix, gives both the angle and R^T d.
    Returns {"angles", "axis", "offset_x", "offset_y"}.
    """
    xf = np.asarray(xf, dtype=float)
    tlt = np.asarray(tlt, dtype=float)
    if xf.ndim != 2 or xf.shape[1] != 6:
        raise ValueError(f".xf is (T, 6), got shape {xf.shape}")
    if tlt.ndim != 1:
        raise ValueError(f".tlt is (T,), got shape {tlt.shape}")
    if not (np.isfinite(xf).all() and np.isfinite(tlt).all()):
        raise ValueError(".xf / .tlt hold a value that is not finite")
    if xf.shape[0] != tlt.size:
        raise ValueError(f".xf has {xf.shape[0]} rows and .tlt {tlt.size}")
    R = xf[:, :4].reshape(-1, 2, 2)
    phi = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s = np.cos(phi), np.sin(phi)
    pure = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    dev = np.abs(R - pure).max(axis=(1, 2))
    if np.any(dev > ROTATION_TOL):
        k = int(np.argmax(dev))
        raise ValueError(f".xf row {k} is not a pure rotation (deviation {dev[k]:.2g}): scaling / shear not measured "
                         "(spec 6.2)")
    off = -np.einsum("kji,kj->ki", pure, xf[:, 4:6]) * alignment_angpix   # -R^T d a
    return {"angles": tlt.copy(), "axis": -np.degrees(phi), "offset_x": off[:, 0], "offset_y": off[:, 1]}


__all__ = ["TiltSeries", "rot_x", "rot_y", "rot_z", "tilt_matrices", "euler_matrix", "euler_from_matrix",
           "natural_cubic_weights", "multilinear_weights", "eval_cubic_grid", "eval_multilinear_grid", "project",
           "defocus_u", "particle_rotations", "particle_euler", "project_fixture", "tomogram_shape",
           "voxel_from_centered", "centered_from_voxel", "pixel_from_centered", "centered_from_pixel",
           "centered_from_star", "star_from_centered", "read_tilt_series_xml", "read_mdoc", "import_mdoc", "read_xf",
           "read_tlt", "import_imod_alignments"]
