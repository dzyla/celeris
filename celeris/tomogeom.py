# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Geometry of hand-picked models in a tomogram (Angstrom, alignment frame).

Fits of a sphere (Kasa's algebraic fit refined by Gauss-Newton; a circle in
the plane when every click lies in one slice) and of an ellipsoid (algebraic
quadric; axis-aligned form when there are too few points for a turned one).
Clicks closer than MIN_SEP_A are one click; an ellipsoid whose clicks leave the
quadric undetermined (RANK_TOL) is refused. web/tomogeom.js follows the same rules.
"""
from __future__ import annotations

import numpy as np

PLANAR_FRAC = 0.01
MIN_SEP_A = 1.0                 # clicks closer than this are one click (a repeated click adds no information)
RANK_TOL = 1e-6                 # an ellipsoid's design matrix (coordinates scaled to their rms extent) with a singular
#                                 value below RANK_TOL x its largest leaves the quadric undetermined: refused. Exact
#                                 degeneracies (every click in two parallel slices, rounded to 0.001 A) read <= 1e-7;
#                                 random rim clicks with 1 A noise, 0.1 % quantile: 3.6e-5 at 6 points, 1.9e-5 at 9


class GeometryError(ValueError):
    """The points cannot define the model asked for."""


def _merge(P: np.ndarray) -> np.ndarray:
    keep: list[np.ndarray] = []
    for p in P:
        if all(np.linalg.norm(p - q) >= MIN_SEP_A for q in keep):
            keep.append(p)
    return np.array(keep)


def _points(P) -> np.ndarray:
    P = np.asarray(P, float)
    if P.ndim != 2 or P.shape[1] != 3:
        raise GeometryError("points must be an (n, 3) array")
    return P


def fit_sphere(P) -> dict:
    P = _points(P)
    few = "a sphere needs at least 4 rim points in different places"
    if len(P) < 4:
        raise GeometryError(few)
    Q = _merge(P)
    mean0 = Q.mean(axis=0)
    s = np.linalg.svd(Q - mean0, compute_uv=False)
    if s[0] < MIN_SEP_A:
        raise GeometryError("the rim points are all in the same place")
    if len(Q) < 4:
        raise GeometryError(few)
    if s[1] < PLANAR_FRAC * s[0]:
        raise GeometryError("the rim points lie on a line: add points around the rim")
    Q = Q - mean0
    if s[2] < PLANAR_FRAC * s[0]:
        _, _, vt = np.linalg.svd(Q)
        xy = Q @ vt[:2].T
        A = np.c_[2 * xy, np.ones(len(xy))]
        sol = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
        a, b, c = sol
        r = float(np.sqrt(max(c + a * a + b * b, 0.0)))
        centre = mean0 + a * vt[0] + b * vt[1]
        d = np.linalg.norm(xy - [a, b], axis=1) - r
        return {"centre": centre, "radius": r,
                "rms_a": float(np.sqrt(np.mean(d ** 2))), "planar": True}
    A = np.c_[2 * Q, np.ones(len(Q))]
    sol = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)[0]
    c = sol[:3]
    r = float(np.sqrt(max(sol[3] + c @ c, 0.0)))
    for _ in range(10):
        v = Q - c
        d = np.linalg.norm(v, axis=1)
        d = np.maximum(d, 1e-12)
        J = np.c_[-v / d[:, None], -np.ones(len(Q))]
        step = np.linalg.lstsq(J, -(d - r), rcond=None)[0]
        c = c + step[:3]
        r = r + step[3]
    res = np.linalg.norm(Q - c, axis=1) - r
    return {"centre": c + mean0, "radius": float(r),
            "rms_a": float(np.sqrt(np.mean(res ** 2))), "planar": False}


def _design(Q: np.ndarray, aligned: bool) -> np.ndarray:
    x, y, z = Q.T
    if aligned:
        return np.c_[x * x, y * y, z * z, 2 * x, 2 * y, 2 * z]
    return np.c_[x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, 2 * x, 2 * y, 2 * z]


def fit_ellipsoid(P) -> dict:
    P = _points(P)
    few = "an ellipsoid needs at least 6 rim points in different places (9 for a turned one)"
    if len(P) < 6:
        raise GeometryError(few)
    P = _merge(P)                                   # (repeated clicks: one)
    if len(P) < 6:
        raise GeometryError(few)
    mean0 = P.mean(axis=0)
    Q = P - mean0
    s = np.linalg.svd(Q, compute_uv=False)
    if s[0] < MIN_SEP_A or s[2] < PLANAR_FRAC * s[0]:
        raise GeometryError("add rim points in other slices")
    ones = np.ones(len(Q))
    aligned = len(Q) < 9
    # rank: the design matrix on coordinates scaled to their rms extent (columns of one size); eigenvalues of its
    # normal matrix, as web/tomogeom.js computes them
    D = _design(Q / np.sqrt(np.mean(np.sum(Q * Q, axis=1))), aligned)
    w = np.linalg.eigvalsh(D.T @ D)
    if not w[-1] > 0 or max(w[0], 0.0) < RANK_TOL ** 2 * w[-1]:
        raise GeometryError("these rim points leave the ellipsoid undetermined (clicks in only two slices?): "
                            "add rim points in other slices")
    A = _design(Q, aligned)
    if aligned:
        a, b, c, g, h, i = np.linalg.lstsq(A, ones, rcond=None)[0]
        M = np.diag([a, b, c])
        gv = np.array([g, h, i])
    else:
        a, b, c, d, e, f, g, h, i = np.linalg.lstsq(A, ones, rcond=None)[0]
        M = np.array([[a, d, e], [d, b, f], [e, f, c]])
        gv = np.array([g, h, i])
    w, V = np.linalg.eigh(M)
    if np.any(w <= 0):
        raise GeometryError("these points do not lie on an ellipsoid")
    centre = -np.linalg.solve(M, gv)
    scale = 1.0 + gv @ np.linalg.solve(M, gv)
    if scale <= 0:
        raise GeometryError("these points do not lie on an ellipsoid")
    radii = np.sqrt(scale / w)
    order = np.argsort(radii)[::-1]
    radii, V = radii[order], V[:, order]
    dv = Q - centre
    q = np.einsum("ij,jk,ik->i", dv, M, dv) / scale
    dist = np.linalg.norm(dv, axis=1)
    res = dist * (1 - 1 / np.sqrt(np.maximum(q, 1e-12)))
    return {"centre": centre + mean0, "radii": radii, "axes": V,
            "rms_a": float(np.sqrt(np.mean(res ** 2))), "aligned": aligned}


# ------------------------------------------------------------------------------------------------ poses, curves
def oriented_poses(z_dirs, inplane_deg, ref_x=None) -> np.ndarray:
    """RELION subtomogram angles (n, 3) of frames O Rz(a) Ry90, where O has its z axis along z_dirs and its x axis
    along ref_x projected off z (the (1, 1, 1) construction when ref_x is None or parallel to z), a = inplane_deg.
    With the particle pose (0, 90, 0), Ms Mp e_z = z_dirs."""
    from .tomo_pick import euler
    z = np.asarray(z_dirs, np.float64).reshape(-1, 3)
    n = len(z)
    if not n:
        return np.zeros((0, 3), np.float32)
    y = np.cross(z, [1.0, 1.0, 1.0])
    bad = np.linalg.norm(y, axis=1) < 1e-6
    y[bad] = np.cross(z[bad], [1.0, 0.0, 0.0])
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    x = np.cross(y, z)
    if ref_x is not None:
        r = np.broadcast_to(np.asarray(ref_x, np.float64), z.shape)
        r = r - np.sum(r * z, 1, keepdims=True) * z
        nr = np.linalg.norm(r, axis=1, keepdims=True)
        ok = (nr[:, 0] > 1e-6)
        r = r / np.maximum(nr, 1e-12)
        x = np.where(ok[:, None], r, x)
        y = np.where(ok[:, None], np.cross(z, x), y)
    O = np.stack([x, y, z], 2)
    a = np.radians(np.broadcast_to(np.asarray(inplane_deg, np.float64), (n,)))
    Rz = np.zeros((n, 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1
    Ry90 = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    return euler(O @ Rz @ Ry90)


def inplane_angles(n: int, mode: str, rng, angle_deg: float = 0.0, twist_deg: float = 0.0) -> np.ndarray:
    """In-plane angles (n,) deg: "random" (rng.uniform(0, 360, n)), "fixed" (angle_deg) or "helical"
    (angle_deg + k twist_deg)."""
    if mode == "random":
        return rng.uniform(0, 360, n)
    if mode == "fixed":
        return np.full(n, float(angle_deg))
    if mode == "helical":
        return angle_deg + twist_deg * np.arange(n)
    raise GeometryError(f"unknown in-plane mode {mode!r}")


def _dense(points, per_span: int = 64) -> np.ndarray:
    """Centripetal Catmull-Rom spline (alpha 0.5) through the points, per_span samples a span, knots included."""
    P = _merge(_points(points))
    if len(P) < 2:
        raise GeometryError("a curve needs at least 2 points in different places")
    if len(P) == 2:
        t = np.linspace(0, 1, per_span + 1)[:, None]
        return P[0] + t * (P[1] - P[0])
    E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    u = np.linspace(0, 1, per_span, endpoint=False)[:, None]
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = E[i], E[i + 1], E[i + 2], E[i + 3]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** 0.5
        t = t1 + u * (t2 - t1)
        A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
        B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    out.append(P[-1:])
    return np.vstack(out)


def _along(D: np.ndarray, s: np.ndarray):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]
    X = np.stack([np.interp(s, d, D[:, i]) for i in range(3)], 1)
    return X, d


def curve3d(points, spacing_a: float) -> np.ndarray:
    """Points every spacing_a of arc length along the Catmull-Rom curve through the clicks, both ends included
    (the last gap may be shorter)."""
    D = _dense(points)
    L = float(np.sum(np.linalg.norm(np.diff(D, axis=0), axis=1)))
    s = np.arange(0.0, L, max(spacing_a, 1e-6))
    s = np.r_[s, L] if L - s[-1] > 1e-6 else s
    return _along(D, s)[0]


def segments3d(points, spacing_a: float) -> dict:
    """Segment centres every spacing_a along the curve (centred on it) with unit tangents: dict(X (m, 3),
    z_dirs (m, 3), arc_a (m,))."""
    D = _dense(points)
    L = float(np.sum(np.linalg.norm(np.diff(D, axis=0), axis=1)))
    n = int(np.floor(L / spacing_a + 1e-9)) + 1
    s = (L - (n - 1) * spacing_a) / 2 + spacing_a * np.arange(n)
    X, d = _along(D, s)
    g = np.gradient(D, axis=0)
    g = np.stack([np.interp(s, d, g[:, i]) for i in range(3)], 1)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    return {"X": X, "z_dirs": g, "arc_a": s}


def rmf(X, T) -> np.ndarray:
    """x axis (m, 3) of a rotation-minimising frame along the curve X with unit tangents T (double reflection,
    Wang et al. 2008); the first x is the direction nearest the tomogram x axis perpendicular to T[0]."""
    X = np.asarray(X, float)
    T = np.asarray(T, float)
    m = len(X)
    R = np.zeros((m, 3))
    if not m:
        return R
    r = np.array([1.0, 0, 0]) - T[0][0] * T[0]
    if np.linalg.norm(r) < 1e-6:
        r = np.array([0.0, 1, 0]) - T[0][1] * T[0]
    R[0] = r / np.linalg.norm(r)
    for i in range(m - 1):
        v1 = X[i + 1] - X[i]
        c1 = v1 @ v1
        if c1 < 1e-18:
            R[i + 1] = R[i]
            continue
        rL = R[i] - 2 / c1 * (v1 @ R[i]) * v1
        tL = T[i] - 2 / c1 * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = v2 @ v2
        rn = rL - (2 / c2) * (v2 @ rL) * v2 if c2 > 1e-18 else rL
        rn = rn - (rn @ T[i + 1]) * T[i + 1]
        R[i + 1] = rn / np.linalg.norm(rn)
    return R


# ------------------------------------------------------------------------------------------------ meshes
POISSON_FRAC = 0.84
CANDIDATES_PER_AREA = 19   # 0.85-0.86 points per spacing^2 on a sphere r 400 A, spacing 60 A (8 gave 0.78)
CONTOUR_POINTS = 64


def _icosphere(subdiv: int):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
         (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(subdiv):
        cache: dict = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]

        F2 = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V), np.array(F)


def ellipsoid_mesh(fit: dict, subdiv: int = 4):
    """An icosphere mapped through the fit: (vertices, triangles, outward unit normals)."""
    U, T = _icosphere(subdiv)
    r = np.asarray(fit["radii"], float)
    A = np.asarray(fit["axes"], float)
    V = np.asarray(fit["centre"], float) + (U * r) @ A.T
    N = (U / r) @ A.T
    return V, T, N / np.linalg.norm(N, axis=1, keepdims=True)


def _resample(P: np.ndarray, closed: bool) -> np.ndarray:
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    if s[-1] < 1e-9:
        raise GeometryError("a contour has all its points in one place")
    t = np.linspace(0, s[-1], CONTOUR_POINTS, endpoint=not closed)
    return np.c_[[np.interp(t, s, Q[:, k]) for k in range(3)]].T


def contour_mesh(contours: list):
    """A triangle mesh through contours drawn in parallel slices: (vertices, triangles)."""
    if len(contours) < 2:
        raise GeometryError("draw it in at least 2 slices")
    if len({c["axis"] for c in contours}) > 1:
        raise GeometryError("all contours of a surface in slices of one orientation")
    if len({bool(c["closed"]) for c in contours}) > 1:
        raise GeometryError("all contours of a surface must be closed, or all open")
    for c in contours:
        if len(c["pts"]) < 3:
            raise GeometryError("a contour needs at least 3 points")
    cs = sorted(contours, key=lambda c: float(c["at"]))
    ats = [float(c["at"]) for c in cs]
    if np.any(np.diff(ats) < 1e-6):
        raise GeometryError("one contour per slice")
    closed = bool(cs[0]["closed"])
    K = CONTOUR_POINTS
    rows = [_resample(_points(cs[0]["pts"]), closed)]
    for c in cs[1:]:
        B = _resample(_points(c["pts"]), closed)
        cands = [B[::-1]] if not closed else []
        if closed:
            for base in (B, B[::-1]):
                cands += [np.roll(base, -s, axis=0) for s in range(K)]
        else:
            cands.insert(0, B)
        cost = [np.linalg.norm(x - rows[-1], axis=1).sum() for x in cands]
        rows.append(cands[int(np.argmin(cost))])
    V = np.vstack(rows)
    T = []
    for i in range(len(rows) - 1):
        for j in range(K if closed else K - 1):
            a, b = i * K + j, i * K + (j + 1) % K
            c, d = (i + 1) * K + j, (i + 1) * K + (j + 1) % K
            T += [(a, b, c), (b, d, c)]
    return V, np.array(T)


def orient_normals(V, T, side_point=None) -> np.ndarray:
    """Unit vertex normals, consistent over the mesh's edges; towards side_point if given, else outward if closed."""
    V = np.asarray(V, float)
    T = np.asarray(T)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    area = np.linalg.norm(fn, axis=1) / 2
    edges: dict = {}
    for f, tri in enumerate(T):
        for k in range(3):
            u, v = int(tri[k]), int(tri[(k + 1) % 3])
            edges.setdefault((min(u, v), max(u, v)), []).append((f, u, v))
    sign = np.zeros(len(T))
    for start in range(len(T)):
        if sign[start]:
            continue
        sign[start] = 1
        stack = [start]
        while stack:
            f = stack.pop()
            tri = T[f]
            for k in range(3):
                u, v = int(tri[k]), int(tri[(k + 1) % 3])
                for g, gu, gv in edges[(min(u, v), max(u, v))]:
                    if g == f or sign[g]:
                        continue
                    # a consistently wound neighbour runs the shared edge the other way
                    sign[g] = sign[f] if (gu, gv) == (v, u) else -sign[f]
                    stack.append(g)
    fn = fn * sign[:, None]
    cen = V[T].mean(axis=1)
    watertight = all(len(e) == 2 for e in edges.values())
    flip = 1.0
    if side_point is not None:
        f = int(np.argmin(np.linalg.norm(cen - np.asarray(side_point, float), axis=1)))
        if fn[f] @ (np.asarray(side_point, float) - cen[f]) < 0:
            flip = -1.0
    elif watertight and (cen * fn).sum() < 0:
        flip = -1.0
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], fn * flip)
    nrm = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.maximum(nrm, 1e-12)


def sample_mesh(V, T, N, spacing_a: float, rng):
    """Poisson-disc points on a mesh, about one per spacing^2: (positions, unit normals)."""
    from scipy.spatial import cKDTree
    V, T, N = np.asarray(V, float), np.asarray(T), np.asarray(N, float)
    area = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2
    n = int(np.ceil(CANDIDATES_PER_AREA * area.sum() / spacing_a ** 2))
    f = rng.choice(len(T), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    su = np.sqrt(u)
    w = np.c_[1 - su, su * (1 - v), su * v]
    X = np.einsum("nk,nkd->nd", w, V[T[f]])
    Nn = np.einsum("nk,nkd->nd", w, N[T[f]])
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)
    order = rng.permutation(n)
    X, Nn = X[order], Nn[order]
    tree = cKDTree(X)
    r = POISSON_FRAC * spacing_a
    gone = np.zeros(n, bool)
    keep = []
    for i in range(n):
        if gone[i]:
            continue
        keep.append(i)
        gone[tree.query_ball_point(X[i], r)] = True
    keep = np.array(keep)
    return X[keep], Nn[keep]


# ------------------------------------------------------------------------------------------------ membrane surfaces
SIDES = ("out", "in", "both")
SIDE_PROBE = 2             # a vertex is "in" when the point SIDE_PROBE x bin x apix along its normal is in the cavity
BOUNDARY_REACH = 1.5       # label vertices moved along their normal to the label's edge, at most this x bin x apix


def to_boundary(m: np.ndarray, V, N, origin, apix: float, reach_a: float, chunk: int = 100_000) -> np.ndarray:
    """Vertices moved along their normals (pointing out of the mask) onto the mask's edge at full resolution: the 0.5
    crossing of the mask interpolated trilinearly, the one nearest the vertex within reach_a (none: left). The binned,
    smoothed surface stands 15-18 Å off a 40 Å shell's faces at 10 Å voxels, 2 x binned; this puts it back."""
    from scipy.ndimage import map_coordinates
    V, N = np.array(V, np.float64), np.asarray(N, np.float64)
    o = np.asarray(origin, np.float64)
    ts = np.arange(-reach_a, reach_a + 1e-9, 0.5 * apix)
    if len(ts) < 2 or not len(V):
        return V
    mid = (len(ts) - 1) / 2
    mu = np.ascontiguousarray(m, np.uint8)
    for a in range(0, len(V), chunk):
        v, n = V[a:a + chunk], N[a:a + chunk]
        P = v[:, None, :] + ts[None, :, None] * n[:, None, :]
        idx = ((P - o) / apix)[..., ::-1].reshape(-1, 3).T                 # (z, y, x) voxels
        val = map_coordinates(mu, idx, order=1, mode="constant", cval=0, output=np.float32).reshape(len(v), len(ts))
        ins = val >= 0.5
        down = ins[:, :-1] & ~ins[:, 1:]                                   # inside -> outside going along the normal
        dist = np.where(down, np.abs(np.arange(len(ts) - 1) + 0.5 - mid), np.inf)
        j = dist.argmin(1)
        ok = np.isfinite(dist[np.arange(len(v)), j])
        r = np.arange(len(v))
        v0, v1 = val[r, j].astype(np.float64), val[r, j + 1].astype(np.float64)
        t = ts[j] + (v0 - 0.5) / np.maximum(v0 - v1, 1e-9) * (ts[1] - ts[0])
        V[a:a + chunk] = v + np.where(ok, t, 0.0)[:, None] * n
    return V


def side_samples(V, T, N, side: str, offset_a: float, spacing_a: float, rng, faces=None) -> dict:
    """Samples on a mesh's faces, each offset_a along its own normal: side "out", "in" or "both" (each in turn).
    faces: {+1: (triangles, normal sign) of the out face, -1: of the in face}; default: every triangle, the normals as
    given out and turned round in (one surface, two faces). Returns dict(X, normals, side (+1 / -1 per sample))."""
    if side not in SIDES:
        raise GeometryError(f"membrane_side: one of {', '.join(SIDES)}, not {side!r}")
    if not spacing_a > 0:
        raise GeometryError("spacing_a must be above 0")
    V, N, T = np.asarray(V, float), np.asarray(N, float), np.asarray(T)
    faces = faces if faces is not None else {1: (T, 1), -1: (T, -1)}
    Xs, Ns, Ss = [np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros(0, np.int8)]
    for sgn in ((1,) if side == "out" else (-1,) if side == "in" else (1, -1)):
        Tf, ns = faces.get(sgn, (np.zeros((0, 3), int), 1))
        Tf = np.asarray(Tf)
        if not len(Tf):
            continue
        Nf = ns * N
        X, Nn = sample_mesh(V + offset_a * Nf, Tf, Nf, spacing_a, rng)
        Xs.append(X)
        Ns.append(Nn)
        Ss.append(np.full(len(X), sgn, np.int8))
    return dict(X=np.concatenate(Xs), normals=np.concatenate(Ns), side=np.concatenate(Ss))


def label_surface_samples(lab, apix: float, origin, labels, side: str, offset_a: float, spacing_a: float,
                          rng) -> dict:
    """Particles on the surfaces of a label map (int, (z, y, x), 0 = background; origin = x, y, z Å of voxel 0):
    each label's surface at placeseg's finest level of detail, its vertices' normals pointing away from the label,
    sampled about one per spacing_a^2 offset_a along the normal. A vertex is "in" when the point SIDE_PROBE x bin x
    apix along its normal lies in the label's cavity (binary_fill_holes of the label less the label), else "out": a
    label without a cavity (an open sheet) is all "out", both its faces. labels: the ids to use (empty: all).
    Returns dict(X, normals, label, side (+1 out / -1 in), labels (ids sampled), open (ids without a cavity),
    counts {id: samples})."""
    from scipy import ndimage
    from .placeseg import SEG_BINS, surfaces
    if side not in SIDES:
        raise GeometryError(f"membrane_side: one of {', '.join(SIDES)}, not {side!r}")
    lab = np.asarray(lab)
    if not np.issubdtype(lab.dtype, np.integer):
        lab = np.rint(lab).astype(np.int32)
    b = int(SEG_BINS[0])
    origin = np.asarray(origin, np.float64)
    objs = ndimage.find_objects(np.maximum(lab, 0))
    ids = [k + 1 for k, sl in enumerate(objs) if sl is not None]
    if labels:
        want = {int(i) for i in labels}
        ids = [i for i in ids if i in want]
    out = dict(X=[np.zeros((0, 3))], normals=[np.zeros((0, 3))], label=[np.zeros(0, np.int32)],
               side=[np.zeros(0, np.int8)])
    used, opened, counts = [], [], {}
    pad = (SIDE_PROBE + 2) * b
    for i in ids:
        sl = objs[i - 1]
        lo = [max(0, (s.start - pad) // b * b) for s in sl]              # on the binned grid of the whole map
        hi = [min(n, s.stop + pad) for s, n in zip(sl, lab.shape)]
        m = lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == i
        o = origin + np.array(lo[::-1], np.float64) * apix
        lods = surfaces(m.astype(np.int32), apix, o, bins=(b,))
        if not lods:
            continue
        V, T, N = (np.asarray(lods[0][k], np.float64) for k in ("V", "T", "N"))
        T = T.astype(np.int64)
        V = to_boundary(m, V, N, o, apix, BOUNDARY_REACH * b * apix)
        cav = ndimage.binary_fill_holes(m) & ~m
        probe = np.round((V + SIDE_PROBE * b * apix * N - o) / apix).astype(np.int64)[:, ::-1]     # (z, y, x)
        ok = np.all((probe >= 0) & (probe < np.array(m.shape)), axis=1)
        vin = np.zeros(len(V), bool)
        vin[ok] = cav[tuple(probe[ok].T)]
        if not cav.any():
            opened.append(i)
        tin = vin[T].sum(1) >= 2                                         # a triangle's side: most of its vertices
        # (both faces' normals point away from the label: out of the vesicle on the outer face, into it on the inner)
        smp = side_samples(V, T, N, side, offset_a, spacing_a, rng, faces={1: (T[~tin], 1), -1: (T[tin], 1)})
        used.append(i)
        counts[i] = int(len(smp["X"]))
        for k in ("X", "normals", "side"):
            out[k].append(smp[k])
        out["label"].append(np.full(len(smp["X"]), i, np.int32))
    res = {k: np.concatenate(v) for k, v in out.items()}
    res.update(labels=used, open=opened, counts=counts)
    return res
