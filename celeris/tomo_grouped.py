# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Robust bundle adjustment with grouped, interpolated per-tilt variables and local area solves (TomoAlign engine
grouped): the published ingredients of IMOD's tiltalign (Mastronarde & Held 2017) written from the paper's
description, no code of it.

Model: landmark P_m (Å) in tilt t at
    u_mt = (I + L_t) [Rz(psi + dpsi_t) Ry(theta_t + dtheta_t) P_m]_xy + s_t,   L_t = [[m_t + a_t, k_t], [k_t, m_t - a_t]]
(dpsi rotation, dtheta tilt-angle offset, m magnification, a stretch, k skew). The four non-shift variable families are
not free per tilt: each is given at G nodes over the tilts in angle order and linearly interpolated between them
(groups of consecutive views; G = 1: one value, G = T: per tilt) - few parameters, smooth over the series. Shifts are
per tilt. Gauge: mean dtheta 0 (a common tilt offset turns the volume), mean m 0 (a common scale is the volume's), the
landmarks' mean height 0 and the reference tilt's shift 0. Gauss-Newton alternated with the points' own solves; the
weights are Tukey's bisquare of the residual (c = 4.685 robust sigma: observations beyond it weigh 0), and a landmark
whose median residual exceeds 3 robust sigmas is left out as a whole (a contour that went astray).

Local alignments (local_warps): after the global solve, around each node of an n x n tomo_warp grid over the tilt
image, the landmarks seen near it in each tilt (Gaussian weight of the image distance, at least LOCAL_MIN of them)
give the tilt's local displacement there - the weighted mean residual of the global model, smoothed over the tilts by
the same grouping -; these are the node values of the tilt's image warp (natural spline), interpolated over the field.

Smooth shifts (smooth > 0): the shifts' departure from an anchor (the cross-correlation chain of the coarse
alignment) is asked to change smoothly from exposure to exposure in acquisition order - against the per-tilt
sawtooth that pieces of a few tilts each with its own 3D point barely constrain.

Two-surface analysis (two_surfaces): a plane fitted to the landmarks' 3D positions gives the specimen's tilt (about x
and y) and the spread of heights about it - the upper and lower surfaces as the 10 / 90 % heights - its thickness.
"""
from __future__ import annotations

import math

import numpy as np

from .tomo_io import tilt_matrices

TUKEY_C = 4.685                          # bisquare constant (robust sigmas)
DROP_LANDMARK = 3.0                      # a landmark whose median residual exceeds this many robust sigmas is dropped
GROUP_SIZES = (0, 15, 8, 4)              # views per group tried (0: one value for the series)
PRIOR_DEG = 0.5                          # prior sd of dpsi / dtheta (deg)
PRIOR_LIN = 0.005                        # prior sd of m, a, k
LOCAL_MIN = 20                           # landmarks an area needs
LOCAL_N = 3                              # areas per side (the tomo_warp grid)


def _normal(J: np.ndarray, w: np.ndarray, r: np.ndarray):
    """J^T W J and J^T W r of a (n, 2, N) Jacobian - by torch on the CPU: numpy's threaded BLAS / einsum on a busy
    many-core machine took minutes for what takes milliseconds (thread oversubscription; tomo_align.solve_linear)."""
    import torch
    Jt = torch.as_tensor(J.reshape(-1, J.shape[-1]))
    wt = torch.as_tensor(np.repeat(w, 2))
    rt = torch.as_tensor(r.reshape(-1))
    Jw = Jt * wt[:, None]
    return (Jw.T @ Jt).numpy(), (Jw.T @ rt).numpy()


def _solve(H: np.ndarray, b: np.ndarray) -> np.ndarray:
    import torch
    return torch.linalg.solve(torch.as_tensor(H), torch.as_tensor(b)).numpy()


def group_weights(tilt_deg: np.ndarray, size: int) -> np.ndarray:
    """(T, G) linear interpolation weights of nodes spaced every `size` views in tilt-angle order (size 0: one node)."""
    T = len(tilt_deg)
    if size <= 0 or size >= T:
        return np.ones((T, 1))
    order = np.argsort(tilt_deg)
    rank = np.empty(T)
    rank[order] = np.arange(T)
    G = int(math.ceil((T - 1) / size)) + 1
    pos = np.linspace(0, T - 1, G)
    W = np.zeros((T, G))
    for t in range(T):
        j = min(G - 2, int(np.searchsorted(pos, rank[t], side="right") - 1))
        f = (rank[t] - pos[j]) / (pos[j + 1] - pos[j])
        W[t, j], W[t, j + 1] = 1 - f, f
    return W


def _drot(axis, deg):
    a = np.radians(np.asarray(deg, np.float64))
    c, s, z = np.cos(a), np.sin(a), np.zeros_like(a)
    m = {"y": [[-s, z, c], [z, z, z], [-c, z, -s]], "z": [[-s, -c, z], [c, -s, z], [z, z, z]]}[axis]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def _project(psi, dpsi, tilt, dth, L):
    """Per tilt the 2 x 3 projection (I + L_t) [Rz Ry]_xy and its derivatives."""
    T = len(tilt)
    Rz = tilt_matrices(np.zeros(T), np.zeros(T), psi + dpsi)
    Ry = tilt_matrices(np.zeros(T), tilt + dth, np.zeros(T))
    A = Rz @ Ry
    IL = np.eye(2)[None] + L
    return np.einsum("tab,tbc->tac", IL, A[:, :2]), A, IL, _drot("z", psi + dpsi) @ Ry, Rz @ _drot("y", tilt + dth)


def solve(obs: np.ndarray, tilt_deg: np.ndarray, psi: float, M: int, ref: int, size: int, P0: np.ndarray | None = None,
          s0: np.ndarray | None = None, iters: int = 12, families=("rot", "tilt", "mag", "stretch", "skew"),
          weights: np.ndarray | None = None, smooth: float = 0.0, dose_order: np.ndarray | None = None,
          anchor: np.ndarray | None = None) -> dict:
    """The grouped robust bundle (module docstring) of observations obs (n, >= 4) = (m, t, u_x, u_y) Å from a start
    (points P0, shifts s0; default: the rigid solve). size: views per group. Returns points, shifts, the per-tilt
    variables (dpsi, dtheta in deg, L (T, 2, 2)), residuals (n,), weights, kept landmarks and the robust sigma."""
    from .tomo_align import regauge, solve_linear
    tilt_deg = np.asarray(tilt_deg, np.float64)
    T = len(tilt_deg)
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    u = obs[:, 2:4]
    n = len(obs)
    Wg = group_weights(tilt_deg, size)
    G = Wg.shape[1]
    fam = [f for f in ("rot", "tilt", "mag", "stretch", "skew") if f in families]
    F = len(fam)
    w = np.ones(n) if weights is None else weights.copy()
    if P0 is None or s0 is None:
        A0 = tilt_matrices(np.zeros(T), tilt_deg, np.full(T, psi))[:, :2]
        P, s, _ = solve_linear(A0, obs[:, :4], w, M, T)
    else:
        P, s = P0.copy(), s0.copy()
    g = np.zeros((G, F))                                                  # node values of each family
    keep_m = np.ones(M, bool)
    sig = 1.0
    for it in range(iters):
        vals = {f: Wg @ g[:, j] for j, f in enumerate(fam)}
        dpsi = np.degrees(vals.get("rot", np.zeros(T)))
        dth = np.degrees(vals.get("tilt", np.zeros(T)))
        mm, aa, kk = vals.get("mag", np.zeros(T)), vals.get("stretch", np.zeros(T)), vals.get("skew", np.zeros(T))
        L = np.stack([np.stack([mm + aa, kk], -1), np.stack([kk, mm - aa], -1)], -2)
        Mt, A, IL, dZ, dY = _project(psi, dpsi, tilt_deg, dth, L)
        q = np.einsum("nij,nj->ni", A[t, :2], P[m])                      # rigid projection
        pred = np.einsum("nab,nb->na", IL[t], q) + s[t]
        r = u - pred
        rn = np.linalg.norm(r, axis=1)
        sig = 1.4826 * float(np.median(rn[w > 0])) + 1e-6
        # Tukey bisquare, and whole landmarks that went astray
        x = rn / (TUKEY_C * sig)
        w = np.where(x < 1, (1 - x ** 2) ** 2, 0.0)
        med = np.array([np.median(rn[m == k]) if (m == k).any() else np.inf for k in range(M)])
        keep_m = med < DROP_LANDMARK * sig
        w = w * keep_m[m]
        # Gauss-Newton on (shifts, group nodes) for fixed points
        cols = {"rot": np.einsum("nab,nbc,nc->na", IL[t], dZ[t, :2], P[m]),
                "tilt": np.einsum("nab,nbc,nc->na", IL[t], dY[t, :2], P[m]),
                "mag": q, "stretch": np.c_[q[:, 0], -q[:, 1]], "skew": np.c_[q[:, 1], q[:, 0]]}
        Np = 2 * T + G * F
        J = np.zeros((n, 2, Np))
        J[np.arange(n), 0, 2 * t] = 1.0
        J[np.arange(n), 1, 2 * t + 1] = 1.0
        for j, f in enumerate(fam):
            J[:, :, 2 * T + j * G:2 * T + (j + 1) * G] = cols[f][:, :, None] * Wg[t][:, None, :]
        H, b = _normal(J, w, r)
        lam = np.zeros(Np)
        lam[:2 * T] = 1e-6
        for j, f in enumerate(fam):                                        # weak priors: the grouping regularises
            sd = math.radians(PRIOR_DEG) if f in ("rot", "tilt") else PRIOR_LIN
            lam[2 * T + j * G:2 * T + (j + 1) * G] = (sig / sd) ** 2
        H[np.diag_indices(Np)] += lam
        b[2 * T:] -= lam[2 * T:] * g.T.reshape(-1)
        if smooth > 0 and dose_order is not None:
            # the shifts' departure from `anchor` (the cross-correlation chain's) changes smoothly from exposure to
            # exposure: penalty smooth x (mean landmarks per tilt) x |e_t - e_t'|^2 for consecutive exposures, e = s - anchor
            an = np.zeros((T, 2)) if anchor is None else anchor
            kap = smooth * float(np.bincount(t, weights=w, minlength=T).mean())
            for a_, b_ in zip(dose_order[:-1], dose_order[1:]):
                e = (s[a_] - an[a_]) - (s[b_] - an[b_])
                for c in range(2):
                    i1, i2 = 2 * a_ + c, 2 * b_ + c
                    H[i1, i1] += kap
                    H[i2, i2] += kap
                    H[i1, i2] -= kap
                    H[i2, i1] -= kap
                    b[i1] -= kap * e[c]
                    b[i2] += kap * e[c]
        wm = Wg.mean(0)
        for f in ("tilt", "mag"):                                         # gauge: zero mean over the tilts
            if f in fam:
                j = fam.index(f)
                idx = np.arange(2 * T + j * G, 2 * T + (j + 1) * G)
                cst = 1e3 * float(np.trace(H[np.ix_(idx, idx)])) / G + 1.0
                H[np.ix_(idx, idx)] += cst * np.outer(wm, wm)
                b[idx] -= cst * wm * float(wm @ g[:, j])
        dx = _solve(H, b)
        s = s + dx[:2 * T].reshape(T, 2)
        g = g + dx[2 * T:].reshape(F, G).T
        # points for the new variables
        vals = {f: Wg @ g[:, j] for j, f in enumerate(fam)}
        dpsi = np.degrees(vals.get("rot", np.zeros(T)))
        dth = np.degrees(vals.get("tilt", np.zeros(T)))
        mm, aa, kk = vals.get("mag", np.zeros(T)), vals.get("stretch", np.zeros(T)), vals.get("skew", np.zeros(T))
        L = np.stack([np.stack([mm + aa, kk], -1), np.stack([kk, mm - aa], -1)], -2)
        Mt = _project(psi, dpsi, tilt_deg, dth, L)[0]
        Jp = Mt[t]
        Hp = np.zeros((M, 3, 3))
        gp = np.zeros((M, 3))
        np.add.at(Hp, m, np.einsum("n,nai,naj->nij", w, Jp, Jp))
        np.add.at(gp, m, np.einsum("n,nai,na->ni", w, Jp, u - s[t]))
        P = np.linalg.solve(Hp + 1e-6 * np.eye(3), gp[..., None])[..., 0]
    has = keep_m & (np.bincount(m, weights=w, minlength=M) > 0)
    A2 = tilt_matrices(np.zeros(T), tilt_deg + dth, psi + dpsi)[:, :2]
    P, s = regauge(P, s, np.einsum("tab,tbc->tac", np.eye(2)[None] + L, A2), ref, has)
    Mt = _project(psi, dpsi, tilt_deg, dth, L)[0]
    res = np.linalg.norm(np.einsum("nij,nj->ni", Mt[t], P[m]) + s[t] - u, axis=1)
    return dict(points=P, shifts=s, dpsi=dpsi, dtheta=dth, L=L, resid=res, weights=w, keep=keep_m, sigma=sig,
                size=size, groups=G)


def lin_warps(L: np.ndarray, shifts: np.ndarray, apix_img: float, shape: tuple):
    """The per-tilt linear terms as image warps (tomo_warp 2 x 2 grid, exact for a linear field) about each tilt's
    shift: displacement L_t (u - s_t); the warp's mean into the shift. Returns warps (T,) and shifts."""
    from .tomo_warp import node_px
    nodes = (node_px(shape, 2) - np.array([shape[1] // 2, shape[0] // 2])) * apix_img
    out, sh = [], shifts.copy()
    for t in range(len(shifts)):
        V = np.einsum("ab,gb->ga", L[t], nodes - shifts[t])
        mu = V.mean(0)
        sh[t] = shifts[t] + mu
        out.append((2, V - mu))
    return out, sh


def local_warps(obs: np.ndarray, sol: dict, tilt_deg: np.ndarray, psi: float, apix_img: float, shape: tuple,
                n: int = LOCAL_N, size: int = 8, min_landmarks: int = LOCAL_MIN):
    """Local alignments: around each of the n x n nodes of a tomo_warp grid over the tilt image, the landmarks seen near
    it in each tilt (Gaussian weight of their image distance to the node, sigma = the node spacing; Tukey weights of
    the global solve) give that tilt's local displacement there - the weighted mean residual of the global model -,
    smoothed over the tilts by the same grouping as the global variables (least squares on the group nodes). A node
    needs min_landmarks landmarks (weight sum) in most tilts, else it stays at zero. The global linear terms are kept
    (each tilt's warp: the global L_t (u - s_t) plus the local displacements). Returns warps (T,) (n, V), shifts, the
    number of nodes used."""
    from .tomo_warp import node_px
    T = len(tilt_deg)
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    u = obs[:, 2:4]
    P, s, L = sol["points"], sol["shifts"], sol["L"]
    A = tilt_matrices(np.zeros(T), tilt_deg + sol["dtheta"], psi + sol["dpsi"])
    IL = np.eye(2)[None] + L
    pred = np.einsum("nab,nb->na", IL[t], np.einsum("nij,nj->ni", A[t, :2], P[m])) + s[t]
    r = u - pred
    w0 = sol["weights"]
    nodes = (node_px(shape, n) - np.array([shape[1] // 2, shape[0] // 2])) * apix_img           # (n*n, 2) Å
    spacing = max(shape) * apix_img / max(n - 1, 1)
    Wg = group_weights(tilt_deg, size)
    V = np.zeros((T, len(nodes), 2))
    used = 0
    for j, c in enumerate(nodes):
        wl = w0 * np.exp(-0.5 * (np.linalg.norm(u - c[None], axis=1) / spacing) ** 2)
        num = np.zeros((T, 2))
        den = np.bincount(t, weights=wl, minlength=T)
        np.add.at(num, t, wl[:, None] * r)
        ok = den >= 0.25 * min_landmarks
        if ok.mean() < 0.75:
            continue
        used += 1
        d = np.where(ok[:, None], num / np.maximum(den, 1e-12)[:, None], 0.0)
        # smooth over the tilts: d ~ Wg g, weighted by each tilt's evidence
        H = (Wg * den[:, None]).T @ Wg + 1e-6 * np.eye(Wg.shape[1])
        g = np.linalg.solve(H, (Wg * den[:, None]).T @ d)
        V[:, j] = Wg @ g
    warps, sh = [], s.copy()
    base = np.einsum("tab,tgb->tga", L, nodes[None] - s[:, None])          # the global linear terms at the nodes
    for k in range(T):
        f = base[k] + V[k]
        mu = f.mean(0)
        sh[k] = s[k] + mu
        warps.append((n, f - mu))
    return warps, sh, used


def two_surfaces(points: np.ndarray, keep: np.ndarray | None = None) -> dict:
    """The specimen from the landmarks' 3D positions: a plane z = a x + b y + c (least squares, then again without
    points more than 3 robust sd off it), its tilt about y and x (deg), and the heights about it: the lower / upper
    surfaces (10 / 90 %) and the thickness between them (Å)."""
    P = np.asarray(points, np.float64)
    if keep is not None:
        P = P[np.asarray(keep, bool)]
    P = P[np.isfinite(P).all(1)]
    if len(P) < 6:
        return {}
    X = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    c = np.linalg.lstsq(X, P[:, 2], rcond=None)[0]
    r = P[:, 2] - X @ c
    ok = np.abs(r - np.median(r)) < 3 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
    c = np.linalg.lstsq(X[ok], P[ok, 2], rcond=None)[0]
    r = P[:, 2] - X @ c
    lo, hi = np.percentile(r, [10, 90])
    return dict(tilt_about_y_deg=round(math.degrees(math.atan(c[0])), 2), tilt_about_x_deg=round(-math.degrees(math.atan(c[1])), 2),
                centre_z_a=round(float(c[2]), 1), lower_a=round(float(lo), 1), upper_a=round(float(hi), 1),
                thickness_a=round(float(hi - lo), 1), landmarks=int(len(P)))
