# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tomo_align.solve_linear / solve_warp (the bundle adjustment's linear solve, points eliminated by their Schur
complement) against the dense weighted least squares they stand for: with one observation per landmark and tilt, and
with a landmark observed twice in one tilt (both observations count: a fancy-indexed `-=` kept only one of them)."""
import numpy as np

from celeris import tomo_align as ta
from celeris.tomo_io import tilt_matrices

T, M = 9, 7


def _problem(dup: bool, seed=1):
    rng = np.random.default_rng(seed)
    A2 = tilt_matrices(np.zeros(T), np.linspace(-40, 40, T), np.full(T, 80.0))[:, :2]
    P = rng.normal(0, 300, (M, 3))
    s = rng.normal(0, 20, (T, 2))
    obs = np.array([[m, t, *(A2[t] @ P[m] + s[t] + rng.normal(0, 3, 2))] for m in range(M) for t in range(T)
                    if rng.random() < 0.8])
    if dup:
        obs = np.r_[obs, obs[5:6] + [0, 0, 4.0, -3.0], obs[17:18] + [0, 0, -2.0, 5.0]]
    return A2, obs, rng.uniform(0.5, 1.0, len(obs))


def _dense(A2, obs, w, extra=None, ridge=1e-6):
    """Normal equations of all unknowns (points, then per tilt shift and extra columns)."""
    n = len(obs)
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    G = 0 if extra is None else extra[0].shape[1]
    K = 2 + 2 * G
    J = np.zeros((2 * n, 3 * M + K * T))
    for k in range(n):
        J[2 * k:2 * k + 2, 3 * m[k]:3 * m[k] + 3] = A2[t[k]]
        q = 3 * M + K * t[k]
        J[2 * k:2 * k + 2, q:q + 2] = np.eye(2)
        if G:
            J[2 * k, q + 2:q + 2 + G] = extra[0][k]
            J[2 * k + 1, q + 2 + G:q + 2 + 2 * G] = extra[0][k]
    W = np.repeat(w, 2)
    reg = np.full(J.shape[1], ridge)
    if G:
        for tt in range(T):
            reg[3 * M + K * tt + 2:3 * M + K * (tt + 1)] = extra[1]
    H = J.T @ (W[:, None] * J) + np.diag(reg)
    if G:                                         # solve_warp's gauge: the control values' mean over tilts held at 0
        for a in range(2, K):
            idx = 3 * M + K * np.arange(T) + a
            H[np.ix_(idx, idx)] += ta.WARP_MEAN_LAM
    x = np.linalg.solve(H, J.T @ (W * obs[:, 2:4].reshape(-1)))
    return x[:3 * M].reshape(M, 3), x[3 * M:].reshape(T, K)


def test_solve_linear_is_the_least_squares_solution():
    for dup in (False, True):
        A2, obs, w = _problem(dup)
        P, s, r = ta.solve_linear(A2, obs, w, M, T)
        Pd, qd = _dense(A2, obs, w)
        assert np.abs(P - Pd).max() < 1e-5 and np.abs(s - qd).max() < 1e-5, dup
        m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
        res = np.einsum("nij,nj->ni", A2[t], P[m]) + s[t] - obs[:, 2:4]
        assert np.allclose(r, np.linalg.norm(res, axis=1))


def test_solve_warp_counts_a_tilt_seen_twice():
    rng = np.random.default_rng(4)
    for dup in (False, True):
        A2, obs, w = _problem(dup, seed=2)
        Wf = rng.uniform(0, 1, (len(obs), 2))
        P, s, c, _ = ta.solve_warp(A2, obs, w, M, T, Wf, 0.5)
        Pd, qd = _dense(A2, obs, w, (Wf, 0.5))
        assert np.abs(P - Pd).max() < 1e-5 and np.abs(s - qd[:, :2]).max() < 1e-5, dup
