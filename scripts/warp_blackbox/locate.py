# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sub-pixel location of point markers in 2D images and 3D volumes (Gaussian least-squares fit).

Shared by the measurement scripts. Positions are in pixel units with the value of pixel / voxel index k at coordinate
k (0-based, x = column = fastest MRC axis).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def _window(img, centre, r):
    lo = [max(0, int(round(c)) - r) for c in centre]
    hi = [min(n, int(round(c)) + r + 1) for c, n in zip(centre, img.shape[::-1])]
    return lo, hi


def fit2d(img, guess, r=8, sigma=1.5, polarity=None):
    """Fit A exp(-|p - p0|^2 / 2 s^2) + b near guess (x, y). Returns (x, y, amplitude, sigma, rms residual / |A|).
    polarity: +1 / -1 to look for a bright / dark peak, None = largest |deviation| from the window median."""
    (x0, y0), (x1, y1) = _window(img, guess, r)
    w = np.asarray(img[y0:y1, x0:x1], float)
    if w.size == 0:
        return None
    b = np.median(w)
    d = w - b
    if polarity is None:
        k = np.unravel_index(np.argmax(np.abs(d)), d.shape)
    else:
        k = np.unravel_index(np.argmax(polarity * d), d.shape)
    a0 = d[k]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    p0 = [x0 + k[1], y0 + k[0], a0, sigma, b]

    def res(p):
        return (p[2] * np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / (2 * p[3] ** 2)) + p[4] - w).ravel()

    sol = least_squares(res, p0, method="lm")
    x, y, a, s, bb = sol.x
    return float(x), float(y), float(a), float(abs(s)), float(np.sqrt(np.mean(sol.fun ** 2)) / max(abs(a), 1e-12))


def fit3d(vol, guess, r=5, sigma=1.5, polarity=None):
    """As fit2d for a volume vol[z][y][x]; guess (x, y, z). Returns (x, y, z, amplitude, sigma, rel. residual)."""
    lo, hi = _window(vol, guess, r)
    w = np.asarray(vol[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]], float)
    if w.size == 0:
        return None
    b = np.median(w)
    d = w - b
    k = np.unravel_index(np.argmax(np.abs(d) if polarity is None else polarity * d), d.shape)
    zz, yy, xx = np.mgrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    p0 = [lo[0] + k[2], lo[1] + k[1], lo[2] + k[0], d[k], sigma, sigma, b]

    def res(p):     # separate sigma along z (missing wedge elongates the marker)
        return (p[3] * np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / (2 * p[4] ** 2) - (zz - p[2]) ** 2 /
                              (2 * p[5] ** 2)) + p[6] - w).ravel()

    sol = least_squares(res, p0, method="lm")
    x, y, z, a, s, sz, bb = sol.x
    return float(x), float(y), float(z), float(a), float(abs(s)), float(np.sqrt(np.mean(sol.fun ** 2)) / max(abs(a), 1e-12))
