# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoRefine3D local_motion "bayesian" (bayesmotion.solve_tilts): synthetic 3D motion over a dose-symmetric tilt
series, seen through each tilt's projection as noisy shift log-likelihood windows. CPU."""
import numpy as np
import torch

from celeris import bayesmotion as bm


def _tilts(n=13, step=10.0):
    """Dose-symmetric order 0, +3, -3, -6, +6, ... : angles (deg) by slot and the (2, 3) projections."""
    ang = [0.0]
    k = 1
    while len(ang) < n:
        s = 1 if (k % 2) else -1
        ang += [s * k * step, -s * k * step][: n - len(ang)]
        k += 1
    P = []
    for a in np.deg2rad(ang):
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])   # tilt about y
        P.append(R[:2])
    return np.array(ang), np.array(P, np.float32)


def _scene(n_part=120, n_tilt=13, noise=1.0, kappa=0.6, W=4, apix=1.0, seed=0, div=600.0):
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(0, 2000, (n_part, 2)), rng.uniform(-150, 150, n_part)]
    _, P = _tilts(n_tilt)
    # true 3D motion: smooth over the particles (two broad modes) and over the dose (a drift that slows), z included
    dose = np.arange(n_tilt, dtype=float)
    a = rng.normal(0, 1, (3, 3))
    field = np.stack([np.sin(X[:, 0] / div * (1 + i) + a[i, 0]) + np.cos(X[:, 1] / div + a[i, 1]) for i in range(3)], 1)
    traj = field[:, None, :] * (np.sqrt(dose + 1) - 1)[None, :, None] * 0.8          # (n, t, 3) Å
    traj = traj - traj.mean(1, keepdims=True)
    pid = np.repeat(np.arange(n_part), n_tilt)
    slot = np.tile(np.arange(n_tilt), n_part)
    proj = torch.as_tensor(P[slot])
    u_true = np.einsum("mij,mj->mi", P[slot], traj[pid, slot])                         # (m, 2) image shifts
    g = np.arange(-W, W + 1) * apix
    # each image: log-likelihood -kappa/2 |u - (u_true + noise)|^2 on the window ([dy, dx])
    obs = u_true + rng.normal(0, noise, u_true.shape)
    dy = g[None, :, None] - obs[:, 1, None, None]
    dx = g[None, None, :] - obs[:, 0, None, None]
    ccw = torch.as_tensor(-0.5 * kappa * (dx ** 2 + dy ** 2), dtype=torch.float32)
    half = rng.integers(0, 2, n_part)
    return dict(X=X, pid=pid, slot=slot, proj=proj, ccw=ccw, u_true=u_true, obs=obs, half=half, W=W, apix=apix,
                n_tilt=n_tilt, traj=traj)


def _solve(sc, h):
    """As tomo_refine.tilt_motion: each half set in a solve of its own."""
    out = np.zeros((len(sc["pid"]), 2))
    for v in (0, 1):
        groups = [np.flatnonzero(sc["half"] == v)]
        steps = np.full((1, sc["n_tilt"] - 1), 3.0)
        u = bm.solve_tilts(sc["ccw"], sc["W"] * sc["apix"], sc["pid"], sc["slot"], sc["proj"],
                           torch.zeros((len(sc["pid"]), 2)), groups, sc["X"], steps, h, dev="cpu").numpy()
        k = sc["half"][sc["pid"]] == v
        out[k] = u[k]
    return out


def _rms(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(1).mean()))


def test_tilt_gp_beats_each_image_alone():
    sc = _scene()
    u = _solve(sc, bm.Hyper(0.3, 2000.0, 2.0))
    alone = np.clip(sc["obs"], -sc["W"], sc["W"])               # each image's own peak (no prior)
    e_gp, e_alone = _rms(u, sc["u_true"]), _rms(alone, sc["u_true"])
    size = float(np.sqrt((sc["u_true"] ** 2).sum(1).mean()))
    assert e_gp < 0.6 * e_alone, (e_gp, e_alone)
    assert e_gp < 0.7 * size, (e_gp, size)          # measured 0.57 vs motion 0.90, images alone 1.42 A


def test_tilt_gp_at_more_noise():
    """Noisier images (1.5 A per tilt image, motion 0.9 A rms, tilts to +-60 deg in dose-symmetric order): each image
    alone is worse than no motion at all, the GP still recovers most of it (measured 0.82 vs 2.11 A)."""
    sc = _scene(noise=1.5)
    u = _solve(sc, bm.Hyper(0.3, 2000.0, 2.0))
    size = float(np.sqrt((sc["u_true"] ** 2).sum(1).mean()))
    assert _rms(u, sc["u_true"]) < 0.95 * size


def test_tilt_halves_independent():
    sc = _scene(seed=3)
    h = bm.Hyper(0.3, 2000.0, 2.0)
    both = _solve(sc, h)
    sc2 = dict(sc)
    other = np.flatnonzero(sc["half"] == 1)
    imgs = np.isin(sc["pid"], other)
    ccw = sc["ccw"].clone()
    ccw[torch.as_tensor(imgs)] = torch.flip(ccw[torch.as_tensor(imgs)], (1, 2))     # half 1's data changed
    sc2["ccw"] = ccw
    changed = _solve(sc2, h)
    keep = ~imgs
    assert np.allclose(both[keep], changed[keep], atol=0)
    assert not np.allclose(both[imgs], changed[imgs], atol=1e-2)
