# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-particle motion (tomo_motion) on synthetic correlation surfaces with known answers (CPU, seconds):

- half-set independence: a half set's trajectories are a function of its own images only - changing every image of
  the other half set (its noise, its motion) leaves them bit for bit the same, in a plain fit and in the held-out
  choice of the prior strengths' fits;
- planted smooth trajectories come back within the images' noise; still particles: no prior strength gains on
  held-out tilts, nothing moves;
- RELION's parameters in this module's units (`relion_equivalent`).

    pytest -q tests/test_tomo_motion_halves.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import tomo_motion as tm
from celeris.tomo_io import tilt_matrices


def _drift(amp_a, L_a=2000.0, pre0=30.0, phase=0.5):
    """Displacement (Å) linear in dose (amp_a per 60 e/Å^2, zero at pre-exposure pre0), its direction a smooth function
    of the particle's position."""
    def f(X, pre):
        X = np.asarray(X, np.float64)
        u = np.c_[np.cos(2 * np.pi * X[:, 0] / L_a + phase), np.sin(2 * np.pi * X[:, 1] / L_a),
                  0.4 * np.ones(len(X))]
        return amp_a * ((pre - pre0) / 60.0) * u
    return f


def _data(drift_of_half, n=160, seed=0, noise_seed=None, sigma_a=1.5):
    """MotionData of one series (21 tilts, +-60 deg, 3 e/Å^2 each, in dose order): particles in a 3000 x 3000 x 300 Å
    slab, half set = x > 0; image surfaces -|g - (d_true + e)|^2 / (4 a sigma^2) (the image measures its displacement
    with sd sigma_a, e its noise). drift_of_half(h) gives each half set's motion; noise_seed[h] the noise of half h's
    images (positions and half sets from seed alone)."""
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(-1500, 1500, n), rng.uniform(-1500, 1500, n), rng.uniform(-150, 150, n)]
    half = (X[:, 0] > 0).astype(np.int64)
    noise = [np.random.default_rng(1000 + seed + 17 * h if noise_seed is None else noise_seed[h]) for h in (0, 1)]
    tilts = np.arange(-60, 61, 6.0)
    order = np.argsort(np.abs(tilts), kind="stable")
    pre = np.empty(len(tilts))
    pre[order] = 3.0 * np.arange(len(tilts))
    A = tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), 85.0))
    frame = np.empty(len(tilts), np.int64)
    frame[order] = np.arange(len(tilts))
    g = tm.offset_grid(8.0, 0.5, "cpu")
    P = len(g)
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    a = 0.5
    p_i, t_i, S, truth = [], [], [], []
    for t in range(len(tilts)):
        d = np.zeros((n, 2))
        e = np.zeros((n, 2))
        for h in (0, 1):
            k = half == h
            d[k] = (A[t, :2] @ drift_of_half(h)(X[k], pre[t]).T).T
            e[k] = d[k] + noise[h].normal(0, sigma_a, (int(k.sum()), 2))
        S.append(-((gx[None] - torch.as_tensor(e[:, 0, None, None], dtype=torch.float32)) ** 2 +
                   (gy[None] - torch.as_tensor(e[:, 1, None, None], dtype=torch.float32)) ** 2) / (4 * a * sigma_a ** 2))
        p_i.append(np.arange(n))
        t_i.append(np.full(n, t))
        truth.append(d)
    p, t = np.concatenate(p_i), np.concatenate(t_i)
    S = torch.cat(S)
    S = S - S[:, P // 2, P // 2][:, None, None]
    md = tm.MotionData(S, g, p, frame[t], t, np.full(len(p), a), A[t, :2], np.zeros((len(p), 9)), X, half,
                       np.zeros(n, np.int64), {0: np.sort(pre)}, np.zeros(len(tilts), np.int64), "cpu")
    return md, np.concatenate(truth), half


def test_half_set_trajectories_never_depend_on_the_other_half():
    """Half set 0's fit is the same whatever half set 1's images hold (another noise draw, another motion): the
    trajectories of each half set come from an optimisation of its own terms alone."""
    still = lambda X, pre: np.zeros((len(X), 3))
    mdA, _, half = _data(lambda h: _drift(6.0), noise_seed=(11, 12))
    mdB, _, _ = _data(lambda h: _drift(6.0) if h == 0 else still, noise_seed=(11, 99))
    k0 = torch.as_tensor(half == 0)
    k1 = ~k0
    img0 = torch.as_tensor(half[mdA.p_np] == 0)
    assert torch.equal(mdA.S[img0], mdB.S[img0]) and not torch.equal(mdA.S[~img0], mdB.S[~img0])
    for kw in (dict(), dict(train=tm.heldout_frames(mdA))):
        oA = tm.fit(mdA, 0.1, 1000.0, iters=120, **kw)
        oB = tm.fit(mdB, 0.1, 1000.0, iters=120, **kw)
        assert torch.equal(oA["D"][k0], oB["D"][k0]), float((oA["D"][k0] - oB["D"][k0]).abs().max())
        assert not torch.equal(oA["D"][k1], oB["D"][k1])
    # with an acceleration term too
    oA = tm.fit(mdA, 0.1, 1000.0, 0.03, iters=80)
    oB = tm.fit(mdB, 0.1, 1000.0, 0.03, iters=80)
    assert torch.equal(oA["D"][k0], oB["D"][k0])


def test_planted_trajectories_recovered_and_still_particles_stay():
    """Smooth trajectories planted in both half sets come back far closer than the single images say (held-out
    choice of the prior); still particles: no prior strength chosen, D exactly 0."""
    md, truth, _ = _data(lambda h: _drift(6.0))
    ch = tm.choose(md, log=lambda *a: None, iters=120)
    assert ch["s_vel"] > 0 and ch["z"] >= tm.MIN_Z, ch
    out = tm.fit(md, ch["s_vel"], ch["s_div"], ch["s_acc"], iters=300)
    d = tm.image_displacements(md, out["D"]).numpy()
    rms = lambda x: float(np.sqrt((x ** 2).sum(1).mean()))
    single = 1.5 * math.sqrt(2)                                          # one image alone: sd 1.5 Å per axis
    assert rms(d - truth) < 0.35 * rms(truth) and rms(d - truth) < 0.4 * single, (rms(d - truth), rms(truth), ch)
    md0, _, _ = _data(lambda h: (lambda X, pre: np.zeros((len(X), 3))), seed=1)
    ch0 = tm.choose(md0, log=lambda *a: None, iters=120)
    assert ch0["s_vel"] == 0 and ch0["gain"] == 0, ch0


def test_relion_equivalent_parameters():
    """relion_tomo_align's motion prior as published (Zivanov et al. 2022, eLife 11:e83724, Eqs. 38-42): velocities =
    a Gaussian-process basis x coefficients whose negative log-likelihood is the sum of their squares, i.e. a
    coefficient variance of 1/2 against N(0, 1) here (sd / sqrt 2). Both sigmas scaled by the frame dose unless
    --abs_params, read black-box from RELION's own log: the tutorial's --s_vel 0.2 --s_div 5000 at 3 e/Å^2 per tilt
    print 0.444444 px/frame and 11111.1 px at 1.35 Å/px."""
    v, d = tm.relion_equivalent(0.2, 5000.0, 3.0)
    assert v == pytest.approx(0.2 / math.sqrt(2)) and d == pytest.approx(15000.0)
    assert 0.2 * 3.0 / 1.35 == pytest.approx(0.444444, abs=1e-6) and 5000 * 3.0 / 1.35 == pytest.approx(11111.1, abs=0.1)
    v, d = tm.relion_equivalent(0.2, 5000.0, 3.0, scaled_by_dose=False)        # --abs_params
    assert v == pytest.approx(0.2 / 3.0 / math.sqrt(2)) and d == pytest.approx(5000.0)
