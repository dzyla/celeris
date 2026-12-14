# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The map-warp prototype (scripts/mapwarp_eval.py), on a phantom (runs on the CPU): a known deformation in the basis gains on
other particles' left-out Fourier rings, far above random directions, and its variance comes back; a rigid particle gains
nothing there."""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import mapwarp_eval as mw  # noqa: E402

from celeris import abinitio as ab  # noqa: E402
from celeris import gpu  # noqa: E402
from celeris.engine import Optics  # noqa: E402

B, APIX = 36, 3.0


def _blobs(dev):
    """Twenty Gaussian blobs in two lobes."""
    rng = np.random.default_rng(0)
    c = (torch.arange(B, device=dev, dtype=torch.float32) - B // 2)
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros((B, B, B), device=dev)
    for p in np.r_[rng.normal((-6, 0, 0), 2.5, (10, 3)), rng.normal((7, 0, 0), 2.5, (10, 3))]:
        v += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * 1.6 ** 2))
    return v


def _run(bend_a, N=600, noise=0.15, seed=0):
    """Images = projection of the phantom + theta x projection of one tangent map, theta ~ N(0, bend_a^2) Å: a deformation
    in the basis, in the first-order regime."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(seed)
    A = ab.euler_to_matrix(torch.rand(N, generator=g) * 360, torch.rand(N, generator=g) * 180, torch.rand(N, generator=g) * 360).float()
    m = _blobs(dev)
    mask = (m > 0.02 * m.max()).float()
    v = ab.Volume(B, dev)
    v.set_real(m * mask)
    X = v.project(A.to(dev))
    amp = float(X.abs().pow(2).mean().sqrt())
    half = np.arange(N) % 2
    images = lambda k: X[k.to(dev)] + (noise * amp * (torch.randn((len(k),) + X.shape[1:], generator=torch.Generator().manual_seed(int(k[0]))) * (1 + 0j)  # noqa: E731
                                                      + 1j * torch.randn((len(k),) + X.shape[1:], generator=torch.Generator().manual_seed(int(k[0]) + 7)))).to(dev)
    t, c = torch.zeros((N, 2)), torch.zeros((N, 6))
    opt = Optics(300, 2.7, 0.1, no_ctf=True)
    if bend_a:
        images = mw.bent_images(images, m, mask, APIX, 3, bend_a, A, t, c, opt, B * APIX, dev, seed=seed)
    terms, _ = mw.normal_equations(images, c, A, t, half, np.arange(N) // 50, m, m, mask, APIX, opt, B * APIX, 7.0, 3, 32, dev,
                                   log=lambda *a: None)
    return mw.analyse(terms, K_list=(1, 2), seed=seed)


def test_deformation_gains_on_held_out_particles():
    r = _run(1.0)
    k1 = r["modes"][0]
    assert k1["gain_modes_nats"] > 1.0, r
    assert k1["gain_modes_nats"] > 5 * max(k1["gain_random_nats"], 0.05), r
    assert k1["gain_modes_nats"] > 5 * k1["gain_modes_sem"], r
    assert 0.6 < r["var_top"][0] < 1.6, r                     # the known variance comes back


def test_rigid_particle_gains_nothing():
    r = _run(0.0)
    assert r["modes"][0]["gain_modes_nats"] < 0.1 * _run(1.0)["modes"][0]["gain_modes_nats"], r
    assert r["var_top"][0] < 0.25, r
