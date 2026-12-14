# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A map's scale to the particles does not depend on the box the fit runs at (jobs._scale_to_data).

Particles = the map's exact CTF-modulated projections, so the fitted scale must be 1. The fit crops to the band's
box; with the voxel values kept there ((b / b0)^3) it came out b0 / b too large, and every Refine3D / Class3D /
Subtract start from another job's map (and the map-only start's polish) began that much too strong."""
from types import SimpleNamespace

import torch

from celeris import abinitio as ab, gpu, jobs
from celeris.engine import Optics, ctf_2d, freqs, ft_resize


def test_scale_fit_is_box_invariant():
    dev = gpu.default()
    B, box_a, n = 64, 64 * 4.0, 60
    g = torch.Generator().manual_seed(5)
    v = torch.randn(B, B, B, generator=g)
    F = torch.fft.fftshift(torch.fft.fftn(v))
    z = torch.arange(B) - B // 2
    r = torch.sqrt(z[:, None, None] ** 2 + z[None, :, None] ** 2 + z[None, None, :] ** 2)
    F[r > 12] = 0                                   # signal within every box the fit may crop to
    v = torch.fft.ifftn(torch.fft.ifftshift(F)).real.to(dev)
    V = ab.Volume(B, dev)
    V.set_real(v)
    ang = torch.rand(n, 3, generator=g) * torch.tensor([360., 180., 360.])
    A = ab.euler_to_matrix(*ang.T)
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = torch.linspace(10000., 20000., n)
    ctf_p[:, 1] = ctf_p[:, 0]
    ctf_p[:, 5] = 1.
    optics = Optics(300., 2.7, .1)
    fy, fx = freqs(B, dev)
    x = V.project(A.to(dev)) * ctf_2d(ctf_p.to(dev), optics, fy, fx, box_a)
    clf = SimpleNamespace(dev=torch.device(dev), box_a=box_a, ctf_p=ctf_p, optics=optics,
                          _fetch=lambda j, d, b: ft_resize(x[torch.as_tensor(j).to(x.device)], b).to(d))
    idx = torch.arange(n)
    t = torch.zeros(n, 2)
    for res in (20.0, 10.0):                         # fitted on a box of 34 / 60 px: both must give 1
        s = jobs._scale_to_data(clf, idx, A, t, v, B, res)
        assert abs(s - 1.0) < 0.02, (res, s)
