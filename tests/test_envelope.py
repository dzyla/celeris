# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The 3D sphere of refinements holds the map's density, not only the 2D particle mask's diameter
(abinitio.envelope_diameter): an elongated particle longer than the mask diameter must not be cut. CPU, seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_envelope.py
"""
import torch

from celeris import abinitio as ab


def _ellipsoid(n, apix, semi_a, noise=0.0, seed=0):
    r = (torch.arange(n, dtype=torch.float32) - n // 2) * apix
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = ((x / semi_a[0]) ** 2 + (y / semi_a[1]) ** 2 + (z / semi_a[2]) ** 2 <= 1).float()
    if noise:
        v = v + noise * torch.randn(v.shape, generator=torch.Generator().manual_seed(seed))
    return v


def test_elongated_particle_gets_a_larger_sphere():
    n, apix = 128, 4.0                       # 512 A box
    v = _ellipsoid(n, apix, (60.0, 60.0, 190.0), noise=0.3)     # 380 A long
    d = ab.envelope_diameter(v, apix, 250.0)
    assert d >= 380.0 + 2 * 10.0, d          # the long axis plus most of the margin
    assert d <= (n - 10) * apix + 1e-3


def test_compact_particle_keeps_the_particle_mask():
    n, apix = 96, 4.0
    v = _ellipsoid(n, apix, (60.0, 60.0, 60.0), noise=0.3)
    assert ab.envelope_diameter(v, apix, 250.0) == 250.0


def test_noise_only_keeps_the_particle_mask():
    v = 0.3 * torch.randn((96, 96, 96), generator=torch.Generator().manual_seed(3))
    assert ab.envelope_diameter(v, 4.0, 200.0) == 200.0


def test_mask_diameter_takes_the_larger():
    class P:
        diameter_a = 200.0

    class C:
        p = P()

    c = C()
    assert ab.mask_diameter(c) == 200.0
    c.envelope_a = 350.0
    assert ab.mask_diameter(c) == 350.0
