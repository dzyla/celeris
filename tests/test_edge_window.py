# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The 3D jobs' box-edge window (engine.edge_window, image_mask_a < 0): on in a roomy box, left out in a tight one."""
import torch

from celeris import engine


def test_window_in_a_roomy_box():
    m = engine.edge_window(128, 128 * 2.0, 150.0, "cpu")          # 256 A box, 120 A particle: 2.1 x
    assert m.shape == (128, 128)
    assert float(m[64, 64]) == 1.0 and float(m[64, 64 + 50]) == 1.0      # inside 0.85 x the radius
    assert float(m[64, 0]) < 0.05 and float(m[0, 0]) == 0.0              # the edge and the corners


def test_no_window_in_a_tight_box():
    m = engine.edge_window(128, 128 * 1.8, 150.0, "cpu")          # 230 A box, 120 A particle: 1.92 x
    assert float(m.min()) == 0.0
    m = engine.edge_window(128, 128 * 1.5, 150.0, "cpu")          # 192 A box: 1.6 x
    assert torch.equal(m, torch.ones(128, 128))


def test_import_without_particle_size_has_none():
    # ImportParticles without particle_a: particle 60 % of the box (1.67 x), mask 1.25 x that (export.job_source)
    box_a = 300.0
    assert float(engine.edge_window(100, box_a, 1.25 * 0.6 * box_a, "cpu").min()) == 1.0


def test_threshold_and_unknown_diameter():
    d = 160.0
    b_a = engine.WINDOW_MIN_BOX * d / 1.25
    assert float(engine.edge_window(64, b_a - 1, d, "cpu").min()) == 1.0
    assert float(engine.edge_window(64, b_a, d, "cpu").min()) == 0.0
    assert float(engine.edge_window(64, 100.0, 0.0, "cpu").min()) == 0.0  # no diameter: the window as before


def _aligned(box_a, diameter_a, b=64, **kw):
    """What Classifier2D._fetch_align returns for a constant image (spectrum: DC only) in real space."""
    from types import SimpleNamespace
    x = torch.zeros(1, b, b // 2 + 1, dtype=torch.complex64)
    x[0, 0, 0] = 1.0                                              # norm="forward": a constant 1 image
    fake = SimpleNamespace(p=SimpleNamespace(image_mask_a=-1.0, diameter_a=diameter_a), box_a=box_a,
                           radius_a=diameter_a / 2, _fetch=lambda idx, dev, b_, k: x, **kw)
    y = engine.Classifier2D._fetch_align(fake, torch.zeros(1, dtype=torch.long), "cpu", b)
    return torch.fft.irfft2(y, s=(b, b), norm="forward")[0]


def test_tight_box_aligns_with_the_window():
    """In a box too tight for the loader's window the alignment circle (1.5 x the mask radius) is wider than the box:
    the window the loader left out is applied there instead (HCN1 at 1.32 x: 13.9 vs 15.6 % of
    particles > 30 deg off without it). In a roomy box the alignment mask is the circle alone, as before."""
    tight = _aligned(64 * 1.5, 120.0)                             # 96 A box, 96 A particle: 1.0 x the particle
    w = engine.soft_circle(64, 0.85 * 32, 0.15 * 32, "cpu")
    circle = engine.soft_circle(64, 1.5 * 60 / 1.5, 0.05 * 64, "cpu")
    assert torch.allclose(tight, circle * w, atol=1e-5) and float(tight[32, 0]) < 0.05
    roomy = _aligned(64 * 6.0, 120.0)                             # 384 A box: the loader windowed already
    assert torch.allclose(roomy, engine.soft_circle(64, 1.5 * 60 / 6.0, 0.05 * 64, "cpu"), atol=1e-5)
    local = _aligned(64 * 1.5, 120.0, align_window=False)        # LocalRefine: the circle alone in a tight box too
    assert torch.allclose(local, circle, atol=1e-5)
