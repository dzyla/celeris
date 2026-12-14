# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

import math

import torch

from celeris.abinitio import _subpixel_pose_terms, _joint_shift_peak


def test_interpolated_shift_recovers_scale_and_residual():
    # A noiseless particle with a true shift between search-grid points. The residual and
    # fitted amplitude must describe the stored, interpolated pose, not the grid centre.
    fx = torch.tensor([0.0, 1.0, 3.0, 5.0])
    fy = torch.tensor([2.0, -1.0, 1.0, -3.0])
    projection = torch.tensor([[1 + 2j, 2 - 1j, 0.5 + 1j, 1 - 0.5j]])
    ctf = torch.tensor([[0.7, -0.5, 0.9, 0.4]])
    weights = torch.tensor([1.0, 2.0, 0.5, 1.5])
    delta = torch.tensor([[0.35, -0.27]])
    ph = 2 * math.pi / 12
    true_phase = torch.exp(-1j * ph * (fx * delta[:, :1] + fy * delta[:, 1:]))
    x = 1.8 * projection * ctf * true_phase
    phase, cross = _subpixel_pose_terms(x, projection, ctf, torch.ones_like(x), delta, fx, fy, ph, weights)
    power = (projection.abs().square() * ctf.square() * weights).sum(1)
    assert torch.allclose(cross / power, torch.tensor([1.8]), atol=1e-6)
    assert torch.allclose(x, 1.8 * projection * ctf * phase, atol=1e-6)
    grid_cross = (x.conj() * projection * ctf * weights).real.sum(1)
    assert float(grid_cross / power) < 1.79


def test_joint_shift_fit_recovers_correlated_peak():
    y, x = torch.meshgrid(torch.arange(-1., 2.), torch.arange(-1., 2.), indexing="ij")
    dx, dy = x - 0.23, y + 0.31
    likelihood = -2 * dx.square() - 1.5 * dy.square() - 1.2 * dx * dy
    offset, valid = _joint_shift_peak(likelihood[None])
    assert valid.all()
    assert torch.allclose(offset[0], torch.tensor([0.23, -0.31]), atol=1e-6)


def test_joint_shift_fit_rejects_flat_and_saddle():
    y, x = torch.meshgrid(torch.arange(-1., 2.), torch.arange(-1., 2.), indexing="ij")
    _, valid = _joint_shift_peak(torch.stack((torch.zeros_like(x), x.square() - y.square())))
    assert not valid.any()
