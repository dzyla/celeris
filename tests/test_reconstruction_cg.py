# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

import torch

from celeris.abinitio import euler_to_matrix, Volume, _regularise_solve
from celeris.reconstruction_cg import FourierSlices, solve, fsc_prior


def test_matched_trilinear_adjoint_and_normal_symmetry():
    torch.manual_seed(11)
    b, n = 10, 7
    a = euler_to_matrix(*(torch.rand(3, n) * 180))
    op = FourierSlices(b, a, torch.randn(n, b, b // 2 + 1), batch=3)
    x = torch.randn(b, b, b)
    # Physical real-image Fourier data ensure the Hermitian kx=0 column is valid.
    y = torch.fft.rfft2(torch.randn(1, n, b, b), norm="forward")
    hw = torch.ones(b // 2 + 1); hw[0] = .5
    lhs = (op.forward(x).conj() * y * hw).real.sum()
    rhs = (x * op.adjoint(y)).sum()
    assert torch.allclose(lhs, rhs, atol=2e-6, rtol=2e-5)
    z = torch.randn_like(x)
    nx, nz = op.adjoint(op.forward(x)), op.adjoint(op.forward(z))
    assert torch.allclose(op.normal(x), nx, atol=2e-6, rtol=2e-5)
    assert torch.allclose((x * nz).sum(), (z * nx).sum(), atol=2e-5, rtol=2e-5)


def test_cg_reduces_data_error_on_known_object():
    torch.manual_seed(17)
    b, n = 12, 40
    a = euler_to_matrix(*(torch.rand(3, n) * 180))
    op = FourierSlices(b, a, torch.ones(n, b, b // 2 + 1))
    x = torch.arange(b) - b // 2
    z, y, x = torch.meshgrid(x, x, x, indexing="ij")
    truth = torch.exp(-((x-2).square() + y.square() + (z+1).square()) / 3.)
    data = op.forward(truth)
    diagonal = Volume(b, "cpu")
    diagonal.insert(data[0], torch.ones_like(data[0].real), a, b/2-1)
    _regularise_solve(diagonal, .02)
    baseline = diagonal.real()
    result, residual = solve(op, data, ridge=1e-4, iterations=12, initial=baseline)
    assert residual[-1] < residual[0] * .03
    err = (op.forward(result) - data).abs().square().sum()
    baseline_err = (op.forward(baseline) - data).abs().square().sum()
    assert err < baseline_err * .01
    assert torch.nn.functional.cosine_similarity(result.flatten(), truth.flatten(), dim=0) > .999


def test_spectral_prior_is_positive_and_self_adjoint():
    torch.manual_seed(5)
    b = 10
    prior = fsc_prior(b, torch.linspace(.99, -.1, b//2+1), .2)
    x, y = torch.randn(2, b, b, b)
    assert (x * prior(x)).sum() > 0
    assert torch.allclose((x * prior(y)).sum(), (y * prior(x)).sum(), atol=2e-3, rtol=1e-5)
