# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""abinitio.grid_sample_1: one volume sampled at one grid, on the CPU cut into a batch of torch.get_num_threads() pieces
(PyTorch's CPU grid_sample works in parallel over the batch only). Bit-identical to the plain call for every thread
count and grid size, the remainder piece included.

    pytest -q tests/test_cpu_grid_sample.py
"""
import pytest
import torch
import torch.nn.functional as F

from celeris import abinitio as ab


def _plain(v, g):
    return F.grid_sample(v[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


@pytest.mark.parametrize("threads", [1, 2, 3, 4])
@pytest.mark.parametrize("shape", [(1, 37, 15, 1, 3), (1, 5, 7, 9, 3), (1, 3, 11, 1, 3), (1, 1, 4, 1, 3)])
def test_same_values_as_one_grid_sample(threads, shape):
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        g = torch.Generator().manual_seed(sum(shape) + threads)
        v = torch.randn(2, 12, 10, 8, generator=g)
        grid = torch.rand(shape, generator=g) * 2.4 - 1.2          # some points outside: zeros padding
        out = ab.grid_sample_1(v, grid)
        assert out.shape == _plain(v, grid).shape
        assert torch.equal(out, _plain(v, grid))
    finally:
        torch.set_num_threads(old)


def test_volume_projection_unchanged():
    """Volume.project (the torch path) gives the same projections with 1 and 4 threads."""
    g = torch.Generator().manual_seed(0)
    b = 16
    vol = ab.Volume(b, "cpu")
    vol.ft = torch.randn(vol.ft.shape, generator=g)
    A = torch.linalg.qr(torch.randn(7, 3, 3, generator=g))[0]
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = vol.project(A)
        torch.set_num_threads(4)
        four = vol.project(A)
    finally:
        torch.set_num_threads(old)
    assert one.shape == (7, b, b // 2 + 1) and torch.equal(one, four)


def test_autograd_uses_the_plain_call(monkeypatch):
    """A volume that needs gradients is sampled in ONE piece (an expanded batch's backward makes one gradient volume
    per piece); the values and the gradient equal the plain call's."""
    calls = []
    real = F.grid_sample

    def spy(inp, grid, **kw):
        calls.append(inp.shape[0])
        return real(inp, grid, **kw)

    g = torch.Generator().manual_seed(3)
    v = torch.randn(2, 9, 8, 7, generator=g, requires_grad=True)
    grid = torch.rand((1, 13, 6, 1, 3), generator=g) * 2 - 1
    old = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        monkeypatch.setattr(ab.F, "grid_sample", spy)
        out = ab.grid_sample_1(v, grid)
        out.square().sum().backward()
        assert calls == [1]
        g1 = v.grad.clone()
        v.grad = None
        _plain(v, grid).square().sum().backward()
        assert torch.equal(g1, v.grad)
        calls.clear()
        with torch.no_grad():
            ab.grid_sample_1(v, grid)                     # no gradients wanted: the threaded batch again
        assert calls == [4]
    finally:
        torch.set_num_threads(old)
