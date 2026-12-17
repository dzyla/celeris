# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Evaluate selected CTF frequencies with the same values and derivatives as a full plane."""
from dataclasses import replace

import pytest
import torch

from celeris import gpu
from celeris.engine import Optics, ctf_2d, freqs


def test_selected_angle_matches_full_plane_at_simd_tail() -> None:
    # One sample from a 64-pixel mode fit. atan2 in a scalar tail can round differently on CPU.
    fy, fx = freqs(64, "cpu")
    p = torch.tensor([[22498.798828125, 22948.7734375, 46.09035110473633, 0., 0., 1.]])
    at = torch.tensor([63 * len(fx) + 12])
    args = p, Optics(300., 2.7, 0.1), fy, fx, 256.
    torch.testing.assert_close(ctf_2d(*args, at=at), ctf_2d(*args).flatten(1)[:, at], atol=0, rtol=0)


@pytest.mark.parametrize("box", [31, 32])
@pytest.mark.parametrize("mode", ["plain", "no_ctf", "phase_flip", "premultiplied", "even", "mag", "refocus"])
@pytest.mark.parametrize("bfactor", [None, False, True])
def test_selected_values(box: int, mode: str, bfactor: bool | None) -> None:
    dev = gpu.default()
    opt = Optics(200, 1.4, 0.1)
    if mode in ("no_ctf", "phase_flip", "premultiplied"):
        opt = replace(opt, **{mode: True})
    if mode == "even":
        opt = replace(opt, even_u4=(.2, -.1, .1, .03, -.02, .02, .03, .01, -.03, .04, -.01, .02), even_s_max=.5)
    if mode == "mag":
        opt = replace(opt, ctf_mag=(1.03, .01, -.02, .98), even_u4=(.2, -.1, .1, .03, -.02), even_s_max=.5)
    if mode == "refocus":
        opt = replace(opt, refocus=(10., [1., .6, .3, .1, .01], [1., .8, .4, .2, .02]))
    p = torch.tensor([[15000., 14500., 32., 10., 20., 1.], [-9000., -8000., -14., -10., 0., .7],
                      [0., 0., 0., 0., 10., .5]], device=dev)
    fy, fx = freqs(box, dev)
    size = len(fy) * len(fx)
    at = torch.tensor([size-1, 0, size//2, 7, 7, len(fx)-1, -1], device=dev)
    for offsets, intact in [(None, False), (torch.tensor([5., -21., 47.], device=dev), True)]:
        ref = ctf_2d(p, opt, fy, fx, box * .885, offsets, intact, bfactor).flatten(1)[:, at]
        actual = ctf_2d(p, opt, fy, fx, box * .885, offsets, intact, bfactor, at=at)
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)


def test_selected_derivatives() -> None:
    dev = gpu.default()
    p = torch.tensor([[15000., 14500., 32., 10., 20., 1.], [19000., 18000., 14., 22., 0., .7]],
                     dtype=torch.float64, device=dev, requires_grad=True)
    fy, fx = (x.double() for x in freqs(32, dev))
    at = torch.tensor([0, 23, 81, 312, 23], device=dev)
    opt = Optics(200, 1.4, .1)
    full = ctf_2d(p, opt, fy, fx, 32 * .885, bfactor=True).flatten(1)[:, at]
    selected = ctf_2d(p, opt, fy, fx, 32 * .885, bfactor=True, at=at)
    grad_full, = torch.autograd.grad(full.sum(), p)
    grad_selected, = torch.autograd.grad(selected.sum(), p)
    torch.testing.assert_close(grad_selected, grad_full, atol=1e-10, rtol=1e-10)
