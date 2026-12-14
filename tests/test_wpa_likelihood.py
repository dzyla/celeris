# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Likelihood weights of the 3D alignment and 3D classification (CPU, ~1 s).

A half spectrum's band summed with abinitio.half_plane_weight is half the sum over the full spectrum (each frequency
once): the kx = 0 column holds each frequency and its Friedel mate and gets half weight.

    pytest -q tests/test_wpa_likelihood.py
"""
import torch

from celeris import abinitio as ab
from celeris.engine import freqs


def test_half_plane_weight_is_the_full_spectrum_sum():
    b = 48
    g = torch.Generator().manual_seed(0)
    x, p = torch.randn((2, b, b), generator=g), torch.randn((2, b, b), generator=g)
    fy, fx = freqs(b, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= b / 2 - 1)
    X, P = torch.fft.rfft2(x, norm="forward")[:, band], torch.fft.rfft2(p, norm="forward")[:, band]
    hw = ab.half_plane_weight(fx, band)
    ll_half = ((X.conj() * P).real - 0.5 * P.abs() ** 2) @ hw
    k = torch.fft.fftfreq(b) * b
    keep = torch.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    keep = (keep >= 1) & (keep <= b / 2 - 1)
    Xf, Pf = torch.fft.fft2(x, norm="forward")[:, keep], torch.fft.fft2(p, norm="forward")[:, keep]
    ll_full = ((Xf.conj() * Pf).real - 0.5 * Pf.abs() ** 2).sum(1)
    assert torch.allclose(2 * ll_half, ll_full, rtol=1e-4, atol=1e-6), (ll_half, ll_full)
    # without the weight the kx = 0 column counts twice
    ll_flat = ((X.conj() * P).real - 0.5 * P.abs() ** 2).sum(1)
    assert not torch.allclose(2 * ll_flat, ll_full, rtol=1e-3)
