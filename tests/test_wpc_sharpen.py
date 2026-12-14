# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sharpen: past the first zero of the corrected FSC nothing is passed, even with a low-pass at Nyquist, finer than the
resolution (CPU, seconds).

    pytest -q tests/test_wpc_sharpen.py
"""
import numpy as np

from celeris.sharpen import SharpenSettings, postprocess

N = 96


def test_no_weight_past_the_fsc_zero():
    rng = np.random.default_rng(0)
    k = np.sqrt(np.fft.fftfreq(N)[:, None, None] ** 2 + np.fft.fftfreq(N)[None, :, None] ** 2
                + np.fft.rfftfreq(N)[None, None, :] ** 2)
    sig = np.fft.irfftn(np.exp(2j * np.pi * rng.random(k.shape)) * (k < 1 / 8.0), s=(N,) * 3, axes=(0, 1, 2))   # signal to 8 A only
    z, y, x = np.mgrid[:N, :N, :N] - N // 2
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    v = sig * np.clip((30 - r) / 4 + 0.5, 0, 1)
    v /= v.std()
    h1, h2 = (np.float32(v + 1.0 * rng.standard_normal(v.shape)) for _ in range(2))
    mask = np.float32(np.clip((36 - r) / 6 + 0.5, 0, 1))
    out = postprocess(h1, h2, mask, 1.0, SharpenSettings(resolution_a=2.0, b_factor=-50.0), dev="cpu")
    fc = out["fsc"]["corrected"]
    k0 = int(np.nonzero(fc[N // 8:] <= 0)[0][0]) + N // 8           # the first zero (29 here, 2 shells past 0.143)
    assert k0 < N // 2 - 4
    F = np.abs(np.fft.rfftn(out["sharp"]))                          # the filter, seen in the (unmasked) sharpened map
    sh = np.round(k * N).astype(int)
    shell = np.array([F[sh == i].mean() for i in range(N // 2)])
    assert shell[k0:N // 2 - 1].max() < 1e-4 * shell[2:9].max(), shell[k0:]
