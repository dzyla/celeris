# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Front-end regression tests with a known answer, CPU (~10 s).

    CELERIS_DEVICE=cpu pytest -q tests/test_frontend_review.py
"""

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.engine import Optics, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


def test_ctf_recovers_strong_astigmatism():
    """Astigmatism beyond the first search grid (0.32 x the mean defocus): 3,500 A at 8,000 A came out 2,963 A with a
    claimed 5.0 A fit resolution, 6,000 A at 8,000 A as 2,940 A (simulated power spectra); the
    grid now goes further out while its largest astigmatism wins. Ordinary astigmatism: the same search as before."""
    dev, b, apix = gpu.default(), 1024, 1.0
    optics = Optics(300, 2.7, 0.1)
    from celeris.engine import ctf_2d
    fy, fx = freqs(b, dev)
    k = torch.sqrt((fy[:, None] / (b * apix)) ** 2 + (fx[None] / (b * apix)) ** 2)
    for du, dv in ((9750.0, 6250.0), (11000.0, 5000.0)):
        c = ctf_2d(torch.tensor([[du, dv, 60.0, 0.0, 0.0, 1.0]], device=dev), optics, fy, fx, b * apix)[0]
        g = torch.Generator(device=dev).manual_seed(1)
        sig = torch.fft.rfft2(torch.randn(b, b, generator=g, device=dev)) * c * torch.exp(-60 * k ** 2)
        noise = torch.fft.rfft2(torch.randn(b, b, generator=g, device=dev)) * (0.6 + 0.4 * torch.exp(-200 * k ** 2))
        fit = pp.estimate_ctf(torch.fft.irfft2(sig + noise, s=(b, b)), apix, optics)
        assert abs(fit.defocus_u - du) < 150 and abs(fit.defocus_v - dv) < 150, fit
        assert abs((fit.angle - 60.0 + 90) % 180 - 90) < 3, fit


def test_exposure_is_per_movie_pixel():
    """A micrograph binned 2 x keeps the mean per pixel: its exposure per A^2 is per the movie's pixel (10 e/A^2 read
    2.5 per the micrograph's). Jobs made before (no exposure_model) keep their old values."""
    rng = np.random.default_rng(0)
    n, lam, apix = 10, 0.25, 0.5                     # 1 e/A^2 per frame on 0.5 A pixels
    frames = rng.poisson(lam, (n, 256, 256)).astype(np.uint8)
    true = n * lam / apix ** 2
    for b in (1, 2):
        mic = pp.motion_correct(frames, None, apix, dose_per_frame=lam / apix ** 2, bin=b, patches=0, align_apix=4.0)
        e = pl.micrograph_exposure(dict(exposure_model=pp.EXPOSURE_MODEL), apix, mic)
        assert abs(e / true - 1) < 0.02, (b, e)
        old = pl.micrograph_exposure({}, apix, mic)
        assert abs(old * b ** 2 / true - 1) < 0.02, (b, old)
