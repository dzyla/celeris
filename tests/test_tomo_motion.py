# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A sparse counting tilt movie through TomoMotionCtf's motion correction (tomo_preprocess.tilt_motion_correct), with
a gain reference that is not flat (CPU, a few seconds): no fixed gain pattern may enter the sums, the alignment must
follow the specimen's drift (not lock at zero shift on a static pattern), and the even / odd sums must correlate.

A movie like the RELION 5 tutorial's tilt movies: 8 frames, ~0.06 e/px per frame, counts scaled by 16 (most pixels
0 in the sum: preprocess.frame_defects' sparse rule), drifting 2.5 A per frame.

    pytest -q tests/test_tomo_motion.py
"""
import numpy as np
import pytest

from celeris import preprocess as pp
from celeris.tomo_preprocess import tilt_motion_correct

NY = NX = 768
APIX, FRAMES, DOSE_PX, SCALE = 1.0, 8, 0.06, 16
DRIFT = np.array([2.5, -1.5])                     # A per frame (x, y)


def _movie(seed=0, flat=False):
    rng = np.random.default_rng(seed)
    ky, kx = np.fft.fftfreq(NY)[:, None] / APIX, np.fft.rfftfreq(NX)[None, :] / APIX
    k2 = ky ** 2 + kx ** 2
    spec = np.fft.rfft2(rng.standard_normal((NY, NX))) * np.exp(-k2 * 40.0 ** 2)     # features of ~40 A
    s = np.fft.irfft2(spec, s=(NY, NX))
    s = 1 + 0.6 * s / s.std()
    S = np.fft.rfft2(np.clip(s, 0.1, None))
    gain = np.clip(1 + 0.1 * rng.standard_normal((NY, NX)), 0.6, 1.4).astype(np.float32)
    if flat:                                                  # (no gain reference: the counts as recorded)
        gain = np.ones_like(gain)
    frames = np.zeros((FRAMES, NY, NX), np.uint8)
    for i in range(FRAMES):
        d = (i - (FRAMES - 1) / 2) * DRIFT / APIX            # px (x, y)
        sh = np.fft.irfft2(S * np.exp(-2j * np.pi * (kx * APIX * d[0] + ky * APIX * d[1])), s=(NY, NX))
        lam = DOSE_PX * np.clip(sh, 0, None) / gain           # the detector's counts: gain-corrected = lam x gain
        frames[i] = np.minimum(rng.poisson(lam) * SCALE, 255)
    return frames, gain, s


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _lowpass(x, res_a):
    k2 = (np.fft.fftfreq(x.shape[0])[:, None] ** 2 + np.fft.rfftfreq(x.shape[1])[None, :] ** 2) / APIX ** 2
    return np.fft.irfft2(np.fft.rfft2(x) * np.exp(-k2 * res_a ** 2), s=x.shape)


@pytest.mark.parametrize("with_gain", [True, False])
def test_sparse_tilt_movie(with_gain):
    frames, gain, s = _movie(flat=not with_gain)
    assert np.median(frames.astype(np.int64).sum(0)) == 0          # sparse: the median summed pixel is 0
    mic = tilt_motion_correct(frames, gain if with_gain else None, APIX, DOSE_PX, patches=0, device="cpu")
    m = mic.sum.cpu().numpy()
    c_gain = _corr(m, gain)
    drift = np.diff(mic.shifts, axis=0).mean(0)                     # A per frame
    c_spec = _corr(_lowpass(m, 12.0), _lowpass(s, 12.0))            # the specimen in the aligned sum (low-passed)
    k, f = pp.frc(mic.halves[0], mic.halves[1], mic.apix)
    frc_lo = float(np.mean(f[(k > 1 / 100) & (k < 1 / 30)]))
    print(f"\n[test] gain {with_gain}: sum vs gain pattern r = {c_gain:.3f}; drift {drift} A/frame (true +-{DRIFT}); "
          f"sum vs specimen (low-passed) r = {c_spec:.3f}; even / odd FRC 100-30 A {frc_lo:.3f}")
    # (with the old +64 per frame before the gain: r 0.89, drift 0.2 A / frame, sum vs specimen 0.55)
    assert not with_gain or abs(c_gain) < 0.05, c_gain               # no fixed gain pattern in the sum
    assert np.allclose(np.abs(drift), np.abs(DRIFT), atol=0.5), drift   # the alignment follows the drift
    assert c_spec > 0.5, c_spec
    assert frc_lo > 0.2, frc_lo
