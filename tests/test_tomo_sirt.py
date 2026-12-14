# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""SIRT-like weighting of TomoReconstruct (Zeng 2012): one filtered back-projection with the window
|w| [1 - (1 - alpha / |w|)^k] equals k Landweber iterations x <- x + alpha_L A^T (p - A x) from zero, checked on a 2D
parallel-beam phantom with a discrete projector (rotate and sum, cubic interpolation) at SIRT's step (1 / the largest
eigenvalue of A^T A); the filter stays finite at every frequency, and the TomoReconstruct setting reaches filter_tilt."""
import math

import numpy as np
import pytest
import torch
from scipy import ndimage

from celeris import tomo_reconstruct as tr

N = 64
VIEWS = 90


def phantom(seed=0):
    """Random blobs inside the inscribed circle (no rotation clips them), plus fine noise."""
    g = np.random.default_rng(seed)
    y, x = np.mgrid[:N, :N] - N / 2 + 0.5
    img = np.zeros((N, N))
    for _ in range(25):
        cx, cy = g.uniform(-18, 18, 2)
        s = g.uniform(1.0, 4.0)
        img += g.uniform(-1, 1) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    img += 0.3 * g.normal(size=(N, N))
    return img * (np.hypot(x, y) < 0.42 * N)


ANGLES = np.arange(VIEWS) * 180.0 / VIEWS


def project(img):
    return np.stack([ndimage.rotate(img, a, reshape=False, order=3).sum(0) for a in ANGLES])


def backproject(p):
    out = np.zeros((N, N))
    for a, line in zip(ANGLES, p):
        out += ndimage.rotate(np.repeat(line[None], N, 0), -a, reshape=False, order=3)
    return out


def landweber(p, alpha_l, k):
    x = np.zeros((N, N))
    for _ in range(k):
        x = x + alpha_l * backproject(p - project(x))
    return x


def filtered_bp(p, alpha, k):
    """A^T (h * p) with h = sirt_like_filter(|nu|, alpha, k) along each projection line (nu in cycles / pixel), scaled
    by pi / N_views (A^T A's transfer is (N_views / pi) / |nu|)."""
    nu = torch.as_tensor(np.abs(np.fft.rfftfreq(N)))
    h = tr.sirt_like_filter(nu, alpha, k).numpy() * math.pi / VIEWS
    q = np.fft.irfft(np.fft.rfft(p, axis=1) * h[None], N, axis=1)
    return backproject(q)


def radial_transfer(x, f, lo, hi, bins=8):
    """|X / F| averaged in radial bins between lo and hi cycles / pixel (power-weighted)."""
    X, F = np.fft.fft2(x), np.fft.fft2(f)
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij"))
    edges = np.linspace(lo, hi, bins + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (k >= a) & (k < b)
        out.append(float(np.sum(np.real(X[m] * np.conj(F[m]))) / np.sum(np.abs(F[m]) ** 2)))
    return np.array(out)


def sigma_max(n_iter=25):
    """The largest eigenvalue of A^T A (power iteration)."""
    x = np.random.default_rng(1).normal(size=(N, N))
    s = 0.0
    for _ in range(n_iter):
        y = backproject(project(x))
        s = np.linalg.norm(y) / np.linalg.norm(x)
        x = y / np.linalg.norm(y)
    return s


def test_sirt_like_equals_landweber_iterations():
    img = phantom()
    p = project(img)
    # SIRT's step: alpha_l = 1 / sigma_max (A^T A normalised to a largest eigenvalue 1). A^T A of N_views views over
    # 180 deg has the transfer (N_views / pi) / |nu| (nu in cycles / pixel), so the window's alpha = alpha_l N_views / pi
    alpha_l = 1.0 / sigma_max()
    alpha = alpha_l * VIEWS / math.pi
    # = sirt_alpha's normalisation: cos 1 / (range pi x the ray length, ~ the image width) within 20 %
    assert abs(alpha / tr.sirt_alpha(N, 1.0, math.pi) - 1) < 0.2, alpha
    lo, hi = 0.02, 0.45                           # (the floor of a 64-pixel line is 1 / 64)
    k2 = np.hypot(*np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij"))
    band = (k2 >= lo) & (k2 <= hi)
    for k in (2, 5, 12):
        lw = landweber(p, alpha_l, k)
        fb = filtered_bp(p, alpha, k)
        t_lw = radial_transfer(lw, img, lo, hi, 12)
        t_fb = radial_transfer(fb, img, lo, hi, 12)
        assert np.all(np.abs(t_fb / t_lw - 1) < 0.04), (k, t_lw, t_fb)
        a = np.real(np.fft.ifft2(np.fft.fft2(lw) * band))
        b = np.real(np.fft.ifft2(np.fft.fft2(fb) * band))
        assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.995
        # the form printed in Zeng's Eq. 6-7, (1 - alpha |nu|)^k, is not the iterations' sum
        nu = torch.as_tensor(np.abs(np.fft.rfftfreq(N)))
        h = (nu * (1 - (1 - alpha * nu) ** k)).numpy() * math.pi / VIEWS
        alt = backproject(np.fft.irfft(np.fft.rfft(p, axis=1) * h[None], N, axis=1))
        assert np.any(np.abs(radial_transfer(alt, img, lo, hi, 12) / t_lw - 1) > 0.5)
    # many iterations: towards the ramp (plain filtered back-projection) above the floor
    nu = torch.linspace(4 * alpha, 0.5, 50, dtype=torch.float64)
    assert torch.allclose(tr.sirt_like_filter(nu, alpha, 4000), nu, rtol=1e-3)


def test_sirt_like_filter_finite_everywhere():
    nu = torch.cat([torch.zeros(1), torch.logspace(-6, 0, 200)]).double()
    for k in (1, 3, 10, 20, 100, 1000):
        for alpha in (1e-4, 1e-3, 0.05):
            h = tr.sirt_like_filter(nu, alpha, k)
            assert torch.isfinite(h).all()
            assert (h >= 0).all()
            # never above the ramp (floored at alpha) and rising with frequency
            assert (h <= nu.clamp_min(alpha) * (1 + 1e-9)).all()
            assert (torch.diff(h) >= -1e-12).all()
    # one iteration = an unfiltered back-projection (a constant alpha) above the floor
    nu = torch.linspace(0.01, 0.5, 30, dtype=torch.float64)
    assert torch.allclose(tr.sirt_like_filter(nu, 0.01, 1), torch.full_like(nu, 0.01))


def test_filter_tilt_sirt_like():
    """filter_tilt with weighting sirt_like: 1 at the ramp's floor as the ramp, k / (T |k_perp|) of the ramp far above
    it, nothing along the tilt axis changed beyond the ramp's own floor."""
    g = torch.Generator().manual_seed(0)
    img = torch.randn(128, 128, generator=g, dtype=torch.float32)
    T = 2000.0
    ramp, _ = tr.filter_tilt(img, 10.0, 10.0, 0.0, tr.TiltFilter(thickness_a=T))
    sirt, _ = tr.filter_tilt(img, 10.0, 10.0, 0.0, tr.TiltFilter(thickness_a=T, weighting="sirt_like",
                                                                    sirt_iterations=10))
    assert torch.isfinite(sirt).all()
    fr, fs = torch.fft.rfft2(ramp), torch.fft.rfft2(sirt)
    # z_rot 0: k_perp = kx; the window over the ramp is sirt_like_filter(kx) / kx at alpha = 1 / T
    kx = torch.fft.rfftfreq(128, 10.0)
    ratio = (fs.abs() / fr.abs().clamp_min(1e-12))[5, :]
    a = tr.sirt_alpha(T)
    want = tr.sirt_like_filter(kx.clamp_min(1 / T).double(), a, 10) / kx.clamp_min(1 / T).double()
    sel = (kx > 2 / T) & (kx < kx.max())             # (the Nyquist column of a real image is real: left out)
    assert torch.allclose(ratio[sel].double(), want[sel], rtol=1e-3), (ratio[sel][:5], want[sel][:5])
    # TomoReconstruct passes its settings on
    s = tr.TomoReconstructSettings(weighting="sirt_like", sirt_iterations=7)
    f = tr.tilt_filter_of(s)
    assert f.weighting == "sirt_like" and f.sirt_iterations == 7
    f0 = tr.tilt_filter_of(tr.TomoReconstructSettings())                 # the default: sirt_like, 30 iterations
    assert f0.weighting == "sirt_like" and f0.sirt_iterations == 30


def test_tilt_range_of_two_tilts():
    """Two tilts (a half tomogram of a four-tilt series split by tilt): the thin SVD of two beam directions has no
    null-space row, so the in-plane singular vector was taken for the great circle's normal (range 0.001 rad for two
    Y tilts at +-30 deg instead of N x step = 2 x 60 deg)."""
    import math
    from celeris.tomo_reconstruct import tilt_range

    def ry(deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    cos, rng = tilt_range(np.stack([ry(-30.0), ry(30.0)]))
    assert rng == pytest.approx(math.radians(120.0), abs=1e-6)
    _, rng4 = tilt_range(np.stack([ry(a) for a in (-45.0, -15.0, 15.0, 45.0)]))
    assert rng4 == pytest.approx(math.radians(120.0), abs=1e-6)


def test_dose_filter_keeps_a_unit_mean_at_high_exposure():
    """Weights relative over the tilts: at 4 A, exposures 350 / 353 / 356 e/A^2 underflowed exp(-N / 2 Ne) and the
    clamped mean left them at ~0.003 instead of averaging 1 (as the same exposures less the first one do)."""
    from celeris.tomo_reconstruct import dose_filter
    k = torch.tensor([0.25])
    w = dose_filter(k, np.array([350.0, 353.0, 356.0]))
    w0 = dose_filter(k, np.array([0.0, 3.0, 6.0]))
    assert float(w.mean(0)) == pytest.approx(1.0, rel=1e-5)
    assert torch.allclose(w, w0, rtol=1e-5)


def test_bin_image_finer_keeps_every_frequency_of_an_odd_axis():
    """Fourier up-sampling of an odd axis (5 -> 6 px) copied min(my, ny) // 2 rows from each end and lost the +2
    row: a sinusoid at that frequency came back with one of its two coefficients."""
    from celeris.tomo_reconstruct import bin_image
    y = np.arange(5)[:, None] * np.ones((1, 4))
    img = torch.as_tensor(np.cos(2 * np.pi * 2 * y / 5), dtype=torch.float32)
    ft, _ = bin_image(img, 1.0, 5.0 / 6.0)
    assert ft.shape[0] == 6
    p = ft.abs()[:, 0]
    assert float(p[2]) == pytest.approx(float(p[-2]), rel=1e-4) and float(p[2]) > 0.2
