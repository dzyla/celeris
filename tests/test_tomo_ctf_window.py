# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoMotionCtf's per-tilt CTF window around the mdoc's TargetDefocus (tomo_preprocess._df_range, fit_tilt): the
window holds its own nominal (it was cut at df_max_a 6 um, so a TargetDefocus of 7 um gave 5.5 - 6 um), and a fit
the window cannot hold (true defocus outside it: EMPIAR-13735 TIL series at ~9 um with a 7 um target) is fitted again
over the whole range. Tilt images made here: white noise + background + CTF-modulated signal at a known defocus."""
import math

import numpy as np
import torch

from celeris import tomo_preprocess as tpp
from celeris.engine import Optics

APIX, OPT = 2.4, Optics(300.0, 2.7, 0.07)


def tilt_image(df, seed=0, n=1024, contrast=0.5, bfac=150.0):
    g = np.random.default_rng(seed)
    ky = np.fft.fftfreq(n, APIX)[:, None]
    kx = np.fft.rfftfreq(n, APIX)[None, :]
    k2 = kx ** 2 + ky ** 2
    img = g.normal(size=(n, n))
    lam = 12.2643247 / math.sqrt(300e3 * (1 + 0.978466e-6 * 300e3))
    chi = math.pi * lam * df * k2 - 0.5 * math.pi * 2.7e7 * lam ** 3 * k2 ** 2
    c = -np.sin(chi + math.atan(0.07 / math.sqrt(1 - 0.07 ** 2)))
    s = np.fft.irfft2(np.fft.rfft2(g.normal(size=(n, n))) * c * np.exp(-bfac * k2 / 4), s=(n, n))
    return torch.tensor(img + math.sqrt(contrast) * s / s.std(), dtype=torch.float32)


def _df(f):
    return 0.5 * (f["defocus_u"] + f["defocus_v"])


def test_window_holds_its_nominal():
    s = tpp.TomoMotionCtfSettings()
    lo, hi = tpp._df_range(s, -7.0)
    assert lo <= 70000 <= hi and hi == 70000 + s.df_search_a
    assert tpp._df_range(s, -3.0) == (30000 - s.df_search_a, 30000 + s.df_search_a)
    assert tpp._df_range(s, float("nan")) == (s.df_min_a, s.df_max_a)
    assert tpp._wide_range(s, (s.df_min_a, s.df_max_a)) is None


def test_true_defocus_outside_the_window_is_found():
    s = tpp.TomoMotionCtfSettings(measure_gradient=False)
    img = tilt_image(92000.0)
    f = tpp.fit_tilt(img, APIX, OPT, 0.0, -95.0, s, tpp._df_range(s, -7.0))
    assert abs(_df(f) - 92000.0) < 1500, f
    f0 = tpp.fit_tilt(img, APIX, OPT, 0.0, -95.0, s, tpp._df_range(s, -7.0), retry_wide=False)
    assert abs(_df(f0) - 92000.0) > 3000, f0                     # (the window alone cannot reach it)


def test_true_defocus_inside_the_window_is_kept():
    s = tpp.TomoMotionCtfSettings(measure_gradient=False)
    img = tilt_image(68000.0, seed=1)
    rng = tpp._df_range(s, -7.0)
    f = tpp.fit_tilt(img, APIX, OPT, 0.0, -95.0, s, rng)
    f0 = tpp.fit_tilt(img, APIX, OPT, 0.0, -95.0, s, rng, retry_wide=False)
    assert abs(_df(f) - 68000.0) < 1500 and _df(f) == _df(f0), (f, f0)
