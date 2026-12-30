# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MotionCtf's CTF fit against a null (preprocess.ctf_null, ctf_rings, pipeline.ctf_fit_failed) and the fit resolution
of near-focus micrographs (_fit_resolution's envelope check). Micrographs are made here, independently of the fit:
white noise + a smooth low-frequency background, with or without CTF-modulated signal. On the CPU in ~20 s."""
import math

import numpy as np
import pytest
import torch

from celeris import pipeline as pl, preprocess as pp
from celeris.engine import Optics

APIX, OPT, DF_RANGE = 1.06, Optics(300.0, 2.7, 0.07), (1000.0, 50000.0)


def micrograph(seed, n=1536, rings=False, defocus=0.0, astig=200.0, contrast=0.3, bfac=100.0, lowbg=0.5, apix=APIX,
               angle=0.0):
    g = np.random.default_rng(seed)
    ky = np.fft.fftfreq(n, apix)[:, None]
    kx = np.fft.rfftfreq(n, apix)[None, :]
    k2 = kx ** 2 + ky ** 2
    img = g.normal(size=(n, n))
    lf = np.fft.irfft2(np.fft.rfft2(g.normal(size=(n, n))) / np.sqrt(1 + k2 / 0.03 ** 2), s=(n, n))
    img = img + lowbg * lf / lf.std()
    if rings:
        lam = 12.2643247 / math.sqrt(300e3 * (1 + 0.978466e-6 * 300e3))
        th = np.arctan2(ky + 0 * kx, kx + 0 * ky)
        df = defocus + 0.5 * astig * np.cos(2 * (th - math.radians(angle)))
        chi = math.pi * lam * df * k2 - 0.5 * math.pi * 2.7e7 * lam ** 3 * k2 ** 2
        c = -np.sin(chi + math.atan(0.07 / math.sqrt(1 - 0.07 ** 2)))
        s = np.fft.irfft2(np.fft.rfft2(g.normal(size=(n, n))) * c * np.exp(-bfac * k2 / 4), s=(n, n))
        img = img + math.sqrt(contrast) * s / s.std()
    return torch.tensor(img, dtype=torch.float32)


def judge(mic):
    """MotionCtf's steps (pipeline._motion): the fit, the basic checks, the null when they pass, the checks again."""
    fit = pp.estimate_ctf(mic, APIX, OPT, df_range=DF_RANGE)
    why = pl.ctf_fit_failed(fit, 30.0, DF_RANGE)
    if not why:
        fit.null = pp.ctf_null(mic, APIX, OPT, fit, df_range=DF_RANGE)
        why = pl.ctf_fit_failed(fit, 30.0, DF_RANGE)
    return fit, why


def test_noise_only_micrograph_fails():
    # before ctf_null this one passed with defocus 11,667 A and a fit resolution of 10.8 A (20 of 100 simulated noise
    # micrographs on the GPU passed so)
    fit, why = judge(micrograph(0, lowbg=0.0))
    assert why, (fit.defocus_u, fit.fit_res_a, fit.null)


def test_near_focus_micrograph_keeps_its_rings():
    # 4,000 A, rings to Nyquist: the envelope check from its first shell read 16.5 A (Curate's 8 A would reject it)
    fit, why = judge(micrograph(1, rings=True, defocus=4000.0))
    d = 0.5 * (fit.defocus_u + fit.defocus_v)
    assert not why, why
    assert abs(d - 4000.0) < 40.0, d
    assert fit.fit_res_a < 4.0, fit.fit_res_a


def test_rings_beyond_the_phase_turnover():
    # 2,500 A at 0.6 A/px: the CTF phase turns over at 2.05 A and falls to -15 pi at Nyquist. _fit_resolution numbered
    # its ring windows by the phase itself, so the rings beyond the turnover came first (ring.min() < 0) and the fit
    # failed "no Thon ring window holds" with rings to Nyquist (3 of 3 seeds; one also took a wrong defocus, 1,920 A)
    mic = micrograph(2, rings=True, defocus=2500.0, bfac=20.0, apix=0.6)
    fit = pp.estimate_ctf(mic, 0.6, OPT, df_range=DF_RANGE)
    assert pl.ctf_fit_failed(fit, 30.0, DF_RANGE) == ""
    assert abs(0.5 * (fit.defocus_u + fit.defocus_v) - 2500.0) < 40.0
    assert fit.fit_res_a < 1.6, fit.fit_res_a                # rings to Nyquist (1.2 A), B 20 A^2
    assert fit.profile["lead"] >= 6, fit.profile["lead"]


def test_large_astigmatism_is_refined():
    # 40,000 A with 7,000 A astigmatism at 37 deg: the first astigmatism stage (grid 0 - 0.32 x the mean in 0.04 steps)
    # finds it; the second stage's grid ran from 0 to 0.08 x the mean, all worse, so it was skipped and U / V came out
    # 117 / 335 A off (the local refinement reaches 240 A)
    fit = pp.estimate_ctf(micrograph(2, rings=True, defocus=40000.0, astig=7000.0, angle=37.0, bfac=60.0), APIX, OPT,
                          df_range=DF_RANGE)
    assert abs(fit.defocus_u - 43500.0) < 60.0 and abs(fit.defocus_v - 36500.0) < 60.0, (fit.defocus_u, fit.defocus_v)
    assert abs((fit.angle - 37.0 + 90.0) % 180.0 - 90.0) < 1.5, fit.angle


def test_ring_count():
    lam = OPT.wavelength
    chi = lambda d, k: lam * d * k * k - 0.5 * OPT.cs_mm * 1e7 * lam ** 3 * k ** 4     # / pi: one ring per unit
    for d in (1500.0, 15000.0):
        assert abs(pp.ctf_rings(d, OPT, 30.0, 4.2) - (chi(d, 1 / 4.2) - chi(d, 1 / 30.0))) < 1e-6
    assert pp.ctf_rings(1500.0, OPT, 30.0, 4.2) < pl.MIN_RINGS < pp.ctf_rings(5000.0, OPT, 30.0, 4.2)


def test_too_few_rings_is_a_warning_not_a_failure():
    # a fit with < 2 Thon rings in the band (close to focus) stays usable - marked, not failed
    fit = pp.CTFFit(1400.0, 1300.0, 0.0, 6.0, 0.5, {}, rings=pp.ctf_rings(1350.0, OPT, 30.0, 4.2))
    assert fit.rings < pl.MIN_RINGS
    assert pl.ctf_fit_failed(fit, 30.0, DF_RANGE) == ""
    assert "Thon rings" in pl.ctf_warning(fit)
    fit.rings = pp.ctf_rings(5000.0, OPT, 30.0, 4.2)
    assert pl.ctf_warning(fit) == ""
    fit.failed = "no Thon rings agree with the fit"          # a failed fit says that, not the warning
    fit.rings = 1.0
    assert pl.ctf_warning(fit) == ""


def test_curate_rejects_too_few_rings(tmp_path):
    from celeris.curate import CurateSettings, judge as cjudge, limits, micrograph_table
    from celeris.project import Project
    p = Project(str(tmp_path / "p"))
    movies = []
    for k in range(3):
        f = tmp_path / "mov" / f"m{k}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 64)
        movies.append(str(f))
    mc = p.new_job("MotionCtf", {}, [p.import_movies(movies)], "mc")
    rings = [1.2, 6.0, None]                                 # None: a micrograph from before the count
    for k, mid in enumerate(p.movies()["id"]):
        p.add_micrograph(mc, int(mid), str(tmp_path / f"m{k}.mrc"), 1.0, (64, 64), pp.CTFFit(15000, 15000, 0.0, 4.0, 1.0, {}),
                         meta={} if rings[k] is None else dict(ctf_rings=rings[k]))
    df = micrograph_table(p, mc)
    assert limits(CurateSettings(), df)["ctf_rings"] == [None, None]                   # opt-in
    ok, why = cjudge(df, limits(CurateSettings(min_ctf_rings=2), df))
    assert list(ok) == [False, True, True] and why[0] == "ctf_rings"


def test_singular_candidate_scores_zero_not_nan(monkeypatch):
    """_fit_score solves each candidate's normal equations without a check: a candidate whose CTF^2 is 0 over the band
    makes them singular. With the default envelope rule (CTF_ENVELOPE "mean") its score already reads 0 (the envelope
    test is False for NaN); with "free" it was NaN, and _search_ctf's `score <= best` is False for NaN, so such a
    candidate replaced the best fit. A non-finite score is 0 under every rule; the others are unchanged."""
    import torch
    from celeris import preprocess as pp
    k = torch.linspace(0.05, 0.25, 400, dtype=torch.float64)
    B = pp._basis((k - k.min()) / (k.max() - k.min()), 3).float()
    y = (1 + 0.5 * torch.sin(300 * k * k) ** 2).float()
    c2 = torch.stack([torch.sin(300 * k * k) ** 2, torch.zeros_like(k)]).float()
    for rule in ("mean", "free"):
        monkeypatch.setattr(pp, "CTF_ENVELOPE", rule)
        sc = pp._fit_score(y, c2, B)
        assert torch.isfinite(sc).all() and float(sc[1]) == 0.0 and float(sc[0]) > 0.99, (rule, sc)


def test_rings_count_the_phase_beyond_its_turnover():
    """Close to focus at a small pixel the CTF phase turns over inside the band (300 kV, 2.7 mm, 2,500 A: at 2.05 A).
    ctf_rings took the signed difference of the band's end phases: 30 - 1.2 A read -15.5 rings (a fit with 11
    significant windows warned and Curate's min_ctf_rings rejected it). It counts the CTF zeros: the total variation
    of chi / pi across the band. ctf_null's half-fit test keeps the signed phase difference (ctf_phase_span)."""
    lam, cs = OPT.wavelength, OPT.cs_mm * 1e7
    k = np.linspace(1 / 30.0, 1 / 1.2, 200001)
    chi = lam * 2500.0 * k * k - 0.5 * cs * lam ** 3 * k ** 4
    tv = float(np.abs(np.diff(chi)).sum())
    assert abs(pp.ctf_rings(2500.0, OPT, 30.0, 1.2) - tv) < 1e-3 and tv > 5
    assert pp.ctf_rings(2500.0, OPT, 30.0, 4.2) == pytest.approx(chi[k <= 1 / 4.2][-1] - chi[0], abs=1e-3)
    past = (k >= 1 / 2.0)                                   # a band wholly past the turnover (2.05 A) read -21 rings
    assert pp.ctf_rings(2500.0, OPT, 2.0, 1.2) == pytest.approx(float(np.abs(np.diff(chi[past])).sum()), abs=1e-2)
    d = (pp.ctf_phase_span(2600.0, OPT, 30.0, 1.2) - pp.ctf_phase_span(2500.0, OPT, 30.0, 1.2))
    assert d == pytest.approx(lam * 100.0 * (1 / 1.2 ** 2 - 1 / 30.0 ** 2), rel=1e-6)


def test_null_halves_must_agree_in_astigmatism(monkeypatch):
    """ctf_null compared only the halves' mean defocus: half fits (20,000, 10,000 A, 0 deg) and (20,000, 10,000 A,
    90 deg) were 0 rings apart and passed, though along x their CTFs differ by ~11 rings at 4.2 A (300 kV). The halves
    are compared along every direction; equal fits (and astigmatism angles 180 deg apart) stay 0 rings apart."""
    mic = micrograph(3, n=1536)
    fit = pp.CTFFit(20000.0, 10000.0, 0.0, 6.0, 1.0, {"lead": 0})
    halves = iter([(20000.0, 10000.0, 0.0), (20000.0, 10000.0, 90.0)])

    def search(ps, *a, **k):
        du, dv, an = next(halves)
        return 1.0, du, dv, an, torch.zeros(ps.shape, dtype=torch.bool), None     # (no phase shift)
    monkeypatch.setattr(pp, "_search_ctf", search)
    monkeypatch.setattr(pp, "_fit_resolution", lambda *a, **k: (30.0, {"lead": 0}))
    r = pp.ctf_null(mic, APIX, OPT, fit, df_range=DF_RANGE)
    assert not r["passed"] and r["rings_apart"] > 10, r
    halves = iter([(20000.0, 10000.0, 10.0), (20000.0, 10000.0, 190.0)])
    r = pp.ctf_null(mic, APIX, OPT, fit, df_range=DF_RANGE)
    assert r["passed"] and r["rings_apart"] < 1e-6, r


def test_micrograph_smaller_than_the_tile():
    """A heavily binned movie (a K2 at bin 8: 464 x 480 px; a 2k camera at bin 5) is smaller than the 512 px spectrum
    tile: power_spectrum's unfold raised and the MotionCtf job failed. The fit runs on the largest tile that fits, the
    null test (512 px tiles) is not measured, and an image under the smallest tile is refused with a ValueError (the
    movie skipped, said why)."""
    a = 4.24                                                    # 0.53 A super-resolution pixel at bin 8
    mic = micrograph(3, n=480, rings=True, defocus=25000.0, astig=600.0, bfac=200.0, apix=a, contrast=1.0)
    fit = pp.estimate_ctf(mic, a, OPT, res_hi=10.0, df_range=DF_RANGE)
    assert abs(0.5 * (fit.defocus_u + fit.defocus_v) - 25000.0) < 500.0, (fit.defocus_u, fit.defocus_v)
    assert pp.ctf_null(mic, a, OPT, fit, res_hi=10.0, df_range=DF_RANGE) is None
    with pytest.raises(ValueError, match="smaller than"):
        pp.estimate_ctf(micrograph(4, n=100), a, OPT, res_hi=10.0, df_range=DF_RANGE)


def test_small_tile_and_empty_band_are_refused():
    """Below 256 px a single tile's fit was trusted wrongly (128 px at 4.24 A/px, contrast 0.1: 14,115 A for 25,000 A,
    no failure verdict; the measured limit: preprocess.CTF_TILE_MIN). And a pixel whose Nyquist lies beyond the fit
    band's low end (16 A/px: 32 A, band from 30 A) left the band empty: RuntimeError, the whole MotionCtf job failed.
    Both are ValueErrors now - the movie is skipped with the reason."""
    a = 4.24
    with pytest.raises(ValueError, match="smaller than the 256 px"):
        pp.estimate_ctf(micrograph(5, n=200, rings=True, defocus=25000.0, apix=a, contrast=0.1), a, OPT,
                        df_range=DF_RANGE)
    with pytest.raises(ValueError, match="spectrum shells"):
        pp.estimate_ctf(micrograph(6, n=256, rings=True, defocus=25000.0, apix=16.0), 16.0, OPT, df_range=DF_RANGE)
    with pytest.raises(ValueError, match="spectrum shells"):
        pp.estimate_ctf(micrograph(6, n=512, rings=True, defocus=25000.0, apix=16.0), 16.0, OPT, df_range=DF_RANGE)
    with pytest.raises(ValueError, match="at least 256 px"):              # (an explicit smaller tile too)
        pp.estimate_ctf(micrograph(7, n=128, rings=True, defocus=25000.0, apix=a, contrast=0.1), a, OPT,
                        df_range=DF_RANGE, tile=128)
