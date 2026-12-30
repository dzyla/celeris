# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tomo_ctf.fit_series: the defocus of every tilt of a synthetic tilted series (defocus changing across each image as
the tilt geometry says), the shared astigmatism and the gradient's sign."""
import math

import numpy as np
import pytest
import torch

from celeris import tomo_ctf
from celeris.engine import Optics, ctf_2d


def _tilt_image(n, apix, df, slope, astig, ang, optics, gen, band=32):
    """White noise through the CTF at the defocus of each band of rows (axis 90 deg: the defocus changes along y),
    plus white noise."""
    fy = torch.fft.fftfreq(n, d=1.0 / n)
    fx = torch.arange(n // 2 + 1, dtype=torch.float32)
    img = torch.zeros(n, n)
    noise = torch.fft.rfft2(torch.randn(n, n, generator=gen))      # one specimen: only the CTF changes across it
    for b0 in range(0, n, band):
        y = (b0 + band / 2 - n // 2) * apix
        d = df + slope * y
        p = torch.tensor([[d + astig / 2, d - astig / 2, ang, 0.0, 0.0, 1.0]])
        c = ctf_2d(p, optics, fy, fx, n * apix, bfactor=False)[0] * torch.exp(-80 * ((fy[:, None] / (n * apix)) ** 2
                                                                                 + (fx[None] / (n * apix)) ** 2) / 4)
        x = torch.fft.irfft2(noise * c, s=(n, n))
        img[b0:b0 + band] = x[b0:b0 + band]
    return img + 0.7 * torch.randn(n, n, generator=gen)


def test_fit_series_recovers_tilted_defocus():
    gen = torch.Generator().manual_seed(0)
    optics = Optics(300.0, 2.7, 0.07)
    n, apix, hand = 1024, 2.0, -1
    tilts = np.array([0.0, 20.0, -20.0, 40.0, -40.0])
    truth = np.array([30000.0, 30400.0, 29700.0, 30800.0, 29500.0])
    astig, ang = 800.0, 30.0
    imgs = [_tilt_image(n, apix, d, -hand * math.tan(math.radians(t)), astig, ang, optics, gen)
            for d, t in zip(truth, tilts)]
    r = tomo_ctf.fit_series(imgs, apix, optics, tilts, 90.0, hand=hand, df_range=(15000.0, 50000.0), tile=256,
                            res_lo=40.0, res_hi=8.0, thick_max=0.0, delta_range=2.0)
    est = np.array([0.5 * (t["defocus_u"] + t["defocus_v"]) for t in r["tilts"]])
    assert np.abs(est - truth).max() < 250, (est, truth)
    assert r["hand_sign"] == 1.0
    assert abs(r["astig_a"] - astig) < 300
    d = (r["astig_angle"] - ang + 90) % 180 - 90
    assert abs(d) < 15


def test_tomo_motion_ctf_series_method(tmp_path):
    """TomoMotionCtf ctf_method series: _series_ctf writes every tilt's fit into the tilt table and the series'
    shared terms into its record."""
    import mrcfile
    from types import SimpleNamespace
    from celeris import tomo_preprocess as tp
    gen = torch.Generator().manual_seed(1)
    optics = Optics(300.0, 2.7, 0.07)
    tilts = np.array([0.0, 30.0, -30.0])
    truth = np.array([25000.0, 25300.0, 24800.0])
    mics = []
    for k, (d, t) in enumerate(zip(truth, tilts)):
        p = str(tmp_path / f"t{k}.mrc")
        img = _tilt_image(1024, 2.0, d, math.tan(math.radians(t)), 0.0, 0.0, optics, gen)
        mrcfile.new(p, img.numpy().astype(np.float32), overwrite=True).close()
        mics.append(p)
    n = len(tilts)
    cols = {k: np.full(n, np.nan) for k in ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res_a", "ctf_score",
                                            "ctf_from_series", "ctf_failed")}
    src = SimpleNamespace(tilts=dict(defocus_nominal_um=np.full(n, -2.5)))
    ser = dict(name="TS", axis_deg=90.0, hand=-1)
    s = tp.TomoMotionCtfSettings(ctf_method="series", res_lo_a=40.0, res_hi_a=8.0)
    job = SimpleNamespace(name="job")
    proj = SimpleNamespace(abs=lambda p: p)
    todo = [(k, k, float(t), 90.0) for k, t in enumerate(tilts)]
    tp._series_ctf(proj, job, src, ser, todo, mics, cols, s, 2.0, optics, torch.device("cpu"), lambda m: None)
    est = 0.5 * (cols["defocus_u"] + cols["defocus_v"])
    assert np.abs(est - truth).max() < 300, est
    assert set(ser["ctf_series"]) >= {"astig_a", "delta_deg", "thickness_a", "hand_sign"}
    assert (cols["ctf_from_series"] == 0).all() and (cols["ctf_failed"] == 0).all()


def test_ctf_fit_of_tilt_images_smaller_than_the_tile():
    """Tilt images with a side under 512 pixels (a 4092-pixel detector binned 8: 511): the whole-image fit's 512-pixel
    power-spectrum tile raised in unfold and failed the job; the tile is now the largest even size the image holds."""
    import torch
    from celeris import tomo_ctf
    from celeris import tomo_preprocess as tp
    from celeris.engine import Optics
    assert tp.ctf_tile((511, 720)) == 510 and tp.ctf_tile((4092, 5760)) == 512 and tp.ctf_tile((300, 301)) == 300
    img = torch.randn((511, 720), generator=torch.Generator().manual_seed(0))
    fit = tp.tilt_ctf(img, 8.0, Optics(300.0, 2.7, 0.1), 0.0, 85.0, tp.TomoMotionCtfSettings())
    assert fit.defocus_u > 0
    ps, d = tomo_ctf._tile_spectra(img, 8.0, tp.ctf_tile(img.shape), 85.0)
    assert ps.shape[1:] == (510, 256) and len(d) == len(ps)


def test_ctf_fit_small_images_mixed_sizes_minimum_and_strip_extent():
    """Small tilt images: (1) a series of mixed sizes takes each image's own tile (the first image's 510 raised in
    unfold on a 500-pixel one); (2) an image under CTF_TILE_MIN a side is refused naming its size and tilt (an 8 x 8
    image left 3 Fourier pixels in the band; a 1-pixel side gave a tile larger than the image); (3) the strip of an
    image smaller than the tile is the image's own extent, not 512 pixels of reflections, and a strip holding under
    half the whole image's tile gives way to the whole image."""
    import pytest
    from celeris import tomo_preprocess as tp
    gen = torch.Generator().manual_seed(1)
    o = Optics(300.0, 2.7, 0.1)
    s = tp.TomoMotionCtfSettings()
    # (1)
    a, b = torch.randn((511, 720), generator=gen), torch.randn((500, 720), generator=gen)
    assert tomo_ctf._Tilt(b, 8.0, o, tp.ctf_tile(b.shape), 85.0, 0.0, 300.0, 50.0, 17.0, 4).box_a == 500 * 8.0
    r = tomo_ctf.fit_series([a[:200, :260], b[:190, :260], a[:200, :260]], 8.0, o, [-10.0, 0.0, 10.0], 85.0)
    assert len(r["tilts"]) == 3
    # (2)
    for shape in ((8, 8), (1, 400), (62, 400)):
        with pytest.raises(ValueError, match=r"too small for a CTF fit"):
            tp.ctf_tile(shape)
    with pytest.raises(ValueError, match=r"300 x 40 pixels \(tilt \+60 deg\)"):
        tp.tilt_ctf(torch.randn((40, 300), generator=gen), 8.0, o, 60.0, 85.0, s)
    with pytest.raises(ValueError, match=r"tilt -10 deg"):
        tomo_ctf.fit_series([torch.randn((40, 300), generator=gen)] * 3, 8.0, o, [-10.0, 0.0, 10.0], 85.0)
    # (3)
    small = torch.randn((128, 128), generator=gen)
    st = tp.strip(small, 8.0, 85.0, 300.0 / math.tan(math.radians(60.0)))
    assert max(st.shape) <= 128
    big = torch.randn((1100, 1100), generator=gen)
    assert tuple(tp.strip(big, 8.0, 85.0, 173.0).shape) == (588, 512)       # (images of the tile's size and up: as before)
    # the strip / whole-image fit goes through preprocess.estimate_ctf: its measured minimum tile (256 px), refused
    # by name and tilt (the series fit above keeps its own 64 px minimum)
    with pytest.raises(ValueError, match=r"128 x 128 pixels \(tilt \+60 deg\): too small for a CTF fit \(a side of at least 256"):
        tp.tilt_ctf(small, 8.0, o, 60.0, 85.0, s)
    fit = tp.tilt_ctf(torch.randn((256, 300), generator=gen), 8.0, o, 60.0, 85.0, s)
    assert fit.defocus_u > 0


# ------------------------------------------------------------------ a pixel too coarse for a CTF zero
def _first_zero_numeric(df, optics):
    """The first sign change of sin(chi) on a fine frequency grid (A)."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    s = np.linspace(1e-5, 0.6, 600001)
    chi = math.pi * lam * df * s ** 2 - 0.5 * math.pi * cs * lam ** 3 * s ** 4 \
        + math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2))
    c = np.sin(chi)
    k = np.flatnonzero(c[1:] * c[:-1] < 0)[0]
    return 1.0 / s[k]


def test_ctf_first_zero_and_the_band_that_cannot_hold_one():
    """preprocess.ctf_first_zero_a against the CTF's first sign change (also close to focus, where the Cs term turns
    the phase over before pi), ctf_zeros, and ctf_unmeasurable: a 3.4 um defocus has its first zero at 26 A - inside
    the band at 8.6 A/px, outside it at 17.2 A/px (Nyquist 34.4 A). The reason names what limits - the pixel, the
    band's cutoff, its low end or an empty band - and a finer binning is advised only where the pixel does."""
    from celeris import preprocess as pp
    for kv, cs, q0 in ((300.0, 2.7, 0.07), (200.0, 2.0, 0.1), (300.0, 0.0, 0.07)):
        o = Optics(kv, cs, q0)
        for df in (800.0, 1000.0, 3000.0, 15000.0, 34000.0, 60000.0):
            z = pp.ctf_first_zero_a(df, o)
            assert abs(z - _first_zero_numeric(df, o)) < 0.01 * z, (kv, cs, df, z)
            assert pp.ctf_zeros(df, o, math.inf, 0.98 * z) >= 1 and pp.ctf_zeros(df, o, math.inf, 1.02 * z) == 0
    o = Optics(300.0, 2.7, 0.07)
    band = (50.0, 6.0)
    assert 26.0 < pp.ctf_first_zero_a(34000.0, o) < 26.4
    assert pp.ctf_unmeasurable(8.6, o, band, (5000.0, 60000.0), 34000.0) == ""
    why = pp.ctf_unmeasurable(17.2, o, band, (5000.0, 60000.0), 34000.0)       # this defocus: no zero below Nyquist
    assert why.startswith("the pixel is too coarse to measure defocus: no CTF zero below Nyquist (34.4 A") and \
        "3.40 um" in why and "finer binning" in pp.ctf_unmeasurable_fix(why)
    assert pp.ctf_unmeasurable(17.2, o, band, (5000.0, 60000.0)) == ""          # (6 um: a zero at 34.8 A)
    why = pp.ctf_unmeasurable(17.2, o, band, (5000.0, 45000.0))                 # no defocus of the range has one
    assert why.startswith("the pixel is too coarse to measure defocus: no CTF zero below Nyquist") and \
        "for defocus up to 4.50 um (300 kV)" in why
    # the highest defocus inside the image counts (a tilted image's gradient, astigmatism)
    assert pp.ctf_unmeasurable(8.6, o, band, (5000.0, 60000.0), 14000.0) != ""
    assert pp.ctf_unmeasurable(8.6, o, band, (5000.0, 60000.0), 14000.0, spread_a=2000.0) == ""
    assert pp.ctf_unmeasurable(17.2, o, band, (5000.0, 45000.0), spread_a=20000.0) == ""
    # the band the fit reads, not the first zero alone: 7 um has its first zero at 37.5 A and none in 30 - 28 A
    why = pp.ctf_unmeasurable(5.0, o, (30.0, 28.0), (5000.0, 70000.0), 70000.0)
    assert why.startswith("the fit band's high-resolution cutoff leaves no CTF zero") and \
        pp.ctf_unmeasurable_fix(why) == "extend the fit band to a higher resolution"
    why = pp.ctf_unmeasurable(17.2, o, (36.0, 6.0), (5000.0, 120000.0), 100000.0)     # (10 um: zeros at 44.9 A and
    assert why.startswith("the fit band's low-resolution end leaves no CTF zero") and \
        "lower resolution" in pp.ctf_unmeasurable_fix(why)                            # 31.7 A, none in 36 - 34.4)
    why = pp.ctf_unmeasurable(17.2, o, (30.0, 6.0), (5000.0, 60000.0))          # res_lo finer than Nyquist
    assert why.startswith("the CTF fit band is empty") and "(Nyquist" in why and \
        "finer binning" in pp.ctf_unmeasurable_fix(why)
    why = pp.ctf_unmeasurable(17.2, o, band, (5000.0, 100000.0), 70000.0, end=51.1)   # (a fit that cut it further)
    assert why.startswith("the CTF fit band is empty") and "finer binning" not in pp.ctf_unmeasurable_fix(why)
    assert pp.ctf_unmeasurable(1.0, o, (30.0, 4.2), (1000.0, 50000.0)) == ""    # (single-particle defaults)
    first = pp.ctf_measurable_from_a(17.2, o, band, (5000.0, 100000.0))
    assert 57000 < first < 60500 and pp.ctf_measurable_from_a(17.2, o, band, (5000.0, 45000.0)) is None
    assert pp.ctf_measurable_from_a(17.2, o, band, (0.0, 45000.0)) is None      # (no division by a zero defocus)
    with pytest.raises(ValueError, match="df_min_a"):
        pp.check_ctf_search((0.0, 60000.0), 50.0, 6.0, names=("df_min_a", "df_max_a", "res_lo_a"))


def test_tilt_fit_without_a_ctf_zero_below_nyquist_is_marked_not_returned():
    """A tilt image of 3.4 um defocus at 17.2 A/px (its first CTF zero, 26 A, is beyond Nyquist): fit_tilt returned a
    defocus set by noise (a real series binned 8x: 2.8 - 5.4 um for 3.4 um, unflagged). Now the tilt has no CTF
    values (NaN) and ctf_failed 1; the same specimen at 8.6 A/px is fitted and not marked. The series fit alike."""
    import mrcfile
    from types import SimpleNamespace
    from celeris import tomo_preprocess as tp
    from celeris import tomo_reconstruct as tr
    optics = Optics(300.0, 2.7, 0.07)
    s = tp.TomoMotionCtfSettings(measure_gradient=False)
    logs = []
    coarse = _tilt_image(512, 17.2, 34000.0, 0.0, 0.0, 0.0, optics, torch.Generator().manual_seed(3))
    f = tp.fit_tilt(coarse, 17.2, optics, 0.0, 90.0, s, None, logs.append)
    assert f["ctf_failed"] == tp.FAILED_PIXEL and all(math.isnan(f[k]) for k in ("defocus_u", "defocus_v",
                                                                                 "defocus_angle", "ctf_fit_res_a"))
    assert any("no defocus measured: the pixel is too coarse to measure defocus" in m and "finer binning" in m
               for m in logs), logs
    fine = _tilt_image(512, 8.6, 34000.0, 0.0, 0.0, 0.0, optics, torch.Generator().manual_seed(3))
    g = tp.fit_tilt(fine, 8.6, optics, 0.0, 90.0, s, None, logs.append)
    assert g["ctf_failed"] == 0.0 and abs(0.5 * (g["defocus_u"] + g["defocus_v"]) - 34000.0) < 2500, g
    # the series fit (ctf_method series) on the coarse images: the same mark in the tilt table
    import tempfile
    tilts = np.array([0.0, 20.0, -20.0])
    with tempfile.TemporaryDirectory() as d:
        mics = []
        for k, t in enumerate(tilts):
            p = f"{d}/t{k}.mrc"
            img = _tilt_image(512, 17.2, 34000.0, 0.0, 0.0, 0.0, optics, torch.Generator().manual_seed(10 + k))
            mrcfile.new(p, img.numpy().astype(np.float32), overwrite=True).close()
            mics.append(p)
        n = len(tilts)
        cols = {k: np.full(n, 1.0) for k in tp.FAILED_NAN + ("ctf_from_series", "ctf_failed")}
        src = SimpleNamespace(tilts=dict(defocus_nominal_um=np.full(n, -3.4)))
        ser = dict(name="TS", axis_deg=90.0, hand=-1)
        tp._series_ctf(SimpleNamespace(abs=lambda p: p), SimpleNamespace(name="job"), src, ser,
                       [(k, k, float(t), 90.0) for k, t in enumerate(tilts)], mics, cols,
                       tp.TomoMotionCtfSettings(ctf_method="series"), 17.2, optics, torch.device("cpu"), logs.append)
    assert (cols["ctf_failed"] > 0).all() and np.isnan(cols["defocus_u"]).all() \
        and np.isnan(cols["slope_x"]).all()
    # downstream is told: the refusals of tilts without CTF values name the failed fit
    ts = SimpleNamespace(column=lambda name, default=np.nan: cols.get(name, np.full(n, default)))
    bad = tr.tilts_without_ctf(ts, np.arange(n))
    assert bad.all() and "fit measured no defocus" in tr.no_ctf_why(ts, np.arange(n), bad)
    assert tr.no_ctf_why(SimpleNamespace(column=lambda name, default=np.nan: np.full(n, default)),
                         np.arange(n), bad) == ""


def test_a_fit_with_one_visible_ctf_zero_is_kept_and_one_the_image_does_not_show_is_not(monkeypatch):
    """17.2 A/px, 7 um: the CTF's first zero (37.5 A) is the only one below Nyquist. The fit-resolution estimate needs
    two ring periods and reports the band's low end (50 A) for such a fit, right or wrong, so it cannot decide; the
    image's own spectrum does (zero_seen). The 7 um image's fit is kept (not marked); a 3.4 um image whose fit landed
    at a defocus with a zero in the band, and pure noise, are marked - their spectra show no such zero.
    With one zero in the band the search's score has no ring window to go by (lead 0) and its maxima over 0.5 - 10 um
    lie within ~2e-5 of each other: which one wins is decided by the float32 rounding of the synthetic image (it
    differs at 2.5e-7 between Intel and AMD processors). Over 0.5 - 10 um the 7 um image's search landed at 7.40 um on the
    AMD ones and at 0.65 um (no zero in the band: refused, NaN) on the Intel ones, each the same in every run. So the
    7 um image is fitted in its nominal window alone (mdoc TargetDefocus 7 um: 5.5 - 8.5 um, its zero inside the band
    from 5.9 um; 7.41 um on both kinds, no wide retry), and the 3.4 um image's marking is checked on a fixed fit at
    the 7.66 um the wide search gave it on the AMD processors, not on the search's choice."""
    from celeris import preprocess as pp
    from celeris import tomo_preprocess as tp
    optics = Optics(300.0, 2.7, 0.07)
    s = tp.TomoMotionCtfSettings(measure_gradient=False)
    rng = (5000.0, 100000.0)
    img = _tilt_image(512, 17.2, 70000.0, 0.0, 0.0, 0.0, optics, torch.Generator().manual_seed(0))
    f = tp.fit_tilt(img, 17.2, optics, 0.0, 90.0, s, tp._df_range(s, -7.0), retry_wide=False)
    d = 0.5 * (f["defocus_u"] + f["defocus_v"])
    assert f["ctf_failed"] == 0.0 and abs(d - 70000.0) < 0.12 * 70000.0, f      # (one ring: 7.41 um for 7)
    assert f["ctf_fit_res_a"] >= 49.0 and pp.ctf_zeros(d, optics, 50.0, 34.4) == 1
    assert tp.zero_seen(img, 17.2, optics, d, (50.0, 34.4)) > 0.6
    wrong = _tilt_image(512, 17.2, 34000.0, 0.0, 0.0, 0.0, optics, torch.Generator().manual_seed(2))
    g = tp.fit_tilt(wrong, 17.2, optics, 0.0, 90.0, s, rng)
    assert g["ctf_failed"] > 0 and math.isnan(g["defocus_u"]), g                 # (whichever maximum the search took)
    aliased = pp.CTFFit(76600.0, 76500.0, 0.0, 50.0, 0.1, {"lead": 0}, rings=1.0)
    assert pp.ctf_zeros(76550.0, optics, 50.0, 34.4) == 1
    logs = []
    with monkeypatch.context() as mp:
        mp.setattr(tp, "tilt_ctf", lambda *a, **k: aliased)
        g = tp.fit_tilt(wrong, 17.2, optics, 0.0, 90.0, s, rng, logs.append)
    assert g["ctf_failed"] == tp.FAILED_FIT and math.isnan(g["defocus_u"])
    assert any("spectrum does not show the one CTF zero" in m for m in logs), logs
    noise = torch.randn(512, 512, generator=torch.Generator().manual_seed(2))
    assert tp.fit_tilt(noise, 17.2, optics, 0.0, 90.0, s, rng)["ctf_failed"] > 0


def test_a_wide_retry_fit_the_image_does_not_show_is_marked_whatever_its_zeros(monkeypatch):
    """A 3.4 um image at 17.2 A/px (no CTF zero inside the 50 - 34.4 A band) fitted in the window of a nominal 7 um
    (5.5 - 8.5 um): the window's fit is untrusted, so fit_tilt fits again over 0.5 - 17 um. On the AMD processors that
    fit was trusted and kept at 12.07 um, ctf_failed 0, with more than one zero in the band - the image check
    (zero_seen) was asked only of fits with one zero and no ring window. A fit kept from the wide retry is now kept
    only when the image shows its zeros (SEEN_MIN_WIDE): marked on both processor kinds (on the Intel ones the wide
    fit was untrusted and the window's fit marked). The second part fixes the fits (tilt_ctf stubbed): an untrusted
    window fit, then a trusted wide fit at that 12.07 um - marked on the 3.4 um image, kept on a 12 um one."""
    from celeris import preprocess as pp
    from celeris import tomo_preprocess as tp
    optics = Optics(300.0, 2.7, 0.07)
    s = tp.TomoMotionCtfSettings(measure_gradient=False)
    rng = tp._df_range(s, -7.0)
    wrong = _tilt_image(512, 17.2, 34000.0, 0.0, 0.0, 0.0, optics, torch.Generator().manual_seed(2))
    g = tp.fit_tilt(wrong, 17.2, optics, 0.0, 90.0, s, rng)
    assert g["ctf_failed"] == tp.FAILED_FIT and math.isnan(g["defocus_u"]), g
    window = pp.CTFFit(76600.0, 76500.0, 0.0, 50.0, 0.1, {"lead": 0}, rings=1.0)
    wide = pp.CTFFit(120700.0, 120650.0, 0.0, 40.0, 0.2, {"lead": 1}, rings=2.0)
    assert pp.ctf_zeros(120677.0, optics, 50.0, 34.4) >= 2
    fits, logs = [window, wide], []
    with monkeypatch.context() as mp:
        mp.setattr(tp, "tilt_ctf", lambda *a, **k: fits.pop(0))
        g = tp.fit_tilt(wrong, 17.2, optics, 0.0, 90.0, s, rng, logs.append)
    assert not fits and any("- kept" in m for m in logs), logs                    # (the wide fit was trusted)
    assert g["ctf_failed"] == tp.FAILED_FIT and math.isnan(g["defocus_u"]), (g, logs)
    assert any("spectrum does not show the" in m and "CTF zeros" in m for m in logs), logs
    right = _tilt_image(512, 17.2, 120000.0, 0.0, 0.0, 0.0, optics, torch.Generator().manual_seed(2))
    fits = [window, wide]                         # (the same fits on an image of 12 um: its zeros are seen, kept)
    with monkeypatch.context() as mp:
        mp.setattr(tp, "tilt_ctf", lambda *a, **k: fits.pop(0))
        g = tp.fit_tilt(right, 17.2, optics, 0.0, 90.0, s, rng)
    assert g["ctf_failed"] == 0.0 and abs(g["defocus_u"] - 120700.0) < 1.0, g
    # the refusal names the zero inside the band: at 15 um the band's one zero is the second (the first lies at 55 A)
    assert abs(tp.zero_in_band(70000.0, optics, 50.0, 34.4) - pp.ctf_first_zero_a(70000.0, optics)) < 0.1
    assert 34.4 < tp.zero_in_band(150000.0, optics, 50.0, 34.4) < 50.0 < pp.ctf_first_zero_a(150000.0, optics)
    assert math.isnan(tp.zero_in_band(30000.0, optics, 50.0, 34.4))


MEASURED = {0.0: (69500.0, 50.0, 0), 5.0: (70000.0, 50.0, 0), -5.0: (70500.0, 50.0, 0)}
NO_FIT = (np.nan, np.nan, 1)


def _consistency_case(tmp_path, monkeypatch, rows):
    """_consistency on one series at 17.2 A/px: rows {tilt: (defocus, fit res, ctf_failed)} as the per-tilt fits left
    them; every refit near the median measures nothing (fit_tilt stubbed: as for an image that does not show its one
    CTF zero in the band). Returns cols, the log and the refits made [(tilt, window)]."""
    import mrcfile
    from types import SimpleNamespace
    from celeris import tomo_preprocess as tp
    refits = []

    def no_fit(img, apix, optics, tilt, axis, s, df_range=None, log=None, retry_wide=True):
        assert not retry_wide
        refits.append((tilt, df_range))
        return dict({k: float("nan") for k in tp.FAILED_NAN}, ctf_failed=1.0)
    monkeypatch.setattr(tp, "fit_tilt", no_fit)
    tilts = list(rows)
    n = len(tilts)
    cols = {k: np.full(n, np.nan) for k in tp.FAILED_NAN}
    cols["ctf_from_series"], cols["ctf_failed"] = np.zeros(n), np.zeros(n)
    for r, (d, fr, bad) in enumerate(rows.values()):
        cols["defocus_u"][r] = cols["defocus_v"][r] = d
        cols["defocus_angle"][r], cols["ctf_fit_res_a"][r], cols["ctf_failed"][r] = 0.0, fr, bad
    mics = []
    for r in range(n):
        p = str(tmp_path / f"t{r}.mrc")
        mrcfile.new(p, np.zeros((8, 8), np.float32), overwrite=True).close()
        mics.append(p)
    logs = []
    src = SimpleNamespace(tilts=dict(enabled=np.ones(n, bool), defocus_nominal_um=np.full(n, np.nan)))
    tp._consistency(SimpleNamespace(abs=lambda p: p), SimpleNamespace(name="job"), src, dict(name="TS"),
                    [(r, r, float(t), 90.0) for r, t in enumerate(tilts)], mics, cols,
                    tp.TomoMotionCtfSettings(measure_gradient=False), 17.2, Optics(300.0, 2.7, 0.07),
                    torch.device("cpu"), logs.append)
    return cols, logs, refits


def test_a_tilt_whose_fit_measured_no_defocus_gets_the_series_defocus(tmp_path, monkeypatch):
    """A high tilt whose fit measured no defocus (NaN, ctf_failed 1: one CTF zero in the band at 17.2 A/px, not shown
    by its image) was skipped by the consistency pass (NaN comparisons), so a reconstruction or extraction that
    corrects the CTF refused the whole series. It is fitted again near the series' median; that measuring nothing
    either, it gets the median (ctf_from_series 1, ctf_failed 0, no fit resolution)."""
    from celeris import tomo_reconstruct as tr
    from types import SimpleNamespace
    cols, logs, refits = _consistency_case(tmp_path, monkeypatch, {**MEASURED, 45.0: NO_FIT})
    assert cols["ctf_failed"][3] == 0 and cols["ctf_from_series"][3] == 1, cols
    assert cols["defocus_u"][3] == cols["defocus_v"][3] == 70000.0 and cols["defocus_angle"][3] == 0.0
    assert np.isnan(cols["ctf_fit_res_a"][3]) and refits == [(45.0, (65000.0, 75000.0))], refits
    assert any("no defocus measured: the series' defocus 70000 Å used" in m for m in logs), logs
    ts = SimpleNamespace(column=lambda name, default=np.nan: cols.get(name, np.full(4, default)))
    assert not tr.tilts_without_ctf(ts, np.arange(4)).any()
    assert list(cols["defocus_u"][:3]) == [69500.0, 70000.0, 70500.0] and (cols["ctf_from_series"][:3] == 0).all()


def test_failed_tilts_get_the_median_of_high_tilts_when_few_low_ones_have_a_defocus(tmp_path, monkeypatch):
    """Fewer than 3 tilts within 30 deg measured (at a coarse pixel the low tilts' fits can land on an alias and be
    refused while high tilts are measured): the median of the measured tilts at any angle."""
    cols, logs, refits = _consistency_case(tmp_path, monkeypatch, {0.0: NO_FIT, 40.0: (69500.0, 50.0, 0),
                                                                   45.0: (70000.0, 50.0, 0), -45.0: (70500.0, 50.0, 0)})
    assert cols["ctf_failed"][0] == 0 and cols["ctf_from_series"][0] == 1 and cols["defocus_u"][0] == 70000.0, cols
    assert refits == [(0.0, (65000.0, 75000.0))] and (cols["ctf_from_series"][1:] == 0).all(), refits


def test_a_series_where_most_tilts_measured_no_defocus_gets_no_series_defocus(tmp_path, monkeypatch):
    """Most enabled tilts without a defocus even after the refit near the median: the pixel is likely too coarse for
    the series' defocus and the few measured tilts may be aliases - the failed tilts stay without CTF values."""
    cols, logs, refits = _consistency_case(tmp_path, monkeypatch,
                                           {**MEASURED, **{a: NO_FIT for a in (35.0, 40.0, 45.0, 50.0)}})
    assert (cols["ctf_failed"][3:] == 1).all() and np.isnan(cols["defocus_u"][3:]).all(), cols
    assert (cols["ctf_from_series"] == 0).all() and [t for t, _ in refits] == [35.0, 40.0, 45.0, 50.0], refits
    assert any("most tilts measured no defocus" in m for m in logs), logs
    # exactly half with a defocus: the median is given
    cols, _, _ = _consistency_case(tmp_path, monkeypatch, {**MEASURED, **{a: NO_FIT for a in (35.0, 40.0, 45.0)}})
    assert (cols["ctf_from_series"][3:] == 1).all() and (cols["ctf_failed"] == 0).all(), cols


def test_no_series_defocus_where_most_fits_lie_below_what_the_pixel_measures(tmp_path, monkeypatch):
    """Most enabled tilts' fits put their defocus where the pixel measures none (FAILED_PIXEL): the series' defocus is
    likely too low for the pixel and its measured tilts ring aliases (a real series at 10.8 A/px: refitted near the
    aliases' median, every tilt was "measured" at twice the defocus) - no refit, no median for any failed tilt."""
    from celeris import tomo_preprocess as tp
    low_px = (np.nan, np.nan, tp.FAILED_PIXEL)
    cols, logs, refits = _consistency_case(tmp_path, monkeypatch,
                                           {**MEASURED, 30.0: NO_FIT, **{a: low_px for a in (35.0, 40.0, 45.0, 50.0)}})
    assert refits == [] and (cols["ctf_failed"][3:] > 0).all() and (cols["ctf_from_series"] == 0).all(), refits
    assert any("where this pixel measures none" in m for m in logs), logs
    # a minority of such fits: every failed tilt (either kind) is fitted again and, still failed, given the median
    cols, _, refits = _consistency_case(tmp_path, monkeypatch, {**MEASURED, 30.0: NO_FIT, 35.0: low_px})
    assert [t for t, _ in refits] == [30.0, 35.0] and (cols["ctf_from_series"][3:] == 1).all(), refits


def test_a_refit_near_the_series_defocus_never_replaces_a_measured_defocus_by_none(tmp_path, monkeypatch):
    """A tilt far from the series' median with a well-fitted defocus is fitted again near the median; that refit
    measuring nothing left the tilt without CTF values. Its own fit stays."""
    cols, logs, refits = _consistency_case(tmp_path, monkeypatch, {**MEASURED, 45.0: (20000.0, 20.0, 0)})
    assert cols["ctf_failed"][3] == 0 and cols["ctf_from_series"][3] == 0, cols
    assert cols["defocus_u"][3] == cols["defocus_v"][3] == 20000.0 and cols["ctf_fit_res_a"][3] == 20.0
    assert any("its own fit 20000 Å kept" in m for m in logs) and refits == [(45.0, (65000.0, 75000.0))], logs


def test_series_ctf_keeps_strip_fits_when_no_series_fit_is_made():
    """ctf_method series with fewer than 3 tilts whose series band is not empty: no series fit runs, so the tilts whose
    series band is empty (+-60 deg at 17.2 A/px) keep the strip fits they had instead of losing them; with 3 such
    tilts the series fit runs and those two have no CTF values."""
    from types import SimpleNamespace
    from celeris import tomo_preprocess as tp
    optics = Optics(300.0, 2.7, 0.07)
    s = tp.TomoMotionCtfSettings(ctf_method="series")
    tilts = [0.0, 60.0, -60.0]
    cols = {k: np.full(3, 1.0) for k in tp.FAILED_NAN}
    cols["defocus_u"][:] = cols["defocus_v"][:] = 70000.0
    cols["ctf_from_series"], cols["ctf_failed"] = np.zeros(3), np.zeros(3)
    logs = []
    tp._series_ctf(SimpleNamespace(abs=lambda p: p), SimpleNamespace(name="job"),
                   SimpleNamespace(tilts=dict(defocus_nominal_um=np.full(3, -7.0))), dict(name="TS", axis_deg=90.0),
                   [(k, k, t, 90.0) for k, t in enumerate(tilts)], ["never-read.mrc"] * 3, cols, s, 17.2, optics,
                   torch.device("cpu"), logs.append)
    assert (cols["ctf_failed"] == 0).all() and (cols["defocus_u"] == 70000.0).all() and not logs, (cols, logs)
    # the check before the run says the same: no tilt named
    assert tp.ctf_pixel_check(_check_src(-7.0, tilts=tuple(tilts)), tp.TomoMotionCtfSettings(bin=4, ctf_method="series"),
                              False) == ("", [], [])


def _check_src(nominal=-2.5, apix=4.3, movies=("a.tif", "b.tif", "c.tif"), tilts=(0.0, 30.0, -30.0), **ser):
    from types import SimpleNamespace
    n = len(tilts)
    nominal = np.full(n, nominal) if np.ndim(nominal) == 0 else np.asarray(nominal, float)
    rec = dict(dict(name="TS_1", apix=apix, kv=300.0, cs_mm=2.7, amp_contrast=0.07, files=dict(movie=list(movies))),
               **ser)
    return SimpleNamespace(series=[rec], rows=lambda i: np.arange(n),
                           tilts=dict(defocus_nominal_um=nominal, tilt_deg=np.asarray(tilts, float),
                                      enabled=np.ones(n, bool)))


def test_tomo_motion_ctf_refuses_or_warns_before_the_run_when_the_binning_leaves_no_ctf_zero():
    """ctf_pixel_check (TomoMotionCtf at make and before its first tilt): bin 16 of 4.3 A/px movies (68.8 A/px) leaves
    the band empty, bin 5 with a search to 3 um no CTF zero below Nyquist - refused, with what to do; bin 4
    (17.2 A/px) with a nominal 2.5 um warns that it cannot be measured there (without a nominal: that a defocus below
    5.9 um is not); bin 2 (8.6 A/px, from 1.5 um) only notes it in the log; bin 1 says nothing. ctf none: not asked."""
    from celeris import tomo_preprocess as tp
    S = tp.TomoMotionCtfSettings
    refusal, warns, notes = tp.ctf_pixel_check(_check_src(), S(bin=16), False)
    assert refusal.startswith("no tilt's CTF can be fitted: the CTF fit band is empty: its low-resolution end 50 A is "
                              "not coarser than its high-resolution end 137.6 A (Nyquist at 68.80 A/px)") and \
        "fit the CTF at a finer binning" in refusal and "ctf none" in refusal and not warns and not notes
    refusal = tp.ctf_pixel_check(_check_src(), S(bin=5, df_search_a=1000.0, df_max_a=30000.0), False)[0]
    assert refusal.startswith("no tilt's CTF can be fitted: the pixel is too coarse to measure defocus: no CTF zero "
                              "below Nyquist (43.0 A at 21.50 A/px)") and "finer binning" in refusal
    refusal, warns, notes = tp.ctf_pixel_check(_check_src(), S(bin=4), False)
    assert refusal == "" and len(warns) == 1 and "3 of 3 tilts" in warns[0] and "17.20 Å/px" in warns[0] \
        and "nominal defocus (2.50 - 2.50 µm)" in warns[0] and "finer binning" in warns[0] and not notes, warns
    refusal, warns, notes = tp.ctf_pixel_check(_check_src(float("nan")), S(bin=4), False)
    assert refusal == "" and len(warns) == 1 and "17.20 Å/px: a defocus below 5." in warns[0] and not notes, (warns, notes)
    refusal, warns, notes = tp.ctf_pixel_check(_check_src(float("nan")), S(bin=2), False)
    assert refusal == "" and not warns and len(notes) == 1 and "8.60 Å/px: a defocus below 1." in notes[0], notes
    assert tp.ctf_pixel_check(_check_src(), S(bin=1), False) == ("", [], [])
    assert tp.ctf_pixel_check(_check_src(-7.0), S(bin=4), False) == ("", [], [])     # (7 um: a zero at 37.5 A)
    assert tp.ctf_pixel_check(_check_src(), S(bin=16, ctf="none"), False) == ("", [], [])
    # CTF only, on an earlier job's tilt images: their own pixel, not the movies' x bin
    assert tp.ctf_pixel_check(_check_src(mic_apix=68.8), S(bin=1), True)[0].startswith("no tilt's CTF can be fitted")


def test_ctf_pixel_check_judges_what_the_run_fits():
    """The cases a first version of the check refused wrongly, and the paths it missed."""
    from celeris import tomo_preprocess as tp
    S = tp.TomoMotionCtfSettings
    # imported tilt images (a star's empty movie names): their own 4.3 A/px, whatever bin says; mic_apix when recorded
    assert tp.ctf_pixel_check(_check_src(movies=("", "", "")), S(bin=16), False) == ("", [], [])
    assert tp.ctf_pixel_check(_check_src(movies=("", "", ""), mic_apix=68.8), S(bin=1), False)[0] != ""
    # a movie the run will not read (has_movie): the imported image's pixel
    assert tp.ctf_pixel_check(_check_src(), S(bin=16), False, lambda i: [False] * 3) == ("", [], [])
    # per tilt, not by the series' median nominal defocus: two tilts near focus cannot be measured at 8.6 A/px, the
    # 4 um one can - no refusal, the two named
    refusal, warns, _ = tp.ctf_pixel_check(_check_src((-0.4, -0.4, -4.0), tilts=(0.0, 3.0, -3.0)),
                                           S(bin=2, df_max_a=12000.0, df_search_a=2000.0), False)
    assert refusal == "" and len(warns) == 1 and "2 of 3 tilts (tilt angles +0, +3) cannot be fitted" in warns[0] \
        and "the pixel is too coarse" in warns[0], warns
    # the series fit reads the whole tilted image: at 30 deg its high-defocus side holds zeros a 1.3 um centre lacks
    low = _check_src(-1.3, tilts=(30.0, 33.0, -30.0))
    assert tp.ctf_pixel_check(low, S(bin=2, ctf_method="series"), False) == ("", [], [])
    assert len(tp.ctf_pixel_check(low, S(bin=2), False)[1]) == 1                 # (a strip: 1.3 um + 900 A, none)
    # ... and cuts its band with the tilt: at 60 deg and 17.2 A/px it is empty (50 - 51.1 A)
    assert tp.fit_band(S(), 17.2, 60.0, True)[1] > 50.0 > tp.fit_band(S(), 17.2, 0.0, True)[1]
    refusal, warns, _ = tp.ctf_pixel_check(_check_src(-7.0, tilts=(0.0, 3.0, -3.0, 60.0, -60.0),
                                                      movies=tuple(f"m{k}.tif" for k in range(5))),
                                           S(bin=4, ctf_method="series"), False)
    assert refusal == "" and any("2 of 5 tilts (tilt angles +60, -60) cannot be fitted" in w             # (the pixel's
                                 and "the pixel is too coarse for the fit band" in w and "finer binning" in w   # 2.1 px
                                 for w in warns), warns                                                         # limit)
    # defocus settings that cannot be searched are refused by name, not a division by zero
    for bad in (dict(df_min_a=0.0), dict(df_min_a=70000.0), dict(res_lo_a=5.0)):
        with pytest.raises(ValueError, match="df_min_a|res_lo_a"):
            tp.ctf_pixel_check(_check_src(), S(**bad), False)
    # ctf keep fits the tilts without an imported defocus: judged like ctf fit; with every tilt imported, nothing
    keep = _check_src(ctf=True)
    keep.tilts["defocus_u"] = np.array([30000.0, np.nan, 30000.0])
    refusal, warns, _ = tp.ctf_pixel_check(keep, S(bin=16, ctf="keep"), False)
    assert refusal == "" and len(warns) == 1 and "1 of 3 tilts (tilt angles +30) cannot be fitted" in warns[0]
    keep.tilts["defocus_u"] = np.full(3, 30000.0)
    assert tp.ctf_pixel_check(keep, S(bin=16, ctf="keep"), False) == ("", [], [])
    assert tp.ctf_pixel_check(_check_src(), S(bin=16, ctf="keep"), False)[0].startswith("no tilt's CTF can be fitted")
    # no_defocus on a fitted tilt: the image's highest defocus, and the larger astigmatic defocus
    optics = Optics(300.0, 2.7, 0.07)
    fit = dict(defocus_u=14000.0, defocus_v=14000.0, fit_res_a=20.0)
    assert tp.no_defocus(8.6, optics, S(), None, fit, 30.0, shape=(256, 256), series=True).startswith("the pixel")
    assert tp.no_defocus(8.6, optics, S(), None, fit, 30.0, shape=(4096, 4096), series=True) == ""
    assert tp.no_defocus(8.6, optics, S(), None, dict(fit, defocus_u=16000.0), 0.0) == ""


def test_ctf_pixel_check_series_fit_names_the_pixel_and_says_each_limit_once():
    """A 41-tilt series (-60 .. 60 deg, no nominal defocus) checked for the series fit, whose band end (2.1 pixels,
    widened with the tilt) differs per tilt. On a real series of this shape the log got one note per tilt (27 at
    8.6 A/px), and where the 2.1-pixel limit emptied the band or cut off the only zeros the reason named the band and
    advised extending it - no setting does; a finer binning does."""
    from celeris import tomo_preprocess as tp
    S = tp.TomoMotionCtfSettings
    tilts = tuple(float(a) for a in range(-60, 61, 3))
    movies = tuple(f"m{k}.tif" for k in range(len(tilts)))          # every tilt read from its movie at the bin
    src = _check_src(float("nan"), tilts=tilts, movies=movies)
    refusal, warns, notes = tp.ctf_pixel_check(src, S(bin=2, ctf_method="series"), False)
    assert refusal == "" and len(warns) + len(notes) <= 2 and len(notes) <= 1 and len(warns) <= 1, (warns, notes)
    assert all("8.60 Å/px" in m and "(by tilt)" in m for m in warns + notes) and warns + notes, (warns, notes)
    refusal = tp.ctf_pixel_check(src, S(bin=16, ctf_method="series"), False)[0]     # (no series band: strip fits)
    assert refusal.startswith("no tilt's CTF can be fitted: the CTF fit band is empty") and "68.80 A/px" in refusal \
        and "finer binning" in refusal, refusal
    refusal, warns, _ = tp.ctf_pixel_check(src, S(bin=4, ctf_method="series"), False)
    assert refusal == "" and any("3 of 41 tilts (tilt angles -3, +0, +3)" in w and "the pixel is too coarse to "
                                 "measure defocus, at 17.20 A/px the series fit reads only to 36.1 A" in w and
                                 "finer binning" in w for w in warns), warns
    # tilts failing for another reason get their own line (one reason per kind, not the first tilt's for all)
    assert any("2 of 41 tilts (tilt angles -60, +60)" in w and "the pixel is too coarse for the fit band" in w
               for w in warns), warns
    # the strip fit's band ends at res_hi_a or Nyquist: its reasons are preprocess.ctf_unmeasurable's own
    assert tp.band_reason("the CTF fit band is empty: x", S(), 17.2, 0.0, False) == "the CTF fit band is empty: x"
    # two series on one pixel: one line for both
    two = _check_src(float("nan"), tilts=tilts, movies=movies)
    two.series.append(dict(two.series[0], name="TS_2"))
    _, warns1, notes1 = tp.ctf_pixel_check(src, S(bin=2, ctf_method="series"), False)
    _, warns2, notes2 = tp.ctf_pixel_check(two, S(bin=2, ctf_method="series"), False)
    assert len(warns2) == len(warns1) and len(notes2) == len(notes1) and warns2 + notes2 \
        and all(m.startswith("2 series:") for m in warns2 + notes2), (warns2, notes2)


def test_tomo_motion_ctf_job_marks_tilts_too_coarse_for_a_ctf_fit(tmp_path):
    """The job on tilt images of 17.2 A/px and 3.4 um defocus: every tilt is left without CTF values and marked
    (ctf_failed), the summary counts them and says what to do; the same input at bin 8 is refused when the job is
    made."""
    import mrcfile
    import pytest
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet
    from celeris.tomo_reconstruct import tilts_without_ctf
    optics = Optics(300.0, 2.7, 0.07)
    tilts = [0.0, 3.0, -3.0]
    names = []
    for k, a in enumerate(tilts):
        f = str(tmp_path / f"TS_c_{k:03d}_{a:.1f}.mrc")
        img = _tilt_image(256, 17.2, 34000.0, 0.0, 0.0, 0.0, optics, torch.Generator().manual_seed(20 + k))
        with mrcfile.new(f) as m:
            m.set_data((img.numpy() * 10 + 100)[None].astype(np.float32))
            m.voxel_size = 17.2
        names.append(f)
    lines = ["PixelSpacing = 17.2", "Voltage = 300", "", "[T =     Tilt axis angle = 85.0, binning = 1]", ""]
    for z, (a, f) in enumerate(zip(tilts, names)):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", "ExposureDose = 3.0", f"SubFramePath = {f}",
                  "NumSubFrames = 1", ""]
    open(tmp_path / "TS_c.mdoc", "w", encoding="utf-8").write("\n".join(lines))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(tmp_path / "TS_c.mdoc"), apix=17.2))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(measure_gradient=False, axis_search=False))
    summ = reg["TomoMotionCtf"].run(P, j2)
    ts = TiltSeriesSet.load(P, P.job(j2.id))
    assert summ["ctf_failed_tilts"] == 3 and (ts.column("ctf_failed") > 0).all()
    assert tilts_without_ctf(ts, ts.rows(0)).all()
    assert any("3 of 3 tilts have no CTF values" in w for w in summ["warnings"]), summ["warnings"]
    assert any("a defocus below 5.8" in w and "finer binning" in w for w in summ["warnings"]), summ["warnings"]
    with pytest.raises(ValueError, match="no tilt's CTF can be fitted: the CTF fit band is empty.*finer binning"):
        tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(bin=8))
    with pytest.raises(ValueError, match="df_min_a"):
        tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(df_min_a=0.0))


def test_ctf_pixel_check_follows_the_fits_the_run_keeps():
    """the check judges each tilt by the fit the run keeps for it. With ctf_method series a series of
    fewer than 3 tilts in the series band keeps its strip fits (a single untilted tilt at 17.2 A/px to 6.3 um was
    refused by the series band's 36.1 A end; the strip fit reads to Nyquist, 34.4 A), and 3 or more are fitted in the
    window of the series' median nominal defocus without a fallback (3 tilts of nominal 2.5 um at 17.2 A/px were
    passed on the strip fit's fallback to 8 um). A tilt with no tilt angle is read as untilted, not as a NaN band.
    ctf keep with every tilt's CTF imported searches nothing: its search range is not checked."""
    from celeris import tomo_preprocess as tp
    S = tp.TomoMotionCtfSettings
    nan = float("nan")
    one = _check_src(nan, tilts=(0.0,), movies=("a.tif",))
    assert tp.ctf_pixel_check(one, S(bin=4, ctf_method="series", df_max_a=63000.0), False)[0] == ""
    refusal = tp.ctf_pixel_check(_check_src(-2.5, tilts=(0.0, 3.0, -3.0)), S(bin=4, ctf_method="series"), False)[0]
    assert refusal.startswith("no tilt's CTF can be fitted") and "up to 4.00 um" in refusal, refusal
    assert tp.ctf_pixel_check(_check_src(-2.5, tilts=(0.0, 3.0, -3.0)), S(bin=4), False)[0] == ""     # (strip)
    # two of five tilts outside the series band, three in it (the series fit runs): the two fail, not the series; the
    # two failing for the same cause with different numbers: one warning, which says whose numbers it quotes
    refusal, warns, _ = tp.ctf_pixel_check(_check_src(-7.0, tilts=(60.0, 65.0, 0.0, 3.0, -3.0),
                                                      movies=tuple(f"m{k}.tif" for k in range(5))),
                                           S(bin=4, ctf_method="series"), False)
    assert refusal == "" and any("2 of 5 tilts (tilt angles +60, +65) cannot be fitted and get no CTF values "
                                 "(at +60°): the pixel is too coarse for the fit band" in w for w in warns), warns
    # ... with only one tilt in the series band no series fit runs: every tilt keeps its strip fit (_series_ctf)
    _, warns, _ = tp.ctf_pixel_check(_check_src(nan, tilts=(60.0, 65.0, 0.0)), S(bin=4, ctf_method="series"), False)
    assert not any("too coarse for the fit band" in w for w in warns), warns
    refusal, warns, notes = tp.ctf_pixel_check(_check_src(nan, tilts=(nan, 0.0, 3.0)), S(bin=2, ctf_method="series"),
                                               False)
    assert refusal == "" and not warns and all("nan" not in m for m in notes), (warns, notes)
    keep = _check_src(nan)
    keep.series[0]["ctf"] = True
    keep.tilts["defocus_u"] = np.full(3, 30000.0)
    assert tp.ctf_pixel_check(keep, S(ctf="keep", df_min_a=0.0), False) == ("", [], [])
    # a nominal defocus cut off by the band's high-resolution end: the advice is to extend the band
    _, warns, _ = tp.ctf_pixel_check(_check_src(-2.5, apix=4.3), S(bin=1, res_hi_a=40.0), False)
    assert len(warns) == 1 and warns[0].endswith("extend the fit band to a higher resolution"), warns


def test_measurability_reads_the_strip_width_the_astigmatism_and_a_narrow_band():
    """a strip is at least 512 pixels wide (at 17.2 A/px and 60 deg its defocus range is 7600 A, not
    strip_spread_a's 600); a fit of U / V 7 / 6.2 um has a zero of V in a 36 - 34.4 A band (only the larger was
    checked); a 0.1 A band near 35 A holds a zero for some defocus between 0.5 and 8 um (a 64-step grid missed it);
    a tilt whose band is empty is not fitted (the strip fit failed on the empty band)."""
    from celeris import preprocess as pp
    from celeris import tomo_preprocess as tp
    S = tp.TomoMotionCtfSettings
    optics = Optics(300.0, 2.7, 0.07)
    sp = tp.local_spread(S(), 60.0, 4096 * 17.2, 4096 * 17.2, apix=17.2)
    assert abs(sp - 0.5 * math.tan(math.radians(60.0)) * 512 * 17.2) < 1.0, sp
    assert tp.local_spread(S(), 60.0, 4096 * 1.0, 4096 * 1.0, apix=1.0) == 0.5 * S().strip_spread_a
    assert pp.ctf_zeros(70000.0, optics, 36.0, 34.4) == 0 and pp.ctf_zeros(62000.0, optics, 36.0, 34.4) == 1
    fit = dict(defocus_u=70000.0, defocus_v=62000.0, fit_res_a=20.0)
    assert tp.no_defocus(17.2, optics, S(res_lo_a=36.0), None, fit, 0.0, shape=(512, 512)) == ""
    why = tp.no_defocus(17.2, optics, S(), None, dict(fit, defocus_u=20000.0, defocus_v=8000.0), 0.0, shape=(512, 512))
    assert "at the fitted defoci 0.80 - 2.00 um (both astigmatic axes" in why, why       # (the span, not one axis)
    assert pp.ctf_unmeasurable(1.0, optics, (35.6, 35.5), (5000.0, 80000.0)) == ""
    d = pp.ctf_measurable_from_a(1.0, optics, (35.6, 35.5), (5000.0, 80000.0))
    assert d is not None and pp.ctf_zeros(d, optics, 35.6, 35.5) >= 1
    out = tp.fit_tilt(torch.randn(256, 256, generator=torch.Generator().manual_seed(3)), 68.8, optics, 0.0, 0.0, S())
    assert out["ctf_failed"] == tp.FAILED_PIXEL and math.isnan(out["defocus_u"])


def test_making_the_job_refuses_only_what_the_run_would(monkeypatch, tmp_path):
    """tilt series listing movies that are not there are motion-corrected from nothing - the run reads
    their imported tilt images at their own pixel. Making a bin-16 job of such a set (4.3 A/px images) was refused as
    if the movies were read at 68.8 A/px; it is refused only when the movies found would be refused too."""
    from types import SimpleNamespace
    from celeris import tomo_preprocess as tp
    nan = float("nan")
    src = _check_src(nan, movies=tuple(str(tmp_path / f"gone{k}.tif") for k in range(3)))
    src.tilt_files = lambda project, i, kind: list(src.series[i]["files"][kind])
    monkeypatch.setattr(tp.TiltSeriesSet, "load", staticmethod(lambda project, job: src))
    made = []
    prj = SimpleNamespace(job=lambda t: SimpleNamespace(type="TomoImport", id=1, name="j001"),
                          new_job=lambda *a, **k: made.append(a) or "made")
    assert tp.tomo_motion_job(prj, 1, tp.TomoMotionCtfSettings(bin=16)) == "made"
    for k in range(3):                               # the movies there: read at 68.8 A/px, refused
        open(tmp_path / f"gone{k}.tif", "wb").close()
    with pytest.raises(ValueError, match="no tilt's CTF can be fitted"):
        tp.tomo_motion_job(prj, 1, tp.TomoMotionCtfSettings(bin=16))


def test_review_round_5_fitted_span_small_images_and_keep():
    """a fitted astigmatic axis outside the search range is still checked (6.2 um has a zero in
    36 - 34.4 A at 17.2 A/px; a search of 6.5 - 7 um has none, and the span was only asked when it had); a small
    image fitted whole (256 px at 60 deg: the strip falls back to the whole image) spreads its defocus over its own
    extent, not a strip's; ctf keep fits disabled tilts without an imported CTF too, so their search is checked."""
    from celeris import preprocess as pp
    from celeris import tomo_preprocess as tp
    S = tp.TomoMotionCtfSettings
    optics = Optics(300.0, 2.7, 0.07)
    assert pp.ctf_unmeasurable(17.2, optics, (36.0, 34.4), (65000.0, 70000.0), 62000.0) == ""
    fit = dict(defocus_u=54000.0, defocus_v=54000.0, fit_res_a=20.0)
    img = torch.zeros(256, 256)
    assert tp.no_defocus(17.2, optics, S(), None, fit, 60.0, img, 45.0, shape=(256, 256), on_strip=False) == ""
    assert tp.no_defocus(17.2, optics, S(), None, fit, 60.0, None, 45.0, shape=(256, 256)) != ""   # (a strip's)
    keep = _check_src(float("nan"))
    keep.series[0]["ctf"] = True
    keep.tilts["defocus_u"] = np.array([30000.0, 30000.0, np.nan])
    keep.tilts["enabled"] = np.array([True, True, False])
    with pytest.raises(ValueError, match="df_min_a"):
        tp.ctf_pixel_check(keep, S(ctf="keep", df_min_a=0.0), False)
