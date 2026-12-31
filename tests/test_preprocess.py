# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Movie preprocessing on simulated data with a known answer (needs a CUDA GPU; a few seconds).

Motion: frames are shifted copies of one image with Poisson counts; the recovered shifts must match the true ones.
CTF: white noise filtered by a known astigmatic CTF plus background; the fit must recover defocus and angle.

    pytest -q tests/test_preprocess.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import preprocess as pp
from celeris.engine import Optics, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


def test_motion_recovers_shifts():
    dev, n, b, apix = gpu.default(), 20, 1024, 1.0
    g = torch.Generator(device=dev).manual_seed(0)
    img = torch.randn(b, b, generator=g, device=dev)
    ky, kx = pp._grid(b, b, apix, dev)
    F0 = torch.fft.rfft2(img) * torch.exp(-200 * (ky ** 2 + kx ** 2))      # smooth structure down to ~10 A
    t = torch.linspace(0, 1, n, device=dev)
    true = torch.stack([12 * t + 2 * torch.sin(6 * t), -8 * t ** 2], 1)    # drifting, decelerating path (A)
    true = true - true.mean(0)
    frames = torch.fft.irfft2(F0[None] * pp._shift_phase(ky, kx, true[:, 1], true[:, 0]), s=(b, b))
    frames = frames / frames.std() * 0.5 + 1.0                             # ~1 count per pixel per frame
    counts = torch.poisson(frames.clamp_min(0), generator=g).to(torch.uint8).cpu().numpy()
    mic = pp.motion_correct(counts, None, apix, dose_per_frame=1.5, align_apix=2.0, patches=0)
    err = np.abs(mic.shifts + true.cpu().numpy()).max()                 # the correction undoes the drift
    assert err < 0.1, f"shift error {err:.2f} A\n{mic.shifts}\n{true.cpu().numpy()}"


def _drifting(dev, ny, nx, apix, true, seed=0):
    """Poisson frames (n, ny, nx) of one smooth image moved by true (n, 2) (x, y) A: ~2 counts per pixel per frame."""
    g = torch.Generator(device=dev).manual_seed(seed)
    ky, kx = pp._grid(ny, nx, apix, dev)
    F0 = torch.fft.rfft2(torch.randn(ny, nx, generator=g, device=dev)) * torch.exp(-(ky ** 2 + kx ** 2) * (4 * apix) ** 2)
    t = torch.as_tensor(true, dtype=torch.float32, device=dev)
    fr = torch.fft.irfft2(F0[None] * pp._shift_phase(ky, kx, t[:, 1], t[:, 0]), s=(ny, nx))
    fr = fr / fr.std() * 0.5 + 2.0
    return torch.poisson(fr.clamp_min(0), generator=g).to(torch.uint8).cpu().numpy()


def _slopes(measured, true):
    """Least-squares slope of the correction (minus the measured shifts) on the true drift about its mean, x and y."""
    t = np.asarray(true) - np.asarray(true).mean(0)
    m = -np.asarray(measured).reshape(-1, len(t), 2)
    return [float((m[..., a] * t[None, :, a]).sum() / (len(m) * (t[:, a] ** 2).sum())) for a in (0, 1)]


def test_motion_x_scale_at_coarse_pixels():
    """At pixels coarser than the alignment pixel the crop to it would enlarge the frame: crop_half clipped the columns,
    so x shifts came out align_apix / apix of the truth (whole frame 0.80 at 5 A/px, 0.67 at 6; patches 0.74 at 3.5)
    while y stayed right. Non-square frames, as a K3's binned."""
    dev, n = gpu.default(), 16
    true = np.stack([np.linspace(-20, 20, n), np.linspace(10, -10, n)], 1)
    for apix in (5.0, 6.0):
        fr = _drifting(dev, 512, 720, apix, true)
        mic = pp.motion_correct(fr, None, apix, 1.0, patches=0)
        sx, sy = _slopes(mic.shifts, true)
        assert abs(sx - 1) < 0.01 and abs(sy - 1) < 0.01, (apix, sx, sy)
    apix = 3.5                                     # patches align at 2.6 A/px
    fr = torch.as_tensor(_drifting(dev, 640, 900, apix, true)).float().to(dev)
    _, sh = pp.patch_shifts(fr, apix)              # frames not aligned first: every patch sees the whole drift
    sx, sy = _slopes(sh.cpu().numpy(), true)
    assert abs(sx - 1) < 0.02 and abs(sy - 1) < 0.02, (sx, sy)


def test_ctf_figure_profile_at_cs_zero():
    """A Cs-corrected microscope (Cs 0): the equal-phase profile divided 0 by 0 and put every pixel in one bin."""
    dev, b, apix = gpu.default(), 1024, 1.3
    optics = Optics(300, 0.0, 0.1)
    fy, fx = freqs(b, dev)
    from celeris.engine import ctf_2d
    c = ctf_2d(torch.tensor([[15400.0, 14900.0, 35.0, 0.0, 0.0, 1.0]], device=dev), optics, fy, fx, b * apix)[0]
    k = torch.sqrt((fy[:, None] / (b * apix)) ** 2 + (fx[None] / (b * apix)) ** 2)
    g = torch.Generator(device=dev).manual_seed(1)
    sig = torch.fft.rfft2(torch.randn(b, b, generator=g, device=dev)) * c * torch.exp(-60 * k ** 2)
    noise = torch.fft.rfft2(torch.randn(b, b, generator=g, device=dev)) * (0.6 + 0.4 * torch.exp(-200 * k ** 2))
    fit = pp.estimate_ctf(torch.fft.irfft2(sig + noise, s=(b, b)), apix, optics)
    d1 = np.asarray(fit.profile["data1d"])
    assert abs(fit.defocus_u - 15400) < 150, fit.defocus_u
    assert np.isfinite(d1).all() and np.count_nonzero(d1) > 0.8 * len(d1), np.count_nonzero(d1)


def _frc_band(a, b, apix, lo, hi):
    fa, fb = torch.fft.rfft2(a), torch.fft.rfft2(b)
    ky, kx = pp._grid(a.shape[0], a.shape[1], apix, a.device)
    k = torch.sqrt(ky ** 2 + kx ** 2)
    m = (k >= 1 / lo) & (k <= 1 / hi)
    return float((fa * fb.conj()).real[m].sum() / torch.sqrt(fa.abs().pow(2)[m].sum() * fb.abs().pow(2)[m].sum()))


def test_local_motion_recovers_signal():
    """Frames warped by a smooth field that grows with time (4 A at the edges): the patch model must bring the
    even/odd-frame FRC (independent noise, signal only) back to the level without local motion."""
    dev, b, n, apix = gpu.default(), 2048, 30, 1.0
    g = torch.Generator(device=dev).manual_seed(0)
    ky, kx = pp._grid(b, b, apix, dev)
    truth = torch.fft.irfft2(torch.fft.rfft2(torch.randn(b, b, generator=g, device=dev))
                             * torch.exp(-20 * (ky ** 2 + kx ** 2)), s=(b, b))
    truth = truth / truth.std()
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, b, device=dev), torch.linspace(-1, 1, b, device=dev), indexing="ij")
    out = {}
    for amp in (0.0, 4.0):
        frames = []
        for t in torch.linspace(0, 1, n).tolist():
            dx = 10 * t + amp * t * (xx + 0.5 * yy * yy)
            dy = -6 * t + amp * t * (-yy + 0.7 * xx * yy)
            grid = torch.stack([xx - dx * 2 / b, yy - dy * 2 / b], -1)[None]
            fr = torch.nn.functional.grid_sample(truth[None, None], grid, mode="bicubic", padding_mode="reflection",
                                                 align_corners=True)[0, 0]
            frames.append(torch.poisson((1.0 + 0.3 * fr).clamp_min(0), generator=g).to(torch.uint8))
        frames = torch.stack(frames).cpu().numpy()
        for p in (0, 5):
            mic = pp.motion_correct(frames, None, apix, dose_per_frame=0.01, patches=p)
            out[amp, p] = _frc_band(*mic.halves, apix, 6.0, 3.5)
    assert out[4.0, 0] < out[0.0, 0] - 0.1, out                 # the local motion hurts a whole-frame alignment
    assert out[4.0, 5] > out[0.0, 0] - 0.02, out                # and the patch model recovers it
    assert out[0.0, 5] > out[0.0, 0] - 0.01, out                # without harm when there is none


def test_ctf_recovers_defocus():
    dev, b, apix = gpu.default(), 2048, 1.3
    optics = Optics(300, 2.7, 0.1)
    du, dv, ang = 15400.0, 14900.0, 35.0
    fy, fx = freqs(b, dev)
    p = torch.tensor([[du, dv, ang, 0.0, 0.0, 1.0]], device=dev)
    from celeris.engine import ctf_2d
    c = ctf_2d(p, optics, fy, fx, b * apix)[0]
    k = torch.sqrt((fy[:, None] / (b * apix)) ** 2 + (fx[None] / (b * apix)) ** 2)
    g = torch.Generator(device=dev).manual_seed(1)
    sig = torch.fft.rfft2(torch.randn(b, b, generator=g, device=dev)) * c * torch.exp(-60 * k ** 2)
    noise = torch.fft.rfft2(torch.randn(b, b, generator=g, device=dev)) * (0.6 + 0.4 * torch.exp(-200 * k ** 2))
    mic = torch.fft.irfft2(sig + noise, s=(b, b))
    fit = pp.estimate_ctf(mic, apix, optics)
    d_ang = abs(fit.angle - ang) % 180
    assert abs(fit.defocus_u - du) < 100 and abs(fit.defocus_v - dv) < 100, fit
    assert min(d_ang, 180 - d_ang) < 5, fit
    assert fit.fit_res_a < 6, fit


def test_dose_weights_keep_noise_level():
    k = torch.linspace(0.01, 0.5, 50)
    w = pp.dose_weights(40, 1.4, k)
    assert torch.allclose(w.pow(2).sum(0), torch.full_like(k, 40.0), rtol=1e-4)
    assert bool((w[-1] < w[0]).all())                    # later frames count less, most at high frequency
    assert float(w[-1, -1] / w[0, -1]) < float(w[-1, 0] / w[0, 0])
    assert math.isfinite(float(w.sum()))


def _tiled_micrograph(dev, du, dv, ang, slope_x, slope_y, apix=1.3, region=1024, grid=3, seed=2):
    """A micrograph whose grid x grid regions each have the defocus of a plane at the region's centre. The noise is
    drawn on the CPU (a seed gives the same micrograph on every device: a CUDA generator gives other numbers, and the
    seeds below were checked on the CPU's)."""
    from celeris.engine import ctf_2d
    optics = Optics(300, 2.7, 0.1)
    fy, fx = freqs(region, dev)
    k = torch.sqrt((fy[:, None] / (region * apix)) ** 2 + (fx[None] / (region * apix)) ** 2)
    g = torch.Generator().manual_seed(seed)
    n = grid * region
    mic = torch.zeros(n, n, device=dev)
    for gy in range(grid):
        for gx in range(grid):
            x, y = ((gx + 0.5) * region - n / 2) * apix, ((gy + 0.5) * region - n / 2) * apix
            off = slope_x * x + slope_y * y
            p = torch.tensor([[du + off, dv + off, ang, 0.0, 0.0, 1.0]], device=dev)
            c = ctf_2d(p, optics, fy, fx, region * apix)[0]
            sig = torch.fft.rfft2(torch.randn(region, region, generator=g).to(dev)) * c * torch.exp(-60 * k ** 2)
            noise = torch.fft.rfft2(torch.randn(region, region, generator=g).to(dev)) * (0.6 + 0.4 * torch.exp(-200 * k ** 2))
            mic[gy * region:(gy + 1) * region, gx * region:(gx + 1) * region] = torch.fft.irfft2(sig + noise, s=(region, region))
    return mic, optics, apix


def test_patch_ctf_recovers_ice_tilt():
    """Local defocus: a plane of slope 0.1 A/A (5.7 deg tilt) is recovered and called significant; a flat micrograph
    gives a small, non-significant tilt (MotionSettings.patch_ctf 'auto' would not apply it).
    Regions of 2048 px (a 6144 px micrograph, a K3 / Falcon frame's size): with 1024 px regions each region's offset
    scatters by ~25 A rms, the slopes' standard error is 0.005-0.009 A/A, and whether |error| < 0.01 held was the noise
    draw's luck (12 CPU seeds: 7 failed; a CUDA draw passed); at 2048 px the error is
    <= 0.0032 (12 seeds, standard error 0.001-0.002), the tilt within 0.15 deg and the flat tilt 0.10-0.16 deg.
    "significant" is slope > 3 standard errors from 9 regions (6 degrees of freedom), so a flat micrograph passes it
    now and then: flat seeds 0-19 drawn by CUDA's generator, 1 of 20 (seed 3, slope 3.21 standard errors, tilt 0.25 deg;
    the CPU's 0 of 20, largest 2.84): the micrographs are drawn on the CPU (_tiled_micrograph)."""
    dev = gpu.default()
    du, dv, ang = 15400.0, 14900.0, 35.0
    mic, optics, apix = _tiled_micrograph(dev, du, dv, ang, 0.08, -0.06, region=2048)
    fit = pp.CTFFit(du, dv, ang, 4.0, 0.0, {})
    pz = pp.patch_defocus(mic, apix, optics, fit, grid=3)
    a, bx, by = pz["plane"]
    assert abs(bx - 0.08) < 0.01 and abs(by + 0.06) < 0.01 and pz["significant"], pz
    assert abs(pz["tilt_deg"] - math.degrees(math.atan(0.1))) < 0.6, pz
    flat, _, _ = _tiled_micrograph(dev, du, dv, ang, 0.0, 0.0, region=2048, seed=3)
    pf = pp.patch_defocus(flat, apix, optics, fit, grid=3)
    assert pf["tilt_deg"] < 1.0 and not pf["significant"], pf


def test_ctf_fit_score_is_least_squares(monkeypatch):
    """_fit_score (float64 normal equations from GEMMs) gives the explained variance of the full least-squares fit
    of y ~ B a + (B e) * c2, as float64 lstsq on the design matrices does (with the envelope free in sign)."""
    monkeypatch.setattr(pp, "CTF_ENVELOPE", "free")
    dev = gpu.default()
    g = torch.Generator().manual_seed(0)
    P, m = 6000, 9
    B = pp._basis(torch.rand(P, generator=g), 4)
    c2 = torch.rand(m, P, generator=g) ** 2
    y = torch.randn(P, generator=g) + (B @ torch.randn(5, generator=g)) * c2[4]
    y = (y - y.mean()) / y.std()
    X = torch.cat([B[None].expand(m, -1, -1), B[None] * c2[..., None]], -1).double()
    sol = torch.linalg.lstsq(X, y.double()[None, :, None].expand(m, -1, -1), driver="gelsd").solution
    ref = 1 - (y.double()[None] - (X @ sol)[..., 0]).pow(2).mean(1) / y.double().var()
    got = pp._fit_score(y.to(dev), c2.to(dev), B.to(dev)).cpu().double()
    assert (got - ref).abs().max() < 1e-6, (got, ref)
    assert int(got.argmax()) == 4


def test_ctf_negative_envelope_scores_nothing():
    """A candidate CTF^2 that fits only with a negative envelope (its zeros on the data's peaks) explains nothing."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(0)
    P = 6000
    B = pp._basis(torch.rand(P, generator=g), 4)
    c2 = torch.rand(2, P, generator=g) ** 2
    y = 0.3 * torch.randn(P, generator=g) - (1 + B[:, 1]) * c2[1]          # -CTF^2 of candidate 1
    y = (y - y.mean()) / y.std()
    got = pp._fit_score(y.to(dev), c2.to(dev), B.to(dev)).cpu()
    assert float(got[1]) == 0.0, got


def _hump_micrograph(df, hump, n=2048, apix=0.8283, seed=0):
    """Noise whose amplitude spectrum is a smooth background + damped Thon rings at defocus df + a broad peak at
    7.3 A that is no Thon ring (EMPIAR-10526 has one on every micrograph, close to focus or 3.5 um under)."""
    g = torch.Generator().manual_seed(seed)
    k = torch.sqrt(torch.fft.fftfreq(n)[:, None] ** 2 + torch.fft.rfftfreq(n)[None, :] ** 2) / apix
    lam, cs = Optics(300.0, 2.7, 0.1).wavelength, 2.7e7
    chi = math.pi * lam * df * k ** 2 - 0.5 * math.pi * cs * lam ** 3 * k ** 4
    amp = (1 / (1 + 30 * k) + 0.25 * torch.exp(-60 * k ** 2) * torch.sin(chi + math.asin(0.1)) ** 2
           + hump * 0.06 * torch.exp(-0.5 * ((k - 1 / 7.3) / 0.012) ** 2))
    return torch.fft.irfft2(torch.fft.rfft2(torch.randn(n, n, generator=g)) * amp, s=(n, n)), apix


def test_ctf_fit_ignores_a_non_ctf_peak(monkeypatch):
    """EMPIAR-10526: half of the micrographs fitted ~2,600 A whatever their defocus (3.5 um under or close to focus):
    with the envelope free in sign, -CTF^2 of 2,614 A (first zero at 7.2 A) fitted the 7.3 A peak better than the
    true rings. On such a synthetic spectrum the old search (free envelope, degree-4 background only) reproduces the
    2,614 A fit; the search as it is (envelope >= 0, higher background degrees for a fit with few rings) finds the
    true 35,000 A."""
    opt = Optics(300.0, 2.7, 0.1)
    mic, apix = _hump_micrograph(35000.0, 2.0)
    mic = mic.to(gpu.default())
    fit = pp.estimate_ctf(mic, apix, opt)
    assert abs(0.5 * (fit.defocus_u + fit.defocus_v) / 35000.0 - 1) < 0.02, fit
    monkeypatch.setattr(pp, "CTF_ENVELOPE", "free")
    fit = pp.estimate_ctf(mic, apix, opt, search_deg=4)
    assert 0.5 * (fit.defocus_u + fit.defocus_v) < 4000, fit


@pytest.mark.parametrize("df", [1500.0, 2000.0])
def test_ctf_near_focus_keeps_its_fit(df):
    """Close to focus (< 3 Thon rings in the band, so the higher background degrees are searched too) with clean rings
    and no other peak: a retry at another defocus must not replace the degree-4 fit unless more of its decoy-tested
    ring windows hold (without a phase shift; phase-plate fits near focus: tests/test_phase_plate_ctf.py)."""
    opt = Optics(300.0, 2.7, 0.1)
    mic, apix = _hump_micrograph(df, 0.0)
    mic = mic.to(gpu.default())
    fit = pp.estimate_ctf(mic, apix, opt)
    first = pp.estimate_ctf(mic, apix, opt, search_deg=pp.CTF_SEARCH_DEGS[0])
    assert fit.rings < pp.CTF_MIN_RINGS                      # the retry ran
    assert fit.search_deg == pp.CTF_SEARCH_DEGS[0], fit
    assert (fit.defocus_u, fit.defocus_v) == (first.defocus_u, first.defocus_v)
    assert 0.5 * (fit.defocus_u + fit.defocus_v) < 2600, fit


def test_tiff_decode_threads(tmp_path):
    """Strip-per-row TIFF movies decode with two threads (tifffile's per-strip work holds the GIL), ones with few
    tiles with more; read_movie returns the frames either way."""
    tifffile = pytest.importorskip("tifffile")
    a = np.random.default_rng(0).poisson(1.0, (4, 300, 260)).astype(np.uint16)
    rows, tiles = str(tmp_path / "rows.tiff"), str(tmp_path / "tiles.tiff")
    tifffile.imwrite(rows, a, compression="zlib", rowsperstrip=1, photometric="minisblack")
    tifffile.imwrite(tiles, a, compression="zlib", tile=(64, 64), photometric="minisblack")
    with tifffile.TiffFile(rows) as tf:
        assert pp.tiff_workers(tf) == 2
    with tifffile.TiffFile(tiles) as tf:
        assert pp.tiff_workers(tf) > 2
    for f in (rows, tiles):
        assert np.array_equal(pp.read_movie(f), a)


def test_ice_thickness_estimators():
    """Water ring: Poisson counts (white shot noise) plus a Gaussian band of power at 3.7 A whose height over the
    background is known; ice_ring recovers it (%), 0 without the ring and None when Nyquist misses the flanks.
    Exposure: counts per A^2 of a summed micrograph, None for a normalised one. relative_thickness: mfp ln(I_ref / I)."""
    dev, b, apix = gpu.default(), 2048, 1.0
    g = torch.Generator(device=dev).manual_seed(0)
    lam = 30.0                                                        # counts per pixel
    noise = torch.poisson(torch.full((b, b), lam, device=dev), generator=g)
    ky, kx = pp._grid(b, b, apix, dev)
    k = torch.sqrt(ky ** 2 + kx ** 2)
    out = {}
    for h in (0.0, 0.08):                                             # ring power 8 % over the shot noise
        amp = torch.sqrt(1 + h * torch.exp(-0.5 * ((k - 1 / 3.7) / 0.006) ** 2))
        img = torch.fft.irfft2(torch.fft.rfft2(noise - lam) * amp, s=(b, b)) + lam
        power = pp.power_spectrum(img, apix, 512)
        out[h] = pp.ice_ring(power, apix)
        assert out[h] == pp.ice_ring(power.cpu(), apix)
    assert abs(out[0.0]) < 0.5, out
    expect = 100 * 0.08 * float(np.mean([math.exp(-0.5 * ((1 / d - 1 / 3.7) / 0.006) ** 2)
                                         for d in np.linspace(3.5, 3.9, 400)]))     # band mean of the bump
    assert abs(out[0.08] - expect) < 1.0, (out, expect)
    assert pp.ice_ring(pp.power_spectrum(noise, 1.6, 512), 1.6) is None                 # Nyquist 3.2 A
    assert abs(pp.exposure(noise, 0.8) - lam / 0.64) < 0.1
    assert pp.exposure(noise - noise.mean(), 0.8) is None
    e = np.r_[np.full(20, 40.0), 40 * np.exp(-np.r_[0.1, 0.2]), np.nan]
    t = pp.relative_thickness(e, 2000.0)
    assert np.allclose(t[:20], 0) and np.allclose(t[20:22], [200, 400]) and np.isnan(t[22])
    assert np.isnan(pp.relative_thickness(e, 0)).all()


def test_ctf_fit_ignores_sharp_peaks():
    """Sharp spectrum peaks that are no Thon rings (filament layer lines, crystalline ice spots) are flagged by
    spot_mask, the rings are not, and the CTF fit recovers the rings' defocus beside strong peaks."""
    dev, b, apix = gpu.default(), 2048, 1.3
    optics = Optics(300, 2.7, 0.1)
    du, dv, ang = 15400.0, 14900.0, 35.0
    fy, fx = freqs(b, dev)
    from celeris.engine import ctf_2d
    c = ctf_2d(torch.tensor([[du, dv, ang, 0.0, 0.0, 1.0]], device=dev), optics, fy, fx, b * apix)[0]
    k = torch.sqrt((fy[:, None] / (b * apix)) ** 2 + (fx[None] / (b * apix)) ** 2)
    g = torch.Generator(device=dev).manual_seed(1)
    sig = torch.fft.rfft2(torch.randn(b, b, generator=g, device=dev)) * c * torch.exp(-60 * k ** 2)
    noise = torch.fft.rfft2(torch.randn(b, b, generator=g, device=dev)) * (0.6 + 0.4 * torch.exp(-200 * k ** 2))
    peaks = torch.zeros_like(k)
    idx = torch.randint(40, 400, (2, 60), generator=g, device=dev)       # 60 sharp peaks between ~67 and ~7 A
    peaks[idx[0], idx[1]] = 400.0
    mic = torch.fft.irfft2(sig + noise, s=(b, b))
    spiky = torch.fft.irfft2(sig + noise + peaks * b, s=(b, b))
    t = 512
    ft, xt = freqs(t, dev)
    kt = torch.sqrt(ft[:, None] ** 2 + xt[None] ** 2) / (t * apix)
    clean = pp.spot_mask(pp.power_spectrum(mic, apix, t).sqrt(), kt)
    assert float(clean.float().mean()) < 0.005, float(clean.float().mean())        # Thon rings stay
    hit = pp.spot_mask(pp.power_spectrum(spiky, apix, t).sqrt(), kt)
    assert float(hit.float().mean()) > float(clean.float().mean()) + 0.002
    fit = pp.estimate_ctf(spiky, apix, optics)
    assert abs(0.5 * (fit.defocus_u + fit.defocus_v - du - dv)) < 150, fit
    assert abs(abs(fit.defocus_u - fit.defocus_v) - (du - dv)) < 400, fit
    assert type(fit.fit_res_a) is float, type(fit.fit_res_a)             # written to JSON statistics


def test_patch_ctf_implausible_tilt_not_measured():
    """A plane steeper than MAX_TILT_DEG is not believed: not significant, not plausible (MotionCtf then reports no
    tilt and never gives it to particles)."""
    dev = gpu.default()
    du, dv, ang = 15400.0, 14900.0, 35.0
    mic, optics, apix = _tiled_micrograph(dev, du, dv, ang, 0.08, -0.06)
    fit = pp.CTFFit(du, dv, ang, 4.0, 0.0, {})
    pz = pp.patch_defocus(mic, apix, optics, fit, grid=3, max_tilt_deg=3.0)
    assert not pz["plausible"] and not pz["significant"], pz


def test_ctf_stats_record_the_estimator():
    """Each micrograph's Stats say which CTF search made its fit (CTF fits are not versioned per job: a resumed or
    Live job fits its later micrographs with the current search)."""
    from types import SimpleNamespace
    from celeris.pipeline import _ctf_stats
    fit = pp.CTFFit(20000.0, 19000.0, 10.0, 4.5, 0.5, {}, rings=20.0, search_deg=6)
    st = _ctf_stats(fit, SimpleNamespace(regions=None, exposure=None))
    assert st["ctf_search"] == pp.CTF_SEARCH_VERSION and st["ctf_search_deg"] == 6


def test_ctf_fit_without_a_ring_window_is_flagged_not_dropped():
    """A fit none of whose decoy-tested ring windows holds (lead 0: a 2 x alias of a defocus outside the search range,
    or a fit near focus) is untrusted, code "no_window", which Curate's drop_failed_ctf keeps."""
    from celeris.pipeline import FAILED_DROPPED, ctf_failed_code, ctf_fit_failed
    fit = pp.CTFFit(24000.0, 23500.0, 10.0, 19.5, 0.5, {"lead": 0}, rings=18.0)
    why = ctf_fit_failed(fit, 30.0, (20000.0, 40000.0))
    assert ctf_failed_code(why) == "no_window" and "no_window" not in FAILED_DROPPED
    fit.profile["lead"] = 3
    assert ctf_fit_failed(fit, 30.0, (20000.0, 40000.0)) == ""
    assert ctf_fit_failed(pp.CTFFit(24000.0, 23500.0, 10.0, 19.5, 0.5, {}, rings=18.0), 30.0, (20000.0, 40000.0)) == ""
