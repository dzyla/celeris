# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The cheap steps of movies -> map and tilt series -> STA over corners of what public data sets have (a sample of 300
EMPIAR entries and their EMDB entries: pixel sizes 0.33 - 7.8 A, 300 / 200 / 120 / 1000 kV, Cs 0 - 2.7 mm, nominal
defocus up to 20 um (tomography), K3 5760 x 4092 in either orientation, odd image sizes, EER with 50 - 16,384 hardware
frames, dose-symmetric and bidirectional tilt schemes). Each case has a known answer: simulated spectra with a known
CTF, files with known frames, box and dose arithmetic. CPU, ~40 s.

    pytest -q tests/test_unusual_inputs.py
"""
import math

import mrcfile
import numpy as np
import pytest
import tifffile
import torch

from celeris import abinitio, picking as pk, pipeline as pl, preprocess as pp, tomo_io, tomo_reconstruct as tr
from celeris.engine import Optics
from test_wpc_eer import write_eer


# ------------------------------------------------------------------------------------- CTF fit on simulated spectra
def _micrograph(seed, apix, kv, cs, defocus, ny=1024, nx=1024, astig=300.0, angle=30.0, q0=0.1, bfac=60.0):
    g = np.random.default_rng(seed)
    ky = np.fft.fftfreq(ny, apix)[:, None]
    kx = np.fft.rfftfreq(nx, apix)[None, :]
    k2 = kx ** 2 + ky ** 2
    lam = Optics(kv, cs, q0).wavelength
    th = np.arctan2(ky + 0 * kx, kx + 0 * ky)
    df = defocus + 0.5 * astig * np.cos(2 * (th - math.radians(angle)))
    chi = math.pi * lam * df * k2 - 0.5 * math.pi * cs * 1e7 * lam ** 3 * k2 ** 2
    c = -np.sin(chi + math.atan(q0 / math.sqrt(1 - q0 ** 2)))
    s = np.fft.irfft2(np.fft.rfft2(g.normal(size=(ny, nx))) * c * np.exp(-bfac * k2 / 4), s=(ny, nx))
    img = g.normal(size=(ny, nx)) + math.sqrt(0.4) * s / s.std()
    return torch.tensor(img, dtype=torch.float32)


@pytest.mark.parametrize("apix,kv,cs,defocus,rng,shape", [
    (0.5, 300.0, 2.7, 8000.0, (1000.0, 50000.0), (1024, 1024)),     # super-resolution-like pixel
    (0.33, 300.0, 2.7, 15000.0, (1000.0, 50000.0), (1024, 1024)),   # the finest pixel of the sample
    (1.0, 300.0, 2.7, 3000.0, (1000.0, 50000.0), (1024, 1024)),     # near focus (0.3 um)
    (1.0, 300.0, 2.7, 15000.0, (1000.0, 50000.0), (1023, 1537)),    # odd, rectangular
    (1.0, 200.0, 2.7, 40000.0, (1000.0, 50000.0), (1024, 1024)),    # 200 kV, 4 um
    (1.0, 300.0, 0.0, 15000.0, (1000.0, 50000.0), (1024, 1024)),    # Cs-corrected
    (2.5, 300.0, 2.7, 20000.0, (1000.0, 50000.0), (1024, 1024)),    # coarse pixel (binned)
    (4.0, 120.0, 2.0, 20000.0, (1000.0, 50000.0), (1024, 1024)),    # 120 kV, stain-like pixel
    (2.0, 300.0, 2.7, 100000.0, (5000.0, 120000.0), (1024, 1024)),  # 10 um (tomography's nominal), range widened
])
def test_ctf_fit_corners(apix, kv, cs, defocus, rng, shape):
    mic = _micrograph(0, apix, kv, cs, defocus, *shape)
    opt = Optics(kv, cs, 0.1)
    fit = pp.estimate_ctf(mic, apix, opt, df_range=rng)
    d = 0.5 * (fit.defocus_u + fit.defocus_v)
    assert abs(d - defocus) < 0.02 * defocus, (d, fit.fit_res_a)
    assert abs((fit.defocus_u - fit.defocus_v) - 300.0) < 150.0
    assert pl.ctf_fit_failed(fit, 30.0, rng) == ""
    assert fit.fit_res_a < 15.0


@pytest.mark.parametrize("apix,defocus", [(0.5, 3000.0), (0.33, 10000.0)])
def test_fine_pixel_near_focus_fit_is_trusted(apix, defocus):
    # (was an expected failure, "bounds8": a right fit at 0.33 - 0.5 A/px and 0.3 - 1 um flagged no_window; it passes
    # on the CPU and the GPU since)
    rng = (1000.0, 50000.0)
    fit = pp.estimate_ctf(_micrograph(0, apix, 300.0, 2.7, defocus), apix, Optics(300.0, 2.7, 0.1), df_range=rng)
    assert abs(0.5 * (fit.defocus_u + fit.defocus_v) - defocus) < 0.02 * defocus     # (the fit itself is right)
    assert pl.ctf_fit_failed(fit, 30.0, rng) == ""


def test_ctf_true_defocus_beyond_the_range_is_flagged():
    # 8 um with the default 1 - 5 um search: never a trusted fit inside the range (a multiple of the true defocus fits
    # in range; it is flagged, kept as a warning)
    rng = (1000.0, 50000.0)
    fit = pp.estimate_ctf(_micrograph(1, 1.0, 300.0, 2.7, 80000.0), 1.0, Optics(300.0, 2.7, 0.1), df_range=rng)
    assert pl.ctf_fit_failed(fit, 30.0, rng) != ""


# --------------------------------------------------------------------------------------------------- movie readers
@pytest.mark.parametrize("ny,nx", [(23, 41), (41, 23), (24, 40)])
@pytest.mark.parametrize("fmt", ["tif", "mrc", "eer"])
def test_readers_keep_rows_and_columns(tmp_path, fmt, ny, nx):
    g = np.random.default_rng(ny * nx)
    if fmt == "eer":
        frames = [(np.sort(g.choice(ny * nx, 9, replace=False)), g.integers(0, 16, 9)) for _ in range(4)]
        p = str(tmp_path / "m.eer")
        write_eer(p, frames, (ny, nx))
        want = np.zeros((2, ny, nx), int)
        for i, (pos, _) in enumerate(frames):
            np.add.at(want[i // 2], (pos // nx, pos % nx), 1)
        got = pp.read_movie(p, eer_grouping=2)
    else:
        want = g.integers(0, 9, (3, ny, nx)).astype(np.uint8 if fmt == "tif" else np.int8)
        p = str(tmp_path / f"m.{fmt}")
        if fmt == "tif":
            tifffile.imwrite(p, want)
        else:
            with mrcfile.new(p) as m:
                m.set_data(want)
        got = pp.read_movie(p)
    assert got.shape == want.shape and np.array_equal(np.asarray(got, int), np.asarray(want, int))


@pytest.mark.parametrize("n,grouping", [(50, 40), (224, 40), (1113, 40), (16384, 40), (30, 40), (7, 1)])
def test_eer_fractions_hold_every_frame(n, grouping):
    e = pp.eer_fractions(n, grouping)
    assert e[0] == 0 and e[-1] == n and (np.diff(e) > 0).all()
    assert len(e) - 1 == max(1, round(n / grouping))
    assert np.diff(e).max() - np.diff(e).min() <= 1


def test_motion_correction_of_an_odd_rectangular_movie():
    g = np.random.default_rng(3)
    base = g.normal(size=(301, 453))
    fr = np.stack([np.roll(base, (0, k), (0, 1)) + 0.3 * g.normal(size=base.shape) for k in range(4)]).astype(np.float32)
    mic = pp.motion_correct(fr, None, 1.0, 1.0, align_apix=2.0, patches=0, device=torch.device("cpu"))
    ny, nx = mic.sum.shape
    assert abs(ny - 301) <= 1 and abs(nx - 453) <= 1 and torch.isfinite(mic.sum).all()


# -------------------------------------------------------------------------------------------------- dose weighting
@pytest.mark.parametrize("kv", [100.0, 120.0, 200.0, 300.0, 1000.0])
@pytest.mark.parametrize("n,dpf", [(1, 50.0), (40, 1.0), (1000, 0.04)])
def test_dose_weights_keep_the_noise_level(kv, n, dpf):
    k = torch.linspace(0.0, 0.5, 64)
    w = pp.dose_weights(n, dpf, k, kv=kv)
    assert torch.isfinite(w).all()
    assert torch.allclose((w ** 2).sum(0), torch.full_like(k, float(n)), rtol=1e-3)
    if n > 1:                                        # later frames weigh less at high frequency
        assert float(w[-1, -1]) <= float(w[0, -1])
    f = pp.exposure_voltage_factor(kv)                # beta^2(kv) / beta^2(300): rises with the voltage
    assert 0 < f and (f < 1.0 if kv < 300 else f >= 1.0) and pp.exposure_voltage_factor(kv + 1) > f


# --------------------------------------------------------------------------------------------------------- boxes
@pytest.mark.parametrize("apix", [0.33, 0.5, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("particle", [100.0, 250.0, 500.0])
def test_extract_box_holds_the_particle_and_its_ctf_spread(apix, particle):
    lam = Optics(300.0, 2.7, 0.1).wavelength
    s = pl.ExtractSettings(particle_a=particle)
    need = pk.box_for(particle, pl.BOX_DEFOCUS_A, max(s.box_res_a, 2 * apix), lam)
    if math.ceil(need / apix) > pl.EVEN_BOXES[-1]:
        with pytest.raises(ValueError, match="raw box"):
            pl.box_numbers(s, apix, lam)
        return
    b = pl.box_numbers(s, apix, lam)
    assert b["src_box"] % 2 == 0 and b["src_box"] * apix >= need
    assert b["src_box"] in pl.EVEN_BOXES and abs(b["out_apix"] - b["src_box"] * apix / b["box"]) < 1e-9


# ------------------------------------------------------------------------------------------------------- symmetry
@pytest.mark.parametrize("sym,n", [("C1", 1), ("C12", 12), ("D7", 14), ("T", 12), ("O", 24), ("I", 60), ("I1", 60),
                                   ("I3", 60), ("I4", 60)])
def test_point_groups(sym, n):
    ops = abinitio.symmetry_ops(sym)
    assert ops.shape == (n, 3, 3)
    eye = torch.eye(3, dtype=ops.dtype)
    assert torch.allclose(ops @ ops.transpose(1, 2), eye.expand_as(ops), atol=1e-5)
    assert torch.allclose(torch.linalg.det(ops), torch.ones(n, dtype=ops.dtype), atol=1e-5)


# ------------------------------------------------------------------------------------------------ tilt series
def _mdoc(tmp_path, order, dose=3.0, name="TS_1"):
    """An mdoc whose sections are in ZValue (stack) order = sorted by angle, acquired in `order` (DateTime)."""
    angles = sorted(order)
    lines = ["PixelSpacing = 2.0", "Voltage = 300", "", "[T =   TiltAxisAngle = -95.0  Binning = 1  SpotSize = 5]", ""]
    for z, a in enumerate(angles):
        t = order.index(a)
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", f"ExposureDose = {dose}", f"SubFramePath = {name}_{z}.tif",
                  "NumSubFrames = 8", f"DateTime = 16-Jul-24  {10 + t // 60:02d}:{t % 60:02d}:15", ""]
    p = tmp_path / f"{name}.mdoc"
    p.write_text("\n".join(lines), encoding="utf-8")
    return str(p)


SCHEMES = dict(
    dose_symmetric=[0, 3, -3, -6, 6, 9, -9, -12, 12, 15, -15],
    bidirectional=[0, 3, 6, 9, 12, -3, -6, -9, -12],
    unidirectional=[-60, -40, -20, 0, 20, 40, 60],
    lamella_pretilt=[10, 13, 7, 4, 16, 19, 1, -2, 22, 70, -50],     # about a 10 deg pretilt, wide ends
)


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_tilt_scheme_pre_exposure(tmp_path, scheme):
    order = SCHEMES[scheme]
    ser, cols = tomo_io.series_from_mdoc(_mdoc(tmp_path, order), apix=2.0)
    assert np.allclose(cols["tilt_deg"], order)                 # rows in acquisition order
    assert np.allclose(cols["pre_exposure"], 3.0 * np.arange(len(order)))
    assert ser["axis_deg"] == -95.0


@pytest.mark.parametrize("axis,turned", [(0.0, False), (85.0, True), (-95.0, True), (175.0, False), (-3.0, False),
                                         (93.0, True)])
@pytest.mark.parametrize("nx,ny", [(5760, 4092), (4092, 5760), (4096, 4096), (3838, 3710)])
def test_tomogram_field_follows_the_axis(axis, turned, nx, ny):
    fx, fy = tr.field_of_view(nx, ny, 2.0, np.full(41, axis))
    assert (fx, fy) == ((ny * 2.0, nx * 2.0) if turned else (nx * 2.0, ny * 2.0))
