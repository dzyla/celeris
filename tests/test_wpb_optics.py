# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""optics.py on simulated particles with known optics: the staged fits recover beam tilt, trefoil, a spherical
aberration error and anisotropic magnification; the image correction undoes them; exposure groups from metadata."""
import json
import math

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import optics as op
from celeris.engine import Optics

B, APIX = 64, 1.2
OPTICS = Optics(300, 2.7, 0.1)


def _atoms(n=500, seed=3):
    """A map with high-resolution detail: small Gaussians (sigma 0.8 px) in a sphere."""
    g = np.random.default_rng(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4 * n, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:n] * 20
    for cx, cy, cz in pts:
        v += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 0.8 ** 2))
    return v


def _mag(eps, phi_deg, scale=0.0):
    phi = math.radians(phi_deg)
    R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    return (1 + scale) * R @ np.diag([1 + eps, 1 - eps]) @ R.T


def _truth(s_max):
    lam, cs = OPTICS.wavelength, OPTICS.cs_mm * 1e7
    tau = np.array([0.4, -0.25]) * 1e-3                               # beam tilt (rad)
    coma = 2 * math.pi * cs * lam ** 2 * s_max ** 3
    odd = [0.0, 0.0, coma * tau[0], coma * tau[1], 0.3, -0.2]
    even = [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.25, 0.0]
    return op.OpticsFit(mag=_mag(0.004, 30).tolist(), odd=[odd], even=even, s_max=s_max), tau * 1e3


@pytest.fixture(scope="module")
def sim():
    dev = gpu.default()
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    n = 3000
    vols = []
    vol = _atoms().to(dev)
    for _ in range(2):
        V = ab.Volume(B, dev)
        V.set_real(vol)
        vols.append(V)
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360).to(dev)
    t = (torch.rand(n, 2, generator=g) - 0.5).to(dev) * 2 * APIX
    df = 8000 + 12000 * torch.rand(n, generator=g)
    ctfp = torch.stack([df + 200, df - 200, torch.full((n,), 30.0), torch.zeros(n), torch.zeros(n), torch.ones(n)], 1).to(dev)
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= box_a / 30) & (kr <= box_a / (2.2 * APIX))
    full = torch.ones_like(band)
    d0 = op.Particles(None, A, t, torch.arange(n) % 2, ctfp, torch.zeros(n, dtype=torch.long), vols, full, box_a, OPTICS)
    s_max = float(kr[band].max()) / box_a                              # the band's: what the fit's coefficients refer to
    truth, tau = _truth(s_max)
    # clean spectra on the whole grid under the true optics: the fit sees them on the band
    d0.fetch = lambda r: torch.zeros((len(r), B, B // 2 + 1), dtype=torch.complex64, device=dev)
    clean = []
    for i in range(0, n, 256):
        j = min(i + 256, n)
        _, m = d0.model(i, j, truth)
        clean.append(m)
    clean = torch.cat(clean)
    sig = float(clean.abs().pow(2).mean().sqrt())
    noise = torch.complex(torch.randn(clean.shape, generator=g), torch.randn(clean.shape, generator=g)).to(dev)
    data = torch.zeros((n, B, B // 2 + 1), dtype=torch.complex64, device=dev)
    data[:, full] = clean + 0.7 * sig * noise
    d = op.Particles(lambda r: data[r.to(dev)], A, t, torch.arange(n) % 2, ctfp, torch.zeros(n, dtype=torch.long), vols,
                     band, box_a, OPTICS)
    return d, truth, tau, data, clean


def test_staged_fit_recovers_optics(sim):
    d, truth, tau, _, _ = sim
    fit = op.refine_optics(d, ("odd", "even", "mag", "odd"), log=lambda *a: None)
    assert np.allclose(fit.beam_tilt_mrad[0], tau, atol=0.05), (fit.beam_tilt_mrad, tau)
    assert np.allclose(fit.odd[0][4:], truth.odd[0][4:], atol=0.05), fit.odd
    assert abs(fit.even[3] - truth.even[3]) < 0.1 and abs(fit.even[6] - truth.even[6]) < 0.1, fit.even
    assert np.allclose(fit.mag, truth.mag, atol=4e-4), (fit.mag, truth.mag)
    assert abs(fit.anisotropy_pct - 0.8) < 0.08, fit.anisotropy_pct
    assert fit.score[list(fit.score)[-1]] > fit.score["start"]


def test_aberration_report(sim):
    """Every aberration reported, also what a job did not fit (measure_all): the planted values in the physical units
    and each term's gain positive where one is planted; the fit in hand stays as it was."""
    d, truth, tau, _, _ = sim
    fit = op.refine_optics(d, ("odd", "mag", "odd"), log=lambda *a: None)
    even = list(fit.even)
    m = op.measure_all(d, fit, nuisance=False)
    assert fit.even == even and m.even != even
    r = op.aberration_report(d, m, dict(tilt=True), fitted=fit)
    g = r["groups"][0]
    assert np.allclose([g["tilt_x_mrad"], g["tilt_y_mrad"]], tau, atol=0.06) and g["tilt_gain_pct"] > 0
    assert abs(g["trefoil_rad"] - float(np.hypot(*truth.odd[0][4:]))) < 0.1
    assert r["tetrafoil"]["gain_pct"] > 0 and abs(r["tetrafoil"]["rad"] - float(np.hypot(*truth.even[6:8]))) < 0.15
    assert abs(r["magnification"]["anisotropy_pct"] - 0.8) < 0.1 and r["magnification"]["gain_pct"] > 0
    json.dumps(r)
    maps = op.phase_maps(d, m)
    assert maps["odd"].shape == maps["even_fit"].shape == (81, 81) and np.isfinite(maps["odd"]).any()
    assert np.isnan(maps["odd"][0, 0])                 # (the corner: outside the band)
    ok = np.isfinite(maps["even"]) & np.isfinite(maps["even_fit"])
    d_ = np.angle(np.exp(1j * (maps["even"][ok] - maps["even_fit"][ok])))
    assert np.median(np.abs(d_)) < 1.0                 # the fit follows what was measured


def test_no_optics_fits_nothing(sim):
    """Particles without aberrations or distortion (the model's own projections plus noise): the fit stays at zero."""
    d, truth, _, data, _ = sim
    dev = data.device
    clean_d = op.Particles(None, d.A, d.t, d.half, d.ctfp, d.group, d.vols, d.band, d.box_a, OPTICS)
    store = torch.zeros_like(data)
    clean_d.fetch = lambda r: store[r.to(dev)]
    g = torch.Generator().manual_seed(9)
    for i in range(0, d.N, 256):
        j = min(i + 256, d.N)
        _, m = clean_d.model(i, j, None)
        nz = torch.complex(torch.randn(m.shape, generator=g), torch.randn(m.shape, generator=g)).to(dev)
        store[i:j][:, d.band] = m + 0.7 * float(m.abs().pow(2).mean().sqrt()) * nz
    fit = op.refine_optics(clean_d, ("odd", "even", "mag", "odd"), log=lambda *a: None)
    assert np.abs(fit.beam_tilt_mrad[0]).max() < 0.03, fit.beam_tilt_mrad
    assert fit.anisotropy_pct < 0.05 and abs(fit.scale_pct) < 0.05, (fit.anisotropy_pct, fit.scale_pct)


def test_cs_zero_reports_beam_tilt_as_not_measurable():
    """A Cs-corrected microscope (Cs 0): a beam tilt makes no coma (2 pi Cs lambda^2 s^3 tau), so the fitted coma terms
    give no tilt in mrad. describe divided by Cs (ZeroDivisionError with fit_beam_tilt on by default), and so did the
    RELION export of the tilt."""
    from celeris import export
    o = Optics(300, 0.0, 0.1)
    fit = op.OpticsFit(mag=[[1.0, 0.0], [0.0, 1.0]], odd=[[0.0, 0.0, 0.3, -0.2, 0.1, 0.0]], even=[0.0] * 8, s_max=0.3,
                        score=dict(start=1.0, odd=1.01))
    op.describe(fit, o)
    assert fit.beam_tilt_mrad == [] and abs(fit.trefoil_rad[0] - 0.1) < 1e-9
    assert "not measurable" in op.summary_line(fit)
    tx, ty, _, _ = export.relion_odd_values(fit, 0, o)
    assert (tx, ty) == (0.0, 0.0)
    fit2 = op.describe(op.OpticsFit(mag=fit.mag, odd=fit.odd, even=fit.even, s_max=0.3), Optics(300, 2.7, 0.1))
    assert len(fit2.beam_tilt_mrad) == 1 and fit2.beam_tilt_mrad[0][0] != 0       # Cs 2.7: as before


def test_correct_images_undoes_optics():
    """Images made under odd aberrations and a magnification, corrected, match the images of the undistorted
    projection under the transformed CTF (a small defocus: the image stays in the box, as the correction - a
    resampling of the box - assumes; real particles' delocalised signal beyond the box is lost either way)."""
    dev = gpu.default()
    V = ab.Volume(B, dev)
    V.set_real(_atoms(200).to(dev))
    A = ab.euler_to_matrix(torch.tensor([10.0, 70.0]), torch.tensor([40.0, 100.0]), torch.tensor([5.0, -60.0])).to(dev)
    box_a = B * APIX
    fit = op.OpticsFit(mag=_mag(0.004, 30, 0.001).tolist(), odd=[[0.0, 0.0, 0.8, -0.5, 0.4, 0.3]], even=[0.0] * 8,
                       s_max=1 / (2.5 * APIX))
    p = torch.tensor([[600.0, 400.0, 30.0, 0.0, 0.0, 1.0]] * 2, device=dev)
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kx, ky = fx[None, :].expand(B, -1).reshape(-1), fy[:, None].expand(-1, B // 2 + 1).reshape(-1)
    s = torch.sqrt(kx ** 2 + ky ** 2) / box_a
    u, th = s / fit.s_max, torch.atan2(ky, kx)
    V.mag = torch.tensor(fit.mag, device=dev)
    Pm = V.project(A).reshape(2, -1)
    V.mag = None
    P0 = V.project(A).reshape(2, -1)
    chi, env = op.ctf_phase(p, OPTICS, kx, ky, box_a)
    X = (Pm * torch.sin(chi) * torch.exp(1j * fit.odd_phase(u, th, 0, applied=True))).reshape(2, B, -1)
    img = torch.fft.irfft2(X, s=(B, B), norm="forward")
    du, dv, an = op.transform_defocus(p[:, 0].cpu().numpy(), p[:, 1].cpu().numpy(), p[:, 2].cpu().numpy(), fit.mag)
    p2 = p.clone()
    p2[:, 0], p2[:, 1], p2[:, 2] = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (du, dv, an))
    chi2, _ = op.ctf_phase(p2, OPTICS, kx, ky, box_a)
    want = torch.fft.irfft2((P0 * torch.sin(chi2)).reshape(2, B, -1), s=(B, B), norm="forward")
    got = op.correct_images(img, fit, box_a)
    r = torch.arange(B, device=dev) - B // 2
    inside = (r[:, None] ** 2 + r[None, :] ** 2) < (0.4 * B) ** 2
    err = float((got - want)[:, inside].norm() / want[:, inside].norm())
    before = float((img - want)[:, inside].norm() / want[:, inside].norm())
    assert err < 0.02 and err < 0.1 * before, (err, before)


def test_transform_defocus_is_the_ctf_at_the_moved_frequency():
    M = _mag(0.005, 50, 0.002)
    du, dv, an = 15000.0, 12000.0, 70.0
    du2, dv2, an2 = op.transform_defocus(du, dv, an, M)
    Mi = np.linalg.inv(M)
    th = np.linspace(0, np.pi, 50)
    k = np.stack([np.cos(th), np.sin(th)])
    km = Mi @ k
    df = lambda u_, v_, a_, kk: (0.5 * (u_ + v_) + 0.5 * (u_ - v_) * np.cos(2 * (np.arctan2(kk[1], kk[0]) - np.radians(a_)))) \
        * (kk ** 2).sum(0)
    assert np.allclose(df(du2, dv2, an2, k), df(du, dv, an, km), rtol=1e-6)
    assert abs(an2 - an) < 5 and du2 > dv2


def test_exposure_groups_from_metadata(tmp_path):
    shifts = [(-2.0, 0.0), (0.0, 0.0), (2.0, 0.0)]
    paths = []
    g = np.random.default_rng(0)
    for i in range(30):
        x, y = shifts[i % 3]
        p = tmp_path / f"mov_{i:03d}.tif"
        p.write_bytes(b"")
        if i < 15:      # SerialEM
            (tmp_path / f"mov_{i:03d}.tif.mdoc").write_text(
                f"PixelSpacing = 1.0\nImageShift = {x + g.normal(0, 0.02):.4f} {y + g.normal(0, 0.02):.4f}\n", encoding="utf-8")
        else:           # EPU
            (tmp_path / f"mov_{i:03d}.xml").write_text(
                f"<a><BeamShift><a:_x>{x + g.normal(0, 0.02):.4f}</a:_x><a:_y>{y:.4f}</a:_y></BeamShift></a>", encoding="utf-8")
        paths.append(str(p))
    lab = op.assign_exposure_groups(paths)
    assert len(np.unique(lab)) == 3
    for q in range(3):
        assert len(np.unique(lab[q::3])) == 1
    assert (op.assign_exposure_groups([str(tmp_path / "none.tif")] * 3) == 0).all()
