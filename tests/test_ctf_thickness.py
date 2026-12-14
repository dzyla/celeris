# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sample tilt and thickness bound from the CTF (ctfthick.py): the thick-sample CTF (its first node, the limit of a
thin sample), the tilt of a defocus plane, and the fit on simulated micrographs of known thickness, defocus and tilt - Gaussian noise shaped by background + envelope x CTF_t^2, made block by block at the local defocus of a
tilted plane. CPU or GPU, ~1 min on a CPU.

    pytest -q tests/test_ctf_thickness.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import ctfthick, preprocess as pp
from celeris.engine import Optics, freqs

APIX = 1.5
OPT = Optics(300.0, 2.7, 0.07)


def _model(block, apix, df, t_a, bfac=60.0):
    fy, fx = freqs(block, "cpu")
    box_a = block * apix
    k = torch.sqrt((fy[:, None] / box_a) ** 2 + (fx[None, :] / box_a) ** 2)
    c2 = pp._ctf2(torch.tensor([df]), torch.tensor([df]), torch.tensor([0.0]), OPT, fy, fx, box_a)[0]
    ct = ctfthick.thick_ctf2(c2.flatten()[None], (k ** 2).flatten(), torch.tensor([float(t_a)]), OPT.wavelength)[0]
    env = torch.exp(-bfac * k ** 2 / 4)
    bg = 0.3 + 0.7 / (1 + (k / 0.04) ** 2)
    return bg + 2.0 * env * ct.view_as(k)


def _micrograph(n=3072, df=30000.0, t_a=2000.0, slope=(0.0, 0.0), block=256, seed=0):
    """n x n px: blocks of `block` px, each Gaussian noise whose spectrum is the model at the plane's defocus there
    (df + sx x + sy y, x / y in A from the centre)."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros(n, n)
    for by in range(n // block):
        for bx in range(n // block):
            x = ((bx + 0.5) * block - n / 2) * APIX
            y = ((by + 0.5) * block - n / 2) * APIX
            d = df + slope[0] * x + slope[1] * y
            w = torch.fft.rfft2(torch.randn(block, block, generator=g))
            out[by * block:(by + 1) * block, bx * block:(bx + 1) * block] = torch.fft.irfft2(
                w * _model(block, APIX, d, t_a).sqrt(), s=(block, block))
    return out


def test_thick_ctf_limits_and_node():
    k2 = torch.linspace(0, 0.06, 200)
    c2 = torch.rand(1, 200)
    assert torch.allclose(ctfthick.thick_ctf2(c2, k2, torch.tensor([1e-6]), OPT.wavelength), c2, atol=1e-6)
    # at the first node the rings vanish: CTF_t^2 = 1/2 whatever the thin CTF
    t = 2000.0
    node = ctfthick.first_node_a(t, OPT.wavelength)
    kn2 = torch.tensor([1 / node ** 2])
    for c in (0.0, 0.3, 1.0):
        assert float(ctfthick.thick_ctf2(torch.tensor([[c]]), kn2, torch.tensor([t]), OPT.wavelength)) == \
            pytest.approx(0.5, abs=1e-5)
    assert node == pytest.approx(math.sqrt(OPT.wavelength * t))


def test_tilt_from_plane():
    a = math.tan(math.radians(20.0))
    r = ctfthick.tilt_from_plane((0.0, a * math.cos(math.radians(30)), a * math.sin(math.radians(30))))
    assert r["tilt_deg"] == pytest.approx(20.0) and r["gradient_deg"] == pytest.approx(30.0)
    assert r["axis_deg"] == pytest.approx(120.0)


@pytest.mark.parametrize("t_a", [1500.0, 2500.0])
def test_thickness_of_a_flat_sample(t_a):
    mic = _micrograph(t_a=t_a, seed=int(t_a))
    fit = pp.estimate_ctf(mic, APIX, OPT, res_lo=30.0, res_hi=5.0, df_range=(5000.0, 60000.0))
    assert 0.5 * (fit.defocus_u + fit.defocus_v) == pytest.approx(30000.0, rel=0.02)
    m = ctfthick.measure(mic, APIX, OPT, fit, res_lo=20.0, res_hi=3.5)
    assert m["measured"] and m["gain"] > ctfthick.MIN_GAIN and m["node_seen"]
    assert m["thickness_a"] == pytest.approx(t_a, rel=0.1)
    assert not m["tilt_significant"] or m["tilt_deg"] < 2.0


def test_tilt_and_thickness_of_a_tilted_sample():
    tilt, grad = 12.0, 40.0                                                  # deg; direction of growing underfocus
    s = math.tan(math.radians(tilt))
    mic = _micrograph(n=4096, t_a=2000.0, slope=(s * math.cos(math.radians(grad)), s * math.sin(math.radians(grad))),
                      seed=3)
    fit = pp.estimate_ctf(mic, APIX, OPT, res_lo=30.0, res_hi=5.0, df_range=(5000.0, 60000.0))
    m = ctfthick.measure(mic, APIX, OPT, fit, res_lo=20.0, res_hi=3.5)
    assert m["tilt_significant"]
    assert m["tilt_deg"] == pytest.approx(tilt, abs=1.0)
    assert abs((m["gradient_deg"] - grad + 180) % 360 - 180) < 5.0
    assert m["thickness_a"] == pytest.approx(2000.0, rel=0.15)
    flat = ctfthick.fit_thickness(pp.power_spectrum(mic, APIX, 512), APIX, OPT, fit.defocus_u, fit.defocus_v,
                                  fit.angle, 20.0, 3.5)
    assert m["score"] > flat["score"]                                         # the tilt-corrected spectrum fits better


def test_summary_reports_tilt_and_an_upper_bound(monkeypatch):
    """By default the summary is the tilt and the thickness as an upper bound; the fitted thickness as a reading only
    with the research switch (CELERIS_THICKNESS_FIT)."""
    import json
    monkeypatch.delenv("CELERIS_THICKNESS_FIT", raising=False)
    m = dict(thickness_a=1234.5, thickness_normal_a=1200.0, measured=True, node_seen=True, gain=0.02, first_node_a=4.9,
             tilt_deg=5.0, axis_deg=10.0, gradient_deg=100.0, tilt_significant=True, band_a=(20.0, 4.0))
    s = ctfthick.summary(m)
    assert s["thickness_max_nm"] == 123.5 and s["thickness_normal_max_nm"] == 120.0 and s["thickness"] == "upper bound"
    assert s["tilt_deg"] == 5.0 and s["axis_deg"] == 10.0 and "research" not in s and "thickness_nm" not in s
    assert json.loads(json.dumps(s)) == s
    assert ctfthick.summary(dict(m, measured=False))["thickness_max_nm"] is None
    monkeypatch.setenv("CELERIS_THICKNESS_FIT", "1")
    r = ctfthick.summary(m)["research"]
    assert r["thickness_nm"] == 123.5 and r["kind"] == "measured"
    assert ctfthick.summary(dict(m, node_seen=False))["research"]["kind"] == "upper bound"


def test_wired_into_the_ctf_fit_and_its_refit(monkeypatch):
    """MotionCtf / RefitCtf / TomoMotionCtf settings, the micrograph's stats and the refit's replaced keys."""
    from celeris import ctfrefit, pipeline as pl
    from celeris.tomo_preprocess import TomoMotionCtfSettings
    monkeypatch.delenv("CELERIS_THICKNESS_FIT", raising=False)
    assert pl.MotionSettings(apix=1.0).sample_tilt is False and TomoMotionCtfSettings().sample_tilt is False
    assert "sample_tilt" in ctfrefit.RefitCtfSettings.__dataclass_fields__
    assert {"ctf_sample", "ctf_thickness_max_nm"} <= set(ctfrefit.CTF_KEYS)
    fit = pp.CTFFit(20000.0, 19000.0, 10.0, 6.0, 0.3, {})
    fit.thickness = ctfthick.summary(dict(thickness_a=2000.0, thickness_normal_a=1950.0, measured=True,
                                          node_seen=False, gain=0.01, first_node_a=6.3, tilt_deg=13.0, axis_deg=5.0,
                                          gradient_deg=95.0, tilt_significant=True, band_a=(20.0, 4.0)))

    class Mic:
        exposure, regions = None, None
    st = pl._ctf_stats(fit, Mic())
    assert st["ctf_thickness_max_nm"] == 200.0 and st["ctf_sample"]["thickness"] == "upper bound"
    assert st["ctf_sample"]["tilt_deg"] == 13.0
