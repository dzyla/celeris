# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TemplateMatch's template B-factor from each micrograph's own power spectrum (tm2d_search.envelope_bfactor,
TemplateMatchSettings.bfactor < 0): the envelope of the Thon rings relative to the template's own power, a defocus
offset and a specimen thickness fitted with it; the cascade's stage-cut rule read with the map as it is whatever the
template's B-factor (the search with it: tests/test_tm2d.py
test_template_bfactor_auto_is_recorded_and_the_stage_rule_reads_the_map_as_it_is)."""
import math

import numpy as np
import torch

from celeris import tm2d
from celeris.engine import Optics, ctf_2d

OPTICS = Optics(300.0, 2.7, 0.1)


def _blob_map(b=64, apix=1.75, n=600, seed=0):
    """Gaussian atoms (sigma 1 A) in an ellipsoid: power to beyond 4 A."""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(4 * n, 3)) * np.array([16.0, 13.0, 10.0])
    p = p[np.sum((p / [32.0, 26.0, 20.0]) ** 2, 1) < 1][:n]
    c = (torch.arange(b, dtype=torch.float32) - b // 2) * apix
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for q in p:
        v += torch.exp(-((x - q[0]) ** 2 + (y - q[1]) ** 2 + (z - q[2]) ** 2) / 2.0)
    return v


def _spectrum_mic(vol, apix_v, B, n=1600, apix=1.0, df=14000.0, ddf=0.0, amp=0.6, seed=1, blur_template=0.0,
                  thickness=0.0, nx=None):
    """A micrograph whose power spectrum is N(k) + amp T(k) exp(-B k^2 / 2) CTF^2(k) (T: the template's radial power,
    the CTF at df + ddf, averaged over a slab of `thickness` A), random phases."""
    g = torch.Generator().manual_seed(seed)
    nx = nx or n
    fy = torch.fft.fftfreq(n, d=apix)
    fx = torch.fft.rfftfreq(nx, d=apix)
    u = (fy[:, None] ** 2 + fx[None, :] ** 2).double()
    Tsh, dk = tm2d.template_power(vol.double(), apix_v)
    Tsh = Tsh * torch.exp(blur_template * (torch.arange(len(Tsh)) * dk) ** 2 / 2).double()   # the template's own blur
    kk = torch.sqrt(u) / dk
    j = kk.floor().long().clamp(0, len(Tsh) - 2)
    w = (kk - j).clamp(0, 1)
    T = (Tsh[j] * (1 - w) + Tsh[j + 1] * w)
    T = T / T[(u > 0.005) & (u < 0.02)].mean()
    rows = torch.tensor([[df + ddf, df + ddf, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    c2 = ctf_2d(rows, OPTICS, fy, fx, 1.0, bfactor=False)[0].double() ** 2
    if thickness:
        xi = math.pi * OPTICS.wavelength * thickness * u
        c2 = 0.5 * (1 - torch.where(xi > 0, torch.sin(xi) / xi.clamp_min(1e-12), torch.ones_like(xi)) * (1 - 2 * c2))
    N = 1.0 + 2.0 / (1.0 + u / 0.004)
    P = N + amp * T * torch.exp(-B * u / 2) * c2
    F = torch.sqrt(P / 2) * torch.complex(torch.randn(u.shape, generator=g, dtype=torch.float64),
                                          torch.randn(u.shape, generator=g, dtype=torch.float64))
    F[0, 0] = 0
    return torch.fft.irfft2(F, s=(n, nx)).float()


def _fit(mic, vol, apix_v, df=14000.0, res_a=3.5, optics=OPTICS):
    return tm2d.envelope_bfactor(mic, 1.0, apix_v, (df, df, 0.0, 0.0), optics, tm2d.template_power(vol, apix_v), res_a)


def test_envelope_bfactor_reads_the_rings_envelope_relative_to_the_template():
    """The B-factor of the rings' envelope over the template's own power is recovered (thin specimen, rings well above
    the background): 0, 80 and 160 within 15 A^2; a template already blurred by 60 reads 60 less; a CTF fit 300 A off
    is found and the B is read the same; a spectrum without rings gives 0 (the template as it is). (Faint rings read
    high: amplitude 0.6 x the background's, B 160 read 229 - the fit is a noisy one there, ring evidence dll 51.)"""
    vol = _blob_map()
    for B in (0.0, 80.0, 160.0):
        e = _fit(_spectrum_mic(vol, 1.75, B, amp=6.0), vol, 1.75)
        assert abs(e["fit"] - B) <= 15.0, (B, e)
        assert e["dll_rings"] > tm2d.ENV_MIN_DLL and e["b"] == max(0.0, e["fit"]), e
    e = _fit(_spectrum_mic(vol, 1.75, 120.0, amp=6.0, blur_template=60.0), vol, 1.75)
    assert abs(e["fit"] - 60.0) <= 15.0, e                  # (the template's power holds 60 of it)
    e = _fit(_spectrum_mic(vol, 1.75, 80.0, amp=6.0, ddf=300.0), vol, 1.75)
    assert e["ddf"] == 300.0 and abs(e["fit"] - 80.0) <= 15.0, e
    e = _fit(_spectrum_mic(vol, 1.75, 80.0, amp=0.0), vol, 1.75)
    assert e["b"] == 0.0 and e["dll_rings"] < tm2d.ENV_MIN_DLL, e


def test_envelope_bfactor_a_thick_specimen_and_no_sharpening():
    """Rings faded by a 150 nm slab (not by the particle's envelope) are not read as a large B: the thickness is
    found and the B stays near the particle's (here 40); a negative fit (the template blurrier than the data) gives
    0 - a template is never sharpened."""
    vol = _blob_map()
    mic = _spectrum_mic(vol, 1.75, 40.0, thickness=1500.0, amp=1.5)
    e = _fit(mic, vol, 1.75)
    assert e["t"] >= 1000.0 and e["fit"] <= 80.0, e
    e = _fit(_spectrum_mic(vol, 1.75, 20.0, blur_template=100.0), vol, 1.75)
    assert e["fit"] < 0 and e["b"] == 0.0, e



def test_envelope_bfactor_on_a_rectangular_image_phase_flipped_optics_and_a_blank_one():
    """A rectangular micrograph (1600 x 1100 px: the columns' frequency spacing is their own) reads the same B; optics
    of phase-flipped images still fit the physical CTF's rings (sign(CTF)^2 has none); a blank image gives 0, no NaN."""
    import dataclasses
    vol = _blob_map()
    mic = _spectrum_mic(vol, 1.75, 80.0, amp=6.0, nx=1100)
    e = _fit(mic, vol, 1.75)
    assert abs(e["fit"] - 80.0) <= 15.0 and e["ddf"] == 0.0, e
    e = _fit(_spectrum_mic(vol, 1.75, 80.0, amp=6.0), vol, 1.75, optics=dataclasses.replace(OPTICS, phase_flip=True))
    assert abs(e["fit"] - 80.0) <= 15.0, e
    e = _fit(torch.zeros(800, 800), vol, 1.75)
    assert e["b"] == 0.0 and e["fit"] is None, e


def test_the_automatic_template_bfactor_is_the_default_and_cites_the_thick_specimen_ctf():
    """bfactor -1 is the default (a setting coerce keeps); a job with it cites McMullan et al. 2015 (the thick specimen
    CTF its fit uses), one with a fixed B does not."""
    from celeris import citations as cit, jobspec
    assert tm2d.TemplateMatchSettings().bfactor == -1.0
    assert jobspec.coerce(tm2d.TemplateMatchSettings, {"bfactor": "-1"})["bfactor"] == -1.0
    assert "mcmullan2015" in cit.keys_for("TemplateMatch", {}) and "mcmullan2015" in cit.keys_for("TemplateMatch")
    assert "mcmullan2015" not in cit.keys_for("TemplateMatch", {"bfactor": 0}) + cit.keys_for("TemplateMatch",
                                                                                                {"bfactor": 80})


def test_the_near_miss_step_stops_when_the_gains_found_say_no_more_candidates_reach_the_threshold(monkeypatch):
    """Candidates below the threshold are searched nearest first, in blocks of 128, 512, ...: when the gains of those
    searched (all <= 0.3 here) are below every remaining candidate's distance to the threshold (>= 1) the step ends
    after the first block; with CELERIS_TM_NEAR_STOP 0 (or gains that would reach the rest) every candidate is searched."""
    import types
    monkeypatch.setattr(tm2d, "_NEAR_STOP", tm2d.NEAR_STOP)
    assert tm2d.near_block_ends(1000) == [128, 512, 1000] and tm2d.near_block_ends(50) == [50]
    assert tm2d.near_expected_left(np.array([0.1, 0.5, 2.0]), np.array([0.4, 1.0, 3.0])) == 1.0
    assert tm2d.near_expected_left(np.array([0.1, 1.0]), np.array([0.5])) == 0.5       # (0.5 is not below NEAR_STOP)
    rng = np.random.default_rng(0)
    thr, n = 7.0, 1000
    close = rng.permutation(n)[:100]                     # the 100 nearest the threshold, anywhere in the list
    is_close = np.isin(np.arange(n), close)
    z = np.where(is_close, thr - rng.uniform(0.0, 0.3, n), thr - rng.uniform(1.0, 2.0, n))
    gain = np.where(is_close, rng.uniform(0.0, 0.3, n), 0.0)
    calls = []

    def near_misses(wh, tm, band, yx, du, dv, angle):
        i = yx[:, 0]
        calls.append(len(i))
        return dict(z=z[i] + gain[i], yx=yx, A=torch.as_tensor(i, dtype=torch.float32)[:, None, None].expand(-1, 3, 3),
                    dz=torch.zeros(len(i)), cc=torch.zeros(len(i)), mean=torch.zeros(len(i)), std=torch.ones(len(i)))
    stub = types.SimpleNamespace(near_misses=near_misses)
    yc = np.stack([np.arange(n), np.zeros(n, int)], 1)
    nm0 = rng.permutation(n)

    def check(nm, rn):                                   # nearest first, each result with its own candidate
        assert np.all(np.diff(z[nm]) <= 0) and np.allclose(rn["z"], z[nm] + gain[nm])
        assert torch.equal(rn["A"][:, 0, 0], torch.as_tensor(nm, dtype=torch.float32))
    nm, rn = tm2d.Search._near_bounded(stub, None, None, None, yc, nm0, z, thr, 0.0, 0.0, 0.0)
    assert calls == [128] and len(nm) == 128 and set(nm) >= set(close), calls
    check(nm, rn)
    calls.clear()
    gain[close] = 2.5                                    # the first block's gains reach the rest: every block
    nm, rn = tm2d.Search._near_bounded(stub, None, None, None, yc, nm0, z, thr, 0.0, 0.0, 0.0)
    assert calls == [128, 384, 488] and len(nm) == n, calls
    check(nm, rn)
    calls.clear()
    gain[close] = 0.2
    monkeypatch.setattr(tm2d, "_NEAR_STOP", 0.0)
    nm, rn = tm2d.Search._near_bounded(stub, None, None, None, yc, nm0, z, thr, 0.0, 0.0, 0.0)
    assert calls == [n] and len(nm) == n
    check(nm, rn)
