# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A phase plate is stated, never inferred: MotionCtf's CTF step (pipeline_movie._fit_ctf) with phase_shift auto and
no acquisition file fits no-plate micrographs exactly as phase_shift off, with the values of the code before the
finer band (reference values below); a plate stated by the setting (phase_shift fit) or by an EPU .xml beside the
movie fits its shift, and a weak phase fit near focus takes the finer band (pipeline_movie.phase_fit_finer).

    CELERIS_DEVICE=cpu pytest -q tests/test_phaseplate_explicit.py
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import pipeline_movie as pm
from celeris import preprocess as pp

from test_phase_plate_ctf import APIX, _dphase, micrograph

needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


def _fit(img, tmp_path, mode="auto", cs=0.01, sidecar=None, logs=None, apix=APIX, ctf="fit"):
    """MotionCtf's CTF step on one micrograph of a movie tmp_path/m.mrc (sidecar: (name, text) written beside it)."""
    if sidecar:
        (tmp_path / sidecar[0]).write_text(sidecar[1])
    params = dict(apix=apix, kv=300.0, cs_mm=cs, amp_contrast=0.1, ctf=ctf, junk_mask="off", patch_ctf="off",
                  phase_shift=mode, stain=False, exposure_model=2)
    s = pm.MotionSettings(**{k: v for k, v in params.items()
                             if k in {f.name for f in dataclasses.fields(pm.MotionSettings)}})
    job = SimpleNamespace(params=params, name="j", id=1)
    mic = pp.Micrograph(sum=img, sum_dw=img, apix=apix, shifts=np.zeros((1, 2), np.float32))
    mv = dict(path=str(tmp_path / "m.mrc"), stem="m", id=1)
    return pm._fit_ctf(None, job, s, mv, mic, True, log=(logs.append if logs is not None else lambda *a: None))


def _stats(fit):
    return pm._ctf_stats(fit, SimpleNamespace(exposure=None, regions=None))


# (seed, defocus, Cs, contrast, B, size) -> the code before the finer band (the plain fit, CPU): defocus U, V,
# angle, ring-window lead. The same fits on an RTX 5090 differ by < 0.002 A. Every fit value and Stats key of these
# and of 4 more micrographs (weak and failed fits among them) was identical, auto and off, on CPU and GPU.
REFERENCE = [
    ((5, 9000.0, 0.01, 0.6, 40.0, 1024), (9080.908203125, 8921.087890625, 32.0, 39)),
    ((9, 3000.0, 2.7, 0.6, 40.0, 1024), (3073.461181640625, 2923.536376953125, 29.0, 7)),
    ((13, 2500.0, 2.7, 0.03, 40.0, 2048), (2546.5185546875, 2439.8916015625, 31.0, 5)),   # the halves' test measured
]


@needs_device
@pytest.mark.parametrize("case,ref", REFERENCE)
def test_no_plate_without_a_statement_is_the_plain_fit(tmp_path, monkeypatch, case, ref):
    """No plate and no statement (auto, no file beside the movie): the fit of phase_shift off, value for value, at the
    reference values; no phase search, no finer band, no phase key in its Stats."""
    seed, defocus, cs, contrast, bfac, n = case
    img = micrograph(seed, defocus, 0.0, n=n, cs=cs, contrast=contrast, bfac=bfac)
    off = _fit(img, tmp_path, mode="off", cs=cs)
    monkeypatch.setattr(pp, "_search_phase", lambda *a, **k: pytest.fail("phase search without a stated plate"))
    monkeypatch.setattr(pm, "phase_fit_finer", lambda *a, **k: pytest.fail("finer band without a stated plate"))
    fit = _fit(img, tmp_path, cs=cs)
    for k in ("defocus_u", "defocus_v", "angle", "fit_res_a", "score", "phase_shift", "failed", "phase_source",
              "phase_test", "band_hi"):
        assert getattr(fit, k) == getattr(off, k), k
    assert fit.profile["lead"] == off.profile["lead"] and fit.null == off.null
    assert _stats(fit) == _stats(off)
    assert fit.phase_shift is None and fit.band_hi is None and not fit.failed
    assert not {"phase_shift_deg", "phase_shift_source", "ctf_windows", "ctf_band_hi_a", "ctf_phase_test"} & set(_stats(fit))
    du, dv, angle, lead = ref
    assert fit.defocus_u == pytest.approx(du, abs=0.05) and fit.defocus_v == pytest.approx(dv, abs=0.05)
    assert fit.angle == angle and fit.profile["lead"] == lead
    assert (fit.null is not None) == (n == 2048)


@needs_device
def test_a_failed_no_plate_fit_is_not_given_a_shift(tmp_path):
    """A micrograph without rings: the fit fails as with off; the phase probe is a summary hint only, no shift is
    taken."""
    img = micrograph(8, 12000.0, 0.0, cs=2.7, contrast=0.0)
    fit, off = _fit(img, tmp_path, cs=2.7), _fit(img, tmp_path, mode="off", cs=2.7)
    assert fit.failed and fit.phase_shift is None and fit.defocus_u == off.defocus_u
    assert _stats(fit) == _stats(off) and "phase_shift_deg" not in _stats(fit)


@needs_device
def test_a_stated_plate_fits_its_shift(tmp_path):
    """phase_shift fit (the user states the plate): the shift and defocus recovered, source fit; the same micrograph
    with no statement keeps the shift at zero and no phase key."""
    img = micrograph(11, 9000.0, 70.0, contrast=0.8)
    fit = _fit(img, tmp_path, mode="fit")
    assert not fit.failed and abs(0.5 * (fit.defocus_u + fit.defocus_v) - 9000.0) < 100.0
    assert _dphase(fit.phase_shift, 70.0) < 5.0 and fit.phase_source == "fit"
    assert fit.band_hi is None                       # (its rings hold: the default band)
    st = _stats(fit)
    assert st["phase_shift_deg"] == fit.phase_shift and st["phase_shift_source"] == "fit"
    plain = _fit(img, tmp_path)
    assert plain.phase_shift is None and "phase_shift_deg" not in _stats(plain)


@needs_device
def test_a_plate_stated_by_epu_metadata_fits_its_shift(tmp_path):
    """auto with an EPU .xml beside the movie stating the plate: the shift fitted, its source the .xml."""
    img = micrograph(11, 9000.0, 70.0, contrast=0.8)
    fit = _fit(img, tmp_path, sidecar=("m.xml", '<Acquisition PhasePlateInserted="true"/>'))
    assert _dphase(fit.phase_shift, 70.0) < 5.0 and fit.phase_source == "epu_xml"
    assert fit.phase_test == dict(applied=True, reason="metadata")


@needs_device
@pytest.mark.parametrize("seed", [10, 19])
def test_a_weak_stated_plate_fit_near_focus_takes_the_finer_band(tmp_path, seed):
    """Close to focus (2,500 A, 70 deg, Cs 0.01, weak signal) the default band (to 4.2 A) holds < 6 windows and its
    defocus / phase pair is off (2,320 - 2,680 A, 48 - 92 deg); the band to 3 A pins it."""
    img = micrograph(seed, 2500.0, 70.0, cs=0.01, contrast=0.1, bfac=20.0)
    base = pp.estimate_ctf(img, APIX, pm.Optics(300.0, 0.01, 0.1), phase=(0.0, 180.0), phase_shift="fit")
    assert base.profile["lead"] < pp.NULL_SKIP_WINDOWS
    fit = _fit(img, tmp_path, mode="fit")
    assert fit.band_hi == pm.FINER_BAND_A and fit.profile["lead"] >= base.profile["lead"] + pm.FINER_MARGIN
    assert abs(0.5 * (fit.defocus_u + fit.defocus_v) - 2500.0) < 60.0 and _dphase(fit.phase_shift, 70.0) < 6.0
    assert not fit.failed and _stats(fit)["ctf_band_hi_a"] == pm.FINER_BAND_A


def test_the_finer_band_never_replaces_a_usable_fit_with_an_untrusted_one(monkeypatch):
    """A finer-band fit with more windows but at a defocus bound does not replace the usable fit (with ctf flip the
    micrograph would lose its CTF)."""
    fit = pp.CTFFit(4000., 3900., 0., 5., .3, {"lead": 4}, phase_shift=60.0, phase_range=(0., 180.), search_deg=4)
    monkeypatch.setattr(pp, "estimate_ctf", lambda *a, **k: pp.CTFFit(
        1010., 1005., 0., 4., .3, {"lead": 5}, phase_shift=60.0, phase_range=(0., 180.), search_deg=4))
    out = pm.phase_fit_finer(None, 1.05, None, fit, (1000., 50000.), None, dict(res_lo=30., res_hi=4.2), (0., 180.))
    assert out is fit


def test_the_finer_band_is_for_weak_phase_fits_only(monkeypatch):
    """A plain fit, a phase fit holding >= NULL_SKIP_WINDOWS windows, or a job band already at 3 A: no second fit."""
    monkeypatch.setattr(pp, "estimate_ctf", lambda *a, **k: pytest.fail("refitted"))
    band = dict(res_lo=30., res_hi=4.2)
    for f, b in ((pp.CTFFit(4000., 3900., 0., 5., .3, {"lead": 2}), band),
                 (pp.CTFFit(4000., 3900., 0., 5., .3, {"lead": 6}, phase_shift=60.0), band),
                 (pp.CTFFit(4000., 3900., 0., 5., .3, {"lead": 2}, phase_shift=60.0), dict(res_lo=30., res_hi=3.0))):
        assert pm.phase_fit_finer(None, 1.05, None, f, (1000., 50000.), None, b, (0., 180.)) is f


def test_a_finer_fit_failing_its_halves_gives_way_to_the_default_band_fit(tmp_path, monkeypatch):
    """phase_shift fit, the finer-band fit (5 windows, 5,150 A) fails the halves' test where the default-band one
    (4 windows, 3,950 A) holds: the micrograph keeps the default-band fit - with ctf flip it is not left without a
    CTF. The halves are tested at the band each fit was made at."""
    bands = []

    def fake(*a, **k):
        if k.get("res_hi", 4.2) < 4.0:
            return pp.CTFFit(5150., 5150., 0., 3.5, .3, {"lead": 5}, phase_shift=60.0, phase_range=(0., 180.))
        return pp.CTFFit(3950., 3950., 0., 5., .3, {"lead": 4}, phase_shift=60.0, phase_range=(0., 180.), search_deg=4)

    def null(img, apix, opt, f, **k):
        bands.append(k["res_hi"])
        return dict(passed=f.defocus_u < 5000, failed=f.defocus_u >= 5000)
    monkeypatch.setattr(pp, "estimate_ctf", fake)
    monkeypatch.setattr(pp, "ctf_null", null)
    monkeypatch.setattr(pm, "ctf_fit_failed", lambda f, lo, rng, coarse=None: "not reproduced by two halves"
                        if (f.null or {}).get("failed") else "")
    monkeypatch.setattr(pm, "micrograph_exposure", lambda *a, **k: None)
    fit = _fit(torch.zeros((64, 64)), tmp_path, mode="fit", apix=1.05, ctf="flip")
    assert fit.defocus_u == 3950. and not fit.failed and fit.band_hi is None
    assert bands == [pm.FINER_BAND_A, 4.2]


def test_a_failed_finer_fit_never_replaces_a_failed_fit(monkeypatch):
    """The default-band fit without a supported window (failed, kept by default Curate) is not replaced by a finer fit
    with one more window at the defocus bound (a failure default Curate rejects): a finer fit must succeed."""
    fit = pp.CTFFit(3950., 3950., 0., 30., .3, {"lead": 0}, phase_shift=60.0, phase_range=(0., 180.), search_deg=4)
    monkeypatch.setattr(pp, "estimate_ctf", lambda *a, **k: pp.CTFFit(
        1010., 1005., 0., 4., .3, {"lead": 1}, phase_shift=60.0, phase_range=(0., 180.), search_deg=4))
    assert pm.ctf_fit_failed(fit, 30., (1000., 50000.))
    out = pm.phase_fit_finer(None, 1.05, None, fit, (1000., 50000.), None, dict(res_lo=30., res_hi=4.2), (0., 180.))
    assert out is fit


def test_both_fits_failing_their_halves_keep_the_default_band_fit(tmp_path, monkeypatch):
    """The finer fit fails its halves' test and so does the default-band one: the micrograph keeps the default-band
    fit with its own verdict, as without the finer band."""
    def fake(*a, **k):
        if k.get("res_hi", 4.2) < 4.0:
            return pp.CTFFit(5150., 5150., 0., 3.5, .3, {"lead": 5}, phase_shift=60.0, phase_range=(0., 180.))
        return pp.CTFFit(3950., 3950., 0., 5., .3, {"lead": 4}, phase_shift=60.0, phase_range=(0., 180.), search_deg=4)
    monkeypatch.setattr(pp, "estimate_ctf", fake)
    monkeypatch.setattr(pp, "ctf_null", lambda img, apix, opt, f, **k: dict(passed=False, failed=True))
    monkeypatch.setattr(pm, "ctf_fit_failed", lambda f, lo, rng, coarse=None: "not reproduced by two halves"
                        if (f.null or {}).get("failed") else "")
    monkeypatch.setattr(pm, "micrograph_exposure", lambda *a, **k: None)
    fit = _fit(torch.zeros((64, 64)), tmp_path, mode="fit", apix=1.05)
    assert fit.failed and fit.band_hi is None and fit.defocus_u == 3950.


def test_a_cpu_phase_search_scores_24_candidates_a_call():
    """On the CPU a phase search keeps the plain search's 24 candidates a call (host memory is shared)."""
    assert pp.phase_chunk(10 ** 6, torch.device("cpu")) == 24
