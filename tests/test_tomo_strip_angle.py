# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoMotionCtf's per-tilt CTF (tomo_preprocess.tilt_ctf): above a few degrees of tilt the fit runs on a strip
resampled with the tilt axis vertical, so estimate_ctf returns the astigmatism angle in the strip's frame. The stored
angle must be the image's (from its x axis, as every reader of defocus_angle takes it). Micrographs are made here,
independently of the fit: white noise + CTF-modulated noise with a known astigmatism in the image frame.

Jobs of CTF angle model 1 (tomo_io.CTF_ANGLE_MODEL 1) stored the strip's angle: a job that runs again on this code must
not mix the two frames in one tilt series (its kept series converted, its arriving-tilt cache refitted), new readers
turn the old angles into the image frame (tomo_io.image_frame_angles, param ctf_angle_read 2), old readers read them as
they did, and the tilt page draws each tilt in its own frame without walking the lineage per request. On the CPU."""
import math

import numpy as np
import pytest
import torch

from celeris import tomo_preprocess as tp
from celeris.engine import Optics

APIX, OPT = 2.0, Optics(300.0, 2.7, 0.1)


def micrograph(angle_deg, n=1536, defocus=25000.0, astig=2500.0, contrast=0.5, bfac=80.0, seed=0):
    """Defocus along `angle_deg` (from the image's x axis = columns) is U = defocus + astig / 2, across it V."""
    g = np.random.default_rng(seed)
    ky = np.fft.fftfreq(n, APIX)[:, None]
    kx = np.fft.rfftfreq(n, APIX)[None, :]
    k2 = kx ** 2 + ky ** 2
    lam = 12.2643247 / math.sqrt(300e3 * (1 + 0.978466e-6 * 300e3))
    th = np.arctan2(ky + 0 * kx, kx + 0 * ky)
    df = defocus + 0.5 * astig * np.cos(2 * (th - math.radians(angle_deg)))
    chi = math.pi * lam * df * k2 - 0.5 * math.pi * 2.7e7 * lam ** 3 * k2 ** 2
    c = -np.sin(chi + math.atan(0.1 / math.sqrt(1 - 0.1 ** 2)))
    s = np.fft.irfft2(np.fft.rfft2(g.normal(size=(n, n))) * c * np.exp(-bfac * k2 / 4), s=(n, n))
    img = g.normal(size=(n, n)) + math.sqrt(contrast) * s / s.std()
    return torch.tensor(img, dtype=torch.float32)


def adiff(a, b):
    """Difference of two astigmatism angles (mod 180), in degrees."""
    return abs((a - b + 90.0) % 180.0 - 90.0)


# axes far from 90 deg: + axis and - axis differ by 60 - 90 deg there (near 90 by only ~10)
@pytest.mark.parametrize("truth, axis, tilt", [(30.0, 45.0, 45.0), (100.0, 120.0, 45.0), (30.0, -60.0, 45.0),
                                               (30.0, 84.7, 0.0)])
def test_tilt_ctf_angle_is_the_images(truth, axis, tilt):
    s = tp.TomoMotionCtfSettings()
    width = s.strip_spread_a / math.tan(math.radians(tilt)) if tilt else 1e9
    assert (width < 1536 * APIX) == bool(tilt)            # 45 deg: fitted on a strip, 0 deg: on the whole image
    fit = tp.tilt_ctf(micrograph(truth), APIX, OPT, tilt, axis, s)
    assert abs(0.5 * (fit.defocus_u + fit.defocus_v) - 25000.0) < 300.0, (fit.defocus_u, fit.defocus_v)
    assert abs(abs(fit.defocus_u - fit.defocus_v) - 2500.0) < 600.0, (fit.defocus_u, fit.defocus_v)
    # unconverted, the strip's angle comes back as it was (truth - axis); with - axis instead of + it would be
    # 2 axis off: 90, 60 and 60 deg here
    d = adiff(fit.angle if fit.defocus_u >= fit.defocus_v else fit.angle + 90.0, truth)
    assert d < 8.0, (truth, axis, tilt, fit.angle, fit.defocus_u, fit.defocus_v)


def test_tilt_page_draws_the_ctf_in_the_spectrums_frame():
    """tomoview: the tilt page's spectrum is the strip's (axis vertical, turned by `turn`); an image-frame angle is
    turned back by it, a strip-frame one (fit_axis: stored relative to the axis its strip was cut along) first gets
    that axis; a whole-image spectrum of an image-frame angle is drawn as it is."""
    from celeris import tomoview as tv
    c = dict(defocus_u=26000.0, defocus_v=24000.0, angle=30.0)
    assert tv._on_spectrum(c, 120.0)["angle"] == pytest.approx((30.0 - 120.0) % 180.0)
    assert tv._on_spectrum(c, 120.0, 120.0)["angle"] == pytest.approx(30.0)
    assert tv._on_spectrum(c, 118.0, 120.0)["angle"] == pytest.approx(32.0)      # (an axis refined since)
    assert tv._on_spectrum(c, 0.0, 120.0)["angle"] == pytest.approx(150.0)       # (a strip fit on a whole image)
    assert tv._on_spectrum(c, 0.0) is c


def test_arriving_tilt_cache_refits_records_without_the_angle_model():
    """A TiltCache record written before CTF_ANGLE_MODEL 2 (its angle in the strip's frame) is not used: the tilt is
    fitted again (_cached_fit None); one with the model, fitted along this axis over this range, is."""
    vals = dict(defocus_u=21000.0, defocus_v=19000.0, defocus_angle=12.0, ctf_fit_res_a=8.0, ctf_score=0.3)
    rec = dict(ctf=dict(psi=-12.0, range=[5000.0, 60000.0], values=vals))
    assert tp._cached_fit(rec, -12.0, (5000.0, 60000.0)) is None
    rec["ctf"]["angle_model"] = tp.CTF_ANGLE_MODEL
    assert tp._cached_fit(rec, -12.0, (5000.0, 60000.0))["defocus_angle"] == 12.0
    assert tp._cached_fit(rec, -10.0, (5000.0, 60000.0)) is None                 # (another axis: fitted again)
    assert tp._cached_fit(None, -12.0, (5000.0, 60000.0)) is None


# ------------------------------------------------------------------------------------- old jobs: the lineage
TILTS = np.array([0.0, 15.0, 45.0, -60.0, 30.0, -50.0])     # side 2048 A, spread 1200: 45, -60, -50 on a strip
AXIS = 120.0


def _set(angles=None, name="TS_01", ctf=True, from_series=None, tilts=None, u=None, v=None, shape=(1024, 1024)):
    from celeris.tomo_io import TiltSeriesSet, tilt_uids
    tilts = TILTS if tilts is None else np.asarray(tilts, np.float64)
    n = len(tilts)
    z = np.arange(n)
    t = dict(ts=np.zeros(n, np.int32), tilt_uid=tilt_uids(name, z, tilts), z_value=z.astype(np.int16),
             order=z.astype(np.int16), tilt_deg=tilts.astype(np.float32), axis_deg=np.full(n, AXIS, np.float32),
             pre_exposure=(3.0 * z).astype(np.float32), dose=np.full(n, 3.0, np.float32),
             frames=np.full(n, 8, np.int16), defocus_nominal_um=np.full(n, -3.0, np.float32),
             enabled=np.ones(n, bool), has_movie=np.zeros(n, bool))
    if angles is not None:
        t.update(defocus_u=np.asarray(np.full(n, 31000.0) if u is None else u, np.float32),
                 defocus_v=np.asarray(np.full(n, 29000.0) if v is None else v, np.float32),
                 defocus_angle=np.asarray(angles, np.float32), ctf_fit_res_a=np.full(n, 9.0, np.float32),
                 ctf_from_series=np.asarray(from_series if from_series is not None else np.zeros(n), np.float32))
    ser = dict(name=name, apix=2.0, mic_apix=2.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1, hand=-1, axis_deg=AXIS,
               ctf=bool(ctf and angles is not None), files={})
    if shape is not None:
        ser["shape"] = list(shape)
    return TiltSeriesSet([ser], t)


def _job(P, type_, params, inputs, ts):
    j = P.new_job(type_, params, inputs)
    if ts is not None:
        ts.save(j)
    P.set_status(j, "finished", {})
    return P.job(j.id)


@pytest.fixture
def chain(tmp_path):
    """TomoImport (no CTF) -> TomoMotionCtf made before CTF_ANGLE_MODEL 2 (no parameter, no series record; strip
    fits' angles in the strip's frame) -> TomoAlign carrying them."""
    from celeris.project import Project
    from celeris.tomojobs import ensure_types
    ensure_types()
    P = Project(str(tmp_path / "prj"))
    imp = _job(P, "TomoImport", {}, [], _set())
    ang = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    tmc = _job(P, "TomoMotionCtf", dict(tilts=imp.id, ctf="fit"), [imp], _set(ang, from_series=[0, 0, 0, 0, 0, 1]))
    ali = _job(P, "TomoAlign", dict(tilts=tmc.id), [tmc], _set(ang, from_series=[0, 0, 0, 0, 0, 1]))
    return P, imp, tmc, ali, ang


def test_strip_fitted_tilts_of_an_old_job_are_found_through_the_jobs_that_carried_them(chain):
    from celeris.tomo_io import TiltSeriesSet, strip_frame_turns
    P, imp, tmc, ali, _ = chain
    uid = np.asarray(TiltSeriesSet.load(P, ali).tilts["tilt_uid"])
    want = {int(uid[2]): (AXIS, tmc.name), int(uid[3]): (AXIS, tmc.name)}   # (-50: the series' defocus, no astig.)
    assert strip_frame_turns(P, tmc) == want
    assert strip_frame_turns(P, ali) == want
    # a TomoMotionCtf made with the model (the parameter, or each series recorded): none
    tmc.params["ctf_angle_model"] = 2
    P.update_params(tmc)
    assert strip_frame_turns(P, ali) == {}
    tmc.params.pop("ctf_angle_model")
    P.update_params(tmc)
    s = TiltSeriesSet.load(P, ali)
    s.series[0]["ctf_angle_model"] = 2
    assert strip_frame_turns(P, ali, s) == {}
    # ctf none: no angles of its own
    tmc.params["ctf"] = "none"
    P.update_params(tmc)
    assert strip_frame_turns(P, ali) == {}


def test_angles_written_later_follow_the_job_that_wrote_them(chain):
    """A TomoCtfRefine's astigmatism refit (a changed angle) and an imported CTF are the image's: never turned; a
    TomoMotionCtf with ctf keep passes on the imported angles it kept."""
    from celeris.tomo_io import TiltSeriesSet, strip_frame_turns
    P, imp, tmc, ali, ang = chain
    uid = np.asarray(TiltSeriesSet.load(P, ali).tilts["tilt_uid"])
    refit = list(ang)
    refit[2] = 77.0                                       # the 45 deg tilt's astigmatism refitted
    cr = _job(P, "TomoCtfRefine", dict(tilts=ali.id), [ali], _set(refit, from_series=[0, 0, 0, 0, 0, 1]))
    assert strip_frame_turns(P, cr) == {int(uid[3]): (AXIS, tmc.name)}
    imp2 = _job(P, "TomoImport", {}, [], _set(ang))      # a RELION star's CTF
    keep = _job(P, "TomoMotionCtf", dict(tilts=imp2.id, ctf="keep"), [imp2], _set(ang))
    assert strip_frame_turns(P, imp2) == {} and strip_frame_turns(P, keep) == {}


def test_a_new_reader_turns_old_angles_and_an_old_one_reads_them_as_stored(chain):
    from celeris.tomo_io import CTF_ANGLE_MODEL, TiltSeriesSet, image_frame_angles
    P, imp, tmc, ali, ang = chain
    new = P.new_job("TomoReconstruct", dict(tilts=ali.id), [ali])
    assert new.params["ctf_angle_read"] == 2                                     # recorded at making (M7)
    old = P.new_job("TomoReconstruct", dict(tilts=ali.id, ctf_angle_read=1), [ali])     # (a job made before: 1)
    s = TiltSeriesSet.load(P, ali)
    assert image_frame_angles(P, s, reader=old) is None
    assert np.allclose(s.tilts["defocus_angle"], ang) and "ctf_angle_model" not in s.series[0]
    said = []
    out = image_frame_angles(P, s, reader=new, log=said.append)
    want = np.array(ang)
    want[[2, 3]] = (want[[2, 3]] + AXIS) % 180.0
    assert np.allclose(s.tilts["defocus_angle"], want)
    assert out["tilts"] == 2 and out["jobs"] == {tmc.name: 2} and len(said) == 1
    assert f"2 strip-fitted tilts of {tmc.name}" in said[0]
    assert s.series[0]["ctf_angle_model"] == CTF_ANGLE_MODEL
    # its output, recorded so, is not turned again by the next reader
    j2 = _job(P, "TomoAlign", dict(tilts=ali.id), [ali], s)
    s2 = TiltSeriesSet.load(P, j2)
    assert image_frame_angles(P, s2, reader=P.new_job("TomoExtract", dict(tilts=j2.id), [j2])) is None
    assert np.allclose(s2.tilts["defocus_angle"], want)


def test_reader_types_record_the_frame_and_a_rerun_keeps_it(chain):
    """Every reader made now records ctf_angle_read 2, other jobs nothing; a copy of an old reader (queue_rerun)
    reads as the old one did; a TomoMotionCtf (both branches) records CTF_ANGLE_MODEL."""
    from celeris import scheduler
    from celeris.tomo_io import CTF_ANGLE_READERS
    P, imp, tmc, ali, ang = chain
    for t in CTF_ANGLE_READERS:
        assert P.new_job(t, dict(tilts=ali.id), [ali]).params["ctf_angle_read"] == 2, t
    assert "ctf_angle_read" not in P.new_job("TomoHandPick", {}, []).params
    a = tp.tomo_motion_job(P, imp.id, tp.TomoMotionCtfSettings())
    b = tp.tomo_motion_job(P, tmc.id, tp.TomoMotionCtfSettings())            # (CTF only)
    assert a.params["ctf_angle_model"] == b.params["ctf_angle_model"] == tp.CTF_ANGLE_MODEL
    from celeris.tomojobs import new_job
    old = new_job(P, "TomoAlign", dict(tilts=tmc.id), {})
    old.params["ctf_angle_read"] = 1
    P.update_params(old)
    P.set_status(old, "finished", {})
    again = scheduler.queue_rerun(P, old.id, queue=False)
    assert again.id != old.id and again.params["ctf_angle_read"] == 1
    old.params.pop("ctf_angle_read")
    P.update_params(old)
    assert scheduler.queue_rerun(P, old.id, queue=False).params["ctf_angle_read"] == 1


def test_the_page_looks_the_lineage_up_once_per_tilt_set(chain, monkeypatch):
    """tomoview: which tilts of a set hold strip-frame angles is looked up once per job and tilt-set file;
    a set whose series are all recorded with the model looks nothing up."""
    from celeris import tomo_io, tomo_io_star, tomoview as tv
    P, imp, tmc, ali, ang = chain
    calls = []
    real = tomo_io.strip_frame_turns
    for m in (tomo_io, tomo_io_star):                                   # (moved: each module reading it)
        monkeypatch.setattr(m, "strip_frame_turns", lambda *a, **k: calls.append(1) or real(*a, **k))
    tv._TURNS.clear()
    j, s = tv.tilt_set(P, ali.id)
    assert tv._fit_axis(P, j, s, 2) == AXIS
    first = len(calls)                                    # (the walk: the set's job and the one it carries)
    assert first >= 1
    assert tv._fit_axis(P, j, s, 3) == AXIS
    assert tv._fit_axis(P, j, s, 1) is None and tv._fit_axis(P, j, s, 0) is None
    assert len(calls) == first
    s.series[0]["ctf_angle_model"] = 2
    tv._TURNS.clear()
    assert tv._fit_axis(P, j, s, 2) is None and len(calls) == first


def test_an_old_ctf_refinement_rewriting_the_angles_keeps_them_carried(chain):
    """An old TomoCtfRefine with astigmatism on writes every tilt's (U, V, angle) again, angles in (-90, 90]
    (measured cases: 120.7 -> -59.3, 95 -> -85, 170.1 -> -9.9): the same astigmatism, so still the
    TomoMotionCtf's strip-frame angle - turned. A tilt it really refitted started from the strip-frame angle: neither
    frame - counted, left as stored, its series not recorded, a warning."""
    from celeris.tomo_ctfrefine import _astig_to_uva
    from celeris.tomo_io import TiltSeriesSet, image_frame_angles, strip_frame_turns
    P, imp, *_ = chain
    tilts = [45.0, -60.0, 50.0, 55.0, 0.0]                # (side 2048 A, spread 1200: all on a strip but 0 deg)
    ang = np.array([120.7, 95.0, 170.1, 30.0, 10.0])
    u, v = np.full(5, 31000.0), np.full(5, 29000.0)
    tmc = _job(P, "TomoMotionCtf", dict(tilts=imp.id, ctf="fit"), [imp], _set(ang, tilts=tilts, u=u, v=v))
    dq = np.zeros((5, 3))
    dq[:, 0] = 150.0                                      # every tilt's mean defocus moved (not the astigmatism)
    dq[3] = [150.0, 400.0, -300.0]                        # tilt 3 (55 deg): its astigmatism refitted
    u2, v2, a2 = _astig_to_uva(u, v, ang, dq)
    assert np.allclose(a2[:3], [-59.3, -85.0, -9.9], atol=1e-6)
    cr = _job(P, "TomoCtfRefine", dict(tilts=tmc.id, astigmatism=True, ctf_angle_read=1), [tmc],
              _set(a2, tilts=tilts, u=u2, v=v2))
    uid = np.asarray(TiltSeriesSet.load(P, cr).tilts["tilt_uid"])
    rep = {}
    turns = strip_frame_turns(P, cr, report=rep)
    assert set(turns) == {int(x) for x in uid[:3]}                       # (tilt 4: 0 deg, a whole-image fit)
    assert rep["refit"] == {cr.name: {"TS_01": 1}}
    reader = P.new_job("TomoReconstruct", dict(tilts=cr.id), [cr])
    s = TiltSeriesSet.load(P, cr)
    said = []
    out = image_frame_angles(P, s, reader=reader, log=said.append)
    got = s.tilts["defocus_angle"].astype(np.float64)
    assert np.allclose(got[:3], (a2[:3] + AXIS) % 180.0, atol=1e-3)
    assert np.allclose(got[3:], a2[3:], atol=1e-4)                       # (refitted: as stored; 0 deg: image)
    assert "ctf_angle_model" not in s.series[0]
    w = [m for m in said if m.startswith("warning:")]
    assert len(w) == 1 and f"1 tilts refitted from strip-frame angles by job {cr.name}" in w[0]
    assert "refit astigmatism again with a new TomoCtfRefine" in w[0] and out["warnings"]
    # a new TomoCtfRefine (reading the image frame) refits from turned angles: the image's, no warning
    cr2 = _job(P, "TomoCtfRefine", dict(tilts=tmc.id, astigmatism=True), [tmc], _set(a2, tilts=tilts, u=u2, v=v2))
    rep2 = {}
    assert len(strip_frame_turns(P, cr2, report=rep2)) == 3 and "refit" not in rep2


def test_the_same_astigmatism_written_another_way():
    from celeris.tomo_io import astig_same
    assert astig_same(31000, 29000, 120.7, 31000, 29000, -59.3)
    assert astig_same(31000, 29000, 30.0, 29000, 31000, 120.0)          # (U and V swapped, the angle + 90)
    assert astig_same(31000, 29000, 30.0, 31150, 29150, 30.0)            # (only the mean defocus moved)
    assert not astig_same(31000, 29000, 30.0, 31000, 29000, 31.0)
    assert not astig_same(31000, 29000, 30.0, 31000, 29400, 30.0)
    assert not astig_same(31000, 29000, 30.0, np.nan, np.nan, np.nan)
    # near the tolerance at a real astigmatism, h = (U - V) / 2 = 500 A: 0.05 deg apart differs, 0.01 deg is the same
    assert not astig_same(30500, 29500, 30.0, 30500, 29500, 30.05)
    assert astig_same(30500, 29500, 30.0, 30500, 29500, 30.01)


def test_a_series_that_cannot_be_followed_is_not_recorded(chain):
    """A strip-fitted series whose image size cannot be found (no shape recorded, no tilt image) is left as
    stored, not recorded as image frame, and named in one warning; the other series are turned and recorded."""
    from celeris.tomo_io import TiltSeriesSet, image_frame_angles
    P, imp, *_ = chain
    a, b = _set([10, 20, 30, 40, 50, 60]), _set([10, 20, 30, 40, 50, 60], name="TS_02", shape=None)
    both = TiltSeriesSet(a.series + b.series, {k: np.concatenate([a.tilts[k], b.tilts[k]]) for k in a.tilts})
    both.tilts["ts"][len(TILTS):] = 1
    tmc = _job(P, "TomoMotionCtf", dict(tilts=imp.id, ctf="fit"), [imp], both)
    s = TiltSeriesSet.load(P, tmc)
    said = []
    out = image_frame_angles(P, s, reader=P.new_job("TomoAlign", dict(tilts=tmc.id), [tmc]), log=said.append)
    assert out["tilts"] == 3                              # (45, -60, -50 deg)
    assert s.series[0]["ctf_angle_model"] == 2 and "ctf_angle_model" not in s.series[1]
    assert np.allclose(s.tilts["defocus_angle"][len(TILTS):], [10, 20, 30, 40, 50, 60])
    w = [m for m in said if m.startswith("warning:")]
    assert len(w) == 1 and "TS_02" in w[0] and "read as stored" in w[0]


def test_the_page_plots_image_frame_angles_and_sees_a_changed_ancestor(chain):
    """The tilt page's Astigmatism angle card: image-frame values (a strip fit's stored angle + its axis); the memo
    is keyed on every tilt set the lookup read, so an ancestor written again is looked up again."""
    import os
    import time
    from celeris import tomoview as tv
    from celeris.tomo_io import TiltSeriesSet
    P, imp, tmc, ali, ang = chain
    tv._TURNS.clear()
    want = np.array(ang, np.float64)
    want[[2, 3]] = (want[[2, 3]] + AXIS) % 180.0
    assert np.allclose(tv.tilts(P, ali.id, 0)["columns"]["defocus_angle"], want)
    # the TomoMotionCtf recorded as image frame since (as written now): the page follows it without a new file of
    # its own
    s = TiltSeriesSet.load(P, tmc)
    s.series[0]["ctf_angle_model"] = 2
    time.sleep(0.02)
    s.save(tmc)
    os.utime(os.path.join(tmc.path, "tilt_series.json"))
    assert np.allclose(tv.tilts(P, ali.id, 0)["columns"]["defocus_angle"], ang)


def test_the_axis_check_failing_stores_the_axis_the_strips_were_fitted_along(monkeypatch):
    """When tomo_axis.measure raises, the series keeps the axis its CTF strips were fitted along (fit_psi,
    the set's adopted one), not the input's - the axis later readers add to strip-frame angles."""
    from types import SimpleNamespace
    from celeris import tomo_axis
    monkeypatch.setattr(tomo_axis, "measure", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no")))
    s = _set([10, 20, 30, 40, 50, 60])
    rows = s.rows(0)
    n = len(rows)
    cols = dict(slope_x=np.full(n, np.nan), slope_y=np.full(n, np.nan), slope_perp=np.full(n, np.nan))
    out = dict(micrograph=[""] * n)
    said = []
    tp._series_axis(None, SimpleNamespace(name="mc"), s, 0, s.series[0], rows, out, cols, [], {}, 2.0, OPT,
                    tp.TomoMotionCtfSettings(), "cpu", [], said.append, None, AXIS, -84.4)
    assert np.allclose(s.tilts["axis_deg"][rows], -84.4) and s.series[0]["axis_deg"] == -84.4
    assert any("tilt-axis check skipped" in m for m in said)


# ------------------------------------------------------------------------------------- a job run again on this code
def _stacks(tmp_path):
    import mrcfile
    d = tmp_path / "stacks"
    d.mkdir()
    tilts = np.array([60.0, 30.0, 0.0, -30.0, -60.0])
    g = np.random.default_rng(0)
    for name in ("TS_A", "TS_B"):
        with mrcfile.new(str(d / f"{name}.mrcs")) as m:
            m.set_data(g.normal(size=(5, 64, 64)).astype(np.float32))
            m.voxel_size = 20.0                       # side 1280 A: 60 deg on a strip (693 A), 30 deg not (2078 A)
        np.savetxt(d / f"{name}.tlt", tilts)
    return d


IMAGE_ANGLE = 40.0


def _old_motion_job(tmp_path, monkeypatch):
    """A TomoMotionCtf run on two stacks, then left as a job made before CTF_ANGLE_MODEL 2 leaves it: strip fits'
    angles in the strip's frame, no series record, no parameter. (project, import job, motion job, strip rows)"""
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet, run_tomo_import, strip_fitted
    from celeris.tomojobs import new_job
    monkeypatch.setattr(tp, "fit_tilt", lambda *a, **k: dict(defocus_u=21000.0, defocus_v=19000.0,
                                                               defocus_angle=IMAGE_ANGLE, ctf_fit_res_a=8.0,
                                                               ctf_score=0.5))
    P = Project(str(tmp_path / "prj"))
    imp = new_job(P, "TomoImport", {}, dict(stacks=str(_stacks(tmp_path)), tilt_axis_deg=-12.0, dose_per_tilt=3.0))
    run_tomo_import(P, imp, log=lambda *a: None)
    m = new_job(P, "TomoMotionCtf", dict(tilts=imp.id), QUICK)
    tp.run_tomo_motion(P, m, log=lambda *a: None)
    s = TiltSeriesSet.load(P, m)
    strip = strip_fitted(s.tilts["tilt_deg"], 64 * 20.0, 1200.0)
    assert strip.sum() == 4 and np.allclose(s.tilts["defocus_angle"], IMAGE_ANGLE)
    s.tilts["defocus_angle"] = np.where(strip, (IMAGE_ANGLE - s.tilts["axis_deg"]) % 180.0,
                                        IMAGE_ANGLE).astype(np.float32)
    for ser in s.series:
        ser.pop("ctf_angle_model")
    s.save(P.job(m.id))
    j = P.job(m.id)
    j.params.pop("ctf_angle_model")
    P.update_params(j)
    return P, imp, P.job(m.id), strip


QUICK = dict(axis_search=False, measure_gradient=False, df_consistency_a=0.0)


def test_an_old_job_run_again_keeps_its_series_and_its_children_still_turn(tmp_path, monkeypatch):
    """An old TomoMotionCtf run again on this code (restart in place, a Live pass) keeps the series it
    made before as they were - recorded ctf_angle_model 1, angles not converted - beside the series it fits now (2).
    A TomoAlign made from its earlier output still equals it, so a new TomoExtract on that TomoAlign turns the kept
    series' strip-fitted angles."""
    from celeris.tomo_io import TiltSeriesSet, image_frame_angles
    P, imp, m, strip = _old_motion_job(tmp_path, monkeypatch)
    before = TiltSeriesSet.load(P, m)
    ali = _job(P, "TomoAlign", dict(tilts=m.id), [m], before)           # (made from the earlier output)
    s = TiltSeriesSet.load(P, m)
    s.series[1]["input_hash"] = "changed"                 # TS_B done again, TS_A kept
    s.save(m)
    tp.run_tomo_motion(P, m, log=lambda *a: None)
    s = TiltSeriesSet.load(P, m)
    a, b = s.rows(0), s.rows(1)
    assert np.allclose(s.tilts["defocus_angle"][a], before.tilts["defocus_angle"][a])     # (kept: not converted)
    assert np.allclose(s.tilts["defocus_angle"][b], IMAGE_ANGLE)                          # (fitted now)
    assert [ser.get("ctf_angle_model") for ser in s.series] == [1, 2]
    assert "ctf_angle_model" not in P.job(m.id).params
    ex = P.new_job("TomoExtract", dict(tilts=ali.id), [ali])
    c = TiltSeriesSet.load(P, ali)
    out = image_frame_angles(P, c, reader=ex)
    assert np.allclose(c.tilts["defocus_angle"][a], IMAGE_ANGLE), c.tilts["defocus_angle"][a]
    assert out["jobs"][m.name] >= 2
    # and a reader of the job itself: its kept series turned, the new one as it is
    s2 = TiltSeriesSet.load(P, m)
    image_frame_angles(P, s2, reader=P.new_job("TomoAlign", dict(tilts=m.id), [m]))
    assert np.allclose(s2.tilts["defocus_angle"], IMAGE_ANGLE), s2.tilts["defocus_angle"]


def test_ctf_keep_on_an_old_job_keeps_the_angles_and_readers_turn_them(tmp_path, monkeypatch):
    """A TomoMotionCtf with ctf keep on one made before CTF_ANGLE_MODEL 2 copies the angles as they are (no record:
    they are followed to the old job); a new reader of it turns the strip fits'."""
    from celeris.tomo_io import TiltSeriesSet, image_frame_angles
    from celeris.tomojobs import new_job
    P, imp, m, strip = _old_motion_job(tmp_path, monkeypatch)
    old = TiltSeriesSet.load(P, m)
    k = new_job(P, "TomoMotionCtf", dict(tilts=m.id), dict(QUICK, ctf="keep"))
    tp.run_tomo_motion(P, k, log=lambda *a: None)
    out = TiltSeriesSet.load(P, k)
    assert np.allclose(out.tilts["defocus_angle"], old.tilts["defocus_angle"])
    assert all("ctf_angle_model" not in ser for ser in out.series)
    image_frame_angles(P, out, reader=P.new_job("TomoReconstruct", dict(tilts=k.id), [k]))
    assert np.allclose(out.tilts["defocus_angle"], IMAGE_ANGLE), out.tilts["defocus_angle"]


# ------------------------------------------------------------------------------------- jobs on an older extraction
def test_jobs_on_premultiplied_stacks_warn(tmp_path, monkeypatch):
    """TomoClass3D, Class2D and Modes3D on tilt stacks read the CTF the extraction multiplied into them,
    which they cannot turn: like TomoRefine3D they warn when the extraction's lineage holds strip-frame angles (the
    lookup stands in for an older TomoMotionCtf here)."""
    import test_tomo_refine as tr
    from celeris import jobs, tomo_io, tomo_io_star, tomojobs
    star, X, sub, part, _ = tr.simulate(tmp_path, seed=3, noise=0.5, spacing=40, size=192)
    P, reg, ex = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(len(X)) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=ex.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    real = tomo_io.strip_frame_turns
    for m in (tomo_io, tomo_io_star):                                   # (moved: each module reading it)
        monkeypatch.setattr(m, "strip_frame_turns", lambda p, j, *a, **k: (
            {1: (85.0, "099_tomomotionctf")} if int(p.job(j).id) == ex.id else real(p, j, *a, **k)))
    said = "were cut with the astigmatism angles of 1 strip-fitted tilts of 099_tomomotionctf"
    k3 = tomojobs.new_job(P, "TomoClass3D", dict(stacks=j4.id), dict(n_classes=2, n_iter=2, res_a=20.0,
                                                                       diameter_a=150.0))
    assert any(said in w for w in reg["TomoClass3D"].run(P, k3)["warnings"])
    c2 = jobs.new_job(P, "Class2D", dict(particles=ex.id), dict(n_classes=2, n_iter=2, min_per_class=0,
                                                                 max_res_a=20.0))
    assert any(said in w for w in jobs.registry()["Class2D"].run(P, c2)["warnings"])
    m3 = jobs.new_job(P, "Modes3D", dict(particles=j4.id), dict(n_modes=1, filter_res_a=20.0, n_iter=2,
                                                                 diameter_a=150.0, half_check=False))
    assert any(said in w for w in jobs.registry()["Modes3D"].run(P, m3)["warnings"])
