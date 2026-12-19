# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Phase-plate CTF fit (MotionCtf phase_shift; preprocess.estimate_ctf phase): micrographs made here with a
known defocus and phase shift (the CTF written out with numpy, independently of the fit), the shift recovered with
the defocus; without phase_plate the fit runs as before (no phase code reached, no new Stats keys); a near-focus
phase-plate fit is not warned about for its ring count when its decoy-tested windows hold; the summary's hint from
failed fits that a phase shift fits (phase_probe); a MotionCtf -> Pick -> Extract chain gives every particle its
micrograph's fitted shift (column phase_shift); RefitCtf takes phase_plate and refits imported phase-plate
micrographs only with it. On the CPU in about a minute.

    CELERIS_DEVICE=cpu pytest -q tests/test_phase_plate_ctf.py
"""
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.engine import Optics

needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
APIX = 1.05
LAM = 12.2643247 / math.sqrt(300e3 * (1 + 0.978466e-6 * 300e3))


def micrograph(seed, defocus, phase, n=1024, cs=0.01, amp=0.1, astig=150.0, angle=30.0, apix=APIX, contrast=0.4,
               bfac=40.0):
    """White noise + a smooth background + signal through -sin(chi + amplitude-contrast phase + phase shift)."""
    g = np.random.default_rng(seed)
    ky = np.fft.fftfreq(n, apix)[:, None]
    kx = np.fft.rfftfreq(n, apix)[None, :]
    k2 = kx ** 2 + ky ** 2
    img = g.normal(size=(n, n))
    lf = np.fft.irfft2(np.fft.rfft2(g.normal(size=(n, n))) / np.sqrt(1 + k2 / 0.03 ** 2), s=(n, n))
    img = img + 0.5 * lf / lf.std()
    th = np.arctan2(ky + 0 * kx, kx + 0 * ky)
    df = defocus + 0.5 * astig * np.cos(2 * (th - math.radians(angle)))
    chi = math.pi * LAM * df * k2 - 0.5 * math.pi * cs * 1e7 * LAM ** 3 * k2 ** 2
    c = -np.sin(chi + math.atan(amp / math.sqrt(1 - amp ** 2)) + math.radians(phase))
    s = np.fft.irfft2(np.fft.rfft2(g.normal(size=(n, n))) * c * np.exp(-bfac * k2 / 4), s=(n, n))
    img = img + math.sqrt(contrast) * s / s.std()
    return torch.tensor(img, dtype=torch.float32, device=gpu.default())


def _dphase(a, b):
    return abs((a - b + 90.0) % 180.0 - 90.0)


@needs_device
@pytest.mark.parametrize("defocus,phase", [(3000.0, 90.0), (9000.0, 40.0)])
def test_phase_and_defocus_recovered(defocus, phase):
    opt = Optics(300.0, 0.01, 0.1)
    mic = micrograph(int(defocus + phase), defocus, phase)
    rng = (1000.0, 50000.0)
    fit = pp.estimate_ctf(mic, APIX, opt, df_range=rng, phase=(0.0, 180.0))
    d = 0.5 * (fit.defocus_u + fit.defocus_v)
    assert abs(d - defocus) < 60.0, (d, fit.phase_shift)
    assert _dphase(fit.phase_shift, phase) < 4.0, fit.phase_shift
    assert pl.ctf_fit_failed(fit, 30.0, rng) == ""
    assert fit.profile["lead"] >= pp.NULL_SKIP_WINDOWS
    plain = pp.estimate_ctf(mic, APIX, opt, df_range=rng)  # the same spectrum without the phase: its rings are off
    assert plain.phase_shift is None
    assert plain.profile["lead"] < fit.profile["lead"]


@needs_device
def test_off_path_reaches_no_phase_code(monkeypatch):
    """phase None: no phase passed to the CTF anywhere, the phase search never run - the fit of before, value for
    value (checked against the code before phase_plate on synthetic micrographs: identical defocus, angle, score,
    fit resolution and profile)."""
    seen = []
    real = pp._ctf2

    def spy(*a, **kw):
        seen.append(kw.get("ph"))
        return real(*a, **kw)
    monkeypatch.setattr(pp, "_ctf2", spy)
    monkeypatch.setattr(pp, "_search_phase", lambda *a, **k: pytest.fail("phase search on the off path"))
    opt = Optics(300.0, 2.7, 0.1)
    mic = micrograph(3, 15000.0, 0.0, cs=2.7)
    fit = pp.estimate_ctf(mic, APIX, opt)
    assert seen and all(p is None for p in seen)
    assert fit.phase_shift is None and abs(0.5 * (fit.defocus_u + fit.defocus_v) - 15000.0) < 60.0
    st = pl._ctf_stats(fit, SimpleNamespace(exposure=None, regions=None))
    assert not {"phase_shift_deg", "ctf_windows", "ctf_phase_probe"} & set(st)


def test_settings_and_ranges():
    assert pl.phase_range({}) is None and pl.phase_range({"phase_plate": "off"}) is None
    assert pl.phase_range({"phase_plate": "fit"}) == (0.0, 180.0)
    assert pl.phase_range({"phase_plate": "fit", "phase_min_deg": 20, "phase_max_deg": 140}) == (20.0, 140.0)
    with pytest.raises(ValueError, match="phase_plate"):
        pl.phase_range({"phase_plate": "volta"})
    with pytest.raises(ValueError, match="phase_min_deg"):
        pp.check_phase_range((120.0, 30.0))
    s = pl.MotionSettings(apix=1.0, dose_total=40, phase_plate="fit", ctf="none")
    with pytest.raises(ValueError, match="ctf none"):
        pl.check_motion(s)
    pl.check_motion(pl.MotionSettings(apix=1.0, dose_total=40, phase_plate="fit"))
    assert pp._phase_grid((0.0, 180.0), "cpu").tolist() == [float(x) for x in range(0, 180, 10)]
    assert pp.null_rings_apart([(10000, 10000, 0), (10000, 10000, 0)], Optics(300, 2.7, 0.1), 30, 4.2,
                               phases=[10.0, 190.0]) == pytest.approx(0.0, abs=1e-9)     # 180 deg apart: the same CTF^2
    assert pp.null_rings_apart([(10000, 10000, 0), (10000, 10000, 0)], Optics(300, 2.7, 0.1), 30, 4.2,
                               phases=[0.0, 90.0]) == pytest.approx(0.5)


def test_near_focus_phase_plate_fit_is_not_warned():
    """A phase plate's fit near focus has < 2 rings in the band; its decoy-tested windows decide (ctf_warning, Curate's
    min_ctf_rings), as they do for a fit's failure."""
    fit = pp.CTFFit(1500.0, 1450.0, 0.0, 3.5, 0.4, {"lead": 9}, rings=1.4, phase_shift=80.0)
    assert pl.ctf_warning(fit) == ""
    fit.profile = {"lead": 1}
    assert "fewer than" in pl.ctf_warning(fit)
    plain = pp.CTFFit(1500.0, 1450.0, 0.0, 3.5, 0.4, {"lead": 9}, rings=1.4)
    assert "fewer than" in pl.ctf_warning(plain)              # without a phase plate as before
    from celeris.curate import _rings
    meta = [dict(phase_shift_deg=80.0, ctf_windows=9), dict(phase_shift_deg=80.0, ctf_windows=1), {}]
    r = _rings(meta, np.array([1.4, 1.4, 1.4]))
    assert np.isnan(r[0]) and r[1] == 1.4 and r[2] == 1.4


def test_phase_plate_hint():
    probe = lambda yes, ph=70.0: {"ctf_phase_probe": dict(phase_plate=yes, phase_deg=ph)}
    metas = [probe(True, 40.0 + i) for i in range(6)] + [probe(False)] * 2 + [{}] * 4
    h = pl.phase_plate_hint(metas)
    assert "6 of 12" in h and "phase_plate fit" in h
    assert pl.phase_plate_hint(metas[:4] + [{}] * 8) == ""     # fewer than PROBE_MIN
    assert pl.phase_plate_hint([probe(True)] * 5 + [{}] * 30) == ""     # under PROBE_SHARE


def test_phase_columns_of_a_fitting_job(monkeypatch):
    """Extract's phase_shift column: each micrograph's fitted shift (fitted_phase: this run's memory, else the
    catalog's meta), the given one for imported micrographs, nothing for other jobs."""
    import pandas as pd
    from celeris import pipeline_movie as pm
    rows = pd.DataFrame(dict(movie_id=[1, 2], meta=[json.dumps(dict(phase_shift_deg=42.5)), json.dumps({})]))
    prj = SimpleNamespace(root="/nonexistent/x", micrograph=lambda j, mid: rows.iloc[mid - 1])
    job = SimpleNamespace(id=77, root="/nonexistent/x", params={"phase_plate": "fit"})
    monkeypatch.setattr(pm, "_mem_phase", {pm._phase_key("/nonexistent/x", 77, 3): 101.0})   # (abspath: C:\... on Windows)
    assert pm._phase_columns(prj, job, 1, 3)["phase_shift"].tolist() == [42.5] * 3
    assert pm._phase_columns(prj, job, 2, 2)["phase_shift"].tolist() == [0.0, 0.0]    # no fit: 0
    assert pm._phase_columns(prj, job, 3, 1)["phase_shift"].tolist() == [101.0]
    assert pm._phase_columns(prj, SimpleNamespace(id=78, params={}), 1, 3) == {}


def _phase_movies(root, specs, n=768, apix=1.5, frames=3, seed=0):
    """Movies of white noise through a phase-plate CTF (defocus, phase deg) each, with dark blobs to pick, as counts."""
    import mrcfile
    rng = np.random.default_rng(seed)
    out = []
    ky = np.fft.fftfreq(n, apix)[:, None]
    kx = np.fft.rfftfreq(n, apix)[None, :]
    k2 = kx ** 2 + ky ** 2
    yy, xx = np.mgrid[:n, :n]
    for i, (df, ph) in enumerate(specs):
        chi = math.pi * LAM * df * k2 - 0.5 * math.pi * 2.7e7 * LAM ** 3 * k2 ** 2
        c = -np.sin(chi + math.atan(0.1 / math.sqrt(0.99)) + math.radians(ph))
        sig = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * c * np.exp(-60 * k2), s=(n, n))
        sig /= sig.std()
        s = 120.0 / apix / 4
        for x, y in rng.uniform(120 / apix, n - 120 / apix, (6, 2)):
            sig -= 2.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
        fr = np.stack([25 + 2.0 * sig + 1.5 * rng.standard_normal((n, n)) for _ in range(frames)]).astype(np.float32)
        f = os.path.join(root, "raw", f"mov{i}.mrcs")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with mrcfile.new(f, overwrite=True) as m:
            m.set_data(fr)
            m.voxel_size = apix
        out.append(f)
    return out


@needs_device
def test_motionctf_chain_gives_particles_the_fitted_shift(tmp_path):
    from celeris.jobs import new_job
    from celeris.project import Project
    specs = [(8000.0, 50.0), (12000.0, 110.0)]
    prj = Project(str(tmp_path / "prj"))
    movies = _phase_movies(str(tmp_path), specs)
    for path in movies:
        with open(path + ".mdoc", "w") as f:
            f.write("PhasePlate = 1\n")
    imp = prj.import_movies(movies)
    s = pl.MotionSettings(apix=1.5, dose_total=6, patches=0, figures="none", defocus_min_a=3000.0,
                          defocus_max_a=30000.0, ctf_res_lo_a=30.0, ctf_res_hi_a=4.0, patch_ctf="off",
                          phase_shift="auto")
    mc = pl.motion_job(prj, imp, s)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=120.0, figures="none", blob_shape="disk"))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=120.0, box_px=64))
    pl.run(prj, [mc, pk, ex], log=lambda *a: None)
    mi = prj.micrographs(mc).sort_values("movie_id")
    got = {}
    for (df, ph), r in zip(specs, mi.itertuples()):
        meta = json.loads(r.meta)
        assert not meta.get("ctf_failed"), meta.get("ctf_failed")
        assert abs(0.5 * (r.defocus_u + r.defocus_v) - df) < 0.02 * df, (r.defocus_u, df)
        assert _dphase(meta["phase_shift_deg"], ph) < 6.0, (meta["phase_shift_deg"], ph)
        assert meta["ctf_phase_test"] == dict(applied=True, reason="metadata")
        with open(mc.per_movie("Stats", prj.movie(r.movie_id), ".json")) as f:
            stats = json.load(f)
            assert stats["phase_shift_deg"] == meta["phase_shift_deg"]
            assert stats["phase_shift_source"] == meta["phase_shift_source"] == "serialem_mdoc"
        got[int(r.movie_id)] = meta["phase_shift_deg"]
    summ = prj.summary_of(prj.job(mc.id))
    assert summ["phase_shift_deg"]["median"] == pytest.approx(float(np.median(list(got.values()))), abs=0.01)
    parts = prj.particles(ex)
    assert len(parts) > 0 and "phase_shift" in parts
    for m, v in parts.groupby("movie_id")["phase_shift"]:
        assert np.allclose(v.to_numpy(), got[int(m)], atol=1e-3)
    # the particle reader's CTF rows carry it (2D / 3D jobs, CtfRefine's start)
    from celeris.export import job_source
    src = job_source(prj.job(ex.id).path)
    assert np.allclose(np.sort(np.unique(np.round(src.ctf[:, 3], 2))), np.sort(np.round(list(got.values()), 2)))
    from celeris.export import export
    from celeris.star import read_star
    star = read_star(export(prj, ex, "relion"))["particles"]
    cs = np.load(export(prj, ex, "cryosparc"))
    expected = parts["phase_shift"].to_numpy()
    np.testing.assert_allclose(star["rlnPhaseShift"].to_numpy(float), expected, atol=1e-3)
    np.testing.assert_allclose(cs["ctf/phase_shift_rad"], np.radians(expected), atol=1e-5)
    mstar = read_star(export(prj, mc, "relion"))["micrographs"]
    assert sorted(mstar["rlnPhaseShift"].astype(float)) == pytest.approx(sorted(got.values()))
    # a refit of these micrographs keeps fitting the shift (its source's setting); one with phase_plate off does not
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, {"phase_plate": "off"})
    assert rj.params["phase_shift"] == "off" and pl.phase_range(rj.params) is None


@pytest.mark.parametrize("marker", [{"phase_shift": True}, {"given_phase": True, "phase_shift": "off"}])
def test_refit_of_imported_phase_shifts_needs_phase_plate(marker):
    from celeris import ctfrefit as cr
    src = SimpleNamespace(type="MotionCtf", id=5, name="005_motionctf",
                          params=dict(marker, apix=1.0, ctf_source="x.cs"))
    prj = SimpleNamespace(job=lambda ref: src, new_job=lambda t, p, inputs, label: SimpleNamespace(params=p))
    with pytest.raises(ValueError, match="phase_plate"):
        cr.refit_job(prj, 5, cr.RefitCtfSettings())
    j = cr.refit_job(prj, 5, cr.RefitCtfSettings(phase_plate="fit", phase_min_deg=20.0, phase_max_deg=150.0))
    assert j.params["phase_shift"] == "fit" and pl.phase_range(j.params) == (20.0, 150.0)
    with pytest.raises(ValueError, match="phase_plate"):
        cr.refit_job(prj, 5, cr.RefitCtfSettings(phase_plate="on"))


# ------------------------------------------------------------------------------------------------ further checks
def test_fitted_phase_stays_in_its_project(monkeypatch):
    """The in-memory phase of this run's fits was keyed by job and movie ids only: another project's job
    with the same id gave its phase to this project's Extract. Keyed by project too."""
    import pandas as pd
    from celeris import pipeline_movie as pm
    monkeypatch.setattr(pm, "_mem_phase", {})
    a = SimpleNamespace(id=77, root="/nonexistent/a", params={"phase_plate": "fit"})
    b = SimpleNamespace(id=77, root="/nonexistent/b", params={"phase_plate": "fit"})
    pm._note_phase(a, 3, SimpleNamespace(phase_shift=101.0))
    rows = pd.DataFrame(dict(movie_id=[3], meta=[json.dumps(dict(phase_shift_deg=12.0))]))
    prj_a = SimpleNamespace(root=a.root, micrographs=lambda j: pytest.fail("this run's fit is in memory"))
    prj_b = SimpleNamespace(root=b.root, micrograph=lambda j, mid: rows.iloc[0])
    assert pm._phase_columns(prj_a, a, 3, 1)["phase_shift"].tolist() == [101.0]
    assert pm._phase_columns(prj_b, b, 3, 1)["phase_shift"].tolist() == [12.0]


def test_phase_range_is_one_half_period():
    """CTF^2 repeats every 180 deg while the CTF changes sign: 50 and 230 deg give the same power and
    opposite contrast. A search range wider than 180 deg held both; the full range's grid held 0 and 180 (the same
    power, opposite sign). The range is at most 180 deg wide, its grid has no second endpoint for a full range, and the
    refinement stays inside the range (no wrap from 179 to 2 deg)."""
    for bad in ((0.0, 360.0), (0.0, 181.0), (-90.0, 180.0)):
        with pytest.raises(ValueError, match="180"):
            pp.check_phase_range(bad)
    assert pp.check_phase_range((90.0, 270.0), legacy=True) == (90.0, 270.0)
    for window in ((90., 270.), (-10., 120.)):
        with pytest.raises(ValueError, match="0 - 180"):
            pp.check_phase_range(window)
    assert pp._phase_grid((0.0, 180.0), "cpu").tolist() == [float(x) for x in range(0, 180, 10)]
    assert pp._phase_grid((20.0, 140.0), "cpu").tolist() == [float(x) for x in range(20, 150, 10)]
    with pytest.raises(ValueError, match="180"):
        pl.check_motion(pl.MotionSettings(apix=1.0, dose_total=40, phase_plate="fit", phase_max_deg=360.0))
    assert pp._phase_step(torch.tensor([178.0, 1.0]), (0.0, 180.0)).tolist() == [178.0, 1.0]
    assert pp._phase_step(torch.tensor([181.0, 180.0, -2.0]), (0.0, 180.0)).tolist() == [1.0, 0.0, 0.0]   # (fold up only)
    assert pp._phase_step(torch.tensor([151.0, 18.0]), (20.0, 150.0)).tolist() == [150.0, 20.0]       # (narrower: clamp)


@needs_device
def test_phase_near_the_range_start_keeps_its_sign():
    """A shift near 0 deg is fitted near 0, not past the range's other end (opposite contrast)."""
    opt = Optics(300.0, 0.01, 0.1)
    mic = micrograph(11, 6000.0, 6.0)
    fit = pp.estimate_ctf(mic, APIX, opt, df_range=(1000.0, 50000.0), phase=(0.0, 180.0))
    assert abs(fit.phase_shift - 6.0) < 4.0, fit.phase_shift


def test_template_match_ctf_takes_the_phase_shift():
    """TemplateMatch built its templates' CTF with phase 0: with a phase plate every template's rings sat
    off the micrograph's. Search.run takes the micrograph's phase_deg (the job passes its CTF's phase_shift) and every
    CTF row carries it."""
    import inspect
    from celeris import tm2d, tm2d_search
    r = tm2d_search.ctf_rows(5000.0, 4800.0, 30.0, np.array([0.0, 100.0]), 70.0)
    assert r[:, 3].tolist() == [70.0, 70.0] and tm2d_search.ctf_rows(1.0, 1.0, 0.0, np.zeros(1))[0, 3] == 0.0
    assert "phase_deg" in inspect.signature(tm2d.Search.run).parameters
    src = inspect.getsource(tm2d)
    body = src[src.index("class Search"):]
    assert body.count("ctf_rows(") == 1, "every CTF row of the search through Search._ctf (its phase)"
    job = inspect.getsource(tm2d.run_templatematch) if hasattr(tm2d, "run_templatematch") else src
    assert job.count("phase_deg=") >= 2, "the job's searches (and their decoys) pass the micrograph's phase"


@needs_device
def test_template_match_finds_phase_plate_particles(sim_phase=90.0):
    """Particles imaged through a 90 deg phase plate: the search with the micrograph's phase finds them
    (2 of 4 here; 4 of 4 for the same particles without a plate searched at phase 0), at phase 0 (the templates' rings
    a half period off) none."""
    from celeris import tm2d
    from test_tm2d import atoms_map
    from celeris.abinitio import Volume, euler_to_matrix
    from celeris.engine import ctf_2d, freqs
    apix, H, W, df = 1.5, 360, 360, 12000.0
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    rng = np.random.default_rng(3)
    xy = [(x, y) for y in (90, 270) for x in (90, 270)]
    n = len(xy)
    A = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, n)), torch.tensor(np.degrees(np.arccos(rng.uniform(-1, 1, n)))),
                        torch.tensor(rng.uniform(-180, 180, n)))
    dev, b, P = gpu.default(), vol.shape[0], 256
    V = Volume(b, dev, pad=2, grid_correct=True)
    V.set_real(torch.as_tensor(vol))
    pr = torch.fft.irfft2(V.project(A.to(dev)), s=(b, b), norm="forward")
    big = torch.zeros(n, P, P, device=dev)
    o = P // 2 - b // 2
    big[:, o:o + b, o:o + b] = pr
    fy, fx = freqs(P, dev)
    p = torch.tensor([[df, df, 0.0, sim_phase, 0.0, 1.0]] * n, dtype=torch.float32, device=dev)
    im = torch.fft.irfft2(torch.fft.rfft2(big, norm="forward") * ctf_2d(p, optics, fy, fx, P * apix), s=(P, P),
                          norm="forward")
    sd = float(im[:, o:o + b, o:o + b].std())
    mic = torch.zeros(H + 2 * P, W + 2 * P, device=dev)
    for (x, y), t in zip(xy, im):
        mic[P + y - P // 2:P + y - P // 2 + P, P + x - P // 2:P + x - P // 2 + P] += t
    mic = -mic[P:P + H, P:P + W] + 0.6 * sd * torch.randn(H, W, generator=torch.Generator().manual_seed(1)).to(dev)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=0.0, mode="exhaustive",
                                   diameter_a=60.0, template_box_a=80.0, min_dist_frac=1.5, site_radius=3,
                                   false_positives=0.01, prescreen_z=0.0)
    S = tm2d.Search(vol, apix, s, (H, W), apix, optics, 60.0, gpu.default())
    from celeris.picking import match
    truth = np.array(xy, float) * apix
    z = {}
    for ph in (sim_phase, (sim_phase + 90.0) % 180.0):
        r = S.run(mic, apix, df, df, 0.0, phase_deg=ph)
        kept = r["z"] >= r["threshold"]
        mp, mr = match(r["xy_a"][kept], truth, 5.0)
        z[ph] = float(mr.mean())
    assert z[sim_phase] >= 0.5 and z[sim_phase] > z[(sim_phase + 90.0) % 180.0], z     # (measured: 0.5 vs 0)


def test_manualpick_and_filament_take_the_phase_shift(monkeypatch):
    """ManualPick's micrograph CTF had phase 0 (its phase flip inverted the bands a phase plate moves);
    the filament picker's |CTF| weighting ignored the phase. Both take the micrograph's phase_shift_deg."""
    import pandas as pd
    from celeris import filament, manualpick
    from celeris.picking import ctf_value
    monkeypatch.setattr(manualpick, "_mics", __import__("collections").OrderedDict())
    monkeypatch.setattr("celeris.maputil.read_micrograph", lambda p: np.zeros((8, 8), np.float32))
    row = next(pd.DataFrame(dict(movie_id=[4], path=["x.mrc"], apix=[1.0], defocus_u=[9000.0], defocus_v=[8800.0],
                                 defocus_angle=[10.0], ctf_fit_res=[4.0],
                                 meta=[json.dumps(dict(phase_shift_deg=72.5))])).itertuples())
    prj = SimpleNamespace(root="/nonexistent/m", abs=lambda p: p)
    _, _, ctf = manualpick.load_mic(prj, SimpleNamespace(id=2), row, "cpu")
    assert ctf.phase_shift == 72.5
    opt = Optics(300.0, 2.7, 0.1)
    c = filament._sin_chi(64, 64, 1.5, 9000.0, 8800.0, 10.0, opt, "cpu", phase_deg=72.5)
    assert torch.allclose(c, ctf_value(64, 64, 1.5, 9000.0, 8800.0, 10.0, opt, "cpu", 72.5), atol=1e-5)
    seen = []
    real = filament._sin_chi
    monkeypatch.setattr(filament, "_sin_chi", lambda *a, **k: seen.append(k.get("phase_deg")) or real(*a, **k))
    filament.ctf_weighted(torch.randn(64, 64), 1.5, ctf, opt)
    assert seen == [72.5]


def test_halves_test_is_symmetric():
    """The halves' rings apart with phases changed when the halves were swapped (0.839 vs 1.839 at a phase
    difference of 90 deg): the phase difference is a whole number of rings either way, so the nearest one is taken
    for the pair, as it is for either order."""
    opt = Optics(300.0, 0.01, 0.1)
    h1, h2 = (6000.0, 5900.0, 20.0), (6400.0, 6200.0, 40.0)
    for p1, p2 in ((0.0, 90.0), (10.0, 100.0), (30.0, 170.0), (5.0, 175.0)):
        ab = pp.null_rings_apart([h1, h2], opt, 30.0, 3.5, phases=[p1, p2])
        ba = pp.null_rings_apart([h2, h1], opt, 30.0, 3.5, phases=[p2, p1])
        assert ab == pytest.approx(ba, abs=1e-9), (p1, p2, ab, ba)
    assert pp.null_rings_apart([(10000, 10000, 0), (10000, 10000, 0)], opt, 30, 4.2, phases=[0.0, 90.0]) == \
        pytest.approx(0.5)


def _fake_search(monkeypatch, cands, leads):
    """estimate_ctf's phase search replaced: _search_ctf gives cands (best score first) as its refined starts, and
    _fit_resolution the lead given per start (by its defocus U)."""
    spots = None

    def search(ps, k, fy, fx, box_a, optics, res_lo, res_hi, df_range, deg, spot_z, env_deg=None, phase=None,
               starts=None):
        out = [(c[0], c[1], c[2], c[3], torch.zeros_like(k, dtype=torch.bool), c[4]) for c in cands]
        if starts is not None:
            starts.extend(out)
        return out[0]

    def fitres(ps, k, du, dv, an, *a, **kw):
        return 4.0, {"lead": leads[(round(du), round(an))]}
    monkeypatch.setattr(pp, "_search_ctf", search)
    monkeypatch.setattr(pp, "_fit_resolution", fitres)
    return spots


def test_a_start_outside_the_defocus_range_does_not_win(monkeypatch):
    """A refined start that the ridge walk took outside the defocus range (here 900 A in 1,000 - 50,000)
    won by its ring windows and the micrograph then failed "at a bound": starts inside the range rank first."""
    _fake_search(monkeypatch, [(0.9, 5000.0, 4900.0, 10.0, 60.0), (0.8, 900.0, 880.0, 10.0, 170.0)],
                 {(5000, 10): 4, (900, 10): 9})
    mic = torch.randn(512, 512)
    fit = pp.estimate_ctf(mic, 1.0, Optics(300.0, 0.01, 0.1), df_range=(1000.0, 50000.0), phase=(0.0, 180.0),
                          search_deg=4)
    assert fit.defocus_u == 5000.0 and fit.phase_shift == 60.0, (fit.defocus_u, fit.phase_shift)


def test_search_keeps_starts_inside_the_defocus_range(monkeypatch):
    """_search_ctf's refined starts are chosen among the walked scan maxima inside the defocus range."""
    walked = iter([(0.99, 800.0, 30.0), (0.95, 60000.0, 40.0), (0.9, 5000.0, 60.0), (0.85, 12000.0, 90.0),
                   (0.8, 30000.0, 120.0)] + [(0.1, 2000.0 + 10 * i, 10.0) for i in range(20)])
    refined = []
    monkeypatch.setattr(pp, "_scan_maxima", lambda S, phase, k: list(range(k)))
    monkeypatch.setattr(pp, "_walk_ridge", lambda *a, **k: next(walked))
    monkeypatch.setattr(pp, "_search_phase", lambda score, s0, d0, ph0, *a, **k: refined.append(d0) or
                        (s0, d0, d0, 0.0, None, ph0))
    n = 64
    fy = torch.fft.fftfreq(n) * n
    fx = torch.arange(n // 2 + 1, dtype=torch.float32)
    k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / (n * 2.0)
    ps = torch.rand(n, n // 2 + 1)
    pp._search_ctf(ps, k, fy, fx, n * 2.0, Optics(300.0, 0.01, 0.1), 30.0, 5.0, (1000.0, 50000.0), 4, 6.0,
                   phase=(0.0, 180.0), starts=[])
    assert refined and all(1000.0 * pl.BOUND_RATIO < d < 50000.0 / pl.BOUND_RATIO for d in refined), refined


def test_starts_apart_in_astigmatism_angle_are_both_judged(monkeypatch):
    """Two refined starts with the same defocus U / V and phase but astigmatism axes 90 deg apart are
    different fits: the second was skipped as "the same fit"."""
    _fake_search(monkeypatch, [(0.9, 8000.0, 7000.0, 10.0, 60.0), (0.85, 8000.0, 7000.0, 100.0, 60.0)],
                 {(8000, 10): 3, (8000, 100): 9})
    fit = pp.estimate_ctf(torch.randn(512, 512), 1.0, Optics(300.0, 0.01, 0.1), df_range=(1000.0, 50000.0),
                          phase=(0.0, 180.0), search_deg=4)
    assert fit.angle == 100.0, fit.angle


def test_ring_windows_follow_the_ctf_zeros_with_a_phase_plate():
    """The ring index of _fit_resolution's windows (phase plate): it steps at the CTF's zeros - the
    amplitude-contrast phase and the plate's shift counted before the phase is followed past the Cs turnover. Before,
    the amplitude-contrast phase was left out and the shift added after the reflection: beyond the turnover the
    windows' edges fell between zeros."""
    opt = Optics(300.0, 2.7, 0.1)
    lam, cs = opt.wavelength, opt.cs_mm * 1e7
    df, ph = 3000.0, 70.0
    s2 = torch.linspace(1e-6, 1 / 1.2 ** 2, 20000, dtype=torch.float64)
    chi = math.pi * lam * df * s2 - 0.5 * math.pi * cs * lam ** 3 * s2 * s2
    k3 = math.atan(opt.q0 / math.sqrt(1 - opt.q0 ** 2))
    ctf = torch.sin(chi + k3 + math.radians(ph))
    assert bool((s2 > df / (cs * lam * lam)).any()), "the band reaches past the turnover"
    ring = pp._ring_index(chi, s2, torch.full_like(s2, df), opt, ph)
    for r in torch.unique(ring):
        c = ctf[ring == r]
        c = c[c.abs() > 1e-6]
        assert bool((c > 0).all() or (c < 0).all()), int(r)
    # the index before: the reflection, then the shift, no amplitude contrast - a window straddles a zero
    old = torch.where(s2 > df / (cs * lam * lam), math.pi * df * df / (cs * lam) - chi, chi)
    old = ((old + math.radians(ph)) / math.pi).floor().long()
    assert any(not (bool((ctf[old == r] > 0).all()) or bool((ctf[old == r] < 0).all())) for r in torch.unique(old))


def test_refit_refuses_phase_plate_fit_without_a_ctf_fit():
    """RefitCtf with phase_plate fit and ctf none (its own or its source's) fitted no phase: refused, as
    MotionCtf refuses it."""
    from celeris import ctfrefit as cr
    for src_p, s in (({"ctf": "none"}, cr.RefitCtfSettings(phase_plate="fit")),
                     ({"phase_plate": "fit"}, cr.RefitCtfSettings(ctf="none")),
                     ({}, cr.RefitCtfSettings(phase_plate="fit", ctf="none"))):
        src = SimpleNamespace(type="MotionCtf", id=5, name="005_motionctf", params=dict(apix=1.0, **src_p))
        prj = SimpleNamespace(job=lambda ref, src=src: src, new_job=lambda t, p, inputs, label: SimpleNamespace(params=p))
        with pytest.raises(ValueError, match="ctf none"):
            cr.refit_job(prj, 5, s)


def test_zero_phase_imports_write_no_phase_keys():
    """An imported micrograph's CTF carries its phase_shift for the pickers (0 without a plate):
    Stats / catalog meta gain no phase_shift_deg / ctf_windows from it - those are a fitted phase's."""
    fit = pp.CTFFit(9000.0, 8800.0, 10.0, 4.0, 0.3, {})
    fit.phase_shift, fit.phase_given = 0.0, True
    st = pl._ctf_stats(fit, SimpleNamespace(exposure=None, regions=None))
    assert not {"phase_shift_deg", "ctf_windows"} & set(st)


def test_fitted_defocus_stays_in_its_project(monkeypatch):
    """The same for the defocus: this run's fitted defocus (_mem_ctf, read before the catalog row is
    written) was keyed by job and movie ids only: another project's job with the same id gave its defocus to this
    project's particles. Keyed by project too."""
    from celeris import pipeline_movie as pm
    monkeypatch.setattr(pm, "_mem_ctf", {})
    a = SimpleNamespace(id=77, root="/nonexistent/a", params={"patch_ctf": "auto"})
    b = SimpleNamespace(id=77, root="/nonexistent/b", params={"patch_ctf": "auto"})
    pm._mem_ctf[pm._phase_key(a.root, a.id, 3)] = (20000.0, 19000.0, 5.0, None)
    def catalog(job, mid):
        return dict(defocus_u=9000., defocus_v=8800., defocus_angle=10., meta="{}")
    xy = np.zeros((2, 2))
    prj_a, prj_b = SimpleNamespace(root=a.root), SimpleNamespace(root=b.root, micrograph=catalog)
    assert pm._local_ctf(prj_a, a, 3, xy)["defocus_u"].tolist() == [20000.0, 20000.0]
    assert pm._local_ctf(prj_b, b, 3, xy)["defocus_u"].tolist() == [9000.0, 9000.0]


def test_a_phase_at_the_window_end_is_a_bound():
    """A fitted shift at the end of a window narrower than a half period (steps clamped there, PHASE_WINDOW) wanted to
    go further: marked failed "at a bound", as a defocus at a bound of its range is. A full window folds its end to its
    start (no end); the start is a bound only when the user moved it from 0 (0: no shift, a physical value)."""
    rng = (1000.0, 50000.0)
    fit = lambda ph, win: pp.CTFFit(5000.0, 4900.0, 0.0, 4.0, 0.3, {"lead": 8}, phase_shift=ph, phase_range=win)
    assert "at a bound" in pl.ctf_fit_failed(fit(150.0, (20.0, 150.0)), 30.0, rng)
    assert pl.ctf_failed_code(pl.ctf_fit_failed(fit(149.8, (20.0, 150.0)), 30.0, rng)) == "bound"
    assert pl.ctf_fit_failed(fit(179.8, (0.0, 180.0)), 30.0, rng) == ""
    assert pl.ctf_fit_failed(fit(0.0, (0.0, 180.0)), 30.0, rng) == ""
    assert pl.ctf_fit_failed(fit(90.0, (0.0, 180.0)), 30.0, rng) == ""
    assert "at a bound" in pl.ctf_fit_failed(fit(20.0, (20.0, 150.0)), 30.0, rng)
    assert pl.ctf_fit_failed(pp.CTFFit(5000.0, 4900.0, 0.0, 4.0, 0.3, {"lead": 8}), 30.0, rng) == ""


def test_phase_shift_setting_and_old_jobs():
    from celeris.jobspec import coerce, settings_of, params_of
    from celeris.ctfrefit import refit_params, RefitCtfSettings
    cls = pl.MotionSettings
    p = params_of(cls(apix=1.0))
    assert p["phase_shift"] == "auto" and p["settings_version"] >= 2
    for mode in ("fit", "off", "auto"):
        assert coerce(cls, {"phase_shift": mode}) == {"phase_shift": mode}
    with pytest.raises(ValueError, match="phase_shift"):
        coerce(cls, {"phase_shift": "maybe"})
    with pytest.raises(ValueError, match="ctf none"):
        pl.check_motion(cls(1., ctf="none", phase_shift="fit"))
    for old, expected in (({}, "off"), ({"phase_plate": "fit"}, "fit"), ({"phase_shift": True}, "off")):
        job = SimpleNamespace(params=dict(old, apix=1.0))
        assert settings_of(job, cls).phase_shift == expected
    src = SimpleNamespace(params=p, id=2)
    assert pl.phase_range(refit_params(src, RefitCtfSettings(phase_plate="off"))) is None
    assert pl.phase_range(refit_params(src, RefitCtfSettings(phase_plate="fit"))) == (0., 180.)


@pytest.mark.parametrize("movie,sidecar,contents,plate", [
    ("a_Fractions.tiff", "a.xml", '<m xmlns:q="urn:test"><q:PhasePlateUsed>true</q:PhasePlateUsed></m>', True),
    ("b.eer", "b.xml", "<m><PhasePlate><Inserted>false</Inserted><Position>3</Position></PhasePlate></m>", False),
    ("c.mrc", "c.mrc.mdoc", "[ZValue = 0]\nPhasePlate = 1\n", True),
    ("d.mrc", "d.mdoc", "PhasePlatePosition = 3\n", False),
    ("k.mrc", "k.mdoc", "PhaseShift = 45\nPhasePlateType = Volta\n", False),
    ("l.eer", "l.xml", "<PhasePlate>Volta</PhasePlate>", False),
    ("o.eer", "o.xml", "<m><Key>-PhasePlate</Key><Value>1</Value></m>", False),
    ("p.eer", "p.xml", '<PhasePlate slot2="1">Volta</PhasePlate>', False),
    ("q.eer", "q.xml", '<PhasePlate><Slot2>1</Slot2></PhasePlate>', False),
    ("r.eer", "r.xml", '<PhasePlate><Inserted>0</Inserted><Inserted>1</Inserted></PhasePlate>', False),
    ("s.eer", "s.xml", "<m><Key>PhasePlateUsed</Key><Value>true</Value></m>", True),
    ("m.eer", "m.xml", '<PhasePlate state="Inserted">Volta</PhasePlate>', True),
    ("n.mrc", "n.mdoc", "; PhasePlate = 1\n// PhasePlate = 1\n", False),
    ("e.mrc", "e.mdoc", "PhasePlate = 0\nNote = Volta phase plate\n", False),
    ("f.eer", "f.xml", "<PhasePlate>true", False),
    ("g_EER.eer", "g.xml", "<m><PhasePlate><Inserted>true</Inserted></PhasePlate></m>", True),
    ("i.eer", "i.xml", '<PhasePlate enabled="true" inserted="false">Volta</PhasePlate>', False),
    ("j.mrc", "j.mdoc", "PhasePlateType = Volta\nPhasePlateInserted = 0\n", False),
    ("h.tif", "h.xml", "<m><PhasePlate><IsInserted>true</IsInserted></PhasePlate></m>", True),
])
def test_movie_phase_plate(tmp_path, movie, sidecar, contents, plate):
    from celeris.optics import movie_phase_plate
    (tmp_path / sidecar).write_text(contents)
    assert movie_phase_plate(str(tmp_path / movie)) is plate


@needs_device
@pytest.mark.parametrize("phase", [0, 45, 90, 120])
def test_motion_phase_recovery(phase):
    opt = Optics(300., 2.7, 0.1)
    mic = micrograph(20 + phase, 8500., phase, cs=2.7, contrast=0.8)
    fit = pp.estimate_ctf(mic, APIX, opt, phase_shift="fit" if phase else "auto", tile=256)
    assert abs((fit.defocus_u + fit.defocus_v) / 2 - 8500.) < 50.
    assert abs(fit.defocus_u - fit.defocus_v - 150.) < 50.
    assert _dphase(fit.angle, 30.) < 10.
    assert abs((fit.phase_shift or 0.) - phase) < 5.
    if phase:
        assert fit.profile["lead"] >= pp.NULL_WINDOWS
    else:
        plain = pp.estimate_ctf(mic, APIX, opt, tile=256)
        assert fit.phase_shift is None
        stats = pl._ctf_stats(fit, SimpleNamespace(exposure=None, regions=None))
        assert not {"phase_shift_deg", "ctf_windows", "ctf_phase_test"} & stats.keys()
        for key in ("defocus_u", "defocus_v", "angle", "fit_res_a", "score"):
            assert getattr(plain, key) == getattr(fit, key)


@needs_device
def test_auto_without_metadata_skips_the_phase_search(monkeypatch):
    opt = Optics(300., 2.7, .1)
    mic = micrograph(7, 8500., 90., cs=2.7, contrast=.8)
    monkeypatch.setattr(pp, "_phase_grid", lambda *a: pytest.fail("unrequested phase search"))
    fit = pp.estimate_ctf(mic, APIX, opt, phase_shift="auto", tile=256)
    assert fit.phase_shift is None and fit.phase_test is None


def test_sparse_phase_ctf_matches_full_grid():
    from celeris.engine import ctf_2d, freqs
    fy, fx = freqs(128, "cpu")
    opt = Optics(300., 2.7, .1)
    rows = torch.tensor([[6800., 6510., 22., 45., 0., 1.], [11100., 9500., 120., 117., 0., 1.]])
    band = torch.tensor([2, 56, 80, 970, 6720, 8043])
    expected = ctf_2d(rows, opt, fy, fx, 150.).flatten(1)[:, band]
    actual = pp._ctf2(*rows[:, :3].T, opt, fy, fx, 150., at=band, ph=rows[:, 3])
    torch.testing.assert_close(actual, expected.square())


@pytest.mark.parametrize("override,expected", [("", "fit"), ("off", "off"), ("auto", "auto")])
def test_refit_new_source_only_supplies_an_inherited_phase(tmp_path, override, expected):
    from celeris import scheduler
    from celeris.project import Project
    from test_particle_sets import _movies
    p = Project(str(tmp_path / "prj"))
    a, _ = _movies(p, tmp_path, "a", 1)
    b, _ = _movies(p, tmp_path, "b", 1)
    p.update_params(a, phase_shift="off")
    p.update_params(b, phase_shift="fit")
    job = scheduler.queue_job(p, "RefitCtf", {"micrographs": a.id}, {"phase_plate": override})
    edited = scheduler.change_inputs(p, job, {"micrographs": b.id})
    assert edited.params["phase_shift"] == expected
    assert edited.params["refit_phase_plate"] == override


def test_pending_replacement_is_scoped_to_one_project(tmp_path):
    from celeris import curate, miclimits
    from test_miclimits import _project
    a, ma = _project(tmp_path / "a", 1, [0.])
    b, mb = _project(tmp_path / "b", 1, [0.])
    mid = int(a.movies()["id"].iloc[0])
    for p, mc in ((a, ma), (b, mb)):
        miclimits.save(p, mc, {"phase_shift_deg": [None, 60.]})
        assert miclimits.verdicts(p, mc)[mid][0]
    fit = pp.CTFFit(8500., 8300., 30., 4., 1., {}, phase_shift=80.)
    curate.note_pending(ma, mid, "m0", fit, {"phase_shift_deg": 80.})
    try:
        assert not miclimits.panel_accepted(a, ma, mid)
        assert miclimits.panel_accepted(b, mb, mid)
    finally:
        curate.forget_pending(ma, mid)
    assert miclimits.verdicts(a, ma)[mid][0]


@pytest.mark.parametrize("xml", [
    '<PhasePlate enabled="true"/>',
    '<PhasePlate inserted="?" active="true"/>',
    '<Acquisition PhasePlateInserted="0e-8"><PhasePlateUsed>1</PhasePlateUsed></Acquisition>',
    '<PhasePlate><IsActive>false</IsActive><Inserted>1</Inserted></PhasePlate>',
    '<PhasePlateEnabled>true</PhasePlateEnabled>',
    '<m><PhasePlateUsed>true</PhasePlateUsed><PhasePlateEnabled>false</PhasePlateEnabled></m>',
    '<m><UsePhasePlate>true</UsePhasePlate><Phase_PlateUsed>true</Phase_PlateUsed></m>',
    '<m><!-- <PhasePlate>1</PhasePlate> --><Note>PhasePlate = 1</Note></m>',
])
def test_unconfirmed_xml_never_enables_phase(tmp_path, xml):
    from celeris.optics import movie_phase_plate
    (tmp_path / "m.xml").write_text(xml)
    assert not movie_phase_plate(tmp_path / "m.eer")


@pytest.mark.parametrize("source", ["relion", "cryosparc"])
@pytest.mark.parametrize("phase,expected", [(45., True), (0., False), (float("nan"), False)])
def test_phase_exposure_sidecars(tmp_path, source, phase, expected):
    from celeris.optics import phase_plate_metadata
    if source == "relion":
        (tmp_path / "m.star").write_text("data_micrographs\nloop_\n_rlnMicrographName #1\n_rlnPhaseShift #2\n"
                                          f"n.mrc 90\nm.mrc {phase}\n")
    else:
        cs = np.array([(b"n.mrc", 1.), (b">raw/m.mrc", np.radians(phase))],
                      dtype=[("micrograph_blob/path", "S32"), ("ctf/phase_shift_rad", "f4")])
        with (tmp_path / "m.cs").open("wb") as f:
            np.save(f, cs)
    path = tmp_path / "m.mrc"
    active, origin = phase_plate_metadata(path)
    assert active is expected and source in origin
    (tmp_path / "m.mrc.mdoc").write_text("PhasePlate = 0\n")
    assert not phase_plate_metadata(path)[0]


@pytest.mark.parametrize("kind", ["star_no_phase", "star_other_movie", "cs_no_phase", "cs_other_movie"])
def test_a_sidecar_stating_no_phase_for_the_movie_vetoes_no_stated_plate(tmp_path, kind):
    """A RELION / cryoSPARC table beside the movie without a phase column, or without a row of this movie: alone (or
    beside a file saying "no plate") the result is the code's before (a "no" naming the table, Stats
    phase_shift_source kept); it does not veto a plate that an EPU .xml beside the movie states."""
    from celeris.optics import phase_plate_metadata
    if kind.startswith("star"):
        col, val = ("_rlnPhaseShift #3\n", " 45") if kind == "star_other_movie" else ("", "")
        name = "n.mrc" if kind == "star_other_movie" else "m.mrc"
        (tmp_path / "m.star").write_text(f"data_micrographs\nloop_\n_rlnMicrographName #1\n_rlnDefocusU #2\n{col}"
                                          f"{name} 9000{val}\n")
    else:
        dt = [("micrograph_blob/path", "S32"), ("ctf/df1_A", "f4")]
        rows = [(b">raw/m.mrc", 9000.)]
        if kind == "cs_other_movie":
            dt, rows = dt + [("ctf/phase_shift_rad", "f4")], [(b"n.mrc", 9000., 1.)]
        with (tmp_path / "m.cs").open("wb") as f:
            np.save(f, np.array(rows, dtype=dt))
    table = "relion_star" if kind.startswith("star") else "cryosparc_cs"
    assert phase_plate_metadata(tmp_path / "m.mrc") == (False, table)
    (tmp_path / "m.xml").write_text('<Acquisition PhasePlateInserted="false"/>')
    assert phase_plate_metadata(tmp_path / "m.mrc") == (False, f"epu_xml, {table}")
    (tmp_path / "m.xml").write_text('<Acquisition PhasePlateInserted="true"/>')
    assert phase_plate_metadata(tmp_path / "m.mrc") == (True, "epu_xml")


def test_plate_requires_consistent_sources(tmp_path):
    from celeris.optics import phase_plate_metadata
    path = tmp_path / "m.mrc"
    (tmp_path / "m.xml").write_text('<Acquisition PhasePlateInserted="true"/>')
    assert phase_plate_metadata(path) == (True, "epu_xml")
    for val in ("off", "?", "0.0e-05", "1.5", "", "Volta"):
        (tmp_path / "m.mdoc").write_text(f"PhasePlate = {val}\n")
        assert phase_plate_metadata(path) == (False, "conflict: serialem_mdoc, epu_xml")
    (tmp_path / "m.mdoc").write_text("PhasePlateInserted = 1.0e+00\n")
    assert phase_plate_metadata(path) == (True, "serialem_mdoc, epu_xml")


@pytest.mark.parametrize("width", [0., .125, 1.])
def test_constrained_phase_window_does_not_guarantee_a_bound_failure(width):
    fit = pp.CTFFit(8500., 8300., 30., 4., 1., {"lead": 31},
                    phase_range=(42.375, 42.375 + width), phase_shift=42.375)
    assert not pl.ctf_fit_failed(fit, 30., (1000., 50000.))


def test_legacy_refit_figure_edit_keeps_offset_phase_window(tmp_path):
    from celeris.project import Project
    from celeris import scheduler
    from test_particle_sets import _movies
    p = Project(str(tmp_path / "prj"))
    src, _ = _movies(p, tmp_path, "a", 1)
    params = dict(src.params, refit_from=src.id, phase_plate="fit", phase_min_deg=-20., phase_max_deg=160.)
    for k in ("phase_shift", "settings_version"):
        params.pop(k, None)
    job = p.new_job("MotionCtf", params, [src], "legacy_refit")
    p.set_status(job, "queued")
    edited = scheduler.change_settings(p, job.id, {"figures": "all"})
    assert "phase_shift" not in edited.params and pl.phase_range(edited.params) == (-20., 160.)
    edited = scheduler.change_settings(p, job.id, {"phase_plate": "off"})
    assert pl.phase_range(edited.params) is None


def test_phase_table_conflicts_and_malformed_data(tmp_path):
    from celeris.optics import phase_plate_metadata
    movie = tmp_path / "a.mrc"
    star = tmp_path / "a.star"
    cs = tmp_path / "a.cs"
    star.write_text("data_micrographs\n_rlnPhaseShift 45\n")
    assert phase_plate_metadata(movie) == (True, "relion_star")
    for degrees, expected in [(45., True), (0., False), (80., False)]:
        with cs.open("wb") as f:
            np.save(f, np.array([(np.radians(degrees),)], dtype=[("ctf/phase_shift_rad", "f4")]))
        assert phase_plate_metadata(movie)[0] is expected
    cs.write_bytes(b"not an exposure")
    assert not phase_plate_metadata(movie)[0]


def test_wrong_movie_cannot_supply_a_shift(tmp_path):
    from celeris.optics import movie_phase_plate
    star = tmp_path / "a.star"
    for row in ["other.mrc 90", "a.mrc NaN", "a.mrc 0", "a.mrc ?"]:
        star.write_text("data_micrographs\nloop_\n_rlnMicrographName\n_rlnPhaseShift\n" + row + "\n")
        assert not movie_phase_plate(tmp_path / "a.mrc")


# Near-focus sweep through MotionCtf's acceptance checks (pipeline_movie._fit_ctf: ctf_fit_failed, the halves' null test,
# ctf_warning). The failure that matters is a wrong defocus / phase pair accepted with no failure and no warning.
# Synthetic micrographs as the usual ones (2048^2, tile 512, 1.05 A/px, 300 kV, Cs 2.7 mm, astigmatism 150 A),
# three noise / ice levels (signal fraction 0.8 or 0.3, B 40 or 150 A^2), the default defocus search (1,000 - 50,000 A,
# so the true 300 / 600 / 1,000 A are outside it and only a failure or a warning is right). Before PHASE_MIN_WINDOWS:
# 252 cases, 11 wrong fits accepted silently (10 with the true defocus below the search range, 2,000 A / 60 deg at
# 2,181 A / 43 deg), all with 1 - 2 decoy-tested windows; every right fit accepted had 3 or more. The full grid runs
# with CELERIS_PHASE_SWEEP=1 (~4 CPU-hours at 2 threads); three cases always.
SWEEP_COND = dict(clean=(0.8, 40.0), noisy=(0.3, 40.0), thick=(0.3, 150.0))
SWEEP_FULL = [(d, p, c, s) for d in (300., 600., 1000., 1500., 2000., 3000.) for p in (0., 30., 60., 90., 120., 150., 170.)
              for c in SWEEP_COND for s in (1, 2)] + [(1200., 140., "clean", 2)]     # (the review's 1,675 A / 63 deg)
SWEEP_FAST = [(600., 30., "clean", 2), (2000., 60., "thick", 2), (3000., 60., "clean", 1)]


def _sweep_gate(df, ph, cond, seed):
    """One sweep case through MotionCtf's checks: (fit, failure, warning, right)."""
    from celeris.pipeline_movie import BOUND_RATIO, MotionSettings, ctf_fit_failed, ctf_warning
    s = MotionSettings(apix=APIX)
    rng, band = (s.defocus_min_a, s.defocus_max_a), dict(res_lo=s.ctf_res_lo_a, res_hi=s.ctf_res_hi_a)
    contrast, b = SWEEP_COND[cond]
    img = micrograph(seed * 1000 + int(df) + int(ph), df, ph, n=2048, cs=2.7, contrast=contrast, bfac=b)
    opt = Optics(300.0, 2.7, 0.1)
    fit = pp.estimate_ctf(img, APIX, opt, df_range=rng, phase=(0.0, 180.0), phase_shift="fit", **band)
    why = ctf_fit_failed(fit, s.ctf_res_lo_a, rng)
    if not why:
        fit.null = pp.ctf_null(img, APIX, opt, fit, df_range=rng, phase=fit.phase_range, **band)
        why = ctf_fit_failed(fit, s.ctf_res_lo_a, rng)
    warn = "" if why else ctf_warning(fit)
    d = 0.5 * (fit.defocus_u + fit.defocus_v)
    right = df > rng[0] * BOUND_RATIO and abs(d - df) <= max(100.0, 0.05 * df) and \
        _dphase(0.0 if fit.phase_shift is None else fit.phase_shift, ph) <= 10.0
    return fit, why, warn, right


@needs_device
@pytest.mark.parametrize("df,ph,cond,seed", SWEEP_FAST if not os.environ.get("CELERIS_PHASE_SWEEP") else SWEEP_FULL)
def test_near_focus_wrong_fits_never_pass_silently(df, ph, cond, seed):
    fit, why, warn, right = _sweep_gate(df, ph, cond, seed)
    d = 0.5 * (fit.defocus_u + fit.defocus_v)
    assert right or why or warn, (d, fit.phase_shift, (fit.profile or {}).get("lead"))
    if (df, ph, cond, seed) == (3000., 60., "clean", 1):      # a right fit with its windows: accepted, no warning
        assert right and not why and not warn, (d, fit.phase_shift, why, warn)
    if not right and not why:                                 # the ones accepted before: the unresolved pair is named
        assert "trade against each other" in warn or "Thon rings" in warn or "ambiguous" in warn, warn


def test_unresolved_phase_warning_only_for_fitted_shifts():
    """PHASE_MIN_WINDOWS warns a fitted shift with fewer decoy-tested windows, never a plain fit or an import's shift."""
    from celeris.pipeline_movie import PHASE_MIN_WINDOWS, ctf_warning, ctf_warning_kind
    fit = pp.CTFFit(2300., 2250., 30., 6., 0.9, {"lead": PHASE_MIN_WINDOWS - 1}, rings=2.5, phase_shift=120.)
    assert ctf_warning_kind(fit)[0] == "phase_unresolved" and "trade against each other" in ctf_warning(fit)
    fit.profile = {"lead": PHASE_MIN_WINDOWS}
    assert ctf_warning(fit) == ""
    plain = pp.CTFFit(2300., 2250., 30., 6., 0.9, {"lead": 1}, rings=2.5)
    assert ctf_warning(plain) == ""
    given = pp.CTFFit(2300., 2250., 30., 6., 0.9, {"lead": 1}, rings=2.5, phase_shift=120.)
    given.phase_given = True
    assert ctf_warning(given) == ""
    few = pp.CTFFit(1500., 1450., 30., 6., 0.9, {"lead": 1}, rings=1.3, phase_shift=120.)
    assert ctf_warning_kind(few)[0] == "rings"           # (the ring warning first, as before)


def test_r5_plain_fits_never_warn_unresolved():
    """The near-focus warning needs a fitted phase: a plain fit's warning is the earlier text, text for text, over rings x
    windows x failed (pipeline_movie.ctf_warning)."""
    from celeris.pipeline_movie import MIN_RINGS, ctf_warning, ctf_warning_kind
    for rings in (None, 0.5, 1.3, 1.99, 2.0, 3.5):
        for lead in (0, 1, 2, 3, 6, 9):
            for failed in ("", "no rings"):
                fit = pp.CTFFit(2300., 2250., 30., 6., 0.9, {"lead": lead}, rings=rings)
                fit.failed = failed
                want = "" if (failed or rings is None or rings >= MIN_RINGS) else (
                    f"fewer than {MIN_RINGS:g} Thon rings in the fit band ({rings:.1f} at 2275 A): defocus not "
                    "constrained (a finer ctf_res_hi_a holds more)")
                assert ctf_warning(fit) == want
                assert ctf_warning_kind(fit)[0] in ("", "rings")


@pytest.mark.parametrize("stated,fitted,expected", [(230., 50., 230.), (50., 50., 50.), (-130., 50., 230.), (None, 50., 50.),
                                                     (180., 50., 50.), (0., 90., 90.), (359., 10., 190.), (float("nan"), 50., 50.)])
def test_a_fitted_phase_is_written_on_the_branch_the_sidecar_states(stated, fitted, expected):
    """The power repeats every 180 deg and the signed CTF changes sign: a table stating 230 deg (= -130) with a fit in
    0 - 180 of 50 deg is written as 230, so the CTF the particles get is the stated one, not its opposite."""
    from celeris.optics import stated_branch
    assert stated_branch(fitted, stated) == pytest.approx(expected)


def test_the_stated_branch_is_the_ctf_the_code_applies(tmp_path):
    """Checked against ctf_2d: phase 230 gives minus the CTF of phase 50 (same power); a table's 230 reaches the fit."""
    from celeris.engine import ctf_2d, freqs
    from celeris.optics import stated_branch, stated_plate_phase
    fy, fx = freqs(64, "cpu")
    opt = Optics(300., 2.7, .1)
    a = ctf_2d(torch.tensor([[8000., 8000., 0., 50., 0., 1.]]), opt, fy, fx, 150.)
    b = ctf_2d(torch.tensor([[8000., 8000., 0., 230., 0., 1.]]), opt, fy, fx, 150.)
    torch.testing.assert_close(b, -a)
    torch.testing.assert_close(b.square(), a.square())
    (tmp_path / "m.star").write_text("data_micrographs\nloop_\n_rlnMicrographName #1\n_rlnPhaseShift #2\nm.mrc 230\n")
    st = stated_plate_phase(str(tmp_path / "m.mrc"))
    assert st == pytest.approx(230.)
    c = ctf_2d(torch.tensor([[8000., 8000., 0., stated_branch(50., st), 0., 1.]]), opt, fy, fx, 150.)
    torch.testing.assert_close(c, b)
