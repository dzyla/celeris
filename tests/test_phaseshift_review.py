# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Independent phase_shift review cases. Run with CELERIS_DEVICE=cpu OMP_NUM_THREADS=1."""
import math

import numpy as np
import pytest
import torch

from celeris import ctflocal, ctfrefine, curate, micview, optics, pipeline_movie as pm, preprocess as pp
from celeris.engine import Optics
from celeris.project import Project


def test_zero_phase_with_background_keeps_the_plain_fit():
    from test_preprocess import _hump_micrograph
    image, apix = _hump_micrograph(35000., 2.)
    args = image, apix, Optics(300., 2.7, .1)
    plain = pp.estimate_ctf(*args, phase_shift="off")
    auto = pp.estimate_ctf(*args, phase_shift="auto")
    assert auto.phase_shift is None, (auto.phase_shift, auto.phase_test)
    assert (auto.defocus_u, auto.defocus_v, auto.angle) == (plain.defocus_u, plain.defocus_v, plain.angle)


@pytest.mark.parametrize("kind", ["stain", "ice"])
def test_coloured_noise_does_not_select_phase(kind):
    noise = np.random.default_rng(2).normal(size=(1024, 1024))
    k = np.hypot(np.fft.fftfreq(1024, 1.05)[:, None], np.fft.rfftfreq(1024, 1.05))
    amplitude = (1 + 5 * np.exp(-(k / .055) ** 2) if kind == "stain" else
                 1 + 1.5 * np.exp(-.5 * ((k - 1 / 3.7) / .035) ** 2))
    image = torch.from_numpy(np.fft.irfft2(np.fft.rfft2(noise) * amplitude).astype("f"))
    fit = pp.estimate_ctf(image, 1.05, Optics(300., 2.7, .1), tile=256, phase_shift="auto")
    assert fit.phase_shift is None, (fit.phase_shift, fit.phase_test)


def test_near_focus_plate_does_not_lose_all_windows():
    from test_phase_plate_ctf import micrograph
    image = micrograph(140, 3000., 120., cs=2.7, contrast=.8)
    # No sidecar accompanies this tensor. Only an explicit fit can request the plate model.
    args = image, 1.05, Optics(300., 2.7, .1)
    auto = pp.estimate_ctf(*args, tile=256, phase_shift="auto")
    plain = pp.estimate_ctf(*args, tile=256, phase_shift="off")
    assert auto.phase_shift is None and auto.phase_test is None
    assert (auto.defocus_u, auto.defocus_v, auto.score) == (plain.defocus_u, plain.defocus_v, plain.score)
    fit = pp.estimate_ctf(*args, tile=256, phase_shift="fit")
    assert fit.profile["lead"] >= pp.NULL_SKIP_WINDOWS
    assert abs((fit.defocus_u + fit.defocus_v) / 2 - 3000.) < 100., fit.phase_test
    assert fit.phase_shift == pytest.approx(120., abs=6.)


def test_retracted_plate_beats_plate_name(tmp_path):
    (tmp_path / "a.xml").write_text('<m><PhasePlate inserted="false">Volta</PhasePlate></m>')
    assert not optics.movie_phase_plate(str(tmp_path / "a.eer"))


def test_joined_panel_and_extraction_agree(tmp_path):
    from test_particle_sets import _movies, APIX
    from celeris.particlesets import _joined_micrographs
    p = Project(str(tmp_path / "prj"))
    a, _ = _movies(p, tmp_path, "a", 1)
    b, (mid,) = _movies(p, tmp_path, "b", 1)
    p.add_micrograph(b, mid, b.per_movie("Micrographs", p.movie(mid), ".mrc"), APIX, (2048, 2048),
                     pp.CTFFit(15000., 14000., 30., 4., 1., {}), dict(phase_shift_deg=78.25))
    job = p.new_job("ParticleSets", {}, [a, b], "join")
    mc = _joined_micrographs(p, job, [a, b], lambda *args: None)
    phase = pm._phase_columns(p, mc, mid, 1)["phase_shift"][0]
    assert phase == 78.25
    assert phase in [r.get("phase_shift_deg") for r in micview.mic_rows(p, mc)]


def test_catalog_replacement_reaches_running_reader(tmp_path):
    from test_miclimits import _project
    p, mc = _project(tmp_path, 1, [0.])
    p.update_params(mc, phase_shift="auto")
    mc = p.job(mc.id)
    mid = int(p.movies()["id"].iloc[0])
    assert pm._phase_columns(p, mc, mid, 1)["phase_shift"][0] == 0.
    p.add_micrograph(mc, mid, str(tmp_path / "m0.mrc"), 1., (64, 64),
                     pp.CTFFit(15000., 15000., 0., 4., 1., {}), dict(phase_shift_deg=80.))
    assert pm._phase_columns(p, mc, mid, 1)["phase_shift"][0] == 80.


def test_import_preserves_explicit_zero_without_a_nonzero_neighbour(tmp_path):
    from test_import_micrographs import _cs_project, _run
    _, raw, cs = _cs_project(tmp_path)
    rows = np.load(cs)
    rows["ctf/phase_shift_rad"] = np.radians([0., 0., np.nan])
    with open(cs, "wb") as f:
        np.save(f, rows)
    p = Project(str(tmp_path / "prj"))
    job = _run(p, "ImportMicrographs", ctf="cryosparc", ctf_file=cs, micrographs=raw)
    mc = p.job(job.params["micrographs_job"])
    table = curate.micrograph_table(p, mc)
    assert table["phase_shift_deg"].dropna().tolist() == [0., 0.]


def test_refine_adds_radian_residual_once_to_rows_and_table():
    theta = torch.tensor([[math.radians(5.)]])
    loc = dict(names=["phase"], theta=theta, theta_mic=theta, scale_mic=None, report=dict(applied_terms=["phase"]))
    hit = np.array([0])
    lp = ctflocal.per_particle(loc, hit)
    p0 = torch.tensor([[8500., 8300., 30., 70., 0., 1.]])
    tab = dict(uid=np.array([1]), movie=np.array([2]), phase_shift=np.array([70.]))
    assert ctfrefine._rows_with(p0, [0.], lp)[0, 3].item() == pytest.approx(75.)
    *_, out = ctfrefine._local_columns(None, None, tab, hit, tab["movie"], loc, lp, p0.numpy(), *p0.numpy()[:, :3].T)
    assert out["phase_shift"][0] == pytest.approx(75.)


def test_live_and_resumed_extraction_agree_for_fractional_window(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from test_miclimits import _project
    p, mc = _project(tmp_path, 1)
    p.update_params(mc, phase_shift="fit", phase_min_deg=42.375, phase_max_deg=42.375)
    mc = p.job(mc.id)
    mid = int(p.movies()["id"].iloc[0])
    phase = pp._phase_grid(pp.check_phase_range((42.375, 42.375)), "cpu").item()
    fit = pp.CTFFit(15000., 15000., 0., 4., 1., {}, phase_shift=phase)
    meta = pm._ctf_stats(fit, SimpleNamespace(exposure=None, regions=None))
    p.add_micrograph(mc, mid, str(tmp_path / "m0.mrc"), 1., (64, 64), fit, meta)
    monkeypatch.setattr(pm, "_mem_phase", {})
    pm._note_phase(mc, mid, fit)
    live = pm._phase_columns(p, mc, mid, 1)["phase_shift"][0]
    monkeypatch.setattr(pm, "_mem_phase", {})
    resumed = pm._phase_columns(p, mc, mid, 1)["phase_shift"][0]
    assert live == resumed


@pytest.mark.parametrize("candidate", [0., .75, 10., 170., 179., 180.])
def test_ambiguous_final_solution_repeats_plain_search(monkeypatch, candidate):
    """Even a full set of supported ring windows cannot establish the sign at an endpoint."""
    from types import SimpleNamespace
    calls = []

    def search(ps, k, *args, phase=None, starts=None):
        calls.append(phase)
        d = 6000. if phase else 8500.
        return .9, d, d, 0., torch.zeros_like(k, dtype=torch.bool), candidate if phase else None

    monkeypatch.setattr(pp, "_search_ctf", search)
    monkeypatch.setattr(pp, "_fit_resolution", lambda *a, **kw: (3.6, {"lead": 39}))
    fit = pp.estimate_ctf(torch.randn(256, 256), 1.05, Optics(300., 2.7, .1),
                          tile=256, phase_shift="fit", search_deg=4)
    assert calls == [(0., 180.), None]
    assert fit.phase_shift is None and fit.phase_range is None and fit.defocus_u == 8500.
    stats = pm._ctf_stats(fit, SimpleNamespace(exposure=None, regions=None))
    assert "phase_shift_deg" not in stats
    assert stats["ctf_phase_test"] == dict(applied=False, reason="ambiguous_sign", phase_deg=candidate)
    assert "ambiguous CTF sign" in stats["ctf_warning"]


def test_auto_without_phase_keeps_plain_extraction_schema(tmp_path):
    from test_miclimits import _project
    p, mc = _project(tmp_path, 1)
    p.update_params(mc, phase_shift="auto")
    mc = p.job(mc.id)
    mid = int(p.movies()["id"].iloc[0])
    assert pm._phase_columns(p, mc, mid, 2) == {}


def test_sign_warning_is_distinct_from_too_few_rings(tmp_path):
    from test_miclimits import _project
    p, mc = _project(tmp_path, 1)
    fit = pp.CTFFit(15000., 15000., 0., 4., 1., {"lead": 14}, rings=9.,
                    phase_test=dict(applied=False, reason="ambiguous_sign", phase_deg=179.))
    from types import SimpleNamespace
    stats = pm._ctf_stats(fit, SimpleNamespace(exposure=None, regions=None))
    assert micview._ctf_row(stats)["phase_ambiguous"]
    mid = int(p.movies()["id"].iloc[0])
    p.add_micrograph(mc, mid, str(tmp_path / "m0.mrc"), 1., (64, 64), fit, stats)
    warnings = " ".join(p.micrograph_stats(mc)["warnings"])
    assert "ambiguous" in warnings and "fewer than" not in warnings


def test_plain_auto_join_keeps_plain_schema(tmp_path):
    from test_particle_sets import _movies
    from celeris.particlesets import _joined_micrographs
    p = Project(str(tmp_path / "prj"))
    a, (mid,) = _movies(p, tmp_path, "a", 1)
    b, _ = _movies(p, tmp_path, "b", 1)
    job = p.new_job("ParticleSets", {}, [a, b], "join")
    mc = _joined_micrographs(p, job, [a, b], lambda *args: None)
    assert pm._phase_columns(p, mc, mid, 1) == {}


# Group 2. Keep the original controls above, including metadata-free auto == off.
@pytest.mark.parametrize("text, expected", [
    ("# PhasePlate = 1\n[FrameSet = 0]\nVoltage = 300\n", False),
    ("PhasePlate = 1\n# PhasePlate = 0\n", True),
])
def test_r2_mdoc_comments_are_not_acquisition_fields(tmp_path, text, expected):
    (tmp_path / "a.mrc.mdoc").write_text(text)
    assert optics.movie_phase_plate(tmp_path / "a.mrc") is expected


@pytest.mark.parametrize("xml", [
    '<PhasePlate enabled="true" state="Retracted">Volta</PhasePlate>',
    '<PhasePlate inserted="0.0">Volta</PhasePlate>',
])
def test_r2_retraction_overrides_plate_identity(tmp_path, xml):
    (tmp_path / "a.xml").write_text(xml)
    assert not optics.movie_phase_plate(tmp_path / "a.eer")


@pytest.mark.parametrize("initial, requested", [("off", "fit"), ("fit", "off")])
def test_r2_refit_mode_can_be_edited(tmp_path, initial, requested):
    from celeris import scheduler
    from test_particle_sets import _movies
    p = Project(str(tmp_path / "prj"))
    mc, _ = _movies(p, tmp_path, "x", 1)
    refit = scheduler.queue_job(p, "RefitCtf", {"micrographs": mc.id}, {"phase_plate": initial})
    edited = scheduler.change_settings(p, refit, {"phase_plate": requested})
    assert pm.phase_mode(p.job(edited.id).params) == requested


def test_r2_workflow_preserves_explicit_refit_mode(tmp_path):
    from celeris import jobworkflows, scheduler
    from test_particle_sets import _movies
    p = Project(str(tmp_path / "prj"))
    mc, _ = _movies(p, tmp_path, "x", 1)
    p.update_params(mc, phase_shift="off")
    refit = scheduler.queue_job(p, "RefitCtf", {"micrographs": mc.id}, {"phase_plate": "fit"})
    jobs = jobworkflows.capture(p, [mc.id, refit.id])["workflow"]["jobs"]
    step = next(j for j in jobs if j["type"] == "RefitCtf")
    assert step["values"].get("phase_plate") == "fit"


def _r2_replace_ctf(p, mc, mid, tmp_path):
    p.add_micrograph(mc, mid, str(tmp_path / "m0.mrc"), 1., (64, 64),
                     pp.CTFFit(8500., 8300., 30., 4., 1., {}), dict(phase_shift_deg=80.))


def test_r2_refocus_uses_one_catalog_revision(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from test_miclimits import _project
    monkeypatch.setattr(pm, "_ctf_cache", {})
    p, mc = _project(tmp_path, 1, [0.])
    p.update_params(mc, phase_shift="auto", patch_ctf="auto")
    mid = int(p.movies()["id"].iloc[0])

    def read():
        params = dict(micrographs=mc.id, refocus=100)
        return pm._refocus_ctf(p, SimpleNamespace(params={}), params, mid, np.array([[1., 1.]]))[0][0]

    np.testing.assert_equal(read(), [15000., 15000., 0., 0., 0., 1.])
    _r2_replace_ctf(p, mc, mid, tmp_path)
    np.testing.assert_equal(read(), [8500., 8300., 30., 80., 0., 1.])


def test_r2_replaced_phase_reaches_live_panel_gate(tmp_path, monkeypatch):
    from celeris import miclimits as ml
    from test_miclimits import _project
    monkeypatch.setattr(ml, "_verdicts", {})
    p, mc = _project(tmp_path, 1, [0.])
    mid = int(p.movies()["id"].iloc[0])
    limits = {"phase_shift_deg": [None, 60.]}
    ml.save(p, mc, limits)
    assert ml.panel_accepted(p, mc, mid)
    _r2_replace_ctf(p, mc, mid, tmp_path)
    assert not curate.judge(curate.micrograph_table(p, mc), limits)[0][0]
    assert not ml.panel_accepted(p, mc, mid)


def test_r2_placement_normalizes_missing_phase_in_mixed_ctfrefine(tmp_path):
    from celeris import export, placemol, placespa
    from test_particle_sets import _movies, _poses, APIX, BOX
    p = Project(str(tmp_path / "prj"))
    mc, mids = _movies(p, tmp_path, "x", 2)
    mid = mids[1]
    p.add_micrograph(mc, mid, mc.per_movie("Micrographs", p.movie(mid), ".mrc"), APIX, (2048, 2048),
                     pp.CTFFit(15100., 14100., 30., 4., 1., {}), dict(phase_shift_deg=75.))
    params = dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX,
                  particle_a=20., dark=False, picks=0)
    ex = p.new_job("Extract", params, [mc], "extract")
    rng = np.random.default_rng(77)
    xy = np.array([[240., 240.]])
    for mid in mids:
        cols = dict(score=np.ones(1), **pm._local_ctf(p, mc, mid, xy), **pm._phase_columns(p, mc, mid, 1))
        p.add_particles(ex, mid, xy, rng.normal(size=(1, BOX, BOX)).astype("f"), APIX, columns=cols)
    p.consolidate(ex)
    p.set_status(ex, "finished", {})
    tab = p.table(ex, "particles").read()
    poses = _poses(p, ex, tab["uid"], tab["movie"], "Refine3D", "poses", rng)
    # CtfRefine copies the optional phase column unchanged when local phase fitting is off.
    cr = p.new_job("CtfRefine", dict(params, refine=poses.id, particles=ex.id), [ex, poses], "cr")
    p.table(cr, "particles").write({k: v for k, v in tab.items() if k != "movie"}, tab["movie"])
    p.set_status(cr, "finished", {})
    expected = export.job_source(ex.path).ctf[:, 3]
    np.testing.assert_equal(expected, [0., 75.])
    rows, _ = placespa._rows(p, dict(job=cr.id, cls=0), placemol.PlaceMoleculesSettings())
    np.testing.assert_equal(rows["phase_shift"], expected)


@pytest.mark.parametrize("mode", ["fit", "off"])
def test_r2_v1_preset_keeps_explicit_plate_setting(mode):
    from celeris import jobpresets
    preset = jobpresets.check(dict(type="MotionCtf", version=1,
                                   values=dict(apix=1.1, dose_total=12., phase_plate=mode)))
    assert not preset["problems"]
    assert pm.MotionSettings(**preset["values"]).phase_shift == mode


def test_r2_plate_sidecar_follows_movie_path_mapping(tmp_path, monkeypatch):
    from celeris import pathmap
    if pathmap._windows():
        pytest.skip("simulates WSL opening a project made on Windows")
    monkeypatch.setattr(pathmap, "MOUNT", str(tmp_path))
    (tmp_path / "c").mkdir()
    movie = tmp_path / "c" / "a.mrc"
    movie.touch()
    movie.with_suffix(".mrc.mdoc").write_text("PhasePlate = 1\n")
    stored = r"C:\a.mrc"
    assert pathmap.located(stored, "movie") == str(movie)
    assert optics.movie_phase_plate(stored)


def test_r2_joined_micrograph_detail_matches_panel(tmp_path):
    import mrcfile
    from test_particle_sets import _movies, APIX
    from celeris.particlesets import _joined_micrographs
    p = Project(str(tmp_path / "prj"))
    a, _ = _movies(p, tmp_path, "a", 1)
    b, (mid,) = _movies(p, tmp_path, "b", 1)
    movie = p.movie(mid)
    path = b.per_movie("Micrographs", movie, ".mrc")
    with mrcfile.new(path) as m:
        m.set_data(np.random.default_rng(0).normal(size=(256, 256)).astype("f"))
    p.add_micrograph(b, mid, path, APIX, (256, 256), pp.CTFFit(8500., 8300., 30., 4., 1., {}),
                     dict(phase_shift_deg=78.25))
    job = p.new_job("ParticleSets", {}, [a, b], "join")
    mc = _joined_micrographs(p, job, [a, b], lambda *args: None)
    row = next(r for r in micview.mic_rows(p, mc) if r["stem"] == movie["stem"])
    assert row["phase_shift_deg"] == 78.25
    detail = micview.mic_detail(p.root, mc.id, movie["stem"], tile=128)
    assert detail["phase_shift_deg"] == row["phase_shift_deg"]


def test_r2_browser_and_curate_agree_on_supported_plate_rings(tmp_path):
    import json
    import subprocess
    from test_miclimits import JS, NODE, _project
    if not NODE:
        pytest.skip("needs Node")
    p, mc = _project(tmp_path, 1)
    mid = int(p.movies()["id"].iloc[0])
    meta = dict(phase_shift_deg=78.25, ctf_windows=9, ctf_rings=1.4)
    p.add_micrograph(mc, mid, str(tmp_path / "m0.mrc"), 1., (64, 64),
                     pp.CTFFit(1500., 1450., 30., 3.5, 1., {}), meta)
    limits = {"ctf_rings": [2., None]}
    accepted = curate.judge(curate.micrograph_table(p, mc), limits)[0][0]
    row = micview._ctf_row(meta)
    src = "const m=require(process.argv[1]); console.log(m.judge(...JSON.parse(process.argv[2])).n)"
    rejected = int(subprocess.check_output([NODE, "-e", src, JS, json.dumps([[row], limits])]))
    assert rejected == int(not accepted)


def test_r2_editing_figures_preserves_given_phase_on_rerun(tmp_path):
    from celeris import scheduler
    from test_import_micrographs import _cs_project, _run
    _, raw, cs = _cs_project(tmp_path, phase=True)
    p = Project(str(tmp_path / "prj"))
    imported = _run(p, "ImportMicrographs", ctf="cryosparc", ctf_file=cs, micrographs=raw)
    mc = p.job(imported.params["micrographs_job"])
    mid = int(p.movies()["id"].iloc[0])
    before = pm._phase_columns(p, mc, mid, 1)["phase_shift"]
    assert before[0] == pytest.approx(90.)
    edited = scheduler.change_settings(p, scheduler.queue_rerun(p, mc.id), {"figures": "all"})
    assert pm.given_ctf(p, edited, mid)["phase_shift_deg"] == pytest.approx(90.)
    np.testing.assert_equal(pm._phase_columns(p, edited, mid, 1).get("phase_shift"), before)


@pytest.mark.parametrize("second", [0., 45.])
def test_r2_micrograph_star_preserves_phase_limit_decisions(tmp_path, second):
    from celeris import export, importmics
    from test_import_micrographs import _cs_project, _run
    _, raw, cs = _cs_project(tmp_path)
    rows = np.load(cs)
    rows["ctf/phase_shift_rad"] = np.radians([0., second, np.nan])
    with open(cs, "wb") as f:
        np.save(f, rows)
    p = Project(str(tmp_path / "prj"))
    job = _run(p, "ImportMicrographs", ctf="cryosparc", ctf_file=cs, micrographs=raw)
    mc = p.job(job.params["micrographs_job"])
    before = curate.micrograph_table(p, mc)
    after, _ = importmics.read_relion(export.export(p, mc, "relion"))
    limits = {"phase_shift_deg": [1., None]}
    np.testing.assert_equal(curate.judge(after, limits)[0], curate.judge(before, limits)[0])


def test_r2_near_focus_fit_has_a_better_in_range_candidate():
    """The planted solution beats the returned fit in both window count and least-squares score."""
    from test_phase_plate_ctf import micrograph
    image = micrograph(110, 1500., 90., cs=2.7, contrast=.8).cpu()
    opt = Optics(300., 2.7, .1)
    fit = pp.estimate_ctf(image, 1.05, opt, tile=256, phase_shift="fit")
    ps = pp.power_spectrum(image, 1.05, 256).sqrt()
    fy, fx = pp.freqs(256, "cpu")
    box = 256 * 1.05
    k = torch.sqrt((fy[:, None] / box) ** 2 + (fx[None, :] / box) ** 2)
    keep = ~pp.spot_mask(ps, k, 6.)
    _, truth = pp._fit_resolution(ps, k, 1575., 1425., 30., opt, fy, fx, box, 30., 4, keep=keep, ph=90.)
    assert fit.profile["lead"] >= truth["lead"], (fit.defocus_u, fit.defocus_v, fit.angle, fit.phase_shift)


def test_r2_plate_sidecar_lookup_does_not_change_plain_beam_groups(tmp_path):
    """Lower-case _eer was not a stripped suffix for beam grouping on the earlier code."""
    from celeris import beamtilt
    paths = []
    for i in range(8):
        movie = tmp_path / f"mov{i}_eer.eer"
        movie.touch()
        paths.append(str(movie))
        (tmp_path / f"mov{i}.xml").write_text(
            f"<m><PhasePlateUsed>false</PhasePlateUsed><BeamShift><_x>{(i % 2) * .0001}</_x>"
            "<_y>0</_y></BeamShift></m>")
    assert not any(map(optics.movie_phase_plate, paths))
    np.testing.assert_equal(beamtilt.assign(paths)["group"], np.zeros(len(paths), np.int64))


# Group 3. Each test states the expected result, including during a catalog commit.
@pytest.mark.parametrize("xml", [
    '<PhasePlate enabled="true" inserted="0.000000e+00"/>',
    '<Acquisition PhasePlateInserted="false"><PhasePlateEnabled>true</PhasePlateEnabled></Acquisition>',
    '<PhasePlate enabled="true" isActive="false"/>',
])
def test_r3_negative_acquisition_state_vetoes_enabled(tmp_path, xml):
    (tmp_path / "a.xml").write_text(xml)
    assert not optics.movie_phase_plate(tmp_path / "a.eer")


def test_r3_pending_commit_does_not_bypass_live_gate(tmp_path, monkeypatch):
    """The writer commits between the panel reader's catalog query and pending lookup."""
    from celeris import miclimits
    from test_miclimits import _project
    p, mc = _project(tmp_path, 1, [0.])
    mid = int(p.movies()["id"].iloc[0])
    miclimits.save(p, mc, {"phase_shift_deg": [None, 60.]})
    assert miclimits.panel_accepted(p, mc, mid)
    fit = pp.CTFFit(8500., 8300., 30., 4., 1., {}, phase_shift=80.)
    curate.note_pending(mc, mid, "m0", fit, {"phase_shift_deg": 80.})
    pending_ids = curate.pending_ids

    def commit_and_read(job):
        _r2_replace_ctf(p, mc, mid, tmp_path)
        curate.forget_pending(mc, mid)
        return pending_ids(job)

    monkeypatch.setattr(curate, "pending_ids", commit_and_read)
    try:
        assert not miclimits.panel_accepted(p, mc, mid)
    finally:
        curate.forget_pending(mc)


def test_r3_live_auto_curate_rechecks_replaced_movie(tmp_path):
    from celeris.jobs import new_job
    from test_miclimits import _project
    p, mc = _project(tmp_path, 1, [0.])
    mid = int(p.movies()["id"].iloc[0])
    gate = new_job(p, "Curate", {"micrographs": mc.id}, dict(mode="auto", max_phase_shift_deg=60.))
    curate.run_curate(p, gate)
    p.update_params(gate, live=True)
    gate = p.job(gate.id)
    assert curate.is_live(gate) and curate.accepted(p, gate, mid)
    _r2_replace_ctf(p, mc, mid, tmp_path)
    assert not curate.judge(curate.micrograph_table(p, mc), p.summary_of(gate)["limits"])[0][0]
    assert not curate.accepted(p, gate, mid)


@pytest.mark.parametrize("lo,hi", [(-20., 160.), (0., 180.)])
def test_r3_figure_edit_preserves_legacy_phase_search(tmp_path, lo, hi, monkeypatch):
    from types import SimpleNamespace
    from celeris import scheduler
    from test_particle_sets import _movies
    p = Project(str(tmp_path / "prj"))
    src, _ = _movies(p, tmp_path, "a", 1)
    old = {k: v for k, v in src.params.items() if k not in ("settings_version", "phase_shift")}
    old.update(phase_plate="fit", phase_min_deg=lo, phase_max_deg=hi, patch_ctf="off", junk_mask="off")
    job = p.new_job("MotionCtf", old, [src.params["movies"]], "legacy")
    p.set_status(job, "queued")
    edited = scheduler.change_settings(p, job.id, {"figures": "all"})
    calls = []

    def estimate(*args, phase=None, phase_shift=None, **kwargs):
        calls.append((phase, phase_shift))
        return pp.CTFFit(8500., 8300., 30., 4., 1., {"lead": 9}, phase_shift=90., phase_range=phase)

    monkeypatch.setattr(pp, "estimate_ctf", estimate)
    mic = SimpleNamespace(sum=torch.zeros(64, 64), apix=1., exposure=None, regions=None)
    for j in (job, edited):
        s = pm.MotionSettings(**{k: v for k, v in j.params.items() if k in pm.MotionSettings.__dataclass_fields__})
        pm._fit_ctf(p, j, s, {"stem": "a"}, mic)
    assert calls[0] == calls[1]


def test_r3_fixed_phase_is_not_a_failed_search():
    """A known phase is fixed, so reaching the only admissible angle is inevitable."""
    fit = pp.CTFFit(8500., 8300., 30., 4., 1., {"lead": 31},
                    phase_range=(42.375, 42.375), phase_shift=42.375)
    assert not pm.ctf_fit_failed(fit, 30., (1000., 50000.))


def test_r3_one_window_can_hide_a_better_phase_solution():
    """Both independent halves support the planted basin, which the full search misses."""
    from test_phase_plate_ctf import micrograph
    image = micrograph(166, 1300., 145., cs=2.7, contrast=.8).cpu()
    opt = Optics(300., 2.7, .1)
    fit = pp.estimate_ctf(image, 1.05, opt, tile=256, phase_shift="fit")     # (preprocess.CTF_TILE_MIN)
    # Decoy-test the planted CTF on exactly the same masked spectrum.
    ps = pp.power_spectrum(image, 1.05, 256).sqrt()
    fy, fx = pp.freqs(256, "cpu")
    box = 256 * 1.05
    k = torch.sqrt((fy[:, None] / box) ** 2 + (fx[None, :] / box) ** 2)
    _, truth = pp._fit_resolution(ps, k, 1375., 1225., 30., opt, fy, fx, box, 30., 4,
                                  keep=~pp.spot_mask(ps, k, 6.), ph=145.)
    assert truth["lead"] >= pp.NULL_WINDOWS
    assert fit.profile["lead"] >= truth["lead"], (fit.phase_shift, fit.score)
    assert fit.phase_shift == pytest.approx(145., abs=15.)


def test_r3_v1_workflow_still_asks_for_the_phase_mode():
    from celeris import jobworkflows
    step = dict(key="mc", type="MotionCtf", version=1, values=dict(apix=1.05, dose_total=40.),
                ask=["phase_plate"], inputs={"movies": {"slot": "movies"}})
    checked = jobworkflows.check(dict(slots=[dict(name="movies")], jobs=[step]))
    assert not checked["broken"], checked["problems"]
    mc = checked["jobs"][0]
    assert mc["ask"] == ["phase_shift"], mc["problems"]


def test_r3_join_does_not_remove_refit_guard_on_supplied_phases(tmp_path):
    from celeris import particlesets, scheduler
    from test_import_micrographs import _cs_project, _run
    p = Project(str(tmp_path / "prj"))
    sources = []
    for label in ("a", "b"):
        folder = tmp_path / label
        folder.mkdir()
        _, raw, cs = _cs_project(folder, phase=True)
        imp = _run(p, "ImportMicrographs", ctf="cryosparc", ctf_file=cs, micrographs=raw)
        sources.append(p.job(imp.params["micrographs_job"]))
    job = p.new_job("ParticleSets", {}, sources, "join")
    joined = particlesets._joined_micrographs(p, job, sources, lambda *args: None)
    mid = int(p.micrographs(joined)["movie_id"].iloc[0])
    assert pm._phase_columns(p, joined, mid, 1)["phase_shift"][0] == pytest.approx(90.)
    for mc in (sources[0], joined):
        with pytest.raises(ValueError, match="phase"):
            scheduler.queue_job(p, "RefitCtf", {"micrographs": mc.id}, {})


# Group 4.
def test_r4_live_curate_gate_reads_the_catalog_once_per_pass(tmp_path):
    """A live auto Curate gate with an ice limit: one _takes pass over N micrographs reads the table once and judges from its cache (500 micrographs: 0.09 s, 2000:
    0.33 s per pass; reading N full tables took 1.8 s and 16.5 s)."""
    from celeris import pipeline
    from celeris.jobs import new_job
    from test_miclimits import _project
    n = 20
    p, mc = _project(tmp_path, n)
    ids = p.movies()["id"].astype(int).tolist()
    gate = new_job(p, "Curate", {"micrographs": mc.id}, dict(mode="auto", max_ice_a=200.))
    curate.run_curate(p, gate, log=lambda *a: None)
    p.update_params(gate, live=True)
    pick = p.new_job("Pick", dict(curate=gate.id, micrographs=mc.id), [mc, p.job(gate.id)], "pick")
    read, rows = p.micrographs, []

    def counted(*a, **kw):
        df = read(*a, **kw)
        rows.append(len(df))
        return df
    p.micrographs = counted
    pipeline._takes(p, [p.job(pick.id)], ids, write=True)
    assert sum(rows) <= 3 * n, (len(rows), sum(rows))


def test_r4_join_of_fitted_plate_sets_keeps_the_refit_guard(tmp_path):
    """Two MotionCtf jobs with phase_shift fit (fitted, not imported, 90 deg) joined: Extract reads 90 deg from the
    joined catalog, but a default RefitCtf of the join (empty = the source's mode) becomes off and refits plate data
    without a phase. On either source the same refit keeps fit. Either refuse like a supplied-phase join or keep fit."""
    from celeris import particlesets, scheduler
    from test_particle_sets import _movies, APIX
    p = Project(str(tmp_path / "prj"))
    sources = []
    for label in ("a", "b"):
        mc, (mid,) = _movies(p, tmp_path, label, 1)
        p.update_params(mc, phase_shift="fit")
        p.add_micrograph(mc, mid, mc.per_movie("Micrographs", p.movie(mid), ".mrc"), APIX, (2048, 2048),
                         pp.CTFFit(8500., 8300., 30., 4., 1., {}, phase_shift=90.),
                         dict(phase_shift_deg=90., phase_shift_source="fit", ctf_windows=10))
        sources.append(p.job(mc.id))
    own = scheduler.queue_job(p, "RefitCtf", {"micrographs": sources[0].id}, {})
    from celeris.pipeline_settings import phase_mode
    assert phase_mode(own.params) == "fit"
    job = p.new_job("ParticleSets", {}, sources, "join")
    joined = particlesets._joined_micrographs(p, job, sources, lambda *args: None)
    assert pm._phase_columns(p, joined, mid, 1)["phase_shift"][0] == 90.
    try:
        refit = scheduler.queue_job(p, "RefitCtf", {"micrographs": joined.id}, {})
    except ValueError as e:
        assert "phase" in str(e)
    else:
        assert phase_mode(refit.params) == "fit"
