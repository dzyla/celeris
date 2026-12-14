# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Negative stain through the project jobs (docs/guide-negative-stain.md): single-image micrographs of any size through
MotionCtf (no motion, not cut short), the CTF modes (none: nothing fitted, CTF = 1 everywhere; flip: sign of the CTF),
Extract taking the Pick job's contrast, the stain defaults of the jobs after a stain MotionCtf job, a plain stack
imported without CTF, and the 3D jobs' contrast (inherited from 2D). A few seconds on the CPU
(CELERIS_DEVICE=cpu) or a GPU.

    pytest -q tests/test_negative_stain.py
"""
import os
from types import SimpleNamespace

import mrcfile
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import pipeline as pl
from celeris.project import Project

APIX, DIAM = 4.0, 120.0


def _stain_micrograph(rng, ny, nx, n=12):
    """White particles (stain: protein brighter than the background) on noise."""
    yy, xx = np.mgrid[:ny, :nx]
    img = np.zeros((ny, nx), np.float32)
    s = DIAM / APIX / 4
    pos = []
    while len(pos) < n:
        p = rng.uniform(DIAM / APIX, [nx - DIAM / APIX, ny - DIAM / APIX])
        if all(np.hypot(*(p - q)) > 1.4 * DIAM / APIX for q in pos):
            pos.append(p)
    for x, y in pos:
        img += 1.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img + rng.standard_normal(img.shape).astype(np.float32)


def _write(path, a, apix=APIX):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(np.asarray(a, np.float32))
        f.voxel_size = apix


def _stain_project(tmp_path, shapes=((384, 384), (288, 384), (384, 384)), **mc):
    rng = np.random.default_rng(0)
    paths = []
    for i, sh in enumerate(shapes):
        p = str(tmp_path / "raw" / f"mic{i}.mrc")
        _write(p, _stain_micrograph(rng, *sh))
        paths.append(p)
    from celeris.moviejobs import ImportSettings, import_job
    prj = Project(str(tmp_path / "prj"))
    imp = import_job(prj, ImportSettings(movies=str(tmp_path / "raw")))
    s = pl.MotionSettings(apix=APIX, patches=0, figures="none", **{"ctf": "none", "stain": True, **mc})
    m = pl.motion_job(prj, imp, s)
    return prj, imp, m


def test_frames_of_a_single_image_is_one():
    """The cut-short check read a single image's height as its frame count (shape[0] of (ny, nx))."""
    assert pl.frames_of((4096, 4096)) == 1 and pl.frames_of((1, 4096, 4096)) == 1 and pl.frames_of((40, 8, 8)) == 40


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_single_images_no_ctf_through_extract(tmp_path):
    """Micrographs of different heights (288 after 384 rows: the old check skipped it as 'cut short') go through
    MotionCtf with no motion and no CTF; Pick / Extract take the stain contrast; the particles have no CTF."""
    prj, imp, mc = _stain_project(tmp_path)
    assert prj.summary_of(imp).get("single_images") is True
    out = pl.run(prj, [mc], log=lambda *a: None)
    assert out["processed"] == 3
    mi = prj.micrographs(mc)
    assert len(mi) == 3 and (mi["defocus_u"] == 0).all() and mi["ctf_fit_res"].isna().all()
    import json
    meta = [json.loads(m) for m in mi["meta"]]
    assert all(m["frames"] == 1 and m["motion_path_a"] is None and m["ctf_score"] is None for m in meta)
    o = pl.optics_of(prj, mc)
    assert o.no_ctf and not o.phase_flip
    summ = prj.summary_of(prj.job(mc.id))
    assert "defocus_a" not in summ and not any("defocus" in w for w in summ.get("warnings", []))
    # the stain defaults: Pick looks for white particles, Extract takes the Pick job's contrast
    from celeris.jobs import new_job
    pj = new_job(prj, "Pick", {"micrographs": mc.id}, {"diameter_a": DIAM, "figures": "none"})
    assert pj.params["dark"] is False
    ex = pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM))
    assert ex.params["dark"] is False                          # "pick": the Pick job's, stored as used
    assert ex.params["src_box"] * APIX >= 1.5 * DIAM and ex.params["src_box"] * APIX < 1.5 * DIAM + 40   # no CTF spread
    pl.run(prj, [pj, ex], log=lambda *a: None)
    from celeris.jobs import particle_source
    src = particle_source(prj, ex)
    assert src.N > 10 and src.optics.no_ctf
    imgs = src.read_all()
    c = ex.params["box"] // 2
    assert imgs[:, c - 2:c + 2, c - 2:c + 2].mean() > imgs[:, :3, :3].mean()     # protein white, not inverted
    from celeris.export import relion_particle_blocks
    assert "rlnDefocusU" not in relion_particle_blocks(prj, prj.job(ex.id))["particles"]
    # Curate: no CTF values to judge (defocus 0 is no measurement): its default limits keep every micrograph
    from celeris import curate
    df = curate.micrograph_table(prj, mc)
    ok, _ = curate.judge(df, curate.limits(curate.CurateSettings(), df))
    assert ok.all()


def test_movies_need_a_dose_single_images_do_not(tmp_path):
    rng = np.random.default_rng(1)
    _write(str(tmp_path / "mov" / "m0.mrc"), rng.standard_normal((4, 64, 64)))
    from celeris.moviejobs import ImportSettings, import_job
    prj = Project(str(tmp_path / "prj"))
    imp = import_job(prj, ImportSettings(movies=str(tmp_path / "mov")))
    with pytest.raises(ValueError, match="dose"):
        pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0))
    assert pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=40)).params["dose_total"] == 40


def test_phase_flip_is_the_sign_of_the_ctf():
    from celeris.engine import Optics, ctf_2d, freqs
    fy, fx = freqs(64, "cpu")
    p = torch.tensor([[15000.0, 14000.0, 30.0, 0.0, 0.0, 1.0]])
    full = ctf_2d(p, Optics(300, 2.7, 0.1), fy, fx, 64 * 2.0)
    flip = ctf_2d(p, Optics(300, 2.7, 0.1, phase_flip=True), fy, fx, 64 * 2.0)
    none = ctf_2d(p, Optics(300, 2.7, 0.1, no_ctf=True), fy, fx, 64 * 2.0)
    assert torch.equal(flip, torch.sign(full)) and torch.equal(none, torch.ones_like(full))


def test_flip_mode_reaches_the_particle_source(tmp_path):
    """A MotionCtf job with ctf flip: every particle job's optics phase-flip only (export.job_source)."""
    prj, imp, mc = _stain_project(tmp_path, shapes=((256, 256),), ctf="flip")
    o = pl.optics_of(prj, mc)
    assert o.phase_flip and not o.no_ctf
    assert pl.ctf_mode(mc.params) == "flip" and pl.is_stain(prj, mc)


def test_stain_defaults(tmp_path):
    """Jobs after a stain MotionCtf job start from stain defaults (stain.py); given settings win; cryo jobs keep
    theirs."""
    from celeris import stain
    from celeris.jobs import new_job
    prj, imp, mc = _stain_project(tmp_path, shapes=((256, 256),))
    assert stain.defaults(prj, "Pick", {"micrographs": mc.id})["settings"] == {"dark": False, "blob_shape": "disk",
                                                                               "region_filter": False,
                                                                               "template_ctf": False,
                                                                               "noise_floor": 0.0, "min_score": 0.0}
    from celeris.jobworkflows import context          # the form (/api/project/context) shows it, and a job made
    assert context(prj, "Pick", {"micrographs": mc.id})["settings"]["template_ctf"] is False   # without it runs it
    assert new_job(prj, "Pick", {"micrographs": mc.id}, {"diameter_a": 90.0}).params["template_ctf"] is False
    assert new_job(prj, "Pick", {"micrographs": mc.id}, {"diameter_a": 90.0, "template_ctf": True}).params["template_ctf"]
    assert stain.defaults(prj, "Curate", {"micrographs": mc.id})["settings"] == {"max_ctf_fit_a": 0.0, "drop_failed_ctf": False}
    assert new_job(prj, "Curate", {"micrographs": mc.id}, {}).params["max_ctf_fit_a"] == 0.0
    assert new_job(prj, "Pick", {"micrographs": mc.id}, {"diameter_a": 90.0, "dark": True}).params["dark"] is True
    cryo = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, figures="none"))
    assert stain.defaults(prj, "Pick", {"micrographs": cryo.id})["settings"] == {}
    assert new_job(prj, "Curate", {"micrographs": cryo.id}, {}).params["max_ctf_fit_a"] == 10.0


def test_import_plain_stack_without_ctf(tmp_path):
    """A plain .mrcs (no micrographs, no coordinates, no CTF) imports as no CTF, each particle its own position."""
    from celeris.importparticles import import_particles
    from celeris.jobs import particle_source
    rng = np.random.default_rng(2)
    r = np.arange(48) - 24
    blob = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / 50.0).astype(np.float32)
    _write(str(tmp_path / "stack.mrcs"), 3 * blob[None] + rng.standard_normal((40, 48, 48)), apix=3.0)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, str(tmp_path / "stack.mrcs"), log=lambda *a: None))
    mc = prj.job(ex.params["micrographs"])
    assert pl.ctf_mode(mc.params) == "none" and pl.no_ctf(prj, ex)
    p = prj.particles(ex)
    assert len(p) == 40 and p["uid"].nunique() == 40 and (p["defocus_u"] == 0).all()
    src = particle_source(prj, ex)
    assert src.optics.no_ctf and src.N == 40 and abs(src.apix - 3.0) < 1e-6
    assert not prj.summary_of(ex)["inverted"]                   # white already


def test_3d_contrast_follows_the_extraction(tmp_path):
    """A project's stack is white as Extract wrote it: a 3D job never guesses (engine ensure_polarity is not called),
    not even after a Class2D whose automatic guess inverted (summary inverted, as earlier versions did); a Class2D told to
    invert (invert yes: stain extracted as cryo) is followed by the 3D jobs on the same stack."""
    from celeris.jobs import decide_contrast
    prj = Project(str(tmp_path / "prj"))
    ex = prj.new_job("Extract", dict(picks=0, micrographs=0, dark=True), [], "x")
    c2 = prj.new_job("Class2D", dict(particles=ex.id), [ex], "c")
    prj.set_status(c2, "finished", dict(inverted=True))
    called = []

    def clf():
        return SimpleNamespace(flip=False, _polarity_done=False, ensure_polarity=lambda: called.append(1))
    r3 = prj.new_job("Refine3D", dict(particles=c2.id), [c2], "r")
    c = clf()
    assert decide_contrast(prj, r3, c, log=lambda *a: None) is False and not c.flip and c._polarity_done
    assert prj.job(r3.id).params["contrast_inverted"] is False
    c2y = prj.new_job("Class2D", dict(particles=ex.id, invert="yes"), [ex], "cy")
    prj.set_status(c2y, "finished", dict(inverted=True))
    r4 = prj.new_job("Refine3D", dict(particles=c2y.id), [c2y], "r2")
    c = clf()
    assert decide_contrast(prj, r4, c, log=lambda *a: None) is True and c.flip
    r5 = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "r3")
    assert decide_contrast(prj, r5, clf(), log=lambda *a: None) is False
    assert not called


def test_engine_takes_a_project_stack_as_white():
    """A source from a project job (kind "celeris") is not guessed: a dark-looking average stays as stored; outside
    a project the outer-edge rule (proteincontrast) decides; invert yes / no still force it."""
    from celeris.engine import Classifier2D
    for kind, force, want in (("celeris", 0, False), ("celeris", -1, True), ("stack", 1, False)):
        e = Classifier2D.__new__(Classifier2D)
        e.p, e.source_kind, e.log = SimpleNamespace(polarity=force), kind, (lambda *a: None)
        e._check_polarity(None)
        assert e.flip is want, (kind, force)


def test_untrusted_ctf_fit_rules():
    """A CTF fit with no agreeing rings (fit resolution = the band's low end) or a defocus at a bound of the search
    range is flagged; with ctf flip its micrograph gets defocus 0, which every phase-flipping job reads as CTF = 1."""
    from celeris import preprocess as pp
    from celeris.engine import Optics, ctf_2d, freqs
    fit = lambda du, res: pp.CTFFit(du, du, 0.0, res, 0.9, {})
    assert pl.ctf_fit_failed(fit(20000.0, 6.0), 30.0, (1000.0, 50000.0)) == ""
    assert "rings" in pl.ctf_fit_failed(fit(20000.0, 30.0), 30.0, (1000.0, 50000.0))
    assert "bound" in pl.ctf_fit_failed(fit(1010.0, 8.0), 30.0, (1000.0, 50000.0))
    assert "bound" in pl.ctf_fit_failed(fit(49900.0, 8.0), 30.0, (1000.0, 50000.0))
    # close to focus but well inside the (log-spaced) search: right fits of simulated micrographs at 1,500 / 1,900 A
    # were flagged by a margin of 2 % of the range (980 A)
    assert pl.ctf_fit_failed(fit(1500.0, 6.0), 30.0, (1000.0, 50000.0)) == ""
    assert pl.ctf_fit_failed(fit(1900.0, 6.0), 30.0, (1000.0, 50000.0)) == ""
    assert pl.ctf_fit_failed(fit(48000.0, 6.0), 30.0, (1000.0, 50000.0)) == ""
    assert pl.ctf_fit_failed(pl.no_ctf_fit(), 30.0, (1000.0, 50000.0)) == ""          # ctf none: nothing to judge
    f = pl._distrust(fit(20000.0, 30.0), "no rings", flip=True)
    assert f.failed and f.defocus_u == f.defocus_v == 0 and f.failed_fit["defocus_u"] == 20000.0
    f = pl._distrust(fit(20000.0, 30.0), "no rings", flip=False)       # ctf fit: flagged, values kept (Curate judges)
    assert f.failed and f.defocus_u == 20000.0 and f.failed_fit is None
    fy, fx = freqs(64, "cpu")
    p = torch.tensor([[15000.0, 14000.0, 30.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    c = ctf_2d(p, Optics(120, 2.7, 0.1, phase_flip=True), fy, fx, 64 * 4.0)
    assert (c[0] < 0).any() and torch.equal(c[1], torch.ones_like(c[1]))


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_failed_ctf_fits_are_flagged_and_not_flipped(tmp_path, monkeypatch):
    """Micrographs whose CTF fit finds no Thon rings (estimate_ctf's fit resolution = the band's low end; made
    certain here, a fit on noise may lock onto a chance ring) through MotionCtf with ctf flip: each fit is flagged
    per micrograph (Stats json, catalog meta, the page's rows) and in the job's warnings, and its micrograph is not
    phase-flipped (defocus 0 in the catalog: picking and the particle jobs use CTF = 1 for it)."""
    import json
    from celeris import preprocess as pp
    real = pp.estimate_ctf

    def no_rings(*a, **k):
        f = real(*a, **k)
        f.fit_res_a = float(k.get("res_lo", 30.0))
        return f
    monkeypatch.setattr(pp, "estimate_ctf", no_rings)
    prj, imp, mc = _stain_project(tmp_path, shapes=((640, 640), (640, 640)), ctf="flip")
    pl.run(prj, [mc], log=lambda *a: None)
    mi = prj.micrographs(mc)
    meta = [json.loads(m) for m in mi["meta"]]
    assert all(m.get("ctf_failed") for m in meta) and all("defocus_u" in m["ctf_failed_fit"] for m in meta)
    assert (mi["defocus_u"] == 0).all() and (mi["defocus_v"] == 0).all()
    summ = prj.summary_of(prj.job(mc.id))
    assert summ["ctf_failed_micrographs"] == 2 and any("not phase-flipped" in w for w in summ["warnings"])
    assert "defocus_a" not in summ                     # no defocus statistics from untrusted fits
    from celeris import micview
    st = json.load(open(micview._stats_files(prj, prj.job(mc.id))[0], encoding="utf-8"))
    assert micview._ctf_row(st)["ctf_failed"]


def _panel_project(tmp_path, stain, ctf="flip", n=6):
    """A MotionCtf job of n micrographs as a stain chain's look (120 kV, CTF fits at 9-11 A); micrograph 0's untrusted
    fit set to defocus 0 (not phase-flipped, pipeline._distrust); with ctf none every CTF value is 0."""
    from celeris import preprocess as pp
    prj = Project(str(tmp_path / ("stain" if stain else "cryo")))
    movies = []
    for i in range(n):
        f = tmp_path / "raw" / f"m{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 64)
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = prj.new_job("MotionCtf", dict(stain=stain, ctf=ctf, kv=120.0), [imp], "mc")
    prj.set_status(mc, "finished", {})
    for k, mid in enumerate(prj.movies()["id"]):
        meta = dict(exposure_e_a2=40.0, ctf_score=0.3)
        df, res = (15000.0, 9.0 + 2.0 * k / n)
        if ctf == "none":
            df, res = 0.0, 0.0
        elif k == 0:
            df, res = 0.0, 30.0
            meta.update(ctf_failed="no Thon rings agree with the fit",
                        ctf_failed_fit=dict(defocus_u=14000.0, defocus_v=14000.0, angle=0.0, fit_res_a=30.0))
        prj.add_micrograph(mc, int(mid), str(tmp_path / f"m{k}.mrc"), 3.31, (64, 64),
                           pp.CTFFit(df, df, 0.0, res, 1.0, {}), meta=meta)
    return prj, mc


@pytest.mark.parametrize("ctf", ["flip", "none"])
def test_extract_panel_limits_keep_stain_micrographs(tmp_path, ctf):
    """An Extract job's default micrograph_limits ("panel": the panel's limits, unsaved = Curate's defaults) keep every
    micrograph of a stain chain: no CTF-fit limit on stain (stain.DEFAULTS Curate), a defocus set to 0 for an untrusted
    fit and CTF values of ctf none are no measurements. NF155 (EMPIAR-11400): the 8 A default left out all 88."""
    from celeris import miclimits as ml
    prj, mc = _panel_project(tmp_path, stain=True, ctf=ctf)
    st = ml.state(prj, mc)
    assert st["limits"]["ctf_fit_a"] == [None, None] and st["defaults"]["ctf_fit_a"] == [None, None]
    assert st["limits"]["defocus_a"] == [None, 40000.0]      # the other defaults stay (under 3,000 A: a flag)
    assert "ctf_fit_a" not in st["flags"] and st["flags"]["defocus_a"] == [3000.0, None]     # no fit limit: no fit flag
    ex = prj.new_job("Extract", dict(micrographs=mc.id, micrograph_limits="panel"), [mc], "ex")
    g = ml.Gate(prj, mc, ex)
    g.prefetch()
    assert all(g.accepted(int(i)) for i in prj.movies()["id"]), ml.left_out(ex)
    assert ml.panel_report(prj, mc) is None


def test_extract_panel_limits_unchanged_on_cryo(tmp_path):
    """The same micrographs not marked stain keep the cryo-EM CTF-fit default: fits worse than 10 A are left out, those
    of 8-10 A flagged and kept; an Extract job made before settings version 5 keeps the 8 A limit (every 9-11 A fit
    left out)."""
    from celeris import miclimits as ml
    prj, mc = _panel_project(tmp_path, stain=False)
    st = ml.state(prj, mc)
    assert st["limits"]["ctf_fit_a"] == [None, 10.0] and st["flags"]["ctf_fit_a"] == [None, 8.0]
    ids = [int(i) for i in prj.movies()["id"]]
    ex = prj.new_job("Extract", dict(micrographs=mc.id, micrograph_limits="panel", settings_version=5), [mc], "ex")
    g = ml.Gate(prj, mc, ex)
    assert [g.accepted(i) for i in ids][1:] == [True, True, True, False, False]       # 9.3 - 10.0 A kept, 10.3 / 10.7 out
    g.prefetch()
    assert len(ml.flagged_of(ex)) >= 3
    old = prj.new_job("Extract", dict(micrographs=mc.id, micrograph_limits="panel"), [mc], "old")
    g = ml.Gate(prj, mc, old)
    assert not any(g.accepted(i) for i in ids)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_skipped_movies_are_in_the_summary(tmp_path):
    """Movies a MotionCtf run skips (here: fewer frames than the job's first movie) are counted and named in its
    summary's warnings: a run that made 2 of 5 micrographs ended finished with nothing but run-log lines."""
    rng = np.random.default_rng(0)
    for i, nf in enumerate((12, 12, 10, 10, 11)):
        _write(str(tmp_path / "raw" / f"mov{i}.mrc"), rng.poisson(2.0, (nf, 128, 128)))
    from celeris.moviejobs import ImportSettings, import_job
    prj = Project(str(tmp_path / "prj"))
    imp = import_job(prj, ImportSettings(movies=str(tmp_path / "raw")))
    m = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, patches=0, figures="none", ctf="none", dose_total=24))
    out = pl.run(prj, [m], log=lambda *a: None)
    s = prj.summary_of(prj.job(m.id))
    assert out["processed"] == 2 and len(prj.micrographs(m)) == 2
    assert s["skipped_movies"] == 3
    w = [x for x in s["warnings"] if "skipped" in x]
    assert len(w) == 1 and "3 movies skipped" in w[0] and "mov2" in w[0]


def test_mcp_pick_particles_takes_the_stain_defaults(tmp_path, monkeypatch):
    """MCP pick_particles built PickSettings itself with dark True and gave Extract the same: on a stain MotionCtf
    job it searched dark blobs and inverted the stain particles. It now starts from the stain defaults (dark False,
    disk blob, Extract junk_mask off) under what the caller gave; cryo-EM keeps dark True."""
    ms = pytest.importorskip("celeris.mcp_server")
    prj, imp, mc = _stain_project(tmp_path, shapes=((256, 256),))
    monkeypatch.setattr(ms, "_p", lambda: prj)
    monkeypatch.setattr(ms, "_background", lambda *a, **k: None)
    import json
    out = json.loads(ms.pick_particles(mc.name, 90.0))
    pj, ej = prj.job(out["jobs"][0]), prj.job(out["jobs"][1])
    assert pj.params["dark"] is False and pj.params["blob_shape"] == "disk"
    assert ej.params["dark"] is False and ej.params["junk_mask"] == "off"
    out = json.loads(ms.pick_particles(mc.name, 90.0, dark=True))          # given: kept
    assert prj.job(out["jobs"][0]).params["dark"] is True and prj.job(out["jobs"][1]).params["dark"] is True
    cryo = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, figures="none"))
    out = json.loads(ms.pick_particles(cryo.name, 90.0))
    assert prj.job(out["jobs"][0]).params["dark"] is True and prj.job(out["jobs"][1]).params["dark"] is True


def test_deeppick_on_stain_reuses_a_trained_network(tmp_path):
    """On stain micrographs new_job put the stain default start="scratch" under the settings given, and a DeepPick
    picking with a network trained before refused it as a training setting (start acts only when it trains). The
    default is left out when a network is given; dark (the network's own polarity) still comes from stain."""
    from celeris import jobs as jb
    prj, imp, mc = _stain_project(tmp_path)
    prj.set_status(mc, "finished", {})
    src = prj.new_job("DeepPick", dict(micrographs=mc.id, positives=mc.id, dark=False, diameter_a=120.0,
                                       threshold=0.4), [mc], "trained")
    prj.set_status(src, "finished", {})
    j = jb.new_job(prj, "DeepPick", {"micrographs": mc.id}, {"network": src.id})
    assert j.params["network"] == src.id and j.params["dark"] is False and j.params["start"] == "auto"
    from celeris.stain import defaults                                    # one that trains: stain's start
    assert defaults(prj, "DeepPick", {"micrographs": mc.id}, {})["settings"]["start"] == "scratch"
    assert "start" not in defaults(prj, "DeepPick", {"micrographs": mc.id}, {"network": src.id})["settings"]


def test_gallery_automatic_button_refused_on_stain(tmp_path):
    """The class gallery's Automatic button (/api/project/autoselect) on a stain Class2D: refused with the reason, as a
    Select in mode auto waits for the user's choice on stain - it ticked the cryo-EM rule's classes."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from celeris import webapp
    prj, imp, mc = _stain_project(tmp_path, shapes=((256, 256),))
    c2 = prj.new_job("Class2D", dict(particles=mc.id), [mc], "stain2d")
    prj.set_status(c2, "finished", dict(particles=10, classes=2))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.get("/api/project/autoselect", params={"job": c2.name})
    assert r.status_code == 400 and "negative stain" in r.text, (r.status_code, r.text)
