# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A TemplateMatch job's consumers (issues found making a preprint figure, EMPIAR-11544): micrographs read in place as
single-section stacks (1, ny, nx) reach every reader as one image; the API gives its picks and its particle table;
PlaceMolecules takes it as particles (poses at the picks, height from each pick's own defocus) through the one rule of
chooser, make and Next; the 3D viewer's default level of a masked map with a trace of interpolation in its corners
encloses the molecule, not the mask. CPU only."""
import numpy as np
import pytest

from celeris import jobinputs, jobs, tm2d
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.maputil import write_mrc
from celeris.project import Project

from test_placemol import asym_map

APIX, H, W = 4.0, 256, 256


@pytest.fixture(scope="module")
def tm_project(tmp_path_factory):
    """A MotionCtf micrograph stored as a (1, ny, nx) stack (as EMPIAR-11544's are read in place), a TemplateMatch job
    with 9 kept picks (and 2 below the threshold) at known poses and depths, its template as map.mrc."""
    tmp = tmp_path_factory.mktemp("tmc")
    rng = np.random.default_rng(5)
    f = tmp / "raw" / "mic_000.tif"
    f.parent.mkdir(parents=True)
    f.write_bytes(rng.bytes(4096))
    prj = Project(str(tmp / "prj"))
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, kv=300.0, cs_mm=2.7, amp_contrast=0.07,
                                                   figures="none"))
    mid = int(prj.movies()["id"].iloc[0])
    path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
    write_mrc(path, rng.normal(size=(1, H, W)).astype(np.float32), APIX)     # one section, as a stack
    prj.add_micrograph(mc, mid, path, APIX, (H, W), pp.CTFFit(15000.0, 14000.0, 30.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    tj = prj.new_job("TemplateMatch", dict(micrographs=mc.id, sym="C1", diameter_a=120.0, min_dist_frac=0.4), [mc],
                     "tm")
    v, _ = asym_map()
    write_mrc(tj.out("map.mrc"), v, APIX)
    yx = np.array([(y, x) for y in (50, 128, 206) for x in (50, 128, 206)] + [(90, 90), (166, 166)])
    xy = (yx[:, ::-1] * APIX).astype(np.float64)
    n = len(xy)
    z = np.r_[np.linspace(9, 13, 9), 5.0, 6.0]
    dz = np.r_[np.linspace(-800, 800, 9), 0.0, 0.0]
    ang = np.c_[np.linspace(-170, 170, n), np.linspace(10, 170, n), np.linspace(-90, 90, n)]
    r = dict(xy_a=xy, z=z, local_std=np.ones(n), mean=np.zeros(n), cc=np.ones(n), rot=ang[:, 0], tilt=ang[:, 1],
             psi=ang[:, 2], dz=dz, ctf=(15000.0, 14000.0, 30.0), threshold=7.0)
    tm2d.write_micrograph(prj, prj.job(tj.id), mid, r)
    prj.table(tj, "picks").close()
    prj.table(tj, "particles").close()
    prj.set_status(tj, "finished", dict(picks=9))
    return dict(prj=prj, mc=prj.job(mc.id), tj=prj.job(tj.id), mid=mid, xy=xy, z=z, dz=dz, ang=ang, tmp=tmp)


def test_single_section_micrograph_is_one_image(tm_project):
    """pipeline._load_mic kept the length-1 axis of a (1, ny, nx) micrograph read in place, and TemplateMatch failed
    ("too many values to unpack" in tm2d.whiten); every reader goes through maputil.read_micrograph."""
    from celeris import micview
    prj, mc, mid = tm_project["prj"], tm_project["mc"], tm_project["mid"]
    pl._mem.clear()
    img, apix, ctf = pl._load_mic(prj, mc, mid)
    assert tuple(img.shape) == (H, W) and apix == APIX
    tm2d.whiten(img, apix, 8.0)                       # (where the (1, ny, nx) image failed)
    img2, _, _ = micview._micrograph(prj, mc, prj.movie(mid)["stem"])
    assert img2.shape == (H, W)
    ex = pl.extract_job(prj, tm_project["tj"], pl.ExtractSettings(raw_box=32))          # reads it through _load_mic
    pl.run(prj, [ex])
    assert len(prj.particles(ex)) == 9
    from celeris.maputil import read_micrograph
    bad = str(tm_project["tmp"] / "two.mrc")
    write_mrc(bad, np.zeros((2, 8, 8), np.float32), 1.0)
    with pytest.raises(ValueError, match="not one image"):
        read_micrograph(bad)


def test_api_picks_of_templatematch(tm_project):
    """JobResult.picks() refused a TemplateMatch job: positions, z, pose and defocus of every pick."""
    import celeris as cel
    tj = cel.open(tm_project["prj"].root).job(tm_project["tj"].id)
    p = tj.picks()
    assert len(p) == 9 and len(tj.picks(kept=False)) == 11
    for c in ("movie_id", "stem", "x_a", "y_a", "score", "rot", "tilt", "psi", "defocus_offset", "defocus_u",
              "defocus_v", "defocus_angle"):
        assert c in p, c
    o = np.argsort(p["x_a"].to_numpy() + 1e4 * p["y_a"].to_numpy())
    assert np.allclose(p["score"].to_numpy()[o], tm_project["z"][:9], atol=1e-4)
    assert np.allclose(p["defocus_offset"].to_numpy()[o], tm_project["dz"][:9], atol=1e-2)
    assert np.allclose(p["defocus_angle"], 30.0)


def test_api_particles_of_templatematch(tm_project):
    """JobResult.particles() of a TemplateMatch job raised KeyError 'slice': its kept picks' poses and defocus."""
    import celeris as cel
    tj = cel.open(tm_project["prj"].root).job(tm_project["tj"].id)
    d = tj.particles()
    assert len(d) == 9 and d.attrs["particle_job"] == tm_project["tj"].name
    for c in ("uid", "movie_id", "stem", "mic_path", "x_a", "y_a", "rot", "tilt", "psi", "shift_x_a", "defocus_u",
              "defocus_angle", "fit"):
        assert c in d, c
    o = np.argsort(d["x_a"].to_numpy() + 1e4 * d["y_a"].to_numpy())
    assert np.allclose(d["defocus_u"].to_numpy()[o], 15000.0 + tm_project["dz"][:9], atol=0.5)
    assert np.allclose(d["tilt"].to_numpy()[o], tm_project["ang"][:9, 1], atol=1e-3)


def test_placemolecules_takes_templatematch(tm_project):
    """PlaceMolecules refused a TemplateMatch job as particles ("extract its picks"), though it needs poses at picks
    and their defocus, not images: chooser / make / Next say the same, and the heights are each pick's own depth."""
    from celeris import placemol as pm
    prj, tj = tm_project["prj"], tm_project["tj"]
    reg = jobs.registry()
    spec = reg["PlaceMolecules"]
    i = next(x for x in spec.inputs if x.name == "particles")
    assert jobinputs.input_refusal(prj, spec, i, tj, reg) is None
    for other in ("Refine3D", "ParticleCurve"):              # (an images input still refuses it, with the reason)
        if other in reg:
            pin = next((x for x in reg[other].inputs if x.name == "particles"), None)
            if pin is not None:
                assert jobinputs.input_refusal(prj, reg[other], pin, tj, reg)
    nxt = jobinputs.suggest_next(prj, tj.id, limit=20)
    assert any(x["type"] == "PlaceMolecules" for x in nxt), nxt
    j = jobs.new_job(prj, "PlaceMolecules", {"particles": [str(tj.id)]},
                     {"check": False, "residual": True, "work_apix": 8.0})
    summ = pm.run_place_molecules(prj, j, log=lambda *a: None)
    assert summ["kind"] == "spa" and summ["copies"] == 9
    # the residual check knows every candidate (Project.particles has none for TemplateMatch: no image chunks): the
    # 2 below the threshold are picks not placed, and the random controls keep away from all 11
    from celeris import placespa as sp
    pos = sp.pick_positions(prj, [tj], {prj.movie(tm_project["mid"])["stem"]})
    assert sum(len(v) for v in pos.values()) == 11
    r = pm.scene_of(prj, j)["residual"]
    assert r["micrographs"][0]["missed"] == 2, r
    sc = pm.scene_of(prj, j)
    ins = pm.instances_of(prj, j, sc["units"][0]["name"])["types"]["t1"]
    X = np.reshape(ins["xyz"], (-1, 3))
    xy = tm_project["xy"][:9]
    k = [int(np.argmin(np.abs(xy - x[:2]).sum(1))) for x in X]
    dz = tm_project["dz"][:9][k]
    assert np.allclose(X[:, 2], -(dz - np.median(dz)), atol=0.5)      # higher = less underfocus (tm2d.DEPTH_SIGN)


def _resampled_masked_map(p):
    """A molecule with low-passed solvent noise inside a soft spherical mask, plus a trace of interpolation (~2e-4 of
    the peak) everywhere: a masked map after VolumeTools align. Returns (map, molecule)."""
    n = 64
    g = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2
    r2 = (g ** 2).sum(0)
    mol = np.exp(-r2 / (2 * 7.0 ** 2)) + 0.6 * np.exp(-((g[2] - 9) ** 2 + g[1] ** 2 + g[0] ** 2) / (2 * 4.0 ** 2))
    from scipy import ndimage
    rng = np.random.default_rng(2)
    mask = 1 / (1 + np.exp((np.sqrt(r2) - 26) / 1.5))
    noise = ndimage.gaussian_filter(rng.normal(size=mol.shape), 1.5)        # the solvent's noise, low-passed
    v = (mol + 0.08 * noise / noise.std()) * mask
    v = (v + 2e-4 * rng.normal(size=v.shape)).astype(np.float32)           # the interpolation's trace everywhere
    write_mrc(p, v, 2.0)
    return v, mol


def test_default_level_of_a_resampled_masked_map(tmp_path):
    """A masked map whose corners hold a trace of interpolation (~1e-4 of the peak) read as noise: the default level
    (5 sigma of it) was near zero and the surface the mask's sphere. Now the level encloses the molecule."""
    from celeris import placemol as pm
    p = str(tmp_path / "aligned.mrc")
    v, mol = _resampled_masked_map(p)
    rng = np.random.default_rng(3)
    lvl = pm.default_level(p)["level"]
    inside = float((v >= lvl).sum()) / float((mol >= 0.3).sum())
    assert lvl > 0.1 and inside < 3.0, (lvl, inside)                         # the molecule, not the mask (~20 x)
    u = (mol + 0.08 * rng.normal(size=mol.shape)).astype(np.float32)        # unmasked: still its noise's 5 sigma
    write_mrc(p, u, 2.0)
    head = pm.default_level(p)
    assert any(k.endswith("σ") for k in head["levels"]), head["levels"]
    # an unmasked map with little noise (corner sd 2e-3 of the peak, as a density-modified map's): still 5 sigma - a
    # limit on the corners' sd relative to the peak (rt-quality's interim 5e-3) called such a map masked
    u = (mol + 0.002 * rng.normal(size=mol.shape)).astype(np.float32)
    write_mrc(p, u, 2.0)
    head = pm.default_level(p)
    assert any(k.endswith("σ") for k in head["levels"]), head["levels"]


def test_old_placemolecules_jobs_keep_their_surface_rule(tm_project, monkeypatch):
    """The default level's rule is a versioned setting: a PlaceMolecules job made before (settings version 1) keeps
    rule 1 - the level and crop its meshes had - when its meshes are made again or its exports written again."""
    import types
    from celeris import placemol as pm
    from celeris.jobspec import settings_of
    old = types.SimpleNamespace(params=dict(particles=["3"], levels="", settings_version=1))
    assert settings_of(old, pm.PlaceMoleculesSettings).surface_rule == 1
    new = types.SimpleNamespace(params=dict(particles=["3"], levels=""))
    new.params["settings_version"] = pm.PlaceMoleculesSettings.VERSION
    assert settings_of(new, pm.PlaceMoleculesSettings).surface_rule == 2
    p = str(tm_project["tmp"] / "aligned.mrc")
    _resampled_masked_map(p)
    l1, l2 = pm.default_level(p, 1)["level"], pm.default_level(p, 2)["level"]
    assert l1 < 0.01 < 0.1 < l2, (l1, l2)                                    # the rule before, and now
    prj, tj = tm_project["prj"], tm_project["tj"]
    j = jobs.new_job(prj, "PlaceMolecules", {"particles": [str(tj.id)]},
                     {"check": False, "residual": False, "work_apix": 8.0})
    pm.run_place_molecules(prj, j, log=lambda *a: None)
    j = prj.job(j.id)
    j.params.pop("surface_rule")                                             # a job stored before version 2
    prj.update_params(j, settings_version=1)
    seen, real = [], pm.lod_meshes
    monkeypatch.setattr(pm, "lod_meshes", lambda *a, **k: (seen.append(k.get("rule")), real(*a, **k))[1])
    sc = pm.scene_of(prj, prj.job(j.id))
    pm.mesh_of(prj, prj.job(j.id), sc["types"][0]["key"], 0, 0.123)        # a level not cached: made again
    pm.reexport(prj, prj.job(j.id), sc, log=lambda *a: None)
    assert seen and set(seen) == {1}, seen


def test_extract_preview_of_a_single_section_micrograph(tm_project):
    """The Extract form's preview (jobview._sample) cut its crops from the raw (1, ny, nx) data: blank crops."""
    from celeris import jobview
    jobview._prev_cache.clear()
    out = jobview._sample(tm_project["prj"], tm_project["tj"], pl.ExtractSettings(), 32, 1, 9, 0)
    assert out["n"] == 9 and all(float(t.std()) > 0.5 for t, _ in out["tiles"])


def test_placed_micrograph_drawn_as_computed(tmp_path):
    """placespa's micrograph for the checks (read_mic) and for the page (payload) read a file the same way: a
    rectangular single-section image whose header swaps MAPC / MAPR keeps file order in both."""
    import json
    import struct
    import mrcfile
    from celeris import placespa as sp
    a = np.arange(8 * 16, dtype=np.float32).reshape(1, 8, 16)
    p = str(tmp_path / "mic.mrc")
    with mrcfile.new(p, overwrite=True) as m:
        m.set_data(a)
        m.voxel_size = 2.0
        m.header.mapc, m.header.mapr = 2, 1
    prj = Project(str(tmp_path / "prj"))
    comp = sp.read_mic(prj, p)
    b = sp.payload(prj, p, 2.0, 256)
    hd = json.loads(b[4:4 + struct.unpack("<I", b[:4])[0]])
    assert comp.shape == (8, 16) and tuple(hd["shape"][-2:]) == comp.shape, (comp.shape, hd["shape"])


def test_map_snapshot_drawn_again_under_a_new_surface_rule(tm_project, monkeypatch, tmp_path):
    """Snapshots (input cards, job pages) are cached by map file; the cache key holds gallery.SURFACE_RULE, so a
    snapshot drawn under an earlier default level is drawn again, and the old file goes."""
    import os
    from fastapi.testclient import TestClient
    from celeris import gallery, webapp
    prj, tj = tm_project["prj"], tm_project["tj"]
    calls, real = [], gallery.map_snapshot
    monkeypatch.setattr(gallery, "map_snapshot", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))
    h = {"X-Celeris-Project": prj.root}
    d = os.path.join(tj.data_path, "snapshots")
    assert c.get(f"/api/project/snapshot?ref={tj.id}", headers=h).status_code == 200
    assert c.get(f"/api/project/snapshot?ref={tj.id}", headers=h).status_code == 200
    assert len(calls) == 1
    first = sorted(os.listdir(d))
    assert all(f"_r{gallery.SURFACE_RULE}." in f for f in first), first
    monkeypatch.setattr(gallery, "SURFACE_RULE", gallery.SURFACE_RULE + 1)
    assert c.get(f"/api/project/snapshot?ref={tj.id}", headers=h).status_code == 200
    assert len(calls) == 2
    now = sorted(os.listdir(d))
    assert all(f"_r{gallery.SURFACE_RULE}." in f for f in now) and not set(now) & set(first), now


def test_extract_of_templatematch_honours_a_given_dedup_distance(tm_project):
    """Extract's dedup_a was ignored for TemplateMatch picks (_extract_unique returned before reading it). Automatic
    (-1) keeps every pick, as before - its close picks are particles at other depths; a distance given (> 0) is
    applied as for any picker."""
    prj = tm_project["prj"]
    ex = pl.extract_job(prj, tm_project["tj"], pl.ExtractSettings(raw_box=32))
    pl.run(prj, [ex])
    assert len(prj.particles(ex)) == 9
    ex = pl.extract_job(prj, tm_project["tj"], pl.ExtractSettings(raw_box=32, dedup_a=400.0))   # picks 312 A apart
    pl.run(prj, [ex])
    n = len(prj.particles(ex))
    assert 0 < n < 9
