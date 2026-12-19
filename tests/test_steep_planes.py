# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Local-defocus planes steeper than preprocess.MAX_TILT_DEG (30 deg) on a tilted collection (MotionCtf steep_planes):
the job-level verdict (preprocess.tilted_collection: most micrographs agree on a steep tilt and its direction, each
plane on >= STEEP_MIN_REGIONS regions at z >= STEEP_Z), each micrograph's plane believed only when it agrees, old
jobs (no setting) never, and particles cut before the verdict extracted again at the same picks (pipeline.steep_redo
in _run, at its start and, for a batch chain, at its end; pipeline.steep_record). CPU, ~2 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_steep_planes.py
"""
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from celeris import pipeline as pl                                        # noqa: E402
from celeris import preprocess as pp                                      # noqa: E402
from celeris.project import Project                                       # noqa: E402

HALF = 2000.0          # micrograph half-size (A)


def _patch(tilt_deg, axis_deg=-90.0, z=40.0, regions=9, applied=False):
    """A stored ctf_patch (pipeline: fit.patch) with this tilt, gradient direction, z = slope / slope_se, regions."""
    slope = math.tan(math.radians(tilt_deg))
    a = math.radians(axis_deg)
    se = slope / z if z else 1.0
    return dict(plane=[0.0, slope * math.cos(a), slope * math.sin(a)], plane_se=[10.0, se, se], tilt_deg=tilt_deg,
                applied=applied, significant=False, measured=tilt_deg <= pp.MAX_TILT_DEG, centre_a=[HALF, HALF],
                offsets_a=[0.0] * regions, regions_a=[[0.0, 0.0]] * regions, grid=3)


def _flat(rng, n):
    return [_patch(float(rng.uniform(0.2, 4.0)), float(rng.uniform(-180, 180)), z=float(rng.uniform(0, 3)))
            for _ in range(n)]


def test_plane_stats_reads_the_stored_plane():
    t, ax, z, n = pp.plane_stats(_patch(40.0, -92.0, z=25.0, regions=8))
    assert abs(t - 40.0) < 1e-6 and abs(ax + 92.0) < 1e-6 and abs(z - 25.0) < 1e-6 and n == 8
    assert pp.plane_stats(dict(plane=[0, 0, 0])) is None


def test_a_tilted_collection_is_found_and_its_planes_believed():
    """EMPIAR-10097-like: 86 of 100 micrographs steep (40 - 44 deg, direction -96 to -90 deg, 7 - 9 regions)."""
    rng = np.random.default_rng(1)
    steep = [_patch(float(rng.uniform(40, 44)), float(rng.uniform(-96, -90)), z=float(rng.uniform(15, 200)),
                     regions=int(rng.integers(7, 10))) for _ in range(86)]
    v = pp.tilted_collection(steep + _flat(rng, 14))
    assert v is not None and abs(v["tilt_deg"] - 42) < 1.5 and abs(v["axis_deg"] + 93) < 2 and v["steep"] == 86
    assert all(pp.steep_believed(p, v) for p in steep)
    assert not pp.steep_believed(_patch(41.0, 0.0, z=50.0), v)            # another direction
    assert not pp.steep_believed(_patch(55.0, -93.0, z=50.0), v)          # another tilt
    assert not pp.steep_believed(_patch(42.0, -93.0, z=50.0, regions=6), v)   # too few regions
    assert not pp.steep_believed(_patch(42.0, -93.0, z=8.0), v)           # not significant enough
    assert not pp.steep_believed(steep[0], None)


def test_an_untilted_collection_believes_no_steep_plane():
    """One of our untilted data sets: 1 of 5,056 micrographs had a 38 deg plane at z 12.4 on 9 regions (CtfRefine: 9.7 deg).
    One such plane - or several that do not agree - is not a tilted collection."""
    rng = np.random.default_rng(2)
    false = _patch(38.0, -93.8, z=12.4, regions=9)
    assert pp.tilted_collection(_flat(rng, 500) + [false]) is None
    assert pp.tilted_collection([false] * 9) is None                      # fewer than TILTED_MIN
    scattered = [_patch(float(rng.uniform(31, 60)), float(rng.uniform(-180, 180)), z=13.0) for _ in range(40)]
    assert pp.tilted_collection(scattered) is None                        # steep but no common tilt / direction
    few = [_patch(42.0, -93.0, z=100.0, regions=6) for _ in range(40)]
    assert pp.tilted_collection(few) is None                              # 6 regions: the null tail is too heavy
    minority = [_patch(42.0, -93.0, z=100.0) for _ in range(20)]
    assert pp.tilted_collection(minority + _flat(rng, 30)) is None        # under half of the measured micrographs


def _fake(rows):
    """A project / MotionCtf job pair that _local_ctf / tilt_verdict read (project.micrographs, root)."""
    df = pd.DataFrame([dict(movie_id=m, defocus_u=15000.0, defocus_v=14000.0, defocus_angle=10.0,
                            meta=json.dumps(dict(ctf_patch=p))) for m, p in rows.items()])
    return SimpleNamespace(root=f"/nonexistent/steep{id(df)}", micrographs=lambda job: df,
                           micrograph=lambda job, mid: df.loc[df.movie_id == mid].iloc[0].to_dict())


def test_local_ctf_applies_a_believed_steep_plane_and_old_jobs_never():
    rng = np.random.default_rng(3)
    rows = {i: _patch(float(rng.uniform(40, 44)), -93.0, z=60.0) for i in range(12)}
    rows[12] = _patch(38.0, 40.0, z=13.0)                                 # steep, another direction: not believed
    prj = _fake(rows)
    xy = np.array([[HALF, HALF], [HALF, HALF + 1000.0]])
    new = SimpleNamespace(id=9001, params=dict(patch_ctf="auto", steep_planes="tilted"))
    c = pl._local_ctf(prj, new, 3, xy)
    _, bx, by = rows[3]["plane"]
    assert abs(c["defocus_u"][0] - 15000.0) < 1e-3 and abs(c["defocus_u"][1] - (15000.0 + by * 1000.0)) < 0.5
    assert np.all(pl._local_ctf(prj, new, 12, xy)["defocus_u"] == 15000.0)
    pl._ctf_cache.clear()
    old = SimpleNamespace(id=9002, params=dict(patch_ctf="auto"))         # made before steep_planes: "off"
    assert pl.tilt_verdict(prj, old) is None
    assert np.all(pl._local_ctf(prj, old, 3, xy)["defocus_u"] == 15000.0)
    assert pl.MotionSettings(apix=1.0).steep_planes == "tilted"
    pl._ctf_cache.clear()


def test_particles_cut_before_the_verdict_are_extracted_again(tmp_path, monkeypatch):
    """A chain run while the collection was not yet known to be tilted gives its particles the central defocus; once
    the job's planes agree (here written into the catalog, TILTED_MIN 2), the next run of the Extract job extracts
    those micrographs again with the plane, at the same picks: same uids."""
    from test_ctfrefit import APIX, _movies
    monkeypatch.setattr(pp, "TILTED_MIN", 2)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(_movies(str(tmp_path), dfs=(12000.0, 15000.0)))
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=8, patches=0, figures="none",
                                                   defocus_min_a=5000.0, defocus_max_a=30000.0, patch_ctf="auto"))
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=60.0, figures="none", blob_shape="disk"))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=60.0, box_px=64))
    log = lambda *a: None                                                 # noqa: E731
    sg = [prj.job(mc.id), prj.job(pk.id), prj.job(ex.id)]
    pl._run(prj, sg, None, log, finish_jobs=False)
    ids = [int(m) for m in prj.movies(imp)["id"]]
    tab = prj.table(ex, "particles")
    before = tab.read(["uid", "defocus_u"])
    assert len(before["uid"]) > 0
    with prj._db() as c:                                                  # the job's planes: a 40 deg collection
        for m in ids:
            meta = json.loads(c.execute("SELECT meta FROM micrographs WHERE job_id=? AND movie_id=?",
                                        (mc.id, m)).fetchone()[0] or "{}")
            meta["ctf_patch"] = _patch(40.0, -90.0, z=80.0)
            c.execute("UPDATE micrographs SET meta=? WHERE job_id=? AND movie_id=?", (json.dumps(meta), mc.id, m))
    pl._ctf_cache.clear()                                                 # (a catalog changed by hand: this
    pl._mem_ctf.clear()                                                   # process's caches start again)
    pl._tilt_cache.clear()
    sg = [prj.job(j.id) for j in sg]
    assert pl.tilt_verdict(prj, sg[0]) is not None
    assert sorted(pl.steep_redo(prj, sg[2])) == sorted(set(before["movie"].tolist()))
    pl._run(prj, [prj.job(ex.id)], None, log, finish_jobs=False)
    after = prj.table(ex, "particles").read(["uid", "defocus_u", "y_a"])
    assert np.array_equal(np.sort(before["uid"]), np.sort(after["uid"]))
    mic_du = {int(r.movie_id): float(r.defocus_u) for r in prj.micrographs(mc).itertuples()}
    du0 = np.array([mic_du[int(m)] for m in after["movie"]])
    slope = math.tan(math.radians(40.0))                                  # direction -90: offset = -slope (y - c)
    want = du0 - slope * (after["y_a"] - HALF)
    assert np.allclose(after["defocus_u"], want, atol=1.0), np.abs(after["defocus_u"] - want).max()
    assert pl.steep_redo(prj, prj.job(ex.id)) == []                       # done once
    pl._ctf_cache.clear()


def test_a_synthetic_40_degree_micrograph():
    """patch_defocus on a micrograph whose 3 x 3 regions have the defocus of a 40 deg plane: the tilt is recovered
    (no slope bias), the plane is not plausible on its own (MAX_TILT_DEG) but believed on a collection of such
    micrographs; the same tilt measured on 2 x 2 = 4 regions is refused (STEEP_MIN_REGIONS)."""
    from celeris import gpu
    from test_preprocess import _tiled_micrograph
    dev = gpu.default()
    du, dv, ang = 15400.0, 14900.0, 35.0
    t = math.tan(math.radians(40.0))
    fit = pp.CTFFit(du, dv, ang, 4.0, 0.0, {})
    mic, optics, apix = _tiled_micrograph(dev, du, dv, ang, 0.0, -t)
    pz = pp.patch_defocus(mic, apix, optics, fit, grid=3)
    assert not pz["plausible"] and len(pz["offsets_a"]) == 9, pz
    stored = dict(plane=list(pz["plane"]), plane_se=list(pz["plane_se"]), offsets_a=list(pz["offsets_a"]),
                  tilt_deg=pz["tilt_deg"], applied=False, centre_a=[0.0, 0.0])
    tilt, axis, z, n = pp.plane_stats(stored)
    assert abs(tilt - 40.0) < 1.0 and abs(axis + 90.0) < 2.0 and z >= pp.STEEP_Z and n == 9, (tilt, axis, z, n)
    v = pp.tilted_collection([stored] * pp.TILTED_MIN)
    assert v is not None and pp.steep_believed(stored, v)
    mic4, _, _ = _tiled_micrograph(dev, du, dv, ang, 0.0, -t, grid=2)
    p4 = pp.patch_defocus(mic4, apix, optics, fit, grid=2)
    s4 = dict(plane=list(p4["plane"]), plane_se=list(p4["plane_se"]), offsets_a=list(p4["offsets_a"]))
    st4 = pp.plane_stats(s4)
    assert len(p4["offsets_a"]) == 4 and abs(p4["tilt_deg"] - 40.0) < 1.5, p4
    assert st4 is None or (st4[3] == 4 and not pp._steep(st4))
    s4f = dict(s4, plane_se=[1.0, 1e-6, 1e-6])                            # (however significant)
    assert not pp._steep(pp.plane_stats(s4f))
    assert pp.tilted_collection([s4] * 20) is None and not pp.steep_believed(s4, v)


def test_a_batch_chain_gives_every_micrograph_its_plane_and_says_so(tmp_path, monkeypatch):
    """One batch MotionCtf -> Pick -> Extract run (the queue's movie_chain) on a collection whose planes all agree
    (every plane 40 deg, TILTED_MIN 2): the verdict comes at the second micrograph, the first was extracted before it
    at the central defocus, and the end of _run extracts it again (steep_redo), so every micrograph's particles carry
    the plane; the Extract summary counts them from the particle table; the steep plane is shown as measured (its tilt
    in the micrograph statistics); a verdict lost afterwards keeps the particles as they are and warns."""
    from test_ctfrefit import APIX, _movies
    monkeypatch.setattr(pp, "TILTED_MIN", 2)
    t = math.tan(math.radians(40.0))

    def fake_patch(mic, apix, optics, fit, grid=3, **kw):                # a 40 deg plane on 9 regions, z ~ 84
        cen = np.array([[x, y] for y in (-1000.0, 0.0, 1000.0) for x in (-1000.0, 0.0, 1000.0)])
        return dict(centres_a=cen, offsets_a=-t * cen[:, 1], scores=np.ones(9), plane=(0.0, 0.0, -t),
                    plane_se=(1.0, 0.01, 0.01), tilt_deg=40.0, plausible=False, significant=False, residual_a=1.0)

    monkeypatch.setattr(pl.pp, "patch_defocus", fake_patch)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(_movies(str(tmp_path), dfs=(12000.0, 15000.0, 13000.0)))
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=8, patches=0, figures="none",
                                                   defocus_min_a=5000.0, defocus_max_a=30000.0, patch_ctf="auto"))
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=60.0, figures="none", blob_shape="disk"))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=60.0, box_px=64))
    pl._run(prj, [prj.job(mc.id), prj.job(pk.id), prj.job(ex.id)], None, lambda *a: None)
    tab = prj.table(ex, "particles").read(["uid", "defocus_u", "y_a"])
    mic_du = {int(r.movie_id): float(r.defocus_u) for r in prj.micrographs(mc).itertuples()}
    movies = sorted(set(tab["movie"].tolist()))
    assert len(movies) == 3
    assert len(np.unique(tab["uid"])) == len(tab["uid"])                 # (re-extracted at the same picks)
    cy = {int(r.movie_id): json.loads(r.meta or "{}")["ctf_patch"]["centre_a"][1] for r in prj.micrographs(mc).itertuples()}
    for m in movies:                                                      # (the first one too)
        k = tab["movie"] == m
        want = mic_du[int(m)] - t * (tab["y_a"][k] - cy[int(m)])
        assert np.allclose(tab["defocus_u"][k], want, atol=1.0), (m, np.abs(tab["defocus_u"][k] - want).max())
    summ = prj.summary_of(prj.job(ex.id))
    assert summ["local_defocus_micrographs"] == 3
    assert summ["tilted_collection"]["tilt_deg"] == 40.0
    assert not summ.get("steep_planes_warning")
    metas = [json.loads(r.meta or "{}")["ctf_patch"] for r in prj.micrographs(mc).itertuples()]
    assert all(z["measured"] and z.get("steep") and not z["applied"] for z in metas)   # (shown, used by the verdict)
    tilts = [json.loads(r.meta or "{}").get("ctf_tilt_deg") for r in prj.micrographs(mc).itertuples()]
    assert all(x is not None and abs(x - 40.0) < 0.01 for x in tilts), tilts   # (the panel's / Curate's tilt)
    monkeypatch.setattr(pp, "TILTED_MIN", 100)                            # the verdict lost (e.g. untilted ones came)
    pl._tilt_cache.clear()
    rec = pl.steep_record(prj, prj.job(ex.id), prj.job(mc.id))
    assert rec["verdict"] is None and rec["planed"] == 3 and sorted(rec["lost"]) == movies
    assert "no longer believes" in rec["warning"]
    summ = pl._movie_summary(prj, prj.job(ex.id), "finished")
    assert summ["local_defocus_micrographs"] == 3 and summ["steep_planes_warning"] == rec["warning"]
    assert rec["warning"] in summ["warnings"]
    after = prj.table(ex, "particles").read(["uid", "defocus_u"])        # (the particles are left as they are)
    assert np.array_equal(np.sort(after["uid"]), np.sort(tab["uid"]))
