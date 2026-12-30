# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Project store, picking and extraction on a synthetic micrograph with known particle positions (needs a CUDA GPU;
a few seconds). Checks the job layout (descriptive job folders, heavy data apart, lineage, rename, purge / rebuild,
Trash), particle identity (keys decode, uids stable across extraction jobs), that the blob picker finds the
particles, that binned and unbinned extractions of the same picks hold the same particles, that a selection
extracts only its particles, and that the RELION / cryoSPARC exports and the job folder itself read back as
particle sources.

    pytest -q tests/test_project.py
"""
import json
import os

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import picking as pk
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.export import export
from celeris.project import Project, parse_key
from celeris.sources import open_source

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

APIX, DIAM = 2.0, 120.0
RAW = pk.suggest_box(1.5 * DIAM, APIX)              # 180 A: 90 micrograph px


def _micrograph(rng, n=60, size=1536):
    """Dark Gaussian blobs (cryo contrast) on noise, at least 1.3 diameters apart, away from the edges."""
    yy, xx = np.mgrid[:size, :size]
    pos = []
    while len(pos) < n:
        p = rng.uniform(DIAM / APIX, size - DIAM / APIX, 2)
        if all(np.hypot(*(p - q)) > 1.3 * DIAM / APIX for q in pos):
            pos.append(p)
    img = np.zeros((size, size), np.float32)
    s = DIAM / APIX / 4
    for x, y in pos:
        img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return img + 1.5 * rng.standard_normal(img.shape).astype(np.float32), np.array(pos) * APIX


def test_jobs_picking_extraction_exports(tmp_path):
    rng = np.random.default_rng(0)
    movies = []
    for i in range(2):                       # stand-in movie files: only their bytes (fingerprint) are used
        f = tmp_path / "raw" / f"grid{i}" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True)
        f.write_bytes(rng.bytes(4096))
        movies.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(movies)
    assert imp.name == "001_import_raw" and imp.status == "finished"
    assert sorted(prj.movies()["subdir"]) == ["grid0", "grid1"]

    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    truth, ctf = {}, pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {})
    for mid in prj.movies()["id"]:
        img, pos = _micrograph(rng)
        mv = prj.movie(mid)
        path = mc.per_movie("Micrographs", mv, ".mrc")
        prj.write_mrc(path, img, APIX, "float16")
        prj.add_micrograph(mc, mid, path, APIX, img.shape, ctf)
        truth[mid] = pos
    assert os.path.exists(os.path.join(prj.root, "data", "002", "Micrographs", "grid1", "mov_001.mrc"))
    pl.finish(prj, mc)

    pj = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW))
    eb = pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, box_px=RAW // 4), label="bin4")
    pl.run(prj, [pj, ex])
    pl.run(prj, [eb])
    assert [mc.name, pj.name, ex.name, eb.name] == ["002_motionctf_2apx", "003_pick_blob120",
                                                    "004_extract_90px_2apx_f16", "005_extract_bin4"]
    assert prj.job("bin4").id == prj.job("005").id == prj.job("jobs/005_extract_bin4/").id == 5
    assert prj.lineage(eb) == [eb.name, pj.name, mc.name, imp.name]
    assert ex.params["box"] == ex.params["src_box"] == RAW and eb.params["src_box"] == RAW and eb.params["box"] == 32
    assert eb.params["out_apix"] == pytest.approx(RAW * APIX / 32) and eb.params["settings_version"] == pl.ExtractSettings.VERSION
    # the dashboard's job pages (jobview): each job's own numbers
    from celeris import jobview
    im = jobview.import_info(prj, imp)
    assert im["movies"] == 2 and im["bytes"] == 2 * 4096 and len(im["times"]) == 2
    ps = jobview.pick_stats(prj, pj)
    assert len(ps["rows"]) == 2 and ps["kept"] == sum(r["picks"] for r in ps["rows"]) and ps["method"] == "blob"
    mics = prj.micrographs                            # values not measured are None in the catalog (untrusted CTF fit)
    prj.micrographs = lambda *a, **k: mics(*a, **k).assign(ctf_fit_res=None, defocus_v=None)
    ps = jobview.pick_stats(prj, pj)
    assert all(r["ctf_fit_a"] is None and r["defocus_a"] is None for r in ps["rows"])
    del prj.micrographs
    es = jobview.extract_stats(prj, ex)
    assert es["particles"] == sum(r["particles"] for r in es["rows"]) > 0 and es["box"] == ex.params["box"]
    pc = jobview.pick_crops(prj, pj, n=4)
    assert 1 <= len(pc["tiles"]) <= 4 and all(t["src"].startswith("data:image/png") for t in pc["tiles"])
    g = jobview.particle_gallery(prj, ex, n=5, lowpass_a=10)
    assert len(g["tiles"]) == 5 and g["tiles"][0]["src"].startswith("data:image/png")

    # the picker finds the particles, positions within a few A
    for mid, pos in truth.items():
        z = prj.picks(pj, mid)
        got, hit = pk.match(z["xy_a"][z["keep"]], pos, 0.25 * DIAM)
        assert hit.mean() > 0.95, f"recall {hit.mean():.2f}"

    # identity: keys decode, the same particle has the same uid in both extractions
    a, b = prj.particles(ex), prj.particles(eb)
    assert len(a) == len(b) and set(a["uid"]) == set(b["uid"])
    a["key"] = prj.particle_keys(a)
    stem, x, y = parse_key(a["key"].iloc[0])
    assert stem == a["stem"].iloc[0] and abs(x - a["x_a"].iloc[0]) < 0.06 and abs(y - a["y_a"].iloc[0]) < 0.06
    assert prj.find(int(a["uid"].iloc[0]))["key"] == a["key"].iloc[0]
    assert len(prj.find(a["key"].iloc[0])["extractions"]) == 2

    # nothing foreign written by default; exports on request; all read back with the same particles
    assert not ex.find("particles.star")
    star, cs = export(prj, ex, "relion"), export(prj, ex, "cryosparc")
    export(prj, pj, "relion")
    export(prj, mc, "relion")
    for src in (open_source(star), open_source(cs), open_source(ex.path)):
        assert src.N == len(a) and src.box == ex.params["box"] and abs(src.apix - APIX) < 1e-6
        idx, ims = next(iter(src.chunks()))
        assert abs(float(ims[:, 20:-20, 20:-20].mean())) > 0.05      # white blobs in the centre
    sb = open_source(eb.path)
    assert sb.box == eb.params["box"] and abs(sb.apix - RAW * APIX / 32) < 1e-6

    # tables are sharded and hold numbers only; rethreshold reads them in one pass
    assert os.path.exists(os.path.join(ex.path, "particles", "index.json"))
    assert not any(v.startswith(("<U", "|O")) for v in prj.table(ex, "particles").index["columns"].values())
    # stricter than the job's own (blob scores are z units since the automatic blob: 0.99 was below its threshold)
    th = pl.rethreshold(prj, pj, threshold=1.5 * float(prj.pick_table(pj)["threshold"].max()), label="strict")
    assert prj.summary_of(th)["picks"] < prj.summary_of(pj)["picks"]
    prj.delete_job(th)

    # a selection (uids, e.g. good classes of a 2D run on the binned extraction) extracts only its particles
    sel = prj.select(eb, b["uid"].to_numpy()[::3], label="every3rd")
    es = pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, select=sel.id))
    assert es.name == "008_extract_90px_2apx_f16_sel007" and sel.name == "007_select_every3rd"
    pl.run(prj, [es])
    assert set(prj.particles(es)["uid"]) == set(prj.selected_uids(sel))
    assert prj.find(int(prj.selected_uids(sel)[0]))["selected_in"] == [sel.name]

    # rename (references are by number), purge + rebuild the stacks, summaries for people and agents
    ex = prj.rename(ex, "full")
    assert ex.name == "004_extract_full" and prj.dependents(pj) == ["004_extract_full", "005_extract_bin4",
                                                                    "008_extract_90px_2apx_f16_sel007"]
    before = open_source(ex.path).read_all()
    assert prj.purge(ex) > 0 and prj.disk().set_index("job").loc[ex.name, "purgeable_gb"] == 0
    pl.rebuild(prj, ex)
    after = open_source(ex.path).read_all()
    assert np.allclose(before, after, atol=1e-2)
    js = json.load(open(os.path.join(ex.path, "summary.json"), encoding="utf-8"))
    assert js["particles"] == len(a)
    assert "| 005_extract_bin4 | finished | 003 |" in open(os.path.join(prj.root, "JOBS.md"), encoding="utf-8").read()

    # delete -> Trash (job folder and its data), refused while used; numbers are never reused
    with pytest.raises(ValueError):
        prj.delete_job(pj)
    prj.delete_job(es)
    assert os.path.isdir(os.path.join(prj.root, "Trash", es.name, "data"))
    assert not os.path.exists(es.data_path)
    assert pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM)).id == 9


    # a Pick job made before the particle size is known waits for it; its Extract job gets its box once it is set
    from celeris import scheduler
    pw = scheduler.queue_job(prj, "Pick", dict(micrographs=mc.id), dict(figures="none", region_filter=False))
    ew = scheduler.queue_job(prj, "Extract", dict(picks=pw.id), {})
    assert pw.status == "waiting" and ew.status == "queued" and not ew.params.get("box")
    assert scheduler.next_job(prj) is None
    with pytest.raises(ValueError, match="no particle diameter"):
        pl.run(prj, [pw])
    with pytest.raises(ValueError, match="templates must be"):     # (another job as templates: checked as at make)
        scheduler.change_settings(prj, pw, dict(templates=pj.id))
    pw = scheduler.change_settings(prj, pw, dict(diameter_a=DIAM))
    ew = prj.job(ew.id)
    assert pw.status == "queued" and pw.label == f"blob{DIAM:g}" and pw.params["diameter_a"] == DIAM
    assert ew.params["particle_a"] == pytest.approx(1.3 * DIAM) and ew.params["box"] > 0
    assert scheduler.next_job(prj).id == pw.id
    ew = scheduler.change_settings(prj, ew, dict(particle_a=2 * DIAM))
    assert ew.params["particle_a"] == 2 * DIAM and ew.params["box_a_used"] >= 2 * DIAM

    # Select by values (filtersel): any particle job's numbers; a Select of a Select keeps narrowing
    from celeris import filtersel
    from celeris.jobs import particle_source
    v = filtersel.values(prj, ex)
    assert {"score", "x_a"} <= set(v.columns) and len(v) == len(prj.particles(ex))   # (constant values left out)
    cut = float(v["score"].median())
    s1 = filtersel.select_by_values(prj, ex, [dict(col="score", min=cut, max=None)])
    assert set(prj.selected_uids(s1)) == set(v["uid"][v["score"] >= cut])
    s2 = filtersel.select_by_values(prj, s1, [dict(col="x_a", min=None, max=float(v["x_a"].median()))])
    assert 0 < len(prj.selected_uids(s2)) < len(prj.selected_uids(s1))
    assert set(prj.selected_uids(s2)) <= set(prj.selected_uids(s1))
    assert particle_source(prj, s2).N == len(prj.selected_uids(s2))
    with pytest.raises(ValueError, match="at least one"):
        filtersel.select_by_values(prj, ex, [])

    # Extract: a final box in px (the pixel size follows, FFT-friendly), and the preview of the box on picks
    assert pl.nice_box(127) == 128 and pl.nice_box(250) == 256 and pl.nice_box(100) == 100
    b0 = pl.extract_box(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW))
    b1 = pl.extract_box(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, box_px=b0["box"] // 2 + 3))
    assert b1["box"] in pl.pk.NICE and b1["box"] < b0["box"] and b1["out_apix"] > b0["out_apix"]
    assert b1["src_box"] == b0["src_box"] == RAW and b1["box_a_used"] == b0["box_a_used"] == RAW * APIX
    pv = pl.extract_preview(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, box_px=48), n_mics=2, per_mic=2)
    assert pv["box"] == 48 and pv["src_box"] == RAW and 0 < len(pv["crops"]) <= 4
    assert pv["crops"][0]["src"].startswith("data:image/png") and pv["average"]["n"] == len(pv["crops"])
    assert pv["saved"]["box"] == 48 and len(pv["strip"]) == len(pv["crops"]) and len(pv["psf"]) == 2
    assert pv["recenter"] is None and pl.recenter_sources(prj, pj) == []      # nothing aligned these picks yet
    # version-1 settings (box in A) are read as pixel boxes: a finished job keeps its raw and saved box
    old = prj.new_job("Extract", dict(particle_a=DIAM, box_a=1.5 * DIAM, particle_apix=4 * APIX, picks=pj.id,
                                      micrographs=mc.id, box=32, out_apix=128 * APIX / 32,
                                      box_a_used=256.0), [pj], "v1")
    s_old = pl.extract_settings(prj, old)
    assert (s_old.raw_box, s_old.box_px) == (128, 32) and pl.src_box_of(prj, old) == 128


def _synthetic_project(tmp_path, rng):
    movies = []
    for i in range(2):
        f = tmp_path / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rng.bytes(4096))
        movies.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    ctf = pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {})
    for mid in prj.movies()["id"]:
        img, _ = _micrograph(rng)
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, img, APIX, "float16")
        prj.add_micrograph(mc, mid, path, APIX, img.shape, ctf)
    pl.finish(prj, mc)
    pj = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, box_px=RAW // 2))
    pl.run(prj, [pj, ex])
    return prj, pj, ex


def test_class2d_selection_recentre(tmp_path):
    """Class2D on an extraction, a class selection that keeps the rejected particles too, and a re-centring
    extraction from known shifts (centre = old centre + shift, uid kept, near-duplicates merged)."""
    from celeris import jobs
    rng = np.random.default_rng(1)
    prj, pj, ex = _synthetic_project(tmp_path, rng)
    c = jobs.class2d_job(prj, ex, jobs.Class2DSettings(n_classes=3, max_res_a=12))
    s = jobs.run_class2d(prj, c, log=lambda *a: None)
    assert c.name == "005_class2d_K3_on004" and s["particles"] == len(prj.particles(ex))
    t = prj.table(c, "particles").read()
    assert set(t) >= {"uid", "cls", "psi", "shift_x_a", "shift_y_a", "maxprob"} and t["cls"].max() < 3
    assert c.find("classes.mrcs") and c.find("gallery.png") and c.find("gallery.png").endswith(os.path.join("figures", "j005_gallery.png"))
    assert os.path.exists(c.log_path) and "finished in" in open(c.log_path, encoding="utf-8").read()
    k = int(np.bincount(t["cls"]).argmax()) + 1
    sel = jobs.select_classes(prj, c, [k])
    kept, rej = prj.selected_uids(sel), prj.selected_uids(sel, rejected=True)
    # Select by values on a classification and on a Select of it: the classification's own numbers too
    from celeris import filtersel
    assert {"Refine3D", "Class3D", "HeteroRefine", "Reconstruct", "Class2D", "Select"} <= set(filtersel.source_types())
    assert "TemplateMatch" not in filtersel.source_types()
    vc, vs = filtersel.values(prj, c), filtersel.values(prj, sel)
    assert "maxprob" in vc.columns and len(vs) == len(kept)
    assert ("cls" in vc.columns) == (len(np.unique(t["cls"])) > 1)   # (a constant value is left out: one class)
    assert "maxprob" in vs.columns           # (one class kept: its class number is constant there, left out)
    assert filtersel.value_label("prob_3") == "probability of class 3" and filtersel.value_label("maxprob") == "class probability"
    assert len(np.intersect1d(kept, rej)) == 0 and len(kept) + len(rej) == len(t["uid"])
    K = s["classes"]                         # (691 particles: min_per_class gives 2 classes, not 3)
    assert sel.params["classes"] == [k] and sel.params["rejected_classes"] == [i for i in range(1, K + 1) if i != k]
    for f in ("kept.png", "rejected.png", "selected_classes.mrcs", "rejected_classes.mrcs"):
        assert sel.find(f), f

    # an alignment job with known shifts: particle 1 is moved onto particle 0 (a duplicate after re-centring)
    e = prj.particles(ex)
    al = prj.new_job("Class2D", dict(particles=ex.id), [ex], "known_shifts")
    sx, sy = np.full(len(e), 6.0, np.float32), np.full(len(e), -4.0, np.float32)
    sx[1] = e["x_a"].iloc[0] - e["x_a"].iloc[1] + 6.0
    sy[1] = e["y_a"].iloc[0] - e["y_a"].iloc[1] - 4.0
    prj.table(al, "particles").write(dict(uid=e["uid"].to_numpy(), cls=np.zeros(len(e), np.int16), psi=np.zeros(len(e), np.float32),
                                          shift_x_a=sx, shift_y_a=sy, maxprob=np.linspace(1, 0.5, len(e)).astype(np.float32)),
                                     e["movie_id"].to_numpy())
    prj.set_status(al, "finished", {})
    src = pl.recenter_sources(prj, pj)
    assert [d["id"] for d in src] == [al.id, c.id] and src[0]["particles"] == len(e) == src[0]["picks"]
    assert src[0]["shift_median_a"] == pytest.approx(np.hypot(6, 4), abs=0.1)
    # an alignment as the input: its picks, re-centred on it (whatever the form's other rows said)
    p2, s2 = pl.extract_input(prj, al, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, recenter=c.id))
    assert p2.id == pj.id and s2.recenter == al.id
    assert pl.extract_input(prj, pj, s2) == (pj, s2)
    from celeris import jobs
    via = jobs.new_job(prj, "Extract", dict(picks=al.id), dict(particle_a=DIAM, raw_box=RAW))      # the form's way in
    assert via.params["picks"] == pj.id and via.params["recenter"] == al.id and via.name.endswith(f"_rc{al.id:03d}")
    prj.set_status(via, "cancelled")
    prj.delete_job(via)
    rc = pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, recenter=al.id))
    pl.run(prj, [rc])
    assert rc.name.endswith(f"_rc{al.id:03d}")
    r = prj.particles(rc).set_index("uid")
    old = e.set_index("uid")
    assert len(r) == len(e) - 1 and e["uid"].iloc[1] not in r.index        # the lower-scoring duplicate is gone
    u = r.index.intersection(old.index)
    assert np.allclose(r.loc[u, "x_a"], old.loc[u, "x_a"] + 6.0, atol=0.01)
    assert np.allclose(r.loc[u, "y_a"], old.loc[u, "y_a"] - 4.0, atol=0.01)
    assert np.allclose(r.loc[u, "dx_a"], 6.0, atol=0.01) and np.allclose(r.loc[u, "dy_a"], -4.0, atol=0.01)
    # re-centred and selected: only the Select job's particles (a recentre alone took every aligned particle)
    rcs = pl.extract_job(prj, pj, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW, recenter=al.id, select=sel.id))
    pl.run(prj, [rcs])
    got = set(prj.particles(rcs)["uid"])
    assert got and got <= set(kept) and len(got) >= len(set(kept)) - 1

    # a Select job scheduled ahead in mode auto: run by the queue, it chooses classes by itself
    from celeris.scheduler import next_job, queue_job, run_job
    auto = queue_job(prj, "Select", {"source": c.id}, {"mode": "auto"})
    assert next_job(prj).id == auto.id
    run_job(prj, prj.job(auto.id), log=lambda *a: None)
    a = prj.job(auto.id)
    assert a.status == "finished" and a.params["auto"] and 1 <= len(a.params["classes"]) <= 3
    assert len(prj.selected_uids(a)) == prj.summary_of(a)["particles"] > 0 and a.find("kept.png")


def test_recentre_on_moved_poses(tmp_path):
    """A VolumeTools job holding poses (move_poses: a refinement's map shifted or cropped about a new centre) is a
    re-centring source like any alignment: Extract from it cuts boxes at centre + its moved shift. One without poses
    (no aligned_to) is not offered."""
    from celeris import jobs
    rng = np.random.default_rng(3)
    prj, pj, ex = _synthetic_project(tmp_path, rng)
    e = prj.particles(ex)
    plain = prj.new_job("VolumeTools", dict(operation="filter"), [ex], "no_poses")
    prj.set_status(plain, "finished", {})
    vt = prj.new_job("VolumeTools", dict(operation="crop_pad", particles=ex.id, aligned_to=ex.id), [ex], "moved")
    n = len(e)
    z = np.zeros(n, np.float32)
    prj.table(vt, "particles").write(dict(uid=e["uid"].to_numpy(), rot=z, tilt=z, psi=z,
                                          shift_x_a=np.full(n, -8.0, np.float32), shift_y_a=np.full(n, 10.0, np.float32),
                                          half=(np.arange(n) % 2 + 1).astype(np.int8)), e["movie_id"].to_numpy())
    prj.set_status(vt, "finished", {})
    src = pl.recenter_sources(prj, pj)
    assert [d["id"] for d in src] == [vt.id]
    assert src[0]["shift_median_a"] == pytest.approx(np.hypot(8, 10), abs=0.1)
    p2, s2 = pl.extract_input(prj, vt, pl.ExtractSettings(particle_a=DIAM, raw_box=RAW))
    assert p2.id == pj.id and s2.recenter == vt.id
    rc = jobs.new_job(prj, "Extract", dict(picks=vt.id), dict(particle_a=DIAM, raw_box=RAW, dedup_a=0.0))
    assert rc.params["picks"] == pj.id and rc.params["recenter"] == vt.id
    pl.run(prj, [prj.job(rc.id)])
    r, old = prj.particles(rc).set_index("uid"), e.set_index("uid")
    assert len(r) == n
    assert np.allclose(r["x_a"], old.loc[r.index, "x_a"] - 8.0, atol=0.01)
    assert np.allclose(r["y_a"], old.loc[r.index, "y_a"] + 10.0, atol=0.01)


def test_rebuild_survives_a_failure(tmp_path, monkeypatch):
    """A rebuild that fails part-way changes nothing it cannot redo: the job stays purged, its catalog rows stay, and
    the next rebuild finishes it (and clears the flag). Purge / rename refuse a running job; Polish is not purgeable."""
    rng = np.random.default_rng(2)
    prj, pj, ex = _synthetic_project(tmp_path, rng)
    before = open_source(ex.path).read_all()
    rows = len(prj.particles(ex))
    prj.purge(ex)
    real, calls = pk.extract, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return real(*a, **k)
    monkeypatch.setattr(pk, "extract", flaky)
    with pytest.raises(RuntimeError):
        pl.rebuild(prj, ex)
    ex = prj.job(ex.id)
    assert ex.params["purged"] and len(prj.particles(ex)) == rows
    monkeypatch.setattr(pk, "extract", real)
    pl.rebuild(prj, ex)
    ex = prj.job(ex.id)
    assert not ex.params["purged"] and np.allclose(open_source(ex.path).read_all(), before, atol=1e-2)
    with pytest.raises(ValueError):
        pl.rebuild(prj, ex)                                    # not purged
    prj.set_status(ex, "running")
    for f in (lambda: prj.purge(ex), lambda: prj.rename(ex, "x"), lambda: prj.delete_job(ex, force=True)):
        with pytest.raises(ValueError, match="running"):
            f()


def test_picks_keep_their_distance_and_duplicates_go():
    """The picker's minimum distance is the distance between picks (not half of it); the 3D jobs' duplicate removal
    keeps the best of aligned centres closer than the duplicate distance, per micrograph."""
    from celeris.jobs import drop_duplicates
    rng = np.random.default_rng(3)
    img, _ = _micrograph(rng)
    for frac in (0.5, 0.8):
        c = pk.blob_candidates(torch.as_tensor(img, device=gpu.default()), APIX, DIAM, min_dist_frac=frac)
        from scipy.spatial import cKDTree
        d, _ = cKDTree(c.xy_a).query(c.xy_a, k=2)
        assert d[:, 1].min() >= frac * DIAM - 1e-3
    xy = np.array([[0, 0], [20, 0], [200, 0], [0, 0], [500, 500]], float)
    movie = np.array([1, 1, 1, 2, 1])
    fit = np.array([0.5, 0.9, 0.1, 0.2, 0.3])
    assert drop_duplicates(xy, movie, fit, 60.0).tolist() == [False, True, True, True, True]


def test_table_ignores_leftover_temp_files(tmp_path):
    """A writer killed mid-save leaves a temporary file in staging; the table still reads and flushes."""
    from celeris.tables import ShardedTable
    t = ShardedTable(str(tmp_path / "t"), shard_size=2)
    t.append(1, dict(uid=np.arange(3)), flush=False)
    for junk in ("00000012.tmp999.npz", "00000013.npz.tmp999"):          # old and current temporary names
        open(tmp_path / "t" / "staging" / junk, "wb").write(b"partial")
    t.append(2, dict(uid=np.arange(3, 5)))                              # reaches shard_size: flushes
    assert ShardedTable(str(tmp_path / "t")).read()["uid"].tolist() == [0, 1, 2, 3, 4]


def test_binned_pixel_size_is_exact():
    """Fourier binning crops an even source box, so the pixel size is source box x apix / box, stored exactly."""
    assert pk.source_box(128, 1.3, 2.0) == 198 and abs(pk.binned_apix(128, 1.3, 2.0) - 198 * 1.3 / 128) < 1e-12
    assert pk.binned_apix(96, 2.0, 2.0) == 2.0
    w300 = pp.dose_weights(40, 2.0, torch.tensor([0.25]))
    w200 = pp.dose_weights(40, 2.0, torch.tensor([0.25]), kv=200)
    assert w200[-1, 0] < w300[-1, 0] and w200[0, 0] > w300[0, 0]        # faster decay at 200 kV


def test_job_clock_counts_from_the_job_start(tmp_path):
    """Progress times and the job's run time count from its start, not from the phase that logs them."""
    import time
    from celeris import clock
    from celeris.project import logged

    prj = Project(str(tmp_path / "p"))
    job = prj.new_job("Sharpen", {}, [], "t")
    prj.update_params(job, run_pid=os.getpid(), run_started=time.time() - 50)   # the scheduler started it 50 s ago
    seen = {}

    @logged
    def run(project, job, log=print):
        t0 = time.time()                                    # a phase starting now
        seen["since"] = clock.since(t0)
        project.set_status(job, "finished", dict(seconds=round(time.time() - t0, 1)))

    run(prj, job, log=lambda *a: None)
    assert seen["since"] >= 50
    assert prj.summary_of(job.id)["seconds"] >= 50
    assert "finished in 5" in open(prj.job(job.id).log_path, encoding="utf-8").read()
    t0 = time.time()
    assert clock.since(t0) < 1                              # outside a job: since t0
