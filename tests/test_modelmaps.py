# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The maps of a Refine model page (modelmaps.py) and the editor's map target (modelzone.py), on the CPU: the B filter is
exp(-B s^2 / 4) (sharpening low-passed at the resolution), sub-boxes are the map's voxels, the menu lists the job's map
and its refinement's maps, every map comes onto the job's grid (resampled, the hand chosen by correlation), files are
cached, and the editor refines against the chosen map: each edit records it, the saved state brings it back, a state
written before the record still loads, and Save lists the maps used.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelmaps.py
"""
import json
import os

import numpy as np
import pytest
import torch

from celeris import jobs, modelmaps
from celeris import modelval as mv
from celeris import modelzone as mz
from celeris.maputil import read_mrc, write_mrc

from test_modelrefine import APIX, RES, SILENT, frag, synth, _map_job

torch.set_num_threads(2)


def test_bfactor_is_exp_minus_b_s2_over_4():
    n, apix = 32, 1.0
    x = np.arange(n)
    for k in (2, 5, 9):                                  # one Fourier component along x: s = k / (n apix)
        v = np.broadcast_to(np.cos(2 * np.pi * k * x / n), (n, n, n)).astype(np.float32)
        s = k / (n * apix)
        for b in (60.0, -40.0):
            w = modelmaps.bfactor(v, apix, b)
            assert np.allclose(w, v * np.exp(-b * s * s / 4), atol=1e-4)
    # sharpening is low-passed at the resolution: past 1 / (0.9 res) nothing is left
    v = np.broadcast_to(np.cos(2 * np.pi * 14 * x / n), (n, n, n)).astype(np.float32)     # 2.29 A
    assert np.abs(modelmaps.bfactor(v, apix, -100.0, res_a=3.0)).max() < 1e-4
    assert np.allclose(modelmaps.bfactor(v, apix, -100.0, res_a=0.0), v * np.exp(100 * (14 / 32) ** 2 / 4), rtol=1e-3, atol=1e-3)


def test_subbox_and_payload(tmp_path):
    rng = np.random.default_rng(1)
    v = rng.normal(size=(40, 36, 32)).astype(np.float32)
    p = str(tmp_path / "m.mrc")
    write_mrc(p, v, 1.5)
    head, sub = modelmaps.subbox(p, (10.2, 20.7, 30.1), 6.0)         # x, y, z voxels; radius 6 + margin 6 A = 8 voxels
    z0, y0, x0 = head["start"]
    assert head["size"] == list(sub.shape) and np.array_equal(sub, v[z0:z0 + sub.shape[0], y0:y0 + sub.shape[1], x0:x0 + sub.shape[2]])
    assert (z0, y0, x0) == (22, 12, 2) and sub.shape[2] == 18 and sub.shape[0] == 40 - 22   # clipped at the box's end
    raw = modelmaps.box_payload(p, (10.2, 20.7, 30.1), 6.0, dict(key="job"))
    hl = int(np.frombuffer(raw[:4], "<u4")[0])
    h = json.loads(raw[4:4 + hl])
    data = np.frombuffer(raw[4 + hl:], "<f4").reshape(h["size"])
    assert hl % 4 == 0 and h["key"] == "job" and np.array_equal(data, sub)


def test_subbox_smoothed_as_the_view(tmp_path):
    """smooth_a: the cube equals the whole map smoothed by that Gaussian (the 3D view's Smooth), border included."""
    from scipy import ndimage
    rng = np.random.default_rng(2)
    v = rng.normal(size=(48, 44, 40)).astype(np.float32)
    p = str(tmp_path / "m.mrc")
    write_mrc(p, v, 1.2)
    head, sub = modelmaps.subbox(p, (20.0, 22.0, 24.0), 5.0, smooth_a=1.8)          # sigma 1.5 voxels
    whole = ndimage.gaussian_filter(v, 1.5)
    z0, y0, x0 = head["start"]
    ref = whole[z0:z0 + sub.shape[0], y0:y0 + sub.shape[1], x0:x0 + sub.shape[2]]
    assert head["smooth_a"] == 1.8 and np.allclose(sub, ref, atol=1e-5)
    h0, raw = modelmaps.subbox(p, (20.0, 22.0, 24.0), 5.0)
    assert h0["start"] == head["start"] and "smooth_a" not in h0 and not np.allclose(raw, sub, atol=1e-2)


@pytest.fixture(scope="module")
def refined(tmp_path_factory):
    """A Refine3D map job, a second map job with the map at twice the box (another grid), a RefineModel job."""
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("maps")
    p = Project(str(tmp / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = _map_job(p, v)
    n = v.shape[0]
    big = np.zeros((2 * n,) * 3, np.float32)
    big[n // 2:n // 2 + n, n // 2:n // 2 + n, n // 2:n // 2 + n] = v
    oj = p.new_job("Refine3D", dict(sym="C1"), [], "big")
    # Padding adds voxels before voxel zero; preserve the density's physical frame.
    write_mrc(oj.out("map.mrc"), big, APIX, origin_a=(-n // 2 * APIX,) * 3)
    p.set_status(oj, "finished", dict(resolution_a=RES, box=2 * n, apix=APIX))
    mv.write_cif(p.abs("start.cif"), y)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    return p, p.job(j.id), rj, oj, v


def test_validation_page_can_choose_its_maps(refined):
    p, j, rj, _, _ = refined
    vj = jobs.new_job(p, "ModelValidate", {"map": rj.id, "model_job": j.id}, {})
    jobs.registry()["ModelValidate"].run(p, vj, log=SILENT)
    assert modelmaps.choices(p, vj)[0]["key"] == "job"
    assert os.path.isfile(modelmaps.prepare(p, vj)["path"])


def test_choices_and_prepare(refined, monkeypatch):
    p, j, rj, oj, v = refined
    ch = modelmaps.choices(p, j)
    assert ch[0]["key"] == "job" and ch[0]["group"] == "This job"
    rel = [c for c in ch if c["group"] == "Its refinement"]
    other = [c for c in ch if c["group"] == "Other maps of the project"]
    assert any(c["job"] == rj.name for c in rel) and any(c["job"] == oj.name for c in other), ch
    ref = modelmaps.ref_path(p, j)
    g = read_mrc(ref)[0]
    # the job's own map at B 0 is its file; at B -50 a cached copy, low-passed at the resolution
    a = modelmaps.prepare(p, j, "job", 0)
    assert a["path"] == ref and a["cached"]
    k = modelmaps.prepare(p, j, p.rel(ref), 0)       # its file named by path: the file too (was a copy never written)
    assert k["path"] == ref and os.path.isfile(k["path"]) and k["rms"] > 0
    s = modelmaps.prepare(p, j, "job", -50)
    s2 = modelmaps.prepare(p, j, "job", -50)
    assert not s["cached"] and s2["cached"] and s2["path"] == s["path"] and s["path"].startswith(modelmaps.map_dir(j))
    vs = read_mrc(s["path"])[0]
    assert vs.shape == g.shape and s["rms"] > 0 and not np.allclose(vs, g)
    # another grid: resampled onto the job's (box, pixel size), the same density
    key = next(c["key"] for c in other if c["job"] == oj.name)
    r = modelmaps.prepare(p, j, key, 0)
    w = read_mrc(r["path"])[0]
    assert r["resampled"] and w.shape == g.shape and r["cc_job"] > 0.99
    # a job that refined in the mirrored map: the hand that correlates with the job's map is kept
    monkeypatch.setattr(modelmaps, "_flipped", lambda project, job: True)
    from celeris.voltools import flip_hand
    fj = p.new_job("Refine3D", dict(sym="C1"), [], "mirror")
    write_mrc(fj.out("map.mrc"), np.ascontiguousarray(flip_hand(g)), APIX)
    p.set_status(fj, "finished", dict(resolution_a=RES, box=g.shape[0], apix=APIX))
    fkey = p.rel(fj.find("map.mrc"))
    f = modelmaps.prepare(p, j, fkey, 0)
    assert f["flipped"] and f["cc_job"] > 0.99 and f["cc_other_hand"] < f["cc_job"]
    u = modelmaps.prepare(p, j, rel[0]["key"], 0)                          # a map in the job's hand stays as it is
    assert not u["flipped"] and u["cc_job"] > 0.99
    with pytest.raises(ValueError):
        modelmaps.source_of(p, j, "../../etc/passwd")


def _client(p):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris import modelzone_api as mza
    app = FastAPI()
    from celeris import webtasks
    app.include_router(mza.router(lambda: p, scope=webtasks.Fixed(p)))
    return TestClient(app)


def _box(raw: bytes):
    hl = int(np.frombuffer(raw[:4], "<u4")[0])
    h = json.loads(raw[4:4 + hl])
    return h, np.frombuffer(raw[4 + hl:], "<f4").reshape(h["size"])


def test_menu_and_mesh_at_a_finer_sampling(refined):
    """/maps lists the samplings with the grid they give; /mapbox s=2 is the same cube on a grid twice as fine, the
    map's own voxels kept, the frame the job map's voxels; a sampling the menu does not offer is refused; any map of
    the menu (here a sharpened one and another job's grid) takes it; the editor's map is not changed by it."""
    p, j, rj, oj, v = refined
    c = _client(p)
    m = c.get("/api/project/modelzone/maps", params=dict(job=j.name)).json()
    assert [x["s"] for x in m["samplings"]] == list(modelmaps.SAMPLINGS) and abs(m["samplings"][1]["grid_a"] - APIX / 2) < 1e-3
    q = dict(job=j.name, key="job", b=0, x=10.3, y=11.6, z=9.2, r=5)
    h1, a1 = _box(c.get("/api/project/modelzone/mapbox", params=q).content)
    h2, a2 = _box(c.get("/api/project/modelzone/mapbox", params=dict(q, s=2)).content)
    assert "step" not in h1 and h2["step"] == 0.5 and h2["sampling"] == 2.0 and h2["start"] == h1["start"]
    assert np.allclose(a2[::2, ::2, ::2], a1[:(a2.shape[0] + 1) // 2, :(a2.shape[1] + 1) // 2, :(a2.shape[2] + 1) // 2], atol=1e-5 * np.abs(a1).max())
    assert c.get("/api/project/modelzone/mapbox", params=dict(q, s=1.7)).status_code == 400
    for key, b in ((next(x["key"] for x in modelmaps.choices(p, j) if x["job"] == oj.name), 0), ("job", -40)):
        h, a = _box(c.get("/api/project/modelzone/mapbox", params=dict(q, key=key, b=b, s=3)).content)
        assert h["sampling"] == 3.0 and np.isfinite(a).all() and a.size > 27 * a1.size // 2


def test_editor_refines_against_the_chosen_map(refined):
    p, j, rj, oj, v = refined
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    assert eng.target["map"] == "job"
    t = mz._handle(p, j, eng, "set_map", dict(key="job", b=-40))["target"]
    assert t["map"] == "job" and t["b"] == -40 and eng.tvol is not eng.vol and eng.level is not eng.level_job
    r = len(eng.T.res_name) // 2
    eng.x[eng.select([r], None, 8.0)["moving"]] += 0.3
    eng.refine([r], None, 8.0)
    eng.accept()
    assert eng.history[-1]["map"] == dict(map="job", b=-40.0)
    mz._handle(p, j, eng, "set_map", dict(key="job", b=0))                # back: the job's own map and level
    assert eng.tvol is eng.vol and eng.level is eng.level_job
    eng.refine([r - 2], None, 8.0)
    eng.accept()
    assert eng.history[-1]["map"] == dict(map="job", b=0.0)
    assert mz.maps_used(eng.history) == [dict(map="job", b=-40.0, edits=1), dict(map="job", b=0.0, edits=1)]
    st = json.loads(json.dumps(eng.state()))
    assert st["history"][0]["map"] == dict(map="job", b=-40.0)
    e2 = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    e2.restore(st)
    assert e2.history[0]["map"]["b"] == -40.0 and np.allclose(e2.x, eng.x)
    old = json.loads(json.dumps(st))                                       # a state from before the record
    for q in old["history"]:
        q.pop("map", None)
    e3 = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    e3.restore(old)
    assert np.allclose(e3.x, eng.x) and mz.maps_used(e3.history) == [dict(map="job", b=0.0, edits=2)]
    nj = mz.save_as_job(p, j, eng, "edited")
    e = nj.params["edits"]
    side = (e if os.path.isabs(e) else p.abs(e))[:-4] + ".json"
    with open(side, encoding="utf-8") as f:
        rec = json.load(f)
    assert rec["maps"] == mz.maps_used(eng.history) and rec["zones"][0]["map"]["b"] == -40.0
    with pytest.raises(ValueError):
        eng.set_target(np.zeros((4, 4, 4), np.float32), "x", 0)            # another grid is refused


def test_use_half_job_edits_in_its_own_half_only(refined):
    """A RefineModel job refined against half map 1 (use_half: half map 2 is its FSC_free test): the editor's menu has
    that half alone, the page shows it, any other map is refused, the B slider filters that half (not the full map),
    and a session whose edits used another map saves a job without the work / free test."""
    p, j0, rj, oj, v = refined
    g = np.random.default_rng(5)
    h1 = (v + 0.3 * v.std() * g.normal(size=v.shape)).astype(np.float32)
    h2 = (v + 0.3 * v.std() * g.normal(size=v.shape)).astype(np.float32)
    hj = p.new_job("Refine3D", dict(sym="C1"), [], "halves")
    for nm, a in (("map.mrc", v), ("map_nomask.mrc", v), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2)):
        write_mrc(hj.out(nm), a, APIX)
    p.set_status(hj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    j = jobs.new_job(p, "RefineModel", {"map": hj.id}, dict(model="start.cif", rotamers=False, adp=False, use_half=1))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    j = p.job(j.id)
    assert modelmaps.work_half(p, j) == 1 and modelmaps.work_half(p, j0) == 0
    ch = modelmaps.choices(p, j)
    assert [c["key"] for c in ch] == ["job"] and ch[0]["free_half"] == 2 and "half1" in ch[0]["file"]
    a = modelmaps.prepare(p, j, "job", 0)                  # shown: half map 1 on the trace's grid, not the full map
    assert np.allclose(read_mrc(a["path"])[0], h1, atol=1e-5)
    b = modelmaps.prepare(p, j, "job", 40)                 # B on the work half
    assert np.allclose(read_mrc(b["path"])[0], modelmaps.bfactor(h1, APIX, 40, RES), atol=1e-4)
    for key in (p.rel(hj.find("half2_unfil.mrc")), p.rel(hj.find("map.mrc"))):
        with pytest.raises(ValueError, match="free"):
            modelmaps.prepare(p, j, key, 0)
    c = _client(p)                                         # a finer sampling (display) changes none of it
    assert c.get("/api/project/modelzone/mapbox", params=dict(job=j.name, key="job", x=8, y=8, z=8, r=4, s=2)).status_code == 200
    q = c.get("/api/project/modelzone/mapbox", params=dict(job=j.name, key=p.rel(hj.find("map.mrc")), x=8, y=8, z=8, r=4, s=2))
    assert q.status_code == 400 and "free" in q.json()["detail"]
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    assert np.allclose(eng.vol.cpu().numpy() if torch.is_tensor(eng.vol) else eng.vol, h1, atol=1e-5)
    with pytest.raises(ValueError, match="free"):
        mz._handle(p, j, eng, "set_map", dict(key=p.rel(hj.find("map.mrc")), b=0))
    t = mz._handle(p, j, eng, "set_map", dict(key="job", b=40))["target"]
    assert np.allclose(eng.tvol.cpu().numpy(), modelmaps.bfactor(h1, APIX, 40, RES), atol=1e-4) and t["b"] == 40
    r = len(eng.T.res_name) // 2
    eng.refine([r], None, 6.0)
    eng.accept()
    nj = mz.save_as_job(p, j, eng, "edited_half")         # the work half only: the test is kept
    assert nj.params["use_half"] == 1
    eng.history[-1]["map"] = dict(map=p.rel(hj.find("map.mrc")), b=0.0)     # a session before the refusal
    nj2 = mz.save_as_job(p, j, eng, "edited_full")
    assert nj2.params.get("use_half", 0) == 0
    jobs.registry()["RefineModel"].run(p, nj2, log=SILENT)
    s = p.summary_of(p.job(nj2.id))
    assert s.get("free_half_used") and any("half map 2" in w for w in s["warnings"])
    assert s.get("work_free_test") != "tested"
