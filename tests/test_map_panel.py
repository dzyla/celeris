# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model page's Maps panel on the server, on the CPU (modelmaps.read_panel / write_panel, modelzone.target_entry,
/api/project/modelzone/maps | mapspanel): the panel's maps (by menu key and by a file uploaded into the project) are
checked and kept per job, the map the editor refines against changes as an undoable edit kept in state.json (a reopened
session refines against it again), an open edit refuses the change, and a use_half job shows and refines against its own
half only.

    CELERIS_DEVICE=cpu pytest -q tests/test_map_panel.py
"""
import json
import os

import numpy as np
import pytest
import torch

from celeris import modelmaps
from celeris import modelzone as mz
from celeris.maputil import read_mrc, write_mrc

from test_modelmaps import refined, _client          # noqa: F401  (the module's fixture: a RefineModel job and its maps)
from test_modelrefine import APIX, RES, SILENT

torch.set_num_threads(2)


def _upload(p, v, name):
    """A map file as the dashboard's Upload… leaves it (webapp project_upload, kind map): uploads/maps/<name>."""
    d = p.abs(os.path.join("uploads", "maps"))
    os.makedirs(d, exist_ok=True)
    write_mrc(os.path.join(d, name), v, APIX)
    return f"uploads/maps/{name}"


def test_panel_kept_per_job(refined):
    p, j, rj, oj, v = refined
    c = _client(p)
    m = c.get("/api/project/modelzone/maps", params=dict(job=j.name)).json()
    assert m["panel"] is None and m["target"] == dict(map="job", b=0.0) and m["work_half"] == 0
    assert m["panel_max"] == modelmaps.PANEL_MAX and m["colours"][0] == "coot"
    ch = modelmaps.choices(p, j)
    other = next(x["key"] for x in ch if x["job"] == oj.name)
    up = _upload(p, (0.5 * v).astype(np.float32), "mine.mrc")
    rows = [dict(id="m1", key="job", b=0, style="surface", colour="coot", sigma=1.2),
            dict(id="m2", key=other, b=-40, style="mesh", colour="orange", sigma=2.0),
            dict(id="m3", key=up, b=80, style="surface", colour="green", sigma=0.8, visible=False),   # a second surface
            dict(id="m4", key=modelmaps.DIFF_KEY, b=50, style="surface", colour="nope", sigma=3)]
    r = c.post("/api/project/modelzone/mapspanel", json=dict(job=j.name, panel=dict(maps=rows, view="m1", active="m2", target_id="m4", sampling=2)))
    assert r.status_code == 200, r.text
    out = r.json()["panel"]
    by = {x["id"]: x for x in out["maps"]}
    assert [x["key"] for x in out["maps"]] == ["job", other, up, modelmaps.DIFF_KEY]
    assert by["m1"]["style"] == "surface" and by["m3"]["style"] == "mesh" and by["m4"]["style"] == "mesh"   # one surface: the view's
    assert by["m4"]["b"] == 0 and by["m4"]["colour"] in modelmaps.PANEL_COLOURS and by["m3"]["visible"] is False
    assert out["view"] == "m1" and out["active"] == "m2" and out["sampling"] == 2.0
    assert out["target_id"] is None                                         # the difference map is never the target
    again = c.get("/api/project/modelzone/maps", params=dict(job=j.name)).json()["panel"]
    assert again["maps"] == out["maps"] and again["active"] == "m2"
    # the uploaded file is prepared on the job's grid like any map of the menu
    pr = c.post("/api/project/modelzone/map", json=dict(job=j.name, key=up, b=0)).json()
    assert pr["source"] == up and read_mrc(modelmaps.prepare(p, j, up, 0)["path"])[0].shape == v.shape
    # a map outside the project, a sampling not offered, too many rows, an unknown job
    bad = c.post("/api/project/modelzone/mapspanel", json=dict(job=j.name, panel=dict(maps=[dict(id="m1", key="/etc/hosts")])))
    assert bad.status_code == 400 and "outside the project" in bad.json()["detail"]
    many = [dict(id=f"m{k}", key="job", b=10 * k) for k in range(1, 12)]
    out2 = c.post("/api/project/modelzone/mapspanel", json=dict(job=j.name, panel=dict(maps=many, sampling=1.7, target_id="m1"))).json()["panel"]
    assert len(out2["maps"]) == modelmaps.PANEL_MAX and out2["sampling"] == 1.0 and out2["target_id"] == "m1"
    assert out2["maps"][0]["style"] == "mesh" and out2["view"] == "m1"     # (no surface row: the view holds the first, as a mesh)
    assert c.post("/api/project/modelzone/mapspanel", json=dict(job="999", panel={})).status_code in (400, 404)
    # a file deleted since: the saved panel opens without it and says so
    c.post("/api/project/modelzone/mapspanel", json=dict(job=j.name, panel=dict(maps=rows[:3], target_id="m1", target_pending=True)))
    assert modelmaps.read_panel(p, j)["target_pending"] is True
    os.remove(p.abs(up))
    got = modelmaps.read_panel(p, j)
    assert [x["key"] for x in got["maps"]] == ["job", other] and got["dropped"][0]["key"] == up


def test_target_change_is_an_undoable_edit(refined):
    p, j, rj, oj, v = refined
    for f in ("state.json",):                                               # (a session of an earlier test)
        q = os.path.join(j.data_path, "model_edit", f)
        if os.path.exists(q):
            os.remove(q)
    other = next(x["key"] for x in modelmaps.choices(p, j) if x["job"] == oj.name)
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    n0 = len(eng.history)
    x0 = eng.x.copy()
    out = mz._handle(p, j, eng, "set_map", dict(key=other, b=-30))
    assert out["entry"] and out["target"]["map"] == other and out["target"]["b"] == -30
    assert len(eng.history) == n0 + 1 and eng.history[-1]["what"].startswith("refine against") and np.array_equal(eng.x, x0)
    assert eng.tvol is not eng.vol and eng.where()["map_target"]["map"] == other
    assert modelmaps.applied_target(j) == dict(map=other, b=-30.0)         # state.json keeps it
    assert mz._handle(p, j, eng, "set_map", dict(key=other, b=-30))["entry"] is False     # the same map: no entry
    # an edit refined against it, then undo / redo walk back through the change of map
    r = len(eng.T.res_name) // 2
    eng.x[eng.select([r], None, 8.0)["moving"]] += 0.3
    mz._handle(p, j, eng, "refine", dict(residues=[r], diameter_a=8.0))
    with pytest.raises(ValueError, match="open edit"):                      # a running refinement keeps its map
        mz._handle(p, j, eng, "set_map", dict(key="job", b=0))
    mz._handle(p, j, eng, "accept", {})
    assert eng.history[-1]["map"] == dict(map=other, b=-30.0)
    mz._handle(p, j, eng, "undo", {})                                       # the edit
    u = mz._handle(p, j, eng, "undo", {})                                   # the change of map
    assert eng.target["map"] == "job" and eng.tvol is eng.vol and u["map_target"]["map"] == "job"
    assert modelmaps.applied_target(j) == dict(map="job", b=0.0)
    rd = mz._handle(p, j, eng, "redo", {})
    assert rd["map_target"]["map"] == other and eng.tvol is not eng.vol and modelmaps.applied_target(j)["map"] == other
    mz._handle(p, j, eng, "redo", {})
    assert mz.maps_used(eng.history) == [dict(map=other, b=-30.0, edits=1)]   # the change itself refined nothing
    # a reopened session refines against the same map, and its history still undoes the change
    e2 = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    assert e2.target["map"] == other and e2.target["b"] == -30 and e2.tvol is not e2.vol and np.allclose(e2.x, eng.x)
    e2.undo()
    e2.undo()
    assert e2.target["map"] == "job" and e2.tvol is e2.vol
    # Save as job records the target
    nj = mz.save_as_job(p, j, eng, "target_saved")
    e = nj.params["edits"]
    with open((e if os.path.isabs(e) else p.abs(e))[:-4] + ".json", encoding="utf-8") as f:
        rec = json.load(f)
    assert rec["target"] == dict(map=other, b=-30.0) and rec["maps"] == [dict(map=other, b=-30.0, edits=1)]
    # the difference map is shown, never refined against
    with pytest.raises(ValueError, match="never refined against"):
        mz._handle(p, j, eng, "set_map", dict(key=modelmaps.DIFF_KEY, b=0))
    mz._handle(p, j, eng, "set_map", dict(key="job", b=0))
    os.remove(os.path.join(j.data_path, "model_edit", "state.json"))


def test_use_half_job_panel_and_target(refined):
    """A RefineModel job refined against half map 1: its panel holds that half alone (other maps, the difference map
    refused), and the editor's target can only be that half (any B)."""
    from celeris import jobs
    p, j0, rj, oj, v = refined
    g = np.random.default_rng(7)
    hj = p.new_job("Refine3D", dict(sym="C1"), [], "halves_panel")
    for nm, a in (("map.mrc", v), ("half1_unfil.mrc", v + 0.2 * v.std() * g.normal(size=v.shape)),
                  ("half2_unfil.mrc", v + 0.2 * v.std() * g.normal(size=v.shape))):
        write_mrc(hj.out(nm), np.asarray(a, np.float32), APIX)
    p.set_status(hj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    j = jobs.new_job(p, "RefineModel", {"map": hj.id}, dict(model="start.cif", rotamers=False, adp=False, use_half=1))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    j = p.job(j.id)
    c = _client(p)
    assert c.get("/api/project/modelzone/maps", params=dict(job=j.name)).json()["work_half"] == 1
    for key in (p.rel(hj.find("map.mrc")), p.rel(hj.find("half2_unfil.mrc")), modelmaps.DIFF_KEY):
        r = c.post("/api/project/modelzone/mapspanel", json=dict(job=j.name, panel=dict(maps=[dict(id="m1", key="job"), dict(id="m2", key=key)])))
        assert r.status_code == 400 and "half" in r.json()["detail"], (key, r.text)
    ok = c.post("/api/project/modelzone/mapspanel", json=dict(job=j.name, panel=dict(
        maps=[dict(id="m1", key="job"), dict(id="m2", key="job", b=-40)], target_id="m2"))).json()["panel"]
    assert ok["target_id"] == "m2"                                          # its own half, sharpened: allowed
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    with pytest.raises(ValueError, match="free"):
        mz._handle(p, j, eng, "set_map", dict(key=p.rel(hj.find("map.mrc")), b=0))
    assert len(eng.history) == 0
    assert mz._handle(p, j, eng, "set_map", dict(key="job", b=-40))["entry"]


def test_a_deleted_job_keeps_no_panel(refined):
    """A panel's save can arrive after its job was deleted (sent as the page closes): refused, and no data/NNN folder
    is made again beside the job's folder in the Trash."""
    p, j, rj, oj, v = refined
    c = _client(p)
    panel = dict(maps=[dict(id="m1", key="job", b=0, style="surface", colour="coot", sigma=1.2)], view="m1")
    assert c.post("/api/project/modelzone/mapspanel", json=dict(job=j.name, panel=panel)).status_code == 200
    f = modelmaps.panel_path(j)
    assert os.path.isfile(f)
    p.delete_job(j.name, force=True)
    r = c.post("/api/project/modelzone/mapspanel", json=dict(job=j.name, panel=panel))
    assert r.status_code == 400 and "deleted" in r.json()["detail"]
    assert not os.path.exists(f) and not os.path.isdir(os.path.dirname(f))
