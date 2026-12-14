# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project's atomic models for a model setting's chooser (modelcatalog.py, /api/project/models): the models finished
jobs hold, the files in models/, files earlier jobs' settings named; newest first, one entry per real file, missing
files left out, `value` = what the setting takes. CPU, a few seconds.

    pytest -q tests/test_model_choices.py
"""
import os
import time

from celeris import modelcatalog as mc
from celeris.project import Project

ATOMS = "data_x\nloop_\n_atom_site.id\n1\n"


def _write(p, text=ATOMS):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    return p


def build(base):
    prj = Project(os.path.join(base, "prj"))
    outside = _write(os.path.join(base, "ref", "outside.cif"))           # a model the user browsed to, outside
    models = os.path.join(prj.root, "models")
    old_dl = _write(os.path.join(models, "6cvm.cif"))                     # a PDB entry model_source downloaded
    t0 = time.time() - 1000
    os.utime(old_dl, (t0, t0))                                            # older than every job
    J = {}
    J["fit1"] = prj.new_job("FitModel", dict(model=outside, map=0), label="first")
    J["fit1"].params["map"] = 0
    _write(J["fit1"].out("fitted.cif"))
    prj.set_status(J["fit1"], "finished", dict(atoms=1234, chains=2, cc=0.7, cc_mask=0.812, q_mean=0.401))
    time.sleep(0.02)
    J["failed"] = prj.new_job("FitModel", dict(model="ref/nowhere.cif"), label="gone")   # its model file is missing
    prj.set_status(J["failed"], "failed", {})
    time.sleep(0.02)
    J["val"] = prj.new_job("ModelValidate", dict(model="", model_job=J["fit1"].id), label="check")
    prj.set_status(J["val"], "finished", {})
    time.sleep(0.02)
    # the fit's model named again by path (relative and absolute: one entry) and the PDB id (the download)
    rel = os.path.relpath(J["fit1"].find("fitted.cif"), prj.root)
    J["ref1"] = prj.new_job("RefineModel", dict(model=rel), label="by_path")
    prj.set_status(J["ref1"], "failed", {})
    J["ref2"] = prj.new_job("ModelMap", dict(model=J["fit1"].find("fitted.cif")), label="abs_path")
    prj.set_status(J["ref2"], "finished", {})
    J["pdb"] = prj.new_job("FitModel", dict(model="6cvm"), label="pdb_id")
    prj.set_status(J["pdb"], "failed", {})
    time.sleep(0.02)
    up = _write(os.path.join(models, "my_upload.pdb"))                    # Upload…: newest of all
    t1 = time.time() + 100
    os.utime(up, (t1, t1))
    _write(os.path.join(models, "notes.txt"), "not a model")
    os.makedirs(os.path.join(models, "metadata"), exist_ok=True)
    return prj, J, outside


def test_models_listed_newest_first_dedup_missing_dropped(tmp_path):
    prj, J, outside = build(str(tmp_path))
    R = mc.records(prj, use_cache=False)
    files = [r["file"] for r in R]
    # newest first by the job that made or last used each (the upload by its file time)
    assert files == ["my_upload.pdb", "6cvm.cif", f"j{J['fit1'].id:03d}_fitted.cif", "outside.cif"], files
    up, dl, fit, out = R
    assert up["source"] == "models" and up["value"] == "models/my_upload.pdb" and up["pdb_id"] is None
    # the download is the PDB id the setting took; its newest use (job "pdb") puts it above older entries
    assert dl["source"] == "models" and dl["value"] == "6CVM" and dl["used_by"] == [J["pdb"].id]
    assert out["source"] == "file" and out["value"] == outside and out["used_by"] == [J["fit1"].id] and not out["inside"]
    assert fit["source"] == "job" and fit["job_id"] == J["fit1"].id and fit["type"] == "FitModel" and fit["label"] == "first"
    assert fit["value"] == os.path.relpath(J["fit1"].find("fitted.cif"), prj.root).replace(os.sep, "/")
    assert (fit["atoms"], fit["chains"]) == (1234, 2) and fit["key"] == "CC_mask 0.81 · Q 0.40"
    # used by the validation (model_job) and both settings that named its file (relative / absolute: one entry)
    assert fit["used_by"] == sorted([J["val"].id, J["ref1"].id, J["ref2"].id], reverse=True)
    assert not any("nowhere" in r["path"] for r in R) and not any(r["file"] == "notes.txt" for r in R)


def test_cache_follows_jobs_and_models_folder(tmp_path):
    prj, J, _ = build(str(tmp_path))
    n = len(mc.records(prj))
    assert len(mc.records(prj)) == n                                     # cached
    p = _write(os.path.join(prj.root, "models", "another.cif"))
    t = time.time() + 200
    os.utime(os.path.join(prj.root, "models"), (t, t))
    R = mc.records(prj)
    assert len(R) == n + 1 and any(r["file"] == "another.cif" for r in R)
    os.remove(p)
    j = prj.new_job("FitModel", dict(model="models/my_upload.pdb"), label="later")   # a catalog change: read again
    prj.set_status(j, "failed", {})
    R = mc.records(prj)
    assert len(R) == n and R[0]["file"] == "my_upload.pdb" and j.id in R[0]["used_by"]


def test_endpoint(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, J, _ = build(str(tmp_path))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.get("/api/project/models")
    assert r.status_code == 200
    d = r.json()
    assert [x["file"] for x in d][:2] == ["my_upload.pdb", "6cvm.cif"] and d[2]["job_id"] == J["fit1"].id
    js = open(os.path.join(os.path.dirname(webapp.__file__), "web", "inputs.js"), encoding="utf-8").read()
    assert "/api/project/models" in js and "modelChoosers(t)" in js


def test_model_map_on_a_grid_with_another_pixel_size_keeps_its_frame(tmp_path):
    """ModelMap with a grid map and the pixel size or box given: the model was centred (the grid's origin dropped), so
    the map no longer lay on the grid map's frame. Now the grid's centre voxel stays at the same point (A)."""
    import numpy as np
    from celeris import molmap
    from celeris.importmap import _write as write_map
    from celeris.maputil import read_mrc
    prj = Project(str(tmp_path / "prj"))
    g = prj.new_job("ImportMap", {}, [], "grid")
    origin0, n0, a0 = np.array([100.0, -40.0, 12.0]), 40, 2.0
    for name in ("map.mrc", "map_nomask.mrc"):
        write_map(g.out(name), np.zeros((n0, n0, n0), np.float32), a0, origin0)
    prj.set_status(g, "finished", dict(box=n0, apix=a0))
    atom = origin0 + np.array([30.0, 50.0, 44.0])          # off the grid's centre (40, 40, 40 A from its corner)
    pdb = tmp_path / "m.pdb"
    pdb.write_text(f"ATOM      1  CA  ALA A   1    {atom[0]:8.3f}{atom[1]:8.3f}{atom[2]:8.3f}  1.00 20.00           C\nEND\n", encoding="utf-8")
    for over in (dict(apix=1.0, box=60), dict(box=50)):
        j = molmap.model_map_job(prj, grid=g.id, s=molmap.ModelMapSettings(model=str(pdb), resolution_a=6.0, **over))
        molmap.run_model_map(prj, j, log=lambda *a: None)
        apix, box = over.get("apix", a0), over["box"]
        want = origin0 + (n0 // 2) * a0 - (box // 2) * apix
        got = np.asarray(prj.summary_of(j)["origin_a"])
        assert np.allclose(got, want, atol=1e-3), (over, got, want)
        v, ap = read_mrc(j.find("map.mrc"))[:2]
        peak = np.array(np.unravel_index(np.argmax(v), v.shape))[::-1] * apix + got     # (z y x) -> x y z, A
        assert np.allclose(peak, atom, atol=apix), (over, peak, atom)
