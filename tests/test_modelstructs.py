# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model page's Structures panel on the server, on the CPU (celeris/modelstructs.py, /api/project/modelstructs*): a
Structor-like job (its refined model of two chains, B a copy of A turned and moved; its C-alpha trace of UNK residues;
the model built before refinement) and files in models/. The list groups them with chains and atom counts and marks the
job's model active; a structure is served on the page's voxel frame with per residue B; chain to chain (B onto A of the
same file) and the whole model onto a copy turned by a known rotation come back with RMSD ~0 and the inverse move; the
trace (no sequence) compared as placed pairs by distance, 0 A apart; adenylate kinase open (4AKE) onto closed (1AKE)
prunes the moving lids (matchmaker); a saved aligned copy holds the moved coordinates; paths outside the project are
refused. 6CVM chain A vs chain B (beta-galactosidase, D2) when the entry can be fetched or CELERIS_TEST_6CVM names a file.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelstructs.py
"""
import json
import os
import shutil
from dataclasses import replace

import numpy as np
import pytest

from celeris import modelstructs as ms
from celeris import modelval as mv

from test_modelrefine import frag

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
APIX = 1.1


def _rot(deg, axis):
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    R = np.eye(3)
    i, j = [k for k in range(3) if k != axis]
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


R0 = _rot(37, 2) @ _rot(21, 0)
T0 = np.array([31.0, -12.0, 7.5])


def _cat(ms_):
    from celeris import modelzone as mz
    return mz.cat_models(ms_)


@pytest.fixture(scope="module")
def prj(tmp_path_factory):
    from celeris.project import Project
    p = Project(str(tmp_path_factory.mktemp("structs") / "prj"))
    a = frag("protein")
    a = mv.subset(a, ~np.isin(a.element.astype(str), ("H", "D")))
    a = replace(a, chain=np.array(["A"] * len(a)), b=np.linspace(20, 80, len(a)))
    X = np.asarray(a.xyz, float)
    b = replace(a, xyz=X @ R0.T + T0, chain=np.array(["B"] * len(a)))
    model = _cat([a, b])
    j = p.new_job("Structor", {}, [], "fixture")
    mv.write_cif(j.out("fitted.cif"), model)
    ca = mv.subset(a, np.asarray(a.name).astype(str) == "CA")
    tr = replace(ca, resname=np.array(["UNK"] * len(ca)), chain=np.array(["Z"] * len(ca)))
    mv.write_cif(j.out("structor_trace.cif"), tr)
    bb = mv.subset(model, np.isin(np.asarray(model.name).astype(str), ("N", "CA", "C", "O", "CB")))
    mv.write_cif(j.out("structor_built.cif"), bb)
    origin = X.mean(0) - 30.0
    mv.write_trace(j.out("model_trace.json"), model, APIX, origin, "map.mrc")
    p.set_status(j, "finished", dict(atoms=len(model), chains=2))
    os.makedirs(p.abs("models"), exist_ok=True)
    turned = replace(model, xyz=np.asarray(model.xyz, float) @ R0.T + T0)
    mv.write_cif(p.abs("models/turned.cif"), turned)
    for n in ("adk_1ake_a_ca.pdb", "adk_4ake_a_ca.pdb"):
        shutil.copy(os.path.join(DATA, n), p.abs(os.path.join("models", n)))
    return p, p.job(j.id), model, origin


def _client(p):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris import modelstructs_api
    app = FastAPI()
    app.include_router(modelstructs_api.router(lambda: p))
    return TestClient(app)


def test_list_groups_and_active(prj):
    p, j, model, _ = prj
    d = ms.entries(p, j)
    own = next(g for g in d["groups"] if g["key"] == "own")["items"]
    names = [e["name"] for e in own]
    assert names[:3] == ["Refined model", "C-alpha trace", "Built, before refinement"], names
    assert own[0]["main"] and d["active"] == own[0]["id"] and own[0]["id"].endswith("_fitted.cif")
    assert own[0]["chains"] == ["A", "B"] and own[0]["atoms"] == len(model)
    assert own[1]["chains"] == ["Z"] and own[1]["atoms"] == int((np.asarray(model.name).astype(str) == "CA").sum()) // 2
    files = {e["file"]: e for g in d["groups"] for e in g["items"] if g["key"] == "models"}
    assert {"turned.cif", "adk_1ake_a_ca.pdb", "adk_4ake_a_ca.pdb"} <= set(files)
    assert files["adk_1ake_a_ca.pdb"]["atoms"] == 214 and files["adk_1ake_a_ca.pdb"]["chains"] == ["A"]
    assert d["frame"]["apix"] == pytest.approx(APIX)


def test_trace_on_the_page_frame(prj):
    p, j, model, origin = prj
    t = ms.trace(p, j, "models/turned.cif")
    X = np.asarray(t["xyz"], float).reshape(-1, 3) * APIX + origin
    want = np.asarray(model.xyz, float) @ R0.T + T0
    assert np.abs(X - want).max() < 0.02
    assert t["residues"]["b"] is not None and len(t["residues"]["b"]) == len(t["residues"]["key"])
    assert t["info"]["chains"] == ["A", "B"]


def test_q_only_on_the_jobs_model(prj, tmp_path):
    """The job's report.json scores its model alone: the model built before refinement (same residue keys) gets no Q."""
    p, j, model, _ = prj
    keys = ms.trace(p, j, ms._rel(p, j.find("fitted.cif")))["residues"]["key"]
    path = j.out("report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"residues": {"key": keys, "q": [0.7] * len(keys), "cc": [0.8] * len(keys)}}, f)
    try:
        own = ms.trace(p, j, ms._rel(p, j.find("fitted.cif")))
        built = ms.trace(p, j, ms._rel(p, j.find("structor_built.cif")))
        assert own["residues"]["q"][0] == 0.7
        assert "q" not in built["residues"] or not any(v is not None for v in built["residues"]["q"])
    finally:
        os.remove(path)


def test_chain_to_chain_known_rotation(prj):
    """B of the job's model onto its A: RMSD ~0, the move is (R0, T0)'s inverse, every pair kept."""
    p, j, model, _ = prj
    rel = ms._rel(p, j.find("fitted.cif"))
    out = ms.compare(p, j, rel, rel, chain_pairs=[["A", "B"]])
    assert out["rmsd"] < 3e-3 and out["n_pruned"] == out["n_pairs"] > 10
    assert [(c["a"], c["b"], c["by"]) for c in out["per_chain"]] == [("A", "B", "sequence")]
    R, t = np.asarray(out["transform"]["R"]), np.asarray(out["transform"]["t"])
    assert np.allclose(R, R0.T, atol=1e-4) and np.allclose(t, -R0.T @ T0, atol=0.01)   # (coordinates written to 0.001 A)
    assert max(out["residues"]["dist"]) < 5e-3 and out["residues"]["b"][0].startswith("B:")


def test_whole_model_onto_a_turned_copy(prj):
    """The turned copy (as a whole) onto the job's model: chains paired A-A, B-B by sequence, RMSD ~0; with the
    copy's present view transform given, the answer composes with it."""
    p, j, _, _ = prj
    rel = ms._rel(p, j.find("fitted.cif"))
    out = ms.compare(p, j, rel, "models/turned.cif")
    assert sorted((c["a"], c["b"]) for c in out["per_chain"]) == [("A", "A"), ("B", "B")]
    assert out["rmsd"] < 3e-3 and out["rmsd_all"] < 3e-3
    R = np.asarray(out["transform"]["R"])
    assert np.allclose(R, R0.T, atol=1e-4)
    # the copy already moved half way (a view transform): the new transform still puts it on the model
    half = dict(R=_rot(10, 1).tolist(), t=[3.0, 4.0, 5.0])
    out2 = ms.compare(p, j, rel, "models/turned.cif", tb=half)
    R2, t2 = np.asarray(out2["transform"]["R"]), np.asarray(out2["transform"]["t"])
    assert np.allclose(R2, R0.T, atol=1e-4) and np.allclose(t2, -R0.T @ T0, atol=0.01)
    nofit = ms.compare(p, j, rel, "models/turned.cif", fit=False)
    assert nofit["transform"] is None and nofit["rmsd_all"] > 10


def test_trace_without_sequence_compared_as_placed(prj):
    """The C-alpha trace (UNK residues, its own chain) vs the refined model: paired by C-alpha distance, 0 A apart."""
    p, j, _, _ = prj
    rel = ms._rel(p, j.find("fitted.cif"))
    tr = ms._rel(p, j.find("structor_trace.cif"))
    out = ms.compare(p, j, rel, tr, fit=False)
    assert out["per_chain"] and out["per_chain"][0]["by"] == "distance" and out["per_chain"][0]["b"] == "Z"
    assert out["rmsd_all"] < 0.01 and out["within"]["1"] == out["n_pairs"]


def test_adenylate_kinase_open_onto_closed(prj):
    """4AKE (open) onto 1AKE (closed), C-alphas: the core fits within the cutoff, the lids are pruned, all pairs far."""
    p, j, _, _ = prj
    out = ms.compare(p, j, "models/adk_1ake_a_ca.pdb", "models/adk_4ake_a_ca.pdb")
    assert out["n_pairs"] == 214 and out["identity"] == 1.0
    assert out["rmsd"] < 1.5 and 60 < out["n_pruned"] < 200 and out["rmsd_all"] > 4.0


def test_api_list_trace_compare_save_and_refusals(prj):
    p, j, model, _ = prj
    c = _client(p)
    d = c.get("/api/project/modelstructs", params=dict(job=j.name)).json()
    act = d["active"]
    t = c.get("/api/project/modelstructs/trace", params=dict(job=j.name, id="models/adk_4ake_a_ca.pdb")).json()
    assert t["n_atoms"] == 214
    out = c.post("/api/project/modelstructs/compare", json=dict(job=j.name, a=act, b="models/turned.cif")).json()
    assert out["rmsd"] < 3e-3
    sv = c.post("/api/project/modelstructs/save", json=dict(job=j.name, id="models/turned.cif", transform=out["transform"])).json()
    assert sv["id"].startswith("models/turned_aligned_") and os.path.isfile(p.abs(sv["id"]))
    back = mv.read_model(p.abs(sv["id"]))
    assert np.abs(np.asarray(back.xyz, float) - np.asarray(model.xyz, float)).max() < 0.01
    add = c.post("/api/project/modelstructs/add", json=dict(job=j.name, spec="models/adk_1ake_a_ca.pdb")).json()
    assert add["atoms"] == 214 and add["added"]
    for bad in ("/etc/hosts", "../outside.cif", "models/none.cif", "jobs"):
        r = c.get("/api/project/modelstructs/trace", params=dict(job=j.name, id=bad))
        assert r.status_code == 400, bad
    r = c.post("/api/project/modelstructs/compare", json=dict(job=j.name, a=act, b=act, chain_pairs=[["A", "Q"]]))
    assert r.status_code == 400 and "chain Q" in r.json()["detail"]
    from celeris import access
    for path in ("compare", "save", "add"):
        assert ("POST", f"/api/project/modelstructs/{path}") in access.ROUTES


def _6cvm():
    p = os.environ.get("CELERIS_TEST_6CVM", "")
    if p and os.path.isfile(p):
        return p
    try:
        d = os.path.join(os.path.expanduser("~"), ".cache", "celeris-tests")
        os.makedirs(d, exist_ok=True)
        q = os.path.join(d, "6cvm.cif")
        return q if os.path.isfile(q) else mv.fetch_model("6CVM", d, log=lambda *a, **k: None)
    except Exception:                                            # noqa: BLE001 - no network: skipped
        return None


def test_6cvm_chain_a_onto_chain_b(prj):
    """beta-galactosidase 6CVM (D2): chain B onto chain A of the deposited model, 1,000+ C-alpha pairs, sub-0.5 A."""
    src = _6cvm()
    if not src:
        pytest.skip("6CVM not available (no network; CELERIS_TEST_6CVM names a local copy)")
    p, j, _, _ = prj
    shutil.copy(src, p.abs("models/6cvm.cif"))
    out = ms.compare(p, j, "models/6cvm.cif", "models/6cvm.cif", chain_pairs=[["A", "B"]])
    assert out["n_pairs"] > 1000 and out["rmsd"] < 0.5 and out["n_pruned"] > 0.95 * out["n_pairs"], {k: out[k] for k in ("n_pairs", "n_pruned", "rmsd", "rmsd_all")}
    whole = ms.compare(p, j, "models/6cvm.cif", "models/6cvm.cif")
    assert whole["rmsd"] < 3e-3 and len(whole["per_chain"]) == 4
    print(json.dumps({k: out[k] for k in ("n_pairs", "n_pruned", "rmsd", "rmsd_all")}))


def browser_project(tmp_path):
    """A refined model job (tests/test_modelrefine.py's) with Structor's stage files beside its model - the C-alpha trace
    (UNK, chain Z) and the model built before refinement - and models/turned_b.cif: its model as chain B, turned by R0
    and moved by T0 (chain to chain onto the job's chain: RMSD ~0)."""
    from test_modelrefine import _refined_job
    p, j, _ = _refined_job(tmp_path, 0.5)
    j = p.job(j.id)
    m = ms.read(mv.model_file(j))
    ca = mv.subset(m, np.asarray(m.name).astype(str) == "CA")
    mv.write_cif(j.out("structor_trace.cif"), replace(ca, resname=np.array(["UNK"] * len(ca)), chain=np.array(["Z"] * len(ca))))
    mv.write_cif(j.out("structor_built.cif"), mv.subset(m, np.isin(np.asarray(m.name).astype(str), ("N", "CA", "C", "O", "CB"))))
    os.makedirs(p.abs("models"), exist_ok=True)
    X = np.asarray(m.xyz, float)
    c = X.mean(0)
    mv.write_cif(p.abs("models/turned_b.cif"), replace(m, xyz=(X - c) @ R0.T + c + T0, chain=np.array(["B"] * len(m))))
    return p, j


def test_another_structure_scored_in_the_jobs_map(tmp_path):
    """Make active: the model built before refinement and the C-alpha trace scored in the job's map as its model was
    (report.json, residues.csv, model_trace.json in data/NNN/structs/<key>/); the job's own model answers with the job's
    files; the built model's per-residue table has its own residues and its fit is below the refined model's."""
    p, j = browser_project(tmp_path)
    home = ms._rel(p, mv.model_file(j))
    st = ms.report_state(p, j, home)
    assert st["state"] == "done" and st["source"] == "job"
    with open(j.find("report.json"), encoding="utf-8") as f:
        mine = json.load(f)["summary"]
    for name in ("structor_built.cif", "structor_trace.cif"):
        rel = ms._rel(p, j.find(name))
        assert ms.report_state(p, j, rel)["state"] == "none"
        summ = ms.report_of(p, j, rel, log=lambda *a, **k: None)
        st = ms.report_state(p, j, rel)
        assert st["state"] == "done" and st["source"] == "request", st
        for n in ms.REPORT_FILES:
            assert os.path.isfile(p.abs(st["files"][n])), n
        with open(p.abs(st["files"]["report.json"]), encoding="utf-8") as f:
            rep = json.load(f)
        assert rep["summary"]["model"] == rel and rep["summary"]["resolution_a"] == mine["resolution_a"]
        assert len(rep["residues"]["key"]) == 45, len(rep["residues"]["key"])
        print(name, {k: summ.get(k) for k in ("cc_mask", "q_mean", "atoms")}, "job's model", {k: mine.get(k) for k in ("cc_mask", "q_mean")})
        assert summ["cc_mask"] is not None and summ["cc_mask"] <= mine["cc_mask"] + 1e-6


def test_structures_panel_in_a_browser(tmp_path):
    """scripts/model_page_check.py --structs on browser_project: the list, show / hide, chain B of the turned copy
    superposed on the job's chain (RMSD < 0.01 A), the trace compared as placed, on the job page and in Exemplar.
    CELERIS_PLAYWRIGHT_PYTHON / CELERIS_CHROMIUM as tests/test_model_page.py; CELERIS_STRUCTS_SHOTS keeps the screenshots."""
    import subprocess
    import sys
    import time
    import urllib.request
    import test_model_page as tmp_
    py = tmp_._playwright()
    if py is None:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    chromium = os.environ.get("CELERIS_CHROMIUM", "")
    if chromium and not os.path.exists(chromium):
        pytest.skip(f"no chromium at {chromium}")
    p, j = browser_project(tmp_path)
    chain = str(ms.read(mv.model_file(j)).chain[0])
    port = tmp_._free_port()
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off",
               PYTHONPATH=tmp_.REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "dashboard.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", p.root,
                            "--workdir", str(tmp_path / "web")], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(url + "/api/project", timeout=2).read()
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("the dashboard did not start: " + open(tmp_path / "dashboard.log", encoding="utf-8").read()[-2000:])
        shots = os.environ.get("CELERIS_STRUCTS_SHOTS") or str(tmp_path / "screenshots")
        cmd = [py, os.path.join(tmp_.REPO, "scripts", "model_page_check.py"), "--url", url, "--jobs", p.job(j.id).name[:3],
               "--structs", "--structs-move", "models/turned_b.cif", "--structs-chains", f"B:{chain}", "--structs-rmsd", "0.01",
               "--sizes", *os.environ.get("CELERIS_STRUCTS_SIZES", "1920x1080 1280x720").split(), "--shots", shots]
        big = os.environ.get("CELERIS_TEST_6CVM", "")
        if big and os.path.isfile(big):                      # beta-galactosidase, 4 chains, ~32k atoms: frame times with it
            shutil.copy(big, p.abs("models/6cvm.cif"))
            cmd += ["--structs-big", "models/6cvm.cif"]
        if chromium:
            cmd += ["--chromium", chromium]
        if os.environ.get("CELERIS_STRUCTS_GL"):          # egl / vulkan: the machine's GPU (frame times on real hardware)
            cmd += ["--gl", os.environ["CELERIS_STRUCTS_GL"]]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
        print(r.stdout[-6000:])
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
        if os.environ.get("CELERIS_STRUCTS_LAYOUT"):     # scripts/dashboard_layout.py on the Structures tab and Exemplar's
            for tab in ("structs", "exemplar:structs"):
                lay = [py, os.path.join(tmp_.REPO, "scripts", "dashboard_layout.py"), "--url", url, "--jobs", p.job(j.id).name[:3],
                       "--tab", tab, "--sizes", "1280x720", "1920x1080", "--scales", "1", "--fold-h", "0", "--shots", os.path.join(shots, "layout")]
                if chromium:
                    lay += ["--executable", chromium]
                r = subprocess.run(lay, capture_output=True, text=True, timeout=1500)
                print(r.stdout[-3000:])
                assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
