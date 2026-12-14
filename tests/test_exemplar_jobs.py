# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Jobs started from Exemplar on the edited model (celeris/exemplarjobs.py, worker ops launch_job ... job_take): a
launch writes the edited model and queues an ordinary job on it with the edit job's map (inputs and settings as the
kind needs), registers the file, enters model.job_launched in the audit trail and keeps the link; the finished jobs'
results come back in the editor's frame - Find unexplained density's blobs (a side chain left out of the model is the
strongest blob, at its place) and z map, Validate's numbers and residues, Refine's model as a ghost - and a refined
model's residues are taken as one undoable edit, residues edited since the launch left out unless asked for.

    CELERIS_DEVICE=cpu pytest -q tests/test_exemplar_jobs.py
"""
import json
import os

import numpy as np
import pytest
import torch

from celeris import audit, exemplarjobs as xj
from celeris import modelval as mv
from celeris import modelzone as mz

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """An Exemplar session of a fragment whose map holds one side chain the model lacks (residue `gone`)."""
    from celeris import exemplar
    from celeris.maputil import write_mrc
    from celeris import modelgeom as mg
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    d = tmp_path_factory.mktemp("exjobs")
    write_mrc(str(d / "map.mrc"), v, APIX)
    rr = mg.residues(m)
    big = [i for i, n in enumerate(rr["name"]) if n in ("TRP", "TYR", "PHE", "ARG", "LYS")]
    gone = big[len(big) // 2]
    sc = np.flatnonzero((rr["atom_res"] == gone) & ~np.isin(np.char.strip(m.name.astype(str)), ("N", "CA", "C", "O", "CB")))
    keep = np.ones(len(m), bool)
    keep[sc] = False
    y = mv.subset(m, keep)
    y.xyz = y.xyz - o
    mv.write_cif(str(d / "frag.cif"), y)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        s = exemplar.start(str(d / "map.mrc"), str(d / "frag.cif"), resolution=RES, place="none", log=SILENT)
    finally:
        os.chdir(cwd)
    from celeris.project import Project
    p = Project(s["root"])
    j = p.job(s["jobs"]["edit"])
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    centre = (np.asarray(m.xyz, float)[sc].mean(0))
    return dict(p=p, j=j, eng=eng, gone=gone, centre=centre, origin=o)


def _run(p, name):
    from celeris.scheduler import run_job
    nj = p.job(name)
    run_job(p, nj.id, log=lambda *a: None)
    nj = p.job(name)
    assert nj.status == "finished", open(nj.find("run.log") or os.devnull, encoding="utf-8").read()[-3000:] if nj.find("run.log") else nj.status
    return nj


def test_launch_queues_the_job_on_the_edited_model(session):
    p, j, eng = session["p"], session["j"], session["eng"]
    r = eng.nres // 3
    eng.refine([r], None, 6.0)
    mz._handle(p, j, eng, "accept", {})
    n_audit = len(audit.entries(p, action="model.job_launched"))
    out = mz._handle(p, j, eng, "launch_job", dict(kind="validate"))["launched"]
    nj = p.job(out["job"])
    assert nj.type == "ModelValidate" and nj.status == "queued" and out["edits"] == 1 and out["state"] == "open"
    path = os.path.join(p.root, out["model"])
    m = mv.read_model(path)
    assert np.allclose(np.asarray(m.xyz, float), eng.x, atol=2e-3)         # the model as edited (the accepted edit in it)
    assert nj.params["map"] == j.params["map"] and nj.params["compare"] == j.id
    assert nj.params["model"] == out["model"] and nj.params["resolution_a"] == pytest.approx(eng.res)
    e = audit.entries(p, action="model.job_launched")
    assert len(e) == n_audit + 1 and e[-1]["details"]["kind"] == "validate" and e[-1]["details"]["edits"] == 1
    from celeris import integrity
    rows = integrity.files(p, nj, role="input")
    assert any(str(r.get("path", "")).endswith(os.path.basename(path)) for r in rows), rows
    L = mz._handle(p, j, eng, "launched_jobs", {})
    assert L["jobs"][-1]["job"] == nj.name and set(L["kinds"]) == set(xj.KINDS)
    with pytest.raises(ValueError):                                      # a setting the editor does not pass
        mz._handle(p, j, eng, "launch_job", dict(kind="refine", settings=dict(truncate="cb")))
    with pytest.raises(ValueError):
        mz._handle(p, j, eng, "launch_job", dict(kind="nope"))
    with pytest.raises(ValueError):                                      # the result before the job has run
        mz._handle(p, j, eng, "job_result", dict(launched=nj.name))
    # the job run: its numbers and the residues with problems, each with the editor's index
    _run(p, nj.name)
    res = mz._handle(p, j, eng, "job_result", dict(launched=nj.name))["result"]
    assert res["kind"] == "validate" and res["numbers"]["cc_mask"] is not None and "clash_score" in res["numbers"]
    assert "heavy_contacts" not in res["numbers"]          # (the full report: clash_score is MolProbity's clashscore)
    assert all(-1 <= x["residue"] < eng.nres and x["problems"] for x in res["residues"])
    assert mz._handle(p, j, eng, "job_state", dict(launched=nj.name, state="dismissed"))["entry"]["state"] == "dismissed"
    assert xj.read_links(j)[-1]["state"] == "dismissed"


def test_unexplained_density_blobs_in_the_editor(session):
    p, j, eng = session["p"], session["j"], session["eng"]
    out = mz._handle(p, j, eng, "launch_job", dict(kind="unexplained"))["launched"]
    nj = p.job(out["job"])
    assert nj.type == "UnexplainedDensity" and nj.params["map"] == j.params["map"] and nj.params["model"] == out["model"]
    _run(p, nj.name)
    res = mz._handle(p, j, eng, "job_result", dict(launched=nj.name))["result"]
    assert res["blobs"] and res["z_map"] and os.path.exists(os.path.join(p.root, res["z_map"]))
    b = res["blobs"][0]                                                  # the side chain left out: the first blob, at its place
    at = np.asarray(b["site_vox"], float) * eng.apix + np.asarray(eng.origin, float)
    want = session["centre"] - session["origin"]
    assert np.linalg.norm(at - want) < 3.0, (at, want)
    assert set(mz.DIFF_KEYS) <= set(b) and res["from_job"] == nj.name


def test_refined_model_as_ghost_and_taken(session):
    p, j, eng = session["p"], session["j"], session["eng"]
    out = mz._handle(p, j, eng, "launch_job", dict(kind="refine", settings=dict(rotamers=False, peptide_flips=False)))["launched"]
    nj = p.job(out["job"])
    assert nj.type == "RefineModel" and nj.params["model_job"] == j.id and nj.params["build_side_chains"] is False
    assert nj.params["morph"] == "off" and nj.params["rotamers"] is False
    _run(p, nj.name)
    rm = mv.read_model(mv.model_file(nj))
    # an edit after the launch: that residue is "edited since", left out of Take all
    r_ed = eng.nres // 2
    eng.refine([r_ed], None, 6.0)
    mz._handle(p, j, eng, "accept", {})
    g = mz._handle(p, j, eng, "job_ghost", dict(launched=nj.name, moved_a=0.0))["ghost"]
    assert len(g["xyz"]) == eng.T.n and r_ed in g["edited_since"]
    x_before = eng.x.copy()
    n_hist = len(eng.history)
    t = mz._handle(p, j, eng, "job_take", dict(launched=nj.name, all=True))
    assert r_ed in t["skipped_edited"] and len(eng.history) == n_hist + 1 and "take all" in t["what"]
    a_ed = np.flatnonzero(eng.T.atom_res == r_ed)
    assert np.allclose(eng.x[a_ed], x_before[a_ed])                      # the residue edited since kept as it is
    k = mz.atom_keys(rm).tolist()
    kv = {x: i for i, x in enumerate(k)}
    other = np.flatnonzero(eng.T.atom_res == 1)
    ke = mz.atom_keys(eng.model)
    assert np.allclose(eng.x[other], np.asarray(rm.xyz, float)[[kv[x] for x in ke[other]]], atol=2e-3)
    mz._handle(p, j, eng, "undo", {})
    assert np.allclose(eng.x, x_before)
    # chosen one by one: taken even though edited since
    t2 = mz._handle(p, j, eng, "job_take", dict(launched=nj.name, residues=[r_ed], include_edited=True))
    assert t2["entry"] and np.allclose(eng.x[a_ed], np.asarray(rm.xyz, float)[[kv[x] for x in ke[a_ed]]], atol=2e-3)
    # a residue taken from the job is not "edited since": Take all after it takes the rest, and it is not skipped
    g2 = mz._handle(p, j, eng, "job_ghost", dict(launched=nj.name, moved_a=0.0))["ghost"]
    assert r_ed not in g2["edited_since"]
    t3 = mz._handle(p, j, eng, "job_take", dict(launched=nj.name, all=True))
    assert r_ed not in t3["skipped_edited"]
    mz._handle(p, j, eng, "undo", {})
    res = mz._handle(p, j, eng, "job_result", dict(launched=nj.name))["result"]
    assert {x["key"] for x in res["numbers"]} >= {"q_mean", "cc_mask"}


def test_mirrored_fit_refused_for_map_file_jobs(session, monkeypatch):
    p, j, eng = session["p"], session["j"], session["eng"]
    monkeypatch.setattr(mv, "mirrored_fit", lambda prj, job: job)
    with pytest.raises(ValueError, match="mirrored"):       # (mirrored_fit_of finds it through mirrored_fit)
        mz._handle(p, j, eng, "launch_job", dict(kind="unexplained"))
    with pytest.raises(ValueError, match="mirrored"):
        mz._handle(p, j, eng, "launch_job", dict(kind="validate"))


def test_mirrored_frame_followed_through_a_launched_refinement(session, monkeypatch):
    """A RefineModel naming a model file and a model_job (a refinement launched from here) is in its model_job's frame:
    mirrored_fit stops at the file, mirrored_fit_of follows model_job as RefineModel's _setup does; a refinement launched
    from such a job names the fit as model_job so the new job mirrors too. A refused launch writes no file."""
    p, j, eng = session["p"], session["j"], session["eng"]

    class J:
        def __init__(self, id_, type_, params):
            self.id, self.type, self.params, self.name = id_, type_, params, f"{id_:03d}_x"
    fit, child = J(90, "FitModel", {}), J(91, "RefineModel", dict(model="m.cif", model_job=90, map=j.params["map"]))
    monkeypatch.setattr(mv, "mirrored_fit", lambda prj, job: job if job is fit else None)
    real = p.job
    monkeypatch.setattr(p, "job", lambda ref: fit if ref == 90 else child if ref == 91 else real(ref))
    assert xj.mirrored_fit_of(p, child) is fit and xj.mirrored_fit_of(p, j) is None
    from celeris import modelrefine as mr
    edit_settings = xj._edit_settings
    monkeypatch.setattr(xj, "_edit_settings", lambda job: mr.RefineModelSettings() if job is child else edit_settings(job))
    typ, ins, _ = xj.plan(p, child, eng, "refine", "x.cif")
    assert typ == "RefineModel" and ins["model_job"] == 90
    d = os.path.join(mz.edit_dir(j), "launched")
    before = sorted(os.listdir(d)) if os.path.isdir(d) else []
    monkeypatch.setattr(xj, "mirrored_fit_of", lambda prj, job: fit)
    with pytest.raises(ValueError, match="mirrored"):
        xj.launch(p, j, eng, "unexplained")
    assert (sorted(os.listdir(d)) if os.path.isdir(d) else []) == before


def test_launch_refused_while_an_edit_is_open(session):
    p, j, eng = session["p"], session["j"], session["eng"]
    z = eng.select([2], None, 6.0)
    s = eng.sub(z)
    eng.propose(z, s, eng.x[s.L].copy(), eng.x[s.L].copy() + 0.1, "open")
    try:
        with pytest.raises(ValueError, match="open edit"):
            mz._handle(p, j, eng, "launch_job", dict(kind="validate"))
    finally:
        eng.reject()


def test_job_ops_in_the_page_and_its_reads():
    src = open(os.path.join(os.path.dirname(mz.__file__), "web", "exjobs.js"), encoding="utf-8").read()
    for op in ("launch_job", "launched_jobs", "job_result", "job_ghost", "job_take", "job_state"):
        assert f"'{op}'" in src, op
    assert {"launched_jobs", "job_result", "job_ghost"} <= mz.CONCURRENT_READS
    assert "model.job_launched" in audit.ACTIONS
    with open(os.path.join(os.path.dirname(mz.__file__), "modelzone_api.py"), encoding="utf-8") as f:
        assert '"launch_job"' in f.read()


def test_jobs_tab_in_a_browser(tmp_path):
    """The Jobs tab in a real browser (scripts/modeledit_check.py --only jobs) on an Exemplar session of a fragment:
    Validate, Find unexplained density and Refine the whole model started from the tab run in the session's queue while
    the editor stays usable; their results open in the tab (numbers and residues, the blobs and the difference layer,
    the refined model as a ghost; Take all one edit, Ctrl+Z takes it back). Needs python playwright with chromium
    (CELERIS_PLAYWRIGHT_PYTHON, CELERIS_CHROMIUM as test_model_page)."""
    import subprocess
    import sys
    import time
    import urllib.request
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from test_model_page import _free_port, _playwright
    py = _playwright()
    if py is None:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    chromium = os.environ.get("CELERIS_CHROMIUM", "")
    if chromium and not os.path.exists(chromium):
        pytest.skip(f"no chromium at {chromium}")
    from celeris.maputil import write_mrc
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    write_mrc(str(tmp_path / "map.mrc"), v, APIX)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    mv.write_cif(str(tmp_path / "frag.cif"), y)
    port = _free_port()
    repo = os.path.dirname(here)
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off", CELERIS_ACCEPT_LICENSE="1",
               CELERIS_CONFIG_DIR=str(tmp_path / "config"), PYTHONPATH=repo + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "exemplar.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.exemplar", str(tmp_path / "map.mrc"), str(tmp_path / "frag.cif"), "-r", "3",
                            "--port", str(port), "--no-browser", "--dir", str(tmp_path / "sessions")],
                           cwd=str(tmp_path), env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/api/project", timeout=2).read()
                break
            except OSError:
                if srv.poll() is not None:
                    break
                time.sleep(0.5)
        else:
            pytest.fail("Exemplar did not start: " + open(tmp_path / "exemplar.log", encoding="utf-8").read()[-2000:])
        cmd = [py, os.path.join(repo, "scripts", "modeledit_check.py"), "--url", url, "--job", "002", "--browsers", "chromium", "--only", "jobs"]
        if chromium:
            cmd += ["--chromium", chromium]
        if os.environ.get("CELERIS_CHECK_SHOTS"):
            cmd += ["--shots", os.environ["CELERIS_CHECK_SHOTS"]]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500, env=env)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:] + open(tmp_path / "exemplar.log", encoding="utf-8").read()[-3000:]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
