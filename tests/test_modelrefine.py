# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""refine_model and the RefineModel job on small real fragments with synthetic maps (no network; CELERIS_DEVICE=cpu runs it on the CPU):
perturbed starts recover, geometry stays at the restraints' level, B stays bounded, nucleic acids and glycans keep their chemistry.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelrefine.py
"""
import json
import os

import numpy as np
import pytest
import torch

from celeris import jobinputs as ji
from celeris import jobs, mdpage, uimeta
from celeris import modelrefine as mr
from celeris import glycans
from celeris import modelval as mv
from celeris import restraints as rs

DATA = os.path.join(os.path.dirname(__file__), "data")
APIX, RES = 0.9, 3.0
SILENT = lambda *a, **k: None   # noqa: E731


def frag(name):
    return mv.read_model(os.path.join(DATA, f"frag_{name}.pdb"))


def synth(m, res=RES, pad=16.0, dev=None):
    """A model map low-passed to res, the model centred in a cubic box: (map, origin). dev: where
    it is made (default: modelval's, a GPU when one is visible - its atomic adds differ in the last bits run to run)."""
    from celeris.modelfit import lowpass
    n = int((np.ptp(m.xyz, axis=0).max() + 2 * pad) / APIX) // 2 * 2
    o = m.xyz.mean(0) - (n // 2) * APIX
    v = lowpass(mv.model_map(m, n, APIX, o, dev=dev), APIX, res)
    return v.cpu().numpy(), o


def perturbed(m, rmsd, seed=3):
    g = np.random.default_rng(seed)
    x = m.xyz.copy()
    f = np.cumsum(g.normal(size=x.shape), axis=0)
    f -= f.mean(0)
    f = f / np.sqrt((f ** 2).sum(1).mean()) * rmsd
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = x + f + g.normal(size=x.shape) * 0.05
    return y


def ca_rmsd(a, b, name="CA"):
    s = a.name.astype(str) == name
    return float(np.sqrt(((a.xyz[s] - b.xyz[s]) ** 2).sum(1).mean()))


def _go(m, v, o, **kw):
    kw = dict(dict(log=SILENT, iters=75, trial_iters=25, weight_grid=(3.0, 10.0, 30.0)), **kw)
    return mr.refine_model(m, v, APIX, RES, o, **kw)


def test_map_axis_order(tmp_path):
    """EMDB maps come in every MAPC / MAPR / MAPS order: the same map and frame must come back as (z, y, x)."""
    import mrcfile
    from celeris.importmap import _header
    v = np.random.default_rng(0).random((6, 8, 10), np.float32)         # (z, y, x)
    plain, swapped = str(tmp_path / "xyz.map"), str(tmp_path / "zyx.map")
    with mrcfile.new(plain) as m:
        m.set_data(v)
        m.voxel_size = 1.5
        m.header.nxstart, m.header.nystart, m.header.nzstart = 4, 5, 6
    with mrcfile.new(swapped) as m:
        m.set_data(v.transpose(2, 1, 0))                                # (x, y, z): columns z, rows y, sections x
        m.voxel_size = 1.5
        m.header.mapc, m.header.mapr, m.header.maps = 3, 2, 1
        m.header.nxstart, m.header.nystart, m.header.nzstart = 6, 5, 4
    a, ap, o = _header(plain)
    b, ap2, o2 = _header(swapped)
    assert np.array_equal(a, b) and ap == ap2
    assert np.allclose(o, [6.0, 7.5, 9.0]) and np.allclose(o2, o)


def test_protein_recovers_and_stays_chemical():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    start = perturbed(m, 0.8)
    r = _go(start, v, o)
    out = r["model"]
    assert len(out) == len(m)
    before, after = ca_rmsd(start, m), ca_rmsd(out, m)
    print(f"\n[protein] CA {before:.2f} -> {after:.2f} A; {r['summary']['final']}")
    assert after < 0.35 * before
    f = r["summary"]["final"]
    assert f["bond_rmsd"] <= 0.015 and f["angle_rmsd"] <= 1.6
    assert f["rama_outliers_pct"] <= 5 and f["rotamer_outliers_pct"] <= 10
    assert out.b.max() <= mr.B_MAX and out.b.min() >= mr.B_MIN
    assert not r["summary"]["self_restrained"]


def test_deposited_model_does_not_drift():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    r = _go(m, v, o, rotamers=False, adp=False)
    assert ca_rmsd(r["model"], m) < 0.2


def test_nucleic_acid_keeps_pucker_and_planes():
    m = frag("rna")
    v, o = synth(m)
    start = perturbed(m, 0.6)
    r = _go(start, v, o)
    T, out = r["topology"], r["model"]
    print(f"\n[rna] P {ca_rmsd(start, m, 'P'):.2f} -> {ca_rmsd(out, m, 'P'):.2f} A; {r['summary']['final']}")
    assert ca_rmsd(out, m, "P") < ca_rmsd(start, m, "P")
    f = r["summary"]["final"]
    assert f["bond_rmsd"] <= 0.02 and f["angle_rmsd"] <= 2.0
    tt = rs.Tensors(T, torch.device("cpu"))
    x = torch.as_tensor(np.asarray(out.xyz, np.float32))
    for g in tt.planes.values():
        p = x[g[0]]
        c = p - p.mean(1, keepdim=True)
        rms = torch.linalg.eigvalsh(c.transpose(1, 2) @ c)[:, 0] / g[0].shape[1]
        assert float(rms.sqrt().max()) < 0.25


def test_glycan_keeps_ring_and_links():
    m = frag("glycan")
    v, o = synth(m)
    start = perturbed(m, 0.4)
    r = _go(start, v, o)
    out = r["model"]
    assert r["summary"]["links"].get("NAG-ASN") == 1
    i, j = np.flatnonzero(out.name.astype(str) == "C1"), np.flatnonzero(out.name.astype(str) == "ND2")
    d = np.linalg.norm(out.xyz[i][:, None] - out.xyz[j][None], axis=2).min()
    print(f"\n[glycan] C1-ND2 {d:.3f} A; {r['summary']['final']}")
    assert abs(d - glycans.LINK_BOND["N"][0]) < 0.08
    f = r["summary"]["final"]
    assert f["bond_rmsd"] <= 0.02


def test_b_bound_on_disordered_end():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    # the map leaves out the last residues: no density, B must stop at the bound
    r_ = mv.subset(m, np.arange(len(m)))
    k = np.isin(m.resseq.astype(str), m.resseq.astype(str)[-30:])
    v, o = synth(mv.subset(m, ~k))
    r = _go(r_, v, o, rotamers=False, weight_grid=(3.0,), levels=[RES])
    assert r["model"].b.max() <= mr.B_MAX + 1e-3


def test_registered():
    sp = jobs.registry()["RefineModel"]
    assert sp.holds == ("model",) and "model" in ji.type_holds("RefineModel")
    assert "RefineModel" in mdpage.GUIDE_FOR and "RefineModel" in uimeta.TYPES
    assert "RefineModel" in mv.MODEL_JOBS and "RefineModel" in mv.REPORT_JOBS


def test_job_end_to_end(tmp_path):
    from celeris.project import Project
    from celeris import abinitio as ab
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    # the map's frame: origin 0, model shifted to it
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    mv.write_cif(p.abs("start.cif"), perturbed(y, 0.5))
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False))
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    assert s["bond_rmsd"] <= 0.015 and j.find("fitted.cif") and j.find("report.json") and j.find("model_trace.json")
    assert mv.model_file(j) and mv.read_model(j.find("fitted.pdb")).b.max() <= mr.B_MAX
    # a refined model is an input of the validation and of the next refinement
    j2 = jobs.new_job(p, "ModelValidate", {"map": rj.id, "model_job": j.id}, dict())
    assert j2.params["model_job"] == j.id
    rep = json.load(open(j.find("report.json"), encoding="utf-8"))
    assert rep["summary"]["atoms"] == len(m)
    if torch.cuda.is_available() and os.environ.get("CELERIS_DEVICE") != "cpu":
        print("job ran on the GPU")


def test_a_level_that_could_not_move_the_atoms_warns_in_the_summary(tmp_path, monkeypatch):
    """A blur level whose optimisation could not move the atoms (stalled(): every step failed, the checkpoint restored)
    is a summary warning and summary stalled_levels, not only a log line; the job's coordinates are those of the same
    run without it, bit for bit (the warning is reporting only)."""
    from celeris.project import Project
    from celeris import abinitio as ab
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m, dev="cpu")
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    mv.write_cif(p.abs("start.cif"), perturbed(y, 0.5))
    kw = dict(model="start.cif", rotamers=False, adp=False, validate=False)
    j0 = jobs.new_job(p, "RefineModel", {"map": rj.id}, kw)
    s0 = jobs.registry()["RefineModel"].run(p, j0, log=SILENT)
    assert "stalled_levels" not in s0 and not any("could not be moved" in w for w in s0["warnings"])
    monkeypatch.setattr(mr, "stalled", lambda opt: True)
    j1 = jobs.new_job(p, "RefineModel", {"map": rj.id}, kw)
    s1 = jobs.registry()["RefineModel"].run(p, j1, log=SILENT)
    levels = [round(x, 2) for x in (2 * RES, 1.4 * RES, RES)]
    assert [round(x, 2) for x in s1["stalled_levels"]] == levels
    said = [w for w in s1["warnings"] if "could not be moved" in w]
    assert said == ["at 6.00, 4.20 and 3.00 A the atoms could not be moved (every optimisation step failed), so the model "
                    "was not refined at these levels: run the job again"]
    assert jobs.registry()["RefineModel"].key(s1).endswith("⚠")
    stored = p.summary_of(j1.id)
    assert stored.get("stalled_levels") == s1["stalled_levels"] and said[0] in stored["warnings"]
    a, b = mv.read_model(j0.find("fitted.cif")), mv.read_model(j1.find("fitted.cif"))
    assert np.array_equal(a.xyz, b.xyz) and np.array_equal(a.b, b.b)
    assert mr.stall_warning([dict(res=6.0), dict(res=3.0, stalled=True)]).startswith("at 3.00 A the atoms could not be moved")


@pytest.mark.parametrize("bad", [dict(use_half=3)])
def test_refuses_bad_settings(tmp_path, bad):
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError):
        jobs.new_job(p, "RefineModel", {}, dict(model="x.pdb", map_path="x.mrc", **bad))


def _map_job(p, v):
    from celeris import abinitio as ab
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    return rj


def _refined_job(tmp_path, rmsd, **kw):
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), perturbed(y, rmsd))
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, **kw))
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    return p, j, s


def test_job_writes_input_report_and_unchanged_model_scores_the_same(tmp_path):
    """A RefineModel job scores its input model as it scores the refined one (report_input.json, residues_input.csv,
    compare_input.json, summary input / improvement); the same model on both sides reads the same numbers."""
    p, j, s = _refined_job(tmp_path, 0.5)
    for n in mr.INPUT_FILES:
        assert j.find(n), n
    assert mr.input_state(p, j)["state"] == "done"
    rin, rout = json.load(open(j.find("report_input.json"), encoding="utf-8")), json.load(open(j.find("report.json"), encoding="utf-8"))
    assert rin["residues"]["key"] == rout["residues"]["key"]
    assert rin["summary"]["contour"] == rout["summary"]["contour"]               # the same contour, map, resolution
    assert rin["summary"]["resolution_a"] == rout["summary"]["resolution_a"]
    assert s["input"]["q_mean"] == rin["summary"]["q_mean"] and s["input"]["bond_rmsd"] > 0
    assert s["improvement"].startswith("Q ") and "→" in s["improvement"]
    assert jobs.registry()["RefineModel"].key(s).startswith(s["improvement"])
    cmp = json.load(open(j.find("compare_input.json"), encoding="utf-8"))
    rows = {r["key"]: r for r in cmp["summary"]}
    assert rows["q_mean"]["b"] > rows["q_mean"]["a"]                 # a perturbed start: the refinement helped
    assert rows["clash_score"]["dir"] == -1 and rows["cc_mask"]["dir"] == 1
    assert len(cmp["residues"]["geom"]) == cmp["matched"] == len(rin["residues"]["key"])
    # the same model on both sides (an unchanged model): identical numbers, no per-residue change
    st = mr.settings_of(j, mr.RefineModelSettings)
    X = mr._setup(p, j, st, log=SILENT)
    same = mv.report(X["vol"], mr.input_model(X["model"]), X["apix"], X["tg"]["origin"], X["h1"], X["h2"], X["res"], 1, 3.0,
                     True, X["tg"]["localres"], rin["summary"]["contour"], True, log=SILENT)
    same["summary"].update(mr._restraint_numbers(s["start_geometry"]))
    same = mv._jsonable(mv.report_payload(p, same, X["path"], X["src"], X["apix"]))
    out = tmp_path / "same"
    out.mkdir()
    got = mr.write_input_report(p, X, st, same, s["start_geometry"], s["start_geometry"], lambda n: str(out / n), log=SILENT)
    for r in got["compare"]["summary"]:
        assert r["a"] == r["b"], r
    assert all(d == 0 for d in got["compare"]["residues"]["dq"] if d is not None)
    assert not any(got["compare"]["residues"]["geom"]) and got["compare"]["geom_worse"] == 0
    assert json.load(open(out / "report_input.json", encoding="utf-8"))["summary"]["q_mean"] == rin["summary"]["q_mean"]


@pytest.mark.parametrize("part", ["report", "trace", "input_report"])
def test_failing_report_leaves_the_refinement_finished(tmp_path, monkeypatch, part):
    """A validation report that fails after the refinement (out of memory on a fine map) does not fail the job: it
    ends finished with its model, one warning names the report that failed, and the summary records it."""
    from celeris import gpu

    def boom(*a, **k):
        raise gpu.OutOfMemoryError("out of memory")
    mod, fn = dict(report=(mv, "report"), trace=(mv, "write_trace"), input_report=(mr, "write_input_report"))[part]
    monkeypatch.setattr(mod, fn, boom)
    p, j, s = _refined_job(tmp_path, 0.5)
    j = p.job(j.id)
    assert j.status == "finished" and j.find("fitted.cif") and j.find("fitted.pdb")
    assert s["bond_rmsd"] <= 0.015 and len(mv.read_model(j.find("fitted.pdb"))) > 0
    assert [f["part"] for f in s["validation_failed"]] == [part]
    assert s["validation_failed"][0]["error"].startswith("OutOfMemoryError")
    said = [w for w in s["warnings"] if "could not be made" in w]
    assert len(said) == 1 and "OutOfMemoryError" in said[0]
    assert bool(j.find("report.json")) == (part != "report") and bool(j.find("model_trace.json")) == (part == "input_report")
    assert bool(j.find("report_input.json")) == ("input" in s) == (part == "trace")
    assert ("cc_mask" in s) == (part != "report") and "rotamer_outliers_pct" in s


def test_input_report_on_request_for_an_older_job(tmp_path):
    """An older RefineModel job (no input report): input_report computes it into data/NNN/model_input/ and gives the
    summary its line; input_state says done from then on."""
    p, j, _ = _refined_job(tmp_path, 0.4, adp=False)
    for n in mr.INPUT_FILES:                     # as an older job: without them
        os.remove(j.find(n))
    summ = p.summary_of(j)
    summ.pop("input")
    summ.pop("improvement")
    p.write_summary(j, summ)
    assert mr.input_state(p, j)["state"] == "none"
    got = mr.input_report(p, j, log=SILENT)
    st = mr.input_state(p, j)
    assert st["state"] == "done" and st["source"] == "request" and all("model_input" in f for f in st["files"].values())
    assert p.summary_of(j)["improvement"] == got["improvement"] != ""


def test_extra_restraints_reach_the_refinement():
    """refine_model(extra=) puts distance restraints (Energy.extra) into the refinement, given as a function of the
    topology it builds: two C-alphas pulled 1.5 A apart end farther apart than without it."""
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    ca = np.flatnonzero(m.name.astype(str) == "CA")
    i, j = int(ca[1]), int(ca[4])
    d = float(np.linalg.norm(m.xyz[i] - m.xyz[j]))
    seen = {}

    def extra(T, x0, dev):
        seen["n"] = T.n
        t = lambda q, dt=torch.float32: torch.tensor(q, dtype=dt)   # noqa: E731
        return t([i], torch.long), t([j], torch.long), t([d + 1.5]), t([0.1]), t([5.0]), t([0.0])

    kw = dict(rotamers=False, adp=False, map_weight=1.0, iters=40, trial_iters=10)
    a = _go(m, v, o, **kw)["model"]
    b = _go(m, v, o, extra=extra, **kw)["model"]
    da, db = (float(np.linalg.norm(q.xyz[i] - q.xyz[j])) for q in (a, b))
    assert seen["n"] == len(m) and db > da + 0.5


def test_job_reads_a_predicted_models_plddt_as_b(tmp_path):
    """A predicted model's B column is pLDDT: RefineModel reads it as B by modelval.plddt_as_b (pLDDT 90 -> ~12 A^2)
    and says so in its summary."""
    from celeris.project import Project
    from celeris import abinitio as ab
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    y.b = np.full(len(y), 90.0, np.float32)
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    mv.write_pdb(p.abs("pred.pdb"), y)
    with open(p.abs("pred.pdb"), encoding="utf-8") as f:
        text = f.read()
    with open(p.abs("pred.pdb"), "w", encoding="utf-8") as f:
        f.write("REMARK   1 ALPHAFOLD PREDICTION\n" + text)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="pred.pdb", rotamers=False, adp=False, validate=False))
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    assert s["predicted_b"]["plddt_mean"] == 90.0 and 5 < s["predicted_b"]["b_mean"] < 20
    assert mv.read_model(j.find("fitted.pdb")).b.max() < 20


def test_plddt_as_b_through_a_fit_job(tmp_path):
    """A predicted model fitted first (FitModel writes fitted.cif: no ModelCIF metric, no header) and refined from that
    job: the pLDDT column is still recognised, from the file the fit read, while its B came through unchanged; a model
    whose B changed on the way (a refinement of B) is left as it is."""
    from celeris.project import Project
    from celeris import abinitio as ab
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    y.b = np.full(len(y), 90.0, np.float32)
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    mv.write_pdb(p.abs("pred.pdb"), y)
    with open(p.abs("pred.pdb"), encoding="utf-8") as f:
        text = f.read()
    with open(p.abs("pred.pdb"), "w", encoding="utf-8") as f:
        f.write("REMARK   1 ALPHAFOLD PREDICTION\n" + text)
    fj = p.new_job("FitModel", dict(model="pred.pdb", map=rj.id), [rj], "fit")
    mv.write_cif(fj.out("fitted.cif"), y, name=fj.name)
    p.set_status(fj, "finished", dict(cc=0.9))
    assert mv.predicted_model(fj.find("fitted.cif"), mv.read_model(fj.find("fitted.cif"))) is None   # (the file alone)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id, "model_job": fj.id}, dict(rotamers=False, adp=False, validate=False))
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    assert s["predicted_b"]["plddt_mean"] == 90.0 and 5 < s["predicted_b"]["b_mean"] < 20, s.get("predicted_b")
    assert mv.read_model(j.find("fitted.pdb")).b.max() < 20
    z = mv.subset(y, np.arange(len(y)))                  # B changed on the way: not pLDDT any more
    z.b = np.full(len(z), 45.0, np.float32)
    assert mv.predicted_upstream(p, fj, z) is None and mv.predicted_upstream(p, fj, y) is not None


def test_mirrored_fit_two_refinements_down(tmp_path):
    """A fit that placed the model in the mirrored map, a RefineModel of it, and a RefineModel of that one (the editor's
    Save on a refined job makes such a job): the second keeps the mirrored frame too (if only a model job that was itself the
    fit counted, the second would refine and score the model in the map as it is: the wrong hand)."""
    from celeris.project import Project
    from celeris import abinitio as ab
    from celeris.voltools import flip_hand
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o                                    # (the map file's origin is 0: the model in its frame)
    vm = np.ascontiguousarray(np.asarray(flip_hand(torch.as_tensor(v))))   # the map job holds the other hand
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(vm), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    fj = p.new_job("FitModel", dict(model="x.pdb", map=rj.id), [rj], "fit")
    mv.write_cif(fj.out("fitted.cif"), y, name=fj.name)
    ab._save_mrc(fj.out("map_fitted_into.mrc"), torch.as_tensor(v), APIX)
    p.set_status(fj, "finished", dict(cc=0.9, hand_flipped=True))
    kw = dict(rotamers=False, adp=False, validate=True, q_scores=False)
    j1 = jobs.new_job(p, "RefineModel", {"map": rj.id, "model_job": fj.id}, kw)
    s1 = jobs.registry()["RefineModel"].run(p, j1, log=SILENT)
    j2 = jobs.new_job(p, "RefineModel", {"map": rj.id, "model_job": j1.id}, kw)
    s2 = jobs.registry()["RefineModel"].run(p, j2, log=SILENT)
    assert s1["cc_mask"] > 0.8, s1["cc_mask"]
    assert s2["cc_mask"] > 0.8, s2["cc_mask"]
    assert any("mirrored" in w for w in s2.get("warnings", []))
    assert mv.mirrored_fit(p, j2).id == fj.id and mv.mirrored_fit(p, rj) is None


def test_plddt_on_a_0_1_scale(tmp_path):
    """pLDDT written as 0 - 1 (ESMFold, some ModelCIF files): read as 0 - 100 before the rule, so pLDDT 0.9 gives
    B 12 A^2 as 90 does (not 0.9 read as pLDDT 0.9 -> B 300, the cap)."""
    m = frag("protein")
    y = mv.subset(m, np.arange(len(m)))
    path = str(tmp_path / "pred.pdb")
    for b in (0.9, 90.0):
        y.b = np.full(len(y), b, np.float32)
        mv.write_pdb(path, y)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        with open(path, "w", encoding="utf-8") as f:
            f.write("REMARK   1 ALPHAFOLD PREDICTION\n" + text)
        out, info = mv.plddt_as_b(path, mv.read_model(path))
        assert info["plddt_mean"] == 90.0 and 10 < info["b_mean"] < 14 and out.b.max() < 14, (b, info)
        assert (b == 0.9) == bool(info.get("scaled"))
    y.b = np.zeros(len(y), np.float32)                   # every B 0: not a 0 - 1 pLDDT column to scale
    mv.write_pdb(path, y)
    out, info = mv.plddt_as_b(path, mv.read_model(path))
    assert info is None or not info.get("scaled")
