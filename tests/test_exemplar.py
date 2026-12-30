# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exemplar's backend on a small real fragment in its synthetic map, on the CPU: the live numbers have one source
(modelstats: a proposal's predicted model after Accept equals the model measured after Accept; a zone's numbers before
equal the problems list's), the model-map trial leaves nothing behind, the fix queue moves residues between to fix /
fixed / made worse and logs it, the sequence viewer aligns a chain with a gap and a point mutation against a FASTA, and
the standalone session goes files in -> session folder -> edits -> export.

    CELERIS_DEVICE=cpu pytest -q tests/test_exemplar.py
"""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

from celeris import fixqueue as fq
from celeris import modelstats as ms
from celeris import modelval as mv
from celeris import modelzone as mz
from celeris import seqview

from test_modelrefine import APIX, RES, SILENT, frag, perturbed, synth

torch.set_num_threads(2)


def test_export_scores_each_revision_with_the_same_edit_count_and_mtime(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from celeris import exemplar
    from celeris.project import Project

    project = Project(str(tmp_path / "project"))
    job = project.new_job("RefineModel", {})
    folder = mz.edit_dir(job)
    os.makedirs(folder, exist_ok=True)
    state = os.path.join(folder, "state.json")
    model = frag("protein")
    eng = SimpleNamespace(edit_count=lambda: 1, written_model=lambda: model, edit_path=folder)

    def save_report(project, *args):
        report = project.new_job("ModelValidate", {})
        project.set_status(report, "finished", {})
        return report

    monkeypatch.setattr(mz, "save_as_job", save_report)
    session = {"exports": {}}
    for index, revision in enumerate(("first", "second")):
        eng.files_revision = revision
        if index:
            model = perturbed(model, 0.2)
        with open(state, "w", encoding="utf-8") as fh:
            json.dump({"files_revision": revision}, fh)
        os.utime(state, (1000, 1000))
        taken = exemplar._export_snapshot(project, job, str(tmp_path / "out"), session, eng)
        assert taken["report"] not in session["exports"].values()
        session["exports"][taken["export_key"]] = taken["report"]


def test_export_scores_again_after_a_ligand_dictionary_changes(tmp_path, monkeypatch):
    """A restraint dictionary replaced without moving atoms keeps the files' revision; the finished report scored with
    the previous dictionary is not reused."""
    from types import SimpleNamespace
    from celeris import exemplar
    from celeris import restraints as rs
    from celeris.project import Project

    project = Project(str(tmp_path / "project"))
    job = project.new_job("RefineModel", {})
    os.makedirs(mz.edit_dir(job), exist_ok=True)
    model = frag("protein")
    eng = SimpleNamespace(edit_count=lambda: 1, written_model=lambda: model, files_revision="same")

    def save_report(project, *args):
        report = project.new_job("ModelValidate", {})
        project.set_status(report, "finished", {})
        return report

    monkeypatch.setattr(mz, "save_as_job", save_report)
    session = {"exports": {}}
    for dictionary in ("first", "second"):
        monkeypatch.setattr(rs, "user_key", lambda d=dictionary: d)
        taken = exemplar._export_snapshot(project, job, str(tmp_path / "out"), session, eng)
        assert "export_key" in taken and taken["report"] not in session["exports"].values()
        session["exports"][taken["export_key"]] = taken["report"]
    taken = exemplar._export_snapshot(project, job, str(tmp_path / "out"), session, eng)
    assert "export_key" not in taken and taken["report"] == session["exports"]["1:revision:same:dictionaries:second"]


@pytest.fixture(scope="module")
def case():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    return m, v, o


def engine(case, rmsd=0.6):
    m, v, o = case
    start = perturbed(m, rmsd) if rmsd else m
    return mz.ZoneEngine(start, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


def _close(a: dict, b: dict, keys=ms.KEYS, tol=1e-3):
    for k in keys:
        if a.get(k) is None or b.get(k) is None:
            assert a.get(k) is None and b.get(k) is None, k
        else:
            assert abs(a[k] - b[k]) <= tol, (k, a[k], b[k])


def test_effect_predicts_the_model_after_accept(case):
    """A proposal's effect (before Accept): the zone's before = its numbers at the accepted coordinates, the model after
    = the live numbers measured after Accept (same rules, one source); the trial puts the model map back exactly."""
    eng = engine(case)
    L0 = ms.live(eng)
    cc0 = eng.cc.cc()
    MM0 = eng.cc.MM.clone()
    assert ms.effect(eng) == dict(open=False)
    r = fq.queue(eng)["to_fix"][0]["r"]
    out = eng.refine([r], None, 10.0, rotamers=True)
    E = mz._effect(eng)
    assert E["open"] and E["kind"] == "proposal" and set(E["residues"]) == set(out["residues"])
    assert torch.equal(eng.cc.MM, MM0) and eng.cc.cc() == cc0              # nothing left behind by the trials
    assert mz._effect(eng) is E                                            # a proposal's effect is measured once
    zb = ms.zone_numbers(eng, out["residues"], None, out["atoms"])
    for k in ("q", "cc", "rama_outliers", "rotamer_outliers", "clashes", "bond_rmsd"):
        assert E["zone"]["before"][k] == pytest.approx(zb[k], abs=1e-6), k
        assert out["before"][k] == pytest.approx(zb[k], abs=1e-6), k     # ZoneEngine.stats is zone_numbers
    _close(E["model"]["now"], L0["model"], tol=1e-6)
    assert E["zone"]["change"]["q"] > 0 and E["zone"]["change"]["bond_rmsd"] < 0
    res = mz._checked(eng, eng.accept(), "accept")
    L1 = ms.live(eng)
    _close(E["model"]["after"], L1["model"])
    _close(E["model"]["change_since_job"], L1["change"])
    fixed = {(p["r"], p["kind"]) for p in E["problems"]["fixed"]}
    gone = {(m["r"], k) for m in res["queue"]["moves"] for k in m["fixed"]}
    assert fixed and fixed <= gone | {(i["r"], x["kind"]) for i in res["problems"]["items"] for x in i["items"] if x["status"] == "fixed"}


def test_live_refinement_numbers_carry_the_effect(case):
    """A live refinement: once settled, its numbers hold the effect (zone and model), worked out in its own thread."""
    import time
    eng = engine(case)
    ms.live(eng)
    r = eng.nres // 2
    eng.live_start(z=eng.select([r], None, 8.0), weight=10.0)
    t0 = time.time()
    while time.time() - t0 < 120:
        f = eng.live_frame(0, 0)
        if f.get("numbers") is not None or f["phase"] == "failed":
            break
        time.sleep(0.2)
    assert f.get("numbers") is not None, f
    n = f["numbers"]
    assert n["effect"]["open"] and n["effect"]["kind"] == "live"
    assert n["after"]["q"] == n["effect"]["zone"]["after"]["q"] and "edge_bond_max_z" in n["after"]
    E = mz._effect(eng)                                                    # the settled refinement's own
    assert E is n["effect"]
    out = eng.accept()
    mz._checked(eng, out, "accept")
    _close(E["model"]["after"], ms.live(eng)["model"])


def test_fix_queue_transitions(case):
    """to fix -> fixed by a refinement; a bad edit -> made worse; undo -> back; the log has every move."""
    eng = engine(case)
    q0 = fq.queue(eng)
    assert q0["counts"]["to_fix"] > 0 and q0["counts"]["fixed"] == 0 and q0["counts"]["made_worse"] == 0
    e0 = q0["to_fix"][0]
    assert e0["fixes"] and e0["suggested"] == e0["fixes"][0]["op"]
    eng.refine([e0["r"]], None, 10.0, rotamers=True)
    mv1 = mz._checked(eng, eng.accept(), "accept")["queue"]["moves"]
    assert any(m["was"] == "to_fix" and m["now"] == "fixed" for m in mv1)
    q1 = fq.queue(eng)
    assert q1["counts"]["fixed"] >= 1 and all(e["since"] == 1 for e in q1["fixed"])
    # a bad edit: a well-placed residue pushed 1.2 A into its neighbours, accepted as it is
    eng2 = engine(case, rmsd=0.0)
    fq.queue(eng2)
    r = eng2.nres // 2
    z = eng2.select([r], None, 0.0)
    s = eng2.sub(z)
    xa = eng2.x[s.L].copy()
    xa[s.mov_l] += np.array([1.2, 0.0, 0.0])
    eng2.propose(z, s, eng2.x[s.L].copy(), xa, "push")
    E = mz._effect(eng2)
    assert E["problems"]["new"]
    out = mz._checked(eng2, eng2.accept(), "accept")
    assert any(m["now"] == "made_worse" for m in out["queue"]["moves"])
    worse = fq.queue(eng2)["made_worse"]
    assert worse and all(e["kinds"] for e in worse)
    assert set((p["r"], p["kind"]) for p in E["problems"]["new"]) <= {(e["r"], k) for e in worse for k in e["kinds"]}
    back = mz._checked(eng2, eng2.undo(), "undo")["queue"]["moves"]
    assert back and all(m["op"] == "undo" and m["what"] == "push" for m in back)
    assert fq.queue(eng2)["counts"]["made_worse"] == 0
    assert [m["op"] for m in eng2.queue_log] == ["accept"] * len(out["queue"]["moves"]) + ["undo"] * len(back)
    # filter by kind
    k = next(iter(q0["kinds"]))
    assert all(k in e["kinds"] for e in fq.queue(eng, kind=k)["to_fix"])


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_fixes_for_matches_the_page():
    """fixqueue.fixes_for is web/modelgeom.js fixesFor."""
    cases = [[dict(kind="rotamer", status="open", text="")], [dict(kind="rama", status="new", text="")],
             [dict(kind="cis", status="open", text="twisted peptide")], [dict(kind="cis", status="open", text="cis peptide")],
             [dict(kind="q", status="open", text=""), dict(kind="clash", status="open", text="")],
             [dict(kind="missing", status="open", text=""), dict(kind="geometry", status="new", text="")],
             [dict(kind="rotamer", status="fixed", text="")]]
    cases += [[dict(kind=k, status="open", text=t)] for k, t in (("cablam", ""), ("cageom", ""), ("cbeta", "Cβ 0.40 Å off"),
              ("cbeta", "Cβ 1.30 Å off (the Cα hand inverted?)"), ("twisted", "twisted peptide"), ("bond", "C-N 5.1 σ (+2 more)"),
              ("angle", ""), ("ramaa", ""), ("cispro", ""), ("q", ""), ("clash", ""))]
    js = os.path.join(os.path.dirname(__file__), "..", "celeris", "web", "modelgeom.js")
    code = (f"const G = require({json.dumps(os.path.abspath(js))}); const C = {json.dumps(cases)};"
            "console.log(JSON.stringify(C.map(c => G.fixesFor(c).map(f => [f.op, f.reason, f.kind]))));")
    got = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True, encoding="utf-8").stdout)
    assert got == [[[f["op"], f["reason"], f["kind"]] for f in fq.fixes_for(c)] for c in cases]


def test_sequence_view_gap_and_mutation(case):
    """A chain with three residues taken out and one renamed, against the FASTA of the full sequence: the break and
    the numbering gap, one mismatch, the unmodelled stretch, identity and coverage; Q / CC / B / problems per residue,
    secondary structure; after an edit only the residues near it are measured again."""
    from celeris import modelgeom as mg
    m, v, o = case
    rr = mg.residues(m)
    full = "".join(seqview.one_letter(n) for n in rr["name"])
    cut = [10, 11, 12]
    keep = ~np.isin(rr["atom_res"], cut)
    y = mv.subset(m, np.flatnonzero(keep))
    y.resname = y.resname.copy()
    r20 = mg.residues(y)
    k = int(np.flatnonzero(r20["name"] != "ALA")[20])
    old = str(r20["name"][k])
    y.resname[r20["start"][k]:r20["end"][k]] = "ALA" if old != "ALA" else "GLY"
    refs = seqview.references(None, f">target\n{full}\n")
    V = seqview.view(y, refs=refs)
    (c,) = V["chains"]
    assert c["reference"] == "target" and c["length"] == len(full) - 3
    assert c["breaks"] == 1 and sum(x["gap_before"] for x in c["residues"]) == 3
    assert len(c["mismatches"]) == 1 and c["mismatches"][0]["r"] == k and c["mismatches"][0]["ref"] == seqview.one_letter(old)
    (g,) = c["unmodelled"]
    assert g["length"] == 3 and g["where"] == "internal" and g["start"] == 11 and g["sequence"] == full[10:13]
    assert c["coverage"] == pytest.approx((len(full) - 3) / len(full), abs=1e-3)
    assert c["identity"] == pytest.approx(1 - 1 / (len(full) - 3), abs=1e-3)
    assert [x["match"] for x in c["residues"]].count("x") == 1 and not c["insertions"]
    assert set(x["ss"] for x in c["residues"]) <= {"H", "E", "-"}
    # an unrelated FASTA matches nothing
    W = seqview.view(y, refs=seqview.references(None, ">other\n" + "W" * 40))
    assert W["chains"][0]["reference"] is None and W["chains"][0]["note"]
    # live: numbers per residue, incremental after an edit
    eng = engine(case)
    S = seqview.live(eng, None, f">target\n{full}\n")
    rows = S["chains"][0]["residues"]
    assert all(x["q"] is not None and x["cc"] is not None and x["b"] is not None for x in rows)
    assert S["remeasured"] is None and any(x["problems"] for x in rows)
    rot = [x["rotamer"] for x in rows]                     # (the page's residue panel reads it: "now x % of Top8000")
    assert any(v is not None for v in rot)
    assert all(v == pytest.approx(eng.checks.mnow[x["r"]]["rot"], abs=1e-4) for x, v in zip(rows, rot) if v is not None)
    r = eng.nres // 2
    eng.refine([r], None, 6.0)
    mz._checked(eng, eng.accept(), "accept")
    S2 = seqview.live(eng, None, f">target\n{full}\n")
    assert 0 < S2["remeasured"] < eng.nres
    a = np.flatnonzero(eng.T.atom_res == r)
    assert S2["chains"][0]["residues"][r]["cc"] == pytest.approx(eng.cc.cc_near(eng.x[a]), abs=1e-4)
    assert S2["chains"][0]["residues"][r]["q"] == pytest.approx(eng.checks.qnow[r], abs=1e-4)


# ------------------------------------------------------------------------------------------------- the standalone session
@pytest.fixture(scope="module")
def files(case, tmp_path_factory):
    from celeris.maputil import write_mrc
    m, v, o = case
    d = tmp_path_factory.mktemp("exemplar_files")
    write_mrc(str(d / "map.mrc"), v, APIX)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    mv.write_cif(str(d / "frag.cif"), perturbed(y, 0.4))
    from celeris import modelgeom as mg
    seq = "".join(seqview.one_letter(n) for n in mg.residues(m)["name"])
    (d / "seq.fasta").write_text(f">frag chains=B\n{seq}\n", encoding="utf-8")
    return d


def test_standalone_session_edit_export(files, tmp_path, monkeypatch):
    from celeris import exemplar
    from celeris.project import Project
    monkeypatch.chdir(tmp_path)
    d = exemplar.start(str(files / "map.mrc"), str(files / "frag.cif"), resolution=RES, sequence=str(files / "seq.fasta"),
                       place="none", log=SILENT)
    root = d["root"]
    assert root == os.path.join(str(tmp_path), "exemplar", "frag") and os.path.isfile(os.path.join(root, "session.json"))
    p = Project(root)
    j = p.job(d["jobs"]["edit"])
    assert j.type == "RefineModel" and j.status == "finished" and j.find("report.json")
    # the model as given: written and scored, not refined
    a, b = mv.read_model(j.find("fitted.cif")), mv.read_model(str(files / "frag.cif"))
    assert np.allclose(np.asarray(a.xyz, float), np.asarray(b.xyz, float), atol=2e-3)
    S = p.summary_of(j)
    assert S.get("sequence") or json.load(open(j.find("report.json"), encoding="utf-8")).get("sequence")
    # the same files again: the same session and jobs; other ones refused
    assert exemplar.start(str(files / "map.mrc"), str(files / "frag.cif"), resolution=RES, sequence=str(files / "seq.fasta"),
                          place="none", log=SILENT)["jobs"] == d["jobs"]
    with pytest.raises(SystemExit):
        exemplar.start(str(files / "map.mrc"), str(files / "frag.cif"), resolution=RES + 1, place="none", log=SILENT)
    # the page's --job check, without serving
    assert exemplar.main(["--job", root, j.name, "--setup-only"]) == 0
    with pytest.raises(SystemExit):
        exemplar.main(["--job", root, d["jobs"]["map"], "--setup-only"])
    # the session's job has the quick report (no all-atom contacts); the input report is the job's own (not made twice)
    assert "all_atom" in S and "clashscore" not in S
    assert json.load(open(j.find("report_input.json"), encoding="utf-8"))["summary"].get("cc_mask") == json.load(open(j.find("report.json"), encoding="utf-8"))["summary"].get("cc_mask")
    # no edits: the export scores the model as it is with the full report (all-atom contacts), once
    e0 = exemplar.export(root, str(tmp_path / "out0"), "none", log=SILENT)
    assert e0["edits"] == 0 and e0["report_job"] != j.name
    full = p.summary_of(p.job(e0["report_job"]))
    assert "all_atom" not in full and full.get("clashscore") is not None
    assert exemplar.export(root, str(tmp_path / "out0b"), "none", log=SILENT)["report_job"] == e0["report_job"]
    # an edit, as the page's worker makes it (accept, state on disk), then the export
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    r = eng.nres // 2
    eng.refine([r], None, 8.0)
    eng.keep_as_is = {"A:1": dict(kinds=["rama"], note="intended", t=0.0)}    # (fix all's marks go with the saved job)
    out = mz._handle(p, j, eng, "accept", {})
    assert "queue" in out or eng.checks is None
    x_edit = eng.x.copy()
    with pytest.raises(SystemExit):                    # another placement would leave the edits behind: refused
        exemplar.start(str(files / "map.mrc"), str(files / "frag.cif"), resolution=RES, sequence=str(files / "seq.fasta"),
                       place="dock", log=SILENT)
    e1 =exemplar.export(root, "", "html", log=SILENT)
    ex = os.path.join(root, "export")
    assert e1["edits"] == 1 and e1["report_job"] != j.name
    stem = e1["files"][0][:-4]                         # the job's number and type, the version, the edits
    assert re.fullmatch(r"j\d{3}_\w+_v\d{3}_1edits", stem) and e1["files"][1] == f"{stem}.pdb", e1["files"]
    for f in (f"{stem}.cif", f"{stem}.pdb", "report.json", "residues.csv", "validation_report.html", "export.json"):
        assert os.path.isfile(os.path.join(ex, f)), f
    got = mv.read_model(os.path.join(ex, f"{stem}.cif"))
    assert np.allclose(np.asarray(got.xyz, float), x_edit, atol=2e-3)
    assert e1["numbers"]["cc_mask"] is not None and json.load(open(os.path.join(ex, "export.json"), encoding="utf-8"))["edits"] == 1
    # the saved job keeps the session's residues kept as is: its editor opens with them
    saved = p.job(e1["report_job"])
    assert json.load(open(saved.find("keep_as_is.json"), encoding="utf-8"))["A:1"]["note"] == "intended"
    assert mz.open_engine(p, saved, device=torch.device("cpu"), log=SILENT).keep_as_is["A:1"]["kinds"] == ["rama"]
    # exported again with no new edit: the scored job is reused
    assert exemplar.export(root, "", "none", log=SILENT)["report_job"] == e1["report_job"]
    # Export from the page still works while its worker owns the editor claim.
    from celeris import modelzone_api as mza
    page = mza.worker(p, j)
    try:
        assert page.opened()["ok"]
        route = next(r.endpoint for r in mza.router(lambda: p).routes if r.path.endswith("/export"))
        web_export = route({"job": j.name, "format": "none"})
        assert web_export["report_job"] == e1["report_job"]
        np.testing.assert_allclose(mv.read_model(os.path.join(ex, web_export["files"][0])).xyz, x_edit, atol=2e-3)
        cli_out = tmp_path / "out_active"
        cli_export = exemplar.export(root, str(cli_out), "none", log=SILENT)
        assert cli_export["report_job"] == e1["report_job"]
        np.testing.assert_allclose(mv.read_model(cli_out / cli_export["files"][0]).xyz, x_edit, atol=2e-3)
    finally:
        mza.close_all()
    # the sequence viewer of the job without a worker: the sample's sequence from --sequence
    V = seqview.from_job(p, j.name)
    assert V["chains"][0]["reference"] == "frag" and V["chains"][0]["identity"] == 1.0
    assert any(x["rotamer"] is not None for x in V["chains"][0]["residues"])



def test_fix_queue_log_saved_with_its_edit(case, tmp_path):
    """state.json holds the fix queue's moves of the edit it saves (they were recorded after the save, so a worker that
    ended lost the last edit's moves and its residues' "since"); after undo too."""
    from types import SimpleNamespace
    eng = engine(case)
    eng.edit_path = str(tmp_path / "edit")
    job = SimpleNamespace(data_path=str(tmp_path), name="job")
    e0 = fq.queue(eng)["to_fix"][0]
    eng.refine([e0["r"]], None, 10.0, rotamers=True)
    out = mz._handle(None, job, eng, "accept", {})
    assert out["queue"]["moves"]
    saved = lambda: json.load(open(os.path.join(mz.edit_dir(job), "state.json"), encoding="utf-8"))["queue_log"]   # noqa: E731
    assert saved() == json.loads(json.dumps(eng.queue_log))
    out = mz._handle(None, job, eng, "undo", {})
    assert out["queue"]["moves"] and saved() == json.loads(json.dumps(eng.queue_log))


def test_standalone_place_changed_before_any_edit(files, tmp_path, monkeypatch):
    """The same files again with another --place (no edits yet): --place none edits the scored model, not the earlier
    docking; --place morph after a dock fits again with the morph (it reused the plain docking before); --place dock
    again reuses that run's fit."""
    from celeris import api, exemplar
    monkeypatch.chdir(tmp_path)
    orig = api.Project.run
    calls = []

    def spy(self, job_type, ins, settings, **k):
        if job_type == "FitModel":
            calls.append(settings.get("morph"))
            settings = dict(settings, morph="off")         # (the morph itself is FitModel's, tested there; fast here)
        return orig(self, job_type, ins, settings, **k)
    monkeypatch.setattr(api.Project, "run", spy)
    go = lambda place: exemplar.start(str(files / "map.mrc"), str(files / "frag.cif"), resolution=RES, place=place,   # noqa: E731
                                      name="placed", log=SILENT)
    d = go("dock")
    assert calls == ["off"] and d["jobs"]["edit"] == d["jobs"]["fit"]
    d = go("none")
    assert d["jobs"]["edit"] == d["jobs"]["scored"] and d["edit_type"] == "RefineModel" and calls == ["off"]
    d = go("dock")
    assert calls == ["off"] and d["jobs"]["edit"] == d["jobs"]["fit"]
    d = go("morph")
    assert calls == ["off", "morph"] and d["jobs"]["edit"] == d["jobs"]["fit"]


def test_standalone_docks_a_model_that_is_not_placed(case, files, tmp_path, monkeypatch):
    """--place auto: a model turned 70 deg and moved 8 A out of its density (CC_mask ~0) is docked by FitModel's global
    search first, and that fit is the job edited and exported."""
    from scipy.spatial.transform import Rotation
    from celeris import exemplar
    from celeris.project import Project
    m, v, o = case
    y = mv.subset(m, np.arange(len(m)))
    c = m.xyz.mean(0)
    y.xyz = Rotation.from_euler("z", 70, degrees=True).apply(m.xyz - c) + c + np.array([6.0, -4.0, 3.0]) - o
    mv.write_cif(str(tmp_path / "off.cif"), y)
    monkeypatch.chdir(tmp_path)
    d = exemplar.start(str(files / "map.mrc"), str(tmp_path / "off.cif"), resolution=RES, log=SILENT)
    p = Project(d["root"])
    assert d["jobs"]["edit"] == d["jobs"]["fit"] and d["edit_type"] == "FitModel"
    assert p.summary_of(p.job(d["jobs"]["scored"]))["cc_mask"] < 0.3 < p.summary_of(p.job(d["jobs"]["edit"]))["cc_mask"]
    e = exemplar.export(d["root"], "", "none", log=SILENT)
    assert re.fullmatch(r"j\d{3}_FitModel_v000\.cif", e["files"][0]), e["files"]
    got = mv.read_model(os.path.join(d["root"], "export", e["files"][0]))
    rmsd = float(np.sqrt(((np.asarray(got.xyz, float) - (m.xyz - o)) ** 2).sum(1).mean()))
    assert e["edits"] == 0 and rmsd < 1.0, rmsd


def test_numbers_never_fail_an_edit(case, monkeypatch):
    """A failure in the numbers leaves the refinement and the proposal standing (without their numbers); an undo of
    an open edit is logged as its reject."""
    import time
    eng = engine(case)
    r = eng.nres // 2

    def boom(*a, **k):
        raise ValueError("no numbers")
    monkeypatch.setattr(ms, "effect", boom)
    monkeypatch.setattr(ms, "zone_numbers", boom)
    out = eng.refine([r], None, 8.0)
    assert out["after"].get("error") and eng.pending is not None
    eng.reject()
    eng.live_start(z=eng.select([r], None, 8.0), weight=10.0)
    t0 = time.time()
    while time.time() - t0 < 120:
        f = eng.live_frame(0, 0)
        if f.get("numbers") is not None or f["phase"] == "failed":
            break
        time.sleep(0.2)
    assert f["phase"] == "settled" and f["numbers"]["effect"] is None and f["numbers"]["after"] == {}
    monkeypatch.undo()
    fq.queue(eng)
    mz._checked(eng, eng.accept(), "accept")
    n_log = len(eng.queue_log)
    eng.refine([r], None, 8.0)
    was_open = eng.pending is not None
    rej = eng.undo()                                                       # an open proposal: undo = its reject
    assert was_open and eng.pending is None and len(eng.history) == 1
    mz._checked(eng, rej, "reject")
    assert all(m["op"] == "reject" and m["what"] == "" for m in eng.queue_log[n_log:])


def test_seqview_follows_b_only_edits(case):
    eng = engine(case)
    seqview.live(eng)
    r = eng.nres // 2
    a = np.flatnonzero(eng.T.atom_res == r)
    old = (eng.x[a].copy(), eng.model.element[a], eng.b[a].copy(), eng.model.occ[a])
    eng.b[a] += 40.0
    eng.on_change(old, (eng.x[a].copy(), eng.model.element[a], eng.b[a].copy(), eng.model.occ[a]))
    S = seqview.live(eng)
    assert S["remeasured"] and S["chains"][0]["residues"][r]["b"] == pytest.approx(float(eng.b[a].mean()), abs=0.1)
    assert S["chains"][0]["residues"][r]["cc"] == pytest.approx(eng.cc.cc_near(eng.x[a]), abs=1e-4)


def test_restore_residues_from_a_version(case, tmp_path, monkeypatch):
    """Whole model's "keep, but restore my fixes": some residues' coordinates back as a version had them, one undoable
    edit; the other residues keep the newer coordinates, and a residue whose atoms differ in the version is left whole."""
    eng = engine(case)
    eng.edit_path = str(tmp_path)
    r = eng.nres // 2
    eng.refine([r], None, 6.0)
    eng.accept()
    v = mz.save_version(eng, "fixed by hand", quiet_stats=True)
    x_fix = eng.x.copy()
    z = eng.select([r, r + 3], None, 8.0)
    s = eng.sub(z)
    xa = eng.x[s.L].copy()
    xa[s.mov_l] += 0.6
    eng.propose(z, s, eng.x[s.L].copy(), xa, "a whole-model step")
    eng.accept()
    x_run = eng.x.copy()
    out = mz.restore_residues(eng, v["id"], [r])
    a = np.flatnonzero(eng.T.atom_res == r)
    other = np.setdiff1d(z["moving"], a)
    assert out["restored"] == len(a) and np.allclose(eng.x[a], x_fix[a]) and np.allclose(eng.x[other], x_run[other])
    eng.undo()
    assert np.allclose(eng.x, x_run)
    with pytest.raises(ValueError):
        mz.restore_residues(eng, 999, [r])
    # the version holds residue r + 3 with one atom fewer: r comes back, r + 3 keeps every atom as it is now
    load = mz.load_model
    b3 = np.flatnonzero(eng.T.atom_res == r + 3)

    def short(path):
        m = load(path)
        keep = np.ones(len(m.name), bool)
        keep[b3[-1]] = False
        return mv.subset(m, keep)
    monkeypatch.setattr(mz, "load_model", short)
    out = mz.restore_residues(eng, v["id"], [r, r + 3])
    assert out["kept"] == [r + 3] and out["entry"] and "1 residue " in out["what"] + " "
    assert np.allclose(eng.x[a], x_fix[a]) and np.allclose(eng.x[b3], x_run[b3])


# --------------------------------------------------------------------------- regressions
def test_splice_keeps_pins_inside_the_block(case):
    """A building edit replaces a block of residues (side chains built from the first to the last one); a pin on an atom
    the new block still has stays on that atom (it was dropped before), one on a removed atom goes."""
    from celeris import modelgeom as mg
    eng = engine(case, rmsd=0)
    m = eng.edited_model(np.float64)
    rr = mg.residues(m)
    r1, r2, r3 = 5, 9, 14
    a_mid = int(rr["start"][r2])                       # a pin inside the block, on a residue the edit does not change
    a_gone = int(rr["end"][r1] - 1)                    # a pin on the atom the edit removes
    a_after = int(rr["start"][r3 + 2])                 # a pin after the block
    eng.pins = {a_mid, a_gone, a_after}
    a0, n_old = int(rr["start"][r1]), int(rr["end"][r3] - rr["start"][r1])
    keep = np.r_[np.arange(a0, a_gone), np.arange(a_gone + 1, a0 + n_old)]
    new = mv.subset(m, keep)
    key = lambda mm, i: (str(mm.chain[i]), str(mm.resseq[i]), str(mm.resname[i]), str(mm.name[i]))   # noqa: E731
    k_mid, k_after = key(m, a_mid), key(m, a_after)
    eng.splice(a0, n_old, new)
    m2 = eng.edited_model(np.float64)
    assert len(eng.pins) == 2
    assert {key(m2, p) for p in eng.pins} == {k_mid, k_after}


def test_session_folder_stays_inside_its_base(tmp_path):
    from celeris import exemplar
    base = str(tmp_path / "ex")
    assert exemplar.session_dir("/x/complex.v1.0.cif", base=base).endswith("complex.v1.0")
    assert exemplar.session_dir("/x/model.cif.gz", base=base).endswith(os.sep + "model")
    for bad in ("..", ".", "../../outside", "/etc/x", "a/../../b"):
        p = exemplar.session_dir("/x/m.cif", name=bad, base=base)
        assert os.path.dirname(p) == os.path.abspath(base), (bad, p)


def test_export_of_a_session_stopped_before_its_model(tmp_path):
    from celeris import exemplar
    with pytest.raises(SystemExit, match="no model scored yet"):
        exemplar._edit_job(None, dict(root=str(tmp_path), jobs=dict(map="001_importmap_map")))


def test_short_chains_align():
    """A peptide under 8 residues identical to part of a sequence is matched (the threshold was 8 identical residues
    for any chain); one residue different is not (a short chain must match fully), 1 - 3 residues never."""
    refs = seqview.references(None, ">target\nMSTNPKPQRKTKRNTNRRPQDVKFPGG\n")
    c = dict(one="KRNTNRR", num=[str(i) for i in range(11, 18)], residues=list(range(7)))
    a = seqview.align_chain(c, refs)
    assert a["reference"] == "target" and a["identity"] == pytest.approx(1.0) and a["ref_pos"][0] == 12
    assert seqview.align_chain(dict(c, one="KRNANRR"), refs)["reference"] is None
    assert seqview.align_chain(dict(one="KRN", num=["1", "2", "3"], residues=[0, 1, 2]), refs)["note"] == "too short to align"


def test_sequence_view_references_with_one_name(case):
    """Two references under one name (the sample's components without names are all "component", a pasted FASTA may
    repeat a name): each residue's match is against the sequence the chain was aligned to, not the first of that name
    (before: an IndexError when the first was shorter, or wrong matches)."""
    from celeris import modelgeom as mg
    m, v, o = case
    full = "".join(seqview.one_letter(n) for n in mg.residues(m)["name"])
    refs = [dict(name="component", sequence="WWWWW", kind="protein", source="sample"),
            dict(name="component", sequence=full, kind="protein", source="sample")]
    (c,) = seqview.view(m, refs=refs)["chains"]
    assert c["reference_sequence"] == full and c["identity"] == 1.0
    assert all(x["match"] == "=" for x in c["residues"])


def test_report_flags_name_rotamer_outliers():
    assert seqview.report_flags(dict(rama=2, rotamer=0.001, clashes=0).get) == ["rotamer"]
    assert seqview.report_flags(dict(rama=0, rotamer=0.5, clashes=2).get) == ["rama", "clash"]
    assert seqview.report_flags(dict(rama=2, rotamer=None, clashes=0).get) == []


def test_queue_state_forgets_residues_that_left():
    """A residue added and undone leaves the lists' state, so one added again later starts clean (its "was" not the
    undone one's)."""
    from types import SimpleNamespace
    eng = SimpleNamespace(checks=SimpleNamespace(rkey=["A:1", "A:2"]), queue_state={"A:1": "to_fix", "A:3": "fixed"}, history=[])
    fq.record(eng, "undo", "", None)
    assert eng.queue_state == {"A:1": "to_fix"}


def test_side_chains_of_one_chain(case, monkeypatch):
    """Whole model's side-chain step on a chain target builds in that chain (scope chain: every residue of it), not in
    the zone around its first residue; scope residues takes exactly the given ones."""
    from celeris import sidechains as sc
    eng = engine(case, rmsd=0)
    seen = {}

    def fake(m, vol, apix, origin, res, residues=None, **k):
        seen["residues"] = residues
        return dict(table=[], summary={}, model=m)
    monkeypatch.setattr(sc, "build_side_chains", fake)
    with pytest.raises(ValueError, match="in the chain"):
        mz._side_chain_build(None, eng, dict(scope="chain", residue=3))
    assert seen["residues"] == list(range(eng.nres))          # (the case is one chain)
    with pytest.raises(ValueError, match="in the selection"):
        mz._side_chain_build(None, eng, dict(scope="residues", residues=[4, 2, 9]))
    assert seen["residues"] == [2, 4, 9]


def test_fix_queue_follows_a_restored_version(case, tmp_path):
    """Restoring a version moves residues between the lists like any edit: the moves are logged (op restore) and the
    lists' state is the restored model's, so a later edit is not credited with the restore's moves (before, the restore
    was not recorded at all)."""
    from types import SimpleNamespace
    eng = engine(case)
    eng.edit_path = str(tmp_path / "edit")
    job = SimpleNamespace(data_path=str(tmp_path), name="job")
    q0 = fq.queue(eng)
    v = mz.save_version(eng, "start", quiet_stats=True)
    e0 = q0["to_fix"][0]
    eng.refine([e0["r"]], None, 10.0, rotamers=True)
    mz._handle(None, job, eng, "accept", {})
    fixed = {e["key"] for e in fq.queue(eng)["fixed"]}
    assert fixed
    n_log = len(eng.queue_log)
    out = mz._handle(None, job, eng, "restore_version", {"id": v["id"]})
    moves = eng.queue_log[n_log:]
    assert out["queue"]["moves"] == moves
    assert {m["key"] for m in moves if m["was"] == "fixed" and m["op"] == "restore"} == fixed
    now = {fq._rkey(eng, e["r"]): fq.tab_of(e) for e in eng.checks.table()["items"] if fq.tab_of(e) != "clean"}
    assert eng.queue_state == now
    assert not fq.queue(eng)["fixed"]
    # a residue made worse whose problems the restore takes away again (clean in the job's model): it leaves the lists
    eng = engine(case, rmsd=0.0)
    eng.edit_path = str(tmp_path / "edit2")
    fq.queue(eng)
    before = dict(eng.queue_state)             # (residues with a problem in the job's model: the all-atom clashes give some)
    v = mz.save_version(eng, "start", quiet_stats=True)
    r = eng.nres // 2
    z = eng.select([r], None, 0.0)
    s = eng.sub(z)
    xa = eng.x[s.L].copy()
    xa[s.mov_l] += np.array([1.2, 0.0, 0.0])
    eng.propose(z, s, eng.x[s.L].copy(), xa, "push")
    mz._handle(None, job, eng, "accept", {})
    worse = {fq._rkey(eng, e["r"]) for e in fq.queue(eng)["made_worse"]}
    assert worse and all(eng.queue_state[k] == "made_worse" for k in worse)
    out = mz._handle(None, job, eng, "restore_version", {"id": v["id"]})
    assert not fq.queue(eng)["made_worse"]
    clean = {k for k in worse if before.get(k) in (None, "clean")}
    assert clean and not any(k in eng.queue_state for k in clean)
    assert all(eng.queue_state[k] == before[k] for k in worse - clean)     # (the others: back where the job's model had them)
    assert {m["key"].rsplit(":", 1)[0] for m in out["queue"]["moves"] if m["now"] == "clean"} >= clean


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_whole_model_numbers_on_a_free_gpu_match_the_cpu(case, monkeypatch):
    """A CPU engine's whole-model Q-scores and model map (ModelCC) made on a free GPU (modelzone.whole_gpu, from
    WHOLE_GPU_MIN atoms; here every size) are the CPU's: Q to 1e-5, the model map to 1e-5 relative, the mask's count equal."""
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    eng = engine(case, rmsd=0)
    m = eng.edited_model()
    monkeypatch.setattr(mz, "WHOLE_GPU_MIN", 0)
    qc, cc = mz.q_scores(eng, m), ms.ModelCC(eng, m)
    monkeypatch.setattr(mz, "WHOLE_GPU_MIN", 1)
    monkeypatch.setattr(mz, "GPU_MIN_ATOMS", 1)
    took, slot = [], mz._gpu_slot
    monkeypatch.setattr(mz, "_gpu_slot", lambda label: took.append(slot(label)) or took[-1])
    qg, cg = mz.q_scores(eng, m), ms.ModelCC(eng, m)
    if len(took) != 2 or any(t[0] is None for t in took):
        pytest.skip(f"no free GPU now: {[t[2] for t in took]}")
    ok = np.isfinite(qc)
    assert np.array_equal(ok, np.isfinite(qg)) and np.abs(qc[ok] - qg[ok]).max() < 1e-5
    assert cg.MM.device.type == "cpu" and torch.equal(cc.C, cg.C)
    assert float((cc.MM - cg.MM).abs().max()) <= 1e-5 * float(cc.MM.abs().max())
    assert abs(cc.cc() - cg.cc()) < 1e-6


def test_serve_without_browser_does_not_open_an_editor(tmp_path, monkeypatch):
    import socket
    import threading
    from contextlib import nullcontext

    import uvicorn

    from celeris import exemplar, gpu, siteconfig, webapp

    started = []
    warmed = []
    monkeypatch.setattr(siteconfig, "allowed", lambda _: True)
    monkeypatch.setattr("celeris.webapp_start.free_port", lambda host, port: port)
    monkeypatch.setattr(webapp, "create", lambda *a, **kw: object())
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.append(kw["port"]))
    monkeypatch.setattr(gpu, "started", lambda: True)
    monkeypatch.setattr(exemplar, "_warm", lambda *a: warmed.append(a))
    monkeypatch.setattr(exemplar.time, "sleep", lambda _: None)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(threading, "Thread", lambda *, target, daemon: type("Thread", (), {"start": staticmethod(target)})())

    exemplar.serve(str(tmp_path), "003_refinemodel", browser=False)

    assert started == [8765]
    assert warmed == []
