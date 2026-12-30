# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The clash score Celeris reports is MolProbity's all-atom clashscore (modelgeom.clashes -> modelh: Reduce's hydrogens,
Probe's contacts), in the report, the problems list and the editor's live numbers; the quick heavy-atom rule
(modelgeom.heavy_contacts, web/modelgeom.js environment) is never called a clash score and does not count the backbone
O(i) ... C(i+1) contact of a tight turn. The agreement with the wwPDB validation reports is measured by
scripts/clashscore_vs_wwpdb.py on deposited entries (it needs the network); these tests tie the code paths together.

    CELERIS_DEVICE=cpu pytest -q tests/test_clashscore.py
"""
import json
import os
import shutil
import subprocess
from dataclasses import fields, replace

import numpy as np
import pytest
import torch

from celeris import modelgeom as mg
from celeris import modelh
from celeris import modelval as mv

DATA = os.path.join(os.path.dirname(__file__), "data")
JS = os.path.join(os.path.dirname(__file__), "..", "celeris", "web", "modelgeom.js")
NODE = shutil.which("node")
torch.set_num_threads(2)


def _heavy(name):
    m = mv.read_model(os.path.join(DATA, name))
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


def _crowded(m, scale=0.3, seed=3):
    g = np.random.default_rng(seed)
    return replace(m, xyz=m.xyz + g.normal(scale=scale, size=m.xyz.shape))


def _model(rows):
    """rows: (atom name, residue name, residue number, element, xyz)."""
    n = len(rows)
    return mv.Model(xyz=np.asarray([r[4] for r in rows], float), element=np.asarray([r[3] for r in rows]), b=np.full(n, 20.0),
                    occ=np.ones(n), name=np.asarray([r[0] for r in rows]), resname=np.asarray([r[1] for r in rows]),
                    chain=np.asarray(["A"] * n), resseq=np.asarray([str(r[2]) for r in rows]), het=np.asarray([False] * n))


def _with_ethanol(m):
    """m plus one ethanol (EOH: not in the restraint library) 6 A outside it."""
    c = m.xyz.mean(0)
    far = m.xyz[np.argmax(np.linalg.norm(m.xyz - c, axis=1))]
    o = far + 6.0 * (far - c) / np.linalg.norm(far - c)
    lig = _model([("C1", "EOH", 900, "C", o), ("C2", "EOH", 900, "C", o + [1.51, 0.0, 0.0]), ("O", "EOH", 900, "O", o + [-0.5, 1.33, 0.0])])
    lig.het[:] = True
    for mm in (m, lig):
        mm.alternate_ids()
    return mv.Model(**{f.name: np.concatenate([getattr(m, f.name), getattr(lig, f.name)]) for f in fields(m)
                       if f.name not in ("ss", "links")})


def test_a_residue_without_a_dictionary_is_named_and_gets_its_hydrogens_from_the_ccd():
    """A ligand outside the library has no hydrogens - and none of their clashes - unless its CCD file is given: the
    summary names the residue (hydrogens_missing) and the report warns; with the file (models/ccd/EOH.cif of a
    project: modelval.project_ccd) its six hydrogens are placed and nothing is missing. 1EHZ (wybutosine, M2G): 9.63
    without the files, 12.71 with them - phenix.clashscore 1.21.2's 12.71."""
    m = _with_ethanol(_heavy("frag_protein.pdb"))
    s0 = mg.geometry(m)["summary"]
    assert s0["hydrogens_missing"] == ["A:900:EOH"]
    w = mv.warnings_for(dict(s0))
    assert any("no hydrogens on 1 residues without a dictionary (EOH)" in x for x in w), w
    s1 = mg.geometry(m, ccd=lambda name: os.path.join(DATA, f"{name}.cif") if name == "EOH" else None)["summary"]
    assert "hydrogens_missing" not in s1 and s1["hydrogens_placed"] == s0["hydrogens_placed"] + 6
    assert s1["clash_atoms"] == s0["clash_atoms"] + 6
    assert not any("without a dictionary" in x for x in mv.warnings_for(dict(s1)))


def test_every_job_report_is_given_the_projects_dictionaries():
    """RefineModel, FitModel, Structor, ModelFromSequence and the structures report call modelval.report with the
    project's CCD lookup, as ModelValidate does: without it the same model read a lower clashscore in their reports
    than in ModelValidate's (ligand and modified-residue hydrogens were left out without a word)."""
    import ast
    import celeris
    root = os.path.dirname(celeris.__file__)
    seen = 0
    for mod in ("modelrefine", "modelfit", "structor", "seqmodel", "modelstructs", "modelval"):
        tree = ast.parse(open(os.path.join(root, f"{mod}.py")).read())
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef) or "project" not in [a.arg for a in fn.args.args]:
                continue
            for c in ast.walk(fn):
                f = getattr(c, "func", None)
                named = (isinstance(f, ast.Attribute) and f.attr == "report" and getattr(f.value, "id", "") == "mv") or \
                    (mod == "modelval" and isinstance(f, ast.Name) and f.id == "report")
                if isinstance(c, ast.Call) and named \
                        and len(c.args) >= 13:
                    seen += 1
                    assert any(k.arg == "ccd" for k in c.keywords), f"{mod}.{fn.name} line {c.lineno}: report() without ccd="
    assert seen >= 7, seen


def test_the_clash_score_is_molprobitys_clashscore():
    """geometry()'s clash_score, its count and its per-residue numbers are modelh's (Reduce's hydrogens, Probe's contacts)
    on the same model - per 1000 atoms with the hydrogens counted -, pairs given by the heavy atoms carrying them."""
    for name, scale in (("frag_bpti.pdb", 0.0), ("frag_protein.pdb", 0.3)):
        m = _heavy(name)
        if scale:
            m = _crowded(m, scale)
        mh = modelh.add_hydrogens(m)
        c = modelh.contacts(mh)
        g = mg.geometry(m)
        S = g["summary"]
        assert S["clash_kind"] == "all-atom"
        assert S["clash_score"] == round(c["clashscore"], 2) and S["clashes"] == len(c["clashes"])
        assert S["clash_atoms"] == c["n_atoms"] > len(m)                     # hydrogens are in the denominator
        assert mg.clash_number(S) == (S["clash_score"], "all-atom")
        cl = g["clash"]
        assert len(cl["pairs"]) == len(cl["names"]) == S["clashes"]
        if scale:
            assert S["clashes"] > 5                                          # (the crowded fragment has clashes to count)
            el = m.element.astype(str)
            ij = cl["pairs"][:, :2].astype(int)
            assert ij.max() < len(m) and not np.isin(el[ij], ("H", "D")).any()   # the model's own (heavy) atoms
            assert any(a.startswith("H") or b.startswith("H") for a, b in cl["names"])   # most clashes involve a hydrogen
            r = mg.residues(m)["atom_res"]
            assert g["clashes"].sum() == sum(1 if r[i] == r[j] else 2 for i, j in ij)
            assert cl["atoms_per_residue"].sum() == c["n_atoms"]


def test_heavy_contacts_leave_the_backbone_o_to_next_c_alone():
    """The carbonyl O of residue i and the carbonyl C of i + 1 sit at 2.7 - 2.8 A in tight turns (four bonds apart: no
    exclusion). MolProbity's radii (O 1.40, C=O carbon 1.65: limit 2.65 A) do not flag it; Bondi's O 1.52 with C 1.70
    (limit 2.82 A) made it a "clash" (1EJG at 0.54 A: five of them, clash score 15.3, against MolProbity's 0 - 1)."""
    def pair(d):
        return _model([("O", "ALA", 1, "O", (0.0, 0.0, 0.0)), ("C", "ALA", 5, "C", (d, 0.0, 0.0))])
    for d, n in ((2.72, 0), (2.80, 0), (2.60, 1)):
        m = pair(d)
        assert mg.heavy_contacts(m, mg.residues(m))["count"] == n, d
    m = _model([("O", "ALA", 1, "O", (0.0, 0.0, 0.0)), ("CB", "ALA", 5, "C", (2.68, 0.0, 0.0))])
    assert mg.heavy_contacts(m, mg.residues(m))["count"] == 1               # (an sp3 carbon: 1.70, limit 2.70)
    h = mg.heavy_contacts(pair(2.60), mg.residues(pair(2.60)))
    assert h["kind"] == "heavy"
    S = mg.geometry(pair(2.60), clash="heavy")["summary"]
    assert S["clash_kind"] == "heavy" and mg.clash_number(S)[1] == "heavy"


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_clash_number_and_problem_are_the_same_in_the_page():
    """clash_number (which number a summary holds) and the whole-model clash problem: Python and web/modelgeom.js agree -
    MolProbity's clashscore is a problem above 10, heavy-atom contacts (a quick or older summary) above 5 and under
    their own name; an older report's `clashscore` key wins over its heavy-atom clash_score."""
    cases = [dict(clash_score=12.0, clash_kind="all-atom"), dict(clash_score=7.0, clash_kind="all-atom"),
             dict(clash_score=7.0, clash_kind="heavy"), dict(clash_score=7.0), dict(clash_score=2.0, clashscore=14.5),
             dict(clash_score=8.0, clashscore=3.0), dict(), dict(clash_score=None, clash_kind=None)]
    src = ("const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(D.map(S => [G.clashNumber(S), G.modelProblems(S, false, null).filter(p => p.kind === 'clash_score')"
           ".map(p => [p.label, p.value])])));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    want_kind = ["all-atom", "all-atom", "heavy", "heavy", "all-atom", "all-atom", None, None]
    want_problem = [["Clashscore", 12.0], None, ["Heavy-atom contacts", 7.0], ["Heavy-atom contacts", 7.0], ["Clashscore", 14.5],
                    None, None, None]
    for S, (num, probs), kind, prob in zip(cases, got, want_kind, want_problem):
        v, k = mg.clash_number(S)
        assert k == kind and num == [v, k], S
        py = [[p["label"], p["value"]] for p in mg.model_problems(S) if p["kind"] == "clash_score"]
        assert py == probs == ([prob] if prob else []), S
    assert mg.CLASHSCORE_LIMIT == 10.0 and mg.HEAVY_CONTACTS_LIMIT == 5.0


def test_report_gives_the_clashscore_and_compares_like_with_like():
    """modelval.report: the summary's clash_score is MolProbity's clashscore (= its clashscore key, the residue table's
    clashes are the all-atom ones); a quick report (all_atom off) has heavy-atom contacts, said by clash_kind, and a
    comparison of the two does not difference a clashscore against them."""
    from test_modelrefine import APIX, RES, SILENT, synth
    m = _crowded(_heavy("frag_protein.pdb"), 0.25)
    v, o = synth(m)
    full = mv.report(v, m, APIX, o, res_a=RES, log=SILENT)
    quick = mv.report(v, m, APIX, o, res_a=RES, log=SILENT, all_atom=False)
    S, Q = full["summary"], quick["summary"]
    want = modelh.for_report(m, log=lambda *_: None)["contacts"]       # (at a PDB file's precision, as MolProbity)
    assert S["clash_kind"] == "all-atom" and S["clash_score"] == S["clashscore"] == round(want["clashscore"], 2)
    assert S["clashes"] == S["clashscore_clashes"] == len(want["clashes"]) > 0
    assert full["residues"]["clashes"] == full["residues"]["clashes_aa"] and sum(full["residues"]["clashes"]) > 0
    assert Q["clash_kind"] == "heavy" and "clashscore" not in Q and mg.clash_number(Q)[1] == "heavy"
    same = {r["key"]: r for r in mv.compare_reports(full, full)["summary"]}
    assert same["clash_score"]["a"] == same["clash_score"]["b"] == S["clash_score"] and same["clash_score"]["kind"] == "all-atom"
    assert "clashscore" not in same                                          # (not the same number in two rows)
    mixed = {r["key"]: r for r in mv.compare_reports(quick, full)["summary"]}["clash_score"]
    assert mixed["a"] is None and mixed["b"] == S["clash_score"] and mixed["dir"] == 0 and "not compared" in mixed["note"]
    old = dict(full, summary=dict({k: v_ for k, v_ in S.items() if k != "clash_kind"}, clash_score=1.23))   # a report of
    row = {r["key"]: r for r in mv.compare_reports(old, full)["summary"]}["clash_score"]                 # before clash_kind:
    assert row["a"] == S["clashscore"] and row["kind"] == "all-atom"         # its clashscore key is the all-atom one


def test_every_conformer_counts_in_a_deposited_models_clashscore():
    """A model with alternate conformers: the report's clash_score counts every conformer (MolProbity's way: the wwPDB
    reports'), the residue table the conformer validated; the one-conformer score is kept beside it."""
    from test_modelrefine import APIX, RES, SILENT, synth
    m, both = _with_conformers()
    v, o = synth(m)
    S = mv.report(v, both, APIX, o, res_a=RES, log=SILENT)["summary"]
    want = mg.clashes(both, mg.residues(both))
    one = mv.one_conformer(both)
    assert want["kind"] == "all-atom"
    assert S["clash_conformers"] == "all" and S["clash_score"] == S["clashscore"] == want["score"]
    assert S["clash_score_one_conformer"] == mg.clashes(one, mg.residues(one))["score"]
    assert S["clash_atoms"] == want["atoms"] > mg.clashes(one, mg.residues(one))["atoms"]


def _with_conformers():
    """(model, the model with one residue's side chain in two conformers A / B)."""
    m = _crowded(_heavy("frag_protein.pdb"), 0.2)
    rn, nm = m.resname.astype(str), np.char.strip(m.name.astype(str))
    key = np.char.add(m.chain.astype(str), np.char.strip(m.resseq.astype(str)))
    k = next(x for x in np.unique(key) if rn[key == x][0] in ("LEU", "ILE", "LYS", "MET", "GLU", "GLN", "ARG"))
    side = np.flatnonzero((key == k) & ~np.isin(nm, ("N", "CA", "C", "O", "CB")))
    alt = np.array(m.alternate_ids()).astype("U1")
    alt[side] = "A"
    a = replace(m, altloc=alt)
    b = mv.subset(a, side)
    b = replace(b, xyz=b.xyz + np.array([0.9, 0.0, 0.0]), altloc=np.full(len(side), "B"), occ=np.full(len(side), 0.4))
    order = np.argsort(np.r_[np.arange(len(a)), side + 0.5], kind="stable")
    both = mv.subset(mv.concat([a, b]) if hasattr(mv, "concat") else _concat(a, b), order)
    assert mv.alternate_residues(both) == 1
    return m, both


def test_model_validate_counts_every_conformer(tmp_path):
    """The ModelValidate job's clashscore counts every conformer, as report() does for refinements and fits: the job
    reduced the model to one conformer before report(), so its all-conformer branch never ran."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.project import Project
    from test_modelrefine import APIX, RES, SILENT, synth
    m, both = _with_conformers()
    v, o = synth(m)
    p = Project(str(tmp_path / "prj"))
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    mv.write_cif(p.abs("alt.cif"), replace(both, xyz=both.xyz - o))
    j = jobs.new_job(p, "ModelValidate", {"map": rj.id}, dict(model="alt.cif"))
    S = jobs.registry()["ModelValidate"].run(p, j, log=SILENT)
    assert S["alternate_conformers"] == 1 and S["clash_conformers"] == "all"
    assert "clash_score_one_conformer" in S


def _concat(a, b):
    from dataclasses import fields
    vals = {}
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        vals[f.name] = x if f.name in ("ss", "links") or x is None else np.concatenate([np.asarray(x), np.asarray(y).astype(np.asarray(x).dtype)])
    return replace(a, **vals)


def test_the_editors_numbers_are_the_clashscore_and_follow_an_edit():
    """modeltools.Checks: the live clash_score is MolProbity's clashscore of the model (the whole model at the start: the
    same number as modelgeom.clashes); after an edit that pushes a side chain into its neighbours, the residues near it
    are checked again with their hydrogens and the sum stays within a clash or two of a whole-model pass."""
    from celeris import modeltools as mt
    from celeris import modelzone as mz
    from test_modelrefine import APIX, RES, SILENT, synth
    m = _heavy("frag_protein.pdb")
    v, o = synth(m)
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    if getattr(eng, "checks", None) is None:
        eng.checks = mt.Checks(eng, use_cache=False)
    ch = eng.checks
    S = ch.summary()
    whole = mg.clashes(eng.model, mg.residues(eng.model))
    assert S["clash_kind"] == "all-atom"
    assert S["clashes"] == whole["count"] and abs(S["clash_score"] - whole["score"]) < 0.01
    names = np.char.strip(eng.model.name.astype(str))
    r = next(int(x) for x in range(eng.nres) if str(eng.T.res_name[x]) in ("LEU", "ILE", "PHE", "TYR", "LYS", "MET"))
    side = np.flatnonzero((eng.T.atom_res == r) & ~np.isin(names, ("N", "CA", "C", "O", "CB")))
    ca = np.flatnonzero((eng.T.atom_res == r) & (names == "CA"))[0]
    x = eng.x.copy()
    x[side] = x[ca] + 0.45 * (x[side] - x[ca])                # the side chain squeezed onto its own backbone
    eng.x[:] = x
    ch.update(side)
    S2 = ch.summary()
    moved = replace(eng.model, xyz=eng.x.copy())
    whole2 = mg.clashes(moved, mg.residues(moved))
    assert whole2["count"] > whole["count"]
    assert abs(S2["clashes"] - whole2["count"]) <= 2 and S2["clashes"] > S["clashes"]
    from celeris import fixqueue as fq                         # the fix queue's whole-model items read the same number
    N = fq.model_numbers(eng)[0]
    assert N["clash_kind"] == "all-atom" and abs(N["clash_score"] - S2["clash_score"]) < 1e-6
    assert [p["label"] for p in mg.model_problems(dict(N, clash_score=12.0)) if p["kind"] == "clash_score"] == ["Clashscore"]
    t = eng.trace()                                            # the page's per-residue clash column: the list's
    assert t["residues"]["clashes"][r] == len(ch.mnow[r]["clash"]) > 0


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_exemplar_checklist_names_the_number_it_has():
    """web/exgeom.js checklist: the editor's live number and a full report's are the clashscore (target 10); a quick or
    older report without one gives heavy-atom contacts under that name (target 5), and an older report's clashscore key
    is taken before its heavy-atom clash_score."""
    js = os.path.join(os.path.dirname(JS), "exgeom.js")
    cases = [[dict(clash_score=8.0, clash_kind="all-atom"), {}], [{}, dict(clash_score=8.0)], [{}, dict(clash_score=1.0, clashscore=12.0)],
             [{}, dict(clash_score=8.0, clash_kind="all-atom")], [dict(clash_score=3.0, clash_kind="heavy"), {}]]
    src = ("const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(D.map(([N, RS]) => { const c = G.checklist(N, RS, {}).find(x => x.kind === 'clash'); return [c.label, c.ok, c.v]; })));")
    r = subprocess.run([NODE, "-e", src, js], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [["Clashscore", True, "8.0"], ["Heavy-atom contacts", False, "8.0"], ["Clashscore", False, "12.0"],
                                    ["Clashscore", True, "8.0"], ["Heavy-atom contacts", True, "3.0"]]


def test_clashscore_limit_and_its_percentile_among_deposited_models():
    """The clashscore limit is 10 at every resolution, the 75th percentile of the cryo-EM models deposited at 3.0 -
    3.5 A (CLASHSCORE_PEERS, from the wwPDB validation reports), and the problem's text says where a score stands
    among the models of similar resolution; without a resolution (or outside 1.5 - 10 A) it says nothing."""
    assert mg.CLASHSCORE_LIMIT == 10.0
    peers = dict(mg.CLASHSCORE_PEERS)
    i75, i90 = mg.CLASH_POINTS.index(75), mg.CLASH_POINTS.index(90)
    assert peers[3.5][i75] <= mg.CLASHSCORE_LIMIT < peers[3.5][i90]
    for hi, pts in mg.CLASHSCORE_PEERS:                       # each bin's points rise; the limit is never below a median
        assert list(pts) == sorted(pts) and pts[mg.CLASH_POINTS.index(50)] < mg.CLASHSCORE_LIMIT, hi
    assert mg.clash_percentile(8.6, 2.7) == dict(pct=75, open="", lo=2.5, hi=3.0)
    assert mg.clash_percentile(12.5, 3.2)["pct"] == 84 and mg.clash_percentile(12.5, 2.2)["pct"] == 94
    assert mg.clash_percentile(12.5, 4.5)["pct"] == 65                  # the same score: ordinary at 4.5 A, poor at 2.2 A
    assert mg.clash_percentile(0.1, 3.2) == dict(pct=10, open="below", lo=3.0, hi=3.5)
    assert mg.clash_percentile(80.0, 3.2) == dict(pct=99, open="above", lo=3.0, hi=3.5)
    for r in (None, "", float("nan"), 1.2, 10.0, 25.0):
        assert mg.clash_percentile(12.0, r) is None and mg.clash_percentile_text(12.0, r) == ""
    S = dict(clash_score=12.5, clash_kind="all-atom")
    plain = [p for p in mg.model_problems(S) if p["kind"] == "clash_score"][0]["text"]
    assert "above 10 clashes" in plain and "deposited" not in plain
    text = [p for p in mg.model_problems(dict(S, resolution_a=3.2)) if p["kind"] == "clash_score"][0]["text"]
    assert text == plain + "; higher than that of 84 % of the cryo-EM models deposited at 3.0 - 3.5 Å"
    assert "more than 99 %" in mg.clash_percentile_text(80.0, 3.2) and "fewer than 10 %" in mg.clash_percentile_text(0.1, 3.2)
    assert not [p for p in mg.model_problems(dict(clash_score=9.9, clash_kind="all-atom", resolution_a=2.0)) if p["kind"] == "clash_score"]
    w = mv.warnings_for(dict(clash_score=25.0, clash_kind="all-atom", resolution_a=3.2))      # the report's warning (> 20)
    assert any("clashscore 25" in x and "97 % of the cryo-EM models deposited at 3.0 - 3.5" in x for x in w), w


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_clash_percentile_is_the_same_in_the_page():
    """web/modelgeom.js clashPercentile / clashPercentileText / the problem's text = modelgeom.py's, table included."""
    cases = [(v, r) for v in (0.0, 0.8, 2.2, 5.0, 6.85, 9.9, 10.0, 10.5, 12.0, 14.1, 17.99, 25.0, 35.6, 80.0, 144.7, 200.0)
             for r in (None, 1.2, 1.5, 1.99, 2.0, 2.2, 2.5, 2.7, 3.0, 3.2, 3.5, 3.9, 4.0, 4.5, 5.0, 7.0, 9.99, 10.0, 30.0)]
    src = ("const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify({T: [G.CLASH_POINTS, G.CLASHSCORE_PEERS, G.LIMITS.CLASH_PEERS_FROM], R: D.map(([v, r]) => "
           "[G.clashPercentile(v, r), G.clashPercentileText(v, r), G.modelProblems({clash_score: v, clash_kind: 'all-atom', resolution_a: r}, false, null)"
           ".filter(p => p.kind === 'clash_score').map(p => p.text)])}));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["T"] == json.loads(json.dumps([mg.CLASH_POINTS, mg.CLASHSCORE_PEERS, mg.CLASH_PEERS_FROM]))
    for (v, res), (c, text, probs) in zip(cases, got["R"]):
        assert c == mg.clash_percentile(v, res), (v, res)
        assert text == mg.clash_percentile_text(v, res), (v, res)
        S = dict(clash_score=v, clash_kind="all-atom", resolution_a=res)
        assert probs == [p["text"] for p in mg.model_problems(S) if p["kind"] == "clash_score"], (v, res)


def test_a_point_of_microheterogeneity_counts_as_alternate_conformers():
    """SER in conformer A and PRO in conformer B at one residue number (two residues of modelgeom.residues, one label
    each): one residue with two conformers - counted as none, the all-conformer clashscore never ran for it."""
    rows = []
    for nm, el, x in (("N", "N", 0.0), ("CA", "C", 1.46), ("C", "C", 2.0), ("O", "O", 3.2), ("CB", "C", 1.9)):
        rows.append(((x, 0.0, 0.0), el, 30.0, 0.6, nm, "SER", "A", "7", False, "A"))
    rows.append(((1.9, 1.4, 0.0), "O", 30.0, 0.6, "OG", "SER", "A", "7", False, "A"))
    for nm, el, x in (("N", "N", 0.0), ("CA", "C", 1.46), ("C", "C", 2.0), ("O", "O", 3.2), ("CB", "C", 1.9)):
        rows.append(((x, 0.3, 0.3), el, 30.0, 0.4, nm, "PRO", "A", "7", False, "B"))
    m = mv._model(rows)
    assert mv.alternate_residues(m) == 1
    assert mv.alternate_residues(mv.one_conformer(m)) == 0
