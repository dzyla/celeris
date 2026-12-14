# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One definition of every per-residue problem: the report's Numbers card (modelval.report summary), its To check list
(web/modelgeom.js badResidues), the editor's problems list (modeltools.Checks) and Exemplar's fix queue (fixqueue.queue)
count each kind the same, on a real fragment in its own map with problems put in (a flipped and a twisted peptide, a cis
peptide, a Cbeta moved, a stretched bond, an eclipsed side chain, side-chain atoms deleted, a side chain out of its density).
The whole model's items (Rama-Z, rmsZ, clash score) are the same in Python and JS, and so are the limits. CPU only."""
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_modelrefine import APIX, RES, SILENT, frag, synth  # noqa: E402

from celeris import fixqueue as fq  # noqa: E402
from celeris import modelgeom as mg  # noqa: E402
from celeris import modeltools as mt  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris import modelzone as mz  # noqa: E402

JS = os.path.join(os.path.dirname(__file__), "..", "celeris", "web", "modelgeom.js")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

# the report's summary key of each kind (residues; bond / angle: outliers one by one)
SUMMARY = dict(rama="rama_outliers", ramaa="rama_allowed", rotamer="rotamer_outliers", cablam="cablam_outliers",
               cageom="cablam_ca_outliers", cbeta="cbeta_outliers", cis="cis_peptides", cispro="cis_pro", twisted="twisted_peptides",
               bond="bond_outliers", angle="angle_outliers", missing="residues_missing_atoms")


def node(code):
    out = subprocess.run(["node", "-e", f"const G = require({json.dumps(os.path.abspath(JS))}); {code}"],
                         capture_output=True, text=True, check=True, encoding="utf-8")
    return json.loads(out.stdout)


def _rot(p, o, u, th):
    u = u / np.linalg.norm(u)
    v = p - o
    return o + v * math.cos(th) + np.cross(u, v) * math.sin(th) + u[None] * (v @ u)[:, None] * (1 - math.cos(th))


def perturbed():
    """The fragment (no H), its map, and the fragment with problems put in at residues well apart."""
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    r = mg.residues(m)
    nm, ch = m.name.astype(str), m.chain.astype(str)
    names = r["name"].astype(str)

    def at(i):
        return {str(nm[k]): k for k in range(r["start"][i], r["end"][i])}
    ok = [i for i in range(1, len(names) - 2) if names[i] not in ("GLY", "PRO", "ALA") and names[i + 1] != "PRO"
          and ch[r["start"][i]] == ch[r["start"][i + 1]] and {"N", "CA", "C", "O", "CB"} <= set(at(i)) and len(at(i)) > 6]
    sites = ok[::max(1, len(ok) // 8)][:8]
    assert len(sites) == 8
    x = m.xyz.astype(np.float64).copy()
    drop = []
    for kind, i in zip(("flip", "twist", "cbeta", "bond", "chi", "missing", "shift", "cis"), sites):
        a, b = at(i), at(i + 1)
        side = [k for n_, k in a.items() if n_ not in ("N", "CA", "C", "O", "CB")]
        if kind in ("twist", "cis"):     # the chain after N(i+1) turned about C - N: omega 90 (twisted) or 0 (cis)
            rest = np.arange(r["start"][i + 1], len(x))
            rest = rest[(ch[rest] == ch[a["C"]]) & (rest != b["N"])]
            x[rest] = _rot(x[rest], x[a["C"]], x[b["N"]] - x[a["C"]], math.pi if kind == "cis" else math.pi / 2)
        elif kind == "flip":             # the peptide plane turned 180 degrees about CA(i) - CA(i+1)
            idx = [a["C"], a["O"], b["N"]]
            x[idx] = _rot(x[idx], x[a["CA"]], x[b["CA"]] - x[a["CA"]], math.pi)
        elif kind == "cbeta":
            p = np.cross(x[a["CB"]] - x[a["CA"]], x[a["N"]] - x[a["CA"]])
            x[[a["CB"]] + side] += 0.7 * p / np.linalg.norm(p)
        elif kind == "bond":
            u = x[a["C"]] - x[b["N"]]
            x[a["C"]] += 0.2 * u / np.linalg.norm(u)
        elif kind == "chi":
            x[side] = _rot(x[side], x[a["CB"]], x[a["CB"]] - x[a["CA"]], math.radians(60))
        elif kind == "shift":
            x[side] += np.array([1.6, -1.2, 0.9])
        elif kind == "missing":
            drop += side[-2:]
    m2 = mv.subset(m, np.arange(len(x)))
    m2.xyz = x.astype(m.xyz.dtype)
    if drop:
        m2 = mv.subset(m2, np.setdiff1d(np.arange(len(x)), drop))
    return m2, v, o


@pytest.fixture(scope="module")
def case():
    m, v, o = perturbed()
    rep = mv.report(v, m, APIX, o, res_a=RES, log=SILENT)
    return m, v, o, rep


def test_report_counts_are_the_problems(case):
    """The Numbers card's counts = the To check kinds (Python residue_problems, the JS port on report.json's table)."""
    _m, _v, _o, rep = case
    S, t = rep["summary"], rep["residues"]
    py = mg.problem_counts(t, S.get("q_expected"))
    for k, sk in SUMMARY.items():
        assert py[k] == S[sk], (k, py[k], S[sk])
    assert py["clash"] == int(np.sum(np.asarray(t["clashes"]) > 0))
    for k in ("rama", "cablam", "cbeta", "cis", "twisted", "bond", "rotamer", "missing"):
        assert py[k] > 0, k                             # each perturbation shows up
    if shutil.which("node"):
        js = node(f"const R = {json.dumps(t)}; console.log(JSON.stringify(G.problemCounts(G.badResidues(R, {json.dumps(S.get('q_expected'))}))));")
        assert {k: js.get(k, 0) for k in mg.PROBLEM_KINDS} == py
        one = node(f"const R = {json.dumps(t)}; const o = {{}}; for (let i = 0; i < R.key.length; i++) {{ const p = G.residueProblems(R, i, "
                   f"{json.dumps(S.get('q_expected'))}); if (p.length) o[R.key[i]] = Object.fromEntries(p.map(x => [x.kind, x.text])); }} console.log(JSON.stringify(o));")
        pyone = {str(t["key"][i]): p for i in range(len(t["key"])) if (p := mg.residue_problems(t, i, S.get("q_expected")))}
        assert {k: sorted(v) for k, v in one.items()} == {k: sorted(v) for k, v in pyone.items()}    # residue for residue
        same = sum(one[k][x] == pyone[k][x] for k in one for x in one[k])
        assert same >= 0.9 * sum(len(v) for v in one.values())       # the texts (numbers may round differently at .5)


def test_editor_and_queue_count_the_same(case):
    """modeltools.Checks (the editor's list, sub-models near edits) and fixqueue.queue list each kind as the report."""
    m, v, o, rep = case
    S, t = rep["summary"], rep["residues"]
    py = mg.problem_counts(t, S.get("q_expected"))
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.checks = mt.Checks(eng)
    tab = eng.checks.table()
    got = dict.fromkeys(mg.PROBLEM_KINDS, 0)
    for e in tab["items"]:
        for x in e["items"]:
            got[x["kind"]] += mg.problem_weight(x["kind"], x["text"])
    assert got == py
    assert tab["help"]["cablam"] and set(tab["minor"]) == set(mg.MINOR_KINDS)
    q = fq.queue(eng)
    assert {k: q["kinds"].get(k, 0) for k in mg.PROBLEM_KINDS} == py
    # every open entry gets a fix with a reason; minor-only residues are not in To fix unfiltered
    assert all(e["fixes"] and e["fixes"][0]["reason"] for e in q["to_fix"])
    assert all(any(k not in mg.MINOR_KINDS for k in e["kinds"]) for e in q["to_fix"])
    ra = fq.queue(eng, kind="ramaa")
    assert len(ra["to_fix"]) == py["ramaa"]
    # the whole model's items, measured on the editor's coordinates: the report's Rama-Z and rmsZ items
    N, _res = fq.model_numbers(eng)
    for k in ("rama_z_whole", "rama_z_helix", "rama_z_sheet", "rama_z_loop", "bond_rmsz", "angle_rmsz"):
        assert (N.get(k) is None and S.get(k) is None) or abs(N[k] - S[k]) < 0.02, (k, N.get(k), S.get(k))
    want = [x["kind"] for x in mg.model_problems(dict(S, clash_score=N["clash_score"])) if x["kind"] != "clash_score"]
    assert [x["kind"] for x in q["model"] if x["kind"] != "clash_score"] == want
    for it in q["model"]:                               # the residues named are the editor's (index and key)
        for x in it["residues"]:
            assert str(eng.checks.entry(x["r"])["key"]) == x["key"]


@needs_node
def test_model_problems_python_is_js(case):
    """Rama-Z (each sign, with the residues behind a negative one), rmsZ and clash score items: the same in both."""
    _m, _v, _o, rep = case
    t = rep["residues"]
    for S in (dict(rama_z_whole=-3.1, rama_z_whole_sd=0.3, rama_z_whole_n=120, rama_z_helix=2.6, rama_z_loop=-1.0, bond_rmsz=1.4,
                   angle_rmsz=0.8, clash_score=7.2), dict(rama_z_whole=0.4, bond_rmsz=0.5, clash_score=1.0), rep["summary"]):
        for restrained in (False, True):
            py = mg.model_problems(S, restrained, t)
            js = node(f"console.log(JSON.stringify(G.modelProblems({json.dumps(S, default=float)}, {json.dumps(restrained)}, {json.dumps(t)})));")
            assert js == json.loads(json.dumps(py))
    it = mg.model_problems(dict(rama_z_whole=-3.1), False, t)
    assert it[0]["residues"] and "negative" in it[0]["text"]
    assert "ideal" in mg.model_problems(dict(rama_z_whole=2.5))[0]["text"] and not mg.model_problems(dict(rama_z_whole=2.5))[0]["residues"]


@needs_node
def test_limits_and_kinds_are_shared():
    from celeris import restraints
    L = node("console.log(JSON.stringify({L: G.LIMITS, P: G.PROBLEMS, M: [...G.MINOR]}));")
    assert L["L"]["ROT_OUTLIER"] == restraints.ROT_OUTLIER
    for k in ("CBETA_HAND_A", "Q_BELOW", "RAMA_Z_LIMIT", "RMSZ_LIMIT", "CLASHSCORE_LIMIT", "RAMA_Z_SHOW"):
        assert L["L"][k] == getattr(mg, k), k
    assert [list(p) for p in mg.PROBLEMS] == L["P"]
    assert set(L["M"]) == set(mg.MINOR_KINDS)
    assert [list(r) for r in fq.FIX_RULES] == node("console.log(JSON.stringify(G.FIX_RULES));")
