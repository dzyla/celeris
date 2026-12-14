# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Deleting a residue range, a selection and whole chains in the model editor (modelbuild.delete_residues /
delete_chains through modelzone's worker op delete_residues; Exemplar's Build tab and the Refine model page's Edit tab),
on a small real fragment and a two-chain copy of it in their synthetic maps, on the CPU: each deletion is ONE splice
history entry; no peptide bond across a deleted range; undo / redo / state.json replay / versions exact; the live CC_mask
(incremental model map) equals a whole recompute; the problems list, NCS and the user's restraints follow; a residue
added at the new chain end links to it; the saved job (Save as job) holds exactly the model as edited.

    CELERIS_DEVICE=cpu pytest -q tests/test_model_delete.py
"""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import modelbuild as mb
from celeris import modelncs as mn
from celeris import modelstats as ms
from celeris import modelval as mv
from celeris import modelzone as mz

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


def _heavy(m):
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


@pytest.fixture(scope="module")
def pair():
    """The fragment (chain B), a copy of it as chain C (turned 90 degrees, moved 30 A) and a water of chain C."""
    m = _heavy(frag("protein"))
    c = m.xyz.mean(0)
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    y = replace(mv.subset(m, np.arange(len(m))), xyz=(m.xyz - c) @ R.T + c + [30.0, 0.0, 0.0],
                chain=np.full(len(m), "C", dtype=m.chain.dtype))
    ca = np.flatnonzero(y.name.astype(str) == "CA")[3]
    w = mv.Model(xyz=y.xyz[ca][None] + [0.0, 0.0, 6.0], element=np.array(["O"]), b=np.array([30.0]), occ=np.ones(1),
                 name=np.array(["O"]), resname=np.array(["HOH"]), chain=np.array(["C"]), resseq=np.array(["900"]),
                 het=np.array([True]))
    both = mz.cat_models([m, y, w])
    v, o = synth(both)
    return both, v, o


def engine(case, tmp=None):
    m, v, o = case
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.on_change = lambda old, new: eng.cc.update(old, new) if eng.cc is not None else None
    if tmp is not None:
        eng.edit_path = str(tmp)
    ms.live(eng, [0])                                              # (the live numbers' incremental model map made)
    return eng


def snapshot(eng):
    m = eng.edited_model(np.float64)
    return (len(m), m.xyz.copy(), m.name.astype(str).copy(), m.resname.astype(str).copy(), m.b.copy(),
            m.chain.astype(str).copy(), m.resseq.astype(str).copy())


def same(a, b):
    return a[0] == b[0] and all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:]))


def chains_of(eng):
    return sorted(set(np.asarray(eng.model.chain).astype(str).tolist()))


def peptide_pairs(eng):
    """(chain, number of the residue with the C, number with the N) of every peptide link of the restraints."""
    rk = eng.T.atom_res
    out = set()
    for q in eng.T.omega:
        a, b = int(rk[q[1]]), int(rk[q[2]])
        s, t = eng.res_start[a], eng.res_start[b]
        out.add((str(eng.model.chain[s]), str(eng.model.resseq[s]), str(eng.model.resseq[t])))
    return out


def handler(eng, tmp):
    j = SimpleNamespace(data_path=str(tmp))
    return lambda op, **q: mz._handle(None, j, eng, op, q)


def test_range_is_one_edit_without_a_bond_across(pair, tmp_path):
    eng = engine(pair, tmp_path)
    s0 = snapshot(eng)
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    rB = np.flatnonzero(ch == "B")
    r1, r2 = int(rB[4]), int(rB[8])
    num = lambda r: str(eng.model.resseq[eng.res_start[r]])        # noqa: E731
    before, after = num(r1 - 1), num(r2 + 1)
    assert ("B", before, num(r1)) in peptide_pairs(eng)
    h = handler(eng, tmp_path)
    out = h("delete_residues", range=[r2, r1])                     # (either order)
    assert out["edits"] == 1 and len(eng.history) == 1 and eng.history[0]["kind"] == "splice"
    assert out["deleted"]["residues"] == 5 and "B" in out["what"]
    assert not any(p[1] == before and p[2] == after for p in peptide_pairs(eng))   # no bond across the gap
    # the live CC equals a whole recompute (the incremental model map took the five residues out)
    assert abs(eng.cc.cc() - ms.ModelCC(eng).cc()) < 1e-5
    s1 = snapshot(eng)
    assert s1[0] < s0[0]
    eng.undo()
    assert same(snapshot(eng), s0) and abs(eng.cc.cc() - ms.ModelCC(eng).cc()) < 1e-5
    eng.redo()
    assert same(snapshot(eng), s1)
    st = json.loads(json.dumps(eng.state()))
    e2 = engine(pair, tmp_path)
    e2.restore(st)
    assert same(snapshot(e2), s1) and len(e2.history) == 1
    with pytest.raises(ValueError, match="one chain"):
        mb.range_residues(eng, int(rB[2]), int(np.flatnonzero(np.asarray(eng.model.chain).astype(str)[eng.res_start] == "C")[2]))


def test_selection_over_two_chains_is_one_edit(pair, tmp_path):
    eng = engine(pair, tmp_path)
    s0 = snapshot(eng)
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    rB, rC = np.flatnonzero(ch == "B"), np.flatnonzero(ch == "C")
    sel = [int(rB[2]), int(rB[3]), int(rC[6]), int(rC[7]), int(rC[10])]
    gone = {(str(eng.model.chain[eng.res_start[r]]), str(eng.model.resseq[eng.res_start[r]])) for r in sel}
    h = handler(eng, tmp_path)
    out = h("delete_residues", residues=sel)
    assert len(eng.history) == 1 and out["deleted"]["residues"] == 5
    left = {(str(c), str(n)) for c, n in zip(eng.model.chain, eng.model.resseq)}
    assert not (gone & left)
    assert abs(eng.cc.cc() - ms.ModelCC(eng).cc()) < 1e-5
    h("undo")
    assert same(snapshot(eng), s0)


def test_chain_delete_follows_through(pair, tmp_path):
    """A whole chain (with its water): one edit; the problems list has no residue of it, NCS has no copy left, a user
    restraint to it waits ("missing") while the rest refines; a version and its restore, undo / redo / replay exact; a
    residue added at an end after it links to the chain."""
    eng = engine(pair, tmp_path)
    h = handler(eng, tmp_path)
    h("problems")
    s0 = snapshot(eng)
    assert len(mn.find(eng)["groups"]) == 1
    v0 = mz.save_version(eng, "before")
    aB = int(np.flatnonzero((eng.model.chain.astype(str) == "B") & (eng.model.name.astype(str) == "CA"))[5])
    aC = int(np.flatnonzero((eng.model.chain.astype(str) == "C") & (eng.model.name.astype(str) == "CA"))[5])
    eng.restr.add(eng, aB, aC)
    out = h("delete_residues", chains="C")
    assert len(eng.history) == 1 and chains_of(eng) == ["B"] and "chain C" in out["what"]
    assert not any(eng.model.resname.astype(str) == "HOH")
    assert not any(str(k).startswith("C:") for k in eng.checks.rkey)
    assert eng.checks.now == eng.checks._compute(np.arange(eng.nres), eng.x)[0]
    assert mn.ncs_of(eng)["groups"] == []
    assert abs(eng.cc.cc() - ms.ModelCC(eng).cc()) < 1e-5
    pr = eng.restr.pairs(eng)
    assert len(pr) == 1 and pr[0][1] is None                       # waits: its atom is gone
    r = eng.nres // 2
    eng.refine([r], None, 8.0)                                     # the zone's energy without the missing restraint
    eng.accept()
    s1 = snapshot(eng)
    st = json.loads(json.dumps(eng.state()))
    e2 = engine(pair, tmp_path)
    e2.restore(st)
    assert same(snapshot(e2), s1)
    eng.undo()
    eng.undo()
    assert same(snapshot(eng), s0) and chains_of(eng) == ["B", "C"]
    assert len(mn.ncs_of(eng)["groups"]) == 1
    eng.redo()
    eng.redo()
    assert same(snapshot(eng), s1)
    mz.restore_version(eng, v0["id"])
    assert same(snapshot(eng), s0)
    eng.undo()
    assert same(snapshot(eng), s1)
    # building back: delete the last three residues of B, then add one at the new C terminus: it links
    rB = np.arange(eng.nres)
    last = int(rB[-1])
    h("delete_residues", range=[last - 2, last])
    end = eng.nres - 1
    assert mb.terminus(eng, end) == 1
    d = mb.add_terminal(eng, end, +1)
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"])
    eng.accept()
    rn = int(d["residue"])
    num = lambda r: str(eng.model.resseq[eng.res_start[r]])        # noqa: E731
    assert ("B", num(rn - 1), num(rn)) in peptide_pairs(eng)
    with pytest.raises(ValueError, match="every atom"):
        mb.delete_chains(eng, "B")
    with pytest.raises(ValueError, match="no chain"):
        mb.delete_chains(eng, "Z")


def test_saved_job_holds_the_model_without_the_chain(pair, tmp_path):
    """Save as job after a chain delete: the new RefineModel job's model is the edited one atom for atom (edited_result),
    and an editor opened on it starts from it."""
    from celeris import jobs
    from celeris.project import Project
    from test_modelrefine import _map_job
    m, v, o = pair
    p = Project(str(tmp_path / "prj"))
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), y)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False, build_side_chains=False))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    j = p.job(j.id)
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    out = mz._handle(p, j, eng, "delete_residues", {"chains": "C"})
    assert out["edits"] == 1
    want = eng.edited_model(np.float64)
    nj = mz.save_as_job(p, j, eng, "no C")
    jobs.registry()["RefineModel"].run(p, p.job(nj.id), log=SILENT)
    nj = p.job(nj.id)
    got = mv.read_model(nj.find("fitted.cif"))
    assert len(got) == len(want) and sorted(set(got.chain.astype(str))) == ["B"]
    assert np.allclose(np.asarray(got.xyz, float), want.xyz, atol=2e-3)
    e2 = mz.open_engine(p, nj, device=torch.device("cpu"), log=SILENT)
    assert e2.T.n == len(want) and not e2.history
