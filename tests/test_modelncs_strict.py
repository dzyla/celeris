# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Strict NCS copy matching (modelncs.compare / find) and the user's own groups, on copies of a real fragment (45 residues)
with known differences, on the CPU in seconds:

    - exact copies and a point mutant are one group; a copy with a residue range left unmodelled (a chain break) too;
    - a copy with four consecutive residues changed (a different CDR: identity 0.91 - two of them in 45 would still
      read 0.96) is not a copy: "4 differences in 10 residues", listed as a similar chain with the reason;
    - a copy with the same sequence but another structure in half its residues is not a copy;
    - the global alignment pairs a renumbered copy with the right residues;
    - the user's groups (ncs_set): a chain split out stays out, a similar chain joined comes in, [] is automatic again;
      the groups are kept in the edit folder and the model file's NCS (from_file: the page before the editor) reads them.
The real cases (1HZH + Herceptin Fabs, CDR-H3 variants, 6CVM, 6KFH) are scripts/ncs_eval.py's.

    pytest -q tests/test_modelncs_strict.py
"""
import json
import os

import numpy as np

from celeris import modelncs as mn
from celeris import modelval as mv

DATA = os.path.join(os.path.dirname(__file__), "data")


def frag():
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    return mv.subset(m, np.flatnonzero(~np.isin(m.element.astype(str), ("H", "D"))))


def copy(m, name, shift, mutate=(), drop=(), scramble=None, renumber=0):
    y = mv.subset(m, np.flatnonzero(~np.isin(m.resseq.astype(str), [str(n) for n in drop])))
    y.xyz = np.asarray(y.xyz, float) + shift
    y.chain = np.full(len(y), name).astype(str)
    if mutate:
        rn = y.resname.astype(object)
        hit = np.isin(y.resseq.astype(str), [str(n) for n in mutate])
        rn[hit] = np.where(rn[hit] == "GLY", "ALA", "GLY")
        y.resname = rn.astype(str)
    if scramble is not None:
        hit = np.isin(y.resseq.astype(str), [str(n) for n in scramble])
        y.xyz[hit] += np.random.default_rng(1).normal(scale=3.0, size=(hit.sum(), 3))
    if renumber:
        y.resseq = np.array([str(int(r) + renumber) for r in y.resseq.astype(int)])
    return y


def cat(parts):
    return mv.Model(*[np.concatenate([getattr(p, f) for p in parts]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het", "altloc")])


class Eng:
    def __init__(self, m, edit_path=None):
        self.model, self.x = m, np.asarray(m.xyz, float)
        self.topo, self.ncs, self.edit_path = ("test", id(self)), None, edit_path
        self.origin, self.apix = np.zeros(3), 1.0


def nums(m):
    r = m.resseq.astype(str)
    return [int(x) for x in dict.fromkeys(r[m.name.astype(str) == "CA"])]


def test_copies_and_not_copies(tmp_path):
    B = frag()
    n = nums(B)
    mid = n[len(n) // 2]
    parts = [copy(B, "B", 0), copy(B, "C", (40, 0, 0)), copy(B, "D", (0, 40, 0), mutate=range(mid, mid + 4)),
             copy(B, "E", (0, 0, 40), mutate=[n[5]]), copy(B, "F", (40, 40, 0), drop=n[10:14]),
             copy(B, "G", (40, 0, 40), scramble=n[::2] + n[1::4]), copy(B, "H", (0, 40, 40), renumber=100)]
    N = mn.find(Eng(cat(parts)))
    groups = [g["chains"] for g in N["groups"]]
    assert groups == [["B", "C", "E", "F", "H"]], groups
    g = N["groups"][0]
    assert g["members"]["E"]["differences"] == 1 and g["members"]["F"]["differences"] == 0
    assert g["members"]["H"]["by"] == "alignment" and g["members"]["H"]["identity"] == 1.0
    near = {x["chain"]: x for x in g["near"]}
    assert near["D"]["worst"] == 4 and "differences in 10 residues" in near["D"]["why"] and near["D"]["identity"] > 0.9
    assert "other structure" in near["G"]["why"]
    # a plain rule (residues by number >= 0.9 the same) puts D and G in the group
    ch = mn._chains(Eng(cat(parts)))
    same = sum(a == b for a, b in zip(ch["B"]["name"], ch["D"]["name"]))
    assert same / len(ch["B"]["name"]) >= 0.9


def test_user_groups(tmp_path):
    B = frag()
    n = nums(B)
    parts = [copy(B, "B", 0), copy(B, "C", (40, 0, 0)), copy(B, "D", (0, 40, 0), mutate=range(n[20], n[20] + 4))]
    eng = Eng(cat(parts), str(tmp_path))
    assert [g["chains"] for g in mn.ncs_of(eng)["groups"]] == [["B", "C"]]
    out = mn.handle(eng, "ncs_set", dict(groups=[["B"], ["C"]]))["ncs"]
    assert out["groups"] == [] and out["user"] == [["B"], ["C"]]
    out = mn.handle(eng, "ncs_set", dict(groups=[["B", "C", "D"]]))["ncs"]
    assert [g["chains"] for g in out["groups"]] == [["B", "C", "D"]] and out["groups"][0]["user"]
    assert out["groups"][0]["members"]["D"]["worst"] == 4               # (the numbers stay: joined by hand)
    with open(os.path.join(tmp_path, mn.USER_FILE), encoding="utf-8") as f:
        assert json.load(f)["groups"] == [["B", "C", "D"]]
    p = str(tmp_path / "m.cif")
    mv.write_cif(p, cat(parts))
    fo = mn.from_file(p, [0, 0, 0], 1.0, str(tmp_path))["ncs"]
    assert [g["chains"] for g in fo["groups"]] == [["B", "C", "D"]]
    out = mn.handle(eng, "ncs_set", dict(groups=[]))["ncs"]
    assert [g["chains"] for g in out["groups"]] == [["B", "C"]] and not os.path.exists(os.path.join(tmp_path, mn.USER_FILE))
    assert [g["chains"] for g in mn.from_file(p, [0, 0, 0], 1.0, str(tmp_path))["ncs"]["groups"]] == [["B", "C"]]


def test_alignment():
    pairs = mn.align("ACDEFGHIKL", "ACDGHIKLMN")
    assert pairs[:3] == [(0, 0), (1, 1), (2, 2)] and (5, 3) in pairs and (9, 7) in pairs
    assert mn.align("", "AC") == []
