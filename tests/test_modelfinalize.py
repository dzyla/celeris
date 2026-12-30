# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Finalize (modelfinalize.py; RefineModel `finalize`): model_consistency lists residues whose atoms do not match their
name (a proline with backbone and CB only under an Ala trace, a Lys cut at CB, an Ala with a Lys side chain); a model
that matches its names is returned atom for atom; a trace with every side chain cut and every residue named Pro is
named and built again from the map (identity from the density alone, a sequence when given) on a small real fragment in
a synthetic map.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelfinalize.py
"""
import numpy as np
import pytest
import torch

from celeris import modelfinalize as mf
from celeris import modelgeom as mg
from celeris import modelval as mv
from celeris import sidechains as sc
from celeris.modelfit import lowpass

from test_modelrefine import APIX, RES, frag

torch.set_num_threads(2)


def heavy(m):
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


def renamed(m, names):
    """m with residue k named names[k] (atoms untouched)."""
    r = mg.residues(m)
    out = mv.subset(m, np.arange(len(m)))
    rn = out.resname.astype(str).copy()
    for k, nm in names.items():
        rn[r["start"][k]:r["end"][k]] = nm
    out.resname = rn
    return out


@pytest.fixture(scope="module")
def case():
    m = heavy(frag("protein"))
    n = int((np.ptp(m.xyz, axis=0).max() + 32) / APIX) // 2 * 2
    o = m.xyz.mean(0) - (n // 2) * APIX
    vol = lowpass(mv.model_map(m, n, APIX, o), APIX, RES).cpu().numpy()
    return m, vol, o


def test_consistency_kinds(case):
    m, _v, _o = case
    assert model_ok(m)
    t = sc.truncate(m, "cb")
    c = mf.model_consistency(t)
    r = mg.residues(m)
    n_side = int(np.sum(~np.isin(r["name"].astype(str), ("GLY", "ALA"))))
    assert c["counts"].get("stub", 0) + c["counts"].get("pro_open", 0) == n_side
    # an Ala trace named Pro: backbone + CB, no ring
    ala = renamed(t, {0: "PRO"})
    assert any(d["name"] == "PRO" and d["kind"] == "pro_open" for d in mf.model_consistency(ala)["rows"])
    # Ala labelled over a Lys's atoms
    k = int(np.flatnonzero(r["name"].astype(str) == "LYS")[0]) if (r["name"].astype(str) == "LYS").any() else None
    if k is not None:
        f = mf.model_consistency(renamed(m, {k: "ALA"}))
        assert any(d["kind"] == "foreign" for d in f["rows"])


def model_ok(m):
    c = mf.model_consistency(m)
    return c["residues"] > 5


def test_consistent_model_is_returned_atom_for_atom(case):
    m, vol, o = case
    out = mf.finalize(m, vol, APIX, o, RES, log=lambda *a: None, work_device="cpu")
    assert not out["before"]["rows"] or out["summary"]["rebuilt"] == 0
    a, b = out["model"], m
    assert out["model"] is m or (np.array_equal(out["model"].xyz, m.xyz)
                                 and list(out["model"].name) == list(m.name) and list(out["model"].resname) == list(m.resname))


def test_unk_residues_are_decided(case):
    m, vol, o = case
    r = mg.residues(m)
    unk = renamed(sc.truncate(m, "cb"), {k: "UNK" for k in range(len(r["name"]))})
    out = mf.finalize(unk, vol, APIX, o, RES, max_res=0.5, log=lambda *a: None, work_device="cpu")
    assert out["summary"]["inconsistent_before"] >= 0 and out["summary"]["left_unk"] > 0   # (no side chain built: UNK stays)


def test_unbuilt_stub_is_named_by_its_atoms(case):
    m, vol, o = case
    r = mg.residues(m)
    true = r["name"].astype(str)
    pro = renamed(sc.truncate(m, "cb"), {k: "LYS" for k in range(len(true)) if true[k] not in ("GLY", "ALA")})
    out = mf.finalize(pro, vol, APIX, o, RES, max_res=0.5, log=lambda *a: None, work_device="cpu")   # nothing built
    names = set(mg.residues(out["model"])["name"].astype(str))
    assert "LYS" not in names or not [d for d in out["after"]["rows"] if d["name"] == "LYS"]
    assert out["summary"]["left_inconsistent"] == 0


# ------------------------------------------------------------------------------- residues finalize must not change
def rows_of(m, num):
    return np.flatnonzero(m.resseq.astype(str) == str(num))


def with_atoms(m, num, names, elements, near, step=1.5):
    """m with atoms `names` added after the last atom of residue `num`, placed in a row from atom `near`."""
    rows = rows_of(m, num)
    src = int(rows[list(m.name.astype(str)[rows]).index(near)])
    end = int(rows[-1]) + 1
    out = mv.subset(m, np.concatenate([np.arange(end), np.full(len(names), src), np.arange(end, len(m))]))
    nm, el = list(out.name.astype(str)), list(out.element.astype(str))
    nm[end:end + len(names)], el[end:end + len(names)] = list(names), list(elements)
    out.name, out.element = np.array(nm), np.array(el)
    out.xyz[end:end + len(names)] += step * np.arange(1, len(names) + 1)[:, None] * np.array([0.6, 0.6, 0.5])
    return out


def without(m, num, names):
    return mv.subset(m, np.flatnonzero(~((m.resseq.astype(str) == str(num)) & np.isin(m.name.astype(str), names))))


def atoms_of(m, num):
    r = rows_of(m, num)
    return str(m.resname[r[0]]), set(m.name.astype(str)[r])


def spy(monkeypatch):
    asked = []
    monkeypatch.setattr(mf, "call_types", lambda model, vol, apix, origin, res, keys, *a, **k: asked.append(set(keys)) or {})
    return asked


def test_modified_residues_are_kept(case, monkeypatch):
    """A phosphoserine (SEP) is compared with its own library entry, not with serine: a complete one is consistent and
    finalize leaves the model as it is; one without its whole phosphate is kept, atoms and name, while another residue
    is finalized. finalize had stripped the phosphate and named the residue ALA."""
    m, vol, o = case
    sep = renamed(with_atoms(m, 85, ("P", "O1P", "O2P", "O3P"), ("P", "O", "O", "O"), "OG"),
                  {k: "SEP" for k in [int(np.flatnonzero(mg.residues(m)["num"].astype(str) == "85")[0])]})
    assert atoms_of(sep, 85) == ("SEP", {"N", "CA", "C", "O", "CB", "OG", "P", "O1P", "O2P", "O3P"})
    assert not [d for d in mf.model_consistency(sep)["rows"] if d["num"] == "85"]
    ser = renamed(sep, {int(np.flatnonzero(mg.residues(m)["num"].astype(str) == "85")[0]): "SER"})
    assert [d["kind"] for d in mf.model_consistency(ser)["rows"] if d["num"] == "85"] == ["foreign"]
    asked = spy(monkeypatch)
    out = mf.finalize(sep, vol, APIX, o, RES, log=lambda *a: None, work_device="cpu")
    assert out["model"] is sep and not asked and out["summary"]["clean"]
    part = without(without(sep, 85, ["O3P"]), 68, ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"])     # PHE 68: a stub
    out = mf.finalize(part, vol, APIX, o, RES, max_res=0.5, log=lambda *a: None, work_device="cpu")
    assert atoms_of(out["model"], 85) == atoms_of(part, 85)
    assert atoms_of(out["model"], 68) == ("ALA", {"N", "CA", "C", "O", "CB"})                       # (finalized)


def test_alanine_runs_are_called_only_when_their_identity_is_unknown(case, monkeypatch):
    """Five alanines in a row in a chain of other types are alanines: the model is consistent and comes back as it
    is, nothing called from the map. In a poly-Ala trace (ALA and GLY only) the runs are called without a sequence, and
    left as they are where the sequence says alanine. finalize had called every run of five."""
    m, vol, o = case
    r = mg.residues(m)
    nums = r["num"].astype(str)
    true = r["name"].astype(str)
    run = [k for k in range(len(nums)) if 96 <= int(nums[k]) <= 100]
    five = m
    for k in run:
        five = without(five, nums[k], [a for a in mg.HEAVY[true[k]] if a not in ("N", "CA", "C", "O", "CB")])
    five = renamed(five, {k: "ALA" for k in run})
    asked = spy(monkeypatch)
    out = mf.finalize(five, vol, APIX, o, RES, log=lambda *a: None, work_device="cpu")
    assert out["model"] is five and not asked
    assert out["summary"]["unresolved"] == 0 and out["summary"]["clean"]          # (the clean return has every key)
    trace = renamed(sc.truncate(m, "cb"), {k: "ALA" for k in range(len(true)) if true[k] != "GLY"})
    out = mf.finalize(trace, vol, APIX, o, RES, log=lambda *a: None, work_device="cpu")
    assert asked and {("B", nums[k]) for k in run} <= asked[-1]
    n_asked = len(asked)
    seq = ["G"] * int(mg.resnum_int(nums).max())
    for q, t in zip(mg.resnum_int(nums), true):
        seq[q - 1] = "G" if t == "GLY" else "A"
    out = mf.finalize(trace, vol, APIX, o, RES, sequence=">B\n" + "".join(seq), log=lambda *a: None, work_device="cpu")
    assert len(asked) == n_asked and out["model"] is trace


def test_side_chains_are_kept_when_main_chain_atoms_are_missing(case):
    """A Lys without its carbonyl O (kind backbone), a C-terminal Ser with OT1 / OT2 and a Lys without NZ (partial, not
    built: the local resolution is coarser than max_res) keep every side-chain atom and their names; a Gly with a CB
    keeps it (named by its atoms). finalize had cut them to CB and named them ALA, and taken the Gly's CB."""
    m, vol, o = case
    x = without(m, 76, ["O"])
    x = without(x, 87, ["NZ"])
    rows = rows_of(x, 105)
    nm = x.name.astype(str).copy()
    nm[rows[nm[rows] == "O"]] = "OT1"
    x.name = nm
    x = with_atoms(x, 105, ("OT2",), ("O",), "OT1", step=1.0)
    x = with_atoms(x, 66, ("CB",), ("C",), "CA")
    kinds = {d["num"]: d["kind"] for d in mf.model_consistency(x)["rows"]}
    assert kinds == {"66": "foreign", "76": "backbone", "87": "partial"}, kinds
    out = mf.finalize(x, vol, APIX, o, RES, max_res=0.5, log=lambda *a: None, work_device="cpu")
    assert atoms_of(out["model"], 76) == ("LYS", {"N", "CA", "C", "CB", "CG", "CD", "CE", "NZ"})
    assert atoms_of(out["model"], 87) == ("LYS", {"N", "CA", "C", "O", "CB", "CG", "CD", "CE"})
    assert atoms_of(out["model"], 105) == ("SER", {"N", "CA", "C", "OT1", "OT2", "CB", "OG"})     # (not decided: as it is)
    assert "CB" in atoms_of(out["model"], 66)[1]
    row = next(t for t in out["table"] if t["num"] == "87")
    assert row["action"] == "left inconsistent" and "kept" in row["reason"]


def test_the_module_text_describes_the_score_the_code_computes():
    """The module text said the type call scores "the log-likelihood ratio of its side-chain atoms sitting in density
    ... scaled by `SIDE_LEVEL`": no such constant or score exists; the score is the Fisher z of the patch correlation
    times the patch's independent cells (_score, _patch_cc). Every constant the text names in backticks is the module's."""
    import re
    text = mf.__doc__ + mf.call_types.__doc__
    assert "log-likelihood ratio" not in text and "Fisher z" in mf.__doc__
    named = set(re.findall(r"`([A-Z][A-Z0-9_]+)`", text))
    assert {"PATCH_A", "BLUR"} <= named and all(hasattr(mf, n) for n in named), named
    for fn in re.findall(r"`(_[a-z_]+|[a-z_]+)`", mf.__doc__):
        assert hasattr(mf, fn) or fn in ("finalize", "partial", "stub", "foreign", "pro_open", "backbone", "ca_only",
                                         "side_chain_max_res_a", "build_side_chains", "truncated by choice"), fn
    cc = 0.5
    assert abs(mf._score(cc, 3.0) - (4 / 3 * np.pi * mf.PATCH_A ** 3 / 27.0) * np.arctanh(cc)) < 1e-9
