# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Superposition in Exemplar (celeris/modelsuperpose.py: the worker's ops superpose / superpose_apply) on the CPU: a model of
two copies of a fragment, B turned 30 deg and moved 25 A (one test: a chain of two domains, the second turned 90 deg). Compare: B's ghost lies on
A (every atom), RMSD / TM-score from the Studio's engine, a deviation for each of A's residues; Move onto it: chain B on A
as one edit, Ctrl+Z exact; flexible (pdb_align): two domains each fitted, both halves of a hinged copy back where rigid
leaves the second half off; another model file and a range of a chain; without pdb_align: the sequence fit and the
refusal of sequence-free modes; the selections and an open edit refused clearly.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelsuperpose.py
"""
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import modelsuperpose as msp
from celeris import modelval as mv
from celeris import modelzone as mz
from celeris import studio_align as sa

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


def _rot(deg, axis=2):
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    R = np.eye(3)
    i, j = [k for k in range(3) if k != axis]
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


@pytest.fixture(scope="module")
def a():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    return replace(m, chain=np.array(["A"] * len(m)))


def _two(a, hinge_deg=0.0):
    X = np.asarray(a.xyz, float)
    c = X.mean(0)
    Y = (X - c) @ _rot(30).T + c + [25.0, 0.0, 0.0]
    if hinge_deg:                                 # the C-terminal half turned about its first C-alpha
        num = np.array([int(s) for s in np.asarray(a.resseq).astype(str)])
        half = num >= np.median(np.unique(num))
        p = Y[np.flatnonzero(half & (np.asarray(a.name).astype(str) == "CA"))[0]]
        Y[half] = (Y[half] - p) @ _rot(hinge_deg, 0).T + p
    b = replace(a, xyz=Y, chain=np.array(["B"] * len(a)))
    return mz.cat_models([a, b])


def _engine(m, tmp):
    v, o = synth(m)
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp)
    return eng, SimpleNamespace(data_path=str(tmp))


def _chain(eng, c):
    return np.flatnonzero(np.asarray(eng.model.chain).astype(str) == c)


def test_compare_a_copy_and_move_it_onto_the_other(a, tmp_path):
    eng, j = _engine(_two(a), tmp_path)
    out = mz._handle(None, j, eng, "superpose", {"selection": "A", "other": {"kind": "chain", "chain": "B"}})
    met = {m["name"]: m["value"] for m in out["metrics"]}
    assert met["RMSD"] < 1e-3 and out["entry"] is False and out["direction"] == "ghost"
    if sa.have_pdb_align():
        assert met["TM-score"] > 0.999
    nres = len(np.unique(eng.T.atom_res[_chain(eng, "A")]))
    assert len(out["per_residue"]) == nres and max(x["d"] for x in out["per_residue"].values()) < 1e-2
    G = np.asarray(out["ghost"]["xyz"]).reshape(-1, 3) * eng.apix + np.asarray(eng.origin)
    assert out["ghost"]["atoms"] == len(_chain(eng, "B")) and np.abs(G - eng.x[_chain(eng, "A")]).max() < 1e-2
    assert len(eng.history) == 0                 # (a comparison changes nothing)
    xb0 = eng.x[_chain(eng, "B")].copy()
    out = mz._handle(None, j, eng, "superpose_apply", {"selection": "B", "other": {"kind": "chain", "chain": "A"}})
    assert out["entry"] and len(eng.history) == 1 and out["moved_rms_a"] > 20
    assert np.abs(eng.x[_chain(eng, "B")] - eng.x[_chain(eng, "A")]).max() < 1e-2
    mz._handle(None, j, eng, "undo", {})
    assert np.abs(eng.x[_chain(eng, "B")] - xb0).max() < 1e-6
    mz._handle(None, j, eng, "redo", {})
    assert np.abs(eng.x[_chain(eng, "B")] - eng.x[_chain(eng, "A")]).max() < 1e-2


def _two_domains(a):
    """One chain of two copies of the fragment side by side (numbered 1.. and 101..): two domains of 45 residues."""
    X = np.asarray(a.xyz, float)
    d2 = replace(a, xyz=X + [0.0, 22.0, 0.0],
                 resseq=np.array([str(int(s) + 100) for s in np.asarray(a.resseq).astype(str)]))
    return mz.cat_models([a, d2])


def test_flexible_fit_moves_each_domain(a, tmp_path):
    if not sa.have_pdb_align():
        pytest.skip("flexible fits need pdb_align")
    eng, j = _engine(_two(_two_domains(a), hinge_deg=90.0), tmp_path)   # (35 deg: pdb_align finds no hinge)
    base = eng.x[_chain(eng, "A")].copy()
    rigid = msp.run(None, j, eng, {"selection": "B", "other": {"kind": "chain", "chain": "A"}, "mode": "sequence"}, apply=True)
    d_rigid = np.linalg.norm(eng.x[_chain(eng, "B")] - base, axis=1)
    mz._handle(None, j, eng, "undo", {})
    flex = msp.run(None, j, eng, {"selection": "B", "other": {"kind": "chain", "chain": "A"}, "mode": "flexible"}, apply=True)
    d_flex = np.linalg.norm(eng.x[_chain(eng, "B")] - base, axis=1)
    assert len(flex["domains"]) >= 2, flex["notes"]
    assert np.median(d_flex) < 0.5 and np.percentile(d_flex, 90) < 1.5, (np.median(d_flex), np.percentile(d_flex, 90))
    assert np.percentile(d_rigid, 90) > 2.0 and np.mean(d_flex) < 0.5 * np.mean(d_rigid)
    assert rigid["entry"] and any("flexible" in n for n in flex["notes"])


def test_another_model_file_and_a_range(a, tmp_path):
    eng, j = _engine(_two(a), tmp_path)
    ref = os.path.join(str(tmp_path), "ref.cif")
    mv.write_cif(ref, replace(a, chain=np.array(["X"] * len(a))), name="ref")
    prj = SimpleNamespace(root=str(tmp_path))
    nums = sorted({int(s) for s in np.asarray(a.resseq).astype(str)})
    lo, hi = nums[2], nums[-3]
    out = msp.run(prj, j, eng, {"selection": f"B:{lo}-{hi}", "other": {"kind": "file", "path": "ref.cif"}}, apply=True)
    rows = _chain(eng, "B")
    num = np.array([int(s) for s in np.asarray(eng.model.resseq).astype(str)[rows]])
    inside = (num >= lo) & (num <= hi)
    A = np.asarray(a.xyz, float)
    assert np.abs(eng.x[rows][inside] - A[inside]).max() < 1e-2      # the range on the file's model
    assert out["selection"] == [f"B:{lo}-{hi}"] and out["other"] == "ref.cif"
    with pytest.raises(ValueError, match="no model file"):
        msp.run(prj, j, eng, {"selection": "A", "other": {"kind": "file", "path": "none.cif"}})


def test_without_pdb_align_the_sequence_fit(a, tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "have_pdb_align", lambda: False)
    sa._cache.clear()
    eng, j = _engine(_two(a), tmp_path)
    out = msp.run(None, j, eng, {"selection": "A", "other": {"kind": "chain", "chain": "B"}})
    assert [m["name"] for m in out["metrics"]] == ["RMSD"] and out["metrics"][0]["value"] < 1e-3
    assert out["engine"]["name"] == "superpose" and "pdb_align" in out["engine"]["note"]
    with pytest.raises(ValueError, match="needs pdb_align"):
        msp.run(None, j, eng, {"selection": "A", "other": {"kind": "chain", "chain": "B"}, "mode": "structure"})
    sa._cache.clear()


def test_refusals(a, tmp_path):
    eng, j = _engine(_two(a), tmp_path)
    with pytest.raises(ValueError, match="name the chain"):
        msp.run(None, j, eng, {"selection": "A", "other": {"kind": "chain"}})
    with pytest.raises(ValueError, match="same chain"):
        msp.run(None, j, eng, {"selection": "A", "other": {"kind": "chain", "chain": "A"}})
    with pytest.raises(ValueError, match="mode"):
        msp.run(None, j, eng, {"selection": "A", "other": {"kind": "chain", "chain": "B"}, "mode": "magic"})
    with pytest.raises(ValueError, match="not a PDB id"):
        msp.run(None, j, eng, {"selection": "A", "other": {"kind": "pdb", "id": "nope!"}})
    eng.pending = {"what": "an open edit"}
    with pytest.raises(ValueError, match="accept or reject"):
        msp.run(None, j, eng, {"selection": "B", "other": {"kind": "chain", "chain": "A"}}, apply=True)
    eng.pending = None
    # a residue list (Exemplar's selection) becomes one chain range
    rr = sorted(set(eng.T.atom_res[_chain(eng, "A")].tolist()))[3:9]
    assert msp._sel_list(eng, rr) == [f"A:{eng._res_key(rr[0])[1]}-{eng._res_key(rr[-1])[1]}"]


def test_move_onto_moves_only_the_picked_residues(a, tmp_path):
    """A selection of residue indices with a gap (a domain of two segments, a pick): the aligner is given the chain range
    that spans them, but only the picked residues' atoms move - the residues between them stay where they were."""
    eng, j = _engine(_two(a), tmp_path)
    res_b = sorted(set(eng.T.atom_res[_chain(eng, "B")].tolist()))
    picked = res_b[:6] + res_b[-6:]
    between = np.flatnonzero(np.isin(eng.T.atom_res, res_b[6:-6]))
    moved = np.flatnonzero(np.isin(eng.T.atom_res, picked))
    x0 = eng.x.copy()
    out = msp.run(None, j, eng, {"selection": picked, "other": {"kind": "chain", "chain": "A"}}, apply=True)
    assert out["entry"] and sorted(out["atoms"]) == moved.tolist()
    assert np.abs(eng.x[between] - x0[between]).max() == 0.0
    assert np.linalg.norm(eng.x[moved] - x0[moved], axis=1).min() > 1.0


def test_ranges_with_negative_residue_numbers():
    """A chain range whose bounds are negative (a tag numbered -5..0, as many deposited models have it): the range the
    editor sends for a selection there ("A:-5-4") and an all-negative one are read, not refused by int("5-4")."""
    from celeris import superpose as sp
    nums = [str(k) for k in range(-5, 20)] + ["20A"]
    m = SimpleNamespace(chain=np.array(["A"] * len(nums)), resseq=np.array(nums))
    sel = lambda s: [nums[i] for i in sp.rows_of(m, s)]      # noqa: E731
    assert sel("A:-5-4") == [str(k) for k in range(-5, 5)]
    assert sel("A:-10--3") == ["-5", "-4", "-3"]
    assert sel("A:17-") == ["17", "18", "19", "20A"] and sel("A:3-5") == ["3", "4", "5"]
    assert sel("A:-3") == ["-3"] and sel("A") == nums
    eng = SimpleNamespace(nres=len(nums), _res_key=lambda r: ("A", nums[r], "ALA"))
    assert sel(msp._sel_list(eng, list(range(0, 10)))[0]) == [str(k) for k in range(-5, 5)]
    with pytest.raises(ValueError, match="residue range"):
        sp.rows_of(m, "A:x-3")
