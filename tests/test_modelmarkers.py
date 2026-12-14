# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Validation markers for the model view (modelmarkers.py): Ramachandran classes and cis peptides as modelgeom finds them,
atom indices into the trace's heavy atoms, and a side chain turned to an eclipsed chi1 marked as a rotamer outlier. CPU.

    pytest -q tests/test_modelmarkers.py
"""
import json
import os
import subprocess
import types
from dataclasses import replace

import numpy as np

from celeris import modelgeom as mg
from celeris import modelmarkers as mm
from celeris import modelval as mv

DATA = os.path.join(os.path.dirname(__file__), "data")


def _heavy(m):
    return mv.subset(m, ~np.isin(np.asarray(m.element).astype(str), ("H", "D")))


def _turn(m, res_index, deg):
    """Side chain atoms beyond CB of one residue turned about its CA-CB axis (chi1 + deg)."""
    r = mg.residues(m)
    nm = m.name.astype(str)
    at = np.flatnonzero(r["atom_res"] == res_index)
    ca, cb = (at[nm[at] == "CA"][0], at[nm[at] == "CB"][0])
    move = [a for a in at if nm[a] not in ("N", "CA", "C", "O", "CB", "OXT")]
    x = np.array(m.xyz, float)
    k = (x[cb] - x[ca]) / np.linalg.norm(x[cb] - x[ca])
    t = np.radians(deg)
    for a in move:
        v = x[a] - x[cb]
        x[a] = x[cb] + v * np.cos(t) + np.cross(k, v) * np.sin(t) + k * np.dot(k, v) * (1 - np.cos(t))
    return replace(m, xyz=x)


def test_markers_follow_geometry_and_flag_a_turned_side_chain():
    m = _heavy(mv.read_model(os.path.join(DATA, "frag_protein.pdb")))
    d = mm.markers(m)
    g = mg.geometry(m)
    assert d["n_atoms"] == len(m.xyz) and "rotamer_error" not in d
    assert sorted(x["key"] for x in d["rama"]) == sorted(str(k) for k, c in zip(g["key"], g["rama"]) if c in (0, 1))
    assert len(d["cis"]) == int(np.sum(g["cis"][:-1] > 0))
    for x in d["rama"]:
        assert m.name.astype(str)[x["atom"]] == "CA"
    # an aromatic side chain turned 30 deg about CA-CB: off every Top8000 rotamer (PHE of this fragment: 7.9 % -> 0.0 %)
    r = mg.residues(m)
    names = np.asarray(r["name"]).astype(str)
    cand = [i for i, nm in enumerate(names) if nm in ("PHE", "TYR")
            and str(r["key"][i]) not in {x["key"] for x in d["rotamer"]}]
    assert cand, "the fragment needs a side chain"
    i = cand[0]
    d2 = mm.markers(_turn(m, i, 30.0))
    hit = [x for x in d2["rotamer"] if x["key"] == str(r["key"][i])]
    assert hit and hit[0]["pct"] < 0.3 and all(m.name.astype(str)[a] not in ("N", "CA", "C", "O") for a in hit[0]["atoms"])


def test_markers_in_their_own_process_of_a_model_saved_meanwhile(tmp_path, monkeypatch):
    """for_job(own_process=True): the editor saved the model (current.cif) while the child measured it, so the child's
    cache carries the newer file's stamp - read with that stamp, not an error. Every such request was a 400 ("the
    model's markers could not be made: ") in modeledit_check runs, where edits are saved seconds apart."""
    cache = tmp_path / "model_markers.json"
    stamps = [["/m/current.cif", 1.0], ["/m/current.cif", 2.0]]
    calls = []

    def source(project, j):
        return "/m/current.cif", str(cache), list(stamps[min(len(calls), 1)]), True

    def run(cmd, **k):
        calls.append(cmd)
        cache.write_text(json.dumps(dict(n_atoms=5, cis=[], rama=[], rotamer=[], stamp=stamps[1], edited=True)), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(mm, "_source", source)
    monkeypatch.setattr(subprocess, "run", run)
    prj = types.SimpleNamespace(root=str(tmp_path), job=lambda ref: types.SimpleNamespace(name="037_refinemodel"))
    d = mm.for_job(prj, "037", own_process=True)
    assert d["n_atoms"] == 5 and len(calls) == 1


def test_markers_of_a_model_saved_twice_meanwhile(tmp_path, monkeypatch):
    """The model saved twice while the child measured it (Extend / Fill gap accept residue by residue): the child's
    cache has a stamp newer than the request's and older than the file's now - still the same file and not older than
    asked, so it is answered (the next poll measures the newest), not a 400."""
    cache = tmp_path / "model_markers.json"
    stamps = [["/m/current.cif", 1.0], ["/m/current.cif", 3.0]]       # asked at 1, the file is at 3 when it returns
    calls = []

    def source(project, j):
        return "/m/current.cif", str(cache), list(stamps[min(len(calls), 1)]), True

    def run(cmd, **k):
        calls.append(cmd)
        cache.write_text(json.dumps(dict(n_atoms=5, cis=[], rama=[], rotamer=[], stamp=["/m/current.cif", 2.0], edited=True)), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(mm, "_source", source)
    monkeypatch.setattr(subprocess, "run", run)
    prj = types.SimpleNamespace(root=str(tmp_path), job=lambda ref: types.SimpleNamespace(name="037_refinemodel"))
    d = mm.for_job(prj, "037", own_process=True)
    assert d["n_atoms"] == 5 and d["stamp"][1] == 2.0
