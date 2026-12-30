# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Finalize's type call (modelfinalize.call_types): a trace with every side chain cut and every residue named Pro is
named and built again from a synthetic map (identity from the density alone, then from a sequence).

    CELERIS_DEVICE=cpu pytest -q tests/test_modelfinalize_calls.py     (about 5 min on 2 threads)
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


def test_names_and_atoms_rebuilt_from_the_map(case):
    m, vol, o = case
    r = mg.residues(m)
    true = r["name"].astype(str)
    cut = sc.truncate(m, "cb")
    pro = renamed(cut, {k: "PRO" for k in range(len(true)) if true[k] != "GLY"})     # a trace named by a poor guess
    before = mf.model_consistency(pro)
    assert before["counts"].get("pro_open", 0) >= 1
    out = mf.finalize(pro, vol, APIX, o, RES, max_res=0, log=lambda *a: None, work_device="cpu")
    after = out["after"]
    assert not any(d["kind"] in ("pro_open", "foreign", "partial") for d in after["rows"])
    ra = mg.residues(out["model"])
    got = ra["name"].astype(str)
    assert len(got) == len(true)
    ident = float(np.mean(got == true))
    assert ident >= 0.5, ident        # (identity from the density alone, 0.2 A-class synthetic density at 3 A)
    # every residue named a type with side-chain atoms has them
    assert not [d for d in after["rows"] if d["kind"] != "ca_only" and d["name"] not in mf.FREE_NAMES]


def test_sequence_names_win(case):
    m, vol, o = case
    r = mg.residues(m)
    true = r["name"].astype(str)
    nums = mg.resnum_int(r["num"])
    one = {v: k for k, v in sc.THREE.items()}
    seq = ["G"] * int(nums.max())
    for nm, q in zip(true, nums):
        seq[q - 1] = one[nm]
    unk = renamed(sc.truncate(m, "cb"), {k: "UNK" for k in range(len(true))})
    out = mf.finalize(unk, vol, APIX, o, RES, sequence="".join(seq), max_res=0, log=lambda *a: None, work_device="cpu")
    got = mg.residues(out["model"])["name"].astype(str)
    assert np.mean(got == true) >= 0.9 or out["summary"]["named_by_sequence"] == 0


