# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""write_pdb keeps every record in the PDB format's fixed columns, and read_pdb reads its files back: residue numbers
past 9999 (hybrid-36) and below -999, residue names longer than three characters, coordinates and B-factors too long
for their fields, two-character chain ids in SSBOND / LINK records. Before, such a value pushed the rest of its line
to the right: read_pdb then dropped the atom without a word (a 100,002-residue model came back with 9,999 atoms).

    CELERIS_DEVICE=cpu pytest -q tests/test_model_pdb_columns.py
"""
import os

import numpy as np
import pytest

from celeris import modelval as mv


def model(n=6, **kw):
    base = dict(xyz=np.arange(n * 3, dtype=float).reshape(n, 3) * 1.7 + 0.123,
                element=np.array(["N", "C", "C", "O", "C", "S"][:n]), b=np.full(n, 42.5, np.float32),
                occ=np.ones(n, np.float32), name=np.array(["N", "CA", "C", "O", "CB", "SG"][:n]),
                resname=np.array(["CYS"] * n), chain=np.array(["A"] * n), resseq=np.array(["12"] * n),
                het=np.zeros(n, bool))
    base.update(kw)
    return mv.Model(**base)


def back(tmp_path, m):
    p = str(tmp_path / "m.pdb")
    mv.write_pdb(p, m)
    with open(p, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith(("ATOM", "HETATM")):
                assert len(ln.rstrip("\n")) == 78, ln            # every atom line ends at the element column
                float(ln[30:38]), float(ln[38:46]), float(ln[46:54]), float(ln[54:60]), float(ln[60:66])
    return mv.read_pdb(p)


def test_hybrid36_matches_cctbx_examples():
    for v, t in ((9999, "9999"), (10000, "A000"), (10001, "A001"), (1223055, "ZZZZ"), (1223056, "a000"), (-999, "-999")):
        assert mv.hy36_encode(v, 4) == t and mv.hy36_decode(t) == v
    assert mv.hy36_encode(100000, 5) == "A0000" and mv.hy36_decode("A0000") == 100000
    with pytest.raises(ValueError):
        mv.hy36_encode(-1000, 4)


@pytest.mark.parametrize("num", ["9999", "10000", "123456", "-999", "-1000", "-5", "100A", "12345B"])
def test_residue_numbers_round_trip(tmp_path, num):
    m = model(resseq=np.array([num] * 6))
    r = back(tmp_path, m)
    assert len(r) == 6 and list(r.resseq) == [num] * 6 and np.abs(r.xyz - m.xyz).max() < 2e-3


def test_many_residues_keep_every_atom(tmp_path):
    n = 10050
    m = mv.Model(xyz=np.random.default_rng(0).uniform(0, 90, (n, 3)), element=np.array(["C"] * n),
                 b=np.full(n, 30, np.float32), occ=np.ones(n, np.float32), name=np.array(["CA"] * n),
                 resname=np.array(["ALA"] * n), chain=np.array(["A"] * n),
                 resseq=np.array([str(i + 1) for i in range(n)]), het=np.zeros(n, bool))
    r = back(tmp_path, m)
    assert len(r) == n and list(r.resseq[-3:]) == ["10048", "10049", "10050"]


def test_long_values_lose_decimals_not_columns(tmp_path):
    m = model(xyz=model().xyz - 1200.0, b=np.full(6, 1234.5, np.float32))
    r = back(tmp_path, m)
    assert len(r) == 6 and np.abs(r.xyz - m.xyz).max() < 6e-3 and np.allclose(r.b, 1234.5, atol=0.06)
    assert list(r.element) == list(m.element)                    # (the element column was shifted by a long B)
    r = back(tmp_path, model(xyz=model().xyz + 12000.0))
    assert len(r) == 6 and np.abs(r.xyz - model().xyz - 12000.0).max() < 6e-3


def test_long_residue_name_is_cut_not_shifted(tmp_path):
    m = model(resname=np.array(["A1BCD"] * 6), het=np.ones(6, bool))
    r = back(tmp_path, m)
    assert len(r) == 6 and set(r.resname) == {"A1B"} and np.abs(r.xyz - m.xyz).max() < 2e-3 and list(r.resseq) == ["12"] * 6


def test_disulfides_of_two_character_chains(tmp_path):
    """63 chains: two-character ids are kept (columns 21-22), and the SSBOND / LINK records name them whole - they
    held the last character only, so a pair of chain "AB" was read back as chain "B"."""
    one = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    chains = ["AB", "B"] + [c for c in one if c != "B"]
    assert len(chains) == 63
    parts = []
    for k, c in enumerate(chains):
        x = model().xyz + np.array([0.0, 0.0, 30.0 * k])
        if k == 1:                                               # chain B's SG 2.05 A from chain AB's
            x = model().xyz + np.array([0.0, 0.0, 0.0])
            x[:5] += 40.0
            x[5] = model().xyz[5] + np.array([2.05, 0.0, 0.0])
        parts.append(model(xyz=x, chain=np.array([c] * 6), resseq=np.array(["10007" if k == 0 else "12"] * 6)))
    from celeris.modelzone import cat_models
    m = cat_models(parts)
    m.ss = [("AB:10007", "B:12")]
    m.links = [["AB:10007:N", "B:12:O", "covale", None]]
    p = str(tmp_path / "ss.pdb")
    mv.write_pdb(p, m)
    r = mv.read_pdb(p)
    assert len(r) == len(m) and list(dict.fromkeys(r.chain))[:2] == ["AB", "B"]
    assert [tuple(x) for x in r.ss] == [("AB:10007", "B:12")]
    link = next(ln for ln in open(p, encoding="utf-8") if ln.startswith("LINK"))
    assert link[20:22] == "AB" and link[22:27] == "A007 " and link[50:52] == " B" and link[52:57] == "  12 "


def test_restraints_record_round_trip(tmp_path):
    """The restraints a model was refined with go to REMARK 3 / _refine.pdbx_stereochemistry_target_values (the records
    validators read: phenix.molprobity takes the CDL for a model whose record names "CDL"); readers ignore them."""
    from celeris import modelrefine as mr
    m = mv.read_model(os.path.join(os.path.dirname(__file__), "data", "frag_bpti.pdb"))
    rec = mr.restraints_record("cdl")
    assert "CDL v1.2" in rec and mr.restraints_record("geostd") == mr.RESTRAINTS_NAME and mr.restraints_record("cdl", True) == ""
    mv.write_pdb(tmp_path / "a.pdb", m, restraints=rec)
    mv.write_cif(tmp_path / "a.cif", m, name="a", restraints=rec, resolution=3.2)
    first = open(tmp_path / "a.pdb").readline()
    assert first.rstrip("\n") == "REMARK   3   GEOMETRY RESTRAINTS LIBRARY: CELERIS + CDL V1.2"
    assert all(len(ln.rstrip("\n")) <= 80 for ln in open(tmp_path / "a.pdb"))
    long = mv._remark3_restraints("Celeris (x) + " + " + ".join(f"EXTRA LIBRARY NUMBER {i}" for i in range(6)))
    assert len(long) > 1 and all(len(ln) <= 80 and ln.startswith("REMARK   3   ") for ln in long)
    cif = open(tmp_path / "a.cif").read()
    assert "_refine.pdbx_stereochemistry_target_values" in cif and "_refine.ls_d_res_high 3.20" in cif
    mv.write_cif(tmp_path / "c.cif", m, name="c", restraints=rec)              # no resolution: no _refine row
    assert "_refine." not in open(tmp_path / "c.cif").read()
    for f in ("a.pdb", "a.cif"):
        assert len(mv.read_model(str(tmp_path / f))) == len(m)
    mv.write_pdb(tmp_path / "b.pdb", m)
    assert not open(tmp_path / "b.pdb").readline().startswith("REMARK")
