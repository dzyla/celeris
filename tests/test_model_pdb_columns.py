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
    said = []                                  # (PyMOL reads hybrid-36 as other numbers: the log says so)
    assert mv.write_pdb(str(tmp_path / "h.pdb"), m, log=said.append)["hybrid36"]
    assert len(said) == 1 and "hybrid-36" in said[0] and "PyMOL" in said[0]
    said.clear()
    assert not mv.write_pdb(str(tmp_path / "s.pdb"), mv.subset(m, np.arange(9999)), log=said.append)["hybrid36"]
    assert not said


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


def test_many_chains_stay_apart_in_every_reader(tmp_path):
    """100 chains with the same residue numbers (an assembly; ids of one, two and three characters: A, AA, A-2): no
    residue of one chain is read as one of another. PyMOL reads the chain from column 22 alone and tells residues apart
    by (chain, segment id) - two-character ids in columns 21-22 without a segment id were one chain there (a ribbon
    and bonds drawn through the whole assembly); ids that did not fit took the first two characters once the free
    letters ran out ("A-2", "A-3" both "A-"), so read_pdb merged them too. TER closes each chain's polymer. Column 21
    is blank: PyMOL reads columns 18-21 as the residue name, so a chain character there named every residue of a
    two-character chain "ALAA"; the chain's full id is its segment id."""
    import string
    ids = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)
    ids += [f"{c}-2" for c in string.ascii_uppercase] + [f"{a}{a}" for a in string.ascii_uppercase[:12]]
    parts = []
    from celeris.modelzone import cat_models
    for k, c in enumerate(ids):
        x = model(n=4).xyz + np.array([30.0 * k, 0.0, 0.0])
        parts += [model(n=4, xyz=x + [0.0, 3.8 * r, 0.0], chain=np.array([c] * 4), resseq=np.array([str(r + 1)] * 4),
                        resname=np.array(["ALA"] * 4)) for r in range(3)]
    m = cat_models(parts)
    said = []
    p = str(tmp_path / "many.pdb")
    info = mv.write_pdb(p, m, log=said.append)
    assert info["chains"] == 100 and info["many"] and len(said) == 1 and "mmCIF keeps the chain ids exactly" in said[0]
    lines = open(p, encoding="utf-8").read().splitlines()
    atoms = [ln for ln in lines if ln.startswith(("ATOM", "HETATM"))]
    assert all(len(ln) == 78 for ln in atoms)
    assert all(ln[17:21] == "ALA " and ln[21] != " " for ln in atoms)              # PyMOL's residue name: columns 18-21
    assert len({(ln[21], ln[72:76], ln[22:27]) for ln in atoms}) == 300            # PyMOL's residues
    seg_of = {}
    for ln in atoms:
        seg_of.setdefault(ln[72:76].strip(), set()).add(ln[21])
    assert len(seg_of) == 100 and all(len(v) == 1 for v in seg_of.values())       # one segment id per chain
    assert {"A", "AA", "A-2"} <= set(seg_of)                                        # (the full ids)
    ter = [ln for ln in lines if ln.startswith("TER")]
    assert len(ter) == 100 and all(ln[20] == " " for ln in ter)
    r = mv.read_pdb(p)
    assert list(r.chain) == list(m.chain) and list(r.resseq) == list(m.resseq) and np.abs(r.xyz - m.xyz).max() < 2e-3
    try:
        import gemmi
    except ImportError:
        return
    st = gemmi.read_structure(p, merge_chain_parts=False)          # a column-22 reader: one part per chain (TER)
    assert sum(len(ch) for ch in st[0]) == 300 and len(st[0]) == 100


def test_many_chains_with_long_ids_keep_disulfides(tmp_path):
    """More than 62 chains, ids longer than two and four characters (an assembly's A-2, A-12-60): atoms are read back
    under their full ids (segment id, remark) and a disulfide between two such chains keeps both ends."""
    from celeris.modelzone import cat_models
    ids = [chr(65 + k % 26) + f"-{k}" for k in range(64)] + ["A-12-60", "B-12-60"]
    parts = []
    for k, c in enumerate(ids):
        parts.append(model(xyz=model().xyz + np.array([30.0 * k, 0.0, 0.0]), chain=np.array([c] * 6)))
    m = cat_models(parts)
    m.ss = [("A-12-60:12", "B-12-60:12"), ("A-0:12", "B-1:12")]
    p = str(tmp_path / "long.pdb")
    mv.write_pdb(p, m)
    atoms = [ln for ln in open(p, encoding="utf-8") if ln.startswith("ATOM")]
    assert all(ln[20] == " " and ln[17:21] == "CYS " for ln in atoms)
    r = mv.read_pdb(p)
    assert list(r.chain) == list(m.chain)
    assert sorted(tuple(sorted(x)) for x in r.ss) == sorted(tuple(sorted(x)) for x in m.ss)


def test_renamed_chains_keep_their_ids_as_segment_ids(tmp_path):
    """Up to 62 chains: one-character ids in column 22; an id that does not fit (an assembly copy "A-2") gets a free
    letter and keeps itself as the segment id, which read_pdb reads back; disulfide records follow it."""
    a = model()
    b = model(xyz=model().xyz + [0.0, 0.0, 0.0], chain=np.array(["A-2"] * 6))
    b.xyz[:5] += 40.0
    b.xyz[5] = a.xyz[5] + [2.05, 0.0, 0.0]
    from celeris.modelzone import cat_models
    m = cat_models([a, b])
    m.ss = [("A:12", "A-2:12")]
    said = []
    p = str(tmp_path / "r.pdb")
    mv.write_pdb(p, m, log=said.append)
    atoms = [ln for ln in open(p, encoding="utf-8") if ln.startswith("ATOM")]
    assert {ln[20:22] for ln in atoms} == {" A", " B"} and {ln[72:76] for ln in atoms} == {"    ", "A-2 "}
    r = mv.read_pdb(p)
    assert list(r.chain) == list(m.chain) and [set(x) for x in r.ss] == [{"A:12", "A-2:12"}]
    assert len(said) == 1 and "original ids as segment ids" in said[0]
    mv.write_pdb(p, a, log=said.append)                                  # (nothing renamed: nothing said, no remark)
    assert len(said) == 1 and not open(p).readline().startswith("REMARK")


def test_ter_follows_the_polymer_with_its_modified_residues(tmp_path):
    """ALA - MSE - ALA (MSE as HETATM, as the PDB writes modified residues) then a ligand and a water: one TER after the
    last ALA - a TER before the MSE split the chain in two (gemmi, split_chain_on_ter). A chain ending in MSE: the TER
    after the MSE, before the ligand."""
    from celeris.modelzone import cat_models

    def res(name, num, het, x0, names=("N", "CA", "C", "O"), chain="A"):
        k = len(names)
        return model(n=k, xyz=np.arange(k * 3, dtype=float).reshape(k, 3) * 0.5 + x0, name=np.array(names),
                     element=np.array([n_[0] for n_ in names]), resname=np.array([name] * k),
                     resseq=np.array([str(num)] * k), het=np.full(k, het), chain=np.array([chain] * k))
    lig = ("C1", "C2", "O1")
    m = cat_models([res("ALA", 1, False, 0), res("MSE", 2, True, 4), res("ALA", 3, False, 8),
                    res("ATP", 401, True, 20, lig), res("HOH", 501, True, 30, ("O",)),
                    res("ALA", 1, False, 40, chain="B"), res("MSE", 2, True, 44, chain="B"),
                    res("GOL", 401, True, 50, lig, chain="B"),
                    res("ALA", 1, False, 60, chain="C"), res("GLY", 2, True, 90, chain="C"),        # a free GLY, far
                    res("ALA", 1, False, 100, chain="D"), res("SER", 2, False, 104, chain="D"),
                    res("SEP", 2, True, 104.3, ("P", "O1P"), chain="D"),       # microheterogeneity: one position
                    res("SAH", 1, True, 120, chain="E")])                         # one ligand with backbone names
    p = str(tmp_path / "ter.pdb")
    mv.write_pdb(p, m)
    lines = [ln for ln in open(p, encoding="utf-8").read().splitlines() if ln.startswith(("ATOM", "HETATM", "TER"))]
    ters = [k for k, ln in enumerate(lines) if ln.startswith("TER")]
    assert len(ters) == 4
    assert lines[ters[0] - 1][17:20] == "ALA" and lines[ters[0] - 1][22:26].strip() == "3"
    assert lines[ters[0] + 1][17:20] == "ATP"
    assert lines[ters[1] - 1][17:20] == "MSE" and lines[ters[1] + 1][17:20] == "GOL"
    assert lines[ters[2] - 1][17:20] == "ALA" and lines[ters[2] + 1][17:20] == "GLY"
    assert lines[ters[3] - 1][17:20] == "SEP"
    assert len(mv.read_pdb(p)) == len(m)


def _atoms(rows):
    """[(name, resname, chain, number, het, altloc, (x, y, z))] as a Model."""
    k = len(rows)
    col = lambda i: np.array([r[i] for r in rows])                       # noqa: E731
    return mv.Model(xyz=np.array([r[6] for r in rows], float), element=np.array([r[0][0] for r in rows]),
                    b=np.full(k, 30.0, np.float32), occ=np.ones(k, np.float32), name=col(0), resname=col(1),
                    chain=col(2), resseq=col(3), het=col(4).astype(bool), altloc=col(5))


def _bb(resname, num, het, x0, alt="", chain="A"):
    return [(nm, resname, chain, str(num), het, alt, (x0 + dx, dy, 0.0))
            for nm, dx, dy in (("N", 0.0, 0.0), ("CA", 1.46, 0.0), ("C", 2.0, 1.4), ("O", 1.4, 2.4))]


def test_ter_joins_a_residue_only_within_one_conformer():
    """ALA 1 then a HETATM MSE 2, both in conformers A and B: A's C is 1.33 A from B's N (and B's C from A's N), the
    matching conformers 18 - 21 A apart. No conformer has the MSE bonded on, so the TER follows the ALA, as it does for
    either conformer alone."""
    m = _atoms(_bb("ALA", 1, False, 0.0, "A") + _bb("ALA", 1, False, 20.0, "B")
               + _bb("MSE", 2, True, 23.33, "A") + _bb("MSE", 2, True, 3.33, "B"))
    m.xyz[8:12, 1] += 1.4                                                # (the N level with the C before)
    m.xyz[12:16, 1] += 1.4
    assert mv._pdb_polymer_ends(m) == {7}


def test_ter_follows_a_chain_of_modified_residues_only():
    """Three HETATM MSE, the first two 3.5 A apart (a stretched link), the last two 1.33 A: the TER after the third."""
    m = _atoms(_bb("MSE", 1, True, 0.0) + _bb("MSE", 2, True, 5.5) + _bb("MSE", 3, True, 8.83))
    m.xyz[4:8, 1] += 1.4
    m.xyz[8:12, 1] += 2.8
    assert mv._pdb_polymer_ends(m) == {11}


def test_blank_and_long_chain_ids_come_back(tmp_path):
    """A blank chain id stays blank (it became a letter), and an id longer than the segment id's four columns (an
    assembly copy "A-12-60") comes back by name (it was a letter: another chain's id once read)."""
    a = model(chain=np.array([""] * 6))
    b = model(xyz=model().xyz + 10.0, chain=np.array(["A-12-60"] * 6))
    c = model(xyz=model().xyz + 20.0, chain=np.array(["B"] * 6))
    from celeris.modelzone import cat_models
    m = cat_models([a, b, c])
    m.ss = [("A-12-60:12", "B:12")]
    p = str(tmp_path / "ids.pdb")
    mv.write_pdb(p, m)
    atoms = [ln for ln in open(p, encoding="utf-8") if ln.startswith("ATOM")]
    assert atoms[0][20:22] == "  "
    r = mv.read_pdb(p)
    assert list(dict.fromkeys(r.chain.astype(str))) == ["", "A-12-60", "B"]
    assert [tuple(sorted(x)) for x in r.ss] == [("A-12-60:12", "B:12")]
    other = str(tmp_path / "other.pdb")                       # another program's REMARK 1 text renames nothing
    mv.write_pdb(other, c)
    body = open(other, encoding="utf-8").read()
    open(other, "w", encoding="utf-8").write("REMARK   1 CHAIN ID B       REFERENCE MODEL\n" + body)
    assert set(mv.read_pdb(other).chain.astype(str)) == {"B"}
