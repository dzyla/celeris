# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Building on a model being edited (modelbuild.py through modelzone.ZoneEngine, the Refine model page's Edit tab) on small
real fragments in their synthetic maps, on the CPU: ideal residues from the library's restraints, mutate / add a terminal
residue / sugars / waters / ions / delete / cis-trans against the known answer, undo / redo / the saved state exact across
changes of the atom set, versions, and the live numbers (modelstats: the incremental CC_mask equals a whole recompute).

    CELERIS_DEVICE=cpu pytest -q tests/test_modelbuild.py
"""
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import modelbuild as mb
from celeris import modelstats as ms
from celeris import modelval as mv
from celeris import modelzone as mz

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


def heavy(m):
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


@pytest.fixture(scope="module")
def prot():
    m = heavy(frag("protein"))
    v, o = synth(m)
    return m, v, o


@pytest.fixture(scope="module")
def glyc():
    m = heavy(frag("glycan"))
    v, o = synth(m)
    return m, v, o


def engine(case, model=None, tmp=None):
    m, v, o = case
    eng = mz.ZoneEngine(model if model is not None else m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    if tmp is not None:
        eng.edit_path = str(tmp)
    return eng


def snapshot(eng):
    m = eng.edited_model(np.float64)
    return len(m), m.xyz.copy(), m.name.astype(str).copy(), m.resname.astype(str).copy(), m.b.copy()


def same(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3]) and np.array_equal(a[4], b[4])


def refine_accept(eng, residues):
    eng.refine(residues, None, 0.0)
    return eng.accept()


def test_standard_ideals_across_caches(tmp_path, monkeypatch):
    from celeris import restraints as rs, sidechains

    def fresh(folder):
        monkeypatch.setenv("CELERIS_CACHE_DIR", str(folder))
        monkeypatch.setattr(mb, "_DISK", None)
        mb._ideal.cache_clear()
        mb._amino_ideals.cache_clear()
        return {aa: mb.ideal(aa) for aa in mb.AMINO}

    first = fresh(tmp_path / "a")
    second = fresh(tmp_path / "b")
    for aa, d in first.items():
        np.testing.assert_equal(d, second[aa])
    for aa, atoms in (("LEU", "CG CB CD1 CD2"), ("VAL", "CB CA CG1 CG2")):
        d = first[aa]
        bb = mb._make(["N", "CA", "C"], list("NCC"), [d[k] for k in ("N", "CA", "C")], aa, "A", 1, 30)
        built, _ = sidechains.complete(bb, [dict(r=0, target=aa, chain="A", num=1, buildable=True)])
        for pos in (d, dict(zip(built.name, built.xyz))):
            c, a, b, e = (pos[k] for k in atoms.split())
            assert np.linalg.det([a - c, b - c, e - c]) < 0, aa
    for aa, axis, pair in (("ARG", "CD NE CZ", "NH"), ("ASP", "CA CB CG", "OD"), ("GLU", "CB CG CD", "OE"),
                           ("PHE", "CA CB CG", "CD"), ("TYR", "CA CB CG", "CD")):
        d = first[aa]
        t1, t2 = (mb.dihedral(*(d[k] for k in axis.split()), d[pair + i]) for i in "12")
        assert abs(t1) < 90 < abs(t2), aa
        if aa in ("PHE", "TYR"):
            for i in "12":
                assert np.linalg.norm(d["CD" + i] - d["CE" + i]) < 1.5
    st = os.stat(os.path.join(rs._DATA, "monomers.json.gz"))
    (tmp_path / f"ideal_{st.st_size}_{int(st.st_mtime)}.json").write_text('{"LEU": {}}')
    np.testing.assert_equal(fresh(tmp_path)["LEU"], first["LEU"])


def test_ideal_residues_follow_the_library():
    import gzip
    import hashlib
    from celeris import restraints as rs
    with gzip.open(os.path.join(rs._DATA, "monomers.json.gz")) as f:
        assert mb._amino_ideals()["_source"]["sha256"] == hashlib.sha256(f.read()).hexdigest()
    for name in (*mb.AMINO, "NAG", "MAN"):
        d = mb.ideal(name)
        mon = rs.library()["monomers"][name]
        pos = {a: d[a] for a in d if not a.startswith("_")}
        bd = [np.linalg.norm(pos[mon["atoms"][a]] - pos[mon["atoms"][b]]) - v for a, b, v, _s in mon["bonds"]
              if mon["atoms"][a] in pos and mon["atoms"][b] in pos]
        assert np.sqrt(np.mean(np.square(bd))) < 0.02, name
        for c, i, j, k, sg in mon["chir"]:
            P = [pos.get(mon["atoms"][q]) for q in (c, i, j, k)]
            if any(p is None for p in P) or sg == 0:
                continue
            vol = np.dot(P[1] - P[0], np.cross(P[2] - P[0], P[3] - P[0]))
            assert np.sign(vol) == np.sign(sg), (name, mon["atoms"][c])
    assert "O1" in mb.ideal("NAG")


# (centre, neighbour, first, second): (neighbour - centre) . (first - centre) x (second - centre) < 0 in the PDB's naming
PAIR_NAMES = {"LEU": ("CG", "CB", "CD1", "CD2"), "VAL": ("CB", "CA", "CG1", "CG2")}


def _pair_names_right(name, d):
    """Leu, Val, a phosphate: the PDB's hand (a 5'-terminal phosphate with OP3 the other); Arg: NH1 on CD's side."""
    if name == "ARG":
        return np.linalg.norm(d["CD"] - d["NH1"]) < np.linalg.norm(d["CD"] - d["NH2"]) - 0.5
    c, n, a, b = PAIR_NAMES.get(name, mb.PHOSPHATE_NAMES)
    sign = -1.0 if "OP3" in d else 1.0
    return sign * np.dot(d[n] - d[c], np.cross(d[a] - d[c], d[b] - d[c])) < -1.5


@pytest.mark.parametrize("name", ["LEU", "VAL", "ARG", "A", "DT", "DA"])
def test_ideal_residues_name_like_atoms_as_the_pdb(name, tmp_path, monkeypatch):
    """Whatever start the minimisation ran from, and from a cache file written with the names the other way round (a
    stale cache never gives the other names: amino acids do not read it, a phosphate's OP1 / OP2 are put right)."""
    for seed in range(4):
        names, els, x, e = mb._ideal.__wrapped__(name, 1, seed)
        assert _pair_names_right(name, dict(zip(names, x))), seed
    a, b = ("NH1", "NH2") if name == "ARG" else PAIR_NAMES.get(name, mb.PHOSPHATE_NAMES)[2:]
    i, j = names.index(a), names.index(b)
    bad = np.array(x)
    bad[[i, j]] = bad[[j, i]]
    assert not _pair_names_right(name, dict(zip(names, bad)))
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(mb, "_DISK", None)
    with open(mb._cache_path(), "w", encoding="utf-8") as f:
        json.dump({name: dict(names=names, els=els, x=bad.tolist(), e=e)}, f)
    d = mb.ideal(name)
    assert _pair_names_right(name, d)
    # Dot products of the three bonds fix their lengths (diagonal) and all three angles.
    centre, neighbour = ("CZ", "NE") if name == "ARG" else PAIR_NAMES.get(name, mb.PHOSPHATE_NAMES)[:2]

    def bond_products(pos):
        bonds = np.array([pos[k] - pos[centre] for k in (neighbour, a, b)])
        return bonds @ bonds.T

    np.testing.assert_allclose(bond_products(d), bond_products(dict(zip(names, x))), atol=1e-3)


@pytest.mark.parametrize("terminal,legacy", [(False, True), (True, False), (True, True)])
def test_phosphate_pair_names(terminal, legacy):
    """RNA fragment and a 5' DNA phosphate (opposite hand), with either spelling of the oxygen names."""
    if terminal:
        d = mb.ideal("DA")
        names = ["P", "O5'", "OP1", "OP2", "OP3"]
        m = mb._make(names, list("POOOO"), [d[a] for a in names], "DA", "A", 1, 30)
    else:
        rna = frag("rna")
        m = mv.subset(rna, np.flatnonzero(rna.resseq == rna.resseq[0]))
    i, j = (np.flatnonzero(m.name == a)[0] for a in ("OP1", "OP2"))
    if legacy:
        aliases = {"O5'": "O5*", "OP1": "O1P", "OP2": "O2P", "OP3": "O3P"}
        m.name = np.array([aliases.get(a, a) for a in m.name])
    assert mb.pdb_pair_names(m)[1] == []
    before = m.xyz.copy()
    m.xyz[[i, j]] = m.xyz[[j, i]]
    out, changed = mb.pdb_pair_names(m)
    assert len(changed) == 1
    np.testing.assert_array_equal(out.xyz, before)
    np.testing.assert_array_equal(out.name, m.name)


def test_pair_names_of_a_model_are_put_right():
    """Residues with the like atoms' names exchanged come back as they were; the rest, and a residue with alternate
    conformers or on the skip list, stay as they are."""
    from celeris.modelzone import cat_models
    parts = []
    for i, name in enumerate(("LEU", "VAL", "ARG", "A", "ALA", "LEU", "LEU")):
        d = mb.ideal(name)
        at = [a for a in d if not a.startswith("_")]
        parts.append(mb._make(at, [d["_elements"][a] for a in at], np.array([d[a] for a in at]) + 12.0 * i, name, "A", i + 1, 30.0))
    good = cat_models(parts)
    good.b = np.arange(len(good), dtype=float)
    assert mb.pdb_pair_names(good) == (good, [])
    bad = mv.subset(good, np.arange(len(good)))
    nm, rs = bad.name.astype(str), bad.resseq.astype(str)
    for r, a, b in (("1", "CD1", "CD2"), ("2", "CG1", "CG2"), ("3", "NH1", "NH2"), ("4", "OP1", "OP2"), ("6", "CD1", "CD2"),
                    ("7", "CD1", "CD2")):
        i, j = (np.flatnonzero((rs == r) & (nm == k))[0] for k in (a, b))
        for v in (bad.xyz, bad.b):
            v[[i, j]] = v[[j, i]]
    bad.altloc = np.where((rs == "6") & (nm == "CA"), "A", "")
    before = bad.xyz.copy()
    out, changed = mb.pdb_pair_names(bad, skip=[("A", "7")])
    assert changed == ["A:1 LEU", "A:2 VAL", "A:3 ARG", "A:4 A"]
    k = np.isin(rs, ("1", "2", "3", "4", "5"))
    assert np.array_equal(out.xyz[k], good.xyz[k]) and np.array_equal(out.b[k], good.b[k])
    assert np.array_equal(out.xyz[~k], before[~k]) and np.array_equal(bad.xyz, before)      # the input is not touched
    bad.links = [["A:3:NH1", "A:5:CB", "covale", 1.5]]
    assert mb.pdb_pair_names(bad, skip=[("A", "7")])[1] == ["A:1 LEU", "A:2 VAL", "A:4 A"]


def test_mutate_undo_redo_and_saved_state_exact(prot, tmp_path):
    eng = engine(prot, tmp=tmp_path)
    s0 = snapshot(eng)
    names = list(eng.T.res_name)
    r = names.index("LEU")
    d = mb.mutate(eng, r, "TRP")
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"])
    assert str(eng.T.res_name[r]) == "TRP" and eng.T.n == s0[0] + 6 and eng.topo == 1
    refine_accept(eng, [r - 1, r, r + 1])
    s1 = snapshot(eng)
    # the side chain is chemical: its bonds near the library's
    g = ms.geometry_rmsd(eng, np.flatnonzero(eng.T.atom_res == r))
    assert g["bond_rmsd"] < 0.05 and g["angle_rmsd"] < 5.0, g
    d = mb.delete_side_chain(eng, r + 3)
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    d = mb.delete_residue(eng, r + 6)
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    s2 = snapshot(eng)
    assert s2[0] < s1[0]
    # the saved state replays exactly, from the job's model
    st = json.loads(json.dumps(eng.state()))
    e2 = engine(prot, tmp=tmp_path)
    e2.restore(st)
    assert same(snapshot(e2), s2)
    for _ in range(3):
        eng.undo()
    assert same(snapshot(eng), s0)
    for _ in range(3):
        eng.redo()
    assert same(snapshot(eng), s2)
    # Reject of an open building edit: back to before it
    d = mb.mutate(eng, r + 1, "ALA")
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"])
    eng.reject()
    assert same(snapshot(eng), s2) and eng.build_open is None


def test_add_terminal_residue_finds_the_deleted_one(prot):
    """Three residues deleted from the model (still in the map): an alanine added at the new C terminus sits where the first
    of them was, and one added at the N terminus of the rest where the last was."""
    m, _v, _o = prot
    eng = engine(prot)
    truth = {(str(eng.model.resseq[a]), str(eng.model.name[a])): eng.x[a].copy() for a in range(eng.T.n)}
    r = eng.nres // 2
    gone = [str(eng.model.resseq[eng.T.res_atoms[r + k]["CA"]]) for k in (1, 2, 3)]
    for _ in range(3):
        d = mb.delete_residue(eng, r + 1)
        eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    assert mb.terminus(eng, r) == 1 and mb.terminus(eng, r + 1) == -1
    for side, at, want in ((+1, r, gone[0]), (-1, r + 2, gone[2])):     # (r + 1: the residue just added)
        d = mb.add_terminal(eng, at, side)
        eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"])
        rn = d["residue"]
        refine_accept(eng, [rn - 1, rn, rn + 1] if side > 0 else [rn, rn + 1])
        at_ = eng.T.res_atoms[rn]
        assert str(eng.model.resseq[at_["CA"]]) == want
        err = [np.linalg.norm(eng.x[at_[a]] - truth[(want, a)]) for a in ("N", "CA", "C", "CB")]
        assert np.sqrt(np.mean(np.square(err))) < 1.0, (side, err)
        assert mb._bonded(eng, rn - 1 if side > 0 else rn, +1)       # the new peptide bond is restrained


def test_add_residue_takes_the_sequence_type(prot, tmp_path):
    """Add residue with by_sequence (the page's Add): at a chain end the chain aligns to in one register, the residue the
    sequence has there with its side chain (C and N end of a gap); ALA with the reason without a sequence, with one the
    chain does not match, with the end residue differing, past the sequence's end."""
    from celeris import seqview as sv
    from celeris import modelstretch as ms
    from celeris.modelgeom import ONE
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    names = [str(eng.T.res_name[i]) for i in range(eng.nres)]
    seq = "".join(ONE[n] for n in names)
    r = next(i for i in range(eng.nres // 2, eng.nres - 5) if names[i + 1] not in ("ALA", "GLY") and names[i + 3] not in ("ALA", "GLY"))
    heavy = {i: int(sum(1 for a in eng.T.res_atoms[i] if not a.startswith("H"))) for i in (r + 1, r + 3)}
    for _ in range(3):
        d = mb.delete_residue(eng, r + 1)
        eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    assert sv.end_type(eng, None, r, 1, seq) == (names[r + 1], f"FASTA 1 position {r + 2}")
    assert sv.end_type(eng, None, r + 1, -1, seq)[0] == names[r + 3]
    assert sv.end_type(eng, None, r, 1, "")[0] is None and "no sequence" in sv.end_type(eng, None, r, 1, "")[1]
    shuf = "".join(np.random.default_rng(0).permutation(list(seq)))
    assert "matches none" in sv.end_type(eng, None, r, 1, shuf)[1]
    other = seq[:r] + ("W" if seq[r] != "W" else "Y") + seq[r + 1:]                # the end residue differs from it
    assert "one register" in sv.end_type(eng, None, r, 1, other)[1]
    assert "ends at" in sv.end_type(eng, None, eng.nres - 1, 1, seq)[1]
    for at, side, want, n_heavy in ((r, 1, names[r + 1], heavy[r + 1]), (r + 2, -1, names[r + 3], heavy[r + 3])):
        out = mz._handle(None, j, eng, "add_residue", dict(residue=at, side=side, by_sequence=True, fasta=seq))
        assert out["typed"] == dict(type=want, by_sequence=True, why=out["typed"]["why"])
        ms._settle(eng)
        mz._handle(None, j, eng, "accept", {})
        rn = int(out["residue"])
        assert str(eng.T.res_name[rn]) == want and len(eng.T.res_atoms[rn]) == n_heavy, (want, eng.T.res_atoms[rn])
    out = mz._handle(None, j, eng, "add_residue", dict(residue=eng.nres - 1, side=1, by_sequence=True, fasta=seq))
    assert out["typed"]["type"] == "ALA" and not out["typed"]["by_sequence"] and "ends at" in out["typed"]["why"]
    mz._handle(None, j, eng, "reject", {})


def test_sugars_on_asn_and_on_a_sugar(glyc):
    """The fragment's two NAG removed (still in the map): NAG on the Asn and the next NAG on it come back where they were."""
    m, _v, _o = glyc
    keep = m.resname.astype(str) != "NAG"
    eng = engine(glyc, mv.subset(m, np.flatnonzero(keep)))
    nag = mv.subset(m, np.flatnonzero(~keep))
    asn = [i for i in range(eng.nres) if str(eng.T.res_name[i]) == "ASN"][0]
    for parent, want in ((asn, "1"), (None, "2")):
        p = parent if parent is not None else eng.nres - 1
        d = mb.add_sugar(eng, p)
        eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"])
        rn = d["residue"]
        assert str(eng.T.res_name[rn]) == "NAG"
        refine_accept(eng, [rn])
        at = eng.T.res_atoms[rn]
        ref = nag.resseq.astype(str) == want
        tr = {str(a): nag.xyz[k] for k, a in zip(np.flatnonzero(ref), nag.name[ref])}
        ring = [a for a in ("C1", "C2", "C3", "C4", "C5", "O5") if a in at and a in tr]
        err = np.sqrt(np.mean([np.sum((eng.x[at[a]] - tr[a]) ** 2) for a in ring]))
        assert err < 1.0, (want, err)
        link = "ND2" if parent is not None else "O4"
        pa = eng.T.res_atoms[p]
        assert abs(np.linalg.norm(eng.x[at["C1"]] - eng.x[pa[link]]) - 1.44) < 0.15
    assert any(k.startswith("NAG-ASN") for k in eng.T.links) and any("BETA1-4" in k for k in eng.T.links)


def test_waters_found_where_they_were(prot):
    """Waters put 2.8 A from O / N atoms of the fragment, in the synthetic map, then removed: find_waters gets them back."""
    m, _v, _o = prot
    g = np.random.default_rng(1)
    from scipy.spatial import cKDTree
    tree = cKDTree(m.xyz)
    pol = np.flatnonzero(np.isin(m.element.astype(str), ("O", "N")))
    pts = []
    for a in g.permutation(pol):
        u = g.normal(size=3)
        p = m.xyz[a] + 2.8 * u / np.linalg.norm(u)
        if tree.query(p)[0] >= 2.7 and all(np.linalg.norm(p - q) > 3.0 for q in pts):
            pts.append(p)
        if len(pts) == 8:
            break
    pts = np.array(pts)
    w = mv.Model(xyz=pts, element=np.array(["O"] * len(pts)), b=np.full(len(pts), 20.0), occ=np.ones(len(pts)),
                 name=np.array(["O"] * len(pts)), resname=np.array(["HOH"] * len(pts)), chain=np.array(["A"] * len(pts)),
                 resseq=np.array([str(900 + k) for k in range(len(pts))]), het=np.ones(len(pts), bool))
    full = mz.cat_models([m, w])
    v, o = synth(full)
    eng = engine((m, v, o), m)
    out = mb.find_waters(eng, level=3.0)
    S = out["sites"]                                    # the page's candidate list: every site with its numbers
    assert len(S) >= len(out["points"]) and all({"xyz", "point", "height", "d_polar", "hbonds", "partner", "partner_d"} <= set(x) for x in S)
    assert all(S[i]["height"] >= S[i + 1]["height"] for i in range(len(S) - 1))
    assert all(x["d_any"] >= mb.SITE_ANY_MIN and x["d_polar"] <= mb.SITE_POLAR_MAX for x in S)
    for x in S:                                         # every listed point is a site; hbonds counts 2.4-3.4 A partners
        assert x["hbonds"] == sum(1 for d in x["partner_d"] if mb.WATER_MIN_A <= d <= mb.WATER_MAX_A)
    found = np.array(out["points"]).reshape(-1, 3)
    d = cKDTree(pts).query(found)[0] if len(found) else np.zeros(0)
    tp = int((d < 0.7).sum())
    assert tp >= 6 and tp >= 0.75 * len(found), (tp, len(found), len(pts))
    n0 = eng.T.n
    d_ = mb.add_atoms(eng, "HOH", found)
    eng.apply_build(d_["a0"], d_["n_old"], d_["new"], d_["what"], accept=True)
    assert eng.T.n == n0 + len(found) and len(eng.T.tether) >= len(found)
    d_ = mb.add_atoms(eng, "MG", [mb.snap(eng, found[0] + 0.5)])         # snapped to the peak it was found at
    eng.apply_build(d_["a0"], d_["n_old"], d_["new"], d_["what"], accept=True)
    assert np.linalg.norm(eng.x[-1] - found[0]) < 0.3 and str(eng.model.resname[-1]) == "MG"
    eng.undo()
    eng.undo()
    assert eng.T.n == n0


def test_cis_trans_round_trip(prot):
    eng = engine(prot)
    r = eng.nres // 2 + 2
    a, b = eng.T.res_atoms[r], eng.T.res_atoms[r + 1]
    om = lambda: float(mb.dihedral(eng.x[a["CA"]], eng.x[a["C"]], eng.x[b["N"]], eng.x[b["CA"]]))   # noqa: E731
    assert abs(om()) > 150
    d = mb.cis_trans(eng, r)
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], omega=d["omega"])
    k = [i for i, q in enumerate(eng.T.omega) if eng.T.atom_res[q[1]] == r][0]
    assert bool(eng.T.omega_cis[k])
    refine_accept(eng, [r - 1, r, r + 1, r + 2])
    a, b = eng.T.res_atoms[r], eng.T.res_atoms[r + 1]
    assert abs(om()) < 90, om()            # on the cis side (the synthetic map is of the trans peptide: it pulls back)
    g = ms.geometry_rmsd(eng, np.flatnonzero(np.isin(eng.T.atom_res, [r, r + 1, r + 2])))
    assert g["bond_rmsd"] < 0.05 and mb._bonded(eng, r + 1, +1), g          # the next peptide stays linked
    eng.undo()
    assert abs(om()) > 150


def test_versions_and_live_numbers(prot, tmp_path):
    eng = engine(prot, tmp=tmp_path)
    eng.on_change = lambda old, new: eng.cc.update(old, new) if eng.cc is not None else None
    s = ms.live(eng, [3, 4])
    assert s["change"]["cc_mask"] == 0 and s["zone"]["residues"] == 2 and 0 < s["model"]["cc_mask"] <= 1
    v1 = mz.save_version(eng, "start")
    r = list(eng.T.res_name).index("LEU")
    d = mb.mutate(eng, r, "PHE")
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"])
    refine_accept(eng, [r])
    d = mb.delete_residue(eng, 1)
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    inc = eng.cc.cc()
    whole = ms.ModelCC(eng).cc()
    assert abs(inc - whole) < 1e-5
    after = snapshot(eng)
    out = mz.restore_version(eng, v1["id"])
    assert out["restored"]["name"] == "start" and eng.T.n == prot[0].xyz.shape[0]
    eng.undo()
    assert same(snapshot(eng), after)
    assert [v["name"] for v in mz.list_versions(eng)] == ["start"]
    st = json.loads(json.dumps(eng.state()))
    e2 = engine(prot, tmp=tmp_path)
    e2.restore(st)
    assert same(snapshot(e2), after)


def test_worker_build_ops(prot, tmp_path):
    """The page's building requests (modelzone._handle): a mutation runs live and is kept by Accept with its refinement as one
    edit; Reject during it takes the mutation back; the stats op; a deletion is one edit at once."""
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))

    def h(op, **q):
        return mz._handle(None, j, eng, op, q)
    n0 = eng.T.n
    r = list(eng.T.res_name).index("VAL")
    out = h("mutate", residue=r, to="TYR")
    assert out["live"] and out["trace"]["n_atoms"] == n0 + 5 and eng.build_open is not None
    time.sleep(0.5)
    rj = h("reject")
    assert eng.T.n == n0 and rj["trace"]["n_atoms"] == n0 and eng.build_open is None
    out = h("mutate", residue=r, to="TYR")
    time.sleep(0.5)
    acc = h("accept")
    assert acc["edits"] == 1 and acc["trace"]["n_atoms"] == n0 + 5
    out = h("delete_residue", residue=r + 4)
    assert out["edits"] == 2 and "trace" in out
    # a residue an undo has just removed, still chosen on the page: the model's numbers without a zone, no refusal
    gone = h("stats", residues=[eng.nres], diameter_a=8.0)["stats"]
    assert "zone" not in gone and gone["model"]
    s = h("stats", residues=[r], diameter_a=8.0)["stats"]
    assert s["zone"]["residues"] >= 2 and s["model"]["cc_mask"] is not None
    u = h("undo")
    assert "trace" in u and u["edits"] == 1
    assert os.path.exists(os.path.join(str(tmp_path), "model_edit", "state.json"))
    # autosave: the model as it is now, as files (written on a thread)
    assert u["autosaved"]["paths"][0].endswith("current.cif") and u["autosaved"]["edits"] == 1
    assert u["autosaved"]["names"][0].endswith("_1edits.cif") and u["autosaved"]["names"][1].endswith(".pdb"), u["autosaved"]
    for name in ("current.cif", "current.pdb"):
        f = os.path.join(str(tmp_path), "model_edit", name)
        for _ in range(100):
            if os.path.exists(f):
                break
            time.sleep(0.05)
        assert os.path.getsize(f) > 0
    w = h("find_waters", level=4.0)
    assert "points" in w
    c = h("coords")
    assert c["trace"]["n_atoms"] == n0 + 5


def test_problems_list_rechecks_where_atoms_left(prot, tmp_path):
    """An undo that removes a water (or any edit that takes atoms away from a place) checks again the residues near the
    place the atoms left: their Q and clashes counted the atom (checking only residues near the present atoms would leave
    the neighbours of a removed water with the Q they had with it)."""
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))

    def h(op, **q):
        return mz._handle(None, j, eng, op, q)

    def fresh():
        return eng.checks._compute(np.arange(eng.nres), eng.x)
    h("problems")
    ca = np.flatnonzero(eng.model.name.astype(str) == "CA")
    p = eng.x[ca[len(ca) // 2]] + np.array([2.2, 0.0, 0.0])      # a water against a C-alpha: its neighbours' Q change
    h("place_atom", point=p.tolist(), vox=False, snap=False, kind="HOH")
    now, q, met = fresh()
    assert eng.checks.qnow == pytest.approx(q, abs=1e-9)
    h("undo")
    now, q, met = fresh()
    assert set(eng.checks.qnow) == set(q)
    for r, v in q.items():
        assert eng.checks.qnow[r] == pytest.approx(v, abs=1e-9), r
    assert eng.checks.now == now


def test_placed_water_keeps_off_the_residues(prot):
    """Place water near a point: the highest map peak that keeps find_waters' distances (a peak on a residue's own atom is
    not taken - snap() alone put a water 1.5 A from a glutamine O, drawn bonded to it); none: refused, naming the atom.
    A water already too close is a To check problem (water_contacts) and is never drawn bonded."""
    from celeris import modelgeom as mg
    m, _v, _o = prot
    o = np.flatnonzero((m.element.astype(str) == "O") & (m.name.astype(str) == "O"))
    from scipy.spatial import cKDTree
    tree = cKDTree(m.xyz)
    site = None
    for a in o:                                       # a free spot 2.8 A from a backbone O
        for u in np.random.default_rng(int(a)).normal(size=(40, 3)):
            p = m.xyz[a] + 2.8 * u / np.linalg.norm(u)
            if tree.query(p)[0] >= 2.7 and np.min(np.linalg.norm(m.xyz[m.element.astype(str) == "C"] - p, axis=1)) >= 3.1:
                site = (a, p)
                break
        if site:
            break
    a, p = site
    w = mv.Model(xyz=p[None], element=np.array(["O"]), b=np.array([20.0]), occ=np.ones(1), name=np.array(["O"]),
                 resname=np.array(["HOH"]), chain=np.array(["A"]), resseq=np.array(["900"]), het=np.ones(1, bool))
    v, orig = synth(mz.cat_models([m, w]))
    eng = engine((m, v, orig), m)
    got = mb.place_site(eng, p + np.array([0.6, 0.0, 0.0]), "HOH")          # near the water's peak: on it
    assert np.linalg.norm(got - p) < 0.8
    with pytest.raises(ValueError, match="no place for a water"):         # on the O's own density: refused
        mb.place_site(eng, m.xyz[a] + np.array([0.3, 0.0, 0.0]), "HOH")
    bad = mv.Model(xyz=(m.xyz[a] + np.array([1.6, 0.0, 0.0]))[None], element=np.array(["O"]), b=np.array([20.0]),
                   occ=np.ones(1), name=np.array(["O"]), resname=np.array(["HOH"]), chain=np.array(["A"]),
                   resseq=np.array(["901"]), het=np.ones(1, bool))
    mm = mz.cat_models([m, bad])
    g = mg.geometry(mm)
    r = len(g["key"]) - 1
    assert g["water_close"][r] < 2.2 and str(g["water_partner"][r])              # (the worst of its neighbours)
    t = dict(name=list(g["name"]), water_close=list(g["water_close"]), water_partner=list(g["water_partner"]))
    assert "water" in mg.residue_problems(t, r) and not mg.residue_problems(t, 0).get("water")
    b = mg.bonds_by_distance(mm)
    assert not ((b == len(mm) - 1).any())                                  # the water bonded to nothing


def test_relabel_chain_numbers_occupancy_b(prot, tmp_path):
    """relabel (Build > Labels, Occupancy · B): a range moved to a new chain ID, numbers shifted / restarted with their
    insertion codes, a number used twice refused, occupancy and B set; one edit each, Undo takes it back."""
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))

    def h(op, **q):
        return mz._handle(None, j, eng, op, q)

    def labels():
        m = eng.edited_model(np.float64)
        return [f"{c}:{str(n).strip()}" for c, n in zip(np.asarray(m.chain).astype(str)[eng.res_start],
                                                       np.asarray(m.resseq).astype(str)[eng.res_start])]
    before = labels()
    ch0 = before[0].split(":")[0]
    h("relabel", residues=[0, 1, 2], chain="Z")
    after = labels()
    assert [x.split(":")[0] for x in after[:3]] == ["Z"] * 3 and after[3:] == before[3:]
    n0 = int(before[0].split(":")[1])
    h("relabel", chains=["Z"], offset=500)
    assert labels()[0] == f"Z:{n0 + 500}"
    h("relabel", chains=["Z"], start=1)
    assert labels()[:3] == ["Z:1", f"Z:{1 + int(before[1].split(':')[1]) - n0}", f"Z:{1 + int(before[2].split(':')[1]) - n0}"]
    with pytest.raises(ValueError, match="already in the model"):        # back into the chain beside its own numbers
        mb.relabel(eng, residues=[0], chain=ch0, offset=int(before[3].split(":")[1]) - 1)
    h("relabel", residues=[4], occ=0.5, b=42.0)
    m = eng.edited_model(np.float64)
    rows = np.flatnonzero(np.asarray(eng.T.atom_res) == 4)
    assert np.allclose(np.asarray(m.occ)[rows], 0.5) and np.allclose(np.asarray(m.b)[rows], 42.0)
    for _ in range(4):
        h("undo")
    assert labels() == before


def test_relabel_refuses_two_changed_residues_on_one_number(prot, tmp_path):
    """Z n1 and A n1 renamed together to chain Y would be two residues Y n1: refused (only the residues outside the
    change were checked)."""
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    m = eng.edited_model(np.float64)
    n = [int(str(x).strip()) for x in np.asarray(m.resseq).astype(str)[eng.res_start[:2]]]
    mz._handle(None, j, eng, "relabel", dict(residues=[0], chain="Z", offset=n[1] - n[0]))
    with pytest.raises(ValueError, match="already in the model"):
        mb.relabel(eng, residues=[0, 1], chain="Y")


def test_check_waters_finds_the_misplaced(prot, tmp_path):
    """Check waters: a water 1.6 A from an O (inside its residue) and one in empty map are listed; one in its own density
    2.8 A from an O is not; Delete these removes them in one edit."""
    from scipy.spatial import cKDTree
    m, _v, _o = prot
    tree = cKDTree(m.xyz)
    o = np.flatnonzero((m.element.astype(str) == "O") & (m.name.astype(str) == "O"))
    g = np.random.default_rng(3)
    good = None
    for a in o:
        for u in g.normal(size=(40, 3)):
            p = m.xyz[a] + 2.8 * u / np.linalg.norm(u)
            if tree.query(p)[0] >= 2.7 and np.min(np.linalg.norm(m.xyz[m.element.astype(str) == "C"] - p, axis=1)) >= 3.1:
                good = p
                break
        if good is not None:
            break
    close = m.xyz[o[0]] + np.array([1.6, 0.0, 0.0])
    far = m.xyz.mean(0) + (m.xyz.max(0) - m.xyz.mean(0)) + 4.0                  # past the model's corner: no density

    def wat(p, n):
        return mv.Model(xyz=np.asarray(p)[None], element=np.array(["O"]), b=np.array([20.0]), occ=np.ones(1), name=np.array(["O"]),
                        resname=np.array(["HOH"]), chain=np.array(["A"]), resseq=np.array([str(n)]), het=np.ones(1, bool))
    v, orig = synth(mz.cat_models([m, wat(good, 900)]))                         # only the good water's density
    full = mz.cat_models([m, wat(good, 900), wat(close, 901), wat(far, 902)])
    eng = engine((full, v, orig), full, tmp=tmp_path)
    out = mb.check_waters(eng, level=1.0)
    keys = {b["key"].split(":")[1] for b in out["bad"]}
    assert out["waters"] == 3 and keys == {"901", "902"}, out
    j = SimpleNamespace(data_path=str(tmp_path))
    mz._handle(None, j, eng, "delete_residues", dict(residues=[b["residue"] for b in out["bad"]]))
    assert mb.check_waters(eng)["waters"] == 1 and not mb.check_waters(eng)["bad"]


def _water_case(m, tmp_path, n=4):
    """An engine on the model m without waters, its map with n waters 2.8 A from its N / O atoms."""
    from scipy.spatial import cKDTree
    tree, g, pts = cKDTree(m.xyz), np.random.default_rng(1), []
    for a in g.permutation(np.flatnonzero(np.isin(m.element.astype(str), ("O", "N")))):
        u = g.normal(size=3)
        p = m.xyz[a] + 2.8 * u / np.linalg.norm(u)
        if tree.query(p)[0] >= 2.7 and all(np.linalg.norm(p - q) > 3.0 for q in pts):
            pts.append(p)
        if len(pts) == n:
            break
    k = len(pts)
    w = mv.Model(xyz=np.array(pts), element=np.array(["O"] * k), b=np.full(k, 20.0), occ=np.ones(k), name=np.array(["O"] * k),
                 resname=np.array(["HOH"] * k), chain=np.array(["A"] * k), resseq=np.array([str(900 + i) for i in range(k)]),
                 het=np.ones(k, bool))
    v, o = synth(mz.cat_models([m, w]))
    return engine((m, v, o), m, tmp=tmp_path), SimpleNamespace(data_path=str(tmp_path))


def test_placed_water_numbers_match_its_site(prot, tmp_path):
    """check_waters numbers=True (the page's Check placed waters): a water put at a find_waters site gets the site's
    distances, partners and about its height (its own atom left out); a second water 2 A away is its near_w and its
    partner; without numbers the result is as before."""
    eng, j = _water_case(prot[0], tmp_path)
    s0 = mb.find_waters(eng, level=1.0)["sites"][0]
    assert mb.check_waters(eng, numbers=True)["placed"] == [] and "placed" not in mb.check_waters(eng)
    mz._handle(None, j, eng, "add_waters", dict(points=[s0["point"]], vox=False))
    out = mb.check_waters(eng, numbers=True)
    assert out["waters"] == 1 and set(out) == {"waters", "bad", "level", "placed"}
    (pw,) = out["placed"]
    for f in ("d_polar", "partner", "d_any", "d_carbon", "partners", "partner_d"):
        assert pw[f] == (pytest.approx(s0[f], abs=0.011) if isinstance(s0[f], float) else s0[f]), (f, pw[f], s0[f])
    assert abs(pw["height"] - s0["height"]) < 0.15 * s0["height"] and pw["near_w"] == [] and pw["key"].endswith("HOH")
    assert np.allclose(pw["xyz"], s0["xyz"], atol=0.01)
    q = np.asarray(s0["point"]) + np.array([2.0, 0.0, 0.0])
    mz._handle(None, j, eng, "add_waters", dict(points=[q.tolist()], vox=False))
    P = mb.check_waters(eng, numbers=True)["placed"]
    assert [x["near_w"] for x in P] == [[[1, 2.0]], [[0, 2.0]]]
    assert any(lab.endswith("HOH O") and d == 2.0 for lab, d in zip(P[0]["partners"], P[0]["partner_d"]))


def test_not_water_sites_stay_dismissed(prot, tmp_path):
    """op not_water: a dismissed site is marked not_water by the next find_waters (within NOT_WATER_A) and left out of its
    points; the list is saved with the session's state; clear brings it back."""
    eng, j = _water_case(prot[0], tmp_path)
    out = mb.find_waters(eng, level=1.0)
    s0 = out["sites"][0]
    assert not any(x["not_water"] for x in out["sites"]) and s0["point"] in out["points"]
    near = (np.asarray(s0["point"]) + [0.5, 0.3, 0.0]).tolist()                 # (the peak found again, a little apart)
    assert mz._handle(None, j, eng, "not_water", dict(points=[near]))["not_water"] == [[round(v, 3) for v in near]]
    out = mb.find_waters(eng, level=1.0)
    assert [x["point"] for x in out["sites"] if x["not_water"]] == [s0["point"]] and s0["point"] not in out["points"]
    st = json.load(open(os.path.join(mz.edit_dir(j), "state.json"), encoding="utf-8"))
    assert st["not_water"] == [[round(v, 3) for v in near]]
    mz._handle(None, j, eng, "not_water", dict(clear=True))
    assert not any(x["not_water"] for x in mb.find_waters(eng, level=1.0)["sites"])


def test_start_ghost_and_moved_residues(prot, tmp_path):
    """Starting model (op start_ghost): per trace atom its position in the job's model; after a peptide flip the residues
    whose atoms moved more than 1 A are listed, the largest move first; a relabelled chain has no start (None)."""
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))

    def h(op, **q):
        return mz._handle(None, j, eng, op, q)
    g0 = h("start_ghost")
    n = h("trace")["trace"]["n_atoms"]
    assert len(g0["xyz"]) == n and all(p is not None for p in g0["xyz"]) and g0["moved"] == []
    h("pepflip", residue=4)
    h("accept")
    g1 = h("start_ghost")
    assert g1["moved"] and {m["residue"] for m in g1["moved"]} & {4, 5}, g1["moved"]
    assert g1["moved"][0]["d"] >= g1["moved"][-1]["d"] > 1.0


def test_difference_finds_a_deleted_side_chain(tmp_path):
    """Go to blob (op difference): the Unexplained density analysis of the present model; a side chain deleted from the
    model while the map holds it is one of the blobs found, at its place, and the result is cached until an edit."""
    from celeris import jobs
    from celeris.project import Project
    from test_modelrefine import _map_job, frag as frag_, perturbed
    p = Project(str(tmp_path / "prj"))
    m0 = mv.subset(frag_("protein"), ~np.isin(frag_("protein").element.astype(str), ("H", "D")))
    v, o = synth(m0, pad=30.0)                                          # (solvent beyond 8 A of the model: its noise)
    v = (v + np.random.default_rng(0).normal(0, 0.05 * float(v.max()), v.shape)).astype(np.float32)   # (a map has noise)
    y = mv.subset(m0, np.arange(len(m0)))
    y.xyz = m0.xyz - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), perturbed(y, 0.3))
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    js = SimpleNamespace(data_path=str(tmp_path))
    m = eng.edited_model(np.float64)
    names = np.asarray(m.resname).astype(str)[eng.res_start]
    big = next(r for r, n in enumerate(names) if n in ("TRP", "TYR", "PHE", "ARG", "LYS", "GLU", "GLN") and 2 < r < len(names) - 2)
    rows = np.flatnonzero(np.asarray(eng.T.atom_res) == big)
    side = m.xyz[rows][~np.isin(np.asarray(m.name).astype(str)[rows], ("N", "CA", "C", "O", "CB"))].mean(0)
    mz._handle(p, js, eng, "delete_side_chain", dict(residue=int(big)))
    out = mz._difference(p, j, eng)
    assert out["blobs"], out
    cen = [np.asarray(b["centroid_vox"]) * eng.apix + np.asarray(eng.origin) for b in out["blobs"][:5]]
    assert min(np.linalg.norm(c - side) for c in cen) < 3.0, (side, cen)
    assert mz._difference(p, j, eng)["cached"]


def test_register_scan_finds_and_undoes_a_shift(prot, tmp_path):
    """Register (op register_scan / shift_register): the true threading of the synthetic chain is in register (z0 >= 3);
    the chain retyped two residues on is found shifted by -2 (z >= 3) and applying -2 brings every residue type back."""
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))

    def h(op, **q):
        return mz._handle(None, j, eng, op, q)
    names0 = np.asarray(eng.T.res_name).astype(str).copy()
    chain = str(np.asarray(eng.model.chain).astype(str)[eng.res_start[0]])
    r0 = h("register_scan", chain=chain)
    assert r0["best"] == 0 and r0["level"] == "in register", r0
    allr = [r for r in range(eng.nres)]
    h("shift_register", residues=allr, shift=2)
    assert (np.asarray(eng.T.res_name).astype(str) != names0).sum() > 10
    r1 = h("register_scan", chain=chain)
    assert r1["best"] == -2 and r1["level"] == "shifted" and r1["z"] >= 3, r1
    h("shift_register", residues=allr, shift=-2)
    now = np.asarray(eng.T.res_name).astype(str)
    assert (now[2:-2] == names0[2:-2]).all()            # (the ends had no type two residues on: they kept theirs)


def test_copy_from_reference_restores_deleted_residues(prot, tmp_path):
    """Copy from reference (op copy_from, modelstretch.copy_from): residues deleted from the chain are copied back from a
    reference file of the same model - superposed by sequence (superpose.py, pdb_align's iterative Kabsch), numbered by
    the paired residues - and refined: back where they were."""
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))

    def h(op, **q):
        return mz._handle(None, j, eng, op, q)
    m0 = eng.edited_model(np.float64)
    ref = os.path.join(str(tmp_path), "ref.cif")
    mv.write_cif(ref, m0)
    ch = str(m0.chain[0])
    nums = [str(m0.resseq[eng.res_start[r]]).strip() for r in range(eng.nres)]
    lo, hi = int(nums[20]), int(nums[25])
    ca0 = {nums[r]: eng.x[eng.T.res_atoms[r]["CA"]].copy() for r in range(20, 26)}
    names0 = np.asarray(eng.T.res_name).astype(str).copy()
    h("delete_residues", residues=list(range(20, 26)))
    assert eng.nres == len(nums) - 6
    out = h("copy_from", ref=ref, ref_chain=ch, chain=ch, lo=lo, hi=hi)
    assert out["superpose"]["offset"] == 0 and out["superpose"]["rmsd"] < 0.05, out["superpose"]
    h("accept")
    assert eng.nres == len(nums)
    now = {str(eng.model.resseq[eng.res_start[r]]).strip(): r for r in range(eng.nres)}
    d = [np.linalg.norm(eng.x[eng.T.res_atoms[now[k]]["CA"]] - x) for k, x in ca0.items()]
    assert max(d) < 0.5, d
    names = np.asarray(eng.T.res_name).astype(str)
    assert (names == names0).all()


def _helix_case():
    """An ideal 16-residue helix of a varied sequence (side chains from the library on the kept backbone) and its map
    (made on the CPU: a GPU's atomic adds differ in the last bits run to run, and the extend / grow tests' inputs stay one)."""
    from celeris import modelstretch as mst
    from celeris.modelzone import cat_models
    seq = "WLKEFAELIRKYMEAL"
    X = mst.ideal_backbone(len(seq), *mst.HELIX) + 30.0
    parts = [mb._make(["N", "CA", "C", "O", "CB"], ["N", "C", "C", "O", "C"], X[i], "ALA", "A", i + 1, 20.0) for i in range(len(seq))]
    m = cat_models(parts)
    v, o = synth(m, dev=torch.device("cpu"))
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    full = mst.apply_thread(eng, list(range(len(seq))), seq, 0)
    m2 = full["new"]
    v, o = synth(m2, dev=torch.device("cpu"))
    return seq, m2, v, o


def test_helix_placed_and_threaded(tmp_path):
    """Place helix (op place_fragment) into the density of 13 deleted residues of a helix finds their axis, direction and
    place (C-alpha within 1 A, at most one residue along); thread on a longer sequence finds the matching offset (z >= 2),
    and apply_thread gives the fragment those types and numbers."""
    from celeris import modelstretch as mst
    seq, m, v, o = _helix_case()
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))

    def h(op, **q):
        return mz._handle(None, j, eng, op, q)
    ca = np.array([eng.x[eng.T.res_atoms[r]["CA"]] for r in range(eng.nres)])
    h("delete_residues", residues=list(range(3, 16)))
    out = h("place_fragment", point=ca[3:].mean(0).tolist(), vox=False, n=13)
    h("accept")
    new = list(range(3, eng.nres))
    assert len(new) == 13 and out["search"]["direction_margin"] > 0, out["search"]
    got = np.array([eng.x[eng.T.res_atoms[r]["CA"]] for r in new])
    best = min((np.sqrt(((got[max(0, -s):13 - max(0, s)] - ca[3 + max(0, s):16 + min(0, s)]) ** 2).sum(1).mean()), s)
               for s in (-1, 0, 1))
    assert best[0] < 1.0, best
    flank = "MSTPGNDQ"
    full = flank + seq + "GSDNPQ"
    th = h("thread", residues=new, sequence=full)
    assert th["best"] == len(flank) + 3 + best[1] and th["z"] >= 2.0, (th, best)
    with pytest.raises(ValueError, match="already"):     # numbers A 1-13 into chain A, which keeps A 1-3: refused
        h("apply_thread", residues=new, sequence=full, offset=0, chain="A")
    h("apply_thread", residues=new, sequence=full, offset=th["best"])
    names = np.asarray(eng.T.res_name).astype(str)[new]
    assert [n for n in names] == mst._one_to_three(full[th["best"]:th["best"] + 13])


def test_extend_prior_at_a_chain_end(tmp_path):
    """extend's secondary-structure prior is found at a chain end made by a deletion (the end residue has no psi there):
    a helix's end gives the helix prior, and add_residue with it keeps the new residue helical in a helix map."""
    from celeris import modelstretch as mst
    seq, m, v, o = _helix_case()
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    mz._handle(None, j, eng, "delete_residues", {"residues": list(range(10, 16))})
    prior = mst.helix_prior(eng, 9, +1)
    assert prior is not None and prior[0] < -50 and prior[1] < -30, prior
    assert mst.helix_prior(eng, 0, -1) is not None
    assert mst.chain_back(eng, 9, +1, 3) == [9, 8, 7, 6]
    d = mb.add_terminal(eng, 9, +1, prior=prior)
    assert d["what"].startswith("add ALA")


def test_extend_step_rebuilds_a_deleted_helix_end(tmp_path):
    """Extend (op extend_step, one residue per call): the helix's last 6 residues deleted, grown back from residue 9 by
    the sequence (the chain aligned to it gives the next types): each kept residue lands within 1 A of where it was, has
    its type, and the walk stops past the helix's end (the map ends there) with that residue taken back."""
    seq, m, v, o = _helix_case()
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    ca0 = np.array([eng.x[eng.T.res_atoms[r]["CA"]] for r in range(eng.nres)])
    names0 = np.asarray(eng.T.res_name).astype(str).copy()
    mz._handle(None, j, eng, "delete_residues", {"residues": list(range(10, 16))})
    r, floor, kept = 9, None, []
    for _ in range(8):
        out = mz._handle(None, j, eng, "extend_step", {"residue": r, "sequence": seq, "floor": floor})
        floor = out["floor"]
        if not out["kept"]:
            break
        r = out["residue"]
        kept.append(r)
    assert len(kept) >= 4, (kept, out)
    for rr in kept:
        assert str(eng.T.res_name[rr]) == names0[rr]
        assert np.linalg.norm(eng.x[eng.T.res_atoms[rr]["CA"]] - ca0[rr]) < 1.0
    assert eng.nres <= 16 and eng.live is None and eng.build_open is None


def test_extend_step_follows_a_helix_into_a_strand(tmp_path):
    """A helix, then an end residue at phi -115 (within the helix prior's widened end band, modelstretch.END_PHI_MIN) and
    a strand after it: the step's helix-prior pose fits the map far worse than the free one (by more than END_BAND_GAP),
    so the free one is kept and the new residue lands on the strand (helical pose 2.7 A off)."""
    from celeris import modelstretch as mst
    tors = [mst.HELIX] * 6 + [(-115.0, 125.0)] + [mst.STRAND] * 5
    N, CA = np.zeros(3), np.array([1.458, 0.0, 0.0])
    C = mb.place(np.array([0.0, 1.0, 0.0]), N, CA, 1.525, 111.0, tors[0][0])
    idl, X = mb.ideal("ALA"), []
    for i, (phi, psi) in enumerate(tors):                  # (ideal_backbone with torsions per residue)
        Nn = mb.place(N, CA, C, 1.329, 116.2, psi)
        X.append(np.stack([N, CA, C, mb.place(N, CA, C, 1.231, 120.1, psi + 180.0), mb._cb(N[None], CA[None], C[None], idl)[0]]))
        if i + 1 < len(tors):
            CAn = mb.place(CA, C, Nn, 1.458, 121.7, 180.0)
            N, CA, C = Nn, CAn, mb.place(C, Nn, CAn, 1.525, 111.0, tors[i + 1][0])
    m = mz.cat_models([mb._make(["N", "CA", "C", "O", "CB"], ["N", "C", "C", "O", "C"], x + 30.0, "ALA", "A", i + 1, 20.0)
                       for i, x in enumerate(X)])
    v, o = synth(m, dev=torch.device("cpu"))
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    ca0 = np.array([eng.x[eng.T.res_atoms[r]["CA"]] for r in range(eng.nres)])
    mz._handle(None, j, eng, "delete_residues", {"residues": list(range(7, 12))})
    prior = mst.helix_prior(eng, 6, +1)
    assert prior is not None and len(prior) == 4, prior                 # (the end's phi is in the band)
    d = mb.add_terminal(eng, 6, +1, prior=prior)
    assert d["search"]["prior"] == "overruled" and d["search"]["gap"] > mst.END_BAND_GAP, d["search"]
    out = mz._handle(None, j, eng, "extend_step", {"residue": 6, "to": "ALA"})
    assert out["kept"] and np.linalg.norm(eng.x[eng.T.res_atoms[7]["CA"]] - ca0[7]) < 0.6


def test_fill_gap_closes_a_deleted_middle(tmp_path):
    """Fill gap (op fill_gap): 6 residues deleted from the middle of a helix are grown back from both ends with their
    types from the sequence, the junction rebuilt and closed (C - N < 1.6 A), every residue within 1 A of where it was."""
    from celeris import modelstretch as mst
    from celeris.webapp_jobs import EditedModelResponse
    seq, m, v, o = _helix_case()
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    ca0 = np.array([eng.x[eng.T.res_atoms[r]["CA"]] for r in range(eng.nres)])
    names0 = np.asarray(eng.T.res_name).astype(str).copy()
    mz._handle(None, j, eng, "delete_residues", {"residues": list(range(5, 11))})
    g = mst.gap_ends(eng, 4)
    assert g["m"] == 6 and (g["na"], g["nb"]) == (5, 12), g
    out = mz._handle(None, j, eng, "fill_gap", {"residue": 4, "sequence": seq})
    revision = out["autosaved"]["revision"]
    assert revision == eng.files_revision
    os.close(EditedModelResponse(os.path.join(mz.edit_dir(j), "current.cif"), revision=revision)._open_fd())
    assert out["remaining"] == 0 and out["closed"], {k: out[k] for k in ("built_n", "built_c", "remaining", "c_n_a", "stopped")}
    assert eng.nres == 16 and (np.asarray(eng.T.res_name).astype(str) == names0).all()
    d = [np.linalg.norm(eng.x[eng.T.res_atoms[r]["CA"]] - ca0[r]) for r in range(16)]
    assert max(d) < 1.0, np.round(d, 2)
    with pytest.raises(ValueError, match="chain break"):    # (filled: no break there any more)
        mz._handle(None, j, eng, "fill_gap", {"residue": 4, "types": "AAA"})


def test_fill_gap_answer_names_its_accepts_checks(tmp_path):
    """In the editing worker (its re-check thread) Fill gap's answer carries the newest of its accepts' check numbers
    (modelzone.newest_check, as serve answers): the page asks for them and gets the residues of every accept since
    the edit before - the gap's - not a list left as it was before the gap was filled."""
    from celeris import modelstats as ms
    from celeris.modelrecheck import Rechecker
    seq, m, v, o = _helix_case()
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    rw = mz._RWLock()
    eng.rechecks = R = Rechecker(eng, rw)
    R.build()
    ms.ensure(eng, cc=False)
    with rw.write():
        mz._handle(None, j, eng, "delete_residues", {"residues": list(range(5, 11))})
    assert R.wait(None, 120)
    g0 = R.done
    with rw.write():
        out = mz._handle(None, j, eng, "fill_gap", {"residue": 4, "sequence": seq})
        assert not out.get("checking") or out["checking"] < R.gen   # (what the op itself returns: not its newest)
        mz.newest_check(eng, g0, out)
    assert out["remaining"] == 0 and out["checking"] == R.gen > g0 + 1
    assert R.wait(out["checking"], 120)
    res = R.result(since=g0)
    got = {it["r"] for it in res["problems"]["items"]}
    assert not res["full"] and set(range(5, 11)) <= got, sorted(got)
    R.close()


def _ligand_case(code, path=""):
    """The protein fragment and a molecule (its ideal coordinates, turned and put 9 A out from the protein's surface)
    in one synthetic map; returns (protein, map, origin, the molecule's names, its true coordinates)."""
    from celeris import modelligand as ml
    from celeris.modelstretch import _rot_axis
    from scipy.spatial import cKDTree
    m = heavy(frag("protein"))
    T = ml.template(SimpleNamespace(root=os.path.join(os.path.dirname(__file__), "data")), code, path)
    X = T["xyz"] @ _rot_axis(np.array([1.0, 2.0, 0.5]), 0.9).T
    c0, cm = np.asarray(m.xyz, float).mean(0), np.asarray(m.xyz, float)
    u = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    for s in np.arange(4.0, 40.0, 0.5):                 # just clear of the protein (no atom within 3.4 A)
        Y = X + c0 + s * u
        if cKDTree(cm).query(Y)[0].min() > 3.4:
            break
    lig = mb._make(T["atoms"], T["el"], Y, T["name"], "B", 900, 20.0, het=True)
    v, o = synth(mz.cat_models([m, lig]))
    return m, v, o, T, Y


@pytest.mark.parametrize("code,path", [("", "ccd/STI.cif"), ("", "ccd/HEM.cif"), ("ATP", "")])
def test_place_ligand_back_into_its_density(tmp_path, code, path):
    """Place ligand (op place_ligand, modelligand): a molecule taken out of the synthetic map's model is found again
    near the point - every heavy atom within 1 A of where it was (by name) after the search and refinement - for a
    flexible CCD-only molecule (imatinib, 6 rotatable bonds), heme and a library one (ATP)."""
    m, v, o, T, Y = _ligand_case(code, path)
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    prj = SimpleNamespace(root=os.path.join(os.path.dirname(__file__), "data"))
    out = mz._handle(prj, j, eng, "place_ligand", dict(point=(Y.mean(0) + [1.0, -0.8, 0.5]).tolist(), vox=False,
                                                       code=code, path=path))
    assert out["search"]["poses"] >= 1, out
    import time as _t
    for _ in range(600):
        if eng.live is None or getattr(eng.live, "phase", "") in ("settled", "failed"):
            break
        _t.sleep(0.05)
    mz._handle(prj, j, eng, "accept", {})
    r = eng.nres - 1
    at = eng.T.res_atoms[r]
    assert str(eng.T.res_name[r]) == T["name"] and len(at) == len(T["atoms"])
    d = np.array([np.linalg.norm(eng.x[at[a]] - Y[k]) for k, a in enumerate(T["atoms"])])
    assert np.median(d) < 0.6 and np.percentile(d, 90) < 1.0, np.round(np.sort(d)[-6:], 2)


@pytest.mark.parametrize("path,span", [("ccd/CRO.cif", 3), ("ccd/TYI.cif", 1)])
def test_replace_residues_by_a_ccd_residue(prot, tmp_path, path, span):
    """Modify (op replace_residues): GFP's chromophore (CRO) for three residues and diiodotyrosine (TYI) for one, both from
    the CCD only. A model with them (the tool's own placement) gives the map; from the plain residues the tool places
    them again - atoms within 1 A of the first placement by name - and after refinement the links to the neighbours
    are peptide bonds (C - N 1.33 +- 0.15 A: restraints' link for self-restrained residues)."""
    from celeris import modelligand as ml
    m0, v0, o0 = prot
    prj = SimpleNamespace(root=os.path.join(os.path.dirname(__file__), "data"))
    T = ml.template(prj, "", path)
    from scipy.spatial import cKDTree
    eng0 = mz.ZoneEngine(m0, v0, APIX, o0, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    r1 = 20
    d = ml.replace_residues(eng0, r1, r1 + span - 1, T)
    # the residues the placed molecule clashes with (not its neighbours) taken out of both models: a chromophore sits in
    # a cavity of its barrel, not in the middle of a random fragment's other residues
    mm = eng0.edited_model(np.float64)
    keys = np.char.add(np.asarray(mm.chain).astype(str), np.char.add(":", np.char.strip(np.asarray(mm.resseq).astype(str))))
    near = cKDTree(np.asarray(d["new"].xyz)).query(np.asarray(mm.xyz))[0] < 3.2
    span_keys = set(keys[d["a0"]:d["a0"] + d["n_old"]])
    nb_keys = {keys[d["a0"] - 1], keys[min(len(mm) - 1, d["a0"] + d["n_old"])]}
    drop = set(keys[near]) - span_keys - nb_keys
    keep_mm = np.flatnonzero(~np.isin(keys, list(drop)))
    rows = np.arange(len(mm))
    before = keep_mm[keep_mm < d["a0"]]
    after = keep_mm[keep_mm >= d["a0"] + d["n_old"]]
    truth = mz.cat_models([mv.subset(mm, before), d["new"], mv.subset(mm, after)])
    k0 = np.char.add(np.asarray(m0.chain).astype(str), np.char.add(":", np.char.strip(np.asarray(m0.resseq).astype(str))))
    m1 = mv.subset(m0, np.flatnonzero(~np.isin(k0, list(drop))))
    r1 = r1 - len({k for k in drop if k in set(keys[:d["a0"]])})
    del rows
    v, o = synth(truth)
    eng = mz.ZoneEngine(m1, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    mz._handle(prj, j, eng, "replace_residues", dict(residues=[r1, r1 + span - 1], path=path))
    import time as _t
    for _ in range(600):
        if eng.live is None or getattr(eng.live, "phase", "") in ("settled", "failed"):
            break
        _t.sleep(0.05)
    mz._handle(prj, j, eng, "accept", {})
    assert str(eng.T.res_name[r1]) == T["name"]
    at = eng.T.res_atoms[r1]
    ref = {str(n).strip(): d["new"].xyz[k] for k, n in enumerate(d["new"].name)}
    dd = np.array([np.linalg.norm(eng.x[at[a]] - ref[a]) for a in at if a in ref])
    # (the first placement's ends sit ~2.5 A from the neighbours - the CCD's ideal shape - and refinement closes them:
    #  the whole residue moves up to ~1 A with them)
    assert len(dd) == len(ref) and np.median(dd) < 0.7 and dd.max() < 1.2, np.round(np.sort(dd)[-5:], 2)
    prev_c = eng.x[eng.T.res_atoms[r1 - 1]["C"]]
    next_n = eng.x[eng.T.res_atoms[r1 + 1]["N"]]
    cn1 = np.linalg.norm(eng.x[at[T["nterm"]]] - prev_c)
    cn2 = np.linalg.norm(eng.x[at[T["cterm"]]] - next_n)
    assert abs(cn1 - 1.33) < 0.15 and abs(cn2 - 1.33) < 0.15, (cn1, cn2)


def _na_model(names, form, duplex=False, chain="R", shift=(0.0, 0.0, 0.0)):
    from celeris import modelna as mna
    s1 = mna.strand(names, form)
    parts = [s1] + ([mna.partner(s1, form)] if duplex else [])
    ms = []
    for pi, p in enumerate(parts):
        for k, (nm, A, X) in enumerate(p):
            ms.append(mb._make(A, [a[0] for a in A], X + np.asarray(shift), nm, chain if pi == 0 else "S", k + 1, 20.0))
    return mz.cat_models(ms)


@pytest.mark.parametrize("kind", ["rna", "dna"])
def test_add_nucleotides_back_at_a_strand_end(tmp_path, kind):
    """Add nucleotide (op add_nucleotide, modelna): an ideal 8-nt strand's last two nucleotides deleted and added back by
    the helix form's step (A-RNA / B-DNA) in its synthetic map: each within 1 A of where it was (by atom), the O3' - P
    links 1.6 +- 0.15 A after refinement; one added at the 5' end too."""
    from celeris import modelna as mna
    names = mna.one_to_names("GGACUCCA", kind)
    m = _na_model(names, "A" if kind == "rna" else "B")
    v, o = synth(m)
    truth = {(str(m.resseq[i]).strip(), str(m.name[i]).strip()): np.asarray(m.xyz[i], float) for i in range(len(m))}
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    import time as _t

    def h(op, **q):
        out = mz._handle(None, j, eng, op, q)
        for _ in range(600):
            if eng.live is None or getattr(eng.live, "phase", "") in ("settled", "failed"):
                break
            _t.sleep(0.05)
        if eng.live is not None or eng.build_open is not None:
            mz._handle(None, j, eng, "accept", {})
        return out
    h("delete_residues", residues=[6, 7])
    h("add_nucleotide", residue=5, to=names[6][-1], side=1)
    h("add_nucleotide", residue=6, to=names[7][-1], side=1)
    h("delete_residues", residues=[0])
    h("add_nucleotide", residue=0, to=names[0][-1], side=-1)
    assert eng.nres == 8 and [str(n) for n in eng.T.res_name] == names
    num = np.char.strip(np.asarray(eng.model.resseq).astype(str))
    d = [np.linalg.norm(eng.x[k] - truth[(num[k], str(eng.model.name[k]).strip())]) for k in range(eng.T.n)
         if (num[k], str(eng.model.name[k]).strip()) in truth and num[k] in ("1", "7", "8")]
    assert np.median(d) < 0.5 and np.percentile(d, 95) < 1.0, (np.median(d), np.percentile(d, 95))
    for r in range(7):
        a, b = eng.T.res_atoms[r], eng.T.res_atoms[r + 1]
        assert abs(np.linalg.norm(eng.x[a["O3'"]] - eng.x[b["P"]]) - 1.6) < 0.15


def test_place_dna_duplex_into_its_density(prot, tmp_path):
    """Place nucleic acid (op place_na): a 10-bp ideal B-DNA duplex next to the protein fragment in the synthetic map,
    placed again from its sequence at its centre: both strands' atoms within 1 A of where they were (median 0.5 A)."""
    from celeris import modelna as mna
    from scipy.spatial import cKDTree
    m0, _v, _o = prot
    names = mna.one_to_names("GCGATCGCAT", "dna")
    c0 = np.asarray(m0.xyz, float).mean(0)
    for s in np.arange(8.0, 60.0, 1.0):
        dna = _na_model(names, "B", duplex=True, chain="D", shift=(0, 0, 0))
        X = np.asarray(dna.xyz, float)
        sh = c0 + np.array([s, 0, 0]) - X.mean(0)
        if cKDTree(np.asarray(m0.xyz, float)).query(X + sh)[0].min() > 3.5:
            break
    from dataclasses import replace
    dna = replace(dna, xyz=X + sh)
    v, o = synth(mz.cat_models([m0, dna]))
    eng = mz.ZoneEngine(m0, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    n0 = eng.nres
    mz._handle(None, j, eng, "place_na", dict(point=(X + sh).mean(0).tolist(), vox=False, sequence="GCGATCGCAT",
                                               kind="dna", duplex=True))
    new = np.arange(n0, eng.nres)                       # (the op's "residues" is its refinement zone's, neighbours too)
    rows = np.flatnonzero(np.isin(np.asarray(eng.T.atom_res), new))
    truth = np.asarray(dna.xyz, float)
    d = cKDTree(truth).query(eng.x[rows])[0]
    assert len(rows) == len(truth) and np.median(d) < 0.5 and np.percentile(d, 90) < 1.0, (np.median(d), np.percentile(d, 90))


def test_covalent_ligand_on_a_serine(prot, tmp_path):
    """Place ligand with a bond (op place_ligand link=[residue, OG, S]): phenylmethanesulfonyl (PMS, CCD only) on a
    serine's OG - its leaving O3S dropped - placed from the bond alone into the map of an earlier placement: atoms within
    1 A of it, and after refinement the S - OG bond restrained (restraints' covalent link) at 1.58 +- 0.08 A."""
    from celeris import modelligand as ml
    m0, v0, o0 = prot
    prj = SimpleNamespace(root=os.path.join(os.path.dirname(__file__), "data"))
    names = np.asarray(m0.resname).astype(str)
    eng0 = mz.ZoneEngine(m0, v0, APIX, o0, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    r = next(i for i in range(eng0.nres) if str(eng0.T.res_name[i]) == "SER" and i > 15)
    T = ml.template(prj, "", "ccd/PMS.cif")
    d = ml.place(eng0, T, None, 0, None, link=[r, "OG", "S"])
    assert "O3S" not in np.asarray(d["new"].name).astype(str).tolist()
    truth = mz.cat_models([eng0.edited_model(np.float64), d["new"]])
    v, o = synth(truth)
    eng = mz.ZoneEngine(m0, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    mz._handle(prj, j, eng, "place_ligand", dict(path="ccd/PMS.cif", link=[r, "OG", "S"]))
    import time as _t
    for _ in range(600):
        if eng.live is None or getattr(eng.live, "phase", "") in ("settled", "failed"):
            break
        _t.sleep(0.05)
    mz._handle(prj, j, eng, "accept", {})
    rl = eng.nres - 1
    at = eng.T.res_atoms[rl]
    ref = {str(n).strip(): d["new"].xyz[k] for k, n in enumerate(d["new"].name)}
    dd = np.array([np.linalg.norm(eng.x[at[a]] - ref[a]) for a in at])
    # (the search finds the first placement within 0.1 A; refinement then moves it up to ~1 A - that placement was made
    #  in a map without the ligand and is not refined itself)
    assert np.median(dd) < 0.8 and dd.max() < 1.3, np.round(np.sort(dd), 2)
    og = eng.T.res_atoms[r]["OG"]
    assert (min(og, at["S"]), max(og, at["S"])) in {tuple(b) for b in np.asarray(eng.T.bonds).tolist()}
    assert abs(np.linalg.norm(d["new"].xyz[list(np.asarray(d["new"].name).astype(str)).index("S")] - eng0.x[og]) - 1.58) < 0.02
    assert abs(np.linalg.norm(eng.x[at["S"]] - eng.x[og]) - 1.58) < 0.08   # (a sulfonate ester's S - O; 1.71: radii sum)


def test_reference_overlay_superposes_by_sequence(prot, tmp_path):
    """Reference (op reference_ghost): the model itself, turned and shifted and with a chain renamed, as a reference file
    comes back onto the model - every heavy atom within 0.01 A of its own position (voxels), its bonds drawn."""
    from dataclasses import replace
    from celeris.modelstretch import _rot_axis
    m0, v0, o0 = prot
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    R = _rot_axis(np.array([0.2, 1.0, -0.4]), 1.1)
    m = eng.written_model()
    moved = replace(m, xyz=np.asarray(m.xyz, float) @ R.T + [30.0, -12.0, 7.0], chain=np.array(["Q"] * len(m)))
    ref = os.path.join(str(tmp_path), "ref.cif")
    mv.write_cif(ref, moved)
    out = mz._handle(None, j, eng, "reference_ghost", dict(ref=ref))
    assert out["rmsd"] < 0.01 and out["chains"][0]["identity"] == 1.0, {k: out[k] for k in ("rmsd", "n", "chains")}
    X = np.asarray(out["xyz"]).reshape(-1, 3)
    keep = ~np.isin(np.char.upper(np.asarray(m.element).astype(str)), ["H", "D"])
    vox = (np.asarray(m.xyz, float)[keep] - eng.origin) / eng.apix
    assert np.abs(X - vox).max() * eng.apix < 0.01 and len(out["pairs"]) > len(X)


def test_alternate_conformers_kept_through_editing(prot, tmp_path):
    """Alternate conformers (modelval.park_alternates / unpark, plan 3.3): a residue with side-chain conformers A (0.6)
    and B (0.4) opens in the editor (it refused: "multiple positions"), A is edited, B is written back after its residue
    with its altloc and occupancy, moved with the backbone when the residue is refined; a mutated residue drops B."""
    from dataclasses import replace
    m0, v0, o0 = prot
    m = m0
    names = np.asarray(m.name).astype(str)
    rn = np.asarray(m.resname).astype(str)
    num = np.char.strip(np.asarray(m.resseq).astype(str))
    target = next(n for n, r in zip(num, rn) if r in ("LEU", "LYS", "GLU", "ARG", "MET", "GLN"))
    rows = np.flatnonzero(num == target)
    side = rows[~np.isin(names[rows], ["N", "CA", "C", "O", "CB"])]
    alt = np.full(len(m), "", dtype="U1")
    alt[side] = "A"
    occ = np.ones(len(m))
    occ[side] = 0.6
    B = mv.subset(m, side)
    B = replace(B, xyz=np.asarray(B.xyz, float) + [0.0, 1.2, 0.0], altloc=np.full(len(side), "B"), occ=np.full(len(side), 0.4))
    mA = replace(m, altloc=alt, occ=occ)
    full = mz.cat_models([mA, B])
    order = np.argsort(np.r_[np.arange(len(mA)) * 2.0, np.full(len(B), rows[-1] * 2.0 + 1.0)], kind="stable")
    full = mv.subset(full, order)
    eng = mz.ZoneEngine(full, v0, APIX, o0, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    assert eng.trace()["n_atoms"] == eng.T.n            # (the page's indices are the edited atoms', B drawn aside)
    eng.edit_path = str(tmp_path)
    assert eng.parked is not None and len(eng.parked["model"]) == len(side)
    w0 = eng.written_model()
    assert len(w0) == len(full) and (np.asarray(w0.altloc).astype(str) == "B").sum() == len(side)
    j = SimpleNamespace(data_path=str(tmp_path))
    r = int(np.flatnonzero(np.char.strip(np.asarray(eng.model.resseq).astype(str))[eng.res_start] == target)[0])
    ca0 = eng.x[eng.T.res_atoms[r]["CA"]].copy()
    eng.x[eng.T.res_atoms[r]["N"]] += [0.3, 0, 0]                 # the backbone moved (as a refinement would)
    eng.x[eng.T.res_atoms[r]["CA"]] += [0.3, 0, 0]
    eng.x[eng.T.res_atoms[r]["C"]] += [0.3, 0, 0]
    if "CB" in eng.T.res_atoms[r]:
        eng.x[eng.T.res_atoms[r]["CB"]] += [0.3, 0, 0]
    w1 = eng.written_model()
    bnow = np.asarray(w1.xyz, float)[np.asarray(w1.altloc).astype(str) == "B"]
    assert np.allclose(bnow - np.asarray(B.xyz, float), [0.3, 0, 0], atol=1e-3)
    del ca0
    mz._handle(None, j, eng, "mutate", dict(residue=r, to="ALA"))
    for _ in range(600):
        if eng.live is None or getattr(eng.live, "phase", "") in ("settled", "failed"):
            break
        __import__("time").sleep(0.05)
    mz._handle(None, j, eng, "accept", {})
    assert (np.asarray(eng.written_model().altloc).astype(str) == "B").sum() == 0


def test_ligand_from_smiles(tmp_path):
    """A ligand from a SMILES (RDKit, optional: skipped without it): aspirin's 13 heavy atoms with their bond orders (an
    aromatic ring), rotatable bonds found, and placed back into the synthetic map of its own placement within 1 A."""
    pytest.importorskip("rdkit")
    from celeris import modelligand as ml
    from scipy.spatial import cKDTree
    T = ml.template(None, smiles="CC(=O)Oc1ccccc1C(=O)O", name="AIN")
    assert T["name"] == "AIN" and len(T["atoms"]) == 13 and sum(o == 4 for *_, o in T["bonds"]) == 6 and len(T["rot"]) >= 2
    m = heavy(frag("protein"))
    c0, cm = np.asarray(m.xyz, float).mean(0), np.asarray(m.xyz, float)
    u = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    for s in np.arange(4.0, 40.0, 0.5):
        Y = T["xyz"] + c0 + s * u
        if cKDTree(cm).query(Y)[0].min() > 3.4:
            break
    v, o = synth(mz.cat_models([m, mb._make(T["atoms"], T["el"], Y, "AIN", "B", 900, 20.0, het=True)]))
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    d = ml.place(eng, T, Y.mean(0) + [0.8, 0.0, -0.6])
    X = np.asarray(d["new"].xyz)
    assert np.median(np.linalg.norm(X - Y, axis=1)) < 0.6, np.round(np.linalg.norm(X - Y, axis=1), 2)


def test_symmetry_copies(prot, tmp_path):
    """Symmetry copies (op symmetry_copies, modelstretch.symmetry_copies): chain A copied by C2 about a stated centre is
    the exact image (180 deg about z through it) as a new chain; applying it again adds nothing (the copy is there); D2
    adds the other two copies only; Undo takes them back."""
    from celeris import modelstretch as mst
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))

    def h(op, **q):
        return mz._handle(None, j, eng, op, q)
    m0 = eng.edited_model(np.float64)
    ch = str(m0.chain[0])
    n0, nres0 = len(m0), eng.nres
    c = mst.map_centre(eng) + np.array([25.0, 25.0, 0.0])          # (the fragment sits on the box centre: axes beside it)
    out = h("symmetry_copies", chains=[ch], symmetry="C2", centre=c.tolist(), vox=False)
    assert out["search"]["copies"] and out["search"]["skipped"] == 0
    new_ch = out["search"]["copies"][0]
    m1 = eng.edited_model(np.float64)
    assert len(m1) == 2 * n0 and eng.nres == 2 * nres0
    a, b = m1.chain.astype(str) == ch, m1.chain.astype(str) == new_ch
    want = (m1.xyz[a] - c) * np.array([-1.0, -1.0, 1.0]) + c
    assert np.abs(m1.xyz[b] - want).max() < 1e-3
    assert (m1.name.astype(str)[a] == m1.name.astype(str)[b]).all()
    with pytest.raises(ValueError, match="there already"):
        h("symmetry_copies", chains=[ch], symmetry="C2", centre=c.tolist(), vox=False)
    out = h("symmetry_copies", chains=[ch], symmetry="D2", centre=c.tolist(), vox=False)
    assert len(out["search"]["copies"]) == 2 and out["search"]["skipped"] == 1
    assert len(eng.edited_model(np.float64)) == 4 * n0
    eng.undo()
    eng.undo()
    assert len(eng.edited_model(np.float64)) == n0
    ops = mst.symmetry_operators("C1", rise=4.75, twist=-1.2, n_helical=2)
    assert len(ops) == 5 and abs(ops[1][1][2] - 4.75) < 1e-9
    d = mst.symmetry_copies(eng, [ch], "C1", rise=60.0, twist=10.0, n_helical=40, centre=c)   # 80 copies: two-letter IDs
    ids = d["search"]["copies"]
    got = set(np.asarray(d["new"].chain).astype(str).tolist())
    assert len(ids) == 80 and len(set(ids)) == 80 and got == set(ids), (len(ids), len(got))


@pytest.mark.parametrize("seq,form,kind", [("GCGATCGCAT", "B", "dna"), ("GGACUCCAGU", "A", "rna")])
def test_base_pairs_and_pucker_on_ideal_duplexes(seq, form, kind):
    """Base pairs (modelrestr.base_pairs) of an ideal duplex: every pair found (G-C 3 H-bonds, A-U / A-T 2) at its
    standard distances; the H-bond restraint snapshot (make_ss) holds them with their own targets. The sugar-pucker check
    (modelgeom.sugar_pucker, RNA only as MolProbity's) flags none of the ideal A-RNA sugars, and one turned C2'-endo by
    its delta (its 3' P still says C3'-endo) is flagged."""
    from celeris import modelna as mna
    from celeris import modelrestr as mr
    from celeris import modelgeom as mg
    names = mna.one_to_names(seq, kind)
    m = _na_model(names, form, duplex=True)
    bp = mr.base_pairs(m.xyz, m)
    gc = sum(c in "GC" for c in seq)
    assert len(bp) == 3 * gc + 2 * (len(seq) - gc), len(bp)
    d = np.array([np.linalg.norm(m.xyz[a] - m.xyz[b]) - d0 for a, b, d0 in bp])
    assert np.abs(d).max() < 0.45, d
    v, o = synth(m)
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    n = eng.restr.make_ss(eng)
    assert n >= len(bp) and sum(len(p) == 3 for p in eng.restr.ss["pairs"]) == len(bp)
    rows = [r for r in eng.restr.pairs(eng) if r[6] == 1]
    assert all(i is not None and j is not None for i, j, *_ in rows)
    pk = mg.sugar_pucker(m)
    if kind == "dna":
        assert not np.isfinite(pk["pperp"]).any()        # (not judged)
        return
    assert int(np.isfinite(pk["pperp"][:len(seq)]).sum()) == len(seq) - 1 and int(pk["out"].sum()) == 0, list(pk["what"])
    from celeris import modeltools as mt
    from dataclasses import replace
    r = mg.residues(m)
    at = {nm_: k for k, nm_ in enumerate(m.name.astype(str)) if r["atom_res"][k] == 3}
    x = np.asarray(m.xyz, float).copy()
    b, c = x[at["C4'"]], x[at["C3'"]]
    now = float(mg.dihedral(x[at["C5'"]], b, c, x[at["O3'"]]))
    for to, word in ((112.0, "neither pucker"), (140.0, "C2'-endo")):
        y = x.copy()
        y[[at["O3'"]]] = mt._rot(y[[at["O3'"]]], c, c - b, np.radians(to - now))
        pk2 = mg.sugar_pucker(replace(m, xyz=y))
        assert pk2["out"][3] == 1 and word in pk2["what"][3] and "C3'-endo" in pk2["what"][3], (to, pk2["what"][3], pk2["pperp"][3])


def test_merge_of_three_conformers_gives_the_whole_occupancy(prot):
    """alt_merge on a residue with conformers A (0.4), B (0.3) and C (0.3): the edited one gets the residue's whole
    occupancy back (it got A + the mean over B's and C's atoms: 0.7)."""
    from dataclasses import replace
    m, v0, o0 = prot
    names = np.asarray(m.name).astype(str)
    rn = np.asarray(m.resname).astype(str)
    num = np.char.strip(np.asarray(m.resseq).astype(str))
    target = next(n for n, r in zip(num, rn) if r in ("LEU", "LYS", "GLU", "ARG", "MET", "GLN"))
    rows = np.flatnonzero(num == target)
    side = rows[~np.isin(names[rows], ["N", "CA", "C", "O"])]
    alt = np.full(len(m), "", dtype="U1")
    alt[side] = "A"
    occ = np.ones(len(m))
    occ[side] = 0.4
    parts = [replace(m, altloc=alt, occ=occ)]
    for lab, d in (("B", 1.2), ("C", -1.2)):
        B = mv.subset(m, side)
        parts.append(replace(B, xyz=np.asarray(B.xyz, float) + [0.0, d, 0.0], altloc=np.full(len(side), lab), occ=np.full(len(side), 0.3)))
    full = mz.cat_models(parts)
    order = np.argsort(np.r_[np.arange(len(m)) * 2.0, np.full(2 * len(side), rows[-1] * 2.0 + 1.0)], kind="stable")
    eng = mz.ZoneEngine(mv.subset(full, order), v0, APIX, o0, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    r = int(np.flatnonzero(np.char.strip(np.asarray(eng.model.resseq).astype(str))[eng.res_start] == target)[0])
    assert [(a["label"], a["occupancy"]) for a in eng.alternates(r)] == [("A", 0.4), ("B", 0.3), ("C", 0.3)]
    eng.alt_merge(r)
    assert [(a["label"], a["occupancy"]) for a in eng.alternates(r)] == [("-", 1.0)]
    eng.undo()
    assert [(a["label"], a["occupancy"]) for a in eng.alternates(r)] == [("A", 0.4), ("B", 0.3), ("C", 0.3)]


def test_live_cc_follows_split_conformers(prot):
    """The live CC_mask's model map (modelstats.ModelCC, updated per edit) holds a split residue at its new occupancy:
    after Split A / B, a refinement of it, a swap and the undos it equals a model map made from scratch (the updates
    took the occupancies of the topology's model: the map kept the residue at 1.0 and later edits took out more
    density than it held)."""
    m, v0, o0 = prot
    eng = mz.ZoneEngine(m, v0, APIX, o0, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.cc = ms.ModelCC(eng)
    r = next(r for r in range(eng.nres) if eng.T.res_name[r] in ("LYS", "ARG", "LEU", "GLU", "MET", "GLN"))

    def same_as_fresh():
        return abs(eng.cc.cc() - ms.ModelCC(eng).cc()) < 2e-6
    from celeris import modeltools as mt
    key0 = mt.now_key(eng)
    eng.alt_split(r, 0.5)
    assert ms.ModelCC(eng).cc() < 0.9995 and same_as_fresh()
    a = eng._alt_atoms(r)
    assert mt.now_key(eng) != key0                              # (the kept model map of the unsplit model is not this one's)
    assert np.allclose(ms._rows_at(eng, a, eng.x, eng.b)[3], 0.5)   # (a trial takes the atoms out at the occupancy they have)
    refine_accept(eng, [r])
    assert same_as_fresh()
    eng.alt_swap(r)
    assert same_as_fresh()
    eng.undo()
    eng.undo()
    assert same_as_fresh()
    eng.undo()
    assert same_as_fresh() and eng.cc.cc() > 0.99999


def test_zone_b_refines_after_an_atom_set_change(prot):
    """Refine zone with B ticked after an edit that changed the atom set (a mutation, a water, a deletion): the edited
    model's arrays are float64 then and the B fit's splat is float32 - it stopped with "self (Float) and source
    (Double) must have the same scalar type"."""
    eng = engine(prot)
    r = next(q for q in range(5, eng.nres) if eng.T.res_name[q] in ("LEU", "LYS", "GLU", "ARG", "MET", "GLN"))
    d = mb.delete_side_chain(eng, r)
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    out = eng.refine([r + 1], None, 6.0, adp=True, iters=10)
    assert eng.pending["b_after"] is not None and np.isfinite(eng.pending["b_after"]).all()
    assert out["after"].get("error") is None
    eng.accept()


def test_two_restores_in_a_row_undo_to_the_model_before_them(prot, tmp_path):
    """Two versions restored one after the other with no version saved between (a restore saves none; a deletion
    neither): each restore keeps the model before it in its own file. Both were written to pre<next id>.npz, so the
    undo of the first restore returned the model before the second and the edits before it no longer applied."""
    eng = engine(prot, tmp=tmp_path)
    v1 = mz.save_version(eng, "one")
    refine_accept(eng, [5])
    v2 = mz.save_version(eng, "two")
    d = mb.delete_residue(eng, 1)                      # (accepted at once: no version of this state)
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=True)
    before = snapshot(eng)
    mz.restore_version(eng, v1["id"])
    at_one = snapshot(eng)
    mz.restore_version(eng, v2["id"])
    eng.undo()
    assert same(snapshot(eng), at_one)
    eng.undo()
    assert same(snapshot(eng), before)                 # (was version "one"'s model, with the deletion still to undo)
    eng.undo()
    eng.undo()
    assert eng.T.n == prot[0].xyz.shape[0] and not eng.history


def test_changed_atoms_counts_from_the_jobs_model(prot):
    """changed_atoms after a rebuild of the topology at the edited coordinates (a disulfide edit's _retopo): the atoms
    moved since the job's model, not since that rebuild."""
    eng = engine(prot)
    refine_accept(eng, [5])
    n = len(eng.changed_atoms())
    assert n > 0
    eng._retopo(eng.edited_model(np.float64))
    assert len(eng.changed_atoms()) == n


def test_relabel_takes_restraints_pins_marks_and_groups_along(prot, tmp_path):
    """Build > Labels renames what the session keeps by key: a user distance restraint, a pin, a keep-as-is mark and
    (a chain renamed whole) the user's NCS groups; Undo renames them back."""
    from celeris import modelncs as mn
    eng = engine(prot, tmp=tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    ch = str(eng.model.chain[0])
    a, b = int(eng.T.res_atoms[2]["CA"]), int(eng.T.res_atoms[6]["CA"])
    u = eng.restr.add(eng, a, b)
    eng.pins = {a}
    from celeris.modeltools import residue_keys
    k2 = str(residue_keys(eng.model)[2])
    eng.keep_as_is = {k2: dict(kinds=["rotamer"], note="", t=0)}
    eng.ncs_user = [[ch, "Q"]]
    mz._handle(None, j, eng, "relabel", dict(chains=[ch], chain="Z", offset=100))
    t = eng.restr.table(eng)["user"][0]
    assert t["i"] == a and t["j"] == b and t["a"].startswith("Z:") and t["d"] is not None
    assert eng.pins == {a}
    assert list(eng.keep_as_is) == [str(residue_keys(eng.model)[2])] and list(eng.keep_as_is)[0].startswith("Z:")
    assert eng.ncs_user == [["Z", "Q"]]
    mz._handle(None, j, eng, "undo", {})
    assert eng.restr.user[0]["a"] == u["a"] and eng.restr.table(eng)["user"][0]["i"] == a
    assert eng.pins == {a} and list(eng.keep_as_is) == [k2] and eng.ncs_user == [[ch, "Q"]]


def test_half_turned_peptide_is_not_accepted(prot):
    """A cis / trans edit whose refinement leaves omega between the isomers (45 - 135 deg) is finished on the
    restraints alone or, when that fails too, taken back with an error - never accepted as it is."""
    eng = engine(prot)
    r = eng.nres // 2 + 2
    om = lambda x: float(mb.dihedral(x[a["CA"]], x[a["C"]], x[b["N"]], x[b["CA"]]))   # noqa: E731
    x0 = eng.x.copy()
    d = mb.cis_trans(eng, r)
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], omega=d["omega"])
    a, b = eng.T.res_atoms[r], eng.T.res_atoms[r + 1]
    # a "refinement" that leaves the peptide half-way: residue r + 1 turned back about C - N to omega 90
    z = eng.zone_of([r - 1, r, r + 1, r + 2])
    s = eng.sub(z)
    xs = eng.x.copy()
    w = om(xs)
    o, u = xs[a["C"]], xs[b["N"]] - xs[a["C"]]
    u = u / np.linalg.norm(u)
    rows = np.flatnonzero(eng.T.atom_res == r + 1)

    def turned(th):
        v = xs[rows] - o
        return o + v * np.cos(th) + np.cross(u, v) * np.sin(th) + np.outer(v @ u, u) * (1 - np.cos(th))
    for sign in (1, -1):
        y = xs.copy()
        y[rows] = turned(sign * np.radians(90.0 - w))
        if abs(abs(om(y)) - 90) < 5:
            break
    assert 45 < abs(om(y)) < 135
    eng.propose(z, s, eng.x[s.L], y[s.L], "cis trans", numbers=({}, {}))
    assert eng._half_turned(eng.build_open, eng.pending) is not None
    try:
        eng.accept()
    except ValueError as e:
        assert "did not turn" in str(e)
        assert not eng.history and eng.build_open is None and np.abs(eng.x - x0).max() < 1e-9   # taken back whole
    else:
        a, b = eng.T.res_atoms[r], eng.T.res_atoms[r + 1]
        assert not 45 < abs(om(eng.x)) < 135                                       # finished: one of the isomers
        assert abs(om(eng.x)) < 45


def test_placed_water_point_returned_for_the_site_list(prot, tmp_path):
    """add_waters / place_atom answer with the point (A) each water went to, in find_waters' site frame, so the page's
    Find waters list drops the site a water now fills (the w key at a site, At centre, a water snapped to its peak)."""
    eng, j = _water_case(prot[0], tmp_path)
    s0 = mb.find_waters(eng, level=1.0)["sites"][0]
    out = mz._handle(None, j, eng, "add_waters", dict(points=[s0["point"]], vox=False))
    assert np.allclose(out["placed"], [s0["point"]], atol=1e-3)
    eng.undo()
    near = (np.asarray(s0["point"]) + [0.4, -0.3, 0.2]).tolist()               # the view's centre a little off the peak
    out = mz._handle(None, j, eng, "place_atom", dict(kind="HOH", point=near, vox=False))
    (p,) = out["placed"]
    assert np.linalg.norm(np.asarray(p) - s0["point"]) < 1.0                    # (SITE_TAKEN_A in modeledit.js)
    assert np.allclose(p, eng.x[-1], atol=1e-3)


def test_sites_keep_their_spacing_from_the_model_waters(prot, tmp_path):
    """find_waters after a water is in: no point within `spacing` of it, and every site says how far the nearest water
    is (d_water), so the page's list leaves out what Check placed would flag at once (its spacing rule)."""
    eng, j = _water_case(prot[0], tmp_path)
    s0 = mb.find_waters(eng, level=1.0)["sites"][0]
    assert s0["d_water"] == 99.0
    mz._handle(None, j, eng, "add_waters", dict(points=[s0["point"]], vox=False))
    out = mb.find_waters(eng, level=1.0)
    P = np.asarray(out["points"]).reshape(-1, 3)
    assert len(P) and np.linalg.norm(P - s0["point"], axis=1).min() >= 2.5
    for x in out["sites"]:
        assert x["d_water"] == pytest.approx(np.linalg.norm(np.asarray(x["point"]) - s0["point"]), abs=0.011)


@pytest.mark.parametrize("mutation_refused", [False, True])
def test_rejected_extend_returns_the_restored_autosave(monkeypatch, mutation_refused):
    from celeris import modelstretch as ms

    eng = SimpleNamespace(trace_out=lambda: {}, where=lambda: {})
    grown = {"revision": "grown"}
    restored = {"revision": "restored"}
    current = {}

    def handle(project, job, engine, op, args):
        if op == "add_residue":
            return {"residue": 5}
        if op == "mutate" and mutation_refused:
            raise ValueError("cannot fit the side chain")
        if op in ("accept", "undo"):
            current.update(grown if op == "accept" else restored)
            return {"autosaved": dict(current), "state": {}, "edits": []}
        raise AssertionError(op)

    monkeypatch.setattr(mz, "_handle", handle)
    monkeypatch.setattr(ms, "_settle", lambda eng: None)
    monkeypatch.setattr(ms, "backbone_z", lambda eng, residue: 0.0)

    out = ms.extend_step(None, None, eng, 4, "SER" if mutation_refused else "ALA",
                         side=1, floor=1.0, follow=False)

    assert not out["kept"]
    assert current == restored
    assert out.get("autosaved") == restored
