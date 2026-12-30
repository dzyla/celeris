# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ligands the restraint library lacks: restraints from a PDB Chemical Component Dictionary entry's ideal coordinates
(ligandcif.from_ccd, restraints' CCD lookup) instead of the input geometry, and the report's per-ligand geometry check
(modelval.ligand_geometry). A made-up CCD entry in the CCD's format, so no network. CPU.

    pytest -q tests/test_ligand_ccd.py
"""
import math
import os

import numpy as np
import pytest
import torch

from celeris import ligandcif as lc
from celeris import modelrefine as mr
from celeris import modelval as mv
from celeris import restraints as rs

DATA = os.path.join(os.path.dirname(__file__), "data")
CPU = torch.device("cpu")
CODE = "ZQ7"                                    # (not in the library: a toluene-like ring with a methyl)


def _ideal():
    ring = [(1.39 * math.cos(math.radians(60 * k)), 1.39 * math.sin(math.radians(60 * k)), 0.0) for k in range(6)]
    return ring + [(1.39 + 1.51, 0.0, 0.0)]


def ccd_text(kind="NON-POLYMER"):
    X = _ideal()
    atoms = "\n".join(f"{CODE} C{k + 1} C {'Y' if k < 6 else 'N'} N {x:.3f} {y:.3f} {z:.3f}"
                      for k, (x, y, z) in enumerate(X))
    bonds = [(f"C{k + 1}", f"C{(k + 1) % 6 + 1}", "AROM" if False else ("DOUB" if k % 2 == 0 else "SING"), "Y")
             for k in range(6)] + [("C1", "C7", "SING", "N")]
    brows = "\n".join(f"{CODE} {a} {b} {o} {f}" for a, b, o, f in bonds)
    return f"""data_{CODE}
_chem_comp.id {CODE}
_chem_comp.type {kind!r}
_chem_comp.name 'test toluene'
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_aromatic_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
{atoms}
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
{brows}
"""


def _mon():
    return rs._prepare(dict(lc.to_monomer(lc.from_ccd(ccd_text(), CODE)), ccd=True))


def lig_model(stretch=0.0, shift=(40.0, 0.0, 0.0)):
    X = np.asarray(_ideal(), float)
    X[6, 0] += stretch                          # C1-C7 stretched along the bond
    X = X + np.asarray(shift)
    n = len(X)
    return mv.Model(xyz=X, element=np.array(["C"] * n), b=np.full(n, 30.0, np.float32), occ=np.ones(n, np.float32),
                    name=np.array([f"C{k + 1}" for k in range(n)]), resname=np.array([CODE] * n),
                    chain=np.array(["Z"] * n), resseq=np.array(["1"] * n), het=np.ones(n, bool))


def _bond(T, a, b):
    nm = T.names
    ia, ib = int(np.flatnonzero(nm == a)[0]), int(np.flatnonzero(nm == b)[0])
    for (i, j), v in zip(map(tuple, T.bonds), T.bond_v):
        if {i, j} == {ia, ib}:
            return float(v[0])
    return None


def test_from_ccd_terms_and_polymer_linking_refused():
    E = lc.from_ccd(ccd_text(), CODE)
    assert E is not None and lc.validate(E)["ok"]
    mon = lc.to_monomer(E)
    assert len(mon["atoms"]) == 7 and len(mon["bonds"]) == 7
    assert any(len(g) == 7 for g, _ in mon["planes"])                        # the ring and its methyl: one plane
    d = {frozenset((mon["atoms"][i], mon["atoms"][j])): v for i, j, v, _ in mon["bonds"]}
    assert d[frozenset(("C1", "C7"))] == pytest.approx(1.51, abs=1e-3)
    assert lc.from_ccd(ccd_text("L-PEPTIDE LINKING"), CODE) is None           # modified residues: not by default
    E = lc.from_ccd(ccd_text("L-PEPTIDE LINKING"), CODE, polymer=True)         # (refinement's lookup: as a residue
    assert E is not None and rs._kind(CODE, rs._prepare(lc.to_monomer(E))) == "protein"   # of its chain)
    assert lc.ccd_polymer_group("RNA LINKING") == "RNA linking" and lc.ccd_polymer_group("PEPTIDE-LIKE") is None
    assert lc.from_ccd(ccd_text("D-SACCHARIDE"), CODE, polymer=True)["group"] == "non-polymer"   # (as a ligand)


def test_stretched_ligand_bond_is_restrained_to_the_ccd_length_and_restored():
    m = lig_model(stretch=0.7)                                                 # C1-C7 2.21 A in the input
    T_own = rs.build(m)
    assert CODE in T_own.self_restrained and _bond(T_own, "C1", "C7") is None   # (input geometry: too long to be a bond)
    mon = _mon()
    with rs.using_ccd(lambda n: mon if n == CODE else None):
        T = rs.build(m)
    assert CODE in T.ccd_restrained and CODE not in T.self_restrained
    assert _bond(T, "C1", "C7") == pytest.approx(1.51, abs=1e-3)
    y = mr.lbfgs(mr.Energy(T, CPU), torch.as_tensor(T.x0), None, 0.0, 300).detach().numpy()
    nm = T.names
    d = float(np.linalg.norm(y[nm == "C1"][0] - y[nm == "C7"][0]))
    assert d == pytest.approx(1.51, abs=0.05)


def test_offline_keeps_the_input_geometry_and_says_so():
    m = lig_model()
    with rs.using_ccd(lambda n: None):                                         # (no entry: offline, unknown code)
        T = rs.build(m)
    assert CODE in T.self_restrained and "own geometry" in rs.describe(T)


def test_protein_restraints_unchanged_by_the_lookup():
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    T0 = rs.build(m)
    with rs.using_ccd(lambda n: None):
        T1 = rs.build(m)
    assert np.array_equal(T0.bonds, T1.bonds) and np.array_equal(T0.bond_v, T1.bond_v)
    assert np.array_equal(T0.angles, T1.angles) and np.array_equal(T0.ang_v, T1.ang_v)
    assert np.array_equal(T0.chir, T1.chir) and T0.links == T1.links


def test_report_flags_a_distorted_ligand_and_not_a_correct_one(tmp_path):
    p = tmp_path / f"{CODE}.cif"
    p.write_text(ccd_text())
    good = mv.ligand_geometry(lig_model(), ccd=lambda n: str(p) if n == CODE else None)
    bad = mv.ligand_geometry(lig_model(stretch=0.7), ccd=lambda n: str(p) if n == CODE else None)
    assert good[0]["dictionary"] == "PDB CCD" and good[0]["bond_outliers"] == 0 and good[0]["angle_outliers"] == 0
    assert bad[0]["bond_outliers"] >= 1 and "C1-C7" in bad[0]["worst"][0]
    w = mv.warnings_for(dict(ligand_geometry=bad))
    assert any("ligand geometry Z:1:" + CODE in x and "Mogul" in x for x in w)
    assert not any("ligand geometry" in x for x in mv.warnings_for(dict(ligand_geometry=good)))


def test_ccd_monomer_from_the_project_file(tmp_path):
    class P:
        root = str(tmp_path)
    d = tmp_path / "models" / "ccd"
    d.mkdir(parents=True)
    (d / f"{CODE}.cif").write_text(ccd_text())
    mon = lc.ccd_monomer(P(), CODE, fetch=False)
    assert mon is not None and mon.get("ccd") and "ix" in mon
    assert lc.ccd_monomer(P(), "ZQ8", fetch=False) is None                     # (no file, no fetch: none)


def test_ccd_ligand_sigmas_are_not_scaled_by_the_library_factor():
    m = lig_model(stretch=0.7)
    mon = _mon()
    out = []
    for k in (1.0, rs.LEGACY_SIGMA_SCALE):
        with rs.using_sigma_scale(k), rs.using_ccd(lambda n: mon if n == CODE else None):
            T = rs.build(m)
            key = rs.user_key()                  # (topology caches: the factor and the CCD lookup both in the key)
        nm = T.names
        ia, ib = int(np.flatnonzero(nm == "C1")[0]), int(np.flatnonzero(nm == "C7")[0])
        out.append([float(v[1]) for (i, j), v in zip(map(tuple, T.bonds), T.bond_v) if {i, j} == {ia, ib}][0])
        assert rs.CCD_KEY in key and (k == 1.0) == (f"s{k:g}" not in key)
    assert out[0] == out[1] == pytest.approx(lc.BOND_ESD)


def test_editor_engine_scopes_its_ccd_lookup():
    """The model editor's engine builds every topology with its own lookup and leaves no process-wide one behind
    (an in-process engine - the Python editor, tests - must not change other code's restraints)."""
    from celeris import modelzone as mz
    mon = _mon()
    eng = object.__new__(mz.ZoneEngine)
    eng.ccd = lambda n: mon if n == CODE else None
    assert rs.ccd_lookup() is None
    with eng._ccd_scope():
        T = rs.build(lig_model(stretch=0.7))
    assert CODE in T.ccd_restrained and rs.ccd_lookup() is None
    eng.ccd = None
    with eng._ccd_scope():
        assert rs.ccd_lookup() is None


def _ccd_model(path, code, coords="model"):
    """A one-residue model of a CCD entry's heavy atoms at its model (or ideal) coordinates."""
    B = lc._blocks(open(path).read())
    rows = next(c for c in B.values() if "_chem_comp_atom" in c)["_chem_comp_atom"]
    k = ("model_cartn_x", "model_cartn_y", "model_cartn_z") if coords == "model" else \
        ("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal")
    rows = [r for r in rows if r["type_symbol"] not in ("H", "D")]
    X = np.array([[float(r[q]) for q in k] for r in rows])
    n = len(rows)
    return mv.Model(xyz=X + 40.0, element=np.array([r["type_symbol"] for r in rows]), b=np.full(n, 30.0, np.float32),
                    occ=np.ones(n, np.float32), name=np.array([r["atom_id"] for r in rows]), resname=np.array([code] * n),
                    chain=np.array(["L"] * n), resseq=np.array(["1"] * n), het=np.ones(n, bool))


def _with_h(m, code, names_xyz):
    """m plus hydrogens (name, xyz) in the same residue."""
    n = len(names_xyz)
    h = mv.Model(xyz=np.array([x for _, x in names_xyz]), element=np.array(["H"] * n), b=np.full(n, 30.0, np.float32),
                 occ=np.ones(n, np.float32), name=np.array([a for a, _ in names_xyz]), resname=np.array([code] * n),
                 chain=np.array([str(m.chain[0])] * n), resseq=np.array([str(m.resseq[0])] * n), het=np.ones(n, bool))
    return mv.Model(*(np.concatenate([getattr(m, f), getattr(h, f)]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")))


def _len(T, y, a, b):
    return float(np.linalg.norm(y[T.names == a][0] - y[T.names == b][0]))


def _refined(mon, code, m):
    with rs.using_ccd(lambda n: mon if n == code else None):
        T = rs.build(m)
        y = mr.lbfgs(mr.Energy(T, CPU), torch.as_tensor(T.x0), None, 0.0, 300).detach().numpy()
        rows = mv.ligand_geometry(m)
    return T, y, rows


def test_phosphate_protonation_kept_as_the_model_has_it():
    """PLX's phosphate: the CCD draws P1-O3 as P-OH (1.61 A). A model without hydrogens does not say its protonation,
    so P1-O2 / P1-O3 keep the model's own geometry (a deprotonated 1.455 A stays) and the report does not score them;
    with the CCD's HO3 in the model the CCD's distinct targets apply."""
    p = os.path.join(DATA, "ccd", "PLX.cif")
    mon = rs._prepare(dict(lc.to_monomer(lc.from_ccd(open(p).read(), "PLX")), ccd=True))
    assert mon["prot"] == {"P1": {"O2": [], "O3": ["HO3"]}}
    m = _ccd_model(p, "PLX")
    nm = m.name.astype(str)
    P, O = int(np.flatnonzero(nm == "P1")[0]), int(np.flatnonzero(nm == "O3")[0])
    u = (m.xyz[O] - m.xyz[P]) / np.linalg.norm(m.xyz[O] - m.xyz[P])
    m.xyz[O] = m.xyz[P] + 1.455 * u
    T, y, rows = _refined(mon, "PLX", m)
    assert abs(_len(T, y, "P1", "O3") - 1.455) < 0.02
    assert rows[0]["bond_outliers"] == 0 and not any("O3" in w for w in rows[0]["worst"])
    mh = _with_h(m, "PLX", [("HO3", m.xyz[O] + 0.96 * u)])
    A = mon["atoms"]
    ideal = [d for i, j, d, _ in mon["bonds"] if {A[i], A[j]} == {"P1", "O3"}][0]
    T2, y2, _ = _refined(mon, "PLX", mh)
    assert abs(_len(T2, y2, "P1", "O3") - ideal) < 0.03          # (protonation said: the CCD's own P-OH target)


def test_carboxylic_acid_keeps_its_two_distinct_c_o_bonds():
    """CHO's protonated carboxyl (C27-OT1 1.21 / C27-OT2 1.34 A in the CCD): without hydrogens the model's own two bonds
    stay as they are, never averaged; with the CCD's HOT the CCD's two distinct targets."""
    p = os.path.join(DATA, "ccd", "CHO.cif")
    mon = rs._prepare(dict(lc.to_monomer(lc.from_ccd(open(p).read(), "CHO")), ccd=True))
    m = _ccd_model(p, "CHO", coords="ideal")
    T, y, rows = _refined(mon, "CHO", m)
    d1, d2 = _len(T, y, "C27", "OT1"), _len(T, y, "C27", "OT2")
    x0 = np.asarray(m.xyz, float)
    nm = m.name.astype(str)
    e1 = float(np.linalg.norm(x0[nm == "C27"][0] - x0[nm == "OT1"][0]))
    e2 = float(np.linalg.norm(x0[nm == "C27"][0] - x0[nm == "OT2"][0]))
    assert abs(d1 - e1) < 0.02 and abs(d2 - e2) < 0.02 and abs(d1 - d2) > 0.08
    A = mon["atoms"]
    t1 = [d for i, j, d, _ in mon["bonds"] if {A[i], A[j]} == {"C27", "OT1"}][0]
    t2 = [d for i, j, d, _ in mon["bonds"] if {A[i], A[j]} == {"C27", "OT2"}][0]
    assert abs(t1 - t2) > 0.08                                   # (the entry keeps the CCD's distinct targets)


def test_ccd_ligand_keeps_the_adjacent_c_n_link():
    """A CCD ligand numbered after a protein residue, its N 1.33 A from that residue's C: the C-N peptide-like bond at
    1.33 A (not a generic covalent radius sum, 1.47 A)."""
    from celeris import modelgeom as mg
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    r = mg.residues(m)
    last = len(r["start"]) - 1
    s, e = int(r["start"][last]), int(r["end"][last])
    nm = m.name.astype(str)
    c = s + int(np.flatnonzero(nm[s:e] == "C")[0])
    ca = s + int(np.flatnonzero(nm[s:e] == "CA")[0])
    u = (m.xyz[c] - m.xyz[ca]) / np.linalg.norm(m.xyz[c] - m.xyz[ca])
    v = np.cross(u, [0.0, 0.0, 1.0])
    v /= np.linalg.norm(v)
    n1 = m.xyz[c] + 1.33 * u
    c2 = n1 + 1.46 * (0.5 * u + 0.866 * v)
    c3 = c2 + 1.52 * u
    num = str(int(str(r["num"][last]).strip()) + 1)
    ch = str(m.chain[c])
    lig = mv.Model(xyz=np.vstack([n1, c2, c3]), element=np.array(["N", "C", "C"]), b=np.full(3, 30.0, np.float32),
                   occ=np.ones(3, np.float32), name=np.array(["N1", "C2", "C3"]), resname=np.array(["ZQ9"] * 3),
                   chain=np.array([ch] * 3), resseq=np.array([num] * 3), het=np.ones(3, bool))
    both = mv.Model(*(np.concatenate([getattr(m, f), getattr(lig, f)]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")))
    X = np.vstack([n1, c2, c3]) - n1
    txt = f"""data_ZQ9
_chem_comp.id ZQ9
_chem_comp.type 'NON-POLYMER'
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
""" + "\n".join(f"ZQ9 {a} {e} {x:.3f} {y:.3f} {z:.3f}" for a, e, (x, y, z) in zip(("N1", "C2", "C3"), "NCC", X)) + """
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
ZQ9 N1 C2 SING
ZQ9 C2 C3 SING
"""
    mon = rs._prepare(dict(lc.to_monomer(lc.from_ccd(txt, "ZQ9")), ccd=True))
    with rs.using_ccd(lambda n: mon if n == "ZQ9" else None):
        T = rs.build(both)
    assert "ZQ9" in T.ccd_restrained
    k_n = len(m)
    hit = [v[0] for (i, j), v in zip(map(tuple, T.bonds), T.bond_v) if {i, j} == {c, k_n}]
    assert hit and hit[0] == pytest.approx(1.33, abs=1e-6)


def test_ccd_misses_are_remembered_and_answers_capped(tmp_path, monkeypatch):
    from celeris import ligandreport as lr
    calls = []

    def fake(project, name, fetch=True, log=print):
        calls.append((name, fetch))
        return None
    monkeypatch.setattr(lr, "ccd_file", fake)

    class P:
        root = str(tmp_path)
    lc._CCD_MISS.clear()
    for _ in range(4):                                   # (two copies, two report passes)
        assert lc.ccd_monomer(P(), "ZZX", fetch=True) is None
    assert sum(f for _, f in calls) == 1                 # one network request, later ones read only the folder
    assert lr.CCD_MAX_BYTES <= 2_000_000


def test_lookup_is_context_local():
    """Two scopes in different threads do not see each other's lookup; nothing is left after either."""
    import threading
    seen = {}

    def worker(tag, fn):
        with rs.using_ccd(fn):
            seen[tag] = rs.ccd_lookup()
    a, b = (lambda n: "a"), (lambda n: "b")
    t1, t2 = threading.Thread(target=worker, args=("a", a)), threading.Thread(target=worker, args=("b", b))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert seen["a"] is a and seen["b"] is b and rs.ccd_lookup() is None


def test_report_uses_the_refinement_matcher_and_gate():
    mon = _mon()
    m = lig_model()
    nm = m.name.astype(str).copy()
    nm[:6] = ["X1", "X2", "X3", "X4", "X5", "X6"]          # most names not the entry's: refinement does not use it
    m.name = nm
    with rs.using_ccd(lambda n: mon if n == CODE else None):
        T = rs.build(m)
        rows = mv.ligand_geometry(m)
    assert CODE in T.self_restrained and rows[0]["bonds"] == 0 and "not used" in rows[0]["dictionary"]


def test_topology_cache_rebuilds_when_an_entry_appears(tmp_path):
    from celeris import modelzone as mz
    p = tmp_path / "lig.pdb"
    mv.write_pdb(str(p), lig_model(stretch=0.7))
    cache = str(tmp_path / "topology.pkl")
    with rs.using_ccd(lambda n: None):                  # (offline: a miss)
        T0 = mz._topology_cached(str(p), cache, log=lambda *a: None)
    assert CODE in T0.self_restrained and T0.ccd_resolved.get(CODE) == "-"
    mon = _mon()
    mon["user"]["path"] = str(tmp_path / f"{CODE}.cif")
    (tmp_path / f"{CODE}.cif").write_text(ccd_text())
    with rs.using_ccd(lambda n: mon if n == CODE else None):     # (the entry is there now: built again)
        T1 = mz._topology_cached(str(p), cache, log=lambda *a: None)
    assert CODE in T1.ccd_restrained


def test_fixall_copy_keeps_the_engines_ccd_lookup():
    """fixall.make_copy builds its engine with the source engine's CCD lookup (the copy's ligands are restrained as the
    engine's: CCD terms, not the input geometry)."""
    from celeris import fixall
    from celeris import modelzone as mz
    mon = _mon()
    look = lambda n: mon if n == CODE else None             # noqa: E731
    m = lig_model(stretch=0.7)
    vol = np.zeros((32, 32, 32), np.float32)
    eng = mz.ZoneEngine(m, vol, 1.0, (24.0, -16.0, -16.0), 3.0, 10.0, device=CPU, log=lambda *a: None, ccd=look)
    assert CODE in eng.T.ccd_restrained
    C = fixall.make_copy(eng)
    assert C.ccd is look and CODE in C.T.ccd_restrained


def test_alias_names_longer_than_the_files_are_kept():
    """A model naming atoms C6 / C7 that the CCD calls CAA1 / CAA2 (alt_atom_id): refinement builds (no truncation to the
    file's name width) and the report scores the same bonds as refinement."""
    txt = ccd_text().replace("C6 C", "CAA1 C").replace("C7 C", "CAA2 C")
    txt = txt.replace(" C6 ", " CAA1 ").replace(" C7 ", " CAA2 ")
    txt = txt.replace("_chem_comp_atom.atom_id\n", "_chem_comp_atom.atom_id\n_chem_comp_atom.alt_atom_id\n")
    lines = []
    for ln in txt.split("\n"):
        f = ln.split()
        if len(f) == 8 and f[0] == CODE:
            alt = {"CAA1": "C6", "CAA2": "C7"}.get(f[1], f[1])
            ln = " ".join([f[0], f[1], alt] + f[2:])
        lines.append(ln)
    txt = "\n".join(lines)
    E = lc.from_ccd(txt, CODE)
    assert E["alt"] == {"C6": "CAA1", "C7": "CAA2"}
    mon = rs._prepare(dict(lc.to_monomer(E), ccd=True))
    m = lig_model(stretch=0.7)
    with rs.using_ccd(lambda n: mon if n == CODE else None):
        T = rs.build(m)
        rows = mv.ligand_geometry(m)
    assert "CAA1" in set(T.names) and "CAA2" in set(T.names) and CODE in T.ccd_restrained
    n_ref = sum(1 for (i, j) in map(tuple, T.bonds) if T.atom_res[i] == T.atom_res[j])
    assert rows[0]["bonds"] == n_ref == 7


def test_report_asks_once_per_name_and_misses_need_a_fetch(tmp_path, monkeypatch):
    calls = []

    def ccd(n):
        calls.append(n)
        return None
    two = mv.Model(*(np.concatenate([getattr(lig_model(), f), getattr(lig_model(shift=(60.0, 0, 0)), f)])
                     for f in ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")))
    two.resseq = np.array(["1"] * 7 + ["2"] * 7)
    mv.ligand_geometry(two, ccd=ccd)
    assert calls == [CODE]                                         # (two copies: one question)
    from celeris import ligandreport as lr
    monkeypatch.setattr(lr, "ccd_file", lambda project, name, fetch=True, log=print: None)

    class P:
        root = str(tmp_path)
    lc._CCD_MISS.clear()
    lc.ccd_monomer(P(), "ZZY", fetch=False)
    assert (str(tmp_path), "ZZY") not in lc._CCD_MISS             # (no fetch tried: no miss remembered)
    lc.ccd_monomer(P(), "ZZY", fetch=True)
    assert (str(tmp_path), "ZZY") in lc._CCD_MISS


def test_engine_without_a_lookup_binds_none():
    from celeris import modelzone as mz
    mon = _mon()
    outer = object.__new__(mz.ZoneEngine)
    outer.ccd = lambda n: mon if n == CODE else None
    inner = object.__new__(mz.ZoneEngine)
    inner.ccd = None
    with outer._ccd_scope():
        with inner._ccd_scope():
            assert rs.ccd_lookup() is None
            T = rs.build(lig_model(stretch=0.7))
    assert CODE in T.self_restrained


def test_backbone_unk_is_protein_not_a_ligand():
    calls = []
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    from celeris import modelgeom as mg
    r = mg.residues(m)
    s, e = int(r["start"][0]), int(r["end"][0])
    keep = np.ones(len(m), bool)
    nm = m.name.astype(str)
    for k in range(s, e):
        keep[k] = nm[k] in ("N", "CA", "C", "O", "CB")
    m = mv.subset(m, keep)
    rn = m.resname.astype(str).copy()
    rn[s:s + int(keep[s:e].sum())] = "UNK"
    m.resname = rn
    rows = mv.ligand_geometry(m, ccd=lambda n: calls.append(n))
    assert not calls and not any("UNK" in g["residue"] for g in rows)


def test_implausible_group_geometry_is_repaired_by_the_ccd_target():
    """Without hydrogens a phosphate's plausible P-O (1.455 A) keeps the model's own length, but a P-O no protonation
    state has (2.0 A, a distorted start) gets the CCD's target - the input is wrong there, not a state."""
    p = os.path.join(DATA, "ccd", "PLX.cif")
    mon = rs._prepare(dict(lc.to_monomer(lc.from_ccd(open(p).read(), "PLX")), ccd=True))
    m = _ccd_model(p, "PLX")
    nm = m.name.astype(str)
    P = int(np.flatnonzero(nm == "P1")[0])
    for o, d in (("O3", 1.455), ("O2", 2.0)):
        k = int(np.flatnonzero(nm == o)[0])
        u = (m.xyz[k] - m.xyz[P]) / np.linalg.norm(m.xyz[k] - m.xyz[P])
        m.xyz[k] = m.xyz[P] + d * u
    T, y, rows = _refined(mon, "PLX", m)
    A = mon["atoms"]
    ideal2 = [d for i, j, d, _ in mon["bonds"] if {A[i], A[j]} == {"P1", "O2"}][0]
    assert abs(_len(T, y, "P1", "O3") - 1.455) < 0.02 and abs(_len(T, y, "P1", "O2") - ideal2) < 0.05


def test_a_failing_lookup_falls_back_to_the_input_geometry():
    m = lig_model()

    def boom(name):
        raise OSError("network unreachable")
    said = []
    with rs.using_ccd(boom):
        T = rs.build(m, log=said.append)                                       # (no UnboundLocalError)
    assert CODE in T.self_restrained and any("no CCD restraints" in s for s in said)


def test_ideal_and_model_coordinates_are_never_mixed():
    X = np.asarray(_ideal(), float)
    M = X + 0.5                                                                # the model set, in another frame
    rows = []
    for k, ((x, y, z), (u, v, w)) in enumerate(zip(X, M)):
        ideal = "? ? ?" if k == 6 else f"{x:.3f} {y:.3f} {z:.3f}"              # C7 has no ideal coordinates
        rows.append(f"{CODE} C{k + 1} C {'Y' if k < 6 else 'N'} N {ideal} {u:.3f} {v:.3f} {w:.3f}")
    t = ccd_text()
    head, tail = t.split("_chem_comp_atom.pdbx_model_Cartn_z_ideal\n", 1)
    atoms_end = tail.index("loop_")
    t = (head + "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n_chem_comp_atom.model_Cartn_x\n"
         "_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n" + "\n".join(rows) + "\n" + tail[atoms_end:])
    mon = lc.to_monomer(lc.from_ccd(t, CODE))
    d = {frozenset((mon["atoms"][i], mon["atoms"][j])): v for i, j, v, _ in mon["bonds"]}
    assert d[frozenset(("C1", "C7"))] == pytest.approx(1.51, abs=1e-3)        # (mixed frames: 2.0 A)


def _p1l_chain():
    """frag_protein.pdb with its first cysteine made S-palmitoyl-cysteine (P1L, a modified residue of the CCD: type
    L-PEPTIDE LINKING): the CCD's ideal palmitoyl placed on the cysteine's N, CA, CB, SG, C, O. -> (model, P1L atoms)."""
    E = lc.from_ccd(open(os.path.join(DATA, "ccd", "P1L.cif")).read(), "P1L", polymer=True)
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    ch, num = m.chain.astype(str), m.resseq.astype(str)
    k0 = int(np.flatnonzero(m.resname.astype(str) == "CYS")[0])
    sel = np.flatnonzero((ch == ch[k0]) & (num == num[k0]))
    names = [str(n).strip() for n in m.name[sel]]
    X, ix = np.asarray(E["xyz"], float), {a: k for k, a in enumerate(E["atoms"])}
    common = [a for a in ("N", "CA", "CB", "SG", "C", "O") if a in names]
    P, Q = np.array([X[ix[a]] for a in common]), np.array([m.xyz[sel[names.index(a)]] for a in common])
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    new = [a for a in E["atoms"] if a not in names and E["el"][ix[a]] not in ("H", "D")]
    at, n = int(sel[-1]) + 1, len(new)

    def ins(a, b):                              # the new atoms after the cysteine's
        a = np.asarray(a)
        return np.concatenate([a[:at], np.asarray(b, a.dtype), a[at:]])
    m2 = mv.Model(xyz=ins(m.xyz, (X[[ix[a] for a in new]] - pc) @ R + qc), element=ins(m.element.astype(str), [E["el"][ix[a]] for a in new]),
                  b=ins(m.b, np.full(n, 30.0, np.float32)), occ=ins(m.occ, np.ones(n, np.float32)), name=ins(m.name.astype(str), new),
                  resname=ins(m.resname.astype(str), ["P1L"] * n), chain=ins(ch, [ch[k0]] * n), resseq=ins(num, [num[k0]] * n),
                  het=ins(np.asarray(m.het, bool), np.ones(n, bool)), altloc=ins(m.altloc.astype(str), [""] * n))
    s2 = np.flatnonzero((m2.chain.astype(str) == ch[k0]) & (m2.resseq.astype(str) == num[k0]))
    m2.resname[s2], m2.het[s2] = "P1L", True
    return m2, s2, rs._prepare(dict(lc.to_monomer(E), ccd=True)), new


def test_a_modified_residue_takes_the_ccd_restraints_and_its_broken_bonds_come_back():
    """A modified amino acid the library lacks (S-palmitoyl-cysteine): the CCD's ideal geometry without its leaving atoms
    (OXT, H2), linked in its chain by the library's peptide link; from a start with the palmitoyl pulled 1.1 A off the
    sulfur (thioester S - C7 2.8 A, the tail noisy by 0.15 A) the geometry-only minimisation puts it back, where its own
    input geometry cannot (no bond is found at 2.8 A; the blind benchmark's C38 kept such bonds at up to 4.2 A)."""
    m, s2, mon, tail = _p1l_chain()
    assert "OXT" not in mon["ix"] and "SG" in mon["ix"] and mon["group"].lower().startswith("l-peptide")
    with rs.using_ccd(lambda n: mon if n == "P1L" else None):
        T = rs.build(m)
    assert "P1L" in T.ccd_restrained and not T.self_restrained
    assert "covalent" not in T.links and T.links.get("TRANS", 0) + T.links.get("PTRANS", 0) >= 1
    assert "P1L x1" in rs.restraint_sources(T) and "CCD" in rs.restraint_sources(T)
    nm = T.names
    idx = {str(nm[k]): int(k) for k in s2}
    prev_c = [int(a) for a, b in map(tuple, T.bonds) if b == idx["N"] and str(nm[a]) == "C"]
    assert prev_c                                                              # (the peptide bond to the residue before)
    x = T.x0.astype(np.float64).copy()
    v = x[idx["C7"]] - x[idx["SG"]]
    x[[idx[a] for a in tail]] += 1.1 * v / np.linalg.norm(v) + np.random.default_rng(0).normal(0, 0.15, (len(tail), 3))
    m3 = mv.subset(m, np.arange(len(m)))
    m3.xyz = x.astype(np.float32)
    out = {}
    for lab, ctx in (("own", None), ("ccd", mon)):
        with rs.using_ccd(lambda n, c=ctx: c if n == "P1L" else None):
            Tb = rs.build(m3)
        y = mr.lbfgs(mr.Energy(Tb, CPU), torch.as_tensor(Tb.x0), None, 0.0, 400).detach().numpy()
        out[lab] = (Tb, float(np.linalg.norm(y[idx["SG"]] - y[idx["C7"]])))
    assert "P1L" in out["own"][0].self_restrained and out["own"][1] > 2.5     # (without the entry: left broken)
    ideal = [d for a, b, d, _ in mon["bonds"] if {mon["atoms"][a], mon["atoms"][b]} == {"SG", "C7"}][0]
    assert out["ccd"][1] == pytest.approx(ideal, abs=0.05)


def test_no_ideal_c_beta_for_a_d_amino_acid():
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    k = np.flatnonzero(m.resname.astype(str) == "ALA")
    assert len(k) and rs.library()["monomers"]["DAL"]["group"].lower().startswith("d-")
    T0 = rs.build(m)
    sel = (m.chain.astype(str) == m.chain[k[0]]) & (m.resseq.astype(str) == m.resseq[k[0]])
    m.resname[sel] = "DAL"
    T1 = rs.build(m)
    assert len(T1.cbeta) == len(T0.cbeta) - 1


def test_the_run_log_names_ccd_residues_own_geometry_residues_and_extra_atoms_apart():
    """restraints.restraint_sources: the CCD's residues, those on their own geometry, and the residues whose atoms beyond
    their entry keep their input geometry (self_restrained names ending in "+") in separate parts; "" with none."""
    from types import SimpleNamespace
    T = SimpleNamespace(ccd_restrained=["P1L", "P1L", "ATP"], self_restrained=["XYZ", "ATP+"])
    s = rs.restraint_sources(T)
    assert "CCD's ideal geometry: ATP x1, P1L x2" in s
    assert "own input geometry" in s and "XYZ x1" in s.split("own input geometry")[1].split(";")[0]
    assert "atoms not in their entry kept on their input geometry in ATP x1" in s and "ATP+" not in s
    assert rs.restraint_sources(SimpleNamespace(ccd_restrained=[], self_restrained=[])) == ""
    only = rs.restraint_sources(SimpleNamespace(ccd_restrained=[], self_restrained=["C2E+"]))
    assert only == "atoms not in their entry kept on their input geometry in C2E x1"
