# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Hydrogens and all-atom contacts (celeris/modelh.py): MolProbity's definitions (Reduce's placement, Probe's contact
rules). The agreement with phenix.molprobity is measured by scripts/hydrogen_check.py on deposited models; these tests
check the rules on small cases."""
import os

import numpy as np
import pytest

from celeris import modelh
from celeris import modelval as mv

DATA = os.path.join(os.path.dirname(__file__), "data")


def _model(names, resnames, xyz, elements, resseq=None, chain=None, het=None, occ=None):
    n = len(names)
    return mv.Model(xyz=np.asarray(xyz, float), element=np.asarray(elements), b=np.full(n, 20.0), occ=np.ones(n) if occ is None else np.asarray(occ, float),
                    name=np.asarray(names), resname=np.asarray(resnames), chain=np.asarray(chain or ["A"] * n),
                    resseq=np.asarray(resseq or [str(k + 1) for k in range(n)]), het=np.asarray(het or [True] * n))


@pytest.fixture(scope="module")
def bpti():
    m = mv.read_model(os.path.join(DATA, "frag_bpti.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    return m, modelh.add_hydrogens(m)


def test_hydrogens_on_a_protein(bpti):
    """Every hydrogen sits at an electron-cloud X-H length on one parent; wwPDB names (prochiral pairs 2 / 3); none on a
    disulfide's SG; the peptide H 4.77 deg off the C-N-CA bisector toward CA (Reduce's placement)."""
    m, mh = bpti
    el = mh.element.astype(str)
    h, heavy = np.flatnonzero(el == "H"), np.flatnonzero(el != "H")
    assert len(heavy) == len(m) and len(h) > 0.8 * len(m)
    d = np.linalg.norm(mh.xyz[h][:, None] - mh.xyz[heavy][None], axis=2)
    near = np.sort(d, axis=1)
    assert ((near[:, 0] > 0.83) & (near[:, 0] < 1.21)).all()          # X-H 0.84 (O) .. 1.2 (S)
    assert (near[:, 1] > 1.5).all()                                   # one parent each
    key = np.char.add(np.char.add(mh.chain.astype(str), ":"), mh.resseq.astype(str))
    names = np.char.strip(mh.name.astype(str))
    rn = np.char.strip(mh.resname.astype(str))
    for k in np.unique(key):
        nm = names[key == k]
        assert len(set(nm)) == len(nm)                                  # names unique within a residue
    ser = names[(rn == "SER") & (el == "H")]
    if len(ser):
        assert "HB3" in ser and "HB1" not in ser                        # wwPDB names, not geostd's
    ss = [(a.split(":")[0], a.split(":")[1]) for p in (m.ss or []) for a in p]
    for c, r in ss:
        assert "HG" not in names[(mh.chain.astype(str) == c) & (np.char.strip(mh.resseq.astype(str)) == r)]
    # peptide H: CA-N-H 114-116 deg
    idx = {(c, r, a): i for i, (c, r, a) in enumerate(zip(mh.chain.astype(str), np.char.strip(mh.resseq.astype(str)), names))}
    ang = []
    for (c, r, a), i in idx.items():
        if a == "H" and (c, r, "CA") in idx:
            u, v = mh.xyz[idx[(c, r, "CA")]] - mh.xyz[idx[(c, r, "N")]], mh.xyz[i] - mh.xyz[idx[(c, r, "N")]]
            ang.append(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))
    assert len(ang) > 20 and 113.0 < np.median(ang) < 116.5


def test_contact_rules():
    """Probe's rules: an unbonded pair overlapping >= 0.4 A clashes; a donor H on an acceptor does not (a hydrogen bond);
    atoms within 3 bonds never touch; clashscore = clashes x 1000 / atoms (waters not counted)."""
    # two carbons of different ligands 2.9 A apart: 1.70 + 1.70 - 2.9 = 0.5 A
    m = _model(["C1", "C1"], ["LG1", "LG2"], [[0, 0, 0], [2.9, 0, 0]], ["C", "C"])
    c = modelh.contacts(m)
    assert len(c["clashes"]) == 1 and abs(c["clashes"][0, 2] - 0.5) < 0.05 and c["n_atoms"] == 2
    assert c["clashscore"] == pytest.approx(500.0)
    # 2.6 A: 0.8 A overlap but bonded through a third atom in 2 bonds -> excluded
    m = _model(["C1", "C2", "C3"], ["LIG"] * 3, [[0, 0, 0], [1.5, 0, 0], [2.2, 1.35, 0]], ["C", "C", "C"], resseq=["1"] * 3)
    assert len(modelh.contacts(m)["clashes"]) == 0
    # a polar H 1.8 A from an acceptor O: overlap 1.05 + 1.40 - 1.8 = 0.65, a hydrogen bond, not a clash
    m = _model(["N", "H", "O"], ["LG1", "LG1", "LG2"], [[0, 0, 0], [0.86, 0, 0], [2.66, 0, 0]], ["N", "H", "O"],
               resseq=["1", "1", "2"])
    c = modelh.contacts(m, hbonds=True)
    assert len(c["clashes"]) == 0 and len(c["hbonds"]) == 1
    # waters are no source atoms and are not counted
    m = _model(["C1", "O"], ["LG1", "HOH"], [[0, 0, 0], [2.6, 0, 0]], ["C", "O"])
    c = modelh.contacts(m)
    assert c["n_atoms"] == 1 and len(c["clashes"]) == 1


def test_hydrogen_bond_is_no_clash_on_a_protein(bpti):
    """On BPTI with hydrogens: backbone H...O pairs overlapping >= 0.4 A are hydrogen bonds, never clashes; the
    clashscore of the deposited fragment is small."""
    _, mh = bpti
    t = modelh.atom_types(mh)
    c = modelh.contacts(mh, types=t, hbonds=True)
    hb = {(int(i), int(j)) for i, j, o in c["hbonds"] if o >= 0.4}
    cl = {(int(i), int(j)) for i, j, _ in c["clashes"]}
    assert len(hb) > 5 and not (hb & cl)
    assert 0 <= c["clashscore"] < 40


def test_ligand_hydrogens_from_its_ccd_entry():
    """A ligand the restraint library lacks gets its CCD entry's hydrogens, fitted on each parent's neighbours."""
    from celeris import modelligand
    path = os.path.join(DATA, "ccd", "STI.cif")
    T = modelligand._ccd_parse(path, "STI")
    n = len(T["atoms"])
    m = _model(T["atoms"], ["STI"] * n, T["xyz"], T["el"], resseq=["1"] * n)
    mh = modelh.add_hydrogens(m, ccd=lambda name: path if name == "STI" else None)
    ent = modelh._ccd_entry(path, "STI")
    want = [a for a, (e, _) in ent["atoms"].items() if e == "H"]
    names = np.char.strip(mh.name.astype(str))
    got = names[mh.element.astype(str) == "H"]
    assert sorted(got) == sorted(want)
    for a in want[:10]:                                                # along the ideal X-H directions
        k = int(np.flatnonzero(names == a)[0])
        par = [q for q in ent["bonds"] if a in q[:2]][0]
        p = par[0] if par[1] == a else par[1]
        kp = int(np.flatnonzero(names == p)[0])
        u = mh.xyz[k] - mh.xyz[kp]
        v = ent["atoms"][a][1] - ent["atoms"][p][1]
        assert u @ v / np.linalg.norm(u) / np.linalg.norm(v) > 0.999


def test_rna_hydrogens_and_contacts():
    """A nucleic acid fragment: base, sugar and phosphate hydrogens placed (wwPDB H2' / H2'' names), contacts counted."""
    m = mv.read_model(os.path.join(DATA, "frag_rna.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    mh = modelh.add_hydrogens(m)
    names = set(np.char.strip(mh.name.astype(str))[mh.element.astype(str) == "H"])
    assert {"H1'", "H8", "HO2'"} & names
    c = modelh.contacts(mh)
    assert np.isfinite(c["clashscore"]) and c["n_atoms"] == int((np.asarray(mh.occ) > 0.1).sum())


def test_editor_ops(tmp_path):
    """The editor's ops: hydrogens and contacts near the centre, the whole model's clashscore, the model with H written."""
    import torch
    from types import SimpleNamespace
    from celeris import modelzone as mz
    from test_modelrefine import APIX, RES, SILENT, frag, synth
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    centre = eng._vox(eng.x.mean(0))
    near = mz._handle(None, j, eng, "contacts_near", {"centre": centre, "radius": 8.0})
    assert len(near["h"]) > 20 and all(0 <= h[0] < len(eng.x) for h in near["h"])
    cs = mz._handle(None, j, eng, "clashscore", {})
    assert np.isfinite(cs["clashscore"]) and cs["hydrogens_placed"] > len(eng.x) // 2
    out = mz._handle(None, j, eng, "write_hydrogens", {})
    w = mv.read_model(out["path"])
    assert (w.element.astype(str) == "H").sum() == out["hydrogens"] and len(w) == out["atoms"]


def test_review_edge_cases():
    """Atom order does not change the count (Probe's exclusion is per source: a Zn-bridged Cys pair); an empty model; a
    model with hydrogens kept as it is with its index; one dictionary lookup per residue name, none for ions."""
    xyz = [[0.0, 0.0, 0.0], [1.53, 0.0, 0.0], [3.0, 1.4, 0.0], [4.6, 0.0, 0.0], [4.2, -1.6, 0.6]]   # CB SG ZN SG CB
    names, res, el = ["CB", "SG", "ZN", "SG", "CB"], ["CYS", "CYS", "ZN", "CYS", "CYS"], ["C", "S", "ZN", "S", "C"]
    seq = ["1", "1", "9", "2", "2"]
    a = modelh.contacts(_model(names, res, xyz, el, resseq=seq))["clashscore"]
    o = [4, 3, 2, 1, 0]
    b = modelh.contacts(_model([names[k] for k in o], [res[k] for k in o], [xyz[k] for k in o], [el[k] for k in o],
                               resseq=[seq[k] for k in o]))["clashscore"]
    assert a == b
    e = modelh.contacts(_model([], [], np.zeros((0, 3)), []))
    assert e["clashscore"] == 0.0 and e["n_atoms"] == 0
    m = _model(["C1", "H1"], ["LIG", "LIG"], [[0, 0, 0], [0.97, 0, 0]], ["C", "H"], resseq=["1", "1"])
    mh, ix = modelh.add_hydrogens(m, keep_input=True, index=True)
    assert mh is m and list(ix) == [0, 1]
    asked = []
    m = _model(["MG", "MG", "C1", "C2", "C1", "C2"], ["MG", "MG", "XYZ", "XYZ", "XYZ", "XYZ"],
               [[0, 0, 0], [9, 0, 0], [20, 0, 0], [21.5, 0, 0], [30, 0, 0], [31.5, 0, 0]], ["MG", "MG", "C", "C", "C", "C"],
               resseq=["1", "2", "3", "3", "4", "4"])
    modelh.add_hydrogens(m, ccd=lambda name: asked.append(name))
    assert asked == ["XYZ"]


def _serine_with(water_b=None, water_dihedral=60.0, water_d=2.7):
    """BPTI's Ser 47 alone without its N (a fragment's first N accepts H-bonds in Reduce), optionally with one water
    near its OG at a dihedral (CA-CB-OG-water) and distance."""
    m = mv.read_model(os.path.join(DATA, "frag_bpti.pdb"))
    keep = (np.char.strip(m.resseq.astype(str)) == "47") & (np.char.strip(m.name.astype(str)) != "N") \
        & ~np.isin(m.element.astype(str), ("H", "D"))
    m = mv.subset(m, keep)
    if water_b is None:
        return m
    names = np.char.strip(m.name.astype(str))
    og, cb, ca = (m.xyz[int(np.flatnonzero(names == a)[0])] for a in ("OG", "CB", "CA"))
    u = modelh._rotor(og, cb, ca, [water_dihedral])[0] - og
    w = og + u / np.linalg.norm(u) * water_d
    return _model(list(m.name) + ["O"], list(m.resname) + ["HOH"], np.vstack([m.xyz, w]), list(m.element) + ["O"],
                  resseq=list(m.resseq) + ["900"], chain=list(m.chain) + ["W"], het=[False] * len(m) + [True],
                  occ=list(m.occ) + [1.0]), water_b


def _hg_dihedral(mh):
    names = np.char.strip(mh.name.astype(str))
    p = [mh.xyz[int(np.flatnonzero(names == a)[0])] for a in ("CA", "CB", "OG", "HG")]
    return modelh._dihedral(*p)


def test_hydroxyl_by_reduce_rules():
    """Reduce's OH search: a hydroxyl touching nothing keeps 180 deg (its probe radius is 0: no contact score); one in
    reach of a water O turns its H to it; a water Reduce ignores (B >= 40) does not count."""
    assert abs(modelh._clamp(_hg_dihedral(modelh.add_hydrogens(_serine_with())) - 180.0)) < 1.0
    m, _ = _serine_with(water_b=20.0)
    m.b[-1] = 20.0
    assert abs(modelh._clamp(_hg_dihedral(modelh.add_hydrogens(m)) - 60.0)) < 25.0   # (off-axis where the H-bond is short)
    m.b[-1] = 60.0
    assert abs(modelh._clamp(_hg_dihedral(modelh.add_hydrogens(m)) - 180.0)) < 1.0


def test_write_with_h_keeps_rotor_hydrogens_clear(bpti, tmp_path):
    """Write with H (rotor_clearance): no OH / SH / NH3+ hydrogen within ROTOR_CLEARANCE of a heavy atom other than its
    parent, though the clashscore's placement may aim one at a too-close acceptor (a water at 2.45 A here)."""
    from scipy.spatial import cKDTree
    m, _ = _serine_with(water_b=20.0, water_d=2.45)
    m.b[-1] = 20.0
    for mm in (m, bpti[0]):
        out = modelh.write_with_hydrogens(mm, str(tmp_path / "h.cif"))
        el, nm = modelh._el(out), np.char.strip(out.name.astype(str))
        rot = np.flatnonzero((el == "H") & np.isin(nm, ["HG", "HG1", "HH", "HZ1", "HZ2", "HZ3"]))
        heavy = np.flatnonzero(el != "H")
        d = cKDTree(out.xyz[heavy]).query(out.xyz[rot], k=2)[0][:, 1]
        assert (d >= modelh.ROTOR_CLEARANCE - 1e-6).all()


def test_ligand_hydrogens_only_for_reduces_dictionary(monkeypatch):
    """MolProbity's Reduce places no hydrogens on a ligand its het dictionary lacks (a newer or 5-character code), and
    the wwPDB's reports count none there: the clashscore's placement follows it; Write with H (all_ligands) does not."""
    from celeris import modelligand
    codes = modelh.reduce_het_codes()
    assert {"ALA", "HEM", "NAG", "STI", "UNK"} <= codes and "A1KB5" not in codes
    path = os.path.join(DATA, "ccd", "STI.cif")
    T = modelligand._ccd_parse(path, "STI")
    n = len(T["atoms"])
    m = _model(T["atoms"], ["STI"] * n, T["xyz"], T["el"], resseq=["1"] * n)
    monkeypatch.setattr(modelh, "_REDUCE_HET", set(codes) - {"STI"})
    ccd = lambda name: path if name == "STI" else None      # noqa: E731
    assert (modelh._el(modelh.add_hydrogens(m, ccd=ccd)) == "H").sum() == 0
    assert (modelh._el(modelh.add_hydrogens(m, ccd=ccd, all_ligands=True)) == "H").sum() > 20


def test_large_rotor_set_and_snapping():
    """A connected set of 70 hydroxyls (Ser copies 4.9 A apart, one coarse state each) is placed without error (no array
    dimension per rotor: NumPy allows 64);
    a fractional angle in a blocked arc snaps to the clear angle on each side."""
    s = _serine_with()
    n = len(s)
    reps = 70
    xyz = np.vstack([s.xyz + np.array([4.9 * k, 0.0, 0.0]) for k in range(reps)])
    m = _model(list(s.name) * reps, list(s.resname) * reps, xyz, list(s.element) * reps,
               resseq=[str(10 * k + 1) for k in range(reps) for _ in range(n)], het=[False] * (n * reps))
    mh = modelh.add_hydrogens(m)
    assert (np.char.strip(mh.name.astype(str)) == "HG").sum() == reps
    mask = np.zeros(360, bool)
    mask[[0, 90]] = True
    assert modelh._snap_clear([0.4], mask) == [90.0, 0.0] and modelh._snap_clear([10.0], None) == [10.0]


def _his_with(near_nd1=None, near_ne2=None, d=2.8):
    """A His (the mucin fragment's 325) alone, optionally with one atom (("O", "XYZ") an acceptor, ("ZN", "ZN") a metal)
    out from ND1 / NE2 in the ring plane at d A."""
    m = mv.read_model(os.path.join(DATA, "frag_glycan_mucin.pdb"))
    m = mv.subset(m, (np.char.strip(m.resseq.astype(str)) == "325") & (np.char.strip(m.resname.astype(str)) == "HIS"))
    names = np.char.strip(m.name.astype(str))
    at = {a: m.xyz[int(np.flatnonzero(names == a)[0])] for a in ("CG", "ND1", "CD2", "CE1", "NE2")}
    add = []
    for n_, (a, b, c) in ((near_nd1, ("ND1", "CG", "CE1")), (near_ne2, ("NE2", "CD2", "CE1"))):
        if n_ is not None:
            u = at[a] - 0.5 * (at[b] + at[c])
            add.append((n_, at[a] + u / np.linalg.norm(u) * d))
    return _model(list(m.name) + [e for (e, _), _ in add], list(m.resname) + [r for (_, r), _ in add],
                  np.vstack([m.xyz] + [p[None] for _, p in add]), list(m.element) + [e for (e, _), _ in add],
                  resseq=list(m.resseq) + [str(900 + k) for k in range(len(add))], chain=list(m.chain) + ["X"] * len(add),
                  het=[False] * len(m) + [True] * len(add))


def _his_h(mh):
    nm = set(np.char.strip(mh.name.astype(str))[np.char.strip(mh.resname.astype(str)) == "HIS"])
    return ("HD1" in nm, "HE2" in nm)


def test_his_protonation_by_reduce_rules():
    """Reduce's His (FlipMemo, flips penalised away): HE2 where nothing decides; the N whose H reaches an acceptor; the
    N away from a bound metal; both ring H never at MolProbity's -pen9999, with his_both (Write with H) where an
    acceptor faces each N."""
    O, ZN = ("O", "XYZ"), ("ZN", "ZN")
    assert _his_h(modelh.add_hydrogens(_his_with())) == (False, True)
    assert _his_h(modelh.add_hydrogens(_his_with(near_nd1=O))) == (True, False)
    assert _his_h(modelh.add_hydrogens(_his_with(near_ne2=O))) == (False, True)
    assert _his_h(modelh.add_hydrogens(_his_with(near_nd1=ZN, d=2.1))) == (False, True)
    assert _his_h(modelh.add_hydrogens(_his_with(near_ne2=ZN, d=2.1))) == (True, False)
    both = _his_with(near_nd1=O, near_ne2=O)
    assert sum(_his_h(modelh.add_hydrogens(both))) == 1
    assert _his_h(modelh.add_hydrogens(both, his_both=True)) == (True, True)


def test_lysine_nh3_at_reduces_length(bpti):
    """Lys NZ carries its three hydrogens at Reduce's 0.89 A (StdResH: HZ1-3, NH3FLAG), as the free N terminus does;
    the 0.86 A of other N-H bonds moved every Lys HZ by 0.03 A against Reduce's."""
    _, mh = bpti
    nm = np.char.strip(mh.name.astype(str))
    rn = np.char.strip(mh.resname.astype(str))
    key = np.char.add(mh.chain.astype(str), np.char.strip(mh.resseq.astype(str)))
    d = []
    for k in np.unique(key[rn == "LYS"]):
        r = key == k
        nz = mh.xyz[r & (nm == "NZ")]
        hz = mh.xyz[r & np.isin(nm, ("HZ1", "HZ2", "HZ3"))]
        d += list(np.linalg.norm(hz - nz, axis=1))
    assert len(d) >= 6 and np.allclose(d, 0.89, atol=1e-3)


def _reduce_reference():
    import json
    with open(os.path.join(DATA, "phenix_clashscore_fragments.json"), encoding="utf-8") as f:
        return json.load(f)["fragments"]


def _ours_vs_reduce(fn, ccd=None):
    """Our hydrogens on a test fragment against Reduce's (Phenix 2.1-6048, recorded): {(chain, number, residue, atom):
    distance (A) from the nearest of ours}."""
    from scipy.spatial import cKDTree
    m = mv.read_model(os.path.join(DATA, fn))
    m = mv.subset(m, ~np.isin(np.char.strip(m.element.astype(str)), ("H", "D")))
    mh = modelh.add_hydrogens(m, ccd=ccd)
    ours = mh.xyz[np.char.strip(mh.element.astype(str)) == "H"]
    ref = _reduce_reference()[fn]["hydrogens"]
    d, _ = cKDTree(ours).query(np.array([h[5:8] for h in ref], float))
    return {tuple(h[:4]): float(e) for h, e in zip(ref, d)}


def test_aromatic_hydrogens_take_reduces_radius_in_its_score():
    """Reduce scores against aromatic hydrogens (Har / Ha+p) with 1.05 A, not the aliphatic 1.22 A: a Tyr OH next to
    another ring's H keeps Reduce's orientation (frag_atp_site E122, Reduce 4.16 in Phenix 2.1-6048)."""
    d = _ours_vs_reduce("frag_atp_site.pdb")
    assert d[("E", "122", "TYR", "HH")] < 0.02


def test_hydroxyl_start_angle_from_its_aromatic_neighbour():
    """Reduce's OH search tries each acceptor in reach, the bonded aromatic carbon too (Tyr CZ, an acceptor in Reduce),
    whose dihedral is zero there: the start angle, 180 deg. With nothing else near, a Tyr HH stays in the ring plane
    where Reduce puts it (bpti Tyr 10, 21, 23; it went to the first of the other candidates, 165 deg)."""
    d = _ours_vs_reduce("frag_bpti.pdb")
    for r in ("10", "21", "23"):
        assert d[("A", r, "TYR", "HH")] < 0.02


def _ccd_dir():
    def ccd(name):
        p = os.path.join(DATA, "ccd", name + ".cif")
        return p if os.path.exists(p) else None
    return ccd


def test_het_hydrogens_at_reduces_dictionary_lengths():
    """A residue outside Reduce's own tables takes its hydrogens from Reduce's het dictionary, where every C-H is
    0.97 A (N-H 0.86, O-H 0.84, S-H 1.2), aromatic ones too: the ATP ring's H2 / H8 (frag_atp_site, Reduce 4.16)."""
    d = _ours_vs_reduce("frag_atp_site.pdb", ccd=_ccd_dir())
    assert d[("E", "355", "ATP", "H2")] < 0.005 and d[("E", "355", "ATP", "H8")] < 0.005


def test_amide_hydrogens_in_reduces_plane():
    """Reduce puts an Asn / Gln / Arg / base NH2 at 120 deg, cis and trans to its plan's atom (Asn OD1, Gln OE1, Arg
    NE, base C5 / N3 / N1), and on a glycosylated Asn keeps the plan's H away from the sugar: positions and names as
    Reduce 4.16's (they were in the CB / CG plane, 0.03 - 0.09 A off)."""
    d = _ours_vs_reduce("frag_bpti.pdb")
    for key in [("A", "24", "ASN", "HD21"), ("A", "24", "ASN", "HD22"), ("A", "31", "GLN", "HE21"),
                ("A", "31", "GLN", "HE22"), ("A", "44", "ASN", "HD21")]:
        assert d[key] < 0.005
    assert _ours_vs_reduce("frag_glycan_complex.pdb", ccd=_ccd_dir())[("A", "297", "ASN", "HD22")] < 0.005
    m = mv.read_model(os.path.join(DATA, "frag_bpti.pdb"))
    mh = modelh.add_hydrogens(mv.subset(m, ~np.isin(np.char.strip(m.element.astype(str)), ("H", "D"))))
    nm, rs_ = np.char.strip(mh.name.astype(str)), np.char.strip(mh.resseq.astype(str))
    ref = {tuple(h[:4]): h[5:8] for h in _reduce_reference()["frag_bpti.pdb"]["hydrogens"]}
    for a in ("HD21", "HD22"):
        assert np.linalg.norm(mh.xyz[(rs_ == "24") & (nm == a)][0] - ref[("A", "24", "ASN", a)]) < 0.005
    for fn in ("frag_dna_duplex.pdb", "frag_rna.pdb"):
        m = mv.read_model(os.path.join(DATA, fn))
        mh = modelh.add_hydrogens(mv.subset(m, ~np.isin(np.char.strip(m.element.astype(str)), ("H", "D"))))
        pos = {(str(c), r, a): p for c, r, a, p in zip(mh.chain.astype(str), np.char.strip(mh.resseq.astype(str)),
                                                       np.char.strip(mh.name.astype(str)), mh.xyz)}
        for h in _reduce_reference()[fn]["hydrogens"]:
            if h[3] in ("H61", "H62", "H41", "H42", "H21", "H22"):
                assert np.linalg.norm(pos[(h[0], h[1], h[3])] - h[5:8]) < 0.005


def test_rotor_dihedrals_from_reduces_plan_atoms():
    """A rotor's and a methyl's angles are measured from the atom Reduce's plan names (the N terminus from C, a
    ribose O2' from C3', Ser OG from CA ...), not the library's first neighbour: the N-terminal NH3+ and RNA HO2' sit
    where Reduce 4.16 puts them (bpti Arg 1, frag_rna C 124 / 127 / 128)."""
    d = _ours_vs_reduce("frag_bpti.pdb")
    assert all(d[("A", "1", "ARG", h)] < 0.005 for h in ("H1", "H2", "H3"))
    d = _ours_vs_reduce("frag_rna.pdb")
    assert all(d[("N", r, "C", "HO2'")] < 0.005 for r in ("124", "127", "128"))


def test_nucleic_chain_ends_carry_terminal_hydroxyls():
    """Reduce gives a nucleotide's O5' / O3' a hydrogen when no phosphorus is bonded to it (IFNOPO4: a 5' or 3' end),
    turned like any OH: DNA 5' ends and an RNA 3' end as Reduce 4.16 (Phenix 2.1-6048) places them, and the duplex
    fragment's clashscore equal to phenix.clashscore's."""
    d = _ours_vs_reduce("frag_dna_duplex.pdb")
    assert d[("A", "1", "DC", "HO5'")] < 0.02 and d[("B", "13", "DC", "HO5'")] < 0.02
    assert _ours_vs_reduce("frag_rna.pdb")[("N", "129", "G", "HO3'")] < 0.02
    m = mv.read_model(os.path.join(DATA, "frag_dna_duplex.pdb"))
    mh = modelh.add_hydrogens(mv.subset(m, ~np.isin(np.char.strip(m.element.astype(str)), ("H", "D"))))
    ref = _reduce_reference()["frag_dna_duplex.pdb"]
    c = modelh.contacts(mh)
    assert c["n_atoms"] == ref["n_atoms"] and abs(c["clashscore"] - ref["clashscore"]) < 0.005


def test_peptide_hydrogen_left_out_on_a_compressed_bond():
    """Reduce's bond-bump test: the amide H of E 166 (its C-N bond 1.14 A) would sit closer to the previous C than that
    C's radius + 0.125 A, so Reduce 4.16 places none; the fragment's atom count and clashscore then equal
    phenix.clashscore's (10.164, 1279 atoms)."""
    m = mv.read_model(os.path.join(DATA, "frag_atp_site.pdb"))
    mh = modelh.add_hydrogens(mv.subset(m, ~np.isin(np.char.strip(m.element.astype(str)), ("H", "D"))), ccd=_ccd_dir())
    nm, rs_ = np.char.strip(mh.name.astype(str)), np.char.strip(mh.resseq.astype(str))
    assert not ((rs_ == "166") & (nm == "H")).any() and ((rs_ == "167") & (nm == "H")).any()
    ref = _reduce_reference()["frag_atp_site.pdb"]
    c = modelh.contacts(mh)
    assert c["n_atoms"] == ref["n_atoms"] and abs(c["clashscore"] - ref["clashscore"]) < 0.005


def test_n_terminus_by_residue_number():
    """Reduce takes a chain start with residue number <= 1 for an N terminus (NH3+), any other for a fragment (no H
    on N): Met 0 of two chains gets H1-H3 where Reduce 4.16 (Phenix 2.1-6048) puts them."""
    d = _ours_vs_reduce("frag_nterm.pdb", ccd=_ccd_dir())
    for c in ("A", "B"):
        assert all(d[(c, "0", "MET", h)] < 0.02 for h in ("H1", "H2", "H3"))


def test_rotors_scored_with_reduces_atom_typing():
    """Reduce's placement scores with its own typing, not Probe's: every O / S, aromatic C, the acceptor N of its tables
    or a het N with one or two connections accept; a His ring C is a plain C (1.70 A). With Probe's acceptors the Thr
    OG1 rotors of frag_atp_site E 324 and frag_glycan_plant A 232 turned elsewhere than Reduce 4.16 (Phenix 2.1-6048)."""
    assert _ours_vs_reduce("frag_atp_site.pdb", ccd=_ccd_dir())[("E", "324", "THR", "HG1")] < 0.02
    assert _ours_vs_reduce("frag_glycan_plant.pdb", ccd=_ccd_dir())[("A", "232", "THR", "HG1")] < 0.02


def test_hydrogens_on_a_stretched_bond_follow_the_library():
    """Reduce's plans name their atoms, so a bond the model stretched (Arg 19 CG-CD 1.81 A, beyond a distance rule)
    still holds both CH2 groups: CG and CD carry two H each where Reduce 4.16 puts them, and the fragment's clashscore
    equals phenix.clashscore's (16.556; one H each and 26.667 before)."""
    d = _ours_vs_reduce("frag_arg_stretched.pdb", ccd=_ccd_dir())
    assert all(d[("A", "19", "ARG", h)] < 0.02 for h in ("HG2", "HG3", "HD2", "HD3"))
    m = mv.read_model(os.path.join(DATA, "frag_arg_stretched.pdb"))
    c = modelh.contacts(modelh.add_hydrogens(m, ccd=_ccd_dir()))
    ref = _reduce_reference()["frag_arg_stretched.pdb"]
    assert c["n_atoms"] == ref["n_atoms"] and abs(c["clashscore"] - ref["clashscore"]) < 0.005


def test_clashscore_on_pdb_precision():
    """MolProbity hands Reduce and Probe a PDB file: the model's coordinates at 3 decimals, Reduce's hydrogens written
    at 3 decimals. On a fragment of an entry deposited with 5 decimals a Lys HA - HD3 contact sits at -0.400 A there
    (phenix.clashscore 4.44, Phenix 2.1-6048) and at -0.399 A at full precision."""
    m = mv.read_model(os.path.join(DATA, "frag_precision.cif"))
    r = modelh.for_report(m, log=lambda *_: None)
    ref = _reduce_reference()["frag_precision.cif"]
    assert r["summary"]["clashscore_atoms"] == ref["n_atoms"]
    assert abs(r["summary"]["clashscore"] - ref["clashscore"]) < 0.005
    assert np.allclose(modelh.pdb_precision(m).xyz, np.round(m.xyz, 3), atol=1.0001e-3)


def test_het_hydrogens_by_reduces_plans():
    """A residue outside Reduce's own tables gets its hydrogens by Reduce's plans from its CCD entry: plan types by the
    parent's bonds, dihedrals from the entry's bond order, no H on a phosphate's O, an OH / NH3 left out on a parent
    with a second bond, and the bond-bump test (an unknown residue's N keeps the one of H / H2 clear of the peptide C).
    A phospholipid / cardiolipin site and a stretch of UNK residues: every hydrogen where Reduce 4.16 puts it and the
    clashscore phenix.clashscore's (Phenix 2.1-6048; before, a CCD fit left 0.02 - 0.06 A off, and UNK had HA only)."""
    for fn in ("frag_lipid.pdb", "frag_unk.pdb"):
        d = _ours_vs_reduce(fn, ccd=_ccd_dir())
        assert max(d.values()) < 0.02, fn
        r = modelh.for_report(mv.read_model(os.path.join(DATA, fn)), ccd=_ccd_dir(), log=lambda *_: None)
        ref = _reduce_reference()[fn]
        assert r["summary"]["clashscore_atoms"] == ref["n_atoms"], fn
        assert abs(r["summary"]["clashscore"] - ref["clashscore"]) < 0.005, fn



def test_aromatic_methyls_take_one_of_reduces_two_sets():
    """A methyl on a flat 5- or 6-membered ring of a ligand (Reduce's RotAromMethyl: the ring its depth-first search
    finds from the methyl, every ring dihedral within 10 deg of 0 / 180) takes the better of two staggered sets, 150 and
    -30 deg, not the fixed plan; a ligand with a library entry gets Reduce's plans too. A bacteriochlorophyll site:
    clashscore and atom count phenix.clashscore's (Phenix 2.1-6048; before 22.27 against 20.24)."""
    fn = "frag_bcl.pdb"
    r = modelh.for_report(mv.read_model(os.path.join(DATA, fn)), ccd=_ccd_dir(), log=lambda *_: None)
    ref = _reduce_reference()[fn]
    assert r["summary"]["clashscore_atoms"] == ref["n_atoms"]
    assert abs(r["summary"]["clashscore"] - ref["clashscore"]) < 0.005
    d = _ours_vs_reduce(fn, ccd=_ccd_dir())
    assert sum(v < 0.02 for v in d.values()) >= len(d) - 3      # (one methyl of the site takes the other set)


def test_fixed_hydrogens_with_reduces_arithmetic():
    """Every hydrogen Reduce places by a fixed plan (CH, CH2 - type 2 -, methyls and NH2 - type 3 -, the peptide H -
    type 5 -) where Reduce 4.16 writes it, to the last of its 3 decimals, on a protein fragment at PDB precision. The
    rotors (OH / SH, NH3+) are left out: Reduce turns them step by step. Before, our own trigonometry (an H-C-H of 107
    deg, the peptide H fitted 4.77 deg off the bisector) put them within 5e-5 A, and 1 - 2 in 10 rounded the other way."""
    from scipy.spatial import cKDTree
    rotor = {"HG", "HG1", "HH", "H1", "H2", "H3", "HZ1", "HZ2", "HZ3"}
    for fn in ("frag_bpti.pdb", "frag_protein.pdb", "frag_arg_stretched.pdb"):
        m = mv.read_model(os.path.join(DATA, fn))
        mh = modelh.for_report(m, log=lambda *_: None)["model"]
        ours = mh.xyz[np.char.strip(mh.element.astype(str)) == "H"]
        ref = [h for h in _reduce_reference()[fn]["hydrogens"] if h[3] not in rotor]
        d, _ = cKDTree(ours).query(np.array([h[5:8] for h in ref], float))
        assert len(ref) > 100 and d.max() < 1e-6, (fn, [tuple(h[:4]) for h, e in zip(ref, d) if e >= 1e-6][:5])


def test_a_metal_beside_a_carbon_or_peptide_n_changes_no_plan():
    """Reduce's plans take their atoms by name: a zinc 2.0 - 2.4 A from a Cys CB or a peptide N (a tetra-Cys site)
    leaves their CH2 / NH plans as they are. Our neighbour list once took the metal as a third bond, so those H went
    missing. Atom count and clashscore phenix.clashscore's (Phenix 2.1-6048; before, 102 atoms and 19.61 against
    104 and 19.23)."""
    fn = "frag_zn_site.pdb"
    r = modelh.for_report(mv.read_model(os.path.join(DATA, fn)), log=lambda *_: None)
    ref = _reduce_reference()[fn]
    assert r["summary"]["clashscore_atoms"] == ref["n_atoms"]
    assert abs(r["summary"]["clashscore"] - ref["clashscore"]) < 0.005
    d = _ours_vs_reduce(fn)
    assert sum(v < 0.02 for v in d.values()) >= len(d) - 2      # (rotor H aside)


def test_peptide_hydrogen_per_alternate_of_the_previous_carbon():
    """A peptide N without alternates after a residue whose C has two conformers gets one H per conformer of that C,
    each with its label and occupancy (Reduce), not one H from the first. Atom count and clashscore
    phenix.clashscore's (Phenix 2.1-6048; before, 486 atoms and 8.23 against 487 and 8.21)."""
    fn = "frag_alt_peptide.pdb"
    r = modelh.for_report(mv.read_model(os.path.join(DATA, fn)), log=lambda *_: None)
    ref = _reduce_reference()[fn]
    assert r["summary"]["clashscore_atoms"] == ref["n_atoms"]
    assert abs(r["summary"]["clashscore"] - ref["clashscore"]) < 0.005
    mh = r["model"]
    k = ((np.char.strip(mh.chain.astype(str)) == "B") & (np.char.strip(mh.resseq.astype(str)) == "48")
         & (np.char.strip(mh.name.astype(str)) == "H"))
    assert sorted(np.char.strip(mh.altloc.astype(str))[k]) == ["A", "B"]
    assert np.allclose(mh.occ[k], 0.5)
    want = [h[5:8] for h in ref["hydrogens"] if h[1] == "48" and h[3] == "H"]
    assert len(want) == 2 and np.allclose(sorted(map(tuple, mh.xyz[k])), sorted(map(tuple, want)), atol=1.5e-3)


def test_hydrogens_per_conformer_of_a_parents_plan_atoms():
    """An atom without alternates whose plan atoms have two conformers (a peptide N after a CA in alternates) gets its
    hydrogen once per conformer, with that conformer's label and occupancy, as Reduce does. Before, it got one H. Atom
    count and clashscore are phenix.clashscore's (Phenix 2.1-6048; before, 148 atoms and 6.76 against 149 and 6.71)."""
    fn = "frag_alt_ca.pdb"
    r = modelh.for_report(mv.read_model(os.path.join(DATA, fn)), log=lambda *_: None)
    ref = _reduce_reference()[fn]
    assert r["summary"]["clashscore_atoms"] == ref["n_atoms"]
    assert abs(r["summary"]["clashscore"] - ref["clashscore"]) < 0.005
    mh = r["model"]
    k = ((np.char.strip(mh.chain.astype(str)) == "H") & (np.char.strip(mh.resseq.astype(str)) == "108")
         & (np.char.strip(mh.name.astype(str)) == "H"))
    assert sorted(np.char.strip(mh.altloc.astype(str))[k]) == ["A", "B"]


def test_an_nitrogens_links_as_reduce_finds_them():
    """Which atoms count as an N's neighbours for its plan, as in Reduce: the peptide C only when isConnected holds (same
    chain, C - N between 1.1 and 1.7 A; a residue whose N lies 1.33 A from another chain's C has no peptide H); a
    side-chain N's contact with another residue (Arg NH2 - O, Lys NZ - N, Trp NE1 - O at 1.4 - 1.5 A) changes no plan
    and is left to the bond-bump test; an NH3+ with a second bond gets the plan's three positions, less those closer to
    a bonded atom than its radius + 0.125 A, not a rotor. Atom counts and clashscores are phenix.clashscore's (Phenix
    2.1-6048; before, 88 / 97 / 247 atoms against 87 / 99 / 249)."""
    for fn in ("frag_chain_link.pdb", "frag_n_links.pdb", "frag_n_links2.pdb"):
        r = modelh.for_report(mv.read_model(os.path.join(DATA, fn)), ccd=_ccd_dir(), log=lambda *_: None)
        ref = _reduce_reference()[fn]
        assert r["summary"]["clashscore_atoms"] == ref["n_atoms"], fn
        assert abs(r["summary"]["clashscore"] - ref["clashscore"]) < 0.005, fn


def test_pseudouridine_chain_ends_carry_terminal_hydroxyls():
    """PSU's chain-form entry has no HO5' / HO3' (as U's): a free O5' / O3' gets its hydroxyl by Reduce's rule, the
    same as on U."""
    from celeris import modelbuild
    lig = modelbuild.ideal("PSU")
    names = [a for a in lig if not a.startswith("_") and a not in ("P", "OP1", "OP2", "OP3")]
    m = _model(names, ["PSU"] * len(names), [lig[a] for a in names], [lig["_elements"][a] for a in names],
               resseq=["1"] * len(names), het=[False] * len(names))
    got = set(modelh.add_hydrogens(m).name.astype(str))
    assert {"HO5'", "HO3'"} <= got


def test_placement_kept_on_disk_by_its_inputs(tmp_path, monkeypatch):
    """for_report's hydrogens (placed_cached): placed once per model, CCD entries and placing code, read back after
    (the editor's first opening spent ~85 % placing them, again after any measuring module's update); a moved atom
    places them again. The answer is the same either way."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    m = mv.read_model(os.path.join(DATA, "frag_bpti.pdb"))
    m = mv.subset(m, ~np.isin(np.asarray(m.element).astype(str), ("H", "D")))
    calls = []
    real = modelh.add_hydrogens
    monkeypatch.setattr(modelh, "add_hydrogens", lambda *a, **k: calls.append(1) or real(*a, **k))
    a = modelh.for_report(m, log=lambda *_: None)
    b = modelh.for_report(m, log=lambda *_: None)
    assert len(calls) == 1 and a["summary"] == b["summary"]
    assert np.array_equal(np.asarray(a["model"].xyz), np.asarray(b["model"].xyz)) and np.array_equal(a["source"], b["source"])
    from dataclasses import replace
    x = np.array(m.xyz, float)
    x[0] += 0.5
    modelh.for_report(replace(m, xyz=x), log=lambda *_: None)
    assert len(calls) == 2
    # the editor passes the CCD as a function: cached the same way (it was refused, so placed at every call); no
    # ligand here, so no entry is asked and the placement is the one without a CCD
    asked = []
    look = lambda name: asked.append(name) or None                      # noqa: E731
    c = modelh.for_report(m, ccd=look, log=lambda *_: None)
    modelh.for_report(m, ccd=look, log=lambda *_: None)
    assert len(calls) == 2 and c["summary"] == a["summary"] and not asked
    # the user's registered monomers are part of the key
    from celeris import restraints as rs
    monkeypatch.setattr(rs, "user_key", lambda: "another")
    modelh.for_report(m, log=lambda *_: None)
    assert len(calls) == 3
    # the store is arrays (no pickle): every file loads with allow_pickle=False
    d = tmp_path / "cfg" / "cache" / "hydrogens"
    files = sorted(d.glob("*.npz"))
    assert files and not list(d.glob("*.tmp"))
    for fn in files:
        with np.load(fn, allow_pickle=False) as z:
            assert "_src" in z.files and "xyz" in z.files


def test_placement_cache_keyed_by_a_ligands_ccd_entry(tmp_path, monkeypatch):
    """A ligand's CCD entry (asked through the editor's function) is part of the key: the entry's file changed, the
    hydrogens are placed again."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    m = mv.read_model(os.path.join(DATA, "frag_bpti.pdb"))
    m = mv.subset(m, ~np.isin(np.asarray(m.element).astype(str), ("H", "D")))
    monkeypatch.setattr(modelh, "_ccd_names", lambda m_: ["LIG"])
    entry = tmp_path / "LIG.cif"
    entry.write_text("data_LIG\n")
    calls = []
    real = modelh.add_hydrogens
    monkeypatch.setattr(modelh, "add_hydrogens", lambda *a, **k: calls.append(1) or real(*a, **k))
    look = lambda name: str(entry) if name == "LIG" else None           # noqa: E731
    modelh.placed_cached(m, look)
    modelh.placed_cached(m, look)
    assert len(calls) == 1
    entry.write_text("data_LIG\n# another version\n")
    modelh.placed_cached(m, look)
    assert len(calls) == 2
