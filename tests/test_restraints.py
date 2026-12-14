# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The restraint library (celeris/restraint_data, scripts/make_monomer_restraints.py, build_restraints.py) and restraints.py:
stored values (Celeris's own amino acids / links, geostd's other monomers, Top8000),
links on real fragments (tests/data/frag_*.pdb, public PDB entries), riding hydrogens, the validation numbers. CPU, no network.

    pytest -q tests/test_restraints.py
"""
import json
import math
import os

import numpy as np
import pytest
import torch

from celeris import glycans
from celeris import modelval as mv
from celeris import restraints as rs

DATA = os.path.join(os.path.dirname(__file__), "data")
PKG = os.path.dirname(rs.__file__)
CPU = torch.device("cpu")


def frag(name):
    return mv.read_model(os.path.join(DATA, f"frag_{name}.pdb"))


AMINO = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE SEP".split()
NUCLEOTIDES = "A C G U PSU 2MG".split()
OWN = AMINO + NUCLEOTIDES + ["AMP", "ADP", "BCL"]


def test_library_values_and_provenance():
    lib = rs.library()
    ala = lib["monomers"]["ALA"]
    b = {(ala["atoms"][i], ala["atoms"][j]): (d, s) for i, j, d, s in ala["bonds"]}
    # Celeris's own entries (measured in PDB entries) within a tenth of an Engh & Huber sd of their values or so
    assert abs(b[("N", "CA")][0] - 1.458) < 0.01 and abs(b[("CA", "C")][0] - 1.525) < 0.01 and abs(b[("C", "O")][0] - 1.231) < 0.01
    assert all(0.009 < s < 0.04 for _, s in b.values())
    c, i, j, k, sg = ala["chir"][0]                                   # CA's hand: (N - CA) . ((C - CA) x (CB - CA)) > 0
    assert [ala["atoms"][q] for q in (c, i, j, k)] == ["CA", "N", "C", "CB"] and sg == 1
    tr = lib["links"]["TRANS"]
    assert tr["bonds"][0][:2] == [[1, "C"], [2, "N"]] and abs(tr["bonds"][0][2] - 1.33) < 0.01
    assert any(t[-1] == "omega" and t[4] == 180.0 for t in tr["tors"]) and not any(t[-1] in ("phi", "psi") for t in tr["tors"])
    for code in "A C G U DA DC DG DT NAG MAN BMA FUC GAL SIA".split() + OWN + ["TPO"]:
        assert code in lib["monomers"], code
    assert set(lib["links"]) == {"TRANS", "PTRANS", "CIS", "PCIS", "p", "rna3p", "rna2p"}, sorted(lib["links"])
    assert set(lib["mods"]) == {"COO", "rna3p", "rna2p", "rna3p_pur", "rna3p_pyr", "rna2p_pur", "rna2p_pyr"}
    for name, (a1, a2, d0) in {"TRANS": ("C", "N", 1.33), "PTRANS": ("C", "N", 1.34), "CIS": ("C", "N", 1.33),
                               "PCIS": ("C", "N", 1.34), "p": ("O3'", "P", 1.60), "rna3p": ("O3'", "P", 1.60),
                               "rna2p": ("O3'", "P", 1.60)}.items():
        bd = [r for r in lib["links"][name]["bonds"] if r[0] == [1, a1] and r[1] == [2, a2]]   # each link's own bond
        assert len(bd) == 1 and abs(bd[0][2] - d0) < 0.015 and 0 < bd[0][3] < 0.05, (name, bd)
    asp = lib["monomers"]["ASP"]                                      # a carboxylate's two O: a two-fold torsion
    assert [t[6] for t in asp["tors"] if t[-1] == "chi2"] == [2]
    for block in [*lib["monomers"].values(), *lib["links"].values(), *lib["mods"].values()]:
        assert all(r[-1] > 0 and math.isfinite(r[-2]) for r in block.get("bonds", []) + block.get("angles", []))
    assert set(glycans.LINK_BOND) == {"O", "N"} and all(1.38 < d < 1.46 and 0 < s < 0.05 for d, s in glycans.LINK_BOND.values())
    for code in OWN:                                                  # CCD names (PDB v3), hydrogens of a chain residue
        m = lib["monomers"][code]
        hn = {h for v in m["h"].values() for h, _ in v}
        if code in AMINO:
            assert not hn & {"H2", "HXT", "HOP2", "HOP3"} and "OXT" not in m["atoms"], code
        elif code in NUCLEOTIDES:                                     # in a chain: no OP3, no 5' / 3' hydroxyls
            assert not hn & {"HOP2", "HOP3", "HO3'", "HO5'"} and "OP3" not in m["atoms"] and "HO2'" in hn, code
        else:                                                         # free ligands: whole molecule, phosphates ionised
            assert not hn & {"HOP2", "HOP3", "HOA2", "HOB2", "HOB3"}, code
    assert lib["monomers"]["ADP"]["group"] == "ligand" and "O3P" in lib["monomers"]["AMP"]["atoms"]
    assert not any(lib["monomers"]["ADP"]["atoms"][c[0]] == "PA" for c in lib["monomers"]["ADP"]["chir"])   # not a hand
    assert "HB3" in {h for h, _ in lib["monomers"]["SER"]["h"]["CB"]}
    src = json.load(open(os.path.join(PKG, "restraint_data", "SOURCES.json"), encoding="utf-8"))
    assert len(src["geostd"]["commit"]) == 40 and "BSD" in src["geostd"]["licence"]
    assert not set(src["monomers"]) & set(OWN)                        # geostd's list: none of Celeris's own
    own = src["celeris_monomers"]
    assert sorted(own["monomers"]) == sorted(OWN) and "Celeris" in own["licence"]
    assert set(own["ccd"]) == set(OWN) and all(len(v["sha256"]) == 64 for v in own["ccd"].values())
    assert os.path.exists(os.path.join(PKG, "restraint_data", own["entries"]))
    assert os.path.exists(os.path.join(PKG, "restraint_data", own["revisions"]))       # each entry's PDB revision
    assert len(own["pdb_sha256"]) == 64 and own["pdb_files"] > 1000 and set(own["versions"]) == {"python", "numpy", "gemmi"}
    assert len(src["reference_data"]["commit"]) == 40 and "CC-BY" in src["reference_data"]["licence"]
    assert os.path.exists(os.path.join(PKG, "restraint_data", "LICENSE.geostd.txt"))
    assert os.path.exists(os.path.join(PKG, "restraint_data", "LICENSE.reference_data.txt"))
    size = sum(os.path.getsize(os.path.join(PKG, "restraint_data", f)) for f in os.listdir(os.path.join(PKG, "restraint_data")))
    assert size < 3e6, f"library {size / 1e6:.1f} MB"


def _peptide(phi, psi):
    """Top8000 percentile at a phi, psi through the module's own lookup."""
    g = rs.grids()
    return lambda cls: float(rs._interp_periodic(torch.as_tensor(g[f"rama_{cls}"][2]), np.array([-180.0, -180.0]), np.array([180.0, 180.0]),
                                                 torch.tensor([[phi, psi]], dtype=torch.float32))[0])


def test_rama_tables():
    assert _peptide(-63, -43)("general") > 0.5                           # alpha
    assert _peptide(-120, 130)("general") > 0.3                          # beta
    assert _peptide(0, 0)("general") < 0.0005                            # forbidden
    assert _peptide(80, 0)("gly") > 0.02
    assert _peptide(60, -120)("transpro") < 0.002


def test_rotamer_tables():
    rows = rs.library()["rotamers"]["LEU"]
    assert {r[0] for r in rows} >= {"tp", "mt"}
    g = rs.grids()
    lo, hi, grid = g["rota_leu"]
    val = rs._interp_periodic(torch.as_tensor(grid), lo, hi, torch.tensor([[-65.0, 175.0], [180.0, 65.0], [0.0, 0.0]]))
    assert val[0] > 0.5 and val[1] > 0.3 and val[2] < 0.003              # mt, tp, eclipsed
    assert len(g["rota_lys"][2].shape) == 4 and len(g["rota_val"][2].shape) == 1


def test_protein_terms_and_links():
    T = rs.build(frag("protein"))
    assert T.links.get("TRANS", 0) + T.links.get("PTRANS", 0) == 44
    tt = rs.Tensors(T, CPU)
    x = torch.as_tensor(T.x0)
    g = rs.validate(tt, x)
    # a deposited refined stretch: restraint rmsd of the kind MolProbity reports for it
    assert g["bond_rmsd"] < 0.02 and g["angle_rmsd"] < 2.0
    assert g["rama_outliers_pct"] < 5
    assert len(T.phi) == len(T.res_name) - 2
    # the C-beta construction reproduces real C-betas
    assert float(rs.cbeta_deviation(tt, x).median()) < 0.15
    # true dihedral: a stretch's omegas near 180
    om = rs.dihedral(x[tt.omega]) * 180 / math.pi
    assert float(((om.abs() - 180).abs()).median()) < 10


def test_riding_hydrogens():
    T = rs.build(frag("protein"))
    tt = rs.Tensors(T, CPU)
    x = torch.as_tensor(T.x0, dtype=torch.float32)
    xh = rs.ride(tt, x)
    assert len(xh) == T.n + T.n_h > T.n * 1.5
    d = (xh[T.n:] - x[tt.h_parent]).norm(dim=1)
    assert float(d.min()) > 0.8 and float(d.max()) < 1.2, "X-H lengths"
    # hydrogens do not sit on heavy atoms other than their parents' neighbours
    dist = torch.cdist(xh[T.n:], x)
    dist[torch.arange(T.n_h), tt.h_parent] = 9
    assert float(dist.min()) > 1.3
    # sp3 C-H: tetrahedral about the three neighbours
    a, _d, h = tt.riding["tetra"]
    u = xh[h[:, 0]] - x[a[:, 0]]
    v = x[a[:, 1]] - x[a[:, 0]]
    ang = torch.acos((u * v).sum(1) / (u.norm(dim=1) * v.norm(dim=1))) * 180 / math.pi
    assert 103 < float(ang.median()) < 115
    # differentiable: moving hydrogens moves their parent's gradient
    y = x.clone().requires_grad_(True)
    rs.ride(tt, y)[T.n:].sum().backward()
    assert y.grad.abs().sum() > 0


def test_nucleic_acid_terms():
    T = rs.build(frag("rna"))
    assert set(T.res_kind) == {"rna"}
    assert T.links.get("rna3p", 0) + T.links.get("rna2p", 0) == 7
    tt = rs.Tensors(T, CPU)
    g = rs.validate(tt, torch.as_tensor(T.x0))
    assert g["bond_rmsd"] < 0.02 and g["angle_rmsd"] < 2.5
    # sugar pucker: delta of the mod in the torsions
    assert any(abs(v[0] - 82) < 1 or abs(v[0] - 145) < 8 for v in T.tor_v)
    # base planes; the ribose centres signed, no hand at the phosphate (its OP1 / OP2 are equivalent)
    assert any(k >= 9 for k in T.planes) and len(T.chir_abs) and not T.chir_abs.any()
    assert {str(T.names[c[0]]).strip() for c in T.chir} == {"C1'", "C2'", "C3'", "C4'"}


def test_glycan_terms_and_links():
    T = rs.build(frag("glycan"))
    assert T.links.get("NAG-ASN") == 1 and T.links.get("BETA1-4") == 1, T.links
    assert "sugar" in T.res_kind
    idx = {k: q for k, q in zip(T.res_name, T.res_atoms) if k == "NAG"}
    assert idx
    tt = rs.Tensors(T, CPU)
    g = rs.validate(tt, torch.as_tensor(T.x0))
    assert g["bond_rmsd"] < 0.035    # 0.032: the file's glycosidic bonds are 1.51 A, the measured targets 1.41 / 1.43
    # the N-glycosidic bond at glycans.LINK_BOND's length is among the bonds
    bonds = {tuple(b): v for b, v in zip(T.bonds.tolist(), T.bond_v.tolist())}
    names = T.names
    nd2 = np.flatnonzero(names == "ND2")
    c1 = np.flatnonzero(names == "C1")
    hit = [v for b, v in bonds.items() if (b[0] in c1 and b[1] in nd2) or (b[1] in c1 and b[0] in nd2)]
    assert hit and hit[0][0] == pytest.approx(glycans.LINK_BOND["N"][0])
    # the ring's torsions keep the chair: geostd's C4-C3-C2-C1 near 52
    assert any(abs(abs(v[0]) - 52.39) < 0.1 for v in T.tor_v)


def test_unknown_ligand_keeps_its_geometry():
    m = frag("protein")
    n = len(m)
    # a small made-up ligand next to the fragment: triangle + tail, restrained to itself, not dropped
    c = m.xyz.mean(0) + np.array([40.0, 0, 0])
    xyz = np.array([[0, 0, 0], [1.5, 0, 0], [2.2, 1.3, 0]]) + c
    lig = mv.Model(xyz=xyz, element=np.array(["C", "C", "O"]), b=np.full(3, 30.0, np.float32), occ=np.ones(3, np.float32),
                   name=np.array(["C1", "C2", "O3"]), resname=np.array(["XQZ"] * 3), chain=np.array(["Z"] * 3),
                   resseq=np.array(["1"] * 3), het=np.ones(3, bool))
    both = mv.Model(*(np.concatenate([getattr(m, f), getattr(lig, f)]) for f in ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")))
    T = rs.build(both)
    assert T.n == n + 3 and "XQZ" in T.self_restrained
    assert (T.bonds >= n).all(1).sum() == 2 and (T.angles >= n).all(1).sum() == 1
    tt = rs.Tensors(T, CPU)
    assert rs.validate(tt, torch.as_tensor(T.x0))["bond_rmsd"] < 0.02


def test_input_hydrogens_are_not_refined_and_water_is_tethered():
    m = frag("protein")
    k = len(m)
    extra = mv.Model(xyz=np.vstack([m.xyz[0] + 1.0, m.xyz[0] + 30]), element=np.array(["H", "O"]), b=np.full(2, 30.0, np.float32), occ=np.ones(2, np.float32),
                     name=np.array(["HXX", "O"]), resname=np.array([m.resname[0], "HOH"]), chain=np.array([m.chain[0], "W"]),
                     resseq=np.array([m.resseq[0], "1"]), het=np.array([False, True]))
    both = mv.Model(*(np.concatenate([getattr(m, f), getattr(extra, f)]) for f in ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")))
    T = rs.build(both)
    assert T.n == k + 1 and len(T.tether) == 1


def test_self_restrained_residues_keep_hands_and_planes():
    """Residues without a library entry keep their input's hands and flat groups: aromatic rings and sp2 centres
    planes, pyramidal C centres chiral volumes of the input's sign. With bonds and 1-3 distances alone, 0.5 A noise
    and 300 L-BFGS iterations flipped 4 of 80 centres of these residues and left rings 0.024 A from flat."""
    from celeris import modelrefine as mr
    names = ("PHE", "TYR", "TRP", "HIS", "ARG", "ASP", "GLU", "ASN", "GLN")
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    T = rs.build(m, no_library=names)
    own = np.isin(np.asarray(T.res_name)[T.atom_res], names)
    chir = T.chir[own[T.chir[:, 0]]]
    assert len(chir) and all(T.el[c] == "C" for c in chir[:, 0])
    rings = [g for k, G in T.planes.items() if k >= 6 for g in G if own[g[0]]]
    assert any(len(g) >= 6 for g in rings)
    y = mr.lbfgs(mr.Energy(T, CPU), torch.as_tensor(T.x0 + np.random.default_rng(0).normal(scale=0.5, size=T.x0.shape).astype(np.float32)),
                 None, 0.0, 300).detach().numpy()

    def vol(x):
        p = x[chir[:, 0]]
        return np.einsum("ij,ij->i", x[chir[:, 1]] - p, np.cross(x[chir[:, 2]] - p, x[chir[:, 3]] - p))
    assert (np.sign(vol(y)) == np.sign(vol(T.x0.astype(float)))).all()
    assert max(rs._plane_rms(y[g]) for g in rings) < 0.01


def test_disulfide_torsion_and_clamped_sigmas():
    """A disulfide gets CB-SG-SG-CB two-fold about +-90 deg; torsion sigmas are clamped (no infinite term)."""
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    # the fragment's cysteine and its copy inverted through a point 1.02 A past SG: SG-SG 2.03 A, a link by distance
    c = np.flatnonzero(m.resname.astype(str) == "CYS")
    a = mv.subset(m, c)
    nm = a.name.astype(str)
    sg, cb = a.xyz[nm == "SG"][0], a.xyz[nm == "CB"][0]
    u = (sg - cb) / np.linalg.norm(sg - cb)
    b = mv.subset(m, c)
    b.xyz = 2 * (sg + 1.015 * u) - a.xyz
    b.chain = np.array(["Y"] * len(b))
    m = mv.Model(*(np.concatenate([getattr(a, f), getattr(b, f)]) for f in ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")))
    T = rs.build(m)
    assert T.links.get("SS") == 1
    ss = [(k, v) for k, v in zip(map(tuple, T.tors), T.tor_v) if T.names[k[1]] == "SG" and T.names[k[2]] == "SG"]
    assert len(ss) == T.links.get("SS", 0) and all(tuple(v) == rs.SS_TORSION for _, v in ss)
    T.tor_v[:, 1] = 0.0
    assert float(rs.Tensors(T, CPU).tor_s.min()) > 0


def test_nh3_hydrogens_ride_on_lysine_and_the_n_terminus():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    T = rs.build(m)
    tt = rs.Tensors(T, CPU)
    xh = rs.ride(tt, torch.as_tensor(T.x0))
    par = T.h_parent
    rn = np.asarray(T.res_name)[T.atom_res]
    nz = np.flatnonzero((T.names == "NZ") & (rn == "LYS"))
    n_term = [q["at"]["N"] for q in [dict(at=a) for a in T.res_atoms] if "N" in q["at"]][:1]
    for p in list(nz) + n_term:
        h = np.flatnonzero(par == p)
        assert len(h) == 3 and T.polar_h[T.n + h].all()
        d = (xh[T.n + h] - xh[p]).norm(dim=1)
        assert torch.allclose(d, torch.full_like(d, rs.NH3_D), atol=1e-4)


def test_switches_for_chi_torsions_and_hydrogen_margins(monkeypatch):
    """CHI_LIB_TORSIONS off drops only the library torsions about bonds a rotamer chi also restrains; NB_MARGIN_H sets
    the contact margin of pairs with a riding H and leaves heavy-atom pairs at NB_MARGIN."""
    from celeris import modelrefine as mr
    m = mv.read_model(os.path.join(DATA, "frag_protein.pdb"))
    T = rs.build(m)
    monkeypatch.setattr(rs, "CHI_LIB_TORSIONS", False)
    T2 = rs.build(m)
    chi_bonds = {frozenset((int(r[1]), int(r[2]))) for _, rows in T.chi.values() for rr in rows for r in rr}
    gone = set(map(tuple, T.tors.tolist())) - set(map(tuple, T2.tors.tolist()))
    assert gone and all(frozenset((b, c)) in chi_bonds for _, b, c, _ in gone)
    assert all(frozenset((int(b), int(c))) not in chi_bonds for _, b, c, _ in T2.tors)
    E = mr.Energy(T, torch.device("cpu"))
    x = torch.as_tensor(T.x0)
    E.refresh(x)
    h = (E.pairs >= E.tt.n).any(1)
    assert h.any() and (~h).any()
    assert torch.allclose(E.r0m, E.r0 - mr.NB_MARGIN)
    monkeypatch.setattr(mr, "NB_MARGIN_H", 0.3)
    E.refresh(x)
    assert torch.allclose(E.r0m[h], E.r0[h] - 0.3) and torch.allclose(E.r0m[~h], E.r0[~h] - mr.NB_MARGIN)


def test_validate_names_its_contact_count_and_keeps_the_old_key():
    """restraints.validate's count of overlapping contact pairs (riding hydrogens, the restraints' radii) is named
    a contact count (contacts_riding, contact_score_riding per 1000 positions), not a clash score: it is not
    MolProbity's clashscore (modelgeom.clashes). The old key clash_score stays, with the same number, for geometry
    stored by older jobs; the weight trials and the stored summaries read the new name."""
    import inspect

    from celeris import modelfit, modelmorph
    from celeris import modelrefine as mr
    T = rs.build(frag("protein"))
    tt = rs.Tensors(T, CPU)
    x = torch.as_tensor(T.x0)
    g = rs.validate(tt, x)
    assert isinstance(g["contacts_riding"], int) and g["contacts_riding"] >= 0
    assert g["contact_score_riding"] == pytest.approx(1000.0 * g["contacts_riding"] / tt.N)
    assert g["clash_score"] == g["contact_score_riding"]
    xs = x.clone()                                             # one residue moved onto another: more contacts
    far = int((x - x[0]).norm(dim=1).argmax())
    sel = torch.as_tensor(np.asarray(T.atom_res) == int(T.atom_res[far]))
    xs[sel] += (x[0] - x[far]) * (1.0 - 1.0 / float((x[0] - x[far]).norm()))
    assert rs.validate(tt, xs)["contacts_riding"] > g["contacts_riding"]
    assert mr.validate_fast(tt, x)["contact_score_riding"] == pytest.approx(g["contact_score_riding"])
    assert "clash score" not in inspect.getdoc(rs.validate)
    for fn in (mr._pick_weight, mr.refine_model):              # the weight trials and the level log read the new name
        assert '["clash_score"]' not in inspect.getsource(fn) and "contact_score_riding" in inspect.getsource(fn), fn.__name__
    assert {k: src for k, src, _d in mr.RESTRAINT_KEYS}["clash_score_riding"] == "contact_score_riding"
    new = mr._restraint_numbers(dict(bond_rmsd=0.01, contact_score_riding=3.21, clash_score=3.21))
    old = mr._restraint_numbers(dict(bond_rmsd=0.01, clash_score=3.21))          # an older job's stored geometry
    assert new == old == dict(bond_rmsd=0.01, clash_score_riding=3.21)
    assert "contact_score_riding" in inspect.getsource(modelfit) and "contact_score_riding" in inspect.getsource(modelmorph)


def test_monomer_build_refuses_an_incomplete_library():
    """make_monomer_restraints.check_library: a link without its connecting bond, an empty modification, a sigma
    that is not positive, an empty entry, a peptide link without omega or an incomplete pucker stops the build."""
    import copy
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(PKG), "scripts"))
    import make_monomer_restraints as mm
    lib = rs.library()
    mons = {c: lib["monomers"][c] for c in mm.OWN}
    mm.check_library(mons, lib["links"], lib["mods"])                # the shipped library passes
    links = copy.deepcopy(lib["links"])
    links["p"]["bonds"] = [r for r in links["p"]["bonds"] if r[:2] != [[1, "O3'"], [2, "P"]]]
    with pytest.raises(SystemExit):
        mm.check_library(mons, links, lib["mods"])
    with pytest.raises(SystemExit):
        mm.check_library(mons, lib["links"], {})
    bad = copy.deepcopy(mons)
    bad["ALA"]["bonds"][0][-1] = 0.0
    with pytest.raises(SystemExit):
        mm.check_library(bad, lib["links"], lib["mods"])
    with pytest.raises(SystemExit):                                  # an empty entry
        mm.check_library({**mons, "ALA": {}}, lib["links"], lib["mods"])
    links = copy.deepcopy(lib["links"])                              # a peptide link without its omega
    links["TRANS"]["tors"] = []
    with pytest.raises(SystemExit):
        mm.check_library(mons, links, lib["mods"])
    mods = copy.deepcopy(lib["mods"])                                # a pucker missing one of its six torsions
    mods["rna3p"]["tors"] = mods["rna3p"]["tors"][1:]
    with pytest.raises(SystemExit):
        mm.check_library(mons, lib["links"], mods)


def test_free_n_terminal_proline_rides_two_hydrogens():
    """A Pro starting a chain (its chain-form entry has no N-H) rides an NH2+ at NH3_D, as modelh writes it; a Pro
    inside the chain carries none on N."""
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    key = list(zip(m.chain.astype(str), m.resseq.astype(str)))
    pro = list(dict.fromkeys(k for k, r in zip(key, m.resname.astype(str)) if r == "PRO"))
    first = key.index(pro[0])
    keep = np.array([c != pro[0][0] or i >= first for i, (c, _) in enumerate(key)])
    T = rs.build(mv.subset(m, keep))
    xh = rs.ride(rs.Tensors(T, CPU), torch.as_tensor(T.x0))
    rn = np.asarray(T.res_name)[T.atom_res]
    pro_n = np.flatnonzero((T.names == "N") & (rn == "PRO"))
    counts = [int((T.h_parent == p).sum()) for p in pro_n]
    assert counts[0] == 2 and all(c == 0 for c in counts[1:]) and len(counts) >= 2, counts
    h = np.flatnonzero(T.h_parent == pro_n[0])
    d = (xh[T.n + h] - xh[pro_n[0]]).norm(dim=1)
    assert torch.allclose(d, torch.full_like(d, rs.NH3_D), atol=1e-4) and T.polar_h[T.n + h].all()

    # a Pro inside the chain with CD missing (N bonded to the previous C and its CA): still no H on N
    def pro_n_h(model):
        Tm = rs.build(model)
        rnm = np.asarray(Tm.res_name)[Tm.atom_res]
        return sum(int((Tm.h_parent == p).sum()) for p in np.flatnonzero((Tm.names == "N") & (rnm == "PRO")))
    cut = np.array([not (k == pro[1] and str(nm).strip() == "CD") for k, nm in zip(key, m.name)])
    assert not cut.all() and pro_n_h(mv.subset(m, cut)) == pro_n_h(m)


def test_unknown_residues_take_alanine_restraints():
    """A poly-UNK trace (backbone + CB) is restrained as alanine, linked as a peptide; without that (no_library) every
    residue kept its input geometry."""
    m = mv.read_model(os.path.join(os.path.dirname(__file__), "data", "frag_bpti.pdb"))
    u = mv.subset(m, np.isin(m.name.astype(str), ["N", "CA", "C", "O", "CB"]))
    u.resname = np.full(len(u), "UNK", dtype=u.resname.dtype)
    T = rs.build(u)
    assert not T.self_restrained and T.links.get("TRANS", 0) > 0.9 * len(set(zip(u.chain.astype(str), u.resseq.astype(str))))
    assert len(rs.build(u, no_library=("UNK",)).self_restrained) > 0
    with_side = mv.subset(m, np.isin(m.resname.astype(str), ["ARG"]))
    with_side.resname = np.full(len(with_side), "UNK", dtype=with_side.resname.dtype)
    assert rs.build(with_side).self_restrained                 # atoms alanine lacks: its own geometry, as before
    # one CA missing: the normal peptide link cannot be built, the C-N contact keeps its 1.33 A bond
    key = list(zip(u.chain.astype(str), u.resseq.astype(str)))
    k5 = list(dict.fromkeys(key))[5]
    drop = np.array([kk == k5 and nm == "CA" for kk, nm in zip(key, u.name.astype(str))])
    v = mv.subset(u, ~drop)
    Tv = rs.build(v)
    c_prev = next(i for i, (kk, nm) in enumerate(zip(key, u.name.astype(str))) if kk == list(dict.fromkeys(key))[4] and nm == "C")
    n_here = next(i for i, (kk, nm) in enumerate(zip(key, u.name.astype(str))) if kk == k5 and nm == "N")
    idx = np.cumsum(~drop) - 1
    pair = (int(min(idx[c_prev], idx[n_here])), int(max(idx[c_prev], idx[n_here])))
    row = np.where((Tv.bonds == pair).all(1))[0]
    assert len(row) == 1 and abs(Tv.bond_v[row[0], 0] - 1.33) < 1e-6 and Tv.links.get("any C-N", 0) >= 1


def test_sigma_scale_of_legacy_jobs():
    """The library holds the measured spread; RefineModel jobs of settings version <= 6 refine at 1.5 x it (their
    restraints as built then: own entries, links and modifications x 1.5, the RNA nucleotides and geostd's entries not),
    version 7 at 1.0; the factor is undone after the job."""
    from celeris import modelrefine as mr
    old = mr.RefineModelSettings.migrate({"map_weight": 0.0}, 6)
    assert old["restraint_sigma_scale"] == 1.5 and old["target_angles_deg"] == 1.0
    new = mr.RefineModelSettings()
    assert new.restraint_sigma_scale == 1.0 and new.target_angles_deg == 0.8
    m = mv.read_model(os.path.join(DATA, "frag_bpti.pdb"))
    T1 = rs.build(m)
    with rs.using_sigma_scale(1.5):
        T15 = rs.build(m)
        assert rs.user_key().endswith("s1.5")                  # topology caches keep the two apart
    assert rs.SIGMA_SCALE == 1.0 and not rs.user_key().endswith("s1.5")
    assert np.array_equal(T1.bonds, T15.bonds) and np.allclose(T15.bond_v[:, 0], T1.bond_v[:, 0])
    r = T15.bond_v[:, 1] / T1.bond_v[:, 1]                 # 1.5 for library terms, 1 for the rest (the disulfides)
    assert np.all((np.abs(r - 1.5) < 0.01) | (np.abs(r - 1.0) < 1e-9)) and (np.abs(r - 1.5) < 0.01).mean() > 0.95
    lib = rs.library()
    a_rna = [row[-1] for row in lib["monomers"]["A"]["angles"]]
    with rs.using_sigma_scale(1.5):
        assert [row[-1] for row in rs.library()["monomers"]["A"]["angles"]] == a_rna        # RNA: 1.0 in both
