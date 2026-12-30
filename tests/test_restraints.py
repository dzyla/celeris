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
LIPIDS = "DMU LDA D10 DD9 C8E BNG HTG 6OU PGW HEM".split()      # detergents, lipids and the heme of membrane-protein entries
OWN = AMINO + NUCLEOTIDES + ["AMP", "ADP", "BCL"] + LIPIDS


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
    assert not {h for v in lib["monomers"]["HEM"]["h"].values() for h, _ in v} & {"H2A", "H2D"}      # propionates ionised
    assert not {h for v in lib["monomers"]["PGW"]["h"].values() for h, _ in v} & {"HO13"}           # the phosphate too
    assert not {h for v in lib["monomers"]["6OU"]["h"].values() for h, _ in v} & {"H37"}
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
    assert size < 4e6, f"library {size / 1e6:.2f} MB"          # (3.83 MB with the Top8000 grids at 16 bits)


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


def test_lipid_entries_follow_their_ccd_topology_and_measured_values():
    """The detergent / lipid / heme entries (make_monomer_restraints.LIPIDS_OWN): every bond and angle of the CCD's topology
    has a target and a positive sigma; the targets stay close to the CCD's ideal coordinates (bond rmsd < 0.06 A, angle
    rmsd < 8 deg: a 3 A entry's own spread and the CCD's idealisation), the hand of every chiral centre is the CCD's, each
    alkene of a lipid has its cis / trans torsion in a single well, and the record names the sets they were measured in
    (the entries LMN and DGA stay geostd's: their lists are not Celeris's own)."""
    lib = rs.library()["monomers"]
    src = json.load(open(os.path.join(PKG, "restraint_data", "SOURCES.json"), encoding="utf-8"))
    added = {c for blk in src["celeris_monomers"]["added"] for c in blk["monomers"]}
    assert added == set(LIPIDS) and "LMN" in src["monomers"] and "DGA" in src["monomers"]
    sets = src["celeris_monomers"]["sets"]
    assert all(sets[c.lower()]["entries"] >= 8 for c in LIPIDS)
    for c in LIPIDS:
        m = lib[c]
        n = len(m["atoms"])
        assert m["group"] == "ligand" and len(m["el"]) == n and m["bonds"] and m["angles"], c
        assert all(r[-1] > 0 for r in m["bonds"] + m["angles"]), c
        assert all(0 <= i < n for r in m["bonds"] for i in r[:2]), c
    pdb = lambda code: [r for r in lib[code]["tors"] if r[-1].startswith("db_")]            # noqa: E731
    assert [r[6] for r in pdb("PGW")] == [1]
    assert abs(abs(pdb("PGW")[0][4]) - 0.0) < 15 or abs(abs(pdb("PGW")[0][4]) - 180.0) < 15      # one well, cis or trans


def test_monomer_sets_option_adds_codes_and_leaves_the_rest():
    """make_monomer_restraints --sets: the fetch / measure / write steps read only the named sets' rows; the written library
    keeps every other entry, the links and the modifications; the codes it takes are the ones of those sets."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(PKG), "scripts"))
    import make_monomer_restraints as mm
    assert set(mm.LIPIDS_OWN) == set(LIPIDS) and set(mm.LIPIDS_OWN) <= set(mm.LIGANDS_OWN)
    assert all(c in mm.SET_OF and mm.SET_OF[c][0] in mm.SETS for c in mm.LIPIDS_OWN)
    assert not {"LMN", "DGA"} & set(mm.OWN)                          # geostd's eLBOW entries are kept
    rows = [("dmu", "1ABC", "-"), ("amp", "2DEF", "-")]
    mm.ONLY = {"dmu"}
    try:
        class A:
            fresh = False
            work = "w"
        old = mm.read_entries
        mm.read_entries = lambda path: rows
        assert mm.rows_of(A) == [("dmu", "1ABC", "-")]
    finally:
        mm.read_entries = old
        mm.ONLY = None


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
    assert new.restraint_sigma_scale == 1.0 and new.target_angles_deg == 0.7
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


def _rows_model(rows):
    return mv._model([((float(x), float(y), float(z)), el, 30.0, 1.0, nm, rn, ch, num, het, "")
                      for (nm, el, rn, ch, num, het, (x, y, z)) in rows])


def test_two_ligands_numbered_in_a_row_are_not_bonded():
    """Two copies of a molecule the library lacks, chain L 401 and 402 (lipids, detergents as Coot numbers them), whose
    closest pair is a C of one 2.9 A from an N of the other: they touch, they are not one chain - a 1.33 A C - N bond was
    made between them (the 'any C-N' rule for a self-restrained residue in a chain)."""
    rows = []
    for k, num in enumerate(("401", "402")):
        x0 = 5.87 * k
        rows += [("N1", "N", "ZQ9", "L", num, True, (x0, 0, 0)), ("C1", "C", "ZQ9", "L", num, True, (x0 + 1.47, 0, 0)),
                 ("C2", "C", "ZQ9", "L", num, True, (x0 + 2.97, 0, 0)), ("O1", "O", "ZQ9", "L", num, True, (x0 + 3.5, 1.2, 0))]
    m = _rows_model(rows)
    with rs.using_ccd(None):
        T = rs.build(m)
    assert "any C-N" not in T.links
    assert not any((i < 4) != (j < 4) for i, j in np.asarray(T.bonds))


def test_a_free_amino_acid_after_the_chains_end_is_not_linked():
    """A HETATM amino acid numbered after the chain's last residue, its N 3.5 A from that residue's C: a contact, not a
    peptide bond (the 4 A allowance for stretched links found it). The chain's own stretched links stay."""
    from celeris.modelzone import cat_models
    m = mv.read_model(os.path.join(os.path.dirname(__file__), "data", "frag_protein.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    from celeris import modelgeom as mg
    r = mg.residues(m)
    last = len(r["start"]) - 1
    iC = int(np.flatnonzero((m.name.astype(str) == "C") & (r["atom_res"] == last))[0])
    gly = _rows_model([("N", "N", "GLY", str(r["chain"][last]), str(int(r["num"][last]) + 1), True, (0, 0, 0)),
                       ("CA", "C", "GLY", str(r["chain"][last]), str(int(r["num"][last]) + 1), True, (1.46, 0, 0)),
                       ("C", "C", "GLY", str(r["chain"][last]), str(int(r["num"][last]) + 1), True, (2.0, 1.4, 0)),
                       ("O", "O", "GLY", str(r["chain"][last]), str(int(r["num"][last]) + 1), True, (3.2, 1.6, 0))])
    u = m.xyz[iC] - m.xyz.mean(0)
    u /= np.linalg.norm(u)
    gly.xyz = m.xyz[iC] + 3.5 * u + (gly.xyz - gly.xyz[0]) @ _frame(u).T
    T0, T = rs.build(m), rs.build(cat_models([m, gly]))
    assert len(T.omega) == len(T0.omega)
    k = len(m)
    assert not any((i < k) != (j < k) for i, j in np.asarray(T.bonds))
    sah = mv.subset(gly, np.arange(len(gly)))                 # SAH / SAM have backbone names too (a modified
    sah.resname = np.full(len(sah), "SAH")                    # residue's rule kept their link)
    far = _rows_model([(nm, el, "ALA", str(r["chain"][last]), str(int(r["num"][last]) + 100), False,
                        (x0 + 60.0, 60.0, 60.0)) for nm, el, x0 in (("N", "N", 0.0), ("CA", "C", 1.46), ("C", "C", 2.0))])
    for lig in (sah, gly):                                    # also with an ATOM residue far later in the chain
        for parts in ([m, lig], [m, lig, far]):
            with rs.using_ccd(None):
                T = rs.build(cat_models(parts))
            assert len(T.omega) == len(T0.omega)
            assert not any((i < k) != (j < k) for i, j in np.asarray(T.bonds))


def _frame(u):
    """A rotation taking x to u."""
    a = np.array([1.0, 0, 0])
    v = np.cross(a, u)
    c = float(a @ u)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + V + V @ V / (1 + c)


def _frag_heavy():
    from celeris import modelgeom as mg
    m = mv.read_model(os.path.join(os.path.dirname(__file__), "data", "frag_protein.pdb"))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    return m, mg.residues(m)


def test_a_modified_residue_written_as_hetatm_keeps_its_stretched_peptide_link():
    """ALA - MSE - ALA with MSE as HETATM (as the PDB writes modified residues) and its incoming C - N stretched to
    3.5 A (a model off its density): the peptide link and its omega stay - the step from an ATOM to a HETATM residue
    alone is no chain end."""
    m, r = _frag_heavy()
    k = len(r["start"]) // 2
    on = r["atom_res"] >= k
    iC = int(np.flatnonzero((m.name.astype(str) == "C") & (r["atom_res"] == k - 1))[0])
    iN = int(np.flatnonzero((m.name.astype(str) == "N") & (r["atom_res"] == k))[0])
    u = m.xyz[iN] - m.xyz[iC]
    u /= np.linalg.norm(u)
    m.xyz = np.where(on[:, None], m.xyz + (3.5 - np.linalg.norm(m.xyz[iN] - m.xyz[iC])) * u, m.xyz)
    mse = mv.subset(m, np.ones(len(m), bool))
    mse.resname = np.where(r["atom_res"] == k, "MSE", mse.resname.astype(str))   # (MET 83: its SD kept)
    mse.het = r["atom_res"] == k
    with rs.using_ccd(None):
        T_atom, T_het = rs.build(m), rs.build(mse)
    assert len(T_het.omega) == len(T_atom.omega)
    assert any({int(i), int(j)} == {iC, iN} for i, j in np.asarray(T_het.bonds))


def test_the_any_cn_rule_links_modified_residues_and_not_a_ligand_after_the_chain():
    """Two residues the library lacks with backbone names, numbered 10 and 12 (two modified residues in a row), their
    C - N 2.7 A apart: bonded (stretched, until refined). A molecule the library lacks numbered after a chain's last
    residue, a C of that residue 2.9 A from its N1: a contact, not a bond."""
    def aa(name, num, x0, chain="P"):
        return [("N", "N", name, chain, num, True, (x0, 0, 0)), ("CA", "C", name, chain, num, True, (x0 + 1.46, 0, 0)),
                ("C", "C", name, chain, num, True, (x0 + 2.0, 1.4, 0)), ("O", "O", name, chain, num, True, (x0 + 1.4, 2.4, 0)),
                ("CB", "C", name, chain, num, True, (x0 + 2.0, -1.0, -1.0))]
    two = aa("XQ1", "10", 0.0) + aa("XQ2", "12", 0.0)
    two = [(nm, el, rn, ch, num, het, (x + (4.7 if num == "12" else 0), y + (1.4 if num == "12" else 0), z))
           for nm, el, rn, ch, num, het, (x, y, z) in two]
    m = _rows_model(two)
    d = np.linalg.norm(m.xyz[2] - m.xyz[5])
    assert 2.6 < d < 2.8
    with rs.using_ccd(None):
        T = rs.build(m)
    assert T.links.get("any C-N") == 1 and any({int(i), int(j)} == {2, 5} for i, j in np.asarray(T.bonds))
    p, r = _frag_heavy()
    last = len(r["start"]) - 1
    iC = int(np.flatnonzero((p.name.astype(str) == "C") & (r["atom_res"] == last))[0])
    u = p.xyz[iC] - p.xyz.mean(0)
    u /= np.linalg.norm(u)
    ch, nxt = str(r["chain"][last]), str(int(r["num"][last]) + 1)
    lig = _rows_model([("N1", "N", "ZQ9", ch, nxt, True, (0, 0, 0)), ("C1", "C", "ZQ9", ch, nxt, True, (1.47, 0, 0)),
                       ("C2", "C", "ZQ9", ch, nxt, True, (2.97, 0, 0)), ("O1", "O", "ZQ9", ch, nxt, True, (3.5, 1.2, 0))])
    lig.xyz = p.xyz[iC] + 2.9 * u + lig.xyz @ _frame(u).T
    far = _rows_model([(nm, el, "GLY", ch, "501", True, (x0 + 60.0, 60.0, 60.0))       # (a residue later in the chain,
                       for nm, el, x0 in (("N", "N", 0.0), ("CA", "C", 1.46), ("C", "C", 2.0), ("O", "O", 3.2))])  # far)
    from celeris.modelzone import cat_models
    both = cat_models([p, lig, far])
    assert np.min(np.linalg.norm(both.xyz[len(p):len(p) + 4][None] - both.xyz[: len(p)][:, None], axis=2)) > 2.5
    with rs.using_ccd(None):
        T = rs.build(both)
    k = len(p)
    assert "any C-N" not in T.links
    assert not any((i < k) != (j < k) for i, j in np.asarray(T.bonds))


def test_a_residue_between_amino_acids_numbered_with_an_insertion_code_keeps_both_links():
    """ALA 10A - a residue the library lacks numbered 10 (N1 / C3 ends) - ALA 11 (insertion codes as deposited, 184A
    before 184): its incoming C - N at 1.33 A and its outgoing one stretched to 2.6 A are both bonded - 10A and 10 are
    one number apart for resnum_int (0), which the two-sided check refused."""
    rows = [("N", "N", "ALA", "A", "10A", False, (0, 0, 0)), ("CA", "C", "ALA", "A", "10A", False, (1.46, 0, 0)),
            ("C", "C", "ALA", "A", "10A", False, (2.0, 1.4, 0)), ("O", "O", "ALA", "A", "10A", False, (1.4, 2.4, 0)),
            ("CB", "C", "ALA", "A", "10A", False, (2.0, -1.0, -1.0)),
            ("N1", "N", "XQ3", "A", "10", True, (3.33, 1.4, 0)), ("CA", "C", "XQ3", "A", "10", True, (4.79, 1.4, 0)),
            ("C3", "C", "XQ3", "A", "10", True, (5.33, 2.8, 0)), ("O", "O", "XQ3", "A", "10", True, (5.0, 4.0, 0)),
            ("N", "N", "ALA", "A", "11", False, (7.93, 2.8, 0)), ("CA", "C", "ALA", "A", "11", False, (9.39, 2.8, 0)),
            ("C", "C", "ALA", "A", "11", False, (9.93, 4.2, 0)), ("O", "O", "ALA", "A", "11", False, (9.33, 5.2, 0)),
            ("CB", "C", "ALA", "A", "11", False, (9.93, 1.8, -1.0))]
    m = _rows_model(rows)
    with rs.using_ccd(None):
        T = rs.build(m)
    b = {tuple(sorted((int(i), int(j)))) for i, j in np.asarray(T.bonds)}
    assert (2, 5) in b and (7, 9) in b and T.links.get("any C-N") == 2


def _aa(name, ch, num, het, x0, y0, names=("N", "CA", "C", "O", "CB")):
    at = dict(N=(0, 0, 0), CA=(1.46, 0, 0), C=(2.0, 1.4, 0), O=(1.4, 2.4, 0), CB=(2.0, -1.0, -1.0),
              N1=(0, 0, 0), C3=(2.0, 1.4, 0))
    return [(nm, nm[0], name, ch, str(num), het, tuple(np.add(at[nm], (x0, y0, 0)))) for nm in names]


def test_a_free_hetatm_amino_acid_before_an_ion_is_not_linked():
    """ALA 1 - a HETATM GLY 2 whose N is 3.5 A from ALA's C - an ammonium ion NH4 3 whose N is 3.5 A from GLY's C: the
    GLY touches the chain, it does not go on (an ion is no residue to link to), so no stretched peptide link is made; nor
    when a lysine's NZ, not its N, is the next residue's nitrogen near the GLY's C."""
    m = _rows_model(_aa("ALA", "A", 1, False, 0, 0) + _aa("GLY", "A", 2, True, 5.5, 1.4, ("N", "CA", "C", "O"))
                    + [("N", "N", "NH4", "A", "3", True, (11.0, 2.8, 0))])
    with rs.using_ccd(None):
        T = rs.build(m)
    assert len(T.omega) == 0
    assert not any((i < 5) != (j < 5) for i, j in np.asarray(T.bonds))
    lys = [("N", "N", "LYS", "A", "3", False, (20.0, 2.8, 0)), ("CA", "C", "LYS", "A", "3", False, (21.46, 2.8, 0)),
           ("C", "C", "LYS", "A", "3", False, (22.0, 4.2, 0)), ("O", "O", "LYS", "A", "3", False, (21.4, 5.2, 0)),
           ("NZ", "N", "LYS", "A", "3", False, (11.0, 2.8, 0))]       # a lysine whose NZ, not its N, is near the GLY
    m = _rows_model(_aa("ALA", "A", 1, False, 0, 0) + _aa("GLY", "A", 2, True, 5.5, 1.4, ("N", "CA", "C", "O")) + lys)
    with rs.using_ccd(None):
        T = rs.build(m)
    assert len(T.omega) == 0
    assert not any((i < 5) != (j < 5) for i, j in np.asarray(T.bonds))


def test_an_mse_before_a_modified_residue_keeps_its_stretched_link():
    """ALA 1 -3.5 A- MSE 2 -1.33 A- XQ3 3 (N1 / C3 ends, a residue the library lacks) -1.33 A- ALA 4, MSE and XQ3 as
    HETATM: the MSE goes on (to XQ3's N1), so its stretched incoming link is kept, as are the two C - N bonds after it."""
    m = _rows_model(_aa("ALA", "A", 1, False, 0, 0) + _aa("MSE", "A", 2, True, 5.5, 1.4)
                    + _aa("XQ3", "A", 3, True, 8.83, 2.8, ("N1", "CA", "C3", "O")) + _aa("ALA", "A", 4, False, 12.16, 4.2))
    with rs.using_ccd(None):
        T = rs.build(m)
    b = {tuple(sorted((int(i), int(j)))) for i, j in np.asarray(T.bonds)}
    assert (2, 5) in b and (7, 10) in b and (12, 14) in b



def test_a_stretched_peptide_link_to_an_insertion_coded_neighbour_is_made():
    """A residue and its insertion-coded neighbour (64 -> 64A, antibody numbering) are consecutive: their C - N stretched
    to 3.0 A (a model off its density) was linked when numbered 64 / 65 and not when numbered 64 / 64A (one peptide
    link and its omega fewer)."""
    m, r = _frag_heavy()
    k = len(r["start"]) // 2
    on = r["atom_res"] >= k
    iC = int(np.flatnonzero((m.name.astype(str) == "C") & (r["atom_res"] == k - 1))[0])
    iN = int(np.flatnonzero((m.name.astype(str) == "N") & (r["atom_res"] == k))[0])
    u = m.xyz[iN] - m.xyz[iC]
    u /= np.linalg.norm(u)
    m.xyz = np.where(on[:, None], m.xyz + (3.0 - np.linalg.norm(m.xyz[iN] - m.xyz[iC])) * u, m.xyz)
    ins = mv.subset(m, np.ones(len(m), bool))
    num = np.asarray(ins.resseq).astype(str).astype(object)
    prev = str(num[r["atom_res"] == k - 1][0])
    for j in range(k, len(r["start"])):        # the residues after k - 1 renumbered k - 1 + A, B, ... (insertion codes)
        num[r["atom_res"] == j] = prev + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[j - k]
    ins.resseq = num.astype(np.asarray(m.resseq).dtype if np.asarray(m.resseq).dtype.kind != "U" else "U8")
    T_num, T_ins = rs.build(m), rs.build(ins)
    assert any({int(i), int(j)} == {iC, iN} for i, j in np.asarray(T_num.bonds))
    assert len(T_ins.omega) == len(T_num.omega)
    assert any({int(i), int(j)} == {iC, iN} for i, j in np.asarray(T_ins.bonds))


def test_no_hydrogen_rides_on_an_oxygen_or_sulfur_with_two_heavy_neighbours():
    """A phosphodiester O3', a glycosidic O and a disulfide SG carry no hydrogen (Reduce places none: 1BNA 22 linked
    O3', 1IGT 34 SG of 17 disulfides and 12 glycosidic O had one each from the library's free form)."""
    for name in ("dna_duplex", "glycan_complex", "bpti"):
        T = rs.build(frag(name))
        nb = np.bincount(np.asarray(T.bonds).ravel(), minlength=T.n)
        bad = [(str(T.model.resname[p]), str(T.names[p])) for p in T.h_parent if T.el[p] in ("O", "S", "SE") and nb[p] >= 2]
        assert not bad, (name, bad[:5])
        assert T.n_h > 0.4 * T.n
    T = rs.build(frag("bpti"))
    assert len(T.ss) >= 1 and not any(str(T.names[p]) == "SG" for p in T.h_parent)


def test_a_nucleotide_without_a_library_entry_keeps_the_phosphodiester_link():
    """A modified nucleotide the library lacks (here: G treated as unknown) is joined to its neighbours by the
    phosphodiester link, as Phenix joins 1EHZ's YYG 37 (O3' - P 1.607 A); the covalent radii's sum made it 1.73 A."""
    m = frag("rna")
    T0 = rs.build(m)
    T = rs.build(m, no_library=("G",))
    assert "G" in T.self_restrained and "covalent" not in T.links
    assert T.links.get("rna3p", 0) + T.links.get("rna2p", 0) + T.links.get("p", 0) == 7
    nm = [str(a) for a in T.names]
    link = [(float(v[0]), float(v[1])) for (a, b), v in zip(T.bonds, T.bond_v)
            if {nm[a], nm[b]} == {"O3'", "P"} and T.atom_res[a] != T.atom_res[b]]
    assert len(link) == 7 and all(abs(d - 1.60) < 0.015 for d, _s in link), link
    assert len(T.angles) >= len(T0.angles) - 60           # (the link's angles are there: C3' - O3' - P, O3' - P - O)
    key = lambda T: {(nm[a], nm[b], nm[c]) for a, b, c in T.angles if T.atom_res[a] != T.atom_res[c]}   # noqa: E731
    assert key(T) == key(T0)


def test_covalent_link_lengths_of_polar_and_acyl_bonds():
    el = np.array(["O", "P", "C", "O", "O", "S", "C", "N"])
    x = np.zeros((8, 3))
    x[3] = (1.22, 0, 0)                                    # C2 = O3: a carbonyl
    x[2] = (0, 0, 0)
    bonds = {(2, 3): (1.22, 0.02)}
    assert rs._covalent_length(el, 0, 1, x, bonds, 1.73) == 1.60       # a phosphate ester (Ser OG - P), not 1.73
    assert rs._covalent_length(el, 4, 5, x, bonds, 1.71) == 1.58       # a sulfonyl on Ser OG
    assert rs._covalent_length(el, 2, 4, x, bonds, 1.42) == 1.34       # an acyl-enzyme's ester
    assert rs._covalent_length(el, 7, 2, x, bonds, 1.47) == 1.33       # an isopeptide
    assert rs._covalent_length(el, 6, 4, x, bonds, 1.42) == 1.42       # an ether: the radii's sum


def test_the_contact_term_does_not_repel_a_metal_from_the_atoms_that_coordinate_it():
    """Zn - S(Cys) 2.31 A and Zn - N(His) 2.03 A (Harding 2006; Phenix's zinc links 2.306 / 2.040) are inside the
    radii's sum less the contact margin (2.40 / 2.15 A): the contact term pushed every zinc site open. A metal's contact
    distance to N / O / S is the coordination distance plus the margin, so the repulsion starts at the coordination
    distance; a metal RADII lacks takes its ion radius, not 1.6 A."""
    from celeris import modelrefine as mr
    T = rs.build(frag("zn_site"))
    tt = rs.Tensors(T, CPU)
    zn = int(np.flatnonzero(T.el == "ZN")[0])
    nm = np.array([str(a) for a in T.names])
    x = torch.as_tensor(T.x0)
    for atom, ideal in (("SG", 2.31), ("NE2", 2.03), ("ND1", 2.03), ("O", 1.99)):
        ks = np.flatnonzero(nm == atom)
        if not len(ks):
            continue
        p = torch.as_tensor(np.stack([np.minimum(ks, zn), np.maximum(ks, zn)], 1))
        r0 = rs.pair_r0(tt, p)
        assert float(r0.max()) - mr.NB_MARGIN <= ideal + 1e-6, (atom, float(r0.max()))     # repelled from no farther out
        assert float(r0.min()) - mr.NB_MARGIN >= ideal - 1e-6, (atom, float(r0.min()))     # nor from closer in: the ion
        # does not sit on the repulsion onset inside its coordination distance (2.13 / 1.87 A on row 67's zinc sites)
    lig = [k for k in np.flatnonzero(np.isin(nm, ("SG", "NE2", "ND1"))) if 1.9 < float((x[k] - x[zn]).norm()) < 2.6]
    assert len(lig) >= 3
    E = mr.Energy(T, CPU)
    y = x.clone()
    for k in lig:                                          # the site at its ideal distances: no contact energy between them
        u = (y[k] - y[zn]) / (y[k] - y[zn]).norm()
        y[k] = y[zn] + u * (2.31 if nm[k] == "SG" else 2.03)
    xh = rs.ride(tt, y)
    p = torch.as_tensor([[min(k, zn), max(k, zn)] for k in lig])
    d = (xh[p[:, 0]] - xh[p[:, 1]]).norm(dim=1)
    assert float(torch.relu(E._r0(p)[1] - d).max()) < 1e-4                 # (the onset is the ideal distance: float32 rounding)
    c = rs.pair_r0(tt, torch.as_tensor([[0, 1]]))          # two protein atoms: untouched
    assert abs(float(c) - float(tt.radius[0] + tt.radius[1])) < 0.31
    met = rs.metal_elements()
    assert met["ZN"] == rs.RADII["ZN"] and met["CD"] < 1.2 and "SI" not in met and "C" not in met
    row, col, tab = rs.metal_contacts(np.array(["CD", "O", "C", "SE"]), 5)
    assert row.tolist() == [sorted(met).index("CD"), -1, -1, -1, -1] and col.tolist() == [-1, 1, -1, 2, -1]
    assert abs(tab[row[0], 1] - (met["CD"] + 1.40 - rs.METAL_COORD_ALLOW + rs.METAL_ONSET_MARGIN)) < 1e-6
    assert rs.METAL_ONSET_MARGIN == mr.NB_MARGIN


def test_purine_rings_of_2mg_amp_adp_are_their_parents():
    """2MG's ring is G's, AMP's and ADP's are A's (their own measured entries held C4 - C5 at 1.469 / 1.456 / 1.435 A
    and C5 - C4 - N3 at 119.1 / 120.7 / 122.3 deg; Parkinson et al. 1996: 1.379 / 1.383 A, 128.6 / 126.8 deg; Phenix's
    2MG in 1EHZ: 1.382 A, 128.75 deg)."""
    lib = rs.library()["monomers"]

    def terms(m):
        a = m["atoms"]
        return ({frozenset((a[i], a[j])): d for i, j, d, _s in m["bonds"]},
                {(min(a[i], a[k]), a[j], max(a[i], a[k])): v for i, j, k, v, _s in m["angles"]})
    for code, parent, c45, a543 in (("2MG", "G", 1.379, 128.6), ("AMP", "A", 1.383, 126.8), ("ADP", "A", 1.383, 126.8)):
        b, g = terms(lib[code])
        pb, pg = terms(lib[parent])
        assert abs(b[frozenset(("C4", "C5"))] - c45) < 0.01 and abs(g[("C5", "C4", "N3")] - a543) < 1.0, code
        ring = [k for k in b if k <= rs.PURINE_BASE and k in pb]
        assert len(ring) >= 12 and max(abs(b[k] - pb[k]) for k in ring) < 1e-6
        ang = [k for k in g if set(k) <= rs.PURINE_BASE and k in pg]
        assert len(ang) >= 15 and max(abs(g[k] - pg[k]) for k in ang) < 1e-6
        assert any(not k <= rs.PURINE_BASE for k in b)                 # the ribose and phosphates keep their own values
    b, _g = terms(lib["2MG"])
    assert frozenset(("CM2", "N2")) in b


def test_validate_counts_cbeta_outliers_as_the_reports_do():
    """validate()'s cbeta_outliers (RefineModel's summary, the editor's job table) is the count of
    modelgeom.cbeta_deviations (ModelValidate's), not of the restraint's simpler target."""
    from celeris import modelgeom as mg
    T = rs.build(frag("protein"))
    tt = rs.Tensors(T, CPU)
    x = torch.as_tensor(T.x0).clone()
    cb = np.asarray(T.cbeta)
    for row in cb[:6]:                                   # six C-betas moved off by 0.2 - 0.45 A
        x[row[3]] += torch.tensor([0.2, 0.15, 0.0]) * (1 + 0.25 * float(row[3] % 5))
    want = int((mg.cbeta_deviations(T, x.numpy())[1] >= 0.25).sum())
    assert 0 < want < len(cb)
    assert rs.validate(tt, x)["cbeta_outliers"] == want == rs.cbeta_outliers(tt, x)
    assert rs.cbeta_outliers(mg.validation_tensors(tt, x.numpy()), x) == want
    simple = int(rs.cbeta_deviation(tt, x).ge(0.25).sum())
    tt.T = None                                          # tensors without their topology: the restraint's own target
    assert rs.cbeta_outliers(tt, x) == simple


def test_top8000_grids_keep_the_contours_of_the_source_tables():
    """The stored percentile grids are within 0.03 % of reference_data's values (8 bits were within 3.3 %, which put
    28 - 42 cells of a class on the other side of its outlier contour). Residues phenix.ramalyze (2.1) evaluates next
    to a contour: 1IGT D 135 Gly and D 451 general outliers (8 bits: 0.1013 %, 0.0501 %: allowed), 6CVM D 198 and
    D 280 allowed (8 bits: 2.018 %, 2.034 %: favoured)."""
    from celeris import modelgeom as mg
    g = rs.grids()
    lo, hi, v = g["rama_general"]
    assert v.shape == (180, 180)
    # rama8000-general-noGPIVpreP.data, phi psi value: -179 -179 0.005560270487425575; -179 -177 0.0045712337244581255
    assert abs(v[0, 0] / 0.005560270487425575 - 1) < 3e-4 and abs(v[0, 1] / 0.0045712337244581255 - 1) < 3e-4
    val = lambda c, ph, ps: float(mg.rama_values(np.array([c]), np.array([ph]), np.array([ps]))[0])   # noqa: E731
    assert val("gly", -178.50, -95.69) < 0.001 and val("general", 72.54, 117.10) < 0.0005
    assert 0.0005 < val("general", -128.21, 51.18) < rs.RAMA_FAVOURED and val("general", -155.27, -165.39) < rs.RAMA_FAVOURED
    with np.load(os.path.join(PKG, "restraint_data", "top8000.npz")) as d:
        assert all(d[k].dtype == np.uint16 for k in d.files if k.startswith("rama_"))


def test_a_user_bond_takes_the_length_of_its_chemistry():
    """Model.links without a target (the editor's Bond read back from an mmCIF): an isopeptide N - C(=O) at 1.33 A and
    a P - O at 1.60 A, not the covalent radii's sums (1.47, 1.73); a C - C stays the sum."""
    from celeris import modelval as mv
    m = frag("bpti")
    nm, rn, el = np.asarray(m.name).astype(str), np.asarray(m.resname).astype(str), np.asarray(m.element).astype(str)
    nz = int(np.flatnonzero((nm == "NZ") & (rn == "LYS"))[0])
    cg = int(np.flatnonzero(((nm == "CG") & (rn == "ASP")) | ((nm == "CD") & (rn == "GLU")))[0])
    cb = int(np.flatnonzero((nm == "CB") & (rn == "ALA"))[0])
    m.links = [[mv.link_key(m, nz), mv.link_key(m, cg), "covale", None], [mv.link_key(m, cb), mv.link_key(m, cg), "covale", None]]
    T = rs.build(m)
    v = {(int(a), int(b)): float(t[0]) for (a, b), t in zip(T.bonds, T.bond_v)}
    assert v[(min(nz, cg), max(nz, cg))] == 1.33 and abs(v[(min(cb, cg), max(cb, cg))] - 1.52) < 0.03
    x = np.zeros((2, 3))
    assert rs.link_length(np.array(["O", "P"]), 0, 1, x, {}) == 1.60 and rs.link_length(np.array(["C", "C"]), 0, 1, x, {}) == 2 * rs.COV["C"]


def test_heavy_hbond_allowance_only_for_donor_acceptor_pairs():
    """pair_r0's -0.3 A heavy-atom allowance: a backbone N and an O, a hydroxyl and an O, a Lys NZ and a carboxylate O
    keep it; a carbonyl O and a carboxylate O, two carbonyl O, a Lys NZ and a backbone N (no acceptor) do not."""
    T = rs.build(frag("bpti"))
    tt = rs.Tensors(T, CPU)
    names = np.char.strip(np.asarray(T.names).astype(str))
    rn = np.asarray(T.res_name).astype(str)[np.asarray(T.atom_res)]

    def atom(res, name, k=0):
        return int(np.flatnonzero((rn == res) & (names == name))[k])
    o1, o2 = atom("ALA", "O"), atom("GLY", "O")
    n_bb = atom("ALA", "N")
    od1, nz, og = atom("ASP", "OD1"), atom("LYS", "NZ"), atom("THR", "OG1")

    def red(a, b):                                     # the allowance taken off the radii sum
        p = torch.tensor([[a, b]])
        return round(float(tt.radius[a] + tt.radius[b] - rs.pair_r0(tt, p)[0]), 3)
    assert red(n_bb, o2) == 0.3 and red(og, o1) == 0.3 and red(nz, od1) == 0.3
    assert red(o1, od1) == 0.0 and red(o1, o2) == 0.0 and red(nz, n_bb) == 0.0


def test_hbond_roles_of_a_tertiary_amine_and_an_n_terminal_proline():
    """A tertiary sp3 amine (dimethyl-lysine NZ: three heavy neighbours, no H in the library's neutral form, protonated
    in a salt bridge) keeps the heavy-atom allowance to a carboxylate O; a planar N with three neighbours (internal Pro
    N) has no role; a free N-terminal Pro N (NH2+) is a donor."""
    from dataclasses import replace
    m = frag("bpti")
    nm, rn, rq = (np.char.strip(np.asarray(v).astype(str)) for v in (m.name, m.resname, m.resseq))
    first = rq[0]
    keep = rq != first                                             # drop Arg 1: Pro 2 becomes the N-terminus
    lys = rq == rq[np.flatnonzero((rn == "LYS") & keep)[0]]
    ce, nz = (m.xyz[np.flatnonzero(lys & (nm == a))[0]] for a in ("CE", "NZ"))
    u = (nz - ce) / np.linalg.norm(nz - ce)
    p = np.cross(u, [1.0, 0, 0]); p /= np.linalg.norm(p)
    q = np.cross(u, p)
    ch = [nz + 1.47 * (np.cos(np.radians(70.5)) * u + np.sin(np.radians(70.5)) * (np.cos(t) * p + np.sin(t) * q))
          for t in np.radians([120.0, 240.0])]
    k = np.flatnonzero(lys)[-1]
    add = lambda v, extra: np.concatenate([np.asarray(v)[:k + 1], np.asarray(extra), np.asarray(v)[k + 1:]])   # noqa: E731
    m2 = mv.Model(xyz=add(m.xyz, ch), element=add(m.element, ["C", "C"]), b=add(m.b, [30.0, 30.0]).astype(np.float32),
                  occ=add(m.occ, [1.0, 1.0]).astype(np.float32), name=add(m.name, ["CH1", "CH2"]),
                  resname=np.where(add(lys, [True, True]), "MLY", add(m.resname, ["LYS", "LYS"])),
                  chain=add(m.chain, [m.chain[k]] * 2), resseq=add(m.resseq, [m.resseq[k]] * 2), het=add(m.het, [False, False]))
    m2 = mv.subset(m2, add(keep, [True, True]))
    T = rs.build(m2)
    tt = rs.Tensors(T, CPU)
    names = np.char.strip(np.asarray(T.names).astype(str))
    trn = np.asarray(T.res_name).astype(str)[np.asarray(T.atom_res)]

    def atom(res, name, k=0):
        return int(np.flatnonzero((trn == res) & (names == name))[k])

    def red(a, b):
        p = torch.tensor([[a, b]])
        return round(float(tt.radius[a] + tt.radius[b] - rs.pair_r0(tt, p)[0]), 3)
    nz, od1, o = atom("MLY", "NZ"), atom("ASP", "OD1"), atom("ALA", "O")
    assert "MLY" not in T.self_restrained and T.hb_role[nz] == 3
    assert red(nz, od1) == 0.3
    pro_n0, pro_n = atom("PRO", "N", 0), atom("PRO", "N", 1)
    assert T.hb_role[pro_n0] == 1 and red(pro_n0, o) == 0.3
    assert T.hb_role[pro_n] == 0 and red(pro_n, o) == 0.0
