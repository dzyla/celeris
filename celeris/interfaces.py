# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Interfaces of an atomic model: PISA's analysis (Krissinel & Henrick 2007: buried surface, solvation energy, P-value, CSS, hydrogen bonds,
salt bridges, disulfides) and COCOMAPS 2.0 interaction classes (Chawla et al. 2025), with no map. A port of fastPISA
(D. Zyla, https://github.com/dzyla/fastPISA) onto modelval's model reader, made by the copyright holder of both and
distributed in Celeris under the Celeris licence (celeris/licenses/NOTICE). Upstream fastPISA's own terms
(GPL-3.0-or-later) apply to upstream fastPISA, not to this port.

    from celeris import modelval as mv, interfaces as ifc
    r = ifc.analyze(mv.read_model("complex.cif"))          # every molecule pair that buries surface
    for f in r["interfaces"]: print(f["label"], f["area"], f["dg"], f["n_hbonds"], f["n_salt_bridges"])

Definitions (fastPISA's, which reproduce PISA - Krissinel & Henrick 2007 - numerically; its README has the benchmark):
- Molecules: each polymer chain (standard amino acids / nucleotides, and other residues linked to them by a peptide or
  phosphodiester bond: fastPISA reads SEQRES for these, modelval's reader has none) and, by default, every hetero
  residue (ligand, ion, sugar) as a molecule of its own ("[NAG]A:401"); ligands "merge": a chain's hetero groups belong
  to the chain; "none": left out. groups ([['H', 'L'], ['A', 'B', 'C']]): chains joined into one molecule each
  ('H+L'), so an antibody's chains meet an antigen as one side. Waters and hydrogens are left out of surfaces and contacts. Alternate conformers: the
  one with the highest total occupancy per residue.
- Surface: Shrake-Rupley with 480 Fibonacci points per atom (fastPISA's reference engine), probe 1.4 A, NACCESS /
  Chothia radii (sp2 carbon 1.76, sp3 carbon 1.87, N 1.65, O 1.40, S 1.85 A; ion radii as PISA's). Buried area of an
  atom in a pair = its ASA in its isolated molecule - its ASA with the partner present. Interface area = half the summed
  buried area of both sides. Computed here in one pass: every surface point is tested against each neighbouring
  molecule's atoms separately, so the isolated, paired and complete-model areas come from the same points (identical
  to fastPISA's separate calls).
- Solvation energy dG = sum sigma(atom) x buried area; sigma per atom type fitted by fastPISA to PISA's per-residue
  energies (SIGMA class + DELTA per residue atom). Apolar part = carbon and sulfur atoms (the hydrophobic effect; PISA
  lists no hydrophobic contacts). P-value: the chance that a random surface patch of the two molecules burying the same
  areas is at least as hydrophobic (normal approximation, z deflated by 0.46). CSS: fastPISA's logistic surrogate of
  PISA's complexation significance score, from dG and the area. Stabilisation energy = dG - 0.444 per H-bond - 0.150
  per salt bridge - 4.0 per disulfide (PISA's own constants).
- Hydrogen bond: donor / acceptor heavy atoms <= 3.89 A, every covalent antecedent of either end at >= 90 deg, neither
  coordinating a metal; donors and acceptors capped (implicit hydrogens / lone pairs, closest first); explicit
  hydrogens, when the model has them, must point at the acceptor (H...A <= 2.5 A). Salt bridge: Arg NE/NH1/NH2, Lys NZ,
  His ND1/NE2 vs Asp OD1/OD2, Glu OE1/OE2 <= 4.0 A (also counted as an H-bond when it is one, as PISA does).
  Disulfide: Cys SG-SG < 3.0 A.
- Interaction classes (COCOMAPS 2.0, Chawla et al. 2025): every atom pair within 5 A across an interface gets one of
  hydrogen_bond (the PISA H-bonds above), weak_hbond, salt_bridge (COCOMAPS's: Lys NZ / Arg NH* vs carboxylate or
  phosphate O <= 4.5 A), disulfide, halogen_bond, metal_mediated, pi_pi, cation_pi, ch_pi (ring geometry), clash,
  polar_vdw, apolar_vdw (the hydrophobic contacts), proximal; each residue pair a dominant class.
Agreement with fastPISA 0.5.0 (its python surface engine), scripts/interfaces_vs_fastpisa.py: PDB 1brs, 1vfb, 1aay, 1ktz,
1a3n, 4ins and an eight-chain 6KFH model - every interface (43), area within 0.13 % (median 6e-6), dG within 0.005
kcal/mol, the same H-bond and salt-bridge atom pairs (252 / 86), the same dominant class for every contact-map residue
pair (1,523). The interface residues are the same sets.
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erf

# ---------------------------------------------------------------------------------------------- residue sets
AMINO_ACIDS = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL", "MSE", "SEC", "PYL",
    "CCS", "CSO", "CSD", "CME", "OCS", "KCX", "LLP", "MLY", "M3L", "PTR", "SEP", "TPO", "HYP", "PCA", "CGU", "CSX",
    "SMC", "NEP", "MLZ", "FME", "CRO", "CR2", "CR8", "NH2"})
NUCLEIC_ACIDS = frozenset({
    "A", "G", "C", "T", "U", "DA", "DG", "DC", "DT", "DU", "RA", "RG", "RC", "RT", "RU",
    "5MC", "PSU", "7MG", "2MG", "1MA", "H2U", "OMC", "5MU", "M2G", "5HC", "YG", "6MA", "OMG", "4SU"})
WATERS = frozenset({"HOH", "WAT", "OH2", "DOD", "TP3", "TIP", "SOL"})

# ---------------------------------------------------------------------------------------------- surface radii
SURFACE_RADII = {"C": 1.87, "N": 1.65, "O": 1.40, "S": 1.85, "P": 1.90, "SE": 1.90,
                 "MG": 1.39, "ZN": 1.39, "CA": 1.20, "NA": 1.75, "K": 2.75, "CL": 1.75, "BR": 1.85, "I": 1.98,
                 "MN": 1.73, "FE": 1.90, "CO": 1.90, "NI": 1.63, "CU": 1.75, "CD": 1.58, "HG": 1.90, "GD": 2.75}
SP2_C = 1.76
_SP2_SIDECHAIN = frozenset({
    ("ASP", "CG"), ("GLU", "CD"), ("ASN", "CG"), ("GLN", "CD"), ("ARG", "CZ"),
    *(("PHE", a) for a in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")),
    *(("TYR", a) for a in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")),
    *(("TRP", a) for a in ("CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2")),
    ("HIS", "CG"), ("HIS", "CD2"), ("HIS", "CE1")})
_NUC_RADII = frozenset({"A", "G", "C", "U", "DA", "DG", "DC", "DT", "DU", "RA", "RG", "RC", "RT", "RU"})
# contact (COCOMAPS) radii: another convention than the surface's
VDW_RADII = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "F": 1.47, "CL": 1.75, "BR": 1.85,
             "I": 1.98, "FE": 1.80, "ZN": 1.80, "MG": 1.70, "CA": 1.70, "CU": 1.80, "NA": 1.80, "PB": 1.80,
             "CO": 1.80, "NI": 1.80, "MO": 1.80, "W": 1.80}


def vdw_radius(el: str) -> float:
    el = el.upper().strip()
    if el in VDW_RADII:
        return VDW_RADII[el]
    for k, v in VDW_RADII.items():                 # fastPISA's fallback: the first table entry of the same first letter
        if el and el[0] == k[0]:
            return v
    return 1.70


def surface_radius(el: str, name: str, res: str) -> float:
    if el == "C":
        if name == "C" or (res, name) in _SP2_SIDECHAIN or (res in _NUC_RADII and not name.endswith("'")):
            return SP2_C
        return SURFACE_RADII["C"]
    r = SURFACE_RADII.get(el)
    return r if r is not None else vdw_radius(el)


# ---------------------------------------------------------------------------------------------- solvation parameters
# sigma per class (kcal mol^-1 A^-2) + per-type deviations: fastPISA's energy/asp_table.py (calibration 2026-09-01)
METAL_ELEMENTS = frozenset({"FE", "MG", "CA", "CU", "MN", "NI", "CO", "MO", "W", "CD", "HG", "NA", "K", "LI", "SR",
                            "BA", "RB", "CS"})
PHOSPHATE_OXYGENS = frozenset({"OP1", "OP2", "OP3", "O1P", "O2P", "O3P", "O1A", "O2A", "O3A", "O1B", "O2B", "O3B",
                               "O1G", "O2G", "O3G"})
ION_RESIDUES = frozenset({"SO4", "PO4", "PO3", "VO4", "WO4", "NO3", "CO3", "ACT", "FMT", "OXL", "CIT"})
HALOGENS = frozenset({"F", "CL", "BR", "I"})
FINE_TYPED = frozenset({"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
                        "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE", "A", "G", "C", "U", "DA", "DG", "DC",
                        "DT", "DU"})
_NUC = frozenset({"A", "G", "C", "U", "DA", "DG", "DC", "DT", "DU"})
_AROMATIC_C = frozenset({("PHE", a) for a in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")}
                        | {("TYR", a) for a in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")}
                        | {("TRP", a) for a in ("CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2")}
                        | {("HIS", "CG"), ("HIS", "CD2"), ("HIS", "CE1")})
SIGMA = {"C_CA": -0.01507, "C_bb": -0.01389, "C_ali": -0.01597, "C_aro": -0.01685, "C_sp2_polar": -0.01852,
         "N_bb": 0.01148, "N_amide": 0.01107, "N_arg": 0.02281, "N_lys": 0.03060, "N_his": 0.02218, "N_trp": 0.01012,
         "O_bb": 0.01033, "O_amide": 0.01633, "O_carbox": 0.01399, "O_hyd": 0.01094, "S_met": -0.03919,
         "S_cys": -0.03928, "NA_C_sugar": 0.03201, "NA_C_base": 0.03358, "NA_N_base": 0.01071, "NA_O_base": -0.05815,
         "NA_O_sugar": -0.04136, "NA_OP": -0.05212, "NA_P": 0.0, "C": -0.00135, "N": 0.02071, "N+": 0.02033,
         "O": 0.00315, "O-": 0.00890, "OP": -0.03866, "OI": -0.08546, "S": -0.03986, "P": 0.0, "HAL": -0.01570,
         "MET": -0.08818, "ZN": -0.33657, "X": 0.0}
DELTA = {
    "A:N6": 0.00275, "ALA:C": 0.00005, "ALA:CA": -0.00044, "ALA:CB": 0.00029, "ALA:N": -0.00019, "ALA:O": 0.00067,
    "ARG:CA": -0.00466, "ARG:CB": 0.00159, "ARG:CD": 0.00066, "ARG:CG": 0.00399, "ARG:CZ": -0.01146,
    "ARG:N": -0.00316, "ARG:NE": 0.00012, "ARG:NH1": 0.00268, "ARG:NH2": -0.00279, "ARG:O": 0.00090,
    "ASN:CA": -0.00023, "ASN:CB": 0.00028, "ASN:CG": 0.00368, "ASN:N": -0.00002, "ASN:ND2": 0.00003,
    "ASN:O": 0.00090, "ASN:OD1": -0.00012, "ASP:CA": -0.00012, "ASP:CB": 0.00046, "ASP:CG": 0.00245,
    "ASP:N": -0.00053, "ASP:O": 0.00073, "ASP:OD1": 0.00028, "ASP:OD2": -0.00043, "CYS:CA": -0.00113,
    "CYS:CB": -0.00025, "CYS:O": 0.00023, "CYS:SG": 0.0, "DA:C2": -0.00203, "DA:N1": -0.00350, "DA:N6": 0.00515,
    "DA:OP1": 0.00416, "DA:OP2": 0.00073, "DC:N3": -0.00112, "DC:N4": 0.00710, "DC:O2": -0.00110,
    "DC:OP1": 0.00474, "DC:OP2": 0.00224, "DG:N1": -0.00707, "DG:N2": 0.00859, "DG:O6": -0.00155,
    "DG:OP1": 0.00461, "DG:OP2": -0.00130, "DT:C7": -0.03001, "DT:N3": -0.00204, "DT:O2": 0.00128,
    "DT:O4": -0.00231, "DT:OP1": 0.00392, "DT:OP2": -0.00228, "GLN:CA": 0.00017, "GLN:CB": 0.00031,
    "GLN:CD": 0.00349, "GLN:CG": 0.00164, "GLN:NE2": -0.00003, "GLN:O": 0.00069, "GLN:OE1": 0.00012,
    "GLU:CA": -0.00094, "GLU:CB": 0.00014, "GLU:CD": 0.00184, "GLU:CG": 0.00181, "GLU:N": -0.00053,
    "GLU:O": 0.00073, "GLU:OE1": 0.00042, "GLU:OE2": -0.00026, "GLY:C": 0.00037, "GLY:CA": -0.00045,
    "GLY:N": -0.00065, "GLY:O": 0.00053, "HIS:CA": 0.01211, "HIS:CB": -0.00270, "HIS:CD2": 0.00145,
    "HIS:CE1": 0.00085, "HIS:CG": -0.01490, "HIS:ND1": 0.01473, "HIS:NE2": -0.01473, "HIS:O": 0.00257,
    "ILE:CA": -0.00263, "ILE:CB": 0.00044, "ILE:CD1": 0.00051, "ILE:CG1": 0.00063, "ILE:CG2": 0.00058,
    "ILE:N": 0.00003, "ILE:O": 0.00093, "LEU:C": -0.00206, "LEU:CA": -0.00017, "LEU:CB": 0.00042,
    "LEU:CD1": 0.00038, "LEU:CD2": 0.00036, "LEU:CG": 0.00016, "LEU:N": -0.00090, "LEU:O": 0.00050,
    "LYS:CA": 0.00033, "LYS:CB": -0.00012, "LYS:CD": -0.00042, "LYS:CE": -0.00192, "LYS:CG": -0.00007,
    "LYS:N": -0.00010, "LYS:NZ": 0.0, "LYS:O": 0.00082, "MET:CA": -0.00321, "MET:CB": -0.00133,
    "MET:CE": 0.00087, "MET:CG": 0.00103, "MET:O": 0.00028, "MET:SD": -0.00044, "MSE:CE": 0.00151,
    "MSE:CG": -0.00320, "MSE:SE": 0.00044, "PHE:CA": 0.00027, "PHE:CB": 0.00044, "PHE:CD1": 0.00099,
    "PHE:CD2": 0.00096, "PHE:CE1": 0.00155, "PHE:CE2": 0.00118, "PHE:CG": -0.00095, "PHE:CZ": 0.00122,
    "PHE:N": -0.00097, "PHE:O": 0.00034, "PRO:CA": -0.00007, "PRO:CB": 0.00005, "PRO:CD": 0.00021,
    "PRO:CG": 0.00033, "PRO:O": 0.00082, "SER:C": -0.00181, "SER:CA": -0.00063, "SER:CB": 0.00051,
    "SER:N": -0.00033, "SER:O": 0.00062, "SER:OG": -0.00040, "THR:CA": -0.00104, "THR:CB": 0.00012,
    "THR:CG2": 0.00028, "THR:N": -0.00104, "THR:O": 0.00073, "THR:OG1": 0.00030, "TRP:CB": -0.00027,
    "TRP:CD1": 0.00177, "TRP:CE2": 0.00149, "TRP:CE3": 0.00097, "TRP:CH2": 0.00079, "TRP:CZ2": 0.00177,
    "TRP:CZ3": 0.00259, "TRP:NE1": 0.0, "TRP:O": 0.00091, "TYR:CA": -0.00231, "TYR:CB": 0.00080,
    "TYR:CD1": 0.00106, "TYR:CD2": 0.00085, "TYR:CE1": 0.00281, "TYR:CE2": 0.00135, "TYR:CG": 0.00017,
    "TYR:CZ": 0.00104, "TYR:N": 0.00126, "TYR:O": 0.00069, "TYR:OH": 0.00010, "VAL:CA": -0.00093,
    "VAL:CB": -0.00067, "VAL:CG1": 0.00037, "VAL:CG2": 0.00040, "VAL:N": 0.00046, "VAL:O": 0.00084,
    "het:HAL:CL": -0.07600, "het:HAL:I": 0.01755, "het:MET:CA": -0.05242, "het:MET:CD": 0.01752,
    "het:MET:CU": 0.01485, "het:MET:FE": 0.00840, "het:MET:HG": -0.04835, "het:MET:K": -0.35487,
    "het:MET:MG": 0.01092, "het:MET:MN": 0.05046, "het:MET:NA": -0.00257}
# hydrogen-bond and salt-bridge chemistry (fastPISA interface/bonds.py)
SALT_CHARGES = {("ARG", "NE"): 1, ("ARG", "NH1"): 1, ("ARG", "NH2"): 1, ("LYS", "NZ"): 1, ("HIS", "ND1"): 1,
                ("HIS", "NE2"): 1, ("ASP", "OD1"): -1, ("ASP", "OD2"): -1, ("GLU", "OE1"): -1, ("GLU", "OE2"): -1}
_D, _A, _DA, _NONE = frozenset({"donor"}), frozenset({"acceptor"}), frozenset({"donor", "acceptor"}), frozenset()
HB_ROLES = {
    ("ARG", "NE"): _D, ("ARG", "NH1"): _D, ("ARG", "NH2"): _D, ("LYS", "NZ"): _D, ("HIS", "ND1"): _DA,
    ("HIS", "NE2"): _DA, ("ASN", "ND2"): _D, ("ASN", "OD1"): _A, ("GLN", "NE2"): _D, ("GLN", "OE1"): _A,
    ("ASP", "OD1"): _A, ("ASP", "OD2"): _A, ("GLU", "OE1"): _A, ("GLU", "OE2"): _A, ("SER", "OG"): _DA,
    ("THR", "OG1"): _DA, ("TYR", "OH"): _DA, ("TRP", "NE1"): _D, ("CYS", "SG"): _DA, ("MET", "SD"): _A,
    ("MSE", "SE"): _A}
for _b, _a, _r in (("A", "N6", _D), ("A", "N1", _A), ("A", "N3", _A), ("A", "N7", _A), ("G", "N1", _D),
                   ("G", "N2", _D), ("G", "O6", _A), ("G", "N3", _A), ("G", "N7", _A), ("C", "N4", _D),
                   ("C", "O2", _A), ("C", "N3", _A), ("T", "N3", _D), ("T", "O2", _A), ("T", "O4", _A),
                   ("U", "N3", _D), ("U", "O2", _A), ("U", "O4", _A)):
    for _p in ("", "D", "R"):
        HB_ROLES[(_p + _b, _a)] = _r
_NA_BACKBONE_ROLES = {"OP1": _A, "OP2": _A, "OP3": _A, "O1P": _A, "O2P": _A, "O3P": _A, "O3'": _A, "O5'": _A,
                      "O4'": _A, "O2'": _DA}
_DONOR_CAP = {("ARG", "NE"): 1, ("ARG", "NH1"): 2, ("ARG", "NH2"): 2, ("LYS", "NZ"): 3, ("HIS", "ND1"): 1,
              ("HIS", "NE2"): 1, ("ASN", "ND2"): 2, ("GLN", "NE2"): 2, ("SER", "OG"): 1, ("THR", "OG1"): 1,
              ("TYR", "OH"): 1, ("TRP", "NE1"): 1, ("CYS", "SG"): 1}
for _b, _a, _c in (("A", "N6", 2), ("G", "N1", 1), ("G", "N2", 2), ("C", "N4", 2), ("T", "N3", 1), ("U", "N3", 1)):
    for _p in ("", "D", "R"):
        _DONOR_CAP[(_p + _b, _a)] = _c
BOND_METALS = frozenset({"FE", "ZN", "MG", "CA", "CU", "MN", "NI", "CO", "MO", "W", "CD", "HG", "NA", "K"})
HBOND_MAX_A, HBOND_MIN_DEG, SALT_MAX_A, SS_MAX_A, METAL_COORD_A = 3.89, 90.0, 4.0, 3.0, 2.4
E_HBOND, E_SALT_BRIDGE, E_DISULFIDE = -0.444037, -0.150028, -4.0     # PISA's per-bond energies (recovered exactly)
P_VALUE_Z_SCALE = 0.46
CONTACT_A = 5.0

# COCOMAPS 2.0 classes (fastPISA cocomaps/interactions.py, rings.py)
CLASSES = ("hydrogen_bond", "weak_hbond", "salt_bridge", "disulfide", "halogen_bond", "pi_pi", "cation_pi",
           "ch_pi", "polar_vdw", "apolar_vdw", "water_mediated", "metal_mediated", "clash", "proximal")
CHARGED_ATOMS = {("ARG", "NH1"): 1, ("ARG", "NH2"): 1, ("ARG", "CZ"): 1, ("LYS", "NZ"): 1, ("HIS", "ND1"): 1,
                 ("HIS", "NE2"): 1, ("ASP", "OD1"): -1, ("ASP", "OD2"): -1, ("GLU", "OE1"): -1, ("GLU", "OE2"): -1}
_CM_CATIONS = {("LYS", "NZ"), ("ARG", "NH1"), ("ARG", "NH2")}
_CM_ANIONS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
_CM_NA = {"A", "U", "G", "C", "T", "DA", "DG", "DC", "DT", "DU", "PSU"}
_NO_H_C = {("*", "C"), ("ASP", "CG"), ("GLU", "CD"), ("ASN", "CG"), ("GLN", "CD"), ("ARG", "CZ"), ("TYR", "CG"),
           ("TYR", "CZ"), ("PHE", "CG"), ("TRP", "CG"), ("TRP", "CD2"), ("TRP", "CE2"), ("HIS", "CG")}
_NA_NO_H_C = {"A": {"C4", "C5", "C6"}, "G": {"C2", "C4", "C5", "C6"}, "C": {"C2", "C4"}, "T": {"C2", "C4", "C5"},
              "U": {"C2", "C4"}}
_RING_ATOMS = {"PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}, "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
               "TRP": {"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2", "NE1"},
               "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"}}
_SIX, _NINE = {"N1", "C2", "N3", "C4", "C5", "C6"}, {"N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9"}
_RING_ATOMS.update({"A": _SIX, "G": _NINE, "C": _SIX, "T": _SIX, "U": _SIX, "DA": _SIX, "DG": _NINE, "DC": _SIX,
                    "DT": _SIX, "DU": _SIX})          # (fastPISA's table: adenine's six-ring only, guanine both)
RING_GROUPS = {"PHE": [("CG", "CD1", "CD2", "CE1", "CE2", "CZ")], "TYR": [("CG", "CD1", "CD2", "CE1", "CE2", "CZ")],
               "HIS": [("CG", "ND1", "CD2", "CE1", "NE2")],
               "TRP": [("CG", "CD1", "NE1", "CE2", "CD2"), ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3")]}
_PYR, _IMI = ("N1", "C2", "N3", "C4", "C5", "C6"), ("C4", "C5", "N7", "C8", "N9")
for _b, _rings in (("A", [_PYR, _IMI]), ("G", [_PYR, _IMI]), ("C", [_PYR]), ("T", [_PYR]), ("U", [_PYR])):
    for _p in ("", "D", "R"):
        RING_GROUPS[_p + _b] = _rings
PI_PI_A, CATION_PI_A, CATION_PI_DEG, CH_PI_A, CH_PI_DEG = 5.5, 5.0, 60.0, 4.6, 55.0
CM_SALT_A, WEAK_HB_A, VDW_TOL = 4.5, 3.6, 0.5
_GENERIC = ("proximal", "clash", "polar_vdw", "apolar_vdw", "weak_hbond")


def _hetero_class(name: str, el: str, res: str) -> str:
    if el == "ZN":
        return "ZN"
    if el in METAL_ELEMENTS:
        return "MET"
    if res in ION_RESIDUES and el == "O":
        return "OI"
    if el == "C":
        return "C"
    if el in ("S", "SE"):
        return "S"
    if el == "P":
        return "P"
    if el in HALOGENS:
        return "HAL"
    if el == "N":
        return "N+" if SALT_CHARGES.get((res, name), 0) > 0 else "N"
    if el == "O":
        if SALT_CHARGES.get((res, name), 0) < 0:
            return "O-"
        return "OP" if name in PHOSPHATE_OXYGENS else "O"
    return "X"


def fine_type(name: str, el: str, res: str) -> str:
    if el in ("H", "D"):
        return "H"
    if res in FINE_TYPED:
        return f"{res}:{name}"
    c = _hetero_class(name, el, res)
    return f"het:{c}:{el}" if c in ("MET", "HAL") else "het:" + c


def class_of_fine(fine: str) -> str:
    if fine == "H":
        return "H"
    if fine.startswith("het:"):
        return fine.split(":")[1]
    res, atom = fine.split(":", 1)
    el = "SE" if (res == "MSE" and atom == "SE") else atom[0]
    if res in _NUC:
        if el == "P":
            return "NA_P"
        if atom in ("OP1", "OP2", "OP3", "O1P", "O2P"):
            return "NA_OP"
        if atom.endswith("'"):
            return "NA_C_sugar" if el == "C" else "NA_O_sugar"
        return {"C": "NA_C_base", "N": "NA_N_base", "O": "NA_O_base"}.get(el, "X")
    if el == "C":
        if atom == "CA":
            return "C_CA"
        if atom == "C":
            return "C_bb"
        if (res, atom) in _AROMATIC_C:
            return "C_aro"
        if (res, atom) in (("ASN", "CG"), ("GLN", "CD"), ("ASP", "CG"), ("GLU", "CD"), ("ARG", "CZ")):
            return "C_sp2_polar"
        return "C_ali"
    if el == "N":
        if atom == "N":
            return "N_bb"
        return {"ARG": "N_arg", "LYS": "N_lys", "HIS": "N_his", "TRP": "N_trp"}.get(res, "N_amide")
    if el == "O":
        if atom in ("O", "OXT"):
            return "O_bb"
        if res in ("ASP", "GLU"):
            return "O_carbox"
        if res in ("ASN", "GLN"):
            return "O_amide"
        return "O_hyd"
    if el in ("S", "SE"):
        return "S_cys" if res == "CYS" else "S_met"
    return "X"


def sigma_of(name: str, el: str, res: str) -> tuple[float, bool]:
    """(sigma, apolar) of one atom: the ASP (kcal mol^-1 A^-2) and whether it counts to the hydrophobic part."""
    f = fine_type(name, el, res)
    if f == "H":
        return 0.0, False
    c = class_of_fine(f)
    return SIGMA.get(c, 0.0) + DELTA.get(f, 0.0), c.startswith(("C", "S", "NA_C"))


def hb_roles(res: str, name: str, el: str) -> frozenset:
    r = HB_ROLES.get((res, name))
    if r is not None:
        return r
    if res in WATERS and el == "O":                     # (a water's oxygen: two hydrogens, two lone pairs - interfaces
        return _DA                                      # leave waters out; the Studio's hbonds take them)
    if res in AMINO_ACIDS or res in NUCLEIC_ACIDS:
        if res in NUCLEIC_ACIDS and name in _NA_BACKBONE_ROLES:
            return _NA_BACKBONE_ROLES[name]
        if name == "N":
            return _NONE if res == "PRO" else _D
        if name in ("O", "OXT"):
            return _A
    return _D if el == "N" else _A if el == "O" else _NONE


# ---------------------------------------------------------------------------------------------- the model's atoms
class Atoms:
    """The atoms of a model after one alternate conformer per residue was kept: arrays (name, resname, chain, resseq,
    element, xyz, het) plus the molecule of each heavy atom (-1: water, hydrogen, a left-out ligand)."""

    def __init__(self, m, ligands: str = "separate", groups=None, parts=None):
        if ligands not in ("separate", "merge", "none"):
            raise ValueError(f"ligands {ligands!r}: separate, merge or none")
        self.groups = groups_of(groups)
        if parts is not None and self.groups:
            raise ValueError("parts and groups: one or the other")
        keep = select_altlocs(m)
        if parts is not None:
            parts = np.asarray(parts, object)
            if len(parts) != len(keep):
                raise ValueError(f"parts: {len(parts):,} labels for {len(keep):,} atoms")
            parts = parts[keep]
        self.parts = parts
        self.src = np.flatnonzero(keep)                       # index into the model given
        self.name = np.char.upper(np.char.strip(m.name.astype(str)[keep]))
        self.res = np.char.upper(np.char.strip(m.resname.astype(str)[keep]))
        self.chain = m.chain.astype(str)[keep]
        self.seq = m.resseq.astype(str)[keep]
        self.el = np.char.upper(np.char.strip(m.element.astype(str)[keep]))
        self.xyz = np.asarray(m.xyz, np.float64)[keep]
        self.het = np.asarray(m.het, bool)[keep]
        self.n = len(self.xyz)
        self.heavy = ~np.isin(self.el, ("H", "D"))
        self.water = np.isin(self.res, list(WATERS))
        # residues in file order (chain, number, name): their index per atom
        new = np.ones(self.n, bool)
        new[1:] = (self.chain[1:] != self.chain[:-1]) | (self.seq[1:] != self.seq[:-1]) | (self.res[1:] != self.res[:-1])
        self.res_of = np.cumsum(new) - 1
        starts = np.flatnonzero(new)
        self.rchain, self.rseq, self.rname = self.chain[starts], self.seq[starts], self.res[starts]
        self.polymer = self._polymer_residues()[self.res_of]
        self._molecules(ligands)
        self.radius = np.array([surface_radius(e, a, r) for e, a, r in zip(self.el, self.name, self.res)])
        sg = [sigma_of(a, e, r) for a, e, r in zip(self.name, self.el, self.res)]
        self.sigma = np.array([s for s, _ in sg])
        self.apolar = np.array([p for _, p in sg], bool)
        self.tree = cKDTree(self.xyz)

    def _polymer_residues(self) -> np.ndarray:
        """Per residue: standard amino acid / nucleotide, or (as SEQRES would declare it) a non-water residue linked to
        a neighbour by a peptide (C-N <= 1.75 A) or phosphodiester (O3'-P <= 1.9 A) bond in the same chain."""
        std = np.isin(self.rname, list(AMINO_ACIDS | NUCLEIC_ACIDS))
        out = std.copy()
        cand = np.flatnonzero(~std & ~np.isin(self.rname, list(WATERS)))
        if not len(cand):
            return out
        nm = self.name
        for want, other, cut in (("C", "N", 1.75), ("N", "C", 1.75), ("O3'", "P", 1.9), ("P", "O3'", 1.9)):
            a = np.flatnonzero(nm == want)
            b = np.flatnonzero(nm == other)
            if not len(a) or not len(b):
                continue
            t = cKDTree(self.xyz[b])
            for i in a:
                r = self.res_of[i]
                if out[r] and std[r]:
                    continue
                for k in t.query_ball_point(self.xyz[i], cut):
                    j = b[k]
                    if self.res_of[j] != r and self.chain[j] == self.chain[i]:
                        out[r] = True
                        out[self.res_of[j]] |= not np.isin(self.rname[self.res_of[j]], list(WATERS))
        out &= ~np.isin(self.rname, list(WATERS))
        return out

    def _kind(self, poly: np.ndarray) -> str:
        """Ligand (no polymer residue among the atoms), NucleicAcid or Protein: by which of the two the listed
        residues mostly are, so a modified nucleotide the table does not hold (a tRNA's wybutosine) leaves an RNA an
        RNA."""
        if not poly.any():
            return "Ligand"
        names = self.rname[np.unique(self.res_of[poly])]
        n_nuc, n_aa = int(np.isin(names, list(NUCLEIC_ACIDS)).sum()), int(np.isin(names, list(AMINO_ACIDS)).sum())
        return "NucleicAcid" if n_nuc > n_aa else "Protein"

    def _molecules(self, ligands: str):
        mol = np.full(self.n, -1, int)
        mols = []
        if self.parts is not None:                 # molecules given per atom (a model's rigid bodies: ModelMorph)
            lab = np.array(["" if x is None else str(x) for x in self.parts], object)
            use = (lab != "") & self.heavy & ~self.water
            for name in dict.fromkeys(lab[use].tolist()):
                sel = use & (lab == name)
                kind = self._kind(sel & self.polymer)
                mol[sel] = len(mols)
                mols.append(dict(id=len(mols), label=name, chain=name, kind=kind, ccd="", seq=""))
            self.mol, self.molecules = mol, mols
            return
        order = list(dict.fromkeys(self.chain.tolist()))
        for ch in order:
            inch = (self.chain == ch) & ~self.water
            poly = inch & self.polymer
            lig = inch & ~self.polymer
            if ligands == "merge":
                if inch.any():
                    kind = self._kind(poly)
                    mol[inch] = len(mols)
                    mols.append(dict(id=len(mols), label=ch, chain=ch, kind=kind, ccd="", seq=""))
                continue
            if poly.any():
                kind = self._kind(poly)
                mol[poly] = len(mols)
                mols.append(dict(id=len(mols), label=ch, chain=ch, kind=kind, ccd="", seq=""))
            if ligands == "none" or not lig.any():
                continue
            groups = {}                                    # by residue name in first-seen order, then by number
            for i in np.flatnonzero(lig):
                groups.setdefault(self.res[i], {}).setdefault(self.seq[i], []).append(i)
            for ccd, by in groups.items():
                for seq in sorted(by, key=_seq_sort):
                    mol[by[seq]] = len(mols)
                    mols.append(dict(id=len(mols), label=f"[{ccd}]{ch}:{seq}", chain=ch, kind="Ligand", ccd=ccd,
                                     seq=seq))
        mol[~self.heavy] = -1
        if self.groups:
            mol, mols = self._joined(mol, mols)
        self.mol = mol
        self.molecules = mols

    def _joined(self, mol, mols):
        """Chains joined into one molecule each (groups: [['H', 'L'], ['A', 'B', 'C']]): their polymer molecules (and,
        ligands merged, the chain's whole molecule) become one labelled 'H+L', so contacts within a group are no interface
        and the group meets the rest as one side; a chain's own ligands stay molecules of their own."""
        have = set(self.chain.tolist())
        for g in self.groups:
            miss = [c for c in g if c not in have]
            if miss:
                raise ValueError(f"join {'+'.join(g)}: no chain {', '.join(miss)} in the model (chains: {', '.join(sorted(have))})")
        into, out, new = {}, [], np.full(len(mols), -1, int)
        for k, x in enumerate(mols):
            g = None if x["ccd"] else next((g for g in self.groups if x["chain"] in g), None)   # (a ligand of its own: kept)
            if g is None:
                new[k] = len(out)
                out.append(dict(x, id=len(out)))
                continue
            lab = "+".join(g)
            if lab not in into:
                into[lab] = len(out)
                out.append(dict(id=len(out), label=lab, chain=lab, kind=x["kind"], ccd="", seq=""))
            elif out[into[lab]]["kind"] != x["kind"] and "Protein" in (out[into[lab]]["kind"], x["kind"]):
                out[into[lab]]["kind"] = "Protein"
            new[k] = into[lab]
        return np.where(mol >= 0, new[np.maximum(mol, 0)], -1), out


def groups_of(groups) -> list:
    """Chain groups to join: [['H', 'L'], ...] or the text 'H+L, A+B+C' -> lists of chain ids (each chain in one group;
    a group of one chain changes nothing and is dropped)."""
    if not groups:
        return []
    if isinstance(groups, str):
        groups = [g.split("+") for g in groups.replace(";", ",").split(",")]
    out, seen = [], set()
    for g in groups:
        if isinstance(g, str):
            g = g.split("+")
        g = [str(c).strip() for c in g if str(c).strip()]
        g = list(dict.fromkeys(g))
        if len(g) < 2:
            continue
        dup = [c for c in g if c in seen]
        if dup:
            raise ValueError(f"join: chain {', '.join(dup)} in two groups")
        seen.update(g)
        out.append(g)
    return out


def _seq_sort(s: str):
    d = "".join(c for c in s if c.isdigit() or c == "-")
    try:
        return int(d), s
    except ValueError:
        return 0, s


def select_altlocs(m) -> np.ndarray:
    """Keep mask: per residue the alternate conformer with the highest total occupancy (ties: the first label),
    blank-altloc atoms always; a repeated atom name keeps the blank one, then the higher occupancy (fastPISA's rule)."""
    alt = m.alternate_ids().astype(str)
    n = len(alt)
    if not np.any(alt != ""):
        return np.ones(n, bool)
    ch, sq = m.chain.astype(str), m.resseq.astype(str)
    occ = np.asarray(m.occ, float)
    tot = defaultdict(lambda: defaultdict(float))
    for i in np.flatnonzero(alt != ""):
        tot[(ch[i], sq[i])][alt[i]] += occ[i]
    win = {k: max(sorted(v), key=lambda a: v[a]) for k, v in tot.items()}
    keep = np.zeros(n, bool)
    chosen = {}
    nm = m.name.astype(str)
    for i in range(n):
        k = (ch[i], sq[i])
        if alt[i] and win.get(k) != alt[i]:
            continue
        nk = (k, nm[i].strip())
        j = chosen.get(nk)
        if j is None or ((alt[i] == "") != (alt[j] == "") and alt[i] == "") or (
                (alt[i] == "") == (alt[j] == "") and occ[i] > occ[j]):
            if j is not None:
                keep[j] = False
            chosen[nk] = i
            keep[i] = True
    return keep


# ---------------------------------------------------------------------------------------------- surfaces
def sphere_points(n: int) -> np.ndarray:
    """fastPISA's Fibonacci sphere (its point_density quadrature)."""
    k = np.arange(n)
    phi = np.arccos(1 - 2 * k / (n - 0.5))
    theta = np.pi * (1 + 5 ** 0.5) * k
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def _device(dev):
    import torch                                    # (here, not at import: the Studio reads radii without torch)
    from . import gpu
    if dev is not None:
        return torch.device(dev)
    return torch.device(gpu.default()) if gpu.available() else torch.device("cpu")


def surfaces(A: Atoms, probe: float = 1.4, n_points: int = 480, dev=None, chunk: int = 0) -> dict:
    """Shrake-Rupley over the molecules' heavy atoms with molecule-resolved occlusion. Returns per atom (model order,
    0 where not in a molecule) asa_alone (its molecule alone) and asa_all (every molecule present), and the burial of
    each atom by each other molecule: pairs (atom, molecule, buried A^2) where > 0. A point of atom i is accessible
    in molecule set S when no atom of S other than i lies within r_j + probe of it, so for every point the occluding
    molecules are recorded once and each set is read from them."""
    import torch
    idx = np.flatnonzero(A.mol >= 0)
    n = len(idx)
    out_alone, out_all = np.zeros(A.n), np.zeros(A.n)
    if n == 0:
        return dict(asa_alone=out_alone, asa_all=out_all, pair_atom=np.zeros(0, int), pair_mol=np.zeros(0, int),
                    pair_bsa=np.zeros(0))
    X, R, M = A.xyz[idx], A.radius[idx], A.mol[idx]
    tree = cKDTree(X)
    pr = tree.query_pairs(2 * float(R.max()) + 2 * probe, output_type="ndarray")
    if len(pr):
        d2 = ((X[pr[:, 0]] - X[pr[:, 1]]) ** 2).sum(1)
        pr = pr[d2 < (R[pr[:, 0]] + R[pr[:, 1]] + 2 * probe) ** 2]     # the probe spheres overlap
    I = np.concatenate([pr[:, 0], pr[:, 1]]) if len(pr) else np.zeros(0, int)
    J = np.concatenate([pr[:, 1], pr[:, 0]]) if len(pr) else np.zeros(0, int)
    o = np.argsort(I, kind="stable")
    I, J = I[o], J[o]
    cnt = np.bincount(I, minlength=n)
    K = max(1, int(cnt.max()) if len(cnt) else 1)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    pos = np.arange(len(I)) - start[I]
    nb = np.full((n, K), -1, np.int64)
    nb[I, pos] = J
    # slots: 0 = the atom's own molecule, 1.. = each other molecule among its neighbours
    other = M[J] != M[I]
    nmol = int(M.max()) + 1
    key = I[other] * nmol + M[J][other]
    ukey, inv = np.unique(key, return_inverse=True)
    ui = ukey // nmol
    first = np.searchsorted(ui, ui)
    rank = np.arange(len(ukey)) - first + 1
    slot_of_pair = np.zeros(len(I), np.int64)
    slot_of_pair[np.flatnonzero(other)] = rank[inv]
    slots = np.full((n, K), -1, np.int64)
    slots[I, pos] = slot_of_pair
    S = int(rank.max()) + 1 if len(rank) else 1
    slot_mol = np.full((n, S), -1, np.int64)
    slot_mol[:, 0] = M
    if len(ukey):
        slot_mol[ui, rank] = ukey % nmol
    dev = _device(dev)
    exact = dev.type == "cpu"
    dt = torch.float64 if exact else torch.float32
    unit = torch.as_tensor(sphere_points(n_points), dtype=dt, device=dev)
    Xt = torch.as_tensor(X, dtype=dt, device=dev)
    Rt = torch.as_tensor(R + probe, dtype=dt, device=dev)
    nbt = torch.as_tensor(nb, device=dev)
    slt = torch.as_tensor(slots, device=dev)
    n_alone = torch.zeros(n, dtype=torch.int64, device=dev)
    n_all = torch.zeros(n, dtype=torch.int64, device=dev)
    n_pair = torch.zeros((n, S), dtype=torch.int64, device=dev)
    # atoms in the order of their neighbour counts, so a chunk is padded to its own largest count and not the model's
    # (a buried atom has about twice the neighbours of the average one): the same tests per atom, fewer padded ones
    order = torch.as_tensor(np.argsort(cnt, kind="stable"), device=dev)
    cnt_sorted = np.sort(cnt, kind="stable")
    a0 = 0
    while a0 < n:
        step = chunk or max(16, int(4e7 // (n_points * K * (12 if exact else 6))))
        kc = max(1, int(cnt_sorted[min(n, a0 + step) - 1]))
        if not chunk:                              # the fewer neighbours, the more atoms at once
            step = max(16, int(4e7 // (n_points * kc * (12 if exact else 6))))
            kc = max(1, int(cnt_sorted[min(n, a0 + step) - 1]))
        a1 = min(n, a0 + step)
        sel = order[a0:a1]
        c, r = Xt[sel], Rt[sel]
        nbk = nbt[sel, :kc]
        ok = nbk >= 0
        nbc = Xt[nbk.clamp(min=0)] - c[:, None]                              # (B, K, 3) neighbours about the atom
        rr = torch.where(ok, Rt[nbk.clamp(min=0)] ** 2, torch.zeros((), dtype=dt, device=dev))     # padding: never hits
        pts = r[:, None, None] * unit[None]                                  # (B, P, 3) about the atom
        d2 = (pts * pts).sum(-1)[..., None] + (nbc * nbc).sum(-1)[:, None, :] - 2 * torch.bmm(pts, nbc.transpose(1, 2))
        hit = (d2 < rr[:, None, :]).to(dt)                                  # (B, P, K)
        oh = torch.zeros((a1 - a0, kc, S), dtype=dt, device=dev)
        sl = slt[sel, :kc]
        oh.scatter_(2, sl.clamp(min=0)[..., None], ok[..., None].to(dt))
        occ = torch.bmm(hit, oh) > 0                                         # (B, P, S): occluded by slot s
        free = ~occ[..., 0]
        n_alone[sel] = free.sum(1)
        n_all[sel] = (free & ~occ[..., 1:].any(-1)).sum(1) if S > 1 else free.sum(1)
        if S > 1:
            n_pair[sel, 1:] = (free[..., None] & occ[..., 1:]).sum(1)
        a0 = a1
    full = 4 * np.pi * (R + probe) ** 2 / n_points
    out_alone[idx] = n_alone.cpu().numpy() * full
    out_all[idx] = n_all.cpu().numpy() * full
    npair = n_pair.cpu().numpy()
    ai, si = np.nonzero(npair[:, 1:] > 0)
    si = si + 1
    return dict(asa_alone=out_alone, asa_all=out_all, pair_atom=idx[ai], pair_mol=slot_mol[ai, si],
                pair_bsa=npair[ai, si] * full[ai])


# ---------------------------------------------------------------------------------------------- bonds
class _Bonds:
    """fastPISA's detect_bond_flags over one interface's contacts (geometric H-bonds with capacities, salt bridges,
    disulfides); caches per atom across interfaces."""

    def __init__(self, A: Atoms):
        self.A = A
        self.ante, self.metal, self.hyd = {}, {}, {}

    def _antecedents(self, i):
        if i not in self.ante:
            A = self.A
            r = 2.1 if A.el[i] in ("S", "P", "SE") else 1.8
            # (an atom left out of the molecules - ligands "none" - is no antecedent either)
            self.ante[i] = [j for j in A.tree.query_ball_point(A.xyz[i], r)
                            if j != i and A.el[j] != "H" and A.chain[j] == A.chain[i] and A.mol[j] >= 0]
        return self.ante[i]

    def _min_angle(self, i, j) -> float:
        ants = self._antecedents(i)
        if not ants:
            return 180.0
        X = self.A.xyz
        v = X[j] - X[i]
        nv = np.linalg.norm(v) + 1e-12
        best = 180.0
        for x in ants:
            u = X[x] - X[i]
            c = float(np.dot(u, v) / ((np.linalg.norm(u) + 1e-12) * nv))
            best = min(best, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))))
        return best

    def _metal(self, i) -> bool:
        if i not in self.metal:
            A = self.A
            # a metal of the molecules analysed (one left out with ligands "none" is not in the model: it took the
            # hydrogen bond of an atom beside it away while adding no surface)
            self.metal[i] = any(j != i and A.el[j] in BOND_METALS and A.mol[j] >= 0
                                for j in A.tree.query_ball_point(A.xyz[i], METAL_COORD_A))
        return self.metal[i]

    def _hs(self, i):
        if i not in self.hyd:
            A = self.A
            self.hyd[i] = [j for j in A.tree.query_ball_point(A.xyz[i], 1.25)
                           if j != i and A.el[j] == "H" and A.chain[j] == A.chain[i]]
        return self.hyd[i]

    def roles(self, i):
        A = self.A
        return hb_roles(A.res[i], A.name[i], A.el[i])

    def assignments(self, i, j, d):
        if d > HBOND_MAX_A:
            return []
        r1, r2 = self.roles(i), self.roles(j)
        if not (("donor" in r1 and "acceptor" in r2) or ("donor" in r2 and "acceptor" in r1)):
            return []
        if self._metal(i) or self._metal(j):
            return []
        if self._min_angle(i, j) < HBOND_MIN_DEG or self._min_angle(j, i) < HBOND_MIN_DEG:
            return []
        X = self.A.xyz
        out = []
        for dn, ac, rd, ra in ((i, j, r1, r2), (j, i, r2, r1)):
            if "donor" not in rd or "acceptor" not in ra:
                continue
            hs = self._hs(dn)
            if hs:
                ok = False
                for h in hs:
                    v_hd, v_ha = X[dn] - X[h], X[ac] - X[h]
                    dha = float(np.linalg.norm(v_ha))
                    if dha > 2.5:
                        continue
                    c = float(np.dot(v_hd, v_ha) / ((np.linalg.norm(v_hd) + 1e-12) * (dha + 1e-12)))
                    if float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))) >= HBOND_MIN_DEG:
                        ok = True
                        break
                if not ok:
                    continue
            out.append((dn, ac))
        return out

    def _donor_cap(self, i) -> int:
        if self.A.res[i] in WATERS:
            return 2 + 1
        return _DONOR_CAP.get((self.A.res[i], self.A.name[i]), 1) + 1

    def _acceptor_cap(self, i) -> int:
        return 2 if self.A.el[i] in ("O", "S") else 1

    def flags(self, ci, cj, cd, donors: dict | None = None) -> list:
        """Per contact a set of 'hbond' / 'salt_bridge' / 'disulfide'; donors (a dict): contact index -> the H-bond's
        donor atom."""
        A = self.A
        out, cand = [], []
        for p, (i, j, d) in enumerate(zip(ci, cj, cd)):
            f = set()
            if A.el[i] == "S" and A.el[j] == "S" and A.res[i] == "CYS" and A.res[j] == "CYS" and d < SS_MAX_A:
                f.add("disulfide")
            q1, q2 = SALT_CHARGES.get((A.res[i], A.name[i])), SALT_CHARGES.get((A.res[j], A.name[j]))
            if q1 is not None and q2 is not None and q1 * q2 < 0 and d <= SALT_MAX_A:
                f.add("salt_bridge")
            asg = self.assignments(i, j, d)
            if asg:
                cand.append((d, p, asg))
            out.append(f)
        dused, aused = {}, {}
        for d, p, asg in sorted(cand, key=lambda t: t[0]):
            for dn, ac in asg:
                if dused.get(dn, 0) >= self._donor_cap(dn) or aused.get(ac, 0) >= self._acceptor_cap(ac):
                    continue
                dused[dn] = dused.get(dn, 0) + 1
                aused[ac] = aused.get(ac, 0) + 1
                out[p].add("hbond")
                if donors is not None:
                    donors[p] = dn
                break
        return out


# ---------------------------------------------------------------------------------------------- COCOMAPS classes
def _ring_atom(res, name) -> bool:
    return name in _RING_ATOMS.get(res, ())


def _carbon_bears_h(res, name) -> bool:
    if ("*", name) in _NO_H_C or (res, name) in _NO_H_C:
        return False
    base = res[1:] if len(res) == 2 and res[0] in ("D", "R") else res
    return not (base in _NA_NO_H_C and name in _NA_NO_H_C[base])


def _cm_salt(r1, a1, r2, a2) -> bool:
    for (rc, ac), (ra, aa) in (((r1, a1), (r2, a2)), ((r2, a2), (r1, a1))):
        if (rc, ac) in _CM_CATIONS:
            if (ra, aa) in _CM_ANIONS:
                return True
            if ra in _CM_NA and aa in ("OP1", "OP2", "O1P", "O2P"):
                return True
    return False


def _polar(name, el) -> bool:
    return el in ("N", "O", "S") or el in HALOGENS or name in ("OP1", "OP2", "O1P", "O2P", "P")


class _Rings:
    """Ring centroids and normals of the residues among a set of atoms (fastPISA cocomaps/rings.py)."""

    def __init__(self, A: Atoms, ids):
        by = {}
        for i in ids:
            if A.res[i] in RING_GROUPS:
                by.setdefault((A.chain[i], A.seq[i], A.res[i]), {})[A.name[i]] = i
        self.member = {}
        for (_, _, rn), nm in by.items():
            for grp in RING_GROUPS[rn]:
                ii = [nm[x] for x in grp if x in nm]
                if len(ii) < len(grp) - 1 or len(ii) < 4:
                    continue
                c = A.xyz[ii]
                ctr = c.mean(0)
                nrm = np.linalg.svd(c - ctr)[2][2]
                for i in ii:
                    self.member.setdefault(i, []).append((ctr, nrm))

    def pi_pi(self, i, j) -> bool:
        return any(np.linalg.norm(a[0] - b[0]) <= PI_PI_A for a in self.member.get(i, ()) for b in self.member.get(j, ()))

    def point(self, ring_atom, p, dmax, amax) -> bool:
        for ctr, nrm in self.member.get(ring_atom, ()):
            v = p - ctr
            nv = np.linalg.norm(v)
            ang = 0.0 if nv < 1e-9 else float(np.degrees(np.arccos(np.clip(abs(float(np.dot(nrm, v)) / nv), 0, 1))))
            if nv <= dmax and ang <= amax:
                return True
        return False


def classify_pair(A: Atoms, rings: _Rings, i: int, j: int, d: float, is_hb: bool) -> str:
    """The COCOMAPS 2.0 class of one atom pair (fastPISA classify_atom_pair with its ring verdicts)."""
    r1, r2, a1, a2, e1, e2 = A.res[i], A.res[j], A.name[i], A.name[j], A.el[i], A.el[j]
    if e1 == "S" and e2 == "S" and r1 == "CYS" and r2 == "CYS" and d < 3.0:
        return "disulfide"
    if d <= CM_SALT_A and _cm_salt(r1, a1, r2, a2):
        return "salt_bridge"
    if d < 3.6 and ((e1 in HALOGENS and e2 in ("O", "N")) or (e2 in HALOGENS and e1 in ("O", "N"))):
        return "halogen_bond"
    if d < 3.0 and (e1 in BOND_METALS or e2 in BOND_METALS):
        return "metal_mediated"
    if is_hb:
        return "hydrogen_bond"
    if d <= WEAK_HB_A and ((e1 == "C" and e2 in ("O", "N") and _carbon_bears_h(r1, a1))
                           or (e2 == "C" and e1 in ("O", "N") and _carbon_bears_h(r2, a2))):
        return "weak_hbond"
    ring1, ring2 = _ring_atom(r1, a1), _ring_atom(r2, a2)
    if ring1 or ring2:
        X = A.xyz
        if ring1 and ring2 and rings.pi_pi(i, j):
            return "pi_pi"
        cat = rings.point(i, X[j], CATION_PI_A, CATION_PI_DEG) or rings.point(j, X[i], CATION_PI_A, CATION_PI_DEG)
        if ring1 and cat and CHARGED_ATOMS.get((r2, a2)) == 1:
            return "cation_pi"
        if ring2 and cat and CHARGED_ATOMS.get((r1, a1)) == 1:
            return "cation_pi"
        chp = rings.point(i, X[j], CH_PI_A, CH_PI_DEG) or rings.point(j, X[i], CH_PI_A, CH_PI_DEG)
        if ring1 and e2 == "C" and not ring2 and chp:
            return "ch_pi"
        if ring2 and e1 == "C" and not ring1 and chp:
            return "ch_pi"
    v1, v2 = vdw_radius(e1), vdw_radius(e2)
    if d < v1 + v2:
        return "clash"
    if d <= v1 + v2 + VDW_TOL:
        return "polar_vdw" if _polar(a1, e1) or _polar(a2, e2) else "apolar_vdw"
    return "proximal"


# ---------------------------------------------------------------------------------------------- scores
def p_value(dg: float, buried, surf_sigma, surf_area) -> float:
    """PISA's hydrophobicity P-value under fastPISA's random-patch model."""
    b, s, w = np.asarray(buried, float), np.asarray(surf_sigma, float), np.asarray(surf_area, float)
    if b.size == 0 or s.size == 0 or w.sum() <= 0:
        return 0.5
    ms = float(np.average(s, weights=w))
    vs = float(np.average((s - ms) ** 2, weights=w))
    var = float((b ** 2).sum()) * vs
    if var <= 1e-12:
        return 0.5
    z = (dg - b.sum() * ms) / math.sqrt(var) * P_VALUE_Z_SCALE
    return min(max(float(0.5 * (1 + erf(z / math.sqrt(2)))), 0.0), 1.0)


def css(dg: float, area: float) -> float:
    """fastPISA's logistic surrogate of PISA's complexation significance score."""
    x = -6.9088 - 0.1699 * dg + 0.8485 * math.log1p(max(area, 0.0))
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------------------------- the analysis
def analyze(m, ligands: str = "separate", probe: float = 1.4, n_points: int = 480, contact_a: float = CONTACT_A,
            dev=None, log=None, groups=None, parts=None) -> dict:
    """Every interface of a model (modelval.Model): see the module docstring. Returns a JSON-ready dict: molecules,
    interfaces (largest first; each with its residues, bonds and residue-pair contact map), per-residue totals and
    the times of the steps. parts: instead of chains, a label per atom of m (None / "": left out) - each label one
    molecule, e.g. a model's rigid bodies, so the interfaces are between parts of one chain too (covalent antecedents
    of the H-bond test still follow the chains, so the peptide bond across a boundary counts as one)."""
    t = {}
    t0 = time.perf_counter()
    A = Atoms(m, ligands, groups, parts)
    t["atoms_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    S = surfaces(A, probe, n_points, dev)
    t["surface_s"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    mol = A.mol
    nm = len(A.molecules)
    # per molecule: exposed atoms (sigma, isolated ASA) for the P-value, its ASA, its residues
    surf = []
    for k in range(nm):
        ids = np.flatnonzero(mol == k)
        a = S["asa_alone"][ids]
        surf.append((A.sigma[ids][a > 0], a[a > 0]))
    # pair burial: {(m1, m2): {atom: bsa}} with m1 < m2 (atoms of both sides)
    bur = defaultdict(dict)
    for a, k2, b in zip(S["pair_atom"], S["pair_mol"], S["pair_bsa"]):
        k1 = int(mol[a])
        bur[(min(k1, int(k2)), max(k1, int(k2)))][int(a)] = float(b)
    # contacts within contact_a across molecules (heavy atoms of molecules)
    hv = np.flatnonzero(mol >= 0)
    ct = cKDTree(A.xyz[hv])
    pr = ct.query_pairs(contact_a, output_type="ndarray")
    con = defaultdict(list)
    if len(pr):
        i, j = hv[pr[:, 0]], hv[pr[:, 1]]
        d = np.linalg.norm(A.xyz[i] - A.xyz[j], axis=1)
        ok = (mol[i] != mol[j]) & (d < contact_a)
        i, j, d = i[ok], j[ok], d[ok]
        swap = mol[i] > mol[j]
        i, j = np.where(swap, j, i), np.where(swap, i, j)
        o = np.lexsort((j, i))
        for a, b, dd in zip(i[o], j[o], d[o]):
            con[(int(mol[a]), int(mol[b]))].append((int(a), int(b), float(dd)))
    bonds = _Bonds(A)
    ring_atoms = {}                                # residue (chain, number, name) -> its atoms, ring residues only
    for a in np.flatnonzero(np.isin(A.res, list(RING_GROUPS)) & (mol >= 0)):
        ring_atoms.setdefault((A.chain[a], A.seq[a], A.res[a]), []).append(int(a))
    rkey = np.char.add(np.char.add(np.char.add(A.chain, ":"), A.seq), np.char.add(":", A.res))
    out = []
    for pair in sorted(set(bur) | set(con)):
        k1, k2 = pair
        bp = bur.get(pair, {})
        area = sum(bp.values()) / 2.0
        cc = sorted(con.get(pair, []), key=lambda c: c[2])      # by distance (fastPISA's order: ties of classes)
        if area < 0.01 and not cc:
            continue
        ci = [c[0] for c in cc]
        cj = [c[1] for c in cc]
        cd = [c[2] for c in cc]
        fl = bonds.flags(ci, cj, cd)
        nhb = sum("hbond" in f for f in fl)
        nsb = sum("salt_bridge" in f for f in fl)
        nss = sum("disulfide" in f for f in fl)
        side = {k1: sorted(a for a in bp if mol[a] == k1), k2: sorted(a for a in bp if mol[a] == k2)}
        if not side[k1] and ci:
            side[k1] = sorted(set(ci))
        if not side[k2] and cj:
            side[k2] = sorted(set(cj))
        atoms_if = side[k1] + side[k2]
        dg = sum(A.sigma[a] * bp.get(a, 0.0) for a in atoms_if)
        dga = sum(A.sigma[a] * bp.get(a, 0.0) for a in atoms_if if A.apolar[a])
        stab = dg + E_HBOND * nhb + E_SALT_BRIDGE * nsb + E_DISULFIDE * nss
        pv = p_value(dg, list(bp.values()), np.concatenate([surf[k1][0], surf[k2][0]]),
                     np.concatenate([surf[k1][1], surf[k2][1]]))
        # residues (both sides): isolated ASA of the whole residue, its buried area and solvation energy
        res_rows = []
        nres = {}
        for s_, k in ((1, k1), (2, k2)):
            rr = sorted({int(A.res_of[a]) for a in side[k]})
            nres[s_] = len(rr)
            mine = mol == k
            for r in rr:
                ids = np.flatnonzero((A.res_of == r) & mine)
                b = np.array([bp.get(int(a), 0.0) for a in ids])
                res_rows.append(dict(side=s_, chain=str(A.rchain[r]), seq=str(A.rseq[r]), name=str(A.rname[r]),
                                     key=str(rkey[ids[0]]), asa=float(S["asa_alone"][ids].sum()),
                                     bsa=float(b.sum()), dg=float((A.sigma[ids] * b).sum())))
        # interaction classes, per atom pair and per residue pair
        hbset = {(min(a, b), max(a, b)) for a, b, f in zip(ci, cj, fl) if "hbond" in f}
        # rings of the residues in contact only (no other is asked for), from the two molecules' atoms as before
        rkeys = {(A.chain[a], A.seq[a], A.res[a]) for a in ci + cj if A.res[a] in RING_GROUPS}
        rings = _Rings(A, [a for rk in sorted(rkeys) for a in ring_atoms.get(rk, ()) if mol[a] == k1 or mol[a] == k2])
        cls = [classify_pair(A, rings, a, b, dd, (min(a, b), max(a, b)) in hbset) for a, b, dd in cc]
        pop = dict(Counter(cls))
        rp = {}
        for (a, b, dd), c_ in zip(cc, cls):
            ka, kb = (A.chain[a], A.seq[a], A.res[a]), (A.chain[b], A.seq[b], A.res[b])
            key = (ka, kb)
            e = rp.get(key)
            if e is None:
                e = rp[key] = dict(r1=str(rkey[a]), r2=str(rkey[b]), d=dd, n=0, counts=Counter())
            e["d"] = min(e["d"], dd)
            e["n"] += 1
            e["counts"][c_] += 1
        cmap = []
        for e in rp.values():
            cnt = dict(e["counts"])
            spec = {k: v for k, v in cnt.items() if k not in _GENERIC}
            dom = (max(spec.items(), key=lambda kv: kv[1])[0] if spec else
                   next((k for k in ("weak_hbond", "apolar_vdw", "polar_vdw", "clash", "proximal") if k in cnt), "proximal"))
            cmap.append(dict(r1=e["r1"], r2=e["r2"], min_d=round(e["d"], 3), n=e["n"], dominant=dom, counts=cnt))
        blist = []
        for (a, b, dd), f, c_ in zip(cc, fl, cls):
            kinds = [k for k in ("hbond", "salt_bridge", "disulfide") if k in f]
            if c_ in ("pi_pi", "cation_pi", "ch_pi", "halogen_bond", "metal_mediated", "apolar_vdw"):
                kinds.append(c_)
            for kind in kinds:
                blist.append(dict(kind=kind, a1=int(a), a2=int(b), r1=str(rkey[a]), r2=str(rkey[b]),
                                  n1=str(A.name[a]), n2=str(A.name[b]), d=round(dd, 3)))
        L1, L2 = A.molecules[k1]["label"], A.molecules[k2]["label"]
        out.append(dict(m1=k1, m2=k2, label=f"{L1} – {L2}" if "+" in L1 + L2 else f"{L1} + {L2}", labels=[L1, L2],   # (joined chains: H+L – A)
                        kinds=[A.molecules[k1]["kind"], A.molecules[k2]["kind"]], area=area, dg=dg, dg_apolar=dga,
                        dg_polar=dg - dga, stab=stab, p_value=pv, css=css(dg, area), n_res1=nres[1], n_res2=nres[2],
                        n_atoms1=len(side[k1]), n_atoms2=len(side[k2]), n_hbonds=nhb, n_salt_bridges=nsb,
                        n_disulfides=nss, n_contacts=len(cc), n_hydrophobic=pop.get("apolar_vdw", 0),
                        n_pi=pop.get("pi_pi", 0) + pop.get("cation_pi", 0) + pop.get("ch_pi", 0),
                        population=pop, residues=res_rows, bonds=blist, contact_map=cmap,
                        _bsa=bp))
    t["interfaces_s"] = time.perf_counter() - t1
    out.sort(key=lambda f: -f["area"])
    # per residue over all interfaces: buried area and the interfaces it takes part in
    per_res = {}
    for n_, f in enumerate(out, 1):
        f["id"] = n_
        for r in f["residues"]:
            e = per_res.setdefault(r["key"], dict(key=r["key"], chain=r["chain"], seq=r["seq"], name=r["name"],
                                                  asa=r["asa"], bsa=0.0, interfaces=[]))
            e["bsa"] += r["bsa"]
            e["interfaces"].append(n_)
    asa_mol = [float(S["asa_alone"][mol == k].sum()) for k in range(nm)]
    for k, mm in enumerate(A.molecules):
        mm["asa"] = asa_mol[k]
        mm["n_atoms"] = int((mol == k).sum())
        mm["n_res"] = int(len(np.unique(A.res_of[mol == k])))
    t["seconds"] = time.perf_counter() - t0
    if log:
        log(f"[interfaces] {A.n:,} atoms, {nm} molecules, {len(out)} interfaces: surface {t['surface_s']:.1f} s, "
            f"interfaces {t['interfaces_s']:.1f} s")
    return dict(atoms=A.n, heavy_atoms=int((mol >= 0).sum()), molecules=A.molecules, interfaces=out,
                residues=sorted(per_res.values(), key=lambda e: -e["bsa"]),
                asa_complex=float(S["asa_all"].sum()), asa_isolated=float(sum(asa_mol)),
                bsa_total=float(sum(asa_mol) - S["asa_all"].sum()), timing=t, _atoms=A, _surf=S)
