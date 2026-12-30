# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Celeris's own restraints for the standard amino acids, MSE, SEP, the RNA nucleotides A / C / G / U, PSU and 2MG, the
ligands AMP, ADP and BCL, the detergents / lipids / heme of LIPIDS_OWN, the polymer link blocks and the modifications
(celeris/restraint_data/monomers.json.gz),
measured from PDB entries; no restraint library is read.

    python scripts/make_monomer_restraints.py query   --work W [--append]   # W/entries.txt: the reference sets (RCSB search)
    (after a query, give fetch / measure / write --fresh to read W/entries.txt instead of the pinned list)
    python scripts/make_monomer_restraints.py fetch   --work W          # W/pdb/<id>.cif.gz and W/ccd/<code>.cif (PDBj)
    python scripts/make_monomer_restraints.py measure --work W [--procs N]   # W/measures.npz: every term in every residue
    python scripts/make_monomer_restraints.py write   --work W [--write]     # the entries; --write: into the library

`query` writes the sets as they are on the day; `fetch` and `measure` read the pinned list
celeris/restraint_data/monomer_entries.txt.gz (copied there by `write --write`), so a rebuild reads the same entries.
`query --append` keeps the pinned list and adds the sets it lacks (2mg / amp / adp / bcl were added so).

Reproducibility: nothing is random (no seeds; files are measured in sorted entry order, every value is rounded when
written). SOURCES.json "celeris_monomers" records the CCD files' SHA-256, one SHA-256 over the PDB files measured
(`pdb_sha256`: each file's uncompressed SHA-256, in entry order; W/files.json lists them), the newest revision date
among them, and the Python / NumPy / gemmi versions of the build; monomer_revisions.txt.gz holds each entry's revision
(`fetch` reads the current files; the wwPDB versioned archive keeps the latest minor revision of each major version,
so an entry revised since may not be recoverable byte for byte: the digest says whether the files are the same).
`measure` says when the fetched files differ from the recorded digest; `write` refuses measurements made on another
entry list, other CCD files or another set of PDB files than W/files.json names. The same files give the same entries
byte for byte (checked with another NumPy version).

Sources, all CC0 1.0 (wwPDB):
- the PDB Chemical Component Dictionary (CCD; per-component files, their dates and SHA-256 recorded in SOURCES.json):
  atom names, elements, bonds and bond orders, aromatic flags, stereo configuration and ideal coordinates. Topology,
  chirality and planes come from it; nothing else.
- PDB entries (the sets below): every target value and spread (bonds, angles, planes, torsions, link and modification
  terms) is measured in them (the peptide's omega target is 180 / 0 deg, its sigma measured). Robust statistics per
  term: values beyond 4 robust sd (1.4826 MAD) of the median are left out, the target is the mean of the rest and its
  sd the sigma, with floors (BOND_FLOOR, ANGLE_FLOOR, PLANE_FLOOR, TORSION_FLOOR); a plane's sigma is the pooled rms
  out-of-plane distance of the planes whose own rms is not an outlier (plane_rms); a torsion's period is three-fold
  about a bond between tetrahedral atoms, two-fold for a symmetric group, one-fold for BCL's phytyl C2=C3 (E), else the
  best-supported (torsion_period); WIDE residues' torsion sigmas are widened like their bonds (before the floor).
  Bond, angle and plane sigmas are then SIGMA_SCALE x that (tuned on a development set of cryo-EM refinements; the RNA
  nucleotides' own terms SIGMA_SCALE_OF, 1.0).
  Residues with few entries or lower resolution (MSE, SEP, PSU, 2MG, BCL) get WIDEN x the measured sd and the WIDE_*
  floors. A bond or angle with fewer than MIN_N values takes the CCD's ideal-coordinate value with FALLBACK_BOND_S /
  FALLBACK_ANGLE_S, a plane with too few the sigma 0.02 A (listed in SOURCES.json "fallback"); a torsion with too few
  values or no concentrated distribution is left out ("dropped"). A residue's own terms are
  counted once (in its own set before the protein set); chain neighbours are pairs in one chain and entity whose link
  atoms are bonded.
- hydrogens: riding lengths are the electron-cloud X-H lengths celeris/modelh.py uses (ECLOUD, Reduce's, Deis et al.
  2013; NH3+ 0.89 A as restraints.NH3_D); their names are the CCD's, put where Reduce places them
  (REDUCE_H_NAMES).

Sets (X-ray entries; one representative per 30 % sequence-identity cluster for proteins):
    protein   protein entities >= 50 residues, resolution <= 1.0 A, R-free <= 0.20: the 20 amino acids, peptide
              links, the C-terminal carboxylate, disulfides
    mse / sep entities with MSE (<= 1.2 A) / SEP (<= 1.5 A): those residues' own terms
    psu       entities with PSU (<= 2.5 A; the first PSU_MAX_ENTRIES entries by resolution)
    2mg       entities with 2MG (<= 3.0 A, first 40 entries); the RNA set's 2MG count too
    dna / rna DNA <= 1.2 A, RNA <= 1.5 A: phosphodiester links (p for DNA, rna3p / rna2p by the 5' sugar's pucker), the
              sugar-pucker modifications (pucker by delta, as restraints.build reads it); the RNA set also the A / C /
              G / U entries (a 5'-terminal phosphate, with OP3, is left out of the phosphate terms)
    amp / adp entries with the ligand AMP / ADP (<= 1.5 A, R-free <= 0.25, first 100 by resolution); free ligands keep
              the CCD's whole molecule, phosphates without their acidic hydrogens
    bcl       entries with BCL (bacteriochlorophyll a; <= 2.5 A, first 40)
    dmu lda d10 dd9 c8e bng htg 6ou pgw hem
              entries with that detergent / lipid / heme (LIPIDS_OWN; <= 1.5 - 3.0 A, B <= 35 - 80, R-free <= 0.30, the
              first 40 - 100 by resolution); a lipid's alkene also gets its cis / trans torsion (alkene_torsions, one well).
              Added with `query --append`, then `fetch / measure / write --sets dmu,lda,...`: only those sets' entries are
              fetched and measured, and `write --write` adds their codes and leaves every other entry, the links and the
              modifications as they are.
    glycan    entries with a branched (oligosaccharide) entity <= 1.5 A (first GLYCAN_MAX_ENTRIES): glycosidic bonds
              by kind (aldose C1 / sialic-acid C2 - sugar O, Asn N-links, Ser / Thr O-links; celeris/glycans.py
              LINK_BOND)
Atoms used: no alternate location, occupancy >= 0.99, B <= the set's B_MAX; hydrogens never.

Comparison only, never a source: Engh & Huber 1991 / 2001 for the protein backbone and the peptide link, the 1996
nucleic-acid standards (Parkinson et al. 1996, Gelbin et al. 1996) for the phosphodiester and the sugars: `write`
prints the differences (LITERATURE has the references).

The entries, links and modifications written are our own work, under the Celeris licence.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "celeris", "restraint_data")
PINNED = os.path.join(DATA, "monomer_entries.txt.gz")

AMINO = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
PURINES, PYRIMIDINES = ("A", "G", "DA", "DG"), ("C", "U", "DC", "DT")
RNA, DNA = ("A", "C", "G", "U"), ("DA", "DC", "DG", "DT")
# detergents, lipids and the heme most often seen in membrane-protein cryo-EM entries (PDB entries holding each, all methods:
# DMU 177, LDA 265, D10 333, DD9 78, C8E 212, BNG 108, HTG 68, 6OU 87, PGW 98, HEM 6568, at the time of the search). LMN (52, one X-ray
# entry) and DGA (95) keep geostd's eLBOW entries: a CCD-ideal fallback would be worse than those.
LIPIDS_OWN = ("DMU", "LDA", "D10", "DD9", "C8E", "BNG", "HTG", "6OU", "PGW", "HEM")
LIGANDS_OWN = ("AMP", "ADP", "BCL") + LIPIDS_OWN  # free ligands: the CCD's whole molecule (no leaving atoms dropped)
OWN = AMINO + ["MSE", "SEP", "PSU"] + list(RNA) + ["2MG"] + list(LIGANDS_OWN)
PSU_MAX_ENTRIES, GLYCAN_MAX_ENTRIES = 40, 150

SETS = {
    "protein": dict(res=1.0, rfree=0.20, poly="Protein", min_len=50, cluster=True, b_max=25.0),
    "mse": dict(res=1.2, rfree=0.22, monomer="MSE", b_max=30.0),
    "sep": dict(res=1.5, rfree=0.25, monomer="SEP", b_max=35.0),
    "psu": dict(res=2.5, rfree=0.30, monomer="PSU", b_max=60.0, max_entries=PSU_MAX_ENTRIES),
    "dna": dict(res=1.2, poly="DNA", b_max=30.0),
    "rna": dict(res=1.5, poly="RNA", b_max=35.0),
    "glycan": dict(res=1.5, branched=True, b_max=35.0, max_entries=GLYCAN_MAX_ENTRIES),
    # added by query --append (the sets above stay as pinned)
    "2mg": dict(res=3.0, rfree=0.30, monomer="2MG", b_max=80.0, max_entries=40),
    "amp": dict(res=1.5, rfree=0.25, nonpolymer="AMP", b_max=35.0, max_entries=100),
    "adp": dict(res=1.5, rfree=0.25, nonpolymer="ADP", b_max=35.0, max_entries=100),
    "bcl": dict(res=2.5, rfree=0.30, nonpolymer="BCL", b_max=30.0, max_entries=40),
    # added by query --append: detergent / lipid / heme ligands; B limits looser than the nucleotides' (the
    # alkyl tails of a bound detergent sit at B 40 - 60 even in a 2 A entry), the entry lists the first by resolution
    **{k.lower(): dict(res=res, rfree=0.30, nonpolymer=k, b_max=bm, max_entries=mx) for k, res, bm, mx in (
        ("DMU", 2.5, 60.0, 60), ("LDA", 2.5, 60.0, 60), ("D10", 2.5, 60.0, 60),
        ("DD9", 3.0, 60.0, 60), ("C8E", 2.5, 60.0, 60), ("BNG", 2.5, 60.0, 60), ("HTG", 3.0, 60.0, 60),
        ("6OU", 3.0, 80.0, 40), ("PGW", 3.0, 80.0, 40), ("HEM", 1.5, 35.0, 100))},
}
# which set measures which residue (the protein set's MSE / SEP count too, the RNA set's 2MG)
SET_OF = {**{a: ("protein",) for a in AMINO}, "MSE": ("mse", "protein"), "SEP": ("sep", "protein"), "PSU": ("psu",),
          **{a: ("rna",) for a in RNA}, "2MG": ("2mg", "rna"), "AMP": ("amp",), "ADP": ("adp",), "BCL": ("bcl",),
          **{k: (k.lower(),) for k in LIPIDS_OWN}}
WIDE = {"MSE", "SEP", "PSU", "2MG", "BCL", "6OU", "PGW"}       # few entries / lower resolution: WIDEN x the sd, the WIDE_* floors

BOND_FLOOR, ANGLE_FLOOR, PLANE_FLOOR, TORSION_FLOOR = 0.010, 0.8, 0.010, 15.0
# restraint sigma = SIGMA_SCALE x the measured sd (after the floors) for bonds, angles and planes. 1.0: at 1.5 the
# side-chain angles drifted 1 - 1.5 deg from their targets in refined models (SER / THR / ASN / CYS / aromatic CA-CB-CG;
# MolProbity side-chain angle rmsd 1.29 deg against Phenix's 0.91 on 13 held-out cases), and on the development maps
# (aldolase, TRPV1 half map 1 vs half map 2) a model at Phenix-level angles fitted the free half map better with 1.0
# (TRPV1 0.5743 at 0.90 deg vs 0.5538 at 0.87 deg with 1.5: the tighter library holds the geometry at a higher map
# weight); at the same map weight the two differ by < 0.004 in free FSC. Ramachandran favoured / rotamer outliers at the
# defaults 96.9 / 6.4 % vs 97.5 / 5.6 % (TRPV1), 98.0 / 0.7 vs 98.3 / 0.4 % (aldolase).
SIGMA_SCALE = 1.0
# the RNA nucleotides' own terms: 1.0 (kept apart for a SIGMA_SCALE other than 1). Their set is measured at 1.5 A with
# B <= 35, so its spread already holds more coordinate error than the 1.0 A protein set's; at 1.5 RNA drifted from the deposited model on the
# held-out RNA cases (two cases, 8 runs: RNA base RMSD 0.98 - 1.20 -> 1.15 - 1.56 A vs 1.0's 0.79 - 1.31; found on the
# held-out set - the development set's three RNA cases were neutral to it). The links and pucker modifications keep
# SIGMA_SCALE (measured in the same sets, benchmarked with it).
SIGMA_SCALE_OF = {c: 1.0 for c in ("A", "C", "G", "U")}
WIDEN, WIDE_BOND_FLOOR, WIDE_ANGLE_FLOOR, WIDE_PLANE_FLOOR = 1.5, 0.015, 1.5, 0.015
OMEGA_FLOOR, PUCKER_TORSION_FLOOR = 3.0, 5.0
CLIP = 4.0                     # robust sd from the median beyond which a value is left out
MIN_N = 20                     # fewer values: the term is left out (or, for a bond / angle, taken from the CCD ideal
FALLBACK_BOND_S, FALLBACK_ANGLE_S = 0.03, 3.0   # coordinates with these sigmas; listed in the build's record)
TORSION_MIN_R = 0.5            # a torsion is restrained only when its distribution concentrates (resultant length)
CIS_DEG = 30.0                 # |omega| below: cis
PUCKER_SPLIT = 115.0           # |delta| below: C3'-endo (rna3p), else C2'-endo (rna2p): restraints.build's rule

# torsions measured per residue (restraints.CHI for the amino acids, MSE as MET with SE)
EXTRA_TORSIONS = {
    "MSE": (("chi1", "N CA CB CG"), ("chi2", "CA CB CG SE"), ("chi3", "CB CG SE CE")),
    "SEP": (("chi1", "N CA CB OG"), ("chi2", "CA CB OG P"), ("chi3", "CB OG P O1P")),
    "PSU": (("beta", "P O5' C5' C4'"), ("gamma", "O5' C5' C4' C3'"), ("chi", "O4' C1' C5 C4")),
    # nucleotides: beta and gamma (three-fold, tetrahedral atoms) and chi (the glycosidic torsion; without it a base
    # turned about C1'-N in refinements at lower map weights, nothing else holding it: held-out RNA cases)
    **{c: (("beta", "P O5' C5' C4'"), ("gamma", "O5' C5' C4' C3'"),
           ("chi", "O4' C1' N9 C4" if c in PURINES + ("2MG", "AMP") else "O4' C1' N1 C2")) for c in list(RNA) + ["2MG", "AMP"]},
    "ADP": (("beta", "PA O5' C5' C4'"), ("gamma", "O5' C5' C4' C3'"), ("chi", "O4' C1' N9 C4")),
    "BCL": (("phytyl_c2c3", "C1 C2 C3 C5"),),
}
# hydrogen names: where the order hydrogens() derives from the CCD's ideal coordinates puts a name on the position Reduce
# gives another (prochiral CH2 pairs, methyl / NH3 rotors; modelh places them by Reduce's plans), the name Reduce uses.
# Calibrated on the 27 models of scripts/hydrogen_check.py's set: with it every hydrogen modelh places on these residues
# carries Reduce's name (432,228 of 432,237 matched within 0.5 A). Asn / Gln / Arg NH2 take their names from
# modelh.REDUCE_NH2, not from here.
REDUCE_H_NAMES = {("ALA", "HB1"): "HB2", ("ALA", "HB2"): "HB3", ("ALA", "HB3"): "HB1", ("ARG", "HB2"): "HB3",
    ("ARG", "HB3"): "HB2", ("ARG", "HG2"): "HG3", ("ARG", "HG3"): "HG2",
    ("ILE", "HG12"): "HG13", ("ILE", "HG13"): "HG12", ("ILE", "HG21"): "HG23",
    ("ILE", "HG22"): "HG21", ("ILE", "HG23"): "HG22", ("LEU", "HB2"): "HB3", ("LEU", "HB3"): "HB2",
    ("LEU", "HD21"): "HD22", ("LEU", "HD22"): "HD23", ("LEU", "HD23"): "HD21", ("LYS", "HZ1"): "HZ3",
    ("LYS", "HZ3"): "HZ1", ("MET", "HB2"): "HB3", ("MET", "HB3"): "HB2", ("MET", "HG2"): "HG3",
    ("MET", "HG3"): "HG2", ("VAL", "HG21"): "HG22", ("VAL", "HG22"): "HG23", ("VAL", "HG23"): "HG21"}
# torsions about a bond to a group with two-fold symmetry (the two O of a carboxylate, the ring's two sides): period 2
# whatever the fit prefers (a period-1 target would favour one naming of the equivalent atoms)
SYMMETRIC_PERIOD = {("ASP", "chi2"): 2, ("GLU", "chi3"): 2, ("PHE", "chi2"): 2, ("TYR", "chi2"): 2,
                    # not symmetric: BCL's phytyl C2=C3 is E in the CCD; one well, so the plane cannot flip it to Z
                    ("BCL", "phytyl_c2c3"): 1}
# hydrogens of the CCD's free-residue form that a residue in a chain does not carry (besides the leaving atoms)
DROP_H = {"ASP": {"HD2"}, "GLU": {"HE2"}, "SEP": {"HOP2", "HOP3"},
          **{c: {"HOP2", "HOP3", "HO3'"} for c in ["PSU"] + list(RNA) + ["2MG"]},
          # a free AMP / ADP: phosphates deprotonated (as at neutral pH)
          "AMP": {"HOP2", "HOP3"}, "ADP": {"HOA2", "HOB2", "HOB3"},
          # phosphates and propionates deprotonated
          "PGW": {"HO13"}, "6OU": {"H37"}, "HEM": {"H2A", "H2D"}}
# the 5' phosphate's leaving atom of a nucleotide is OP3; the chain form keeps P, OP1, OP2
DROP_HEAVY = {c: {"OP3"} for c in ["PSU"] + list(RNA) + ["2MG"]}
PHOSPHATE_P = ("P", "OP1", "OP2")

PEPTIDE_LINKS = ("TRANS", "PTRANS", "CIS", "PCIS")
PUCKER_MODS = ("rna3p", "rna2p")
SUGAR_RING = (("C1'", "C2'"), ("C2'", "C3'"), ("C3'", "C4'"), ("C4'", "O4'"), ("O4'", "C1'"))
SUGAR_BONDS = SUGAR_RING + (("C3'", "O3'"), ("C2'", "O2'"), ("C4'", "C5'"))
SUGAR_ANGLES = (("C1'", "C2'", "C3'"), ("C2'", "C3'", "C4'"), ("C3'", "C4'", "O4'"), ("C4'", "O4'", "C1'"),
                ("O4'", "C1'", "C2'"), ("C2'", "C3'", "O3'"), ("C4'", "C3'", "O3'"), ("C3'", "C4'", "C5'"),
                ("O4'", "C4'", "C5'"), ("C1'", "C2'", "O2'"), ("C3'", "C2'", "O2'"))
SUGAR_TORSIONS = (("delta", "C5' C4' C3' O3'"), ("nu0", "C4' O4' C1' C2'"), ("nu1", "O4' C1' C2' C3'"),
                  ("nu2", "C1' C2' C3' C4'"), ("nu3", "C2' C3' C4' O4'"), ("nu4", "C3' C4' O4' C1'"))
GLYCOSIDIC = {"pur": (("bond", "C1' N9"), ("angle", "O4' C1' N9"), ("angle", "C2' C1' N9"), ("angle", "C1' N9 C4"),
                      ("angle", "C1' N9 C8")),
              "pyr": (("bond", "C1' N1"), ("angle", "O4' C1' N1"), ("angle", "C2' C1' N1"), ("angle", "C1' N1 C2"),
                      ("angle", "C1' N1 C6"))}
# phosphodiester link terms: (comp, atom) of residue 1 (5') and 2 (3')
PHOS_LINK = (("bond", ((1, "O3'"), (2, "P"))), ("bond", ((2, "P"), (2, "OP1"))), ("bond", ((2, "P"), (2, "OP2"))),
             ("bond", ((2, "P"), (2, "O5'"))),
             ("angle", ((1, "C3'"), (1, "O3'"), (2, "P"))), ("angle", ((1, "O3'"), (2, "P"), (2, "O5'"))),
             ("angle", ((1, "O3'"), (2, "P"), (2, "OP1"))), ("angle", ((1, "O3'"), (2, "P"), (2, "OP2"))),
             ("angle", ((2, "O5'"), (2, "P"), (2, "OP1"))), ("angle", ((2, "O5'"), (2, "P"), (2, "OP2"))),
             ("angle", ((2, "OP1"), (2, "P"), (2, "OP2"))), ("angle", ((2, "P"), (2, "O5'"), (2, "C5'"))))
COO_TERMS = (("bond", "C O"), ("bond", "C OXT"), ("angle", "CA C O"), ("angle", "CA C OXT"), ("angle", "O C OXT"))
SUGARS = ("NAG", "NDG", "BMA", "MAN", "GAL", "GLA", "BGC", "GLC", "FUC", "FUL", "SIA", "SLB", "XYP", "XYS", "NGA", "A2G")


# --------------------------------------------------------------------------------------------- the sets
def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as f:
        return json.load(f)


def _term(attr, op, val):
    return {"type": "terminal", "service": "text", "parameters": {"attribute": attr, "operator": op, "value": val}}


def set_query(cfg: dict) -> dict:
    nodes = [_term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
             _term("rcsb_entry_info.resolution_combined", "less_or_equal", cfg["res"])]
    if cfg.get("rfree"):
        nodes.append(_term("refine.ls_R_factor_R_free", "less_or_equal", cfg["rfree"]))
    if cfg.get("poly"):
        nodes.append(_term("entity_poly.rcsb_entity_polymer_type", "exact_match", cfg["poly"]))
    if cfg.get("min_len"):
        nodes.append(_term("entity_poly.rcsb_sample_sequence_length", "greater_or_equal", cfg["min_len"]))
    if cfg.get("monomer"):
        nodes.append(_term("rcsb_polymer_entity_container_identifiers.chem_comp_monomers", "exact_match", cfg["monomer"]))
    if cfg.get("branched"):
        nodes.append(_term("rcsb_entry_info.branched_entity_count", "greater_or_equal", 1))
    if cfg.get("nonpolymer"):
        nodes.append(_term("rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id", "exact_match",
                           cfg["nonpolymer"]))
    opts = {"paginate": {"start": 0, "rows": 10000}, "results_content_type": ["experimental"],
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"},
                     {"sort_by": "rcsb_id", "direction": "asc"}]}
    rt = "entry" if cfg.get("branched") or cfg.get("nonpolymer") else "polymer_entity"
    if cfg.get("cluster"):
        opts.pop("sort")
        opts.update({"group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30,
                                  "ranking_criteria_type": {"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}},
                     "group_by_return_type": "representatives"})
    return {"query": {"type": "group", "logical_operator": "and", "nodes": nodes}, "return_type": rt, "request_options": opts}


def query(a):
    """W/entries.txt: 'set entry entity' per line (entity '-' for whole entries), the day's search results. --append:
    the pinned list as it is, plus the sets it does not hold yet (a set added later leaves the others' entries alone)."""
    os.makedirs(a.work, exist_ok=True)
    lines = [f"# RCSB search API v2, {time.strftime('%Y-%m-%d')}; scripts/make_monomer_restraints.py SETS"]
    todo = list(SETS)
    if a.append:
        with gzip.open(PINNED, "rt") as f:
            old = [ln.rstrip("\n") for ln in f if ln.strip()]
        have = {ln.split()[0] for ln in old if not ln.startswith("#")}
        todo = [k for k in SETS if k not in have]
        lines = old + [f"# RCSB search API v2, {time.strftime('%Y-%m-%d')}: sets {' '.join(todo)} added"]
    for name in todo:
        cfg = SETS[name]
        ids, start = [], 0
        while True:
            q = set_query(cfg)
            q["request_options"]["paginate"]["start"] = start
            r = _post("https://search.rcsb.org/rcsbsearch/v2/query", q)
            got = [x["identifier"] for x in r.get("result_set", [])]
            ids += got
            if len(got) < 10000:
                break
            start += 10000
        entries = []
        for i in ids:
            e, ent = (i.split("_") + ["-"])[:2]
            entries.append((e.upper(), ent))
        if cfg.get("max_entries"):
            keep, seen = [], []
            for e, ent in entries:
                if e not in seen:
                    if len(seen) >= cfg["max_entries"]:
                        continue
                    seen.append(e)
                keep.append((e, ent))
            entries = keep
        lines += [f"{name} {e} {ent}" for e, ent in sorted(set(entries))]
        print(name, len(entries), "entities", len({e for e, _ in entries}), "entries", flush=True)
    with open(os.path.join(a.work, "entries.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def read_entries(path: str) -> list:
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [tuple(ln.split()) for ln in f if ln.strip() and not ln.startswith("#")]


def entries_digest(rows) -> str:
    """SHA-256 of the (set, entry, entity) rows measured: `write` refuses measurements of another list."""
    return hashlib.sha256("\n".join(" ".join(map(str, r)) for r in sorted(rows)).encode()).hexdigest()


ONLY: set | None = None       # --sets: only these sets are fetched, measured and written (the rest of the library as it is)


def rows_of(a) -> list:
    rows = read_entries(entries_file(a))
    return [r for r in rows if r[0] in ONLY] if ONLY else rows


def entries_file(a) -> str:
    w = os.path.join(a.work, "entries.txt")
    return PINNED if os.path.exists(PINNED) and not a.fresh else w


# --------------------------------------------------------------------------------------------- downloads (PDBj, one stream)
PDBJ = "https://data.pdbj.org/pub/pdb"


def _get(url: str, path: str, pause: float):
    if os.path.exists(path):
        return
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "celeris-restraint-build/1.0"})
        with urllib.request.urlopen(req, timeout=300) as f:
            data = f.read()
    except urllib.error.HTTPError as ex:
        if ex.code in (403, 429):
            raise SystemExit(f"{url}: HTTP {ex.code} - stopped (download etiquette: no retries)")
        raise
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    time.sleep(pause)


def fetch(a):
    rows = rows_of(a)
    os.makedirs(os.path.join(a.work, "pdb"), exist_ok=True)
    os.makedirs(os.path.join(a.work, "ccd"), exist_ok=True)
    for code in OWN + list(SUGARS):
        _get(f"{PDBJ}/refdata/chem_comp/{code[-1]}/{code}/{code}.cif", os.path.join(a.work, "ccd", f"{code}.cif"), a.pause)
    ids = sorted({e.lower() for _, e, _ in rows})
    bad = []
    for k, e in enumerate(ids):
        try:
            _get(f"{PDBJ}/data/structures/divided/mmCIF/{e[1:3]}/{e}.cif.gz", os.path.join(a.work, "pdb", f"{e}.cif.gz"), a.pause)
        except urllib.error.HTTPError as ex:
            bad.append((e, ex.code))
        if k % 200 == 0:
            print(f"{k}/{len(ids)}", flush=True)
    print("fetched", len(ids) - len(bad), "missing", bad)


# --------------------------------------------------------------------------------------------- the CCD
def ccd(path: str) -> dict:
    """One component: atoms (name, element, aromatic, stereo, leaving, ideal xyz), bonds (a, b, order, aromatic)."""
    import gemmi
    with open(path, "rb") as f:                  # one read: the hash is of the bytes parsed
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    b = gemmi.cif.read_string(raw.decode("utf-8")).sole_block()
    at = b.find("_chem_comp_atom.", ["atom_id", "type_symbol", "pdbx_aromatic_flag", "pdbx_stereo_config",
                                     "pdbx_leaving_atom_flag", "pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal",
                                     "pdbx_model_Cartn_z_ideal"])
    atoms = []
    for r in at:
        xyz = [float(r[k]) if r[k] not in ("?", ".") else math.nan for k in (5, 6, 7)]
        atoms.append(dict(name=gemmi.cif.as_string(r[0]), el=r[1].upper(), arom=r[2] == "Y", stereo=r[3],
                          leaving=r[4] == "Y", xyz=xyz))
    bonds = [(gemmi.cif.as_string(r[0]), gemmi.cif.as_string(r[1]), r[2].upper(), r[3] == "Y")
             for r in b.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"])]
    return dict(code=b.find_value("_chem_comp.id"), type=gemmi.cif.as_string(b.find_value("_chem_comp.type")),
                modified=b.find_value("_chem_comp.pdbx_modified_date"), sha256=sha, atoms=atoms, bonds=bonds)


def chain_form(c: dict) -> dict:
    """The residue as it sits in a chain: leaving atoms (OXT, HXT, the second N-terminal H; OP3 of a nucleotide) and the
    hydrogens a chain residue does not carry left out. Heavy atoms in the CCD's order."""
    code = c["code"]
    leaving = set() if code in LIGANDS_OWN else {a["name"] for a in c["atoms"] if a["leaving"]}
    drop = leaving | DROP_H.get(code, set()) | DROP_HEAVY.get(code, set())
    keep = [a for a in c["atoms"] if a["name"] not in drop]
    names = {a["name"] for a in keep}
    bonds = [b for b in c["bonds"] if b[0] in names and b[1] in names]
    # a hydrogen on a dropped heavy atom goes too
    hv = {a["name"] for a in keep if a["el"] not in ("H", "D")}
    hpar = {}
    for a1, a2, _, _ in bonds:
        for h, p in ((a1, a2), (a2, a1)):
            if h not in hv and p in hv:
                hpar[h] = p
    keep = [a for a in keep if a["name"] in hv or a["name"] in hpar]
    return dict(c, atoms=keep, bonds=[b for b in bonds if b[0] in hv | set(hpar) and b[1] in hv | set(hpar)], hpar=hpar)


def _graph(names, bonds):
    nb = {a: [] for a in names}
    for a, b, *_ in bonds:
        if a in nb and b in nb:
            nb[a].append(b)
            nb[b].append(a)
    return nb


def _ring_bonds(nb: dict) -> set:
    """Bonds in a ring (frozensets): those whose removal leaves their ends connected."""
    out = set()
    for u in nb:
        for v in nb[u]:
            if u < v:
                seen, front = {u}, [u]
                while front:
                    nxt = []
                    for p in front:
                        for q in nb[p]:
                            if q not in seen and not (p == u and q == v):
                                seen.add(q)
                                nxt.append(q)
                    front = nxt
                if v in seen:
                    out.add(frozenset((u, v)))
    return out


def topology(c: dict) -> dict:
    """Heavy atoms, bonds, angles, chiral centres (sign from the CCD's ideal coordinates in restraints' convention
    (x1 - c) . ((x2 - c) x (x3 - c))), planar groups and energy types of a chain-form component."""
    heavy = [a for a in c["atoms"] if a["el"] not in ("H", "D")]
    names = [a["name"] for a in heavy]
    ix = {n: i for i, n in enumerate(names)}
    el = {a["name"]: a["el"] for a in c["atoms"]}
    xyz = {a["name"]: np.asarray(a["xyz"], float) for a in c["atoms"]}
    hb = [(a, b, o, ar) for a, b, o, ar in c["bonds"] if a in ix and b in ix]
    bonds = sorted((min(ix[a], ix[b]), max(ix[a], ix[b])) for a, b, _, _ in hb)
    nb = _graph(names, hb)
    angles = sorted((min(ix[i], ix[k]), ix[j], max(ix[i], ix[k])) for j in names for p, i in enumerate(nb[j])
                    for k in nb[j][p + 1:])
    nh = {n: 0 for n in names}
    for h, p in c["hpar"].items():
        nh[p] += 1
    order = {}
    for a, b, o, ar in hb:
        order[frozenset((a, b))] = "AROM" if ar else o
    # chiral centres: the CCD's R / S atoms (3 heavy neighbours, in atom order)
    chir = []
    for a in heavy:
        if a["stereo"] not in ("R", "S"):
            continue
        n3 = sorted(nb[a["name"]], key=lambda q: ix[q])[:3]
        if len(n3) < 3:
            continue
        # a phosphate / sulfate P or S with two terminal oxygens (ADP's PA): those are equivalent by resonance and named
        # either way in the PDB, so the flag is not a hand
        if a["el"] in ("P", "S") and sum(el[q] == "O" and len(nb[q]) == 1 for q in nb[a["name"]]) >= 2:
            continue
        c0 = xyz[a["name"]]
        v = float(np.dot(xyz[n3[0]] - c0, np.cross(xyz[n3[1]] - c0, xyz[n3[2]] - c0)))
        chir.append([ix[a["name"]], ix[n3[0]], ix[n3[1]], ix[n3[2]], 1 if v > 0 else -1])
    # planar groups: atoms in a double or aromatic bond with a carbon or nitrogen, plus N / O / S singly bonded to such
    # an atom (amides, carboxylates, guanidinium, phenol O); joined through their bonds; plane = the group and every
    # heavy atom bonded to it; >= 4 atoms
    sp2 = set()
    for k, o in order.items():
        a, b = tuple(k)
        if o in ("DOUB", "AROM", "TRIP") and (el[a] in ("C", "N") or el[b] in ("C", "N")):
            sp2 |= {a, b}
    conj = set(sp2)
    for a in names:
        if a not in sp2 and el[a] in ("N", "O", "S") and any(q in sp2 and el[q] == "C" for q in nb[a]) and len(nb[a]) <= 3:
            conj.add(a)
    seen, planes = set(), []
    for a in names:
        if a in conj and a not in seen:
            grp, front = {a}, [a]
            while front:
                p = front.pop()
                for q in nb[p]:
                    if q in conj and q not in grp:
                        grp.add(q)
                        front.append(q)
            seen |= grp
            full = set(grp) | {q for p in grp for q in nb[p]}
            if len(full) >= 4:
                planes.append(sorted(ix[q] for q in full))
    # energy types (as celeris/ligandcif._etype: aromatic / sp2 / sp3 by element and hydrogen count)
    ring = _ring_bonds(nb)
    et = []
    for a in heavy:
        n, e, h = a["name"], a["el"], nh[a["name"]]
        bo = [order[frozenset((n, q))] for q in nb[n]]
        dbl = "DOUB" in bo or "AROM" in bo
        in_ring = any(frozenset((n, q)) in ring for q in nb[n])
        conj_ring = in_ring and (dbl or (e == "N" and n in conj))     # a conjugated ring (a pyrimidinone base) as aromatic
        arom = a["arom"] or "AROM" in bo or conj_ring
        in5 = _in_ring(n, nb, ring, 5)
        if e == "C":
            t = (("CR15" if h else "CR5") if in5 else ("CR16" if h else "CR6")) if arom else \
                ({0: "C", 1: "C1", 2: "C2"}.get(h, "C2") if dbl else "CSP" if "TRIP" in bo else {0: "CT", 1: "CH1", 2: "CH2"}.get(h, "CH3"))
        elif e == "N":
            amide = any(el[q] == "C" and any(order[frozenset((q, r))] in ("DOUB", "AROM") for r in nb[q]) for q in nb[n])
            if arom:
                t = ("NR15" if h else "NRD5") if in5 else ("NR16" if h else "NRD6")
            elif dbl or amide or c["type"].upper().endswith("PEPTIDE LINKING") and n == "N":
                t = {0: "N", 1: "NH1", 2: "NH2"}.get(h, "NH2")
            else:
                t = {0: "NT", 1: "NT1", 2: "NT2"}.get(h, "NT3")
        elif e == "O":
            t = "O" if ("DOUB" in bo or (len(nb[n]) == 1 and h == 0)) else ("OH1" if h else "O2")
        elif e == "S":
            t = "SH1" if h else ("S2" if len(nb[n]) <= 2 else "S")
        else:
            t = e
        et.append(t)
    return dict(names=names, ix=ix, el=[el[n] for n in names], bonds=bonds, angles=angles, chir=chir, planes=planes,
                et=et, nb=nb, ring=ring, xyz=xyz, order=order)


def _in_ring(a, nb, ring, size) -> bool:
    """a in a ring of this size (shortest cycle through one of its ring bonds)."""
    for q in nb[a]:
        if frozenset((a, q)) not in ring:
            continue
        prev, front = {q: None}, [q]
        for _ in range(size):
            nxt = []
            for p in front:
                for r in nb[p]:
                    if r not in prev and not (p == q and r == a):
                        prev[r] = p
                        nxt.append(r)
            front = nxt
        if a in prev:
            path, p = 0, a
            while p is not None:
                path += 1
                p = prev[p]
            if path == size:
                return True
    return False


def group_of(ctype: str) -> str:
    t = ctype.upper()
    return {"L-PEPTIDE LINKING": "L-peptide", "PEPTIDE LINKING": "peptide", "RNA LINKING": "RNA",
            "DNA LINKING": "DNA"}.get(t, "ligand")


# --------------------------------------------------------------------------------------------- geometry
def _dist(p, q):
    return float(np.linalg.norm(p - q))


def _angle(p, q, r):
    u, v = p - q, r - q
    return math.degrees(math.atan2(np.linalg.norm(np.cross(u, v)), float(np.dot(u, v))))


def _dih(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / max(np.linalg.norm(b1), 1e-9)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w))))


def _plane_dev(P: np.ndarray) -> np.ndarray:
    c = P - P.mean(0)
    w, v = np.linalg.eigh(c.T @ c)
    return c @ v[:, 0]


# --------------------------------------------------------------------------------------------- measuring
def read_pdb(path: str) -> tuple:
    """(structure, [entry, SHA-256, revision, date]) of one PDB file, both from one read of its bytes."""
    import gemmi
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rb") as f:
        raw = f.read()
    b = gemmi.cif.read_string(raw.decode("utf-8", "replace")).sole_block()
    t = b.find("_pdbx_audit_revision_history.", ["major_revision", "minor_revision", "revision_date"])
    rev = max(((int(r[0]), int(r[1]), gemmi.cif.as_string(r[2])) for r in t), default=(0, 0, ""))
    meta = [os.path.basename(path).split(".")[0].upper(), hashlib.sha256(raw).hexdigest(), f"{rev[0]}.{rev[1]}", rev[2]]
    st = gemmi.make_structure_from_block(b)
    st.merge_chain_parts()
    st.setup_entities()
    return st, meta


def _residues(st, b_max: float):
    """(chain, residue name, {atom: xyz}, seqid, entity) of every polymer residue of the first model, atoms without
    alternates, occupancy >= 0.99, B <= b_max; at["_all"]: every heavy atom's name, before those filters."""
    out = []
    for ch in st[0]:
        for r in ch:
            at = {"_all": frozenset(a.name for a in r if a.element.name not in ("H", "D"))}
            for a in r:
                if a.altloc != "\0" or a.occ < 0.99 or a.b_iso > b_max or a.element.name in ("H", "D"):
                    continue
                at[a.name] = np.array(a.pos.tolist())
            out.append((ch.name, r.name, at, f"{r.seqid.num}{r.seqid.icode.strip()}", r.entity_id, r.het_flag))
    return out


def files_digest(meta: list) -> str:
    """One SHA-256 over the files' own SHA-256, in entry order."""
    return hashlib.sha256("\n".join(f"{e} {s}" for e, s, *_ in sorted(meta)).encode()).hexdigest()


def _residue_terms(code: str, top: dict, tors: list) -> list:
    """(key, kind, atom names) of every term of a monomer."""
    n = top["names"]
    out = [(f"{code}|b|{n[i]}|{n[j]}", "bond", (n[i], n[j])) for i, j in top["bonds"]]
    out += [(f"{code}|a|{n[i]}|{n[j]}|{n[k]}", "angle", (n[i], n[j], n[k])) for i, j, k in top["angles"]]
    out += [(f"{code}|t|{nm}|{q}", "tors", tuple(q.split())) for nm, q in tors]
    out += [(f"{code}|p|{k}", "plane", tuple(n[i] for i in g)) for k, g in enumerate(top["planes"])]
    out += [(f"{code}|c|{n[c]}", "chir", (n[c], n[i], n[j], n[k])) for c, i, j, k, _ in top["chir"]]
    return out


def _value(kind, P):
    if kind == "bond":
        return [_dist(*P)]
    if kind == "angle":
        return [_angle(*P)]
    if kind == "tors":
        return [_dih(*P)]
    if kind == "chir":
        c = P[0]
        return [float(np.dot(P[1] - c, np.cross(P[2] - c, P[3] - c)))]
    return list(_plane_dev(np.asarray(P)))


def torsion_defs(code: str, top: dict) -> list:
    from celeris import restraints as rs
    if code in EXTRA_TORSIONS:
        q = list(EXTRA_TORSIONS[code])
    else:
        q = [(f"chi{k + 1}", s) for k, s in enumerate(rs.CHI.get(code, ()))]
    if code in LIPIDS_OWN:
        q += alkene_torsions(top)
    # never across a ring bond (the ring's closure holds those: a proline pucker is two-fold about +-30 deg)
    return [(nm, s) for nm, s in q if frozenset(s.split()[1:3]) not in top["ring"]]


def alkene_torsions(top: dict) -> list:
    """One torsion (name db_<C1>_<C2>) for each C=C double bond outside a ring that has a substituent on both carbons:
    the E / Z form of a lipid's alkene (the plane of its atoms does not tell them apart); measured, one well."""
    out = []
    n, nb = top["names"], top["nb"]
    for k, o in top["order"].items():
        a, b = sorted(k, key=lambda x: top["ix"][x])
        if o != "DOUB" or top["el"][top["ix"][a]] != "C" or top["el"][top["ix"][b]] != "C" or k in top["ring"]:
            continue
        sa = sorted((x for x in nb[a] if x != b), key=lambda x: top["ix"][x])
        sb = sorted((x for x in nb[b] if x != a), key=lambda x: top["ix"][x])
        if sa and sb:
            out.append((f"db_{a}_{b}", f"{sa[0]} {a} {b} {sb[0]}"))
    return out


def measure_file(args) -> dict:
    path, sets, entities, tops = args
    vals: dict = {}

    def add(k, v):
        vals.setdefault(k, []).extend(v)
    b_max = max(SETS[s]["b_max"] for s in sets)
    try:
        st, meta = read_pdb(path)
        res = _residues(st, b_max)
    except Exception as ex:                 # an unreadable file: nothing from it
        return {"_error": [f"{os.path.basename(path)}: {ex!r}"]}
    vals["_meta"] = [meta]
    per = {s: SETS[s]["b_max"] for s in sets}
    first_chain = {}
    for ch, name, at, num, ent, het in res:
        first_chain.setdefault(ent, ch)

    def ok_entity(ent, ch, s):
        if s == "glycan":
            return True
        e = entities.get(s)
        if e is None:
            return False
        if "-" in e:
            return True
        if ent not in e:
            return False
        return s != "protein" or first_chain.get(ent) == ch     # one chain per protein cluster representative

    seen = set()     # (chain, residue, name): its own terms are counted once, in its own set (MSE / SEP / PSU) before protein
    for s in sorted(sets, key=lambda q: (q == "protein", q)):
        bm = per[s]
        res_s = _residues(st, bm) if bm < b_max else res      # stricter set: its own B limit
        rows = [(ch, nm, at, num, ent) for ch, nm, at, num, ent, het in res_s if ok_entity(ent, ch, s)]
        # residues
        for ch, nm, at, num, ent in rows:
            if nm in tops and s in SET_OF.get(nm, ()) and (ch, num, nm) not in seen:
                seen.add((ch, num, nm))
                # a 5'-terminal phosphate (OP3 present) is not the chain form's: its P / OP terms are left out
                skip = PHOSPHATE_P if any(d in at["_all"] for d in DROP_HEAVY.get(nm, ())) else ()
                for k, kind, names in tops[nm]["terms"]:
                    if all(a in at for a in names) and not any(a in skip for a in names):
                        add(k, _value(kind, [at[a] for a in names]))
        # chain neighbours
        for (c1, n1, a1, u1, e1), (c2, n2, a2, u2, e2) in zip(rows[:-1], rows[1:]):
            if c1 != c2 or e1 != e2:       # (and the link's bond length below: a covalent neighbour in one polymer)
                continue
            if s == "protein" and n1 in AMINO + ["MSE"] and n2 in AMINO + ["MSE"]:     # (the MSE set: MSE's own terms only)
                _peptide(a1, a2, n2, add)
            if s in ("dna", "rna") and n1 in RNA + DNA and n2 in RNA + DNA:
                _phosphodiester(a1, a2, n1, add)
        if s == "protein":
            for ch, nm, at, num, ent in rows:
                if nm in AMINO and "OXT" in at:
                    for kind, q in COO_TERMS:
                        names = q.split()
                        if all(a in at for a in names):
                            add(f"COO|{kind[0]}|{q}", _value(kind, [at[a] for a in names]))
            _disulfides(rows, res_s, add)
        if s in ("dna", "rna"):
            for ch, nm, at, num, ent in rows:
                if nm in RNA + DNA:
                    _sugar(at, nm, add)
        if s == "glycan":
            _glycans(res, add)
    return vals


def _peptide(a1, a2, n2, add):
    need = ("CA", "C", "O")
    if not all(k in a1 for k in need) or not all(k in a2 for k in ("N", "CA")):
        return
    if _dist(a1["C"], a2["N"]) > 1.5:
        return
    w = _dih(a1["CA"], a1["C"], a2["N"], a2["CA"])
    pro = n2 == "PRO"
    if CIS_DEG <= abs(w) <= 180.0 - CIS_DEG:      # a twisted peptide: in neither sample
        return
    if pro and "CD" not in a2:                    # Pro's six-atom plane and C-N-CD need CD
        return
    lk = ("PCIS" if pro else "CIS") if abs(w) < CIS_DEG else ("PTRANS" if pro else "TRANS")
    add(f"{lk}|b|C|N", [_dist(a1["C"], a2["N"])])
    add(f"{lk}|a|CA|C|N", [_angle(a1["CA"], a1["C"], a2["N"])])
    add(f"{lk}|a|O|C|N", [_angle(a1["O"], a1["C"], a2["N"])])
    add(f"{lk}|a|C|N|CA", [_angle(a1["C"], a2["N"], a2["CA"])])
    add(f"{lk}|t|omega", [w])
    pl = [a1["CA"], a1["C"], a1["O"], a2["N"], a2["CA"]]
    if pro:
        add(f"{lk}|a|C|N|CD", [_angle(a1["C"], a2["N"], a2["CD"])])
        pl.append(a2["CD"])
    add(f"{lk}|p|plane", list(_plane_dev(np.asarray(pl))))


def _pucker(at) -> str | None:
    if not all(k in at for k in ("C5'", "C4'", "C3'", "O3'")):
        return None
    d = _dih(at["C5'"], at["C4'"], at["C3'"], at["O3'"])
    return "rna3p" if abs(d) < PUCKER_SPLIT else "rna2p"


def _phosphodiester(a1, a2, n1, add):
    if "O3'" not in a1 or "P" not in a2 or _dist(a1["O3'"], a2["P"]) > 1.8:
        return
    lk = "p" if n1 in DNA else _pucker(a1)
    if lk is None:
        return
    for kind, q in PHOS_LINK:
        P = [(a1 if c == 1 else a2).get(n) for c, n in q]
        if all(p is not None for p in P):
            add(f"{lk}|{kind[0]}|" + "|".join(f"{c}{n}" for c, n in q), _value(kind, P))


def _sugar(at, nm, add):
    pk = _pucker(at)
    if pk is None:
        return
    base = "pur" if nm in PURINES else "pyr"
    for q in SUGAR_BONDS:
        if all(a in at for a in q):
            v = [_dist(at[q[0]], at[q[1]])]
            add(f"{pk}|b|{q[0]}|{q[1]}", v)
            add(f"{pk}_{base}|b|{q[0]}|{q[1]}", v)
    for q in SUGAR_ANGLES:
        if all(a in at for a in q):
            v = [_angle(*[at[a] for a in q])]
            add(f"{pk}|a|{'|'.join(q)}", v)
            add(f"{pk}_{base}|a|{'|'.join(q)}", v)
    for nmt, q in SUGAR_TORSIONS:
        names = q.split()
        if all(a in at for a in names):
            add(f"{pk}|t|{nmt}|{q}", [_dih(*[at[a] for a in names])])
    for kind, q in GLYCOSIDIC[base]:
        names = q.split()
        if all(a in at for a in names):
            add(f"{pk}_{base}|{kind[0]}|{'|'.join(names)}", _value(kind, [at[a] for a in names]))


def _disulfides(rows, res_all, add):
    """Disulfides with at least one Cys in the set's rows (the cluster representative's chain), the partner in any
    chain of the file (inter-chain bonds too); each bond once."""
    def cys(rr):
        return [((r[0], r[3]), r[2]["CB"], r[2]["SG"]) for r in rr if r[1] == "CYS" and "SG" in r[2] and "CB" in r[2]]
    mine, every = cys(rows), cys(res_all)
    done = set()
    for k1, b1, s1 in mine:
        for k2, b2, s2 in every:
            pair = frozenset((k1, k2))
            if k1 == k2 or pair in done:
                continue
            if _dist(s1, s2) < 2.3:
                done.add(pair)
                add("SS|b|SG|SG", [_dist(s1, s2)])
                add("SS|a|CB|SG|SG", [_angle(b1, s1, s2), _angle(b2, s2, s1)])
                add("SS|t|CB|SG|SG|CB", [_dih(b1, s1, s2, b2)])


ANOMERIC = {"SIA": "C2", "SLB": "C2"}          # the anomeric carbon of a ketose (sialic acids); C1 otherwise
O_LINK = {"SER": ("OG", "CB"), "THR": ("OG1", "CB")}


def _glycans(res, add):
    """Glycosidic bonds of the sugars of a file, by the bond's chemistry: anomeric C - O of another sugar (C1 of an
    aldose 'GLY|b|C1|O', C2 of a sialic acid 'GLY|b|C2|O'), Asn N-links (C1 - ND2) and Ser / Thr O-links (C1 - OG /
    OG1), each with the angle at the parent atom. The partner is the nearest atom of one of these kinds within 1.7 A
    (another residue's atom of any other kind is not a partner)."""
    sug = [(nm, at, ANOMERIC.get(nm, "C1")) for ch, nm, at, num, ent, het in res if nm in SUGARS and ANOMERIC.get(nm, "C1") in at]
    oth = [(nm, at) for ch, nm, at, num, ent, het in res]
    for nm, at, an in sug:
        c = at[an]
        best = None
        for nm2, at2 in oth:
            if at2 is at:
                continue
            for k, p in at2.items():
                ok = (nm2 in SUGARS and k[0] == "O") or (nm2 == "ASN" and k == "ND2") or O_LINK.get(nm2, ("",))[0] == k
                if not ok:
                    continue
                d = _dist(c, p)
                if d < 1.7 and (best is None or d < best[0]):
                    best = (d, nm2, k, at2)
        if best is None:
            continue
        d, nm2, k, at2 = best
        if nm2 == "ASN":
            add("GLY|b|C1|ND2", [d])
            if "CG" in at2:
                add("GLY|a|CG|ND2|C1", [_angle(at2["CG"], at2["ND2"], c)])
        elif nm2 in O_LINK:
            add(f"GLY|b|{an}|OG", [d])
            if O_LINK[nm2][1] in at2:
                add(f"GLY|a|CB|OG|{an}", [_angle(at2[O_LINK[nm2][1]], at2[k], c)])
        else:
            cpar = "C" + k[1:]
            add(f"GLY|b|{an}|O", [d])
            if cpar in at2:
                add(f"GLY|a|C|O|{an}", [_angle(at2[cpar], at2[k], c)])


def measure(a):
    import multiprocessing as mp
    for f in ("measures.npz", "files.json"):        # nothing of an earlier run survives a failed one
        if os.path.exists(os.path.join(a.work, f)):
            os.remove(os.path.join(a.work, f))
    rows = rows_of(a)
    per: dict = {}
    for s, e, ent in rows:
        per.setdefault(e.lower(), {}).setdefault(s, set()).add(ent)
    tops, ccd_sha = {}, {}
    for code in OWN:
        c = chain_form(ccd(os.path.join(a.work, "ccd", f"{code}.cif")))
        top = topology(c)
        tops[code] = dict(terms=_residue_terms(code, top, torsion_defs(code, top)))
        ccd_sha[code] = c["sha256"]
    jobs, missing = [], []
    for e, ss in sorted(per.items()):
        p = os.path.join(a.work, "pdb", f"{e}.cif.gz")
        if os.path.exists(p):
            jobs.append((p, tuple(sorted(ss)), {k: sorted(v) for k, v in ss.items()}, tops))
        else:
            missing.append(e)
    if missing:
        raise SystemExit(f"{len(missing)} entries of the list not fetched (run fetch): {' '.join(missing[:20])}")
    vals: dict = {}
    errors, meta = [], []
    with mp.Pool(a.procs) as pool:
        for k, v in enumerate(pool.imap(measure_file, jobs, chunksize=4)):     # (entry order: the arrays are reproducible)
            for key, x in v.items():
                if key == "_error":
                    errors += x
                elif key == "_meta":
                    meta += x
                else:
                    vals.setdefault(key, []).extend(x)
            if k % 200 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} entries unreadable (fetch them again): " + "; ".join(errors[:20]))
    arrays = {k: np.asarray(v, np.float32) for k, v in vals.items()}
    arrays["_entries_sha256"] = np.frombuffer(entries_digest(rows).encode(), np.uint8)
    arrays["_pdb_sha256"] = np.frombuffer(files_digest(meta).encode(), np.uint8)
    for code, h in ccd_sha.items():
        arrays[f"_ccd|{code}"] = np.frombuffer(h.encode(), np.uint8)
    with open(os.path.join(a.work, "files.json"), "w") as f:
        json.dump(dict(pdb_sha256=files_digest(meta), files=sorted(meta)), f, indent=0)
    np.savez_compressed(os.path.join(a.work, "measures.npz"), **arrays)
    try:
        with open(os.path.join(DATA, "SOURCES.json")) as f:
            known = json.load(f).get("celeris_monomers", {}).get("pdb_sha256")
    except OSError:
        known = None
    if known and known != files_digest(meta):
        print("note: these PDB files differ from the ones the shipped library was measured in (an entry revised "
              "since); W/files.json lists each file's revision", flush=True)
    print(len(jobs), "files,", len(vals), "terms")


# --------------------------------------------------------------------------------------------- statistics
def robust(v: np.ndarray) -> tuple:
    """(n kept, mean, sd, n): values within CLIP robust sd of the median."""
    v = np.asarray(v, float)
    if len(v) == 0:
        return 0, math.nan, math.nan, 0
    med = float(np.median(v))
    rsd = 1.4826 * float(np.median(np.abs(v - med)))
    keep = v[np.abs(v - med) <= CLIP * max(rsd, 1e-6)]
    return len(keep), float(keep.mean()), float(keep.std(ddof=1)) if len(keep) > 1 else math.nan, len(v)


def plane_rms(v, n: int) -> tuple:
    """(rms, planes kept, planes) of a plane's out-of-plane distances, n atoms per plane: planes whose own rms lies more
    than CLIP robust sd above the median are left out, the rest pooled (the sign of each plane's normal is arbitrary,
    so the clip is on each plane's rms, not on signed distances)."""
    v = np.asarray(v, float).reshape(-1, n)
    r = np.sqrt(np.mean(v ** 2, axis=1))
    med = float(np.median(r))
    keep = r <= med + CLIP * max(1.4826 * float(np.median(np.abs(r - med))), 1e-6)
    return float(np.sqrt(np.mean(v[keep] ** 2))), int(keep.sum()), len(r)


SP3 = {"CT", "CH1", "CH2", "CH3", "NT", "NT1", "NT2", "NT3", "OH1", "O2", "SH1", "S2", "S", "SE", "P"}
WELL_MIN = 0.05                # a fitted torsion well must hold this share of the values (else a lower period)


def torsion_period(code: str, nm: str, q: str, top: dict, v) -> int:
    """A torsion's period: two-fold for a symmetric group (SYMMETRIC_PERIOD); three-fold about a bond between two
    tetrahedral atoms (the staggered wells, whatever their populations); otherwise the period 1 - 3 whose n-fold
    resultant is largest among those with every well holding WELL_MIN of the values (period 1 always qualifies)."""
    if (code, nm) in SYMMETRIC_PERIOD:
        return SYMMETRIC_PERIOD[(code, nm)]
    if nm.startswith("db_"):
        return 1                       # a double bond: one well (E or Z), never the three-fold of a single bond
    b, c = q.split()[1:3]
    et = dict(zip(top["names"], top["et"]))
    if et[b] in SP3 and et[c] in SP3:
        return 3
    t = np.radians(np.asarray(v, float))
    best = (1, -1.0)
    for n in (1, 2, 3):
        R = float(abs(np.mean(np.exp(1j * n * t))))
        mu = math.degrees(np.angle(np.mean(np.exp(1j * n * t)))) / n
        wells = [mu + 360.0 * k / n for k in range(n)]
        share = [np.mean(np.abs((np.degrees(t) - w + 180) % 360 - 180) < 180.0 / n) for w in wells]
        if min(share) >= WELL_MIN and R > best[1] + 1e-9:
            best = (n, R)
    return best[0]


def circ(v: np.ndarray, period: int | None = None) -> tuple:
    """(n, centre, sd, period, R) of a torsion: the period 1 - 3 whose n-fold resultant is largest (or the one given),
    centre = its mean direction / n (the well nearest the most populated one), sd = circular sd / n."""
    t = np.radians(np.asarray(v, float))
    best = None
    for n in ((period,) if period else (1, 2, 3)):
        z = np.mean(np.exp(1j * n * t))
        R = float(abs(z))
        if best is None or R > best[4] + 1e-9:
            mu = math.degrees(np.angle(z)) / n
            wells = [((mu + 360.0 * k / n + 180) % 360) - 180 for k in range(n)]
            pop = [np.sum(np.abs((np.degrees(t) - w + 180) % 360 - 180) < 180.0 / n) for w in wells]
            sd = math.degrees(math.sqrt(max(-2 * math.log(max(R, 1e-12)), 0))) / n
            best = (len(t), wells[int(np.argmax(pop))], sd, n, R)
    return best


# --------------------------------------------------------------------------------------------- writing
def _sig(sd, floor, wide):
    if not np.isfinite(sd):
        return floor
    return max(sd * (WIDEN if wide else 1.0), floor)


def build(a) -> tuple:
    from celeris import modelh as mh
    M = dict(np.load(os.path.join(a.work, "measures.npz")))
    record = {"terms": {}, "fallback": [], "dropped": []}
    mons, ccd_src = {}, {}
    for code in OWN:
        c = chain_form(ccd(os.path.join(a.work, "ccd", f"{code}.cif")))
        ccd_src[code] = dict(modified=c["modified"], sha256=c["sha256"])
        if bytes(M.get(f"_ccd|{code}", np.zeros(0, np.uint8))).decode() != c["sha256"]:
            raise SystemExit(f"W/ccd/{code}.cif is not the file measures.npz was measured with: run measure again")
        top = topology(c)
        wide = code in WIDE
        bf, af, pf = (WIDE_BOND_FLOOR, WIDE_ANGLE_FLOOR, WIDE_PLANE_FLOOR) if wide else (BOND_FLOOR, ANGLE_FLOOR, PLANE_FLOOR)
        n, xyz = top["names"], top["xyz"]
        bonds, angles, tors, planes, chir = [], [], [], [], []
        for i, j in top["bonds"]:
            k = f"{code}|b|{n[i]}|{n[j]}"
            m, mean, sd, tot = robust(M.get(k, []))
            if m < MIN_N:
                mean, sd = _dist(xyz[n[i]], xyz[n[j]]), FALLBACK_BOND_S
                record["fallback"].append(k)
                bonds.append([i, j, round(mean, 3), sd])
            else:
                bonds.append([i, j, round(mean, 3), round(_sig(sd, bf, wide), 3)])
            record["terms"][k] = [m, tot]
        for i, j, l in top["angles"]:
            k = f"{code}|a|{n[i]}|{n[j]}|{n[l]}"
            m, mean, sd, tot = robust(M.get(k, []))
            if m < MIN_N:
                mean = _angle(xyz[n[i]], xyz[n[j]], xyz[n[l]])
                record["fallback"].append(k)
                angles.append([i, j, l, round(mean, 2), FALLBACK_ANGLE_S])
            else:
                angles.append([i, j, l, round(mean, 2), round(_sig(sd, af, wide), 2)])
            record["terms"][k] = [m, tot]
        for nm, q in torsion_defs(code, top):
            k = f"{code}|t|{nm}|{q}"
            v = M.get(k, [])
            if len(v) < MIN_N:
                record["dropped"].append(k)
                continue
            cnt, centre, sd, per, R = circ(v, period=torsion_period(code, nm, q, top, v))
            if R < TORSION_MIN_R:
                record["dropped"].append(k + f" (R {R:.2f})")
                continue
            ids = [top["ix"][x] for x in q.split()]
            tors.append(ids + [round(centre, 1), round(_sig(sd, TORSION_FLOOR, wide), 1), per, nm])
            record["terms"][k] = [cnt, per, round(R, 3)]
        for g, grp in enumerate(top["planes"]):
            k = f"{code}|p|{g}"
            v = M.get(k, [])
            if len(v) < MIN_N * len(grp):
                planes.append([grp, 0.02])
                record["fallback"].append(k)
                continue
            rms, m, tot = plane_rms(v, len(grp))
            planes.append([grp, round(_sig(rms, pf, wide), 3)])
            record["terms"][k] = [m, tot]
        for cc, i, j, l, sg in top["chir"]:
            k = f"{code}|c|{n[cc]}"
            v = np.asarray(M.get(k, []))
            agree = float(np.mean(np.sign(v) == sg)) if len(v) else math.nan
            record["terms"][k] = [len(v), round(agree, 4)]
            # (a guard against a convention mismatch, not a vote: the CCD's hand is kept. Low-resolution ligands
            # are modelled with the wrong hand often enough - BCL's phytyl C8 / C13 in 24 % of the set, DMU's C5 in 11 % -
            # that a majority suffices: detergents and lipids too)
            if len(v) >= MIN_N and agree < (0.6 if wide or code in LIPIDS_OWN else 0.9):
                raise SystemExit(f"{k}: the CCD's hand agrees with {agree:.0%} of the PDB's")
            chir.append([cc, i, j, l, sg])
        mons[code] = dict(group=group_of(c["type"]), atoms=n, el=top["el"], et=top["et"], bonds=bonds, angles=angles,
                          tors=tors, chir=chir, planes=planes, h=hydrogens(c, top, mh))
    links = {} if ONLY else build_links(M, record)
    mods = {} if ONLY else build_mods(M, record)
    extra = {}
    for k in ("SS|b|SG|SG", "SS|a|CB|SG|SG", "GLY|b|C1|ND2", "GLY|b|C1|O", "GLY|b|C2|O", "GLY|b|C1|OG",
              "GLY|a|CG|ND2|C1", "GLY|a|C|O|C1", "GLY|a|C|O|C2", "GLY|a|CB|OG|C1"):
        m, mean, sd, tot = robust(M.get(k, []))
        extra[k] = [m, round(mean, 3), round(sd, 3)]
    if "SS|t|CB|SG|SG|CB" in M:
        cnt, centre, sd, per, R = circ(M["SS|t|CB|SG|SG|CB"], period=2)
        extra["SS|t|CB|SG|SG|CB"] = [cnt, round(centre, 1), round(sd, 1), per]      # signed: the wells centre, centre + 180
    return mons, links, mods, extra, record, ccd_src


def hydrogens(c: dict, top: dict, mh) -> dict:
    """{parent: [[H name, electron-cloud length], ...]}; names ordered so that modelh's placement from the heavy atoms
    (CH2 by Reduce's plan, methyls / NH3 / NH2 by torsion from the first reference atom) puts each name where the CCD's
    ideal coordinates have it."""
    xyz, ix, nb = top["xyz"], top["ix"], top["nb"]
    out = {}
    for h, p in c["hpar"].items():
        out.setdefault(p, []).append(h)
    res = {}
    for p in sorted(out, key=lambda q: ix[q]):
        hs = out[p]
        e = top["el"][ix[p]]
        arom_or_sp2 = top["et"][ix[p]].startswith("CR") or top["et"][ix[p]] in ("C1", "C2")
        d = mh.ECLOUD_SP2_C if (e == "C" and arom_or_sp2) else mh.ECLOUD.get(e, 0.97)
        if e == "N" and len(hs) == 3:
            from celeris.restraints import NH3_D   # NH3+ (Lys NZ): as a free N-terminus's
            d = NH3_D
        heavy_nb = sorted(nb[p], key=lambda q: ix[q])
        if len(hs) >= 2 and heavy_nb and all(np.all(np.isfinite(xyz[q])) for q in hs + heavy_nb + [p]):
            c0 = xyz[p]
            if len(hs) == 2 and len(heavy_nb) == 2 and e == "C":
                pos = mh._ch2(c0, xyz[heavy_nb[0]], xyz[heavy_nb[1]])
            else:
                refs = sorted((q for q in nb[heavy_nb[0]] if q != p), key=lambda q: ix[q])
                if refs and len(hs) == 3:
                    pos = mh._rotor(c0, xyz[heavy_nb[0]], xyz[refs[0]], (180.0, 60.0, -60.0))
                elif refs and len(hs) == 2:
                    pos = mh._nh2(c0, xyz[heavy_nb[0]], xyz[refs[0]])
                else:
                    pos = None
            if pos is not None:
                import itertools
                best = min(itertools.permutations(hs), key=lambda perm: sum(
                    np.linalg.norm(c0 + mh._unit(np.asarray(pp) - c0) - (c0 + mh._unit(xyz[h_] - c0)))
                    for pp, h_ in zip(pos, perm)))
                hs = list(best)
        res[p] = [[REDUCE_H_NAMES.get((c["code"], h), h), d] for h in hs]
    return res


def _link_terms(M, lk, keys, record, bf=BOND_FLOOR, af=ANGLE_FLOOR):
    """bonds / angles of a link block from measured keys 'LK|b|...' (atoms '1NAME' / '2NAME' or plain names)."""
    out = dict(bonds=[], angles=[], tors=[], chir=[], planes=[])
    for k in keys:
        m, mean, sd, tot = robust(M.get(k, []))
        record["terms"][k] = [m, tot]
        if m < MIN_N:
            record["dropped"].append(k)
            continue
        parts = k.split("|")
        at = [[int(x[0]), x[1:]] if x[0] in "12" else x for x in parts[2:]]
        if parts[1] == "b":
            out["bonds"].append(at + [round(mean, 3), round(max(sd, bf), 3)])
        else:
            out["angles"].append(at + [round(mean, 2), round(max(sd, af), 2)])
    return out


def build_links(M, record) -> dict:
    links = {}
    # omega's sigma: one for the four peptide classes, the circular sd of every peptide's twist from its plane (cis 0,
    # trans 180 deg). The cis samples are small (28 non-Pro cis peptides) and the twist is the peptide bond's, not the
    # class's; a cis sigma of their own (8 - 9 deg) let a map of the trans peptide pull a cis one half-way back.
    twist = np.concatenate([np.asarray(M.get(f"{lk}|t|omega", []), float) - (0.0 if "CIS" in lk else 180.0)
                            for lk in PEPTIDE_LINKS])
    omega_sd = circ(twist, period=1)[2]
    record["terms"]["omega|pooled"] = [len(twist), round(omega_sd, 2)]
    for lk in PEPTIDE_LINKS:
        pro = lk.startswith("P")
        keys = [f"{lk}|b|1C|2N", f"{lk}|a|1CA|1C|2N", f"{lk}|a|1O|1C|2N", f"{lk}|a|1C|2N|2CA"] + ([f"{lk}|a|1C|2N|2CD"] if pro else [])
        Mk = {k: M.get(k.replace("1", "").replace("2", ""), []) for k in keys}
        out = _link_terms(Mk, lk, keys, record)
        cnt, centre, sd, per, R = circ(M.get(f"{lk}|t|omega", []), period=1)
        record["terms"][f"{lk}|t|omega"] = [cnt, round(centre, 1), round(sd, 2)]
        target = 0.0 if "CIS" in lk else 180.0
        out["tors"].append([[1, "CA"], [1, "C"], [2, "N"], [2, "CA"], target, round(max(omega_sd, OMEGA_FLOOR), 1), 1, "omega"])
        v = M.get(f"{lk}|p|plane", [])
        pl = [[1, "CA"], [1, "C"], [1, "O"], [2, "N"], [2, "CA"]] + ([[2, "CD"]] if pro else [])
        rms, m, tot = plane_rms(v, len(pl)) if len(v) else (PLANE_FLOOR, 0, 0)
        out["planes"].append([pl, round(max(rms, PLANE_FLOOR), 3)])
        record["terms"][f"{lk}|p|plane"] = [m, tot]
        links[lk] = out
    for lk in ("p",) + PUCKER_MODS:
        keys = [f"{lk}|{kind[0]}|" + "|".join(f"{c}{n}" for c, n in q) for kind, q in PHOS_LINK]
        links[lk] = _link_terms(M, lk, keys, record)
    return links


def build_mods(M, record) -> dict:
    mods = {}
    coo = {"bonds": [], "angles": [], "tors": []}
    for kind, q in COO_TERMS:
        k = f"COO|{kind[0]}|{q}"
        m, mean, sd, tot = robust(M.get(k, []))
        record["terms"][k] = [m, tot]
        if m < MIN_N:
            record["dropped"].append(k)
            continue
        if kind == "bond":
            coo["bonds"].append(q.split() + [round(mean, 3), round(max(sd, BOND_FLOOR), 3)])
        else:
            coo["angles"].append(q.split() + [round(mean, 2), round(max(sd, ANGLE_FLOOR), 2)])
    mods["COO"] = coo
    for pk in PUCKER_MODS:
        for sfx in ("", "_pur", "_pyr"):
            name = pk + sfx
            out = {"bonds": [], "angles": [], "tors": []}
            keys = [f"{name}|b|{a}|{b}" for a, b in SUGAR_BONDS] + [f"{name}|a|{'|'.join(q)}" for q in SUGAR_ANGLES]
            if sfx:
                keys += [f"{name}|{kind[0]}|{'|'.join(q.split())}" for kind, q in GLYCOSIDIC[sfx[1:]]]
            for k in keys:
                m, mean, sd, tot = robust(M.get(k, []))
                record["terms"][k] = [m, tot]
                if m < MIN_N:
                    record["dropped"].append(k)
                    continue
                at = k.split("|")[2:]
                if k.split("|")[1] == "b":
                    out["bonds"].append(at + [round(mean, 3), round(max(sd, BOND_FLOOR), 3)])
                else:
                    out["angles"].append(at + [round(mean, 2), round(max(sd, ANGLE_FLOOR), 2)])
            if not sfx:
                for nm, q in SUGAR_TORSIONS:
                    k = f"{name}|t|{nm}|{q}"
                    v = M.get(k, [])
                    if len(v) < MIN_N:
                        record["dropped"].append(k)
                        continue
                    cnt, centre, sd, per, R = circ(v, period=1)
                    out["tors"].append(q.split() + [round(centre, 1), round(max(sd, PUCKER_TORSION_FLOOR), 1), 1, nm])
                    record["terms"][k] = [cnt, round(centre, 1), round(sd, 1)]
            mods[name] = out
    return mods


# Comparison only (never written); value, sd; keys as the measured ones. Engh & Huber 1991 (Acta Cryst. A47:392) bond
# lengths as tabulated by B. Rupp (ruppweb.org/Xray/tutorial/engtabl.html); Engh & Huber 2001 (International Tables F,
# 18.3) backbone angles as listed in Berkholz et al. 2009 (Structure 17:1316, Table 1); nucleic acids: the 1996
# standards (Parkinson et al. 1996, Acta Cryst. D52:57; Gelbin et al. 1996, J. Am. Chem. Soc. 118:519; ribose columns)
# as tabulated by the NAKB (nakb.org/basics/valencegeometry.html).
LITERATURE = {
    "TRANS|b|C|N": (1.329, 0.014), "PTRANS|b|C|N": (1.341, 0.016),
    "ALA|b|N|CA": (1.458, 0.019), "ALA|b|CA|C": (1.525, 0.021), "ALA|b|C|O": (1.231, 0.020),
    "ALA|b|CA|CB": (1.521, 0.033), "VAL|b|CA|CB": (1.540, 0.027), "ILE|b|CA|CB": (1.540, 0.027),
    "THR|b|CA|CB": (1.540, 0.027), "LEU|b|CA|CB": (1.530, 0.020), "SER|b|CA|CB": (1.530, 0.020),
    "GLY|b|N|CA": (1.451, 0.016), "GLY|b|CA|C": (1.516, 0.018), "PRO|b|N|CA": (1.466, 0.015),
    "TRANS|a|C|N|CA": (121.7, 1.8), "TRANS|a|CA|C|N": (117.2, 2.0), "TRANS|a|O|C|N": (122.7, 1.6),
    "ALA|a|N|CA|C": (111.0, 2.8), "ALA|a|N|CA|CB": (110.6, 1.7), "ALA|a|C|CA|CB": (110.6, 1.9),
    "ALA|a|CA|C|O": (120.1, 1.7), "LEU|a|N|CA|C": (111.0, 2.8), "LEU|a|CA|C|O": (120.1, 1.7),
    "p|b|1O3'|2P": (1.607, 0.012), "p|b|2P|2O5'": (1.593, 0.010), "p|b|2P|2OP1": (1.485, 0.017),
    "p|b|2P|2OP2": (1.485, 0.017), "p|a|1O3'|2P|2O5'": (104.0, 1.9), "p|a|2OP1|2P|2OP2": (119.6, 1.5),
    "p|a|1C3'|1O3'|2P": (119.7, 1.2), "p|a|2P|2O5'|2C5'": (120.9, 1.6),
    "rna3p|b|1O3'|2P": (1.607, 0.012), "rna3p|b|2P|2O5'": (1.593, 0.010), "rna3p|a|1O3'|2P|2O5'": (104.0, 1.9),
    "rna3p|a|2OP1|2P|2OP2": (119.6, 1.5), "rna3p|a|1C3'|1O3'|2P": (119.7, 1.2), "rna3p|a|2P|2O5'|2C5'": (120.9, 1.6),
    "rna3p|b|C1'|C2'": (1.529, 0.011), "rna3p|b|C2'|C3'": (1.523, 0.011), "rna3p|b|C3'|C4'": (1.521, 0.010),
    "rna3p|b|C4'|O4'": (1.451, 0.013), "rna3p|b|O4'|C1'": (1.412, 0.013), "rna3p|b|C3'|O3'": (1.417, 0.014),
    "rna3p|a|C1'|C2'|C3'": (101.3, 0.7), "rna3p|a|C2'|C3'|C4'": (102.6, 1.0), "rna3p|a|C3'|C4'|O4'": (104.0, 1.0),
    "rna3p|a|C4'|O4'|C1'": (109.9, 0.8), "rna3p|a|O4'|C1'|C2'": (107.6, 0.9), "rna3p|a|C2'|C3'|O3'": (113.7, 1.6),
    "rna2p|b|C1'|C2'": (1.526, 0.008), "rna2p|b|C2'|C3'": (1.525, 0.011), "rna2p|b|C3'|C4'": (1.527, 0.011),
    "rna2p|b|C4'|O4'": (1.454, 0.010), "rna2p|b|O4'|C1'": (1.415, 0.012), "rna2p|b|C3'|O3'": (1.427, 0.012),
    "rna2p|a|C1'|C2'|C3'": (101.5, 0.8), "rna2p|a|C2'|C3'|C4'": (102.6, 1.0), "rna2p|a|C3'|C4'|O4'": (106.1, 0.8),
    "rna2p|a|C4'|O4'|C1'": (109.7, 0.7), "rna2p|a|O4'|C1'|C2'": (105.8, 1.0), "rna2p|a|C2'|C3'|O3'": (109.5, 2.2),
    "rna3p_pur|b|C1'|N9": (1.483, 0.015), "rna3p_pyr|b|C1'|N1": (1.483, 0.015),
    "rna2p_pur|b|C1'|N9": (1.464, 0.014), "rna2p_pyr|b|C1'|N1": (1.464, 0.014),
}


def compare(M) -> list:
    rows = []
    for k, (v0, s0) in LITERATURE.items():
        if k not in M:
            continue
        m, mean, sd, tot = robust(M[k])
        rows.append(dict(term=k, n=m, measured=round(mean, 3), sd=round(sd, 3), literature=v0, lit_sd=s0,
                         diff=round(mean - v0, 3), diff_in_lit_sd=round((mean - v0) / s0, 2)))
    return rows


def check_library(mons: dict, links: dict, mods: dict):
    """Refuse to write a library with a missing block, a link without its connecting bond, or a value that is not finite
    / a sigma that is not positive (a class with too few samples must not reach monomers.json.gz)."""
    link_bond = {**{k: ([1, "C"], [2, "N"]) for k in ("TRANS", "PTRANS", "CIS", "PCIS")},
                 **{k: ([1, "O3'"], [2, "P"]) for k in ("p", "rna3p", "rna2p")}}
    bad = [c for c in OWN if c not in mons]
    if ONLY:                                  # --sets: the entries only (the links and modifications are not rebuilt)
        link_bond = {}
    bad += [k for k, (u, v) in link_bond.items()
            if not any(r[0] == u and r[1] == v for r in links.get(k, {}).get("bonds", []))]
    if not ONLY:
        bad += [k for k in ("rna3p", "rna2p", "rna3p_pur", "rna3p_pyr", "rna2p_pur", "rna2p_pyr")
                if not mods.get(k, {}).get("bonds") or (k in ("rna3p", "rna2p") and not mods[k].get("tors"))]
        coo = {tuple(r[:2]) for r in mods.get("COO", {}).get("bonds", [])}
        if not {("C", "O"), ("C", "OXT")} <= coo:
            bad.append("COO")

    def nums(block):
        for key in ("bonds", "angles", "planes", "tors"):
            for row in block.get(key, []):
                vals = [v for v in row if isinstance(v, (int, float)) and not isinstance(v, bool)]
                sig = row[-1] if key in ("bonds", "angles", "planes") else row[-3]
                yield key, row, vals, sig
    for name, block in [*mons.items(), *links.items(), *mods.items()]:
        for key, row, vals, sig in nums(block):
            if not all(math.isfinite(v) for v in vals) or not (isinstance(sig, (int, float)) and sig > 0):
                bad.append(f"{name} {key} {row}")
    # the terms restraints.build relies on: every entry's bonds and angles on its own atoms, each peptide link's omega
    # and plane, each pucker's six torsions, link atoms as [1 or 2, name]
    for c in OWN:
        m = mons.get(c) or {}
        na = len(m.get("atoms", ()))
        idx = [r[:2] for r in m.get("bonds", [])] + [r[:3] for r in m.get("angles", [])] + \
            [r[:4] for r in m.get("tors", []) + m.get("chir", [])] + [r[0] for r in m.get("planes", [])]
        if not na or not m.get("bonds") or not m.get("angles") or len(m.get("el", ())) != na or \
                any(not (isinstance(i, int) and 0 <= i < na) for r in idx for i in r):
            bad.append(f"{c}: empty, or an atom index outside the entry")
    omega = [[1, "CA"], [1, "C"], [2, "N"], [2, "CA"]]
    for k in () if ONLY else PEPTIDE_LINKS:
        lk = links.get(k, {})
        plane = [[1, "CA"], [1, "C"], [1, "O"], [2, "N"], [2, "CA"]] + ([[2, "CD"]] if k.startswith("P") else [])
        if not any(t[-1] == "omega" and t[:4] == omega for t in lk.get("tors", [])) or \
                [p[0] for p in lk.get("planes", [])] != [plane]:
            bad.append(f"{k}: no omega or no peptide plane")
    for k in () if ONLY else PUCKER_MODS:
        if sorted((t[-1], " ".join(t[:4])) for t in mods.get(k, {}).get("tors", [])) != sorted(SUGAR_TORSIONS):
            bad.append(f"{k}: pucker torsions incomplete")
    # row shapes: bonds [a, b, value, sigma], angles [a, b, c, value, sigma], numbers where numbers belong
    for name, block in [*mons.items(), *links.items(), *mods.items()]:
        for key, n_at in (("bonds", 2), ("angles", 3)):
            for row in block.get(key, []):
                if len(row) != n_at + 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                   for v in row[n_at:]):
                    bad.append(f"{name} {key}: bad row {row}")
    for name, block in links.items():
        for key in ("bonds", "angles", "tors", "planes"):
            for row in block.get(key, []):
                ats = row[0] if key == "planes" else [a for a in row if isinstance(a, list)]
                if not ats or any(len(a) != 2 or a[0] not in (1, 2) or not isinstance(a[1], str) for a in ats):
                    bad.append(f"{name} {key}: bad atom {row}")
    if bad:
        raise SystemExit("library not written: " + "; ".join(map(str, bad[:20])))


def versions() -> dict:
    import gemmi
    return dict(python=sys.version.split()[0], numpy=np.__version__, gemmi=gemmi.__version__)


def scale_sigmas(blocks, k: float):
    for block in blocks:
        for key in ("bonds", "angles", "planes"):
            for row in block.get(key, []):
                row[-1] = round(row[-1] * k, 4)


def write(a):
    mons, links, mods, extra, record, ccd_src = build(a)
    scale_sigmas([m for c, m in mons.items() if c not in SIGMA_SCALE_OF] + [*links.values(), *mods.values()], SIGMA_SCALE)
    for c, k in SIGMA_SCALE_OF.items():
        if c in mons:
            scale_sigmas([mons[c]], k)
    check_library(mons, links, mods)
    M = dict(np.load(os.path.join(a.work, "measures.npz")))
    got = bytes(M.pop("_entries_sha256", np.zeros(0, np.uint8))).decode()
    if got != entries_digest(rows_of(a)):
        raise SystemExit("measures.npz was not measured on this entry list: run measure again")
    lit = compare(M)
    fp = os.path.join(a.work, "files.json")
    if not os.path.exists(fp):
        raise SystemExit("no W/files.json: run measure again")
    with open(fp) as f:
        fj = json.load(f)
    if bytes(M.get("_pdb_sha256", np.zeros(0, np.uint8))).decode() != files_digest(fj["files"]) or \
            fj["pdb_sha256"] != files_digest(fj["files"]):
        raise SystemExit("W/files.json is not from the run that wrote measures.npz: run measure again")
    pdb_files = dict(pdb_files=len(fj["files"]), pdb_sha256=fj["pdb_sha256"],
                     pdb_newest_revision=max(r[3] for r in fj["files"]))
    rec = dict(record, extra=extra, literature=lit, ccd=ccd_src, **pdb_files, versions=versions(),
               sizes={s: sum(1 for r in rows_of(a) if r[0] == s) for s in SETS})
    with open(os.path.join(a.work, "record.json"), "w") as f:
        json.dump(rec, f, indent=1)
    for r in lit:
        print(f"{r['term']:24s} n {r['n']:7d}  {r['measured']:8.3f} +- {r['sd']:.3f}   lit {r['literature']:8.3f} +- {r['lit_sd']}"
              f"   diff {r['diff']:+.3f} ({r['diff_in_lit_sd']:+.2f} lit sd)")
    print("extra", extra)
    print("fallback", record["fallback"])
    print("dropped", record["dropped"])
    if not a.write:
        return
    out = a.out or DATA
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "monomers.json.gz")
    lib = dict(monomers={}, links={}, mods={})        # a new directory: the own entries only (build_restraints.py adds
    if os.path.exists(p):                             # geostd's and the rotamer table after)
        with gzip.open(p, "rt") as f:
            lib = json.load(f)
    for code in OWN:
        lib["monomers"][code] = mons[code]
    if not ONLY:
        lib["links"] = links
        lib["mods"] = mods
    with gzip.GzipFile(p, "wb", mtime=0) as f:
        f.write(json.dumps(lib, separators=(",", ":"), allow_nan=False).encode())
    src_entries = entries_file(a)
    pinned = os.path.join(out, os.path.basename(PINNED))
    if os.path.abspath(src_entries) != os.path.abspath(pinned):
        op = gzip.open if src_entries.endswith(".gz") else open
        with op(src_entries, "rb") as fi, gzip.GzipFile(pinned, "wb", mtime=0) as fo:
            fo.write(fi.read())
    revp = os.path.join(out, "monomer_revisions.txt.gz")
    rev = {}
    if ONLY and os.path.exists(revp):              # --sets: the entries measured earlier keep their lines
        with gzip.open(revp, "rt") as f:
            rev = {ln.split()[0]: ln for ln in f if ln.strip() and not ln.startswith("#")}
    rev.update({e: f"{e} {r} {d}\n" for e, _, r, d in fj["files"]})
    with gzip.GzipFile(revp, "wb", mtime=0) as fo:
        fo.write(("# entry, latest revision (major.minor) and its date of each PDB file measured; the wwPDB versioned "
                  "archive serves each revision\n" + "".join(rev[e].rstrip("\n") + "\n" for e in sorted(rev))).encode())
    sp = os.path.join(out, "SOURCES.json")
    src = {}
    if os.path.exists(sp):
        with open(sp) as f:
            src = json.load(f)
    src["monomers"] = sorted(set(src.get("monomers", ())) - set(OWN))
    for k in ("links", "links_not_found"):      # geostd's link list: none of its links is kept
        src.pop(k, None)
    old = src.get("celeris_monomers", {}) if ONLY else {}
    if ONLY:                                    # --sets: the record of the earlier build stays, the new codes join it
        mons_all = sorted(set(old.get("monomers", ())) | set(OWN))
        rec_new = dict(monomers=OWN, sets=sorted(ONLY), fallback=record["fallback"], dropped=record["dropped"],
                       ccd=ccd_src, **pdb_files, built=time.strftime("%Y-%m-%d"), versions=versions(),
                       command="python scripts/make_monomer_restraints.py fetch / measure / write --write --sets "
                               + ",".join(sorted(ONLY)) + " --work W")
        old = dict(old, monomers=mons_all, sets={s: dict(SETS[s], entries=len({r[1] for r in read_entries(pinned) if r[0] == s}))
                                               for s in SETS}, added=old.get("added", []) + [rec_new])
        old["ccd"] = {**old.get("ccd", {}), **ccd_src}
        src["celeris_monomers"] = old
        with open(sp, "w") as f:
            json.dump(src, f, indent=1)
        print("written", p)
        return
    src["celeris_monomers"] = dict(
        licence="Celeris licence (our own work)",
        method="scripts/make_monomer_restraints.py: topology, chirality and planes from the PDB Chemical Component "
               "Dictionary, every target measured in PDB entries (wwPDB, CC0 1.0; peptide omega at 180 / 0 deg), sigma = "
               f"{SIGMA_SCALE} x the measured sd after floors (bonds, angles, planes; A / C / G / U: 1.0 x; "
               f"{' / '.join(sorted(WIDE))}: "
               f"{WIDEN} x more, with wider floors), torsions measured with floors; no restraint library read",
        fallback=record["fallback"], dropped=record["dropped"],
        monomers=OWN, links=sorted(links), mods=sorted(mods), entries="monomer_entries.txt.gz",
        revisions="monomer_revisions.txt.gz",
        sets={s: dict(SETS[s], entries=len({r[1] for r in read_entries(pinned) if r[0] == s})) for s in SETS},
        ccd=ccd_src, **pdb_files, built=time.strftime("%Y-%m-%d"), versions=versions(),
        command="python scripts/make_monomer_restraints.py fetch / measure / write --write --work W")
    with open(sp, "w") as f:
        json.dump(src, f, indent=1)
    print("written", p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("query", "fetch", "measure", "write"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--pause", type=float, default=0.2, help="seconds between downloads (one stream)")
    ap.add_argument("--fresh", action="store_true", help="read W/entries.txt, not the pinned list")
    ap.add_argument("--append", action="store_true", help="query: keep the pinned list, add the sets it lacks")
    ap.add_argument("--sets", default=None, help="fetch / measure / write only these sets (comma separated): the other "
                    "entries, the links and the modifications of the library stay as they are")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=None, help="write: the restraint_data directory (default the package's)")
    a = ap.parse_args(argv)
    if a.sets:
        global ONLY
        ONLY = set(a.sets.split(","))
        bad = ONLY - set(SETS)
        if bad:
            raise SystemExit(f"unknown sets: {sorted(bad)}")
        OWN[:] = [c for c in OWN if ONLY & set(SET_OF.get(c, ())) and c not in AMINO]
    {"query": query, "fetch": fetch, "measure": measure, "write": write}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
