# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ligand report ("Ligand report"): the evidence for each bound ligand of an atomic model in a cryo-EM map, one standard
page per ligand, and one table over several models of a target (a batch).

For every hetero residue that is not water, an ion, a buffer or cryo additive, a detergent, lipid or glycan (unless
named in `ligands` or with `include_common`) the job measures, in a cube cut about the ligand from the map and its half
maps (the pocket box):

    pocket         the ligand plus the polymer residues with a heavy atom within pocket_a (5 A) of a ligand heavy atom
    local res.     the half maps' windowed FSC (localres.py) in the pocket mask - the map job's local-resolution map when
                   it has one, else computed in the pocket box - at the ligand's atoms (median) and over the pocket mask
    pocket FSC     the half maps' FSC in the pocket mask, corrected for the mask (abinitio.corrected_masked_fsc), 0.143
    Q-score        the ligand's mean atom Q (modelval.q_scores: MapQ's definition, sigma 0.4 A), against the Q expected
                   of a well-fitted model at the ligand's local resolution (modelval.expected_q), and the pocket's
    CC             CC_mask of the ligand residue (modelval.map_model_cc: the voxels within the atom radius of its atoms,
                   the model map at the map's resolution) and the pocket residues' median
    B              the ligand's mean B against its pocket residues'
    inclusion      the share of ligand heavy atoms inside the contour (the EMDB's recommended level for an imported EMDB
                   map, else the level enclosing the model's volume: modelval.volume_contour), and the pocket's
    density ratio  the map's median value at the ligand's atoms over the pocket residues' (both above the box's solvent)
    omit test      from the HALF maps, not the model: each half map low-passed to the ligand's local resolution, minus
                   the model map of everything but the ligand (scaled to that half by least squares on the pocket
                   residues' voxels). What is left at the ligand is density no other atom of the model explains. Its
                   median at the ligand's atoms in units of the half maps' noise (sd of (h1 - h2) / 2 in the pocket:
                   omit z), over the protein's own density at the pocket atoms in the same units (omit ratio), the
                   correlation of the two halves' residuals in the ligand's region (half r: is the density in both
                   independent halves?) and of their mean with the ligand's model map (omit CC: its shape)
    pose           the deposited pose's Q against the same ligand turned about its centre to pose_rotations random
                   orientations (share of turned poses that score as well: does the density define this pose?)
    geometry       bond / angle rmsd against a dictionary: Celeris's own (restraint_data: geostd, for common monomers
                   and cofactors), a chem_comp file given in `dictionary`, else the PDB Chemical Component
                   Dictionary's ideal coordinates (fetched from RCSB when fetch_ccd is on); chirality of the centres
                   the CCD marks R / S; none of these: "no dictionary"
    clashes        heavy-atom contacts of the ligand with the rest of the model closer than the vdW radii sum - 0.4 A
                   (modelgeom.clashes' rule: N / O pairs only below 2.2 A), and covalent links (a bond to the polymer)

A verdict per ligand (`verdict`): supported / ambiguous / not supported, from the thresholds in VERDICT (their
calibration on public EMDB entries is in docs/wiki/ligandreport.md); every rule that fails is listed as a reason, so a
weak ligand's page shows its negative evidence first. Pictures (figures/ligand_*.png, light versions too), along the
ligand's three principal axes: the map within ZONE_A (2.5 A) of its atoms at the contour used for inclusion (never a
lowered one: atoms outside density show as such), and the omit residual in the whole slab, not zoned, at
+-residual_level sd (unexplained density beside the ligand shows a shifted or misplaced pose).

Files: ligands.json (everything the page shows), ligands.csv (one row per ligand; the batch table), ligand_atoms.csv
(per atom: Q, omit z, map value, inside the contour, B, local resolution), pocket_<chain>_<name>_<num>.mrc + its
_trace.json (the pocket box of the map with the model's atoms, for the page's 3D view), figures. Several model inputs
(`models`: fits, refinements, validations, each with its own map) give one table over all of them: the batch.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import netssl
from .jobrules import MODEL_JOBS
from .jobspec import params_of, settings_of
from .project import Job, Project, logged
from . import pathmap

CPU = torch.device("cpu")

# ------------------------------------------------------------------------------------------------- what is a ligand
WATER = ("HOH", "WAT", "DOD", "H2O", "SOL")
IONS = {"NA", "K", "MG", "CA", "ZN", "MN", "FE", "FE2", "FE3", "CU", "CU1", "NI", "CO", "CL", "BR", "IOD", "CD", "HG",
        "SR", "RB", "CS", "LI", "BA", "F", "AL", "AU", "PT", "W", "GD", "MO", "PB", "TL", "YB", "UNX", "OH", "O"}
# buffers, cryo-protectants, precipitants and crystallisation additives (the wwPDB's common list and similar)
ADDITIVES = {"SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "PG4", "P6G", "1PE", "2PE", "PE4", "PE8", "12P", "15P", "P33",
             "ACT", "ACY", "FMT", "DMS", "BME", "MPD", "MRD", "TRS", "EPE", "MES", "IMD", "CIT", "FLC", "EOH", "IPA",
             "NO3", "SCN", "AZI", "BU3", "DIO", "MLI", "TLA", "TAR", "CO3", "NH4", "IPH", "PGO", "PGR", "BTB", "B3P",
             "CXS", "SIN", "MOH", "ETF", "TFA", "BCT", "NHE", "EGL", "HEZ", "1BO", "PDO", "ME2", "URE", "GAI"}
# detergents, lipids, sterols and unknown chain fragments of membrane-protein maps
LIPIDS = {"LMT", "LMN", "DDM", "BOG", "OGA", "CHS", "Y01", "CLR", "PC1", "POV", "PEE", "PCW", "LHG", "PLM", "OLA",
          "OLC", "MYR", "STE", "PTY", "CDL", "PGV", "PLC", "DGA", "3PE", "LPE", "D10", "D12", "OCT", "HEX", "UND",
          "DD9", "PEF", "LBN", "PGT", "PSC", "LPP", "6PL", "SQD", "LMG", "DGD", "UPL", "R16", "TRD", "C14", "MC3",
          "PEV", "DPV", "PEK", "P5S", "PT5", "9Z9", "P3X", "A85", "POC", "PCF", "DPP", "8PE", "DLP", "LDA", "UMQ",
          "DMU", "TWT", "NKP", "J40", "AJP", "DKB"}
GLYCANS = {"NAG", "NDG", "BMA", "MAN", "FUC", "FUL", "GAL", "GLA", "GLC", "BGC", "SIA", "SLB", "XYP", "XYS", "A2G",
           "NGA", "BDP", "GCU", "IDS", "RAM", "RHA", "ARA", "FRU", "GCS"}
COMMON = IONS | ADDITIVES | LIPIDS | GLYCANS
MIN_HEAVY = 4                   # fewer heavy atoms: never a ligand of this report unless named
MAX_LIGANDS = 60                # ligands analysed per model at most (largest first) unless named
MASKED_ZEROS = 0.2              # half maps with more exact zeros than this share were masked before deposition
MIN_FIT_VOXELS = 50             # voxels about polymer atoms the model's scale to the half maps needs (else no omit test)
MIN_REFERENCE_ATOMS = 20        # protein heavy atoms the reference needs: the pocket widened to 8, then 12 A below it

# ------------------------------------------------------------------------------------------------- the verdict
# Calibrated on public EMDB entries with half maps and deposited models (scripts/ligand_eval.py; numbers in
# docs/wiki/ligandreport.md "Calibration"): high-resolution inhibitor complexes whose ligands the wwPDB report scores at
# or above the expected Q, amyloid-dye complexes it scores near 0, and every ligand moved off its site as a decoy.
VERDICT = dict(
    # supported: every one of these. The 16 deposited ligands of six high-confidence entries had dq >= 0.02, omit CC >=
    # 0.67, omit ratio >= 0.45, omit z >= 7.6; 160 decoys (each ligand moved 4-8 A and turned) dq <= -0.20 and omit CC <=
    # 0.48: the thresholds lie between the two (scripts/ligand_eval.py; docs/wiki/ligandreport.md "Calibration")
    dq_supported=-0.15,         # Q no more than this below the Q expected at the ligand's local resolution
    omit_cc_supported=0.5,      # the omit residual has the ligand's shape (correlation with its model map)
    omit_ratio_supported=0.4,   # the omit density is at least this share of the pocket protein's own (same units)
    omit_z_supported=3.0,       # and this many noise sd at the ligand's atoms (median)
    half_r_supported=0.3,       # and the two half maps' residuals correlate at least this much in its region
    # not supported: any one of these (every decoy met one; of the deposited ligands, the dyes the wwPDB reports score
    # at Q < 0.2 and the sulfonyl adduct of 9HXQ)
    omit_z_absent=1.5,          # nothing left at the ligand once the rest of the model is subtracted
    omit_cc_absent=0.25,        # what is left there does not have the ligand's shape
    dq_absent=-0.40,            # Q this far below the expected Q: the atoms are not where the density is
    # listed as concerns, not rules
    inclusion_low=0.5,          # fewer ligand atoms inside the contour
    pose_share_high=0.25,       # a quarter of the ligand's random turns about its centre score as well (pose not defined)
    local_res_poor_a=4.5,       # the ligand's local resolution is poorer than this
    b_ratio_high=1.5,           # ligand B this many times its pocket's
)


@dataclass
class LigandReportSettings:
    model: str = ""                 # the atomic model with the map input: a PDB id (downloaded), an AlphaFold DB id or a
                                    # .pdb / .cif file; empty: the models input (fits, refinements, validations)
    models: tuple = ()              # model jobs (Fit / Refine model, Validate model), each with its own map: one table
                                    # over all of them (a batch of complexes of one target)
    ligands: str = ""               # which ligands: chain:name:number items (A:LIG:401, LIG, A:LIG, A:*:401), comma-
                                    # separated; empty: every hetero residue that is not water, an ion, an additive, a
                                    # lipid / detergent or a glycan
    include_common: bool = False    # also report additives, lipids, detergents and glycans (single ions only when named)
    pocket_a: float = 5.0           # the pocket: polymer residues with a heavy atom within this distance of the ligand
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    use_sharpened: bool = False     # the map job's sharpened.mrc where it has one (Q, CC, inclusion, ratio, pictures)
    resolution_a: float = 0.0       # the map's resolution; 0: the map job's (EMDB's for an imported entry)
    contour: float = 0.0            # the contour for atom inclusion and the pictures; 0: the EMDB's recommended level
                                    # of an imported EMDB map, else the level enclosing the model's volume
    dictionary: str = ""            # a chem_comp restraint file (.cif) for ligands Celeris has no dictionary of
    fetch_ccd: bool = True          # fetch the PDB Chemical Component Dictionary entry of a ligand without a dictionary
                                    # (RCSB; cached in the project's models/ccd/) for its ideal geometry and chirality
    pose_rotations: int = 24        # random turns of the ligand about its centre to test whether the density defines
                                    # its pose (0: no test)
    max_ligands: int = MAX_LIGANDS  # at most this many ligands per model (largest first) unless named


POSE_TIE_Q = 1e-5    # a turned pose whose mean Q is within this of the modelled one ties (Q in float32: a turn that only
#                      permutes equal atoms - a symmetric group turned 180 deg - moved the mean by ~1e-7)


def ligand_report_job(project: Project, map_job=None, s: LigandReportSettings | None = None, label: str = "") -> Job:
    from .modelval import is_alphafold_id, is_pdb_id
    s = s or LigandReportSettings()
    models = [m for m in (s.models or ()) if m not in (None, "", 0)]
    if not models and not s.model:
        raise ValueError("Ligand report: give the model (a PDB id or a .pdb / .cif file, with the map input) or model "
                         "jobs (Fit model, Refine model, Validate model)")
    if s.model and map_job in (None, "", 0):
        raise ValueError("Ligand report: a model given by its id or file needs the map input")
    if not 2.0 <= float(s.pocket_a) <= 10.0:
        raise ValueError("pocket_a: 2 - 10 A")
    if not 0 <= int(s.pose_rotations) <= 200:
        raise ValueError("pose_rotations: 0 - 200")
    parse_selection(s.ligands)                              # (refuses a malformed selection now)
    params, ins = params_of(s), []
    if map_job not in (None, "", 0):
        from .jobinputs import need, parse_ref
        j = need(project, map_job, who="LigandReport")
        k = parse_ref(map_job)[1]
        params["map"] = f"{j.id}:{k}" if k else j.id
        ins.append(j)
        from .jobinputs import holds, need_resolution
        if s.model and "halves" not in holds(project, j):     # (the run measures one from half maps, else refuses)
            need_resolution(project, map_job, s.resolution_a, s.cls)
    ids = []
    for ref in models:
        mj = project.job(ref)
        if mj.type not in MODEL_INPUTS:
            raise ValueError(f"Ligand report: {mj.name} is a {mj.type}; models are {', '.join(MODEL_INPUTS)} jobs")
        ids.append(mj.id)
        if mj.id not in [x.id for x in ins]:
            ins.append(mj)
    params["models"] = ids
    m = s.model.strip()
    tag = (m.upper() if is_pdb_id(m) or is_alphafold_id(m) else os.path.splitext(os.path.basename(m))[0]) if m \
        else (f"model{ids[0]:03d}" if len(ids) == 1 else f"{len(ids)}models")
    return project.new_job("LigandReport", params, ins, label or tag)


MODEL_INPUTS = MODEL_JOBS


# ------------------------------------------------------------------------------------------------- selection
def parse_selection(text: str) -> list[tuple]:
    """'A:LIG:401, LIG, A:LIG, A:*:401' -> [(chain|None, name|None, number|None)]; '*' or empty parts match all."""
    out = []
    for tok in re.split(r"[,\s;]+", str(text or "").strip()):
        if not tok:
            continue
        p = tok.split(":")
        if len(p) == 1:
            out.append((None, p[0].upper(), None))
        elif len(p) == 2:
            a, b = p
            if b.lstrip("-").isdigit():                 # A:401
                out.append((a or None, None, b))
            else:
                out.append((a or None, b.upper() or None, None))
        elif len(p) == 3:
            out.append((p[0] or None, p[1].upper() or None, p[2] or None))
        else:
            raise ValueError(f"ligand selection {tok!r}: chain:name:number (e.g. A:LIG:401)")
    return [tuple(None if x in (None, "*", "") else x for x in t) for t in out]


def _matches(sel, chain, name, num) -> bool:
    return any((c is None or c == chain) and (n is None or n == name) and (k is None or k == num) for c, n, k in sel)


def _polymer_names() -> set:
    from . import modelgeom as mg
    from .restraints import library
    out = set(mg.AA) | set(mg.AA_EXTRA) | set(mg.NUCLEIC)
    for k, v in library()["monomers"].items():
        if str(v.get("group", "")).lower() in ("l-peptide", "d-peptide", "peptide", "rna", "dna", "m-peptide",
                                                "p-peptide"):
            out.add(k)
    return out


def one_conformer(m):
    """The model with one position per atom: in each residue the alternate conformer of the highest occupancy (ties:
    the first label) and the shared atoms - a residue whose atoms are all conformer B keeps B (a global first label
    dropped such ligands). modelval.one_conformer: the rule every validation uses."""
    from .modelval import one_conformer as one
    return one(m)


def find_ligands(m, selection: str = "", include_common: bool = False, max_ligands: int = MAX_LIGANDS,
                 info: dict | None = None) -> list[dict]:
    """The ligands of a model: [{key 'A:LIG:401', chain, name, num, atoms (indices of its heavy atoms), all (every
    atom), named}] in file order. A residue is a ligand when its name is not a polymer residue's and it is not linked
    by a peptide or phosphodiester bond (modified residues inside a chain), not water; the common groups (COMMON) and residues of fewer
    than MIN_HEAVY heavy atoms only when named or (common) with include_common. At most max_ligands (largest first)
    unless named; a water counts as named only by an entry giving its name and number (chain:HOH:12) - waters picked
    by a wildcard (W:*, HOH) obey the limit. info: {found, left_out} when the limit cut."""
    from . import modelgeom as mg
    sel = parse_selection(selection)
    poly = _polymer_names()
    r = mg.residues(m)
    el = np.char.upper(np.asarray(m.element).astype(str))
    heavy = ~np.isin(el, ("H", "D"))
    names = m.name.astype(str)
    out = []
    for i in range(len(r["start"])):
        nm, ch, num = str(r["name"][i]), str(r["chain"][i]), str(r["num"][i])
        a, b = int(r["start"][i]), int(r["end"][i])
        if nm in WATER and not (sel and _matches(sel, ch, nm, num)):   # (a water only when named)
            continue
        idx = np.arange(a, b)
        hv = idx[heavy[a:b]]
        named = bool(sel) and _matches(sel, ch, nm, num)
        exact = named and (nm not in WATER or any((c is None or c == ch) and n == nm and k == num for c, n, k in sel))
        if sel and not named:
            continue
        if not named:
            if nm in poly:
                continue
            if nm in COMMON and not include_common:
                continue
            if len(hv) < MIN_HEAVY:
                continue
            if _linked_in_chain(m, idx, names):
                continue
        if not len(hv):
            continue
        out.append(dict(key=f"{ch}:{nm}:{num}", chain=ch, name=nm, num=num, atoms=hv, all=idx, named=named,
                        _wild_water=nm in WATER and not exact))
    drop: set = set()
    if not sel and len(out) > max_ligands:
        drop = set(sorted(range(len(out)), key=lambda k: -len(out[k]["atoms"]))[max_ligands:])
    elif sel:                                         # (waters by a wildcard fill what the other selected ones leave)
        wild = [k for k, x in enumerate(out) if x["_wild_water"]]
        drop = set(wild[max(0, max_ligands - (len(out) - len(wild))):])
    if info is not None and drop:
        info.update(found=len(out), left_out=len(drop))
    out = [x for k, x in enumerate(out) if k not in drop]
    for x in out:
        x.pop("_wild_water", None)
    return out


def _linked_in_chain(m, idx, names) -> bool:
    """A hetero residue inside a polymer chain: its N within 2 A of another residue's C (or its C of an N) - a modified
    amino acid - or its P within 2 A of another residue's O3' (or its O3' of a P) - a modified nucleotide."""
    nm = names[idx]
    have = set(nm)
    pairs = []
    if {"N", "C", "CA"} <= have:
        pairs += [("N", "C"), ("C", "N")]
    if "C4'" in have:
        pairs += [(a, b) for a, b in (("P", "O3'"), ("O3'", "P")) if a in have]
    if not pairs:
        return False
    ch = str(m.chain[idx[0]])
    same = np.flatnonzero(m.chain.astype(str) == ch)
    other = np.setdiff1d(same, idx)
    if not len(other):
        return False
    on = names[other]
    for mine, theirs in pairs:
        o = other[on == theirs]
        if len(o) and np.linalg.norm(m.xyz[o] - m.xyz[idx[nm == mine][0]], axis=1).min() < 2.0:
            return True
    return False


def reference_atoms(m, lig: dict, pocket_a: float, rr, heavy, pres=None) -> tuple[np.ndarray, float]:
    """The protein reference of a ligand: the heavy atoms of the pocket's residues, widened to 8, then 12 A while
    fewer than MIN_REFERENCE_ATOMS; returns (atom indices, radius used)."""
    pres = pocket_residues(m, lig, pocket_a, rr) if pres is None else pres
    ref_a = float(pocket_a)
    P = np.flatnonzero(np.isin(rr["atom_res"], pres) & heavy)
    for wider in (8.0, 12.0):
        if len(P) >= MIN_REFERENCE_ATOMS:
            break
        if wider <= ref_a:                    # (a radius already covered: the next, not the end - pocket_a 8 never
            continue                          # reached 12 A)
        ref_a = wider
        P = np.flatnonzero(np.isin(rr["atom_res"], pocket_residues(m, lig, wider, rr)) & heavy)
    return P, ref_a


def pocket_residues(m, lig: dict, radius: float, r=None) -> np.ndarray:
    """Indices (modelgeom.residues order) of the polymer residues with a heavy atom within radius of the ligand's
    heavy atoms."""
    from scipy.spatial import cKDTree
    from . import modelgeom as mg
    r = r or mg.residues(m)
    el = np.char.upper(np.asarray(m.element).astype(str))
    heavy = ~np.isin(el, ("H", "D"))
    kind = r["kind"][r["atom_res"]]
    cand = np.flatnonzero(heavy & np.isin(kind, ("protein", "nucleic")))
    cand = np.setdiff1d(cand, lig["all"])
    if not len(cand):
        return np.zeros(0, int)
    t = cKDTree(m.xyz[lig["atoms"]])
    d, _ = t.query(m.xyz[cand], k=1, distance_upper_bound=radius)
    return np.unique(r["atom_res"][cand[np.isfinite(d)]])


# ------------------------------------------------------------------------------------------------- maps and boxes
def _crop(v: np.ndarray, lo_xyz, n: int) -> np.ndarray:
    """An n^3 cube of v (z, y, x) from voxel lo (x, y, z), zero outside v."""
    out = np.zeros((n, n, n), np.float32)
    lo = np.asarray(lo_xyz, int)[::-1]
    a = np.maximum(lo, 0)
    b = np.minimum(lo + n, v.shape)
    if np.all(b > a):
        out[tuple(slice(x - y, x - y + (z - x)) for x, y, z in zip(a, lo, b))] = v[tuple(slice(x, z) for x, z in zip(a, b))]
    return out


def cube_origin(src: str, apix: float, n: int) -> np.ndarray:
    """The origin (x, y, z, A) of a map file as voltools._read returns it (voltools.cube_origin)."""
    from .voltools import cube_origin as co
    return co(src, apix, n)


def _box_size(extent_a: float, pocket_a: float, window_px: int, apix: float, full: int) -> int:
    side = max(extent_a + 2 * (pocket_a + 6.0) + window_px * apix, 2 * window_px * apix + 4.0)
    n = int(math.ceil(side / apix))
    n = max(48, n + n % 2)
    return min(n, full - full % 2) if full >= 48 else full


def _lowpass(v: torch.Tensor, apix: float, res: float) -> torch.Tensor:
    from .modelfit import lowpass
    return lowpass(v, apix, max(float(res), 2 * apix))


def _vox(xyz: np.ndarray, origin, apix: float) -> torch.Tensor:
    return torch.as_tensor((np.asarray(xyz, np.float64) - np.asarray(origin, float)[None]) / apix, dtype=torch.float32)


def _sample(v: torch.Tensor, xyz_vox: torch.Tensor) -> np.ndarray:
    from .modelval import sample_at
    return sample_at(v, xyz_vox) if len(xyz_vox) else np.zeros(0, np.float32)


def _region(xyz_vox: torch.Tensor, n: int, radius_a: float, apix: float) -> torch.Tensor:
    from .modelval import _near_atoms
    if not len(xyz_vox):
        return torch.zeros(0, dtype=torch.long)
    return _near_atoms(xyz_vox, n, radius_a / apix)


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float | None:
    from .modelval import _pearson as p
    if len(x) < 4:
        return None
    r = p(x, y)
    return None if not math.isfinite(r) else r


def _med(a) -> float | None:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else None


def _r(x, d=3):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), d)


# ------------------------------------------------------------------------------------------------- dictionaries
def _cif_categories(path: str, wanted: tuple) -> dict:
    """The rows of mmCIF categories (loops or key-value items): {category: [ {item: value} ]}."""
    from .modelval import _cif_tokens
    out = {c: [] for c in wanted}
    toks = list(_cif_tokens(open(path, encoding="utf-8", errors="replace")))
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t == "loop_":
            cols = []
            i += 1
            while i < n and toks[i].startswith("_"):
                cols.append(toks[i])
                i += 1
            vals = []
            while i < n and not toks[i].startswith("_") and toks[i] != "loop_" and not toks[i].startswith("data_"):
                vals.append(toks[i])
                i += 1
            cols = [c.lower() for c in cols]              # CIF names are case-insensitive
            cat = cols[0].split(".")[0][1:] if cols else ""
            if cat in out and cols:
                k = len(cols)
                for a in range(0, len(vals) - k + 1, k):
                    out[cat].append({c.split(".", 1)[1]: v for c, v in zip(cols, vals[a:a + k])})
            continue
        if t.startswith("_") and "." in t:
            cat, item = t[1:].lower().split(".", 1)
            if cat in out and i + 1 < n:
                if not out[cat]:
                    out[cat].append({})
                out[cat][0][item] = toks[i + 1]
                i += 2
                continue
        i += 1
    return out


def read_chem_comp(path: str, name: str | None = None) -> dict | None:
    """A chem_comp file (the PDB CCD's, or a restraint dictionary from a ligand builder): {atoms: {name: (element,
    ideal xyz or None, stereo)}, bonds: [(a, b, ideal length or None)], angles: [(a, b, c, ideal angle or None)],
    source}. Ideal lengths / angles from value_dist / value_angle when the file has them, else from its ideal
    coordinates."""
    c = _cif_categories(path, ("chem_comp", "chem_comp_atom", "chem_comp_bond", "chem_comp_angle"))
    atoms = {}
    for a in c["chem_comp_atom"]:
        nm = a.get("atom_id", "").strip('"')
        if name and a.get("comp_id") and a["comp_id"].upper() != name.upper():
            continue
        x = None
        for kx, ky, kz in (("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal"),
                           ("x", "y", "z"), ("model_cartn_x", "model_cartn_y", "model_cartn_z")):
            try:
                x = np.array([float(a[kx]), float(a[ky]), float(a[kz])])
                break
            except (KeyError, ValueError):
                continue
        atoms[nm] = (str(a.get("type_symbol", "")).upper(), x, a.get("pdbx_stereo_config", "N"))
    if not atoms:
        return None
    bonds = []
    def mine(row):
        return not name or not row.get("comp_id") or row["comp_id"].upper() == name.upper()
    for b in c["chem_comp_bond"]:
        if not mine(b):
            continue
        a1, a2 = b.get("atom_id_1", "").strip('"'), b.get("atom_id_2", "").strip('"')
        if a1 not in atoms or a2 not in atoms:
            continue
        d = b.get("value_dist")
        try:
            d = float(d)
        except (TypeError, ValueError):
            d = None
        if d is None and atoms[a1][1] is not None and atoms[a2][1] is not None:
            d = float(np.linalg.norm(atoms[a1][1] - atoms[a2][1]))
        bonds.append((a1, a2, d))
    angles = []
    for g in c["chem_comp_angle"]:
        if not mine(g):
            continue
        a1, a2, a3 = (g.get(f"atom_id_{k}", "").strip('"') for k in (1, 2, 3))
        try:
            v = float(g.get("value_angle"))
        except (TypeError, ValueError):
            v = None
        if a1 in atoms and a2 in atoms and a3 in atoms:
            angles.append((a1, a2, a3, v))
    if not angles:                                       # every angle of the bond graph, ideal from the coordinates
        nb = {}
        for a1, a2, _ in bonds:
            nb.setdefault(a1, []).append(a2)
            nb.setdefault(a2, []).append(a1)
        for b_, ns in nb.items():
            for i in range(len(ns)):
                for k in range(i + 1, len(ns)):
                    angles.append((ns[i], b_, ns[k], _angle_of(atoms, ns[i], b_, ns[k])))
    return dict(atoms=atoms, bonds=bonds, angles=angles)


def _angle_of(atoms, a, b, c):
    xa, xb, xc = (atoms[k][1] for k in (a, b, c))
    if xa is None or xb is None or xc is None:
        return None
    u, w = xa - xb, xc - xb
    return float(np.degrees(np.arccos(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-12), -1, 1))))


CCD_URL = "https://files.rcsb.org/ligands/download/{id}.cif"
CCD_MAX_BYTES = 2_000_000          # a CCD entry is ~1 - 200 kB; a larger answer is not one


def ccd_file(project: Project, name: str, fetch: bool = True, log=print) -> str | None:
    """The PDB Chemical Component Dictionary entry of a residue name: the project's models/ccd/<NAME>.cif, downloaded
    from RCSB once (fetch); None without it."""
    import urllib.request
    nm = str(name).strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{1,5}", nm):
        return None
    d = os.path.join(project.root, "models", "ccd")
    p = os.path.join(d, f"{nm}.cif")
    if os.path.exists(p):
        return p
    if not fetch:
        return None
    try:
        req = urllib.request.Request(CCD_URL.format(id=nm), headers={"User-Agent": "celeris/1.0"})
        with netssl.urlopen(req, timeout=30) as r:
            data = r.read(CCD_MAX_BYTES + 1)
        if len(data) > CCD_MAX_BYTES:
            log(f"[ligand] {nm}: the CCD answer is larger than {CCD_MAX_BYTES // 1000000} MB - not used")
            return None
        if b"_chem_comp_atom" not in data:
            return None
        os.makedirs(d, exist_ok=True)
        with open(p + ".part", "wb") as f:
            f.write(data)
        pathmap.replace(p + ".part", p)
        log(f"[ligand] {nm}: Chemical Component Dictionary entry from RCSB ({len(data) / 1e3:.0f} kB)")
        return p
    except Exception as e:                              # noqa: BLE001 - no network: "no dictionary"
        log(f"[ligand] {nm}: no CCD entry ({e})")
        return None


def dictionary_for(project: Project, name: str, s: LigandReportSettings, log=print) -> tuple[dict | None, str]:
    """(dictionary, source) for a ligand: Celeris's restraint library, the user's file, the CCD, else (None, why)."""
    from .restraints import monomer_of
    mon = monomer_of(name)
    if mon is not None:
        atoms = {a: (e, None, "N") for a, e in zip(mon["atoms"], mon["el"])}
        bonds = [(mon["atoms"][i], mon["atoms"][j], d) for i, j, d, _ in mon["bonds"]]
        angles = [(mon["atoms"][i], mon["atoms"][j], mon["atoms"][k], v) for i, j, k, v, _ in mon["angles"]]
        chir = [(mon["atoms"][c], mon["atoms"][i], mon["atoms"][j], mon["atoms"][k], sg) for c, i, j, k, sg in mon["chir"]]
        return dict(atoms=atoms, bonds=bonds, angles=angles, chir=chir), "Celeris restraint library (geostd)"
    if s.dictionary:
        p = pathmap.join(project.root, s.dictionary)
        if os.path.isfile(p):
            d = read_chem_comp(p, name)
            if d:
                return d, f"dictionary file {os.path.basename(p)}"
    p = ccd_file(project, name, s.fetch_ccd, log=log)
    if p:
        d = read_chem_comp(p, name)
        if d:
            return d, "PDB Chemical Component Dictionary (ideal coordinates)"
    return None, "no dictionary"


def ligand_geometry(m, lig: dict, dic: dict | None) -> dict:
    """Bond / angle rmsd of the ligand's heavy atoms against the dictionary's ideal values, the worst ones, missing
    atoms and chirality (centres the dictionary marks R / S, by the sign of the volume of their first three heavy
    neighbours, model vs ideal coordinates)."""
    if dic is None:
        return dict(dictionary=False)
    names = {str(m.name[i]).strip(): i for i in lig["all"]}
    dic_heavy = [a for a, v in dic["atoms"].items() if v[0] not in ("H", "D")]
    missing = [a for a in dic_heavy if a not in names]
    extra = [a for a in names if a not in dic["atoms"] and str(m.element[names[a]]).upper() not in ("H", "D")]
    db, worst = [], []
    for a1, a2, d0 in dic["bonds"]:
        if d0 is None or a1 not in names or a2 not in names or dic["atoms"][a1][0] in ("H", "D") \
                or dic["atoms"][a2][0] in ("H", "D"):
            continue
        d = float(np.linalg.norm(m.xyz[names[a1]] - m.xyz[names[a2]]))
        db.append(d - d0)
        worst.append((abs(d - d0), f"{a1}-{a2} {d:.2f} Å (ideal {d0:.2f})"))
    da = []
    for a1, a2, a3, v0 in dic["angles"]:
        if v0 is None or any(x not in names or dic["atoms"][x][0] in ("H", "D") for x in (a1, a2, a3)):
            continue
        u, w = m.xyz[names[a1]] - m.xyz[names[a2]], m.xyz[names[a3]] - m.xyz[names[a2]]
        v = float(np.degrees(np.arccos(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-12), -1, 1))))
        da.append(v - v0)
    chir, flipped = 0, []
    nb = {}
    for a1, a2, _ in dic["bonds"]:
        nb.setdefault(a1, []).append(a2)
        nb.setdefault(a2, []).append(a1)
    for a, (e, x0, st) in dic["atoms"].items():
        if st not in ("R", "S") or x0 is None or a not in names:
            continue
        ns = sorted(n for n in nb.get(a, []) if dic["atoms"][n][0] not in ("H", "D"))[:3]
        if len(ns) < 3 or any(n not in names or dic["atoms"][n][1] is None for n in ns):
            continue
        vi = np.linalg.det(np.stack([dic["atoms"][n][1] - x0 for n in ns]))
        vm = np.linalg.det(np.stack([m.xyz[names[n]] - m.xyz[names[a]] for n in ns]))
        chir += 1
        if np.sign(vi) != np.sign(vm) and abs(vi) > 0.1:
            flipped.append(a)
    for c, i, j, k, sg in dic.get("chir") or ():       # a restraint library's signed chiral volumes (geostd)
        if not sg or any(x not in names for x in (c, i, j, k)):
            continue
        x0 = m.xyz[names[c]]
        vm = float(np.linalg.det(np.stack([m.xyz[names[x]] - x0 for x in (i, j, k)])))
        chir += 1
        if np.sign(vm) != np.sign(sg) and abs(vm) > 0.1:
            flipped.append(c)
    worst.sort(reverse=True)
    out = dict(dictionary=True, bonds=len(db), angles=len(da),
               bond_rmsd=_r(math.sqrt(np.mean(np.square(db))) if db else None, 3),
               angle_rmsd=_r(math.sqrt(np.mean(np.square(da))) if da else None, 2),
               bond_max=_r(max(map(abs, db)) if db else None, 3), angle_max=_r(max(map(abs, da)) if da else None, 1),
               worst_bonds=[w for _, w in worst[:3] if _ > 0.05], missing_atoms=missing, unknown_atoms=extra,
               chiral_centres=chir, chirality_inverted=flipped)
    return out


def ligand_contacts(m, lig: dict, near: np.ndarray) -> dict:
    """Close heavy-atom contacts of the ligand with the atoms near it (modelgeom.heavy_contacts on the ligand and its
    neighbourhood: Probe's radii summed - 0.4 A, N / O pairs only below 2.2 A, atoms within three bonds left out; no
    hydrogens are placed on a ligand here, so these are not MolProbity's clashes) and its covalent links to other
    residues (modelgeom.bonds_by_distance across the ligand's boundary)."""
    from . import modelgeom as mg
    from .modelval import subset
    keep = np.union1d(lig["all"], near)
    sub = subset(m, np.isin(np.arange(len(m)), keep))
    pos = {int(i): k for k, i in enumerate(keep)}                  # model index -> sub index (keep is sorted)
    li = np.array([pos[int(i)] for i in lig["all"]])
    r = mg.residues(sub)
    c = mg.heavy_contacts(sub, r)
    rows = []
    for a, b, ov in c["pairs"]:
        a, b = int(a), int(b)
        ina, inb = a in li, b in li
        if ina == inb:
            continue
        x, y = (a, b) if ina else (b, a)
        rows.append(dict(ligand_atom=str(sub.name[x]), other=f"{sub.chain[y]}:{sub.resname[y]}:{sub.resseq[y]}:{sub.name[y]}",
                         distance=_r(float(np.linalg.norm(sub.xyz[x] - sub.xyz[y])), 2), overlap=_r(float(ov), 2)))
    rows.sort(key=lambda d: -(d["overlap"] or 0))
    links = []
    bb = mg.bonds_by_distance(sub)
    for a, b in bb:
        ina, inb = a in li, b in li
        if ina != inb:
            x, y = (a, b) if ina else (b, a)
            if str(sub.resname[y]) in WATER:
                continue
            links.append(f"{sub.name[x]}–{sub.chain[y]}:{sub.resname[y]}:{sub.resseq[y]}:{sub.name[y]} "
                         f"{np.linalg.norm(sub.xyz[x] - sub.xyz[y]):.2f} Å")
    return dict(clashes=len(rows), clash_list=rows[:12], worst_overlap=rows[0]["overlap"] if rows else None,
                covalent_links=links)


# ------------------------------------------------------------------------------------------------- one ligand
def measure(ctx: dict, lig: dict, s: LigandReportSettings, log=print) -> dict:
    """Every number of one ligand (module docstring); ctx: the model and the maps of its pair (load_pair)."""
    from . import modelgeom as mg
    from . import modelval as mv
    from .abinitio import corrected_masked_fsc, fsc_maps
    from .localres import NYQUIST_BOUND, default_window, localres
    from .maputil import fsc_crossing, resolution_from_fsc
    m, apix, origin, rr = ctx["model"], ctx["apix"], ctx["origin"], ctx["res_index"]
    res_g = ctx["resolution"]
    t0 = time.perf_counter()
    el = np.char.upper(np.asarray(m.element).astype(str))
    heavy = ~np.isin(el, ("H", "D"))
    L = lig["atoms"]
    pres = pocket_residues(m, lig, float(s.pocket_a), rr)
    P, ref_a = reference_atoms(m, lig, float(s.pocket_a), rr, heavy, pres)
    ext = float(np.ptp(m.xyz[L], axis=0).max()) if len(L) > 1 else 2.0
    win = default_window(res_g, apix, 10 ** 6)
    n_full = ctx["map"].shape[0]
    n = _box_size(ext, max(float(s.pocket_a), ref_a), win, apix, n_full)
    centre = (m.xyz[L].mean(0) - origin) / apix
    lo = np.round(centre).astype(int) - n // 2
    o_sub = origin + lo * apix
    V = torch.as_tensor(_crop(ctx["map"], lo, n))
    H1 = torch.as_tensor(_crop(ctx["half1"], lo, n)) if ctx["half1"] is not None else None
    H2 = torch.as_tensor(_crop(ctx["half2"], lo, n)) if ctx["half2"] is not None else None
    # the atoms that reach into the box (model maps), and the pocket box's model
    vox_all = (m.xyz - o_sub[None]) / apix
    inbox = ((vox_all >= -4.0 / apix) & (vox_all <= n - 1 + 4.0 / apix)).all(1)
    sub_idx = np.flatnonzero(inbox)
    sub = mv.subset(m, inbox)
    pos = np.full(len(m), -1)
    pos[sub_idx] = np.arange(len(sub_idx))
    Ls, Ps = pos[L], pos[P]
    Ps = Ps[Ps >= 0]
    lig_all_s = pos[lig["all"]]
    lig_all_s = lig_all_s[lig_all_s >= 0]
    xyz_s = _vox(sub.xyz, o_sub, apix)
    el_s = np.char.upper(np.asarray(sub.element).astype(str))
    kind_s = mg.residues(sub)["kind"][mg.residues(sub)["atom_res"]]
    interior = ((xyz_s >= 4.0 / apix) & (xyz_s <= n - 1 - 4.0 / apix)).all(1).numpy()
    poly_s = np.flatnonzero(np.isin(kind_s, ("protein", "nucleic")) & ~np.isin(el_s, ("H", "D")) & interior)
    poly_s = np.setdiff1d(poly_s, lig_all_s)
    out = dict(key=lig["key"], chain=lig["chain"], name=lig["name"], num=lig["num"], heavy_atoms=int(len(L)),
               pocket_residues=[str(rr["key"][k]) for k in pres], pocket_n=int(len(pres)), reference_a=ref_a,
               box=int(n), box_a=round(n * apix, 1), extent_a=round(ext, 1))
    if bool(np.any(lo < 0) or np.any(lo + n > n_full)):
        out["box_note"] = "the pocket box runs past the map's edge (zeros there)"
    nyq_bound = NYQUIST_BOUND * 2 * apix
    # ---------------------------------------------------------------- pocket mask, local resolution, pocket FSC
    pocket_atoms = np.concatenate([Ls, pos[np.flatnonzero(np.isin(rr["atom_res"], pres) & heavy)]])
    pocket_atoms = pocket_atoms[pocket_atoms >= 0]
    pm = mv.model_mask(mv.subset(sub, np.isin(np.arange(len(sub)), pocket_atoms)), n, apix, o_sub, 3.0, 3.0, dev=CPU)
    lr_src, lr_lig, lr_pocket, lr_note, LRc = None, None, None, "", None
    if ctx.get("localres") is not None:
        LRc = torch.as_tensor(_crop(ctx["localres"], lo, n))
        vals = _sample(LRc, xyz_s[Ls])
        lr_lig = _med(vals[vals > 0])
        pv = LRc[pm >= 0.5]
        lr_pocket = _med(pv[pv > 0].numpy())
        lr_src = ctx["localres_src"]
    elif H1 is not None:
        try:
            lr = localres(H1, H2, pm, apix, res_g, window_px=win, filtered=False, dev=CPU, beyond=False)
            if lr["stats"].get("assessed"):
                LRc = lr["map"]
                lr_lig = _med(_sample(LRc, xyz_s[Ls]))
                lr_pocket = _med(LRc[pm >= 0.5].numpy())
                lr_src = f"computed in the pocket box ({lr['stats']['window_a']:.0f} Å windows)"
            else:
                lr_note = "; ".join(lr["stats"].get("warnings") or [])
        except Exception as e:                          # noqa: BLE001 - reported, the rest goes on
            lr_note = f"local resolution failed: {e}"
    if lr_lig is not None and lr_lig <= nyq_bound:
        lr_note = (lr_note + "; " if lr_note else "") + f"at the Nyquist bound ({2 * apix:.2f} Å): a bound, not a measurement"
    out.update(local_res_ligand_a=_r(lr_lig, 2), local_res_pocket_a=_r(lr_pocket, 2),
               local_res_source=lr_src or "not available", local_res_note=lr_note)
    correlated = False
    if H1 is not None:
        # the pocket FSC in the pocket mask with a 6 A edge: with the 3 A edge of the local-resolution mask the
        # randomised halves stayed correlated through the mask and the corrected curve jumped and plateaued (6RX4 HEB
        # in a 60 A box: Nyquist 2.13 A with a 3 A edge, 2.57 A with 6 A)
        pm_f = mv.model_mask(mv.subset(sub, np.isin(np.arange(len(sub)), pocket_atoms)), n, apix, o_sub, 3.0, 6.0, dev=CPU)
        f = corrected_masked_fsc(H1, H2, pm_f).cpu().numpy()
        out.update(pocket_fsc_a=_r(resolution_from_fsc(f, n * apix, 0.143), 2),
                   pocket_fsc_interp_a=_r(n * apix / max(fsc_crossing(f, 0.143), 1e-6), 2),
                   pocket_fsc=[_r(x, 4) for x in f])
        # half maps that correlate to Nyquist in the box while the map is much coarser share something (a mask, a
        # filter, particles): their local measures are not measurements (6RX4: 2.13 A unmasked in the box, map 3.3 A)
        fu = fsc_maps(H1, H2).cpu().numpy()
        correlated = resolution_from_fsc(fu, n * apix, 0.143) <= nyq_bound and res_g > 1.3 * nyq_bound
        if correlated:
            out["local_res_note"] = (out["local_res_note"] + "; " if out["local_res_note"] else "") + (
                f"the half maps correlate up to Nyquist in this box (unmasked FSC) though the map is {res_g:.2f} Å: "
                f"local resolution and pocket FSC read too fine")
    out["halves_correlated"] = bool(correlated)
    # the ligand's resolution for the expected Q and the omit test: its local resolution - but not finer than the map's
    # when the deposited half maps are masked (their shared mask edge correlates them to Nyquist: 8ESM's read 1.74 Å
    # at a 3.2 Å map) or correlate to Nyquist in the box
    res_l = lr_lig if lr_lig else res_g
    if (ctx.get("halves_masked") or correlated) and res_l < res_g:
        res_l = res_g
        out["local_res_note"] = (out["local_res_note"] + "; " if out["local_res_note"] else "") + \
            "the map's resolution is used for the expected Q"
    out["resolution_used_a"] = _r(res_l, 2)
    # ---------------------------------------------------------------- Q-scores
    qa = mv.q_scores(V, sub, apix, o_sub)
    ql = qa[Ls]
    q_pocket_res = []
    for k in pres:
        ii = pos[np.flatnonzero((rr["atom_res"] == k) & heavy)]
        ii = ii[ii >= 0]
        v = qa[ii]
        v = v[np.isfinite(v)]
        if len(v):
            q_pocket_res.append(float(v.mean()))
    q_exp_l, q_exp_g = mv.expected_q(res_l), mv.expected_q(res_g)
    out.update(q=_r(np.nanmean(ql) if np.isfinite(ql).any() else None), q_pocket=_r(_med(q_pocket_res)),
               q_expected=q_exp_l, q_expected_global=q_exp_g)
    out["dq"] = _r(out["q"] - q_exp_l) if out["q"] is not None else None
    # ---------------------------------------------------------------- CC_mask (model map at the map's resolution)
    mm = mv.model_map(sub, n, apix, o_sub, dev=CPU)
    mm_res = _lowpass(mm, apix, res_g)
    g = mg.residues(sub)["atom_res"]
    cc = mv.map_model_cc(V, mm_res, xyz_s, apix, res_g, ctx["b_mean"], g, np.zeros(len(sub), np.int64),
                         int(g.max()) + 1 if len(g) else 1, 1)
    pp = pos[np.flatnonzero(np.isin(rr["atom_res"], pres) & heavy)]
    pp = pp[pp >= 0]                                        # (pocket atoms outside the box are not in the box's model)
    pg = np.unique(g[pp]) if len(pp) else np.zeros(0, int)
    out.update(cc=_r(cc["residue_cc"][int(g[Ls[0]])]), cc_pocket=_r(_med(cc["residue_cc"][pg])) if len(pg) else None,
               atom_radius_a=cc["atom_radius_a"])
    # ---------------------------------------------------------------- B, inclusion, density ratio
    bl, bp = float(np.mean(m.b[L])), (float(np.mean(m.b[P])) if len(P) else None)
    out.update(b=_r(bl, 1), b_pocket=_r(bp, 1), b_ratio=_r(bl / bp, 2) if bp and bp > 0 else None)
    vl, vp = _sample(V, xyz_s[Ls]), _sample(V, xyz_s[Ps])
    lev = ctx["contour"]
    out.update(inclusion=_r(float(np.mean(vl >= lev)), 3),
               inclusion_pocket=_r(float(np.mean(vp >= lev)), 3) if len(vp) else None)
    far = torch.ones(n ** 3, dtype=torch.bool)
    far[_region(xyz_s, n, 3.5, apix)] = False
    bg = float(V.reshape(-1)[far].median()) if bool(far.any()) else 0.0
    ml, mp = _med(vl), _med(vp)
    out.update(background=_r(bg, 5), density_ratio=_r((ml - bg) / (mp - bg), 3) if ml is not None and mp is not None
               and mp - bg > 0 else None)
    # ---------------------------------------------------------------- the omit test on the half maps
    atom_z = np.full(len(L), np.nan)
    D, sd_raw, Dk = None, None, []
    if H1 is not None and not len(poly_s):
        out["omit_note"] = "no polymer atoms in the pocket box to scale the model to the half maps: no omit test"
    if H1 is not None and len(poly_s):
        res_o = max(res_l, res_g)
        others = np.ones(len(sub), bool)
        others[lig_all_s] = False
        Mp = _lowpass(mv.model_map(mv.subset(sub, others), n, apix, o_sub, dev=CPU), apix, res_o)
        ML = _lowpass(mv.model_map(mv.subset(sub, ~others), n, apix, o_sub, dev=CPU), apix, res_o)
        h1, h2 = _lowpass(H1, apix, res_o), _lowpass(H2, apix, res_o)
        r_lig = float(np.clip(0.6 * res_o, 1.6, 2.5))
        R_l = _region(xyz_s[Ls], n, r_lig, apix)
        near_l = _region(xyz_s[Ls], n, r_lig + 1.0, apix)
        # the scale of the model to each half: on the voxels about every polymer atom of the box (not the box's edge),
        # the ligand's surroundings left out; the noise: the half maps' difference about the box's atoms
        R_p = _region(xyz_s[poly_s], n, r_lig, apix) if len(poly_s) else torch.zeros(0, dtype=torch.long)
        R_fit = R_p[~torch.isin(R_p, near_l)] if len(R_p) else R_p
        env = _region(xyz_s[np.flatnonzero(~np.isin(el_s, ("H", "D")) & interior)], n, 6.0, apix)
        Dk, fits = [], []
        mpf = Mp.reshape(-1)
        if len(R_fit) < MIN_FIT_VOXELS:                     # (no scale: protein density would read as omit density)
            out["omit_note"] = (f"{len(R_fit)} voxels about the box's polymer atoms to scale the model to the half "
                                f"maps (at least {MIN_FIT_VOXELS}): no omit test")
            R_fit = None
        for h in (h1, h2) if R_fit is not None else ():
            hf = h.reshape(-1)
            # zero: the half map's solvent (voxels farther than 3.5 A from every atom); an intercept fitted on the
            # protein instead came out below the solvent on fibril maps and read the whole solvent as omit density
            a_ = float(hf[far].median()) if int(far.sum()) >= 100 else float(hf.median())
            x, y = mpf[R_fit].double(), hf[R_fit].double() - a_
            s_ = float((x * y).sum() / (x * x).sum().clamp_min(1e-30))
            fits.append((a_, s_))
            Dk.append(h - a_ - s_ * Mp)
    if Dk:
        noise = ((h1 - h2) / 2).reshape(-1)[env if len(env) > 100 else torch.arange(n ** 3)]
        sd = float(noise.std())
        if ctx.get("halves_masked"):                    # (zeros outside the deposited mask: the noise inside it)
            nz = noise[noise != 0]
            sd = float(nz.std()) if len(nz) > 100 else sd
        D = (Dk[0] + Dk[1]) / 2
        a_m, s_m = (fits[0][0] + fits[1][0]) / 2, (fits[0][1] + fits[1][1]) / 2
        hm = (h1 + h2) / 2 - a_m
        atom_z = _sample(D, xyz_s[Ls]) / sd
        prot_z = _sample(hm, xyz_s[Ps]) / sd if len(Ps) else np.zeros(0)
        zl, zp = _med(atom_z), _med(prot_z)
        resid = D - s_m * ML                                    # what the ligand as modelled leaves
        out.update(omit_resolution_a=_r(res_o, 2), omit_noise_sd=_r(sd, 6), omit_z=_r(zl, 2), protein_z=_r(zp, 2),
                   omit_ratio=_r(zl / zp, 3) if zl is not None and zp and zp > 0 else None,
                   half_r=_r(_pearson(Dk[0].reshape(-1)[R_l], Dk[1].reshape(-1)[R_l])),
                   omit_cc=_r(_pearson(D.reshape(-1)[R_l], ML.reshape(-1)[R_l])),
                   residual_z=_r(_med(_sample(resid, xyz_s[Ls]) / sd), 2),
                   omit_fraction_2sd=_r(float(np.mean(atom_z >= 2.0)), 3), protein_scale=_r(s_m, 4),
                   omit_note=f"half maps low-passed to {res_o:.1f} Å; the model of every other atom scaled to each half "
                             f"on {len(R_fit)} voxels about the box's polymer atoms")
        sd_raw = sd
    # ---------------------------------------------------------------- does the density define the pose?
    # (one heavy atom: a turn about its centre moves nothing that is scored - no test; the share is taken against the
    # unrounded Q, so an unchanged pose ties instead of reading below the rounded value)
    if len(Ls) < 2 and int(s.pose_rotations) > 0:
        out["pose_note"] = "one heavy atom: a turn about its centre does not change its fit (no pose test)"
    if int(s.pose_rotations) > 0 and out["q"] is not None and len(Ls) >= 2:
        from scipy.spatial.transform import Rotation
        q_raw = float(np.nanmean(ql))
        near_i = np.flatnonzero(np.linalg.norm(sub.xyz - sub.xyz[Ls].mean(0), axis=1) <= ext / 2 + 6.0)
        near_i = np.union1d(near_i, lig_all_s)
        small = mv.subset(sub, np.isin(np.arange(len(sub)), near_i))
        spos = np.full(len(sub), -1)
        spos[near_i] = np.arange(len(near_i))
        la, lh = spos[lig_all_s], spos[Ls]
        c0 = small.xyz[lh].mean(0)
        qs = []
        for R in Rotation.random(int(s.pose_rotations), random_state=0).as_matrix():
            t = mv.subset(small, np.ones(len(small), bool))
            t.xyz = t.xyz.copy()
            t.xyz[la] = (small.xyz[la] - c0) @ R.T + c0
            q = mv.q_scores(V, t, apix, o_sub)[lh]
            qs.append(float(np.nanmean(q)) if np.isfinite(q).any() else float("nan"))
        qs = np.asarray(qs)
        qs = qs[np.isfinite(qs)]
        if len(qs):
            out.update(pose_q_mean=_r(qs.mean()), pose_q_sd=_r(qs.std()), pose_share=_r(float(np.mean(qs >= q_raw - POSE_TIE_Q)), 3),
                       pose_z=_r((q_raw - qs.mean()) / max(qs.std(), 1e-3), 2), pose_n=int(len(qs)))
    # ---------------------------------------------------------------- per atom
    lrv = _sample(LRc, xyz_s[Ls]) if LRc is not None else np.full(len(L), np.nan)
    out["atoms"] = [dict(atom=str(m.name[i]), element=str(m.element[i]), q=_r(ql[k]), omit_z=_r(atom_z[k], 2),
                         value=_r(vl[k], 5), inside=bool(vl[k] >= lev), b=_r(m.b[i], 1), local_res=_r(lrv[k], 2))
                    for k, i in enumerate(L)]
    out["_pictures"] = dict(V=V, D=D, sd=sd_raw, protein_z=out.get("protein_z"), o_sub=o_sub, n=n,
                            Ls=Ls, sub=sub, lig_all=lig_all_s)
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


# ------------------------------------------------------------------------------------------------- verdict
def verdict(r: dict, t: dict | None = None) -> tuple[str, list, list]:
    """(supported / ambiguous / not supported, the rules that decided it, other concerns) from VERDICT. Not supported
    when any absence rule holds; supported when every support rule holds; otherwise ambiguous with the failed ones."""
    t = dict(VERDICT, **(t or {}))
    z, ratio, dq, hr, occ = (r.get(k) for k in ("omit_z", "omit_ratio", "dq", "half_r", "omit_cc"))
    absent = []
    if z is not None and z < t["omit_z_absent"]:
        absent.append(f"once the rest of the model is subtracted, the half maps hold {z:.1f} noise sd at the ligand's "
                      f"atoms (absent below {t['omit_z_absent']})")
    if occ is not None and occ < t["omit_cc_absent"]:
        absent.append(f"the density left at the ligand does not have its shape (omit CC {occ:.2f}, absent below "
                      f"{t['omit_cc_absent']})")
    if dq is not None and dq < t["dq_absent"]:
        absent.append(f"Q {r['q']:.2f} is {-dq:.2f} below the {r['q_expected']:.2f} expected at "
                      f"{r.get('resolution_used_a') or r.get('local_res_ligand_a') or r.get('resolution_a')} Å "
                      f"(absent beyond {-t['dq_absent']:.2f})")
    if absent:
        return "not supported", absent, _concerns(r, t)
    ok = [("Q", dq is not None and dq >= t["dq_supported"],
           f"Q {r['q']:.2f} vs {r['q_expected']:.2f} expected (supported from {t['dq_supported']:+.2f})"
           if dq is not None else "no Q-score")]
    if z is None:
        ok.append(("omit", False, "no half maps: the omit test (density no other atom explains) could not be made"))
    else:
        ok.append(("omit CC", occ is not None and occ >= t["omit_cc_supported"],
                   f"omit CC {occ:.2f}: the shape of the density left at the ligand (supported from "
                   f"{t['omit_cc_supported']})" if occ is not None else "omit CC not measured"))
        ok.append(("omit ratio", ratio is not None and ratio >= t["omit_ratio_supported"],
                   f"omit density {ratio:.2f} of the protein's (supported from {t['omit_ratio_supported']})"
                   if ratio is not None else "omit ratio not measured (no protein reference)"))
        ok.append(("omit z", z >= t["omit_z_supported"], f"omit z {z:.1f} (supported from {t['omit_z_supported']})"))
        ok.append(("half r", hr is not None and hr >= t["half_r_supported"],
                   f"the half maps' residuals correlate {hr:.2f} in the ligand's region (supported from "
                   f"{t['half_r_supported']})" if hr is not None else "half-map residual correlation not measured"))
    failed = [w for _, good, w in ok if not good]
    if not failed:
        return "supported", [w for _, _, w in ok], _concerns(r, t)
    return "ambiguous", failed, _concerns(r, t)


def _concerns(r: dict, t: dict) -> list:
    c = []
    if r.get("inclusion") is not None and r["inclusion"] < t["inclusion_low"]:
        c.append(f"{100 * r['inclusion']:.0f} % of its atoms inside the contour")
    if r.get("pose_share") is not None and r["pose_share"] >= t["pose_share_high"]:
        c.append(f"{100 * r['pose_share']:.0f} % of {r.get('pose_n')} random turns about its centre fit as well: the "
                 f"density does not define this pose")
    if r.get("local_res_ligand_a") and r["local_res_ligand_a"] > t["local_res_poor_a"]:
        c.append(f"local resolution at the ligand {r['local_res_ligand_a']:.1f} Å")
    if r.get("b_ratio") and r["b_ratio"] > t["b_ratio_high"]:
        c.append(f"B {r['b']:.0f} Å² is {r['b_ratio']:.1f} x its pocket's")
    if r.get("clashes"):
        c.append(f"{r['clashes']} clash{'es' if r['clashes'] > 1 else ''} with the model (worst overlap "
                 f"{r.get('worst_overlap')} Å)")
    g = r.get("geometry") or {}
    if g.get("chirality_inverted"):
        c.append(f"chirality inverted at {', '.join(g['chirality_inverted'])} (against the dictionary)")
    if g.get("missing_atoms"):
        c.append(f"{len(g['missing_atoms'])} dictionary atoms missing")
    if g.get("bond_rmsd") is not None and g["bond_rmsd"] > 0.05:
        c.append(f"bond rmsd {g['bond_rmsd']:.3f} Å against the dictionary")
    if r.get("residual_z") is not None and r["residual_z"] < -2:
        c.append(f"the modelled ligand predicts more density than the half maps hold (residual {r['residual_z']:.1f} sd): "
                 f"partial occupancy or misplaced")
    return c


# ------------------------------------------------------------------------------------------------- the pictures
def _frame(xyz: np.ndarray) -> np.ndarray:
    """The ligand's principal axes (rows: largest spread first); a right-handed frame."""
    c = xyz - xyz.mean(0)
    if len(c) < 3:
        return np.eye(3)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt[2] *= -1
    return vt


def _slab(vol: np.ndarray, o_sub, apix: float, c, ax: np.ndarray, half: float, depth: float, step: float, mode="max",
          zone=None, zone_a: float = 0.0):
    """The map in a slab through c: in-plane axes ax[0], ax[1] (+-half A), its maximum (or minimum) over +-depth A
    along ax[2]; with zone (atom positions, A) only points within zone_a of one of them (others NaN). Returns (image
    (v, u), extent)."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    u = np.arange(-half, half + 1e-6, step)
    w = np.arange(-depth, depth + 1e-6, step)
    U, Vv, W = np.meshgrid(u, u, w, indexing="xy")
    P = c[None] + U.reshape(-1, 1) * ax[0] + Vv.reshape(-1, 1) * ax[1] + W.reshape(-1, 1) * ax[2]
    vx = (P - np.asarray(o_sub)[None]) / apix                                  # x, y, z voxels
    val = ndimage.map_coordinates(vol, vx[:, ::-1].T, order=1, mode="constant", cval=0.0)
    if zone is not None:
        d, _ = cKDTree(zone).query(P, k=1, distance_upper_bound=zone_a)
        val = np.where(np.isfinite(d), val, np.nan)
    val = val.reshape(U.shape)
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)            # (all-NaN columns outside the zone)
        img = np.nanmax(val, 2) if mode == "max" else np.nanmin(val, 2)
    return img, (-half, half, -half, half)


def _element_colour(e: str):
    from .plotstyle import T
    return {"C": T.ink2, "N": T.series[0], "O": T.series[7], "S": T.series[3], "P": T.series[1], "F": T.series[2],
            "CL": T.series[2], "BR": T.series[2], "I": T.series[6]}.get(e.upper(), T.series[4])


def residual_level(protein_z) -> float:
    """The pictures' contour of the omit residual (noise sd): 3, or a quarter of the protein's own density when higher
    (at high resolution the model's imperfect fit to the protein leaves several sd everywhere)."""
    return max(3.0, 0.25 * protein_z) if protein_z else 3.0


ZONE_A = 2.5                    # the pictures' map zone about the ligand's atoms (A), as a model-building program shows it


def _draw_ligand_figure(path: str, r: dict, pics: dict, contour: float, title_: str, sub_: str):
    import matplotlib.pyplot as plt
    import warnings
    from . import modelgeom as mg
    from .plotstyle import T, title
    V, D, sd = pics["V"].numpy(), pics["D"], pics["sd"]
    sub, Ls, apix, o_sub = pics["sub"], pics["Ls"], pics["apix"], pics["o_sub"]
    xyz = sub.xyz
    c = xyz[Ls].mean(0)
    F = _frame(xyz[Ls])
    half = max(6.0, r["extent_a"] / 2 + 4.0)
    step = min(0.25, apix / 2)
    lig_set = set(int(i) for i in pics["lig_all"])
    el = np.char.upper(sub.element.astype(str))
    hv = ~np.isin(el, ("H", "D"))
    bonds = mg.bonds_by_distance(sub)
    near = np.flatnonzero(np.linalg.norm(xyz - c, axis=1) <= half * 1.5)
    rows = 2 if D is not None and sd else 1
    fig, axs = plt.subplots(rows, 3, figsize=(11.5, 0.95 + 3.7 * rows), squeeze=False)
    fig.subplots_adjust(top=1 - 0.95 / fig.get_figheight(), bottom=0.02, left=0.02, right=0.99, wspace=0.05,
                        hspace=0.14)
    views = [(F[0], F[1], F[2], "face-on"), (F[0], F[2], F[1], "edge-on"), (F[1], F[2], F[0], "along its length")]
    Dn = D.numpy() / sd if rows == 2 else None
    pz = pics.get("protein_z")
    lv = residual_level(pz)
    for col, (a0, a1, a2, name) in enumerate(views):
        ax3 = np.stack([a0, a1, a2])
        p = (xyz - c) @ ax3.T
        thick = float(np.abs(p[Ls, 2]).max())
        for row in range(rows):
            ax = axs[row][col]
            ax.set_facecolor(T.surface)
            if row == 0:                                        # the map within ZONE_A of the ligand's atoms
                img, ext = _slab(V, o_sub, apix, c, ax3, half, thick + ZONE_A, step, zone=xyz[Ls], zone_a=ZONE_A)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if np.isfinite(img).any() and np.nanmax(img) >= contour:
                        ax.contourf(np.nan_to_num(img, nan=-1e9), levels=[contour, 1e30], extent=ext, origin="lower",
                                    colors=[T.series[0]], alpha=0.18)
                        ax.contour(np.nan_to_num(img, nan=-1e9), levels=[contour], extent=ext, origin="lower",
                                   colors=[T.series[0]], linewidths=1.2)
                        if np.nanmax(img) >= 2 * contour:
                            ax.contour(np.nan_to_num(img, nan=-1e9), levels=[2 * contour], extent=ext, origin="lower",
                                       colors=[T.series[0]], linewidths=0.7, linestyles="dotted")
                dep = thick + 1.5
            else:                                               # what no other atom explains, the whole slab
                dep = min(thick + 2.0, 4.0)
                pmax, ext = _slab(Dn, o_sub, apix, c, ax3, half, dep, step)
                pmin, _ = _slab(Dn, o_sub, apix, c, ax3, half, dep, step, mode="min")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if (pmax >= lv).any():
                        ax.contourf(pmax, levels=[lv, 1e30], extent=ext, origin="lower", colors=[T.series[2]], alpha=0.25)
                        ax.contour(pmax, levels=[lv], extent=ext, origin="lower", colors=[T.series[2]], linewidths=1.2)
                    if (pmin <= -lv).any():
                        ax.contour(pmin, levels=[-lv], extent=ext, origin="lower", colors=[T.series[7]], linewidths=1.2)
            inslab = near[(np.abs(p[near, 2]) <= dep) & hv[near]]
            ins = set(int(i) for i in inslab)
            for i, j in bonds:
                if i in lig_set and j in lig_set and hv[i] and hv[j]:
                    ax.plot([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], color=T.ink, lw=1.8, zorder=3)
                elif i in ins and j in ins and i not in lig_set and j not in lig_set:
                    ax.plot([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], color=T.ink3, lw=0.7, alpha=0.7, zorder=2)
            for i in Ls:
                ax.scatter([p[i, 0]], [p[i, 1]], s=18, color=_element_colour(el[i]), zorder=4, linewidths=0)
            ax.set_xlim(-half, half)
            ax.set_ylim(-half, half)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            for sp_ in ax.spines.values():
                sp_.set_visible(True)
                sp_.set_color(T.line)
            if row == 0:
                ax.set_title(f"map, {name}: contour {contour:.3g} (dotted 2x) within {ZONE_A:g} Å", fontsize=8.5)
            else:
                ax.set_title(f"unexplained density, {name}: ±{lv:.1f} sd", fontsize=8.5)
        axs[0][col].plot([half - 5.5, half - 0.5], [-half + 0.8] * 2, color=T.ink, lw=2)
        axs[0][col].text(half - 3.0, -half + 1.2, "5 Å", color=T.ink, ha="center", va="bottom", fontsize=8)
    title(fig, title_, sub_)
    fig.savefig(path)
    plt.close(fig)


def ligand_figure(path: str, r: dict, pics: dict, contour: float, title_: str, sub_: str):
    """The ligand's density figure in both themes (x.png dark, x.light.png for reports and printing)."""
    from . import plotstyle as ps
    with ps._lock:
        try:
            for name in ("dark", "light"):
                ps.apply(name)
                _draw_ligand_figure(ps.variant(path, name), r, pics, contour, title_, sub_)
        finally:
            ps.apply(ps.DEFAULT)


# ------------------------------------------------------------------------------------------------- one model + map
def model_frame_fit(project: Project, mj: Job) -> Job | None:
    """The fit that placed a model job's coordinates in the MIRRORED map, or None - the map the model job itself used,
    by the same rule: a fit, its hand_flipped; a RefineModel, modelval.mirrored_fit of its model_job, as its _setup
    (the fit, or the fit behind refinements of that model without a file of their own - a refinement naming a model
    file ends the chain: that file is in the map as it is); a ModelValidate the same unless it names a model file.
    One model_job link alone missed a second refinement."""
    from . import modelval as mv
    try:
        if mj.type in mv.FIT_JOBS:
            return mv.mirrored_fit(project, mj)
        p = mj.params or {}
        if mj.type == "ModelValidate" and str(p.get("model") or "").strip():
            return None
        if mj.type not in ("RefineModel", "ModelValidate") or p.get("model_job") in (None, "", 0):
            return None
        return mv.mirrored_fit(project, project.job(p["model_job"]))
    except KeyError:
        return None


def resolve_pairs(project: Project, job: Job, s: LigandReportSettings) -> list[dict]:
    """The (model, map) pairs of a job: each model job with the map it was fitted / refined / validated in (mirrored
    when a fit placed it in the mirrored map), and the model setting with the map input."""
    from . import modelval as mv
    out = []
    for ref in job.params.get("models") or s.models or ():
        mj = project.job(ref)
        summ = project.summary_of(mj) if mj.status == "finished" else {}
        path = mv.model_file(mj)
        if mj.type == "ModelValidate":
            p = summ.get("model")
            path = pathmap.join(project.root, p) if p else path
        if not path or not os.path.exists(path):
            raise ValueError(f"Ligand report: {mj.name} holds no atomic model")
        map_ref, cls = mj.params.get("map"), int(mj.params.get("cls") or 0)
        map_path = mj.params.get("map_path") or ""
        flipped = model_frame_fit(project, mj) is not None
        if map_ref in (None, "", 0) and not map_path:
            map_ref, cls = job.params.get("map"), int(s.cls or 0)
        if map_ref in (None, "", 0) and not map_path:
            raise ValueError(f"Ligand report: {mj.name} names no map; give the map input")
        o_ = mj.params.get("origin_a")                       # (the frame and resolution the model job was measured in)
        out.append(dict(label=f"{mj.id:03d} {mj.label}" if mj.label else mj.name, model_path=path, map=map_ref,
                        map_path=map_path, cls=cls, flipped=flipped,
                        origin_a=[float(x) for x in o_] if o_ else None,
                        resolution_a=float(mj.params.get("resolution_a") or 0.0),
                        model_job=mj.id))
    if s.model:
        path = mv.model_source(project, s.model, log=lambda *a: None)
        out.append(dict(label=os.path.splitext(os.path.basename(path))[0], model_path=path, map=job.params.get("map"),
                        map_path="", cls=int(s.cls or 0), flipped=False, model_job=None))
    return out


def load_pair(project: Project, pair: dict, s: LigandReportSettings, log=print) -> dict:
    """The model and the maps of a pair: map (sharpened with use_sharpened), half maps, local resolution, apix, origin,
    resolution, contour."""
    from . import modelval as mv
    from .voltools import _read, flip_hand, job_maps
    if pair["map_path"]:
        p = pathmap.join(project.root, pair["map_path"])
        v, apix = _read(p)
        jm = dict(map=v, half1=None, half2=None, apix=apix, source=p, resolution_a=None, name=os.path.basename(p))
        ex = dict(localres=None, contour=None, resolution_a=None)
    else:
        jm = job_maps(project, pair["map"], pair["cls"])
        ex = mv.map_extras(project, pair["map"], pair["cls"])
    vol, apix, src = jm["map"], jm["apix"], jm["source"]
    no_sharp = None                                 # use_sharpened without a sharpened map: said (was silent)
    if s.use_sharpened and not pair["map_path"]:
        from .jobinputs import parse_ref
        mj = project.job(parse_ref(pair["map"])[0])
        sp = mj.find((f"class{jm.get('cls') or 0:02d}_" if jm.get("cls") else "") + "sharpened.mrc")
        if sp:
            vol, apix = _read(sp)
            src = sp
        else:
            no_sharp = f"use_sharpened: {mj.name} has no sharpened map - measured in its unsharpened map"
    n = vol.shape[0]
    origin = np.asarray(pair["origin_a"], float) if pair.get("origin_a") else cube_origin(src, apix, n)
    lr, lr_src = None, None
    if ex.get("localres"):
        lv, la = _read(ex["localres"])
        if lv.shape == vol.shape and abs(la - apix) < 1e-3 * apix:
            lr, lr_src = lv, f"the map job's local-resolution map ({os.path.basename(ex['localres'])})"
    h1, h2 = jm["half1"], jm["half2"]
    notes = [no_sharp] if no_sharp else []
    if pair["flipped"]:
        vol, h1, h2 = (None if x is None else np.asarray(flip_hand(x)) for x in (vol, h1, h2))
        lr = None if lr is None else np.asarray(flip_hand(lr))
        notes.append("the model was placed in the mirrored map: measured in the mirrored map and half maps")
    res = float(s.resolution_a or pair.get("resolution_a") or jm.get("resolution_a") or ex.get("resolution_a") or 0.0)
    m = one_conformer(mv.read_model(pair["model_path"]))
    from . import modelgeom as mg
    if not res:
        if h1 is None:
            raise ValueError(f"{pair['label']}: the map job has no resolution and no half maps; give resolution_a")
        from .abinitio import corrected_masked_fsc
        from .maputil import resolution_from_fsc
        mk = mv.model_mask(m, n, apix, origin, 3.0, 6.0, dev=CPU)
        res = resolution_from_fsc(corrected_masked_fsc(torch.as_tensor(h1), torch.as_tensor(h2), mk).numpy(), n * apix)
        notes.append(f"resolution {res:.2f} Å from the half maps' FSC in the model's mask (the map job has none)")
    vt = torch.as_tensor(np.asarray(vol, np.float32))
    xyz_vox = _vox(m.xyz, origin, apix)
    if s.contour:
        lev, lev_src = float(s.contour), "given"
    elif ex.get("contour") is not None:
        lev, lev_src = float(ex["contour"]), "EMDB recommended"
    else:
        lev, lev_src = mv.volume_contour(vt, m, apix, xyz_vox), "the level enclosing the model's volume"
    inside = (((xyz_vox >= 0) & (xyz_vox <= n - 1)).all(1)).float().mean().item()
    if inside < 0.99:
        notes.append(f"{100 * (1 - inside):.1f} % of the model's atoms lie outside the map's box: is the model in the "
                     f"map's frame?")
    masked = False
    if h1 is None:
        notes.append("the map job has no half maps: no local resolution, pocket FSC or omit test")
    else:
        zero = max(float(np.mean(np.asarray(h) == 0)) for h in (h1, h2))
        masked = zero > MASKED_ZEROS
        if masked:
            notes.append(f"the half maps are masked ({100 * zero:.0f} % of their voxels are exactly 0): their local "
                         f"resolution and pocket FSC near the mask's edge read too fine, so the expected Q is taken at "
                         f"the map's resolution where the local one is finer")
    return dict(model=m, res_index=mg.residues(m), map=np.asarray(vol, np.float32),
                half1=None if h1 is None else np.asarray(h1, np.float32),
                half2=None if h2 is None else np.asarray(h2, np.float32), localres=lr, localres_src=lr_src, apix=apix,
                origin=origin, resolution=res, contour=lev, contour_source=lev_src,
                b_mean=float(np.mean(m.b)) if len(m) else 30.0, map_source=src, map_name=jm.get("name"), notes=notes,
                halves_masked=masked,
                b_constant=bool(len(m) and float(np.ptp(m.b)) < 1e-3))


# ------------------------------------------------------------------------------------------------- files
CSV_COLS = ("model", "map", "ligand", "verdict", "resolution_a", "local_res_ligand_a", "local_res_pocket_a",
            "pocket_fsc_a", "q", "q_expected", "dq", "q_pocket", "cc", "cc_pocket", "b", "b_pocket", "inclusion",
            "b_ratio", "inclusion_pocket", "density_ratio", "omit_z", "protein_z", "omit_ratio", "half_r", "omit_cc", "residual_z",
            "pose_share", "bond_rmsd", "angle_rmsd", "dictionary", "chirality_inverted", "clashes", "covalent_links",
            "heavy_atoms", "pocket_n", "reasons", "concerns", "figure")


def csv_row(r: dict) -> dict:
    g = r.get("geometry") or {}
    return dict({k: r.get(k) for k in CSV_COLS}, bond_rmsd=g.get("bond_rmsd"), angle_rmsd=g.get("angle_rmsd"),
                dictionary=r.get("dictionary_source"), chirality_inverted=" ".join(g.get("chirality_inverted") or []),
                covalent_links="; ".join(r.get("covalent_links") or []), reasons=" | ".join(r.get("reasons") or []),
                concerns=" | ".join(r.get("concerns") or []))


def write_csv(path: str, rows: list):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in rows:
            c = csv_row(r)
            w.writerow(["" if c.get(k) is None else c[k] for k in CSV_COLS])


def write_atoms_csv(path: str, rows: list):
    cols = ("model", "ligand", "atom", "element", "q", "omit_z", "value", "inside", "b", "local_res")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            for a in r.get("atoms") or []:
                w.writerow([r["model"], r["ligand"]] + ["" if a.get(k) is None else a[k] for k in cols[2:]])


def _tag(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", key.replace(":", "_"))


def _write_pocket(project: Project, job: Job, tag: str, pics: dict):
    """The pocket box of the map (pocket_<tag>.mrc) with the model's atoms on its grid (pocket_<tag>_trace.json)."""
    from .importmap import _write
    from .modelval import write_trace
    p = job.out(f"pocket_{tag}.mrc")
    _write(p, pics["V"].numpy(), pics["apix"], pics["o_sub"])
    write_trace(job.out(f"pocket_{tag}_trace.json"), pics["sub"], pics["apix"], pics["o_sub"],
                pathmap.rel(p, project.root))
    return pathmap.rel(p, project.root)


# ------------------------------------------------------------------------------------------------- the job
@logged
def run_ligand_report(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, LigandReportSettings)
    t0 = time.time()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    pairs = resolve_pairs(project, job, s)
    rows, models, warnings = [], [], []
    tags: set = set()                                 # (file names in use: two keys that read alike once made safe -
    for pair in pairs:                                # chains A.B and A_B - wrote over each other's figure and pocket)
        log(f"[ligand] {pair['label']}: {os.path.basename(pair['model_path'])}")
        ctx = load_pair(project, pair, s, log=log)
        capped: dict = {}
        lim = int(s.max_ligands or MAX_LIGANDS)
        ligs = find_ligands(ctx["model"], s.ligands, s.include_common, lim, info=capped)
        if capped.get("left_out"):
            warnings.append(f"{pair['label']}: {capped['left_out']} of the selected {capped['found']} ligands left out "
                            f"(max_ligands {lim}; waters by a wildcard count towards it - name them "
                            f"chain:HOH:number to keep each)")
        info = dict(label=pair["label"], model=project.rel(pair["model_path"]) if pair["model_path"].startswith(
            str(project.root)) else pair["model_path"], map=project.rel(ctx["map_source"]), map_name=ctx["map_name"],
            resolution_a=_r(ctx["resolution"], 2), contour=_r(ctx["contour"], 5), contour_source=ctx["contour_source"],
            apix=_r(ctx["apix"], 4), box=int(ctx["map"].shape[0]), half_maps=ctx["half1"] is not None,
            ligands=len(ligs), notes=ctx["notes"], model_job=pair["model_job"])
        if ctx["b_constant"]:
            ctx["notes"].append("every atom has the same B: the B comparison says nothing")
        models.append(info)
        warnings += [f"{pair['label']}: {w}" for w in ctx["notes"]]
        if not ligs:
            warnings.append(f"{pair['label']}: no ligand found" + (f" matching {s.ligands!r}" if s.ligands else
                                                                   " (waters, ions, additives, lipids and glycans "
                                                                   "are left out unless named)"))
            continue
        log(f"[ligand] {len(ligs)} ligand{'s' if len(ligs) != 1 else ''}: "
            + ", ".join(x["key"] for x in ligs[:12]) + (" ..." if len(ligs) > 12 else "")
            + f"; map {ctx['map'].shape[0]}^3 at {ctx['apix']:.3f} Å, {ctx['resolution']:.2f} Å, contour "
              f"{ctx['contour']:.4g} ({ctx['contour_source']})")
        dics = {}
        for lig in ligs:
            r = measure(ctx, lig, s, log=log)
            if lig["name"] not in dics:
                dics[lig["name"]] = dictionary_for(project, lig["name"], s, log=log)
            dic, dsrc = dics[lig["name"]]
            r["geometry"] = ligand_geometry(ctx["model"], lig, dic)
            r["dictionary_source"] = dsrc
            pics = r.pop("_pictures")
            pics["apix"] = ctx["apix"]
            near = np.setdiff1d(np.flatnonzero(np.linalg.norm(ctx["model"].xyz - ctx["model"].xyz[lig["atoms"]].mean(0),
                                                              axis=1) <= r["extent_a"] / 2 + 8.0), lig["all"])
            r.update(ligand_contacts(ctx["model"], lig, near))
            r.update(model=pair["label"], map=info["map"], ligand=lig["key"], resolution_a=info["resolution_a"],
                     contour=info["contour"], contour_source=ctx["contour_source"])
            word, why, also = verdict(r)
            r.update(verdict=word, reasons=why, concerns=also)
            tag = base = (_tag(pair["label"]) + "_" if len(pairs) > 1 else "") + _tag(lig["key"])
            k = 1
            while tag in tags:
                k += 1
                tag = f"{base}_{k}"
            tags.add(tag)
            fig = job.out(f"ligand_{tag}.png")
            try:
                ligand_figure(fig, r, pics, ctx["contour"], f"{lig['key']} · {word}",
                              f"{pair['label']} · Q {r['q']} (expected {r['q_expected']}) · omit z {r.get('omit_z')} · "
                              f"local res. {r.get('local_res_ligand_a')} Å · contour {ctx['contour']:.3g}")
                r.update(figure=project.rel(fig), picture_zone_a=ZONE_A, picture_level_sd=_r(residual_level(r.get("protein_z")), 2))
            except Exception as e:                      # noqa: BLE001 - the numbers stand without the picture
                r["figure"] = None
                warnings.append(f"{lig['key']}: picture failed ({e})")
            try:
                r["pocket_map"] = _write_pocket(project, job, tag, pics)
            except Exception as e:                      # noqa: BLE001
                r["pocket_map"] = None
                warnings.append(f"{lig['key']}: pocket map not written ({e})")
            log(f"[ligand] {lig['key']}: {word} - Q {r['q']} (exp. {r['q_expected']}), CC {r['cc']}, local res. "
                f"{r.get('local_res_ligand_a')} Å, pocket FSC {r.get('pocket_fsc_a')} Å, omit z {r.get('omit_z')} "
                f"(ratio {r.get('omit_ratio')}, half r {r.get('half_r')}), inclusion {r['inclusion']}, "
                f"pose share {r.get('pose_share')} ({r['seconds']:.1f} s)")
            rows.append(r)
    write_csv(job.out("ligands.csv"), rows)
    write_atoms_csv(job.out("ligand_atoms.csv"), rows)
    with open(job.out("ligands.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(dict(models=models, ligands=rows, thresholds=VERDICT, settings=params_of(s),
                                 definitions=DEFINITIONS)), f)
    counts = {k: sum(r["verdict"] == k for r in rows) for k in ("supported", "ambiguous", "not supported")}
    summ = dict(models=len(models), ligands=len(rows), **{k.replace(" ", "_"): v for k, v in counts.items()},
                table=[dict(model=r["model"], ligand=r["ligand"], verdict=r["verdict"], q=r["q"], q_expected=r["q_expected"],
                            cc=r["cc"], local_res_a=r.get("local_res_ligand_a"), pocket_fsc_a=r.get("pocket_fsc_a"),
                            omit_z=r.get("omit_z"), omit_ratio=r.get("omit_ratio"), inclusion=r["inclusion"])
                       for r in rows[:40]],
                resolution_a=models[0]["resolution_a"] if len(models) == 1 else None,
                warnings=warnings, seconds=round(time.time() - t0, 1))
    log(f"[ligand] {len(rows)} ligands: {counts['supported']} supported, {counts['ambiguous']} ambiguous, "
        f"{counts['not supported']} not supported ({summ['seconds']:.0f} s)")
    project.set_status(job, "finished", _jsonable(summ))
    return summ


DEFINITIONS = dict(
    q="mean Q-score of the ligand's heavy atoms (MapQ's definition, sigma 0.4 Å, trilinear; modelval.q_scores)",
    q_expected="Q expected of a well-fitted model at the ligand's local resolution (MapQ's sigma-0.4 line)",
    cc="CC_mask of the ligand residue: voxels within the atom radius of its atoms, model map at the map's resolution",
    local_res="windowed half-map FSC 0.143 (localres.py), median at the ligand's atoms / over the pocket mask",
    pocket_fsc="half-map FSC in the pocket mask (3 Å about the ligand and pocket atoms, 6 Å edge), corrected for the "
               "mask by phase randomisation, 0.143",
    inclusion="share of the ligand's heavy atoms at or above the contour",
    density_ratio="(median map value at the ligand's atoms - solvent) / (median at the pocket residues' atoms - solvent)",
    omit_z="median at the ligand's atoms of the half maps' mean minus the scaled model map of every other atom, in sd "
           "of the half maps' noise ((h1 - h2) / 2 in the pocket); low-passed to the ligand's local resolution",
    omit_ratio="omit z over the pocket protein's own density in the same units",
    half_r="correlation of the two half maps' omit residuals in the ligand's region (independent halves)",
    omit_cc="correlation of the omit residual with the ligand's model map in its region (shape)",
    residual_z="half maps minus the whole model (ligand included) at the ligand's atoms, in noise sd: < 0 the model "
               "predicts more than is there",
    pose_share="share of random turns of the ligand about its centre whose Q is at least the deposited pose's",
)


def _jsonable(o):
    from .modelval import _jsonable as j
    return j(o)


# ------------------------------------------------------------------------------------------------- batch over jobs
def batch(project: Project, jobs) -> list[dict]:
    """The ligand rows of finished Ligand report jobs (one table over several complexes of a target): each row of
    their ligands.json with job = the job's name. A pure read."""
    rows = []
    for ref in jobs:
        j = project.job(ref)
        p = j.find("ligands.json")
        if j.type != "LigandReport" or not p:
            continue
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        for r in d.get("ligands") or []:
            r = {k: v for k, v in r.items() if k not in ("atoms", "pocket_fsc")}
            r["job"] = j.name
            rows.append(r)
    return rows


def batch_csv(rows: list) -> str:
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    cols = ("job",) + CSV_COLS
    w.writerow(cols)
    for r in rows:
        c = dict(csv_row(r), job=r.get("job"))
        w.writerow(["" if c.get(k) is None else c[k] for k in cols])
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------- job report section
def report_section(project: Project, j: Job, s: dict) -> dict | None:
    """The jobreport section of a Ligand report job (a pure read of its ligands.json): the table with each value's
    source, the verdict rules, and per ligand the rules that decided it and the other concerns."""
    from .jobreport import NA, _kv, _rel, _sec, _table, fmt
    if j.type != "LigandReport":
        return None
    p = j.find("ligands.json")
    if not p:
        return None
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    src = _rel(project, p)
    L = d.get("ligands") or []

    def v(x, unit=""):
        return NA if x is None else fmt(x, unit)
    multi = len(d.get("models") or []) > 1
    rows = [([r["ligand"]] + ([r["model"]] if multi else []) +
             [r["verdict"], v(r.get("local_res_ligand_a")), v(r.get("pocket_fsc_a")), v(r.get("q")),
              v(r.get("q_expected")), v(r.get("cc")), v(r.get("omit_ratio")), v(r.get("omit_cc")), v(r.get("inclusion")),
              str(r.get("clashes", NA)),
              v((r.get("geometry") or {}).get("bond_rmsd")) if (r.get("geometry") or {}).get("dictionary")
              else "no dictionary"]) for r in L]
    head = ["Ligand"] + (["Model"] if multi else []) + ["Verdict", "Local res. (Å)", "Pocket FSC (Å)", "Q", "Q expected",
                                                         "CC", "Omit ratio", "Omit CC", "Inclusion", "Clashes",
                                                         "Bond rmsd (Å)"]
    k0 = 3 if multi else 2
    blocks = [_table(head, rows, src=src, title="Ligands", num_cols=tuple(range(k0, len(head))),
                     note="Local res.: windowed half-map FSC at the ligand's atoms. Q expected: at that local "
                          "resolution (the map's when the half maps are masked or correlate to Nyquist). Omit ratio / "
                          "CC: density in the half maps that no other atom of the model explains, against the "
                          "protein's and the ligand's shape. Every number, with omit z, half r, map ratio and B ratio, "
                          "is in ligands.csv; the verdict rules are listed below.")]
    blocks.append(_kv([(k.replace("_", " "), fmt(x)) for k, x in (d.get("thresholds") or VERDICT).items()], src=src,
                      title="Verdict thresholds"))
    mods = d.get("models") or []
    blocks.append(_table(["Model", "Map", "Resolution (Å)", "Contour", "Contour from", "Half maps"],
                         [[m["label"], m["map"], v(m.get("resolution_a")), v(m.get("contour")), m.get("contour_source"),
                           "yes" if m.get("half_maps") else "no"] for m in mods], src=src, title="Models and maps"))
    for r in L:
        txt = f"{r['ligand']}: {r['verdict']}. " + " ".join(f"{w}." for w in r.get("reasons") or [])
        if r.get("concerns"):
            txt += " Also: " + "; ".join(r["concerns"]) + "."
        blocks.append(dict(type="text", text=txt))
    return _sec("ligands", "Ligands", *blocks)


def key(s: dict) -> str:
    if "ligands" not in s:
        return ""
    if not s["ligands"]:
        return "no ligands"
    return (f"{s['ligands']} ligand{'s' if s['ligands'] != 1 else ''}: {s.get('supported', 0)} supported, "
            f"{s.get('ambiguous', 0)} ambiguous, {s.get('not_supported', 0)} not supported")


def spec():
    """The LigandReport entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("LigandReport", "the evidence for each bound ligand of an atomic model in its map: local resolution "
                   "and FSC in the pocket, Q-score against the expected Q, CC, B, atom inclusion, density in the half "
                   "maps that no other atom explains (omit test), whether the density defines the pose, geometry "
                   "against a dictionary, clashes; a verdict per ligand and one table over several models",
                   LigandReportSettings,
                   (Input("map", (), optional=True, kind="map",
                          doc="the map (and half maps) the model sits in; not needed for model jobs that name their map"),
                    Input("models", MODEL_INPUTS, optional=True, many=True, setting=True,
                          doc="model jobs (fits, refinements, validations), each with its own map: one table over all")),
                   ligand_report_job, run_ligand_report, key=key, holds=())
