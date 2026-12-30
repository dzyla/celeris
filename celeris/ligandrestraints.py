# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""LigandRestraints: restraint dictionaries (monomer-library mmCIF, ligandcif.py) for new compounds, as a job.

`compounds` holds one compound per line, a SMILES alone (named LG1, LG2, ...) or `CODE source`:
    LIG1  CC(=O)Nc1ccc(O)cc1             a SMILES, written as the compound is in the complex (its formal charges are the
                                         user's statement of the protonation state; nothing is protonated or guessed)
    ATP   ccd                            the PDB Chemical Component Dictionary entry of that code (fetched once, cached)
    DRG2  ccd:HEM                        the entry of another code, kept under this code
    DRG3  ligands/drg3.sdf               an SDF / MOL / MOL2 file of the project (2D or 3D), or a chem_comp .cif (an
                                         AceDRG / Grade dictionary is read, checked and kept as it is)
With a model (a model job, or `model`: a PDB id or file) whose residue of that code is found, the dictionary takes the
model residue's atom names (matched to the SMILES by substructure, so the restraints address the atoms of the file that
is refined), the hand of chiral centres the SMILES leaves open from the model's ligand, and the job compares that
ligand's bonds, angles, torsions, chirality and planes with the restraints (check.csv); a centre the SMILES fixes stays
as written and a model of the other hand is reported. Without a model the atoms are named by element and count.

Outputs: ligand_restraints/<CODE>.cif + ligand_restraints.json (the list RefineModel and the editor read: a RefineModel
with this job as its `ligand_job` input, and Exemplar, which offers the dictionaries of finished jobs of this type, use
them), compounds.csv / .json (per compound: formula, net charge as written, rotatable bonds, rings, chiral centres
assigned / open, double bonds with open geometry, protonation and tautomer alternatives LISTED, never chosen, the force
field used, warnings), check.csv (model ligand against its restraints), compound_<CODE>.png.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np

from . import ligandcif as lc
from . import pathmap
from .jobspec import params_of, settings_of
from .project import Job, Project, logged

MAX_COMPOUNDS = 200
FILE_EXT = (".sdf", ".mol", ".mol2", ".cif", ".mmcif")
CONFORMERS_MAX = 100
MACROCYCLE_SIZE = 12
MAX_MATCHES = 1000                    # substructure matches compared for a symmetric compound's pairing of centres
CIS_AMIDE_DEG = 30.0                  # |O=C-N-X| below this: a cis amide
BOND_BAD_A, ANGLE_BAD_DEG, TORSION_BAD_DEG = 0.10, 10.0, 60.0    # a model ligand's value this far from its restraint is listed
PLANE_BAD_A = 0.15


@dataclass
class LigandRestraintsSettings:
    compounds: str = ""             # one compound per line: a SMILES alone (named LG1, LG2, ...) or `CODE source`: a SMILES (as the compound is in the complex: its
                                    # formal charges are the protonation state you state), `ccd` / `ccd:XYZ` (the PDB
                                    # Chemical Component Dictionary entry of the code or of XYZ), or a project file
                                    # (.sdf / .mol / .mol2 / a chem_comp .cif). CODE: 1-5 letters / digits, the residue
                                    # name in the model
    model: str = ""                 # a model with the ligands: a PDB id (downloaded) or a .pdb / .cif file; empty: the
                                    # model of the model_job input, else none. Its residues named like a CODE give the
                                    # dictionary the model's atom names and the hand of centres the SMILES leaves open,
                                    # and are checked against the restraints
    charges: str = ""               # the net charge you expect per compound (LIG1=-1, LIG2=0, comma-separated): the job
                                    # refuses a compound whose SMILES has another charge; empty: not checked
    conformers: int = 10            # ETKDG conformers per compound; the lowest MMFF94 energy one gives the torsion targets
    torsions: str = "rotatable"     # rotatable: one torsion restraint per rotatable bond, from that conformer (esd 20 deg);
                                    # off: none for the rotatable bonds (what cis_trans restrains stays)
    cis_trans: str = "on"           # on: a dihedral restraint for each double bond whose E / Z the SMILES states (0 or 180 deg,
                                    # from the SMILES, not from the model) and for each secondary acyclic amide (trans or cis as
                                    # the conformer has it, esd 10 deg); off: neither (planarity only)
    seed: int = 0                   # the embedding's random seed


# ------------------------------------------------------------------------------------------------- the settings
_CHARGE = re.compile(r"\s*([A-Za-z0-9]{1,5})\s*[=:]\s*([+-]?\d+)\s*")


def parse_charges(text: str) -> dict:
    out = {}
    for part in [p for p in re.split(r"[,;\n]", str(text or "")) if p.strip()]:
        m = _CHARGE.fullmatch(part)
        if not m:
            raise ValueError(f"charges: '{part.strip()}' is not CODE=number (LIG1=-1)")
        out[m.group(1).upper()] = int(m.group(2))
    return out


COMPOUND_FORMAT = ("one compound per line: a SMILES alone (it is named LG1, LG2, ...), or CODE then its SMILES, "
                   "or CODE ccd (the PDB Chemical Component Dictionary entry of CODE), or ccd:XYZ, or a project file "
                   "(.sdf, .mol, .mol2, .cif); CODE is 1-5 letters or digits")


def _reads_as_smiles(tok: str) -> bool:
    """RDKit reads the token as a molecule (False when RDKit is not installed or the token is not a SMILES)."""
    if not lc.have_rdkit():
        return False
    try:
        from rdkit import RDLogger
        Chem, _AllChem = lc._rdkit()
        RDLogger.DisableLog("rdApp.*")
        return Chem.MolFromSmiles(tok) is not None
    except Exception:                              # noqa: BLE001
        return False


def parse_lines(text: str, avoid=()) -> list:
    """[{code, source, assigned, line}] from the settings text. A line is `CODE source` (two or more words), or one word:
    `ccd:XYZ` (code XYZ), a project file name, or a SMILES alone. A one-word line that is a valid code is a SMILES when
    RDKit reads it as a molecule (CCO, CO, Cl; write `CODE ccd` for the dictionary entry then) and else the CCD entry of
    that code (ATP, HEM); a word that is a residue name of the model (`avoid`: SIN, CPS, CSO read as SMILES too) is that
    code's CCD entry. A SMILES alone or a file alone gets the first of LG1, LG2, ... not used by a line of the list,
    by `avoid` (the residue names of the model) or by the restraint library."""
    rows, seen = [], set()
    named = {str(c).upper() for c in avoid}
    for n, ln in enumerate(str(text or "").splitlines(), 1):
        ln = ln.split(" #")[0].strip() if not ln.lstrip().startswith("#") else ""
        if not ln:
            continue
        parts = ln.split(None, 1)
        row = dict(code=None, source=ln, assigned=False, line=n)
        if len(parts) > 1:
            code = parts[0].upper()
            if not lc.CODE_RE.fullmatch(code):
                raise ValueError(f"compounds, line {n}: '{parts[0]}' is not a code (1-5 letters or digits). {COMPOUND_FORMAT}")
            row.update(code=code, source=parts[1].strip())
        elif ln.lower().startswith("ccd:"):
            code = ln[4:].strip().upper()
            if not lc.CODE_RE.fullmatch(code):
                raise ValueError(f"compounds, line {n}: '{ln}': a CCD code is 1-5 letters or digits. {COMPOUND_FORMAT}")
            row.update(code=code, source="ccd:" + code)
        elif os.path.splitext(ln)[1].lower() in FILE_EXT:
            row["assigned"] = True
        elif lc.CODE_RE.fullmatch(ln.upper()) and (ln.upper() in named or not _reads_as_smiles(ln)):
            row.update(code=ln.upper(), source="ccd")
        else:
            if lc.have_rdkit() and not _reads_as_smiles(ln):
                raise ValueError(f"compounds, line {n}: '{ln[:60]}' is neither a SMILES RDKit can read nor a code. {COMPOUND_FORMAT}")
            row["assigned"] = True
        if row["code"] is not None:
            if row["code"] in seen:
                raise ValueError(f"compounds, line {n}: {row['code']} is given twice")
            seen.add(row["code"])
        rows.append(row)
    if len(rows) > MAX_COMPOUNDS:
        raise ValueError(f"compounds: {len(rows)} compounds; at most {MAX_COMPOUNDS} per job")
    if any(r["assigned"] for r in rows):
        taken = set(seen) | {str(c).upper() for c in avoid}
        try:
            from . import restraints
            taken |= set(restraints.library()["monomers"])
        except Exception:                          # noqa: BLE001 - the list's own codes still hold
            pass
        k = 0
        for r in rows:
            if r["assigned"]:
                k += 1
                while f"LG{k}" in taken:
                    k += 1
                r["code"] = f"LG{k}"
                taken.add(r["code"])
    return rows


def parse_compounds(text: str, avoid=()) -> list:
    """[(CODE, source)] from the settings text (parse_lines); a repeated code, a bad code or a line that is not a compound
    is refused."""
    return [(r["code"], r["source"]) for r in parse_lines(text, avoid)]


def source_kind(src: str) -> tuple:
    """(kind, value): ccd / file / smiles."""
    s = src.strip()
    if s.lower() == "ccd":
        return "ccd", ""
    if s.lower().startswith("ccd:"):
        v = s[4:].strip().upper()
        if not re.fullmatch(r"[A-Z0-9]{1,5}", v):
            raise ValueError(f"'{s}': a CCD code is 1-5 letters or digits")
        return "ccd", v
    if os.path.splitext(s.split()[0])[1].lower() in FILE_EXT and " " not in s:
        return "file", s
    return "smiles", s


def make_job(project: Project, model_job=None, s: LigandRestraintsSettings | None = None, label: str = "") -> Job:
    s = s or LigandRestraintsSettings()
    comps = parse_compounds(s.compounds)
    if not comps:
        raise ValueError("Ligand restraints: give at least one compound. " + COMPOUND_FORMAT)
    for _c, src in comps:
        source_kind(src)
    parse_charges(s.charges)
    if not 1 <= int(s.conformers) <= CONFORMERS_MAX:
        raise ValueError(f"conformers: 1 - {CONFORMERS_MAX}")
    if s.torsions not in ("rotatable", "off"):
        raise ValueError("torsions: rotatable or off")
    if str(s.cis_trans).lower() not in ("on", "off"):
        raise ValueError("cis_trans: on or off")
    if any(source_kind(src)[0] != "ccd" and source_kind(src)[0] != "file" for _c, src in comps) and not lc.have_rdkit():
        raise ValueError("Ligand restraints: a SMILES needs RDKit (pip install rdkit); a CCD code or a dictionary file does not")
    params, ins = params_of(s), []
    if model_job not in (None, "", 0):
        from .jobinputs import need
        j = need(project, model_job, kinds=("model",), who="LigandRestraints")
        params["model_job"] = j.id
        ins.append(j)
    codes = [c for c, _ in comps]
    return project.new_job("LigandRestraints", params, ins, label or (codes[0] if len(codes) == 1 else f"{len(codes)}compounds"))


# ------------------------------------------------------------------------------------------------- the molecule
def _canon(Chem, mol) -> str:
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol))
    except Exception:                              # noqa: BLE001
        return ""


# ionisable groups: (label, SMARTS of the group as written, how it is written, the other state). Listed, never chosen.
GROUPS = (
    ("carboxylic acid", "[CX3](=O)[OX2H1]", "neutral COOH", "carboxylate COO-"),
    ("carboxylate", "[CX3](=O)[OX1-]", "COO-", "neutral COOH"),
    ("aliphatic amine", "[NX3;!$(N-[#6]=[#7,#8,#16]);!$(N-a);!$(N-S);!$(N-[#7,#8]);!$(N#*);!$(N=*);H0,H1,H2;+0]", "neutral",
     "protonated ammonium"),
    ("ammonium", "[NX4+;!$(N~[#7,#8]);H1,H2,H3]", "protonated", "neutral amine"),
    ("amidine / guanidine", "[NX3;!$(NC=O)]C(=[NX2;!$(NC=O)])", "neutral", "protonated amidinium / guanidinium"),
    ("amidinium / guanidinium", "[NX3]C(=[NX3+])", "protonated", "neutral"),
    ("imidazole", "c1nc[nH]c1", "neutral", "imidazolium (protonated at the other N), or the N1 / N3 tautomer"),
    ("imidazolium", "c1[nH]c[nH+]c1", "protonated", "neutral imidazole"),
    ("pyridine-type N", "[nX2;r6;!$(n(:c):n)]", "neutral", "pyridinium"),
    ("tetrazole", "c1nn[nH]n1", "neutral NH", "tetrazolate"),
    ("acyl sulfonamide / sulfonamide NH", "[NX3H1](S(=O)=O)C=O", "neutral", "deprotonated"),
    ("phosphate / phosphonate", "P(=O)[OX2H1]", "neutral P-OH", "P-O-"),
    ("phosphate anion", "P(=O)[OX1-]", "P-O-", "neutral P-OH"),
    ("sulfonic acid", "S(=O)(=O)[OX2H1]", "neutral", "sulfonate"),
    ("phenol", "c[OX2H1]", "neutral OH", "phenolate"),
    ("thiol", "[SX2H1]", "neutral SH", "thiolate"),
)


def protonation_alternatives(Chem, mol) -> list:
    """[{group, count, written, alternative}] of the ionisable groups the molecule holds; the state written is the user's,
    the other one is listed only."""
    out = []
    for label, sma, written, alt in GROUPS:
        q = Chem.MolFromSmarts(sma)
        if q is None:
            continue
        n = len(mol.GetSubstructMatches(q))
        if n:
            out.append(dict(group=label, count=n, written=written, alternative=alt))
    return out


def tautomer_alternatives(Chem, mol, limit: int = 5) -> list:
    """Canonical SMILES of tautomers RDKit's enumerator finds other than the one written (at most `limit`), listed only."""
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        en = rdMolStandardize.TautomerEnumerator()
        me = en.Enumerate(mol)
        mine = _canon(Chem, mol)
        out = sorted({Chem.MolToSmiles(t) for t in me} - {mine})
        return out[:limit] + (["..."] if len(out) > limit else [])
    except Exception:                              # noqa: BLE001
        return []


def analyse(mol) -> dict:
    """What the structure says before any geometry: formula, net charge as written, heavy atoms, rotatable bonds, rings,
    chiral centres assigned / open, double bonds with open geometry, metals, macrocycle, amides, alternatives."""
    Chem, _ = lc._rdkit()
    from rdkit.Chem import rdMolDescriptors as D
    heavy = Chem.RemoveHs(mol)
    info = dict(formula=D.CalcMolFormula(heavy), charge=int(sum(a.GetFormalCharge() for a in heavy.GetAtoms())),
                heavy_atoms=heavy.GetNumHeavyAtoms(), rotatable_bonds=int(D.CalcNumRotatableBonds(heavy)),
                rings=int(D.CalcNumRings(heavy)), aromatic_rings=int(D.CalcNumAromaticRings(heavy)))
    sizes = [len(r) for r in heavy.GetRingInfo().AtomRings()]
    info["macrocycle"] = bool(sizes) and max(sizes) >= MACROCYCLE_SIZE
    info["metals"] = sorted({a.GetSymbol().upper() for a in heavy.GetAtoms() if a.GetSymbol().upper() in lc.METALS})
    amide = Chem.MolFromSmarts("[CX3](=O)[NX3]")
    info["amides"] = len(heavy.GetSubstructMatches(amide))
    cen, bonds = [], []
    try:
        for si in Chem.FindPotentialStereo(heavy):
            spec = str(si.specified).split(".")[-1].lower() == "specified"
            if "tetrahedral" in str(si.type).lower():
                if not lc.resonance_centre(heavy.GetAtomWithIdx(si.centeredOn)):     # (a phosphate's P)
                    cen.append((si.centeredOn, spec))
            elif "double" in str(si.type).lower():
                bonds.append((si.centeredOn, spec))
    except Exception:                              # noqa: BLE001
        for c, lab in lc._centres(Chem, heavy):
            cen.append((c, lab != "?"))
    info["chiral_centres"] = len(cen)
    info["chiral_assigned"] = sum(1 for _, ok in cen if ok)
    info["chiral_open"] = sum(1 for _, ok in cen if not ok)
    info["double_bonds_open"] = sum(1 for _, ok in bonds if not ok)
    info["canonical_smiles"] = _canon(Chem, mol)
    info["protonation_alternatives"] = protonation_alternatives(Chem, heavy)
    info["tautomers"] = tautomer_alternatives(Chem, heavy)
    return info


def conformer_facts(E: dict) -> dict:
    """From the dictionary's own coordinates: cis amides (O=C-N-X, X a heavy atom) in the conformer the torsions come
    from, and the conformer's torsion count."""
    el = dict(zip(E["atoms"], E["el"]))
    X = dict(zip(E["atoms"], np.asarray(E["xyz"], float)))
    nb: dict = {}
    for a, b, *_ in E["bonds"]:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    cis = 0
    for c in [c for c in E["atoms"] if el[c] == "C"]:
        for n in [n for n in nb.get(c, []) if el[n] == "N"]:
            o = [x for x in nb[c] if el[x] == "O"]
            r_ = [x for x in nb[c] if x != n and el[x] not in ("O", "H")]
            if not o or not r_:
                continue
            xs = [x for x in nb[n] if x != c and el[x] != "H"]
            if len(xs) != 1:                          # (a tertiary amide has one X cis to R whatever it does; not counted)
                continue
            for x in xs:                              # R-C(=O)-N-X: cis when R and X are on one side
                if abs(lc._dihedral(np.array([X[r_[0]], X[c], X[n], X[x]]), 0, 1, 2, 3)) < CIS_AMIDE_DEG:
                    cis += 1
    return dict(cis_amides=cis)


# ------------------------------------------------------------------------------------------------- the model's ligand
@dataclass
class Reference:
    """What the model gives a compound: the residue's atom names, hand and coordinates by name."""
    names: dict          # RDKit atom index (of the reference molecule) -> model atom name
    mol: object          # the reference molecule: the residue's heavy atoms with the SMILES's bond orders, one conformer
    key: str
    xyz: dict            # atom name -> xyz
    copies: int
    mismatch: list       # centres the SMILES fixes whose model hand differs: [(atom name, SMILES label, model label)]
    note: str = ""
    isomers: list = field(default_factory=list)    # double bonds the SMILES states that the model's ligand has as the
    #                                                other isomer: [(atom=atom names, the SMILES' E / Z)]


def _model_names(model) -> set:
    """The residue names of the model's ligands (codes a compound given without one must not take)."""
    if model is None:
        return set()
    try:
        from .ligandreport import find_ligands
        return {x["name"] for x in find_ligands(model, "", include_common=True, max_ligands=1000)}
    except Exception:                              # noqa: BLE001
        return set()


def _ligand_residue(model, code: str):
    from .ligandreport import find_ligands
    ligs = find_ligands(model, code, include_common=True, max_ligands=1000)
    ligs = [x for x in ligs if x["name"] == code]
    if not ligs:
        return None, 0
    ligs.sort(key=lambda x: -len(x["atoms"]))
    return ligs[0], len(ligs)


def model_reference(model, code: str, template) -> tuple:
    """(Reference | None, why not): the model residue `code` as an RDKit molecule with the bond orders and charges of the
    template (the compound's SMILES, heavy atoms), its own atom names and coordinates; its chiral hand and double-bond
    geometry from the coordinates."""
    Chem, AllChem = lc._rdkit()
    lig, copies = _ligand_residue(model, code)
    if lig is None:
        return None, f"no residue {code} in the model"
    idx = [int(i) for i in lig["atoms"]]
    el = [str(model.element[i]).strip().capitalize() for i in idx]
    X = np.asarray(model.xyz, float)[idx]
    tmpl = Chem.RemoveHs(template)
    if tmpl.GetNumHeavyAtoms() != len(idx):
        return None, (f"the model's {code} has {len(idx)} heavy atoms, the compound {tmpl.GetNumHeavyAtoms()}: "
                      f"atoms named as in the dictionary, not as in the model")
    pt = Chem.GetPeriodicTable()
    rw = Chem.RWMol()
    for e in el:
        rw.AddAtom(Chem.Atom(e))
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            d = float(np.linalg.norm(X[i] - X[j]))
            if d < pt.GetRcovalent(el[i]) + pt.GetRcovalent(el[j]) + 0.45:
                rw.AddBond(i, j, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    conf = Chem.Conformer(len(idx))
    for i, x in enumerate(X):
        conf.SetAtomPosition(i, [float(v) for v in x])
    mol.AddConformer(conf, assignId=True)
    try:
        ref = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
    except Exception as e:                         # noqa: BLE001
        return None, f"the model's {code} does not match the compound's structure ({str(e)[:80]})"
    nm_ = [str(model.name[i]).strip() for i in idx]
    dup = sorted({n for n in nm_ if nm_.count(n) > 1})
    if dup:
        return None, (f"the model's {code} repeats atom name(s) {', '.join(dup[:4])}{' ...' if len(dup) > 4 else ''} "
                      f"(an alternate conformation, or two atoms named alike): atoms named by element and count; rename "
                      f"them in the model to take its names")
    for a, i in zip(ref.GetAtoms(), idx):
        a.SetProp("name", str(model.name[i]).strip())
    try:
        Chem.AssignStereochemistryFrom3D(ref)
    except Exception:                              # noqa: BLE001
        pass
    mismatch, isomers = [], []
    # template atom k <-> reference atom match[k]: a symmetric compound (a meso one: the two halves swap) has several
    # such matches, each pairing the centres differently; the pairing with the fewest differing centres is the model's
    matches = ref.GetSubstructMatches(tmpl, uniquify=False, maxMatches=MAX_MATCHES)
    if matches:
        t_lab = dict(Chem.FindMolChiralCenters(tmpl, includeUnassigned=True, useLegacyImplementation=False))
        r_lab = dict(Chem.FindMolChiralCenters(ref, includeUnassigned=True, useLegacyImplementation=False))

        def differ(match):
            return [(k, r_i) for k, r_i in enumerate(match)
                    if t_lab.get(k) in ("R", "S") and r_lab.get(r_i) in ("R", "S") and t_lab[k] != r_lab[r_i]]
        best = min(matches, key=lambda m_: len(differ(m_)))
        for k, r_i in differ(best):
            mismatch.append((ref.GetAtomWithIdx(r_i).GetProp("name"), t_lab[k], r_lab[r_i]))
            ref.GetAtomWithIdx(r_i).InvertChirality()     # the compound's statement wins over the model's hand
        isomers = _bonds_as_stated(Chem, tmpl, ref, best, X)
    ref.RemoveAllConformers()
    names = {a.GetIdx(): a.GetProp("name") for a in ref.GetAtoms()}
    xyz = {names[i]: X[k] for k, i in enumerate(range(len(idx)))}
    return Reference(names=names, mol=ref, key=lig["key"], xyz=xyz, copies=copies, mismatch=mismatch, isomers=isomers), ""


def _bonds_as_stated(Chem, tmpl, ref, match, X) -> list:
    """The reference's double bonds given the compound's cis / trans, not the model's: AssignStereochemistryFrom3D read
    every double bond's geometry from the model's coordinates, so a model built as the other isomer was restrained as it
    is, and a bond the SMILES leaves open was restrained to the model's side. match: template atom -> reference atom.
    A stated bond takes the template's statement (as cis / trans about the same two neighbours), an open one none.
    Returns the stated bonds the model's ligand has as the other isomer: [(name=name, E | Z)]."""
    ST = Chem.BondStereo
    out = []
    for bt in tmpl.GetBonds():
        if bt.GetBondType() != Chem.BondType.DOUBLE:
            continue
        i, j = bt.GetBeginAtomIdx(), bt.GetEndAtomIdx()
        rb = ref.GetBondBetweenAtoms(match[i], match[j])
        if rb is None:
            continue
        st, sa = bt.GetStereo(), list(bt.GetStereoAtoms())
        if st not in (ST.STEREOE, ST.STEREOZ, ST.STEREOCIS, ST.STEREOTRANS) or len(sa) != 2:
            rb.SetStereo(ST.STEREONONE)                  # not stated: planarity only (the row says so)
            continue
        a, d = sa
        if tmpl.GetBondBetweenAtoms(a, i) is None:       # (the stereo atoms may be listed end first)
            a, d = d, a
        if tmpl.GetBondBetweenAtoms(a, i) is None or tmpl.GetBondBetweenAtoms(d, j) is None:
            rb.SetStereo(ST.STEREONONE)
            continue
        cis = st in (ST.STEREOZ, ST.STEREOCIS)
        ra, ri, rj, rd = match[a], match[i], match[j], match[d]
        rb.SetStereo(ST.STEREONONE)
        if rb.GetBeginAtomIdx() == ri:
            rb.SetStereoAtoms(ra, rd)
        else:
            rb.SetStereoAtoms(rd, ra)
        rb.SetStereo(ST.STEREOCIS if cis else ST.STEREOTRANS)
        if (abs(lc._dihedral(X, ra, ri, rj, rd)) < 90.0) != cis:
            out.append((f"{ref.GetAtomWithIdx(ri).GetProp('name')}={ref.GetAtomWithIdx(rj).GetProp('name')}",
                        "Z" if st in (ST.STEREOZ, ST.STEREOCIS) else "E"))
    return out


def check_against_model(E: dict, model, code: str) -> dict:
    """The model's ligand `code` against the dictionary's restraints (by atom name): bond and angle rmsd to the targets, the
    worst terms, torsion differences, chiral centres of the other hand, planes' rms distance, atoms the dictionary lacks
    or the model lacks."""
    lig, copies = _ligand_residue(model, code)
    if lig is None:
        return dict(found=False)
    X = {str(model.name[i]).strip(): np.asarray(model.xyz[i], float) for i in lig["all"]}
    el = dict(zip(E["atoms"], E["el"]))
    held = [a for a in E["atoms"] if el[a] != "H" and a in X]
    missing = [a for a in E["atoms"] if el[a] != "H" and a not in X]
    extra = [a for a in X if a not in el and str(model.element[lig["all"][list(X).index(a)]]).upper() not in ("H", "D")]
    out = dict(found=True, key=lig["key"], copies=copies, heavy_in_model=len(held), missing_in_model=missing,
               not_in_dictionary=extra)
    db, da, worst = [], [], []
    for a, b, d, _s, *_ in E["bonds"]:
        if "H" in (el[a], el[b]) or a not in X or b not in X:
            continue
        v = float(np.linalg.norm(X[a] - X[b])) - d
        db.append(v)
        worst.append((abs(v), f"{a}-{b} {v + d:.2f} A (restraint {d:.2f})"))
    for a, b, c, v0, _s in E["angles"]:
        if "H" in (el[a], el[b], el[c]) or any(x not in X for x in (a, b, c)):
            continue
        u, w = X[a] - X[b], X[c] - X[b]
        v = math.degrees(math.acos(float(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-12), -1, 1))))
        da.append(v - v0)
        worst.append((abs(v - v0) / 10, f"{a}-{b}-{c} {v:.0f} deg (restraint {v0:.0f})"))
    td = []
    for _n, a, b, c, d, v0, _s, per in E["tors"]:
        if any(x not in X for x in (a, b, c, d)):
            continue
        v = lc._dihedral(np.array([X[a], X[b], X[c], X[d]]), 0, 1, 2, 3)
        h = 180.0 / max(int(per or 1), 1)              # (the restraint repeats every 360 / period degrees)
        dv = (v - v0 + h) % (2 * h) - h
        td.append((abs(dv), f"{a}-{b}-{c}-{d} {v:.0f} deg (restraint {v0:.0f})"))
    inv = []
    nchir = 0
    for _n, c, a, b, d, sg in E["chir"]:
        if str(sg)[:3] not in ("pos", "neg") or any(x not in X for x in (c, a, b, d)):
            continue
        nchir += 1
        vol = float(np.linalg.det(np.stack([X[a] - X[c], X[b] - X[c], X[d] - X[c]])))
        if (vol > 0) != (str(sg)[:3] == "pos") and abs(vol) > 0.1:
            inv.append(c)
    pl = []
    for name, members in E["planes"].items():
        P = np.array([X[a] for a, _s in members if a in X])
        if len(P) < 4:
            continue
        Q = P - P.mean(0)
        rms = float(np.sqrt(np.linalg.svd(Q, compute_uv=False)[-1] ** 2 / len(P)))
        pl.append((rms, name))
    r = lambda v, k=3: None if v is None else round(float(v), k)         # noqa: E731
    rms = lambda x: math.sqrt(float(np.mean(np.square(x)))) if len(x) else None   # noqa: E731
    out.update(bonds=len(db), bond_rmsd=r(rms(db)), bond_max=r(max(map(abs, db)) if db else None),
               bonds_off=sum(abs(v) > BOND_BAD_A for v in db),
               angles=len(da), angle_rmsd=r(rms(da), 2), angle_max=r(max(map(abs, da)) if da else None, 1),
               angles_off=sum(abs(v) > ANGLE_BAD_DEG for v in da),
               torsions=len(td), torsions_off=sum(v > TORSION_BAD_DEG for v, _ in td),
               torsion_median_diff=r(float(np.median([v for v, _ in td])) if td else None, 1),
               chiral_centres=nchir, chirality_inverted=inv,
               planes=len(pl), plane_rms_max=r(max(v for v, _ in pl) if pl else None),
               planes_off=sum(v > PLANE_BAD_A for v, _ in pl),
               worst=[w for _, w in sorted(worst, reverse=True)[:3]])
    return out


# ------------------------------------------------------------------------------------------------- one compound
def _entry_from_mol(mol, code, s, ref: Reference | None):
    """The dictionary entry from an RDKit molecule: the reference's atom names and hands when the model gave them."""
    Chem, _ = lc._rdkit()
    work = Chem.Mol(ref.mol) if ref is not None else Chem.Mol(mol)
    if ref is not None:
        for a in work.GetAtoms():
            a.SetProp("name", ref.names[a.GetIdx()])
    E = lc.from_rdkit(work, code, title=code, seed=int(s.seed), source="Celeris LigandRestraints (RDKit)",
                      conformers=int(s.conformers), cis_trans=str(s.cis_trans).lower() != "off")
    if s.torsions == "off":                         # the rotatable bonds' torsions; cis / trans is its own setting
        E["tors"] = [t for t in E["tors"] if lc.is_cis_trans(t)]
    return E


def _from_smiles_or_file(code, kind, val, project, s, ref_model, log):
    """(entry, rdkit molecule or None, Reference or None, source note)."""
    Chem, _ = lc._rdkit() if kind != "ccd" else (None, None)
    if kind == "ccd":
        from .ligandreport import ccd_file
        name = val or code
        p = ccd_file(project, name, fetch=True, log=log)
        if not p:
            raise ValueError(f"no PDB Chemical Component Dictionary entry for {name} (offline, or not a code)")
        with open(p, encoding="utf-8", errors="replace") as f:
            text = f.read()
        E = lc.from_ccd(text, name)
        if E is None:
            raise ValueError(f"{name}: the CCD entry is a polymer-linking residue or has no coordinates: use a SMILES")
        E["code"] = code
        mol = None
        if lc.have_rdkit():
            try:
                mol = lc.rdkit_mol(ccd_text=text)
            except ValueError:
                mol = None
        return E, mol, None, f"CCD entry {name}"
    if kind == "file":
        path = pathmap.native(val)
        path = path if os.path.isabs(path) else pathmap.join(project.root, val)
        if not os.path.isfile(path):
            raise ValueError(f"no file {val}")
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if path.lower().endswith((".cif", ".mmcif")):
            if lc.is_restraint_cif(text):
                ents = lc.parse(text, os.path.basename(path))
                E = ents.get(code) or (next(iter(ents.values())) if len(ents) == 1 else None)
                if E is None:
                    raise ValueError(f"{val} holds {', '.join(sorted(ents))}: none is {code}")
                E["code"] = code
                return E, None, None, f"dictionary file {val}"
            E = lc.from_ccd(text, code)
            if E is None:
                raise ValueError(f"{val}: not a dictionary or a CCD entry of a non-polymer compound")
            return E, (lc.rdkit_mol(ccd_text=text) if lc.have_rdkit() else None), None, f"CCD-format file {val}"
        mol = lc.rdkit_mol(block=text, fmt=os.path.splitext(path)[1])
        src = f"file {val}"
    else:
        mol = lc.rdkit_mol(smiles=val)
        src = "SMILES"
    return None, mol, None, src


def build_compound(project, code, src, s, model, charges, log=print) -> dict:
    """One compound: {code, ok, entry, text, info (compounds.csv row), check (check.csv row or None), figure_mol}."""
    t0 = time.time()
    kind, val = source_kind(src)
    row = dict(code=code, source=kind, ok=False, warnings=[])
    try:
        E, mol, _ref, note = _from_smiles_or_file(code, kind, val, project, s, model, log)
        row["source_note"] = note
        ref = None
        want = charges.get(code)
        if mol is not None:
            row.update(analyse(mol))
            if want is not None and row["charge"] != want:
                raise ValueError(f"{code}: the structure has net charge {row['charge']:+d}, charges says {want:+d}")
            parts = len(lc._rdkit()[0].GetMolFrags(mol))
            if parts > 1:                           # (a salt's counter-ion or a solvent written with the compound)
                row["warnings"].append(f"the structure holds {parts} molecules that are not bonded to each other: each is "
                                       "restrained alone and nothing holds them together in one residue; give the compound alone")
            if model is not None:
                ref, why = model_reference(model, code, mol)
                if ref is None:
                    row["warnings"].append(why)
                else:
                    row["model_residue"] = ref.key
                    if ref.copies > 1:
                        row["warnings"].append(f"{ref.copies} residues {code} in the model: the largest ({ref.key}) read")
                    for nm, tl, rl in ref.mismatch:
                        row["warnings"].append(f"{nm}: the compound is {tl}, the model's ligand is {rl}; the restraints "
                                               f"hold the compound's hand")
                    for nm, ez in ref.isomers:
                        row["warnings"].append(f"{nm}: the compound is {ez}, the model's ligand is the other isomer; the "
                                               f"restraints hold the compound's")
        elif charges.get(code) is not None:
            row["warnings"].append("charges not checked: the entry has no structure RDKit could read")
        built_here = E is None
        if E is None:
            E = _entry_from_mol(mol, code, s, ref)
            if ref is not None:
                row["atom_names"] = "from the model"
            else:
                row["atom_names"] = "element + count"
        else:
            row["atom_names"] = "from the dictionary"
        E["code"] = code
        v = lc.validate(E, model_atoms=None)
        if not v["ok"]:
            raise ValueError(f"{code}: " + "; ".join(v["errors"]))
        row["warnings"] += list(v.get("warnings") or [])
        text = lc.write(E)
        v2 = lc.validate(lc.parse(text)[code])
        if not v2["ok"]:
            raise ValueError(f"{code}: the written dictionary does not read back: " + "; ".join(v2["errors"]))
        row.update(conformer_facts(E))
        c = v["counts"]
        row.update(atoms=len(E["atoms"]), restraint_bonds=c.get("bonds"), restraint_angles=c.get("angles"),
                   restraint_torsions=len(E["tors"]),
                   cis_trans_restrained=sum(1 for t in E["tors"] if lc.is_cis_trans(t)), restraint_planes=len(E["planes"]), restraint_chiral=len(E["chir"]),
                   chiral_both=sum(1 for x in E["chir"] if x[5] == "both"),
                   method="; ".join(E.get("notes") or []))
        if row.get("cis_amides"):
            row["warnings"].append(f"{row['cis_amides']} cis amide(s) in the conformer the torsions come from; check it is the one you want")
        if row.get("macrocycle"):
            row["warnings"].append("a macrocycle: bonds, angles, planes and chirality are restrained, its ring torsions are "
                                   "not; the ETKDG conformer is one of many")
        if row.get("metals"):
            row["warnings"].append(f"metal ({', '.join(row['metals'])}): the force field is UFF on the organic atoms, "
                                   f"coordination geometry is not restrained")
        if row.get("chiral_open"):
            if not built_here:
                row["warnings"].append(f"{row['chiral_open']} chiral centre(s) the structure leaves open: the dictionary's own "
                                       f"restraints are kept as they are")
            else:
                row["warnings"].append(f"{row['chiral_open']} chiral centre(s) the SMILES leaves open: " +
                                       ("their hand is taken from the model's ligand" if ref is not None else
                                        "restrained as `both` (any hand) without a model; write the stereo in the SMILES"))
        if row.get("double_bonds_open"):
            row["warnings"].append(f"{row['double_bonds_open']} double bond(s) whose cis / trans the structure does not state: "
                                   f"their planarity is restrained, not their cis / trans; mark them with / and \\ in the SMILES")
        if row.get("protonation_alternatives"):
            row["warnings"].append("ionisable groups listed in compounds.json: the protonation state is as written, not chosen")
        row["ok"] = True
        out = dict(code=code, ok=True, entry=E, text=text, info=row, check=None, mol=mol)
        if model is not None:
            ck = check_against_model(E, model, code)
            if ck.get("found"):
                ck["code"] = code
                out["check"] = ck
        row["seconds"] = round(time.time() - t0, 1)
        return out
    except Exception as e:                           # noqa: BLE001 - one compound fails, the others are made
        row["error"] = str(e) or type(e).__name__
        log(f"[ligand restraints] {code}: {e}")
        row["seconds"] = round(time.time() - t0, 1)
        return dict(code=code, ok=False, entry=None, text="", info=row, check=None, mol=None)


# ------------------------------------------------------------------------------------------------- 3D view data
ORDERS = {"single": 1, "double": 2, "triple": 3, "aromatic": 1.5, "deloc": 1.5, "delocalised": 1.5}


def _svg_2d(mol) -> str:
    """The compound's 2D drawing as SVG without a background and with the bonds in the page's text colour; '' when RDKit
    cannot draw it."""
    if mol is None:
        return ""
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D
        from rdkit.Chem import rdDepictor
        m2 = Chem.Mol(Chem.RemoveHs(mol))
        m2.RemoveAllConformers()
        rdDepictor.Compute2DCoords(m2)
        d = rdMolDraw2D.MolDraw2DSVG(520, 440)
        o = d.drawOptions()
        o.clearBackground = False
        o.bondLineWidth = 2
        rdMolDraw2D.PrepareAndDrawMolecule(d, m2)
        d.FinishDrawing()
        svg = d.GetDrawingText()
        svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg)
        return svg.replace("#000000", "currentColor")
    except Exception:                              # noqa: BLE001 - the page then shows the picture
        return ""


def conformer_data(E: dict, mol=None) -> dict:
    """The restraint conformer as the page's 3D view reads it (conformers.json): atoms (name, element, x y z), bonds
    (atom indices, order), the restrained torsions (atom indices, target degrees), the chiral centres (atom index) and the 2D drawing (svg, in the page's text colour)."""
    idx = {a: i for i, a in enumerate(E["atoms"])}
    X = np.asarray(E["xyz"], float)
    X = X - X.mean(0)
    return dict(code=E["code"],
                atoms=[dict(name=a, el=e, xyz=[round(float(v), 3) for v in X[i]]) for i, (a, e) in enumerate(zip(E["atoms"], E["el"]))],
                bonds=[[idx[b[0]], idx[b[1]], ORDERS.get(str(b[4]).lower(), 1)] for b in E["bonds"] if b[0] in idx and b[1] in idx],
                torsions=[dict(atoms=[idx[x] for x in t[1:5]], deg=float(t[5])) for t in E["tors"] if all(x in idx for x in t[1:5])],
                chiral=[idx[c[1]] for c in E["chir"] if c[1] in idx],
                svg=_svg_2d(mol))


# ------------------------------------------------------------------------------------------------- figure
def _figure(path, E, mol, title_):
    from . import plotstyle as ps
    ps.themed(_draw)(path, E, mol, title_)


def _draw(path, E, mol, title_):
    import matplotlib.pyplot as plt
    from . import plotstyle as ps
    T = ps.T
    fig = plt.figure(figsize=(8.4, 3.8))
    a2 = fig.add_subplot(1, 2, 1)
    a2.axis("off")
    img = None
    if mol is not None:
        try:
            from rdkit import Chem
            from rdkit.Chem import Draw
            m2 = Chem.RemoveHs(mol)
            img = Draw.MolToImage(m2, size=(420, 360))
        except Exception:                          # noqa: BLE001
            img = None
    if img is not None:
        a2.imshow(img)
    else:
        a2.text(0.5, 0.5, "no 2D depiction", ha="center", va="center", color=T.ink3, transform=a2.transAxes)
    a2.set_title("structure (2D)", color=T.ink2, fontsize=9)
    a3 = fig.add_subplot(1, 2, 2, projection="3d")
    X = np.asarray(E["xyz"], float)
    el = E["el"]
    col = {"C": T.series[0], "N": T.series[1], "O": T.series[3], "S": T.series[4], "P": T.series[6], "H": T.ink3}
    idx = {a: i for i, a in enumerate(E["atoms"])}
    for a, b, *_ in E["bonds"]:
        i, j = idx[a], idx[b]
        a3.plot(*zip(X[i], X[j]), color=T.ink3 if "H" in (el[i], el[j]) else T.ink2, lw=1.0)
    heavy = [i for i, e in enumerate(el) if e != "H"]
    a3.scatter(X[heavy, 0], X[heavy, 1], X[heavy, 2], c=[col.get(el[i], T.series[2]) for i in heavy], s=22, depthshade=False)
    a3.set_axis_off()
    mid, r = X.mean(0), max(float(np.ptp(X, axis=0).max()) / 2, 1.0)
    a3.set_xlim(mid[0] - r, mid[0] + r)
    a3.set_ylim(mid[1] - r, mid[1] + r)
    a3.set_zlim(mid[2] - r, mid[2] + r)
    a3.set_title("restraint conformer (3D)", color=T.ink2, fontsize=9)
    fig.suptitle(title_, color=T.ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------------------------- the run
INFO_COLS = ("code", "ok", "source", "formula", "charge", "heavy_atoms", "atoms", "rotatable_bonds", "rings", "aromatic_rings",
             "chiral_centres", "chiral_assigned", "chiral_open", "double_bonds_open", "cis_amides", "macrocycle", "amides",
             "restraint_bonds", "restraint_angles", "restraint_torsions", "cis_trans_restrained", "restraint_planes", "restraint_chiral",
             "atom_names", "model_residue", "method", "error")
CHECK_COLS = ("code", "key", "heavy_in_model", "missing_in_model", "not_in_dictionary", "bonds", "bond_rmsd", "bond_max",
              "bonds_off", "angles", "angle_rmsd", "angle_max", "angles_off", "torsions", "torsions_off",
              "torsion_median_diff", "chiral_centres", "chirality_inverted", "planes", "plane_rms_max", "planes_off", "worst")


def _cell(v):
    if isinstance(v, (list, tuple)):
        return "; ".join(str(x) for x in v)
    return "" if v is None else v


def _write_csv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in cols])


def _model_of(project, job, s, log):
    """(Model | None, label): the `model` setting, else the model job's file."""
    from . import modelval as mv
    from .ligandreport import one_conformer
    path = None
    if str(s.model or "").strip():
        path = mv.model_source(project, s.model.strip(), log=log)
    elif job.params.get("model_job") not in (None, "", 0):
        mj = project.job(job.params["model_job"])
        path = mv.model_file(mj)
        if mj.type == "ModelValidate":
            p = (project.summary_of(mj) or {}).get("model")
            path = pathmap.join(project.root, p) if p else path
        if not path or not os.path.exists(path):
            raise ValueError(f"Ligand restraints: {mj.name} holds no atomic model")
    if not path:
        return None, ""
    return one_conformer(mv.read_model(path)), os.path.basename(path)


@logged
def run_ligand_restraints(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, LigandRestraintsSettings)
    t0 = time.time()
    charges = parse_charges(s.charges)
    model, mlabel = _model_of(project, job, s, log)
    lines = parse_lines(s.compounds, avoid=_model_names(model))
    comps = [(r["code"], r["source"]) for r in lines]
    assigned = {r["code"]: r["line"] for r in lines if r["assigned"]}
    short = [r["code"] for r in lines if r["assigned"] and len(r["source"]) <= 3 and "." not in r["source"] and os.path.splitext(r["source"])[1] == ""]
    for c, n in assigned.items():
        log(f"[ligand restraints] line {n} is a SMILES alone: it is named {c}, the residue name to use for it in the model")
    if model is not None:
        log(f"[ligand restraints] model {mlabel}")
    results, paths = [], []
    d = os.path.join(job.path, "ligand_restraints")           # (the folder and ligand_restraints.json beside it: ligandcif.listed)
    os.makedirs(d, exist_ok=True)
    for code, src in comps:
        r = build_compound(project, code, src, s, model, charges, log)
        results.append(r)
        if not r["ok"]:
            continue
        p = os.path.join(d, f"{code}.cif")
        tmp = p + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(r["text"])
        pathmap.replace(tmp, p)
        paths.append(p)
        i = r["info"]
        log(f"[ligand restraints] {code}: {i.get('restraint_bonds')} bonds, {i.get('restraint_angles')} angles, "
            f"{i.get('restraint_torsions')} torsions, {i.get('restraint_planes')} planes, {i.get('restraint_chiral')} chiral "
            f"({i.get('method', '')}; {i['seconds']:.1f} s)")
        try:
            _figure(job.out(f"compound_{code}.png"), r["entry"], r["mol"], f"{code} · {i.get('formula', '')} · "
                    f"charge {i.get('charge', 0):+d}" if i.get("formula") else code)
            i["figure"] = f"compound_{code}.png"
        except Exception as e:                      # noqa: BLE001 - the dictionary stands without the picture
            i["warnings"].append(f"picture not made ({str(e)[:60]})")
    if not paths:
        raise ValueError("Ligand restraints: no compound gave a dictionary: " +
                         "; ".join(f"{r['code']}: {r['info'].get('error', '')}" for r in results))
    _mons, recs = lc.load(paths)
    for r in recs:
        r["path"] = os.path.join("ligand_restraints", r["file"])
    lc.write_list(job.path, recs)
    rows = [r["info"] for r in results]
    checks = [r["check"] for r in results if r["check"]]
    _write_csv(job.out("compounds.csv"), INFO_COLS, rows)
    _write_csv(job.out("check.csv"), CHECK_COLS, checks)
    with open(job.out("conformers.json"), "w", encoding="utf-8") as f:
        # (a dictionary file without coordinates has no conformer to show: left out, the file stays JSON a browser reads)
        json.dump(dict(compounds=[conformer_data(r["entry"], r["mol"]) for r in results
                                  if r["ok"] and len(r["entry"]["atoms"]) and np.isfinite(np.asarray(r["entry"]["xyz"], float)).all()]),
                  f, separators=(",", ":"), allow_nan=False)
    with open(job.out("compounds.json"), "w", encoding="utf-8") as f:
        json.dump(dict(compounds=rows, checks=checks, model=mlabel, settings=params_of(s)), f, default=str, indent=1)
    failed = [r["code"] for r in results if not r["ok"]]
    warns = [f"{r['code']}: {w}" for r in rows for w in r.get("warnings", [])]
    warns += [f"{c}: a short word read as a SMILES; write `CODE ccd` for the dictionary entry of that code" for c in short]
    summ = dict(compounds=len(comps), made=len(paths), failed=len(failed), failed_codes=failed,
                errors=[f"{r['code']}: {r['info'].get('error', '')}" for r in results if not r["ok"]],
                assigned_codes=assigned,
                codes=[os.path.splitext(os.path.basename(p))[0] for p in paths],
                checked_against_model=len(checks), model=mlabel,
                table=[dict(code=i["code"], formula=i.get("formula"), charge=i.get("charge"), rotatable=i.get("rotatable_bonds"),
                            chiral_open=i.get("chiral_open"), bonds=i.get("restraint_bonds"), angles=i.get("restraint_angles"),
                            torsions=i.get("restraint_torsions")) for i in rows if i["ok"]],
                checks=[dict(code=c["code"], bond_rmsd=c.get("bond_rmsd"), angle_rmsd=c.get("angle_rmsd"),
                             chirality_inverted=c.get("chirality_inverted"), planes_off=c.get("planes_off")) for c in checks],
                warnings=warns[:60], seconds=round(time.time() - t0, 1))
    if assigned:
        log("[ligand restraints] codes given: " + ", ".join(f"{c} (line {n})" for c, n in assigned.items()))
    log(f"[ligand restraints] {len(paths)} of {len(comps)} dictionaries written ({summ['seconds']:.0f} s)")
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if "made" not in s:
        return ""
    out = f"{s['made']} dictionar{'y' if s['made'] == 1 else 'ies'}"
    if s.get("failed"):
        out += f", {s['failed']} failed"
    return out


def spec():
    """The LigandRestraints entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    from .modelval import MODEL_JOBS
    return JobSpec("LigandRestraints", "restraint dictionaries (bonds, angles, torsions, planes, chirality) for new compounds "
                   "from a SMILES, an SDF / MOL2 file, a CCD code or a dictionary file, with a table per compound of what "
                   "the structure leaves open and a check of the model's ligand against the restraints; refined with by "
                   "RefineModel (ligand_job) and offered in Exemplar",
                   LigandRestraintsSettings,
                   (Input("model_job", MODEL_JOBS, optional=True, require=("model",), no_default=True,
                          doc="optional: a job holding the model with the ligands (or the model setting): atom names, open "
                              "hands and the check come from it"),),
                   make_job, run_ligand_restraints, key=key, holds=())
