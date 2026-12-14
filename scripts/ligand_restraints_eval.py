# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RDKit restraints for new ligands (celeris/ligandcif.py) against the PDB Chemical Component Dictionary's own geometry.

For each CCD entry (default ATP, NAG, HEM: public CCD files, tests/data/ccd/) two ways in:
  ccd     the entry's atoms, names, charges and bond orders (a CCD ligand to modify) -> RDKit -> restraints
  smiles  the entry's canonical SMILES (pdbx_chem_comp_descriptor) -> ETKDG over --seeds seeds -> restraints, atoms
          matched to the CCD's names by substructure
and the heavy-atom bond-length / angle targets compared with (a) the CCD's ideal coordinates and (b) geostd's entry of the
code where the restraint library has one (ATP, NAG). Writes a JSON record (no paths: scripts/public_record.py).

    python scripts/ligand_restraints_eval.py --ccd-dir tests/data/ccd --out RECORD.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from celeris import ligandcif as lc          # noqa: E402
from celeris import restraints as rs         # noqa: E402
from public_record import public_arguments   # noqa: E402


def _reference(text):
    c = next(x for x in lc._blocks(text).values() if "_chem_comp_atom" in x)
    names = [a["atom_id"] for a in c["_chem_comp_atom"]]
    el = [a["type_symbol"].upper() for a in c["_chem_comp_atom"]]
    X = [[lc._f(a[k], 0.0) for k in ("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal")]
         for a in c["_chem_comp_atom"]]
    bonds = [(b["atom_id_1"], b["atom_id_2"]) for b in c["_chem_comp_bond"]]
    from rdkit import Chem
    smi = None                                   # the first of the entry's SMILES that RDKit reads (canonical first)
    for want in ("SMILES_CANONICAL", "SMILES"):
        for d in c.get("_pdbx_chem_comp_descriptor", []):
            if smi is None and d.get("type", "").upper() == want and Chem.MolFromSmiles(d["descriptor"]) is not None:
                smi = d["descriptor"]
    return lc.reference_from_coordinates(names, el, X, bonds), smi


def _renamed(E, ccd_mol, code):
    """The SMILES entry's atom names replaced by the CCD's (heavy atoms, by substructure match)."""
    from rdkit import Chem
    probe = Chem.RWMol()
    ix = {}
    for k, (a, e) in enumerate(zip(E["atoms"], E["el"])):
        if e != "H":
            ix[a] = probe.AddAtom(Chem.Atom(e.capitalize()))
    for a, b, *_ in E["bonds"]:
        if a in ix and b in ix:
            probe.AddBond(ix[a], ix[b], Chem.BondType.SINGLE)
    heavy_ccd = Chem.RemoveHs(ccd_mol, sanitize=False)
    q = Chem.RWMol(heavy_ccd)
    for bd in q.GetBonds():
        bd.SetBondType(Chem.BondType.SINGLE)
        bd.SetIsAromatic(False)
    for at in q.GetAtoms():
        at.SetIsAromatic(False)
        at.SetFormalCharge(0)
    pm = probe.GetMol()
    pm.UpdatePropertyCache(strict=False)
    qm = q.GetMol()
    qm.UpdatePropertyCache(strict=False)
    match = pm.GetSubstructMatch(qm)
    if not match:
        return None
    inv = {v: k for k, v in ix.items()}
    new = {inv[p]: heavy_ccd.GetAtomWithIdx(k).GetProp("name") for k, p in enumerate(match)}
    E = dict(E)
    E["bonds"] = [(new.get(a, a), new.get(b, b), *r) for a, b, *r in E["bonds"]]
    E["angles"] = [(new.get(a, a), new.get(b, b), new.get(c, c), *r) for a, b, c, *r in E["angles"]]
    E["atoms"] = [new.get(a, a) for a in E["atoms"]]
    return E


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ccd-dir", default=os.path.join(os.path.dirname(__file__), "..", "tests", "data", "ccd"))
    ap.add_argument("--codes", default="ATP,NAG,HEM")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import rdkit
    rows = []
    for code in [c.strip().upper() for c in a.codes.split(",") if c.strip()]:
        with open(os.path.join(a.ccd_dir, f"{code}.cif"), encoding="utf-8") as f:
            text = f.read()
        (br, ar), smi = _reference(text)
        geo = rs.monomer_of(code)
        t0 = time.perf_counter()
        mol = lc.rdkit_mol(ccd_text=text)
        E = lc.from_rdkit(mol, code)
        sec = time.perf_counter() - t0
        v = lc.validate(E)
        row = dict(code=code, way="ccd", seconds=round(sec, 2), valid=v["ok"], counts=v["counts"], notes=E["notes"],
                   vs_ccd_ideal=lc.geometry_vs(E, br, ar),
                   vs_geostd=lc.geometry_vs(E, *lc.reference_from_monomer(geo)) if geo else None)
        rows.append(row)
        print(code, "ccd", row["vs_ccd_ideal"], row["vs_geostd"], E["notes"][-1])
        if not smi:
            rows.append(dict(code=code, way="smiles", error="none of the entry's SMILES is read by RDKit (HEM: the iron's "
                                                            "bonds in a dative notation RDKit does not parse)"))
            print(code, "smiles: none readable")
        if smi:
            per = []
            for seed in range(a.seeds):
                t0 = time.perf_counter()
                try:
                    Es = lc.from_rdkit(lc.rdkit_mol(smiles=smi), code, seed=seed)
                except ValueError as e:              # (HEM: the porphyrin from its SMILES does not embed)
                    per.append(dict(seed=seed, matched=False, error=str(e)))
                    continue
                sec = time.perf_counter() - t0
                En = _renamed(Es, mol, code)
                if En is None:
                    per.append(dict(seed=seed, matched=False))
                    continue
                per.append(dict(seed=seed, matched=True, seconds=round(sec, 2), valid=lc.validate(Es)["ok"],
                                vs_ccd_ideal=lc.geometry_vs(En, br, ar),
                                vs_geostd=lc.geometry_vs(En, *lc.reference_from_monomer(geo)) if geo else None,
                                force_field=Es["notes"][-1]))
            ok = [p for p in per if p.get("matched")]

            def agg(key, m):
                x = [p[key][m] for p in ok if p.get(key) and p[key][m] is not None]
                return dict(mean=round(float(np.mean(x)), 4), max=round(float(np.max(x)), 4)) if x else None
            row = dict(code=code, way="smiles", smiles=smi, seeds=a.seeds, matched=len(ok),
                       errors=sorted({p["error"] for p in per if p.get("error")}),
                       bond_vs_ccd=agg("vs_ccd_ideal", "bond_rmsd"), angle_vs_ccd=agg("vs_ccd_ideal", "angle_rmsd"),
                       bond_vs_geostd=agg("vs_geostd", "bond_rmsd"), angle_vs_geostd=agg("vs_geostd", "angle_rmsd"),
                       per_seed=per)
            rows.append(row)
            print(code, "smiles", {k: row[k] for k in ("matched", "bond_vs_ccd", "angle_vs_ccd", "bond_vs_geostd", "angle_vs_geostd")})
    rec = dict(what="RDKit restraints (ligandcif.from_rdkit) vs the CCD's ideal coordinates and geostd", date="2026-11-22",
               rdkit=rdkit.__version__, arguments=public_arguments(a), results=rows,
               definitions="bond / angle rmsd over the heavy-atom bonds and bond pairs both sides define, matched by "
                           "atom name; vs_ccd_ideal: lengths and angles measured on the CCD's ideal coordinates; "
                           "vs_geostd: the restraint library's targets (geostd; eLBOW / CCP4 monomer library)")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
