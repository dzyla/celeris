# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Restraints made from a SMILES (LigandRestraints) against the PDB Chemical Component Dictionary's ideal coordinates and
the deposited ligand, over the panel's pocket cases (scripts/ligand_panel_prepare.py). CPU only.

    python scripts/ligand_panel_geometry.py --cases DIR/cases --out RECORD.json [--conformers 10] [--seed 0]

Per case: the restraints from the entry's SMILES (as the job makes them, atoms named as the deposited ligand's by
substructure) and, for comparison, the restraints from the CCD's ideal coordinates (what RefineModel uses by default when
no dictionary is given). Measured: bond / angle rmsd of each set to the CCD ideal coordinates (heavy atoms, both sets
defining the term), chiral centres the two sets define and agree on (the hand of the SMILES's restraint against the CCD's
ideal coordinates), planes (rms distance of each plane's atoms from their best plane in the CCD ideal coordinates and in the
deposited ligand), the restraint torsions against the deposited ligand's (the share within 30 and 60 degrees), and
the deposited ligand's own bond / angle rmsd to each set's targets. A case whose SMILES does not embed or does not match the
deposited ligand's atoms is counted as a failure. The record keeps anonymous case IDs and no paths.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from celeris import ligandcif as lc                      # noqa: E402
from celeris import ligandrestraints as lr               # noqa: E402
from celeris import modelval as mv                       # noqa: E402
from public_record import public_arguments               # noqa: E402


def _matches(E, ccd_mol, limit=400):
    """Up to `limit` substructure matches (the molecule's symmetry: equivalent atoms in every order) of the CCD's heavy atoms
    on E's heavy atoms: [{E atom name: CCD atom name}]."""
    from rdkit import Chem
    probe = Chem.RWMol()
    ix = {}
    for a, e in zip(E["atoms"], E["el"]):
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
    pm, qm = probe.GetMol(), q.GetMol()
    pm.UpdatePropertyCache(strict=False)
    qm.UpdatePropertyCache(strict=False)
    inv = {v: k for k, v in ix.items()}
    return [{inv[p_]: heavy_ccd.GetAtomWithIdx(k).GetProp("name") for k, p_ in enumerate(m)}
            for m in pm.GetSubstructMatches(qm, uniquify=False, maxMatches=limit)]


def _apply(E, new):
    En = dict(E)
    En["bonds"] = [(new.get(a, a), new.get(b, b), *r) for a, b, *r in E["bonds"]]
    En["angles"] = [(new.get(a, a), new.get(b, b), new.get(c, c), *r) for a, b, c, *r in E["angles"]]
    En["atoms"] = [new.get(a, a) for a in E["atoms"]]
    return En


def renamed(E, ccd_mol, X_ideal=None, heavy=None):
    """E with its heavy-atom names replaced by the CCD's. Atoms that are equivalent by the molecule's symmetry (the oxygens of
    a sulfonate, the carbons of a phenyl) match in any order: the order with the lowest sum of squared bond and angle
    differences to the CCD's ideal coordinates is taken, so a permutation is not counted as a geometry error."""
    ms = _matches(E, ccd_mol)
    if not ms:
        return None
    best = None
    for new in ms:
        En = _apply(E, new)
        if X_ideal is None:
            best = (0.0, new, En)
            break
        g = terms_vs(En, X_ideal, heavy)
        sse = (g["bond_rmsd"] or 0) ** 2 * g["n_bonds"] * 400 + (g["angle_rmsd"] or 0) ** 2 * g["n_angles"] / 25
        if best is None or sse < best[0]:
            best = (sse, new, En)
    _s, new, En = best
    En["chir"] = [(n, new.get(c, c), new.get(a, a), new.get(b, b), new.get(d, d), sg) for n, c, a, b, d, sg in E["chir"]]
    En["tors"] = [(n, new.get(a, a), new.get(b, b), new.get(c, c), new.get(d, d), *r) for n, a, b, c, d, *r in E["tors"]]
    En["planes"] = {k: [(new.get(a, a), s) for a, s in v] for k, v in E["planes"].items()}
    En["el"] = list(E["el"])
    return En


def coords(E_or_text, ccd_text):
    c = next(x for x in lc._blocks(ccd_text).values() if "_chem_comp_atom" in x)
    X = {a["atom_id"]: np.array([lc._f(a[k], 0.0) for k in ("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal",
                                                          "pdbx_model_cartn_z_ideal")]) for a in c["_chem_comp_atom"]}
    el = {a["atom_id"]: a["type_symbol"].upper() for a in c["_chem_comp_atom"]}
    return X, el


def terms_vs(E, X, heavy):
    """Bond / angle rmsd of E's heavy-atom targets to coordinates X; chiral centres (agree, total); plane rms; torsion diffs."""
    db, da, flat = [], [], []
    for a, b, d, *_ in E["bonds"]:
        if a in heavy and b in heavy and a in X and b in X:
            db.append(float(np.linalg.norm(X[a] - X[b])) - d)
    for a, b, c, v0, _s in E["angles"]:
        if all(x in heavy and x in X for x in (a, b, c)):
            u, w = X[a] - X[b], X[c] - X[b]
            da.append(math.degrees(math.acos(float(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)), -1, 1)))) - v0)
    agree, tot, both = 0, 0, 0
    for _n, c, a, b, d, sg in E["chir"]:
        if all(x in X and x in heavy for x in (c, a, b, d)):
            vol = float(np.linalg.det(np.stack([X[a] - X[c], X[b] - X[c], X[d] - X[c]])))
            if sg == "both":
                both += 1
                continue
            tot += 1
            agree += int((vol > 0) == (sg == "positiv"))
    for _k, members in E["planes"].items():
        P = np.array([X[a] for a, _s in members if a in X and a in heavy])
        if len(P) >= 4:
            Q = P - P.mean(0)
            flat.append(float(np.sqrt(np.linalg.svd(Q, compute_uv=False)[-1] ** 2 / len(P))))
    tdiff = []
    for _n, a, b, c, d, v0, _s, per in E["tors"]:
        if all(x in X and x in heavy for x in (a, b, c, d)):          # (the restraint repeats every 360 / period degrees)
            v = lc._dihedral(np.array([X[a], X[b], X[c], X[d]]), 0, 1, 2, 3)
            w = 360.0 / max(int(per), 1)
            tdiff.append(abs((v - v0 + w / 2) % w - w / 2))
    rms = lambda x: round(math.sqrt(float(np.mean(np.square(x)))), 4) if len(x) else None      # noqa: E731
    return dict(bond_rmsd=rms(db), angle_rmsd=rms(da), n_bonds=len(db), n_angles=len(da), chiral_agree=agree,
                chiral_defined=tot, chiral_both=both, plane_rms_max=round(max(flat), 4) if flat else None,
                plane_rms_mean=round(float(np.mean(flat)), 4) if flat else None, n_planes=len(flat),
                torsion_diff=[round(t, 1) for t in tdiff])


def case_row(d, conformers, seed):
    info = json.load(open(os.path.join(d, "case.json")))
    code = info["code"]
    row = dict(case=info["case"], cls=info["cls"], heavy=len(info["ligand_atoms"]))
    ccd_text = open(os.path.join(d, "ligand.cif"), encoding="utf-8").read()
    Xi, el_i = coords(None, ccd_text)
    heavy = {a for a, e in el_i.items() if e != "H"}
    m = lc.rdkit_mol(ccd_text=ccd_text) if lc.have_rdkit() else None
    # the deposited ligand's coordinates (pocket model)
    model = mv.read_model(os.path.join(d, "pocket.cif"))
    lig = [i for i in range(len(model)) if str(model.resname[i]) == code and str(model.chain[i]) == info["chain"]]
    Xd = {str(model.name[i]).strip(): np.asarray(model.xyz[i], float) for i in lig}
    s = lr.LigandRestraintsSettings(conformers=conformers, seed=seed)
    t0 = time.perf_counter()
    out = lr.build_compound(type("P", (), {"root": d})(), code, info["smiles"], s, None, {}, lambda *a: None)
    row["seconds"] = round(time.perf_counter() - t0, 1)
    if not out["ok"]:
        row["failure"] = "restraints: " + str(out["info"].get("error", ""))[:80]
        return row
    Es = renamed(out["entry"], m, Xi, heavy) if m is not None else None
    if Es is None:
        row["failure"] = "the SMILES does not match the deposited ligand's atoms"
        return row
    Ec = lc.from_ccd(ccd_text, code)
    inf = out["info"]
    row.update(rotatable=inf.get("rotatable_bonds"), chiral_open=inf.get("chiral_open"), rings=inf.get("rings"),
               macrocycle=inf.get("macrocycle"), charge=inf.get("charge"), cis_amides=inf.get("cis_amides"),
               n_torsion_restraints=len(Es["tors"]), warnings=len(inf["warnings"]))
    for tag, E in (("smiles", Es), ("ccd", Ec)):
        if E is None:
            continue
        row[tag + "_vs_ideal"] = {k: v for k, v in terms_vs(E, Xi, heavy).items() if k != "torsion_diff"}
        dep = terms_vs(E, Xd, heavy)
        row[tag + "_vs_deposited"] = {k: v for k, v in dep.items() if k != "torsion_diff"}
        t = dep["torsion_diff"]
        row[tag + "_torsions_vs_deposited"] = dict(n=len(t), within30=sum(x < 30 for x in t), within60=sum(x < 60 for x in t)) if t else None
    # the cis / trans restraints (E / Z double bonds, secondary amides: esd CIS_TRANS_ESD, period 1) against the deposited ligand
    ct = [t for t in Es["tors"] if t[6] == getattr(lc, "CIS_TRANS_ESD", -1) and t[7] == 1]
    dd = []
    for _n, a, b, c, d, v0, _s, per in ct:
        if all(x in Xd for x in (a, b, c, d)):
            v = lc._dihedral(np.array([Xd[a], Xd[b], Xd[c], Xd[d]]), 0, 1, 2, 3)
            dd.append(abs((v - v0 + 180.0) % 360.0 - 180.0))
    row["cis_trans_vs_deposited"] = dict(n=len(dd), within30=sum(x < 30 for x in dd), within60=sum(x < 60 for x in dd), total=len(ct)) if ct else None
    # torsions of the SMILES restraint against the CCD's own ideal conformer
    t = terms_vs(Es, Xi, heavy)["torsion_diff"]
    row["smiles_torsions_vs_ideal"] = dict(n=len(t), within30=sum(x < 30 for x in t), within60=sum(x < 60 for x in t)) if t else None
    return row


def summarise(rows):
    ok = [r for r in rows if "failure" not in r]
    f = lambda key, sub: [r[key][sub] for r in ok if r.get(key) and r[key].get(sub) is not None]     # noqa: E731
    med = lambda x: round(float(np.median(x)), 4) if len(x) else None                               # noqa: E731
    mean = lambda x: round(float(np.mean(x)), 4) if len(x) else None                                # noqa: E731
    out = dict(cases=len(rows), made=len(ok), failed=[dict(case=r["case"], why=r["failure"]) for r in rows if "failure" in r])
    for tag in ("smiles", "ccd"):
        for ref in ("ideal", "deposited"):
            for q in ("bond_rmsd", "angle_rmsd"):
                x = f(f"{tag}_vs_{ref}", q)
                out[f"{tag}_vs_{ref}_{q}"] = dict(median=med(x), mean=mean(x), max=round(float(max(x)), 4) if x else None, n=len(x))
    ag = sum(r["smiles_vs_ideal"]["chiral_agree"] for r in ok if r.get("smiles_vs_ideal"))
    de = sum(r["smiles_vs_ideal"]["chiral_defined"] for r in ok if r.get("smiles_vs_ideal"))
    both = sum(r["smiles_vs_ideal"]["chiral_both"] for r in ok if r.get("smiles_vs_ideal"))
    out["chirality_vs_ideal"] = dict(agree=ag, defined=de, open_both=both)
    for tag in ("smiles", "ccd"):
        x = f(f"{tag}_vs_ideal", "plane_rms_max")
        out[f"{tag}_plane_rms_max_vs_ideal"] = dict(median=med(x), max=round(float(max(x)), 4) if x else None)
        x = f(f"{tag}_vs_deposited", "plane_rms_max")
        out[f"{tag}_plane_rms_max_vs_deposited"] = dict(median=med(x), max=round(float(max(x)), 4) if x else None)
    for key in ("smiles_torsions_vs_deposited", "ccd_torsions_vs_deposited", "smiles_torsions_vs_ideal"):
        n = sum(r[key]["n"] for r in ok if r.get(key))
        out[key] = dict(n=n, within30=round(sum(r[key]["within30"] for r in ok if r.get(key)) / n, 3) if n else None,
                        within60=round(sum(r[key]["within60"] for r in ok if r.get(key)) / n, 3) if n else None)
    n = sum(r["cis_trans_vs_deposited"]["n"] for r in ok if r.get("cis_trans_vs_deposited"))
    out["cis_trans_vs_deposited"] = dict(restraints=sum(r["cis_trans_vs_deposited"]["total"] for r in ok if r.get("cis_trans_vs_deposited")),
                                         n=n, within30=sum(r["cis_trans_vs_deposited"]["within30"] for r in ok if r.get("cis_trans_vs_deposited")),
                                         within60=sum(r["cis_trans_vs_deposited"]["within60"] for r in ok if r.get("cis_trans_vs_deposited")))
    out["seconds_median"] = med([r["seconds"] for r in ok])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conformers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import rdkit
    rows = []
    for c in sorted(os.listdir(a.cases)):
        d = os.path.join(a.cases, c)
        if os.path.exists(os.path.join(d, "case.json")):
            try:
                rows.append(case_row(d, a.conformers, a.seed))
            except Exception as e:                          # noqa: BLE001 - counted, not hidden
                rows.append(dict(case=c, failure=f"{type(e).__name__}: {str(e)[:80]}"))
            print(rows[-1]["case"], rows[-1].get("failure", "ok"), flush=True)
    rec = dict(what="LigandRestraints (SMILES) vs the CCD's ideal coordinates and the deposited ligand", rdkit=rdkit.__version__,
               arguments=public_arguments(a), summary=summarise(rows), cases=rows)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec["summary"], indent=1))


if __name__ == "__main__":
    main()
