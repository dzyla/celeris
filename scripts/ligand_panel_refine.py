# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel with the ligand's restraints from different sources, on the panel's pocket cases
(scripts/ligand_panel_prepare.py), against the real cryo-EM map. Needs a GPU (the queue's GPU ledger is used as for any
inline job).

    python scripts/ligand_panel_refine.py --cases DIR/cases --work DIR/work --out RECORD.json
        [--only LR02,LR03] [--arms self,ccd,smiles,smiles_notors,smiles_nocis] [--starts deposited,perturbed]

Per case a project holds the pocket model and map; arms:
  self           no dictionary and no CCD fetch: the ligand restrained to its own input geometry (RefineModel's fallback)
  ccd            the CCD's ideal geometry (RefineModel's default for a ligand without a dictionary)
  smiles         a LigandRestraints job from the entry's SMILES (conformers 10) with the deposited pocket model for atom
                 names, given to RefineModel as `ligand_job`
  smiles_notors  the same without torsion restraints
  smiles_nocis   the same with `cis_trans` off (no E / Z and amide dihedrals; needs a program that has the setting)
Starts: the deposited pocket model, and one with the ligand moved rigidly (a turn of 12 deg about its centre and a shift of
1.2 A, seeded by the case). Scored on the refined model: ligand heavy-atom rmsd to the deposited ligand; bond / angle rmsd
to the CCD's ideal coordinates, chiral centres of the other hand than the CCD's and plane rms of the ligand; Q-score and
CC (soft mask 2 A about its atoms) of the ligand in the map; and for the protein of the pocket (residues with an atom within
8 A of the ligand) the heavy-atom rmsd to the deposited model and the mean Q-score. Failures are counted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from celeris import ligandcif as lc                      # noqa: E402
from celeris import modelval as mv                       # noqa: E402
from public_record import public_arguments               # noqa: E402

ARMS = ("self", "ccd", "smiles", "smiles_notors", "smiles_nocis")
STARTS = ("deposited", "perturbed")
TURN_DEG, SHIFT_A, POCKET_A = 12.0, 1.2, 8.0
REFINE = dict(morph="off", build_side_chains=False, validate=False, q_scores=False, resolution_a=0.0)


def perturbed(model, mask, seed):
    """A copy of the model with the atoms in `mask` moved rigidly: a TURN_DEG turn about their centre, a SHIFT_A shift."""
    rng = np.random.default_rng(seed)
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    th = math.radians(TURN_DEG)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
    u = rng.normal(size=3)
    u = SHIFT_A * u / np.linalg.norm(u)
    from dataclasses import replace
    X = np.array(model.xyz, float)
    c = X[mask].mean(0)
    X[mask] = (X[mask] - c) @ R.T + c + u
    return replace(model, xyz=X)


def ligand_atoms(model, info):
    return {str(model.name[i]).strip(): i for i in range(len(model))
            if str(model.resname[i]) == info["code"] and str(model.chain[i]) == info["chain"]}


def score(model, dep, info, vol, apix, origin, Ec, X_ideal, heavy):
    """The numbers of one refined model (module docstring)."""
    import torch
    from ligand_panel_geometry import terms_vs
    L, D = ligand_atoms(model, info), ligand_atoms(dep, info)
    names = [a for a in L if a in D and a in heavy]
    out = dict(ligand_atoms=len(names))
    if len(names) < 3:
        out["failure"] = "ligand atoms missing"
        return out
    out["rmsd_a"] = round(float(np.sqrt(np.mean([np.sum((model.xyz[L[a]] - dep.xyz[D[a]]) ** 2) for a in names]))), 3)
    X = {a: np.asarray(model.xyz[L[a]], float) for a in L}
    g = terms_vs(Ec, X, heavy)
    out.update(bond_rmsd_vs_ideal=g["bond_rmsd"], angle_rmsd_vs_ideal=g["angle_rmsd"], plane_rms_max=g["plane_rms_max"])
    flipped = 0
    for _n, c, a, b, d, sg in Ec["chir"]:
        if sg in ("positiv", "negativ") and all(x in X for x in (c, a, b, d)):
            vol_ = float(np.linalg.det(np.stack([X[a] - X[c], X[b] - X[c], X[d] - X[c]])))
            flipped += int((vol_ > 0) != (sg == "positiv") and abs(vol_) > 0.1)
    out["chirality_flipped"] = flipped
    v = torch.as_tensor(vol).to(mv._dev())
    q = mv.q_scores(v, model, apix, origin)
    li = np.array([L[a] for a in names])
    out["q_ligand"] = round(float(np.nanmean(q[li])), 3)
    lig = mv.subset(model, li)
    n = vol.shape[0]
    mm = mv.model_map(lig, n, apix, origin)
    mask = mv.model_mask(lig, n, apix, origin, 2.0, 1.0)
    out["cc_ligand"] = round(float(mv._cc_in(mm, v, mask)), 3)
    # the pocket's protein: residues of the deposited model with an atom within POCKET_A of the ligand
    from scipy.spatial import cKDTree
    Xd = np.asarray(dep.xyz, float)
    tree = cKDTree(Xd[[D[a] for a in D]])
    near = np.flatnonzero(tree.query(Xd)[0] <= POCKET_A)
    prot = np.array([i for i in near if str(dep.resname[i]) != info["code"] and str(dep.element[i]).upper() not in ("H", "D")], int)
    if len(prot) and len(model) == len(dep):
        out["protein_rmsd_a"] = round(float(np.sqrt(np.mean(np.sum((np.asarray(model.xyz)[prot] - Xd[prot]) ** 2, 1)))), 3)
        out["q_pocket_protein"] = round(float(np.nanmean(q[prot])), 3)
    return out


def run_case(cases, work, case, arms, starts, log=print):
    from celeris import jobs
    from celeris.project import Project
    info = json.load(open(os.path.join(cases, case, "case.json")))
    d = os.path.join(cases, case)
    root = os.path.join(work, case)
    p = Project(root)
    for f in ("pocket.cif", "map.mrc"):
        shutil.copyfile(os.path.join(d, f), os.path.join(root, f))
    os.makedirs(os.path.join(root, "models", "ccd"), exist_ok=True)
    ccd_text = open(os.path.join(d, "ligand.cif"), encoding="utf-8").read()
    dep = lc_read_model(os.path.join(d, "pocket.cif"))
    L = ligand_atoms(dep, info)
    mask = np.zeros(len(dep), bool)
    mask[list(L.values())] = True
    mv.write_cif(os.path.join(root, "start_perturbed.cif"), perturbed(dep, mask, int(case[2:])))
    from ligand_panel_geometry import coords
    Xi, el_i = coords(None, ccd_text)
    heavy = {a for a, e in el_i.items() if e != "H"}
    Ec = lc.from_ccd(ccd_text, info["code"])
    import mrcfile
    with mrcfile.open(os.path.join(d, "map.mrc"), permissive=True) as f:
        vol = np.array(f.data, np.float32)
    apix, origin = info["apix"], np.array(info["origin_a"])
    rows = []
    # the smiles dictionaries (the deposited pocket model names the atoms)
    dicts = {}
    for arm in ("smiles", "smiles_notors", "smiles_nocis"):
        if arm in arms:
            j = jobs.new_job(p, "LigandRestraints", {}, dict(compounds=f"{info['code']} {info['smiles']}", model="pocket.cif",
                                                             conformers=10, torsions="off" if arm.endswith("notors") else "rotatable",
                                                             **(dict(cis_trans="off") if arm.endswith("nocis") else {})))
            s = jobs.registry()["LigandRestraints"].run(p, j, log=lambda *a: None)
            dicts[arm] = (j.id, s)
    for start in starts:
        model_file = "pocket.cif" if start == "deposited" else "start_perturbed.cif"
        for arm in arms:
            t0 = time.time()
            row = dict(case=case, cls=info["cls"], arm=arm, start=start)
            try:
                if arm in dicts and not dicts[arm][1]["made"]:
                    raise ValueError("no dictionary: " + "; ".join(dicts[arm][1].get("errors", []))[:80])
                for f in os.listdir(os.path.join(root, "models", "ccd")):
                    os.remove(os.path.join(root, "models", "ccd", f))
                if arm == "ccd":
                    with open(os.path.join(root, "models", "ccd", f"{info['code']}.cif"), "w", encoding="utf-8") as fh:
                        fh.write(ccd_text)
                settings = dict(REFINE, model=model_file, map_path="map.mrc", resolution_a=float(info["resolution_a"]))
                inputs = {}
                if arm in dicts:
                    inputs["ligand_job"] = [dicts[arm][0]]
                j = jobs.new_job(p, "RefineModel", inputs, settings, label=f"{arm}_{start}")
                old = lc.ccd_monomer
                if arm == "self":
                    lc.ccd_monomer = lambda *a, **k: None
                try:
                    jobs.registry()["RefineModel"].run(p, j, log=lambda *a: None)
                finally:
                    lc.ccd_monomer = old
                job = p.job(j.id)
                mf = mv.model_file(job) or job.find("model.cif")
                out = mv.read_model(mf)
                row.update(score(lc_one(out), lc_one(dep), info, vol, apix, origin, Ec, Xi, heavy))
                summ = p.summary_of(job)
                row["self_restrained"] = info["code"] in (summ.get("self_restrained") or []) if isinstance(summ.get("self_restrained"), list) else None
                row["dictionary"] = [r["code"] for r in summ.get("ligand_restraints") or []]
            except Exception as e:                           # noqa: BLE001 - counted, not hidden
                import traceback
                traceback.print_exc()
                row["failure"] = f"{type(e).__name__}: {str(e)[:100]}"
            row["seconds"] = round(time.time() - t0, 1)
            log(f"{case} {arm:14s} {start:10s} " + (row.get("failure") or f"rmsd {row.get('rmsd_a')} Q {row.get('q_ligand')} CC {row.get('cc_ligand')} bond {row.get('bond_rmsd_vs_ideal')} ({row['seconds']} s)"))
            rows.append(row)
    return rows


def lc_read_model(path):
    return lc_one(mv.read_model(path))


def lc_one(m):
    from celeris.ligandreport import one_conformer
    return one_conformer(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--starts", default=",".join(STARTS))
    a = ap.parse_args()
    arms, starts = a.arms.split(","), a.starts.split(",")
    only = [s for s in a.only.split(",") if s]
    os.makedirs(a.work, exist_ok=True)
    rows = json.load(open(a.out))["rows"] if os.path.exists(a.out) else []
    done = {r["case"] for r in rows}
    for case in sorted(os.listdir(a.cases)):
        if not os.path.exists(os.path.join(a.cases, case, "case.json")) or (only and case not in only) or case in done:
            continue
        try:
            rows += run_case(a.cases, a.work, case, arms, starts, log=lambda s: print(s, flush=True))
        except Exception as e:                               # noqa: BLE001
            rows.append(dict(case=case, failure=f"{type(e).__name__}: {str(e)[:100]}"))
            print(case, "FAILED", e, flush=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(what="RefineModel with the ligand's restraints from different sources", arguments=public_arguments(a),
                           rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
