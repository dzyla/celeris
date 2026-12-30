# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Whole-model RefineModel on public membrane-protein cryo-EM entries with and without the restraint library's detergent /
lipid entries (scripts/make_monomer_restraints.py LIPIDS_OWN): arm `library` = the shipped library; arm `fallback` = the same
library with those entries removed, so that each such ligand is restrained by the PDB CCD's ideal geometry (the program's
way for a ligand the library lacks; no dictionary given). Needs a GPU (the queue's GPU ledger is used as for any inline job)
and the network (RCSB, EMDB, once).

    python scripts/ligand_library_refine.py --cases A,B,C --work DIR --out RECORD.json
        cases: 'CASE=PDBID:EMD-NNNNN' (CASE an anonymous id), e.g. M1=1ABC:EMD-12345

Scored on the refined model: for every library ligand residue, bond / angle rmsd to the CCD's ideal geometry and to the
library entry's own targets, chiral centres of the other hand, Q-score and map-model CC (soft mask 2 A about the ligand
atoms); for the rest of the model Q-score and CC_mask (3 A) and the heavy-atom rmsd to the deposited model. Paired
by case (both arms start from the deposited model).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from celeris import ligandcif as lc                      # noqa: E402
from celeris import modelval as mv                       # noqa: E402
from celeris import restraints as rs                     # noqa: E402
from public_record import public_arguments               # noqa: E402

CODES = ("DMU", "LDA", "D10", "DD9", "C8E", "BNG", "HTG", "6OU", "PGW", "HEM")     # the entries this change adds
SCORED = CODES + ("LMN", "DGA")                  # scored too: geostd's entries, unchanged (a control inside the GPCR cases)
REFINE = dict(morph="off", build_side_chains=False, validate=False, q_scores=False)
PDB_URL = "https://files.rcsb.org/download/{id}.cif"
CCD_URL = "https://files.rcsb.org/ligands/download/{id}.cif"
EMDB_MAP = "https://files.wwpdb.org/pub/emdb/structures/EMD-{n}/map/emd_{n}.map.gz"
EMDB_XML = "https://files.wwpdb.org/pub/emdb/structures/EMD-{n}/header/emd-{n}.xml"


def fetch(url, path, tries=4):
    if os.path.exists(path):
        return path
    req = urllib.request.Request(url, headers={"User-Agent": "celeris-benchmark/1.0"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=600) as f, open(path + ".part", "wb") as o:
                want = int(f.headers.get("Content-Length") or 0)
                shutil.copyfileobj(f, o)
            if want and os.path.getsize(path + ".part") != want:
                raise OSError("incomplete download")
            os.replace(path + ".part", path)
            return path
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(20 * (k + 1))
    return path


def prepare(case, pdb, emd, root):
    dl = os.path.join(root, "_downloads")
    os.makedirs(dl, exist_ok=True)
    n = emd.split("-")[1]
    cif = fetch(PDB_URL.format(id=pdb), os.path.join(dl, f"{pdb}.cif"))
    xml = fetch(EMDB_XML.format(n=n), os.path.join(dl, f"emd-{n}.xml"))
    gz = fetch(EMDB_MAP.format(n=n), os.path.join(dl, f"emd_{n}.map.gz"))
    mp = os.path.join(dl, f"emd_{n}.map")
    if not os.path.exists(mp):
        with gzip.open(gz, "rb") as i, open(mp, "wb") as o:
            shutil.copyfileobj(i, o)
    t = open(xml, encoding="utf-8", errors="replace").read()
    m = re.search(r"<resolution[^>]*>\s*([0-9.]+)\s*</resolution>", t)
    return cif, mp, float(m.group(1)) if m else 3.5


def ideal_terms(text):
    """(E-like dict with the CCD's ideal bonds and angles (heavy atoms; no chirality / planes), heavy atom names): any
    component, also the saccharide-typed ones that ligandcif.from_ccd leaves to the polymer reader."""
    from ligand_panel_geometry import coords
    X, el = coords(None, text)
    heavy = {a for a, e in el.items() if e != "H"}
    c = next(x for x in lc._blocks(text).values() if "_chem_comp_atom" in x)
    nb = {}
    bonds = []
    for b in c["_chem_comp_bond"]:
        a1, a2 = b["atom_id_1"], b["atom_id_2"]
        if a1 in heavy and a2 in heavy:
            bonds.append((a1, a2, float(np.linalg.norm(X[a1] - X[a2]))))
            nb.setdefault(a1, []).append(a2)
            nb.setdefault(a2, []).append(a1)
    angles = []
    for j, L in nb.items():
        for k in range(len(L)):
            for m in range(k + 1, len(L)):
                u, w = X[L[k]] - X[j], X[L[m]] - X[j]
                angles.append((L[k], j, L[m], math.degrees(math.acos(float(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)), -1, 1)))), 0.0))
    return dict(bonds=bonds, angles=angles, chir=[], planes={}, tors=[]), heavy


def library_terms(m, X):
    """Bond (A) and angle (deg) rmsd of the coordinates X (by atom name) to the library entry's targets (the PDB-measured
    values; the CCD's ideal where the entry fell back to it)."""
    if not m:
        return None, None
    n = m["atoms"]
    db = [float(np.linalg.norm(X[n[i]] - X[n[j]])) - d for i, j, d, _s in m["bonds"] if n[i] in X and n[j] in X]
    da = []
    for i, j, k, d, _s in m["angles"]:
        if n[i] in X and n[j] in X and n[k] in X:
            u, w = X[n[i]] - X[n[j]], X[n[k]] - X[n[j]]
            da.append(math.degrees(math.acos(float(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)), -1, 1)))) - d)
    r = lambda x: round(math.sqrt(float(np.mean(np.square(x)))), 4) if x else None      # noqa: E731
    return r(db), r(da)


def residues_of(model, code):
    from celeris.ligandreport import find_ligands
    return [l for l in find_ligands(model, code, include_common=True, max_ligands=1000) if l["name"] == code]


def score(model, dep, vol, apix, origin, ccd_cache, entries):
    import torch
    from ligand_panel_geometry import coords, terms_vs
    out = dict(ligands=0)
    v = torch.as_tensor(vol).to(mv._dev())
    q = mv.q_scores(v, model, apix, origin)
    n = vol.shape[0]
    per = []
    for code in SCORED:
        for lig in residues_of(model, code):
            idx = np.array(lig["all"], int)
            X = {str(model.name[i]).strip(): np.asarray(model.xyz[i], float) for i in idx}
            if code not in ccd_cache:
                txt = fetch(CCD_URL.format(id=code), os.path.join(ccd_cache["_dir"], f"{code}.cif"))
                text = open(txt, encoding="utf-8").read()
                ccd_cache[code] = ideal_terms(text)
            E, heavy = ccd_cache[code]
            g = terms_vs(E, X, heavy)
            lb, la = library_terms(entries.get(code), X)
            hv = np.array([i for i in idx if str(model.element[i]).upper() not in ("H", "D")], int)
            lg = mv.subset(model, hv)
            mm = mv.model_map(lg, n, apix, origin)
            mask = mv.model_mask(lg, n, apix, origin, 2.0, 1.0)
            per.append(dict(code=code, bond_rmsd=g["bond_rmsd"], angle_rmsd=g["angle_rmsd"], lib_bond_rmsd=lb, lib_angle_rmsd=la,
                            chiral_wrong=(g["chiral_defined"] - g["chiral_agree"]) if g["chiral_defined"] else 0,
                            q=float(np.nanmean(q[hv])), cc=float(mv._cc_in(mm, v, mask)), atoms=len(hv)))
    out["ligands"] = len(per)
    for k in ("bond_rmsd", "angle_rmsd", "lib_bond_rmsd", "lib_angle_rmsd", "q", "cc"):
        vals = [p[k] for p in per if p[k] is not None]
        out[f"ligand_{k}"] = round(float(np.mean(vals)), 4) if vals else None
    out["ligand_chiral_wrong"] = int(sum(p["chiral_wrong"] for p in per))
    out["per_ligand"] = per
    el = np.char.upper(np.asarray(model.element).astype(str))
    prot = np.flatnonzero(~np.isin(el, ("H", "D")) & ~np.isin(np.asarray(model.resname).astype(str), SCORED))
    out["q_rest"] = round(float(np.nanmean(q[prot])), 4)
    if len(model) == len(dep):
        Xd = np.asarray(dep.xyz, float)
        out["rest_rmsd_a"] = round(float(np.sqrt(np.mean(np.sum((np.asarray(model.xyz)[prot] - Xd[prot]) ** 2, 1)))), 4)
    mm = mv.model_map(mv.subset(model, prot), n, apix, origin)
    mask = mv.model_mask(mv.subset(model, prot), n, apix, origin, 3.0, 1.0)
    out["cc_mask_rest"] = round(float(mv._cc_in(mm, v, mask)), 4)
    return out


def run_case(case, pdb, emd, work, log=print):
    from celeris import jobs
    from celeris.project import Project
    from celeris.ligandreport import one_conformer
    root = os.path.join(work, case)
    os.makedirs(root, exist_ok=True)
    cif, mp, res = prepare(case, pdb, emd, work)
    p = Project(root)
    shutil.copyfile(cif, os.path.join(root, "model.cif"))
    shutil.copyfile(mp, os.path.join(root, "map.mrc"))
    dep = one_conformer(mv.read_model(os.path.join(root, "model.cif")))
    from celeris import maputil
    vol, apix = maputil.read_mrc(os.path.join(root, "map.mrc"))
    origin = np.array(maputil.mrc_origin(os.path.join(root, "map.mrc"), apix), float)
    if len(set(vol.shape)) != 1:               # the scoring functions take a cube: zeros added at the high ends
        n = max(vol.shape)
        vol = np.pad(vol, [(0, n - k) for k in vol.shape])
    cache = {"_dir": os.path.join(work, "_ccd")}
    os.makedirs(cache["_dir"], exist_ok=True)
    present = sorted({c for c in SCORED if residues_of(dep, c)})
    rows = []
    lib = rs.library()
    saved = {c: lib["monomers"][c] for c in SCORED if c in lib["monomers"]}
    removed = [c for c in CODES if c in saved]
    for arm in ("fallback", "library", "fallback_repeat"):
        t0 = time.time()
        row = dict(case=case, arm=arm, resolution_a=res, codes=present)
        try:
            for c in removed:
                lib["monomers"].pop(c, None)
            if arm == "library":
                lib["monomers"].update(saved)
            j = jobs.new_job(p, "RefineModel", {}, dict(REFINE, model="model.cif", map_path="map.mrc", resolution_a=res),
                             label=arm)
            jobs.registry()["RefineModel"].run(p, j, log=lambda *a: None)
            job = p.job(j.id)
            out = one_conformer(mv.read_model(mv.model_file(job) or job.find("model.cif")))
            row.update(score(out, dep, vol, apix, origin, cache, saved))
        except Exception as e:                           # noqa: BLE001 - counted, not hidden
            import traceback
            traceback.print_exc()
            row["failure"] = f"{type(e).__name__}: {str(e)[:100]}"
        finally:
            lib["monomers"].update(saved)
        row["seconds"] = round(time.time() - t0, 1)
        log(f"{case} {arm:9s} " + (row.get("failure") or
            f"ligands {row['ligands']} bond {row['ligand_bond_rmsd']}/{row['ligand_lib_bond_rmsd']} angle {row['ligand_angle_rmsd']}/{row['ligand_lib_angle_rmsd']} Q {row['ligand_q']} "
            f"CC {row['ligand_cc']} | rest Q {row['q_rest']} CC {row['cc_mask_rest']} rmsd {row.get('rest_rmsd_a')} ({row['seconds']} s)"))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    rows = json.load(open(a.out))["rows"] if os.path.exists(a.out) else []
    done = {r["case"] for r in rows}
    for spec in a.cases.split(","):
        case, rest = spec.split("=")
        pdb, emd = rest.split(":")
        if case in done:
            continue
        try:
            rows += run_case(case, pdb.upper(), emd, a.work, log=lambda s: print(s, flush=True))
        except Exception as e:                           # noqa: BLE001
            rows.append(dict(case=case, failure=f"{type(e).__name__}: {str(e)[:100]}"))
            print(case, "FAILED", e, flush=True)
        args = public_arguments(a)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(what="RefineModel with and without the library's detergent / lipid entries", arguments=args,
                           rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
