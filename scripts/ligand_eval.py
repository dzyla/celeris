# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ligand report on deposited EMDB / PDB entries against the wwPDB validation reports, and decoys for the verdict's
calibration.

    python scripts/ligand_eval.py run --project /data/ligands --entries 8CT4:26981:2.17 9ZBA:73980:2.15 ...
    python scripts/ligand_eval.py decoys --project /data/ligands --entries 8CT4 ...   # each ligand moved off its site
    python scripts/ligand_eval.py table --project /data/ligands

run: per entry an ImportMap job (the EMDB map with its half maps, the deposited resolution) and a LigandReport job on
the PDB model; then the wwPDB validation report's per-residue Q-score and atom inclusion of every ligand (the
"published opinion") beside the job's numbers, in <project>/ligand_eval.json / .csv.
decoys: the same ligands rigidly moved off their sites (rotated at random about their centre and shifted 4-8 A in a
random direction; seeds fixed) into a copy of the model, reported by a LigandReport job each: what the measures read
where the model puts a ligand the map does not hold.
table: the calibration table (true sites against decoys) and the verdict counts at the current thresholds.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "celeris/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read()
    return gzip.decompress(b) if url.endswith(".gz") else b


def wwpdb_ligands(pdb: str, folder: str) -> dict:
    """{'A:NAME:NUM': (Q, inclusion)} from the entry's wwPDB validation report (XML)."""
    p = pdb.lower()
    f = os.path.join(folder, f"{p}_validation.xml")
    if not os.path.exists(f):
        with open(f, "wb") as fh:
            fh.write(_get(f"https://files.rcsb.org/pub/pdb/validation_reports/{p[1:3]}/{p}/{p}_validation.xml.gz"))
    x = open(f, encoding="utf-8", errors="replace").read()
    out = {}
    for m in re.finditer(r"<ModelledSubgroup ([^>]*)>", x):
        a = dict(re.findall(r'(\S+)="([^"]*)"', m.group(1)))
        key = f"{a.get('chain')}:{a.get('resname')}:{a.get('resnum', '').strip()}{a.get('icode', '').strip()}"
        q = a.get("Q_score")
        inc = a.get("residue_inclusion")
        out[key] = (float(q) if q not in (None, "") else None, float(inc) if inc not in (None, "") else None)
    return out


def _project(root: str):
    from celeris.project import Project
    os.makedirs(root, exist_ok=True)
    return Project(root)


def _run(prj, job):
    from celeris import scheduler
    scheduler.run_job(prj, job)
    j = prj.job(job.id if hasattr(job, "id") else job)
    if j.status != "finished":
        raise RuntimeError(f"{j.name}: {j.status} {prj.summary_of(j).get('error')}")
    return j


def _import_map(prj, emdb: str, res: float):
    from celeris import jobs
    for r in prj.jobs().itertuples():
        if r.type == "ImportMap" and r.status == "finished" and json.loads(r.params).get("emdb_id") == emdb:
            return prj.job(int(r.id))
    j = jobs.new_job(prj, "ImportMap", {}, dict(emdb_id=emdb, resolution_a=res), label=f"EMD-{emdb}")
    return _run(prj, j)


def cmd_run(a):
    from celeris import jobs
    prj = _project(a.project)
    xml_dir = os.path.join(a.project, "wwpdb")
    os.makedirs(xml_dir, exist_ok=True)
    rows = []
    for e in a.entries:
        pdb, emdb, res = e.split(":")
        mj = _import_map(prj, emdb, float(res))
        lj = jobs.new_job(prj, "LigandReport", {"map": mj.id}, dict(model=pdb, **(json.loads(a.settings) if a.settings
                                                                                  else {})), label=pdb)
        lj = _run(prj, lj)
        d = json.load(open(lj.find("ligands.json")))
        ww = wwpdb_ligands(pdb, xml_dir)
        for r in d["ligands"]:
            wq, wi = ww.get(r["ligand"], (None, None))
            rows.append(dict(entry=pdb, emdb=f"EMD-{emdb}", job=lj.name, wwpdb_q=wq, wwpdb_inclusion=wi,
                             **{k: v for k, v in r.items() if k not in ("atoms", "pocket_fsc", "clash_list")}))
        print(f"{pdb}: {len(d['ligands'])} ligands, {lj.name}", flush=True)
    _save(a.project, "ligand_eval", rows)


def _save(root, name, rows):
    with open(os.path.join(root, f"{name}.json"), "w") as f:
        json.dump(rows, f, indent=1, default=str)
    cols = ["entry", "ligand", "verdict", "resolution_a", "local_res_ligand_a", "local_res_pocket_a", "pocket_fsc_a",
            "q", "wwpdb_q", "q_expected", "dq", "cc", "density_ratio", "omit_z", "protein_z", "omit_ratio", "half_r",
            "omit_cc", "residual_z", "inclusion", "wwpdb_inclusion", "pose_share", "b_ratio", "clashes",
            "dictionary_source", "reasons", "concerns"]
    with open(os.path.join(root, f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([" | ".join(r[c]) if isinstance(r.get(c), list) else r.get(c) for c in cols])


def _moved_model(src: str, dst: str, keys: list, seed: int):
    """A copy of the model with each named ligand turned at random about its centre and shifted 4-8 A."""
    from scipy.spatial.transform import Rotation
    from celeris import modelval as mv
    from celeris.ligandreport import find_ligands, one_conformer
    m = one_conformer(mv.read_model(src))
    rng = np.random.default_rng(seed)
    for lig in find_ligands(m, ", ".join(keys)):
        idx = lig["all"]
        c = m.xyz[idx].mean(0)
        R = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
        d = rng.normal(size=3)
        d *= rng.uniform(4.0, 8.0) / np.linalg.norm(d)
        m.xyz[idx] = (m.xyz[idx] - c) @ R.T + c + d
    mv.write_cif(dst, m, name="decoys")


def cmd_decoys(a):
    from celeris import jobs
    prj = _project(a.project)
    base = json.load(open(os.path.join(a.project, "ligand_eval.json")))
    rows = []
    for e in a.entries:
        pdb = e.split(":")[0]
        mine = [r for r in base if r["entry"] == pdb]
        if not mine:
            continue
        keys = sorted({r["ligand"] for r in mine})
        lj0 = prj.job(mine[0]["job"])
        map_ref = lj0.params["map"]
        src = os.path.join(a.project, "models", f"{pdb.lower()}.cif")
        for seed in range(a.seeds):
            dst = os.path.join(a.project, "models", f"{pdb.lower()}_decoy{seed}.cif")
            _moved_model(src, dst, keys, 1000 * seed + 7)
            lj = jobs.new_job(prj, "LigandReport", {"map": map_ref}, dict(model=dst, ligands=", ".join(keys)),
                              label=f"{pdb}_decoy{seed}")
            lj = _run(prj, lj)
            d = json.load(open(lj.find("ligands.json")))
            for r in d["ligands"]:
                rows.append(dict(entry=pdb, decoy=seed, job=lj.name,
                                 **{k: v for k, v in r.items() if k not in ("atoms", "pocket_fsc", "clash_list")}))
            print(f"{pdb} decoy {seed}: {lj.name}", flush=True)
    _save(a.project, "ligand_decoys", rows)


def cmd_table(a):
    from celeris.ligandreport import verdict
    base = json.load(open(os.path.join(a.project, "ligand_eval.json")))
    dec = json.load(open(os.path.join(a.project, "ligand_decoys.json"))) if os.path.exists(
        os.path.join(a.project, "ligand_decoys.json")) else []
    keys = ("q", "wwpdb_q", "q_expected", "dq", "cc", "local_res_ligand_a", "pocket_fsc_a", "density_ratio", "omit_z",
            "omit_ratio", "half_r", "omit_cc", "inclusion", "pose_share")
    print("entry  ligand            " + " ".join(f"{k[:9]:>9}" for k in keys) + "  verdict")
    for r in base:
        word = verdict(r)[0]
        print(f"{r['entry']:6} {r['ligand']:17} " + " ".join(
            f"{r.get(k):9.3f}" if isinstance(r.get(k), (int, float)) else f"{'-':>9}" for k in keys) + f"  {word}")
    if dec:
        print("\ndecoys:")
        for r in dec:
            word = verdict(r)[0]
            print(f"{r['entry']:6} {r['ligand']:17} " + " ".join(
                f"{r.get(k):9.3f}" if isinstance(r.get(k), (int, float)) else f"{'-':>9}" for k in keys) + f"  {word}")
        for name, rows in (("deposited", base), ("decoys", dec)):
            c = {}
            for r in rows:
                w = verdict(r)[0]
                c[w] = c.get(w, 0) + 1
            print(name, c)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "decoys", "table"))
    ap.add_argument("--project", required=True)
    ap.add_argument("--entries", nargs="*", default=[])
    ap.add_argument("--settings", default="")
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args(argv)
    {"run": cmd_run, "decoys": cmd_decoys, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
