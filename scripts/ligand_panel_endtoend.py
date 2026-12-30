# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One pocket case of the LigandRestraints panel through the product's own route (the Python API, the job queue and its GPU
ledger): a Ligand restraints job from the case's SMILES with the pocket model for atom names, then Refine model in map with that
job as `ligand_job`, with the full report on (validate), and the ligand geometry the report states.

    python scripts/ligand_panel_endtoend.py --case DIR/cases/LR02 --project DIR/e2e --out RECORD.json

Prints the Ligand restraints table, the dictionary the refinement used (summary `ligand_restraints`: code, file, sha256, counts)
and the report's `ligand_geometry` (bond / angle RMSZ against the dictionary and the counts of terms beyond 4 sd).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments               # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="pocket.cif", help="the model refined (pocket.cif: the deposited pocket)")
    a = ap.parse_args()
    import celeris as cel
    info = json.load(open(os.path.join(a.case, "case.json")))
    prj = cel.open(a.project, create=True)
    for f in ("pocket.cif", "map.mrc"):
        shutil.copyfile(os.path.join(a.case, f), os.path.join(prj.root, f))
    lig = prj.ligand_restraints(compounds=f"{info['code']} {info['smiles']}", model="pocket.cif", label="dictionary", inline=True)
    comp = lig.summary["table"][0]
    ref = prj.refine_model(ligand_job=[lig.id], model=a.start, map_path="map.mrc", resolution_a=float(info["resolution_a"]),
                           morph="off", build_side_chains=False, label="with the dictionary", inline=True)
    s = ref.summary
    rec = dict(what="Ligand restraints job -> Refine model in map with ligand_job, inline", arguments=public_arguments(a),
               case=info["case"], ligand_restraints_job=dict(summary={k: lig.summary.get(k) for k in ("made", "failed", "warnings", "checks")},
                                                             compound=comp),
               refine=dict(status=ref.status, ligand_restraints=s.get("ligand_restraints"), self_restrained=s.get("self_restrained"),
                           ligand_geometry=s.get("ligand_geometry"), warnings=s.get("warnings"),
                           cc_mask=s.get("cc_mask"), fsc_model_map_a=s.get("fsc_model_map_a")))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=str)
    print(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    main()
