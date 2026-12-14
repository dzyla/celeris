# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""modelval.report on a deposited model in its EMDB map against the wwPDB validation report of the entry: per-residue
Q-scores (wwPDB runs MapQ) and atom inclusion at the primary contour, plus the geometry (MolProbity).

    python scripts/modelval_vs_wwpdb.py --map emd_7770.mrc --model 6CVM --res 1.9 --dir /tmp/wwpdb [--sym D2]

Prints mean Q (ours, wwPDB), the Pearson correlation of the per-residue Q-scores and their mean absolute difference,
atom inclusion (all / backbone) ours vs wwPDB at the same contour, and the time of the report. Writes
<dir>/<id>_vs_wwpdb.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from celeris import modelval as mv  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from geometry_vs_wwpdb import report as wwpdb_report  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--res", type=float, required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.dir, exist_ok=True)
    entry, _ = wwpdb_report(a.model, a.dir)
    root = ET.parse(os.path.join(a.dir, f"{a.model.lower()}_validation.xml")).getroot()
    wq = {}
    for g in root.iter("ModelledSubgroup"):
        x = g.attrib
        if x.get("model", "1") == "1" and "Q_score" in x:
            wq[f"{x['chain']}:{x['resnum']}{x.get('icode', '').strip()}:{x['resname']}"] = float(x["Q_score"])
    from celeris.importmap import _cube, _header
    v, ap_, o = _header(a.map)
    v, o, _ = _cube(v, o, ap_)
    m = mv.read_model(mv.fetch_model(a.model, a.dir, log=lambda *x: None))
    contour = float(entry["contour_level_primary_map"]) if entry.get("contour_level_primary_map") else None
    t0 = time.time()
    r = mv.report(v, m, ap_, o, res_a=a.res, contour=contour, log=print)
    secs = time.time() - t0
    s = r["summary"]
    t = r["residues"]
    keys = [k for k, q in zip(t["key"], t["q"]) if q is not None and k in wq]
    ours = np.array([t["q"][t["key"].index(k)] for k in keys])
    theirs = np.array([wq[k] for k in keys])
    out = dict(model=a.model, residues=len(keys), q_mean_ours=round(float(ours.mean()), 4),
               q_mean_wwpdb=round(float(theirs.mean()), 4), q_pearson=round(float(np.corrcoef(ours, theirs)[0, 1]), 4),
               q_mean_abs_diff=round(float(np.abs(ours - theirs).mean()), 4),
               inclusion_all_ours=s["atom_inclusion"], inclusion_all_wwpdb=float(entry.get("atom_inclusion_all_atoms", "nan")),
               inclusion_bb_ours=s["backbone_inclusion"], inclusion_bb_wwpdb=float(entry.get("atom_inclusion_backbone", "nan")),
               contour=contour, cc_mask=s["cc_mask"], cc_volume=s.get("cc_volume"), cc_peaks=s.get("cc_peaks"),
               fsc05=s["map_model_masked_0.5_a"], wwpdb_fsc05=entry.get("calculated_fsc_resolution_by_cutoff_0.5"),
               rama_favoured=s.get("rama_favoured_pct"), clash_score=s.get("clash_score"),
               wwpdb_clashscore=entry.get("clashscore"), seconds=round(secs, 1))
    print(json.dumps(out, indent=1))
    with open(os.path.join(a.dir, f"{a.model.lower()}_vs_wwpdb.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
