# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""modelgeom's Ramachandran classes, clashes and bond / angle checks against the wwPDB validation report (MolProbity)
of the same deposited entries.

    python scripts/geometry_vs_wwpdb.py --dir /tmp/wwpdb 6CVM 6KFH 6SAE

Per entry: favoured / allowed / outlier percentages from both, the share of residues classed the same, the residues
that differ; the wwPDB clashscore next to ours (MolProbity's definition too: scripts/clashscore_vs_wwpdb.py measures
that agreement on its own) and the bond / angle
rmsZ of both.
"""
from __future__ import annotations

import argparse
import gzip
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from celeris import modelgeom as mg  # noqa: E402
from celeris import modelval as mv  # noqa: E402


def report(pid: str, d: str):
    p = os.path.join(d, f"{pid.lower()}_validation.xml")
    if not os.path.exists(p):
        u = f"https://files.rcsb.org/pub/pdb/validation_reports/{pid.lower()[1:3]}/{pid.lower()}/{pid.lower()}_validation.xml.gz"
        with urllib.request.urlopen(u, timeout=120) as r:
            open(p, "wb").write(gzip.decompress(r.read()))
    root = ET.parse(p).getroot()
    entry = root.find("Entry").attrib
    rama = {}
    for g in root.iter("ModelledSubgroup"):
        a = g.attrib
        if a.get("model", "1") != "1" or "rama" not in a:
            continue
        rama[(a["chain"], a["resnum"] + a.get("icode", "").strip(), a["resname"])] = a["rama"]
    return entry, rama


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.dir, exist_ok=True)
    code = {"Favored": 2, "Allowed": 1, "OUTLIER": 0}
    for pid in a.ids:
        entry, rama = report(pid, a.dir)
        m = mv.read_model(mv.fetch_model(pid, a.dir, log=lambda *x: None))
        g = mg.geometry(m)
        ours = {(c, n, r): v for c, n, r, v in zip(g["chain"].astype(str), g["num"].astype(str), g["name"].astype(str),
                                                   g["rama"]) if v >= 0}
        both = [k for k in ours if k in rama and rama[k] in code]
        theirs = np.array([code[rama[k]] for k in both])
        mine = np.array([ours[k] for k in both])
        n = len(both)
        s = g["summary"]
        print(f"{pid}: {n} residues rated by both; wwPDB favoured {100 * (theirs == 2).mean():.2f} % / allowed "
              f"{100 * (theirs == 1).mean():.2f} % / outliers {100 * (theirs == 0).mean():.2f} %; ours "
              f"{100 * (mine == 2).mean():.2f} / {100 * (mine == 1).mean():.2f} / {100 * (mine == 0).mean():.2f} %; same class "
              f"{100 * (mine == theirs).mean():.1f} %")
        print(f"   clashscore wwPDB {entry.get('clashscore')} vs ours {s['clash_score']} ({s['clash_kind']}); bonds "
              f"rmsZ {entry.get('bonds_rmsz')} vs {s['bond_rmsz']} (backbone + CB), angles {entry.get('angles_rmsz')} vs "
              f"{s['angle_rmsz']}; wwPDB rama outliers {entry.get('percent-rama-outliers')} %")
        diff = [(k, rama[k], ours[k]) for k in both if code[rama[k]] != ours[k]]
        print("   differ:", diff[:8])


if __name__ == "__main__":
    main()
