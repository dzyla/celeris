# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tables of the LigandRestraints panel from the records of scripts/ligand_panel_geometry.py and
scripts/ligand_panel_refine.py: per arm and start the median of each score over the cases, and the paired difference of
every arm to a reference arm (median, 95 % bootstrap interval of the median, cases better / worse / tied).

    python scripts/ligand_panel_summary.py --geometry geo.json --refine refine.json --out RECORD.json [--md RECORD.md]
        [--prepare-failures N] [--panel-cases N]

A difference counts as better or worse when it exceeds the tie width of its score (rmsd 0.05 A, Q and CC 0.01, bond rmsd
0.002 A, angle rmsd 0.2 deg, protein rmsd 0.05 A). Cases that failed in an arm are listed with the reason and left out of that arm's
pairs. Case IDs only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments               # noqa: E402

# score: (tie width, lower is better)
SCORES = {"rmsd_a": (0.05, True), "q_ligand": (0.01, False), "cc_ligand": (0.01, False), "bond_rmsd_vs_ideal": (0.002, True),
          "angle_rmsd_vs_ideal": (0.2, True), "plane_rms_max": (0.01, True), "protein_rmsd_a": (0.05, True),
          "q_pocket_protein": (0.01, False)}


def boot_median(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = np.median(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def table(rows, ref_arm):
    out = {}
    starts = sorted({r["start"] for r in rows if "start" in r})
    for start in starts:
        by = {}
        for r in rows:
            if r.get("start") == start and "failure" not in r:
                by.setdefault(r["arm"], {})[r["case"]] = r
        fails = [dict(case=r["case"], arm=r["arm"], why=r["failure"]) for r in rows if r.get("start") == start and "failure" in r]
        res = dict(arms={}, paired={}, failures=fails)
        for arm, d in by.items():
            res["arms"][arm] = dict(n=len(d), **{k: dict(median=round(float(np.median([v[k] for v in d.values() if v.get(k) is not None])), 4),
                                                         mean=round(float(np.mean([v[k] for v in d.values() if v.get(k) is not None])), 4))
                                                 for k in SCORES if any(v.get(k) is not None for v in d.values())},
                                    chirality_flipped_cases=sum(1 for v in d.values() if v.get("chirality_flipped")))
        ref = by.get(ref_arm, {})
        for arm, d in by.items():
            if arm == ref_arm:
                continue
            cs = sorted(set(d) & set(ref))
            pr = {}
            for k, (tie, low) in SCORES.items():
                diff = np.array([d[c][k] - ref[c][k] for c in cs if d[c].get(k) is not None and ref[c].get(k) is not None], float)
                if not len(diff):
                    continue
                better = int(np.sum(diff < -tie)) if low else int(np.sum(diff > tie))
                worse = int(np.sum(diff > tie)) if low else int(np.sum(diff < -tie))
                pr[k] = dict(median_diff=round(float(np.median(diff)), 4), ci95=boot_median(diff), better=better, worse=worse,
                             tied=int(len(diff) - better - worse), n=int(len(diff)))
            res["paired"][f"{arm} - {ref_arm}"] = pr
        out[start] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--refine", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default="")
    ap.add_argument("--panel-cases", type=int, default=0)
    ap.add_argument("--prepare-failures", default="")
    a = ap.parse_args()
    geo = json.load(open(a.geometry))
    ref = json.load(open(a.refine))
    rows = [r for r in ref["rows"] if "arm" in r or "failure" in r]
    rec = dict(what="LigandRestraints on a panel of deposited ligands: geometry and refinement", arguments=public_arguments(a),
               panel_cases=a.panel_cases, prepare_failures=a.prepare_failures, geometry=geo["summary"], rdkit=geo.get("rdkit"),
               refine_vs_ccd=table(rows, "ccd"), refine_vs_self=table(rows, "self"),
               classes={c: sorted({r["case"] for r in rows if r.get("cls") == c and "arm" in r}) for c in
                        sorted({r.get("cls") for r in rows if r.get("cls")})})
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(markdown(rec))
    print(markdown(rec))


def markdown(rec) -> str:
    g = rec["geometry"]
    L = ["# LigandRestraints on a panel of deposited ligands", "",
         f"Panel: {rec['panel_cases']} pocket cases chosen; {g['cases']} reached the geometry comparison "
         f"({g['made']} dictionaries made, {len(g['failed'])} failed). RDKit {rec.get('rdkit')}.", ""]
    L += ["## Geometry (heavy atoms, bonds / angles defined by both sets)", "",
          "| Restraints | vs CCD ideal bonds (A) | vs CCD ideal angles (deg) | vs deposited bonds | vs deposited angles |", "|---|---|---|---|---|"]
    for tag, name in (("smiles", "from SMILES"), ("ccd", "from CCD ideal coordinates")):
        f = lambda r, q: g[f"{tag}_vs_{r}_{q}"]                                            # noqa: E731
        L.append(f"| {name} | {f('ideal', 'bond_rmsd')['median']} | {f('ideal', 'angle_rmsd')['median']} | "
                 f"{f('deposited', 'bond_rmsd')['median']} | {f('deposited', 'angle_rmsd')['median']} |")
    L += ["", f"Chirality: {g['chirality_vs_ideal']}. Torsions of the SMILES restraints within 30 / 60 deg of the deposited ligand: "
              f"{g['smiles_torsions_vs_deposited']}.", ""]
    for key, ref in (("refine_vs_ccd", "ccd"), ("refine_vs_self", "self")):
        for start, t in rec[key].items():
            L += [f"## Refinement, {start} start, paired against `{ref}`", "",
                  "| Arm | n | " + " | ".join(SCORES) + " |", "|---|---|" + "---|" * len(SCORES)]
            for arm, d in t["arms"].items():
                L.append(f"| {arm} | {d['n']} | " + " | ".join(str(d.get(k, {}).get("median", "")) for k in SCORES) + " |")
            for pair, pr in t["paired"].items():
                L += ["", f"{pair}: " + "; ".join(f"{k} {v['median_diff']:+} {v['ci95']} ({v['better']} better / {v['worse']} worse / {v['tied']} tied)"
                                                  for k, v in pr.items())]
            L.append("")
            if t["failures"]:
                L.append("Failures: " + "; ".join(f"{f['case']} {f['arm']}: {f['why']}" for f in t["failures"]))
                L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
