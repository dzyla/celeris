# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The GPU hardware benchmark record: rows of scripts/gpu_scaling_bench.py `job` (one file per card, lines
"ROW <card> {json}") -> medians per card and job, relative speed against the base card, quality numbers.

    gpu_hardware_record.py --base rtx5090 --out RECORD.json --md TABLE.md rows_<card>.txt ... [--case case_01]

The first pass of every card (tag rwarm) is the warm-up and is not counted."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments  # noqa: E402

LABEL = {"class2d_A": "Class2D, 39,352 particles, 50 classes", "class2d_B": "Class2D, 4,452 particles, 20 classes",
         "initmodel_B": "InitialModel (D2), 4,452 particles", "refine_A": "Refine3D (C4), 39,352 particles"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default="")
    ap.add_argument("--case", default="case_01")
    a = ap.parse_args()
    cards, data = [], {}
    for f in a.rows:
        for ln in open(f):
            if not ln.startswith("ROW "):
                continue
            _, card, js = ln.split(" ", 2)
            r = json.loads(js)
            if card not in cards:
                cards.append(card)
            if r["tag"] != "rwarm" and r.get("seconds"):
                data.setdefault((card, r["job"]), []).append(r)
    jobs = [j for j in LABEL if any((c, j) in data for c in cards)]
    rec = dict(arguments=public_arguments(vars(ap.parse_args()), case=a.case), cards=cards, jobs={})
    for j in jobs:
        rec["jobs"][j] = {}
        for c in cards:
            rs = data.get((c, j), [])
            if not rs:
                continue
            sec = statistics.median(r["seconds"] for r in rs)
            rec["jobs"][j][c] = dict(runs=len(rs), seconds=[r["seconds"] for r in rs], median_seconds=sec,
                                     per_s=round(rs[0]["per_s"] * rs[0]["seconds"] / sec, 1),
                                     peak_allocated_gib=max(r["torch_peak_allocated_gib"] for r in rs),
                                     quality=rs[-1].get("quality"))
        b = rec["jobs"][j].get(a.base)
        for c, v in rec["jobs"][j].items():
            v["speed_vs_base"] = round(b["median_seconds"] / v["median_seconds"], 3) if b else None
    json.dump(rec, open(a.out, "w"), indent=1)
    if a.md:
        L = ["| Job | " + " | ".join(f"{c} s (particles/s) [peak GiB]" for c in cards) + " |", "|---|" + "---|" * len(cards)]
        for j in jobs:
            row = [LABEL[j]]
            for c in cards:
                v = rec["jobs"][j].get(c)
                row.append("-" if not v else f"{v['median_seconds']:.0f} ({v['per_s']:.0f}) [{v['peak_allocated_gib']}] "
                           f"x{v['speed_vs_base']}")
            L.append("| " + " | ".join(row) + " |")
        open(a.md, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
