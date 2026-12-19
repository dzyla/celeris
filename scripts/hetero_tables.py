# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Markdown tables of the heterogeneity benchmark record (scripts/hetero_bench.py collect's JSON).

    python scripts/hetero_tables.py RECORD.json
"""
import json
import sys

ORDER = ("C-class3d", "C-class3d-v20", "R-noalign", "S-class3d", "C-hetero", "C-hetero-auto", "C-hetero-from-v20", "R-align", "S-hetero")
CASES = ("m1", "m2", "m3", "m4", "e10076", "h1", "h2", "m0")


def main(path):
    rec = json.load(open(path))
    by = {(s["case"], s["arm"]): s for s in rec["summary"]}
    rows = rec["rows"]
    print("| case | arm | ARI mean [min, max] | minority recall / precision | minority map FSC 20-8 / 8-5 A | job time (s) |")
    print("|---|---|--:|--:|--:|--:|")
    for c in CASES:
        for a in ORDER:
            s = by.get((c, a))
            if not s:
                continue
            rs = [r for r in rows if r["case"] == c and r["arm"] == a]
            k = s["minority_state"]
            f1 = [r["states"][k].get("fsc_truth_20_8") for r in rs]
            f2 = [r["states"][k].get("fsc_truth_8_5") for r in rs]
            fs = (f"{sum(f1) / len(f1):.3f} / {sum(f2) / len(f2):.3f}" if all(x is not None for x in f1 + f2) else "-")
            mr = f"{s['minority_recall_mean']:.3f} / {s['minority_precision_mean']:.3f}" if c not in ("m0", "m1") else "-"
            n = len(s["seeds"])
            print(f"| {c} | {a} | {s['ari_mean']:.3f} [{s['ari_min']:.3f}, {s['ari_max']:.3f}]{'' if n == 3 else f' ({n} seeds)'} "
                  f"| {mr} | {fs} | {s['seconds_mean']:.0f} |")


if __name__ == "__main__":
    main(sys.argv[1])
