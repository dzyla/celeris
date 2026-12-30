# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Paired comparison of RefineModel arms on the held-out half-map pairs (model-refine-heldout-v040.md: set A half 1 with
an AlphaFold DB start, set B half 1 with the deposited / perturbed start), and against Phenix's recorded runs.

    python scripts/heldout_pairs.py --arm base=DIR --arm new=DIR --phenix DIR --base base [--json OUT.json]

DIR: a folder of external scores <tag>__<case>.json (modelrefine_heldout.py score); the Phenix folder holds phenix__<case>.json.
Per set and arm: n, medians of every metric; per arm against --base and against Phenix: median paired difference, 95 %
bootstrap of the median (10,000 draws, seed 20261130), cases higher / lower than the tie band."""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

SETS = {"A: half 1, AlphaFold DB start": ("half1_af",), "B: half 1, deposited / perturbed": ("half1_dep", "half1_p1.0")}
METRICS = ("fsc_h2", "cc_mask_h2", "q_h2", "fsc_work_minus_free", "bond", "angle", "rama_out", "rama_fav", "rama_z", "rot_out",
           "clash", "molprobity")
TIE = dict(fsc_h2=0.005, cc_mask_h2=0.005, q_h2=0.005, fsc_work_minus_free=0.005, bond=0.0002, angle=0.02, rama_out=0.05,
           rama_fav=0.2, rama_z=0.1, rot_out=0.2, clash=0.3, molprobity=0.05)


def load(folder, prefix):
    out = {}
    for f in glob.glob(os.path.join(folder, f"{prefix}__*.json")):
        d = json.load(open(f))
        if d.get("error"):
            continue
        out[d["case"]] = d
    return out


def boot(diff, seed=20261130, n=10000):
    g = np.random.default_rng(seed)
    m = np.median(diff[g.integers(0, len(diff), (n, len(diff)))], axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b, cases, k):
    d = np.array([a[c][k] - b[c][k] for c in cases if a[c].get(k) is not None and b[c].get(k) is not None], float)
    if len(d) < 3:
        return None
    lo, hi = boot(d)
    return dict(n=len(d), median=float(np.median(d)), lo=lo, hi=hi, higher=int((d > TIE[k]).sum()), lower=int((d < -TIE[k]).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=DIR (scores folder; tag cw0)")
    ap.add_argument("--phenix", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    arms = {n: load(d, "cw0") for n, d in (x.split("=", 1) for x in a.arm)}
    phx = load(a.phenix, "phenix")
    rec = {}
    for sname, starts in SETS.items():
        pick = lambda r: {c: v for c, v in r.items() if any(c.endswith("_" + s) for s in starts)}  # noqa: E731
        base = pick(arms[a.base])
        print(f"\n== {sname}")
        for name, r in list(arms.items()) + [("phenix", phx)]:
            r = pick(r)
            cases = sorted(set(r) & set(base) & set(pick(phx)))
            med = {k: float(np.median([r[c][k] for c in cases if r[c].get(k) is not None])) for k in METRICS if any(r[c].get(k) is not None for c in cases)}
            print(f"{name:8s} n={len(cases):2d} " + " ".join(f"{k}={med[k]:.4g}" for k in med))
            rec.setdefault(sname, {})[name] = dict(n=len(cases), medians=med)
            if name == a.base:
                continue
            for ref_name, ref in ((a.base, base), ("phenix", pick(phx))):
                if ref_name == name:
                    continue
                for k in METRICS:
                    p = paired(r, ref, cases, k)
                    if p:
                        rec[sname][name].setdefault("vs_" + ref_name, {})[k] = p
                        print(f"    {name} - {ref_name:6s} {k:20s} {p['median']:+.4f} ({p['lo']:+.4f} to {p['hi']:+.4f}) higher {p['higher']} / lower {p['lower']}")
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
