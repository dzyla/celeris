# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Free FSC against geometry, paired over the half-map cases, for RefineModel runs scored with score_slim
(OUT/scores/<tag>__<case>.json: phenix.molprobity + phenix.mtriage on both half maps).

    python scripts/geometry_pareto.py --scores OUT/scores --base TAG TAG ...

Per tag: n cases, medians of free FSC (half map 2), bonds, angles, Ramachandran outliers and Z, rotamer outliers, clash,
MolProbity, work - free; and the paired difference to --base (median, 95 % bootstrap of the median, 10,000 draws,
seed 20261130, higher / lower than the base by more than the tie band)."""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

KEYS = ("fsc_h2", "bond", "angle", "rama_out", "rama_z", "rot_out", "clash", "molprobity", "wf")
TIE = dict(fsc_h2=0.005, bond=0.0002, angle=0.02, rama_out=0.05, rama_z=0.1, rot_out=0.2, clash=0.3, molprobity=0.05, wf=0.005)


def load(scores, tag):
    out = {}
    for f in glob.glob(os.path.join(scores, f"{tag}__*.json")):
        d = json.load(open(f))
        if d.get("fsc_h2") is not None and d.get("bond") is not None:
            out[d["case"]] = d
    return out


def boot(diff, seed=20261130, n=10000):
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(diff), (n, len(diff)))
    m = np.median(diff[idx], axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("tags", nargs="+")
    a = ap.parse_args()
    base = load(a.scores, a.base)
    print(f"{'tag':10s} {'n':>3s} " + " ".join(f"{k:>10s}" for k in KEYS))
    for tag in [a.base] + a.tags:
        r = load(a.scores, tag)
        cases = sorted(set(r) & set(base))
        med = {k: np.median([r[c][k] for c in cases if r[c].get(k) is not None]) for k in KEYS}
        print(f"{tag:10s} {len(cases):3d} " + " ".join(f"{med[k]:10.4f}" for k in KEYS))
        if tag == a.base or len(cases) < 3:
            continue
        for k in KEYS:
            d = np.array([r[c][k] - base[c][k] for c in cases if r[c].get(k) is not None and base[c].get(k) is not None])
            lo, hi = boot(d)
            up, dn = int((d > TIE[k]).sum()), int((d < -TIE[k]).sum())
            print(f"    {k:10s} paired {np.median(d):+.4f} ({lo:+.4f} to {hi:+.4f})  higher {up} / lower {dn}")


if __name__ == "__main__":
    main()
