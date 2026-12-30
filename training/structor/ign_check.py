# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor low-resolution arms: what IGN_LEVEL and the weak-density sampler do on maps of each resolution bin.

    python ign_check.py DATA OUT.json [--keys train,val] [--limit 0] [--levels 0.05,0.1,0.15,0.2,0.3]

Per entry of the split.json lists (prep files from fetch.py get): the share of C-alphas (all and the weak-sampler's
draws) whose density (data.weak_score's 3^3 mean, network units) lies below each level, the share of map voxels the
ignore mask marks (density above IGN_LEVEL and farther than IGN_DIST voxels from every modelled heavy atom) and the
share of voxels above IGN_LEVEL that are not near the model (what the mask removes from the negatives). Per
resolution bin (2-3, 3-3.5, 3.5-4.5, 4.5-5.5, 5.5-6.5, 6.5-8 A) the median and the quartiles over entries.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

BINS = [(0, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5), (5.5, 6.5), (6.5, 99)]


def entry_stats(path, levels):
    e = D.load_entry(path, cache=False)
    v = e["vol"].astype(np.float32)
    ca = np.clip(np.rint(e["ca"]).astype(int), 1, np.array(v.shape) - 2)
    dens = np.mean([v[ca[:, 0] + i, ca[:, 1] + j, ca[:, 2] + k] for i in (-1, 0, 1) for j in (-1, 0, 1)
                    for k in (-1, 0, 1)], 0) if len(ca) else np.zeros(0)
    w = D.weak_score(e)
    p = (w ** D.WEAK_POW + D.WEAK_FLOOR)
    p = p / p.sum() if len(p) else p
    out = {f"ca_below_{lv:g}": float((dens < lv).mean()) for lv in levels}
    out.update({f"drawn_below_{lv:g}": float(((dens < lv) * p).sum()) for lv in levels})
    out["ca_density_median"] = float(np.median(dens)) if len(dens) else float("nan")
    occ = np.ones(v.shape, bool)
    q = np.rint(np.load(path)["heavy"]).astype(int)
    ok = np.all((q >= 0) & (q < np.array(v.shape)), axis=1)
    occ[q[ok, 0], q[ok, 1], q[ok, 2]] = False
    far = ndimage.distance_transform_edt(occ) > D.IGN_DIST
    for lv in levels:
        out[f"ign_voxels_{lv:g}"] = float(((v > lv) & far).mean())
    out["above_level_far_share"] = float(((v > D.IGN_LEVEL) & far).sum() / max((v > D.IGN_LEVEL).sum(), 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--keys", default="train,val")
    ap.add_argument("--limit", type=int, default=0, help="at most this many entries per resolution bin")
    ap.add_argument("--levels", default="0.05,0.1,0.15,0.2,0.3")
    a = ap.parse_args(argv)
    levels = [float(x) for x in a.levels.split(",")]
    sp = json.load(open(os.path.join(a.data, "split.json")))
    ents = [e for k in a.keys.split(",") for e in sp[k]]
    per, got = {}, {b: 0 for b in BINS}
    for e in ents:
        b = next(b for b in BINS if b[0] < e["res"] <= b[1] or (b[0] == 0 and e["res"] <= b[1]))
        p = os.path.join(a.data, "prep", e["emdb"] + ".npz")
        if not os.path.exists(p) or (a.limit and got[b] >= a.limit):
            continue
        try:
            per[e["emdb"]] = dict(res=e["res"], bin=list(b), **entry_stats(p, levels))
            got[b] += 1
        except Exception as ex:                     # noqa: BLE001
            print("skip", e["emdb"], repr(ex)[:100], flush=True)
    keys = [k for k in next(iter(per.values())) if k not in ("res", "bin")] if per else []
    summ = {}
    for b in BINS:
        rows = [r for r in per.values() if tuple(r["bin"]) == b]
        if rows:
            summ[f"{b[0]}-{b[1]}"] = dict(n=len(rows), **{k: [round(float(np.percentile([r[k] for r in rows], q)), 4)
                                                             for q in (25, 50, 75)] for k in keys})
    json.dump(dict(ign_level=D.IGN_LEVEL, ign_dist=D.IGN_DIST, summary=summ, per_entry=per), open(a.out, "w"), indent=1)
    for k, s in summ.items():
        print(k, "n", s["n"], "C-alphas < 0.15:", s["ca_below_0.15"], "drawn < 0.15:", s["drawn_below_0.15"],
              "ign voxels:", s["ign_voxels_0.15"], flush=True)


if __name__ == "__main__":
    main()
