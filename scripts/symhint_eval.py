# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Suggest symmetry (symhint.suggest) on maps with a known group: the rank of that group and the suggestion, for each
map as deposited and after `turns` random rotations with a shift of up to shift-px voxels (a C1 map in an arbitrary
frame, off centre).

    python scripts/symhint_eval.py --maps ID:GROUP:MAP.mrc ... [--res 8] [--turns 2] [--shift-px 4] [--seed 0]
        [--record RESULT.json]

GROUP is the group the map has: a point group, C1 for a map without one (a correct result suggests none), or helical
(a correct result is reported helical, with no point group). ID is the public accession (EMD-NNNN) or an anonymous
case ID; the record holds IDs, groups and numbers, never paths (public_record.public_arguments).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _random_rotation(g):
    q = torch.randn(4, generator=g)
    q = q / q.norm()
    a, b, c, d = q.tolist()
    return torch.tensor([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                         [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                         [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def main():
    import mrcfile
    from celeris import abinitio as ab, gpu, symhint as sh
    from celeris.jobs import cube_map
    from celeris.symalign import _fshift
    from public_record import public_arguments
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", required=True, help="ID:GROUP:MAP (GROUP: a point group, C1 or helical)")
    ap.add_argument("--res", type=float, default=8.0)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--shift-px", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record", default="")
    a = ap.parse_args()
    dev = gpu.default() if gpu.available() else "cpu"
    g = torch.Generator().manual_seed(a.seed)
    rows = []
    for spec in a.maps:
        cid, group, path = spec.split(":", 2)
        with mrcfile.open(path, permissive=True) as m:
            v = cube_map(torch.from_numpy(np.asarray(m.data, np.float32).copy())).to(dev)
            apix = float(m.voxel_size.x)
        for trial in range(a.turns + 1):
            x = v
            if trial:
                R = _random_rotation(g).float().to(dev)
                x = ab._rotate_volumes(v, R[None])[0]
                x = _fshift(x, (torch.rand(3, generator=g) * 2 - 1) * a.shift_px)
            t0 = time.perf_counter()
            r = sh.suggest(x, apix, res_a=a.res, log=lambda *k: None, dev=dev)
            names = [q["group"] for q in r["groups"]]
            exp = group.upper()
            if exp == "C1":
                ok = r["suggestion"] is None and not r["helical"]["helical"]
            elif exp == "HELICAL":
                ok = r["suggestion"] is None and r["helical"]["helical"]
            else:
                ok = r["suggestion"] == exp
            row = dict(case=cid, group=group, trial=trial, suggestion=r["suggestion"], correct=bool(ok),
                       rank=names.index(exp) + 1 if exp in names else None,
                       margin=next((round(q["margin"], 3) for q in r["groups"] if q["group"] == exp), None),
                       largest_margin=round(max(q["margin"] for q in r["groups"]), 3),
                       helical=bool(r["helical"]["helical"]), screw_median=round(r["helical"]["screw_median"], 3),
                       unshifted_median=round(r["helical"]["unshifted_median"], 3),
                       top=[(q["group"], round(q["margin"], 3), q["holds"]) for q in r["groups"][:6]],
                       seconds=round(time.perf_counter() - t0, 2))
            rows.append(row)
            print(json.dumps(row), flush=True)
    n_ok = sum(r["correct"] for r in rows)
    print(f"{n_ok} / {len(rows)} correct")
    if a.record:
        rec = dict(script="scripts/symhint_eval.py", arguments=public_arguments(a), device=str(dev), rows=rows,
                   correct=n_ok, trials=len(rows))
        with open(a.record, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
