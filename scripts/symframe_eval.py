# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D symmetry_check (symalign.symmetry_centre / sym_frame / holds) on maps with a known answer: how often the
gate fires on a good map (false alarms) and whether the centring recovers off-centre starts.

    python scripts/symframe_eval.py --maps PROJECT:JOB[:CLASS]:SYM ... [--turns 3] [--shift-px 4] [--seed 0]
        [--case-ids ID ...] [--out ROWS.jsonl]

Each map is scored as it is (a map refined in its group is already in the frame) and after `turns` random rotations
with a random shift of up to shift-px voxels (a C1 start in an arbitrary frame, off centre, as a C1 class map is):
per trial the n-fold score about the axis found and its control, with and without the centring, the centre found
against the shift applied, and whether the gate holds. A good map whose gate does not hold is a false alarm.
Rows carry the case ID given (--case-ids, one per map), never the project path.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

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


def _scores(info):
    """The record's scores by meaning (symalign._raw: Cn / Dn n-fold and control, perpendicular 2-fold and median;
    D1's 2-fold and its 75 deg control), rounded to 4 digits; None for what the group has not."""
    from celeris.symalign import _raw
    r = _raw(info)
    return {k: (None if r.get(k) is None else round(float(r[k]), 4))
            for k in ("n_fold", "control", "two_fold", "two_fold_median", "two_fold_control")}


def main(argv=None):
    import celeris as cel
    from celeris import gpu, symalign
    from celeris.symalign import _fshift, _rotated, holds, move_to_centre, symmetry_centre, sym_frame
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", required=True)
    ap.add_argument("--case-ids", nargs="*", default=[])
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--shift-px", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    g = torch.Generator().manual_seed(a.seed)
    dev = gpu.default()
    rows = []
    for i, spec in enumerate(a.maps):
        parts = spec.split(":")
        root, job, sym = parts[0], int(parts[1]), parts[-1].upper()
        cls = int(parts[2]) if len(parts) == 4 else None
        case = a.case_ids[i] if i < len(a.case_ids) else f"map{i + 1}"
        try:
            v, apix = cel.open(root).job(job).map(cls=cls)
        except Exception as e:      # noqa: BLE001 - a job without its map (purged): left out, said so
            print(json.dumps(dict(case=case, job=job, skipped=str(e)[:160])), flush=True)
            continue
        v = torch.as_tensor(np.asarray(v, np.float32))
        trials = [("as is", None, None)]
        for k in range(a.turns):
            R = _random_rotation(g)
            d = (torch.rand(3, generator=g) * 2 - 1) * a.shift_px
            trials.append((f"turn {k + 1}", R, d))
        for name, R, d in trials:
            w = v.to(dev)
            if R is not None:
                w = _fshift(_rotated(w, R.to(dev)), d.to(dev))
            _, f0 = sym_frame(w, float(apix), sym, log=lambda *x: None)
            c, ci = symmetry_centre(w, float(apix), sym, log=lambda *x: None)
            wc = move_to_centre(w.cpu(), c, float(apix))[0] if ci.get("moved") else w
            _, f1 = sym_frame(wc, float(apix), sym, log=lambda *x: None)
            s0, s1 = _scores(f0), _scores(f1)
            row = dict(case=case, job=job, cls=cls, sym=sym, box=int(v.shape[0]), apix=round(float(apix), 4),
                       trial=name, shift_px=None if d is None else [round(x, 2) for x in d.tolist()],
                       centre_px=[round(x / float(apix), 2) for x in c.tolist()], moved=bool(ci.get("moved")),
                       n_fold_before=s0["n_fold"], control_before=s0["control"], holds_before=holds(f0),
                       n_fold=s1["n_fold"], control=s1["control"], two_fold=s1["two_fold"],
                       two_fold_median=s1["two_fold_median"], two_fold_control=s1["two_fold_control"],
                       holds=holds(f1))
            rows.append(row)
            print(json.dumps(row), flush=True)
            gpu.empty_cache() if hasattr(gpu, "empty_cache") else None
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    n = len(rows)
    fa = sum(1 for r in rows if not r["holds"])
    print(f"{n} trials, gate fired on {fa} (good maps: every firing is a false alarm)")


if __name__ == "__main__":
    main()
