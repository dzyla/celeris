# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""AP of picking.log_candidates for a grid of (smallest, largest) diameter fractions on tuning sets (all candidates, test
half; no region map or threshold): the choice of LOG_RANGE.

    python scripts/picking/log_tune.py SET[,SET] "1.0:1.25 0.8:1.2 ..." [--min-dist 0.5]
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
import pb  # noqa: E402
from celeris import gpu  # noqa: E402
from celeris import picking as pk  # noqa: E402

sets = sys.argv[1].split(",")
grid = [tuple(float(x) for x in g.split(":")) for g in sys.argv[2].split()]
md = float(os.environ.get("MINDIST", 0.5))
dev = gpu.default()
for name in sets:
    s = pb.BenchSet(name)
    op = s.optics()
    stems = s.stems()[1::2]
    mics = [s.load(st, dev) for st in stems]
    for lo, hi in grid:
        rows, tt = {}, 0.0
        for st, (mic, apix, ctf, r) in zip(stems, mics):
            t0 = time.perf_counter()
            c = pk.log_candidates(mic, apix, lo * s.diameter, hi * s.diameter, ctf, op, s.meta["dark"], min_dist_frac=md * s.diameter / (lo * s.diameter))
            tt += time.perf_counter() - t0
            ok = (c.xy_a[:, 0] / r.apix >= r.x0) & (c.xy_a[:, 0] / r.apix < r.x1) & (c.xy_a[:, 1] / r.apix >= r.y0) & (c.xy_a[:, 1] / r.apix < r.y1)
            rows[st] = dict(xy_a=c.xy_a[ok], score=c.score[ok], keep=np.zeros(ok.sum(), bool))
        q = pb.score_arm(rows, s.truth, stems, s.diameter)
        print(f"{name:14s} {lo:.2f}-{hi:.2f}  AP {q['ap']:.3f} r1 {q['r1']:.3f} r15 {q['r15']:.3f} r_all {q['r_all']:.3f}  {tt / len(stems) * 1e3:.0f} ms", flush=True)
