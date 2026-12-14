# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION's copy of a case stack: every image divided by one constant per case, the background sd of the first 2,000
images (outside 0.45 x box), so the background has sd ~1 as RELION's normalised extraction gives (its --norm
correction needs it). The same data for every arm up to that constant. In place (run it on RELION's copy only);
records relion_scale.json.

usage: python hetero_relion_norm.py CASE_DIR [CASE_DIR ...]
"""
import json, os, sys
import mrcfile
import numpy as np
for case in sys.argv[1:]:
    f = os.path.join(case, "particles.mrcs")
    if os.path.exists(os.path.join(case, "relion_scale.json")):
        print(case, "done already"); continue
    m = mrcfile.mmap(f, mode="r+")
    d = m.data
    b = d.shape[-1]
    yy, xx = np.mgrid[:b, :b] - b // 2
    ring = np.hypot(yy, xx) > 0.45 * b
    x = np.asarray(d[:2000], np.float64)
    sd = float(x[:, ring].std(1).mean())
    for i in range(0, d.shape[0], 5000):
        d[i:i + 5000] = (np.asarray(d[i:i + 5000], np.float32) / sd).astype(np.float32)
    m.flush(); m.close()
    json.dump(dict(divided_by=sd), open(os.path.join(case, "relion_scale.json"), "w"))
    print(case, "divided by", sd)
