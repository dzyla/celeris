# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picking sets (training/picknet/pb.py) as training folders for train_regions.py (mics/*.npy at its working pixel size, mics.csv, gt.csv).

    PICKBENCH=WORK python training/regions/regions_data.py OUT SET [SET ...]        then, per set: train_regions.py labels --data OUT/SET --diameter D --auto
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "picknet"))
import pb  # noqa: E402
from celeris import regions as rg  # noqa: E402


def main():
    out = sys.argv[1]
    for name in sys.argv[2:]:
        s = pb.BenchSet(name)
        d = f"{out}/{name}"
        os.makedirs(d + "/mics", exist_ok=True)
        rows, gt = [], []
        for st in s.stems():
            ref = s.truth.get(st)
            if ref is None or not len(ref):
                continue
            mic, apix, _, r = s.load(st, None)
            g, ay, ax = rg.bin_micrograph(mic, apix, rg.WORK_APIX)
            key = st.replace("/", "_")
            np.save(f"{d}/mics/{key}.npy", g.numpy().astype(np.float32))
            H = float(r.ny) * float(r.apix)
            rows.append(dict(stem=key, apix=float(r.apix), ny=int(r.ny), nx=int(r.nx), bapix_y=ay, bapix_x=ax, by=g.shape[0], bx=g.shape[1], n_gt=len(ref)))
            gt.append(pd.DataFrame(dict(stem=key, x_px=ref[:, 0] / float(r.apix), y_px=ref[:, 1] / float(r.apix), diam_px=s.diameter / float(r.apix))))
        pd.DataFrame(rows).to_csv(f"{d}/mics.csv", index=False)
        pd.concat(gt).to_csv(f"{d}/gt.csv", index=False)
        print(name, len(rows), "micrographs", s.diameter, flush=True)


if __name__ == "__main__":
    main()
