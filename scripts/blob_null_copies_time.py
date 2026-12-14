# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""GPU time of picking.blob_auto_candidates by the number of pooled noise copies (null_copies), on a picking benchmark
set's binned micrographs: every shape (a Pick job's first SHAPE_VOTES micrographs) and one shape (the rest).

    python scripts/blob_null_copies_time.py SETS_DIR NAME [NAME ...] [--copies 1 2 4 8] [--mics 10] [--repeat 3]

Prints the median milliseconds per micrograph per case (after one warm-up pass)."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "picking"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets_dir")
    ap.add_argument("names", nargs="+")
    ap.add_argument("--copies", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--mics", type=int, default=10)
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()
    import torch
    import pb
    from celeris import gpu, gpulock, picking as pk
    from pick_threshold_eval import public_name
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    hold = gpulock.process_hold(uuids=[vis], label="blob null copies timing") if vis.startswith("GPU-") else None  # noqa
    dev = torch.device(gpu.default())
    pb.ROOT = os.path.dirname(os.path.abspath(a.sets_dir.rstrip("/")))
    print("device", torch.cuda.get_device_name(dev))
    for name in a.names:
        S = pb.BenchSet(name)
        stems = [s for s in S.mics.stem.tolist() if s in S.truth][: a.mics]
        mics = [S.load(s, dev)[:3] for s in stems]
        opt, dark = S.optics(), bool(S.meta.get("dark", True))
        one = None
        for K in a.copies:
            for label, shapes in (("all shapes", None), ("one shape", "one")):
                ts = []
                for rep in range(a.repeat + 1):
                    for img, apix, ctf in mics:
                        torch.cuda.synchronize(dev)
                        t0 = time.perf_counter()
                        c = pk.blob_auto_candidates(img, apix, S.diameter, ctf, opt, dark, 0.5, null_copies=K,
                                                    shapes=None if shapes is None else one, noise_floor=pk.BLOB_NOISE_FLOOR,
                                                    min_score=pk.BLOB_MIN_SCORE)
                        torch.cuda.synchronize(dev)
                        if rep:
                            ts.append(time.perf_counter() - t0)
                        if one is None:
                            one = {c.shape: pk.BLOB_SHAPES[c.shape]}
                print(f"{public_name(name, [n for n in a.names if public_name(n, []) == 'ih?'])} "
                      f"{tuple(mics[0][0].shape)} K {K} {label}: {1000 * np.median(ts):.1f} ms", flush=True)


if __name__ == "__main__":
    main()
