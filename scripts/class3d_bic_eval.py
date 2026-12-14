# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class3D mixture_starts' delta_bic with the model's parameter count ((K - 1)(d + 1): means and weights, one shared
spread) against the count before ((K - 1)(2 d + 1): a spread per class), on synthetic variability coordinates, CPU.

Per case (d coordinates, R rows, measurement noise half of each coordinate's variance) and seed: the share of runs with
delta_bic > 0 under both counts (one fit: the two differ by (K - 1) d ln R), and the labels' accuracy.

    null        one round Gaussian cloud
    null_t      one cloud with heavy tails (Student t, 5 degrees of freedom)
    two s f     two populations, the smaller a share f, s intrinsic standard deviations apart along the first coordinate

    python scripts/class3d_bic_eval.py --out class3d_bic.json [--seeds 20]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def coords(kind, R, d, g, sep=0.0, share=0.5):
    lab = torch.zeros(R, dtype=torch.long)
    if kind == "null_t":
        z = torch.randn((R, d), generator=g) / torch.sqrt(torch.distributions.Chi2(5.0).sample((R, 1)) / 5.0)
        z = z * 0.7
    else:
        z = torch.randn((R, d), generator=g) * 0.7
    if kind == "two":
        lab = (torch.rand(R, generator=g) < share).long()
        z[:, 0] += lab * sep * 0.7
    z = z + torch.randn((R, d), generator=g) * 0.7          # measurement noise, variance 0.5 (as the intrinsic one)
    sd = z.std(0)
    return (z - z.mean(0)) / sd, torch.full((R, d), 0.49) / sd ** 2, lab


def main(argv=None):
    from celeris import class3d as c3
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    cases = [("null", 0, 0), ("null_t", 0, 0)] + [("two", s, f) for s in (2.0, 3.0, 4.0) for f in (0.1, 0.3)]
    out = {}
    for K in (2, 3):
        for d in (2, 4):
            for R in (2000, 20000):
                for kind, sep, share in cases:
                    if K == 3 and kind == "two" and sep != 3.0:
                        continue
                    new, old, acc, gain = [], [], [], []
                    for seed in range(a.seeds):
                        Z, nv, lab = coords(kind, R, d, torch.Generator().manual_seed(seed), sep, share)
                        l_, _, info = c3.mixture_starts(Z, nv, K, seed, log=lambda *x: None)
                        b_new = 2 * info["loglik_gain"] - (K - 1) * (d + 1) * math.log(R)
                        new.append(b_new > 0)
                        old.append(b_new - (K - 1) * d * math.log(R) > 0)
                        gain.append(info["loglik_gain"])
                        if kind == "two" and K == 2:
                            acc.append(max(float((l_.cpu() == lab).float().mean()), float((l_.cpu() != lab).float().mean())))
                    key = f"K{K}_d{d}_R{R}_{kind}" + (f"_sep{sep:g}_share{share:g}" if kind == "two" else "")
                    out[key] = dict(n=a.seeds, positive_new=int(sum(new)), positive_old=int(sum(old)),
                                    loglik_gain=[round(float(x), 1) for x in np.percentile(gain, [5, 50, 95])],
                                    penalty_new=round((K - 1) * (d + 1) * math.log(R) / 2, 1),
                                    penalty_old=round((K - 1) * (2 * d + 1) * math.log(R) / 2, 1),
                                    accuracy=round(float(np.mean(acc)), 3) if acc else None)
                    print(key, json.dumps(out[key]), flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
