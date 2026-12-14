# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""FitModel (6SAE, one copy, global search, hand checked) into each given map job; prints MAP:FIT pairs for tmv_eval.py.

    python tmv_fits.py ROOT MODEL JOB [JOB ...] [--gpus 0] [--morph off]"""
import argparse
import celeris as cel

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("model"); ap.add_argument("jobs", nargs="+", type=int)
ap.add_argument("--gpus", default="auto"); ap.add_argument("--morph", default="off")
a = ap.parse_args()
prj = cel.open(a.root)
pairs = []
for j in a.jobs:
    r = prj.fit_model(map=j, model=a.model, copies="1", morph=a.morph, gpus=a.gpus, label=f"fit{j}_{a.morph}", log=False)
    s = r.summary
    print(j, r.name, {k: s.get(k) for k in ("cc", "cc_other_hand", "map_model_masked_0.5_a", "q_mean")}, flush=True)
    pairs.append(f"{j}:{r.id}")
print("PAIRS", " ".join(pairs))
