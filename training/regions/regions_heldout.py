# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The region map on data sets its network never saw: recall of the truth, share of candidates and of CryoPPP's excluded
particles removed, at several P(ice) limits.

    PICKBENCH=WORK python training/regions/regions_heldout.py SET ... [--weights NET.pt] [--figs 4] [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "picknet"))
import pb  # noqa: E402
from celeris import regions as rg  # noqa: E402

MINS = (0.05, 0.1, 0.2, 0.3, 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--figs", type=int, default=0)
    ap.add_argument("--max-mics", type=int, default=60)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="", help="torch device (default: cuda when available, else cpu)")
    a = ap.parse_args()
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    for name in a.sets:
        s = pb.BenchSet(name)
        stems = s.stems()[1::2]
        step = max(1, len(stems) // a.max_mics)
        stems = stems[::step]
        arm = None
        if os.path.exists(pb.arm_path(name, "blob")):
            arm = pb.load_arm(name, "blob")
        acc = {m: dict(t=[0, 0], c=[0, 0], e=[0, 0], area=[]) for m in MINS}
        for i, st in enumerate(stems):
            mic, apix, ctf, r = s.load(st, dev)
            rm = rg.region_map(mic, apix, keep_input=i < a.figs, weights=a.weights)
            margin = 0.5 * s.diameter
            ref = s.truth.get(st, np.zeros((0, 2)))
            tv = rm.ice_margin(ref, margin)
            cv = rm.ice_margin(arm[st]["xy_a"][arm[st]["keep"]], margin) if arm and st in arm else np.zeros(0)
            ev = rm.ice_margin(s.excluded.get(st, np.zeros((0, 2))), margin)
            h, w = rm.prob.shape[-2:]
            yy, xx = np.meshgrid((np.arange(h) + 0.5) * rm.apix_y, (np.arange(w) + 0.5) * rm.apix_x, indexing="ij")
            gv = rm.ice_margin(np.stack([xx.ravel(), yy.ravel()], 1), margin)
            for m in MINS:
                acc[m]["t"][0] += int((tv >= m).sum()); acc[m]["t"][1] += len(tv)
                acc[m]["c"][0] += int((cv < m).sum()); acc[m]["c"][1] += len(cv)
                acc[m]["e"][0] += int((ev < m).sum()); acc[m]["e"][1] += len(ev)
                acc[m]["area"].append(float((gv < m).mean()))
            if i < a.figs:
                from celeris.plots_preprocess import regions_figure
                os.makedirs(f"{pb.ROOT}/regions_eval/{name}{a.tag}", exist_ok=True)
                c = rm.compact()
                xy = arm[st]["xy_a"][arm[st]["keep"]] if arm and st in arm else np.zeros((0, 2))
                regions_figure(f"{pb.ROOT}/regions_eval/{name}{a.tag}/{i}.png", rm.binned.cpu().numpy(), rm.binned_apix, c["cls"],
                               dict(zip(rg.CLASSES, c["area"].tolist())), xy[cv >= rg.MIN_ICE], xy[cv < rg.MIN_ICE], s.diameter, st, ref,
                               tv < rg.MIN_ICE, c["p_ice"] / 255.0)
        print(name, f"({len(stems)} mics, {acc[MINS[0]]['t'][1]} truth)")
        for m in MINS:
            q = acc[m]
            print(f"  min P(ice) {m:.2f}: truth kept {q['t'][0] / max(q['t'][1], 1):.4f}, blob picks removed {q['c'][0] / max(q['c'][1], 1):.3f}, "
                  f"excluded removed {q['e'][0] / max(q['e'][1], 1):.3f} (n {q['e'][1]}), area removed {np.mean(q['area']):.3f}", flush=True)


if __name__ == "__main__":
    main()
