# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Junk network against hand-drawn masks: average precision per map pixel, and automatic blob picks removed on marked
junk and on clean ice by the region limit alone (Celeris 0.4.2) and with junkpicks' rule.

    python training/regions/junk_eval.py trainingdataMySegmentation [--weights junknet.pt] [--choose]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), HERE]
from celeris import junknet as jn  # noqa: E402
from celeris import junkpicks as jp  # noqa: E402
from celeris import picking as pk  # noqa: E402
from celeris import regions as rg  # noqa: E402
from junk_masks import CHOOSE, TEST, field  # noqa: E402

DIAMETER_A = {"10203": 380, "10090": 180, "10205": 220, "10168": 170, "10028": 280}        # others 150


def average_precision(p, y):
    y = y[np.argsort(-p, kind="stable")]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / max(y.sum(), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--choose", action="store_true", help="the sets that chose the settings, not the test sets")
    a = ap.parse_args()
    if a.weights:
        jn.WEIGHTS = a.weights
    rows = []
    for name in CHOOSE if a.choose else TEST:
        d = DIAMETER_A.get(name, 150)
        prob, true, n, gone = [], [], np.zeros(2), np.zeros((2, 2))
        for f in sorted(glob.glob(f"{a.src}/{name}/mics/*.npy")):
            g = torch.as_tensor(np.load(f, allow_pickle=False).astype(np.float32), device="cuda")
            m = np.load(f.replace("/mics/", "/masks_proc/"), allow_pickle=False) > 0.5
            apix, g = field(name, m.shape) / max(m.shape), g - g.mean()
            jm = jn.junk_prob(g, apix)
            s = torch.nn.functional.interpolate(torch.as_tensor(m).float()[None, None], size=jm.prob.shape, mode="area")[0, 0].numpy()
            sure = (s < 0.05) | (s > 0.95)
            prob.append(jm.prob.cpu().numpy()[sure])
            true.append(s[sure] > 0.5)
            c = pk.blob_auto_candidates(g, apix, d, None, None, True)
            k = pk.select(c)
            xy = c.xy_a[k]
            if not len(xy):
                continue
            dist = distance_transform_edt(~m) * apix if m.any() else np.full(m.shape, 1e9)
            at = dist[np.clip((xy[:, 1] / apix).astype(int), 0, m.shape[0] - 1),
                      np.clip((xy[:, 0] / apix).astype(int), 0, m.shape[1] - 1)]
            rm = rg.region_map(g, apix)
            cut = (rm.ice_margin(xy, 0.5 * d) < rg.MIN_ICE,
                   jp.region_column(rm, g, apix, xy, c.score[k], np.ones(len(xy), bool), d, jm=jm) < rg.MIN_ICE)
            for i, where in enumerate((at == 0, at > 0.5 * d)):
                n[i] += where.sum()
                for j in (0, 1):
                    gone[j, i] += (cut[j] & where).sum()
        r = [average_precision(np.concatenate(prob), np.concatenate(true)), *(100 * gone / np.maximum(n, 1)).ravel()]
        rows.append(r)
        print(f"{name:9s} AP {r[0]:.2f}   picks on junk {int(n[0]):4d}, on clean ice {int(n[1]):6d}   removed (junk / clean, %): "
              f"limit {r[1]:.1f} / {r[2]:.2f}, rule {r[3]:.1f} / {r[4]:.2f}", flush=True)
    r = np.mean(rows, 0)
    print(f"mean      AP {r[0]:.3f}   limit {r[1]:.1f} / {r[2]:.2f}, rule {r[3]:.1f} / {r[4]:.2f}")


if __name__ == "__main__":
    main()
