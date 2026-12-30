#!/usr/bin/env python
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calibration of the null model of the amyloid crossover search (amyloid2d.null_rows) on synthetic classes.

    python scripts/amyloid_null_calibration.py OUT.json [--seeds 3] [--device cpu]

Synthetic class averages of four kinds (a helix of an asymmetric cross-section projected at random azimuths: turning,
with a crossover of 360 or 777 A; the same with no twist: straight; the turning ones blurred along the axis; and
smooth noise in a band with no filament) at two noise levels. For each set the crossover search is run once; at its
best crossover the same classes with the turning taken out by each null (shuffle / shift / phase) are scored, and
the statistic is the best crossover's score scored again from other starts minus the null's, over two sd of both
(amyloid2d.beats_null) in units of two sd of both (z > 1 was the first rule; the job's is z > NULL_SD / 2 = 4). Prints per null and kind the detection rate
(turning kinds with the statistic above 1) and the false-positive rate (straight and noise kinds above 1).
"""
import argparse
import json
import math
import sys

import numpy as np
from scipy import ndimage as ndi

from celeris import amyloid2d as am

APIX, BOX = 8.0, 64
RISE = 4.75


def _section(n=BOX, apix=APIX):
    r = (np.arange(n) - n // 2) * apix
    y, x = np.meshgrid(r, r, indexing="ij")
    S = np.exp(-((y - 10) ** 2) / (2 * 7 ** 2)) * (np.abs(x) < 50)
    S += np.exp(-((x - 45) ** 2) / (2 * 7 ** 2)) * ((y > 10) & (y < 45))
    S += 1.5 * np.exp(-((x + 30) ** 2 + (y + 20) ** 2) / (2 * 8 ** 2))
    return S.astype(np.float32)


def classes_of(kind, twist, K, noise, seed, dev):
    from celeris.volproj import project_map
    rng = np.random.default_rng(seed)
    if kind == "noise":                                  # a band of smooth noise along the axis, no filament
        out = []
        for _ in range(K):
            g = ndi.gaussian_filter(rng.normal(size=(BOX, BOX)), (2.0, 3.0))
            y = (np.arange(BOX) - BOX // 2)[:, None]
            out.append(g * np.exp(-y ** 2 / (2 * 6.0 ** 2)))
        return np.asarray(out, np.float32)
    V = am.helix_map(_section(), APIX, twist, RISE, BOX, APIX, dev=dev)
    eul = np.stack([rng.uniform(0, 360, K), np.full(K, 90.0), rng.uniform(-2, 2, K) + 180.0 * rng.integers(0, 2, K)], 1)
    ims = project_map(V, eul, APIX, dev=dev)
    if kind == "blurred":                                # the turning averaged out along the axis
        ims = ndi.gaussian_filter(ims, (0, 0, 120.0 / APIX))
    return ims + rng.normal(0, noise * float(ims.std()), ims.shape).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--noise", default="0.3,1.0", help="noise levels (x the images' sd), comma-separated")
    a = ap.parse_args()
    dev = am._dev(a.device)
    am.NULL_KINDS = am.NULLS
    sets = []
    for noise in [float(x) for x in a.noise.split(",")]:
        for seed in range(a.seeds):
            sets += [("turning", -2.4, noise, seed), ("turning", -1.1, noise, seed), ("straight", -0.0001, noise, seed),
                     ("blurred", -2.4, noise, seed), ("noise", 0.0, noise, seed)]
    res = []
    for kind, tw, noise, seed in sets:
        ims = classes_of(kind, tw, 10, noise, 100 * seed + 5, dev)
        turned, _ = am.straighten(ims, np.ones(len(ims)))
        s = am.AmyloidSettings(diameter_a=140.0, seeds=2, n_iter=10, res_a=16.0, res_start_a=24.0, shift_a=16.0,
                               crossover_min_a=250.0, crossover_max_a=900.0, crossover_step_a=100.0, search_seeds=2)
        row = dict(kind=kind, twist=tw, noise=noise, seed=seed)
        try:
            r = am.initial_model(turned, np.ones(len(ims)), APIX, s, dev=dev, log=None)
            row.update(crossover_a=r["crossover_a"], best=float(max(q["score"] for q in r["search"])),
                       again=r["null"]["best_again"], search_sd=float(r["search_sd"]))
            for kn in am.NULLS:
                top, margin, nul = am.beats_null(r, kn)
                row[kn] = dict(null=nul, margin=margin, z=(top - nul) / (margin * 2.0 / am.NULL_SD) if margin > 0 else float("inf"))
        except Exception as e:                           # noqa: BLE001
            row["error"] = repr(e)[:200]
        res.append(row)
        print(json.dumps(row), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    turning = ("turning",)
    for kn in am.NULLS:
        det = [r[kn]["z"] > am.NULL_SD / 2 for r in res if r["kind"] in turning and kn in r]
        fp = [r[kn]["z"] > am.NULL_SD / 2 for r in res if r["kind"] in ("straight", "noise") and kn in r]
        bl = [r[kn]["z"] > am.NULL_SD / 2 for r in res if r["kind"] == "blurred" and kn in r]
        print(f"{kn}: detection {sum(det)}/{len(det)}, false positive {sum(fp)}/{len(fp)}, blurred flagged {sum(bl)}/{len(bl)}")


if __name__ == "__main__":
    main()
