# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes3D on subtomogram particles (tomo_modes.py) on simulated tilt series with a known answer.

A particle whose domain moves (motion: translated by u x 18 A, u uniform in [-1, 1]) or is present in part (occupancy:
(u + 1) / 2 of its density), or does neither (none: the control), placed at random orientations in a tomogram, projected
over -60..60 deg in 4 deg steps with each tilt's CTF and dose damage plus noise (tests/test_tomo_refine.simulate), cut by
TomoExtract into premultiplied tilt stacks and reconstructed at the true poses (TomoReconstructParticle). Modes3D then
runs on the tilt stacks with every tilt (tilt_images 0) and with only each particle's tilt image nearest 0 deg
(tilt_images 1: the particles as single 2D images, what a single-particle Modes3D of the lowest tilt sees), and n tilts.

Reported per arm: |r| of mode 1's coordinate with u (motion, occupancy; mode 2 with u^2 for motion: the second harmonic of
a translation), the half-set |cc| of every mode, sd / |mean|, the artefact check's verdicts, seconds.

    python scripts/tomo_modes_eval.py OUT [--kinds motion,occupancy,none] [--tilts 0,1,5] [--size 512] [--spacing 24]
                                          [--noise 1.0] [--seeds 1] [--modes 2] [--res 18]
    (needs the tests folder on the path: run from the checkout; CELERIS_DEVICE=cpu runs it on the CPU; on a GPU it
    takes a slot of the machine's GPU ledger first)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
sys.path.insert(0, os.path.join(HERE, ".."))


def arm(P, j4, truth, kind, tilt_images, n_modes, res):
    from celeris import jobs
    s = dict(n_modes=n_modes, filter_res_a=res, n_iter=12, diameter_a=150.0, tilt_images=tilt_images)
    t0 = time.time()
    v = jobs.new_job(P, "Modes3D", dict(particles=j4.id), s)
    sm = jobs.registry()["Modes3D"].run(P, v)
    t = P.table(v, "particles").read()
    u = np.array([truth[int(x)] for x in t["uid"]])
    out = dict(kind=kind, tilt_images=tilt_images, job=P.job(v.id).name, particles=sm["particles"],
               images_per_particle=sm["tomo"]["images_per_particle"],
               half_cc=[m["half_cc"] for m in sm["modes"]], sd_rel=[m["sd_rel_mean"] for m in sm["modes"]],
               z_sd=[m["z_sd"] for m in sm["modes"]], seconds=round(time.time() - t0, 1),
               artefact=[r_["short"] for r_ in (sm.get("artefact_check") or {}).get("rows", [])])
    if kind != "none":
        out["r_mode1_u"] = round(float(abs(np.corrcoef(t["mode_1"], u)[0, 1])), 3)
        out["best_r_u"] = round(max(float(abs(np.corrcoef(t[f"mode_{k}"], u)[0, 1])) for k in range(1, n_modes + 1)), 3)
        if kind == "motion" and n_modes > 1:
            out["r_mode2_u2"] = round(float(abs(np.corrcoef(t["mode_2"], u ** 2)[0, 1])), 3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--kinds", default="motion,occupancy,none")
    ap.add_argument("--tilts", default="0,1,5")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--spacing", type=int, default=24)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--modes", type=int, default=2)
    ap.add_argument("--res", type=float, default=18.0)
    a = ap.parse_args()
    from celeris import gpu
    if gpu.available() and gpu.is_gpu(gpu.default()):
        from celeris.cli import _hold_gpus
        _hold_gpus([0], 1, every=True)
    import test_tomo_modes as tm
    from pathlib import Path
    rows = []
    for seed in [int(x) for x in a.seeds.split(",")]:
        for kind in a.kinds.split(","):
            d = Path(a.out) / f"{kind}_s{seed}"
            d.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            P, j4, truth = tm.tomo_project(d, kind, seed=seed, noise=a.noise, size=a.size, spacing=a.spacing)
            print(f"[eval] {kind} seed {seed}: {len(truth)} particles simulated in {time.time() - t0:.0f} s", flush=True)
            for ti in [int(x) for x in a.tilts.split(",")]:
                r = dict(arm(P, j4, truth, kind, ti, a.modes, a.res), seed=seed, noise=a.noise)
                rows.append(r)
                print("[eval] " + json.dumps(r), flush=True)
                with open(os.path.join(a.out, "results.json"), "w") as f:
                    json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
