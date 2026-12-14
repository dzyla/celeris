# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The elastic deformation model and its motion-compensated map (celeris/elastic.py) against the consensus
reconstruction, on simulated particles with a known motion (scripts/manifold_eval.py's
scenes: "hinge" = a body and an arm of small blobs turning +-30 deg; "arm" = the hard scene's base with its arm
swinging +-50 deg).

Arms:
  consensus - every particle reconstructed at its pose (two half sets), as a refinement leaves it
  elastic   - elastic.solve (fields from registered bin reconstructions, amplitudes by image likelihood) and
              elastic.compensated_map (bins brought back to the canonical frame and averaged, per half set)
  slice     - (reference) only the particles within +-1/16 of the motion range of the canonical state, alone
Scores: motion R^2 (k-NN prediction of the true u from the latent points, held out), the moving domain in the
canonical map vs the truth at the canonical state (cc and FSC 0.5 in a mask on the arm, the truth's state chosen as
the best of 33 levels), per-group maps (the model's map at a group's mean latent point vs the truth at the group's
mean u: cc in the sphere, arm cc), the FSC to the truth in bands in the arm and in the rest of the particle (the
body), the half maps' FSC in the arm mask (corrected), time.

    python scripts/elastic_eval.py --scene hinge --n 20000 --snr 0.05 --box 128 --apix 2 --out result.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from celeris import abinitio as ab                  # noqa: E402
from celeris import elastic as el                   # noqa: E402
from celeris import gpu                             # noqa: E402
from celeris.maputil import resolution_from_fsc     # noqa: E402
import manifold_eval as me                          # noqa: E402


def arm_mask(scene, b, dev, apix):
    a = me.volume(scene.arm(0.0), b).to(dev)
    a = el.lowpass(a, apix, 12.0)
    m = (a > 0.08 * float(a.max())).float()
    return el.lowpass(m, apix, 10.0).clamp(0, 1)


def _cc(a, b, m=None):
    if m is not None:
        a, b = a * m, b * m
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


def region_scores(est, scene, b, apix, mask, us=np.linspace(-1, 1, 33)):
    """est (b^3) vs the truth at the state that fits it best in the mask: cc, FSC 0.5 / 0.143 resolution in the mask."""
    est = est.float()
    best = None
    for u in us:
        tr = me.truth_map(scene, 0, float(u), b).to(est.device)
        c = _cc(est, tr, mask)
        if best is None or c > best[0]:
            best = (c, float(u), tr)
    c, u, tr = best
    m2 = arm_mask_at(scene, b, est.device, apix, u)              # the arm where this map has it
    c2 = _cc(est, tr, m2)
    f = ab.fsc_maps((est * m2).cpu(), (tr * m2).cpu()).numpy()
    k = np.arange(len(f))
    res = b * apix / np.maximum(k, 1e-9)
    bands = {f"arm_fsc_{lo:g}_{hi:g}": round(float(np.nanmean(f[(res <= lo) & (res > hi)])), 4)
             for lo, hi in ((20, 10), (10, 6), (6, 4.5), (4.5, 2 * apix))}
    # the rest of the particle (the part that does not move): it must not lose what the consensus has
    whole = el.lowpass(tr, apix, 12.0)
    bm = el.lowpass(((whole > 0.08 * float(whole.max())).float() * (1 - m2).clamp(0, 1)), apix, 10.0).clamp(0, 1)
    fb = ab.fsc_maps((est * bm).cpu(), (tr * bm).cpu()).numpy()
    body = {f"body_fsc_{lo:g}_{hi:g}": round(float(np.nanmean(fb[(res <= lo) & (res > hi)])), 4)
            for lo, hi in ((20, 10), (10, 6), (6, 4.5))}
    return dict(arm_cc=round(c2, 4), arm_u=round(u, 3), arm_fsc05_a=round(float(resolution_from_fsc(f, b * apix, 0.5)), 2),
                arm_fsc0143_a=round(float(resolution_from_fsc(f, b * apix, 0.143)), 2), **bands, **body,
                whole_cc=round(_cc(est, tr), 4))


def half_fsc(h1, h2, mask, box_a):
    f = ab.corrected_masked_fsc(h1.float(), h2.float(), mask.float())
    return round(float(resolution_from_fsc(f, box_a)), 2)


def group_scores(maps_of, Z, truth, scene, b, apix, sph, arm_m):
    gs = [g_ for g_ in scene.groups(truth["state"], truth["u"]) if g_[1].sum() >= 20]
    out = []
    for name, m, s, uu in gs:
        e = maps_of(Z[m].mean(0)).float()
        tr = me.truth_map(scene, s, uu, b).to(e.device)
        am = arm_mask_at(scene, b, e.device, apix, uu)
        out.append(dict(group=name, cc=round(_cc(e * sph, tr * sph), 4), arm_cc=round(_cc(e, tr, am), 4)))
    return dict(groups=out, group_cc_mean=round(float(np.mean([g["cc"] for g in out])), 4),
                group_arm_cc_mean=round(float(np.mean([g["arm_cc"] for g in out])), 4),
                group_arm_cc_min=round(float(np.min([g["arm_cc"] for g in out])), 4))


def arm_mask_at(scene, b, dev, apix, u):
    a = el.lowpass(me.volume(scene.arm(u), b).to(dev), apix, 12.0)
    m = (a > 0.08 * float(a.max())).float()
    return el.lowpass(m, apix, 10.0).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="hinge", choices=["hinge", "arm"])
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--snr", type=float, default=0.05)
    ap.add_argument("--box", type=int, default=128)
    ap.add_argument("--apix", type=float, default=2.0)
    ap.add_argument("--filter", type=float, default=10.0)
    ap.add_argument("--modes", type=int, default=2)
    ap.add_argument("--bins", type=int, default=16)
    ap.add_argument("--final-bins", type=int, default=24)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ctrl", type=int, default=14)
    ap.add_argument("--strain", type=float, default=0.5)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--arms", default="consensus,elastic")
    ap.add_argument("--deg", type=float, default=None, help="hinge: the arm's swing (deg; 0: no motion - a null test)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = gpu.default()
    t0 = time.time()
    scene = me.SCENES[a.scene]()
    if a.deg is not None:
        scene.deg = a.deg
    clf, A, t, truth = me.simulate(a.n, a.snr, a.box, apix=a.apix, scene=scene)
    print(f"simulated {a.n} in {time.time() - t0:.1f}s", flush=True)
    n = a.n
    idx = torch.arange(n)
    half = np.arange(n) % 2
    b, apix, box_a = a.box, a.apix, a.box * a.apix
    sph = ab.sphere_mask(b, clf.p.diameter_a / 2 / apix, 3.0, dev)
    am = arm_mask(scene, b, dev, apix)
    out = dict(settings=vars(a))
    arms = [x for x in a.arms.split(",") if x]
    u = truth["u"]
    if "consensus" in arms:
        t1 = time.time()
        hb, _ = el.bin_halves(clf, idx, A, t, np.zeros(n, int), 1, half, b)
        h1, h2 = hb[0]
        o = dict(seconds=round(time.time() - t1, 1))
        o.update(region_scores(0.5 * (h1 + h2), scene, b, apix, am))
        o["arm_halves_res_a"] = half_fsc(h1, h2, am, box_a)
        o["sphere_halves_res_a"] = half_fsc(h1, h2, sph, box_a)
        out["consensus"] = o
        print("consensus", json.dumps(o), flush=True)
        del hb, h1, h2
    if "elastic" in arms:
        t1 = time.time()
        r = el.solve(clf, idx, A, t, n_modes=a.modes, filter_res_a=a.filter, n_bins=a.bins, rounds=a.rounds,
                     n_ctrl=a.ctrl, strain=a.strain, half=half, log=print)
        t_model = time.time() - t1
        Z = r["z"].numpy()
        o = dict(seconds_model=round(t_model, 1), motion_r2=round(me.knn_r2(Z, u), 4), history=r["history"])
        rb, rapix = r["b"], r["apix"]
        sph_b = ab.sphere_mask(rb, clf.p.diameter_a / 2 / rapix, 3.0, dev)
        o["band"] = group_scores(lambda z: el.map_at(r["T"], r["D"], z, rapix), Z, truth, scene, rb, rapix, sph_b, None)
        t2 = time.time()
        # the map's halves: each from a model of its own half (as the job does)
        hm = el.half_models(clf, idx, A, t, half, n_modes=a.modes, filter_res_a=a.filter, n_bins=a.bins,
                            rounds=a.rounds, n_ctrl=a.ctrl, strain=a.strain, log=print)
        o["seconds_half_models"] = round(time.time() - t2, 1)
        t2 = time.time()
        cm = el.compensated_map(clf, idx, A, t, hm, half, b, n_bins=a.final_bins, iters=a.iters, log=print)
        o["seconds_map"] = round(time.time() - t2, 1)
        comp = 0.5 * (cm["h1"] + cm["h2"])
        o.update(region_scores(comp, scene, b, apix, am))
        o["arm_halves_res_a"] = half_fsc(cm["h1"], cm["h2"], am, box_a)
        o["sphere_halves_res_a"] = half_fsc(cm["h1"], cm["h2"], sph, box_a)
        cons = 0.5 * (cm["consensus"][0] + cm["consensus"][1])
        o["plain"] = region_scores(cons, scene, b, apix, am)      # the job's own consensus halves
        o["full"] = group_scores(lambda z: el.map_at(comp, r["D"], z, apix), Z, truth, scene, b, apix, sph, None)
        o["seconds"] = round(time.time() - t1, 1)
        out["elastic"] = o
        print("elastic", json.dumps({k: v for k, v in o.items() if k != "history"}), flush=True)
        del r, cm, hm
    if "slice" in arms:
        # reference: only the particles within +-1/16 of the motion range of the canonical state, reconstructed alone
        sel = np.flatnonzero(np.abs(u) <= 1 / 16)
        hb, _ = el.bin_halves(clf, idx[sel], A[sel], t[sel], np.zeros(len(sel), int), 1, half[sel], b)
        h1, h2 = hb[0]
        o = dict(particles=int(len(sel)), **region_scores(0.5 * (h1 + h2), scene, b, apix, am),
                 arm_halves_res_a=half_fsc(h1, h2, am, box_a))
        out["slice"] = o
        print("slice", json.dumps(o), flush=True)
    if gpu.is_gpu(dev):
        out["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
