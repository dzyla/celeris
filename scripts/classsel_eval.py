# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class selection against the deposited particles: how well do the proposals of a Class2D agree with the classes the
authors' particles fill?

    python scripts/classsel_eval.py dump PANEL_DIR OUT_DIR ID [ID ...] [--c2 JOB]     (CPU; copies the entry like pick_precision prep)
    python scripts/classsel_eval.py rules DUMP.json [DUMP.json ...]                    (tables from the dump; no data needed)

dump: per class of the panel's Class2D (default job 5, blob picks, K 50): particles, share, resolution, confidence,
the class images' features (contrast, edge, dot, compactness, centring, radial profile, neighbour overlap of the
class's picks, spread over micrographs) and the truth - the share of the class's particles matching a deposited
particle within d/2 (pick_precision's `class_rates`). A class is "good" when its rate reaches pick_precision's cut
(half the particle-weighted 90th percentile of the class rates). The deposited sets are the authors' final selections:
a low rate is evidence, not proof, of a class that is not a particle.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def image_features(images: np.ndarray, apix: float, diameter_a: float) -> dict:
    """Per class image: facts a person reads off an average, as arrays of length K."""
    K, b = images.shape[0], images.shape[-1]
    y, x = np.mgrid[:b, :b] - b // 2
    r = np.hypot(x, y) * apix
    inside = r < diameter_a / 2
    ring = (r >= diameter_a / 2) & (r < min(0.75 * diameter_a, b // 2 * apix))
    if not ring.any():
        ring = r >= diameter_a / 2
    out = {k: np.zeros(K) for k in ("compact", "centre_off", "core_ring", "ring_sd", "in_sd", "peak", "radial_slope",
                                    "outer_mean", "skew")}
    for k, im in enumerate(images):
        im = np.asarray(im, np.float64)
        bg = np.median(im[r > 0.8 * (b // 2 * apix)]) if (r > 0.8 * (b // 2 * apix)).any() else np.median(im)
        d = im - bg
        e = d * d
        tot = e.sum() + 1e-30
        out["compact"][k] = e[inside].sum() / tot                       # share of the image's power inside the particle
        w = np.abs(d) * inside
        s = w.sum() + 1e-30
        cy, cx = (w * y).sum() / s, (w * x).sum() / s
        out["centre_off"][k] = np.hypot(cx, cy) * apix / diameter_a      # centre of mass off the box centre, in diameters
        core = r < diameter_a / 4
        out["core_ring"][k] = np.sqrt(e[core].mean() / (e[ring].mean() + 1e-30))
        out["ring_sd"][k] = d[ring].std()
        out["in_sd"][k] = d[inside].std()
        out["peak"][k] = np.abs(d[inside]).max() / (d[ring].std() + 1e-12)
        # radial profile slope: mean |d| inside by shells -> slope from centre to particle edge (a particle fades out)
        sh = np.minimum((r / (diameter_a / 2) * 5).astype(int), 9)
        prof = np.array([np.abs(d)[sh == i].mean() if (sh == i).any() else 0.0 for i in range(10)])
        out["radial_slope"][k] = (prof[:2].mean() - prof[4:6].mean()) / (prof.max() + 1e-12)
        out["outer_mean"][k] = prof[7:].mean() / (prof[:5].mean() + 1e-12)
        v = d[inside]
        out["skew"][k] = float(np.mean(((v - v.mean()) / (v.std() + 1e-12)) ** 3))
    return out


def pick_features(mv, xy, cls, K, d, wh) -> dict:
    """Per class, from the positions of its particles: overlap with neighbour picks and spread over micrographs."""
    from scipy.spatial import cKDTree
    nn_close = np.zeros(K)
    nn_med = np.zeros(K)
    eff_mics = np.zeros(K)
    edge = np.zeros(K)
    nn = np.full(len(mv), np.nan)
    for m in np.unique(mv):
        s = np.flatnonzero(mv == m)
        if len(s) < 2:
            continue
        t = cKDTree(xy[s])
        dd, _ = t.query(xy[s], k=2)
        nn[s] = dd[:, 1]
    nmics = max(len(np.unique(mv)), 1)
    for k in range(K):
        s = np.flatnonzero(cls == k)
        if not len(s):
            continue
        v = nn[s][np.isfinite(nn[s])]
        nn_close[k] = float((v < 0.6 * d).mean()) if len(v) else 0.0
        nn_med[k] = float(np.median(v) / d) if len(v) else 0.0
        c = np.unique(mv[s], return_counts=True)[1] / len(s)
        eff_mics[k] = (1.0 / float((c ** 2).sum())) / nmics
        W = np.array([wh.get(int(m), (np.inf, np.inf)) for m in mv[s]])
        near = (xy[s, 0] < d / 2) | (xy[s, 1] < d / 2) | (xy[s, 0] > W[:, 0] - d / 2) | (xy[s, 1] > W[:, 1] - d / 2)
        edge[k] = float(near.mean())
    return dict(nn_close=nn_close, nn_med=nn_med, eff_mics=eff_mics, edge_share=edge)


def dump_entry(a, eid: str) -> dict:
    import pick_precision as pp
    from celeris import autoselect as au
    from celeris.maputil import read_mrc
    pp.prep_entry(a.panel_dir, a.out_dir, eid, a.projects)
    E = pp.Entry(a.panel_dir, a.out_dir, eid)
    c2 = int(a.c2)
    if a.route:                                   # a route of pick_precision's runs: its Class2D (the same copy)
        c2 = int(json.load(open(os.path.join(a.out_dir, f"pickprec_{eid}.json")))["routes"][a.route]["class2d_s0"])
    rows, cls, hit, on = pp.class_rates(E, c2)
    cut = pp.good_cut(rows)
    job = E.store.job(c2)
    imgs, apix = read_mrc(job.find("classes.mrcs"))
    summ = E.store.summary_of(job)
    tab = {int(r["cls"]): r for r in summ["table"]}
    K = len(rows)
    pops = np.array([float((tab.get(k + 1) or {}).get("particles") or 0) for k in range(K)])
    res = [(tab.get(k + 1) or {}).get("res_a") for k in range(K)]
    d = float(summ.get("mask_a") or E.d)
    sc = au.class_scores(imgs, apix, d, pops, res)
    p = E.particles(c2)
    mv, xy = p["movie_id"].to_numpy(), p[["x_a", "y_a"]].to_numpy(float)
    pf = pick_features(mv, xy, cls, K, E.d, E.wh)
    imf = image_features(imgs, apix, d)
    try:
        det = au.detector_classes(E.store, job)
    except Exception as e:                                      # noqa: BLE001
        print("detector check skipped", repr(e))
        det = {}
    try:
        auto = au.auto_classes(E.store, c2)["classes"]
    except Exception as e:                                      # noqa: BLE001
        print("auto_classes:", repr(e))
        auto = []
    out = dict(entry=eid, c2=c2, d=E.d, apix=apix, cut=cut, deposited=E.deposited, N=int(len(cls)), classes=[])
    for k in range(K):
        t = tab.get(k + 1) or {}
        row = dict(cls=k + 1, particles=int(pops[k]), rate=rows[k]["rate"], res_a=t.get("res_a"), conf=t.get("conf"),
                   signal=t.get("signal_nats"), score=(float(sc["score"][k]) if np.isfinite(sc["score"][k]) else None),
                   contrast=float(sc["contrast"][k]), edge_r2=float(sc["edge_r2"][k]), edge_h=float(sc["edge_height"][k]),
                   dot=float(sc["dot"][k]), auto_keep=bool(sc["keep"][k]), reason=sc["reason"][k], detector=(k + 1) in det,
                   auto_final=(k + 1) in auto)
        for kk, v in list(imf.items()) + list(pf.items()):
            row[kk] = float(v[k])
        out["classes"].append(row)
    return out


def rules_report(dumps):
    from classsel_rules import rule_table
    rule_table(dumps)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("panel_dir")
    d.add_argument("out_dir")
    d.add_argument("ids", nargs="+")
    d.add_argument("--c2", default="5")
    d.add_argument("--route", default="", help="a pick_precision route (blob, deeppick, ...): its Class2D, not job --c2")
    d.add_argument("--projects", default="projects_rerun1121", help="the panel run folder under PANEL_DIR")
    d.add_argument("--json")
    r = sub.add_parser("rules")
    r.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.cmd == "dump":
        for eid in a.ids:
            res = dump_entry(a, eid)
            fn = a.json or os.path.join(a.out_dir, f"classsel_{a.route + '_' if a.route else ''}{eid}.json")
            if a.json and len(a.ids) > 1:
                fn = a.json.replace(".json", f"_{eid}.json")
            with open(fn, "w") as f:
                json.dump(res, f, indent=1)
            print("wrote", fn, len(res["classes"]), "classes", flush=True)
    else:
        rules_report([json.load(open(f)) for f in a.files])


if __name__ == "__main__":
    main()
