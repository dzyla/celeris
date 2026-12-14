# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Blob picking next to a dark or bright artefact (an ice crystal, an ethane drop, a carbon edge): picks against
reference particles with and without picking.artefact_mask, and how far one artefact added to a micrograph moves the
picks elsewhere.

    python scripts/pick_artefact_eval.py SETS_DIR NAME [NAME ...] [--max-mics 100] [--json FILE] [--private ...]

SETS_DIR: the picking benchmark's sets (scripts/picking/pb.py layout, reference coordinates in truth.csv). Per set, the
micrographs with reference particles (at most --max-mics), two routes as a Pick job runs them, each old and new:
  auto   picking.blob_auto_candidates: the shape voted on the first pipeline.SHAPE_VOTES micrographs, then every
         micrograph with it; per-micrograph noise seed (pipeline.noise_seed); noise floor / min_score as shipped.
         old = picking.ARTEFACT_Z 0 (no artefact mask), new = the shipped ARTEFACT_Z.
  disk   picking.blob_candidates (the plain normalised disk: negative stain, Pick jobs from before blob_shape), the
         threshold picking.auto_threshold (the highest mode of the smoothed histogram) of the scores past the filters:
         old = new (no artefact mask on this route); --disk-fracs F ...: arms f<F>, the threshold at the lowest local
         maximum of the same histogram reaching F x its highest (lowest_mode, a candidate rule evaluated only here).
Kept = inside the real area, region map >= 0.05, local std <= 2, |local mean| <= 3 (and the auto route's noise floor),
score >= the micrograph's threshold. Precision / recall / F1 at d/2 (one-to-one, greedy by distance), recall at d/4.
Injection (--inject, both routes, old and new): each micrograph again with a dark disk added (seeded position at least a
diameter inside the real area; radius --spot-a, depth --spot-z x the micrograph's robust standard deviation, soft edge
of 2 px); recorded: the micrograph's threshold with / without it and the share of kept picks farther than
2 diameters from the spot that differ (no pick of the other run within 5 A).
Set names in the record are public IDs or ih<k> (pick_threshold_eval.public_name). Differences from a Pick job,
the same for every arm: the voting micrographs are picked again with the voted shape (a job keeps each voter's own);
the disk route applies the filters before the histogram (a job after it); an injected micrograph keeps the clean one's
region map. The GPU through the machine's ledger (eval_gpu.held_gpu); --json resumes only a record of the same
arguments and mask constants.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "picking"))

from public_record import public_arguments  # noqa: E402
from pick_threshold_eval import public_name  # noqa: E402
from blob_shape_eval import matches  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def spot(img, apix, d, real, rng, radius_a, depth_z):
    """The micrograph with a dark soft disk added at a random place inside real (x0, x1, y0, y1 in A), and its centre."""
    import torch
    x0, x1, y0, y1 = real
    cx = rng.uniform(x0 + d, max(x0 + d + 1, x1 - d))
    cy = rng.uniform(y0 + d, max(y0 + d + 1, y1 - d))
    h, w = img.shape
    yy = torch.arange(h, device=img.device, dtype=torch.float32)[:, None] * apix
    xx = torch.arange(w, device=img.device, dtype=torch.float32)[None, :] * apix
    r = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    v = img.flatten()[:: max(1, img.numel() // 200000)]
    med = v.median()
    sd = (v - med).abs().median() * 1.4826
    return img - depth_z * sd * torch.sigmoid((radius_a - r) / (2 * apix)), np.array([cx, cy])


def lowest_mode(score, frac):
    """picking.auto_threshold's histogram, its lowest local maximum reaching frac x the highest (frac 1: the shipped
    rule)."""
    if len(score) < 20:
        return float(np.min(score)) if len(score) else 0.0
    h, e = np.histogram(score, bins=40)
    h = np.convolve(h, np.ones(3) / 3, mode="same")
    for i in range(len(h)):
        if h[i] >= frac * h.max() and (i == 0 or h[i] >= h[i - 1]) and (i == len(h) - 1 or h[i] >= h[i + 1]):
            return float(0.5 * (e[i] + e[i + 1]))
    return float(0.5 * (e[int(np.argmax(h))] + e[int(np.argmax(h)) + 1]))


def differ(a, b, tol=5.0):
    """Share of the points of a and b with no point of the other within tol (A)."""
    from scipy.spatial import cKDTree
    if not len(a) and not len(b):
        return 0.0
    if not len(a) or not len(b):
        return 1.0
    da = cKDTree(b).query(a, distance_upper_bound=tol)[0]
    db = cKDTree(a).query(b, distance_upper_bound=tol)[0]
    return float((~np.isfinite(da)).sum() + (~np.isfinite(db)).sum()) / (len(a) + len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets_dir")
    ap.add_argument("names", nargs="+")
    ap.add_argument("--max-mics", type=int, default=100)
    ap.add_argument("--routes", default="auto,disk")
    ap.add_argument("--inject", action="store_true")
    ap.add_argument("--disk-fracs", type=float, nargs="*", default=[],
                    help="disk arms f<frac>: the threshold at lowest_mode(scores, frac)")
    ap.add_argument("--spot-a", type=float, nargs="+", default=[30.0, 150.0])
    ap.add_argument("--spot-z", type=float, nargs="+", default=[15.0, 6.0])
    ap.add_argument("--private", nargs="*", default=None,
                    help="every non-public set name of the study in order (ih<k> numbering); default: names")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    import torch
    import pb
    from celeris import gpu, picking as pk, regions as rg
    from celeris.pipeline import SHAPE_VOTES, noise_seed
    from eval_gpu import held_gpu
    with held_gpu("pick artefact eval") as gdev:          # (a GPU through the machine's ledger, or the CPU)
        run(a, torch.device(gdev), torch, pb, gpu, pk, rg, SHAPE_VOTES, noise_seed)


def run(a, dev, torch, pb, gpu, pk, rg, SHAPE_VOTES, noise_seed):
    pb.ROOT = os.path.dirname(os.path.abspath(a.sets_dir.rstrip("/")))
    private = [n for n in (a.private if a.private is not None else a.names) if public_name(n, []) == "ih?"]
    ART = pk.ARTEFACT_Z
    out = dict(record="pick artefact", date=time.strftime("%Y-%m-%d"), script="pick_artefact_eval",
               arguments=dict(public_arguments(a), names=[public_name(n, private) for n in a.names], private=None),
               device=gpu.name(dev.index or 0) if gpu.is_gpu(str(dev)) else "cpu",
               artefact_z=ART, artefact_rms=pk.ARTEFACT_RMS, artefact_grow_z=pk.ARTEFACT_GROW_Z, sets={})
    if a.json and os.path.exists(a.json):                 # resumed: only a record of the same arguments and constants
        prev = json.load(open(a.json))
        same = ("arguments", "artefact_z", "artefact_rms", "artefact_grow_z")
        if any(prev.get(k) != out[k] for k in same):
            sys.exit(f"{a.json} was written with other arguments or mask constants: give another --json")
        out = prev
    routes = a.routes.split(",")
    for name in a.names:
        pub = public_name(name, private)
        if pub in out["sets"] and out["sets"][pub].get("done"):
            continue
        S = pb.BenchSet(name)
        opt, dark, d = S.optics(), bool(S.meta.get("dark", True)), S.diameter
        stems = [s for s in S.mics.stem.tolist() if s in S.truth][: a.max_mics]
        mics = []
        for stem in stems:
            img, apix, ctf, r = S.load(stem, dev)
            real = tuple(float(getattr(r, k)) * float(r.apix) for k in ("x0", "x1", "y0", "y1"))
            mics.append(dict(stem=stem, img=img, apix=apix, ctf=ctf, real=real, rm=rg.region_map(img, apix, dark=dark),
                             truth=np.asarray(S.truth[stem], np.float64).reshape(-1, 2), seed=noise_seed(stem)))
        n_truth = sum(len(m["truth"]) for m in mics)
        log(f"[{pub}] {len(mics)} micrographs, {n_truth} reference particles, d {d:g} A")
        res = out["sets"][pub] = dict(diameter_a=d, micrographs=len(mics), reference=n_truth, routes={})

        def filt(m, c):
            x0, x1, y0, y1 = m["real"]
            xy = c.xy_a
            return ((xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1)
                    & (m["rm"].ice_margin(xy, 0.5 * d) >= 0.05) & (c.local_std <= 2.0) & (np.abs(c.local_mean) <= 3.0))

        def pick(route, arm, m, img=None, shape=None):
            """(kept xy, threshold, candidates) of one micrograph."""
            img = m["img"] if img is None else img
            if route == "auto":
                pk.ARTEFACT_Z = 0.0 if arm == "old" else ART
                c = pk.blob_auto_candidates(img, m["apix"], d, m["ctf"], opt, dark, 0.5,
                                            shapes=None if shape is None else {shape: pk.BLOB_SHAPES[shape]},
                                            noise_floor=pk.BLOB_NOISE_FLOOR, min_score=pk.BLOB_MIN_SCORE, seed=m["seed"])
                pk.ARTEFACT_Z = ART
                ok = filt(m, c) & c.noise_ok
                th = float(c.default_threshold)
            else:
                c = pk.blob_candidates(img, m["apix"], d, m["ctf"], opt, dark, 0.5)
                ok = filt(m, c)
                sc = c.score[ok]
                th = (lowest_mode(sc, float(arm[1:])) if arm.startswith("f") else pk.auto_threshold(sc)) if ok.any() \
                    else np.inf
            return c.xy_a[ok & (c.score >= th)], th, c

        for route in routes:
            arms = ("old", "new") if route == "auto" else ("old",) + tuple(f"f{x:g}" for x in a.disk_fracs)
            for arm in arms:
                t0 = time.perf_counter()
                shape = None
                if route == "auto":
                    first = [pick(route, arm, m)[2] for m in mics[:SHAPE_VOTES]]
                    shape = pk.shape_voted([c.shape_counts for c in first])
                per, ths, picks, tp, tq, inj = [], [], 0, 0, 0, []
                rng = np.random.default_rng(7)
                for m in mics:
                    xy, th, _ = pick(route, arm, m, shape=shape)
                    dm = matches(xy, m["truth"], d / 2)
                    picks, tp, tq = picks + len(xy), tp + len(dm), tq + int((dm <= d / 4).sum())
                    per.append([len(xy), len(dm), len(m["truth"])])
                    ths.append(round(float(th), 4))
                    if a.inject:
                        for ra, za in zip(a.spot_a, a.spot_z):
                            im2, cxy = spot(m["img"], m["apix"], d, m["real"], rng, ra, za)
                            xy2, th2, _ = pick(route, arm, m, img=im2, shape=shape)
                            far = lambda p: p[np.hypot(*(p - cxy).T) > 2 * d + ra] if len(p) else p  # noqa: E731
                            inj.append(dict(radius_a=ra, depth_z=za, th=round(float(th), 4), th_spot=round(float(th2), 4),
                                            far_differ=round(differ(far(xy), far(xy2)), 4),
                                            far_kept=[int(len(far(xy))), int(len(far(xy2)))]))
                p, rc = tp / max(picks, 1), tp / max(n_truth, 1)
                row = dict(shape=shape, picks=picks, matched=tp, precision=round(p, 4), recall=round(rc, 4),
                           f1=round(2 * p * rc / max(p + rc, 1e-12), 4), recall_quarter=round(tq / max(n_truth, 1), 4),
                           thresholds=ths, per_micrograph=per, seconds=round(time.perf_counter() - t0, 1))
                if inj:
                    row["inject"] = inj
                    for ra in a.spot_a:
                        q = [x for x in inj if x["radius_a"] == ra]
                        row[f"inject_{ra:g}A"] = dict(
                            far_differ_mean=round(float(np.mean([x["far_differ"] for x in q])), 4),
                            th_shift_median=round(float(np.median([x["th_spot"] - x["th"] for x in q])), 4),
                            far_kept_ratio=round(sum(x["far_kept"][1] for x in q) / max(1, sum(x["far_kept"][0] for x in q)), 4))
                res["routes"].setdefault(route, {})[arm] = row
                log(f"[{pub}] {route} {arm}: shape {shape}, picks {picks}, P {p:.3f} R {rc:.3f} F1 {row['f1']:.3f} "
                    f"(d/4 {row['recall_quarter']:.3f})"
                    + "".join(f"; spot {ra:g} A: differ {row[f'inject_{ra:g}A']['far_differ_mean']:.3f}, "
                              f"th shift {row[f'inject_{ra:g}A']['th_shift_median']:+.3f}, kept far x"
                              f"{row[f'inject_{ra:g}A']['far_kept_ratio']:.3f}" for ra in (a.spot_a if inj else [])))
                if a.json:
                    tmp = a.json + ".tmp"
                    json.dump(out, open(tmp, "w"), indent=1)
                    os.replace(tmp, a.json)
        res["done"] = True
        if a.json:
            json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
