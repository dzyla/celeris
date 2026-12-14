# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Which blob shape recovers a set's particles, and which shape a vote rule chooses (picking.blob_auto_candidates,
picking.BLOB_SHAPES, pipeline.SHAPE_VOTES).

    python scripts/blob_shape_eval.py dump SETS_DIR OUT_DIR NAME [NAME ...] [--max-mics 40]
    python scripts/blob_shape_eval.py table OUT_DIR [--json FILE]

SETS_DIR: picking benchmark sets (scripts/picking/pb.py layout, reference coordinates in truth.csv). dump: per set, its
first max-mics micrographs with reference particles, each picked with every shape alone as a Pick job does (noise floor
picking.BLOB_NOISE_FLOOR, min_score picking.BLOB_MIN_SCORE, per-micrograph seed pipeline.noise_seed; kept = inside the
real area, region map >= 0.05, local std <= 2, |local mean| <= 3, above the noise floor and the micrograph's automatic
threshold); every candidate, its score and the pooled null scores are written to OUT_DIR/<name>.npz. table: per set and
shape the picks, recall of the reference within d/2 and d/4 (one-to-one, greedy by distance), the median distance of
the matched picks to their reference particle (centring), and the shape each vote rule (picking.SHAPE_RULES) chooses
from the first SHAPE_VOTES micrographs, with its loss of recall against the best shape.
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


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dump(a):
    import torch
    import pb
    from celeris import gpu, picking as pk, regions as rg
    from celeris.pipeline import noise_seed
    dev = torch.device(gpu.default()) if torch.cuda.is_available() else torch.device("cpu")
    pb.ROOT = os.path.dirname(os.path.abspath(a.sets_dir.rstrip("/")))
    os.makedirs(a.out, exist_ok=True)
    for name in a.names:
        path = os.path.join(a.out, name + ".npz")
        if os.path.exists(path):
            continue
        try:
            S = pb.BenchSet(name)
            opt, dark, d = S.optics(), bool(S.meta.get("dark", True)), S.diameter
            stems = [s for s in S.mics.stem.tolist() if s in S.truth][: a.max_mics]
            out = dict(d=np.float32(d), stems=np.array(stems), shapes=np.array(list(pk.BLOB_SHAPES)))
            t0 = time.time()
            for i, stem in enumerate(stems):
                img, apix, ctf, r = S.load(stem, dev)
                x0, x1, y0, y1 = (float(getattr(r, k)) * float(r.apix) for k in ("x0", "x1", "y0", "y1"))
                rm = rg.region_map(img, apix, dark=dark)
                out[f"truth_{i}"] = np.asarray(S.truth[stem], np.float32).reshape(-1, 2)
                for j, (sn, sh) in enumerate(pk.BLOB_SHAPES.items()):
                    c = pk.blob_auto_candidates(img, apix, d, ctf, opt, dark, 0.5, shapes={sn: sh},
                                                noise_floor=pk.BLOB_NOISE_FLOOR, min_score=pk.BLOB_MIN_SCORE,
                                                seed=noise_seed(stem))
                    xy = c.xy_a
                    ok = ((xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1)
                          & (rm.ice_margin(xy, 0.5 * d) >= 0.05) & (c.local_std <= 2.0) & (np.abs(c.local_mean) <= 3.0))
                    k = f"{i}_{j}"
                    out["xy_" + k], out["score_" + k] = xy.astype(np.float32), c.score.astype(np.float32)
                    out["ok_" + k], out["nok_" + k] = ok, np.asarray(c.noise_ok, bool)
                    out["null_" + k], out["raw_" + k] = c.null_score.astype(np.float32), c.raw.astype(np.float32)
                    out["nraw_" + k] = c.null_raw.astype(np.float32)
                    out["th_" + k] = np.float32(c.default_threshold)
                    out["copies_" + k] = np.int32(c.null_copies)
            np.savez_compressed(path + ".tmp.npz", **out)
            os.replace(path + ".tmp.npz", path)
            log(f"[{name}] {len(stems)} micrographs, d {d:g} A, {time.time() - t0:.0f} s")
        except Exception as e:                                    # a set whose files are gone: the others go on
            log(f"[{name}] failed: {type(e).__name__}: {e}")


def matches(xy, truth, r):
    """Distances of the one-to-one greedy matches within r."""
    from scipy.spatial import cKDTree
    if not len(xy) or not len(truth):
        return np.zeros(0)
    pairs = cKDTree(xy).sparse_distance_matrix(cKDTree(truth), r, output_type="ndarray")
    pairs = pairs[np.argsort(pairs["v"], kind="stable")]
    ua, ub, out = set(), set(), []
    for i, j, v in zip(pairs["i"], pairs["j"], pairs["v"]):
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            out.append(v)
    return np.array(out)


def load(path):
    z = np.load(path)
    d, shapes, n = float(z["d"]), [str(s) for s in z["shapes"]], len(z["stems"])
    mics = []
    for i in range(n):
        per = []
        for j in range(len(shapes)):
            k = f"{i}_{j}"
            per.append(dict(xy=z["xy_" + k].astype(np.float64), score=z["score_" + k], ok=z["ok_" + k],
                            nok=z["nok_" + k], null=z["null_" + k], raw=z["raw_" + k], nraw=z["nraw_" + k],
                            th=float(z["th_" + k]), copies=int(z["copies_" + k])))
        mics.append((z[f"truth_{i}"].astype(np.float64), per))
    return d, shapes, mics


def shape_scores(d, shapes, mics, sel=None):
    """Per shape over the micrographs sel (default all): picks, recall d/2, recall d/4, precision d/2, median matched
    distance (A)."""
    out = {}
    for j, sn in enumerate(shapes):
        picks = truth = 0
        dist = []
        for i, (t, per) in enumerate(mics):
            if sel is not None and i not in sel:
                continue
            c = per[j]
            keep = c["ok"] & c["nok"] & (c["score"] >= c["th"])
            dist.append(matches(c["xy"][keep], t, d / 2))
            picks, truth = picks + int(keep.sum()), truth + len(t)
        dist = np.concatenate(dist) if dist else np.zeros(0)
        out[sn] = dict(picks=picks, recall=len(dist) / max(truth, 1), recall_q=float((dist <= d / 4).sum()) / max(truth, 1),
                       precision=len(dist) / max(picks, 1), dist=float(np.median(dist)) if len(dist) else float("nan"),
                       truth=truth)
    return out


def table(a):
    from celeris import picking as pk
    from celeris.pipeline import SHAPE_VOTES
    rules = list(pk.SHAPE_RULES)
    rec, loss = {}, {r: [] for r in rules}
    for f in sorted(os.listdir(a.out)):
        if not f.endswith(".npz") or ".tmp" in f:
            continue
        name = f[:-4]
        d, shapes, mics = load(os.path.join(a.out, f))
        if len(mics) < SHAPE_VOTES + 4:
            continue
        rest = set(range(SHAPE_VOTES, len(mics)))                 # scored on the micrographs that did not vote
        sc = shape_scores(d, shapes, mics, rest)
        best = max(sc, key=lambda s: sc[s]["recall_q"])
        chosen = {}
        for r in rules:
            chosen[r] = pk.shape_voted([pk.shape_choice({sn: (per[j]["xy"], per[j]["score"], per[j]["null"],
                                                              per[j]["copies"]) for j, sn in enumerate(shapes)}, d, r)[1]
                                        for _, per in mics[:SHAPE_VOTES]], r)
            loss[r].append((name, sc[best]["recall_q"] - sc[chosen[r]]["recall_q"], max(v["recall"] for v in sc.values()) - sc[chosen[r]]["recall"],
                            sc[chosen[r]]["dist"] - min(v["dist"] for v in sc.values())))
        rec[name] = dict(diameter_a=d, micrographs=len(mics), shapes=sc, best=best, chosen=chosen)
        print(f"\n{name}  d {d:g} A, {len(mics)} micrographs (scored on {len(rest)}), reference {sc[best]['truth']}")
        for sn in shapes:
            v = sc[sn]
            print(f"  {sn:10s} picks {v['picks']:6d}  recall d/2 {v['recall']:.3f}  d/4 {v['recall_q']:.3f}  "
                  f"precision {v['precision']:.3f}  matched distance {v['dist']:5.1f} A"
                  + ("  <- best" if sn == best else "") + "".join(f"  [{r}]" for r in rules if chosen[r] == sn))
    print("\nrule: sets, mean loss of recall d/4 against the best shape, worst (set), sets losing > 0.02, "
          "mean loss of recall d/2, mean extra matched distance (A)")
    summ = {}
    for r in rules:
        L = loss[r]
        if not L:
            continue
        q = np.array([x[1] for x in L])
        w = int(np.argmax(q))
        summ[r] = dict(sets=len(L), mean_loss_q=float(q.mean()), worst=float(q.max()), worst_set=L[w][0],
                       over_002=int((q > 0.02).sum()), mean_loss_h=float(np.mean([x[2] for x in L])),
                       extra_dist=float(np.nanmean([x[3] for x in L])))
        print(f"  {r:14s} {len(L)}  {q.mean():.4f}  {q.max():.3f} ({L[w][0]})  {int((q > 0.02).sum())}  "
              f"{summ[r]['mean_loss_h']:.4f}  {summ[r]['extra_dist']:.2f}")
    if a.json:
        json.dump(dict(record="blob shape vote", date=time.strftime("%Y-%m-%d"), script="blob_shape_eval",
                       sets=rec, rules=summ), open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("sets_dir")
    p.add_argument("out")
    p.add_argument("names", nargs="+")
    p.add_argument("--max-mics", type=int, default=40)
    p = sub.add_parser("table")
    p.add_argument("out")
    p.add_argument("--json", default=None)
    a = ap.parse_args()
    dump(a) if a.cmd == "dump" else table(a)


if __name__ == "__main__":
    main()
