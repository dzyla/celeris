# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""How much the automatic blob threshold depends on the noise draw, by the number of phase-randomised copies it pools
(picking.blob_auto_candidates null_copies, picking.BLOB_NULL_COPIES).

    python scripts/blob_null_copies_eval.py SETS_DIR NAME [NAME ...] --copies 1 2 4 8 --seeds 20 [--max-mics 60]
        [--json FILE]

SETS_DIR: the picking benchmark's sets (scripts/picking/pb.py layout, reference coordinates in truth.csv). Per set,
per number of copies K and per seed s (the copies drawn with gpu.randn seeds 1000 s + k, k < K; s = 0 is the shipped
draw), a Pick job's automatic blob run as scripts/pick_threshold_eval.py dumps it: the shape voted on the first
pipeline.SHAPE_VOTES micrographs (every shape), then every micrograph with that shape; noise floor
picking.BLOB_NOISE_FLOOR, min_score picking.BLOB_MIN_SCORE; kept = past the job's filters (inside, region map >= 0.05,
local std <= 2, |local mean| <= 3), the noise floor and the micrograph's automatic threshold. Recorded per run: the
voted shape (--rule: the vote of picking.SHAPE_RULES), the picks, precision / recall / F1 against the reference at d/2
(one-to-one, greedy by distance), recall within d/4 and the median distance of the matched picks, the
per-micrograph thresholds and the blob's GPU time. Set names in the record are public IDs or ih<k>
(pick_threshold_eval.public_name).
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
from pick_threshold_eval import _vote, match_count, public_name  # noqa: E402,F401
from blob_shape_eval import matches  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class _Seeded:
    """celeris.gpu with randn's seeds moved by an offset (the trial's draw); everything else as gpu."""

    def __init__(self, gpu, offset):
        self._gpu, self.offset = gpu, offset

    def randn(self, shape, seed, device=None, dtype=None):
        return self._gpu.randn(shape, self.offset + seed, device, dtype)

    def __getattr__(self, k):
        return getattr(self._gpu, k)


def summary(rec: dict) -> dict:
    """Per set and number of copies: picks (mean, sd / mean, half range / median), the threshold's spread per
    micrograph (sd over seeds, median over micrographs), shapes voted, precision / recall / F1 (mean, range), seconds
    per micrograph (vote micrographs excluded: every micrograph after the vote)."""
    out = {}
    for name, st in rec["sets"].items():
        for K, runs in st["runs"].items():
            if len(runs) < 2:
                continue
            n = np.array([r["picks"] for r in runs], float)
            th = np.array([r["thresholds"] for r in runs], float)
            f1 = np.array([r["f1"] for r in runs])
            shapes = {}
            for r in runs:
                shapes[r["shape"]] = shapes.get(r["shape"], 0) + 1
            out.setdefault(name, {})[K] = dict(
                seeds=len(runs), picks_mean=round(float(n.mean()), 1),
                picks_cv=round(float(n.std(ddof=1) / n.mean()), 4),
                picks_half_range=round(float((n.max() - n.min()) / 2 / np.median(n)), 4),
                threshold_sd_median=round(float(np.median(th.std(0, ddof=1))), 4),
                shapes=shapes,
                precision=round(float(np.mean([r["precision"] for r in runs])), 4),
                recall=round(float(np.mean([r["recall"] for r in runs])), 4),
                f1=round(float(f1.mean()), 4), f1_min=round(float(f1.min()), 4), f1_max=round(float(f1.max()), 4),
                seconds_per_micrograph=round(float(np.median([r["seconds_pick"] for r in runs])) / st["micrographs"], 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets_dir")
    ap.add_argument("names", nargs="+")
    ap.add_argument("--copies", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--max-mics", type=int, default=60)
    ap.add_argument("--private", nargs="*", default=None,
                    help="every non-public set name of the study in order (ih<k> numbering); default: names")
    ap.add_argument("--per-micrograph", action="store_true",
                    help="each micrograph its own draws (seed pipeline.noise_seed(stem) + 1000 s), not the same for all")
    ap.add_argument("--rule", default=None, help="picking.SHAPE_RULES name of the shape vote (default: picking.SHAPE_RULE)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--summarize", action="store_true", help="only (re)write the summary of --json")
    a = ap.parse_args()
    if a.summarize:
        rec = json.load(open(a.json))
        rec["summary"] = summary(rec)
        json.dump(rec, open(a.json, "w"), indent=1)
        for name, ks in rec["summary"].items():
            for K, v in ks.items():
                print(name, K, {k: v[k] for k in v})
        return

    import torch
    import pb
    from celeris import gpu, gpulock, picking as pk, regions as rg
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    hold = gpulock.process_hold(uuids=[vis], label="blob null copies eval") if vis.startswith("GPU-") else None  # noqa

    from celeris.pipeline import SHAPE_VOTES, noise_seed
    dev = torch.device(gpu.default()) if torch.cuda.is_available() else torch.device("cpu")
    pb.ROOT = os.path.dirname(os.path.abspath(a.sets_dir.rstrip("/")))
    private = [n for n in (a.private if a.private is not None else a.names) if public_name(n, []) == "ih?"]
    real_gpu = pk.gpu
    if a.rule:
        pk.SHAPE_RULE = a.rule
    out = dict(record="blob null copies", date=time.strftime("%Y-%m-%d"), script="blob_null_copies_eval",
               arguments=dict(public_arguments(a), names=[public_name(n, private) for n in a.names],
                              private=None), device=str(torch.cuda.get_device_name(dev)) if dev.type == "cuda" else "cpu",
               sets={})
    if a.json and os.path.exists(a.json):
        out = json.load(open(a.json))
    for name in a.names:
        pub = public_name(name, private)
        S = pb.BenchSet(name)
        opt = S.optics()
        dark = bool(S.meta.get("dark", True))
        d = S.diameter
        stems = [s for s in S.mics.stem.tolist() if s in S.truth][: a.max_mics]
        mics = []
        for stem in stems:                                     # loaded once: the region map does not depend on the draw
            img, apix, ctf, r = S.load(stem, dev)
            x0, x1, y0, y1 = (float(getattr(r, k)) * float(r.apix) for k in ("x0", "x1", "y0", "y1"))
            rm = rg.region_map(img, apix, dark=dark)
            mics.append((img, apix, ctf, (x0, x1, y0, y1), rm, np.asarray(S.truth[stem], np.float64).reshape(-1, 2),
                         noise_seed(stem) if a.per_micrograph else 0))
        n_truth = sum(len(m[5]) for m in mics)
        log(f"[{pub}] {len(mics)} micrographs, {n_truth} reference particles, d {d:g} A")
        res = out["sets"].setdefault(pub, dict(diameter_a=d, micrographs=len(mics), reference=n_truth, runs={}))

        def one(m, shapes, K):
            img, apix, ctf, (x0, x1, y0, y1), rm, _, seed = m
            c = pk.blob_auto_candidates(img, apix, d, ctf, opt, dark, 0.5, shapes=shapes,
                                        noise_floor=pk.BLOB_NOISE_FLOOR, min_score=pk.BLOB_MIN_SCORE, null_copies=K,
                                        seed=seed)
            xy = c.xy_a
            ok = ((xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1)
                  & (rm.ice_margin(xy, 0.5 * d) >= 0.05) & (c.local_std <= 2.0) & (np.abs(c.local_mean) <= 3.0))
            if c.noise_ok is not None:
                ok &= c.noise_ok
            return c, ok & (c.score >= c.default_threshold)

        for K in a.copies:
            runs = res["runs"].setdefault(str(K), [])
            done = {r["seed"] for r in runs}
            for s in range(a.seeds):
                if s in done:
                    continue
                pk.gpu = _Seeded(real_gpu, 1000 * s)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                first = [one(m, None, K)[0] for m in mics[:SHAPE_VOTES]]
                shape = _vote([c.shape_counts for c in first], SHAPE_VOTES)
                votes = [c.shape for c in first]
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_vote = time.perf_counter() - t0
                t0 = time.perf_counter()
                picks = tp = tq = 0
                ths, per, dist = [], [], []
                for m in mics:
                    c, keep = one(m, {shape: pk.BLOB_SHAPES[shape]}, K)
                    n = int(keep.sum())
                    dm = matches(c.xy_a[keep], m[5], d / 2)       # (as match_count: one-to-one, greedy by distance)
                    t = len(dm)
                    picks, tp, tq = picks + n, tp + t, tq + int((dm <= d / 4).sum())
                    dist.append(dm)
                    ths.append(round(float(c.default_threshold), 4))
                    per.append(n)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_pick = time.perf_counter() - t0
                p, rc = tp / max(picks, 1), tp / max(n_truth, 1)
                runs.append(dict(seed=s, shape=shape, votes=votes, picks=picks, matched=tp, precision=round(p, 4),
                                 recall=round(rc, 4), f1=round(2 * p * rc / max(p + rc, 1e-12), 4), thresholds=ths,
                                 recall_quarter=round(tq / max(n_truth, 1), 4),
                                 matched_distance_a=round(float(np.median(np.concatenate(dist))), 2) if tp else None,
                                 picks_per_micrograph=per, seconds_vote=round(t_vote, 2),
                                 seconds_pick=round(t_pick, 2)))
                log(f"[{pub}] K {K} seed {s}: shape {shape}, picks {picks}, P {p:.3f} R {rc:.3f} "
                    f"(d/4 {tq / max(n_truth, 1):.3f}, {runs[-1]['matched_distance_a']} A), "
                    f"vote {t_vote:.1f} s, pick {t_pick:.1f} s")
                if a.json:
                    tmp = a.json + ".tmp"
                    json.dump(out, open(tmp, "w"), indent=1)
                    os.replace(tmp, a.json)
            pk.gpu = real_gpu
            n = np.array([r["picks"] for r in runs], float)
            log(f"[{pub}] K {K}: picks {n.mean():.0f} sd {n.std(ddof=1) / n.mean():.1%} "
                f"range {(n.max() - n.min()) / 2 / np.median(n):.1%}")
    if a.json:
        out["summary"] = summary(out)
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
