# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Candidates of the pretrained picker (or of a baseline) on stored grids, scored against the stored labels.

usage:
  python training/tomopick/tomopick_eval.py net STORE --net NET.pt --cases v01 v02 --out CAND [--gpu 0] [--flips]
         [--generic-diameter v02=300]
  python training/tomopick/tomopick_eval.py score STORE CAND --cases v01 [--json R] [--thresholds T.json] [--case-id case_02]
         [--save-thresholds T.json] [--classes ribosome,...] [--max-runs 24]   # the baselines' subset of runs

  python training/tomopick/tomopick_eval.py offset STORE CAND --cases t01      # the label frame's offset on training tomograms
  python training/tomopick/tomopick_eval.py mine STORE CAND --cases t01 t02 --classes a,b --thresholds T.json --out N.json

Candidates: CAND/<case>/<run>.npz, per channel `<name>_x` (n, 3) x y z Å in the portal's frame (stored voxel index x
the stored voxel size) and `<name>_s` scores; a channel "generic" scored as the class the case's labels hold (one).
Scoring (scripts/czii_bench.score: the challenge's F-beta 4 within 0.5 x the class radius, TP / FP / FN summed over the
case's runs; also one-to-one F1): per class the threshold with the best F-beta and the one with the best F1 over the
candidates' scores (the validation thresholds, --save-thresholds), or the given --thresholds (held-out use).
Records keep no paths and cases by ID.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))

OBJECT_D = {}                     # generic objects' diameters (Å) for scoring: score --objects
RADIUS = {"ribosome": 150.0, "apo-ferritin": 60.0, "beta-amylase": 65.0, "beta-galactosidase": 90.0,
          "thyroglobulin": 130.0, "virus-like-particle": 135.0, "groel": 70.0}


def _fit(t, dev):
    """t on the GPU when it and its max-pooled copy fit in 80 % of the free memory, else on the host."""
    import torch
    free = torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else float("inf")
    return t.to(dev) if t.numel() * 4 * 3 < 0.8 * free and t.numel() < 2 ** 31 - 1 else t.cpu()


def hold_gpu(index: int, label: str):
    """A slot of the machine's GPU ledger (celeris.gpulock) for this process on GPU `index`, so other Celeris users
    see it; None where the ledger is off. Kept for the process's life."""
    from celeris import gpulock
    return gpulock.process_hold(uuids=[gpulock.uuid_of_index(int(index))], label=label, limit=1)


def truth_of(store, case, generic: bool = False):
    """{run: {class: (n, 3) Å x y z}} of the stored labels of a case (generic: also its objects of no known class,
    as "generic:<object>")."""
    index = json.load(open(os.path.join(store, "index.json")))
    out = {}
    for run in index["cases"][case]["runs"]:
        meta = json.load(open(os.path.join(store, case, run + ".json")))
        ap = np.asarray(meta["apix"], float)
        out[run] = {k: (np.asarray(p["zyx"], float).reshape(-1, 3) * ap)[:, ::-1] for k, p in meta["picks"].items()
                    if generic or not k.startswith("generic:")}
    return out


def cmd_net(a):
    import torch
    from celeris import tomonet_multi as tm
    _hold = hold_gpu(a.gpu, "tomopick eval") if a.ledger else None
    dev = torch.device(f"cuda:{a.gpu}")
    torch.cuda.set_device(dev)
    net, info = tm.load(a.net, dev)
    gd = {k: [float(x) for x in v.split(",")] for k, v in (x.split("=") for x in a.generic_diameter)}
    for case in a.cases:
        index = json.load(open(os.path.join(a.store, "index.json")))
        os.makedirs(os.path.join(a.out, case), exist_ok=True)
        secs = []
        runs = index["cases"][case]["runs"]
        if a.max_runs and len(runs) > a.max_runs:          # (tomopick_baselines._subset's choice)
            runs = [runs[i] for i in sorted(np.random.default_rng(0).choice(len(runs), a.max_runs, replace=False))]
        for run in runs:
            meta = json.load(open(os.path.join(a.store, case, run + ".json")))
            ap = np.asarray(meta["apix"], float)
            proc = a.processing if a.processing in meta["processings"] else meta["processings"][0]
            v = np.load(os.path.join(a.store, case, f"{run}.{proc}.npy"))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            want = [ch for ch in net.channels if (ch != tm.GENERIC or case in gd)
                    and (not a.channels or ch in a.channels.split(","))]
            P = tm.heatmaps(net, v, flips=a.flips, dev=dev, channels=[net.channels.index(c) for c in want])
            res = {}
            for k, ch in enumerate(want):
                pk = _fit(P[k], dev)
                if ch == tm.GENERIC:                      # one candidate set per object diameter
                    for dg in gd[case]:
                        idx, s = tm.picks(pk, ch, dg, dev=dev)
                        key = ch if len(gd[case]) == 1 else f"{ch}@{dg:g}"
                        res[f"{key}_x"] = (idx * ap)[:, ::-1]
                        res[f"{key}_s"] = s
                else:
                    idx, s = tm.picks(pk, ch, dev=dev)
                    res[f"{ch}_x"] = (idx * ap)[:, ::-1]
                    res[f"{ch}_s"] = s
                del pk
            torch.cuda.synchronize()
            secs.append(time.perf_counter() - t0)
            np.savez(os.path.join(a.out, case, run + ".npz"), **res)
            del P
        print(f"{case}: {len(secs)} runs, {np.median(secs):.1f} s per tomogram (median)", flush=True)
        json.dump(dict(seconds_median=float(np.median(secs)), flips=a.flips), open(os.path.join(a.out, case, "timing.json"), "w"))


def load_cands(cand, case, runs, channel, offset=None):
    out = {}
    for run in runs:
        f = os.path.join(cand, case, run + ".npz")
        if not os.path.isfile(f):
            continue
        d = np.load(f)
        if f"{channel}_x" in d:
            X = d[f"{channel}_x"]
            out[run] = (X + offset if offset is not None and len(X) else X, d[f"{channel}_s"])
    return out


def cmd_mine(a):
    """Hard negatives: per run and class, the best-scoring candidates (at most --per-run, scoring at least the
    validation threshold of --thresholds) farther than half the class diameter from every labelled particle of any
    class, as stored-grid voxel indices: {case: {run: {class: [[z, y, x], ...]}}}."""
    from scipy.spatial import cKDTree
    thr = json.load(open(a.thresholds))
    thr = next(iter(thr.values()))
    out = {}
    for case in a.cases:
        truth = truth_of(a.store, case)
        for run in sorted(truth):
            meta = json.load(open(os.path.join(a.store, case, run + ".json")))
            ap = np.asarray(meta["apix"], float)
            alll = np.concatenate([t for t in truth[run].values() if len(t)] or [np.zeros((0, 3))])
            for cls in a.classes.split(","):
                c = load_cands(a.cand, case, [run], cls).get(run)
                if c is None:
                    continue
                X, s = c
                k = s >= float(thr[cls]["fbeta"])
                X, s = X[k], s[k]
                if len(alll) and len(X):
                    d, _ = cKDTree(alll).query(X)
                    far = d > RADIUS[cls]                    # (0.5 x diameter = the radius)
                    X, s = X[far], s[far]
                X = X[np.argsort(-s)[: a.per_run]]
                out.setdefault(case, {}).setdefault(run, {})[cls] = np.round(X[:, ::-1] / ap, 2).tolist()
    n = sum(len(v) for c in out.values() for r in c.values() for v in r.values())
    json.dump(out, open(a.out, "w"))
    print(f"{n} false picks kept")


def cmd_offset(a):
    """The label frame's offset from the picks (label - pick, x y z Å; median over the matched picks of every class,
    within 0.4 x the class diameter, of the 30 % best-scoring candidates) on a case's runs - measured on training
    tomograms, applied to a family's held-out picks (score --offset)."""
    from scipy.spatial import cKDTree
    truth = truth_of(a.store, a.cases[0])
    offs = []
    for cls in sorted({c for t in truth.values() for c in t}):
        for run, (X, s) in load_cands(a.cand, a.cases[0], sorted(truth), cls).items():
            t = truth[run].get(cls, np.zeros((0, 3)))
            if not len(t) or len(X) < 3:
                continue
            k = s > np.quantile(s, 0.7)
            dist, j = cKDTree(X[k]).query(t)
            m = dist < 0.8 * RADIUS[cls]
            offs.append(t[m] - X[k][j[m]])
    o = np.concatenate(offs)
    med = np.median(o, 0)
    print(json.dumps(dict(offset=[round(float(x), 2) for x in med], matched=int(len(o)))))


def sweep(truth, cands, cls, runs, fixed=None, beta=4.0, within=0.0):
    """Per class: the F-beta / F1 curves over thresholds; the best of each (or the scores at `fixed`). within: the
    match distance (Å; 0: half the class radius, the challenge's)."""
    from czii_bench import fbeta, found, one_to_one
    r = within or (RADIUS[cls] if cls in RADIUS else 0.5 * OBJECT_D.get(cls, 0.0)) * 0.5
    allsc = np.concatenate([s for _, s in cands.values()]) if cands else np.zeros(0)
    if fixed is not None:
        ths = np.array([fixed])
    else:
        ths = np.unique(np.quantile(allsc, np.linspace(0, 1, 120))) if len(allsc) else np.array([1.0])
    rows = []
    for t in ths:
        tp = fp = fn = m = npk = nref = 0
        for run in runs:
            ref = truth.get(run, {}).get(cls, np.zeros((0, 3)))
            X, s = cands.get(run, (np.zeros((0, 3)), np.zeros(0)))
            got = X[s >= t]
            k = found(ref, got, r)
            tp, fp, fn = tp + k, fp + len(got) - k, fn + len(ref) - k
            m, npk, nref = m + one_to_one(ref, got, r), npk + len(got), nref + len(ref)
        p1, r1 = (m / npk if npk else 0.0), (m / nref if nref else 0.0)
        rows.append(dict(threshold=float(t), fbeta=fbeta(tp, fp, fn, beta), precision=tp / max(tp + fp, 1),
                         recall=tp / max(tp + fn, 1), f1=2 * p1 * r1 / (p1 + r1) if p1 + r1 else 0.0,
                         precision_1to1=p1, recall_1to1=r1, picks=npk, references=nref))
    bf = max(rows, key=lambda x: x["fbeta"])
    b1 = max(rows, key=lambda x: x["f1"])
    return dict(best_fbeta=bf, best_f1=b1, curve=rows[:: max(1, len(rows) // 30)])


def cmd_score(a):
    from czii_bench import WEIGHTS
    from public_record import public_arguments
    fixed = json.load(open(a.thresholds)) if a.thresholds else {}
    offset = np.array([float(x) for x in a.offset.split(",")]) if a.offset else None
    out = dict(record="pretrained tomogram picker: candidates scored against stored labels", script="training/tomopick/tomopick_eval.py",
               arguments=public_arguments(a, case=a.case_id), cases={})
    save = {}
    for case in a.cases:
        objects = {k.strip(): v for k, v in (x.split("=") for x in a.objects)} if a.objects else {}
        for name, dg in objects.items():
            OBJECT_D[f"generic:{name}"] = float(dg)
        truth = truth_of(a.store, case, generic=bool(objects))
        if objects:
            truth = {r: {k: v for k, v in t.items() if not k.startswith("generic:") or k[8:] in objects}
                     for r, t in truth.items()}
        runs = sorted(r for r in truth if r not in set(a.skip_runs))
        if a.max_runs and len(runs) > a.max_runs:          # (tomopick_baselines._subset's choice)
            idx = json.load(open(os.path.join(a.store, "index.json")))["cases"][case]["runs"]
            pick = [idx[i] for i in sorted(np.random.default_rng(0).choice(len(idx), a.max_runs, replace=False))]
            runs = sorted(pick)
        classes = sorted({c for t in truth.values() for c in t}) if not a.classes else a.classes.split(",")
        res = {}
        for cls in classes:
            if cls.startswith("generic:"):                    # an object of no known class: the generic channel
                dg = objects[cls[8:]]
                chans = [f"generic@{float(dg):g}", "generic"]
            else:
                chans = [cls, "generic"]
            for ch in chans:
                cands = load_cands(a.cand, case, runs, ch, offset)
                if not cands or (ch == "generic" and len(classes) != 1 and not cls.startswith("generic:")):
                    continue
                key = cls if ch == cls else f"{cls} ({ch})"
                fx = fixed.get(case, {}).get(key, {}).get("fbeta") if fixed else None
                res[key] = sweep(truth, cands, cls, runs, fx, within=a.within_a)
                save.setdefault(case, {})[key] = dict(fbeta=res[key]["best_fbeta"]["threshold"],
                                                      f1=res[key]["best_f1"]["threshold"])
        w = {c: WEIGHTS.get(c, 1) for c in res if c in WEIGHTS}
        if w and sum(w.values()):
            res["_weighted_fbeta"] = float(sum(res[c]["best_fbeta"]["fbeta"] * x for c, x in w.items()) / sum(w.values()))
        out["cases"][case] = res
        print(f"== {case} ({len(runs)} runs)")
        for k, v in res.items():
            if k.startswith("_"):
                print(f"   weighted F-beta {v:.4f}")
                continue
            bf, b1 = v["best_fbeta"], v["best_f1"]
            print(f"   {k:32s} F4 {bf['fbeta']:.3f} (P {bf['precision']:.2f} R {bf['recall']:.2f} t {bf['threshold']:.3f})"
                  f"  F1 {b1['f1']:.3f} (P {b1['precision_1to1']:.2f} R {b1['recall_1to1']:.2f})")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    if a.save_thresholds:
        json.dump(save, open(a.save_thresholds, "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("net")
    n.add_argument("store")
    n.add_argument("--net", required=True)
    n.add_argument("--cases", nargs="+", required=True)
    n.add_argument("--out", required=True)
    n.add_argument("--gpu", type=int, default=0)
    n.add_argument("--flips", action="store_true")
    n.add_argument("--processing", default="denoised")
    n.add_argument("--generic-diameter", nargs="*", default=[])
    n.add_argument("--channels", default="", help="these channels only (comma-separated names)")
    n.add_argument("--max-runs", type=int, default=0)
    n.add_argument("--ledger", action="store_true", help="hold the GPU in the machine's ledger (gpulock)")
    s = sub.add_parser("score")
    s.add_argument("store")
    s.add_argument("cand")
    s.add_argument("--cases", nargs="+", required=True)
    s.add_argument("--classes", default="")
    s.add_argument("--json", default="")
    s.add_argument("--thresholds", default="")
    s.add_argument("--save-thresholds", default="")
    s.add_argument("--case-id", default=None)
    s.add_argument("--max-runs", type=int, default=0)
    s.add_argument("--offset", default="", help="x,y,z Å added to every candidate (the label frame: offset)")
    s.add_argument("--within-a", type=float, default=0.0, help="match distance (Å); 0: half the class radius")
    s.add_argument("--objects", nargs="*", default=[], help="generic objects scored: name=diameter (Å)")
    s.add_argument("--skip-runs", nargs="*", default=[], help="runs left out of the score (a training tomogram)")
    m = sub.add_parser("mine")
    m.add_argument("store")
    m.add_argument("cand")
    m.add_argument("--cases", nargs="+", required=True)
    m.add_argument("--classes", required=True)
    m.add_argument("--thresholds", required=True)
    m.add_argument("--per-run", type=int, default=30)
    m.add_argument("--out", required=True)
    o = sub.add_parser("offset")
    o.add_argument("store")
    o.add_argument("cand")
    o.add_argument("--cases", nargs=1, required=True)
    a = ap.parse_args(argv)
    {"net": cmd_net, "score": cmd_score, "offset": cmd_offset, "mine": cmd_mine}[a.cmd](a)


if __name__ == "__main__":
    main()
