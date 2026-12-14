# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The CZII CryoET object-identification benchmark on CryoET Data Portal datasets: point annotations fetched by run,
scored with the challenge's metric.

usage:
  python scripts/czii_bench.py points DATASET OUT [--max-runs N]        # every point annotation of the runs that hold
                                                                       # ground truth -> OUT/points/, manifest.json
  python scripts/czii_bench.py score OUT [--json R] [--case case_01]   # each submitter (a portal deposition) against
                                                                       # the ground truth, the challenge metric
  python scripts/czii_bench.py score OUT --picks P.json ...            # also picks of ours: {run: {class: [[x,y,z] Å]}}
  python scripts/czii_bench.py score OUT --only-runs RUNS.json          # on these runs only (a JSON list of names)

Metric (Peck et al. 2026; TopCUP's metric.py, MIT): per class, a reference particle is found when a pick lies within
DISTANCE_FRACTION x its radius; TP = references found, FP = picks - TP, FN = references - TP, summed over runs;
F-beta (beta 4) per class, the score = the mean weighted by WEIGHTS (beta-amylase 0: not scored). Also reported: the
one-to-one F1 (each pick matches at most one reference, greedy by distance) per class.
Coordinates: portal points are voxels (x, y, z) of the annotation's voxel spacing; scored in Å.
Records keep no paths (scripts/public_record.public_arguments).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CLASSES = ("apo-ferritin", "beta-amylase", "beta-galactosidase", "ribosome", "thyroglobulin", "virus-like-particle")
RADIUS_A = {"apo-ferritin": 60.0, "beta-amylase": 65.0, "beta-galactosidase": 90.0, "ribosome": 150.0,
            "thyroglobulin": 130.0, "virus-like-particle": 135.0}
WEIGHTS = {"apo-ferritin": 1, "beta-amylase": 0, "beta-galactosidase": 2, "ribosome": 1, "thyroglobulin": 2,
           "virus-like-particle": 1}
DISTANCE_FRACTION = 0.5
BETA = 4.0
PORTAL_NAMES = {"ferritin complex": "apo-ferritin", "beta-amylase": "beta-amylase",
                "beta-galactosidase": "beta-galactosidase", "cytosolic ribosome": "ribosome",
                "thyroglobulin": "thyroglobulin", "virus-like capsid": "virus-like-particle"}


def class_of(object_name: str):
    return PORTAL_NAMES.get(str(object_name).strip().lower())


# ------------------------------------------------------------------------------------------------ the metric
def found(ref: np.ndarray, picks: np.ndarray, r: float) -> int:
    """References with a pick within r (the challenge's TP: a reference counts once however many picks are near)."""
    if len(ref) == 0 or len(picks) == 0:
        return 0
    from scipy.spatial import cKDTree
    d, _ = cKDTree(picks).query(ref, distance_upper_bound=r)
    return int(np.isfinite(d).sum())


def one_to_one(ref: np.ndarray, picks: np.ndarray, r: float) -> int:
    """Matched pairs within r, each reference and each pick used once (greedy by distance)."""
    if len(ref) == 0 or len(picks) == 0:
        return 0
    from scipy.spatial import cKDTree
    pairs = cKDTree(picks).sparse_distance_matrix(cKDTree(ref), r, output_type="ndarray")
    if len(pairs) == 0:
        return 0
    used_p, used_r, n = set(), set(), 0
    for i in np.argsort(pairs["v"], kind="stable"):
        p, q = int(pairs["i"][i]), int(pairs["j"][i])
        if p not in used_p and q not in used_r:
            used_p.add(p)
            used_r.add(q)
            n += 1
    return n


def fbeta(tp: int, fp: int, fn: int, beta: float = BETA) -> float:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r > 0 else 0.0


def score(truth: dict, picks: dict, runs=None, classes=CLASSES, weights=WEIGHTS, radius=RADIUS_A,
          fraction: float = DISTANCE_FRACTION, beta: float = BETA) -> dict:
    """truth, picks: {run: {class: (n, 3) Å}}. Returns the weighted score, per class F-beta / precision / recall / TP
    FP FN, and the one-to-one F1."""
    runs = sorted(truth) if runs is None else list(runs)
    per = {}
    for c in classes:
        tp = fp = fn = m = npk = nref = 0
        for run in runs:
            ref = np.asarray(truth.get(run, {}).get(c, []), float).reshape(-1, 3)
            got = np.asarray(picks.get(run, {}).get(c, []), float).reshape(-1, 3)
            t = found(ref, got, radius[c] * fraction)
            tp, fp, fn = tp + t, fp + len(got) - t, fn + len(ref) - t
            m, npk, nref = m + one_to_one(ref, got, radius[c] * fraction), npk + len(got), nref + len(ref)
        p1 = m / npk if npk else 0.0
        r1 = m / nref if nref else 0.0
        per[c] = dict(fbeta=fbeta(tp, fp, fn, beta), tp=tp, fp=fp, fn=fn,
                      precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / (tp + fn) if tp + fn else 0.0,
                      f1_one_to_one=2 * p1 * r1 / (p1 + r1) if p1 + r1 else 0.0, picks=npk, references=nref)
    w = np.array([weights[c] for c in classes], float)
    total = float((np.array([per[c]["fbeta"] for c in classes]) * w).sum() / w.sum())
    return dict(score=total, runs=len(runs), classes=per)


# ------------------------------------------------------------------------------------------------ the portal
ANN_Q = """query($r: Int) { annotations(where: {runId: {_eq: $r}}, limitOffset: {limit: 1000}) {
    id objectName groundTruthStatus methodType annotationSoftware deposition { id title }
    annotationShapes { edges { node { shapeType annotationFiles { edges { node { id format httpsPath
      tomogramVoxelSpacing { voxelSpacing } } } } } } } } }"""


def cmd_points(a):
    from concurrent.futures import ThreadPoolExecutor
    from celeris import czportal as cz
    os.makedirs(os.path.join(a.out, "points"), exist_ok=True)
    man = dict(dataset=a.dataset, runs={}, depositions={})
    runs = cz.runs(int(a.dataset))

    def one(run):
        anns = cz.query(ANN_Q, dict(r=int(run["id"]))).get("annotations") or []
        if not any(x["groundTruthStatus"] and class_of(x["objectName"]) for x in anns):
            return run["name"], None, {}
        items, deps = [], {}
        for x in anns:
            c = class_of(x["objectName"])
            if c is None:
                continue
            for sh in x["annotationShapes"]["edges"]:
                if sh["node"]["shapeType"] not in ("Point", "OrientedPoint"):
                    continue
                for f in sh["node"]["annotationFiles"]["edges"]:
                    f = f["node"]
                    if f["format"] != "ndjson":
                        continue
                    dest = os.path.join(a.out, "points", cz.safe_name(run["name"]), f"{f['id']}.ndjson")
                    if not os.path.isfile(dest):
                        cz.fetch(f["httpsPath"], dest)
                    dep = x["deposition"]
                    deps[str(dep["id"])] = dep["title"]
                    items.append(dict(file=os.path.relpath(dest, a.out), cls=c, gt=bool(x["groundTruthStatus"]),
                                      deposition=dep["id"], software=(x.get("annotationSoftware") or "").strip(),
                                      voxel=f["tomogramVoxelSpacing"]["voxelSpacing"]))
        print(run["name"], len(items), flush=True)
        return run["name"], items, deps
    if a.max_runs:
        runs = runs[: a.max_runs]
    with ThreadPoolExecutor(a.workers) as ex:
        for name, items, deps in ex.map(one, runs):
            if items is not None:
                man["runs"][name] = items
                man["depositions"].update(deps)
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(f"{len(man['runs'])} runs with ground truth, {len(man['depositions'])} depositions")


def load_points(out: str):
    """{deposition id ("truth" for ground truth): {run: {class: (n, 3) Å}}} and the deposition titles."""
    from celeris.czportal import read_points
    man = json.load(open(os.path.join(out, "manifest.json")))
    sets = {}
    for run, items in man["runs"].items():
        for it in items:
            key = "truth" if it["gt"] else str(it["deposition"]) + (f" {it['software']}" if it.get("software") else "")
            X, _ = read_points(os.path.join(out, it["file"]))
            d = sets.setdefault(key, {}).setdefault(run, {})
            d[it["cls"]] = np.concatenate([d.get(it["cls"], np.zeros((0, 3))), X * float(it["voxel"])])
    return sets, man


def label(title: str) -> str:
    """A deposition's public label: "1st place solution" etc., or the method named in the title."""
    t = title.split(" - ")
    return t[1].strip() if len(t) > 1 and "place" in t[1] else title[:60]


def cmd_score(a):
    from public_record import public_arguments
    sets, man = load_points(a.out)
    truth = sets.pop("truth")
    runs = sorted(truth)
    if a.only_runs:
        keep = set(json.load(open(a.only_runs)))
        runs = [r for r in runs if r in keep]
    res = {}
    for key, picks in sorted(sets.items()):
        if not set(picks) & set(runs):
            continue
        dep, _, sw = key.partition(" ")
        res[label(man["depositions"].get(dep, dep)) + (f" ({sw})" if sw else "")] = score(truth, picks, runs)
    for path in a.picks or []:
        p = json.load(open(path))
        res[os.path.splitext(os.path.basename(path))[0]] = score(truth, p, runs)
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["score"]):
        print(f"{v['score']:.4f}  {k:40s} " + " ".join(f"{c[:6]} {v['classes'][c]['fbeta']:.3f}" for c in CLASSES))
    if a.json:
        rec = dict(record="CZII benchmark: point annotations of the portal against its ground truth, challenge metric",
                   script="scripts/czii_bench.py", arguments=public_arguments(a, case=a.case),
                   metric=dict(beta=BETA, distance_fraction=DISTANCE_FRACTION, radius_a=RADIUS_A, weights=WEIGHTS),
                   runs=len(runs), truth_particles={c: int(sum(len(truth[r].get(c, [])) for r in runs)) for c in CLASSES},
                   results=res)
        json.dump(rec, open(a.json, "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("points")
    p.add_argument("dataset", type=int)
    p.add_argument("out")
    p.add_argument("--max-runs", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("--picks", nargs="*")
    s.add_argument("--json", default="")
    s.add_argument("--case", default=None)
    s.add_argument("--only-runs", default="")
    a = ap.parse_args(argv)
    (cmd_points if a.cmd == "points" else cmd_score)(a)


if __name__ == "__main__":
    main()
