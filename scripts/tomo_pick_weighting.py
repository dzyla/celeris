# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picking on tomograms of different weightings: the same tilt images under the deposited alignment of a TomoAlign bench
case (scripts/tomo_align_bench.py layout), reconstructed with each weighting (TomoReconstruct), picked by each picker
(TomoPick), scored against the case's annotated particles (points_ref_frame.npy: the annotations in the deposited
alignment's frame, written by the bench's score).

Scores per tomogram x picker: the picks the job keeps (its automatic threshold) and the best F1 over its candidates'
scores - one-to-one matches within --match (default half the diameter), greedy by score; annotations counted only
inside the reconstructed slab (--margin from its faces).

usage: python scripts/tomo_pick_weighting.py --dir CASE [--project P] --reference MAP [--diameter 280]
       [--weightings ramp,sirt30] [--pickers blob,template,template_hand,pretrained] --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def match_f1(X: np.ndarray, score: np.ndarray, T: np.ndarray, radius: float) -> dict:
    """One-to-one matches of picks X (n, 3) to annotations T (m, 3) within radius, greedy in decreasing score; at the
    given picks and at every score threshold (best F1)."""
    from scipy.spatial import cKDTree
    n, m = len(X), len(T)
    if n == 0 or m == 0:
        return dict(n_picks=n, n_truth=m, f1=0.0, precision=0.0, recall=0.0, best_f1=0.0, best_threshold=None)
    o = np.argsort(-score)
    tree = cKDTree(T)
    used = np.zeros(m, bool)
    tp = np.zeros(n, bool)
    for k, i in enumerate(o):
        for j in tree.query_ball_point(X[i], radius):
            if not used[j]:
                used[j] = True
                tp[k] = True
                break
    ctp = np.cumsum(tp)
    k = np.arange(1, n + 1)
    f1s = 2 * ctp / (k + m)
    b = int(np.argmax(f1s))
    return dict(n_picks=n, n_truth=m, tp=int(ctp[-1]), precision=round(float(ctp[-1] / n), 4),
                recall=round(float(ctp[-1] / m), 4), f1=round(float(f1s[-1]), 4), best_f1=round(float(f1s[b]), 4),
                best_threshold=round(float(score[o][b]), 4), best_n=b + 1)


def picker_settings(name: str, ref: str, d: float) -> dict:
    if name == "blob":
        return dict(mode="blob", diameter_a=d)
    if name in ("template", "template_hand"):            # template_hand: with the mirror search (hand_check)
        return dict(mode="template", reference=ref, diameter_a=d, pick_apix=20.0, hand_check=name == "template_hand")
    if name == "pretrained":
        return dict(mode="pretrained", pretrained_class="ribosome")
    raise SystemExit(f"picker {name}?")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--project", default="")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--diameter", type=float, default=280.0)
    ap.add_argument("--match", type=float, default=0.0, help="match radius (Å; 0: half the diameter)")
    ap.add_argument("--margin", type=float, default=100.0, help="annotations this far inside the slab's faces (Å)")
    ap.add_argument("--weightings", default="ramp,sirt30")
    ap.add_argument("--pickers", default="blob,template,pretrained")
    ap.add_argument("--thickness", type=float, default=3000.0)
    ap.add_argument("--arms", default="deposited", help="alignment arms of the bench case (run.json labels): each "
                    "reconstructed from its own alignment, the annotations carried into its frame by triangulation")
    ap.add_argument("--plain", action="store_true", help="also the plain-average half-set correlation 100-30 Å at "
                    "the annotations (every tilt of the tomogram)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_pick import load_picks
    reg = tomojobs.tomo_registry()
    load = lambda p, d=None: json.load(open(p)) if os.path.isfile(p) else d          # noqa: E731
    runrec = load(os.path.join(a.dir, "run.json"))
    P = Project(a.project or os.path.join(a.dir, "project"))
    import tomo_align_bench as tab
    dep = P.job(runrec["TomoImport:deposited"]["id"])
    gr = tab._geometry(P, dep)
    truth_dep = np.load(os.path.join(a.dir, "points_ref_frame.npy"))
    res = load(a.out, {}) or {}
    res.update(case=load(os.path.join(a.dir, "case.json"))["case"], diameter_a=a.diameter,
               match_a=a.match or a.diameter / 2)
    res.setdefault("results", {})
    res.setdefault("jobs", {})
    for arm in a.arms.split(","):
        key_ = next((k for k in runrec if k.split(":", 1)[1] == arm and str(runrec[k]["status"]) == "finished"), None)
        if key_ is None:
            continue
        aj = P.job(runrec[key_]["id"])
        if arm == "deposited":
            truth_all = truth_dep
        else:
            g = tab._geometry(P, aj)
            if g is None:
                continue
            truth_all = tab._map(truth_dep, gr, g)                       # (TomoReconstruct: the arm's own origin)
        pre = "" if arm == "deposited" else f"{arm}:"
        for w in a.weightings.split(","):
            st = dict(apix=10.0, thickness_a=a.thickness, halves=False, ctf="none", weighting="ramp")
            if w.startswith("sirt"):
                st.update(weighting="sirt_like", sirt_iterations=int(w[4:] or 10))
            elif w != "ramp":
                st.update(weighting=w)
            key = f"TomoReconstruct:{pre}{w}"
            if key not in res["jobs"]:
                t0 = time.time()
                jr = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=aj.id), st, f"pickw_{arm}_{w}")
                reg["TomoReconstruct"].run(P, jr)
                res["jobs"][key] = P.job(jr).id
                res.setdefault("reconstruct_seconds", {})[pre + w] = round(time.time() - t0, 1)
            jr = P.job(res["jobs"][key])
            shp = (P.summary_of(jr) or {}).get("shape")               # (nz, ny, nx) of the series' tomogram
            nz, ny, nx = shp if shp else (int(a.thickness / 10), 0, 0)
            ext = np.array([nx * 10.0 / 2, ny * 10.0 / 2, nz * 10.0 / 2]) - a.margin
            inside = np.all(np.abs(truth_all) <= ext[None, :], axis=1) if shp else np.abs(truth_all[:, 2]) <= ext[2]
            T = truth_all[inside]
            if a.plain and f"{pre}{w}:plain" not in res["results"]:
                import mrcfile
                import tomo_align_eval as tae
                from celeris import gpu
                tae.DEV = gpu.default()
                info = (P.summary_of(jr) or {})
                path = P.abs((info.get("series") or [{}])[0].get("path", "")) if info.get("series") else None
                if not path or not os.path.isfile(path):
                    import glob
                    path = sorted(glob.glob(os.path.join(jr.data_path, "Tomograms", "*.mrc")))[0]
                vol = np.asarray(mrcfile.open(path, permissive=True).data, np.float32)
                box = int(round(1.4 * a.diameter / 10.0 / 2)) * 2
                cen = np.array([vol.shape[2] // 2, vol.shape[1] // 2, vol.shape[0] // 2])
                pr = tae.particles_refined3(vol, T / 10.0 + cen, 10.0, box)
                res["results"][f"{pre}{w}:plain"] = dict(n=pr.get("n"), half_cc_30_100=pr.get("half_cc_30_100"),
                                                         half_cc_sd=pr.get("half_cc_sd"))
                print(f"{pre}{w}:plain", res["results"][f"{pre}{w}:plain"], flush=True)
            for p in [x for x in a.pickers.split(",") if x]:
                rk = f"{pre}{w}:{p}"
                if rk in res["results"] and "f1" in res["results"][rk]:
                    continue
                t0 = time.time()
                try:
                    jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=jr.id), picker_settings(p, a.reference,
                                                                                                 a.diameter),
                                          f"pickw_{arm}_{w}_{p}")
                    reg["TomoPick"].run(P, jp)
                    kept = load_picks(P, P.job(jp), keep_only=True)
                    allc = load_picks(P, P.job(jp), keep_only=False)
                    cat = lambda d: (np.concatenate([np.c_[c["x_a"], c["y_a"], c["z_a"]] for c in d.values()])   # noqa
                                     if d else np.zeros((0, 3)),
                                     np.concatenate([np.asarray(c["score"], float) for c in d.values()]) if d
                                     else np.zeros(0))
                    Xk, sk = cat(kept)
                    Xa, sa = cat(allc)
                    r = match_f1(Xa, sa, T, a.match or a.diameter / 2)
                    rk_ = match_f1(Xk, sk, T, a.match or a.diameter / 2)
                    r.update(kept=dict(n=rk_["n_picks"], f1=rk_["f1"], precision=rk_["precision"],
                                       recall=rk_["recall"]), job=P.job(jp).id, seconds=round(time.time() - t0, 1))
                    hands = [x["hand"] for x in (P.summary_of(P.job(jp)) or {}).get("series") or [] if x.get("hand")]
                    if hands:
                        r["hand"] = hands[0]
                except Exception as e:                                # noqa: BLE001
                    r = dict(error=f"{type(e).__name__}: {e}"[:300])
                res["results"][rk] = r
                json.dump(res, open(a.out, "w"), indent=1)
                print(rk, json.dumps(r), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
