# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Whole-image exhaustive TemplateMatch against the cascade on the same images (records/benchmarks/tm2d-audit.md, "Whole
images, exhaustive vs cascade").

    python scripts/tm2d_exhfull.py --mip MIP_PEAKS.npz --pair STEM CASE EXH.npz CASC.npz [--pair ...]
                                            [--null NULL.npz ...] [--tuned 105] [--out RECORD.json]

EXH.npz / CASC.npz: `tm2d_audit.py run` outputs (mode=exhaustive with save_zmaps=true / the default cascade) of the
same image, same meta, same GPU. CASE: an anonymous ID written to the record instead of the image name. Per image:
exhaustive detections (z >= the run's threshold), the cascade's recall of them and its picks the exhaustive search
lacks (one-to-one within --radius A), cascade minus exhaustive z at matched detections and at every candidate pair
matched within 5 A with z >= 5 in both, the exhaustive z-map's value at each cascade pick, and both runs' recall of
the deposited maxima (mip_peaks.npz[stem]: x, y, z in A; z >= --mip-z). --null: exhaustive runs on phase-randomised
images (picks at their threshold).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def q(v, p):
    return round(float(np.percentile(v, p)), 3) if len(v) else None


def diffs(d):
    return dict(n=int(len(d)), median=q(d, 50), p5=q(d, 5), p95=q(d, 95),
                min=round(float(d.min()), 3) if len(d) else None, max=round(float(d.max()), 3) if len(d) else None)


def match_opt(a, b, r):
    """Maximum one-to-one matching of points a to b within r, least total distance among those (ia, ib): pairs within
    r from a k-d tree, connected components of that bipartite graph, linear_sum_assignment per component with pairs
    beyond r forbidden (a cost above any sum of valid distances), so the number of matches is maximal. tm2d_audit.match
    is greedy on each point's nearest neighbour only (a = [0, 10], b = [1, 29], r 20: 1 match where 2 exist)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    pairs = cKDTree(a).query_ball_tree(cKDTree(b), r)
    ii = np.array([i for i, js in enumerate(pairs) for _ in js], int)
    jj = np.array([j for js in pairs for j in js], int)
    if not len(ii):
        return np.zeros(0, int), np.zeros(0, int)
    na = len(a)
    g = coo_matrix((np.ones(len(ii)), (ii, na + jj)), shape=(na + len(b), na + len(b)))
    _, lab = connected_components(g, directed=False)
    ia, ib = [], []
    big = 1e6 * (r + 1)
    for c in np.unique(lab[ii]):
        sa = np.flatnonzero(lab[:na] == c)
        sb = np.flatnonzero(lab[na:] == c)
        d = np.linalg.norm(a[sa][:, None, :] - b[sb][None, :, :], axis=2)
        cost = np.where(d <= r, d, big)
        ra, cb = linear_sum_assignment(cost)
        ok = d[ra, cb] <= r
        ia += sa[ra[ok]].tolist()
        ib += sb[cb[ok]].tolist()
    return np.array(ia, int), np.array(ib, int)


def compare(stem, E, C, M, radius, mip_z):
    from tm2d_audit import match as match_greedy
    match = match_opt
    te, tc = float(E["thr"]), float(C["thr"])
    ke, kc = E["z"] >= te, C["z"] >= tc
    Ex, Ez, Cx, Cz = E["xy"][ke], E["z"][ke], C["xy"][kc], C["z"][kc]
    Mx = M[M[:, 2] >= mip_z, :2]
    out = dict(threshold_exhaustive=round(te, 3), threshold_cascade=round(tc, 3),
               exhaustive_seconds=round(float(E["seconds"]), 0), cascade_seconds=round(float(C["seconds"]), 1),
               exhaustive_trials=int(E["n_trials"]), exhaustive_pixels=int(E["n_pixels"]),
               exhaustive_detections=int(ke.sum()), cascade_picks=int(kc.sum()), deposited_maxima=int(len(Mx)))
    ia, ib = match(Ex, Cx, radius)
    hit = np.zeros(len(Ex), bool)
    hit[ia] = True
    out["cascade_recall_of_exhaustive"] = round(len(ia) / max(len(Ex), 1), 4)
    out["cascade_matched"] = int(len(ia))
    out["missed_by_cascade_exhaustive_z"] = np.round(np.sort(Ez[~hit])[::-1], 2).tolist()
    bins = [0, 0.5, 1, 2, 99]
    out["recall_by_exhaustive_z_above_threshold"] = {
        f"{bins[i]}-{bins[i + 1]}": [int(s.sum()), round(float(hit[s].mean()), 3)]
        for i in range(len(bins) - 1) if (s := (Ez - te >= bins[i]) & (Ez - te < bins[i + 1])).any()}
    cm = np.ones(len(Cx), bool)
    cm[ib] = False
    out["cascade_not_in_exhaustive"] = int(cm.sum())
    out["cascade_not_in_exhaustive_z"] = np.round(np.sort(Cz[cm])[::-1], 2).tolist()
    d = Cz[ib] - Ez[ia]
    out["z_diff_matched_detections"] = diffs(d)
    # the tails: pairs differing by more than 0.2 (distance, both z, the other run's z-map / nearest pick there)
    dist = np.linalg.norm(Ex[ia] - Cx[ib], axis=1)
    out["z_diff_matched_tail"] = [dict(diff=round(float(d[k]), 3), dist_a=round(float(dist[k]), 1),
                                       exh_z=round(float(Ez[ia][k]), 2), casc_z=round(float(Cz[ib][k]), 2))
                                  for k in np.flatnonzero(np.abs(d) > 0.2)]
    out["matched_distance_a"] = diffs(dist)
    ga, gb = match_greedy(Ex, Cx, radius)          # the earlier greedy matcher, for comparison
    out["greedy_matcher"] = dict(cascade_matched=int(len(ga)), cascade_not_in_exhaustive=int(len(Cx) - len(gb)))
    # every candidate stored by both runs (z >= min_z), matched within 5 A
    fe, fc = E["z"] >= 5, C["z"] >= 5                # both filtered before matching
    ja, jb = match(E["xy"][fe], C["xy"][fc], 5.0)
    dz = C["z"][fc][jb] - E["z"][fe][ja]
    ez = E["z"][fe][ja]
    out["z_diff_candidates_5A"] = {"all": diffs(dz), **{f"exh_z_{lo}-{hi}": diffs(dz[(ez >= lo) & (ez < hi)])
                                                         for lo, hi in ((5, 7), (7, 8), (8, 99))}}
    if "zmap" in E.files:                       # the exhaustive z-map (per-pixel max over all trials) at the cascade picks
        zm = E["zmap"].astype(np.float32)
        ap = float(E["zmap_apix"])
        yy = np.clip(np.round(Cx[:, 1] / ap).astype(int), 0, zm.shape[0] - 1)
        xx = np.clip(np.round(Cx[:, 0] / ap).astype(int), 0, zm.shape[1] - 1)
        win = np.array([np.nanmax(zm[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]) for y, x in zip(yy, xx)])
        out["zmap_at_cascade_picks"] = dict(cascade_minus_zmap=diffs(Cz - win),
                                            picks_below_exhaustive_threshold=int((win < te).sum()),
                                            unmatched_picks_below_exhaustive_threshold=int((win[cm] < te).sum()),
                                            unmatched_picks_zmap=np.round(win[cm], 2).tolist())
        # check of the map's frame: the map at the exhaustive detections themselves
        ye = np.clip(np.round(Ex[:, 1] / ap).astype(int), 0, zm.shape[0] - 1)
        xe = np.clip(np.round(Ex[:, 0] / ap).astype(int), 0, zm.shape[1] - 1)
        we = np.array([np.nanmax(zm[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]) for y, x in zip(ye, xe)])
        out["zmap_frame_check_detection_minus_map"] = diffs(Ez - we)
        ok = np.isfinite(zm)
        out["zmap_mean_sd"] = [round(float(zm[ok].mean()), 3), round(float(zm[ok].std()), 3)]
    for name, X in (("exhaustive", Ex), ("cascade", Cx)):
        ka, kb = match(Mx, X, radius)
        out[f"{name}_recall_of_deposited"] = round(len(ka) / max(len(Mx), 1), 4)
        out[f"{name}_not_at_deposited"] = int(len(X) - len(kb))
        out[f"{name}_recall_of_deposited_greedy_matcher"] = round(len(match_greedy(Mx, X, radius)[0]) / max(len(Mx), 1), 4)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mip", required=True)
    ap.add_argument("--pair", nargs=4, action="append", metavar=("STEM", "CASE", "EXH", "CASC"), required=True)
    ap.add_argument("--null", nargs="*", default=[])
    ap.add_argument("--tuned", default="105,111,138", help="image numbers used to tune the cascade")
    ap.add_argument("--radius", type=float, default=20.0)
    ap.add_argument("--mip-z", type=float, default=7.85)
    ap.add_argument("--gpu", action="append", default=[], help="CASE=GPU model, as measured")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
    from public_record import public_arguments
    mip = np.load(a.mip)
    tuned = set(a.tuned.split(","))
    gpus = dict(g.split("=", 1) for g in a.gpu)
    rec = dict(what="TemplateMatch: whole-image exhaustive search vs the default cascade, same image, template, "
                    "orientations, defocus planes, whitening and statistics", data="EMPIAR-11544",
               commit=a.commit, radius_a=a.radius, deposited_min_z=a.mip_z,
               arguments=public_arguments({k: v for k, v in vars(a).items() if k not in ("pair", "null")}), images=[])
    for stem, case, exh, casc in a.pair:
        r = compare(stem, np.load(exh), np.load(casc), mip[stem], a.radius, a.mip_z)
        r = dict(case=case, tuning_image=stem.split("_")[0] in tuned, gpu=gpus.get(case, ""), **r)
        rec["images"].append(r)
        print(json.dumps(r), flush=True)
    if a.null:
        nl = []
        for f in a.null:
            N = np.load(f)
            nl.append(dict(picks=int((N["z"] >= float(N["thr"])).sum()), threshold=round(float(N["thr"]), 3),
                           z_top=np.round(np.sort(N["z"])[::-1][:5], 2).tolist(), seconds=round(float(N["seconds"]), 0)))
        rec["phase_randomised_exhaustive"] = nl
        print(json.dumps(nl))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
