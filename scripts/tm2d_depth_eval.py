# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Template matching on thick samples (lamellae): compare TemplateMatch jobs of one project by depth, and our picks
with another program's scaled MIPs (cisTEM's per-pixel z maps, e.g. EMPIAR-11544's scaled_mips/).

    python scripts/tm2d_depth_eval.py <project> recall <truth job> <job> [<job> ...] [--radius 20]
    python scripts/tm2d_depth_eval.py <project> mips <job> <mip folder> [--threshold 7.85] [--mip-apix A]

recall: the truth job's kept picks (e.g. an exhaustive search) on the micrographs it searched; for each other job
the share of them it also kept (within --radius A, one-to-one per micrograph), overall and by the truth pick's depth
(its defocus offset about the plane fitted to that micrograph's truth picks, tm2d.depth_stats, in bins of 200 A),
the z-scores of the matched picks in both, the defocus difference, and the picks the job kept that the truth lacks.

mips: every MIP named <stem>*.mrc of a micrograph the job searched: its peaks >= --threshold (local maxima in a square of
0.4 x the job's diameter, the job's own spacing) as that program's detections, matched with the job's kept
picks (recall / precision against them, z of matched picks in both); and, where the job saved its z-maps
(save_zmaps), the pixel correlation of the two maps on the job's grid. --mip-apix: the MIPs' pixel size when their
header is wrong (EMPIAR-11544's say 1.0 A for 1.06 A images; default: the micrographs' pixel size).
Prints one JSON object.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np


def kept_picks(prj, job, movie_id):
    z = prj.picks(job, int(movie_id))
    k = np.asarray(z["keep"], bool)
    return dict(xy=np.asarray(z["xy_a"])[k], z=np.asarray(z["score"])[k], dz=np.asarray(z["defocus_offset"])[k])


def match(a, b, r):
    """One-to-one matches of points a to b within r (greedy by distance): (ia, ib)."""
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    d, j = cKDTree(b).query(a, distance_upper_bound=r)
    o = np.argsort(d)
    used, ia, ib = set(), [], []
    for i in o:
        if not np.isfinite(d[i]) or j[i] in used:
            continue
        used.add(j[i])
        ia.append(i)
        ib.append(j[i])
    return np.array(ia, int), np.array(ib, int)


def recall(prj, truth, jobs, radius):
    from celeris.tm2d import depth_stats
    tj = prj.job(truth)
    movies = [int(m) for m in prj.pick_table(tj)["movie_id"]]
    bins = np.arange(-1400, 1401, 200)
    out = dict(truth=tj.name, micrographs=len(movies), radius_a=radius, jobs={})
    T = {m: kept_picks(prj, tj, m) for m in movies}
    rel = {}
    for m, t in T.items():
        d = depth_stats(t["xy"], t["dz"])
        p = d["plane"]
        rel[m] = t["dz"] - (p[0] * t["xy"][:, 0] + p[1] * t["xy"][:, 1] + p[2]) if p else t["dz"] - np.median(t["dz"])
    allrel = np.concatenate([rel[m] for m in movies]) if movies else np.zeros(0)
    out["truth_picks"] = int(len(allrel))
    out["truth_depth_spread_5_95_a"] = round(float(np.percentile(allrel, 95) - np.percentile(allrel, 5)), 1) if len(allrel) else None
    for jid in jobs:
        j = prj.job(jid)
        hit, extra, zt, zj, ddz, n_job = [], 0, [], [], [], 0
        for m in movies:
            t = T[m]
            q = kept_picks(prj, j, m)
            n_job += len(q["xy"])
            ia, ib = match(t["xy"], q["xy"], radius)
            h = np.zeros(len(t["xy"]), bool)
            h[ia] = True
            hit.append(h)
            extra += len(q["xy"]) - len(ib)
            zt += t["z"][ia].tolist()
            zj += q["z"][ib].tolist()
            ddz += (q["dz"][ib] - t["dz"][ia]).tolist()
        h = np.concatenate(hit) if hit else np.zeros(0, bool)
        idx = np.digitize(allrel, bins)
        by = []
        for b in range(len(bins) + 1):
            s = idx == b
            if s.sum() >= 5:
                lo = "-inf" if b == 0 else f"{bins[b - 1]:.0f}"
                hi = "inf" if b == len(bins) else f"{bins[b]:.0f}"
                by.append(dict(depth_a=f"{lo}..{hi}", n=int(s.sum()), recall=round(float(h[s].mean()), 3)))
        out["jobs"][j.name] = dict(
            recall=round(float(h.mean()), 4) if len(h) else None, picks=n_job, not_in_truth=int(extra),
            recall_by_depth=by,
            recall_outer=round(float(h[np.abs(allrel) > 400].mean()), 3) if (np.abs(allrel) > 400).any() else None,
            recall_inner=round(float(h[np.abs(allrel) <= 400].mean()), 3) if (np.abs(allrel) <= 400).any() else None,
            z_truth_matched_median=round(float(np.median(zt)), 2) if zt else None,
            z_job_matched_median=round(float(np.median(zj)), 2) if zj else None,
            z_missed_truth_median=round(float(np.median(np.concatenate([T[m]["z"] for m in movies])[~h])), 2)
            if (~h).any() else None,
            defocus_diff_median_abs_a=round(float(np.median(np.abs(ddz))), 1) if ddz else None,
            seconds_per_micrograph=prj.summary_of(j).get("seconds_per_micrograph"))
    return out


def mips(prj, jid, folder, threshold, mip_apix):
    import mrcfile
    import torch
    import torch.nn.functional as F
    j = prj.job(jid)
    diam = float(j.params.get("diameter_a") or 300.0)
    mv = prj.movies().set_index("id")
    rows = []
    for m in [int(x) for x in prj.pick_table(j)["movie_id"]]:
        stem = mv.loc[m, "stem"]
        f = sorted(glob.glob(os.path.join(folder, stem + "*.mrc")))
        if not f:
            continue
        with mrcfile.open(f[0], permissive=True) as h:
            mip = np.array(h.data, np.float32).squeeze()
        ap = mip_apix or float(prj.micrographs(prj.job(j.params["micrographs"])).set_index("movie_id").loc[m, "apix"])
        zt = torch.as_tensor(mip)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        k = 2 * int(0.4 * diam / ap / 2) + 1                   # local maxima in a k x k square (separable max)
        mx = F.max_pool2d(F.max_pool2d(zt.to(dev)[None, None], (k, 1), 1, (k // 2, 0)), (1, k), 1, (0, k // 2))[0, 0]
        yx = torch.nonzero((zt.to(dev) == mx) & (zt.to(dev) >= threshold)).cpu().numpy()
        theirs = yx[:, ::-1] * ap
        tz = mip[yx[:, 0], yx[:, 1]] if len(yx) else np.zeros(0)
        q = kept_picks(prj, j, m)
        ia, ib = match(theirs, q["xy"], 20.0)
        r = dict(stem=stem, theirs=int(len(theirs)), ours=int(len(q["xy"])), matched=int(len(ia)),
                 their_z_matched=round(float(np.median(tz[ia])), 2) if len(ia) else None,
                 our_z_matched=round(float(np.median(q["z"][ib])), 2) if len(ib) else None,
                 their_z_unmatched=round(float(np.median(np.delete(tz, ia))), 2) if len(tz) > len(ia) else None)
        if len(ia) >= 3:
            r["z_corr_matched"] = round(float(np.corrcoef(tz[ia], q["z"][ib])[0, 1]), 3)
        zf = os.path.join(j.data_path, "zmaps", stem + ".mrc")
        if os.path.exists(zf):
            with mrcfile.open(zf, permissive=True) as h:
                ours, oap = np.array(h.data, np.float32).squeeze(), float(h.voxel_size.x)
            # their map on our grid (area average; both are maxima over trials, so compare smoothed maps)
            ny, nx = ours.shape
            t = F.interpolate(zt[None, None], size=(int(round(mip.shape[0] * ap / oap)), int(round(mip.shape[1] * ap / oap))),
                              mode="area")[0, 0].numpy()
            h_, w_ = min(ny, t.shape[0]), min(nx, t.shape[1])
            a, b = ours[:h_, :w_].ravel(), t[:h_, :w_].ravel()
            r["map_corr"] = round(float(np.corrcoef(a, b)[0, 1]), 3)
            hi = b >= threshold
            r["their_peak_pixels_mean_our_z"] = round(float(a[hi].mean()), 2) if hi.any() else None
        rows.append(r)
    th, ou, ma = (sum(r[k] for r in rows) for k in ("theirs", "ours", "matched"))
    return dict(job=j.name, threshold=threshold, micrographs=len(rows), theirs=th, ours=ou, matched=ma,
                recall_of_theirs=round(ma / max(th, 1), 3), share_of_ours_in_theirs=round(ma / max(ou, 1), 3),
                per_micrograph=rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("what", choices=["recall", "mips"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--radius", type=float, default=20.0)
    ap.add_argument("--threshold", type=float, default=7.85)
    ap.add_argument("--mip-apix", type=float, default=0.0)
    a = ap.parse_args(argv)
    from celeris.project import Project
    prj = Project(a.project)
    if a.what == "recall":
        r = recall(prj, int(a.args[0]), [int(x) for x in a.args[1:]], a.radius)
    else:
        r = mips(prj, int(a.args[0]), a.args[1], a.threshold, a.mip_apix)
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
