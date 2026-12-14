# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPick on the RELION 5 STA tutorial: our tomograms (TomoReconstruct of RELION's aligned tilt series), picks
compared with RELION's.

usage: python scripts/tomo_pick_eval.py <RELION project> <workdir> [--series TS_01,TS_03] [--modes annotations,spheres,template]
           [--tomograms Denoise/job008/tomograms.star] [--picks Picks/job009] [--refined Select/job016/particles.star]
           [--reference Reconstruct/job014/merged.mrc] [--apix 10] [--step 15] [--within 30]
           [--search exhaustive|cascade|legacy] [--sieve-step 0] [--erfc]

annotations: RELION's sphere annotations (Picks/job009/annotations) sampled at 60 Å as relion_python_tomo_get_particle_poses
             does; positions vs Picks/job009/particles.star (nearest neighbour; the lattice is deterministic, only the
             in-plane angle is random) and the poses (each particle's z axis along its sphere's normal, ours and RELION's)
spheres:     shells found in our tomograms (radius 300-650 Å) vs the annotated spheres (centre within 0.25 R, radius within
             15 %), and their surface particles vs Picks/job009 (within --within Å: recall = RELION picks with one of ours
             that close, precision = ours with a RELION pick that close)
template:    template matching with a RELION map (C6, --step degrees) vs the refined, de-duplicated particles
             (--refined, origins applied): recall / precision at the automatic threshold, and the best F1 over thresholds
Prints a summary; writes <workdir>/pick_eval.json.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree

from celeris import tomo_pick as tk
from celeris import tomojobs
from celeris.project import Project
from celeris.star import read_star
from celeris.tomo_io import TiltSeriesSet


def coords(df):
    return df[["rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst", "rlnCenteredCoordinateZAngst"]].to_numpy(float)


def pr(truth, got, within):
    """Recall (truth with a pick within), precision (picks with a truth within)."""
    if not len(truth) or not len(got):
        return 0.0, 0.0
    r = (cKDTree(got).query(truth)[0] <= within).mean()
    p = (cKDTree(truth).query(got)[0] <= within).mean()
    return float(r), float(p)


def by_series(df, names):
    return {n: g for n, g in df.groupby(df["rlnTomoName"].astype(str)) if not names or n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("relion")
    ap.add_argument("workdir")
    ap.add_argument("--series", default="")
    ap.add_argument("--modes", default="annotations,spheres,template")
    ap.add_argument("--tomograms", default="Denoise/job008/tomograms.star")
    ap.add_argument("--picks", default="Picks/job009")
    ap.add_argument("--refined", default="Select/job016/particles.star")
    ap.add_argument("--reference", default="Reconstruct/job014/merged.mrc")
    ap.add_argument("--apix", type=float, default=10.0)
    ap.add_argument("--step", type=float, default=15.0)
    ap.add_argument("--within", type=float, default=30.0)
    ap.add_argument("--diameter", type=float, default=200.0)
    ap.add_argument("--lowpass", type=float, default=25.0)
    ap.add_argument("--search", default="exhaustive")
    ap.add_argument("--sieve-step", type=float, default=0.0)
    ap.add_argument("--erfc", action="store_true")
    a = ap.parse_args()
    R = a.relion
    names = tuple(n for n in a.series.split(",") if n)
    modes = a.modes.split(",")
    P = Project(a.workdir)
    reg = tomojobs.tomo_registry()
    out = {}
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=os.path.join(R, a.tomograms), names=names))
    ts_set = TiltSeriesSet.load(P, j1)
    thick = max(s["relion_tomo_size_px"][2] * (s.get("mic_apix") or s["apix"]) for s in ts_set.series)
    j2 = P.latest("TomoReconstruct", "finished")                      # reused when the workdir has one
    if j2 is None:
        j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=a.apix, thickness_a=float(thick),
                                                                             halves=False))
        t0 = time.time()
        reg["TomoReconstruct"].run(P, j2)
        out["reconstruct_seconds"] = round(time.time() - t0, 1)
    rel_picks = by_series(read_star(os.path.join(R, a.picks, "particles.star"))["particles"], names)
    if "annotations" in modes:
        j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                             dict(mode="annotations", star=os.path.join(R, a.picks, "annotations"), spacing_a=60.0))
        reg["TomoPick"].run(P, j)
        mine = tk.load_picks(P, j)
        res = {}
        for ts, c in mine.items():
            nm = ts_set.series[ts]["name"]
            if nm not in rel_picks:
                continue
            T = coords(rel_picks[nm])
            G = np.c_[c["x_a"], c["y_a"], c["z_a"]]
            d = cKDTree(G).query(T)[0]
            # poses: the particle's z axis (A_subtomogram A_particle e_z) along the normal from the sphere's centre
            sp = tk.load_spheres(P, j)[ts]
            C = np.c_[sp["x_a"], sp["y_a"], sp["z_a"]]
            sub = np.c_[c["sub_rot"], c["sub_tilt"], c["sub_psi"]]
            Ap = tk.matrices(np.array([[0.0, 90.0, 0.0]]))[0]
            zax = (tk.matrices(sub) @ Ap)[:, :, 2]
            n = G - C[c["sphere"] - c["sphere"].min()]
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            rsub = rel_picks[nm][["rlnTomoSubtomogramRot", "rlnTomoSubtomogramTilt", "rlnTomoSubtomogramPsi"]].to_numpy(float)
            zr = (tk.matrices(rsub) @ Ap)[:, :, 2]
            k = cKDTree(C).query(T)[1]
            nr = T - C[k]
            nr /= np.linalg.norm(nr, axis=1, keepdims=True)
            res[nm] = dict(relion=len(T), ours=len(G), median_nn_a=round(float(np.median(d)), 3),
                           within_1a=round(float((d <= 1.0).mean()), 4),
                           recall_precision=[round(x, 4) for x in pr(T, G, a.within)],
                           pose_axis_dot_ours=round(float(np.median(np.abs(np.einsum("ni,ni->n", zax, n)))), 4),
                           pose_axis_dot_relion=round(float(np.median(np.abs(np.einsum("ni,ni->n", zr, nr)))), 4))
        out["annotations"] = res
    if "spheres" in modes:
        j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                             dict(mode="spheres", radius_min_a=300.0, radius_max_a=650.0, shell_width_a=120.0,
                                  spacing_a=60.0))
        t0 = time.time()
        reg["TomoPick"].run(P, j)
        sec = time.time() - t0
        ann = tk.read_relion_spheres(os.path.join(R, a.picks, "annotations"), ts_set)
        mine, sph = tk.load_picks(P, j), tk.load_spheres(P, j)
        res = {}
        for ts, (C, Rr) in ann.items():
            nm = ts_set.series[ts]["name"]
            s = sph.get(ts)
            k = s["keep"]
            G = np.c_[s["x_a"], s["y_a"], s["z_a"]][k]
            rad = s["radius_a"][k]
            hit = []
            for c, r in zip(C, Rr):
                d = np.linalg.norm(G - c, axis=1) if len(G) else np.array([np.inf])
                i = int(np.argmin(d))
                hit.append(bool(d[i] < 0.25 * r and abs(rad[i] - r) < 0.15 * r) if len(G) else False)
            matched = [bool(np.min(np.linalg.norm(C - g, axis=1)) < 0.25 * r) for g, r in zip(G, rad)]
            # every candidate (kept or not): the best one at each annotated sphere, its score and rank
            Ga = np.c_[s["x_a"], s["y_a"], s["z_a"]]
            order = np.argsort(-s["score"])
            ranks = []
            for c0, r0 in zip(C, Rr):
                d = np.linalg.norm(Ga - c0, axis=1)
                ok = np.flatnonzero((d < 0.25 * r0) & (np.abs(s["radius_a"] - r0) < 0.15 * r0))
                ranks.append(int(np.flatnonzero(np.isin(order, ok))[0]) + 1 if len(ok) else None)
            # surface coverage: RELION picks within --within of one of our kept sphere surfaces
            dist = np.min(np.abs(np.linalg.norm(coords(rel_picks[nm])[:, None] - G[None], axis=-1) - rad[None]), 1) \
                if len(G) and nm in rel_picks else np.array([np.inf])
            c = mine.get(ts)
            Pp = np.c_[c["x_a"], c["y_a"], c["z_a"]] if c is not None else np.zeros((0, 3))
            rp = pr(coords(rel_picks[nm]), Pp, a.within) if nm in rel_picks else (0, 0)
            res[nm] = dict(annotated=len(C), found=int(k.sum()), sphere_recall=round(float(np.mean(hit)), 3),
                           sphere_precision=round(float(np.mean(matched)), 3) if matched else 0.0,
                           particles_relion=len(rel_picks.get(nm, [])), particles_ours=len(Pp),
                           particle_recall_precision=[round(x, 4) for x in rp],
                           surface_recall=round(float((dist <= a.within).mean()), 4), annotated_rank=ranks,
                           candidates=int(len(s["score"])),
                           radius_error_a=[round(float(abs(rad[int(np.argmin(np.linalg.norm(G - c0, axis=1)))] - r0)), 1)
                                           for c0, r0 in zip(C, Rr)] if len(G) else [])
        out["spheres"] = dict(series=res, seconds=round(sec, 1))
    if "template" in modes:
        ref = tk.read_relion_particles(os.path.join(R, a.refined), ts_set)        # origins applied
        j = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                             dict(mode="template", reference=os.path.join(R, a.reference), symmetry="C6",
                                  angle_step_deg=a.step, diameter_a=a.diameter, min_distance_a=60.0, lowpass_a=a.lowpass,
                                  max_candidates=20000, search=a.search, sieve_step_deg=a.sieve_step,
                                  tm_statistics=a.erfc))
        t0 = time.time()
        reg["TomoPick"].run(P, j)
        sec = time.time() - t0
        allp = tk.load_picks(P, j, keep_only=False)
        ann = tk.read_relion_spheres(os.path.join(R, a.picks, "annotations"), ts_set)
        res = {}
        for ts, c in allp.items():
            nm = ts_set.series[ts]["name"]
            if ts not in ref:
                continue
            T = np.c_[ref[ts]["x_a"], ref[ts]["y_a"], ref[ts]["z_a"]]
            G = np.c_[c["x_a"], c["y_a"], c["z_a"]]
            keep = np.asarray(c["keep"], bool)
            r_auto, p_auto = pr(T, G[keep], a.within)
            o = np.argsort(-c["score"])
            best = (0.0, 0, 0.0, 0.0)
            for n in np.unique(np.linspace(50, len(o), 60).astype(int)):
                r, p = pr(T, G[o[:n]], a.within)
                f1 = 2 * r * p / max(r + p, 1e-9)
                if f1 > best[0]:
                    best = (f1, int(n), r, p)
            # precision on the annotated spheres only (RELION refined particles there; other VLPs were not picked)
            C, Rr = ann.get(ts, (np.zeros((0, 3)), np.zeros(0)))
            on = np.min(np.abs(np.linalg.norm(G[keep][:, None] - C[None], axis=-1) - Rr[None]), 1) <= 60 \
                if len(C) else np.zeros(int(keep.sum()), bool)
            p_on = pr(T, G[keep][on], a.within)[1] if on.any() else 0.0
            res[nm] = dict(refined=len(T), picks=int(keep.sum()), candidates=len(G),
                           picks_on_annotated=int(on.sum()), precision_on_annotated=round(p_on, 4),
                           auto=dict(recall=round(r_auto, 4), precision=round(p_auto, 4)),
                           best_f1=dict(f1=round(best[0], 4), picks=best[1], recall=round(best[2], 4),
                                        precision=round(best[3], 4)))
        out["template"] = dict(series=res, seconds=round(sec, 1), search=a.search, step=a.step,
                               summary=P.summary_of(j).get("series"))
    print(json.dumps(out, indent=1))
    with open(os.path.join(a.workdir, "pick_eval.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
