# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-micrograph CTF of a single-particle data set by Celeris and CTFFIND on the same micrographs, scored against a
particle-based reference (a CtfRefine job's per-particle defocus) and by even / odd precision.

    python scripts/spa_ctf_bench.py run OUT.json --project P --job N --refine-job M [--arms celeris,ctffind4,ctffind5]
        [--halves] [--case SPA_A] [--jobs 8] [--limit 0]
    python scripts/spa_ctf_bench.py score OUT.json [OUT2.json ...]

Arms: celeris_job (the MotionCtf job's own values: its fit on the sum of the frames, with its junk mask), celeris
(preprocess.estimate_ctf with the job's band and search range on the images written: the dose-weighted micrograph -
not the job's input, so its micrograph row is not the job's - and the even / odd sums), ctffind4 /
ctffind5 (CTFFIND 4.1 / 5 as RELION's CtfFind runs them: box 512, 30 - 5 Å, step 500 Å, the job's search range).
Reference: per micrograph the median (U + V) / 2 of the particles the CtfRefine job refined (ctf_delta_a != 0); that
job started from the MotionCtf job's values, so the reference leans towards celeris_job by up to its search's pull
(reported: the median |delta| of the refinement). Scores: median |arm - reference|, 90th percentile, share > 300 Å;
precision |even - odd| / sqrt(2) (median). The record keeps case IDs and numbers, never paths.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _mean_df(r):
    return 0.5 * (float(r["defocus_u"]) + float(r["defocus_v"]))


def _images(P, job, halves):
    """(stem, {kind: (loader, apix)}, the job's values) per micrograph of a MotionCtf job: the sum, and even / odd from
    its Halves stack (written at a coarser sampling: its own pixel size from the header)."""
    import mrcfile
    z = np.load(os.path.join(P.job(job).path, "micrographs.npz"), allow_pickle=True)
    for k, stem in enumerate(z["stem"]):
        path = os.path.join(P.job(job).root, str(z["path"][k]))
        kinds = {"micrograph": ((lambda p=path: np.asarray(mrcfile.read(p), np.float32)), float(z["apix"][k]))}
        sub = str(z["subdir"][k]) if "subdir" in z.files else ""
        hp = os.path.join(P.job(job).data_path, "Halves", sub, str(stem) + ".mrcs")
        if halves and os.path.isfile(hp):
            with mrcfile.open(hp, permissive=True, header_only=True) as m:
                ha = float(m.voxel_size.x)
            kinds["even"] = ((lambda p=hp: np.asarray(mrcfile.read(p)[0], np.float32)), ha)
            kinds["odd"] = ((lambda p=hp: np.asarray(mrcfile.read(p)[1], np.float32)), ha)
        own = dict(defocus_u=float(z["defocus_u"][k]), defocus_v=float(z["defocus_v"][k]),
                   defocus_angle=float(z["defocus_angle"][k]))
        yield str(stem), kinds, own


def cmd_run(a):
    import torch
    from celeris import gpu
    from celeris import preprocess as pp
    from celeris.engine import Optics
    from celeris.project import Project
    from public_record import public_arguments
    from tomo_ctf_bench import ctffind_one
    P = Project(a.project)
    jp = P.job(int(a.job)).params
    kv_, cs, q0 = float(jp.get("kv", 300)), float(jp.get("cs_mm", 2.7)), float(jp.get("amp_contrast", 0.1))
    df_range = (float(jp.get("defocus_min_a", 5000.0)), float(jp.get("defocus_max_a", 50000.0)))
    band = (float(jp.get("ctf_res_lo_a", 30.0)), float(jp.get("ctf_res_hi_a", 4.2)))
    out = json.load(open(a.out)) if os.path.isfile(a.out) else {}
    out["arguments"] = public_arguments(a, case=a.case or None)
    mics = out.setdefault("micrographs", {})
    if a.refine_job:
        d = P.particles(int(a.refine_job))
        d = d[np.abs(d["ctf_delta_a"].to_numpy(np.float64)) > 0]
        ref = {}
        for stem, g in d.groupby("stem"):
            ref[str(stem)] = dict(defocus=float(np.median(0.5 * (g["defocus_u"] + g["defocus_v"]))), particles=len(g),
                                  delta_median=float(np.median(g["ctf_delta_a"])))
        out["reference"] = ref
    dev = gpu.default() if gpu.available() else torch.device("cpu")
    optics = Optics(kv_, cs, q0)
    items = list(_images(P, int(a.job), a.halves))
    if a.limit:
        items = items[:a.limit]
    for stem, kinds, own in items:
        M = mics.setdefault(stem, {})
        M.setdefault("celeris_job", {})["micrograph"] = own
        for arm in a.arms.split(","):
            R = M.setdefault(arm, {})
            todo = [k for k in kinds if k not in R]
            if not todo:
                continue
            t0 = time.time()
            if arm == "celeris":
                for k in todo:
                    img, apix = kinds[k]
                    fit = pp.estimate_ctf(torch.as_tensor(img(), device=dev), apix, optics, res_lo=band[0],
                                          res_hi=max(band[1], 2.05 * apix), df_range=df_range)
                    R[k] = dict(defocus_u=float(fit.defocus_u), defocus_v=float(fit.defocus_v),
                                defocus_angle=float(fit.angle), fit_res_a=float(fit.fit_res_a))
            else:
                mode = dict(ctffind4="4", ctffind5="5")[arm]
                binary = a.ctffind4 if arm == "ctffind4" else a.ctffind5

                def one(k):
                    img, apix = kinds[k]
                    return k, ctffind_one(binary, img(), apix, kv_, cs, q0, df_range, mode, res=(30.0, max(5.0, 2.05 * apix)))
                with ThreadPoolExecutor(min(a.jobs, len(todo))) as ex:
                    R.update(dict(ex.map(one, todo)))
            print(f"{stem} {arm}: {time.time() - t0:.0f} s", flush=True)
        json.dump(out, open(a.out, "w"), indent=1, default=float)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(table(out))


def table(out) -> str:
    ref = out.get("reference") or {}
    mics = out.get("micrographs", {})
    arms = sorted({k for m in mics.values() for k in m})
    rows = ["| arm | n | median |arm - reference| | p90 | > 300 A | precision (even / odd) median | even / odd mean vs "
            "reference |", "|---|---|---|---|---|---|---|"]
    for arm in arms:
        err, prec, herr = [], [], []
        for stem, m in mics.items():
            r = m.get(arm) or {}
            if stem in ref and r.get("micrograph") and "defocus_u" in r["micrograph"]:
                err.append(abs(_mean_df(r["micrograph"]) - ref[stem]["defocus"]))
            if r.get("even") and r.get("odd") and "defocus_u" in r["even"] and "defocus_u" in r["odd"]:
                prec.append(abs(_mean_df(r["even"]) - _mean_df(r["odd"])) / math.sqrt(2))
                if stem in ref:
                    herr.append(abs(0.5 * (_mean_df(r["even"]) + _mean_df(r["odd"])) - ref[stem]["defocus"]))
        e = np.array(err)
        p = f"{np.median(prec):.0f}" if prec else "-"
        hp = f"{np.median(herr):.0f}" if herr else "-"
        if len(e):
            rows.append(f"| {arm} | {len(e)} | {np.median(e):.0f} | {np.percentile(e, 90):.0f} | {np.mean(e > 300):.2f} "
                        f"| {p} | {hp} |")
        else:
            rows.append(f"| {arm} | 0 | - | - | - | {p} | {hp} |")
    if ref:
        dm = np.median([abs(v["delta_median"]) for v in ref.values()])
        rows.append(f"\nreference: {len(ref)} micrographs, {sum(v['particles'] for v in ref.values())} particles; "
                    f"median |CtfRefine move| per micrograph {dm:.0f} A (its start: celeris_job)")
    return "\n".join(rows)


def cmd_score(a):
    for f in [a.out] + a.more:
        print(f"## {os.path.basename(f)}")
        print(table(json.load(open(f))))


def main():
    from tomo_ctf_bench import CTFFIND4, CTFFIND5
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("out")
    ap.add_argument("more", nargs="*")
    ap.add_argument("--project")
    ap.add_argument("--job")
    ap.add_argument("--refine-job", default="")
    ap.add_argument("--arms", default="celeris,ctffind4,ctffind5")
    ap.add_argument("--halves", action="store_true")
    ap.add_argument("--case", default="")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ctffind4", default=CTFFIND4)
    ap.add_argument("--ctffind5", default=CTFFIND5)
    a = ap.parse_args()
    dict(run=cmd_run, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    main()
