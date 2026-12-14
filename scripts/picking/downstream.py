# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The downstream arm of the picking benchmark: one fixed protocol for any picker's picks, on the test half of a set.

    downstream.py setup SET                      project/<set>: Import + MotionCtf rows of the odd micrographs (no copy)
    downstream.py run SET ARM [--top F] [--sym C1] [--ref map.mrc] [--apix 1.6] [--k 50]
        picks = the arm's kept picks (--top F: the best F x truth instead) -> Extract -> Class2D K -> automatic Select ->
        Refine3D from the reference map alone (no poses: global search, start 30 A)
        -> downstream/<set>/<arm>.json

Same micrographs, same seed. Everything in projects under $PICKBENCH/projects (never a user's project).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
import pb  # noqa: E402


def proj_dir(name):
    return os.path.join(pb.ROOT, "projects", name)


def setup(s: pb.BenchSet, arm: str = "bench", half: str = "odd"):
    """One project per arm (arms run at the same time on a cluster)."""
    from celeris import preprocess as pp
    from celeris.project import Project
    root = proj_dir(f"{s.name}/{arm}")
    os.makedirs(root, exist_ok=True)
    p = Project(root)
    if len(p.jobs()):
        return p
    stems = s.stems()[1::2] if half == "odd" else s.stems()[0::2]
    rows = s.mics[s.mics.stem.isin(stems)]
    imp = p.import_movies(rows.path.tolist(), label="bench", fingerprint="path")
    p.set_status(imp, "finished", dict(movies=len(rows)))
    apix = float(rows.apix.iloc[0])
    mc = p.new_job("MotionCtf", dict(imported=True, kv=s.meta["kv"], cs_mm=s.meta["cs_mm"], amp_contrast=s.meta["q0"], apix=apix, bin=1.0,
                                     figures="none", dose_total=0, ctf="fit"), [imp], "bench")
    by = {os.path.abspath(r.path): r for r in rows.itertuples()}
    vals = []
    with p._db() as c:
        ids = {path: i for i, path in c.execute("SELECT id, path FROM movies")}
    for path, r in by.items():
        vals.append((ids[path], path, apix, (int(r.ny), int(r.nx)), pp.CTFFit(float(r.du), float(r.dv), float(r.ang), 5.0, 0.0, {}), {}))
    p.add_micrographs(mc, vals)
    p.set_status(mc, "finished", dict(micrographs=len(vals)))
    print(s.name, "project", root, len(vals), "micrographs", flush=True)
    return p


def pick_job(p, s, arm, top):
    """A finished Pick job holding the arm's candidates (kept as the arm kept them, or the best top x truth)."""
    from celeris import pipeline as pl
    label = f"{arm}" + (f"_top{top:g}" if top else "")
    jt = p.jobs()
    have = jt[(jt.type == "Pick") & (jt.label == label) & (jt.status == "finished")]
    if len(have):
        return p.job(int(have.id.iloc[0]))
    mc = p.job(int(jt[jt.type == "MotionCtf"].id.iloc[0]))
    rows = pb.load_arm(s.name, arm)
    mics = p.micrographs(mc)
    job = p.new_job("Pick", dict(diameter_a=s.diameter, micrographs=mc.id, figures="none", threshold=None, dark=s.meta["dark"],
                                 min_dist_frac=0.5), [mc], label)
    pool = None
    if top:
        stems = mics.stem.tolist()
        n = int(top * sum(len(s.truth.get(x, [])) for x in stems))
        pool = np.sort(np.concatenate([rows[x]["score"] for x in stems if x in rows]))[::-1]
        th = pool[min(n, len(pool)) - 1]
    for r in mics.itertuples():
        d = rows.get(r.stem)
        if d is None:
            continue
        keep = d["score"] >= th if top else d["keep"]
        if top:
            keep = keep & (d["xy_a"][:, 0] / r.apix >= 0) & (d["xy_a"][:, 1] / r.apix >= 0)
        cols = dict(xy_a=d["xy_a"], score=d["score"], local_std=d.get("local_std", np.zeros(len(keep))),
                    local_mean=d.get("local_mean", np.zeros(len(keep))), inside=np.ones(len(keep), np.float32))
        p.add_picks(job, int(r.movie_id), cols, keep, float(th if top else 0.0))
    p.table(job, "picks").close()
    pl.finish(p, job)
    return job


def run(a):
    from celeris import autoselect as au
    from celeris import jobs, pipeline as pl
    s = pb.BenchSet(a.set)
    from celeris.project import Project
    name = a.arm + (f"_top{a.top:g}" if a.top else "")
    if a.route:
        name += "_route"
    p = setup(s, name, "even" if a.route else "odd")
    t0 = time.time()
    out = dict(set=a.set, arm=a.arm, top=a.top)
    pj = pick_job(p, s, a.arm, a.top)
    apix = float(s.mics.apix.iloc[0])
    raw = pl.pk.suggest_box(max(1.5 * s.diameter * 1.3, s.diameter + 120), apix)
    box = pl.pk.suggest_box(raw * apix / a.apix, 1.0)
    box = min(box, raw)
    es = pl.ExtractSettings(particle_a=1.3 * s.diameter, raw_box=raw, box_px=box, dtype="float16")
    ej = pl.extract_job(p, pj, es)
    pl.run(p, [ej], log=print)
    out["picks"] = int(p.summary_of(ej).get("particles", 0))
    out["extract_s"] = round(time.time() - t0, 1)
    t1 = time.time()
    cj = jobs.class2d_job(p, ej, jobs.Class2DSettings(n_classes=a.k, gpus="auto"))
    jobs.run_class2d(p, cj, log=print)
    out["class2d_s"] = round(time.time() - t1, 1)
    auto = au.auto_classes(p, cj)
    keep = auto.get("keep") or auto.get("classes")
    sel = jobs.select_classes(p, cj, list(keep), label="auto")
    ss = p.summary_of(sel)
    out.update(classes_kept=len(keep), classes=a.k, selected=int(ss.get("particles", 0)),
               selected_frac=round(int(ss.get("particles", 0)) / max(out["picks"], 1), 3))
    # selected against the truth
    from celeris.deeppick import positive_positions
    selxy = positive_positions(p, sel)
    pxy = positive_positions(p, ej)
    mics = p.micrographs(p.job(pj.params["micrographs"]))
    ids = dict(zip(mics.movie_id, mics.stem))
    tp_sel = tp_all = n_truth = n_sel = 0
    for m, st in ids.items():
        ref = s.truth.get(st, np.zeros((0, 2)))
        n_truth += len(ref)
        x = selxy.get(int(m), np.zeros((0, 2)))
        n_sel += len(x)
        tp_sel += int(pb.match_ranked(x, ref, 0.25 * s.diameter).sum())
        tp_all += int(pb.match_ranked(pxy.get(int(m), np.zeros((0, 2))), ref, 0.25 * s.diameter).sum())
    out.update(n_truth=n_truth, picks_on_truth=tp_all, selected_on_truth=tp_sel, selected_precision=round(tp_sel / max(n_sel, 1), 3),
               selected_recall=round(tp_sel / max(n_truth, 1), 3))
    # the classes judged by the truth: a class is good when most of its particles are on known ones. The automatic Select
    # is one noisy decision (T20S: 2 of 30 classes); this measures what the picks can give whichever classes one keeps.
    ext = p.table(ej, "particles").read(["uid", "x_a", "y_a"])
    c2 = p.table(cj, "particles").read(["uid", "cls"])
    on = np.zeros(len(ext["uid"]), bool)
    for m, st in ids.items():
        k = np.nonzero(ext["movie"] == int(m))[0]
        if len(k):
            on[k] = pb.match_ranked(np.stack([ext["x_a"][k], ext["y_a"][k]], 1), s.truth.get(st, np.zeros((0, 2))), 0.25 * s.diameter)
    by = dict(zip(ext["uid"].tolist(), on.tolist()))
    hit = np.array([by.get(int(u), False) for u in c2["uid"]])
    cls = np.asarray(c2["cls"])
    good = [int(c) + 1 for c in np.unique(cls) if hit[cls == c].mean() >= 0.5]
    gm = np.isin(cls, np.asarray(good, int) - 1)
    out.update(good_classes=len(good), classes_nonempty=int(len(np.unique(cls))), in_good_classes=int(gm.sum()),
               good_class_frac=round(float(gm.mean()), 3), good_class_on_truth=int(hit[gm].sum()),
               good_class_recall=round(float(hit[gm].sum()) / max(n_truth, 1), 3))
    gsel = jobs.select_classes(p, cj, good, label="truth") if good else None
    if a.route:
        # the second step of the route the page offers: good classes = positives, the others' particles = negatives, for a
        # new network on these micrographs (training/picknet/train_net.py tune --npz); the odd micrographs stay the test
        byuid = {int(u): i for i, u in enumerate(ext["uid"].tolist())}
        rows = np.array([byuid[int(u)] for u in c2["uid"]])
        xy = np.stack([ext["x_a"][rows], ext["y_a"][rows]], 1)
        stems_of = np.array([ids[int(m)] for m in ext["movie"][rows]])
        os.makedirs(os.path.join(pb.ROOT, "downstream", a.set), exist_ok=True)
        np.savez(os.path.join(pb.ROOT, "downstream", a.set, f"{name}.npz"), xy=xy, stem=stems_of.astype(str), good=gm)
        a.ref = ""
    # maps: both selections, one protocol
    if a.ref:
        for tag, sj in (("auto", sel), ("truth", gsel)):
            if sj is None:
                continue
            t2 = time.time()
            rj = jobs.refine3d_job(p, sj, None, None, jobs.Refine3DSettings(sym=a.sym, reference_map=a.ref, res_start_a=30.0, n_iter=a.iters, sharpen=False, local_res=False))
            rs = jobs.run_refine3d(p, rj, log=print)
            out[f"map_{tag}"] = dict(seconds=round(time.time() - t2, 1), resolution_a=rs.get("resolution_a"), particles=rs.get("particles_used") or rs.get("particles"), job=rj.name)
    out["jobs"] = dict(pick=pj.name, extract=ej.name, class2d=cj.name, select=sel.name)
    out["total_s"] = round(time.time() - t0, 1)
    d = os.path.join(pb.ROOT, "downstream", a.set)
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(f"{d}/{name}.json", "w"), indent=1, default=str)
    print(json.dumps(out, default=str), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what"), ap.add_argument("set")
    ap.add_argument("arm", nargs="?", default="")
    ap.add_argument("--top", type=float, default=0.0)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--ref", default="")
    ap.add_argument("--apix", type=float, default=1.6)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--route", action="store_true", help="on the even micrographs, stop at the classes; writes positives and negatives")
    a = ap.parse_args()
    if a.what == "setup":
        setup(pb.BenchSet(a.set))
    else:
        run(a)
