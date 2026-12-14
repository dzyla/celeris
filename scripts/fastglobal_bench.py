# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Bounded global pose search (celeris.fastsearch) against the exhaustive search on real particles: time per particle
and recall of the exhaustive search's best pose. The particles of a finished refinement (a random subset), its two half
maps as the references (each particle against its own half's); the exhaustive search scores every orientation of the
grid of step global_step(res, diameter) on the whole band to res and polishes its 8 best distinct poses; the bounded
search screens a coarser grid at a coarse band and refines survivors (same objective, same polish). Today's
global_search (abinitio) is timed on the same particles (its grid's projections are shared by all particles of a call:
time it on several thousand particles). Prints one JSON line per configuration. Works on a copy of the project's
catalog; FASTGLOBAL_WORK = the folder for the session's spectra (default: the job's folder).

    python scripts/fastglobal_bench.py ROOT JOB --n 1000 --res 3.5 --current random \
        --configs "default;keep=24:12:6;low_weight=0.25" [--low-weight 1] [--gold-step 2.1] [--no-today]
        [--no-exhaustive] [--out results.jsonl]

A configuration is BoundedOptions fields key=value,... (tuples a:b:c). Recall: the bounded pose within --deg
(symmetry-equivalent) and --px of the exhaustive one, counted over particles whose exhaustive best pose stands --gap
above the best pose more than 2 deg away ("clear peak"); `as_good` = that, or a score >= the exhaustive one - 0.5.
--current random: random start poses (the search must not lean on them); --gold-step: also a finer exhaustive search
as the reference; --low-weight: the exhaustive reference's final choice weight (BoundedOptions.low_weight)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402


def log(*a):
    print(*a, flush=True)


def load(root, job_ref, n, seed, res):
    from celeris import abinitio as ab, jobs
    from celeris import refinecore as rc
    from celeris.jobinputs import images_of
    from celeris.project import Project
    prj = Project(root)
    job = prj.job(job_ref)
    pj = images_of(prj, job)
    src, poses, t0, half, n_dup, dist, img = jobs._posed_particles(prj, job, pj, job, (), log, with_img=True)
    N = len(img)
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(N, size=min(n, N), replace=False))
    src.subset(np.asarray(img)[pick])
    work = os.environ.get("FASTGLOBAL_WORK")
    if work:                                         # the session's files outside the project's job folder
        orig = jobs._session
        from celeris import jobs_sources, jobs_class2d, jobs_initial  # (split: patched where used)
        jobs._session = jobs_sources._session = \
            jobs_class2d._session = jobs_initial._session = \
            lambda *a_, **k_: orig(*a_, workdir=os.path.join(work, "session"), **k_)
    b_t = min(src.box, 2 * int(math.ceil(1.15 * src.box * src.apix / res + 3)) + 10)
    max_res = 2.0 * src.apix * src.box / b_t
    diam = float(job.params.get("diameter_a") or 0)
    ses, clf, info = jobs.session_3d(prj, job, src, diam, max_res, "0", log)
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    A0 = ab.euler_to_matrix(torch.as_tensor(poses["rot"][pick]), torch.as_tensor(poses["tilt"][pick]),
                            torch.as_tensor(poses["psi"][pick])).float()
    t0 = torch.as_tensor(np.asarray(t0)[pick]).float()
    hv = torch.as_tensor(np.asarray(half, np.int64)[pick])
    idx = torch.arange(len(pick))
    h1, h2, apix = jobs.refinement_halves(job, 0)
    halves = [jobs.map_to_box(torch.as_tensor(h), apix, b, box_a / b).to(dev) for h in (h1, h2)]
    mean = 0.5 * (halves[0] + halves[1])
    _, halves, sc = rc.scale_start(clf, idx, A0, t0, mean, b, 10.0, log=log, halves=halves)
    refs = []
    for h in halves:
        v = ab.Volume(b, dev, pad=2, grid_correct=True, spectrum=False)
        v.set_real(h)
        refs.append(v.projection_layout())
    sigma2 = ab.noise_spectrum(clf, idx, hv, box=b, log=log)[0].float().to(dev)
    sym = str(job.params.get("sym") or "C1")
    diam_a = ab.mask_diameter(clf)
    log(f"[bench] {job.name}: {len(pick)} of {N} particles, {sym}, box {b} at {box_a / b:.3f} A/px, diameter "
        f"{diam_a:.0f} A, scale {sc:.3g}")
    return dict(clf=clf, ses=ses, idx=idx, A0=A0, t0=t0, half=hv, refs=refs, sigma2=sigma2, sym=sym, diam=diam_a,
                name=job.name, b=b, box_a=box_a)


def ang(Aa, Ab, ops):
    Q = Aa.transpose(-1, -2)[:, None] @ (Ab[:, None] @ ops[None])
    c = ((Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.arccos(c)).min(1).values


def sync(dev):
    from celeris import gpu
    gpu.synchronize(dev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("job")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=float, default=3.5)
    ap.add_argument("--step", type=float, default=0.0, help="exhaustive grid step (0: global_step)")
    ap.add_argument("--configs", default="default", help="';'-separated k=v,k=v option sets (BoundedOptions fields; "
                                                         "tuples as a:b:c)")
    ap.add_argument("--low-weight", type=float, default=1.0)
    ap.add_argument("--gap", type=float, default=3.0)
    ap.add_argument("--deg", type=float, default=2.0)
    ap.add_argument("--px", type=float, default=1.0)
    ap.add_argument("--no-today", action="store_true")
    ap.add_argument("--gold-step", type=float, default=0.0, help="also a finer exhaustive search as the reference")
    ap.add_argument("--no-exhaustive", action="store_true")
    ap.add_argument("--current", default="job")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from celeris import abinitio as ab, fastsearch as fs
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    D = load(a.root, a.job, a.n, a.seed, a.res)
    clf, dev = D["clf"], D["clf"].dev
    n = len(D["idx"])
    ops = ab.symmetry_ops(D["sym"]).to(dev).float()
    g_ops = ops if len(ops) > 1 else None
    step = a.step or ab.global_step(a.res, D["diam"], n_ops=len(ops))
    A_cur, t_cur = D["A0"].clone(), D["t0"].clone()
    if a.current == "random":
        q = torch.nn.functional.normalize(torch.randn(n, 4, generator=torch.Generator().manual_seed(5)), dim=1)
        w, x, y, z = q.unbind(1)
        A_cur = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                             2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                             2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(n, 3, 3)
    apix_w = D["box_a"] / D["b"]
    rec = dict(job=D["name"], n=n, res=a.res, step=round(step, 3), sym=D["sym"], box=D["b"], apix=round(apix_w, 4),
               gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", current=a.current)
    base = dict(clf=clf, idx=D["idx"], A=A_cur, t=t_cur, refs=D["refs"], half=D["half"], res_a=a.res, step_deg=step,
                sigma2=D["sigma2"], box=D["b"], ops=g_ops)
    res_today = None
    if not a.no_today:
        sync(dev)
        t0 = time.perf_counter()
        Ag, llg, llc = ab.global_search(clf, D["idx"], A_cur, t_cur, D["refs"], D["half"], a.res, step, D["sigma2"],
                                        box=D["b"], ops=g_ops)
        sync(dev)
        dt = time.perf_counter() - t0
        res_today = dict(ms=round(dt / n * 1e3, 3), seconds=round(dt, 2))
        A_today = Ag
        rec["today"] = res_today
        log(f"[bench] today's global_search: {dt:.1f} s, {dt / n * 1e3:.2f} ms per particle")
    ex = None
    if not a.no_exhaustive:
        st = {}
        sync(dev)
        t0 = time.perf_counter()
        Ae, lle, llce, te = fs.bounded_search(**base, exhaustive=True, opts=fs.BoundedOptions(low_weight=a.low_weight),
                                              stats=st)
        sync(dev)
        dt = time.perf_counter() - t0
        ex = dict(A=Ae, ll=lle, t=te, gap=st["gap"])
        rec["exhaustive"] = dict(ms=round(dt / n * 1e3, 3), H=st["H"], F=st["F0"], levels=st["levels"],
                                 clear=round(float((st["gap"] >= a.gap).float().mean()), 4),
                                 stages={k: st[k] for k in ("proj", "prep", "screen", "refine")})
        if res_today is not None:
            rec["today"] = res_today
            # today's pose vs the exhaustive search's: within --deg, and as good after the same local polish (shifts
            # included: today's search keeps the shifts it was given)
            clear_ = (st["gap"] >= a.gap).cpu()
            d_ = ang(A_today.to(dev), Ae.to(dev), ops).cpu()
            llp = fs.polish(clf, D["idx"], A_today, t_cur, D["refs"], D["half"], a.res, sigma2=D["sigma2"], box=D["b"],
                            low_weight=a.low_weight)[2].cpu()
            lle_p = fs.polish(clf, D["idx"], Ae, te, D["refs"], D["half"], a.res, sigma2=D["sigma2"], box=D["b"],
                              low_weight=a.low_weight)[2].cpu()
            ok_ = (llp >= lle_p - 0.5) | (d_ <= a.deg)
            res_today.update(within_deg_clear=round(float((d_ <= a.deg)[clear_].float().mean()), 4),
                             as_good_clear=round(float(ok_[clear_].float().mean()), 4))
        log(f"[bench] exhaustive: {dt:.1f} s, {dt / n * 1e3:.2f} ms per particle, H {st['H']}, clear peaks (gap >= {a.gap}) "
            f"{rec['exhaustive']['clear'] * 100:.1f} %")
    gold = None
    if a.gold_step:
        # a finer exhaustive search (every orientation of a grid of gold_step, best 8 distinct polished): the reference
        # both the exhaustive search at `step` and the bounded one are measured against (as_good_gold: score within
        # 0.5 of the finer search's or better)
        st = {}
        t0 = time.perf_counter()
        Ag, llg_, _, tg_ = fs.bounded_search(**dict(base, step_deg=a.gold_step), exhaustive=True,
                                             opts=fs.BoundedOptions(low_weight=a.low_weight), stats=st)
        sync(dev)
        fin = lambda A_, t_: fs.polish(clf, D["idx"], A_, t_, D["refs"], D["half"], a.res, sigma2=D["sigma2"], box=D["b"],
                                       low_weight=a.low_weight)[2].cpu()
        gold = dict(A=Ag, ll=fin(Ag, tg_), t=tg_, gap=st["gap"].cpu(), fin=fin)
        rec["gold"] = dict(step=a.gold_step, ms=round((time.perf_counter() - t0) / n * 1e3, 2), H=st["H"])
        if ex is not None:
            llx = fin(ex["A"], ex["t"])
            rec["exhaustive"]["as_good_gold"] = round(float((llx >= gold["ll"] - 0.5).float().mean()), 4)
            rec["exhaustive"]["as_good_gold_clear"] = round(float((llx >= gold["ll"] - 0.5)[gold["gap"] >= a.gap].float().mean()), 4)
            rec["exhaustive"]["within2_gold"] = round(float((ang(ex["A"].to(dev), gold["A"].to(dev), ops).cpu() <= a.deg).float().mean()), 4)
        log(f"[bench] gold (step {a.gold_step}): {rec['gold']}, exhaustive as good: {rec['exhaustive'].get('as_good_gold')}")
    for cfg in a.configs.split(";"):
        kw = {}
        if cfg and cfg != "default":
            for kv in cfg.split(","):
                k, v = kv.split("=")
                if ":" in v or isinstance(getattr(fs.BoundedOptions(), k), tuple):
                    kw[k] = tuple(float(x) if "." in x else int(x) for x in v.split(":"))
                else:
                    kw[k] = type(getattr(fs.BoundedOptions(), k))(v) if not isinstance(getattr(fs.BoundedOptions(), k), bool) \
                        else v in ("1", "true", "True")
        kw.setdefault("low_weight", a.low_weight)
        o = fs.BoundedOptions(**kw)
        best = None
        for _ in range(a.repeat):
            st = {}
            sync(dev)
            t0 = time.perf_counter()
            Ab, llb, llcb, tb = fs.bounded_search(**base, opts=o, stats=st)
            sync(dev)
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        r = dict(rec, cfg=cfg, opts={k: v for k, v in o.__dict__.items()}, ms=round(best / n * 1e3, 3),
                 stages={k: st[k] for k in ("proj", "prep", "screen", "refine")}, H_screen=st["H"], F_screen=st["F0"],
                 levels=st["levels"], survivors=st.get("survivors"))
        if gold is not None:
            ok_ = gold["fin"](Ab, tb) >= gold["ll"] - 0.5
            r.update(within2_gold=round(float((ang(Ab.to(dev), gold["A"].to(dev), ops).cpu() <= a.deg).float().mean()), 4),
                     as_good_gold=round(float(ok_.float().mean()), 4),
                     as_good_gold_clear=round(float(ok_[gold["gap"] >= a.gap].float().mean()), 4))
        if ex is not None:
            d = ang(Ab.to(dev), ex["A"].to(dev), ops).cpu()
            ds = (tb.to(dev) - ex["t"].to(dev)).norm(dim=1).cpu() / apix_w
            same = (d <= a.deg) & (ds <= a.px)
            good = (llb.cpu() >= ex["ll"].cpu() - 0.5)
            clear = (ex["gap"] >= a.gap).cpu()
            r.update(recall_clear=round(float(same[clear].float().mean()), 4), n_clear=int(clear.sum()),
                     recall_all=round(float(same.float().mean()), 4),
                     as_good_clear=round(float((same | good)[clear].float().mean()), 4),
                     as_good_all=round(float((same | good).float().mean()), 4),
                     better=round(float((llb.cpu() > ex["ll"].cpu() + 0.5).float().mean()), 4),
                     worse_clear=int((~(same | good) & clear).sum()),
                     dll_missed_median=round(float((ex["ll"].cpu() - llb.cpu())[~(same | good)].median()), 2)
                     if bool((~(same | good)).any()) else 0.0,
                     miss_deg_quartiles=[round(float(x), 1) for x in torch.quantile(d[~(same | good)], torch.tensor([0.25, 0.5, 0.75]))]
                     if bool((~(same | good)).any()) else [],
                     miss_dll_quartiles=[round(float(x), 1) for x in torch.quantile((ex["ll"].cpu() - llb.cpu())[~(same | good)], torch.tensor([0.25, 0.5, 0.75]))]
                     if bool((~(same | good)).any()) else [],
                     speedup_vs_exhaustive=round(rec["exhaustive"]["ms"] / (best / n * 1e3), 1))
            if "today" in rec:
                r["speedup_vs_today"] = round(rec["today"]["ms"] / (best / n * 1e3), 1)
        log(json.dumps(r))
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
