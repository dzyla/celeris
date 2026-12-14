# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""InitialModel from the particles on small / junk-heavy sets: development harness.

On a COPY of a project whose last InitialModel read a Select (an E2 session copy):

  run ROOT --tag T [--seeds 0 1] [--env JSON] [--kw JSON] [--refine]
        InitialModel (in this process, inline) on that Select with the session's symmetry, InitialModel settings
        **kw, CELERIS_SGD = env (sgd3d.RandomStart fields), label abr_<T>_s<seed>; with --refine a Refine3D from it on
        the same Select (Live's settings). Rows -> ROOT/abr.json.
  score ROOT [--tags T ...] [--refine-score]
        Every random start the IM saved (sgd_start_<k>.mrc, RandomStart.save_starts), its chosen start
        (sgd_start.mrc), its final map(s) (map.mrc, classNN_map.mrc) compared with the deposited EMDB map (both on the
        start's grid, aligned with voltools.align_maps, either hand, at SCORE_RES_A): NCC and FSC 0.5. With
        --refine-score the Refine3D maps scored as the panel scores them (map-model FSC 0.5).
  jobs ROOT JOB...  the same map scores for existing InitialModel jobs (calibration).

The truth is a reference here (development only): a start is "right" when its NCC with the deposited map is far above
the wrong starts' (calibrated on the E2 copies' known-right / known-wrong InitialModels)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

SCORE_RES_A = 15.0


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else dict(rows=[])


def _save(path, res):
    tmp = path + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, path)


def _session(root):
    """(project, InitialModel input job, Refine3D particles job, sym): ROOT/abr_case.json when there (held-out cases:
    im_input, particles, sym, cfg), else the session's last InitialModel and its Select (both)."""
    import celeris as cel
    prj = cel.open(root)
    prj.review_gate = False
    f = os.path.join(root, "abr_case.json")
    if os.path.exists(f):
        c = json.load(open(f))
        return prj, prj.job(int(c["im_input"])), prj.job(int(c.get("particles") or c["im_input"])), str(c["sym"])
    ims = prj.jobs(type="InitialModel")
    ims = ims[~ims.label.astype(str).str.startswith(("abr_", "abstart_", "abjudge_"))] if "label" in ims else ims
    last = prj.job(int(ims.id.max()))
    sel = prj.job(int(last.params.get("select") or last.params.get("class2d")))
    return prj, sel, sel, str(last.params.get("sym") or "C1")


def cmd_run(a):
    prj, sel, parts, sym = _session(a.root)
    out = os.path.join(a.root, "abr.json")
    res = _load(out)
    env = json.loads(a.env) if a.env else {}
    kw = json.loads(a.kw) if a.kw else {}
    ctl = dict(gpus=a.gpus) if a.gpus else {}
    for kv in a.setenv:                                 # (e.g. CELERIS_STORE_MEM_GB=6 under a host memory cap)
        k_, v_ = kv.split("=", 1)
        os.environ[k_] = v_
    for seed in a.seeds:
        if any(r.get("tag") == a.tag and r.get("seed") == seed and "im" in r for r in res["rows"]):
            continue
        if env:
            os.environ["CELERIS_SGD"] = json.dumps(env)
        else:
            os.environ.pop("CELERIS_SGD", None)
        t0 = time.time()
        r = dict(tag=a.tag, seed=seed, env=env, kw=kw, selection=sel.id, sym=sym)
        try:
            im = prj.initial_model(class2d=sel, sym=sym, seed=seed, label=f"abr_{a.tag}_s{seed}", log=False,
                                   inline=True, **ctl, **kw)
            r.update(im=im.id, im_seconds=round(time.time() - t0),
                     starts=(im.summary.get("starts") if isinstance(im.summary, dict) else None),
                     start_check=(im.summary.get("start_check") if isinstance(im.summary, dict) else None))
            if a.refine:
                os.environ.pop("CELERIS_SGD", None)
                t1 = time.time()
                rf = prj.refine3d(particles=parts, poses=im, sym=sym, label=f"abr_{a.tag}_s{seed}", log=False,
                                  inline=True, **ctl)
                r.update(refine=rf.id, refine_seconds=round(time.time() - t1))
        except Exception as e:                                  # noqa: BLE001 - recorded, the next seed runs
            import traceback
            r.update(error=f"{type(e).__name__}: {e}"[:300], tb=traceback.format_exc()[-1500:])
        os.environ.pop("CELERIS_SGD", None)
        print(json.dumps({k: v for k, v in r.items() if k != "tb"}, default=str), flush=True)
        res = _load(out)
        res["rows"].append(r)
        _save(out, res)


def cmd_refine(a):
    """Refine3D (its own process: the InitialModel's memory is gone) for every row of --tag with an InitialModel and
    no Refine3D yet."""
    prj, sel, parts, sym = _session(a.root)
    out = os.path.join(a.root, "abr.json")
    ctl = dict(gpus=a.gpus) if a.gpus else {}
    for kv in a.setenv:
        k_, v_ = kv.split("=", 1)
        os.environ[k_] = v_
    os.environ.pop("CELERIS_SGD", None)
    res = _load(out)
    for i, r in enumerate(res["rows"]):
        if r.get("tag") != a.tag or "im" not in r or r.get("refine") or r.get("refine_error"):
            continue
        t1 = time.time()
        try:
            rf = prj.refine3d(particles=parts, poses=prj.job(int(r["im"])), sym=sym, label=f"abr_{a.tag}_s{r['seed']}",
                              log=False, inline=True, **ctl)
            upd = dict(refine=rf.id, refine_seconds=round(time.time() - t1))
        except Exception as e:                                  # noqa: BLE001
            upd = dict(refine_error=f"{type(e).__name__}: {e}"[:300])
        print(r["tag"], r["seed"], upd, flush=True)
        res = _load(out)
        res["rows"][i].update(upd)
        _save(out, res)


def _truth(root):
    cf = os.path.join(root, "abr_case.json")
    cfg = (dict(json.load(open(cf))["cfg"]) if os.path.exists(cf) else
           dict(json.load(open(os.path.join(root, "e2e_live.json")))["config"]))
    if os.environ.get("ABR_MODEL_DIR"):                 # (a copy on another machine: its models folder)
        cfg["model_dir"] = os.environ["ABR_MODEL_DIR"]
    if cfg.get("truth_map"):
        return cfg["truth_map"], cfg
    if not cfg.get("map"):                              # (held-out cases: a scoring model, no map)
        return None, cfg
    f = glob.glob(os.path.join(cfg["model_dir"], f"emd_{cfg['map']}.mrc"))
    if not f:
        f = glob.glob(os.path.join(cfg["model_dir"], "emd_*.mrc"))
    return (f[0] if f else None), cfg


_TRUTH = {}


def map_score(path, truth_path):
    """NCC (SCORE_RES_A, after alignment, either hand) and FSC 0.5 (A) of a map against the deposited map put on its
    grid."""
    import numpy as np
    import torch
    from celeris.jobs import map_to_box
    from celeris.maputil import read_mrc
    from celeris.voltools import align_maps
    v, apix = read_mrc(path)
    key = (truth_path, v.shape[0], round(float(apix), 4))
    if key not in _TRUTH:
        m0, a0 = read_mrc(truth_path)
        _TRUTH[key] = map_to_box(m0, a0, v.shape[0], float(apix)).numpy()
    ref = _TRUTH[key]
    r = align_maps(np.asarray(v, np.float32), ref, float(apix), check_hand=True, res_a=SCORE_RES_A, log=lambda *x: None)
    fsc = np.asarray(r.get("fsc") if r.get("fsc") is not None else [], float)
    n = v.shape[0]
    f05 = None
    if len(fsc) > 2:
        below = [k for k in range(1, len(fsc)) if fsc[k] < 0.5]
        f05 = round(n * float(apix) / below[0], 2) if below else round(2 * float(apix), 2)
    return dict(ncc=round(float(r["score"]), 4), fsc05_a=f05, flipped=bool(r.get("flipped")))


def _score_im_dir(d, truth):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "**", "*.mrc"), recursive=True)):
        b = re.sub(r"^j\d+_", "", os.path.basename(f))
        if b.startswith("sgd_start") or b in ("map.mrc", "from_classes.mrc") or (b.startswith("class") and
                                                                              b.endswith("_map.mrc")):
            if b in out:
                continue
            try:
                out[b] = map_score(f, truth)
            except Exception as e:                              # noqa: BLE001
                out[b] = dict(error=f"{type(e).__name__}: {e}"[:200])
    return out


def cmd_score(a):
    import celeris as cel
    out = os.path.join(a.root, "abr.json")
    res = _load(out)
    truth, cfg = _truth(a.root)
    prj = cel.open(a.root)
    for r in res["rows"]:
        if "im" not in r or (a.tags and r["tag"] not in a.tags):
            continue
        if not r.get("maps") or a.again:
            t0 = time.time()
            r["maps"] = _score_im_dir(prj.job(int(r["im"])).path, truth) if truth else {}
            print(r["tag"], r["seed"], f"{time.time() - t0:.0f}s",
                  {k: v.get("ncc") for k, v in r["maps"].items()}, flush=True)
            _save(out, res)
    if a.refine_score:
        import panel_run as pr
        b = pr.PanelBench(cfg, a.root, os.path.join(a.root, "abr_bench.json"))
        want = [r for r in res["rows"] if r.get("refine") and not r.get("refine_score")
                and (not a.tags or r["tag"] in a.tags)]
        ids = [j for r in want for j in (r["im"], r["refine"])]
        if ids:
            sc = {int(x["job"]): x for x in b.score_jobs(ids)["rows"]}
            for r in want:
                for k in ("im", "refine"):
                    x = sc.get(int(r[k]))
                    if x:
                        r[k + "_score"] = {q: x.get(q) for q in ("resolution_a", "mm_fsc05_a", "cc_mask",
                                                                 "hand_mirrored")}
            _save(out, res)


def cmd_jobs(a):
    import celeris as cel
    truth, _ = _truth(a.root)
    prj = cel.open(a.root)
    out = os.path.join(a.root, "abr_calib.json")
    res = _load(out)
    res.setdefault("jobs", {})
    for j in a.jobs:
        job = prj.job(int(j))
        res["jobs"][str(j)] = dict(label=job.label if hasattr(job, "label") else "", maps=_score_im_dir(job.path, truth))
        print(j, {k: v.get("ncc") for k, v in res["jobs"][str(j)]["maps"].items()}, flush=True)
        _save(out, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run")
    p.add_argument("root")
    p.add_argument("--tag", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--env", default="")
    p.add_argument("--kw", default="")
    p.add_argument("--refine", action="store_true")
    p.add_argument("--gpus", default="")
    p.add_argument("--setenv", nargs="*", default=[])
    p = sp.add_parser("runrefine")
    p.add_argument("root")
    p.add_argument("--tag", required=True)
    p.add_argument("--gpus", default="")
    p.add_argument("--setenv", nargs="*", default=[])
    p = sp.add_parser("score")
    p.add_argument("root")
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--refine-score", action="store_true")
    p.add_argument("--again", action="store_true")
    p = sp.add_parser("jobs")
    p.add_argument("root")
    p.add_argument("jobs", nargs="+")
    a = ap.parse_args()
    hold = None
    if os.environ.get("ABR_HOLD_UUID"):                  # (the whole process under the ledger ticket of its one GPU)
        from celeris import gpulock
        hold = gpulock.process_hold(uuids=[os.environ["ABR_HOLD_UUID"]], label=f"abinitio_robust_dev {a.cmd}")
    dict(run=cmd_run, runrefine=cmd_refine, score=cmd_score, jobs=cmd_jobs)[a.cmd](a)


if __name__ == "__main__":
    main()
