# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ab initio benchmark on fixed particles: InitialModel variants, each followed by the same Refine3D from its map
alone and scored against a docked model.

    python scripts/abinitio_bench.py run CONFIG.json [--only NAME ...] [--arms particles,classes] [--seeds 0,1,2]
                                         [--tag v2] [--set key=value ...] [--env JSON] [--keep] [--gpu 0] [--chain]
    python scripts/abinitio_bench.py report CONFIG.json [--tag v2]
    python scripts/abinitio_bench.py score CONFIG.json NAME JOB      # one existing job, scored as a run is

CONFIG.json (machine-specific, not in the repository; the projects are those of scripts/regression_guard.py or
clones of them - jobs are added and, without --keep, deleted after scoring):

    {"results": "/path/abinitio_bench.jsonl",
     "cases": [{"name": "t20s", "project": "/path/p/t20s", "sym": "D7",
                "source": 4,            # the particles of the "particles" arm (an Extract, a Select ...)
                "classes": 9,           # the Class2D / Select of the "classes" arm (absent: the arm is skipped)
                "particles": 4,         # the particles of the Refine3D that follows
                "settings": {"pad": 2}, # that Refine3D's settings (the symmetry is added)
                "model": "/path/fit_t20s.cif",   # or "reference_map": "/path/map.mrc" (+ "diameter_a")
                "bands": ["3.5,3.0", "4.5,3.2"],
                "attainable": 0.6242}]} # the first band's map-model mean of a reference-started Refine3D (optional)

Per case, arm and seed: InitialModel (start = the arm, seed; --set adds InitialModel settings for a variant, named by
--tag) -> Refine3D of the case's particles with the InitialModel's map as the reference and no poses (a good map with
bad poses is not counted as a wrong basin) -> the map against the model as it is, mirrored and docked (ab initio
fixes neither the frame nor the hand; the best is kept, `frame` says which). A row of JSON per run is appended to `results`; runs already there are skipped, so
a stopped benchmark continues.

A run is counted correct when the map-model FSC 0.5 crossing is within 2 x the Refine3D's reported resolution (the
panel's rule). With `attainable`, `share` = the first band's map-model mean / attainable. Deposited
models only score: nothing here starts, selects or masks a run with them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
import traceback
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import regression_guard as rg  # noqa: E402

ARMS = ("particles", "classes")


def _summary(r) -> dict:
    s = r.summary
    return (s() if callable(s) else s) or {}


def _value(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def _score(case: dict, jid: int, out: str) -> dict:
    """Job jid's map against the case's model (or `reference_map`): the best of the map as it is, mirrored (both by
    soft_insert_eval.cmd_score, exact: a symmetric map can come out in the model's frame) and docked - the map moved
    by modelfit.fit_model's global search of the model in the map, either hand: an ab initio frame is arbitrary).
    `frame` says which. With `reference_map` (no model): the map moved onto that map (voltools.align_maps, either
    hand; interpolated, so its finest shells read a little low) and their FSC in a sphere."""
    import numpy as np
    import torch
    import celeris as cel
    import soft_insert_eval as sie
    from celeris import gpu, modelval
    from celeris.abinitio import fsc_maps, sphere_mask
    from celeris.maputil import read_mrc
    from celeris.voltools import align_maps, resample
    bands = [tuple(float(x) for x in b.split(",")) for b in case["bands"]]
    key = f"mm_{bands[0][0]:g}_{bands[0][1]:g}"
    cands = []
    if case.get("model"):
        for flip in (False, True):
            if os.path.exists(out):
                os.remove(out)
            sie.cmd_score(SimpleNamespace(project=case["project"], jobs=[str(jid)], model=case["model"], flip=flip,
                                          mask_job=str(jid), bands=case["bands"], out=out))
            with open(out, encoding="utf-8") as fh:
                sc = json.loads(fh.readline())
            os.remove(out)
            sc = {k: v for k, v in sc.items() if k not in ("job", "label")}
            sc["frame"] = "mirrored" if flip else "as is"
            cands.append(sc)
    j = cel.open(case["project"]).job(jid)
    h1, h2, apix = j.half_maps()
    h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
    avg = 0.5 * (h1 + h2)
    n = avg.shape[0]
    box_a = n * float(apix)
    dev = gpu.default()
    quiet = lambda *x: None  # noqa: E731
    if case.get("model"):               # the model docked into the map (modelfit's global search, either hand): exact
        from celeris import modelfit
        from celeris.voltools import flip_hand
        s_ = j.summary
        s_ = (s_() if callable(s_) else s_) or {}
        f = modelfit.fit_model(modelval.read_model(case["model"]), avg, float(apix),
                               resolution_a=float(s_.get("resolution_a") or 0) or 0.0, search="global", copies=1,
                               check_hand=True, log=quiet)
        if f["hand_flipped"]:
            def fl(v):
                w = flip_hand(v)
                return np.asarray(w.cpu() if hasattr(w, "cpu") else w, np.float32)
            avg, h1, h2 = fl(avg), fl(h1), fl(h2)
        c = modelval.validate(avg, f["model"], float(apix), h1, h2, q=False, log=quiet)["curves"]["map_model_masked"]
        sc = dict(frame="docked mirrored" if f["hand_flipped"] else "docked", dock_score=f.get("cc"))
    else:                               # the map moved onto the reference map (interpolated: finest shells read low)
        rv, rapix = read_mrc(case["reference_map"])
        ref, _ = resample(torch.as_tensor(rv, device=dev), rapix, float(apix), n)
        m = sphere_mask(n, float(case.get("diameter_a", 0.7 * box_a)) / 2 / float(apix), 4.0, dev)
        al = align_maps(avg, ref, float(apix), check_hand=True, mask=m, res_a=float(case.get("dock_res_a", 12.0)),
                        log=quiet)
        moved = al["aligned"]
        mv = torch.as_tensor(moved, device=dev) if not torch.is_tensor(moved) else moved.to(dev)
        c = fsc_maps(mv * m, ref * m).cpu().numpy()
        sc = dict(frame="docked mirrored" if al.get("flipped") else "docked", dock_score=round(float(al["score"]), 4))
    sc.update(apix=round(float(apix), 4), box=n, mm_fsc05_a=sie.crossing_a(c, box_a, 0.5))
    for lo, hi in bands:
        sc[f"mm_{lo:g}_{hi:g}"] = sie.band_mean(c, box_a, lo, hi)
    cands.append(sc)
    best = max(cands, key=lambda x: x.get(key) if x.get(key) == x.get(key) and x.get(key) is not None else -1)
    best = dict(best, metric=key, frames={x["frame"]: x.get(key) for x in cands})
    return best


def run_one(case: dict, arm: str, seed: int, tag: str, extra: dict, keep: bool, log, chain: bool = False) -> dict:
    import celeris as cel
    from celeris import gpu
    prj = cel.open(case["project"])
    label = f"abench_{tag}_{case['name']}_{arm}_s{seed}"
    src = case["source"] if arm == "particles" else case["classes"]
    t0 = time.time()
    im = prj.run("InitialModel", inline=True, label=label, class2d=src, sym=case["sym"], start=arm, seed=seed, **extra)
    t_im = time.time() - t0
    s = _summary(im)
    row = dict(initialmodel_s=round(t_im, 1), ab_resolution_a=s.get("resolution_solvent_mask_a") or s.get("resolution_a"),
               ab_particles=s.get("particles"), ab_warnings=len(s.get("warnings") or []), starts=s.get("starts"),
               class_check={k: v for k, v in (s.get("class_check") or {}).items() if isinstance(v, (int, float, str))}
               or None,
               start_check=s.get("start_check"), view_occupied=(s.get("view_coverage") or {}).get("occupied"))
    gpu.empty_cache()
    t0 = time.time()
    rf = prj.run("Refine3D", inline=True, label=label + "_rf", particles=case["particles"], reference=int(im.id),
                 sym=case["sym"], **case.get("settings", {}))
    row["refine_s"] = round(time.time() - t0, 1)
    rs = _summary(rf)
    row["resolution_a"] = rs.get("resolution_a")
    row["refine_warnings"] = len(rs.get("warnings") or [])
    out = os.path.join(os.path.dirname(os.path.abspath(case["_results"])), f".abench_{os.getpid()}.jsonl")
    row.update(_score(case, int(rf.id), out))
    x05, res = row.get("mm_fsc05_a"), row.get("resolution_a")
    row["correct"] = bool(x05 and res and x05 <= 2 * res)
    if case.get("attainable") and row.get(row["metric"]) is not None:
        row["share"] = round(row[row["metric"]] / case["attainable"], 3)
    gpu.empty_cache()
    if chain:                           # --chain: also the Refine3D that continues from the InitialModel's poses (and
        t0 = time.time()                # half maps), scored the same way: chain_* keys, paired with the map-alone row
        rc = prj.run("Refine3D", inline=True, label=label + "_chain", particles=int(im.id), sym=case["sym"],
                     **case.get("settings", {}))
        sc = _score(case, int(rc.id), out)
        row.update(chain_refine_s=round(time.time() - t0, 1), chain_resolution_a=_summary(rc).get("resolution_a"),
                   chain_mm_fsc05_a=sc.get("mm_fsc05_a"), chain_frame=sc.get("frame"),
                   **{f"chain_{k}": v for k, v in sc.items() if k.startswith("mm_")})
        gpu.empty_cache()
    if not keep:
        try:
            st = prj.store
            for d in st.delete_tree(int(im.id), confirm=len(st.descendants(int(im.id))) + 1):
                shutil.rmtree(d, ignore_errors=True)
        except Exception as e:      # (a kept job costs disk, not correctness)
            log(f"{label}: not deleted ({e!r})")
    return row


def rows_of(cfg: dict) -> list:
    if not os.path.exists(cfg["results"]):
        return []
    with open(cfg["results"], encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def cmd_run(a) -> int:
    with open(a.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    from celeris.cli import _hold_gpus
    _hold_gpus([int(a.gpu)], 1)
    extra = dict((kv.split("=", 1)[0], _value(kv.split("=", 1)[1])) for kv in a.set or [])
    if a.env:                           # engine values that are not job settings (sgd3d.overrides)
        os.environ["CELERIS_SGD"] = a.env
    extra_env = json.loads(os.environ.get("CELERIS_SGD") or "{}")      # (an inherited CELERIS_SGD is recorded too)
    resolved = dict(extra, **extra_env)
    done = {(r["case"], r["arm"], r["seed"], r["tag"]) for r in rows_of(cfg) if not r.get("error")}
    for r in rows_of(cfg):              # one tag = one configuration: a tag reused with other values would mix runs
        if r.get("tag") == a.tag and not r.get("error") and (r.get("settings") or {}) != resolved:
            raise SystemExit(f"tag {a.tag!r} already holds runs with settings {r.get('settings')}, not {resolved}: "
                             "choose another --tag")
    commit = rg.commit()
    bad = 0
    for case in cfg["cases"]:
        if a.only and case["name"] not in a.only:
            continue
        case["_results"] = cfg["results"]
        for arm in a.arms.split(","):
            if arm == "classes" and not case.get("classes"):
                continue
            for seed in (int(x) for x in a.seeds.split(",")):
                if (case["name"], arm, seed, a.tag) in done:
                    continue
                print(f"[abench] {case['name']} {arm} seed {seed} ({a.tag}, {commit})", flush=True)
                try:
                    row = run_one(case, arm, seed, a.tag, extra, a.keep, lambda *x: print("[abench]", *x, flush=True),
                                  chain=a.chain)
                except Exception as e:
                    traceback.print_exc()
                    row, bad = dict(error=repr(e)[:400]), 2
                row.update(case=case["name"], arm=arm, seed=seed, tag=a.tag, commit=commit, settings=resolved,
                           t=time.strftime("%Y-%m-%dT%H:%M:%S"))
                with open(cfg["results"], "a", encoding="utf-8") as fo:
                    fo.write(json.dumps(row, default=float) + "\n")
                print(f"[abench] {case['name']} {arm} seed {seed}: " + (row.get("error") or
                      f"correct {row['correct']}, {row['metric']} {row.get(row['metric'])} (share {row.get('share')}), "
                      f"map-model 0.5 at {row.get('mm_fsc05_a')} A, {row.get('resolution_a')} A, frame {row['frame']}, "
                      f"ab initio {row['initialmodel_s']} s"), flush=True)
    return bad


def cmd_report(a) -> int:
    with open(a.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    rows = [r for r in rows_of(cfg) if not a.tag or r.get("tag") == a.tag]
    groups = {}
    for r in rows:
        groups.setdefault((r["tag"], r["case"], r["arm"]), []).append(r)
    print(f"{'tag':10s} {'case':8s} {'arm':10s} correct/seeds  share (seeds)           map-model 0.5 A        ab initio s  warned  "
          "failed attempts")
    for (tag, case, arm), g in sorted(groups.items()):
        last = {}
        for r in g:                     # the latest attempt of each seed counts; every failed attempt is reported
            last[r["seed"]] = r
        ok = [r for _, r in sorted(last.items()) if not r.get("error")]
        print(f"{tag:10s} {case:8s} {arm:10s} {sum(r['correct'] for r in ok)}/{len(last)}            "
              f"{' '.join(str(r.get('share', '-')) for r in ok):23s} {' '.join(str(r.get('mm_fsc05_a')) for r in ok):22s} "
              f"{statistics.median([r['initialmodel_s'] for r in ok]) if ok else '-'!s:12s} "
              f"{sum(1 for r in ok if r['ab_warnings'])}       {sum(1 for r in g if r.get('error'))}")
    return 0


def cmd_score(a) -> int:
    """One existing job of a case's project scored as a run's Refine3D is (a check of the scorer)."""
    with open(a.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    case = next(c for c in cfg["cases"] if c["name"] == a.case)
    out = os.path.join(os.path.dirname(os.path.abspath(cfg["results"])), f".abench_{os.getpid()}.jsonl")
    print(json.dumps(_score(case, int(a.job), out), default=float))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("config")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--tag", default="v2", help="the variant's name in the results (default: the present defaults)")
    p.add_argument("--set", nargs="*", default=None, help="InitialModel settings of the variant, key=value (JSON values)")
    p.add_argument("--env", default="", help="CELERIS_SGD for the runs: a JSON object of sgd3d.RandomStart fields")
    p.add_argument("--keep", action="store_true", help="keep the jobs in the projects")
    p.add_argument("--gpu", default="0", help="the visible GPU to hold (CUDA_VISIBLE_DEVICES picks the card)")
    p.add_argument("--chain", action="store_true", help="also a Refine3D from the InitialModel's poses (chain_* keys)")
    p = sub.add_parser("score")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("job")
    p = sub.add_parser("report")
    p.add_argument("config")
    p.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    return dict(run=cmd_run, report=cmd_report, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
