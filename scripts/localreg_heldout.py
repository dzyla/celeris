# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Held-out test of Refine3D's local regularisation and of DensityModify (records/benchmarks/localreg-heldout.md:
the protocol, fixed before any run). Refinement arms run as ordinary Refine3D jobs (inline, through
scripts/soft_insert_eval.py's `refine`, the start poses jittered per seed by its research hook) and are scored with its
`score` (the scorer of scripts/regression_guard.py), so the numbers compare with the development ones.

    python scripts/localreg_heldout.py dock CONFIG CASE        # the deposited model placed once, in the reference job's map
    python scripts/localreg_heldout.py run CONFIG CASE [--arms off on lr] [--seeds 0 1 2]
    python scripts/localreg_heldout.py score CONFIG CASE
    python scripts/localreg_heldout.py dminputs CONFIG CASE    # prints half1 half2 mask of the `on` arm, seed 0
    python scripts/localreg_heldout.py collect CONFIG --out record.json

CONFIG.json (machine-specific, not in the repository):

    {"work": "/path/work",
     "cases": [{"name": "c1", "id": "EMPIAR-xxxxx", "set": "heldout", "specimen": "membrane", "project": "/path/p",
                "inputs": {"particles": 13, "poses": 12, "reference": 12}, "sym": "C4", "settings": {},
                "model_in": "/path/5xxx.cif", "ref_job": 14, "mask_job": "14", "bands": ["3.6,2.8", "6,3.6"],
                "model": "", "flip": false}]}

`model` (a model already placed, development cases) skips `dock`; otherwise `dock` writes WORK/CASE/fit.cif and
dock.json. Arms: off = local_reg off and membrane off (the earlier defaults), on = the job's defaults,
lr = local_reg on with membrane off. Jobs are labelled lrh_<arm>_s<seed>; a finished job with the label is reused.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

ARMS = {"off": "local_reg=False,membrane=off", "on": "", "lr": "membrane=off"}
JITTER = (1.0, 0.5)             # deg, A per axis: scripts/soft_insert_eval.py's paired-seed start jitter
NOISE = 0.004                   # band-mean difference below which two runs do not differ (regression_guard.TOLERANCE)
SETTING_KEYS = ("sym", "local_reg", "membrane", "local_reg_mask_floor", "align_res_factor", "local_reg_window",
                "local_reg_kappa", "local_reg_power", "local_reg_rho_max", "local_reg_noise", "noise_groups", "pad",
                "n_iter", "mask", "marginalize", "subpixel", "ref_denmod", "particle_scale", "max_res_a")


def load(path, name=None):
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    for c in cfg["cases"]:
        c["_work"] = os.path.join(cfg["work"], c["name"])
        os.makedirs(c["_work"], exist_ok=True)
    if name is None:
        return cfg
    return cfg, next(c for c in cfg["cases"] if c["name"] == name)


def label(arm, seed):
    return f"lrh_{arm}_s{seed}"


def fit_path(case):
    return case.get("model") or os.path.join(case["_work"], "fit.cif")


def flipped(case):
    if case.get("model"):
        return bool(case.get("flip"))
    with open(os.path.join(case["_work"], "dock.json"), encoding="utf-8") as fh:
        return bool(json.load(fh)["flipped"])


def cmd_dock(a):
    import numpy as np
    import celeris as cel
    from celeris import modelfit, modelval
    from celeris.voltools import flip_hand
    _, case = load(a.config, a.case)
    prj = cel.open(case["project"])
    j = prj.job(int(case["ref_job"]))
    h1, h2, apix = j.half_maps()
    avg = 0.5 * (np.asarray(h1, np.float32) + np.asarray(h2, np.float32))
    res = float(j.summary.get("resolution_a") or 4.0)
    m = modelval.read_model(case["model_in"])
    m = modelval.subset(m, ~np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD")))
    t0 = time.time()
    fit = modelfit.fit_model(m, avg, apix, resolution_a=res, check_hand=True, log=lambda *x: None)
    flip = bool(fit.get("hand_flipped"))
    modelval.write_cif(os.path.join(case["_work"], "fit.cif"), fit["model"])
    v = np.asarray(flip_hand(avg)) if flip else avg
    sm = modelval.validate(v, fit["model"], apix, q=False, log=lambda *x: None)["summary"]
    out = dict(case=case["name"], ref_job=int(case["ref_job"]), ref_resolution_a=res, atoms=int(len(fit["model"].xyz)),
               cc=round(float(fit["cc"]), 4), cc_other_hand=fit.get("cc_other_hand"), flipped=flip,
               map_model_fsc05_a=sm.get("map_model_masked_0.5_a"), cc_model_mask=sm.get("cc_model_mask"),
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(case["_work"], "dock.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, default=float), flush=True)


def job_record(prj, lab):
    """What the job ran with and decided: settings from its job.json, the membrane check and box from its summary."""
    import soft_insert_eval as sie
    j = sie.job_by_label(prj, lab)
    if j is None:
        return None
    s = j.summary
    s = s() if callable(s) else s
    params = {}
    try:
        path = getattr(j, "path", None) or prj.store.job(int(j.id)).path
        with open(os.path.join(path, "job.json"), encoding="utf-8") as fh:
            params = json.load(fh).get("params") or {}
    except Exception as e:              # (the record is then without the settings; the run itself is unaffected)
        params = {"error": repr(e)[:200]}
    return dict(job=int(j.id), settings={k: params.get(k) for k in SETTING_KEYS if k in params},
                membrane=s.get("membrane"), box=s.get("box"), apix=s.get("apix"), start=s.get("start"),
                particles_used=s.get("particles_used"), resolution_a=s.get("resolution_a"),
                resolution_interp_a=s.get("resolution_interp_a"), seconds=s.get("seconds"),
                iterations=len(s.get("history") or []), warnings=s.get("warnings"))


def cmd_run(a):
    import celeris as cel
    import soft_insert_eval as sie
    from celeris import gpu
    _, case = load(a.config, a.case)
    out = os.path.join(case["_work"], "refine.jsonl")
    common = ",".join(f"{k}={v}" for k, v in (case.get("settings") or {}).items())
    ins = case["inputs"]
    for si, seed in enumerate(a.seeds):
        arms = a.arms[si % len(a.arms):] + a.arms[:si % len(a.arms)]     # the order rotates with the seed (disk cache)
        for arm in arms:
            lab = label(arm, seed)
            t0 = time.time()
            try:
                sie.cmd_refine(SimpleNamespace(project=case["project"], label=lab, particles=str(ins["particles"]),
                                               poses=str(ins.get("poses") or ""), reference=str(ins.get("reference") or ""),
                                               sym=case["sym"], common=common, set=ARMS[arm], frozen="",
                                               jitter=f"{JITTER[0]},{JITTER[1]},{seed}", work=case["_work"], out=out))
                row = dict(label=lab, arm=arm, seed=seed, ok=True, wall=round(time.time() - t0, 1),
                           **(job_record(cel.open(case["project"]), lab) or {}))
            except BaseException as e:      # a failed run is a result: recorded, the next one goes on
                if isinstance(e, KeyboardInterrupt):
                    raise
                traceback.print_exc()
                row = dict(label=lab, arm=arm, seed=seed, ok=False, error=repr(e)[:400])
            with open(os.path.join(case["_work"], "runs.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=float) + "\n")
            print("[lrh]", json.dumps(row, default=float), flush=True)
            gpu.empty_cache()


def cmd_score(a):
    import soft_insert_eval as sie
    _, case = load(a.config, a.case)
    labs = [label(arm, seed) for seed in a.seeds for arm in a.arms]
    sie.cmd_score(SimpleNamespace(project=case["project"], jobs=labs, model=fit_path(case), flip=flipped(case),
                                  mask_job=str(case["mask_job"]), bands=case["bands"],
                                  out=os.path.join(case["_work"], "scores.jsonl")))


def cmd_dminputs(a):
    import celeris as cel
    import soft_insert_eval as sie
    _, case = load(a.config, a.case)
    prj = cel.open(case["project"])
    j = sie.job_by_label(prj, label("on", 0))
    path = getattr(j, "path", None) or prj.store.job(int(j.id)).path
    n = f"j{int(j.id):03d}"
    print(*(os.path.join(path, "maps", f"{n}_{k}.mrc") for k in ("half1_unfil", "half2_unfil", "mask")))


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def metric_key(band):
    lo, hi = (float(x) for x in band.split(","))
    return f"mm_{lo:g}_{hi:g}"


def paired(on, off):
    """Paired differences on - off over the seeds both arms have: mean, sd (n - 1), the threshold max(NOISE, 2 SE)
    and the reading (improved / unchanged / worse)."""
    seeds = sorted(set(on) & set(off))
    d = [on[s] - off[s] for s in seeds]
    if not d:
        return None
    mean = statistics.fmean(d)
    sd = statistics.stdev(d) if len(d) > 1 else None
    thr = max(NOISE, 2 * sd / len(d) ** 0.5) if sd is not None else NOISE
    return dict(seeds=seeds, differences=[round(x, 4) for x in d], mean=round(mean, 4),
                sd=None if sd is None else round(sd, 4), threshold=round(thr, 4),
                reading="improved" if mean > thr else "worse" if mean < -thr else "unchanged")


def analyse(case):
    work = case["_work"]
    runs = {r["label"]: r for r in rows(os.path.join(work, "runs.jsonl"))}        # the last row of a label wins
    sc = {r["label"]: r for r in rows(os.path.join(work, "scores.jsonl"))}
    key, low = metric_key(case["bands"][0]), metric_key(case["bands"][1]) if len(case["bands"]) > 1 else None
    arms = {}
    for lab, r in runs.items():
        s = sc.get(lab, {})
        arms.setdefault(r["arm"], {})[r["seed"]] = dict(
            ok=r.get("ok"), error=r.get("error"), job=r.get("job"), band=s.get(key), low_band=s.get(low) if low else None,
            band_common_mask=s.get(key.replace("mm_", "cm_")), map_model_fsc05_a=s.get("mm_fsc05_a"),
            half_map_143_common_mask_a=s.get("half_cm_143_a"), resolution_a=r.get("resolution_a"),
            resolution_interp_a=r.get("resolution_interp_a"), seconds=r.get("seconds"), box=r.get("box"),
            iterations=r.get("iterations"), membrane=r.get("membrane"), settings=r.get("settings"),
            warnings=r.get("warnings"))
    out = dict(case=case["name"], id=case.get("id"), set=case.get("set"), specimen=case.get("specimen"),
               sym=case["sym"], bands=case["bands"], metric=key, settings=case.get("settings") or {}, arms=arms)
    val = lambda arm, k: {s: v[k] for s, v in arms.get(arm, {}).items() if v.get(k) is not None}      # noqa: E731
    for arm in arms:
        b, t, h = val(arm, "band"), val(arm, "seconds"), val(arm, "half_map_143_common_mask_a")
        out[f"{arm}_mean"] = round(statistics.fmean(b.values()), 4) if b else None
        out[f"{arm}_sd"] = round(statistics.stdev(b.values()), 4) if len(b) > 1 else None
        out[f"{arm}_seconds_median"] = statistics.median(t.values()) if t else None
        out[f"{arm}_half_map_a_mean"] = round(statistics.fmean(h.values()), 3) if h else None
    out["on_minus_off"] = paired(val("on", "band"), val("off", "band"))
    out["lr_minus_off"] = paired(val("lr", "band"), val("off", "band"))
    out["on_minus_lr"] = paired(val("on", "band"), val("lr", "band"))
    for name in ("dock.json", "denmod.json"):
        p = os.path.join(work, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                out[name[:-5]] = json.load(fh)
    return out


def verdict(cases):
    """The criteria of the protocol on the held-out cases' on - off readings."""
    r = [c["on_minus_off"] for c in cases if c.get("on_minus_off")]
    if not r:
        return None
    n = dict(improved=0, unchanged=0, worse=0)
    for x in r:
        n[x["reading"]] += 1
    med = statistics.median(x["mean"] for x in r)
    return dict(sets=len(r), **n, median_difference=round(med, 4),
                helps=bool(n["improved"] * 2 >= len(r) and n["worse"] == 0 and med > NOISE),
                no_harm=bool(n["worse"] == 0))


def cmd_collect(a):
    import hashlib
    import subprocess
    from public_record import public_arguments
    cfg = load(a.config)
    cases = [analyse(c) for c in cfg["cases"]]
    code = os.path.join(HERE, "..")
    try:
        commit = subprocess.run(["git", "-C", code, "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ""
    with open(os.path.abspath(__file__), "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    rec = dict(experiment="localreg-heldout", date=time.strftime("%Y-%m-%d"), arguments=public_arguments(a),
               commit=commit or cfg.get("commit"), script_sha256=sha, arms=ARMS, jitter_deg_a=list(JITTER),
               noise=NOISE, hardware=cfg.get("hardware"), notes=cfg.get("notes"),
               verdict_heldout=verdict([c for c in cases if c["set"] == "heldout"]),
               verdict_development=verdict([c for c in cases if c["set"] == "development"]), cases=cases)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, default=float)
        fh.write("\n")
    for c in cases:
        d = c.get("on_minus_off") or {}
        print(f"{c['id']:14s} {c['set']:12s} off {c.get('off_mean')} on {c.get('on_mean')} lr {c.get('lr_mean')} "
              f"diff {d.get('mean')} sd {d.get('sd')} {d.get('reading')}")
    print("held-out:", rec["verdict_heldout"])
    print("development:", rec["verdict_development"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dock", "run", "score", "dminputs", "collect"):
        p = sub.add_parser(name)
        p.add_argument("config")
        if name != "collect":
            p.add_argument("case")
        if name in ("run", "score"):
            p.add_argument("--arms", nargs="+", default=["off", "on", "lr"], choices=list(ARMS))
            p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
        if name == "collect":
            p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(dock=cmd_dock, run=cmd_run, score=cmd_score, dminputs=cmd_dminputs, collect=cmd_collect)[a.cmd](a)


if __name__ == "__main__":
    main()
