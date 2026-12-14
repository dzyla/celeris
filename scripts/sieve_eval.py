# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The particle sieve (Sieve, celeris/sieve.py) judged by what a refinement of the kept set gives: the same Refine3D from
the same start (the input refinement's poses and half maps) on four sets - all particles, the sieve's kept set, a random
set of the same size and half counts, and MapScore's kept set - scored by resolution and by map-model FSC against a
deposited model (docked once into the input refinement's map, model mask; and docked into each arm's own map). Work on
a copy of the project: it adds Sieve, MapScore, Select and Refine3D jobs. Every job runs inline (in this process: one
CUDA context, as the cryosparc queue's Exclusive_Process GPUs need).

    python scripts/sieve_eval.py --project P --refine 24 --sym D2 --model 6cvm.cif --band 3.5 2.8 --out bg.jsonl \
        [--sieve remove_share=0.15,...] [--refine-settings n_iter=8,...] [--arms all,sieve,random,mapscore]

A job with an arm's label that has finished is reused. One JSON line per scored job is appended to --out (the input
refinement, the Sieve job's own map at fixed poses, then the arms) and printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import celeris as cel  # noqa: E402
from celeris import modelval  # noqa: E402
import refine_presets_eval as rpe  # noqa: E402
from refine_presets_eval import parse_arm, score, score_fixed, score_model  # noqa: E402

Q = lambda *a, **k: None  # noqa: E731


def fit_dock(m, target, apix, log=None, **k):
    """The model placed by FitModel's global search (both hands; a placement in the mirrored map mirrored back)."""
    from dataclasses import replace

    from celeris import modelfit
    r = modelfit.fit_model(m, target, apix, search="global", check_hand=True, log=lambda *x: None)
    print(f"[dock] fit_model cc {r['cc']:.3f} (other hand {r.get('cc_other_hand')}), flipped {r['hand_flipped']}",
          flush=True)
    out = r["model"]
    if r["hand_flipped"]:
        xyz = np.array(out.xyz, np.float64)
        xyz[:, 2] = 2 * (target.shape[0] // 2) * apix - xyz[:, 2]
        out = replace(out, xyz=xyz)
    return out


def finished(prj, typ: str, label: str):
    have = prj.store.jobs(typ)
    have = have[(have["label"] == label) & (have["status"] == "finished")]
    return prj.job(int(have["id"].iloc[-1])) if len(have) else None


def kv(text: str) -> dict:
    out = parse_arm("x:" + (text or ""))[2]
    for k, v in list(out.items()):
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v) if v.lstrip("-").isdigit() else float(v)
            except ValueError:
                pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--refine", required=True, help="the input refinement (its particles, poses, half maps)")
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--model", default="")
    ap.add_argument("--band", type=float, nargs=2, default=(3.5, 2.8))
    ap.add_argument("--sieve", default="", help="Sieve settings key=value,...")
    ap.add_argument("--sieve-label", default="eval")
    ap.add_argument("--tag", default="", help="suffix of the sieve-dependent labels (the sieve's kept set, its random "
                                             "set and their refinements) for a second sieve run in the same project")
    ap.add_argument("--mapscore", default="", help="MapScore settings key=value,...")
    ap.add_argument("--refine-settings", default="", help="Refine3D settings of every arm, key=value,...")
    ap.add_argument("--arms", default="all,sieve,random,mapscore")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dock", default="align", choices=("align", "fit"),
                    help="model docking: align (denmod_eval.dock: the model map aligned to the map) or fit "
                         "(modelfit.fit_model's global search, both hands: CB1, where align fails)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    prj = cel.open(a.project)
    st = prj.store
    rj = st.job(int(a.refine) if str(a.refine).isdigit() else a.refine)
    arms = [x.strip() for x in a.arms.split(",") if x.strip() in ("all", "sieve", "random", "mapscore")]   # "none": the sieve alone

    sj = finished(prj, "Sieve", a.sieve_label)
    if sj is None:
        sj = prj.run("Sieve", refine=rj.id, label=a.sieve_label, inline=True, log=print, **kv(a.sieve))
    ss = sj.summary
    print("[eval] sieve " + sj.name + ": " + json.dumps({k: ss.get(k) for k in (
        "particles", "particles_in", "chosen_round", "all_resolution_a", "kept_resolution_interp_a", "all_band_fsc",
        "kept_band_fsc", "all_cfar", "kept_cfar", "seconds")}, default=float), flush=True)
    for r in ss["rounds"]:
        print("[eval]   round " + json.dumps(r, default=float), flush=True)
    pj = st.job(sj._job.params["particles"])
    kept = st.table(sj._job, "particles").read(["uid", "half"])
    sets = {}
    if "sieve" in arms:
        j = finished(prj, "Select", "sieve_kept" + a.tag)
        sets["sieve"] = j.id if j else st.select(pj, kept["uid"], label="sieve_kept" + a.tag, note=f"kept by {sj.name}",
                                                inputs=(sj._job,)).id
    if "random" in arms:
        j = finished(prj, "Select", "random_same" + a.tag)
        if j is None:
            t = st.table(rj, "particles").read(["uid", "half"])
            rng = np.random.default_rng(a.seed)
            pick = []
            for h in (0, 1):
                k = int((kept["half"] == h).sum())
                pick.append(rng.choice(t["uid"][t["half"] == h], k, replace=False))
            j = st.select(pj, np.concatenate(pick), label="random_same" + a.tag,
                          note=f"random, the half counts of {sj.name}'s kept set")
        sets["random"] = j.id
    if "mapscore" in arms:
        j = finished(prj, "Select", "mapscore_kept")
        if j is None:
            from celeris import mapscore
            ms = finished(prj, "MapScore", "eval") or prj.run("MapScore", particles=rj.id, map=rj.id, label="eval",
                                                              inline=True, log=print, **kv(a.mapscore))
            j = mapscore.keep(st, ms.id, label="mapscore_kept")
        sets["mapscore"] = j.id
    if "all" in arms:
        sets["all"] = pj.id

    docked = None
    model = modelval.read_model(a.model) if a.model else None
    if model is not None and a.dock == "fit":
        rpe.dock = fit_dock
    if model is not None:
        path = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"docked_{os.path.basename(a.project)}_{rj.id}_{a.dock}.cif")
        if os.path.exists(path):
            docked = modelval.read_model(path)
        else:
            h1, h2, apix = prj.job(rj.id).half_maps()
            docked = rpe.dock(model, 0.5 * (h1 + h2), apix, log=print)
            modelval.write_cif(path, docked)

    def report(j, arm, extra=None):
        row = dict(arm=arm, **(extra or {}), **score(j, a.band))
        if model is not None:
            score_model(j, row, model, a.band)
            score_fixed(j, row, docked, "", a.band)
        with open(a.out, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        print("[eval] " + json.dumps({k: row.get(k) for k in (
            "arm", "job", "particles", "seconds", "fsc143_a", "fsc05_a", "half_band", "cfar", "mm_fsc05_a", "mm_band",
            "fx_mmm_fsc05_a", "fx_mmm_band", "resolution_a")}, default=float), flush=True)

    try:
        report(prj.job(rj.id), "input")
    except cel.api.NotAvailable as e:
        print(f"[eval] input not scored: {e}", flush=True)
    report(sj, "sieve_fixed_poses" + a.tag, dict(kept=int(ss["particles"]), of=int(ss["particles_in"])))
    rs = kv(a.refine_settings)
    for arm in arms:
        label = f"sv_{arm}" + (a.tag if arm in ("sieve", "random") else "")
        j = finished(prj, "Refine3D", label)
        if j is None:
            j = prj.run("Refine3D", particles=sets[arm], poses=rj.id, sym=a.sym, label=label, inline=True, log=print, **rs)
        report(j, arm + (a.tag if arm in ("sieve", "random") else ""), dict(particles_in=int(len(st.selected_uids(st.job(sets[arm]))))
                            if arm != "all" else {}))


if __name__ == "__main__":
    main()
