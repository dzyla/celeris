# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D settings compared on one set of particles: time, half-map FSC, map-model FSC against a deposited model.
The numbers behind the Refine3D presets (celeris/jobpresets.py, docs/guide-spa.md). Work on a copy of the project: it
adds Refine3D jobs.

    python scripts/refine_presets_eval.py --project P --particles 24 --poses 23 --sym D2 \
        --model 6cvm.cif --band 3.5 2.8 --out bgal.jsonl \
        --arm "Standard:preset=Standard" --arm "dm:ref_denmod=true,marginalize=4"

An arm is label:key=value,... with preset=<name> and / or Refine3D settings. Each arm runs through the job queue (GPU
ledger, a process of its own, as from the dashboard) unless a job with that label has finished, then is scored; one
JSON line per arm is appended to --out and a line printed. --score-only scores finished jobs, starts none.

Scored per job: `seconds` (start to finish; a shared GPU inflates it), corrected masked FSC 0.143 and 0.5 (interpolated:
the shell-quantised number moves by whole shells), mean half-map FSC in the band, unmasked FSC 0.143, cFAR, the FSC set's
tight / loose / spherical resolutions, the final solvent mask's volume (mask_a3) and each iteration's dynamic mask
(mask_history: volume and how it was made, refine_particles' history), and against
the model (docked into the half-map average of this very job, hand checked, scale refined - denmod_eval.dock; model
mask): map-model FSC 0.5 (interpolated), its mean in the band, and the one expected from the half maps' FSC. Judge by
the model: the half-map FSC of density-modified references overstates.

A matched comparison: --docked FILE with
--dock-into JOB docks the model ONCE into that job's half-map average (a job that is not an arm) and scores every arm
against the same fit - fx_mm_* in --mask (a common solvent mask) and fx_mmm_* in the fixed fit's model mask - instead
of a docking per job; --relion scores each arm's unfiltered half maps with relion_postprocess (--mask, auto B-factor,
no MTF): rln_res_a (its reported resolution), rln_interp_a (the interpolated crossing of its corrected curve),
rln_band / rln_unmasked_band (means of its corrected / unmasked curves in the band). An arm's key ENV_<NAME>=<value>
sets that environment variable while its job is queued and run (its process inherits it), e.g.
ENV_CELERIS_MARG_LEGACY=1; --skip-dock leaves out the per-job docking.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import celeris as cel  # noqa: E402
from celeris import gpu, modelval  # noqa: E402
from celeris.maputil import fsc_crossing  # noqa: E402
from denmod_eval import band_mean, dock  # noqa: E402


def parse_arm(text: str):
    label, _, rest = text.partition(":")
    out, preset = {}, None
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        k, v = k.strip(), v.strip()
        if k == "preset":
            preset = v
        else:
            out[k] = v
    return label.strip(), preset, out


def crossing_a(curve, box_a: float, thr: float) -> float:
    return round(box_a / max(fsc_crossing(np.asarray(curve), thr), 1e-6), 3)


def score(j, band) -> dict:
    s = j.summary
    for _ in range(30):                 # a job's final summary can land just after its status says finished
        if "box" in s:
            break
        time.sleep(1)
        s = j.summary
    f = j.fsc().curves
    box_a = s["box"] * s["apix"]
    curve = f["corrected"].to_numpy()
    d = s.get("directional_fsc") or {}
    return dict(job=j.name, seconds=s.get("seconds"), resolution_a=s.get("resolution_a"),
                resolution_unmasked_a=s.get("resolution_unmasked_a"), particles=s.get("particles_used"),
                fsc143_a=crossing_a(curve, box_a, 0.143), fsc05_a=crossing_a(curve, box_a, 0.5),
                half_band=round(band_mean(curve, box_a, *band), 4), cfar=d.get("cfar"), box=s["box"], apix=s["apix"],
                warnings=s.get("warnings"), b_factor=(s.get("sharpened") or {}).get("b_factor"), start=s.get("start"),
                iterations=len(s.get("history") or []),
                **{k: s.get(k) for k in ("resolution_tight_a", "resolution_loose_a", "resolution_spherical_a")},
                mask_a3=_mask_a3(j), mask_history=[(h.get("mask") or [None])[0] for h in (s.get("history") or [])])


def _mask_a3(j):
    """The job's final solvent mask's volume (sum of its values, A^3); None without one."""
    try:
        m, apix = j.mask()
        return round(float(np.asarray(m, dtype=np.float64).sum()) * apix ** 3)
    except Exception:                       # noqa: BLE001 - no mask written
        return None


def score_model(j, row: dict, model, band):
    h1, h2, apix = j.half_maps()
    avg = 0.5 * (h1 + h2)
    docked = dock(model, avg, apix, log=lambda *a: None)
    r = modelval.validate(avg, docked, apix, h1, h2, q=False, log=lambda *a: None)
    c, box_a = r["curves"], r["box_a"]
    # (no work half given: validate writes half1_masked / half2_masked, not work / free; older reports: work / free)
    free, work = c.get("free_masked", c.get("half2_masked")), c.get("work_masked", c.get("half1_masked"))
    row.update(mm_fsc05_a=crossing_a(c["map_model_masked"], box_a, 0.5),
               mm_band=round(band_mean(c["map_model_masked"], box_a, *band), 4),
               mm_expected_band=round(band_mean(c["expected_map_model"], box_a, *band), 4),
               half_masked_band=round(band_mean(c["half_maps_masked"], box_a, *band), 4),
               free_band=round(band_mean(free, box_a, *band), 4),
               work_band=round(band_mean(work, box_a, *band), 4),
               cc_model_mask=r["summary"]["cc_model_mask"])
    del r
    gpu.empty_cache()
    return row


def fixed_fit(prj, a, model):
    """The model docked once (--dock-into's half-map average), written to / read from --docked."""
    if os.path.exists(a.docked):
        return modelval.read_model(a.docked)
    if not a.dock_into:
        raise SystemExit("--docked does not exist: give --dock-into JOB to make it")
    ref = prj.job(int(a.dock_into) if str(a.dock_into).isdigit() else a.dock_into)
    h1, h2, apix = ref.half_maps()
    docked = dock(model, 0.5 * (h1 + h2), apix, log=print)
    modelval.write_cif(a.docked, docked)
    print(f"[eval] model docked once into {ref.name}: {a.docked}", flush=True)
    return docked


def score_fixed(j, row: dict, docked, mask_path: str, band):
    """Map-model FSC of the arm's half-map average against the one fixed fit, in the common mask and in its model mask."""
    import torch
    from celeris.abinitio import fsc_maps
    from celeris.maputil import read_mrc
    h1, h2, apix = j.half_maps()
    dev = gpu.default()
    n = h1.shape[0]
    box_a = n * apix
    avg = torch.as_tensor(0.5 * (h1 + h2), device=dev)
    mm = modelval.model_map(docked, n, apix, dev=dev)
    masks = dict(mmm=modelval.model_mask(docked, n, apix, (0.0, 0.0, 0.0), 3.0, dev=dev))
    if mask_path:
        masks["mm"] = torch.as_tensor(read_mrc(mask_path)[0], device=dev)
    for k, m in masks.items():
        f = fsc_maps(avg * m, mm * m).cpu().numpy()
        row[f"fx_{k}_fsc05_a"] = crossing_a(f, box_a, 0.5)
        row[f"fx_{k}_band"] = round(band_mean(f, box_a, *band), 4)
    del avg, mm, masks
    gpu.empty_cache()
    return row


def score_relion(j, row: dict, mask_path: str, band, workdir: str):
    """relion_postprocess (auto B-factor from 10 A, no MTF) of the arm's unfiltered half maps in the common mask."""
    import subprocess
    from celeris.maputil import resolution_interpolated
    from celeris.star import read_star
    h1, h2 = j._map_file("half1"), j._map_file("half2")
    os.makedirs(workdir, exist_ok=True)
    out = os.path.join(workdir, f"pp_{j.name}")
    if not os.path.exists(out + ".star"):
        subprocess.run(["relion_postprocess", "--i", h1, "--i2", h2, "--mask", mask_path, "--o", out, "--auto_bfac",
                        "--autob_lowres", "10"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for x in (out + ".mrc", out + "_masked.mrc"):          # the curves are the result; the maps are 2 x box^3
            if os.path.exists(x):
                os.remove(x)
    b = read_star(out + ".star")
    f = b["fsc"]
    corr = f["rlnFourierShellCorrelationCorrected"].to_numpy(float)
    unm = f["rlnFourierShellCorrelationUnmaskedMaps"].to_numpy(float)
    box_a = float(f["rlnAngstromResolution"].to_numpy(float)[1])
    row.update(rln_res_a=round(float(np.asarray(b["general"]["rlnFinalResolution"])[0]), 3),
               rln_interp_a=round(resolution_interpolated(corr, box_a), 3),
               rln_band=round(band_mean(corr, box_a, *band), 4), rln_unmasked_band=round(band_mean(unm, box_a, *band), 4),
               rln_bfactor=round(float(np.asarray(b["general"]["rlnBfactorUsedForSharpening"])[0]), 1))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--particles", required=True)
    ap.add_argument("--poses", default="")
    ap.add_argument("--reference", default="")
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--model", default="", help=".cif / .pdb of the deposited model")
    ap.add_argument("--band", type=float, nargs=2, default=(3.5, 2.8), help="low and high resolution (A) of the means")
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--common", default="", help="key=value,... set in every arm (an arm's own win)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--docked", default="", help="the one fixed fit of --model (.cif; made with --dock-into if missing)")
    ap.add_argument("--dock-into", default="", help="the job (not an arm) whose half-map average the fixed fit docks into")
    ap.add_argument("--mask", default="", help="common mask (.mrc) for --relion and the fixed map-model FSC")
    ap.add_argument("--relion", action="store_true", help="relion_postprocess every arm's half maps (needs --mask)")
    ap.add_argument("--skip-dock", action="store_true", help="no per-job docking (the fixed fit only)")
    ap.add_argument("--inline", action="store_true", help="run each arm in this process (api inline=True), not through "
                                                          "the queue: e.g. on GPUs in exclusive-process mode, where a "
                                                          "job's own process could not open the GPU this one scores on")
    a = ap.parse_args(argv)
    prj = cel.open(a.project)
    model = modelval.read_model(a.model) if a.model else None
    docked = fixed_fit(prj, a, model) if (a.docked and model is not None) else None
    common = parse_arm("x:" + a.common)[2]
    num = lambda v: int(v) if str(v).isdigit() else v
    for text in a.arm:
        label, preset, st = parse_arm(text)
        st = {**common, **st}
        env = {k[4:]: v for k, v in st.items() if k.startswith("ENV_")}
        st = {k: v for k, v in st.items() if not k.startswith("ENV_")}
        old_env = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        have = prj.store.jobs("Refine3D")
        have = have[(have["label"] == label) & (have["status"] == "finished")]
        if len(have):
            j = prj.job(int(have["id"].iloc[-1]))
        elif a.score_only:
            continue
        else:
            kw = dict(particles=num(a.particles), sym=a.sym, label=label, log=False)
            if a.poses:
                kw["poses"] = num(a.poses)
            if a.reference:
                kw["reference"] = num(a.reference)
            if preset:
                kw["preset"] = preset
            if a.inline:
                kw["inline"] = True
            j = prj.refine3d(**kw, **st)
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        row = dict(arm=label, preset=preset, settings=st, env=env, **score(j, a.band))
        if model is not None and not a.skip_dock:
            score_model(j, row, model, a.band)
        if docked is not None:
            score_fixed(j, row, docked, a.mask, a.band)
        if a.relion:
            score_relion(j, row, a.mask, a.band, os.path.join(os.path.dirname(os.path.abspath(a.out)), "relion_pp"))
        s_ = j.summary
        row.update(resolution_rule=s_.get("resolution_rule"), resolution_interp_a=s_.get("resolution_interp_a"),
                   marginalization=[h.get("marginalization") for h in (s_.get("history") or [])][-1:])
        with open(a.out, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        print(json.dumps({k: row.get(k) for k in ("arm", "job", "seconds", "fsc143_a", "fsc05_a", "half_band", "mm_fsc05_a",
                                                  "mm_band", "fx_mm_band", "fx_mmm_band", "fx_mm_fsc05_a", "rln_res_a",
                                                  "rln_interp_a", "rln_band", "rln_unmasked_band", "cfar",
                                                  "resolution_unmasked_a")},
                         default=float), flush=True)


if __name__ == "__main__":
    main()
