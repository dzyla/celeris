# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""LocalRefine settings compared on one focused region: time, focus-mask FSC, map-model FSC in the region against a
deposited model docked ONCE into the consensus. The numbers behind the LocalRefine presets (celeris/jobpresets.py,
docs/presets.md), as scripts/refine_presets_eval.py for Refine3D. Work on a copy of the project: it adds LocalRefine jobs.

    python scripts/localrefine_presets_eval.py --project P --consensus 77 --particles 55 --mask 92 --sym C1 \
        --model 6n4b.cif --band 4.5 3.6 --out cb1.jsonl \
        --arm "std:" --arm "dm:ref_denmod=true" --arm "hr:marginalize=4,particle_scale=true,ref_denmod=true"

An arm is label:key=value,... of LocalRefine settings (Python literals; ENV_<NAME>=<value> sets that environment
variable while its job is queued and run, its process inherits it). Each arm runs through the job queue (GPU ledger,
a process of its own, as from the dashboard) unless a LocalRefine with that label has finished, then is scored; one
JSON line per arm is appended to --out. --score-only scores finished jobs, starts none.

Scored per job: seconds (start to finish), the corrected FSC in the focus mask (0.143 and 0.5, interpolated; the job's
own curve) and its mean in the band; against the model (docked once into the consensus half-map average,
denmod_eval.dock, hand checked; written to --docked): map-model FSC of the job's half-map average in the focus mask x
the model's mask - FSC 0.5 (interpolated) and the mean in --band and in --band2. The consensus is scored the same way
(arm "consensus"). Judge by the model: the half-map FSC of density-modified references overstates.
"""
from __future__ import annotations

import argparse
import ast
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


def crossing_a(curve, box_a: float, thr: float) -> float:
    c = np.nan_to_num(np.asarray([np.nan if x is None else x for x in curve], np.float64), nan=0.0)
    return round(box_a / max(fsc_crossing(c, thr), 1e-6), 3)


def parse_arm(text: str):
    label, _, rest = text.partition(":")
    out = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        k, v = k.strip(), v.strip()
        if k.startswith("ENV_"):
            out[k] = v
            continue
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = {"true": True, "false": False}.get(v.lower(), v)
    return label.strip(), out


def docked_model(prj, a):
    if os.path.exists(a.docked):
        return modelval.read_model(a.docked)
    h1, h2, apix = prj.job(a.consensus).half_maps()
    m = dock(modelval.read_model(a.model), 0.5 * (h1 + h2), apix, log=print)
    modelval.write_cif(a.docked, m)
    print(f"[eval] model docked once into {a.consensus}: {a.docked}", flush=True)
    return m


def model_score(j, model, focus, bands) -> dict:
    import torch
    from celeris.abinitio import fsc_maps
    from celeris.jobs import map_to_box
    h1, h2, apix = j.half_maps()
    dev = gpu.default()
    n = focus.shape[0]
    avg = 0.5 * (h1 + h2)
    if avg.shape[0] != n:
        raise SystemExit(f"{j.name}: box {avg.shape[0]} vs the consensus {n}")
    avg = torch.as_tensor(avg, device=dev)
    region = torch.as_tensor(focus, device=dev) * modelval.model_mask(model, n, apix, (0.0, 0.0, 0.0), 3.0, dev=dev)
    mm = modelval.model_map(model, n, apix, dev=dev)
    f = fsc_maps(avg * region, mm * region).cpu().numpy()
    box_a = n * apix
    out = dict(mm_fsc05_a=crossing_a(f, box_a, 0.5))
    for i, b in enumerate(bands):
        out[f"mm_band{i + 1}"] = round(band_mean(f, box_a, *b), 4)
    del avg, region, mm
    gpu.empty_cache()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--consensus", type=int, required=True, help="the consensus refinement (poses and map)")
    ap.add_argument("--particles", default="", help="particle job (default: the consensus)")
    ap.add_argument("--mask", type=int, required=True, help="the focus MaskCreate job")
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--docked", required=True, help=".cif of the one fit (made here if missing)")
    ap.add_argument("--band", type=float, nargs=2, default=(4.5, 3.6))
    ap.add_argument("--band2", type=float, nargs=2, default=(8.0, 4.5))
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--common", default="", help="key=value,... set in every arm (an arm's own win)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(argv)
    prj = cel.open(a.project)
    from celeris.jobs import load_mask
    cons = prj.job(a.consensus)
    model = docked_model(prj, a)
    h1, _, apix = cons.half_maps()
    focus = load_mask(prj.store, a.mask, h1.shape[0], apix)
    bands = [tuple(a.band), tuple(a.band2)]
    common = parse_arm("x:" + a.common)[1]
    rows = []
    for text in ["consensus:"] + a.arm:
        label, st = parse_arm(text)
        if label == "consensus":
            row = dict(arm="consensus", job=cons.name, **model_score(cons, model, focus, bands))
        else:
            st = {**common, **st}
            env = {k[4:]: str(v) for k, v in st.items() if k.startswith("ENV_")}
            st = {k: v for k, v in st.items() if not k.startswith("ENV_")}
            have = prj.store.jobs("LocalRefine")
            have = have[(have["label"] == label) & (have["status"] == "finished")]
            if len(have):
                j = prj.job(int(have["id"].iloc[-1]))
            elif a.score_only:
                continue
            else:
                old = {k: os.environ.get(k) for k in env}
                os.environ.update(env)
                try:
                    j = prj.local_refine(particles=int(a.particles or a.consensus), poses=a.consensus, mask=a.mask,
                                         reference=a.consensus, sym=a.sym, label=label, log=False, **st)
                finally:
                    for k, v in old.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
            s = j.summary
            for _ in range(30):                     # the catalog says finished a moment before the summary is read
                if "fsc_box_a" in s:
                    break
                time.sleep(2)
                j = prj.job(j.id)
                s = j.summary
            box_a = s["fsc_box_a"]
            fsc = s["fsc_solvent"]
            row = dict(arm=label, job=j.name, settings=st, env=env, seconds=s.get("seconds"),
                       wall_seconds=s.get("wall_seconds"), resolution_a=s.get("resolution_a"),
                       fsc143_a=crossing_a(fsc, box_a, 0.143), fsc05_a=crossing_a(fsc, box_a, 0.5),
                       half_band=round(band_mean(np.nan_to_num(np.asarray(fsc, dtype=float)), box_a, *a.band), 4),
                       consensus_region_a=s.get("consensus_region_resolution_a"),
                       angle_change=s.get("angle_change_deg_median"), shift_change=s.get("shift_change_a_median"),
                       denmod_iters=len(s.get("ref_denmod") or []),
                       **model_score(j, model, focus, bands))
        rows.append(row)
        with open(a.out, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        print("RESULT " + json.dumps({k: v for k, v in row.items() if k != "settings"}, default=float), flush=True)
    print(f"\narm            job                              s     FSC0.143  half {a.band}  mm0.5   mm {a.band} "
          f"mm {a.band2}")
    for r in rows:
        print(f"{r['arm']:<14} {r['job'][:32]:<32} {r.get('seconds') or 0:6.0f}  {r.get('fsc143_a') or 0:6.3f}  "
              f"{r.get('half_band') or 0:7.4f}  {r['mm_fsc05_a']:6.3f}  {r['mm_band1']:.4f}  {r['mm_band2']:.4f}")


if __name__ == "__main__":
    main()
