# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sub-tomogram averaging after tomo_chain_bench.py, every job timed: TomoExtract (bin 2) -> TomoRefine3D -> rounds of
TomoCtfRefine + TomoPolish -> TomoExtract (finer) -> TomoRefine3D, in the same project (a finished job with the same
type and inputs is reused). The final half maps' FSC is also measured in a given mask (--fsc-mask: e.g. RELION's
mask_fsc.mrc for the HIV tutorial), resampled onto the map's grid when the pixel size differs.

usage: python scripts/tomo_sta_bench.py PROJECT OUT.json --picks JOB --sym C6 --diameter 230 --reference map.mrc
           [--bin2 2,256,128] [--fine 1,384,192] [--rounds 2] [--sigma-tilt 10] [--dup 30] [--fsc-mask mask.mrc]
           [--final-local 400 --final-drop 0.2] [--coarse 6,96,48]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from celeris import tomojobs                                               # noqa: E402
from celeris.project import Project                                        # noqa: E402


def fsc_in_mask(job, mask_path: str) -> dict:
    """Corrected masked FSC of a refinement's unfiltered half maps in an external mask (resampled onto their grid)."""
    import torch

    from celeris import abinitio as ab
    from celeris import maputil
    from celeris.jobs import map_to_box
    h1, apix = maputil.read_mrc(job.find("half1_unfil.mrc"))
    h2, _ = maputil.read_mrc(job.find("half2_unfil.mrc"))
    m, mapix = maputil.read_mrc(mask_path)
    if abs(mapix - apix) > 1e-3 or m.shape != h1.shape:
        m = map_to_box(m, mapix, h1.shape[0], apix)
        m = m.cpu().numpy() if hasattr(m, "cpu") else np.asarray(m)
    m = np.clip(m, 0, 1).astype(np.float32)
    t = lambda x: torch.as_tensor(np.asarray(x, np.float32))
    fsc = ab.corrected_masked_fsc(t(h1), t(h2), t(m))
    fsc = np.asarray(fsc.cpu() if hasattr(fsc, "cpu") else fsc, np.float64)
    box_a = h1.shape[0] * apix
    k = maputil.fsc_crossing(fsc)
    return dict(resolution_a=round(float(maputil.resolution_from_fsc(fsc, box_a)), 3),
                resolution_interp_a=round(float(box_a / k), 3) if k > 0 else None, apix=apix, box=int(h1.shape[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("out")
    ap.add_argument("--picks", type=int, required=True)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--diameter", type=float, required=True)
    ap.add_argument("--reference", default="")
    ap.add_argument("--res-start", type=float, default=20.0)
    ap.add_argument("--bin2", default="2,256,128")
    ap.add_argument("--coarse", default="", help="bin,box,crop of a first coarse search (+-30 deg in 10 deg steps)")
    ap.add_argument("--fine", default="1,384,192", help="bin,box,crop of the later extractions ('' : stay at bin2)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--sigma-tilt", type=float, default=10.0)
    ap.add_argument("--dup", type=float, default=30.0)
    ap.add_argument("--fsc-mask", default="")
    ap.add_argument("--final-local", type=float, default=400.0)
    ap.add_argument("--final-drop", type=float, default=0.2)
    ap.add_argument("--max-dose", type=float, default=50.0)
    a = ap.parse_args()
    P = Project(a.project)
    reg = tomojobs.tomo_registry()
    out = json.load(open(a.out)) if os.path.isfile(a.out) else {}
    t_all = time.time()

    def step(key, kind, inputs, settings):
        if key in out and out[key].get("job"):
            return P.job(out[key]["job"])
        t0 = time.time()
        j = tomojobs.new_job(P, kind, inputs, settings, label=key)
        reg[kind].run(P, j)
        summ = P.summary_of(j.id)
        out[key] = dict(job=j.id, name=j.name, seconds=round(time.time() - t0, 1),
                        summary={k: summ.get(k) for k in ("particles", "resolution_solvent_mask_a", "resolution_a",
                                                         "resolution_interp_a", "tilts_fitted", "delta_abs_median_a",
                                                         "shift_median_a", "warp_rms_median_a", "seconds")
                                 if k in summ})
        if kind == "TomoRefine3D" and a.fsc_mask:
            try:
                out[key]["fsc_mask"] = fsc_in_mask(P.job(j.id), a.fsc_mask)
            except Exception as e:                       # noqa: BLE001
                out[key]["fsc_mask"] = dict(error=repr(e)[:200])
        print(key, json.dumps(out[key]), flush=True)
        json.dump(out, open(a.out, "w"), indent=1, default=str)
        return P.job(j.id)

    picks = a.picks
    ref_start = dict(reference_map=a.reference)
    if a.coarse:                                     # picks without in-plane angles (spheres): first a coarse search
        cb, cbox, ccrop = (float(x) for x in a.coarse.split(","))  # of +-3 steps of 10 deg (the C6 lattice's 60 deg
        ex = step("extract_coarse", "TomoExtract", dict(picks=picks),  # period covered by +-30)
                  dict(bin=cb, box=int(cbox), crop=int(ccrop), max_dose=a.max_dose, layout="series"))
        ref = step("refine_coarse", "TomoRefine3D", dict(stacks=ex.id),
                   dict(sym=a.sym, n_iter=6, res_start_a=max(a.res_start, 30.0), step_start_deg=10.0, n_local=3,
                        min_step_deg=2.0, diameter_a=a.diameter, sigma_tilt_deg=a.sigma_tilt, duplicate_distance_a=a.dup,
                        reference_map=a.reference))
        picks = ref.id
    b, box, crop = (float(x) for x in a.bin2.split(","))
    ex = step("extract_bin2", "TomoExtract", dict(picks=picks),
              dict(bin=b, box=int(box), crop=int(crop), max_dose=a.max_dose, layout="series"))
    ref = step("refine_bin2", "TomoRefine3D", dict(stacks=ex.id),
               dict(sym=a.sym, n_iter=12, res_start_a=a.res_start, min_step_deg=0.5, diameter_a=a.diameter,
                    sigma_tilt_deg=a.sigma_tilt, duplicate_distance_a=a.dup, reference_map=a.reference))
    fine = [float(x) for x in a.fine.split(",")] if a.fine else [b, box, crop]
    plans = [dict(n_iter=10, res_start_a=8.0, step_start_deg=1.0, min_step_deg=0.25, grid=1),
             dict(n_iter=8, res_start_a=6.0, step_start_deg=0.5, min_step_deg=0.2, grid=3)]
    for r in range(a.rounds):
        pl = plans[min(r, len(plans) - 1)]
        ct = step(f"ctfrefine_{r + 1}", "TomoCtfRefine", dict(stacks=ref.id), {})
        po = step(f"polish_{r + 1}", "TomoPolish", dict(stacks=ref.id, tilts=ct.id), dict(max_grid=pl["grid"]))
        ex = step(f"extract_{r + 1}", "TomoExtract", dict(picks=ref.id, tilts=po.id),
                  dict(bin=fine[0], box=int(fine[1]), crop=int(fine[2]), max_dose=a.max_dose, layout="series"))
        last = r == a.rounds - 1
        ref = step(f"refine_{r + 1}", "TomoRefine3D", dict(stacks=ex.id, reference=ref.id),
                   dict(sym=a.sym, n_iter=pl["n_iter"], res_start_a=pl["res_start_a"], step_start_deg=pl["step_start_deg"],
                        min_step_deg=pl["min_step_deg"], diameter_a=a.diameter, sigma_tilt_deg=a.sigma_tilt,
                        local_radius_a=a.final_local if last else 0.0, drop_frac=a.final_drop if last else 0.0))
    out["seconds_this_call"] = round(time.time() - t_all, 1)
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: (v.get("seconds"), v.get("summary", {}).get("resolution_solvent_mask_a"),
                          (v.get("fsc_mask") or {}).get("resolution_a")) for k, v in out.items() if isinstance(v, dict)}))


if __name__ == "__main__":
    main()
