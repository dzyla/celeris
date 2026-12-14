# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Diagnostic arms after tmv_route.py (why the earlier 2.06 A was not reached), each a queued job:
  leak:   a Reconstruct at the last refinement's poses with RANDOM half sets (segments of one filament in both halves,
          as InitialModel split them before 2026-11-07), then the same helical Refine3D from those poses / halves;
  optics: the even-aberration CtfRefine with its optics applied regardless of the held-out test (the earlier run's
          decision: in-sample gain below 0.1 %, applied), then Refine3D;
  pad2:   the last refinement again with padding 2.

    python tmv_arms.py ROOT --ctf C3 --last R6 --ewald-of R5 --ewald -1 --out arms.jsonl [--gpus 1]"""
import argparse
import json
import time

import celeris as cel

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--ctf", type=int, required=True, help="the CtfRefine the Ewald refinements took particles from")
ap.add_argument("--last", type=int, required=True, help="the last helical refinement (poses)")
ap.add_argument("--ewald-of", type=int, required=True, help="the first Ewald refinement (the optics CtfRefine's input)")
ap.add_argument("--ewald", default="-1")
ap.add_argument("--out", required=True)
ap.add_argument("--gpus", default="auto")
ap.add_argument("--arms", default="leak,optics,pad2")
ap.add_argument("--label", default="arm")
a = ap.parse_args()
prj = cel.open(a.root)
t0 = time.time()
PRE = "Helical refinement from C1 poses"


def rec(step, job, **extra):
    s = job.summary or {}
    d = dict(step=step, job=job.name, id=job.id, resolution_a=s.get("resolution_a"),
             resolution_interp_a=s.get("resolution_interp_a"), seconds=s.get("seconds"), wall_s=round(time.time() - t0))
    d.update(extra)
    with open(a.out, "a") as f:
        f.write(json.dumps(d, default=str) + "\n")
    print(json.dumps(d, default=str)[:600], flush=True)


def helix_of(j):
    h = (prj.job(j).summary or {}).get("helical") or {}
    return dict(helical_rise_a=float(h["rise_a"]), helical_twist_deg=float(h["twist_deg"]), helical_sym=h.get("sym", "C1"))


arms = a.arms.split(",")
if "leak" in arms:
    for halves in ("auto", "random"):
        r = prj.reconstruct(particles=a.ctf, poses=a.last, halves=halves, pad=1, ewald=a.ewald, gpus=a.gpus,
                            label=f"{a.label}_rec_{halves}", log=False)
        rec(f"reconstruct_{halves}", r, halves=halves)
    rl = prj.refine3d(particles=a.ctf, poses=r.id, preset=PRE, pad=1, ewald=a.ewald, gpus=a.gpus,
                      label=f"{a.label}_leak", log=False, **helix_of(a.last))
    rec("refine_random_halves", rl)
if "optics" in arms:
    c = prj.ctf_refine(refine=a.ewald_of, fit_spherical=True, fit_astig4=True, fit_tetrafoil=True,
                       optics_apply="threshold", optics_min_gain_pct=0.0, gpus=a.gpus, label=f"{a.label}_ctf_optics0",
                       log=False)
    rec("ctf_optics_applied", c)
    ro = prj.refine3d(particles=c, poses=a.ewald_of, preset=PRE, pad=1, ewald=a.ewald, gpus=a.gpus,
                      label=f"{a.label}_optics", log=False, **helix_of(a.ewald_of))
    rec("refine_optics_applied", ro)
if "pad2" in arms:
    rp = prj.refine3d(particles=a.ctf, poses=a.last, preset=PRE, pad=2, ewald=a.ewald, gpus=a.gpus,
                      label=f"{a.label}_pad2", log=False, **helix_of(a.last))
    rec("refine_pad2", rp)
print("ARMSDONE", round(time.time() - t0), flush=True)
