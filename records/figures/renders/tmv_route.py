# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TMV high-resolution route (docs/guide-helical.md "High resolution") on a copy of a project that holds the binned
helical refinement: re-extract unbinned, helical Refine3D from the binned poses, CtfRefine (wide) -> Refine3D x 3,
then Ewald (the sign the CtfRefine's ewald_check measured) and a CtfRefine with the even aberrations / fitted optics,
then Refine3D with Ewald again. Queued jobs (GPU ledger); each step's numbers appended to --out (JSON lines).

    python tmv_route.py ROOT --picks 3 --start 36 --out route.jsonl [--gpus 1] [--pad 1]
"""
import argparse
import json
import time

import celeris as cel

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--picks", type=int, required=True)
ap.add_argument("--start", type=int, required=True, help="the binned helical Refine3D")
ap.add_argument("--out", required=True)
ap.add_argument("--gpus", default="auto")
ap.add_argument("--pad", type=int, default=1)
ap.add_argument("--label", default="hr")
a = ap.parse_args()

prj = cel.open(a.root)
t0 = time.time()
PRE = "Helical refinement from C1 poses"


def rec(step, job, **extra):
    s = job.summary or {}
    h = s.get("helical") or {}
    d = dict(step=step, job=job.name, id=job.id, resolution_a=s.get("resolution_a"),
             resolution_interp_a=s.get("resolution_interp_a"), particles_used=s.get("particles_used"),
             duplicates_removed=s.get("duplicates_removed"), seconds=s.get("seconds"),
             rise_a=h.get("rise_a"), twist_deg=h.get("twist_deg"), ewald=s.get("ewald"),
             wall_s=round(time.time() - t0))
    for k in ("median_abs_ddf_a", "ddf_median_abs_a", "optics", "optics_applied", "optics_heldout_gain_pct",
              "optics_heldout_z", "optics_gain_pct", "ewald_fit", "ewald_check"):
        if k in s:
            d[k] = s[k]
    d.update(extra)
    with open(a.out, "a") as f:
        f.write(json.dumps(d, default=str) + "\n")
    print(json.dumps(d, default=str)[:600], flush=True)


def helix_of(job):
    h = (job.summary or {}).get("helical") or {}
    return dict(helical_rise_a=float(h["rise_a"]), helical_twist_deg=float(h["twist_deg"]),
                helical_sym=h.get("sym", "C1"))


def refine(particles, poses, step, **kw):
    r = prj.refine3d(particles=particles, poses=poses, preset=PRE, pad=a.pad, gpus=a.gpus,
                     label=f"{a.label}_{step}", log=False, **helix_of(prj.job(poses)), **kw)
    rec(step, r, settings=kw)
    return r


def ctf(refine_job, step, **kw):
    c = prj.ctf_refine(refine=refine_job, gpus=a.gpus, label=f"{a.label}_{step}", log=False, **kw)
    rec(step, c, settings=kw)
    return c


ex = prj.extract(picks=a.picks, particle_a=234.0, raw_box=360, box_px=360, label=f"{a.label}_fil360", log=False)
rec("extract", ex)
r1 = refine(ex, a.start, "r1")
OLD = dict(optics_apply="threshold")      # the 0.1 % in-sample rule the original chain ran with (before heldout)
c1 = ctf(r1, "c1", preset="Wide defocus search (micrograph CTF far off)", **OLD)
r2 = refine(c1, r1.id, "r2")
c2 = ctf(r2, "c2", **OLD)
r3 = refine(c2, r2.id, "r3")
c3 = ctf(r3, "c3", **OLD)
r4 = refine(c3, r3.id, "r4")
ev = (c3.summary or {}).get("ewald") or {}     # c3's ewald_check: the sign (original: Refine3D on 084 at 085's poses)
sign = ev.get("use_sign") or ev.get("sign") or 0
print("ewald check:", json.dumps(ev, default=str)[:800], flush=True)
signs = [s for s in ("+1", "-1")]
first = "+1" if str(sign) in ("1", "+1") else ("-1" if str(sign) == "-1" else "+1")
r5 = {}
for sg in [first] + [s for s in signs if s != first]:
    r5[sg] = refine(c3, r4.id, f"r5_ewald{sg}", ewald=sg)
r5["off"] = refine(c3, r4.id, "r5_off")
best = min(("+1", "-1"), key=lambda s: (r5[s].summary or {}).get("resolution_a") or 99)
# the CtfRefine with fitted optics (beam tilt, trefoil, magnification) and the even aberrations, on the Ewald refinement
c5 = ctf(r5[first], "c5_optics", fit_spherical=True, fit_astig4=True, fit_tetrafoil=True)
r6 = refine(c5, r5[first].id, f"r6_ewald{first}", ewald=first)
# control: a round fitting defocus only
c5d = ctf(r5[first], "c5_defocus", fit_tilt=False, fit_trefoil=False, fit_mag=False)
r6d = refine(c5d, r5[first].id, f"r6d_ewald{first}", ewald=first)
print("DONE", round(time.time() - t0), "s; ewald first", first, "best by FSC", best, flush=True)
