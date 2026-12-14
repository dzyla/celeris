# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Independent checks of TMV helical refinements, as the guide's records: the half-map average against the deposited
map EMD-55006 (voltools.align_maps, hand checked, resampled to its grid; FSC in a cylinder of radius --outer about its
axis over the central 60 % of its box) - mean over 3-2.3 A and the 0.5 crossing - and against the 6SAE model
(scripts/denmod_eval.dock into each map, hand checked; model map x model mask, 3 A) - mean over 2.3-2.0 A and the 0.5
crossing. Also the job's own corrected masked FSC 0.143 (shell rule and interpolated).

    python tmv_eval.py ROOT JOB [JOB ...] --emd emd_55006.map --model 6sae.cif --out eval.jsonl [--outer 90]
"""
import argparse
import dataclasses
import json
import os
import sys

import numpy as np
import torch

import celeris as cel
from celeris import gpu, modelval
from celeris import helical as hx
from celeris import voltools as vt
from celeris.abinitio import fsc_maps
from celeris.maputil import read_mrc

sys.path.insert(0, os.path.join(os.environ.get("CELERIS_CODE", ""), "scripts"))
import denmod_eval as dme  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("jobs", nargs="+", help="map job ids, or MAP:FIT (a FitModel job of that map: its placed model)")
ap.add_argument("--emd", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--outer", type=float, default=90.0)
ap.add_argument("--save-docked", default="")
ap.add_argument("--placed", default="", help="a model placed by FitModel (its frame: the map mirrored when the fit "
                "says so - then --flip): used for every job instead of docking each")
ap.add_argument("--flip", action="store_true", help="mirror each map (voltools.flip_hand, z) before the model FSC")
a = ap.parse_args()

prj = cel.open(a.root)
fit_of = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.jobs if ":" in x}
a.jobs = [int(x.split(":")[0]) for x in a.jobs]
if os.environ.get("EVAL_GPU_UUID"):              # the machine's GPU ledger: this process holds its GPU while it scores
    from celeris import gpulock
    _hold = gpulock.process_hold(uuids=[os.environ["EVAL_GPU_UUID"]], label="tmv_eval")
dev = gpu.default()
ref, rap = read_mrc(a.emd)
ref = np.asarray(ref, np.float32)
b = ref.shape[0]
cyl = hx.cylinder_mask(ref.shape, rap, a.outer, soft_a=6.0, dev=dev).float()
zc = (torch.arange(b, device=dev) - b // 2).abs().float() * rap
cyl = cyl * hx._cosine_edge(zc, 0.3 * b * rap, 0.3 * b * rap + 10)[:, None, None]
R = torch.as_tensor(ref, device=dev)
model = modelval.read_model(a.model)


def cross(f, k, t):
    return next((round(1.0 / k[i], 3) for i in range(2, len(f)) if f[i] < t), None)


def band(f, k, lo, hi):
    return round(float(np.mean(f[(k >= 1.0 / lo) & (k <= 1.0 / hi)])), 4)


for jid in a.jobs:
    j = prj.job(jid)
    s = j.summary
    h1, h2, apix = j.half_maps()
    avg = (0.5 * (np.asarray(h1, np.float32) + np.asarray(h2, np.float32)))
    row = dict(job=j.name, id=jid, resolution_a=s.get("resolution_a"), resolution_interp_a=s.get("resolution_interp_a"),
               helical={k: (s.get("helical") or {}).get(k) for k in ("rise_a", "twist_deg")},
               ewald=(s.get("ewald") or {}).get("applied"))
    al = vt.align_maps(avg, ref, rap, check_hand=True, apix_mov=float(apix), log=lambda *x: None)
    x = torch.as_tensor(al["aligned"]).float().to(dev)
    f = fsc_maps(x * cyl, R * cyl).cpu().numpy()
    k = np.arange(len(f)) / (b * rap)
    row["emd"] = dict(flipped=bool(al["flipped"]), fsc05_a=cross(f, k, 0.5), band_3_23=band(f, k, 3.0, 2.3),
                      band_23_20=band(f, k, 2.3, 2.0))
    del x
    if fit_of.get(jid) or a.placed:                # a model placed by FitModel into this map (mirrored: --flip)
        mavg = vt.flip_hand(avg) if a.flip else avg
        fj = prj.job(fit_of[jid]) if fit_of.get(jid) else None
        path = a.placed
        if fj:
            import glob
            path = glob.glob(os.path.join(a.root, "jobs", fj.name, "models", "*_fitted.cif"))[0]
            fs = fj.summary
            row["fitmodel"] = {k: fs.get(k) for k in ("cc", "cc_other_hand", "hand_flipped", "map_model_masked_0.5_a",
                                                     "map_model_masked_0.143_a", "q_mean", "q_expected", "confidence")}
        docked = modelval.read_model(path)
    else:
        docked = dme.dock(model, avg, float(apix), log=lambda *x: None)
        mavg = avg
    n = avg.shape[0]
    mm = modelval.model_map(docked, n, float(apix), dev=dev)
    m = modelval.model_mask(docked, n, float(apix), (0.0, 0.0, 0.0), 3.0, dev=dev)
    fm = fsc_maps(torch.as_tensor(np.ascontiguousarray(mavg), device=dev) * m, mm * m).cpu().numpy()
    km = np.arange(len(fm)) / (n * float(apix))
    row["model"] = dict(fsc05_a=cross(fm, km, 0.5), band_3_23=band(fm, km, 3.0, 2.3), band_23_20=band(fm, km, 2.3, 2.0))
    if a.save_docked and not a.placed:
        modelval.write_cif(a.save_docked.replace("{id}", str(jid)), docked)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float), flush=True)
    gpu.empty_cache()
