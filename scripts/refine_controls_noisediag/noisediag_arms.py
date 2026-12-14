# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The diagnosis arms (half 2 from a turned start, alignment capped at 30 A, mask none) measured as noisediag.py and
noisediag_ku.py measure the rf_* pure-noise runs: half 1 vs half 2 in no mask / the sphere / the fixed mask, raw and
corrected by nulls past k_s and past k_u, the package's corrected curve in the sphere, the A2 structure-curve window,
FSC(average, structure); the job's reported resolution, its per-iteration FSC (fsc_history) and alignment lines.
Usage: python noisediag_arms.py SET OUT.json LABEL [LABEL ...]"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch

import noisediag as nd
from celeris import abinitio as ab, voltools
from celeris.maputil import read_mrc


def main():
    sname, out, labels = sys.argv[1], sys.argv[2], sys.argv[3:]
    cs = nd.SETS[sname]
    wd = os.path.join(nd.W, sname)
    M, _ = read_mrc(os.path.join(wd, "fixed_mask_file.mrc"))
    n = M.shape[0]
    M = nd.t(M)
    S0, sap = read_mrc(os.path.join(cs["prep"], "start.mrc"))
    Tv, tap = read_mrc(os.path.join(wd, cs["truth"]))
    res = dict(set=sname, maps={})
    for lab in labels:
        j = glob.glob(os.path.join(wd, f"prj_noise/jobs/*_refine3d_{lab}"))
        if not j:
            nd.log("missing", lab)
            continue
        j = j[0]
        f1 = glob.glob(os.path.join(j, "maps/j*_half1_unfil.mrc"))[0]
        f2 = glob.glob(os.path.join(j, "maps/j*_half2_unfil.mrc"))[0]
        a1, apix = read_mrc(f1)
        a2, _ = read_mrc(f2)
        apix = float(apix)
        box_a = n * apix
        ks = int(round(box_a / 30.0))
        S = np.asarray(S0, np.float32)
        if S.shape[0] != n:
            S = voltools.resample(S, float(sap), apix, n)[0].cpu().numpy()
        T = np.asarray(Tv, np.float32)
        if T.shape[0] != n or abs(float(tap) - apix) > 1e-3 * apix:
            T = voltools.resample(T, float(tap), apix, n)[0].cpu().numpy()
        S, T = nd.t(S), nd.t(T)
        a1, a2 = nd.t(a1), nd.t(a2)
        av = 0.5 * (a1 + a2)
        SPH = ab.sphere_mask(n, 1.1 * cs["diameter"] / 2 / apix, 3.0, torch.device("cpu"))
        masks = dict(none=None, sphere=SPH, fixed=M)
        raw = nd.masked_set(a1, a2, masks)
        o = dict(k_s=ks, files=[f1, f2])
        ku = nd.crossing(raw["none"], box_a, 0.143)["shell"]
        o["k_u"] = ku
        for tag, k0, sd in (("ks", ks, 1), ("ku", ku, 5)):
            nul = {k: [] for k in masks}
            for d in range(nd.NDRAW):
                b1, b2 = nd.randomise_past(a1, k0, 10 * d + sd), nd.randomise_past(a2, k0, 10 * d + sd + 1)
                for k, v in nd.masked_set(b1, b2, masks).items():
                    nul[k].append(v)
            for k in masks:
                nm = np.mean(nul[k], 0)
                cc = nd.corr(raw[k], nm, k0)
                o.setdefault(k, dict(raw=nd.r4(raw[k][:40]), raw_143=nd.crossing(raw[k], box_a, 0.143),
                                     raw_05=nd.crossing(raw[k], box_a, 0.5)))
                o[k][f"null_{tag}"] = nd.r4(nm[:40])
                o[k][f"corr_{tag}"] = nd.r4(cc[:40])
                o[k][f"corr_{tag}_143"] = nd.crossing(cc, box_a, 0.143)
                o[k][f"past_{tag}"] = dict(mean=round(float(np.mean(cc[k0 + 1:k0 + 11])), 4),
                                           max=round(float(np.max(cc[k0 + 1:k0 + 11])), 4))
        pk = ab.corrected_masked_fsc(a1, a2, SPH, k_r=ks, bridge=False, note=False).double().numpy()
        o["sphere_pkg"] = dict(curve=nd.r4(pk[:40]), c143=nd.crossing(pk, box_a, 0.143))
        st = {}
        rawT = nd.masked_set(av, T, masks)
        nT = {k: [] for k in masks}
        for d in range(nd.NDRAW):
            for k, v in nd.masked_set(nd.randomise_past(av, ks, 100 + d), T, masks).items():
                nT[k].append(v)
        for k in masks:
            nm = np.mean(nT[k], 0)
            st[k] = dict(raw=nd.window(rawT[k], ks), corrected=nd.window(nd.corr(rawT[k], nm, ks), ks))
        o["structure"] = st
        o["fsc_av_start"] = nd.r4(nd.fsc(av, S)[:16])
        o["fsc_h1_start"] = nd.r4(nd.fsc(a1, S)[:16])
        o["fsc_h2_start"] = nd.r4(nd.fsc(a2, S)[:16])
        try:
            from celeris.jobs_refine3d import _research_turned
            S2 = _research_turned(S, "x", 90.0)
            o["fsc_h2_turned_start"] = nd.r4(nd.fsc(a2, S2)[:16])
            o["fsc_h1_turned_start"] = nd.r4(nd.fsc(a1, S2)[:16])
        except Exception as e:                  # noqa: BLE001
            o["turned_error"] = repr(e)
        sm = json.load(open(os.path.join(j, "summary.json")))
        o["summary"] = {k: sm.get(k) for k in ("resolution_a", "resolution_unmasked_a", "start", "res_start_a",
                                                "resolution_solvent_mask_a")}
        o["validation"] = {k: (sm.get("validation") or {}).get(k) for k in ("status", "summary")}
        hf = glob.glob(os.path.join(j, "data/*fsc_history.json"))
        if hf:
            h = json.load(open(hf[0]))["fsc_history"]
            o["fsc_history"] = [dict(it=e["it"], shells=[round(x, 3) for x in e["curves"][0][:16]]) for e in h]
        lg = glob.glob(os.path.join(j, "j*_run.log"))
        if lg:
            L = open(lg[0]).read().splitlines()
            o["log"] = [x[20:] for x in L if re.search(r"particles it |research arm|each half set|final resolution|"
                                                        r"references agree|mask too tight|no poses: global", x)]
        res["maps"][lab] = o
        nd.log(lab, "reported", o["summary"].get("resolution_a"), "unmasked", o["none"]["raw_143"]["res_a"], "k_u", ku,
               "shells 8-13", o["none"]["raw"][8:14], "sphere +ku", o["sphere"]["corr_ku_143"]["res_a"],
               "fixed +ku", o["fixed"]["corr_ku_143"]["res_a"], "structure fixed", st["fixed"]["raw"]["mean"],
               st["fixed"]["raw"]["max"])
        with open(out, "w") as fh:
            json.dump(res, fh)
    nd.log("done")


if __name__ == "__main__":
    main()
