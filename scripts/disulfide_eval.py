# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Disulfide detection and refinement measured on deposited models (the numbers in celeris/disulfide.py and RefineModel's
`disulfides` help).

    python scripts/disulfide_eval.py calib MODEL.cif [MODEL.cif ...]
        disulfide.survey on each model as deposited (formed / broken / open, undeclared formed pairs, geometry outliers),
        then with the records removed and one SG of every formed pair turned about CA - CB by 40 / 60 / 90 / 120 / 180 deg:
        recall of the pairs as open or formed, and pairs found that were not formed (false).
        22 models (cryo-EM: 6CVM 6KFH 6VXX ... in their maps' folder; crystal: 1AO6 1HZH 2VB1 7RSA 1N8Z 5PTI
        6N4B 7KMG 4HHB 3J9I 6NB6 2RH1 1IGT), 222 declared pairs, 726 cysteines: 0 false open pairs as deposited;
        recall 225 / 225 at 40 deg, 217 / 225 at 60, 217 at 90, 127 at 120, 159 at 180 (9 turned SGs paired with another
        cysteine at 60 / 90 deg); 5 of 222 flagged as outliers. OPEN_CB_A 4.6 / 5.0 / 5.5: the same, 90 deg 216 / 217 / 217.

    python scripts/disulfide_eval.py refine PDBID MAP RES OUTDIR [--perturb] [--cpu] [--mode auto|keep|off]
        RefineModel (modelrefine.refine_model) of PDBID.cif in MAP at RES: declared pairs, bonded pairs, SG - SG before and
        after (--perturb: one SG of each declared pair turned 60 deg first). 6KFH / EMD-9973 3.6 A: 16 / 16 back at 2.04 +-
        0.1 A deposited and perturbed (the earlier distance rule: 8 / 16 perturbed); 6VXX / EMD-21452 2.8 A: 36 / 36 (15 / 36).
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import disulfide as ds  # noqa: E402
from celeris import modelval as mv  # noqa: E402


def rot(p, o, u, th):
    u = u / np.linalg.norm(u)
    v = p - o
    return o + v * math.cos(th) + np.cross(u, v) * math.sin(th) + u * (v @ u) * (1 - math.cos(th))


def load(path):
    m = mv.read_model(path)
    ss = m.ss
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    m = mv.subset(m, np.isin(m.alternate_ids(), ("", "A")))
    m.ss = ss
    return m


def turned(m, pairs, deg):
    C = ds.cysteines(m)
    x = np.asarray(m.xyz, np.float64).copy()
    for a, _b in pairs:
        ca, cb = x[C[a]["CA"]], x[C[a]["CB"]]
        x[C[a]["SG"]] = rot(x[C[a]["SG"]], cb, cb - ca, math.radians(deg))
    return x


def calib(files):
    tot = dict(models=0, declared=0, formed_declared=0, open_false=0, cysteines=0, outliers={}, flagged=0, recall={})
    for f in files:
        m = load(f)
        S = ds.survey(m, declared=m.ss or ())
        dec = set(ds.pairs_of(m.ss or ()))
        form = {(p["a"], p["b"]) for p in S["pairs"] if p["state"] == "formed"}
        opn = [(p["a"], p["b"], round(p["d"], 2)) for p in S["pairs"] if p["state"] == "open"]
        for p in S["pairs"]:
            for o in p["outliers"]:
                tot["outliers"][o] = tot["outliers"].get(o, 0) + 1
        tot["flagged"] += sum(bool(p["outliers"]) for p in S["pairs"])
        tot["models"] += 1
        tot["declared"] += len(dec)
        tot["formed_declared"] += len(form & dec)
        tot["open_false"] += len(opn)
        tot["cysteines"] += S["counts"]["cysteines"]
        print(os.path.basename(f), S["counts"], "undeclared formed", sorted(form - dec), "open", opn, flush=True)
        for deg in (40, 60, 90, 120, 180):
            S2 = ds.survey(m, x=turned(m, form, deg), declared=())
            got = {(p["a"], p["b"]) for p in S2["pairs"] if p["state"] in ("open", "formed")}
            r = tot["recall"].setdefault(str(deg), dict(found=0, of=0, false=0))
            r["found"] += len(got & form)
            r["of"] += len(form)
            r["false"] += len(got - form)
    print(json.dumps(tot, indent=1))


def refine(pid, map_path, res, out, perturb, cpu, mode):
    from celeris import importmap
    from celeris import modelrefine as mr
    from celeris import restraints as rs
    os.makedirs(out, exist_ok=True)
    m = load(pid if pid.endswith((".cif", ".pdb")) else f"{pid}.cif")
    C = ds.cysteines(m)
    pairs = [p for p in ds.pairs_of(m.ss or ()) if p[0] in C and p[1] in C]
    if perturb:
        m.xyz = turned(m, pairs, 60)

    def dists(x):
        return [float(np.linalg.norm(np.asarray(x)[C[a]["SG"]] - np.asarray(x)[C[b]["SG"]])) for a, b in pairs]
    d0 = dists(m.xyz)
    T = rs.build(m, disulfides=mode, log=lambda *a: None)
    v, ap, o = importmap._header(map_path)
    dev = None
    if cpu:
        import torch
        dev = torch.device("cpu")
    else:
        from celeris import cli
        cli._hold_gpus([0], 1)
    t0 = time.perf_counter()
    r = mr.refine_model(m, v, ap, res, o, device=dev, log=lambda *a: None, disulfides=mode)
    d1 = dists(r["model"].xyz)
    tag = "perturbed" if perturb else "deposited"
    mv.write_cif(os.path.join(out, f"{os.path.basename(pid).split('.')[0]}_{tag}.cif"), r["model"])
    rec = dict(model=pid, map=map_path, res=res, start=tag, mode=mode, atoms=int(T.n), declared=len(pairs), bonded=len(T.ss),
               start_within_2_3=sum(x <= 2.3 for x in d0), after_within_2_3=sum(x <= 2.3 for x in d1),
               after_within_2_04_0_1=sum(abs(x - 2.04) <= 0.1 for x in d1), seconds=round(time.perf_counter() - t0, 1),
               sg_start=[round(x, 3) for x in d0], sg_after=[round(x, 3) for x in d1])
    print(json.dumps(rec))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("calib", "refine"):
        sys.exit(__doc__)
    if a[0] == "calib":
        calib(a[1:])
    else:
        mode = a[a.index("--mode") + 1] if "--mode" in a else "auto"
        pos = [x for i, x in enumerate(a[1:]) if not x.startswith("--") and (i == 0 or a[i] != "--mode")]
        refine(pos[0], pos[1], float(pos[2]), pos[3], "--perturb" in a, "--cpu" in a, mode)
