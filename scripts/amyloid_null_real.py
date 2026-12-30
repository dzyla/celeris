#!/usr/bin/env python
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The crossover search and its nulls on the classes of a Class2D job of a project.

    python scripts/amyloid_null_real.py PROJECT CLASS2D_JOB [--classes 5,30,12] [--case ID] [--out FILE.json]

Per null kind (amyloid2d.NULLS) the statistic of amyloid2d.beats_null at the best crossover: score of that crossover
scored again from other starts, the null's score and the margin (NULL_SD sd of both); z in units of two sd, so the rule of the job is z > NULL_SD / 2. Statistic above NULL_SD / 2: the classes show
the filament turning. The arguments are not written to the output (a case ID only).
"""
import argparse
import json
import math

import numpy as np

from celeris import amyloid2d as am


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("job", type=int)
    ap.add_argument("--classes", default="")
    ap.add_argument("--case", default="")
    ap.add_argument("--tube", type=float, default=0.0, help="diameter of the cross-section (A); 0: 0.8 x the Class2D's tube")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from celeris.project import Project
    prj = Project(a.project)
    wanted = [int(x) for x in a.classes.split(",") if x]
    cj, chosen, imgs, pops, apix, note = am._classes_of(prj, a.job, wanted)
    use = am.classes_used(chosen, pops, 20, bool(pops.sum()))
    turned, _ = am.straighten(imgs[use], pops[use])
    rows = am.class_rows(turned)
    K, L, n = rows.shape
    diam = a.tube or am.TUBE_FRACTION * float(cj.params.get("helical_tube_a") or 0) or 0.75 * n * apix
    s = am.AmyloidSettings(diameter_a=min(diam, 0.95 * n * apix))
    dev = am._dev()
    am.NULL_KINDS = am.NULLS
    w = pops[use] / max(float(pops[use].mean()), 1e-12)
    out = dict(case=a.case, classes=int(K), segments=int(pops[use].sum()), apix=round(float(apix), 3))
    r = am.initial_model(turned, w, apix, s, dev=dev, log=None)
    out.update(crossover_a=r["crossover_a"], best=float(max(q["score"] for q in r["search"])),
               again=r["null"]["best_again"], search_sd=float(r["search_sd"]))
    for kn in am.NULLS:
        top, margin, nul = am.beats_null(r, kn)
        out[kn] = dict(null=nul, margin=margin, z=(top - nul) / (margin * 2.0 / am.NULL_SD) if margin > 0 else float("inf"))
    print(json.dumps(out), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
