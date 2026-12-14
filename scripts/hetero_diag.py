# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Diagnosis of Class3D on the heterogeneity benchmark's cases (records/benchmarks/heterogeneity.md):
where does the classification lose the states - the start, the EM, or the convergence?

    hetero_diag.py CASE ROOT --start truth|default --iters N --seed s --out DIR [--extra JSON]

Runs a Class3D job on the case (ROOT = the case's Celeris project, its hb_import / hb_consensus jobs) with
`class3d.classify` wrapped: --start truth gives it the true states as its starting labels (z0; the references of the
first M-step are then the true partition's reconstructions), --iters caps the iterations (1 = the labels after one
E-step from those references). Writes DIR/labels.npy + run.json like hetero_bench.py's arms (score them with
`hetero_bench.py score`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case"); ap.add_argument("root")
    ap.add_argument("--start", default="default"); ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--gpus", default="0")
    ap.add_argument("--out", required=True); ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    import torch
    import celeris as cel
    from celeris import class3d, jobs
    tr = json.load(open(os.path.join(a.case, "truth.json")))
    truth = np.load(os.path.join(a.case, "state.npy")).astype(int)
    K = tr.get("k", len(tr["states"]))
    seen = {}
    orig_session, orig_classify = jobs.session_3d, class3d.classify

    def session_wrap(project, job, src, *x, **k):
        seen["src"] = src
        return orig_session(project, job, src, *x, **k)

    def classify_wrap(clf, idx, A, t, n_classes, res_a, **kw):
        if a.start == "truth":
            p = seen["src"].parts
            col = next(c for c in ("rlnImageName", "image") if c in p)
            sl = np.array([int(str(s).split("@")[0]) - 1 for s in p[col]])
            kw["z0"] = torch.as_tensor(truth[sl][np.asarray(idx)]).long()
        kw["n_iter"] = a.iters
        return orig_classify(clf, idx, A, t, n_classes, res_a, **kw)
    from celeris import jobs_initial, jobs_hetero  # (split: patched where used)
    jobs.session_3d = jobs_initial.session_3d = jobs_hetero.session_3d = session_wrap
    class3d.session_3d = session_wrap
    class3d.classify = classify_wrap
    prj = cel.open(a.root)

    def find(label, typ):
        for _, row in prj.jobs(type=typ).iterrows():
            if row.get("label") == label and row.get("status") == "finished":
                return prj.job(int(row["id"]))
    imp, rc = find("hb_import", "ImportParticles"), find("hb_consensus", "Reconstruct")
    t0 = time.time()
    r = prj.run("Class3D", particles=imp, poses=rc, n_classes=K, seed=a.seed, gpus=a.gpus, check_halves=False,
                sharpen=False, label=f"diag_{a.start}_i{a.iters}_s{a.seed}", log=False, inline=True, **json.loads(a.extra))
    wall = time.time() - t0
    t = r.particles()
    lab = np.full(len(truth), -1, np.int64)
    lab[np.array([int(str(s).split("@")[0]) - 1 for s in t["image"]])] = np.asarray(t["cls"], np.int64)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "labels.npy"), lab)
    import glob
    maps = [(sorted(glob.glob(os.path.join(prj.root, "jobs", r.name, "maps", f"j*_class{k + 1:02d}_map_nomask.mrc")))
             or [""])[0] for k in range(K)]
    s = r.summary or {}
    json.dump(dict(job=r.name, wall_s=round(wall, 1), seconds=s.get("seconds"), maps=maps, iterations=s.get("iterations"),
                   history=s.get("history")), open(os.path.join(a.out, "run.json"), "w"), indent=1, default=str)
    print(r.name, r.status, s.get("iterations"), f"{wall:.0f} s")


if __name__ == "__main__":
    main()
