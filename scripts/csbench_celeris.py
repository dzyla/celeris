# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Celeris side of the Celeris-vs-cryoSPARC benchmark (docs/benchmark-vs-cryosparc.md): the same particles cryoSPARC
imported (a RELION .star), the same starting map, one job per arm, each on one named GPU, its time and resolution
recorded in <root>/csbench.jsonl.

usage:
  python scripts/csbench_celeris.py ROOT --star particles.star [--project-dir DIR] [--map start.mrc] --sym C4 \
      --gpu 0 --arms refine,hr,mf [--diameter 0] [--k2d 50] [--label hcn1] [--extra '{"align_res_factor": 1.5}' --tag _a15]

ROOT is a new or existing Celeris project (one per dataset). The import and map jobs are made once and reused (by
label). Arms:
  refine    Refine3D, Celeris defaults, from --map (global search first: no poses)
  hr        Refine3D with the built-in preset "High resolution"
  mf        Refine3D with the built-in preset "Membrane or flexible" (High resolution + local regularisation)
  fast      Refine3D with the built-in preset "Fast look"
  small     Refine3D with the built-in preset "Small / low-SNR particle"
  lr        Refine3D defaults + local_reg=True (local regularisation of the references)
  class2d   Class2D, K = --k2d, defaults
  abinitio  InitialModel from the Class2D arm (defaults, --sym)
  hetero    HeteroRefine K3 from the refine arm's poses and map (x3)
  class3d   Class3D K3 at the refine arm's poses, 8 A
  modes     Modes3D at the refine arm's poses (C1, 8 A)
  ctf       CtfRefine of the refine arm, then Refine3D defaults again from its poses
  motion    Import + MotionCtf of --movies (--gain, --apix, --dose, --bin; defaults otherwise); no particles needed
Run under the machine's memory cap and the GPU ledger, e.g.:
  systemd-run --user --scope -p MemoryMax=64G -p MemorySwapMax=0 env CELERIS_GPU_LOCKS=on PYTHONPATH=src python ...
"""
import argparse
import json
import os
import time

import celeris as cel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--star", default="")
    ap.add_argument("--project-dir", default="")
    ap.add_argument("--map", default="")
    ap.add_argument("--map-apix", type=float, default=0.0)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--arms", default="refine")
    ap.add_argument("--diameter", type=float, default=0.0)
    ap.add_argument("--k2d", type=int, default=50)
    ap.add_argument("--label", default="")
    ap.add_argument("--tag", default="", help="suffix of the Refine3D arms' job labels (cs_<arm><tag>), for reruns")
    ap.add_argument("--extra", default="{}", help="JSON settings added to every Refine3D arm")
    ap.add_argument("--movies", default="")
    ap.add_argument("--gain", default="")
    ap.add_argument("--apix", type=float, default=0.0)
    ap.add_argument("--dose", type=float, default=0.0)
    ap.add_argument("--bin", type=float, default=1.0)
    a = ap.parse_args()
    prj = cel.open(a.root, create=True)
    gpus = str(a.gpu)
    out = open(os.path.join(a.root, "csbench.jsonl"), "a")

    def rec(arm, r, t0):
        s = r.summary or {}
        row = dict(arm=arm, job=r.name, type=r.type, status=r.status, wall_s=round(time.time() - t0, 1),
                   seconds=s.get("seconds"), resolution_a=s.get("resolution_a"),
                   resolution_interp_a=s.get("resolution_interp_a"), gpu=gpus, label=a.label,
                   commit=os.environ.get("CELERIS_COMMIT", ""), tag=a.tag, extra=a.extra)
        out.write(json.dumps(row) + "\n")
        out.flush()
        print("RESULT", json.dumps(row), flush=True)
        return r

    def find(label, typ):
        for _, row in prj.jobs(type=typ).iterrows():
            if row.get("label") == label and row.get("status") == "finished":
                return prj.job(int(row["id"]))
        return None

    if a.arms == "motion":
        t0 = time.time()
        imp = rec("import_movies", prj.run("Import", movies=a.movies, label="csbench_movies", log=False), t0)
        t0 = time.time()
        rec("motion", prj.run("MotionCtf", movies=imp, apix=a.apix, dose_total=a.dose, bin=a.bin, gain=a.gain,
                              gpus=gpus, label="cs_motion", log=False), t0)
        return
    parts = find("csbench_particles", "ImportParticles")
    if parts is None:
        kw = dict(path=a.star, particle_a=a.diameter)
        if a.project_dir:
            kw["project_dir"] = a.project_dir
        t0 = time.time()
        parts = rec("import", prj.run("ImportParticles", label="csbench_particles", log=False, **kw), t0)
    start = find("csbench_start", "ImportMap")
    if a.map:
        if start is None:
            t0 = time.time()
            start = rec("map", prj.run("ImportMap", path=a.map, apix=a.map_apix, sym=a.sym, label="csbench_start",
                                       log=False), t0)
    extra = json.loads(a.extra)
    done = {}
    for arm in a.arms.split(","):
        t0 = time.time()
        if arm in ("refine", "hr", "mf", "lr", "fast", "small"):
            preset = {"hr": "High resolution", "mf": "Membrane or flexible", "fast": "Fast look",
                      "small": "Small / low-SNR particle"}.get(arm)
            kw = dict(extra)
            if arm == "lr":
                kw["local_reg"] = True
            if preset == "High resolution":
                kw.setdefault("max_res_a", 0.0)
            r = prj.run("Refine3D", particles=parts, reference=start, sym=a.sym, gpus=gpus, preset=preset,
                        label=f"cs_{arm}{a.tag}", log=False, **kw)
        elif arm == "class2d":
            r = prj.run("Class2D", particles=parts, n_classes=a.k2d, gpus=gpus, label="cs_class2d", log=False)
        elif arm == "abinitio":
            c2 = done.get("class2d") or find("cs_class2d", "Class2D")
            r = prj.run("InitialModel", class2d=c2, sym=a.sym, gpus=gpus, label="cs_abinitio", log=False)
        else:
            ref = done.get("refine") or find("cs_refine", "Refine3D")
            if arm == "hetero":         # (K different maps: three ab initio classes; one map K times is refused)
                c2 = done.get("class2d") or find("cs_class2d", "Class2D")
                if c2 is None:
                    raise SystemExit("hetero: run the class2d arm first (its classes make the three starting maps)")
                im3 = find("cs_abinitio3", "InitialModel") or prj.run("InitialModel", class2d=c2, n_models=3, sym=a.sym,
                                                                       gpus=gpus, label="cs_abinitio3", log=False)
                r = prj.run("HeteroRefine", particles=parts, references=[f"{im3.id}:{k + 1}" for k in range(3)],
                            sym=a.sym, gpus=gpus, label="cs_hetero", log=False)
            elif arm == "class3d":
                r = prj.run("Class3D", particles=parts, poses=ref, n_classes=3, sym=a.sym, gpus=gpus,
                            label="cs_class3d", log=False)
            elif arm == "modes":
                r = prj.run("Modes3D", particles=parts, poses=ref, gpus=gpus, label="cs_modes", log=False)
            elif arm == "ctf":
                c = prj.run("CtfRefine", refine=ref, gpus=gpus, label="cs_ctf", log=False)
                rec("ctfrefine", c, t0)
                t0 = time.time()
                r = prj.run("Refine3D", particles=c, poses=ref, sym=a.sym, gpus=gpus, label="cs_ctf_refine",
                            log=False, **extra)
            else:
                raise SystemExit(f"unknown arm {arm}")
        done[arm] = rec(arm, r, t0)


if __name__ == "__main__":
    main()
