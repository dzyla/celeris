# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""cryoSPARC arms of the heterogeneity benchmark (records/benchmarks/heterogeneity.md; scoring in
scripts/hetero_bench.py). cryosparc-tools with a saved login; a project of its own (never a user's), one workspace per
case. Runs in the cryosparc-tools Python (no torch needed); queue each GPU job on the GPU this process was given
(CUDA_VISIBLE_DEVICES = a UUID from gpuhold.py, mapped to the nvidia-smi index).

    hetero_cs.py setup CASE STAR CONSENSUS.mrc       Import Particle Stack (the case star, sign -1: white protein) +
                                                     Import 3D Volumes (the consensus map every arm starts from) +
                                                     Homogeneous Reconstruction Only at the imported poses (a check of
                                                     the import's conventions, not an arm)
    hetero_cs.py run CASE ARM --seed s --out DIR     ARM hetero (Heterogeneous Refinement, K copies of the consensus,
                                                     defaults) | class3d (3D Classification, K classes, filter
                                                     resolution 8 A, defaults); DIR gets labels.npy + run.json + maps

CASE = the case folder (truth.json: states, n; the star's rows are the particles in order). Private state (project
and job uids) in $HB_ROOT/private/cs_<case>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

MASTER = os.environ.get("CS_MASTER", "http://localhost:61000")     # the cryoSPARC master
HOST = os.environ.get("CS_HOST", "localhost")                      # the worker the jobs are queued on
ROOT = os.environ.get("HB_ROOT", ".")                              # the benchmark root (private/ state)


def load(p, default=None):
    return json.load(open(p)) if os.path.exists(p) else default


def save(p, d):
    json.dump(d, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


def gpu_index() -> int:
    """cryoSPARC's number of the GPU this process holds. cryoSPARC numbers GPUs in CUDA's default order (fastest
    first), not nvidia-smi's PCI order: CS_GPU_ORDER = the UUIDs in that order (a workstation with mixed GPUs needs it:
    index 0 here was the big card, so a job queued on "0" ran on another GPU than the one held)."""
    uu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    order = [u.strip() for u in os.environ.get("CS_GPU_ORDER", "").split(",") if u.strip()]
    if order:
        if uu.strip() not in order:
            raise SystemExit(f"GPU {uu!r} not in CS_GPU_ORDER")
        return order.index(uu.strip())
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                       text=True).stdout
    for ln in q.strip().splitlines():
        i, u = ln.split(", ")
        if u.strip() == uu.strip() or i.strip() == uu.strip():
            return int(i)
    raise SystemExit(f"GPU {uu!r} not found")


def connect():
    from cryosparc.tools import CryoSPARC
    return CryoSPARC(MASTER)


def case_name(case):
    return os.path.basename(os.path.normpath(case))


def state_file(case):
    return os.path.join(ROOT, "private", f"cs_{case_name(case)}.json")


def run_job(c, P, W, typ, conn, params, title, gpu=True, rec=None, key=None, recf=None):
    if rec is not None and key in rec["jobs"] and rec["jobs"][key].get("status") == "completed":
        return c.find_job(P, rec["jobs"][key]["uid"])
    old = rec["jobs"].get(key) if rec is not None else None
    j = c.find_job(P, old["uid"]) if old and old.get("uid") else None      # a driver restarted while it ran
    if j is not None and str(j.model.status) in ("queued", "launched", "started", "running", "waiting"):
        print(f"{key}: waiting for {j.uid} ({j.model.status}), queued before a restart", flush=True)
    else:
        j = c.create_job(P, W, typ, connections=conn or {}, params=params or {}, title=title)
        if rec is not None:
            rec["jobs"][key] = dict(uid=j.uid, type=typ, params=params or {})
            save(recf, rec)
        if gpu:
            g = gpu_index()
            j.queue(hostname=HOST, gpus=[g])
        else:
            j.queue(hostname=HOST)
    st = j.wait_for_done()
    m = c.find_job(P, j.uid).model
    secs = (m.completed_at - m.started_at).total_seconds() if m.completed_at and m.started_at else None
    try:                                             # the GPU the job ran on, as cryoSPARC recorded it
        gpus_ = [str(getattr(g, "name", g)) for g in (m.resources_allocated.slots.GPU or [])] \
            if gpu and m.resources_allocated else []
        names = {i: n for i, n in enumerate(os.environ.get("CS_GPU_NAMES", "").split(",")) if n}
        gpu_name = ", ".join(names.get(int(g), g) for g in gpus_)
    except Exception:  # noqa: BLE001 - only a note for the record
        gpu_name = ""
    if rec is not None:
        rec["jobs"][key].update(status=str(st), seconds=secs, gpu=gpu_name)
        save(recf, rec)
    if str(st) != "completed":
        raise SystemExit(f"{key or typ} {j.uid} {st}")
    return c.find_job(P, j.uid)


def cmd_setup(a):
    c = connect()
    tr = json.load(open(os.path.join(a.case, "truth.json")))
    pf = os.path.join(ROOT, "private", "cs_project.json")
    P = load(pf)["uid"]
    recf = state_file(a.case)
    rec = load(recf, dict(jobs={}))
    if "workspace" not in rec:
        rec["workspace"] = c.create_workspace(P, case_name(a.case)).uid
        save(recf, rec)
    W = rec["workspace"]
    imp = run_job(c, P, W, "import_particles", {}, dict(
        particle_meta_path=os.path.abspath(a.star), particle_blob_path=os.path.dirname(os.path.abspath(a.star)),
        psize_A=float(tr["apix"]), accel_kv=300.0, cs_mm=2.7, amp_contrast=float(a.q0), sign=-1),
        "import", gpu=False, rec=rec, key="import", recf=recf)
    vol = run_job(c, P, W, "import_volumes", {}, dict(volume_blob_path=os.path.abspath(a.consensus),
                                                      volume_psize=float(tr["apix"])),
                  "consensus map", gpu=False, rec=rec, key="consensus", recf=recf)
    hr = run_job(c, P, W, "homo_reconstruct", {"particles": (imp.uid, "imported_particles")}, {},
                 "check: reconstruction at the imported poses", rec=rec, key="check_recon", recf=recf)
    v = hr.load_output("volume")
    rec["check_map"] = os.path.join(str(_project_dir(c, P)), str(v["map/path"][0]))
    save(recf, rec)
    print(json.dumps(dict(import_=imp.uid, consensus=vol.uid, check=hr.uid, check_map=rec["check_map"])))


def _project_dir(c, P):
    pr = c.find_project(P)
    for k in ("dir", "directory"):
        if hasattr(pr, k):
            v = getattr(pr, k)
            return v() if callable(v) else v
    return pr.model.project_dir


def cmd_run(a):
    c = connect()
    tr = json.load(open(os.path.join(a.case, "truth.json")))
    K, n = tr.get("k", len(tr["states"])), int(tr["n"])
    P = load(os.path.join(ROOT, "private", "cs_project.json"))["uid"]
    recf = state_file(a.case)
    rec = load(recf)
    W = rec["workspace"]
    imp, vol = rec["jobs"]["import"]["uid"], rec["jobs"]["consensus"]["uid"]
    key = f"{a.arm}_s{a.seed}"
    if a.arm == "hetero":
        conn = {"particles": (imp, "imported_particles"), "volume": [(vol, "imported_volume_1")] * K}
        params = dict(random_seed=int(a.seed))
        typ = "hetero_refine"
    elif a.arm == "class3d":
        conn = {"particles": (imp, "imported_particles")}
        params = dict(class3D_N_K=K, class3D_target_res=8.0, random_seed=int(a.seed))
        typ = "class_3D"
    else:
        raise SystemExit(a.arm)
    t0 = time.time()
    j = run_job(c, P, W, typ, conn, params, key, rec=rec, key=key, recf=recf)
    rec = load(recf)
    pdir = _project_dir(c, P)
    try:
        outs = [str(getattr(o, "name", o)) for o in j.model.spec.outputs.root]
    except Exception:  # noqa: BLE001 - only a listing for the record
        outs = []
    lab = np.full(n, -1, np.int64)
    maps = []
    for k in range(K):
        pk = j.load_output(f"particles_class_{k}")
        lab[np.asarray(pk["blob/idx"], int)] = k
        v = j.load_output(f"volume_class_{k}")
        maps.append(os.path.join(str(pdir), str(v["map/path"][0])))
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "labels.npy"), lab)
    save(os.path.join(a.out, "run.json"), dict(job=j.uid, seconds=rec["jobs"][key].get("seconds"),
                                                gpu=rec["jobs"][key].get("gpu"), maps=maps,
                                                outputs=outs, wall_s=round(time.time() - t0, 1)))
    print(key, j.uid, rec["jobs"][key].get("seconds"), "s", np.bincount(lab[lab >= 0], minlength=K))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("setup"); p.add_argument("case"); p.add_argument("star"); p.add_argument("consensus")
    p.add_argument("--q0", type=float, default=0.07)
    p = sub.add_parser("run"); p.add_argument("case"); p.add_argument("arm"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(setup=cmd_setup, run=cmd_run)[a.cmd](a)


if __name__ == "__main__":
    main()
