# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D with the particle spectra store at int8 (the 3D jobs' default, jobs.STORE_BITS_3D 8) against the 16-bit stores:
resolution, map-model FSC, the store's size, the process's peak host memory and wall time, with the machine's load and
foreign GPU use sampled during each run (timing counts only on a quiet machine).

    run:   one arm per process (its peak RSS is the arm's own): Refine3D inline at the given settings, CELERIS_STORE_BITS
           = --bits (0 = the square fp16 / complex64 store, 16 = the packed fp16 disc, 8 = the packed int8 disc).
        python scripts/packed_store_bench.py run --project P --particles 4 --reference 5 --sym D2 --bits 8 \\
            --label pk_int8 --out rows.jsonl [--poses 5] [--gpus 0] [--set key=value ...]
    score: every row of --rows scored (corrected masked FSC: shell rule and interpolated crossing; map-model FSC
           against --model docked ONCE into --dock-into's half-map average; cc of each arm's half-map average with the
           first arm's in that arm's solvent mask), one record written with public_record.public_arguments.
        python scripts/packed_store_bench.py score --project P --rows rows.jsonl --model 6cvm.cif --band 3.5 2.8 \\
            --dock-into pk_sq --docked fit.cif --case CASE --record out.json

Monitor (every --every s): 1-min load average, utilisation of each GPU, compute processes on any GPU that are not this
process (pid, GPU, MiB). Peak host memory = getrusage(RUSAGE_SELF).ru_maxrss of the arm's process (pinned host memory
counts once touched) and the maximum sampled VmRSS.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def smi(query: str, kind: str = "gpu") -> list[list[str]]:
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    try:
        out = subprocess.run(["nvidia-smi", f"{flag}={query}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[x.strip() for x in ln.split(",")] for ln in out.splitlines() if ln.strip()]


def vmrss_gb() -> float:
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) / 1048576
    return 0.0


class Monitor(threading.Thread):
    def __init__(self, every: float):
        super().__init__(daemon=True)
        self.every, self.samples, self.stop = every, [], threading.Event()

    def run(self):
        me = os.getpid()
        while not self.stop.is_set():
            gpus = {r[0]: dict(index=int(r[1]), util=int(r[2]) if r[2].isdigit() else None)
                    for r in smi("uuid,index,utilization.gpu")}
            apps = [dict(pid=int(r[0]), gpu=gpus.get(r[1], {}).get("index"), mib=int(r[2]) if r[2].isdigit() else None)
                    for r in smi("pid,gpu_uuid,used_memory", "apps") if r[0].isdigit()]
            self.samples.append(dict(t=round(time.time(), 1), load1=os.getloadavg()[0], rss_gb=round(vmrss_gb(), 2),
                                     util={v["index"]: v["util"] for v in gpus.values()},
                                     own=sorted({a["gpu"] for a in apps if a["pid"] == me}),
                                     foreign=[a for a in apps if a["pid"] != me]))
            self.stop.wait(self.every)


def store_lines(job) -> list[str]:
    """The run log's store / load lines ([load] streaming ..., all ... loaded)."""
    out = []
    for name in os.listdir(job.path):
        if name.endswith("_run.log"):
            with open(os.path.join(job.path, name), errors="replace") as f:
                out += [ln.strip() for ln in f if "[load] streaming" in ln or "particles loaded in" in ln
                        or "kept for the" in ln]
    return out


def run(a):
    os.environ["CELERIS_STORE_BITS"] = str(a.bits)
    import celeris as cel
    prj = cel.open(a.project)
    num = lambda v: int(v) if str(v).isdigit() else v           # noqa: E731
    kw = dict(particles=num(a.particles), sym=a.sym, label=a.label, inline=True, log=True)
    if a.poses:
        kw["poses"] = num(a.poses)
    if a.reference:
        kw["reference"] = num(a.reference)
    if a.gpus:
        kw["gpus"] = a.gpus
    for s in a.set:
        k, _, v = s.partition("=")
        try:
            kw[k] = json.loads(v)
        except ValueError:
            kw[k] = v
    mon = Monitor(a.every)
    mon.start()
    t0 = time.time()
    j = prj.refine3d(**kw)
    wall = time.time() - t0
    mon.stop.set()
    mon.join(30)
    s = j.summary or {}
    smp = mon.samples
    own_gpu = sorted({g for x in smp for g in x["own"] if g is not None})     # where this process had a context
    row = dict(label=a.label, bits=a.bits, job=j.name, job_id=j.id, status=j.status, wall_s=round(wall, 1),
               seconds=s.get("seconds"), resolution_a=s.get("resolution_a"),
               resolution_interp_a=s.get("resolution_interp_a"), particles=s.get("particles_used"), box=s.get("box"),
               iterations=len(s.get("history") or []),
               peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2),
               peak_sampled_rss_gb=max((x["rss_gb"] for x in smp), default=None),
               store=store_lines(j), load1_min=min((x["load1"] for x in smp), default=None),
               load1_max=max((x["load1"] for x in smp), default=None), samples=len(smp),
               samples_foreign_on_own_gpu=sum(any(f["gpu"] in own_gpu and (f["mib"] or 0) >= 400 for f in x["foreign"])
                                              for x in smp),
               samples_foreign_any_gpu=sum(any((f["mib"] or 0) >= 400 for f in x["foreign"]) for x in smp),
               own_gpu=own_gpu, host=os.uname().nodename, started=round(t0, 1), monitor=smp)
    with open(a.out, "a") as f:
        f.write(json.dumps(row, default=float) + "\n")
    print("RESULT " + json.dumps({k: v for k, v in row.items() if k != "monitor"}, default=float), flush=True)


def score(a):
    import numpy as np
    import celeris as cel
    from celeris import modelval
    import refine_presets_eval as rpe
    from public_record import public_arguments
    prj = cel.open(a.project)
    rows = [json.loads(ln) for ln in open(a.rows) if ln.strip()]
    model = modelval.read_model(a.model)
    ref = next(r for r in rows if r["label"] == a.dock_into)
    docked = rpe.fixed_fit(prj, argparse.Namespace(docked=a.docked, dock_into=ref["job_id"]), model)
    h1, h2, _ = prj.job(ref["job_id"]).half_maps()
    avg0 = 0.5 * (h1 + h2)
    m0, _ = prj.job(ref["job_id"]).mask()
    m0 = np.asarray(m0, dtype=np.float64)
    out = []
    for r in rows:
        j = prj.job(r["job_id"])
        sc = rpe.score(j, a.band)
        rpe.score_fixed(j, sc, docked, "", a.band)
        h1, h2, _ = j.half_maps()
        avg = 0.5 * (h1 + h2)
        x, y = (avg0 * m0).ravel(), (avg * m0).ravel()
        x, y = x - x.mean(), y - y.mean()
        sc["cc_with_first_arm_in_its_mask"] = round(float(x @ y / np.sqrt((x @ x) * (y @ y))), 6)
        mon = r.pop("monitor", [])
        r.pop("host", None)
        r["store"] = [ln.split("] ", 1)[-1] if "] " in ln else ln for ln in r.get("store", [])]
        r["store"] = [s for s in r["store"] if not re.search(r"(^|[\s(])[~.]?/\w", s)]  # no paths in a record
        r.update(score={k: sc.get(k) for k in ("fsc143_a", "fsc05_a", "half_band", "fx_mmm_fsc05_a", "fx_mmm_band",
                                               "cc_with_first_arm_in_its_mask", "mask_a3", "iterations")},
                 gpu_util_own_median=float(np.median([s["util"].get(str(r["own_gpu"][0]), s["util"].get(r["own_gpu"][0]))
                                                      for s in mon if r["own_gpu"]] or [np.nan])),
                 load1_samples=[round(s["load1"], 1) for s in mon][::6])
        out.append(r)
        print(json.dumps({k: r.get(k) for k in ("label", "resolution_a", "resolution_interp_a", "wall_s", "seconds",
                                                 "peak_rss_gb", "load1_max", "samples_foreign_any_gpu")}
                         | r["score"], default=float), flush=True)
    rec = dict(arguments=public_arguments(dict(rows=a.rows, model=a.model, band=a.band, dock_into=a.dock_into), a.case),
               note=a.note, date=time.strftime("%F"), script="scripts/packed_store_bench.py", runs=out)
    with open(a.record, "w") as f:
        json.dump(rec, f, indent=1, default=float)
        f.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--project", required=True)
    r.add_argument("--particles", required=True)
    r.add_argument("--poses", default="")
    r.add_argument("--reference", default="")
    r.add_argument("--sym", default="C1")
    r.add_argument("--bits", type=int, required=True, choices=(0, 8, 16))
    r.add_argument("--label", required=True)
    r.add_argument("--gpus", default="")
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--every", type=float, default=10.0)
    r.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--project", required=True)
    s.add_argument("--rows", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--band", type=float, nargs=2, default=(3.5, 2.8))
    s.add_argument("--dock-into", required=True, help="label of the arm whose half-map average the model is docked into")
    s.add_argument("--docked", required=True)
    s.add_argument("--case", default=None)
    s.add_argument("--note", default="")
    s.add_argument("--record", required=True)
    a = ap.parse_args(argv)
    run(a) if a.cmd == "run" else score(a)


if __name__ == "__main__":
    main()
