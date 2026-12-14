# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Machine conditions during a benchmark's jobs: host load, GPU use, foreign GPU processes and GPU-ledger holders,
sampled while the jobs run, then summarised per job (records/benchmarks/cb1-end-to-end.md).

    # every 10 s until stopped: epoch, 1-min load, per GPU (uuid, util %, memory MiB), compute processes
    # (gpu uuid, pid, user, MiB, command), the GPU ledger's held slots (gpulock) -> one JSON line per sample
    python scripts/e2e_conditions.py sample OUT.jsonl [--every 10]
    # per job of a project (its catalog's run_started / seconds): load mean / max, GPU util of the job's GPUs, every
    # GPU process that is not one of this project's job processes (foreign), every ledger holder of another project
    python scripts/e2e_conditions.py summarise PROJECT SAMPLES.jsonl --out conditions.json [--jobs 1 2 3]

A foreign process is one on any GPU that is not a job process of the project (`python -m celeris.scheduler ROOT N`)
nor the harness / scoring; its user and command head are recorded. Ledger holders are recorded raw in the samples
(they may name other projects: the samples stay private). Needs nvidia-smi.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def _smi(args: list[str]) -> list[list[str]]:
    try:
        out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[x.strip() for x in line.split(",")] for line in out.splitlines() if line.strip()]


def _user(pid: int) -> str:
    try:
        import pwd
        return pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
    except (OSError, KeyError):
        return "?"


def _cmd(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")[:300]
    except OSError:
        return ""


def _ppid(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return 0


def _ledger(uuids: list[str]) -> list[dict]:
    """Held slots of the machine's GPU ledger (gpulock): GPU, slot, and the holder's record."""
    try:
        from celeris import gpulock
        led = gpulock.ledger()
        if led is None:
            return []
        out = []
        for u in uuids:
            with led._gate():                          # (a look under the gate: it must not make a claim fail)
                held, _ = led._holders(u)
            out += [dict(gpu=u, **{k: v for k, v in h.items() if isinstance(v, (str, int, float))}) for h in held]
        return out
    except Exception as e:                              # noqa: BLE001 - the sample goes on without the ledger
        return [dict(error=f"{type(e).__name__}: {e}")]


def sample(out: str, every: float):
    while True:
        t = time.time()
        gpus = [dict(uuid=r[0], index=int(r[1]), util=float(r[2] or 0), mem_mib=float(r[3] or 0))
                for r in _smi(["--query-gpu=uuid,index,utilization.gpu,memory.used"]) if len(r) >= 4]
        procs = []
        for r in _smi(["--query-compute-apps=gpu_uuid,pid,used_memory"]):
            if len(r) >= 3 and r[1].isdigit():
                pid = int(r[1])
                procs.append(dict(gpu=r[0], pid=pid, ppid=_ppid(pid), user=_user(pid), mib=float(r[2] or 0),
                                  cmd=_cmd(pid)))
        rec = dict(t=round(t, 1), load1=os.getloadavg()[0], gpus=gpus, procs=procs,
                   ledger=_ledger([g["uuid"] for g in gpus]))
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        time.sleep(max(0.5, every - (time.time() - t)))


def summarise(root: str, samples: str, out: str, jobs=None):
    import celeris as cel
    prj = cel.open(root)
    store = prj.store
    rows = [json.loads(x) for x in open(samples) if x.strip()]
    tab = store.jobs()
    ids = [int(j) for j in jobs] if jobs else [int(i) for i in tab["id"]]
    win = {}
    for jid in ids:
        j = store.job(jid)
        p = j.params or {}
        t0 = float(p.get("run_started") or 0)
        sec = (store.summary_of(j) or {}).get("seconds")
        if t0 and sec:
            win[jid] = (t0, t0 + float(sec), j)
    root = os.path.abspath(root)
    mine = (f"celeris.scheduler {root} ", "e2e_bench.py", "csbench_score.py")    # this project's job processes
    own_pids = {pr["pid"] for r in rows for pr in r["procs"] if any(m in pr.get("cmd", "") for m in mine)}
    res = {}
    for jid, (a, b, j) in win.items():
        rs = [r for r in rows if a <= r["t"] <= b]
        if not rs:
            res[jid] = dict(name=j.name, samples=0)
            continue
        loads = [r["load1"] for r in rs]
        g = (j.params or {}).get("run_gpus") or []
        if isinstance(g, str):
            g = [x for x in g.split(",") if x]
        foreign = {}
        for r in rs:
            for pr in r["procs"]:
                if pr["pid"] in own_pids or pr["user"] == "?":
                    continue
                k = (pr["gpu"][:12], pr["user"], pr["cmd"][:80])
                foreign.setdefault(k, 0)
                foreign[k] += 1
        other = {}                                     # ledger slots held by another project's job (no names kept)
        for r in rs:
            for h in r.get("ledger") or []:
                if "error" in h or root in json.dumps(h):
                    continue
                k = (str(h.get("gpu", ""))[:12], str(h.get("user", "?")))
                other[k] = other.get(k, 0) + 1
        util = {}
        for r in rs:
            for gg in r["gpus"]:
                util.setdefault(gg["index"], []).append(gg["util"])
        res[jid] = dict(name=j.name, type=j.type, seconds=round(b - a, 1), samples=len(rs),
                        load1_mean=round(sum(loads) / len(loads), 2), load1_max=round(max(loads), 2),
                        run_gpus=g, gpu_util_mean={k: round(sum(v) / len(v), 1) for k, v in sorted(util.items())},
                        foreign=[dict(gpu=k[0], user=k[1], cmd=k[2], samples=n) for k, n in foreign.items()],
                        other_ledger_holders=[dict(gpu=k[0], user=k[1], samples=n) for k, n in other.items()])
    with open(out, "w") as f:
        json.dump(dict(cpu_threads=os.cpu_count(), jobs=res), f, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str)[:4000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("out")
    s.add_argument("--every", type=float, default=10.0)
    m = sub.add_parser("summarise")
    m.add_argument("root")
    m.add_argument("samples")
    m.add_argument("--out", required=True)
    m.add_argument("--jobs", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.out, a.every)
    else:
        summarise(a.root, a.samples, a.out, a.jobs)


if __name__ == "__main__":
    main()
