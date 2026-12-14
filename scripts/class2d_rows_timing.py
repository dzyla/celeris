# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Idle-protocol times of the Celeris 2D rows of the cryoSPARC comparison, with the particle size the comparison states:
one command per case, the arm run until
--repeats valid runs back to back on one GPU, the median reported.

usage (one case per command):
  python scripts/class2d_rows_timing.py CASE --config PRIVATE.json --gpu GPU-UUID --work DIR \
      [--repeats 3] [--max-attempts 6] [--seed 0] [--default-k] --out CASE.json

CASE (anonymous IDs of the record; the comparison's mask = its scoring diameter, and cryoSPARC's K):
  v1   39,352 particles: mask 160 A, K 50, <= 500 particles per class scored, matched count 300
  v2   10,113 particles: mask 160 A, K 50, <= 500, matched 200
  v3    4,452 particles: mask 200 A, K 20, <= 1,000, matched 150
PRIVATE.json (kept on the compute host, never in the repository or the record): {"v1": {"star": ..., "project_dir":
...}, ...}. --default-k: Class2D's own K (min_per_class 250) instead of cryoSPARC's (min_per_class 0).

Idle protocol (the gate the cryoSPARC comparison's timing reruns use): a sampler records every 10 s the 1-minute load
(/proc/loadavg), every GPU's utilisation and memory and every compute process (nvidia-smi); a sample whose query fails
counts as not idle. A repeat starts only when the last 5 minutes hold >= 28 samples, all with load < 8, all queries
good and no compute process on any GPU. During the repeat the same holds for every sample except the repeat's own
process on its GPU; a repeat that breaks it (load >= 8, another compute process on any GPU, a failed query) is marked
invalid, kept in the record and run again, up to --max-attempts in all. Samples go to OUT.samples.jsonl beside OUT.

Each repeat: a new Celeris project under --work (ImportParticles in place, then Class2D inline: scripts/class2d_gap.py
run), CUDA_VISIBLE_DEVICES = the GPU's UUID (CUDA_DEVICE_ORDER=PCI_BUS_ID). Time = the Class2D job's seconds (its
summary: process start to outputs written, the boundary of the comparison's Celeris rows) and the run log's
"[done] ... in X s" (the classification alone). The record (OUT): every attempt (valid or not, why), its windows, the
median of the valid ones and that run's scores (evaluate_cs: population-weighted / median / best FRC 0.143, band FRC
20 A - Nyquist, effective classes), and the commit (CELERIS_COMMIT, else git describe).
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

CASES = dict(v1=dict(mask=160.0, k=50, per_class=500, equal=300),
             v2=dict(mask=160.0, k=50, per_class=500, equal=200),
             v3=dict(mask=200.0, k=20, per_class=1000, equal=150))
HERE = os.path.dirname(os.path.abspath(__file__))
PERIOD, WINDOW, MIN_SAMPLES, MAX_LOAD = 10.0, 300.0, 28, 8.0
TEST_GATE = False        # --test-gate: 30 s window, 3 samples, load < 1000, other GPUs' processes allowed (smoke tests
                         # on a shared cluster only: recorded as such, never a timing)


def smi(query: str):
    """nvidia-smi rows, or None when the query fails (counts as not idle)."""
    try:
        r = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return [[x.strip() for x in ln.split(",")] for ln in r.stdout.strip().splitlines() if ln.strip()]


def ancestry(pid: str) -> list:
    """pid and its parents' pids (/proc), so a repeat's own GPU process is known however deep it was started."""
    out, cur = [], str(pid)
    for _ in range(32):
        out.append(cur)
        try:
            ppid = open(f"/proc/{cur}/stat").read().rsplit(")", 1)[1].split()[1]
        except (OSError, IndexError):
            break
        if ppid in ("0", "1") or ppid == cur:
            break
        cur = ppid
    return out


def sample() -> dict:
    s = dict(t=time.time(), ok=True)
    try:
        s["load1"] = float(open("/proc/loadavg").read().split()[0])
    except (OSError, ValueError, IndexError):
        s.update(ok=False, load1=None)
    gpus, apps = smi("--query-gpu=index,uuid,utilization.gpu,memory.used"), smi("--query-compute-apps=gpu_uuid,pid")
    if gpus is None or apps is None:
        s["ok"] = False
    s["gpus"] = [dict(i=g[0], uuid=g[1], util=g[2], mem=g[3]) for g in gpus or [] if len(g) >= 4]
    s["apps"] = [dict(uuid=a[0], pid=a[1], up=ancestry(a[1])) for a in apps or [] if len(a) >= 2]
    return s


class Sampler(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.hist, self.f, self.lock = [], open(path, "a"), threading.Lock()

    def run(self):
        while True:
            s = sample()
            with self.lock:
                self.hist.append(s)
                del self.hist[:-20000]
            self.f.write(json.dumps(s) + "\n")
            self.f.flush()
            time.sleep(PERIOD)

    def window(self, t0, t1):
        with self.lock:
            return [h for h in self.hist if t0 <= h["t"] <= t1]


def breaks(w, own=frozenset(), uuid=None):
    """Why the samples w break the idle rule ([] = they keep it). own: pids allowed on GPU uuid (the repeat's)."""
    why = []
    if any(not h["ok"] for h in w):
        why.append("a load or nvidia-smi query failed")
    if any((h["load1"] or 0) >= MAX_LOAD for h in w if h["ok"]):
        why.append(f"1-min load >= {MAX_LOAD:g} (max {max(h['load1'] or 0 for h in w):.2f})")
    foreign = {(a["uuid"], a["pid"]) for h in w for a in h["apps"]
               if not (a["uuid"] == uuid and own & set(a.get("up") or [a["pid"]]))}
    if foreign:
        why.append(f"{len(foreign)} other compute process(es) on the GPUs")
    return why


def summary(w, uuid):
    gu = [float(g["util"]) for h in w for g in h["gpus"] if g["uuid"] == uuid and g["util"] not in ("", "[N/A]")]
    ld = [h["load1"] for h in w if h["ok"] and h["load1"] is not None]
    return dict(samples=len(w), load1_max=max(ld, default=None), load1_mean=round(sum(ld) / len(ld), 2) if ld else None,
                gpu_util_mean=round(sum(gu) / len(gu), 1) if gu else None)


def gate(sm, log):
    n = 0
    while True:
        w = sm.window(time.time() - WINDOW, time.time())
        why = breaks(w) if len(w) >= MIN_SAMPLES else [f"{len(w)} of {MIN_SAMPLES} samples"]
        if TEST_GATE and len(w) >= MIN_SAMPLES:       # (--test-gate: a smoke test on a shared machine)
            why = [x for x in why if "other compute" not in x]
        if not why:
            return w
        if n % 15 == 0:
            log(f"gate waiting: {'; '.join(why)}")
        n += 1
        time.sleep(20)


def commit():
    c = os.environ.get("CELERIS_COMMIT", "")
    if c:
        return c
    r = subprocess.run(["git", "-C", os.path.dirname(HERE), "describe", "--always", "--dirty"], capture_output=True,
                       text=True)
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--config", required=True, help="private JSON: case -> star, project_dir")
    ap.add_argument("--gpu", required=True, help="the GPU's UUID (nvidia-smi -L)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-attempts", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--default-k", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-gate", action="store_true", help="smoke test only: a relaxed gate, recorded as such")
    a = ap.parse_args()
    global WINDOW, MIN_SAMPLES, MAX_LOAD, TEST_GATE
    if a.test_gate:
        WINDOW, MIN_SAMPLES, MAX_LOAD, TEST_GATE = 30.0, 3, 1000.0, True
    arm, data = CASES[a.case], json.load(open(a.config))[a.case]
    settings = dict(diameter_a=arm["mask"], **({} if a.default_k else dict(min_per_class=0)))
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.gpu, PYTHONUNBUFFERED="1")
    env.setdefault("PYTHONPATH", os.path.dirname(HERE))
    os.makedirs(a.work, exist_ok=True)
    logf = open(a.out + ".log", "a")

    def log(msg):
        logf.write(time.strftime("%F %T ") + msg + "\n")
        logf.flush()
        print(msg, flush=True)
    sm = Sampler(a.out + ".samples.jsonl")
    sm.start()
    attempts, valid = [], []
    while len(valid) < a.repeats and len(attempts) < a.max_attempts:
        i = len(attempts)
        before = gate(sm, log)
        root = os.path.join(a.work, f"{a.case}_a{i}")
        if os.path.exists(root):
            raise SystemExit(f"{root} exists: give a new --work")
        res = root + ".json"
        cmd = [sys.executable, os.path.join(HERE, "class2d_gap.py"), "run", root, "--star", data["star"],
               "--project-dir", data.get("project_dir", ""), "--label", "row", "--k", str(arm["k"]),
               "--engine", json.dumps(dict(seed=a.seed)), "--settings", json.dumps(settings),
               "--eval-diameter", str(arm["mask"]), "--per-class", str(arm["per_class"]), "--equal", str(arm["equal"]),
               "--case", a.case, "--out", res]
        log(f"attempt {i}: start")
        t0 = time.time()
        with open(root + ".log", "w") as lg:
            p = subprocess.Popen(cmd, env=env, stdout=lg, stderr=subprocess.STDOUT)
            rc = p.wait()
        t1 = time.time()
        time.sleep(PERIOD + 1)                        # (the last sample of the run)
        during = sm.window(t0, t1 + PERIOD)
        why = breaks(during, own={str(p.pid)}, uuid=a.gpu)
        if TEST_GATE:
            why = [x for x in why if "other compute" not in x]
        rec = dict(attempt=i, rc=rc, driver_wall_s=round(t1 - t0, 1), before=summary(before, a.gpu),
                   during=summary(during, a.gpu), invalid=why or None)
        if rc == 0:
            r = json.load(open(res))
            logs = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(root, "jobs")) for f in fs
                    if f.endswith("_run.log") and "class2d" in dp]
            m = re.findall(r"\[done\] \d+ iterations in ([0-9.]+)s", open(logs[0]).read()) if logs else []
            gname = next((g for g in (smi("--query-gpu=uuid,name") or []) if g and g[0] == a.gpu), ["", ""])[1]
            rec.update(seconds=r.get("seconds"), classification_s=float(m[-1]) if m else None, gpu=gname,
                       classes=r["all"]["classes"], frc_weighted_a=round(r["all"]["frc_weighted_a"], 2),
                       frc_median_a=round(r["all"]["frc_median_a"], 2), frc_best_a=round(r["all"]["frc_best_a"], 2),
                       band_weighted=round(r["all"]["band_weighted"], 3),
                       effective_classes=round(r["all"]["effective_classes"], 1))
        else:
            rec["invalid"] = (rec["invalid"] or []) + [f"class2d_gap.py run failed (rc {rc}): see {os.path.basename(root)}.log"]
        attempts.append(rec)
        if not rec["invalid"]:
            valid.append(rec)
        log(json.dumps(rec))
    sec = [x["seconds"] for x in valid]
    out = dict(case=a.case, mask_a=arm["mask"], k=arm["k"], default_k=a.default_k, seed=a.seed,
               rule=dict(period_s=PERIOD, window_s=WINDOW, min_samples=MIN_SAMPLES, max_load1=MAX_LOAD,
                         compute_processes="none on any GPU (the repeat's own on its GPU during it)",
                         test_gate=TEST_GATE),
               attempts=attempts, valid=len(valid), commit=commit())
    if valid:
        med = statistics.median(sec)
        mid = min(valid, key=lambda x: (abs(x["seconds"] - med), x["attempt"]))
        out.update(median_seconds=med, median_run={k: mid[k] for k in (
            "attempt", "seconds", "classification_s", "classes", "frc_weighted_a", "frc_median_a", "frc_best_a",
            "band_weighted", "effective_classes")})
    json.dump(out, open(a.out, "w"), indent=1)
    log(f"{a.case}: {len(valid)} valid of {len(attempts)} attempts" + (f", median {out['median_seconds']:.1f} s of {sec}"
                                                                        if valid else ""))
    if len(valid) < a.repeats:
        raise SystemExit(f"only {len(valid)} valid repeats of {a.repeats} in {len(attempts)} attempts")


if __name__ == "__main__":
    main()
