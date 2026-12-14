# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Idle gate of the program comparisons (one sampler, any program): the gate of the cryoSPARC / RELION / Celeris
timing reruns, from the fast-climb harness's gate_cmd.py with a failed query counted as not idle.

Rule. A sampler writes one line every 10 s to SAMPLES (jsonl): the 1-minute load (/proc/loadavg), every GPU's
utilisation and memory, and every compute process on any GPU (nvidia-smi) with its command line and its parents' pids.
A sample whose load or nvidia-smi query fails is kept with ok = false and counts as not idle.
- Before a run (`wait`): the last 5 minutes hold >= 28 samples, all ok, all with load < 8, none with a compute process
  on any GPU, and the newest sample is < 30 s old.
- During a run (`judge`): every sample ok, no compute process on any GPU other than the run's own (matched by pid
  ancestry or a command-line pattern of the process or its parents; a user name counts only for CPU use), the run's
  own GPU process on the configured GPU (`run`), no gap > 30 s between samples, and
  load < 8 - except that a sample with load >= 8 is accepted when the processes other than the run's own used < 1 CPU
  core on average over the 60 s up to it (the run's own threads made the load; recorded). The sampler records each
  process's CPU use over the last interval (/proc/PID/stat) for this. A run that breaks the rule is invalid: kept in
  the record with the reason, and run again.

usage (on the workstation):
  python idle_gate.py sampler SAMPLES                     # daemon (start once, setsid nohup)
  python idle_gate.py wait SAMPLES [--max-wait S]         # blocks until the gate holds; prints JSON (exit 2: timed out)
  python idle_gate.py judge SAMPLES T0 T1 [--own-pid P] [--own-pattern RX] [--uuid U]   # JSON: breaks, summary
  python idle_gate.py run SAMPLES OUT TAG UUID [--max-attempts N] [--project P --label L] -- command ...  ({tag} in the command
  and in L = TAG, or TAG__aN for a repeated attempt; {att} = '' or __aN)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

PERIOD, WINDOW, MIN_SAMPLES, MAX_LOAD, MAX_GAP, MAX_AGE = 10.0, 300.0, 28, 8.0, 30.0, 30.0
# a machine with a desktop session on its GPU: IDLE_GATE_IGNORE = a regex of the desktop's GPU programs (window
# system, remote desktop, browser, viewers), which then do not count as compute processes (recorded with the run)
IGNORE = os.environ.get("IDLE_GATE_IGNORE", "")
MAX_FOREIGN_CORES, BUSY_CORES = 1.0, 0.1
TCK = os.sysconf("SC_CLK_TCK")
_prev = {}
_users = {}


def user_of(uid):
    if uid not in _users:
        try:
            import pwd
            _users[uid] = pwd.getpwuid(int(uid)).pw_name
        except (KeyError, ValueError, ImportError):
            _users[uid] = str(uid)
    return _users[uid]


def cpu_use():
    """(total cores, [busy processes]) over the interval since the previous call (/proc/PID/stat utime + stime)."""
    global _prev
    now, cur, busy, total = time.time(), {}, [], 0.0
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            st = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
            cur[d] = (int(st[11]) + int(st[12]), st[1])
        except (OSError, IndexError, ValueError):
            continue
    if not _prev:                                   # the first call has no interval: no reading (not "nothing busy")
        _prev = dict(t=now, p=cur)
        return None, None
    if _prev:
        dt = max(1e-3, now - _prev["t"])
        for pid, (ticks, ppid) in cur.items():
            old = _prev["p"].get(pid)
            c = (ticks - (old[0] if old is not None else 0)) / TCK / dt     # (a process started in the interval: all its ticks)
            total += c
            if c >= BUSY_CORES:
                try:
                    uid = open(f"/proc/{pid}/status").read().split("Uid:")[1].split()[0]
                except (OSError, IndexError):
                    uid = "?"
                up = ancestry(pid)
                busy.append(dict(pid=pid, cores=round(c, 2), user=user_of(uid), cmd=cmd_of(pid)[:120], up=up,
                                 upcmd=" | ".join(cmd_of(x)[:100] for x in up[1:5])))
    _prev = dict(t=now, p=cur)
    return round(total, 2), busy


def smi(query):
    try:
        r = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return [[x.strip() for x in ln.split(",")] for ln in r.stdout.strip().splitlines() if ln.strip()]


def ancestry(pid):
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


def cmd_of(pid):
    try:
        return open(f"/proc/{pid}/cmdline").read().replace("\0", " ").strip()[:300]
    except OSError:
        return ""


def sample():
    s = dict(t=time.time(), ok=True)
    try:
        s["load1"] = float(open("/proc/loadavg").read().split()[0])
    except (OSError, ValueError, IndexError):
        s.update(ok=False, load1=None)
    gpus = smi("--query-gpu=index,uuid,utilization.gpu,memory.used")
    apps = smi("--query-compute-apps=gpu_uuid,pid,used_memory")
    if gpus is None or apps is None:
        s["ok"] = False
    s["gpus"] = [dict(i=g[0], uuid=g[1], util=g[2], mem=g[3]) for g in gpus or [] if len(g) >= 4]
    s["apps"] = []
    for a in apps or []:
        if len(a) >= 2:
            up = ancestry(a[1])
            try:
                cwd = os.readlink(f"/proc/{a[1]}/cwd")
            except OSError:
                cwd = ""
            s["apps"].append(dict(uuid=a[0], pid=a[1], mem=a[2] if len(a) > 2 else "", cmd=cmd_of(a[1]), up=up,
                                  upcmd=" | ".join(cmd_of(x)[:100] for x in up[1:5]), cwd=cwd))
    try:
        cpu, busy = cpu_use()
        if busy is not None:
            s["cpu"], s["busy"] = cpu, busy
    except Exception as e:  # noqa: BLE001 - recorded; a sample without "busy" makes the CPU excuse fail closed
        s["cpu_error"] = str(e)[:100]
    return s


def read(path, t0, t1=None):
    out = []
    try:
        with open(path) as f:
            back = int(max(0.0, time.time() - t0) / PERIOD * 8000) + 200_000   # ~8 kB per sample at most
            f.seek(max(0, os.path.getsize(path) - back))
            if f.tell():
                f.readline()                                  # a partial first line
            for ln in f:
                try:
                    h = json.loads(ln)
                except ValueError:
                    continue
                if h["t"] >= t0 and (t1 is None or h["t"] <= t1):
                    out.append(h)
    except OSError:
        pass
    return out


def is_own(a, own_pids, own_rx, uuid=None, own_users=()):
    """A process of the run: by pid ancestry, or own_rx in its command line or its parents'; own_users only for CPU
    records (`busy`), never for GPU processes (another job of the same program's user on a GPU is foreign)."""
    if uuid and a.get("uuid") != uuid:
        return False
    if own_pids and set(own_pids) & set(a.get("up") or [a["pid"]]):
        return True
    if own_users and "cores" in a and a.get("user") in own_users:
        return True
    return bool(own_rx and any(re.search(own_rx, a.get(k) or "") for k in ("cmd", "upcmd", "cwd")))


def foreign_cores(ctx, h, own_pids, own_rx, own_users):
    """Mean CPU cores of the processes other than the run's own over the 60 s up to sample h (ctx: the samples from a
    minute before the run's start on)."""
    win = [x for x in ctx if h["t"] - 60 <= x["t"] <= h["t"]]
    if not win or any("busy" not in x for x in win):  # a sample without a CPU reading: no excuse (fails closed)
        return None
    return sum(sum(b["cores"] for b in x["busy"] if not is_own(b, own_pids, own_rx, None, own_users))
               for x in win) / len(win)


def breaks(w, t0, t1, own_pids=(), own_rx=None, uuid=None, own_users=(), info=None, ctx=None):
    """Why the samples w (t0..t1) break the idle rule ([] = they keep it). ctx: w plus the minute before t0, for the
    other processes' CPU over the minute before each high-load sample."""
    why = []
    if not w:
        return ["no samples"]
    ctx = w if ctx is None else ctx
    if any(not h["ok"] for h in w):
        why.append(f"{sum(not h['ok'] for h in w)} failed load / nvidia-smi queries")
    hi = [h for h in w if h["ok"] and h["load1"] is not None and h["load1"] >= MAX_LOAD]
    if hi:
        if own_pids or own_rx or own_users:           # during a run: who made the load
            fc = [(h["load1"], foreign_cores(ctx, h, own_pids, own_rx, own_users)) for h in hi]
            bad = [(ld, c) for ld, c in fc if c is None or c >= MAX_FOREIGN_CORES]
            if info is not None:
                info["load_ge_8_samples"] = len(hi)
                info["load_ge_8_foreign_cores_max"] = max((c for _, c in fc if c is not None), default=None)
            if bad:
                why.append(f"1-min load >= {MAX_LOAD:g} with other processes' CPU in {len(bad)} samples "
                           f"(load max {max(ld for ld, _ in bad):.2f}, other cores max "
                           f"{max((c for _, c in bad if c is not None), default=float('nan')):.2f})")
        else:
            why.append(f"1-min load >= {MAX_LOAD:g} in {len(hi)} samples (max {max(h['load1'] for h in hi):.2f})")
    ts = [t0] + [h["t"] for h in w] + [t1]
    gap = max(b - a for a, b in zip(ts, ts[1:]))
    if gap > MAX_GAP:
        why.append(f"sampler gap {gap:.0f} s")
    foreign = sorted({(a["uuid"][4:12], a["pid"], (a.get("cmd") or "")[:80]) for h in w for a in h["apps"]
                      if not is_own(a, own_pids, own_rx, uuid)
                      and not (IGNORE and re.search(IGNORE, a.get("cmd") or ""))})
    if foreign:
        why.append(f"other compute process(es) on the GPUs: {foreign[:4]}")
    return why


def summary(w, uuid=None, own_pids=(), own_rx=None, own_users=()):
    ld = [h["load1"] for h in w if h["ok"] and h["load1"] is not None]
    fc = [sum(b["cores"] for b in h["busy"] if not is_own(b, own_pids, own_rx, None, own_users)) for h in w if "busy" in h]
    oc = [sum(b["cores"] for b in h["busy"] if is_own(b, own_pids, own_rx, None, own_users)) for h in w if "busy" in h]
    gu = [float(g["util"]) for h in w for g in h["gpus"] if g["uuid"] == uuid and g["util"] not in ("", "[N/A]")]
    own_on = sorted({a["uuid"] for h in w for a in h["apps"] if is_own(a, own_pids, own_rx)})
    return dict(samples=len(w), load1_max=max(ld, default=None), load1_mean=round(sum(ld) / len(ld), 2) if ld else None,
                gpu_util_mean=round(sum(gu) / len(gu), 1) if gu else None, own_process_gpus=own_on,
                other_cores_mean=round(sum(fc) / len(fc), 2) if fc else None, other_cores_max=max(fc, default=None),
                own_cores_mean=round(sum(oc) / len(oc), 2) if oc else None)


def gate(path, max_wait=None, say=print):
    t_start, n = time.time(), 0
    while True:
        now = time.time()
        w = read(path, now - WINDOW)
        why = breaks(w, now - WINDOW, now) if len(w) >= MIN_SAMPLES else [f"{len(w)} of {MIN_SAMPLES} samples"]
        if w and now - w[-1]["t"] > MAX_AGE:
            why.append("sampler not running")
        if not why:
            return dict(waited_s=round(now - t_start), window=summary(w), ignored_gpu_programs=IGNORE or None)
        if max_wait and now - t_start > max_wait:
            return dict(waited_s=round(now - t_start), timeout=True, why=why)
        if n % 15 == 0:
            say("gate waiting:", "; ".join(why))
        n += 1
        time.sleep(20)


def job_times(project, label):
    """run_started / run_finished / summary seconds of the Celeris job with this label (gate_cmd.py's job_of)."""
    import glob
    best = None
    for d in sorted(glob.glob(f"{project}/jobs/*")):
        try:
            j = json.load(open(f"{d}/job.json"))
        except (OSError, ValueError):
            continue
        if j.get("label") in (label, re.sub(r"_+", "_", label)):      # (Celeris folds repeated underscores in labels)
            s = {}
            try:
                s = json.load(open(f"{d}/summary.json"))
            except (OSError, ValueError):
                pass
            p = j.get("params", {})
            best = dict(job=os.path.basename(d), status=j.get("status"), rs=p.get("run_started"),
                        rf=p.get("run_finished"), seconds=s.get("seconds"), res=s.get("resolution_a"),
                        res_i=s.get("resolution_interp_a"))
    return best


def _own_pattern(cmd):
    """The run's own processes started outside its process tree, by a job-specific identifier: a RELION step of
    scripts/relion_compare.py (its MPI ranks run in that set's RELION project folder: matched by working directory), or a
    RELION Class3D of rel_class3d.sh (its output folder in the command line). None for anything else."""
    for i, x in enumerate(cmd):
        if x.endswith("relion_compare.py") and i + 2 < len(cmd) and cmd[i + 1] == "relion":
            root = cmd[cmd.index("--root") + 1] if "--root" in cmd else os.environ.get("RELION_COMPARE_ROOT", "")
            return re.escape(os.path.join(root, "relion", cmd[i + 2])) + "$" if root else None
        if x.endswith("rel_class3d.sh") and i + 2 < len(cmd):
            return re.escape(cmd[i + 2].rstrip("/") + "/run")
    return None


def cmd_run(a):
    logf = open(a.out + ".log", "a")

    def say(*x):
        logf.write(time.strftime("%F %T ") + " ".join(str(v) for v in x) + "\n")
        logf.flush()

    # processes the command starts outside its own process tree (MPI launchers start their ranks from a daemon):
    # --own-pattern, or for a RELION run of this study the RELION build's bin folder (RELION_COMPARE_RELION)
    own_rx = a.own_pattern or _own_pattern(a.cmd)
    for k in range(1, a.max_attempts + 1):
        tag = a.tag if k == 1 else f"{a.tag}__a{k}"
        g = gate(a.samples, say=say)
        att = "" if k == 1 else f"__a{k}"
        cmd = [x.replace("{tag}", tag).replace("{att}", att) for x in a.cmd]
        say("start", tag, cmd)
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=open(f"{a.out}.{tag}.out", "w"), stderr=subprocess.STDOUT)
        rc = p.wait()
        t1 = time.time()
        time.sleep(PERIOD + 2)
        ctx = read(a.samples, t0 - 60, t1)
        w = [h for h in ctx if h["t"] >= t0]
        info = {}
        why = breaks(w, t0, t1, own_pids=[str(p.pid)], own_rx=own_rx, uuid=a.uuid, info=info, ctx=ctx)
        rec = dict(tag=tag, attempt=k, rc=rc, started=time.strftime("%F %T", time.localtime(t0)),
                   harness_wall_s=round(t1 - t0, 1), gate=g, during=dict(summary(w, a.uuid, [str(p.pid)], own_rx), **info),
                   own_pattern=own_rx, ignored_gpu_programs=IGNORE or None,
                   breaks=why)
        if a.project and a.label:
            j = job_times(a.project, a.label.replace("{tag}", tag).replace("{att}", att))
            rec["job"] = j
            if j and j.get("rs") and j.get("rf"):
                rec["process_s"] = round(j["rf"] - j["rs"], 1)
        if rc != 0:
            rec["breaks"].append(f"command exit status {rc}")
        if a.project and a.label and (rec.get("job") or {}).get("status") != "finished":
            rec["breaks"].append(f"job {(rec.get('job') or {}).get('job')} status {(rec.get('job') or {}).get('status')}")
        if a.cpu_only:
            if rec["during"]["own_process_gpus"]:
                rec["breaks"].append(f"a CPU-only run with a GPU process on {rec['during']['own_process_gpus']}")
        elif a.uuid and rec["during"]["own_process_gpus"] != [a.uuid]:
            rec["breaks"].append(f"the run's own GPU process seen on {rec['during']['own_process_gpus']}, not on "
                                 f"the configured GPU")
        rec["valid"] = not rec["breaks"]
        open(a.out + ".jsonl", "a").write(json.dumps(rec) + "\n")
        say("done", tag, "valid" if rec["valid"] else f"INVALID {why}", rec.get("process_s"))
        if rec["valid"] or rc != 0:
            return 0 if rec["valid"] else 1
    return 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    s = sub.add_parser("sampler")
    s.add_argument("samples")
    s = sub.add_parser("wait")
    s.add_argument("samples")
    s.add_argument("--max-wait", type=float)
    s = sub.add_parser("judge")
    s.add_argument("samples")
    s.add_argument("t0", type=float)
    s.add_argument("t1", type=float)
    s.add_argument("--own-pid", action="append", default=[])
    s.add_argument("--own-pattern")
    s.add_argument("--uuid")
    s.add_argument("--own-user", action="append", default=[])
    s = sub.add_parser("run")
    s.add_argument("samples")
    s.add_argument("out")
    s.add_argument("tag")
    s.add_argument("uuid")
    s.add_argument("--max-attempts", type=int, default=3)
    s.add_argument("--own-pattern", help="command-line regex of the run's processes started outside its process tree")
    s.add_argument("--cpu-only", action="store_true", help="the run uses no GPU (UUID: the card it would otherwise use)")
    s.add_argument("--project")
    s.add_argument("--label", help="the label of the Celeris job the command makes in --project ({tag} = the run's tag)")
    argv = sys.argv[1:]
    cmd = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    a.cmd = cmd
    if a.cmd_name == "sampler":
        with open(a.samples, "a") as f:
            while True:
                t = time.time()
                f.write(json.dumps(sample()) + "\n")
                f.flush()
                time.sleep(max(0.5, PERIOD - (time.time() - t)))
    elif a.cmd_name == "wait":
        g = gate(a.samples, a.max_wait, say=lambda *x: print(time.strftime("%F %T"), *x, file=sys.stderr, flush=True))
        print(json.dumps(g))
        sys.exit(2 if g.get("timeout") else 0)
    elif a.cmd_name == "judge":
        ctx = read(a.samples, a.t0 - 60, a.t1)
        w = [h for h in ctx if h["t"] >= a.t0]
        info = {}
        why = breaks(w, a.t0, a.t1, a.own_pid, a.own_pattern, a.uuid, a.own_user, info, ctx=ctx)
        print(json.dumps(dict(breaks=why, summary=dict(summary(w, a.uuid, a.own_pid, a.own_pattern, a.own_user),
                                                       **info), ignored_gpu_programs=IGNORE or None)))
    else:
        sys.exit(cmd_run(a))


if __name__ == "__main__":
    main()
