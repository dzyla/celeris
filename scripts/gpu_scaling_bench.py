# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The same jobs on the same data at the same commit on several GPUs (records/benchmarks/gpu-scaling.md).

    gpu_scaling_bench.py setup ROOT DATA         imports (once, by label) and the case-D consensus Reconstruct
    gpu_scaling_bench.py job ROOT DATA JOB TAG   one timed job in this process on GPU 0 of CUDA_VISIBLE_DEVICES; its row
                                                 is printed as "ROW {...}" (the series writes it)
    gpu_scaling_bench.py series ROOT DATA --card NAME --uuid UUID [--index I] [--gate] [--reps 3] [--jobs a,b]
                                                 a warm-up pass (not counted), then --reps passes over the jobs, each
                                                 job its own process; load, GPU use and compute processes of every GPU
                                                 sampled every 5 s; --gate: the idle protocol before each run (1-min
                                                 load < 8 and no compute process on any GPU for 5 min; with
                                                 GPU_SCALING_CI=pattern also no process matching it;
                                                 GPU_SCALING_LOAD: another load limit than 8; GPU_SCALING_GATE_S:
                                                 how long it must hold (300 s); GPU_SCALING_MINFREE_GB: host
                                                 MemAvailable asked for; GPU_SCALING_RSS_MAX_GB: a job holding more
                                                 is stopped; GPU_SCALING_LOCKS: the jobs' GPU ledger (on / off);
                                                 GPU_SCALING_DESK=regex: the desktop's GPU processes do not count),
                                                 a run that
                                                 was not clean (another process on any GPU, other runnable tasks
                                                 >= 8 on average, a CI process) is run again (<= 3 more times)
    gpu_scaling_bench.py scoreconfig JOB MODEL SYM BAND_LO BAND_HI OUT.json --base CARD RESULT_DIR...
                                                 a scripts/csbench_score.py config of every card's median refine_A /
                                                 refine_C run (RESULT_DIR: rows_*.jsonl + that run's maps under
                                                 jobs/<name>/maps/), reference = the base card's map
    gpu_scaling_bench.py record RESULT_DIR... --out RECORD.json [--base CARD] [--scores SCORE.json...]
                                                 every card's rows (RESULT_DIR: rows_*.jsonl, jobs/<name>/summary.json)
                                                 -> one public record (medians, relative speed, each run's result
                                                 numbers; with --scores the map-model numbers of csbench_score.py
                                                 --dock-once)

DATA is the bundle (checked against its MANIFEST.sha256 before a series):
    hcn1/{hcn1_particles.star, hcn1_ini.mrc, stacks/}       case A: 39,352 particles, C4
    bgal/{bgal_particles.star, bgal_ini.mrc, stacks/}       case B: 4,452 particles, D2
    bg153/{bgalfull_015.star, bgalfull_ini.mrc, stacks/}    case C: 153,345 particles at 320 px, D2
    e10076/{particles.star, particles.mrcs, truth.json, state.npy, major_*.mrc}   case D: 80,511 particles, 5 labelled states
    movies/{*.tiff, gain.mrc}                               case E: 24 TIFF movies (0.885 A/px, 200 kV, 30.6 e/A^2)

Jobs (Celeris defaults except the inputs and the settings named):
    class2d_A     Class2D K 50, case A
    class2d_B     Class2D K 20, case B (InitialModel's input)
    initmodel_B   InitialModel D2 from class2d_B of the same pass
    refine_A      Refine3D C4 from case A's start map (global search first)
    refine_C      Refine3D D2 from case C's start map
    class3d_D     Class3D K 5 at the consensus poses, seed 0; adjusted Rand index against the published classes
    motionctf_E   MotionCtf of the 24 movies (preset "Match RELION (TIFF, flip y)": flip_y), gain, 200 kV, Cs 1.4

Host memory: every job sees the same budget (--host-gb, default 64) as if it ran under a cgroup limit of that size,
so the size-dependent choices (stores in RAM or on disk) are the same on every machine; the stacks' page cache is
kept (as without a limit), so after the warm-up pass the particle jobs read their stacks from memory on every machine.
MotionCtf drops each movie's pages after reading it (always): it reads its movies from the disk in every pass.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

JOBS = ("class2d_A", "class2d_B", "initmodel_B", "refine_A", "refine_C", "class3d_D", "motionctf_E")
UNITS = {"class2d_A": 39352, "class2d_B": 4452, "initmodel_B": 4452, "refine_A": 39352, "refine_C": 153345,
         "class3d_D": 80511, "motionctf_E": 24}         # particles (movies for motionctf_E) per job: throughput
MOVIE = dict(apix=0.885, kv=200.0, cs_mm=1.4, amp_contrast=0.1, dose_total=30.6, flip_y=True)


# ------------------------------------------------------------------------------------------------ in the job process
def _budget(gb: float):
    """Every host-memory size decision sees gb as if it were the process's cgroup limit (the tighter of it and a real
    limit), while the particle stacks' page cache is kept as on a machine without a limit (sources.chunks drops it
    after each read only under a cgroup limit): after the warm-up pass every job reads its stacks from memory."""
    from celeris import gpu
    real = gpu._ram
    limit = int(gb * (1 << 30))

    def rss():
        try:
            with open("/proc/self/statm") as fh:
                return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except OSError:
            return 0

    def capped(cgroup=True):
        avail, total = real(cgroup)
        if not cgroup:
            return avail, total
        return min(avail, max(0, limit - rss())), min(total, limit)
    gpu._ram = capped
    gpu.cgroup_memory = lambda *a, **k: None


def _open(root):
    import celeris as cel
    return cel.open(root, create=True)


def _find(prj, label, typ):
    for _, row in prj.jobs(type=typ).iterrows():
        if row.get("label") == label and row.get("status") == "finished":
            return prj.job(int(row["id"]))
    return None


def _gpus():
    """The card in the GPU ledger's numbering (CELERIS_GPU_MAP: its nvidia-smi index), else visible GPU 0."""
    return os.environ.get("CELERIS_GPU_MAP") or "0"


NEEDS = {"class2d_A": ("imp_A",), "class2d_B": ("imp_B",), "initmodel_B": ("imp_B",), "refine_A": ("imp_A", "map_A"),
         "refine_C": ("imp_C", "map_C"), "class3d_D": ("imp_D", "cons_D"), "motionctf_E": ("mov_E",)}   # setup's jobs


def cmd_setup(a):
    prj = _open(a.root)
    d = a.data
    need = [("imp_A", "ImportParticles", dict(path=f"{d}/hcn1/hcn1_particles.star", project_dir=f"{d}/hcn1/stacks")),
            ("imp_B", "ImportParticles", dict(path=f"{d}/bgal/bgal_particles.star", project_dir=f"{d}/bgal/stacks")),
            ("imp_C", "ImportParticles", dict(path=f"{d}/bg153/bgalfull_015.star", project_dir=f"{d}/bg153/stacks")),
            ("imp_D", "ImportParticles", dict(path=f"{d}/e10076/particles.star", invert="no", particle_a=280.0)),
            ("map_A", "ImportMap", dict(path=f"{d}/hcn1/hcn1_ini.mrc", sym="C4")),
            ("map_C", "ImportMap", dict(path=f"{d}/bg153/bgalfull_ini.mrc", sym="D2")),
            ("mov_E", "Import", dict(movies=f"{d}/movies/*.tiff"))]
    want = {lab for j in (a.jobs.split(",") if a.jobs else JOBS) for lab in NEEDS[j]}
    for label, typ, kw in need:
        if label not in want:
            continue
        src = kw.get("path") or kw.get("movies", "")
        if not glob.glob(src):                       # a bundle copied case by case: that case later (its jobs fail)
            print("setup", label, "skipped: no", src, flush=True)
            continue
        if _find(prj, label, typ) is None:
            r = prj.run(typ, label=label, log=False, inline=True, **kw)
            print("setup", label, r.status, flush=True)
            assert r.status == "finished", (label, r.status)
    if ("cons_D" in want and _find(prj, "cons_D", "Reconstruct") is None
            and _find(prj, "imp_D", "ImportParticles") is not None):
        r = prj.run("Reconstruct", particles=_find(prj, "imp_D", "ImportParticles"), gpus=_gpus(), label="cons_D",
                    log=False, inline=True)
        assert r.status == "finished", r.status
    print("SETUP done", flush=True)


def _ari(a, b):
    """Adjusted Rand index (scripts/hetero_bench.py's, here so that the job process needs only the package)."""
    import numpy as np
    from scipy.special import comb
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    ct = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(ct, (a, b), 1)
    s = comb(ct, 2).sum()
    sa, sb = comb(ct.sum(1), 2).sum(), comb(ct.sum(0), 2).sum()
    e = sa * sb / comb(len(a), 2)
    return float((s - e) / (0.5 * (sa + sb) - e))


def _match(truth, lab, K):
    """Classes matched one-to-one to states (Hungarian on the overlap; hetero_bench.match): precision / recall."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    C = max(K, int(lab.max()) + 1)
    ct = np.zeros((K, C), int)
    ok = lab >= 0
    np.add.at(ct, (truth[ok], lab[ok]), 1)
    r, c = linear_sum_assignment(-ct)
    out = []
    for k in range(K):
        j = int(c[list(r).index(k)])
        tp = ct[k, j]
        out.append(dict(state=k, cls=j, precision=round(float(tp / max(ct[:, j].sum(), 1)), 4),
                        recall=round(float(tp / max(ct[k].sum(), 1)), 4)))
    return out


def _quality(job, r, prj, a):
    s = r.summary or {}
    q = {k: s.get(k) for k in ("resolution_a", "resolution_interp_a", "n_classes", "classes", "particles",
                               "frc_res_a", "mean_frc_res_a", "micrographs") if s.get(k) is not None}
    if job == "class3d_D":
        import numpy as np
        tr = json.load(open(os.path.join(a.data, "e10076", "truth.json")))
        truth = np.load(os.path.join(a.data, "e10076", "state.npy")).astype(int)
        t = r.particles()
        lab = np.full(tr["n"], -1, np.int64)
        idx = np.array([int(str(v).split("@")[0]) - 1 for v in t["image"]])
        lab[idx] = np.asarray(t["cls" if "cls" in t else "class"], np.int64)
        ok = lab >= 0
        m = _match(truth, lab, len(tr["states"]))
        q.update(ari=round(_ari(truth[ok], lab[ok]), 4), class_sizes=[int(v) for v in np.bincount(lab[ok])],
                 recall=[s_["recall"] for s_ in m], precision=[s_["precision"] for s_ in m])
    if job == "motionctf_E":
        try:
            t = r.read("micrographs") if hasattr(r, "read") else None
        except Exception:                               # noqa: BLE001 - the quality numbers are extras
            t = None
        if t is not None and len(t):
            for col in ("defocus_u", "ctf_res_a", "ctf_fit_res_a", "total_motion_a"):
                if col in t:
                    q[f"median_{col}"] = round(float(t[col].median()), 2)
            q["micrographs"] = int(len(t))
    return q


def _class2d_b(prj, tag):
    """InitialModel's input: the last finished class2d_B of the same pass (a retried pass's r1x1 counts as r1)."""
    base = tag.split("x")[0]
    best = None
    for _, row in prj.jobs(type="Class2D").iterrows():
        lab = str(row.get("label") or "")
        if row.get("status") == "finished" and (lab == f"class2d_B_{base}" or lab.startswith(f"class2d_B_{base}x")):
            if best is None or int(row["id"]) > best:
                best = int(row["id"])
    return prj.job(best) if best is not None else None


def cmd_job(a):
    _budget(a.host_gb)
    import torch
    prj = _open(a.root)
    imp = {k: _find(prj, f"imp_{k}", "ImportParticles") for k in "ABCD"}
    lab = f"{a.job}_{a.tag}"
    from celeris import gpu as _gpu
    dm = torch.xpu if _gpu.kind() == "xpu" else torch.cuda   # (Intel GPUs: torch.xpu's counters)
    dm.init()                                           # the peak counters exist once the backend is up
    dm.reset_peak_memory_stats(0)
    kw = dict(label=lab, log=False, inline=True, gpus=_gpus())
    if a.job == "class2d_A":
        r = prj.run("Class2D", particles=imp["A"], n_classes=50, **kw)
    elif a.job == "class2d_B":
        r = prj.run("Class2D", particles=imp["B"], n_classes=20, **kw)
    elif a.job == "initmodel_B":
        c2 = _class2d_b(prj, a.tag)
        r = prj.run("InitialModel", class2d=c2, sym="D2", **kw)
    elif a.job == "refine_A":
        r = prj.run("Refine3D", particles=imp["A"], reference=_find(prj, "map_A", "ImportMap"), sym="C4", **kw)
    elif a.job == "refine_C":
        r = prj.run("Refine3D", particles=imp["C"], reference=_find(prj, "map_C", "ImportMap"), sym="D2", **kw)
    elif a.job == "class3d_D":
        r = prj.run("Class3D", particles=imp["D"], poses=_find(prj, "cons_D", "Reconstruct"), n_classes=5, seed=0,
                    **kw)
    elif a.job == "motionctf_E":
        r = prj.run("MotionCtf", movies=_find(prj, "mov_E", "Import"), gain=os.path.join(a.data, "movies", "gain.mrc"),
                    **MOVIE, **kw)
    else:
        raise SystemExit(f"unknown job {a.job}")
    p = r.params or {}
    rs, rf = p.get("run_started"), p.get("run_finished")
    row = dict(job=a.job, tag=a.tag, name=r.name, status=r.status, pid=os.getpid(),
               run_started=rs, run_finished=rf, seconds=round(rf - rs, 1) if rs and rf else None,
               summary_seconds=(r.summary or {}).get("seconds"),
               torch_peak_allocated_gib=round(dm.max_memory_allocated(0) / 2**30, 2),
               torch_peak_reserved_gib=round(dm.max_memory_reserved(0) / 2**30, 2))
    if r.status == "finished":
        try:
            row["quality"] = _quality(a.job, r, prj, a)
        except Exception as e:                          # noqa: BLE001 - the time stands; the numbers are scored again
            row["quality"] = dict(error=f"{type(e).__name__}: {e}")
    if row["seconds"]:
        row["per_s"] = round(UNITS[a.job] / row["seconds"], 2)
    print("ROW " + json.dumps(row, default=str), flush=True)


# ------------------------------------------------------------------------------------------------------- the series
def _smi(q):
    o = subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                       timeout=30).stdout
    return [[x.strip() for x in ln.split(",")] for ln in o.strip().splitlines() if ln.strip()]


_AMD = []


def _amd():
    """AMD GPUs: celeris.amdgpu's table of the amdgpu driver's files (no GPU context) when the driver lists GPUs this
    process may use. Decided once. (A cluster's AMD nodes may have an nvidia-smi installed that finds no GPU: its
    error text is not a table.)"""
    if not _AMD:
        try:
            from celeris import amdgpu
            _AMD.append(amdgpu if amdgpu.present() and amdgpu.table() else None)
        except Exception:                               # noqa: BLE001
            _AMD.append(None)
    return _AMD[0]


def _gpu_rows():
    """[index, uuid, util %, memory used MiB, power W, SM clock MHz] per GPU; on AMD GPUs from the driver's files
    (no SM clock there)."""
    amd = _amd()
    if amd is None:
        return _smi("--query-gpu=index,uuid,utilization.gpu,memory.used,power.draw,clocks.sm")
    return [[str(r["index"]), r["uuid"], str(r.get("util")), str(round((r.get("used_gb") or 0) * 1024)),
             str(r.get("power_w")), "[N/A]"] for r in amd.table()]


def _app_rows():
    """[gpu uuid, pid, memory MiB, process name] per compute process."""
    amd = _amd()
    if amd is None:
        return _smi("--query-compute-apps=gpu_uuid,pid,used_memory,process_name")
    out = []
    for r in amd.table():
        for pr in r.get("procs") or []:
            try:
                name = open(f"/proc/{pr['pid']}/comm").read().strip()
            except OSError:
                name = ""
            out.append([r["uuid"], str(pr["pid"]), str(round(pr["mem_gb"] * 1024)), name])
    return out


def _tree(root_pid):
    """pids of root_pid and its descendants."""
    kids = {}
    for st in glob.glob("/proc/[0-9]*/stat"):
        try:
            f = open(st).read()
            pid, ppid = int(f.split()[0]), int(f[f.rfind(")") + 2:].split()[1])
            kids.setdefault(ppid, []).append(pid)
        except (OSError, ValueError, IndexError):
            pass
    out, todo = set(), [root_pid]
    while todo:
        p = todo.pop()
        if p not in out:
            out.add(p)
            todo += kids.get(p, [])
    return out


def _rss_gib(pids):
    """Resident memory of these processes (GiB)."""
    n = 0
    for pid in pids:
        try:
            n += int(open(f"/proc/{pid}/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            pass
    return n / 2**30


def _mem_avail_gib():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 2**20
    except OSError:
        pass
    return None


def _runnable_others(mine):
    """Tasks (threads) in state R or D outside the job's process tree and this harness."""
    n = 0
    me = os.getpid()
    for st in glob.glob("/proc/[0-9]*/task/[0-9]*/stat"):
        try:
            pid = int(st.split("/")[2])
            if pid in mine or pid == me:
                continue
            f = open(st).read()
            if f[f.rfind(")") + 2] in "RD":
                n += 1
        except (OSError, ValueError, IndexError):
            pass
    return n


DESK = os.environ.get("GPU_SCALING_DESK", "")       # a regex of the desktop's own GPU processes (process name),
                                                    # not counted as other compute processes
LOAD_MAX = float(os.environ.get("GPU_SCALING_LOAD", "8"))   # the gate's 1-min load limit
GATE_S = float(os.environ.get("GPU_SCALING_GATE_S", "300"))    # how long the gate's conditions must hold
MINFREE_GB = float(os.environ.get("GPU_SCALING_MINFREE_GB", "0"))   # host MemAvailable the gate asks for
RSS_MAX_GB = float(os.environ.get("GPU_SCALING_RSS_MAX_GB", "0"))   # a job whose processes hold more is stopped
CI_PATTERN = os.environ.get("GPU_SCALING_CI", "")   # a pgrep -f pattern of CI jobs on the machine: the gate waits
                                                    # while one runs, a run with one before / during it is redone


class Sampler:
    """Samples every SAMPLE_S: load, runnable tasks outside the job, every GPU, every compute process. A process
    counts as the job's own when it was in the job's process tree at any sample (own_pids: the tree is taken after
    the nvidia-smi queries, and a process seen once stays the job's), so a job starting between a tree snapshot and
    a query is not mistaken for another program."""
    SAMPLE_S = 5

    def __init__(self, path, uuid):
        self.f, self.uuid, self.hist, self.job_pid = open(path, "a"), uuid, [], None
        self.own_pids, self.lock = set(), threading.Lock()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            t_next = time.time() + self.SAMPLE_S
            try:
                gpus = _gpu_rows()
                apps = _app_rows()
                ci = subprocess.run(["pgrep", "-f", CI_PATTERN], capture_output=True).returncode == 0 if CI_PATTERN \
                    else False
                if self.job_pid:
                    self.own_pids |= _tree(self.job_pid)
                mine = set(self.own_pids)
                s = dict(t=round(time.time(), 1), load1=float(open("/proc/loadavg").read().split()[0]),
                         others_running=_runnable_others(mine), ci=ci, job_rss_gib=round(_rss_gib(mine), 2),
                         mem_avail_gib=round(_mem_avail_gib(), 1),
                         gpus=[dict(i=g[0], uuid=g[1], util=g[2], mem=g[3], power=g[4], sm=g[5]) for g in gpus],
                         apps=[dict(uuid=x[0], pid=int(x[1]), mem=x[2], mine=int(x[1]) in mine,
                                    desk=bool(DESK and re.search(DESK, x[3] if len(x) > 3 else "")))
                               for x in apps if x[1].isdigit()])
                if RSS_MAX_GB and self.job_pid and s["job_rss_gib"] > RSS_MAX_GB:
                    print(f"job memory {s['job_rss_gib']} GiB over the limit {RSS_MAX_GB}: stopped", flush=True)
                    for pid in _tree(self.job_pid):
                        try:
                            os.kill(pid, 9)
                        except OSError:
                            pass
                with self.lock:
                    self.hist.append(s)
                    del self.hist[:-50000]
                self.f.write(json.dumps(s) + "\n")
                self.f.flush()
            except Exception as e:                      # noqa: BLE001
                print("sample error", e, flush=True)
            time.sleep(max(0.5, t_next - time.time()))

    def _since(self, t0, t1=None):
        with self.lock:
            return [h for h in self.hist if h["t"] >= t0 and (t1 is None or h["t"] <= t1)]

    def _foreign(self, h):
        return [x for x in h["apps"] if not x["mine"] and x["pid"] not in self.own_pids and not x.get("desk")]

    def window(self, t0, t1):
        """The numbers of a run's window. Other programs' GPU processes as a count only (no ids)."""
        w = self._since(t0, t1)
        own = [g for h in w for g in h["gpus"] if g["uuid"] == self.uuid]

        def num(v):
            try:
                return float(v)
            except ValueError:
                return None
        mem = [num(g["mem"]) for g in own if num(g["mem"]) is not None]
        util = [num(g["util"]) for g in own if num(g["util"]) is not None]
        pw = [num(g["power"]) for g in own if num(g["power"]) is not None]
        return dict(samples=len(w), load1_max=max((h["load1"] for h in w), default=None),
                    load1_mean=round(statistics.mean(h["load1"] for h in w), 2) if w else None,
                    others_running_mean=round(statistics.mean(h["others_running"] for h in w), 2) if w else None,
                    others_running_max=max((h["others_running"] for h in w), default=None),
                    gpu_util_mean=round(statistics.mean(util), 1) if util else None,
                    gpu_mem_max_mib=max(mem) if mem else None, power_mean_w=round(statistics.mean(pw), 1) if pw else None,
                    foreign_apps=len({(x["uuid"], x["pid"]) for h in w for x in self._foreign(h)}),
                    ci_samples=sum(1 for h in w if h.get("ci")),
                    job_rss_max_gib=max((h.get("job_rss_gib") or 0 for h in w), default=None),
                    mem_avail_min_gib=min((h.get("mem_avail_gib") for h in w if h.get("mem_avail_gib") is not None),
                                          default=None))

    def idle(self, need_s=None):
        need_s = need_s or GATE_S
        """need_s covered by samples (the oldest at most two sample periods after the window's start, none more
        than three periods apart: a slow host's longer sample period does not keep the gate shut) and every one quiet."""
        now = time.time()
        w = self._since(now - need_s)
        if not w or w[0]["t"] > now - need_s + 2 * self.SAMPLE_S or now - w[-1]["t"] > 3 * self.SAMPLE_S:
            return False
        if any(b["t"] - a["t"] > 3 * self.SAMPLE_S for a, b in zip(w, w[1:])):
            return False
        if MINFREE_GB and (w[-1].get("mem_avail_gib") or 0) < MINFREE_GB:
            return False
        return (all(h["load1"] < LOAD_MAX for h in w) and not any(h.get("ci") for h in w)
                and not any(self._foreign(h) for h in w))


def machine_info(a):
    info = dict(card=a.card, python=platform.python_version(), arch=platform.machine())
    try:
        amd = _amd()
        if amd is None:
            g = _smi("--query-gpu=uuid,name,driver_version,memory.total,power.limit,clocks.max.sm,pci.bus_id")
            mine = [x for x in g if x[0] == a.uuid] or g[:1]
            info.update(gpu=mine[0][1], driver=mine[0][2], gpu_mem_mib=mine[0][3], power_limit_w=mine[0][4],
                        sm_clock_max_mhz=mine[0][5], gpus_on_machine=len(g))
        else:
            g = amd.table()
            mine = [x for x in g if x["uuid"] == a.uuid] or g[:1]
            info.update(gpu=mine[0]["name"], driver="amdgpu " + amd.driver_version(), gfx=mine[0].get("gfx"),
                        gpu_mem_mib=str(round((mine[0].get("total_gb") or 0) * 1024)),
                        power_limit_w=str(mine[0].get("power_limit_w")), gpus_on_machine=len(g), backend="rocm")
    except Exception as e:                              # noqa: BLE001
        info["gpu_error"] = str(e)
    py = [sys.executable, "-c", "import torch, json; import triton; print(json.dumps([torch.__version__, "
          "torch.version.cuda, triton.__version__, torch.backends.cudnn.version(), torch.version.hip]))"]
    try:
        tv = json.loads(subprocess.run(py, capture_output=True, text=True, timeout=300).stdout.strip().splitlines()[-1])
        info.update(torch=tv[0], cuda=tv[1], triton=tv[2], cudnn=tv[3])
        if tv[4]:
            info["hip"] = tv[4]
    except Exception as e:                              # noqa: BLE001
        info["torch_error"] = str(e)
    try:
        cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        for ln in cpu.splitlines():
            k, _, v = ln.partition(":")
            if k.strip() in ("Model name", "CPU(s)", "Thread(s) per core", "Socket(s)"):
                info[k.strip().lower().replace(" ", "_").replace("(s)", "s")] = v.strip()
        mem = open("/proc/meminfo").read().split("\n")[0].split()[1]
        info["ram_gib"] = round(int(mem) / 2**20)
        src = subprocess.run(["findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", a.data], capture_output=True,
                             text=True).stdout.split()
        info["data_fs"] = src[1] if len(src) > 1 else ""
        dev = src[0] if src else ""
        if dev.startswith("/dev/"):
            pk = subprocess.run(["lsblk", "-n", "-s", "-o", "NAME,ROTA,TRAN,TYPE", dev], capture_output=True,
                                text=True).stdout.split("\n")
            disks = [ln.split() for ln in pk if ln.split()[-1:] == ["disk"]]
            info["data_disk"] = ["hdd" if d[1] == "1" else ("nvme" if "nvme" in d[0] else "ssd") for d in disks]
        else:
            info["data_disk"] = ["network" if ":" in dev else dev]
    except Exception as e:                              # noqa: BLE001
        info["host_error"] = str(e)
    info["commit"] = open(os.path.join(HERE, "..", "COMMIT")).read().strip() if os.path.exists(
        os.path.join(HERE, "..", "COMMIT")) else ""
    return info


def not_clean(row, container=False):
    """Why a run does not count (empty: it counts): its exit, another compute process on any GPU of the machine
    before or during it, other processes' runnable tasks >= 8 on average during it. container: a cloud container
    with one GPU of its own, where nvidia-smi shows every compute process as pid 1 (the job's own is not told apart):
    the GPU-process checks do not apply."""
    d, b = row.get("during") or {}, row.get("before") or {}
    return [w for w, bad in (("rc %s" % row.get("rc"), row.get("rc") != 0),
                             ("status", row.get("status") != "finished"),
                             ("other GPU process during", bool(d.get("foreign_apps")) and not container),
                             ("other GPU process before", bool(b.get("foreign_apps")) and not container),
                             ("other runnable tasks", (d.get("others_running_mean") or 0) >= 8),
                             ("CI during", bool(d.get("ci_samples"))), ("CI before", bool(b.get("ci_samples")))) if bad]


def cmd_series(a):
    os.makedirs(a.root, exist_ok=True)
    out = os.path.join(a.root, f"rows_{a.card}.jsonl")
    smp = Sampler(os.path.join(a.root, f"samples_{a.card}.jsonl"), a.uuid)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.visible or a.uuid,
               CELERIS_CONFIG_DIR=os.path.join(a.root, "cfg"), CELERIS_UPDATE_CHECK="0", CELERIS_ACCEPT_LICENSE="1",
               CELERIS_SCRATCH="", CELERIS_SCRATCH_GB="", TMPDIR=os.path.join(a.root, "tmp"),
               TRITON_CACHE_DIR=os.path.join(a.root, "triton"), PYTHONUNBUFFERED="1",
               CELERIS_GPU_LOCKS=os.environ.get("GPU_SCALING_LOCKS") or ("on" if a.gate else "off"),
               PYTHONPATH=os.path.join(HERE, ".."))
    if a.index is not None:
        env["CELERIS_GPU_MAP"] = str(a.index)
    if a.visible:
        env["HIP_VISIBLE_DEVICES"] = a.visible
    if _amd() is not None:                              # rocFFT's kernel cache (docs/amd-gpu-guide.md) in the root
        env.setdefault("XDG_CACHE_HOME", os.path.join(a.root, "xdg"))
    for k in ("cfg", "tmp", "triton"):
        os.makedirs(os.path.join(a.root, k), exist_ok=True)
    info = machine_info(a)
    with open(out, "a") as fh:
        fh.write(json.dumps(dict(machine=info, started=time.time(), host_gb=a.host_gb, gate=a.gate)) + "\n")
    me = [sys.executable, "-u", os.path.abspath(__file__)]

    def gate(what):
        n = 0
        while a.gate and not smp.idle():
            if n % 30 == 0:
                print(time.strftime("%F %T"), "gate waiting", what, flush=True)
            n += 1
            time.sleep(10)
    gate("setup")                                       # its consensus Reconstruct uses the card too
    r = subprocess.Popen(me + ["setup", a.root, a.data, "--jobs", a.jobs], env=env)
    smp.job_pid = r.pid                                 # its GPU process is this series' own
    if r.wait():
        raise SystemExit("setup failed")
    time.sleep(6)
    smp.job_pid = None
    jobs = a.jobs.split(",") if a.jobs else list(JOBS)
    passes = ([] if a.no_warm else ["w"]) + [f"r{i}" for i in range(1, a.reps + 1)]
    for tag in passes:
        for job in jobs:
            for attempt in range(4 if a.gate and tag != "w" else 1):
                t_tag = tag if attempt == 0 else f"{tag}x{attempt}"
                gate(f"{job} {t_tag}")
                before = smp.window(time.time() - 300, time.time())
                t0 = time.time()
                p = subprocess.Popen(me + ["job", a.root, a.data, job, t_tag, "--host-gb", str(a.host_gb)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                smp.job_pid = p.pid
                row = None
                with open(os.path.join(a.root, f"log_{a.card}_{job}_{t_tag}.txt"), "w") as lf:
                    for ln in p.stdout:
                        lf.write(ln)
                        if ln.startswith("ROW "):
                            row = json.loads(ln[4:])
                rc = p.wait()
                t1 = time.time()
                time.sleep(6)
                smp.job_pid = None
                if row is None:                         # the job's process died: its last lines in the series log
                    row = dict(job=job, tag=t_tag, status="no row")
                    print("".join(open(lf.name).readlines()[-15:]), flush=True)
                rs, rf = row.get("run_started") or t0, row.get("run_finished") or t1
                row.update(card=a.card, rc=rc, wall_s=round(t1 - t0, 1), before=before, during=smp.window(rs, rf),
                           warm=tag == "w")
                why = not_clean(row)
                row["clean"], row["not_clean"] = not why, why
                with open(out, "a") as fh:
                    fh.write(json.dumps(row, default=str) + "\n")
                print(time.strftime("%F %T"), a.card, job, t_tag, row.get("status"), row.get("seconds"),
                      "clean" if row["clean"] else f"NOT CLEAN {why}", flush=True)
                if row["clean"] or not a.gate or row.get("status") != "finished":
                    break
    print("SERIES done", flush=True)


# ------------------------------------------------------------------------------------------------------ the record
def _rows(paths, containers=()):
    machines, rows = {}, []
    for path in paths:
        for ln in open(path):
            r = json.loads(ln)
            if "machine" in r:
                machines[r["machine"]["card"]] = dict(r["machine"], host_gb=r.get("host_gb"), gate=r.get("gate"),
                                                      container=r["machine"]["card"] in containers)
            elif not r.get("warm"):
                for k in ("before", "during"):        # older rows listed (GPU id prefix, pid): only the count
                    if isinstance((r.get(k) or {}).get("foreign_apps"), list):
                        r[k]["foreign_apps"] = len(r[k]["foreign_apps"])
                r["not_clean"] = not_clean(r, r.get("card") in containers)
                r["clean"] = not r["not_clean"]
                rows.append(r)
    return machines, rows


def _median_run(rows, card, job):
    ok = [r for r in rows if r["card"] == card and r["job"] == job and r.get("clean")]
    if not ok:
        return None, []
    med = statistics.median(r["seconds"] for r in ok)
    return min(ok, key=lambda r: abs(r["seconds"] - med)), ok


def cmd_scoreconfig(a):
    maps = {}
    for d in a.dirs:
        machines, rows = _rows(glob.glob(os.path.join(d, "rows_*.jsonl")), a.container or ())
        for card in machines:
            mid, _ = _median_run(rows, card, a.job)
            if mid is None:
                continue
            got = {}
            for key, pat in (("h1", "*half1_unfil.mrc"), ("h2", "*half2_unfil.mrc"), ("final", "*sharpened.mrc")):
                hit = sorted(glob.glob(os.path.join(d, "jobs", mid["name"], "**", pat), recursive=True))
                if hit:
                    got[key] = os.path.abspath(hit[0])
            if "h1" in got and "h2" in got:
                maps[card] = got
    cfg = dict(name=a.job, sym=a.sym, model=os.path.abspath(a.model), band=[a.band_lo, a.band_hi],
               reference=a.base if a.base in maps else next(iter(maps)), maps=maps)
    json.dump(cfg, open(a.out, "w"), indent=1)
    print(a.out, sorted(maps))


def _summary_quality(job, summ):
    """The result numbers compared across cards, from the job's summary.json."""
    q = {}
    if job.startswith(("refine", "initmodel")):
        q = {k: summ.get(k) for k in ("resolution_a", "resolution_interp_a")}
    elif job.startswith("class2d"):
        t = [c for c in summ.get("table") or [] if isinstance(c, dict) and c.get("res_a")]
        n = sum(c["particles"] for c in t)
        if n:
            q = dict(classes=len(t), weighted_mean_res_a=round(sum(c["res_a"] * c["particles"] for c in t) / n, 2),
                     best_res_a=min(c["res_a"] for c in t),
                     largest_class_share=round(max(c["particles"] for c in t) / n, 4))
    elif job.startswith("motionctf"):
        for k in ("defocus_a", "astigmatism_a", "ctf_fit_res_a", "drift_a"):
            if isinstance(summ.get(k), dict):
                q[f"{k}_median"] = summ[k].get("median")
        q["micrographs"] = summ.get("micrographs")
    return q


def cmd_record(a):
    from public_record import public_arguments
    machines, rows = _rows([p for d in a.rows for p in sorted(glob.glob(os.path.join(d, "rows_*.jsonl")))],
                           a.container or ())
    where = {}
    for d in a.rows:
        for p in glob.glob(os.path.join(d, "rows_*.jsonl")):
            for ln in open(p):
                r = json.loads(ln)
                if "machine" in r:
                    where[r["machine"]["card"]] = d
    for r in rows:
        f = os.path.join(where.get(r["card"], ""), "jobs", str(r.get("name")), "summary.json")
        if os.path.exists(f):
            r["quality"] = dict(r.get("quality") or {}, **_summary_quality(r["job"], json.load(open(f))))
        waits = [float(m) for lg in glob.glob(os.path.join(os.path.dirname(f), "*_run.log"))
                 for m in re.findall(r"\[load\] waited ([0-9.]+)s for", open(lg, errors="replace").read())]
        r["stack_wait_s"] = round(sum(waits), 1) if waits else None   # time the loader waited for stack reads
    scores = {}
    for path in a.scores or []:
        sc = json.load(open(path))
        for card, m in sc.get("maps", {}).items():
            keep_ = {k: v for k, v in m.items() if k.startswith(("fsc", "map_model", "band", "dock_once", "res"))
                     or k in ("align_angle_deg", "align_shift_a", "flipped")}
            scores.setdefault(sc["config"]["name"], {})[card] = keep_
    keep = ("job", "tag", "card", "status", "clean", "not_clean", "seconds", "stack_wait_s", "per_s", "torch_peak_allocated_gib",
            "torch_peak_reserved_gib", "quality", "before", "during")
    table = {}
    for card in machines:
        for job in JOBS:
            mid, ok = _median_run(rows, card, job)
            if mid is None:
                continue
            secs = sorted(r["seconds"] for r in ok)
            med = statistics.median(secs)
            table.setdefault(job, {})[card] = dict(
                n=len(ok), median_s=round(med, 1), runs_s=secs, per_s=round(UNITS[job] / med, 2),
                stack_wait_s_median_run=mid.get("stack_wait_s"),
                peak_reserved_gib=max(r.get("torch_peak_reserved_gib") or 0 for r in ok),
                smi_peak_mib=max(r["during"].get("gpu_mem_max_mib") or 0 for r in ok),
                gpu_util_mean=mid["during"].get("gpu_util_mean"), quality_median_run=mid.get("quality"),
                map_scores=scores.get(job, {}).get(card))
    for job, cards in table.items():
        base = cards.get(a.base)
        for c in cards.values():
            c["relative_speed"] = round(base["median_s"] / c["median_s"], 2) if base else None
    for m in machines.values():
        m.pop("commit_path", None)
    rec = dict(record="gpu-scaling", date=time.strftime("%F"), base_card=a.base, arguments=public_arguments(a),
               machines=machines, table=table,
               runs=[{k: r.get(k) for k in keep} for r in rows])
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    w = max(len(c) for c in machines) + 2
    print("job".ljust(14) + "".join(c.rjust(w) for c in machines))
    for job in JOBS:
        if job in table:
            print(job.ljust(14) + "".join(
                (f"{table[job][c]['median_s']:.0f} ({table[job][c]['relative_speed']})" if c in table[job]
                 else "-").rjust(w) for c in machines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("root")
    s.add_argument("data")
    s.add_argument("--jobs", default="", help="only the imports these jobs need (default: all)")
    s = sub.add_parser("job")
    s.add_argument("root")
    s.add_argument("data")
    s.add_argument("job", choices=JOBS)
    s.add_argument("tag")
    s.add_argument("--host-gb", type=float, default=64.0)
    s = sub.add_parser("series")
    s.add_argument("root")
    s.add_argument("data")
    s.add_argument("--card", required=True)
    s.add_argument("--uuid", required=True)
    s.add_argument("--index", type=int, default=None, help="the card's nvidia-smi index (GPU ledger)")
    s.add_argument("--visible", default="", help="CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES for the jobs (default: "
                   "--uuid; an AMD GPU's number, as HIP reads it)")
    s.add_argument("--gate", action="store_true")
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--jobs", default="")
    s.add_argument("--no-warm", action="store_true")
    s.add_argument("--host-gb", type=float, default=64.0)
    s = sub.add_parser("scoreconfig")
    for k in ("job", "model", "sym"):
        s.add_argument(k)
    s.add_argument("band_lo", type=float)
    s.add_argument("band_hi", type=float)
    s.add_argument("out")
    s.add_argument("dirs", nargs="+")
    s.add_argument("--base", default="RTX PRO 4000")
    s.add_argument("--container", nargs="*", help="cards that ran in a cloud container with a GPU of its own")
    s = sub.add_parser("record")
    s.add_argument("rows", nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--base", default="RTX PRO 4000")
    s.add_argument("--scores", nargs="*")
    s.add_argument("--container", nargs="*", help="cards that ran in a cloud container with a GPU of its own")
    a = ap.parse_args()
    {"setup": cmd_setup, "job": cmd_job, "series": cmd_series, "scoreconfig": cmd_scoreconfig, "record": cmd_record}[a.cmd](a)


if __name__ == "__main__":
    main()
