# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Resources of the computers that run jobs, for the dashboard's monitor (Project > Compute & storage, the header's
indicator; web/monitor.js) and for cluster nodes (cluster.run_node samples its node into cluster/resources.json).

This machine: per GPU utilisation, memory, temperature and power - NVIDIA from nvidia-smi, Intel from xpu-smi (xpusmi.py),
AMD from the amdgpu driver's files (amdgpu.py), Apple from the backend's answer; every vendor's devices side by side, each
row tagged `vendor` and a unique `id` (the dashboard never opens a GPU context of its own), the processes on each GPU and the jobs they belong to (a process of the job's tree, or the job's
recorded GPUs where the driver lists no processes - WSL); CPU busy share, memory, load and free disk from /proc and
os (no psutil). Sampled by one thread every INTERVAL_S while someone looks (it stops IDLE_S after the last request),
keeping the last KEEP samples as a short history for the sparklines.

GPU identifiers (UUIDs) are used only to match processes to GPUs, never stored or sent."""
from __future__ import annotations

import collections
import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time
from . import pathmap

INTERVAL_S = 3.0            # this machine's sampling period
KEEP = 200                  # samples kept (10 minutes at 3 s)
IDLE_S = 120.0              # the sampler stops when nobody asked for this long
NODE_INTERVAL_S = 30.0      # a cluster node's sampling period (cluster.run_node)
NODE_KEEP = 120             # ... samples kept in resources.json (an hour)


def _num(x: str):
    try:
        return float(x)
    except (TypeError, ValueError):            # "[N/A]", "[Not Supported]"
        return None


def _nvidia_sample(visible: str | None = None) -> list[dict]:
    """nvidia-smi's view of the GPUs: [{index, name, util (%), mem_used_gb, mem_total_gb, temp_c, power_w, power_limit_w,
    procs: [{pid, mem_gb}]}]. visible: a CUDA_VISIBLE_DEVICES value (a node's job: only its GPUs;
    indices or UUIDs). A card in MIG mode: its slices this process may use, each with the slice's memory and processes and
    its card's temperature and power (gpulock.split_cards; no utilisation on a slice)."""
    from .gpulock import _query_gpus, split_cards
    cards, card_mig = [], {}
    for p in _query_gpus("index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"):
        if len(p) < 9 or not p[0].isdigit():
            continue
        g = dict(index=int(p[0]), uuid=p[1], name=p[2], util=_num(p[3]),
                 mem_used_gb=None if _num(p[4]) is None else round(_num(p[4]) / 1024, 2),
                 mem_total_gb=None if _num(p[5]) is None else round(_num(p[5]) / 1024, 2),
                 temp_c=_num(p[6]), power_w=_num(p[7]), power_limit_w=_num(p[8]), procs=[])
        cards.append(g)
        card_mig[g["index"]] = len(p) > 9 and p[9].strip().lower() == "enabled"
    gpus, by_uuid, unknown = [], {}, {}
    for g in split_cards(cards, card_mig):
        s, u, parent = g.pop("slice", None), g.pop("uuid"), g.pop("parent_uuid", None)
        gpus.append(g)
        by_uuid[u] = g
        if s is None:
            continue
        rnd = lambda x: None if x is None else round(x, 2)      # noqa: E731
        g.update(name=f"{g['name']} MIG {s['profile']}", util=None, mem_used_gb=rnd(s["used_gb"]), mem_total_gb=rnd(s["total_gb"]),
                 procs=[dict(pid=x["pid"], mem_gb=rnd(x["mem_gb"])) for x in s["procs"] or []])
        if s["procs"] is None:
            unknown.setdefault(parent, []).append(g)
    apps = {u: g for u, g in by_uuid.items() if not u.startswith("MIG-")}
    for u, gs in unknown.items():               # no XML: compute-apps names only the card: sure only with one slice there
        if len(gs) == 1:
            apps[u] = gs[0]
    if visible not in (None, "") and gpus:
        keep = [v.strip() for v in visible.split(",") if v.strip()]
        pick = [g for g in gpus if str(g["index"]) in keep] + [by_uuid[u] for u in keep if u in by_uuid]
        if pick:                                # (a cgroup that renumbers the GPUs: nvidia-smi sees only those)
            gpus = sorted({id(g): g for g in pick}.values(), key=lambda g: g["index"])
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8).stdout
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 3 and p[0].isdigit() and p[1] in apps:
                apps[p[1]]["procs"].append(dict(pid=int(p[0]), mem_gb=None if _num(p[2]) is None
                                                   else round(_num(p[2]) / 1024, 2)))
    except (OSError, subprocess.SubprocessError):
        pass
    return gpus


VENDOR_NAMES = dict(nvidia="NVIDIA", intel="Intel", amd="AMD", apple="Apple")


def _amd_sample(visible: str | None = None) -> list[dict]:
    """The AMD GPUs from the amdgpu driver's files (no process, no GPU context); visible: ROCR / HIP style names."""
    from . import amdgpu
    rows, keep = amdgpu.table(), None
    if visible not in (None, ""):
        ids = [v.strip() for v in visible.split(",") if v.strip()]
        keep = [r["index"] for r in rows if str(r["index"]) in ids or r["uuid"] in ids]
    rnd = lambda x: None if x is None else round(x, 2)      # noqa: E731
    return [dict(index=r["index"], name=r["name"], util=r.get("util"), mem_used_gb=rnd(r["used_gb"]),
                 mem_total_gb=rnd(r["total_gb"]), temp_c=r.get("temp_c"), power_w=r.get("power_w"),
                 power_limit_w=r.get("power_limit_w"), uuid=r.get("uuid") or "", vendor="amd", procs_known=True,
                 procs=[dict(pid=p["pid"], mem_gb=rnd(p["mem_gb"])) for p in r["procs"]])
            for r in rows if keep is None or r["index"] in keep]


def _intel_sample() -> list[dict]:
    from . import xpusmi
    return [dict(g, procs_known=True) for g in xpusmi.cached()]


def _probe_sample() -> list[dict]:
    """No vendor tool answered (Apple, or an Intel / AMD machine without its tool): the backend's answer, which the
    dashboard gets from a process of its own (gpu.probe: no GPU context here)."""
    try:
        from . import gpu
        v = gpu.probe()
        word = str(v.get("vendor") or "").lower().split()
        vendor = word[0] if word and word[0] in VENDOR_NAMES else ""
        out = []
        for p in v["gpus"]:
            tot, free = p.get("total_gb"), p.get("free_gb")
            ok = tot is not None and free is not None
            out.append(dict(index=p["index"], name=p.get("name") or "GPU", vendor=vendor,
                            util=round(100.0 * (tot - free) / max(tot, 1e-9), 1) if ok else None,
                            mem_used_gb=round(tot - free, 2) if ok else None, mem_total_gb=tot,
                            temp_c=None, power_w=None, power_limit_w=None, procs=[], procs_known=False))
        return out
    except Exception:                            # noqa: BLE001
        return []


def gpu_sample(visible: str | None = None) -> list[dict]:
    """Every GPU of this machine, whatever its vendor: [{id, vendor, index, name, util (%), mem_used_gb, mem_total_gb,
    temp_c, power_w, power_limit_w, procs: [{pid, mem_gb}], procs_known}] - NVIDIA first (nvidia-smi: `index` is its number,
    the CUDA one), then Intel (xpu-smi), AMD (amdgpu files), and with none of them the backend's answer (Apple). `id` is
    unique ("nvidia:0", "intel:0", "amd:1"): the indices of two vendors overlap. A field a device cannot tell is None.
    The vendors are asked at once, each with its own timeout: a tool that hangs or is missing leaves its devices out
    and delays no other. visible: a CUDA_VISIBLE_DEVICES value (a node's job: only its GPUs); with NVIDIA devices
    listed it limits those and leaves the others out."""
    import concurrent.futures as cf
    ex = cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="gpusample")
    try:
        extra = visible in (None, "")
        fi = ex.submit(_intel_sample) if extra else None
        fa = ex.submit(_amd_sample, visible)
        try:
            nv = _nvidia_sample(visible)
        except Exception:                        # noqa: BLE001 - one vendor's failure leaves the others
            nv = []

        def more(f):
            try:
                return f.result(timeout=4) if f is not None else []
            except Exception:                    # noqa: BLE001
                return []
        out = [dict(g, vendor="nvidia", procs_known=True) for g in nv]
        if not nv or visible in (None, ""):
            out += more(fi) + more(fa)
        if not out:
            out = _probe_sample()
    finally:
        ex.shutdown(wait=False)
    for g in out:                                # (the identifiers match a device to its queue slot, never leave the process)
        u = g.pop("uuid", "")
        if u:
            g["_gid"] = u
        g.pop("bus", None)
        g["id"] = f"{g.get('vendor') or 'gpu'}:{g['index']}"
    return out

_MACH: list = []                                    # macOS: libSystem and the host port (cpu_times)


def cpu_times() -> tuple[float, float] | None:
    """(busy, total) ticks of all CPUs since boot (/proc/stat on Linux, GetSystemTimes on Windows, the Mach host's
    CPU load on macOS, sysctl kern.cp_time on BSD)."""
    try:
        with open("/proc/stat", encoding="utf-8") as f:
            v = [float(x) for x in f.readline().split()[1:]]
        idle = v[3] + (v[4] if len(v) > 4 else 0)
        return sum(v) - idle, sum(v)
    except (OSError, ValueError):
        pass
    if os.name == "nt":
        try:
            class FILETIME(ctypes.Structure):
                _fields_ = [('dwLowDateTime', ctypes.c_ulong), ('dwHighDateTime', ctypes.c_ulong)]
                def val(self): return (self.dwHighDateTime << 32) + self.dwLowDateTime
            idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
            if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                t_total = float(kernel.val() + user.val())
                t_busy = float(t_total - idle.val())
                return t_busy, t_total
        except Exception:
            pass
    if sys.platform == "darwin":                     # macOS has no kern.cp_time: the Mach host's CPU load ticks
        try:
            if not _MACH:                            # (the library and the host port once: each mach_host_self
                lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")          # call takes a port right)
                _MACH.extend([lib, lib.mach_host_self()])
            lib, host = _MACH
            ticks = (ctypes.c_uint * 4)()            # user, system, idle, nice (HOST_CPU_LOAD_INFO = 3)
            n = ctypes.c_uint(4)
            if lib.host_statistics(host, 3, ticks, ctypes.byref(n)) == 0:
                tot = float(sum(ticks))
                return tot - float(ticks[2]), tot
        except Exception:
            pass
        return None
    if "bsd" in sys.platform:
        try:
            out = subprocess.check_output(["sysctl", "-n", "kern.cp_time"], text=True, stderr=subprocess.DEVNULL).strip()
            v = [float(x) for x in out.split()]
            if len(v) >= 5:
                idle = v[4]
                tot = sum(v)
                return tot - idle, tot
        except Exception:
            pass
    return None


def memory() -> tuple[float, float] | None:
    """(used, total) GB of RAM across Linux, Windows, macOS, BSD."""
    try:
        from . import gpu
        avail, tot = gpu._ram(cgroup=False)        # the machine's, not this process's limit
        if tot > 0:
            return round((tot - avail) / (1024 ** 3), 2), round(tot / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        m = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, v = line.split(":", 1)
                m[k] = float(v.split()[0]) / 1024 ** 2
        return round(m["MemTotal"] - m.get("MemAvailable", m.get("MemFree", 0)), 2), round(m["MemTotal"], 2)
    except (OSError, ValueError, KeyError):
        pass
    return None


def loadavg() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except (OSError, AttributeError):
        return None


def disk(path: str) -> dict | None:
    try:
        u = shutil.disk_usage(path)
        return dict(free_gb=round(u.free / 1e9, 1), total_gb=round(u.total / 1e9, 1))
    except OSError:
        return None


def _children() -> dict[int, list[int]]:
    kids = collections.defaultdict(list)
    if os.path.exists("/proc"):
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    with open(f"/proc/{d}/stat", encoding="utf-8") as f:
                        s = f.read()
                    kids[int(s[s.rindex(")") + 2:].split()[1])].append(int(d))
                except (OSError, ValueError, IndexError):
                    pass
        return kids
    if os.name == "nt":
        from . import winproc
        for pid, ppid in winproc.processes():
            kids[ppid].append(pid)
        return kids
    if os.name != "nt":
        try:
            out = subprocess.check_output(["ps", "-axo", "pid,ppid"], text=True)
            for line in out.strip().splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                    pid, ppid = int(parts[0]), int(parts[1])
                    kids[ppid].append(pid)
        except Exception:
            pass
    return kids


def _tree_by_children(pid: int) -> list[int] | None:
    """pid and its descendants from /proc/<pid>/task/<tid>/children (Linux with CONFIG_PROC_CHILDREN): a few reads
    per process of the tree instead of one per process of the machine (_children: ~1,100 files, 12 ms idle and far
    more beside busy request threads). None where the kernel has no such files, or no /proc at all (macOS)."""
    if not os.path.isdir("/proc/self/task"):
        return None
    out, todo = [], [int(pid)]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            tasks = os.listdir(f"/proc/{p}/task")
        except OSError:                          # gone (or not a process): no descendants
            continue
        for t in tasks:
            try:
                with open(f"/proc/{p}/task/{t}/children", encoding="utf-8") as f:
                    todo += [int(x) for x in f.read().split()]
            except FileNotFoundError:
                if not os.path.exists(f"/proc/{p}/task/{t}"):        # the thread ended meanwhile
                    continue
                return None                      # no children files on this kernel
            except (OSError, ValueError):
                continue
    return out


def proc_tree(pid: int, kids: dict | None = None) -> list[int]:
    """pid and all its descendants (/proc, ps, or Windows' process list)."""
    if kids is None and os.path.isdir("/proc/self/task"):
        tree = _tree_by_children(pid)
        if tree is not None:
            return tree
    kids = _children() if kids is None else kids
    if os.name == "nt":
        from . import winproc
        return winproc.tree(pid, kids)
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


def tree_usage(pids: list[int]) -> tuple[float, float]:
    """(CPU seconds used so far, resident GB) of these processes and the children they have reaped (/proc/<pid>/stat
    utime + stime + cutime + cstime, statm; or ps, without reaped children)."""
    if os.path.exists("/proc") and hasattr(os, "sysconf"):
        try:
            tick, page = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")
            cpu = rss = 0.0
            for p in pids:
                try:
                    with open(f"/proc/{p}/stat", encoding="utf-8") as f:
                        s = f.read()
                    v = s[s.rindex(")") + 2:].split()
                    cpu += (float(v[11]) + float(v[12]) + float(v[13]) + float(v[14])) / tick   # (+ cutime,
                    # cstime: a child that ended and was reaped between two samples stays counted in its parent -
                    # without them the sum fell and NodeSampler read 0 cores; a live child is not in them)
                    with open(f"/proc/{p}/statm", encoding="utf-8") as f:
                        rss += float(f.read().split()[1]) * page / 1e9
                except (OSError, ValueError, IndexError):
                    pass
            return round(cpu, 1), round(rss, 2)
        except Exception:
            pass
    if os.name == "nt":
        from . import winproc
        used = [winproc.usage(p) for p in pids]
        return round(sum(u[0] for u in used if u), 1), round(sum(u[1] for u in used if u) / 1e9, 2)
    if os.name != "nt" and pids:
        try:
            pid_str = ",".join(str(p) for p in pids)
            out = subprocess.check_output(["ps", "-o", "cputime=,rss=", "-p", pid_str], text=True)
            cpu = rss = 0.0
            for line in out.strip().splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    t_str, rss_kb = parts[0], float(parts[1])
                    rss += (rss_kb * 1024) / 1e9
                    t_parts = t_str.replace("-", ":").split(":")
                    if len(t_parts) == 2:
                        cpu += float(t_parts[0]) * 60 + float(t_parts[1])
                    elif len(t_parts) == 3:
                        cpu += float(t_parts[0]) * 3600 + float(t_parts[1]) * 60 + float(t_parts[2])
                    elif len(t_parts) == 4:
                        cpu += float(t_parts[0]) * 86400 + float(t_parts[1]) * 3600 + float(t_parts[2]) * 60 + float(t_parts[3])
            return round(cpu, 1), round(rss, 2)
        except Exception:
            pass
    return 0.0, 0.0


class Sampler:
    """This machine's resources, sampled on a thread while the dashboard asks (sample(): starts it, returns the
    history)."""

    def __init__(self, interval: float = INTERVAL_S, keep: int = KEEP):
        self.interval, self.hist = interval, collections.deque(maxlen=keep)
        self.lock, self.asked, self.thread = threading.Lock(), 0.0, None
        self._cpu = None

    def _one(self) -> dict:
        t = time.time()
        from . import gpu                         # (a CPU-only installation: the machine's GPUs are none of its own -
        gpus = [] if gpu.cpu_install() else gpu_sample()      # the header showed their load as if jobs used them)
        c = cpu_times()
        pct = None
        if c and self._cpu and c[1] > self._cpu[1]:
            pct = round(100 * (c[0] - self._cpu[0]) / (c[1] - self._cpu[1]), 1)
        self._cpu = c
        mem = memory()
        return dict(t=round(t, 1), cpu=pct, mem_used_gb=mem[0] if mem else None, mem_total_gb=mem[1] if mem else None,
                    load=loadavg(), gpus=gpus)

    def _run(self):
        while True:
            time.sleep(self.interval)
            with self.lock:
                if time.time() - self.asked >= IDLE_S:
                    self.thread = None
                    return
            try:
                s = self._one()
                with self.lock:
                    self.hist.append(s)
            except Exception:                    # noqa: BLE001 - the monitor never takes the dashboard down
                pass

    def history(self) -> list[dict]:
        with self.lock:
            self.asked = time.time()
            if self.thread is None:
                if not self.hist or time.time() - self.hist[-1]["t"] > 2 * self.interval:   # an answer with a sample
                    self._cpu = cpu_times()          # (CPU busy share: two readings apart, the GPUs' query between
                    self.hist.append(self._one())    # them - no sleep: every tab's first poll waited here ~0.5 s)
                self.thread = threading.Thread(target=self._run, daemon=True, name="monitor")
                self.thread.start()
            return list(self.hist)


def assign_slots(gpus: list[dict], table: list[dict] | None = None) -> list[dict]:
    """Each device's queue / ledger slot as `slot` (None: the queue does not place jobs on it): an NVIDIA device is its
    nvidia-smi index; another vendor's is the slot of the worker environment's device (envs.py: 1000 * k + i) with the
    same UUID, else the same vendor and own index. table: gpulock.gpu_table()'s rows (read here when not given). gpus
    are changed in place."""
    rows = None
    try:
        from . import gpu
        ours = gpu.nvidia_ours()                 # (an XPU / ROCm build: nvidia-smi's cards are not the queue's)
    except Exception:                            # noqa: BLE001
        ours = True
    for g in gpus:
        if g.get("vendor") in ("nvidia", "", None):
            g["slot"] = g["index"] if ours or g.get("vendor") != "nvidia" else None
            continue
        if rows is None:
            try:
                from . import gpulock
                rows = [r for r in (gpulock.gpu_table() if table is None else table)
                        if r.get("env") or r.get("vendor") == g["vendor"]]      # (a worker environment's, or the main one's)
            except Exception:                    # noqa: BLE001
                rows = []
        norm = lambda u: str(u or "").lower().removeprefix("gpu-")      # noqa: E731
        hit = next((r for r in rows if g.get("_gid") and norm(r.get("uuid")) == norm(g["_gid"])), None) or \
            next((r for r in rows if r.get("vendor") == g["vendor"] and r.get("local", r["index"] if not r.get("env") else None) == g["index"]), None)
        g["slot"] = None if hit is None else hit["index"]
        if hit is None and not ours and g["vendor"] == "intel" and not any(r.get("vendor") == "intel" for r in rows):
            g["slot"] = g["index"]               # (an XPU build's own device: the queue numbers it as the backend does)
    return gpus


def jobs_on_gpus(project, gpus: list[dict], rows=None) -> dict:
    """The project's running local jobs per GPU: [{job, type, pid, mem_gb}] - from the processes the vendor's tool
    lists (a process of the job's process tree), else from the GPUs the queue gave the job (run_gpus: slot numbers).
    Keyed by each device's `id` ("nvidia:0", "intel:0") and, for NVIDIA devices, also by their index (the old key).
    rows: project.jobs() read already."""
    out = collections.defaultdict(list)
    key = lambda g: g.get("id") or g["index"]       # noqa: E731
    try:
        df = project.jobs() if rows is None else rows
        run = df[df["status"] == "running"]
    except Exception:                            # noqa: BLE001
        return out
    import json
    kids = None
    for r in run.itertuples():
        try:
            p = json.loads(r.params) if isinstance(r.params, str) else dict(r.params or {})
        except ValueError:
            continue
        if p.get("run_device") in ("cpu", "cluster"):
            continue
        name = getattr(r, "name", None) or f"{int(r.id):03d}"
        rec = dict(job=name, type=getattr(r, "type", ""), pid=p.get("run_pid"))
        placed = False
        if p.get("run_pid") and any(g["procs"] for g in gpus):
            tree = _tree_by_children(int(p["run_pid"])) if kids is None and os.path.isdir("/proc/self/task") else None
            if tree is None:
                kids = _children() if kids is None else kids
                tree = proc_tree(int(p["run_pid"]), kids)
            tree = set(tree)
            for g in gpus:
                mine = [x for x in g["procs"] if x["pid"] in tree]
                if mine:
                    out[key(g)].append(dict(rec, mem_gb=round(sum(x["mem_gb"] or 0 for x in mine), 2)))
                    placed = True
        if not placed:
            for gi in p.get("run_gpus") or []:
                hit = [g for g in gpus if g.get("slot", g["index"] if g.get("vendor") in ("nvidia", "", None) else None) == int(gi)]
                for g in hit or [dict(index=int(gi))]:
                    out[key(g)].append(dict(rec, mem_gb=None))
    for g in gpus:                               # the old key of an NVIDIA device: its index
        if g.get("vendor") == "nvidia" and key(g) in out:
            out[g["index"]] = out[key(g)]
    return out


# ------------------------------------------------------------------------------------------------- on a cluster node
class NodeSampler:
    """A cluster job's node, every NODE_INTERVAL_S into the job's cluster/resources.json (written whole, renamed):
    host, CPUs, and per sample the node's load, CPU busy share and memory, the job's own CPU use (cores) and memory
    (its process tree), and its GPUs (CUDA_VISIBLE_DEVICES) from nvidia-smi."""

    def __init__(self, path: str, pid: int | None = None, interval: float = NODE_INTERVAL_S, keep: int = NODE_KEEP):
        import socket
        self.path, self.pid, self.interval = path, pid or os.getpid(), interval
        self.samples = collections.deque(maxlen=keep)
        self.host, self.halt = socket.gethostname(), threading.Event()
        self._cpu = cpu_times()
        self._tree = (time.time(), tree_usage(proc_tree(self.pid))[0])

    def sample(self) -> dict:
        t = time.time()
        c = cpu_times()
        pct = round(100 * (c[0] - self._cpu[0]) / (c[1] - self._cpu[1]), 1) if c and self._cpu and c[1] > self._cpu[1] else None
        self._cpu = c
        cpu_s, rss = tree_usage(proc_tree(self.pid))
        cores = round((cpu_s - self._tree[1]) / max(t - self._tree[0], 1e-3), 2)
        self._tree = (t, cpu_s)
        mem = memory()
        gpus = gpu_sample(os.environ.get("CUDA_VISIBLE_DEVICES"))
        for g in gpus:
            g.pop("procs", None)
            g.pop("_gid", None)
        s = dict(t=round(t, 1), cpu=pct, load=loadavg(), mem_used_gb=mem[0] if mem else None,
                 mem_total_gb=mem[1] if mem else None, job_cores=max(cores, 0.0), job_mem_gb=round(rss, 2), gpus=gpus)
        self.samples.append(s)
        return s

    def write(self):
        import json
        d = dict(host=self.host, cpus=os.cpu_count(), interval_s=self.interval, samples=list(self.samples))
        part = f"{self.path}.part{os.getpid()}"
        with open(part, "w", encoding="utf-8") as f:
            json.dump(d, f)
        pathmap.replace(part, self.path)

    def _run(self):
        while True:
            try:
                self.sample()
                self.write()
            except Exception as e:                # noqa: BLE001 - the job goes on without its resource record
                print(f"[cluster] could not sample the node: {e}", flush=True)
            if self.halt.wait(self.interval):
                return

    def start(self) -> "NodeSampler":
        from . import bgthreads
        self.thread = bgthreads.start(self._run, name="node-monitor", stop=self.halt.set)
        return self

    def stop(self, timeout: float = 15.0):
        """Ended and waited for (a sample's nvidia-smi call, its write): the node runner removes its work folder and
        exits next, and a write cut there left resources.json.part<pid> beside the record."""
        from . import bgthreads
        bgthreads.stop_join(getattr(self, "thread", None), self.halt.set, timeout=timeout)


def _read_json(path: str):
    import json
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def cluster_jobs(project, keep: int = 40) -> list[dict]:
    """The project's jobs on cluster lanes, by lane: [{lane, kind, jobs: [{job, type, chain, state (submitting /
    pending / running / ending), where (the scheduler's words), cluster_id, node, submitted, started, wait_s, run_s,
    host_cpus, samples (the node's last `keep` resource samples, cluster/resources.json)}]}] - from the catalog's
    running jobs (cluster_* parameters, as cluster.poll keeps them) and the files the node runner writes."""
    import json
    from . import lanes as lanes_
    try:
        df = project.jobs()
        run = df[df["status"] == "running"]
    except Exception:                            # noqa: BLE001
        return []
    try:
        cfg = lanes_.load(project)
    except Exception:                            # noqa: BLE001
        cfg = {}
    def _params(r):
        try:
            return json.loads(r.params) if isinstance(r.params, str) else dict(r.params or {})
        except ValueError:
            return None

    now, by_lane = time.time(), collections.OrderedDict()
    heads = collections.OrderedDict()            # head id -> (row, params): one entry per submission, its head's
    for r in run.itertuples():                   # row - also when the head has finished before the rest of its chain
        p = _params(r)                           # (early ingest): the allocation still runs its other jobs
        if p is None or p.get("run_device") != "cluster":
            continue
        hid = int(p.get("cluster_head") or r.id)
        if hid in heads:
            continue
        if hid != int(r.id):
            hr = df[df["id"] == hid]
            hp = _params(next(hr.itertuples())) if len(hr) else None
            if hp is None:
                continue
            head = next(hr.itertuples())
            if head.status != "running":         # (as cluster.poll: its run's keys are the running members')
                hp = dict(hp, **{k: v for k, v in p.items() if k.startswith("cluster_")})
            heads[hid] = (head, hp)
        else:
            heads[hid] = (r, p)
    for r, p in heads.values():
        lane = p.get("cluster_lane") or (p.get("lane") or {}).get("name") or "?"
        top = os.path.join(project.root, "jobs", r.name, "cluster")
        cids = p.get("cluster_ids") or [p.get("cluster_id")]        # a movie chain in parts: one row per part
        for k, cid in enumerate(cids):
            d = top if len(cids) == 1 else os.path.join(top, f"part{k:02d}")
            st = _read_json(os.path.join(d, "started.json")) or {}
            res = _read_json(os.path.join(d, "resources.json")) or {}
            sub = p.get("cluster_submitted")
            started = st.get("time")
            state = p.get("cluster_state") or ("submitting" if not cid else "pending")
            if started and state == "pending":       # the node runner began before the scheduler said so
                state = "running"
            if len(cids) > 1:
                state = "ended" if os.path.exists(os.path.join(d, "exit.json")) else "running" if started else "pending"
            if p.get("cluster_gone"):
                state = "ending"
            chain = [int(x) for x in (p.get("cluster_chain") or [])]
            names = {int(x.id): x.name for x in df[df["id"].isin(chain)].itertuples()} if chain else {}
            by_lane.setdefault(lane, []).append(dict(
                job=r.name + (f" (part {k + 1} of {len(cids)})" if len(cids) > 1 else ""), type=r.type,
                chain=[names.get(c, f"{c:03d}") for c in chain if c != int(r.id)], state=state,
                where=p.get("cluster_where") or "", note=p.get("cluster_note") or "", cluster_id=cid,
                node=st.get("host") or res.get("host"), submitted=sub, started=started,
                wait_s=round((started or now) - float(sub), 1) if sub else None,
                run_s=round(now - float(started), 1) if started else None, host_cpus=res.get("cpus"),
                samples=(res.get("samples") or [])[-keep:], interval_s=res.get("interval_s")))
    return [dict(lane=k, kind=(cfg.get(k) or {}).get("kind"), poll_s=(cfg.get(k) or {}).get("poll_s"), jobs=v)
            for k, v in by_lane.items()]
