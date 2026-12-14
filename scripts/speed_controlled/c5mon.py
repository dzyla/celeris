# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""C5 benchmark helpers: a sampler (load average, host RAM of a process group, GPU memory / utilisation and foreign
GPU processes) around one step, and page-cache eviction of input files (posix_fadvise, no root)."""
import json
import os
import subprocess
import threading
import time


def pg_rss(pgid):
    """Summed RSS (bytes) of the processes in process group pgid."""
    tot = 0
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as f:
                st = f.read().rsplit(")", 1)[1].split()
            if int(st[2]) != pgid:
                continue
            with open(f"/proc/{p}/statm") as f:
                tot += int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, IndexError, ValueError):
            pass
    return tot


def descendants(root):
    kids = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                with open(f"/proc/{p}/stat") as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
                kids.setdefault(ppid, []).append(int(p))
            except (OSError, ValueError, IndexError):
                pass
    out, todo = set(), [root]
    while todo:
        x = todo.pop()
        for k in kids.get(x, []):
            if k not in out:
                out.add(k)
                todo.append(k)
    return out


def tree_rss(root):
    tot = 0
    for p in descendants(root) | {root}:
        try:
            with open(f"/proc/{p}/statm") as f:
                tot += int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except OSError:
            pass
    return tot


def smi(gpus):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        uu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return {}, []
    idx = {u.split(",")[1].strip(): int(u.split(",")[0]) for u in uu.strip().splitlines()}
    g = {}
    for line in out.strip().splitlines():
        i, m, u = [x.strip() for x in line.split(",")]
        if int(i) in gpus:
            g[int(i)] = (float(m), float(u))
    procs = []
    for line in apps.strip().splitlines():
        u, pid, m = [x.strip() for x in line.split(",")]
        if idx.get(u) in gpus:
            procs.append((idx[u], int(pid), float(m)))
    return g, procs


class Sampler:
    """Samples every `dt` s while a step runs: load average, RSS of the step's processes, GPU memory / utilisation,
    and GPU processes that are not the step's own (another program on the card)."""

    def __init__(self, gpus, dt=5.0):
        self.gpus, self.dt = list(gpus), dt
        self.pid = None
        self.pgid = None

    def start(self, pid=None, pgid=None):
        self.pid, self.pgid = pid, pgid
        self.s = dict(load=[], rss=[], gmem={g: [] for g in self.gpus}, gutil={g: [] for g in self.gpus},
                      foreign=set(), cpu_total=[], cpu_mine=[])
        self._stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        hz = os.sysconf("SC_CLK_TCK")
        prev = None
        while not self._stop.is_set():
            mine_all = descendants(os.getpid()) | {os.getpid()}
            busy, mj = cpu_busy(), sum(cpu_jiffies(p) for p in mine_all)
            t = time.time()
            if prev is not None and t > prev[0]:
                dt = t - prev[0]
                self.s["cpu_total"].append((busy - prev[1]) / hz / dt)
                self.s["cpu_mine"].append(max(0.0, (mj - prev[2]) / hz / dt))
            prev = (t, busy, mj)
            self.s["load"].append(os.getloadavg()[0])
            if self.pgid:
                self.s["rss"].append(pg_rss(self.pgid))
            elif self.pid:
                self.s["rss"].append(tree_rss(self.pid))
            g, procs = smi(self.gpus)
            for i, (m, u) in g.items():
                self.s["gmem"][i].append(m)
                self.s["gutil"][i].append(u)
            mine = (descendants(self.pid) | {self.pid}) if self.pid else set()
            if self.pgid:
                mine |= {int(p) for p in os.listdir("/proc") if p.isdigit() and _pgid(int(p)) == self.pgid}
            for gi, pid, m in procs:
                if pid not in mine and m > 300:
                    self.s["foreign"].add((gi, pid, _cmd(pid)))
            self._stop.wait(self.dt)

    def stop(self):
        self._stop.set()
        self.t.join()
        s = self.s
        mean = lambda v: round(sum(v) / len(v), 2) if v else None          # noqa: E731
        return dict(load_mean=mean(s["load"]), load_max=max(s["load"], default=None),
                    rss_peak_gb=round(max(s["rss"], default=0) / 2**30, 2),
                    gpu_mem_peak_gb={g: round(max(v, default=0) / 1024, 2) for g, v in s["gmem"].items()},
                    gpu_util_mean={g: mean(v) for g, v in s["gutil"].items()},
                    cpu_cores_total_mean=mean(s["cpu_total"]), cpu_cores_mine_mean=mean(s["cpu_mine"]),
                    cpu_cores_foreign_mean=(round(max(0.0, sum(s["cpu_total"]) - sum(s["cpu_mine"])) / len(s["cpu_total"]), 2)
                                            if s["cpu_total"] else None),
                    foreign_gpu_procs=sorted(f"{g}:{p}:{c}" for g, p, c in s["foreign"]), samples=len(s["load"]))


def cpu_busy():
    """Busy jiffies of all CPUs (user+nice+system+irq+softirq+steal) from /proc/stat."""
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    return v[0] + v[1] + v[2] + v[5] + v[6] + v[7]


def cpu_jiffies(pid):
    """utime + stime + cutime + cstime of a process (its waited-for children included)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            st = f.read().rsplit(")", 1)[1].split()
        return int(st[11]) + int(st[12]) + int(st[13]) + int(st[14])
    except (OSError, IndexError, ValueError):
        return 0


def _pgid(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[2])
    except (OSError, ValueError, IndexError):
        return None


def _cmd(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return os.path.basename(f.read().split(b"\0")[0].decode())
    except OSError:
        return "?"


def evict(paths):
    """Drop the page cache of these files (clean pages, own files: no root). Returns the cached fraction after."""
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return cached_fraction(paths)


def cached_fraction(paths):
    tot = res = 0
    for p in paths:
        out = subprocess.run(["fincore", "-b", "-n", "-o", "RES,SIZE", p], capture_output=True, text=True).stdout
        try:
            r, s = out.split()
            res += int(r)
            tot += int(s)
        except ValueError:
            pass
    return round(res / tot, 4) if tot else None


def machine():
    """Hardware / OS facts (no host name)."""
    def sh(c):
        return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    return dict(cpu=sh("lscpu | sed -n 's/^Model name: *//p'"), threads=os.cpu_count(),
                ram_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
                gpus=sh("nvidia-smi --query-gpu=index,name,memory.total,power.limit --format=csv,noheader"),
                driver=sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1"),
                kernel=sh("uname -r"), disk=sh("lsblk -d -n -o MODEL,ROTA $(df --output=source . | tail -1 | "
                                                "sed 's/p[0-9]*$//') 2>/dev/null"))


def dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)
