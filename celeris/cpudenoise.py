# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph viewers' CPU denoising: the micrograph on the screen and the next one, with the general network, in
the background, while no Denoise job can give them a picture soon (the Denoised switch's fallback: web/denoiseui.js,
denoise_api.py /api/project/denoise/cpu; for picking by hand on a machine whose GPUs are all busy).

    When   denoise_api.cpu_state / denoise_cpu: a micrograph the viewer shows with Denoised on, that has no picture of
           a Denoise job of its micrographs, while no Denoise job of these micrographs is running in its denoising
           phase (that one denoises the on-screen micrograph next, in well under a second on a GPU: the want file).
           A job that is queued (waiting for a GPU or for training micrographs), starting, loading, training,
           finished before this micrograph existed, failed, stopped or cleared does not stop it; the line's
           "on the CPU" link (force) asks for it in the denoising phase too. A Denoise job's picture, once made,
           is always the one shown (webapp micraw: the jobs first, this cache last).
    What   the general network shipped with Celeris (denoise.GENERAL_FILE) as it is: the micrograph read, Fourier-binned
           to the network's pixel (3 A; micrographs coarser than 3 A x 1.02 are refused, as the Denoise job refuses
           the general network there), normalised as a full sum (denoise.normalise_full), the network applied
           (denoise.apply_net, noise 0.5), written as the 8-bit preview on the raw preview's pixels
           (denoise.preview_png). Nothing is trained; micrographs without movies are not whitened (a Denoise job
           measures their noise shape over many micrographs; one micrograph's own spectrum holds its signal too).
    Where  the MotionCtf job's data/NNN/CpuDenoised/<stem>.png: a dashboard cache (storage.CACHE_DIRS), not a Denoise
           job's output - no job, summary, catalog row or latest_for sees it. A file older than the micrograph or the
           general network is made again.
    How    one worker process for the dashboard (Worker, _Child: `python -m celeris.cpudenoise`), started at the first
           request and ended after IDLE_S without one: niced (NICE), first in line for the kernel's out-of-memory
           killer (oomguard: child_env at the launch, apply() first in main), torch threads capped (threads(): min(8,
           CPUs / 2), CELERIS_CPU_DENOISE_THREADS), CELERIS_DEVICE=cpu and every GPU hidden (CUDA_VISIBLE_DEVICES and
           the AMD ones empty); it holds no GPU lock and never opens the catalog (the dashboard sends it file paths);
           each answer carries its task's id (a stray line is never taken for an answer); a process that does not
           end when stopped is left to a reaper thread and the queue goes on with a new one. Its
           queue keeps at most PER_VIEWER (2: current + next) per viewer, and a viewer's newer request replaces
           its pending ones (the user moved on); viewers silent for STALE_S are dropped. Never a sweep of a
           project.

Measured with the general network (UNet width 32, 4 levels, two inputs) through the worker process, a 4092 x 5760
float32 micrograph at 0.83 A (read, Fourier-binned to 1132 x 1594 at 3 A, denoised, picture written) on a 32-core
workstation with other work running: 4.1 - 4.5 s at 4 threads, 2.8 - 3.3 s at 8, 2.7 - 3.0 s at 16; the first
micrograph after the process starts about 0.8 s more.

Refused (with the reason on the switch's line): a project opened from a cluster node's copy (Project.remote), no
network installed, a micrograph without a pixel size or coarser than the network's, a micrograph whose file is gone.
"""
from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import sys
import threading
import time

CACHE = "CpuDenoised"       # data/NNN/<CACHE>/<stem>.png in the micrographs' MotionCtf job: a dashboard cache
PER_VIEWER = 2              # current + next: a viewer's pending requests, at most
VIEWERS_MAX = 8             # viewers remembered at once (the oldest dropped)
STALE_S = 120.0             # a viewer that has not asked again for this long has gone (its requests dropped)
IDLE_S = 600.0              # the worker process ends after this long without work (its memory back)
RETRY_S = 60.0              # a micrograph that failed is not tried again for this long (unless forced)
TASK_TIMEOUT_S = 180.0      # one micrograph taking longer: the worker process is ended, the task failed
EST_S = 6.0                 # time per micrograph before one has been measured (s; module docstring)
NICE = 10                   # the worker process's niceness (POSIX)
APIX_TOL = 1.02             # a micrograph's binned pixel may be this much coarser than the network's (as the job)


def threads() -> int:
    """Torch threads of the worker: CELERIS_CPU_DENOISE_THREADS, else min(8, CPUs / 2) (3.5 s at 8 threads vs 3.2 s at
    16 for a 1132 x 1594 micrograph: more threads buy little and take them from the dashboard and running jobs)."""
    v = os.environ.get("CELERIS_CPU_DENOISE_THREADS", "").strip()
    if v:
        try:
            return max(1, int(v))
        except ValueError:
            pass
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def network_file() -> str:
    from .denoise import GENERAL_FILE
    return GENERAL_FILE


def network_apix() -> float:
    """The general network's pixel (A) as the dashboard judges micrographs by it: denoise.DEFAULT_APIX_2D, the pixel it
    was trained at (tests/test_cpu_denoise.py checks the shipped file's info says the same). Never read from the file
    here: these checks run in poll handlers (the worker checks the file's own value when it denoises)."""
    from .denoise import DEFAULT_APIX_2D
    return float(DEFAULT_APIX_2D)


def cache_path(mc, stem: str) -> str:
    """Where the CPU picture of a micrograph of this MotionCtf job goes."""
    return os.path.join(mc.data_path, CACHE, os.path.basename(stem) + ".png")


def _mtime(p: str) -> float:
    try:
        return os.path.getmtime(p)
    except OSError:
        return -1.0


def fresh(out: str, mic: str) -> bool:
    """The picture exists, its micrograph exists (a purged / freed one's picture is not shown), and it is newer than
    the micrograph and the network (else it is made again)."""
    t, tm = _mtime(out), _mtime(mic)
    return t >= 0 and tm >= 0 and t >= tm and t >= _mtime(network_file())


class Refused(ValueError):
    """This micrograph cannot be denoised on the CPU (why: the message)."""


def _apix(row) -> float:
    try:
        a = float(row.get("apix"))
    except (TypeError, ValueError):
        return 0.0
    return a if a > 0 and a == a and a != float("inf") else 0.0


def refusal(project, mc, row: dict | None = None) -> str:
    """Why this micrograph (catalog row) cannot be denoised on the CPU ('' when it can): a cluster node's copy of the
    project, no general network installed, no pixel size, a pixel coarser than the network's, or its file gone
    (freed by a Live session, cleared, purged)."""
    if getattr(project, "remote", False):
        return "not on a cluster node's copy of the project"
    if not os.path.exists(network_file()):
        return "the general denoising network is not installed"
    if row is not None:
        a, na = _apix(row), network_apix()
        if not a:
            return "the micrograph has no pixel size in the catalog"
        if a > na * APIX_TOL:
            return f"the micrographs' pixel ({a:.2f} A) is coarser than the general network's ({na:g} A)"
        if not row.get("path") or not os.path.exists(project.abs(row["path"])):
            return "the micrograph's file is gone (freed, cleared or purged)"
    return ""


def task_for(project, mc, stem: str) -> dict:
    """What the worker needs for one micrograph (file paths and the pixel size: it never opens the catalog)."""
    stem = os.path.basename(stem)
    try:
        r = project.micrograph(mc, stem=stem)
    except KeyError:
        raise Refused(f"{stem}: no such micrograph in {mc.name}")
    why = refusal(project, mc, r)
    if why:
        raise Refused(why)
    mic = project.abs(r["path"])
    return dict(key=cache_path(mc, stem), mic=mic, apix=_apix(r), out=cache_path(mc, stem), stem=stem)


def picture(project, mc, stem: str) -> bytes | None:
    """The CPU picture of a micrograph (webapp micraw.png denoised=1, after the Denoise jobs' pictures), None when
    there is none or it is older than the micrograph or the network."""
    p = picture_path(project, mc, stem)
    if p is None:
        return None
    try:
        with open(p, "rb") as f:
            return f.read()
    except OSError:
        return None


def picture_path(project, mc, stem: str) -> str | None:
    """The CPU picture's file when it is there and fresh (one stat when it is not there: no catalog read)."""
    p = cache_path(mc, stem)
    if not os.path.exists(p):
        return None
    try:
        mic = project.abs(project.micrograph(mc, stem=os.path.basename(stem))["path"])
    except KeyError:
        return None
    return p if fresh(p, mic) else None


# --------------------------------------------------------------------------------------------- in the worker process
def denoise_task(task: dict, net=None, info=None) -> dict:
    """One micrograph denoised on the CPU and written as its preview picture (task_for's dict). Runs in the worker
    process; torch.device("cpu") only."""
    import numpy as np
    import torch

    from . import denoise as dn
    from .maputil import read_micrograph
    dev = torch.device("cpu")
    t0 = time.perf_counter()
    if net is None:
        net, info = dn.load_network(network_file(), dev)
    na = float((info or {}).get("apix") or dn.DEFAULT_APIX_2D)
    d = read_micrograph(task["mic"])
    x = dn.finite_or_mean(torch.from_numpy(np.array(d, np.float32)))
    y, a = dn.fourier_bin(x, float(task["apix"]), na)
    if a > na * APIX_TOL:
        raise Refused(f"its pixel {a:.2f} A is coarser than the general network's {na:g} A")
    xn, _ = dn.normalise_full(y)
    den = dn.apply_net(net, xn, dev, noise=0.5)
    if not bool(torch.isfinite(den).all()):
        raise ValueError("the denoised micrograph is not finite (NaN / inf)")
    clean_tmp(os.path.dirname(task["out"]))
    try:
        dn.preview_png(den.numpy(), d.shape[-2:], task["out"])
    except FileNotFoundError:                        # (its folder or tmp file removed meanwhile - a cache clear)
        dn.preview_png(den.numpy(), d.shape[-2:], task["out"])
    return dict(ok=True, seconds=round(time.perf_counter() - t0, 2), shape=list(den.shape), apix=round(a, 4))


TMP_AGE_S = 600.0           # a picture's tmp file older than this was left by a killed worker: removed


def clean_tmp(folder: str, age_s: float = TMP_AGE_S) -> int:
    """Tmp files a killed worker left in the cache folder (preview_png's <stem>.png.tmp<pid>_<tid>), older than age_s."""
    n = 0
    try:
        names = os.listdir(folder)
    except OSError:
        return 0
    now = time.time()
    for f in names:
        if ".png.tmp" in f:
            p = os.path.join(folder, f)
            if now - _mtime(p) > age_s:
                try:
                    os.remove(p)
                    n += 1
                except OSError:
                    pass
    return n


def main():
    """The worker process: tasks as JSON lines on stdin, one result line each on stdout (with the task's id); ends at
    end of input."""
    from .oomguard import apply
    apply()                                          # (first in line when memory runs out: this worker, not the dashboard)
    if hasattr(os, "nice"):
        try:
            os.nice(NICE)
        except OSError:
            pass
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)                                    # (anything else printed goes to stderr, never into the protocol)
    sys.stdout = sys.stderr
    import torch
    n = threads()
    torch.set_num_threads(n)
    from . import denoise as dn
    net = info = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        task = {}
        try:
            task = json.loads(line)
            if net is None:
                net, info = dn.load_network(network_file(), torch.device("cpu"))
            res = denoise_task(task, net, info)
        except Exception as e:                       # noqa: BLE001 - one micrograph's failure is that one's
            res = dict(ok=False, error=f"{type(e).__name__}: {e}"[:300])
        res["threads"] = n
        res["id"] = task.get("id") if isinstance(task, dict) else None
        out.write(json.dumps(res) + "\n")


# --------------------------------------------------------------------------------------------- in the dashboard
def worker_env() -> dict:
    """The worker process's environment: CPU only, every GPU hidden, no GPU lock, its thread count, this code (the
    launch adds oomguard's score: oomguard.child_env)."""
    n = threads()
    env = dict(os.environ)
    env.update(CELERIS_DEVICE="cpu", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
               ROCR_VISIBLE_DEVICES="", CELERIS_GPU_LOCKS="off", CELERIS_CPU_DENOISE_THREADS=str(n),
               OMP_NUM_THREADS=str(n), MKL_NUM_THREADS=str(n))
    env.pop("CELERIS_GPU_MAP", None)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # (the same checkout as the dashboard; an
    if os.path.basename(here) not in ("site-packages", "dist-packages"):     # installed package is found anyway)
        env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


STOP_WAIT_S = 5.0            # a worker process asked to end (or killed) is waited for this long, then left to a reaper


class _Child:
    """The worker process (one), started when needed; run(task) sends one task (with an id) and waits for the answer
    carrying that id - lines without it (a library printing before main() moves stdout) are dropped."""

    def __init__(self):
        self.p = None
        self.lines = None
        self.n = 0
        self.stuck = []                              # processes that would not end (left to reaper threads)

    def alive(self) -> bool:
        return self.p is not None and self.p.poll() is None

    def _start(self):
        from . import oomguard
        self.p = subprocess.Popen([sys.executable, "-m", "celeris.cpudenoise"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1,
                                  env=oomguard.child_env(worker_env()))
        self.lines = q = queue.Queue()
        out = self.p.stdout

        def read():
            for ln in out:
                q.put(ln)
            q.put(None)
        threading.Thread(target=read, daemon=True, name="cpu-denoise-read").start()

    def run(self, task: dict) -> dict:
        self.stuck = [q for q in self.stuck if q.poll() is None]
        if self.stuck:                               # (a hung disk: one more process would hang too - no pile-up)
            return dict(ok=False, error=f"an earlier CPU denoising process (pid {self.stuck[0].pid}) is stuck and "
                                        "could not be ended - a hung project disk? No new work until it ends")
        if not self.alive():
            self._start()
        self.n += 1
        tid = f"{os.getpid()}-{self.n}"
        try:
            self.p.stdin.write(json.dumps(dict(task, id=tid)) + "\n")
            self.p.stdin.flush()
        except (OSError, ValueError) as e:
            self.stop()
            return dict(ok=False, error=f"the CPU denoising process did not take the task ({e})")
        end = time.time() + TASK_TIMEOUT_S
        while True:
            try:
                ln = self.lines.get(timeout=max(0.0, end - time.time()))
            except queue.Empty:
                self.stop()
                return dict(ok=False, error=f"no answer within {TASK_TIMEOUT_S:.0f} s: the CPU denoising process was "
                                            "ended")
            if ln is None:
                self.stop()
                return dict(ok=False, error="the CPU denoising process ended")
            try:
                res = json.loads(ln)
            except ValueError:
                continue                             # (not an answer)
            if isinstance(res, dict) and res.get("id") == tid:
                return res                           # (an older task's late answer: dropped)

    def stop(self):
        """The process asked to end (stdin closed), killed after STOP_WAIT_S, and left to a reaper thread when even
        that does not end it (a read stuck on a hung network disk): the queue goes on with a new process."""
        p, self.p = self.p, None
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=STOP_WAIT_S)
            return
        except subprocess.TimeoutExpired:
            p.kill()
        try:
            p.wait(timeout=STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            self.stuck.append(p)                     # (run() refuses new work while it lives)
            threading.Thread(target=p.wait, daemon=True, name="cpu-denoise-reap").start()


class Worker:
    """The dashboard's one CPU denoiser: a thread feeding the worker process from a queue of at most PER_VIEWER
    micrographs per viewer, the newest viewer's first. run(task) -> {ok, seconds | error} (tests give their own)."""

    def __init__(self, run=None, stop=None):
        if run is None:
            child = _Child()
            run, stop = child.run, child.stop
        self._run, self._stop = run, stop or (lambda: None)
        self.cond = threading.Condition()
        self.views = collections.OrderedDict()       # viewer -> {"t": last request, "tasks": [task, ...]}
        self.running = None                          # the task being denoised
        self.failed = collections.OrderedDict()      # key -> (error, when), the last KEEP
        self.done = collections.OrderedDict()        # key -> seconds (this process's results), the last KEEP
        self.times = collections.deque(maxlen=8)
        self.thread = None

    # -- requests
    def request(self, viewer: str, tasks: list, force: bool = False) -> None:
        """A viewer's current (and next) micrograph: its pending tasks replaced by these (at most PER_VIEWER); one being
        denoised now is not queued again, nor one with a fresh picture, nor one that failed within RETRY_S."""
        now = time.time()
        with self.cond:
            keep = []
            for t in tasks:
                k = t["key"]
                if any(x["key"] == k for x in keep) or (self.running and self.running["key"] == k):
                    continue
                if fresh(t["out"], t["mic"]):
                    continue
                f = self.failed.get(k)
                if f and not force and now - f[1] < RETRY_S:
                    continue
                if force:
                    self.failed.pop(k, None)
                keep.append(t)
                if len(keep) >= PER_VIEWER:
                    break
            self.views.pop(viewer, None)
            self.views[viewer] = dict(t=now, tasks=keep)
            while len(self.views) > VIEWERS_MAX:
                self.views.popitem(last=False)
            self._prune(now)
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._loop, daemon=True, name="cpu-denoise")
                self.thread.start()
            self.cond.notify_all()

    def _prune(self, now):
        for v in [v for v, x in self.views.items() if now - x["t"] > STALE_S]:
            del self.views[v]

    def pending(self) -> list:
        """The keys waiting, in the order they would run."""
        with self.cond:
            return [t["key"] for x in reversed(list(self.views.values())) for t in x["tasks"]]

    def _next(self):
        """The next task (the newest viewer's first), or None."""
        self._prune(time.time())
        for v in reversed(list(self.views)):
            ts = self.views[v]["tasks"]
            while ts:
                t = ts.pop(0)
                if not fresh(t["out"], t["mic"]):
                    return t
        return None

    def _loop(self):
        idle_since = time.time()
        while True:
            t = None
            with self.cond:
                while t is None:
                    t = self._next()
                    if t is not None:
                        break
                    left = IDLE_S - (time.time() - idle_since)
                    if left <= 0:
                        break
                    self.cond.wait(timeout=min(left, 30.0))
                self.running = t
            if t is None:                            # idle: the process's memory back (outside the lock: a request
                self._stop()                         # or a state poll never waits for it); the next request restarts it
                idle_since = time.time()
                continue
            try:
                res = self._run(t)
            except Exception as e:                   # noqa: BLE001
                res = dict(ok=False, error=f"{type(e).__name__}: {e}")
            with self.cond:
                self.running = None
                if res.get("ok"):
                    self.failed.pop(t["key"], None)
                    _keep(self.done, t["key"], float(res.get("seconds") or 0))
                    if res.get("seconds"):
                        self.times.append(float(res["seconds"]))
                else:
                    _keep(self.failed, t["key"], (str(res.get("error") or "failed"), time.time()))
                self.cond.notify_all()
            idle_since = time.time()

    # -- state (a pure read of memory)
    def est_s(self) -> float:
        if not self.times:
            return EST_S
        s = sorted(self.times)
        return round(s[len(s) // 2], 1)

    def status(self, key: str) -> dict:
        """{state: running / queued / failed / '' , error?, est_s, ahead (tasks before it)}."""
        with self.cond:
            out = dict(state="", est_s=self.est_s())
            if self.running and self.running["key"] == key:
                out["state"] = "running"
                return out
            ahead = 1 if self.running else 0
            for x in reversed(list(self.views.values())):
                for t in x["tasks"]:
                    if t["key"] == key:
                        out.update(state="queued", ahead=ahead)
                        return out
                    ahead += 1
            f = self.failed.get(key)
            if f:
                out.update(state="failed", error=f[0])
            return out


KEEP = 256                  # results remembered (done / failed), the oldest forgotten


def _keep(d: collections.OrderedDict, k, v):
    d.pop(k, None)
    d[k] = v
    while len(d) > KEEP:
        d.popitem(last=False)


_WORKER = None
_WORKER_LOCK = threading.Lock()


def worker(create: bool = True):
    """The dashboard process's Worker (made at the first request; None before that when create is False)."""
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None and create:
            _WORKER = Worker()
        return _WORKER


if __name__ == "__main__":
    main()
