# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Work shared among a job's GPUs, one worker thread per device, for jobs whose units are independent (micrographs,
movies, tilt series): gpu.job_devices says which devices a job's gpus setting gives it, map_devices runs the units.

Each worker thread first makes its device the thread's current one (gpu.set_device: tensors made on "cuda", events,
FFT plans and generators then go to that GPU - without it TemplateMatch left 3 of 4 GPUs idle or cuFFT failed) and caps
the process's memory there (engine.cap_memory). Results come back to the calling thread, which alone writes the job's
tables and catalog rows (one writer per job's rows). One device: the units run one after another in the calling thread,
exactly as a plain loop.

With several workers a worker's log lines name its unit (UnitLog: "[tomo tm] TS_041: sieve ..."; loops inside a unit
joined into one progress line for all workers) and a progress.Steps over the units estimates the time left from the
units' own durations and the number of workers (map_devices(label=, log=, steps=))."""
from __future__ import annotations

import queue
import re
import threading
import time
from typing import Callable, Iterable

from . import gpu

_END = object()


_WARM: set = set()                                   # devices warm_up has done in this process


def warm_up(devs):
    """Before the worker threads start, on this thread: the backend's lazily loaded parts that are not thread-safe to
    load. The first torch.linalg call on a GPU loads libtorch_cuda_linalg (LinearAlgebraStubs' lazy wrapper): two
    threads making it at once raised "lazy wrapper should be called at most once" (4 GPUs, MotionModel's solve_ex,
    the first movies; TemplateMatch's svd_basis eigh on 2 GPUs). Cheap: a few tiny operations per device,
    once per device and process (_WARM)."""
    import torch
    for d in dict.fromkeys(str(x) for x in devs):
        if not gpu.is_gpu(d) or d in _WARM:
            continue
        with gpu.use(d):
            a = torch.eye(3, device=d, dtype=gpu.wide(d)) * 2.0           # (MPS: no float64)
            torch.linalg.solve_ex(a, torch.ones(3, 1, device=d, dtype=a.dtype))
            torch.linalg.solve_ex(a.float(), torch.ones(3, 1, device=d))
            torch.linalg.eigh(a)
            x = torch.fft.rfft2(torch.ones(8, 8, device=d))
            torch.fft.irfft2(x, s=(8, 8)).median()
            gpu.synchronize(d)
        _WARM.add(d)


def start_device(dev):
    """A worker thread's first call: dev becomes its current device, the process's memory there is capped, and
    gpu.empty_cache does nothing in this thread (released by the caller after the workers: `release`)."""
    gpu.set_device(dev)
    gpu._SHARED.on = True
    if gpu.is_gpu(dev):
        from .engine import cap_memory
        cap_memory(dev)


PROGRESS_S = 30.0      # UnitLog: the workers' joined progress line at most this often


def named(msg: str, name: str) -> str:
    """msg with name after its leading [tag] ("[tomo tm] TS_041: sieve ..."), unless msg names it already."""
    if not name or re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w.-])", msg):     # (TS_1 is not in TS_10)
        return msg
    if msg.startswith("["):
        j = msg.find("] ")
        if j > 0:
            return f"{msg[:j + 2]}{name}: {msg[j + 2:]}"
    return f"{name}: {msg}"


class UnitLog:
    """A job's log as its map_devices workers write it. With several workers every line a worker writes names the
    unit it works on (label(item): a tilt series' name), after the line's [tag]; a loop's progress inside a unit
    (`unit_progress`) is joined over the workers into one line at most every PROGRESS_S seconds ("[tomo tm] 4
    tomograms: TS_041 67 %, TS_042 66 %, TS_043 67 %, TS_044 89 % of their 14292 rotations"). Lines of the calling
    thread, and every line with one worker, are written as they come (as the plain log)."""

    def __init__(self, log: Callable, noun: str = "tilt series"):
        self.log, self.noun, self.multi = log, noun, False
        self._tl = threading.local()
        self._lock = threading.Lock()
        self._prog: dict = {}                       # unit name -> (fraction, what, tag)
        self._last: float | None = None

    def __call__(self, msg: str):
        name = getattr(self._tl, "name", None)
        self.log(named(msg, name) if self.multi and name else msg)

    def begin(self, name: str):
        self._tl.name = name

    def end(self):
        name = getattr(self._tl, "name", None)
        self._tl.name = None
        with self._lock:
            self._prog.pop(name, None)

    def unit_progress(self, frac: float, what: str, tag: str) -> bool:
        """This worker's unit is frac done of `what` (its own loop's line is not written): True; False with one
        worker or outside a unit (the caller logs its line as before)."""
        name = getattr(self._tl, "name", None)
        if not self.multi or not name:
            return False
        now = time.time()
        with self._lock:
            self._prog[name] = (float(frac), what, tag)
            if self._last is None:
                self._last = now
            if now - self._last < PROGRESS_S:
                return True
            self._last = now
            rows = dict(self._prog)
        for tg in dict.fromkeys(v[2] for v in rows.values()):
            us = [(n, v) for n, v in rows.items() if v[2] == tg]
            whats = {v[1] for _, v in us}
            one = len(whats) == 1
            parts = ", ".join(f"{n} {100 * v[0]:.0f} %" + ("" if one else f" of {v[1]}") for n, v in us)
            self.log(f"{tg} {len(us)} {self.noun}: {parts}" + (f" of their {whats.pop()}" if one else ""))
        return True


def unit_progress(log, frac: float, what: str, tag: str) -> bool:
    """A loop's progress inside one unit of map_devices: joined with the other workers' when log is a UnitLog with
    several workers (True: the caller writes no line of its own), else False."""
    f = getattr(log, "unit_progress", None)
    return bool(f is not None and f(frac, what, tag))


RESULTS_PER_WORKER = 2       # map_devices: units a worker may have running or waiting for the caller at once


RESULT_WAIT_S = 0.5     # map_devices: the calling thread's wait for a result, in steps of this many seconds


def _next_result(res: queue.Queue):
    """The next item of the workers' result queue, waited for in short steps. A process-directed signal (SIGTERM,
    SIGINT) may be delivered to a worker thread: CPython then only sets a flag, and its handler runs on the main thread
    at its next bytecode - a wait with no timeout left a cancelled job running until a worker finished its unit
    (seconds to minutes: a Polish movie, a tomography series), past the scheduler's SIGKILL."""
    while True:
        try:
            return res.get(timeout=RESULT_WAIT_S)
        except queue.Empty:
            continue


def map_devices(devs: list, items: Iterable, work: Callable, done: Callable | None = None,
                init: Callable | None = None, stop: threading.Event | None = None, label: Callable | None = None,
                log: UnitLog | None = None, steps=None) -> int:
    """work(state, item) for every item, on the devices devs (one worker thread each; state = init(dev), else dev);
    done(item, result) on the calling thread as results arrive (in the order they finish when there are several
    devices). The first error stops the other workers after their current item and is raised here. Returns the
    number of items done. log: the UnitLog the work writes to (its lines name label(item) with several devices);
    steps: a progress.Steps over the items, given each item's start and end (time left with several at a time)."""
    devs = list(devs) or [gpu.default()]
    if log is not None:
        log.multi = len(devs) > 1

    def run(st, it):
        if log is not None:
            log.begin(str(label(it)) if label is not None else str(it))
        if steps is not None:
            steps.begin_unit(it)
        try:
            return work(st, it)
        finally:
            if steps is not None:
                steps.end_unit(it)
            if log is not None:
                log.end()
    if len(devs) == 1:
        st = init(devs[0]) if init is not None else devs[0]
        n = 0
        for it in items:
            if stop is not None and stop.is_set():
                break
            r = run(st, it)
            if done is not None:
                done(it, r)
            del r  # release a completed stack before allocating its successor
            n += 1
        return n
    warm_up(devs)
    q: queue.Queue = queue.Queue()
    for it in items:
        q.put(it)
    res: queue.Queue = queue.Queue()
    halt = threading.Event()
    room = threading.Semaphore(RESULTS_PER_WORKER * len(devs))    # units running or waiting for the caller's done()

    from .gpulock import current_chain, work_for
    tok = current_chain()                            # (the workers work for the caller's job: its GPU leases are theirs)

    def worker(dev):
        try:
            work_for(tok)
            start_device(dev)
            st = init(dev) if init is not None else dev
            while not halt.is_set() and not (stop is not None and stop.is_set()):
                if not room.acquire(timeout=0.2):    # (a caller slower than the workers: no growing backlog of
                    continue                         # results - TomoReconstruct's are volumes)
                if halt.is_set() or (stop is not None and stop.is_set()):
                    room.release()                   # (stopped while it waited for the slot: no new unit)
                    break
                try:
                    it = q.get_nowait()
                except queue.Empty:
                    room.release()
                    break
                res.put((it, run(st, it), None))
        except BaseException as e:                   # noqa: BLE001 - raised by the calling thread
            halt.set()                               # (here, not when the caller reads it: a caller busy in done()
            res.put((None, None, e))                 # left the other workers taking new units after the failure)
        finally:
            res.put(_END)
    from . import bgthreads
    threads = [bgthreads.start(worker, args=(d,), name=f"gpu-worker-{k}", stop=halt.set) for k, d in enumerate(devs)]
    err, ended, n = None, 0, 0
    try:
        while ended < len(threads):
            x = _next_result(res)
            if x is _END:
                ended += 1
                continue
            it, r, e = x
            if e is not None:
                err = err or e
                halt.set()
                continue
            try:
                if err is None and done is not None:
                    try:
                        done(it, r)
                    except BaseException as e:       # noqa: BLE001 - e.g. a failed write: the workers stop too
                        err = e
                        halt.set()
                        continue
            finally:
                del x, r  # both the message and its payload own the result
                room.release()                       # (this result is published: a worker may start another unit)
            n += 1
    except BaseException as e:                       # this thread interrupted (a signal's exception on a cluster node,
        halt.set()                                   # Ctrl+C): the workers stop after their unit. Not waited for here -
        if not bgthreads.interrupted(e):             # the caller's cleanup first (a node runner's last catalog copy
            bgthreads.join_all(threads, timeout=120)     # before SIGKILL); bgthreads waits for them at exit, so none
            release(devs)                            # is cut in torch (that aborted the process, exit 134)
        raise
    for t in threads:
        t.join()
    release(devs)
    if err is not None:
        raise err
    return n


def release(devs):
    """After a pool of GPU workers has ended (on the calling thread): the cached blocks they kept."""
    if any(gpu.is_gpu(d) for d in devs):
        gpu.empty_cache()


def describe(devs: list) -> str:
    """"GPU 0, 1, 2" / "the CPU" for a run log."""
    if not devs or not gpu.is_gpu(devs[0]):
        return f"{len(devs)} CPU worker(s)" if len(devs) > 1 else "the CPU"
    return "GPU " + ", ".join(str(d).split(":")[-1] for d in devs)
