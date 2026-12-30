# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live view of a running 3D job for the dashboard: while the job runs, abinitio.LIVE hands every class-stage start's,
projection-matching round's, refinement iteration's and 3D classification iteration's maps to this module, which writes
them (downsampled, at most every few seconds, on a background thread so the job does not wait) as live/live3d_mN.mrc +
live/live3d.json in the job folder. The page shows the projections, the resolution and class sizes as they change,
and opens the current maps in the 3D viewer.

    with live_maps(project, job):   # scheduler.run_job wraps every particle job in this
        spec.run(...)

live3d.json: stage ("classes" class-average starts, "sgd" the ab initio start's projection-matching rounds, "refine",
"class3d"), it, n_iter, res (A per model, None unknown), counts (particles per model, None for a single model /
unknown), apix (of the written maps), models (number of live3d_mN.mrc files, N = 1..models), history (every step, also those not written: stage, it, res, counts, t),
updated, job, envelope_a (the current 3D sphere diameter in Å when known); with a refinement step fsc ({box_a, curves:
per model the half-map FSC per shell, it, stage}) and
fsc_history (every step's FSC, also those not written, oldest first, at most FSC_KEEP: {it, stage, box_a, step, curves},
each curve at most FSC_POINTS shells - every step-th shell, 3 decimals - so the page draws every iteration's curve after
a reload too; fsc_history.json in the job's data/ when the job ends); angles (abinitio._angle_hist of the step's orientations: refinement - every
particle in its model -, projection-matching rounds - the round's particles -, class-average starts - each class weighted by its particles). The files sit in the folder live/, which Job.organize (the jobs' tidy step) leaves alone, and go when the
job ends.

Every MAPS_EVERY_S and at each new stage the writer also keeps the full-size maps as the job's last-iteration record
(lastiter.py, data/NNN/last_iteration): unlike live/, it stays when the job fails or is killed (maps still waiting when
it fails are written then), and goes when it finishes.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import shutil
import threading
import time

import numpy as np
from . import lastiter, pathmap

LIVE_DIR = "live"
_HOOKS: list = []        # the live_maps hooks entered and not left in this process (abinitio.LIVE is the newest)
_HOOKS_LOCK = threading.Lock()
FSC_KEEP = 300           # FSC curves kept in live3d.json's fsc_history (one per refinement / classification step)
FSC_POINTS = 300         # shells per kept curve at most (a box 600 curve keeps every 2nd shell)


def live_dir(job) -> str:
    return os.path.join(job.path, LIVE_DIR)


def _num(r):
    return None if r is None or not math.isfinite(float(r)) else round(float(r), 2)


def compact_fsc(fsc: dict, it: int, stage: str) -> dict:
    """One step's FSC ({box_a, curves}) as fsc_history keeps it: every step-th shell (at most FSC_POINTS), 3 decimals;
    shell k of a kept curve is at k * step / box_a 1/A."""
    curves = fsc.get("curves") or []
    n = max((len(c) for c in curves if c), default=0)
    step = max(1, math.ceil(n / FSC_POINTS))
    out = [None if not c else [None if v is None or not math.isfinite(float(v)) else round(float(v), 3)
                               for v in c[::step]] for c in curves]
    return dict(it=int(it), stage=stage, box_a=float(fsc.get("box_a") or 0.0), step=step, curves=out)


@contextlib.contextmanager
def live_maps(project, job, every_s: float = 4.0, size: int = 128):
    from . import abinitio
    q: queue.Queue = queue.Queue(maxsize=1)
    hist: list = []
    last = [0.0, None]
    fsc_hist: list = []
    # the last-iteration record (lastiter.py): full-size maps taken at most every MAPS_EVERY_S and at each new stage,
    # held apart from the live view's snapshots (never replaced by one, never dropped at the end): written by the
    # writer, and when the job fails, the one still waiting is written by the job's thread
    rec = dict(t=0.0, stage=None, said=False, pending=None, seq=0, done=0)
    rlock = threading.Lock()
    clock = threading.Lock()                         # (taken from pending through written: the newest maps win, also
                                                     # when the job's thread writes while a slow writer still runs)
    lastiter.open_run(job)
    d = live_dir(job)
    ending = threading.Event()

    def keep_maps():
        with clock:
            with rlock:
                item, rec["pending"] = rec["pending"], None
            if item is None or item[3] <= rec["done"]:
                return
            _keep_maps(*item)
            rec["done"] = item[3]

    def _keep_maps(maps, apix, head, seq):
        try:
            t1 = time.perf_counter()
            if lastiter.write_3d(project, job, maps, apix, head) is not None and not rec["said"]:
                rec["said"] = True
                print(f"[live] {head['stage']} step {head['it']}: maps kept in "
                      f"{project.rel(lastiter.record_dir(job))} ({time.perf_counter() - t1:.2f} s); a run "
                      f"that stops keeps its last maps there", flush=True)
        except Exception as e:                       # noqa: BLE001 - a record never stops a job
            if not rec["said"]:
                rec["said"] = True
                print(f"[live] the last maps could not be kept on disk ({e!r}); the job goes on", flush=True)

    def writer():
        while True:
            item = q.get()
            if item is None or ending.is_set():
                return
            maps, head = item
            keep_maps()
            try:
                os.makedirs(d, exist_ok=True)
                for k, m in enumerate(maps):
                    p = os.path.join(d, f"live3d_m{k + 1}.mrc")
                    project.write_mrc(p + ".tmp.mrc", m, head["apix"])
                    pathmap.replace(p + ".tmp.mrc", p)
                for f in os.listdir(d):              # models gone since (e.g. 1 consensus map -> K class maps -> fewer)
                    if f.startswith("live3d_m") and f.endswith(".mrc") and f[8:-4].isdigit() and int(f[8:-4]) > len(maps):
                        with contextlib.suppress(OSError):
                            os.remove(os.path.join(d, f))
                with open(os.path.join(d, "live3d.json.tmp"), "w", encoding="utf-8") as fh:
                    json.dump(head, fh)
                pathmap.replace(os.path.join(d, "live3d.json.tmp"), os.path.join(d, "live3d.json"))
            except Exception:                        # noqa: BLE001 - a live view never stops a job
                pass

    def due(stage, it, n_iter) -> bool:
        """A snapshot is wanted: the first of a stage, the last of a stage, else every every_s seconds."""
        return not (time.time() - last[0] < every_s and stage == last[1] and it < n_iter)

    def hook(stage, it, n_iter, maps, res, apix, counts=None, extra=None, fsc=None, angles=None):
        import torch
        from . import gpu
        now = time.time()
        res = [_num(r) for r in res]
        counts = None if counts is None else [int(c) for c in counts]
        hist.append(dict(stage=stage, it=int(it), res=res, counts=counts, t=round(now, 1), **(extra or {})))
        if fsc and fsc.get("box_a"):                 # every step's curve, written or not (the page draws them all)
            fsc_hist.append(compact_fsc(fsc, it, stage))
            del fsc_hist[:-FSC_KEEP]
        if maps is None or not due(stage, it, n_iter):
            return
        last[0], last[1] = now, stage
        full = None
        if (now - rec["t"] >= lastiter.MAPS_EVERY_S or stage != rec["stage"]) and not getattr(hook, "shared", False):
            rec["t"], rec["stage"] = now, stage
            full = [m.detach().float().cpu().clone().numpy() for m in maps]     # (a copy: the job goes on with m)
        out = []
        b = max(maps[0].shape)
        for m in maps:
            v = m.float()
            if b > size:
                v = gpu.adaptive_avg_pool(v[None, None], (size, size, size))[0, 0]
            out.append(v.cpu().numpy().astype(np.float32))
        head = dict(stage=stage, it=int(it), n_iter=int(n_iter), res=res, counts=counts,
                    apix=float(apix) * b / max(out[0].shape), models=len(out), history=hist[-300:], updated=now,
                    job=job.name)
        if extra and "envelope_a" in extra:          # the sphere for these maps, before any later iteration grows it
            head["envelope_a"] = extra["envelope_a"]
        if fsc:                                      # this step's half-map FSC per model
            head["fsc"] = dict(fsc, it=int(it), stage=stage)
        if fsc_hist:                                 # and every step's before it (oldest first)
            head["fsc_history"] = list(fsc_hist)
        if angles:                                   # this step's orientations (abinitio._angle_hist)
            head["angles"] = dict(angles, it=int(it), stage=stage)
        if full is not None:                         # (replaces an older one not yet written)
            with rlock:
                rec["seq"] += 1
                rec["pending"] = (full, float(apix), head, rec["seq"])
        item = (out, head)
        try:
            q.put_nowait(item)
        except queue.Full:                           # the writer is busy: this one replaces the snapshot waiting
            with contextlib.suppress(queue.Empty):
                q.get_nowait()
            with contextlib.suppress(queue.Full):
                q.put_nowait(item)

    hook.due = due

    def stop():                                      # a snapshot still waiting is not wanted any more: dropped, so the
        ending.set()                                 # end marker always fits (a writer busy with a slow write and a
        with contextlib.suppress(queue.Empty):       # snapshot waiting made the old put time out: the writer wrote that
            q.get_nowait()                           # snapshot after the folder was removed - stale live maps of a
        with contextlib.suppress(queue.Full):        # finished job - and then waited for ever)
            q.put_nowait(None)
    from . import bgthreads
    th = bgthreads.start(writer, name="live3d", stop=stop)
    # abinitio.LIVE is one per process: two jobs inside live_maps at once (inline runs) would send one job's maps to
    # the other's hook - neither keeps maps in its record while they overlap; the hook entered before comes back after
    with _HOOKS_LOCK:
        if _HOOKS:
            for h in (*_HOOKS, hook):
                h.shared = True
        _HOOKS.append(hook)
        abinitio.LIVE = hook
    ok = False
    try:
        yield
        ok = True
    finally:
        with _HOOKS_LOCK:
            with contextlib.suppress(ValueError):
                _HOOKS.remove(hook)
            abinitio.LIVE = _HOOKS[-1] if _HOOKS else None
            if len(_HOOKS) == 1:                     # (alone again: its maps are its own)
                _HOOKS[0].shared = False
        bgthreads.stop_join(th, stop, timeout=60)    # (its write under way finishes before the folder goes)
        if ok:                                       # (finished: its results replace the record - Project.set_status)
            rec["pending"] = None
        else:                                        # failed: the maps still waiting are its last ones
            keep_maps()
        if fsc_hist:                                 # the iterations' FSC curves stay with the job (its FSC card)
            with contextlib.suppress(Exception):
                p = job.out("fsc_history.json")
                with open(p + ".tmp", "w", encoding="utf-8") as fh:
                    json.dump(dict(fsc_history=fsc_hist), fh)
                pathmap.replace(p + ".tmp", p)
        shutil.rmtree(d, ignore_errors=True)
