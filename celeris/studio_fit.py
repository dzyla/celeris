# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fitting a model into a map from the Studio (web/studiofit.js the page's side): the Fit model
job's engine (modelfit.fit_model), nothing of its own.

    local    the model object as the scene places it (its transform) refined in the map as one rigid body
             (fit_model search "local", one copy, no hand test) in a worker process of its own (`python -m
             celeris.studio_fit run REQUEST RESULT`: the dashboard starts no GPU backend), on a GPU when the ledger has a
             slot free (modelzone._gpu_slot), else the CPU; progress lines on its stdout, cancelled by ending it. The
             result is the object's new transform (the fit's x_map = R x + d composed with the one it had), its
             correlation (fit_model's: about the mean, inside the model map's envelope, at the map's resolution), the
             atoms' mean map value and their share inside the contour, the shift of the model's centre and the rotation.
    global   a Fit model job queued (scheduler.queue_job) for the model's file in the map - a job of the project's queue
             with its own page; its solutions come back as candidate transforms of the object (candidates()).

The map and the model are read as the job reads them (modelfit._target with map_path: importmap._header + _cube; the
model file as studio.read_model), so a local fit from the same start gives the job's own transform (tests/
test_studio_fit.py; the record in docs/studio.md)."""
from __future__ import annotations

import glob
import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import time

import numpy as np
from . import pathmap

RUN_TIMEOUT_S = 900.0
POLL_GRACE_S = 180.0      # a fit no page has asked about for this long ends itself (a hidden tab polls once a minute)
STOP_WAIT_S = 30.0        # after a stop, how long the worker waits for the engine to come back before it exits anyway
_runs: dict = {}
_lock = threading.Lock()


def _compose(R, d, T) -> list:
    """The object's new transform: x -> R (R0 x + t0) + d, as 12 numbers (studio_align's form)."""
    from .studio_align import as_list, as_matrix
    R0, t0 = as_matrix(T)
    R = np.asarray(R, np.float64)
    # (a rotation again: the fit's R times R0, orthonormalised - rounding to 6 digits must not leave a scale)
    M = R @ R0
    u, _, vt = np.linalg.svd(M)
    M = u @ vt
    return as_list(M, R @ t0 + np.asarray(d, np.float64))


def _map_of(full: str) -> tuple:
    """(map z y x cube, apix, origin x y z A) as the Fit model job reads a map_path."""
    from .importmap import _cube, _header
    v, ap, o = _header(full)
    v, o, _ = _cube(v, o, ap)
    return v, float(ap), np.asarray(o, np.float64)


def _sample(v, apix: float, origin, X) -> np.ndarray:
    """The map (z y x) at points X (n, 3, x y z A), trilinear (0 outside)."""
    from scipy import ndimage
    p = (np.asarray(X, np.float64) - np.asarray(origin)) / apix
    return ndimage.map_coordinates(np.asarray(v, np.float32), [p[:, 2], p[:, 1], p[:, 0]], order=1, mode="constant", cval=0.0)


def local_fit(model_full: str, transform, map_full: str, resolution_a: float = 0.0, level=None, log=print) -> dict:
    """The model (file, placed by transform) refined in the map as a rigid body (module docstring). Returns {transform,
    R, d (the fit's own move of the placed model), cc, mean_value, inside (share of heavy atoms at or above level; None
    without one), shift_a, rotation_deg, resolution_a, atoms, seconds, device}."""
    from . import modelfit, studio
    from .studio_align import moved
    t0 = time.perf_counter()
    log("@stage reading the map")
    vol, apix, origin = _map_of(map_full)
    log("@stage reading the model")
    m = moved(studio.read_model(model_full), transform)
    heavy = modelfit._heavy(m)
    if heavy.sum() < 3:
        raise ValueError("fit: the model has fewer than 3 heavy atoms")
    x0 = np.asarray(m.xyz, np.float64)
    c0 = x0[heavy].mean(0)
    log(f"@stage fitting {int(heavy.sum()):,} atoms on {modelfit._dev()}")
    r = modelfit.fit_model(m, vol, apix, resolution_a, origin, search="local", check_hand=False, sym="C1",
                           copies=1, log=log)
    R, d = np.asarray(r["R"], np.float64), np.asarray(r["d"], np.float64)
    x1 = x0 @ R.T + d
    val = _sample(vol, apix, origin, x1[heavy])
    out = dict(transform=_compose(R, d, transform), R=R.tolist(), d=d.tolist(), cc=round(float(r["cc"]), 4),
               mean_value=round(float(val.mean()), 5),
               inside=None if level is None else round(float((val >= float(level)).mean()), 4),
               shift_a=round(float(np.linalg.norm(x1[heavy].mean(0) - c0)), 3),
               rotation_deg=round(float(modelfit.angle_between(np.eye(3), R)), 3),
               resolution_a=round(float(r.get("res_a") or resolution_a or 0.0), 3), atoms=int(heavy.sum()),
               seconds=round(time.perf_counter() - t0, 2), device=str(modelfit._dev()))
    return out


# ---------------------------------------------------------------------------------------------- the worker
class _Stopped(BaseException):
    """Raised in the worker's main thread when the fit is to end: cancelled (SIGTERM), its page gone, too long."""


def _write_result(out_path: str, r: dict) -> None:
    tmp = out_path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(r, fh)
    pathmap.replace(tmp, out_path)


def _watch(seen: str, grace_s: float, timeout_s: float, t0: float, stop, every: float = 1.0) -> str:
    """Wait until the fit is to end -> why ('' when stop was set): the heartbeat file `seen` (touched by every status
    request of the page, run_status) older than grace_s - the page went away, or the dashboard did and no page asks
    any more -, or the fit running longer than timeout_s."""
    while not stop.wait(every):
        now = time.time()
        if now - t0 > timeout_s:
            return f"the fit took longer than {timeout_s:.0f} s and was stopped"
        try:
            age = now - os.path.getmtime(seen)
        except OSError:                             # (removed: the run was cancelled or cleaned up)
            age = math.inf
        if age > grace_s:
            return "the fit was stopped because no page asked for it any more"
    return ""


def _worker(req_path: str, out_path: str) -> int:
    """`python -m celeris.studio_fit run REQUEST RESULT`: one local fit; '@stage text' lines and the engine's log on
    stdout (the run's log file), the result (or {error}) as JSON in RESULT. The fit ends itself when no page has asked
    for it for grace_s (the request's; _watch) or after timeout_s, and on SIGTERM (cancel): its GPU slot released."""
    import _thread
    import signal
    with open(req_path, encoding="utf-8") as fh:
        q = json.load(fh)
    say = lambda s: print(s, flush=True)            # noqa: E731
    why: dict = {}

    def stop_now(reason: str):
        if not why:
            why["reason"] = reason
            _thread.interrupt_main()

    def on_term(*_):
        why.setdefault("reason", "cancelled")
        raise _Stopped()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, signal.default_int_handler)   # (interrupt_main does nothing if SIGINT was ignored)
    done = threading.Event()

    def watcher():
        reason = _watch(q.get("seen") or req_path + ".seen", float(q.get("grace_s") or POLL_GRACE_S),
                        float(q.get("timeout_s") or RUN_TIMEOUT_S), time.time(), done)
        if not reason:
            return
        try:
            say(f"@stage {reason}")
        except Exception:                           # noqa: BLE001 - (a full disk: the stop goes on)
            pass
        stop_now(reason)
        if not done.wait(STOP_WAIT_S):              # (the main thread did not come back from the engine: ended here)
            try:
                _write_result(out_path, dict(error=reason, stopped=True))
            finally:
                os._exit(3)
    threading.Thread(target=watcher, daemon=True, name="studio-fit-watch").start()
    dev = hold = None
    try:
        try:
            from . import gpu, modelzone
            if q.get("device", "auto") != "cpu" and not os.environ.get("CELERIS_DEVICE", "").lower() == "cpu":
                try:
                    dev, hold, why_cpu = modelzone._gpu_slot("Studio fit")
                    if dev is None:
                        say(f"@stage no GPU free ({why_cpu}): fitting on the CPU")
                except Exception as e:              # noqa: BLE001 - the CPU always works
                    say(f"@stage no GPU ({type(e).__name__}): fitting on the CPU")
            import torch
            from . import modelfit
            if dev is not None:
                gpu.set_device(dev)                 # (default() is that GPU from now on: modelfit._dev's)
            else:                                   # (no slot: never a GPU the ledger did not give)
                modelfit._dev = lambda: torch.device("cpu")
            r = local_fit(q["model"], q.get("transform"), q["map"], float(q.get("resolution") or 0.0), q.get("level"), log=say)
        except (KeyboardInterrupt, _Stopped):
            r = dict(error=why.get("reason") or "the fit was interrupted", stopped=True)
        except Exception as e:                      # noqa: BLE001 - said to the page
            r = dict(error=f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e))
        finally:
            if hold is not None:
                from . import gpulock
                gpulock.release_process_holds(hold)
    except (KeyboardInterrupt, _Stopped):           # (the stop came while the slot was being released)
        r = dict(error=why.get("reason") or "the fit was interrupted", stopped=True)
    done.set()
    for _ in range(3):                              # (a stop that raced the end: the result written all the same)
        try:
            _write_result(out_path, r)
            break
        except (KeyboardInterrupt, _Stopped):
            continue
    return 0 if "error" not in r else 1


def _main(argv: list) -> int:
    if len(argv) == 3 and argv[0] == "run":
        return _worker(argv[1], argv[2])
    print("usage: python -m celeris.studio_fit run REQUEST.json RESULT.json", file=sys.stderr)
    return 2


RID = re.compile(r"^[0-9a-f]{12}$")
FINAL = ("done", "failed", "cancelled")


def _paths(d: str, rid: str) -> dict:
    b = os.path.join(d, f"fit_{rid}")
    return dict(req=b + ".json", out=b + "_result.json", log=b + ".log", seen=b + ".seen", run=b + ".run.json")


def _alive(pid: int, start) -> bool:
    from ._rescue import alive                       # (pid and start time: a reused pid is not the worker)
    return bool(pid) and alive(pid, start)


def _stale(seen: str, grace_s=None) -> bool:
    """The heartbeat older than the worker lives without one (grace, then STOP_WAIT_S and a margin): the worker has
    ended itself, whatever process holds its pid now (a pid without a start time - no /proc - is not trusted longer)."""
    try:
        age = time.time() - os.path.getmtime(seen)
    except OSError:
        return True
    return age > float(grace_s or POLL_GRACE_S) + STOP_WAIT_S + 15


def _stop_pid(pid: int, start, grace: float = 10.0) -> None:
    """SIGTERM to the worker if it is still the process recorded, SIGKILL after grace where there is one (not on
    Windows: its SIGTERM already ends the process). Its heartbeat is removed as well (clean), which ends it within a
    second in any case (_watch)."""
    import signal
    from ._rescue import _signal
    if not _alive(pid, start) or _signal(pid, start, signal.SIGTERM) != "sent":
        return
    t = time.time()
    while time.time() - t < grace:
        if not _alive(pid, start):
            return
        time.sleep(0.1)
    if hasattr(signal, "SIGKILL"):
        _signal(pid, start, signal.SIGKILL)


class Run:
    """One local fit's worker process: state starting | running | done | failed | cancelled. Everything about it is in
    files of the cache's fits/ folder - the request, the worker's log (its stdout), the heartbeat the page's polls
    touch, the result and the run record (pid, its start time, when it began) -, so a dashboard started again takes a
    running or finished fit over from them (adopt). Followed on a thread: the log's '@stage' lines, the end."""

    def __init__(self, d: str, rid: str, pid: int, start, t0: float, proc=None, gone: bool = False):
        self.id, self.dir, self.pid, self.start, self.t0, self.p = rid, d, int(pid or 0), start, float(t0), proc
        self.gone = gone                              # (adopted with a heartbeat too old: the worker has ended itself)
        self.f = _paths(d, rid)
        self.state, self.stage, self.lines, self.result = "starting", "starting the fitting process", [], None
        self._pos, self._part, self._cleaned = 0, "", False
        self._read_log()
        threading.Thread(target=self._follow, daemon=True, name=f"studio-fit-{rid}").start()

    @classmethod
    def start(cls, d: str, req: dict, argv: list | None = None) -> "Run":
        """A new fit's worker started (argv: the command before 'run REQUEST RESULT'; the module's by default)."""
        os.makedirs(d, exist_ok=True)
        rid = secrets.token_hex(6)
        f = _paths(d, rid)
        req = dict(req, seen=f["seen"], grace_s=float(req.get("grace_s") or POLL_GRACE_S),
                   timeout_s=float(req.get("timeout_s") or RUN_TIMEOUT_S))
        with open(f["req"], "w", encoding="utf-8") as fh:
            json.dump(req, fh)
        open(f["seen"], "w").close()
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        cmd = list(argv or [sys.executable, "-m", "celeris.studio_fit"]) + ["run", f["req"], f["out"]]
        t0 = time.time()
        with open(f["log"], "wb") as log:                # (a file, not a pipe: the worker outlives a dashboard restart)
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=child_env(env),
                                 start_new_session=True)
        from ._rescue import proc_start
        st = proc_start(p.pid)
        tmp = f["run"] + ".part"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(dict(id=rid, pid=p.pid, start=None if st is None else st[1], t0=t0, grace_s=req["grace_s"]), fh)
        pathmap.replace(tmp, f["run"])
        return cls(d, rid, p.pid, None if st is None else st[1], t0, proc=p)

    @classmethod
    def adopt(cls, d: str, rid: str) -> "Run | None":
        """A fit started by an earlier dashboard process, from its run record (None without one)."""
        if not RID.match(str(rid or "")):
            return None
        f = _paths(d, rid)
        try:
            with open(f["run"], encoding="utf-8") as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            return None
        return cls(d, rid, int(rec.get("pid") or 0), rec.get("start"), float(rec.get("t0") or time.time()),
                   gone=_stale(f["seen"], rec.get("grace_s")))

    def _running(self) -> bool:
        if self.p is not None:
            return self.p.poll() is None
        return not self.gone and _alive(self.pid, self.start)

    def _read_log(self):
        try:
            with open(self.f["log"], "rb") as fh:
                fh.seek(self._pos)
                b = fh.read()
        except OSError:
            return
        self._pos += len(b)
        text = self._part + b.decode("utf-8", "replace")
        parts = text.split("\n")
        self._part = parts.pop()
        for line in parts:
            line = line.rstrip()
            if not line:
                continue
            if line.startswith("@stage "):
                self.stage = line[7:]
                if self.state == "starting":
                    self.state = "running"
            self.lines = (self.lines + [line])[-40:]

    def _follow(self):
        while self.state not in FINAL and self._running():
            self._read_log()
            time.sleep(0.25)
        self._read_log()
        if self.state in FINAL:                      # (cancelled meanwhile)
            return
        try:
            with open(self.f["out"], encoding="utf-8") as fh:
                result = json.load(fh)
        except (OSError, ValueError):
            code = self.p.returncode if self.p is not None else None
            result = dict(error="the fitting process ended without a result"
                                + (f" (exit {code})" if code is not None else "") + ": " + " / ".join(self.lines[-3:]))
        self.result = result
        self.state = "failed" if "error" in result else "done"

    def clean(self):
        """The run's files gone (a cancelled worker's too; its GPU slot is an flock the kernel drops)."""
        self._cleaned = True
        for k in ("req", "out", "log", "seen", "run"):
            for p in (self.f[k], self.f[k] + ".part"):
                try:
                    os.remove(p)
                except OSError:
                    pass

    def cancel(self):
        if self.state not in FINAL or self._running():
            self.state = "cancelled"
            self.clean()                              # (the heartbeat gone: the worker ends itself as well)
            if self.p is not None:
                if self.p.poll() is None:
                    try:
                        self.p.terminate()
                        self.p.wait(10)
                    except Exception:                 # noqa: BLE001
                        self.p.kill()
                        try:
                            self.p.wait(5)
                        except Exception:             # noqa: BLE001
                            pass
            elif self.pid and not self.gone:
                _stop_pid(self.pid, self.start)
            self.result = None
        self.clean()
        return self.status(touch=False)

    def status(self, touch: bool = True) -> dict:
        """The run's state for the page; touch: the heartbeat renewed (the page still follows the fit)."""
        if touch and not self._cleaned and self.state not in FINAL:
            try:
                os.utime(self.f["seen"])
            except OSError:
                pass
        if self.state in ("starting", "running") and time.time() - self.t0 > RUN_TIMEOUT_S + STOP_WAIT_S + 30:
            self.cancel()                             # (the worker ends itself at its timeout: this is the backstop)
            self.state, self.result = "failed", dict(error=f"the fit took longer than {RUN_TIMEOUT_S:.0f} s and was stopped")
        return dict(id=self.id, state=self.state, stage=self.stage, seconds=round(time.time() - self.t0, 1),
                    log=self.lines[-8:], result=self.result)


FIT_FILE = re.compile(r"^fit_([0-9a-f]{12})(\.json|_result\.json|\.log|\.seen|\.run\.json)(\.part)?$")


def _sweep(d: str, older_s: float = 3600.0) -> None:
    """Files of fits that ended more than older_s ago removed (kept until then: a page asking again after a restart
    still gets the result): the files _paths names, of a run whose worker is gone or that has no record."""
    now = time.time()
    for p in glob.glob(os.path.join(d, "fit_*")):
        try:
            if now - os.path.getmtime(p) < older_s:
                continue
        except OSError:
            continue
        m = FIT_FILE.match(os.path.basename(p))
        if not m or (m.group(1) in _runs and _runs[m.group(1)].state not in FINAL):
            continue
        f = _paths(d, m.group(1))
        try:
            with open(f["run"], encoding="utf-8") as fh:
                rec = json.load(fh)
            if _alive(int(rec.get("pid") or 0), rec.get("start")):
                continue
        except (OSError, ValueError):
            pass
        try:
            os.remove(p)
        except OSError:
            pass


def start_local(prj, cache: str, obj: dict, argv: list | None = None) -> dict:
    """{model (project path), transform, map (project path), resolution, level} -> a Run's status (its id to poll)."""
    from . import studio
    mf, vf = studio._in(prj, str(obj.get("model") or "")), studio._in(prj, str(obj.get("map") or ""))
    if mf is None or not mf.lower().endswith(studio.MODEL_EXT):
        raise ValueError("fit: the model is not a model file of the project")
    if vf is None or not vf.lower().endswith(studio.MAP_EXT):
        raise ValueError("fit: the map is not a map file of the project")
    res = float(obj.get("resolution") or 0.0)
    if not (res == 0 or 1.0 <= res <= 50.0) or not math.isfinite(res):
        raise ValueError("fit: resolution 0 (the map's pixel size decides) or 1 .. 50 A")
    T = obj.get("transform")
    if T is not None:
        from .studio_align import check_transform
        errs: list = []
        T = check_transform(T, "transform", errs)
        if errs:
            raise ValueError("; ".join(errs))
    lv = obj.get("level")
    req = dict(model=mf, map=vf, transform=T, resolution=res, level=None if lv is None else float(lv),
               device=str(obj.get("device") or "auto"))
    d = os.path.join(cache, "fits")
    with _lock:
        for k in [k for k, r in _runs.items() if r.state not in ("starting", "running") and time.time() - r.t0 > 3600]:
            _runs.pop(k, None)
        if os.path.isdir(d):
            _sweep(d)
        r = Run.start(d, req, argv)
        _runs[r.id] = r
    return r.status()


def _run_of(rid: str, cache: str | None) -> "Run":
    rid = str(rid)
    with _lock:
        r = _runs.get(rid)
        if r is None and cache:                       # (started by an earlier dashboard process: its files)
            r = Run.adopt(os.path.join(cache, "fits"), rid)
            if r is not None:
                _runs[rid] = r
    if r is None:
        raise KeyError(f"no fit {rid!r}: it ended and its result was already read, or it was never started here")
    return r


def run_status(rid: str, cache: str | None = None) -> dict:
    """A fit's state (also one an earlier dashboard process started: cache, the Studio's cache folder); each call
    renews the heartbeat that keeps the worker going (_watch)."""
    return _run_of(rid, cache).status()


def cancel(rid: str, cache: str | None = None) -> dict:
    return _run_of(rid, cache).cancel()


# ---------------------------------------------------------------------------------------------- global: a Fit model job
def queue_global(prj, obj: dict) -> dict:
    """{model, map (project paths; map_job: the map object's job, for its symmetry), resolution, sym ('' : C1 for a
    file, the job's for a job's map), copies}: a Fit model job queued (global search, hand test, no full report).
    Returns {job, id, type}."""
    from . import studio
    from .scheduler import queue_job
    mf, vf = studio._in(prj, str(obj.get("model") or "")), studio._in(prj, str(obj.get("map") or ""))
    if mf is None or vf is None:
        raise ValueError("fit globally: the model and the map must be files of the project")
    res = float(obj.get("resolution") or 0.0)
    if not (res == 0 or 1.0 <= res <= 50.0):
        raise ValueError("fit globally: resolution 0 or 1 .. 50 A")
    sym = str(obj.get("sym") or "").strip()
    sett = dict(model=prj.rel(mf), search="global", copies=str(obj.get("copies") or "1"), resolution_a=res,
                validate=False, q_scores=False, sym=sym or "auto")
    inputs = {}
    mj = obj.get("map_job")
    if mj and obj.get("symmetric"):
        try:                                        # (a job number or its folder name, as the page's map object names it)
            inputs["map"] = int(prj.job(mj).id)
        except KeyError:
            raise ValueError(f"fit globally symmetric: no job {mj!r} in this project") from None
    else:
        sett["map_path"] = prj.rel(vf)
        if obj.get("symmetric") and not sym:
            raise ValueError("fit globally symmetric: this map is a file - give its point group (sym D2)")
    j = queue_job(prj, "FitModel", inputs, sett, str(obj.get("label") or "")
                  or f"studio_{os.path.splitext(os.path.basename(mf))[0]}")
    return dict(job=j.name, id=int(j.id), type=j.type, status=j.status)


def candidates(prj, job, model_rel: str, frame: dict | None = None, top: int = 12) -> dict:
    """A Fit model job's placements as transforms of the model object whose file is model_rel (the job fitted that
    file): {status, solutions [{number, cc, z, flipped, transform, trace (C-alphas as frame file voxels when frame
    {apix, origin} is given)}], confidence, hand_flipped, job}. A placement of the mirrored map (flipped) cannot be put
    in this map: it is listed, marked."""
    from . import modelfit, studio
    from .studio_align import as_list
    j = prj.job(job)
    st = dict(job=j.name, id=int(j.id), status=j.status)
    if j.status != "finished":
        return dict(st, solutions=[])
    f = j.find("solutions.json")
    if not f:
        raise ValueError(f"{j.name} has no solutions.json")
    with open(f, encoding="utf-8") as fh:
        d = json.load(fh)
    s = j.params or {}
    full = studio._in(prj, model_rel)
    if full is None:
        raise ValueError(f"no model {model_rel} in the project")
    m0 = d.get("model") or {}
    if m0.get("model") and os.path.normpath(str(m0["model"])) != os.path.normpath(model_rel) and \
            os.path.abspath(prj.abs(str(m0["model"]))) != os.path.abspath(full):
        raise ValueError(f"{j.name} fitted {m0['model']}, not {model_rel}: its placements are of another model")
    if m0.get("assembly"):
        raise ValueError(f"{j.name} fitted a biological assembly of {m0['model']}: not this model object")
    m = studio.read_model(full)
    # the atoms the job fitted (its chains / drop_chains: its centroid is theirs), the placement moves the whole object
    drop = str(m0.get("drop_chains") or "")
    if m0.get("chains") or (drop and drop.strip().lower() != "auto"):
        from . import chainsupport as cs_
        m = cs_.split(m, m0.get("chains") or "", drop)
    keep = modelfit._heavy(m)
    c = np.asarray(m.xyz, np.float64)[keep].mean(0)
    # the job's map frame: the padded cube's centre voxel (as run_fit_model's centre_a)
    sett = s.get("settings") or s
    mp = sett.get("map_path")
    if mp:
        vfull = prj.abs(mp)
        _, ap, o = _map_of(vfull)
        with __import__("mrcfile").open(vfull, header_only=True, permissive=True) as fh:
            n0 = max(int(fh.header.nx), int(fh.header.ny), int(fh.header.nz))
    else:
        tr = j.find(modelfit.FITTED_INTO)
        if not tr:
            raise ValueError(f"{j.name}: no map to place its solutions in")
        _, ap, o = _map_of(tr)
        with __import__("mrcfile").open(tr, header_only=True, permissive=True) as fh:
            n0 = max(int(fh.header.nx), int(fh.header.ny), int(fh.header.nz))
    centre_a = np.asarray(o) + (n0 // 2) * ap
    nm = np.asarray(m.name).astype(str)
    ca = (nm == "CA") | (nm == "P")
    X = np.asarray(m.xyz, np.float64)[ca]
    out = []
    for k, x in enumerate((d.get("solutions") or [])[:top]):
        R, T = np.asarray(x["R"], np.float64), np.asarray(x["T"], np.float64)
        dvec = T + centre_a - R @ c                           # x_map = R (x - c) + T + centre_a
        e = dict(number=x.get("number", k + 1), cc=x.get("cc"), cc_search=x.get("cc_search"), z=x.get("z"),
                 flipped=bool(x.get("flipped")), status=x.get("status"), transform=as_list(R, dvec))
        if frame and len(X):
            p = (X @ R.T + dvec - np.asarray(frame["origin"], np.float64)) / float(frame["apix"])
            e["trace"] = np.round(p, 2).ravel().tolist()
        out.append(e)
    return dict(st, solutions=out, confidence=d.get("confidence"), hand_flipped=d.get("hand_flipped"),
                model=(d.get("model") or {}).get("model"))


if __name__ == "__main__":                            # pragma: no cover - the worker
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    sys.exit(_main(sys.argv[1:]))
