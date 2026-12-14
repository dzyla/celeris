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

import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time

import numpy as np
from . import pathmap

RUN_TIMEOUT_S = 900.0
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
def _worker(req_path: str, out_path: str) -> int:
    """`python -m celeris.studio_fit run REQUEST RESULT`: one local fit; '@stage text' lines and the engine's log on
    stdout, the result (or {error}) as JSON in RESULT."""
    with open(req_path, encoding="utf-8") as fh:
        q = json.load(fh)
    say = lambda s: print(s, flush=True)            # noqa: E731
    dev = hold = None
    try:
        from . import gpu, modelzone
        if q.get("device", "auto") != "cpu" and not os.environ.get("CELERIS_DEVICE", "").lower() == "cpu":
            try:
                dev, hold, why = modelzone._gpu_slot("Studio fit")
                if dev is None:
                    say(f"@stage no GPU free ({why}): fitting on the CPU")
            except Exception as e:                  # noqa: BLE001 - the CPU always works
                say(f"@stage no GPU ({type(e).__name__}): fitting on the CPU")
        import torch
        from . import modelfit
        if dev is not None:
            gpu.set_device(dev)                     # (default() is that GPU from now on: modelfit._dev's)
        else:                                       # (no slot: never a GPU the ledger did not give)
            modelfit._dev = lambda: torch.device("cpu")
        r = local_fit(q["model"], q.get("transform"), q["map"], float(q.get("resolution") or 0.0), q.get("level"), log=say)
    except Exception as e:                          # noqa: BLE001 - said to the page
        r = dict(error=f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e))
    finally:
        if hold is not None:
            from . import gpulock
            gpulock.release_process_holds(hold)
    tmp = out_path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(r, fh)
    pathmap.replace(tmp, out_path)
    return 0 if "error" not in r else 1


class Run:
    """One local fit's worker process, followed on a thread: state starting | running | done | failed | cancelled."""

    def __init__(self, d: str, req: dict):
        self.id = secrets.token_hex(6)
        self.dir = d
        os.makedirs(d, exist_ok=True)
        self.req_path = os.path.join(d, f"fit_{self.id}.json")
        self.out_path = os.path.join(d, f"fit_{self.id}_result.json")
        with open(self.req_path, "w", encoding="utf-8") as fh:
            json.dump(req, fh)
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self.state, self.stage, self.lines, self.result, self.t0 = "starting", "starting the fitting process", [], None, time.time()
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        self.p = subprocess.Popen([sys.executable, "-m", "celeris.studio_fit", "run", self.req_path, self.out_path],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=child_env(env), text=True, bufsize=1,
                                  start_new_session=True)
        threading.Thread(target=self._follow, daemon=True, name=f"studio-fit-{self.id}").start()

    def _follow(self):
        for line in self.p.stdout:
            line = line.rstrip()
            if not line:
                continue
            if line.startswith("@stage "):
                self.stage, self.state = line[7:], "running"
            self.lines = (self.lines + [line])[-40:]
        self.p.wait()
        if self.state == "cancelled":
            self._clean()
            return
        try:
            with open(self.out_path, encoding="utf-8") as fh:
                self.result = json.load(fh)
        except (OSError, ValueError):
            self.result = dict(error=f"the fitting process ended without a result (exit {self.p.returncode}): "
                                     + " / ".join(self.lines[-3:]))
        self.state = "failed" if "error" in self.result else "done"
        self._clean()

    def _clean(self):
        """The request and result files gone (a cancelled worker's too; its GPU slot is an flock the kernel drops)."""
        for p in (self.req_path, self.out_path, self.out_path + ".part"):
            try:
                os.remove(p)
            except OSError:
                pass

    def cancel(self):
        if self.p.poll() is None:
            self.state = "cancelled"
            try:
                self.p.terminate()
                self.p.wait(10)
            except Exception:                         # noqa: BLE001
                self.p.kill()
        return self.status()

    def status(self) -> dict:
        if self.state in ("starting", "running") and time.time() - self.t0 > RUN_TIMEOUT_S:
            self.cancel()
            self.state, self.result = "failed", dict(error=f"the fit took longer than {RUN_TIMEOUT_S:.0f} s: cancelled")
        return dict(id=self.id, state=self.state, stage=self.stage, seconds=round(time.time() - self.t0, 1),
                    log=self.lines[-8:], result=self.result)


def start_local(prj, cache: str, obj: dict) -> dict:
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
    with _lock:
        for k in [k for k, r in _runs.items() if r.state not in ("starting", "running") and time.time() - r.t0 > 3600]:
            _runs.pop(k, None)
        r = Run(os.path.join(cache, "fits"), req)
        _runs[r.id] = r
    return r.status()


def run_status(rid: str) -> dict:
    r = _runs.get(str(rid))
    if r is None:
        raise KeyError(f"no fit {rid!r} (the dashboard was restarted?)")
    return r.status()


def cancel(rid: str) -> dict:
    r = _runs.get(str(rid))
    if r is None:
        raise KeyError(f"no fit {rid!r}")
    return r.cancel()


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
    if len(sys.argv) == 4 and sys.argv[1] == "run":
        sys.exit(_worker(sys.argv[2], sys.argv[3]))
    print("usage: python -m celeris.studio_fit run REQUEST.json RESULT.json", file=sys.stderr)
    sys.exit(2)
