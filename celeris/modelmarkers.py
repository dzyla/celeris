# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Validation markers drawn on a model in the 3D view (the kinds shown by Croll 2018 and Emsley et al. 2010): cis and twisted peptides, Ramachandran outliers and
allowed residues, rotamer outliers. Atom indices are those of the page's trace (modelval.trace_dict: heavy atoms in model
order), so the markers follow the atoms as they move. GET /api/project/modelmarkers?job= (the editor's autosaved
current.cif when it is newer than the job's model: the markers follow accepted edits). Cached per model file and mtime in
the job's data/NNN/model_markers.json."""
from __future__ import annotations

import json
import os

import numpy as np
from . import pathmap


def markers(m) -> dict:
    """dict(n_atoms, cis [{key, atoms [CA, C, N', CA'], pro (the next residue a proline), twisted}], rama [{key, cls 0
    outlier / 1 allowed, atom CA}], rotamer [{key, pct (Top8000 percentile), atoms (the side chain's heavy atoms, CB
    first)}]) of model m."""
    import torch

    from . import modelgeom as mg
    from . import modelval as mv
    from . import restraints as rs
    keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    sub = mv.subset(m, keep)
    g = mg.geometry(sub, clash="none")
    rr = mg.residues(sub)
    bb = mg.backbone(sub, rr)
    A, keys, names = bb["atoms"], rr["key"], np.asarray(rr["name"]).astype(str)
    out = dict(n_atoms=int(len(sub)), cis=[], rama=[], rotamer=[])
    for i in range(len(keys)):
        c = int(g["cis"][i]) if np.isfinite(g["cis"][i]) else 0
        if c and i + 1 < len(keys):
            at = [int(A["CA"][i]), int(A["C"][i]), int(A["N"][i + 1]), int(A["CA"][i + 1])]
            if min(at) >= 0:
                out["cis"].append(dict(key=str(keys[i]), atoms=at, pro=names[i + 1] == "PRO", twisted=c == 2))
        r = int(g["rama"][i])
        if r in (0, 1) and A["CA"][i] >= 0:
            out["rama"].append(dict(key=str(keys[i]), cls=r, atom=int(A["CA"][i])))
    try:                                         # rotamers: Top8000 grids on the restraints' topology (heavy atoms in order)
        one = mv.one_conformer_keep(sub)         # alternates: the restraints take each residue's highest-occupancy
        idx = np.arange(len(sub)) if one is None else np.flatnonzero(one)      # conformer (indices back into sub)
        T = rs.build(sub if one is None else mv.subset(sub, idx))
        if T.n == len(idx):
            tt = rs.Tensors(T, torch.device("cpu"))
            with torch.no_grad():
                rot = rs.rotamer_values(mg.validation_tensors(tt, T.x0), torch.from_numpy(T.x0))
            first = {}
            for a, r in enumerate(np.asarray(T.atom_res).tolist()):
                first.setdefault(int(r), int(idx[a]))
            an = sub.name.astype(str)
            for _name, (res, val) in rot.items():
                for r, p in zip(np.asarray(res).tolist(), np.asarray(val, float).tolist()):
                    if p >= rs.ROT_OUTLIER or int(r) not in first:
                        continue
                    k = int(rr["atom_res"][first[int(r)]])
                    side = [int(a) for a in np.flatnonzero(rr["atom_res"] == k) if an[a] not in ("N", "CA", "C", "O", "OXT")]
                    if side:
                        out["rotamer"].append(dict(key=str(keys[k]), pct=round(100 * p, 3), atoms=side))
    except Exception as e:                       # noqa: BLE001 - a model the restraints cannot type: no rotamer markers
        out["rotamer_error"] = f"{type(e).__name__}: {e}"
    return out


def for_job(project, ref, own_process: bool = False) -> dict:
    """markers() of a job's model (RefineModel / FitModel: fitted.cif; the editor's current.cif when newer), cached.
    own_process (the dashboard): a model not in the cache is measured in a process of its own (`python -m
    celeris.modelmarkers ROOT JOB`, which writes the cache) - restraints.build of a large model is seconds of Python
    (8 - 27 s a request on a large model, again after every accepted edit: the editor's model is newer) and in
    the dashboard's process it held the interpreter's lock from every other request meanwhile."""
    from . import modelval as mv
    from .access import cache_path, viewing
    j = project.job(ref)
    if viewing():                                # (a view-only server: measured here, kept in its own cache)
        own_process = False
    if own_process:
        src, cache, stamp, edited = _source(project, j)
        if src is None:
            return dict(n_atoms=0, cis=[], rama=[], rotamer=[], none=f"{j.name}: no model file found")
        d = _read_cache(cache, stamp)
        if d is not None:
            return d
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.setdefault("CELERIS_DEVICE", "cpu")
        r = _measure(project.root, j.name, env)
        d = _read_cache(cache, stamp)
        if d is None:                            # an edit saved the model meanwhile: the child measured that one (its
            src2, cache2, stamp2, _ = _source(project, j)       # stamp is the newer file's; the editor saves often)
            d = _read_cache(cache2, stamp2) if src2 is not None and stamp2 != stamp else None
        if d is None and r.returncode == 0:      # saved twice meanwhile (Extend / Fill gap accept residue by residue):
            d = _read_cache_newer(cache, stamp)  # the child's markers of the same file, as new as asked or newer
        if d is None:
            raise ValueError(f"{j.name}: the model's markers could not be made" + (
                f" (exit {r.returncode})" if r.returncode else "") + ": " + (r.stderr or r.stdout).strip()[-400:])
        return d
    src, cache, stamp, edited = _source(project, j)
    if src is None:
        return dict(n_atoms=0, cis=[], rama=[], rotamer=[], none=f"{j.name}: no model file found")
    d = _read_cache(cache, stamp)
    if d is not None:
        return d
    cache = cache_path(cache)                    # (a view-only server's: its own folder, access.cache_path)
    d = _read_cache(cache, stamp)
    if d is not None:
        return d
    d = dict(markers(mv.read_model(src)), stamp=stamp, edited=edited)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = f"{cache}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f)
    pathmap.replace(tmp, cache)
    return d


# The markers' process kept between requests: a new one per request spent ~1.4 s of its ~2.5 s importing torch and
# scipy (a 14k-atom model's markers themselves: 0.45 s), after every accepted edit. One request at a time; it ends itself
# after HELPER_IDLE_S without one (or when the dashboard's end closes its input); a helper that fails is replaced by a
# process of its own for that request (the way before).
HELPER_IDLE_S = 600.0
MEASURE_TIMEOUT_S = 600.0
_REPLY = "\x1ecelerismarkers "
_helper: dict = {"p": None, "env": None}
_helper_lock = __import__("threading").Lock()


def _stop(p) -> None:
    """End a helper and reap it (its pipes closed): no zombie, no descriptor left."""
    if p is None:
        return
    try:
        if p.poll() is None:
            p.kill()
        p.wait(5)
    except Exception:                                    # noqa: BLE001 - it ended on its own meanwhile
        pass
    for fh in (p.stdin, p.stdout):
        try:
            if fh is not None:
                fh.close()
        except OSError:
            pass


def _stop_helper() -> None:
    with _helper_lock:
        _stop(_helper["p"])
        _helper["p"] = None


__import__("atexit").register(_stop_helper)             # (the dashboard ends: the helper with it)


def _measure(root: str, job: str, env: dict):
    """The markers of a job made (cache written) in a process apart from the dashboard: the kept helper when it is
    free, else a process of its own (as before the helper: requests for other jobs never wait for one another).
    Returns an object with returncode, stdout, stderr (subprocess.run's); raises subprocess.TimeoutExpired after
    MEASURE_TIMEOUT_S, as subprocess.run did."""
    import subprocess
    import sys
    import types
    from .oomguard import child_env              # (the kernel's first choice when memory runs out, not the dashboard)
    if os.name != "nt" and _helper_lock.acquire(blocking=False):
        # (Windows: a process per request, as before the helper - the kept helper did not answer on GitHub's Windows
        # runner within MEASURE_TIMEOUT_S; tests/test_modelmarkers.py)
        try:
            p = _helper["p"]
            if p is None or p.poll() is not None or _helper["env"] != env:
                _stop(p)                                 # (ended after its idle time, or another environment: reaped)
                _helper["p"] = None
                p = subprocess.Popen([sys.executable, "-m", "celeris.modelmarkers", "--serve"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, env=child_env(env))
                _helper.update(p=p, env=env)
            p.stdin.write(json.dumps([root, job]) + "\n")
            p.stdin.flush()
            got = _reply(p, MEASURE_TIMEOUT_S)
            if got is not None:
                ok, text = got
                return types.SimpleNamespace(returncode=0 if ok else 1, stdout="", stderr=text)
            ended = p.poll() is not None
            _stop(p)
            _helper["p"] = None
            if not ended:                                # (no answer in time: as subprocess.run's timeout)
                raise subprocess.TimeoutExpired(p.args, MEASURE_TIMEOUT_S)
        except (OSError, ValueError):                    # (a helper that cannot start or ended: the way before)
            _stop(_helper["p"])
            _helper["p"] = None
        finally:
            _helper_lock.release()
    return subprocess.run([sys.executable, "-m", "celeris.modelmarkers", root, job], capture_output=True, text=True,
                          timeout=MEASURE_TIMEOUT_S, env=child_env(env))


def _reply(p, timeout: float):
    """(ok, error text) from the helper's next answer line, None when none came in time or it ended."""
    import queue
    import threading
    q: queue.Queue = queue.Queue()

    def read():
        try:
            while True:
                line = p.stdout.readline()
                if not line:
                    q.put(None)
                    return
                if line.startswith(_REPLY):
                    q.put(json.loads(line[len(_REPLY):]))
                    return
        except (OSError, ValueError):
            q.put(None)
    threading.Thread(target=read, daemon=True, name="markers-reply").start()
    try:
        r = q.get(timeout=timeout)
    except queue.Empty:
        return None
    return None if r is None else (bool(r[0]), str(r[1]))


def _serve():
    """python -m celeris.modelmarkers --serve: one [root, job] JSON line in, the cache made, one answer line out
    ([ok, error]); ends at the end of its input or after HELPER_IDLE_S without a request."""
    import queue
    import sys
    import threading
    out = sys.stdout
    sys.stdout = sys.stderr                          # (anything printed on the way: not taken for an answer)
    import torch  # noqa: F401 - the imports paid once (the point of the helper)
    from . import modelgeom, restraints  # noqa: F401
    from .project import Project
    q: queue.Queue = queue.Queue()

    def read():
        for line in sys.stdin:
            q.put(line)
        q.put(None)
    threading.Thread(target=read, daemon=True).start()
    while True:
        try:
            line = q.get(timeout=HELPER_IDLE_S)
        except queue.Empty:
            return
        if line is None:
            return
        try:
            root, job = json.loads(line)
            for_job(Project(root, sync_maps=False), job)
            ans = [True, ""]
        except Exception as e:                       # noqa: BLE001 - said to the dashboard, the helper goes on
            ans = [False, f"{type(e).__name__}: {e}"[-400:]]
        out.write(_REPLY + json.dumps(ans) + "\n")
        out.flush()


def _read_cache(cache: str, stamp):
    try:
        with open(cache, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("stamp") == stamp:
            return d
    except (OSError, ValueError):
        pass
    return None


def _read_cache_newer(cache: str, stamp):
    """The cache when it measured the same model file at stamp's time or later (the next poll brings the newest)."""
    try:
        with open(cache, encoding="utf-8") as f:
            d = json.load(f)
        s = d.get("stamp") or []
        if len(s) >= 2 and s[2:] == stamp[2:] and s[0] == stamp[0] and float(s[1]) >= float(stamp[1]):
            return d
    except (OSError, ValueError, TypeError):
        pass
    return None


def _source(project, j):
    """(model file, cache file, stamp, edited) of a job's markers; model file None when it has none."""
    from . import modelval as mv
    src = j.find("fitted.cif") or mv.model_file(j)
    if not src:                                  # a job that reads its model (ModelValidate): the one it names
        mj, name = (j.params or {}).get("model_job"), str((j.params or {}).get("model") or "")
        try:
            src = mv.model_file(project.job(mj)) if mj not in (None, "", 0) and not name else \
                (mv.model_source(project, name, log=lambda *a, **k: None) if name else None)
        except Exception:                        # noqa: BLE001 - no model to mark: an empty set, not an error
            src = None
    if not src or not os.path.isfile(src):
        return None, None, None, False
    cur = os.path.join(j.data_path, "model_edit", "current.cif")
    if os.path.isfile(cur) and os.path.getmtime(cur) >= os.path.getmtime(src):
        _, files = committed_model_files(os.path.dirname(cur))
        if "cif" in files:
            src = cur
    from .modelgeom import ROTAMER_DEFINITION
    stamp = [os.path.abspath(src), os.path.getmtime(src), ROTAMER_DEFINITION]
    return src, os.path.join(j.data_path, "model_markers.json"), stamp, src == cur


def committed_model_files(folder: str) -> tuple[str | None, set[str]]:
    """The current state's revision and the available model formats. Older sessions are upgraded on reopen."""
    try:
        with open(os.path.join(folder, "state.json"), encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    if not isinstance(st, dict) or "files_revision" not in st:
        return None, {"cif", "pdb"}
    revision = st["files_revision"]
    return revision, published_model_files(folder, revision)


def published_model_files(folder: str, revision: str | None) -> set[str]:
    """The files published for this revision. A model can have a valid mmCIF and no PDB representation."""
    if not revision:
        return set()
    try:
        with open(os.path.join(folder, "current_revision.json"), encoding="utf-8") as f:
            stamp = json.load(f)
        if isinstance(stamp, dict) and stamp.get("revision") == revision:
            return {kind for kind in ("cif", "pdb") if kind in (stamp.get("files") or ())
                    and os.path.isfile(os.path.join(folder, f"current.{kind}"))}
    except (OSError, ValueError):
        pass
    return set()


if __name__ == "__main__":                       # python -m celeris.modelmarkers ROOT JOB: the cache made (for_job)
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    import sys

    from .project import Project
    if sys.argv[1:2] == ["--serve"]:
        _serve()
    else:
        for_job(Project(sys.argv[1], sync_maps=False), sys.argv[2])
