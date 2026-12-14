# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project's atomic models, for a model setting's chooser (the dashboard's /api/project/models): every model file the
project knows about, newest first, one entry per file (by its real path), so a model used before is one click away
instead of a walk through the file system again.

    - the models a finished job holds (FitModel / RefineModel ...: jobinputs type_holds "model", modelval.model_file),
      with the job's numbers (atoms, chains, CC_mask, Q);
    - the files in the project's models/ folder (PDB / AlphaFold DB entries downloaded by modelval.model_source,
      files copied in by the form's Upload…);
    - files (or PDB / AlphaFold ids) named in earlier jobs' `model` / `edits` settings that still exist.

Newest first: by the time of the job that made or last used it (a file in models/: its time if later).
Each entry's `value` is what the setting takes (modelval.model_source): a PDB / AlphaFold id for its own download in
models/ (models/6cvm.cif -> "6CVM"), a project-relative path inside the project, else the absolute path. `job_id` is
set for a job's own model, so a form with a model-job input (RefineModel, ModelValidate, ModelMap, ModelMorph) can
take the job instead (the fit's mirrored map comes with it).

Read from the catalog (one query), the summaries of the jobs holding a model and a stat per candidate file; the
result is kept per project until a job changes or the models/ folder does (CACHE_S at most), never walked on a poll.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from . import pathmap

MODEL_EXT = (".pdb", ".cif", ".mmcif", ".ent", ".pdb.gz", ".cif.gz", ".mmcif.gz", ".ent.gz")
PARAM_KEYS = ("model", "edits")             # settings that name a model file
CACHE_S = 30.0
_cache: dict = {}
_lock = threading.Lock()


def is_model_file(name: str) -> bool:
    return str(name).lower().endswith(MODEL_EXT)


def _id_value(fn: str) -> str | None:
    """The id a download in models/ stands for (modelval.model_source's own names), or None."""
    from .modelval import is_alphafold_id, is_pdb_id
    stem = fn[:-4] if fn.lower().endswith(".cif") else ""
    if stem and is_pdb_id(stem) and stem == stem.lower():
        return stem.upper()
    if stem and is_alphafold_id(stem) and stem == stem.lower():
        return stem.upper()
    return None


def _key_text(summ: dict) -> str:
    out = []
    if summ.get("cc_mask") is not None:
        out.append(f"CC_mask {float(summ['cc_mask']):.2f}")
    elif summ.get("cc") is not None:
        out.append(f"cc {float(summ['cc']):.2f}")
    if summ.get("q_mean") is not None:
        out.append(f"Q {float(summ['q_mean']):.2f}")
    return " · ".join(out)


def _sig(project) -> tuple:
    with project._db() as c:
        n, u = c.execute("SELECT COUNT(*), MAX(updated) FROM jobs").fetchone()
    try:
        m = os.stat(os.path.join(project.root, "models")).st_mtime
    except OSError:
        m = None
    return n, u, m


def records(project, use_cache: bool = True) -> list[dict]:
    """The project's models, newest first (see the module's docstring)."""
    key = os.path.realpath(project.root)
    sig = _sig(project)
    with _lock:
        hit = _cache.get(key)
        if use_cache and hit and hit[0] == sig and time.time() - hit[1] < CACHE_S:
            return [dict(r) for r in hit[2]]
    out = _records(project)
    with _lock:
        _cache[key] = (sig, time.time(), out)
    return [dict(r) for r in out]


def _records(project) -> list[dict]:
    from .jobinputs import _reg, type_holds
    from .modelval import is_alphafold_id, is_pdb_id, model_file
    from .project import Job
    root = project.root
    with project._db() as c:
        rows = c.execute("SELECT id, type, name, label, params, inputs, status, created, updated FROM jobs "
                         "WHERE status != 'deleted' ORDER BY id").fetchall()
    reg = _reg()
    holders = {t for t in {r[1] for r in rows} if "model" in type_holds(t, reg)}
    by_path: dict = {}

    def entry(p: str, st) -> dict:
        rp = os.path.realpath(p)
        e = by_path.get(rp)
        if e is None:
            r = pathmap.rel(rp, os.path.realpath(root))
            inside = not r.startswith("..") and not os.path.isabs(r)            # (absolute: on another Windows drive)
            fn = os.path.basename(p)
            e = by_path[rp] = dict(file=fn, path=pathmap.rel(p, root) if inside else p, value=None, source="file",
                                   inside=inside, bytes=int(st.st_size), mtime=float(st.st_mtime), t=float(st.st_mtime),
                                   job_id=None, job=None, type=None, label=None, key="", atoms=None, chains=None,
                                   map_job=None, used_by=[], pdb_id=None)
        return e

    def stat(p):
        try:
            st = os.stat(p)
            return st if os.path.isfile(p) else None
        except OSError:
            return None

    # 1. the models finished jobs hold
    jobs = {}
    for r in rows:
        try:
            jobs[int(r[0])] = Job(int(r[0]), r[1], r[2], r[3], json.loads(r[4] or "{}"), json.loads(r[5] or "[]"),
                                  r[6], root)
        except (ValueError, TypeError):
            continue
    for r in rows:
        j = jobs.get(int(r[0]))
        if j is None or j.type not in holders or j.status != "finished":
            continue
        p = model_file(j)
        st = stat(p) if p else None
        if st is None:
            continue
        e = entry(p, st)
        try:
            with open(os.path.join(j.path, "summary.json"), encoding="utf-8") as f:
                summ = json.load(f)
        except (OSError, ValueError):
            summ = {}
        mj = j.params.get("map")
        e.update(source="job", job_id=j.id, job=j.name, type=j.type, label=j.label or "", key=_key_text(summ),
                 atoms=summ.get("atoms"), chains=summ.get("chains"), map_job=int(mj) if str(mj or "").isdigit() and
                 int(mj) else None, t=float(r[7] or 0))           # the job's time, not the file's
    # 2. the models/ folder
    d = os.path.join(root, "models")
    try:
        names = sorted(os.listdir(d))
    except OSError:
        names = []
    for fn in names:
        if not is_model_file(fn):
            continue
        p = os.path.join(d, fn)
        st = stat(p)
        if st is None:
            continue
        e = entry(p, st)
        if e["source"] == "file":
            e["source"] = "models"
        e["pdb_id"] = _id_value(fn)
    # 3. files and ids earlier jobs' settings named; and who used each model
    for r in rows:
        j = jobs.get(int(r[0]))
        if j is None:
            continue
        mj = j.params.get("model_job")
        if str(mj or "").isdigit() and int(mj):
            fj = jobs.get(int(mj))
            p = model_file(fj) if fj is not None and fj.status == "finished" else None
            if p and os.path.realpath(p) in by_path:
                e = by_path[os.path.realpath(p)]
                e["used_by"].append(j.id)
                e["t"] = max(e["t"], float(r[7] or 0))        # a model used again comes up again
        for k in PARAM_KEYS:
            v = str(j.params.get(k) or "").strip()
            if not v:
                continue
            if (is_pdb_id(v) or is_alphafold_id(v)) and not os.path.exists(os.path.join(root, v)):
                a = str(j.params.get("assembly") or "").strip() if is_pdb_id(v) else ""
                p = os.path.join(d, f"{v.lower()}{'-assembly' + a if a else ''}.cif")
            else:
                p = os.path.expanduser(v)
                p = pathmap.join(root, p)
            if not is_model_file(p):
                continue
            st = stat(p)
            if st is None:
                continue
            e = entry(p, st)
            if j.id not in e["used_by"]:
                e["used_by"].append(j.id)
            e["t"] = max(e["t"], float(r[7] or 0))
    out = []
    for e in by_path.values():
        if e["pdb_id"] and e["source"] == "models":
            e["value"] = e["pdb_id"]
        else:
            e["value"] = e["path"]
        e["used_by"] = sorted(set(e["used_by"]), reverse=True)
        out.append(e)
    out.sort(key=lambda e: (-e["t"], -(e["job_id"] or 0), e["file"]))
    return out
