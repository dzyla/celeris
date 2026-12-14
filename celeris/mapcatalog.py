# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project's map catalog: every 3D volume the project holds, one row per file in the catalog's `maps` table, so a
map is found by what it is (kind, job, class, resolution, pixel size) without walking the job folders.

    maps(job_id, cls, kind, file, path, box, apix, resolution_a, sym, bytes, created, main)
        kind     map (the map before masking, or the only one) / masked / half1 / half2 / sharpened / mask /
                 local_resolution / composite / imported (an ImportMap job's map) / other (series frames, bodies,
                 templates, means, modes, segments ...)
        file     the file's plain name (classNN_ and jNNN_ prefixes off); path: relative to the project
        main     the file a reference to this job (and class) loads (jobinputs.map_paths): choosing it is choosing the job
    maps_indexed(job_id, updated): the jobs' catalog `updated` when their files were read

Rows are made from the files themselves (MRC headers only): index_job(project, job) replaces a job's rows; it runs
when a job finishes (Project.set_status). sync(project) brings the whole table up to date: jobs finished since (a
project made before the catalog, a job ingested from a cluster), changed since (a later summary), no longer finished
or deleted (their rows go); Project() runs it when it opens a project, Project.maps() before reading. A file a job
removes disappears at its next index. Every volume of a job folder (maps/ and the flat layout of older jobs) is
listed, 2D images (nz = 1) and particle stacks (.mrcs) are not; micrographs and tomograms live in data/ and are not
maps.
"""
from __future__ import annotations

import json
import os
import re
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS maps (
    job_id INTEGER, cls INTEGER, kind TEXT, file TEXT, path TEXT, box INTEGER, apix REAL, resolution_a REAL,
    sym TEXT, bytes INTEGER, created REAL, main INTEGER, PRIMARY KEY (job_id, path));
CREATE INDEX IF NOT EXISTS maps_kind ON maps (kind);
CREATE TABLE IF NOT EXISTS maps_indexed (job_id INTEGER PRIMARY KEY, updated REAL);
"""
KINDS = ("map", "masked", "half1", "half2", "sharpened", "mask", "local_resolution", "composite", "imported", "other")
_NAME_KIND = {"map_nomask": "map", "half1_unfil": "half1", "half1": "half1", "half2_unfil": "half2", "half2": "half2",
              "sharpened": "sharpened", "sharpened_masked": "masked", "map_masked": "masked", "mask": "mask",
              "sharpen_mask": "mask", "localres": "local_resolution", "localres_filtered": "sharpened",
              "sharpened_local": "sharpened", "local_b": "other",
              "composite_map": "composite", "nu_cutoff": "other", "local_reg_res": "other",
              # FitModel: the map the fitted model sits in (map_hand_flipped / map_target: older jobs' names); the map
              # calculated FROM a model (map_from_model, model_map in older jobs) stays "other"
              "map_fitted_into": "map", "map_hand_flipped": "map", "map_target": "map",
              "map_from_model": "other", "model_map": "other"}
_FRAMES = re.compile(r"(_f\d+|_frame\d+)$")          # series frames (Modes3D / ModeMaps / MultiBody motions)


def _plain(job, fn: str) -> tuple[str, int]:
    """(plain name, class) of a job's file name: jNNN_ prefix and classNN_ off."""
    if fn.startswith(job.prefix):
        fn = fn[len(job.prefix):]
    m = re.match(r"class(\d+)_(.*)$", fn)
    return (m.group(2), int(m.group(1))) if m else (fn, 0)


def kind_of(job, plain: str, names: set) -> str:
    """The kind of a map file from its plain name (and the job's other names)."""
    stem = plain[:-4]
    if stem == "map":                                # a refinement's masked map, beside its map_nomask.mrc
        return "imported" if job.type == "ImportMap" else ("masked" if "map_nomask.mrc" in names else "map")
    if _FRAMES.search(stem):
        return "other"
    return _NAME_KIND.get(stem, "other")


def _files(job) -> list[str]:
    """The job's .mrc files: maps/ (the current layout; then nothing is flat) or the flat folder of an older job."""
    for d in (os.path.join(job.path, "maps"), job.path):
        try:
            return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(".mrc")]
        except OSError:
            continue
    return []


def _header(path: str):
    """(box, apix, nz, bytes, mtime) from the MRC header (its first 52 bytes: nx ny nz mode, mx my mz, cell a b c) and
    the open file's fstat, or None: one open per file (each file system call cost ~3 ms on a linked network disk)."""
    import struct
    try:
        with open(path, "rb") as f:
            h = f.read(52)
            st = os.fstat(f.fileno())
    except OSError:
        return None
    if len(h) < 52:
        return None
    for e in ("<", ">"):
        nx, ny, nz, mode, _, _, _, mx, my, mz = struct.unpack(e + "10i", h[:40])
        if 0 < nx < 100000 and 0 < ny < 100000 and 0 < nz < 100000 and 0 <= mode < 20:
            a = struct.unpack(e + "f", h[40:44])[0]
            apix = a / mx if mx > 0 and a > 0 else 0.0
            return nx, apix, nz, int(st.st_size), float(st.st_mtime)
    return None


class _Listed:
    """A job seen through one listing of its folder: find() from the names listed (map_paths without a file system
    call per name it tries)."""

    def __init__(self, job, files):
        self._j = job
        self._names = {os.path.basename(p): p for p in files}

    def __getattr__(self, k):
        return getattr(self._j, k)

    def find(self, name: str):
        return self._names.get(self._j.prefix + name) or self._names.get(name)


def _summary(job) -> dict:
    try:
        with open(os.path.join(job.path, "summary.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def rows_of(project, job, jobs: dict | None = None) -> list[tuple]:
    """The catalog rows of a finished job's map files (jobs: {id: Job}, to find an input's symmetry without a query)."""
    from .jobinputs import map_paths, resolution
    summ = _summary(job)
    sym = summ.get("sym") or (job.params or {}).get("sym")
    if not sym and job.inputs:                       # a Sharpen / DensityModify / MaskCreate job: its map's symmetry
        try:
            src = (jobs or {}).get(int(job.inputs[0])) or project.job(int(job.inputs[0]))
            from .symalign import applied_sym
            sym = applied_sym(project, src, "") or None
        except (KeyError, ValueError):
            sym = None
    sym = str(sym).upper() if sym else None
    files = _files(job)
    lj = _Listed(job, files)
    by_cls: dict = {}
    for p in files:
        plain, k = _plain(job, os.path.basename(p))
        by_cls.setdefault(k, set()).add(plain)
    mains, rows = {}, []
    for p in files:
        plain, k = _plain(job, os.path.basename(p))
        h = _header(p)
        if h is None or h[2] <= 1:                   # not a volume (a 2D image)
            continue
        kind = kind_of(job, plain, by_cls.get(k, set()))
        if k not in mains:
            try:
                mains[k] = map_paths(lj, k)["map"]
            except Exception:                        # noqa: BLE001
                mains[k] = None
        res = None
        if kind in ("map", "masked", "half1", "half2", "sharpened", "imported", "composite"):
            try:
                res = resolution(summ, k) if summ else None
            except Exception:                        # noqa: BLE001
                res = None
        rows.append((job.id, k, kind, plain, project.rel(p), h[0], round(h[1], 5),
                     round(float(res), 3) if res and float(res) == float(res) else None, sym, h[3], h[4],
                     int(mains.get(k) == p)))
    return rows


def _write(c, job_id: int, rows: list, updated: float):
    c.execute("DELETE FROM maps WHERE job_id=?", (int(job_id),))
    c.executemany("INSERT OR REPLACE INTO maps VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    c.execute("INSERT OR REPLACE INTO maps_indexed VALUES (?, ?)", (int(job_id), float(updated)))


def index_job(project, job) -> int:
    """Replace a job's rows: its map files if it finished, none otherwise. Returns the rows written."""
    rows = rows_of(project, job) if job.status == "finished" else []
    with project._db() as c:
        r = c.execute("SELECT updated FROM jobs WHERE id=?", (int(job.id),)).fetchone()
        _write(c, job.id, rows, float(r[0]) if r else 0.0)
    return len(rows)


def drop_job(project, job_id: int, c=None):
    """A job's rows removed (deleted); c: inside the caller's transaction."""
    if c is None:
        with project._db() as c2:
            return drop_job(project, job_id, c2)
    c.execute("DELETE FROM maps WHERE job_id=?", (int(job_id),))
    c.execute("DELETE FROM maps_indexed WHERE job_id=?", (int(job_id),))


def sync(project) -> dict:
    """The catalog brought up to date with the jobs (see the module's docstring), in one read of the jobs and one write
    transaction. Returns dict(indexed, dropped, seconds)."""
    from .project import Job
    from .access import viewing
    t0 = time.time()
    if viewing() or getattr(project, "read_only", False):   # (a view-only server writes no rows: the maps as listed)
        return dict(indexed=0, dropped=0, seconds=0.0)
    with project._db() as c:
        jobs = c.execute("SELECT id, type, name, label, params, inputs, status, updated FROM jobs").fetchall()
        done = dict(c.execute("SELECT job_id, updated FROM maps_indexed").fetchall())
    status = {int(r[0]): (r[6], float(r[7] or 0)) for r in jobs}
    todo = [r for r in jobs if r[6] == "finished" and done.get(int(r[0])) != float(r[7] or 0)]
    gone = [i for i in done if i not in status or status[i][0] != "finished"]
    if not todo and not gone:
        return dict(indexed=0, dropped=0, seconds=round(time.time() - t0, 3))
    by_id = {}
    for r in jobs:
        try:
            by_id[int(r[0])] = Job(int(r[0]), r[1], r[2], r[3], json.loads(r[4]), json.loads(r[5]), r[6], project.root)
        except ValueError:
            pass
    made = []
    for r in todo:
        j = by_id.get(int(r[0]))
        if j is None:
            continue
        try:
            made.append((j.id, rows_of(project, j, by_id), float(r[7] or 0)))
        except Exception:                            # noqa: BLE001 - one odd job folder must not stop the others
            pass
    with project._db() as c:
        for i in gone:
            drop_job(project, i, c)
        for i, rows, u in made:
            _write(c, i, rows, u)
    return dict(indexed=len(made), dropped=len(gone), seconds=round(time.time() - t0, 3))


def table(project, job=None, kind=None):
    """The catalog (pandas), newest job first; job / kind narrow it."""
    import pandas as pd
    q, a = "SELECT * FROM maps WHERE 1=1", []
    if job is not None:
        q += " AND job_id=?"
        a.append(int(project.job(job).id))
    if kind is not None:
        ks = (kind,) if isinstance(kind, str) else tuple(kind)
        q += f" AND kind IN ({','.join('?' * len(ks))})"
        a += list(ks)
    with project._db() as c:
        return pd.read_sql(q + " ORDER BY job_id DESC, cls, kind, file", c, params=a)


def records(project, job_type: str | None = None, input_name: str | None = None) -> list[dict]:
    """The catalog as the dashboard's map chooser lists it: rows with the job's type / name / label and `ref` - the
    reference that loads this file when the input (job_type, input_name) takes its job ("job" or "job:class"; None:
    the file is not what a reference to its job loads, or the input does not take that job: choosing it imports it)."""
    from .jobinputs import _reg
    sync(project)
    t = table(project)
    jobs = {int(r.id): r for r in project.jobs().itertuples()}
    ok = None
    if job_type:
        reg = _reg()
        sp = reg.get(job_type)
        inp = next((i for i in sp.inputs if i.name == input_name), None) if sp else None
        ok = set(inp.types) if inp is not None else set()
    out = []
    for r in t.itertuples():
        j = jobs.get(int(r.job_id))
        if j is None:
            continue
        d = dict(job_id=int(r.job_id), job=j.name, type=j.type, label=j.label, cls=int(r.cls), kind=r.kind, file=r.file,
                 path=r.path, box=int(r.box), apix=r.apix, resolution_a=r.resolution_a, sym=r.sym, bytes=int(r.bytes),
                 created=r.created, main=bool(r.main))
        d["ref"] = (str(r.job_id) + (f":{int(r.cls)}" if r.cls else "")) if r.main and (ok is None or j.type in ok) \
            else None
        out.append({k: _json_safe(v) for k, v in d.items()})
    return out


def masks(project) -> list[dict]:
    """Every mask of the project for a mask setting's chooser, newest job first: the catalog's mask files, each with `value`
    - what the setting takes (jobs.load_mask): the job number when its mask.mrc is this file, else the file's project path
    (a class's mask, a Sharpen job's) - plus Create mask jobs still to run (status set, no file yet; the queue runs the
    new job after them, jobs.mask_jobs)."""
    out = []
    for r in records(project):
        if r["kind"] == "mask":
            out.append(dict(r, status="finished", value=str(r["job_id"]) if r["file"] == "mask.mrc" and not r["cls"] else r["path"]))
    for j in project.jobs().itertuples():
        if j.type == "MaskCreate" and j.status in ("queued", "waiting", "running"):
            out.append(dict(job_id=int(j.id), job=j.name, type=j.type, label=_json_safe(j.label), cls=0, kind="mask", file="mask.mrc",
                            path=None, box=None, apix=None, resolution_a=None, sym=None, status=j.status, value=str(int(j.id))))
    return sorted(out, key=lambda r: -r["job_id"])


def _json_safe(v):
    """NaN / inf (an unknown resolution, a missing label in pandas' columns) as None: JSON has no NaN."""
    import math
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):         # numpy scalars
        return _json_safe(v.item())
    return v
