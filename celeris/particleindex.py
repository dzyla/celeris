# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Small per-job indices that the Extract form reads in place of whole particle tables.
They are kept in the job's hidden folder .index/. Each is a cache made from the
job's tables, never a file of record: the integrity walk and the Files list skip the folder. An index is made again
when its stamp no longer matches.

  align.json     An alignment job (pipeline.ALIGN_TYPES) holding per-particle shifts. It records the extraction the
                 shifts are relative to, that extraction's pick job, the number of particles (used ones), whether each
                 particle is there once, and how far the aligned centres are from the picks (median / 95 %, A). These
                 are the numbers pipeline.recenter_sources lists. `covers` holds the same for other pick jobs whose
                 kept picks hold its particles, keyed by pick job and that job's stamp.
  pick_uids.npz  A pick job's kept picks' uids, sorted (pipeline.pick_uids: one SHA-256 per pick), with the stamp of
                 the table they were made from in the same file.

Each index records the stamps of the tables it was made from (table_stamp: the bytes of the table's index file and the
staged micrographs' names, sizes and times). A job run again, re-thresholded or rewritten has new tables and so a new
stamp, and its index is made again at the next read. Indices are written at the end of a job's run
(scheduler.run_job -> after_run) and, for jobs made before, at their first read. A project the dashboard cannot write
to keeps them in memory only (the last MEM_KEEP). Every file is written whole under a temporary name and renamed into
place, and carries its own stamps, so a reader never takes one file's content for another's table.

Measured on a copy of a project of 1.4 M kept picks (5,605 micrographs, 26 alignment jobs, cluster login node,
BeeGFS): recenter_sources took 88 - 100 s before the indices (every alignment's extraction table read whole, all
columns, and the kept picks hashed for the alignments of another pick job), 2.6 s with them.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING
import hashlib
import json
import os
import threading

import numpy as np

if TYPE_CHECKING:
    from .project import Job
    from .project import Project

from .jobrules import PICK2D_JOB_TYPES

PICK_TYPES = PICK2D_JOB_TYPES         # jobs with a picks table (project.consolidate)
INDEX_DIR = ".index"
VERSION = 2
COVER_STEP = 250                 # micrographs read at a time by cover (one shard of each table)
MEM_KEEP = 32                    # indices kept in memory where they cannot be written
_mem: dict = {}                  # index file -> its content, where it could not be written (another user's project)
_lock = threading.Lock()         # _mem
_wlock = threading.RLock()       # read-modify-write of an align.json (cover) in this process


def movie_rows(movie: np.ndarray) -> dict[int, np.ndarray]:
    """Row indices in ascending movie order, preserving the input order within each movie."""
    if not len(movie):
        return {}
    order = np.argsort(movie, kind="stable")
    ids = movie[order]
    starts = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    return dict(zip(ids[np.r_[0, starts]].tolist(), np.split(order, starts)))


def index_path(job, name: str) -> str:
    return os.path.join(job.path, INDEX_DIR, name)


def table_stamp(job, name: str) -> str | None:
    """The identity of a job's sharded table as it is now (None: no table): its index file's bytes and its staged
    micrographs (name, size, modification time). A table written again (write / rewrite / append / drop) changes
    it."""
    path = os.path.join(job.path, name)
    h = hashlib.sha1()
    try:
        with open(os.path.join(path, "index.json"), "rb") as f:
            h.update(f.read())
    except FileNotFoundError:
        return None
    try:
        staged = sorted(os.listdir(os.path.join(path, "staging")))
    except FileNotFoundError:
        staged = []
    for n in staged:
        if n.endswith(".npz") and n[:-4].isdigit():
            try:
                st = os.stat(os.path.join(path, "staging", n))
            except FileNotFoundError:
                continue
            h.update(f"|{n}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _keep_mem(p: str, content):
    with _lock:
        _mem.pop(p, None)
        _mem[p] = content
        while len(_mem) > MEM_KEEP:
            _mem.pop(next(iter(_mem)))


def _write(p: str, write) -> bool:
    """write(tmp) then rename onto p (pathmap.replace); False (nothing left behind) when the folder cannot be
    written to."""
    from .pathmap import replace
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        write(tmp)
        replace(tmp, p)
        return True
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


def _save_json(job, name: str, content: dict):
    """Written whole and renamed into place; a folder the process cannot write to keeps it in memory (_mem)."""
    p = index_path(job, name)

    def w(tmp):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(content, f)

    if _write(p, w):
        with _lock:
            _mem.pop(p, None)
    else:
        _keep_mem(p, content)


def _load_json(job, name: str) -> dict | None:
    """The index as this process last wrote it where it could not be written, else the file."""
    p = index_path(job, name)
    with _lock:
        if p in _mem:
            return _mem[p]
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------------------ alignments
def align_meta(project, rj, stamps: dict | None = None) -> dict:
    """An alignment job's index (align.json): ok (False with `why` when it holds no usable shifts), n, unique,
    extraction (its id), extraction_picks, shift_median_a, shift_p95_a, covers. Made when missing or stale.
    stamps: table stamps already computed in this call ({(job id, table): stamp}), shared by the caller's loop (many
    alignments of one extraction)."""
    rj = rj if hasattr(rj, "path") else project.job(rj)
    stamps = {} if stamps is None else stamps
    stamps.setdefault(("job", rj.id), rj)
    cur = _load_json(rj, "align.json")
    if cur is not None and cur.get("version") == VERSION and _fresh(project, cur, stamps):
        return cur
    return build_align_meta(project, rj, stamps)


def _stamp(project, job_id: int, table: str, stamps: dict) -> str | None:
    k = (int(job_id), table)
    if k not in stamps:
        j = stamps.get(("job", int(job_id)))
        if j is None:
            j = stamps[("job", int(job_id))] = project.job(int(job_id))
        stamps[k] = table_stamp(j, table)
    return stamps[k]


def _fresh(project, meta: dict, stamps: dict) -> bool:
    try:
        return all(_stamp(project, int(j), t, stamps) == s for j, t, s in meta.get("stamps", []))
    except (KeyError, ValueError):                  # a job of the stamps is gone: made again
        return False


def build_align_meta(project, rj, stamps: dict | None = None) -> dict:
    """align.json made from the tables (pipeline._aligned_centres: the alignment's used particles at their aligned
    centres in the extraction they were aligned on) and saved. A read error (OSError) is raised and nothing is
    saved: only what the tables say is kept."""
    from .pipeline import _centres
    rj = rj if hasattr(rj, "path") else project.job(rj)
    stamps = {} if stamps is None else stamps
    st = [[rj.id, "particles", _stamp(project, rj.id, "particles", stamps)]]
    try:
        ex0 = project.aligned_particles(rj)
        if ex0 is None:                              # (no particle job behind it: tomography's 2D classes)
            raise ValueError(f"{rj.name}: no extraction holds its particles")
        st.append([ex0.id, "particles", _stamp(project, ex0.id, "particles", stamps)])
        uid, centre, pick, _s, _x, _m, _e = _centres(project, rj)
    except (ValueError, KeyError) as e:
        meta = dict(version=VERSION, ok=False, why=str(e), stamps=st)
        if [table_stamp(project.job(j), t) for j, t, _ in st] == [x for _, _, x in st]:
            _save_json(rj, "align.json", meta)
        return meta
    d = np.linalg.norm(centre - pick, axis=1) if len(uid) else np.zeros(0)
    su = np.sort(uid)                                # (np.unique: 0.2 s for 1.4 M uids, a sort 0.1 s)
    meta = dict(version=VERSION, ok=True, n=int(len(uid)), unique=not bool((su[1:] == su[:-1]).any()),
                extraction=int(ex0.id), extraction_picks=int(ex0.params.get("picks") or -1),
                shift_median_a=round(float(np.median(d)), 1) if len(d) else 0.0,
                shift_p95_a=round(float(np.percentile(d, 95)), 1) if len(d) else 0.0,
                covers={}, stamps=st)
    if [table_stamp(project.job(j), t) for j, t, _ in st] == [x for _, _, x in st]:   # (not changed meanwhile)
        _save_json(rj, "align.json", meta)
    return meta


def cover(project, rj, meta: dict, picks) -> dict | None:
    """How an alignment's particles extracted from another pick job sit among these picks' kept picks: dict(particles,
    shift_median_a, shift_p95_a) when at least 90 % of its particles are kept picks of these (pipeline.recenter_sources'
    rule), else None. Exact: the alignment's uids are read COVER_STEP micrographs at a time and checked against these
    picks' kept picks on the same micrographs (a particle's uid comes from its own micrograph's pick); once more than
    10 % of its particles are proven not among them no reading of the rest can make 90 %, and it is ruled out (a pick
    job at other positions: after about a tenth of the micrographs). Otherwise the whole-table count. Kept in its
    index by pick job and that job's stamp."""
    from .pipeline import _centres
    rj, pj = project.job(rj), project.job(picks)
    ps = table_stamp(pj, "picks")
    c = (meta.get("covers") or {}).get(str(pj.id))
    if c is not None and c.get("stamp") == ps:
        return c if c.get("particles") else None
    n = int(meta.get("n") or 0)
    t = project.table(rj, "particles")
    ex0 = project.job(int(meta["extraction"]))
    cols = ["uid"] + (["used"] if "used" in t.columns else [])
    seg_m = t.segments()[0]
    fp = project.movies().set_index("id")["fingerprint"]
    memo = _pass_memo(("kept", pj.id, ps))
    ex_memo = _pass_memo(("extracted", ex0.id, table_stamp(ex0, "particles")))
    miss, out = 0, False
    for a in range(0, len(seg_m), COVER_STEP):      # (uids only: the alignment's and its extraction's, no positions)
        take = seg_m[a:a + COVER_STEP]
        z = t.read(cols, take)
        u = z["uid"][np.asarray(z["used"], bool)] if "used" in z else z["uid"]
        # a miss: a particle cut from a pick on this micrograph (its uid in the extraction's rows of it) that is no
        # kept pick of these picks there - nor anywhere else (a uid hashes its own micrograph's fingerprint)
        miss += int((np.isin(u, _uids_at(project, ex0, take, ex_memo))
                     & ~np.isin(u, _uids_at(project, pj, take, memo, fp))).sum())
        if miss > 0.1 * n:                          # (proven: at most n - miss < 90 % can be inside)
            out = True
            break
    if not out:                                      # (90 % may be inside: the whole-table count)
        uid, centre, pick, *_ = _centres(project, rj)
        ins = np.isin(uid, pick_uids(project, pj))
        inside, n = int(ins.sum()), len(uid)
        dist = [np.linalg.norm(centre[ins] - pick[ins], axis=1)]
    if out or not n or inside < 0.9 * n:
        res = dict(stamp=ps, particles=None)
    else:
        d = np.concatenate(dist)
        res = dict(stamp=ps, particles=inside, shift_median_a=round(float(np.median(d)), 1),
                   shift_p95_a=round(float(np.percentile(d, 95)), 1))
    with _wlock:                                     # (the index as it is now: kept only if still of these tables)
        cur = _load_json(rj, "align.json")
        if cur is not None and cur.get("stamps") == meta.get("stamps") and table_stamp(pj, "picks") == ps and \
                [table_stamp(project.job(j), t) for j, t, _ in meta.get("stamps", [])] == \
                [x for _, _, x in meta.get("stamps", [])]:
            _save_json(rj, "align.json", dict(cur, covers=dict(cur.get("covers") or {}, **{str(pj.id): res})))
    return res if res.get("particles") else None


# ------------------------------------------------------------------------------------------------ picks
def pick_uids(project, picks) -> np.ndarray:
    """The uids (sorted) of a pick job's kept picks, from its index (pick_uids.npz: the uids and the stamp of the
    table they were made from, one file) or made from the picks table and saved: the uids their particles get when
    extracted (project.particle_uids)."""
    pj = project.job(picks)
    ps = table_stamp(pj, "picks")
    p = index_path(pj, "pick_uids.npz")
    with _lock:
        hit = _mem.get(p)
    if hit is not None and hit[0] == ps:
        return hit[1]
    try:
        with np.load(p, allow_pickle=False) as z:
            if str(z["stamp"]) == str(ps) and int(z["version"]) == VERSION:
                return z["uids"]
    except (OSError, ValueError, KeyError):
        pass
    u = kept_uids_at(project, pj, None)
    if table_stamp(pj, "picks") != ps:               # (changed meanwhile: not kept)
        return u

    def w(tmp):
        with open(tmp, "wb") as f:
            np.savez(f, uids=u, stamp=np.array(str(ps)), version=np.array(VERSION))

    if _write(p, w):
        with _lock:
            _mem.pop(p, None)
    else:
        _keep_mem(p, (ps, u))
    return u


def _pass_memo(key) -> dict:
    """A dict kept for the current pipeline.extraction_reads() block (one recenter_sources: the alignments of one
    extraction check the same micrographs' picks), else a new one."""
    from .pipeline import _ex_reads
    kept = getattr(_ex_reads, "cache", None)
    if kept is None:
        return {}
    return kept.setdefault(("memo",) + tuple(key), {})


def _pick_groups(project: Project, pj: Job, movies: list | None, fp: Any = None, cols: Sequence[str] = ()) -> tuple:
    """Kept IDs by movie and optional columns in the same stable movie order."""
    from .project import particle_uids
    z = project.table(pj, "picks").read(["x_a", "y_a", "keep", *cols], movies)
    keep = np.asarray(z["keep"], bool)
    if not keep.any():
        return {}, {c: np.empty(0) for c in cols}
    if fp is None:
        fp = project.movies().set_index("id")["fingerprint"]
    groups = movie_rows(np.asarray(z["movie"])[keep])
    xy = np.column_stack((z["x_a"][keep], z["y_a"][keep]))
    uids = {m: particle_uids(fp.at[m], xy[rows]) for m, rows in groups.items()}
    if not cols:
        return uids, {}
    order = np.flatnonzero(keep)[np.concatenate(list(groups.values()))]
    return uids, {c: np.asarray(z[c])[order] for c in cols}


def _uids_at(project: Project, job: Job, movies: np.ndarray | Sequence[int], memo: dict, fp: Any = None) -> np.ndarray:
    """Cache each movie once. Picks need fingerprint hashes, extractions already store IDs."""
    want = [int(m) for m in movies if int(m) not in memo]
    if want:
        if fp is None:
            z = project.table(job, "particles").read(["uid"], want)
            memo.update({m: z["uid"][r] for m, r in movie_rows(z["movie"]).items()})
        else:
            memo.update(_pick_groups(project, job, want, fp)[0])
        for m in want:
            memo.setdefault(m, np.empty(0, np.int64))
    return np.concatenate([memo[int(m)] for m in movies] or [np.empty(0, np.int64)])


def kept_uids_at(project, picks, movies, fp=None) -> np.ndarray:
    """Sorted kept IDs for the requested movies, or all movies when movies is None."""
    groups, _ = _pick_groups(project, picks, movies, fp)
    uid = np.concatenate(list(groups.values())) if groups else np.empty(0, np.int64)
    uid.sort()
    return uid


def pick_columns(project: Project, pj: Job, cols: list, movies: list | None = None) -> tuple:
    """Sort kept picks by ID, breaking ties by movie and then by original row order."""
    groups, values = _pick_groups(project, pj, movies, cols=cols)
    uid = np.concatenate(list(groups.values())) if groups else np.empty(0, np.int64)
    order = np.argsort(uid, kind="stable")
    return uid[order], {c: v[order] for c, v in values.items()}


# ------------------------------------------------------------------------------------------------ job end
def after_run(project, job, log=print):
    """At the end of a job's run: its index, so the Extract form reads it at once (a pick job: its kept picks' uids;
    an alignment: align.json). Never raises."""
    from .pipeline import ALIGN_TYPES
    try:
        j = project.job(job.id if hasattr(job, "id") else job)
        if j.status != "finished":
            return
        if j.type in PICK_TYPES and os.path.isfile(os.path.join(j.path, "picks", "index.json")):
            pick_uids(project, j)
        elif j.type in ALIGN_TYPES and os.path.isfile(os.path.join(j.path, "particles", "index.json")):
            align_meta(project, j)
    except Exception as e:                            # noqa: BLE001 - an index is made again when read
        log(f"note: the particle index of {getattr(job, 'name', job)} was not written ({type(e).__name__}: {e})")
