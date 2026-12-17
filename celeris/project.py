# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Project store (docs/project-design.md): jobs in one chronological list of descriptive folders, heavy per-micrograph
data apart from them (purgeable, rebuildable), a SQLite catalog as the index.

    myproject/
      project.db  project.json  JOBS.md
      jobs/004_extract_336A_1.32apx_f16/    job.json, summary.json, particles.npz, figures, exports (small)
      data/004/Particles/<session>/<stem>.mrcs + .npz                   heavy / per-micrograph, by job number
      Trash/                                                           deleted jobs

A job is referred to by its number (4, "004"), its folder name, or its label (the descriptive part, which can be
renamed: nothing refers to it). Jobs record their inputs by number.

Particle identity, two forms of the same thing:
  key = "<movie stem>:<x A>:<y A>" (e.g. 14sep05c_00024sq_00003hl_00002es:4234.5:1663.2): readable, decodes on its
        own (parse_key), stored with every particle;
  uid = first 63 bits of SHA-256(movie fingerprint, position in A rounded to 0.1 A): the same particle has the
        same uid in every extraction job, in any project and after re-processing, so a selection (a Select job: a
        list of uids) applies to any extraction of the same picks. One-way; the catalog maps it back.
Movie fingerprint = SHA-256 of the file name, size and its first and last MiB.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
import glob
import copy
import functools
import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import catalogdb, clock, lanepaths, pathmap
from .jobrules import PICK2D_JOB_TYPES
from .tables import ShardedTable

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY, type TEXT, name TEXT UNIQUE, label TEXT, params TEXT, inputs TEXT, status TEXT,
    created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS movies (
    id INTEGER PRIMARY KEY, path TEXT UNIQUE, stem TEXT, subdir TEXT, fingerprint TEXT, import_job INTEGER,
    added REAL);
CREATE TABLE IF NOT EXISTS micrographs (
    job_id INTEGER, movie_id INTEGER, path TEXT, apix REAL, ny INTEGER, nx INTEGER,
    defocus_u REAL, defocus_v REAL, defocus_angle REAL, ctf_fit_res REAL, meta TEXT, created REAL,
    PRIMARY KEY (job_id, movie_id));
CREATE TABLE IF NOT EXISTS picks (
    job_id INTEGER, movie_id INTEGER, path TEXT, n_candidates INTEGER, n_kept INTEGER, threshold REAL,
    created REAL, PRIMARY KEY (job_id, movie_id));
CREATE TABLE IF NOT EXISTS chunks (
    job_id INTEGER, movie_id INTEGER, table_path TEXT, stack_path TEXT, n INTEGER, box INTEGER, apix REAL,
    created REAL, PRIMARY KEY (job_id, movie_id));
CREATE TABLE IF NOT EXISTS purged (
    movie_id INTEGER, kind TEXT, path TEXT, held TEXT, bytes INTEGER, mtime REAL, fingerprint TEXT, job_id INTEGER,
    tag TEXT, state TEXT, time REAL, PRIMARY KEY (path, tag));
CREATE TABLE IF NOT EXISTS freed (
    job_id INTEGER, movie_id INTEGER, path TEXT, bytes INTEGER, time REAL, state TEXT, PRIMARY KEY (job_id, movie_id));
"""
# purged: files of micrographs moved out by a purge (storage.quarantine; Best micrographs page): where each was (path)
# and is (held), state quarantined / restored / deleted; a micrograph with a quarantined or deleted row is purged
# freed: micrographs of a MotionCtf job deleted while the job (or its readers) ran, once every reader had done them
# (micfree.py: the Live session's micrographs); state freed / rebuild (asked to be made again); a row counts only
# while its file is missing, and is dropped when the micrograph is written again


@contextmanager
def new_job_params(**kw):
    """Parameters every job this thread makes inside gets in its first catalog row (Project.new_job's INSERT), so they
    are there even when the process ends before queue_job writes the rest (a mark such as the Denoised switch's
    quick=True)."""
    old = getattr(_local, "new_job_params", None)
    _local.new_job_params = dict(old or {}, **kw)
    try:
        yield
    finally:
        _local.new_job_params = old


# jobs of the movie chain before an extraction (micrographs, their selections, picks): looked for in the history of the
# extraction a particle chain ends at (Project.ancestor)
MOVIE_CHAIN_JOBS = ("Import", "DownloadEMPIAR", "MotionCtf", "RefitCtf", "ImportMicrographs", "Curate", "BestMicrographs",
                    "Starred", "MicrographSubset", "Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "TemplateMatch", "FilamentPick",
                    "FilamentNet", "ImportPicks")
_PARTICLES_FROM: dict | None = None


def _particles_from() -> dict:
    """{job type: the parameter its particles come from} of the registry (read once: 2 ms a registry build, and every
    ancestor lookup walks the particle chain)."""
    global _PARTICLES_FROM
    if _PARTICLES_FROM is None:
        try:
            from .jobinputs import _reg
            _PARTICLES_FROM = {t: sp.particles_from for t, sp in _reg().items()}
        except Exception:                               # (a registry that cannot load here: the plain names)
            return {}
    return _PARTICLES_FROM


@contextmanager
def make_into(job):
    """Inside, the job a job type's make() creates (its Project.new_job call while jobs._new_job has armed this) is
    `job` itself, made again: same number, its catalog row given the new parameters, inputs and label (the folder renamed
    with the label) instead of a new row - the dashboard's Edit and restart of a stopped / failed job with new inputs
    (scheduler.edit_job), after Project.clear_run moved its last run to the Trash. Every other job made inside (a join,
    a drawn selection) is made as usual. Yields the record: "used" once the job was made into."""
    old = getattr(_local, "make_into", None)
    rec = dict(id=job.id, type=job.type, root=os.path.abspath(job.root), armed=False, used=False)
    _local.make_into = rec
    try:
        yield rec
    finally:
        _local.make_into = old


def _same_fs(src: str, dst_dir: str) -> bool:
    """src (not followed: a link is the link) and the folder dst_dir on one file system (a move there is a rename)."""
    try:
        return os.lstat(src).st_dev == os.stat(dst_dir).st_dev
    except OSError:
        return True


def _remove_tree(p: str):
    if os.path.islink(p) or os.path.isfile(p):
        os.unlink(p)
    elif os.path.isdir(p):
        shutil.rmtree(p)


def _move_whole(src: str, dst: str) -> bool:
    """src to dst. True: moved (one file system: a rename, all or nothing). False: copied whole, src left as it was, for
    the caller to remove once its catalog write is committed - across file systems shutil.move copies and then removes
    src file by file, and a failure there would leave neither place whole.
    A copy cut short is removed before the error is raised."""
    if _same_fs(src, os.path.dirname(dst)):
        shutil.move(src, dst)
        return True
    try:
        if os.path.isdir(src) and not os.path.islink(src):
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst, follow_symlinks=False)
    except BaseException:
        try:
            _remove_tree(dst)
        except OSError:
            pass
        raise
    return False


def _put_back(copy: str, src: str):
    """A source _move_whole copied, removed wholly or in part since: made whole again from the copy (what is still
    there is kept, what is missing comes back)."""
    if os.path.isdir(copy) and not os.path.islink(copy):
        shutil.copytree(copy, src, symlinks=True, dirs_exist_ok=True)
    elif not os.path.lexists(src):
        shutil.copy2(copy, src, follow_symlinks=False)


def _drop_sources(copies: list, what: str):
    """The sources of copies made by _move_whole, removed once the catalog says where the files are now."""
    for _, src in copies:
        try:
            _remove_tree(src)
        except OSError as e:
            print(f"[project] {what}: {src} was copied to the Trash but not removed ({e!r}); remove it by hand",
                  flush=True)


def _keep_marks(params: dict, cur: dict, named=()) -> dict:
    """params with the operation marks (RESERVATION_KEYS) as the catalog row `cur` has them: a whole-parameter write
    from an older read neither takes away nor puts back a reservation (a Restart's, a Delete's). And continuous
    2D's per-round keys (LIVE_ROUND_KEYS) as `cur` has them where it has one and the write does not name them
    (named: update_params' kw): only the Live session sets them - no setting, edit or input change writes them, an
    edit only carries them over - so a value in the catalog that differs from the write's is the session's, made
    since the write's read. No other SESSION_KEYS: curate is changed by Restart / Change settings / input changes,
    whose writes must stand."""
    for k in RESERVATION_KEYS:
        if k in cur:
            params[k] = cur[k]
        else:
            params.pop(k, None)
    for k in LIVE_ROUND_KEYS:
        if k in cur and k not in named:
            params[k] = cur[k]
    return params


def _unfree(c, job, movie_ids):
    """Micrographs written again (same transaction): not freed any more (micfree.py)."""
    try:
        c.executemany("DELETE FROM freed WHERE job_id=? AND movie_id=?", [(job.id, int(m)) for m in movie_ids])
    except sqlite3.OperationalError:                # (a catalog without the table)
        pass


JOB_TYPES = ("Import", "ImportParticles", "ImportMicrographs", "ImportPicks", "MergePicks", "ExportPicks", "MotionCtf", "Curate", "Pick", "Extract", "Select", "Class2D", "InitialModel", "Refine3D", "HeteroRefine",
             "Polish", "CtfRefine", "RefineChain", "AttributeGains", "Sharpen", "MaskCreate", "MapScore", "Class3D", "Subtract", "LocalRefine", "SymExpand",
             "Modes3D", "ModeMaps", "ManualPick", "VolumeTools", "ModelValidate", "FitModel", "ModelFromSequence", "Structor", "RefineModel", "ModelMap", "Interfaces", "LigandReport", "LigandRestraints", "UnexplainedDensity", "DensityModify", "HelicalSymmetry", "HelicalSearch", "HelicalIndex", "HelicalScan", "AmyloidInitialModel", "MultiBody", "DeepPick", "ReviewPicks", "FilamentPick", "FilamentNet", "TomoImport", "TomoMotionCtf", "TomoAlign", "TomoReconstruct",
             "TemplateMatch", "TomoPick", "TomoExtract", "ImportMap", "TomoReconstructParticle",
             "TomoRefine3D", "TomoCtfRefine", "TomoPolish", "Reconstruct", "ParticleCurve", "Sieve", "ExportParticles", "Starred", "MicrographSubset", "ParticleSets",
             "RebalanceViews", "ClassAverages", "DownloadEMPIAR", "ModelMorph", "BestMicrographs", "StatePathway",
             "Projections", "SimulateParticles", "SymmetryHint", "SubParticles", "TomoClass3D", "Denoise", "PlaceMolecules")
UNAVAILABLE_NOTE = "This job type is not available in this version: the job and its files are kept, but it cannot run again."


def type_available(job_type: str) -> bool:
    """Whether this version makes and runs jobs of this type. A project made by an older version may hold jobs of a
    type this version does not have: they are listed and their pages and files open (UNAVAILABLE_NOTE), nothing
    runs them."""
    from .tomojobs import ensure_types
    ensure_types()
    return job_type in JOB_TYPES


def unavailable_refusal(job) -> str:
    """The refusal for running again (or editing) a job whose type this version does not have."""
    return f"{job.name}: the {job.type} job type is not available in this version"
SESSION_KEYS = ("live_end", "live_paused", "live_stop", "live_round", "live_rules", "live_min", "live_step",
                "live_every_s", "live_session_stop", "live_replaced", "live_yield", "curate", "live_gate",
                "live_gate_at", "live_regate", "live_restart", "live_new_settings", "live_revisions",
                "review_accepted", "review_gate")   # params the Live session hands
                                                 # a running job (Project.update_params keeps them; curate: a picking
                                                 # job's micrograph gate; review_*: set by the user beside the job's
                                                 # own writes - review.py)
PER_MOVIE = dict(MotionCtf="micrographs", Pick="picks", ManualPick="picks", DeepPick="picks", ReviewPicks="picks", MergePicks="picks", TemplateMatch="picks", FilamentPick="picks", FilamentNet="picks", Extract="chunks", Polish="chunks",
                 Subtract="chunks", SubParticles="chunks")
RESERVATION_KEYS = ("clearing",)    # the mark of an operation on the job (Project.reserve):
                                               # every whole-parameter write keeps them as the catalog has them
LIVE_ROUND_KEYS = ("live_cap", "live_regions", "live_invert", "live_yield_mem", "live_yield_for")   # continuous 2D's per-round subset
                                 # cap and gate regions, and why it yielded (beside live_yield): set by the Live session
                                 # on a running job (livesession.py), read by it every round (jobs_class2d.py). Every
                                 # whole-parameter write keeps the catalog's value (_keep_marks). Apart from
                                 # SESSION_KEYS, which cluster.FED_IN feeds to a node: that stays as it was.
OWNED_KEYS = ("threshold", "region_filter", "region_min", "threshold_rev", "threshold_history", "threshold_applied",
              "threshold_t", "max_std", "max_mean", "rules", "threshold_by", "fdr")   # a picking job's threshold and
                               # contamination limits (TemplateMatch: also how it keeps its picks, z or fdr - tmfdr.py)
                               # (pickthreshold.py): written by Project.set_params, kept by update_params unless named
                               # (once threshold_rev is there: jobs before it as before)
JSON_SET_PAIRS = 60     # key-value pairs per json_set call: SQLite before 3.48 allows a function 127 arguments
                        # (SQLITE_MAX_FUNCTION_ARG; a Refine3D job has 116 settings: 233), 3.48 and later 1000
JSON_SET_CALLS = 8      # nested json_set calls per statement (480 pairs): deeper nesting overflows the parser's stack
                        # of older SQLite (3.45: about 29 calls); more keys go in further statements of one transaction


def _json_set_sql(base: str, n: int) -> str:
    """json_set(base, ?, json(?), ...) for n key-value pairs, as nested calls of at most JSON_SET_PAIRS pairs each:
    one expression of one statement (the keys bound in order, the innermost call's first)."""
    expr = base
    for i in range(0, n, JSON_SET_PAIRS):
        expr = f"json_set({expr}, {', '.join(['?, json(?)'] * min(JSON_SET_PAIRS, n - i))})"
    return expr


MEMBRANE_KEYS = ("membrane", "membrane_threshold", "membrane_min_length_a", "membrane_offset_a", "membrane_step_a",
                 "membrane_min_a", "membrane_max_a", "membrane_undecided", "membrane_rev", "membrane_t",
                 "membrane_history", "membrane_applied", "membrane_mics")
                               # a Pick job's membrane values changed from its page (membranepick.py): kept by
                               # update_params unless named, once membrane_rev is there (it writes them all at once)
HEAVY = dict(MotionCtf=(".mrc",), Extract=(".mrcs", ".npy", ".i8z"), Polish=(".mrcs", ".npy", ".i8z"),
             Subtract=(".mrcs", ".npy", ".i8z"), SubParticles=(".mrcs", ".npy", ".i8z"),
             TomoMotionCtf=(".mrc",),
             TomoReconstruct=(".mrc",), TomoExtract=(".mrcs",))   # purgeable files of a job's data folder
                                                                  # (+ tomojobs.HEAVY: TomoCropSubvolumes .npy, ...)
def _heavy_file(path: str, ends: tuple) -> bool:
    """A heavy file of a data folder: its extension in ends; a .npy only as a particle stack (inside Particles/:
    particlestore's compact format) or a subtomogram stack (inside Subvolumes/: subvol_job), never another array a job
    keeps."""
    if not path.endswith(ends):
        return False
    return not path.endswith(".npy") or bool({"Particles", "Subvolumes"} & set(path.replace("\\", "/").split("/")))


REBUILDABLE = ("MotionCtf", "Extract")         # purged files can be made again from the recorded parameters
CLEARING_STALE_S = 3600.0                       # a clear_run reservation (params `clearing`) this old is a crashed one's
RUN_ROWS = "catalog_rows.json"                 # Trash/<name>_runK/: the run's micrographs / picks / chunks rows (clear_run)
PARTICLE_JOBS = ("Extract", "Polish", "CtfRefine", "Subtract", "SubParticles")   # jobs that hold particle images (a
                                                      # "particles" table + stacks; a CtfRefine job's are those of the
                                                      # job it refined; a Subtract job's table also holds poses, and a
                                                      # symmetry-expanded one one row per (uid, copy); SubParticles: one
                                                      # row per (uid, copy), each its own image and defocus)
SET_JOBS = ("Curate", "Starred", "BestMicrographs", "MicrographSubset")   # jobs holding a set of one MotionCtf job's
                                                         # micrographs (params micrographs = that job; curate.accepted
                                                         # asks each): every input that takes a micrograph set lists these
CLASS_JOBS = ("HeteroRefine", "Class3D", "ModeMaps", "StatePathway", "SubtomoRefine")    # 3D jobs with
                                                        # several maps: classNN_map.mrc ..., table "particles" with cls
                                                        # (ModeMaps: clusters / bins along modes; SubtomoRefine: with
                                                        # nref > 1 only - has_classes -, cls in its poses / picks tables)


def is_process_alive(pid: int) -> bool:
    """Check if process `pid` exists and is running."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        h = kernel32.OpenProcess(0x00101000, False, int(pid))
        if not h:                                 # ERROR_INVALID_PARAMETER: no process has this pid. Any other failure
            return kernel32.GetLastError() != 87  # (access denied: another account's or a protected process) - it runs
        try:                                      # WAIT_OBJECT_0: it has ended; a timeout: it runs; WAIT_FAILED: not
            return kernel32.WaitForSingleObject(h, 0) != 0   # known - taken as running (a living dashboard was read as
        finally:                                             # ended, and its hasher stopped)
            kernel32.CloseHandle(h)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def has_classes(job) -> bool:
    """A job whose result is several 3D classes (classNN_map.mrc ..., a summary class_table, a cls column in its
    particle table): the CLASS_JOBS, and an InitialModel with n_models > 1 - except one finished before that layout
    (map_1.mrc ..., no class files), which stays a single-map job (its map.mrc: the largest model). A SubtomoRefine
    has classes with nref > 1 only (multireference alignment); with one reference it is a single-map job."""
    if job.type == "ModeMaps" and (job.params or {}).get("kind") == "kernel":
        return False  # neighborhoods overlap and assign no class
    if job.type == "SubtomoRefine":
        return int((job.params or {}).get("nref") or 1) > 1
    if job.type in CLASS_JOBS or job.type == "TomoClass3D":     # (TomoClass3D: classes of tilt stacks, poses/ table)
        return True
    if job.type != "InitialModel" or int((job.params or {}).get("n_models") or 1) <= 1:
        return False
    return job.status != "finished" or job.find("class01_map.mrc") is not None


def class_table(summary: dict) -> list:
    """A multi-class job's per-class rows (cls 1-based, particles, share, resolution_a, resolution_solvent_mask_a,
    ...): summary["class_table"]; jobs made before it kept the table under "classes". An AmyloidInitialModel's
    "classes" (jobs made before its "class_fits") are the 2D classes it fitted, not maps: no table."""
    t = summary.get("class_table")
    if t is None and isinstance(summary.get("classes"), list) and \
            not any(isinstance(r, dict) and "phase_deg" in r for r in summary["classes"]):
        t = summary["classes"]
    return list(t or [])


def movie_fingerprint(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    if not os.path.exists(path):                     # an imported particle set's micrograph that is not here: its path
        h.update(path.encode())
        return h.hexdigest()
    size = os.path.getsize(path)
    h.update(os.path.basename(path).encode())
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(chunk, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()


_local = threading.local()      # per thread: {catalog path: [connection, pid, (inode, device), in use]} inside
                                # Project.batch() blocks (keep: their depth per catalog)


IDENT_CHECK_S = 1.0     # a kept catalog connection's file identity is looked at again after this long


def _kept_connection(path: str, create: bool = False):
    """(connection, kept): inside a Project.batch() block of this thread, its open connection to the catalog at
    `path` when it is free, still of this process (not inherited through a fork) and of the same file (not a project
    deleted and made again at the path); else a new one - kept for the next call unless one is in use already (a
    nested call: a connection of its own). Outside a batch block: a new connection, closed after (kept False)."""
    conns = getattr(_local, "conns", None)
    if conns is None:
        conns = _local.conns = {}
    if not getattr(_local, "keep", {}).get(path):
        return catalogdb.connect(path, create=create), False
    e = conns.get(path)
    now = time.monotonic()
    if e is not None and not e[3] and e[1] == os.getpid() and e[2] is not None and now - e[4] < IDENT_CHECK_S:
        e[3] = True                                 # (looked at less than a second ago: a stat per catalog call
        return e[0], True                           # was 34 of the Live page's 55 on a 9p drive)
    try:
        st = os.stat(path)
        ident = (st.st_ino, st.st_dev)
    except OSError:
        ident = None
    if e is not None and not e[3] and e[1] == os.getpid() and e[2] == ident and ident is not None:
        e[3], e[4] = True, now
        return e[0], True
    if e is not None and e[3]:                      # nested: one of its own, closed after
        return catalogdb.connect(path, create=create), False
    if e is not None and e[1] == os.getpid():      # (a forked child leaves its parent's alone)
        try:
            e[0].close()
        except Exception:                           # noqa: BLE001 - a gone file's
            pass
    c = catalogdb.connect(path, create=create)                     # (journal mode by file system: WAL on a local disk, the rollback
    if getattr(c, "_guard", None) is not None:      # journal on a network one - catalogdb.prepare); one still in WAL
        return c, False                             # on a network FS is not kept: it would hold the file against
    try:                                            # the switch (catalogdb._leave_wal)
        st = os.stat(path)
        ident = (st.st_ino, st.st_dev)
    except OSError:
        ident = None
    conns[path] = [c, os.getpid(), ident, True, time.monotonic()]
    return c, True


def _open_tx(path: str) -> dict | None:
    """This thread's open Project.transaction() on the catalog at `path` ({c, n, after}), None without one."""
    return getattr(_local, "txs", {}).get(path)


def _begin_immediate(c):
    """The write lock on connection c before what follows reads (BEGIN IMMEDIATE), unless it is in a transaction
    already - Project.transaction()'s, which holds the lock."""
    if not c.in_transaction:
        c.execute("BEGIN IMMEDIATE")


def _summaries_kept() -> dict:
    """{catalog path: {summary.json path: its content}} of this thread's batch() blocks."""
    d = getattr(_local, "summaries", None)
    if d is None:
        d = _local.summaries = {}
    return d


def _release(path: str):
    e = getattr(_local, "conns", {}).get(path)
    if e is not None:
        e[3] = False


def _close_kept(path: str):
    e = getattr(_local, "conns", {}).pop(path, None)
    if e is not None:
        try:
            e[0].close()
        except Exception:                           # noqa: BLE001 - a gone file's
            pass


_ADD_LOCK = threading.RLock()    # Project.add_particles: its table and catalog writes, one thread at a time
STACK_LIST = "stacks.json"      # an imported Extract job's image files (Project.write_particles): its chunks rows
_stack_lists: dict = {}         # point at it, each particle names its file by stack_id


def stack_list(path: str) -> dict:
    """{"stacks": [absolute paths], "sign": 1 | -1} of a job's stacks.json (cached by size and time)."""
    st = os.stat(path)
    key = (st.st_mtime_ns, st.st_size)
    hit = _stack_lists.get(path)
    if hit is None or hit[0] != key:
        with open(path, encoding="utf-8") as f:
            hit = (key, json.load(f))
        _stack_lists[path] = hit
    return hit[1]


def _have_keys(c) -> set:
    """The movies in the catalog as pathmap.key compares them (the movies of a project made on WSL, imported again on
    Windows, are the same movies; on Windows e:\\Data\\m.tif is E:\\data\\m.tif)."""
    return {pathmap.key(r[0]) for r in c.execute("SELECT path FROM movies")}


def path_fingerprint(path: str) -> str:
    """A fingerprint from the path alone (Project.import_movies(fingerprint="path"): an imported set's micrographs)."""
    return hashlib.sha256(os.path.abspath(path).encode()).hexdigest()


def parse_key(key: str) -> tuple[str, float, float]:
    """(movie stem, x A, y A) of a particle key."""
    stem, x, y = key.rsplit(":", 2)
    return stem, float(x), float(y)


def particle_uids(fingerprint: str | np.ndarray, xy_a: np.ndarray) -> np.ndarray:
    """Stable int64 IDs for (x, y) coordinates in Å, with one fingerprint or one per row."""
    from itertools import repeat

    if isinstance(fingerprint, np.ndarray) and fingerprint.shape != (len(xy_a),):
        raise ValueError("expected one movie fingerprint per particle")
    fingerprints = iter(fingerprint) if isinstance(fingerprint, np.ndarray) else repeat(fingerprint)
    out = np.empty(len(xy_a), dtype=np.int64)
    # Keep the original float64 rounding and hash text. Convert coordinates to
    # Python floats in bounded blocks to avoid formatting NumPy scalars per row.
    for start in range(0, len(out), 1024):
        xy = np.round(np.asarray(xy_a[start:start + 1024], dtype=np.float64), 1)
        for i, ((x, y), fp) in enumerate(zip(xy.tolist(), fingerprints), start):
            d = hashlib.sha256(f"{fp}:{x:.1f}:{y:.1f}".encode()).digest()
            out[i] = int.from_bytes(d[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF
    return out


def stored_picks(columns: dict, keep: np.ndarray) -> dict:
    """One micrograph's candidates (xy_a (n, 2) and per-candidate columns) as a picks table holds them: xy_a and the
    columns float32, keep bool. A pick's uid comes from its stored position (particle_uids rounds to 0.1 A): an
    Extract cutting picks still in memory (in the Pick's own run) takes them in this form, or a position on a
    rounding edge (81 px x 1.35 A: float64 109.35000000000001 -> 109.4, float32 109.34999847 -> 109.3) gives its
    particle another uid than every reader of the table gives the pick. auto_th (each candidate's automatic z
    threshold) float64: the value its keep was made with (pickthreshold.threshold_for; a table made before keeps
    float32: ShardedTable.append)."""
    out = {k: np.asarray(v).astype(np.float64 if k == "auto_th" else np.float32) for k, v in columns.items()
           if k not in ("xy_a", "keep")}
    out["xy_a"] = np.asarray(columns["xy_a"], np.float32).reshape(-1, 2)
    out["keep"] = np.asarray(keep, bool)
    return out


def stack_write(path) -> int:
    """The write number of a particle stack's file name (<stem>.w<k>.<ext>: k; <stem>.<ext>: 1; anything else: 0)."""
    if not isinstance(path, str):
        return 0
    m = re.search(r"\.w(\d+)\.(mrcs|npy|i8z)$", path)
    if m:
        return int(m.group(1))
    return 1 if path.endswith((".mrcs", ".npy", ".i8z")) else 0


def movie_stem(path: str) -> str:
    """A movie's file name without its extension (and compression suffix): grid1.0001.tif -> grid1.0001. (Stems were
    once cut at the first dot; movies imported then keep the stems stored in the catalog.)"""
    name = os.path.basename(path)
    for z in (".bz2", ".gz", ".xz", ".zst", ".lz4"):
        if name.lower().endswith(z):
            name = name[:-len(z)]
    stem, ext = os.path.splitext(name)
    return stem if stem and ext[1:].isalpha() and len(ext) <= 6 else name


def _atomic(path: str, write):
    """write(tmp_path), then rename onto path: readers see the old file or the complete new one. The temporary name
    is this process's and thread's (threads of the dashboard write the same files: summaries, JOBS.md)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    base, ext = os.path.splitext(path)
    tmp = f"{base}.tmp{os.getpid()}_{threading.get_ident()}{ext}"
    try:
        write(tmp)                  # (a write that fails - a full disk - leaves no part of a file under the temp name)
        pathmap.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def put_text(path: str, text: str):
    """A result file a page or a later job may read while the job runs (again): the old file or the whole new one,
    never a part (temp + replace in its folder)."""
    _atomic(os.path.abspath(path), lambda t: _write_text(t, text))


def put_json(path: str, obj, **kw):
    """obj as JSON, as put_text (kw: json.dump's; written straight to the temporary file, not held as one string);
    an object that cannot be written leaves the old file."""
    def write(t):
        with open(t, "w", encoding="utf-8") as f:
            json.dump(obj, f, **kw)
    _atomic(os.path.abspath(path), write)


def _save_table(path: str, df: pd.DataFrame):
    """A DataFrame as an .npz of columns (text columns as unicode arrays), written atomically."""
    cols = {k: df[k].to_numpy() if pd.api.types.is_numeric_dtype(df[k]) else df[k].astype(str).to_numpy(dtype=str)
            for k in df.columns}
    _atomic(path, lambda t: np.savez(t, **cols))


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", str(s)).strip("_")[:60]


def stored_path(root: str, path) -> str:
    """Project.stored for a project root (a job's: Job.root). A relative path is taken as already relative to the
    project; a path that is not a string, or "", is returned as it is. Inside the project is judged on the path as
    this system opens it (pathmap.native: a WSL record of a project opened on Windows, or the reverse)."""
    if not isinstance(path, str) or not path:
        return path
    n = pathmap.native(path)
    if not os.path.isabs(n):
        return path
    try:
        r = os.path.relpath(n, pathmap.native(root))
    except ValueError:                           # (another drive on Windows: outside)
        r = os.pardir
    if r != os.pardir and not r.startswith(os.pardir + os.sep):
        return r.replace("\\", "/")              # (the project root itself: ".")
    return lanepaths.stored(path)


def _du(path: str) -> int:
    n = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            fp = os.path.join(dp, f)
            if not os.path.islink(fp):
                n += os.path.getsize(fp)
    return n


def _pyproject_version(folder: str) -> str:
    """The version in the pyproject.toml of a source tree (the folder holding the package), "" without one: the
    package run from a copy on PYTHONPATH (a cluster lane's code copy) has no installed metadata, and run logs and
    the report then read "Celeris ?"."""
    try:
        with open(os.path.join(folder, "pyproject.toml"), encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return ""
    sec = re.search(r"(?ms)^\[project\]\s*$(.*?)(?=^\[|\Z)", text)
    m = re.search(r'(?m)^version\s*=\s*["\']([^"\']+)["\']', sec.group(1)) if sec else None
    name = re.search(r'(?m)^name\s*=\s*["\']([^"\']+)["\']', sec.group(1)) if sec else None
    return m.group(1) if m and name and name.group(1).lower() == "celeris" else ""


@functools.lru_cache(maxsize=1)
def code_version() -> dict:
    """The code this process runs: package version, the checkout's commit and branch read from its .git files (no git
    command: selfupdate._git_dirs - the checkout may be another user's), its folder, Python. For run logs and
    troubleshooting; empty fields when not known (a wheel install has no commit). A source tree's pyproject.toml beside
    the package wins over the installed metadata: an editable install's metadata keeps the version of its last pip run,
    and a git install that updated itself (a fast-forward without a pip run) would name the old version."""
    out = dict(version="", commit="", branch="", path=os.path.dirname(os.path.abspath(__file__)),
               python=sys.version.split()[0])
    out["version"] = _pyproject_version(os.path.dirname(out["path"]))
    if not out["version"]:                              # (a wheel: no pyproject.toml beside the package)
        try:
            from importlib.metadata import version
            out["version"] = version("celeris")
        except Exception:                               # noqa: BLE001 - neither (a bare copy of the package)
            pass
    try:
        from . import selfupdate
        dirs = selfupdate._git_dirs(os.path.dirname(out["path"]))
        if dirs:
            b, c = selfupdate._head(*dirs)
            out["branch"], out["commit"] = b or "", c or ""
    except Exception:                                   # noqa: BLE001 - never stop a job over this
        pass
    return out


def version_line() -> str:
    """'Celeris 0.9.0, commit <hash> (main), /path/celeris, Python 3.12.3, torch 2.9.0+cu128' for the run log."""
    v = code_version()
    parts = [f"Celeris {v['version'] or '?'}"]
    if v["commit"]:
        parts.append(f"commit {v['commit'][:10]}" + (f" ({v['branch']})" if v["branch"] else " (detached)"))
    parts += [v["path"], f"Python {v['python']}"]
    t = sys.modules.get("torch")
    if t is not None:
        parts.append(f"torch {getattr(t, '__version__', '?')}")
    return ", ".join(parts)


def _smi_gb(mib: str) -> str:
    """nvidia-smi's memory.total (MiB) as "24 GB"; "[N/A]" where the GPU shares system memory (GB10)."""
    try:
        return f"{round(float(mib) / 1024)} GB"
    except ValueError:
        return "memory not reported by nvidia-smi"


def gpu_line() -> str:
    """'GPUs: 2 NVIDIA RTX 4500 Ada Generation (24 GB)' - the GPUs this process sees (CUDA_VISIBLE_DEVICES, by the
    machine's nvidia-smi numbers), for the run log: on a cluster node or another machine the log says what the job ran
    on. nvidia-smi only (no CUDA context in a CPU job); without it (Intel, AMD) torch's names when torch is loaded."""
    if os.environ.get("CELERIS_DEVICE", "").lower() == "cpu":
        return "GPUs: none (CPU)"
    from . import envs
    if envs.name_here():                        # a worker environment's process: its devices by the rows it was given
        mine = {x.strip() for x in (os.environ.get("CELERIS_GPU_MAP") or "").split(",") if x.strip()}
        rows = [r for r in envs.rows() if str(r["index"]) in mine]
        if rows:
            return ("GPUs: " + "; ".join(f"{r['index']} {r['name']} ({round(r.get('total_gb') or 0)} GB)" for r in rows)
                    + f" (environment {envs.name_here()})")
        return f"GPUs: environment {envs.name_here()}"
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and not cvd.strip():
        return "GPUs: none visible (CUDA_VISIBLE_DEVICES empty)"
    want = None if cvd is None else [x.strip() for x in cvd.split(",") if x.strip()]
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        rows = [[x.strip() for x in ln.split(",")] for ln in out.splitlines() if ln.count(",") >= 3]
    except (OSError, subprocess.SubprocessError):
        rows = []
    if rows and "torch" in sys.modules:         # (an XPU / ROCm build beside an NVIDIA card: not the card it runs on)
        from . import gpu
        if not gpu.nvidia_ours():
            rows = []
    if rows:
        pick = rows if want is None else [r for w in want for r in rows if w == r[0] or (len(w) > 6 and r[1].startswith(w))]
        if pick:
            return "GPUs: " + "; ".join(f"{r[0]} {r[2]} ({_smi_gb(r[3])})" for r in pick)
        return f"GPUs: CUDA_VISIBLE_DEVICES={cvd} (not matched in nvidia-smi: MIG slices or another numbering)"
    try:                                        # AMD: the amdgpu driver's files (no process, no GPU context)
        from . import amdgpu, gpulock
        amd = amdgpu.table()
        if amd:
            vis = gpulock.visible_indices(amd)
            pick = [r for r in amd if vis is None or r["index"] in vis]
            if pick:
                return "GPUs: " + "; ".join(f"{r['index']} {r['name']} ({round(r['total_gb'] or 0)} GB)" for r in pick)
    except Exception:                           # noqa: BLE001 - a log line, never a failed job
        pass
    if "torch" in sys.modules:
        try:
            from . import gpu
            if gpu.available():
                return "GPUs: " + "; ".join(f"{i} {gpu.name(i)}" for i in range(gpu.count()))
        except Exception:                       # noqa: BLE001 - a log line, never a failed job
            pass
    return "GPUs: " + (f"CUDA_VISIBLE_DEVICES={cvd}" if cvd else "not known (no nvidia-smi)")


def _version() -> str:
    v = code_version()
    return f"{v['version'] or '?'} {v['commit'][:7]}".strip()


PID_REUSE_S = 300.0     # a job's process started this long after the job's run_started is not its process (the job's
                        # is started at once: scheduler.start). The fallback of is_running only (_job_process): a step
                        # of the wall clock moves /proc's btime, so this rule read live jobs as dead


def _status_details(job, old: str, new: str, summary) -> dict:
    """What an audit entry of a status change holds: from / to, the error of a failed or stopped job, where it runs."""
    d = {"from": old, "to": new}
    s = summary or {}
    if new in ("failed", "cancelled") and s.get("error"):
        d["error"] = str(s["error"])[:1000]
    if new == "running":
        p = job.params or {}
        d.update({k: p.get(k) for k in ("run_host", "run_pid", "run_gpus", "run_device", "run_env", "lane") if p.get(k) not in (None, "")})
    if new == "waiting" and s.get("waiting"):
        d["waiting"] = str(s["waiting"])[:300]
    return d


def proc_record(pid: int) -> dict | None:
    """{pid, start} naming one process for good (params run_proc, kept with run_pid): its start as catalogdb._proc_start
    gives it - clock ticks since boot on Linux, the creation time on Windows - a number no step of the wall clock
    changes, compared only with itself (is_running). None where the start cannot be read (macOS, a pid gone)."""
    st = catalogdb._proc_start(int(pid))
    return None if st is None else dict(pid=int(pid), start=st)


def _runs_scheduler_of(root: str, pid: int) -> bool:
    """Linux, Windows: process pid runs `python -m celeris.scheduler <root> ...` - a job process start() made for this
    project (scheduler._job_process_alive's test). False where the system cannot tell."""
    if os.name == "nt":
        from .scheduler import _runs_job_of, _windows_argv, _windows_command_line
        cmd = _windows_command_line(int(pid))
        return cmd is not None and _runs_job_of(_windows_argv(cmd), root)
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            argv = f.read().split(b"\0")
    except OSError:
        return False
    return b"celeris.scheduler" in argv and os.path.abspath(root).encode() in argv


def _job_process(root: str, params: dict, pid: int) -> bool:
    """Whether the live process pid is still the job's own (not a later program given the same number). With the
    job's run_proc for this pid: its start now equals the recorded one - immune to steps of
    the wall clock (NTP / chrony makestep, a VM or WSL2 resumed: Linux moves /proc/stat's btime with every step, so a
    start time in wall-clock units moves too) and to pid reuse. Without one (older jobs, a
    run_pid written directly): a process start() made for this project is the job's; else the wall-clock rule - its
    start no later than PID_REUSE_S after the job's run_started (a forward step can still read such a job as dead).
    Limits: a job started by code before run_proc (still running across the update) keeps the fallback until it ends;
    macOS / BSD have no /proc and catalogdb._proc_start reads None there, so proc_record writes nothing and every job
    is judged by the wall-clock rule, clock steps included."""
    rec = params.get("run_proc")
    if isinstance(rec, dict) and rec.get("start") is not None and str(rec.get("pid")) == str(pid):
        now = catalogdb._proc_start(int(pid))
        if now is not None:
            return now == rec["start"]
    if _runs_scheduler_of(root, pid):
        return True
    born, ran = _process_started(int(pid)), params.get("run_started")
    return not (born is not None and ran and born > float(ran) + PID_REUSE_S)


def _process_started(pid: int) -> float | None:
    """When a process started (from /proc on Linux, GetProcessTimes on Windows, ps on macOS/BSD: time.time() units), None when it cannot tell."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            ticks = float(f.read().rsplit(")", 1)[1].split()[19])      # field 22, counted after "pid (name)"
        with open("/proc/stat", encoding="utf-8") as f:
            boot = next(float(x.split()[1]) for x in f if x.startswith("btime"))
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration, AttributeError):
        pass
    if os.name == "nt":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if h:
                class FILETIME(ctypes.Structure):
                    _fields_ = [('dwLowDateTime', ctypes.c_ulong), ('dwHighDateTime', ctypes.c_ulong)]
                create, exit_, kernel, user = FILETIME(), FILETIME(), FILETIME(), FILETIME()
                ok = ctypes.windll.kernel32.GetProcessTimes(h, ctypes.byref(create), ctypes.byref(exit_),
                                                            ctypes.byref(kernel), ctypes.byref(user))
                ctypes.windll.kernel32.CloseHandle(h)
                if ok:
                    return ((create.dwHighDateTime << 32) + create.dwLowDateTime) / 1e7 - 11644473600
        except Exception:
            pass
    if sys.platform == "darwin" or "bsd" in sys.platform:
        try:
            out = subprocess.check_output(["ps", "-p", str(pid), "-o", "etime="], text=True).strip()
            if out:
                parts = out.replace("-", ":").split(":")
                secs = 0.0
                if len(parts) == 2:
                    secs = float(parts[0]) * 60 + float(parts[1])
                elif len(parts) == 3:
                    secs = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
                elif len(parts) == 4:
                    secs = float(parts[0]) * 86400 + float(parts[1]) * 3600 + float(parts[2]) * 60 + float(parts[3])
                return time.time() - secs
        except Exception:
            pass
    return None


@dataclass
class Job:
    id: int
    type: str
    name: str                   # folder name: NNN_type_label
    label: str                  # descriptive part (renamable)
    params: dict
    inputs: list                # job numbers this job was made from
    status: str
    root: str

    @property
    def dir(self) -> str:       # relative to the project
        return f"jobs/{self.name}"

    @property
    def path(self) -> str:
        return os.path.join(self.root, self.dir)

    @property
    def data_path(self) -> str:
        return os.path.join(self.root, "data", f"{self.id:03d}")

    def file(self, *parts) -> str:
        """A file in the job folder (small results)."""
        p = os.path.join(self.path, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def per_movie(self, kind: str, movie: dict, ext: str) -> str:
        """data/NNN/<kind>/<movie subdir>/<stem><ext> (per-micrograph data)."""
        p = os.path.join(self.data_path, kind, movie["subdir"] or "", movie["stem"] + ext)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def figure(self, movie: dict) -> str:
        return self.file("figures", "movies", self.prefix + (movie["subdir"] or "").replace(os.sep, "_")
                         + "_" * bool(movie["subdir"]) + movie["stem"] + ".png")

    # result files: <job>/maps/j012_map.mrc, <job>/figures/j012_fsc.png (+ .light.png), <job>/data/j012_fsc.star,
    # per-micrograph figures in <job>/figures/movies/, <job>/j012_run.log - the job number in every name, so a file copied elsewhere (or listed by RELION next to
    # another job's) is never ambiguous. job.json / summary.json (the job's record) and the particle tables stay as is.
    @property
    def prefix(self) -> str:
        return f"j{self.id:03d}_"

    def out(self, name: str) -> str:
        """Where a result file named `name` goes (folder by kind, job number in front); the folder is created."""
        sub = _subdir(name)
        p = os.path.join(self.path, sub, self.prefix + name) if sub else os.path.join(self.path, self.prefix + name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def find(self, name: str) -> str:
        """A result file by its plain name: the current layout, else the flat layout of older jobs (or None)."""
        p = os.path.join(self.path, _subdir(name) or "", self.prefix + name)
        if os.path.exists(p):
            return p
        old = os.path.join(self.path, name)
        return old if os.path.exists(old) else None

    def organize(self):
        """Move result files a function wrote flat into the job folder into the layout of out()."""
        for f in sorted(os.listdir(self.path)):
            src = os.path.join(self.path, f)
            if os.path.isfile(src) and f not in ("job.json", "summary.json") and not f.startswith(self.prefix) \
                    and os.path.splitext(f)[1].lower() in _SUBDIR:
                pathmap.replace(src, self.out(f))

    @property
    def log_path(self) -> str:
        return os.path.join(self.path, self.prefix + "run.log")

    def __str__(self):
        return self.name


_SUBDIR = {".mrc": "maps", ".mrcs": "maps", ".bild": "maps", ".cif": "models", ".pdb": "models", ".png": "figures", ".gif": "figures", ".mp4": "figures", ".json": "data",
           ".star": "data", ".xml": "data", ".csv": "data", ".cs": "data", ".csg": "data", ".npz": "data", ".txt": "data",
           ".log": ""}


def _subdir(name: str) -> str:
    """The folder of a result file: by extension; a figure's data (x.plot.json, figjson.py) stays next to x.png."""
    if name.lower().endswith(".plot.json"):
        return "figures"
    return _SUBDIR.get(os.path.splitext(name)[1].lower(), "data")


def log_stamp(t: float | None = None) -> str:
    """A run log line's time: local time ("YYYY-MM-DD hh:mm:ss"). No UTC offset: "-0700" on every line read like file
    permissions; a log across the end of daylight saving time repeats one hour."""
    import datetime
    return datetime.datetime.fromtimestamp(time.time() if t is None else t).strftime("%Y-%m-%d %H:%M:%S")


_index_kept: dict = {}           # summary.json -> (its stat, its content): JOBS.md written at every new job read every
                                 # summary (304 files, 1.8 s of the Extract form's "making the job" on a cluster's
                                 # network file system); a stat each now


def _index_summary(p: str) -> dict:
    try:
        st = os.stat(p)
    except OSError:
        return {}
    k = (st.st_ino, st.st_mtime_ns, st.st_size)
    hit = _index_kept.get(p)
    if hit is not None and hit[0] == k:
        return hit[1]
    d = Project._summary_file(p)
    if len(_index_kept) > 20000:
        _index_kept.clear()
    _index_kept[p] = (k, d)
    return d


_ACTIVE_LOGS: list = []          # the run logs open in this process (run_log), innermost last: note_active


def note_active(text: str) -> bool:
    """Writes text to the innermost run log open in this process (a line from code that has no log= of its own: a GPU
    kernel's fallback, gpu.kernel_fallback); False when no job is running here."""
    if not _ACTIVE_LOGS:
        return False
    try:
        _ACTIVE_LOGS[-1]._write(text)
        return True
    except (OSError, ValueError):                # (a closed file)
        return False


_log_gpu_cache = None


def _log_gpu_line() -> str:
    """Reuse static hardware details across short inline jobs. Scheduling still probes live devices."""
    global _log_gpu_cache
    key = (os.getpid(), os.getenv("CELERIS_DEVICE"), os.getenv("CUDA_VISIBLE_DEVICES"), os.getenv("PATH"))
    now = time.monotonic()
    cached = _log_gpu_cache
    if cached and cached[0] == key and now < cached[1]:
        return cached[2]
    line = gpu_line()
    if key[2] is not None and line.removeprefix("GPUs: ").split(" ", 1)[0].isdigit():
        _log_gpu_cache = (key, now + 300, line)
    return line


class run_log:
    """with run_log(jobs, log) as lg: lg(...) writes each line, time-stamped, to every job's run log (j012_run.log,
    read live by the dashboard) and passes it on to log; the start, the end and an error with its traceback too."""

    def __init__(self, jobs, log=print, what: str = ""):
        self.jobs, self.log, self.what = list(jobs), log, what

    def __enter__(self):
        self.fh, self.timing, self.progress, self._beat = [], False, False, False
        try:                                        # (a full disk at the first write: __exit__ never runs, and the
            return self._enter()                    # clock, heartbeat and handles stayed set for a process that
        except BaseException:                       # runs more jobs - no timing or run strip for any later one)
            self._undo()
            raise

    def _enter(self):
        for j in self.jobs:
            os.makedirs(j.path, exist_ok=True)
            self.fh.append(open(j.log_path, "a", buffering=1, encoding="utf-8"))
        # the job's start: when the scheduler started its process (run_started, so imports count), else now
        st = [j.params.get("run_started") for j in self.jobs if j.params.get("run_pid") == os.getpid()]
        self.t0 = min([float(t) for t in st if t] + [time.time()])
        self.timing = clock.start(self.t0, [j.id for j in self.jobs])
        from . import progress                      # the job page's run strip: progress.json in the job's folder
        self.progress = self.timing and len(self.jobs) == 1 and not progress.active()
        if self.progress:
            progress.begin(os.path.join(self.jobs[0].path, "progress.json"))
        from . import runstate                      # the heartbeat another machine judges the run by (runstate.py)
        runstate.beat_start(self.jobs)
        self._beat = True
        self._write(f"started{': ' + self.what if self.what else ''} (pid {os.getpid()} on {socket.gethostname()})")
        self._write(version_line())                 # the code that ran it (troubleshooting)
        if os.environ.get("CELERIS_CODE_MISMATCH"):  # (cluster.run_node: not the dashboard's code)
            self._write("WARNING: " + os.environ["CELERIS_CODE_MISMATCH"])
        try:
            self._write(_log_gpu_line() + (f" (cluster lane {self.jobs[0].params['lane'].get('name')})"
                                      if self.jobs and isinstance(self.jobs[0].params.get("lane"), dict)
                                      and self.jobs[0].params.get("run_device") == "cluster" else ""))
        except Exception:                           # noqa: BLE001 - a log line, never a failed job
            pass
        if os.environ.get("CELERIS_TF32_OVERRIDE_REMOVED") == "1":     # (celeris/__init__: NVIDIA's containers)
            self._write("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE was set in the environment and was removed: float32 matrix "
                        "products run in float32 except where Celeris uses TF32 itself (CELERIS_KEEP_TF32_OVERRIDE=1 "
                        "keeps the override)")
        _ACTIVE_LOGS.append(self)
        return self

    def _write(self, text: str):
        stamp = log_stamp() + " "
        for f in self.fh:
            f.write(stamp + text + "\n")

    def __call__(self, *m):
        self._write(" ".join(str(x) for x in m))
        self.log(*m)

    def __exit__(self, et, e, tb):
        import traceback
        if self in _ACTIVE_LOGS:
            _ACTIVE_LOGS.remove(self)
        try:
            if et is None:
                self._write(f"finished in {time.time() - self.t0:.1f} s")
            else:
                self._write(f"FAILED after {time.time() - self.t0:.1f} s: {e!r}\n"
                            + "".join(traceback.format_exception(et, e, tb)))
        finally:                                    # (the last line not written - a full disk - is no reason to keep them)
            self._undo()
        return False

    def _undo(self):
        """Close the logs and give back the heartbeat, the job clock and the run strip: whatever __enter__ had set."""
        if self in _ACTIVE_LOGS:
            _ACTIVE_LOGS.remove(self)
        for f in self.fh:
            try:
                f.close()
            except OSError:
                pass
        if self._beat:
            from . import runstate
            runstate.beat_end(self.jobs)
        if self.timing:
            clock.stop()
        if self.progress:
            from . import progress
            progress.end()
        self._beat = self.timing = self.progress = False


def _write_text(path: str, text: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def logged(run):
    """A job's run function (project, job, ..., log=) also writes its log to the job's run log (see run_log), reads
    particle stacks through scratch with the job's `scratch` setting (scratch.job_scope), and computes corrected FSCs
    with the FSC bridge rule the job was made with (maputil.job_bridge_rule: a job made before the rule was recorded
    keeps rule 1)."""
    import functools

    @functools.wraps(run)
    def wrap(project, job, *a, log=print, **k):
        from . import scratch
        from .maputil import (bridge_rule_scope, fallback_scope, job_bridge_rule, job_fsc_leakage,
                              job_fsc_relion)
        job = project.job(job)
        with run_log([job], log, run.__name__) as lg, \
                scratch.job_scope(project, str(job.params.get("scratch") or "auto"), lg), \
                bridge_rule_scope(job_bridge_rule(job.params), leak=job_fsc_leakage(job.params),
                                  relion=job_fsc_relion(job.params)), \
                fallback_scope(lg, job.id) as fb:
            via = upstream_poses_text(project, job)      # (poses found upstream of the particles: never unsaid)
            if via:
                lg(f"[poses] starting from the 3D poses of {via}, matched to the particles one by one")
            try:
                out = run(project, job, *a, log=lg, **k)
            except BaseException:
                if fb.computed:                  # (a failed job keeps the record: the queue marks it failed on top)
                    note_fsc_fallbacks(project, job, fb, lg)
                raise
            if fb.computed:
                note_fsc_fallbacks(project, job, fb, lg)
            if via:
                note_upstream_poses(project, job, out, via)
            try:                                 # the frame its map and poses are in (mapframe: compared by id when
                from . import mapframe           # poses are to start a job on a map)
                mapframe.record(project, project.job(job.id))
            except Exception:                    # noqa: BLE001 - derived from the settings when there is no record
                pass
            return out
    return wrap


def upstream_poses_text(project, job) -> str:
    """ "TemplateMatch 088 via Class2D 092, Extract 090" when the poses a job runs with were found upstream of its
    particles (jobinputs.poses_lineage: a selection of 2D classes of matched or refined particles), else ""."""
    p = job.params or {}
    try:
        if p.get("particles") in (None, "", 0) or p.get("poses") in (None, "", 0):
            return ""
        from .jobinputs_core import poses_candidates
        pj = project.job(int(str(p["particles"]).split(":")[0]))
        want = int(str(p["poses"]).split(":")[0])    # (any poses job upstream, not only the default: the Live
        q, path = next(((q_, p_) for q_, p_ in poses_candidates(project, pj)[0] if q_.id == want), (None, []))
        if q is None or not path:                    # template stage names the picker's; coverage may have changed)
            return ""
        return f"{q.type} {q.id:03d} via " + ", ".join(f"{j.type} {j.id:03d}" for j in path)
    except Exception:                           # noqa: BLE001 - a note, never a job's failure
        return ""


def note_upstream_poses(project, job, out, via: str) -> None:
    """The summary's `poses_upstream` (the job page: "3D poses found upstream"): in the summary the run returns and
    in the one it has written."""
    if isinstance(out, dict):
        out.setdefault("poses_upstream", via)
    try:
        job = project.job(job.id)
        summ = project.summary_of(job)
        if summ and summ.get("poses_upstream") != via:
            project.write_summary(job, dict(summ, poses_upstream=via), audited=False)
    except Exception:                           # noqa: BLE001 - the run log has the line
        pass


def on_job_gpu(run):
    """A job's run function (under @logged) whose work goes to the one GPU gpu.one_device(its gpus setting) picks runs
    with that GPU as the thread's current device. Run inline (api inline=True, MCP, tests, scripts) with gpus = a card
    other than the current one, kernels that launch on the current device instead of their tensors' (Triton kernels,
    PyTorch 2.11 / 2.12's in-place conj_physical_) read another card's memory: SubtomoRefine with gpus "1" and two cards
    visible failed with "an illegal memory access" (scripts/sta3d_multigpu_check.py). A queued job sees only its own
    GPUs, so this changes nothing there. The guard also puts the work on that GPU's current stream, the one torch's
    own ops on its tensors use. The gpus value is read from the stored parameters, as the run function's settings_of
    reads it (a list from the api joined as "0,2"); one gpu.named refuses runs without the guard, and the run
    function reports it."""
    import functools

    @functools.wraps(run)
    def wrap(project, job, *a, **k):
        from . import gpu
        spec = dict(job.params).get("gpus") or "auto"
        if isinstance(spec, (list, tuple)):
            spec = ",".join(str(x) for x in spec)
        try:
            dev = gpu.one_device(spec)
        except ValueError:
            dev = "cpu"
        if gpu.is_gpu(dev):
            i = _device_index(dev)
            if i is not None and i >= gpu.count():
                raise ValueError(f"gpus {spec!r}: GPU {i} is not one of the {gpu.count()} this process sees "
                                 f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})")
        with gpu.use(dev):
            return run(project, job, *a, **k)
    return wrap


def _device_index(dev) -> int | None:
    s = str(dev)
    return int(s.rsplit(":", 1)[1]) if ":" in s and s.rsplit(":", 1)[1].isdigit() else None


FSC_FALLBACK_PREFIX = ("corrected masked FSC curves in this job came back as the unmasked FSC because the mask was too "
                       "tight for the mask correction")
FSC_FALLBACK_WARNING = FSC_FALLBACK_PREFIX + ": a resolution, band or weight taken from them is unmasked"
# every wording a summary may hold, which fsc_fallback_fields replaces by the current one: "N distinct corrected
# masked FSC curve(s) in this job (M computed) came back as ... (FSC bridge rule 2): any ..." (the oldest jobs),
# "corrected masked FSC curves in this job came back as ... (FSC bridge rule 2): ..." (later ones), and the current one
FSC_FALLBACK_STORED = re.compile(r"(\d+ distinct )?corrected masked FSC curve(s|\(s\)) in this job( \(\d+ computed\))? "
                                 r"came back as the unmasked FSC because the mask was too tight for the mask correction")


def fsc_fallback_fields(summary: dict, fb) -> dict:
    """summary with a fallback_scope's record: fsc_fallbacks {computed, cases} and, when the job's reported curve
    does not say so already (fsc_dip / fsc_dip_spherical with source "unmasked" - a refinement's own warning and its
    FSC card label), one warning naming the latest case."""
    from .maputil import fallback_text
    out = dict(summary)
    cases = fb.events
    out["fsc_fallbacks"] = dict(computed=fb.computed, cases=cases)
    labelled = any(isinstance(out.get(k), dict) and out[k].get("source") == "unmasked"
                   for k in ("fsc_dip", "fsc_dip_spherical"))
    ws = [w for w in (out.get("warnings") or []) if not FSC_FALLBACK_STORED.match(str(w))]
    if not labelled and cases:
        ws.append(f"{FSC_FALLBACK_WARNING} ({fb.computed} computed) - latest: {fallback_text(cases[-1])}")
    if ws or "warnings" in out:
        out["warnings"] = ws
    return out


def note_fsc_fallbacks(project, job, fb, log=print) -> None:
    """After a job's run (finished or failed): its summary with the fallback record (fsc_fallback_fields), unless
    set_status already merged the same one. Written without an audit entry: it is the job's own result, written in
    its own run (the summary's checksum row follows)."""
    try:
        job = project.job(job.id)
        summ = project.summary_of(job)
    except Exception:                           # noqa: BLE001 - the run log has the lines
        return
    new = fsc_fallback_fields(summ, fb)
    if new != summ:
        project.write_summary(job, new, audited=False)
    log(f"[fsc] {fb.computed} corrected masked FSC(s) in this job fell back to the unmasked FSC "
        f"({len(fb.events)} case(s)): summary fsc_fallbacks")


def fits_float16(data: np.ndarray) -> bool:
    """float16 holds the data: every value below its maximum (65504), the mean small enough that its steps
    (~mean / 1024) stay below a fifth of the standard deviation, and the values not so small that they fall in its
    subnormal range (too_small). Raw-count micrographs do not (CryoPPP EMPIAR-10017, Falcon: mean 70,867, std 2,742 -
    written as float16 they were 98 % inf)."""
    x = np.asarray(data)
    if not np.issubdtype(x.dtype, np.floating) or x.dtype == np.float16 or not x.size:   # (no particles on a micrograph)
        return True
    v = x[::max(1, x.size // 1_000_000)] if x.ndim == 1 else x.reshape(-1)[::max(1, x.size // 1_000_000)]
    m, sd = float(np.mean(v, dtype=np.float64)), float(np.std(v, dtype=np.float64))
    top = float(np.abs(x).max())
    return bool(np.isfinite(x).all() and top < 6.0e4 and abs(m) < 200 * max(sd, 1e-30) and not too_small(sd, top))


FLOAT16_MIN_SD = 1e-5       # below float16's smallest normal value (6.1e-5) its steps are 6e-8 whatever the value


def too_small(sd: float, top: float) -> bool:
    """Values float16 holds only in its subnormal range, where the step is 6e-8 for every value: with a standard
    deviation of 1e-5 the rounding error is 0.2 % of it, 1e-6: 1.7 %, 1e-7: 17 %, below 3e-8 every value is 0 (at
    1e-4 and above: 0.02 %, float16's own). All zeros fit."""
    return sd < FLOAT16_MIN_SD and top > 0


NO_ATTEMPT = "\x00none"          # _attempt: the row must carry no cluster_attempt (a job never submitted to a lane)


class Superseded(ValueError):
    """A conditional write (set_status / set_params with _when, _attempt) found the job in another state, or in
    another cluster submission, than the caller read: nothing was written - the caller reads again."""


# The runs this process carries out (scheduler.run_job): (project root, job id) -> (run_pid, run_started) as the row
# recorded them when the run began. A run's own end (finished / failed, written without _when) is written only while the
# row still names that run: a run stopped here or marked stopped on another host can go on to its end after the job
# was queued again and started anew - its "finished" (and its parameters and summary) then went over the new run's row.
OWN_RUNS: dict = {}


def own_run_key(root: str, job_id: int) -> tuple:
    return os.path.normcase(os.path.abspath(root)), int(job_id)


def _run_moved(project, job, status: str) -> str | None:
    """Why this process's run of job may no longer write its end (status), or None: the row has been queued again or
    carries another run's (run_pid, run_started) than the one this process began (OWN_RUNS)."""
    own = OWN_RUNS.get(own_run_key(project.root, job.id))
    if own is None or project.remote or status not in ("finished", "failed"):
        return None
    try:
        with project._db() as c:
            r = c.execute("SELECT status, params FROM jobs WHERE id=?", (job.id,)).fetchone()
    except sqlite3.Error:                    # (unreadable now: written as before)
        return None
    if r is None:
        return None
    prm = json.loads(r[1] or "{}")
    if r[0] in ("queued", "waiting"):
        return f"{job.name} has been queued again since this run began: its {status} is not written"
    if (prm.get("run_pid"), prm.get("run_started")) != tuple(own):
        return (f"{job.name} has started another run since this one began (process {prm.get('run_pid')}): this run's "
                f"{status} is not written")
    return None


class Project:
    """A processing project directory (one writer process; any number of readers)."""

    def __init__(self, root: str, name: str = "", sync_maps: bool = True, read_only: bool = False):
        """sync_maps False: the map catalog is not brought up to date here (the dashboard does it on a thread after
        the project opens: a first open reads every finished job's map headers, minutes on a busy disk; everything
        that lists maps syncs it first). read_only: an existing project read and never written (a view-only server):
        no schema, audit start, map sync or project.json, and every catalog connection read-only (a write raises
        catalogdb.CatalogRefused)."""
        self.root = os.path.abspath(root)
        from .access import viewing                 # (any project opened in a view-only server's request: read only)
        self.read_only = bool(read_only) or viewing()
        self._creating = False
        if self.read_only:
            if not os.path.isfile(os.path.join(self.root, "project.db")):
                raise ValueError(f"{self.root}: no project to view (project.db)")
            cat = os.environ.get("CELERIS_CATALOG")
            self.remote = bool(cat) and os.path.abspath(os.environ.get("CELERIS_CATALOG_ROOT") or "") == self.root
            self.db_path = cat if self.remote else os.path.join(self.root, "project.db")
            return
        # a job running on a cluster node works on a private copy of the catalog on the node's own disk (cluster.py:
        # the project's project.db is written only on the machine that runs the dashboard / queue)
        cat = os.environ.get("CELERIS_CATALOG")
        self.remote = bool(cat) and os.path.abspath(os.environ.get("CELERIS_CATALOG_ROOT") or "") == self.root
        self.db_path = cat if self.remote else os.path.join(self.root, "project.db")
        if not self.remote and not os.path.isfile(self.db_path):
            from .installer import project_install_folder
            if prefix := project_install_folder(self.root):
                raise ValueError(f"{self.root} is in a folder managed by the Celeris installer. "
                                 f"To create a project, choose a folder outside the install at {prefix}.")
        os.makedirs(os.path.join(self.root, "jobs"), exist_ok=True)
        from . import audit, mapcatalog, stars
        pj = os.path.join(self.root, "project.json")
        created = not os.path.exists(pj)
        self._creating = True                      # (only the opening makes the catalog: later calls never make an
        try:                                       # empty one at a path whose project was deleted - catalogdb.connect)
            with self._db() as c:
                script = SCHEMA + mapcatalog.SCHEMA + stars.SCHEMA + audit.SCHEMA
                if catalogdb.schema_needed(c, script):      # (only when something is missing: a schema script
                    c.executescript(script)                 # counts as a write - catalogdb's WAL gate)
        except (sqlite3.DatabaseError, catalogdb.CatalogRefused):
            if self.remote or not (catalogdb.write_refusal(self.root) or catalogdb.damaged(self.root)):
                raise                               # (a damaged catalog, or one served from another machine, still
                                                    # opens for reading: the dashboard says why and offers the repair)
        finally:
            self._creating = False
        if not self.remote and not catalogdb.write_refusal(self.root):   # the audit trail's first entry: project.created,
            try:                                    # or audit.started in a project made before it (audit.py; no history invented)
                audit.start_chain(self, created)
            except Exception as e:                  # noqa: BLE001 - opening a project never fails over the trail
                print(f"[audit] the trail could not be started: {e}", flush=True)
        if sync_maps and not self.remote and not catalogdb.migration_pending(self.db_path):   # the map catalog: jobs finished or
                                                    # changed since (a first open:
            try:                                    # every finished job's map files, headers only)
                mapcatalog.sync(self)
            except Exception:                       # noqa: BLE001 - opening a project never fails over the catalog
                pass
        if not os.path.exists(pj):
            meta = dict(name=name or os.path.basename(self.root), created=time.time(), celeris=_version(),
                        real_root=os.path.realpath(self.root))    # (where it was made, once: storage.at_home -
            #                                                       a copy or a moved project marks no links)
            if not self.remote:                     # a NEW project writes compact stacks (int8-zstd; int8 without a zstd
                from . import particlestore         # library); a project.json without the key stays mrcs
                meta["particle_format"] = particlestore.new_project_format()
            from . import projectfile               # (locked and renamed into place, as every other writer of it: a
            projectfile.change(self.root, lambda d: [d.setdefault(k, v) for k, v in meta.items()])
            #                                         write cut short left a file every later change refused, and a
            #                                         key another writer put there meanwhile is kept)

    @contextmanager
    def _db(self):
        """with project._db() as c: a connection to the catalog, committed at the end (rolled back on an error).
        Closed after (sqlite3's own context manager does not close it: pandas' readers kept it, and its file, open
        until the garbage collector ran) - except inside batch(), whose thread keeps one open (_kept_connection).
        A catalog this process may not write (catalogdb.write_refusal: damaged, being repaired, served by a dashboard
        on another machine of a network file system) gets a read-only connection: reads work, a write raises
        catalogdb.CatalogRefused with the reason. An error saying the file is damaged has it checked (catalogdb.suspect)."""
        tx = _open_tx(self.db_path)
        if tx is not None:                          # inside transaction(): its connection, this block a savepoint
            c = tx["c"]
            tx["n"] += 1
            sp = f"celeris_sp{tx['n']}"
            c.execute(f"SAVEPOINT {sp}")
            try:
                yield c
            except BaseException as e:              # this block's writes undone, the transaction's others kept
                try:
                    c.execute(f"ROLLBACK TO {sp}")
                    c.execute(f"RELEASE {sp}")
                except sqlite3.Error:
                    pass
                if not self.remote and catalogdb.looks_damaged(e):
                    catalogdb.suspect(self.root, e)
                raise
            c.execute(f"RELEASE {sp}")
            return
        why = "" if self.remote else catalogdb.write_refusal(self.root)
        if getattr(self, "read_only", False):         # (a view-only server: a connection that refuses writes, closed
            why = "a view-only server writes nothing into the project"      # after, so SQLite removes the -wal / -shm
            c, kept = sqlite3.connect(catalogdb.file_uri(self.db_path, mode="rw"), uri=True,   # files it made - a
                                      timeout=catalogdb.BUSY_S), False                         # mode=ro one cannot)
            c.execute("PRAGMA query_only=1")
        elif why:
            c, kept = catalogdb.connect(self.db_path, readonly=True), False
        else:
            c, kept = _kept_connection(self.db_path, create=getattr(self, "_creating", False) or self.remote)
        try:
            yield c
            c.commit()
        except BaseException as e:
            try:
                c.rollback()
            except sqlite3.Error:
                pass
            if why and ((isinstance(e, sqlite3.OperationalError) and "readonly" in str(e).replace(" ", "").lower())
                        or catalogdb.looks_damaged(e)):
                raise catalogdb.CatalogRefused(why) from e
            if not self.remote and catalogdb.looks_damaged(e):
                catalogdb.suspect(self.root, e)
            raise
        finally:
            if kept:
                _release(self.db_path)
            else:
                c.close()

    @contextmanager
    def reading(self):
        """with project.reading(): a read-only answer's catalog calls - batch() (one kept connection) and each job()
        row looked up once (by its reference) until the block ends. A tomogram page's overview asked job() 249 times,
        each a connection opened and closed: 1.8 of 2.0 s on the cluster's network file system. Only for blocks that
        write nothing to the catalog: a job changed inside would be seen as it was."""
        memo = getattr(_local, "jobmemo", None)
        if memo is None:
            memo = _local.jobmemo = {}
        outer = self.db_path in memo
        if not outer:
            memo[self.db_path] = {}
        try:
            with self.batch():
                yield self
        finally:
            if not outer:
                memo.pop(self.db_path, None)

    @contextmanager
    def job_catalog(self) -> Iterator:
        """Keep a local WAL open across a job without caching reads or grouping commits.

        Otherwise each short-lived writer can be the last connection, checkpointing and
        deleting the WAL after every movie. The idle connection holds no transaction.
        Network catalogs must remain free to switch journals.
        """
        if (self.remote or getattr(self, "read_only", False) or _open_tx(self.db_path) is not None
                or catalogdb.on_network(self.db_path) or catalogdb.journal_for(self.db_path) != "wal"
                or catalogdb.write_refusal(self.root)):
            yield
            return
        idle = catalogdb.connect(self.db_path, create=False)
        try:
            yield
        finally:
            idle.close()

    @contextmanager
    def batch(self, summaries: bool = True):
        """with project.batch(): this thread's catalog calls share one connection until the block ends. Opening and
        closing a connection cost ~120 ms on a Windows drive through WSL (9p: the WAL index and locks), a commit on
        an open one ~4 ms - an import's ~190 catalog calls took 11 s of its 20 s there. (Not the default: a cursor
        left unfinished in some block would hold an old read snapshot on a kept connection.)
        Inside, each summary.json is also read once (summary_of) - not with summaries=False, for a block that reads a
        summary and writes it back while other threads or processes write summaries too (the dashboard's queue pass:
        a summary read early in the pass, written back with one key changed, undid a Stop's summary written between)."""
        keep = getattr(_local, "keep", None)
        if keep is None:
            keep = _local.keep = {}
        keep[self.db_path] = keep.get(self.db_path, 0) + 1
        if keep[self.db_path] == 1 and summaries:
            _summaries_kept()[self.db_path] = {}
        try:
            yield self
        finally:
            keep[self.db_path] -= 1
            if not keep[self.db_path]:
                keep.pop(self.db_path)
                _summaries_kept().pop(self.db_path, None)
                _close_kept(self.db_path)

    @contextmanager
    def transaction(self):
        """with project.transaction(): this thread's catalog calls inside are one write transaction, committed once at
        the end. On a network file system each commit is a journal file made, synced and deleted (~0.14 s on an NFS share,
        1.3 s when it was loaded): a job's end (set_status) was 6 of them. Each _db() block inside is a savepoint: an
        error undoes that block alone and propagates as before, and what the other blocks wrote is committed at the end
        all the same - what their own commits gave before, minus the moments in between. The write lock is taken at the
        start (BEGIN IMMEDIATE) and held to the end: keep file work that need not be in it out (after_commit). Nested:
        part of the outer one. Without a transaction (each block on its own, as before) on a catalog this process may
        not write, a connection that cannot be kept (WAL on a network file system) and inside another _db() block of
        this thread (its connection is in use)."""
        if _open_tx(self.db_path) is not None:
            yield self
            return
        why = "" if self.remote else catalogdb.write_refusal(self.root)
        if getattr(self, "read_only", False):
            why = "a view-only server writes nothing into the project"
        if why:
            yield self
            return
        with self.batch():
            c, kept = _kept_connection(self.db_path, create=self.remote)
            if not kept:
                c.close()
                yield self
                return
            tx = {"c": c, "n": 0, "after": []}
            try:
                _begin_immediate(c)
            except BaseException:
                _release(self.db_path)
                raise
            txs = getattr(_local, "txs", None)
            if txs is None:
                txs = _local.txs = {}
            txs[self.db_path] = tx
            try:
                yield self
            finally:
                txs.pop(self.db_path, None)
                try:
                    c.commit()
                except BaseException as e:
                    try:
                        c.rollback()
                    except sqlite3.Error:
                        pass
                    if not self.remote and catalogdb.looks_damaged(e):
                        catalogdb.suspect(self.root, e)
                    raise
                finally:
                    _release(self.db_path)
            for f in tx["after"]:
                f()

    def after_commit(self, f):
        """f() once this thread's open transaction() is committed (now without one): work that reads what it wrote, or
        that need not hold the catalog's write lock."""
        tx = _open_tx(self.db_path)
        if tx is None:
            f()
        else:
            tx["after"].append(f)

    def rel(self, path: str) -> str:
        """A path relative to the project root (a file outside it: "../" up from the root; on another Windows drive, where
        no relative path leads: the absolute path, as abs() takes it). On a cluster node whose
        lane maps folders, both taken as the dashboard machine sees them (lanepaths.stored), so that a file outside
        the project (a micrograph read in place) gets the relative path the dashboard reads."""
        if lanepaths.pairs() and isinstance(path, str) and os.path.isabs(path):
            return os.path.relpath(lanepaths.stored(path), lanepaths.stored(self.root)).replace("\\", "/")
        try:
            return os.path.relpath(path, self.root).replace("\\", "/")
        except ValueError:                       # (the project on C:, micrographs read in place on D:)
            return os.path.abspath(path).replace("\\", "/")

    def abs(self, rel: str) -> str:
        """A recorded path as this machine opens it: relative to the project, or an absolute path of either system
        (a project made on WSL and opened on Windows, or the reverse: pathmap.native; the record stays as it is).
        On a cluster node whose lane maps folders (lanepaths.py) the record is first taken through the lane's
        path_map, then opened as above: an absolute one (a tilt movie in tilt_series.json, an imported particle
        stack in stacks.json: the dashboard machine's path) is moved onto the nodes' folder, and a relative one that
        leaves the project ("../": a micrograph read in place, rel()) is taken from the dashboard machine's project
        folder and moved the same way. Off a node (no pairs) pathmap.join alone, as before."""
        if isinstance(rel, str) and rel and lanepaths.pairs():     # (the pairs are POSIX folders: a Linux node)
            if os.path.isabs(rel):
                rel = lanepaths.here(rel)
            else:                                # (normalised first: ./../a and a/../../b leave it too)
                n = os.path.normpath(rel)
                if n == os.pardir or n.startswith(os.pardir + os.sep):
                    stored_root = lanepaths.stored(self.root)
                    # Map the prefix through a link before applying its following '..'. For link/../../map.mrc,
                    # mapping the collapsed path can pick a different map even when the two node paths agree.
                    if rel != n:
                        parts = rel.split(os.sep)
                        for i, part in enumerate(parts[1:], 1):
                            if part != os.pardir:
                                continue
                            prefix = os.path.normpath(os.sep.join(parts[:i]))
                            if os.path.basename(prefix) in (os.curdir, os.pardir):
                                continue
                            if prefix.startswith(os.pardir + os.sep):
                                path = lanepaths.here(os.path.normpath(os.path.join(stored_root, prefix)))
                            else:
                                path = os.path.join(self.root, prefix)
                            if os.path.islink(path):
                                return pathmap.join(self.root, os.path.join(path, *parts[i:]))
                    rel = lanepaths.here(os.path.normpath(os.path.join(stored_root, n)))
        return pathmap.join(self.root, rel)

    def stored(self, path: str) -> str:
        """A path for a result file another job, maybe on another machine, reads back with abs(): relative to the
        project when inside it (the project may be seen under another folder there), else as recorded - on a
        cluster node moved back from the lane's folder (lanepaths.stored), as the dashboard machine sees it. "" stays
        ""."""
        return stored_path(self.root, path)

    # ------------------------------------------------------------------ jobs
    def new_job(self, type: str, params: dict | None = None, inputs=(), label: str = "") -> Job:
        """A new job folder jobs/NNN_<type>_<label> (NNN: project-wide counter, never reused)."""
        if type not in JOB_TYPES:
            raise ValueError(f"job type {type!r} not in {JOB_TYPES}")
        if self.remote:                         # a cluster node's catalog copy: the dashboard ingests only the chain's
            raise RuntimeError(               # rows, so a job made here would never reach it and its number would be
                f"a {type} job cannot be made on a cluster node (it would never reach the project's catalog): "   # taken
                "run the job that makes it on the dashboard's machine")                    # again (seen on a cluster)
        inputs = list(dict.fromkeys(self.job(j).id for j in inputs))     # (one job given twice - the poses' refinement
        label = _slug(label)                                             # as the mask too - is one input)
        params = dict(params or {}, **(getattr(_local, "new_job_params", None) or {}),     # (new_job_params)
                      run_pid=os.getpid(), run_host=socket.gethostname(),     # is_running
                      run_proc=proc_record(os.getpid()))
        from .maputil import BRIDGE_RULE        # the FSC bridge rule its corrected FSCs follow (logged): kept for good
        params.setdefault("fsc_bridge_rule", BRIDGE_RULE)
        from .maputil import new_job_fsc_leakage, new_job_fsc_relion   # and the leakage correction
        params.setdefault("fsc_leakage", new_job_fsc_leakage())       # (maputil.fsc_leakage) and RELION's correction
        params.setdefault("fsc_relion", new_job_fsc_relion(params["fsc_leakage"]))   # reported beside it: for good
        if type.startswith(("Tomo", "Subtomo")):   # the frame it reads astigmatism angles in (tomo_io.CTF_ANGLE_READ):
            from .tomo_io import CTF_ANGLE_READ, CTF_ANGLE_READERS     # kept for good (a rerun reads as it read)
            if type in CTF_ANGLE_READERS:
                params.setdefault("ctf_angle_read", CTF_ANGLE_READ)
        from . import particlestore             # the format its particle stacks are written in: the project's
        if type in particlestore.WRITER_TYPES:  # setting now, kept for good (a rerun / resume writes the same);
            if params.get("particle_format") in (None, "", "project"):     # a job's own setting (Extract ...) wins
                params["particle_format"] = particlestore.project_format(self.root)
            else:
                params["particle_format"] = particlestore.check_format(params["particle_format"])
        if type == "MotionCtf":                 # the format its micrographs are written in (micstore.py): the same rule
            from . import micstore
            if params.get("micrograph_format") in (None, "", "project"):
                params["micrograph_format"] = micstore.project_format(self.root)
            else:
                params["micrograph_format"] = micstore.check_format(params["micrograph_format"])
        from . import audit as _audit           # who asked for it (the logged-in user of a project with users; it runs
        params.setdefault("requested_by", _audit.requester())     # as the OS account that serves the project)
        into = getattr(_local, "make_into", None)
        if (into is not None and into["armed"] and not into["used"] and into["type"] == type
                and into["root"] == os.path.abspath(self.root)):
            into["used"] = True                 # (make_into: this job made again under its own number)
            return self._made_into(into["id"], type, params, inputs, label)
        with self._db() as c:
            _begin_immediate(c)                 # the write lock before reading the counter: jobs created by several
            n = max(c.execute("SELECT MAX(id) FROM jobs").fetchone()[0] or 0,         # processes at once get distinct
                    self._folder_ids()) + 1         # ids; past every jobs/NNN_ folder too (a folder no row names)
            name = f"{n:03d}_{type.lower()}" + (f"_{label}" if label else "")
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
                      (n, type, name, label, json.dumps(params, default=str), json.dumps(inputs), "running",
                       time.time(), time.time()))
            from . import audit                 # (in the same transaction: no job without its entry)
            audit.append(c, "job.made", n, dict(type=type, name=name, label=label, inputs=inputs,
                                                params={k: v for k, v in params.items()
                                                        if k not in ("run_pid", "run_host", "run_proc")},
                                                **audit.making_details()))     # (preset / workflow it came from)
        job = self.job(n)
        os.makedirs(job.path, exist_ok=True)
        self._write_job_json(job)
        self.write_index()
        try:                                    # files outside the project its settings name (a gain, a map, a
            from . import integrity             # model, a star file): their size and time now, checksums later
            integrity.register_param_inputs(self, job)
        except Exception as e:                  # noqa: BLE001 - a job is never refused over its checksums
            print(f"[audit] input files of {name} not registered: {e}", flush=True)
        return job

    def _made_into(self, n: int, type: str, params: dict, inputs: list, label: str) -> Job:
        """new_job inside make_into: job n's row given the new parameters, inputs and label - folder renamed with its
        name - and status running (as a new row starts: the caller queues it), audit entry job.made with remade=True.
        Only a stopped or failed job whose last run was cleared (Project.clear_run: its folder holds job.json and
        summary.json alone, no data folder) is made into."""
        old = self.job(n)
        if old.type != type:
            raise ValueError(f"{old.name} is a {old.type} job, not {type}")
        name = f"{n:03d}_{type.lower()}" + (f"_{label}" if label else "")
        if os.path.isdir(old.path) and set(os.listdir(old.path)) - {"job.json", "summary.json", ".index"}:
            raise ValueError(f"{old.name}'s folder holds a run: clear it first (Project.clear_run)")
        if os.path.lexists(old.data_path):
            raise ValueError(f"{old.name}'s data folder holds a run: clear it first (Project.clear_run)")
        new_path = os.path.join(self.root, "jobs", name)
        if name != old.name and os.path.lexists(new_path):
            raise ValueError(f"jobs/{name} exists already")
        from . import audit, integrity
        with self._db() as c:
            _begin_immediate(c)
            r = c.execute("SELECT status, params FROM jobs WHERE id=?", (n,)).fetchone()
            if r is None or r[0] not in ("failed", "cancelled"):
                raise ValueError(f"{old.name} is {r[0] if r else 'gone'}: only a stopped or failed job is made again "
                                 "as itself")
            params = _keep_marks(dict(params), json.loads(r[1] or "{}"))
            c.execute("UPDATE jobs SET name=?, label=?, params=?, inputs=?, status='running', updated=? WHERE id=?",
                      (name, label, json.dumps(params, default=str), json.dumps(inputs), time.time(), n))
            if name != old.name:
                integrity.rename_job(self, n, old.dir, f"jobs/{name}", c)
            audit.append(c, "job.inputs_changed", n, dict(in_place=True, type=type, name=name, label=label,
                                                          old_name=old.name, before=old.inputs, after=inputs,
                                                          params={k: v for k, v in params.items()
                                                                  if k not in ("run_pid", "run_host", "run_proc")},
                                                          **audit.making_details()), remote=self.remote)
        if name != old.name and os.path.isdir(old.path):
            os.rename(old.path, new_path)
        job = self.job(n)
        os.makedirs(job.path, exist_ok=True)
        self._write_job_json(job)
        self.write_index()
        try:
            integrity.register_param_inputs(self, job)
        except Exception as e:                  # noqa: BLE001 - a job is never refused over its checksums
            print(f"[audit] input files of {name} not registered: {e}", flush=True)
        return job

    def _put_row(self, n: int, name: str, label: str, params: dict, inputs: list, status: str) -> Job:
        """A job's catalog row put back as it was (name, label, parameters, inputs, status) and its folder renamed back:
        the undo of _made_into when the edit that made it could not be finished (scheduler._remake_in_place). The saved
        parameters come back whole (curate too), except the reservation and LIVE_ROUND_KEYS: those the catalog has now
        (_keep_marks; no edit writes the Live keys, so a value that differs from the saved one is the session's)."""
        cur = self.job(n)
        from . import audit, integrity
        with self._db() as c:
            _begin_immediate(c)
            r = c.execute("SELECT params FROM jobs WHERE id=?", (n,)).fetchone()
            params = _keep_marks(dict(params), json.loads(r[0] or "{}") if r else {})
            c.execute("UPDATE jobs SET name=?, label=?, params=?, inputs=?, status=?, updated=? WHERE id=?",
                      (name, label, json.dumps(params, default=str), json.dumps(inputs), status, time.time(), n))
            if name != cur.name:
                integrity.rename_job(self, n, cur.dir, f"jobs/{name}", c)
            audit.append(c, "job.inputs_changed", n, dict(in_place=True, undone=True, name=name, after=inputs,
                                                          status=status), remote=self.remote)
        if name != cur.name and os.path.isdir(cur.path) and not os.path.lexists(os.path.join(self.root, "jobs", name)):
            os.rename(cur.path, os.path.join(self.root, "jobs", name))
        job = self.job(n)
        os.makedirs(job.path, exist_ok=True)
        self._write_job_json(job)
        self.write_index()
        return job

    def _folder_ids(self) -> int:
        """The highest NNN of the jobs/NNN_* folders on disk (0 without any; 4 digits and more past job 999)."""
        try:
            names = os.listdir(os.path.join(self.root, "jobs"))
        except OSError:
            return 0
        ids = (n.split("_", 1)[0] for n in names if "_" in n)     # (NNN, and 1000_... past 999 jobs: f"{n:03d}")
        return max((int(x) for x in ids if len(x) >= 3 and x.isascii() and x.isdigit()), default=0)

    def job(self, ref) -> Job:
        """By number (4, "004"), folder name ("004_extract_..."), path ("jobs/004_..."), label, or Job."""
        if isinstance(ref, Job):
            ref = ref.id
        if isinstance(ref, str):
            ref = os.path.basename(ref.rstrip("/"))
            if ref.isdigit():
                ref = int(ref)
        elif isinstance(ref, bool) or not isinstance(ref, (int, np.integer)):
            raise KeyError(f"no job {ref!r}")     # (None, a list: a request without its job - not a TypeError below)
        memo = (getattr(_local, "jobmemo", None) or {}).get(self.db_path)     # (inside reading(): one look a row)
        key = int(ref) if isinstance(ref, (int, np.integer)) else ref
        r = memo.get(key) if memo is not None else None
        if r is None:
            with self._db() as c:
                if isinstance(ref, (int, np.integer)):
                    r = c.execute("SELECT * FROM jobs WHERE id=?", (int(ref),)).fetchone()
                else:
                    m = re.match(r"^(\d+)_", ref)
                    # a job in the Trash only when no other job answers to the reference: of two jobs with one label
                    # the deleted, later one was returned (and given to a new job as its input)
                    r = c.execute("SELECT * FROM jobs WHERE name=? OR label=? OR id=? "
                                  "ORDER BY (status = 'deleted'), id DESC",
                                  (ref, ref, int(m.group(1)) if m else -1)).fetchone()
            if r is not None and memo is not None:
                memo[key] = r
        if r is None:
            raise KeyError(f"no job {ref!r}")
        return Job(r[0], r[1], r[2], r[3], json.loads(r[4]), json.loads(r[5]), r[6], self.root)

    def jobs(self, type: str | None = None, include_deleted: bool = False, conn=None) -> pd.DataFrame:
        """The catalog's jobs. conn: an open connection to read with instead of a new one (the dashboard keeps one:
        opening and closing a connection took ~50 ms on a Windows drive)."""
        q = "SELECT id, type, name, label, status, inputs, params, created, updated FROM jobs WHERE 1=1"
        q += "" if include_deleted else " AND status != 'deleted'"
        q += (" AND type=?" if type else "") + " ORDER BY id"
        if conn is not None:
            return pd.read_sql(q, conn, params=(type,) if type else ())
        with self._db() as c:
            return pd.read_sql(q, c, params=(type,) if type else ())

    def latest(self, type: str, status: str | None = None) -> Job | None:
        j = self.jobs(type)
        if status:
            j = j[j["status"] == status]
        return self.job(int(j["id"].iloc[-1])) if len(j) else None

    def set_status(self, job: Job, status: str, summary: dict | None = None, pid: int | None = None,
                   _when: tuple | None = None, _run: tuple | None = None, _attempt: str | None = None,
                   _run_attempt: str | None = None, _set: dict | None = None, _remove: tuple = ()):
        """running / finished / failed / aborted; summary: the job's key numbers (summary.json). A running job
        records the process running it (is_running): this one, or `pid` (a process started for it). _when: statuses
        the job must still have (checked in the same transaction as the write): otherwise nothing is written and
        ValueError says what it is now - a job put back in the queue after a check made earlier (Resume pressed twice,
        the Live tick and the user) must not write "queued" over the run a queue has started since. _run
        (with _when): the (run_pid, run_started) the row must still carry - the run the caller
        judged: a status of the same name written by a run started since (a crashed run reaped and resumed) is not
        written over. _attempt (with _when): the cluster submission (cluster_attempt) the row must still carry -
        Superseded otherwise (a ValueError: the caller's read is old, it reads again); NO_ATTEMPT: the row must carry none.
        _set / _remove (with _when): parameters written / taken out in the transaction that checks and writes the status
        - one write transaction of its own, whether or not the calls around it are one (transaction() cannot always be).
        _run_attempt (with _when): the run_attempt the row must still carry - the claim (scheduler._claim)
        the caller starts the job for: a job stopped, or stopped and claimed again, since that claim is not written
        over by the start that lost.
        One catalog transaction (transaction(): one commit, six before - parameters, status + audit entry, summary row,
        its checksum row, map catalog; each a journal synced on a network file system); JOBS.md, the results' checksum
        rows and the catalog backup after it is committed."""
        try:
            with self.transaction():
                self._set_status(job, status, summary, pid, _when, _run, _attempt, _set, _remove, _run_attempt)
            if status == "finished":             # a stopped run's last iteration (lastiter.py): its results replace
                self.after_commit(lambda: self._clear_last_iteration(job))   # it (once the status is committed)
        except catalogdb.CatalogRefused as e:    # the job's own process, its final status refused (another machine's
            from . import runstate               # dashboard serves the catalog ...): handed over to the process that
            if summary is not None:              # (as _set_status completes it: FSC fallbacks, start to finish)
                from .maputil import current_fallback_scope
                fb = current_fallback_scope()
                if fb is not None and fb.job_id == job.id and fb.computed:
                    summary = fsc_fallback_fields(summary, fb)
                if status == "finished" and "seconds" in summary and clock.job_seconds(job.id) is not None:
                    summary = dict(summary, seconds=round(clock.job_seconds(job.id), 1))
            if _when is not None or self.remote or not runstate.hand_over(job, status, summary, str(e)):   # serves it
                raise
            job.status = status
            if status == "finished":
                self._clear_last_iteration(job)
            print(f"[project] {job.name}: the catalog refused its status {status} ({e}); handed over in "
                  f"{os.path.basename(runstate.handover_path(job))} for the dashboard that serves the project",
                  file=sys.stderr, flush=True)

    @staticmethod
    def _clear_last_iteration(job: Job) -> None:
        from . import lastiter
        lastiter.clear(job)

    def _set_status(self, job: Job, status: str, summary: dict | None, pid: int | None, _when: tuple | None,
                    _run: tuple | None = None, _attempt: str | None = None, _set: dict | None = None,
                    _remove: tuple = (), _run_attempt: str | None = None):
        if (_attempt is not None or _run_attempt is not None or _set or _remove) and _when is None:
            raise TypeError("_attempt / _run_attempt / _set / _remove need _when")
        if _when is None and OWN_RUNS:           # this process's run ending after the job moved on (OWN_RUNS)
            moved = _run_moved(self, job, status)
            if moved:
                raise Superseded(moved)
        for k in (*(_set or {}), *_remove):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                raise ValueError(f"parameter name {k!r}")
        if summary is not None:              # the job's own FSC fallbacks so far (its logged run's scope) go in with it
            from .maputil import current_fallback_scope
            fb = current_fallback_scope()
            if fb is not None and fb.job_id == job.id and fb.computed:
                summary = fsc_fallback_fields(summary, fb)
        if _when is not None:
            with self._db() as c:
                _begin_immediate(c)
                r = c.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()
                if r is None or r[0] not in _when:
                    raise Superseded(f"{job.name} is {r[0] if r else 'gone'} now (not {' / '.join(_when)}): "
                                     f"not set {status}")
                if _attempt is not None:
                    prm = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (job.id,)).fetchone()[0] or "{}")
                    if prm.get("cluster_attempt") != (None if _attempt is NO_ATTEMPT else _attempt):
                        raise Superseded(f"{job.name} has been submitted again since: not set {status}")
                if _run is not None or _run_attempt is not None:
                    prm = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (job.id,)).fetchone()[0] or "{}")
                    if _run is not None and (prm.get("run_pid"), prm.get("run_started")) != tuple(_run):     # (in
                        raise ValueError(f"{job.name} has started another run since (process "  # Python: a float through
                                         f"{prm.get('run_pid')}): not set {status}")   # SQLite's parser may differ in
                    if _run_attempt is not None and prm.get("run_attempt") != _run_attempt:    # its last bit)
                        raise ValueError(f"{job.name} was stopped or claimed again since this start claimed it: "
                                         f"not set {status}")
                from . import audit
                c.execute("UPDATE jobs SET status=?, updated=? WHERE id=?", (status, time.time(), job.id))
                if _set:                             # (with the status: in this transaction or not at all)
                    args = [x for k, v in _set.items() for x in (f"$.{k}", json.dumps(v, default=str))]
                    c.execute(f"UPDATE jobs SET params={_json_set_sql('params', len(_set))} WHERE id=?", (*args, job.id))
                if _remove:
                    c.execute(f"UPDATE jobs SET params=json_remove(params, {', '.join('?' * len(_remove))}) WHERE id=?",
                              (*[f"$.{k}" for k in _remove], job.id))
                audit.append(c, f"job.{status}", job.id, _status_details(job, r[0], status, summary),
                             remote=self.remote)
            # the status is written (nothing else could come between); the rest as an ordinary change to the same status
        if summary is not None and status == "finished":    # a check that says the result may be wrong: the job
            from .review import with_review                 # finishes flagged for review (review.py)
            summary = with_review(job.type, summary)
        if status == "running":                     # started for it (scheduler.start: by the parent process, which
            now = self.job(job.id).params               # recorded itself until it knew ours) - the catalog's record,
            mine = now.get("run_pid") in (os.getpid(), os.getppid())      # not the caller's older read
            keep = pid is None and mine and now.get("run_started") and "run_finished" not in now
            run_pid = pid or os.getpid()                # started for it: kept - unless that run ended since
            # (run_finished): the same process running the job again is a new run (runstate._this_run). Only these keys
            # are written (json_set): the whole parameters from the caller's Job put back what others wrote since it
            # was read - the queue's run_oom_kills (set_run_pid, just after the process started), the annealing policy
            # scheduler._pin_settings writes through its own read. review_accepted None: a new run, a new result to
            # review.
            self.set_params(job, _remove=("run_finished", "ended_at", "run_claimed"), review_accepted=None,
                            run_pid=run_pid, run_host=socket.gethostname(), run_started=now["run_started"] if keep else time.time(),
                            run_proc=proc_record(run_pid),     # (its identity: _job_process)
                            **({} if pid is not None else {"run_starting": None}))   # (the job's own process has it:
            #                                  no start is under way any more - scheduler._stop's request is for one)
            try:                                    # the revisions of its inputs it starts on (inputver: stale wires)
                from .inputver import record
                record(self, self.job(job.id))
            except Exception:                       # noqa: BLE001 - (a record only: never in a start's way)
                pass
        elif status in ("finished", "failed", "cancelled") and job.params.get("run_started"):
            # the job page's header: started ... finished. Only this key: `job` is often the object the run started
            # with, and writing its whole parameters put back what the run had recorded since (a Pick job's chosen
            # blob_shape and shape_votes went back to "auto" at the end).
            self.set_params(job, run_finished=time.time())
        elif status in ("failed", "cancelled"):
            # ended without ever running (cancelled while queued, refused at its start): when - the row's `updated`
            # moves with every parameter written after it (livesession._ended_at: a Live stage's ▶ read as a stop
            # on the job's page made since)
            self.set_params(job, ended_at=time.time())
        if status == "finished" and "input_seen" not in self.job(job.id).params:
            try:                                    # a job finished without a start through here (Project.select
                from .inputver import record        # makes its Select running and finished itself): its inputs'
                record(self, self.job(job.id))      # revisions as they are now
            except Exception:                       # noqa: BLE001 - (a record only)
                pass
        from . import audit
        if summary is not None and status == "finished" and "seconds" in summary \
                and clock.job_seconds(job.id) is not None:
            summary = dict(summary, seconds=round(clock.job_seconds(job.id), 1))    # start to finish
        if summary is not None and self.remote:     # a cluster node: summary.json before the status, so a published
            self.write_summary(job, summary)        # copy that says finished has it (cluster.ingest early)
        with self._db() as c:
            audit._begin(c)                         # (the status before and the entry in one transaction with it)
            r = c.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()
            if _when is not None and r is not None and r[0] != status:
                # (written above under its condition and changed by another process since - when the calls here are
                # not one transaction: that later status stays, and nothing more of this one is written)
                raise Superseded(f"{job.name} is {r[0]} now: its status {status} was written and changed since")
            c.execute("UPDATE jobs SET status=?, updated=? WHERE id=?", (status, time.time(), job.id))
            if r is not None and r[0] != status:    # a change of status (not the same status again with a summary)
                audit.append(c, f"job.{status}", job.id, _status_details(job, r[0], status, summary), remote=self.remote)
        changed = (r is not None and r[0] != status) or _when is not None
        job.status = status
        if summary is not None and not self.remote:
            self.write_summary(job, summary, audited=not changed)
        if status != "running":                     # the map catalog: a finished job's map files (others: none)
            try:
                from . import mapcatalog
                mapcatalog.index_job(self, job)
            except Exception:                       # noqa: BLE001 - sync() tries again
                pass
        self.refresh_owned(job)
        self._write_job_json(job)
        self.after_commit(self.write_index)         # (every job's summary read: not under the write lock)
        if changed and status == "finished" and not self.remote:     # its results of record: size and time now,
            def register():                                          # SHA-256 in the background (integrity.py)
                try:
                    from . import integrity
                    integrity.register_outputs(self, job)
                except Exception as e:              # noqa: BLE001 - never fails a job
                    print(f"[audit] results of {job.name} not registered: {e}", flush=True)
            self.after_commit(register)             # (a stat per file: not under the write lock)
        if status in ("finished", "failed", "cancelled") and not self.remote:
            self.after_commit(lambda: catalogdb.after_job(self.root))   # (a backup of the catalog, at most every
            #                                                              AFTER_JOB_S: of the committed file)
        if status in ("running", "finished") and not self.remote:    # its folders linked to another disk: marked as
            from .storage import claim_links                          # this project's while its run writes there -
            self.after_commit(lambda: claim_links(self.root, job))   # only where it was made (storage.py: what
            #                                                           Trash / Purge may delete; a cluster node's run
            #                                                           marks nothing until a local run or the claim)

    def refresh_owned(self, job: Job) -> Job:
        """This Job's copy of the params other processes own (OWNED_KEYS: a picking threshold set from the dashboard
        while the job ran) read again from the catalog."""
        with self._db() as c:
            r = c.execute("SELECT params FROM jobs WHERE id=?", (job.id,)).fetchone()
        if r:
            cur = json.loads(r[0])
            for k in OWNED_KEYS + (MEMBRANE_KEYS if "membrane_rev" in cur else ()):
                if k in cur:
                    job.params[k] = cur[k]
        return job

    def maps(self, job=None, kind=None) -> pd.DataFrame:
        """The project's map catalog (mapcatalog.py): one row per volume file of every finished job - job_id, cls,
        kind (map / masked / half1 / half2 / sharpened / mask / local_resolution / composite / imported / other),
        file, path, box, apix, resolution_a, sym, bytes, created, main. Brought up to date first."""
        from . import mapcatalog
        mapcatalog.sync(self)
        return mapcatalog.table(self, job, kind)

    # ------------------------------------------------------------------ starred micrographs (stars.py)
    def star(self, name: str, tags=None, note: str | None = None, job=None, kind: str = "micrograph", **kw) -> dict:
        """Star a micrograph by its movie stem (kind "tilt_series": a tilt series by name) for the project: every
        page showing it shows the star; a Starred job makes a micrograph set of the stars. Starred already: tags /
        note changed where given (add_tags= / remove_tags= change some)."""
        from . import stars
        return stars.star(self, name, kind, tags, note, job, **kw)

    def unstar(self, name: str, kind: str = "micrograph") -> bool:
        from . import stars
        return stars.unstar(self, name, kind)

    def stars(self, tags=None, kind: str | None = "micrograph") -> pd.DataFrame:
        """The project's stars (oldest first): kind, name, stem, movie_id, tags, note, job (where starred), created."""
        from . import stars
        return pd.DataFrame(stars.table(self, tags, kind),
                            columns=["kind", "name", "stem", "movie_id", "tags", "note", "job", "job_id", "created", "updated"])

    def update_params(self, job: Job, _audit: tuple | None = None, **kw):
        """job.params with kw written (the whole parameters). Keys another process sets while the job may run are kept
        as the catalog has them unless kw names them, so a job writing its parameters from an older read never puts
        back old values: SESSION_KEYS (the Live session's pause / end / next round) and LIVE_ROUND_KEYS for every job, and a picking job's
        threshold keys (OWNED_KEYS: set by the dashboard with set_params, pickthreshold.py) in one statement, so no
        other write comes between. _audit: (action, details) of an audit entry written in the same transaction."""
        job.params.update(kw)
        with self._db() as c:
            ks = [k for k in SESSION_KEYS if k not in kw]
            if ks or RESERVATION_KEYS:               # (the write lock before the read: read outside it, a session's
                _begin_immediate(c)                  # write committed between read and write was put back - a
                                                     # running Live refinement's next round lost, it never went on)
                r = c.execute("SELECT params FROM jobs WHERE id=?", (job.id,)).fetchone()
                cur = json.loads(r[0] or "{}") if r else {}
                job.params.update({k: cur[k] for k in ks if k in cur})
                _keep_marks(job.params, cur, named=kw)
            keep = [k for k in OWNED_KEYS if k not in kw]
            mkeep = [k for k in MEMBRANE_KEYS if k not in kw]
            text = json.dumps(job.params, default=str)
            if keep or mkeep:
                sets = ", ".join(f"'$.{k}', json(params -> '$.{k}')" for k in keep)
                expr = (f"CASE WHEN json_type(params, '$.threshold_rev') IS NULL THEN ? ELSE json_set(?, {sets}) END"
                        if keep else "?")
                args = [text, text] if keep else [text]
                if mkeep:                            # (membrane keys: only once membranepick wrote them all)
                    msets = ", ".join(f"'$.{k}', json(params -> '$.{k}')" for k in mkeep)
                    expr = (f"CASE WHEN json_type(params, '$.membrane_rev') IS NULL THEN {expr} "
                            f"ELSE json_set({expr}, {msets}) END")
                    args = args + args
                c.execute(f"UPDATE jobs SET params = {expr}, updated=? WHERE id=?", (*args, time.time(), job.id))
                r = c.execute("SELECT params FROM jobs WHERE id=?", (job.id,)).fetchone()
                if r is not None:
                    now = json.loads(r[0])
                    if "threshold_rev" in now:
                        job.params.update({k: now.get(k) for k in keep})
                    if "membrane_rev" in now:
                        job.params.update({k: now.get(k) for k in mkeep if k in now})
            else:
                c.execute("UPDATE jobs SET params=?, updated=? WHERE id=?", (text, time.time(), job.id))
            if _audit is not None:
                from . import audit
                audit.append(c, _audit[0], job.id, _audit[1], remote=self.remote)
        self._write_job_json(job)

    def set_params(self, job: Job, _audit: tuple | None = None, _when: tuple | None = None, _remove: tuple = (),
                   _attempt: str | None = None, **kw):
        """Only these keys of a job's parameters, in one transaction (json_set: whatever else another process wrote
        meanwhile stays); job.params is the catalog's afterwards. _audit: (action, details) of an audit entry written in
        the same transaction. _when: statuses the job must still have at the write (the first statement): otherwise
        nothing is written and ValueError says what it is now (a queue that started it since). _remove: keys taken
        out in the same transaction (json_remove). _attempt: the cluster submission (cluster_attempt) the row must still
        carry at the write, checked in the first statement as _when is - Superseded (a ValueError) otherwise."""
        job = job if isinstance(job, Job) else self.job(job)
        for k in _remove:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or k in kw:
                raise ValueError(f"parameter name {k!r} to remove")
        if not kw and not (_remove and (_when is not None or _attempt is not None)):
            return job
        if not kw:                               # a conditional removal alone: one statement, its condition in it
            cond = "" if _when is None else f" AND status IN ({', '.join('?' * len(_when))})"
            cargs = tuple(_when or ())
            if _attempt is NO_ATTEMPT:
                cond += " AND json_extract(params, '$.cluster_attempt') IS NULL"
            elif _attempt is not None:
                cond += " AND json_extract(params, '$.cluster_attempt') = ?"
                cargs += (str(_attempt),)
            with self._db() as c:
                n = c.execute(f"UPDATE jobs SET params=json_remove(params, {', '.join('?' * len(_remove))}), updated=? "
                              f"WHERE id=?{cond}", (*[f"$.{k}" for k in _remove], time.time(), job.id, *cargs)).rowcount
                if not n:
                    raise Superseded(f"{job.name} changed, or was submitted again: not changed")
                r = c.execute("SELECT params FROM jobs WHERE id=?", (job.id,)).fetchone()
            job.params = json.loads(r[0]) if r else job.params
            self._write_job_json(job)
            return job
        args = []
        for k, v in kw.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                raise ValueError(f"parameter name {k!r}")
            args += [f"$.{k}", json.dumps(v, default=str)]
        cond = "" if _when is None else f" AND status IN ({', '.join('?' * len(_when))})"
        cargs = tuple(_when or ())
        if _attempt is NO_ATTEMPT:
            cond += " AND json_extract(params, '$.cluster_attempt') IS NULL"
        elif _attempt is not None:
            cond += " AND json_extract(params, '$.cluster_attempt') = ?"
            cargs += (str(_attempt),)
        per = JSON_SET_PAIRS * JSON_SET_CALLS
        with self._db() as c:                    # (one transaction: the first statement checks _when, the rest follow)
            for i in range(0, len(kw), per):
                m = min(per, len(kw) - i)
                n = c.execute(f"UPDATE jobs SET params={_json_set_sql('params', m)}, updated=? "
                              f"WHERE id=?{cond if i == 0 else ''}",
                              (*args[2 * i:2 * (i + m)], time.time(), job.id, *(cargs if i == 0 else ()))
                              ).rowcount
                if not n and cond:
                    r = c.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()
                    raise Superseded(f"{job.name} is {r[0] if r else 'gone'}: it started before this could change"
                                     if _attempt is None else
                                     f"{job.name} is {r[0] if r else 'gone'}, or was submitted again: not changed")
            if _remove:
                c.execute(f"UPDATE jobs SET params=json_remove(params, {', '.join('?' * len(_remove))}) WHERE id=?",
                          (*[f"$.{k}" for k in _remove], job.id))
            if _audit is not None:
                from . import audit
                audit.append(c, _audit[0], job.id, _audit[1], remote=self.remote)
            r = c.execute("SELECT params FROM jobs WHERE id=?", (job.id,)).fetchone()
        job.params.clear()
        job.params.update(json.loads(r[0]))
        self._write_job_json(job)
        return job

    def add_inputs(self, job: Job, *others) -> Job:
        """Jobs added to a job's inputs (its lineage: the flow, dependents), e.g. the micrograph gate the Live session
        gives a picking job that already runs; those it has stay. One statement."""
        ids = [self.job(o).id for o in others if o is not None]
        with self._db() as c:
            _begin_immediate(c)                     # (the write lock before the read: two additions at once both kept)
            r = c.execute("SELECT inputs FROM jobs WHERE id=?", (job.id,)).fetchone()
            have = json.loads(r[0] or "[]") if r else []
            new = have + [i for i in ids if i not in have and i != job.id]
            if new != have:
                c.execute("UPDATE jobs SET inputs=?, updated=? WHERE id=?", (json.dumps(new), time.time(), job.id))
        job.inputs = new if r else job.inputs
        self._write_job_json(job)
        return job

    def set_run_pid(self, jobs, pid: int, oom_kills: int | None = None, tokens: dict | None = None):
        """The process running these jobs (scheduler.start, once it exists): one transaction for all of them (a movie
        chain's process tells its jobs by their common run_pid) changing that key only (the process may already be
        writing their parameters). oom_kills: the out-of-memory kills counted then (oomguard.kills: the reaper says
        "out of memory" when the count went up while it ran). tokens: {job id: run_attempt} - a job whose row carries
        another claim by now (stopped and started again by another process meanwhile) keeps that start's process."""
        ids = [self.job(j).id for j in jobs]
        tokens = tokens or {}
        with self._db() as c:                         # (run_proc with it: _job_process)
            for i in ids:
                tok = tokens.get(i)
                c.execute("UPDATE jobs SET params=json_set(params, '$.run_pid', ?, '$.run_oom_kills', ?, '$.run_proc', "
                          "json(?), '$.run_child', ?) WHERE id=?" + ("" if tok is None else " AND json_extract(params, '$.run_attempt') = ?"),
                          (int(pid), oom_kills, json.dumps(proc_record(pid)), int(pid), i,
                           *(() if tok is None else (str(tok),))))
        for i in ids:
            self._write_job_json(self.job(i))

    def rename(self, ref, label: str) -> Job:
        """New descriptive label (the folder becomes NNN_<type>_<label>); references are by number, so nothing
        breaks. RELION / cryoSPARC exports point into data/, which does not move."""
        job = self.job(ref)
        self._not_running(job, "renamed")
        label = _slug(label)
        name = f"{job.id:03d}_{job.type.lower()}" + (f"_{label}" if label else "")
        new = os.path.join(self.root, "jobs", name)
        if new != job.path and os.path.lexists(new):
            raise ValueError(f"a folder jobs/{name} exists already")
        # reserved over the move (a redraw writing its figures, a clear, a delete: not meanwhile); released in the catalog
        # only - job.json is written below, without the mark
        token = self._reserve_clearing(job, "renamed")
        try:
            os.rename(job.path, new)
            from . import audit, integrity
            try:
                with self._db() as c:
                    c.execute("UPDATE jobs SET name=?, label=?, updated=? WHERE id=?", (name, label, time.time(), job.id))
                    integrity.rename_job(self, job.id, job.dir, f"jobs/{name}", c)
                    audit.append(c, "job.renamed", job.id, dict(old=job.name, new=name, label=label), remote=self.remote)
            except BaseException:                     # the catalog refused: the folder keeps the name the catalog has
                try:
                    if new != job.path and not os.path.lexists(job.path):
                        os.rename(new, job.path)
                except OSError:
                    pass
                raise
        finally:
            with self._db() as c:
                c.execute("UPDATE jobs SET params=json_remove(params, '$.clearing') WHERE id=? AND "
                          "json_extract(params, '$.clearing.id')=?", (job.id, token))
        job = self.job(job.id)
        self._write_job_json(job)
        self.write_index()
        return job

    def is_running(self, job: Job) -> bool:
        """Status running and its process alive (a process that died leaves a job marked running; on this host that
        is detected by its pid, on another host by its heartbeat and files - runstate.remote_state: a row copied from
        another project, a run whose log or heartbeat says it ended, or one its batch system no longer lists or silent
        for SILENT_S do not count; a stale heartbeat still does). Every guard asks this one; only the dashboard's
        automatic update and its dialog ask the weaker runstate.holds_update."""
        own = job.params.get("made_by")              # made by another job's process (an ImportParticles' Import /
        if own is not None and int(own) != job.id:   # MotionCtf / Extract): running while that process lives
            try:
                o = self.job(int(own))
            except KeyError:
                o = None
            if o is not None and o.params.get("run_pid") == job.params.get("run_pid") and self.is_running(o):
                return True
        if job.status != "running":
            return False
        if job.params.get("run_device") == "cluster" and not self.remote:    # on a cluster: cluster.poll decides
            return True
        pid, host = job.params.get("run_pid"), job.params.get("run_host")
        if pid is None:
            return False
        if host != socket.gethostname():     # another machine (a script, the API inline, an MCP server there):
            from .runstate import remote_state   # running unless its heartbeat / files show it over (runstate.py:
            return remote_state(self, job)[0] in ("alive", "stale")   # a stale one may be suspended)
        if not is_process_alive(int(pid)):
            return False
        return _job_process(self.root, job.params, int(pid))   # (that number may be another program's by now)

    def reap_stale(self) -> list[str]:
        """Jobs marked running whose process on this host is gone (crashed, killed, the machine restarted): marked
        failed, so the job list does not show them running for ever - and on another host, rows with no sign of their
        process (runstate.remote_state); a final status a run handed over (runstate.hand_over) is written instead.
        Returns their names. A process that may not write the catalog (another machine's dashboard serves it) reaps
        nothing."""
        out = []
        if not self.remote and catalogdb.write_refusal(self.root):
            return out
        for r in self.jobs().itertuples():
            if r.status == "running":
                j = self.job(int(r.id))         # read again: it may have finished since the list was read (a Select
                alive = j.status == "running" and self.is_running(j)     # job finishing meanwhile was marked failed)
                if alive:                       # its process lives (a notebook, an MCP server) but the run ended and
                    from . import runstate      # handed its status over
                    if runstate.handed_over(j) is not None and runstate.run_ended(j):
                        if runstate.take_over(self, j) is True:
                            out.append(j.name)
                        continue
                if j.status == "running" and not alive:
                    from . import runstate
                    took = runstate.take_over(self, j)  # its own process handed its final status over (refused)
                    if took is True:
                        out.append(j.name)
                    if took is not None:                # ("busy": another process claimed it, or the row moved on)
                        continue
                    tok = j.params.get("run_attempt")
                    if (tok and j.params.get("run_starting") == tok and "run_child" in j.params
                            and j.params.get("run_child") is None and j.params.get("run_device") != "cluster"
                            and j.params.get("run_host") in (None, socket.gethostname())):
                        # claimed for a start (scheduler._claim_token) by a queue that ended before the job's process
                        # existed (run_child: set_run_pid): nothing ran - queued again, not failed with the jobs queued
                        # on it. Only over that claim, still under the claimer's pid: a process it did make and could
                        # not record writes its own pid first, or finds the job queued and runs nothing.
                        try:
                            self.set_status(j, "queued", {k: v for k, v in self.summary_of(j).items()
                                                          if k not in ("error", "gpu_wait")}, _when=("running",),
                                            _run=(j.params.get("run_pid"), j.params.get("run_started")), _run_attempt=tok)
                            out.append(j.name)
                        except ValueError:
                            pass
                        continue
                    from .oomguard import explain
                    here = j.params.get("run_host") in (None, socket.gethostname())
                    oom = explain(None, j.params.get("run_oom_kills")) if here else None
                    if not here and j.params.get("run_pid") is not None:
                        _, why = runstate.remote_state(self, j)
                        err = f"lost: {why or 'no sign of its process on ' + str(j.params.get('run_host'))}"
                    else:
                        err = "the process ended without finishing (crashed or killed)" + (f" - {oom}" if oom else "")
                    summ = dict(self.summary_of(j), error=err)
                    try:                        # (only over the run read: one that ended meanwhile, a second reaper
                        self.set_status(j, "failed", summ, _when=("running",),    # that wrote first and a run started
                                        _run=(j.params.get("run_pid"), j.params.get("run_started")))   # since keep theirs)
                    except ValueError:
                        continue
                    out.append(j.name)
                    if j.params.get("run_pid") and j.params.get("run_host") in (None, socket.gethostname()):
                        try:                    # (the decoded movies its process left in /dev/shm)
                            from .movieio import sweep_shared
                            sweep_shared(pids=[j.params["run_pid"]])
                        except Exception:       # noqa: BLE001
                            pass
                elif j.status == "running" and self._never_started(j):
                    summ = dict(self.summary_of(j), error="its process never started (the job was marked running, then "
                                                          "its start failed): run it again")
                    try:                        # (only over the claim read, as above: a run that ended meanwhile, or
                        self.set_status(j, "failed", summ, _when=("running",),    # a claim made since, keeps its status)
                                        _run_attempt=j.params.get("run_attempt") or None)
                    except ValueError:
                        continue
                    out.append(j.name)
        return out

    def _never_started(self, j, after_s: float = 60.0) -> bool:
        """Marked running under this very process's pid for over after_s, yet not run here: scheduler.start marks a job
        before its process exists and gives it that process's pid at once, so this is a start that failed in between -
        unless the process exists and only recording its pid failed (scheduler.unrecorded_child: alive)."""
        p = j.params
        if p.get("run_device") == "cluster":          # submitted to a cluster under this pid: cluster.poll follows it
            return False                              # (reaped here, a cluster Extract lost its parts' results)
        if p.get("run_pid") != os.getpid() or p.get("run_host") not in (None, socket.gethostname()):
            return False
        sched = sys.modules.get(f"{__package__}.scheduler")
        here = getattr(sched, "_RUNNING_HERE", None)
        if here is None or (os.path.normcase(os.path.abspath(self.root)), j.id) in here:
            return False
        if sched.unrecorded_child(self.root, j.id) is not None:    # started, but its pid could not be recorded: the
            return False                                           # child writes its own late
        if (os.path.normcase(os.path.abspath(self.root)), j.id) in getattr(sched, "_UNQUEUED", ()):
            return True                                # made here, could not be queued (scheduler.queue_job)
        since = max(float(p.get("run_started") or 0), float(p.get("run_claimed") or 0)) or time.time()
        return time.time() - since > after_s       # (run_claimed: scheduler._claim_token - a resumed job keeps its last
        #                                            run's run_started until its start writes the new one)

    # ------------------------------------------------------------------ final jobs (publication report)
    def final_marks(self) -> dict:
        """{job id: {"note", "marked"}} of the jobs marked final (final.json in the project): the datasets / maps a
        publication reports; report.py draws the flowchart and the methods from their lineage."""
        p = os.path.join(self.root, "final.json")
        if not os.path.exists(p):
            return {}
        with open(p, encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}

    def mark_final(self, ref, final: bool = True, note: str = "") -> dict:
        job = self.job(ref)
        from . import projectfile                    # (read - change - write: one at a time, in this process and
        fj = os.path.join(self.root, "final.json")   # between processes - two marks at once kept only one)
        with projectfile._locked(fj):
            marks = self.final_marks()
            if final:
                marks[job.id] = dict(note=note, marked=time.time())
            else:
                marks.pop(job.id, None)
            _atomic(fj, lambda t: _write_text(t, json.dumps({str(k): v for k, v in sorted(marks.items())}, indent=1)))
        from . import audit
        audit.record(self, "job.marked_final", job, final=bool(final), note=note)
        return marks

    def _not_running(self, job: Job, what: str):
        p = job.params or {}
        if (job.status == "failed" and p.get("run_device") == "cluster" and p.get("cluster_id")
                and p.get("cluster_state") in ("pending", "running") and not self.remote):    # (cluster.unsettled)
            raise ValueError(f"{job.name} was marked failed while its cluster job {p.get('cluster_id')} was not over: "
                             f"it may still run there and write into its folder, so it is followed again (a few seconds;"
                             f" Stop cancels it there): it cannot be {what} now")
        if (p.get("run_device") == "cluster" and int(p.get("cluster_head") or -1) == job.id and job.status != "running"
                and not self.remote):          # (finished before the rest of its cluster job: cluster.ingest early)
            for o in p.get("cluster_chain") or []:
                try:
                    m = self.job(int(o))
                except (KeyError, ValueError, TypeError):
                    continue
                if m.id != job.id and m.status == "running" and (m.params or {}).get("cluster_head") == job.id:
                    raise ValueError(f"{job.name} holds the cluster folder of its cluster job, where {m.name} still runs:"
                                     f" it cannot be {what} until that has ended")
        if self.is_running(job):
            own = job.params.get("made_by")
            by = f" (made by {self.job(int(own)).name}, which is still running: stop that)" \
                if own is not None and int(own) != job.id and job.status != "running" else ""
            raise ValueError(f"{job.name} is running{by}: it cannot be {what} now")
        if job.status != "running" and self._process_lives(job):
            pid = job.params.get("run_pid")
            others = self._sharing_process(job)
            if others:                        # a shared Live / movie chain process: as long as they run, not ~15 s
                raise ValueError(f"{job.name} is {job.status}, but the process it ran in (pid {pid}) still runs "
                                 f"{', '.join(others)} of this project and may still write into its folder: it cannot "
                                 f"be {what} while {'that job runs' if len(others) == 1 else 'those jobs run'} (stop "
                                 f"{'it' if len(others) == 1 else 'them'}, or wait until "
                                 f"{'it ends' if len(others) == 1 else 'they end'})")
            raise ValueError(f"{job.name} is {job.status}, but the process it ran in (pid {pid}) is still ending and "
                             f"may still write into its folder (a stopped job's process ends within ~15 s): it cannot "
                             f"be {what} until that process has ended")

    def _sharing_process(self, job: Job) -> list[str]:
        """The other jobs of this project marked running in the process this job ran in (a movie chain's or a Live
        session's process runs several): their names."""
        p = job.params or {}
        out = []
        for r in self.jobs().itertuples():
            if r.status != "running" or int(r.id) == job.id:
                continue
            try:
                o = self.job(int(r.id))
            except KeyError:
                continue
            if o.params.get("run_pid") == p.get("run_pid") and o.params.get("run_host") == p.get("run_host"):
                out.append(o.name)
        return out

    def _process_lives(self, job: Job) -> bool:
        """The job is not marked running, but the job process it ran in (scheduler.start's `python -m
        celeris.scheduler <this project>`, on this host) is still alive: stopped and still ending (SIGTERM, SIGKILL
        after 15 s), reaped as failed while it lives, or a movie chain's process running its other jobs. delete_job /
        clear_run / rename / purge refuse then: they move or delete the folder it may still write into. A
        process recorded with its start (run_proc) must still be that process (pid reuse); jobs run
        inside a dashboard / MCP / script process are never counted (not a job process)."""
        p = job.params or {}
        pid = p.get("run_pid")
        if pid is None or p.get("run_device") == "cluster" or p.get("run_host") != socket.gethostname():
            return False
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return False
        if pid == os.getpid():                   # its pid never recorded: the child start() made
            sched = sys.modules.get(f"{__package__}.scheduler")
            return sched is not None and sched.unrecorded_child(self.root, job.id) is not None
        if not is_process_alive(pid):
            return False
        rec = p.get("run_proc")
        if isinstance(rec, dict) and str(rec.get("pid")) == str(pid) and rec.get("start") is not None:
            now = catalogdb._proc_start(pid)
            if now is not None and now != rec["start"]:
                return False
        from .scheduler import _job_process_alive
        return _job_process_alive(self, p)

    def write_summary(self, job: Job, summary: dict, audited: bool = True):
        """summary.json, then the catalog row's `updated` (after the file: the dashboard's job list reads a summary
        again only when its row changed, webapp._summaries). A finished job's summary changed afterwards is a change of
        record (audit trail: job.summary_changed, with the keys that changed; its checksum row follows) unless audited
        is False (set_status: its own entry covers it)."""
        p = os.path.join(job.path, "summary.json")
        if job.status == "finished":                 # (a warning added after the run, e.g. autoselect.add_warning: the
            from .review import REVIEW_TYPES, with_review       # review state follows it)
            if job.type in REVIEW_TYPES:
                summary = with_review(job.type, summary)
        old = self._summary_file(p) if audited and job.status == "finished" and not self.remote else None
        _atomic(p, lambda t: _write_text(t, json.dumps(summary, indent=1, default=str)))
        _summaries_kept().get(self.db_path, {}).pop(p, None)
        try:                                     # (a hint for the dashboard - running jobs' summaries are read anyway,
            with self._db() as c:                # others at its sweep: a catalog busy past BUSY_S skips it, never
                c.execute("UPDATE jobs SET updated=? WHERE id=?", (time.time(), job.id))     # fails the job's loop)
        except sqlite3.OperationalError as e:
            if not catalogdb.busy(e):
                raise
            print(f"[project] {job.name}: summary.json written, its catalog row not marked updated ({e}: catalog busy "
                  f"for {catalogdb.BUSY_S:.0f} s)", file=sys.stderr, flush=True)
        except catalogdb.CatalogRefused as e:    # (only a hint: another machine's dashboard serves the catalog, and
            print(f"[project] {job.name}: summary.json written, its catalog row not marked updated ({e})",   # reads
                  file=sys.stderr, flush=True)                                       # running jobs' summaries anyway)
        if job.status == "finished" and not self.remote:     # a finished job's summary written again by Celeris: its
            try:                                             # checksum row follows (a change by hand stays a mismatch)
                from . import audit, integrity
                integrity.refresh(self, job, p)
                if old is not None:
                    new = json.loads(json.dumps(summary, default=str))
                    keys = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
                    if keys:
                        audit.record(self, "job.summary_changed", job, keys=keys)
            except Exception:                                # noqa: BLE001 - the summary is written
                pass

    def summary_of(self, ref) -> dict:
        """A job's summary.json ({} without one). Inside batch() each file is read once (a copy each call): this
        thread's later writes through write_summary / set_status read it again, another process's are seen at the
        next batch."""
        p = os.path.join(self.job(ref).path, "summary.json")
        cache = _summaries_kept().get(self.db_path)
        if cache is None:
            return self._summary_file(p)
        if p not in cache:
            cache[p] = self._summary_file(p)
        return copy.deepcopy(cache[p])

    @staticmethod
    def _summary_file(p: str) -> dict:
        if not os.path.exists(p):
            return {}
        for attempt in range(4):                 # a file replaced on another machine, read through a network mount
            try:                                 # (sshfs): its cached size for the path may cut the new file short
                with pathmap.opened(p) as f:                       # for up to ~1 s (attr_timeout) - read it again
                    return json.load(f)
            except json.JSONDecodeError:
                if attempt == 3:
                    raise
                time.sleep(0.5)

    def _input_names(self, job: Job) -> dict:
        """{input id: its job's name} from one query (a look-up, and outside batch() a catalog connection, per input
        before: at every status change and parameter write of a job)."""
        ids = list(job.inputs)
        if not ids:
            return {}
        if not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in ids):
            return {i: self.job(i).name for i in ids}
        want, names = sorted({int(i) for i in ids}), {}
        with self._db() as c:                        # (500 at a time: SQLite's limit of values in one statement)
            for k in range(0, len(want), 500):
                part = want[k:k + 500]
                names.update(c.execute(f"SELECT id, name FROM jobs WHERE id IN ({','.join('?' * len(part))})",
                                       part).fetchall())
        for i in ids:
            if int(i) not in names:
                raise KeyError(f"no job {i!r}")
        return {i: names[int(i)] for i in ids}

    def _write_job_json(self, job: Job):
        d = dict(id=job.id, type=job.type, name=job.name, label=job.label, status=job.status,
                 inputs=self._input_names(job), params=job.params, data=self.rel(job.data_path),
                 celeris=_version(), updated=time.time())
        _atomic(os.path.join(job.path, "job.json"), lambda t: _write_text(t, json.dumps(d, indent=1, default=str)))

    def write_index(self):
        """JOBS.md: one line per job, readable without any tool (not from a cluster node's copy of the catalog: the
        dashboard's machine writes it when it takes the job's results in)."""
        if self.remote:
            return
        from .jobspec import key_of
        try:
            from .jobs import registry
            reg = registry()
        except ImportError:                              # no torch: the movie jobs' key numbers only
            reg = {}
        rows = ["| job | status | inputs | key numbers |", "|---|---|---|---|"]
        for r in self.jobs().itertuples():             # (summaries by folder: no catalog lookup per job)
            key = key_of(r.type, _index_summary(os.path.join(self.root, "jobs", r.name, "summary.json")),
                         reg).replace("|", "/")
            ins = ", ".join(f"{i:03d}" for i in json.loads(r.inputs))
            rows.append(f"| {r.name} | {r.status} | {ins} | {key} |")
        try:                                           # a listing for people: never the reason a status change fails
            _atomic(os.path.join(self.root, "JOBS.md"), lambda t: _write_text(t, "\n".join(rows) + "\n"))
        except OSError as e:
            print(f"[project] JOBS.md not written ({type(e).__name__}: {e}); the catalog has the jobs", file=sys.stderr)

    def lineage(self, ref) -> list[str]:
        """The job and every job it was made from (folder names), nearest first."""
        with self.batch():
            return [job.name for job in self._lineage_jobs(self.job(ref))]

    def _lineage_jobs(self, start: Job) -> Iterator:
        """Breadth first in input order. Shared inputs need only one catalog read."""
        yield start
        seen = {start.id}
        todo = deque(start.inputs)
        while todo:
            number = todo.popleft()
            if number in seen:
                continue
            seen.add(number)
            job = self.job(number)
            yield job
            todo.extend(job.inputs)

    def _nearest_input(self, start: Job, types: tuple | tuple[str, str, str, str]) -> Job | None:
        return next((job for job in self._lineage_jobs(start) if job.type in types), None)

    def motion_job(self, ref) -> Job | None:
        """The MotionCtf job whose micrographs a job shows: itself, a micrograph set job's own (SET_JOBS, params
        micrographs - its lineage may hold another, a picks job a Micrograph subset counted), else ancestor()."""
        j = self.job(ref)
        if j.type == "MotionCtf":
            return j
        if j.type in SET_JOBS and j.params.get("micrographs") not in (None, "", 0):
            try:
                return self.job(int(j.params["micrographs"]))
            except (KeyError, ValueError, LookupError):
                return None
        return self.ancestor(j, "MotionCtf")

    def ancestor(self, ref, type) -> Job | None:
        """The nearest job of this type (or of one of these types) the job descends from (or the job itself), looked
        for along the particles' own chain first (_along_particles): a job on it; particle jobs (any of PARTICLE_JOBS
        asked for) nowhere else (None once the chain's extraction holds none); movie-chain types (MOVIE_CHAIN_JOBS) in
        the history of the extraction the chain ends at (its picks, then its micrographs, then its other inputs:
        _from_extraction). Breadth-first through every input, a reference map's lineage reached another chain's
        extraction, Pick, MotionCtf or Import first. Other types (a Class2D behind a reference map), movie-chain types
        not found there and jobs off any particle chain are looked for breadth-first, as before."""
        types = (type,) if isinstance(type, str) else tuple(type)
        with self.batch():
            j, end = self._along_particles(ref, types)
            if j is not None:
                return j
            if end is not None and any(t in PARTICLE_JOBS for t in types):
                return None             # (the chain's extraction holds none: a picker's history - a DeepPick's positives -
                                        # is no history of these images)
            if end is not None and all(t in MOVIE_CHAIN_JOBS for t in types):
                j = self._from_extraction(end, types)
                if j is not None:
                    return j
            return self._nearest_input(self.job(ref), types)

    def _from_extraction(self, ex, types) -> Job | None:
        """The nearest job of these types in an extraction's history: its picks job's lineage, then its micrographs
        job's, then its own (inputs such as the alignment a re-centred extraction took its centres from)."""
        p = ex.params or {}
        for r in (p.get("picks"), p.get("micrographs")):
            if r in (None, "", 0) or isinstance(r, (list, tuple, dict, bool)):
                continue
            try:
                start = self.job(r)
            except (KeyError, ValueError, TypeError):
                continue
            j = self._nearest_input(start, types)
            if j is not None:
                return j
        return self._nearest_input(ex, types)

    def _along_particles(self, ref, types) -> tuple:
        """(the nearest job of these types on a job's particle chain, the Extract job the chain ended at): a Select /
        ParticleSets -> its source, an InitialModel on a Select -> that Select, any other job -> the job its particles
        come from (its spec's particles_from, as jobinputs.images_of), each step a job in the lineage of the job before
        (a CtfRefine / Polish made on a Select names the extraction, an input of its inputs). (None, None) when the
        chain breaks before an extraction: the caller then looks breadth-first, as before. Breadth-first through every
        input, a Select of a HeteroRefine class found another extraction's CtfRefine first - reached through the inputs
        of a reference map of the classification's poses job, it was nearer than the extraction behind several 2D
        rounds - and the Select then had no particles."""
        from .jobinputs import PARTICLES_FROM
        reg = _particles_from()
        images = any(t in PARTICLE_JOBS for t in types)
        j, seen = self.job(ref), set()
        while j.id not in seen:
            if j.type in types:
                return j, None
            seen.add(j.id)
            p = j.params or {}
            if j.type in ("Select", "ParticleSets"):
                key = "source"
            elif (j.type == "InitialModel" or j.type in ("CtfRefine", "Polish") and not images) \
                    and p.get("select") not in (None, "", 0) and not isinstance(p.get("select"), (list, tuple, dict, bool)):
                key = "select"          # (a CtfRefine / Polish on a Select names the extraction too: its Select and
                                        # classes through the Select; the images it used are its particles)
            else:
                key = reg.get(j.type) or PARTICLES_FROM.get(j.type, "particles")
            nxt = p.get(key)
            if nxt in (None, "", 0) or isinstance(nxt, (list, tuple, dict, bool)):
                return (None, j) if j.type == "Extract" else (None, None)    # (an extraction: the chain's end)
            try:
                nj = self.job(nxt)
            except (KeyError, ValueError, TypeError):
                return None, None
            if nj.id not in j.inputs and nj.name not in self.lineage(j):   # (a parameter off the job's lineage)
                return None, None
            j = nj
        return None, None

    def aligned_particles(self, ref) -> Job:
        """The particle job (Extract / Polish) whose box centres an alignment job's shifts are relative to: a
        Refine3D / HeteroRefine / Class3D / Modes3D / ModeMaps job's particles, or the extraction a
        Class2D (or the Class2D of an InitialModel) was run on."""
        job = self.job(ref)
        if job.type in ("Subtract", "SubParticles"):    # its poses are relative to its own (re-centred) boxes
            return job
        if job.type == "VolumeTools" and job.params.get("aligned_to") not in (None, "", 0):   # poses moved with
            return self.job(job.params["aligned_to"])                                        # its map (move_poses)
        if job.type == "SubtomoRefine":             # (a CLASS_JOB of 3D subtomograms: no particle images behind it)
            raise ValueError(f"{job.name} has no particle alignments")
        if job.type == "StatePathway" and job.params.get("particles") in (None, "", 0):   # (its poses are its latent
            return self.aligned_particles(job.params["latent"])                          # job's, in that job's frame)
        if job.type in ("Refine3D", "LocalRefine", "SymExpand", "Modes3D", "ImportParticles", "Reconstruct", "Sieve", *CLASS_JOBS):
            src = self.job(job.params["particles"])
            return src if src.type in PARTICLE_JOBS else self.ancestor(src, PARTICLE_JOBS)
        if job.type == "InitialModel":
            job = self.job(job.params["class2d"])
            if job.type != "Class2D":               # start "particles" (no 2D run): the particles of its input
                return job if job.type in PARTICLE_JOBS else self.ancestor(job, PARTICLE_JOBS)
        if job.type != "Class2D":
            raise ValueError(f"{job.name} has no particle alignments")
        src = self.job(job.params["particles"])
        return src if src.type in PARTICLE_JOBS else self.ancestor(src, PARTICLE_JOBS)

    def dependents(self, ref) -> list[str]:
        i = self.job(ref).id
        return [r.name for r in self.jobs().itertuples() if i in json.loads(r.inputs)]

    def descendants(self, ref) -> list[str]:
        """Every job made from this one, directly or further down (folder names, in the order they were made; deleted
        jobs left out). One catalog read."""
        i = self.job(ref).id
        kids: dict = {}
        names = {}
        for r in self.jobs().itertuples():
            names[int(r.id)] = r.name
            for p in json.loads(r.inputs):
                kids.setdefault(int(p), []).append(int(r.id))
        seen, todo = set(), [i]
        while todo:
            for k in kids.get(todo.pop(), []):
                if k not in seen and k != i:
                    seen.add(k)
                    todo.append(k)
        return [names[k] for k in sorted(seen)]

    def delete_tree(self, ref, confirm: int | None = None) -> list[str]:
        """A job and every job made from it (descendants) to Trash/ in one action, the last made first, each as
        delete_job does it (folder, data, catalog rows, map catalog rows). Refused before anything moves when one of
        them runs (or its maker runs: _not_running); queued / waiting ones are cancelled first so the queue cannot
        start them meanwhile. confirm: the number of jobs the caller showed the user (job + descendants) - a tree that
        grew since is refused. Returns the Trash folders."""
        job = self.job(ref)
        tree = [job] + [self.job(n) for n in self.descendants(job)]
        if confirm is not None and int(confirm) != len(tree):
            raise ValueError(f"{job.name} and the jobs after it are {len(tree)} jobs now, not {int(confirm)}: "
                             "look at the list again")
        for j in tree:
            self._not_running(j, "deleted")
            self._stop_settled(j, "deleted")         # (before anything moves, as the checks beside it)
            if why := self._live_stage_use(j):       # (before anything moves: not half a tree in the Trash)
                raise ValueError(why)
        with self._db() as c:                        # one statement: a queue pass cannot claim one of them after it
            ids = [j.id for j in tree]
            c.execute(f"UPDATE jobs SET status='cancelled', updated=? WHERE status IN ('queued', 'waiting') AND id IN "
                      f"({','.join('?' * len(ids))})", (time.time(), *ids))
        tree = [self.job(j.id) for j in tree]
        for j in tree:                               # (claimed by a queue just before the cancel: refused, nothing moved)
            self._not_running(j, "deleted")
        from . import audit
        audit.record(self, "job.tree_deleted", job, jobs=[j.name for j in tree], n=len(tree), confirmed=confirm)
        return [self.delete_job(j, force=True) for j in sorted(tree, key=lambda x: -x.id)]

    def _live_stage_use(self, job) -> str | None:
        """Why job cannot be deleted while the Live session uses it: the job of a stage that runs (its card would ask
        for a job mid-collection, the stage's later jobs cut from a job in the Trash). Read from live.json alone."""
        p = os.path.join(self.root, "live.json")
        st = None
        for f in (p, p + ".prev") if os.path.exists(p) else ():   # (a damaged live.json: the copy the session goes on
                                                                   # from; none: no session, whatever a .prev says)
            try:
                with open(f, encoding="utf-8") as fh:
                    st = (json.load(fh) or {}).get("stages") or {}
                break
            except (OSError, ValueError, AttributeError):
                continue
        if not isinstance(st, dict):
            return None
        for k, s in st.items():
            if isinstance(s, dict) and s.get("job") == job.id and s.get("state") == "running":
                return (f"{job.name} is the job of the Live session's {k} stage, which runs: stop that stage (or give "
                        "it another job) on the Live page first")
        return None

    def _stop_settled(self, job: Job, what: str):
        """A job stopped while it was being submitted to a cluster, whose cluster job is still looked for: what the
        cluster holds of it is cancelled now; ValueError while that is not settled (deleted, the search ended with
        the row and a job found later ran on, into a folder in the Trash)."""
        from .cluster import need_ack, settle_stop, submission_unsettled
        if what == "cleared":                         # (its last run moved away to run it again: Restart, new settings)
            need_ack(self, job)
        if submission_unsettled(self, job) is None:
            return
        try:
            settle_stop(self, job, log=lambda *a: None)
        except ValueError as e:
            raise ValueError(f"{e} ({job.name} is not {what} before that)") from None

    def delete_job(self, ref, force: bool = False) -> str:
        """Move a job (folder and data) to Trash/. Refuses if other jobs used it, unless force (delete_tree moves a
        job with every job made from it)."""
        job = self.job(ref)
        if job.status == "deleted":                   # (a second click / tab: an empty Trash entry, a second record)
            raise ValueError(f"{job.name} is deleted already")
        self._not_running(job, "deleted")
        if why := self._live_stage_use(job):
            raise ValueError(why)
        self._stop_settled(job, "deleted")
        self._clearing_seen(job, "deleted")           # (a Restart moving its last run: not deleted under it)
        deps = self.dependents(job)
        if job.type == "MotionCtf":                   # (force too: a CTF refit reads this job's micrograph files; a
            from .ctfrefit import read_by             # delete_tree deletes the refits first, so they are gone here)
            if why := read_by(self, job, "deleted"):
                raise ValueError(why)
        if deps and not force:
            raise ValueError(f"{job.name} is an input of {', '.join(deps)} (delete it with the jobs after it, or "
                             "force: only it)")
        if job.status in ("queued", "waiting"):
            # out of the queue first, in one statement (as delete_tree): a queue pass (this dashboard's thread, another
            # dashboard) claimed it while its folder was being moved and started it in the Trash
            with self._db() as c:
                n = c.execute("UPDATE jobs SET status='cancelled', updated=? WHERE id=? AND status=?",
                              (time.time(), job.id, job.status)).rowcount
            job = self.job(job.id)
            if not n:
                self._not_running(job, "deleted")
        # reserved as a clear / Restart reserves (one protocol): a clear starting after this check moved the data
        # folder to a Trash entry of its own while this moved the job folder; the reservation goes with the row's
        # delete, or is released when the delete is undone
        mark = self._reserve_clearing(job, "deleted")
        dst = os.path.join(self.root, "Trash", job.name)
        k = 1
        while os.path.lexists(dst):                   # deleted before (a folder a dying process wrote again): keep both
            k += 1                                    # (lexists: a dangling link there is taken too)
            dst = os.path.join(self.root, "Trash", f"{job.name}_{k}")
        moved, copies = [], []                        # (copies: _move_whole across file systems - their sources go
        try:                                      # after the commit) (the moves inside the undo too: a data folder that cannot
            # move - no write permission in data/, a full disk - left the job folder in the Trash)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.islink(job.path):
                # a job folder linked to another disk: the link goes into a real Trash folder, as clear_run's - moved as
                # Trash/<name> itself, the data folder moved next "into" it would go through the link into its target
                os.makedirs(dst)
                if _move_whole(job.path, os.path.join(dst, "job")):
                    moved.append((os.path.join(dst, "job"), job.path))
                else:
                    copies.append((os.path.join(dst, "job"), job.path))
            elif os.path.isdir(job.path):
                if _move_whole(job.path, dst):
                    moved.append((dst, job.path))
                else:
                    copies.append((dst, job.path))
            else:
                os.makedirs(dst)
            if os.path.isdir(job.data_path):
                if _move_whole(job.data_path, os.path.join(dst, "data")):
                    moved.insert(0, (os.path.join(dst, "data"), job.data_path))
                else:
                    copies.insert(0, (os.path.join(dst, "data"), job.data_path))
            with self._db() as c:
                # only over the status the checks saw: a job resumed / queued by another request while its folders
                # moved is not marked deleted over that (its folders go back below)
                if not c.execute("UPDATE jobs SET status='deleted', params=json_remove(params, '$.clearing'), "
                                 "updated=? WHERE id=? AND status=? AND json_extract(params, '$.clearing.id')=?",
                                 (time.time(), job.id, job.status, mark)).rowcount:
                    now = c.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()
                    raise ValueError(f"{job.name} changed while it was being deleted (now {now[0] if now else '?'}): "
                                     f"not deleted")
                for t in ("micrographs", "picks", "chunks"):
                    c.execute(f"DELETE FROM {t} WHERE job_id=?", (job.id,))
                from . import audit, integrity, mapcatalog
                mapcatalog.drop_job(self, job.id, c)
                integrity.mark_job(self, job.id, "trashed", f"moved to {self.rel(dst)}", c)
                audit.append(c, "job.deleted", job.id, dict(name=job.name, type=job.type, status_before=job.status,
                                                            trash=self.rel(dst), forced=bool(force), used_by=deps),
                             remote=self.remote)
        except BaseException:
            # the catalog refused (busy past BUSY_S, a full disk): the folders go back, or the Trash would hold a job
            # the catalog still lists - and Empty Trash deletes "deleted jobs"
            for a, b in moved:
                try:
                    shutil.move(a, b)
                except OSError:
                    pass
            for a, _ in copies:                       # (copies: the originals never moved)
                try:
                    _remove_tree(a)
                except OSError:
                    pass
            try:
                os.rmdir(dst)                         # (the Trash folder made for it, when empty again)
            except OSError:
                pass
            self._release_clearing(job.id, mark)
            raise
        _drop_sources(copies, job.name)
        from .clearing import note_link               # a folder linked to another disk: freed when the Trash is
        for q in (dst, os.path.join(dst, "job"), os.path.join(dst, "data")):   # emptied, if still ours (marked
            note_link(self, q, job)                   # once the catalog says deleted)
        self.write_index()
        return dst

    def clear_run(self, ref, reason: str = "restart in place", reserved: str | None = None) -> str:
        """What a stopped or failed run of a job wrote - its folder, data, catalog rows (micrographs / picks / chunks),
        map catalog rows, summary - moved to Trash/<name>_runK, so the same job (number, inputs, settings, place in the
        flow) can run again from the start (scheduler.restart_in_place). job.json stays. Returns the Trash folder."""
        job = self.job(ref)
        self._not_running(job, "cleared")
        self._stop_settled(job, "cleared")            # (a cluster stop still looked for, or not confirmed: not yet)
        if job.status in ("queued", "waiting"):       # (a second Restart that read it stopped: the first has queued
            raise ValueError(f"{job.name} is {job.status}: its last run is not cleared under the queue")   # it)
        if job.type == "MotionCtf":                   # its data folder holds the micrographs CTF refits read in place
            from .ctfrefit import read_by
            if why := read_by(self, job, "cleared for a new run"):
                raise ValueError(why)
        if reserved is not None:                      # the caller's reservation (Project.reserve: a Restart, Change
            if (job.params.get("clearing") or {}).get("id") != reserved:    # settings) - held, it keeps it after
                raise ValueError(f"{job.name} is not reserved by this request: not cleared")
            return self._clear_run(job, reason)
        with self.reserve(job, "cleared"):            # (no second clear, no delete, while its folders move)
            return self._clear_run(job, reason)

    @contextmanager
    def reserve(self, ref, what: str = "changed"):
        """The job reserved for one transition (params `clearing`: pid, host, time, what): its last run cleared and its
        new settings / queueing (Restart, Change settings, an edit with new inputs, a restore), or its delete. Set in one
        statement over the status read and no live reservation; a second reservation meanwhile - another request,
        tab or process - is refused until this one is released at the end, also when the transition is undone. Yields
        the reservation's token (text: a time read back through SQLite's JSON could differ in its last digit, and the
        compare failed for good), which the holder passes on (clear_run(reserved=)) (a
        clear_run that reserved only its own moves let a Restart clear, queue and start the job between a Change
        settings' clear and its queueing, which then wrote queued over the run)."""
        job = self.job(ref)
        t = self._reserve_clearing(job, what)
        try:
            yield t
        finally:
            self._release_clearing(job.id, t)

    def _release_clearing(self, job_id: int, token: str):
        try:
            now = self.job(job_id)                # job.json first, while the reservation still holds the job: written
            if (now.params.get("clearing") or {}).get("id") == token and os.path.isdir(now.path) \
                    and now.status != "deleted":  # after the release, a delete in between had its folder moved and
                now.params.pop("clearing", None)  # this write made it again
                self._write_job_json(now)
        except Exception as e:                    # noqa: BLE001 - job.json is a copy; the catalog's release still runs
            print(f"[project] job {job_id}: job.json not written at the end of its reservation ({e!r})", flush=True)
        try:                                      # (whatever the job.json write did: a full disk there left the
            with self._db() as c:                 # token for an hour) (only its own: a
                c.execute("UPDATE jobs SET params=json_remove(params, '$.clearing') WHERE id=? AND "   # stale one
                          "json_extract(params, '$.clearing.id')=?", (job_id, token))  # taken over since stays)
        except Exception as e:                    # noqa: BLE001 - a reservation left is stale once this process ends
            print(f"[project] job {job_id}: its reservation was not removed ({e!r})", flush=True)

    def _clearing_seen(self, job: Job, what: str) -> str:
        """The `clearing` reservation the job's row holds, as its token to compare in the catalog: "" for none or a stale
        one (its process gone from this host, or older than CLEARING_STALE_S); ValueError while a live one holds it."""
        m = (job.params or {}).get("clearing")
        if not isinstance(m, dict):
            return ""
        t = float(m.get("t") or 0)
        gone = m.get("host") == socket.gethostname() and not is_process_alive(int(m.get("pid") or 0))
        if gone or time.time() - t > CLEARING_STALE_S:
            return str(m.get("id") or "")
        doing = m.get("what") or "cleared for a new run"
        raise ValueError(f"{job.name} is being {doing} (process {m.get('pid')}): not {what} meanwhile")

    def _reserve_clearing(self, job: Job, what: str = "cleared") -> str:
        """Mark the job as reserved, in one statement over the status and reservation read: a second reservation (a
        clear, a delete, a settings change) meanwhile is refused. Returns its token
        (text, compared as text in the catalog; t is only its age)."""
        seen = self._clearing_seen(job, what)
        token = uuid.uuid4().hex
        mark = dict(pid=os.getpid(), host=socket.gethostname(), t=time.time(), what=what, id=token)
        with self._db() as c:
            n = c.execute("UPDATE jobs SET params=json_set(params, '$.clearing', json(?)), updated=? WHERE id=? AND "
                          "status=? AND COALESCE(json_extract(params, '$.clearing.id'), '')=?",
                          (json.dumps(mark), time.time(), job.id, job.status, seen)).rowcount
        if not n:
            now = self.job(job.id)
            self._clearing_seen(now, what)
            raise ValueError(f"{job.name} changed meanwhile (now {now.status}): not {what}")
        return token

    def _clear_run(self, job: Job, reason: str) -> str:
        k = 1
        while os.path.exists(dst := os.path.join(self.root, "Trash", f"{job.name}_run{k}")):
            k += 1
        os.makedirs(dst)
        moved, copies, dropping = [], [], []          # (copies: across file systems, as delete_job's)
        try:
            if os.path.isdir(job.path):
                if _move_whole(job.path, os.path.join(dst, "job")):
                    moved.append((os.path.join(dst, "job"), job.path))
                else:
                    copies.append((os.path.join(dst, "job"), job.path))
            if os.path.lexists(job.data_path) and os.path.isdir(job.data_path):
                if _move_whole(job.data_path, os.path.join(dst, "data")):
                    moved.insert(0, (os.path.join(dst, "data"), job.data_path))
                else:
                    copies.insert(0, (os.path.join(dst, "data"), job.data_path))
            for _, src in copies:                     # a copy's original removed before the catalog is cleared: one that
                dropping.append(src)                  # cannot go (an undeletable folder) stops the clear here, and the
                _remove_tree(src)                     # copy puts it back whole
            with self._db() as c:
                kept = {}                             # the rows, kept beside the run (restore_run puts them back)
                for t in ("micrographs", "picks", "chunks"):
                    cur = c.execute(f"SELECT * FROM {t} WHERE job_id=?", (job.id,))
                    cols = [d[0] for d in cur.description]
                    kept[t] = dict(columns=cols, rows=[list(r) for r in cur.fetchall()])
                tmp = os.path.join(dst, RUN_ROWS + f".tmp{os.getpid()}")
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(dict(job_id=job.id, tables=kept), fh)
                pathmap.replace(tmp, os.path.join(dst, RUN_ROWS))
                for t in ("micrographs", "picks", "chunks"):
                    c.execute(f"DELETE FROM {t} WHERE job_id=?", (job.id,))
                from . import audit, integrity, mapcatalog
                mapcatalog.drop_job(self, job.id, c)
                integrity.mark_job(self, job.id, "trashed", f"run cleared to {self.rel(dst)}", c)
                audit.append(c, "job.run_cleared", job.id, dict(status_before=job.status, trash=self.rel(dst), reason=reason),
                             remote=self.remote)
        except BaseException:
            # the catalog refused (busy past BUSY_S, a full disk) or a move failed: the folders go back, as delete_job's
            # do - the job kept its rows and status, so it must keep its folder, summary and data too
            back = True
            for a, b in moved:
                try:
                    if not os.path.lexists(b):
                        shutil.move(a, b)
                    else:
                        back = False
                except OSError:
                    back = False
            for a, b in copies:                       # (an original removed, wholly or in part: back from its copy)
                if b in dropping:
                    try:
                        _put_back(a, b)
                    except OSError:
                        back = False
            if back:                                  # (only the rows' copy is left there; a folder not put back stays)
                shutil.rmtree(dst, ignore_errors=True)
            raise
        from .clearing import note_link
        for q in (os.path.join(dst, "job"), os.path.join(dst, "data")):
            note_link(self, q, job)
        os.makedirs(job.path, exist_ok=True)
        from . import lastiter                        # a stopped run's last iteration stays beside the new run until
        lastiter.carry(os.path.join(dst, "data"), job)    # that run keeps its own (restore_run removes the copy)
        now = self.job(job.id)                        # (its run's keys out, nothing else written: the row as read at
        gone = [k for k in now.params if k in ("run_started", "run_finished", "ended_at", "run_gpus", "run_device", "run_env")   # the start
                or k.startswith("cluster_")]                                              # would undo others' writes)
        if gone:
            with self._db() as c:
                c.execute(f"UPDATE jobs SET params=json_remove(params, {', '.join('?' * len(gone))}), updated=? "
                          f"WHERE id=?", (*[f"$.{k}" for k in gone], time.time(), job.id))
            now = self.job(job.id)
        self._write_job_json(now)                     # (job.json in the new folder)
        self.write_summary(now, {})
        return dst

    def restore_run(self, ref, src: str, reason: str = "restored") -> None:
        """Put a run that clear_run moved to src (Trash/<name>_runK) back as the job's run: its folder, data and
        catalog rows (RUN_ROWS). The job's present folder must hold no run (clear_run's job.json / summary.json only):
        call clear_run first. Run parameters (run_started, ...) come back from the run's job.json."""
        job = self.job(ref)
        self._not_running(job, "restored")
        rows_f = os.path.join(src, RUN_ROWS)
        with open(rows_f, encoding="utf-8") as fh:
            kept = json.load(fh)
        if int(kept.get("job_id", job.id)) != job.id:
            raise ValueError(f"{self.rel(src)} is a run of job {kept.get('job_id')}, not of {job.name}")
        fresh = None
        if os.path.isdir(job.path) and not os.path.islink(job.path):
            extra = set(os.listdir(job.path)) - {"job.json", "summary.json", ".index"}   # (.index: particleindex)
            if extra:
                raise ValueError(f"{job.name}'s folder holds a run ({', '.join(sorted(extra)[:3])}): not replaced")
            fresh = os.path.join(src, f"fresh.tmp{os.getpid()}_{threading.get_ident()}")
        from . import lastiter
        carried = None                                # (clear_run's copy of an older run's last iteration: put aside,
        if lastiter.only_carried(job):                # back if the restore fails; the run restored has its own)
            carried = f"{os.path.normpath(job.data_path)}.carried.tmp{os.getpid()}_{threading.get_ident()}"   # (beside
            # it: a rename on the same file system, nothing half moved)
        elif os.path.lexists(job.data_path):
            raise ValueError(f"{job.name}'s data folder holds a run: not replaced")
        old = {}
        if os.path.isdir(os.path.join(src, "job")):
            try:
                with open(os.path.join(src, "job", "job.json"), encoding="utf-8") as fh:
                    old = json.load(fh).get("params") or {}
            except (OSError, ValueError):
                old = {}
        # the fresh folder is put aside, not removed, until the catalog has the rows again: a move or a catalog write
        # that fails puts every folder back where it was (the run stays in the Trash, whole, to be restored again) -
        # before, the job kept the run's folders without its rows and no later restore could run
        moved = []
        try:
            if carried is not None:
                os.rename(job.data_path, carried)
                moved.append((carried, job.data_path))
            if fresh is not None:
                os.rename(job.path, fresh)
                moved.append((fresh, job.path))
            if os.path.isdir(os.path.join(src, "job")):
                shutil.move(os.path.join(src, "job"), job.path)
                moved.insert(0, (job.path, os.path.join(src, "job")))
            elif not os.path.isdir(job.path):
                os.makedirs(job.path)
                moved.insert(0, (job.path, None))     # (made here: removed again before the fresh one goes back)
            if os.path.lexists(os.path.join(src, "data")):
                shutil.move(os.path.join(src, "data"), job.data_path)
                moved.insert(0, (job.data_path, os.path.join(src, "data")))
            with self._db() as c:
                for t, v in (kept.get("tables") or {}).items():
                    if t not in ("micrographs", "picks", "chunks") or not v.get("rows"):
                        continue
                    cols = [x for x in v["columns"] if re.fullmatch(r"[a-z_]+", x)]
                    ix = [v["columns"].index(x) for x in cols]
                    c.executemany(f"INSERT OR REPLACE INTO {t} ({', '.join(cols)}) VALUES "
                                  f"({', '.join('?' * len(cols))})", [[r[i] for i in ix] for r in v["rows"]])
                c.execute("UPDATE files SET status=CASE WHEN sha256 IS NULL THEN 'pending' ELSE 'done' END, note=? "
                          "WHERE job_id=? AND role='output' AND status='trashed'", (reason, job.id))
                from . import audit
                audit.append(c, "job.run_restored", job.id, dict(trash=self.rel(src), reason=reason),
                             remote=self.remote)
        except BaseException:
            for a, b in moved:
                try:
                    if b is None:
                        os.rmdir(a)
                    elif os.path.lexists(a) and not os.path.lexists(b):
                        shutil.move(a, b)
                except OSError:
                    pass
            raise
        for aside in (fresh, carried):
            if aside is not None:
                shutil.rmtree(aside, ignore_errors=True)
        for key in ("run_started", "run_finished", "ended_at", "run_gpus", "run_device", "run_env"):
            if key in old and key not in job.params:
                job.params[key] = old[key]
        self.update_params(job)
        try:
            os.remove(rows_f)
            os.rmdir(src)
        except OSError:
            pass

    def disk(self) -> pd.DataFrame:
        """Space per job (folder + data), how much of it is purgeable (micrographs / particle stacks, rebuildable
        from the recorded parameters), and which jobs use it. Biggest first."""
        rows = []
        for r in self.jobs().itertuples():
            j = self.job(int(r.id))
            heavy = sum(os.path.getsize(f) for ext in HEAVY.get(j.type, ())
                        for f in glob.glob(os.path.join(j.data_path, "**", "*" + ext), recursive=True)
                        if _heavy_file(f, (ext,)))
            rows.append(dict(job=j.name, status=j.status, gb=round((_du(j.path) + _du(j.data_path)) / 1e9, 3),
                             purgeable_gb=round(heavy / 1e9, 3), purged=bool(j.params.get("purged")),
                             used_by=", ".join(self.dependents(j))))
        return pd.DataFrame(rows).sort_values("gb", ascending=False, ignore_index=True)

    def purge_files(self, ref) -> list[tuple[str, int]]:
        """The files purge() would delete now: (path, bytes) of each heavy file in the job's data folder (links not
        followed, not counted). No check of whether the job may be purged: purge() does that."""
        job = self.job(ref)
        ends = tuple(HEAVY.get(job.type, ()))
        out = []
        for dp, _, fs in os.walk(job.data_path) if ends else ():
            for name in fs:
                f = os.path.join(dp, name)
                if _heavy_file(f, ends) and not os.path.islink(f):
                    try:
                        out.append((f, os.path.getsize(f)))
                    except OSError:
                        pass
        return out

    def purge(self, ref, progress=None) -> float:
        """Delete a job's heavy files (micrographs / particle stacks) and keep everything else; rebuild() makes
        them again from the recorded parameters. Returns GB freed. progress(path, bytes): called after each file
        (the storage card's progress, storage.start_op)."""
        job = self.job(ref)
        if job.type not in REBUILDABLE or job.params.get("imported"):
            raise ValueError(f"{job.name}: {'imported' if job.params.get('imported') else job.type} jobs cannot be "
                             "purged (rebuild could not make their files again)")
        from .ctfrefit import read_by                 # a CTF refit's micrographs are its source's files, read in place
        if job.type == "MotionCtf" and job.params.get("refit_from"):
            raise ValueError(f"{job.name} is a CTF refit: its micrographs are job {job.params['refit_from']}'s files "
                             "(read in place), it has none of its own to purge")
        if job.type == "MotionCtf" and (why := read_by(self, job, "purged")):
            raise ValueError(why)
        self._not_running(job, "purged")
        # every way in refused here, not only in the dashboard's storage.purge (the MCP tool purge_job came straight
        # here): a data folder in another project (through any link on the way), links inside it (the walk below does
        # not follow them), and a running / queued job reading these files
        from .storage import _busy_jobs, link_refusal, other_project
        if other_project(job.data_path, self.root):
            raise ValueError(f"{job.name}: its data folder is in another project "
                             f"({other_project(job.data_path, self.root)}): not purged")
        if why := link_refusal(self, job.data_path):  # (a link copied from another project)
            raise ValueError(f"{job.name}: {why}: not purged (delete its files by hand if they are this project's)")
        rows = self.jobs()
        busy = _busy_jobs(rows, exclude={job.id}) & {job.id}
        if busy:
            raise ValueError(f"{job.name}: a job reading its files is running or queued: not purged now")
        n = 0
        for f, size in self.purge_files(job):
            os.remove(f)
            n += size
            if progress is not None:
                progress(f, size)
        self.update_params(job, purged=True)
        self.write_index()
        from . import audit
        audit.record(self, "data.purged", job, gb=round(n / 1e9, 3), kinds=list(HEAVY.get(job.type, ())))
        return n / 1e9

    def claim_storage(self, confirm=None, re_mark: bool = False, forget=None) -> dict:
        """The explicit claim of the project's folders on other disks (storage.py): without confirm the plan only
        (storage.claim_plan: every link of data/, jobs/, data/NNN, jobs/<job> out of the project, each with mark /
        re-mark / ours / refused, why and warn); with confirm = the plan's to_mark (+ to_remark with re_mark: the
        re-marks' own confirmation), marks them as this project's and records its real root
        (storage.claim_storage). For a project made before the record, a copy or a moved project, whose links
        Celeris otherwise never deletes through; a copy never claims what its original reaches. forget: earlier
        places of the project, typed as the plan lists them, that no project uses any more (a moved project's old
        place that cannot be reached: storage.forget_earlier) - forgotten first."""
        from . import storage
        if forget:
            storage.forget_earlier(self, forget)
        return storage.claim_plan(self) if confirm is None else storage.claim_storage(self, confirm, re_mark=re_mark)

    def write_mrc(self, path: str, data: np.ndarray, apix: float, dtype: str = "float32", origin_a=None) -> str:
        """MRC/MRCS in float32 (mode 2) or float16 (mode 12: RELION >= 4, cryoSPARC >= 4; half the space). float16
        only where the data fit it (fits_float16), else float32. origin_a: the header origin (x, y, z A; None: 0).
        Returns the dtype written."""
        from .maputil import write_mrc
        if dtype == "float16" and not fits_float16(data):
            dtype = "float32"
        write_mrc(path, data, apix, dtype, origin_a=origin_a)
        return dtype

    # ------------------------------------------------------------------ movies (Import jobs)
    def import_movies(self, paths: list[str], root: str = "", job: Job | None = None, params: dict | None = None,
                      label: str = "", live: bool = False, fingerprint: str = "content") -> Job:
        """Register movies (a new Import job, or more movies for a running one: live acquisition, live=True keeps
        it running). root: the folder their sub-directories are taken relative to (default: their common parent).
        label: default the root folder's name. fingerprint "path": from the path alone, no file read (the micrographs
        of an imported particle set: reading 2 MiB of each of thousands of micrographs takes minutes on a network
        drive, and they need not be here)."""
        t0 = time.time()
        paths = [pathmap.absolute(p) for p in paths]
        if job is None:
            try:
                root = pathmap.absolute(root or os.path.commonpath([os.path.dirname(p) for p in paths]))
            except ValueError:                      # (movies on several Windows drives: no common folder)
                root = os.path.dirname(paths[0]) if paths else ""
                if not root:
                    raise
            job = self.new_job("Import", dict(params or {}, root=root), label=label or os.path.basename(root))
        root = job.params["root"]
        with self._db() as c:
            have = _have_keys(c)
        new, seen = [], set(have)
        for p in paths:                             # (once each, as pathmap.key compares them)
            k = pathmap.key(p)
            if k not in seen:
                seen.add(k)
                new.append(p)
        if fingerprint == "path":
            fp = {p: path_fingerprint(p) for p in new}
        else:
            from concurrent.futures import ThreadPoolExecutor   # (file reads: before the catalog's write lock; 8 at
            with ThreadPoolExecutor(8) as ex:                 # once: 5,040 movies on a busy HDD 264 -> 56 ms each)
                fp = dict(zip(new, ex.map(movie_fingerprint, new)))
        with self._db() as c:
            _begin_immediate(c)                     # stems unique in the project: files (data/NNN/<kind>/<stem>.mrc)
            # movies of a deleted Import job are taken over by this one (same rows: ids and stems kept), so
            # importing the folder again after deleting its Import job does not give an empty job
            # (matched as pathmap.key compares them: a project made on WSL, imported again on Windows)
            want = {pathmap.key(p) for p in paths}
            back = [i for i, p in c.execute("SELECT id, path FROM movies WHERE import_job IN "    # (or of a job
                                            "(SELECT id FROM jobs WHERE status='deleted') OR import_job NOT IN "
                                            "(SELECT id FROM jobs)") if pathmap.key(p) in want]    # that is gone)
            if back:
                c.execute("UPDATE movies SET import_job=? WHERE id IN (SELECT value FROM json_each(?))",
                          (job.id, json.dumps(back)))
            have = _have_keys(c)                                           # and pages look movies up by stem
            stems = {r[0] for r in c.execute("SELECT stem FROM movies")}
            rows, now = [], time.time()
            for p in new:
                if pathmap.key(p) in have:
                    continue
                try:
                    sub = os.path.dirname(os.path.relpath(p, root))
                except ValueError:                  # (on another Windows drive than root)
                    sub = ""
                sub = "" if sub.startswith("..") else sub
                stem, k = movie_stem(p), 1          # (kept as the file is named: picks and exports match on it)
                while (stem if k == 1 else f"{stem}_{k}") in stems:
                    k += 1
                stem = stem if k == 1 else f"{stem}_{k}"
                stems.add(stem)
                rows.append((p, stem, sub, fp[p], job.id, now))
            c.executemany("INSERT INTO movies (path, stem, subdir, fingerprint, import_job, added) VALUES (?,?,?,?,?,?)",
                          rows)
        if rows:                                    # the audit trail and the checksums (size + time now)
            from . import audit, integrity
            added = [r[0] for r in rows]
            try:
                integrity.register(self, added, job, "input", "movie", stats=integrity.stat_many(added))
            except Exception as e:              # noqa: BLE001 - an import is never refused over its checksums
                print(f"[audit] movie checksums not registered: {e}", flush=True)
            audit.record(self, "import.movies", job, n=len(added), root=root, paths=added, fingerprint=fingerprint)
        mv = self.movies(job)
        _save_table(os.path.join(job.path, "movies.npz"), mv)
        summ = dict(movies=len(mv), root=root, seconds=round(time.time() - t0, 1))
        if live:
            self.write_summary(job, summ)
        else:
            self.set_status(job, "finished", summ)
        return job

    def movies(self, job=None) -> pd.DataFrame:
        jid = None if job is None else self.job(job).id     # (before the block: job() inside it opened a second
        with self._db() as c:                               # connection - the one in use is never shared)
            if jid is None:
                return pd.read_sql("SELECT * FROM movies ORDER BY id", c)
            return pd.read_sql("SELECT * FROM movies WHERE import_job=? ORDER BY id", c, params=(jid,))

    def movie_count(self, job=None) -> int:
        """len(self.movies(job)) without reading them."""
        jid = None if job is None else self.job(job).id
        with self._db() as c:
            if jid is None:
                return c.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
            return c.execute("SELECT COUNT(*) FROM movies WHERE import_job=?", (jid,)).fetchone()[0]

    def _write_like_stems(self):
        """taken(stem) for particlestore.stack_versions: whether a movie has this stem, of the stems ending in .w<k>
        (the name of a particle stack's later write: a stack file <stem>.w<k> is then that movie's first write, not a
        write of <stem>'s). Case ignored, as a file system may. Asked per write: another process may import."""
        with self._db() as c:
            got = frozenset(s.lower() for (s,) in c.execute("SELECT stem FROM movies WHERE stem LIKE '%.w%'")
                            if re.search(r"\.w\d+$", s or "", re.I))
        return (lambda stem: stem.lower() in got) if got else None

    def movie_by_stem(self, stem: str) -> dict | None:
        """The movie row of a stem (the first, as movies()[stem] .iloc[0]), None when there is none."""
        with self._db() as c:
            c.row_factory = sqlite3.Row
            r = c.execute("SELECT * FROM movies WHERE stem=? ORDER BY id LIMIT 1", (stem,)).fetchone()
        return None if r is None else dict(r)

    def movie(self, movie_id: int) -> dict:
        with self._db() as c:
            c.row_factory = sqlite3.Row
            return dict(c.execute("SELECT * FROM movies WHERE id=?", (int(movie_id),)).fetchone())

    def done(self, job: Job, movie_id: int) -> bool:
        """Has this job its output for the movie? (A purged job's: only if its file is there again.)"""
        with self._db() as c:
            if not job.params.get("purged"):
                if job.type == "MotionCtf":          # a freed micrograph is done, unless its rebuild was asked for
                    try:
                        r = c.execute("SELECT m.path, f.state FROM micrographs m LEFT JOIN freed f ON f.job_id = "
                                      "m.job_id AND f.movie_id = m.movie_id WHERE m.job_id=? AND m.movie_id=?",
                                      (job.id, int(movie_id))).fetchone()
                    except sqlite3.OperationalError:     # (a catalog without the table: read-only, older)
                        r = c.execute("SELECT path, NULL FROM micrographs WHERE job_id=? AND movie_id=?",
                                      (job.id, int(movie_id))).fetchone()
                    return r is not None and (r[1] != "rebuild" or os.path.exists(self.abs(r[0])))
                return c.execute(f"SELECT 1 FROM {PER_MOVIE[job.type]} WHERE job_id=? AND movie_id=?",
                                 (job.id, int(movie_id))).fetchone() is not None
            col = dict(micrographs="path, 1", chunks="stack_path, n").get(PER_MOVIE[job.type])
            r = c.execute(f"SELECT {col} FROM {PER_MOVIE[job.type]} WHERE job_id=? AND movie_id=?",
                          (job.id, int(movie_id))).fetchone() if col else None
            return r is not None and (r[1] == 0 or os.path.exists(self.abs(r[0])))

    def forget(self, job: Job, movie_ids=None):
        """Drop a job's catalog rows (all, or for some movies) and their rows in its per-particle table, so that a
        run makes them again (rebuild)."""
        with self._db() as c:
            if movie_ids is None:
                c.execute(f"DELETE FROM {PER_MOVIE[job.type]} WHERE job_id=?", (job.id,))
            else:
                c.executemany(f"DELETE FROM {PER_MOVIE[job.type]} WHERE job_id=? AND movie_id=?",
                              [(job.id, int(m)) for m in movie_ids])
        name = dict(picks="picks", chunks="particles").get(PER_MOVIE[job.type])
        if name and os.path.isdir(os.path.join(job.path, name)):
            self.table(job, name).drop(movie_ids)
        for name_ in ("particles", "decoys", "searched"):  # TemplateMatch poses and decoys go with their picks
            if job.type == "TemplateMatch" and os.path.isdir(os.path.join(job.path, name_)):
                self.table(job, name_).drop(movie_ids)
        if PER_MOVIE[job.type] == "micrographs":
            from .micfree import forget
            forget(self, job, movie_ids)

    # ------------------------------------------------------------------ micrographs (MotionCtf jobs)
    def add_micrograph(self, job: Job, movie_id: int, path: str, apix: float, shape, ctf=None,
                       meta: dict | None = None):
        row = (job.id, int(movie_id), self.rel(path), apix, int(shape[0]), int(shape[1]),
               ctf.defocus_u if ctf else None, ctf.defocus_v if ctf else None, ctf.angle if ctf else None,
               ctf.fit_res_a if ctf else None, json.dumps(meta or {}, default=str), time.time())
        with self._db() as c:
            c.execute("INSERT OR REPLACE INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", row)
            _unfree(c, job, [movie_id])

    def add_micrographs(self, job: Job, rows: list):
        """Many micrographs in one transaction (an import): rows of (movie_id, path, apix, (ny, nx), ctf, meta) as
        add_micrograph's arguments. One commit for all: a commit per micrograph took ~60 ms on a network drive."""
        now = time.time()
        vals = [(job.id, int(m), self.rel(p), float(a), int(shape[0]), int(shape[1]),
                 ctf.defocus_u if ctf else None, ctf.defocus_v if ctf else None, ctf.angle if ctf else None,
                 ctf.fit_res_a if ctf else None, json.dumps(meta or {}, default=str), now)
                for m, p, a, shape, ctf, meta in rows]
        with self._db() as c:
            c.executemany("INSERT OR REPLACE INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", vals)
            _unfree(c, job, [v[1] for v in vals])

    def micrographs(self, job, movies=None) -> pd.DataFrame:
        """The job's micrographs (movies: only these movie ids)."""
        job = self.job(job)
        where = "" if movies is None else f" AND m.movie_id IN ({','.join(str(int(m)) for m in movies)})"
        with self._db() as c:
            return pd.read_sql("SELECT m.*, v.stem, v.subdir, v.fingerprint, v.path AS movie_path FROM micrographs m "
                               f"JOIN movies v ON v.id = m.movie_id WHERE m.job_id=?{where} ORDER BY m.movie_id", c,
                               params=(job.id,))

    def micrograph(self, job, movie_id: int | None = None, stem: str | None = None) -> dict:
        """One row of micrographs(job) by movie id or stem - a catalog read per micrograph must not read all of them
        (10,000 x 24 ms of a job's picking time: _load_mic did). KeyError when the job has no such micrograph. NULL
        numbers come as NaN (as in the DataFrame)."""
        job = self.job(job)
        where, arg = ("m.movie_id=?", int(movie_id)) if stem is None else ("v.stem=?", stem)
        with self._db() as c:
            c.row_factory = sqlite3.Row
            r = c.execute("SELECT m.*, v.stem, v.subdir, v.fingerprint, v.path AS movie_path FROM micrographs m "
                          f"JOIN movies v ON v.id = m.movie_id WHERE m.job_id=? AND {where} ORDER BY m.movie_id LIMIT 1",
                          (job.id, arg)).fetchone()
        if r is None:
            raise KeyError(f"no micrograph {arg} in {job.name}")
        d = dict(r)
        for k in ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res"):
            if d[k] is None:
                d[k] = float("nan")
        return d

    # ------------------------------------------------------------------ picks (Pick jobs)
    def table(self, job, name: str) -> ShardedTable:
        """A job's sharded per-particle table (picks, particles, results) in its folder."""
        return ShardedTable(os.path.join(self.job(job).path, name))

    def add_picks(self, job: Job, movie_id: int, columns: dict, keep: np.ndarray, threshold: float, *,
                  before_done=None) -> dict:
        """All candidates of one micrograph (xy_a (n, 2) and per-candidate features) and which are kept. Returns
        them as the table holds them (stored_picks). before_done runs after staging the picks and before the catalog
        marks the micrograph complete."""
        z = stored_picks(columns, keep)
        xy = z["xy_a"]
        self.table(job, "picks").append(movie_id, dict(x_a=xy[:, 0], y_a=xy[:, 1], keep=z["keep"],
                                                       **{k: v for k, v in z.items() if k not in ("xy_a", "keep")}))
        if before_done is not None:
            before_done()
        with self._db() as c:
            c.execute("INSERT OR REPLACE INTO picks VALUES (?,?,?,?,?,?,?)",
                      (job.id, int(movie_id), "picks", len(keep), int(np.sum(keep)), threshold, time.time()))
        return z

    def picks(self, job, movie_id: int) -> dict:
        """Candidates of one micrograph: xy_a (n, 2), features, keep, threshold."""
        job = self.job(job)
        z = self.table(job, "picks").read(movies=[movie_id])
        with self._db() as c:
            th = c.execute("SELECT threshold FROM picks WHERE job_id=? AND movie_id=?", (job.id, int(movie_id))).fetchone()
        out = {k: v for k, v in z.items() if k not in ("x_a", "y_a", "movie")}
        # no rows for this micrograph (a table cut short, a copy of the project without them): no candidates, not a 500
        out["xy_a"] = np.stack([z["x_a"], z["y_a"]], 1) if "x_a" in z else np.zeros((0, 2), np.float32)
        if "keep" not in out:
            out["keep"] = np.zeros(0, bool)
        out["threshold"] = np.float32(th[0] if th else np.nan)
        return out

    def pick_table(self, job) -> pd.DataFrame:
        job = self.job(job)
        with self._db() as c:
            return pd.read_sql("SELECT p.*, v.stem, v.subdir FROM picks p JOIN movies v ON v.id = p.movie_id "
                               "WHERE job_id=? ORDER BY movie_id", c, params=(job.id,))

    # ------------------------------------------------------------------ particles (Extract jobs)
    def add_particles(self, job: Job, movie_id: int, xy_a: np.ndarray, images: np.ndarray, apix: float,
                      columns: dict | None = None, dtype: str = "float32", uid: np.ndarray | None = None,
                      pick_xy_a: np.ndarray | None = None, turn=None) -> np.ndarray:
        """Particles of one micrograph: centres (n, 2) in A, images (n, b, b) (white protein), extra numeric columns
        (pick score, ...), stored as float32 or float16. uid / pick_xy_a: identity of re-centred particles (the
        uid and key of their original pick; default: from xy_a). turn: for writers on several threads, an object
        whose wait() returns when this micrograph's rows may go in and done() lets the next go (rows in a fixed
        order). Returns their uids."""
        mv = self.movie(movie_id)
        xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
        pick = xy if pick_xy_a is None else np.asarray(pick_xy_a, np.float64).reshape(-1, 2)
        uid = particle_uids(mv["fingerprint"], pick) if uid is None else np.asarray(uid, np.int64)
        from .particlestore import job_format, next_stack_path, stack_path, write_stack
        stack, older = next_stack_path(stack_path(job, mv), self._write_like_stems())
        #                                            (.mrcs, or .npy / .i8z in the job's particle_format "int8" /
        if older:                                    # "int8-zstd"; written again: a new name, see below)
            with _ADD_LOCK, self._db() as c:         # (its old chunk first: rows never meet a chunk of another write)
                c.execute("DELETE FROM chunks WHERE job_id=? AND movie_id=?", (job.id, int(movie_id)))
        write_stack(stack, images, apix, job_format(job), dtype)    # (outside the lock: micrographs written on
        #                                              several threads at once - Subtract - encode in parallel)
        cols = dict(uid=uid, x_a=xy[:, 0].astype(np.float32), y_a=xy[:, 1].astype(np.float32),
                    slice=np.arange(len(uid), dtype=np.uint32),
                    stack_w=np.full(len(uid), (job.id << 20) | stack_write(stack), np.int64))   # (this job's write
                                                     # its stack is: particles; a table copied into another job -
                                                     # CtfRefine - names another job and is not checked)
        if pick_xy_a is not None:                    # re-centred: offset from the pick (key = stem:pick position)
            cols.update(dx_a=(xy[:, 0] - pick[:, 0]).astype(np.float32), dy_a=(xy[:, 1] - pick[:, 1]).astype(np.float32))
        cols.update({k: np.asarray(v, np.float32) for k, v in (columns or {}).items()})
        if turn is not None:
            turn.wait()
        with _ADD_LOCK:                              # (the table and the catalog: one writer at a time)
            self.table(job, "particles").append(movie_id, cols)
            with self._db() as c:
                c.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                          (job.id, int(movie_id), "particles", self.rel(stack), len(uid), int(images.shape[-1]),
                           apix, time.time()))
        if turn is not None:
            turn.done()
        for p in older:                              # written again (a Live session's micrograph made again, a resume):
            try:                                     # the old file goes once the rows name the new one; a reader of
                os.remove(p)                         # the old rows that opens it after this gets StackChanged
            except OSError:                          # (sources._read), one that has it open reads it to the end
                pass
        return uid

    def particles(self, job, columns=None, movies=None) -> pd.DataFrame:
        """Particles of an Extract job (all, or of some movie ids), one row each: the job's per-particle columns
        (uid, x_a, y_a, slice, score, ...) and, joined from the micrograph and movie tables: movie_id, stem,
        stack (path of its stack file: .mrcs, or .npy in the compact format - read it through particlestore), box, apix, CTF, micrograph path / pixel size / shape. key: particle_keys().
        Particles read where an import found them (write_particles with stacks): stack is each particle's own file
        (absolute) and the column sign (-1: protein dark in that file; every reader of the images multiplies by it).

        One read of the table (a consistent snapshot: a second read of a table that grows meanwhile - an Extract
        job running - has other rows), and only the micrographs whose chunks row is in the catalog (add_particles
        appends the rows before it inserts the chunk)."""
        job = self.job(job)
        tab = self.table(job, "particles")
        if columns is not None:                       # per-particle CTF and the image file index, where the table has them
            have = tab.columns
            columns = list(dict.fromkeys([*columns, *(k for k in ("defocus_u", "defocus_v", "defocus_angle", "stack_id")
                                                       if k in have)]))
        q = "SELECT movie_id, stack_path AS stack, box, apix FROM chunks WHERE job_id=?"
        versioned = "stack_w" in tab.columns         # (rows name their stack's write: add_particles)
        if columns is not None and versioned:
            columns = list(dict.fromkeys([*columns, "stack_w"]))
        for attempt in range(5):                     # a micrograph's stack written again between the table read and
            t = tab.read(columns, movies)            # the chunks read: its rows and its chunk of different writes
            with self._db() as c:                    # (the same-count window) - read again
                ch = pd.read_sql(q, c, params=(job.id,))
            if not versioned or not len(ch):
                break
            sw = np.asarray(t["stack_w"], np.int64)
            w_row = pd.DataFrame(dict(movie_id=t["movie"].astype(np.int64), w=sw & 0xFFFFF))
            w_row = w_row[((sw >> 20) == job.id) & (w_row["w"] > 0)].drop_duplicates()
            w_ch = pd.DataFrame(dict(movie_id=ch["movie_id"], wc=[stack_write(p) for p in ch["stack"]]))
            both = w_row.merge(w_ch[w_ch["wc"] > 0], on="movie_id")   # (a stack list - a join's - names no write)
            if not (both["w"] != both["wc"]).any():
                break
            time.sleep(0.2 * (attempt + 1))
        else:
            from .sources import StackChanged
            raise StackChanged(f"{job.name}: particle stacks written again while its table was read, 5 times")
        df = pd.DataFrame({k: v for k, v in t.items() if k not in ("movie", "stack_w")})
        df["movie_id"] = t["movie"].astype(np.int64)
        if len(df):
            ok = df["movie_id"].isin(ch["movie_id"]).to_numpy()
            if not ok.all():                          # rows appended, their chunk not in the catalog yet
                df = df[ok].reset_index(drop=True)
        few = movies is not None and len(np.atleast_1d(movies)) < 500       # (a handful of tiles: not 10,000 rows)
        mics = self.micrographs(job.params["micrographs"], np.atleast_1d(movies) if few else None)[
            ["movie_id", "stem", "subdir", "defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res", "path", "apix",
             "ny", "nx"]].rename(columns=dict(path="mic_path", apix="mic_apix", ny="mic_ny", nx="mic_nx"))
        per = [k for k in ("defocus_u", "defocus_v", "defocus_angle") if k in df]
        if per:                                       # per-particle CTF (CtfRefine, or carried through a polishing)
            mics = mics.rename(columns={k: "_mic_" + k for k in per})
            for k in per:
                df[k] = df[k].astype(np.float64)
        out = df.merge(ch, on="movie_id", how="left").merge(mics, on="movie_id", how="left")
        if per:                                       # a row without them (NaN: a micrograph written before the table had
            gap = out[per].isna().any(axis=1).to_numpy()   # the columns, tables.py _missing) takes its micrograph's CTF,
            for k in per:                             # all of it (never a defocus of one and an angle of the other)
                if gap.any():
                    out.loc[gap, k] = out.loc[gap, "_mic_" + k].astype(np.float64)
            out = out.drop(columns=["_mic_" + k for k in per])
        lists = [s for s in ch["stack"].unique() if isinstance(s, str) and s.endswith(STACK_LIST)]
        if lists and len(out):
            stack = out["stack"].to_numpy(object).copy()
            sign = np.ones(len(out), np.float32)
            sid = out["stack_id"].to_numpy(np.int64) if "stack_id" in out else np.zeros(len(out), np.int64)
            for lp in lists:
                info = stack_list(self.abs(lp))
                k = np.flatnonzero((out["stack"] == lp).to_numpy())
                stack[k] = np.asarray([self.abs(x) for x in info["stacks"]], dtype=object)[sid[k]]   # (absolute,
                                                    # the dashboard's: on a cluster node through the lane's path_map)
                sign[k] = (np.asarray(info["signs"], np.float32)[sid[k]] if info.get("signs")   # a sign per file (a
                           else float(info.get("sign", 1.0)))                                   # join: ParticleSets)
            out["stack"] = stack
            out["sign"] = sign
        return out

    def write_particles(self, job: Job, movie: np.ndarray, cols: dict, box: int, apix: float, stacks=None,
                        sign: float = 1.0, chunk_stacks: dict | None = None):
        """All particles of a job at once (an import): one table write and one transaction for the chunks rows, not
        a commit per micrograph. cols: per-particle columns (uid, x_a, y_a, slice, ...), movie: their movie ids.
        stacks: the images are read where they are - a list of image files (absolute paths) and cols["stack_id"] the
        index into it per particle, so a micrograph's particles may lie in several files and one file may hold many
        micrographs'; sign -1: protein dark in them (particles()' column sign). Else chunk_stacks {movie id: its own
        stack file}, slice indexing it."""
        movie = np.asarray(movie, np.int64)
        if stacks is not None:
            lst = os.path.join(job.path, STACK_LIST)
            body = json.dumps(dict(stacks=[os.path.abspath(s) for s in stacks], sign=float(sign)))
            _atomic(lst, lambda t: _write_text(t, body))
            cols = dict(cols, stack_id=np.asarray(cols["stack_id"], np.uint32))
        self.table(job, "particles").write(cols, movie)
        ids, n = np.unique(movie, return_counts=True)
        now = time.time()
        path = (lambda m: self.rel(lst)) if stacks is not None else (lambda m: self.rel(chunk_stacks[int(m)]))
        with self._db() as c:
            c.execute("DELETE FROM chunks WHERE job_id=?", (job.id,))
            c.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                          [(job.id, int(m), "particles", path(m), int(k), int(box), float(apix), now)
                           for m, k in zip(ids, n)])

    def particle_keys(self, df: pd.DataFrame) -> np.ndarray:
        """Keys (stem:x:y of the original pick) of particle rows from particles()."""
        x = df["x_a"].to_numpy(np.float64) - (df["dx_a"].to_numpy(np.float64) if "dx_a" in df else 0)
        y = df["y_a"].to_numpy(np.float64) - (df["dy_a"].to_numpy(np.float64) if "dy_a" in df else 0)
        return np.array([f"{s}:{a:.1f}:{b:.1f}" for s, a, b in zip(df["stem"], np.round(x, 1), np.round(y, 1))])

    # ------------------------------------------------------------------ selections (Select jobs)
    def select(self, source, uids, label: str = "", note: str = "", inputs=(), rejected=None, job=None,
               summary: dict | None = None, before_finish=None, strict: bool = False) -> Job:
        """A Select job: a set of particle uids (e.g. the good classes of a 2D run on a binned extraction). It
        applies to any extraction of the same picks (extract with select=<this job>). rejected: the uids that were
        considered and left out, kept as the table "rejected" (selected_uids(job, rejected=True)). job: an existing
        Select job waiting for the choice (scheduler.waiting_select) to fill instead of a new one. summary: more keys
        for its summary (rejected_of: the Select whose left-out classes this one holds). before_finish(job): more files
        of the selection (jobs.write_selected_copies' copies.npz), written before the job is finished - a job queued on
        it the moment it finishes reads them; returns more summary keys (or None). strict: uids the particles'
        extraction no longer holds are refused (a stopped Class2D's last iteration: lastiter.py), not written with
        micrograph 0."""
        t0 = time.time()
        uids = np.unique(np.asarray(uids, dtype=np.int64))
        src = self.job(source)
        if job is None:
            job = self.new_job("Select", dict(source=src.id, particles=len(uids), note=note), [source, *inputs], label)
        else:
            job = self.job(job)
            job.params.pop("waiting", None)
            self.update_params(job, source=src.id, particles=len(uids), note=note)
            self.set_status(job, "running")
        try:                    # made in the dashboard's own process: a failure must end it, or it stays "running" for as
            ex = src if src.type in ("Select", *PARTICLE_JOBS) else self.ancestor(src, PARTICLE_JOBS)
            if ex is None:                             # tomography particles (tomo_class2d): a Class2D's own table, a
                from .tomo_class2d import TOMO_LATENT_JOBS, TOMO_PARTICLE_JOBS, tomo_behind   # tilt-stack job's
                if src.type == "Class2D":                                        # extraction's (series = movie)
                    ex = src
                elif src.type in TOMO_PARTICLE_JOBS + TOMO_LATENT_JOBS and tomo_behind(self, src) is not None:
                    from .tomo_refine import extraction_of                       # (classes along modes: tomo_modes)
                    ex = extraction_of(self, tomo_behind(self, src)[0])
            ex = self.job(ex)
            p = self.table(ex, "particles").read(["uid"])
            o = np.argsort(p["uid"])
            su = p["uid"][o]

            def write(name, u):
                pos = np.searchsorted(su, u)
                hit = pos < len(o)
                hit[hit] = su[pos[hit]] == u[hit]
                if strict and not hit.all():
                    raise ValueError(f"{int((~hit).sum()):,} of the particles chosen are no longer in {ex.name} (its "
                                     "particles changed since these classes were made): classify the particles again")
                mv = np.zeros(len(u), np.uint32)
                mv[hit] = p["movie"][o[pos[hit]]]       # grouped by micrograph like every particle table
                self.table(job, name).write(dict(uid=u), mv)

            write("particles", uids)
            summ = dict(particles=len(uids), source=src.name, note=note, **(summary or {}))
            if rejected is not None:
                rej = np.setdiff1d(np.asarray(rejected, dtype=np.int64), uids)
                write("rejected", rej)
                summ["rejected"] = len(rej)
            if before_finish is not None:
                summ.update(before_finish(job) or {})
            summ["seconds"] = round(time.time() - t0, 1)  # (set_status: start to finish when the job clock times it)
        except BaseException as e:      # long as the dashboard runs (the reaper sees a live process; seen on a cluster)
            self.set_status(job, "failed", dict(error=f"{type(e).__name__}: {e}"))
            raise
        self.set_status(job, "finished", summ)
        return job

    def selected_uids(self, ref, rejected: bool = False) -> np.ndarray:
        return self.table(ref, "rejected" if rejected else "particles").read(["uid"])["uid"]

    def consolidate(self, job) -> str:
        """End of a job: per-particle tables merge their remaining staged micrographs into shards; a MotionCtf job
        writes micrographs.npz (one row per micrograph: what other programs or agents read without the catalog)."""
        job = self.job(job)
        if job.type == "MotionCtf":
            path = os.path.join(job.path, "micrographs.npz")
            _save_table(path, self.micrographs(job).drop(columns=["meta"]))
            return path
        name = "picks" if job.type in PICK2D_JOB_TYPES else "particles"
        self.table(job, name).close()
        return os.path.join(job.path, name)

    # ------------------------------------------------------------------ overview (for people and agents)
    def summary(self) -> dict:
        return dict(root=self.root, movies=len(self.movies()),
                    jobs=[dict(job=r.name, status=r.status, inputs=[self.job(i).name for i in json.loads(r.inputs)],
                               summary=self.summary_of(int(r.id))) for r in self.jobs().itertuples()])

    def micrograph_stats(self, job) -> dict:
        """Per-micrograph statistics of a MotionCtf job: median, range and outliers (> 4 MAD from the median)."""
        mi = self.micrographs(job)
        if not len(mi):
            return dict(micrographs=0)
        meta = [json.loads(m) for m in mi["meta"]]
        cols = dict(defocus_a=(mi["defocus_u"] + mi["defocus_v"]).to_numpy(float) / 2,
                    astigmatism_a=(mi["defocus_u"] - mi["defocus_v"]).to_numpy(float),
                    ctf_fit_res_a=mi["ctf_fit_res"].to_numpy(float),      # (none for imported micrographs)
                    drift_a=np.array([np.nan if m.get("motion_path_a") is None else m["motion_path_a"] for m in meta],
                                     dtype=float))
        failed = np.array([bool(m.get("ctf_failed")) for m in meta])
        if failed.any():                         # untrusted fits (pipeline.ctf_fit_failed) say nothing about the CTF
            for k in ("defocus_a", "astigmatism_a", "ctf_fit_res_a"):
                cols[k] = np.where(failed, np.nan, cols[k])
        if str(self.job(job).params.get("ctf") or "fit") == "none":     # no CTF (MotionCtf ctf none): defocus 0
            cols = dict(drift_a=cols["drift_a"])                           # is no measurement
        from .preprocess import ICE_MFP_A, relative_thickness      # ice: above the job's thinnest; the water ring
        num = lambda k: np.array([np.nan if m.get(k) is None else m[k] for m in meta], dtype=float)
        cols.update(ice_a=relative_thickness(num("exposure_e_a2"), self.job(job).params.get("ice_mfp_a", ICE_MFP_A)),
                    ice_ring=num("ice_ring"))
        ph = num("phase_shift_deg")                  # a phase plate's shift (fitted: phase_plate fit; or imported)
        if np.isfinite(ph).any():
            cols["phase_shift_deg"] = np.where(failed, np.nan, ph)
        st = dict(micrographs=len(mi), apix=round(float(mi["apix"].iloc[0]), 4))
        for k, v in cols.items():
            if not np.isfinite(v).any():
                continue
            med = float(np.nanmedian(v))
            mad = float(np.nanmedian(np.abs(v - med))) * 1.4826 + 1e-9
            st[k] = dict(median=round(med, 2), min=round(float(np.nanmin(v)), 2), max=round(float(np.nanmax(v)), 2),
                         outliers=mi["stem"][np.abs(v - med) > 4 * mad].tolist())
        # plausibility: a pixel size 2x too small makes every defocus 4x too small (EMPIAR-10291's headers say 0.616 A
        # for 1.232 A K2 images: 0.3-0.7 um fitted for 1.2-2.8 um; refinements stalled at the first CTF zero, ~10 A). Close to
# focus on purpose: EMPIAR-13339, TMV at 0.46 A/px, 0.35-0.85 um nominal.
        warnings = []
        from .pipeline import phase_mode, phase_plate_hint
        pp_fit = phase_mode(self.job(job).params) == "fit" or np.any(np.isfinite(ph) & (ph != 0))
        if "defocus_a" in st and st["defocus_a"]["median"] < 6000 and not pp_fit:
            warnings.append(f"median defocus {st['defocus_a']['median'] / 1e4:.2f} um is unusually low: check the pixel "
                            f"size ({st['apix']} A here; a pixel size 2x too small gives 4x too little defocus) unless "
                            f"a phase plate was used or the data were collected close to focus")
        if "ctf_fit_res_a" in st and st["ctf_fit_res_a"]["median"] < 2.2 * st["apix"]:
            warnings.append(f"CTF fits reach {st['ctf_fit_res_a']['median']} A, near Nyquist ({2 * st['apix']:.2f} A): "
                            f"the micrographs may be binned less than the pixel size says")
        if failed.any():
            flip = str(self.job(job).params.get("ctf") or "fit") == "flip"
            st["ctf_failed_micrographs"] = int(failed.sum())
            warnings.append(f"the CTF fit failed on {int(failed.sum())} of {len(mi)} micrographs (no Thon rings agree with "
                            f"it, or its defocus is at a bound of the search range)"
                            + (": they are not phase-flipped (CTF = 1)" if flip else "")
                            + " - widen or move the fit band (ctf_res_lo_a / ctf_res_hi_a) and the defocus range to "
                            "where the rings are, or use ctf none if there are none")
        hint = "" if pp_fit else phase_plate_hint(meta)
        if hint:                                     # failed plain fits that a phase shift fits (pipeline.phase_probe)
            st["phase_plate_hint"] = hint
            warnings.append(hint)
        ambiguous = np.array([(m.get("ctf_phase_test") or {}).get("reason") == "ambiguous_sign" for m in meta])
        if ambiguous.any():
            warnings.append(f"{int(ambiguous.sum())} of {len(mi)} micrographs had an ambiguous phase shift near "
                            "0 or 180 deg. Refitted with zero shift. Check the plate history before using them.")
        warned = np.array([bool(m.get("ctf_warning")) for m in meta]) & ~failed
        if warned.any():
            st["ctf_warning_micrographs"] = int(warned.sum())
        unresolved = np.array([bool(m.get("ctf_phase_unresolved")) for m in meta]) & ~failed
        if unresolved.any():
            from .pipeline_movie import PHASE_MIN_WINDOWS
            warnings.append(f"{int(unresolved.sum())} of {len(mi)} micrographs have a fitted phase shift whose defocus "
                            f"and phase rest on fewer than {PHASE_MIN_WINDOWS} ring windows that hold against decoys: near focus the two "
                            f"trade against each other, so these pairs are not established by the data")
        weak = warned & ~ambiguous & ~unresolved
        if weak.any():
            warnings.append(f"{int(weak.sum())} of {len(mi)} micrographs have fewer than 2 Thon rings in the CTF fit band "
                            f"(close to focus): their defocus is not constrained - a finer ctf_res_hi_a holds more "
                            f"rings; Curate's min_ctf_rings leaves them out")
        if warnings:
            st["warnings"] = warnings
        return st

    def find(self, key_or_uid) -> dict:
        """Everything about one particle, by key (stem:x:y) or uid: every extraction and selection holding it. A key
        is hashed to its uid (particle_uids); when no particle job holds that uid, the key is looked up by position
        among the micrograph's particles (their keys as particle_keys makes them) and their stored uid taken: an
        ImportParticles job hashed its uids from the input's float64 coordinates while keys come from the float32
        table, and up to 38 % of them differed at unlucky pixel sizes (the stored uids stay
        as they are). Limits: the position lookup runs only when the hashed uid is held by no particle job - when some
        job (a re-extraction from float32 positions) holds the hashed uid, the imported job's particle of that key,
        under its other uid, is not listed; it takes the first particle job (by job number) with a particle at that
        key and lists only the jobs holding that job's uid; and two picks whose positions round to the same 0.1 A
        share a key, so the first is found. A uid given as a number is matched as it is."""
        sel = []
        if isinstance(key_or_uid, str):                  # key -> its movie, then the uid of that pick
            stem, x, y = parse_key(key_or_uid)
            mv = self.movies()
            mv = mv[mv["stem"] == stem]
            if not len(mv):
                return {}
            uid = int(particle_uids(mv["fingerprint"].iloc[0], np.array([[x, y]]))[0])
        else:
            uid = int(key_or_uid)
        hits = self._uid_hits(uid)
        if not hits and isinstance(key_or_uid, str):
            got = self._uid_at_key(int(mv["id"].iloc[0]), x, y)
            if got is not None:
                uid, hits = got, self._uid_hits(got)
        if not hits:
            return {}
        for r in self.jobs("Select").itertuples():
            if uid in set(self.selected_uids(int(r.id)).tolist()):
                sel.append(r.name)
        return dict(uid=uid, key=str(hits[0]["key"]), extractions=hits, selected_in=sel)

    def _uid_hits(self, uid: int) -> list[dict]:
        """find(): the rows of every particle job holding this uid."""
        hits = []
        for r in self.jobs().itertuples():
            if r.type not in PARTICLE_JOBS:
                continue
            t = self.table(int(r.id), "particles")
            u = t.read(["uid"])
            i = np.flatnonzero(u["uid"] == uid)
            if len(i):
                p = self.particles(int(r.id), movies=[int(u["movie"][i[0]])])
                p = p[p["uid"] == uid]
                p["key"] = self.particle_keys(p)
                hits += [dict(row, job=r.name) for row in p.to_dict("records")]
        return hits

    def _uid_at_key(self, movie_id: int, x: float, y: float) -> int | None:
        """find(): the stored uid of the first particle job's particle on this micrograph whose key position (as
        particle_keys: the pick position, x_a - dx_a, to 0.1 A) is (x, y); None if none is."""
        want = (f"{round(float(x), 1):.1f}", f"{round(float(y), 1):.1f}")
        for r in self.jobs().itertuples():
            if r.type not in PARTICLE_JOBS:
                continue
            t = self.table(int(r.id), "particles")
            if "uid" not in t.columns or "x_a" not in t.columns:
                continue
            z = t.read([c for c in ("uid", "x_a", "y_a", "dx_a", "dy_a") if c in t.columns], movies=[movie_id])
            if not len(z["uid"]):
                continue
            px = np.round(z["x_a"].astype(np.float64) - (z["dx_a"].astype(np.float64) if "dx_a" in z else 0), 1)
            py = np.round(z["y_a"].astype(np.float64) - (z["dy_a"].astype(np.float64) if "dy_a" in z else 0), 1)
            for i in range(len(px)):
                if (f"{px[i]:.1f}", f"{py[i]:.1f}") == want:
                    return int(z["uid"][i])
        return None
