# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Checksums of the files of record (docs/audit-trail.md "Checksums"): the files a project read in (movies, gain
references, particle stacks, maps, models: role "input") and every finished job's results (maps, half maps, masks,
models, particle tables, figures, summaries: role "output"), in the catalog's `files` table.

    files(path, job_id, role, kind, size, mtime_ns, sha256, status, registered, hashed, checked, note)
        path     relative to the project for files inside it, else absolute
        status   pending (size + mtime recorded, SHA-256 not yet) / done / mismatch (changed since it was recorded, or
                 its content no longer gives its SHA-256) / missing / trashed (its job went to Trash) / purged / error

Registering a file costs one stat (movies: at import, size + mtime at once). The SHA-256 is computed apart from the
job loops and the dashboard's requests: hash_pending() works through the pending rows, one file at a time, each result
committed as it comes (stopped and started again it carries on with the next pending file); the dashboard starts it as
a low-priority process of its own (`python -m celeris.integrity hash ROOT` under `nice -n 19`; at most one per project:
audit/hasher.lock). check() reads the files again and reports what changed. CELERIS_AUDIT_HASH=off: no background
hashing (the CLI's `celeris audit ROOT --hash` still runs it).

I/O priority. The hasher reads the files in the idle I/O class (Linux; its thread only, while it reads: `idle_io`) and
writes the catalog in best effort, level 7 (`ionice -c 2 -n 7` at start, and set again by the process itself). It
waits while a job of the project that reads movies or particle stacks runs on this machine (YIELD_TO;
CELERIS_AUDIT_HASH_YIELD=off: never) and reads at most BACKGROUND_MBPS 100 MB/s (CELERIS_AUDIT_HASH_MBPS; 0 = no
limit): beside the hasher at best effort a MotionCtf reading the same HDD went from 2.9 to 5.5 s per movie. An
idle-class request is served only when no other request is queued, or once it has waited mq-deadline's
prio_aging_expire (10 s): a catalog transaction that reads a page from the disk (an evicted B-tree page, the WAL's
partial page) waited that long per read while holding the catalog's write lock, so on a busy disk every other writer
waited past catalogdb.BUSY_S (30 s) - a DeepPick beside a running MotionCtf failed on "database is locked" in a Live
session. Reproduced on that HDD (mq-deadline, prio_aging_expire 10 s, two O_DIRECT 1 MiB writers, the hasher's
catalog pages dropped from the cache, a writer's UPDATE every 0.5 s; a scratch catalog): a 4 KiB
read waited median 10.2 s / max 21.8 s in the idle class, 0.18 / 7.2 s in best effort 7; the hasher started idle held
the write lock 112 s for one `_set` and the writer failed twice "database is locked" (30 s); this version (started idle
as an old dashboard starts it): `_set` 1.8 s median / 3.6 s max over 13 files, the writer's lock wait <= 2.0 s, no
failure in 367 writes.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

from . import audit

CHUNK = 4 << 20
MAX_OUTPUTS = 50_000            # files of one job registered at most (a per-micrograph figure folder is large)
OUTPUT_GRACE_S = 600.0          # a job's result changed within this long of its registration: the hasher takes the new
                                # one (a job writing a last figure after its status), later it is a mismatch
SKIP_DIRS = ("live", "__pycache__")
SKIP_FILES = ("job.json", "progress.json", "*.log", "*.tmp*", "*.part*", ".*", "live.json", "*.lock",
              "*_run.beat.json", "*_run.status.json*")      # (runstate.py: a run's heartbeat, a status handed over)
INPUT_EXT = (".mrc", ".mrcs", ".tif", ".tiff", ".eer", ".dm4", ".gain", ".star", ".cs", ".csg", ".map", ".cif",
             ".pdb", ".ent", ".gz", ".bz2", ".npz", ".h5", ".hdf", ".xml", ".mdoc", ".st", ".txt", ".json", ".mtf")
STATES = ("pending", "done", "mismatch", "missing", "trashed", "purged", "error")


def _key(project, path: str) -> str:
    p = os.path.abspath(path)
    root = os.path.abspath(project.root)
    return os.path.relpath(p, root).replace("\\", "/") if p.startswith(root + os.sep) else p


def _abs(project, path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(project.root, path)


def _stat(p: str):
    try:
        st = os.stat(p)
        return st.st_size, st.st_mtime_ns
    except OSError:
        return None


def register(project, paths, job=None, role: str = "input", kind: str = "", conn=None, stats=None,
             expected: bool = True) -> int:
    """Rows for these files (size + mtime now, SHA-256 pending). A file already registered for the job and role with
    the same size and time keeps its row; one that changed is pending again (its old SHA-256 in the note). expected
    False (a record being finalised): a change since its SHA-256 was taken was not made by the job's own run, so it is
    also entered as file.mismatch (with the old SHA-256; earlier records of the job are superseded).
    stats: {path: (size, mtime_ns) | None} already taken. Returns the number of rows written."""
    if project.remote:
        return 0
    jid = None if job is None else int(getattr(job, "id", job))
    now = time.time()
    rows = []
    for p in dict.fromkeys(paths):
        st = stats.get(p) if stats is not None and p in stats else _stat(p)
        rows.append((_key(project, p), jid, role, kind, *(st or (None, None)), "pending" if st else "missing", now))
    if not rows:
        return 0

    surprises = []

    def write(c):
        audit._begin(c)
        old = {(r[0], r[1]): r[2:] for r in c.execute(
            f"SELECT path, role, size, mtime_ns, sha256, status FROM files WHERE job_id IS ? AND path IN "
            f"(SELECT value FROM json_each(?))", (jid, json.dumps([r[0] for r in rows])))}
        n = 0
        for r in rows:
            o = old.get((r[0], r[2]))
            if o is not None and o[0] == r[4] and o[1] == r[5] and o[3] not in ("missing", "trashed", "purged"):
                continue
            note = f"changed since registered (was {o[2]})" if o is not None and o[2] else None
            if not expected and o is not None and o[2] and o[3] == "done":
                surprises.append((r[0], f"changed since its SHA-256 was taken (was {o[2]})"))
            c.execute("INSERT INTO files (path, job_id, role, kind, size, mtime_ns, sha256, status, registered, note) "
                      "VALUES (?,?,?,?,?,?,NULL,?,?,?) ON CONFLICT (path, job_id, role) DO UPDATE SET kind=excluded.kind, "
                      "size=excluded.size, mtime_ns=excluded.mtime_ns, sha256=NULL, status=excluded.status, "
                      "registered=excluded.registered, hashed=NULL, note=excluded.note", (*r, note))
            n += 1
        return n
    if conn is not None:
        return write(conn)
    with project._db() as c:
        n = write(c)
    if surprises:
        _flag(project, surprises)
    return n


def input_record(project, path: str) -> dict | None:
    """The input row of a file (a movie as its Import registered it): {job_id, size, mtime_ns, sha256, status} of
    its first one, or None."""
    with project._db() as c:
        r = c.execute("SELECT job_id, size, mtime_ns, sha256, status FROM files WHERE path=? AND role='input' "
                      "ORDER BY registered LIMIT 1", (_key(project, path),)).fetchone()
    return None if r is None else dict(zip(("job_id", "size", "mtime_ns", "sha256", "status"), r))


def changed_input(project, path: str) -> str | None:
    """How a file of record differs now from its input row (None: as registered, or not registered)."""
    r = input_record(project, path)
    if r is None or r["status"] in ("missing", "trashed", "purged"):
        return None
    st = _stat(path)
    if st is None:
        return "missing"
    if (r["size"], r["mtime_ns"]) != st:
        return f"size {r['size']} -> {st[0]}" if r["size"] != st[0] else "modification time changed"
    return None


def completed_after_registration(project, path: str) -> bool:
    """A movie registered while it was still being written (a copy whose share stalled past the live import's
    stable_s: taken in at its partial size), read complete now for the first time: its input row is recorded again at
    the complete size / time, SHA-256 pending, with an audit entry file.completed_after_registration that keeps what
    was registered first (size, time, SHA-256 if taken, status). Only a file that GREW: one changed otherwise is a
    change (the hasher flags it as before). The caller calls it on a movie's first complete read only - a movie that
    changes after that is flagged as any file of record (the half-written movie of a fault replay was
    flagged "changed after it was recorded" although only its copy had finished)."""
    if project.remote:
        return False
    r = input_record(project, path)
    st = _stat(path)
    if r is None or st is None or r["size"] is None or st[0] <= int(r["size"]) or r["status"] == "mismatch":
        return False                                 # (not grown, or flagged already: a change, as before)
    if r["sha256"]:                                  # hashed while partial: the complete file must begin with it
        h, left = hashlib.sha256(), int(r["size"])
        try:
            with open(path, "rb") as f:
                while left > 0:
                    b = f.read(min(left, 8 << 20))
                    if not b:
                        break
                    h.update(b)
                    left -= len(b)
        except OSError:
            return False
        if h.hexdigest() != r["sha256"]:
            return False                             # (not the partial file grown: another content)
    key = _key(project, path)
    with project._db() as c:
        audit._begin(c)
        c.execute("UPDATE files SET size=?, mtime_ns=?, sha256=NULL, status='pending', hashed=NULL, registered=?, "
                  "note=? WHERE path=? AND role='input' AND job_id IS ?",
                  (st[0], st[1], time.time(), f"completed after registration (registered at {r['size']} bytes)", key,
                   r["job_id"]))
    audit.record(project, "file.completed_after_registration", r["job_id"], path=key,
                 registered=dict(size=r["size"], mtime_ns=r["mtime_ns"], sha256=r["sha256"], status=r["status"]),
                 completed=dict(size=st[0], mtime_ns=st[1]))
    return True


def stat_many(paths, threads: int = 8) -> dict:
    """{path: (size, mtime_ns) | None}, stat'ed side by side (a network file system answers one at a time slowly)."""
    paths = list(dict.fromkeys(paths))
    if len(paths) < 64:
        return {p: _stat(p) for p in paths}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as ex:
        return dict(zip(paths, ex.map(_stat, paths)))


def _skip(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in SKIP_FILES)


def output_files(project, job) -> list[str]:
    """A finished job's files of record: everything in its folder (maps, models, tables, figures, summary.json) but
    the run's bookkeeping (job.json, logs, live/, temporary files), plus its catalogued maps elsewhere."""
    j = project.job(job) if not hasattr(job, "path") else job
    out = []
    for d, dirs, files in os.walk(j.path):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
        for f in sorted(files):
            if not _skip(f):
                out.append(os.path.join(d, f))
                if len(out) >= MAX_OUTPUTS:
                    return out
    try:
        with project._db() as c:
            for (p,) in c.execute("SELECT path FROM maps WHERE job_id=?", (j.id,)):
                a = _abs(project, p)
                if a not in out and os.path.isfile(a):
                    out.append(a)
    except Exception:                                   # noqa: BLE001 - no map catalog
        pass
    return out


def register_outputs(project, job, expected: bool = True) -> int:
    """A job's results registered (register; expected False: changes since they were hashed are mismatches)."""
    j = project.job(job) if not hasattr(job, "path") else job
    files = output_files(project, j)
    n = register(project, files, j, "output", "result", stats=stat_many(files), expected=expected)
    if not expected:                                   # results recorded before and gone now: missing, entered
        keys = {_key(project, f) for f in files}
        with project._db() as c:
            gone = [r[0] for r in c.execute("SELECT path FROM files WHERE job_id=? AND role='output' AND status IN "
                                            "('done', 'pending')", (j.id,)) if r[0] not in keys]
            for p in gone:
                c.execute("UPDATE files SET status='missing', note='gone when a record was made', checked=? "
                          "WHERE job_id=? AND role='output' AND path=?", (time.time(), j.id, p))
        if gone:
            _flag(project, [(p, "missing (gone when a record was made)") for p in gone])
    stacks = os.path.join(j.path, "stacks.json")          # an imported particle set read in place: its image files
    if os.path.exists(stacks):
        try:
            with open(stacks, encoding="utf-8") as f:
                st = json.load(f).get("stacks") or []
            n += register(project, st, j, "input", "particle stack", stats=stat_many(st))
        except (OSError, ValueError):
            pass
    return n


_PATH_KEYS_SKIP = ("root", "run_host", "lane", "workflow", "made_by", "requested_by")


def param_inputs(params: dict, root: str) -> dict:
    """{setting: path} of a job's parameters that name an existing file outside the project (a gain reference, a map,
    a model, a star file, an MTF file ...)."""
    out = {}

    def look(k, v):
        if isinstance(v, str) and len(v) < 4096 and ("/" in v or "\\" in v) and \
                os.path.splitext(v.lower().rstrip("/"))[1] in INPUT_EXT:
            p = os.path.abspath(os.path.expanduser(v))
            if os.path.isfile(p) and not p.startswith(os.path.abspath(root) + os.sep):
                out[k] = p
        elif isinstance(v, (list, tuple)) and len(v) <= 64:
            for i, x in enumerate(v):
                look(f"{k}[{i}]", x)
    for k, v in (params or {}).items():
        if k not in _PATH_KEYS_SKIP:
            look(k, v)
    return out


def register_param_inputs(project, job) -> dict:
    """The outside files a new job names, registered as its inputs and recorded (import.files)."""
    j = project.job(job) if not hasattr(job, "params") else job
    found = param_inputs(j.params, project.root)
    if found:
        register(project, list(found.values()), j, "input", "setting")
        audit.record(project, "import.files", j, files={k: v for k, v in found.items()},
                     sizes={k: (_stat(v) or (None,))[0] for k, v in found.items()})
    return found


def mark_job(project, job_id: int, status: str, note: str, conn) -> None:
    """A job's result rows when its files went to Trash / were purged (the files are no longer at their paths)."""
    conn.execute("UPDATE files SET status=?, note=? WHERE job_id=? AND role='output' AND status != 'mismatch'",
                 (status, note, int(job_id)))


def rename_job(project, job_id: int, old_dir: str, new_dir: str, conn) -> None:
    """A renamed job's result paths follow its folder."""
    a, b = old_dir.rstrip("/") + "/", new_dir.rstrip("/") + "/"
    conn.execute("UPDATE files SET path = ? || substr(path, ?) WHERE job_id=? AND path LIKE ?",
                 (b, len(a) + 1, int(job_id), a + "%"))


# ---------------------------------------------------------------------------------------------- I/O priority (Linux)
IOPRIO_CLASS_SHIFT = 13
IO_NONE, IO_RT, IO_BE, IO_IDLE = 0, 1, 2, 3
_IOPRIO_SET = {"x86_64": 251, "aarch64": 30, "ppc64le": 273, "ppc64": 273, "riscv64": 30, "s390x": 282}
_IOPRIO_GET = {"x86_64": 252, "aarch64": 31, "ppc64le": 274, "ppc64": 274, "riscv64": 31, "s390x": 283}
_libc = None


def _ioprio(name: str, *args) -> int | None:
    """ioprio_set / ioprio_get on the calling thread (IOPRIO_WHO_PROCESS, who 0 = this task: a thread's own I/O
    context; Python threads are not made with CLONE_IO). None where there is no such call."""
    global _libc
    if not sys.platform.startswith("linux"):
        return None
    nr = (_IOPRIO_SET if name == "set" else _IOPRIO_GET).get(os.uname().machine)
    if nr is None:
        return None
    try:
        if _libc is None:
            import ctypes
            _libc = ctypes.CDLL(None, use_errno=True)
        r = _libc.syscall(nr, 1, 0, *args)
    except (OSError, AttributeError):
        return None
    return None if r < 0 else int(r)


def io_class() -> tuple[int, int] | None:
    """(class, level) of this thread's I/O priority (IO_NONE: the default, best effort by its nice value; its level
    is always 0 here - the kernel derives it from the nice value, and set_io_class cannot set one)."""
    r = _ioprio("get")
    if r is None:
        return None
    cls = r >> IOPRIO_CLASS_SHIFT
    # (a thread that never set its priority reads (none, 4) on older kernels - IOPRIO_NORM - but (none, 0) once it
    # set none again, which is the only none it may set: without this idle_io gave back a different value)
    return (cls, 0) if cls == IO_NONE else (cls, r & ((1 << IOPRIO_CLASS_SHIFT) - 1))


def set_io_class(cls: int, level: int = 0) -> bool:
    """This thread's I/O priority (an unprivileged process may take best effort or idle, not real time)."""
    return _ioprio("set", (cls << IOPRIO_CLASS_SHIFT) | (level if cls in (IO_RT, IO_BE) else 0)) == 0


@contextmanager
def idle_io(on: bool = True):
    """This thread in the idle I/O class for the block, then back to what it had (on False: nothing changes). Only
    around reads that hold no lock: an idle request may wait without bound while the disk is busy."""
    old = io_class() if on else None
    if old is None or not set_io_class(IO_IDLE):
        yield
        return
    try:
        yield
    finally:
        set_io_class(*old)


# ---------------------------------------------------------------------------------------------- yielding to jobs
# the project's jobs that read movies / particle stacks / micrographs from the disk: while one runs here the background
# hasher waits (a MotionCtf went from 2.9 to 5.5 s per movie beside it, both reading one HDD)
YIELD_TO = ("Import", "MotionCtf", "Pick", "DeepPick", "FilamentNet", "TemplateMatch", "Extract", "CtfRefine", "Polish",
            "RefineChain", "AttributeGains", "ImportParticles", "ImportMicrographs", "DownloadEMPIAR", "TomoImport", "TomoMotionCtf",
            "TomoReconstruct", "TomoExtract")
YIELD_POLL_S = 30.0             # looked at again while it waits
YIELD_LOOK_S = 5.0              # inside a long file: looked at no more often than this
BACKGROUND_MBPS = 100.0         # the background hasher's reading speed limit (CELERIS_AUDIT_HASH_MBPS; 0 = none)


def io_jobs(project) -> list[str]:
    """Names of this project's jobs of YIELD_TO running on this machine (cluster jobs read another disk)."""
    with project._db() as c:
        ids = [r[0] for r in c.execute(f"SELECT id FROM jobs WHERE status='running' AND type IN "
                                       f"({','.join('?' * len(YIELD_TO))})", YIELD_TO)]
    out = []
    for i in ids:
        try:
            j = project.job(i)
        except KeyError:
            continue
        if j.params.get("run_device") != "cluster" and project.is_running(j):
            out.append(j.name)
    return out


def yielder(project, log=None, should_stop=None, poll_s: float | None = None):
    """pause(): returns at once while none of io_jobs runs (looked at every YIELD_LOOK_S at most), else waits until
    none does; False when should_stop() said so meanwhile."""
    st = dict(last=-1e18, paused=False)

    def pause() -> bool:
        if time.monotonic() - st["last"] < YIELD_LOOK_S:
            return True
        while True:
            st["last"] = time.monotonic()
            names = io_jobs(project)
            if not names:
                if st["paused"] and log:
                    log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} going on: no movie / particle job runs")
                st["paused"] = False
                return True
            if not st["paused"] and log:
                log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} waiting: {', '.join(names)} reading the disk")
            st["paused"] = True
            end = time.monotonic() + (YIELD_POLL_S if poll_s is None else poll_s)
            while time.monotonic() < end:       # (should_stop looked at every second: a stop is not kept waiting
                if should_stop is not None and should_stop():                        # for the next look at the jobs)
                    return False
                time.sleep(max(0.0, min(1.0, end - time.monotonic())))
    return pause


# ---------------------------------------------------------------------------------------------- hashing
def sha256_file(path: str, mbps: float = 0.0, should_stop=None, idle: bool = False, pause=None) -> str | None:
    """SHA-256 of a file (mbps > 0: read no faster than that, MB/s; idle: each read in the idle I/O class, the rest of
    the thread's work not; pause(): called between reads, may wait - False stops); None when stopped."""
    h = hashlib.sha256()
    t0, n = time.monotonic(), 0
    with open(path, "rb") as f:
        while True:
            with idle_io(idle):
                b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
            n += len(b)
            if mbps > 0:
                ahead = n / (mbps * 1e6) - (time.monotonic() - t0)
                if ahead > 0:
                    time.sleep(ahead)
            if should_stop is not None and should_stop():
                return None
            if pause is not None:
                w = time.monotonic()
                if not pause():
                    return None
                t0 += time.monotonic() - w              # (the wait does not count toward the speed limit)
    return h.hexdigest()


_whole = threading.Lock()       # a file's status and its audit flag, written together: the hasher's end waits for them


def hash_pending(project, limit: int | None = None, budget_s: float | None = None, mbps: float | None = None,
                 should_stop=None, log=None, idle_reads: bool = False, pause=None) -> dict:
    """SHA-256 of pending files, oldest first, each committed when done; files with the same path, size and time
    (a movie registered by two jobs) share one read (idle_reads: the files read in the idle I/O class, the catalog
    never; pause: a yielder's, before each file and between reads). Returns {hashed, bytes, missing, changed, left}."""
    mbps = float(os.environ.get("CELERIS_AUDIT_HASH_MBPS", "0") or 0) if mbps is None else mbps
    t0 = time.monotonic()
    out = dict(hashed=0, bytes=0, missing=0, changed=0, errors=0)
    skip: set = set()
    while True:
        if limit is not None and out["hashed"] >= limit or budget_s is not None and time.monotonic() - t0 > budget_s:
            break
        if should_stop is not None and should_stop():
            break
        if pause is not None and not pause():
            break
        with project._db() as c:
            r = c.execute("SELECT id, path, size, mtime_ns, role, registered FROM files WHERE status='pending' "
                          f"{'AND id NOT IN (' + ','.join(map(str, skip)) + ')' if skip else ''} ORDER BY id LIMIT 1"
                          ).fetchone()
        if r is None:
            break
        fid, path, size, mt, role, reg = r
        p = _abs(project, path)
        st = _stat(p)
        if st is None:
            with _whole:                                # (the status and its audit flag together: _end_with_parent)
                _set(project, path, size, mt, "missing", None, "not found when it was to be hashed")
                _flag(project, [(path, "missing when it was to be hashed")])
            out["missing"] += 1
            continue
        if (size, mt) != st:
            if role == "output" and time.time() - (reg or 0) < OUTPUT_GRACE_S or size is None:
                with project._db() as c:                # (a result still being written: its new size / time)
                    c.execute("UPDATE files SET size=?, mtime_ns=? WHERE path=? AND status='pending' AND size IS ? AND "
                              "mtime_ns IS ?", (*st, path, size, mt))
                size, mt = st
            else:
                with _whole:
                    _set(project, path, size, mt, "mismatch", None,
                         f"changed after it was recorded (size {size} -> {st[0]})")
                    _flag(project, [(path, "changed after it was recorded, before it was hashed")])
                out["changed"] += 1
                continue
        try:
            d = sha256_file(p, mbps, should_stop, idle=idle_reads, pause=pause)
        except OSError as e:
            _set(project, path, size, mt, "error", None, str(e)[:300])
            out["errors"] += 1
            skip.add(fid)
            continue
        if d is None:
            break
        if _stat(p) != (size, mt):                      # changed while it was read: again later
            skip.add(fid)
            continue
        _set(project, path, size, mt, "done", d, None)
        out["hashed"] += 1
        out["bytes"] += size
        if log:
            log(f"{path} {d[:12]}")
    with project._db() as c:
        out["left"] = c.execute("SELECT COUNT(*) FROM files WHERE status='pending'").fetchone()[0]
    return out


def _set(project, path, size, mt, status, digest, note):
    with project._db() as c:
        c.execute("UPDATE files SET status=?, sha256=COALESCE(?, sha256), hashed=CASE WHEN ? IS NULL THEN hashed ELSE ? "
                  "END, note=? WHERE path=? AND status='pending' AND size IS ? AND mtime_ns IS ?",
                  (status, digest, digest, time.time(), note, path, size, mt))


def _flag(project, problems: list[tuple[str, str]]):
    """file.mismatch entries, one per job, for these (path, what) pairs."""
    by: dict = {}
    with project._db() as c:
        for path, what in problems:
            for (jid,) in c.execute("SELECT DISTINCT job_id FROM files WHERE path=?", (path,)):
                by.setdefault(jid, []).append(dict(path=path, problem=what))
    for jid, items in by.items():
        audit.record(project, "file.mismatch", jid, files=items, n=len(items))


def check(project, job=None, rehash: bool = True, log=None, mbps: float = 0.0) -> dict:
    """Read the files of record again (all, or one job's): size, time and - rehash - the SHA-256 against the one
    recorded. A changed or missing file becomes mismatch / missing (file.mismatch per job: a finalised record of its
    job is superseded); the run is recorded (integrity.checked). Returns {checked, ok, mismatch, missing, pending,
    problems: [{path, job, problem}]}."""
    q = "SELECT path, job_id, size, mtime_ns, sha256, status FROM files WHERE status IN ('done', 'pending', 'mismatch', 'missing')"
    a = []
    jid = None
    if job is not None:
        jid = project.job(job).id
        q += " AND job_id=?"
        a.append(jid)
    with project._db() as c:
        rows = c.execute(q, a).fetchall()
    out = dict(checked=0, ok=0, mismatch=0, missing=0, pending=0, problems=[])
    seen: dict = {}
    new_bad = []
    for path, j, size, mt, sha, status in rows:
        if status == "pending":
            out["pending"] += 1
            continue
        out["checked"] += 1
        p = _abs(project, path)
        st = _stat(p)
        if st is None:
            out["missing"] += 1
            out["problems"].append(dict(path=path, job=j, problem="missing"))
            if status != "missing":
                new_bad.append((path, "missing", "missing"))
            continue
        if status in ("mismatch", "missing") and not sha:
            out["mismatch"] += 1
            out["problems"].append(dict(path=path, job=j, problem="changed before it was hashed"))
            continue
        good = True
        if rehash:
            key = (path, st)
            if key not in seen:
                try:
                    seen[key] = sha256_file(p, mbps)
                except OSError:
                    seen[key] = None
            good = seen[key] == sha
        elif st != (size, mt):
            good = False
        if good:
            out["ok"] += 1
            with project._db() as c:
                c.execute("UPDATE files SET checked=?, status='done', size=?, mtime_ns=? WHERE path=? AND job_id IS ? "
                          "AND sha256=?", (time.time(), *st, path, j, sha))
        else:
            out["mismatch"] += 1
            out["problems"].append(dict(path=path, job=j, problem="its content no longer gives its SHA-256"))
            if status != "mismatch":
                new_bad.append((path, "mismatch", "its content no longer gives its recorded SHA-256"))
        if log:
            log(f"{'ok' if good else 'MISMATCH'} {path}")
    if new_bad:
        with project._db() as c:
            for path, status, note in new_bad:
                c.execute("UPDATE files SET status=?, note=?, checked=? WHERE path=?" + (" AND job_id=?" if jid else ""),
                          (status, note, time.time(), path, *([jid] if jid else [])))
        _flag(project, [(p, n) for p, _, n in new_bad])
    audit.record(project, "integrity.checked", jid, rehash=rehash,
                 **{k: v for k, v in out.items() if k != "problems"}, problems=out["problems"][:50])
    return out


def status(project, job=None) -> dict:
    """{counts: {status: n}, bytes, problems: [...]} of all files or one job's (its inputs and results)."""
    q, a = "SELECT status, role, COUNT(*), SUM(size) FROM files", []
    if job is not None:
        q += " WHERE job_id=?"
        a.append(project.job(job).id)
    q += " GROUP BY status, role"
    out = dict(counts={}, roles={}, bytes=0, problems=[])
    with project._db() as c:
        for st, role, n, b in c.execute(q, a):
            out["counts"][st] = out["counts"].get(st, 0) + n
            out["roles"].setdefault(role, {})[st] = n
            out["bytes"] += b or 0
        pq = "SELECT path, job_id, status, note FROM files WHERE status IN ('mismatch', 'missing', 'error')"
        out["problems"] = [dict(path=p, job=j, status=s, note=n) for p, j, s, n in
                           c.execute(pq + (" AND job_id=?" if a else "") + " LIMIT 200", a)]
    n = sum(out["counts"].values())
    bad = sum(out["counts"].get(k, 0) for k in ("mismatch", "missing", "error"))
    out["state"] = "none" if not n else "problems" if bad else "pending" if out["counts"].get("pending") else "ok"
    return out


def files(project, job=None, role: str | None = None, limit: int | None = 2000) -> list[dict]:
    q, a = "SELECT path, job_id, role, kind, size, sha256, status, note FROM files WHERE 1=1", []
    if job is not None:
        q += " AND job_id=?"
        a.append(project.job(job).id)
    if role:
        q += " AND role=?"
        a.append(role)
    q += " ORDER BY id" + (f" LIMIT {int(limit)}" if limit else "")
    with project._db() as c:
        return [dict(path=r[0], job=r[1], role=r[2], kind=r[3], size=r[4], sha256=r[5], status=r[6], note=r[7])
                for r in c.execute(q, a)]


# ---------------------------------------------------------------------------------------------- the background process
_started: dict = {}             # root -> monotonic time of the last look (maybe_start)
_procs: dict = {}               # root -> the hasher processes this process started (stop_started)
_procs_guard = threading.Lock()  # (_procs and _start_locks: held for dict work only, never across a file operation)
_stops = 0                      # stop_started calls so far (a start that ends after one is stopped at once)
_start_locks: dict = {}         # root -> one start at a time for the project (two forced starts each made a process)
HASHER_LOCK_WAIT_S = 120.0      # a hasher started while another still holds the lock (one ending) waits this long for it
PARENT_ENV = "CELERIS_HASHER_PARENT"   # the process that started a hasher: it ends with it (run_hasher) - its pid,
PARENT_START_ENV = "CELERIS_HASHER_PARENT_START"   # and its start (catalogdb._proc_start: a pid reused since is not it)
LOOK_EVERY_S = 60.0


def lock_path(project) -> str:
    return os.path.join(project.root, "audit", "hasher.lock")


def _locked(project) -> bool:
    """A hasher holds this project's lock (a try-lock, let go at once)."""
    from . import flocks as fcntl
    p = lock_path(project)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def enabled() -> bool:
    return os.environ.get("CELERIS_AUDIT_HASH", "background").strip().lower() not in ("off", "0", "no", "false", "none")


def maybe_start(project, force: bool = False) -> bool:
    """The dashboard's loop: a hasher process for this project when files wait and none runs (looked at every
    LOOK_EVERY_S). Returns True when one was started."""
    if project.remote or not enabled():
        return False
    from . import catalogdb
    if catalogdb.write_refusal(project.root):         # (damaged, being repaired, written from another machine)
        return False
    now = time.monotonic()
    if not force and now - _started.get(project.root, -1e9) < LOOK_EVERY_S:
        return False
    _started[project.root] = now
    with project._db() as c:
        if not c.execute("SELECT 1 FROM files WHERE status='pending' LIMIT 1").fetchone():
            return False
    with _procs_guard:
        lk = _start_locks.setdefault(project.root, threading.Lock())
        gen = _stops                                 # (read before the wait: a stop while it waits ends what it starts)
    with lk:                                         # (this project's starts only: a stalled file system of one project
        return _start(project, gen)                  # holds back no other's, nor stop_started)


def _start(project, gen: int) -> bool:
    """maybe_start's process, under the project's start lock; gen: the stop count when the start was asked for."""
    from . import catalogdb
    with _procs_guard:
        if gen != _stops:                            # (stopped while it waited for the start lock)
            return False
        mine = _procs[project.root] = [p for p in _procs.get(project.root, ()) if p.poll() is None]
    if mine or _locked(project):                     # (one of ours still starting: not yet holding the lock)
        return False
    cmd = [sys.executable, "-m", "celeris.integrity", "hash", project.root]
    import shutil
    # low priority by programs that exec the hasher (nice, ionice), never preexec_fn: the dashboard has many threads,
    # and code run between fork and exec there can deadlock (subprocess docs)
    niced = bool(shutil.which("nice")) and os.name == "posix"
    if niced:
        cmd = [shutil.which("nice"), "-n", "19"] + cmd
    if sys.platform.startswith("linux") and shutil.which("ionice"):     # (best effort 7, never idle: its catalog
        cmd = [shutil.which("ionice"), "-c", "2", "-n", "7"] + cmd       # writes; the reads go idle in the process)
    os.makedirs(os.path.join(project.root, "audit"), exist_ok=True)
    log = open(os.path.join(project.root, "audit", "hasher.log"), "ab")
    try:
        kw = dict(stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        env = dict(os.environ)
        pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join([pkg] + [p for p in [env.get("PYTHONPATH")] if p])
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        env[PARENT_ENV] = str(os.getpid())
        st = catalogdb._proc_start(os.getpid())
        env[PARENT_START_ENV] = "" if st is None else str(st)
        proc = subprocess.Popen(cmd, env=child_env(env), **kw)
        with _procs_guard:
            late = gen != _stops                     # (stop_started ran while it was being started: ended too)
            if not late:
                _procs.setdefault(project.root, []).append(proc)
        if late:
            proc.terminate()
            return False
        if not niced and hasattr(os, "setpriority"):      # no nice program: the started process lowered from here
            try:
                os.setpriority(os.PRIO_PROCESS, proc.pid, 19)
            except OSError:
                pass
    finally:
        log.close()
    return True


def stop_started(timeout: float = 5.0) -> None:
    """End the hasher processes this process started that still run (tests/conftest.py after each test, and
    webapp.stop_background). A test's project has "running" jobs whose process is the test's own: its hasher waited
    for them (yielder) as long as the test session lasted, tens of minutes. Hashing goes on where it stopped at the
    next start (each file's result is committed as it comes)."""
    global _stops
    with _procs_guard:
        procs = [p for ps in _procs.values() for p in ps]
        _procs.clear()
        _stops += 1
    procs = [p for p in procs if p.poll() is None]
    for proc in procs:
        proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout)


def _parent_gone(posix: bool | None = None) -> bool:
    """The process that started this hasher (PARENT_ENV, a dashboard) has ended. POSIX: its parent is no longer that
    process (an update's restart execs in the same process: the same parent). Windows (no re-parenting to tell it):
    that pid no longer runs, or runs another process (its start differs from PARENT_START_ENV: Windows reuses pids
    soon)."""
    want = os.environ.get(PARENT_ENV, "").strip()
    if not want.isdigit():
        return False
    if os.name == "posix" if posix is None else posix:
        return os.getppid() != int(want)
    return _parent_ended(int(want), os.environ.get(PARENT_START_ENV, "").strip() or None)


def _parent_ended(pid: int, start: str | None) -> bool:
    """Process pid has ended, or the pid names another process now (its start is not `start`, as str(_proc_start)
    gave it when the hasher was started; None: not known then, the pid alone)."""
    from . import catalogdb
    from .project import is_process_alive
    if not is_process_alive(pid):
        return True
    if start is None:
        return False
    now = catalogdb._proc_start(pid)
    return now is not None and str(now) != start


END_PAIR_WAIT_S = 30.0          # the watch's wait for a file's status + audit flag pair (a catalog that stalls: ended)


def _end_with_parent(every_s: float = 1.0, gone=None, end=None, pair_s: float | None = None):
    """The hasher's watch on its dashboard, in a thread of its own: once that has ended the process ends at once,
    letting its lock go - also while a read of a stalled file system blocks the hashing thread (the stop it checks
    between reads came only after the read; the next dashboard's hasher could not have the lock meanwhile). Each
    file's result is committed as it comes (an interrupted catalog transaction is rolled back)."""
    gone = gone or (lambda: _parent_gone())
    end = end or os._exit
    while True:
        time.sleep(every_s)
        if gone():                                  # (at once: no line written first - a log on a full or stalled
            got = _whole.acquire(timeout=END_PAIR_WAIT_S if pair_s is None else pair_s)   # disk kept it from
            try:                                    # ending; not between a file's status and its audit flag, unless
                end(0)                              # the catalog stalls there: its lock is let go all the same)
            finally:
                if got:
                    _whole.release()
            return


def run_hasher(root: str) -> int:
    """python -m celeris.integrity hash ROOT: hash every pending file of the project, holding its lock (one at a
    time); ends when none is left, or when the dashboard that started it has ended (_parent_gone: the next dashboard
    starts it again, where it stopped). Before, it outlived its dashboard - also waiting, for as long as they ran, for
    jobs reading the disk (yielder)."""
    if (io_class() or (IO_NONE, 0))[0] == IO_IDLE:  # (started idle - by a dashboard of an older version: its catalog
        set_io_class(IO_BE, 7)                      # transactions must not starve; the reads go idle in hash_pending)
    from .project import Project
    prj = Project(root)
    from . import flocks as fcntl
    p = lock_path(prj)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
    from . import catalogdb                         # (the catalog writer rules: it stops when the catalog may no longer
    stop = lambda: _parent_gone() or bool(catalogdb.write_refusal(prj.root))   # be written - damaged, a repair,
    # another machine's - and when its dashboard has ended)
    end = time.monotonic() + HASHER_LOCK_WAIT_S
    while True:                                     # (another hasher holds it - one ending, its dashboard gone: waited
        try:                                        # for, not given up at once)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if time.monotonic() >= end or stop():
                print("another hasher runs for this project", flush=True)
                os.close(fd)
                return 0
            time.sleep(1.0)
    audit.set_default("integrity")
    t0 = time.time()
    if stop():
        print(f"not hashing: {catalogdb.write_refusal(prj.root) or 'the dashboard that started it has ended'}",
              flush=True)
        os.close(fd)
        return 0
    say = lambda m: print(m, flush=True)
    mbps = os.environ.get("CELERIS_AUDIT_HASH_MBPS", "").strip()
    res = hash_pending(prj, should_stop=stop, idle_reads=True, mbps=float(mbps) if mbps else BACKGROUND_MBPS,
                       pause=yielder(prj, say, stop) if os.environ.get("CELERIS_AUDIT_HASH_YIELD", "on").strip().lower()
                       not in ("off", "0", "no", "false") else None)
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} hashed {res['hashed']} files, {res['bytes'] / 1e9:.2f} GB in "
          f"{time.time() - t0:.0f} s; {res['left']} left, {res['missing']} missing, {res['changed']} changed", flush=True)
    os.close(fd)
    return 0


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m celeris.integrity")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hash", help="hash the pending files of a project")
    h.add_argument("root")
    c = sub.add_parser("check", help="read the files of record again and compare")
    c.add_argument("root")
    c.add_argument("--job", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "hash":
        if os.environ.get(PARENT_ENV, "").strip():          # (started by a dashboard: it ends with it, _end_with_parent;
            threading.Thread(target=_end_with_parent, name="hasher-parent", daemon=True).start()   # by hand: never)
        return run_hasher(a.root)
    from .project import Project
    r = check(Project(a.root), a.job, log=print)
    print(json.dumps({k: v for k, v in r.items() if k != "problems"}))
    return 1 if r["mismatch"] or r["missing"] else 0


if __name__ == "__main__":
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    sys.exit(main())


def refresh(project, job, path: str) -> None:
    """A registered result that Celeris itself wrote again (Project.write_summary of a finished job): its row takes the
    new size and time, pending a new SHA-256. Only a row already there (a job finished before the trail: none) and in a
    good state (pending / done / error): a recorded mismatch or missing file is evidence and stays, as do trashed /
    purged rows."""
    k = _key(project, path)
    st = _stat(path)
    if st is None:
        return
    with project._db() as c:
        c.execute("UPDATE files SET size=?, mtime_ns=?, sha256=NULL, status='pending', hashed=NULL, registered=?, "
                  "note='written again by its job' WHERE path=? AND job_id=? AND role='output' AND "
                  "status IN ('pending', 'done', 'error') AND (size IS NOT ? OR mtime_ns IS NOT ?)", (*st, time.time(), k, int(job.id), *st))
