# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project catalog's file (project.db, SQLite): how it is opened, who may write it, its backups, its checks, its
repair and, as a last resort, its rebuild from the job folders (docs/project-design.md "The catalog's file").

Journal mode. SQLite's WAL journal keeps its index in a shared-memory file (-shm) and relies on memory maps and POSIX
locks being coherent between processes; its documentation says WAL does not work over a network file system. A
project on BeeGFS written by a dashboard, API scripts and a second session on one login node got "database disk image
is malformed" (bad pages in the chunks table and the jobs B-tree). So a catalog on a network file system (fsinfo.py:
NFS, BeeGFS, Lustre, GPFS, SMB, 9p / a Windows drive, fuse ...) uses the rollback journal (journal_mode DELETE) with
synchronous FULL; on a local disk WAL stays. A catalog on a network file system is never written in WAL: an
existing WAL catalog is switched by a connection that finds itself the only one (SQLite checkpoints the WAL into the
file and refuses the switch while another connection holds it). A connection that is not alone stays in WAL for
reading only - every statement goes through a gate (Connection / _Cursor), and its first one that may write waits for
the switch with backoff (SWITCH_WAIT_S 60 s; the dashboard's reader closes meanwhile) or raises CatalogRefused naming
the holder, nothing written; for REFUSE_HOLD_S after that the process's writes are refused at once. A copy made by
Celeris (copy_catalog, backup, backup-catalog, copy-project, repair, rebuild) is written in the rollback journal: a
plain sqlite3 .backup inherits the source's WAL flag. CELERIS_CATALOG_JOURNAL=wal / delete overrides the choice.

Who writes. On a network file system the catalog is written from one machine: the one whose dashboard serves the
project (.catalog-owner.json, renewed every OWNER_BEAT_S). A process on another machine opens it read-only and any
write is refused with CatalogRefused, naming that dashboard. Processes on the dashboard's own machine (its jobs, API
scripts, MCP) write as before: SQLite's own locks serialise them there (rollback journal, one kernel's locks). Cluster
nodes never open project.db (cluster.py). CELERIS_CATALOG_LEASE=off turns the check off.

Damage. quick_check when a dashboard or cel.open opens a project, a full integrity_check of a fresh copy hourly in the
dashboard (backup), and quick_check when a query reports a malformed file. A damaged catalog gets catalog-damaged.json
in the project: every process then opens it read-only (writes refused with the reason), the dashboard shows a banner.
repair() (celeris repair-catalog ROOT, Project.repair_catalog, the banner's button): writers stopped, the damaged
files copied aside (backups/damaged-<time>/, never deleted), rows recovered (sqlite3's .recover, else a row-by-row
salvage), rows lost for jobs that the latest intact backup holds filled back by primary key, job rows missing for job
folders made from their job.json, checked, swapped in, recorded (repair.json there, backups/repairs.jsonl).

Backups: SQLite's online backup API (a consistent copy while others write) into a temporary file on this machine's
disk, checked there, copied into <project>/backups/project-YYYYmmdd-HHMMSS.db (-2, -3 ... within a second: a backup
never replaces another; older ones are named to the minute) under a temporary name and renamed: every
BACKUP_EVERY_S while a dashboard runs and the catalog changed, and after a job ends (at most every AFTER_JOB_S).
The newest KEEP_RECENT are kept, and the newest of each of the last KEEP_DAYS days.

rebuild() (celeris rebuild-catalog ROOT): a new catalog from the folders alone - jobs from jobs/*/job.json (+
summary.json; Trash/ as deleted), movies from the Import jobs' movies.npz, micrographs from MotionCtf Stats files,
picks and particle chunks from the jobs' tables - and a list of what could not be made again.
"""
from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from urllib.parse import quote

from . import fsinfo
from . import pathmap

DB_NAME = "project.db"
BACKUPS = "backups"                 # <project>/backups/: catalog backups, damaged files set aside, the repair record
DAMAGED = "catalog-damaged.json"    # <project>/: the catalog failed a check (writes refused until repaired)
REPAIRING = ".catalog-repair.json"  # <project>/: a repair runs (writes refused meanwhile)
REPAIR_LOCK = ".catalog-repair.lock"  # <project>/: flock'ed while a repair / rebuild takes or judges the marker
CATALOG_SWITCH = ".catalog-switch.lock"   # <project>/: the WAL switch's waiter lock where this machine has no turn folder
CLAIM_WAIT_S = 10.0                 # how long taking the marker waits for another process's look (milliseconds)
OWNER = ".catalog-owner.json"       # <project>/: the dashboard that serves the project (network file systems; a served
                                    # dashboard's on any: other_dashboard)
JOURNAL_ENV = "CELERIS_CATALOG_JOURNAL"
LEASE_ENV = "CELERIS_CATALOG_LEASE"
BACKUP_ENV = "CELERIS_CATALOG_BACKUPS"     # off: no automatic backups (after_job, care; tests/conftest.py sets it)
BUSY_S = 30.0                       # how long a connection waits for another's lock (sqlite3.connect timeout)
CHECK_TTL_S = 1.0                   # the refusal (markers, owner) is looked at again after this long, per process
OWNER_BEAT_S = 30.0                 # the dashboard renews its owner record this often
OWNER_STALE_S = 600.0               # ... and another machine takes it for gone after this long (clocks of a login
                                    # node, cluster nodes and a parallel file system were seen ~2 min apart)
BACKUP_EVERY_S = 900.0              # a dashboard backs the catalog up this often (when it changed)
AFTER_JOB_S = 300.0                 # a job that ends backs it up unless a backup is younger than this
FULL_CHECK_S = 3600.0               # a dashboard's backup copy gets a full integrity_check this often (else quick)
KEEP_RECENT, KEEP_DAYS = 24, 7
SUSPECT_GAP_S = 60.0                # a malformed-file error is checked (quick_check) at most this often per project
DAMAGE_WORDS = ("malformed", "not a database", "disk image", "corrupt")


class CatalogRefused(RuntimeError):
    """A write to a catalog this process may not write: damaged, being repaired, or served by a dashboard on another
    machine (the message says which and what to do)."""


class CatalogMissing(CatalogRefused):
    """The catalog of a project opened earlier is gone (its folder moved or deleted): nothing is read from or written to
    the path, and no empty catalog is made there (a read-write connection would make one)."""


class CatalogBusy(RuntimeError):
    """repair / rebuild: other processes still have the catalog open."""


# ---------------------------------------------------------------------------------------------- small helpers
def _host() -> str:
    return socket.gethostname()


def _proc_start(pid: int):
    """The process's start: clock ticks since boot (Linux), its creation time (Windows: GetProcessTimes), None when unknown.
    With the pid it names one process: Windows reuses pids soon, and a dashboard record without it read a later
    process with the same pid as that dashboard (a project refused as "served by another dashboard")."""
    if os.name == "nt":
        from .project import _process_started
        t = _process_started(pid)
        return None if t is None else round(t, 3)
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            s = f.read()
        return int(s[s.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _alive(rec: dict) -> bool:
    """The process of a record ({host, pid, start}) still runs (on this host: else assumed so)."""
    if rec.get("host") != _host():
        return True
    from .project import is_process_alive
    pid = int(rec.get("pid") or 0)
    if not is_process_alive(pid):
        return False
    st = rec.get("start")
    if st is not None:
        return _proc_start(pid) in (None, st)
    # a record without its process's start (written on Windows by earlier versions): the process with that pid now must have started
    # before the record was first written, else the pid was reused (seen: a closed dashboard's pid taken within the hour
    # by a new dashboard's own launcher, which then deferred to the stale record and never recorded itself)
    from .project import _process_started
    born, first = _process_started(pid), rec.get("since") or rec.get("time")
    try:
        return born is None or not first or born <= float(first) + 2.0
    except (TypeError, ValueError):
        return True


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _write_json(path: str, d: dict):
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    pathmap.replace(tmp, path)


def _me() -> dict:
    return dict(host=_host(), pid=os.getpid(), start=_proc_start(os.getpid()), time=time.time())


def _root_of(db_path: str) -> str:
    return os.path.dirname(os.path.abspath(db_path))


def file_uri(path: str, nt: bool | None = None, **params) -> str:
    """An SQLite URI for a file: the absolute path percent-encoded (a literal %, ?, # in a folder name stays itself),
    "file:///C:/..." for a Windows path (nt: the path's flavour, default this machine's), params as the query."""
    nt = os.name == "nt" if nt is None else nt
    if nt == (os.name == "nt"):
        path = os.path.abspath(path)
    if nt:
        path = path.replace("\\", "/")
        path = path if path.startswith("/") else "/" + path            # C:/x -> /C:/x; //server/share stays
        body = quote(path, safe="/:")
    else:
        body = quote(path, safe="/")
    return "file://" + body + ("?" + "&".join(f"{k}={v}" for k, v in params.items()) if params else "")


def _ro_uri(path: str) -> str:
    return file_uri(path, mode="ro")


def snapshot(db_path: str, dst: str, timeout: float = 5.0):
    """A consistent copy of a catalog into dst (a private file), through SQLite's online backup API from a read-only
    connection: commits still in a WAL are in it, the catalog is not written."""
    s = sqlite3.connect(_ro_uri(db_path), uri=True, timeout=timeout)
    t = sqlite3.connect(dst)
    try:
        s.backup(t)
        t.execute("PRAGMA journal_mode=DELETE")
        t.commit()
    finally:
        t.close()
        s.close()


def looks_damaged(e: BaseException) -> bool:
    """An sqlite3 error that says the file itself is bad (not a lock, not a missing table)."""
    return isinstance(e, sqlite3.DatabaseError) and any(w in str(e).lower() for w in DAMAGE_WORDS)


# ---------------------------------------------------------------------------------------------- journal mode
_network: dict = {}         # folder -> on a network file system (once per process: mounts do not move under a project)
_pending: set = set()       # catalogs still in WAL that should leave it (no connection found itself alone yet)
_walheld: dict = {}         # catalog -> (monotonic time until which writes are refused at once, the message)
SWITCH_WAIT_S = 60.0        # a write to a WAL catalog on a network file system waits this long for the switch
REFUSE_HOLD_S = 15.0        # ... and once that failed, writes of this process are refused at once for this long
TURN_POLL_S = (0.001, 0.004)    # a writer waiting for its turn (rollback journal) looks again after a pause in this range
WRITE_WORDS = ("INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP", "ALTER", "BEGIN", "SAVEPOINT", "REINDEX",
               "VACUUM", "ANALYZE", "ATTACH", "DETACH")


def on_network(path: str) -> bool:
    d = os.path.dirname(os.path.abspath(path)) if not os.path.isdir(path) else os.path.abspath(path)
    v = _network.get(d)
    if v is None:
        v = _network[d] = fsinfo.on_network(d)
    return v


def journal_for(db_path: str) -> str:
    """"wal" or "delete": the journal mode a catalog at db_path should use (CELERIS_CATALOG_JOURNAL overrides)."""
    env = (os.environ.get(JOURNAL_ENV) or "auto").strip().lower()
    if env in ("wal", "delete"):
        return env
    return "delete" if on_network(db_path) else "wal"


def migration_pending(db_path: str) -> bool:
    """The catalog is still in WAL though its file system wants the rollback journal: a holder of a long-lived
    connection (the dashboard's reader) closes it now and then so a switch can find itself alone."""
    return os.path.abspath(db_path) in _pending


def wal_refusal(db_path: str) -> str:
    """Why this process refuses writes to a catalog left in WAL on a network file system now ("" when it does not)."""
    hit = _walheld.get(os.path.abspath(db_path))
    return hit[1] if hit is not None and time.monotonic() < hit[0] else ""


_LOCAL_PRAGMAS = ("BUSY_TIMEOUT", "SYNCHRONOUS", "CACHE_SIZE", "TEMP_STORE", "QUERY_ONLY", "MMAP_SIZE",
                  "CASE_SENSITIVE_LIKE")    # settings of the connection itself, never written to the file
_WRITE_PRAGMAS = ("OPTIMIZE", "INCREMENTAL_VACUUM", "WAL_CHECKPOINT")
_DML = re.compile(r"\b(INSERT|UPDATE|DELETE|REPLACE)\b", re.I)


def _writes(sql: str) -> bool:
    """A statement that may change the file: by its first word (WITH ...: any INSERT / UPDATE / DELETE / REPLACE in
    it); a PRAGMA with a value (not the connection's own settings) or one that writes (optimize, a checkpoint ...)."""
    t = sql.lstrip()
    while t.startswith(("--", "/*")):
        t = (t.split("\n", 1)[1] if t.startswith("--") and "\n" in t else
             t.split("*/", 1)[1] if t.startswith("/*") and "*/" in t else "").lstrip()
    w = t[:12].split(None, 1)[0].upper() if t else ""
    if w in WRITE_WORDS:
        return True
    if w == "WITH":
        return bool(_DML.search(t))
    if w == "PRAGMA":
        name = re.split(r"[\s=(;]", t[6:].strip().upper(), maxsplit=1)[0].split(".")[-1]
        return name in _WRITE_PRAGMAS or ("=" in t and name not in _LOCAL_PRAGMAS)
    return False


class _Cursor(sqlite3.Cursor):
    """A cursor of a catalog connection: a statement that may write, on a connection still in WAL on a network file
    system, first has the connection leave WAL (_leave_wal) - or is refused before anything is written; in the rollback
    journal it first takes this machine's writer's turn (_turn_take)."""

    def execute(self, sql, parameters=(), /):
        c = self.connection
        _gate(c, sql)
        if _plain_read(c, sql):
            return _read_polled(c, super().execute, sql, parameters)
        return _write(c, self, sql, super().execute, sql, parameters)

    def executemany(self, sql, seq, /):
        c = self.connection
        _gate(c, sql)
        return _write(c, self, sql, super().executemany, sql, seq)

    def executescript(self, script, /):
        c = self.connection
        _gate(c, "CREATE")
        return _write(c, self, "CREATE", super().executescript, script)


class _ReadCursor(_Cursor):
    """A cursor of a catalog connection in the rollback journal: it knows whether rows of its last statement are still
    to be read (_reading: the statement then holds SQLite's shared lock, which a writer's turn must not wait on)."""
    _reading = False

    def execute(self, sql, parameters=(), /):
        self._reading = False
        r = super().execute(sql, parameters)
        if self.description is not None:            # (rows to read: until read to the end, closed or run again)
            self._reading = True
            _readers(self.connection).add(self)
        return r

    def executemany(self, sql, seq, /):
        self._reading = False
        return super().executemany(sql, seq)

    def executescript(self, script, /):
        self._reading = False
        return super().executescript(script)

    def __next__(self):
        try:
            return super().__next__()
        except StopIteration:
            self._reading = False
            raise

    def fetchone(self):
        r = super().fetchone()
        if r is None:
            self._reading = False
        return r

    def fetchmany(self, size=None):
        n = self.arraysize if size is None else size
        r = super().fetchmany(n)
        if n > 0 and len(r) < n:
            self._reading = False
        return r

    def fetchall(self):
        r = super().fetchall()
        self._reading = False
        return r

    def close(self):
        self._reading = False
        return super().close()


class Connection(sqlite3.Connection):
    """A catalog connection (connect): its cursors are _Cursor (_ReadCursor in the rollback journal), and execute /
    executemany / executescript go through one (CPython's own shortcuts would not), so every statement passes the gate;
    pandas' readers take it for the sqlite3 connection it is. The end of a transaction (commit, rollback, the context
    manager, close) gives this machine's writer's turn back."""
    _guard = None           # (catalog path, busy ms) while the file is in WAL on a network file system
    _in_gate = False
    _turn = None            # the catalog's key while the file is in the rollback journal (writers take turns)
    _turn_wait = BUSY_S     # how long a writer waits for its turn (the connection's busy timeout)
    _turn_fd = None         # the open turn file (flock'ed while this connection holds the turn)
    _turn_qfd = None        # the open queue file (flock'ed while this connection waits for the turn)
    _turn_held = False
    _turn_readers = None    # this connection's _ReadCursors (weak): one with rows still to read holds the shared lock

    def cursor(self, factory=None):
        return super().cursor(factory or (_Cursor if self._turn is None else _ReadCursor))

    def execute(self, sql, parameters=(), /):
        return self.cursor().execute(sql, parameters)

    def executemany(self, sql, seq, /):
        return self.cursor().executemany(sql, seq)

    def executescript(self, script, /):
        return self.cursor().executescript(script)

    def commit(self):
        try:
            return super().commit()
        finally:
            _turn_done(self)

    def rollback(self):
        try:
            return super().rollback()
        finally:
            _turn_done(self)

    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            _turn_done(self)

    def close(self):
        try:
            return super().close()
        finally:
            _turn_close(self)


# ---------------------------------------------------------------------------------------------- the writer's turn
# A catalog in the rollback journal (a network file system) is written by the processes of one machine (the dashboard
# that serves it, its jobs, API scripts). SQLite's own wait for its write lock polls with a growing pause (up to 0.1 s),
# so a writer that has waited a while loses every release to one that asks within a millisecond: on GPFS (transactions
# holding the lock 0.1-0.3 s median, up to 5 s) one of four writers in a loop waited out the whole busy timeout (30 s)
# while the others committed, and failed "database is locked".
# So a statement that takes SQLite's write lock first takes this machine's turn: flocks on two files of a fixed local
# folder per catalog (TURN_DIR) - the queue (.queue), then the turn itself (.writer, held until the transaction ends),
# the queue given back once the turn is taken - each looked at again every 1-4 ms, which every waiter does alike. The
# one waiter holding the queue is the only one asking for the turn, so a writer that gives the turn back and asks
# again at once queues behind it.
# The turn is a fairness aid only, never a new way for a write to fail: a turn that does not come within the busy
# timeout (held by a connection without SQLite's lock: a forgotten one, another user's process - any local user can
# open and flock the files, which needs read permission only) costs that wait, then the statement goes on with SQLite's
# own wait for the rest (at least TURN_REST_S). A connection that may hold SQLite's shared lock - inside a transaction
# that has not written yet, or with rows of a read still to read - only tries the turn once (the turn's holder needs
# that lock gone to commit) and otherwise goes on with SQLite's own wait, which refuses it at once while another writes.
# Turns are off (SQLite's own wait alone) when TURN_DIR is on a network file system or cannot be made.
_NO_TURN = ("BEGIN", "SAVEPOINT", "ATTACH", "DETACH")   # (a deferred BEGIN / SAVEPOINT takes no lock yet)
TURN_DIR = "/var/tmp/celeris-catalog-turns"     # this machine's turn files (not $TMPDIR: per job under a batch system)
TURN_REST_S = 1.0       # a write whose turn did not come within its busy timeout still waits this long for SQLite's lock
_turn_dirs: dict = {}   # TURN_DIR -> that folder, or "" when turns are off there (checked once per process)
_turn_conns = weakref.WeakSet()     # connections with open turn files (a forked child forgets them)


def turn_dir() -> str:
    """This machine's folder of turn files (TURN_DIR), "" when turns are off."""
    d = TURN_DIR
    got = _turn_dirs.get(d)
    if got is None:
        got = _turn_dirs[d] = _check_turn_dir(d)
    return got


def _check_turn_dir(d: str) -> str:
    """d when it can hold the turn files: a folder (not a link) on a local file system this user can add files to,
    made 1777 when missing (every user adds files, none removes another's); "" otherwise."""
    import stat
    try:
        if fsinfo.on_network(d):
            return ""
        try:
            os.mkdir(d, 0o1777)
            os.chmod(d, 0o1777)                       # (whatever the umask)
        except FileExistsError:
            pass
        if not stat.S_ISDIR(os.lstat(d).st_mode) or fsinfo.on_network(d) or not os.access(d, os.W_OK | os.X_OK):
            return ""
    except OSError:
        return ""
    return d


def _turn_base(key: str) -> str:
    import hashlib
    d = turn_dir()
    return os.path.join(d, hashlib.sha1(os.path.realpath(key).encode()).hexdigest()[:16]) if d else ""


def _turn_open(key: str):
    """The (turn, queue) file descriptors of catalog key, None when turns are off for it."""
    base = _turn_base(key)
    if not base:
        return None
    fds = []
    for what in ("writer", "queue"):
        fd = _turn_file(f"{base}.{what}")
        if fd is None:                                # (another user's file this user may not open: its own)
            fd = _turn_file(f"{base}.{what}.u{os.getuid()}")
        if fd is None:
            for x in fds:
                os.close(x)
            return None
        fds.append(fd)
    return tuple(fds)


def _turn_file(path: str):
    """A turn file opened read-only (a flock needs no more), made 0644 if missing; an existing one opened without
    O_CREAT (in a sticky folder Linux's fs.protected_regular refuses O_CREAT on another user's file). Never through a
    link, never anything but a regular file (a FIFO there would block the open). None when it cannot be opened."""
    import stat
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    for _ in range(3):
        try:
            fd = os.open(path, flags)
        except FileNotFoundError:
            try:
                fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                continue                              # (made by another process just now: opened as it is)
            except OSError:
                return None
            try:
                os.fchmod(fd, 0o644)                  # (the umask may have taken read away from other users)
            except OSError:
                pass
        except OSError:
            return None
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                return fd
        except OSError:
            pass
        os.close(fd)
        return None
    return None


def _flock_until(fd, end: float, once: bool = False) -> bool | None:
    """flock fd (exclusive), looking again every TURN_POLL_S until monotonic time `end`: True taken, False not in time,
    None when the folder has no flock."""
    import fcntl
    import random
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            pass
        except OSError:
            return None
        if once or time.monotonic() >= end:
            return False
        time.sleep(random.uniform(*TURN_POLL_S))


def _unlock(fd):
    if fd is None:
        return
    try:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)
    except (ImportError, OSError):
        pass


def _takes_write_lock(sql: str) -> bool:
    if not _writes(sql):
        return False
    words = sql.lstrip().upper().split(None, 2)
    if words and words[0] in _NO_TURN:
        return words[0] == "BEGIN" and len(words) > 1 and words[1].rstrip(";") in ("IMMEDIATE", "EXCLUSIVE")
    return True


def _readers(c):
    r = c._turn_readers
    if r is None:
        r = c._turn_readers = weakref.WeakSet()
    return r


def _reads_open(c, cur=None) -> bool:
    """c has a cursor other than cur with rows still to read (its statement holds SQLite's shared lock)."""
    r = getattr(c, "_turn_readers", None)
    return bool(r) and any(x is not cur and x._reading for x in list(r))


def _busy_wait(c, seconds: float):
    try:                                              # (sqlite3's own execute: no gate, no turn for a local setting)
        sqlite3.Connection.execute(c, f"PRAGMA busy_timeout={max(0, int(seconds * 1000))}")
    except sqlite3.Error:
        pass


def _write(c, cur, sql, run, *args):
    """run(*args) - a statement of c through cursor cur - after taking this machine's writer's turn when the statement
    takes SQLite's write lock (_turn_take); the turn given back when c's transaction has ended (_turn_done)."""
    took = None
    try:
        took = _turn_take(c, sql, cur)
        if took is None or took is True:
            return run(*args)
        _busy_wait(c, took)                           # (no turn in time: SQLite's own wait for the rest)
        try:
            return run(*args)
        finally:
            _busy_wait(c, c._turn_wait)
    except sqlite3.OperationalError as e:
        if took is True and busy(e):                  # (this statement got no write lock: the turn is not kept while
            _turn_release(c)                          # its transaction waits to be rolled back)
        raise
    finally:
        _turn_done(c)


def _turn_take(c, sql: str, cur=None):
    """This machine's writer's turn for c before sql: True taken; a number: not taken within c's busy timeout - the
    statement goes on with SQLite's own wait for that many seconds; None: no turn (none needed, held already, tried
    once only, or turns off)."""
    key = getattr(c, "_turn", None)
    if key is None or c._turn_held or c._in_gate or not _takes_write_lock(sql):
        return None
    try:
        import fcntl  # noqa: F401
    except ImportError:                              # (Windows: SQLite's own wait alone)
        c._turn = None
        return None
    if c._turn_fd is None:
        fds = _turn_open(key)
        if fds is None:                               # (no folder for turn files: SQLite's own wait alone)
            c._turn = None
            return None
        c._turn_fd, c._turn_qfd = fds
        _turn_conns.add(c)
    wait = float(c._turn_wait)
    end = time.monotonic() + wait
    once = c.in_transaction or _reads_open(c, cur)    # (one try, no queue: see above)
    try:
        if once:
            got = _flock_until(c._turn_fd, end, once=True)
        else:
            got = _flock_until(c._turn_qfd, end)
            if got:
                try:
                    got = _flock_until(c._turn_fd, end)
                finally:
                    _unlock(c._turn_qfd)
        if got:
            c._turn_held = True
            return True
    except BaseException:                             # (an interrupt between a flock and the flag: nothing kept)
        _unlock(c._turn_qfd)
        if not c._turn_held:
            _unlock(c._turn_fd)
        raise
    if got is None:                                   # (no flock in this folder: SQLite's own wait alone)
        c._turn = None
        _turn_close(c)
        return None
    if once:
        return None
    return max(end - time.monotonic(), min(TURN_REST_S, wait))


# Reads take no turn (in the rollback journal they wait only while a writer commits, not for its whole transaction),
# but SQLite's growing pause starves them the same way once writers follow each other at once: on GPFS with the turn,
# one of four writers' SELECT waited out 30 s in 1 of 3 runs. So a plain read on such a connection asks SQLite with a
# 2 ms timeout and looks again after 1-4 ms for the first READ_FAST_S, then after 10-20 ms (each look is a lock request
# to the network file system), until the busy timeout.
READ_LOOK_MS = 2
READ_FAST_S = 0.05
READ_POLL_S = (0.010, 0.020)


def _plain_read(c, sql: str) -> bool:
    if getattr(c, "_turn", None) is None or c._turn_held or c._in_gate:
        return False
    w = sql.lstrip()[:7].upper()
    return w.startswith(("SELECT", "WITH")) and not _writes(sql)


def _read_polled(c, run, sql, parameters):
    import random
    wait = float(c._turn_wait)
    t0 = time.monotonic()
    _busy_wait(c, READ_LOOK_MS / 1000.0)
    try:
        while True:
            try:
                return run(sql, parameters)
            except sqlite3.OperationalError as e:
                now = time.monotonic() - t0
                if not busy(e) or now >= wait:
                    raise
            time.sleep(random.uniform(*(TURN_POLL_S if now < READ_FAST_S else READ_POLL_S)))
    finally:
        _busy_wait(c, wait)


def _turn_done(c):
    """The turn given back when c's transaction has ended (its statement ran outside one, or committed / rolled back)."""
    if not getattr(c, "_turn_held", False):
        return
    try:
        if c.in_transaction:
            return
    except sqlite3.Error:                             # (closed)
        pass
    _turn_release(c)


def _turn_release(c):
    c._turn_held = False
    _unlock(c._turn_fd)


def _turn_close(c):
    _turn_release(c)
    fds, c._turn_fd, c._turn_qfd = (c._turn_fd, c._turn_qfd), None, None
    _turn_conns.discard(c)
    for fd in fds:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _turns_forget_in_fork():
    """A forked child neither keeps nor gives back its parent's turns: the inherited turn files are closed without an
    unlock (a flock belongs to the open file, still open in the parent; one the parent no longer has is freed), so a
    close of the parent's connection in the child frees no turn of the parent's, and the child does not hold one after
    the parent has died."""
    global _turn_conns
    for c in list(_turn_conns):
        fds, c._turn_fd, c._turn_qfd, c._turn_held = (c._turn_fd, c._turn_qfd), None, None, False
        for fd in fds:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
    _turn_conns = weakref.WeakSet()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_turns_forget_in_fork)


def _gate(c, sql: str):
    g = getattr(c, "_guard", None)
    if g is None or getattr(c, "_in_gate", False) or not _writes(sql):
        return
    _leave_wal(c, *g)


def _switch(c, want: str, busy_ms: int, wait_ms: int = 0) -> str:
    """One attempt to put the file in journal mode `want` (SQLite takes it only with no other connection holding the
    file, checkpointing a WAL first): the mode it is in after."""
    c._in_gate = True
    try:
        c.execute(f"PRAGMA busy_timeout={int(wait_ms)}")
        try:
            return str(c.execute(f"PRAGMA journal_mode={want.upper()}").fetchone()[0]).lower()
        except sqlite3.OperationalError as e:
            c._switch_error = str(e)
            try:                                     # (refused: the mode it is still in)
                return str(c.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            except sqlite3.Error:
                return ""
        finally:
            try:
                c.execute(f"PRAGMA busy_timeout={int(busy_ms)}")
            except sqlite3.Error:
                pass
    finally:
        c._in_gate = False


def _who_holds(db_path: str) -> str:
    """The processes holding the catalog, as words for a message: /proc (this machine, this user) and the owner record."""
    out = []
    for pid in holders(db_path):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            cmd = ""
        me = " (this process: another of its connections)" if pid == os.getpid() else ""
        out.append(f"pid {pid}{me}" + (f" ({cmd[:120]})" if cmd and not me else ""))
    o = owner(_root_of(db_path))
    if o and _owner_live(o) and not (o.get("host") == _host() and int(o.get("pid") or 0) in holders(db_path)):
        out.append(f"the dashboard on {o.get('host')} (pid {o.get('pid')})")
    return "; ".join(out) or "another process (not visible from here: another user's, or on another machine)"


def _leave_wal(c, db_path: str, busy_ms: int):
    """A write is about to go through c, whose catalog is in WAL on a network file system: the switch to the rollback
    journal tried again with backoff for SWITCH_WAIT_S (the dashboard's reader closes while a switch is pending; a job
    ends its transaction in seconds). Done: the write goes on. Not done: CatalogRefused naming the holder - nothing was
    written - and further writes of this process are refused at once for REFUSE_HOLD_S."""
    key = os.path.abspath(db_path)
    msg = wal_refusal(key)
    if msg:
        raise CatalogRefused(msg)
    lk = _waiter_lock(key)                           # one waiter per machine: another one waiting too would hold the
    if lk is None:                                    # file open against it (two waiters: neither could switch)
        who = ""
        try:
            with open(_waiter_path(key), encoding="utf-8") as f:
                who = f.read().strip()
        except OSError:
            pass
        raise CatalogRefused(f"the project catalog {db_path} is in WAL on a network file system and being switched to "
                             f"the rollback journal by another process or thread ({who or 'of this machine'}); nothing "
                             "was written: try again in a moment")
    try:
        _wait_switch(c, db_path, key, busy_ms)
    finally:
        try:
            lk.close()
        except OSError:
            pass


def _waiter_path(key: str) -> str:
    """The waiter's lock file of catalog key: in this machine's fixed local folder of turn files (TURN_DIR), never
    $TMPDIR - a batch system gives each job its own (so two jobs of one node were two waiters), and on some clusters
    (GPFS) it is on the parallel file system, shared between nodes; where turns are off (TURN_DIR on a network file
    system or not to be made) beside the catalog in the project's folder (CATALOG_SWITCH)."""
    import hashlib
    d = turn_dir()
    if not d:
        return os.path.join(os.path.dirname(os.path.realpath(key)), CATALOG_SWITCH)
    return os.path.join(d, f"{hashlib.sha1(os.path.realpath(key).encode()).hexdigest()[:16]}.switch")


def _open_shared(path: str):
    """A file of the shared temporary folder for reading and writing, made 0666 so other users' processes open it too;
    an existing one opened without O_CREAT (fs.protected_regular refuses O_CREAT on another user's file in a sticky
    folder). None when it cannot be opened (PermissionError: another user's file without write permission)."""
    for _ in range(3):
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            try:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
            except FileExistsError:
                continue                              # (made by another process just now: opened as it is)
            except OSError:
                return None
            try:
                os.fchmod(fd, 0o666)                  # (the umask took group / other write away)
            except OSError:
                pass
        except OSError:
            return None
        return os.fdopen(fd, "r+", encoding="utf-8")
    return None


def _waiter_lock(key: str):
    """The machine-wide waiter's lock (a flock on a file of this machine's temporary folder; a new open file per
    call, so threads of one process exclude each other too), or None when another holds it."""
    try:
        import fcntl
    except ImportError:
        return open(os.devnull, "w")
    f = _open_shared(_waiter_path(key))
    if f is None:                                     # another user's file we may not open (made 0644 before, or
        f = _open_shared(_waiter_path(key) + f".u{os.getuid()}")      # fs.protected_regular): this user's own
    if f is None:
        return open(os.devnull, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    except OSError:                                   # (no flock on this file system - a project folder on Lustre
        f.close()                                     # mounted without it: no machine-wide waiter, not a refusal)
        return open(os.devnull, "w")
    f.seek(0)
    f.truncate()
    f.write(f"pid {os.getpid()} on {_host()}")
    f.flush()
    return f


def _wait_switch(c, db_path: str, key: str, busy_ms: int):
    end = time.monotonic() + SWITCH_WAIT_S
    delay = 0.05
    while True:
        c._switch_error = ""
        mode = _switch(c, "delete", busy_ms)
        if mode != "wal":
            c._guard = None
            c._turn, c._turn_wait = key, busy_ms / 1000.0
            _pending.discard(key)
            _walheld.pop(key, None)
            _forget(_root_of(db_path))
            try:
                c.execute("PRAGMA synchronous=FULL")
            except sqlite3.Error:
                pass
            return
        if "transaction" in (c._switch_error or "").lower():     # this connection's own statement or transaction in
            raise CatalogRefused(                                 # progress: no wait helps
                f"the project catalog {db_path} is in WAL on a network file system and this connection has a statement "
                "or transaction in progress, so it cannot leave WAL now: nothing was written, try again")
        left = end - time.monotonic()
        if left <= 0:
            break
        time.sleep(min(delay, left))
        delay = min(delay * 2, 2.0)
    msg = (f"the project catalog {db_path} is in WAL mode on a network file system "
           f"({fsinfo.fs_type(os.path.dirname(db_path)) or 'network'}), and {_who_holds(db_path)} holds it open, so it "
           f"cannot be switched to the rollback journal. WAL there corrupts the file (its shared-memory index is not "
           f"kept coherent), so this process does not write it: stop that process or let it finish (it may run older "
           f"Celeris code), then try again. Reading works meanwhile.")
    _walheld[key] = (time.monotonic() + REFUSE_HOLD_S, msg)
    _forget(_root_of(db_path))
    raise CatalogRefused(msg)


def prepare(c: sqlite3.Connection, db_path: str, busy_s: float = BUSY_S) -> str:
    """Set a new connection up: the journal mode its file system wants and the matching synchronous level. Leaving
    WAL (a catalog on a network file system) is tried once, without waiting: SQLite refuses it while another
    connection holds the file. Then the connection stays in WAL for reading only - its first statement that may write
    waits for the switch (_leave_wal) or is refused - so it never writes the file in WAL there. Entering WAL (a local
    disk) is tried once too; failing that the rollback journal is safe and simply stays. Returns the mode in use ("" when
    the file cannot be read: the caller's first query then says why)."""
    key = os.path.abspath(db_path)
    want = journal_for(db_path)
    try:
        cur = str(c.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    except sqlite3.DatabaseError:
        return ""
    busy_ms = int(busy_s * 1000)
    if cur != want and cur in ("wal", "delete", "truncate", "persist"):
        cur = _switch(c, want, busy_ms)
    if cur == "wal" and want != "wal":
        _pending.add(key)
        if isinstance(c, Connection):
            c._guard = (key, busy_ms)
            opt = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
            if opt is not None and hasattr(c, "setconfig"):      # (Python 3.12+: no checkpoint in WAL when it closes
                try:                                              # last - the switch checkpoints, once alone)
                    c.setconfig(opt, True)
                except sqlite3.Error:
                    pass
        return cur
    _pending.discard(key)
    try:
        c.execute("PRAGMA synchronous=" + ("NORMAL" if cur == "wal" else "FULL"))
    except sqlite3.DatabaseError:
        pass
    if cur in ("delete", "truncate", "persist") and isinstance(c, Connection):     # (writers take turns)
        c._turn, c._turn_wait = key, float(busy_s)
    return cur


def busy(e: BaseException) -> bool:
    """The error of a statement that waited BUSY_S for another connection's lock ("database is locked" / "busy")."""
    m = str(e).lower()
    return isinstance(e, sqlite3.OperationalError) and ("locked" in m or "busy" in m)


def connect(db_path: str, timeout: float = BUSY_S, readonly: bool = False, create: bool = True,
            **kw) -> sqlite3.Connection:
    """A connection to a catalog: prepared (prepare) for writing, or read-only (mode=ro: nothing can write through
    it, journal mode left as it is). create False: the file must exist (mode=rw) - a missing one raises CatalogMissing
    instead of becoming an empty catalog (a project deleted under a dashboard that still served it got a 0-byte
    project.db back, and the check at its next open raised MemoryError)."""
    if readonly:
        return sqlite3.connect(_ro_uri(db_path), uri=True, timeout=timeout, **kw)
    if create:
        c = sqlite3.connect(db_path, timeout=timeout, factory=Connection, **kw)
    else:
        try:
            c = sqlite3.connect(file_uri(db_path, mode="rw"), uri=True, timeout=timeout, factory=Connection, **kw)
        except sqlite3.OperationalError:
            if not os.path.exists(db_path):
                raise CatalogMissing(f"the project's catalog {db_path} is gone: its folder was moved or deleted")
            raise
    prepare(c, db_path, timeout)
    return c


def schema_needed(c: sqlite3.Connection, script: str) -> bool:
    """A schema script (CREATE ... IF NOT EXISTS) would make something the file lacks: run it only then (it counts as
    a write, which a catalog still in WAL on a network file system has to wait for)."""
    import re
    names = set(re.findall(r"CREATE\s+(?:UNIQUE\s+)?(?:TABLE|INDEX)\s+IF\s+NOT\s+EXISTS\s+(\w+)", script, re.I))
    try:
        have = {r[0] for r in c.execute("SELECT name FROM sqlite_master")}
    except sqlite3.DatabaseError:
        return True
    return not names <= have


def journal_mode(db_path: str) -> str:
    """The journal mode the catalog file is in now ("" when it cannot be read)."""
    try:
        c = sqlite3.connect(_ro_uri(db_path), uri=True, timeout=5)
        try:
            return str(c.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        finally:
            c.close()
    except sqlite3.Error:
        return ""


# ---------------------------------------------------------------------------------------------- who may write
_refusals: dict = {}        # root -> (monotonic time, message)
_owners: dict = {}          # root -> (mtime_ns, record)


def owner(root: str) -> dict | None:
    """The record of the dashboard serving the project (network file systems only), None without one."""
    p = os.path.join(root, OWNER)
    try:
        m = os.stat(p).st_mtime_ns
    except OSError:
        return None
    hit = _owners.get(root)
    if hit is None or hit[0] != m:
        hit = _owners[root] = (m, _read_json(p))
    return hit[1]


def _owner_live(rec: dict | None) -> bool:
    if not rec:
        return False
    if rec.get("host") == _host():
        return _alive(rec)
    return time.time() - float(rec.get("beat") or 0) < OWNER_STALE_S


def damaged(root: str) -> dict | None:
    """The damage record of a project's catalog (catalog-damaged.json), None when none is recorded."""
    return _read_json(os.path.join(root, DAMAGED))


def _refusal_now(root: str) -> str:
    d = damaged(root)
    if d:
        return (f"the project catalog {os.path.join(root, DB_NAME)} is damaged ({str(d.get('reason') or '')[:200]}): "
                f"nothing is written to it until it is repaired - the dashboard's Repair button, "
                f"`celeris repair-catalog {root}`, or cel.open(...).repair_catalog()")
    r = _read_json(os.path.join(root, REPAIRING))
    if r and _alive(r):
        return (f"the project catalog of {root} is being repaired (pid {r.get('pid')} on {r.get('host')}): "
                "try again when it has finished")
    if (os.environ.get(LEASE_ENV) or "").strip().lower() in ("off", "0", "no", "false"):
        return ""
    o = owner(root)
    if o and o.get("host") != _host() and _owner_live(o) and on_network(os.path.join(root, DB_NAME)):
        url = f" at {o['url']}" if o.get("url") else ""
        return (f"the project {root} is served by the Celeris dashboard on {o.get('host')} (pid {o.get('pid')}{url}); "
                f"its catalog lies on a network file system, where a second machine writing it can corrupt it - so "
                f"this process on {_host()} only reads it. Use that dashboard, run this on {o.get('host')}, or stop "
                f"that dashboard first ({LEASE_ENV}=off overrides this check)")
    return ""


def write_refusal(root: str) -> str:
    """Why this process may not write the project's catalog now ("" when it may). Looked at once a second."""
    root = os.path.abspath(root)
    now = time.monotonic()
    hit = _refusals.get(root)
    if hit is not None and now - hit[0] < CHECK_TTL_S:
        return hit[1]
    msg = _refusal_now(root) or wal_refusal(os.path.join(root, DB_NAME))
    _refusals[root] = (now, msg)
    return msg


def _forget(root: str):
    _refusals.pop(os.path.abspath(root), None)


def hold(root: str, url: str = "", local: bool = False) -> bool:
    """A dashboard serving the project records itself as the catalog's writer (network file systems; local: on any file
    system - a served dashboard, so a second one on this machine is refused: other_dashboard; renewed by calling this
    every OWNER_BEAT_S or so). False when a live dashboard on another machine holds it."""
    root = os.path.abspath(root)
    if not local and not on_network(os.path.join(root, DB_NAME)):
        return True
    p = os.path.join(root, OWNER)
    cur = _read_json(p)
    me = _me()
    mine = bool(cur) and cur.get("host") == me["host"] and cur.get("pid") == me["pid"]
    if cur and not mine and _owner_live(cur):
        return cur.get("host") == me["host"]          # (another dashboard of this machine: it renews it)
    if not mine or time.time() - float(cur.get("beat") or 0) >= OWNER_BEAT_S or (url and cur.get("url") != url):
        rec = dict(me, url=url or ((cur or {}).get("url") or "" if mine else ""), user=_user(),
                   since=(cur or {}).get("since") if mine else time.time(), beat=time.time())
        try:
            _write_json(p, rec)
            _owners.pop(root, None)
        except OSError:
            return True
        back = _read_json(p) or {}                     # (two machines taking it at once: the last write wins, the
        if back.get("host") != me["host"] or back.get("pid") != me["pid"]:     # other one reads that back and yields)
            return back.get("host") == me["host"] or not _owner_live(back)
    return True


CLAIM_LOCK = ".catalog-owner.lock"   # <project>/: held (OS lock) while a dashboard of this machine claims the project
CLAIM_WAIT_S = 15.0
UNWRITABLE = ("this account cannot write the project folder, so this dashboard cannot record itself as the project's "
              "one dashboard: ask for write access to the folder, or open a copy of the project")


def claim(root: str, url: str = "") -> tuple[bool, str]:
    """This dashboard made the project's one dashboard on this machine, atomically against the others: under an OS
    lock on <project>/.catalog-owner.lock (flock / msvcrt.locking, between processes) the owner record is read - a
    live other dashboard of this machine keeps it ("taken") -, written as this process's and read back. (claimed, why
    not: "taken" or the error). A project folder this account cannot write is refused: no claim can be recorded there,
    and its catalog and job folders may well be writable (a folder's own permission governs only its entries), so two
    dashboards could run their queues on it. With a hold followed by a separate look, two dashboards both
    read "unclaimed", both wrote, both served; a failed write counted as claimed."""
    from .dashboards import _try_lock, _unlock
    root = os.path.abspath(root)
    if not os.access(root, os.W_OK):
        return False, UNWRITABLE
    try:
        fd = os.open(os.path.join(root, CLAIM_LOCK), os.O_RDWR | os.O_CREAT, 0o666)
    except OSError as e:
        return False, f"the claim lock cannot be made ({e})"
    try:
        t0 = time.monotonic()
        while not _try_lock(fd):
            if time.monotonic() - t0 > CLAIM_WAIT_S:
                return False, "another dashboard is claiming this project right now"
            time.sleep(0.05)
        try:
            if other_dashboard(root):
                return False, "taken"
            p = os.path.join(root, OWNER)
            cur = _read_json(p)
            me = _me()
            if cur and cur.get("host") != me["host"] and _owner_live(cur):
                return False, "taken"               # (another machine's live dashboard: its record stays)
            mine = bool(cur) and cur.get("host") == me["host"] and cur.get("pid") == me["pid"]
            _write_json(p, dict(me, url=url or ((cur or {}).get("url") or "" if mine else ""), user=_user(),
                                since=(cur or {}).get("since") if mine else time.time(), beat=time.time()))
            _owners.pop(root, None)
            back = _read_json(p) or {}
            if back.get("host") != me["host"] or back.get("pid") != me["pid"]:
                return False, "taken"
            return True, ""
        finally:
            _unlock(fd)
    except OSError as e:
        return False, f"the project's owner record cannot be written ({e})"
    finally:
        os.close(fd)


def other_dashboard(root: str) -> dict | None:
    """The owner record of another dashboard of this machine that serves the project and still runs (pid and start time),
    None without one. Two dashboards on one project each ran a queue, a live session and previews on it for days."""
    rec = _read_json(os.path.join(os.path.abspath(root), OWNER))
    if not rec or rec.get("host") != _host() or int(rec.get("pid") or 0) == os.getpid():
        return None
    return rec if _alive(rec) else None


def drop_stale_owner(root: str, rec: dict):
    """An owner record found stale (its dashboard no longer serves its port: webapp's open) removed, if it is still that
    record - so the dashboard opening the project records itself (hold defers to a record whose pid looks alive)."""
    p = os.path.join(os.path.abspath(root), OWNER)
    cur = _read_json(p)
    if cur and all(cur.get(k) == rec.get(k) for k in ("host", "pid", "start", "since")):
        try:
            os.remove(p)
        except OSError:
            pass
    _owners.pop(os.path.abspath(root), None)


def release(root: str):
    """The dashboard no longer serves the project: its owner record removed (only its own)."""
    p = os.path.join(os.path.abspath(root), OWNER)
    cur = _read_json(p)
    if cur and cur.get("host") == _host() and cur.get("pid") == os.getpid():
        try:
            os.remove(p)
        except OSError:
            pass
    _owners.pop(os.path.abspath(root), None)


def _user() -> str:
    try:
        import getpass
        return getpass.getuser()
    except Exception:                               # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------------------------- checks
FAST_CHECK_MAX = 256 << 20   # a catalog on a network file system up to this size is checked from a copy in memory


def _check_in_memory(db_path: str, full: bool, timeout: float) -> list[str] | None:
    """check() of a catalog on a network file system from one sequential read of the file into memory, under a read
    transaction (its shared lock keeps writers from changing the file meanwhile); None when it cannot be done that way
    (WAL, a hot journal, too large, an older Python). SQLite reading the file there goes page by page, each read a round
    trip the client does not cache under SQLite's locks: quick_check of a 29 MB catalog on NFS 1.77 s, the same check
    from the copy 0.28 s (0.25 s of it the read); on a local disk the plain check takes 0.02 s."""
    if not hasattr(sqlite3.Connection, "deserialize"):
        return None
    try:
        size = os.path.getsize(db_path)
        if not size or size > FAST_CHECK_MAX or os.path.exists(db_path + "-wal") or \
                os.path.exists(db_path + "-journal"):        # (0 bytes: no image to hand SQLite - deserialize(b"")
            return None                                       # raised MemoryError)
        c = sqlite3.connect(_ro_uri(db_path), uri=True, timeout=timeout)
    except (OSError, sqlite3.Error):
        return None
    try:
        c.execute("BEGIN")
        if str(c.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal":
            return None
        c.execute("SELECT count(*) FROM sqlite_master").fetchone()        # (the shared lock: held until the rollback)
        with open(db_path, "rb", buffering=0) as f:
            data = bytearray()
            while True:
                b = f.read(8 << 20)
                if not b:
                    break
                data += b
    except sqlite3.DatabaseError as e:
        if looks_damaged(e):
            return [str(e)]
        return None
    except OSError:
        return None
    finally:
        try:
            c.rollback()
        except sqlite3.Error:
            pass
        c.close()
    if not data:                                     # (emptied meanwhile)
        return None
    m = sqlite3.connect(":memory:")
    try:
        m.deserialize(bytes(data))
        rows = m.execute(f"PRAGMA {'integrity_check' if full else 'quick_check'}(20)").fetchall()
    except sqlite3.DatabaseError as e:
        if not looks_damaged(e):
            return None
        return [str(e)]
    finally:
        m.close()
    out = [str(r[0]) for r in rows]
    return [] if out == ["ok"] else out


def _preread(db_path: str) -> None:
    """Read the catalog and its WAL once from start to end, so the check after it finds every page in the page cache.
    quick_check reads the whole file page by page in B-tree order: on a busy hard disk each page waited in the queue
    (a workstation's hard disk with a copy reading from it: 1 - 29 MB catalogs 11 - 94 s, so opening a project
    in the dashboard took 12 - 26 s); one sequential read is a few requests (1 MB: 0.5 - 1 s -> 0.02 - 0.15 s on the
    same disk, quieter). Errors are left to the check."""
    for p in (db_path, db_path + "-wal"):
        try:
            with open(p, "rb", buffering=0) as f:
                while f.read(8 << 20):
                    pass
        except OSError:
            pass


def check(db_path: str, full: bool = False, timeout: float = BUSY_S, writable: bool = False) -> list[str]:
    """quick_check (full: integrity_check) of a catalog file: [] when it is sound, else its first problems.
    writable: open it read-write (a private copy, whose hot journal must be rolled back first). A catalog on a network
    file system is checked from a copy in memory (_check_in_memory) when it can be."""
    if not writable and on_network(db_path):
        fast = _check_in_memory(db_path, full, timeout)
        if fast is not None:
            return fast
    _preread(db_path)
    try:
        c = sqlite3.connect(db_path, timeout=timeout) if writable else \
            sqlite3.connect(_ro_uri(db_path), uri=True, timeout=timeout)
    except sqlite3.Error as e:
        return [f"cannot open: {e}"]
    try:
        rows = c.execute(f"PRAGMA {'integrity_check' if full else 'quick_check'}(20)").fetchall()
    except sqlite3.DatabaseError as e:
        if not looks_damaged(e):
            raise
        return [str(e)]
    finally:
        c.close()
    out = [str(r[0]) for r in rows]
    return [] if out == ["ok"] else out


def mark_damaged(root: str, problems, how: str = "quick_check") -> dict:
    """Record the catalog as damaged: every process opens it read-only until repair() clears it."""
    root = os.path.abspath(root)
    probs = [problems] if isinstance(problems, str) else list(problems or [])
    rec = dict(_me(), how=how, reason="; ".join(probs[:3])[:500], problems=probs[:20])
    old = damaged(root)
    if old:                                          # (the first record kept: when it was found)
        rec = dict(old, last=rec)
    try:
        _write_json(os.path.join(root, DAMAGED), rec)
    except OSError:
        pass
    _forget(root)
    print(f"[catalog] {os.path.join(root, DB_NAME)} is damaged ({rec.get('reason')}): writes refused until it is "
          f"repaired (celeris repair-catalog {root})", file=sys.stderr, flush=True)
    return rec


def clear_damaged(root: str):
    try:
        os.remove(os.path.join(os.path.abspath(root), DAMAGED))
    except OSError:
        pass
    _forget(root)


_opened: dict = {}          # (root, inode) -> problems found at open (once per process)
_suspected: dict = {}       # root -> monotonic time of the last check after an error


def check_on_open(root: str) -> list[str]:
    """quick_check of a project's catalog when a dashboard or cel.open opens it (once per process and file); a damaged
    one is recorded (mark_damaged). Returns its problems ([]: sound)."""
    root = os.path.abspath(root)
    db = os.path.join(root, DB_NAME)
    try:
        key = (root, os.stat(db).st_ino)
    except OSError:
        return []
    if key in _opened:
        return _opened[key]
    try:
        probs = check(db)
    except sqlite3.Error:                            # (locked, busy: not a verdict)
        return []
    _opened[key] = probs
    if probs:
        mark_damaged(root, probs, "quick_check at open")
    return probs


def suspect(root: str, err: BaseException | str = ""):
    """A query reported a damaged file: quick_check (at most every SUSPECT_GAP_S), recorded when it fails."""
    root = os.path.abspath(root)
    now = time.monotonic()
    if now - _suspected.get(root, -1e9) < SUSPECT_GAP_S or damaged(root):
        return
    _suspected[root] = now
    try:
        probs = check(os.path.join(root, DB_NAME))
    except sqlite3.Error:
        return
    if probs:
        mark_damaged(root, probs + ([f"seen as: {err}"] if err else []), "quick_check after an error")


# ---------------------------------------------------------------------------------------------- backups
def backup_dir(root: str) -> str:
    return os.path.join(os.path.abspath(root), BACKUPS)


def backups(root: str) -> list[tuple[float, str]]:
    """[(time, path)] of the project's catalog backups, newest first (time from the name; backups of one second
    by their counter, project-YYYYmmdd-HHMMSS-N.db after project-YYYYmmdd-HHMMSS.db)."""
    out = []
    for p in glob.glob(os.path.join(backup_dir(root), "project-*.db")):
        k = _backup_key(p)
        if k is not None:
            out.append((k, p))
    return [(k[0], p) for k, p in sorted(out, reverse=True)]


def _backup_key(p: str):
    """(time, counter) of a backup's name: project-YYYYmmdd-HHMM[SS][-N].db; None for another name."""
    n = os.path.basename(p)[len("project-"):-len(".db")]
    k = 0
    head, sep, tail = n.rpartition("-")
    if sep and head.count("-") == 1 and tail.isdigit() and len(tail) < 4:
        n, k = head, int(tail)
    # The format by the exact width: strptime's fields are variable-width, so "%H%M%S" also reads "1234" (12:34) as
    # 12:03:04.
    day, _, clock = n.partition("-")
    fmt = {6: "%Y%m%d-%H%M%S", 4: "%Y%m%d-%H%M"}.get(len(clock)) if len(day) == 8 and clock.isdigit() else None
    if fmt is None:
        return None
    try:
        return time.mktime(time.strptime(n, fmt)), k
    except ValueError:
        return None


def _backup_name(d: str) -> str:
    """A backup name not in d yet: project-YYYYmmdd-HHMMSS.db, then -2, -3, ... within one second (a backup never
    replaces another: a pre-repair copy once overwrote the last good one of the same minute)."""
    base = time.strftime("project-%Y%m%d-%H%M%S")
    name, k = base + ".db", 1
    while os.path.lexists(os.path.join(d, name)):
        k += 1
        name = f"{base}-{k}.db"
    return name


def _newest_mtime(root: str) -> float:
    try:
        return max(os.path.getmtime(p) for p in (os.path.join(backup_dir(root), x) for x in os.listdir(backup_dir(root)))
                   if os.path.basename(p).startswith("project-") and p.endswith(".db"))
    except (OSError, ValueError):
        return 0.0


def _mtime(p: str):
    """A file's mtime, None when it is not there: a -wal / -journal file goes when its last connection closes, also
    between a look and a stat."""
    try:
        return os.path.getmtime(p)
    except OSError:
        return None


def _catalog_mtime(db: str) -> float:
    return max((m for m in (_mtime(p) for p in (db, db + "-wal", db + "-journal")) if m is not None), default=0.0)


_backup_lock = threading.Lock()


def backup(root: str, min_gap_s: float = 0.0, if_changed: bool = False, full: bool = False, log=None) -> str | None:
    """A consistent copy of the catalog into backups/project-YYYYmmdd-HHMMSS[-N].db (online backup API to this machine's
    disk, checked there - integrity_check when full, else quick_check -, copied in under a temporary name and
    renamed), then the old ones pruned. None when skipped: a backup younger than min_gap_s, the catalog unchanged since
    the newest (if_changed), another backup running, the catalog damaged - a copy that fails its check is not kept,
    and the catalog itself is checked and recorded as damaged when it fails too."""
    root = os.path.abspath(root)
    db = os.path.join(root, DB_NAME)
    if not os.path.exists(db) or damaged(root):
        return None
    newest = _newest_mtime(root)                 # (file times: the file server's clock, as the catalog's own)
    have = backups(root)
    if min_gap_s and have and time.time() - have[0][0] < min_gap_s:     # (the name's time: this machine's clock)
        return None
    if if_changed and newest and _catalog_mtime(db) <= newest:
        return None
    if not _backup_lock.acquire(blocking=False):
        return None
    d = backup_dir(root)
    lockf = None
    tmpd = None
    try:
        os.makedirs(d, exist_ok=True)
        try:                                         # (one backup at a time on this machine)
            from . import flocks as fcntl
            lockf = open(os.path.join(d, ".backup.lock"), "a")
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return None
        tmpd = tempfile.mkdtemp(prefix="celeris_backup_")
        tmp = os.path.join(tmpd, "copy.db")
        s = sqlite3.connect(_ro_uri(db), uri=True, timeout=60)     # (read-only: a backup never writes the catalog)
        t = sqlite3.connect(tmp)
        try:
            s.backup(t)
            t.execute("PRAGMA journal_mode=DELETE")         # (one file: no -wal beside the copy)
            t.commit()
            rows = t.execute(f"PRAGMA {'integrity_check' if full else 'quick_check'}(20)").fetchall()
        finally:
            t.close()
            s.close()
        probs = [str(r[0]) for r in rows]
        if probs != ["ok"]:
            live = check(db)
            if live:
                mark_damaged(root, live, "backup check")
            if log:
                log(f"[catalog] backup of {db} not kept: its copy failed {'integrity' if full else 'quick'}_check "
                    f"({'; '.join(probs[:2])})")
            return None
        name = _backup_name(d)
        part = os.path.join(d, f".{name}.part{os.getpid()}")
        shutil.copyfile(tmp, part)
        with open(part, "rb+") as f:
            os.fsync(f.fileno())
        name = _backup_name(d)                       # (again: never over a backup made meanwhile)
        dst = os.path.join(d, name)
        pathmap.replace(part, dst)
        prune(root)
        if full:
            _write_json(os.path.join(d, "last_check.json"), dict(time=time.time(), how="integrity_check",
                                                                    ok=True, backup=name))
        return dst
    except (OSError, sqlite3.Error) as e:
        if log:
            log(f"[catalog] backup of {db} failed: {type(e).__name__}: {e}")
        if isinstance(e, sqlite3.DatabaseError) and looks_damaged(e):
            suspect(root, e)
        return None
    finally:
        if tmpd:
            shutil.rmtree(tmpd, ignore_errors=True)
        if lockf is not None:
            lockf.close()
        _backup_lock.release()


def _auto_off() -> bool:
    return (os.environ.get(BACKUP_ENV) or "").strip().lower() in ("off", "0", "no", "false")


def after_job(root: str):
    """A job ended: a backup unless one is younger than AFTER_JOB_S (never fails the caller)."""
    if _auto_off():
        return
    try:
        backup(root, min_gap_s=AFTER_JOB_S, if_changed=True)
    except Exception:                               # noqa: BLE001 - a backup is never why a job fails
        pass


def last_full_check(root: str) -> float:
    d = _read_json(os.path.join(backup_dir(root), "last_check.json")) or {}
    return float(d.get("time") or 0)


def care(root: str, log=None) -> str | None:
    """The dashboard's periodic call: a backup every BACKUP_EVERY_S when the catalog changed, with a full
    integrity_check of the copy once FULL_CHECK_S has passed since the last one."""
    if _auto_off():
        return None
    full = time.time() - last_full_check(root) >= FULL_CHECK_S
    return backup(root, min_gap_s=0 if full else BACKUP_EVERY_S, if_changed=not full, full=full, log=log)


def prune(root: str) -> list[str]:
    """Remove the backups beyond the newest KEEP_RECENT and the newest of each of the last KEEP_DAYS days."""
    have = backups(root)
    keep = {p for _, p in have[:KEEP_RECENT]}
    now, days = time.time(), {}
    for t, p in have:                                 # (newest first: the first of a day is its newest)
        if now - t < KEEP_DAYS * 86400:
            days.setdefault(time.strftime("%Y%m%d", time.localtime(t)), p)
    keep |= set(days.values())
    gone = []
    for _, p in have:
        if p not in keep:
            try:
                os.remove(p)
                gone.append(p)
            except OSError:
                pass
    return gone


def latest_intact(root: str, skip=()) -> str | None:
    """The newest backup that passes quick_check."""
    for _, p in backups(root):
        if p in skip:
            continue
        try:
            if not check(p):
                return p
        except sqlite3.Error:
            continue
    return None


def status(root: str) -> dict:
    """What the dashboard shows about the catalog: journal wanted, network file system, damage record, refusal for
    this process, owner, backups (count, newest), the last repair."""
    root = os.path.abspath(root)
    db = os.path.join(root, DB_NAME)
    bk = backups(root)
    rep = None
    try:
        with open(os.path.join(backup_dir(root), "repairs.jsonl"), encoding="utf-8") as f:
            lines = [x for x in f.read().splitlines() if x.strip()]
        rep = json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        pass
    return dict(journal=journal_for(db), network=on_network(db), damaged=damaged(root),
                refusal=write_refusal(root), owner=owner(root), backups=len(bk),
                newest_backup=bk[0][0] if bk else None, last_check=last_full_check(root) or None,
                last_repair={k: rep.get(k) for k in ("time", "status", "how", "aside", "filled", "made_from_folders")}
                if rep else None)


# ---------------------------------------------------------------------------------------------- repair
def holders(db_path: str) -> list[int]:
    """Processes of this machine (this one included: another thread's connection) with the catalog file or its
    journal open (/proc; another user's processes are not visible)."""
    names = {os.path.realpath(db_path + s) for s in ("", "-journal", "-wal", "-shm")}
    out = []
    for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not pid.isdigit():
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") in names:
                    out.append(int(pid))
                    break
            except OSError:
                continue
    return out


def _schema(c: sqlite3.Connection):
    from . import audit, mapcatalog, project, stars
    c.executescript(project.SCHEMA + mapcatalog.SCHEMA + stars.SCHEMA + audit.SCHEMA)


def _tables(c: sqlite3.Connection) -> list[str]:
    return [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                                    "ORDER BY name")]


PER_MOVIE_T = ("micrographs", "picks", "chunks")
MAP_T = ("maps", "maps_indexed")              # made again from the files (mapcatalog.sync): never copied back


def _cols(c: sqlite3.Connection, t: str, db: str = "main") -> list[str]:
    try:
        return [r[1] for r in c.execute(f"PRAGMA {db}.table_info({t})")]
    except sqlite3.DatabaseError:
        return []


def _sqlite_cli() -> str | None:
    """The sqlite3 program when it has .recover (3.29 or later, and built with it: conda's 3.50.2 shell answers
    "unknown command" - so the command itself is tried on an empty database)."""
    exe = shutil.which("sqlite3")
    if not exe:
        return None
    try:
        v = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30).stdout.split()[0]
        if tuple(int(x) for x in v.split(".")[:2]) < (3, 29):
            return None
        r = subprocess.run([exe, ":memory:", ".recover"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and "unknown command" not in (r.stderr or ""):
            return exe
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return None


def _recover_cli(src: str, dst: str, log=print) -> bool:
    exe = _sqlite_cli()
    if exe is None:
        return False
    err = dst + ".err"
    with open(err, "w") as e1:
        p1 = subprocess.Popen([exe, src, ".recover"], stdout=subprocess.PIPE, stderr=e1)
        p2 = subprocess.Popen([exe, dst], stdin=p1.stdout, stdout=subprocess.DEVNULL, stderr=e1)
        p1.stdout.close()
        p2.wait()
        p1.wait()
    if p1.returncode != 0 or p2.returncode != 0 or not os.path.exists(dst):
        # (the reader's exit alone said nothing about the writer: a full disk or a statement it refused left dst
        # made but short, taken as the recovered catalog)
        log(f"[catalog] sqlite3 .recover ended with {p1.returncode} (writing the recovered file: {p2.returncode}): "
            "the rows are salvaged one by one instead")
        return False
    return True


def _salvage_table(c: sqlite3.Connection, t: str, cols: list[str]) -> list[tuple]:
    """Every row of t that can still be read, by rowid ranges: a damaged page loses the rows on it, the scan jumps
    past it (probing ever larger rowid steps) and goes on."""
    out, nxt = [], 0                                  # (rowids here are positive: INTEGER PRIMARY KEY / implicit, from 1)
    q = f"SELECT rowid, {', '.join(cols)} FROM {t} WHERE rowid > ? ORDER BY rowid"
    while True:
        try:
            for row in c.execute(q, (nxt,)):
                out.append(tuple(row[1:]))
                nxt = row[0]
            return out
        except sqlite3.DatabaseError:
            step, found = 1, False
            while nxt + step < (1 << 62):
                try:
                    r = c.execute(f"SELECT rowid FROM {t} WHERE rowid > ? ORDER BY rowid LIMIT 1",
                                  (nxt + step,)).fetchone()
                except sqlite3.DatabaseError:
                    step *= 4
                    continue
                if r is None:
                    return out
                nxt, found = int(r[0]) - 1, True
                break
            if not found:
                return out


def _recover_py(src: str, dst: str) -> None:
    s = sqlite3.connect(src)
    d = sqlite3.connect(dst)
    try:
        _schema(d)
        for t in _tables(d):
            cols = [k for k in _cols(d, t) if k in set(_cols(s, t))] or _cols(d, t)
            try:
                rows = _salvage_table(s, t, cols)
            except sqlite3.DatabaseError:
                rows = []
            if rows:
                d.executemany(f"INSERT OR IGNORE INTO {t} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                              rows)
        d.commit()
    finally:
        s.close()
        d.close()


def _copy_rows(fin: sqlite3.Connection, alias: str, t: str, where: str = "") -> int:
    have = set(_cols(fin, t, alias))
    cols = [k for k in _cols(fin, t) if k in have]
    if not cols:
        return 0
    before = fin.total_changes
    fin.execute(f"INSERT OR IGNORE INTO main.{t} ({', '.join(cols)}) SELECT {', '.join(cols)} FROM {alias}.{t} {where}")
    return fin.total_changes - before


def _file_ok(root: str, t: str, row: dict, tables: dict) -> bool:
    """A per-micrograph row from a backup still names something on disk (else it was dropped since: not put back)."""
    if t == "micrographs":
        p = row.get("path") or ""
        return os.path.exists(pathmap.join(root, p))
    if t == "chunks":
        p = row.get("stack_path") or ""
        return os.path.exists(pathmap.join(root, p))
    if t == "picks":
        jid = int(row["job_id"])
        if jid not in tables:
            tables[jid] = _table_movies(root, jid, "picks")
        return int(row["movie_id"]) in tables[jid]
    return True


def _job_dir(root: str, jid: int) -> str | None:
    hit = glob.glob(os.path.join(root, "jobs", f"{jid:03d}_*"))
    return hit[0] if len(hit) == 1 else None


def _table_movies(root: str, jid: int, name: str) -> set:
    d = _job_dir(root, jid)
    ix = _read_json(os.path.join(d, name, "index.json")) if d else None
    out = set()
    if not ix:
        return out
    for s in ix.get("shards") or []:
        out.update(int(m) for m in s.get("movies") or [])
    for p in glob.glob(os.path.join(d, name, "staging", "*.npz")):
        try:                                          # (each file alone: one foreign name skipped, not the rest)
            out.add(int(os.path.basename(p)[:-4]))
        except ValueError:
            pass
    return out


def _fill_from_backup(fin: sqlite3.Connection, root: str, bk: str) -> dict:
    """Rows the recovered catalog lacks, from a backup, by primary key: the jobs (their job.json is preferred:
    done before), movies, the per-micrograph rows of jobs that are not deleted and whose files are still there, and
    every other table's (stars, purged files; the audit trail's entries as they were - same seq, prev and hash: never
    rewritten -, checksums, records, signatures)."""
    fin.execute("ATTACH DATABASE ? AS b", (bk,))     # (a private copy: repair() copies the backup first)
    out = {}
    try:
        out["jobs"] = _copy_rows(fin, "b", "jobs")
        out["movies"] = _copy_rows(fin, "b", "movies")
        live = {int(r[0]) for r in fin.execute("SELECT id FROM main.jobs WHERE status != 'deleted'")}
        tables: dict = {}
        for t in ("micrographs", "picks", "chunks"):
            cols = [k for k in _cols(fin, t) if k in set(_cols(fin, t, "b"))]
            have = {(int(a), int(b)) for a, b in fin.execute(f"SELECT job_id, movie_id FROM main.{t}")}
            add = []
            for r in fin.execute(f"SELECT {', '.join(cols)} FROM b.{t}"):
                row = dict(zip(cols, r))
                k = (int(row["job_id"]), int(row["movie_id"]))
                if k in have or k[0] not in live or not _file_ok(root, t, row, tables):
                    continue
                add.append(r)
            if add:
                fin.executemany(f"INSERT OR IGNORE INTO main.{t} ({', '.join(cols)}) VALUES "
                                f"({', '.join('?' * len(cols))})", add)
            out[t] = len(add)
        for t in _tables(fin):
            if t not in ("jobs", "movies") + PER_MOVIE_T + MAP_T:
                out[t] = _copy_rows(fin, "b", t)
        fin.commit()
    finally:
        fin.execute("DETACH DATABASE b")
    return {k: v for k, v in out.items() if v}


def _swap(root: str, new_db: str, aside: str, log=print):
    """Put new_db (a file on this machine's disk) in place of the project's catalog: copied in under a temporary name,
    the live catalog and its journal files renamed into aside/replaced/ (never deleted), then renamed into place."""
    db = os.path.join(root, DB_NAME)
    staged = f"{db}.new{os.getpid()}"
    shutil.copyfile(new_db, staged)
    with open(staged, "rb+") as f:
        os.fsync(f.fileno())
    rep = os.path.join(aside, "replaced")
    os.makedirs(rep, exist_ok=True)
    for s in ("-journal", "-wal", "-shm"):            # (the journals first: a stale -journal next to the new file
        if os.path.exists(db + s):                    # would be rolled back into it)
            pathmap.replace(db + s, os.path.join(rep, DB_NAME + s))
    if os.path.exists(db):
        # the live file kept by a hard link, then the new one renamed over it: project.db is never missing (renamed
        # aside first, a reader in between - or a crash - found no catalog, and a write would have made an empty one)
        kept = os.path.join(rep, DB_NAME)
        try:
            os.link(db, kept)
        except OSError:
            # no hard link here: BeeGFS refuses one between folders (EPERM), another file system (EXDEV), a link limit
            # (EMLINK), none at all. A copy instead (made under a temporary name, then renamed), so project.db is still
            # never missing; renamed aside as before only when even the copy fails (no room)
            tmp = f"{kept}.tmp{os.getpid()}"
            try:
                shutil.copy2(db, tmp)
                pathmap.replace(tmp, kept)
            except OSError:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                pathmap.replace(db, kept)
    pathmap.replace(staged, db)
    _opened.clear()


def _new_aside(root: str, kind: str) -> str:
    """A folder backups/<kind>-<time>[_k]/ of its own (made exclusively: two repairs never share one)."""
    os.makedirs(backup_dir(root), exist_ok=True)
    base = os.path.join(backup_dir(root), f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}")
    k = 1
    while True:
        p = base if k == 1 else f"{base}_{k}"
        try:
            os.mkdir(p)
            return p
        except FileExistsError:
            k += 1


def _set_aside(root: str, kind: str) -> tuple[str, list[str]]:
    """Copies of the catalog's files in backups/<kind>-<time>/ (the originals stay where they are)."""
    db = os.path.join(root, DB_NAME)
    aside = _new_aside(root, kind)
    files = []
    for f in (db + s for s in ("", "-journal", "-wal", "-shm")):
        try:
            shutil.copy2(f, os.path.join(aside, os.path.basename(f)))
        except FileNotFoundError:        # not there, or a journal its last connection removed just now
            continue
        files.append(f)
    return aside, files


def _claim(root: str, force: bool = False):
    """This process takes the repair marker (.catalog-repair.json, created exclusively): CatalogBusy when another live
    repair / rebuild holds it, or when a live dashboard on another machine serves the project (its processes cannot be
    seen from here; force: go on)."""
    o = owner(root)
    if o and o.get("host") != _host() and _owner_live(o) and on_network(os.path.join(root, DB_NAME)) and not force:
        raise CatalogBusy(f"the project is served by the dashboard on {o.get('host')} (pid {o.get('pid')}): repair it "
                          "there (its processes cannot be seen from this machine), or stop that dashboard first")
    p = os.path.join(root, REPAIRING)
    with _marker_lock(root):     # (the look and the take as one: a marker made but not yet written read empty - a
        for _ in range(3):       # dead repair's - and both repairs went on)
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                cur = _read_json(p)
                if cur and _alive(cur) and time.time() - float(cur.get("time") or 0) < 86400:
                    raise CatalogBusy(f"another repair of {root} runs (pid {cur.get('pid')} on {cur.get('host')})") \
                        from None
                try:                                     # (a repair that died: its marker taken over)
                    os.remove(p)
                except OSError:
                    pass
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(_me(), f)
            _forget(root)
            return
    raise CatalogBusy(f"could not take the repair marker {p}")


@contextlib.contextmanager
def _marker_lock(root: str):
    """The repair marker's lock (flock on <project>/.catalog-repair.lock) while it is judged and taken: CatalogBusy
    after CLAIM_WAIT_S. Where flock does not work (a file system without locks, a folder this user may not
    write) the marker is taken as before: by its exclusive creation alone."""
    from . import flocks as fcntl
    try:
        f = open(os.path.join(root, REPAIR_LOCK), "a")
    except OSError:
        yield
        return
    try:
        end = time.monotonic() + CLAIM_WAIT_S
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    raise CatalogBusy(f"another repair of {root} is taking the repair marker") from None
                time.sleep(0.05)
            except OSError:                          # (no locks here: as before)
                break
        yield
    finally:
        f.close()


def _unclaim(root: str):
    """The repair marker removed - only this process's."""
    p = os.path.join(root, REPAIRING)
    cur = _read_json(p)
    if cur and cur.get("host") == _host() and cur.get("pid") == os.getpid():
        try:
            os.remove(p)
        except OSError:
            pass
    _forget(root)


def _stop_writers(root: str, wait_s: float, force: bool, log=print) -> list[int]:
    """After _claim: every process refuses writes once its cached answer (CHECK_TTL_S) has run out - waited for, so
    none can open a writable connection after the scan -, then wait until no process of this machine (this one too:
    another thread's connection) has the catalog open; CatalogBusy after wait_s unless force."""
    time.sleep(2 * CHECK_TTL_S + 0.2)
    db = os.path.join(root, DB_NAME)
    end = time.monotonic() + wait_s
    held = holders(db)
    while held and time.monotonic() < end:
        time.sleep(min(2.0, max(0.1, end - time.monotonic())))
        held = holders(db)
    if held and not force:
        raise CatalogBusy(f"processes {', '.join(map(str, held))} still have {db} open (running jobs, a dashboard, a "
                          "script): stop them, or repair with force (they can no longer write it, but a process that "
                          "kept the file open would read the old one)")
    if held:
        log(f"[catalog] going on although processes {held} have the catalog open (force)")
    return held


def _record(root: str, aside: str, rep: dict):
    _write_json(os.path.join(aside, "repair.json"), rep)
    with open(os.path.join(backup_dir(root), "repairs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({k: v for k, v in rep.items() if k not in ("problems_after",)}, default=str) + "\n")


def repair(root: str, log=print, wait_s: float = 60.0, force: bool = False, backup_path: str | None = None) -> dict:
    """Repair a damaged catalog (see the module's docstring). Returns the record: status (repaired / intact), how
    (recover / salvage), aside (where the damaged files were copied), rows per table, filled (from which backup, how
    many rows per table), made_from_folders (job rows made from job.json), problems before. CatalogBusy when processes
    still hold it (force: go on); RuntimeError (nothing swapped) when the result does not check out."""
    root = os.path.abspath(root)
    db = os.path.join(root, DB_NAME)
    if not os.path.exists(db):
        raise FileNotFoundError(f"no catalog at {db}: rebuild-catalog makes one from the job folders")
    rep = dict(time=time.time(), root=root, host=_host(), pid=os.getpid())
    _claim(root, force)
    work = tempfile.mkdtemp(prefix="celeris_repair_")
    try:
        _stop_writers(root, wait_s, force, log)
        aside, files = _set_aside(root, "damaged")
        rep["aside"] = os.path.relpath(aside, root)
        log(f"[catalog] copies of {', '.join(os.path.basename(f) for f in files)} in {aside}")
        for f in files:
            shutil.copy2(f, os.path.join(work, os.path.basename(f)))
        wdb = os.path.join(work, DB_NAME)
        probs = check(wdb, full=True, writable=True)       # (a hot journal in the copy is rolled back first)
        rep["problems"] = probs[:20]
        if not probs:
            rep["status"] = "intact"
            log("[catalog] the catalog passes integrity_check: nothing to repair (the damage record is cleared)")
            clear_damaged(root)
            _record(root, aside, rep)
            _unclaim(root)
            rep["audit"] = _audit_event(root, "catalog.repaired", rep, log)
            return rep
        log(f"[catalog] damaged: {'; '.join(probs[:3])}")
        rec = os.path.join(work, "recovered.db")
        if _recover_cli(wdb, rec, log):
            rep["how"] = "sqlite3 .recover"
        else:
            if os.path.exists(rec):
                os.remove(rec)
            _recover_py(wdb, rec)
            rep["how"] = "row-by-row salvage"
        fin_p = os.path.join(work, "final.db")
        fin = sqlite3.connect(fin_p)
        try:
            _schema(fin)
            fin.execute("ATTACH DATABASE ? AS r", (rec,))
            got = {t: _copy_rows(fin, "r", t) for t in _tables(fin) if t not in MAP_T}
            try:
                lost = int(fin.execute("SELECT COUNT(*) FROM r.lost_and_found").fetchone()[0])
            except sqlite3.DatabaseError:
                lost = 0
            fin.commit()
            fin.execute("DETACH DATABASE r")
            rep["recovered"] = got
            if lost:
                rep["lost_and_found"] = lost       # (rows .recover could not place in a table: in the aside copy)
            made, problems = _jobs_from_folders(fin, root, only_missing=True)
            rep["made_from_folders"] = made
            if problems:
                rep["folders_not_read"] = problems[:50]
            bk = backup_path or latest_intact(root)
            if bk:
                bcopy = os.path.join(work, "backup.db")
                shutil.copyfile(bk, bcopy)
                rep["filled"] = dict(backup=os.path.relpath(bk, root), rows=_fill_from_backup(fin, root, bcopy))
            else:
                rep["filled"] = None
            fin.execute("DELETE FROM maps")             # (the map catalog is made again from the files: mapcatalog.sync)
            fin.execute("DELETE FROM maps_indexed")
            fin.commit()
            rep["rows"] = {t: int(fin.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in _tables(fin)}
        finally:
            fin.close()
        after = check(fin_p, full=True)
        if after:
            rep.update(status="failed", problems_after=after[:20])
            _record(root, aside, rep)
            raise RuntimeError(f"the repaired catalog does not pass integrity_check ({'; '.join(after[:3])}): nothing "
                               f"was replaced; the damaged files are in {aside}")
        _swap(root, fin_p, aside, log)
        rep["status"] = "repaired"
        clear_damaged(root)
        _record(root, aside, rep)
        log(f"[catalog] repaired ({rep['how']}): {rep['rows']['jobs']} jobs; "
            + (f"rows filled from {rep['filled']['backup']}: {rep['filled']['rows']}" if rep.get("filled") else
               "no intact backup to fill lost rows from")
            + (f"; {len(made)} job rows made from their job.json" if made else ""))
    finally:
        _unclaim(root)
        shutil.rmtree(work, ignore_errors=True)
    rep["audit"] = _audit_event(root, "catalog.repaired", rep, log)
    backup(root, log=log)
    return rep


def _audit_event(root: str, action: str, rep: dict, log=print) -> dict | None:
    """The repair / rebuild as an entry of the audit trail, appended to the chain as it now is (no entry before it is
    changed), with that chain's verification - entries lost with a damaged page leave a gap the verification reports,
    and the entry says so - then the head anchored again (audit.anchor). Returns the verification's summary."""
    try:
        from . import audit
        from .project import Project
        prj = Project(root)
        ver = audit.verify(prj)
        chain = dict(ok=ver["ok"], entries=ver["entries"], problems=ver["problems"][:20],
                     anchors_not_in_chain=len((ver.get("anchors") or {}).get("bad") or []))
        if action == "catalog.repaired":
            note = ("the catalog file was repaired after damage (sqlite3 .recover or row-by-row salvage, rows lost "
                    "filled from the backup named here by primary key); no entry of the trail was changed. "
                    + ("The chain verifies." if ver["ok"] else
                       "The chain does not verify across the damage: entries lost with damaged pages (and not in the "
                       "backup) are missing; the problems are listed here, and the damaged file is kept in `aside`."))
        else:
            note = ("the catalog was rebuilt from the job folders: the audit trail, checksums, finalised records and "
                    "signatures held only in the catalog could not be rebuilt - this chain begins here; the previous "
                    "catalog file (with the earlier trail, as it was) is kept in `aside`, its anchor file beside it")
        det = {k: rep.get(k) for k in ("status", "how", "aside", "filled", "made_from_folders", "problems",
                                        "not_rebuilt", "lost_and_found") if rep.get(k) not in (None, [], {})}
        audit.record(prj, action, None, note=note, chain=chain, **det)
        audit.anchor(prj, why=action)
        if not ver["ok"]:
            log(f"[catalog] the audit trail does not verify across the {action.split('.')[1]} catalog "
                f"({len(ver['problems'])} problems): recorded in its {action} entry")
        return chain
    except Exception as e:                          # noqa: BLE001 - the repair is done; say why the entry is not
        log(f"[catalog] the {action} entry of the audit trail was not written: {type(e).__name__}: {e}")
        return None


# ---------------------------------------------------------------------------------------------- rebuild
def _job_json_row(path: str, status: str | None = None):
    """A jobs row from a job folder's job.json (None when it has none)."""
    d = _read_json(os.path.join(path, "job.json"))
    if not d or "id" not in d or "type" not in d:
        return None
    name = os.path.basename(path.rstrip("/"))
    ins = d.get("inputs") or {}
    # in the file's order, which is the order the job was made with (the source first: Project.lineage "nearest
    # first", mapcatalog / report / helsearch read inputs[0]); sorted, a rebuilt catalog named another job there
    inputs = [int(k) for k in (ins.keys() if isinstance(ins, dict) else ins)]
    params = d.get("params") or {}
    t = float(d.get("updated") or os.path.getmtime(os.path.join(path, "job.json")))
    created = float(params.get("run_started") or 0) or min(t, os.path.getmtime(path))
    return (int(d["id"]), d["type"], name, d.get("label") or "", json.dumps(params, default=str), json.dumps(inputs),
            status or d.get("status") or "failed", created, t)


def _jobs_from_folders(fin: sqlite3.Connection, root: str, only_missing: bool = False) -> tuple[list[str], list[str]]:
    """jobs rows made from jobs/*/job.json (and Trash/*/job.json as deleted, for numbers no job folder has): (names
    made, folders that could not be read)."""
    have = {int(r[0]) for r in fin.execute("SELECT id FROM jobs")} if only_missing else set()
    made, bad = [], []
    for p in sorted(glob.glob(os.path.join(root, "jobs", "[0-9][0-9][0-9]*_*"))):
        if not os.path.isdir(p):
            continue
        try:
            r = _job_json_row(p)
        except (OSError, ValueError, TypeError) as e:
            r, why = None, str(e)
        else:
            why = "no readable job.json"
        if r is None:
            bad.append(f"{os.path.basename(p)}: {why}")
            continue
        if r[0] in have:
            continue
        fin.execute("INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?)", r)
        have.add(r[0])
        made.append(r[2])
    for p in sorted(glob.glob(os.path.join(root, "Trash", "*", "job.json")) +
                    glob.glob(os.path.join(root, "Trash", "*", "job", "job.json"))):
        try:
            r = _job_json_row(os.path.dirname(p), status="deleted")
        except (OSError, ValueError, TypeError):
            continue
        if r is None or r[0] in have:
            continue
        r = r[:2] + (r[2] if r[2][:3].isdigit() else f"{r[0]:03d}_deleted",) + r[3:]
        try:
            fin.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)", r)
        except sqlite3.IntegrityError:               # (a name a live job has: numbered apart)
            fin.execute("INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
                        r[:2] + (f"{r[2]}_deleted{r[0]}",) + r[3:])
        have.add(r[0])
        made.append(r[2] + " (deleted)")
    fin.commit()
    return made, bad


_STATS_ADDED = ("movie", "micrograph", "apix", "shape", "defocus_u", "defocus_v", "angle", "fit_res_a", "ctf",
                "shifts", "local")


def _mrc_box(path: str):
    """(box, apix) from an MRC header (a compact .npy stack: its records' box, apix from particles_format.json), None
    when unreadable."""
    import struct
    if path.endswith((".npy", ".i8z")):
        from .particlestore import meta_of, stack_shape
        try:
            return stack_shape(path)[1], (float(meta_of(path).get("apix") or 0) or None)
        except (OSError, ValueError):
            return None
    try:
        with open(path, "rb") as f:
            h = f.read(52)
        nx = struct.unpack("<i", h[0:4])[0]
        a = struct.unpack("<f", h[40:44])[0]
        mx = struct.unpack("<i", h[28:32])[0] or nx
        return nx, (a / mx if mx else None)
    except (OSError, struct.error):
        return None


def rebuild(root: str, log=print, dry_run: bool = False, wait_s: float = 60.0, force: bool = False) -> dict:
    """A new catalog from the project's folders (see the module's docstring); the old one (if any) copied aside to
    backups/rebuilt-<time>/ and replaced. dry_run: built and reported, nothing replaced. Returns {rows: per table,
    not_rebuilt: [what could not be made again], aside}."""
    from .project import PER_MOVIE
    root = os.path.abspath(root)
    rep = dict(time=time.time(), root=root, how="rebuild", dry_run=dry_run)
    miss: list[str] = []
    db = os.path.join(root, DB_NAME)
    if not dry_run:                                   # (writers stopped before the folders are read: nothing they do
        _claim(root, force)                           # afterwards can be left out of the new catalog)
    work = tempfile.mkdtemp(prefix="celeris_rebuild_")
    try:
        if not dry_run and os.path.exists(db):
            _stop_writers(root, wait_s, force, log)
        fin_p = os.path.join(work, "final.db")
        fin = sqlite3.connect(fin_p)
        try:
            _schema(fin)
            made, bad = _jobs_from_folders(fin, root)
            miss += [f"job folder {b}" for b in bad]
            jobs = {int(r[0]): (r[1], r[2], json.loads(r[3] or "{}"), r[4]) for r in
                    fin.execute("SELECT id, type, name, params, status FROM jobs")}
            # movies: the Import jobs' movies.npz (written at every import)
            import numpy as np
            n_mov = 0
            for jid, (typ, name, params, st) in sorted(jobs.items()):
                p = os.path.join(root, "jobs", name, "movies.npz")
                if not os.path.exists(p):
                    p = glob.glob(os.path.join(root, "Trash", name, "movies.npz"))
                    p = p[0] if p else None
                if p is None:
                    if typ == "Import":
                        miss.append(f"{name}: no movies.npz (its movies are not in the catalog)")
                    continue
                try:
                    z = np.load(p, allow_pickle=False)
                    cols = [k for k in ("id", "path", "stem", "subdir", "fingerprint", "import_job", "added")
                            if k in z.files]
                    rows = list(zip(*[z[k].tolist() for k in cols]))
                except (OSError, ValueError, KeyError) as e:
                    miss.append(f"{name}: movies.npz unreadable ({e})")
                    continue
                before = fin.total_changes
                fin.executemany(f"INSERT OR IGNORE INTO movies ({', '.join(cols)}) VALUES "
                                f"({', '.join('?' * len(cols))})", rows)
                n_mov += fin.total_changes - before
            by_path = {r[1]: int(r[0]) for r in fin.execute("SELECT id, path FROM movies")}
            mv = {int(r[0]): dict(stem=r[1], subdir=r[2] or "") for r in fin.execute("SELECT id, stem, subdir FROM movies")}
            by_stem = {(v["subdir"], v["stem"]): k for k, v in mv.items()}
            for jid, (typ, name, params, st) in sorted(jobs.items()):
                kind = PER_MOVIE.get(typ)
                if kind is None or st == "deleted":
                    continue
                jdir = os.path.join(root, "jobs", name)
                ddir = os.path.join(root, "data", f"{jid:03d}")
                if kind == "micrographs":
                    rows, unread = [], 0
                    for sp in glob.glob(os.path.join(ddir, "Stats", "**", "*.json"), recursive=True):
                        s = _read_json(sp)
                        m = by_path.get((s or {}).get("movie"))
                        if m is None:
                            sub = os.path.relpath(os.path.dirname(sp), os.path.join(ddir, "Stats"))
                            m = by_stem.get(("" if sub == "." else sub, os.path.basename(sp)[:-5]))
                        if s is None or m is None:
                            unread += 1
                            continue
                        shape = s.get("shape") or [0, 0]
                        meta = {k: v for k, v in s.items() if k not in _STATS_ADDED}
                        rows.append((jid, m, s.get("micrograph"), s.get("apix"), int(shape[0]), int(shape[1]),
                                     s.get("defocus_u"), s.get("defocus_v"), s.get("angle"), s.get("fit_res_a"),
                                     json.dumps(meta, default=str), os.path.getmtime(sp)))
                    fin.executemany("INSERT OR REPLACE INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
                    if unread:
                        miss.append(f"{name}: {unread} micrograph statistics files not matched to a movie")
                    if not rows and st == "finished":
                        miss.append(f"{name}: no micrograph statistics files (data/{jid:03d}/Stats): its micrographs "
                                    "are not in the catalog")
                    continue
                tname = "picks" if kind == "picks" else "particles"
                tdir = os.path.join(jdir, tname)
                if not os.path.isdir(tdir):
                    if st == "finished":
                        miss.append(f"{name}: no {tname} table")
                    continue
                try:
                    from .tables import ShardedTable
                    tab = ShardedTable(tdir)
                    col = ["keep"] if kind == "picks" and "keep" in tab.columns else ["uid"] if "uid" in tab.columns \
                        else None
                    z = tab.read(col)
                except Exception as e:                  # noqa: BLE001 - reported
                    miss.append(f"{name}: {tname} table unreadable ({type(e).__name__}: {e})")
                    continue
                movies = np.asarray(z["movie"]).astype(np.int64)
                t_mtime = os.path.getmtime(os.path.join(tdir, "index.json")) if os.path.exists(
                    os.path.join(tdir, "index.json")) else time.time()
                if kind == "picks":
                    keep = np.asarray(z["keep"], bool) if "keep" in z else np.ones(len(movies), bool)
                    th = params.get("threshold")
                    rows = [(jid, int(m), "picks", int((movies == m).sum()), int(keep[movies == m].sum()),
                             float(th) if isinstance(th, (int, float)) else None, t_mtime) for m in np.unique(movies)]
                    fin.executemany("INSERT OR REPLACE INTO picks VALUES (?,?,?,?,?,?,?)", rows)
                    continue
                lst = os.path.join(jdir, "stacks.json")
                rows, nostack = [], 0
                for m in np.unique(movies):
                    n = int((movies == m).sum())
                    if os.path.exists(lst):
                        sp = lst
                        box = params.get("box_px") or params.get("box")
                        hb = None
                    else:
                        v = mv.get(int(m))
                        sp = os.path.join(ddir, "Particles", v["subdir"], v["stem"] + ".mrcs") if v else ""
                        for ext in (".npy", ".i8z"):         # a compact stack (particlestore)
                            if v and not os.path.exists(sp):
                                sp = sp[:-5] + ext if sp.endswith(".mrcs") else sp[:-4] + ext
                        if v:                                # written again: its newest write (<stem>.w<k>.<ext>)
                            from .particlestore import stack_versions
                            vs = stack_versions(os.path.join(ddir, "Particles", v["subdir"], v["stem"] + ".mrcs"))
                            if vs:
                                sp = vs[-1][1]
                        if not v or not os.path.exists(sp):
                            nostack += 1
                            continue
                        hb = _mrc_box(sp)
                        box = hb[0] if hb else None
                    apix = hb[1] if hb else params.get("particle_apix") or params.get("apix")
                    rows.append((jid, int(m), "particles", os.path.relpath(sp, root), n,
                                 int(box) if box else None, float(apix) if apix else None, t_mtime))
                fin.executemany("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?)", rows)
                if nostack:
                    miss.append(f"{name}: {nostack} micrographs' particle stacks not found (their chunks rows are "
                                "not in the catalog)")
            fin.commit()
            rep["rows"] = {t: int(fin.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in _tables(fin)}
            rep["jobs_made"] = len(made)
        finally:
            fin.close()
        miss += ["the audit trail (its history of changes), the files' checksums, finalised records and signatures: "
                 "kept only in the catalog, they cannot be rebuilt from the folders (the previous catalog file is "
                 "kept aside; a new chain begins with this rebuild)",
                 "starred micrographs (stars), purged-file records (purged): kept only in the catalog",
                 "the map catalog (maps): made again from the files when the project opens"]
        rep["not_rebuilt"] = miss
        after = check(fin_p, full=True)
        if after:
            raise RuntimeError(f"the rebuilt catalog does not pass integrity_check: {after[:3]}")
        if dry_run:
            log(f"[catalog] rebuild (dry run): {rep['rows']}")
            return rep
        if os.path.exists(db):
            aside, _ = _set_aside(root, "rebuilt")
        else:
            aside = _new_aside(root, "rebuilt")
        rep["aside"] = os.path.relpath(aside, root)
        _swap(root, fin_p, aside, log)
        anc = os.path.join(root, "audit", "anchors.jsonl")     # (the heads of the earlier chain: they go with its
        if os.path.exists(anc):                                 # file, renamed, never deleted)
            pathmap.replace(anc, os.path.join(aside, "anchors.jsonl"))
        clear_damaged(root)
        rep["status"] = "rebuilt"
        _record(root, aside, rep)
        log(f"[catalog] rebuilt from the folders: {rep['rows']}; not rebuilt: {len(miss)} items (see "
            f"{os.path.join(aside, 'repair.json')})")
    finally:
        if not dry_run:
            _unclaim(root)
        shutil.rmtree(work, ignore_errors=True)
    if not dry_run:
        rep["audit"] = _audit_event(root, "catalog.rebuilt", rep, log)
    backup(root, log=log)
    return rep


# ---------------------------------------------------------------------------------------------- copies
def copy_catalog(src_db: str, dst: str) -> str:
    """A consistent copy of a catalog as a file of its own: SQLite's online backup into a temporary file on this
    machine's disk, put in the rollback journal (a backup inherits the source's WAL flag from its header, and WAL on a
    network file system corrupts), checked, copied to dst under a temporary name and renamed. The next connection
    there switches it to WAL when dst lies on a local disk."""
    tmpd = tempfile.mkdtemp(prefix="celeris_copy_")
    try:
        tmp = os.path.join(tmpd, "copy.db")
        s = sqlite3.connect(_ro_uri(src_db), uri=True, timeout=60)
        t = sqlite3.connect(tmp)
        try:
            s.backup(t)
            t.execute("PRAGMA journal_mode=DELETE")
            t.commit()
            probs = [str(r[0]) for r in t.execute("PRAGMA quick_check(20)").fetchall()]
        finally:
            t.close()
            s.close()
        if probs != ["ok"]:
            raise RuntimeError(f"the copy of {src_db} fails quick_check ({'; '.join(probs[:2])}): repair the catalog "
                               "first (celeris repair-catalog)")
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        part = f"{dst}.part{os.getpid()}"
        shutil.copyfile(tmp, part)
        with open(part, "rb+") as f:
            os.fsync(f.fileno())
        pathmap.replace(part, dst)
        return dst
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


COPY_SKIP = (DB_NAME, DB_NAME + "-wal", DB_NAME + "-shm", DB_NAME + "-journal", BACKUPS, "Trash", OWNER, REPAIRING,
             REPAIR_LOCK, DAMAGED, ".cluster_follower.json", "live.json")


def copy_project(src: str, dst: str, data: str = "copy", force: bool = False, log=print) -> dict:
    """A copy of a project in a new folder dst: its catalog by copy_catalog (consistent while the source is in use, in
    the rollback journal; copied first, put in place last), every other file as it is - except the source's backups,
    Trash, live session and the records of who serves, repairs or follows it. data: copy (data/ copied too), link
    (dst/data/NNN symbolic links to the source's job data folders: nothing heavy copied; the copy's new jobs get folders
    of their own, but re-running, resuming or purging a copied job would change the source's files) or none (no data:
    the copy's micrographs and stacks would have to be made again). Job or data folders that are links stay links to
    the same place. Jobs running, queued or waiting in the source are refused unless force, which marks them cancelled
    in the copy. Settings naming absolute paths inside the source still name them. A failed copy is removed."""
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    if not os.path.isfile(os.path.join(src, DB_NAME)):
        raise FileNotFoundError(f"no Celeris project at {src}")
    if os.path.exists(dst) and (not os.path.isdir(dst) or os.listdir(dst)):
        raise FileExistsError(f"{dst} exists and is not an empty folder")
    a, b = (os.path.join(pathmap.key(os.path.realpath(p)), "") for p in (src, dst))
    if b.startswith(a):                              # (also src itself; on Windows whatever the letter case)
        raise ValueError(f"{dst} lies inside the project {src}")
    if damaged(src):
        raise RuntimeError(f"the catalog of {src} is recorded as damaged: repair it first (celeris repair-catalog)")
    if data not in ("copy", "link", "none"):
        raise ValueError("data: copy, link or none")
    c = sqlite3.connect(_ro_uri(os.path.join(src, DB_NAME)), uri=True, timeout=60)
    try:
        active = [r[0] for r in c.execute("SELECT name FROM jobs WHERE status IN ('running', 'queued', 'waiting')")]
    finally:
        c.close()
    if active and not force:
        raise RuntimeError(f"{len(active)} jobs of {src} are running, queued or waiting ({', '.join(active[:5])}"
                           f"{' ...' if len(active) > 5 else ''}): let them end first, or copy with force (they are then "
                           "cancelled in the copy)")
    from .storage import claim_links             # src's folders on other disks marked as src's before their links are
    claim_links(src)                             # copied (data copy): the copy may never delete them (storage.py)
    made = not os.path.exists(dst)
    os.makedirs(dst, exist_ok=True)
    staged = os.path.join(dst, f".{DB_NAME}.copy{os.getpid()}")
    try:
        copy_catalog(os.path.join(src, DB_NAME), staged)      # (first: no job the catalog names is missing below)
        skip = set(COPY_SKIP) | {"data"}
        n = 0
        for e in sorted(os.listdir(src)):
            if e in skip or ".tmp" in e:
                continue
            a, b = os.path.join(src, e), os.path.join(dst, e)
            if os.path.isdir(a) and not os.path.islink(a):
                shutil.copytree(a, b, symlinks=True)
            else:
                shutil.copy2(a, b, follow_symlinks=False)
            n += 1
        sd = os.path.join(src, "data")
        if data == "copy" and os.path.isdir(sd):
            shutil.copytree(sd, os.path.join(dst, "data"), symlinks=True)
        elif data == "link" and os.path.isdir(sd):
            os.makedirs(os.path.join(dst, "data"))
            for e in sorted(os.listdir(sd)):
                os.symlink(os.path.join(sd, e), os.path.join(dst, "data", e))
        pathmap.replace(staged, os.path.join(dst, DB_NAME))
    except BaseException:
        if made:
            shutil.rmtree(dst, ignore_errors=True)
        else:
            for e in os.listdir(dst):
                p = os.path.join(dst, e)
                shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        raise
    if active:
        from .project import Project
        q = Project(dst)
        for name in active:
            j = q.job(name)
            q.set_status(j, "cancelled", dict(q.summary_of(j), error=f"copied from {src} while it was {j.status}"))
    out = dict(src=src, dst=dst, data=data, entries=n, cancelled=active,
               journal=journal_mode(os.path.join(dst, DB_NAME)))
    log(f"[catalog] {src} copied to {dst} (data: {data}; catalog in the {out['journal']} journal"
        + (f"; {len(active)} active jobs cancelled in the copy" if active else "") + ")")
    return out


# ---------------------------------------------------------------------------------------------- command line
def cli(argv=None, cmd: str = "") -> int:
    """celeris check-catalog | backup-catalog | repair-catalog | rebuild-catalog ROOT [options]."""
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    if not cmd and argv:
        cmd, argv = argv[0], argv[1:]
    ap = argparse.ArgumentParser(prog=f"celeris {cmd}", description={
        "check-catalog": "check a project's catalog (quick_check; --full: integrity_check)",
        "backup-catalog": "back a project's catalog up into <project>/backups/",
        "repair-catalog": "repair a damaged project catalog (the damaged files are copied aside, never deleted)",
        "rebuild-catalog": "make a project's catalog again from its job folders (last resort)",
        "copy-project": "copy a project to a new folder, its catalog consistently and in the rollback journal"}.get(cmd, cmd))
    ap.add_argument("root", help="the project folder (holding project.db)")
    if cmd == "copy-project":
        ap.add_argument("dst", help="the new project folder (must not exist, or be empty)")
        ap.add_argument("--force", action="store_true", help="copy although jobs run or are queued (cancelled in the copy)")
        ap.add_argument("--data", choices=("copy", "link", "none"), default="copy",
                        help="data/ (micrographs, stacks): copy it (default), link to the source's, or leave it out")
    if cmd == "backup-catalog":
        ap.add_argument("--to", default=None, help="write the copy to this file instead of <project>/backups/")
    if cmd == "check-catalog":
        ap.add_argument("--full", action="store_true")
    if cmd in ("repair-catalog", "rebuild-catalog"):
        ap.add_argument("--force", action="store_true",
                        help="go on although other processes of this machine have the catalog open")
        ap.add_argument("--wait", type=float, default=60.0, help="seconds to wait for them to close it (default 60)")
    if cmd == "repair-catalog":
        ap.add_argument("--backup", default=None, help="the backup to fill lost rows from (default: the newest intact)")
    if cmd == "rebuild-catalog":
        ap.add_argument("--dry-run", action="store_true", help="build and report, replace nothing")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    if cmd == "check-catalog":
        probs = check(os.path.join(root, DB_NAME), full=a.full)
        print("ok" if not probs else "damaged:\n  " + "\n  ".join(probs))
        if probs:
            mark_damaged(root, probs, "integrity_check" if a.full else "quick_check")
        return 1 if probs else 0
    if cmd == "copy-project":
        print(json.dumps(copy_project(root, a.dst, data=a.data, force=a.force), indent=1))
        return 0
    if cmd == "backup-catalog" and a.to:
        if os.path.realpath(a.to).startswith(os.path.realpath(os.path.join(root, DB_NAME))):
            ap.error("--to names the catalog itself")
        print(copy_catalog(os.path.join(root, DB_NAME), os.path.abspath(a.to)))
        return 0
    if cmd == "backup-catalog":
        p = backup(root, log=print)
        print(p or "no backup made (the catalog is damaged, or another backup runs)")
        return 0 if p else 1
    if cmd == "repair-catalog":
        rep = repair(root, wait_s=a.wait, force=a.force, backup_path=a.backup and os.path.abspath(a.backup))
        print(json.dumps(rep, indent=1, default=str))
        return 0 if rep.get("status") in ("repaired", "intact") else 1
    if cmd == "rebuild-catalog":
        rep = rebuild(root, dry_run=a.dry_run, wait_s=a.wait, force=a.force)
        print(json.dumps(rep, indent=1, default=str))
        return 0
    ap.error(f"unknown command {cmd!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(cli())
