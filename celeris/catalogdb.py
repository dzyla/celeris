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
scripts, MCP) write as before: SQLite's own locks serialise them there (rollback journal, one kernel's locks). Without
a dashboard the writer lease (.catalog-writer.json, take_lease) does the same: the first write of a process takes or
joins it for its machine, processes of other machines are refused. Cluster nodes never open project.db (cluster.py).
CELERIS_CATALOG_LEASE=off turns both checks off.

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
from . import modparts

modparts.include(__name__, (                    # the parts' code runs here, in this module's namespace
    "catalogdb_base", "catalogdb_turnfiles", "catalogdb_salvage", "catalogdb_copy"))
# (the parts' names, in this namespace already: stated for readers and linters)
from .catalogdb_base import (
    DB_NAME, BACKUPS, DAMAGED, REPAIRING, REPAIR_LOCK, CATALOG_SWITCH, OWNER, WRITER, WRITER_LOCK, WRITER_STALE_S,
    JOURNAL_ENV, LEASE_ENV, BACKUP_ENV,
    BUSY_S, CHECK_TTL_S, OWNER_BEAT_S, OWNER_STALE_S, BACKUP_EVERY_S, AFTER_JOB_S, FULL_CHECK_S, KEEP_RECENT,
    KEEP_DAYS, SUSPECT_GAP_S, DAMAGE_WORDS, CatalogRefused, CatalogMissing, CatalogBusy, _host, _proc_start, _alive,
    _read_json, _me, _root_of, file_uri, _ro_uri, snapshot, looks_damaged, _network, _pending, _walheld,
    REFUSE_HOLD_S, TURN_POLL_S, WRITE_WORDS, migration_pending, wal_refusal, _LOCAL_PRAGMAS, _WRITE_PRAGMAS, _DML,
    _writes, busy, schema_needed, journal_mode, _refusals, _owners, damaged, _forget, _opened, _suspected)
from .catalogdb_turnfiles import (
    _NO_TURN, TURN_REST_S, _turn_dirs, _check_turn_dir, _turn_file, _unlock, _takes_write_lock, _readers,
    _reads_open, _busy_wait, READ_LOOK_MS, READ_FAST_S, READ_POLL_S, _plain_read, _read_polled, _turn_done,
    _turn_release, _switch, _open_shared)
from .catalogdb_salvage import (
    backup_dir, backups, _backup_key, _backup_name, _newest_mtime, _mtime, _catalog_mtime_ns,
    _backup_lock, _auto_off, last_full_check, prune, _schema, _tables, PER_MOVIE_T, MAP_T, _cols, _salvage_table, _recover_py, _copy_rows,
    _file_ok, _job_dir, _table_movies, _fill_from_backup, _swap, _new_aside, _set_aside, _unclaim)
from .catalogdb_copy import (
    _audit_event, _job_json_row, _jobs_from_folders, _STATS_ADDED, _mrc_box, copy_catalog, COPY_SKIP, copy_project)

CLAIM_WAIT_S = 10.0                 # how long taking the marker waits for another process's look (milliseconds)


def _write_json(path: str, d: dict):
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    pathmap.replace(tmp, path)


SWITCH_WAIT_S = 60.0        # a write to a WAL catalog on a network file system waits this long for the switch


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
    _lease = None           # the catalog's path when it lies on a network file system (its writes take the lease)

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


TURN_DIR = "/var/tmp/celeris-catalog-turns"     # this machine's turn files (not $TMPDIR: per job under a batch system)
_turn_conns = weakref.WeakSet()     # connections with open turn files (a forked child forgets them)


def turn_dir() -> str:
    """This machine's folder of turn files (TURN_DIR), "" when turns are off."""
    d = TURN_DIR
    got = _turn_dirs.get(d)
    if got is None:
        got = _turn_dirs[d] = _check_turn_dir(d)
    return got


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


def _write(c, cur, sql, run, *args):
    """run(*args) - a statement of c through cursor cur - after taking this machine's writer's turn when the statement
    takes SQLite's write lock (_turn_take); the turn given back when c's transaction has ended (_turn_done)."""
    took = None
    lk = getattr(c, "_lease", None)
    if lk is not None and not c._in_gate and _takes_write_lock(sql):       # (another machine's lease: refused, nothing
        msg = take_lease(_root_of(lk))                                      # written)
        if msg:
            raise CatalogRefused(msg)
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
    msg = wal_refusal(key) or (take_lease(_root_of(key)) if getattr(c, "_lease", None) else "")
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
    if isinstance(c, Connection) and on_network(db_path):
        c._lease = key
    try:
        cur = str(c.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    except sqlite3.DatabaseError:
        return ""
    busy_ms = int(busy_s * 1000)
    if cur != want and cur in ("wal", "delete", "truncate", "persist") and not (
            getattr(c, "_lease", None) and take_lease(_root_of(key))):     # (a switch writes the file: lease first)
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


def _refusal_now(root: str) -> str:
    d = damaged(root)
    if d:
        return (f"the project catalog {os.path.join(root, DB_NAME)} is damaged ({str(d.get('reason') or '')[:200]}): "
                f"nothing is written to it until it is repaired - the dashboard's Repair button, "
                f"`celeris repair-catalog {root}`, or cel.open(...).repair_catalog()")
    r = _read_json(os.path.join(root, REPAIRING))
    if r and _marker_live(r):
        return (f"the project catalog of {root} is being repaired (pid {r.get('pid')} on {r.get('host')}): try again "
                f"when it has finished. If that repair was stopped, its marker lapses {int(REPAIR_STALE_S // 60)} min "
                f"after its last sign of life ({_marker_age(r)} s ago); then run `celeris repair-catalog {root}` if the "
                "catalog is still recorded as damaged")
    if _lease_off():
        return ""
    if on_network(os.path.join(root, DB_NAME)):      # (the writer lease comes first: its machine writes, a dashboard
        rec = writer_lease(root)                     # of another machine included waits until its holders have ended)
        if rec and _lease_live(rec):
            return "" if rec.get("host") == _host() else _lease_words(root, rec)
    return _owner_refusal(root)


def _owner_refusal(root: str) -> str:
    """Why this process may not write: a live dashboard of another machine serves the project ("" when none)."""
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


# ---------------------------------------------------------------------------------------------- the writer lease
# A catalog on a network file system is written from one machine at a time. SQLite's rollback journal relies on file
# locks, and on some network file systems (BeeGFS as mounted on a cluster) a lock taken on one machine
# is not seen on another: processes of two machines writing one catalog (API scripts, CLI, MCP; no dashboard) got
# "database disk image is malformed" within 18 s. So the first write of a process takes the project's writer lease
# (<project>/.catalog-writer.json: machine, user, the processes of that machine holding it, a beat) - made exclusively
# when there is none, joined when it is this machine's, taken over when another machine's beat is older than
# WRITER_STALE_S - and renews it every OWNER_BEAT_S from a thread while the process lives; its end takes the process off
# the record (the last one removes it). A process of another machine is refused (write_refusal / take_lease), a
# dashboard of another machine too: the lease comes before the owner record (a holder giving it up while one of its
# transactions was still open would let two machines write). Processes of a machine without the lease are refused
# while a dashboard of another machine serves the project (the owner record), as before.
_lease_ok: dict = {}        # root -> monotonic time this process last saw its machine holding the lease
_lease_beats: dict = {}     # root -> this process's beat thread
_lease_mu = threading.Lock()
_lease_idle: set = set()    # projects a dashboard stopped serving: the lease goes at the first beat after a beat's time
#                             with no write (not at once: one of its requests may still be in a transaction)


def _lease_off() -> bool:
    return (os.environ.get(LEASE_ENV) or "").strip().lower() in ("off", "0", "no", "false")


def writer_lease(root: str) -> dict | None:
    """The writer lease record of a project's catalog (network file systems), None without one."""
    return _read_json(os.path.join(os.path.abspath(root), WRITER))


def _lease_live(rec: dict | None) -> bool:
    """A lease record still held: on this machine by a process that runs, on another by a beat younger than
    WRITER_STALE_S (another machine's processes cannot be looked at)."""
    if not rec:
        return False
    if rec.get("host") == _host():
        return any(_alive(dict(h, host=rec["host"])) for h in rec.get("holders") or [])
    try:
        return time.time() - float(rec.get("beat") or 0) < WRITER_STALE_S
    except (TypeError, ValueError):
        return False


def _lease_words(root: str, rec: dict) -> str:
    try:
        age = max(0, int(time.time() - float(rec.get("beat") or 0)))
    except (TypeError, ValueError):
        age = 0
    pids = ", ".join(str(h.get("pid")) for h in (rec.get("holders") or [])[:5])
    return (f"the project catalog of {root} is being written by processes on {rec.get('host')} (user "
            f"{rec.get('user') or '?'}, pid {pids or '?'}); it lies on a network file system, where two machines writing "
            f"it can corrupt it, so this process on {_host()} only reads it: run this on {rec.get('host')}, or wait until "
            f"those processes have ended (the lease lapses {int(WRITER_STALE_S // 60)} min after its last renewal, "
            f"{age} s ago; {LEASE_ENV}=off overrides this check)")


def lease_refusal(root: str) -> str:
    """Why this process may not write the catalog because another machine holds its writer lease ("" when it may)."""
    root = os.path.abspath(root)
    if _lease_off() or not on_network(os.path.join(root, DB_NAME)):
        return ""
    rec = writer_lease(root)
    if rec and rec.get("host") != _host() and _lease_live(rec):
        return _lease_words(root, rec)
    return ""


@contextlib.contextmanager
def _lease_lock(root: str):
    """This machine's processes change the lease record one at a time (a flock on WRITER_LOCK: seen by the processes
    of one machine, which is all it has to order; without flock there, no lock)."""
    fd = None
    try:
        fd = os.open(os.path.join(root, WRITER_LOCK), os.O_RDWR | os.O_CREAT, 0o666)
    except OSError:
        pass
    got = False
    if fd is not None:
        from .dashboards import _try_lock, _unlock
        t0 = time.monotonic()
        try:
            while not (got := _try_lock(fd)):
                if time.monotonic() - t0 > 30.0:
                    os.close(fd)
                    raise CatalogRefused(f"the writer lease record of {root} is held locked by another process of this "
                                         "machine: nothing was written, try again")
                time.sleep(0.01)
        except OSError:                              # (no flock in this folder: no lock)
            got = False
    try:
        yield
    finally:
        if fd is not None:
            if got:
                _unlock(fd)
            os.close(fd)


def _lease_create(p: str, rec: dict) -> bool:
    """rec written to p only if p does not exist (a hard link of a finished file; O_EXCL where links are not
    supported): whether it was written."""
    body = json.dumps(rec, default=str)
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, p)
            return True
        except FileExistsError:
            return False
        except OSError:
            try:
                fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                return False
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(body)
            return True
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)


def _me_holder() -> dict:
    return dict(pid=os.getpid(), start=_proc_start(os.getpid()))


def _lease_renew(root: str, add: bool = True) -> bool:
    """This machine's lease record renewed: dead processes dropped, this one added (add) or taken off (not add; the
    record removed when no holder is left). False when the record is not this machine's (gone or another's)."""
    p = os.path.join(root, WRITER)
    me = _me_holder()
    with _lease_lock(root):
        rec = _read_json(p)
        if not rec or rec.get("host") != _host():
            return False
        if add and not _beat_fresh(rec, WRITER_STALE_S):    # (lapsed: another machine may be taking it over now -
            return False                                    # taken again by the rename-aside path, never rewritten)
        hs = [h for h in rec.get("holders") or [] if not (h.get("pid") == me["pid"] and h.get("start") == me["start"])
              and _alive(dict(h, host=rec["host"]))]
        if add:
            hs.append(me)
        if not hs:
            with contextlib.suppress(OSError):
                os.remove(p)
            return True
        rec.update(holders=hs, beat=time.time())
        _write_json(p, rec)
        return True


def _beat_fresh(rec: dict, within: float) -> bool:
    try:
        return time.time() - float(rec.get("beat") or 0) < within
    except (TypeError, ValueError):
        return False


def _lease_take(root: str) -> str:
    p = os.path.join(root, WRITER)
    me = _me_holder()
    for _ in range(5):
        rec = _read_json(p)
        if rec is None:
            if os.path.exists(p):                     # (unreadable: an old torn file is stale, a new one is being made)
                try:
                    old = time.time() - os.stat(p).st_mtime > WRITER_STALE_S
                except OSError:
                    continue
                if not old:
                    time.sleep(0.05)
                    continue
                rec = {}
            else:
                msg = _owner_refusal(root)            # (a dashboard of another machine serves it: no new lease here -
                if msg:                               # the first of the two to hold the project keeps it)
                    return msg
                new = dict(host=_host(), user=_user(), since=time.time(), beat=time.time(), holders=[me])
                if _lease_create(p, new):
                    return ""
                continue
        if rec and rec.get("host") == _host() and _beat_fresh(rec, WRITER_STALE_S):
            hs = rec.get("holders") or []
            mine = any(h.get("pid") == me["pid"] and h.get("start") == me["start"] for h in hs)
            if not mine and not any(_alive(dict(h, host=rec["host"])) for h in hs):
                msg = _owner_refusal(root)            # (its holders all ended: a new lease, not joined past a
                if msg:                               # dashboard of another machine)
                    return msg
            if (mine and _beat_fresh(rec, OWNER_BEAT_S)) or _lease_renew(root):
                return ""
            continue
        if rec and rec.get("host") != _host() and _lease_live(rec):
            return _lease_words(root, rec)
        msg = _owner_refusal(root)
        if msg:
            return msg
        aside = f"{p}.stale{os.getpid()}_{threading.get_ident()}"      # a lapsed lease (another machine's, or this
        try:                                                           # one's after 10 min without a beat): set aside
            #                                                            (one rename wins), checked, then made ours
            os.rename(p, aside)
        except OSError:
            continue
        if (_read_json(aside) or {}) != (rec or {}):  # (taken and renewed in between by another machine: put back)
            with contextlib.suppress(OSError):
                os.link(aside, p)
        with contextlib.suppress(OSError):
            os.remove(aside)
    return (f"the writer lease of the project catalog of {root} could not be taken (other processes change it at the "
            "same moment): nothing was written, try again")


def _lease_beat(root: str):
    while True:
        time.sleep(OWNER_BEAT_S)
        with _lease_mu:                                 # (a release meanwhile: never renewed or taken again after it)
            if _lease_beats.get(root) is not threading.current_thread():
                return
            if root in _lease_idle and time.monotonic() - _lease_ok.get(root, 0.0) > OWNER_BEAT_S:
                _lease_idle.discard(root)
                _lease_beats.pop(root, None)
                _lease_ok.pop(root, None)
                with contextlib.suppress(Exception):
                    _lease_renew(root, add=False)
                return
            try:
                ok = _lease_renew(root)
            except Exception:                           # noqa: BLE001 - the beat must keep running
                ok = True
            if not ok:
                try:
                    ok = not _lease_take(root)
                except Exception:                       # noqa: BLE001
                    ok = False
            if not ok:
                _lease_ok.pop(root, None)
                _lease_beats.pop(root, None)
                return


def take_lease(root: str) -> str:
    """Before this process writes the catalog (the write gate: a statement that takes SQLite's write lock): the
    project's writer lease taken or joined for this machine ("" - and renewed from a thread while the process lives),
    or why not (another machine holds it). Only on network file systems; looked at again after CHECK_TTL_S."""
    root = os.path.abspath(root)
    t = _lease_ok.get(root)                           # (first: on_network stats the path - every write statement
    if t is not None and time.monotonic() - t < CHECK_TTL_S:    # comes here)
        return ""
    if _lease_off() or not on_network(os.path.join(root, DB_NAME)):
        return ""
    with _lease_mu:                                   # (a release by another thread cannot come between the take and
        _lease_idle.discard(root)                     # its record here)
        msg = _lease_take(root)
        if msg:
            _lease_ok.pop(root, None)
        else:
            _lease_ok[root] = time.monotonic()
            if root not in _lease_beats:
                th = threading.Thread(target=_lease_beat, args=(root,), daemon=True, name="catalog-lease")
                _lease_beats[root] = th
                th.start()
    if msg:
        _forget(root)
    return msg


def release_lease(root: str):
    """This process takes itself off the project's writer lease (the last holder removes it); its beat stops."""
    root = os.path.abspath(root)
    with _lease_mu:
        had = _lease_beats.pop(root, None) is not None
        _lease_ok.pop(root, None)
        if had:                                       # (a process that never took it leaves no file behind)
            with contextlib.suppress(Exception):
                _lease_renew(root, add=False)


def _lease_release_all():
    for root in list(_lease_beats):
        release_lease(root)


def _lease_forget_in_fork():
    """A forked child holds no lease of its parent's (its beat thread did not come along): its first write joins. Its
    mutex is a new one (another thread of the parent may have held it at the fork)."""
    global _lease_mu, _marker_mu
    _lease_mu = threading.Lock()
    _marker_mu = threading.Lock()
    _lease_ok.clear()
    _lease_beats.clear()
    _lease_idle.clear()
    _marker_beats.clear()


import atexit  # noqa: E402
atexit.register(_lease_release_all)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_lease_forget_in_fork)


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
    with _lease_mu:                                  # (and its writer lease, once its writes have stopped: a dashboard
        if os.path.abspath(root) in _lease_beats:    # that keeps running holds none)
            _lease_idle.add(os.path.abspath(root))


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
    if if_changed and newest and _catalog_mtime_ns(db) <= newest:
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
            taken = _catalog_mtime_ns(db)            # (the catalog's time when the snapshot starts: the backup file
            s.backup(t)                              # gets it: else a commit during the check / copy would be
            #                                          taken as backed up, the backup file's own time being later)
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
        if taken:
            os.utime(part, ns=(taken, taken))        # (if_changed compares the catalog's time with this)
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


def after_job(root: str):
    """A job ended: a backup unless one is younger than AFTER_JOB_S (never fails the caller)."""
    if _auto_off():
        return
    try:
        backup(root, min_gap_s=AFTER_JOB_S, if_changed=True)
    except Exception:                               # noqa: BLE001 - a backup is never why a job fails
        pass


def care(root: str, log=None) -> str | None:
    """The dashboard's periodic call: a backup every BACKUP_EVERY_S when the catalog changed, with a full
    integrity_check of the copy once FULL_CHECK_S has passed since the last one."""
    if _auto_off():
        return None
    full = time.time() - last_full_check(root) >= FULL_CHECK_S
    return backup(root, min_gap_s=0 if full else BACKUP_EVERY_S, if_changed=not full, full=full, log=log)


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


REPAIR_STALE_S = OWNER_STALE_S     # a repair marker of another machine without a beat this long: a dead repair's
_marker_beats: dict = {}           # root -> Event that ends this process's repair marker beat


def _marker_age(rec: dict) -> int:
    try:
        return max(0, int(time.time() - float(rec.get("beat") or rec.get("time") or 0)))
    except (TypeError, ValueError):
        return 1 << 30


def _marker_live(rec: dict | None) -> bool:
    """A repair marker of a repair still running: on this machine its process runs (and it is younger than a day: a
    reused pid), on another machine its beat (renewed every OWNER_BEAT_S while the repair runs) is younger than
    REPAIR_STALE_S. Without the beat a repair killed on one machine would refuse every write from another for 24 h, and
    a later repair there could not take its marker over."""
    if not rec:
        return False
    if rec.get("host") == _host():
        return _alive(rec) and _marker_age(rec) < 86400
    return _marker_age(rec) < REPAIR_STALE_S


_marker_mu = threading.Lock()      # a beat's look and write, against _unclaim's removal


def _marker_beat(root: str, me: dict, done: threading.Event):
    p = os.path.join(root, REPAIRING)
    while not done.wait(OWNER_BEAT_S):
        with _marker_mu:
            if done.is_set():
                return
            cur = _read_json(p)
            if not cur or cur.get("host") != me["host"] or cur.get("pid") != me["pid"]:
                return
            with contextlib.suppress(OSError):
                _write_json(p, dict(cur, beat=time.time()))


def _claim(root: str, force: bool = False):
    """This process takes the repair marker (.catalog-repair.json, created exclusively): CatalogBusy when another live
    repair / rebuild holds it, or when a live dashboard on another machine serves the project (its processes cannot be
    seen from here; force: go on)."""
    o = owner(root)
    if o and o.get("host") != _host() and _owner_live(o) and on_network(os.path.join(root, DB_NAME)) and not force:
        raise CatalogBusy(f"the project is served by the dashboard on {o.get('host')} (pid {o.get('pid')}): repair it "
                          "there (its processes cannot be seen from this machine), or stop that dashboard first")
    if not force:                                     # (processes of another machine writing it: not seen from here)
        _lease_busy(root)
    p = os.path.join(root, REPAIRING)
    with _marker_lock(root):     # (the look and the take as one: a marker made but not yet written read empty - a
        for _ in range(3):       # dead repair's - and both repairs went on)
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                cur = _read_json(p)
                if cur and _marker_live(cur):
                    raise CatalogBusy(f"another repair of {root} runs (pid {cur.get('pid')} on {cur.get('host')}); if it "
                                      f"was stopped, its marker lapses {int(REPAIR_STALE_S // 60)} min after its last "
                                      f"sign of life ({_marker_age(cur)} s ago)") from None
                if cur is None:                          # (unreadable: being written now, or torn - judged by its age)
                    try:
                        if time.time() - os.stat(p).st_mtime < REPAIR_STALE_S:
                            raise CatalogBusy(f"another repair of {root} is taking the repair marker") from None
                    except FileNotFoundError:
                        continue
                aside = f"{p}.stale{os.getpid()}_{threading.get_ident()}"   # (a repair that died: its marker set
                try:                                     # aside - one rename wins -, checked to be the one judged, and
                    os.rename(p, aside)                  # put back if another machine's repair took it meanwhile)
                except OSError:
                    continue
                if _read_json(aside) != cur:
                    with contextlib.suppress(OSError):
                        os.link(aside, p)
                with contextlib.suppress(OSError):
                    os.remove(aside)
                continue
            me = dict(_me(), beat=time.time())
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(me, f)
            done = threading.Event()
            old = _marker_beats.pop(root, None)
            if old is not None:
                old.set()
            _marker_beats[root] = done
            threading.Thread(target=_marker_beat, args=(root, me, done), daemon=True, name="repair-marker").start()
            _forget(root)
            if not force:                             # (again with the marker up: a lease taken between the look
                try:                                  # above and the marker is seen now; later writers see the marker)
                    _lease_busy(root)
                except CatalogBusy:
                    _unclaim(root)
                    raise
            return
    raise CatalogBusy(f"could not take the repair marker {p}")


def _lease_busy(root: str):
    """CatalogBusy when processes of another machine hold the project's writer lease (a repair cannot see them)."""
    w = writer_lease(root)
    if w and w.get("host") != _host() and _lease_live(w) and on_network(os.path.join(root, DB_NAME)):
        raise CatalogBusy(f"processes on {w.get('host')} write the project's catalog (its writer lease): repair it there, "
                          "or when they have ended (their processes cannot be seen from this machine)")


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
    work = tempfile.mkdtemp(prefix="celeris_repair_")    # (before the marker: a failure here leaves none beating)
    claimed = False
    try:
        _claim(root, force)
        claimed = True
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
            claimed = False                          # (not again in finally: another repair may hold it by then)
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
        if claimed:                                   # (a refused claim: the marker is another repair's)
            _unclaim(root)
        shutil.rmtree(work, ignore_errors=True)
    rep["audit"] = _audit_event(root, "catalog.repaired", rep, log)
    backup(root, log=log)
    return rep


def rebuild(root: str, log=print, dry_run: bool = False, wait_s: float = 60.0, force: bool = False) -> dict:
    """A new catalog from the project's folders (see the module's docstring); the old one (if any) copied aside to
    backups/rebuilt-<time>/ and replaced. dry_run: built and reported, nothing replaced. Returns {rows: per table,
    not_rebuilt: [what could not be made again], aside}."""
    from .project import PER_MOVIE
    root = os.path.abspath(root)
    rep = dict(time=time.time(), root=root, how="rebuild", dry_run=dry_run)
    miss: list[str] = []
    db = os.path.join(root, DB_NAME)
    work = tempfile.mkdtemp(prefix="celeris_rebuild_")
    claimed = False
    try:
        if not dry_run:                               # (writers stopped before the folders are read: nothing they do
            _claim(root, force)                       # afterwards can be left out of the new catalog)
            claimed = True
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
                            # (first write's name + the other movies' stems: x.w2's stack is not x's write 2)
                            others = {u["stem"].lower() for u in mv.values() if u is not v}
                            vs = stack_versions(os.path.join(ddir, "Particles", v["subdir"], v["stem"] + ".mrcs"),
                                                first=True, taken=lambda st: st.lower() in others)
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
        if claimed:
            _unclaim(root)
        shutil.rmtree(work, ignore_errors=True)
    if not dry_run:
        rep["audit"] = _audit_event(root, "catalog.rebuilt", rep, log)
    backup(root, log=log)
    return rep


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
