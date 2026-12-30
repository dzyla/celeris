# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The project catalog's file (catalogdb.py), the pieces of a connection's turn: the turn files of a catalog, their
locks, which statements take the write lock, reads that poll, the switch lock."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "catalogdb")          # (this file's code runs in catalogdb's namespace: modparts.include)

import os
import sqlite3
import time
import weakref

from . import fsinfo
from .catalogdb_base import TURN_POLL_S, _writes, busy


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
TURN_REST_S = 1.0       # a write whose turn did not come within its busy timeout still waits this long for SQLite's lock
_turn_dirs: dict = {}   # TURN_DIR -> that folder, or "" when turns are off there (checked once per process)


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
