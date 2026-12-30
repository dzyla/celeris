# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The project catalog's file (catalogdb.py), the names and small helpers everything else reads: file names, waits,
errors, this process and host, JSON marker files, SQLite URIs, a snapshot, which statements write."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "catalogdb")          # (this file's code runs in catalogdb's namespace: modparts.include)

import json
import os
import re
import socket
import sqlite3
import time
from urllib.parse import quote

DB_NAME = "project.db"
BACKUPS = "backups"                 # <project>/backups/: catalog backups, damaged files set aside, the repair record
DAMAGED = "catalog-damaged.json"    # <project>/: the catalog failed a check (writes refused until repaired)
REPAIRING = ".catalog-repair.json"  # <project>/: a repair runs (writes refused meanwhile)
REPAIR_LOCK = ".catalog-repair.lock"  # <project>/: flock'ed while a repair / rebuild takes or judges the marker
CATALOG_SWITCH = ".catalog-switch.lock"   # <project>/: the WAL switch's waiter lock where this machine has no turn folder
OWNER = ".catalog-owner.json"       # <project>/: the dashboard that serves the project (network file systems; a served
                                    # dashboard's on any: other_dashboard)
WRITER = ".catalog-writer.json"     # <project>/: the machine whose processes write the catalog (network file systems:
                                    # catalogdb.take_lease; its processes renew it, another machine's are refused)
WRITER_LOCK = ".catalog-writer.lock"    # <project>/: flock'ed while a process of the holding machine changes that record
JOURNAL_ENV = "CELERIS_CATALOG_JOURNAL"
LEASE_ENV = "CELERIS_CATALOG_LEASE"
BACKUP_ENV = "CELERIS_CATALOG_BACKUPS"     # off: no automatic backups (after_job, care; tests/conftest.py sets it)
BUSY_S = 30.0                       # how long a connection waits for another's lock (sqlite3.connect timeout)
CHECK_TTL_S = 1.0                   # the refusal (markers, owner) is looked at again after this long, per process
OWNER_BEAT_S = 30.0                 # the dashboard renews its owner record this often
OWNER_STALE_S = 600.0               # ... and another machine takes it for gone after this long (clocks of a login
                                    # node, cluster nodes and a parallel file system were seen ~2 min apart)
WRITER_STALE_S = OWNER_STALE_S      # another machine takes the writer lease for gone this long after its last renewal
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
REFUSE_HOLD_S = 15.0        # ... and once that failed, writes of this process are refused at once for this long
TURN_POLL_S = (0.001, 0.004)    # a writer waiting for its turn (rollback journal) looks again after a pause in this range
WRITE_WORDS = ("INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP", "ALTER", "BEGIN", "SAVEPOINT", "REINDEX",
               "VACUUM", "ANALYZE", "ATTACH", "DETACH")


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


def busy(e: BaseException) -> bool:
    """The error of a statement that waited BUSY_S for another connection's lock ("database is locked" / "busy")."""
    m = str(e).lower()
    return isinstance(e, sqlite3.OperationalError) and ("locked" in m or "busy" in m)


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


def damaged(root: str) -> dict | None:
    """The damage record of a project's catalog (catalog-damaged.json), None when none is recorded."""
    return _read_json(os.path.join(root, DAMAGED))


def _forget(root: str):
    _refusals.pop(os.path.abspath(root), None)


_opened: dict = {}          # (root, inode) -> problems found at open (once per process)
_suspected: dict = {}       # root -> monotonic time of the last check after an error
