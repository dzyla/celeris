# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The project catalog's file (catalogdb.py), what a repair is made of: backup files and their names, tables
salvaged row by row, rows filled from a backup, the damaged file set aside and the new one swapped in."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "catalogdb")          # (this file's code runs in catalogdb's namespace: modparts.include)

import contextlib
import glob
import os
import shutil
import sqlite3
import threading
import time

from . import pathmap
from .catalogdb_base import (
    BACKUPS, BACKUP_ENV, DB_NAME, KEEP_DAYS, KEEP_RECENT, REPAIRING, _forget, _host, _opened, _read_json)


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


def _newest_mtime(root: str) -> int:
    """The newest backup's file time in nanoseconds (0: none) - the catalog's time at its snapshot (_catalog_mtime_ns)."""
    try:
        return max(os.stat(p).st_mtime_ns for p in (os.path.join(backup_dir(root), x)
                                                    for x in os.listdir(backup_dir(root)))
                   if os.path.basename(p).startswith("project-") and p.endswith(".db"))
    except (OSError, ValueError):
        return 0


def _mtime(p: str):
    """A file's mtime, None when it is not there: a -wal / -journal file goes when its last connection closes, also
    between a look and a stat."""
    try:
        return os.path.getmtime(p)
    except OSError:
        return None


def _catalog_mtime_ns(db: str) -> int:
    """The catalog's last change, in nanoseconds (a backup file gets exactly this time: a float set back can read one
    step lower, and the catalog then looks changed): its file's, or its -wal / -journal file's when that holds data.
    An empty one holds no commit; a read-only connection makes an empty -wal it cannot remove (it then looked changed
    after every backup)."""
    out = 0
    for p in (db, db + "-wal", db + "-journal"):
        try:
            st = os.stat(p)
        except OSError:
            continue
        if p == db or st.st_size:
            out = max(out, st.st_mtime_ns)
    return out


_backup_lock = threading.Lock()


def _auto_off() -> bool:
    return (os.environ.get(BACKUP_ENV) or "").strip().lower() in ("off", "0", "no", "false")


def last_full_check(root: str) -> float:
    d = _read_json(os.path.join(backup_dir(root), "last_check.json")) or {}
    return float(d.get("time") or 0)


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


LINEAR_PROBES = 4096       # rowids probed one by one past a damaged page before the steps grow (a few ms)


def _salvage_table(c: sqlite3.Connection, t: str, cols: list[str]) -> list[tuple]:
    """Every row of t that can still be read, by rowid ranges: a damaged page loses the rows on it, the scan finds the
    first rowid past it it can reach and goes on. That point is found by probing rowid by rowid (LINEAR_PROBES), then
    by ever larger steps and bisecting between the last step that failed and the first that did not (going on
    from the first good probe dropped 0.6-2.4x more readable rows than the damage took; sqlite3's .recover
    dropped none)."""
    out, nxt = [], 0                                  # (rowids here are positive: INTEGER PRIMARY KEY / implicit, from 1)
    q = f"SELECT rowid, {', '.join(cols)} FROM {t} WHERE rowid > ? ORDER BY rowid"
    pq = f"SELECT rowid FROM {t} WHERE rowid > ? ORDER BY rowid LIMIT 1"
    top = 1 << 62

    def probe(x: int):
        """(readable, the first rowid after x or None): whether the B-tree's path past x can be read."""
        try:
            r = c.execute(pq, (x,)).fetchone()
            return True, None if r is None else int(r[0])
        except sqlite3.DatabaseError:
            return False, None
    one = f"SELECT rowid, {', '.join(cols)} FROM {t} WHERE rowid = ?"

    def alone(x: int):
        """Row x read by itself (a search for rowid > x starts at x: the row at a readable point is not in the scan)."""
        try:
            row = c.execute(one, (x,)).fetchone()
            if row is not None:
                out.append(tuple(row[1:]))
        except sqlite3.DatabaseError:
            pass                                      # (its content does not read: that row alone is lost)
    while True:
        try:
            for row in c.execute(q, (nxt,)):
                out.append(tuple(row[1:]))
                nxt = row[0]
            return out
        except sqlite3.DatabaseError:
            ok, r = probe(nxt)
            if ok:                                    # (the path to the next row reads: the scan failed on that row's
                if r is None:                         # own content - an overflow page - or on the step past it, which
                    return out                        # sqlite3's cursor takes before handing a row out: read alone)
                alone(r)
                nxt = r
                continue
            hi = None                                 # (rowid by rowid first: the first readable point exactly - a
            for x in range(nxt + 1, nxt + 1 + LINEAR_PROBES):    # sparser search can step over a readable stretch
                if probe(x)[0]:                       # between two damaged ones)
                    hi = x
                    break
            lo, step = nxt + LINEAR_PROBES, 4 * LINEAR_PROBES  # (lo: a probe that failed)
            while hi is None:                         # (then ever larger steps: rowids far apart)
                if nxt + step >= top:
                    return out
                if probe(nxt + step)[0]:
                    hi = nxt + step
                    break
                lo, step = nxt + step, step * 4
            while hi - lo > 1:                        # (the smallest readable point between lo and hi)
                mid = (lo + hi) // 2
                if probe(mid)[0]:
                    hi = mid
                else:
                    lo = mid
            alone(hi)
            nxt = hi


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
    rep = os.path.join(aside, "replaced")
    os.makedirs(rep, exist_ok=True)
    for old in glob.glob(glob.escape(db) + ".new*"):  # (staged by a repair that died before its swap - the caller holds
        if old[len(db) + 4:].isdigit():               # the repair marker, so none runs: a full catalog copy kept in the
            with contextlib.suppress(OSError):        # backups, where only editors may read it, not in the root)
                pathmap.replace(old, os.path.join(rep, os.path.basename(old)))
    with contextlib.suppress(OSError):              # (staged by a dead repair whose pid this process has now)
        if os.path.exists(staged):
            pathmap.replace(staged, os.path.join(rep, os.path.basename(staged) + ".old"))
    try:
        shutil.copyfile(new_db, staged)
        with open(staged, "rb+") as f:
            os.fsync(f.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(staged)
        raise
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


def _unclaim(root: str):
    """The repair marker removed - only this process's - and its beat stopped."""
    with _marker_mu:                                  # (a beat in progress finishes first and writes nothing after)
        ev = _marker_beats.pop(root, None)
        if ev is not None:
            ev.set()
        p = os.path.join(root, REPAIRING)
        cur = _read_json(p)
        if cur and cur.get("host") == _host() and cur.get("pid") == os.getpid():
            try:
                os.remove(p)
            except OSError:
                pass
    _forget(root)
