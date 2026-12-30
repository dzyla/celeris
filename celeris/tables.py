# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sharded per-particle tables (docs/project-design.md, "Particle tables").

A table is a directory:

    index.json                  columns (name -> dtype), shards: file, rows, movie ids and their row ranges
    shard_00000.npz ...         numbers only, uncompressed, one column per member; immutable once written
    staging/<movie id>.npz      micrographs added since the last full shard (live jobs)

Rows are grouped by micrograph. append() writes a micrograph to staging; once `shard_size` micrographs are staged
they are merged into a new shard (never rewritten afterwards); close() merges the rest. Reads see shards and
staging; a staged micrograph replaces the rows a shard holds for it (a micrograph made again: a rebuild, a movie
forgotten and processed again), and the flush that merges it drops it from the older shard's index entry. A crash
between writing a shard and removing its staging files is harmless: the staged rows are the shard's, merged again
by the next flush. write() replaces the whole table; drop() removes micrographs. Readers re-read the index and read
again when it changed meanwhile (a reader of a live table never misses the micrographs a flush moved).

A column only some micrographs hold (a column added by a later version of the job's code, a job resumed or continued
Live: _missing) reads in the others as NaN when it is a float (or complex) column - "not known", never a value: an
older Pick micrograph's automatic threshold auto_th or P(ice) `region` read as 0.0 was taken as a threshold of 0 and
an ice probability of 0 - and as 0 / False when it is an integer or boolean column, which
have no "not known" value (a reader needing to tell those apart checks which micrographs hold the column). A flush
writes the filled values into the merged shard, so the rule holds after the merge too.

Why this layout (measured, 10,000 micrographs x 500 particles, cold reads): 40 shards read in 0.13 s from NVMe and
1.6 s over NFS on 1 GbE, against 2.4 s and 7.3 s for 10,000 per-micrograph files (and ~2 min estimated on a local
HDD: one seek per file). Text (names, paths) is not stored per particle: it is 6x the bytes of the numbers.
"""
from __future__ import annotations

import errno
import glob
import json
import os
import threading
import time

import numpy as np
from . import pathmap


NO_FSYNC = {errno.EINVAL, errno.ENOSYS, getattr(errno, "ENOTSUP", -1), getattr(errno, "EOPNOTSUPP", -1)}
                             # fsync errors that mean "not supported here" (passed over: the rename alone); any other
                             # (EIO, a late ENOSPC) is data not written and is raised

DEFER_FLUSH = False          # append only stages (no shard merges until close / flush): set by the parts of a movie
                             # chain split over cluster jobs (cluster._run_part), which stage into one table at once
                             # from several nodes - a merge by one would take the others' staged files from under them


SHARD_CACHE = 0              # shards kept in memory for reads of a few micrographs' rows (the dashboard sets it:
                             # stepping through a Pick job's micrographs read the same 14 MB shard for each one - 1.5 s
                             # apiece from a busy hard disk); 0: none (jobs)
_shards: dict = {}           # (path, inode, mtime, size) -> {column: array}, least recently used first
_shards_lock = threading.Lock()


def _missing(n: int, dtype) -> np.ndarray:
    """The values of a column a table part does not hold (module docstring): NaN for float / complex columns, zeros
    (0 / False) for every other dtype."""
    dt = np.dtype(dtype)
    if dt.kind in "fc":
        return np.full(n, np.nan, dt)
    return np.zeros(n, dt)


def _shard(path: str, cols, keep: bool) -> dict:
    """A shard's columns (np.load); keep: through the SHARD_CACHE (a shard is never rewritten in place: a new one is a
    new file, so its identity is its key)."""
    if not (keep and SHARD_CACHE):
        with np.load(path) as z:
            return {k: z[k] for k in cols if k in z.files}
    st = os.stat(path)
    key = (path, st.st_ino, st.st_mtime_ns, st.st_size)
    with _shards_lock:
        hit = _shards.pop(key, None)
        if hit is not None:
            _shards[key] = hit
    if hit is None:
        with np.load(path) as z:
            hit = {k: z[k] for k in z.files}
        with _shards_lock:
            _shards[key] = hit
            while len(_shards) > SHARD_CACHE:
                _shards.pop(next(iter(_shards)))
    return {k: hit[k] for k in cols if k in hit}


def _tmp(path) -> str:
    """A temporary name of this process and thread (two threads writing one file must not share it)."""
    return f"{path}.tmp{os.getpid()}_{threading.get_ident()}"


def _sync(f):
    """The file's data on the disk before it is renamed into place: after a power cut or a kernel crash a rename can
    survive while the data it names does not (a zero-length or cut index / shard)."""
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError as e:                             # a file system without fsync: the rename alone, as before - but a
        if e.errno not in NO_FSYNC:                  # storage error (EIO, a late ENOSPC) is the data not written:
            raise                                    # raised, nothing published over the old files



def _atomic_json(path, obj):
    tmp = _tmp(path)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f)
            _sync(f)
        pathmap.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _atomic_npz(path, cols, sync: bool = False):
    """Write, then rename into place. The temporary name does not end in .npz (np.savez on a file object does not
    add the suffix), so a writer killed mid-save leaves a file that no reader takes for a table file. sync: on the
    disk first (shards, which an index will name; a staged micrograph is written again if lost - not synced, one
    fsync per micrograph on a network file system costs)."""
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        np.savez(f, **cols)
        if sync:
            _sync(f)
    pathmap.replace(tmp, path)


ORPHAN_AGE_S = 3600.0    # a shard file no index entry names, this old: left by a writer killed before its index swap


_writers_guard = threading.Lock()
_writers: dict = {}          # table path -> [RLock, depth, open lock file]: one writer of a table at a time


def _one_writer(fn):
    """A method that changes the table (its index, shards or staged files) runs alone: a thread lock per table in this
    process and a flock on <table>/.lock across processes (where the file system has one; else the thread lock alone).
    Re-entrant (write() and append() call flush()). Without it a flush that had read the index, a drop removing a shard
    meanwhile (Project.forget from a resume, another process) and the flush's save would leave an index naming a deleted
    shard: every read of the table would fail. Readers take no lock (_consistent)."""
    import functools

    @functools.wraps(fn)
    def run(self, *a, **k):
        key = os.path.abspath(self.path)
        with _writers_guard:
            w = _writers.setdefault(key, [threading.RLock(), 0, None])
        with w[0]:
            if w[1] == 0:
                try:
                    from . import flocks as fcntl
                    os.makedirs(self.path, exist_ok=True)
                    fh = open(os.path.join(self.path, ".lock"), "a")     # noqa: SIM115 - held while writing
                    try:
                        fcntl.flock(fh, fcntl.LOCK_EX)
                    except OSError:
                        fh.close()
                        fh = None
                    w[2] = fh
                except OSError:                  # (a folder not writable: the thread lock alone)
                    w[2] = None
            w[1] += 1
            try:
                return fn(self, *a, **k)
            finally:
                w[1] -= 1
                if w[1] == 0 and w[2] is not None:
                    w[2].close()                 # (closing it gives the flock back)
                    w[2] = None
    return run


_GONE = (FileNotFoundError, PermissionError) if os.name == "nt" else FileNotFoundError    # (Windows: a file being removed)


def _warn(msg: str):
    import sys
    print(f"[table] {msg}", file=sys.stderr, flush=True)


class ShardedTable:
    def __init__(self, path: str, shard_size: int = 250):
        self.path = path
        self.shard_size = shard_size
        self._ix = os.path.join(path, "index.json")
        self._stamp = None
        self.index = dict(columns={}, shards=[], shard_size=shard_size)
        if os.path.exists(self._ix):
            self._reload()
        # a table that does not exist yet is made on its first write (_ensure): looking at a job that has none (a
        # dashboard page, a reader in another user's project) leaves no folder or empty index behind

    def _ensure(self):
        """The table's folder and index on disk (the first write of a new table)."""
        os.makedirs(os.path.join(self.path, "staging"), exist_ok=True)
        if not os.path.exists(self._ix):
            _atomic_json(self._ix, self.index)

    def _stat(self):
        try:
            s = pathmap.stat(self._ix)
        except FileNotFoundError:
            return None
        return s.st_ino, s.st_mtime_ns, s.st_size

    def _reload(self):
        """The index as it is on disk now (another process or object may have flushed since)."""
        st = self._stat()
        if st is not None and st != self._stamp:
            for attempt in range(8):             # replaced on another machine, read through a network mount (sshfs):
                try:                             # its cached size may cut the new file short for up to the mount's
                    with pathmap.opened(self._ix) as f:            # attribute timeout - read it again (a live
                        self.index = json.load(f)                  # re-extraction read a picks index the
                    break                                          # cluster's movie chain had just rewritten)
                except json.JSONDecodeError:
                    if attempt == 7:
                        raise
                    time.sleep(0.5)
                    st = self._stat() or st
            self._stamp = st

    def _save_index(self):
        os.makedirs(os.path.join(self.path, "staging"), exist_ok=True)
        try:
            _atomic_json(self._ix, self.index)
        except BaseException:
            # not published (or not known to be): the handle goes back to the index on disk - kept, the unsaved
            # index stood under the old disk stamp, reads through this handle saw it and its next save (an append
            # adding a column) published it over the committed rows
            self._stamp = None
            self.index = dict(columns={}, shards=[], shard_size=self.shard_size)
            try:
                self._reload()
            except Exception:                    # noqa: BLE001 - the save's error is the one to raise
                pass
            raise
        self._stamp = self._stat()

    def _consistent(self, fn):
        """fn() on a consistent view: again when the index changed meanwhile or a file went (another writer's flush)."""
        for k in range(60):
            self._reload()
            st = self._stamp
            try:
                out = fn()
            except _GONE:                            # (a flush removing its staged files one by one: they are in
                time.sleep(min(0.05, 0.002 * (k + 1)))    # the new shard already - wait for it to finish)
                continue
            if self._stat() == st:
                return out
        self._reload()
        return fn()

    # ------------------------------------------------------------------ writing
    def _check(self, cols: dict):
        n = {len(v) for v in cols.values()}
        if len(n) != 1:
            raise ValueError(f"columns of different lengths: { {k: len(v) for k, v in cols.items()} }")
        change = {}                                  # (every column checked before the index changes: a refusal
        for k, v in cols.items():                    # leaves it as it was)
            dt = np.asarray(v).dtype
            if dt.kind in "OUS":
                raise TypeError(f"column {k}: text is not stored per particle (keep it in the micrograph table)")
            known = self.index["columns"].get(k)
            if known is None:
                change[k] = dt.str
            elif known != dt.str:
                kd = np.dtype(known)                 # floats of another width: parts keep their own, the index the
                if kd.kind == "f" and dt.kind == "f":    # widest (reads concatenate to it) - auto_th float32 in tables
                    if dt.itemsize > kd.itemsize:    # made before it was float64, float64 in every part since
                        change[k] = dt.str
                    continue
                raise TypeError(f"column {k}: {dt.str}, table has {known}")
        self.index["columns"].update(change)
        new = bool(change)
        if new:                                      # readers of a live table see the columns before any shard
            self._save_index()

    @_one_writer
    def append(self, movie_id: int, cols: dict, flush: bool = True):
        """Rows of one micrograph (all columns the same length; an empty micrograph is recorded too). A micrograph
        the table holds already is replaced."""
        cols = {k: np.asarray(v) for k, v in cols.items()}
        self._reload()
        self._check(cols)
        self._ensure()
        _atomic_npz(os.path.join(self.path, "staging", f"{int(movie_id):08d}.npz"), cols)
        if flush and not DEFER_FLUSH and len(self._staged()) >= self.shard_size:
            self.flush()

    @_one_writer
    def write(self, cols: dict, movie: np.ndarray):
        """A whole table at once (results of a job over all particles), replacing what the table held: rows are
        grouped by `movie` (stable order within a micrograph) and split into shards. Returns the row order used
        (indices into the input). A crash at any point leaves the old table or the new one, whole: staged micrographs
        are merged into shards first (flush: shard, index, then the staged files), the new shards are written under
        names no index entry uses, one index save swaps them in, then the old shard files go - saving
        an empty index first, a writer killed mid-write would leave an empty table. A crash
        after the new shards are written and before the swap leaves them as files no index names (never read; the
        next shard names skip them)."""
        cols = {k: np.asarray(v) for k, v in cols.items()}
        movie = np.asarray(movie)
        if len({len(v) for v in cols.values()} | {len(movie)}) > 1:
            raise ValueError(f"columns of different lengths: { {k: len(v) for k, v in cols.items()} }, "
                             f"movie {len(movie)}")
        columns = {}
        for k, v in cols.items():                          # (_check's rules, without its index save: the index
            if v.dtype.kind in "OUS":                      # changes once, at the swap)
                raise TypeError(f"column {k}: text is not stored per particle (keep it in the micrograph table)")
            columns[k] = v.dtype.str
        self._reload()
        self._ensure()
        if self._staged():                                 # (in shards first: after the swap no staged file of the
            self.flush(final=True)                         # old table may stand in for a new shard's micrograph)
            if self._staged():                             # (Windows: one is read all the time, flush left it there)
                raise PermissionError(f"{self.path}: the table was not replaced, because another program keeps one of its "
                                      f"files open. Nothing was changed; try again.")
        old = [s["file"] for s in self.index["shards"]]
        order = np.argsort(movie, kind="stable")
        mv = movie[order]
        ids, starts = np.unique(mv, return_index=True)
        ends = np.append(starts[1:], len(mv))
        shards = []
        for s in range(0, len(ids), self.shard_size):      # (shard files first, the index once - an index save per
            a, b = starts[s], ends[min(s + self.shard_size, len(ids)) - 1]      # shard was quadratic: 0.8 s for
            name = self._next_name()                                          # 7,500 micrographs)
            _atomic_npz(os.path.join(self.path, name), {k: v[order[a:b]] for k, v in cols.items()}, sync=True)
            sl = slice(s, s + self.shard_size)
            shards.append(dict(file=name, rows=int(b - a), movies=[int(m) for m in ids[sl]],
                               start=[int(x) for x in starts[sl] - a], count=[int(x) for x in ends[sl] - starts[sl]]))
        self.index = dict(self.index, columns=columns, shards=shards)
        self._remove(old)                                  # (the new index saved, then the old files removed)
        self._sweep()
        return order

    @_one_writer
    def rewrite(self, fn):
        """Every part's columns replaced by fn(cols, movie id of each row) -> cols (the same rows in the same order; a
        new column may be added), with no moment at which a reader sees fewer rows (write() empties the table first:
        a following Extract reading then would cut no particles): the staged micrographs merged into shards first
        (flush), each shard written again under a new name, then one index save, then the old shard files (a reader of
        the old index reads again: _consistent) - so a reader sees the old table or the new one, never staged
        micrographs at the new values beside shards at the old (they were replaced in place before the swap; a writer
        killed there left the table so). Under DEFER_FLUSH (a cluster part, which must not merge other parts' staged
        micrographs) the staged files are still replaced in place. Rows a shard file holds for no micrograph of its
        index entry get movie id 2**32 - 1. The caller is the table's one writer (a Pick job's threshold lock:
        pickthreshold.lock)."""
        self._reload()
        if self._staged() and not DEFER_FLUSH:
            self.flush(final=True)
        none = np.uint32(0xFFFFFFFF)
        for m, f in self._staged():
            with np.load(f) as z:
                cols = {k: z[k] for k in z.files}
            n = len(next(iter(cols.values()))) if cols else 0
            out = {k: np.asarray(v) for k, v in fn(cols, np.full(n, m, np.uint32)).items()}
            self._check(out)
            _atomic_npz(f, out)
        new, old = [], []
        for s in self.index["shards"]:
            with np.load(os.path.join(self.path, s["file"])) as z:
                cols = {k: z[k] for k in z.files}
            n = len(next(iter(cols.values()))) if cols else 0
            mv = np.full(n, none, np.uint32)
            for m, a, c in zip(s["movies"], s["start"], s["count"]):
                mv[a:a + c] = m
            out = {k: np.asarray(v) for k, v in fn(cols, mv).items()}
            self._check(out)
            name = self._next_name()
            _atomic_npz(os.path.join(self.path, name), out, sync=True)
            new.append(dict(s, file=name))
            old.append(s["file"])
        self.index["shards"] = new
        self._remove(old)

    @_one_writer
    def drop(self, movie_ids=None):
        """Remove micrographs (default all: an empty table with the same columns): their staged files and their
        entries in the shards' index (a shard left without micrographs is deleted)."""
        self._reload()
        want = None if movie_ids is None else {int(m) for m in np.atleast_1d(movie_ids)}
        for m, f in self._staged():
            if want is None or m in want:
                pathmap.remove(f)
        self._remove(self._without(want))

    def _without(self, movies) -> list[str]:
        """Drop these movies (None: all) from the shards' index entries; the files of shards left empty."""
        keep, gone = [], []
        for s in self.index["shards"]:
            i = [k for k, m in enumerate(s["movies"]) if movies is not None and m not in movies]
            if len(i) < len(s["movies"]):
                s = dict(s, movies=[s["movies"][k] for k in i], start=[s["start"][k] for k in i],
                         count=[s["count"][k] for k in i])
                s["rows"] = int(sum(s["count"]))
            (keep if s["movies"] else gone).append(s)
        self.index["shards"] = keep
        return [s["file"] for s in gone]

    def _remove(self, files):
        """The index without them first, then the files (a reader of the old index reads again: _consistent). A file
        that cannot be removed (Windows: a reader holds it open) stays, said so: the new table is in place already, so
        no error is raised from here; no index names it, and _sweep removes it later."""
        self._save_index()
        for f in files:
            try:
                os.remove(os.path.join(self.path, f))
            except FileNotFoundError:
                pass
            except OSError as e:                     # (PermissionError on Windows)
                _warn(f"{os.path.join(self.path, f)} not removed ({type(e).__name__}: {e}); the table no longer uses "
                      f"it - removed by a later write once over {ORPHAN_AGE_S / 3600:g} h old")

    def _sweep(self, age_s: float | None = None):
        """Remove shard files no index entry names that are over age_s (ORPHAN_AGE_S) old: a writer killed between its
        new shards and the index swap (write / rewrite / flush), or a removal refused (_remove). Younger ones may be
        another writer's shards before its swap. Errors are said, never raised."""
        age_s = ORPHAN_AGE_S if age_s is None else age_s
        named = {sh["file"] for sh in self.index["shards"]}
        now = time.time()
        for f in glob.glob(os.path.join(self.path, "shard_*.npz")):
            b = os.path.basename(f)
            if b in named or not b[6:11].isdigit():
                continue
            try:
                if now - os.path.getmtime(f) > age_s:
                    os.remove(f)
            except FileNotFoundError:
                pass
            except OSError as e:
                _warn(f"{f}: an unused shard file not removed ({type(e).__name__}: {e})")

    def _staged(self) -> list[tuple[int, str]]:
        out = []
        for f in sorted(glob.glob(os.path.join(self.path, "staging", "*.npz"))):
            stem = os.path.basename(f)[:-4]
            if stem.isdigit():                       # (not: e.g. a temporary file of an old version)
                out.append((int(stem), f))
        return out

    def _next_name(self) -> str:
        """A shard file name not used before in this table (write / drop leave gaps in the numbers)."""
        used = [int(s["file"][6:11]) for s in self.index["shards"] if s["file"][6:11].isdigit()]
        k = max(used + [int(self.index.get("next", 0)) - 1]) + 1
        while os.path.exists(os.path.join(self.path, f"shard_{k:05d}.npz")):
            k += 1
        self.index["next"] = k + 1
        return f"shard_{k:05d}.npz"

    def _new_shard(self, cols, movie_ids, starts, counts):
        name = self._next_name()
        _atomic_npz(os.path.join(self.path, name), cols, sync=True)
        rows = int(len(next(iter(cols.values())))) if cols else 0
        gone = self._without({int(m) for m in movie_ids})       # micrographs made again: their old rows go
        self.index["shards"].append(dict(file=name, rows=rows, movies=[int(m) for m in movie_ids],
                                         start=[int(s) for s in starts], count=[int(c) for c in counts]))
        self._remove(gone)

    @_one_writer
    def flush(self, final: bool = False):
        """Merge staged micrographs into shards: full shards only, or everything if final."""
        self._reload()
        staged = self._staged()
        while len(staged) >= self.shard_size or (final and staged):
            part, staged = staged[:self.shard_size], staged[self.shard_size:]
            parts = []
            for _, f in part:
                with np.load(f) as z:
                    parts.append({k: z[k] for k in z.files})
            counts = [len(next(iter(p.values()))) if p else 0 for p in parts]
            names = list(self.index["columns"])
            # a column a staged micrograph lacks gets _missing's values there (as _iter reads a staged file): left out
            # of the concatenation, every later micrograph's values of that column were shifted onto the wrong rows
            cols = {k: np.concatenate([p[k] if k in p else _missing(c, self.index["columns"][k])
                                       for p, c in zip(parts, counts)]) if parts
                    else np.zeros(0, self.index["columns"][k]) for k in names}
            self._new_shard(cols, [m for m, _ in part], np.cumsum([0] + counts[:-1]), counts)
            for _, f in part:
                try:
                    pathmap.remove(f)
                except PermissionError as e:         # Windows: someone reads it all the time. The shard has the same rows,
                    if os.name != "nt":              # a reader takes the staged ones, the next merge takes it again
                        raise
                    _warn(f"{f} not removed ({e}): its rows are in the table; removed by a later write")
        if final:
            self._reload()                           # (the index as saved: names another writer's shards too)
            self._sweep()

    def close(self):
        self.flush(final=True)

    # ------------------------------------------------------------------ reading
    def movies_in_shards(self) -> set[int]:
        self._reload()
        return {m for s in self.index["shards"] for m in s["movies"]}

    def _parts(self):
        """(shard entries (shard, i), staged files): a shard's micrograph that is staged again is read from staging."""
        staged = self._staged()
        new = {m for m, _ in staged}
        return [(s, i) for s in self.index["shards"] for i, m in enumerate(s["movies"]) if m not in new], staged

    def movies(self) -> list[int]:
        """Movie ids in the table (shards, then staging), in row order."""
        def get():
            sh, staged = self._parts()
            return [s["movies"][i] for s, i in sh] + [m for m, _ in staged]
        return self._consistent(get)

    def __len__(self):
        def get():
            sh, staged = self._parts()
            n = sum(s["count"][i] for s, i in sh)
            for _, f in staged:
                with np.load(f) as z:
                    n += len(z[z.files[0]]) if z.files else 0
            return n
        return self._consistent(get)

    @property
    def columns(self) -> list[str]:
        self._reload()
        return list(self.index["columns"])

    def read(self, columns=None, movies=None) -> dict:
        """Columns (default all) of all rows, or of the given movie ids (only the shards holding them are read).
        Adds `movie` (the movie id of every row) unless the table has that column already."""
        return self._consistent(lambda: self._read(columns, movies))

    def _read(self, columns, movies) -> dict:
        cols = [k for k in (columns or self.index["columns"])      # (`movie` asked for by name: the one added below,
                if k != "movie" or k in self.index["columns"]]     # unless the table stores one - as take())
        out = {k: [] for k in cols}
        mv = []
        for part, m in self._iter(cols, movies):
            for k in cols:
                out[k].append(part[k])
            mv.append(m)
        res = {k: np.concatenate(v) if v else np.zeros(0, self.index["columns"].get(k, "<f4")) for k, v in out.items()}
        if "movie" not in res:
            res["movie"] = np.concatenate(mv) if mv else np.zeros(0, np.uint32)
        return res

    def _iter(self, cols, movies):
        """(columns, movie id per row) of a shard's wanted micrographs or of one staged micrograph at a time, in row
        order. A shard read whole is not cut per micrograph (10,000 micrographs: 10,000 slices per column)."""
        want = None if movies is None else {int(m) for m in np.atleast_1d(movies)}
        sh, staged = self._parts()
        by: dict = {}                                # shard file -> (entry, its micrographs to read), in index order
        for s, i in sh:
            if want is None or s["movies"][i] in want:
                by.setdefault(s["file"], (s, []))[1].append(i)
        few = want is not None and len(want) <= 8           # (one micrograph's rows: a page)
        for name, (s, idx) in by.items():
            data = _shard(os.path.join(self.path, name), cols, few)
            start, count = np.asarray(s["start"])[idx], np.asarray(s["count"])[idx]
            n = int(count.sum())
            if (start[1:] == start[:-1] + count[:-1]).all():    # consecutive micrographs: one slice
                rows = (lambda v, a=int(start[0]), n=n: v[a:a + n])
            else:
                rows = (lambda v, st=start.tolist(), ct=count.tolist(): np.concatenate([v[a:a + c] for a, c in zip(st, ct)]))
            part = {k: (np.array(rows(data[k])) if few else rows(data[k])) if k in data    # (a copy: never a view
                    else _missing(n, self.index["columns"][k]) for k in cols}                   # of a kept shard)
            yield part, np.repeat(np.asarray([s["movies"][i] for i in idx], np.uint32), count)
        for m, f in staged:
            if want is not None and m not in want:
                continue
            with np.load(f) as z:
                n = len(z[z.files[0]]) if z.files else 0
                part = {k: z[k] if k in z.files else _missing(n, self.index["columns"][k]) for k in cols}
            yield part, np.full(n, m, np.uint32)

    def map_parts(self, fn, columns=None, movies=None) -> list:
        """[fn(columns, movie ids)] over the table a shard at a time, in row order - a whole-table computation whose
        memory is one shard's and its results'. fn may run again from the start (a flush by another writer), so it
        must not keep state outside what it returns."""
        cols = list(columns or self.index["columns"])
        return self._consistent(lambda: [fn(part, m) for part, m in self._iter(cols, movies)])

    def segments(self) -> tuple[np.ndarray, np.ndarray]:
        """(movie ids, rows of each), in row order, from the index alone (a staged micrograph: its file's header)."""
        def get():
            sh, staged = self._parts()
            ids, n = [s["movies"][i] for s, i in sh], [s["count"][i] for s, i in sh]
            for m, f in staged:
                with np.load(f) as z:
                    ids.append(m)
                    n.append(len(z[z.files[0]]) if z.files else 0)
            return np.asarray(ids, np.int64), np.asarray(n, np.int64)
        return self._consistent(get)

    def take(self, columns, idx) -> dict:
        """The rows at positions idx of read()'s order, in idx's order: the same values as read(columns)[k][idx], with
        one shard in memory at a time. No `movie` column unless asked for."""
        idx = np.asarray(idx, np.int64)
        order = np.argsort(idx, kind="stable")
        sorted_idx = idx[order]
        cols = list(columns)

        def go():
            self._reload()
            out = {k: np.empty(len(idx), self.index["columns"].get(k, "<u4") if k != "movie" else np.uint32) for k in cols}
            names = [k for k in cols if k != "movie" or k in self.index["columns"]]
            off = 0
            for part, m in self._iter(names, None):
                n = len(m)
                a, b = np.searchsorted(sorted_idx, [off, off + n])
                if b > a:
                    at, here = order[a:b], sorted_idx[a:b] - off
                    for k in names:
                        out[k][at] = part[k][here]
                    if "movie" in cols and "movie" not in names:
                        out["movie"][at] = m[here]
                off += n
            if len(idx) and (sorted_idx[0] < 0 or sorted_idx[-1] >= off):
                raise IndexError(f"row {idx.max()} of a table of {off}")
            return out
        return self._consistent(go)
