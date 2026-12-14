# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A running tomography job's tilt series so far, for its page (tomoview.tilt_set, web/tomoview.js): one file in the
job's folder, replaced atomically (written to a temporary name, then os.replace), so a reader never sees half of it:

    jobs/NNN_tomo.../live/tilt_series_live.npz   every column of the job's tilt table as it stands (rows of series
                                                 not done yet: their input's values, the job's own columns NaN) and
                                                 `__series__`: JSON {version, series, live: {state, done, rev, t}}

state per series: "pending" / "running" / "done"; done: tilts of the series processed so far (TomoMotionCtf, in
acquisition order; a done series: all of them). The jobs write it when they start, when a series starts and ends
and, within a series, at most every EVERY_S (TomoMotionCtf, per tilt image), and remove it once tilt_series.json and
the tilts table are written: the job's outputs are made as before and do not depend on it. A series' dict of a
series not done goes through `unfinished` (the job's own results taken out: images not made yet, an alignment not
made yet). On a cluster node the file is written into the job's folder on the shared disk like every other output.
A write that fails is logged once and never fails the job."""
from __future__ import annotations

import io
import json
import os
import threading
import time

import numpy as np
from . import pathmap

EVERY_S = 5.0                 # within a series: at most one write this often
NAME = os.path.join("live", "tilt_series_live.npz")


def live_path(job) -> str:
    return os.path.join(job.path, NAME)


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def encode(series: list, tilts: dict, live: dict) -> bytes:
    """The file's bytes: tilts' columns (`ts` included) + the series and live state as JSON."""
    head = json.dumps(dict(version=1, series=series, live=live), default=_jsonable).encode()
    arrays = {k: np.asarray(v) for k, v in tilts.items()}
    arrays["__series__"] = np.frombuffer(head, np.uint8)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def decode(data: bytes):
    """(series, tilts, live) from encode()'s bytes."""
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        head = json.loads(bytes(z["__series__"]).decode())
        tilts = {k: z[k] for k in z.files if k != "__series__"}
    return head["series"], tilts, head["live"]


def read(path: str):
    """(series, tilts, live) of a live file (OSError / ValueError when it is missing or cut short)."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        return decode(data)
    except Exception as e:                           # (a zip cut short: BadZipFile, EOFError, KeyError, ...)
        raise ValueError(f"live tilt series not readable yet ({type(e).__name__})") from e


class LiveTilts:
    """The writer of a job's live file. src: the TiltSeriesSet the job fills (its series dicts and columns, read when
    a write is due - copied then, so the job may go on changing them); cols: the job's own columns kept apart from
    src.tilts until the end (TomoMotionCtf), else None; unfinished(ser) -> the dict shown for a series not done
    (default: as it is); submit(fn): runs fn on the job's side thread (TomoMotionCtf: after the tilt images queued
    before it, so a tilt the file names is on disk), else on a thread of the writer's own: the job never waits for a
    write (a busy network mount took ~0.5 s per write). Several series may run at once (a job sharing its series among
    GPUs, multigpu.map_devices): start / tilt / finish and the snapshot are serialised, each running series keeps its
    own files."""

    def __init__(self, job, src, cols=None, unfinished=None, submit=None, log=print, every_s: float | None = None):
        self.path, self.src, self.cols = live_path(job), src, cols
        self.unfinished = unfinished or (lambda ser: ser)
        self.submit, self.log, self.every_s = submit, log, EVERY_S if every_s is None else every_s
        n = len(src.series)
        self.state, self.done = ["pending"] * n, [0] * n
        self.files = {}                               # per running series: its files so far (TomoMotionCtf: out)
        self.rev, self.t_last, self.failed, self.closed = 0, 0.0, False, False
        self.encode_s = self.write_s = 0.0             # the job's thread / the writer's thread
        self._lock = threading.Lock()
        self._state = threading.RLock()                # (state changes and snapshots: several workers at once)
        self._pool = None
        if submit is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(1)
            self.submit = self._pool.submit
        self.write(force=True)

    def start(self, i: int, files: dict | None = None):
        with self._state:
            self.state[i] = "running"
            self.files[i] = files or {}
            self.write(force=True)

    def tilt(self, i: int, n_done: int, force: bool = False):
        """n_done tilts of series i processed: a write when EVERY_S has passed since the last one (or force)."""
        with self._state:
            self.done[i] = int(n_done)
            self.write(force=force)

    def finish(self, i: int):
        with self._state:
            self.state[i], self.done[i] = "done", len(self.src.rows(i))
            self.files.pop(i, None)
            self.write(force=True)

    def snapshot(self) -> bytes:
        t0 = time.perf_counter()
        series = []
        for i, ser in enumerate(self.src.series):
            if self.state[i] == "done":
                series.append(ser)
                continue
            d = dict(self.unfinished(ser))
            fl = self.files.get(i) if self.state[i] == "running" else None
            if fl:
                d["files"] = dict(d.get("files", {}), **{k: list(v) for k, v in fl.items() if any(v)})
            series.append(d)
        tilts = dict(self.src.tilts)
        if self.cols:
            tilts.update(self.cols)
        self.rev += 1
        data = encode(series, tilts, dict(state=list(self.state), done=list(self.done), rev=self.rev, t=time.time()))
        self.encode_s += time.perf_counter() - t0
        return data

    def write(self, force: bool = False):
        now = time.time()
        if self.failed or self.closed or (not force and now - self.t_last < self.every_s):
            return
        self.t_last = now
        try:
            with self._state:
                data = self.snapshot()                # (here: the job's arrays as they are now)
        except RuntimeError as e:                     # (another series' worker changed its dict meanwhile: the next
            if "changed size" not in str(e):          # write has it)
                return self._fail(e)
            self.t_last = 0.0
            return
        except Exception as e:                        # noqa: BLE001 - the page's file never fails the job
            return self._fail(e)
        try:
            self.submit(lambda: self._put(data))
        except RuntimeError:                          # (a thread pool shut down: the job is ending)
            pass

    def _put(self, data: bytes):
        t0 = time.perf_counter()
        tmp = f"{self.path}.tmp{os.getpid()}_{threading.get_ident()}"
        try:
            with self._lock:
                if self.closed:                       # (a write queued before remove(): not again)
                    return
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                with open(tmp, "wb") as f:
                    f.write(data)
                pathmap.replace(tmp, self.path)
        except Exception as e:                        # noqa: BLE001
            try:
                os.remove(tmp)
            except OSError:
                pass
            self._fail(e)
        self.write_s += time.perf_counter() - t0

    def _fail(self, e):
        if not self.failed:
            self.failed = True
            self.log(f"live tilt series for the job page not written ({e!r}); the job goes on")

    def remove(self):
        """The job's tilt series are written: the live file goes (and its folder when empty); writes still queued
        are dropped."""
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        with self._lock:
            self.closed = True
            for p in (self.path, os.path.dirname(self.path)):
                try:
                    os.remove(p) if p == self.path else os.rmdir(p)
                except OSError:
                    pass


# ------------------------------------------------------------------------------------------------ per-series results
SERIES_NAME = os.path.join("live", "series_live.npz")
SERIES_COLUMNS = ("x_a", "y_a", "z_a", "score", "keep", "uid", "rot", "tilt", "psi", "sub_rot", "sub_tilt", "sub_psi")


def series_live_path(job) -> str:
    return os.path.join(job.path, SERIES_NAME)


def series_live_cleared(run):
    """A TomoPick / TomoExtract run function whose LiveSeries file goes when it raises (tomoview reads the file only
    while the job is running - which also covers a stop's SIGKILL, where nothing runs - and this keeps a failed job's
    folder clean)."""
    import functools

    @functools.wraps(run)
    def wrapped(project, job, *a, **k):
        try:
            return run(project, job, *a, **k)
        except BaseException:
            p = series_live_path(job)
            for q in (p, os.path.dirname(p)):
                try:
                    os.remove(q) if q == p else os.rmdir(q)
                except OSError:
                    pass
            raise
    return wrapped


class LiveSeries:
    """A running TomoPick / TomoExtract job's results per tilt series as each one finishes, for its page (tomoview:
    the picks per tomogram so far, the Tomogram view with the finished ones' picks): one file in the job's folder,

        jobs/NNN_tomo.../live/series_live.npz   SERIES_COLUMNS of the finished series' rows (picks / particles), `ser`
                                                (index into names) and `__head__`: JSON {version, kind, names, state
                                                per series (pending / running / done / skipped), rows {name: the
                                                series' summary row}, order (names as they finished), rev, t0, t}

    replaced atomically on a thread of its own (the job never waits for a write), removed once the job's tables are
    written; a write that fails is logged once and never fails the job. Several series may finish at once (one per
    GPU): every call is serialised."""

    def __init__(self, job, names, kind: str = "picks", log=print):
        from concurrent.futures import ThreadPoolExecutor
        self.path, self.kind, self.log = series_live_path(job), kind, log
        self.names = [str(n) for n in names]
        self.state = {n: "pending" for n in self.names}
        self.rows, self.cols, self.order = {}, {}, []
        self.rev, self.t0, self.failed, self.closed = 0, time.time(), False, False
        self._lock = threading.RLock()
        self._wlock = threading.Lock()
        self._pool = ThreadPoolExecutor(1)
        self._write()

    def start(self, name: str):
        with self._lock:
            if self.state.get(name) == "pending":
                self.state[name] = "running"
                self._write()

    def skip(self, names):
        with self._lock:
            for n in names:
                self.state[n] = "skipped"
            self._write()

    def done(self, name: str, cols: dict, row: dict):
        """Series `name` finished: its rows (any of SERIES_COLUMNS it has) and its summary row (JSON-ready)."""
        with self._lock:
            n = len(np.asarray(cols.get("x_a", [])))
            self.cols[name] = {k: np.asarray(cols[k])[:n].copy() for k in SERIES_COLUMNS if k in cols}
            self.rows[name] = dict(row, t=time.time())
            if name not in self.order:
                self.order.append(name)
            self.state[name] = "done"
            self._write()

    def _snapshot(self) -> bytes:
        head = dict(version=1, kind=self.kind, names=self.names, state=[self.state[n] for n in self.names],
                    rows=self.rows, order=self.order, rev=self.rev, t0=self.t0, t=time.time())
        done = [n for n in self.names if n in self.cols]
        keys = [k for k in SERIES_COLUMNS if done and all(k in self.cols[n] for n in done)]
        arrays = {k: np.concatenate([self.cols[n][k] for n in done]) for k in keys}
        idx = {n: i for i, n in enumerate(self.names)}
        arrays["ser"] = np.concatenate([np.full(len(self.cols[n]["x_a"]), idx[n], np.int32) for n in done]) \
            if done else np.zeros(0, np.int32)
        arrays["__head__"] = np.frombuffer(json.dumps(head, default=_jsonable).encode(), np.uint8)
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        return buf.getvalue()

    def _write(self):
        if self.failed or self.closed:
            return
        self.rev += 1
        try:
            data = self._snapshot()
        except Exception as e:                        # noqa: BLE001 - the page's file never fails the job
            return self._fail(e)
        try:
            self._pool.submit(self._put, data)
        except RuntimeError:                          # (shut down: the job is ending)
            pass

    def _put(self, data: bytes):
        tmp = f"{self.path}.tmp{os.getpid()}_{threading.get_ident()}"
        try:
            with self._wlock:
                if self.closed:
                    return
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                with open(tmp, "wb") as f:
                    f.write(data)
                pathmap.replace(tmp, self.path)
        except Exception as e:                        # noqa: BLE001
            try:
                os.remove(tmp)
            except OSError:
                pass
            self._fail(e)

    def _fail(self, e):
        if not self.failed:
            self.failed = True
            self.log(f"live results for the job page not written ({e!r}); the job goes on")

    def flush(self):
        """Wait for the writes queued so far (tests; the job never needs it)."""
        self._pool.submit(lambda: None).result()

    def remove(self):
        """The job's tables are written: the live file goes (and its folder when empty)."""
        self._pool.shutdown(wait=True, cancel_futures=True)
        with self._wlock:
            self.closed = True
            for p in (self.path, os.path.dirname(self.path)):
                try:
                    os.remove(p) if p == self.path else os.rmdir(p)
                except OSError:
                    pass


def read_series(path: str):
    """(head, columns) of a LiveSeries file (OSError / ValueError when missing or cut short)."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            head = json.loads(bytes(z["__head__"]).decode())
            cols = {k: z[k] for k in z.files if k != "__head__"}
    except Exception as e:                           # (cut short: BadZipFile, EOFError, KeyError, ...)
        raise ValueError(f"live results not readable yet ({type(e).__name__})") from e
    return head, cols
