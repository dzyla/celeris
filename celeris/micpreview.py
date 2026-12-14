# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph previews of the dashboard's pages - the picture (/api/project/micraw.png: micview.raw_png's binned
8-bit PNG), the spectrum (/ps.png) and the CTF / motion data (/micdetail), written once to data/NNN/Preview/ of the
MotionCtf job - served without waiting on the project's disk, and made ahead of the user.

- `get`: the project opened once (webapp's Project; raw_png made a Project per picture: catalog, schema, audit and
  map-catalog checks each time), the MotionCtf job of a page's job remembered; the file from the local cache
  (localcache.py) when the project's disk is slow, else from its Preview folder as before. A local copy is served at
  once and compared with the project's file afterwards on a worker (its modification time = the source's: a remade
  preview - its stats file newer, the job run again, micview._REMADE_AFTER - drops the copy, and the next request
  makes it again).
- `prefetch`: a page names the micrographs the user will go to next (the next ones in its order, then the one
  before); WORKERS threads copy (or make, from the MRC) them into the cache, the newest request's first, older lists
  behind it. One file is made by one thread: a page asking for one a worker is making waits for that one.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import threading
import time
from collections import deque
from concurrent.futures import Future

from . import localcache, micview

WORKERS = 3                 # threads making / copying previews ahead (a busy hard disk: more requests in its queue)
AHEAD = 40                  # micrographs one prefetch takes at most
QUEUE = 240                 # files waiting at most (older lists' tails dropped)
CHECK_S = 600.0             # a local copy is compared with the project's file at most this often per process
MC_TTL_S = 60.0             # a page's job -> its MotionCtf job, remembered this long
FAILED_S = 30.0             # a file that failed is not tried ahead again for this long
KINDS = (".png", ".2048.png", ".4096.png", ".ps.png", ".psfull.png", ".json")   # micview's Preview files

_lock = threading.Lock()
_cv = threading.Condition(_lock)
_queue: list = []           # (key, project, mc, stem, kind): files to have ready, first first
_checks: deque = deque()    # (project, mc, stem, kind, local): copies to compare with the project's files
_making: dict = {}          # key -> Future of the file being made
_checked: dict = {}         # key -> when its copy was last compared (time.monotonic)
_failed: dict = {}          # key -> when it last failed ahead
_mcs: dict = {}             # (root, job) -> (when, MotionCtf Job)
_copy: dict = {}            # (root, mc id) -> (when, copied into the local cache?)
_workers: list = []
_busy = [0]                 # workers at work
_fg = [0]                   # pages' requests reading the project's disk now: the workers wait for them (the page's
                            # picture first: three reads ahead in the disk's queue made the one shown wait its turn)
FG_WAIT_S = 2.0             # ... at most this long per file
FILL_MAX = 1500             # micrographs one fill copies at most (~1 GB of pictures)
_fills: dict = {}           # (root, mc id, kind) -> (project, mc, kind, deque of stems): background copies, newest last
_filling = [False]          # one worker fills at a time


def raw_kind(size) -> str:
    """The picture's Preview file for a page's size (micview.RAW_SIZES: the nearest)."""
    s = min(micview.RAW_SIZES, key=lambda x: abs(x - int(size or 1024)))
    return ".png" if s == 1024 else f".{s}.png"


def _mc(project, job):
    """The MotionCtf job whose micrographs a page's job shows (micview._mc_job), remembered MC_TTL_S."""
    k = (project.root, str(getattr(job, "id", job)))
    now = time.monotonic()
    hit = _mcs.get(k)
    if hit is not None and now - hit[0] < MC_TTL_S:
        return hit[1]
    mc = micview._mc_job(project, project.job(job))
    if mc is None:
        raise KeyError(f"{job}: no micrographs")
    if len(_mcs) > 256:
        _mcs.clear()
    _mcs[k] = (now, mc)
    return mc


def _copying(project, mc_id: int) -> bool:
    k = (project.root, mc_id)
    now = time.monotonic()
    hit = _copy.get(k)
    if hit is None or now - hit[0] > 300:
        hit = _copy[k] = (now, localcache.wanted(micview._preview_dir(project, mc_id)))
    return hit[1]


def local_path(project, mc_id: int, stem: str, kind: str = ".png") -> str:
    return os.path.join(localcache.project_dir(project.root), f"{mc_id:03d}", stem + kind)


def _ident(p: str):
    """(inode, mtime_ns, size) of a file, None when it is not there."""
    try:
        st = os.stat(p)
    except OSError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def _snapshot(p: str):
    """(bytes, identity) of a file read whole while it did not change (a preview just made by micview, or replaced
    while it was read: the copy is the file as it is now), else None."""
    for _ in range(3):
        a = _ident(p)
        if a is None:
            return None
        try:
            with open(p, "rb") as f:
                data = f.read()
        except OSError:
            return None
        if _ident(p) == a and len(data) == a[2]:
            return data, a
    return None


def _mtime_ns(p: str):
    try:
        return os.stat(p).st_mtime_ns
    except OSError:
        return None


def _make(project, mc, stem: str, kind: str) -> bytes:
    """The file as micview makes / reads it from the project's Preview folder."""
    if kind == ".json":
        return json.dumps(micview._detail(project, mc, stem)).encode()
    if kind == ".ps.png":
        return micview._spectrum_png(project, mc, stem)
    if kind == ".psfull.png":
        return micview._spectrum_png(project, mc, stem, True)
    if kind == ".png":
        return micview._raw_png(project, mc, stem)
    return micview._raw_png(project, mc, stem, int(kind.split(".")[1]))


def get(project, job, stem: str, kind: str = ".png") -> bytes:
    """One preview file (KINDS) of a micrograph of a page's job: from the local cache when the project's disk is slow
    (compared with the project's file afterwards), else as micview gives it."""
    if kind not in KINDS:
        raise ValueError(f"no preview {kind}")
    return _get(project, _mc(project, job), os.path.basename(stem), kind, fg=True)


def picture(project, job, stem: str, size: int = 1024) -> bytes:
    """micview.raw_png's picture: get(..., raw_kind(size))."""
    return get(project, job, stem, raw_kind(size))


def _get(project, mc, stem: str, kind: str, fg: bool = False) -> bytes:
    key = (project.root, mc.id, stem, kind)
    local = local_path(project, mc.id, stem, kind) if _copying(project, mc.id) else None
    if local:
        data = localcache.read(local)
        if data is not None:
            _due(project, mc, stem, kind, local)
            return data
    return _produce(project, mc, stem, kind, fg, local)


def _due(project, mc, stem: str, kind: str, local: str):
    """The local copy compared with the project's file on a worker, if not in the last CHECK_S (every answer reads
    the copy, a 304 too: see etag)."""
    key = (project.root, mc.id, stem, kind)
    now = time.monotonic()
    if now - _checked.get(key, -1e18) > CHECK_S:
        _checked[key] = now
        with _cv:
            _checks.append((project, mc, stem, kind, local))
            _start()
            _cv.notify()


def produce(project, mc, stem: str, kind: str) -> bytes:
    """The file made (or read) from the project as micview does, and copied into the local cache when its disk is slow:
    the dashboard's preview worker (micview.warm) makes new micrographs' previews through this, so a session's
    pictures are in the cache while they are still in memory."""
    local = local_path(project, mc.id, stem, kind) if _copying(project, mc.id) else None
    return _produce(project, mc, stem, kind, False, local)


def _produce(project, mc, stem: str, kind: str, fg: bool, local) -> bytes:
    key = (project.root, mc.id, stem, kind)
    with _lock:                                     # one maker per file: the others wait for its result
        fut = _making.get(key)
        mine = fut is None
        if mine:
            fut = _making[key] = Future()
    if not mine:
        return fut.result(timeout=600)
    try:
        if fg:
            with _lock:
                _fg[0] += 1
        src = micview._preview(project, mc, stem, kind)
        try:
            for _ in range(3):                      # the source the same before and after the read (a remade one
                before = _ident(src)                # read half old: its bytes never cached with the new one's time)
                data = _make(project, mc, stem, kind)
                after = _ident(src)
                if before is None or before == after:
                    break
        finally:
            if fg:
                with _cv:
                    _fg[0] -= 1
                    _cv.notify_all()
        if local:
            copy = _snapshot(src) if before is None or before != after else (data, after)
            if copy is not None and localcache.write(local, copy[0], mtime_ns=copy[1][1]):
                _checked[key] = time.monotonic()
        fut.set_result(data)
        return data
    except BaseException as e:
        fut.set_exception(e)
        raise
    finally:
        with _lock:
            _making.pop(key, None)


def _stale(project, mc, stem: str, kind: str, local: str) -> bool:
    """The local copy is not the project's file any more: that file is gone or was replaced, or micview would make it
    again (older than the micrograph's stats, or than _REMADE_AFTER)."""
    src = _mtime_ns(micview._preview(project, mc, stem, kind))
    if src is None or src != _mtime_ns(local) or src < micview._REMADE_AFTER.get(kind, 0) * 1e9:
        return True
    st = _mtime_ns(micview._stats_path(project, mc, stem))
    return st is not None and st > src


def prefetch(project, job, stems, kinds=(".png",)) -> dict:
    """Have these micrographs' preview files ready (the first micrograph first), ahead of the pages' requests.
    Returns {queued, ready}: files put in the queue, files already in the local cache."""
    kinds = [k for k in kinds if k in KINDS] or [".png"]
    mc = _mc(project, job)
    copy = _copying(project, mc.id)
    items, ready, seen = [], 0, set()
    for s in list(stems)[:AHEAD]:
        s = os.path.basename(str(s))
        for kind in kinds:
            key = (project.root, mc.id, s, kind)
            if not s or key in seen:
                continue
            seen.add(key)
            if copy and os.path.exists(local_path(project, mc.id, s, kind)):
                ready += 1
                continue
            items.append((key, project, mc, s, kind, contextvars.copy_context()))   # (the request's context: a
            #                                                    view-only server's cache folder, access.cache_path)
    with _cv:
        _queue[:] = (items + [x for x in _queue if x[0] not in seen])[:QUEUE]
        if items:
            _start()
            _cv.notify_all()
    return dict(queued=len(items), ready=ready)


_ending = threading.Event()     # the process is ending (bgthreads at exit): the workers stop after their file


def _stop():
    _ending.set()
    with _cv:
        _cv.notify_all()


def _start():
    """(under _lock) the worker threads, once. Each is stopped and waited for at the interpreter's exit (bgthreads): a
    preview made from a micrograph is torch work, and a worker cut there by the exit aborted the dashboard's process."""
    from . import bgthreads
    while len(_workers) < WORKERS and not _ending.is_set():
        _workers.append(bgthreads.start(_work, name=f"micpreview-{len(_workers)}", stop=_stop))


def _work():
    while not _ending.is_set():
        fill = None
        with _cv:
            while not _queue and not _checks and not (_fills and not _filling[0] and not _fg[0]):
                if _ending.is_set():
                    return
                _cv.wait(60.0 if not _fills else 1.0)
            end = time.monotonic() + FG_WAIT_S
            while _fg[0] and time.monotonic() < end and not _ending.is_set():
                _cv.wait(0.1)
            if _ending.is_set():
                return
            item = _queue.pop(0) if _queue else None
            check = _checks.popleft() if item is None and _checks else None
            if item is None and check is None:
                if _filling[0] or _fg[0] or not _fills:
                    continue
                fill = _next_fill()
                if fill is None:
                    continue
                _filling[0] = True
            _busy[0] += 1
        try:
            if item is not None:
                item[-1].run(_ahead, *item[:-1])        # (in the asking request's context: access.cache_path)
            elif check is not None:
                if _stale(*check):
                    localcache.remove(check[-1])
            else:
                fill[-1].run(_ahead, *fill[:-1])
        except Exception:                           # noqa: BLE001 - a worker never stops
            pass
        finally:
            with _lock:
                _busy[0] -= 1
                if fill is not None:
                    _filling[0] = False


def fill(project, job, stems, kind: str = ".png") -> int:
    """In the background, one file at a time while nothing else waits (no page request, no prefetch): copies of these
    micrographs' previews (the first FILL_MAX, in order) into the local cache, so that the next visit's pictures come
    from it at once. Only for a project whose previews are copied (a slow disk). Returns how many are listed."""
    mc = _mc(project, job)
    if kind not in KINDS or not _copying(project, mc.id):
        return 0
    todo = deque(os.path.basename(str(x)) for x in list(stems)[:FILL_MAX])
    with _cv:
        _fills[(project.root, mc.id, kind)] = (project, mc, kind, todo, contextvars.copy_context())
        _start()
        _cv.notify_all()
    return len(todo)


def _next_fill():
    """(under _lock) the next file of the newest fill list that is not in the cache yet."""
    while _fills:
        k = next(reversed(_fills))
        project, mc, kind, todo, ctx = _fills[k]
        while todo:
            stem = todo.popleft()
            if not os.path.exists(local_path(project, mc.id, stem, kind)):
                return ((project.root, mc.id, stem, kind), project, mc, stem, kind, ctx.copy())
        _fills.pop(k)
    return None


def _ahead(key, project, mc, stem: str, kind: str):
    now = time.monotonic()
    if now - _failed.get(key, -1e18) < FAILED_S:
        return
    if _copying(project, mc.id):
        if os.path.exists(local_path(project, mc.id, stem, kind)):
            return
    elif os.path.exists(micview._preview(project, mc, stem, kind)):
        return                                      # (a fast disk: the page reads the project's file itself)
    try:
        _get(project, mc, stem, kind)
        _failed.pop(key, None)
    except Exception:                               # noqa: BLE001 - missing file, being written: the page says why
        if len(_failed) > 4096:
            _failed.clear()
        _failed[key] = now


def _digest(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=10).hexdigest()


def etag(data: bytes) -> str:
    """The ETag of these bytes: their digest. The route reads the picture for every answer, a 304 too - from the local
    copy on a slow disk (600 kB from a local disk + the digest: ~1 ms), so a revalidation never waits on the project's
    disk there. A tag from the file's stat alone is not enough: inode, mtime and size can stay the
    same for other bytes (localcache keeps the source's mtime; Windows' ctime is the creation time), and a sidecar
    digest vouched by ctime broke when the copy's access time was set (utime changes ctime on Linux)."""
    return f'"d{_digest(data)}"'


def idle(timeout: float = 30.0) -> bool:
    """Tests: wait until the workers have nothing left (True) or timeout."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        with _lock:
            if not _queue and not _checks and not _fills and not _making and not _busy[0]:
                return True
        time.sleep(0.01)
    return False


def reset():
    """Tests: forget what this process remembers (the workers stay)."""
    with _lock:
        _queue.clear()
        _checks.clear()
        _fills.clear()
        for d in (_checked, _failed, _mcs, _copy):
            d.clear()
