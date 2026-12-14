# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's local cache: copies of small files it makes or reads from a project again and again (micrograph
pictures, micpreview.py; a picking job's candidates for the review page, reviewpicks.cands) kept on a fast local disk
when the project lies on a slow one - a hard disk that running jobs of the project keep busy, a network file system.

Measured: a 7,718-micrograph ReviewPicks on a 19 TB hard disk (85 % full) while Extract and two Class2D jobs
of the same project read from it: ~10 MB/s for the dashboard, its page cache not kept (files read a minute before came
from the disk again); a micrograph picture (600 kB PNG) 0.1 - 0.8 s, the review's candidates (451 MB table, 12.8 M
rows) 50 - 80 s at every first open. Here both come from the local disk.

Folder: CELERIS_PREVIEW_CACHE (set but empty: off), else <CELERIS_CACHE_DIR, else $XDG_CACHE_HOME or ~/.cache,
celeris>/dashboard; one subfolder per project (its folder's name and a hash of its path). Quota
CELERIS_PREVIEW_CACHE_GB (default 10): the least recently used files go first; nothing is written while the cache's
disk has less than MIN_FREE_GB free. CELERIS_PREVIEW_COPY: auto (default: used for a project folder on a slow disk
that is not the cache's own) / on / off. Files are written by temp + replace; a reader that finds none makes or reads
the original as before: the cache never changes what a page shows, only where it comes from.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import threading
import time

from . import pathmap
from . import fsinfo

ENV_DIR, ENV_GB, ENV_MODE = "CELERIS_PREVIEW_CACHE", "CELERIS_PREVIEW_CACHE_GB", "CELERIS_PREVIEW_COPY"
DEFAULT_GB = 10.0
MIN_FREE_GB = 5.0
EVICT_EVERY = 0.05          # a look at the cache's size after writing this share of the quota (and once per process)

_lock = threading.Lock()
_slow: dict = {}            # st_dev -> slow or not
_touched: set = set()       # files whose access time this process set (LRU order: once per process and file)
_written = [0, True]        # bytes written since the last look at the cache's size, first look still due


def root() -> str:
    """The cache folder ("" = off)."""
    d = os.environ.get(ENV_DIR)
    if d is not None:
        return os.path.abspath(os.path.expanduser(d.strip())) if d.strip() else ""
    base = os.environ.get("CELERIS_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "celeris")
    return os.path.join(base, "dashboard")


def quota() -> float:
    try:
        return max(0.0, float(os.environ.get(ENV_GB) or DEFAULT_GB)) * 1e9
    except ValueError:
        return DEFAULT_GB * 1e9


def _existing(path: str) -> str:
    p = os.path.abspath(path)
    while not os.path.exists(p):
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    return p


def _rotational(dev: int) -> bool:
    """A block device that spins (Linux /sys; a partition's own entry has no queue/: its disk's). Elsewhere (Windows:
    no os.major / os.minor; macOS: no /sys) not known: False - a network file system is still told by fsinfo."""
    if not sys.platform.startswith("linux") or not hasattr(os, "major") or not hasattr(os, "minor"):
        return False
    try:
        base = f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}"
    except (OSError, ValueError, OverflowError):
        return False
    for q in (os.path.join(base, "queue", "rotational"), os.path.join(base, "..", "queue", "rotational")):
        try:
            with open(q, encoding="ascii") as f:
                return f.read().strip() == "1"
        except OSError:
            continue
    return False


def slow(path: str) -> bool:
    """path lies on a network file system or a spinning disk (remembered per device)."""
    p = _existing(path)
    try:
        dev = os.stat(p).st_dev
    except OSError:
        return False
    hit = _slow.get(dev)
    if hit is None:
        hit = _slow[dev] = fsinfo.on_network(p) or _rotational(dev)
    return hit


def wanted(path: str) -> bool:
    """Should files of a project at `path` be copied into the local cache?"""
    r = root()
    mode = (os.environ.get(ENV_MODE) or "auto").strip().lower()
    if not r or mode == "off":
        return False
    if mode == "on":
        return True
    try:
        same = os.stat(_existing(r)).st_dev == os.stat(_existing(path)).st_dev
    except OSError:
        return False
    return not same and slow(path) and not slow(r)


def project_dir(project_root: str) -> str:
    """The cache's folder of one project: its folder's name + a hash of its real path."""
    real = os.path.realpath(project_root)
    return os.path.join(root(), f"{os.path.basename(real) or 'project'}-{hashlib.sha1(real.encode()).hexdigest()[:10]}")


def read(path: str) -> bytes | None:
    """A cached file's bytes (None: not there). Marks it used (touch)."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    touch(path)
    return data


def touch(path: str):
    """Marks a cached file used: its access time (eviction order), once per process and file; its modification time
    kept (micpreview compares it with its source's)."""
    if path in _touched:
        return
    _touched.add(path)
    try:
        st = os.stat(path)
        os.utime(path, ns=(time.time_ns(), st.st_mtime_ns))
    except OSError:
        pass


def _free(d: str) -> float:
    """Free bytes on d's disk (shutil.disk_usage: os.statvfs is not on Windows); unknown: no limit."""
    try:
        return float(shutil.disk_usage(d).free)
    except (OSError, AttributeError, ValueError):
        return float("inf")


def write(path: str, data: bytes, mtime_ns: int | None = None) -> bool:
    """Puts data at path (temp + replace; mtime_ns: the file's modification time, e.g. its source's, to compare
    later). False when the cache's disk is short of space or the write failed (the caller goes on without it)."""
    try:
        d = os.path.dirname(path)
        os.makedirs(d, exist_ok=True)
        if _free(d) < MIN_FREE_GB * 1e9:
            return False
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        if mtime_ns is not None:
            os.utime(tmp, ns=(time.time_ns(), mtime_ns))
        pathmap.replace(tmp, path)
        _touched.add(path)
    except OSError:
        try:
            os.remove(tmp)
        except (OSError, UnboundLocalError):
            pass
        return False
    with _lock:
        _written[0] += len(data)
        due = _written[1] or _written[0] > EVICT_EVERY * quota()
        if due:
            _written[0], _written[1] = 0, False
    if due:
        request_evict()
    return True


_ev = {"running": False, "again": False}


def request_evict():
    """An eviction pass on a thread; asked while one runs, that one scans again when it ends (files written after its
    scan would otherwise escape both: two writers at once left 1.6x the quota)."""
    with _lock:
        if _ev["running"]:
            _ev["again"] = True
            return
        _ev["running"], _ev["again"] = True, False
    threading.Thread(target=_evict_loop, daemon=True, name="localcache-evict").start()


def _evict_loop():
    try:
        while True:
            evict(wait=True)
            with _lock:
                if not _ev["again"]:
                    _ev["running"] = False
                    return
                _ev["again"] = False
    except BaseException:
        with _lock:
            _ev["running"] = False
        raise


def remove(path: str):
    try:
        os.remove(path)
    except OSError:
        pass
    _touched.discard(path)


_evicting = threading.Lock()


def evict(limit: float | None = None, wait: bool = False) -> int:
    """Least recently used files removed until the cache holds at most 90 % of its quota; returns how many (0 when
    another pass runs, unless wait)."""
    r = root()
    if not r or not os.path.isdir(r) or not _evicting.acquire(blocking=wait):
        return 0
    try:
        limit = quota() if limit is None else limit
        files, total = [], 0
        for dp, _, names in os.walk(r):
            for n in names:
                p = os.path.join(dp, n)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if n.endswith(".tmp") and time.time() - st.st_mtime < 3600:
                    continue                          # (another process writing it)
                files.append((max(st.st_atime, st.st_mtime if n.endswith(".tmp") else 0), st.st_size, p))
                total += st.st_size
        if total <= limit:
            return 0
        files.sort()
        n = 0
        for _, size, p in files:
            if total <= 0.9 * limit:
                break
            remove(p)
            total -= size
            n += 1
        return n
    finally:
        _evicting.release()
