# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Download from EMPIAR (empiar.py), a finished file: the server's validator, the decode check, the file system's
clock, settling before a file is trusted, files already complete."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "empiar")          # (this file's code runs in empiar's namespace: modparts.include)

import contextlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import tutorial as _tut
from .empiar_entry import SETTLED, SETTLE_S, SETTLE_WAIT_MAX, UNKNOWN_CLOCK_S, _urlopen
from .empiar_listing import Item
from .empiar_files import _hash, _validator, published


def _head(url: str):
    """(size, etag, validator) of a file over https - validator as a GET's (_validator: strong ETag, else
    Last-Modified) - (None, "", "") when the host does not say."""
    try:
        with _urlopen(url, method="HEAD", timeout=30) as r:
            n = r.headers.get("Content-Length")
            return (int(n) if n and n.isdigit() else None), (r.headers.get("ETag") or ""), _validator(r.headers)
    except Exception:                                   # noqa: BLE001 - the GET says it then
        return None, "", ""


# Without a published checksum the size alone passed two EMPIAR-10988 tilt movies whose LZW data were damaged in the
# middle (a wget download; fetched again they decoded): image files are read through before they count.
DECODE_EXTS = (".tif", ".tiff", ".eer", ".mrc", ".mrcs", ".st", ".ali", ".map", ".rec")
DECODED = "decoded"                      # .verified.json's third field for a file read through without a checksum


def _ver_tag(chk: dict) -> str:
    """.verified.json's third field for a check: the md5 digest as it is (older files hold it so), another algorithm's
    as "algo:hex", DECODED for a file read through, "" for size alone."""
    if chk.get("algo"):
        return chk.get("got", "") if chk["algo"] == "md5" else f"{chk['algo']}:{chk.get('got', '')}"
    return DECODED if chk.get("by") == "decode" else ""


def _ver_matches(v, c) -> bool:
    """Whether a remembered check (v: size, mtime, field) holds the published checksum c (algo, hex) itself."""
    return len(v) > 2 and v[2] == (c[1] if c[0] == "md5" else f"{c[0]}:{c[1]}")


def decode_check(path: str, name: str = "") -> str | None:
    """None when an image file reads as its format, else what is wrong: TIFF - every page decoded (LZW / zlib damage
    anywhere); EER - the TIFF structure and its pages' list (the frames' own codec is not run); MRC - an MRC header,
    the file at least as long as header, extended header and data, and the last section readable (_mrc_check). name: the file's
    name when path is a partial download (.part)."""
    import logging
    low = (name or path).lower()

    class _Warned(logging.Handler):                          # tifffile logs a broken page chain and reads on: damage
        def __init__(self):
            super().__init__(logging.WARNING)
            self.msgs, self.tid = [], threading.get_ident()

        def emit(self, record):                              # (this check's own: checks of other files run on other
            if record.thread == self.tid:                    # threads, their warnings are theirs)
                self.msgs.append(record.getMessage())
    tlog = logging.getLogger("tifffile")
    warned = _Warned()
    tlog.addHandler(warned)
    try:
        if low.endswith((".tif", ".tiff")):
            import tifffile
            with tifffile.TiffFile(path) as tf:
                if not len(tf.pages):
                    return "no TIFF pages"
                for page in tf.pages:
                    page.asarray()
            if warned.msgs:
                return f"TIFF structure: {warned.msgs[0][:160]}"
        elif low.endswith(".eer"):
            import tifffile
            with tifffile.TiffFile(path) as tf:
                if not len(tf.pages):
                    return "no EER frames"
                _ = tf.pages[-1].shape
        else:
            return _mrc_check(path)
    except Exception as e:                                   # any failure to read is a damaged file
        return f"{type(e).__name__}: {str(e)[:160]}"
    finally:
        tlog.removeHandler(warned)
    if warned.msgs and low.endswith(".eer"):
        return f"EER structure: {warned.msgs[0][:160]}"
    return None


def _mrc_check(path: str) -> str | None:
    """decode_check of an MRC-like file (.mrc / .mrcs / .st / .ali / .map / .rec): damaged only when the header is not
    an MRC header (sizes <= 0, a negative extended header, no MRC data mode) or the file is SHORTER than header +
    extended header + data (cut short), or its last section cannot be read. Valid files that a strict reader refuses
    pass: no 'MAP ' id (older IMOD), bytes after the data (padding), mode 101 (IMOD's 4-bit, two pixels a byte, rows
    padded to a byte)."""
    import warnings

    import mrcfile
    import numpy as np
    from mrcfile.utils import data_dtype_from_header
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mrcfile.open(path, permissive=True, header_only=True) as m:
            h = m.header
            if h is None:
                return "no MRC header"
            nx, ny, nz, mode, nsym = (int(h.nx), int(h.ny), int(h.nz), int(h.mode), int(h.nsymbt))
            if min(nx, ny, nz) <= 0 or nsym < 0:
                return f"not an MRC header: {nx} x {ny} x {nz}, extended header {nsym} bytes"
            if mode == 101:
                dt, sec = None, (nx + 1) // 2 * ny
            else:
                try:
                    dt = data_dtype_from_header(h)
                except ValueError:
                    return f"not an MRC header: mode {mode}"
                sec = nx * ny * dt.itemsize
    want = 1024 + nsym + sec * nz
    got = os.path.getsize(path)
    if got < want:
        return f"{got:,} bytes, the MRC header describes {want:,} (cut short)"
    with open(path, "rb") as f:                              # the last section read through
        f.seek(1024 + nsym + (nz - 1) * sec)
        b = f.read(sec)
    if len(b) < sec:
        return f"the last section reads {len(b):,} of {sec:,} bytes"
    if dt is not None:
        _ = float(np.frombuffer(b, dt).astype("float64").sum())
    return None


def _check(rel: str, path: str, sums: dict, stop) -> dict:
    """The published checksum of rel against the file (when the entry has one); else an image file read through
    (decode_check: {"by": "decode", "ok": ...}), else {"by": "size"}."""
    c = published(sums, rel)
    if not c:
        if rel.lower().endswith(DECODE_EXTS):
            why = decode_check(path, rel)
            return dict(by="decode", ok=why is None, **({"why": why} if why else {}))
        return dict(by="size")
    algo, want = c
    got = _hash(path, algo, stop)
    return dict(by=algo, algo=algo, expected=want, got=got, ok=got == want)


def _record(manifest: dict, rel, full, size, chk, method, url):
    with manifest["_lock"]:
        manifest["files"][rel] = dict(path=rel, local=full, size=size, check=chk.get("by", "size"),
                                      **({chk["algo"]: chk["got"]} if chk.get("algo") else {}), method=method, url=url)


def _fs_offset_ns(dest: str) -> int | None:
    """How far the clock that stamps files in dest runs ahead of this one (ns; a file server's own clock): a file
    made there, its mtime against the time after it was made. None when no file can be made, or this clock stepped
    meanwhile (the time paired with the mtime would be off by the step). A coarse stamp (FAT: 2 s)
    or a slow answer reads the server's clock earlier: files look younger and wait longer, never less."""
    import uuid
    p = os.path.join(dest, f".celeris_clock_{os.getpid()}_{uuid.uuid4().hex[:8]}")
    try:
        t0, w0 = time.time_ns(), time.monotonic_ns()
        with open(p, "wb"):
            pass
        m = os.stat(p).st_mtime_ns
        t = time.time_ns()                               # (after: a slow file server reads as a clock behind, so
        w = time.monotonic_ns()                          # files wait longer, never as one ahead)
    except OSError:
        return None
    finally:
        with contextlib.suppress(OSError):
            os.remove(p)
    if abs((t - t0) - (w - w0)) > 50_000_000:            # (this clock stepped during the probe: not measured)
        return None
    return m - t


_clock_lock = threading.Lock()


def _clock_ns(ver, path: str | None = None) -> int:
    """How far the clock that stamps path's folder runs ahead of this one: measured once per folder (_fs_offset_ns,
    kept on ver: a sub-folder may be another file server's), else the destination's (ver.clock_ns, download)."""
    base = int(getattr(ver, "clock_ns", 0) or 0)
    if ver is None or path is None:
        return base
    d = os.path.dirname(os.path.realpath(path))         # (a link: the clock of the folder its file is in)
    with _clock_lock:
        cache = ver.__dict__.setdefault("clocks", {})
        if d in cache:
            return cache[d]
    off = _fs_offset_ns(d) if os.path.isdir(d) else None
    if off is None:                                      # (not measurable - a read-only folder: its clock taken as
        off = min(base, 0) - int(UNKNOWN_CLOCK_S * 1e9)  # behind, so its files must be older to be remembered)
    with _clock_lock:
        return cache.setdefault(d, int(off))


def _now_ns(ver, path: str | None = None) -> int:
    """Now on the clock that stamps path's folder (_clock_ns)."""
    return time.time_ns() + _clock_ns(ver, path)


def _begin(path: str, ver=None):
    """(stat, time) of a file as its check begins, the time on its folder's clock (_remember: remembered only when the
    mtime was SETTLE_S old then)."""
    return os.stat(path), _now_ns(ver, path)


def _settle_due(path: str, ver=None) -> float:
    """When (time.time()) a file's mtime is SETTLE_S old on its folder's clock; now when that is more than
    SETTLE_WAIT_MAX away (an mtime well ahead of this clock: checked at once, not remembered) or the file cannot be read
    (its check says why). (Capped at SETTLE_S from now, a file stamped a few ms ahead of this clock - coarse
    timestamps, the folder probe read up to a step behind - began its check short of SETTLE_S past its mtime and was
    not remembered.)"""
    try:
        m = (os.stat(path).st_mtime_ns - _clock_ns(ver, path)) / 1e9
    except OSError:
        return time.time()
    now = time.time()                                                     # (after the stat and the clock probe)
    due = m + SETTLE_S + 0.01                                             # (0.01: float seconds round)
    return due if due - now <= SETTLE_WAIT_MAX else now


def _settle_wait(path: str, stop, ver=None, most: float | None = None) -> float:
    """Wait (at most `most` s) until a file this job wrote is settled (_settle_due) before its check; returns early
    when stopped. The time waited. Not settled after it: checked all the same, not remembered (_remember)."""
    w = min(_settle_due(path, ver) - time.time(), SETTLE_WAIT_MAX)
    if most is not None:
        w = min(w, most)
    if w > 0:
        t0 = time.monotonic()
        stop.wait(w)
        return time.monotonic() - t0
    return 0.0


class _Settle:
    """The checks of files this job wrote, each begun once its file is settled (_settle_due; its mtime never set), on
    up to n threads, while the downloads go on: a file finished waits about SETTLE_S, no connection waits for it.
    Stopped: the checks not begun are dropped, also those queued in the pool (each file's .part and record are
    complete: a resume checks it). A thread that cannot be started runs the check on the thread that has it (a check
    is never lost, and runs once)."""

    def __init__(self, run, n: int, stop, ver=None):
        import heapq
        self._heap, self._push, self._pop = [], heapq.heappush, heapq.heappop
        self.run, self.stop, self.ver = run, stop, ver
        self.cv, self.closed, self.seq, self.begun = threading.Condition(), False, 0, {}
        self.pool = ThreadPoolExecutor(max_workers=max(1, n), thread_name_prefix="empiar-check")
        self.futs = []
        self.thread = threading.Thread(target=self._loop, daemon=True, name="empiar-settle")
        try:
            self.thread.start()
        except RuntimeError:                             # (no thread: put runs each check where it is called)
            self.thread = None

    def put(self, f, path: str) -> None:
        if self.stop.is_set():
            return
        if self.thread is None:
            _settle_wait(path, self.stop, self.ver)
            self._once(f)
            return
        wait = min(max(0.0, _settle_due(path, self.ver) - time.time()), SETTLE_WAIT_MAX)   # (a wall-clock step
        due = time.monotonic() + wait                    # meanwhile holds nothing: monotonic, at most SETTLE_WAIT_MAX)
        with self.cv:
            self.seq += 1
            self._push(self._heap, (due, self.seq, f))
            self.cv.notify()

    def _once(self, f) -> None:
        """f's check, once (a submit whose thread could not start may still have queued it) and not after a stop."""
        with self.cv:                                    # (f kept with its id: a freed object's id is reused)
            if id(f) in self.begun or self.stop.is_set():
                return
            self.begun[id(f)] = f
        self.run(f)

    def _submit(self, f) -> None:
        try:
            self.futs.append(self.pool.submit(self._once, f))
        except RuntimeError:                             # (no thread for the pool: here)
            self._once(f)

    def _loop(self):
        with self.cv:
            while True:
                if self.stop.is_set():
                    self._heap.clear()
                now = time.monotonic()
                while self._heap and self._heap[0][0] <= now:
                    f = self._pop(self._heap)[2]
                    self.cv.release()                    # (a check run here must not hold put back)
                    try:
                        self._submit(f)
                    finally:
                        self.cv.acquire()
                if self.closed and not self._heap:
                    return
                self.cv.wait(timeout=min(0.2, max(0.01, self._heap[0][0] - now)) if self._heap else 0.2)
                # (at most 0.2 s: a stop is seen at once - it has no hook to wake this condition)

    def close(self) -> None:
        """Every file put checked (or dropped when stopped); then the threads end."""
        with self.cv:
            self.closed = True
            self.cv.notify()
        if self.thread is not None:
            self.thread.join()
        while self._heap and not self.stop.is_set():     # (left by a scheduler that ended early: here)
            due, _, f = self._pop(self._heap)
            if due > time.monotonic():
                self.stop.wait(due - time.monotonic())
            self._once(f)
        self.pool.shutdown(wait=True)
        for fu in self.futs:
            fu.result()


def _remember(ver, rel: str, full: str, tag: str, begin) -> None:
    """A passed check into .verified.json (ver), only when the file still has the size and mtime it had when its check
    began and that mtime was at least SETTLE_S old then (begin: _begin's) - a younger one may be shared by a write in the
    same timestamp step, before or during the check. Else nothing is kept: the next pass checks the file again."""
    st0, t0 = begin
    try:
        st = os.stat(full)
    except OSError:
        return
    if (st.st_size, st.st_mtime_ns) != (st0.st_size, st0.st_mtime_ns) or st0.st_mtime_ns > t0 - int(SETTLE_S * 1e9):
        return
    ver.add(rel, full, tag, st=st, mark=SETTLED)


def _forget(ver, rel: str) -> None:
    """A failed check: whatever .verified.json held for rel goes (a later mtime may not land on it again)."""
    if rel in ver.d:
        with ver.lock:
            ver.d.pop(rel, None)
            with contextlib.suppress(OSError):     # (not written: a refetch's _remember writes the record anew)
                _tut._atomic(ver.path, json.dumps(ver.d, indent=0))


def _settled_then(ver, v) -> bool:
    """Whether a record without the SETTLED field (an older version's) was of a settled file: its mtime SETTLE_S or
    more before the record file was last written (as this run found it: no earlier than any entry it holds). An older
    record keeps no time of its own; without this every one was checked again after an upgrade - a resume read
    hundreds of GB through. An entry remembered within SETTLE_S of its file's last write before that is checked again."""
    w = getattr(ver, "written_ns", None)
    return w is not None and len(v) > 1 and int(v[1]) <= int(w) - int(SETTLE_S * 1e9)


def _already(rel, full, it: Item, ver, sums, stop, manifest, prog, method, url, log_bad=None) -> bool:
    """A file in place: checked before (.verified.json, by size and mtime) or now (size, published checksum)."""
    c = published(sums, rel)
    try:
        st = os.stat(full)
    except OSError:
        return False
    v = ver.d.get(rel)
    fresh = bool(v) and v[0] == st.st_size and v[1] == st.st_mtime_ns and (
        (len(v) > 3 and v[3] == SETTLED) or _settled_then(ver, v))
    if not c and rel.lower().endswith(DECODE_EXTS):            # checked by size alone before decode_check: again
        fresh = fresh and len(v) > 2 and v[2] == DECODED
    if fresh and (not c or _ver_matches(v, c)) and (it.size is None or it.approx or st.st_size == it.size):
        chk = dict(by=c[0], algo=c[0], got=c[1]) if c else dict(by="decode" if rel.lower().endswith(DECODE_EXTS) else "size")
    else:
        if (it.approx or it.size is None) and method == "https":
            n = _head(url)[0]
            if n is not None:
                it.size, it.approx = n, False
        if it.size is not None and (st.st_size != it.size if not it.approx else abs(st.st_size - it.size) > 0.02 * it.size):
            return False
        begin = st, _now_ns(ver, full)
        chk = _check(rel, full, sums, stop)
        if chk.get("ok") is False:
            _forget(ver, rel)
            if log_bad is not None:
                log_bad(f"[empiar] {rel}: {chk.get('why') or 'checksum differs'} - fetched again")
            return False
        _remember(ver, rel, full, _ver_tag(chk), begin)     # (not when written less than SETTLE_S before: checked again)
    prog.resize(it.size, st.st_size)
    prog.have(st.st_size)
    prog.end_file(rel, True)
    _record(manifest, rel, full, st.st_size, chk, method, url)
    return True
