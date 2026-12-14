# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A job's run log read by line for the dashboard's log view (web/logview.js, logview_api.py): an index of where each
line starts, kept per file and extended as the file grows (a running job appends; a 100k-line log is indexed once,
then only its new bytes), the lines that matter marked (errors, tracebacks, warnings, run starts), any range of lines,
a case-insensitive search and the first line at or after a time (the run strip's stage names link there).

Run log lines (project.run_log) start "YYYY-MM-DD HH:MM:SS " (logs of older versions carry a time zone such as " -0700" after it);
a traceback's lines and other multi-line messages have no stamp. Marks:
  error      "FAILED after", "<Name>Error: ..." / "<Name>Exception: ..." at the start of a message, "error:" / "[error]"
  traceback  "Traceback (most recent call last):" (its last line is usually also an error)
  warning    "warning:" anywhere (python warnings too: "x.py:3: UserWarning: ..."), "[warn]", a "...Warning" name
  run        "started: ..." (each start of the job: a resumed or restarted job's log holds several runs)
"""
from __future__ import annotations

import bisect
import math
import os
import re
import threading
import time
from array import array

STAMP = re.compile(rb"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?: [+-]\d{4})? ?")
_ERROR = re.compile(rb"FAILED after|^\s*(?:[A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit)|Killed|Segmentation fault)\b[:!]?"
                    rb"|\berror:|\[error\]|CUDA out of memory|OutOfMemoryError", re.I)
_EXC_CASE = re.compile(rb"^\s*[A-Za-z_][\w.]*(?:Error|Exception)\b")       # an exception's name (case matters there)
_WARN = re.compile(rb"warning:|\[warn\]|^\s*[A-Za-z_][\w.]*Warning\b|\bwarn:", re.I)
_TRACE = re.compile(rb"^\s*Traceback \(most recent call last\)")
_RUN = re.compile(rb"^started\b")
MAX_MARKS = 20_000          # marks kept per log (a log with more warnings shows the first ones and says how many)
MAX_HITS = 20_000           # search hits returned
MAX_LINE = 4_000            # characters of a line sent (a pasted array can make a line of megabytes)


def classify(line: bytes) -> str | None:
    """A line's mark: 'error', 'traceback', 'warning', 'run' or None (the line without its time stamp)."""
    m = STAMP.match(line)
    body = line[m.end():] if m else line
    if _TRACE.match(body):
        return "traceback"
    if _RUN.match(body) and m:
        return "run"
    if _ERROR.search(body):
        low = body.lower()
        # "error" inside a word or a number (an "error of 0.3 A", "errors: 0") is no error; an exception name is
        if b"failed after" in low or _EXC_CASE.match(body) or b"error:" in low or b"[error]" in low \
                or b"out of memory" in low or b"outofmemoryerror" in low or low.lstrip().startswith((b"killed", b"segmentation")):
            return "error"
    if _WARN.search(body):
        return "warning"
    return None


def stamp_time(line: bytes) -> float | None:
    """A line's time stamp as epoch seconds (local time, as log_stamp writes it), or None."""
    m = STAMP.match(line)
    if not m:
        return None
    try:
        return time.mktime(time.strptime(m.group(1).decode(), "%Y-%m-%d %H:%M:%S"))
    except (ValueError, OverflowError):
        return None


class LogIndex:
    """One log file's line index: starts[i] = byte offset of line i (a last line without its newline counts too),
    marks = [(line, kind)]. `update()` reads only what the file gained since; a file that shrank or was replaced (a
    restarted job's folder moved to Trash and made again) is indexed afresh."""

    def __init__(self, path: str):
        self.path = path
        self.check = None           # check(fd): the dashboard's test of what was opened (filesend.check_open)
        self.lock = threading.Lock()
        self._reset()

    def _open(self):
        fh = open(self.path, "rb")
        if self.check is not None:
            try:
                self.check(fh.fileno())
            except BaseException:
                fh.close()
                raise
        return fh

    def _reset(self):
        self.starts = array("q")
        self.done = 0               # bytes indexed: up to and including the last newline seen
        self.size = 0               # the file's size at the last update (a partial last line lies in done..size)
        self.ino = None
        self.marks: list[tuple[int, str]] = []
        self.counts = {"error": 0, "traceback": 0, "warning": 0, "run": 0}

    def update(self):
        with self.lock:
            try:
                st = os.stat(self.path)
            except OSError:
                self._reset()
                return self
            if st.st_ino != self.ino or st.st_size < self.done:
                self._reset()
                self.ino = st.st_ino
            if st.st_size == self.size:
                return self
            with self._open() as fh:
                fh.seek(self.done)
                new = fh.read(st.st_size - self.done)
            pos, n0 = 0, len(self.starts)
            if n0 and self.size > self.done:     # the old partial last line: indexed again, now with what follows
                self.starts.pop()
                n0 -= 1
            while True:
                nl = new.find(b"\n", pos)
                if nl < 0:
                    break
                self._add(self.done + pos, new[pos:nl])
                pos = nl + 1
            self.done += pos
            if pos < len(new):                   # a line still being written: shown, not classified yet
                self.starts.append(self.done)
            self.size = st.st_size
            return self

    def _add(self, off: int, line: bytes):
        i = len(self.starts)
        self.starts.append(off)
        k = classify(line)
        if k:
            self.counts[k] += 1
            if len(self.marks) < MAX_MARKS:
                self.marks.append((i, k))

    @property
    def n(self) -> int:
        return len(self.starts)

    def _end(self, i: int) -> int:
        return self.starts[i + 1] if i + 1 < len(self.starts) else self.size

    def lines(self, start: int, count: int) -> list[str]:
        """Lines start .. start + count - 1 (fewer at the end), as text without their newlines."""
        with self.lock:
            n = len(self.starts)
            start = max(0, min(int(start), n))
            stop = max(start, min(n, start + max(0, int(count))))
            if stop <= start:
                return []
            a, b = self.starts[start], self._end(stop - 1)
            with self._open() as fh:
                fh.seek(a)
                raw = fh.read(b - a)
        out = []
        for i in range(start, stop):
            s = raw[self.starts[i] - a:self._end(i) - a].rstrip(b"\r\n")
            t = s.decode("utf-8", errors="replace")
            out.append(t if len(t) <= MAX_LINE else t[:MAX_LINE] + f" … ({len(t) - MAX_LINE:,} more characters)")
        return out

    def line_of(self, offset: int) -> int:
        return max(0, bisect.bisect_right(self.starts, offset) - 1)

    def search(self, query: str, limit: int = MAX_HITS) -> tuple[list[int], int]:
        """Lines holding `query` (case-insensitive, plain text), the first `limit` of them, and how many in all."""
        q = query.strip().encode("utf-8")
        if not q:
            return [], 0
        with self.lock:
            size = self.size
            starts = self.starts
            with self._open() as fh:
                raw = fh.read(size)
            hits, total, last = [], 0, -1
            for m in re.finditer(re.escape(q), raw, re.I):
                i = bisect.bisect_right(starts, m.start()) - 1
                if i == last:
                    continue
                last = i
                total += 1
                if len(hits) < limit:
                    hits.append(i)
        return hits, total

    def line_at_time(self, t: float) -> int:
        """The first line stamped at or after t (epoch seconds; stamps are whole seconds, so t's second counts); the
        last line when none is."""
        t = math.floor(t)
        with self.lock:
            n = len(self.starts)
            if not n:
                return 0
            with self._open() as fh:
                def when(i):                     # line i's time, or the next stamped line's (a traceback has none)
                    for k in range(i, min(n, i + 200)):
                        fh.seek(self.starts[k])
                        tt = stamp_time(fh.read(32))
                        if tt is not None:
                            return tt
                    return float("inf")
                lo, hi = 0, n
                while lo < hi:
                    mid = (lo + hi) // 2
                    if when(mid) < t:
                        lo = mid + 1
                    else:
                        hi = mid
                for k in range(lo, min(n, lo + 200)):  # the stamped line itself, not the unstamped lines before it
                    fh.seek(self.starts[k])
                    if stamp_time(fh.read(32)) is not None:
                        lo = k
                        break
        return min(lo, n - 1)


_cache: dict[str, LogIndex] = {}
_cache_lock = threading.Lock()


def index(path: str, check=None) -> LogIndex:
    """The (updated) index of a log file; at most 32 kept, the oldest out. check(fd): run on every open of it."""
    with _cache_lock:
        ix = _cache.get(path)
        if ix is None:
            ix = _cache[path] = LogIndex(path)
            while len(_cache) > 32:
                _cache.pop(next(iter(_cache)))
        else:
            _cache[path] = _cache.pop(path)       # most recent last
        if check is not None:
            ix.check = check
    return ix.update()


def summary(ix: LogIndex) -> dict:
    """What the log view needs first: lines, bytes, the marks and how many of each kind."""
    return dict(lines=ix.n, bytes=ix.size, marks=[[i, k] for i, k in ix.marks], counts=dict(ix.counts),
                marks_capped=sum(ix.counts.values()) > len(ix.marks))
