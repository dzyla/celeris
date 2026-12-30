# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A running job's progress: its stages, the loop it is in (step i of n) and the time left, for its run log and the job
page's run strip (dash.js stageLive reads progress.json in the job's folder through /api/project/job; written at most
every WRITE_S seconds, removed when the job ends). project.run_log starts it for the job it times; outside a job
(tests, scripts) a loop's Steps only log.

    progress.stages([("fit", "Fit"), ("halves", "Half check", ("fit", 1.0)), ("clusters", "Clusters")])
    progress.stage("fit")
    steps = progress.Steps(n_epochs * n_batches, "image epochs", log=log, tag="[fit]", last=True)
    for ...: steps(i + 1)

A stage's third item (ref, factor) says it costs about factor x the duration of stage ref; with it, and a loop marked
`last` (the stage ends with it), the job's whole time left is known before the later stages start."""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from . import pathmap

WRITE_S = 5.0           # progress.json at most this often
FIRST_S = 20.0          # a loop's first estimate is logged after this long
LOG_BEAT_S = 30.0       # working(): a line this often while a stretch without a loop runs
LOG_S = 300.0           # then at most this often (loops that log their own lines append left_text() to them)

_lock = threading.Lock()
_listeners: list = []       # on_stage(fn): fn(key) at every stage()
_path: str | None = None
_st: dict = {}
_wrote = 0.0


def begin(path: str):
    """The running job's progress file (project.run_log)."""
    global _path, _st, _wrote
    with _lock:
        _path, _wrote = path, 0.0
        _st = dict(stages=[], stage=None, t_stage=None, done={}, starts={}, loop=None, t0=time.time())


def end():
    global _path
    with _lock:
        p, _path = _path, None
    if p:
        try:
            os.remove(p)
        except OSError:
            pass


def active() -> bool:
    return _path is not None


def stages(items):
    """The job's stages in order: (key, label) or (key, label, (ref, factor))."""
    with _lock:
        _st["stages"] = [list(x[:2]) + ([list(x[2])] if len(x) > 2 and x[2] else []) for x in items]
    _write(True)


def stage(key: str):
    """The job is now in stage `key` (the one before it is done)."""
    now = time.time()
    with _lock:
        if _st.get("stage") is not None and _st.get("t_stage") is not None:
            _st.setdefault("done", {})[_st["stage"]] = now - _st["t_stage"]   # (outside a job: no begin())
        _st["stage"], _st["t_stage"], _st["loop"] = key, now, None
        _st.setdefault("starts", {}).setdefault(key, now)     # its first start: the log view jumps there (logview.py)
    for fn in list(_listeners):                           # (a job's live view, structor_view.py: never raises into the job)
        try:
            fn(key)
        except Exception:                                 # noqa: BLE001
            pass
    _write(True)


def on_stage(fn):
    """Call fn(key) whenever the job enters a stage; returns the function that removes it."""
    _listeners.append(fn)
    return lambda: _listeners.remove(fn) if fn in _listeners else None


def prior(key: str, seconds: float | None):
    """A stage's expected duration known before it runs (e.g. from the project's earlier jobs); with it a stage that
    has no (ref, factor) still counts in the whole job's time left. It is replaced by the measured duration when the
    stage is done."""
    with _lock:
        if seconds is None:
            _st.setdefault("prior", {}).pop(key, None)
        else:
            _st.setdefault("prior", {})[key] = max(0.0, float(seconds))
    _write(True)


def current() -> str | None:
    """The key of the stage the job is in (None before the first stage / outside a job)."""
    with _lock:
        return _st.get("stage") if _path is not None else None


def has_stage(key: str) -> bool:
    """The job declared a stage `key` (progress.stages)."""
    with _lock:
        return _path is not None and any(s[0] == key for s in _st.get("stages", []))


class Beat:
    """working() started and stopped by hand (a stretch that ends in another thread): `.text` can change."""

    def __init__(self, log, text: str, tag: str = "", every: float | None = None):
        self.log, self.text, self.tag, self.t0 = log, text, tag, time.time()
        self.every = LOG_BEAT_S if every is None else every
        self._stop, self._th = threading.Event(), None

    def start(self):
        self._th = threading.Thread(target=self._run, daemon=True, name="progress-beat")
        try:
            self._th.start()
        except RuntimeError:                         # (no thread to be had: the work goes on without its beat)
            self._th = None
        return self

    def _run(self):
        while not self._stop.wait(self.every):
            if self._stop.is_set():
                return
            _write(True)
            if self.log is not None:
                try:
                    self.log(f"{self.tag} still {self.text}, {span(time.time() - self.t0)} so far".strip())
                except Exception:                    # noqa: BLE001 - a log line never stops the work
                    pass

    def stop(self):
        self._stop.set()
        if self._th is not None and self._th is not threading.current_thread():
            self._th.join(timeout=5.0)


@contextlib.contextmanager
def working(log, text: str, tag: str = "", every: float | None = None):
    """A stretch with no loop of its own (one long fit, a figure): while the block runs, a line every `every` seconds
    ("[gain] still fitting ..., 42 s so far") and a fresh progress.json, so the run log and the job page's timer move.
    The yielded object's `.text` can be changed as the block goes on."""
    b = Beat(log, text, tag, every).start()
    try:
        yield b
    finally:
        b.stop()


def note(**kw):
    """Running counts for the job page's run strip (progress.json "note"; `text` is shown as it is), e.g.
    note(picks=412, units=3, text="picks so far: 412 in 3 tomograms")."""
    with _lock:
        _st.setdefault("note", {}).update(kw)
    _write()


def estimate() -> float | None:
    """Seconds left in the whole job, or None while a later stage's cost is not known."""
    with _lock:
        return _estimate(time.time()) if _path is not None else None


def _estimate(now: float) -> float | None:
    cur, lp = _st.get("stage"), _st.get("loop")
    pri = _st.get("prior", {}).get(cur)
    if cur is None or (lp and not lp.get("last")):
        return None
    if lp and lp.get("left") is not None:
        lleft = _loop_left(lp, now)
    else:                                            # (before the loop's pace is known: the stage's prior, or its share of
        if pri is None:                              # the stage it is a factor of, less the time it has had)
            ref = next((x[2] for x in _st["stages"] if x[0] == cur and len(x) > 2), None)
            if not ref or ref[0] not in _st["done"]:
                return None
            pri = ref[1] * _st["done"][ref[0]]
        lleft = max(0.0, pri - (now - _st["t_stage"]))
    total = {**_st["done"], cur: now - _st["t_stage"] + lleft}
    left, later = lleft, False
    for s in _st["stages"]:
        if s[0] == cur:
            later = True
            continue
        if not later:
            continue
        if len(s) >= 3 and s[2][0] in total:
            left += s[2][1] * total[s[2][0]]
        elif s[0] in _st.get("prior", {}):
            left += _st["prior"][s[0]]
        else:
            return None
    return left


def _loop_left(lp: dict, now: float) -> float:
    """A loop's time left as of `now` (it was measured when the loop last reported: `at`)."""
    return max(0.0, lp["left"] - max(0.0, now - lp.get("at", now)))


def _write(force: bool = False):
    global _wrote
    if _path is None:
        return
    now = time.time()
    with _lock:
        if not force and now - _wrote < WRITE_S:
            return
        _wrote = now
        lp = _st.get("loop")
        if lp:                                       # (a beat between two reports: the time left counted down)
            lp = {k: v for k, v in lp.items() if k != "at"}
            if lp.get("left") is not None and _st["loop"].get("at"):
                lp["left"] = _loop_left(_st["loop"], now)
        d = dict(stages=_st["stages"], stage=_st["stage"], done={k: round(v, 1) for k, v in _st["done"].items()},
                 stage_seconds=round(now - _st["t_stage"], 1) if _st.get("t_stage") else None,
                 loop=None if not lp else {k: (round(v, 1) if isinstance(v, float) else v) for k, v in lp.items()},
                 left_s=_estimate(now), t=now, starts={k: round(v, 1) for k, v in _st.get("starts", {}).items()},
                 **({"note": dict(_st["note"])} if _st.get("note") else {}))
        path = _path
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        pathmap.replace(tmp, path)
    except OSError:
        pass


def span(s: float) -> str:
    """'45 s', '12 min', '1 h 05 min'."""
    s = max(0.0, float(s))
    if s < 90:
        return f"{s:.0f} s"
    if s < 3600:
        return f"{s / 60:.0f} min"
    return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min"


class Steps:
    """One loop of n steps: call it with the number of steps done. Time left from the pace so far; logged (when log is
    given) once after FIRST_S and then every `every` seconds; the job page's strip shows it. `last`: the stage ends
    with this loop (the job's whole time left can then be estimated). `what` names a step in the strip ("epoch")
    when the steps are finer (batches): steps_per is how many steps make one.

    workers > 1: that many steps run at a time (multigpu.map_devices, one per GPU, gives each step's begin_unit /
    end_unit): time left = the steps not finished x the mean step's duration / workers, less what the running ones
    have done, so 4 GPUs show ~1/4 of one GPU's time. (Done steps over wall time would read the first finished step
    of 4 that started together as 1 step per step-duration: 4x too long until the pace settles.) With units given (any
    number of workers) the same rule is used, and skip_unit(key) marks a unit that does no work (a tilt series left
    out by hand, one TomoAlign could not align, without images): done, but not in the mean step - an instant one
    there read the time left low (9 series of 10 s, 3 left out first: 12.5 s for the true 50 s after the first
    real one)."""

    def __init__(self, n: int, label: str, log=None, tag: str = "", every: float = LOG_S, last: bool = False,
                 what: str = "", steps_per: int = 1, workers: int = 1):
        self.n, self.label, self.log, self.tag, self.every, self.last = max(1, int(n)), label, log, tag, every, last
        self.what, self.per = what, max(1, int(steps_per))
        self.workers = max(1, int(workers))
        self._ulock = threading.Lock()
        self._running: dict = {}                    # unit -> its start (time.time())
        self._took: list = []                       # finished units' durations (s)
        self._skip: set = set()                     # units that do no work (skip_unit): done, not in the mean
        self.t0 = time.time()
        self.base = 0                               # steps done when the pace began (rebase)
        self.i, self.logged = 0, None
        self._set(0)

    def rebase(self, i: int):
        """The pace counts from now, `i` steps done: the first step of a loop carries the start-up (workers, compiling)
        and read 3 times too slow (a movie chain: 47 s a movie for the first, 5 s after it)."""
        self.t0, self.base = time.time(), int(i)

    def begin_unit(self, key):
        """A step started (any thread)."""
        with self._ulock:
            self._running[key] = time.time()

    def end_unit(self, key):
        """A step ended (any thread)."""
        with self._ulock:
            t = self._running.pop(key, None)
            if t is not None and key not in self._skip:
                self._took.append(time.time() - t)

    def skip_unit(self, key):
        """A unit that does no work (before it runs, or while it runs): counted as done, its time not as a step's."""
        with self._ulock:
            self._skip.add(key)

    def _left(self, i: int, now: float, el: float):
        with self._ulock:
            units = bool(self._took or self._running or self._skip)
        if self.workers > 1 or units:
            with self._ulock:
                took, skip = list(self._took), len(self._skip)
                run = [now - t for k, t in self._running.items() if k not in self._skip]
            if took:
                d = sum(took) / len(took)
                done = max(i, len(took) + skip)
                new = max(0, self.n - done - len(run))
                rest = [max(d - e, 0.0) for e in run]
                return max((new * d + sum(rest)) / self.workers, max(rest, default=0.0))
            if run or skip:                         # none with work finished yet: not known
                return None
        return (self.n - i) * el / (i - self.base) if i > self.base and el > 2.0 else None

    def _set(self, i):
        now = time.time()
        el = now - self.t0
        left = self._left(i, now, el)
        self.left = left
        if _path is not None:
            with _lock:
                _st["loop"] = dict(label=self.label, it=int(i), n=self.n, what=self.what, per=self.per,
                                   elapsed=el, left=left, last=self.last, at=now,
                                   **({"workers": self.workers} if self.workers > 1 else {}))
            _write(i >= self.n)
        return now, el, left

    def __call__(self, i: int):
        self.i = int(i)
        now, el, left = self._set(self.i)
        if self.log is None or left is None or self.i >= self.n:
            return
        if (self.logged is None and el >= FIRST_S) or (self.logged is not None and now - self.logged >= self.every):
            self.logged = now
            plural = self.what if self.what.endswith("s") else self.what + "s"       # (tilt series)
            k = (f"{self.i // self.per} of {self.n // self.per} {plural} done" if self.what
                 else f"{self.i:,} of {self.n:,} done") + (f" ({self.workers} at a time)" if self.workers > 1 else "")
            self.log(f"{self.tag} {self.label}: {k}, {span(el)} so far, {self.left_text()}")

    def tail(self) -> str:
        """', ~12 min left' for a loop's own log line; '' before the pace is known and after the last step."""
        return "" if self.left is None or self.i >= self.n else ", " + self.left_text()

    def left_text(self) -> str:
        """'~12 min left' (and the whole job's when it is known)."""
        if self.left is None:
            return "time left not known yet"
        tot = estimate() if _path is not None else None
        return f"~{span(self.left)} left" + (f" (whole job ~{span(tot)})" if tot is not None and tot > self.left + 30 else "")
