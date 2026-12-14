# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tomography jobs that go on while the microscope collects (Live STA, livesta.py) - no new job type, three pieces:

  Carry   a tomo job run again (a Live pass, a resumed or re-queued job) keeps every tilt series its own previous output
          holds for an unchanged input series and processes only the others: a series is "the same" when its name, its
          tilt uids and the hash of its input record and tilt rows (series_hash, stored as the output series'
          `input_hash`) agree, and it was made under the job's settings now (settings_hash). A Live session's input only grows by appending series, so series indices (`ts`) stay
          the same along the chain and the tables keyed by them (picks, particles) keep their rows.
  run     a job's run: without param `live` one pass and finished, as before; with it, a pass whenever its input's
          tilt_series.json changed, waiting between (POLL_S); live_paused: no new pass; live_stop: it ends
          (cancelled); live_end (the collection is over): it ends once its input has finished and it has done
          everything (pipeline._live's rules). Its summary's `live` says what it does (working / waiting / paused).
  complete_series / import_new
          the tilt series of a growing .mdoc folder that are complete - the .mdoc and every movie it names unchanged
          for stable_s (or the .mdoc unchanged for missing_s with movies missing: they are flagged, as TomoImport
          does) - appended to a TomoImport job in the order they complete (the Live session's import stage).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager

import numpy as np

POLL_S = 5.0                 # a live tomo job looks at its input this often
MISSING_FACTOR = 3.0         # a series with movies missing is taken once its .mdoc is unchanged this x stable_s


# --------------------------------------------------------------------------------------------- carry-over
def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


HASH_SKIP = ("ctf_angle_model",)   # (how a series' angles were written: an old TomoMotionCtf run again records its
                                   # kept series 1, values unchanged; a reader turns such angles before its Carry,
                                   # so what it reads is in the rows)


WARP_COLUMNS = frozenset(["warp_n", "warp_m"] + [f"warp_{a}{j}" for a in "xy" for j in range(64)])   # (tomo_warp)


def series_hash(src, i: int) -> str:
    """Hash of one input series: its record (json, but HASH_SKIP) and its tilt rows (every column but ts; a float
    column that is NaN on all its rows - one other series of the set have - left out, and an image-warp column that
    is 0 on all its rows: the table gains those columns, zero-filled, when another series first carries a warp, and
    every later job then did all series again)."""
    h = hashlib.sha1()
    rec = {k: v for k, v in src.series[i].items() if k not in HASH_SKIP}
    h.update(json.dumps(rec, sort_keys=True, default=_jsonable).encode())
    r = src.rows(i)
    for k in sorted(src.tilts):
        if k == "ts":
            continue
        v = np.asarray(src.tilts[k])[r]
        if v.dtype.kind == "f" and not np.isfinite(v).any():
            continue
        if k in WARP_COLUMNS and not np.any(v):          # (zero-filled when another series first got a warp, or a
            continue                                     # larger grid: tomo_warp.write_warp - this series is as it was)
        h.update(k.encode())
        h.update(np.ascontiguousarray(v.astype(np.float64) if v.dtype.kind in "fiub" else v).tobytes())
    return h.hexdigest()


def _fill(dtype, n: int) -> np.ndarray:
    dt = np.dtype(dtype)
    if dt.kind == "f":
        return np.full(n, np.nan, dt)
    if dt.kind == "b":
        return np.zeros(n, bool)
    return np.zeros(n, dt)


# settings that do not change what a series' output is (a picking threshold is re-applied on the same job, GPUs and
# scratch are where it runs; TomoPick hand_check and specificity only report): left out of settings_hash
CARRY_IGNORE = frozenset(("threshold", "threshold_k", "region_filter", "region_min", "threshold_rev",
                          "threshold_history", "threshold_applied", "threshold_t", "max_std", "max_mean", "rules",
                          "gpus", "jobs_per_gpu", "scratch", "lane", "hand_check", "specificity",
                          "specificity_decoy"))
# settings whose default changed after jobs had run: settings_hash measures them against the default the series were
# hashed under. Jobs store every setting (jobspec.params_of), so a job made before keeps its old value; without this
# that value now differs from the default, enters the hash, and every series it made is done again at its next pass
# (a Live session's TomoReconstruct after a restart). Hash only: what a job runs with is its stored settings.
HASH_DEFAULTS = {"TomoReconstructSettings": dict(weighting="ramp", sirt_iterations=10)}    # (sirt_like 30 is the current default)


def _jsonish(v):
    return json.dumps(v, sort_keys=True, default=_jsonable)


def settings_hash(s) -> str | None:
    """Hash of a job's settings (a settings dataclass) that make its output: those not at their default, CARRY_IGNORE
    left out - so a code update that adds a setting (at a default keeping the old behaviour) redoes no series, and a
    setting changed back to its default reads as the default (a changed default is not seen: series made before
    keep; a default changed in the code is measured against the old one: HASH_DEFAULTS). None: none."""
    if s is None:
        return None
    import dataclasses
    d = {}
    old = HASH_DEFAULTS.get(type(s).__name__, {})
    for f in dataclasses.fields(s):
        if f.name in CARRY_IGNORE:
            continue
        v = getattr(s, f.name)
        if f.name in old:
            dflt = old[f.name]
        elif f.default is not dataclasses.MISSING:
            dflt = f.default
        elif f.default_factory is not dataclasses.MISSING:      # type: ignore[misc]
            dflt = f.default_factory()                          # type: ignore[misc]
        else:
            dflt = dataclasses.MISSING
        if dflt is dataclasses.MISSING or _jsonish(v) != _jsonish(dflt):
            d[f.name] = v
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=_jsonable).encode()).hexdigest()


class Carry:
    """What a tomo job's previous output (its own tilt_series.json) already holds for the input set `src`:

        c = Carry(project, job, src)       # before the job changes src
        c.done                              # {input series index: index in c.prev} - kept as they are
        c.todo                              # input series indices to process, in order
        c.apply(src)                        # the kept series' records and tilt rows (every column) put into src
        c.stamp(src)                        # each series' input hash into its record (before saving)
        c.unchanged                         # nothing new: the previous output is the answer
    """

    def __init__(self, project, job, src, log=print, settings=None):
        """settings: the job's settings now - a series made under other settings (a queued job's settings changed in
        place) is done again; one made before series kept the hash counts as the same."""
        from .tomo_io import TiltSeriesSet
        self.hashes = [series_hash(src, i) for i in range(len(src.series))]
        self.settings = settings_hash(settings)
        self.prev, self.done = None, {}
        if os.path.exists(os.path.join(job.path, "tilt_series.json")):
            try:
                self.prev = TiltSeriesSet.load(project, job)
            except Exception as e:                              # noqa: BLE001 - not readable: everything again
                log(f"[{job.name}] its earlier tilt series not readable ({e!r}): every series done again")
        if self.prev is not None:
            by_name = {s.get("name"): k for k, s in enumerate(self.prev.series)}
            uid_in = np.asarray(src.tilts.get("tilt_uid", np.zeros(0)))
            uid_out = np.asarray(self.prev.tilts.get("tilt_uid", np.zeros(0)))
            for i, ser in enumerate(src.series):
                k = by_name.get(ser.get("name"))
                if k is None or self.prev.series[k].get("input_hash") != self.hashes[i]:
                    continue
                was = self.prev.series[k].get("settings_hash")
                if self.settings is not None and was is not None and was != self.settings:
                    continue
                a, b = src.rows(i), self.prev.rows(k)
                if len(a) != len(b) or (len(uid_in) and len(uid_out) and
                                        not np.array_equal(uid_in[a], uid_out[b])):
                    continue
                self.done[i] = k
        self.todo = [i for i in range(len(src.series)) if i not in self.done]
        self.unchanged = (self.prev is not None and not self.todo and len(self.prev.series) == len(src.series))
        if self.done:
            log(f"[{job.name}] {len(self.done)} tilt series done before kept; {len(self.todo)} to do")

    def rows(self, src, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(rows in src, rows in prev) of a kept series."""
        return src.rows(i), self.prev.rows(self.done[i])

    def apply(self, src):
        if not self.done:
            return
        n = len(src.tilts["ts"])
        for c, v in self.prev.tilts.items():
            if c == "ts":
                continue
            v = np.asarray(v)
            if c not in src.tilts:
                src.tilts[c] = _fill(v.dtype, n)
            else:
                cur = np.asarray(src.tilts[c])
                if cur.dtype != v.dtype:                         # (an int column the job makes float, ...)
                    try:
                        src.tilts[c] = cur.astype(np.result_type(cur.dtype, v.dtype))
                    except TypeError:
                        continue
            for i in self.done:
                a, b = self.rows(src, i)
                src.tilts[c][a] = v[b]
        for i, k in self.done.items():
            src.series[i] = dict(self.prev.series[k])

    def copy_into(self, src, cols: dict):
        """A job's own columns kept apart from src.tilts (TomoMotionCtf): their kept rows from prev."""
        for c, arr in cols.items():
            if c not in self.prev.tilts:
                continue
            v = np.asarray(self.prev.tilts[c])
            for i in self.done:
                a, b = self.rows(src, i)
                arr[a] = v[b]

    def stamp(self, src):
        for i, h in enumerate(self.hashes):
            src.series[i]["input_hash"] = h
            if self.settings is not None:
                src.series[i]["settings_hash"] = self.settings


# --------------------------------------------------------------------------------------------- live passes
def _stamp(project, j) -> tuple | None:
    """What identifies the input's output now: (mtime_ns, size) of its tilt_series.json, or None (none yet)."""
    if j is None:
        return None
    try:
        st = os.stat(os.path.join(j.path, "tilt_series.json"))
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _note(project, job, state: str, **info):
    """The live state in the job's summary (`live`: working / waiting / paused / ending / ended, since), written when
    it changes (pipeline._live_note's rule)."""
    s = project.summary_of(job)
    old = s.get("live") or {}
    new = dict(old, **info, state=state, since=old.get("since") if old.get("state") == state else time.time())
    if new != old:
        project.write_summary(job, dict(s, live=new))


def _latest(project, j, summ: dict) -> dict:
    """The job's summary as written last (a between() - TomoPick's threshold re-applied - writes it after the pass
    that made summ), without its `live`; summ when there is none."""
    s = {k: v for k, v in project.summary_of(j).items() if k != "live"}
    return s or summ


WORK_DIR = os.path.join(".live", "work")     # per-GPU work slots of a Live STA session (project folder)
_work_held = threading.local()               # (this thread holds one: nested work_slot calls take nothing more)


class SlotAbandoned(Exception):
    """work_slot gave up waiting: the job was paused or stopped meanwhile (the caller skips that piece of work)."""


def _slot_dir(project) -> tuple[str, str]:
    """(folder of this host's GPU's work slots, the GPU's name): keyed by host and GPU (the queue's nvidia-smi
    number, CELERIS_GPU_MAP; a MIG slice its UUID) - cluster nodes sharing a project root never block each other."""
    import socket
    g = (os.environ.get("CELERIS_GPU_MAP") or os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
    host = "".join(c for c in socket.gethostname().split(".")[0] if c.isalnum() or c in "-_") or "host"
    return os.path.join(project.root, WORK_DIR, f"{host}-gpu" + ("".join(c for c in g if c.isalnum() or c in "-_")
                                                                 or "0")), g


def _on_cpu() -> bool:
    return (os.environ.get("CELERIS_DEVICE") or "").strip().lower() == "cpu"


@contextmanager
def work_slot(project, job, log=print):
    """While a Live STA session's job computes (a pass, a tilt as it arrives, a refinement round): one of its GPU's
    memory_share work slots (flock'ed files <project>/.live/work/<host>-gpu<N>/slot-K), waited for when all are
    taken - so at most memory_share session jobs compute on one GPU at once, which is what their memory budget (the
    card / memory_share: scheduler._start, engine.gpu_share) assumes; the others wait holding no GPU memory
    (release_cache). While it waits the job's card says so (live state "slot"); paused or stopped meanwhile (or once
    the slot is taken): SlotAbandoned. Nothing for a job not of a session, memory_share unset, on the CPU, without
    fcntl; a file system refusing flock (or the slot file): logged once, the job computes without a slot."""
    try:
        import fcntl
    except ImportError:                      # (Windows: no flock; the budgets stand alone)
        fcntl = None
    n = int(job.params.get("memory_share") or 0) if job.params.get("live_share") else 0
    depth = getattr(_work_held, "n", 0)
    fd = None
    if fcntl is not None and n >= 1 and not depth and not _on_cpu():
        fd = _take_slot(project, job, n, fcntl, log)
    _work_held.n = depth + 1
    try:
        yield
    finally:
        _work_held.n = depth
        if fd is not None:
            try:
                from .engine import release_cache
                release_cache()              # (the next job to compute gets the memory this one held)
            except Exception:                # noqa: BLE001
                pass
            os.close(fd)                     # (closing the descriptor releases the flock)


def _stop_wanted(project, job) -> bool:
    try:
        P = project.job(job.id).params
    except Exception:                        # noqa: BLE001
        return False
    return bool(P.get("live_paused") or P.get("live_stop"))


_SAID_UNUSABLE: set = set()      # {(project root, job id)}: told once
SLOT_MAX = 64          # slot files per GPU folder (a job takes one when fewer than its limit and every holder's compute)


def _open_slot(path):
    f = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        os.fchmod(f, 0o666)                  # (every user of a shared project takes these slots: the umask would not)
    except OSError:
        pass
    return f


def _ahead(d: str, mine: str | None, fcntl) -> int:
    """Under the gate: live waiters' tickets older than mine (all, without one). A ticket whose holder has gone (its
    flock free: the process ended) is removed."""
    q = os.path.join(d, "queue")
    try:
        names = sorted(os.listdir(q))
    except OSError:
        return 0
    n = 0
    for name in names:
        if mine is not None and name >= os.path.basename(mine):
            break
        path = os.path.join(q, name)
        try:
            f = os.open(path, os.O_RDWR)
        except OSError:
            continue
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:              # (its waiter is there)
            n += 1
        else:                                # (left by a waiter that has gone)
            try:
                os.unlink(path)
            except OSError:
                pass
        finally:
            os.close(f)
    return n


def _new_ticket(d: str, fcntl):
    """(path, descriptor) of a waiter's ticket in <d>/queue, flock'ed while it waits (made under the gate)."""
    q = os.path.join(d, "queue")
    os.makedirs(q, exist_ok=True)
    # (monotonic: system-wide on Linux, the folder is per host, and a clock step cannot put a new ticket first: f4)
    path = os.path.join(q, f"{time.monotonic_ns():020d}-{os.getpid()}-{threading.get_ident()}")
    f = _open_slot(path)
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:                    # (no descriptor or file left behind: f3)
        os.close(f)
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    return path, f


def _try_take(d: str, n: int, fcntl, ticket=None):
    """Under the folder's gate: (a free slot's descriptor - its file holding n - or None, the waiter's ticket). A slot
    is taken when the jobs computing there now number fewer than n and fewer than every holder's own limit (written
    in its slot file) - jobs of one GPU made with other memory_share values (a session at another GPU count) share
    one range, as gpulock's rule - and fewer waiters wait ahead of this one than there are free places: waiters go
    in the order they came (tickets), so a job that gives its slot back and asks again at once cannot keep winning
    it. One not given a slot gets a ticket (kept until it has one)."""
    g = _open_slot(os.path.join(d, "gate"))
    try:
        fcntl.flock(g, fcntl.LOCK_EX)
        busy, limits, free = 0, [n], None
        for k in range(SLOT_MAX):
            path = os.path.join(d, f"slot-{k}")
            if not os.path.exists(path) and free is not None:
                break
            f = _open_slot(path)
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:          # (held: a job computing; its limit in the file)
                busy += 1
                try:
                    limits.append(int(os.pread(f, 16, 0).decode().strip() or n))
                except (OSError, ValueError):
                    pass
                os.close(f)
                continue
            if free is None:
                free = f
            else:
                os.close(f)
        room = min(limits) - busy
        if free is not None and (room < 1 or _ahead(d, ticket[0] if ticket else None, fcntl) >= room):
            os.close(free)
            free = None
        if free is not None:
            os.ftruncate(free, 0)
            os.pwrite(free, str(n).encode(), 0)
        elif ticket is None:
            ticket = _new_ticket(d, fcntl)
        return free, ticket
    finally:
        os.close(g)                          # (closing it releases the gate)


def _take_slot(project, job, n: int, fcntl, log):
    """A held slot's descriptor, None to compute without one (flock or the files refused), or SlotAbandoned."""
    d, g = _slot_dir(project)
    t0, said, ticket = time.monotonic(), False, None
    try:
        while True:
            try:
                os.makedirs(d, exist_ok=True)
                f, ticket = _try_take(d, n, fcntl, ticket)
            except BlockingIOError:
                f = None
            except OSError as e:             # (no flock on this file system - ENOLCK, EOPNOTSUPP - or no files)
                key = (project.root, job.id)
                if key not in _SAID_UNUSABLE:    # (once per job and process: not at every pass)
                    _SAID_UNUSABLE.add(key)
                    log(f"[{job.name}] live: work slots not usable here ({e}): computing without one")
                return None
            if f is not None:
                if _stop_wanted(project, job):   # (paused / stopped while it waited)
                    os.close(f)
                    raise SlotAbandoned("paused while waiting for a GPU slot")
                if said:
                    log(f"[{job.name}] live: work slot taken after {time.monotonic() - t0:.0f} s")
                    _note(project, project.job(job.id), "working")
                return f
            if _stop_wanted(project, job):
                raise SlotAbandoned("paused while waiting for a GPU slot")
            if not said:
                log(f"[{job.name}] live: waiting for a work slot on GPU {g} ({n} session jobs compute there at once)")
                _note(project, project.job(job.id), "slot", slot_n=n)
                said = True
            # (every poll takes the gate and looks at each slot and older ticket: slower after a minute's wait)
            time.sleep(WORK_POLL_S if time.monotonic() - t0 < WORK_BACKOFF_S else max(WORK_POLL_S, WORK_POLL_SLOW_S))
    finally:
        if ticket is not None:               # (out of the queue: taken, abandoned or failed)
            try:
                os.unlink(ticket[0])
            except OSError:
                pass
            os.close(ticket[1])


WORK_POLL_S = 1.0
WORK_BACKOFF_S = 60.0                        # a waiter polls every WORK_POLL_S, after this long every
WORK_POLL_SLOW_S = 5.0                       # WORK_POLL_SLOW_S


def run(project, job, one_pass, log=print, input_key: str = "tilts", between=None,
        between_paused: bool = True) -> dict:
    """A tomo job's run (see the module's docstring): one_pass() does what its input has now (keeping what Carry
    finds done) and returns the job's summary (without setting its status). between(): called while a live job waits
    (TomoPick: a threshold changed on its page applied to the series so far); its errors are logged. between_paused
    False: GPU work - not while the job is paused (TomoMotionCtf's per-tilt work, which takes a work slot itself once
    a tilt is there to do). Each pass of a live job runs in a work slot (work_slot)."""
    from .pipeline import input_done
    job = project.job(job)
    if not job.params.get("live"):
        summ = one_pass()
        project.set_status(job, "finished", summ)
        return summ
    log(f"[{job.name}] live: every new tilt series as it comes; it ends when the session ends it")
    seen, err, passes = None, None, 0
    summ = {k: v for k, v in project.summary_of(job).items() if k != "live"}
    while True:
        j = project.job(job.id)
        P = j.params
        if P.get("live_stop"):
            log(f"[{job.name}] live: stopped")
            _note(project, j, "ended", passes=passes)
            summ = _latest(project, j, summ)
            project.set_status(j, "cancelled", dict(summ, live=dict(project.summary_of(j).get("live") or {})))
            return summ
        up = project.job(int(P[input_key])) if P.get(input_key) not in (None, "", 0) else None
        st = _stamp(project, up)
        ending = bool(P.get("live_end"))
        if st is not None and st != seen and not P.get("live_paused"):
            _note(project, j, "working", passes=passes)
            try:
                with work_slot(project, j, log):
                    summ = one_pass()
                err = None
            except SlotAbandoned:                            # (paused while it waited for a GPU slot: not done)
                continue
            except ValueError as e:                          # nothing it can do yet (no series aligned so far...)
                err = str(e)
                log(f"[{job.name}] live: {err} - waiting for more")
            seen = st
            passes += 1
            from .engine import release_cache
            release_cache()                                  # (waiting, a live job holds no GPU memory it can give back)
            sm = project.summary_of(j)
            project.write_summary(j, dict(summ, live=dict(sm.get("live") or {}, passes=passes, error=err,
                                                          last_pass=time.time(), input_stamp=list(st))))
            continue
        if ending and input_done(up) and st == seen:
            if err:
                raise ValueError(err)
            log(f"[{job.name}] live: the collection is over and every tilt series done: finished")
            lv = dict(project.summary_of(j).get("live") or {}, state="ended", since=time.time(), passes=passes)
            summ = _latest(project, j, summ)
            project.set_status(j, "finished", dict(summ, live=lv))
            return summ
        if between is not None and (between_paused or not P.get("live_paused")):
            try:
                between()
            except Exception as e:                           # noqa: BLE001 - waiting goes on
                log(f"[{job.name}] live: {e!r}")
        _note(project, j, "paused" if P.get("live_paused") else ("ending" if ending else "waiting"), passes=passes)
        time.sleep(POLL_S)


# --------------------------------------------------------------------------------------------- live import
def complete_series(s, known, stable_s: float = 60.0, missing_s: float | None = None,
                    now: float | None = None, grown: dict | None = None) -> tuple[list, dict]:
    """The tilt series of TomoImport settings `s` (an .mdoc folder or pattern) not in `known` (names) that are complete
    now: the .mdoc (>= 3 tilts) and every movie it names unchanged for stable_s, or the .mdoc unchanged for missing_s
    (default MISSING_FACTOR x stable_s) with the movies present unchanged - the missing ones are flagged (has_movie).
    An .mdoc naming the movies of another series (a series written twice, sorted and unsorted) is not a series of
    its own, and one with fewer than 3 tilts waits only until it is unchanged for missing_s (a preview).
    grown {name: tilts its .mdoc had when taken in}: a known series whose .mdoc now names more tilts (the collection
    paused longer than stable_s mid-series, then went on) is returned again, complete by the same rule, to replace
    the one taken in. Each series records its .mdoc's tilt count (`mdoc_tilts`).
    Returns ([(series dict, columns)] in the order their .mdocs were last written, {name: why it waits})."""
    from .moviejobs import _wsl
    from .tomo_io import (_apply_exclude, _concat, _mdoc_paths, parse_mdoc, repeated_mdocs, series_from_mdoc,
                          tilt_series_name, unsafe_series_name)
    now = time.time() if now is None else now
    missing_s = MISSING_FACTOR * stable_s if missing_s is None else missing_s
    names = {str(n) for n in s.names}
    try:
        paths = _mdoc_paths(s.mdoc)
    except ValueError:
        return [], {}
    found, waits = [], {}
    # the batch import's rule for a session folder (tomo_io.tilt_series_mdocs): an .mdoc naming the movies of a
    # series taken in, or of one earlier in name order, is that series again (names asked for explicitly bypass it)
    again = {} if names else repeated_mdocs(paths, known)
    for p in paths:
        name = tilt_series_name(p)
        if (name in known and (grown is None or name not in grown)) or (names and name not in names) or p in again:
            continue
        why = unsafe_series_name(name)
        if why:                                  # (never taken in: it waits with the reason on the card)
            waits[name] = why
            continue
        try:
            st = os.stat(p)
            secs = parse_mdoc(p)["sections"]
        except (OSError, ValueError) as e:
            if name not in known:
                waits[name] = f"its .mdoc is not readable yet ({e})"
            continue
        if name in known and len(secs) <= int(grown[name]):
            continue
        age = now - st.st_mtime
        if len(secs) < 3:
            # (a one-image preview or an aborted series never grows: unchanged for missing_s it is no tilt series,
            # and waiting for it for ever kept the collection from ever being over)
            if age < missing_s:
                waits[name] = f"{len(secs)} tilt{'s' * (len(secs) != 1)} in its .mdoc so far"
            continue
        try:
            ser, cols = series_from_mdoc(p, _wsl(s.frames) if s.frames else "", s.dose_per_tilt, s.tilt_axis_deg,
                                         s.apix, s.kv, s.cs_mm, s.amp_contrast, s.hand)
        except (OSError, ValueError) as e:
            waits[name] = str(e)
            continue
        has = np.asarray(cols["has_movie"], bool)
        young = 0
        for m, h in zip(ser["files"]["movie"], has):
            if h:
                try:
                    if now - os.stat(m).st_mtime < stable_s:
                        young += 1
                except OSError:
                    young += 1
        if young or age < stable_s:
            waits[name] = (f"{len(secs)} tilts so far, " + (f"{young} movie{'s' * (young > 1)} still being written"
                                                              if young else f".mdoc changed {age:.0f} s ago"))
            continue
        if not has.all() and age < missing_s:
            waits[name] = f"{int((~has).sum())} of {len(has)} movies not there yet"
            continue
        ser["mdoc_tilts"] = len(secs)
        found.append((st.st_mtime, name, ser, cols))
    found.sort(key=lambda x: (x[0], x[1]))
    parts = []
    for _, _, ser, cols in found:
        one = _concat([(ser, cols)])
        _apply_exclude(one, s.exclude)
        parts.append((one.series[0], {k: v for k, v in one.tilts.items() if k != "ts"}))
    return parts, waits


def import_new(project, job, stable_s: float = 60.0, missing_s: float | None = None, log=print,
               dry: bool = False) -> dict:
    """The complete tilt series of a TomoImport job's .mdoc folder that it does not hold yet appended to it (series
    indices of those it holds unchanged), its summary updated. Returns {added: [names], grown: [names], waiting:
    {name: why}}. dry: nothing taken in - what would be, as added / grown."""
    from .jobspec import settings_of
    from .tomo_io import TiltSeriesSet, TomoImportSettings, _concat, import_summary
    job = project.job(job)
    s = settings_of(job, TomoImportSettings)
    try:
        have = TiltSeriesSet.load(project, job)
    except ValueError:
        have = None
    known = {x["name"] for x in have.series} if have is not None else set()
    counts = ({x["name"]: int(x["mdoc_tilts"]) for x in have.series if x.get("mdoc_tilts")}   # (series taken in
              if have is not None else {})                                   # before the count: never again)
    parts, waits = complete_series(s, known, stable_s, missing_s, grown=counts)
    new_parts = [p for p in parts if p[0]["name"] not in known]
    regrown = {p[0]["name"]: p for p in parts if p[0]["name"] in known}
    if dry:
        return dict(added=[p[0]["name"] for p in new_parts], grown=sorted(regrown), waiting=waits)
    if parts:
        old = []
        if have is not None:                     # (a series that grew replaced in place: its index stays)
            old = [regrown.get(have.series[i]["name"]) or
                   (have.series[i], {k: np.asarray(v)[have.rows(i)] for k, v in have.tilts.items() if k != "ts"})
                   for i in range(len(have.series))]
        ts_set = _concat(old + new_parts)
        ts_set.save(job)
        summ = dict(project.summary_of(job), **import_summary(ts_set))
        project.write_summary(job, summ)
        if new_parts:
            log(f"[{job.name}] tilt series added: {', '.join(p[0]['name'] for p in new_parts)} ({len(ts_set)} in all)")
        for n_, p_ in regrown.items():
            log(f"[{job.name}] tilt series {n_} grew to {p_[0]['mdoc_tilts']} tilts after a pause: taken in again "
                "(every later job does it again)")
    return dict(added=[p[0]["name"] for p in new_parts], grown=sorted(regrown), waiting=waits)


def new_import_job(project, s, stable_s: float = 60.0, missing_s: float | None = None, label: str = "live"):
    """A TomoImport job holding the complete series of settings s so far (None while there is none): the Live
    session's import job, made once the first series is complete; later ones are appended (import_new)."""
    from .tomo_io import _concat, import_summary
    from .tomojobs import ensure_types
    from .jobspec import params_of
    parts, _ = complete_series(s, set(), stable_s, missing_s)
    if not parts:
        return None
    ensure_types()
    ts_set = _concat(parts)
    j = project.new_job("TomoImport", params_of(s), (), label)
    ts_set.save(j)
    project.set_status(j, "finished", import_summary(ts_set))
    return j
