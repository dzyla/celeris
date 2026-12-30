# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The tick: one look at every stage (_Tick, tick), new movies, content keys, freeing disk. Part of the Live session
(livesession/__init__.py)."""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager

from .. import pathmap
from ..project import Job, Project
from . import class2d as _class2d
from . import counts as _counts
from . import gpus as _gpus
from . import jobs as _jobs
from . import movies as _movies
from . import refine as _refine
from . import select as _select
from . import state as _state

__all__ = ("_catalog", "_catalog_keys", "_clear_yields", "CONTENT_FILE", "content_key", "_duplicates", "free_tick", "_Halted", "_keyed", "_keys",
           "CATALOG_FULL_S", "KEYS_PER_TICK", "_looks", "_new_movies", "of_other_imports", "remember_keys", "_sizes", "_t_free", "_Tick", "_tick", "tick",
           "_write_keys", "_yield_requests",)
# (the names this part owns: livesession/__init__.py forwards them)


# ---------------------------------------------------------------------------------------------------- the ticks
_sizes: dict = {}                               # movie path -> (size, first seen so, mtime_ns)


def _new_movies(project: Project, imp: Job, stable_s: float) -> list[str]:
    """Movies in the Import job's folder not in the project yet whose size and modification time have not changed
    for stable_s (a truncated MRC file never is; a copy that sets the full size first and fills it afterwards - a
    share, --preallocate / --inplace - keeps its size while it is written: by the size alone it was taken in half
    written); what was seen is kept for status (growing / skipped / unreadable files). A file that cannot be opened
    (another account's, held by its writer) is left out and looked at again: passed on, it failed the import of
    every movie of the tick, each tick."""
    from ..moviejobs import FolderLook, folder_problem, truncated
    try:
        look = _looks.get((project.root, imp.id))
        if look is None or look.movies != imp.params["movies"]:
            look = _looks[(project.root, imp.id)] = FolderLook(imp.params["movies"])
        paths = look.paths()                         # (a folder listed again only where it changed)
    except (ValueError, KeyError, OSError):
        try:
            why = folder_problem(imp.params["movies"])
        except (KeyError, OSError, TypeError):
            why = None
        _counts._folder[project.root] = dict(files=0, imp=imp.id, **({"missing": why} if why else {}))
        return []
    cat = _catalog_keys(project)                     # (a project made on WSL, live on Windows: its movies recorded
    have = cat["have"]                               # as /mnt/e/..., the folder listed as E:\... - pathmap.key)
    mine = cat["settled"].setdefault(imp.id, set())   # listed paths found in the project under imp: passed at once
    last = cat.setdefault("left", {}).get(imp.id)    # the same listing and catalog as at the last look: only the
    todo = last[2] if last is not None and last[0] is paths and last[1] == (cat["epoch"], len(mine)) else paths
    left = []                                        # paths that were not the job's then are looked at
    now, out, growing, skipped, unreadable, newest = time.time(), [], [], [], [], 0.0
    owners, elsewhere = {}, {}                       # job id -> its name (None: deleted or gone); name -> files
    for p in todo:
        if p in mine:
            continue
        own = have.get(pathmap.key(p))
        if own is None:
            own = have.get(pathmap.key(pathmap.absolute(p)))
        if own == imp.id:
            mine.add(p)
            continue
        left.append(p)
        if own is not None:
            # in the project under another Import job. One deleted (or gone): taken over by this one, as importing
            # its folder again does (Project.import_movies). Another job's: not this stage's to take - counted and
            # said on the card (it was passed over without a word, and its micrographs never came)
            if own not in owners:
                try:
                    oj = project.job(own)
                    owners[own] = None if oj.status == "deleted" else oj.name
                except (KeyError, ValueError, LookupError):
                    owners[own] = None
            if owners[own] is not None:
                elsewhere.setdefault(owners[own], []).append(os.path.basename(p))
                continue
        try:
            st = os.stat(p)
        except OSError:
            continue
        n = st.st_size
        newest = max(newest, st.st_mtime)
        old = _sizes.get(p)
        if old is None or old[0] != n or old[2] != st.st_mtime_ns:     # (changed between two looks: no clock compared)
            _sizes[p] = (n, now, st.st_mtime_ns, content_key(p, fresh=True))   # (and what its ends hold now)
            growing.append(os.path.basename(p))
        elif now - old[1] >= stable_s:
            # its content read again, now: a network file system may answer a file still being filled (preallocated)
            # with the size and time it cached, and a file read once may have become unreadable since - a cached
            # key passed it on, and its unreadable bytes failed the import of every movie of the tick
            key = content_key(p, fresh=True)
            if key is None:
                unreadable.append(os.path.basename(p))
            elif key != old[3]:                      # (its ends changed, size and time the same: still written)
                _sizes[p] = (n, now, st.st_mtime_ns, key)
                growing.append(os.path.basename(p))
            elif truncated(p):
                skipped.append(os.path.basename(p))
            else:
                out.append(p)
        else:
            growing.append(os.path.basename(p))
    cat["left"][imp.id] = (paths, (cat["epoch"], len(mine)), left)    # (len(mine): after this look's)
    _counts._folder[project.root] = dict(files=len(paths), growing=growing[:20], skipped=skipped[:20], newest=newest or None,
                                         imp=imp.id, unreadable=unreadable[:20],
                                         elsewhere={k: len(v) for k, v in elsewhere.items()})
    return out


_looks: dict = {}                               # (project root, Import job) -> moviejobs.FolderLook of its folder
_catalog: dict = {}                             # project root -> the movies table's keys (_catalog_keys)


CATALOG_FULL_S = 300.0                          # the movies table read whole again at least this often (_catalog_keys)


def _catalog_keys(project: Project) -> dict:
    """{pathmap.key(path): import job} of the project's movies (later rows win, as a read of the table in id order),
    kept between ticks and brought up to date by the rows added since (id above the last seen) - not the whole table
    into pandas each tick. A table that changed otherwise (rows removed, a movie's job changed: its count, top id and
    sums of job and job x id are not the kept ones plus the new rows') is read whole again, and so is any table
    every CATALOG_FULL_S (a path changed in place). "settled": per Import job, listed paths found in it
    (_new_movies), dropped when a key is given another job; "epoch" counts the changes."""
    def fp_of(rows):
        return (len(rows), max((r[0] for r in rows), default=None), float(sum(r[2] or 0 for r in rows)),
                float(sum((r[2] or 0) * r[0] for r in rows)))

    now = time.time()
    with project._db() as c:
        fp = tuple(c.execute("SELECT COUNT(*), MAX(id), TOTAL(import_job), TOTAL(import_job * id) FROM movies")
                   .fetchone())
        got = _catalog.get(project.root)
        fresh = got is not None and now - got["t"] < CATALOG_FULL_S
        if fresh and got["fp"] == fp:
            return got
        if fresh and got["fp"][1] is not None:
            rows = c.execute("SELECT id, path, import_job FROM movies WHERE id > ? ORDER BY id",
                             (got["fp"][1],)).fetchall()
            add = fp_of(rows)
            old = got["fp"]
            want = (old[0] + add[0], add[1] if add[1] is not None else old[1], old[2] + add[2], old[3] + add[3])
            if want == fp:
                have = got["have"]
                for i, p, j in rows:
                    k = pathmap.key(p)
                    if k in have and have[k] != int(j):
                        got["settled"].clear()   # (a later row of the same file under another job: it wins)
                    have[k] = int(j)
                got["fp"] = fp
                got["epoch"] += 1
                return got
        rows = c.execute("SELECT id, path, import_job FROM movies ORDER BY id").fetchall()
    got = _catalog[project.root] = dict(fp=fp, have={pathmap.key(p): int(j) for i, p, j in rows}, settled={},
                                        t=now, epoch=(got["epoch"] + 1) if got is not None else 0)
    return got


def of_other_imports(elsewhere: dict | None) -> str | None:
    """The card's line for movies of the watched folder that another Import job of the project holds ({job name:
    files}), None when there are none."""
    if not elsewhere:
        return None
    n = sum(int(v) for v in elsewhere.values())
    names = ", ".join(sorted(elsewhere))
    return (f"{n} movie{'s' if n > 1 else ''} in the folder belong{'' if n > 1 else 's'} to {names} (another Import "
            f"job of this project) and {'are' if n > 1 else 'is'} not taken in here: choose that job as the Import "
            "stage's, or delete it and this one takes its movies over")


_keys: dict = {}                                # (path, size, mtime_ns) -> content_key (a file read once per state)
_keyed: dict = {}                               # project root -> stems of imported movies looked at (_duplicates)
CONTENT_FILE = "content_keys.json"              # in the Import job's folder: {content key: movie stem}
KEYS_PER_TICK = 50                              # movies imported before (no key yet) given one a tick at most (2 MiB
                                                # each: ~1 s a tick from a hard disk)


def content_key(path: str, chunk: int = 1 << 20, fresh: bool = False) -> str | None:
    """A movie's content without its name: SHA-256 of its size and its first and last MiB (the catalog's fingerprint
    holds the name, so a copy under another name has another). None: not readable - and nothing kept for the file
    (a key read earlier is dropped). fresh: read now, whatever was kept for this size and time."""
    import hashlib
    try:
        st = os.stat(path)
        k = (path, st.st_size, st.st_mtime_ns)
        if fresh or k not in _keys:
            h = hashlib.sha256(str(st.st_size).encode())
            with open(path, "rb") as f:
                h.update(f.read(chunk))
                if st.st_size > chunk:
                    f.seek(max(chunk, st.st_size - chunk))
                    h.update(f.read(chunk))
            if len(_keys) > 100_000:
                _keys.clear()
            _keys[k] = h.hexdigest()
        return _keys[k]
    except OSError:
        for k in [k for k in _keys if k[0] == path]:
            del _keys[k]
        return None


def _duplicates(project: Project, imp: Job, new: list[str]) -> tuple[list[str], dict]:
    """(the new movies to take in, {left-out path: the stem of the movie it is a copy of}): a movie with the content of
    one taken in already (content_key) under another name - a folder copied twice into the watched one, a transfer
    sent again with a suffix. Taken in, its micrograph's particles were the same images as the first one's, one copy
    in each half set of a refinement (duplicates are removed per micrograph only). The keys are kept in the
    Import job's folder (CONTENT_FILE); movies imported before get theirs KEYS_PER_TICK a tick."""
    from ..project import movie_stem
    fn = os.path.join(imp.path, CONTENT_FILE)
    try:
        with open(fn, encoding="utf-8") as f:
            known = dict(json.load(f))
    except (OSError, ValueError, TypeError):
        known = {}
    changed = False
    tried = _keyed.setdefault(project.root, set())   # (looked at: a copy or an unreadable file has no key of its own)
    rows = project.movies(imp)
    stems = set(rows["stem"])
    for k in [k for k, st in known.items() if st not in stems]:     # (a key kept for a movie never taken in - before
        del known[k]                                 # the fix a movie seen while the stage waited: "a copy of itself")
        changed = True
    have = set(known.values()) | tried
    todo = [(p, st) for p, st in zip(rows["path"], rows["stem"]) if st not in have][-KEYS_PER_TICK:]
    for p, st in todo:
        k = content_key(p)
        tried.add(st)
        if k is not None and k not in known:
            known[k], changed = st, True
    keep, dup, batch = [], {}, {}
    for p in new:
        k = content_key(p)
        if k is not None and (k in known or k in batch):
            dup[p] = known.get(k) or batch[k]
            continue
        keep.append(p)
        if k is not None:
            batch[k] = movie_stem(p)                 # (a copy within this batch; kept in the file only once the movie
                                                     # is in the catalog: remember_keys)
    if changed:
        _write_keys(fn, known)
    return keep, dup


def _write_keys(fn: str, known: dict):
    try:
        tmp = fn + f".tmp{os.getpid()}_{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(known, f)
        pathmap.replace(tmp, fn)
    except OSError:
        pass


def remember_keys(project: Project, imp: Job, paths: list[str]):
    """The content keys of movies just taken in, kept in the Import job's key file (CONTENT_FILE) at once, so a copy
    arriving at the next tick is left out (_duplicates). Only movies the catalog holds: a key kept for a movie that was
    not taken in made it a copy of itself."""
    from ..project import movie_stem
    fn = os.path.join(imp.path, CONTENT_FILE)
    try:
        with open(fn, encoding="utf-8") as f:
            known = dict(json.load(f))
    except (OSError, ValueError, TypeError):
        known = {}
    rows = project.movies(imp)
    by_path = dict(zip(rows["path"], rows["stem"]))
    changed = False
    for p in paths:
        st = by_path.get(p) or by_path.get(os.path.abspath(p))
        k = content_key(p) if st is not None else None
        if k is not None and k not in known:
            known[k], changed = st, True
    if changed:
        _write_keys(fn, known)


class _Halted(Exception):
    """A stage stopped or paused by the user while the tick was making or queueing its job (_Tick.confirm): what the
    tick queued is cancelled, the rest of the stage's step is left out. Not an error of the stage."""


class _Tick:
    """One tick's view of live.json: the stages' state as read, what changed (merged at the end) and the events."""

    def __init__(self, project: Project, log, also=(), per=1):
        self.p, self.log = project, log
        self.also, self.per = also, per          # other served projects and dashboard slot limit
        self.d = _state.load(project)
        self.st = self.d["stages"]
        self.put: dict = {k: {} for k in _state.ALL_STAGES}       # stage -> fields to write
        self.did: list[str] = []                       # what it did (events: those from self.sent on not written yet)
        self.sent = 0
        self.jobs = project.jobs()
        self.terminal: set[int] = set()              # retry refused this tick, excluding temporary resource waits
        self.made_room: set = set()                    # queued jobs a waiting continuous job was stopped for (_yield_to)
        self.mem_for: Job | None = None                # the movie chain or next reconstruction waiting for host memory
        self.promised: dict = {}                       # "chain" / job type -> GB of a job let start this tick
        self.t0 = time.time()                          # (confirm: a job started since)
        self.resumed0 = {k: float(v.get("resumed") or 0) for k, v in self.st.items()}   # (flush: a ▶ since)
        self.plays0 = {k: int(v.get("plays") or 0) for k, v in self.st.items()}
        self.job0 = {k: v.get("job") for k, v in self.st.items()}        # (flush / confirm: a job chosen since)
        self.catch0 = {k: v.get("catchup") for k, v in self.st.items()}  # (flush: a catch-up job asked since)
        self.fin0 = (self.st.get("import") or {}).get("finished")        # (flush: Collection finished pressed since)

    def make_live(self, k, j: Job):
        """_make_live with the stage's state read again under the live.json lock and the job's parameters written
        there (set_stage writes live_paused under the same lock): a Pause pressed after this tick read the file was
        undone - live_paused False written from the tick's copy - and the job took new movies under a paused card.
        Nothing when the stage has another job by now."""
        with _state._locked(self.p):
            cur = _state.load(self.p)["stages"].get(k) or {}
            if cur.get("job") not in (None, j.id) and \
                    j.id not in [int(x) for x in (cur.get("options") or {}).get("also") or []]:   # (an extra picker)
                return
            st = cur.get("state") or self.st[k]["state"]
            if st != self.st[k]["state"]:
                self.st[k]["state"] = st
            _jobs._make_live(self.p, k, self.p.job(j.id), st)

    def job(self, k) -> Job | None:
        try:
            return _state._stage_job(self.p, self.st[k])
        except (KeyError, ValueError, LookupError):
            return None

    def give_up(self, k, j):
        self.terminal.add(j.id)
        if k in _state.MOVIE_STAGES:
            self.set(k, terminal_failure=_jobs._failure_id(j))

    def act(self, k) -> bool:
        """Whether the stage may start / make a job now. Its state is read again from live.json: a Stop or Pause
        pressed while this tick runs (after it read the file) must stop what the tick does, not only its final merge -
        a failed job resumed on the stale copy was adopted by the next tick and the stage ran again."""
        s = self.st[k]
        if s["state"] != "running" or not (s["auto"] or bool(s.get("once"))):
            return False
        d = _state.load(self.p)
        if k not in _state.STREAM_STAGES and _state._stages(d) != _state._stages(self.d):
            return False
        cur = d["stages"][k]
        if cur.get("state") != "running":
            s["state"] = cur.get("state")
            return False
        return True

    @contextmanager
    def acting(self, k):
        """act(k) and what the tick then does for the stage (resume / queue its job) as one step under the live.json
        lock, so a Stop (set_stage) comes before it - act says no - or after it - the job it queued is there for the
        Stop to cancel. Between the two, a Stop of the whole session (one request per stage, the first waking
        the tick) found an Extract finished (nothing to stop), the tick queued it, the queue started it and the next
        tick adopted it as started after the Stop (_adopt): the stage ran again. Nothing in the step may flush."""
        with _state._locked(self.p):
            yield self.act(k)

    def set(self, k, **kw):
        kw = {f: v for f, v in kw.items() if self.st[k].get(f) != v}
        self.st[k].update(kw)
        self.put[k].update(kw)

    def played(self, d: dict, k: str) -> bool:
        """▶ pressed (or a job chosen) on stage k since this tick read live.json: d is the file as it is now. By the
        presses' count (mark_seen) - ▶'s stamp can repeat after the clock stepped back - or a later stamp."""
        now = d["stages"].get(k) or {}
        return int(now.get("plays") or 0) > self.plays0.get(k, 0) or \
            float(now.get("resumed") or 0) > self.resumed0.get(k, 0.0)

    def use(self, k, j: Job):                    # the stage's job from now on: written at once (no duplicate after a
        old = self.job(k)                        # crash between making the job and the end of the tick)
        if old is not None and old.status == "finished":
            self.set(k, prev=old.id)             # (its numbers stay on the page until the new one has finished)
        self.set(k, job=j.id)
        if old is None or old.id != j.id:        # (a new job: the old one's failures in a row are not its own - the
            self.set(k, fails=None, gave_up=None)  # refinement made after one was given up inherited "4 in a row")
            self.set(k, seen_end=[int(j.id), _jobs._end_stamp(j)])   # (its end as made: _ended_since)
        if self.st[k].get("once"):
            self.set(k, once=False)
        self.flush()
        self.confirm(k, j)

    def confirm(self, k, j: Job):
        """After the tick made or queued the stage's job j (its number is in live.json by now): the stage's state read
        again. A Stop or Pause pressed between act() and the queueing found no job to cancel (the old one finished, the
        new one not made yet), the tick queued the job after it, the queue started it and the next tick adopted it as
        started after the stop - the stage ran again. The user's press wins: the job is cancelled (stopped, when the
        queue has started it in these moments) and _Halted ends the stage's step. A press after this read finds the
        job's number in live.json and cancels it itself (_set_stage)."""
        if self.st[k].get("state") != "running":
            return
        now = _state.load(self.p)["stages"].get(k) or {}
        cur = now.get("state")
        other = now.get("job") != j.id                 # (the user gave the stage another job meanwhile, or cleared it -
        if cur in ("running", None) and not other:     # flush kept that; j's number is in live.json by now otherwise)
            return
        if other:
            self.st[k]["job"] = now.get("job")
            self.put[k].pop("job", None)
            if cur in ("running", None):
                cur = f"given {self.p.job(now['job']).name}" if now.get("job") is not None else "cleared"
        else:
            self.st[k]["state"] = cur
        try:
            j = self.p.job(j.id)
            from ..scheduler import cancel, stop
            if j.status in ("queued", "waiting"):
                try:
                    cancel(self.p, j)
                except ValueError:               # (the queue took it between this read and the cancel: stopped as
                    j = self.p.job(j.id)         # the running job it is now - left, the next tick adopted it)
                    if j.status == "running":
                        stop(self.p, j)
            elif j.status == "running" and float(j.params.get("run_started") or 0) >= getattr(self, "t0", 0.0):
                stop(self.p, j)
        except (ValueError, PermissionError, KeyError):
            pass
        self.put[k].pop("state", None)
        self.note(f"{self.names.get(k, k)}: {cur} while {j.name} was being queued - it is not started")
        self.set(k, why=None, pending=None)
        raise _Halted(k)

    @property
    def names(self) -> dict:
        return _state.NAMES

    def note(self, text):
        self.did.append(text)

    def adopt(self, k):
        """A stopped stage whose job runs again (started on its page after the stop, or before the session was
        started): running - written only if the stage was not stopped again meanwhile (flush)."""
        self.st[k]["state"] = "running"
        self.put[k].update(state="running", adopt=float(self.st[k].get("stopped_at") or 0))

    def why(self, k, text: str | None, eta_s: float | None = None, pending: str | None = None, stall: bool = False):
        """What a stage waits for (shown on its card), when it should run next, what it would do (auto off). stall:
        the wait cannot end by itself (its input will not grow, its condition is unmet: the user must act) - the card
        and status() say so (field stall), until a tick finds the stage waiting for something else."""
        self.set(k, why=text, eta_at=None if eta_s is None else time.time() + eta_s, pending=pending,
                 stall=text if stall else None)

    def flush(self, always: bool = False):
        if not always and self.sent == len(self.did) and not any(self.put.values()):
            return
        with _state._locked(self.p):                    # into live.json as it is now
            d = _state.load(self.p)
            played = self.played
            for k, fields in self.put.items():
                c_now = (d["stages"].get(k) or {}).get("catchup")   # (before this flush writes its own)
                c_ref = self.catch0.get(k)
                if fields and k not in _state.STREAM_STAGES and _state._stages(d) != _state._stages(self.d):
                    continue                    # switched routes during this tick: keep the new route's state
                for f, v in fields.items():
                    if f == "adopt":
                        continue
                    if f in ("catchup", "catchup_left", "catchup_need", "catchup_at") and \
                            c_now != c_ref:
                        continue                 # (a settings change asked another catch-up since: that one stands)
                    if f == "catchup":
                        self.catch0[k] = v       # (its own write: the next flush compares with it)
                    if f == "finished" and d["stages"][k].get("finished") != self.fin0:
                        continue                 # (Collection finished pressed or taken back since: that stands)
                    if f == "job" and d["stages"][k].get("job") != self.job0.get(k):
                        continue                 # the user gave the stage a job since this tick read the file: that
                    if f == "job":               # stands (confirm gives up the tick's own)
                        self.job0[k] = v
                    if f in ("state", "auto_paused") and fields.get("state") == "paused" and played(d, k):
                        continue                 # ▶ pressed since this tick read the file: the tick's own pause
                        # (its job was stopped on its page) was decided before it and does not undo it
                    if f in ("seen_end", "fails", "gave_up") and played(d, k):
                        continue                 # (▶ / a job chosen since: what the user saw then stands)
                    if f == "state" and d["stages"][k]["state"] != "running" and not (
                            "adopt" in fields and d["stages"][k]["state"] == "stopped"
                            and float(d["stages"][k].get("stopped_at") or 0) == fields["adopt"]):
                        continue                 # paused / stopped meanwhile (set_stage): that stands - a tick's
                    if f == "state" or v is not None or f in ("why", "eta_at", "pending", "error"):  # "paused" never
                        d["stages"][k][f] = v                                                       # undoes a stop
                    elif f in d["stages"][k]:
                        d["stages"][k].pop(f, None)
            for text in self.did[self.sent:]:
                _state.event(d, text)
            d["ticked"] = time.time()
            _state.save(self.p, d)
        self.put = {k: {} for k in _state.ALL_STAGES}
        self.sent = len(self.did)


def tick(project: Project, log=print, *, also=(), per=1) -> list[str]:
    """One look at every running stage; returns what it did (also kept as events). An error in one stage is shown on
    that stage and the others still run. Changes are merged into live.json as it is at the time (set_stage may have
    changed it meanwhile); a tick already running for this project (another thread or process): nothing done."""
    from .. import livesta
    from ..livequota import making
    try:
        if livesta.kind(project) == livesta.KIND:   # (a session of subtomogram averaging: livesta.py)
            with making("sta"):                  # (every job it makes is the session's: its GPU quota, livequota.py)
                out = livesta.tick(project, log)
        else:
            with _state._ticking(project) as mine:
                if not mine:
                    return []
                with project.batch(), making("spa"):     # (one catalog connection for the tick: see status)
                    out = _tick(project, log, also, per)
    except Exception as e:                       # noqa: BLE001 - said on the page (status tick_error), then raised
        _state.tick_failed(project.root, e)
        raise
    _state.tick_failed(project.root, None)
    return out


def _yield_requests(rows):
    return [int(r.id) for r in rows.itertuples() if '"live_yield"' in r.params and json.loads(r.params).get("live_yield")]


def _clear_yields(project, d, ids, *, reset_rounds=False):
    """Under HOLD and the session lock, recover old releases without reviving retired stages."""
    from ..scheduler import resume_job
    active = {d["stages"][k]["job"]: d["stages"][k]["state"] for k in _state._stages(d)
              if d["stages"][k]["state"] in ("running", "paused")}
    for jid in ids:
        j = project.job(jid)
        if not j.params.get("live_yield"):
            continue
        if j.status == "cancelled" and j.id in active and not j.params.get("live_replaced"):
            if active[j.id] == "paused":
                continue  # Keep the suspension until Play.
            if j.type in _state.LIVE_MOVIE:
                try:
                    resume_job(project, j, alone=True)   # verify the last published files before reuse
                except ValueError:
                    pass                                # the chain tick retries after process shutdown
                else:
                    continue
            elif j.type in ("Class2D", "Refine3D"):
                # Normally the stage resumes its own round when work is due.
                if reset_rounds:
                    _class2d._queue_live_round(project, j, ("error", "hint", "gpu_wait"))
                continue
        project.set_params(j, live_yield=False)


def _tick(project: Project, log, also=(), per=1) -> list[str]:
    t = _Tick(project, log, also, per)
    _gpus._exclusive_turns(t)                # (a GPU in exclusive-process mode: the jobs take turns, gpu_yield on)
    if not t.d["gpu_yield"] and (ids := _yield_requests(t.jobs)):
        from ..scheduler import HOLD
        with HOLD, _state._locked(project):
            d = _state.load(project)
            if not d["gpu_yield"]:
                _clear_yields(project, d, ids)
    middle = (("reconstruct", _refine._t_reconstruct),) if t.d.get("route") == "template" else (
        ("select", _select._t_select), ("class2d", _class2d._t_class2d), ("abinitio", _refine._t_abinitio))
    for k, fn in (("import", _movies._t_import), ("micgate", _movies._t_micgate), ("motion", _movies._t_chain), *middle, ("refine", _refine._t_refine)):
        if k == "abinitio" or (k == "refine" and t.d.get("route") == "template"):   # a weak selection or a flagged
            try:                             # map: a warning (gate on: a pause of the 3D branch; livereview.py)
                from ..livereview import step as _review_step
                _review_step(t)
            except Exception as e:           # noqa: BLE001 - the review step never stops the session
                t.note(f"Review: {type(e).__name__}: {e}")
            t.flush()
        try:
            fn(t)
            if t.st[k].get("error"):
                t.set(k, error=None)
            j = t.job(k) if k in ("class2d", "abinitio", "refine") and (t.st[k].get("gave_up") or
                                                                        t.st[k].get("fails")) else None
            if j is not None and j.status == "running":   # (started again - a retry, ▶, new code: the old failure is
                if t.st[k].get("gave_up"):                # no stall any more; the 2D card kept it while it ran)
                    t.set(k, gave_up=None)
                lv = t.p.summary_of(j).get("live") or {}  # a round done since it started: its failures are not "in a
                if t.st[k].get("fails") and float(lv.get("round_t") or 0) > float(j.params.get("run_started") or 1e18):
                    t.set(k, fails=None)                  # row" any more (a refinement killed 3 times by a memory
                                                          # limit across 3 good rounds was one failure from given up)
        except _Halted:                      # stopped / paused by the user while its job was queued: no error
            pass
        except Exception as e:               # noqa: BLE001 - one stage's trouble must not stop the others
            msg = f"{type(e).__name__}: {e}"
            if t.st[k].get("error") != msg:
                t.note(f"{_state.NAMES[k]}: {msg}")
            t.set(k, error=msg)
        t.flush()
    try:                                     # the session's other nodes, in rounds by their triggers (livebranch.py)
        from ..livebranch import tick as _branch_tick
        _branch_tick(t)
    except Exception as e:                   # noqa: BLE001 - never stops the stages
        t.note(f"Live nodes: {type(e).__name__}: {e}")
        t.flush()
    try:
        _jobs._hold_chain(t)                       # (the down movie chain's memory held for it: other jobs' stores)
    except Exception:                        # noqa: BLE001 - the ledger never stops the session
        pass
    t.flush()
    try:                                     # what the session tells the user: a choice, its end, a failure (notify.py)
        from .notify import notify_step
        notify_step(t)
    except Exception as e:                   # noqa: BLE001 - never stops the session
        t.note(f"Notifications: {type(e).__name__}: {e}")
    t.flush(always=True)                     # (ticked: the page shows when the session last looked)
    return t.did


def free_tick(project: Project, mc: Job | None, opts: dict, refine_opts: dict) -> dict | None:
    """The motion stage's option free_micrographs: free what micfree allows now (its previews made first). Held while
    the refine stage re-extracts selections from the micrographs (reextract_box_a > 0). None: off, or nothing freed."""
    if mc is None or mc.type != "MotionCtf" or not opts.get("free_micrographs"):
        return None
    if float(refine_opts.get("reextract_box_a") or 0) > 0:
        return dict(held="refine re-extracts the selection from the micrographs (reextract_box_a)")
    from .. import micfree
    return micfree.auto_free(project, mc, log=lambda *a: None)


def _t_free(t: _Tick):
    # the options as they are now, and the pass marked under way, under live.json's lock: a re-extraction confirmed
    # since the tick read the file holds the freeing, and one asked for while micrographs are being freed is refused
    # (refine._freed_refusal) - with the tick's older options, micrographs were freed after the box had been confirmed
    # and the re-extraction left them out
    def mark(on):
        with _state._locked(t.p):
            d = _state.load(t.p)
            if on and float((d["stages"]["refine"].get("options") or {}).get("reextract_box_a") or 0) > 0:
                return None
            if on:
                d["stages"]["motion"]["freeing"] = time.time()
            else:
                d["stages"]["motion"].pop("freeing", None)
            _state.save(t.p, d)
            return d["stages"]
    now = mark(True)
    if now is None:
        return
    try:
        out = free_tick(t.p, t.job("motion"), now["motion"].get("options") or {}, now["refine"].get("options") or {})
    finally:
        mark(False)
    if out and out.get("freed"):
        t.note(f"{_state.NAMES['motion']}: {out['freed']:,} micrographs freed ({out['bytes'] / 1e9:.1f} GB): picked and "
               "extracted")
