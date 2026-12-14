# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The editor's problems list brought up to date after an edit on a thread of its own (the editing worker: modelzone.serve).

An accepted edit, an undo or a redo answers at once; the residues near what it changed are checked again here, as
modeltools.Checks.update did inside the edit (the same residues, the same Checks._compute: hydrogens placed as Reduce
places them, all-atom clashes, Q, Ramachandran, rotamers, CaBLAM), on a copy of the coordinates taken when the check
starts, after the edit. That check took 5 - 8 s of every Accept / Undo / Redo near a ribosome's RNA (148k atoms, 4 CPU
threads; 1.2 s in a 9k-atom protein). An edit that comes while a check runs supersedes it: the running check stops at
its next checkpoint (or its result is dropped), and one check of the union of both edits' places follows - an edit
never waits for a check. A check's result goes into the list only when no edit came meanwhile; the fix queue's moves
(fixqueue.record) are made then, and the page reads them with the worker's op "checked" (it waits for the check). Until
then the page shows the list and the numbers as being checked; residues near a place not yet checked are measured at
once wherever a zone's numbers need them (modelstats._metrics).

The first problems list of a worker (the job's model's - a minute for a ribosome the first time - and the edited model's
when no earlier process kept it) is made the same way, off the editing lock (`build`): a live refinement, a refine or an
Accept runs meanwhile, its places are kept and checked once the list exists.

Place = coordinates (A): the atoms an edit changed where they are after it, and where atoms left (ZoneEngine.take_left).
Places survive an edit that adds or removes atoms (residue indices would not)."""
from __future__ import annotations

import contextlib
import threading
import time

import numpy as np


class Cancelled(Exception):
    """A check superseded by a newer edit (raised at a checkpoint)."""


_TL = threading.local()


_FG = threading.Condition()
_FG_N = [0]                                    # edits being answered now (foreground)
YIELD_MAX_S = 30.0                             # a background check waits at most this long for one edit


@contextlib.contextmanager
def foreground():
    """An edit being answered (modelzone.serve's ops that change the engine): checks running in the background wait at
    their next checkpoint until it is done. Their pure-Python loops (hydrogen placement) held the interpreter's lock
    against the edit's own: a 10 A refine started while a ribosome's first problems list was being made took 9 s
    instead of 1 s."""
    with _FG:
        _FG_N[0] += 1
    try:
        yield
    finally:
        with _FG:
            _FG_N[0] -= 1
            _FG.notify_all()


@contextlib.contextmanager
def background():
    """The calling thread's checkpoints give way to edits (foreground) while inside: only around work done without
    the editing lock (a check waiting there holding it would stop the edit it waits for)."""
    was = getattr(_TL, "yields", False)
    _TL.yields = True
    try:
        yield
    finally:
        _TL.yields = was


def checkpoint():
    """Called in long loops of a check (modelh's hydrogen placement, modeltools.Checks._compute): stops a check that a
    newer edit superseded, and in the background waits while an edit is answered. No-op outside a check's thread."""
    if getattr(_TL, "yields", False) and _FG_N[0]:
        end = time.monotonic() + YIELD_MAX_S
        with _FG:
            while _FG_N[0] and time.monotonic() < end:
                _FG.wait(min(0.5, max(end - time.monotonic(), 0.01)))
    f = getattr(_TL, "stale", None)
    if f is not None and f():
        raise Cancelled()


BATCHES = 64                                   # checks' residue keys kept for pages that read several at once


class Rechecker:
    """The worker's problems-list checks: submit (an edit's places), wait / result (the page's op "checked"), build (the
    first list), stale (residues whose entries wait for a check). rw: the worker's read / write lock (modelzone._RWLock:
    a check copies the coordinates and puts its result in as a reader, so never while an edit changes the model); save:
    called after a result is in (state.json: the fix queue's moves)."""

    def __init__(self, eng, rw=None, save=None, log=None):
        self.eng, self.rw, self.save = eng, rw, save
        self.log = log or getattr(eng, "log", None) or (lambda *_: None)
        self.cv = threading.Condition()
        self.mx = threading.RLock()            # the list's entries change under it (Checks.put / remap)
        self.gen = 0                           # edits handed in
        self.done = 0                          # the newest edit whose places are checked and in the list
        self.points: list = []                 # places of edits not checked yet
        self.op = ("accept", "")               # the newest edit's (op, what): the fix queue's moves name it
        self.thread = None
        self.last = None                       # the newest check put in: {gen, keys, moves, seconds, residues}
        self.error = None
        self.closed = False
        self.superseded = 0
        self._build = threading.Lock()
        self.building = False
        self.rebuilds = 0                      # lists asked to be made again from the whole model (rebuild)
        self.full_gen = 0                      # the newest edit whose list is made again whole (a version restored)
        self.full_op = ("restore", "")         # its (op, what): the fix queue's moves name it
        self.batches: list = []                # [(gen, residue keys, moves)] of the checks put in, oldest first
        self.dropped = 0                       # the newest edit whose batch left that list: older pages get it whole

    # -------------------------------------------------------------- locks
    def _read(self):
        return self.rw.read() if self.rw is not None else contextlib.nullcontext()

    # -------------------------------------------------------------- the edits' side
    def submit(self, points, op: str = "accept", what: str = "") -> int:
        """An edit's places (A, (k, 3)): checked on the thread; returns the edit's number (op "checked" waits for it)."""
        P = np.asarray(points, np.float64).reshape(-1, 3)
        with self.cv:
            self.gen += 1
            g = self.gen
            if len(P):
                self.points.append(P.copy())
            self.op = (op, what)
            if not self.points:                # (nothing to check, nothing waiting: done)
                self.done = g
                self.cv.notify_all()
                return g
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, daemon=True, name="zone-recheck")
                self.thread.start()
            self.cv.notify_all()
        return g

    def forget(self):
        """The list was made again from the whole model (a version restored): nothing waits for a check."""
        with self.cv:
            self.gen += 1
            self.points = []
            self.done = self.full_gen = self.gen
            self.last = dict(gen=self.gen, keys=None, moves=[], seconds=0.0, residues=0)
            self.cv.notify_all()

    def rebuild(self) -> int:
        """The list made again from the whole model on a thread (a version restored, that restore undone / redone:
        set_model(full=True), called under the editing lock); returns the edit's number. Places waiting for a check are
        covered by it (its copy of the model is taken after the edit); a list being made from an older model stops."""
        with self.cv:
            self.gen += 1
            g = self.gen
            self.points = []
            self.rebuilds += 1
            self.full_gen = g
            self.building = True
        with self.mx:
            self.eng.checks = None
        threading.Thread(target=self._rebuild, args=(g,), daemon=True, name="zone-rebuild").start()
        return g

    def _rebuild(self, g: int):
        from . import fixqueue
        eng = self.eng
        t0 = time.perf_counter()
        try:
            self.build()
        except Exception as e:                 # noqa: BLE001 - said in the log; the page's "problems" makes it again
            self.log(f"[zone] the problems list could not be made again: {type(e).__name__}: {e}")
            with self.cv:
                self.done = max(self.done, g)
                self.error = f"{type(e).__name__}: {e}"
                self.cv.notify_all()
            return
        with self._read():                     # (the save too: an edit saves under the write lock - a state taken
            with self.mx:                      # before it and written after it would put the older one back)
                ch = eng.checks
                if ch is None or self.full_gen != g:
                    return                     # (a newer restore: its own thread puts its list in)
                op, what = self.full_op
                try:
                    moves = fixqueue.record(eng, op, what, dict(items=[ch.entry(r) for r in range(eng.nres)]))
                except Exception as e:         # noqa: BLE001
                    self.log(f"[zone] the fix queue's moves were not recorded: {type(e).__name__}: {e}")
                    moves = []
                n = int(eng.nres)
            with self.cv:
                self.done = max(self.done, g)
                self.error = None
                if self.last is None or self.last.get("gen", 0) < g:
                    self.last = dict(gen=g, keys=None, moves=moves, seconds=round(time.perf_counter() - t0, 3), residues=n)
                self.cv.notify_all()
            if self.save is not None:
                try:
                    self.save()
                except Exception as e:         # noqa: BLE001
                    self.log(f"[zone] state not saved after the check: {type(e).__name__}: {e}")

    def busy(self) -> bool:
        """An edit's places wait for their check (or the first list is being made)."""
        with self.cv:
            return bool(self.points) or self.building

    def pending_points(self) -> np.ndarray | None:
        with self.cv:
            return np.concatenate(self.points) if self.points else None

    def stale(self, residues, x=None, T=None) -> set:
        """Of these residues (the engine's present topology), the ones within the check's reach of a place not checked
        yet (Checks.update's rule): their entries in the list are from before an edit near them."""
        P = self.pending_points()
        rr = np.unique(np.asarray(residues, np.int64))
        if P is None or not len(rr):
            return set()
        from scipy.spatial import cKDTree

        from .modeltools import CONTEXT_A, SEQ_REACH
        eng = self.eng
        T = eng.T if T is None else T
        x = eng.x if x is None else x
        nres = len(T.res_name)
        cand = np.unique(np.concatenate([rr + d for d in range(-SEQ_REACH, SEQ_REACH + 1)]))
        cand = cand[(cand >= 0) & (cand < nres)]
        atoms = np.flatnonzero(np.isin(T.atom_res, cand))
        if not len(atoms):
            return set()
        d, _ = cKDTree(P).query(x[atoms], distance_upper_bound=CONTEXT_A + 1e-9)
        hit = np.unique(T.atom_res[atoms[np.isfinite(d) & (d <= CONTEXT_A)]])
        if not len(hit):
            return set()
        near = np.unique(np.concatenate([hit + dd for dd in range(-SEQ_REACH, SEQ_REACH + 1)]))
        return set(np.intersect1d(near, rr).tolist())

    # -------------------------------------------------------------- the page's side
    def wait(self, gen: int | None = None, timeout: float = 60.0) -> bool:
        """Wait until edit `gen` (default the newest) is checked; False on the timeout."""
        end = time.monotonic() + max(0.0, float(timeout))
        with self.cv:
            g = self.gen if gen is None else int(gen)
            while self.done < g and not self.closed:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self.cv.wait(min(left, 0.5))
            return self.done >= g

    def result(self, since: int | None = None) -> dict:
        """The newest check put in, for the page: {gen, checking (a newer one waits), problems {items, counts,
        residues}, queue {moves, counts}, full} - the answer an edit used to carry. since: the newest edit whose check the
        page shows: the residues and moves of every check put in after it (two edits checked before the page asked: both
        places), whole (full: the page replaces its list) after a list made again whole (a version restored) or when
        those checks are older than the BATCHES kept."""
        from . import fixqueue
        eng = self.eng
        with self.cv:
            last, checking, gen = self.last, bool(self.points) or self.building, self.done
            whole = since is not None and ((self.full_gen > int(since) and self.full_gen <= gen) or self.dropped > int(since))
            newer = [] if since is None or whole else [b for b in self.batches if b[0] > int(since)]
            keys_since = sorted({k for b in newer for k in b[1]}) if newer else None
            moves_since = [mv for b in newer for mv in (b[2] or [])] if newer else None
        out = dict(gen=gen, checking=checking, latest=self.gen)
        ch = eng.checks
        if ch is None:
            return out
        if last is None:
            return dict(out, problems=dict(items=[], counts=ch.counts(), residues=[]))
        keys = None if whole else (last.get("keys") if keys_since is None else keys_since)   # (every check after since)
        out["full"] = keys is None
        if keys is None:                       # (made again from the whole model)
            items = [ch.entry(r) for r in range(eng.nres)]
        else:
            idx = {str(k): r for r, k in enumerate(ch.rkey)}
            rr = sorted({idx[k] for k in keys if k in idx})
            items = [ch.entry(int(r)) for r in rr]
        out["problems"] = dict(items=items, counts=ch.counts(), residues=[it["r"] for it in items],
                               seconds=last.get("seconds"))
        try:
            mv_ = last.get("moves") if moves_since is None else moves_since
            out["queue"] = dict(moves=mv_ or [], counts=fixqueue.queue(eng, items=False, model=False)["counts"])
        except Exception as e:                 # noqa: BLE001 - the problems stand without the queue's counts
            out["queue_error"] = f"{type(e).__name__}: {e}"
        return out

    # -------------------------------------------------------------- the first list
    def build(self, locked: bool = False):
        """The engine's first problems list (modeltools.Checks), made from a copy of the model taken under the read lock
        and put in under it: edits made meanwhile are checked after (their places were submitted). locked: the caller
        holds the worker's lock already (made under it, as before)."""
        from . import modeltools as mt
        eng = self.eng
        with self._build:
            while True:
                if eng.checks is not None:
                    return eng.checks
                with self.cv:
                    self.building = True
                try:
                    lock = contextlib.nullcontext if locked else self._read
                    with lock():
                        snap = dict(x=np.asarray(eng.x, np.float64).copy(), T=eng.T, model=eng.model,
                                    clean=eng.topo == 0 and not len(eng.changed_atoms()), cache=mt.now_cached(eng).get("checks"))
                        r0 = self.rebuilds
                    was = getattr(_TL, "stale", None)
                    if not locked:             # (a version restored meanwhile: this copy is of a model gone, stopped)
                        _TL.stale = lambda r0=r0: self.rebuilds != r0
                    try:
                        with (contextlib.nullcontext() if locked else background()):   # (off the lock: gives way to edits)
                            ch = mt.Checks(eng, snap=snap)
                    except Cancelled:
                        continue
                    finally:
                        _TL.stale = was
                    with lock(), self.mx:
                        if self.rebuilds != r0:
                            continue           # (made again from the restored model)
                        if eng.T is not snap["T"] or eng.model is not snap["model"]:
                            ch.remap(ch.rkey)      # (residues added / removed meanwhile: entries moved by key)
                        eng.checks = ch
                finally:
                    with self.cv:
                        self.building = False
                        self.cv.notify_all()
                return eng.checks

    # -------------------------------------------------------------- the thread
    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        th = self.thread
        if th is not None and th is not threading.current_thread():
            th.join(timeout=30)

    def _run(self):
        from . import fixqueue
        eng = self.eng
        try:
            while True:
                with self.cv:
                    while not self.closed and self.points and eng.checks is None:
                        if not self.building and not getattr(eng, "warming", False):
                            break              # (nobody makes it: made here)
                        self.cv.wait(0.5)      # (the first list is being made: its places wait)
                if eng.checks is None and not self.closed and self.points:
                    try:
                        self.build()
                    except Exception as e:     # noqa: BLE001
                        self.log(f"[zone] the problems list could not be made: {type(e).__name__}: {e}")
                        with self.cv:
                            self.points, self.done = [], self.gen
                            self.cv.notify_all()
                        continue
                with self.cv:
                    if self.closed or not self.points:
                        self.thread = None
                        self.cv.notify_all()
                        return
                    g = self.gen
                    P = np.concatenate(self.points)
                    op, what = self.op
                t0 = time.perf_counter()
                with self._read():             # (after the edit: a copy of the model as it left it)
                    ch = eng.checks
                    if ch is None:             # (a version restored meanwhile: its list is being made, these places in it)
                        continue
                    x, T, model, rkey, tt = np.asarray(eng.x, np.float64).copy(), eng.T, eng.model, ch.rkey, ch.tt
                _TL.stale = lambda g=g: self.gen != g or self.closed
                try:
                    with background():
                        rr = ch.near(P, x, T)
                        res = ch._compute(rr, x, T, model, tt=tt) if len(rr) else ({}, {}, {})
                        checkpoint()
                except Cancelled:
                    with self.cv:
                        self.superseded += 1
                    continue
                except Exception as e:         # noqa: BLE001 - the list keeps its entries; said in the log
                    self.log(f"[zone] the problems near the edit could not be checked again: {type(e).__name__}: {e}")
                    with self.cv:
                        if self.gen == g:
                            self.points, self.done, self.error = [], g, f"{type(e).__name__}: {e}"
                            self.cv.notify_all()
                    continue
                finally:
                    _TL.stale = None
                with self._read():
                    with self.mx:
                        if self.gen != g or eng.checks is not ch or ch.rkey is not rkey:
                            with self.cv:
                                self.superseded += 1
                            continue           # (an edit came meanwhile: the union again)
                        ch.put(rr, *res)
                        items = [ch.entry(int(r)) for r in rr]
                        try:
                            moves = fixqueue.record(eng, op, what, dict(items=items))
                        except Exception as e:  # noqa: BLE001
                            self.log(f"[zone] the fix queue's moves were not recorded: {type(e).__name__}: {e}")
                            moves = []
                    secs = round(time.perf_counter() - t0, 3)
                    with self.cv:
                        self.points, self.done, self.error = [], g, None
                        self.last = dict(gen=g, keys=[str(rkey[int(r)]) for r in rr], moves=moves, seconds=secs,
                                         residues=int(len(rr)))
                        self.batches.append((g, self.last["keys"], moves))
                        while len(self.batches) > BATCHES:
                            self.dropped = max(self.dropped, self.batches.pop(0)[0])
                        self.cv.notify_all()
                    if self.save is not None:
                        try:
                            self.save()        # (state.json: the fix queue's moves of this edit)
                        except Exception as e:  # noqa: BLE001
                            self.log(f"[zone] state not saved after the check: {type(e).__name__}: {e}")
        finally:
            with self.cv:
                if self.thread is threading.current_thread():
                    self.thread = None
                self.cv.notify_all()
