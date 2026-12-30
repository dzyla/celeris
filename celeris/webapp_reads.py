# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: reading a project for the pages without walking it - a path kept inside the project (_in_project), the
cached summaries, the rail's progress, the catalog's rows through one kept connection (_rows, _read_with), a job from
that snapshot (_view, _job), the caches dropped when nobody looks (_sleep), finished processes reaped. Moved from
webapp.create.
"""
from __future__ import annotations

import collections
import itertools
import json
import os
import re
import threading
import time

import numpy as np

__all__ = ('SUMM_THREADS', 'WARM_IMPORTS', '_SUMM_POOL', '_SUMM_POOL_LOCK', '_summary_pool', '_warm_imports',
           'add_reads')


# modules the page's first requests load (micrograph previews: scipy.ndimage 3.6 s on a network file system; the first
# preview after a start took 30 s with a cold disk): imported on a thread once the dashboard serves
WARM_IMPORTS = ("scipy.ndimage", "mrcfile", "PIL.Image", "celeris.micview", "celeris.jobview", "celeris.gallery",
                "celeris.jobinputs", "celeris.figjson", "celeris.extractview", "celeris.regionview")


def _warm_imports():
    import importlib
    for m in WARM_IMPORTS:
        try:
            importlib.import_module(m)
        except Exception:                     # noqa: BLE001 - an optional module; the request imports it again
            pass


_SUMM_POOL = None
_SUMM_POOL_LOCK = threading.Lock()
SUMM_THREADS = 16


def _summary_pool():
    """One pool for every dashboard's summary reads (webapp _summaries: a project's first list, the read-ahead of an
    open), SUMM_THREADS threads at most, made at the first use and kept: not a pool per call."""
    global _SUMM_POOL
    with _SUMM_POOL_LOCK:
        if _SUMM_POOL is None:
            from concurrent.futures import ThreadPoolExecutor
            _SUMM_POOL = ThreadPoolExecutor(SUMM_THREADS, thread_name_prefix="summaries")
        return _SUMM_POOL


def add_reads(ctx):
    """The catalog and summary reads (create's closures before the move), at their old place in create."""
    from fastapi import HTTPException
    _awake, end_loops, prj_cache, prj_lock = ctx._awake, ctx.end_loops, ctx.prj_cache, ctx.prj_lock
    prj_making, served, _served_roots = ctx.prj_making, ctx.served, ctx._served_roots
    SLEEP_AFTER_S, st, view_only, wake = ctx.SLEEP_AFTER_S, ctx.st, ctx.view_only, ctx.wake

    def _in_project(prj, rel):
        """A file of the project by its path relative to the root, else 404 (403: a catalog file the user may not read):
        filesend.project_file - the path as written and as resolved through its links inside the project, or inside
        data the project linked or imported (a job or data folder that is a link to another disk is still served; a
        link to anything else is not). Returns the path as written (the job and its data folder are found from it)."""
        from .filesend import project_file
        full, _real = project_file(prj.root, rel)
        if not os.path.isfile(full):
            raise HTTPException(404, rel)
        return full

    def _small(summ):
        return {k: v for k, v in (summ or {}).items() if not isinstance(v, (list, dict))}

    summ_cache, summ_lock = {}, threading.Lock()
    summ_sweep = collections.Counter()               # per root: where the slow re-check of idle jobs is
    SUMM_ACTIVE = ("running", "queued", "waiting")
    SUMM_RECENT_S, SUMM_SWEEP, SUMM_RECHECK_S = 120.0, 4, 1.0
    SUMM_PARALLEL_FROM = 16                         # (_summaries: this many files to look at -> the pool's threads)

    def _summaries(root, rows, sweep: bool = True) -> dict:
        """{job id: summary.json} of the catalog rows. The job list is polled every few seconds and a stat() of every
        summary took ~150 ms of 180 per call on a project of 98 jobs on a Windows drive (re-reading them all, ~2 s):
        a job's file is looked at again only when its catalog row changed (`updated`: Project.write_summary and every
        status change bump it), it is running / queued / waiting or changed in the last SUMM_RECENT_S seconds;
        SUMM_SWEEP other jobs per call are re-checked in turn (a file written some other way: seen within a few
        minutes; sweep=False: a job page's call leaves that to the job list's polls). A file is read again only when its
        mtime changed, and looked at (stat) at most every SUMM_RECHECK_S while its row is unchanged: the polls of
        several tabs share one look (a stat per running job per call, beside busy request threads, took ~15 % of the job
        list's time)."""
        now, out = time.time(), {}
        idle = [int(r.id) for r in rows.itertuples() if r.status not in SUMM_ACTIVE]
        with summ_lock:
            k = summ_sweep[root]
            summ_sweep[root] = k + SUMM_SWEEP * sweep
        sweep = {idle[(k + i) % len(idle)] for i in range(min(SUMM_SWEEP, len(idle)))} if sweep else set()
        look = []                                   # (jid, name, updated, cached entry): a stat (and a read) each
        for r in rows.itertuples():
            jid, upd = int(r.id), float(r.updated)
            hit = summ_cache.get((root, jid))       # (name, updated, file key, summary, looked at, (row's updated, when))
            if hit is not None and hit[0] == r.name and hit[1] == upd and jid not in sweep and (
                    now - hit[4] < SUMM_RECHECK_S or r.status not in SUMM_ACTIVE and now - upd > SUMM_RECENT_S):
                out[jid] = hit[3]
            else:
                look.append((jid, r.name, upd, hit))

        def one(it):
            jid, name, upd, hit = it
            p = os.path.join(root, "jobs", name, "summary.json")
            try:                                     # (time, size and inode: every write replaces the file, so the
                s_ = os.stat(p)                      # inode tells two writes within one tick of the file system's
                m = (s_.st_mtime_ns, s_.st_size, s_.st_ino)     # clock apart - 1 - 2 s on some network and FAT
            except OSError:                          # drives; the first one's summary stayed for good)
                m = None
            if m is None:
                summ = {}
            elif hit is not None and hit[0] == name and hit[2] == m:
                summ = hit[3]
            else:
                try:
                    with open(p, encoding="utf-8") as f:
                        summ = json.load(f)
                except (OSError, ValueError):        # being written: the last good copy, or nothing; read again
                    old = hit[3] if hit is not None else {}
                    return jid, old, (name, -1.0, None, old, 0.0, (upd, now))
            return jid, summ, (name, upd, m, summ, now, (upd, now))
        # a project's first list (an open, a dashboard's restart) looks at every job: each stat and read waits on the disk
        # (~5 ms a job on a network file system: 0.9 s for 178 jobs), so many are looked at by threads at once
        got = list(_summary_pool().map(one, look)) if len(look) >= SUMM_PARALLEL_FROM else [one(it) for it in look]
        with summ_lock:                             # (the read-ahead thread and the handlers write it: an older look
            for jid, summ, ent in got:              # never replaces a newer one - a later catalog `updated`, or the same
                cur = summ_cache.get((root, jid))   # row looked at later)
                if cur is None or cur[0] != ent[0] or ent[5] >= cur[5]:
                    summ_cache[(root, jid)] = ent
                out[jid] = summ
        return out
    ctx._summaries = _summaries

    prog_cache, PROG_RECHECK_S = {}, 2.0
    RAIL_PROGRESS = ("MotionCtf", "Pick", "Extract", "DeepPick", "FilamentNet", "TemplateMatch", "Denoise")

    def _rail_progress(root, r, summ):
        """A running job's micrographs (or other steps) done so far, for the rail's line ("123 of 544 micrographs"):
        the loop in its progress.json (progress.Steps: the job process writes it every few seconds) - looked at (one
        stat) at most every PROG_RECHECK_S and read again only when it changed -, else its summary's progress
        (pipeline._refresh: movies_done / movies_to_do, a job in another job's process). Running jobs only."""
        key = (root, int(r.id))
        now, hit = time.time(), prog_cache.get(key)
        if hit is not None and now - hit[0] < PROG_RECHECK_S:
            d = hit[2]
        else:
            p = os.path.join(root, "jobs", r.name, "progress.json")
            try:
                m = os.stat(p).st_mtime_ns
            except OSError:
                m = None
            if m is None:
                d = None
            elif hit is not None and hit[1] == m:
                d = hit[2]
            else:
                try:
                    with open(p, encoding="utf-8") as f:
                        d = json.load(f)
                except (OSError, ValueError):
                    d = hit[2] if hit is not None else None
            prog_cache[key] = (now, m, d)
        out = None
        lp = (d or {}).get("loop") or {}
        if lp.get("n"):
            out = dict(i=int(lp.get("it") or 0), n=int(lp["n"]), label=str(lp.get("label") or ""))
            # the time left once the pace is known (progress.Steps: after a few steps and some seconds)
            if lp.get("left") is not None and out["i"] >= 2 and float(lp.get("elapsed") or 0) >= 20:
                out["left"] = round(float(lp["left"]))
        elif isinstance((summ or {}).get("progress"), dict) and summ["progress"].get("movies_to_do"):
            sp = summ["progress"]
            out = dict(i=int(sp.get("movies_done") or 0), n=int(sp["movies_to_do"]), label="micrographs")
            if sp.get("text"):                       # a live job: in the user's terms (pipeline.live_counts)
                out["text"] = str(sp["text"])
        if d and d.get("stage"):
            lab = dict((x[0], x[1]) for x in d.get("stages") or [] if len(x) >= 2).get(d["stage"])
            if lab:
                out = dict(out or {}, stage=str(lab))
        return out

    cat_conns, cat_lock = {}, threading.Lock()       # Project -> [read connection, lock, last use, prj, snapshot]
    CAT_IDLE_S = 30.0

    cat_reads = itertools.count(1)

    def _rows(prj):
        """prj.jobs() on a read connection kept open while the dashboard is in use (CAT_IDLE_S; one per Project, so a
        project made anew gets a new one): a new connection, its first read and its close took 50 - 80 ms on a
        Windows drive (9p), a read on an open one a few ms. WAL: every read sees what other processes committed. On
        any error the connection is dropped and a new one is used.
        The rows are one snapshot shared by every request, read again only when `PRAGMA data_version` says a commit
        was made since (by any connection: job processes, the queue, this dashboard's handlers - all write through
        connections of their own): with many jobs running and several tabs open every poll read the table under this
        connection's lock, ~30 % of the request threads' time waiting there (scripts/dashboard_load_bench.py). The
        PRAGMA itself is a few microseconds, so every call still sees every commit. Each caller gets its own copy."""
        from . import catalogdb
        with cat_lock:
            ent = cat_conns.get(id(prj))
            if ent is None or ent[3] is not prj:
                ent = cat_conns[id(prj)] = [None, threading.Lock(), 0.0, prj, None]
        with ent[1]:
            try:
                if ent[0] is None:                   # (read-only: nothing is ever written through it)
                    ent[0] = catalogdb.connect(prj.db_path, readonly=True, check_same_thread=False)
                    ent[4] = None                    # (data_version counts per connection)
                ent[2] = time.time()
                ver = ent[0].execute("PRAGMA data_version").fetchone()[0]
                if ent[4] is None or ent[4][0] != ver:     # (data_version, rows, which read: the job list's
                    ent[4] = (ver, prj.jobs(conn=ent[0]), next(cat_reads))     # answer is shared while it holds)
                rows = ent[4][1].copy()
                rows.attrs["snapshot"] = ent[4][2]
                if catalogdb.migration_pending(prj.db_path) or catalogdb.write_refusal(prj.root):   # a WAL catalog
                    # on a network file system waits for a moment with one connection to leave WAL; a repair waits for
                    # every holder of the file to close it: the reader is not kept open meanwhile
                    ent[0].close()
                    ent[0] = ent[4] = None
                return rows
            except Exception:                        # noqa: BLE001 - a fresh connection, as Project does
                if ent[0] is not None:
                    try:
                        ent[0].close()
                    except Exception:                # noqa: BLE001
                        pass
                    ent[0] = None
                ent[4] = None
                return prj.jobs()
    ctx._rows = _rows

    def _read_with(prj, fn):
        """fn(connection) on _rows' kept read connection (a page's extra small read opens none of its own)."""
        from . import catalogdb
        with cat_lock:
            ent = cat_conns.get(id(prj))
            if ent is None or ent[3] is not prj:
                ent = cat_conns[id(prj)] = [None, threading.Lock(), 0.0, prj, None]
        with ent[1]:
            try:
                if ent[0] is None:
                    ent[0] = catalogdb.connect(prj.db_path, readonly=True, check_same_thread=False)
                    ent[4] = None
                ent[2] = time.time()
                return fn(ent[0])
            except Exception:                        # noqa: BLE001 - a fresh connection next time
                if ent[0] is not None:
                    try:
                        ent[0].close()
                    except Exception:                # noqa: BLE001
                        pass
                ent[0] = ent[4] = None
                raise

    asleep = [False]
    OTHER_KEEP_S = 120.0                         # a project not open, asked for this recently, keeps its Project and caches
    ctx.OTHER_KEEP_S = OTHER_KEEP_S

    def _sleep():
        """Projects not served: their Project, caches and catalog connection go (every 5 s). Falling asleep (see
        SLEEP_AFTER_S): the served projects' caches go too, once - a hidden tab's poll (every 30 s) makes them again and
        they stay until the next sleep, so its polls stay cheap. The queue's own state is not touched."""
        mine = set(_served_roots())
        now = time.monotonic()
        with prj_lock:                               # (a project being opened, or asked for within OTHER_KEEP_S, stays)
            recent = {k for k, h in prj_cache.items() if now - h[2] < OTHER_KEEP_S} | \
                {k for k, lk in prj_making.items() if lk.locked()}
        keep = mine | recent
        if not asleep[0] and not _awake():
            asleep[0] = True
            keep = recent - mine                     # (the queue's own use keeps the served ones recent)
            st._log(f"[sleep] no page has asked anything for {SLEEP_AFTER_S:.0f} s: no previews, caches dropped "
                    "(the queue and a live session go on)")
        with summ_lock:
            for k in [k for k in summ_cache if k[0] not in keep]:
                summ_cache.pop(k, None)
        for k in [k for k in prog_cache if k[0] not in keep]:
            prog_cache.pop(k, None)
        for k in [k for k in ctx.values_cache if k[0] not in keep]:
            ctx.values_cache.pop(k, None)
        with ctx.listing_lock:
            for k in [k for k in ctx.listing_cache if k[0] not in keep]:
                ctx.listing_cache.pop(k, None)
        for k in [k for k in ctx.finals_cache if k not in keep]:
            ctx.finals_cache.pop(k, None)
        for k in [k for k in ctx.jobs_answer if k not in keep]:
            ctx.jobs_answer.pop(k, None)
        with prj_lock:                               # (other projects: made again when opened; the served ones stay)
            for k in [k for k in prj_cache if k not in mine and k not in keep]:
                prj_cache.pop(k, None)
        with cat_lock:
            ents = list(cat_conns.items())
        for k, ent in ents:
            if ent[3].root in keep:
                continue
            with ent[1]:
                if ent[0] is not None:
                    try:
                        ent[0].close()
                    except Exception:                # noqa: BLE001
                        pass
                ent[0] = ent[4] = None
            with cat_lock:
                cat_conns.pop(k, None)

    def _close_idle():
        while not end_loops.wait(5.0):
            if _awake():
                if asleep[0]:
                    asleep[0] = False
                    st._log("[sleep] woken by a request")
            try:
                _sleep()
            except Exception as e:                    # noqa: BLE001 - the loop must keep running
                st._log(f"[sleep] {type(e).__name__}: {e}")
            with cat_lock:
                ents = list(cat_conns.items())
            for k, ent in ents:
                with ent[1]:
                    if ent[0] is not None and time.time() - ent[2] > CAT_IDLE_S:
                        try:
                            ent[0].close()
                        except Exception:            # noqa: BLE001
                            pass
                        ent[0] = ent[4] = None
                with cat_lock:
                    if ent[0] is None and time.time() - ent[2] > CAT_IDLE_S and _project_alive(ent[3]) is False:
                        cat_conns.pop(k, None)

    def _project_alive(prj):
        with prj_lock:
            return any(h[1] is prj for h in prj_cache.values())

    def _background(target, name):
        """A loop of this dashboard: ends on end_loops, see stop_background; also stopped and waited for at the
        interpreter's exit (bgthreads: the previews loop makes pictures with torch, and a thread cut there aborts)."""
        from . import bgthreads
        loops.append(bgthreads.start(target, name=name, stop=lambda: (end_loops.set(), wake.set())))

    loops = []
    _background(_close_idle, "catalog-idle")
    if served:
        threading.Thread(target=_warm_imports, daemon=True, name="warm-imports").start()

    def _view(prj):
        """The project through one catalog read (jobinputs.Cached: job / lineage / ancestor lookups from memory, the
        summaries from _summaries): a page's handlers made a catalog query per lookup, ~40 ms each on a Windows
        drive (the Refine3D page's lineage of 19 jobs: 1 s)."""
        from .jobinputs import Cached
        rows = _rows(prj)
        return Cached(prj, _summaries(prj.root, rows, sweep=False), rows=rows)

    def _job(prj, ref):
        """prj.job(ref) from the catalog snapshot (_rows): the job page's polls (run log, live maps, the Log panel)
        each opened a connection of their own for it. prj.job's rules (number, "004", folder name or path, label: the
        newest); a job not in the snapshot (deleted) through prj.job."""
        from .project import Job
        if isinstance(ref, Job):
            ref = ref.id
        if isinstance(ref, str):
            ref = os.path.basename(ref.rstrip("/"))
            if ref.isdigit():
                ref = int(ref)
        rows = _rows(prj)
        if isinstance(ref, (int, np.integer)):
            hit = rows[rows["id"] == int(ref)]
        else:
            m = re.match(r"^(\d+)_", ref)
            hit = rows[(rows["name"] == ref) | (rows["label"] == ref) | (rows["id"] == (int(m.group(1)) if m else -1))]
        if not len(hit):
            return prj.job(ref)
        r = hit.iloc[-1]
        return Job(int(r["id"]), r["type"], r["name"], r["label"], json.loads(r["params"]), json.loads(r["inputs"]),
                   r["status"], prj.root)

    reap_at, reap_lock = {}, threading.Lock()        # root -> time.monotonic() of the last reap_stale
    REAP_S = 2.0

    def _reap(prj, wait: bool = False):
        """prj.reap_stale() (running jobs whose process died: failed) at most every REAP_S per project, by whichever
        thread comes first; the others go on without it. The job list and the queue's poll each reaped on every call -
        a catalog read and a /proc look per running job, per tab, every 4 s (with 20 jobs running and 16 tabs, ~15 % of
        the request threads' time). wait: the queue's pass, which must see crashed jobs before it places new ones."""
        if view_only or getattr(prj, "read_only", False):     # (a viewer marks no job failed: it writes nothing)
            return
        if not wait and time.monotonic() - reap_at.get(prj.root, -1e9) < REAP_S:
            return
        if not reap_lock.acquire(blocking=wait):
            return
        try:
            if not wait and time.monotonic() - reap_at.get(prj.root, -1e9) < REAP_S:
                return
            if not wait:                             # a poll: no row running in the shared snapshot (_rows: every
                try:                                 # commit seen) - nothing to reap, and no catalog connection and
                    if not (_rows(prj)["status"] == "running").any():     # read of every row with its params for it
                        reap_at[prj.root] = time.monotonic()
                        return
                except Exception:                    # noqa: BLE001 - the reap itself then
                    pass
            prj.reap_stale()
            reap_at[prj.root] = time.monotonic()
        finally:
            reap_lock.release()

    ctx._background, ctx.cat_conns, ctx.cat_lock, ctx._in_project = _background, cat_conns, cat_lock, _in_project
    ctx._job, ctx.loops, ctx.RAIL_PROGRESS, ctx._rail_progress = _job, loops, RAIL_PROGRESS, _rail_progress
    ctx._read_with, ctx._reap, ctx._small, ctx.SUMM_ACTIVE, ctx._view = _read_with, _reap, _small, SUMM_ACTIVE, _view
