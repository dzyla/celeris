# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: the projects this dashboard serves - one Project per root, the served set (a project joins when a page
opens it and leaves when idle or closed), the project a call acts on (_prj), and the one catalog batch a request reads
through (_batched). Moved from webapp.create.
"""
from __future__ import annotations

import contextvars
import itertools
import json
import os
import socket
import threading
import time

from . import webapp_browse, webapp_start

__all__ = ('add_served',)


def add_served(ctx):
    """The served set and its functions (create's closures before the move), at their old place in create."""
    from . import users as _users
    from fastapi import HTTPException
    app, port, previous_dashboard, project_dir = ctx.app, ctx.port, ctx.previous_dashboard, ctx.project_dir
    restarted, served, st, view_only, workdir = ctx.restarted, ctx.served, ctx.st, ctx.view_only, ctx.workdir

    # ------------------------------------------------------------------ Celeris projects (jobs/, data/, project.db)
    # One dashboard serves several projects at once (`serving`: root -> _Served). Each tab keeps its own project (dash.js
    # sends it: X-Celeris-Project, ?project=), resolved per request (`req_root`, the middleware `which_project`); a
    # request naming none acts on the most recently opened one (`_default_root`: MCP / celeris.api clients over HTTP, old
    # pages, curl). A project joins when a page opens it (`_serve`: claimed first, as one open always was) and leaves when
    # no page has asked about it for PROJECT_KEEP_S and it has no queued / waiting / running job and no running Live
    # session (`_sweep_served`), or when closed (`/api/project/close`); the most recently opened one stays. The queue,
    # the Live ticks and the catalog's care run for every served project; previews only for those a page looks at.
    MAX_PROJECTS = max(1, int(os.environ.get("CELERIS_MAX_PROJECTS") or 8))
    PROJECT_KEEP_S = float(os.environ.get("CELERIS_PROJECT_KEEP_S") or 600)
    proj_state = dict(view_only=bool(view_only))  # dashboard-wide: view_only, jobs_per_gpu (this dashboard's own while
    if "jobs_per_gpu" in restarted:               # the GPU ledger is off: machine-wide otherwise)
        proj_state["jobs_per_gpu"] = int(restarted["jobs_per_gpu"])
    _auto0 = restarted.get("auto_select", False)  # (a bool from an older dashboard's restart: its one project's)

    class _Served:
        """A served project's own state: the jobs this process waits for (runs), the class gallery's auto Select,
        when a request last named it (asked) or showed it to someone (viewed: previews), its CPU light job, the queue's
        starts under way (starting) and whether it is leaving (no new start then: _launch_served / _leave)."""

        def __init__(self, root):
            self.root, self.runs, self.light = root, {}, None
            self.starting, self.leaving = 0, False
            self.auto_select = bool(_auto0.get(root, False) if isinstance(_auto0, dict) else _auto0)
            self.asked = self.viewed = time.monotonic()

    serving: dict = {}                            # root -> _Served (changed only under switch_lock)
    order: list = []                              # served roots, the most recently opened last
    gens: dict = {}                               # root -> generation: +1 when it joins or leaves and when a project
                                                  # made anew at its folder replaces its Project (_OpenScope)
    closed: dict = {}                             # root -> time closed by hand: a page's poll does not open it again
    _UNPINNED = object()                          # (req_root outside a request: _cur_root asks _default_root)
    req_root = contextvars.ContextVar("celeris_request_project", default=_UNPINNED)
    projects = webapp_browse.Projects(workdir)
    from . import dashboards
    served_host = socket.gethostname() if port else ""
    served_file = os.path.join(workdir, f"served-{dashboards._host_tag()}-{int(port)}.json") if port else ""
    start_roots, start_live = [], set()          # opened at the start, the most recent last; a live session's
    migrate_legacy = False
    if not view_only:                             # a restart brings back every served project with work (the state of an
        _cands = list(restarted.get("projects") or [])     # update's restart; this host and port's record: --replace, a crash)
        try:
            try:
                with open(served_file, encoding="utf-8") as fh:
                    _rec = json.load(fh)
            except FileNotFoundError:
                if not port:
                    raise
                with open(os.path.join(workdir, f"served-{int(port)}.json"), encoding="utf-8") as fh:
                    _rec = json.load(fh)
                if "host" not in _rec:
                    # An old recovery file can belong to another host on shared storage.
                    _prior = previous_dashboard if previous_dashboard is not None else dashboards.recovery_record(port)
                    _pid = int(_rec.get("pid") or 0)
                    _same_workdir = _prior.get("workdir") and (
                        os.path.normcase(os.path.realpath(_prior["workdir"])) == os.path.normcase(os.path.realpath(workdir)))
                    if (_pid <= 0 or _pid != int(_prior.get("pid") or 0) or not _same_workdir
                            or float(_rec.get("time") or 0) < float(_prior.get("time") or 0)):
                        _rec = {}
                elif _rec.get("host") != served_host:
                    _rec = {}
            _gone = webapp_start.REPLACED | {int(x) for x in (os.environ.get(webapp_start.REPLACED_ENV) or "").split(",") if x.isdigit()}
            if not _rec.get("clean") or int(_rec.get("pid") or 0) in _gone:     # (an unclean end, or --replace of it)
                _cands += [r for r in _rec.get("projects", []) if isinstance(r, str)]
                migrate_legacy = bool(_rec and "host" not in _rec)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        for r in _cands:
            r = os.path.abspath(r)
            if r not in start_roots and os.path.isfile(os.path.join(r, "project.db")):
                start_roots.append(r)
    if project_dir:
        r = os.path.abspath(project_dir)
        start_roots = [x for x in start_roots if x != r] + [r]
        if not view_only and os.path.isfile(os.path.join(r, "project.db")):     # (a viewer adds nothing to the
            projects.add(r)                                                      # user's project list)
    elif not view_only:                           # restarted during a live session: its project opens by itself, so
        last = projects.last_here()                     # the session goes on ticking without a page open
        try:
            with open(os.path.join(last, "live.json"), encoding="utf-8") as fh:
                from . import catalogdb
                if any(s.get("state") == "running" for s in json.load(fh).get("stages", {}).values()) and \
                        not catalogdb.other_dashboard(last) and os.path.abspath(last) not in start_roots:
                    start_roots.append(os.path.abspath(last))     # (not when another dashboard serves it)
                    start_live.add(os.path.abspath(last))
                    print(f"[live] the live session of {last} goes on")
        except (OSError, ValueError, TypeError):
            pass

    # asleep: no page has asked anything for SLEEP_AFTER_S (a hidden tab's polls do not count: dash.js sends
    # X-Celeris-Hidden). Asleep, the dashboard does no work for its pages - no previews made (micview / tomoview warm),
    # its caches of the project's rows, summaries, listings and values dropped, its catalog connection closed - while
    # the queue, the cluster lanes, a live session's ticks and an update's restart go on as before. The first request
    # wakes it. (A dashboard left open on a 1,527-job project with nobody looking used 12 % of a core, mostly previews;
    # asleep 2 %: several dashboards on one workstation each did this.)
    SLEEP_AFTER_S = float(os.environ.get("CELERIS_WEB_SLEEP_S") or 300)
    seen = [time.monotonic()]                    # the last request of a page (or an API client) shown to someone

    def _viewed():
        seen[0] = time.monotonic()

    def _awake() -> bool:
        return time.monotonic() - seen[0] < SLEEP_AFTER_S
    app.state.awake = _awake

    switch_lock = threading.Lock()                       # a change of the served set and its catalog claims, as one
    switch_cv = threading.Condition(switch_lock)         # (a leaving project waits on it for its starts under way)
    prj_cache, prj_lock = {}, threading.Lock()
    prj_making, prj_checked = {}, set()
    prj_made = itertools.count(1)          # root -> lock of the one making its Project; (root, inode) checked

    def _project(root, fresh: bool = False):
        """The Project of a root, made once (Project() runs the catalog's schema script and makes folders: the page
        polls several calls every few seconds). Made again when project.db is another file (a project made anew
        there); None without one. A Project holds only its root and opens a connection per query, so threads share
        it. fresh: project.db looked at now (not the one-second shortcut: _OpenScope's identity)."""
        root = os.path.abspath(root)
        with prj_lock:
            hit = prj_cache.get(root)
        if hit is not None and not fresh and time.monotonic() - hit[2] < 1.0:   # (looked at in the last second: every request
            return hit[1]                                            # of every tab asks)
        try:
            st_ = os.stat(os.path.join(root, "project.db"))
        except OSError:
            return None
        ino = st_.st_ino
        if not st_.st_size and _catalog_gone(root):   # (a 0-byte stub without jobs/ - an older version's, in a deleted
            return None                               # project's folder - is no project: never made into an empty one)
        if hit is not None and hit[0] == ino:
            with prj_lock:
                prj_cache[root] = (ino, hit[1], time.monotonic())
            return hit[1]
        with prj_lock:
            making = prj_making.setdefault(root, threading.Lock())
        with making:                                 # one maker per root: the others wait for it, then take it from the
            with prj_lock:                           # cache (23 opens of one project each made it again, and each
                hit = prj_cache.get(root)            # waited for the others' catalog writes: 54 - 125 s)
            if hit is not None and hit[0] == ino:
                return hit[1]
            prj = _make_project(root)
            prj.made_n = next(prj_made)              # (which Project of the folder: studio_api's task keys)
            if not view_only:                        # a group-shared project: what this dashboard writes stays
                _users.apply_umask(root)             # group-writable (umask 002; users.py)
            with prj_lock:
                if hit is not None:                  # another project at this folder: a new generation (tasks of the
                    gens[root] = gens.get(root, 0) + 1     # old one are not joined, _OpenScope)
                prj_cache[root] = (ino, prj, time.monotonic())
        _after_open(prj, ino)
        return prj

    def _make_project(root):
        """Project(root) without the map catalog's sync (on a thread after: _after_open). Its catalog's quick_check
        first, once per file (a damaged one is recorded, then opens read-only and the page shows the repair banner:
        nothing is written into it meanwhile)."""
        from . import catalogdb, webtasks
        from .project import Project
        webtasks.say("checking the project's catalog")
        if not view_only:                            # (a viewer records nothing in the project, a damaged catalog neither)
            catalogdb.check_on_open(root)
        webtasks.say("reading the project's catalog")
        return Project(root, sync_maps=False, read_only=bool(view_only))     # (a viewer: nothing written into it)

    def _after_open(prj, ino):
        """Once per catalog file, on a thread: the jobs' summaries read into the job list's cache (a dashboard's start
        serves its projects: each is ready for its first click), and, on a thread of its own, the map catalog's sync (mapcatalog.sync: on a
        first open every finished job's map headers are read - minutes on a busy disk, inside the open before; every
        map list syncs it too)."""
        key = (prj.root, ino)
        with prj_lock:
            if key in prj_checked:
                return
            prj_checked.add(key)

        def ahead():
            try:                                      # every job's summary read once now (threads: _summaries), not
                ctx._summaries(prj.root, ctx._rows(prj), sweep=False)     # by the first click on the project (0.9 s for 178
            except Exception:                         # noqa: BLE001 - jobs on a network disk) - the list reads them
                pass                                  # then

        def work():
            from . import catalogdb, mapcatalog
            try:
                if not prj.remote and not catalogdb.migration_pending(prj.db_path) and \
                        not catalogdb.write_refusal(prj.root) and not catalogdb.damaged(prj.root):
                    mapcatalog.sync(prj)
            except Exception as e:                    # noqa: BLE001 - the next open, or a map list, does it again
                st._log(f"[open] {prj.root}: {type(e).__name__}: {e}")
        if not view_only:                             # (a viewer shows no job list; the read-ahead's kept catalog
            # connection put project.db-wal / -shm into the project folder of a view-only server for CAT_IDLE_S; nor
            # does it list maps - view_api resolves map files by job - so it writes no map rows either)
            threading.Thread(target=ahead, daemon=True, name="project-summaries").start()   # (apart: the sync waits
            threading.Thread(target=work, daemon=True, name="project-opened").start()       # for no read-ahead)

    def _default_root():
        """The project of a request that names none: the most recently opened one (None: none served). No lock (the
        middlewares call it on the event loop, and a claim may hold switch_lock on a slow disk): a list read."""
        try:
            return order[-1]
        except IndexError:
            return None

    def _cur_root():
        """The request's project (which_project: the one its page shows), else the most recently opened one."""
        v = req_root.get()
        return _default_root() if v is _UNPINNED else v

    def _served_roots() -> list:
        """The served roots, the most recently opened last (a copy: no lock, as _default_root)."""
        return list(order)

    def _prj(root=None):
        """The request's project (root: another one, served now through _serve and made the most recent). A read never
        changes the served set. Inside a scoped task (webtasks.endpoint scope=_scope): the project the task was checked
        against, never looked up again."""
        if root is None:
            from . import webtasks
            b = webtasks.bound.get()
            if b is not None:
                return b
            webtasks.check_lookup()                  # (tests: a scoped task's own thread must be given its project)
            r = _cur_root()
            if r and r not in serving:                # (closed since the request was checked)
                raise HTTPException(409, f"{r} is not open in this dashboard any more: open it again")
        else:
            r = os.path.abspath(root)
        prj = _project(r) if r else None
        if prj is None:
            raise HTTPException(404, "no Celeris project open (start with --project DIR, or open one)")
        if root:
            _require_served(prj.root, _serve(prj.root, recent=True))
        return prj

    def _require_served(root, st_):
        if st_ == "taken":
            raise HTTPException(409, f"{root} is served by another dashboard on this computer")
        if st_ == "full":
            raise HTTPException(409, _full_text())
        if st_.startswith("failed"):
            raise HTTPException(503, f"{root} could not be claimed for this dashboard ({st_[8:]})")

    def _full_text():
        return (f"This dashboard serves {MAX_PROJECTS} projects at once already (the most it serves: "
                "CELERIS_MAX_PROJECTS). Close one of them first (the project list in the page's header).")

    open_n = itertools.count(1)                    # opens in the order asked (an older open ending later is not the
    opened_at: dict = {}                           # most recent: root -> its newest open's number)
    asked_at: dict = {}                            # root -> the newest number of an open that joined one running
    #                                                (project_open's _joined_open: placed by it, not by the first's)
    asked_lock = threading.Lock()                  # (asked_at's own: a joining request never waits for switch_lock,
    asked_waiting: set = set()                     # which a claim holds up to CLAIM_WAIT_S; roots a thread applies)

    def _asked(root) -> int:
        with asked_lock:
            return asked_at.pop(root, 0)

    def _serve(root, recent: bool = False, seq: int | None = None, *, prepare=None) -> str:
        """A project joins the served set: under switch_lock, claimed first (this dashboard recorded as the project's,
        catalogdb.claim) and served only once the claim is this dashboard's - another dashboard of this machine that
        claimed it first wins ("taken", nothing served). Blocks (callers on the event loop run it on a worker thread:
        `_serve_async`). recent: an explicit open - it becomes the most recent (the project of requests naming none) unless
        an open asked for after it (seq: its number, from open_n) has ended already. "ok" / "taken" / "full"
        (MAX_PROJECTS served, none of them idle) / "failed: why". A tutorial's prepare creates its project only once
        a slot is available, under the lock used to claim that slot."""
        from . import catalogdb
        root = os.path.abspath(root)
        if recent and seq is None:
            seq = next(open_n)

        def place():                                 # (under switch_lock)
            if recent:
                opened_at[root] = max(opened_at.get(root, 0), seq, _asked(root))
                order[:] = sorted(order, key=lambda r: opened_at.get(r, 0))    # (one step: lock-free readers)

        def reopen():
            if prepare is not None:
                prepare()
            closed.pop(root, None)
            place()
            return "ok"

        with switch_lock:
            if root in serving:
                return reopen()
        if len(serving) >= MAX_PROJECTS:              # (an idle one leaves first, if there is one)
            _sweep_served(force_idle=True)
        with switch_lock:
            if root in serving:                      # (joined meanwhile: another request's)
                return reopen()
            if len(serving) >= MAX_PROJECTS:
                return "full"
            if prepare is not None:
                prepare()
            if served and not view_only:
                try:                                     # (claimed now, atomically between the dashboards of this
                    ok, why = catalogdb.claim(root, ctx._catalog_url())     # machine; never served unclaimed)
                except Exception as e:                   # noqa: BLE001 - fail closed
                    ok, why = False, f"{type(e).__name__}: {e}"
                if not ok:
                    return "taken" if why == "taken" else f"failed: {why}"
            serving[root] = _Served(root)
            order.insert(0, root)                    # (a page's first call: the oldest; an open: placed by its number)
            place()
            gens[root] = gens.get(root, 0) + 1
            closed.pop(root, None)
            _note_served()
        st._log(f"[projects] serving {root}" + (f" ({len(serving)} projects)" if len(serving) > 1 else ""))
        return "ok"

    def _leave(root, why: str = "", if_asked_before: float | None = None) -> bool:
        """A project leaves the served set (its claim released: another dashboard may open it now). Under switch_lock.
        if_asked_before (the sweep): only if no request asked about it since that time and it is not the most recent
        one now - looked at again under the lock (an open or a page's call while the sweep weighed it keeps it)."""
        from . import catalogdb
        with switch_lock:
            if root not in serving:
                return False
            if if_asked_before is not None and (serving[root].asked > if_asked_before or order[-1] == root):
                return False
            s_ = serving[root]
            s_.leaving = True                        # (no new start: _launch_served; the ones under way end first)
            t_end = time.monotonic() + 60.0
            while s_.starting > 0 and time.monotonic() < t_end:
                switch_cv.wait(1.0)
            if root not in serving or serving[root] is not s_:
                return False
            if if_asked_before is not None and (s_.asked > if_asked_before or order[-1] == root):
                s_.leaving = False                   # (asked about, or opened, while its starts ended: it stays)
                return False
            serving.pop(root)
            order.remove(root)
            opened_at.pop(root, None)
            _asked(root)
            gens[root] = gens.get(root, 0) + 1
            if served and not view_only:
                try:
                    catalogdb.release(root)
                except Exception:                        # noqa: BLE001
                    pass
            _note_served()
        st._log(f"[projects] {root} closed" + (f" ({why})" if why else ""))
        return True

    def _note_served():
        """(under switch_lock) this dashboard's private record names the projects it serves (dashboards.others)."""
        if served:
            from . import dashboards
            dashboards.note_project(order[-1] if order else None, list(order))

    async def _serve_async(root):
        import anyio
        return await anyio.to_thread.run_sync(lambda: _serve(root))

    def _catalog_gone(root) -> bool:
        """The project at root is gone: no project.db (FileNotFoundError, not any OSError: a passing fault of a network
        mount - ENOTCONN, EIO - must not close a project with running jobs or a Live session) and no jobs/ folder either;
        or a 0-byte project.db without jobs/ (the stub an older version left in a deleted project's folder)."""
        db, jobs = os.path.join(root, "project.db"), os.path.join(root, "jobs")
        try:
            size = os.stat(db).st_size
        except FileNotFoundError:
            size = None
        except OSError:
            return False
        if size:
            return False
        try:
            os.stat(jobs)
            return False
        except FileNotFoundError:
            return True
        except OSError:
            return False

    gone_logged: set = set()

    def _project_or_none(root):
        """_project, None when the project cannot be opened now (its folder deleted or unreadable): a list of several
        projects answers for the others instead of failing as a whole."""
        if _catalog_gone(root):
            return None
        try:
            prj = _project(root)
            gone_logged.discard(root)
            return prj
        except Exception as e:                       # noqa: BLE001
            if root not in gone_logged:              # (once per root: the page polls)
                gone_logged.add(root)
                st._log(f"[projects] {root}: {type(e).__name__}: {e}")
            return None

    def _work_of(root) -> dict:
        """A project's queued, waiting, and running jobs and whether a Live session is running."""
        prj = _project_or_none(root)
        out = dict(running=0, queued=0, waiting=0, live=False)
        if prj is None:
            return out
        try:
            rows = ctx._rows(prj)
            for k in ("running", "queued", "waiting"):
                out[k] = int((rows["status"] == k).sum()) if len(rows) else 0
        except Exception:                            # noqa: BLE001 - not known: kept
            out["running"] = 1
        try:
            from .livesession import running_stages
            out["live"] = bool(running_stages(prj))
        except Exception:                            # noqa: BLE001
            pass
        return out

    def _runs(root) -> dict:
        """The jobs this process started for a served project and waits for (name -> record); a project not served: an
        empty one of its own (before: one dict shared by every such project and never emptied)."""
        s_ = serving.get(os.path.abspath(root)) if root else None
        return s_.runs if s_ is not None else {}

    def _busy(w) -> bool:
        return bool(w["running"] or w["queued"] or w["waiting"] or w["live"])

    def _has_work_to_keep(root) -> bool:
        """Keep projects with work, including tutorials whose workers are still preparing their first jobs."""
        from . import tutorial

        try:
            if tutorial.has_pending_work(root):
                return True
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return _busy(_work_of(root))

    def _sweep_served(force_idle: bool = False):
        """Idle projects no page has asked about for PROJECT_KEEP_S leave. The most recently opened one stays.
        When the set is full, force_idle lets the oldest idle project leave after OTHER_KEEP_S instead."""
        with switch_lock:                            # a project whose folder was moved or deleted under it leaves now
            roots_ = list(serving)                   # (the most recent too; looked at outside the lock: a stat on a
        gone = [r for r in roots_ if _catalog_gone(r)]    # stalled mount must not hold every project switch)
        for r in gone:
            _leave(r, "its catalog is gone: the folder was moved or deleted")
        now = time.monotonic()
        with switch_lock:
            cands = [(s.asked, r) for r, s in serving.items() if order and r != order[-1]]
        for asked, r in sorted(cands):
            if now - asked < (ctx.OTHER_KEEP_S if force_idle else PROJECT_KEEP_S):
                continue
            if _has_work_to_keep(r):
                continue
            if _leave(r, "no page asked about it and nothing of it runs or waits", if_asked_before=asked):
                if force_idle:
                    return

    def _batched(f):
        """A handler whose catalog reads share one connection (Project.batch, on the request's project): the Live
        page's polls opened one per query - 6 to 21 a request, ~60 ms each on a Windows drive through WSL."""
        import functools

        @functools.wraps(f)
        def g(*a, **k):
            r = _cur_root()
            prj = _project(r) if r else None
            if prj is None:
                return f(*a, **k)
            with prj.batch():
                return f(*a, **k)
        return g

    ctx._asked, ctx.asked_at, ctx.asked_lock, ctx.asked_waiting = _asked, asked_at, asked_lock, asked_waiting
    ctx._awake, ctx._batched, ctx._busy, ctx.closed, ctx._cur_root = _awake, _batched, _busy, closed, _cur_root
    ctx._default_root, ctx._full_text, ctx.gens = _default_root, _full_text, gens
    ctx._has_work_to_keep, ctx._leave, ctx.MAX_PROJECTS = _has_work_to_keep, _leave, MAX_PROJECTS
    ctx.migrate_legacy, ctx.open_n, ctx.opened_at, ctx.order = migrate_legacy, open_n, opened_at, order
    ctx._prj, ctx.prj_cache, ctx.prj_lock, ctx.prj_making = _prj, prj_cache, prj_lock, prj_making
    ctx.proj_state, ctx._project, ctx._project_or_none = proj_state, _project, _project_or_none
    ctx.projects, ctx.req_root, ctx._require_served, ctx._runs = projects, req_root, _require_served, _runs
    ctx._serve, ctx._serve_async, ctx.served_file, ctx.served_host = _serve, _serve_async, served_file, served_host
    ctx._served_roots, ctx.serving, ctx.SLEEP_AFTER_S = _served_roots, serving, SLEEP_AFTER_S
    ctx.start_live, ctx.start_roots, ctx._sweep_served = start_live, start_roots, _sweep_served
    ctx.switch_cv, ctx.switch_lock, ctx._UNPINNED, ctx._viewed = switch_cv, switch_lock, _UNPINNED, _viewed
    ctx._work_of = _work_of
