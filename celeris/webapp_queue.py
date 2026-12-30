# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: the loops that run a project's work - the queue's passes over every served project (_scheduler, _queue_one,
_launch), the previews made ahead for the pages, the Live session's ticks, and their stop. Moved from webapp.py.
"""
from __future__ import annotations

import os
import threading
import time

from . import webapp_start

__all__ = ('FOUND_TTL_S', '_FOUND', '_FOUND_LOCK', '_scheduler_commands', 'add_live', 'add_queue')


_FOUND: dict = {}               # _scheduler_commands: PATH -> (time, found)
_FOUND_LOCK = threading.Lock()
FOUND_TTL_S = 600


def _scheduler_commands() -> dict:
    """{kind: {command: on PATH}} for the cluster kinds (sbatch, bsub, qsub ...). shutil.which over a WSL PATH (54
    /mnt/ folders on the Windows side) took 1.1 s, and every page asks /api/project/lanes: kept per PATH, looked up
    again on a thread after FOUND_TTL_S (a scheduler installed meanwhile shows on the next visit after that)."""
    import shutil
    from . import lanes
    path = os.environ.get("PATH", "")

    def look():
        f = {k: {c: shutil.which(c) is not None for c in lanes.kind_commands(k)} for k in lanes.KINDS}
        with _FOUND_LOCK:
            _FOUND[path] = (time.time(), f)
        return f
    with _FOUND_LOCK:
        have = _FOUND.get(path)
    if have is None:
        return look()
    if time.time() - have[0] > FOUND_TTL_S:
        with _FOUND_LOCK:
            _FOUND[path] = (time.time(), have[1])       # one refresh at a time
        threading.Thread(target=look, daemon=True, name="celeris-which").start()
    return have[1]


def add_queue(ctx):
    """The queue and the previews loop (create's closures before the move), at their old place in create."""
    app, _awake, _background, end_loops = ctx.app, ctx._awake, ctx._background, ctx.end_loops
    proj_state, _project, _reap, _runs = ctx.proj_state, ctx._project, ctx._reap, ctx._runs
    _served_roots, serving, SLEEP_AFTER_S, st = ctx._served_roots, ctx.serving, ctx.SLEEP_AFTER_S, ctx.st
    switch_cv, switch_lock, view_only, wake = ctx.switch_cv, ctx.switch_lock, ctx.view_only, ctx.wake

    # ------------------------------------------------------------------ the queue (scheduler.py)
    queue_pass, live_pass = threading.Lock(), threading.Lock()   # held during a pass of the queue / a live tick: an update's
                                                                 # restart must not cut one in two (a job just being started)

    def _kick():
        wake.set()
    ctx._kick = _kick

    def _launch(prj, j, gpus=None, device=None, kind="queue", hold=None, limit=None):
        """Start a queued job in its own process (scheduler.start; it takes over the GPU slots in hold) and wait for it
        on a thread of its own."""
        from .scheduler import process_log, start
        rec = dict(error=None, job=j)

        def work():
            try:
                from .oomguard import tree_rss
                peak, t_start = 0, time.monotonic()
                while True:                           # (its resident memory sampled: an out-of-memory kill's retry
                    try:                              # waits for this much to be free - livesession._oom_wait; every
                        code = proc.wait(timeout=1.0 if time.monotonic() - t_start < 60 else 5.0)   # second in its
                        break                         # first minute: a retry killed seconds in read 1.0 GB at 5 s)
                    except __import__("subprocess").TimeoutExpired:
                        peak = max(peak, tree_rss(proc.pid))
                try:
                    with open(process_log(prj.job(j.id)), errors="replace", encoding="utf-8") as fh:
                        tail = [x.rstrip() for x in fh.readlines()[-12:]   # (not the interpreter's shutdown noise:
                                if "resource_tracker" not in x and "warnings.warn(" not in x][-5:]   # leaked semaphores)
                except OSError:
                    tail = []
                if peak > 1e8:                            # (the peak its next run reserves: pipeline._chain_reserved)
                    try:
                        old_peak = float(prj.job(j.id).params.get("mem_peak_gb") or 0)
                        if peak / 1e9 > old_peak:
                            prj.update_params(prj.job(j.id), mem_peak_gb=round(peak / 1e9, 2))
                    except Exception:                     # noqa: BLE001
                        pass
                if code:                                  # (killed - out of memory, kill -9: its decode workers and
                    try:                                  # the decoded movies it left in /dev/shm go with it)
                        os.killpg(proc.pid, 9)
                    except (OSError, AttributeError):
                        pass
                    try:
                        from .movieio import sweep_shared
                        sweep_shared(pids=[proc.pid], log=st._log)
                    except Exception:                     # noqa: BLE001
                        pass
                took = None
                if prj.job(j.id).status == "running":     # a final status its process handed over (the catalog refused
                    from . import runstate                # it the write: runstate.hand_over) is written, as the reaper
                    took = runstate.take_over(prj, prj.job(j.id))     # does - not "failed" over a run that finished
                if took is None and prj.job(j.id).status == "running":     # died before recording how it ended
                    from .errorhelp import exit_hint
                    from .oomguard import explain
                    h = exit_hint(code)
                    oom = explain(code, prj.job(j.id).params.get("run_oom_kills"))   # (killed while memory ran out)
                    if oom and peak:                  # (never below an earlier kill's: a run killed sooner samples less)
                        old_peak = float(prj.job(j.id).params.get("oom_peak_gb") or 0)
                        prj.update_params(prj.job(j.id), oom_peak_gb=round(max(old_peak, peak / 1e9), 2))
                    try:                              # (only over a row still running: the reaper or a new run of
                        from .oomguard import process_end
                        prj.set_status(prj.job(j.id), "failed", dict(prj.summary_of(j), **({"hint": h} if h else {}),
                                       error=process_end(code, oom, prj.job(j.id).params.get("run_oom_kills"))
                                       + ": " + " | ".join(tail)),
                                       _when=("running",), _run_attempt=rec.get("attempt"))   # the job wrote its status
                    except ValueError:                # meanwhile; and only over this run's claim: a run started since -
                        pass                          # the reaper's failure, then Run again - keeps its row)
                if code and prj.job(j.id).status != "cancelled":
                    rec["error"] = f"exit code {code}"
            except Exception as e:                    # noqa: BLE001 - the scheduler must keep running
                st._log(f"[queue] {j.name}: {type(e).__name__}: {e}")
            finally:
                wake.set()                            # the next queued job
        s_ = serving.get(prj.root)
        proc = start(prj, j, auto_select=bool(s_ and s_.auto_select), gpus=gpus, device=device, hold=hold, limit=limit)
        try:                                      # (this run's claim: the watcher's "failed" is written over it only)
            rec["attempt"] = prj.job(j.id).params.get("run_attempt") or None
        except Exception:                         # noqa: BLE001
            pass
        try:                                      # a movie chain killed for memory runs again: the memory the Live
            from .scheduler import MOVIE_JOBS     # session held for it meanwhile goes back as it starts (its process
            if j.type in MOVIE_JOBS:              # reserves its own, and sizes itself around what others hold)
                from .livesession import release_chain_hold
                release_chain_hold(prj.root)
        except Exception:                         # noqa: BLE001 - the ledger never stops a start
            pass
        where = "on the CPU" if device == "cpu" else f"on GPU {','.join(map(str, gpus))}" if gpus else ""
        st._log(f"[{kind}] {j.name} started {where} (process {proc.pid})")
        rec["thread"] = threading.Thread(target=work, daemon=True, name=f"job-{j.id}")
        rec["thread"].start()
        _runs(prj.root)[j.name] = rec
        return rec["thread"]

    QUEUE_IDLE_S = 60.0                          # a project with no job queued, waiting or running: a full pass of the
                                                 # queue this often, or when its catalog files change, or when kicked

    def _catalog_stat(root):
        """The catalog's files as they stand (a commit changes the -wal file, or the file itself without WAL)."""
        out = []
        for f in ("project.db", "project.db-wal"):
            try:
                s_ = os.stat(os.path.join(root, f))
                out.append((s_.st_ino, s_.st_mtime_ns, s_.st_size))
            except OSError:
                out.append(None)
        return tuple(out)

    def _scheduler():
        """Runs the queued jobs of every served project, each on the GPUs it asks for (gpus setting) or, for "auto", on
        a free one; as many at once as there are free GPUs (or jobs_per_gpu per GPU when the GPU has memory to spare),
        counting every Celeris job of this machine through its ledger (gpulock.py, scheduler.claim_job: the projects of
        this dashboard share the GPUs as two dashboards' would). With no free GPU, a streaming Class2D still joins its
        running extraction and quick map jobs run on the CPU."""
        from .scheduler import QueueGpuList, forget_other_tickets
        try:
            gpu_list = QueueGpuList()           # nvidia-smi numbers (CELERIS_GPUS / this process's visible GPUs)
        except ValueError as e:                 # (a GPU list it cannot read: said in the log, nothing started)
            print(f"[queue] not started: {e}", flush=True)
            return
        n_gpus = gpu_list.gpus
        said = [""]
        idle = {}                               # root -> (catalog key, time) of its last full pass with no job queued,
        while not end_loops.is_set():           # waiting or running
            kicked = wake.wait(3.0)
            wake.clear()
            if end_loops.is_set():
                break
            queue_pass.acquire()
            try:
                try:                                # (nvidia-smi answering after a start without it: the list again
                    now = gpu_list.now()            # in its numbers, before any claim reads old places as GPUs)
                except ValueError as e:             # (the old places must not be read as nvidia-smi's numbers:
                    if str(e) != said[0]:           # nothing starts until it can; finally lets the pass go)
                        print(f"[queue] waiting: the GPU list could not be read again ({e})", flush=True)
                        said[0] = str(e)
                    continue
                if now != n_gpus:
                    print(f"[queue] nvidia-smi answers now: GPUs {now}", flush=True)
                    n_gpus = now
                roots = _served_roots()
                prjs = [p for p in (_project(r) for r in roots) if p is not None]
                forget_other_tickets(prjs)        # (a project no longer served: nothing here will start its jobs)
                for k in [k for k in idle if k not in roots]:
                    idle.pop(k, None)
                for prj in reversed(prjs):        # (the most recently opened first)
                    try:
                        _queue_one(prj, kicked, n_gpus, idle, prjs)
                    except Exception as e:        # noqa: BLE001 - the scheduler must keep running
                        st._log(f"[queue] {os.path.basename(prj.root)}: {type(e).__name__}: {e}")
                if st.job and not st.job.get("done"):  # the single-dataset 2D API holds the GPU
                    forget_other_tickets(None)
            except Exception as e:                    # noqa: BLE001 - the scheduler must keep running
                st._log(f"[queue] {type(e).__name__}: {e}")
            finally:
                queue_pass.release()

    def _launch_served(prj, j, hold=None, **kw):
        """_launch, only while the project is served and not leaving - looked at under switch_lock, the start itself
        (Popen, catalog writes) outside it with the project's `starting` count up: _leave marks it leaving and waits for
        the count to reach 0 before it gives the claim back, so a close / sweep is never followed by a start from a pass
        that began before (another dashboard may serve it then), and no open, close or scoped task waits behind the
        queue's starts. Not served: the GPU slots taken for it are given back, None."""
        with switch_lock:
            s_ = serving.get(prj.root)
            ok = s_ is not None and not s_.leaving
            if ok:
                s_.starting += 1
        if not ok:
            if hold is not None:
                hold.release()
            return None
        try:
            return _launch(prj, j, hold=hold, **kw)
        finally:
            with switch_cv:
                s_.starting -= 1
                switch_cv.notify_all()
    app.state.launch_served = _launch_served            # (tests)

    def _queue_one(prj, kicked, n_gpus, idle, prjs):
        """One pass of a served project's queue (_scheduler)."""
        root = prj.root
        key0 = _catalog_stat(root)
        last = idle.get(root)
        if not kicked and last is not None and time.monotonic() - last[1] < QUEUE_IDLE_S and last[0] == key0:
            return                                # nothing to start and nothing written since: no pass
        idle.pop(root, None)
        if ctx._catalog_note(root):                   # damaged, being repaired, or written from another machine:
            return                                # nothing is started (its jobs could not record themselves)
        s_ = serving.get(root)
        # One catalog connection for the pass's lookups (Project.batch), as the Live tick has: outside a batch each
        # prj.jobs() / prj.job() of reap_stale, tidy_tickets, gpus_in_use, ready_count and next_job opened its own
        # (summaries=False: a summary is read from its file each time - other threads write them meanwhile)
        # (50-120 ms each on a 9p drive) - 35 connections a pass with one job running and three queued, now 4.
        with prj.batch(summaries=False):
            _reap(prj, wait=True)                     # crashed "running" jobs: failed, not blocking the queue
            try:                                      # the audit trail's head kept outside the catalog now and then,
                from . import audit, integrity        # the checksums of new files by a low-priority process
                audit.anchor(prj, why="dashboard", force=False)
                integrity.maybe_start(prj)
            except Exception as e:                    # noqa: BLE001 - the queue must keep running
                st._log(f"[audit] {type(e).__name__}: {e}")
        try:                                      # cluster lanes: submit what is ready, follow what runs there
            from .cluster import poll as cluster_poll, submit_ready
            submit_ready(prj, log=st._log)
            cluster_poll(prj, log=st._log, auto_select=bool(s_ and s_.auto_select))
        except Exception as e:                    # noqa: BLE001 - the local queue must keep running
            st._log(f"[cluster] {type(e).__name__}: {e}")
        with prj.batch(summaries=False):
            _place(prj, s_, n_gpus, prjs, idle, key0)

    START_TRIES = 3                              # starts of one queued job that may fail before it is failed with
    start_failed: dict = {}                      # the reason; (root, job id) -> failed starts in a row
    start_parked: set = set()                    # ... and those that could not even be marked failed: not tried again

    def _start_failed(prj, j, e):
        """A queued job whose start raised before its process existed (its folder not writable, the worker
        environment's interpreter gone, no process to be had): scheduler.start put it back in the queue. Tried again
        on the next passes, then failed with the reason - it was taken again on every pass for ever, said nothing on
        its card, wrote two audit entries a pass, and no job behind it in the pass was started."""
        from .scheduler import _fail_queued
        key = (prj.root, j.id)
        st._log(f"[queue] {j.name}: not started: {type(e).__name__}: {e}")
        try:
            if prj.job(j.id).status != "queued":     # (another queue took it, or it was stopped meanwhile: no failure)
                start_failed.pop(key, None)
                return
        except Exception:                        # noqa: BLE001 - (not readable now: counted)
            pass
        start_failed[key] = start_failed.get(key, 0) + 1
        if start_failed[key] < START_TRIES:
            return
        start_failed.pop(key, None)
        why = dict(error=f"The job could not be started ({type(e).__name__}: {e}). Check that the project folder "
                         "is writable and has free space, then run the job again.")
        try:
            _fail_queued(prj, prj.job(j.id), why)
        except Exception as e2:                  # noqa: BLE001 - (its folder refuses the summary too): the status alone
            try:
                from . import audit
                from .project import _status_details
                with prj._db() as c:
                    audit._begin(c)
                    if c.execute("UPDATE jobs SET status='failed', updated=? WHERE id=? AND status='queued'",
                                 (time.time(), j.id)).rowcount == 1:
                        audit.append(c, "job.failed", j.id, _status_details(j, "queued", "failed", why),
                                     remote=prj.remote)
            except Exception as e3:              # noqa: BLE001 - left queued, not taken again by this dashboard
                start_parked.add(key)
                st._log(f"[queue] {j.name}: could not be marked failed ({e2!r}; {e3!r}): not tried again until the "
                        "dashboard restarts")

    def _place(prj, s_, n_gpus, prjs, idle, key0):
        """The local half of a queue pass: the queued jobs that can start now, started (inside _queue_one's batch)."""
        from .scheduler import (HOLD, cpu_only, can_ever_start, claim_job, gpus_in_use, machine_jobs_per_gpu, next_job,
                                ready_count, streaming, tidy_tickets)
        root = prj.root
        skip = {i for r, i in start_parked if r == root}     # jobs whose start failed in this pass (or for good)

        def launch(j, **kw):
            """_launch_served; False when the start itself failed (_start_failed: the pass goes on without it)."""
            try:
                r = _launch_served(prj, j, **kw)
            except Exception as e:               # noqa: BLE001 - one job's start never ends the pass for the others
                skip.add(j.id)
                _start_failed(prj, j, e)
                return False
            start_failed.pop((root, j.id), None)
            return r
        if st.job and not st.job.get("done"):      # the single-dataset 2D API holds the GPU
            return
        tidy_tickets(prj)
        per = machine_jobs_per_gpu(int(proj_state.get("jobs_per_gpu", 1)))
        placed = {}
        from . import gpulock
        others_ = [p for p in prjs if p.root != root] if gpulock.ledger() is None else []
        # (without the machine's ledger: the other served projects' running jobs count on their GPUs too)

        def claim(x):                             # (the job could run now: its slots, or it waits)
            p = claim_job(prj, x, n_gpus, others, per, also=others_)
            if p is not None:
                placed[x.id] = p
            return p is not None
        for _ in range(16):                       # as many queued jobs as there is room for
            with HOLD:                            # (not while the live session queues a movie chain)
                use = gpus_in_use(prj, n_gpus)
                others = max(0, ready_count(prj) - 1)       # jobs ready beside this one (not those still
                                                            # waiting for their inputs)
                j = next_job(prj, accept=lambda x: x.id not in skip and not cpu_only(x) and can_ever_start(x, use),
                             claim=claim, where="local")
                if j is None:
                    break
                p = placed.pop(j.id)
                if launch(j, gpus=p.gpus, hold=p.hold, limit=p.limit) is None:
                    return
        running = prj.jobs()
        if not running["status"].isin(("queued", "waiting", "running")).any():
            idle[root] = (key0, time.monotonic())     # (key0: a write during this pass is seen next)
        running = [prj.job(int(r.id)) for r in running[running["status"] == "running"].itertuples()]
        if running:                               # a streaming Class2D may join its running extraction
            s2 = None if any(streaming(x) for x in running) else next_job(prj, stream_only=True, where="local",
                                                                          claim=claim, accept=lambda x: x.id not in skip)
            if s2 is not None:
                p = placed.pop(s2.id)
                launch(s2, kind="stream", gpus=p.gpus if p.hold is not None else None, hold=p.hold, limit=p.limit)
        lt = s_.light if s_ is not None else None   # (nothing of this project may run: another's holds the GPUs)
        if s_ is not None and (lt is None or not lt.is_alive()):   # one quick map job at a time per project on the
            s3 = next_job(prj, light_only=True, where="local",                                        # CPU (LIGHT_JOBS)
                          accept=lambda x: x.id not in skip and not cpu_only(x))
            if s3 is not None:
                s_.light = launch(s3, device="cpu", kind="light") or None
        for _ in range(8):                        # jobs that never use a GPU (CPU_JOBS: a Select, a Curate, an
            s4 = next_job(prj, light_only=True, where="local",    # ImportMap fetching an EMDB entry) start
                          accept=lambda x: x.id not in skip and cpu_only(x))   # at once, none waiting for another
            if s4 is None:
                break
            if launch(s4, device="cpu", kind="cpu") is None:
                break

    app.state.queue_one = _queue_one                    # (tests)

    if not view_only:
        _background(_scheduler, "project-queue")

    def _previews():
        """The preview worker: micrograph previews (micview.warm) of the served projects a page looks at (a request
        shown to someone within SLEEP_AFTER_S), the most recently looked at first, as micrographs come in, so the live
        panel opens each at once; the jobs never wait for it."""
        from .micview import warm
        while not end_loops.wait(3.0):
            if not _awake():                          # (asleep: no page to show them; made when one asks again)
                continue
            now = time.monotonic()
            with switch_lock:
                looked = [s_.root for s_ in sorted(serving.values(), key=lambda x: -x.viewed)
                          if now - s_.viewed < SLEEP_AFTER_S]
            busy = False
            for root in looked:
                prj = _project(root)
                if prj is None:
                    continue
                try:
                    if warm(prj, budget_s=6.0):
                        busy = True
                        break
                    from .tomoview import warm as tomo_warm      # tilt previews and tomogram view volumes
                    if tomo_warm(prj, budget_s=6.0):
                        busy = True
                        break
                except Exception:                     # noqa: BLE001 - the worker must keep running
                    pass
            if not busy:
                end_loops.wait(5.0)

    if not view_only:
        _background(_previews, "previews")
    from . import tables as _tables                  # a page's one-micrograph reads of picks / particle tables: their
    _tables.SHARD_CACHE = max(_tables.SHARD_CACHE, 8)        # shard kept for the next micrograph (tables.SHARD_CACHE)

    ctx.live_pass, ctx.queue_pass = live_pass, queue_pass


def add_live(ctx):
    """The Live session's ticks, and the stop of every loop of this dashboard."""
    app, _background, end_loops, _kick, live_pass = ctx.app, ctx._background, ctx.end_loops, ctx._kick, ctx.live_pass
    live_wake, loops, proj_state, _project = ctx.live_wake, ctx.loops, ctx.proj_state, ctx._project
    _served_roots, serving, st, view_only, wake = ctx._served_roots, ctx.serving, ctx.st, ctx.view_only, ctx.wake

    live_said: dict = {}                         # project root -> the last error its tick logged

    def _live():
        """The live sessions' ticks (livesession.tick) of every served project with one: every 10 s while a stage runs;
        new jobs go to the queue."""
        from . import livesession
        while not end_loops.is_set():
            live_wake.wait(10.0)
            live_wake.clear()
            if end_loops.is_set():
                break
            live_pass.acquire()
            ticked = set()                       # (the projects this pass ticks: only their chains keep memory held)
            try:
                for root in reversed(_served_roots()):
                    held_as = root
                    try:
                        if root not in serving or not os.path.exists(os.path.join(root, "live.json")):
                            continue
                        prj = _project(root)
                        if prj is None or ctx._catalog_note(root):      # (a damaged catalog / another machine's: no ticks)
                            continue
                        ticked.add(held_as := prj.root)
                        # The ledger knows slot occupancy, but only the served
                        # catalogs know which waiting jobs have work ready.
                        also = [p for r in _served_roots() if r != root and (p := _project(r)) is not None]
                        did = livesession.tick(prj, log=st._log, also=also, per=int(proj_state.get("jobs_per_gpu", 1)))
                        many = len(serving) > 1
                        for t in did:
                            st._log(f"[live] {os.path.basename(root) + ': ' if many else ''}{t}")
                        if did:
                            _kick()
                    except Exception as e:            # noqa: BLE001 - the session must keep ticking
                        msg = f"[live] {type(e).__name__}: {e}"
                        if live_said.get(root) != msg:    # (once, not every 10 s: a damaged live.json stays so)
                            st._log(msg)
                        live_said[root] = msg
                        ticked.discard(held_as)
                    else:
                        live_said.pop(root, None)
                try:                             # a project closed, its session removed or its ticks failing: the
                    livesession.chain_holds_only(ticked)   # memory held for its movie chain goes back now
                except Exception:                # noqa: BLE001
                    pass
            finally:
                live_pass.release()

    if not view_only:
        _background(_live, "live-session")

    def _stop_loops(timeout):
        end_loops.set()
        wake.set()
        live_wake.set()
        end = time.monotonic() + timeout
        for th in loops:
            th.join(max(0.0, end - time.monotonic()))
    webapp_start._running.append(_stop_loops)
    app.state.stop_loops = _stop_loops          # (render.py ends its temporary server's loops alone)
