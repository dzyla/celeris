# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The session's jobs: made from a stage's settings, live or not, retried, memory and disk waits, their failures.
Part of the Live session (livesession/__init__.py)."""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import time

from ..jobrules import LIVE_BINNED
from ..project import Job, Project
from . import counts as _counts
from . import gpus as _gpus
from . import movies as _movies
from . import state as _state

__all__ = ("_budget", "_binned", "_busy", "_can_make", "_chain_down", "_chain_held", "CHAIN_NEED_GB", "_cluster_row", "_disk_full",
           "_disk_of", "_disk_wait", "_ended_at", "_ended_since", "_end_stamp", "mark_seen", "_failure_id", "_free_gb", "_gpu_oom", "_hold_chain", "release_chain_hold", "chain_holds_only", "in_session", "_is_live",
           "_keeps_running", "_like", "LIVE_MARGIN_GB", "LIVE_NEED_GB", "_local", "_login_lane", "_make",
           "_make_live", "_mem_down", "_need_gb", "OOM_RESET_S", "_oom_wait", "OOM_WAIT_S", "_pause_live",
           "pending_failures", "_queue", "release", "_retry", "_settings", "SETTLE_S", "_since", "_spec",
           "_starting_gb", "_transient", "TYPE_WORDS", "unstage", "_user_stopped", "MEM_HOLD_S", "_mem_held",
           "_mem_room", "MEM_TURN_S", "STAGE_WORDS", "_may_start", "_holds_gb", "_mem_back_done",)
# (the names this part owns: livesession/__init__.py forwards them)


def _local(j: Job) -> bool:
    from ..cluster import lane_of
    return lane_of(j) is None


def _cluster_row(project: Project, j: Job, js: dict, now: float) -> dict | None:
    """What a stage's job on a cluster lane does there, for its card: {lane, state, text} - queued (and why: the lane's
    daily limit, waiting for its inputs, about to be submitted), pending in the cluster's queue (its reason), running
    on node X since, when the node last took new work from the inbox, how often it went on past a time limit. None for
    a job on this machine or one that has ended."""
    from ..cluster import fed, inbox_state, lane_of
    lv = lane_of(j)
    if lv is None or j.status not in ("queued", "running"):
        return None
    P = j.params
    name = lv.get("name")
    out = dict(lane=name, state=j.status, continued=int(P.get("walltime_continued") or 0) or None)
    if j.status == "queued":
        wait = str(js.get("gpu_wait") or "")
        out["text"] = (f"queued for the cluster lane {name}: " + (wait if wait else "submitted as soon as its inputs "
                       "allow (one cluster job for the session)" if fed(j) else "submitted when its inputs have "
                       "finished"))
    else:
        since = float(P.get("run_started") or P.get("cluster_submitted") or 0)
        where = str(P.get("cluster_where") or "")
        st = str(P.get("cluster_state") or "")
        if st == "pending" or P.get("cluster_waiting"):
            out["text"] = f"waiting in the queue of the lane {name}" + (f": {where}" if where else "")
        else:
            out["text"] = (f"one cluster job on {name}" + (f", {where}" if where else "")
                           + (f", since {_counts._ago(now - since)} ago" if since else ""))
        out["since_s"] = since and now - since
        if fed(j):
            ib = inbox_state(project, j)
            if ib.get("acked") is not None:
                out["inbox_s"] = ib["acked"]
                out["merged"] = ib.get("merged")
                out["text"] += (f"; new work last delivered {_counts._ago(ib['acked'])} ago" if ib.get("merged") else
                                "; fed new work as it comes (none needed yet)")
            elif st != "pending":
                out["text"] += "; the node has not reported its catalog yet (starting)"
        live = js.get("live") or {}
        if live.get("next_at") or live.get("next_t"):
            out["next"] = dict(at=live.get("next_at"), in_s=live.get("next_t") and max(0.0, live["next_t"] - now))
    if out["continued"]:
        out["text"] += f" - went on past the cluster's time limit {out['continued']} time" + \
            ("s" if out["continued"] > 1 else "") + " (one new submission each)"
    return out


def _keeps_running(project: Project, j: Job) -> bool:
    """The job can run for the whole session as one job fed new work: on this machine, or on a cluster lane with
    live_long on (one long cluster job fed by the dashboard's inbox: cluster.feed)."""
    from ..cluster import long_lane
    return _local(j) or long_lane(project, j)


def _is_live(j: Job | None) -> bool:
    """A job that keeps running for the session (param live): it waits for new input instead of ending."""
    return j is not None and bool(j.params.get("live"))


def _make_live(project: Project, stage: str, j: Job, state: str = "running"):
    """A movie stage's job (MotionCtf / Pick / Extract on this machine) made live: it keeps running for the session,
    taking each new movie / micrograph as it lands (pipeline._live), instead of ending when it has caught up and being
    queued again. Not a ManualPick, nor a job on a cluster lane with live_long off (submitted again in batches
    instead: _cluster_wait); on a lane with it on the job is one long cluster job, fed by the inbox (cluster.feed)."""
    if stage not in _state.MOVIE_STAGES or j.type not in _state.LIVE_MOVIE:
        return
    if not _keeps_running(project, j):           # (a cluster lane's batches: binned all the same, one decision)
        if j.type == LIVE_BINNED and j.status == "queued":
            _binned(project, j, session=True)
        return
    want = dict(live=True, live_paused=state == "paused", **_gpus._share_params(project, j, "movies"))
    if j.params.get("live_snapshot"):
        want["live_snapshot"] = False
    if j.status not in ("running", "queued"):   # (to be started again: a fresh run)
        want.update(live_end=False, live_stop=False)
    if stage in ("pick", "extract"):
        want["follow"] = True
    if j.status not in ("running", "queued"):
        g = _gpus._chain_gpu(project, j)
        if g:
            want.update(gpus=g, live_gpus=True)
        elif j.params.get("live_gpus"):              # the session's own pin, nothing to share now: anywhere again
            want.update(gpus="auto", live_gpus=False)
    elif j.status == "queued" and not j.params.get("live_gpus") and not j.params.get("run_started"):
        g = _gpus._chain_gpu(project, j)                   # made queued for the session (an extra picker, the Extract of the
        if g:                                        # merged picks): beside the movie jobs, not on a card of its own -
            want.update(gpus=g, live_gpus=True)      # three movie processes on three cards left 2D none (CB1 replay)
    elif j.status == "queued" and j.params.get("live_gpus") and project.summary_of(j).get("gpu_wait"):
        try:                                         # pinned, and waiting for that GPU: anywhere when it has no room
            g = int(str(j.params.get("gpus")).split(",")[0])
        except (TypeError, ValueError):
            g = None
        if g is not None and ((j.params.get("jobs_per_gpu") or 3) < 3 or not _gpus._room(g, j.params.get("jobs_per_gpu"))):
            want.update(gpus="auto", live_gpus=False)
    upd = {k: v for k, v in want.items() if j.params.get(k) != v}
    if upd:
        project.set_params(j, **upd)
    if j.type == LIVE_BINNED and j.status == "queued":
        _binned(project, project.job(j.id), session=True)


def _budget(project: Project) -> dict:
    """{live_budget: the session's refinement budget} for a new Extract job's params (pipeline_jobs.live_box: there
    before the queue can start it, so its own process - which sees only its GPU - decides with it); {} unknown."""
    try:
        b = _gpus.refine_budget(project)
    except Exception:                                # noqa: BLE001 - nvidia-smi failing: decided by the job's own run
        b = None
    return {"live_budget": b} if b else {}


def _binned(project: Project, j: Job, session: bool = False) -> Job:
    """A session's queued Extract job at the box its refinements fit with padding (pipeline_jobs.live_box: binned
    when the full-size box would refine at pad 1); never stops the tick. session: the stage's job (_make_live)."""
    from ..pipeline_jobs import live_box
    try:
        return live_box(project, j, rename=True, session=session)
    except Exception as e:                           # noqa: BLE001 - the job's run decides again (pipeline._run)
        import logging
        logging.getLogger("celeris.live").warning("live box of %s: %s", j.name, e)
        return j


def in_session(project: Project, j: Job) -> bool:
    """j is the job of a stage that runs or is paused: the session still owns its live / share settings."""
    try:
        d = _state.load(project)
    except Exception:                               # noqa: BLE001 - no session, or an unreadable live.json: none
        return False
    from ..livequota import stage_job_ids          # (the stage's job, a pick stage's extra pickers and merge job)
    return j.id in stage_job_ids(project, d)


def release(project: Project, j: Job) -> dict:
    """A job the session made live, resumed while no running or paused stage has it (the stages stopped, the stage given
    another job): an ordinary job again - not live (it would wait for new movies for ever), without the session's GPU
    share (jobs_per_gpu 5 on one GPU capped a resumed MotionCtf at a fifth of the card: a 0.66 A/px movie's 4.39 GiB
    frame stack never fitted in 2.86 GiB) and without its GPU pin. The user's own jobs_per_gpu / gpus stay. Returns what
    changed. A stage run again makes its job live as before (_make_live at the tick)."""
    if in_session(project, j):
        return {}
    upd = {}
    if j.params.get("live"):
        upd["live"] = False
        if j.params.get("live_yield"):
            upd["live_yield"] = False
    if j.params.get("live_share"):
        upd.update(jobs_per_gpu=None, live_share=False)
    if j.params.get("live_gpus"):
        upd.update(gpus="auto", live_gpus=False)
    if j.params.get("live_session"):                 # (no longer under the session's GPU quota: livequota.py)
        upd["live_session"] = None
    if upd:
        project.set_params(j, **upd)
    return upd


def unstage(project: Project, j: Job) -> list:
    """A job finalized (finalize.py) stops being the job of the (stopped) stages that had it: the card asks for another
    job, and starting the stage again never queues a finished, final job for new movies. Returns those stages."""
    if not os.path.exists(_state.path(project)):
        return []
    with _state._locked(project):
        d = _state.load(project)
        out = [k for k, s in d["stages"].items() if s.get("job") == j.id]
        for k in out:
            d["stages"][k]["job"] = None
            _state.event(d, f"{_state.NAMES.get(k, k)}: {j.name} was finalized with what it had done - choose a job for the stage")
        if out:
            _state.save(project, d)
    return out


def _pause_live(project: Project, j: Job, paused: bool):
    """A live job paused (it takes nothing new; it goes on where it was when ▶ clears it) or going on."""
    if _is_live(j) and bool(j.params.get("live_paused")) != paused:
        project.set_params(j, live_paused=paused)


def _settings(spec, template: Job | None, overrides: dict | None):
    """The settings of a new job: the template job's, with the stage's settings option on top."""
    from dataclasses import asdict
    from ..jobspec import coerce, settings_of, when_reset
    base = asdict(settings_of(template, spec.settings)) if template is not None else {}
    want = coerce(spec.settings, dict(overrides or {}))
    if template is None:
        return want
    return when_reset(spec.type, spec.settings, dict(base, **want), keep=want)   # (what does nothing in the new mode)


def _spec(type_: str):
    """A job type's spec, particle or movie job (Extract is a movie job: moviejobs.movie_registry)."""
    from ..jobs import registry
    from ..moviejobs import movie_registry
    return registry().get(type_) or movie_registry()[type_]


def _login_lane(project):
    """The first automatic GPU job may use a compatible long lane on a GPU-less login node."""
    from .. import cluster, lanes, scheduler
    name = lanes.default_lane(project)
    if not name or scheduler.queue_gpus():
        return None
    try:
        lane = lanes.job_lane(project, name)
        if lanes.resolved(project, lane)["gpus"] > 0 and cluster.long_lane(project, lane) and not cluster.lane_code_problem(project, lane):
            return lane
    except lanes.LaneError:
        pass  # not usable by this account
    return None


def _make(project: Project, type_: str, template: Job | None, overrides: dict | None, /, lane=None, params=None,
          **inputs) -> Job:
    """A new job of this type, queued: the template job's settings (if any) with the stage's settings on top; its
    inputs exactly these (an input left out is not taken from the template); where the template job ran (its lane),
    else on the stage's lane option. params: session numbers kept with the job, there before it can start. The first
    four are positional only: an input may be named template (TemplateMatch's map job)."""
    from ..scheduler import queue_job
    spec = _spec(type_)
    if lane == "" and template is None and _movies._cluster_forms():   # automatic: a GPU-less host may use a GPU long lane
        lane = _login_lane(project)
    lane = (template.params.get("lane") if template is not None else None) or lane or None
    if template is not None and template.params.get("gpu_busy_ok"):   # the user's "GPU in use by another program" on
        params = dict(params or {}, gpu_busy_ok=True)                  # the job it follows (a rerun keeps it too)
    return queue_job(project, type_, {k: v for k, v in inputs.items() if v is not None},
                     _settings(spec, template, overrides), lane=lane, params=params)


def _can_make(project: Project, type_: str, template: Job | None, overrides: dict | None, lane=None):
    """Raises what _make would raise over its settings or lane - asked before a job is made for its input: a lane
    removed made a new selection (or a full re-extraction) at every tick, and then no 2D round or refinement."""
    from ..cluster import check_queueable
    want = _settings(_spec(type_), template, overrides)
    check_queueable(project, type_, (template.params.get("lane") if template is not None else None) or lane or None, want)


def _like(project: Project, template: Job, **inputs) -> Job:
    """A new job of the template's type, settings, lane and (those not given) inputs, queued."""
    spec = _spec(template.type)
    ins = {i.name: inputs.get(i.name, template.params.get(i.name)) for i in spec.inputs}
    return _make(project, template.type, template, None, **ins)


def _busy(j: Job | None) -> bool:
    return j is not None and j.status in ("queued", "running", "waiting")


def _user_stopped(project: Project, j: Job, s: dict) -> bool:
    """The stage's job was stopped by the user on its own page since it became the stage's job and since the stage was
    last started: not by the session (a job it replaced: live_replaced; the stage stopped), not with its chain's other
    job. The time is the stop's own (run_finished): the catalog row's `updated` moves with every parameter written, so
    a job stopped before it was chosen for the stage would read as stopped just now ("stopped on its page - the stage
    is paused" a second after the user chose it)."""
    if j.status != "cancelled" or s.get("state") != "running" or j.params.get("live_replaced") or \
            j.params.get("live_yield") or j.params.get("live_regate") or j.params.get("live_restart"):
        return False
    err = str(project.summary_of(j).get("error", ""))
    if j.params.get("run_device") == "cluster" and j.params.get("cluster_state") == "cancelled" and \
            j.params.get("cluster_error"):    # stopped here on a cluster lane: the stop's reason as this machine kept
        err = str(j.params["cluster_error"])  # it (cluster.stop). summary.json is shared with the node, whose runner,
        # ended by the cancel, wrote its own error there ("the node runner was sent SIGTERM") - after the stop's on a
        # busy node, and the job read as not stopped by the user: submitted again at once instead of the stage paused
        # (tests/test_live_cluster.py test_a_node_lost_costs_one_submission, on a loaded machine)
    if "stopped with" in err or not (err.startswith("stopped by the user") or err == "cancelled"):
        return False
    return _ended_since(project, j, s)


def _ended_at(project: Project, j: Job) -> float:
    """When a job ended (failed, stopped): run_finished; one that never ran: ended_at (Project.set_status), else - a
    job ended by older code - its catalog row's time, which every parameter written since moves."""
    when = j.params.get("run_finished") or j.params.get("ended_at")
    if when is None:
        rows = project.jobs()
        row = rows[rows["id"] == j.id]
        when = float(row["updated"].iloc[0]) if len(row) else 0.0
    return float(when)


def _since(s: dict) -> float:
    """The last time the user started the stage (▶) or chose its job: what ended before was seen by them."""
    return max(float(s.get("resumed") or 0), float(s.get("assigned") or 0))


def _end_stamp(j: Job | None):
    """The stamp of a job's last end (run_finished; ended_at for one that never ran), None while it has none."""
    if j is None:
        return None
    v = j.params.get("run_finished") or j.params.get("ended_at")
    return None if v is None else float(v)


def mark_seen(s: dict, j: Job | None) -> None:
    """With ▶ or the choice of the stage's job (resumed / assigned): the end of that job as it stands now, the one the
    user has seen (seen_end = [job id, its end stamp or None]). _ended_since compares the job's end with it."""
    if j is None:
        s.pop("seen_end", None)
    else:
        s["seen_end"] = [int(j.id), _end_stamp(j)]
    s["plays"] = int(s.get("plays") or 0) + 1   # (the user's presses, counted: a tick that read the stage before
    #                                            one does not write over it - _Tick.flush; times alone could tie)


def _ended_since(project: Project, j: Job, s: dict) -> bool:
    """The job ended after the stage's last ▶ / choice of its job. For the job the stage had then (seen_end), by its
    end: another end than the one recorded is a later one, whatever the wall clock did meanwhile - WSL steps it back
    1.4 - 2.1 s about every 30 s, and a failure a moment after ▶ was stamped before it: read as seen by the user, it
    was not started again (the stage waited, its chain counted as not down). Other jobs (made since, or a picker
    beside the stage's job): by the times."""
    seen = s.get("seen_end")
    if isinstance(seen, (list, tuple)) and len(seen) == 2 and seen[0] is not None and int(seen[0]) == j.id:
        now = _end_stamp(j)
        if now is not None:
            return seen[1] is None or now != float(seen[1])
        # no end stamp (a cluster run's end read from its node, written straight into the catalog): by the times
    return _ended_at(project, j) > _since(s)


def _gpu_oom(err) -> bool:
    """A job's error is a GPU out-of-memory error (PyTorch's "CUDA out of memory" / OutOfMemoryError), not a kill for
    host memory (oomguard.killed_for_memory)."""
    e = str(err or "").lower()
    return any(w in e for w in ("cuda out of memory", "outofmemoryerror", "hip out of memory", "alloc_failed",
                                "out_of_device_memory"))


def _transient(err) -> bool:
    e = str(err or "").lower()
    return any(w in e for w in _state.TRANSIENT)


def _disk_full(err) -> bool:
    e = str(err or "").lower()
    return any(w in e for w in _state.DISK_FULL)


def _disk_of(project: Project, err: str) -> tuple[str, float | None]:
    """The disk a full-disk error names (the path in "[Errno 28] ...: '<path>'", else the project's) and its free GB."""
    m = re.search(r"""(?:space left on device|quota exceeded)[^'"]*['"]([^'"]+)['"]""", err, re.I)
    p = m.group(1) if m else project.root
    while p and not os.path.exists(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    try:
        return p, shutil.disk_usage(p or project.root).free / 1e9
    except OSError:
        return p, None


def _disk_wait(t, k: str, j: Job, err: str) -> bool:
    """A job that failed on a full disk: True (not started again now) while its disk has less than DISK_RESUME_GB free,
    the card saying so; once it has, the stage goes on by itself and the failure is not counted."""
    where, free = _disk_of(t.p, err)
    s = t.st[k]
    head = f"{j.name} stopped: the disk is full"
    was = str(s.get("gave_up") or "").startswith(head)
    if free is not None and free < _state.DISK_RESUME_GB:
        msg = (f"{head} ({free:.1f} GB free at {where}) - free space there (Project > Disk space); the stage goes on "
               f"by itself once {_state.DISK_RESUME_GB:g} GB are free")
        if s.get("gave_up") != msg:
            t.set(k, gave_up=msg)
            if not was:
                t.note(f"{_state.NAMES[k]}: {j.name} stopped - the disk is full ({free:.1f} GB free)")
        return True
    now, (t0, n) = time.time(), tuple(s.get("disk_resumed") or (0.0, 0))
    # Rechecking the same failure while another resource is unavailable costs no retry.
    failure = [j.id, j.params.get("run_started"), j.params.get("run_finished")]
    if s.get("disk_failure") != failure:
        n = n + 1 if now - float(t0) < _state.DISK_REFAIL_S else 1      # (failed on the disk again soon after it went on)
    if n > _state.MAX_RETRIES:
        t.give_up(k, j)
        msg = (f"{head} again {n - 1} times after it went on with {_state.DISK_RESUME_GB:g} GB free - it needs more: free "
               f"more space at {where}, then ▶")
        if s.get("gave_up") != msg:
            t.set(k, gave_up=msg)
            t.note(f"{_state.NAMES[k]}: {j.name} - the disk filled up again {n - 1} times: not started again")
        return True
    if s.get("disk_failure") != failure:
        t.set(k, disk_resumed=[now, n], disk_failure=failure)
    if was:
        t.set(k, gave_up=None)
        t.note(f"{_state.NAMES[k]}: disk space again ({'?' if free is None else f'{free:.0f}'} GB free) - {j.name} goes on")
    return False


OOM_WAIT_S = 60.0                               # the movie chain killed for memory, memory still short: started again
                                                # after this long x 2^(kill - 1), at most 4 min (1, 2, 4 min)
OOM_RESET_S = 900.0                             # kills this long apart count afresh (the wait starts at 1 min again)
LIVE_NEED_GB = {"Class2D": 2.5, "InitialModel": 2.5, "Reconstruct": 3.0, "Refine3D": 3.5}
LIVE_MARGIN_GB = 1.0                            # free beyond that: page cache being written, the kernel's own, the
# estimates' error (replay 13: 2D started with 3.0 GB free beside the chain's 6.1 GB reservation; the
# chain's remakes after its gain re-estimate took it to 6.5 GB and the kernel killed both with 9.9 GB anon + shmem
# and 0.6 GB of page cache in the 10.7 GB limit)
# host memory a new 2D / ab initio / refinement process of the session needs at least before Live starts it (its runtime,
# GPU context and working arrays: 2.0 - 2.5 GB seen, and the smallest store; a store sizes itself to what is free
# beyond that - hostmem). Replay 10
# (a 10 GB limit): processes of 2D 2.2 GB, ab initio 2.0 GB, refinements 3.8 / 7.0 GB beside the movie
# chain's 6.3 GB and the dashboard's 1.1 GB - every start beside them was a kill, the chain's 17 times


def _chain_down(t) -> str | None:
    """A movie stage's job killed for memory and not running again yet: new heavy downstream work (an ab initio job,
    a refinement or its next round, a new 2D job) waits for it - the chain goes first, and downstream jobs size their
    memory around its reservation once it runs (pipeline._chain_reserved). Jobs already running are left alone."""
    for k in _state.MOVIE_STAGES:
        s = t.st[k]
        oom, j = s.get("oom") or {}, t.job(k)
        if j is None or oom.get("job") != j.id or j.status not in ("failed", "queued"):
            continue
        if float(oom.get("at") or 0) != _ended_at(t.p, j):
            continue                             # (it ended again since that kill - by a signal, say: not for memory)
        gave = str(s.get("gave_up") or "")
        if s.get("state") != "running" or (gave and not gave.startswith(f"{j.name} was killed for lack of memory")):
            continue                             # (paused / stopped, or given up - "not started again": it does not
        return f"{j.name} ({_state.NAMES[k]}) was killed for lack of memory and runs again first"   # come back by itself,
    return None                                  # nothing waits for it, its memory is not held)


SETTLE_S = 120.0                                # a job of the session queued or started less than this long ago counts
                                                # what it will need against the free memory (_starting_gb): its
                                                # process starts, loads and reserves in the ledger meanwhile
CHAIN_NEED_GB = 6.0                             # the movie chain's need when pipeline.chain_peak_bytes cannot tell


def _need_gb(t, k: str, j: Job) -> float:
    """Host memory a stage's job is expected to need (GB): the movie chain its largest sampled peak (an out-of-memory
    kill's, x 1 - its retry runs smaller - or a finished run's x 1.1), else pipeline.chain_peak_bytes' estimate;
    others LIVE_NEED_GB."""
    if k in _state.MOVIE_STAGES:
        oom = t.st[k].get("oom") or {}
        seen = [float(oom.get("peak") or 0) if oom.get("job") == j.id else 0.0,
                1.1 * float(j.params.get("mem_peak_gb") or 0)]
        if max(seen) > 0:
            return max(seen)
        try:
            from ..pipeline import chain_peak_bytes
            return chain_peak_bytes(t.p, [j]) / 1e9
        except Exception:                        # noqa: BLE001 - an estimate
            return CHAIN_NEED_GB
    return LIVE_NEED_GB.get(j.type, 0.0)


def _starting_gb(t, own: str = "", skip: tuple = ()) -> float:
    """GB the session's jobs queued or started in the last SETTLE_S will still take (their need less what they hold),
    plus what this tick has let start (t.promised), but for `own`'s: replay 11 - 2D and ab initio
    started again in one tick on the same "4.9 GB free", the ab initio again 10 s after the chain, before either had
    loaded: killed together."""
    from .. import hostmem
    total, seen = 0.0, set()
    try:                                         # processes with a reservation in the host ledger: hostmem.available
        d = hostmem.folder()                     # counts it already (else the chain's 6 GB twice)
        reserved = {int(r["pid"]) for r in hostmem._records(d) if not r.get("_foreign")} if d else set()
    except Exception:                            # noqa: BLE001
        reserved = set()
    for k in _state.MOVIE_STAGES + ("class2d", "abinitio", "reconstruct", "refine"):
        j = t.job(k)
        if j is None or j.status not in ("queued", "running"):
            continue
        key = "chain" if k in _state.MOVIE_STAGES else j.type
        if key == own or key in t.promised or (k in skip and j.status == "queued"):
            continue                             # (skip: a queued job whose memory is not counted - _mem_held)
        pid = j.params.get("run_pid") if j.status == "running" else None
        if j.status == "running" and time.time() - float(j.params.get("run_started") or 0) > SETTLE_S:
            continue
        if key in seen or (pid and int(pid) in reserved):   # (the chain's stages: one process, counted once)
            continue
        seen.add(key)
        held = hostmem._resident(int(pid)) / 1e9 if pid else 0.0
        total += max(0.0, _need_gb(t, k, j) - held)
    return total + sum(v for k, v in t.promised.items() if k != own)


def _free_gb(t=None, own: str = "", skip: tuple = ()) -> float:
    """Host memory free to plan with (hostmem.available: the memory limit's when tighter, less what running jobs have
    reserved and not taken yet; less what jobs just started will still take: _starting_gb), GB; inf when it cannot
    be told."""
    from .. import hostmem
    try:
        free = hostmem.available() / 1e9
    except Exception:                            # noqa: BLE001
        return float("inf")
    if t is not None:
        try:
            free -= _starting_gb(t, own, skip)
        except Exception:                        # noqa: BLE001 - an estimate: never stops the session
            pass
    return free


def _mem_down(t, typ: str, skip: tuple = ()) -> str | None:
    """Why a new process of the session's 2D / ab initio / refinement (typ) is not started now, else None: the movie
    chain was killed for memory and runs again first (_chain_down), or less host memory is free than the process
    needs at least (LIVE_NEED_GB, beyond LIVE_MARGIN_GB) - it starts once a job has ended or the movie chain is done
    (a 10 GB limit: none of them beside the chain). A round of a running one needs no new process: its store sizes itself."""
    down = _chain_down(t)
    if down:
        return down
    need = LIVE_NEED_GB.get(typ)
    free = _free_gb(t, typ, skip)
    if not need or free >= need + LIVE_MARGIN_GB:
        if need:
            t.promised[typ] = need               # (what else starts in this tick plans without it)
        return None
    return (f"{max(0.0, free):.1f} GB of host memory free, a new {TYPE_WORDS.get(typ, typ)} process needs ~{need:g} GB "
            f"and {LIVE_MARGIN_GB:g} GB to spare - it starts once another job has ended or made room")


TYPE_WORDS = {"Class2D": "2D", "InitialModel": "ab initio", "Refine3D": "refinement"}

MEM_TURN_S = 180.0      # a continuous 2D / refinement waiting between rounds stops for the other stage's process that
#                         waits for host memory only once its own run has lasted this long: they take turns, each with
#                         a round, neither starved (24-movie replay in a 12 GB limit: the refinement waited 24 min for
#                         memory while 2D idled between rounds, and ran only after the collection)
MEM_HOLD_S = 120.0      # a job that made room in memory waits at most this long for the one it made room for to start
STAGE_WORDS = {"class2d": "2D classes", "refine": "Refine", "abinitio": "Ab initio"}


def _may_start(t, k: str) -> bool:
    """Stage k starts jobs by itself now (running, automatic or once) - act() without its live.json read."""
    s = t.st[k]
    return s["state"] == "running" and bool(s["auto"] or s.get("once"))


def _holds_gb(j: Job) -> float:
    """GB of host memory the process of a running job holds (its resident memory, else its host-ledger reservation)."""
    from .. import hostmem
    pid = j.params.get("run_pid")
    if not pid or j.params.get("run_host") != socket.gethostname():
        return 0.0
    try:
        held = hostmem._resident(int(pid))
        d = hostmem.folder()
        held = max(held, sum(float(r.get("bytes") or 0) for r in (hostmem._records(d) if d else ())
                             if int(r.get("pid") or 0) == int(pid)))
    except Exception:                            # noqa: BLE001 - (unknown: nothing counted, no stop for it)
        return 0.0
    return held / 1e9


def _mem_room(t, k: str, typ: str, down: str | None, holders: tuple = ("class2d",)) -> str:
    """Stage k's new process (typ) waits for host memory (down, from _mem_down): a holder stage's continuous job that
    runs on this machine, waits between rounds (2D: state waiting; a refinement: its last round handed over done),
    is not ending (live_end: it must finish) and has run for MEM_TURN_S stops (live_yield with live_yield_mem, as for
    the movie chain: _gpus._release_round) when the memory it holds makes room for typ, and goes on once k's job
    has started (_mem_held). Never while the movie chain is down (it comes first), for a stage that does not start
    jobs by itself, or for a holder that could not start again by itself. The text added to k's reason, or ""."""
    if not down or _chain_down(t) or not _may_start(t, k):
        return ""
    now = time.time()
    need = LIVE_NEED_GB.get(typ, 0.0) + LIVE_MARGIN_GB
    free = _free_gb(t, typ)
    for hk in holders:
        h = t.job(hk)
        if h is None or hk == k or h.status != "running" or not _is_live(h) or not _local(h) \
                or h.params.get("live_end") or not _may_start(t, hk):
            continue
        if now - float(h.params.get("run_started") or now) < MEM_TURN_S:
            continue
        lv = t.p._summary_file(os.path.join(h.path, "summary.json")).get("live") or {}   # (as the worker left it
        if lv.get("state") != "waiting":                                                   # now, not this tick's copy)
            continue
        if hk == "refine":
            from .refine import _round_done
            lr = h.params.get("live_round") or {}
            src = lr.get("particles") or lr.get("select")
            try:
                skipped = bool(src) and t.p.job(int(src)).status in ("failed", "cancelled")   # (the worker skips it)
            except (KeyError, ValueError, LookupError):
                skipped = True
            if not skipped and not _round_done(lv.get("history") or [], lr):
                continue                         # (a round handed over and not done yet: it would be lost)
        if free + _holds_gb(h) < need:           # (stopping it would not be enough: no stop)
            continue
        if not _gpus._release_round(t, h, True):
            continue
        t.set(hk, mem_gave=dict(to=k, t=now))
        t.note(f"{STAGE_WORDS.get(hk, hk)}: {h.name} makes room in host memory for the {TYPE_WORDS.get(typ, typ)} "
               "between rounds; it goes on once that has started")
        return f" ({h.name} makes room)"
    return ""


def _mem_held(t, k: str) -> tuple[str | None, tuple]:
    """(why, skip) for stage k's job that made room in host memory for another stage's process (_mem_room): why it
    does not start again yet - that process has not started, for at most MEM_HOLD_S (2D's tick comes before the
    refinement's: the memory it freed would go back to it) -, else None; skip: the hold ran out with that job still
    queued (waiting for a GPU, say) - its queued charge is not counted against k's job (_mem_down(skip=)), which
    takes back what it gave if that memory is still free, until it has started again (_mem_back_done) or that job
    starts."""
    gave = t.st[k].get("mem_gave")
    if not gave:
        return None, ()
    to, at = gave.get("to"), float(gave.get("t") or 0)
    j = t.job(to) if to else None
    started = j is not None and j.status in ("running", "finished", "failed", "cancelled") \
        and float(j.params.get("run_started") or 0) >= at
    if started:
        t.set(k, mem_gave=None)
        return None, ()
    if gave.get("back") or time.time() - at >= MEM_HOLD_S:
        if j is None or j.status != "queued":    # (never made, or gone: nothing to leave out - the hold is over)
            t.set(k, mem_gave=None)
            return None, ()
        if not gave.get("back"):
            t.set(k, mem_gave=dict(gave, back=True))
        return None, (to,)
    return (f"made room in host memory for the {STAGE_WORDS.get(to, to).lower()} stage: it goes on once that has "
            "started"), ()


def _mem_back_done(t, k: str) -> None:
    """Stage k's job queued again after making room: its hold is over."""
    if t.st[k].get("mem_gave"):
        t.set(k, mem_gave=None)


_chain_held: dict = {}                          # project root -> host-ledger token: the down chain's memory (_hold_chain)


def _hold_chain(t) -> None:
    """While the movie chain, killed for memory, waits to start again, the dashboard holds its expected peak in the
    host ledger for it (hostmem.reserve): a continuous 2D or refinement beginning a round meanwhile sizes its store
    around it, not into the memory the chain needs back (its own reservation went with its process)."""
    from .. import hostmem
    root = t.p.root
    peak = None
    if _chain_down(t):
        peak = max([float((t.st[k].get("oom") or {}).get("peak") or 0) for k in _state.MOVIE_STAGES] + [0.0])
    with _state._locked(t.p):                    # (a Pause / Stop releases under this lock: one pressed since this
        now = _state.load(t.p)["stages"]         # tick read the stages is not undone by a hold made from that read)
        if not any((now.get(k) or {}).get("state") == "running" for k in _state.MOVIE_STAGES):
            peak = None
        tok = _chain_held.get(root)
        if peak and tok is None:
            mine = hostmem._resident(os.getpid())    # (the ledger counts a holder's resident memory as taken)
            _chain_held[root] = hostmem.reserve(peak * 1e9 + mine, "the movie chain, killed for memory (held for it)")
        elif not peak and tok is not None:
            hostmem.release(_chain_held.pop(root))


def release_chain_hold(root: str) -> bool:
    """The hold of _hold_chain given back now, where the wait it stands for ends: the chain's process is started (it
    reserves its own peak, and sized itself around a hold kept beside it), its stage is stopped or paused, or the
    project is no longer ticked here (closed, its live.json gone, its ticks failing). Left to the next tick, it stood
    until one came - for a project closed meanwhile, as long as the dashboard ran. True: one was held."""
    from .. import hostmem
    tok = _chain_held.pop(root, None)
    if tok is None:
        return False
    hostmem.release(tok)
    return True


def chain_holds_only(roots) -> None:
    """Every chain hold of a project not among roots (the projects ticked in this pass) is given back."""
    keep = set(roots)
    for root in [r for r in list(_chain_held) if r not in keep]:
        release_chain_hold(root)


def _oom_wait(t, k: str, j: Job) -> bool:
    """A job the kernel killed for memory: True while its retry should wait - the same run 10 s later was killed
    again (replay 6: three retries 10 s apart, then given up), and two killed jobs started again in the
    same tick were killed together again (replay 10: the movie chain 17 times). The movie chain (it must keep up
    with the movies, and the kernel takes it last: oomguard.MOVIE_OOM_SCORE_ADJ) goes once its last peak is free
    (hostmem.available), meanwhile 2D or a refinement waiting between rounds makes room (_yield_to); with memory still
    short, after OOM_WAIT_S x 2^(kill - 1), at most 4 min. Any other job waits for the chain to run again first and
    then for LIVE_NEED_GB of its type free (its store sizes itself to the rest) - no timer: started short, the
    kernel takes it again. Each retry runs smaller where the type can (param oom_shrink = n: oomguard.SHRINK)."""
    from ..oomguard import SHRINK
    s = t.st[k]
    at = _ended_at(t.p, j)
    oom = dict(s.get("oom") or {})
    if oom.get("job") != j.id or float(oom.get("at") or 0) != at:     # a kill not seen yet
        same = oom.get("job") == j.id
        n = int(oom.get("n") or 0) + 1 if same and at - float(oom.get("at") or 0) < OOM_RESET_S else 1
        peaks = [float(x) for x in (oom.get("peak") if same else None, j.params.get("oom_peak_gb")) if x]
        oom = dict(job=j.id, at=at, n=n, peak=max(peaks) if peaks else None)   # (the largest seen: a later, shorter
        t.set(k, oom=oom)                                                       # run never relaxes the wait)
    n, peak = int(oom["n"]), oom.get("peak")
    own = "chain" if k in _state.MOVIE_STAGES else j.type
    free = _free_gb(t, own)
    head = f"{j.name} was killed for lack of memory" + (f" ({n} times)" if n > 1 else "")
    if k in _state.MOVIE_STAGES:
        need = float(peak or 0)                  # (the retry runs smaller than the run that reached it)
        wait = OOM_WAIT_S * 2 ** (min(n, 3) - 1)
        left = wait - (time.time() - at)
        why = (f"{free:.1f} GB free, its peak was {need:.1f} GB" if free >= need else
               f"waited {wait / 60:.0f} min" if left <= 0 else None)
        if why is None:
            t.mem_for = j                        # (2D / the refinement between rounds make room: _yield_to)
            room = ", 2D or a refinement can make room between rounds"
            msg = (f"{head}: it starts again once {need:.1f} GB are free ({max(0.0, free):.1f} GB now{room}), "
                   f"or in {max(0.0, left) / 60:.1f} min")
    else:
        need = LIVE_NEED_GB.get(j.type, 0.0)
        spare = LIVE_MARGIN_GB if need else 0.0
        down = _chain_down(t)
        why = None if down or free < need + spare else (f"{free:.1f} GB free" if need else "")
        if why is None:
            msg = f"{head}: it starts again " + (f"after the movie chain - {down}" if down else
                                                 f"once {need + spare:g} GB are free ({max(0.0, free):.1f} GB now)")
    if why is None:
        if s.get("gave_up") != msg:
            t.set(k, gave_up=msg)
        return True
    if need:
        t.promised[own] = need                   # (what else starts in this tick plans without it)
    shrink = SHRINK.get(j.type, "")
    if int(j.params.get("oom_shrink") or 0) != n:
        t.p.update_params(j, oom_shrink=n)
    if str(s.get("gave_up") or "").startswith(head.split(" (")[0]):
        t.set(k, gave_up=None)
    t.note(f"{_state.NAMES[k]}: {j.name} started again after an out-of-memory kill" + (f" ({n} kills)" if n > 1 else "")
           + (f" ({why})" if why else "")
           + (f" - with {shrink}" if shrink else " - as before: this job type has no smaller run"))
    return False


def _failure_id(j):
    params = json.loads(j.params) if isinstance(j.params, str) else j.params
    return [int(j.id), params.get("run_started"), params.get("run_finished")]


def pending_failures(project, rows):
    """Live owns the retry decision, including the gap before its next tick."""
    failed = rows[rows["status"] == "failed"]
    if failed.empty:
        return set()
    d = _state.load(project)
    present = set(rows.loc[rows["status"] != "deleted", "id"])
    owners = {}
    for k in _state.MOVIE_STAGES:
        s = d["stages"][k]
        if s["job"] not in present:
            break  # _t_chain_ cannot retry stages beyond a gap. Their retained output is usable now.
        if s["state"] != "stopped":
            owners[s["job"]] = s
    return {int(r.id) for r in failed.itertuples() if r.id in owners
            and owners[r.id].get("terminal_failure") != _failure_id(r)}


def _retry(t, k: str, j: Job) -> int | None:
    """A stage's job that ended failed (or stopped): the stage's failure count with this one, or None when it is not to
    be started again - its failure is not transient (it would fail the same way: the card says what failed and what
    to do), or it failed MAX_RETRIES + 1 times in a row. A job reaped without having run is no failure. A full disk
    (DISK_FULL) is no failure either: the job waits for space (_disk_wait) and goes on by itself."""
    s = t.st[k]
    if j.status != "failed" or _movies._never_ran(t.p, j) or not _ended_since(t.p, j, s):
        return int(s.get("fails") or 0)          # (failed before ▶ / before it was chosen: the user's retry)
    err = t.p.summary_of(j).get("error") or "failed"
    if _disk_full(err):
        return None if _disk_wait(t, k, j, str(err)) else int(s.get("fails") or 0)
    from ..oomguard import killed_for_memory
    if not killed_for_memory(err) and (s.get("oom") or {}).get("job") == j.id:
        t.set(k, oom=None)                       # (an earlier kill for memory of this job: not why it failed now -
        # _chain_down held downstream work for a "memory kill" a later kill -9 was not)
    # Each reconstruction retry creates a new job, so per-job kill counts cannot
    # bound it. Count it here and let _mem_down check memory before the new start.
    if k != "reconstruct" and killed_for_memory(err) and int(s.get("fails") or 0) < _state.MAX_RETRIES:
        if _oom_wait(t, k, j):
            return None
        return int(s.get("fails") or 0)          # (its kills are counted and spaced by _oom_wait and bounded by
        # _idle_brake, not as failures in a row: those are reset only once a job has run LOCAL_RAN_S (_ran), and a job
        # killed for memory soon after each start would be given up where the wait for memory is the answer)
    fails = int(s.get("fails") or 0) + 1
    if j.type == "MotionCtf" and _gpu_oom(err) and not j.params.get("gpu_low_memory") and fails <= _state.MAX_RETRIES:
        t.p.update_params(j, gpu_low_memory=True)    # (pipeline: its next run in low-memory mode from the first movie -
        t.note(f"{_state.NAMES[k]}: {j.name} ran out of GPU memory - its next run uses less GPU memory "   # the same
               "(smaller batches, frames in host memory)")                    # run four times stopped the chain)
    if not _transient(err):
        msg = (f"{j.name} failed: {err} - not started again (it would fail the same way): change what it says, or "
               "choose another job for the stage, then ▶")
    elif fails > _state.MAX_RETRIES:
        msg = f"{j.name} failed {fails} times in a row, not started again: {err} (fix it, then ▶ to retry)"
    else:
        return fails
    t.give_up(k, j)
    if s.get("gave_up") != msg:
        t.set(k, gave_up=msg)
        t.note(f"{_state.NAMES[k]}: {j.name} failed - not started again" + ("" if _transient(err) else f" ({err})"))
    return None


def _queue(type_: str, project: Project, settings: dict | None = None, lane: str | None = None, **inputs) -> Job:
    """A new job of the stage's type with the stage's template settings (its "settings" option), on its lane, and
    these inputs."""
    from ..scheduler import queue_job
    return queue_job(project, type_, inputs, dict(settings or {}), lane=lane or None)
