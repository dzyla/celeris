# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""A stage's job replaced: the old one retired (stopped, its results kept), on this machine or a cluster lane. Part
of the Live session (livesession/__init__.py)."""
from __future__ import annotations

import time

from ..project import Project
from . import jobs as _jobs
from . import movies as _movies
from . import state as _state

__all__ = ("_mark_replaced", "_off_list", "_replace_here", "_replace_later", "_retire", "RETIRE_BUSY_S",
           "RETIRE_RETRY_S", "_say", "_shares_submission", "_still_replaced", "_stop_replaced", "STOP_WARNING",
           "_stop_warning", "_sweep_replaced",)
# (the names this part owns: livesession/__init__.py forwards them)


def _retire(project: Project, jid, any_job: bool = False, keep=None):
    """A stage's former job (the stage given another one): a live job of the session (any_job: any) is stopped
    (queued: cancelled), so it does not go on picking or extracting beside its successor; what it made is kept. Marked
    live_replaced first: the session's own stop, never read as the user's (_user_stopped). keep (cluster lanes, a
    replaced 2D job checked as marked by _stop_replaced): its cluster stop asks it after the bkill (cluster.stop)."""
    try:
        j = project.job(jid)
    except (KeyError, ValueError, LookupError):
        return
    if not _jobs._is_live(j) and not any_job:
        return
    from ..scheduler import cancel, stop
    if keep is not None and j.status == "running" and j.params.get("run_device") == "cluster" and \
            not j.params.get("live_yield"):
        from ..cluster import stop as cluster_stop   # (= scheduler.stop for it; not marked again: a choice made since
        try:                                        # would be undone)
            cluster_stop(project, j, keep=keep)
        except (ValueError, PermissionError) as e:
            return str(e)
        return None
    if j.params.get("live_yield"):
        project.set_params(j, live_yield=False, live_replaced=True)
    elif j.status in ("running", "queued", "waiting"):
        project.set_params(j, live_replaced=True)
    try:
        if j.status == "running":
            stop(project, j)
        elif j.status in ("queued", "waiting"):
            try:
                cancel(project, j)
            except ValueError:                      # (the queue started it between the read and the cancel: it is
                j = project.job(j.id)               # stopped as the running job it is now - left, it ran on beside
                if j.status != "running":           # its successor with nobody managing it)
                    raise
                stop(project, j)
    except (ValueError, PermissionError) as e:
        return str(e)                               # (why it was not stopped: said only with cluster lanes)
RETIRE_BUSY_S = 300.0    # a stop under way (or one its request never reached): the tick's sweep leaves it so long
RETIRE_RETRY_S = 60.0    # a stop that failed: tried again by the sweep after 1, 2, 4 ... min, at most 30 min apart
STOP_WARNING = "Replaced by the Live session but not stopped"


def _shares_submission(project, j) -> str | None:
    """Cluster lanes: why a running 2D job is not replaced - it runs in one cluster submission with other jobs still at
    work there (a lane's chain), and cancelling it (cluster.stop) would end them too. None otherwise."""
    if j is None or j.status != "running" or j.params.get("run_device") != "cluster":
        return None
    hid, cid = int(j.params.get("cluster_head") or j.id), j.params.get("cluster_id")
    try:                    # (its own submission's jobs only: a head submitted again without it is in another one -
        busy = [o.name for o in (project.job(int(c)) for c in j.params.get("cluster_chain") or [])   # cluster.py's
                if o.id != j.id and o.status == "running" and int(o.params.get("cluster_head") or o.id) == hid  # `own`)
                and o.params.get("cluster_id") == cid]
    except (KeyError, ValueError, LookupError):
        return None
    if not busy:
        return None
    one = len(busy) == 1
    return (f"{j.name} runs in one cluster submission{f' ({cid})' if cid else ''} with {', '.join(busy)}: replacing it "
            f"would stop {'that job' if one else 'those jobs'} too. To replace it: stop {j.name} on its page - that "
            f"cancels the whole submission, {'that job stops' if one else 'those jobs stop'} with it (the Live session "
            f"submits {'it' if one else 'them'} again) and the 2D stage pauses; once {', '.join(busy)} "
            f"{'runs' if one else 'run'} again, make the new 2D job with ⚙ on the 2D card: the stage goes on with it")


def _mark_replaced(project, jid):
    """Cluster lanes: the 2D stage's former job marked live_replaced where its successor is given the stage (in that
    transaction): if this process ends before the stop, the tick's sweep (_sweep_replaced) still stops it."""
    try:
        j = project.job(jid)
    except (KeyError, ValueError, LookupError):
        return
    if not _jobs._is_live(j):
        return
    if j.params.get("live_yield"):
        project.set_params(j, live_yield=False, live_replaced=True)
    elif j.status in ("running", "queued", "waiting"):
        project.set_params(j, live_replaced=True)
    _movies._retiring[(project.root, int(jid))] = (time.time(), 0, None)


def _still_replaced(project, jid) -> bool:
    """A replaced 2D job neither chosen again for the stage nor unmarked: read under the session's lock (the caller
    holds no lock)."""
    with _state._locked(project):
        if _state.load(project)["stages"].get("class2d", {}).get("job") == int(jid):
            return False
        try:
            return bool(project.job(jid).params.get("live_replaced"))
        except (KeyError, ValueError, LookupError):
            return False


def _stop_replaced(project, jid, check=False) -> str | None:
    """Cluster lanes: _retire of a replaced 2D job; a stop that failed (bkill / scancel without an answer, a job on
    another host) is written on the job's page and returned as the Live card's event (None when it stopped). check (a
    caller outside the session's lock - the tick's sweep, ⚙'s stop after the commit): the job chosen again on the Live
    page before the stop is left alone, and one chosen during its bkill is not marked stopped (it ends with its cluster
    job; the card says so and Live 2D starts it again)."""
    key = (project.root, int(jid))
    tries = _movies._retiring.get(key, (0.0, 0, None))[1]
    if check and not _still_replaced(project, jid):
        _movies._retiring.pop(key, None)
        try:
            _stop_warning(project, project.job(jid), None)
        except (KeyError, ValueError, LookupError):
            pass
        return None
    _movies._retiring[key] = (time.time(), tries, None)
    j0, chosen = project.job(jid), []

    def keep():                                     # (asked after the bkill went through)
        if _still_replaced(project, jid):
            return False
        chosen.append(1)
        return True
    why = _retire(project, jid, keep=keep if check else None)
    try:
        j = project.job(jid)
    except (KeyError, ValueError, LookupError):
        _movies._retiring.pop(key, None)
        return None
    if chosen:
        _movies._retiring.pop(key, None)
        _stop_warning(project, j, None)
        cid = j0.params.get("cluster_id")
        if not cid:                                 # (still being submitted: nothing was cancelled, it goes on)
            return None
        return (f"2D classes: {j.name} was chosen again while the session was stopping it, after its cluster job "
                f"{cid} had been cancelled: it ends when the cluster reports that, and Live 2D then starts it again "
                "from its last round's classes, as after a crash")
    if why is None or j.status not in ("running", "queued", "waiting"):
        _movies._retiring.pop(key, None)
        _stop_warning(project, j, None)
        return None
    _movies._retiring[key] = (time.time(), tries + 1, why)
    cid, lane = j.params.get("cluster_id"), j.params.get("cluster_lane")
    yourself = f"; cancel cluster job {cid}{f' on {lane}' if lane else ''} yourself if it still runs" if cid else ""
    _stop_warning(project, j, f"{STOP_WARNING}: {why}{yourself}. The session tries again.")
    return f"2D classes: {j.name} (replaced) could not be stopped - {why}{yourself}; the session tries again"


def _stop_warning(project, j, text):
    """The replaced job's page: the failed stop's warning put in (text) or taken out (None)."""
    sm = project.summary_of(j)
    old = list(sm.get("warnings") or [])
    w = [x for x in old if not (isinstance(x, str) and x.startswith(STOP_WARNING))] + ([text] if text else [])
    if w != old:
        project.write_summary(j, dict(sm, warnings=w))


def _say(project, text):
    if text:
        with _state._locked(project):
            d = _state.load(project)
            _state.event(d, text)
            _state.save(project, d)


def _replace_later(project, old, later):
    """stream_stage's retire: marked now (in the transaction), stopped once committed - a queued / local job under
    the queue's hold (never started in between), a cluster job's bkill / scancel after the hold and the session's lock
    (later); a failed stop said on the Live card."""
    _mark_replaced(project, old)

    def go():
        try:
            j = project.job(old)
        except (KeyError, ValueError, LookupError):
            return
        if j.status == "running" and j.params.get("run_device") == "cluster":
            later.append(lambda: _say(project, _stop_replaced(project, old, check=True)))
        else:
            text = _stop_replaced(project, old)
            if text:
                later.append(lambda: _say(project, text))
    project.after_commit(go)


def _replace_here(d):
    """_set_stage's retire of a 2D job with cluster lanes (the Live page's stage assignment): not a job sharing its
    cluster submission with others; a failed stop said in d's events."""
    def f(project, old):
        try:
            oj = project.job(old)
        except (KeyError, ValueError, LookupError):
            oj = None
        if why := _shares_submission(project, oj):
            raise ValueError(why)
        _mark_replaced(project, old)
        text = _stop_replaced(project, old)
        if text:
            _state.event(d, text)
    return f


def _sweep_replaced(t):
    """Cluster lanes, every tick: a 2D job the stage replaced (its list `retired`, written with the new job's number)
    that is still marked live_replaced and at work is stopped - the dashboard ended before its stop, or the stop failed
    (tried again after a pause that doubles, said once per reason); one sharing its cluster submission with other jobs
    is only named. A job chosen again, or ended, leaves the list."""
    s = t.st["class2d"]
    stage, now, gone = s.get("job"), time.time(), []
    for jid in s.get("retired") or []:
        try:
            j = t.p.job(int(jid))
        except (KeyError, ValueError, LookupError):
            gone.append(jid)
            continue
        if j.id == stage or not j.params.get("live_replaced") or j.status not in ("running", "queued", "waiting"):
            gone.append(jid)
            continue
        key = (t.p.root, j.id)
        since, tries, err = _movies._retiring.get(key, (0.0, 0, None))
        if since and now - since < (RETIRE_BUSY_S if not tries else min(RETIRE_RETRY_S * 2 ** (tries - 1), 1800.0)):
            continue
        shared = _shares_submission(t.p, j)
        if shared:
            _movies._retiring[key] = (now, tries + 1, shared)
            if shared != err:
                t.note(f"2D classes: {j.name} (replaced) still runs: {shared}")
            continue
        text = _stop_replaced(t.p, j.id, check=True)
        if text is None:
            if t.p.job(j.id).status not in ("running", "queued", "waiting"):   # (else chosen again: left alone)
                t.note(f"2D classes: {j.name} (replaced) stopped")
        elif key not in _movies._retiring or _movies._retiring[key][2] != err:   # (chosen during its bkill: said; a failed stop: said
            t.note(text)                                         # once per reason)
    if gone:
        dropped = []
        with _state._locked(t.p):                  # (decided again on the file and the catalog read now, not the tick's copy:
            d = _state.load(t.p)                   # a job listed again since - replaced once more - stays listed)
            c = d["stages"]["class2d"]
            left = []
            for x in c.get("retired") or []:
                (dropped if x in gone and _off_list(t.p, x, c.get("job")) else left).append(x)
            c["retired"] = left
            if not left:
                c.pop("retired", None)
            _state.save(t.p, d)
        s["retired"] = left
        for x in dropped:                   # (chosen again, or ended on its own: no "not stopped" warning left)
            _movies._retiring.pop((t.p.root, int(x)), None)
            try:
                _stop_warning(t.p, t.p.job(int(x)), None)
            except (KeyError, ValueError, LookupError):
                pass


def _off_list(project, jid, stage) -> bool:
    """A listed replaced 2D job the sweep no longer follows: gone, the stage's job, unmarked or ended."""
    try:
        j = project.job(int(jid))
    except (KeyError, ValueError, LookupError):
        return True
    return j.id == stage or not j.params.get("live_replaced") or j.status not in ("running", "queued", "waiting")
