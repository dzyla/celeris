# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The movie streams: Import, the micrograph gate, Motion & CTF -> Pick -> Extract as one chain, kept live, its extra
pickers merged; a stream asked for by the user. Part of the Live session (livesession/__init__.py)."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager

from ..project import Job, Project
from . import class2d as _class2d
from . import control as _control
from . import counts as _counts
from . import gpus as _gpus
from . import jobs as _jobs
from . import replace as _replace
from . import select as _select
from . import state as _state
from . import ticker as _ticker

__all__ = ("_adopt", "_after_press", "_paused_note", "_can_live", "INPUT_GONE_S", "_input_gone", "_lineage", "_job_name", "_chain_live", "_cluster_brake", "_cluster_forms", "CLUSTER_RAN_S",
           "CLUSTER_RESTART_S", "_cluster_wait", "_extra_picker", "_gate_left", "_idle_brake", "_killed_with_chain",
           "LOCAL_RAN_S", "_merge_tick", "_never_ran", "_pend", "_pending", "PLAY_SKEW_S", "queue_user_job",
           "_quiet_s", "_ran", "_regate", "_repair_unpicked", "requested_stream", "_retiring", "running_live_extract", "s_state",
           "_started_again", "stream_stage", "_sweep_errors", "_t_chain", "_t_chain_", "_t_import", "_t_micgate",
           "YIELD_HOLD_S", "_yield_hold",)
# (the names this part owns: livesession/__init__.py forwards them)


def _t_import(t: _ticker._Tick):
    imp = t.job("import")
    if imp is None:
        t.why("import", None)
        return
    if t.st["import"]["state"] != "running":
        f = _counts._folder.get(t.p.root)            # the folder is not looked at any more: a movie seen growing at
        if f and f.get("growing"):                   # the last look is not "being written" for ever - it held the
            _counts._folder[t.p.root] = dict(f, growing=[])    # end of the collection back (_collection_over), and
        return                                       # the workers below never got their end
    new = _ticker._new_movies(t.p, imp, t.st["import"]["options"]["stable_s"])
    other = _ticker.of_other_imports((_counts._folder.get(t.p.root) or {}).get("elsewhere"))
    if other != t.st["import"].get("elsewhere"):     # (said once, and again when it changes; the card keeps it)
        t.set("import", elsewhere=other)
        if other:
            t.note(f"Import: {other}")
    if new:
        new, dup = _ticker._duplicates(t.p, imp, new)
        listed = list(t.st["import"].get("duplicates") or [])     # ["name (= stem of the movie it copies)"]
        seen = {x.split(" (= ")[0] for x in listed}
        fresh = [os.path.basename(p) for p in dup if os.path.basename(p) not in seen]
        if fresh:
            t.set("import", duplicates=(listed + [f"{os.path.basename(p)} (= {dup[p]})" for p in dup
                                                  if os.path.basename(p) in fresh])[-200:])
            t.note(f"Import: {len(fresh)} movie{'s' * (len(fresh) > 1)} left out - the same file as one taken in "
                   f"already, under another name: " + ", ".join(f"{os.path.basename(p)} (= {dup[p]})" for p in dup
                                                               if os.path.basename(p) in fresh)[:300])
    if not new:
        t.why("import", None)
        return
    if not t.act("import"):
        t.why("import", None, pending=f"take in {len(new)} new movie{'s' * (len(new) > 1)}")
        return
    t.p.import_movies(new, job=imp, live=True)
    _ticker.remember_keys(t.p, imp, new)
    t.note(f"Import: {len(new)} new movie{'s' if len(new) > 1 else ''}")
    t.why("import", None)
    if t.st["import"].get("once"):
        t.set("import", once=False)


def _t_micgate(t: _ticker._Tick):
    """The micrograph gate: a gate job for the stage (the pick stage's job's own curate job on these micrographs, else
    one following the motion stage's micrograph panel: panel_gate), given to the pick stage's job (apply_gate); a
    running learned picker that does not take it is started again once (_regate). Stopped: the pick job takes every
    micrograph again."""
    s = t.st["micgate"]
    mc, pk = t.job("motion"), t.job("pick")
    if s["state"] == "stopped":
        msg = _control.apply_gate(t.p, t.d)
        if msg:
            t.note(msg)
        t.why("micgate", "off: the pick stage takes every micrograph" if pk is not None else None)
        return
    if mc is None or mc.type != "MotionCtf":
        t.why("micgate", "waiting for the Motion & CTF stage's job")
        return
    g = t.job("micgate")
    if g is not None and int(g.params.get("micrographs") or 0) not in (0, mc.id):
        g = None                                 # (the motion stage has another job: a gate on its micrographs)
    if g is None:
        own = int(pk.params.get("curate") or 0) if pk is not None and str(pk.params.get("curate") or "0").isdigit()             else 0
        try:
            oj = t.p.job(own) if own else None
        except (KeyError, ValueError, LookupError):
            oj = None
        if oj is not None and oj.type in _state.TYPES["micgate"] and oj.status not in ("failed", "cancelled", "deleted")                 and int(oj.params.get("micrographs") or 0) == mc.id:
            g = oj                               # the pick job's own curate job: the gate it already has
            t.note(f"Micrograph gate: {g.name} (the curate job of {pk.name})")
        else:
            g = _control.panel_gate(t.p, mc)
            t.note(f"Micrograph gate: {g.name} follows the micrograph panel of {mc.name} - its limits and the "
                   "micrographs kept or left out there decide what is picked")
        t.use("micgate", g)
        t.d["stages"]["micgate"]["job"] = g.id
    msg = _control.apply_gate(t.p, t.d)
    if msg:
        t.note(msg)
    pk = t.job("pick")
    if g.status != "finished":
        t.why("micgate", f"{g.name} is {g.status}: "
              + ("go through the micrographs on its page and confirm" if g.status == "waiting" else
                 "it passes micrographs once it has run") + " - until then the pick stage's job takes every micrograph")
        return
    if t.st["pick"]["state"] == "running":       # (a paused stage would not resume it)
        for x in [pk, *((t.st["pick"].get("options") or {}).get("also") or [])]:   # (its extra pickers: the gate too)
            try:
                x = t.p.job(int(x)) if isinstance(x, (int, str)) else x
            except (KeyError, ValueError, LookupError):
                continue
            if x is not None and int(x.params.get("curate") or 0) == g.id:
                _regate(t, x, g)
    from ..jobrules import LIVE_GATES
    if g.type in LIVE_GATES:                     # live: its limits change at any time on the Live page / its page,
        from .. import curate as cu               # applied to every micrograph; its numbers follow the new ones
        if not g.params.get("live"):
            t.p.set_params(g, live=True)
            t.note(f"Micrograph gate: {g.name} is live - it judges each micrograph as Motion & CTF makes it, and its "
                   "limits and your verdicts can be changed at any time (applied to every micrograph)")
            g = t.p.job(g.id)
        try:
            cu.refresh_live(t.p, g)
        except (KeyError, ValueError, OSError):
            pass
    t.why("micgate", None)


def _regate(t: _ticker._Tick, pk: Job, g: Job):
    """A running learned picker (DeepPick, FilamentNet: a process of its own) given the gate while it ran, whose code
    read its curate job only when it started (no summary gate_applied for this gate REGATE_S after it was given): it is
    stopped and resumed (what it picked kept; scheduler.resume_job), once - its new run reads the gate on every pass.
    A Pick job's chain reads its curate job on every pass in any version: nothing to do."""
    if pk.type not in _control.LEARNED or pk.status != "running" or pk.params.get("live_regate") or not _jobs._local(pk):
        return
    if int(t.p.summary_of(pk).get("gate_applied", -1)) == g.id:
        return
    given = float(pk.params.get("live_gate_at") or 0)
    if not given or time.time() - given < _control.REGATE_S or float(pk.params.get("run_started") or 0) > given:
        return                                   # (started after it was given: it read the gate when it started)
    from ..scheduler import stop
    t.p.set_params(pk, live_regate=True)
    try:
        stop(t.p, pk)
    except (ValueError, PermissionError) as e:
        t.p.set_params(pk, live_regate=False)
        t.note(f"Micrograph gate: {pk.name} could not be started again to take it ({e})")
        return
    t.note(f"Micrograph gate: {pk.name} is started again so that it takes the gate (its process was started before "
           "the gate existed and reads its micrograph set only when it starts); what it picked stays")


def _t_chain(t: _ticker._Tick):
    """The movie chain. Its jobs are live (pipeline._live): each keeps running and takes the new movies / micrographs
    as they land, so in a running session this only checks them - their pause, and their end once the collection is
    over (live_end: each ends when the job before it has ended and it has done everything). A job that is not running
    and lags the stage before it (and the ones after it) is queued again, live, one chain at once (scheduler.HOLD: the
    queue starts none of it before all of it is queued); a failed job again up to MAX_RETRIES times in a row; a job the
    user stopped on its page pauses its stage."""
    from ..scheduler import HOLD
    from .. import livestream
    with HOLD:
        livestream.tick(t)                       # (a stream given new settings, every item again: its switch)
        _t_chain_(t)
    _gpus._yield_movies(t)  # inspect other queues outside HOLD, recheck the owner in its transaction
    if (t.st["motion"].get("options") or {}).get("free_micrographs"):
        _ticker._t_free(t)


def _repair_unpicked(t: _ticker._Tick) -> int:
    """Micrographs the Extract stage's job cut before its picker had picked them, to do again. A picker stopped out of
    a shared movie process used to leave Motion & CTF and Extract as one run: every later micrograph was cut at once,
    with no picks yet - an empty chunk, counted as done for ever, though its picker kept picks seconds later. Such a
    micrograph (a chunk of 0 particles written before its picks row, which keeps picks) is written into the job's
    record (pipeline.REDO_FILE, with the empty chunk's time): the Extract counts it as not done until its own write has
    replaced that chunk (pipeline.redo_ids). Nothing is deleted here - a row dropped from outside raced the running
    Extract's replacement, whose table entry could go with it. Once per micrograph (it stays in the record: one whose
    picks all fall off the micrograph is empty again and is left so). Returns how many."""
    import json
    from ..pipeline import REDO_FILE
    ex = t.job("extract")
    if ex is None or ex.type != "Extract" or t.st["extract"]["state"] != "running":
        return 0
    try:
        pk = int(str(ex.params.get("picks") or "").partition(":")[0])
    except ValueError:
        return 0
    with t.p._db() as c:
        found = {int(m): float(when or 0) for m, when in c.execute(
            "SELECT c.movie_id, c.created FROM chunks c JOIN picks k ON k.job_id=? AND k.movie_id=c.movie_id "
            "WHERE c.job_id=? AND c.n=0 AND k.n_kept>0 AND k.created>c.created", (pk, ex.id))}
    if not found:
        return 0
    rec = ex.out(REDO_FILE)
    try:
        with open(rec, encoding="utf-8") as f:
            seen = {int(k): float(v) for k, v in json.load(f).items()}
    except (OSError, ValueError, TypeError, AttributeError):
        seen = {}
    new = {m: when for m, when in found.items() if m not in seen}
    if not new:
        return 0
    with open(rec + ".tmp", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in sorted({**seen, **new}.items())}, f)
    from .. import pathmap
    pathmap.replace(rec + ".tmp", rec)               # (a file the cards read: tried again on Windows)
    n = len(new)
    t.note(f"Extract: {n:,} micrograph{'s were' if n > 1 else ' was'} cut before {'they were' if n > 1 else 'it was'} "
           f"picked and held no particles - extracted again with {'their' if n > 1 else 'its'} picks")
    return n


def _paused_note(t: _ticker._Tick, over: bool):
    """The import stage's paused mark (no new movie for pause_after_s, the collection not over: nothing is made final)
    kept in step, said once when it starts and once when movies come back."""
    q = None if over else _select._collection_paused(t)
    if (q is not None) == bool(t.st["import"].get("paused")):
        return
    if q is not None:
        t.set("import", paused=time.time() - q)
        t.note(f"Import: no new movie for {_counts._ago(q)} - the session "
               "is paused and makes nothing final; press Collection finished when the collection is done")
    else:
        t.set("import", paused=None)
        if not over:
            t.note("Import: new movies - the session goes on")


def _after_press(t: _ticker._Tick) -> bool:
    """A movie was taken in after Collection finished was pressed (a file still being written, or one the import does
    not take - a duplicate -, is not one)."""
    imp = t.job("import")
    if imp is None:
        return False
    with t.p._db() as c:
        last = c.execute("SELECT MAX(added) FROM movies WHERE import_job=?", (imp.id,)).fetchone()[0]
    return last is not None and float(last) > float(t.st["import"].get("finished") or 0)


def _t_chain_(t: _ticker._Tick):
    try:
        _repair_unpicked(t)
    except _ticker._Halted:
        raise
    except Exception as e:  # noqa: BLE001 - a repair's error never holds the movie chain back; said once
        why = f"Extract: the check for micrographs cut before they were picked failed ({type(e).__name__}: {e})"
        if _sweep_errors.get((t.p.root, "unpicked")) != why:
            _sweep_errors[(t.p.root, "unpicked")] = why
            t.note(why)
    imp = t.job("import")
    over = _select._collection_over(t)
    pressed = bool(t.st["import"].get("finished"))
    if pressed and not over and t.st["import"].get("over") and not _after_press(t):
        over = True                              # (a file being written, no new movie yet: the end stands until one comes)
    if over != bool(t.st["import"].get("over")):     # (one event when it changes, not one per job told)
        t.set("import", over=over or None)
        if over:
            t.note("Import: the collection is over" + (" (Collection finished)" if pressed else
                                                       " - no new movie for a long time")
                   + ": each movie job ends once the job before it has finished and it has done everything")
        elif pressed:                            # (movies after the end Collection finished made: taken back)
            t.set("import", finished=None)
            t.note("Import: new movies after Collection finished - the collection goes on; press it again when the "
                   "collection is done")
        else:
            t.note("Import: new movies - the collection goes on")
    _paused_note(t, over)
    n_prev = _counts._count(t.p, "import", imp)["done"] if imp is not None else None
    mc0 = t.job("motion")
    cm = dict(mc0.params.get("changed_movies") or {}) if mc0 is not None else {}
    fresh = sorted(set(cm) - set(t.st["motion"].get("changed_noted") or []))
    if fresh:                                    # (pipeline.changed_since_made: refused a remake of these)
        t.set("motion", changed_noted=sorted(set(t.st["motion"].get("changed_noted") or []) | set(fresh)))
        t.note(f"Motion & CTF: {len(fresh)} movie file{'s' * (len(fresh) > 1)} changed after {'their' if len(fresh) > 1 else 'its'} "
               f"micrograph{'s were' if len(fresh) > 1 else ' was'} made - not made again with the new gain (the file "
               "is not the movie that was processed): " + ", ".join(f"{k} ({cm[k]})" for k in fresh[:5]))
    queued, up, n_mc = [], None, None
    for k in _state.MOVIE_STAGES:
        j = t.job(k)
        if j is None:
            if k == "extract" and up is not None:                    # (no Extract yet: the pickers merged all the same)
                _merge_tick(t, up, over, n_mc)
            t.why(k, f"choose a {' / '.join(_state.TYPES[k])} job")
            break
        if why := _lineage(t, k, j, imp, up):        # (the Import changed while Motion was stopped: Motion waits, the
            t.why(k, why)                            # Pick and Extract below go on with what they have)
            n_prev, up = _counts._count(t.p, k, j).get("done", 0), j
            continue
        _adopt(t, k, j)
        if k == "pick":
            n_mc = n_prev                                            # (the extra pickers' lag: _merge_tick)
        if k == "extract":                                           # more pickers merged: Extract cuts the merge
            mj = _merge_tick(t, up, over, n_mc)
            if mj is not None:
                n_prev, up = _counts._count(t.p, "pick", mj).get("done", 0), mj
        if k == "extract" and up is not None and (up.type in _state.TYPES["pick"] or up.type == "MergePicks") \
                and j.type == "Extract" and int(j.params.get("picks") or 0) != up.id:   # the pick stage's job was replaced
            j = _control._rewire_extract(t, j, up)
            if j is None:
                break
        elif k == "extract" and up is not None and j.type == "Extract" and t.st["extract"].get("reextract"):
            j = _control._extract_again(t, j, up)                             # (the Live page's "Apply to all and re-extract")
        c = _counts._count(t.p, k, j).get("done", 0)
        if k in ("pick", "extract") and n_prev is not None:     # what the micrograph gate left out is not "left"
            n_prev = max(0, n_prev - _gate_left(t, k, j))
        if _can_live(t.p, j):                     # one job for the session, on its own (whatever its input does)
            r = _chain_live(t, k, j, over, n_prev, c)
            if r is not None:
                queued.append(r)
            n_prev, up = c, t.p.job(j.id)
            continue
        bad = [m for m, n in (j.params.get("unreadable") or {}).items() if int(n) >= 2] if k == "motion" else []
        # behind the stage before it, or that stage queued now for new movies (in one process with it: the chain)
        lag = (n_prev is not None and c + len(bad) < n_prev) or (up is not None and up.status == "queued")
        if lag and not (up is not None and up.status == "queued") and j.status in ("finished", "failed", "cancelled"):
            pv = _pending(t.p, j, c, n_prev)         # behind by its own rules (not by micrographs it leaves out)
            if pv is not None:
                lag = pv["todo"] > 0
        s = t.st[k]
        if j.type == "ManualPick" and j.status in ("waiting", "queued"):   # (not live: it picks every micrograph once,
            t.why(k, f"{j.name} waits for you: pick by hand on its page, then Pick all" if j.status == "waiting" else
                  f"{j.name} picks every micrograph once {up.name} has finished (a ManualPick is not live: for "
                  "micrographs as they come, choose a learned picker trained on its picks)"
                  if up is not None and up.status == "running" else None)          # after its MotionCtf)
            n_prev, up = c, j
            continue
        if up is not None and up.status not in ("finished", "queued", "running"):
            t.why(k, f"waiting for {up.name} ({up.status})")         # its input stopped: queued now, it would fail
            n_prev, up = c, j
            continue
        if _jobs._user_stopped(t.p, j, s):
            t.set(k, state="paused", auto_paused=True)
            t.note(f"{_state.NAMES[k]}: {j.name} was stopped on its page - the stage is paused (▶ to go on)")
            n_prev, up = c, j
            continue
        if k in ("pick", "extract") and j.status in ("queued", "finished", "failed", "cancelled") \
                and not j.params.get("follow") and up is not None and _control._follow_on(t.p, k, j) is not None:
            t.note(f"{_state.NAMES[k]}: {j.name} starts beside {up.name}, which runs (no waiting for it to finish)")
            j = t.p.job(j.id)
        if not lag:
            if j.status == "finished":
                t.set(k, fails=None)
            t.why(k, None)
        elif j.status in ("finished", "failed", "cancelled"):
            fails = 0 if j.status == "finished" else _jobs._retry(t, k, j)
            if fails is None:
                t.why(k, None)
            elif _idle_brake(t, k, j, c, n_prev):
                pass
            elif (cw := _cluster_wait(t, j, max(0, (n_prev or 0) - c), over,
                                      joined=up is not None and up.status == "queued")) is not None:
                t.why(k, cw[0], eta_s=cw[1])              # (a cluster lane: a submission per batch, not per movie)
            else:
                with t.acting(k) as ok:                   # (a Stop meanwhile: before this or after the queueing)
                    if not ok:
                        t.why(k, None, pending=f"queue {j.name} for {max(0, (n_prev or 0) - c)} new")
                    elif j.type == "ManualPick" and not t.p.summary_of(j).get("picks"):
                        t.why(k, f"{j.name} waits for you: pick by hand on its page, then Pick all")
                        break
                    else:
                        _jobs._make_live(t.p, k, j, s["state"])     # (live again: it stays running for the new movies)
                        j = t.p.job(j.id)
                        if j.status in ("failed", "cancelled") and j.type in _state.RESUMABLE:
                            from ..scheduler import resume_job    # what it did kept, its last outputs checked
                            try:
                                resume_job(t.p, j, log=t.log)
                            except ValueError as e:              # e.g. its process is still ending: the next tick
                                t.why(k, str(e))
                                n_prev, up = c, t.p.job(j.id)
                                continue
                        else:
                            t.p.set_status(j, "queued")
                        t.set(k, fails=fails or None, once=False if s.get("once") else s.get("once"))
                        _started_again(t, k, j, c, n_prev)
                        queued.append((k, j, max(0, (n_prev or 0) - c)))
                        t.why(k, None)
        n_prev, up = c, t.p.job(j.id)
    for k in _state.MOVIE_STAGES:                         # (resume_job queues the jobs that ended with one too: live as well)
        j = t.job(k)
        if j is not None and j.status == "queued":
            t.make_live(k, j)
    if queued:
        k0, j0, n0 = queued[0]
        names = " → ".join(_state.NAMES[k] for k, _, _ in queued)
        retry = [_state.NAMES[k] for k, _, _ in queued if t.st[k].get("fails")]
        t.note(f"{names}: queued for {n0} new" if n0 else f"{names}: queued")
        if retry:
            t.note(f"{', '.join(retry)}: retry {max(int(t.st[k].get('fails') or 0) for k, _, _ in queued)} of {_state.MAX_RETRIES}")


PLAY_SKEW_S = 5.0          # ▶ is stamped after its job's last end, by at most this much past now (set_stage: a wall
                           # clock stepped back since the stop; never a node clock far ahead)
CLUSTER_RAN_S = 300.0      # a stage's job on a cluster lane counts as having run (its failures in a row reset) once the
                           # node has run it this long: marked running at submission, a node that died at once would
                           # otherwise reset the count at every submission and be submitted again without end
CLUSTER_RESTART_S = 600.0  # a live job on a cluster lane that ended finished (not failed: _retry counts those) is
                           # submitted again at most this long after its last submission


LOCAL_RAN_S = 120.0        # the same on this machine: running this long since its start. "Running" alone reset the
                           # count at the first tick that saw the job, so one that died 15 - 30 s after every start
                           # (a GPU fault at its first movie, a start that cannot work) was started again without end


def _ran(j: Job) -> bool:
    """The job runs and has really run: on this machine, for LOCAL_RAN_S since its start; on a cluster lane, the node
    started it at least CLUSTER_RAN_S ago (its run_started after its submission)."""
    if j.status != "running":
        return False
    if _jobs._local(j):
        st = float(j.params.get("run_started") or 0)
        return st > 0 and time.time() - st >= LOCAL_RAN_S
    sub, st = float(j.params.get("cluster_submitted") or 0), float(j.params.get("run_started") or 0)
    return sub > 0 and st >= sub - 60 and time.time() - st >= CLUSTER_RAN_S


def _cluster_brake(t: _ticker._Tick, j: Job) -> tuple[str, float] | None:
    """A live job on a cluster lane that ended finished soon after its submission (a node that does nothing, a session
    ended and started again): submitted again only CLUSTER_RESTART_S after its last submission - (why, seconds) - else
    None. Failures are counted by _retry; the lane's max_submits_day bounds the rest."""
    from ..cluster import lane_of
    if j.status != "finished" or lane_of(j) is None:
        return None
    left = float(j.params.get("cluster_submitted") or 0) + CLUSTER_RESTART_S - time.time()
    if left <= 0:
        return None
    return (f"{j.name} ended on the cluster lane {lane_of(j)['name']} soon after it was submitted: submitted again at "
            f"{time.strftime('%H:%M', time.localtime(time.time() + left))} (at most every "
            f"{CLUSTER_RESTART_S / 60:.0f} min)", left)


def _cluster_wait(t: _ticker._Tick, j: Job, new: int, over: bool, joined: bool = False) -> tuple[str, float] | None:
    """A movie stage's finished job on a cluster lane with `new` movies / micrographs to do: (why it waits, seconds until
    it goes) - or None: queue it now. Every run there is a submission (with movie_parts, several), and a job there
    cannot run live (its node works on a copy of the catalog): queued again as soon as its last run had ended and one
    movie had come, MotionCtf -> Pick -> Extract of EMPIAR-13411 on a cluster's LSF lane were submitted about once a
    minute while a DownloadEMPIAR added movies (108 submissions, 4 parts each). So it goes again
    once the lane's live_batch new ones wait, or live_every_s after its last submission, and once more for the rest
    when the collection is over; with the stage before it (joined: queued now, one submission) at once."""
    from .. import lanes
    from ..cluster import lane_of
    if _jobs._local(j) or over or joined or j.status != "finished" or new <= 0:
        return None
    try:
        lane = lanes.get(t.p, lane_of(j)["name"])
    except lanes.LaneError:
        return None                                  # (queued: submit() fails it with the lane's reason)
    every, batch = int(lane.get("live_every_s") or 0), int(lane.get("live_batch") or 0)
    last = float(j.params.get("cluster_submitted") or 0)
    left = last + every - time.time()
    if (batch and new >= batch) or left <= 0:
        return None
    return (f"{new:,} new: on the cluster lane {lane['name']} it is submitted again at most every {every / 60:.0f} min "
            f"(next at {time.strftime('%H:%M', time.localtime(last + every))})"
            + (f" or once {batch:,} new wait" if batch else "") + ", and for the rest when the collection is over", left)


def _adopt(t: _ticker._Tick, k: str, j: Job | None):
    """A stopped stage whose job runs - started on its own page after the stop, or running before the stage was ever
    started (a MotionCtf on a card that said "stopped") - runs with it: its card says so, and the
    session hands it pause and end. Not a job still stopping (live_stop, or started before the stop)."""
    s = t.st[k]
    if s["state"] != "stopped" or j is None or j.status != "running" or j.params.get("live_stop") or \
            float(j.params.get("run_started") or 0) <= float(s.get("stopped_at") or 0):
        return
    if s.get("stopped_attempt") and j.params.get("run_attempt") == s["stopped_attempt"]:
        return                                   # (the very run the Stop was for - its start was under way and wrote
                                                 # its time after the Stop: still stopping, or its stop failed and
                                                 # the card says so. A start on its page since is another attempt)
    t.adopt(k)
    t.note(f"{_state.NAMES[k]}: {j.name} runs - the stage runs with it")


def _can_live(project: Project, j: Job) -> bool:
    return j.type in _state.LIVE_MOVIE and _jobs._keeps_running(project, j)


def _gate_left(t: _ticker._Tick, k: str, j: Job) -> int:
    """Micrographs the stage before k made that k will never take, by the pick job's Curate / Starred / Best
    micrographs job (the micrograph gate): for the Pick, the motion job's micrographs it rejects that were not picked
    before (the chain never writes picks for them); for the Extract, the micrographs picked before the gate rejected
    them and not extracted yet (they never will be). Counting them as left re-queued a finished live Pick at every
    tick once the collection was over, and its Extract, the last 2D round and the last refinement never came. 0 when
    there is no such job or it has not run."""
    from ..pipeline import gate_of
    pk = j if k == "pick" else t.job("pick")
    if pk is None or (k == "extract" and int(j.params.get("picks") or 0) != pk.id):
        return 0
    g = gate_of(t.p, [pk])
    n = _control.gate_numbers(t.p, g, t.job("motion"), pk, j if k == "extract" else None)
    return int(n.get("rejected_unpicked" if k == "pick" else "picked_rejected_unextracted") or 0)


def _extra_picker(t: _ticker._Tick, x: Job, over: bool, n_mc):
    """One of the pick stage's extra pickers (options also): live as the stage's own job (_chain_live's rules, its
    failures counted apart: also_fails), started again while the stage runs - not one stopped on its own page."""
    s = t.st["pick"]
    t.make_live("pick", x)
    x = t.p.job(x.id)
    if x.status in ("running", "queued"):
        if bool(x.params.get("live_end")) != over:
            t.p.set_params(x, live_end=over)
        return
    if s["state"] != "running" or x.status not in ("finished", "failed", "cancelled") or _jobs._user_stopped(t.p, x, s):
        return
    c = _counts._count(t.p, "pick", x).get("done", 0)
    left = max(0, (n_mc or 0) - c) if n_mc is not None else 0
    if x.status == "finished" and over and left:      # (micrographs it leaves out on purpose - a gate, its limits -
        from ..pipeline import pending                 # are not work left: what it would still do decides)
        pv = pending(t.p, x)
        left = 0 if pv is not None and not pv["todo"] else left
    if x.status == "finished" and over and not left:
        return
    fails = dict(s.get("also_fails") or {})
    n = int(fails.get(str(x.id)) or 0)
    if x.status == "failed":
        if n >= _state.MAX_RETRIES:
            if not s.get("also_gave_up"):
                t.set("pick", also_gave_up=True)
                t.note(f"Pick: {x.name} failed {n} times in a row - not started again (▶ on the stage tries again)")
            return
        fails[str(x.id)] = n + 1
    elif str(x.id) in fails:
        fails.pop(str(x.id))
    if _yield_hold(t, x, True):                       # (gave the GPU up: not before the job it gave it to)
        return
    with t.acting("pick") as ok:
        if not ok or x.id not in [int(i) for i in ((_state.load(t.p)["stages"].get("pick") or {}).get("options") or {})
                                  .get("also") or []]:
            return                                    # (stopped, or no longer one of the pickers: not started again)
        if x.type in _state.RESUMABLE and x.status in ("failed", "cancelled"):
            from ..scheduler import resume_job
            try:
                resume_job(t.p, x, log=t.log, alone=True)   # (alone: never the stage's stopped Motion & CTF with it)
            except ValueError:
                return
        else:
            t.p.set_status(x, "queued")
        _jobs._make_live(t.p, "pick", t.p.job(x.id), s["state"])     # (under acting: not t.make_live, which locks again)
        t.p.set_params(t.p.job(x.id), live_end=over, live_stop=False, live_replaced=False, live_yield=False,
                       live_regate=False, live_restart=False)   # (the session's own stops: cleared once resumed)
    t.set("pick", also_fails=fails or None)
    t.note(f"Pick: {x.name} (merged with the stage's picker) started again")


def _lineage(t, k: str, j: Job, imp: Job | None, up: Job | None) -> str | None:
    """The motion stage's job on other movies than the import stage's Import (chosen while the line was stopped: set_stage
    refuses the change while it runs): it would process another collection. Said on the card and the stage waits.
    Pick and Extract are not judged here: a motion switch starts the pickers again on the new micrographs
    (livestream._pickers_on, _learned_picker) and the Extract follows its picker (_rewire_extract)."""
    if k == "motion" and imp is not None and j.type == "MotionCtf" and not _control._imported(j):
        mv = int(j.params.get("movies") or 0)
        if mv and mv != imp.id:
            return (f"{j.name} corrects the movies of {_job_name(t.p, mv)}; the import stage has {imp.name}: choose a "
                    "Motion & CTF job on its movies (+ new), or set the import stage back")
    return None


def _job_name(p, i) -> str:
    try:
        return p.job(int(i)).name
    except (KeyError, ValueError, LookupError):
        return f"job {int(i):03d}"


def _merge_tick(t: _ticker._Tick, pk: Job | None, over: bool, n_mc) -> Job | None:
    """The pick stage with more pickers (options also): each kept live (_extra_picker), and one MergePicks job (follow:
    beside them) of the stage's picker and these, made again when the pickers or the merge options change; it is what
    the extract stage cuts. None: no extra picker (a merge job left from before is stopped)."""
    from ..mergepicks import todo
    s = t.st["pick"]
    o = s["options"]
    also = [int(x) for x in o.get("also") or []]
    old = None
    if s.get("merge_job"):
        try:
            old = t.p.job(int(s["merge_job"]))
        except (KeyError, ValueError, LookupError):
            old = None
    if not also or pk is None or pk.type not in _control.MERGE_PICKERS:
        if old is not None:
            _replace._retire(t.p, old.id, any_job=True)         # (a follow job, not live: stopped all the same)
            t.set("pick", merge_job=None)
            t.note(f"Pick: one picker again - {old.name} stopped, Extract cuts {pk.name if pk else 'the stage'}'s picks")
        return None
    extras = []
    if pk is not None:
        from ..mergepicks import _motion
        mc = getattr(_motion(t.p, pk), "id", None)
        for i in also:
            try:
                x = t.p.job(i)
            except (KeyError, ValueError, LookupError):
                continue
            if x.id == pk.id or getattr(_motion(t.p, x), "id", None) != mc:
                t.why("pick", f"{x.name} is not merged: " + ("it is the stage's own picker" if x.id == pk.id else
                              "it picks other micrographs than the stage's picker"))
                continue                              # (the stage's picker or Motion & CTF job changed since)
            extras.append(x)
    if (not extras or pk is None or pk.type not in _control.MERGE_PICKERS) and old is not None:
        _replace._retire(t.p, old.id, any_job=True)
        t.set("pick", merge_job=None)
        t.note(f"Pick: one picker again - {old.name} stopped, Extract cuts {pk.name if pk else 'the stage'}'s picks")
        return None
    if not extras:
        return None
    for x in extras:
        _extra_picker(t, x, over, n_mc)
    want = [pk.id] + [x.id for x in extras]
    rule, need = str(o.get("merge_rule") or "rank"), int(o.get("merge_min_sources") or 1)
    m = old
    if m is None or m.status == "deleted" or [int(i) for i in m.params.get("picks") or []] != want or \
            m.params.get("rule") != rule or int(m.params.get("min_sources") or 1) != need:
        if not t.act("pick"):
            t.why("pick", None, pending="merge the pickers' picks")
            return m
        from ..scheduler import cancel, queue_job
        try:
            new = queue_job(t.p, "MergePicks", {"picks": [str(i) for i in want]}, dict(rule=rule, min_sources=need),
                            params=dict(follow=True))
        except ValueError as e:                       # (refused: said on the card, not raised on every tick)
            t.why("pick", f"the pickers' picks are not merged: {e}")
            return m
        if m is not None:
            _replace._retire(t.p, m.id, any_job=True)
        t.set("pick", merge_job=new.id, merge_fails=None, merge_gave_up=None)
        t.flush()                                     # (its number in live.json: a Stop from now on cancels it)
        now = _state.load(t.p)["stages"].get("pick") or {}
        if now.get("state") != "running" or [int(i) for i in (now.get("options") or {}).get("also") or []] != also:
            try:                                      # a Stop / another set of pickers while it was being made
                cancel(t.p, t.p.job(new.id))
            except (ValueError, PermissionError, KeyError):
                pass
            t.note(f"Pick: changed while {new.name} was being queued - it is not started")
            return None
        t.note(f"Pick: {new.name} merges the picks of {', '.join(f'{i:03d}' for i in want)} by best peak ({rule})")
        return t.p.job(new.id)
    if m.status in ("finished", "failed", "cancelled") and s["state"] == "running" and not m.params.get("live_replaced"):
        runs = any(t.p.job(i).status in ("running", "queued") for i in want)
        n = int(s.get("merge_fails") or 0)
        failed = m.status == "failed"                # (read before it is queued: set_status changes m - the count
        if (runs or todo(t.p, m)) and n < _state.MAX_RETRIES:      # was never written, a failing merge queued for ever)
            with t.acting("pick") as ok:
                if ok:
                    t.p.set_status(m, "queued")
                    t.set("pick", merge_fails=(n + 1) if failed else None)
        elif (runs or todo(t.p, m)) and m.status == "failed" and not s.get("merge_gave_up"):
            # (given up: said - the Extract waits on a failed merge job and the card showed no reason)
            err = str(t.p.summary_of(m).get("error") or "failed")[:200]
            msg = (f"{m.name} (merging the pickers' picks) failed {n} times in a row, not started again: {err} - "
                   "nothing more is extracted until it runs (fix it, then ▶ on the Pick stage)")
            t.set("pick", merge_gave_up=msg)
            t.note(f"Pick: {msg}")
    return t.p.job(m.id)


YIELD_HOLD_S = 120.0    # a movie chain that gave the GPU to a waiting job with movies left waits this long at most
#                         for that job's start before it is queued again (_chain_live)
INPUT_GONE_S = 900      # _input_gone: how long the stage above has been ended for good before its card says so


def _input_gone(t, k: str) -> str | None:
    """Why the job of movie stage k waits for an input nobody will start again, the collection being over: the stage
    above has a job that ended unfinished INPUT_GONE_S ago (not one that made room on its GPU) and its stage failed for
    good (terminal_failure; not gave_up - a disk / memory wait goes on by itself) or was stopped or paused. A live job
    ends only once its input finished (pipeline.input_done: it may be resumed), so its worker holds its GPU slot until
    someone looks: the card says so (said, not decided: ending it here missed restarts, cluster workers, merged and
    learned pickers - a review of the automatic end). None otherwise."""
    upk = {"pick": "motion", "extract": "pick"}.get(k)
    if upk is None:
        return None
    us, uj = t.st[upk], t.job(upk)
    if uj is None or uj.status not in ("failed", "cancelled") or uj.params.get("live_yield"):
        return None
    if not (us.get("terminal_failure") or us["state"] != "running"):
        return None
    if time.time() - _jobs._ended_at(t.p, uj) < INPUT_GONE_S:
        return None
    return (f"{uj.name} ({_state.NAMES[upk]}) {uj.status} and "
            + ("will not be started again" if us["state"] == "running" else f"its stage is {us['state']}"))


def _chain_live(t: _ticker._Tick, k: str, j: Job, over: bool, n_prev, c: int):
    """A movie stage whose job runs live (pipeline._live): one job for the whole session that does what its input has
    made so far and waits for more, whatever its input does - running, finished, paused, stopped or not started -, so
    a stopped stage holds back, fails or stops none of the others. While the stage runs its job runs: started, or the
    same job resumed (scheduler.resume_job: what it did kept) when it has ended (finished, failed, stopped with
    another job) - unless the collection is over and it has done all its input has. Its pause, and the end of the
    collection (live_end: it ends once its input has finished and it has done everything), are handed to the running
    job. A job stopped on its own page pauses the stage (▶ resumes that same job); one that failed is started again only
    for a transient failure (_retry). Returns (stage, job, new) when it was queued again."""
    s = t.st[k]
    t.make_live(k, j)
    j = t.p.job(j.id)
    if j.status in ("running", "queued"):
        if bool(j.params.get("live_end")) != over:
            t.p.set_params(j, live_end=over)
        if _ran(j):
            t.set(k, fails=None, gave_up=None)
        gone = _input_gone(t, k) if over and j.status == "running" else None
        t.why(k, None if gone is None else (
            f"the collection is over and {gone}: {j.name} waits for it and holds its GPU slot - ▶ that stage to go "
            f"on, or stop this one to end it with what it has"))
        return None
    if s["state"] != "running":                       # paused / stopped: its job is not started again
        t.why(k, None)
        return None
    if _jobs._user_stopped(t.p, j, s):
        t.set(k, state="paused", auto_paused=True)
        t.note(f"{_state.NAMES[k]}: {j.name} was stopped on its page - the stage is paused (▶ resumes it)")
        return None
    up = t.job("pick") if k == "extract" else None
    if up is not None and j.status == "cancelled" and up.status not in ("running", "queued") and \
            str(t.p.summary_of(j).get("error") or "") == f"stopped with {up.name}":
        # stopped with its Pick (pipeline._stopped_with), which is still stopped: started alone it held a GPU slot
        # waiting for picks, and the Pick, given ▶, then waited for a slot. It waits without one and starts again
        # once its Pick runs (the same tick that queues the Pick: stages go in order)
        t.why(k, f"{j.name} waits for {up.name} to run again (it was stopped with it)")
        return None
    bad = [m for m, n in (j.params.get("unreadable") or {}).items() if int(n) >= 2] if k == "motion" else []
    left = max(0, (n_prev or 0) - c - len(bad)) if n_prev is not None else 0
    if left and j.status in ("finished", "failed", "cancelled"):     # what it has left by its own rules: not the
        pv = _pending(t.p, j, c, n_prev)          # micrographs its gate / panel limits leave out, purged, unreadable
        if pv is not None:                        # ones (pipeline.pending; the card says which and why)
            left = pv["todo"]
    if j.status == "cancelled" and j.params.get("live_yield"):
        from ..pipeline import input_done
        up = t.job({"pick": "motion", "extract": "pick"}.get(k, "import"))
        if not left and not (over and input_done(up)):
            t.why(k, f"{j.name} released the GPU and will resume when new data arrives")
            return None
        why = _yield_hold(t, j, left)
        if why:
            t.why(k, why)
            return None
    if j.status == "finished" and over and not left:
        t.why(k, None)
        return None
    if j.status not in ("finished", "failed", "cancelled"):            # waiting (e.g. a Pick without a diameter)
        w = t.p.summary_of(j).get("waiting")
        t.why(k, f"{j.name} waits for you" + (f": {w}" if w else f" ({j.status})"))
        return None
    fails = _jobs._retry(t, k, j)
    if fails is None:
        t.why(k, None)
        return None
    if _idle_brake(t, k, j, c, n_prev):
        return None
    wait = _cluster_brake(t, j)
    if wait is not None:
        t.why(k, wait[0], eta_s=wait[1])
        return None
    with t.acting(k) as ok:                                # (a Stop meanwhile: before this or after the queueing)
        if not ok:
            t.why(k, None, pending=f"start {j.name} again (live)")
            return None
        from ..livestream import take_new_settings          # (settings given "from now on" while it ran: taken now
        if take_new_settings(t.p, j):                      # that it has stopped - _from_now_on)
            j = t.p.job(j.id)
            t.note(f"{_state.NAMES[k]}: {j.name} goes on with its new settings")
        if j.type in _state.RESUMABLE and j.status in ("failed", "cancelled"):
            from ..scheduler import resume_job              # the same job: what it did kept, its last outputs checked
            try:                                           # (failed - killed for memory, its process gone: with the
                resume_job(t.p, j, log=t.log, alone=not _killed_with_chain(t, j))   # jobs that ran in its process, as ONE
                # chain process again; one process per stage held three copies of the runtime - 3.6 + 2.1 + 1.4 GB
                # in a 10 GB limit, a fault replay)
            except ValueError as e:                        # e.g. its process is still ending: the next tick
                t.why(k, str(e))
                return None
        else:
            t.p.set_status(j, "queued")
        _jobs._make_live(t.p, k, t.p.job(j.id), s["state"])     # (under acting: its state read there)
        t.p.set_params(t.p.job(j.id), live_end=over, live_stop=False, live_replaced=False, live_yield=False,
                       **({"live_regate": False} if j.params.get("live_regate") else {}),
                       **({"live_restart": False} if j.params.get("live_restart") else {}))
    t.set(k, fails=fails or None, once=False if s.get("once") else s.get("once"))
    _started_again(t, k, j, c, n_prev)
    t.why(k, None)
    return (k, t.p.job(j.id), left)


def _yield_hold(t, j: Job, left) -> str | None:
    """Why a movie job that gave the GPU up (live_yield: an exclusive GPU's backlog, _yield_movies) with work left is
    not queued again yet, or None: queued first, it took the GPU back before the job it gave it to (the queue goes by
    job number). It waits while that job is still queued - another project's job (a key, its start not read here) the
    whole time -, for at most YIELD_HOLD_S, so a job that cannot start for another reason does not stop it."""
    w = j.params.get("live_yield")
    if not left or not w or isinstance(w, bool) or j.status != "cancelled" \
            or time.time() - _jobs._ended_at(t.p, j) >= YIELD_HOLD_S:
        return None
    if not isinstance(w, int):
        return f"{j.name} released the GPU for another project's job and goes on within {YIELD_HOLD_S:.0f} s"
    try:
        wj = t.p.job(w)
    except Exception:                            # noqa: BLE001 - (deleted meanwhile: no one to wait for)
        return None
    return f"{j.name} released the GPU for {wj.name} and goes on once {wj.name} has started" \
        if wj.status == "queued" else None


def _killed_with_chain(t, j: Job) -> bool:
    """j's process was killed (for memory or by a signal, or it ended without finishing) and other movie-stage jobs of the session
    ran in that same process (one chain): they are resumed together, as one process again (resume_job not alone)."""
    from ..oomguard import killed_by_signal
    if j.status != "failed":
        return False
    err = str(t.p.summary_of(j).get("error") or "")
    if not (killed_by_signal(err) or err.startswith("the process ended without finishing")):
        return False
    pid = j.params.get("run_pid")
    for k in _state.MOVIE_STAGES:
        o = t.job(k)
        if o is not None and o.id != j.id and pid and o.params.get("run_pid") == pid and o.status == "failed":
            return True
    return False


def _pending(project: Project, j: Job, *counts) -> dict | None:
    """pipeline.pending (what a movie stage's job has left by its own rules), kept PENDING_TTL_S for the same job,
    counts (its done, its input's) and gate revision (the panel's limits saved, the gate's verdicts): the tick and the
    cards ask it every few seconds. None when it cannot tell (another job type, an error): the counts decide, as before."""
    from .. import pipeline as pl
    try:
        key = counts + (pl._gate_revision(project, [j], pl.gate_of(project, [j])),)
    except Exception:                               # noqa: BLE001 - (a gate job gone: judged below without caching)
        key = None
    ck, now = (project.root, j.id), time.time()
    e = _pend.get(ck)
    if key is not None and e is not None and e[1] == key and now - e[0] < _state.PENDING_TTL_S:
        return e[2]
    try:
        v = pl.pending(project, j)
    except Exception:                               # noqa: BLE001 - the counts decide (and _idle_brake is the floor)
        v = None
    if len(_pend) > 64:
        _pend.clear()
    _pend[ck] = (now, key, v)
    return v


_pend: dict = {}                                # (root, job id) -> (when, key, pipeline.pending)


def _started_again(t: _ticker._Tick, k: str, j: Job, c: int, n_in):
    """The stage's job started again by the session: counted in a row while its done count and its input's stay the
    same (_idle_brake)."""
    idle = t.st[k].get("idle") or {}
    same = idle.get("job") == j.id and idle.get("done") == c and idle.get("input") == n_in
    t.set(k, idle=dict(job=j.id, done=c, input=n_in, n=(int(idle.get("n") or 0) + 1) if same else 1))


def _idle_brake(t: _ticker._Tick, k: str, j: Job, c: int, n_in) -> bool:
    """True when the stage's job was started again IDLE_RESTARTS times in a row by the session and did nothing each
    time (its done count and its input's unchanged since): it is not started again - whatever the session and the job
    disagree about, never a restart loop -, and the card says so (gave_up: its stall line). ▶ clears it."""
    s = t.st[k]
    idle = s.get("idle") or {}
    if idle.get("job") != j.id or idle.get("done") != c or idle.get("input") != n_in or \
            int(idle.get("n") or 0) < _state.IDLE_RESTARTS:
        return False
    if j.status == "failed":
        t.give_up(k, j)
    n = int(idle["n"])
    msg = (f"{j.name} was started again {n} times in a row and did nothing ({c:,} done"
           + (f" of {n_in:,}" if n_in is not None else "") + "): not started again - ▶ to try once more")
    if s.get("gave_up") != msg:
        t.set(k, gave_up=msg)
        t.note(f"{_state.NAMES[k]}: {j.name} did nothing in {n} starts in a row - not started again (▶ to try once more)")
    t.why(k, None)
    return True


def _never_ran(project: Project, j: Job) -> bool:
    """A job marked failed by the reaper (its process gone) that never ran in that process: its run log not written
    since it was marked running - e.g. marked running under a chain's process that did not take it (the race of a chain
    queued while the queue started its first job). Not a failure of the stage: it is queued again, not counted."""
    if j.status != "failed" or not str(project.summary_of(j).get("error", "")).startswith(
            "the process ended without finishing"):
        return False
    t0 = j.params.get("run_started")
    try:
        return t0 is not None and os.path.getmtime(j.log_path) < float(t0)
    except OSError:
        return t0 is not None


def s_state(t: _ticker._Tick, k: str) -> str:
    return t.st[k]["state"]


def _quiet_s(project: Project, ex: Job) -> float | None:
    """Seconds since the Extract job last added particles (its newest catalog row), None while it has none."""
    with project._db() as c:
        last = c.execute("SELECT MAX(created) FROM chunks WHERE job_id=?", (ex.id,)).fetchone()[0]
    return None if last is None else max(0.0, time.time() - float(last))


def _cluster_forms() -> bool:
    """The Live 2D additions (a requested stream on the running Live extraction, the forms' prefill, automatic lanes)
    are on only with cluster lanes in the user's lanes.yaml; without them everything is as before."""
    from ..lanes import user_clusters
    return user_clusters()


def running_live_extract(project, inputs):
    """Only a direct Extract input that is running Live now (None without cluster lanes: _cluster_forms)."""
    from ..jobinputs import join_list, parse_ref
    if not _cluster_forms():
        return None
    ref = inputs.get("particles")
    refs = join_list(ref)
    if refs is not None:
        if len(refs) != 1:
            return None
        ref = refs[0]
    try:
        ex = project.job(parse_ref(ref)[0])
    except (LookupError, ValueError):
        return None
    return ex if ex.type == "Extract" and ex.status == "running" and _jobs._is_live(ex) else None


def requested_stream(project, job_type, inputs, settings):
    """Use the same boolean spellings as jobspec.coerce."""
    from ..jobspec import TRUE_WORDS
    return (job_type == "Class2D" and str((settings or {}).get("stream")).strip().lower() in TRUE_WORDS
            and running_live_extract(project, inputs) is not None)


def queue_user_job(project, job_type, inputs, settings, label, lane=None, params=None):
    """queue_job, and a requested stream on the running Live extraction (requested_stream) made the 2D stage's job."""
    from ..scheduler import queue_job
    if not requested_stream(project, job_type, inputs, settings):
        return queue_job(project, job_type, inputs, settings, label, lane=lane, params=params)
    settings = dict(settings, stream=True)
    with stream_stage(project, job_type, inputs, settings, lane, params) as (extra, assign), project.transaction():
        return assign(queue_job(project, job_type, inputs, settings, label, lane=lane, params=extra))


@contextmanager
def stream_stage(project, job_type, inputs, settings, lane, params):
    """A requested stream: checked (its lane, the current Live extraction) under the queue's
    hold and the session's lock; yields (params with the stage's controls, assign): assign(job) gives it the stage
    before a queue sees it. A stage job still at work (the running continuous 2D, ⚙ on its card) is replaced as the
    Live page's stage assignment replaces it: retired by assign once the new job is committed, never before it exists."""
    from ..cluster import check_queueable, lane_code_problem
    from ..scheduler import HOLD
    if why := lane_code_problem(project, check_queueable(project, job_type, lane, settings)):
        raise ValueError(why)
    later: list = []                                  # (run once the queue's hold and the session's lock are free)
    with HOLD, _state._locked(project):
        t = _ticker._Tick(project, None)
        ex = running_live_extract(project, inputs)
        if not ex or t.st["extract"]["job"] != ex.id or "class2d" not in _state._stages(t.d):
            raise ValueError("Choose the current Live extraction for continuous 2D")
        s = t.st["class2d"]
        if why := _replace._shares_submission(project, _state._stage_job(project, s)):
            raise ValueError(why)
        n = _counts._so_far(project, ex)[1]
        controls, hold, *_ = _class2d._class2d_controls(t, ex, None, n, s["options"])
        extra = {**_gpus._share_params(project, None, "class2d"), **(params or {}), **controls,
                 "live": True, "live_extracted": n, "live_paused": hold or s["state"] == "paused"}

        def assign(j):        # (the former job marked in the transaction, stopped after the commit: _replace_later)
            d = _control._set_stage(project, "class2d", j.id, None, None, dict(continuous=True),
                           retire=lambda p, old: _replace._replace_later(p, old, later))
            if "first_at" in t.put["class2d"]:          # (an early first round earned now stays earned)
                d["stages"]["class2d"]["first_at"] = s["first_at"]
                _state.save(project, d)
            made.append(j.id)
            return project.job(j.id)
        made = []
        yield extra, assign
        if made:                                 # (a person's change to the stage - its job form - in the audit trail,
            _control._audit_stage(project, _state.load(project), "class2d", made[0], None, None,    # as set_stage's)
                                  dict(continuous=True), False)
    for f in later:
        f()


_retiring: dict = {}     # (project root, job id) -> (since, failed stops, why): a replaced 2D job being stopped here
_sweep_errors: dict = {}  # project root -> the last error of _sweep_replaced said on the Live card (said once)
