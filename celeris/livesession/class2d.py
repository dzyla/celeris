# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Continuous 2D classification: its rounds, controls and the first round. Part of the Live session
(livesession/__init__.py)."""
from __future__ import annotations

import math
import time

from ..project import Job, Project
from . import control as _control
from . import counts as _counts
from . import gpus as _gpus
from . import jobs as _jobs
from . import movies as _movies
from . import replace as _replace
from . import select as _select
from . import state as _state
from . import ticker as _ticker

__all__ = ("_ago_txt", "_class2d_controls", "_class2d_live", "_continuous", "_first_round", "_first_text", "_gated",
           "_input_of", "_on_extract", "_queue_live_round", "_regate_2d", "_round_of", "_t_class2d",)
# (the names this part owns: livesession/__init__.py forwards them)


def _first_round(t: _ticker._Tick, ex: Job, n: int, o: dict) -> tuple[int, str | None]:
    """(particles, reason) at which 2D's first round on ex starts: min_particles; or n, now, once no particle has been
    extracted for first_after_s and n >= min_first - the collection paused or ended (reason: what was seen). Sticky
    per extraction (stage field first_at): a round started on what there was is not put back to min_particles when
    particles come again. The 24-movie beta-gal replay (5,076 particles at 6 movies a minute, the last at 245 s) saw its
    first 2D classes at 905 s, after the end-of-collection wait (end_after_s 600), and none at all with a longer one."""
    need = max(1, int(o["min_particles"]))
    fa = t.st["class2d"].get("first_at")
    if isinstance(fa, list) and len(fa) == 2 and int(fa[0]) == ex.id and int(fa[1]) < need:
        return int(fa[1]), "earlier: the extraction had paused"
    if n >= need:
        return need, None
    lo, after = int(o.get("min_first") or 0), float(o.get("first_after_s") or 0)
    if after <= 0 or n < max(1, lo):
        return need, None
    q = _movies._quiet_s(t.p, ex)
    if q is None or q < after:
        return need, None
    t.set("class2d", first_at=[ex.id, n])
    return n, f"no particle extracted for {_counts._ago(q)}"


def _first_text(o: dict, n: int) -> str:
    """The card's line while 2D waits for its first round."""
    after, lo = float(o.get("first_after_s") or 0), int(o.get("min_first") or 0)
    return (f"the first round at {int(o['min_particles']):,} particles extracted ({n:,} now)"
            + (f", or on what there is (at least {lo:,}) once none has come for {_counts._ago(after)}" if after > 0 else ""))


def _t_class2d(t: _ticker._Tick):
    """2D: a new round when the extraction has grown - counted from the catalog, so while movies keep arriving (the
    Extract job is queued again at every tick then, and its summary has the count of its last run's end). The round
    classifies a Select job of the particles extracted so far: that has finished, the Extract job may not; not those
    of micrographs the micrograph gate leaves out now (picked before it did: _gated). The particle filter (rules on any particle / micrograph value) makes that Select job when it has rules, so each round has one
    gate job and the rules may change between rounds; a gate with rules that is not running holds 2D back."""
    ex, c2 = t.job("extract"), t.job("class2d")
    if _movies._cluster_forms():
        try:
            _replace._sweep_replaced(t)              # (a replaced 2D job still at work: stopped)
            _movies._sweep_errors.pop(t.p.root, None)
        except _ticker._Halted:
            raise
        except Exception as e:  # noqa: BLE001 - a cleanup's error never holds the 2D stage back; said once
            why = f"2D classes: the stop of replaced 2D jobs failed ({type(e).__name__}: {e}); the next tick tries again"
            if _movies._sweep_errors.get(t.p.root) != why:
                _movies._sweep_errors[t.p.root] = why
                t.note(why)
    _movies._adopt(t, "class2d", c2)
    if t.st["class2d"]["state"] != "running":
        t.why("class2d", None)              # (stopped / paused: no stale "round N ..." line)
        return
    if ex is None:
        t.why("class2d", "waiting for the Extract stage's job")
        return
    n = _counts._so_far(t.p, ex)[1]
    o = t.st["class2d"]["options"]
    rate = _counts._rate(t.p, ex)
    t.set("extract", rate=None if rate is None else round(rate * 60, 1))
    if c2 is not None and c2.status == "cancelled" and _jobs._user_stopped(t.p, c2, t.st["class2d"]):
        t.set("class2d", state="paused", auto_paused=True)
        t.note(f"2D classes: {c2.name} was stopped on its page - the stage is paused (▶ to go on)")
        return
    if _continuous(t, "class2d", c2):
        return _class2d_live(t, ex, c2, n, o)
    if _jobs._busy(c2):
        t.why("class2d", f"{c2.name} {c2.status}")
        return
    last = int(c2.params.get("live_extracted") or t.p.summary_of(c2).get("particles") or 0) \
        if c2 is not None and c2.status in ("finished", "failed") and _on_extract(t.p, c2, ex) else 0
                                                 # failed: again once it has grown; on another extraction: from 0
    first, early = _first_round(t, ex, n, o) if last == 0 else (0, None)
    target = first if last == 0 else max(last + 1, math.ceil(o["grow"] * last))
    go = t.st["gate"]["options"]
    regions = go.get("regions") or []
    rules = go["rules"] or regions                  # (truthy: the gate has something to test)
    gate = t.st["gate"]
    rej = int(gate.get("rejected_at") or 0)
    if rules and rej:                            # nothing passed the gate at rej extracted: again once grown
        target = max(target, math.ceil(o["grow"] * rej))
    final = n > last and n > 0 and _select._collection_over(t) and ex.status == "finished"   # (the last round, or the only
                                                                   # one: a short collection never reached min_particles)
    dead = c2 is not None and c2.status == "failed" and last and n <= last and _select._collection_over(t) and \
        ex.status == "finished"                  # the last round failed and no particle will come: no later round
    if dead and not _jobs._ended_since(t.p, c2, t.st["class2d"]):
        final = True                             # (▶ pressed since it failed: once more on the same particles)
    elif dead:
        err = str(t.p.summary_of(c2).get("error") or "failed")[:200]
        t.why("class2d", f"{c2.name}, the last 2D round, failed: {err} - no more particles will come (the collection "
                         "is over): see its log, change the 2D settings if needed, then ▶ to run it again", stall=True)
        return
    if n < target and not final:
        eta = None if not rate else (target - n) / rate
        t.why("class2d", (_first_text(o, n) if last == 0 else f"next round at {target:,} particles extracted ({n:,} now)")
              + (" - nothing passed the particle filter last time" if rules and rej else ""), eta)
        return
    if not t.act("class2d"):
        t.why("class2d", None, pending=f"start a round on {n:,} particles")
        return
    if rules and gate["state"] != "running":
        t.why("class2d", f"{n:,} particles ready, but the particle filter (with rules) is {gate['state']}")
        return
    _jobs._can_make(t.p, "Class2D", c2, o["settings"], o.get("lane"))
    uids, gated = _gated(t, ex, _counts._extracted_uids(t.p, ex))
    if gated:
        t.note(f"Micrograph gate: {gated:,} particles of micrographs it now leaves out are not classified")
    if rules:
        from ..filtersel import select_by_values
        try:
            src = select_by_values(t.p, ex, go["rules"], label=f"gate_of{ex.id:03d}", regions=regions,
                                   invert=bool(go.get("invert")), within=uids if gated else None)
        except ValueError as e:
            if "no particle" not in str(e):
                raise
            t.set("gate", rejected_at=n)
            t.note(f"Particle filter: none of {n:,} particles pass - 2D waits for more")
            t.why("class2d", f"none of {n:,} particles pass the particle filter")
            return
        t.set("gate", rejected_at=None)
        t.use("gate", src)
        t.note(f"Particle filter: {t.p.summary_of(src)['particles']:,} of {n:,} particles pass")
    else:
        if len(uids) == 0:
            t.why("class2d", "no particles yet" if not gated else "every particle so far is of micrographs the "
                  "micrograph gate leaves out")
            return
        src = t.p.select(ex, uids, label=f"live_of{ex.id:03d}",
                         note=f"the {len(uids):,} particles of {ex.name} extracted so far (live 2D round)")
    new = _jobs._make(t.p, "Class2D", c2, o["settings"], o.get("lane"),
                params=dict(live_extracted=n, **_gpus._share_params(t.p, c2, "class2d", new=True)), particles=src.id)
    t.use("class2d", new)
    t.note(f"2D classes: {new.name} queued on {int(t.p.summary_of(src).get('particles') or n):,} particles"
           + (" (last round: the collection is over)" if n < target else
              f" (fewer than {int(o['min_particles']):,}: {early})" if early and last == 0 else ""))
    t.why("class2d", f"{new.name} queued")


def _gated(t: _ticker._Tick, ex: Job, uids):
    """The uids of these of the Extract job's particles whose micrograph the micrograph gate (the pick job's curate job)
    passes now, and how many were left out: a micrograph picked and extracted before the limits left it out gives no
    particle to the next 2D round."""
    import numpy as np
    from .. import curate as cu
    from ..pipeline import gate_of
    g = gate_of(t.p, [ex])
    if g is None or not len(uids):
        return uids, 0
    p = t.p.table(ex, "particles").read(["uid"])
    mv = np.asarray(p["movie"], np.int64)
    try:
        bad = cu.rejected(t.p, g, np.unique(mv).tolist())
    except (KeyError, ValueError, LookupError):
        return uids, 0
    if not bad:
        return uids, 0
    out = np.asarray(p["uid"], np.int64)[np.isin(mv, np.asarray(sorted(bad), np.int64))]
    keep = ~np.isin(np.asarray(uids, np.int64), out)
    return np.asarray(uids)[keep], int((~keep).sum())


def _continuous(t: _ticker._Tick, k: str, j: Job | None) -> bool:
    """The stage runs one job that keeps going (option continuous; on this machine, or on a cluster lane with live_long
    on: one long cluster job fed by the inbox), or a new job per round."""
    from ..cluster import long_lane
    from ..lanes import LOCAL
    o = t.st[k]["options"]
    if not o.get("continuous", True):
        return False
    lane = (j.params.get("lane") if j is not None else None) or o.get("lane") or None
    name = lane.get("name") if isinstance(lane, dict) else lane
    return name in (None, "", LOCAL) or long_lane(t.p, name)


def _ago_txt(t0) -> str:
    return "" if not t0 else f"{_counts._ago(time.time() - float(t0))} ago"


def _queue_live_round(project, job, remove, **params):
    """Resume the same job unless Stop cleared its suspension while this tick was checking resources."""
    with project.transaction():
        current = project.job(job.id)
        if current.status != job.status or (job.params.get("live_yield") and not current.params.get("live_yield")):
            return False
        project.set_params(current, live_yield=False, live_end=False, live_paused=False, **params)
        project.set_status(current, "queued", {k: v for k, v in project.summary_of(current).items() if k not in remove})
    return True


def _class2d_controls(t, ex, c2, n, o):
    """The same first round, gates and timing for a requested stream and the controller's own job."""
    go = t.st["gate"]["options"]
    rules, regions = go["rules"], go.get("regions") or []
    hold = bool(rules or regions) and t.st["gate"]["state"] != "running"   # a gate with rules not running holds 2D
    from ..pipeline import gate_of
    g = gate_of(t.p, [ex])                        # the micrograph gate: particles of micrographs it now leaves out
    first, early = _first_round(t, ex, n, o)
    want = dict(live_rules=list(rules), live_min=first, live_step=int(o["step"]),   # are not
                live_every_s=float(o["every_s"]), live_gate=g.id if g is not None else 0,          # classified
                live_cap=int(o.get("subset_cap", 0) or 0))
    if regions or c2 is not None and (c2.params.get("live_regions") or c2.params.get("live_invert")):
        want.update(live_regions=list(regions), live_invert=bool(go.get("invert")) and bool(regions))
    return want, hold, g, first, early


def _class2d_live(t: _ticker._Tick, ex: Job, c2: Job | None, n: int, o: dict):
    """Continuous 2D: one Class2D job (live, stream) on the Extract job itself, classifying round after round: the first
    at min_particles, the next once `step` new particles have come or `every_s` has passed with any, each from the last
    round's classes, the gate's rules and regions applied to every round (params live_rules / live_regions /
    live_invert); every round's classes, table and
    gallery are the job's results as it goes (the Select stage takes each round). It ends when the collection is over
    and the extraction has ended (live_end: one more round on what came last), or when stopped. The session only keeps
    its params in step with the stage: options, gate, pause, end."""
    want, hold, g, first, early = _class2d_controls(t, ex, c2, n, o)
    from ..pipeline import input_done
    over = _select._collection_over(t)
    if _jobs._is_live(c2) and c2.status in ("running", "queued") and not _on_extract(t.p, c2, ex):
        # the extract stage has a new job (the pick stage's changed): continuous 2D starts again on it. The old job ends
        # after a last round when its extraction has finished; one on an extraction that was stopped is stopped (it
        # would wait for that extraction for ever) - its rounds' classes stay its results
        old = _input_of(t.p, c2)
        if old is not None and input_done(old):
            if not c2.params.get("live_end"):
                t.p.set_params(c2, live_end=True)
                t.note(f"2D classes: {c2.name} ends (the extract stage now has {ex.name}); continuous 2D goes on there")
        else:
            _replace._retire(t.p, c2.id)
            t.note(f"2D classes: {c2.name} stopped (the extract stage now has {ex.name}); continuous 2D goes on there")
        t.why("class2d", f"{c2.name} ends: continuous 2D starts again on {ex.name}'s particles")
        return
    if c2 is not None and not _jobs._is_live(c2) and c2.status in ("queued", "waiting") and \
            int(c2.params.get("particles") or 0) == ex.id and not c2.params.get("lane"):
        # a Class2D made by hand on the live Extract and chosen for the stage: it would wait for that Extract to finish,
        # which it never does while the session runs - it becomes the stage's continuous job, settings as made
        t.p.set_params(c2, live=True, stream=True, live_extracted=n, **want,
                       **_gpus._share_params(t.p, c2, "class2d"))
        t.note(f"2D classes: {c2.name} classifies continuously - round after round on {ex.name}'s particles")
        c2 = t.p.job(c2.id)
    if _jobs._is_live(c2) and c2.status in ("running", "queued"):
        end = over and input_done(ex)
        upd = {k: v for k, v in dict(want, live_end=end, live_paused=hold).items() if c2.params.get(k) != v}
        if "live_gate" in upd:
            upd["live_gate_at"] = time.time()
        if upd:
            t.p.set_params(c2, **upd)
            if upd.get("live_end"):
                t.note(f"2D classes: the collection is over - {c2.name} ends after a last round on what came last")
        lv = t.p.summary_of(c2).get("live") or {}
        rnd = lv.get("round") or 0
        if _regate_2d(t, t.p.job(c2.id), lv, g, ex):
            t.why("class2d", f"{c2.name} is started again so that its next rounds leave out the micrographs the "
                             f"micrograph gate leaves out; it goes on from round {rnd}")
            return
        mj = _gpus._yield_to(t, c2, lv)
        if mj is not None:                        # between rounds, on the GPU a movie job of the session waits for
            mem = mj is t.mem_for
            if not _gpus._release_round(t, c2, mem, mj):
                return
            room = "host memory" if mem else "the GPU"
            t.note(f"2D classes: {c2.name} makes room for {_gpus._wait_name(t, mj)} ("
                   + ("waiting for host memory" if mem else "queued for its GPU") + ": the movie jobs first); it goes "
                   f"on from round {rnd} once {room} has room")
            t.why("class2d", f"{c2.name} made room for {_gpus._wait_name(t, mj)}: it goes on from round {rnd} once {room} has room")
            return
        if c2.status == "queued":
            wait = t.p.summary_of(c2).get("gpu_wait")
            t.why("class2d", f"{c2.name} queued" + (f": {wait}" if wait else "") + _gpus._held_by_movies(t, c2, wait))
        elif hold:
            t.why("class2d", f"{n:,} particles ready, but the particle filter (with rules) is {t.st['gate']['state']}")
        elif lv.get("state") == "classifying":
            t.why("class2d", f"round {lv.get('round')} on {int(lv.get('particles') or 0):,} particles, since "
                             f"{_ago_txt(lv.get('since'))}")
        elif rnd:
            t.why("class2d", f"round {rnd} done {_ago_txt(lv.get('round_t'))} ({int(lv.get('particles') or 0):,} "
                             f"particles); the next at {int(lv.get('next_at') or 0):,} particles extracted "
                             f"({n:,} now) or in {_counts._ago(max(0.0, float(lv.get('next_t') or 0) - time.time()))}")
        else:
            t.why("class2d", _first_text(o, n) if first >= int(o["min_particles"]) else
                  f"the first round on {first:,} particles ({early})")
        return
    if _jobs._busy(c2):                                 # (a round of one run, e.g. from before continuous 2D: after it)
        t.why("class2d", f"{c2.name} {c2.status}: continuous 2D starts after it")
        return
    last = 0
    if c2 is not None and c2.status in ("finished", "failed", "cancelled") and _on_extract(t.p, c2, ex):
        last = int(c2.params.get("live_extracted") or 0) if not _jobs._is_live(c2) else \
            int((t.p.summary_of(c2).get("live") or {}).get("extracted") or c2.params.get("live_extracted") or 0)
    if last == 0 and n < first and not (over and input_done(ex) and n > 0):
        rate = _counts._rate(t.p, ex)                     # (the collection over and all extracted: a round on what there is)
        dead = over and input_done(ex) and n == 0
        t.why("class2d", ("the collection is over and no particle was extracted: look at the Pick and Extract stages"
                          if dead else _first_text(o, n))
              + (f" - {ex.name} is {ex.status}" if ex.status not in ("running", "finished") else ""),
              None if not rate or dead else (int(o["min_particles"]) - n) / rate, stall=dead)
        return
    err2 = str(t.p.summary_of(c2).get("error") or "") if c2 is not None else ""
    killed = c2 is not None and c2.status == "failed" and _jobs._transient(err2)
    stopped = c2 is not None and c2.status == "cancelled" and _jobs._is_live(c2)
    played = c2 is not None and c2.status == "failed" and _jobs._is_live(c2) and \
        not _jobs._ended_since(t.p, c2, t.st["class2d"])     # (▶ pressed since it failed: tried again)
    sm2 = t.p.summary_of(c2) if c2 is not None and c2.params.get("live_yield") else {}
    lv2 = sm2.get("live") or {}                  # (the worker's rule: new particles since its last round's count)
    timer = bool(lv2) and n > int(((sm2.get("rounds") or [{}])[-1]).get("extracted") or 0) \
        and time.time() >= float(lv2.get("next_t") or "inf")
    if last and n <= last and not timer and not ((c2.params.get("live_yield") or killed or stopped or played) and over
                                                 and input_done(ex)):
        # (timer: one that made room between rounds goes on when its next round is due by time - its count of
        # particles extracted held the ones it had not classified yet)
        # (one that made room on its GPU - for a refinement too, which comes at any time - goes on once the collection
        # is over to end: else it stays stopped, never finished, and the refinement's last round waits for it; so does
        # one killed - out of memory - after the last particles came: no more would ever start it again; and one the
        # stage's ■ stopped, ▶ pressed after the last particles: the session never ended, the refinement held its GPU)
        down = c2.status in ("failed", "cancelled") and not c2.params.get("live_yield")   # (replay 11: a 2D killed
        oom = "out of memory" in err2                                                    # for memory read as waiting)
        if c2.status == "failed" and over and input_done(ex):   # failed for good, nothing more will come: said as
            t.why("class2d", f"{c2.name} failed: {err2[:200] or 'failed'} - no more particles will come (the "   # failed
                             "collection is over) and the last selection and refinement round wait for it: see its "
                             "log, change the 2D settings if needed, then ▶ to start it again", stall=True)
            return
        t.why("class2d", f"{c2.name} has classified all {last:,} particles: again when more come"
              + (f" (it {'was killed for lack of memory' if oom else c2.status}: started again then)" if down else ""))
        return
    if c2 is not None and c2.status == "cancelled" and c2.params.get("live_yield_mem") and lv2 and not timer \
            and not (over and input_done(ex)) and n < int(lv2.get("next_at") or 0):
        # (one that made room in memory goes on when its next round is due by the worker's rule, not at the first
        # new particle: else it took the memory back, and stopped a refinement for it, only to wait)
        t.why("class2d", f"{c2.name} made room in host memory: it goes on at {int(lv2['next_at']):,} particles "
                         f"extracted ({n:,} now) or in {_counts._ago(max(0.0, float(lv2.get('next_t') or 0) - time.time()))}")
        return
    if not t.act("class2d"):
        t.why("class2d", None, pending=f"start continuous 2D on {n:,} particles")
        return
    if hold:
        t.why("class2d", f"{n:,} particles ready, but the particle filter (with rules) is {t.st['gate']['state']}")
        return
    if _jobs._is_live(c2) and c2.status in ("failed", "cancelled", "finished") and c2.params.get("particles") == ex.id:
        # the same continuous job again (▶ on a stopped one, a new collection after it ended, a crash): it goes on
        # from its last round's classes and counts
        held, skip = _jobs._mem_held(t, "class2d")
        if held:
            t.why("class2d", f"{c2.name} {held}")
            return
        down = _jobs._mem_down(t, "Class2D", skip) if skip else _jobs._mem_down(t, "Class2D")
        if down:
            room = _jobs._mem_room(t, "class2d", "Class2D", down, holders=("refine",)) \
                if c2.params.get("live_yield") else ""      # (a failed one asks no one: its retries may be used up)
            t.why("class2d", f"{c2.name} starts again once there is memory for it: {down}{room}")
            return
        fails = _jobs._retry(t, "class2d", c2)
        if fails is None:
            t.why("class2d", None)
            return
        with t.acting("class2d") as ok:
            if ok and not _queue_live_round(t.p, c2, ("error",), **want, live_regate=False,
                                            **_gpus._share_params(t.p, c2, "class2d")):
                return
        if not ok:
            t.why("class2d", None, pending=f"start {c2.name} again")
            return
        t.confirm("class2d", c2)                 # (a Stop pressed since act(): it is not started)
        _jobs._mem_back_done(t, "class2d")
        t.set("class2d", fails=fails or None)
        t.note(f"2D classes: {c2.name} started again - it goes on from its round {_round_of(t.p, c2) or 0}")
        t.why("class2d", f"{c2.name} queued")
        return
    down = _jobs._mem_down(t, "Class2D")
    if down:
        room = _jobs._mem_room(t, "class2d", "Class2D", down, holders=("refine",))
        t.why("class2d", f"a new 2D job waits for memory: {down}{room}")
        return
    over = dict(o["settings"], stream=True)
    _jobs._can_make(t.p, "Class2D", c2, over, o.get("lane"))
    seed = {}                                    # a re-extraction of the extraction c2 classified: from c2's classes
    if c2 is not None and _jobs._is_live(c2) and ex.params.get("live_reextract_of") and \
            int(ex.params["live_reextract_of"]) == int(c2.params.get("particles") or 0) and c2.find("classes.mrcs"):
        seed = dict(live_start_classes=c2.id)
    new = _jobs._make(t.p, "Class2D", c2, over, o.get("lane"), params=dict(
        live=True, live_extracted=n, **want, **seed, **_gpus._share_params(t.p, c2, "class2d", new=True)), particles=ex.id)
    t.use("class2d", new)
    t.note(f"2D classes: {new.name} queued - continuous: round after round on {ex.name}'s particles as they come "
           f"({n:,} now)" + (f"; its first round starts from {c2.name}'s classes" if seed else "")
           + (f"; the first on {n:,} particles, fewer than {int(o['min_particles']):,}: {early}"
              if early and first < int(o["min_particles"]) else ""))
    t.why("class2d", f"{new.name} queued")


def _regate_2d(t: _ticker._Tick, c2: Job, lv: dict, g: Job | None, ex: Job) -> bool:
    """A continuous Class2D whose process was started before the micrograph gate was given to it (code that does not
    read live_gate: its live summary never names the gate it applies, live.gate), REGATE_S after it was given, while
    particles of micrographs the gate now leaves out are extracted: stopped between rounds (waiting / paused) and started
    again as itself from its last round's classes (_class2d_live's restart, as after a crash), once - its next rounds
    leave those particles out. True when stopped now."""
    if g is None or c2.status != "running" or lv.get("state") not in ("waiting", "paused") or \
            c2.params.get("live_regate") or not _jobs._local(c2) or int(lv.get("gate") or 0) == g.id:
        return False
    given = float(c2.params.get("live_gate_at") or 0)
    if int(c2.params.get("live_gate") or 0) != g.id or not given or time.time() - given < _control.REGATE_S or \
            float(c2.params.get("run_started") or 0) > given:
        return False
    pk = t.p.job(int(ex.params["picks"])) if str(ex.params.get("picks") or "").isdigit() else None
    mc = _state._stage_job(t.p, t.st["motion"])
    if not _control.gate_numbers(t.p, g, mc, pk, ex).get("extracted_rejected"):
        return False                             # (nothing extracted that the gate leaves out: its rounds are right)
    from ..scheduler import stop
    t.p.set_params(c2, live_regate=True)
    try:
        stop(t.p, c2)
    except (ValueError, PermissionError) as e:
        t.p.set_params(c2, live_regate=False)
        t.note(f"Micrograph gate: {c2.name} could not be started again to take it ({e})")
        return False
    t.note(f"Micrograph gate: {c2.name} is started again between rounds so that its rounds leave out the particles of "
           "micrographs the gate leaves out (its process was started before the gate existed); its classes stay")
    return True


def _input_of(project: Project, c2: Job) -> Job | None:
    """The Extract job a 2D job classifies (itself or through a selection)."""
    try:
        src = project.job(int(c2.params.get("particles")))
    except (KeyError, ValueError, LookupError, TypeError):
        return None
    return src if src.type == "Extract" else project.ancestor(src, ("Extract",))


def _on_extract(project: Project, c2: Job, ex: Job) -> bool:
    """A 2D job classifies the particles of this Extract job (itself, or a selection of it: a batch round)."""
    try:
        src = project.job(int(c2.params.get("particles")))
    except (KeyError, ValueError, LookupError, TypeError):
        return False
    if src.id == ex.id:
        return True
    a = project.ancestor(src, ("Extract",))
    return a is not None and a.id == ex.id


def _round_of(project: Project, j: Job | None) -> int | None:
    """The round of a live Class2D's classes now (its summary), None for a job of one run."""
    if j is None or not _jobs._is_live(j):
        return None
    return int(project.summary_of(j).get("round") or 0) or None
