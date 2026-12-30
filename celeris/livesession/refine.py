# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Ab initio, refinement (continuous or a job per selection), reconstruction, re-extraction. Part of the Live session
(livesession/__init__.py)."""
from __future__ import annotations

import math
import time

from ..project import Job, Project
from . import class2d as _class2d
from . import counts as _counts
from . import gpus as _gpus
from . import jobs as _jobs
from . import movies as _movies
from . import replace as _replace
from . import select as _select
from . import state as _state
from . import ticker as _ticker

__all__ = ("_reextract_pixel", "_round_particles", "_ab_again", "abinitio_again", "_adopt_refine", "_adopt_start", "_adoptable_refine", "confirm_reextract",
           "_freed_refusal", "FREEING_S",
           "_final_map_failed", "_helical_lattice", "_keep_best", "_old_best", "_best_result", "_reextract", "_reextract_ask", "REEXTRACT_NEAR",
           "_refine_best_a", "_refine_live", "_refine_stalled", "_refine_target", "_refused", "_res",
           "_restart_from_new_map", "_restart_template", "_round_done", "_rf_sel", "STALL_GAIN_A", "STALL_WORSE_A",
           "_start_unusable", "_t_abinitio", "_t_reconstruct", "_t_refine", "_tm_result", "_yielded_refine",)
# (the names this part owns: livesession/__init__.py forwards them)


def _t_abinitio(t: _ticker._Tick):
    """Ab initio once, from the newest selection (one that failed on this selection is not made again)."""
    sel, ab = _select._selection(t), t.job("abinitio")
    s = t.st["abinitio"]
    if s["state"] != "running":
        return
    if ab is not None and ab.status == "finished" and not _start_unusable(t, ab, sel):
        again = _ab_again(t, ab, sel)
        if not again:
            return
        if s.get("again_noted") != ab.id:
            t.set("abinitio", again_noted=ab.id)
            t.note(f"Ab initio: {again} - a new ab initio map on {sel.name}")
    if _jobs._busy(ab):
        _gpus._share_queued(t, "abinitio", ab, "three_d")
        t.why("abinitio", f"{ab.name} {ab.status}")
        return
    asking = t.job("select")
    if asking is not None and asking.status == "waiting" and asking.params.get("live_ask"):
        t.why("abinitio", f"waiting for your choice of classes in {asking.name} ({asking.params['live_ask']})",
              stall=True)
        return
    if sel is None:
        t.why("abinitio", "waiting for a 2D selection")
        return
    fails = None
    if ab is not None and ab.status == "failed" and _select._ab_selection(ab) == sel.id and not s.get("again"):
        err = t.p.summary_of(ab).get("error") or ""
        if _jobs._transient(err) or _jobs._disk_full(err):   # (killed, out of memory, particle stacks written again while it read
            fails = _jobs._retry(t, "abinitio", ab)    # them, a full disk: on the same selection again, MAX_RETRIES in a row)
            if fails is None:
                t.why("abinitio", None)
                return
    if ab is not None and ab.status == "failed" and _select._ab_selection(ab) == sel.id and fails is None and \
            not s.get("again"):
        if t.st["abinitio"].get("failed_noted") != ab.id:      # (said once in the events: a failure the next
            t.set("abinitio", failed_noted=ab.id)              # selection's job recovered from left no trace there)
            t.note(f"Ab initio: {ab.name} failed ({str(t.p.summary_of(ab).get('error') or '')[:160]}) - again on the "
                   "next selection")
        t.why("abinitio", f"{ab.name} failed on {sel.name}: again on the next selection"
              + (" - none will come (the collection is over): change the ab initio settings or choose other classes, "
                 "then ▶" if _select._final_selection(t, sel) else ""), stall=_select._final_selection(t, sel))
        return
    if t.st["abinitio"].get("refused") == sel.id:
        t.why("abinitio", t.st["abinitio"].get("refused_why") or f"{sel.name} was refused", stall=True)
        return
    n = int(t.p.summary_of(sel).get("particles") or 0)
    need = int(s["options"]["min_particles"])
    if _select._below_need(t, "abinitio", sel, n, need):
        if _select._final_selection(t, sel):
            t.why("abinitio", f"the collection is over and {sel.name} holds {n:,} particles, fewer than min_final "
                              f"{int(s['options'].get('min_final', _select.MIN_FINAL) or 0):,}: lower min_final ('At the end, "
                              f"from') to start on them, or choose more classes", stall=True)
            return
        t.why("abinitio", f"waiting for a selection of {need:,} particles ({sel.name}: {n:,})"
              + (", or Collection finished (then from min_final)" if t.st["import"].get("paused") else ""),
              _select._sel_eta(t, sel, need))
        return
    down = _jobs._mem_down(t, "InitialModel")
    if down:
        room = _jobs._mem_room(t, "abinitio", "InitialModel", down)
        t.why("abinitio", f"waits for memory: {down} - then an ab initio map on {sel.name} ({n:,} particles){room}")
        return
    if not t.act("abinitio"):
        t.why("abinitio", None, pending=f"start an ab initio map on {sel.name} ({n:,} particles)")
        return
    from ..livebranch import chain_holder
    if (h := chain_holder(t)) is not None:
        t.why("abinitio", f"due: waits its turn while {h} runs (round jobs in a chain)")
        return
    from ..jobs import TooFewClasses
    try:
        new = _jobs._make(t.p, "InitialModel", ab, s["options"]["settings"], s["options"].get("lane"),
                    params=_gpus._share_params(t.p, ab, "three_d", new=True), class2d=sel.id)
    except TooFewClasses as e:                   # (the InitialModel refuses it when made: your choice is asked for)
        return _refused(t, sel, str(e))
    if ab is not None and ab.status == "finished" and new.id != ab.id:
        t.set("abinitio", again_for=ab.id)      # (the refine stage starts again from new's map)
    t.set("abinitio", again=None)
    t.use("abinitio", new)
    if fails is not None:                        # (a retry: the count goes on with the new job)
        t.set("abinitio", fails=fails or None)
        t.note(f"Ab initio: {ab.name} failed ({str(t.p.summary_of(ab).get('error') or '')[:120]}) - {new.name} on "
               "the same selection" + (f", retry {fails} of {_state.MAX_RETRIES}" if fails else " (disk space again)"))
    t.note(f"Ab initio: {new.name} queued on {n:,} particles")
    t.why("abinitio", f"{new.name} queued")


def _refused(t: _ticker._Tick, sel: Job, err: str):
    """The InitialModel refused the stage's selection (jobs.TooFewClasses: fewer classes than ab initio starts from):
    a Select of the same 2D classes waits for your choice (as the select stage's when its rule keeps too few), the card
    says why; the refused selection is not tried again."""
    reason = f"ab initio refused {sel.name}: {err}"
    t.set("abinitio", refused=sel.id, refused_why=reason)
    t.note(f"Ab initio: {reason}")
    src = int(sel.params.get("source") or 0) if sel.type == "Select" else 0
    c2 = t.p.job(src) if src else None
    if c2 is None or c2.type != "Class2D" or t.st["select"]["state"] != "running":
        t.why("abinitio", reason, stall=True)
        return
    short = f"{sel.name} keeps {len(sel.params.get('classes') or [])} classes, fewer than ab initio starts from"
    new = _select._ask_classes(t, c2, _class2d._round_of(t.p, c2), short)
    t.why("abinitio", f"waiting for your choice of classes in {new.name} ({short})", stall=True)


STALL_GAIN_A = 0.1                              # two Refine rounds in a row gaining less than this (Å) ...
STALL_WORSE_A = 6.0                             # ... while the best is still worse than this: ab initio again


def _refine_stalled(t: _ticker._Tick, ab: Job) -> str | None:
    """The continuous refinement from this ab initio map has stalled: its last two rounds gained under
    STALL_GAIN_A over the best before them while that is worse than STALL_WORSE_A - a poor start map the particles
    selected since do not fix. Rounds of the refine stage's continuous job started from ab only."""
    rf = t.job("refine")
    if rf is None or not _jobs._is_live(rf) or str(rf.params.get("reference")) != str(ab.id):
        return None
    res = [float(r["resolution_a"]) for r in (t.p.summary_of(rf).get("live") or {}).get("history") or []
           if r.get("resolution_a")]
    if len(res) < 3:
        return None
    before, last = min(res[:-2]), min(res[-2:])
    best = min(before, last)
    if best <= STALL_WORSE_A or before - last >= STALL_GAIN_A - 1e-9:     # (a gain of exactly STALL_GAIN_A is one:
        # 7.5 - 7.4 is 0.0999... in floats)
        return None
    return (f"the refinement from {ab.name}'s map stalled at {best:.1f} Å (two rounds gained "
            f"{max(0.0, before - last):.2f} Å)")


def _ab_again(t: _ticker._Tick, ab: Job, sel: Job | None) -> str | None:
    """Why ab initio runs again on the newest selection now (None: it does not): you asked for it (▶ ab initio
    again: abinitio_again), or the refinement from its map stalled (_refine_stalled; once per session - not when the
    stage has made a map again already (again_for: the map it replaced), whatever the reason; and only on a newer
    selection than the one it was made from - the same particles would give the same start). Before, the guard
    compared again_for (the OLD map) with the current map, so every new map's stall asked for another."""
    s = t.st["abinitio"]
    if s.get("again") and sel is not None:
        return "you asked for it again"
    why = _refine_stalled(t, ab)
    if why is None:
        t.why("abinitio", None)
        return None
    if s.get("again_for") and s.get("again_for") != s.get("again_session"):   # (again_session: a session before
        t.why("abinitio", f"{why}: ab initio ran again once already - ▶ ab initio again for another map")   # this)
        return None
    if sel is None or _select._ab_selection(ab) == sel.id:
        t.why("abinitio", f"{why}: again once a newer selection comes (or ▶ ab initio again)")
        return None
    return why


def abinitio_again(project: Project) -> dict:
    """▶ Ab initio again: a new ab initio map on the newest selection at the next tick (also when it is the one the last
    map was made from); the refine stage then starts again from the new map."""
    with _state._locked(project):
        d = _state.load(project)
        st = d["stages"]["abinitio"]
        if st.get("state") != "running":
            raise ValueError("start the ab initio stage first (▶ on its card)")
        st["again"] = True
        st["once"] = True                        # (auto off: the stage still makes this one job)
        _state.event(d, "Ab initio: again on the newest selection (asked)")
        _state.save(project, d)
    from .. import audit
    audit.record(project, "live.session_changed", None, abinitio_again=True)
    return _counts.status(project)


def _restart_from_new_map(t: _ticker._Tick, ab: Job | None, rf: Job | None) -> Job | None:
    """A new ab initio map made because the old one was poor (again_for): once it has finished, the refine stage's
    refinement from the old map is stopped (its rounds and maps are kept) and the next one starts from the new map -
    not from the old refinement's best round. Returns the refine stage's job after it (None: none)."""
    a = t.st["abinitio"]
    if ab is None or ab.status != "finished" or not a.get("again_for") or ab.id == a.get("again_for") or \
            t.st["refine"].get("from_ab") == ab.id:
        return rf
    if not t.act("refine"):
        return rf
    if rf is not None and (str(rf.params.get("reference")) == str(ab.id) or rf.type != "Refine3D"):
        t.set("refine", from_ab=ab.id)          # (already from the new map: made by the user, or an earlier tick; a
        if rf.type != "Refine3D":               # HeteroRefine refines the references the user chose: kept)
            t.note(f"Refine: {rf.name} refines the references you chose - it goes on; a refinement from "
                   f"{ab.name}'s map: start one on the card")
        return rf
    old = _best_result(t, rf)                    # the old refinement's best (read before it is stopped): the
    if rf is not None and rf.status in ("running", "queued", "waiting"):     # session's map until the new one is better
        err = _replace._retire(t.p, rf.id, any_job=True)
        if err or t.p.job(rf.id).status in ("queued", "waiting"):
            t.why("refine", f"starts again from {ab.name}'s map once {rf.name} has stopped" + (f" ({err})" if err else ""))
            return rf
    kept = t.st["refine"].get("old_best")         # (a further restart: the better of the one kept and this one's)
    if kept and (old is None or float(kept["res_a"]) <= old[1]):
        old = (int(kept["job"]), float(kept["res_a"]))
    t.set("refine", job=None, best=None, replaced=None, worse=None, from_ab=ab.id, old_noted=None,
          old_best=dict(job=old[0], res_a=old[1], kept=True) if old else None,
          **({"old_start": rf.id} if rf is not None else {}))
    t.note(f"Refine: starts again from {ab.name}'s map" + (f" ({rf.name} stopped, its results kept)" if rf else "")
           + (f" - {t.p.job(old[0]).name} ({old[1]:.2f} Å) stays the session's best map until the new refinement "
              "is better" if old else ""))
    return None


def _best_result(t: _ticker._Tick, rf: Job | None) -> tuple[int, float] | None:
    """The refine stage's best result so far as (job id, resolution Å): its best finished job, or a continuous job's
    kept best round - the job's summary, as written with its map (jobs_refine3d: a full-box round after the
    collection replaces a finer cropped one, so the history's finest round need not be the map kept). None: no
    result yet (deleted jobs left out)."""
    out = []
    for jid in (t.st["refine"].get("best"), rf.id if rf is not None else None):
        try:
            j = t.p.job(int(jid)) if jid else None
        except (KeyError, ValueError, LookupError):
            j = None
        if j is None or j.status == "deleted":
            continue
        sm = t.p.summary_of(j)
        r = sm.get("resolution_solvent_mask_a") or sm.get("resolution_a")
        if r and (j.status == "finished" or _jobs._is_live(j)):
            out.append((float(r), j.id))
    if not out:
        return None
    r, jid = min(out)
    return jid, r


def _old_best(t: _ticker._Tick, rf: Job | None):
    """After a restart from a new ab initio map (_restart_from_new_map: `old_best`), the old refinement's best is the
    session's best map (the card's "best", kept True) while the refinement from the new map is not better by the
    stage's own measure, its resolution (_keep_best's); once it is, the new one is the session's map (kept False) -
    looked at every tick, as the new refinement's kept map can get worse again (a full-box round after the
    collection replaces a finer cropped one). The events say which, once per change."""
    s = t.st["refine"]
    ob = s.get("old_best")
    if not ob:
        return
    new = _best_result(t, rf)
    try:
        oj = t.p.job(int(ob["job"]))
    except (KeyError, ValueError, LookupError, TypeError):
        oj = None
    if oj is None or oj.status == "deleted":     # (moved to the Trash: nothing to keep)
        t.set("refine", old_best=None, old_noted=None)
        return
    if new is None:
        return
    nj = t.p.job(new[0])
    better = new[1] < float(ob["res_a"])
    if s.get("old_noted") == [nj.id, new[1]] and ob.get("kept", True) != better:
        return                                   # (said already)
    t.set("refine", old_best=dict(ob, kept=not better), old_noted=[nj.id, new[1]])
    if better:
        t.note(f"Refine: {nj.name} from the new ab initio map ({new[1]:.2f} Å) is better than {oj.name} from the "
               f"earlier map ({float(ob['res_a']):.2f} Å) - the new refinement is kept as the session's best map")
    else:
        t.note(f"Refine: {nj.name} from the new ab initio map ({new[1]:.2f} Å) is not better than {oj.name} from the "
               f"earlier map ({float(ob['res_a']):.2f} Å) - {oj.name} stays the session's best map")


def _restart_template(t: _ticker._Tick) -> Job | None:
    """The refinement stopped for a new ab initio map (old_start): the settings, type and lane of the one made after
    it (its map and poses are the new map's)."""
    s = t.st["refine"]
    if not s.get("from_ab") or not s.get("old_start"):
        return None
    try:
        return t.p.job(int(s["old_start"]))
    except (KeyError, ValueError, LookupError):
        return None


def _start_unusable(t: _ticker._Tick, ab: Job, sel: Job | None) -> bool:
    """Ab initio runs once; again only when the refinement could not start from it: the refine stage's job from this
    ab initio map failed before it finished a single round (its first round raised: e.g. the map or poses unusable), and
    a newer selection is there to make it from. A refinement that ran but came out poor does not count: it goes on
    with more particles (the symmetry is the user's: never changed or looked for here)."""
    rf = t.job("refine")
    if rf is None or rf.status != "failed" or rf.params.get("reference") != ab.id or sel is None:
        return False
    if (t.p.summary_of(rf).get("live") or {}).get("rounds") or t.p.summary_of(rf).get("resolution_a"):
        return False
    err = t.p.summary_of(rf).get("error") or ""
    if _jobs._transient(err) or _jobs._disk_full(err):    # (killed, out of memory, a full disk: not the map's fault - a 844k
        return False                          # refinement killed by a memory limit read as "could not refine from"
                                              # the map, a new ab initio)
    if _select._ab_selection(ab) == sel.id:
        return False
    if t.st["abinitio"].get("redo") != rf.id:
        t.set("abinitio", redo=rf.id)
        t.note(f"Ab initio: {rf.name} could not refine from {ab.name}'s map - a new ab initio on {sel.name}")
    return True


def _round_particles(t: _ticker._Tick, sel: Job, o: dict) -> Job | None:
    """What a round refines: the selection, or (reextract_box_a) its full-size re-extraction, queued now. None - said
    on the card - while micrographs of the motion stage's job are freed: the Extract would leave them out without a
    word and the round refine the fraction that is left (the check when the box was set saw none freed; a tick freeing
    with the options it had read came after it)."""
    if not o["reextract_box_a"] > 0:
        return sel
    if why := _freed_refusal(t.p, _state.load(t.p)["stages"]):
        t.why("refine", f"the re-extraction of {sel.name} waits: {why}", stall=True)
        return None
    return _reextract(t, sel, o["reextract_box_a"])


def _reextract(t: _ticker._Tick, sel: Job, box_a: float) -> Job:
    """A full-size extraction of the selection's particles (the Extract stage's job's picks and settings at the
    micrographs' pixel size, in a box of box_a), queued: the refinement runs once it has finished. It runs where the
    Extract stage's job runs (else on the refine stage's lane): queued without one it ran on the dashboard machine,
    reading the micrographs and picks through its mount of the cluster's disk."""
    ex = t.job("extract")
    if ex is None:
        raise ValueError("re-extraction needs the Extract stage's job")
    from ..pipeline import box_inputs
    from ..scheduler import queue_job
    keep = {k: ex.params[k] for k in ("particle_a", "dtype", "dark", "box_res_a", "gpus") if k in ex.params}
    raw = int(round(float(box_a) / box_inputs(t.p, t.p.job(ex.params["picks"]), defocus=False)["mic_apix"]))   # px (Extract snaps it)
    lane = ex.params.get("lane") or t.st["refine"]["options"].get("lane") or None
    j = queue_job(t.p, "Extract", dict(picks=ex.params["picks"]),
                  dict(keep, raw_box=raw, box_px=0, select=sel.id),
                  label=f"live_full_of{sel.id:03d}", lane=lane,
                  params=dict(live_snapshot=True, gpu_busy_ok=bool(ex.params.get("gpu_busy_ok")),
                              **_gpus._share_params(t.p, ex, "three_d", new=True), **_jobs._budget(t.p)))
    return _jobs._binned(t.p, j)             # (its box as a refinement of it fits with padding: pipeline_jobs.live_box)


def _tm_result(t: _ticker._Tick, field: str) -> Job | None:
    """A finished snapshot of this extraction at this picker's poses. Never seed from a replaced stream."""
    j = _state._stage_job(t.p, {"job": t.st["reconstruct"].get(field)})
    if j and j.status == "finished" and j.params.get("particles") == t.st["extract"]["job"] and \
            j.params.get("poses") == t.st["pick"]["job"]:
        return j
    return None


def _t_reconstruct(t: _ticker._Tick):
    k = "reconstruct"
    s, j = t.st[k], t.job(k)
    pk, ex = t.job("pick"), t.job("extract")
    from ..jobinputs import poses_candidates
    try:                                         # the one rule: the picker's 3D poses are among those that go with
        qs = poses_candidates(t.p, ex)[0] if ex and pk else []   # this extraction (an Extract of its template matches,
    except (KeyError, ValueError):               # also one re-centred on a later refinement: the stage states its poses)
        qs = []
    if not pk or pk.type != "TemplateMatch" or not any(q.id == pk.id for q, _ in qs):
        t.why(k, "waiting for TemplateMatch and an extraction of its picks")
        return
    if s.get("source") != ex.id:
        # Re-extracting after a threshold change or changing picker starts a new cohort.
        # A previous refinement can have different uids, box size and even symmetry.
        if s.get("source"):
            if j is not None and _jobs._busy(j):
                _replace._retire(t.p, j.id, any_job=True)
            if t.st["refine"].get("job"):
                _replace._retire(t.p, t.st["refine"]["job"])
            t.set("refine", job=None, best=None, prev=None, why=None, pending=None)
            t.set(k, job=None, best=None, latest=None, prev=None, since=None)
            j = None
        t.set(k, source=ex.id)
    done = _tm_result(t, "job")
    if done:
        best = _tm_result(t, "best")
        r, rb = _res(t.p, done), _res(t.p, best)
        t.set(k, latest=done.id)
        if not rb or (r and r <= rb):
            t.set(k, best=done.id)
    if s["state"] != "running":
        return
    if j and j.status == "cancelled" and _jobs._user_stopped(t.p, j, s):
        t.set(k, state="paused", auto_paused=True)
        t.why(k, f"{j.name} was stopped on its page. Press ▶ to continue.")
        return
    if _jobs._busy(j):
        _gpus._share_queued(t, k, j, "reconstruct")
        t.why(k, f"{j.name} {j.status}")
        return
    o = s["options"]
    n = _counts._so_far(t.p, ex)[1]
    settings = dict(sym=(o["sym"].strip() or pk.params.get("sym") or "C1").upper(), min_fit=o["min_fit"],
                    pose_defocus=o["pose_defocus"])
    same = j and j.params.get("particles") == ex.id and j.params.get("poses") == pk.id
    last = int(j.params.get("live_extracted") or 0) if same and j.status != "cancelled" else 0
    retry = same and j.status == "failed"
    fails = 0
    if retry and not s.get("once") and not any(j.params.get(key) != v for key, v in settings.items()):
        if n == last:
            fails = _jobs._retry(t, k, j)
            if fails is None:
                t.why(k, s.get("gave_up"))
                return
        else:
            retry = False                        # new particles: use the normal cadence
    if retry:
        last = 0
    now = time.time()
    if not n or n <= last:
        t.why(k, f"waiting for new particles ({n:,} extracted)")
        return
    if not s.get("since"):
        t.set(k, since=now)
    start = j.params.get("live_at") if same else None
    wait = o["every_s"] - (now - (start or s["since"])) if o["every_s"] else None
    final = ex.status == "finished" and _select._collection_over(t)
    if n - last < o["step"] and (wait is None or wait > 0) and not final and not retry and not s.get("once"):
        t.why(k, f"next map at {last + o['step']:,} particles ({n:,} extracted)", wait)
        return
    if not t.act(k):
        t.why(k, None, pending=f"reconstruct {n:,} particles at template poses")
        return
    down = _jobs._mem_down(t, "Reconstruct")
    if down:
        # No queued job can request a slot yet. Use the previous snapshot to
        # identify the stage, keeping a recovering movie chain first.
        if j is not None and t.mem_for is None and not _jobs._chain_down(t):
            t.mem_for = j
        t.why(k, f"Reconstruction waits for memory: {down}")
        return
    # (Automatic on the card: later rounds where the first one ran - its automatic lane; a lane chosen there wins)
    lane = (j.params.get("lane") if j is not None and not o["lane"] and _movies._cluster_forms() else None) or o["lane"]
    new = _jobs._make(t.p, "Reconstruct", None, settings, lane, particles=ex.id, poses=pk.id,
                params=dict(live_snapshot=True, live_extracted=n, live_at=now,
                            **_gpus._share_params(t.p, None, "reconstruct", new=True)))
    t.set(k, since=None)
    t.use(k, new)
    if fails:                                    # another job, but the same failed snapshot
        t.set(k, fails=fails)
    t.note(f"Reconstruct: {new.name} queued on {n:,} extracted particles at {pk.name}'s poses")
    t.why(k, f"{new.name} queued")


def _t_refine(t: _ticker._Tick):
    """Refine the newest selection again when it has grown: the first from the ab initio job's poses and map, later
    ones from the best refinement's; particles without a pose there (selected since) search first (search_new), so
    the particles that arrived since count too. reextract_box_a: on a full-size re-extraction."""
    # A Reconstruct's particle table is the frozen set of uids passing min_fit. particle_source
    # reads just those images from Extract, even while that extraction continues to grow.
    template = t.d.get("route") == "template"
    sel, ab = (_tm_result(t, "latest"), _tm_result(t, "best")) if template else (_select._selection(t), t.job("abinitio"))
    rf = t.job("refine")
    s = t.st["refine"]
    _keep_best(t, rf)
    _old_best(t, rf)
    if s["state"] != "running":
        return
    if not template:
        _reextract_ask(t, rf)
    if not template:
        rf = _restart_from_new_map(t, ab, rf)
    if rf is not None and rf.status == "cancelled" and _jobs._user_stopped(t.p, rf, s):
        t.set("refine", state="paused", auto_paused=True)
        t.note(f"Refine: {rf.name} was stopped on its page - the stage is paused (▶ to go on)")
        return
    cont = _class2d._continuous(t, "refine", rf) and (rf is None or rf.type == "Refine3D")
    if cont and _jobs._is_live(rf) and rf.status in ("running", "queued"):
        return _refine_live(t, sel, rf)
    if cont and _jobs._is_live(rf) and rf.status == "failed" and rf.type == "Refine3D" and (
            not _jobs._local(rf) or _jobs._transient(t.p.summary_of(rf).get("error") or "")
            or _jobs._disk_full(t.p.summary_of(rf).get("error"))):
        # a continuous refinement on a cluster lane whose cluster job ended under it (a node lost, its time limit), or on
        # this machine after a failure that may not happen again (out of memory: after the collection it gets the whole
        # card, _share_params): the same job again - one new submission - going on from its best round
        # (jobs._live_refine3d), not a new one. Else a local one would wait for a next selection that, the
        # collection over, never comes (the 24-movie replay's first refinement, out of memory at a third of the card)
        down = _jobs._mem_down(t, rf.type)
        if down and not _jobs._disk_full(t.p.summary_of(rf).get("error")):
            t.why("refine", f"{rf.name} starts again once there is memory for it: {down}")
            return
        fails = _jobs._retry(t, "refine", rf)
        if fails is None and _jobs._disk_full(t.p.summary_of(rf).get("error")):
            t.why("refine", None)                # (waits for disk space: the card's stall says so - not a new job)
            return
        if fails is not None:
            with t.acting("refine") as ok:       # (as 2D: a Pause since the tick read the file is not undone)
                if ok:
                    t.p.set_params(rf, live_end=False, live_paused=False, **_gpus._share_params(t.p, rf, "three_d"))
                    t.p.set_status(t.p.job(rf.id), "queued", {k: v for k, v in t.p.summary_of(rf).items()
                                                              if k not in ("error", "hint")})
            if not ok:
                t.why("refine", None, pending=f"start {rf.name} again")
                return
            t.confirm("refine", rf)              # (a Stop pressed since act(): it is not started)
            t.set("refine", fails=fails or None)
            rd = (t.p.summary_of(rf).get("live") or {}).get("best_round")
            t.note(f"Refine: {rf.name} started again" + (f" - it goes on from its best round {rd}" if rd else ""))
            return _refine_live(t, sel, t.p.job(rf.id))
    if cont and _jobs._is_live(rf) and rf.status == "cancelled" and (
            template or rf.params.get("live_yield") or not rf.params.get("live_replaced")):
        # (also one the stage's ■ stopped, ▶ pressed since: the same job goes on from its best round when a round
        # is due or to finish, as 2D does. Left to the rules below it stayed stopped for ever on the selection it
        # had - never finished - and any other selection made a new refinement from the ab initio map, its rounds
        # dropped. One stopped before its first round was done - queued, or computing round 1 - has that round to
        # do: _yielded_refine starts it again at once)
        return _yielded_refine(t, sel, rf)
    if cont and _adoptable_refine(t, rf, sel, ab):
        return _adopt_refine(t, rf, sel, ab)
    if _jobs._busy(rf):
        _gpus._share_queued(t, "refine", rf, "three_d")
        t.why("refine", f"{rf.name} {rf.status}")
        return
    o = s["options"]
    lattice = _helical_lattice(dict(rf.params if rf is not None else {}, **(o.get("settings") or {})))
    if not lattice and (ab is None or ab.status != "finished"):
        t.why("refine", "waiting for a reconstructed map" if template else "waiting for the ab initio map")
        return
    if sel is None:
        t.why("refine", "waiting for a 2D selection")
        return
    if rf is not None and rf.status == "failed" and _rf_sel(rf) == sel.id:
        last = _select._final_selection(t, sel)
        t.why("refine", f"{rf.name} failed on {sel.name}: again on the next selection"
              + (" - none will come (the collection is over): see its error, change the refine settings, then ▶"
                 if last else ""), stall=last)
        return
    if rf is not None and _rf_sel(rf) == sel.id and not s.get("reextract_round"):
        t.why("refine", f"{rf.name} has {sel.name}: " + ("waiting for the next reconstruction" if template else
                                                         "again when a larger selection comes"))
        return
    n = int(t.p.summary_of(sel).get("particles") or 0)
    done = rf is not None and rf.status == "finished"
    last = int((rf.params.get("live_round") or {}).get("n") or rf.params.get("live_particles")
               or t.p.summary_of(rf).get("particles") or 0) if done else 0
    need = max(int(o["min_particles"]), math.ceil(o["grow"] * last) if last else 0)
    c2 = t.job("class2d")
    final = done and n > last and _select._collection_over(t) and c2 is not None and c2.status == "finished" \
        and sel.params.get("source") == c2.id         # the last 2D round's selection, after the collection
    if done and _select._choice_changed(t.p, sel, _rf_sel(rf)) and n >= int(o.get("min_final", _select.MIN_FINAL) or 0):
        final = True                                  # (your new class choice: refined whatever its size)
    if s.get("reextract_round"):
        final = True                                  # (a confirmed re-extraction box: once more on this selection)
    if not final and n < need and (done or _select._below_need(t, "refine", sel, n, need)):
        if not done and _select._final_selection(t, sel):     # (the first refinement: no larger selection will come)
            t.why("refine", f"the collection is over and {sel.name} holds {n:,} particles, fewer than min_final "
                            f"{int(o.get('min_final', _select.MIN_FINAL) or 0):,}: lower min_final ('At the end, from') to "
                            "refine them", stall=True)
            return
        t.why("refine", f"waiting for a selection of {need:,} particles ({sel.name}: {n:,})", _select._sel_eta(t, sel, need))
        return
    down = _jobs._mem_down(t, rf.type if rf is not None else "Refine3D")
    if down:
        room = _jobs._mem_room(t, "refine", rf.type if rf is not None else "Refine3D", down)
        t.why("refine", f"waits for memory: {down} - then a refinement of {sel.name} ({n:,} particles){room}")
        return
    if not t.act("refine"):
        t.why("refine", None, pending=f"refine {sel.name} ({n:,} particles)")
        return
    tpl = rf if rf is not None else _restart_template(t)          # (after a restart from a new map: the old one's)
    typ = tpl.type if tpl is not None else "Refine3D"
    from ..livebranch import chain_holder
    if not cont and (h := chain_holder(t)) is not None:
        t.why("refine", f"due: waits its turn while {h} runs (round jobs in a chain)")
        return
    _jobs._can_make(t.p, typ, tpl, o["settings"], o.get("lane"))
    parts = _round_particles(t, sel, o)
    if parts is None:
        return
    prev = rf if done and rf.params.get("live_select") else None      # a refinement this session made
    extra = {}
    if prev is not None:                         # the best round's map and poses; the particles selected since have
        best = s.get("best")                     # none: they search first (search_new)
        poses = ref = best if best and _res(t.p, t.p.job(best)) else prev.id
        extra = dict(search_new=True)
        if lattice:                              # a lattice start again would throw those poses away
            extra["helical_start"] = "map"
    elif lattice:                                # helical, from the lattice on a cylinder: no map, no poses (the
        poses, ref, extra = "none", None, {}     # continuous job's later rounds go on from its map: jobs._live_refine3d)
    else:                                        # the ab initio job's poses (particles it did not see search first)
        poses = ref = ab.id
        extra = dict(search_new=True) if _select._ab_selection(ab) != sel.id else {}
    if template:
        extra["sym"] = o["settings"].get("sym") or ab.params.get("sym") or "C1"
    if typ == "Refine3D":
        inputs = dict(particles=parts.id, poses=poses, reference=ref)
    else:                                        # a HeteroRefine chosen by the user: its references, these particles
        from ..jobs import registry
        inputs = {i.name: tpl.params.get(i.name) for i in registry()[typ].inputs}
        inputs["particles"] = parts.id
        extra = {}
    live = {}
    if cont and typ == "Refine3D":               # one job that refines again as the selection grows (_refine_live)
        extra = dict(extra, search_new=True)
        live = dict(live=True, live_round=dict(select=sel.id, particles=parts.id, n=n, t=time.time()))
        if template:
            live["live_tm_extract"] = sel.params["particles"]
    new = _jobs._make(t.p, typ, tpl, dict(o["settings"], **extra), o.get("lane"),
                params=dict(live_select=sel.id, live_particles=n, **live,
                            **_gpus._share_params(t.p, tpl, "three_d", new=True,
                                            pending_map=bool(live) and template and not _select._final_selection(t, sel))), **inputs)
    t.use("refine", new)
    if s.get("reextract_round"):
        t.set("refine", reextract_round=None)
    if live and template:
        t.note(f"Refine: {new.name} is continuous. Later rounds start from its best refinement so far.")
    elif live:
        t.note(f"Refine: {new.name} is continuous - a new round of the same job each time the selection has grown "
               f"x {o['grow']:g}, from its best map and poses")
    t.note(f"Refine: {new.name} queued on {n:,} particles" + (f" ({parts.name}, re-extracted)" if parts is not sel else "")
           + (f" - from {t.p.job(poses).name}'s poses, the particles selected since searching first"
              if extra and poses != "none" else "")
           + (" - from the helical lattice (no ab initio map needed)" if poses == "none" else ""))
    t.why("refine", f"{new.name} queued")


def _adoptable_refine(t: _ticker._Tick, rf: Job | None, sel: Job | None, ab: Job | None) -> bool:
    """The refine stage's job is a Refine3D the user made for it (⚙ on the card: a new job from the continuous one's
    settings - another symmetry, say), queued, not the session's: it is to become the continuous refinement."""
    return (rf is not None and rf.type == "Refine3D" and rf.status == "queued" and not _jobs._is_live(rf)
            and not rf.params.get("live_select") and sel is not None and sel.status == "finished"
            and (_adopt_start(t, ab) is not None or _helical_lattice(rf.params)))


def _adopt_start(t: _ticker._Tick, ab: Job | None) -> Job | None:
    """The map and poses a refinement adopted for the stage starts from: the best refinement, else the continuous
    one it replaced (running or stopped, its best round's results its own: a continuous job is never "finished"
    while the session runs, so `best` has none), else the finished ab initio job."""
    st = t.st["refine"]
    for jid in (st.get("best"), st.get("replaced")):
        try:
            j = t.p.job(jid) if jid else None
        except (KeyError, ValueError, LookupError):
            j = None
        if j is not None and j.status in ("finished", "cancelled", "running") and \
                t.p.summary_of(j).get("resolution_a"):
            return j
    return ab if ab is not None and ab.status == "finished" else None


def _adopt_refine(t: _ticker._Tick, rf: Job, sel: Job, ab: Job | None):
    """A Refine3D made by the user for the refine stage becomes its continuous refinement with the user's settings, on
    the NEWEST selection, from the best round's map and poses (else the ab initio job's). Run as
    made, the form would carry the old job's inputs, so a symmetry changed with ⚙ refined round 1's selection from the ab
    initio map, once, before the session went on. A symmetry other than the start's: Refine3D's align_symmetry turns
    the start map and poses into the group's frame and every reconstruction is symmetrised; the halves are the start
    job's (each half from its own half map)."""
    o = t.st["refine"]["options"]
    if not t.act("refine"):
        t.why("refine", None, pending=f"make {rf.name} the continuous refinement on {sel.name}")
        return
    start = _adopt_start(t, ab)
    lattice = start is None and _helical_lattice(rf.params)      # (helical from the lattice: no map, no poses)
    n = int(t.p.summary_of(sel).get("particles") or 0)
    _jobs._can_make(t.p, "Refine3D", rf, dict(search_new=True), o.get("lane"))   # (before the full-size extraction:
    parts = _round_particles(t, sel, o)          # one more at every tick)
    if parts is None:
        return
    from ..jobs import registry
    other = {i.name: rf.params.get(i.name) for i in registry()["Refine3D"].inputs
             if i.name not in ("particles", "poses", "reference")}            # (its masks and other inputs, as made)
    new = _jobs._make(t.p, "Refine3D", rf, dict(search_new=True), o.get("lane"),
                params=dict(live_select=sel.id, live_particles=n, live=True,
                            live_round=dict(select=sel.id, particles=parts.id, n=n, t=time.time()),
                            **_gpus._share_params(t.p, rf, "three_d", new=True,
                                            pending_map=sel.type == "Reconstruct" and not _select._final_selection(t, sel))),
                particles=parts.id, poses="none" if lattice else start.id, reference=None if lattice else start.id,
                **other)
    _replace._retire(t.p, rf.id, any_job=True)            # (the user's job as made: cancelled, its settings live on in new)
    t.use("refine", new)
    from ..symalign import applied_sym
    sym = new.params.get("sym") or "C1"
    t.note(f"Refine: your {rf.name} becomes the continuous refinement {new.name} ({sym}) on the newest selection "
           f"{sel.name} ({n:,} particles), "
           + ("from the helical lattice" if lattice else f"from {start.name}'s map and poses"
              + (f" (turned into the {sym} frame, reconstructions symmetrised)" if str(sym).upper() !=
                 applied_sym(t.p, start) else "")))
    t.why("refine", f"{new.name} queued")


def _helical_lattice(settings: dict) -> bool:
    """A helical refinement that starts from the lattice (or a featureless cylinder) on its segments' priors: it needs
    neither the ab initio map nor poses (jobs._helical_start)."""
    from ..helparams import rise_given             # (a HeteroRefine the stage was given: a rise per class)
    return rise_given(settings) and \
        str(settings.get("helical_start") or "").strip().lower() in ("lattice", "cylinder")


def _rf_sel(rf: Job) -> int | None:
    """The selection a refinement (its last round, for a continuous one) was given."""
    return (rf.params.get("live_round") or {}).get("select") or rf.params.get("live_select")


def _final_map_failed(t: _ticker._Tick) -> bool:
    """End on the last successful round without presenting it as the final selection."""
    if t.d.get("route") != "template" or t.st["reconstruct"].get("job") not in t.terminal:
        return False
    ex, failed = t.job("extract"), t.job("reconstruct")
    return bool(ex and ex.status == "finished" and failed and failed.status == "failed" and
                failed.params.get("live_extracted") == _counts._so_far(t.p, ex)[1] and _select._collection_over(t))


def _refine_target(t: _ticker._Tick, sel: Job | None, lr: dict):
    """A last selection can end refinement without qualifying for a new round.
    A smaller automatic choice keeps the best result. A new hand choice can still earn a round."""
    o = t.st["refine"]["options"]
    n = int(t.p.summary_of(sel).get("particles") or 0) if sel is not None else 0
    last = int(lr.get("n") or 0)
    need = max(int(o["min_particles"]), math.ceil(o["grow"] * last))
    again = sel is not None and bool(t.st["refine"].get("reextract_round"))   # (a confirmed re-extraction box:
    new = sel is not None and sel.id != lr.get("select")                      # one round on this selection)
    changed = new and n >= int(o.get("min_final", _select.MIN_FINAL) or 0) and _select._choice_changed(t.p, sel, lr.get("select"))
    template = t.d.get("route") == "template"
    over = _select._final_selection(t, sel)
    due = again or new and (n >= need or changed or (over and (template or n > last)))
    if not template and sel is not None and (not new or due):
        # A selection handed in directly (e.g. on a cluster lane) has no Class2D round to match.
        c2 = t.job("class2d")
        if c2 is not None and sel.params.get("source") != c2.id:
            over = c2.status == "finished" and _select._collection_over(t)
    return n, need, changed, due, over


def _refine_live(t: _ticker._Tick, sel: Job | None, rf: Job):
    """Continuous refinement: one Refine3D job (live) that runs a round each time it is given a selection (params
    live_round {select, particles, n}): the newest selection once it holds grow x the particles of the last round's
    (or any growth on the final selection), on a full-size re-extraction of it with reextract_box_a. The job
    starts each round from its best round's map, half maps and poses; particles selected since search first
    (search_new), each with a half set fixed by its uid; a worse round does not replace the best. The session only
    hands over the selections and the end (live_end) and keeps the pause in step."""
    s = t.st["refine"]
    o = s["options"]
    lr = rf.params.get("live_round") or {}
    template = t.d.get("route") == "template"
    n, need, changed, due, end = _refine_target(t, sel, lr)
    upd = {}
    why = None
    if sel is not None and (sel.id != lr.get("select") or s.get("reextract_round")):
        if not due:
            why = f"next round at a selection of {need:,} particles ({sel.name}: {n:,})"
        elif down := _jobs._chain_down(t):
            end = False                           # hand over the final round before signalling the end
            why = f"next round on {sel.name} ({n:,} particles) waits for memory: {down}"
        elif not t.act("refine"):
            t.why("refine", None, pending=f"a round of {rf.name} on {sel.name} ({n:,} particles)")
            return
        else:
            _jobs._can_make(t.p, rf.type, rf, o["settings"], o.get("lane"))
            parts = _round_particles(t, sel, o)
            if parts is None:
                return
            upd["live_round"] = lr = dict(select=sel.id, particles=parts.id, n=n, t=time.time())
            if s.get("reextract_round"):
                t.set("refine", reextract_round=None)
            t.note(f"Refine: {rf.name} - a new round on {sel.name} ({n:,} particles"
                   + (f", re-extracted as {parts.name}" if parts is not sel else "")
                   + ("; your new class choice" if changed and n < need else "") + ")")
    end = end or _final_map_failed(t)
    if bool(rf.params.get("live_end")) != end:
        upd["live_end"] = end
    if upd:                                       # (only these keys: the running job's own writes since rf was read -
        t.p.set_params(rf, **upd)                 # its particles after a round - stay; a re-extraction comes between)
    _gpus._share_queued(t, "refine", rf, "three_d")      # use this tick's live_end
    lv = t.p.summary_of(rf).get("live") or {}
    hist = lv.get("history") or []                # a round handed over that the job has not done yet (it reads its
    handed = bool(lr.get("select")) and not _round_done(hist, lr)                                          # params
    # every LIVE_3D_POLL_S: still "waiting" a tick later) - stopped then, it would wait for the NEXT selection
    stages = _state.MOVIE_STAGES + (("reconstruct",) if template else ("class2d",))
    wj = None if "live_round" in upd or handed else _gpus._yield_to(t, rf, lv, stages=stages)
    if t.d["gpu_yield"] and handed and lv.get("state") == "waiting_particles" and _jobs._local(rf):
        # No round is computing yet. Its own full-size extraction may need this very slot.
        wj = _gpus._gpu_waiter(t, [_gpus._full_extract(t)], rf.params.get("run_gpus") or [], local_only=True)
    if wj is not None:                           # between rounds, on the GPU a job of the session waits for
        mem = wj is t.mem_for
        if not _gpus._release_round(t, rf, mem, wj):
            return
        target = "the next reconstruction" if mem and wj.type == "Reconstruct" else _gpus._wait_name(t, wj)
        t.note(f"Refine: {rf.name} makes room for {target} ("
               + ("waiting for host memory" if mem else "queued for its GPU") + "); it goes on from its best round "
               "when the next round is due")
        t.why("refine", f"{rf.name} made room for {target}: it goes on from its best round when the next round is "
                        "due")
        return
    if rf.status == "queued":
        why = f"{rf.name} queued"
    elif handed and lv.get("state") not in ("refining", "waiting_particles"):    # ("round 2 done: waiting for a
        why = (f"round {int(lv.get('rounds') or 0) + 1} on {int(lr.get('n') or 0):,} particles handed over: it starts "  # larger
               "at the job's next look (seconds)")                                 # selection" beside the note
    elif lv.get("state") == "refining":                                            # of the round just handed)
        why = f"round {lv.get('round')} on {int(lv.get('particles') or 0):,} particles, since {_class2d._ago_txt(lv.get('since'))}"
    elif lv.get("state") == "waiting_particles":
        rd = lv.get("round") or int(lv.get("rounds") or 0) + 1      # ("round None waits for the full-size extraction
        why = (f"round {rd} waits: {lv['why']} (micrographs made again with a new gain estimate: the next 2D round's "  # 010",
               "selection has their particles again)" if lv.get("why") else       # with no re-extraction)
               f"round {rd} waits for {lv.get('waiting_for', '')} to finish")
        full = _gpus._full_extract(t)
        if full and full.status == "queued" and (wait := t.p.summary_of(full).get("gpu_wait")):
            why += f" ({wait})" + _counts._slot_help(wait)
    elif end:
        why = f"{rf.name} is finishing"
    elif lv.get("rounds") and why is None:
        waiting = "the next reconstruction" if template else "a larger selection"
        why = f"round {lv['rounds']} done {_class2d._ago_txt(lv.get('round_t'))}: waiting for {waiting}"
    t.why("refine", why)


def _round_done(history: list, lr: dict) -> bool:
    """The continuous refinement's last round is the one handed over (live_round): the same selection and the same
    particle job - a confirmed re-extraction of that selection is a new round (a round recorded without its particle
    job, before rounds kept it, counts by its selection)."""
    if not history or history[-1].get("select") != lr.get("select"):
        return False
    src = history[-1].get("source")
    return src is None or int(src) == int(lr.get("particles") or lr.get("select") or 0)


def _yielded_refine(t: _ticker._Tick, sel: Job | None, rf: Job):
    """A continuous refinement that made room on its GPU between rounds (live_yield): queued again as itself, going on
    from its best round, once a round is due or the worker needs to finish after the collection."""
    lr = rf.params.get("live_round") or {}
    template = t.d.get("route") == "template"
    n, need, _, due, end = _refine_target(t, sel, lr)
    full = _gpus._full_extract(t)
    history = (t.p.summary_of(rf).get("live") or {}).get("history") or []
    pending = not _round_done(history, lr)
    if template and pending and sel is not None and sel.id == lr.get("select"):
        due = True                              # stopped before the worker completed its assigned snapshot
    if pending and not history and not rf.params.get("live_yield"):
        due = True                              # stopped (■, then ▶) before its first round was done: that round
    if full and pending:
        if _jobs._busy(full):
            t.why("refine", f"waiting for {full.name} ({full.status})")
            return
        due = due or full.status == "finished"     # finish the round already handed over
    if not due and not end and not _final_map_failed(t):
        reason = "waiting for the next reconstruction" if template else f"next round at a selection of {need:,} particles"
        t.why("refine", f"{rf.name}: {reason}" + (f" ({sel.name}: {n:,})" if sel is not None else ""))
        return
    held, skip = _jobs._mem_held(t, "refine")
    if held:
        t.why("refine", f"{rf.name} {held}")
        return
    down = _jobs._mem_down(t, rf.type, skip) if skip else _jobs._mem_down(t, rf.type)
    if down:
        room = _jobs._mem_room(t, "refine", rf.type, down)
        t.why("refine", f"{rf.name}'s next round waits for memory: {down}{room}")
        return
    with t.acting("refine") as ok:               # (as 2D: a Pause since the tick read the file is not undone)
        if ok and not _class2d._queue_live_round(t.p, rf, ("error", "hint"), **_gpus._share_params(t.p, rf, "three_d")):
            return
    if not ok:
        t.why("refine", None, pending=f"start {rf.name} again")
        return
    t.confirm("refine", rf)                      # (a Stop pressed since act(): it is not started)
    _jobs._mem_back_done(t, "refine")
    rd = (t.p.summary_of(rf).get("live") or {}).get("best_round")
    purpose = "for its next round" if due else "to finish"
    t.note(f"Refine: {rf.name} started again {purpose}" + (f" - from its best round {rd}" if rd else ""))
    return _refine_live(t, sel, t.p.job(rf.id))


REEXTRACT_NEAR = 1.2      # a map within 1.2 x the particles' Nyquist: a full-size re-extraction is proposed (owner's
#                           design 12-19: the box is confirmed by the user, never chosen alone)


def _refine_best_a(t: _ticker._Tick, rf: Job | None) -> float | None:
    """The refine stage's best resolution so far: its best finished job's, a continuous job's best round's."""
    out = []
    for jid in (t.st["refine"].get("best"), rf.id if rf is not None else None):
        try:
            j = t.p.job(int(jid)) if jid else None
        except (KeyError, ValueError, LookupError):
            j = None
        if j is None:
            continue
        r = _res(t.p, j)
        if r:
            out.append(r)
        out += [float(h["resolution_a"]) for h in (t.p.summary_of(j).get("live") or {}).get("history") or []
                if h.get("resolution_a")]
    return min(out) if out else None


FREEING_S = 600.0         # a freeing pass marked under way (ticker._t_free) counts as one for this long at most


def _freed_refusal(project: Project, stages: dict) -> str | None:
    """Why a full-size re-extraction is refused: micrographs of the motion stage's job were freed (free_micrographs:
    deleted once picked and extracted), and an Extract leaves a freed micrograph out - the round then refined the
    fraction that was left. None: nothing freed (or not known)."""
    if time.time() - float((stages.get("motion") or {}).get("freeing") or 0) < FREEING_S:
        return "micrographs are being freed at this moment (Free micrographs once picked and extracted): try again " \
               "in a moment, with that option off"
    try:
        from .. import micfree
        mc = project.job(int((stages.get("motion") or {}).get("job") or 0))
        n = int(micfree.freed_counts(project, mc)["n"])
    except (KeyError, ValueError, LookupError, TypeError, OSError):
        return None
    if not n:
        return None
    return (f"{n:,} micrographs of {mc.name} were freed to save disk space (Free micrographs once picked and "
            "extracted), and a re-extraction leaves them out: rebuild them first (Project > Compute & storage), "
            "with that option off")


def _reextract_ask(t: _ticker._Tick, rf: Job | None):
    """A refinement on binned particles whose map comes within REEXTRACT_NEAR x their Nyquist: a re-extraction at the
    micrographs' pixel size proposed once, in the extraction's own box (Å) - the Refine card asks; confirm_reextract
    sets the stage's reextract_box_a (its next round on the re-extraction), or the proposal is put away."""
    s = t.st["refine"]
    if float(s["options"].get("reextract_box_a") or 0) > 0 or s.get("reextract_ask") or s.get("reextract_no"):
        return
    ex = t.job("extract")
    if ex is None or not ex.params.get("out_apix") or not ex.params.get("box") or not ex.params.get("picks"):
        return
    res = _refine_best_a(t, rf)
    if res is None:
        return
    pix = float(ex.params["out_apix"])
    try:
        from ..pipeline_jobs import box_inputs
        mic = float(box_inputs(t.p, t.p.job(int(ex.params["picks"])), defocus=False)["mic_apix"])
    except (KeyError, ValueError, LookupError, OSError):
        return
    if mic >= pix * 0.95 or res > REEXTRACT_NEAR * 2 * pix:
        return                                   # (not binned: nothing finer to cut; or the map is not near Nyquist)
    if _freed_refusal(t.p, t.st):
        return                                   # (micrographs freed: nothing to cut them from - not proposed)
    box_a = float(ex.params["box"]) * pix
    raw = int(round(box_a / mic))
    new = _reextract_pixel(t.p, raw, mic)
    if new >= pix * 0.95:
        return                                   # (binned for the GPU: a re-extraction would refine at the same pixel)
    ask = dict(res_a=round(res, 2), nyquist_a=round(2 * pix, 2), apix=round(pix, 3), mic_apix=round(mic, 3),
               new_apix=round(new, 3), box_a=round(box_a), box_px=raw, t=time.time())
    t.set("refine", reextract_ask=ask)
    t.note(f"Refine: the map ({res:.2f} Å) is near the particles' Nyquist ({2 * pix:.2f} Å at {pix:.2f} Å/px) - a "
           f"re-extraction at {new:.2f} Å/px in a {box_a:.0f} Å box is proposed: confirm it on the Refine card")


def _reextract_pixel(project: Project, raw: int, mic: float) -> float:
    """The pixel (Å) a full-size re-extraction cut raw px wide at the micrographs' mic Å/px gets: mic, or coarser
    where its refinement would not fit pad 2 on the session's GPU (pipeline_jobs.live_box, as _reextract applies it)."""
    from ..pipeline_jobs import live_refine_box
    budget = _gpus.refine_budget(project)
    return mic if budget is None else raw * mic / live_refine_box(project, raw, mic, budget)


def confirm_reextract(project: Project, box_a: float | None) -> dict:
    """The Refine card's answer to the proposed re-extraction: box_a (Å) - the next rounds refine a full-size
    re-extraction of the selection in that box; None - not now (not proposed again; reextract_box_a still sets it)."""
    with _state._locked(project):
        d = _state.load(project)
        s = d["stages"]["refine"]
        ask = s.pop("reextract_ask", None)
        if box_a is None:
            s["reextract_no"] = True
            _state.event(d, "Refine: no re-extraction for now (the refinement goes on with the particles it has)")
        else:
            b = float(box_a)
            if not 0 < b <= 5000:
                raise ValueError("the box is given in Å, more than 0")
            if why := _freed_refusal(project, d["stages"]):     # (freed since it was proposed: the ask stays)
                raise ValueError(why)
            s["options"]["reextract_box_a"] = b
            s["reextract_round"] = True              # (one round on the selection it has: also after the collection)
            _state.event(d, f"Refine: the next round refines a re-extraction of the selection in a {b:.0f} Å box"
                  + (f" ({round(b / ask['mic_apix'])} px)" if ask and ask.get("mic_apix") else "")
                  + ", at the finest pixel size whose refinement fits the GPU with padding")
        _state.save(project, d)
    from .. import audit
    audit.record(project, "live.stream_changed", None, stage="refine", how="reextract",
                 changed={"reextract_box_a": [0, box_a]}, at_item=None, catchup=None)
    return _counts.status(project)


def _res(project: Project, j: Job | None) -> float | None:
    s = project.summary_of(j) if j is not None and j.status == "finished" else {}
    r = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
    return float(r) if r else None


def _keep_best(t: _ticker._Tick, rf: Job | None):
    """The best refinement so far (`best`): a later round that came out worse (INX-6: 11.0 A on 35k particles after
    5.1 A on 20k - the restart from the map diverged, the selection kept most junk classes) is noted, and the next
    round starts from the best map, not from the worse one."""
    r = _res(t.p, rf)
    if r is None or t.st["refine"].get("best") == rf.id:
        return
    try:
        best = t.p.job(t.st["refine"]["best"]) if t.st["refine"].get("best") else None
    except (KeyError, ValueError, LookupError):
        best = None
    rb = _res(t.p, best)
    if rb is None or r <= rb:
        t.set("refine", best=rf.id)
    elif t.st["refine"].get("worse") != rf.id:
        t.set("refine", worse=rf.id)
        t.note(f"Refine: {rf.name} came out worse ({r:.2f} Å) than {best.name} ({rb:.2f} Å) - the best map stays "
               f"{best.name}, and the next round starts from it")
