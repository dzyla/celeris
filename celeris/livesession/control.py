# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""What the user changes: the session's settings, a stage's job / state / options, the micrograph gate, the pick
stage's extra pickers, picking limits, an Extract made again. Part of the Live session (livesession/__init__.py)."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager, nullcontext

from ..project import Job, Project
from . import class2d as _class2d
from . import counts as _counts
from . import gpus as _gpus
from . import jobs as _jobs
from . import movies as _movies
from . import replace as _replace
from . import state as _state
from . import ticker as _ticker

__all__ = ("collection_finished", "set_kind_route", "StaleChoice", "CHOICES", "_route_refusal", "_set_route", "apply_gate", "_audit_stage", "OPTION_LIMITS", "SETTINGS_TYPE", "_option_refusal", "_checked_options", "_stored_options", "_imported", "_check_also", "configure", "_extract_again", "_extract_overrides", "_extract_successor",
           "_follow_on", "form_stage", "_gate_job", "gate_numbers", "_gate_one", "GATE_PICKERS", "LEARNED",
           "_learned_picker", "_merge_members", "MERGE_PICKERS", "panel_gate", "REGATE_S", "_replaced_extract",
           "_pick_catchup", "request_reextract", "_retire_2d", "_rewire_extract", "set_pick_limits", "_set_stage", "set_stage",
           "_stage_problem", "_typed_boxes",)
# (the names this part owns: livesession/__init__.py forwards them)


CHOICES = ("spa", "template", "sta")


class StaleChoice(ValueError):
    """A kind / route choice made from an older revision of the session than the one it has now."""


def _route_refusal(project: Project, d: dict, route: str):
    """ValueError when the session in d cannot change to this route now (nothing is changed)."""
    if route not in ("template", "classical"):
        raise ValueError("Choose classical or template")
    st = d["stages"]
    pick = _state._stage_job(project, st["pick"])
    if route == "template" and pick and pick.type != "TemplateMatch":
        raise ValueError("Choose TemplateMatch on the Pick card before switching to Template poses")
    for k in _state._stages(d)[len(_state.STREAM_STAGES):]:
        j = _state._stage_job(project, st[k])
        # A hand selection stays "waiting" even after Stop. It holds no worker.
        if j and j.status in ("queued", "running"):
            raise ValueError(f"Stop {_state.NAMES[k]} before changing routes")


def _set_route(d: dict, route: str):
    """d's route changed (asked first: _route_refusal): the stages after the streams stopped, each route's refine stage
    kept apart, the choice's revision counted."""
    st = d["stages"]
    for k in _state._stages(d)[len(_state.STREAM_STAGES):]:
        st[k]["state"] = "stopped"
        st[k].pop("review_paused", None)         # (stopped: no review pause left to answer on either route)
    # Keep each route's settings and results separate, including its best refinement.
    d["other_refine"], st["refine"] = st["refine"], d.get("other_refine") or dict(
        state="stopped", job=None, auto=True,
        options=dict(_state.OPTIONS["refine"], **_state.TEMPLATE_REFINE))
    st["refine"].pop("review_paused", None)
    rv = d.get("review") if isinstance(d.get("review"), dict) else {}
    if rv.get("hold"):                           # (the other route's question: no answer to it may change this route's
        rv["hold"] = None                        # stages - asked again on that route if its result is still flagged)
        _state.event(d, "Review: the route changed - the review question of the other route is closed")
    d["route"] = route
    d["kind_rev"] = int(d.get("kind_rev") or 0) + 1
    _state.event(d, "Route: " + ("Template poses" if route == "template" else "Classical"))


def set_kind_route(project: Project, choice: str, rev) -> dict:
    """The Live page's kind menu as one change: spa (single particles, the classical route), template (single
    particles on template poses) or sta (subtomogram averaging; the route is kept for the way back). rev: the
    revision of the choice the page read (status kind_rev); a choice made from another revision - another choice came
    first, or two arrived out of order - is refused (StaleChoice) and nothing changes. Every check is asked before
    anything is written: the kind and the route change together or not at all. Returns the session's status."""
    from .. import audit, livesta
    from ..scheduler import HOLD
    if choice not in CHOICES:
        raise ValueError(f"kind {choice!r}: spa, template or sta")
    if isinstance(rev, bool) or not isinstance(rev, (int, str)) or not str(rev).strip().isdigit():
        raise ValueError("rev: the revision of the session's kind the page read (a whole number)")
    kind = "sta" if choice == "sta" else "spa"
    route = None if kind == "sta" else "template" if choice == "template" else "classical"
    with HOLD, _state._locked(project):
        was = livesta.kind(project)
        d = _state.load(project)
        if was == livesta.KIND:
            livesta.fill(d)
        if int(rev) != int(d.get("kind_rev") or 0):
            raise StaleChoice("The session's kind was changed meanwhile: the page now shows it as it is")
        new_kind = kind != d.get("kind", "spa")
        new_route = route is not None and route != d.get("route", "classical")
        if new_kind:
            livesta.kind_refusal(d)
        if new_route:
            _route_refusal(project, d, route)
        if new_kind:
            livesta.set_kind_in(d, kind)
        if new_route:
            _set_route(d, route)
        if new_kind or new_route:
            d["kind_rev"] = int(rev) + 1
            _state.save(project, d)
    if new_kind or new_route:
        audit.record(project, "live.session_changed", None, **({"kind": kind} if new_kind else {}),
                     **({"route": route} if new_route else {}))
    return _counts.status(project)


def configure(project: Project, *, route=None, jobs_per_gpu=None, gpu_yield=None, rounds=None):
    """SPA session choices. Zero restores automatic sizing. Never change a running worker's GPU claim. rounds: the
    Live nodes' round jobs "chain" (one GPU round at a time, default) or "parallel" (livebranch.tick)."""
    if rounds is not None and rounds not in ("chain", "parallel"):
        raise ValueError("rounds: chain or parallel")
    from ..gpulock import MAX_SLOTS
    from ..scheduler import HOLD
    if gpu_yield is not None and type(gpu_yield) is not bool:
        raise ValueError("gpu_yield must be true or false")
    if jobs_per_gpu is not None and (type(jobs_per_gpu) is not int or not 0 <= jobs_per_gpu <= MAX_SLOTS):
        raise ValueError(f"jobs_per_gpu must be 0 (automatic) or an integer from 1 to {MAX_SLOTS}")
    with HOLD, _state._locked(project):
        d = _state.load(project)
        st = d["stages"]
        if route is not None and route != d.get("route", "classical"):
            _route_refusal(project, d, route)
            _set_route(d, route)
        if jobs_per_gpu is not None:
            d["jobs_per_gpu"] = jobs_per_gpu
        if rounds is not None and rounds != d.get("rounds", "chain"):
            d["rounds"] = rounds
            _state.event(d, "Round jobs: " + ("in a chain, one at a time" if rounds == "chain" else "in parallel"))
        if gpu_yield is not None:
            d["gpu_yield"] = gpu_yield
        _state.save(project, d)
        asked = {k: v for k, v in dict(route=route, jobs_per_gpu=jobs_per_gpu, gpu_yield=gpu_yield,
                                       rounds=rounds).items() if v is not None}
        if asked:
            from .. import audit
            audit.record(project, "live.session_changed", None, **asked)
        if gpu_yield is False:
            _ticker._clear_yields(project, d, _ticker._yield_requests(project.jobs()), reset_rounds=True)
        if jobs_per_gpu is not None:
            for k in _state._stages(d):
                if k not in _state.MOVIE_STAGES + ("class2d", "abinitio", "reconstruct", "refine"):
                    continue
                j = _state._stage_job(project, st[k])
                if j and j.status in ("queued", "waiting"):
                    key = "movies" if k in _state.MOVIE_STAGES else k if k in ("class2d", "reconstruct") else "three_d"
                    want = _gpus._share_params(project, j, key)
                    if want:
                        project.set_params(j, **want)
            from .. import livebranch              # (the nodes' queued GPU rounds too: session jobs like the stages')
            for j in livebranch.queued_gpu_rounds(project):
                want = _gpus._share_params(project, j, "three_d")
                if want:
                    project.set_params(j, **want)


def collection_finished(project: Project, finished: bool = True) -> dict:
    """The user's end of the collection (the Live page's Collection finished, POST /api/project/session
    {collection_finished}, MCP live_collection_finished): the collection counts as over once no new movie has come for
    FINISH_SETTLE_S - 2D's last round, the final selection, ab initio's min_final and the refinement's last round
    follow. finished False takes it back (the collection goes on). A movie that comes after the end it caused takes it
    back too (select._collection_over, movies._t_chain_). Returns the session's status."""
    if type(finished) is not bool:
        raise ValueError("collection_finished must be true or false")
    with _state._locked(project):
        d = _state.load(project)
        s = d["stages"]["import"]
        if finished and not _state._stage_job(project, s):
            raise ValueError("the session has no Import movies stage job: there is no collection to finish")
        if bool(s.get("finished")) != finished:
            if finished:
                s["finished"] = time.time()
                s.pop("paused", None)
                _state.event(d, "Collection finished: the session ends the collection once the last movies have "
                                "been taken in")
            else:
                s.pop("finished", None)
                _state.event(d, "Collection finished taken back: the session waits for more movies")
            _state.save(project, d)
            changed = True
        else:
            changed = False
    if changed:
        from .. import audit
        audit.record(project, "live.session_changed", None, collection_finished=finished)
    return _counts.status(project)


def set_stage(project: Project, stage: str, job=None, state: str | None = None, auto: bool | None = None,
              options: dict | None = None, once: bool = False) -> dict:
    """Change one stage: its job (any job of the stage's types; "" clears it; the micrograph gate: "panel" = a Curate
    job following the motion stage's micrograph panel, made now), state (running / paused / stopped), auto and options;
    once: run the stage at the next tick as if auto were on (for a stage with auto off). Stopping stops the stage's
    running job (the micrograph gate: the pick stage's job takes every micrograph again); starting clears its failure
    count (a stage that gave up retries)."""
    from .. import livesta
    from ..livequota import making
    if stage in livesta.STAGES:                  # (a stage of subtomogram averaging: livesta.py)
        with making("sta"):
            d = livesta.set_stage(project, stage, job, state, auto, options, once)
        _audit_stage(project, d, stage, job, state, auto, options, once)
        return d
    if stage not in _state.ALL_STAGES:
        raise ValueError(f"no live stage {stage!r} ({', '.join(_state.ALL_STAGES)})")
    from ..scheduler import HOLD
    guard = HOLD if (job is not None or state == "running") and stage in _state.MOVIE_STAGES else nullcontext()   # (▶: never
    #                                                     between a settings change's read and its stop - livestream)
    with guard, _state._locked(project), making("spa"):
        if options and state == "stopped":       # a Stop with options: the options first, whole (checked, saved,
            d = _set_stage(project, stage, None, None, None, options)     # recorded). In one step the stage's job was
            _audit_stage(project, d, stage, None, None, None, options, False)   # stopped before an option was
            options = None                       # refused: the job stopped, the stage's change neither saved nor recorded
        d = _set_stage(project, stage, job, state, auto, options, once)
    _audit_stage(project, d, stage, job, state, auto, options, once)
    return d


def _audit_stage(project, d: dict, stage: str, job, state, auto, options, once) -> None:
    """A person's change to a Live stage in the project's audit trail (the session's own changes - the tick's - go
    through _set_stage and are not a person's): what was asked, and the stage's job after it."""
    what = {k: v for k, v in dict(state=state, auto=auto, options=options).items() if v is not None}
    if job is not None:
        what["job_asked"] = str(job)
    if once:
        what["once"] = True
    if not what:
        return
    from .. import audit
    audit.record(project, "live.stage_changed", None, stage=stage, stage_job=(d["stages"].get(stage) or {}).get("job"),
                 **what)


@contextmanager
def form_stage(project, stage, *, new=False):
    """Keep the dashboard queue out between making/editing a movie job and assigning its Live parameters."""
    if not stage:
        yield lambda j: None
        return
    if stage not in _state.MOVIE_STAGES:
        raise ValueError(f"Unknown live movie stage {stage!r}")
    from ..scheduler import HOLD, cancel

    def assign(j):
        try:
            set_stage(project, stage, job=j.id)
        except (ValueError, KeyError, LookupError):
            if new and project.job(j.id).status in ("queued", "waiting"):
                cancel(project, j)
                project.set_params(j, request_id=None)    # the corrected form retries with the same request id
            raise

    with HOLD:
        yield assign


def set_pick_limits(project: Project, threshold="same", min_ice=None, max_std=None, max_mean=None,
                    apply: str = "new") -> dict:
    """The pick stage's job's threshold and limits changed from the Live page (pickthreshold.set_threshold on that job:
    from its stored candidates, every micrograph picked so far and every new one - no picking again). apply "new":
    the particles the extract stage's job has cut stay as they are, the micrographs it extracts from now on use the
    new picks; "all": also every micrograph extracted again with the new picks (request_reextract: a new Extract job
    of the stage, made once the running pick job has applied the change). threshold "same": as it is; None:
    automatic per micrograph. Returns pickthreshold's answer + reextract (the request, or None)."""
    from .. import pickthreshold as pt
    if apply not in ("new", "all"):
        raise ValueError(f"apply {apply!r}: new or all")
    d = _state.load(project)
    pk = _state._stage_job(project, d["stages"]["pick"])
    if pk is None or pk.type not in pt.TYPES:
        raise ValueError("the pick stage has no Pick / DeepPick / FilamentNet / TemplateMatch job: its threshold is set on that job")
    cu = _pick_catchup(project, d["stages"]["pick"], pk)     # (asked before anything is written: it may refuse)

    def limits(j):
        cur = pt.values(j)
        th = cur["threshold"] if threshold == "same" else (None if threshold is None else float(threshold))
        # (the threshold as it is: its mode too - a number alone is a z threshold, and an FDR job's limit-only edit
        # switched it to its stored z)
        mode = {k: cur[k] for k in ("threshold_by", "fdr") if threshold == "same" and cur.get(k) is not None}
        return pt.set_threshold(project, j, th, min_ice, choice="here", max_std=max_std, max_mean=max_mean, **mode)
    r = limits(pk)
    if cu is not None:                           # the stage's catch-up job copied the limits when it was made: it takes
        try:                                     # the change too, or the stage would pick with the old ones after the
            rc = limits(cu)                      # switch (only the values changed: its own others stay)
        except ValueError as e:                  # (started on a cluster lane since it was asked: said, not lost)
            rc = {}
            with _state._locked(project):
                d = _state.load(project)
                _state.event(d, f"Pick: {cu.name} keeps its earlier threshold ({e})")
                _state.save(project, d)
        if rc.get("changed") and not r.get("changed"):
            r = dict(r, changed=True)
    req = request_reextract(project, project.job(pk.id)) if apply == "all" else None
    with _state._locked(project):
        d = _state.load(project)
        if r.get("changed"):
            _state.event(d, f"Pick: {pk.name} keeps {pt._text(pt.values(project.job(pk.id)))}"
                  + (f", max local std {max_std:g}" if max_std is not None else "")
                  + (f", max |local mean| {max_mean:g}" if max_mean is not None else "")
                  + (" - every micrograph extracted again" if req else
                     " - micrographs extracted from now on use it; what was extracted stays"))
        _state.save(project, d)
    return dict(r, reextract=req)


def _pick_catchup(project: Project, s: dict, pk: Job) -> Job | None:
    """The pick stage's catch-up job made to replace pk (livestream, every item again), None when there is none; a
    threshold change is refused while it runs on a cluster lane, which takes one only when it has ended."""
    from .. import pickthreshold as pt
    if not isinstance(s, dict) or not s.get("catchup"):
        return None
    try:
        c = project.job(int(s["catchup"]))
    except (KeyError, ValueError, LookupError, TypeError):
        c = None
    if c is None or c.status in ("failed", "cancelled", "deleted") or c.type not in pt.TYPES or \
            int(c.params.get("live_catchup_of") or 0) != pk.id:
        return None
    if c.status == "running" and c.params.get("run_device") == "cluster":
        raise ValueError(f"not now: {c.name} is picking every micrograph again on a cluster lane and takes a new "
                         "threshold only when it has ended; change it once the stage has switched to it")
    return c


def request_reextract(project: Project, pk: Job) -> dict:
    """Every micrograph of the extract stage extracted again from the pick stage's job's picks as they are now (after
    a threshold change): noted in live.json (stage extract, `reextract`); the tick makes a new Extract job like the
    stage's on the same picks once the pick job has applied its threshold revision (_extract_again). A new job, not the
    same one cutting again: the particles of the old one stay as they are - its Select jobs, 2D rounds and
    refinements keep reading them - and the uids of unchanged picks are the same in both (project.particle_uids:
    the movie and the position)."""
    with _state._locked(project):
        d = _state.load(project)
        s = d["stages"]["extract"]
        ex = _state._stage_job(project, s)
        if ex is None or ex.type != "Extract":
            raise ValueError("the extract stage has no Extract job to extract again")
        if int(ex.params.get("picks") or 0) != pk.id:
            raise ValueError(f"{ex.name} cuts the picks of job {int(ex.params.get('picks') or 0):03d}, not {pk.name}'s")
        req = dict(pick=pk.id, rev=int(pk.params.get("threshold_rev") or 0), t=round(time.time(), 1), old=ex.id)
        s["reextract"] = req
        s.pop("why", None)
        _state.event(d, f"Extract: every micrograph to be extracted again from {pk.name}'s picks (a new Extract job once "
                 f"{pk.name} has applied its new threshold; {ex.name} keeps its particles)")
        _state.save(project, d)
    return req


def _extract_again(t, ex: Job, pick: Job) -> Job:
    """The re-extraction asked for (request_reextract): once the pick job has applied the threshold revision of the
    request, a new Extract job like the stage's (same settings and lane) on the same picks takes the stage, live; the
    old one is stopped as replaced (its particles kept). Continuous 2D then starts again on the new job from the old
    2D job's last classes (_class2d_live: live_start_classes). Returns the stage's job (the old one while it waits)."""
    from .. import pickthreshold as pt
    s = t.st["extract"]
    req = s.get("reextract") or {}
    if int(req.get("old") or 0) != ex.id or int(req.get("pick") or 0) != pick.id:
        t.set("extract", reextract=None)
        t.note(f"Extract: the re-extraction asked for is dropped (the stage's jobs changed since: {ex.name} on "
               f"{pick.name}'s picks)")
        return ex
    if s["state"] == "stopped":
        t.why("extract", "every micrograph is to be extracted again: start the stage (▶)")
        return ex
    p = t.p.job(pick.id)
    if pt._applied(p.params) < int(req.get("rev") or 0) or pt.pending(p):
        t.why("extract", f"every micrograph is to be extracted again once {pick.name} has applied its new threshold "
                         "(it does before its next micrograph, or within a few seconds while it waits)")
        return ex
    n_old = _counts._so_far(t.p, ex)
    new = _extract_successor(t.p, ex, pick, params=dict(live_reextract_of=ex.id))
    _replace._retire(t.p, ex.id)
    t.use("extract", new)
    t.set("extract", reextract=None, assigned=time.time(), seen_end=[int(new.id), _jobs._end_stamp(new)], fails=None,
          gave_up=None,
          reextracted=dict(old=ex.id, new=new.id, t=round(time.time(), 1), old_micrographs=n_old[0],
                           old_particles=n_old[1], threshold=pt._text(pt.values(p))))
    t.make_live("extract", new)
    t.note(f"Extract: {new.name} extracts every micrograph again from {pick.name}'s picks ({pt._text(pt.values(p))}); "
           f"{ex.name} is stopped and keeps its {n_old[1]:,} particles of {n_old[0]:,} micrographs")
    gone = _retire_2d(t.p, t.d, ex.id)
    if gone:
        t.note(gone)
    return t.p.job(new.id)


def _set_stage(project: Project, stage: str, job, state, auto, options, once=False, retire=None) -> dict:
    d = _state.load(project)
    if stage not in _state._stages(d):
        raise ValueError(f"{_state.NAMES[stage]} is not on this Live route")
    s = d["stages"][stage]
    if d.get("route") == "template" and job and stage in ("reconstruct", "refine"):
        raise ValueError("The template route creates its own reconstruction and refinement jobs")
    # Everything that can be refused is asked first - the state's name, the lane's code, every option as it would be
    # stored - and only then is anything done: a request with a job, a state and options is taken whole or not at all
    # (a refusal after the job change had retired the old job, with nothing saved or recorded).
    if state is not None and state not in ("running", "paused", "stopped"):
        raise ValueError(f"state {state!r}: running, paused or stopped")
    stored = None
    if options:
        options = _checked_options(project, stage, s, job, options)
        stored = _stored_options(project, d, stage, s, job, options)
    if state == "running" and job in (None, ""):   # (a stage fed on a cluster lane whose nodes run other code: refused;
        from ..cluster import lane_code_problem    # with a job chosen in the same request: asked of that job below)
        sj = _state._stage_job(project, s) if job is None else None
        why = lane_code_problem(project, sj if sj is not None else (stored or {}).get("lane", s["options"].get("lane")))
        if why:
            raise ValueError(f"{_state.NAMES[stage]}: {why}")
    if job is not None:
        if job == "":
            old = _state._stage_job(project, s)
            if old is not None and stage in _state.MOVIE_STAGES and _jobs._is_live(old):   # (under HOLD: set_stage)
                if old.status == "running" and old.params.get("run_live") is not False:   # (how it runs: live set on assignment
                    #                                                          does not make a regular run wait)      # (a live job waits for new input: cleared, it went on unmanaged and
                    raise ValueError(f"{old.name} runs for the session: stop the {_state.NAMES[stage]} stage first "
                                     "(⏹), then clear its job")                  # Stop all missed it)
                if old.params.get("live_yield"):   # (gave its GPU back: no stage wakes it now, and the queue read it
                    project.set_params(old, live_yield=False)   # as suspended for ever - the jobs made on it waited)
                if old.status in ("queued", "waiting"):   # (not started: cancelled, not left for the queue to start unmanaged)
                    from ..scheduler import cancel as _cancel
                    _cancel(project, old)
                    _state.event(d, f"{_state.NAMES[stage]}: {old.name} cancelled - the stage has no job now")
            # (a regular job - not live - taken off the stage is a regular job again: it ends on its own)
            s["job"] = None
        else:
            if stage == "micgate" and job == "panel":
                mc = _state._stage_job(project, d["stages"]["motion"])
                if mc is None or mc.type != "MotionCtf":
                    raise ValueError("choose the Motion & CTF stage's job first: the gate follows its micrograph panel")
                job = panel_gate(project, mc).id
            j = project.job(job)
            if d.get("route") == "template" and stage == "pick" and j.type != "TemplateMatch":
                raise ValueError("Template poses requires a TemplateMatch picker")
            if j.type not in _state.TYPES[stage]:
                raise ValueError(f"{j.name} is a {j.type} job, not {' or '.join(_state.TYPES[stage])}")
            if j.status == "deleted":
                raise ValueError(f"{j.name} was deleted: choose another job")
            why = _stage_problem(project, d, stage, j)
            if why:
                raise ValueError(why)
            if state == "running":               # (started in the same request: its lane's code, before anything is done)
                from ..cluster import lane_code_problem
                if why := lane_code_problem(project, j):
                    raise ValueError(f"{_state.NAMES[stage]}: {why}")
            if stage == "class2d" and s["job"] not in (None, j.id) and _movies._cluster_forms() and \
                    (why := _replace._shares_submission(project, _state._stage_job(project, s))):
                raise ValueError(why)            # (refused before anything is written: the chosen job keeps its mark)
            if stage == "pick" and j.type in LEARNED:       # a trained network: on the motion stage's micrographs
                made = _learned_picker(project, d, j)
                if made.id != j.id:
                    _state.event(d, f"{_state.NAMES[stage]}: {made.name} picks with {j.name}'s network (nothing trained again)")
                j = made
            old = s["job"]
            if s["job"] != j.id and "settings" in s["options"] and not (options or {}).get("settings"):
                s["options"]["settings"] = {}      # its own settings now (the form made it with the ones wanted)
            if s["job"] != j.id:
                for f in ("why", "pending", "eta_at", "fails", "gave_up", "idle", "finished", "paused"):   # (about the
                    s.pop(f, None)                                                                     # old one)
            s["job"] = j.id
            s["assigned"] = time.time()             # (a stop before this is not "stopped on its page": _user_stopped)
            _jobs.mark_seen(s, j)                   # (its end as the user saw it: _ended_since)
            if j.params.get("live_replaced"):        # (chosen again after the session replaced it)
                j = project.set_params(j, live_replaced=False)
            if old not in (None, j.id) and stage == "micgate":
                try:                                # the former gate: an ordinary (one-time) job again
                    oj = project.job(old)
                    if oj.type == "Curate" and oj.params.get("live"):
                        project.set_params(oj, live=False)
                except (KeyError, ValueError, LookupError):
                    pass
            if old not in (None, j.id) and stage in _state.MOVIE_STAGES:
                _replace._retire(project, old)               # the stage's former live job: not on beside its successor
                if stage == "extract":
                    _retire_2d(project, d, old)
            elif old not in (None, j.id) and stage in ("class2d", "refine"):
                if stage == "refine":
                    s["replaced"] = old             # (its best round: the start of the job that replaces it)
                if stage == "class2d" and _movies._cluster_forms():   # (cluster lanes: a failed stop said; the tick's sweep
                    retire = retire or _replace._replace_here(d)       # stops the jobs listed here that are still at work)
                    s["retired"] = sorted({*(int(x) for x in s.get("retired") or []), int(old)})
                (retire or _replace._retire)(project, old)   # a continuous 2D / refinement replaced (⚙: a new job from its
                                                    # settings): stopped, its rounds' results kept - else
                                                    # it would wait for rounds that never come, holding its GPU
            if state is None and (s["state"] == "stopped" and j.status in ("running", "queued")
                                  or s["state"] == "paused" and s.get("auto_paused") and old != j.id):
                s["state"] = "running"              # its job runs: the card says so, not "stopped"; a stage the session
                s["resumed"] = time.time()          # paused because its job was stopped on its page goes on with the
                _jobs.mark_seen(s, j)
                _state.event(d, f"{_state.NAMES[stage]} running")  # job chosen in its place
            beside = _follow_on(project, stage, j)
            _jobs._make_live(project, stage, project.job(j.id), s["state"])
            _state.event(d, f"{_state.NAMES[stage]}: {j.name}" + (f" ({j.status})" if j.status not in ("finished",) else "")
                  + (f", starts beside {beside.name} (running)" if beside is not None else ""))
    if state is not None:
        if state not in ("running", "paused", "stopped"):
            raise ValueError(f"state {state!r}: running, paused or stopped")
        if state == "running":                  # (a stage fed on a cluster lane whose nodes run other code: refused)
            from ..cluster import lane_code_problem
            sj = _state._stage_job(project, s)
            why = lane_code_problem(project, sj if sj is not None else s["options"].get("lane"))
            if why:
                raise ValueError(f"{_state.NAMES[stage]}: {why}")
        s.pop("stop_failed", None)
        if state == "stopped":
            s["stopped_at"] = time.time()           # (a job started after this is adopted: _adopt)
        j = _state._stage_job(project, s)
        if state == "stopped":                      # (but never the run this Stop is for: its claim's token)
            s["stopped_attempt"] = j.params.get("run_attempt") if j is not None and j.status == "running" else None
        for x in ([j] if j is not None else []) + (_merge_members(project, s) if stage == "pick" else []):
            if state != "stopped":
                break
            if x.params.get("live_yield"):    # its job ends; one not started yet is cancelled (else it would
                project.set_params(x, live_yield=False)
            from ..scheduler import cancel, stop   # start once a GPU frees and the stage would adopt it: _adopt)
            try:
                if x.status == "running":
                    stop(project, x)
                elif x.status == "queued":
                    cancel(project, x)
            except (ValueError, PermissionError) as e:
                # (the queue started it between this read and the cancel - a ■ takes no HOLD, a stop may take
                # seconds: stopped as the running job it is now. Left running it was adopted at the next tick, the
                # stage running again though the user had stopped it)
                why, asked = str(e), False
                try:
                    now_ = project.job(x.id)
                    if x.status == "queued" and now_.status == "running":
                        stop(project, now_)
                        asked = True             # (the stop was taken: it ends within seconds)
                except (ValueError, PermissionError, KeyError, LookupError) as e2:
                    why = str(e2)
                try:                             # still at work (a cluster's cancel command unreachable): said on
                    left = not asked and project.job(x.id).status in ("running", "queued")   # the card - it showed
                except (KeyError, ValueError, LookupError):                      # "stopped" while the job ran on
                    left = False
                if left:
                    s["stop_failed"] = f"{x.name} could not be stopped: {why} - it still runs; ■ again, or stop it " \
                                       "on its page"
                    _state.event(d, f"{_state.NAMES[stage]}: {s['stop_failed']}")
        s.pop("auto_paused", None)
        if state == "running" and all(x["state"] == "stopped" for x in d["stages"].values()):
            d["review"]["auto_retried"] = False  # a new session (every stage stopped): its one unattended retry again,
            a_ = d["stages"]["abinitio"]         # and its one automatic ab initio repeat (refine._ab_again: again_for
            a_["again_session"] = a_.get("again_for")    # as it was when the session started is not one of this session)
        if state == "running":                  # ▶ is a "go on" even when it already ran: a job the user stopped on its
            s["resumed"] = time.time()           # page just before no longer pauses the stage at the next tick - also
            if j is not None:                    # when the wall clock has stepped back since that stop (WSL steps it
                now = s["resumed"]               # ~1.8 s back every ~25 s on a loaded machine: the stop read as later
                ended = float(j.params.get("run_finished") or j.params.get("ended_at") or 0)   # (ended_at: one that
                s["resumed"] = max(now, min(ended + 1e-3, now + _movies.PLAY_SKEW_S))            # never ran)
                # than the ▶ and paused the stage again, tests/test_live_cluster.py test_a_node_lost_costs_one_
                # submission) - by at most PLAY_SKEW_S: an end stamped by a node whose clock runs ahead must not make
                # a failure after the ▶ read as one before it (_retry: not counted, started again for ever)
            _jobs.mark_seen(s, j)                # (and the end it had: _ended_since judges by that, not by the clock)
            s.pop("fails", None)
            s.pop("gave_up", None)
            s.pop("terminal_failure", None)
            s.pop("idle", None)                  # (a job that did nothing when started again: once more)
            s.pop("disk_resumed", None)
            s.pop("disk_failure", None)
            for f in ("also_fails", "also_gave_up", "merge_fails", "merge_gave_up"):   # (the pick stage's extra pickers and merge)
                s.pop(f, None)
        s["state"] = state
        if stage in _state.MOVIE_STAGES and state != "running":
            _jobs.release_chain_hold(project.root)   # (a chain killed for memory, no longer started again: its memory
            #                                          is not held for it - another movie stage's: held again at the tick)
        if j is not None:                        # a live job: paused takes nothing new, ▶ goes on (no Resume)
            _jobs._pause_live(project, j, state == "paused")
        if stage == "pick":                      # (the extra pickers too; the merge follows them)
            for x in _merge_members(project, s):
                if x.type != "MergePicks":
                    _jobs._pause_live(project, x, state == "paused")
        if s.get("catchup"):                     # a catch-up job (livestream): paused with the stage, gone with ■
            try:
                c = project.job(int(s["catchup"]))
            except (KeyError, ValueError, LookupError):
                c = None
            if c is not None and state == "stopped":
                _replace._retire(project, c.id, any_job=True)
                for f in ("catchup", "catchup_left", "catchup_need"):
                    s.pop(f, None)
                _state.event(d, f"{_state.NAMES[stage]}: {c.name} (catching up with the new settings) stopped with the stage")
            elif c is not None:
                _jobs._pause_live(project, c, state == "paused")
        if state == "running" and j is not None and j.params.get("live_stop") and _jobs._local(j) and \
                not project.job(j.id).params.get("live_new_settings"):   # (stopping to take new settings: stands)
            try:                                 # ▶ before its chain's process let it go (it reads live_stop between
                project.set_params(j, live_stop=False, _when=("running",))   # passes): the stop taken back, it runs
            except ValueError:                   # on - else it ended after the ▶, read as stopped on its page, and the
                pass                             # stage paused again. (Ended by then: resumed by the tick.)
        _state.event(d, f"{_state.NAMES[stage]} {state}")
    if auto is not None:
        s["auto"] = bool(auto)
    if once:
        s["once"] = True
        _state.event(d, f"{_state.NAMES[stage]}: run once")
    if options:                                  # (as checked above: _stored_options)
        was_also = [int(i) for i in s["options"].get("also") or []] if stage == "pick" else []
        s["options"].update(stored)
        if stage == "pick":
            for i in [i for i in was_also if i not in s["options"]["also"] and i != s.get("job")]:
                _replace._retire(project, i)                 # a picker taken out of the merge: its live run stopped
                _state.event(d, f"Pick: job {i:03d} no longer merged - stopped")
        s.pop("checked", None)                   # an option changed: what was found wanting is looked at again
        if stage == "gate":
            s.pop("rejected_at", None)
    if stage in ("micgate", "pick", "motion") and (job is not None or state is not None):
        msg = apply_gate(project, d)              # the pick stage's job takes the gate now (or every micrograph)
        if msg:
            _state.event(d, msg)
    _state.save(project, d)
    return d


GATE_PICKERS = _state.TYPES["pick"]   # pick-stage jobs that take a curate job
REGATE_S = 60.0         # a running learned picker that has not said it applies the gate this long after it was given
                        # it (summary gate_applied: code of before the gate reads its curate job when it starts) is
                        # started again once (_regate)


def panel_gate(project: Project, mc: Job) -> Job:
    """The micrograph gate that follows a MotionCtf job's micrograph panel: a finished Curate job in mode panel on it
    (an existing one, else a new one, run here: it finishes at once and saves the limits the panel shows for that
    job - curate.run_curate)."""
    from .. import curate as cu
    rows = project.jobs("Curate")
    for r in rows.sort_values("id", ascending=False).itertuples():
        if r.status != "finished":
            continue
        try:
            pr = json.loads(r.params or "{}")
        except (TypeError, ValueError):
            continue
        if str(pr.get("mode") or "") == "panel" and int(pr.get("micrographs") or 0) == mc.id:
            return project.job(int(r.id))
    j = cu.curate_job(project, mc, cu.CurateSettings(mode="panel"), label=f"panel_of{mc.id:03d}")
    cu.run_curate(project, j, log=lambda *a, **k: None)
    return project.job(j.id)


def gate_numbers(project: Project, g: Job | None, mc: Job | None, pick: Job | None = None,
                 ex: Job | None = None) -> dict:
    """The micrograph gate's numbers now: micrographs (of the motion job), passed, rejected, rejected_unpicked (left
    out before the pick job reached them: never picked), picked_rejected (picked before the limits left them out),
    picked_rejected_unextracted (of those, not extracted: never will be), extracted_rejected (extracted: their
    particles left out of the next 2D rounds). {} without a gate or micrographs."""
    from .. import curate as cu
    if g is None or mc is None:
        return {}
    with project._db() as c:
        ids = [int(r[0]) for r in c.execute("SELECT movie_id FROM micrographs WHERE job_id=?", (mc.id,))]
        picked = {int(r[0]) for r in c.execute("SELECT DISTINCT movie_id FROM picks WHERE job_id=?",
                                               (pick.id,))} if pick is not None else set()
        done = {int(r[0]) for r in c.execute("SELECT DISTINCT movie_id FROM chunks WHERE job_id=?",
                                             (ex.id,))} if ex is not None else set()
    try:
        rej = cu.rejected(project, g, ids)
    except (KeyError, ValueError, LookupError, OSError):
        return {}
    pr = rej & picked
    return dict(micrographs=len(ids), passed=len(ids) - len(rej), rejected=len(rej),
                rejected_unpicked=len(rej - picked), picked_rejected=len(pr),
                picked_rejected_unextracted=len(pr - done), extracted_rejected=len(pr & done))


def _gate_job(project: Project, d: dict) -> Job | None:
    """The micrograph gate the pick stage's job should take now: the gate stage's job while that stage runs or is
    paused (stopped: none). Only a finished one (a Curate job waiting for your review passes nothing yet)."""
    s = d["stages"]["micgate"]
    if s.get("state") not in ("running", "paused"):
        return None
    g = _state._stage_job(project, s)
    return g if g is not None and g.status == "finished" else None


def apply_gate(project: Project, d: dict) -> str | None:
    """The pick stage's pickers - its job and the extra pickers merged with it (options also) - given the micrograph
    gate (their curate setting, and the gate among their inputs) - or, with the gate stopped, their curate cleared when
    the session had set it (a curate job of the user's own stays). Written with Project.set_params (one key, also on a
    running job, which reads it on its next pass). Returns an event's text when something changed."""
    mc = _state._stage_job(project, d["stages"]["motion"])
    if mc is None:
        return None
    s = d["stages"]["pick"]
    pks = [_state._stage_job(project, s)]
    for i in (s.get("options") or {}).get("also") or []:
        try:
            pks.append(project.job(int(i)))
        except (KeyError, ValueError, LookupError):
            continue
    g = _gate_job(project, d)
    out = [t for t in (_gate_one(project, pk, mc, g) for pk in pks
                       if pk is not None and pk.type in (*GATE_PICKERS, *MERGE_PICKERS) and pk.status != "deleted") if t]
    return "; ".join(out) or None


def _gate_one(project: Project, pk: Job, mc: Job, g: Job | None) -> str | None:
    if int(pk.params.get("micrographs") or 0) != mc.id:
        return None                              # (a picking job of other micrographs: not the stage's yet)
    cur = int(pk.params.get("curate") or 0) if str(pk.params.get("curate") or "0").isdigit() else 0
    from ..uimeta import display_name
    noun = "Pick" if pk.type == "Pick" else display_name(pk.type)
    if g is None:
        if cur and int(pk.params.get("live_gate") or 0) == cur:
            project.set_params(pk, curate=0, live_gate=0)
            return f"{noun}: {pk.name} takes every micrograph again (the micrograph gate is stopped)"
        return None
    if int(g.params.get("micrographs") or 0) not in (0, mc.id):
        return None
    if cur == g.id:
        return None
    if pk.name in project.lineage(g):            # a gate made from this picker's picks or particles (a Micrograph
        return None                              # subset counting its picks, Best micrographs of its particles): an
        #                                          input of its own input - refused when chosen (_stage_problem)
    project.set_params(pk, curate=g.id, live_gate=g.id, live_gate_at=time.time(), live_regate=False)
    project.add_inputs(project.job(pk.id), g)
    return (f"{noun}: {pk.name} takes only the micrographs {g.name} passes"
            + (" (it runs: from its next micrograph on)" if pk.status == "running" else ""))


def _follow_on(project: Project, stage: str, j: Job) -> Job | None:
    """A Pick / Extract stage job that has not started: set to start beside its input while that runs in another
    process (scheduler.FOLLOWS; a job started by hand and adopted keeps running). Returns that input when it runs now."""
    from ..scheduler import FOLLOWS
    if stage not in ("pick", "extract") or j.type not in FOLLOWS or j.status not in ("queued", "waiting", "finished",
                                                                                      "failed", "cancelled"):
        return None
    if not j.params.get("follow"):
        project.set_params(j, follow=True)
    key = "picks" if stage == "extract" else "micrographs"
    try:
        up = project.job(int(j.params[key])) if j.params.get(key) not in (None, "", 0) else None
    except (KeyError, ValueError, LookupError):
        up = None
    return up if up is not None and up.status == "running" else None


MERGE_PICKERS = ("Pick", "DeepPick")       # pickers the pick stage's `also` takes (live, merged: mergepicks.SOURCES that
#                                           run live beside a MotionCtf; scheduler.FOLLOWS["MergePicks"])


def _check_also(project: Project, d: dict, also, own="stage") -> list:
    """The pick stage's extra pickers as job ids, each a Pick / DeepPick on the motion stage's micrographs, none the
    stage's own job (own: that job when it is chosen in the same request); refused in words otherwise."""
    if isinstance(also, (str, int)):
        also = [x for x in str(also).replace(",", " ").split() if x]
    out = []
    pk = d["stages"]["pick"].get("job") if own == "stage" else own
    mc = d["stages"]["motion"].get("job")
    for x in also:
        j = project.job(int(x))
        if j.type not in MERGE_PICKERS:
            raise ValueError(f"{j.name} is a {j.type} job: a picker merged in Live is a {' or '.join(MERGE_PICKERS)}")
        if float(j.params.get("filament_width_a") or 0) > 0:
            raise ValueError(f"{j.name} picks filaments: only particle picks are merged")
        if j.id == pk or j.id in out:
            raise ValueError(f"{j.name} is already a picker of the stage")
        if mc and int(j.params.get("micrographs") or 0) not in (0, int(mc)):
            raise ValueError(f"{j.name} picks other micrographs than the motion stage's")
        if j.status == "deleted":
            raise ValueError(f"{j.name} was deleted")
        g = d["stages"].get("micgate", {}).get("job")
        if g and j.name in project.lineage(int(g)):   # (the gate the stage's pickers take was made from it)
            raise ValueError(f"the micrograph gate {project.job(int(g)).name} was made from {j.name} (its picks or "
                             "particles): it cannot gate the job it was made from")
        out.append(j.id)
    return out


def _merge_members(project: Project, s: dict) -> list:
    """The pick stage's extra pickers (options also) and its merge job (s merge_job), as jobs that exist."""
    out = []
    for i in list((s.get("options") or {}).get("also") or []) + ([s["merge_job"]] if s.get("merge_job") else []):
        try:
            out.append(project.job(int(i)))
        except (KeyError, ValueError, LookupError):
            pass
    return out


LEARNED = ("DeepPick", "FilamentNet")          # pick-stage jobs with a trained network (_learned_picker)


SETTINGS_TYPE = dict(class2d="Class2D", abinitio="InitialModel", refine="Refine3D")  # the job a stage's settings
#                                                                                       option makes (none chosen yet)
# The card options' limits (one rule for the Cards and the Live nodes' triggers: livebranch checks those): a value
# outside them is a slip (seconds for minutes, a factor for a percentage), refused with the range, not stored to make
# the line stall, end the collection between two movies or start a round on every particle
OPTION_LIMITS = {
    ("import", "stable_s"): (0.0, 3600.0, "s a movie's size must hold still before it is read"),
    ("import", "pause_after_s"): (60.0, 30 * 86400.0, "s without a new movie before the session counts as paused "
                                                      "(movies come every 10 - 120 s)"),
    ("import", "end_after_s"): (60.0, 30 * 86400.0, "s without a new movie before the collection counts as over (movies "
                                                    "come every 10 - 120 s; under a minute it would end between two)"),
    ("class2d", "every_s"): (30.0, 7 * 86400.0, "s between 2D rounds"),
    ("class2d", "first_after_s"): (0.0, 7 * 86400.0, "s"),
    ("class2d", "grow"): (1.0, 100.0, "x the last round's particles for a new batch round (at least one new "
                                      "particle each round)"),
    ("refine", "grow"): (1.0, 100.0, "x the selection of the last refinement round"),
    ("reconstruct", "every_s"): (0.0, 7 * 86400.0, "s"),
    ("select", "max_res_a"): (2.0, 1000.0, "A, the worst class resolution kept"),
    ("select", "min_share"): (0.0, 1.0, "of the particles a kept class holds (a fraction, not a percentage)"),
    ("refine", "reextract_box_a"): (0.0, 5000.0, "A (0: as extracted)"),
}


def _checked_options(project: Project, stage: str, s: dict, job, options: dict) -> dict:
    """options as given, each value refused now when out of range (OPTION_LIMITS, _option_refusal); a stage's
    settings coerced as the job it makes would take them (a symmetry or number no job runs with is refused now, not
    found when the first round is due, hours later); the reconstruct stage's sym as a point group."""
    out = dict(options)
    for k, v in options.items():
        d0 = _state.OPTIONS[stage].get(k)
        if isinstance(d0, (int, float)) and not isinstance(d0, bool) and not isinstance(v, bool):
            try:
                v = type(d0)(v)
            except (TypeError, ValueError):
                raise ValueError(f"{stage} {k}: {v!r} is not a number") from None
            if why := _option_refusal(stage, k, v):
                raise ValueError(why)
    if isinstance(options.get("settings"), dict) and options["settings"] and stage in SETTINGS_TYPE:
        sj = None
        try:
            sj = project.job(job) if job not in (None, "", "panel") else _state._stage_job(project, s)
        except (KeyError, ValueError, LookupError, TypeError):
            pass
        typ = sj.type if sj is not None and sj.type != "Select" else SETTINGS_TYPE[stage]
        from ..jobspec import coerce
        out["settings"] = dict(options["settings"], **coerce(_jobs._spec(typ).settings, options["settings"]))
    if stage == "refine" and float(out.get("reextract_box_a") or 0) > 0 and not float(
            (s.get("options") or {}).get("reextract_box_a") or 0) > 0:
        from . import refine as _refine           # (turned on: refused while freed micrographs would be left out)
        if why := _refine._freed_refusal(project, _state.load(project)["stages"]):
            raise ValueError(why)
    if stage == "reconstruct" and str(options.get("sym") or "").strip():
        from ..jobspec import symmetry_value
        out["sym"] = symmetry_value("sym", options["sym"], "")
    return out


def _stored_options(project: Project, d: dict, stage: str, s: dict, job, options: dict) -> dict:
    """The stage's options this request changes, as they would be stored (each given key in its option's type, the pick
    stage's pickers as job ids, the gate's regions checked) - or the refusal, in words, before anything of the request
    is done. Nothing is written here. job: the stage's job chosen in the same request (the pick stage's pickers are
    judged beside it)."""
    out = {}
    for k, v in options.items():
        if k not in _state.OPTIONS[stage]:
            raise ValueError(f"{stage} has no option {k!r}")
        d0 = _state.OPTIONS[stage][k]
        if k == "lane" and isinstance(v, dict) and _movies._cluster_forms():   # Run on of a Live form, with its resources
            from ..lanes import job_lane
            out[k] = job_lane(project, v) or "local"
            continue
        if isinstance(d0, list) and isinstance(v, str):     # ("12, 15" typed on the page: job numbers)
            v = v.replace(",", " ").split()
        try:
            out[k] = list(v) if isinstance(d0, list) else dict(v) if isinstance(d0, dict) else \
                (str(v).lower() not in ("false", "0", "no", "off", "") if isinstance(d0, bool) else type(d0)(v))
        except (TypeError, ValueError):
            raise ValueError(f"{stage} {k}: {v!r} is not a value this option takes") from None
    new = dict(s["options"], **out)
    if stage == "reconstruct" and (new["step"] < 1 or new["every_s"] < 0):
        raise ValueError("Choose a positive particle step and a non-negative interval")
    if stage == "select" and new["rule"] not in ("resolution", "auto", "hand"):
        raise ValueError(f"select rule {new['rule']!r}: resolution, auto or hand")
    if stage == "pick":
        own = d["stages"]["pick"].get("job")
        if job not in (None, "", "panel"):
            try:
                own = project.job(job).id
            except (KeyError, ValueError, LookupError, TypeError):
                pass
        out["also"] = _check_also(project, d, new.get("also") or [], own=None if job == "" else own)
        from ..mergepicks import RULES
        if new["merge_rule"] not in RULES:
            raise ValueError(f"merge rule {new['merge_rule']!r}: {', '.join(RULES)}")
        if not 1 <= int(new["merge_min_sources"]) <= 1 + len(out["also"]):
            raise ValueError("found by at least: from 1 to the number of pickers")
    if stage == "gate":
        from ..filtersel import check_regions
        out["regions"] = check_regions(None, new.get("regions"))   # (refused: none set)
    return out


def _option_refusal(stage: str, k: str, v) -> str | None:
    """Why a card option's value is refused (OPTION_LIMITS; every number finite, counts and times not negative), or
    None."""
    import math
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if not math.isfinite(float(v)):
        return f"{stage} {k}: {v!r} is not a number"
    lim = OPTION_LIMITS.get((stage, k))
    if lim is None:
        return f"{stage} {k} {v:g}: not below 0" if v < 0 else None
    lo, hi, what = lim
    if not lo <= v <= hi:
        return f"{stage} {k} {v:g}: {lo:g} - {hi:g} {what}"
    return None


def _stage_problem(project: Project, d: dict, stage: str, j: Job) -> str | None:
    """Why j cannot be the stage's job, in plain words (set_stage refuses it; the card shows this), or None. A picking
    job on other micrographs than the motion stage's (a learned picker excepted: its network picks them), one waiting
    for a job that ended without finishing (it can never start), an Extract of another picking job than the pick
    stage's. Asked when the user chooses: a DeepPick made on an Extract stopped before it had extracted anything would
    otherwise be queued, fail and be queued again."""
    from ..scheduler import LIVE_NEEDS, input_status
    from ..cluster import lane_code_problem
    why = lane_code_problem(project, j) if j.status not in ("finished",) else None
    if why:
        return f"{j.name}: {why}"
    st = input_status(project)
    stage_job = lambda k: d["stages"][k].get("job")                                   # noqa: E731

    def name(i):
        try:
            return project.job(i).name
        except (KeyError, ValueError, LookupError):
            return f"job {int(i):03d}"
    if stage == "import" and (mc := stage_job("motion")):
        try:
            mj = project.job(int(mc))
        except (KeyError, ValueError, LookupError):
            mj = None
        mv = int(mj.params.get("movies") or 0) if mj is not None and mj.type == "MotionCtf" else 0
        if mv and mv != j.id and not _imported(mj) and (d["stages"]["motion"].get("state") == "running"
                                                         or mj.status in ("running", "queued", "waiting")):
            return (f"the motion stage's {mj.name} corrects the movies of {name(mv)}, not {j.name}'s: stop the line, "
                    "then choose the Import and a Motion & CTF job on its movies (+ new)")
    if stage == "motion" and j.type == "MotionCtf" and not _imported(j):
        im, mv = stage_job("import"), int(j.params.get("movies") or 0)
        if im and mv and mv != int(im):
            return (f"{j.name} corrects the movies of {name(mv)}; the import stage has {name(im)}: choose a Motion & "
                    "CTF job on its movies (+ new), or set the import stage first")
    if stage == "pick":
        mc, mic = stage_job("motion"), int(j.params.get("micrographs") or 0)
        if mc and mic and mic != int(mc) and j.type not in LEARNED:
            return (f"{j.name} picks the micrographs of {name(mic)}; the motion stage has {name(mc)}: choose a picking "
                    "job on its micrographs (+ new), or set the motion stage first")
        if j.type == "DeepPick" and int(j.params.get("positives") or 0) and j.status not in ("finished", "running"):
            from ..deeppick import positives_problem   # (finished without particles: it fails the same way each time)
            try:
                why = positives_problem(project, project.job(int(j.params["positives"])),
                                        project.job(int(j.params.get("micrographs") or 0)), st.get(int(j.params["positives"])))
            except (KeyError, ValueError, LookupError):
                why = None
            if why:
                return f"{j.name} cannot run: {why}"
        g = stage_job("micgate")
        if g and j.name in project.lineage(int(g)):
            return (f"the micrograph gate {name(g)} was made from {j.name} (its picks or particles): it cannot gate "
                    "the job it was made from - choose another gate or another picking job")
        needs = LIVE_NEEDS.get(j.type, ()) if j.type in LEARNED else ()
        for key in needs:
            i = int(j.params.get(key) or 0)
            if i and st.get(i) in ("failed", "cancelled", "deleted", None):
                what = "trains on the particles of" if key == "positives" else "picks with the network of"
                return (f"{j.name} {what} {name(i) if st.get(i) else f'job {i:03d}'}, which "
                        f"{st.get(i) or 'is gone'} before it made them: it can never start - make a new learned "
                        "picker on particles you trust (a Select of good 2D classes, a ManualPick that has picked, the "
                        "running Extract: its particles so far)")
    if stage == "micgate":
        mc, mic = stage_job("motion"), int(j.params.get("micrographs") or 0)
        if mc and mic and mic != int(mc):
            return (f"{j.name} judges the micrographs of {name(mic)}; the motion stage has {name(mc)}: choose a gate on "
                    "its micrographs (or the micrograph panel's)")
        if j.status in ("failed", "cancelled"):
            return f"{j.name} {j.status}: it passes no micrograph - choose another gate"
        ps = d["stages"].get("pick") or {}
        for pk in [ps.get("job"), *((ps.get("options") or {}).get("also") or [])]:   # (its extra pickers take it too)
            if pk and name(pk) in project.lineage(j):
                return (f"{j.name} was made from {name(pk)}, a picker of the pick stage (its picks or particles): it "
                        "cannot gate the job it was made from - choose a gate made without it")
    if stage == "extract":
        pk, p = stage_job("pick"), int(j.params.get("picks") or 0)
        mg = (d["stages"].get("pick") or {}).get("merge_job")
        if pk and p and p != int(pk) and p != int(mg or 0):     # (its picker's picks, or the merge of the pickers)
            return (f"{j.name} cuts the picks of {name(p)}; the pick stage has {name(pk)}: choose an Extract of its "
                    "picks (+ new), or set the pick stage first")
    return None


def _imported(j) -> bool:
    """A MotionCtf of imported micrographs (ImportMicrographs: its own Import job, never the stage's)."""
    return bool(j is not None and (j.params.get("imported") or j.params.get("from_micrographs")))


def _retire_2d(project: Project, d: dict, old_ex) -> str | None:
    """The extract stage's job replaced: the 2D stage's job made by hand on the old Extract (queued or waiting, not
    continuous) can never run - its input was stopped - and the queue would fail it ("input ... did not finish": one Live
    session's 006): it is cancelled, and continuous 2D starts on the new Extract with its settings. A running
    continuous job is left to the tick. A yielded one has no worker left to finish on the old input."""
    try:
        c2 = project.job(d["stages"]["class2d"]["job"]) if d["stages"]["class2d"].get("job") else None
        ox = project.job(old_ex)
    except (KeyError, ValueError, LookupError):
        return None
    if c2 is None or not _class2d._on_extract(project, c2, ox):
        return None
    if _jobs._is_live(c2) or c2.status not in ("queued", "waiting"):
        if c2.status == "cancelled" and c2.params.get("live_yield"):
            _replace._retire(project, c2.id)
        return None
    _replace._retire(project, c2.id, any_job=True)
    return f"2D classes: {c2.name} cancelled (it waited for {ox.name}, replaced); continuous 2D uses its settings"


def _learned_picker(project: Project, d: dict, j: Job) -> Job:
    """A Learned picking job (DeepPick; FilamentNet: learned filament picking) chosen for the pick stage picks the
    motion stage's micrographs as they come: the job itself when it was made on them (trained on them, or made with
    another job's network), else a new job of its type on them with its network (network = it: nothing trained again),
    its picking settings (a FilamentNet: its width, step, contrast and threshold as set on its page), the Curate /
    Starred job of the stage's former job and that job's lane. ("Train once, pick many": the network of a DeepPick
    trained on the good 2D classes, or of a FilamentNet trained on filaments drawn by hand, of an earlier session or of
    another MotionCtf job.)"""
    from ..jobs import registry
    from ..scheduler import queue_job
    mc = d["stages"]["motion"].get("job")
    if not mc or int(j.params.get("micrographs") or 0) == int(mc):
        return j
    mj = project.job(mc)
    old = d["stages"]["pick"].get("job")
    oj = None
    try:
        oj = project.job(old) if old else None
    except (KeyError, ValueError, LookupError):
        pass
    cur = int(oj.params.get("curate") or 0) if oj is not None and int(oj.params.get("micrographs") or 0) == mj.id else 0
    if j.type == "FilamentNet":
        th = j.params.get("threshold")
        from ..filamentnet import cuts_at_junk           # (a job made before region_filter: as it runs - off on
        rf = cuts_at_junk(project, j)                    # stain)
        over = dict(network=j.id, curate=cur, region_filter=bool(rf), **({} if th is None else {"threshold": float(th)}))
    else:
        over = dict(network=j.id, threshold=None, diameter_a=0.0, curate=cur)
    st = _jobs._settings(registry()[j.type], j, over)
    lane = (oj.params.get("lane") if oj is not None else None) or None
    return queue_job(project, j.type, dict(micrographs=mj.id), st, f"net{j.id:03d}_live", lane=lane,
                     params=dict(gpu_busy_ok=bool(j.params.get("gpu_busy_ok")), **_gpus._share_params(project, j, "movies", new=True)))


def _rewire_extract(t, ex: Job, pick: Job) -> Job | None:
    """The pick stage has another job than the one the extract stage's job cuts from (e.g. a learned picker put in its
    place): a new Extract job like it (same box and settings, its lane) on the new job's picks takes the stage, live,
    and the old one stops. Only while the extract stage runs (auto, or Run once); None when it waits for that."""
    s = t.st["extract"]
    old = int(ex.params.get("picks") or 0)
    back = _replaced_extract(t, pick)
    if not t.act("extract"):
        t.why("extract", f"{ex.name} cuts the picks of job {old:03d}, the pick stage has {pick.name}",
              pending=f"take {back.name} back" if back is not None else f"make a new Extract job on {pick.name}'s picks")
        return None
    if back is not None:                                 # the pick job chosen again: its Extract back (what it cut kept)
        new = back
        t.p.set_params(new, live_replaced=False)
    else:
        new = _extract_successor(t.p, ex, pick)
    _replace._retire(t.p, ex.id)
    t.use("extract", new)
    t.set("extract", assigned=time.time(), seen_end=[int(new.id), _jobs._end_stamp(new)], fails=None, gave_up=None)
    t.make_live("extract", new)
    t.note(f"Extract: {new.name} " + ("goes on with" if back is not None else "cuts") +
           f" {pick.name}'s picks (the pick stage's job changed; {ex.name} stopped)")
    gone = _retire_2d(t.p, t.d, ex.id)
    if gone:
        t.note(gone)
    return t.p.job(new.id)


def _replaced_extract(t, pick: Job) -> Job | None:
    """The newest Extract of these picks that this session replaced (live_replaced: stopped or never started, on this
    machine): a pick job chosen again gets its Extract back - resumed, what it cut kept - instead of a new job cutting
    the same picks again (one Live session's 004 / 008)."""
    rows = t.jobs[(t.jobs["type"] == "Extract") & t.jobs["status"].isin(("cancelled", "queued", "waiting"))]
    for r in rows.sort_values("id", ascending=False).itertuples():
        try:
            j = t.p.job(int(r.id))
        except (KeyError, ValueError, LookupError):
            continue
        if int(j.params.get("picks") or 0) == pick.id and j.params.get("live_replaced") and _jobs._local(j) \
                and not j.params.get("recenter"):
            return j
    return None


def _typed_boxes(project: Project, ex: Job) -> dict:
    """The boxes the user typed on an Extract job (its settings raw_box / box_px; 0 = automatic): a raw box a Live
    successor carried over from an automatic one (param live_auto_raw_box, _extract_successor; cleared when Change
    settings changes the raw box: scheduler.change_settings) is automatic - a later successor on picks of another size
    gives it the box of that size."""
    from ..pipeline import extract_settings
    s = extract_settings(project, ex)
    raw, box = int(s.raw_box or 0), int(s.box_px or 0)
    if raw and raw == int(ex.params.get("live_auto_raw_box") or 0):
        raw = 0
    if box and box == int(ex.params.get("live_auto_box_px") or 0):
        box = 0
    return dict(raw_box=raw, box_px=box)


def _extract_successor(project: Project, ex: Job, pick: Job, params: dict | None = None) -> Job:
    """A new Extract job like `ex` on `pick`'s picks (_rewire_extract, _extract_again): ex's settings with
    _extract_overrides on top. A raw box it keeps from an automatic one of ex is marked automatic (param
    live_auto_raw_box = that box), so it stays automatic for the next successor."""
    over = _extract_overrides(project, ex, pick)
    raw = int(over.get("raw_box", ex.params.get("raw_box")) or 0)
    if raw and not _typed_boxes(project, ex)["raw_box"]:
        params = dict(params or {}, live_auto_raw_box=raw)
    box = int(over.get("box_px") or 0)
    if box and not _typed_boxes(project, ex)["box_px"]:  # (the box the session binned it to: automatic too)
        params = dict(params or {}, live_auto_box_px=box)
    params = dict(_gpus._share_params(project, ex, "movies", new=True), **(params or {}))
    return _jobs._make(project, "Extract", ex, over, params=params, picks=pick.id)


def _extract_overrides(project: Project, ex: Job, pick: Job) -> dict:
    """The settings changed from the old Extract's for its successor on another pick job's picks (_rewire_extract):
    neither its selection nor its re-centring; and when the new picks are of another kind or size (particles vs
    filament segments, another diameter or width) the particle size follows the new picks (their diameter: a
    filament's width), and so does each box the user left automatic: a raw box or saved box typed on the old Extract
    job (_typed_boxes: its settings raw_box / box_px, 0 = automatic; a raw box carried over by a successor is
    automatic) stays as typed - only an automatic box follows the diameter.
    Picks of the same kind and size: the old job's fixed boxes (src_box, box) as raw_box / box_px, so the session keeps
    its first box (the automatic one follows the measured defocus, pipeline.measured_box_defocus, and 2D classes started
    on the old particles stay valid); _extract_successor marks a raw box kept so from an automatic one."""
    over = dict(select=0, recenter=0)
    try:
        old = project.job(int(ex.params.get("picks")))
    except (KeyError, ValueError, LookupError, TypeError):
        return over
    fw = lambda j: float(j.params.get("filament_width_a") or 0) > 0                          # noqa: E731
    d_old, d_new = (float(j.params.get("diameter_a") or 0) for j in (old, pick))
    if fw(old) == fw(pick) and abs(d_old - d_new) <= 0.01 * max(d_old, d_new):
        from ..pipeline import src_box_of
        try:
            src, box = (src_box_of(project, ex), int(ex.params["box"])) if ex.params.get("box") else (0, 0)
        except (KeyError, ValueError, LookupError, TypeError, ZeroDivisionError):
            src, box = 0, 0
        if src > 0 and box > 0:                          # (a saved box typed at or over the raw box kept as typed)
            over.update(raw_box=src, box_px=box if box != src else _typed_boxes(project, ex)["box_px"])
        return over
    from dataclasses import replace
    from ..pipeline import box_inputs, box_numbers, extract_settings
    s_old = extract_settings(project, ex)
    typed = _typed_boxes(project, ex)
    if not d_new > 0:                                    # the new picks have no size yet (a Pick waiting for one):
        over.update(particle_a=0.0, **typed)             # the box follows it once measured (pipeline.ensure_box)
        return over
    try:
        b = box_numbers(replace(s_old, particle_a=0.0, **typed), **box_inputs(project, pick))
    except (KeyError, ValueError, LookupError):          # (no box from them: the old settings stand)
        return over
    if not b:
        return over
    over.update(particle_a=0.0, **typed)                 # 0 = automatic: from the new picks' size
    return over
