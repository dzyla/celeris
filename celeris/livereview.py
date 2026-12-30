# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live session's review step (livesession.py, review.py): a class selection or a map that a "may be wrong" check
flagged.

Gate off (the default: review.project_gate): a warning, nothing waits. Each tick the step lists the flagged results the
3D branch uses now - the selection ab initio and refine take, the ab initio stage's InitialModel, the refine stage's job
(a continuous Refine3D's newest best round too, from the warnings its rounds write) - in live.json review.flags; the
Live page shows them above the stages and on the stage's card ("may be wrong: ..."), each new one once in the events.
The session goes on as it would without the check: no pause, no automatic retry, no job replaced. A hold left from a
time the gate was on is released.

Gate on (project.json review_gate true): such a result pauses the session's 3D branch (the ab initio and refine
stages) - never the movie stages or 2D - with the reasons, until the user answers on the Live page:

  retry_auto     make the class selection again with the automatic rule (autoselect.py) instead of the resolution
                 rule; a flagged map's 3D jobs are made again from the new selection (ab initio, refine)
  threshold      the same with the resolution rule's new limits (max_res_a, min_share)
  continue       use the flagged result anyway (review.accept on a finished job; recorded in the audit trail)

Pressing ▶ on a stage the review paused is a continue. Unattended (live.json review.unattended, a switch on the Live
page), gate on: the first flagged result with the select rule "resolution" is retried with the automatic rule by
itself, once per session (not a map flagged only for references made without padding: a new selection refines at the
same box); anything flagged after that pauses. Live nodes' rounds of reviewed job types are listed in the flags with
either gate; with the gate on such a node is paused (_node_gate: no new round; ▶ on it goes on with the round as it is,
Mark as checked on the round lets it run again). Everything on the template route (TemplateMatch -> Reconstruct ->
refine: no class selection to retry - the review step runs before its refine stage) is a warning with either gate.
With the gate on no node takes a result the gate holds back (review.held_back, the queue's rule: livebranch._source),
nor anything from a stage or node paused for review.

Either gate: unattended, the last 2D round keeping no class (or too few) by the resolution rule takes the same one retry
(livesession._unattended_auto): not a flag but a dead end - attended, that asks the user for a choice; unattended,
nobody would answer and the session would stop without a map.

State: live.json "review" {unattended, hold: {kind selection / map / retry, job, key, reasons, text, at, from_sel},
released: [keys] (not asked about again: continued or retried), continued: {key: review.continue_record} (the
results the session went on with - only these are taken by what follows, review.held_back), auto_retried, flags: [{stage, kind,
job, name, key, reasons, text}], warned: [keys]}; a node paused for review: its record's review_paused, review_keys
(the flagged rounds' keys) and paused_why."""
from __future__ import annotations

import time

BRANCH = ("abinitio", "refine")
DEFAULT = dict(unattended=False, hold=None, released=[], auto_retried=False, flags=[], warned=[], continued={})


def of(d: dict) -> dict:
    """live.json's review state with its defaults."""
    rv = d.get("review") if isinstance(d.get("review"), dict) else {}
    out = dict(DEFAULT, **{k: v for k, v in rv.items() if k in DEFAULT})
    out["released"] = list(out.get("released") or [])
    out["flags"] = list(out.get("flags") or [])
    out["warned"] = list(out.get("warned") or [])
    out["continued"] = dict(out["continued"]) if isinstance(out.get("continued"), dict) else {}
    return out


def _write(project, change):
    """change(review state, live.json) under the live.json lock; returns the new review state."""
    from .livesession import _locked, load, save
    with _locked(project):
        d = load(project)
        rv = of(d)
        change(rv, d)
        d["review"] = rv
        save(project, d)
    return rv


def _key(job, summary: dict) -> str:
    """A flagged result: the job, and for a continuous refinement its best round (a later round is a new result)."""
    from .review import result_key
    return result_key(job, summary)


def own_round_held(project, job) -> list:
    """The reasons a continuous refinement's best round holds back its own next round (the job's worker asks before
    each round it starts from that round, jobs_refine3d._live_refine3d): with the project's review gate on, on the
    classical route, the rule of review.held_back with the session's continues - [] when it may go on (the round
    continued in the session, no reason come since; the gate off). On the template route the stages' flags are
    warnings: [] there."""
    from .review import held_back, project_gate
    if not project_gate(project):
        return []
    from .livesession import load
    try:
        d = load(project)
    except Exception:                            # noqa: BLE001 - (live.json unreadable: held - asked again next poll)
        d = {}
    if d.get("route") == "template":
        return []
    return held_back(project, project.job(job.id), continued=of(d)["continued"])


def _in_use(project, job) -> bool:
    """A job whose result the session uses now: finished, running, or a continuous refinement that holds a best round
    while queued again or stopped (it gave its GPU back, livesession/gpus.py; its best round is still the map)."""
    if job.status in ("finished", "running"):
        return True
    return job.status in ("queued", "waiting", "cancelled") and bool(
        (project.summary_of(job).get("live") or {}).get("best_round"))


def _reasons(project, job) -> list:
    """The review reasons of a stage's job now: a finished job's stored ones, a running continuous job's (or one that
    holds a best round while queued or stopped) from the warnings its rounds wrote (review.reasons)."""
    from .review import reasons
    s = project.summary_of(job)
    if job.status == "finished":
        return list((s.get("review") or {}).get("reasons") or [])
    return reasons(job.type, s) if _in_use(project, job) else []


def _branch_stages(t, state: str):
    """The branch's stages now in `state` (live.json as it is)."""
    from .livesession import load
    st = load(t.p)["stages"]
    return [k for k in BRANCH if st[k].get("state") == state]


def _pause(t, rv_hold: dict):
    """The 3D branch paused for review: each running stage of it paused (its live job takes nothing new), the reason
    on its card."""
    from .livesession import _locked, _pause_live, _stage_job, load, save
    with _locked(t.p):
        d = load(t.p)
        for k in BRANCH:
            s = d["stages"][k]
            if s["state"] == "running":
                s["state"], s["review_paused"] = "paused", True
                j = _stage_job(t.p, s)
                if j is not None:
                    _pause_live(t.p, j, True)
            if s.get("review_paused"):
                s["why"] = s["stall"] = rv_hold["text"]
            t.st[k].update({f: s.get(f) for f in ("state", "review_paused", "why", "stall")})
        rv = of(d)
        rv["hold"] = rv_hold
        d["review"] = rv
        save(t.p, d)


def _resume(project, st_local=None):
    """The stages the review paused running again (their live jobs going on)."""
    from .livesession import _locked, _pause_live, _stage_job, event, load, mark_seen, save
    with _locked(project):
        d = load(project)
        if d.get("kind", "spa") != "spa":        # (switched to subtomogram averaging meanwhile: nothing starts - the
            for k in BRANCH:                     # review's pause becomes a plain pause, its question closed)
                if isinstance(d["stages"].get(k), dict):
                    d["stages"][k].pop("review_paused", None)
            rv = of(d)
            rv["hold"] = None
            d["review"] = rv
            save(project, d)
            return
        for k in BRANCH:
            s = d["stages"][k]
            if s.pop("review_paused", None):
                if s["state"] == "paused":
                    s["state"] = "running"
                    s["resumed"] = time.time()
                    j = _stage_job(project, s)
                    mark_seen(s, j)
                    if j is not None:
                        _pause_live(project, j, False)
                s.pop("stall", None)
                s.pop("why", None)
                event(d, f"{'Ab initio' if k == 'abinitio' else 'Refine'} running")
            if st_local is not None:
                st_local[k].update(state=s["state"])
                for f in ("review_paused", "stall", "why"):
                    st_local[k].pop(f, None)
        rv = of(d)
        rv["hold"] = None
        d["review"] = rv
        save(project, d)


def _text(kind: str, job, reasons: list) -> str:
    what = "the class selection" if kind == "selection" else "the map"
    r0 = reasons[0]["text"].rstrip(".") if reasons else "a check flagged it"
    more = f" (and {len(reasons) - 1} more)" if len(reasons) > 1 else ""
    return (f"{job.name} needs review: {r0}{more}. Ab initio and refine are paused: retry the class selection with the "
            f"automatic rule, change the selection threshold, or continue with {what} anyway")


def _can_auto(t) -> bool:
    """The unattended retry applies: the select stage runs the resolution rule (not by hand, not negative stain)."""
    from .pipeline import is_stain
    s = t.st["select"]
    c2 = t.job("class2d")
    return s["state"] == "running" and s["options"].get("rule") == "resolution" and not (
        c2 is not None and is_stain(t.p, c2))


def _redo_selection(project, d: dict, kind: str, options: dict):
    """In live.json d: the select stage's rule / limits changed and its round looked at again (redo); a flagged map's
    3D jobs left for new ones made from the new selection (the refine stage's job stopped)."""
    from .livesession import _retire, _stage_job, event
    s = d["stages"]["select"]
    s["options"].update(options)
    s["redo"] = True
    s.pop("checked", None)
    if kind == "map":
        rf = _stage_job(project, d["stages"]["refine"])
        if rf is not None and rf.status in ("running", "queued"):
            _retire(project, rf.id)                  # (the user, or unattended mode, chose to replace it)
            event(d, f"Review: {rf.name} stopped; a new refinement starts from the new selection ({rf.name}'s results "
                     "are kept as they are)")
        for k in BRANCH:
            st = d["stages"][k]
            if st.get("job") is not None:
                st["prev"] = None
                st["job"] = None
            for f in ("why", "pending", "fails", "gave_up", "refused", "refused_why", "redo", "best", "old_best"):
                st.pop(f, None)


def _selection_id(t) -> int | None:
    from .livesession import _selection
    sel = _selection(t)
    return sel.id if sel is not None else None


def _flags(t) -> list:
    """The flagged results the 3D branch uses now (not marked as checked): the selection, the ab initio stage's job, the
    refine stage's job (a running continuous one: its newest best round's warnings)."""
    from .livesession import _selection
    from .review import accepted
    out = []
    sel = _selection(t) if not _template(t) else None
    if sel is not None and not accepted(sel, project=t.p):
        rs = _reasons(t.p, sel)
        if rs:
            out.append(dict(stage="select", kind="selection", job=sel.id, name=sel.name, key=str(sel.id), reasons=rs))
    for k in (("refine",) if _template(t) else BRANCH):     # (the template route has no selection or ab initio)
        for j in _stage_jobs(t, k):
            if j.status == "finished" and accepted(j, project=t.p):
                continue
            rs = _reasons(t.p, j)
            if rs:
                out.append(dict(stage=k, kind="map", job=j.id, name=j.name, key=_key(j, t.p.summary_of(j)), reasons=rs))
    return _texts(out + _node_flags(t))


def _stage_jobs(t, k: str, best: bool = True) -> list:
    """The jobs of a 3D-branch stage whose results the session uses now (_in_use): its job, and for refine (best) also
    its best refinement so far when that is another job (it stays the card's map while a later batch job runs:
    livesession/refine.py _keep_best). The best first, the stage's job last (the card shows the last flag). The gate's
    pause looks at the stage's job alone (best False): a flagged best paused when it was the stage's job, and the
    recorded best can be one tick behind a better refinement (_keep_best runs once the review step is done)."""
    js = [t.job(k)]
    if k == "refine" and best:                   # (and the earlier map's refinement kept after a restart from a new
        ob = t.st[k].get("old_best") or {}                                               # ab initio map: old_best)
        for jid in (t.st[k].get("best"), ob.get("job") if ob.get("kept", True) else None):
            try:
                b_ = t.p.job(int(jid)) if jid else None
            except (KeyError, ValueError, LookupError, TypeError):
                b_ = None
            if b_ is not None and all(j is None or b_.id != j.id for j in js):
                js = [b_] + js
    return [j for j in js if j is not None and _in_use(t.p, j)]


def _texts(out: list) -> list:
    for f in out:
        r0 = f["reasons"][0]["text"].rstrip(".")
        more = f" (and {len(f['reasons']) - 1} more)" if len(f["reasons"]) > 1 else ""
        f["text"] = f"{f['name']} may be wrong: {r0}{more}"
    return out


def _node_flags(t) -> list:
    """The flagged rounds of the session's Live nodes (livebranch: a LocalRefine from each refine round, ...) of
    reviewed job types (review.REVIEW_TYPES), not marked as checked: each node's newest round in use (finished or
    running; a newer round still queued leaves the last finished one the node's result). Warnings with either gate:
    the gate pauses only the 3D branch's stages. A node record that cannot be read is left out."""
    from .livebranch import _title, is_branch
    from .review import REVIEW_TYPES, accepted
    out = []
    bs = (getattr(t, "d", None) or {}).get("branches")
    for bid, b in (bs.items() if isinstance(bs, dict) else ()):
        if not is_branch(bid) or not isinstance(b, dict):
            continue
        try:
            use = []                         # a running round, and the newest finished one (still the node's result
            for i in reversed(list(b.get("jobs") or ())):        # for what it feeds while the next one runs)
                try:
                    c = t.p.job(int(i))
                except (KeyError, ValueError, LookupError, TypeError):
                    continue
                if c.status == "running" and not use:
                    use.append(c)
                elif c.status == "finished":
                    use.append(c)
                    break
            try:
                title = _title(b)
            except (KeyError, TypeError, ValueError):
                title = bid
            for j in use:
                if j.type not in REVIEW_TYPES or (j.status == "finished" and accepted(j, project=t.p)):
                    continue
                rs = _reasons(t.p, j)
                if rs:
                    out.append(dict(stage=f"node:{bid}", kind="map", job=j.id, name=j.name, node=title,
                                    key=_key(j, t.p.summary_of(j)), reasons=rs))
        except (KeyError, ValueError, LookupError, TypeError, AttributeError):
            continue
    return out


def _retry_helps(reasons: list) -> bool:
    """Whether making the class selection again can answer these reasons: not when every one is about the GPU memory
    the box needed (pad1_references: the same box falls back again)."""
    return any(r.get("code") not in NO_RETRY for r in reasons or ())


NO_RETRY = ("pad1_references",)


def _template(t) -> bool:
    """The template route (TemplateMatch -> Reconstruct -> refine): no class selection to retry, so its flags are
    warnings with either gate."""
    return (getattr(t, "d", None) or {}).get("route") == "template"


def _warn(t, rv: dict, nodes_only: bool = False, gate: bool = False):
    """The flags as they are now into live.json (written only when they changed), each new one once in the events.
    Gate off (or the template route): every flag, and a hold left from the gate on released (the paused stages run
    again); gate on (nodes_only): the Live nodes' flags alone - the stages' are the pauses. gate: the project's gate
    (on: a node's flag is its pause, _node_gate, not a warning)."""
    if rv.get("hold") and not nodes_only:
        _resume(t.p, t.st)
        t.note("Review: the project's review gate is off - ab initio and refine go on (flags are warnings)")
    flags = _texts(_node_flags(t)) if nodes_only else _flags(t)
    sig = lambda fs: [(f["key"], [r.get("code") for r in f["reasons"]]) for f in fs]
    new = [f for f in flags if f["key"] not in set(rv["warned"])]
    if sig(flags) == sig(rv["flags"]) and not new:
        return

    def change(r, d):
        r["flags"] = flags
        r["warned"] = (r["warned"] + [f["key"] for f in new])[-200:]
    _write(t.p, change)
    bs = (getattr(t, "d", None) or {}).get("branches")
    bs = bs if isinstance(bs, dict) else {}
    for f in new:
        if gate and str(f.get("stage") or "").startswith("node:"):
            b = bs.get(str(f["stage"])[5:])
            if isinstance(b, dict) and (b.get("state") == "running" or b.get("review_paused")):
                continue                             # (_node_gate says it: the node is paused)
            t.note(f"Review: {f['text']}")           # (a node not running: it pauses when it is started)
            continue
        t.note(f"Review: {f['text']} - a warning: the session goes on")


def _node_gate(t, gate: bool):
    """Gate on: a running Live node whose round in use is flagged (_node_flags) and not continued in the session
    (live.json review.continued, with no reason come since) is paused as the 3D branch's stages are - it makes no new round (one under way goes on)
    and its line says why; Mark as checked on the round's page lets it run again by itself, ▶ on the node goes on with
    the round as it is (livebranch.set_state: a continue). A round continued while it ran is marked as checked once it
    has finished. Gate off: every node the review paused runs again. What a node takes from another node or a stage is
    held back by the same rule (livebranch._source, review.held_back)."""
    from .livebranch import _change, _title, is_branch
    from .review import accept, accepted, continue_record, went_on_with
    bs = (getattr(t, "d", None) or {}).get("branches")
    if not isinstance(bs, dict):
        return
    from .livesession import load
    went_on = of(load(t.p))["continued"] if gate else {}
    pending: dict = {}
    for f in (_node_flags(t) if gate else ()):
        bid = str(f["stage"]).split(":", 1)[1]
        try:
            j = t.p.job(int(f["job"]))
        except (KeyError, ValueError, LookupError, TypeError):
            j = None
        if j is not None and went_on_with(j, f["reasons"], went_on.get(f["key"]), f["key"]):
            try:                                 # (continued: no new reason or run since - a new one asks again)
                if j.status == "finished" and not accepted(j, project=t.p):
                    accept(t.p, j, "continued in the Live session")
            except (KeyError, ValueError, LookupError, TypeError):
                pass
            continue
        f = dict(f, rec=continue_record(j, f["reasons"], f["key"]) if j is not None else {})
        pending.setdefault(bid, []).append(f)
    for bid, b in list(bs.items()):
        if not is_branch(bid) or not isinstance(b, dict):
            continue
        fs = pending.get(bid) or []
        keys = [f["key"] for f in fs]
        recs = {f["key"]: f["rec"] for f in fs}   # (what the pause asks about: ▶ goes on with these reasons only)
        why = None
        if fs:
            f = fs[0]
            r0 = f["reasons"][0]["text"].rstrip(".") if f.get("reasons") else "a check flagged it"
            why = (f"{f['name']} may be wrong ({r0}): the node is paused - mark it as checked on its page, or press ▶ "
                   "to go on with it as it is")
        if fs and (b.get("state") == "running" or (b.get("review_paused") and (
                b.get("review_keys") != keys or b.get("paused_why") != why or b.get("review_recs") != recs))):
            since = b.get("since")

            def pause(d, bs_, why=why, keys=keys, since=since, recs=recs):
                x = bs_.get(bid)                     # (as the tick read it: a ❚❚, ■ or ▶ pressed since is the user's)
                if not isinstance(x, dict) or x.get("since") != since or x.get("state") not in ("running", "paused") \
                        or (x.get("state") == "paused" and not x.get("review_paused")):
                    return False
                x.update(state="paused", review_paused=True, review_keys=keys, review_recs=recs, paused_why=why,
                         why=why)
                for k in ("eta_at", "stall"):
                    x.pop(k, None)
                return True
            if _change(t.p, pause):
                new = b.get("state") == "running"
                b.update(state="paused", review_paused=True, review_keys=keys, review_recs=recs, paused_why=why,
                         why=why)
                for k in ("eta_at", "stall"):
                    b.pop(k, None)
                if new:
                    try:
                        title = _title(b)
                    except (KeyError, TypeError, ValueError):
                        title = bid
                    t.note(f"Review: {title}: {why}")
        elif not fs and b.get("review_paused"):
            def resume(d, bs_):
                x = bs_.get(bid)
                if not isinstance(x, dict) or not x.get("review_paused") or d.get("kind", "spa") != "spa":
                    return False                 # (a session switched to STA meanwhile: no node starts)
                x.pop("review_paused", None)
                x.pop("review_keys", None)
                x.pop("review_recs", None)
                if x.get("state") == "paused":
                    x["state"] = "running"
                    for k in ("paused_why", "why"):
                        x.pop(k, None)
                return True
            if _change(t.p, resume) is True:
                for k in ("review_paused", "review_keys", "review_recs", "paused_why", "why"):
                    b.pop(k, None)
                if b.get("state") == "paused":
                    b["state"] = "running"
                try:
                    title = _title(b)
                except (KeyError, TypeError, ValueError):
                    title = bid
                t.note(f"Review: {title} goes on" + ("" if gate else " (the project's review gate is off)"))


def step(t):
    """The review step of a tick (before ab initio and refine)."""
    from .livesession import _selection, load
    from .review import accept, accepted, project_gate, went_on_with
    rv = of(load(t.p))
    gate = project_gate(t.p)
    if not gate or _template(t):                     # (the default) the stages' flags are warnings: nothing waits
        _warn(t, rv, gate=gate)
        _node_gate(t, gate)                          # (gate on, template route: its nodes still pause)
        return
    _warn(t, rv, nodes_only=True, gate=True)         # (the gate on: the hold below speaks for the stages' flags)
    _node_gate(t, True)
    rv = of(load(t.p))
    h = rv.get("hold")
    if h:
        if h.get("kind") == "retry":                 # waiting for the selection made again
            if _selection_id(t) not in (None, h.get("from_sel")):
                _resume(t.p, t.st)
                t.note("Review: a new class selection was made - ab initio and refine go on")
                rv = of(load(t.p))
                h = None
            else:
                return
        else:
            try:
                j = t.p.job(int(h["job"]))
            except (KeyError, ValueError, LookupError, TypeError):
                j = None
            if j is None or j.status == "deleted" or (j.status == "finished" and accepted(j, project=t.p)):
                _write(t.p, lambda r, d: r["released"].append(h.get("key")))
                _resume(t.p, t.st)
                t.note(f"Review: {h.get('name') or 'the result'} was accepted - ab initio and refine go on")
                return
            if _branch_stages(t, "running"):         # ▶ pressed on a paused stage: go on with it (a continue)
                answer(t.p, "continue", _by="▶")
                t.note(f"Review: going on with {j.name} as it is (▶)")
                return
            return
    if not _branch_stages(t, "running"):
        return
    rel = set(rv["released"])
    found = None
    sel = _selection(t)
    if sel is not None and not accepted(sel, project=t.p):
        rs, key = _reasons(t.p, sel), str(sel.id)
        if rs and (key not in rel or (key in rv["continued"] and not went_on_with(sel, rs, rv["continued"][key],
                                                                                   key))):
            found = ("selection", sel, rs, key)  # (released: retried, or continued with no reason come since)
    for k, j in [(k, j) for k in ("abinitio", "refine") for j in _stage_jobs(t, k, best=False)]:
        if found is not None:
            break
        rs = _reasons(t.p, j)
        if not rs:
            continue
        key = _key(j, t.p.summary_of(j))
        if key in rel:
            if went_on_with(j, rs, rv["continued"].get(key), key):
                if j.status == "finished" and not accepted(j, project=t.p):   # continued in the session: recorded
                    try:                                                     # on it
                        accept(t.p, j, "continued in the Live session")
                    except ValueError:
                        pass
                continue
            if key not in rv["continued"]:       # (retried: not asked about again - and never marked as checked)
                continue
            # (continued, but a reason or a run has come since: asked again)
        if j.status == "finished" and accepted(j, project=t.p):
            continue
        found = ("map", j, rs, key)
    if found is None:
        return
    kind, j, rs, key = found
    text = _text(kind, j, rs)
    if rv["unattended"] and not rv["auto_retried"] and _can_auto(t) and _retry_helps(rs):
        from_sel = _selection_id(t)

        def change(r, d):
            r["auto_retried"] = True
            r["released"].append(key)               # (the flagged result is left: not asked about again)
            r["continued"].pop(key, None)           # (nor taken: a retry ends an earlier continue)
            r["hold"] = dict(kind="retry", origin=kind, job=j.id, name=j.name, key=key, reasons=rs, at=time.time(),
                             from_sel=from_sel, run=(j.params or {}).get("run_started"), text=f"{j.name} needs review: the class selection is made again with "
                                                     "the automatic rule (unattended); ab initio and refine wait for it")
            _redo_selection(t.p, d, kind, dict(rule="auto"))
        _write(t.p, change)
        now = load(t.p)
        for k in ("select",) + BRANCH:               # (this tick's view of the stages: as written)
            t.st[k].clear()
            t.st[k].update(now["stages"][k])
        _pause(t, of(now)["hold"])
        t.note(f"Review: {j.name} needs review ({rs[0]['text'].rstrip('.')}) - unattended: the class selection is "
               "made again with the automatic rule, once")
        return
    _pause(t, dict(kind=kind, job=j.id, name=j.name, key=key, reasons=rs, at=time.time(), text=text,
                   run=(j.params or {}).get("run_started")))
    t.note(f"Review: {text}")


def answer(project, action: str, max_res_a: float | None = None, min_share: float | None = None,
           on: bool | None = None, note: str = "", _by: str = "", asked: float | None = None) -> dict:
    """The user's answer on the Live page: retry_auto, threshold (max_res_a / min_share), continue, or unattended
    (on). asked: the question the page showed (its hold's `at`) - another one asked since is not answered by it.
    Returns the review state."""
    from .livesession import event, load
    from .review import accept, current_reasons, reason_codes, went_on_with
    from . import audit
    if action == "unattended":
        def ch(r, d):
            r["unattended"] = bool(on)
            if on:
                r["auto_retried"] = False
            event(d, f"Review: unattended {'on' if on else 'off'}")
        out = _write(project, ch)
        audit.record(project, "live.session_changed", None, review="unattended", on=bool(on))
        return out
    rv = of(load(project))
    h = rv.get("hold")
    if not h:
        raise ValueError("nothing in the session waits for review")
    stale = ValueError("the review question changed meanwhile: the page now shows it as it is")
    if asked is not None and h.get("at") != asked:
        raise stale

    def same(r):
        """The question answered is the one asked now (read again under the lock: a route switch or a tick may
        have closed or changed it meanwhile)."""
        if r.get("hold") != h:
            raise stale
    if action == "continue":
        try:
            j = project.job(int(h["job"]))
        except (KeyError, ValueError, LookupError, TypeError):
            j = None
        key = h.get("key") or ""
        # (what is continued: the reasons asked about, of the run asked about - a reason or a run come since asks
        # again, and the job is marked as checked only when nothing else has come)
        rec = dict(codes=reason_codes(h.get("reasons")), run=None if ":" in key else h.get("run"))

        def ch(r, d):
            same(r)
            if key:
                r["released"].append(key)
                if j is not None:                # (what follows may take it: with these reasons, this run)
                    r["continued"][key] = rec
            r["hold"] = None                     # (answered: another answer to it is refused - same())
            event(d, f"Review: going on with {h.get('name') or 'the result'} as it is")
        _write(project, ch)
        from .review import result_key
        if j is not None and j.status == "finished":
            j = project.job(j.id)                # (the result asked about, as it is now: the same round, the same
            if result_key(j, project.summary_of(j)) == key and \
                    went_on_with(j, current_reasons(project, j), rec, key):            # run, no reason come since)
                try:
                    accept(project, j, note or "continued in the Live session")
                except ValueError:                   # (not flagged any more)
                    pass
        elif j is not None:                          # a running round: recorded now, accepted on the job when it ends
            from . import audit
            audit.record(project, "review.accepted", j, codes=sorted(r.get("code") for r in h.get("reasons") or ()),
                         reasons=[r.get("text") for r in h.get("reasons") or ()],
                         note=note or f"continued in the Live session{' (' + _by + ')' if _by else ''}")
        _resume(project)
        audit.record(project, "live.session_changed", None, review="continue", held=h.get("job"), by=_by or "answer")
        return of(load(project))
    if action in ("retry_auto", "threshold"):
        opts = dict(rule="auto") if action == "retry_auto" else dict(rule="resolution")
        if action == "threshold":
            if max_res_a is not None:
                opts["max_res_a"] = float(max_res_a)
            if min_share is not None:
                opts["min_share"] = float(min_share)
        from_sel = None
        try:
            from .livesession import _stage_job
            d0 = load(project)
            sj = _stage_job(project, d0["stages"]["select"])
            from_sel = sj.id if sj is not None and sj.status == "finished" else d0["stages"]["select"].get("prev")
        except (KeyError, ValueError, LookupError):
            pass

        origin = h.get("origin") or h.get("kind") or "map"
        how = ("with the automatic rule" if action == "retry_auto" else "with the resolution rule at " + ", ".join(
            x for x in (f"{opts['max_res_a']:g} Å" if "max_res_a" in opts else "",
                        f"at least {100 * opts['min_share']:g} % of the particles" if "min_share" in opts else "")
            if x) if len(opts) > 1 else "with the resolution rule")

        def ch(r, d):
            same(r)
            if h.get("key"):
                r["released"].append(h["key"])     # (the flagged result is left: not asked about again)
                r["continued"].pop(h["key"], None)  # (nor taken: a retry ends an earlier continue)
            _redo_selection(project, d, origin, opts)
            r["hold"] = dict(h, kind="retry", origin=origin, from_sel=from_sel,
                             text=f"waiting for the class selection made again {how}")
            for k in BRANCH:
                if d["stages"][k].get("review_paused"):
                    d["stages"][k]["why"] = d["stages"][k]["stall"] = r["hold"]["text"]
            event(d, f"Review: the class selection is made again {how}")
        out = _write(project, ch)
        audit.record(project, "live.session_changed", None, review=action, held=h.get("job"), options=opts)
        return out
    raise ValueError(f"review answer {action!r}: retry_auto, threshold, continue or unattended")
