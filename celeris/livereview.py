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
itself, once per session; anything flagged after that pauses.

Either gate: unattended, the last 2D round keeping no class (or too few) by the resolution rule takes the same one retry
(livesession._unattended_auto): not a flag but a dead end - attended, that asks the user for a choice; unattended,
nobody would answer and the session would stop without a map.

State: live.json "review" {unattended, hold: {kind selection / map / retry, job, key, reasons, text, at, from_sel},
released: [keys], auto_retried, flags: [{stage, kind, job, name, key, reasons, text}], warned: [keys]}."""
from __future__ import annotations

import time

BRANCH = ("abinitio", "refine")
DEFAULT = dict(unattended=False, hold=None, released=[], auto_retried=False, flags=[], warned=[])


def of(d: dict) -> dict:
    """live.json's review state with its defaults."""
    rv = d.get("review") if isinstance(d.get("review"), dict) else {}
    out = dict(DEFAULT, **{k: v for k, v in rv.items() if k in DEFAULT})
    out["released"] = list(out.get("released") or [])
    out["flags"] = list(out.get("flags") or [])
    out["warned"] = list(out.get("warned") or [])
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
    rnd = (summary.get("live") or {}).get("best_round")
    return f"{job.id}:{rnd}" if rnd else str(job.id)


def _reasons(project, job) -> list:
    """The review reasons of a stage's job now: a finished job's stored ones, a running continuous job's from the
    warnings its rounds wrote (review.reasons)."""
    from .review import reasons
    s = project.summary_of(job)
    if job.status == "finished":
        return list((s.get("review") or {}).get("reasons") or [])
    return reasons(job.type, s) if job.status == "running" else []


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
    from .livesession import _locked, _pause_live, _stage_job, event, load, save
    with _locked(project):
        d = load(project)
        for k in BRANCH:
            s = d["stages"][k]
            if s.pop("review_paused", None):
                if s["state"] == "paused":
                    s["state"] = "running"
                    s["resumed"] = time.time()
                    j = _stage_job(project, s)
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
            for f in ("why", "pending", "fails", "gave_up", "refused", "refused_why", "redo", "best"):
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
    sel = _selection(t)
    if sel is not None and not accepted(sel, project=t.p):
        rs = _reasons(t.p, sel)
        if rs:
            out.append(dict(stage="select", kind="selection", job=sel.id, name=sel.name, key=str(sel.id), reasons=rs))
    for k in BRANCH:
        j = t.job(k)
        if j is None or j.status not in ("finished", "running"):
            continue
        if j.status == "finished" and accepted(j, project=t.p):
            continue
        rs = _reasons(t.p, j)
        if rs:
            out.append(dict(stage=k, kind="map", job=j.id, name=j.name, key=_key(j, t.p.summary_of(j)), reasons=rs))
    for f in out:
        r0 = f["reasons"][0]["text"].rstrip(".")
        more = f" (and {len(f['reasons']) - 1} more)" if len(f["reasons"]) > 1 else ""
        f["text"] = f"{f['name']} may be wrong: {r0}{more}"
    return out


def _warn(t, rv: dict):
    """Gate off: the flags as they are now into live.json (written only when they changed), each new one once in the
    events; a hold left from the gate on released (the paused stages run again)."""
    if rv.get("hold"):
        _resume(t.p, t.st)
        t.note("Review: the project's review gate is off - ab initio and refine go on (flags are warnings)")
    flags = _flags(t)
    sig = lambda fs: [(f["key"], [r.get("code") for r in f["reasons"]]) for f in fs]
    new = [f for f in flags if f["key"] not in set(rv["warned"])]
    if sig(flags) == sig(rv["flags"]) and not new:
        return

    def change(r, d):
        r["flags"] = flags
        r["warned"] = (r["warned"] + [f["key"] for f in new])[-200:]
    _write(t.p, change)
    for f in new:
        t.note(f"Review: {f['text']} - a warning: the session goes on")


def step(t):
    """The review step of a tick (before ab initio and refine)."""
    from .livesession import _selection, load
    from .review import accept, accepted, project_gate
    rv = of(load(t.p))
    if not project_gate(t.p):                        # (the default) flags are warnings: nothing waits
        _warn(t, rv)
        return
    if rv["flags"]:                                  # (the gate turned on: the hold below speaks for them now)
        _write(t.p, lambda r, d: r.update(flags=[]))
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
    if sel is not None and str(sel.id) not in rel and not accepted(sel, project=t.p):
        rs = _reasons(t.p, sel)
        if rs:
            found = ("selection", sel, rs, str(sel.id))
    for k in ("abinitio", "refine"):
        if found is not None:
            break
        j = t.job(k)
        if j is None or j.status not in ("finished", "running"):
            continue
        rs = _reasons(t.p, j)
        if not rs:
            continue
        key = _key(j, t.p.summary_of(j))
        if key in rel:
            if j.status == "finished" and not accepted(j, project=t.p):   # continued in the session: recorded on it
                try:
                    accept(t.p, j, "continued in the Live session")
                except ValueError:
                    pass
            continue
        if j.status == "finished" and accepted(j, project=t.p):
            continue
        found = ("map", j, rs, key)
    if found is None:
        return
    kind, j, rs, key = found
    text = _text(kind, j, rs)
    if rv["unattended"] and not rv["auto_retried"] and _can_auto(t):
        from_sel = _selection_id(t)

        def change(r, d):
            r["auto_retried"] = True
            r["released"].append(key)               # (the flagged result is left: not asked about again)
            r["hold"] = dict(kind="retry", origin=kind, job=j.id, name=j.name, key=key, reasons=rs, at=time.time(),
                             from_sel=from_sel, text=f"{j.name} needs review: the class selection is made again with "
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
    _pause(t, dict(kind=kind, job=j.id, name=j.name, key=key, reasons=rs, at=time.time(), text=text))
    t.note(f"Review: {text}")


def answer(project, action: str, max_res_a: float | None = None, min_share: float | None = None,
           on: bool | None = None, note: str = "", _by: str = "") -> dict:
    """The user's answer on the Live page: retry_auto, threshold (max_res_a / min_share), continue, or unattended
    (on). Returns the review state."""
    from .livesession import event, load
    from .review import accept
    if action == "unattended":
        def ch(r, d):
            r["unattended"] = bool(on)
            if on:
                r["auto_retried"] = False
            event(d, f"Review: unattended {'on' if on else 'off'}")
        return _write(project, ch)
    rv = of(load(project))
    h = rv.get("hold")
    if not h:
        raise ValueError("nothing in the session waits for review")
    if action == "continue":
        try:
            j = project.job(int(h["job"]))
        except (KeyError, ValueError, LookupError, TypeError):
            j = None
        if j is not None and j.status == "finished":
            try:
                accept(project, j, note or "continued in the Live session")
            except ValueError:                       # (not flagged any more)
                pass
        elif j is not None:                          # a running round: recorded now, accepted on the job when it ends
            from . import audit
            audit.record(project, "review.accepted", j, codes=sorted(r.get("code") for r in h.get("reasons") or ()),
                         reasons=[r.get("text") for r in h.get("reasons") or ()],
                         note=note or f"continued in the Live session{' (' + _by + ')' if _by else ''}")

        def ch(r, d):
            if h.get("key"):
                r["released"].append(h["key"])
            event(d, f"Review: going on with {h.get('name') or 'the result'} as it is")
        _write(project, ch)
        _resume(project)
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
            if h.get("key"):
                r["released"].append(h["key"])     # (the flagged result is left: not asked about again)
            _redo_selection(project, d, origin, opts)
            r["hold"] = dict(h, kind="retry", origin=origin, from_sel=from_sel,
                             text=f"waiting for the class selection made again {how}")
            for k in BRANCH:
                if d["stages"][k].get("review_paused"):
                    d["stages"][k]["why"] = d["stages"][k]["stall"] = r["hold"]["text"]
            event(d, f"Review: the class selection is made again {how}")
        return _write(project, ch)
    raise ValueError(f"review answer {action!r}: retry_auto, threshold, continue or unattended")
