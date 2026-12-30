# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Class selection: the rule, unattended choices, the user's choice carried over, the selection the 3D stages take.
Part of the Live session (livesession/__init__.py)."""
from __future__ import annotations

import json
import os
import time

from ..project import Job, Project
from . import class2d as _class2d
from . import counts as _counts
from . import jobs as _jobs
from . import state as _state
from . import ticker as _ticker

__all__ = ("_ab_min_classes", "_ab_selection", "_ask_classes", "_below_need", "_cancel_waiting", "carry_choice",
           "CARRY_MIN_SHARED", "carry_on", "RELAX_STEPS", "_choice_before", "_choice_cache", "_choice_changed", "CHOICE_DROP",
           "_collection_over", "_movie_count", "_collection_paused", "_final_selection", "_kept", "MIN_FINAL", "_moved_text", "_no_more_rounds", "_own_choice", "_quiet",
           "_sel_eta", "_select_by_hand", "_selection", "_t_select", "_unattended_auto", "_unattended_used",
           "_user_select", "vote_classes",)
# (the names this part owns: livesession/__init__.py forwards them)


def _t_select(t: _ticker._Tick):
    """The rule on every finished round (once per round: a round no class of which passes is not looked at again);
    rule hand (and negative stain): a Select job waiting for the user's choice (_select_by_hand)."""
    c2, sel = t.job("class2d"), t.job("select")
    s = t.st["select"]
    if s["state"] != "running":
        return
    from ..pipeline import is_stain
    hand = s["options"]["rule"] == "hand" or (c2 is not None and is_stain(t.p, c2))
    if not hand and sel is not None and sel.status == "waiting" and sel.params.get("live_hand") and (
            not sel.params.get("live_ask") or sel.params.get("live_ask_rule") not in (None, s["options"]["rule"])):
        _cancel_waiting(t, sel, f"the rule is {s['options']['rule']} now")
        if sel.params.get("live_ask"):
            t.set("select", checked=None, asked=None)
        sel = t.job("select")
    rnd = _class2d._round_of(t.p, c2)                          # a continuous 2D job: each of its rounds, as it runs
    if c2 is None or (c2.status != "finished" and not (rnd and c2.status == "running")):
        if sel is None:
            t.why("select", "waiting for a finished 2D round")
        elif hand and sel.status == "waiting":
            t.why("select", f"waiting for your choice of classes in {sel.name}")
        return
    if hand:
        return _select_by_hand(t, c2, sel, rnd)
    key = f"{c2.id}:{rnd}" if rnd else c2.id
    ask = None                                   # a waiting Select asking for your choice of an earlier round of c2
    last = _no_more_rounds(t, c2)              # no 2D round will come after this one: too few classes asks you
    if sel is not None and sel.status == "waiting" and sel.params.get("live_ask"):
        if int(sel.params.get("source") or 0) == c2.id:     # the rule could not choose: your choice is waited for
            mine = _user_select(t, c2, sel)
            if mine is not None:                 # (made on the 2D page instead: that is the choice)
                _cancel_waiting(t, sel, f"you chose {c2.name}'s classes in {mine.name}")
                t.use("select", mine)
                t.note(f"Select classes: your choice {mine.name} "
                       f"({int(t.p.summary_of(mine).get('particles') or 0):,} particles)")
                t.why("select", None)
                return
            r0 = int(sel.params.get("source_round") or 0)
            newer = bool(rnd and r0 and rnd > r0)    # (a newer round: the collection resumed after an inferred end)
            again = s.get("checked") != key or (last and s.get("asked") != key)
            if not ((newer and again) or (sel.params.get("live_ask_rule") and s.get("checked") != key)):
                t.why("select", f"{sel.params['live_ask']} - choose the classes to keep in {sel.name}"
                      + (f" (round {rnd} is done since: no class of it passes either)" if newer else ""), stall=True)
                return
            ask = sel                            # a newer round, or the rule's options changed since it asked (checked
        else:                                    # cleared; not ab initio's ask): the rule looks again, your waiting
            # choice withdrawn if it passes (E11)
            _cancel_waiting(t, sel, f"the 2D stage has {c2.name} now")
            t.set("select", asked=None)
            sel = t.job("select")
    if sel is not None and sel.status == "finished" and sel.params.get("source") == c2.id \
            and sel.params.get("source_round") == rnd and not s.get("redo"):   # (redo: the review asked for it again)
        if s.get("stall"):                       # (chosen: no longer waiting for you)
            t.why("select", None)
        return
    if s.get("checked") == key and not (last and s.get("asked") != key):
        return
    if not t.act("select"):
        t.why("select", None, pending=f"select the classes of {c2.name}")
        return
    from ..jobs import select_classes
    from ..project import class_table
    o = s["options"]
    sc = t.p.summary_of(c2)
    kr = _kept(t.p, c2, rnd)                       # a continuous Class2D: round rnd's kept file - its rows, images and
    snap = None                                    # labels; the job's files may be the next round's already
    if kr:
        from ..jobs_class2d import live_round
        snap = live_round(c2, kr)
        if snap is None:                           # (removed since: the next tick looks again)
            t.why("select", f"{c2.name} round {rnd} is no longer kept - the next round is looked at")
            return
    rows = (snap or {}).get("table") or sc.get("table") or class_table(sc)   # Class2D: "table"; 3D: class_table
    tot = sum(int(r.get("particles") or 0) for r in rows) or 1
    res = lambda r: float(r.get("res_a") or r.get("resolution_a") or 99)
    stain = False
    dropped: list = []                           # classes the detector position check took out
    upto = ""                                    # (the resolution rule relaxed as far as it goes, none passing)
    decision: dict = {}                          # the numbers the rule decided on (the Select's selection_margins)
    if o["rule"] == "auto":
        from ..autoselect import auto_classes
        try:
            a_ = auto_classes(t.p, c2, kept=snap if snap is not None and snap["images"] is not None else None)
            keep = a_["classes"]
            decision = a_.get("decision") or {}
            for w in a_.get("warnings") or ():
                t.note(f"Select classes: {w}")
        except ValueError:
            keep = []
        rule = "auto (resolution + contrast)"
    else:
        need0 = _ab_min_classes(t)
        lim0 = float(o["max_res_a"])
        levels = [lim0] + ([x for x in RELAX_STEPS if x > lim0] if o.get("relax", True) else [])
        passing = lambda lim: [int(r["cls"]) for r in rows if res(r) <= lim
                               and int(r.get("particles") or 0) / tot >= o["min_share"]]
        det = None
        keep, used, most = [], lim0, (0, lim0)
        for lim in levels:                       # the limit, relaxed to 15 then 20 A while fewer classes pass than ab
            got = passing(lim)                   # initio needs (relax: the rule the panel bench applied as a
            if got and det is None:              # decision, records/benchmarks/panel-rerun-second.md: 3 of its 6
                # a class at one detector position is a defect line / spot the picker picked along   # correct maps
                # (EMPIAR-10345: rows of dots at 9-10 A): the automatic rule leaves it out           # needed it)
                from ..autoselect import detector_classes
                try:
                    det = detector_classes(t.p, c2, kept=snap)
                except (OSError, ValueError, KeyError) as e:
                    t.note(f"Select classes: detector position check skipped ({e!r})")
                    det = {}
            got = [k for k in got if k not in (det or {})]
            most = (len(got), lim)
            if lim == lim0 or len(got) >= need0:
                keep, used = got, lim
            if len(got) >= need0:
                break
        det = det or {}
        dropped = sorted(set(passing(used)) & set(det))
        for k in dropped:
            t.note(f"Select classes: class {k} of {c2.name} left out - {det[k]['message']}")
        relaxed = used > lim0
        from ..autoselect import resolution_rule_margins     # (the numbers the rule decided on, at the limit used)
        decision = resolution_rule_margins(rows, float(used), float(o["min_share"]))
        rule = (f"{used:g} A or better (relaxed from {lim0:g} A)" if relaxed else f"{lim0:g} A or better") + \
            f", at least {o['min_share'] * 100:g} %" + (" (negative stain)" if stain else "")
        upto = (f", relaxed up to {levels[-1]:g} A" + (f": {most[0]} there" if most[0] else "")
                if not relaxed and len(levels) > 1 else "")
        rule += ", classes at one detector position out" if det else ""
        if relaxed:
            t.note(f"Select classes: fewer than {need0} classes of {c2.name}" + (f" round {rnd}" if rnd else "")
                   + f" pass at {lim0:g} A - the limit is relaxed to {used:g} A for this round")
    need = _ab_min_classes(t)
    if s.get("redo"):                            # (looked at again once: livereview)
        t.set("select", redo=None)
    if not keep or (last and len(keep) < need):
        best = min((res(r) for r in rows if int(r.get("particles") or 0) / tot >= o["min_share"]
                    and int(r["cls"]) not in dropped), default=None)     # (not a detector artefact's resolution)
        t.set("select", checked=key)
        msg = (f"no class of {c2.name}" + (f" round {rnd}" if rnd else "") + f" passes ({rule}{upto}" if not keep
               else f"the rule kept {len(keep)} of {len(rows)} classes of {c2.name}" + (f" round {rnd}" if rnd else "")
               + f", fewer than the {need} ab initio needs ({rule}{upto}") + (f"; best {best:.1f} Å" if best else "") + ")"
        if dropped:
            msg += (f"; {len(dropped)} class{'es' if len(dropped) > 1 else ''} that passed "
                    f"({', '.join(map(str, dropped))}) left out as detector artefacts: their particles lie on one "
                    "detector row, column or spot")
        nyq = 2 * float(sc.get("apix") or 0)         # the classes' own Nyquist: a limit finer than it never passes
        if o["rule"] != "auto" and nyq > o["max_res_a"]:
            msg += (f" - the classes' pixel is {nyq / 2:.2f} Å (Nyquist {nyq:.1f} Å), so no class can reach "
                    f"{o['max_res_a']:g} Å: set the limit coarser than {nyq:.1f} Å, or the rule to auto")
        if last and o["rule"] == "resolution" and _unattended_auto(t):
            # unattended (the Live page's switch: nobody will choose): the resolution rule's dead end gets the
            # session's one retry with the automatic rule, as a flagged selection does with the review gate on (livereview). Asked
            # instead, the session waited for a choice no one gave: a public 200-movie apoferritin collection
            # (prospective panel) ended without a map at best class 10.5 A; with the automatic rule 2.57 A
            t.note(f"Select classes: {msg} - unattended: the classes are chosen again with the automatic rule, once")
            t.why("select", None)
            return
        if last and o["rule"] == "auto" and _unattended_used(t):
            msg += (" - unattended: the one automatic retry was already used (the automatic rule chose too few "
                    "classes too); a choice of classes is needed")
        if last:                                 # nothing more will come: the choice is yours (the rule is not
            new = _ask_classes(t, c2, rnd, msg, rule=o["rule"])   # loosened into an automatic one: class choices
            t.set("select", asked=key)           # stay the user's) - asked before the earlier ask is withdrawn: a
            if ask is not None and not _cancel_waiting(t, ask, f"{new.name} asks for round {rnd} instead") \
                    and t.p.job(ask.id).status in ("running", "finished"):    # (a failed make leaves the earlier one)
                _cancel_waiting(t, new, f"you chose {c2.name}'s classes in {ask.name}")
                t.use("select", t.p.job(ask.id))     # (chosen meanwhile: that choice is the selection)
            return
        t.note(f"Select classes: {msg}")
        if ask is not None:                      # (your choice of the earlier round is still waited for)
            t.why("select", f"{msg} - choose the classes to keep in {ask.name}, or the next 2D round is looked at",
                  stall=True)
            return
        t.why("select", msg + " - the next 2D round is looked at")
        return
    if ask is not None:                          # the rule passes on a newer round: your waiting choice is withdrawn
        if not _cancel_waiting(t, ask, f"round {rnd} of {c2.name} passes the rule") and \
                t.p.job(ask.id).status in ("running", "finished"):
            return                               # (chosen meanwhile: the next tick takes that choice)
        t.set("select", asked=None)
    from ..autoselect import large_selection_message, small_selection_warning     # few particles kept: the picks /
    kept = sum(int(r.get("particles") or 0) for r in rows if int(r["cls"]) in set(keep))     # picker are likely wrong;
    rname = "automatic rule" if o["rule"] == "auto" else "resolution rule"                   # nearly all: no junk
    small = small_selection_warning(t.p, c2, kept, tot, rule=rname)                          # group stood apart - in
    large = large_selection_message(kept, tot, rule=rname)                                   # the Select's summary
    new = select_classes(t.p, c2, keep, label=f"live_of{c2.id:03d}" + (f"r{rnd}" if rnd else ""),
                         note=f"live rule: {rule}" + (f" (round {rnd})" if rnd else ""),
                         warnings=[w for w in (small, large) if w], decision=decision,
                         round=kr)                   # (round rnd's labels: the table may be the next round's)
    if rnd:
        t.p.update_params(new, source_round=rnd)
    if o["rule"] == "resolution":                # (the limit the classes passed at: the stage's, or relaxed)
        t.p.update_params(new, live_rule_res_a=used, **({"relaxed_from_a": lim0} if used > lim0 else {}))
        t.set("select", relaxed=used if used > lim0 else None)
    t.use("select", new)
    t.set("select", checked=None)
    t.why("select", None)
    t.note(f"Select classes: {len(keep)} of {len(rows)} classes of {c2.name}" + (f" round {rnd}" if rnd else "")
           + f" ({t.p.summary_of(new)['particles']:,} particles)")
    for w in (small, large):
        if w:
            t.note(f"Select classes: {w}")


def _unattended_auto(t: _ticker._Tick) -> bool:
    """The review switch is unattended and the session's one automatic retry is unused (livereview): it is used now -
    the select stage's rule becomes auto (recorded in live.json review.auto_retried and the stage options) and the
    same round is looked at again on the next tick. False: attended, or the retry was used already."""
    from .. import livereview
    used = [False]

    def change(r, d):
        s = d["stages"]["select"]                    # (as written now: a user's choice made during the tick wins)
        if (r["unattended"] and not r["auto_retried"] and s.get("state") == "running"
                and (s.get("options") or {}).get("rule") == "resolution"):
            r["auto_retried"] = True
            s["options"]["rule"] = "auto"
            s.pop("checked", None)
            _state.event(d, "Select classes: no class passes the resolution rule at the last 2D round - unattended: the "
                     "automatic rule chooses them, once")
            used[0] = True
    livereview._write(t.p, change)
    if used[0]:
        now = _state.load(t.p)["stages"]["select"]
        t.st["select"].clear()
        t.st["select"].update(now)
        t.put["select"].pop("checked", None)       # (this round is looked at again, with the new rule)
    return used[0]


def _unattended_used(t: _ticker._Tick) -> bool:
    """The review switch is unattended and its one automatic retry has been used (livereview)."""
    from .. import livereview
    rv = livereview.of(_state.load(t.p))
    return bool(rv["unattended"] and rv["auto_retried"])


def _cancel_waiting(t: _ticker._Tick, sel: Job, why: str) -> bool:
    """The session's Select job waiting for the user's choice, no longer wanted (another rule, another 2D job, a choice
    made elsewhere): cancelled - the stage's selection is its last finished one again (_selection). False: chosen
    meanwhile (it stays)."""
    from ..scheduler import cancel
    try:
        cancel(t.p, sel)
    except ValueError:                           # (chosen meanwhile: it stays)
        return False
    t.note(f"Select classes: {sel.name} cancelled ({why})")
    return True


def _ab_min_classes(t: _ticker._Tick) -> int:
    """The classes a selection must hold for the ab initio stage's InitialModel: abinitio.MIN_START_CLASSES from 2D
    classes (start auto / classes; also while the review has paused the stage: it resumes with them); 1 when its
    settings start from the particles, or when the ab initio stage does not run."""
    a = t.st["abinitio"]
    st = a["options"].get("settings") or {}
    if a["state"] not in ("running", "paused") or str(st.get("start") or "auto").lower() == "particles":
        return 1
    from ..abinitio import MIN_START_CLASSES
    return MIN_START_CLASSES


def _no_more_rounds(t: _ticker._Tick, c2: Job | None) -> bool:
    """No 2D round will come after c2's newest: the collection is over, the 2D stage's job (on the extract stage's job)
    has finished and every particle extracted was in its last round."""
    if c2 is None or c2.status != "finished" or not _collection_over(t):
        return False
    ex = t.job("extract")
    if ex is None or not _class2d._on_extract(t.p, c2, ex):
        return ex is None
    if ex.status in ("queued", "running"):       # (the last movies still being cut: more particles come)
        return False
    sc = t.p.summary_of(c2)
    done = int((sc.get("live") or {}).get("extracted") or c2.params.get("live_extracted") or sc.get("particles") or 0)
    return _counts._so_far(t.p, ex)[1] <= done


def _ask_classes(t: _ticker._Tick, c2: Job, rnd: int | None, reason: str, rule: str | None = None) -> Job:
    """A Select of c2's classes waiting for your choice (mode wait), made because the session cannot choose: the select
    rule kept too few classes for ab initio in the last 2D round there will be, or ab initio refused the selection
    (jobs.TooFewClasses). The reason (param live_ask) is the select card's stall until you choose; ab initio and refine
    then take your choice; the stage does not wait for a next round that cannot come."""
    lab = f"live_of{c2.id:03d}" + (f"r{rnd}" if rnd else "")
    new = t.p.new_job("Select", dict(source=c2.id, waiting=True, mode="wait", live_hand=True, live_ask=reason,
                                     **({"live_ask_rule": rule} if rule else {}), note=(
        f"choose the classes to keep (Live session, {c2.name}" + (f" round {rnd}" if rnd else "") + f"): {reason}"),
        **({"source_round": rnd} if rnd else {})), [c2], lab)
    t.p.set_status(new, "waiting", dict(waiting=f"choose the classes of {c2.name} to keep: {reason}"))
    t.use("select", new)
    t.why("select", f"{reason} - choose the classes to keep in {new.name}", stall=True)
    t.note(f"Select classes: {reason} - {new.name} waits for your choice of {c2.name}'s classes")
    return new


def _select_by_hand(t: _ticker._Tick, c2: Job, sel: Job | None, rnd: int | None):
    """Rule hand (and negative stain - stain.py: neither rule separates stain classes): each finished 2D round gets a
    Select job waiting for the user's choice (status waiting; chosen on the 2D page, or on its own page), one at a time:
    while it waits no other is made, and the card says when a newer round is there (the gallery shows the newest
    round; a choice is refused when a round ends while it is made: scheduler.complete_select). Once chosen, the next
    waiting one comes from the next round. A Select of these classes the user made on the 2D page is taken as the
    choice (a waiting one of the session then cancelled). Ab initio and refine take the newest finished selection."""
    from ..pipeline import is_stain
    stain = is_stain(t.p, c2)
    tag = "negative stain: " if stain else ""
    if sel is not None and sel.status == "waiting" and sel.params.get("live_hand") and sel.params.get("source") != c2.id:
        _cancel_waiting(t, sel, f"the 2D stage has {c2.name} now")
        sel = t.job("select")
    mine = _user_select(t, c2, sel)
    if mine is not None:                         # chosen on the 2D page itself: that is the choice
        if sel is not None and sel.status == "waiting" and sel.params.get("live_hand"):
            _cancel_waiting(t, sel, f"you chose {c2.name}'s classes in {mine.name}")
        t.use("select", mine)
        t.note(f"Select classes: your choice {mine.name} ({int(t.p.summary_of(mine).get('particles') or 0):,} particles)")
        sel = mine
    if sel is not None and sel.status == "waiting":
        r0 = sel.params.get("source_round")
        t.why("select", f"{tag}waiting for your choice of {c2.name}'s classes in {sel.name}"
              + (f" (made at round {r0}; round {rnd} is done since - the gallery shows the newest)" if rnd and r0
                 and int(r0) != rnd else "") + (f": {sel.params['live_ask']}" if sel.params.get("live_ask") else ""),
              stall=bool(sel.params.get("live_ask")) or _no_more_rounds(t, c2))   # (nothing else will come)
        return
    if sel is not None and sel.status == "finished" and sel.params.get("source") == c2.id and \
            (not rnd or int(sel.params.get("source_round") or 0) >= rnd):
        carried = sel.params.get("carried_from")
        carry = t.st["select"]["options"].get("carry", True)
        own = _own_choice(t.p, sel) if carried else sel
        r_own = own.params.get("chosen_round") or own.params.get("source_round")    # (a moved choice: where you chose)
        t.why("select", f"{sel.name}: " + (f"your choice of round {r_own or '?'} ({own.name[:3]}) carried" if carried
                                            else _moved_text(sel) or "your choice")
              + (f" to round {sel.params.get('source_round')}" if rnd and carried else
                 f" from round {sel.params.get('source_round')}" if rnd and not _moved_text(sel) else "")
              + ((" - the next round gets it too (Carry my choice on); change it on the gallery" if carry else
                  " - a new choice is asked for when the next round is done")
                 if _jobs._is_live(c2) and c2.status == "running" else ""))
        return
    if not t.act("select"):
        t.why("select", None, pending=f"ask for your choice of {c2.name}'s classes")
        return
    lab = f"live_of{c2.id:03d}" + (f"r{rnd}" if rnd else "")
    base = _choice_before(t, c2, sel) if rnd and t.st["select"]["options"].get("carry", True) else None
    if base is not None:                         # your last choice, carried to this round's classes
        kr = _kept(t.p, c2, rnd)                 # (its kept labels: the table may hold the next round's already)
        keep, how = carry_choice(t.p, base, c2, round=kr)
        if keep:
            from ..jobs import select_classes
            own = _own_choice(t.p, base)
            r0 = own.params.get("chosen_round") or own.params.get("source_round")
            new = select_classes(t.p, c2, keep, label=lab, round=kr, note=(
                f"your choice of {t.p.job(own.params['source']).name} round {r0 or '?'} ({own.name}) carried to "
                f"round {rnd}: {how}"))
            t.p.update_params(new, source_round=rnd, live_hand=True, carried_from=base.id,
                              carried_round=int(r0 or 0), carried_how=how)
            t.use("select", new)
            t.set("select", checked=None)
            n = int(t.p.summary_of(new).get("particles") or 0)
            K = len(t.p.summary_of(c2).get("table") or []) or len(keep)
            t.why("select", f"{tag}round {rnd}: your choice of round {r0 or '?'} ({own.name[:3]}) carried forward ({len(keep)} of {K} "
                            f"classes, {n:,} particles) - change it on this page (Select classes: the gallery)")
            t.note(f"Select classes: {tag}{c2.name} round {rnd} - your choice of round {r0 or '?'} ({own.name}) carried forward: "
                   f"{len(keep)} of {K} classes, {n:,} particles ({how})")
            return
        t.note(f"Select classes: your choice of round {base.params.get('source_round') or '?'} keeps no class of round "
               f"{rnd} ({how}) - choose again")
    new = t.p.new_job("Select", dict(source=c2.id, waiting=True, mode="wait", live_hand=True, note=(
        f"choose the classes to keep (Live session, {c2.name}" + (f" round {rnd}" if rnd else "") + ")"),
        **({"source_round": rnd} if rnd else {})), [c2], lab)
    t.p.set_status(new, "waiting", dict(waiting=f"choose the classes of {c2.name} to keep"))
    t.use("select", new)
    t.set("select", checked=None)
    t.why("select", f"{tag}choose the classes of {c2.name}" + (f" (round {rnd})" if rnd else "") + f" in {new.name}")
    t.note(f"Select classes: {tag}{new.name} waits for your choice of {c2.name}'s classes" + (f" (round {rnd})" if rnd
                                                                                              else ""))


RELAX_STEPS = (15.0, 20.0)  # the resolution rule's limit when fewer classes pass than ab initio needs (option relax)

CARRY_MIN_SHARED = 10      # a class of the new round with fewer particles of the previous choice's round than this
                           # follows the class it started from (same number: init_from) instead of the vote


def _kept(project: Project, c2: Job, rnd: int | None) -> int | None:
    """rnd when c2 is a continuous Class2D whose round rnd is kept (jobs.live_round), else None (its table is read)."""
    if not rnd:
        return None
    from ..jobs_class2d import live_round_table
    return int(rnd) if live_round_table(c2, int(rnd)) is not None else None


def carry_on(project: Project, c2: Job) -> bool | None:
    """The Live session's carry option (select stage: Carry my choice) when c2 is its 2D stage's job; None for a
    Class2D of no session."""
    try:
        d = _state.load(project)
        if int(d["stages"]["class2d"].get("job") or 0) != c2.id:
            return None
        return bool(d["stages"]["select"]["options"].get("carry", True))
    except Exception:                            # noqa: BLE001 - no session
        return None


def _moved_text(sel: Job) -> str:
    """How a choice made on an older round's gallery was moved to the newest round (scheduler.complete_select), or ""."""
    pr = sel.params
    if not pr.get("moved_to_round"):
        return ""
    return (f"your choice of round {pr.get('chosen_round')} (classes {pr.get('chosen_classes')}) moved to round "
            f"{pr['moved_to_round']} by its particles: classes {pr.get('moved_classes') or pr.get('classes')} - check "
            "them on the gallery")


def _own_choice(project: Project, sel: Job) -> Job:
    """The Select you made yourself that a carried one goes back to (carried_from, followed back): "your choice of
    round 1 (011)", not of the round before, which was itself carried."""
    seen = set()
    while sel.params.get("carried_from") and sel.id not in seen:
        seen.add(sel.id)
        try:
            sel = project.job(int(sel.params["carried_from"]))
        except (KeyError, ValueError, LookupError):
            break
    return sel


def _choice_before(t: _ticker._Tick, c2: Job, sel: Job | None) -> Job | None:
    """The user's last choice of classes to carry to c2's newest round: the select stage's finished Select of c2 (yours
    or one carried from yours) of an earlier round, or of the 2D job whose classes started c2 (a re-extraction:
    live_start_classes). None for a rule's selection (resolution / auto) or with no choice yet."""
    if sel is None or sel.status != "finished" or sel.params.get("rejected_of"):
        return None
    src = int(sel.params.get("source") or 0)
    if src != c2.id and src != int(c2.params.get("live_start_classes") or 0):
        return None
    lab = str(sel.label or "")
    if lab.startswith("live_of") and not sel.params.get("live_hand"):
        return None                              # (a rule's: resolution / auto)
    if src == c2.id and int(sel.params.get("source_round") or 0) >= int(_class2d._round_of(t.p, c2) or 0):
        return None
    return sel if sel.params.get("classes") else None


def carry_choice(project: Project, base: Job, c2: Job, round: int | None = None) -> tuple[list[int], str]:
    """The classes of c2's newest round that carry a choice (base: a Select of an earlier round, or of another 2D job
    on the same picks) forward, and how. Each class is judged by its particles that were in base's round: kept when
    more of them were in base's kept classes than in its left-out ones (base's "particles" / "rejected" tables; uids
    are the same across extractions of the same picks). A class with fewer than CARRY_MIN_SHARED such particles (new
    particles only) follows the class of the same number in base's round when base is of c2 itself (each round starts
    from the last one's classes, class k from class k), else it is left out. Never a rule: the user's own choice,
    moved to the new round's numbers.

    The voters are the particles of YOUR choice (base followed back through carried_from: _own_choice), not of the
    carried selection of the round before: a carry keeps a whole class where most of its voters were kept, minority
    included, and voting with that selection next round counted the minority as kept - the kept set only grew, round
    by round (EMPIAR-10097 in Live: 17 of 50 classes chosen became all 50 and 100 % of the particles by round 4)."""
    import numpy as np
    voters = _own_choice(project, base)
    f = os.path.join(voters.data_path, "moved_voters.npz")
    if voters.params.get("moved_to_round") and os.path.exists(f):
        with np.load(f) as z:                    # a choice made on an older round and moved (scheduler.complete_select):
            kept, rej = np.asarray(z["kept"]), np.asarray(z["rejected"])    # the particles you judged, not the move's
    else:
        kept = np.asarray(project.selected_uids(voters))
        try:
            rej = np.asarray(project.selected_uids(voters, rejected=True))
        except Exception:                        # noqa: BLE001 - a Select without the rejected table
            rej = np.zeros(0, kept.dtype)
    before = {int(k) for k in (base.params.get("classes") or [])}
    same_job = int(base.params.get("source") or 0) == c2.id
    return vote_classes(project, c2, kept, rej, before if same_job else set(), round=round)


def vote_classes(project: Project, c2: Job, kept, rej, lineage_classes=frozenset(),
                 round: int | None = None) -> tuple[list[int], str]:
    """The classes (1-based) of c2's newest round kept by a choice given as particles: kept uids, left-out uids. A
    class is kept when more of its particles were kept than left out; one with fewer than CARRY_MIN_SHARED of them
    (new particles only) is kept when its number is in lineage_classes (it started from that class). round: a
    continuous Class2D's kept round to vote on (jobs.live_round: the labels select_classes then takes), not its table."""
    import numpy as np
    snap = None
    if round is not None:
        from ..jobs_class2d import live_round
        snap = live_round(c2, int(round))
        if snap is None:
            raise ValueError(f"{c2.name} round {int(round)} is no longer kept")
        uid, cls = snap["uid"], snap["cls"]
        K = (len(snap["images"]) if snap["images"] is not None else len(snap["table"])) or \
            (int(cls.max()) + 1 if len(cls) else 0)
    else:
        t = project.table(c2, "particles").read(["uid", "cls"])
        uid, cls = np.asarray(t["uid"]), np.asarray(t["cls"], np.int64)
        K = len(project.summary_of(c2).get("table") or []) or (int(cls.max()) + 1 if len(cls) else 0)
    ink, inr = np.isin(uid, kept), np.isin(uid, rej)
    keep, voted, lineage = [], 0, 0
    for k in range(K):
        m = cls == k
        a, b = int((ink & m).sum()), int((inr & m).sum())
        if a + b >= CARRY_MIN_SHARED:
            voted += 1
            if a > b:
                keep.append(k + 1)
        elif (k + 1) in lineage_classes:
            lineage += 1
            keep.append(k + 1)
    how = (f"{voted} classes by their particles in the earlier choice (kept where most were kept)"
           + (f", {lineage} by the class they started from" if lineage else ""))
    return keep, how


def _user_select(t: _ticker._Tick, c2: Job, sel: Job | None) -> Job | None:
    """A finished Select of c2's classes the user made on the 2D page (not the left-out output of one, not a session
    rule's) newer than the stage's selection, or None."""
    rows = t.jobs[(t.jobs["type"] == "Select") & (t.jobs["status"] == "finished")]
    for r in rows.sort_values("id", ascending=False).itertuples():
        if sel is not None and int(r.id) <= sel.id:
            break
        try:
            pr = json.loads(r.params or "{}")
        except (TypeError, ValueError):
            continue
        if int(pr.get("source") or 0) == c2.id and not pr.get("rejected_of") and not pr.get("mapscore") and \
                not str(r.label or "").startswith("live_of") and pr.get("classes"):
            return t.p.job(int(r.id))
    return None


def _selection(t: _ticker._Tick) -> Job | None:
    """The selection ab initio and refine take: the select stage's job when it has finished, else the one before it
    (a Select waiting for the user's choice never holds them back - they go on with the last choice)."""
    sel = t.job("select")
    if sel is not None and sel.status == "finished":
        return sel
    try:
        prev = t.p.job(t.st["select"]["prev"]) if t.st["select"].get("prev") else None
    except (KeyError, ValueError, LookupError):
        prev = None
    return prev if prev is not None and prev.status == "finished" else None


CHOICE_DROP = 0.10         # a class choice of yours that leaves out this share of the last refinement round's particles
                           # starts a round of its own, whatever the selection's size (_choice_changed)
_choice_cache: dict = {}


def _choice_changed(project: Project, sel: Job | None, last_id) -> bool:
    """sel is a class choice the user made since the refinement's last round (theirs - not a rule's, not carried from
    the choice that round had) that leaves out at least CHOICE_DROP of that round's particles: junk classes taken out.
    Waiting for a selection of grow x the last round's particles instead, a smaller, cleaner
    choice would never reach the refinement (not even after the collection: the last round needs more particles than the one before),
    and the final map kept the classes the user had left out."""
    if sel is None or sel.type == "Reconstruct" or not last_id or sel.id == int(last_id) or sel.status != "finished":
        return False
    own = _own_choice(project, sel)
    if own.params.get("rejected_of") or (str(own.label or "").startswith("live_of") and not own.params.get("live_hand")):
        return False                             # (a rule's selection: resolution / auto)
    try:
        last = project.job(int(last_id))
    except (KeyError, ValueError, LookupError):
        return False
    if _own_choice(project, last).id == own.id:
        return False                             # (the same choice, carried to a later round)
    key = (project.root, sel.id, int(last_id))
    if key not in _choice_cache:
        import numpy as np
        try:
            a = np.asarray(project.selected_uids(last))
            b = np.asarray(project.selected_uids(sel))
        except Exception:                        # noqa: BLE001 - a selection without its table: no change seen
            return False
        _choice_cache[key] = bool(len(a)) and bool(len(b)) and float(1.0 - np.isin(a, b).mean()) >= CHOICE_DROP
    return _choice_cache[key]


def _ab_selection(ab: Job):
    """The Select job an InitialModel job was made on (its class2d input given a Select job is stored as the
    Class2D job + select)."""
    return ab.params.get("select") or ab.params.get("class2d")


def _quiet(t: _ticker._Tick) -> float | None:
    """Seconds since the import stage's newest movie; None when it has none yet, or a movie is being written now."""
    imp = t.job("import")
    if imp is None:
        return None
    with t.p._db() as c:
        last = c.execute("SELECT MAX(added) FROM movies WHERE import_job=?", (imp.id,)).fetchone()[0]
    if last is None or _counts._folder.get(t.p.root, {}).get("growing"):   # (a folder gone counts as a quiet one -
        return None                     # movies moved away after the collection; its card says the folder is gone)
    return max(0.0, time.time() - float(last))


def _collection_over(t: _ticker._Tick) -> bool:
    """The microscope has stopped: Collection finished was pressed (collection_finished) and no new movie has come for
    FINISH_SETTLE_S since the last one (the last files still being copied are taken first) - or, nobody pressed it,
    no new movie for the import stage's end_after_s (the fallback). A shorter quiet period (pause_after_s) is a pause,
    never the end (_collection_paused): a dewar fill or a grid change made the selection of that moment final."""
    imp = t.job("import")
    if imp is None:
        return False
    s = t.st["import"]
    q = _quiet(t)
    if s.get("finished"):
        if q is None:                            # (no movie at all: nothing to wait for; one being written: it comes)
            return not _counts._folder.get(t.p.root, {}).get("growing") and not _movie_count(t, imp)
        return q >= min(_state.FINISH_SETTLE_S, float(s["options"]["end_after_s"]))
    return q is not None and q >= float(s["options"]["end_after_s"])


def _movie_count(t: _ticker._Tick, imp: Job) -> int:
    with t.p._db() as c:
        return int(c.execute("SELECT COUNT(*) FROM movies WHERE import_job=?", (imp.id,)).fetchone()[0] or 0)


def _collection_paused(t: _ticker._Tick) -> float | None:
    """Seconds without a new movie when that is at least the import stage's pause_after_s and the collection is not
    over (the session counts as paused: streams idle, nothing made final); else None."""
    if t.st["import"].get("finished"):
        return None
    q = _quiet(t)
    if q is None or q < float(t.st["import"]["options"]["pause_after_s"]) or \
            q >= float(t.st["import"]["options"]["end_after_s"]):
        return None
    return q


MIN_FINAL = 2000


def _final_selection(t: _ticker._Tick, sel: Job | None) -> bool:
    """sel is the selection of the last 2D round there will be: the collection is over, the 2D stage's job has
    finished (a continuous one: after its last round) and sel was made from it (from that last round)."""
    if sel is not None and sel.type == "Reconstruct":
        ex = t.job("extract")
        return bool(ex and ex.status == "finished" and _collection_over(t) and
                    t.st["reconstruct"]["job"] == sel.id and sel.params.get("live_extracted", 0) >= _counts._so_far(t.p, ex)[1])
    c2 = t.job("class2d")
    if sel is None or c2 is None or c2.status != "finished" or sel.params.get("source") != c2.id \
            or not _collection_over(t):
        return False
    ex = t.job("extract")
    if ex is not None and ex.status in ("queued", "running"):   # the movie chain still cuts the last movies (the
        return False                             # button ends the collection 60 s after the last movie: a batch 2D
    rnd = _class2d._round_of(t.p, c2)            # round done meanwhile is not the last one)
    return not rnd or sel.params.get("source_round") == rnd


def _below_need(t: _ticker._Tick, stage: str, sel: Job, n: int, need: int) -> bool:
    """n < need, unless the collection is over and sel is the last 2D round's selection with at least the stage's
    min_final particles: then the first run starts on what there is (a short collection never reached
    min_particles, and ab initio / refinement waited for ever: 10,595 of 50,000 selected). min_final 0 = no floor:
    whatever the last selection holds (it read as "never": the stage waited for ever and its card asked to lower a
    value that was 0)."""
    if n >= need:
        return False
    floor = int(t.st[stage]["options"].get("min_final", MIN_FINAL) or 0)
    return not (n >= max(floor, 1) and _final_selection(t, sel))


def _sel_eta(t: _ticker._Tick, sel: Job | None, need: int) -> float | None:
    """Rough time until a selection holds `need` particles: the extraction's rate x the share the last round kept."""
    ex, c2 = t.job("extract"), t.job("class2d")
    rate = _counts._rate(t.p, ex)
    if not rate or sel is None or c2 is None:
        return None
    of = int(t.p.summary_of(c2).get("particles") or 0)
    kept = int(t.p.summary_of(sel).get("particles") or 0)
    if not of or not kept:
        return None
    return max(0.0, (need - kept) / (rate * kept / of))
