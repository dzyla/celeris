# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project's review gate and the Live nodes (livereview._node_gate, livebranch._source, review.held_back).

With the gate on, a Live node whose round in use is flagged pauses as the 3D branch's stages do (before: a warning, the
node went on), and nothing a node takes - a stage's job or continuous refinement's best round, another node's round, a
fixed job - is a result the gate holds back (before: a node made an ImportMap of a flagged running refinement's round,
which no queue hold could see, and took a stage paused for review). One rule for the queue and Live: review.held_back.
CPU only: a replayed collection, summaries as the jobs write them.

    pytest -q tests/test_live_review_nodes.py
"""
import os
import time
from types import SimpleNamespace

import pytest

from celeris import jobgraph, livebranch as B, livesession as L, review
from celeris import refinecore as rc
from celeris.project import Project

PAD1 = dict(pad=1, how="automatic", box=546, gpu_gb=24.0)


def _pad1(summ=None):
    return rc.pad1_summary(dict(summ or {}, resolution_a=2.9), dict(PAD1))


def _session(tmp_path):
    from test_livebranch import _session as s_
    return s_(tmp_path)


def _put_node(p, bid, jobs, state="running", typ="LocalRefine"):
    """A Live node record of `typ` whose rounds are `jobs` (no session input: it makes no round of its own here)."""
    with L._locked(p):
        d = L.load(p)
        d.setdefault("branches", {})[bid] = dict(id=bid, type=typ, jobs=[j.id for j in jobs], state=state, inputs={},
                                                  settings={}, trigger=B.default_trigger(typ), since=time.time() - 60)
        L.save(p, d)


def _flagged_round(p, name):
    j = p.new_job("LocalRefine", dict(sym="C1"), [], name)
    p.set_status(j, "finished", _pad1())
    assert review.needs_review(p, p.job(j.id))
    return p.job(j.id)


# ------------------------------------------------------------------------------------------- 1: a node pauses
def test_gate_on_pauses_a_node_on_its_flagged_round_and_play_goes_on_with_it(tmp_path):
    p, s = _session(tmp_path)
    review.set_gate(p, True)
    lr = _flagged_round(p, "node_round")
    _put_node(p, "b1", [lr])
    L.tick(p)
    b = B.branches(p)["b1"]
    assert b["state"] == "paused" and b["review_paused"] and b["review_keys"] == [str(lr.id)], b
    assert lr.name in b["why"] and "the node is paused" in b["why"] and "▶" in b["why"]
    st = L.status(p)
    fl = [f for f in st["review"]["flags"] if f["stage"] == "node:b1"]
    assert fl and fl[0]["paused"] is True, st["review"]
    assert next(n for n in st["nodes"] if n["id"] == "b1")["review_paused"] is True
    assert any("the node is paused" in e["text"] for e in L.load(p)["events"][:5])
    assert not any("a warning: the session goes on" in e["text"] and lr.name in e["text"]
                   for e in L.load(p)["events"][:5])
    L.tick(p)                                                       # (a second look: paused once, said once)
    assert sum("the node is paused" in e["text"] for e in L.load(p)["events"]) == 1
    # ▶ on the node goes on with the round as it is: marked as checked (audit), not paused again
    B.set_state(p, "b1", "running")
    assert review.accepted(p.job(lr.id), project=p)
    assert L.load(p)["review"]["continued"][str(lr.id)]["codes"] == ["pad1_references:"]
    L.tick(p)
    b = B.branches(p)["b1"]
    assert b["state"] == "running" and not b.get("review_paused"), b


def test_a_round_marked_as_checked_or_the_gate_off_lets_the_node_run_again(tmp_path):
    p, s = _session(tmp_path)
    review.set_gate(p, True)
    lr = _flagged_round(p, "node_round")
    _put_node(p, "b1", [lr])
    L.tick(p)
    assert B.branches(p)["b1"]["state"] == "paused"
    review.accept(p, lr)                                            # Mark as checked on its page
    L.tick(p)
    b = B.branches(p)["b1"]
    assert b["state"] == "running" and not b.get("review_paused") and not b.get("paused_why"), b
    lr2 = _flagged_round(p, "node_round2")
    B._change(p, lambda d, bs: bs["b1"].update(jobs=[lr.id, lr2.id]))
    L.tick(p)
    assert B.branches(p)["b1"]["state"] == "paused"
    review.set_gate(p, False)                                       # the gate off: a warning again, the node runs
    L.tick(p)
    b = B.branches(p)["b1"]
    assert b["state"] == "running" and not b.get("review_paused"), b
    assert [f["job"] for f in L.load(p)["review"]["flags"] if f["stage"] == "node:b1"] == [lr2.id]


def test_a_node_the_user_paused_or_stopped_is_left_as_it_is(tmp_path):
    p, s = _session(tmp_path)
    review.set_gate(p, True)
    lr = _flagged_round(p, "node_round")
    _put_node(p, "b1", [lr], state="paused")
    _put_node(p, "b2", [lr], state="stopped")
    L.tick(p)
    assert [B.branches(p)[k]["state"] for k in ("b1", "b2")] == ["paused", "stopped"]
    assert not any(B.branches(p)[k].get("review_paused") for k in ("b1", "b2"))
    review.accept(p, lr)
    L.tick(p)
    assert [B.branches(p)[k]["state"] for k in ("b1", "b2")] == ["paused", "stopped"]   # (not started by review)


def test_gate_off_a_flagged_node_round_stays_a_warning(tmp_path):
    p, s = _session(tmp_path)
    lr = _flagged_round(p, "node_round")
    _put_node(p, "b1", [lr])
    L.tick(p)
    b = B.branches(p)["b1"]
    assert b["state"] == "running" and not b.get("review_paused"), b
    assert any("a warning: the session goes on" in e["text"] and lr.name in e["text"] for e in L.load(p)["events"])


# ------------------------------------------------------------------------------- 2: nothing held back is taken
def _live_refine(p, s, res=7.0):
    from test_livebranch import _live_refine as lr_
    return lr_(p, s, 1, res)


def test_a_node_does_not_take_a_flagged_refinement_round_with_the_gate_on(tmp_path):
    """A continuous refinement's best round flagged (pad 1): a node following the refine stage waits - before, it made
    an ImportMap of that round, which the queue's hold could not see. The session going on with it (continue)
    releases it; with the gate off the round is taken as before."""
    from celeris import livereview
    from test_livebranch import _rounds
    p, s = _session(tmp_path)
    review.set_gate(p, True)
    rf = _live_refine(p, s)
    p.write_summary(p.job(rf.id), _pad1(p.summary_of(rf)))
    a = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]
    L.tick(p)
    assert _rounds(p, a, "DensityModify") == [] and len(p.jobs("ImportMap")) == 0
    assert review.held_back(p, p.job(rf.id)) and review.result_key(rf, p.summary_of(rf)) == f"{rf.id}:1"
    why = B.branches(p)[a]["why"]
    assert why.startswith(f"waiting for review of {rf.name}") and "without padding" in why, why
    assert why.endswith("once it has finished"), why        # (no pause of the 3D branch on it here: nothing to answer)
    # a retry (the selection made again) leaves the result asked about no more - it is still not taken
    livereview._write(p, lambda r, d: r["released"].append(f"{rf.id}:1"))
    L.tick(p)
    assert _rounds(p, a, "DensityModify") == []
    # the 3D branch paused on it, answered with Continue anyway: taken (with the reasons it had)
    rs = review.reasons("Refine3D", p.summary_of(p.job(rf.id)))
    livereview._write(p, lambda r, d: r.update(hold=dict(kind="map", job=rf.id, name=rf.name, key=f"{rf.id}:1",
                                                         reasons=rs, text="x", at=time.time())))
    L.tick(p)
    assert "answer its review on the Live page" in B.branches(p)[a]["why"]
    livereview.answer(p, "continue")
    assert L.load(p)["review"]["continued"][f"{rf.id}:1"]["codes"] == ["pad1_references:"]
    L.tick(p)
    assert len(_rounds(p, a, "DensityModify")) == 1


def test_gate_off_the_flagged_round_is_taken(tmp_path):
    from test_livebranch import _rounds
    p, s = _session(tmp_path)
    rf = _live_refine(p, s)
    p.write_summary(p.job(rf.id), _pad1(p.summary_of(rf)))
    a = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]
    L.tick(p)
    assert len(_rounds(p, a, "DensityModify")) == 1


def test_a_node_does_not_take_a_stage_paused_for_review(tmp_path):
    """The refine stage paused for review (its hold may be on the selection, not on this round): a node following it
    waits for the answer; a marker left without a hold (nothing to answer) holds nothing."""
    from celeris import livereview
    from test_livebranch import _rounds
    p, s = _session(tmp_path)
    review.set_gate(p, True)
    rf = _live_refine(p, s)
    with L._locked(p):
        d = L.load(p)
        d["stages"]["refine"]["review_paused"] = True
        L.save(p, d)
    a = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]
    livereview._write(p, lambda r, d: r.update(hold=dict(kind="selection", job=rf.id, name="the selection", key="x",
                                                         reasons=[], text="x", at=time.time())))
    L.tick(p)
    assert _rounds(p, a, "DensityModify") == [] and "paused for review" in B.branches(p)[a]["why"]
    livereview._write(p, lambda r, d: r.update(hold=None))
    L.tick(p)
    assert len(_rounds(p, a, "DensityModify")) == 1


def _view(p):
    d = L.load(p)
    t = SimpleNamespace(p=p, d=d, st=d["stages"], note=lambda m: None)
    t.job = lambda k: L.ticker._Tick.job(t, k)
    return t


def test_a_flagged_node_round_or_job_is_held_back_by_the_queues_rule(tmp_path):
    """Another node's newest finished round, and a fixed job, follow the rule a queued job's inputs follow
    (review.hold): the same answer for each case."""
    p = Project(str(tmp_path / "p"))
    review.set_gate(p, True)
    lr = _flagged_round(p, "node_round")
    _put_node(p, "b1", [lr], state="stopped")
    user = p.new_job("DensityModify", dict(maps=lr.id), [lr], "made_from_it")
    p.set_status(user, "queued")
    assert review.hold(p, p.job(user.id)) is not None
    for ref in ({"branch": "b1"}, {"job": str(lr.id)}):
        with pytest.raises(B._Wait, match="waiting for review of"):
            B._source(_view(p), ref, "map")
    review.accept(p, lr)
    assert review.hold(p, p.job(user.id)) is None
    for ref in ({"branch": "b1"}, {"job": str(lr.id)}):
        assert B._source(_view(p), ref, "map")["job"].id == lr.id
    # a node paused for review gives nothing either, until the answer
    B._change(p, lambda d, bs: bs["b1"].update(review_paused=True, review_keys=[str(lr.id)]))
    with pytest.raises(B._Wait, match="paused for review"):
        B._source(_view(p), {"branch": "b1"}, "map")
    review.set_gate(p, False)
    assert B._source(_view(p), {"branch": "b1"}, "map")["job"].id == lr.id


def test_held_back_is_the_queues_hold_rule(tmp_path):
    """review.held_back: a finished flagged result not marked as checked; a continuous refinement's flagged best round
    while it runs or holds it queued / stopped; nothing once released by the session; nothing for a plain queued job
    or a type that is not reviewed."""
    p = Project(str(tmp_path / "p"))
    fin = _flagged_round(p, "fin")
    assert [r["code"] for r in review.held_back(p, fin)] == ["pad1_references"]
    went = {str(fin.id): review.continue_record(fin, review.held_back(p, fin), str(fin.id))}
    assert review.held_back(p, fin, continued=went) == []
    # the job run again in place (its results cleared): a new result - the continue does not cover it
    p.set_params(fin, run_started=time.time())
    assert [r["code"] for r in review.held_back(p, p.job(fin.id), continued=went)] == ["pad1_references"]
    fin = p.job(fin.id)
    cont = p.new_job("Refine3D", dict(sym="C1", live=True), [], "cont")
    user = p.new_job("LocalRefine", dict(sym="C1"), [cont], "made_from_its_round")
    p.set_status(user, "queued")
    review.set_gate(p, True)
    for status in ("running", "queued", "cancelled"):
        p.set_status(cont, status)
        p.write_summary(p.job(cont.id), _pad1(dict(live=dict(state="waiting", best_round=3))))
        assert [r["code"] for r in review.held_back(p, p.job(cont.id))] == ["pad1_references"], status
        c_ = p.job(cont.id)
        went = {f"{cont.id}:3": review.continue_record(c_, review.held_back(p, c_), f"{cont.id}:3")}
        assert review.held_back(p, c_, continued=went) == []
        p.set_params(c_, run_started=time.time() + 1)                   # (started again after a GPU yield: the
        assert review.held_back(p, p.job(cont.id), continued=went) == []  # same round, still the one continued)
        assert review.hold(p, p.job(user.id)) is not None, status        # (the queue's hold: the same rule)
    # continued with one reason, another come since: held back again (as Mark as checked asks again)
    from test_review_gate import VIEWS
    c_ = p.job(cont.id)
    went = {f"{cont.id}:3": review.continue_record(c_, review.held_back(p, c_), f"{cont.id}:3")}
    p.write_summary(c_, _pad1(dict(live=dict(state="waiting", best_round=3), warnings=[VIEWS])))
    assert [r["code"] for r in review.held_back(p, p.job(cont.id), continued=went)] == ["views_narrow", "pad1_references"]
    review.set_gate(p, False)
    plain = p.new_job("Refine3D", dict(sym="C1"), [], "plain")
    p.set_status(plain, "queued")
    p.write_summary(p.job(plain.id), _pad1())
    assert review.held_back(p, p.job(plain.id)) == []
    sh = p.new_job("Sharpen", dict(), [], "sharp")
    p.set_status(sh, "finished", _pad1())
    assert review.held_back(p, p.job(sh.id)) == []
    review.accept(p, fin)
    assert review.held_back(p, p.job(fin.id)) == []


def test_a_paused_node_makes_no_round_its_trigger_asks_for(tmp_path):
    """A Class2D node on the Extract stage (a reviewed type): its finished round flagged, more particles come - paused,
    it makes no round; ▶ continues and the next round is made; Pause all makes the review's pause the user's."""
    from test_livebranch import _more, _node, _rounds
    p, s = _session(tmp_path)
    review.set_gate(p, True)
    bid = _node(p, s, dict(mode="every_n", n=50))
    L.tick(p)
    (r1,) = _rounds(p, bid)
    p.set_status(p.job(r1), "finished", _pad1())
    for i in range(3):
        _more(p, s, f"x{i}.tif")
    L.tick(p)
    b = B.branches(p)[bid]
    assert b["state"] == "paused" and b["review_paused"] and _rounds(p, bid) == [r1], b
    L.tick(p)
    assert _rounds(p, bid) == [r1]
    B.set_state(p, bid, "running")                                  # ▶: continue
    L.tick(p)
    assert len(_rounds(p, bid)) == 2 and review.accepted(p.job(r1), project=p)
    from celeris import audit
    rows = audit.entries(p, action="live.session_changed")
    assert any(e["details"].get("review") == "continue" and e["details"].get("node") == bid for e in rows), rows
    # paused for review again, then Pause all: the user's pause - the round checked does not start it
    r2 = _rounds(p, bid)[-1]
    p.set_status(p.job(r2), "finished", _pad1())
    L.tick(p)
    assert B.branches(p)[bid].get("review_paused")
    B.set_all(p, "paused")
    assert not B.branches(p)[bid].get("review_paused")
    review.accept(p, p.job(r2))
    L.tick(p)
    assert B.branches(p)[bid]["state"] == "paused"


def test_kind_change_waits_for_running_nodes_and_an_sta_stage_counts_a_revision(tmp_path):
    from celeris import livesta
    p, s = _session(tmp_path)
    for k in ("import", "motion", "pick", "extract"):
        L.set_stage(p, k, state="stopped")
    lr = _flagged_round(p, "node_round")
    _put_node(p, "b1", [lr])
    with pytest.raises(ValueError, match="b1 running"):
        L.set_kind_route(p, "sta", 0)
    B.set_state(p, "b1", "stopped")
    rev = L.status(p)["kind_rev"]
    livesta.set_stage(p, "tomo_import", auto=False)                 # (an STA stage: the kind changes, counted)
    assert livesta.kind(p) == "sta" and L.status(p)["kind_rev"] == rev + 1
    with pytest.raises(L.StaleChoice):
        L.set_kind_route(p, "spa", rev)


def test_a_route_switch_leaves_no_review_pause_to_answer(tmp_path):
    p, s = _session(tmp_path)
    L.set_stage(p, "pick", state="stopped")
    L.set_stage(p, "pick", job="")
    with L._locked(p):
        d = L.load(p)
        d["stages"]["refine"].update(state="paused", review_paused=True)
        L.save(p, d)
    L.configure(p, route="template")
    L.configure(p, route="classical")
    d = L.load(p)
    assert not d["stages"]["refine"].get("review_paused") and not d.get("other_refine", {}).get("review_paused")


def test_a_node_does_not_make_a_round_after_its_own_round_was_flagged_in_the_tick(tmp_path):
    """The round's last look under the lock reads the node's own newest finished round again: flagged once the
    review step had looked (finished meanwhile), no round is made - the next review step pauses the node."""
    from celeris import livereview
    p = Project(str(tmp_path / "p"))
    review.set_gate(p, True)
    lr = _flagged_round(p, "node_round")
    _put_node(p, "b1", [lr])
    d = L.load(p)
    b = dict(d["branches"]["b1"])
    with pytest.raises(B._Wait, match="needs review"):
        B._review_recheck(_view(p), b, dict(srcs={}), d)
    livereview._write(p, lambda r, d_: r["continued"].update({str(lr.id): review.continue_record(
        p.job(lr.id), review.held_back(p, p.job(lr.id)), str(lr.id))}))
    B._review_recheck(_view(p), b, dict(srcs={}), L.load(p))          # (continued: made)


def test_a_retried_result_is_not_marked_as_checked_by_the_session(tmp_path):
    """A flagged map the user retried (the selection made again) is in review.released - not asked about again - but
    is never marked as checked for the user; one continued with a reason come since is asked about again."""
    from celeris import livereview
    from test_pad1_review import _live_refine as live_refine
    p, rf = live_refine(tmp_path, gate=True)
    p.set_status(rf, "finished", _pad1(dict(particles=120)))
    livereview._write(p, lambda r, d: r["released"].append(str(rf.id)))
    L.tick(p)
    assert not review.accepted(p.job(rf.id), project=p) and not L.load(p)["review"]["hold"]
    # continued with pad 1 only; the map's summary now has another reason as well: the branch pauses again
    rec = review.continue_record(p.job(rf.id), [dict(code="pad1_references")], str(rf.id))
    livereview._write(p, lambda r, d: r["continued"].update({str(rf.id): rec}))
    from test_review_gate import VIEWS
    p.write_summary(p.job(rf.id), _pad1(dict(particles=120, warnings=[VIEWS])))
    L.tick(p)
    h = L.load(p)["review"]["hold"]
    assert h and h["job"] == rf.id and not review.accepted(p.job(rf.id), project=p), L.load(p)["review"]


def test_a_route_switch_closes_the_other_routes_review_question(tmp_path):
    from celeris import livereview
    p, s = _session(tmp_path)
    L.set_stage(p, "pick", state="stopped")
    L.set_stage(p, "pick", job="")
    livereview._write(p, lambda r, d: r.update(hold=dict(kind="map", job=1, name="x", key="1", reasons=[], text="x")))
    L.configure(p, route="template")
    assert L.load(p)["review"]["hold"] is None
    with pytest.raises(ValueError, match="nothing in the session waits"):
        livereview.answer(p, "retry_auto")


def test_the_last_look_is_at_the_round_taken(tmp_path):
    """A continuous refinement's round resolved in the tick, a newer round written before the last look: the node
    waits for the next look (the round checked is the round taken)."""
    p, s = _session(tmp_path)
    review.set_gate(p, True)
    rf = _live_refine(p, s)
    a = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]
    d = L.load(p)
    b = d["branches"][a]
    now_ = dict(srcs={"maps": [dict(job=p.job(rf.id), map_round=1)]})
    B._review_recheck(_view(p), b, now_, d)
    sm = p.summary_of(p.job(rf.id))
    p.write_summary(p.job(rf.id), dict(sm, live=dict(sm.get("live") or {}, best_round=2)))
    with pytest.raises(B._Wait, match="newer round"):
        B._review_recheck(_view(p), b, now_, L.load(p))


def test_continue_covers_only_what_was_asked_and_a_retry_ends_it(tmp_path, monkeypatch):
    """Continue anyway marks the finished map as checked only when no reason came after the question; a retry drops
    an earlier continue; an answer to a question changed meanwhile is refused."""
    from celeris import livereview
    from celeris.livesession import state as live_state
    from test_pad1_review import _live_refine as live_refine
    from test_review_gate import VIEWS
    p, rf = live_refine(tmp_path, gate=True)
    p.set_status(rf, "finished", _pad1(dict(particles=120)))
    L.tick(p)
    h = L.load(p)["review"]["hold"]
    assert h and h["job"] == rf.id, L.load(p)["review"]
    p.write_summary(p.job(rf.id), _pad1(dict(particles=120, warnings=[VIEWS])))     # (a reason come since the question)
    assert "views_narrow" in [r["code"] for r in review.current_reasons(p, p.job(rf.id))]
    livereview.answer(p, "continue")
    assert not review.accepted(p.job(rf.id), project=p)
    assert str(rf.id) in L.load(p)["review"]["continued"]
    livereview._write(p, lambda r, d: r.update(hold=dict(h)))
    livereview.answer(p, "retry_auto")
    assert str(rf.id) not in L.load(p)["review"]["continued"]
    # a question changed between the page's read and the answer: refused, nothing redone
    livereview._write(p, lambda r, d: r.update(hold=dict(h)))
    real, calls = live_state.load, []

    def stale(project):
        d = real(project)
        if not calls:
            calls.append(1)
            d["review"]["hold"] = dict(h, key="other")
        return d
    monkeypatch.setattr(live_state, "load", stale)
    with pytest.raises(ValueError, match="changed meanwhile"):
        livereview.answer(p, "retry_auto")


def test_no_node_starts_in_a_session_of_another_kind(tmp_path):
    p, s = _session(tmp_path)
    lr = _flagged_round(p, "node_round")
    _put_node(p, "b1", [lr])
    B.set_state(p, "b1", "paused")
    with L._locked(p):
        d = L.load(p)
        d["kind"] = "sta"
        L.save(p, d)
    assert B.set_all(p, "running") == [] and B.branches(p)["b1"]["state"] == "paused"
    with pytest.raises(ValueError, match="subtomogram averaging"):
        B.set_state(p, "b1", "running")



def test_a_continuous_refinement_does_not_start_its_next_round_from_its_own_flagged_round(tmp_path, monkeypatch):
    """Gate on: the refinement's worker, handed a larger selection, does not start the next round from its best round
    while that round is flagged and neither checked nor continued - asked before the round, not by the session a
    tick later, so the round is not started at once. Continued in the session: the round starts."""
    import threading
    import numpy as np
    from celeris import jobs as J, jobs_refine3d, livereview
    from test_live_continuous import JOIN_S, _chain, _project, _wait
    p, imp, folder, rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    p.set_status(p.job(ex.id), "finished", {})
    review.set_gate(p, True)
    rf = p.new_job("Refine3D", dict(sym="C1"), [ex], "live")
    p.update_params(p.job(rf.id), live=True, live_round=dict(select=ex.id, particles=ex.id, n=100))
    p.set_status(p.job(rf.id), "running", {})
    seen = []

    def fake_round(project, job, log, s, inputs, known_halves=None, directional=True):
        seen.append(inputs[1] and inputs[1].id)
        uid = np.arange(40, dtype=np.int64) + 1000
        project.table(job, "particles").write(dict(uid=uid, half=J.uid_half(uid)), np.zeros(40, np.int64))
        with open(os.path.join(job.path, "map.mrc"), "w", encoding="utf-8") as f:
            f.write(f"round {len(seen)}")
        return _pad1(dict(particles=40, validation=dict(status="verified")))

    for mod in (J, jobs_refine3d):
        monkeypatch.setattr(mod, "_refine3d_round", fake_round)
        monkeypatch.setattr(mod, "LIVE_3D_POLL_S", 0.05)
        monkeypatch.setattr(mod, "_directional_now", lambda project, job, summ, log=print: summ)
    out = {}

    def run():
        try:
            out.update(J._live_refine3d(p, p.job(rf.id), lambda *a: None))
        except Exception:                                       # noqa: BLE001
            import traceback
            out["error"] = traceback.format_exc()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    _wait(lambda: "error" in out or (p.summary_of(p.job(rf.id)).get("live") or {}).get("rounds") == 1, what="round 1")
    assert "error" not in out, out.get("error")
    p.update_params(p.job(rf.id), live_round=dict(select=9001, particles=ex.id, n=200))
    _wait(lambda: "error" in out or len(seen) > 1 or "needs review" in str(
        (p.summary_of(p.job(rf.id)).get("live") or {}).get("why")), what="the round held")
    time.sleep(0.5)
    assert seen == [None], seen                                   # (no round from the flagged one)
    rs = review.held_back(p, p.job(rf.id))
    assert [r["code"] for r in rs] == ["pad1_references"]
    key = review.result_key(p.job(rf.id), p.summary_of(p.job(rf.id)))
    livereview._write(p, lambda r, d: r["continued"].update({key: review.continue_record(p.job(rf.id), rs, key)}))
    _wait(lambda: "error" in out or len(seen) == 2, what="round 2 once continued")
    assert seen == [None, rf.id], seen
    p.update_params(p.job(rf.id), live_end=True)
    th.join(JOIN_S)
    assert "error" not in out, out.get("error")


def test_continue_answers_the_question_shown_once_and_only_that(tmp_path):
    """Continue anyway: an answer to another question than the page showed (asked) is refused; once answered, a second
    answer to the same question (a Retry racing it) is refused; a selection continued with other reasons than it has
    now is asked about again, not marked as checked."""
    from celeris import livereview
    from test_review_gate import _live
    p, c2 = _live(tmp_path)
    L.tick(p)
    h = L.load(p)["review"]["hold"]
    assert h and h["kind"] == "selection", L.load(p)["review"]
    with pytest.raises(ValueError, match="changed meanwhile"):
        livereview.answer(p, "continue", asked=h["at"] - 1.0)
    # the question as the page showed it named another reason than the selection has now
    livereview._write(p, lambda r, d: r.update(hold=dict(h, reasons=[dict(code="other", text="x")])))
    livereview.answer(p, "continue", asked=h["at"])
    assert L.load(p)["review"]["hold"] is None
    with pytest.raises(ValueError, match="nothing in the session waits"):
        livereview.answer(p, "retry_auto")
    sel = p.job(h["job"])
    assert not review.accepted(sel, project=p)
    L.tick(p)
    h2 = L.load(p)["review"]["hold"]
    assert h2 and h2["kind"] == "selection" and h2["job"] == sel.id, L.load(p)["review"]


def test_continue_does_not_mark_a_newer_round_as_checked(tmp_path):
    """The question was about round 1; the refinement finished with round 2 as its best (same reasons): Continue
    does not mark the job as checked - round 2 is asked about on its own."""
    from celeris import livereview
    from test_pad1_review import _live_refine as live_refine
    p, rf = live_refine(tmp_path, gate=True)
    p.set_status(rf, "finished", _pad1(dict(particles=120, live=dict(state="ended", best_round=2))))
    rs = review.current_reasons(p, p.job(rf.id))
    assert rs
    livereview._write(p, lambda r, d: r.update(hold=dict(kind="map", job=rf.id, name=rf.name, key=f"{rf.id}:1",
                                                         reasons=rs, text="x", at=time.time())))
    livereview.answer(p, "continue")
    assert not review.accepted(p.job(rf.id), project=p)


def test_play_on_a_node_goes_on_only_with_what_its_pause_asked(tmp_path):
    from test_review_gate import VIEWS
    p = Project(str(tmp_path / "p"))
    review.set_gate(p, True)
    lr = _flagged_round(p, "node_round")
    _put_node(p, "b1", [lr])
    L.tick(p)
    assert B.branches(p)["b1"].get("review_paused")
    p.write_summary(p.job(lr.id), _pad1(dict(warnings=[VIEWS])))   # (a reason come since the pause)
    assert "views_narrow" in [r["code"] for r in review.current_reasons(p, p.job(lr.id))]
    B.set_state(p, "b1", "running")
    assert not review.accepted(p.job(lr.id), project=p)
    assert L.load(p)["review"]["continued"][str(lr.id)]["codes"] == ["pad1_references:"]
    L.tick(p)
    assert B.branches(p)["b1"].get("review_paused")              # (asked again)


def test_a_review_answered_while_the_session_switched_kind_leaves_no_pause(tmp_path):
    from celeris import livereview
    p, s = _session(tmp_path)
    with L._locked(p):
        d = L.load(p)
        d["stages"]["refine"].update(state="paused", review_paused=True)
        d["review"] = dict(livereview.of(d), hold=dict(kind="map", job=1, name="x", key="1", reasons=[], text="x"))
        d["kind"] = "sta"
        L.save(p, d)
    livereview._resume(p)
    d = L.load(p)
    assert d["review"]["hold"] is None and not d["stages"]["refine"].get("review_paused")
    assert d["stages"]["refine"]["state"] == "paused"


def test_the_last_look_reads_a_rounds_summary_once(tmp_path, monkeypatch):
    """The round number and its reasons come from one read of the refinement's summary (a round published between two
    reads would pass the older round's map on the newer round's reasons)."""
    p, s = _session(tmp_path)
    review.set_gate(p, True)
    rf = _live_refine(p, s)
    a = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]
    d = L.load(p)
    reads = []
    real = Project._summary_file

    def count(path):
        if os.path.dirname(path) == p.job(rf.id).path:
            reads.append(path)
        return real(path)
    monkeypatch.setattr(Project, "_summary_file", staticmethod(count))
    B._review_recheck(_view(p), d["branches"][a], dict(srcs={"maps": [dict(job=p.job(rf.id), map_round=1)]}), d)
    assert len(reads) == 1, reads
