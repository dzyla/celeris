# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A refinement whose references were made without padding (pad 1: pad 2 did not fit the GPU, or the pad setting)
carries a review reason - the "may be wrong / Mark as checked" flag - besides its half-set record's cap at unknown
(validation.pad1_reasons). Before, only a warning and the record said so: two unattended Live sessions ended with a
confident wrong map and no flag (records/benchmarks/e2-unattended-panel-rc.md). A Live session shows the flag on the
refine card, in live.json review.flags and once in the events (gate off), or pauses (gate on) - and never retries the
class selection for it alone. CPU only: summaries as the jobs write them, no refinement run."""
import inspect
from types import SimpleNamespace

import pytest

from celeris import refinecore as rc
from celeris import review
from celeris.project import Project

PAD1 = dict(pad=1, how="automatic", box=546, gpu_gb=24.0)


def _pad1(summ=None, pad=None):
    return rc.pad1_summary(dict(summ or {}, resolution_a=2.9), dict(pad or PAD1))


# ------------------------------------------------------------------------------------------- the reason itself
def test_pad1_is_a_review_reason_with_the_cause_and_the_way_out():
    rs = review.reasons("Refine3D", _pad1())
    assert [r["code"] for r in rs] == ["pad1_references"]
    t = rs[0]["text"]
    for part in ("without padding", "padding the 546 px box", "24 GB", "resolution may be overestimated", "max_res_a",
                 "coarser pixel size", "more memory"):
        assert part in t, (part, t)
    assert t.endswith(".") and ". " not in t                     # one sentence
    assert rs[0]["detail"].startswith("Refined without padding (pad 1)")
    oom = review.reasons("LocalRefine", _pad1(pad=dict(pad=1, how="out-of-memory step", box=400, gpu_gb=None)))
    assert [r["code"] for r in oom] == ["pad1_references"] and "would not fit in GPU memory" in oom[0]["text"]
    given = review.reasons("Refine3D", _pad1(pad=dict(pad=1, how="given", box=128, gpu_gb=None)))
    assert "the pad setting asked for it" in given[0]["text"] and "set pad to 0" in given[0]["text"]
    # pad 2, no padding record, an unreviewed job type: nothing
    assert review.reasons("Refine3D", rc.pad1_summary({}, dict(PAD1, pad=2))) == []
    assert review.reasons("Refine3D", dict(resolution_a=3.0)) == []
    assert review.reasons("Sharpen", _pad1()) == []


def test_it_comes_with_the_other_reasons_and_only_for_the_jobs_own_padding():
    from test_review_gate import VIEWS
    rs = review.reasons("HeteroRefine", _pad1(dict(warnings=[VIEWS])))
    assert [r["code"] for r in rs] == ["views_narrow", "pad1_references"]
    # a record carried from a parent that ran at pad 1, this job at pad 2: the text is about this job's references
    carried = dict(status="unknown", summary="Half-set separation unknown",
                   reasons=[dict(code="pad1_references", status="unknown", text="from the parent", inherit=True)])
    assert review.reasons("LocalRefine", rc.pad1_summary(dict(validation=carried), dict(PAD1, pad=2))) == []


@pytest.mark.parametrize("typ", ["Refine3D", "LocalRefine", "HeteroRefine", "InitialModel"])
def test_a_finished_pad1_job_is_flagged_and_marked_as_checked(tmp_path, typ):
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job(typ, dict(sym="C1"), [], "r")
    prj.set_status(j, "finished", _pad1())
    st = review.state(prj, j)
    assert st["needs_review"] and [r["code"] for r in st["reasons"]] == ["pad1_references"], st
    assert not st["project_gate"]                                  # a warning: nothing is held by default
    review.accept(prj, j)
    assert not review.needs_review(prj, j)


def test_initial_model_records_its_padding():
    """InitialModel refines with refine_particles' automatic padding too: its summary gets `padding` (the record's cap
    and the review reason) from this job's own passes (min_pad reset when it starts)."""
    from celeris import jobs_initial as ji
    run, fin = inspect.getsource(ji.run_initial_model), inspect.getsource(ji._finish_initial_model)
    assert "refine_particles.min_pad = None" in run
    assert "pad1_summary(keep" in fin and fin.index("pad1_summary(keep") < fin.index("vl.attach(")


# ------------------------------------------------------------------------------------------- Live
def _live_refine(tmp_path, gate=False, continuous=False):
    """A Live session up to its refine stage's first job (ab initio made by hand, as test_live_control does)."""
    from celeris import livesession as L
    from test_live_control import _fake_ab, _finished_round, _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    if gate:
        review.set_gate(p, True)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=12.0))
    L.set_stage(p, "refine", state="running", options=dict(continuous=continuous, min_particles=10, grow=1.2))
    L.tick(p)
    _finished_round(p, p.job(L.load(p)["stages"]["class2d"]["job"]), res=(8.0, 8.0))
    L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    ab = _fake_ab(p, sel)
    L.set_stage(p, "abinitio", job=ab.id, state="running")
    L.tick(p)
    rf = p.job(L.load(p)["stages"]["refine"]["job"])
    assert rf.type == "Refine3D"
    return p, rf


def test_live_flags_a_pad1_map_and_says_so_once(tmp_path):
    """Gate off (the default): the session goes on, and the map is not presented as clean - its flag is in live.json
    review.flags, on the refine card and once in the events."""
    from celeris import livesession as L
    p, rf = _live_refine(tmp_path)
    p.set_status(rf, "finished", _pad1(dict(particles=120)))
    L.tick(p)
    d = L.load(p)
    fl = [f for f in d["review"]["flags"] if f["stage"] == "refine"]
    assert fl and fl[0]["job"] == rf.id and [r["code"] for r in fl[0]["reasons"]] == ["pad1_references"], d["review"]
    assert "may be wrong" in fl[0]["text"] and "without padding" in fl[0]["text"]
    rows = {s["stage"]: s for s in L.status(p)["stages"]}
    assert rows["refine"]["flag"]["job"] == rf.name and "without padding" in rows["refine"]["flag"]["text"]
    L.tick(p)
    ev = [e["text"] for e in L.load(p)["events"] if "a warning: the session goes on" in e["text"]
          and rf.name in e["text"]]
    assert len(ev) == 1, ev
    assert not d["review"]["hold"] and d["stages"]["refine"]["state"] == "running"


def test_live_flags_a_running_continuous_round_at_pad1(tmp_path):
    """A continuous refinement's best round (the job still running) at pad 1 is flagged from its summary."""
    from celeris import livesession as L
    p, rf = _live_refine(tmp_path, continuous=True)
    assert rf.params.get("live")
    p.set_status(rf, "running")
    p.write_summary(p.job(rf.id), _pad1(dict(particles=120, live=dict(state="waiting", best_round=2, round=2))))
    L.tick(p)
    fl = [f for f in L.load(p)["review"]["flags"] if f["stage"] == "refine"]
    assert fl and fl[0]["key"] == f"{rf.id}:2" and fl[0]["reasons"][0]["code"] == "pad1_references", fl


def test_live_unattended_gate_on_pauses_on_pad1_without_a_selection_retry(tmp_path, monkeypatch):
    """Gate on, unattended: a map flagged only for pad 1 pauses the 3D branch for the user; a new class selection
    would refine at the same box, so the session's one automatic retry is not spent on it."""
    from celeris import autoselect, livereview
    from celeris import livesession as L
    p, rf = _live_refine(tmp_path, gate=True)
    livereview.answer(p, "unattended", on=True)
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job: pytest.fail("no selection retry for pad 1"))
    p.set_status(rf, "finished", _pad1(dict(particles=120)))
    did = L.tick(p)
    d = L.load(p)
    h = d["review"]["hold"]
    assert h and h["kind"] == "map" and h["job"] == rf.id, (did, d["review"])
    assert [r["code"] for r in h["reasons"]] == ["pad1_references"] and not d["review"]["auto_retried"]
    assert d["stages"]["select"]["options"]["rule"] == "resolution" and d["stages"]["refine"]["state"] == "paused"


def test_live_node_rounds_are_flagged_too(tmp_path):
    """A Live node's round of a reviewed type (a LocalRefine from each refine round) flagged at pad 1 is listed with
    the session's flags - also while a newer round is queued (the finished one is still the node's result); a node of
    another type, a round marked as checked, or a node record that cannot be read is not (and breaks nothing)."""
    from celeris import livereview
    prj = Project(str(tmp_path / "p"))
    lr = prj.new_job("LocalRefine", dict(sym="C1"), [], "node_round")
    prj.set_status(lr, "finished", _pad1())
    nxt = prj.new_job("LocalRefine", dict(sym="C1"), [], "node_next")
    prj.set_status(nxt, "queued")
    mk = prj.new_job("MaskCreate", dict(), [], "mask_round")
    prj.set_status(mk, "finished", _pad1())
    run = prj.new_job("LocalRefine", dict(sym="C1"), [], "node_running")
    prj.set_status(run, "running")                                 # (a round running: no reasons of its own yet)
    t = SimpleNamespace(p=prj, d=dict(branches={
        "b1": dict(id="b1", type="LocalRefine", jobs=[lr.id, run.id, nxt.id], state="running"),
        "b2": dict(id="b2", type="MaskCreate", jobs=[mk.id], state="running"),
        "b3": dict(jobs=[None, "x"]), "b4": dict(id="b4", jobs=[lr.id]), "notes": "not a node"}))
    fl = livereview._node_flags(t)
    assert [(f["stage"], f["job"]) for f in fl] == [("node:b1", lr.id), ("node:b4", lr.id)], fl
    assert fl[0]["reasons"][0]["code"] == "pad1_references" and "(b1)" in fl[0]["node"]
    review.accept(prj, lr)
    assert livereview._node_flags(t) == []


def test_live_node_flags_stay_visible_with_the_gate_on(tmp_path):
    """Gate on: the stages' flags are pauses; a Live node's flagged round pauses nothing, so it stays a warning in
    review.flags and the page's status."""
    from celeris import livesession as L
    p, rf = _live_refine(tmp_path, gate=True)
    lr = p.new_job("LocalRefine", dict(sym="C1"), [], "node_round")
    p.set_status(lr, "finished", _pad1())
    with L._locked(p):
        d = L.load(p)
        d.setdefault("branches", {})["b1"] = dict(id="b1", type="LocalRefine", jobs=[lr.id], state="stopped")
        L.save(p, d)
    L.tick(p)
    fl = L.load(p)["review"]["flags"]
    assert [(f["stage"], f["job"]) for f in fl] == [("node:b1", lr.id)], fl
    assert [f["job"] for f in L.status(p)["review"]["flags"]] == [lr.id]


def test_live_keeps_flagging_the_best_map_while_a_later_job_runs(tmp_path):
    """Batch refine: the best refinement stays the card's map while a later job runs - its flag stays."""
    from celeris import livereview
    from celeris import livesession as L
    p, rf = _live_refine(tmp_path)
    p.set_status(rf, "finished", _pad1(dict(particles=120)))
    later = p.new_job("Refine3D", dict(sym="C1"), [], "later")
    p.set_status(later, "running")
    L.set_stage(p, "refine", job=later.id, state="running")
    with L._locked(p):
        d = L.load(p)
        d["stages"]["refine"]["best"] = rf.id
        L.save(p, d)
    t = SimpleNamespace(p=p, d=L.load(p), st=L.load(p)["stages"])
    t.job = lambda k: L.ticker._Tick.job(t, k)
    fl = [f for f in livereview._flags(t) if f["stage"] == "refine"]
    assert [f["job"] for f in fl] == [rf.id], fl


def test_a_continuous_refinement_that_gave_its_gpu_back_stays_flagged(tmp_path):
    """A continuous refinement queued again (GPU yielding) or stopped keeps its best round as the map: still flagged."""
    from celeris import livereview
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Refine3D", dict(sym="C1", live=True), [], "cont")
    prj.set_status(j, "queued")
    prj.write_summary(prj.job(j.id), _pad1(dict(live=dict(state="waiting", best_round=3))))
    assert [r["code"] for r in livereview._reasons(prj, prj.job(j.id))] == ["pad1_references"]
    k = prj.new_job("Refine3D", dict(sym="C1"), [], "plain")
    prj.set_status(k, "queued")
    prj.write_summary(prj.job(k.id), _pad1())                     # (no best round: nothing in use yet)
    assert livereview._reasons(prj, prj.job(k.id)) == []


def test_template_route_flags_its_refinement(tmp_path):
    """The template route (TemplateMatch -> Reconstruct -> refine) has no ab initio stage, where the review step ran:
    its refinement's flag reaches live.json with either gate, as a warning (no class selection to retry)."""
    from celeris import livereview
    from celeris import livesession as L
    from celeris.livesession import ticker
    src = inspect.getsource(ticker._tick)
    assert 'k == "refine" and t.d.get("route") == "template"' in src
    p, rf = _live_refine(tmp_path, gate=True)
    p.set_status(rf, "finished", _pad1(dict(particles=120)))
    with L._locked(p):
        d = L.load(p)
        d["route"] = "template"
        L.save(p, d)
    t = SimpleNamespace(p=p, d=L.load(p), st=L.load(p)["stages"], note=lambda m: None)
    t.job = lambda k: L.ticker._Tick.job(t, k)
    livereview.step(t)
    d = L.load(p)
    assert not d["review"]["hold"] and [f["job"] for f in d["review"]["flags"] if f["stage"] == "refine"] == [rf.id]
    assert [f["job"] for f in L.status(p)["review"]["flags"]] == [rf.id]


def test_gate_on_pauses_for_a_continuous_refinement_that_gave_its_gpu_back(tmp_path):
    """Gate on: a continuous refinement queued again (GPU yielding) with a pad-1 best round pauses the branch like a
    running one - it would go on from that map."""
    from celeris import livesession as L
    p, rf = _live_refine(tmp_path, gate=True, continuous=True)
    p.set_status(rf, "queued")
    p.write_summary(p.job(rf.id), _pad1(dict(particles=120, live=dict(state="waiting", best_round=2, round=2))))
    did = L.tick(p)
    h = L.load(p)["review"]["hold"]
    assert h and h["kind"] == "map" and h["job"] == rf.id and h["key"] == f"{rf.id}:2", did


def test_template_route_leaves_the_classical_routes_flags_out(tmp_path):
    """A session switched to the template route keeps its classical stages' jobs in live.json: their flags (a flagged
    InitialModel) are not about the template route's map."""
    from celeris import livereview
    from celeris import livesession as L
    p, rf = _live_refine(tmp_path)
    ab = p.job(L.load(p)["stages"]["abinitio"]["job"])
    from test_review_gate import VIEWS
    p.set_status(ab, "finished", dict(resolution_a=12.0, warnings=[VIEWS]))
    d = L.load(p)
    t = SimpleNamespace(p=p, d=d, st=d["stages"], note=lambda m: None)
    t.job = lambda k: L.ticker._Tick.job(t, k)
    assert [f["stage"] for f in livereview._flags(t)] == ["abinitio"]
    t.d = dict(d, route="template")
    assert livereview._flags(t) == []


def test_gate_on_does_not_pause_on_a_recorded_best_that_is_not_the_stage_job(tmp_path):
    """Gate on: the pause looks at the refine stage's job; a flagged earlier best stays a warning in the panel (the
    recorded best can lag a better refinement by a tick, and a retry on it would leave the later job running)."""
    from celeris import livereview
    from celeris import livesession as L
    p, rf = _live_refine(tmp_path, gate=True)
    p.set_status(rf, "finished", _pad1(dict(particles=120)))
    later = p.new_job("Refine3D", dict(sym="C1"), [], "later")
    p.set_status(later, "running")
    L.set_stage(p, "refine", job=later.id, state="running")
    with L._locked(p):
        d = L.load(p)
        d["stages"]["refine"]["best"] = rf.id
        L.save(p, d)
    d = L.load(p)
    t = SimpleNamespace(p=p, d=d, st=d["stages"], note=lambda m: None)
    t.job = lambda k: L.ticker._Tick.job(t, k)
    assert [j.id for j in livereview._stage_jobs(t, "refine")] == [rf.id, later.id]
    assert [j.id for j in livereview._stage_jobs(t, "refine", best=False)] == [later.id]
