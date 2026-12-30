# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The review gate (review.py, livereview.py): a finished result that an existing "may be wrong" check flagged carries
a warning (summary review, the job page, the job list, JobResult.review) and, by default, nothing waits on it: the
queue starts the jobs made from it and a Live session goes on. With the project's gate turned on (review.set_gate) the
jobs made from it wait until the user marks it as checked (recorded), a job setting lets one run anyway, and a Live
session pauses its 3D branch on a weak selection or a flagged map (unattended: one automatic retry with the automatic
class rule). The checks themselves are not changed: each marker is pinned to its check's own text here. CPU only, no
data, a few seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_review_gate.py
"""
import inspect

import numpy as np
import pytest

from celeris import audit, review, scheduler
from celeris.project import Project

VIEWS = ("narrow range of views: the map may be wrong - 99% of the particles are in the busiest 10% of directions and 2% "
         "are occupied at all, so the map is fixed only across those views")


def _refine(prj, warnings=(), validation=None, label="r"):
    """A finished Refine3D (no run: its summary as a run leaves it)."""
    j = prj.new_job("Refine3D", dict(sym="C1"), [], label)
    summ = dict(resolution_a=4.0, warnings=list(warnings), **({"validation": validation} if validation else {}))
    prj.set_status(j, "finished", summ)
    return prj.job(j.id)


def _gate(prj):
    """The project's review gate on (off by default)."""
    review.set_gate(prj, True)
    return prj


def _after(prj, src, typ="Sharpen"):
    """A job made from src and queued, as Next or a workflow leaves it."""
    j = prj.new_job(typ, dict(refine=src.id), [src], "next")
    prj.set_status(j, "queued")
    return prj.job(j.id)


# ------------------------------------------------------------------------------------------- the checks' own texts
def test_markers_are_the_checks_own_words():
    """Each marker of review.CHECKS appears in the text its check writes (thresholds untouched: the checks are called
    with values past them, or their source is read)."""
    from celeris import autoselect, diagnostics, jobs, mapcheck
    w = jobs.wrong_screw_warning(dict(status="measured", cfar_axis=0.05, noise_null=dict(ratio=99.0)))
    assert w and review.CHECKS["helical_symmetry"][0] in w[0]
    assert review.CHECKS["start_disagree"][0] in jobs.start_check_warning(dict(map_agreement=0.1, chosen="classes"))
    assert review.CHECKS["duplicates"][0] in jobs.duplicates_warning(500, 500, 60.0)[0]
    assert review.CHECKS["small_selection"][0] in autoselect.small_selection_message(5, 1000, "the blob Pick")
    v = mapcheck.verdict(dict(kept_cc_nonradial=-1.0, poor_share_nonradial=1.0))
    assert v and v.startswith(review.CHECKS["class_check"][0])
    src = inspect.getsource(diagnostics)
    assert "narrow range of views: the map may be wrong - " in src
    assert '"the map may be wrong - its resolution differs' in src
    assert '"the map may be wrong - its directions disagree' in src


def test_mask_fallback_is_a_warning_not_a_review_reason():
    """A masked FSC that fell back to the unmasked one (mask too tight) stays a warning on the page and in the summary,
    not a review reason: as a reason it flagged 4 of 40 right maps (E2 panel + benchmark projects) against
    24 of 79 wrong ones."""
    from celeris import project
    w = project.FSC_FALLBACK_WARNING + " (1 computed) - latest: mask too tight"
    assert not review.reasons("Refine3D", dict(warnings=[w])) and "mask_fallback" not in review.CHECKS


def test_mask_correlating_the_halves_is_a_review_reason():
    """A tight-mask FSC much finer than the corrected one (fscset.set_warnings, its own threshold): needs review - on
    scored maps of the E2 panel and the benchmark projects it was on 53 of 79 wrong maps and 1 of 40 right ones."""
    from celeris import fscset
    w = fscset.set_warnings(dict(resolution_tight_a=9.71, resolution_corrected_a=17.4))
    assert w and review.CHECKS["mask_correlates"][0] in w[0]
    rs = review.reasons("Refine3D", dict(warnings=w))
    assert [r["code"] for r in rs] == ["mask_correlates"] and "9.71 Å" in rs[0]["text"] and "17.40 Å" in rs[0]["text"]
    assert not fscset.set_warnings(dict(resolution_tight_a=3.3, resolution_corrected_a=3.4))   # (within 10 %: none)
    for code in ("helical_symmetry", "start_disagree", "duplicates", "small_selection", "class_check"):
        assert review.CHECKS[code][0]


def test_decoy_classes_are_not_reviewed_and_the_real_class_is():
    """A HeteroRefine's decoy classes (references "decoy": phase-randomised junk maps) are not results: their
    mask_correlates warnings flagged every HeteroRefine with decoys on four of five auto-chain sets, on correct final
    maps. They stay among the warnings but are no review reason; the real class's still is, and so is a class of any
    other job type or of a HeteroRefine without decoys."""
    from celeris import fscset
    w = fscset.set_warnings(dict(resolution_tight_a=15.49, resolution_corrected_a=22.79))[0]
    rows = [dict(cls=1, reference="007_refine3d_C1_on004", decoy=False, particles=14672),
            dict(cls=2, reference="decoy (30 A)", decoy=True, particles=9669),
            dict(cls=3, reference="decoy (30 A)", decoy=True, particles=9560)]
    warns = [f"class 2: {w}", f"class 3: {w}"]
    summ = dict(class_table=rows, warnings=warns)
    assert review.reasons("HeteroRefine", summ) == [] and review.with_review("HeteroRefine", summ)["warnings"] == warns
    assert review.decoy_classes("HeteroRefine", summ) == {"Class 2", "Class 3"}
    rs = review.reasons("HeteroRefine", dict(summ, warnings=warns + [f"class 1: {w}"]))
    assert [(r["code"], r["about"]) for r in rs] == [("mask_correlates", "Class 1")]
    # jobs made before the table's decoy key: by the reference's name
    old = dict(class_table=[{k: v for k, v in r.items() if k != "decoy"} for r in rows], warnings=warns)
    assert review.reasons("HeteroRefine", old) == []
    # a HeteroRefine of maps only, and another job type: every class reviewed
    plain = dict(class_table=[dict(r, decoy=False, reference=f"00{r['cls']}_refine3d") for r in rows], warnings=warns)
    assert [r["about"] for r in review.reasons("HeteroRefine", plain)] == ["Class 2", "Class 3"]
    assert [r["about"] for r in review.reasons("Class3D", old)] == ["Class 2", "Class 3"]
    from celeris import jobs_hetero                     # (a run's class table marks them: no GPU run here)
    assert 'decoy=str(s.references[k]) == "decoy"' in inspect.getsource(jobs_hetero.run_hetero_refine)
    # only mask_correlates is left out for a decoy: its directional-FSC (and every other) reason stays
    aniso = ("class 2: the map may be wrong - its resolution differs 3.1 x between directions (9.0 A along the worst "
             "direction vs 2.9 A along the best)")
    assert review.CHECKS["anisotropy"][0] in aniso
    rs = review.reasons("HeteroRefine", dict(summ, warnings=warns + [aniso, f"class 2: {UNSIZED}"]))
    assert [(r["code"], r["about"]) for r in rs] == [("anisotropy", "Class 2"), ("anisotropy_unsized", "Class 2")]
    # an explicit decoy false wins over the reference's name
    assert review.decoy_classes("HeteroRefine", dict(class_table=[dict(rows[1], decoy=False)])) == set()


def test_decoy_rule_applies_when_a_review_is_computed(tmp_path, monkeypatch):
    """A HeteroRefine finished before the decoy rule keeps its stored review (the page, the job list and the gate read
    it): flagged until its summary is written again - then computed with the rule - or marked as checked."""
    from celeris import fscset
    prj = Project(str(tmp_path / "prj"))
    w = fscset.set_warnings(dict(resolution_tight_a=15.49, resolution_corrected_a=22.79))[0]
    summ = dict(resolution_a=7.6, class_table=[dict(cls=1, reference="007_refine3d", particles=100),
                                               dict(cls=2, reference="decoy (30 A)", particles=90)],
                warnings=[f"class 2: {w}"])
    j = prj.new_job("HeteroRefine", dict(sym="C1"), [], "old")
    monkeypatch.setattr(review, "DECOY_SKIP", ())       # as the code it finished with
    prj.set_status(j, "finished", dict(summ))
    monkeypatch.undo()
    st = review.state(prj, j)
    assert st["needs_review"] and [r["about"] for r in st["reasons"]] == ["Class 2"]      # what an old job shows
    j = prj.job(j.id)
    prj.write_summary(j, prj.summary_of(j))             # any rewrite of its summary: the rule applies
    st = review.state(prj, j)
    assert not st["needs_review"] and not st["reasons"]
    assert prj.summary_of(j)["warnings"] == [f"class 2: {w}"]                       # the warning itself stays
    k = prj.new_job("HeteroRefine", dict(sym="C1"), [], "new")
    prj.set_status(k, "finished", dict(summ))             # a job finishing now: no reason from its decoy
    assert not review.state(prj, k)["needs_review"]


UNSIZED = ("the map may be wrong - its directions disagree: the cones' FSC is 12.3 x as spread as noise alone makes "
           "it, more than preferred views alone give, although the cones are too sparse to size the anisotropy. Check "
           "the map against the 2D class averages or a known structure before reporting its resolution")


def _tight():
    from celeris import fscset
    return fscset.set_warnings(dict(resolution_tight_a=9.71, resolution_corrected_a=17.4))[0]


def _fallback():
    from celeris import project
    return project.FSC_FALLBACK_WARNING + " (1 computed) - latest: mask too tight"


@pytest.mark.parametrize("which, code", [("tight", "mask_correlates"), ("unsized", "anisotropy_unsized"),
                                         ("fallback", None)])
def test_new_reasons_hold_as_the_others_and_the_fallback_does_not(tmp_path, which, code):
    """mask_correlates / anisotropy_unsized: the finished job is flagged (summary review), a job queued on it is held
    with the reason's sentence on its card, as for every other reason; the masked FSC falling back keeps its warning in
    the summary and holds nothing."""
    w = dict(tight=_tight, unsized=lambda: UNSIZED, fallback=_fallback)[which]()
    prj = _gate(Project(str(tmp_path / "p")))
    r = _refine(prj, [w])
    nxt = _after(prj, r)
    summ = prj.summary_of(r)
    assert summ["warnings"] == [w]
    if code is None:
        assert "review" not in summ and not review.needs_review(prj, r)
        assert scheduler.next_job(prj).id == nxt.id and "review_hold" not in prj.summary_of(nxt)
        return
    assert [x["code"] for x in summ["review"]["reasons"]] == [code]
    assert scheduler.next_job(prj) is None
    hold = prj.summary_of(nxt)["review_hold"]
    assert hold.startswith(f"Held until you review {r.name}: ") and summ["review"]["reasons"][0]["text"][:40] in hold


def test_missing_fsc_or_anisotropy_data_trips_nothing():
    """A summary without the FSC set's resolutions, the directional FSC or any warnings (an older job, a job that wrote
    none) loads and trips nothing."""
    from celeris import fscset
    assert not fscset.set_warnings({}) and not fscset.set_warnings(dict(resolution_tight_a=3.0))
    assert not fscset.set_warnings(dict(resolution_tight_a=None, resolution_corrected_a=4.0))
    for summ in ({}, dict(resolution_a=4.0), dict(warnings=None), dict(warnings=[]), dict(directional_fsc=None)):
        assert review.reasons("Refine3D", summ) == [] and "review" not in review.with_review("Refine3D", summ)


def test_narrow_views_from_angular_stats():
    """The views check on poses of one view family (diagnostics.angular_stats): flagged, its numbers in the reason."""
    import torch
    from celeris import diagnostics
    A = torch.eye(3).repeat(500, 1, 1)
    st = diagnostics.angular_stats(A, "C1")
    rs = review.reasons("Refine3D", dict(warnings=st["warnings"]))
    assert [r["code"] for r in rs] == ["views_narrow"]
    assert "% of the particles lie in the busiest 10 %" in rs[0]["text"] and rs[0]["text"].count(".") <= 2


# ------------------------------------------------------------------------------------------- finished: needs review
def test_a_tripped_check_flags_the_finished_job(tmp_path):
    prj = Project(str(tmp_path / "p"))
    ok = _refine(prj, ["uneven Fourier sampling (SCF 0.40, 2.0% of directions almost empty): ..."], label="ok")
    assert "review" not in prj.summary_of(ok) and not review.needs_review(prj, ok)
    bad = _refine(prj, [VIEWS, "class 2: " + jobs_anisotropy()], label="bad")
    rv = prj.summary_of(bad)["review"]
    assert rv["needs_review"] and [r["code"] for r in rv["reasons"]] == ["views_narrow", "anisotropy"]
    assert rv["reasons"][0]["text"].startswith("99 % of the particles") and "choose 2D classes" in rv["reasons"][0]["text"]
    assert rv["reasons"][1]["text"].startswith("Class 2: The resolution differs 3.1 x") and rv["reasons"][1]["about"] == "Class 2"
    assert all(r["detail"] for r in rv["reasons"])
    assert review.needs_review(prj, bad)
    # a half-set record that is compromised
    comp = dict(status="compromised", summary="The two half maps are one map.",
                reasons=[dict(code="same_half_maps", status="compromised", text="The two half maps are one map.")])
    c = _refine(prj, [comp["summary"]], validation=comp, label="comp")
    rs = prj.summary_of(c)["review"]["reasons"]
    assert [r["code"] for r in rs] == ["half_sets"] and "not independent (the two half maps are one map)" in rs[0]["text"]
    # a warning added later (autoselect.add_warning on a finished Select): the state follows
    from celeris.autoselect import add_warning, small_selection_message
    sel = prj.new_job("Select", dict(source=ok.id, classes=[1]), [ok], "sel")
    prj.set_status(sel, "finished", dict(particles=10))
    assert not review.needs_review(prj, sel)
    add_warning(prj, sel, small_selection_message(10, 1000, "the blob Pick"))
    assert [r["code"] for r in prj.summary_of(sel)["review"]["reasons"]] == ["small_selection"]
    # the job page / API state and the checks list
    st = review.state(prj, bad)
    assert st["needs_review"] and not st["accepted"] and not st["project_gate"]       # (off by default)
    from celeris.jobdata import checks
    assert checks(prj.job(bad.id), prj.summary_of(bad))[0]["source"] == "review"


def jobs_anisotropy():
    return ("anisotropic resolution: the map may be wrong - its resolution differs 3.1 x between directions. Preferred "
            "views do this (9.0 A along the worst vs 2.9 A along the best)")


# ------------------------------------------------------------------------------------------- the gate
def test_next_holds_a_dependent_until_used_anyway(tmp_path):
    prj = _gate(Project(str(tmp_path / "p")))
    bad = _refine(prj, [VIEWS])
    nxt = _after(prj, bad)
    assert scheduler.next_job(prj) is None                        # held, never failed
    j = prj.job(nxt.id)
    assert j.status == "queued" and prj.summary_of(j)["review_hold"].startswith(f"Held until you review {bad.name}")
    assert review.state(prj, j)["held"]
    review.use_anyway(prj, bad)                                   # one click on the flagged result
    e = audit.entries(prj, action="review.accepted")
    assert len(e) == 1 and e[0]["details"]["codes"] == ["views_narrow:"]
    assert scheduler.next_job(prj).id == nxt.id
    assert "review_hold" not in prj.summary_of(nxt)
    assert review.state(prj, bad)["accepted"] and not review.needs_review(prj, bad)
    # nothing about the flagged result changed but the acceptance
    assert prj.summary_of(bad)["review"]["needs_review"] and prj.job(bad.id).status == "finished"


def test_a_run_again_and_a_new_reason_need_review_again(tmp_path):
    prj = Project(str(tmp_path / "p"))
    bad = _refine(prj, [VIEWS])
    review.accept(prj, bad)
    s = prj.summary_of(bad)
    prj.write_summary(prj.job(bad.id), dict(s, warnings=s["warnings"] + [jobs_anisotropy()]))
    assert review.needs_review(prj, bad)                          # accepted for the views, not for this
    review.accept(prj, bad)
    prj.set_status(prj.job(bad.id), "running")
    assert not prj.job(bad.id).params.get("review_accepted")      # a new run: a new result to review
    with pytest.raises(ValueError, match="does not need review"):
        review.accept(prj, _refine(prj, [], label="fine"))


def test_run_anyway_on_the_held_job(tmp_path):
    prj = _gate(Project(str(tmp_path / "p")))
    bad = _refine(prj, [VIEWS])
    nxt = _after(prj, bad)
    assert scheduler.next_job(prj) is None
    review.use_anyway(prj, nxt)                                   # on the held job: its own gate off
    assert prj.job(nxt.id).params["review_gate"] is False
    e = audit.entries(prj, action="review.overridden")
    assert len(e) == 1 and e[0]["details"]["gate"] == "off" and e[0]["details"]["held_on"] == [bad.id]
    assert scheduler.next_job(prj).id == nxt.id
    assert review.needs_review(prj, bad)                          # the result is still flagged


def test_project_setting_turns_the_gate_on_and_off(tmp_path):
    prj = Project(str(tmp_path / "p"))
    bad = _refine(prj, [VIEWS])
    nxt = _after(prj, bad)
    assert not review.project_gate(prj)                           # (off by default)
    review.set_gate(prj, True)
    assert review.project_gate(prj) and scheduler.next_job(prj) is None
    review.set_gate(prj, False)
    assert not review.project_gate(prj)
    assert scheduler.next_job(prj).id == nxt.id and "review_hold" not in prj.summary_of(nxt)
    assert [e["details"]["gate"] for e in audit.entries(prj, action="review.gate_changed")] == ["on", "off"]


def test_a_workflow_holds_its_jobs(tmp_path, monkeypatch):
    """A workflow applied on a flagged result: its jobs are queued as always; the first waits for the review, the
    ones after it wait for it."""
    from celeris import jobworkflows as wf
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))          # (~ on Windows)
    for k in ("CELERIS_WORKFLOWS", "CELERIS_CONFIG_DIR"):
        monkeypatch.delenv(k, raising=False)
    prj = _gate(Project(str(tmp_path / "p")))
    bad = _refine(prj, [VIEWS])
    raw = dict(name="sharpen it", version=1, slots=[dict(name="refine")],
               jobs=[dict(key="sharpen", type="Sharpen", inputs=dict(refine=dict(slot="refine")))])
    try:
        wf.save(raw, "sharpen it", scope="project", project=prj)
        r = wf.apply(prj, "sharpen it", {"refine": bad.id})
    except ValueError as e:                                       # (Sharpen refusing a refinement without files)
        pytest.skip(f"workflow could not be applied here: {e}")
    sh = prj.job(r["jobs"][0]["name"])
    assert sh.status == "queued" and scheduler.next_job(prj) is None
    assert "Held until you review" in prj.summary_of(sh)["review_hold"]


def test_api_and_webapp(tmp_path):
    """JobResult.review / use_anyway / wait() and the dashboard's routes."""
    from fastapi.testclient import TestClient
    import celeris as cel
    from celeris import api, webapp
    prj = Project(str(tmp_path / "p"))
    bad = _refine(prj, [VIEWS])
    nxt = _after(prj, bad)
    c = cel.open(prj.root)
    assert c.job(bad.id).review["needs_review"] and not c.review_gate
    c.review_gate = True
    assert c.review_gate
    with pytest.raises(api.JobWaiting, match="Held until you review"):
        c.job(nxt.id).wait(drive=False, timeout=5)
    assert scheduler.next_job(prj) is None                        # (the queue's pass notes why it is held)
    tc = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root),
                    headers={"x-celeris-project": prj.root})
    page = tc.get("/api/project/job", params=dict(job=bad.name)).json()
    assert page["review"]["needs_review"] and page["summary"]["review"]["reasons"], page
    rows = {r["name"]: r for r in tc.get("/api/project").json()["jobs"]}
    assert rows[bad.name]["review"]["needs"] and rows[nxt.name]["summary"]["review_hold"]
    assert rows[nxt.name]["review"]["held"]
    r = tc.post("/api/project/review", json=dict(job=nxt.name, action="gate_off"))
    assert r.status_code == 200 and r.json()["gate"] is False, r.text
    prj.set_status(prj.job(nxt.id), "cancelled")                  # (never started by the test dashboard's queue)
    r = tc.post("/api/project/review", json=dict(job=bad.name, action="use_anyway"))
    assert r.status_code == 200 and r.json()["accepted"], r.text
    assert tc.post("/api/project/review", json=dict(job=bad.name, action="nonsense")).status_code == 400
    r = tc.post("/api/project/review/gate", json=dict(on=False))
    assert r.status_code == 200 and r.json() == dict(review_gate=False) and not c.review_gate


# ------------------------------------------------------------------------------------------- Live
def _live(tmp_path, parts=(3, 3, 3, 111), gate=True):
    """A Live session whose 2D round keeps few particles by the resolution rule: 9 of 120 (a small selection). gate:
    the project's review gate on (the pauses) or off (the default: warnings)."""
    from celeris import livesession as L
    from test_live_control import _finished_round, _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    if gate:
        review.set_gate(p, True)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=10.0))
    L.set_stage(p, "abinitio", state="running", options=dict(min_particles=5, min_final=5))
    L.set_stage(p, "refine", state="running", options=dict(continuous=False, min_particles=5, min_final=5))
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    _finished_round(p, c2, res=(8.0, 8.0, 8.0, 30.0), parts=parts)
    return p, c2


def _types(p, typ):
    return [int(i) for i in p.jobs(typ)["id"]]


def test_live_pauses_the_3d_branch_on_a_weak_selection(tmp_path):
    from celeris import livereview, livesession as L
    p, c2 = _live(tmp_path)
    did = L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert review.needs_review(p, sel), did
    d = L.load(p)
    assert d["stages"]["abinitio"]["state"] == "paused" and d["stages"]["refine"]["state"] == "paused"
    assert all(d["stages"][k]["state"] == "running" for k in ("motion", "pick", "extract", "class2d", "select"))
    assert d["review"]["hold"]["kind"] == "selection" and d["review"]["hold"]["job"] == sel.id
    assert [t for t in did if t.startswith("Review: ") and "Ab initio and refine are paused" in t], did
    assert not _types(p, "InitialModel")
    rows = {s["stage"]: s for s in L.status(p)["stages"]}
    assert rows["abinitio"]["stall"] and "needs review" in rows["abinitio"]["stall"]
    assert L.status(p)["review"]["hold"]["reasons"][0]["code"] == "small_selection"
    L.tick(p)
    assert not _types(p, "InitialModel")                           # stays paused
    livereview.answer(p, "continue")                               # continue anyway: recorded, the branch goes on
    assert audit.entries(p, action="review.accepted") and review.state(p, sel)["accepted"]
    did = L.tick(p)
    assert _types(p, "InitialModel") and L.load(p)["stages"]["abinitio"]["state"] == "running", did


def test_live_unattended_retries_with_auto_once_then_pauses(tmp_path, monkeypatch):
    from celeris import autoselect, livereview, livesession as L
    p, c2 = _live(tmp_path)
    livereview.answer(p, "unattended", on=True)
    picks = iter([[1, 2, 3, 4], [1]])                              # the automatic rule's choices, in turn
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job, **kw: dict(classes=next(picks), warnings=[]))
    did = L.tick(p)                                                # small selection: retried with auto, unattended
    d = L.load(p)
    assert d["stages"]["select"]["options"]["rule"] == "auto" and d["review"]["auto_retried"], did
    assert d["review"]["hold"]["kind"] == "retry" and d["stages"]["abinitio"]["state"] == "paused"
    assert [t for t in did if "unattended: the class selection is made again with the automatic rule" in t], did
    did = L.tick(p)                                                # the new selection: all 4 classes, not weak
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.params["classes"] == [1, 2, 3, 4] and not review.needs_review(p, sel), did
    ab = _types(p, "InitialModel")
    assert ab and p.job(ab[0]).params.get("select") == sel.id, did
    assert L.load(p)["stages"]["abinitio"]["state"] == "running" and not L.load(p)["review"]["hold"]
    # a later weak selection: no second automatic retry - it pauses
    with L._locked(p):
        d = L.load(p)
        d["stages"]["select"]["redo"] = True
        L.save(p, d)
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job, **kw: dict(classes=[1], warnings=[]))
    L.tick(p)
    d = L.load(p)
    assert d["review"]["hold"]["kind"] == "selection" and d["stages"]["refine"]["state"] == "paused"


def test_live_retry_and_threshold_answers(tmp_path):
    from celeris import livereview, livesession as L
    p, c2 = _live(tmp_path)
    L.tick(p)
    first = L.load(p)["stages"]["select"]["job"]
    livereview.answer(p, "threshold", max_res_a=40.0)
    d = L.load(p)
    assert d["stages"]["select"]["options"]["max_res_a"] == 40.0 and d["review"]["hold"]["kind"] == "retry"
    L.tick(p)
    d = L.load(p)
    sel = p.job(d["stages"]["select"]["job"])
    assert sel.id != first and sel.params["classes"] == [1, 2, 3, 4] and not d["review"]["hold"]
    assert _types(p, "InitialModel")
    with pytest.raises(ValueError, match="nothing in the session waits"):
        livereview.answer(p, "continue")


def test_live_pauses_on_a_flagged_initial_model_and_makes_it_again(tmp_path, monkeypatch):
    """A flagged ab initio map: refine is not started, the branch pauses; retry with auto makes a new selection and a
    new InitialModel from it (the flagged one stays as it was)."""
    from celeris import autoselect, livereview, livesession as L
    p, c2 = _live(tmp_path, parts=(30, 30, 30, 30))
    L.tick(p)
    ab = p.job(L.load(p)["stages"]["abinitio"]["job"])
    assert ab.type == "InitialModel"
    p.set_status(ab, "finished", dict(resolution_a=12.0, warnings=[VIEWS]))
    did = L.tick(p)
    d = L.load(p)
    assert d["review"]["hold"]["kind"] == "map" and d["review"]["hold"]["job"] == ab.id, did
    assert d["stages"]["refine"]["state"] == "paused" and not _types(p, "Refine3D")
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job, **kw: dict(classes=[1, 2, 3], warnings=[]))
    livereview.answer(p, "retry_auto")
    assert L.load(p)["stages"]["abinitio"]["job"] is None
    did = L.tick(p)
    d = L.load(p)
    new = p.job(d["stages"]["abinitio"]["job"])
    assert new.id != ab.id and p.job(new.params["select"]).params["classes"] == [1, 2, 3], did
    assert d["stages"]["abinitio"]["state"] == "running" and not d["review"]["hold"]
    assert review.needs_review(p, ab) and p.summary_of(ab)["warnings"] == [VIEWS]


@pytest.mark.parametrize("which, code", [("tight", "mask_correlates"), ("unsized", "anisotropy_unsized"),
                                         ("fallback", None)])
def test_live_pauses_on_the_new_reasons_not_on_the_fallback(tmp_path, which, code):
    """An InitialModel finished with a mask_correlates / anisotropy_unsized warning pauses Live's 3D branch with that
    reason, as the other reasons do; one with the masked-FSC fallback warning alone does not."""
    from celeris import livesession as L
    w = dict(tight=_tight, unsized=lambda: UNSIZED, fallback=_fallback)[which]()
    p, c2 = _live(tmp_path, parts=(30, 30, 30, 30))
    L.tick(p)
    ab = p.job(L.load(p)["stages"]["abinitio"]["job"])
    p.set_status(ab, "finished", dict(resolution_a=12.0, warnings=[w]))
    did = L.tick(p)
    d = L.load(p)
    if code is None:
        assert not d["review"]["hold"] and d["stages"]["refine"]["state"] != "paused", did
        assert p.summary_of(ab)["warnings"] == [w]
        return
    assert d["review"]["hold"]["kind"] == "map" and d["review"]["hold"]["job"] == ab.id, did
    assert [r["code"] for r in d["review"]["hold"]["reasons"]] == [code]
    assert d["stages"]["refine"]["state"] == "paused" and not _types(p, "Refine3D")


# ------------------------------------------------------------------------------------------- fixes
def test_the_hold_note_follows_the_summary_as_it_is(tmp_path):
    """The held job's note is compared with its summary each pass (no memory of earlier ones): a summary written again
    by another process, or a job cancelled and queued again, gets its note back."""
    prj = _gate(Project(str(tmp_path / "p")))
    bad = _refine(prj, [VIEWS])
    nxt = _after(prj, bad)
    assert scheduler.next_job(prj) is None and prj.summary_of(nxt).get("review_hold")
    prj.write_summary(prj.job(nxt.id), {})                        # (another process: without the note)
    assert scheduler.next_job(prj) is None and prj.summary_of(nxt).get("review_hold")
    prj.set_status(prj.job(nxt.id), "cancelled", {})
    prj.set_status(prj.job(nxt.id), "queued", {})
    assert scheduler.next_job(prj) is None and prj.summary_of(nxt).get("review_hold")


def test_wait_raises_for_a_hold_further_up(tmp_path):
    """A flagged -> B held -> C queued on B: wait(C) raises JobWaiting naming the flagged job, never waits for ever."""
    import celeris as cel
    from celeris import api
    prj = Project(str(tmp_path / "p"))
    _gate(prj)
    a = _refine(prj, [VIEWS])
    b = _after(prj, a)
    c = prj.new_job("MaskCreate", dict(map=b.id), [b], "c")
    prj.set_status(c, "queued")
    with pytest.raises(api.JobWaiting, match=f"{b.name}, which this job needs, is held until you review {a.name}") as e:
        cel.open(prj.root).job(c.id).wait(drive=False, timeout=5)
    assert e.value.waiting_on.id == a.id


def test_a_small_selection_finishes_flagged(tmp_path):
    """The small-selection warning is in the summary the Select finishes with (no later write a dependent could start
    before), and names the rule used."""
    from celeris import livesession as L
    p, c2 = _live(tmp_path, gate=False)
    L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    rv = p.summary_of(sel)["review"]
    assert rv["reasons"][0]["text"].startswith("The selection by the resolution rule keeps 7.5 %"), rv
    assert not [e for e in audit.entries(p, job=sel, action="job.summary_changed") if "review" in e["details"]["keys"]]
    # select_classes itself (a Select of mode auto passes its warnings so)
    from celeris.autoselect import small_selection_message
    from celeris.jobs import select_classes
    w = small_selection_message(9, 120, "the blob Pick", "automatic rule")
    s2 = select_classes(p, c2, [1], warnings=[w])
    assert review.needs_review(p, s2)
    assert not [e for e in audit.entries(p, job=s2, action="job.summary_changed") if "review" in e["details"]["keys"]]


def test_review_params_survive_a_stale_whole_params_write(tmp_path):
    prj = Project(str(tmp_path / "p"))
    bad = _refine(prj, [VIEWS])
    nxt = _after(prj, bad)
    stale = prj.job(nxt.id)
    review.override(prj, nxt)                                     # Run anyway, beside ...
    prj.update_params(stale, label_note="x")                      # ... a write from an older read of the job
    assert prj.job(nxt.id).params["review_gate"] is False


def test_live_unattended_retry_is_once_per_session(tmp_path):
    """auto_retried resets when a session starts (every stage stopped before), not on a stage started mid-session."""
    from celeris import livesession as L
    p, c2 = _live(tmp_path)
    with L._locked(p):
        d = L.load(p)
        d["review"]["auto_retried"] = True
        L.save(p, d)
    L.set_stage(p, "refine", state="stopped")
    L.set_stage(p, "refine", state="running")                      # mid-session: other stages run
    assert L.load(p)["review"]["auto_retried"]
    for k in L.STAGES:
        L.set_stage(p, k, state="stopped")
    L.set_stage(p, "import", state="running")                      # a new session
    assert not L.load(p)["review"]["auto_retried"]


# ------------------------------------------------------------------------------------------- default: warnings only
def test_by_default_a_flag_holds_nothing_and_stays_visible(tmp_path, monkeypatch):
    """The project's gate is off unless project.json says true: the queue (scheduler.next_job, api._drive) starts a job
    made from a flagged result, wait() raises no JobWaiting for it, and the flag stays on the result - its summary,
    review.state, JobResult.review, the job page and the job list's badge."""
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    import celeris as cel
    from celeris import webapp
    prj = Project(str(tmp_path / "p"))
    bad = _refine(prj, [VIEWS])
    nxt = _after(prj, bad)
    assert not review.project_gate(prj) and review.hold(prj, nxt) is None
    assert scheduler.next_job(prj).id == nxt.id and "review_hold" not in prj.summary_of(nxt)
    c = cel.open(prj.root)
    assert c.job(nxt.id)._held_for_review() is None
    with pytest.raises(TimeoutError):                             # (it waits for its run; nothing to review first)
        c.job(nxt.id).wait(drive=False, timeout=0.5, poll=0.1, log=False)
    st = c.job(bad.id).review
    assert st["needs_review"] and st["flagged"] and not st["project_gate"] and not st["held"]
    assert [r["code"] for r in st["reasons"]] == ["views_narrow"]
    started = []
    monkeypatch.setattr(scheduler, "start", lambda store, jid, **kw: started.append(jid) or SimpleNamespace(pid=0))
    assert [j.id for j in c._drive(prj.job(nxt.id))] == [nxt.id] and started == [nxt.id]
    tc = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root),
                    headers={"x-celeris-project": prj.root})
    page = tc.get("/api/project/job", params=dict(job=bad.name)).json()
    assert page["review"]["needs_review"] and page["review"]["project_gate"] is False, page["review"]
    assert page["summary"]["review"]["reasons"][0]["code"] == "views_narrow"
    rows = {r["name"]: r for r in tc.get("/api/project").json()["jobs"]}
    assert rows[bad.name]["review"]["needs"]
    # Mark as checked: the badge goes, recorded
    review.use_anyway(prj, bad)
    assert not review.needs_review(prj, bad) and audit.entries(prj, action="review.accepted")


def test_an_old_project_without_the_key_and_one_with_false_hold_nothing(tmp_path):
    """project.json without review_gate (every project before the change), with false, or unreadable: off; only an
    explicit true turns it on."""
    import json
    import os
    prj = Project(str(tmp_path / "p"))
    path = os.path.join(prj.root, "project.json")
    for value, on in ((None, False), (False, False), (True, True), ("yes", False)):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        d.pop("review_gate", None)
        if value is not None:
            d["review_gate"] = value
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f)
        assert review.project_gate(prj) is on, value


def test_live_goes_on_past_a_weak_selection_by_default(tmp_path, monkeypatch):
    """Gate off (the default): the flagged selection is a warning - on the Live page and the select stage's card, once
    in the events - and ab initio starts from it; unattended takes no automatic retry on a flag."""
    from celeris import autoselect, livereview, livesession as L
    p, c2 = _live(tmp_path, gate=False)
    livereview.answer(p, "unattended", on=True)
    monkeypatch.setattr(autoselect, "auto_classes", lambda project, job, **kw: pytest.fail("no automatic retry on a flag"))
    did = L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert review.needs_review(p, sel), did
    L.tick(p)
    d = L.load(p)
    assert not d["review"]["hold"] and not d["review"]["auto_retried"]
    assert d["stages"]["select"]["options"]["rule"] == "resolution"
    assert all(d["stages"][k]["state"] == "running" for k in ("abinitio", "refine")), d["stages"]["abinitio"]
    assert _types(p, "InitialModel") and p.job(_types(p, "InitialModel")[0]).params.get("select") == sel.id
    assert [f["job"] for f in d["review"]["flags"]] == [sel.id] and d["review"]["flags"][0]["stage"] == "select"
    st = L.status(p)
    rows = {s["stage"]: s for s in st["stages"]}
    assert "may be wrong" in rows["select"]["flag"]["text"] and rows["select"]["flag"]["reasons"]
    assert not rows["abinitio"].get("stall") and st["review"]["gate"] is False and st["review"]["flags"]
    ev = [e["text"] for e in d["events"] if "a warning: the session goes on" in e["text"]]
    assert len(ev) == 1, ev                                        # (once, not every tick)
    L.tick(p)
    assert len([e for e in L.load(p)["events"] if "a warning: the session goes on" in e["text"]]) == 1
    with pytest.raises(ValueError, match="nothing in the session waits"):
        livereview.answer(p, "continue")


def test_live_goes_on_past_a_flagged_initial_model_by_default(tmp_path):
    """Gate off: a flagged ab initio map does not pause refine, and its flag is on the ab initio card."""
    from celeris import livesession as L
    p, c2 = _live(tmp_path, parts=(30, 30, 30, 30), gate=False)
    L.tick(p)
    ab = p.job(L.load(p)["stages"]["abinitio"]["job"])
    p.set_status(ab, "finished", dict(resolution_a=12.0, warnings=[VIEWS]))
    did = L.tick(p)
    d = L.load(p)
    assert not d["review"]["hold"] and d["stages"]["refine"]["state"] == "running", did
    assert not d["stages"]["refine"].get("review_paused") and not [t for t in did if "paused" in t], did
    assert [f["stage"] for f in d["review"]["flags"]] == ["abinitio"]
    rows = {s["stage"]: s for s in L.status(p)["stages"]}
    assert rows["abinitio"]["flag"]["job"] == ab.name and "may be wrong" in rows["abinitio"]["flag"]["text"]


def test_live_hold_released_when_the_gate_is_turned_off(tmp_path):
    """A pause made while the gate was on ends at the next tick once the gate is off; the flag stays a warning."""
    from celeris import livesession as L
    p, c2 = _live(tmp_path)
    L.tick(p)
    assert L.load(p)["review"]["hold"] and L.load(p)["stages"]["abinitio"]["state"] == "paused"
    review.set_gate(p, False)
    did = L.tick(p)
    d = L.load(p)
    assert not d["review"]["hold"] and d["stages"]["abinitio"]["state"] == "running", did
    assert [t for t in did if "review gate is off" in t] and d["review"]["flags"]
    L.tick(p)
    assert _types(p, "InitialModel")
