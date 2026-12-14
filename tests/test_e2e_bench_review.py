# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/e2e_bench.py and the review gate (review.py, on in the project: off by default): a job held because its input
needs review is recorded and passed with Mark as checked (review.use_anyway), so a benchmark chain still reaches a map
to score (EMPIAR panel re-run: the InitialModel of EMPIAR-10444 was flagged, its Refine3D held, and the harness ended
the arm without a map). Other waits stay waits. With the gate off (the default) nothing is held and the flag is still
in the job's record. CPU only.

    CELERIS_DEVICE=cpu pytest -q tests/test_e2e_bench_review.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import e2e_bench as eb  # noqa: E402

from celeris import review, scheduler  # noqa: E402

UNSIZED = ("the map may be wrong - its directions disagree: the cones' FSC is 14.6 x as spread as noise alone makes "
           "it, more than preferred views alone give, although the cones are too sparse to size the anisotropy. Check "
           "the map against the 2D class averages or a known structure before reporting its resolution")


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setattr(eb, "environment", lambda: {})
    return eb.Bench(dict(name="t"), str(tmp_path / "p"), str(tmp_path / "out.json"))


def _flagged_and_held(b):
    prj = b.store
    review.set_gate(prj, True)                                   # (holds only with the project's gate on: off by default)
    im = prj.new_job("InitialModel", dict(sym="C8"), [], "im")
    prj.set_status(im, "finished", dict(resolution_a=6.0, warnings=[UNSIZED]))
    rf = prj.new_job("Refine3D", dict(sym="C8"), [prj.job(im.id)], "rf")
    prj.set_status(rf, "queued")
    return prj.job(im.id), prj.job(rf.id)


def test_held_job_is_recorded_and_passed(bench):
    im, rf = _flagged_and_held(bench)
    assert review.needs_review(bench.store, im) and scheduler.next_job(bench.store) is None
    r = bench.cel.JobResult(bench.prj, rf.id)
    held = r._held_for_review()
    assert held is not None and held[0].id == im.id
    e = bench.cel.JobWaiting(r, *held)
    assert bench.pass_review_gate("refine3d_rule", r, e)
    assert not review.needs_review(bench.store, im) and review.hold(bench.store, bench.store.job(rf.id)) is None
    h = bench.res["review_holds"]
    assert len(h) == 1 and h[0]["flagged_job"] == im.id and h[0]["codes"] == ["anisotropy_unsized"]
    assert bench.res["interventions"][-1]["kind"] == "review"
    assert not bench.pass_review_gate("refine3d_rule", r, e)        # (each flagged job once)
    assert bench.job_record(r, "x", 0.0)["status"] == "queued"
    assert bench.job_record(bench.cel.JobResult(bench.prj, im.id), "x", 0.0)["review"] == ["anisotropy_unsized"]


def test_other_waits_and_stop_setting_are_not_passed(bench):
    prj = bench.store
    sel = prj.new_job("Select", dict(), [], "sel")
    prj.set_status(sel, "waiting", dict(waiting="choose the classes"))
    r = bench.cel.JobResult(bench.prj, sel.id)
    assert not bench.pass_review_gate("select", r, bench.cel.JobWaiting(r, r, "choose the classes"))
    im, rf = _flagged_and_held(bench)
    bench.cfg["review_gate"] = "stop"
    r2 = bench.cel.JobResult(bench.prj, rf.id)
    assert not bench.pass_review_gate("refine3d_rule", r2, bench.cel.JobWaiting(r2, *r2._held_for_review()))
    assert review.needs_review(prj, im) and not bench.res.get("review_holds")


def test_gate_off_by_default_nothing_held_flag_recorded(bench):
    prj = bench.store
    im = prj.new_job("InitialModel", dict(sym="C8"), [], "im")
    prj.set_status(im, "finished", dict(resolution_a=6.0, warnings=[UNSIZED]))
    rf = prj.new_job("Refine3D", dict(sym="C8"), [prj.job(im.id)], "rf")
    prj.set_status(rf, "queued")
    assert not review.project_gate(prj) and scheduler.next_job(prj).id == rf.id
    assert bench.cel.JobResult(bench.prj, rf.id)._held_for_review() is None
    assert bench.job_record(bench.cel.JobResult(bench.prj, im.id), "x", 0.0)["review"] == ["anisotropy_unsized"]
