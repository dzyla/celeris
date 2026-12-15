# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A stopped / failed job made by an older version with a job type or setting this version does not have (a removed
job type, InitialModel seeds joint, Modes3D with another method or on subtomogram particles): Restart / Run again
refuse it with make's refusal before anything is cleared - its last run stays where it is, nothing is queued.

    CELERIS_DEVICE=cpu pytest -q tests/test_retired_rerun.py
"""
import os

import pytest

from celeris import jobs, scheduler
from celeris.jobs_initial import SEEDS_JOINT
from celeris.modes import EARLIER_REFUSAL
from celeris.project import Project

TOMO = "Modes3D on subtomogram particles is not available in this version"


def _ended(prj, type_, params, inputs=(), retype=None):
    """A failed job record with a file of its last run (retype: the type written into the catalog afterwards, as a
    project made by an older version holds it)."""
    j = prj.new_job(type_, dict(params), list(inputs), "old")
    if retype:
        with prj._db() as c:
            c.execute("UPDATE jobs SET type=? WHERE id=?", (retype, j.id))
    j = prj.job(j.id)
    os.makedirs(j.path, exist_ok=True)
    with open(os.path.join(j.path, "result.txt"), "w") as f:
        f.write("kept")
    prj.set_status(j, "failed", dict(error="RuntimeError: stopped"))
    return prj.job(j.id)


def _cases(prj):
    tomo = prj.new_job("TomoRefine3D", {}, [], "t")
    return [
        (_ended(prj, "Refine3D", {}, retype="Manifold3D"), "the Manifold3D job type is not available in this version"),
        (_ended(prj, "InitialModel", dict(n_models=2, seeds="joint")), SEEDS_JOINT),
        (_ended(prj, "Modes3D", dict(method="ppca")), "method 'ppca' is not available: method covariance"),
        (_ended(prj, "Modes3D", dict(method="covariance", particles=tomo.id), [tomo]), TOMO),
        (_ended(prj, "Modes3D", {}), EARLIER_REFUSAL),          # (made before `method`: an earlier method)
        (_ended(prj, "Modes3D", dict(method="ppca", settings_version=None)), "stored settings cannot be read"),
    ]


@pytest.mark.parametrize("how", ["queue_rerun", "restart_in_place", "jobs.rerun"])
def test_restart_of_a_retired_job_clears_nothing(tmp_path, monkeypatch, how):
    prj = Project(str(tmp_path / "prj"))
    cleared = []
    monkeypatch.setattr(Project, "clear_run", lambda self, *a, **k: cleared.append(a) or "")
    run = dict(queue_rerun=lambda r: scheduler.queue_rerun(prj, r),
               restart_in_place=lambda r: scheduler.restart_in_place(prj, r, log=lambda *a: None),
               **{"jobs.rerun": lambda r: jobs.rerun(prj, r, log=lambda *a: None)})[how]
    n0 = len(prj.jobs())
    for j, msg in _cases(prj):
        n0 = len(prj.jobs())
        with pytest.raises(ValueError) as e:
            run(j.id)
        assert msg in str(e.value), str(e.value)
        k = prj.job(j.id)
        assert k.status == "failed" and k.type == j.type
        assert open(os.path.join(k.path, "result.txt")).read() == "kept"
        assert len(prj.jobs()) == n0                   # (no copy made either)
    assert cleared == []


def test_change_settings_refuses_retired_settings_before_clearing(tmp_path, monkeypatch):
    """Change settings of a stopped job keeping a retired setting: refused before its run goes; the setting changed to
    one this version has passes the check."""
    prj = Project(str(tmp_path / "prj"))
    cleared = []
    monkeypatch.setattr(Project, "clear_run", lambda self, *a, **k: cleared.append(a) or "")
    j = _ended(prj, "Modes3D", dict(method="ppca"))
    with pytest.raises(ValueError, match="method 'ppca' is not available"):
        scheduler.change_settings(prj, j.id, dict(n_modes=2))
    assert cleared == [] and prj.job(j.id).status == "failed"
    assert scheduler.retired_refusal(prj, prj.job(j.id)) is not None
    assert scheduler._retired_settings(prj, j, "Modes3D", jobs.registry()["Modes3D"].settings()) is None


def test_available_jobs_are_not_refused(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    for t, p in (("Refine3D", {}), ("InitialModel", dict(seeds="independent")), ("Modes3D", dict(method="covariance"))):
        assert scheduler.retired_refusal(prj, _ended(prj, t, p)) is None


def test_next_after_a_tilt_stack_modes3d_offers_a_landscape_without_reconstruction(tmp_path):
    """A finished Modes3D over tilt stacks (made by an older version): Next's StatePathway comes with reconstruct off,
    which its make refuses on tilt stacks; one over single particles keeps the form's default."""
    from celeris.jobinputs import suggest_next
    prj = Project(str(tmp_path / "prj"))
    t = prj.new_job("TomoRefine3D", {}, [], "t")
    e = prj.new_job("Extract", {}, [], "e")
    for parts, want in ((t, {"reconstruct": False}), (e, {})):
        m = prj.new_job("Modes3D", dict(method="covariance", particles=parts.id, poses=parts.id), [parts], "m")
        prj.set_status(prj.job(m.id), "finished", dict(modes=[1, 2]))
        sp = [r for r in suggest_next(prj, m.id) if r["type"] == "StatePathway"]
        assert sp and sp[0]["settings"] == want


def test_python_api_of_a_removed_job_type(tmp_path):
    """JobResult of a job whose type this version does not have: its settings and citations read as empty, its
    classes are refused with a clear error (its map files named), never a crash."""
    import celeris as cel
    from celeris.api import NotAvailable
    prj = Project(str(tmp_path / "prj"))
    j = _ended(prj, "Refine3D", {}, retype="Manifold3D")
    os.makedirs(os.path.join(j.path, "maps"), exist_ok=True)
    open(os.path.join(j.path, "maps", f"j{j.id:03d}_class01_map.mrc"), "wb").close()
    prj.set_status(prj.job(j.id), "finished", dict(class_table=[dict(cls=1, particles=10)]))
    r = cel.open(str(tmp_path / "prj")).job(j.id)
    assert r.settings == {} and r.citations() == []
    with pytest.raises(NotAvailable, match="class01_map"):
        r.classes()
    with pytest.raises(ValueError, match="unknown job type"):
        cel.citations("NoSuchJobType")                 # (a type named by hand: still refused)


def test_edit_of_a_retired_setting_needs_an_explicit_replacement(tmp_path, monkeypatch):
    """Change settings (the Edit form sends every field; the form shows a stored value it does not offer as such, and a
    Modes3D made before `method` as "earlier"): kept as stored, refused before anything is cleared; naming the new value
    passes the check (the run is cleared then, as any edit of a stopped job)."""
    prj = Project(str(tmp_path / "prj"))
    cleared = []
    monkeypatch.setattr(Project, "clear_run", lambda self, *a, **k: cleared.append(a) or "")
    none = _ended(prj, "Modes3D", {})
    assert scheduler.effective_settings(prj, none.id)["method"] == "earlier"      # (the form's value)
    joint = _ended(prj, "InitialModel", dict(n_models=2, seeds="joint"))
    assert scheduler.effective_settings(prj, joint.id)["seeds"] == "joint"
    for j, sent, msg in ((none, dict(n_modes=2), EARLIER_REFUSAL), (none, dict(method="earlier"), "not one of the choices"),
                         (joint, dict(n_models=3), SEEDS_JOINT), (joint, dict(seeds="joint"), SEEDS_JOINT)):
        with pytest.raises(ValueError) as e:
            scheduler.change_settings(prj, j.id, sent)
        assert msg in str(e.value), str(e.value)
        assert cleared == [] and prj.job(j.id).status == "failed"
    for j, sent in ((none, dict(method="covariance")), (joint, dict(seeds="independent"))):
        try:
            scheduler.change_settings(prj, j.id, sent)
        except ValueError as e:                    # (a later step of a bare record may refuse: not the retired check)
            assert "not available" not in str(e) and "joint" not in str(e), str(e)
        assert cleared, f"{j.type}: refused before the run was cleared"
        cleared.clear()


def test_modes3d_without_method_cites_no_method(tmp_path):
    """A Modes3D job stored without `method` (made before the setting): no covariance references in the report, the
    API or cel.citations; a job made now (every setting stored, jobspec.params_of) has them."""
    import celeris as cel
    from celeris import citations as cit
    from celeris.jobspec import params_of
    from celeris.modes import Modes3DSettings
    from celeris.report import _with_defaults
    prj = Project(str(tmp_path / "prj"))
    old = _ended(prj, "Modes3D", {})
    new = _ended(prj, "Modes3D", params_of(Modes3DSettings()))
    assert new.params["method"] == "covariance"
    cov = {"katsevich2015", "anden_singer2018", "hansen1982"}
    P = cel.open(str(tmp_path / "prj"))
    for j, has in ((old, False), (new, True)):
        r = P.job(j.id)
        assert (cov <= set(cit.keys_for("Modes3D", _with_defaults(prj.job(j.id))))) is has
        assert (cov <= {c["key"] for c in r.citations()}) is has
        assert (cov <= {c["key"] for c in cel.citations(r)}) is has
    assert P.job(old.id).settings["method"] == "earlier"


def test_cel_citations_of_a_removed_job_type(tmp_path):
    import celeris as cel
    prj = Project(str(tmp_path / "prj"))
    j = _ended(prj, "Refine3D", {}, retype="Manifold3D")
    assert cel.citations(cel.open(str(tmp_path / "prj")).job(j.id)) == []
    with pytest.raises(ValueError):
        cel.citations("NoSuchJobType")


def test_resume_leaves_retired_dependents_as_they_are(tmp_path):
    """Resuming a failed Extract queues the jobs that failed because it did, except one this version does not run
    again (seeds joint, an earlier Modes3D method): those stay failed, and the resume says why."""
    prj = Project(str(tmp_path / "prj"))
    ex = _ended(prj, "Extract", {})
    err = dict(error=f"input {ex.name} did not finish")
    deps = {}
    for t, p in (("InitialModel", dict(n_models=2, seeds="joint")), ("Modes3D", {}), ("Refine3D", {})):
        d = prj.new_job(t, dict(p), [prj.job(ex.id)], "d")
        prj.set_status(prj.job(d.id), "failed", err)
        deps[t] = d.id
    said = []
    scheduler.resume_job(prj, ex.id, log=said.append)
    assert prj.job(ex.id).status == "queued"
    assert prj.job(deps["Refine3D"]).status == "queued"
    for t in ("InitialModel", "Modes3D"):
        assert prj.job(deps[t]).status == "failed"
        assert any(prj.job(deps[t]).name in m and "not queued again" in m for m in said), said
