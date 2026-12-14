# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Independent InitialModel models are never pooled.

An InitialModel with n_models > 1 and seeds "independent" (the default) builds every model from its own share of the
2D classes and its own random orientations; the models are never aligned to each other, so each model's poses are in
a frame and hand of their own. A job that puts all its particles into one map, refinement, classification or
variability model (Reconstruct, Refine3D, LocalRefine, Class3D, Modes3D, MultiBody ...) must take one model at a time.
Measured on beta-gal (a Select of 3,968 particles): InitialModel n_models 2 -> models of 3,187 / 781 particles; a
Reconstruct of the whole job read 5.17 A, the same as model 1 alone, while its map was model 1 scaled by 0.83 (masked
cc 0.92) with model 2's 781 particles smeared in - no FSC or warning showed it. Also: the chooser's candidates make one
catalog read for the whole list (jobinputs.Cached), not one per job. CPU only, tests/fidelity_project.py."""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import fidelity_project as fp                      # noqa: E402

from celeris import jobinputs as ji, jobs          # noqa: E402


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    return fp.build(tmp_path_factory.mktemp("indep") / "prj")


def _made(P, typ, ins, st=None):
    j = jobs.new_job(P["prj"], typ, ins, st or {})
    P["prj"].set_status(j, "cancelled")
    return j.params


def _refused(P, typ, ins, st=None):
    with pytest.raises(ValueError) as e:
        jobs.new_job(P["prj"], typ, ins, st or {})
    assert "built independently" in str(e.value) and "choose the class of one model" in str(e.value), str(e.value)


@pytest.mark.parametrize("typ,extra", [("Reconstruct", {}), ("Refine3D", {}), ("Class3D", {}), ("Modes3D", {}),
                                       ("LocalRefine", "mask")])
def test_whole_job_refused_one_model_made(P, typ, extra):
    ins = dict(particles=P["im2"].id)
    if extra == "mask":
        ins["mask"] = P["mask"].id
    _refused(P, typ, ins)
    if typ != "LocalRefine":                       # (LocalRefine takes no class card: a Select of the class)
        assert _made(P, typ, dict(ins, particles=f"{P['im2'].id}:1"))["classes"] == [1]


def test_poses_with_other_particles(P):
    """Particles of the extraction at the whole job's poses, or at both models' classes: refused; one class: made."""
    ex, im2 = P["ex"].id, P["im2"].id
    _refused(P, "Reconstruct", dict(particles=ex, poses=im2))
    _refused(P, "Reconstruct", dict(particles=ex, poses=im2), dict(classes=[1, 2]))
    assert _made(P, "Reconstruct", dict(particles=ex, poses=im2), dict(classes=[2]))["classes"] == [2]
    _refused(P, "MultiBody", dict(particles=ex, poses=im2), dict(body_masks=[P["mask"].id] * 2))


def test_jobs_keeping_classes_apart_take_it(P):
    """HeteroRefine (a map per class), SymExpand (cls carried per row) still take the whole job."""
    _made(P, "HeteroRefine", dict(particles=P["im2"].id), dict(references=[f"{P['im2'].id}:1", f"{P['im2'].id}:2"]))
    _made(P, "SymExpand", dict(poses=P["im2"].id), dict(sym="C2"))


def test_hetero_refine_needs_its_global_search(P):
    """HeteroRefine on the models takes them with its first-iteration global search (default); off, every particle
    keeps its own model's pose for every reference: refused (beta-gal 067: 11 vs 437 particles changed class)."""
    refs = dict(references=[f"{P['im2'].id}:1", f"{P['im2'].id}:2"])
    with pytest.raises(ValueError, match="global_search off"):
        jobs.new_job(P["prj"], "HeteroRefine", dict(particles=P["im2"].id), dict(refs, global_search=False))
    assert _made(P, "HeteroRefine", dict(particles=P["im2"].id), dict(refs, global_search=True))["global_search"]
    job = types.SimpleNamespace(type="HeteroRefine", name="999_heterorefine", params=dict(global_search=False))
    with pytest.raises(ValueError, match="built independently"):
        jobs._posed_particles(P["prj"], job, P["ex"], P["im2"], ())


def test_one_model_jobs_and_consensus_untouched(P):
    """One model, a Class3D's classes (one frame) and seeds 'consensus' are not separate frames."""
    prj = P["prj"]
    assert ji.separate_frames(prj, P["im"]) == (0, None)
    assert ji.separate_frames(prj, P["c3"]) == (0, None)
    assert ji.separate_frames(prj, P["im2"])[0] == 2
    _made(P, "Reconstruct", dict(particles=P["c3"].id))
    prj.update_params(P["im2"], seeds="consensus")
    try:
        _made(P, "Reconstruct", dict(particles=P["im2"].id))
    finally:
        prj.update_params(P["im2"], seeds="independent")


def test_chooser_marks_whole_job(P):
    """The particles chooser lists the job with its class cards and says why the whole job cannot be taken."""
    c = next(c for c in ji.candidates(P["prj"], "Refine3D", "particles") if c["id"] == P["im2"].id)
    assert "built independently" in c["need_class"] and len(c["classes"]) == 2
    c = next(c for c in ji.candidates(P["prj"], "HeteroRefine", "particles") if c["id"] == P["im2"].id)
    assert "need_class" not in c


def test_run_time_guard(P):
    """A job made before the refusal (or by a script) fails at run time instead of pooling the frames."""
    job = types.SimpleNamespace(type="Reconstruct", name="999_reconstruct")
    with pytest.raises(ValueError, match="built independently"):
        jobs._posed_particles(P["prj"], job, P["ex"], P["im2"], ())


def test_candidates_one_catalog_read(P, monkeypatch):
    """candidates asks nothing of the project per job: job / summary lookups come from its one read (Cached).
    Forwarded, Extract's picks chooser cost 5.7 s on a 162-job project (each alignment job's aligned_particles one
    catalog query per lookup), 8.7 - 23.7 s on the dashboard's path."""
    prj = P["prj"]
    calls = []
    for name in ("job", "summary_of", "aligned_particles"):
        f = getattr(prj, name)
        monkeypatch.setattr(prj, name, lambda *a, _f=f, _n=name, **k: (calls.append(_n), _f(*a, **k))[1])
    for typ, inp in (("Extract", "picks"), ("Refine3D", "particles"), ("Reconstruct", "poses")):
        ji.candidates(prj, typ, inp)
    assert not calls, sorted(set(calls))


def test_next_step_refines_one_model(P):
    """The job page's next steps propose one model's refinement, never the whole job pooled."""
    sug = ji.suggest_next(P["prj"], P["im2"].id)
    r3 = [x["inputs"] for x in sug if x["type"] == "Refine3D"]
    assert r3 and all(":" in str(x.get("particles")) for x in r3), r3
    for x in sug:
        P["prj"].set_status(jobs.new_job(P["prj"], x["type"], x["inputs"], x.get("settings") or {}), "cancelled")


def test_subtract_reference_without_fsc_curve(P):
    """Subtract / LocalRefine take an InitialModel's poses (REFINEMENT_JOBS): its summary keeps no fsc_solvent curve,
    so the reference's FSC comes from its half maps (it raised KeyError: 'fsc_solvent')."""
    from celeris import subtract
    out = subtract._refinement_halves(P["prj"], P["im"], 0)
    assert out[0].shape == (24, 24, 24) and len(out[4]) >= 12


def test_modes_subtraction_class_is_the_local_refines(P):
    """Modes3D on some of a LocalRefine's particles repeats its in-memory subtraction with the class the LocalRefine
    used (its record subtracted.cls; before the record: the class most of ITS particles had), not the majority of the
    subset - which subtracted another class's map from them."""
    import numpy as np
    from celeris.modes import lj_class
    from celeris.subtract import LocalRefineSettings
    prj, c3 = P["prj"], P["c3"]                     # Class3D: classes of 20 / 10 / 10 / 10 of the 50 particles
    t = prj.table(c3, "particles").read(["uid", "cls"])
    lj = prj.new_job("LocalRefine", dict(particles=P["sel"].id, poses=c3.id, mask=P["mask"].id, subtract=True),
                     [c3], "lj")
    prj.table(lj, "particles").write(dict(uid=t["uid"]), np.ones(len(t["uid"]), np.uint32))
    prj.set_status(lj, "finished", dict(subtracted=dict(map=c3.name, scale_median=1.0)))
    ls = LocalRefineSettings()
    assert lj_class(prj, lj, c3, c3, ls) == 1                            # the majority of all its particles
    prj.set_status(lj, "finished", dict(subtracted=dict(map=c3.name, cls=3, scale_median=1.0)))
    assert lj_class(prj, prj.job(lj.id), c3, c3, ls) == 3                # as recorded
    assert lj_class(prj, prj.job(lj.id), c3, c3, LocalRefineSettings(reference_class=2)) == 3
