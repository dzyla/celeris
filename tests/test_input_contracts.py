# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Connection requirements apply to every frontend before particle joins create any jobs."""
from dataclasses import replace

import pytest

from celeris import jobinputs, jobs, jobspec
from celeris.project import Project


@pytest.fixture
def project(tmp_path):
    prj = Project(str(tmp_path / "project"))
    ex = prj.new_job("Extract", {}, [], "particles")
    prj.set_status(ex, "finished", dict(particles=10, box=64, apix=1.5))
    ref = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "reference")
    prj.set_status(ref, "finished", dict(particles=10, box=64, apix=1.5))
    return prj, ex, ref


def test_registry_connection_requirements():
    for spec in jobs.registry().values():
        for inp in jobspec.describe(spec)["inputs"]:
            assert inp["min_count"] >= 0
            assert inp["max_count"] is None or inp["max_count"] >= inp["min_count"]
            if inp["kind"] == "mask":
                assert inp["max_count"] == 1 and not inp["allow_repeats"]
    def fields(typ):
        return {i["name"]: i for i in jobspec.describe(jobs.registry()[typ])["inputs"]}
    assert fields("Refine3D")["particles"]["max_count"] is None
    assert fields("Refine3D")["reference"]["max_count"] == 1
    assert fields("Refine3D")["poses"]["auto_from_particles"]
    assert fields("CtfRefine")["refine"]["max_count"] == 1
    assert fields("HeteroRefine")["references"]["min_count"] == 2
    assert fields("HeteroRefine")["references"]["allow_repeats"]


def test_multiple_masks_rejected_before_join(project):
    prj, ex, ref = project
    before = len(prj.jobs())
    for masks in ([ref.id, ex.id], f"{ref.id}, {ex.id}"):
        with pytest.raises(ValueError, match="one mask"):
            jobs.new_job(prj, "Refine3D", {"particles": [ex.id, ref.id]}, dict(mask=masks))
    with pytest.raises(ValueError, match="takes one job"):
        jobs.new_job(prj, "LocalRefine", {"particles": [ex.id, ref.id], "mask": [ex.id, ref.id]})
    assert len(prj.jobs()) == before


def test_many_inputs_validate_settings_and_explicit_clear(project):
    prj, ex, ref = project
    spec = jobs.registry()["HeteroRefine"]
    ins = dict(particles=ref.id)
    with pytest.raises(ValueError, match="at least 2"):
        jobs.new_job(prj, spec.type, {**ins, "references": [ref.id]})
    # One map for two classes is refused (K different maps; helical classes excepted); a map and a decoy run.
    with pytest.raises(ValueError, match="make an InitialModel"):
        jobs.new_job(prj, spec.type, ins, dict(references=[str(ref.id), str(ref.id)]))
    j = jobs.new_job(prj, spec.type, ins, dict(references=[str(ref.id), "decoy"]))
    assert j.params["references"] == [str(ref.id), "decoy"]
    with pytest.raises(ValueError, match="at least 2"):
        jobs.new_job(prj, spec.type, {**ins, "references": []}, dict(references=[ref.id, ref.id]))
    vsp = jobs.registry()["VolumeTools"]
    ins, st = jobinputs.validate_connections(prj, vsp, dict(maps=[]), dict(maps=[ref.id]))
    ins, st = jobinputs.apply(prj, vsp, ins, st)
    assert st["maps"] == []


def test_repeated_alias_and_declared_maximum(project):
    prj, ex, ref = project
    spec = jobs.registry()["ParticleSets"]
    with pytest.raises(ValueError, match="repeated connections"):
        jobs.new_job(prj, spec.type, dict(particles=[ex.id, ex.name]))
    spec = replace(spec, inputs=(replace(spec.inputs[0], max_count=2),))
    with pytest.raises(ValueError, match="at most 2"):
        jobinputs.validate_connections(prj, spec, dict(particles=[ex.id, ref.id, ex.id]), {})


def test_join_checks_known_geometry_after_unknown_first(project, monkeypatch):
    prj, ex, ref = project
    other = prj.new_job("Extract", {}, [], "other")
    prj.set_status(other, "finished", {})
    geometry = {ex.id: (None, None), ref.id: (64, 1.5), other.id: (128, 1.5)}
    from celeris import jobinputs_join, jobinputs_cards  # (split: patched where used)
    for _mod in (jobinputs, jobinputs_join, jobinputs_cards):
        monkeypatch.setattr(_mod, "_geometry", lambda p, j, s, r: geometry[j.id])
    spec = jobs.registry()["Class2D"]
    with pytest.raises(ValueError, match="differ in box or pixel size"):
        jobinputs.plan_join(prj, spec, spec.inputs[0], [ex.id, ref.id, other.id])
