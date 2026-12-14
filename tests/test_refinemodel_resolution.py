# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Model jobs that need the map's resolution (Refine model in map, Structor, Model from sequence traced by Structor):
a map job without one, an ImportMap of a plain map file still to run, or a bare map file is refused when the job is
made (not after it queued and loaded the map), unless resolution_a is given; the job form is told (form_resolution).
CPU, a second.

    pytest -q tests/test_refinemodel_resolution.py
"""
import numpy as np
import pytest

from celeris import jobs
from celeris.jobinputs import form_resolution, map_resolution
from celeris.maputil import write_mrc
from celeris.project import Project

UNKNOWN = "is not known: enter the map's resolution"


def _map_job(prj, summary):
    j = prj.new_job("ImportMap", dict(path="x.mrc"), label="m")
    write_mrc(j.out("map.mrc"), np.zeros((8, 8, 8), np.float32), 1.0)
    prj.set_status(j, "finished", summary)
    return j


def test_refused_without_resolution(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    bare = _map_job(prj, {})
    with pytest.raises(ValueError, match=f"{bare.name} {UNKNOWN}"):
        jobs.new_job(prj, "RefineModel", {"map": bare.id}, {"model": "6cvm"})
    made = jobs.new_job(prj, "RefineModel", {"map": bare.id}, {"model": "6cvm", "resolution_a": 3.5})
    assert made.params["resolution_a"] == 3.5
    known = _map_job(prj, {"resolution_a": 3.4})
    assert jobs.new_job(prj, "RefineModel", {"map": known.id}, {"model": "6cvm"}).type == "RefineModel"
    with pytest.raises(ValueError, match=f"some.mrc {UNKNOWN}"):
        jobs.new_job(prj, "RefineModel", {}, {"model": "6cvm", "map_path": str(tmp_path / "some.mrc")})


def test_structor_refused_without_resolution(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    bare = _map_job(prj, {})
    s = {"sequences": "none"}
    with pytest.raises(ValueError, match=f"{bare.name} {UNKNOWN}"):
        jobs.new_job(prj, "Structor", {"map": bare.id}, s)
    made = jobs.new_job(prj, "Structor", {"map": bare.id}, dict(s, resolution_a=3.2))
    assert made.type == "Structor" and made.params["resolution_a"] == 3.2
    known = _map_job(prj, {"resolution_a": 2.9})
    assert jobs.new_job(prj, "Structor", {"map": known.id}, s).type == "Structor"
    with pytest.raises(ValueError, match=f"some.mrc {UNKNOWN}"):
        jobs.new_job(prj, "Structor", {}, dict(s, map_path=str(tmp_path / "some.mrc")))
    # an ImportMap still to run: a plain map file finds no resolution; given one or half maps it will have one
    plain = prj.new_job("ImportMap", dict(path="y.mrc"), label="plain")
    with pytest.raises(ValueError, match=UNKNOWN):
        jobs.new_job(prj, "Structor", {"map": plain.id}, s)
    halves = prj.new_job("ImportMap", dict(path="z.mrc", half1="h1.mrc", half2="h2.mrc"), label="halves")
    assert jobs.new_job(prj, "Structor", {"map": halves.id}, s).type == "Structor"
    given = prj.new_job("ImportMap", dict(path="w.mrc", resolution_a=3.0), label="given")
    assert jobs.new_job(prj, "Structor", {"map": given.id}, s).type == "Structor"
    # Model from sequence traced by Structor needs it too (docked predictions fall back to 4 A and run)
    with pytest.raises(ValueError, match=f"{bare.name} {UNKNOWN}"):
        jobs.new_job(prj, "ModelFromSequence", {"map": bare.id}, {"source": "structor"})


def test_form_is_told(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    bare, known = _map_job(prj, {}), _map_job(prj, {"resolution_a": 2.94})
    assert map_resolution(prj, bare.id) is None and map_resolution(prj, known.id) == pytest.approx(2.94)
    assert form_resolution(prj, "Structor", {"map": str(bare.id)}) == dict(known=None, map=bare.name)
    assert form_resolution(prj, "Structor", {"map": str(known.id)})["known"] == pytest.approx(2.94)
    assert form_resolution(prj, "Structor", {}) is None
    assert form_resolution(prj, "Sharpen", {"map": str(bare.id)}) is None
