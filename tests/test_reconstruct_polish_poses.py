# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reconstruct takes a Polish with warp as its poses (jobinputs.polish_poses): the poses in the Polish's own table
(joint_rounds: the ones it refined), at its own centres. A Polish without warp holds none, and a Polish given only as
the particles keeps the refinement's poses. Uses test_polish_multigpu's synthetic project. CPU, ~20 s.

    CELERIS_DEVICE=cpu pytest -q tests/test_reconstruct_polish_poses.py
"""
import pytest
import torch

from celeris import jobinputs, jobs
from celeris import polish as po
from tests.test_polish_multigpu import _half_maps, _project, cpu_only


def _run(tmp_path, monkeypatch, **settings):
    prj, pj, P = _project(tmp_path, "auto")
    prj.update_params(pj, **settings)
    monkeypatch.setattr(po, "_particles", lambda project, job, log=None: {k: (v.clone() if torch.is_tensor(v) else v)
                                                                          for k, v in P.items()})
    monkeypatch.setattr(po, "_half_maps", _half_maps)
    monkeypatch.setattr(po, "tracks_figure", lambda *a, **k: None)
    summ = po.run_polish(prj, pj, log=lambda *a: None)
    prj.set_status(prj.job(pj.id), "finished", summ)
    return prj, prj.job(pj.id)


@cpu_only
def test_reconstruct_takes_a_warp_polish_as_poses(tmp_path, monkeypatch):
    prj, pj = _run(tmp_path / "warp", monkeypatch, warp=True, warp_max_grid=2, warp_knots=2, joint_rounds=1)
    t = prj.table(pj, "particles").read()
    assert {"rot", "tilt", "psi", "shift_x_a", "shift_y_a"} <= set(t)
    assert "poses" in jobinputs.holds(prj, pj)
    rj = prj.job(pj.params["refine"])
    j = jobs.new_job(prj, "Reconstruct", {"particles": pj.id, "poses": pj.id}, {"sym": "C1"})
    assert j.params["poses"] == pj.id and j.params["poses_type"] == "Polish"
    # the Polish's own table is what pose_particles' shifts are from: its extraction (here the stand-in refinement)
    assert jobs.pose_particles(prj, pj).id == pj.params["particles"]
    # given only as the particles, the poses stay the refinement's (jobinputs.poses_of)
    k = jobs.new_job(prj, "Reconstruct", {"particles": pj.id}, {"sym": "C1"})
    assert k.params["poses"] == rj.id
    # an unfinished Polish holds poses by its settings
    q = prj.new_job("Polish", dict(pj.params), [rj])
    assert "poses" in jobinputs.holds(prj, q)
    assert "poses" not in jobinputs.holds(prj, prj.new_job("Polish", dict(pj.params, warp=False), [rj]))


@cpu_only
def test_a_polish_without_warp_holds_no_poses(tmp_path, monkeypatch):
    prj, pj = _run(tmp_path / "tracks", monkeypatch)
    assert "rot" not in prj.table(pj, "particles").read()
    assert "poses" not in jobinputs.holds(prj, pj)
    with pytest.raises(ValueError, match="holds no"):
        jobs.new_job(prj, "Reconstruct", {"particles": pj.id, "poses": pj.id}, {"sym": "C1"})
