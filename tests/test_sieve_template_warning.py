# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sieve at TemplateMatch poses warns (sieve.template_poses / template_poses_warning): its criterion, the half maps'
band FSC, carries the template's bias at those poses (PKA 2DTM study: on phase-randomised micrographs the sieve kept
round 0 as on real ones). The TemplateMatch job is found through fixed-pose jobs (Reconstruct, Sieve) and not through
a refinement. A Sieve run at the poses of a Reconstruct of TemplateMatch poses (test_sieve's simulation, 1,200
particles, one round) writes the warning and template_poses into its summary; sieve.png is left as it was.
CPU (CELERIS_DEVICE=cpu), ~6 s.

    pytest -q tests/test_sieve_template_warning.py
"""
from celeris import sieve as sv
from celeris.project import Project


def _jobs(tmp_path):
    prj = Project(str(tmp_path / "p"))
    tm = prj.new_job("TemplateMatch", dict(sym="C1", res_a=3.5), [], "tm")
    rc = prj.new_job("Reconstruct", dict(poses=tm.id, poses_type="TemplateMatch"), [tm], "rec")
    sv1 = prj.new_job("Sieve", dict(poses=rc.id, particles=rc.id), [rc], "sv")
    rf = prj.new_job("Refine3D", dict(poses=rc.id), [rc], "ref")
    rc2 = prj.new_job("Reconstruct", dict(poses=rf.id, poses_type="Refine3D"), [rf], "rec2")
    loop = prj.new_job("Reconstruct", dict(), [], "loop")
    prj.update_params(loop, poses=loop.id)
    return prj, tm, rc, sv1, rf, rc2, loop


def test_template_poses_found_through_fixed_pose_jobs(tmp_path):
    prj, tm, rc, sv1, rf, rc2, loop = _jobs(tmp_path)
    assert sv.template_poses(prj, tm).id == tm.id
    assert sv.template_poses(prj, rc).id == tm.id              # Reconstruct at the TemplateMatch poses
    assert sv.template_poses(prj, sv1).id == tm.id             # a Sieve of that Reconstruct
    assert sv.template_poses(prj, rf) is None                  # a refinement found its own poses
    assert sv.template_poses(prj, rc2) is None                 # a Reconstruct at those refined poses
    assert sv.template_poses(prj, loop) is None                # a job naming itself does not loop


def test_warning_names_the_job_and_the_bias():
    w = sv.template_poses_warning("009_templatematch_x")
    assert "009_templatematch_x" in w and "bias" in w and "band FSC" in w


def test_sieve_run_at_template_poses_writes_the_warning(tmp_path, monkeypatch):
    """The job itself: a Sieve run at a TemplateMatch job's poses (a small simulated set, one round) writes the full
    warning and template_poses into its summary; sieve.png's warnings stay as before (no template text)."""
    import numpy as np
    import test_sieve as ts
    import torch
    from celeris import abinitio as ab, jobs
    monkeypatch.setattr(ts, "N", 1200)
    sim = ts._simulate(tmp_path)
    prj, ex, truth = sim["prj"], sim["ex"], sim["truth"]
    tm = prj.new_job("TemplateMatch", dict(sym="C1", res_a=5.0), [ex], "tm")
    prj.set_status(tm, "finished", dict(sym="C1"))
    rc = prj.new_job("Reconstruct", dict(particles=ex.id, poses=tm.id, poses_type="TemplateMatch", sym="C1"), [tm],
                     "at_tm")                     # a finished Reconstruct at those poses: the truth table and map
    rows = prj.table(truth, "particles").read()
    prj.table(rc, "particles").write({k: np.asarray(rows[k]) for k in
                                      ("uid", "rot", "tilt", "psi", "shift_x_a", "shift_y_a", "half", "fit", "used")},
                                     np.asarray(rows["movie"]))
    ab._save_mrc(rc.out("map_nomask.mrc"), torch.as_tensor(sim["map"]), ts.APIX)
    prj.set_status(rc, "finished", dict(resolution_a=5.0, sym="C1"))
    seen = {}
    real_fig = sv.sieve_figure

    def fig(path, rows_, chosen, band, tag="", warnings=None):
        seen["figure"] = list(warnings or [])
        return real_fig(path, rows_, chosen, band, tag, warnings)
    monkeypatch.setattr(sv, "sieve_figure", fig)
    st = sv.SieveSettings(mask="none", remove_share=0.1, max_rounds=1, patience=1, min_particles=200, max_res_a=4.0,
                          sharpen=False, directional=False)
    j = jobs.registry()["Sieve"].make(prj, rc.id, st)
    jobs.registry()["Sieve"].run(prj, j, log=ts.Q)
    s = prj.summary_of(prj.job(j.id))
    assert s["template_poses"] == tm.name
    assert sv.template_poses_warning(tm.name) in s["warnings"]
    assert not any(tm.name in w for w in seen["figure"])      # the figure is unchanged: summary only
