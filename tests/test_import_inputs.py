# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An imported particle set as a job input: ImportParticles runs on the CPU without a GPU slot,
and InitialModel takes it the way Class2D does (its particles: the Extract job the import made)."""
from celeris.jobs import new_job
from celeris.project import Project
from celeris.scheduler import CPU_JOBS, LIGHT_JOBS, next_job, queue_job, run_job

from test_import_particles import _relion_set


def test_import_particles_takes_no_gpu(tmp_path):
    """Before: ImportParticles was neither a LIGHT_JOB nor a CPU_JOB, so the queue (and an inline api run, through
    own_hold) took a GPU slot for it - ~60 s on the only GPU of a workstation for an import that runs torch on the CPU."""
    assert "ImportParticles" in CPU_JOBS and "ImportParticles" in LIGHT_JOBS
    star = _relion_set(str(tmp_path / "relion"), n_mic=2, per=10)
    prj = Project(str(tmp_path / "prj"))
    j = queue_job(prj, "ImportParticles", {}, dict(path=star, particle_a=60), "set1")
    got = next_job(prj, light_only=True, where="local", accept=lambda x: x.type in CPU_JOBS)
    assert got is not None and got.id == j.id                 # the queue's CPU path starts it


def test_initial_model_takes_an_import(tmp_path):
    """Before: 'InitialModel: input class2d must be a Class2D/Extract/... job, not ...ImportParticles'."""
    star = _relion_set(str(tmp_path / "relion"), n_mic=2, per=10)
    prj = Project(str(tmp_path / "prj"))
    j = queue_job(prj, "ImportParticles", {}, dict(path=star, particle_a=60), "set1")
    run_job(prj, j, log=lambda *a: None)
    ex = prj.job(prj.summary_of(j)["particles_job"]).id
    im = new_job(prj, "InitialModel", {"class2d": j.id}, {})
    assert im.params["class2d"] == ex and im.params["start"] == "particles"
