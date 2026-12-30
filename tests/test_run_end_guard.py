# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A run's own end is written only while the job's row still names that run (project.OWN_RUNS, Project._run_moved).

A run stopped here keeps its process for up to 15 s (SIGTERM, then SIGKILL), and a run marked stopped on another host is
not signalled at all; the job can be queued and started again meanwhile. The old run's "finished" (its parameters and
summary with it) then went over the new run's row. Fault injection: the run function itself queues and restarts its
job (another process's run) before it writes its end. CPU, seconds.

    pytest -q tests/test_run_end_guard.py
"""
import dataclasses
import time

import pytest

from celeris import jobs as jobs_mod
from celeris.project import OWN_RUNS, Project, Superseded


def _fake_run(monkeypatch, body):
    """ImportMap's run function replaced by body(project, job) for the queue's run_job."""
    real = jobs_mod.registry

    def reg():
        r = dict(real())
        r["ImportMap"] = dataclasses.replace(r["ImportMap"], run=lambda project, job, log=print: body(project, job))
        return r
    monkeypatch.setattr(jobs_mod, "registry", reg)


def _queued(p):
    j = p.new_job("ImportMap", dict(path="x.mrc", apix=1.0), [], "")
    p.set_status(j, "queued")
    return p.job(j.id)


def _take_over(p, j):
    """What a stop, a requeue and another process's start leave in the row."""
    p.set_status(p.job(j.id), "cancelled", dict(error="stopped by the user"))
    p.set_status(p.job(j.id), "queued")
    p.set_status(p.job(j.id), "running", dict(stage="the new run"), pid=999_999_1)
    p.set_params(p.job(j.id), run_started=time.time() + 5.0)


def test_an_old_run_does_not_finish_over_a_new_one(tmp_path, monkeypatch):
    from celeris.scheduler import run_job
    p = Project(str(tmp_path / "p"))
    j = _queued(p)
    seen = {}

    def body(project, job):
        _take_over(project, job)
        seen["params"] = dict(project.job(job.id).params)
        project.set_status(project.job(job.id), "finished", dict(resolution_a=3.0))
    _fake_run(monkeypatch, body)
    with pytest.raises(Superseded):
        run_job(p, j, log=lambda *a: None, auto_select=False)
    now = p.job(j.id)
    assert now.status == "running"
    assert now.params["run_pid"] == seen["params"]["run_pid"] == 999_999_1
    assert now.params["run_started"] == seen["params"]["run_started"]
    assert "run_finished" not in now.params
    assert p.summary_of(now).get("stage") == "the new run" and "resolution_a" not in p.summary_of(now)
    assert not OWN_RUNS                                   # (forgotten when run_job returns)


def test_an_old_run_does_not_fail_a_new_one(tmp_path, monkeypatch):
    from celeris.scheduler import run_job
    p = Project(str(tmp_path / "p"))
    j = _queued(p)

    def body(project, job):
        _take_over(project, job)
        raise RuntimeError("the old run's own error")
    _fake_run(monkeypatch, body)
    with pytest.raises(RuntimeError):
        run_job(p, j, log=lambda *a: None, auto_select=False)
    now = p.job(j.id)
    assert now.status == "running" and now.params["run_pid"] == 999_999_1
    assert "error" not in p.summary_of(now)


def test_an_old_run_does_not_finish_a_requeued_job(tmp_path, monkeypatch):
    from celeris.scheduler import run_job
    p = Project(str(tmp_path / "p"))
    j = _queued(p)

    def body(project, job):
        project.set_status(project.job(job.id), "cancelled", dict(error="stopped by the user"))
        project.set_status(project.job(job.id), "queued")
        project.set_status(project.job(job.id), "finished", dict(resolution_a=3.0))
    _fake_run(monkeypatch, body)
    with pytest.raises(Superseded):
        run_job(p, j, log=lambda *a: None, auto_select=False)
    assert p.job(j.id).status == "queued"


def test_the_run_itself_still_ends_as_before(tmp_path, monkeypatch):
    """Its own end, written twice (a summary completed after the first), and an end after a stop of this same run
    (the job ended inside the stop's grace: finished, as before) are written."""
    from celeris.scheduler import run_job
    p = Project(str(tmp_path / "p"))
    j = _queued(p)

    def body(project, job):
        project.set_status(project.job(job.id), "finished", dict(resolution_a=3.0))
        project.set_status(project.job(job.id), "finished", dict(resolution_a=3.0, note="more"))
    _fake_run(monkeypatch, body)
    run_job(p, j, log=lambda *a: None, auto_select=False)
    assert p.job(j.id).status == "finished" and p.summary_of(j.id)["note"] == "more"

    j2 = _queued(p)

    def body2(project, job):
        project.set_status(project.job(job.id), "cancelled", dict(error="stopped by the user"))
        project.set_status(project.job(job.id), "finished", dict(resolution_a=3.0))
    _fake_run(monkeypatch, body2)
    run_job(p, j2, log=lambda *a: None, auto_select=False)
    assert p.job(j2.id).status == "finished"


def test_writes_outside_a_run_are_unchanged(tmp_path):
    """set_status from any other caller (the dashboard, scripts, tests) is not checked."""
    p = Project(str(tmp_path / "p"))
    j = _queued(p)
    p.set_status(j, "running", pid=123)
    p.set_status(p.job(j.id), "finished", {})
    assert p.job(j.id).status == "finished"
