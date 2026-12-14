# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data safety: Project.is_running told a job's process from a reused pid by comparing the
process's start time (/proc btime + start ticks, wall-clock units now) with the job's run_started (wall clock when it
was recorded). Linux moves /proc/stat btime with every step of the wall clock (settimeofday, NTP / chrony makestep,
WSL2's or a VM's time sync after the host slept), so after a forward step of more than PID_REUSE_S (300 s) every job
started before it read as dead: reap_stale marked it failed while it ran, the jobs queued on it failed, and delete_job
moved its folder to the Trash under the running process. A job records its process's start in boot
ticks with its pid (params run_proc: project.proc_record) and is_running compares that with itself; a job without the
record (older ones, a run_pid written directly as below) whose process is one scheduler.start made for this project
counts as running, and only other processes fall back to the wall-clock rule. The test failed on the code as it was
reviewed.

The step is reproduced by its effect: a run_started 400 s (wall clock) before the process's start time as computed now.

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_open_clock.py
"""
import socket
import subprocess
import sys

import pytest

from celeris import project as P
from celeris import scheduler
from celeris.project import Project


def test_a_running_job_survives_a_forward_clock_step(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Refine3D", dict(sym="C1"), [], "r")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "-m", "celeris.scheduler", prj.root,
                             str(j.id)])
    try:
        born = P._process_started(proc.pid)
        assert born is not None
        prj.set_status(prj.job(j.id), "running")
        # the dashboard recorded run_started at T; the process began at T + 0.05; then the clock stepped +400 s:
        # its start time now reads T + 400.05
        prj.update_params(prj.job(j.id), run_pid=proc.pid, run_host=socket.gethostname(), run_started=born - 400.0)
        assert scheduler._job_process_alive(prj, prj.job(j.id).params)        # it is the job's process, alive
        alive = prj.is_running(prj.job(j.id))
        reaped = prj.reap_stale()
        st = prj.job(j.id).status
        assert alive and not reaped and st == "running", (alive, reaped, st)
    finally:
        proc.kill()
        proc.wait()


def test_the_recorded_process_start_names_the_process_through_a_clock_step(tmp_path):
    """Any process (not one scheduler.start made: an inline api run, a CLI): set_run_pid records its start in boot
    ticks, which a step of the wall clock does not move; a record of another start (the pid reused) is not it."""
    if P.proc_record(1) is None:
        pytest.skip("no /proc start times here")
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Refine3D", dict(sym="C1"), [], "r")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        prj.set_status(prj.job(j.id), "running")
        prj.set_run_pid([j.id], proc.pid)
        k = prj.job(j.id)
        assert k.params["run_proc"] == P.proc_record(proc.pid)
        prj.update_params(k, run_started=P._process_started(proc.pid) - 400.0)   # the step
        assert prj.is_running(prj.job(j.id)) and not prj.reap_stale()
        rec = dict(prj.job(j.id).params["run_proc"])
        prj.update_params(prj.job(j.id), run_proc=dict(rec, start=rec["start"] - 1))   # another process, same pid
        assert not prj.is_running(prj.job(j.id))
    finally:
        proc.kill()
        proc.wait()
