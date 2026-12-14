# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data safety (scheduler; a regression test): stop() signals whatever process the job's run_pid names when it is alive, as a process
group when it leads one; it refuses only its own process and an MCP server. While a queue starts a job (start(): marked
running with the queue's own pid until set_run_pid, a window of catalog writes - up to catalogdb.BUSY_S each on a busy
catalog - and the Popen), and while api JobResult.wait / _drive has claimed it, run_pid is that dashboard's or
script's pid. A Stop from a second dashboard (or a script) then kills that dashboard's whole process group with SIGTERM
and SIGKILL - its queue, its Live session's ticks - while the job is only marked cancelled (its process, started a
moment later, then marks itself running again: _run_job's set_status is unconditional).

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_stop.py
"""
import socket
import subprocess
import sys
import time

from celeris import scheduler
from celeris.project import Project


def test_stop_does_not_kill_a_process_that_is_not_the_jobs(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Refine3D", dict(sym="C1"), [], "r")
    dash = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "celeris-web", "--port", "0"],
                            start_new_session=True)       # another dashboard (its own process group, as from a shell)
    try:
        prj.set_status(prj.job(j.id), "running")
        prj.update_params(prj.job(j.id), run_pid=dash.pid, run_host=socket.gethostname(), run_started=time.time())
        try:
            scheduler.stop(prj, j.id, grace=1.0)
        except ValueError:
            pass                                 # refused: what a fix may do
        time.sleep(2.5)
        assert dash.poll() is None, f"stop() killed process {dash.pid}, which was not the job's (exit {dash.returncode})"
    finally:
        if dash.poll() is None:
            dash.kill()
        dash.wait()
