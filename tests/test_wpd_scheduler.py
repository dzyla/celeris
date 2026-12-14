# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The queue's process handling (CPU, a few seconds): a stopped job's GPU stays taken until its process has ended,
and start() records a job as running (with its GPUs) before its process can read it.

    pytest -q tests/test_wpd_scheduler.py
"""
import pytest
import subprocess
import sys
from types import SimpleNamespace

from celeris import scheduler
from celeris.project import Project


def _job(p, type_, inputs=(), status="queued", label="", **params):
    j = p.new_job(type_, params, list(inputs), label)
    p.set_status(j, status, {})
    return j


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process at once: no SIGTERM, no grace")
def test_stopped_job_holds_its_gpu_until_its_process_ends(tmp_path):
    """stop() marked the job cancelled at once: the queue saw its GPU free and started the next job beside a process
    that still held the GPU's memory (it may take up to `grace` seconds to end), which then ran out of memory."""
    p = Project(str(tmp_path / "prj"))
    j = _job(p, "Refine3D", label="long")
    slow = ("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); "
            "time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-c", slow, "celeris.scheduler", p.root, str(j.id)],
                            start_new_session=True, stdout=subprocess.PIPE, text=True)   # a job process slow to end
    try:
        assert proc.stdout.readline().strip() == "ready"             # SIGTERM ignored from here (slow starts on a busy machine)
        p.set_status(j, "running", pid=proc.pid)
        p.update_params(j, run_gpus=[1], run_device="")
        assert scheduler.gpus_in_use(p, 2) == {0: 0, 1: 1}
        scheduler.stop(p, j, grace=30)
        assert p.job(j.id).status == "cancelled"
        assert scheduler.gpus_in_use(p, 2) == {0: 0, 1: 1}            # still ending: its GPU is not free yet
        nxt = _job(p, "Class3D", label="next", gpus="1")
        assert scheduler.place(nxt, scheduler.gpus_in_use(p, 2)) is None
    finally:
        proc.kill()
        proc.wait(10)
    assert scheduler.gpus_in_use(p, 2) == {0: 0, 1: 0}


def test_start_marks_the_job_before_its_process_reads_it(tmp_path, monkeypatch):
    """start() set status running, run_pid and run_gpus after Popen: the job's process could read the job before
    (still queued; its own write of the parameters then dropped run_gpus) - the queue counted it on every GPU."""
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    (tmp_path / "movies").mkdir()
    (tmp_path / "movies" / "m0.tif").write_bytes(b"x" * 4096)
    imp = import_job(p, ImportSettings(movies=str(tmp_path / "movies")))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    seen = {}

    class FakePopen:
        pid = 987654

        def __init__(self, cmd, **kw):
            for c in (mc, pk):                                       # what the job's process reads when it starts
                j = p.job(c.id)
                seen[c.id] = (j.status, j.params.get("run_gpus"), j.params.get("run_device"))
            assert [c.id for c in scheduler.movie_chain(p, mc)] == [mc.id, pk.id]

    monkeypatch.setattr(scheduler, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": FakePopen}))
    scheduler.start(p, mc, gpus=[0])
    assert seen == {mc.id: ("running", [0], ""), pk.id: ("running", [0], "")}
    assert all(p.job(c.id).params["run_pid"] == FakePopen.pid for c in (mc, pk))
    assert all(p.job(c.id).status == "running" for c in (mc, pk))

    class Broken:
        def __init__(self, cmd, **kw):
            raise OSError("no such interpreter")
    ex = _job(p, "Select", label="s")
    monkeypatch.setattr(scheduler, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": Broken}))
    try:
        scheduler.start(p, ex)
        raise AssertionError("Popen failed: start() raises")
    except OSError:
        pass
    assert p.job(ex.id).status == "queued"                          # back in the queue, not running for ever
