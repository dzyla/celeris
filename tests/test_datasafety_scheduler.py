# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data-safety regression tests (scheduler):
- Resume / Restart wrote "queued" unconditionally after a check made earlier; a second click (or the Live tick)
  that had queued the job, which a queue then started, saw "queued" written over "running" and a second process start.
  set_status(_when=) writes only while the job is still stopped / failed.
- replace_refusal counted only running / finished dependents; a stopped RESUMABLE follower keeps (and resumes from)
  what it made, so the input is no longer cleared and run again in place under it.
- next_job's "cannot run" failures were written from its snapshot over a job another queue had started.
- change_settings wrote the whole parameters from its read, losing run_gpus / run_pid of a start in between.

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_scheduler.py
"""
import os
import pytest
import time
from celeris import livesession
from celeris import pipeline as pl
from celeris import scheduler
from celeris.project import Project


APIX = 2.0


def _motion_project(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(2):
        f = raw / f"m{i}.tif"
        f.write_bytes(b"x" * 64)
        paths.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    return prj, mc


def test_resume_does_not_requeue_a_job_another_resume_started(tmp_path, monkeypatch):
    """Resume pressed twice (or the Live tick's automatic resume and the user's click): both pass the "failed or
    stopped" check; the first queues the job and the queue starts it; the second then writes "queued" over "running"."""
    prj, mc = _motion_project(tmp_path)
    prj.set_status(prj.job(mc.id), "failed", dict(error="RuntimeError: CUDA error"))
    real = livesession.release
    hit = []

    def release(project, j):                     # (called by resume_job after its checks, before its final write)
        if not hit:
            hit.append(1)
            monkeypatch.setattr(livesession.jobs, "release", real)
            scheduler.resume_job(project, j.id, log=lambda *a: None)       # the other resume, all of it
            assert scheduler._claim(project, project.job(j.id))            # the queue pass starts it
        return real(project, j)
    monkeypatch.setattr(livesession.jobs, "release", release)
    scheduler.resume_job(prj, mc.id, log=lambda *a: None)
    assert hit
    st = prj.job(mc.id).status
    second = scheduler._claim(prj, prj.job(mc.id))                         # the next queue pass
    assert st == "running" and not second, f"status {st!r} after the late resume; claimed a second time: {second}"


def test_restart_in_place_twice_does_not_requeue_a_running_job(tmp_path, monkeypatch):
    """Restart (restart_in_place) sent twice (a double click: /api/project/rerun has no lock): the first clears the run
    and queues the job; the second, past replace_refusal, clears the fresh folder while the queue starts the job and
    then writes "queued" over "running"."""
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Refine3D", dict(sym="C1"), [], "r")
    prj.set_status(prj.job(j.id), "failed", dict(error="RuntimeError: CUDA error"))
    real_clear = Project.clear_run
    claimed = []
    state = dict(n=0)

    def clear_run(self, ref, reason="restart in place", **kw):
        state["n"] += 1
        if state["n"] == 1:                      # the second request, past its check: the first one runs now
            try:
                scheduler.restart_in_place(self, ref, log=lambda *a: None)
            except ValueError:                   # (the second
                return real_clear(self, ref, reason, **kw)    # request holds the job's reservation - the first waits)
            assert self.job(ref).status == "queued"
            import celeris.project as P
            real_move = P.shutil.move

            def move(src, dst, *a, **k):         # while this one moves the folder: the queue starts the job
                if not claimed:
                    claimed.append(scheduler._claim(self, self.job(ref)))
                return real_move(src, dst, *a, **k)
            monkeypatch.setattr(P.shutil, "move", move)
        return real_clear(self, ref, reason, **kw)
    monkeypatch.setattr(Project, "clear_run", clear_run)
    try:
        scheduler.restart_in_place(prj, j.id, log=lambda *a: None)
    except ValueError:
        pass                                     # refused: what a fix may do
    if not claimed:                              # (refused before any move: clear_run refuses a queued job since the
        claimed.append(scheduler._claim(prj, prj.job(j.id)))     # the queue starts it now)
    assert claimed == [True]
    st = prj.job(j.id).status
    second = scheduler._claim(prj, prj.job(j.id))
    assert st == "running" and not second, f"status {st!r}; claimed a second time: {second}"


def test_restart_in_place_refused_while_a_stopped_follower_keeps_outputs(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    tr = prj.new_job("TomoReconstruct", dict(halves=True), [], "bin4")
    dn = prj.new_job("Denoise", dict(tomograms=tr.id, follow=True), [tr], "")
    # the Denoise ran beside the TomoReconstruct (FOLLOWS) and wrote a denoised tomogram, then both were stopped
    out = os.path.join(prj.job(dn.id).data_path, "Tomograms", "TS_01.mrc")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.write(b"\0" * 1024)
    prj.update_params(prj.job(dn.id), run_started=time.time() - 60)
    prj.update_params(prj.job(tr.id), run_started=time.time() - 120)
    prj.set_status(prj.job(tr.id), "cancelled", dict(error="stopped by the user"))
    prj.set_status(prj.job(dn.id), "cancelled", dict(error=f"stopped with {tr.name}", follows=tr.name))
    assert scheduler.resumable(prj, prj.job(dn.id))                 # it resumes, keeping TS_01
    why = scheduler.replace_refusal(prj, prj.job(tr.id))
    assert why is not None, "the TomoReconstruct may be cleared and run again under the Denoise's kept outputs"
    with pytest.raises(ValueError):
        scheduler.restart_in_place(prj, tr.id, log=lambda *a: None)


def test_next_job_does_not_fail_a_job_another_queue_started(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Refine3D", dict(sym="C1", gpus="1"), [], "r")
    prj.set_status(prj.job(j.id), "queued")
    down = prj.new_job("Sharpen", {}, [prj.job(j.id)], "")
    prj.set_status(prj.job(down.id), "queued")

    def accept(x):                               # dashboard A (GPU 0 only), just after dashboard B (GPUs 0, 1) started it
        if x.id == j.id:
            assert scheduler._claim(prj, prj.job(x.id))
        return scheduler.can_ever_start(x, {0: 0})
    scheduler.next_job(prj, accept=accept)
    scheduler.next_job(prj, accept=lambda x: True)
    st, sd = prj.job(j.id).status, prj.job(down.id).status
    assert st == "running" and sd == "queued", f"started job {st!r} ({prj.summary_of(prj.job(j.id)).get('error')}); " \
                                                f"the job queued on it {sd!r}"


def test_change_settings_does_not_overwrite_a_job_the_queue_started(tmp_path, monkeypatch):
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Sharpen", {}, [], "")          # (made by this process: run_pid is ours, as a dashboard's job)
    prj.set_status(prj.job(j.id), "queued")
    real_u, real_s = Project.update_params, Project.set_params
    started = []

    def queue_starts_it(self, job):
        started.append(scheduler._claim(self, self.job(job.id)))             # the queue: start()
        real_u(self, self.job(job.id), run_gpus=[2], run_device="")
        self.set_status(self.job(job.id), "running", pid=4242424)

    def update_params(self, job, _audit=None, **kw):     # (the write as reviewed)
        if _audit and _audit[0] == "job.settings_changed" and not started:
            queue_starts_it(self, job)
        return real_u(self, job, _audit, **kw)

    def set_params(self, job, _audit=None, _when=None, **kw):     # (the guarded write)
        if _audit and _audit[0] == "job.settings_changed" and not started:
            queue_starts_it(self, job)
        return real_s(self, job, _audit, _when, **kw)
    monkeypatch.setattr(Project, "update_params", update_params)
    monkeypatch.setattr(Project, "set_params", set_params)
    try:
        scheduler.change_settings(prj, j.id, {"b_factor": -77.0})
    except ValueError:
        pass                                     # refused: what a fix does
    p = prj.job(j.id).params
    assert started == [True]
    assert p.get("run_gpus") == [2] and p.get("run_pid") == 4242424, \
        f"the started job's run parameters were overwritten: run_pid {p.get('run_pid')} run_gpus {p.get('run_gpus')}"


def test_a_started_job_is_not_queued_again_when_its_pid_cannot_be_recorded(tmp_path, monkeypatch):
    """scheduler.start's set_run_pid, after the job's process had started, met a catalog locked past BUSY_S and
    raised; api _drive then put the job back in the queue while its process ran, and the next pass started it a second
    time. Now start() never raises once the process exists (the job records its own pid), and _drive re-queues a job
    only when the failure came before its process."""
    import sqlite3
    import subprocess
    import sys
    import celeris as cel
    from celeris.project import Project as P
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("ExportParticles", {}, [], "x")                         # (a CPU job, no inputs)
    prj.set_status(prj.job(j.id), "queued")
    real, procs = subprocess.Popen, []

    def popen(cmd, **kw):                                  # the job's process: a sleeper standing in for it
        if "celeris.scheduler" not in cmd:
            return real(cmd, **kw)
        p = real([sys.executable, "-c", "import time; time.sleep(30)"],
                 **{k: v for k, v in kw.items() if k in ("stdout", "stderr", "start_new_session", "env")})
        procs.append(p)
        return p

    def locked(self, *a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(scheduler.subprocess, "Popen", popen)
    monkeypatch.setattr(P, "set_run_pid", locked)
    try:
        p = cel.open(prj.root)
        started = p._drive(prj.job(j.id))
        assert [s.id for s in started] == [j.id] and len(procs) == 1
        assert prj.job(j.id).status == "running"
        assert p._drive(prj.job(j.id)) == [] and len(procs) == 1          # the next pass: nothing started again
    finally:
        for q in procs:
            q.kill()
            q.wait()


def test_drive_queues_again_a_job_whose_process_never_started(tmp_path, monkeypatch):
    """The other side of the set_run_pid case: a failure before the process exists still puts the claimed job back in the queue."""
    import celeris as cel
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("ExportParticles", {}, [], "x")
    prj.set_status(prj.job(j.id), "queued")

    real = scheduler.subprocess.Popen

    def fails(cmd, **k):
        if "celeris.scheduler" not in cmd:
            return real(cmd, **k)
        raise OSError("no such file: python")
    monkeypatch.setattr(scheduler.subprocess, "Popen", fails)
    with pytest.raises(OSError):
        cel.open(prj.root)._drive(prj.job(j.id))
    assert prj.job(j.id).status == "queued"


def test_a_resumed_job_is_not_reaped_between_its_claim_and_its_start(tmp_path, monkeypatch):
    """A job queued again with its last run's keys (resume_job keeps run_started) is marked running under the
    dashboard's pid by the claim; the reaper (a job-list poll on another thread) read it from that instant as a start
    that failed over a minute ago and marked it failed, and the start then refused it ("stopped while it was being
    started"; a chain member was dropped from its chain). The claim now records its time (run_claimed), which the
    reaper counts from; run_started stays the last run's until the start (a claim stopped before it is no run). The
    poll is made here inside that window, as the start writes its first status."""
    import subprocess
    import sys
    from celeris.project import Project as P
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("ExportParticles", {}, [], "x")
    prj.set_status(prj.job(j.id), "queued")
    last = time.time() - 600
    prj.update_params(prj.job(j.id), run_started=last, run_finished=last + 100)      # (its last run)
    real, procs, real_set, reaped, seen = subprocess.Popen, [], P.set_status, [], []

    def set_status(self, job, status, *a, **k):
        if status == "running" and k.get("pid") == os.getpid() and not reaped:
            seen.append(dict(self.job(job.id).params))      # (the claimed row as the reaper reads it)
            reaped.append(self.reap_stale())                # (between the claim and the start's own write)
        return real_set(self, job, status, *a, **k)

    def popen(cmd, **kw):
        if "celeris.scheduler" not in cmd:
            return real(cmd, **kw)
        q = real([sys.executable, "-c", "import time; time.sleep(60)"],
                 **{k: v for k, v in kw.items() if k in ("stdout", "stderr", "start_new_session", "env")})
        procs.append(q)
        return q
    monkeypatch.setattr(P, "set_status", set_status)
    monkeypatch.setattr(scheduler.subprocess, "Popen", popen)
    try:
        proc = scheduler.start(prj, prj.job(j.id))
        assert reaped == [[]] and procs == [proc]
        assert seen[0]["run_started"] == last and seen[0]["run_finished"] == last + 100    # (not a run yet)
        assert seen[0]["run_claimed"] > last + 500
        jj = prj.job(j.id)
        assert jj.status == "running" and jj.params["run_pid"] == proc.pid and "run_finished" not in jj.params
        assert jj.params["run_started"] > last + 500 and "run_claimed" not in jj.params
    finally:
        for q in procs:
            q.kill()
            q.wait()


def test_a_claim_stopped_before_its_start_is_no_run(tmp_path):
    """A claim keeps the last run's run_started: a job stopped between its claim and its start did not run (a Live
    node's round stopped so - livebranch._baseline - took nothing)."""
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("ExportParticles", {}, [], "x")
    prj.set_status(prj.job(j.id), "queued")
    assert scheduler._claim_token(prj, prj.job(j.id))
    jj = prj.job(j.id)
    assert jj.status == "running" and "run_started" not in jj.params and jj.params["run_claimed"] > 0
    assert prj.reap_stale() == [] and prj.job(j.id).status == "running"
    prj.update_params(prj.job(j.id), run_claimed=time.time() - 600)          # (its start failed long ago: reaped)
    assert prj.reap_stale() == [j.name]


def test_a_reaper_does_not_fail_a_run_started_after_it_read_the_row(tmp_path, monkeypatch):
    """reap_stale read a dead run, and before its write another reaper failed it, the user resumed it and the queue
    claimed it again: the first reaper's write (only "while running") failed the new claim. It now writes only over
    the run it read (run_pid and run_started; for a start that never came, its claim's run_attempt)."""
    import subprocess
    import sys
    from celeris.project import Project as P
    q = subprocess.Popen([sys.executable, "-c", "pass"])
    q.wait()                                                                # (a process that is gone)
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("ExportParticles", {}, [], "x")
    prj.set_status(prj.job(j.id), "running", pid=q.pid)
    real_summary, moved = P.summary_of, []

    def summary_of(self, job):
        if not moved:                                                       # (between the reaper's read and write)
            moved.append(1)
            other = Project(self.root)
            other.set_status(other.job(job.id), "failed", {}, _when=("running",))
            other.set_status(other.job(job.id), "queued", _when=("failed",))
            assert scheduler._claim_token(other, other.job(job.id))
        return real_summary(self, job)
    monkeypatch.setattr(P, "summary_of", summary_of)
    assert prj.reap_stale() == []
    jj = prj.job(j.id)
    assert moved and jj.status == "running" and jj.params["run_pid"] == os.getpid()
    moved.clear()                                                           # the same for a claim whose start never came:
    old = time.time() - 600                                                 # the second claim is not failed for the first
    prj.update_params(prj.job(j.id), run_started=old, run_claimed=old)
    assert prj.reap_stale() == []
    assert prj.job(j.id).status == "running" and prj.job(j.id).params["run_attempt"] != jj.params["run_attempt"]


def test_a_light_job_starts_on_a_queue_without_gpus(tmp_path, monkeypatch):
    """CUDA_VISIBLE_DEVICES=-1: an export failed with "it asks for 1 GPUs; the queue here has 0"."""
    # (a Celeris folder of its own: a cluster lane in the worker's lanes.yaml, written by a test before it, lets the
    # GPU job go to the cluster and nothing is refused)
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_LANES", raising=False)
    prj = Project(str(tmp_path / "prj"))
    assert scheduler.can_ever_start(prj.new_job("ExportParticles", {}, [], "x"), {})
    with pytest.raises(ValueError, match="the queue here has 0"):
        scheduler.can_ever_start(prj.new_job("Refine3D", {}, [], "y"), {})


def _started_unrecorded(tmp_path, monkeypatch, fail_times=10**6, ignore_term=False):
    """A job started by scheduler.start whose set_run_pid fails fail_times times (a sleeper stands in for its process,
    which in this test never writes its own pid)."""
    import sqlite3
    import subprocess
    import sys
    from celeris.project import Project as P
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("ExportParticles", {}, [], "x")
    prj.set_status(prj.job(j.id), "queued")
    real, procs, real_rec = subprocess.Popen, [], P.set_run_pid
    left = [fail_times]

    def popen(cmd, **kw):
        if "celeris.scheduler" not in cmd:
            return real(cmd, **kw)
        ready = str(tmp_path / "child_ready")               # (written once SIGTERM is ignored)
        code = (f"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); open({ready!r}, 'w').close(); "
                if ignore_term else "import time; ") + "time.sleep(60)"
        p = real([sys.executable, "-c", code, "celeris.scheduler", prj.root, str(j.id)],
                 **{k: v for k, v in kw.items() if k in ("stdout", "stderr", "start_new_session", "env")})
        procs.append(p)
        return p

    def rec(self, *a, **k):
        if left[0] > 0:
            left[0] -= 1
            raise sqlite3.OperationalError("database is locked")
        return real_rec(self, *a, **k)
    monkeypatch.setattr(scheduler.subprocess, "Popen", popen)
    monkeypatch.setattr(P, "set_run_pid", rec)
    proc = scheduler.start(prj, prj.job(j.id))
    assert procs == [proc]
    return prj, j, proc


def test_a_started_job_whose_pid_was_not_recorded_is_not_reaped_nor_resumed_beside_itself(tmp_path, monkeypatch):
    """set_run_pid fails, so the job stays marked running under the dashboard's pid; its child
    writes its own pid late (a movie chain after OWN_PID_WAIT_S, after a cold import); the reaper's _never_started
    read it after 60 s as a start that failed and marked it failed, and a resume (_process_ending: no) started a second
    process beside the first. Now start() keeps the child (scheduler.unrecorded_child) while it lives."""
    monkeypatch.setattr(scheduler, "RECORD_RETRY_S", 3600.0, raising=False)          # (the retry does not come in this test)
    prj, j, proc = _started_unrecorded(tmp_path, monkeypatch)
    try:
        jj = prj.job(j.id)
        assert jj.status == "running" and jj.params["run_pid"] == os.getpid()
        prj.update_params(jj, run_started=time.time() - 600)          # 10 min: past the reaper's 60 s
        assert prj.reap_stale() == [] and prj.job(j.id).status == "running"
        assert scheduler._process_ending(prj, prj.job(j.id))           # resume_job / restart refuse while it lives
        scheduler.stop(prj, prj.job(j.id), grace=2.0)                  # stop ends the child, not the dashboard
        assert prj.job(j.id).status == "cancelled"
        proc.wait(timeout=20)
        assert scheduler.unrecorded_child(prj.root, j.id) is None
        prj.set_status(prj.job(j.id), "running", pid=os.getpid())      # (the mark again, the child gone: reaped)
        prj.update_params(prj.job(j.id), run_started=time.time() - 600)
        assert prj.reap_stale() == [j.name]
    finally:
        proc.kill()
        proc.wait()


def test_a_pid_not_recorded_at_start_is_recorded_by_the_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "RECORD_RETRY_S", 0.2, raising=False)
    prj, j, proc = _started_unrecorded(tmp_path, monkeypatch, fail_times=1)
    try:
        t0 = time.time()
        while prj.job(j.id).params.get("run_pid") != proc.pid and time.time() - t0 < 20:
            time.sleep(0.1)
        assert prj.job(j.id).params["run_pid"] == proc.pid
        while scheduler.unrecorded_child(prj.root, j.id) is not None and time.time() - t0 < 20:
            time.sleep(0.1)
        assert scheduler.unrecorded_child(prj.root, j.id) is None and prj.is_running(prj.job(j.id))
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.skipif(os.name == "nt", reason="Windows ends a process at once: no SIGTERM, no grace")
@pytest.mark.parametrize("retry_fails", [False, True])
def test_a_job_stopped_before_the_retry_stays_held_while_its_child_ends(tmp_path, monkeypatch, retry_fails):
    """The retry forgot the child when no job was "running" under the dashboard's pid -
    a job stopped within RECORD_RETRY_S, its child still in the SIGTERM grace, could then be deleted / cleared. The
    entry now goes only when the child has ended or a job records its pid (the retry records it for a stopped job
    too).
    The retry runs when the test lets it (its thread started after the stop), not by the wall clock: a 2 s timer and a
    clock started before the project's first job (the job registry's cold import, a loaded gate host) let the checks run
    before the retry had."""
    import threading
    real_later, later = scheduler._record_later, []
    monkeypatch.setattr(scheduler, "_record_later", lambda *a: later.append(a))
    prj, j, proc = _started_unrecorded(tmp_path, monkeypatch, fail_times=2 if retry_fails else 1, ignore_term=True)
    try:
        t0 = time.time()
        while not os.path.exists(tmp_path / "child_ready") and time.time() - t0 < 30:
            time.sleep(0.02)                                # (the child ignoring SIGTERM: its grace)
        assert os.path.exists(tmp_path / "child_ready") and prj.job(j.id).params["run_pid"] == os.getpid()
        assert len(later) == 1                              # start() handed the pid to the retry
        scheduler.stop(prj, prj.job(j.id), grace=60.0)      # before the retry
        assert prj.job(j.id).status == "cancelled" and proc.poll() is None
        monkeypatch.setattr(scheduler, "RECORD_RETRY_S", 0.0, raising=False)
        before = set(threading.enumerate())
        real_later(*later[0])                               # the retry runs now
        for t in set(threading.enumerate()) - before:
            if t.name == "record-pid":
                t.join(timeout=60)
                assert not t.is_alive()
        assert proc.poll() is None                          # still in its grace
        if not retry_fails:
            assert prj.job(j.id).params["run_pid"] == proc.pid
        for act in (lambda: prj.clear_run(j.id), lambda: prj.delete_job(j.id)):
            with pytest.raises(ValueError, match="still"):
                act()
        assert os.path.isdir(prj.job(j.id).path) and prj.job(j.id).status == "cancelled"
    finally:
        proc.kill()
        proc.wait()
    assert scheduler.unrecorded_child(prj.root, j.id) is None
    prj.delete_job(j.id)                                    # its process gone: goes ahead
    assert prj.job(j.id).status == "deleted"
