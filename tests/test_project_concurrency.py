# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Jobs created by several processes at the same moment get distinct ids (CPU, a few seconds). Three refinements
launched together on one project once failed with "UNIQUE constraint failed: jobs.id": the counter was read before
the write lock was taken."""
import multiprocessing as mp
import os

from celeris.project import Project

HANG_S = 600.0     # a hang guard: the waits return as soon as the work ends (4-core runners are slower)


def _make(root, i, q, bar):
    p = Project(root)
    bar.wait()                                       # all processes start creating at the same moment
    for k in range(10):
        q.put(p.new_job("Sharpen", {}, label=f"c{i}_{k}").id)


def test_concurrent_new_job(tmp_path):
    Project(str(tmp_path))
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    bar = ctx.Barrier(8)
    ps = [ctx.Process(target=_make, args=(str(tmp_path), i, q, bar)) for i in range(8)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(HANG_S)
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    ids = sorted(q.get() for _ in range(80))
    assert ids == list(range(1, 81)), ids


def test_inputs_added_at_once_are_both_kept(tmp_path):
    """add_inputs while another connection adds an input in a write not yet committed: both stay. Read before the
    write lock, the other one's input was put back out by the second write."""
    import json
    import threading
    import time

    from celeris import catalogdb
    p = Project(str(tmp_path))
    a, b, x = (p.new_job("Sharpen", {}, label=n) for n in ("a", "b", "x"))
    stale = p.job(x.id)
    c = catalogdb.connect(p.db_path)
    c.execute("BEGIN IMMEDIATE")                             # the other writer, not committed yet
    have = json.loads(c.execute("SELECT inputs FROM jobs WHERE id=?", (x.id,)).fetchone()[0] or "[]")
    c.execute("UPDATE jobs SET inputs=? WHERE id=?", (json.dumps(have + [a.id]), x.id))
    th = threading.Thread(target=lambda: p.add_inputs(stale, b), daemon=True)
    th.start()
    time.sleep(0.5)                                          # (add_inputs waits for the lock meanwhile)
    c.commit()
    c.close()
    th.join(HANG_S)
    assert not th.is_alive()
    assert set(p.job(x.id).inputs) >= {a.id, b.id}, p.job(x.id).inputs


def test_a_job_marked_running_from_an_older_read_keeps_what_others_wrote_since(tmp_path):
    """set_status(job, "running") wrote the job's whole parameters from the
    caller's Job object. A job process reads its Job before its queue records run_oom_kills (set_run_pid just after the
    process starts, or later when the catalog was busy: _record_later), then marks itself running: the count was put
    back to nothing, and the reaper could not say "out of memory". The same write dropped the annealing policy
    scheduler._pin_settings had just written for an older Refine3D (it writes through a fresh read). Now the start
    writes only its own keys."""
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Refine3D", dict(sym="C1"), [], "r")
    prj.set_status(prj.job(j.id), "queued")
    mine = prj.job(j.id)                                         # the job process's read, before the queue's record
    Project(prj.root).set_run_pid([j.id], os.getpid(), oom_kills=3)
    prj.update_params(prj.job(j.id), anneal_policy=2)            # (another fresh-read write: _pin_settings')
    prj.set_status(mine, "running")
    p = prj.job(j.id).params
    assert p.get("run_oom_kills") == 3 and p.get("anneal_policy") == 2, p
    assert p["run_pid"] == os.getpid() and "run_finished" not in p and mine.params.get("run_oom_kills") == 3
    prj.set_status(prj.job(j.id), "failed", {})
    assert "run_finished" in prj.job(j.id).params
    prj.set_status(prj.job(j.id), "running")                     # a new run: the old end time goes
    assert "run_finished" not in prj.job(j.id).params


def test_the_never_started_reap_does_not_write_over_a_run_that_ended(tmp_path, monkeypatch):
    """reap_stale's second case (a job marked running by this process whose start
    seems to have failed) wrote failed without the condition its first case has (_when running): a job that finished
    meanwhile - its process recorded its pid late and ended - was marked failed over its result."""
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Sharpen", {}, [], "s")
    prj.set_status(prj.job(j.id), "running")

    def never_started(self, job, after_s=60.0):     # the run ends while the reaper looks at it
        Project(self.root).set_status(Project(self.root).job(job.id), "finished", dict(done=True))
        return True
    monkeypatch.setattr(Project, "is_running", lambda self, job: True)
    monkeypatch.setattr(Project, "_never_started", never_started)
    out = prj.reap_stale()
    assert prj.job(j.id).status == "finished" and out == [], (prj.job(j.id).status, out)


def test_a_new_projects_file_is_never_left_cut_short(tmp_path, monkeypatch):
    """A new project's project.json was written in place (open "w" + json.dump),
    without the lock and the rename every other writer of it uses (projectfile.change): a process ended while writing
    it left a file cut short, which every later change (sample, presets, lanes, scratch) then refused as Unreadable,
    and a writer that created it meanwhile had its key written over."""
    import json
    from celeris import projectfile
    real = json.dump
    hit = []

    def dump(obj, fh, *a, **k):                  # the process ends half way through the first write
        if not hit and isinstance(obj, dict) and "created" in obj:
            hit.append(1)
            fh.write('{"name": "p", "crea')
            raise KeyboardInterrupt
        return real(obj, fh, *a, **k)
    monkeypatch.setattr(json, "dump", dump)
    root = str(tmp_path / "p")
    try:
        Project(root)
    except KeyboardInterrupt:
        pass
    monkeypatch.undo()
    assert hit
    Project(root)                                # opened again
    projectfile.change(root, lambda d: d.update(sample=dict(name="x")))
    d = projectfile.read(root)
    assert d.get("sample") == dict(name="x") and "created" in d, d
