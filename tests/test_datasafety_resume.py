# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data-safety regression tests (resume).

pipeline.verify_tail checks the job's last RESUME_CHECK (3) micrographs by the catalog's
`created`, i.e. the tail of ONE writer. A movie chain split into cluster parts (movie_parts) has one writer per part,
and the parts go on after one of them dies: when a node is lost (its BeeGFS / NFS client had renamed the file but not
written the data back - write_mrc does not fsync - the case the docstring names), that part's last micrographs are
older than the other parts' newest rows and are never checked; Resume keeps a micrograph cut short (and the Pick /
Extract made from it). Also clock skew between nodes orders `created` by node clock. Expected: the tail of each part
(or of each writer) is checked.

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_resume.py
"""
import numpy as np
import pytest
import time

from celeris import pipeline
from test_live_control import _new_movie, _session



def test_a_lost_parts_tail_is_checked(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path, n_movies=2)     # part 1 (lost node): movies 1, 2
    rng = np.random.default_rng(7)
    lost = p.micrographs(mc)
    victim = int(lost["movie_id"].max())                            # part 1's last micrograph
    path = p.abs(lost.set_index("movie_id").loc[victim, "path"])
    time.sleep(0.02)
    for k in range(4):                                              # part 2 goes on: 4 newer micrographs
        _new_movie(p, imp, mc, pk, ex, folder, f"n{k}.tif", rng)
        time.sleep(0.01)
    with open(path, "r+b") as f:                                    # the lost node's file: renamed, data not written
        f.truncate(1024 + 100)
    from celeris.moviejobs import truncated
    assert truncated(path)
    import json
    import os
    from celeris import cluster
    p.update_params(p.job(mc.id), run_device="cluster", cluster_head=mc.id, cluster_ids=["11", "12"],
                    cluster_parts=2)                                # the split chain's record: each part's movies
    shares = [[int(m) for m in lost["movie_id"]], [int(m) for m in p.micrographs(mc)["movie_id"]
                                                   if int(m) not in set(lost["movie_id"].astype(int))]]
    for k, mv in enumerate(shares):
        os.makedirs(cluster.part_dir(p.job(mc.id), k), exist_ok=True)
        with open(os.path.join(cluster.part_dir(p.job(mc.id), k), "movies.json"), "w", encoding="utf-8") as f:
            json.dump(dict(movies=mv), f)
    p.set_status(p.job(mc.id), "failed", dict(error="part 1 of 2: cluster job 11 the cluster no longer lists it"))
    r = pipeline.verify_tail(p, p.job(mc.id), log=lambda *a: None)
    assert victim in r["redone_ids"], ("a micrograph cut short is kept by Resume:", r)


def test_a_pid_used_again_by_another_job_process_does_not_hold_up_a_resume(tmp_path):
    """scheduler._process_ending (resume / restart refuse while a job's old
    process still ends) trusted the pid when its command line named celeris.scheduler and the project, without the
    start-time check Project._process_lives makes (run_proc): a later job process of the same project given the same
    pid kept the old job's resume refused until that unrelated job ended."""
    import socket
    import subprocess
    import sys
    from celeris import scheduler
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("MotionCtf", {}, [], "m")
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "celeris.scheduler", prj.root])
    try:
        from celeris import catalogdb
        for _ in range(50):                       # (its start time, once /proc has it)
            if catalogdb._proc_start(other.pid) is not None:
                break
            time.sleep(0.05)
        start = catalogdb._proc_start(other.pid)
        prj.update_params(prj.job(j.id), run_pid=other.pid, run_host=socket.gethostname(),
                          run_proc=dict(pid=other.pid, start=start - 1000))     # (the old process: started earlier)
        prj.set_status(prj.job(j.id), "failed", dict(error="x"))
        assert not scheduler._process_ending(prj, prj.job(j.id)), "a reused pid was taken for the job's own process"
        prj.update_params(prj.job(j.id), run_proc=dict(pid=other.pid, start=start))
        assert scheduler._process_ending(prj, prj.job(j.id))               # (its own process: still ending)
    finally:
        other.kill()
        other.wait()
