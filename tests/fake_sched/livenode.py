# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A cluster node's Python for the Live-on-a-cluster tests (tests/test_live_cluster.py): the lane's `python` is
`<python> tests/fake_sched/livenode.py`, so the fake scheduler's script runs `... livenode.py -u -m celeris.cluster run
ROOT JOB --chain ...`. It runs the real node runner (cluster.main: the catalog copy, the inbox, progress.db, exit.json,
the time limit) with the heavy parts replaced, as tests/test_live_continuous.py does in one process: pipeline._run
(every movie of a pass: a micrograph, picks and LIVENODE_PER particles), the Class2D session (a round = a call; classes
written), a refinement round (a particles table and a map), and short polls.

    LIVENODE_PER        particles per micrograph (default 30)
    LIVENODE_LOG        a file each round / pass is appended to as a JSON line (type, job, what) for the test to read
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import numpy as np                                   # noqa: E402

from celeris import cluster, jobs as J, pipeline as pl   # noqa: E402

PER = int(os.environ.get("LIVENODE_PER") or 30)


def note(**kw):
    p = os.environ.get("LIVENODE_LOG")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(kw, t=time.time(), pid=os.getpid())) + "\n")


def fake_run(project, jobs, todo, log=print, stop=None, progress=None, finish_jobs=True):
    rng = np.random.default_rng(int(time.time() * 1e6) % 2**32)
    note(type="movies", jobs=[j.id for j in jobs], movies=[int(m) for m in todo])
    for m in todo:
        for j in jobs:
            j = project.job(j.id)
            if j.type == "MotionCtf":
                path = j.per_movie("Micrographs", project.movie(m), ".mrc")
                project.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
                project.add_micrograph(j, m, path, 1.0, (64, 64))
            elif j.type == "Pick":
                project.add_picks(j, m, dict(xy_a=rng.uniform(100, 4000, (PER, 2)), score=rng.uniform(0, 1, PER)),
                                  np.ones(PER, bool), 0.1)
            else:               # (a jittered grid 300 A apart: no duplicates)
                g = np.arange(PER)
                xy = np.stack([200 + 300 * (g % 12), 200 + 300 * (g // 12)], 1) + rng.uniform(-20, 20, (PER, 2))
                project.add_particles(j, m, xy, rng.standard_normal((PER, 8, 8)).astype(np.float32), 4.0,
                                      columns=dict(score=rng.uniform(0, 1, PER).astype(np.float32)))
    return dict(processed=len(todo))


def fake_finish(project, job, status="finished"):
    project.set_status(project.job(job.id), status, dict(project.summary_of(job), status=status))


class _Clf:
    history: list = []
    pop_live = None
    bmax = 8

    def __init__(self):
        self.p = type("P", (), {"n_iter": 25})()        # a Live round sets its iterations (class2d_iterations)

    def class_images(self):
        return np.ones((2, 8, 8), np.float32)


class _Ses:
    def __init__(self, job, src):
        self.job, self.src, self.clf = job, src, _Clf()

    def classify(self, name, K, seeds, init_from):
        note(type="class2d", job=self.job.id, n=int(self.src.N), init=init_from is not None)


def fake_results(project, job, s, ses, src, *a, **k):
    project.write_mrc(job.out("classes.mrcs"), np.ones((2, 8, 8), np.float32), 1.0)
    return dict(particles=int(src.N), classes=2, table=[])


def fake_round(project, job, log, s, inputs, known_halves=None, directional=True):
    pj = inputs[0]
    n = int(project.summary_of(pj).get("particles") or 40)
    uid = np.arange(n, dtype=np.int64) + 1000
    project.table(job, "particles").write(dict(uid=uid, half=J.uid_half(uid)), np.zeros(n, np.int64))
    with open(os.path.join(job.path, "map.mrc"), "w", encoding="utf-8") as f:
        f.write(f"select {pj.id}")
    note(type="refine", job=job.id, select=pj.id, n=n)
    return dict(particles=n, resolution_a=10.0 - 0.001 * n, validation=dict(status="verified"))


pl._run = fake_run
pl.finish = fake_finish
pl.LIVE_POLL_S = 0.2
pl.LIVE_REFRESH_S = 0.0
from celeris import jobs_class2d, jobs_initial, jobs_hetero, jobs_refine3d, jobs_sources  # noqa: E402
# (split: each module using a name binds its own, so each gets the fake)
J.LIVE_2D_POLL_S = jobs_class2d.LIVE_2D_POLL_S = 0.2
J.LIVE_3D_POLL_S = jobs_refine3d.LIVE_3D_POLL_S = 0.2
J._session = jobs_sources._session = jobs_class2d._session = jobs_initial._session = \
    lambda project, job, src, *a, **k: (_Ses(job, src), {})
J._class2d_results = jobs_class2d._class2d_results = fake_results
J._refine3d_round = jobs_refine3d._refine3d_round = fake_round
J.release_cache = jobs_class2d.release_cache = jobs_initial.release_cache = jobs_refine3d.release_cache = \
    jobs_hetero.release_cache = lambda: None
J._directional_now = jobs_refine3d._directional_now = lambda project, job, summ, log=print: summ
cluster.PUBLISH_S = 0.5
cluster.INBOX_READ_S = 0.2

if __name__ == "__main__":
    # as the lane's real command `python -u -m celeris.cluster run ...`: the module runs as __main__ (runpy), a second
    # copy beside the celeris.cluster imported above, which the jobs' loops read (its NODE_END: the time limit)
    import runpy
    args = sys.argv[1:]
    while args and args[0] in ("-u", "-m", "celeris.cluster"):
        args = args[1:]
    sys.argv = [os.path.join(os.path.dirname(HERE), "..", "celeris", "cluster.py")] + args
    runpy.run_module("celeris.cluster", run_name="__main__", alter_sys=True)
