# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""GPU memory between jobs that one process runs (a cluster node's chain segments: cluster.run_node; api inline and MCP
runs: scheduler.run_job). A job's last tensors are freed when its function returns - after its own release_cache - so
they stay in PyTorch's allocator cache, which the next job's plan (engine.gpu_free, from the GPU's free memory) counts
as used; tensors in reference cycles wait for the cyclic collector. EMPIAR-10216's chain on one node: the Reconstruct
after a CtfRefine started with 18.3 of 30 GB free, the Refine3D after a Polish with 15.1 GB (working box 474 px instead
of 604, Nyquist 2.09 A instead of 1.64 A).

The GPU is stood in by a ledger: memory the first job frees as it returns stays cached (6 GB) until the cache is
emptied, and an object of it left in a reference cycle holds 12 GB until it is collected (the cyclic collector off, as
between two automatic collections). The next job's budget must be the one the first job started with, and the node's
log says what was released and what the segment starts with. CPU, ~10 s.

    CELERIS_DEVICE=cpu pytest -q tests/test_chain_gpu_memory.py
"""
import gc
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_thread_exit import clean_exit, run_script  # noqa: E402

TOTAL, HELD, CACHED = 32e9, 12e9, 6e9

LEDGER = """
import gc
from celeris import engine, gpu
TOTAL, HELD, CACHED = {total!r}, {held!r}, {cached!r}
held, cached = [0.0], [0.0]
class Hog:
    '''A job's GPU tensors: freed into the allocator's cache (cycle=True: left in a reference cycle - frames of a kept
    traceback, objects pointing at each other - until the cyclic collector runs).'''
    def __init__(self, n, cycle):
        self.n = n
        if cycle:
            self.me = self
        held[0] += n
    def __del__(self):
        held[0] -= self.n
        cached[0] += self.n
def empty():
    cached[0] = 0.0
gpu.used_devices = lambda: [0]
gpu.mem_get_info = lambda dev: (int(TOTAL - held[0] - cached[0]), int(TOTAL))
gpu.empty_cache = empty
gpu.empty_host_cache = lambda: None
gc.disable()
""".format(total=TOTAL, held=HELD, cached=CACHED)


def test_a_chain_segment_starts_with_the_memory_the_last_one_left(tmp_path):
    body = LEDGER + f"""
import json, os, shutil, sqlite3
from celeris import cluster, scheduler
from celeris.project import Project
root = {str(tmp_path / "prj")!r}
prj = Project(root)
a = prj.new_job("MaskCreate", {{}}, [], "first")
b = prj.new_job("MaskCreate", {{}}, [a], "second")
cdir = os.path.join(prj.job(a.id).path, "cluster")
os.makedirs(cdir, exist_ok=True)
src, dst = sqlite3.connect(os.path.join(root, "project.db")), sqlite3.connect(os.path.join(cdir, "catalog.db"))
src.backup(dst)
src.close(); dst.close()
budgets = {{}}
def fake_run_job(project, job, log, auto_select, chain, keys):
    j = project.job(job)
    budgets[j.label] = engine.gpu_free("cuda:0")
    if j.label == "first":
        Hog(HELD, True)           # left behind in a cycle when the job returns
        keep = Hog(CACHED, False)     # freed as the job returns: cached
    project.set_status(project.job(j.id), "finished", {{}})
scheduler._run_job = fake_run_job
rc = cluster.run_node(root, a.id, [a.id, b.id])
print("BUDGETS", json.dumps(budgets), "RC", rc, "HELD", held[0] + cached[0], flush=True)
print("DONE", flush=True)
"""
    r = run_script(tmp_path, body)
    clean_exit(r)
    line = next(x for x in r.stdout.splitlines() if x.startswith("BUDGETS"))
    import json
    budgets = json.loads(line.split("BUDGETS ", 1)[1].split(" RC")[0])
    assert budgets["second"] == budgets["first"], (budgets, r.stdout[-3000:])
    assert " RC 0 " in line and "HELD 0.0" in line, line
    assert "[cluster] GPU memory after the last segment: GPU 0: 32.0 of 32.0 GB free (+18.0 GB released)" in r.stdout
    assert "[cluster] GPU memory before" in r.stdout and "second" in r.stdout


def test_jobs_run_one_after_another_in_one_process(tmp_path, monkeypatch):
    """The same through scheduler.run_job alone (api inline=True, MCP): the next job's budget is not shrunk."""
    from celeris import engine, gpu, scheduler
    from celeris.project import Project
    held, cached = [0.0], [0.0]

    class Hog:
        def __init__(self, n, cycle):
            self.n = n
            if cycle:
                self.me = self
            held[0] += n

        def __del__(self):
            held[0] -= self.n
            cached[0] += self.n
    monkeypatch.setattr(gpu, "used_devices", lambda: [0])
    monkeypatch.setattr(gpu, "mem_get_info", lambda dev: (int(TOTAL - held[0] - cached[0]), int(TOTAL)))
    monkeypatch.setattr(gpu, "empty_cache", lambda: cached.__setitem__(0, 0.0))
    monkeypatch.setattr(gpu, "empty_host_cache", lambda: None)
    budgets = []

    def fake(project, job, log, auto_select, chain, keys):
        budgets.append(engine.gpu_free("cuda:0"))
        Hog(HELD, True)
        keep = Hog(CACHED, False)  # noqa: F841 - freed as the job returns
    monkeypatch.setattr(scheduler, "_run_job", fake)
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("MaskCreate", {}, [], "m")
    was = gc.isenabled()
    gc.disable()
    try:
        scheduler.run_job(prj, j, log=lambda *a: None, auto_select=False)
        assert held[0] + cached[0] == 0.0
        assert gpu.last_release[0][2] - gpu.last_release[0][1] == pytest.approx(HELD + CACHED, abs=1)
        scheduler.run_job(prj, j, log=lambda *a: None, auto_select=False)
    finally:
        if was:
            gc.enable()
    assert budgets[0] == budgets[1], budgets
    assert "+18.0 GB released" in gpu.describe_release()
