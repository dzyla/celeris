# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The resource monitor (monitor.py, /api/project/monitor, web/monitor.js): nvidia-smi parsed (a stand-in on PATH),
a node's GPUs limited to CUDA_VISIBLE_DEVICES, the jobs on each GPU, this machine's samples through the endpoint, and a
job on a fake Slurm lane whose node runner samples its node into cluster/resources.json, shown per lane with its
wait, node and samples. CPU (CELERIS_DEVICE=cpu), ~20 s.

    CELERIS_DEVICE=cpu pytest -q tests/test_monitor.py
"""
import json
import os
import stat
import sys
import time

import pytest

from celeris import cluster, gpu, lanes, monitor, scheduler
from celeris.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FAKE = os.path.join(HERE, "fake_sched")
needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

SMI = """#!{py}
import sys
a = " ".join(sys.argv[1:])
if "--query-gpu" in a:
    print("0, GPU-test-a, Test GPU A, 87, 12288, 16384, 61, 250.5, 300.00")
    print("1, GPU-test-b, Test GPU B, [N/A], 1024, 16384, 40, [N/A], 300.00")
elif "--query-compute-apps" in a:
    print("{pid}, GPU-test-a, 4096")
"""


@pytest.fixture
def fake_smi(tmp_path, monkeypatch):
    d = tmp_path / "bin"
    d.mkdir()
    f = d / "nvidia-smi"
    f.write_text(SMI.format(py=sys.executable, pid=os.getpid()), encoding="utf-8")
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(d) + os.pathsep + os.environ["PATH"])
    return f


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in nvidia-smi is a script")
def test_gpu_sample_and_visible_devices(fake_smi):
    g = monitor.gpu_sample()
    assert [x["index"] for x in g] == [0, 1] and g[0]["name"] == "Test GPU A"
    assert g[0]["util"] == 87 and g[0]["mem_used_gb"] == 12.0 and g[0]["mem_total_gb"] == 16.0
    assert g[0]["temp_c"] == 61 and g[0]["power_w"] == 250.5 and g[1]["util"] is None and g[1]["power_w"] is None
    assert g[0]["procs"] == [dict(pid=os.getpid(), mem_gb=4.0)] and g[1]["procs"] == []
    assert "uuid" not in json.dumps(g).lower() and "GPU-test" not in json.dumps(g)      # never kept or sent
    assert [x["index"] for x in monitor.gpu_sample("1")] == [1]                          # a node's job: its GPUs
    assert [x["index"] for x in monitor.gpu_sample("GPU-test-b")] == [1]
    assert [x["index"] for x in monitor.gpu_sample("5")] == [0, 1]                       # renumbered by a cgroup


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in nvidia-smi is a script")
def test_jobs_on_gpus_and_the_endpoint(tmp_path, fake_smi):
    from fastapi.testclient import TestClient
    from celeris import webapp
    p = Project(str(tmp_path / "prj"))
    a = p.new_job("Refine3D", {}, [], "a")
    b = p.new_job("Class3D", {}, [], "b")
    for j in (a, b):
        p.set_status(j, "running")
    p.update_params(a, run_pid=os.getpid(), run_gpus=[0, 1])        # its process is on GPU 0 (nvidia-smi)
    p.update_params(b, run_pid=999999, run_gpus=[1])                 # no process listed: its recorded GPU
    on = monitor.jobs_on_gpus(p, monitor.gpu_sample())
    assert [x["job"] for x in on[0]] == [a.name] and on[0][0]["mem_gb"] == 4.0
    assert [x["job"] for x in on[1]] == [b.name]
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    H = {"x-celeris-project": p.root}
    d = c.get("/api/project/monitor", headers=H).json()
    assert d["last"]["gpus"][0]["jobs"][0]["job"] == a.name and d["last"]["gpus"][0]["util"] == 87
    assert d["last"]["mem_total_gb"] > 0 and d["history"] and d["history"][-1]["gpu"][0] == [87, 12.0]
    assert d["disks"][0]["label"] == "project" and d["disks"][0]["free_gb"] > 0 and d["lanes"] == []
    assert "GPU-test" not in json.dumps(d)
    brief = c.get("/api/project/monitor", params=dict(brief=1), headers=H).json()
    assert "lanes" not in brief and len(brief["history"]) <= 40


def test_a_process_tree_and_what_it_uses():
    """A child and its own child are found from the parents (/proc, ps, Windows' process list), with CPU time and memory;
    once ended they are gone."""
    import subprocess
    code = ("import subprocess, sys\np = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)\n"
            "x = bytearray(60_000_000)\nprint(p.pid, flush=True)\nsys.stdin.readline()\np.stdin.close()\np.wait()")
    q = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        grandchild = int(q.stdout.readline())
        tree = monitor.proc_tree(q.pid, monitor._children())
        assert tree[0] == q.pid and grandchild in tree and os.getpid() not in tree
        cpu, gb = monitor.tree_usage(tree)
        assert cpu >= 0 and 0.06 < gb < 5
        assert {q.pid, grandchild} <= set(monitor.proc_tree(os.getpid(), monitor._children()))
    finally:
        q.communicate("\n", timeout=30)
    assert grandchild not in monitor.proc_tree(os.getpid(), monitor._children())


def test_node_sampler_writes_resources(tmp_path):
    path = str(tmp_path / "resources.json")
    s = monitor.NodeSampler(path, interval=0.05, keep=3)
    x = sum(i * i for i in range(300000))                            # some CPU for the job's own share
    for _ in range(5):
        s.sample()
    s.write()
    d = json.load(open(path, encoding="utf-8"))
    assert d["host"] and d["cpus"] == os.cpu_count() and len(d["samples"]) == 3 and x
    last = d["samples"][-1]
    assert last["mem_total_gb"] > 0 and last["job_mem_gb"] > 0 and last["job_cores"] >= 0 and (last["load"] or os.name == "nt")


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@needs_device
def test_cluster_jobs_show_their_lane_wait_and_node(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.setenv("PATH", FAKE + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_SCHED_DIR", str(tmp_path / "sched"))
    monkeypatch.setenv("FAKE_SCHED_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "1.5")
    monkeypatch.setattr(cluster, "PUBLISH_S", 1.0)
    monkeypatch.setattr(cluster, "SETTLE_S", 0.0)
    cluster._asked.clear()
    cluster._seen.clear()
    sys.path.insert(0, HERE)
    from test_cluster import _lane, _refinement
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    cluster.submit_ready(p, log=lambda *a: None)
    cluster.poll(p, force=True, log=lambda *a: None)
    (ln,) = monitor.cluster_jobs(p)
    assert ln["lane"] == "fake" and ln["kind"] == "slurm"
    (row,) = ln["jobs"]
    assert row["job"] == p.job(j.id).name and row["state"] in ("pending", "running") and row["cluster_id"]
    assert row["wait_s"] is not None and row["wait_s"] >= 0
    t0 = time.time()
    while time.time() - t0 < 120 and p.job(j.id).status == "running":
        cluster.poll(p, force=True, log=lambda *a: None)
        time.sleep(0.3)
    assert p.job(j.id).status == "finished"
    res = json.load(open(os.path.join(cluster.cluster_dir(p.job(j.id)), "resources.json"), encoding="utf-8"))
    assert res["host"] and res["samples"] and res["samples"][0]["mem_total_gb"] > 0     # sampled on "the node"
    assert monitor.cluster_jobs(p) == []                              # ended: no longer on the lane


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in nvidia-smi is a script")
def test_a_cpu_installation_shows_no_gpu(tmp_path, fake_smi, monkeypatch):
    """A CPU-only installation on a machine with GPUs showed their load in the header ("GPUs 83 %") and a "GPU on this
    machine" section on every form (Import movies too), though none of its jobs uses them. With gpu.cpu_install the
    monitor lists no GPU and the lanes answer says cpu_install, which compute.js's gpuShareHtml reads."""
    import shutil
    import subprocess
    from fastapi.testclient import TestClient
    from celeris import webapp
    monkeypatch.setattr(gpu, "cpu_install", lambda: True)
    p = Project(str(tmp_path / "prj"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    H = {"x-celeris-project": p.root}
    assert c.get("/api/project/monitor", headers=H).json()["last"]["gpus"] == []
    assert c.get("/api/project/lanes", headers=H).json()["cpu_install"] is True
    if not shutil.which("node"):
        return
    js = open(os.path.join(REPO, "celeris", "web", "compute.js"), encoding="utf-8").read()
    i = js.index("function gpuShareHtml(")
    fn = js[i:js.index("\nfunction gpuShareValue", i)]
    script = fn + r"""
const assert = require('node:assert/strict');
const esc = String, laneField = () => ({label: 'l', help: 'h'});
let LANES = {cpu_install: true, cpu_jobs: []};
assert.equal(gpuShareHtml('MotionCtf', {}), '');
LANES = {cpu_install: false, cpu_jobs: ['Select']};
assert.equal(gpuShareHtml('Import', {}), '');
assert.equal(gpuShareHtml('Select', {}), '');
assert.match(gpuShareHtml('MotionCtf', {}), /GPU on this machine/);
"""
    subprocess.run(["node"], input=script, text=True, encoding="utf-8", check=True, timeout=20)


def test_cpu_install_reads_the_build_not_the_machine(monkeypatch):
    """CELERIS_DEVICE decides when set; else the PyTorch build (a CUDA build is not a CPU installation)."""
    f = gpu.cpu_install.real
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    assert f() is True
    monkeypatch.setenv("CELERIS_DEVICE", "cuda")
    assert f() is False
    monkeypatch.delenv("CELERIS_DEVICE")
    monkeypatch.setattr(gpu.torch.version, "cuda", "12.8")
    assert f() is False
    monkeypatch.setattr(gpu.torch.version, "cuda", None)
    monkeypatch.setattr(gpu.torch.version, "hip", None)
    monkeypatch.setattr(gpu.torch, "__version__", "2.15.0+cpu")
    monkeypatch.setattr(gpu.sys, "platform", "linux")
    assert f() is True
