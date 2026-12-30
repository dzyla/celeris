# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's process never starts the GPU backend (gpu.host_only): on WSL2 even torch.cuda.is_available() kept
/dev/dxg and a driver thread for the process's life, and dashboards running for days slowed Windows' own GPU work. The real
dashboard (webapp.main) runs in a process whose torch entry points raise and record (no GPU needed: on a CPU machine the
check is the call, not the device), with the fake nvidia-smi and a queued job run by tests/fake_gpu/fakejob.py. Also: a
dashboard that cannot bind its port ends before its loops start, a second dashboard on the same project is refused, the
model editor's worker ends to give a GPU back.

    pytest -q tests/test_dashboard_no_gpu.py
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from celeris import catalogdb, gpu, gpulock, selfupdate, webapp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(REPO, "tests", "fake_gpu")
sys.path.insert(0, os.path.join(REPO, "tests"))

GUARD = r'''
import os, sys, traceback
import torch

GUARD_FILE = os.environ["GUARD_FILE"]


def guard(name, f):
    def g(*a, **k):
        with open(GUARD_FILE, "a", encoding="utf-8") as fh:
            fh.write(name + "\n" + "".join(traceback.format_stack()) + "\n")
        raise RuntimeError(name + ": the dashboard's process started the GPU backend")
    return g


torch.cuda._lazy_init = guard("torch.cuda._lazy_init", torch.cuda._lazy_init)
torch._C._cuda_getDeviceCount = guard("cudaGetDeviceCount", getattr(torch._C, "_cuda_getDeviceCount", None))
torch.cuda.is_available = guard("torch.cuda.is_available", torch.cuda.is_available)
torch.cuda.device_count = guard("torch.cuda.device_count", torch.cuda.device_count)
if hasattr(torch, "xpu"):
    torch.xpu.is_available = guard("torch.xpu.is_available", torch.xpu.is_available)
from celeris import selfupdate, webapp
selfupdate.PYTHON = sys.executable
sys.executable = os.path.join(os.environ["FAKE_GPU_DIR"], "python")    # (job processes: fakejob.py)
webapp.main(sys.argv[1:])
'''


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(port, path, timeout=30):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return r.status, r.read()


def _gpu_files(pid):
    """GPU device files the process has open (Linux): /dev/dxg (WSL2), /dev/nvidia*, /dev/kfd and /dev/dri/renderD*
    (ROCm)."""
    out = []
    try:
        for f in os.listdir(f"/proc/{pid}/fd"):
            try:
                t = os.readlink(f"/proc/{pid}/fd/{f}")
            except OSError:
                continue
            if "dxg" in t or t.startswith(("/dev/nvidia", "/dev/kfd", "/dev/dri/renderD")):
                out.append(t)
    except OSError:
        pass
    return out


@pytest.fixture
def dash_env(tmp_path, monkeypatch):
    import fidelity_project
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")       # (the project is made here, on the CPU)
    root = tmp_path / "proj"
    d = fidelity_project.build(str(root))
    smi = tmp_path / "smi.json"
    smi.write_text(json.dumps(dict(gpus=[{"index": 0, "uuid": "GPU-aaaaaaaa-0000", "name": "Fake 0", "memory.used": 500,
                                          "memory.free": 15500, "memory.total": 16000, "utilization.gpu": 0,
                                          "temperature.gpu": 40, "power.draw": 10, "power.limit": 100}], apps=[])),
                   encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("CELERIS_DEVICE", "CUDA_VISIBLE_DEVICES",
                                                            "CELERIS_QUEUE_GPUS", "CELERIS_GPUS",
                                                            webapp.PORT_ENV, webapp.LISTEN_FD_ENV)}
    env.update(PYTHONPATH=REPO, PATH=FAKE + os.pathsep + os.environ["PATH"], FAKE_SMI_FILE=str(smi), FAKE_GPU_DIR=FAKE,
               FAKE_JOB_PYTHON=sys.executable, CELERIS_GPU_LOCKS=str(tmp_path / "locks"), CELERIS_CONFIG_DIR=str(tmp_path / "cfg"),
               CELERIS_PROJECTS=str(tmp_path / "cfg" / "projects.json"), CELERIS_UPDATE_CHECK="off",
               CELERIS_AUDIT_HASH="off", CELERIS_CATALOG_BACKUPS="off", GUARD_FILE=str(tmp_path / "guard.txt"))
    for k in gpulock.BATCH_ENV:
        env.pop(k, None)
    launcher = tmp_path / "launch.py"
    launcher.write_text(GUARD, encoding="utf-8")
    return dict(root=str(root), env=env, launcher=str(launcher), guard=tmp_path / "guard.txt", tmp=tmp_path, jobs=d)


def _start(e, port, workdir):
    return subprocess.Popen([sys.executable, e["launcher"], "--port", str(port), "--workdir", workdir, "--project",
                             e["root"]], env=e["env"], cwd=str(e["tmp"]), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in nvidia-smi is a script")
def test_the_dashboard_never_starts_the_gpu_backend(dash_env):
    e, port = dash_env, _free_port()
    pr = _start(e, port, str(e["tmp"] / "wd"))
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                if _get(port, "/api/project", 5)[0] == 200:
                    break
            except OSError:
                time.sleep(0.5)
        else:
            pr.terminate()
            pytest.fail("the dashboard did not answer: " + pr.communicate(timeout=20)[0])
        r3 = e["jobs"]["r3"].id
        for path in ("/api/project", "/api/project/queue", "/api/project/monitor", "/api/project/monitor?brief=1",
                     f"/api/project/job?job={r3}", f"/api/project/volume?job={r3}", f"/api/project/jobcards?job={r3}",
                     "/api/project/lanes", "/api/project/catalog"):
            try:
                _get(port, path)
            except urllib.error.HTTPError:          # (a parameter this test does not give: answered all the same)
                pass
        m = json.loads(_get(port, "/api/project/machine")[1])
        assert m["kind"] == "cuda" and m["n_gpus"] == 1, m          # (nvidia-smi's, not the backend's)
        assert [g["name"] for g in m["gpus"]] == ["Fake 0"], m
        from celeris.project import Project
        prj, q3 = Project(e["root"]), e["jobs"]["q3"].id
        t0 = time.time()
        while time.time() - t0 < 90 and prj.job(q3).status in ("queued", "running"):
            time.sleep(0.5)
        assert prj.job(q3).status == "finished", prj.summary_of(prj.job(q3))      # (the queue claimed and started it)
        time.sleep(4)                                 # (the loops' next passes: queue, previews, catalog care)
        assert not e["guard"].exists(), e["guard"].read_text(encoding="utf-8")
        assert _gpu_files(pr.pid) == []
        rec = catalogdb.other_dashboard(e["root"])    # (this test's process is not the dashboard: it sees it)
        assert rec is not None and rec["pid"] == pr.pid and str(port) in rec["url"]

        second = _start(e, _free_port(), str(e["tmp"] / "wd2"))
        out = second.communicate(timeout=120)[0]
        assert second.returncode == 0, out                     # (this account's own, proven: that one opened instead)
        assert f"already running at http://127.0.0.1:{port}/project (process {pr.pid}" in out and "--replace" in out, out
    finally:
        pr.terminate()
        try:
            pr.wait(30)
        except subprocess.TimeoutExpired:
            pr.kill()
    assert not e["guard"].exists(), e["guard"].read_text(encoding="utf-8")


def test_a_dashboard_that_cannot_bind_ends_before_its_loops(tmp_path, monkeypatch):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    port = s.getsockname()[1]
    monkeypatch.setattr(gpu, "_HOST", [])             # (main makes its process a host: not the test's)
    monkeypatch.setattr("celeris.webapp_start.free_port", lambda host, first, tries=0: port)     # (taken since it looked)

    def no_create(*a, **k):
        raise AssertionError("create() ran: the loops started without a port")
    monkeypatch.setattr(webapp, "create", no_create)
    monkeypatch.setattr(selfupdate, "needs_supervisor", lambda: False)     # (Windows, macOS: the process that serves, not
                                                                           # the one that only starts it again)
    for k in (webapp.LISTEN_FD_ENV, webapp.PORT_ENV):       # (absent, and absent again after the test: main sets them)
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    try:
        with pytest.raises(SystemExit) as ex:
            webapp.main(["--port", str(port), "--workdir", str(tmp_path / "w")])
        assert "cannot serve on 127.0.0.1" in str(ex.value)
        assert gpu.is_host()
    finally:
        s.close()


def test_host_mode_answers_from_nvidia_smi_or_a_probe_process(monkeypatch):
    monkeypatch.setattr(gpu, "_HOST", [])
    gpu.host_only()
    assert gpu.kind() == "cpu" and not gpu.available() and gpu._mod() is None and gpu.default() == "cpu"
    free, total = gpu.mem_get_info(0)                 # (an int device: the CPU's answer, never torch.cuda)
    assert total > 0
    rows = [dict(index=0, uuid="GPU-a", name="Fake 0", total_gb=16.0, free_gb=15.0),
            dict(index=1, uuid="GPU-b", name="Fake 1", total_gb=16.0, free_gb=15.0)]
    monkeypatch.delenv("CELERIS_DEVICE", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CELERIS_GPU_MAP", raising=False)
    for k in ("CELERIS_QUEUE_GPUS", "CELERIS_GPUS", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: rows)
    assert gpu.machine_count() == 2 and gpu.machine_kind() == "cuda" and gpu.present()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert gpu.machine_count() == 1
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    from celeris import scheduler
    assert scheduler.queue_gpus() == [0, 1]
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "GPU-b")                   # a UUID (prefix) as CUDA_VISIBLE_DEVICES takes it
    assert scheduler.queue_gpus() == [1]
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "1,0")
    assert scheduler.queue_gpus() == [0, 1]
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "GPU-z")                   # no such GPU: said, not a silent end of the queue
    with pytest.raises(ValueError, match="CELERIS_QUEUE_GPUS"):
        scheduler.queue_gpus()
    monkeypatch.delenv("CELERIS_QUEUE_GPUS")
    # no nvidia-smi (AMD, Intel): a process of its own answers, once a minute
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [])
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")       # (its process: the CPU here)
    monkeypatch.setattr(gpu, "_PROBE", {})
    p = gpu.probe()
    assert p["kind"] == "cpu" and p["gpus"] == [] and "error" not in p, p
    assert gpu.probe() is p                           # (kept)
    gpu.host_only(False)
    assert not gpu.is_host()


def test_other_dashboard_is_a_live_process_of_this_machine(tmp_path):
    root = str(tmp_path)
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        rec = dict(host=catalogdb._host(), pid=p.pid, start=catalogdb._proc_start(p.pid), url="http://x:1/project")
        (tmp_path / catalogdb.OWNER).write_text(json.dumps(rec), encoding="utf-8")
        assert catalogdb.other_dashboard(root)["pid"] == p.pid
        (tmp_path / catalogdb.OWNER).write_text(json.dumps(dict(rec, pid=os.getpid(),
                                                                start=catalogdb._proc_start(os.getpid()))), encoding="utf-8")
        assert catalogdb.other_dashboard(root) is None           # (this process itself)
    finally:
        p.kill()
        p.wait()
    (tmp_path / catalogdb.OWNER).write_text(json.dumps(rec), encoding="utf-8")
    assert catalogdb.other_dashboard(root) is None               # (ended)
    assert catalogdb.hold(root, "http://y:2/project", local=True)  # (a served dashboard records itself on any disk)
    assert json.loads((tmp_path / catalogdb.OWNER).read_text(encoding="utf-8"))["pid"] == os.getpid()
    catalogdb.release(root)
    assert not (tmp_path / catalogdb.OWNER).exists()


def test_the_model_editor_worker_ends_to_give_the_gpu_back(monkeypatch):
    from types import SimpleNamespace

    from celeris import modelzone as mz
    eng = SimpleNamespace(live=None, pending=None, build_open=None)
    monkeypatch.setattr(gpu, "started", lambda: True)
    assert mz._gpu_release(eng, mz.GPU_IDLE_S + 1)
    assert not mz._gpu_release(eng, mz.GPU_IDLE_S - 1)
    assert not mz._gpu_release(SimpleNamespace(live=object(), pending=None, build_open=None), mz.GPU_IDLE_S + 1)
    assert not mz._gpu_release(SimpleNamespace(live=None, pending={}, build_open=None), mz.GPU_IDLE_S + 1)
    monkeypatch.setattr(gpu, "started", lambda: False)                 # (a worker on the CPU stays as before)
    assert not mz._gpu_release(eng, mz.GPU_IDLE_S + 1)


def test_importing_the_dashboard_starts_no_backend():
    """engine.Classifier2D's default device was evaluated at import (devices=(gpu.default(),)): every process importing
    the dashboard ran cuInit."""
    env = {k: v for k, v in os.environ.items() if k not in ("CELERIS_DEVICE",)}
    env["PYTHONPATH"] = REPO
    code = ("import torch\n"
            "def no(*a, **k):\n    raise SystemExit('the GPU backend was asked at import')\n"
            "torch._C._cuda_getDeviceCount = no\ntorch.cuda.is_available = no\ntorch.cuda._lazy_init = no\n"
            "import celeris.webapp, celeris.engine, celeris.tm2d, celeris.gallery, celeris.micview, celeris.uimeta\n"
            "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stdout + r.stderr
