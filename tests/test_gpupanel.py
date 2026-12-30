# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The monitor's GPU panel on machines with several vendors (monitor.gpu_sample, xpusmi.py, amdgpu.py): stand-in
nvidia-smi and xpu-smi on PATH (xpu-smi's text as a real Arc Pro B70 printed it), a fake amdgpu sysfs tree, a mixed
NVIDIA + Intel + AMD machine, queue slots of other vendors' devices, the jobs on each device, and a tool that is missing
or hangs. CPU only.

    pytest -q tests/test_gpupanel.py
"""
import json
import os
import stat
import sys
import time

import pytest

from celeris import gpu, gpulock, monitor, xpusmi
from celeris.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_amdgpu import fake_tree                       # noqa: E402
from test_monitor import SMI                            # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in tools are scripts")

DUMP = """Timestamp, DeviceId, utilization.gpu (%), memory.used (MiB), memory.total (MiB), temperature.gpu (C), power.draw (W), power.limit (W), name, uuid, pci.bus_id
03:02:56.831, 0, 99.98, 2195.4765625, 32656, 0.00, N/A, 275.00, Intel(R) Arc(TM) Pro B70 Graphics, 00000000-0000-0022-0000-000000002222, 0000:23:00.0
"""
PS = """{"device_util_by_proc_list": [{"process_id": %d, "process_name": "python", "type": "Mixed", "device_id": 0, "engines": 18,
 "shared_mem_size": 0, "mem_size": 2363184, "compute_pct": 100.0, "render_pct": 0.0, "media_pct": 0.0, "copy_pct": 100.0,
 "eu_available": false, "eu_active_pct": null, "eu_stall_pct": null}]}"""
XPU = """#!/bin/sh
case "$1" in
  dump) cat "$FAKE_XPU_DUMP" ;;
  ps) cat "$FAKE_XPU_PS" ;;
esac
"""


def _tool(d, name, text):
    f = d / name
    f.write_text(text, encoding="utf-8")
    f.chmod(f.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """use(nvidia=, intel=, amd=): which vendors' tools / files this machine has."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    monkeypatch.delenv("CELERIS_NO_XPU_SMI", raising=False)
    for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CELERIS_GPUS", "CELERIS_QUEUE_GPUS"):
        monkeypatch.delenv(k, raising=False)
    # PATH: only the stand-ins and the system's basic tools (a real xpu-smi / nvidia-smi on this machine must not answer)
    monkeypatch.setenv("PATH", str(bin_) + os.pathsep + "/usr/bin" + os.pathsep + "/bin")
    for n in ("nvidia-smi", "xpu-smi"):
        for d in ("/usr/bin", "/bin"):
            if os.path.exists(os.path.join(d, n)):                      # (hidden: a copy of PATH without them)
                shim = tmp_path / "pathbin"
                shim.mkdir(exist_ok=True)
                for x in os.listdir(d):
                    if x not in ("nvidia-smi", "xpu-smi") and not (shim / x).exists():
                        try:
                            os.symlink(os.path.join(d, x), shim / x)
                        except OSError:
                            pass
                monkeypatch.setenv("PATH", str(bin_) + os.pathsep + str(shim))
    amd_root = tmp_path / "noamd"
    amd_root.mkdir()
    monkeypatch.setenv("CELERIS_AMD_SYSFS", str(amd_root))
    monkeypatch.setenv("CELERIS_AMD_DEV", str(amd_root))
    monkeypatch.setenv("CELERIS_XPU_SYSFS", str(tmp_path / "noxpusys"))
    # the machine's installation is a CUDA one whatever the suite runs in (an XPU build: nvidia-smi's cards are not
    # its own, and its backend's answer - the real Intel card - stood in for a vendor tool the test took away)
    monkeypatch.setattr(gpu, "nvidia_ours", lambda: True)
    monkeypatch.setattr(gpu, "intel_ours", lambda: False)
    monkeypatch.setattr(gpu, "probe", lambda *a, **k: dict(kind="cpu", vendor="CPU", gpus=[]))

    def use(nvidia=False, intel=False, amd=False, ps_pid=None):
        if nvidia:
            _tool(bin_, "nvidia-smi", SMI.format(py=sys.executable, pid=os.getpid()))
        if intel:
            (tmp_path / "dump.txt").write_text(DUMP, encoding="utf-8")
            (tmp_path / "ps.json").write_text(PS % (ps_pid or 4242), encoding="utf-8")
            monkeypatch.setenv("FAKE_XPU_DUMP", str(tmp_path / "dump.txt"))
            monkeypatch.setenv("FAKE_XPU_PS", str(tmp_path / "ps.json"))
            _tool(bin_, "xpu-smi", XPU)
        if amd:
            s, d = fake_tree(tmp_path / "amdtree")
            monkeypatch.setenv("CELERIS_AMD_SYSFS", s)
            monkeypatch.setenv("CELERIS_AMD_DEV", d)
        _settle_xpusmi()
        xpusmi._down["until"] = 0.0
        xpusmi._cache.update(t=0.0, rows=None, busy=False)
        gpulock._table.clear()
    # a loaded node runs the stand-in xpu-smi (a Python script) slowly: its answer must not pass the tool's timeout or
    # the first call's wait, and a refresh thread left from the previous test must not land in this test's cache
    monkeypatch.setattr(xpusmi, "TIMEOUT_S", 60.0)
    monkeypatch.setattr(xpusmi, "FIRST_WAIT_S", 60.0)
    _settle_xpusmi()
    yield use
    _settle_xpusmi()
    gpulock._table.clear()
    xpusmi._cache.update(t=0.0, rows=None, busy=False)
    xpusmi._down["until"] = 0.0


def _settle_xpusmi():
    """Wait for xpusmi.cached()'s refresh threads still running (their result would overwrite a reset cache)."""
    import threading
    for th in threading.enumerate():
        if th.name == "xpu-smi" and th is not threading.current_thread():
            th.join(120.0)


def test_xpu_smi_text_is_read_as_printed():
    r = xpusmi.parse_dump(DUMP)
    assert len(r) == 1 and r[0]["DeviceId"] == "0" and r[0]["memory.total"] == "32656" and r[0]["power.draw"] == "N/A"
    assert xpusmi.parse_ps(PS % 7)[0] == [dict(pid=7, mem_gb=2.25, engine_pct=100.0)]
    assert xpusmi.parse_dump("") == [] and xpusmi.parse_ps("not json") == {}
    t = xpusmi.table(dump=DUMP, ps=PS % 7, sysfs="/nonexistent")
    assert t[0]["vendor"] == "intel" and t[0]["util"] == 99.98 and t[0]["mem_used_gb"] == 2.14 and t[0]["mem_total_gb"] == 31.89
    assert t[0]["temp_c"] is None and t[0]["power_w"] is None and t[0]["power_limit_w"] == 275.0      # no sensor: no number


def test_a_zero_temperature_and_missing_power_come_from_the_driver_files(tmp_path):
    h = tmp_path / "bus" / "pci" / "devices" / "0000:23:00.0" / "hwmon" / "hwmon7"
    h.mkdir(parents=True)
    for n, lab, v in ((1, "pkg", 61000), (2, "pkg", 68000), (3, "vram_ch_0", 99000)):
        (h / f"temp{n}_label").write_text(lab + "\n")
        (h / f"temp{n}_input").write_text(f"{v}\n")
    (h / "energy1_label").write_text("card\n")
    (h / "energy1_input").write_text("1000000000\n")
    xpusmi._energy.clear()
    a = xpusmi.table(dump=DUMP, ps="", sysfs=str(tmp_path))[0]
    assert a["temp_c"] == 68.0 and a["power_w"] is None                    # one reading of the counter: no rate yet
    time.sleep(0.2)
    (h / "energy1_input").write_text("1060000000\n")                       # +60 J
    b = xpusmi.table(dump=DUMP, ps="", sysfs=str(tmp_path))[0]
    assert 100 < b["power_w"] < 400                                         # 60 J over ~0.2 s


def test_nvidia_only_is_as_before_plus_the_vendor_tag(machine):
    machine(nvidia=True)
    g = monitor.gpu_sample()
    assert [x["id"] for x in g] == ["nvidia:0", "nvidia:1"] and {x["vendor"] for x in g} == {"nvidia"}
    assert g[0]["util"] == 87 and g[0]["procs"] == [dict(pid=os.getpid(), mem_gb=4.0)]
    assert [x["index"] for x in monitor.gpu_sample("1")] == [1]
    assert "GPU-test" not in json.dumps(g)


def test_a_mixed_machine_shows_every_vendor(machine):
    machine(nvidia=True, intel=True, amd=True, ps_pid=os.getpid())
    g = monitor.gpu_sample()
    ids = [x["id"] for x in g]
    assert ids[:2] == ["nvidia:0", "nvidia:1"] and "intel:0" in ids and ids.count("amd:0") == 1 and len(ids) == len(set(ids)) == 6
    intel = next(x for x in g if x["vendor"] == "intel")
    assert intel["index"] == 0 and intel["util"] == 99.98 and intel["procs"][0]["pid"] == os.getpid() and intel["procs_known"]
    amd = [x for x in g if x["vendor"] == "amd"]
    assert [x["index"] for x in amd] == [0, 1, 2] and amd[0]["util"] == 100 and amd[0]["temp_c"] == 65.0
    assert "0000-0022" not in json.dumps([{k: v for k, v in x.items() if not k.startswith("_")} for x in g])
    # a node's job (CUDA_VISIBLE_DEVICES) keeps its NVIDIA devices only
    assert [x["id"] for x in monitor.gpu_sample("1")] == ["nvidia:1"]


def test_intel_alone_and_no_tool_at_all(machine):
    machine(intel=True)
    assert [x["id"] for x in monitor.gpu_sample()] == ["intel:0"]
    xpusmi._cache.update(t=0.0, rows=None)
    os.remove(os.path.join(os.environ["PATH"].split(os.pathsep)[0], "xpu-smi"))
    xpusmi._down["until"] = 0.0
    assert [x["id"] for x in monitor.gpu_sample() if x["vendor"] == "intel"] == []      # the vendor is skipped


def test_a_hanging_tool_delays_nothing_and_is_not_asked_again(machine, monkeypatch):
    machine(nvidia=True, intel=True)
    bin_ = os.environ["PATH"].split(os.pathsep)[0]
    _tool(__import__("pathlib").Path(bin_), "xpu-smi", "#!/bin/sh\nsleep 30\n")
    monkeypatch.setattr(xpusmi, "TIMEOUT_S", 0.5)
    xpusmi._cache.update(t=0.0, rows=None)
    t = time.time()
    g = monitor.gpu_sample()
    assert time.time() - t < 6 and [x["vendor"] for x in g] == ["nvidia", "nvidia"]
    assert xpusmi._down["until"] > time.monotonic()
    t = time.time()
    xpusmi._cache.update(t=0.0)
    monitor.gpu_sample()
    assert time.time() - t < 1.5


def test_slots_of_other_vendors_follow_the_worker_environment(machine):
    """An Intel device is queue slot 1000 * k + i of its worker environment (envs.rows), matched by UUID, else by vendor and own
    index; an NVIDIA device is its index; a device no environment names has no slot."""
    machine(nvidia=True, intel=True)
    g = monitor.gpu_sample()
    envrows = [dict(index=1000, uuid="00000000-0000-0022-0000-000000002222", env="xpu", local=0, vendor="intel")]
    monitor.assign_slots(g, envrows)
    assert [x["slot"] for x in g] == [0, 1, 1000]
    h = monitor.gpu_sample()
    monitor.assign_slots(h, [dict(envrows[0], uuid="other")])
    assert h[-1]["slot"] == 1000                                                # by vendor and local index
    k = monitor.gpu_sample()
    monitor.assign_slots(k, [dict(envrows[0], uuid="other", local=3)])
    assert k[-1]["slot"] is None


def test_jobs_are_found_on_each_vendors_device(tmp_path, machine):
    machine(nvidia=True, intel=True, ps_pid=os.getpid())
    p = Project(str(tmp_path / "prj"))
    a, b, c = (p.new_job(t, {}, [], t) for t in ("Refine3D", "Class3D", "Extract"))
    for j in (a, b, c):
        p.set_status(j, "running")
    p.update_params(a, run_pid=os.getpid(), run_gpus=[0])               # its process is on NVIDIA 0 and on the Intel device
    p.update_params(b, run_pid=999999, run_gpus=[1000])                 # no process listed: its slot, the Intel device's
    p.update_params(c, run_pid=999998, run_gpus=[1])                    # NVIDIA 1
    g = monitor.gpu_sample()
    monitor.assign_slots(g, [dict(index=1000, uuid="00000000-0000-0022-0000-000000002222", env="xpu", local=0, vendor="intel")])
    on = monitor.jobs_on_gpus(p, g)
    assert [x["type"] for x in on["intel:0"]] == ["Refine3D", "Class3D"] and on["intel:0"][0]["mem_gb"] == 2.25
    assert [x["type"] for x in on["nvidia:0"]] == ["Refine3D"] and on[0] is on["nvidia:0"]       # the old key still works
    assert [x["type"] for x in on["nvidia:1"]] == ["Extract"] and on[1] is on["nvidia:1"]


def test_the_endpoint_lists_every_device(tmp_path, machine):
    from fastapi.testclient import TestClient
    from celeris import webapp
    machine(nvidia=True, intel=True, ps_pid=os.getpid())
    p = Project(str(tmp_path / "prj"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    d = c.get("/api/project/monitor", headers={"x-celeris-project": p.root}).json()
    G = d["last"]["gpus"]
    assert [(x["vendor"], x["index"]) for x in G] == [("nvidia", 0), ("nvidia", 1), ("intel", 0)]
    assert G[2]["name"].startswith("Intel") and G[2]["util"] == 99.98 and G[2]["slot"] is None
    assert all(not k.startswith("_") and k != "uuid" for x in G for k in x) and "0000-0022" not in json.dumps(d)
    assert len(d["history"][-1]["gpu"]) == 3
