# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An installation whose PyTorch is an XPU (or ROCm) build on a computer that also has an NVIDIA card: nvidia-smi's
cards are not its GPUs (gpu.nvidia_ours). The queue, the GPU table, the machine's inventory, the free-memory answer and
the monitor's slots name the backend's device, as on a computer without nvidia-smi. CPU only: tests/fake_gpu/nvidia-smi
is the NVIDIA card, the backend's answer a fixed Intel device.

    pytest -q tests/test_xpu_main_env.py
"""
import json

import pytest

from celeris import gpu, gpulock, monitor, scheduler
from test_gpulock import env  # noqa: F401 - the fake machine of test_gpulock (three NVIDIA cards)

HANG_S = 600.0     # a hang guard: the waits return as soon as the work ends (GitHub's 4-core runners are slower)

ARC = dict(index=0, name="Fake Arc", uuid="arc-0", total_gb=30.0, free_gb=29.0)


@pytest.fixture
def xpu(env, monkeypatch):  # noqa: F811
    monkeypatch.delenv("CELERIS_QUEUE_GPUS", raising=False)
    monkeypatch.delenv("CELERIS_DEVICE", raising=False)
    monkeypatch.setattr(gpu, "probe", lambda *a, **k: dict(kind="xpu", vendor="Intel (XPU)", gpus=[dict(ARC)]))
    scheduler._nvidia_index.cache_clear()
    gpulock._table.clear()
    yield monkeypatch
    gpulock._table.clear()
    scheduler._nvidia_index.cache_clear()


def test_the_build_says_whether_nvidia_cards_are_its_own(monkeypatch):
    import torch
    monkeypatch.delenv("CELERIS_DEVICE", raising=False)
    monkeypatch.setattr(torch, "__version__", "2.16.0+xpu")
    assert gpu.nvidia_ours() is False
    monkeypatch.setattr(torch, "__version__", "2.15.0+cpu")              # (a CPU build says nothing: as before)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert gpu.nvidia_ours() is True
    monkeypatch.setattr(torch.version, "hip", "6.4", raising=False)
    assert gpu.nvidia_ours() is False
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setenv("CELERIS_DEVICE", "xpu")
    assert gpu.nvidia_ours() is False


def test_with_a_cuda_build_the_nvidia_cards_are_listed_as_before(xpu):
    assert [r["index"] for r in gpulock.gpu_table(0.0)] == [0, 1, 2]
    assert scheduler.queue_gpus() == [0, 1, 2]
    assert "Arc" not in scheduler.gpu_inventory([0])[0]["name"]


def test_an_xpu_build_lists_its_own_device_not_the_nvidia_cards(xpu):
    xpu.setattr(gpu, "nvidia_ours", lambda: False)
    gpulock._table.clear()
    assert gpulock.gpu_table(0.0) == []
    inv = scheduler.gpu_inventory([0])
    assert inv[0]["name"] == "Fake Arc" and inv[0]["total_gb"] == 30.0
    assert scheduler.free_gb_nvidia(0) == 29.0
    gs = monitor.assign_slots([dict(index=0, vendor="nvidia", name="n"), dict(index=0, vendor="intel", name="Fake Arc")])
    assert [g["slot"] for g in gs] == [None, 0]                          # its job is shown on the Intel row


@pytest.fixture
def intel(xpu, tmp_path):
    """An XPU installation on a machine with two Intel cards (intelgpu.py's rows from a fake sysfs, no xpu-smi) beside
    the fake NVIDIA ones."""
    from test_intelgpu import B70_SMI, fake_tree
    sysfs, dev = fake_tree(tmp_path / "intel")
    xpu.setenv("CELERIS_XPU_SYSFS", sysfs)
    xpu.setenv("CELERIS_XPU_DEV", dev)
    xpu.setenv("CELERIS_NO_XPU_SMI", "1")
    xpu.setenv("CELERIS_DEVICE", "xpu")
    xpu.delenv("FAKE_NVIDIA_OURS", raising=False)
    xpu.setattr(gpu, "nvidia_ours", lambda: False)
    gpulock._table.clear()
    uu = [r["uuid"] for r in gpulock.gpu_table(0.0)]
    assert uu[0] == B70_SMI and len(set(uu)) == 2
    xpu.setattr(gpu, "count", lambda: 2)
    xpu.setattr(gpu, "uuid", lambda i: uu[i])
    return uu


def test_an_xpu_build_holds_its_intel_cards_in_the_ledger(intel, tmp_path):
    """The Intel cards have ledger rows of their own (Level Zero UUIDs, not the NVIDIA cards'): a job holds one, a second
    job cannot take it, and the job is shown only its card (ZE_AFFINITY_MASK, PCI order)."""
    from celeris.project import Project
    from test_gpulock import FAKE, UU
    t = gpulock.gpu_table(0.0)
    assert [(r["index"], r["vendor"]) for r in t] == [(0, "intel"), (1, "intel")]
    assert not set(intel) & set(UU)                                          # (not the NVIDIA cards' names)
    assert scheduler.queue_gpus() == [0, 1]
    scheduler.sys.executable, real = f"{FAKE}/python", scheduler.sys.executable
    try:
        a = Project(str(tmp_path / "A"))
        j = a.new_job("Refine3D", dict(sleep_s=0, gpus="1"), [], "")
        a.set_status(j, "queued", {})
        j = a.job(j.id)
        placed = scheduler.claim_job(a, j, [0, 1])
        assert placed.gpus == [1] and placed.hold.uuids == [intel[1]]
        k = a.new_job("Refine3D", dict(sleep_s=0, gpus="1"), [], "")
        a.set_status(k, "queued", {})
        assert scheduler.claim_job(a, a.job(k.id), [0, 1]) is None          # its card is held: the second job waits
        proc = scheduler.start(a, j, gpus=placed.gpus, hold=placed.hold)
        proc.wait(timeout=HANG_S)
    finally:
        scheduler.sys.executable = real
    with open(f"{a.job(j.id).path}/job_env.json", encoding="utf-8") as f:
        e = json.load(f)
    assert e["ZE_AFFINITY_MASK"] == "1" and e["CELERIS_GPU_MAP"] == "1"
    h = gpulock.process_hold(candidates=[intel[0]], count=1, log=lambda *a: None, timeout=0.0)
    try:
        assert h is not None and h.uuids == [intel[0]] and h.gpus == [0]
        assert gpulock.ledger().snapshot(table=gpulock.gpu_table(0.0))["gpus"][0]["used"] == 1
    finally:
        gpulock.release_process_holds()


def test_the_queue_and_the_monitor_number_intel_cards_as_the_table(intel, monkeypatch):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "1")
    gpulock._table.clear()
    assert scheduler.queue_gpus() == [1]                                     # the cards its own mask names
    assert gpulock.visible_indices(gpulock.gpu_table(0.0)) == [1]
    monkeypatch.setenv("ZE_AFFINITY_MASK", "0.1,0.0")                       # (tiles of card 0)
    assert gpulock.visible_indices(gpulock.gpu_table(0.0)) == [0]
    gs = monitor.assign_slots([dict(index=0, vendor="intel", name="B70", _gid=intel[1]),
                               dict(index=0, vendor="nvidia", name="n")])
    assert [g["slot"] for g in gs] == [1, None]                              # matched by its UUID
    t = gpulock.gpu_table(0.0)
    monkeypatch.delenv("CELERIS_DEVICE")
    was = gpu.is_host()
    gpu.host_only(True)
    try:
        assert gpu.machine_kind(t) == "xpu"                                  # (a dashboard's jobs: XPU processes)
    finally:
        gpu.host_only(was)
