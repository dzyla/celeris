# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""AMD GPUs without nvidia-smi (amdgpu.py): the GPU table, the monitor, the queue's GPU numbers and a job's visible
devices read from a fake copy of the amdgpu driver's sysfs files, laid out as on a Slurm cluster's MI100 nodes (unique ids made up)
(ROCm 6.4.4, amdgpu 6.12.12): two CPU nodes, three MI100s, of which a Slurm job's cgroup lets it
read one (the others' topology properties: "Operation not permitted"). CPU only."""
import json
import os
import sys

import pytest

from celeris import amdgpu, gpulock, monitor, scheduler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# (node, gpu_id, unique_id, location_id, render minor, VRAM used) of the three MI100s
CARDS = [(2, 45163, 0x2222222222222222, 0x2300, 128, 12140830720),
         (3, 51219, 0x3333333333333333, 0x8300, 129, 7425576960),
         (4, 43521, 0xaaaaaaaa11111111, 0xe400, 130, 2508722176)]
TOTAL = 34342961152


def _w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def fake_tree(tmp_path, readable=(2, 3, 4), procs=((2648357, 45163, 7418077184), (2648358, 51219, 12133277696),
                                                    (3376276, 43521, 2501902336))):
    sysfs, dev = tmp_path / "sys", tmp_path / "dev"
    topo = sysfs / "class" / "kfd" / "kfd" / "topology" / "nodes"
    for n in (0, 1):                                                     # CPU sockets
        _w(str(topo / str(n) / "properties"), "cpu_cores_count 32\nsimd_count 0\ngfx_target_version 0\n")
        _w(str(topo / str(n) / "gpu_id"), "0\n")
    for node, gid, uid, loc, minor, used in CARDS:
        d = topo / str(node)
        _w(str(d / "gpu_id"), f"{gid}\n")
        _w(str(d / "name"), "arcturus\n")
        if node in readable:
            _w(str(d / "properties"), f"cpu_cores_count 0\nsimd_count 480\nwave_front_size 64\ngfx_target_version 90008\n"
                                      f"vendor_id 4098\ndevice_id 29580\nlocation_id {loc}\ndomain 0\n"
                                      f"drm_render_minor {minor}\nunique_id {uid}\nnum_xcc 1\n")
        else:
            os.makedirs(d / "properties")                               # (unreadable: as the cgroup's EPERM)
        r = sysfs / "class" / "drm" / f"renderD{minor}" / "device"
        _w(str(r / "mem_info_vram_total"), f"{TOTAL}\n")
        _w(str(r / "mem_info_vram_used"), f"{used}\n")
        _w(str(r / "gpu_busy_percent"), "100\n" if node != 4 else "0\n")
        _w(str(r / "unique_id"), f"{uid:016x}\n")
        _w(str(r / "uevent"), f"DRIVER=amdgpu\nPCI_ID=1002:738C\nPCI_SLOT_NAME=0000:{loc >> 8:02x}:00.0\n")
        _w(str(r / "hwmon" / f"hwmon{minor - 127}" / "temp1_input"), "53000\n")
        _w(str(r / "hwmon" / f"hwmon{minor - 127}" / "temp2_input"), "65000\n")
        _w(str(r / "hwmon" / f"hwmon{minor - 127}" / "power1_average"), "320000000\n")
        _w(str(r / "hwmon" / f"hwmon{minor - 127}" / "power1_cap"), "290000000\n")
        _w(str(dev / "dri" / f"renderD{minor}"), "")
    for pid, gid, b in procs:
        _w(str(sysfs / "class" / "kfd" / "kfd" / "proc" / str(pid) / f"vram_{gid}"), f"{b}\n")
    _w(str(sysfs / "module" / "amdgpu" / "version"), "6.12.12\n")
    return str(sysfs), str(dev)


@pytest.fixture
def amd(tmp_path, monkeypatch):
    """No nvidia-smi on PATH, the fake sysfs tree, no visible-devices variables."""
    if sys.platform == "win32":
        pytest.skip("AMD GPUs are read from the Linux driver's sysfs files")
    b = tmp_path / "bin"
    b.mkdir()
    (b / "nvidia-smi").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")   # (an NVIDIA machine's real one
    (b / "nvidia-smi").chmod(0o755)                                            # answers nothing here)
    monkeypatch.setenv("PATH", str(b) + os.pathsep + os.environ["PATH"])
    from celeris import gpu as _gpu                  # (the suite run in an NVIDIA CUDA build: here a ROCm one)
    monkeypatch.setattr(_gpu, "cuda_build", lambda: False)
    for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CELERIS_GPU_MAP",
              "CELERIS_GPU_MAP", "CELERIS_QUEUE_GPUS", "CELERIS_GPUS", "CELERIS_MIG_PICKED"):
        monkeypatch.delenv(k, raising=False)

    def use(**kw):
        s, d = fake_tree(tmp_path / f"t{len(os.listdir(tmp_path))}", **kw)
        monkeypatch.setenv("CELERIS_AMD_SYSFS", s)
        monkeypatch.setenv("CELERIS_AMD_DEV", d)
        gpulock._table.clear()
        return s, d
    yield use
    gpulock._table.clear()


def test_a_slurm_job_sees_its_one_gpu_numbered_0(amd):
    """As a Slurm job saw it: only node 4 readable, so one GPU, number 0, with that card's UUID (the unique id
    rocm-smi printed: 0xaaaaaaaa11111111, and torch's uuid 61616161-6161-... spells the same 16 characters)."""
    amd(readable=(4,))
    rows = gpulock.gpu_table(0.0)
    assert len(rows) == 1
    r = rows[0]
    assert r["index"] == 0 and r["uuid"] == "GPU-aaaaaaaa11111111" and r["vendor"] == "amd" and r["gfx"] == "gfx908"
    assert r["name"] == "AMD Instinct MI100" and r["bdf"] == "0000:e4:00.0"
    assert abs(r["total_gb"] - 31.984) < 1e-3 and abs(r["used_gb"] - 2508722176 / 2 ** 30) < 1e-9
    assert r["procs"] == [dict(pid=3376276, mem_gb=2501902336 / 2 ** 30)]         # other jobs' are on other GPUs
    assert r["util"] == 0 and r["temp_c"] == 65.0 and r["power_w"] == 320.0 and r["power_limit_w"] == 290.0
    assert amdgpu.torch_uuid("61616161-6161-6161-3131-313131313131") == r["uuid"]
    assert amdgpu.torch_uuid("0xAAAAAAAA11111111") == r["uuid"] and amdgpu.torch_uuid("nonsense") is None
    assert gpulock.index_of_uuid("GPU-aaaaaaaa11111111") == 0 and gpulock.index_of_uuid("GPU-aaaaaaaa1") == 0


def test_a_workstation_sees_all_three_in_node_order(amd):
    amd()
    rows = gpulock.gpu_table(0.0)
    assert [r["index"] for r in rows] == [0, 1, 2]
    assert [r["uuid"] for r in rows] == [f"GPU-{c[2]:016x}" for c in CARDS]
    assert [len(r["procs"]) for r in rows] == [1, 1, 1] and rows[1]["procs"][0]["pid"] == 2648358
    s = monitor.gpu_sample()
    assert [g["index"] for g in s] == [0, 1, 2] and s[0]["util"] == 100 and s[0]["temp_c"] == 65.0
    assert s[0]["procs"][0]["pid"] == 2648357 and "uuid" not in json.dumps(s).lower()
    assert [g["index"] for g in monitor.gpu_sample("2")] == [2]
    assert [g["index"] for g in monitor.gpu_sample(rows[1]["uuid"])] == [1]
    inv = scheduler.gpu_inventory([0, 2])
    assert [i["index"] for i in inv] == [0, 2] and inv[0]["name"] == "AMD Instinct MI100" and inv[1]["util"] == 0
    assert abs(scheduler.free_gb_nvidia(2) - (TOTAL - 2508722176) / 2 ** 30) < 1e-9
    from celeris import cluster
    assert [g["driver"] for g in cluster._smi_gpus()] == ["6.12.12"] * 3


def test_a_cluster_node_survey_lists_cards_the_job_cannot_use(amd):
    amd(readable=(4,))
    from celeris import cluster
    g = cluster._smi_gpus()
    assert [x["index"] for x in g] == [0, 1, 2] and all(x["memory_gb"] == 32.0 for x in g)


def test_visible_devices_rocr_then_hip(amd, monkeypatch):
    """ROCR_VISIBLE_DEVICES picks among the machine's GPUs, HIP_VISIBLE_DEVICES (or CUDA_VISIBLE_DEVICES) among those;
    the queue places on what is left, by the machine's numbers."""
    amd()
    t = gpulock.gpu_table(0.0)
    assert gpulock.visible_indices(t) is None and scheduler.queue_gpus() == [0, 1, 2]
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,2")
    assert gpulock.visible_indices(t) == [1, 2] and scheduler.queue_gpus() == [1, 2]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert gpulock.visible_indices(t) == [2] and scheduler.queue_gpus() == [2]
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")               # (HIP reads it when HIP_VISIBLE_DEVICES is unset)
    assert gpulock.visible_indices(t) == [1]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", t[2]["uuid"])
    assert gpulock.visible_indices(t) == [2] and scheduler.queue_gpus() == [2]
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES")
    monkeypatch.setenv("CELERIS_GPU_MAP", "2")                     # (a queued job: the queue's own numbers win)
    assert gpulock.visible_indices(t) == [2]


def test_a_job_started_on_gpu_2_gets_hip_visible_devices(amd, monkeypatch, tmp_path):
    """scheduler.start on an AMD machine: HIP_VISIBLE_DEVICES = CUDA_VISIBLE_DEVICES = the machine's number, and the
    dashboard's ROCR_VISIBLE_DEVICES (already applied to the queue's numbers) removed, so HIP counts from all GPUs.
    The job is tests/fake_gpu/fakejob.py (the real scheduler.main, a job that sleeps), which records its environment."""
    from celeris.project import Project
    amd()
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,2")
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    monkeypatch.setenv("PYTHONPATH", REPO)
    monkeypatch.setenv("FAKE_JOB_PYTHON", sys.executable)
    monkeypatch.setattr(scheduler.sys, "executable", os.path.join(REPO, "tests", "fake_gpu", "python"))
    assert scheduler.queue_gpus() == [1, 2]
    a = Project(str(tmp_path / "A"))
    j = a.new_job("Refine3D", dict(sleep_s=0, gpus="2"), [], "")
    a.set_status(j, "queued", {})
    proc = scheduler.start(a, a.job(j.id), gpus=[2])
    proc.wait(timeout=60)
    with open(os.path.join(a.job(j.id).path, "job_env.json"), encoding="utf-8") as f:
        e = json.load(f)
    assert e["CUDA_VISIBLE_DEVICES"] == "2" and e["HIP_VISIBLE_DEVICES"] == "2", e
    assert e["ROCR_VISIBLE_DEVICES"] is None and e["CELERIS_GPU_MAP"] == "2", e


def test_the_run_log_names_the_amd_gpus_it_may_use(amd, monkeypatch):
    """project.gpu_line (a job's run log): the AMD cards from the driver's files, the visible ones only. A cluster's perf job
    printed "GPUs: none (CPU)" only because it was asked under CELERIS_DEVICE=cpu, which says so on purpose."""
    from celeris import project
    for k in ("CELERIS_DEVICE", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    amd(readable=(4,))
    assert project.gpu_line() == "GPUs: 0 AMD Instinct MI100 (32 GB)"
    amd()
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,2")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert project.gpu_line() == "GPUs: 2 AMD Instinct MI100 (32 GB)"
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    assert project.gpu_line() == "GPUs: none (CPU)"


def test_no_amdgpu_driver_no_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_AMD_SYSFS", str(tmp_path / "nothing"))
    assert not amdgpu.present() and amdgpu.table() == [] and amdgpu.nodes() == [] and amdgpu.render_nodes() == []
    assert amdgpu.driver_version() == ""


def test_splat_adding_kernels_off_on_rocm(monkeypatch):
    """splat.py's float-atomic kernels (insert, insert_support, slices_adjoint) are off on ROCm unless
    CELERIS_SPLAT_SCATTER=1 (slower than index_add_ on the MI100); the reading kernels stay on; NVIDIA unchanged."""
    from types import SimpleNamespace
    import torch
    from celeris import gpu, splat
    t = SimpleNamespace(is_cuda=True, device=torch.device("cuda"))
    monkeypatch.setitem(splat._STATE, "ok", True)
    for k in ("CELERIS_SPLAT", "CELERIS_SPLAT_SCATTER", "CELERIS_SPLAT_SCORE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(gpu, "is_rocm", lambda: True)
    assert splat.enabled(t) and not splat.enabled(t, scatter=True)
    monkeypatch.setenv("CELERIS_SPLAT_SCATTER", "1")
    assert splat.enabled(t, scatter=True)
    monkeypatch.setattr(gpu, "is_rocm", lambda: False)
    monkeypatch.delenv("CELERIS_SPLAT_SCATTER")
    assert splat.enabled(t) and splat.enabled(t, scatter=True)
    monkeypatch.setenv("CELERIS_SPLAT_SCATTER", "0")
    assert splat.enabled(t) and not splat.enabled(t, scatter=True)
    # the fused scoring: off on ROCm unless CELERIS_SPLAT_SCORE=1, on NVIDIA unless 0
    monkeypatch.delenv("CELERIS_SPLAT_SCORE", raising=False)
    assert splat.enabled(t, score=True)
    monkeypatch.setattr(gpu, "is_rocm", lambda: True)
    assert not splat.enabled(t, score=True)
    monkeypatch.setenv("CELERIS_SPLAT_SCORE", "1")
    assert splat.enabled(t, score=True)
    monkeypatch.setenv("CELERIS_SPLAT_SCORE", "0")
    monkeypatch.setattr(gpu, "is_rocm", lambda: False)
    assert not splat.enabled(t, score=True)


def test_score_warps_one_wavefront_wide_on_cdna(monkeypatch):
    """The score kernel runs SCORE_BLOCK / 64 warps on a 64-lane AMD GPU, Triton's 4 elsewhere; the env sets it."""
    from types import SimpleNamespace
    import torch
    from celeris import gpu, splat
    t = SimpleNamespace(device=torch.device("cuda"))
    monkeypatch.delenv("CELERIS_SPLAT_SCORE_WARPS", raising=False)
    monkeypatch.setattr(gpu, "is_rocm", lambda: True)
    monkeypatch.setattr(gpu, "warp_size", lambda dev: 64)
    assert splat.score_warps(t) == splat.SCORE_BLOCK // 64 == 2
    monkeypatch.setattr(gpu, "warp_size", lambda dev: 32)        # RDNA in wave32
    assert splat.score_warps(t) == 4
    monkeypatch.setattr(gpu, "is_rocm", lambda: False)
    assert splat.score_warps(t) == 4
    monkeypatch.setenv("CELERIS_SPLAT_SCORE_WARPS", "8")
    assert splat.score_warps(t) == 8


def test_rocfft_kernel_cache_file(monkeypatch, tmp_path):
    """On ROCm a rocFFT kernel cache file under the user's cache folder, unless ROCFFT_RTC_CACHE_PATH is set; nothing
    on other backends."""
    from celeris import gpu
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("ROCFFT_RTC_CACHE_PATH", raising=False)
    monkeypatch.setattr(gpu, "is_rocm", lambda: False)
    gpu.rocfft_cache()
    assert "ROCFFT_RTC_CACHE_PATH" not in os.environ
    monkeypatch.setattr(gpu, "is_rocm", lambda: True)
    gpu.rocfft_cache()
    assert os.environ["ROCFFT_RTC_CACHE_PATH"] == str(tmp_path / "celeris" / "rocfft_kernel_cache.db")
    assert (tmp_path / "celeris").is_dir()
    monkeypatch.setenv("ROCFFT_RTC_CACHE_PATH", "/elsewhere.db")
    gpu.rocfft_cache()
    assert os.environ["ROCFFT_RTC_CACHE_PATH"] == "/elsewhere.db"


def test_spread_bin_sums_and_split_products_are_the_same_sums():
    """gpu.bin_add (index_add_ spread over copies of few bins) and gpu.long_mm (a long-K product split into a batched
    one), forced on the CPU: the same numbers as index_add_ / a @ b, any dim, float / complex, K not a multiple."""
    import torch
    from celeris import gpu
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, 50, (100_000,), generator=g)
    for src, out in ((torch.rand(100_000, generator=g, dtype=torch.float64), torch.zeros(50, dtype=torch.float64)),
                     (torch.randn(100_000, generator=g, dtype=torch.complex128), torch.zeros(50, dtype=torch.complex128))):
        ref = out.clone().index_add_(0, idx, src)
        assert torch.allclose(gpu.bin_add(out.clone(), 0, idx, src, force=True), ref, rtol=1e-12)
    src = torch.rand(7, 100_000, generator=g, dtype=torch.float64)
    ref = torch.zeros(7, 50, dtype=torch.float64).index_add_(1, idx, src)
    got = gpu.bin_add(torch.zeros(7, 50, dtype=torch.float64), -1, idx, src, force=True)
    assert torch.allclose(got, ref, rtol=1e-12)
    a = torch.randn(24, 10_001, generator=g, dtype=torch.float64)
    b = torch.randn(10_001, 25, generator=g, dtype=torch.float64)
    assert torch.allclose(gpu.long_mm(a, b, force=True), a @ b, rtol=1e-10, atol=1e-10)
    assert torch.equal(gpu.long_mm(a, b), a @ b)                     # (the CPU: the plain product)


def test_an_amd_card_is_not_the_gpu_of_an_nvidia_or_intel_build(amd, tmp_path, monkeypatch):
    """The amdgpu driver's rows were taken as this installation's GPUs by any build whose nvidia-smi answered nothing:
    an Intel XPU build beside a processor's AMD graphics listed that card and none of its own (no lock taken for a
    job on an Intel card, the second Intel card never scheduled), and an NVIDIA build whose nvidia-smi failed once
    named queue GPU 0 by the AMD card's UUID - a slot nobody held, beside the job holding the NVIDIA card's."""
    import test_intelgpu
    from celeris import gpu
    amd(readable=(2,))
    assert [r["vendor"] for r in gpulock.gpu_table(0.0)] == ["amd"]          # (the ROCm build of the fixture)
    monkeypatch.setattr(gpu, "cuda_build", lambda: True)                     # an NVIDIA build, nvidia-smi silent
    monkeypatch.setattr(gpu, "nvidia_ours", lambda: True)
    assert gpulock.gpu_table(0.0) == []
    monkeypatch.setattr(gpu, "cuda_build", lambda: False)                    # an XPU build with two Intel cards
    monkeypatch.setattr(gpu, "nvidia_ours", lambda: False)
    monkeypatch.setattr(gpu, "intel_ours", lambda: True)
    isys, idev = test_intelgpu.fake_tree(tmp_path / "intel")
    monkeypatch.setenv("CELERIS_XPU_SYSFS", str(isys))
    monkeypatch.setenv("CELERIS_XPU_DEV", str(idev))
    monkeypatch.setenv("CELERIS_NO_XPU_SMI", "1")
    rows = gpulock.gpu_table(0.0)
    assert [r["vendor"] for r in rows] == ["intel", "intel"] and [r["index"] for r in rows] == [0, 1]
