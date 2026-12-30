# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""NVIDIA GB10 (DGX Spark: 64-bit ARM, a GPU that shares system memory, NVIDIA's PyTorch container): its free memory is
the system's available memory, nvidia-smi's "[N/A]" memory does not break the run log's GPU line, the installer names
the ARM cores and the shared memory, and the container's TF32 override is removed on import. CPU only: the backend is
replaced by stand-ins."""
import os
import subprocess
import sys
import types

import torch

from celeris import gpu, project

GB = 1 << 30


class _Cuda:
    """torch.cuda's answers on a GB10: cudaMemGetInfo free = MemFree, total = MemTotal."""

    def __init__(self, integrated: bool):
        self.integrated = integrated

    def mem_get_info(self, dev):
        return 82 * GB, 121 * GB

    def get_device_properties(self, i):
        return types.SimpleNamespace(is_integrated=self.integrated, total_memory=121 * GB)


def _patch(monkeypatch, integrated: bool, ram=(114 * GB, 121 * GB)):
    monkeypatch.setattr(gpu, "kind", lambda: "cuda")
    monkeypatch.setattr(gpu, "is_rocm", lambda: False)
    monkeypatch.setattr(gpu, "_mod", lambda dev=None: _Cuda(integrated))
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: ram)
    monkeypatch.setattr(gpu, "_INTEGRATED", {})


def test_integrated_gpu_free_is_the_systems_available_memory(monkeypatch):
    _patch(monkeypatch, True)
    dev = torch.device("cuda", 0)
    assert gpu.integrated(dev)
    assert gpu.mem_get_info(dev) == (114 * GB, 121 * GB)       # MemAvailable (page cache included), not MemFree


def test_integrated_gpu_free_within_a_cgroup_limit(monkeypatch):
    _patch(monkeypatch, True, ram=(20 * GB, 32 * GB))           # _ram: MemAvailable within this process's cgroup
    assert gpu.mem_get_info(torch.device("cuda", 0)) == (20 * GB, 121 * GB)


def test_discrete_gpu_keeps_cuda_free(monkeypatch):
    _patch(monkeypatch, False)
    dev = torch.device("cuda", 0)
    assert not gpu.integrated(dev)
    assert gpu.mem_get_info(dev) == (82 * GB, 121 * GB)


def test_gpu_line_with_memory_not_reported(monkeypatch):
    monkeypatch.delenv("CELERIS_DEVICE", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    import subprocess

    def run(cmd, **kw):
        return types.SimpleNamespace(stdout="0, GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa, NVIDIA GB10, [N/A]\n")
    monkeypatch.setattr(subprocess, "run", run)
    assert project.gpu_line() == "GPUs: 0 NVIDIA GB10 (memory not reported by nvidia-smi)"
    assert project._smi_gb("24467") == "24 GB"


# ------------------------------------------------------------------------------------------- the installer's survey
GB10_SMI = "NVIDIA GB10, [N/A], 580.178.04, 12.1\n"
GB10_LSCPU = """Architecture:                            aarch64
Vendor ID:                               ARM
Model name:                              Cortex-X925
    Thread(s) per core:                  1
Model name:                              Cortex-A725
    Thread(s) per core:                  1
"""


def _gb10_system():
    from celeris.install_survey import System, parse_nvidia_smi
    return System("linux", "Ubuntu 24.04.3 LTS", "aarch64", False, None, "Cortex-X925 + Cortex-A725", 20, 121.7, None,
                  parse_nvidia_smi(GB10_SMI))


def test_lscpu_names_the_arm_cores():
    from celeris.install_survey import parse_lscpu_models
    assert parse_lscpu_models(GB10_LSCPU) == "Cortex-X925 + Cortex-A725"
    assert parse_lscpu_models("Model name: Cortex-A76\nModel name: Cortex-A76\n") == "Cortex-A76"
    assert parse_lscpu_models("") == ""


def test_survey_of_a_gb10(tmp_path, monkeypatch):
    """/proc/cpuinfo without "model name" (64-bit ARM): the processor's name from lscpu; nvidia-smi's "[N/A]" memory."""
    from celeris import install_survey as S
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "cpuinfo").write_text("processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd87\n", encoding="utf-8")
    (tmp_path / "proc" / "meminfo").write_text("MemTotal:       127600000 kB\n", encoding="utf-8")
    (tmp_path / "proc" / "version").write_text("Linux version 6.11.0-nvidia\n", encoding="utf-8")

    def run(cmd, timeout):
        if cmd[0] == "lscpu":
            return 0, GB10_LSCPU
        if cmd[0] == "nvidia-smi":
            return 0, GB10_SMI
        return 127, ""
    s = S._survey_linux(run, str(tmp_path))
    assert s.cpu == "Cortex-X925 + Cortex-A725"
    assert [(g.name, g.memory_gb, g.arch) for g in s.gpus] == [("NVIDIA GB10", 0.0, "12.1")]


def test_installer_screen_says_the_gb10_shares_memory(tmp_path):
    from celeris import install_flow as F
    from celeris.install_build import choose_build
    s = _gb10_system()
    b = choose_build(s)
    assert (b.kind, b.index) == ("cuda", "cu132")
    lines = F.summary_lines(s, b, str(tmp_path), 6, 100)
    mem = next(ln for ln in lines if "Memory" in ln)
    gpu_row = next(ln for ln in lines if ln.split()[:1] == ["GPU"])
    assert "122 GB (shared with the GPU)" in mem
    assert "NVIDIA GB10, shares the system's memory" in gpu_row and "0 GB" not in gpu_row
    assert "Cortex-X925 + Cortex-A725, 20 cores" in next(ln for ln in lines if "Processor" in ln)


def test_container_tf32_override_is_removed_on_import():
    code = ("import os, celeris; print(os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'), "
            "os.environ.get('CELERIS_TF32_OVERRIDE_REMOVED'))")
    env = dict(os.environ, TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="1", CELERIS_DEVICE="cpu")
    env.pop("CELERIS_KEEP_TF32_OVERRIDE", None)
    env.pop("CELERIS_TF32_OVERRIDE_REMOVED", None)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "None 1"
    env["CELERIS_KEEP_TF32_OVERRIDE"] = "1"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "1 None"
    env.pop("CELERIS_KEEP_TF32_OVERRIDE")
    env.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")                  # not set: nothing done, nothing said
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "None None"


def test_tf32_override_removal_is_in_the_run_log(tmp_path, monkeypatch):
    from celeris.project import Project, run_log
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Sharpen", {}, [], "t")
    monkeypatch.delenv("CELERIS_TF32_OVERRIDE_REMOVED", raising=False)
    with run_log([j], log=lambda *a: None):
        pass
    assert "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE" not in open(p.job(j.id).log_path, encoding="utf-8").read()
    monkeypatch.setenv("CELERIS_TF32_OVERRIDE_REMOVED", "1")
    with run_log([j], log=lambda *a: None):
        pass
    log = open(p.job(j.id).log_path, encoding="utf-8").read()
    assert log.count("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE was set in the environment and was removed") == 1


def test_container_tf32_override_after_torch_was_imported():
    """torch imported first (it has read the override: TF32 on): importing celeris turns TF32 off again."""
    code = ("import os, torch; torch.backends.cuda.matmul.allow_tf32 = True; import celeris; "
            "print(os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'), torch.backends.cuda.matmul.allow_tf32)")
    env = dict(os.environ, TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="1", CELERIS_DEVICE="cpu")
    env.pop("CELERIS_KEEP_TF32_OVERRIDE", None)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "None False"


def test_kernel_fallback_is_a_warning_in_the_run_log(tmp_path, monkeypatch, capsys):
    """A Triton kernel that does not compile or launch (Triton 3.4 refused splat's moments kernel on the GB10): one
    WARNING in the running job's run log and on stderr, once per kernel; nothing written after the job ended."""
    from celeris.project import Project, run_log
    monkeypatch.setattr(gpu, "_FALLBACKS", {})
    p = Project(str(tmp_path / "p"))
    j = p.new_job("Sharpen", {}, [], "t")
    with run_log([j], log=lambda *a: None):
        gpu.kernel_fallback("3D projection / insertion (splat.py)", RuntimeError("CompilationError: at 32:18:\nmore"))
        gpu.kernel_fallback("3D projection / insertion (splat.py)", RuntimeError("again"))
    gpu.kernel_fallback("another kernel", RuntimeError("after the job"))
    lines = open(p.job(j.id).log_path, encoding="utf-8").read().splitlines()
    warn = [ln for ln in lines if "WARNING: the GPU kernel" in ln]
    assert len(warn) == 1 and "CompilationError: at 32:18:" in warn[0] and "more" not in warn[0]
    assert "slower PyTorch path" in warn[0]
    assert capsys.readouterr().err.count("WARNING: the GPU kernel") == 2


def test_splat_disable_warns(monkeypatch):
    from celeris import splat
    seen = []
    monkeypatch.setattr(gpu, "kernel_fallback", lambda what, e=None: seen.append((what, str(e))))
    monkeypatch.setattr(splat, "_STATE", dict(splat._STATE))
    splat.disable(RuntimeError("boom"))
    assert seen == [("3D projection / insertion (splat.py)", "boom")] and splat._STATE["ok"] is False


def test_gb10_needs_the_cuda_13_build():
    """Compute capability 12.1 runs only the CUDA 13 builds (cu128's NVRTC has no 12.1): with a driver too old for it the
    installer says so instead of choosing cu128."""
    import dataclasses
    from celeris.install_build import choose_build
    s = _gb10_system()
    old = dataclasses.replace(s, gpus=[dataclasses.replace(g, driver="575.57.08") for g in s.gpus])
    b = choose_build(old)
    assert not b.ok and b.code == "driver_old" and "CUDA 13 build" in b.reason and "580" in b.fix
    x86 = dataclasses.replace(s, machine="x86_64", gpus=[dataclasses.replace(g, arch="12.0", driver="575.57.08")
                                                           for g in s.gpus])
    assert (choose_build(x86).ok, choose_build(x86).index) == (True, "cu128")      # 12.0 (RTX 50xx, PRO) keeps cu128


def test_a_run_log_that_fails_at_its_start_gives_back_clock_heartbeat_and_handles(tmp_path, monkeypatch):
    """run_log.__enter__ failing at its first writes (a full disk) left the job clock started, the heartbeat beating
    and the log open: __exit__ does not run then, and a process that runs more jobs timed none of them."""
    import pytest
    from celeris import clock, project, runstate
    from celeris.project import Project, run_log
    p = Project(str(tmp_path / "p"))
    j, j2 = p.new_job("Sharpen", {}, [], "t"), p.new_job("Sharpen", {}, [], "u")

    def full():
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(project, "version_line", full)
    lg = run_log([j], log=lambda *a: None)
    with pytest.raises(OSError):
        lg.__enter__()
    assert clock._start is None and runstate._beats == {} and all(f.closed for f in lg.fh)
    assert lg not in project._ACTIVE_LOGS
    monkeypatch.undo()
    with run_log([j2], log=lambda *a: None) as lg2:            # the next job of the process is timed as its own
        assert lg2.timing and clock._start == lg2.t0
    assert clock._start is None and runstate._beats == {}


def test_a_heartbeat_that_cannot_start_its_thread_keeps_no_record(tmp_path, monkeypatch):
    """beat_start recorded the jobs and then failed to start its thread (no thread to be had): run_log's undo runs only
    for a start that returned, so the records stayed for the life of the process."""
    import threading
    import pytest
    from celeris import runstate
    from celeris.project import Project
    j = Project(str(tmp_path / "p")).new_job("Sharpen", {}, [], "t")

    class NoThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

        def is_alive(self):
            return False
    monkeypatch.setattr(runstate, "_thread", [None])
    monkeypatch.setattr(runstate.threading, "Thread", NoThread)
    with pytest.raises(RuntimeError):
        runstate.beat_start([j])
    assert runstate._beats == {} and runstate._thread[0] is None
    assert threading.Thread is NoThread
