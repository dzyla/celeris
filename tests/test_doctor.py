# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""celeris doctor (celeris/doctor.py), on the CPU."""
import json
import os
import sys
from types import SimpleNamespace

import pytest

from celeris import cli, doctor


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    from celeris import gpu
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    gpu._backend.cache_clear()              # (a GPU backend an earlier test of this process found is not kept)
    yield
    gpu._backend.cache_clear()


def test_doctor_cpu_ok():
    r = doctor.check()
    assert r["ok"] is True and r["kind"] == "cpu" and r["problem"] == ""


def test_doctor_on_the_processor_says_no_gpu(capsys):
    """A run on the CPU (a container started without --gpus all) does not read as a passed GPU test."""
    assert doctor.main([]) == 0
    out = capsys.readouterr().out
    assert "No GPU is in use" in out and "GPU test passed" not in out


def test_doctor_reports_wrong_result(monkeypatch):
    monkeypatch.setattr(doctor, "_fft_on_device", lambda x: x * 0)
    r = doctor.check()
    assert r["ok"] is False and r["problem"] == "The GPU gave a wrong result." and r["fix"]


def test_doctor_reports_the_device_used(monkeypatch):
    """check(device) names the device it ran on, not the backend's default (the installer compares it with the build)."""
    from celeris import gpu
    monkeypatch.setattr(gpu, "kind", lambda: "cuda")
    monkeypatch.setattr(gpu, "name", lambda i=0: "NVIDIA GeForce RTX 5080")
    r = doctor.check("cpu")
    assert r["ok"] is True and r["kind"] == "cpu" and r["name"] == "CPU" and r["vendor"] == "CPU"


def test_doctor_error_never_raises(monkeypatch):
    def boom(x):
        raise RuntimeError("CUDA error: out of memory")
    monkeypatch.setattr(doctor, "_fft_on_device", boom)
    r = doctor.check()
    assert r["ok"] is False and "Close other programs" in r["fix"]


def test_cli_doctor_exit_code(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["doctor", "--json"])
    assert e.value.code == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_doctor_reports_the_python(capsys):
    r = doctor.check("cpu")
    assert r["python"].startswith("%d.%d." % sys.version_info[:2])
    assert doctor.python_warning((3, 12, 1)) == ""
    for v in ((3, 10, 0), (3, 11, 9), (3, 13, 0)):
        w = doctor.python_warning(v)
        assert f"Python {v[0]}.{v[1]}" in w and "requires Python 3.12" in w
    doctor.main([])
    out = capsys.readouterr().out
    assert ("Warning: " in out) is (sys.version_info[:2] != (3, 12))


def test_doctor_names_the_installers_torch(monkeypatch, capsys):
    """An install whose PyTorch is not the one its installer installs: doctor says so in one line (text and --json); a
    checkout of the user's own (no installer record beside it) gets no line."""
    from celeris import selfupdate
    note = ("PyTorch 2.11.0+cu130 is installed; this release is tested with 2.14.1 (cu130 build). Run the installer "
            "again (install.sh / the installer app) to move to it.")
    monkeypatch.setattr(selfupdate, "torch_note", lambda inst, commit=None, installed=None, macos=None: note)
    doctor.main([])
    assert note in capsys.readouterr().out
    doctor.main(["--json"])
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["torch_note"] == note
    monkeypatch.undo()
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    assert doctor.torch_note() == ""


CU126 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]          # torch 2.14.1+cu126
CU130 = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]               # torch 2.14.1+cu130


def test_doctor_names_a_gpu_the_build_has_no_code_for():
    """The CUDA 12.6 build on a Blackwell GPU (the -cu126 image on an RTX 5090) and the CUDA 13.0 build on a Pascal one
    are refused by name, with the image or build to use; GPUs inside the range pass (a cubin runs on a later minor
    version: sm_86 code on an 8.9 GPU; PTX on any later one)."""
    p, fix = doctor.arch_problem("NVIDIA GeForce RTX 5090", (12, 0), CU126, "2.14.1+cu126", "12.6", "615.71.09")
    assert "compute capability 12.0" in p and "5.0 to 9.0" in p and "main Celeris image" in fix
    assert "Update the NVIDIA driver" not in fix
    assert "Update the NVIDIA driver to 580" in doctor.arch_problem("B200", (10, 0), CU126, "", "12.6", "550.1")[1]
    p, fix = doctor.arch_problem("Tesla P100", (6, 0), CU130, "2.14.1+cu130", "13.0")
    assert "7.5 to 12.0" in p and "-cu126" in fix
    for cap in ((8, 6), (8, 9), (9, 0), (5, 2)):
        assert doctor.arch_problem("gpu", cap, CU126, "2.14.1+cu126", "12.6") == ("", "")
    assert doctor.arch_problem("gpu", (12, 1), CU130, "", "") == ("", "")
    assert doctor.arch_problem("gpu", (12, 0), CU126 + ["compute_90"], "", "") == ("", "")
    assert doctor.arch_problem("gpu", (12, 0), [], "", "") == ("", "")
    assert doctor.arch_problem("H100", (9, 0), ["sm_80", "sm_90a"], "", "") == ("", "")   # an exact cubin
    assert doctor.arch_problem("gpu", (9, 1), ["sm_80", "sm_90a"], "", "")[0]
    assert doctor.arch_problem("Jetson Orin", (8, 7), CU126, "", "")[0]                 # Tegra: sm_86 does not run
    assert doctor.arch_problem("Jetson Orin", (8, 7), CU126 + ["sm_87"], "", "") == ("", "")


def test_doctor_stops_before_the_workload_on_such_a_gpu(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "_arch_check", lambda torch, dev: ("no code for this GPU", "use the main image"))
    monkeypatch.setattr(doctor, "_fft_on_device", lambda x: (_ for _ in ()).throw(AssertionError("ran")))
    assert doctor.main([]) == 1
    out = capsys.readouterr().out
    assert "no code for this GPU" in out and "use the main image" in out and "passed" not in out


def test_doctor_recommends_a_published_image_for_rtx_5090(monkeypatch):
    import torch
    from celeris import gpu, selfupdate

    monkeypatch.setenv(selfupdate.IMAGE_ENV, "-cu126")
    monkeypatch.setattr(doctor, "_os_name", lambda: "linux")
    monkeypatch.setattr(doctor, "_driver", lambda: "575.57.08")
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(gpu, "nvidia_arch", lambda dev: ("NVIDIA GeForce RTX 5090", (12, 0), CU126))
    monkeypatch.setattr(gpu, "mem_get_info", lambda dev: (0, 0))

    result = doctor.check("cuda")

    assert not result["ok"] and "RTX 5090" in result["problem"]
    assert "main Celeris image" in result["fix"] and "580 or newer" in result["fix"]
    assert "pip" not in result["fix"] and "cu128" not in result["fix"]


def test_doctor_names_a_driver_too_old_for_the_build():
    """The main image (CUDA 13.0 build) on a 550 driver: PyTorch sees no GPU; the doctor says why and names the -cu126
    image instead of reporting a passed test on the processor."""
    p, fix = doctor.driver_problem("550.163.01", "13.0")
    assert "550.163.01" in p and "580 or newer" in p and "-cu126" in fix
    p, fix = doctor.driver_problem("520.61.05", "12.6")
    from celeris.install_build import DRIVER_FLOOR
    floor = DRIVER_FLOOR["windows" if os.name == "nt" else "linux"]["cu126"]     # (the floors differ by platform)
    assert f"{floor} or newer" in p and "-cu126" not in fix
    assert doctor.driver_problem("550.163.01", "12.6") == ("", "")
    assert doctor.driver_problem("615.71.09", "13.0") == ("", "")
    assert doctor.driver_problem("", "13.0") == ("", "") and doctor.driver_problem("550.1", None) == ("", "")


def test_doctor_on_the_processor_with_an_old_driver(monkeypatch):
    from celeris import gpu
    monkeypatch.delenv("CELERIS_DEVICE")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu, "default", lambda: "cpu")
    monkeypatch.setattr(doctor, "_driver", lambda: "550.163.01")
    monkeypatch.setattr(doctor, "driver_problem", lambda d, c, g=None: ("driver too old", "use -cu126"))
    r = doctor.check()
    assert r["ok"] is False and r["problem"] == "driver too old"
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")                  # the processor asked for: no driver check
    assert doctor.check()["ok"] is True
    monkeypatch.delenv("CELERIS_DEVICE")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert doctor.check()["ok"] is True


def test_doctor_forced_cuda_with_an_old_driver(monkeypatch):
    """CELERIS_DEVICE=cuda on a driver too old for the build: the workload fails; the doctor names the driver."""
    import torch
    from celeris import gpu

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "randn", lambda *a, **k: SimpleNamespace(to=lambda dev: None))
    monkeypatch.setattr(gpu, "mem_get_info", lambda dev: (0, 0))
    monkeypatch.setattr(doctor, "_driver", lambda: "550.163.01")
    monkeypatch.setattr(doctor, "_nvidia_gpus", lambda: [])
    monkeypatch.setattr(doctor, "_arch_check", lambda torch, dev: ("", ""))
    monkeypatch.setattr(doctor, "_other_gpus", lambda torch: "")
    monkeypatch.setattr(doctor, "driver_problem", lambda d, c, g=None: ("driver too old", "use -cu126"))
    def boom(x):
        raise RuntimeError("The NVIDIA driver on your system is too old")
    monkeypatch.setattr(doctor, "_fft_on_device", boom)
    r = doctor.check("cuda")
    assert r["ok"] is False and r["problem"] == "driver too old"


def test_doctor_names_the_driver_for_a_build_the_installer_does_not_offer():
    """A PyTorch for another CUDA version (pip install from its own index) with no GPU in use: the doctor still names the
    driver and the build, and every fix gives the pip route besides the installer."""
    p, fix = doctor.driver_problem("535.104.05", "12.4")
    assert "535.104.05" in p and "CUDA 12.4" in p and "No GPU" in p
    assert "--index-url https://download.pytorch.org/whl/cu126" in fix and "install again" in fix
    p, fix = doctor.driver_problem("550.163.01", "13.0")                # a known build: the pip route too
    assert "--index-url https://download.pytorch.org/whl/cu126" in fix
    p, fix = doctor.driver_problem("470.82.01", "12.1")
    assert "470.82.01" in p and "whl/cu118" in fix
    assert doctor.driver_problem("550.163.01", "12.6") == ("", "")     # (a known build the driver runs: not this)
    assert doctor.driver_problem("", "12.4") == ("", "") and doctor.driver_problem("550.1", None) == ("", "")
    _, fix = doctor._explain(RuntimeError("no kernel image is available"))
    assert "pip install" in fix and "--index-url" in fix


def test_doctor_names_visible_gpus_the_build_cannot_run():
    """A GTX 1080 beside an RTX 5090 with the CUDA 13.0 build: no mask is set, the doctor names the 1080 and says how
    to leave it out."""
    arch = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
    note = doctor.other_gpus_note([("NVIDIA GeForce RTX 5090", (12, 0)), ("NVIDIA GeForce GTX 1080", (6, 1))], arch)
    assert note.startswith("GPU 1 (NVIDIA GeForce GTX 1080, compute capability 6.1) cannot run this PyTorch build")
    assert "Left out" in note and "CUDA_VISIBLE_DEVICES" in note
    assert doctor.other_gpus_note([("NVIDIA GeForce RTX 5090", (12, 0))], arch) == ""
    assert doctor.other_gpus_note([("NVIDIA GeForce GTX 1080", (6, 1))], arch) == ""     # (device 0: the check's problem)
    assert doctor.other_gpus_note([("A", (6, 1)), ("B", (12, 0))], []) == ""


def test_doctor_skips_unsupported_cuda_device_from_install(tmp_path, monkeypatch):
    import torch
    from celeris import gpu, installer

    installer.write_record(str(tmp_path), {"source": "release", "complete": True, "build": {"kind": "cuda"},
                                           "supported_cuda_uuids": ["GPU-new"],
                                           "unsupported_cuda_uuids": ["GPU-old"]})
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "env"))
    monkeypatch.setenv("CELERIS_DEVICE", "cuda")
    devices = [("GTX 1080", (6, 1), "GPU-old"), ("RTX 5090", (12, 0), "GPU-new")]

    def index(dev):
        return int(str(dev).split(":")[-1]) if str(dev) != "cuda" else 0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(devices))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda dev: devices[index(dev)][0])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: devices[index(dev)][1])
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: SimpleNamespace(name=devices[i][0], uuid=devices[i][2]))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: CU130)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(gpu, "mem_get_info", lambda dev: (0, 0))
    monkeypatch.setattr(doctor, "_driver", lambda: "581.15")
    moved = []

    def fake_to(tensor, dev):
        moved.append(str(dev))
        return tensor

    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    result = doctor.check()
    assert result["ok"] and result["name"] == "RTX 5090"
    assert moved and set(moved) == {"cuda:1"}
    assert "GTX 1080" in result["gpu_note"] and "skip" in result["gpu_note"].lower()


def test_doctor_suggests_a_build_for_the_gpu_too():
    """A GTX 1080 (Pascal, 6.1) on driver 580 with a build that sees no GPU: the pip route names the build the
    installer would choose for this GPU (cu126), not the newest the driver runs (cu132 has no Pascal code)."""
    from celeris.install_survey import GPU
    pascal = [GPU("nvidia", "NVIDIA GeForce GTX 1080", 8.0, "580.65.06", "6.1")]
    _, fix = doctor.driver_problem("580.65.06", "12.4", pascal)
    assert "whl/cu126" in fix and "cu132" not in fix
    _, fix = doctor.driver_problem("580.65.06", "12.4", [GPU("nvidia", "NVIDIA RTX 5090", 32.0, "580.65.06", "12.0")])
    assert "whl/cu132" in fix
    _, fix = doctor.driver_problem("580.65.06", "12.4")               # (GPUs unknown: the driver alone)
    assert "whl/cu132" in fix


def test_doctor_recommends_a_driver_upgrade_for_gb10():
    from celeris.install_survey import GPU

    gb10 = GPU("nvidia", "NVIDIA GB10", 0.0, "575.57.08", "12.1")
    _, arch_fix = doctor.arch_problem(gb10.name, (12, 1), CU126, "2.14.1+cu126", "12.6", gb10.driver)
    problem, compiler_fix = doctor.arch_problem(gb10.name, (12, 1), CU130, "2.11.0+cu128", "12.8", gb10.driver)
    assert "cannot compile kernels" in problem
    _, driver_fix = doctor.driver_problem(gb10.driver, "13.0", [gb10])
    for fix in (arch_fix, compiler_fix, driver_fix):
        assert "580 or newer" in fix
        assert "cu128" not in fix and "tagged -cu126" not in fix


def test_doctor_keeps_cuda_workload_error_when_device_is_available(monkeypatch):
    import torch
    from celeris import gpu

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(doctor, "_driver", lambda: "575.57.08")
    monkeypatch.setattr(doctor, "_nvidia_gpus", lambda: [])
    monkeypatch.setattr(doctor, "_arch_check", lambda *_: ("", ""))
    monkeypatch.setattr(doctor, "_other_gpus", lambda *_: "")
    monkeypatch.setattr(torch, "randn", lambda *a, **k: SimpleNamespace(to=lambda dev: None))
    monkeypatch.setattr(gpu, "mem_get_info", lambda dev: (0, 0))

    def out_of_memory(_):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(doctor, "_fft_on_device", out_of_memory)
    result = doctor.check("cuda")

    assert result["problem"] == "The GPU ran out of memory."
    assert "Close other programs" in result["fix"]


@pytest.mark.parametrize("flag, code, stream, phrase", [
    ("--help", 0, "out", "usage: celeris doctor"),
    ("-h", 0, "out", "usage: celeris doctor"),
    ("--unknown", 2, "err", "unrecognized arguments: --unknown"),
])
def test_doctor_validates_arguments_before_running(flag, code, stream, phrase, monkeypatch, capsys):
    monkeypatch.setattr(doctor, "check", lambda: pytest.fail("doctor started the workload"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["doctor", flag])
    assert exc.value.code == code
    assert phrase in getattr(capsys.readouterr(), stream)


def test_cpu_doctor_does_not_probe_nvidia_devices(monkeypatch):
    from celeris import gpu

    probes = []
    monkeypatch.setattr(gpu, "nvidia_devices", lambda: probes.append(True))
    assert doctor.check()["ok"]
    assert probes == []


def test_device_label_names_the_backend_once():
    from celeris.doctor import device_label
    assert device_label(dict(name="Apple M5 Pro (Apple MPS)", vendor="Apple Silicon (MPS)")) == "Apple M5 Pro (Apple MPS)"
    assert device_label(dict(name="NVIDIA GeForce RTX 5090", vendor="NVIDIA (CUDA)")) == \
        "NVIDIA GeForce RTX 5090 (NVIDIA (CUDA))"
    assert device_label(dict(name="CPU", vendor="CPU")) == "CPU"


def test_pytorch_floor_agrees_everywhere_and_old_versions_are_named():
    """pyproject's torch floor, doctor's MIN_TORCH and every PyTorch the installer pins agree: safeload needs
    torch.serialization.safe_globals with named aliases (2.6)."""
    import pathlib
    import re
    from celeris import doctor, install_build
    root = pathlib.Path(__file__).resolve().parents[1]
    floor = re.search(r'"torch>=(\d+)\.(\d+)"', (root / "pyproject.toml").read_text(encoding="utf-8"))
    assert floor and (int(floor.group(1)), int(floor.group(2))) == doctor.MIN_TORCH
    pins = [v for v in install_build.TORCH.values() if v] + [v for _, v in install_build.MACOS_TORCH if v]
    assert pins and not any(doctor.torch_too_old(v) for v in pins)
    assert doctor.torch_too_old("2.4.1+cu124") and doctor.torch_too_old("2.5.1")
    assert not doctor.torch_too_old("2.6.0") and not doctor.torch_too_old("2.15.0+cu132") and not doctor.torch_too_old("")


def test_doctor_names_a_pytorch_below_the_floor(monkeypatch):
    import torch
    from celeris import doctor
    monkeypatch.setattr(torch, "__version__", "2.5.1+cu124")
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    r = doctor.check(device="cpu")
    assert not r["ok"] and "older than 2.6" in r["problem"] and "installer again" in r["fix"]


def test_safeload_says_which_pytorch_it_needs(monkeypatch, tmp_path):
    """A PyTorch without torch.serialization.safe_globals: a plain message naming 2.6, not an AttributeError."""
    import pytest
    import torch
    from celeris import safeload
    monkeypatch.delattr(torch.serialization, "safe_globals", raising=False)
    with pytest.raises(RuntimeError, match="PyTorch 2.6 or newer"):
        safeload.torch_load(str(tmp_path / "none.pt"))


@pytest.mark.parametrize("message", ["CUDA error: all CUDA-capable devices are busy or unavailable",
                                     "CUDA error: the launch timed out and was terminated",
                                     "temporarily unavailable"])
def test_doctor_preserves_transient_device_error_for_installer_retry(monkeypatch, message):
    def busy(x):
        raise RuntimeError(message)
    monkeypatch.setattr(doctor, "_fft_on_device", busy)
    result = doctor.check()
    assert not result["ok"] and result.get("retryable")


def test_compiler_check_names_a_missing_compiler(monkeypatch):
    """Triton there and no C compiler: doctor says what is lost (the GPU kernels' PyTorch fallback) and what to install;
    no Triton (Windows / macOS wheels): nothing to say."""
    import importlib.util
    from celeris import install_survey
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "triton" else None)
    monkeypatch.setattr(install_survey, "c_compiler", lambda *a, **k: "")
    note = doctor.compiler_check()
    assert note == install_survey.NO_COMPILER and "slower" in note and "apt install gcc" in note
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    assert doctor.compiler_check() == ""


def test_compiler_check_builds_a_python_extension(monkeypatch):
    """A compiler that cannot build the test file (the C library or Python headers missing) is named with its error."""
    import importlib.util
    import subprocess
    from celeris import install_survey
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "triton" else None)
    monkeypatch.setattr(install_survey, "c_compiler", lambda *a, **k: "/usr/bin/gcc")
    seen = []

    def run(cmd, **k):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "", "probe.c:1:10: fatal error: Python.h: No such file or directory")
    note = doctor.compiler_check(run=run)
    assert "gcc could not build a test file" in note and "Python.h" in note and "slower" in note
    assert seen[0][0] == "/usr/bin/gcc" and "-shared" in seen[0] and "-fPIC" in seen[0]
    ok = doctor.compiler_check(run=lambda cmd, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    assert ok == ""


def test_survey_finds_the_compiler_as_triton_does():
    from celeris import install_survey as S
    found = {"gcc": "/usr/bin/gcc", "clang": "/usr/bin/clang", "/opt/cc": "/opt/cc"}
    assert S.c_compiler({}, found.get) == "/usr/bin/gcc"
    assert S.c_compiler({}, {"clang": "/usr/bin/clang"}.get) == "/usr/bin/clang"
    assert S.c_compiler({"CC": "/opt/cc"}, found.get) == "/opt/cc"
    assert S.c_compiler({"CC": "/missing"}, found.get) == "" and S.c_compiler({}, {}.get) == ""


def test_compiler_check_without_a_temporary_folder_says_nothing(monkeypatch):
    """No temporary folder (a full disk): no answer, and the doctor's own result is left as it is."""
    import importlib.util
    import tempfile
    from celeris import install_survey
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "triton" else None)
    monkeypatch.setattr(install_survey, "c_compiler", lambda *a, **k: "/usr/bin/gcc")

    def full(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(tempfile, "TemporaryDirectory", full)
    assert doctor.compiler_check() == ""
