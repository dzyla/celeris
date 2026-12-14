# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

import glob
import os
import re

import pytest

from celeris import install_build as ib
from celeris.install_survey import GPU, System


def sysm(gpus, os="linux", machine="x86_64"):
    return System(os=os, os_label=os, machine=machine, wsl=False, cluster=None, cpu="cpu", cores=8,
                  memory_gb=32.0, wsl_memory_gb=None, gpus=gpus)


def nv(name, arch, drv, gb=16.0):
    return GPU("nvidia", name, gb, drv, arch)


def test_5080_driver_581_gets_cu132():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 5080", "12.0", "581.15")], "windows"))
    assert (b.kind, b.index, b.ok) == ("cuda", "cu132", True)
    assert "CUDA 13.2" in b.reason and "581.15" in b.reason


def test_5080_driver_575_gets_cu128():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 5080", "12.0", "575.64.03")]))
    assert (b.kind, b.index, b.ok) == ("cuda", "cu128", True) and "CUDA 12.8" in b.reason


def test_driver_580_boundary():
    assert ib.choose_build(sysm([nv("NVIDIA RTX A6000", "8.6", "580.65.06")])).index == "cu132"
    assert ib.choose_build(sysm([nv("NVIDIA RTX A6000", "8.6", "579.99")])).index == "cu128"


def test_volta_not_in_cu132_or_cu128_gets_cu126():
    # the cu128 wheels (torch 2.11.0) carry sm_75 ... sm_120 only: a V100 (7.0) there finds no kernel image
    b = ib.choose_build(sysm([nv("Tesla V100-SXM2-32GB", "7.0", "581.15", 32.0)]))
    assert (b.index, b.ok) == ("cu126", True)
    b = ib.choose_build(sysm([nv("Tesla V100-SXM2-32GB", "7.0", "575.64.03", 32.0)]))
    assert (b.index, b.ok) == ("cu126", True)


def test_turing_at_driver_575_gets_cu128():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 2080 Ti", "7.5", "575.64.03", 11.0)]))
    assert (b.index, b.ok) == ("cu128", True)


def test_pascal_at_driver_581_gets_cu126():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", "581.15")]))
    assert (b.index, b.ok) == ("cu126", True)


def test_1080_plus_5090_driver_581_gets_cu132():
    g1, g2 = nv("NVIDIA GeForce GTX 1080", "6.1", "581.15"), nv("NVIDIA GeForce RTX 5090", "12.0", "581.15")
    b = ib.choose_build(sysm([g1, g2]))
    assert (b.index, b.uses) == ("cu132", [g2])
    assert b.unused[0][0] is g1 and "too old for the CUDA 13.2 build" in b.unused[0][1]


def test_blackwell_without_cu128_or_cu13x_stops(monkeypatch):
    monkeypatch.setattr(ib, "PUBLISHED", {"cu126", "cpu"})
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 5090", "12.0", "581.15")]))
    assert not b.ok and b.code == "driver_old" and "CUDA 12.8 or CUDA 13" in b.reason


def test_cu132_and_cu130_published_and_overridable():
    assert {"cu132", "cu130", "rocm7.1"} <= ib.PUBLISHED
    for index in ("cu132", "cu130"):
        b = ib.choose_build(sysm([]), index)
        assert (b.kind, b.index, b.ok) == ("cuda", index, True)


def test_cu132_replaces_cu130_without_stranding_a_gpu_or_driver():
    """cu132 (torch 2.15.0, GHSA-v32g-mr63-3j83 fixed) takes cu130's place in the ladder: the same driver floor (CUDA
    13.x minor version compatibility from 580) and the same compute capabilities, so every computer cu130 was chosen
    for gets cu132; cu130 stays published for --torch-index cu130 at 2.14.1, the newest it has."""
    for table in (ib.DRIVER_FLOOR["linux"], ib.DRIVER_FLOOR["windows"], ib.CAP_MIN, ib.CAP_MAX):
        assert table.get("cu132") == table.get("cu130")
    assert "cu132" in ib.BLACKWELL and "cu132" in ib.ARM64_INDEXES and "cu130" not in ib.CUDA_LADDER
    assert (ib.TORCH["cu132"], ib.TORCH["cu130"]) == ("2.15.0", "2.14.1")


def test_a6000_driver_550_gets_cu126():
    b = ib.choose_build(sysm([nv("NVIDIA RTX A6000", "8.6", "550.54.15")] * 4))
    assert (b.index, b.ok, len(b.uses)) == ("cu126", True, 4)


def test_driver_with_three_digit_minor():
    b = ib.choose_build(sysm([nv("NVIDIA RTX A6000", "8.6", "550.127.05")]))
    assert (b.index, b.ok) == ("cu126", True)


def test_5080_with_driver_560_stops():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 5080", "12.0", "560.35.03")]))
    assert not b.ok and "570" in b.fix


def test_driver_510_stops_without_cu118(monkeypatch):
    monkeypatch.setattr(ib, "PUBLISHED", ib.PUBLISHED - {"cu118"})
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 3060", "8.6", "510.60.02")]))
    assert not b.ok and "525" in b.fix


def test_driver_510_gets_cu118_when_published():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 3060", "8.6", "510.60.02")]))
    assert (b.index, b.ok) == ("cu118", True)


def test_gtx1080_gets_cu126():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", "576.80")]))
    assert (b.index, b.ok) == ("cu126", True)


def test_1080_plus_5090_driver_575():
    g1, g2 = nv("NVIDIA GeForce GTX 1080", "6.1", "575.10"), nv("NVIDIA GeForce RTX 5090", "12.0", "575.10")
    b = ib.choose_build(sysm([g1, g2]))
    assert b.index == "cu128" and b.uses == [g2]
    assert b.unused[0][0] is g1 and "too old" in b.unused[0][1]


def test_unknown_arch_uses_driver_alone():
    assert ib.choose_build(sysm([nv("NVIDIA GeForce GTX 980", "", "552.22")])).index == "cu126"


def test_windows_video_driver_is_unknown():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 4090", "", "32.0.15.7602")], "windows"))
    assert not b.ok and b.kind != "cpu"
    assert b.fix == "Install the NVIDIA driver (or update it), then run install again"


def test_mi100_linux_rocm():
    b = ib.choose_build(sysm([GPU("amd", "AMD Instinct MI100", 32.0, "", "gfx908")]))
    assert (b.kind, b.index, b.ok) == ("rocm", "rocm7.1", True)


def test_amd_windows_is_cpu_build():
    g = GPU("amd", "AMD Radeon 780M", 0.0, "", "")
    b = ib.choose_build(sysm([g], "windows"))
    assert (b.kind, b.index, b.ok) == ("cpu", "cpu", True)
    assert "AMD Radeon 780M" in b.reason and "Windows" in b.reason and b.unused[0][0] is g


def test_amd_arch_outside_rocm_is_cpu_build():
    b = ib.choose_build(sysm([GPU("amd", "AMD Radeon RX 580", 8.0, "", "gfx803")]))
    assert (b.kind, b.ok) == ("cpu", True) and "gfx803" in b.reason and len(b.unused) == 1


def test_amd_empty_arch_is_cpu_build():
    b = ib.choose_build(sysm([GPU("amd", "AMD Radeon", 8.0, "", "")]))
    assert (b.kind, b.ok) == ("cpu", True) and "unknown" in b.reason


def test_amd_override_forces_rocm():
    assert ib.choose_build(sysm([], "windows"), "rocm7.1").index == "rocm7.1"


def test_mixed_nvidia_amd_intel():
    n = nv("NVIDIA GeForce RTX 4070", "8.9", "560.94")
    a, i = GPU("amd", "AMD Radeon", 8.0, "", "gfx1100"), GPU("intel", "Intel Arc A770", 16.0, "", "0x56a0")
    b = ib.choose_build(sysm([i, a, n]))
    assert b.kind == "cuda" and b.uses == [n] and {id(g) for g, _ in b.unused} == {id(a), id(i)}


def test_override_mps():
    b = ib.choose_build(sysm([]), "mps")
    assert (b.kind, b.index, b.ok) == ("mps", None, True)


def test_override_unpublished_index():
    b = ib.choose_build(sysm([]), "cu999")
    assert not b.ok and b.fix


def test_no_published_index_covers_pascal(monkeypatch):
    monkeypatch.setattr(ib, "PUBLISHED", {"cu128", "cpu"})
    b = ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", "576.80")]))
    assert not b.ok and "too old" not in b.reason


def test_unparseable_driver_names_the_failing_gpu():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 4090", "8.9", "576.80"), nv("NVIDIA TITAN", "", "32.0.1")]))
    assert not b.ok and "TITAN" in b.reason


def test_intel_arc_xpu():
    b = ib.choose_build(sysm([GPU("intel", "Intel Arc A770", 16.0, "", "0x56a0")], "windows"))
    assert (b.kind, b.index, b.ok) == ("xpu", "xpu", True)


def test_intel_uhd_is_no_gpu_cpu_build():
    b = ib.choose_build(sysm([GPU("intel", "Intel UHD Graphics 770", 0.0, "", "0x4688")]))
    assert (b.kind, b.index, b.ok) == ("cpu", "cpu", True) and "UHD" in b.reason


def test_nvidia_wins_over_intel():
    n, i = nv("NVIDIA GeForce RTX 4070", "8.9", "560.94"), GPU("intel", "Intel Arc A770", 16.0, "", "0x56a0")
    b = ib.choose_build(sysm([i, n], "windows"))
    assert b.kind == "cuda" and b.uses == [n] and b.unused[0][0] is i


def test_apple_mps_index_none():
    b = ib.choose_build(sysm([GPU("apple", "Apple M3", 24.0, "", "")], "macos", "arm64"))
    assert (b.kind, b.index, b.ok) == ("mps", None, True)


def test_intel_mac_stops():
    b = ib.choose_build(sysm([], "macos", "x86_64"))
    assert not b.ok and b.fix


def test_override_cpu():
    b = ib.choose_build(sysm([nv("NVIDIA GeForce RTX 5080", "12.0", "581.15")]), "cpu")
    assert (b.kind, b.index, b.ok) == ("cpu", "cpu", True)


def test_override_index():
    b = ib.choose_build(sysm([]), "cu126")
    assert (b.kind, b.index, b.ok) == ("cuda", "cu126", True)
    assert ib.index_url("cu126") == "https://download.pytorch.org/whl/cu126"


def test_unsupported_amd_plus_arc_gets_xpu():
    a, i = GPU("amd", "AMD Radeon 780M", 0.0, "", "gfx1103"), GPU("intel", "Intel Arc A770", 16.0, "", "0x56a0")
    b = ib.choose_build(sysm([a, i]))
    assert (b.kind, b.index, b.uses) == ("xpu", "xpu", [i])
    assert [g for g, _ in b.unused] == [a] and "gfx1103" in b.unused[0][1]


def test_unsupported_amd_plus_uhd_each_has_its_reason():
    a, i = GPU("amd", "AMD Radeon RX 580", 0.0, "", "gfx803"), GPU("intel", "Intel UHD Graphics 770", 0.0, "", "0x4688")
    b = ib.choose_build(sysm([a, i]))
    assert (b.kind, b.index, b.ok) == ("cpu", "cpu", True)
    why = dict((g.name, w) for g, w in b.unused)
    assert "ROCm" in why[a.name] and "GPU computing" in why[i.name]
    assert "RX 580" in b.reason and "UHD" in b.reason


def test_amd_igpu_with_override_plus_uhd():
    """A 780M (gfx1103) is run as gfx1100 by the override (not validated); the UHD stays unused with its reason."""
    a, i = GPU("amd", "AMD Radeon 780M", 0.0, "", "gfx1103"), GPU("intel", "Intel UHD Graphics 770", 0.0, "", "0x4688")
    b = ib.choose_build(sysm([a, i]))
    assert (b.kind, b.uses, b.env) == ("rocm", [a], {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"})
    assert [g for g, _ in b.unused] == [i] and "GPU computing" in b.unused[0][1]


def test_codes_name_the_installer_message(monkeypatch):
    assert ib.choose_build(sysm([nv("NVIDIA GeForce RTX 5080", "12.0", "581.15")])).code == ""
    assert ib.choose_build(sysm([nv("NVIDIA GeForce RTX 5080", "12.0", "560.35.03")])).code == "driver_old"
    assert ib.choose_build(sysm([nv("NVIDIA GeForce RTX 3060", "8.6", "31.0.15.3623")])).code == "driver_missing"
    assert ib.choose_build(sysm([], "macos", "x86_64")).code == "intel_mac"
    assert ib.choose_build(sysm([GPU("amd", "AMD Radeon RX 7900 XTX", 24.0, "", "")], "windows")).code == "amd_windows"
    assert ib.choose_build(sysm([GPU("amd", "AMD Instinct MI100", 32.0, "", "gfx908")])).code == ""
    assert ib.choose_build(sysm([])).code == ""
    monkeypatch.setattr(ib, "PUBLISHED", {"cu128", "cpu"})
    b = ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", "580.65.06")]))
    assert (b.ok, b.code) == (False, "gpu_too_old")
    monkeypatch.setattr(ib, "PUBLISHED", {"cu126", "cpu"})
    assert ib.choose_build(sysm([nv("NVIDIA GeForce RTX 3060", "8.6", "510.60.02")])).code == "driver_old"


def intel(name, dev, mem=4.0):
    return GPU("intel", name, mem, "32.0.101.9028", dev)


def test_panther_lake_gets_xpu():
    g = intel("Intel(R) Graphics", "0xb090")
    b = ib.choose_build(sysm([g], "windows"))
    assert (b.kind, b.index, b.uses, b.unvalidated) == ("xpu", "xpu", [g], [])


def test_unknown_newer_intel_is_tried_and_marked_unvalidated():
    g = intel("Intel(R) Arc(TM) Graphics", "0xfffe")
    b = ib.choose_build(sysm([g], "windows"))
    assert (b.kind, b.index, b.uses, b.unvalidated) == ("xpu", "xpu", [g], [g])
    assert "not validated by Celeris" in b.reason


def test_uhd_stays_cpu():
    b = ib.choose_build(sysm([intel("Intel(R) UHD Graphics 770", "0x4688")], "windows"))
    assert (b.kind, b.uses, b.unvalidated) == ("cpu", [], [])


def test_explicit_intel_xpu_fills_uses():
    """--gpu intel / --torch-index xpu: the Intel GPU is "used", the screen does not say "not used"."""
    g = intel("Intel(R) Graphics", "0xb090")
    other = GPU("nvidia", "NVIDIA GeForce RTX 3050", 4.0, "576.80", "8.6")
    b = ib.choose_build(sysm([g, other], "windows"), "xpu")
    assert (b.kind, b.index, b.ok, b.uses) == ("xpu", "xpu", True, [g])
    assert [u for u, _ in b.unused] == [other]
    c = ib.choose_build(sysm([g, other], "windows"), "cu128")
    assert c.uses == [other] and [u for u, _ in c.unused] == [g]
    assert ib.choose_build(sysm([g], "windows"), "cpu").uses == []
    assert ib.choose_build(sysm([intel("Intel(R) Graphics", "0xfffe")], "windows"), "xpu").unvalidated


def test_hopper_kepler_and_data_centre_blackwell():
    # wheel architectures as measured: cu126 sm_50 ... sm_90, cu118 sm_37 + sm_50 ... sm_90, cu128 / cu132 from sm_75
    assert ib.choose_build(sysm([nv("NVIDIA H100 80GB HBM3", "9.0", "550.54.15", 80.0)])).index == "cu126"
    assert ib.choose_build(sysm([nv("NVIDIA H100 80GB HBM3", "9.0", "575.64.03", 80.0)])).index == "cu128"
    b = ib.choose_build(sysm([nv("Tesla K80", "3.7", "550.54.15", 12.0)]))
    assert (b.index, b.ok) == ("cu118", True)                 # cu126 starts at Maxwell
    b = ib.choose_build(sysm([nv("NVIDIA B200", "10.0", "575.64.03", 180.0)]))
    assert (b.index, b.ok) == ("cu128", True)
    b = ib.choose_build(sysm([nv("NVIDIA B200", "10.0", "550.54.15", 180.0)]))
    assert not b.ok and b.code == "driver_old"                 # cu126 has no sm_100
    b = ib.choose_build(sysm([nv("Tesla K80", "3.7", "581.15", 12.0), nv("NVIDIA B200", "10.0", "581.15", 180.0)]))
    assert b.index == "cu132" and [g.name for g in b.uses] == ["NVIDIA B200"]


# ---- small devices: 64-bit ARM (Raspberry Pi, Jetson, ARM servers), 32-bit systems, AMD iGPUs (not tested on hardware)

def jetson(release, name="NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super"):
    s = sysm([nv(name, "8.7", "", 7.4)], machine="aarch64")
    s.jetson = release
    return s


def test_jetson_jetpack6_gets_the_jetson_ai_lab_index():
    b = ib.choose_build(jetson("R36.4.3"))
    assert (b.kind, b.index, b.ok, b.code) == ("cuda", "jp6-cu129", True, "")
    assert b.uses == b.unvalidated and len(b.uses) == 1 and "JetPack 6" in b.reason
    assert ib.index_url(b.index) == "https://pypi.jetson-ai-lab.io/jp6/cu129"


def test_jetson_jetpack7_gets_cu132_and_jetpack5_the_cpu_build():
    assert (ib.choose_build(jetson("R38.2.0")).kind, ib.choose_build(jetson("R38.2.0")).index) == ("cuda", "cu132")
    b = ib.choose_build(jetson("R35.6.1"))
    assert (b.kind, b.index, b.ok) == ("cpu", "cpu", True) and "JetPack 6" in b.reason and len(b.unused) == 1


def test_jetson_with_nvidia_smi_rows_is_still_a_jetson():
    """JetPack 7's nvidia-smi gives a driver version: the Jetson rule decides, not the desktop driver ladder."""
    s = jetson("R36.4.3")
    s.gpus[0].driver = "540.4.0"
    assert ib.choose_build(s).index == "jp6-cu129"


def test_raspberry_pi_64_bit_gets_the_cpu_build():
    b = ib.choose_build(sysm([], machine="aarch64"))
    assert (b.kind, b.index, b.ok, b.code) == ("cpu", "cpu", True, "") and "ARM" in b.reason


def test_32_bit_system_stops():
    for m in ("armv7l", "armv6l"):
        b = ib.choose_build(sysm([], machine=m))
        assert (b.ok, b.code) == (False, "arm32") and "64-bit" in b.fix
    assert ib.choose_build(sysm([], machine="armv7l"), "cpu").code == "arm32"    # no override helps


def test_arm_server_nvidia_uses_only_aarch64_indexes(monkeypatch):
    b = ib.choose_build(sysm([nv("NVIDIA GH200 480GB", "9.0", "580.65.06", 96.0)], machine="aarch64"))
    assert (b.kind, b.index) == ("cuda", "cu132")
    b = ib.choose_build(sysm([nv("NVIDIA A100", "8.0", "510.47.03", 40.0)], machine="aarch64"))
    assert not b.ok                                           # x86 would get cu118: no aarch64 cu118 wheels
    monkeypatch.setattr(ib, "PUBLISHED", ib.PUBLISHED | {"cu118"})
    assert ib.choose_build(sysm([nv("NVIDIA A100", "8.0", "510.47.03", 40.0)])).index == "cu118"


def test_arm_amd_or_intel_gpu_is_not_used():
    a = GPU("amd", "AMD Radeon RX 7600", 8.0, "", "gfx1102")
    b = ib.choose_build(sysm([a], machine="aarch64"))
    assert (b.kind, b.index, b.uses) == ("cpu", "cpu", []) and b.unused[0][0] is a and "ARM" in b.unused[0][1]


def test_amd_igpu_gets_rocm_with_the_gfx_override():
    for arch, ver, run_as in (("gfx1103", "11.0.0", "gfx1100"), ("gfx1035", "10.3.0", "gfx1030"),
                              ("gfx1151", "11.0.0", "gfx1100")):
        g = GPU("amd", "AMD Radeon Graphics", 0.5, "", arch)
        b = ib.choose_build(sysm([g]))
        assert (b.kind, b.index, b.ok, b.uses, b.unvalidated) == ("rocm", "rocm7.1", True, [g], [g])
        assert b.env == {"HSA_OVERRIDE_GFX_VERSION": ver} and run_as in b.reason and arch in b.reason
    b = ib.choose_build(sysm([GPU("amd", "AMD Instinct MI100", 32.0, "", "gfx908")]))
    assert b.env == {} and b.unvalidated == []                # a native architecture needs no override


def test_amd_igpu_loses_to_a_native_gpu_and_is_cpu_on_windows():
    igpu = GPU("amd", "AMD Radeon 780M", 0.5, "", "gfx1103")
    dgpu = GPU("amd", "AMD Radeon RX 7900 XTX", 24.0, "", "gfx1100")
    b = ib.choose_build(sysm([igpu, dgpu]))
    assert b.uses == [dgpu] and b.env == {"ROCR_VISIBLE_DEVICES": "1"}     # the iGPU hidden from ROCm
    assert ib.choose_build(sysm([igpu], "windows")).kind == "cpu"
    assert ib.choose_build(sysm([igpu, nv("NVIDIA GeForce RTX 4070", "8.9", "560.94")])).kind == "cuda"


def test_jetson_override_index_is_cuda():
    b = ib.choose_build(sysm([], machine="aarch64"), "jp6-cu129")
    assert (b.kind, b.index, b.ok) == ("cuda", "jp6-cu129", True)


def test_ryzen_desktop_igpu_gfx1036_is_not_run_by_override():
    b = ib.choose_build(sysm([GPU("amd", "AMD Radeon Graphics", 0.5, "", "gfx1036")]))
    assert (b.kind, b.env) == ("cpu", {}) and "gfx1036" in b.reason


def test_two_override_gpus_run_one_and_hide_the_other():
    a, c = GPU("amd", "AMD Radeon 780M", 0.5, "", "gfx1103"), GPU("amd", "AMD Radeon RX 6700 XT", 12.0, "", "gfx1031")
    b = ib.choose_build(sysm([a, c]))
    assert b.uses == [a] and b.env == {"HSA_OVERRIDE_GFX_VERSION": "11.0.0", "ROCR_VISIBLE_DEVICES": "0"}
    assert [g for g, _ in b.unused] == [c]


def test_explicit_rocm_index_on_an_override_gpu_sets_the_environment():
    a = GPU("amd", "AMD Radeon 780M", 0.5, "", "gfx1103")
    for b in (ib.choose_build(sysm([a]), "rocm7.1"),):
        assert (b.kind, b.uses, b.unvalidated) == ("rocm", [a], [a])
        assert b.env == {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"}
    mi = GPU("amd", "AMD Instinct MI100", 32.0, "", "gfx908")
    assert ib.choose_build(sysm([mi]), "rocm7.1").env == {}
    assert ib.choose_build(sysm([a, mi]), "rocm7.1").env == {"ROCR_VISIBLE_DEVICES": "1"}


def test_32_bit_userland_on_a_64_bit_kernel_stops():
    s = sysm([], machine="aarch64")
    s.userland_bits = 32
    b = ib.choose_build(s)
    assert (b.ok, b.code) == (False, "arm32") and "32-bit programs" in b.reason and "64-bit" in b.fix


def test_torch_version_exact_per_index():
    """Every index the installer offers (but the one-version Jetson index) installs one exact PyTorch version."""
    assert set(ib.TORCH) - {None} <= ib.PUBLISHED
    assert ib.PUBLISHED - set(ib.TORCH) == {"jp6-cu129"}
    assert ib.torch_requirement("cu132") == "torch==2.15.0" and ib.torch_requirement("cu128") == "torch==2.11.0"
    assert ib.torch_requirement("cu130") == "torch==2.14.1" and ib.torch_requirement("cu126") == "torch==2.14.1"
    assert ib.torch_requirement("jp6-cu129") == "torch"


@pytest.mark.parametrize("macos, want", [("15.1", "2.15.0"), ("26.0", "2.15.0"), ("14.0", "2.14.1"), ("14.7.2", "2.14.1"),
                                         ("13.6.1", "2.11.0"), ("12.7", "2.11.0"), ("11.7.10", "2.11.0"), ("", "2.15.0")])
def test_torch_version_by_macos(macos, want):
    """Apple silicon: macOS 15 and newer the pin; 14 torch 2.14.1 (2.15's Metal needs 15); 11 - 13 2.11.0 (the newest wheel
    for them, macosx_11_0), on the default (Metal) build and the cpu build alike. Other indexes ignore the macOS version."""
    assert ib.torch_version(None, macos) == want and ib.torch_version("cpu", macos) == want
    assert ib.torch_requirement(None, macos) == f"torch=={want}"
    assert ib.torch_version("cu130", macos) == "2.14.1"


def _mac(version):
    return System(os="macos", os_label=f"macOS {version}", machine="arm64", wsl=False, cluster=None, cpu="Apple M1",
                  cores=8, memory_gb=16.0, wsl_memory_gb=None, gpus=[GPU("apple", "Apple M1", 16.0, "", "")])


@pytest.mark.parametrize("version, kind", [("13.6.1", "cpu"), ("12.7", "cpu"), ("11.0", "cpu"), ("14.0", "mps"),
                                           ("15.2", "mps")])
def test_metal_from_macos_14(version, kind):
    """Before macOS 14 the installed PyTorch cannot use Metal: the CPU build, with a note naming macOS 14."""
    b = ib.choose_build(_mac(version))
    assert (b.kind, b.ok) == (kind, True)
    if kind == "cpu":
        assert b.index == "cpu" and b.uses == [] and "Metal) from macOS 14 on" in b.reason and "update macOS" in b.reason
        assert b.unused and b.unused[0][0].vendor == "apple"
    else:
        assert b.index is None and b.uses


def _root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


DOCKERFILES = ("Dockerfile", "container/Dockerfile.cu126")     # the main image and the one for drivers 525 - 579
BASE_CUDA = {"cu132": "13.0", "cu126": "12.6"}                  # each image's CUDA base layer, by PyTorch index


def _dockerfile_logical(path):
    """The instructions of a Dockerfile, comments left out and continuation lines joined."""
    lines = open(os.path.join(_root(), path), encoding="utf-8").read().splitlines()
    logical, cur = [], ""
    for ln in lines:
        if ln.lstrip().startswith("#") and not cur:
            continue
        cur += ln.rstrip("\\").strip() + " " if ln.endswith("\\") else ln.strip()
        if not ln.endswith("\\"):
            logical.append(cur)
            cur = ""
    return [x for x in logical if x]


def _dockerfile_runs(path="Dockerfile"):
    """(ARG defaults, RUN commands with their continuation lines joined and ${ARG} replaced) of a Dockerfile."""
    logical = _dockerfile_logical(path)
    args = dict(re.match(r"ARG (\w+)=?(.*)", x).groups() for x in logical if x.startswith("ARG "))
    runs = [re.sub(r"\$\{(\w+)\}", lambda m: args.get(m.group(1), m.group(0)), x[4:])
            for x in logical if x.startswith("RUN ")]
    return args, runs


@pytest.mark.parametrize("path", DOCKERFILES)
def test_container_torch_is_the_installers(path):
    """Each image installs the PyTorch the installer installs from its index (install_build.TORCH), from that index,
    under its own constraints file (container/constraints-<index>.txt), which pins the same wheel; the Celeris wheel
    goes in under the same constraints, and no other step names a package index. The base image is NVIDIA's CUDA image
    of BASE_CUDA's version for the index (cu132 on the 13.0 base: its NVIDIA_REQUIRE_CUDA admits every driver from 580,
    a 13.2 base would refuse drivers below 595), pinned by digest."""
    args, runs = _dockerfile_runs(path)
    index = re.fullmatch(r"https://download\.pytorch\.org/whl/(\S+)", args["TORCH_INDEX"]).group(1)
    version = ib.TORCH[index]
    constraints = args["CONSTRAINTS"]
    assert constraints == f"constraints-{index}.txt"
    pins = open(os.path.join(_root(), "container", constraints), encoding="utf-8").read().split()
    assert f"torch=={version}+{index}" in pins
    assert not [p for p in pins if p.startswith("torch==") and p != f"torch=={version}+{index}"]
    cuda = BASE_CUDA[index]                                                 # "12.6"
    assert re.fullmatch(rf"nvidia/cuda:{re.escape(cuda)}\.\d+-base-ubuntu24\.04@sha256:[0-9a-f]{{64}}",
                        args["CUDA_BASE"]), args["CUDA_BASE"]
    assert args["TORCH"] == f"torch=={version}+{index}"
    pip = [r for r in runs if "pip install" in r]
    torch = [r for r in pip if "--index-url" in r]
    assert len(torch) == 1, pip
    assert f'pip install $c "torch=={version}+{index}" --index-url "https://download.pytorch.org/whl/{index}"' in torch[0]
    for r in pip:                                       # each pip step under the constraints file
        assert r.count(f'c=""; if [ -n "{constraints}" ]; then c="-c /tmp/container/{constraints}"; fi && ') == 1, r
        head, _, tail = r.partition("pip install ")
        # c is set once, at the start, to the literal file: nothing between that and the pip step changes it
        assert head == f'c=""; if [ -n "{constraints}" ]; then c="-c /tmp/container/{constraints}"; fi && ', r
        assert tail.startswith("$c "), r
        assert "--extra-index-url" not in r and "--find-links" not in r and "PIP_" not in r, r
    assert sum("--index-url" in r for r in runs) == 1


def test_container_images_differ_only_in_the_pytorch_build():
    """The -cu126 image is the main one but for the ARG defaults (base image, index, PyTorch, constraints) and the
    container toolkit's driver requirement: any other change to one Dockerfile is made to both. Its driver requirement
    is the CUDA 12 build's (525: install_build.DRIVER_MIN), which NVIDIA's CUDA 12.6 image would otherwise refuse for
    drivers 525 - 559 outside its listed data-centre branches."""
    main, cu126 = (_dockerfile_logical(p) for p in DOCKERFILES)
    assert "ENV NVIDIA_REQUIRE_CUDA=cuda>=12.0" in cu126 and ib.DRIVER_MIN["cu126"] == 525
    strip = lambda ls: [re.sub(r"^ARG (\w+)=.*", r"ARG \1", x) for x in ls if not x.startswith("ENV NVIDIA_REQUIRE_CUDA=")]
    assert strip(main) == strip(cu126)
    assert _dockerfile_runs(DOCKERFILES[1])[0]["TORCH_INDEX"].endswith("/cu126")


def test_container_constraints_are_one_environment():
    """The two constraints files pin the same versions of every package but PyTorch and its CUDA libraries."""
    def pins(name):
        txt = open(os.path.join(_root(), "container", name), encoding="utf-8").read()
        return dict(ln.split("==", 1) for ln in txt.splitlines() if ln and not ln.startswith("#"))
    cuda = re.compile(r"^(torch|triton|nvidia-.*|cuda-.*)$", re.I)
    a, b = pins("constraints-cu132.txt"), pins("constraints-cu126.txt")
    a, b = ({k: v for k, v in d.items() if not cuda.match(k)} for d in (a, b))
    assert a == b


def test_ci_cpu_torch_is_the_installers():
    """Every workflow step that installs PyTorch installs the installer's cpu version from the cpu index."""
    want = f"torch=={ib.TORCH['cpu']} --index-url https://download.pytorch.org/whl/cpu"
    seen = 0
    for path in glob.glob(os.path.join(_root(), ".github", "workflows", "*.yml")):
        for ln in open(path, encoding="utf-8"):
            if re.search(r"pip install( -q)? torch\b", ln):
                seen += 1
                assert want in ln, (os.path.basename(path), ln.strip())
    assert seen >= 4


# ---- driver floors by OS (full versions), for the automatic choice; an explicit --torch-index below its floor warns ----

def test_cu118_floor_is_the_full_version():
    """CUDA 11.8 needs 450.80.02 (Linux) / 452.39 (Windows): 450.57 and 452.06 are below although their majors match."""
    for drv in ("440.100", "450.57"):
        b = ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", drv)]))
        assert not b.ok and b.code == "driver_old" and "450.80.02 or newer" in b.fix, drv
    assert ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", "450.80.02")])).index == "cu118"
    assert ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", "450.102.04")])).index == "cu118"
    b = ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", "452.06")], "windows"))
    assert not b.ok and "452.39 or newer" in b.fix
    assert ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", "452.39")], "windows")).index == "cu118"


def test_cuda12_floor_is_the_full_version():
    gtx = lambda d, os="linux": ib.choose_build(sysm([nv("NVIDIA GeForce GTX 1080", "6.1", d)], os)).index
    assert gtx("525.53") == "cu118" and gtx("525.60.13") == "cu126"
    assert gtx("527.37", "windows") == "cu118" and gtx("527.41", "windows") == "cu126"
    assert ib.driver_runs("570.26", "cu128") and ib.driver_runs("570.65", "cu128", "windows")
    assert ib.driver_runs("570.64", "cu128", "windows") is False and ib.driver_runs("", "cu128") is None
    assert ib.driver_floor("rocm7.1") == "" and ib.driver_runs("550.54.15", "rocm7.1")


def test_wsl_checks_the_windows_driver_floor():
    system = sysm([nv("NVIDIA GeForce GTX 1080", "6.1", "527.37")])
    system.wsl = True
    assert ib.choose_build(system).index == "cu118"
    assert "527.41" in ib.choose_build(system, "cu126").warning


def test_gb10_override_warns_to_upgrade_the_driver():
    system = sysm([nv("NVIDIA GB10", "12.1", "575.57.08")], machine="aarch64")
    build = ib.choose_build(system, "cu132")
    assert "Update the driver" in build.warning and "580" in build.warning
    assert "--torch-index cu128" not in build.warning


def test_doctor_shares_the_floors(monkeypatch):
    from celeris import doctor
    monkeypatch.setattr(doctor, "_os_name", lambda: "linux")
    assert doctor.index_for("450.57") == "" and doctor.index_for("450.80.02") == "cu118"
    assert doctor.index_for("525.53") == "cu118" and doctor.index_for("525.60.13") == "cu126"
    p, _ = doctor.driver_problem("525.53", "12.6")
    assert "525.60.13 or newer" in p
    assert doctor.driver_problem("525.60.13", "12.6") == ("", "")


def test_explicit_index_below_the_driver_floor_warns_and_goes_on():
    """An explicit build the driver is too old for is installed with a warning (CUDA forward compatibility may run it;
    the GPU test decides); the automatic choice keeps the floors."""
    gpu = nv("NVIDIA A100-SXM4-80GB", "8.0", "535.183.06", 80.0)
    b = ib.choose_build(sysm([gpu]), "cu132")
    assert b.ok and b.index == "cu132" and b.uses == [gpu]
    assert "580 or newer" in b.warning and "535.183.06" in b.warning and "forward-compatibility" in b.warning
    assert "--torch-index cu126" in b.warning
    assert ib.choose_build(sysm([gpu])).index == "cu126" and ib.choose_build(sysm([gpu])).warning == ""
    assert ib.choose_build(sysm([gpu]), "cu126").warning == ""
    assert ib.choose_build(sysm([]), "cu132").warning == ""                       # no GPU here
    assert ib.choose_build(sysm([nv("NVIDIA A100", "8.0", "")]), "cu132").warning == ""   # driver not known


def test_mixed_generations_are_reported_not_masked():
    """A GTX 1080 beside an RTX 5090: the CUDA 13.2 build, the 1080 listed as not used, no environment set."""
    g1, g2 = nv("NVIDIA GeForce GTX 1080", "6.1", "581.15", 8.0), nv("NVIDIA GeForce RTX 5090", "12.0", "581.15", 32.0)
    b = ib.choose_build(sysm([g1, g2]))
    assert b.index == "cu132" and b.uses == [g2] and b.env == {}
    assert b.unused[0][0] is g1 and "too old" in b.unused[0][1]
