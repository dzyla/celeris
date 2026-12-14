# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""System survey of the installer (celeris/install_survey.py): recorded outputs in tests/data/install."""
import json
import os
import ssl
import urllib.error

import pytest

from celeris import install_survey as S
from celeris.install_build import choose_build

D = os.path.join(os.path.dirname(__file__), "data", "install")


def _read(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return f.read()


def test_nvidia_smi_parsed():
    g = S.parse_nvidia_smi(_read("nvidia_smi_5080_win.csv"))
    assert len(g) == 1
    assert g[0].vendor == "nvidia" and g[0].name == "NVIDIA GeForce RTX 5080"
    assert abs(g[0].memory_gb - 16.0) < 0.5
    assert g[0].driver == "581.15" and g[0].arch == "12.0"


def test_four_a6000():
    g = S.parse_nvidia_smi(_read("nvidia_smi_a6000x4_550.csv"))
    assert len(g) == 4
    assert all(x.driver == "550.127.05" or x.driver == "550.127" for x in g)
    assert {x.arch for x in g} == {"8.6"}


def test_mixed_nvidia_and_garbage():
    g = S.parse_nvidia_smi(_read("nvidia_smi_1080_5090.csv") + "\nnot a gpu line\n")
    assert [x.arch for x in g] == ["6.1", "12.0"]
    assert S.parse_nvidia_smi("") == []


def test_windows_video_intel_arc():
    g = S.parse_windows_video(_read("win_video_arc.json"))   # one controller: a JSON object
    assert len(g) == 1 and g[0].vendor == "intel" and "Arc" in g[0].name
    assert g[0].arch == "0x56a0" and g[0].arch in S.INTEL_XPU_IDS


def test_windows_video_amd():
    g = S.parse_windows_video(_read("win_video_amd.json"))
    assert len(g) == 1 and g[0].vendor == "amd" and "Radeon" in g[0].name


def test_windows_nvidia_plus_intel_lists_both():
    g = S.parse_windows_video(_read("win_video_nvidia_intel.json"))   # several: a JSON list
    assert [x.vendor for x in g] == ["intel", "nvidia"]
    assert g[0].arch == "0x4680" and g[0].arch not in S.INTEL_XPU_IDS
    assert S.parse_windows_video("") == [] and S.parse_windows_video("garbage") == []


def test_amdgpu_sysfs_mi100():
    g = S.parse_amdgpu_sysfs(os.path.join(D, "amdgpu_sysfs_mi100"))
    assert len(g) == 1 and g[0].vendor == "amd" and g[0].arch == "gfx908"
    assert abs(g[0].memory_gb - 32.0) < 0.5


def test_amdgpu_sysfs_absent(tmp_path):
    assert S.parse_amdgpu_sysfs(str(tmp_path)) == []


def test_intel_arc_from_drm():
    g = S.parse_drm_intel(os.path.join(D, "drm_intel_arc"))
    assert [x.arch for x in g] == ["0x56a0", "0x4680"]
    assert "Arc" in g[0].name and "UHD" in g[1].name


def test_intel_uhd_is_marked():
    g = S.parse_drm_intel(os.path.join(D, "drm_intel_uhd"))
    assert len(g) == 1 and "UHD" in g[0].name and g[0].arch not in S.INTEL_XPU_IDS


def test_free_disk_of_missing_folder_uses_parent(tmp_path):
    a = S.free_disk_gb(str(tmp_path))
    assert a > 0
    assert S.free_disk_gb(str(tmp_path / "no" / "such" / "folder")) == a


def test_survey_wsl_flags_memory_limit():
    calls = []

    def run(cmd, timeout):
        calls.append(cmd[0])
        if cmd[0].endswith("nvidia-smi") and S.NVIDIA_QUERY[0] in cmd:
            return 0, _read("nvidia_smi_5080_win.csv")
        return 127, ""

    s = S.survey(run=run, root=os.path.join(D, "wslconfig_none"))
    if s.os == "linux":
        assert s.wsl is True
        assert abs(s.wsl_memory_gb - 15.6) < 0.5
        assert s.cluster is None
        assert [g.name for g in s.gpus] == ["NVIDIA GeForce RTX 5080"]
        assert "AMD Ryzen" in s.cpu


def test_reachable_classifies(monkeypatch):
    def fake(req, timeout=None):
        u = req.full_url if hasattr(req, "full_url") else req
        if "pypi.org" in u:
            raise urllib.error.URLError(ssl.SSLCertVerificationError("bad"))
        if "github.com" in u:
            raise urllib.error.HTTPError(u, 407, "proxy", {}, None)
        if "astral.sh" in u:
            raise urllib.error.URLError(OSError("unreachable"))
        return object()

    monkeypatch.setattr(S.urllib.request, "urlopen", fake)
    monkeypatch.setattr(S, "_truststore_context", lambda: None)
    r = S.reachable(["https://astral.sh", "https://pypi.org", "https://github.com", "https://download.pytorch.org"],
                    windows=False)           # (no second try with curl.exe, which would ask the real hosts)
    assert r == {"https://astral.sh": "offline", "https://pypi.org": "certificate",
                 "https://github.com": "blocked", "https://download.pytorch.org": "ok"}


def test_reachable_403_on_origin_path_is_ok(monkeypatch):
    def fake(req, timeout=None):
        assert req.get_header("User-agent") == "celeris-installer"
        raise urllib.error.HTTPError(req.full_url, 403, "no", {}, None)

    monkeypatch.setattr(S.urllib.request, "urlopen", fake)
    assert S.reachable(["https://astral.sh/uv/install.sh"]) == {"https://astral.sh/uv/install.sh": "ok"}


def test_nvidia_na_rows_kept():
    g = S.parse_nvidia_smi("NVIDIA GeForce GTX 1060, [N/A], 470.1, [N/A]\n")
    assert len(g) == 1 and g[0].memory_gb == 0.0 and g[0].arch == "" and g[0].driver == "470.1"


def test_old_driver_retries_without_compute_cap():
    seen = []

    def run(cmd, timeout):
        seen.append(cmd)
        if any("compute_cap" in c for c in cmd):
            return 2, "Field \"compute_cap\" is not a valid field to query."
        return 0, "NVIDIA GeForce GTX 1080, 8192, 470.82\n"

    g = S.query_nvidia(run)
    assert len(seen) == 2 and len(g) == 1 and g[0].arch == "" and g[0].driver == "470.82"
    assert S.query_nvidia(lambda c, t: (127, "")) == []


# ---- Windows and macOS, on recorded outputs (a fake run, the platform patched) ----

def _answers(table):
    """run(cmd, timeout) answering from table: the first key found in the command (joined) gives (code, text)."""
    seen = []

    def run(cmd, timeout):
        seen.append(list(cmd))
        line = " ".join(cmd)
        for key, answer in table.items():
            if key in line:
                return answer
        return 127, ""
    run.seen = seen
    return run


def test_survey_windows_recorded(monkeypatch):
    monkeypatch.setattr(S.platform, "system", lambda: "Windows")
    monkeypatch.setattr(S.platform, "platform", lambda: "Windows-11-10.0.26100-SP0")
    monkeypatch.setattr(S.platform, "machine", lambda: "AMD64")
    run = _answers({"Win32_VideoController": (0, _read("win_video_nvidia_intel.json")),
                    "--query-gpu=name,memory.total,driver_version,compute_cap": (0, "NVIDIA GeForce RTX 4070, 12282, "
                                                                                   "576.80, 8.9\n"),
                    "TotalPhysicalMemory": (0, "68406992896\r\n"),
                    "Win32_Processor": (0, "13th Gen Intel(R) Core(TM) i7-13700K\r\n")})
    s = S.survey(run=run)
    assert (s.os, s.os_label, s.machine, s.wsl, s.cluster) == ("windows", "Windows 11, build 26100", "AMD64", False,
                                                                None)
    assert s.cpu == "13th Gen Intel(R) Core(TM) i7-13700K" and abs(s.memory_gb - 63.7) < 0.1
    # nvidia-smi's NVIDIA row (memory, driver, compute capability) replaces the controller list's; Intel kept
    assert [(g.vendor, g.name, g.driver, g.arch) for g in s.gpus] == [
        ("intel", "Intel(R) UHD Graphics 770", "31.0.101.5186", "0x4680"),
        ("nvidia", "NVIDIA GeForce RTX 4070", "576.80", "8.9")]
    assert abs(s.gpus[1].memory_gb - 12.0) < 0.1
    assert all(c[0] in ("powershell", "nvidia-smi") for c in run.seen)


def test_survey_windows_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(S.platform, "system", lambda: "Windows")
    run = _answers({"Win32_VideoController": (0, _read("win_video_arc.json"))})
    s = S.survey(run=run)
    assert [(g.vendor, g.arch) for g in s.gpus] == [("intel", "0x56a0")]
    assert s.memory_gb == 0.0 and s.cpu == ""


@pytest.mark.parametrize("name, index, warning", [
    ("NVIDIA GeForce GTX 1080", "cu126", ""),
    ("NVIDIA GeForce RTX 5090", "cu132", ""),
    ("NVIDIA Unidentified GPU", "cu126", "could not determine the compute capability"),
])
def test_windows_controller_selects_cuda_build_without_compute_capability(monkeypatch, name, index, warning):
    monkeypatch.setattr(S.platform, "system", lambda: "Windows")
    monkeypatch.setattr(S.platform, "machine", lambda: "AMD64")
    controller = json.dumps({"Name": name, "DriverVersion": "32.0.15.8115", "PNPDeviceID": r"PCI\VEN_10DE"})
    system = S.survey(run=_answers({"Win32_VideoController": (0, controller)}))
    assert system.gpus[0].driver == "581.15" and not system.gpus[0].arch
    build = choose_build(system)
    assert (build.ok, build.index) == (True, index)
    if warning:
        assert warning in build.warning and name in build.warning and "CUDA 12.6" in build.warning
    else:
        assert not build.warning


def _mac(monkeypatch, brand, arm64, machine):
    monkeypatch.setattr(S.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(S.platform, "machine", lambda: machine)
    return S.survey(run=_answers({"machdep.cpu.brand_string": (0, brand + "\n"),
                                  "hw.memsize": (0, "34359738368\n"),
                                  "sw_vers": (0, "14.5\n"),
                                  "hw.optional.arm64": arm64}))


def test_survey_macos_apple_silicon(monkeypatch):
    s = _mac(monkeypatch, "Apple M2 Pro", (0, "1\n"), "arm64")
    assert (s.os, s.os_label, s.machine, s.cpu, s.memory_gb) == ("macos", "macOS 14.5", "arm64", "Apple M2 Pro", 32.0)
    assert [(g.vendor, g.name) for g in s.gpus] == [("apple", "Apple M2 Pro")]


def test_survey_macos_rosetta_is_apple_silicon(monkeypatch):
    """An x86_64 Python (Rosetta) on an M-series Mac: platform.machine() says x86_64, sysctl hw.optional.arm64 1."""
    from celeris.install_build import choose_build
    s = _mac(monkeypatch, "VirtualApple @ 2.50GHz processor", (0, "1\n"), "x86_64")
    assert s.machine == "arm64" and [g.vendor for g in s.gpus] == ["apple"]
    b = choose_build(s)
    assert b.ok and b.kind == "mps" and b.code == ""


def test_survey_macos_intel(monkeypatch):
    from celeris.install_build import choose_build
    for arm64 in ((1, ""), (0, "0\n")):             # older macOS has no hw.optional.arm64 (sysctl fails)
        s = _mac(monkeypatch, "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz", arm64, "x86_64")
        assert s.machine == "x86_64" and s.gpus == []
        assert choose_build(s).code == "intel_mac"


def test_intel_arc_a580_is_supported():
    assert S.INTEL_XPU_IDS["0x56a2"] == "Intel Arc A580"


def _video(name, dev, driver="32.0.101.9028"):
    import json
    return json.dumps({"Name": name, "AdapterRAM": 4 * 2**30, "DriverVersion": driver,
                       "PNPDeviceID": f"PCI\\VEN_8086&DEV_{dev}&SUBSYS_00000000&REV_04\\3&11583659&0&10"})


def test_panther_lake_0xb090_is_an_xpu_id():
    """A Core Ultra 7 365 (Panther Lake, "Intel(R) Graphics", 0xb090) runs PyTorch's XPU build (field report)."""
    g = S.parse_windows_video(_video("Intel(R) Graphics", "B090"))
    assert g[0].arch == "0xb090" and g[0].arch in S.INTEL_XPU_IDS
    for dev in ("0xb080", "0xb0a0", "0xb0b0", "0x64b0", "0x7dd1", "0xe211", "0x0bd5"):    # kernel pciids.h platforms
        assert dev in S.INTEL_XPU_IDS


def test_unvalidated_intel_is_by_name():
    arc = S.GPU("intel", "Intel(R) Arc(TM) Graphics", 8.0, "32.0.101.9028", "0xffff")
    generic = S.GPU("intel", "Intel(R) Graphics", 4.0, "32.0.101.9028", "0xfffe")
    uhd = S.GPU("intel", "Intel(R) UHD Graphics 770", 0.0, "", "0x4688")
    iris = S.GPU("intel", "Intel(R) Iris(R) Xe Graphics", 0.0, "", "0x9a49")
    known = S.GPU("intel", "Intel(R) Graphics", 4.0, "", "0xb090")
    assert [S.unvalidated_intel(g) for g in (arc, generic, uhd, iris, known)] == [True, True, False, False, False]


def test_network_urls_use_the_builds_index():
    assert "https://download.pytorch.org/whl/xpu/" in S.network_urls("xpu")
    assert not any("whl/cpu" in u for u in S.network_urls("xpu"))
    assert len(S.network_urls("cu128")) == len(S.URLS)
    assert not any("pytorch.org" in u for u in S.network_urls(None))      # Apple: PyTorch from PyPI


def _raiser(exc_by_host):
    def fake(req, timeout=None, **kw):
        for host, exc in exc_by_host.items():
            if host in req.full_url:
                raise exc
        return object()
    return fake


def test_reachable_404_and_403_are_reachable(monkeypatch):
    monkeypatch.setattr(S.urllib.request, "urlopen", _raiser({
        "pythonhosted": urllib.error.HTTPError("u", 404, "nf", {}, None),
        "github": urllib.error.HTTPError("u", 403, "no", {}, None)}))
    d = {}
    assert set(S.reachable(["https://files.pythonhosted.org/", "https://github.com/"], details=d).values()) == {"ok"}
    assert d == {}


def test_reachable_tls_reset_is_not_offline_and_keeps_the_exception_text(monkeypatch):
    reset = urllib.error.URLError(ConnectionResetError(10054, "An existing connection was forcibly closed by the "
                                                              "remote host"))
    monkeypatch.setattr(S.urllib.request, "urlopen", _raiser({"pytorch": reset}))
    monkeypatch.setattr(S, "_truststore_context", lambda: None)
    d = {}
    r = S.reachable(["https://download.pytorch.org/whl/xpu/"], details=d, windows=False)
    assert r == {"https://download.pytorch.org/whl/xpu/": "tls"}
    assert "ConnectionResetError" in d["https://download.pytorch.org/whl/xpu/"]
    assert "forcibly closed" in d["https://download.pytorch.org/whl/xpu/"]


def test_reachable_classifies_timeout_dns_proxy():
    import socket
    assert S.classify(urllib.error.URLError(socket.timeout("timed out")))[0] == "timeout"
    assert S.classify(urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed")))[0] == "offline"
    assert S.classify(OSError("Tunnel connection failed: 407 Proxy Authentication Required"))[0] == "blocked"
    assert S.classify(urllib.error.HTTPError("u", 407, "p", {}, None))[0] == "blocked"
    assert S.classify(ssl.SSLError("handshake failure"))[0] == "tls"
    assert S.classify(urllib.error.URLError(ssl.SSLCertVerificationError("bad")))[0] == "certificate"


def test_reachable_windows_curl_fallback(monkeypatch):
    """Python's TLS reset, curl.exe (Windows' own TLS) answers 200 or 404: reachable, certificates still verified."""
    reset = urllib.error.URLError(ConnectionResetError(10054, "forcibly closed"))
    monkeypatch.setattr(S.urllib.request, "urlopen", _raiser({"pytorch": reset}))
    monkeypatch.setattr(S, "_truststore_context", lambda: None)
    monkeypatch.setattr(S.shutil, "which", lambda n: "C:/Windows/System32/curl.exe")
    seen = []

    def run(cmd, timeout):
        seen.append(cmd)
        return 0, "404"

    d = {}
    u = "https://download.pytorch.org/whl/xpu/"
    assert S.reachable([u], details=d, run=run, windows=True) == {u: "ok"}
    assert seen[0][0] == "C:/Windows/System32/curl.exe" and u in seen[0] and "-k" not in seen[0] and "--insecure" not in seen[0]
    assert "ConnectionResetError" in d[u]
    via = set()
    S.reachable([u], run=run, windows=True, via_system=via)
    assert via == {u}
    assert S.reachable([u], run=lambda c, t: (35, ""), windows=True) == {u: "tls"}          # curl fails too
    assert S.reachable([u], run=lambda c, t: (0, "407"), windows=True) == {u: "blocked"}
    assert S.reachable([u], run=run, windows=False) == {u: "tls"}                            # not on Linux / macOS


def test_reachable_truststore_retry(monkeypatch):
    calls = []

    def fake(req, timeout=None, context=None):
        calls.append(context)
        if context is None:
            raise urllib.error.URLError(ConnectionResetError(10054, "reset"))
        return object()

    monkeypatch.setattr(S.urllib.request, "urlopen", fake)
    monkeypatch.setattr(S, "_truststore_context", lambda: "ctx")
    d = {}
    assert S.reachable(["https://x.org/"], details=d, windows=False) == {"https://x.org/": "ok"}
    via = set()
    S.reachable(["https://x.org/"], windows=False, via_system=via)
    assert calls[:2] == [None, "ctx"] and via == {"https://x.org/"}
    assert "ConnectionResetError" in d["https://x.org/"]


def test_aborted_connection_is_tls_and_http_exceptions_do_not_escape(monkeypatch):
    import http.client
    assert S.classify(urllib.error.URLError(ConnectionAbortedError(10053, "aborted")))[0] == "tls"
    monkeypatch.setattr(S.urllib.request, "urlopen", _raiser({"x.org": http.client.BadStatusLine("")}))
    assert S.reachable(["https://x.org/"]) == {"https://x.org/": "offline"}


def test_no_panther_lake_id_without_a_source():
    assert "0xb0a1" not in S.INTEL_XPU_IDS


def _linux_root(tmp, cpuinfo, model="", compatible="", tegra="", mem_kb=8_000_000):
    """A copy of / with the files the Linux survey reads (an ARM board's device tree: NUL-terminated strings)."""
    for rel, text in (("proc/cpuinfo", cpuinfo), ("proc/meminfo", f"MemTotal: {mem_kb} kB\n"),
                      ("etc/os-release", 'PRETTY_NAME="Debian GNU/Linux 12 (bookworm)"\n'),
                      ("proc/device-tree/model", model + "\0" if model else ""),
                      ("proc/device-tree/compatible", compatible), ("etc/nv_tegra_release", tegra)):
        if text:
            p = tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
    return str(tmp)


def _no_programs(cmd, timeout):
    return 127, ""


def test_survey_raspberry_pi_5(tmp_path, monkeypatch):
    """No "model name" in an ARM board's /proc/cpuinfo: the board's Model line names it; no GPU; the CPU build."""
    from celeris.install_build import choose_build
    monkeypatch.setattr(S.platform, "system", lambda: "Linux")
    monkeypatch.setattr(S.platform, "machine", lambda: "aarch64")
    root = _linux_root(tmp_path, "processor\t: 0\nBogoMIPS\t: 108.00\nCPU part\t: 0xd0b\n\n"
                                 "Model\t\t: Raspberry Pi 5 Model B Rev 1.0\n",
                       model="Raspberry Pi 5 Model B Rev 1.0", compatible="raspberrypi,5-model-b\0brcm,bcm2712\0")
    s = S.survey(run=_no_programs, root=root)
    assert (s.os, s.machine, s.cpu, s.jetson, s.gpus) == ("linux", "aarch64", "Raspberry Pi 5 Model B Rev 1.0", "", [])
    b = choose_build(s)
    assert (b.kind, b.index) == ("cpu", "cpu")


def test_survey_jetson_orin_nano(tmp_path, monkeypatch):
    from celeris.install_build import choose_build
    monkeypatch.setattr(S.platform, "system", lambda: "Linux")
    monkeypatch.setattr(S.platform, "machine", lambda: "aarch64")
    root = _linux_root(tmp_path, "processor\t: 0\nmodel name\t: ARMv8 Processor rev 1 (v8l)\n",
                       model="NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super",
                       compatible="nvidia,p3768-0000+p3767-0005-super\0nvidia,p3767-0005\0nvidia,tegra234\0",
                       tegra="# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, EABI: aarch64, "
                             "DATE: Wed Jan  8 01:49:37 UTC 2025\n", mem_kb=7_800_000)
    s = S.survey(run=_no_programs, root=root)
    assert s.jetson == "R36.4.3"
    assert [(g.vendor, g.arch, g.driver) for g in s.gpus] == [("nvidia", "8.7", "")]
    assert "Orin Nano" in s.gpus[0].name and abs(s.gpus[0].memory_gb - 7.4) < 0.1     # the module's unified memory
    b = choose_build(s)
    assert (b.kind, b.index) == ("cuda", "jp6-cu129")


def test_tegra_release_parsed():
    assert S.parse_tegra_release("# R35 (release), REVISION: 6.1, GCID: 1, BOARD: t186ref\n") == "R35.6.1"
    assert S.parse_tegra_release("# R38 (release), REVISION: 2.0, GCID: 1\n") == "R38.2.0"
    assert S.parse_tegra_release("") == "" and S.parse_tegra_release("garbage") == ""


def test_network_urls_of_the_jetson_index():
    urls = S.network_urls("jp6-cu129")
    assert "https://pypi.jetson-ai-lab.io/jp6/cu129/" in urls and not any("download.pytorch.org" in u for u in urls)


def test_amdgpu_sysfs_igpu_780m(tmp_path):
    """A Radeon 780M (Phoenix APU): gfx_target_version 110003 -> gfx1103; its VRAM is the BIOS carve-out."""
    node = tmp_path / "class" / "kfd" / "kfd" / "topology" / "nodes" / "1"
    node.mkdir(parents=True)
    (node / "properties").write_text("simd_count 24\ngfx_target_version 110003\ndrm_render_minor 128\n", encoding="utf-8")
    (node / "name").write_text("phoenix\n", encoding="utf-8")
    dev = tmp_path / "class" / "drm" / "renderD128" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_vram_total").write_text(str(2 * 2**30), encoding="utf-8")
    g = S.parse_amdgpu_sysfs(str(tmp_path))
    assert [(x.vendor, x.arch, x.memory_gb) for x in g] == [("amd", "gfx1103", 2.0)]


def test_userland_bits(monkeypatch):
    """32-bit Raspberry Pi OS on a 64-bit kernel: uname aarch64, getconf LONG_BIT 32 (or a 32-bit Python)."""
    monkeypatch.setattr(S, "_python_bits", lambda: 64)
    assert S.userland_bits(lambda cmd, t: (0, "32\n") if cmd[0] == "getconf" else (127, "")) == 32
    assert S.userland_bits(lambda cmd, t: (0, "64\n")) == 64
    assert S.userland_bits(lambda cmd, t: (127, "")) == 64
    monkeypatch.setattr(S, "_python_bits", lambda: 32)
    assert S.userland_bits(lambda cmd, t: (0, "64\n")) == 32


def test_survey_pi_with_32_bit_os_is_refused(tmp_path, monkeypatch):
    from celeris.install_build import choose_build
    monkeypatch.setattr(S.platform, "system", lambda: "Linux")
    monkeypatch.setattr(S.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(S, "_python_bits", lambda: 64)
    root = _linux_root(tmp_path, "Model\t\t: Raspberry Pi 5 Model B Rev 1.0\n")
    s = S.survey(run=lambda cmd, t: (0, "32\n") if cmd[0] == "getconf" else (127, ""), root=root)
    assert s.userland_bits == 32 and choose_build(s).code == "arm32"


# ---- Windows without nvidia-smi on the PATH: the controller list's driver version, and nvidia-smi's own folders ----

def test_nvidia_windows_driver_version_normalised():
    """Win32_VideoController's DriverVersion "32.0.15.7602" is driver 576.02 (its last five digits)."""
    assert S.nvidia_windows_driver("32.0.15.7602") == "576.02"
    assert S.nvidia_windows_driver("32.0.15.8115") == "581.15"
    assert S.nvidia_windows_driver("31.0.15.5222") == "552.22"
    assert S.nvidia_windows_driver("27.21.14.5671") == "456.71"
    assert S.nvidia_windows_driver("30.0.14.7212") == "472.12"
    assert S.nvidia_windows_driver("576.80") == "576.80" and S.nvidia_windows_driver("") == ""
    assert S.nvidia_windows_driver("garbage") == "garbage"


def test_windows_controller_list_gives_a_usable_nvidia_driver():
    from celeris.install_build import choose_build
    g = S.parse_windows_video(_read("win_video_nvidia_intel.json"))
    nv = [x for x in g if x.vendor == "nvidia"]
    assert nv[0].driver == "576.02"
    assert [x.driver for x in g if x.vendor == "intel"] == ["31.0.101.5186"]       # Intel's own numbering kept
    s = S.System("windows", "Windows 11", "AMD64", False, None, "", 8, 64.0, None, nv)
    b = choose_build(s)
    assert b.ok and b.kind == "cuda" and b.index == "cu128", b.reason


def test_survey_windows_finds_nvidia_smi_outside_the_path(monkeypatch):
    monkeypatch.setattr(S.platform, "system", lambda: "Windows")
    monkeypatch.setenv("SystemRoot", "C:\\Windows")
    smi = "NVIDIA GeForce RTX 4070, 12282, 576.02, 8.9\n"
    seen = []

    def run(cmd, timeout):
        seen.append(cmd[0])
        line = " ".join(cmd)
        if "Win32_VideoController" in line:
            return 0, _read("win_video_nvidia_intel.json")
        if cmd[0] == "nvidia-smi":
            return 127, ""                              # not on the PATH
        if cmd[0].lower() == "c:\\windows\\system32\\nvidia-smi.exe" and "--query-gpu" in line:
            return 0, smi
        return 127, ""
    s = S.survey(run=run)
    assert [(g.vendor, g.driver, g.arch) for g in s.gpus] == [("intel", "31.0.101.5186", "0x4680"),
                                                             ("nvidia", "576.02", "8.9")]
    assert "C:\\Windows\\System32\\nvidia-smi.exe" in seen
