# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""System survey for the installer: OS, CPU, memory, disk, GPUs per vendor, network reachability.

Runs before any environment exists: standard library only. Every probe goes through an injected
`run(cmd, timeout) -> (exit code, stdout)` (a missing program is (127, "")), every file read through `root`
(a copy of `/proc` and `/sys` in tests), so tests need no hardware."""
from __future__ import annotations

import http.client
import json
import ntpath
import os
import platform
import re
import shutil
import socket
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field

WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"


def windows_nvidia_smi(env=None) -> list[str]:
    """Where the NVIDIA driver puts nvidia-smi on Windows: the PATH, System32 (current drivers) and the NVSMI folder
    (older drivers)."""
    env = os.environ if env is None else env
    root = env.get("SystemRoot") or env.get("windir") or "C:\\Windows"
    programs = env.get("ProgramW6432") or env.get("ProgramFiles") or "C:\\Program Files"
    return ["nvidia-smi", ntpath.join(root, "System32", "nvidia-smi.exe"),
            ntpath.join(programs, "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe")]


NVIDIA_QUERY = ["--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"]
NVIDIA_QUERY_OLD = ["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]   # drivers < ~510
URLS = ["https://download.pytorch.org/whl/cpu/", "https://astral.sh/uv/install.sh", "https://pypi.org/simple/",
        "https://files.pythonhosted.org/", "https://github.com/"]


# Wheel indexes that are not PyTorch's own (download.pytorch.org/whl/<index>): build name -> index URL.
# jp6-cu129: NVIDIA's Jetson AI Lab index for JetPack 6 (L4T R36); its only Python 3.12 torch is 2.8.0 (built for CUDA
# 12.9; it links the Jetson's own CUDA libraries: libcudart.so.12, libcublas.so.12, libcufft.so.11, libcudnn.so.9).
OTHER_INDEXES = {"jp6-cu129": "https://pypi.jetson-ai-lab.io/jp6/cu129"}


def index_url(index: str) -> str:
    return OTHER_INDEXES.get(index) or f"https://download.pytorch.org/whl/{index}"


def network_urls(index: str | None) -> list[str]:
    """URLS with the PyTorch entry of the chosen build's own index (xpu, cu128, rocm7.1, cpu): the CPU index can be
    reachable where the XPU one is not, and the other way round. index None (Apple: PyTorch from PyPI): no entry."""
    if not index:
        return [u for u in URLS if "download.pytorch.org" not in u]
    return [index_url(index) + "/" if "download.pytorch.org" in u else u for u in URLS]

# Intel graphics the XPU build of PyTorch supports. PyTorch's "Getting started on Intel GPU" page (docs.pytorch.org, 2.15)
# lists: Data Center GPU Max (Ponte Vecchio), Arc A-Series (Alchemist), Arc B-Series (Battlemage), Core Ultra with Arc
# Graphics: Meteor Lake-H, Arrow Lake-H (Series 2), Lunar Lake (Series 2), Panther Lake (Series 3). PCI device id ->
# marketing name. The ids per platform are those of the Linux kernel's include/drm/intel/pciids.h (the xe / i915
# drivers' own lists). Validated on hardware: 0xb090 (Core Ultra 7 365, Panther Lake: torch.xpu.is_available() and a
# matmul on "xpu", reported by a user); the rest are the supported platforms' ids, not tested here. Plain UHD / Iris Xe
# ids are not in it. A new generation's ids are missing until added: `unvalidated_intel` below catches those by name.
INTEL_XPU_IDS = {
    # Alchemist, Arc A-series: mobile (G10 / G11 / G12), desktop, workstation (Arc Pro)
    "0x5690": "Intel Arc A770M", "0x5691": "Intel Arc A730M", "0x5692": "Intel Arc A550M",
    "0x5693": "Intel Arc A370M", "0x5694": "Intel Arc A350M", "0x5695": "Intel Iris Xe MAX A200M",
    "0x5696": "Intel Arc A570M", "0x5697": "Intel Arc A530M",
    "0x56a0": "Intel Arc A770", "0x56a1": "Intel Arc A750", "0x56a2": "Intel Arc A580",
    "0x56a3": "Intel Arc (Alchemist)", "0x56a4": "Intel Arc (Alchemist)",
    "0x56a5": "Intel Arc A380", "0x56a6": "Intel Arc A310",
    "0x56b0": "Intel Arc Pro A30M", "0x56b1": "Intel Arc Pro A40 / A50", "0x56b2": "Intel Arc Pro A60M",
    "0x56b3": "Intel Arc Pro A60",
    "0x56ba": "Intel Arc (Alchemist, embedded)", "0x56bb": "Intel Arc (Alchemist, embedded)", "0x56bc": "Intel Arc (Alchemist, embedded)",
    "0x56bd": "Intel Arc (Alchemist, embedded)", "0x56be": "Intel Arc (Alchemist, embedded)", "0x56bf": "Intel Arc (Alchemist, embedded)",
    "0x56c0": "Intel Data Center GPU Flex 170", "0x56c1": "Intel Data Center GPU Flex 140",
    # Battlemage, Arc B-series (BMG G21 / G31)
    "0xe202": "Intel Arc (Battlemage)", "0xe209": "Intel Arc (Battlemage)", "0xe20b": "Intel Arc B580",
    "0xe20c": "Intel Arc B570", "0xe20d": "Intel Arc (Battlemage)", "0xe210": "Intel Arc (Battlemage)",
    "0xe211": "Intel Arc Pro (Battlemage)", "0xe212": "Intel Arc Pro (Battlemage)", "0xe216": "Intel Arc (Battlemage)",
    "0xe220": "Intel Arc (Battlemage)", "0xe221": "Intel Arc (Battlemage)", "0xe222": "Intel Arc (Battlemage)",
    "0xe223": "Intel Arc (Battlemage)",
    # Data Center GPU Max (Ponte Vecchio)
    "0x0b69": "Intel Data Center GPU Max", "0x0b6e": "Intel Data Center GPU Max",
    "0x0bd4": "Intel Data Center GPU Max", "0x0bd5": "Intel Data Center GPU Max",
    "0x0bd6": "Intel Data Center GPU Max", "0x0bd7": "Intel Data Center GPU Max",
    "0x0bd8": "Intel Data Center GPU Max", "0x0bd9": "Intel Data Center GPU Max",
    "0x0bda": "Intel Data Center GPU Max", "0x0bdb": "Intel Data Center GPU Max",
    "0x0be0": "Intel Data Center GPU Max", "0x0be1": "Intel Data Center GPU Max",
    "0x0be5": "Intel Data Center GPU Max",
    # Core Ultra: Meteor Lake, Arrow Lake, Lunar Lake (Series 2), Panther Lake (Series 3)
    "0x7d55": "Intel Arc Graphics (Core Ultra, Meteor Lake)", "0x7dd5": "Intel Arc Graphics (Core Ultra, Meteor Lake)",
    "0x7d45": "Intel Graphics (Core Ultra, Meteor Lake)", "0x7d40": "Intel Graphics (Core Ultra, Meteor Lake)",
    "0x7d60": "Intel Graphics (Core Ultra, Meteor Lake)",
    "0x7d51": "Intel Graphics (Core Ultra, Arrow Lake)", "0x7d67": "Intel Graphics (Core Ultra, Arrow Lake)",
    "0x7dd1": "Intel Graphics (Core Ultra, Arrow Lake)",
    "0x64a0": "Intel Arc Graphics (Core Ultra 200V, Lunar Lake)", "0x6420": "Intel Graphics (Core Ultra 200V, Lunar Lake)",
    "0x64b0": "Intel Graphics (Core Ultra 200V, Lunar Lake)",
    "0xb080": "Intel Graphics (Core Ultra Series 3, Panther Lake)", "0xb081": "Intel Graphics (Core Ultra Series 3, Panther Lake)",
    "0xb082": "Intel Graphics (Core Ultra Series 3, Panther Lake)", "0xb083": "Intel Graphics (Core Ultra Series 3, Panther Lake)",
    "0xb084": "Intel Graphics (Core Ultra Series 3, Panther Lake)", "0xb085": "Intel Graphics (Core Ultra Series 3, Panther Lake)",
    "0xb086": "Intel Graphics (Core Ultra Series 3, Panther Lake)", "0xb087": "Intel Graphics (Core Ultra Series 3, Panther Lake)",
    "0xb08f": "Intel Graphics (Core Ultra Series 3, Panther Lake)",
    "0xb090": "Intel Graphics (Core Ultra Series 3, Panther Lake)",
    "0xb0a0": "Intel Graphics (Core Ultra Series 3, Panther Lake)",
    "0xb0b0": "Intel Graphics (Core Ultra Series 3, Panther Lake)",
}
# An Intel GPU whose id is not in the list but whose Windows name is an Arc or the generic "Intel(R) Graphics" that new
# Core Ultra generations get (plain UHD / Iris Xe have their own names) may be a newer generation than the list.
_NEWER_INTEL = re.compile(r"^Intel\(R\)\s+(Arc\b|Graphics$)", re.I)


def unvalidated_intel(g: "GPU") -> bool:
    """An Intel GPU not in INTEL_XPU_IDS that is named like a recent Arc / Core Ultra graphics (not validated)."""
    return g.vendor == "intel" and g.arch not in INTEL_XPU_IDS and bool(_NEWER_INTEL.match(g.name.strip()))


PCI_VENDOR = {"10de": "nvidia", "1002": "amd", "8086": "intel"}


@dataclass
class GPU:
    vendor: str          # "nvidia" | "amd" | "intel" | "apple"
    name: str
    memory_gb: float
    driver: str
    arch: str            # NVIDIA compute capability "8.6", AMD "gfx908", Intel device id "0x56a0", Apple ""


@dataclass
class System:
    os: str              # "windows" | "linux" | "macos"
    os_label: str
    machine: str
    wsl: bool
    cluster: str | None  # "slurm" | "lsf" | "pbs" | "sge": the scheduler whose commands are here
    cpu: str
    cores: int
    memory_gb: float
    wsl_memory_gb: float | None
    gpus: list[GPU] = field(default_factory=list)
    jetson: str = ""     # NVIDIA Jetson: the L4T release of /etc/nv_tegra_release ("R36.4.3"; JetPack 6 = R36)
    userland_bits: int = 64   # 32: 32-bit programs (a 64-bit kernel can report aarch64 under a 32-bit OS)
    c_compiler: str | None = None   # Linux: the C compiler Triton would use (c_compiler; "" none); None: not looked for


def c_compiler(env=None, which=shutil.which) -> str:
    """The C compiler Triton builds its small launcher with, found as Triton finds it: $CC, else gcc, else clang; ""
    when there is none (Celeris's own GPU kernels then fall back to slower PyTorch code: gpu.kernel_fallback)."""
    env = os.environ if env is None else env
    if env.get("CC"):
        return which(env["CC"]) or ""
    return which("gcc") or which("clang") or ""


NO_COMPILER = ("No C compiler (gcc or clang) was found, so Celeris's own GPU kernels cannot be built and 3D "
               "projection, insertion and template matching run on slower PyTorch code. Install one (Ubuntu, Debian: "
               "sudo apt install gcc libc6-dev; Fedora, Rocky, RHEL: sudo dnf install gcc glibc-devel) or ask the "
               "administrator, then run celeris doctor.")


def subprocess_run(cmd: list[str], timeout: float = 10.0) -> tuple[int, str]:
    """Run one probe: (exit code, stdout); a missing program is (127, ""), a hang or crash (1, "")."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return p.returncode, p.stdout or ""
    except FileNotFoundError:
        return 127, ""
    except (subprocess.TimeoutExpired, OSError):
        return 1, ""


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def _float(x, default=0.0) -> float:
    try:
        return float(str(x).strip())
    except (TypeError, ValueError):
        return default


def _int(x) -> int | None:
    try:
        return int(str(x).strip(), 0)
    except (TypeError, ValueError):
        return None


def parse_nvidia_smi(csv_text: str) -> list[GPU]:
    """`nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader,nounits`."""
    out = []
    for ln in (csv_text or "").splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 3 or not parts[0]:
            continue
        mem = round(float(parts[1]) / 1024, 1) if re.fullmatch(r"\d+(\.\d+)?", parts[1]) else 0.0   # "[N/A]" kept
        cc = parts[3] if len(parts) > 3 and re.fullmatch(r"\d+\.\d+", parts[3]) else ""
        out.append(GPU("nvidia", parts[0], mem, parts[2], cc))
    return out


def query_nvidia(run, exe: str = "nvidia-smi") -> list[GPU]:
    """One nvidia-smi call; drivers too old for compute_cap fail it entirely: retry without it (arch "")."""
    for query in (NVIDIA_QUERY, NVIDIA_QUERY_OLD):
        code, text = run([exe] + query, 10)
        if code == 127:
            return []
        gpus = parse_nvidia_smi(text) if code == 0 else []
        if gpus:
            return gpus
    return []


def _intel_name(dev: str) -> str:
    return INTEL_XPU_IDS.get(dev) or f"Intel UHD / integrated graphics ({dev})"


def parse_windows_video(json_text: str) -> list[GPU]:
    """`Get-CimInstance Win32_VideoController | Select Name,AdapterRAM,DriverVersion,PNPDeviceID | ConvertTo-Json`:
    one controller is an object, several a list. AdapterRAM is a 32-bit field (caps at 4 GB): only a hint."""
    try:
        data = json.loads(json_text)
    except (TypeError, ValueError):
        return []
    if isinstance(data, dict):
        data = [data]
    out = []
    for d in data if isinstance(data, list) else []:
        if not isinstance(d, dict):
            continue
        pnp = str(d.get("PNPDeviceID") or "")
        ven = re.search(r"VEN_([0-9A-Fa-f]{4})", pnp)
        vendor = PCI_VENDOR.get(ven.group(1).lower()) if ven else None
        if vendor is None:           # Microsoft basic adapter, virtual displays, ...
            continue
        dev = re.search(r"DEV_([0-9A-Fa-f]{4})", pnp)
        did = "0x" + dev.group(1).lower() if dev else ""
        arch = did if vendor == "intel" else ""
        driver = str(d.get("DriverVersion") or "")
        if vendor == "nvidia":
            driver = nvidia_windows_driver(driver)
        out.append(GPU(vendor, str(d.get("Name") or "").strip(), round(_float(d.get("AdapterRAM")) / 2**30, 1),
                       driver, arch))
    return out


def nvidia_windows_driver(version: str) -> str:
    """The NVIDIA driver number ("576.02") of the Windows driver version Win32_VideoController reports
    ("32.0.15.7602"): its last five digits, the last two of them after the point (NVIDIA's own rule). A version that is
    already in nvidia-smi's form, or that cannot be read, is returned as it is."""
    v = (version or "").strip()
    parts = v.split(".")
    if len(parts) != 4 or not all(p.isdigit() for p in parts):
        return v
    digits = (parts[2] + parts[3].zfill(4))[-5:]
    return f"{digits[:3]}.{digits[3:]}" if len(digits) == 5 else v


def _gfx(version: int | None) -> str | None:
    if not version:
        return None
    return f"gfx{version // 10000}{(version // 100) % 100:x}{version % 100:x}"


def parse_amdgpu_sysfs(root: str) -> list[GPU]:
    """AMD GPUs from the KFD topology (`root` = a /sys copy); see celeris/amdgpu.py for the layout."""
    nodes = os.path.join(root, "class", "kfd", "kfd", "topology", "nodes")
    try:
        names = sorted(os.listdir(nodes), key=lambda n: (not n.isdigit(), int(n) if n.isdigit() else 0, n))
    except OSError:
        return []
    out = []
    for n in names:
        props = {}
        for ln in _read(os.path.join(nodes, n, "properties")).splitlines():
            k, _, v = ln.strip().partition(" ")
            props[k] = v.strip()
        if (_int(props.get("simd_count")) or 0) <= 0:
            continue
        gfx = _gfx(_int(props.get("gfx_target_version"))) or ""
        vram = _int(_read(os.path.join(root, "class", "drm", f"renderD{props.get('drm_render_minor', '')}",
                                       "device", "mem_info_vram_total"))) or 0
        name = _read(os.path.join(nodes, n, "name")) or gfx
        out.append(GPU("amd", f"AMD {name}", round(vram / 2**30, 1), "", gfx))
    return out


def parse_drm_intel(root: str) -> list[GPU]:
    """Intel GPUs from /sys/class/drm/card*/device/{vendor,device} (`root` = a /sys copy)."""
    drm = os.path.join(root, "class", "drm")
    try:
        cards = sorted(c for c in os.listdir(drm) if re.fullmatch(r"card\d+", c))
    except OSError:
        return []
    out = []
    for c in cards:
        dev = os.path.join(drm, c, "device")
        if _read(os.path.join(dev, "vendor")).lower() != "0x8086":
            continue
        did = _read(os.path.join(dev, "device")).lower()
        vram = _int(_read(os.path.join(dev, "mem_info_vram_total"))) or 0
        out.append(GPU("intel", _intel_name(did), round(vram / 2**30, 1), "", did))
    return out


# NVIDIA Jetson modules by their SoC (/proc/device-tree/compatible "nvidia,tegra234"): the GPU's compute capability.
# Their GPU shares the module's memory, and JetPack 6 has no nvidia-smi for it: the survey reads the release file.
TEGRA_CAP = {"tegra210": "5.3", "tegra186": "6.2", "tegra194": "7.2", "tegra234": "8.7", "tegra264": "11.0"}


def parse_tegra_release(text: str) -> str:
    """/etc/nv_tegra_release ("# R36 (release), REVISION: 4.3, GCID: ...") -> "R36.4.3"; "" when not a Jetson."""
    m = re.search(r"#\s*R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)", text or "")
    return f"R{m.group(1)}.{m.group(2).rstrip('.')}" if m else ""


def jetson_gpu(root: str, memory_gb: float) -> GPU | None:
    """The Jetson module's GPU from the device tree (`root` = a copy of /); memory: the module's (unified) memory."""
    compat = _read(os.path.join(root, "proc", "device-tree", "compatible")).replace("\0", " ")
    soc = next((s for s in TEGRA_CAP if f"nvidia,{s}" in compat), "")
    if not soc:
        return None
    model = _read(os.path.join(root, "proc", "device-tree", "model")).replace("\0", "").strip()
    return GPU("nvidia", model or f"NVIDIA Jetson ({soc})", memory_gb, "", TEGRA_CAP[soc])


def free_disk_gb(path: str) -> float:
    """Free space where `path` would be created: the nearest existing parent."""
    p = os.path.abspath(path)
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        return round(shutil.disk_usage(p).free / 2**30, 1)
    except OSError:
        return 0.0


def _meminfo_gb(root: str) -> float | None:
    m = re.search(r"MemTotal:\s+(\d+)\s*kB", _read(os.path.join(root, "proc", "meminfo")))
    return round(int(m.group(1)) / 2**20, 1) if m else None


def _cluster(run) -> str | None:
    """The scheduler whose submit command is here; qsub is PBS / Torque, or SGE when SGE's qconf is here too."""
    for prog, name in (("sbatch", "slurm"), ("bsub", "lsf"), ("qconf", "sge"), ("qsub", "pbs")):
        code, _ = run([prog, "--version"], 10)
        if code != 127:
            return name
    return None


def parse_lscpu_models(text: str) -> str:
    """lscpu's "Model name" lines, in order and without repeats: "Cortex-X925 + Cortex-A725" (GB10's two core
    types); "" without any (an x86 /proc/cpuinfo names the processor already)."""
    names = []
    for ln in (text or "").splitlines():
        k, _, v = ln.partition(":")
        v = v.strip()
        if k.strip() == "Model name" and v and v != "-" and v not in names:
            names.append(v)
    return " + ".join(names)


def _python_bits() -> int:
    import sys
    return 64 if sys.maxsize > 2**32 else 32


def userland_bits(run) -> int:
    """32 when this Python or the system's programs are 32-bit (getconf LONG_BIT: the C library's word size; under
    32-bit Raspberry Pi OS on a 64-bit kernel it says 32 while uname says aarch64), else 64."""
    if _python_bits() == 32:
        return 32
    code, out = run(["getconf", "LONG_BIT"], 10)
    return 32 if code == 0 and out.strip() == "32" else 64


def _survey_linux(run, root: str) -> System:
    wsl = "microsoft" in _read(os.path.join(root, "proc", "version")).lower()
    mem = _meminfo_gb(root) or 0.0
    cpu = ""
    info = _read(os.path.join(root, "proc", "cpuinfo")).splitlines()
    for key in ("model name", "Model"):          # ARM boards (a Raspberry Pi) have no "model name": the board's Model
        cpu = next((ln.partition(":")[2].strip() for ln in info if ln.split(":")[0].strip() == key), "")
        if cpu:
            break
    if not cpu:
        cpu = _read(os.path.join(root, "proc", "device-tree", "model")).replace("\0", "").strip()
    if not cpu:                 # 64-bit ARM without a device tree (GB10): /proc/cpuinfo has part numbers only;
        cpu = parse_lscpu_models(run(["lscpu"], 10)[1])     # lscpu names the cores
    label = "Linux"
    m = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', _read(os.path.join(root, "etc", "os-release")), re.M)
    if m:
        label = m.group(1)
    if wsl:
        label += " (WSL)"
    gpus = []
    for exe in (["nvidia-smi", WSL_NVIDIA_SMI] if wsl else ["nvidia-smi"]):
        gpus = query_nvidia(run, exe)
        if gpus:
            break
    jetson = parse_tegra_release(_read(os.path.join(root, "etc", "nv_tegra_release")))
    if jetson:              # the module's GPU: nvidia-smi rows (JetPack 7) or none (JetPack 6) are replaced by it
        g = jetson_gpu(root, mem)
        if g is not None:
            gpus = [g]
    sysroot = os.path.join(root, "sys")
    gpus += parse_amdgpu_sysfs(sysroot) + parse_drm_intel(sysroot)
    return System("linux", label, platform.machine(), wsl, _cluster(run), cpu, os.cpu_count() or 1, mem,
                  mem if wsl else None, gpus, jetson, userland_bits(run), c_compiler())


def _survey_windows(run) -> System:
    def ps(cmd):
        return run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], 10)

    _, text = ps("Get-CimInstance Win32_VideoController | Select Name,AdapterRAM,DriverVersion,PNPDeviceID | ConvertTo-Json")
    gpus = parse_windows_video(text)
    real = []
    for exe in windows_nvidia_smi():        # nvidia-smi is not always on the PATH
        real = query_nvidia(run, exe)
        if real:
            break
    if real:          # nvidia-smi knows memory and compute capability: it replaces the controller list's NVIDIA rows
        gpus = [g for g in gpus if g.vendor != "nvidia"] + real
    _, mem = ps("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory")
    _, cpu = ps("(Get-CimInstance Win32_Processor | Select -First 1).Name")
    return System("windows", windows_name(platform.platform()), platform.machine(), False, None, cpu.strip(), os.cpu_count() or 1,
                  round(_float(mem) / 2**30, 1), None, gpus)


def windows_name(text: str) -> str:
    """platform.platform() in words: "Windows-11-10.0.26100-SP0" -> "Windows 11, build 26100"."""
    m = re.match(r"Windows-(.+?)-\d+\.\d+\.(\d+)", text)
    return f"Windows {m.group(1)}, build {m.group(2)}" if m else text


def _survey_macos(run) -> System:
    """Apple silicon from hw.optional.arm64 (1), not from platform.machine(): a Python running under Rosetta (an x86_64
    uv or Python) reports x86_64 on an M-series Mac, and its brand string is not "Apple M..." either."""
    _, cpu = run(["sysctl", "-n", "machdep.cpu.brand_string"], 10)
    _, mem = run(["sysctl", "-n", "hw.memsize"], 10)
    _, ver = run(["sw_vers", "-productVersion"], 10)
    code, arm = run(["sysctl", "-n", "hw.optional.arm64"], 10)
    apple = code == 0 and arm.strip() == "1"
    cpu, gb = cpu.strip(), round(_float(mem) / 2**30, 1)
    if apple and not cpu.startswith("Apple"):
        cpu = "Apple silicon"
    gpus = [GPU("apple", cpu, gb, "", "")] if apple else []
    return System("macos", f"macOS {ver.strip()}".strip(), "arm64" if apple else platform.machine(), False, None, cpu,
                  os.cpu_count() or 1, gb, None, gpus)


def survey(run=subprocess_run, root: str = "/") -> System:
    """The computer as the installer needs it. `run` runs probes, `root` prefixes /proc, /sys, /etc reads."""
    system = platform.system()
    if system == "Windows":
        return _survey_windows(run)
    if system == "Darwin":
        return _survey_macos(run)
    return _survey_linux(run, root)


def _add(s: set | None, u: str) -> None:
    if s is not None:
        s.add(u)


def _text(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"


def classify(e: BaseException) -> tuple[str, str]:
    """An exception of a probe -> (state, its text). States: "ok" (the host answered: any HTTP status except 407),
    "blocked" (proxy authentication, 407), "certificate" (its certificate is not trusted), "tls" (the connection was
    cut or the secure handshake failed: a reset, EOF, protocol error - a firewall, a security program or this Python's
    TLS, not proof that the host is down), "timeout", "offline" (no name resolution, refused, no route)."""
    if isinstance(e, urllib.error.HTTPError):
        return ("blocked" if e.code == 407 else "ok"), _text(e)
    inner = e.reason if isinstance(e, urllib.error.URLError) and isinstance(e.reason, BaseException) else e
    text = _text(inner)
    if isinstance(inner, ssl.SSLCertVerificationError):
        return "certificate", text
    if "407" in text and "roxy" in text:
        return "blocked", text
    if isinstance(inner, (socket.timeout, TimeoutError)) or "timed out" in text.lower():
        return "timeout", text
    if isinstance(inner, socket.gaierror):
        return "offline", text
    if isinstance(inner, (ConnectionResetError, ConnectionAbortedError, ssl.SSLError, EOFError)) or "10054" in text \
            or "handshake" in text.lower() or "forcibly closed" in text.lower():
        return "tls", text
    return "offline", text


def _truststore_context():
    """An SSL context that verifies against the operating system's certificate store (the truststore package, when the
    installer's Python has it; None otherwise). Verification stays on."""
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        return None


def _curl_probe(url: str, timeout: float, run) -> tuple[str, str]:
    """Windows: curl.exe (it ships with Windows 10 and 11) talks TLS through Schannel with the Windows certificate
    store, as a browser does. Any HTTP status 100-599 means the host was reached; 407 is a proxy that wants a login."""
    curl = shutil.which("curl.exe") or "curl.exe"      # the path found, not a name CreateProcess searches again
    cmd = [curl, "-L", "-sS", "-o", os.devnull, "-w", "%{http_code}", "--connect-timeout", str(int(timeout)),
           "--max-time", str(int(timeout) + 10), url]
    code, out = run(cmd, timeout + 15)
    status = out.strip()[-3:]
    if code == 0 and status.isdigit() and 100 <= int(status) < 600:
        return ("blocked" if status == "407" else "ok"), f"HTTP {status} (curl.exe)"
    return "offline", f"curl.exe exit code {code}"


def reachable(urls: list[str] | None = None, timeout: float = 5.0, details: dict | None = None,
              run=None, windows: bool | None = None, via_system: set | None = None) -> dict[str, str]:
    """url -> "ok" | "offline" | "timeout" | "tls" | "certificate" (HTTPS intercepted by a proxy) | "blocked" (proxy
    authentication, 407). Real paths, GET with a User-Agent (some hosts refuse a bare HEAD); any other HTTP answer
    (403, 404, ...) means the host was reached. A failure of the handshake or certificate is tried again with the
    operating system's certificate store (truststore, when importable) and, on Windows, with curl.exe; certificates
    are verified every time. via_system (filled when given): the urls that passed only through the operating system's
    store (the plain probe failed on TLS or certificates). details (filled when given): url -> the original exception text, and how a success was
    reached when not by the plain probe."""
    windows = sys.platform == "win32" if windows is None else windows
    run = run or subprocess_run
    out = {}
    for u in urls or URLS:
        req = urllib.request.Request(u, headers={"User-Agent": "celeris-installer"})
        note = ""

        def attempt(**kw):
            r = urllib.request.urlopen(req, timeout=timeout, **kw)
            try:
                r.close()
            except AttributeError:
                pass
        try:
            attempt()
            state = "ok"
        except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as e:   # HTTPError: a URLError
            state, note = classify(e)
            if state == "ok":
                note = ""
            if state in ("tls", "certificate"):
                ctx = _truststore_context()
                if ctx is not None:
                    try:
                        attempt(context=ctx)
                        state = "ok"
                        _add(via_system, u)
                    except (urllib.error.URLError, OSError, ValueError) as e2:
                        if classify(e2)[0] == "ok":      # an HTTP status: the host answered
                            state = "ok"
                            _add(via_system, u)
                if state != "ok" and windows and shutil.which("curl.exe"):
                    st, cn = _curl_probe(u, timeout, run)
                    if st in ("ok", "blocked"):
                        state = st
                        _add(via_system, u)
        out[u] = state
        if details is not None and note:
            details[u] = note
    return out
