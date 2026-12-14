# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Choosing the PyTorch build for the installer: from the GPUs and the NVIDIA driver to one wheel index.

Runs before any environment exists: standard library only. `PUBLISHED`, `TORCH` and `ROCM_ARCHS` are edited per PyTorch
release."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .install_survey import GPU, INTEL_XPU_IDS, OTHER_INDEXES, System, index_url, unvalidated_intel

# Wheel indexes PyTorch publishes for the version the installer installs. cu128 is frozen at torch 2.11, cu130 and
# cu126 at 2.14.1; 2.15 is published for cu132 / cu134, xpu and cpu only. rocm7.2 publishes a newer torch
# than rocm7.1: to be tried on the AMD machine. cu130 stays for --torch-index cu130 and installs recorded with it;
# the ladder offers cu132 instead (same driver floor and compute capabilities).
PUBLISHED = {"cu118", "cu126", "cu128", "cu130", "cu132", "rocm7.1", "xpu", "cpu", "jp6-cu129"}
# The PyTorch version installed from each index (None: the default wheel from PyPI, Apple Silicon), exact: a new PyTorch
# release changes no install until this table is edited. Each value is the index's newest
# version at the time of this release.
# torch >= 2.14.0 with weights_only=True can build traceback.FrameSummary from a checkpoint and read text files
# (GHSA-v32g-mr63-3j83, fixed in 2.15.0): every index with a 2.15 wheel installs 2.15. cu126 (Maxwell, Pascal, Volta)
# and cu130 have no 2.15 wheel and stay at 2.14.1, behind Celeris's own check of a checkpoint before torch.load
# (safeload.py); cu128 2.11.0, cu118 2.7.1 and rocm7.1 2.13.0 predate the bug. 2.15.0+cu132 is the container image's
# version (Dockerfile); the GPU suite ran on it (A4500, driver 590). An index missing here (jp6-cu129: one version)
# gets its newest.
TORCH = {"cu132": "2.15.0", "cu130": "2.14.1", "cu126": "2.14.1", "cu128": "2.11.0", "cu118": "2.7.1",
         "rocm7.1": "2.13.0", "xpu": "2.15.0", "cpu": "2.15.0", None: "2.15.0"}


# Apple silicon by macOS version (the default Metal build and the cpu build): torch 2.15 needs macOS 15 for Metal (MPS),
# 2.12 - 2.14 need macOS 14 (wheel tag macosx_14_0); 2.11.0 is the newest wheel for macOS 11 - 13 (macosx_11_0), and its
# Metal needs macOS 14 too, so those Macs get the CPU build (choose_build). macOS 14 keeps 2.14.1 (GHSA-v32g-mr63-3j83,
# behind safeload's check) for Metal. (lowest macOS major, version; None: TORCH's)
MACOS_TORCH = ((15, None), (14, "2.14.1"), (0, "2.11.0"))
MACOS_METAL = 14                  # the oldest macOS on which the installed PyTorch runs Metal


def _macos_major(macos: str) -> int:
    m = re.search(r"(\d+)", macos or "")
    return int(m.group(1)) if m else 0


def torch_version(index: str | None, macos: str = "", table: dict | None = None, macos_table=None) -> str | None:
    """The PyTorch version the installer installs from this index; macos: the Mac's version ("13.6.1"), "" elsewhere.
    None: the index's newest (an index not in TORCH). table / macos_table: another commit's TORCH / MACOS_TORCH."""
    table = TORCH if table is None else table
    version = table.get(index)
    if version and macos and index in (None, "cpu"):
        major = _macos_major(macos)
        for lowest, v in (MACOS_TORCH if macos_table is None else macos_table):
            if major >= lowest:
                return v or version
    return version


def torch_requirement(index: str | None, macos: str = "") -> str:
    """What the installer asks uv for from this index: "torch==<torch_version>", else "torch"."""
    version = torch_version(index, macos)
    return f"torch=={version}" if version else "torch"


# torch.cuda.get_arch_list() of the rocm7.1 wheel.
ROCM_ARCHS = {"gfx900", "gfx906", "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100", "gfx1101", "gfx1102",
              "gfx1200", "gfx1201"}
CUDA_LADDER = ["cu132", "cu128", "cu126", "cu118"]           # newest first
CUDA_LABEL = {"cu132": "CUDA 13.2", "cu130": "CUDA 13.0", "cu128": "CUDA 12.8", "cu126": "CUDA 12.6",
              "cu118": "CUDA 11.8"}
# The oldest NVIDIA driver a build's CUDA runtime starts on, by OS (NVIDIA's minor-version-compatibility table and its
# footnote for 11.x: 450.80.02 on Linux, 452.39 on Windows; CUDA 12.x 525.60.13 / 527.41; CUDA 13.x 580, so CUDA 13.2
# too: 2.15.0+cu132 ran the GPU suite on driver 590, below 13.2's own R595 branch). The CUDA 12.8
# build is offered from 570 on (the CUDA 12.8 GA driver, 570.26 / 570.65: the first with Blackwell GPUs); with an older
# driver the CUDA 12.6 build runs the same GPUs but Blackwell.
DRIVER_FLOOR = {"linux": {"cu132": "580", "cu130": "580", "cu128": "570.26", "cu126": "525.60.13", "cu118": "450.80.02"},
                "windows": {"cu132": "580", "cu130": "580", "cu128": "570.65", "cu126": "527.41", "cu118": "452.39"}}
DRIVER_MIN = {k: int(v.split(".")[0]) for k, v in DRIVER_FLOOR["linux"].items()}   # (major versions, for messages)


def driver_version(text: str) -> tuple | None:
    """nvidia-smi's driver version as numbers ("550.54.15" -> (550, 54, 15), "576.80" -> (576, 80)); None when it is
    not one (missing, "[N/A]", Windows' controller-list form)."""
    m = DRIVER_FORM.match((text or "").strip())
    return tuple(int(x) for x in m.group(0).split(".")) if m else None


def driver_floor(index: str, os_name: str = "linux") -> str:
    """The oldest NVIDIA driver the build of this index runs on ("450.80.02"), "" for an index without a known floor."""
    return DRIVER_FLOOR["windows" if os_name == "windows" else "linux"].get(index, "")


def driver_runs(driver: str, index: str, os_name: str = "linux") -> bool | None:
    """The driver is at or above the build's floor, compared number by number (450.57 < 450.80.02); None when the
    driver version cannot be read. An index without a floor: True."""
    have, floor = driver_version(driver), driver_floor(index, os_name)
    if have is None:
        return None
    return not floor or have >= tuple(int(x) for x in floor.split("."))


# Compute capabilities in a build's wheels (torch._C._cuda_getArchFlags()): cu132 (torch 2.15.0), cu130 (2.14.1) and
# cu128 (2.11.0) sm_75 ... sm_120 - Maxwell, Pascal and Volta dropped (cu132 and cu130 x86-64: sm_75 80 86 90 100 120;
# aarch64: sm_80 90 100 110 120, the same in both: cuobjdump of libtorch_cuda); cu126 (2.14.1) sm_50 ... sm_90; cu118 (2.7.1)
# sm_37 (Kepler K80), sm_50 ... sm_90. Blackwell (10.x data centre, 12.x workstation) only in cu128 / cu130 / cu132.
CAP_MIN = {"cu132": 7.5, "cu130": 7.5, "cu128": 7.5, "cu126": 5.0, "cu118": 3.7}
# cu128's CUDA 12.8 runtime compiler (NVRTC, PyTorch's jiterator: complex abs, ...) does not know compute capability
# 12.1 (GB10: "nvrtc: error: invalid value for --gpu-architecture", torch 2.11.0+cu128 on a GB10); cu130 / cu132 do
CAP_MAX = {"cu126": 9.0, "cu118": 9.0, "cu128": 12.0}
BLACKWELL = ("cu132", "cu130", "cu128")                        # compute capability 10.x / 12.x needs one of these
CUDA13 = ("cu132", "cu130")                                    # compute capability 12.1 (GB10) needs one of these
# 64-bit ARM Linux (aarch64): PyTorch publishes cpu, cu126, cu128, cu130 and cu132 wheels for it (manylinux_2_28),
# no cu118, ROCm or XPU. 32-bit systems (a Raspberry Pi with the 32-bit OS: armv7l) have no PyTorch.
ARM64 = ("aarch64", "arm64")
ARM64_INDEXES = {"cpu", "cu126", "cu128", "cu130", "cu132"}
# AMD GPUs outside the ROCm build's architectures whose instruction set matches one inside it: run with
# HSA_OVERRIDE_GFX_VERSION, the ROCm runtime's own switch (RDNA 2 -> gfx1030, RDNA 3 / 3.5 -> gfx1100). These are mostly
# integrated Radeon graphics (680M gfx1035, 780M gfx1103, 890M gfx1150, Strix Halo gfx1151) and a few RDNA 2 cards.
# Not validated by Celeris on hardware: the GPU test after the install decides.
# Not gfx1036: the 2-CU graphics of Ryzen 7000 / 9000 desktop CPUs (Raphael, Granite Ridge), slower than the CPU.
GFX_OVERRIDE = {"gfx1031": "10.3.0", "gfx1032": "10.3.0", "gfx1033": "10.3.0", "gfx1034": "10.3.0",
                "gfx1035": "10.3.0", "gfx1103": "11.0.0", "gfx1150": "11.0.0", "gfx1151": "11.0.0",
                "gfx1152": "11.0.0"}
GFX_RUN_AS = {"10.3.0": "gfx1030", "11.0.0": "gfx1100"}
DRIVER_FORM = re.compile(r"^(\d{3})\.(\d{2,3})(\.\d+)?$")   # nvidia-smi's "576.80" / "550.54.15" / "550.127.05"
DRIVER_FIX = "Install the NVIDIA driver (or update it), then run install again"

# Known model names cover controller lists that omit compute capability, such as a GTX 1080 on Windows without nvidia-smi.
NVIDIA_MODEL_CAP = (
    (r"\bGTX (?:950|960|970|980)\b", 5.2),
    (r"\bGTX (?:1050|1060|1070|1080)\b", 6.1),
    (r"\b(?:GTX 16[356]0|RTX 20[678]0|Quadro RTX [3-8]000)\b", 7.5),
    (r"\bRTX (?:3050 A|40[5-9]0|\d000 (?:SFF )?Ada)\b", 8.9),
    (r"\bRTX (?:2050|30[5-9]0|A[2-6]000)\b", 8.6),
    (r"\bRTX (?:50[5-9]0|PRO \d000 Blackwell)\b", 12.0),
)


@dataclass
class Build:
    kind: str                     # "cuda" | "rocm" | "xpu" | "mps" | "cpu"
    index: str | None             # "cu128", ...; None = PyPI default
    ok: bool
    reason: str
    fix: str = ""
    uses: list[GPU] = field(default_factory=list)
    unused: list[tuple[GPU, str]] = field(default_factory=list)
    code: str = ""                # what the installer says: "" | "driver_old" | "driver_missing" | "gpu_too_old" |
                                  # "intel_mac" | "amd_windows" (a CPU build because PyTorch has no AMD GPU build there)
                                  # | "arm32" (a 32-bit system: no PyTorch)
    unvalidated: list[GPU] = field(default_factory=list)   # in `uses`, not validated by Celeris: an Intel id not in the
                                  # list, an AMD GPU run with GFX_OVERRIDE, a Jetson (tested after the install)
    env: dict = field(default_factory=dict)   # environment every process of the install needs
                                              # (HSA_OVERRIDE_GFX_VERSION, ROCR_VISIBLE_DEVICES)
    warning: str = ""             # said before the install goes on (an explicit build below the driver's floor)


def _amd_choice(amd: list[GPU]) -> tuple[list[GPU], dict]:
    """The AMD GPUs the ROCm build runs on and the environment it needs: the GPUs in ROCM_ARCHS; else the first one
    GFX_OVERRIDE runs as another architecture (HSA_OVERRIDE_GFX_VERSION). With other AMD GPUs beside them (a Radeon
    iGPU next to a supported card, or two generations) ROCR_VISIBLE_DEVICES names the chosen ones by ROCr's numbers
    (KFD node order = the survey's order), so neither the runtime nor Celeris meets a GPU it cannot run."""
    uses = [g for g in amd if g.arch in ROCM_ARCHS]
    env = {}
    if not uses:
        alike = [g for g in amd if g.arch in GFX_OVERRIDE]
        if not alike:
            return [], {}
        uses = alike[:1]
        env["HSA_OVERRIDE_GFX_VERSION"] = GFX_OVERRIDE[uses[0].arch]
    if len(uses) < len(amd):
        env["ROCR_VISIBLE_DEVICES"] = ",".join(str(i) for i, g in enumerate(amd) if any(g is u for u in uses))
    return uses, env


def _label(g: GPU) -> str:
    return f"{g.name} with driver {g.driver}" if g.driver else g.name


def _capability(g: GPU) -> float | None:
    try:
        return float(g.arch)
    except ValueError:
        return next((cap for pattern, cap in NVIDIA_MODEL_CAP if re.search(pattern, g.name, re.I)), None)


def cuda_supports(index: str, cap: float | None) -> bool:
    """Whether a CUDA build can run and compile kernels for this capability. An unknown capability is tried."""
    return cap is None or CAP_MIN.get(index, 0.0) <= cap <= CAP_MAX.get(index, 99.0)


def _arch(g: GPU) -> str:
    return g.arch or "unknown"


def _stop(code: str, reason: str, fix: str, kind: str = "cpu", gpus: list[GPU] | None = None) -> Build:
    return Build(kind, None, False, reason, fix, unused=[(g, reason) for g in gpus or []], code=code)


def _cuda(gpus: list[GPU], others: list[GPU], arm: bool = False, os_name: str = "linux") -> Build:
    for g in gpus:
        if driver_version(g.driver) is None:
            return _stop("driver_missing", f"{g.name}: the NVIDIA driver version is not known.", DRIVER_FIX,
                         "cuda", gpus)
    drv = min((g.driver.strip() for g in gpus), key=driver_version)
    names = ", ".join(g.name for g in gpus)
    offered = [i for i in CUDA_LADDER if i in PUBLISHED and (not arm or i in ARM64_INDEXES)]
    ladder = [i for i in offered if driver_runs(drv, i, os_name)]
    capabilities = [(g, _capability(g)) for g in gpus]
    newest = [g for g, cap in capabilities if (cap or 0) > CAP_MAX["cu128"]]
    if newest and not any(i in ladder for i in CUDA13):
        return _stop("driver_old", f"{newest[0].name} needs the CUDA 13 build, which needs NVIDIA driver "
                     f"{driver_floor(CUDA13[0], os_name)} or newer; driver {newest[0].driver} is installed.",
                     f"Update the NVIDIA driver to {driver_floor(CUDA13[0], os_name)} or newer, then run install again",
                     "cuda", gpus)
    new = [g for g, cap in capabilities if (cap or 0) >= 10.0]
    if new and not any(i in ladder for i in BLACKWELL):
        return _stop("driver_old", f"{new[0].name} needs the CUDA 12.8 or CUDA 13 build, which needs NVIDIA driver "
                     f"{driver_floor('cu128', os_name)} or newer; driver {new[0].driver} is installed.",
                     f"Update the NVIDIA driver to {driver_floor('cu128', os_name)} or newer, then run install again",
                     "cuda", gpus)
    unknown = [g.name for g, cap in capabilities if cap is None]
    if unknown and not new:
        # CUDA 12.6 covers cards like the GTX 1080 that the newer builds dropped. Keep the newer builds for Blackwell.
        ladder.sort(key=lambda index: index in BLACKWELL)
    for index in ladder:
        uses, unused = [], []
        for g, cap in capabilities:
            if cap is not None and cap < CAP_MIN.get(index, 0.0):
                unused.append((g, f"compute capability {g.arch or cap} is too old for the {CUDA_LABEL[index]} build"))
            elif cap is not None and cap > CAP_MAX.get(index, 99.0):
                unused.append((g, f"compute capability {g.arch or cap} is too new for the {CUDA_LABEL[index]} build"))
            elif cap is None and new:
                unused.append((g, "run nvidia-smi to check whether this GPU can run the chosen build"))
            else:
                uses.append(g)
        if uses:
            unused += [(g, "the build runs on the NVIDIA GPUs") for g in others]
            warning = ""
            if unknown and not new:
                warning = (f"The installer could not determine the compute capability of {', '.join(unknown)}. "
                           f"It will try the {CUDA_LABEL[index]} build for this driver"
                           + (" because it supports older GPUs" if index not in BLACKWELL else "")
                           + ". Run nvidia-smi to check the GPU.")
            return Build("cuda", index, True,
                         f"{', '.join(_label(g) for g in uses)}: the {CUDA_LABEL[index]} build.", "", uses, unused,
                         warning=warning)
    if not ladder:
        lowest = (driver_floor(offered[-1], os_name) if offered else "") or driver_floor("cu126", os_name)
        return _stop("driver_old",
                     f"NVIDIA driver {drv} is too old for the PyTorch builds this installer offers ({names}).",
                     f"Update the NVIDIA driver to {lowest} or newer, then run install again", "cuda", gpus)
    return _stop("gpu_too_old", f"No PyTorch build this installer offers covers {names} (driver {drv}).",
                 "Install the CPU build with --gpu cpu, or look for a newer Celeris release", "cuda", gpus)


def _from_override(override: str, system: System | None = None) -> Build:
    """The build the user named, with the GPUs it can use for the summary and post-install test."""
    gpus = system.gpus if system else []
    if override == "mps":
        return Build("mps", None, True, "Build chosen by you: the default PyTorch wheel for Apple Silicon.", "",
                     [g for g in gpus if g.vendor == "apple"])
    kind = ("cuda" if override.startswith(("cu", "jp")) else "rocm" if override.startswith("rocm")
            else "xpu" if override == "xpu" else "cpu")
    if override not in PUBLISHED:
        return Build(kind, override, False, f"PyTorch publishes no build named {override}.",
                     "Choose one of: " + ", ".join(sorted(PUBLISHED)))
    vendor = {"cuda": "nvidia", "rocm": "amd", "xpu": "intel"}.get(kind)
    uses = [g for g in gpus if g.vendor == vendor]
    if kind == "rocm":                  # (--gpu amd / --torch-index rocm...: the same GPUs and environment as chosen)
        amd = uses
        uses, env = _amd_choice(amd)
        uses = uses or amd
        over = [g for g in uses if g.arch not in ROCM_ARCHS] if "HSA_OVERRIDE_GFX_VERSION" in env else []
        return Build(kind, override, True, f"Build chosen by you: {override}.", "", uses,
                     [(g, "not used by the ROCm build") for g in amd if not any(g is u for u in uses)] +
                     [(g, "the build runs on the AMD GPUs") for g in gpus if g.vendor != "amd"],
                     unvalidated=over, env=env)
    if kind == "cuda":
        os_name = ("windows" if system.wsl else system.os) if system else "linux"
        nv = uses
        uses = [g for g in nv if cuda_supports(override, _capability(g))]
        # an explicit build below the driver's floor goes on, with a warning: NVIDIA's forward-compatibility package
        # (cuda-compat, data-centre GPUs) runs a newer CUDA on an older driver, and the GPU test after the install decides
        old = [g for g in nv if driver_runs(g.driver, override, os_name) is False]
        warning = ""
        if old:
            arm = system.os == "linux" and system.machine.lower() in ARM64
            fits = [i for i in CUDA_LADDER if i in PUBLISHED and (not arm or i in ARM64_INDEXES)
                    and cuda_supports(i, _capability(old[0])) and driver_runs(old[0].driver, i, os_name)]
            warning = (f"Warning: the {CUDA_LABEL.get(override, override)} build ({override}) needs NVIDIA driver "
                       f"{driver_floor(override, os_name)} or newer, and {old[0].name} has driver {old[0].driver}. It runs "
                       "only with NVIDIA's CUDA forward-compatibility package (data-centre GPUs); otherwise the GPU "
                       "test after the download fails. Update the driver"
                       + (f", or install with --torch-index {fits[0]} (or without --torch-index)" if fits else "") + ".")
        return Build(kind, override, True, f"Build chosen by you: {override}.", "", uses,
                     [(g, f"compute capability {g.arch or _capability(g)} is outside the {override} build")
                      for g in nv if g not in uses]
                     + [(g, f"the {override} build runs on the NVIDIA GPUs") for g in gpus if g.vendor != "nvidia"],
                     warning=warning)
    return Build(kind, override, True, f"Build chosen by you: {override}.", "", uses,
                 [(g, f"the {override} build runs on the { {'nvidia': 'NVIDIA', 'amd': 'AMD', 'intel': 'Intel'}.get(vendor, '') } GPUs") for g in gpus
                  if vendor and g not in uses and g.vendor != vendor],
                 unvalidated=[g for g in uses if kind == "xpu" and g.arch not in INTEL_XPU_IDS])


def _jetson(system: System) -> Build:
    """An NVIDIA Jetson: PyTorch's own CUDA wheels do not run on JetPack 6 (L4T R36) - NVIDIA's Jetson AI Lab index
    does; JetPack 7 (R38, SBSA) runs PyTorch's cu132 aarch64 wheels (sm_110 in them); JetPack 5 and older have no PyTorch for Python
    3.12 (the CPU build then). Expected to work, not yet tested on hardware."""
    gpus = [g for g in system.gpus if g.vendor == "nvidia"]
    m = re.match(r"R(\d+)", system.jetson)
    major = int(m.group(1)) if m else 0
    names = ", ".join(g.name for g in gpus) or "NVIDIA Jetson"
    if major >= 38 and "cu132" in PUBLISHED:
        return Build("cuda", "cu132", True, f"{names} (JetPack 7, L4T {system.jetson}): the CUDA 13.2 build for "
                     "64-bit ARM.", "", gpus, unvalidated=gpus)
    if major == 36 and "jp6-cu129" in PUBLISHED:
        return Build("cuda", "jp6-cu129", True, f"{names} (JetPack 6, L4T {system.jetson}): PyTorch for JetPack 6 from "
                     "NVIDIA's Jetson AI Lab index (built for CUDA 12.9; if the GPU test fails, install CUDA 12.9 for "
                     "Jetson, or use --gpu cpu).", "", gpus, unvalidated=gpus)
    why = (f"JetPack with L4T {system.jetson or 'unknown'} has no PyTorch GPU build for Python 3.12 (JetPack 6 or "
           "newer is needed)")
    return Build("cpu", "cpu", True, f"{names}: {why}; Celeris will run on the CPU (slow).", "", [],
                 [(g, why) for g in gpus])


def choose_build(system: System, override: str | None = None) -> Build:
    if system.os == "linux" and (system.machine.lower() in ("armv7l", "armv6l", "armv8l", "i686", "i386")
                                 or system.userland_bits == 32):
        # (a Raspberry Pi 4 / 5 with the 32-bit Raspberry Pi OS runs a 64-bit kernel: machine says aarch64, the
        # programs and their Python are 32-bit)
        what = system.machine if system.userland_bits != 32 else f"32-bit programs on a {system.machine} kernel"
        return _stop("arm32", f"This is a 32-bit system ({what}); PyTorch publishes no build for it.",
                     "Install the 64-bit version of the operating system (on a Raspberry Pi: Raspberry Pi OS "
                     "64-bit), then run install again", gpus=system.gpus)
    if override:
        return _from_override(override, system)
    gpus = system.gpus
    driver_os = "windows" if system.wsl else system.os
    arm = system.os == "linux" and system.machine.lower() in ARM64
    if system.jetson:
        return _jetson(system)
    if arm:     # NVIDIA GPUs on ARM servers / workstations (Grace, GB10) use the aarch64 CUDA wheels; nothing else does
        nv = [g for g in gpus if g.vendor == "nvidia"]
        if nv:
            return _cuda(nv, [g for g in gpus if g.vendor != "nvidia"], arm=True, os_name=driver_os)
        unused = [(g, "PyTorch has no build for this GPU on 64-bit ARM") for g in gpus]
        why = "; ".join(f"{g.name}: {w}" for g, w in unused)
        return Build("cpu", "cpu", True, (f"{why}; " if why else "") + "the CPU build for 64-bit ARM (slow).", "",
                     [], unused)
    if system.os == "macos":
        if system.machine.lower() in ("x86_64", "amd64"):
            return _stop("intel_mac", "This Mac has an Intel processor; the PyTorch version Celeris installs "
                         "supports only Apple Silicon.",
                         "Use a Mac with Apple silicon, or a Windows or Linux computer")
        apple = [g for g in gpus if g.vendor == "apple"]
        if 0 < _macos_major(system.os_label) < MACOS_METAL:
            why = (f"PyTorch runs on the Mac's GPU (Metal) from macOS {MACOS_METAL} on; this Mac has "
                   f"{system.os_label or 'an older macOS'}")
            return Build("cpu", "cpu", True, f"{why}, so Celeris will run on the CPU (slow). To use the GPU, update macOS, "
                         "then run install again.", "", [], [(g, why) for g in apple])
        return Build("mps", None, True, "Apple Silicon: the default PyTorch build (Metal).", "", apple)
    nv = [g for g in gpus if g.vendor == "nvidia"]
    if nv:
        return _cuda(nv, [g for g in gpus if g.vendor != "nvidia"], os_name=driver_os)
    amd = [g for g in gpus if g.vendor == "amd"]
    rocm_ok = system.os == "linux" and "rocm7.1" in PUBLISHED
    uses = [g for g in amd if g.arch in ROCM_ARCHS] if rocm_ok else []
    if uses:
        uses, env = _amd_choice(amd)
        unused = [(g, f"{_arch(g)} is not in the ROCm build") for g in amd if g not in uses]
        unused += [(g, "the build runs on the AMD GPUs") for g in gpus if g.vendor != "amd"]
        return Build("rocm", "rocm7.1", True, f"{', '.join(g.name for g in uses)}: the ROCm 7.1 build.", "",
                     uses, unused, env=env)
    # Unsupported AMD GPUs go to `unused` with their own reason; the next vendor decides.
    unused = []
    for g in amd:
        if system.os != "linux":
            why = "no supported PyTorch build for this GPU on Windows"
        elif "rocm7.1" not in PUBLISHED:
            why = "PyTorch publishes no ROCm build for this release"
        else:
            why = f"its architecture ({_arch(g)}) is not in the PyTorch ROCm build"
        unused.append((g, why))
    intel = [g for g in gpus if g.vendor == "intel"]
    known = [g for g in intel if g.arch in INTEL_XPU_IDS]
    # Not in the list but named like a recent Arc / Core Ultra graphics: tried, with a note that Celeris has not
    # validated it; the GPU test after the install (a matmul on "xpu") decides, and says what to do when it fails.
    newer = [g for g in intel if unvalidated_intel(g)] if not known else []
    xpu = known or newer
    if xpu and "xpu" in PUBLISHED:
        unused += [(g, "not supported by the Intel XPU build") for g in intel if g not in xpu]
        note = " (not validated by Celeris: its id is not in the list of tested ones)" if newer else ""
        return Build("xpu", "xpu", True, f"{', '.join(g.name for g in xpu)}: the Intel XPU build{note}.", "", xpu,
                     unused, unvalidated=newer)
    unused += [(g, "not supported by PyTorch for GPU computing") for g in intel]
    # No supported GPU so far: an AMD GPU whose instruction set the ROCm build has under another name (GFX_OVERRIDE).
    alike = [g for g in amd if g.arch in GFX_OVERRIDE] if rocm_ok else []
    if alike:
        g = alike[0]
        _, env = _amd_choice(amd)
        ver = env["HSA_OVERRIDE_GFX_VERSION"]
        return Build("rocm", "rocm7.1", True, f"{g.name}: the ROCm 7.1 build, run as {GFX_RUN_AS[ver]} (its {g.arch} "
                     f"is not in the build; HSA_OVERRIDE_GFX_VERSION={ver} is set for Celeris; not validated by "
                     "Celeris).", "", [g],
                     [(u, w) for u, w in unused if not any(u is a for a in alike)] +
                     [(u, "the build runs on one AMD GPU") for u in alike[1:]],
                     unvalidated=[g], env=env)
    if unused:
        why = "; ".join(f"{g.name}: {w}" for g, w in unused)
        code = "amd_windows" if system.os == "windows" and amd else ""
        return Build("cpu", "cpu", True, f"{why}; Celeris will run on the CPU (slow).", "", [], unused, code)
    return Build("cpu", "cpu", True, "No supported GPU found: the CPU build.")
