# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""celeris doctor: the device Celeris uses and a short real workload on it (the installer's last step; run any time)."""
import argparse
import errno
import json
import os
import re
import subprocess
import sys
import time

TOLERANCE = 1e-3
WRONG = "The GPU gave a wrong result."
WINDEX = "https://download.pytorch.org/whl/"     # PyTorch's wheel indexes: <WINDEX><cu126 / cu128 / ...>
PIP_ANY = ("With pip, reinstall PyTorch from the index for this driver: pip install --force-reinstall torch "
           f"--index-url {WINDEX}<build> (cu126, cu128, cu132; see https://pytorch.org/get-started/locally).")
WRONG_FIX = "Update the GPU driver, then run install again. " + PIP_ANY
PYTHON = (3, 12)             # the one Python Celeris supports (pyproject.toml requires-python, CI, the installer)


def python_warning(version_info=None) -> str:
    """A plain warning when this Python is not 3.12 ("" when it is): an environment made before Celeris required 3.12."""
    v = tuple((version_info or sys.version_info)[:2])
    if v == PYTHON:
        return ""
    return (f"This environment runs Python {v[0]}.{v[1]}; Celeris requires Python {PYTHON[0]}.{PYTHON[1]}. Run install "
            "again (it makes the environment again with 3.12), or make a new 3.12 environment by hand.")


def _driver() -> str:
    """The NVIDIA driver version from nvidia-smi, "" when there is none."""
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        out = p.stdout.strip() if p.returncode == 0 else ""     # (without a driver nvidia-smi prints its error here)
        return out.splitlines()[0].strip() if out else ""
    except Exception:
        return ""


def _fft_on_device(x):
    import torch
    return torch.fft.fft2(x)


def _matmul_on_device(a, b):
    return a @ b


def _rel(got, ref) -> float:
    import torch
    got = got.cpu()
    if not bool(torch.isfinite(got).all()):
        return float("inf")
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


def _device_error(result: dict, error: Exception):
    """Keep temporary failures distinguishable after translating the backend error."""
    result["problem"], result["fix"] = _explain(error)
    message = str(error).lower()
    if "busy" in message or "temporarily unavailable" in message:
        result.update(problem="The GPU is busy or unavailable.", fix="Try again when the GPU is free.", retryable=True)
    elif "timed out" in message or "timeout" in message:
        result.update(problem="The GPU check timed out.", fix="Try again when the GPU is free.", retryable=True)
    elif isinstance(error, MemoryError) or "out of memory" in message or type(error).__name__ == "OutOfMemoryError":
        result["retryable"] = True
    elif (getattr(error, "errno", None) in (errno.ENOMEM, errno.EMFILE, errno.ENFILE, errno.EAGAIN, errno.ENOSPC)
          or getattr(error, "winerror", None) in (8, 14, 1450, 1455)
          or any(s in message for s in ("paging file", "paging-file", "winerror 1455",
                                        "not enough memory", "cannot allocate memory", "too many open files",
                                        "insufficient system resources", "no space left on device",
                                        "failed to map segment"))):
        result.update(problem="The device check ran out of system resources.",
                      fix="Free memory or disk space and try again.", retryable=True)
    else:
        # Only a known loader or build incompatibility justifies remembering
        # CPU. In particular an unknown startup error may disappear next time.
        loader = isinstance(error, (ImportError, OSError)) and (
            getattr(error, "winerror", None) in (126, 127, 193) or any(s in message for s in (
                "dll load failed", "cannot open shared object file", "undefined symbol", "library not loaded",
                "symbol not found", "incompatible architecture", "wrong elf class")))
        if not loader and not any(s in message for s in ("no kernel image is available", "not compiled with")):
            result["retryable"] = True


def _explain(e: Exception) -> tuple[str, str]:
    msg = str(e).lower()
    if isinstance(e, MemoryError) or "out of memory" in msg or type(e).__name__ == "OutOfMemoryError":
        return "The GPU ran out of memory.", "Close other programs that use the GPU, then try again."
    return ("The GPU driver and the installed PyTorch build do not work together.",
            "Run install again; if it still fails, update the GPU driver first. " + PIP_ANY)


def pip_fix(index: str) -> str:
    """The pip command that replaces the installed PyTorch with the build of this index (cu126, ...)."""
    return f"pip install --force-reinstall torch --index-url {WINDEX}{index}"


def _cuda_build(gpus):
    import platform
    from .install_build import ARM64, _cuda

    try:
        return _cuda(list(gpus), [], platform.machine().lower() in ARM64, os_name=_os_name())
    except Exception:                   # noqa: BLE001 - a suggestion only
        return None


def index_for(driver: str, gpus=None) -> str:
    """The CUDA build to reinstall: with the NVIDIA GPUs known (nvidia-smi: install_survey.GPU), the one the installer
    chooses for them and this driver (install_build._cuda: a Pascal GPU on driver 580 gets cu126, not cu132 without
    Pascal code); else the newest build PyTorch publishes that this driver runs (install_build.driver_runs: the full
    version against this OS's floor). "" when none can be named."""
    from .install_build import CUDA_LADDER, PUBLISHED, driver_runs
    if gpus:
        b = _cuda_build(gpus)
        return b.index if b is not None and b.ok and b.index else ""
    return next((i for i in CUDA_LADDER if i in PUBLISHED and driver_runs(driver, i, _os_name())), "")


def _os_name() -> str:
    import platform

    return "windows" if sys.platform == "win32" or "microsoft" in platform.release().lower() else "linux"


def _nvidia_gpus() -> list:
    """The NVIDIA GPUs nvidia-smi lists (name, driver, compute capability), [] without it. Never raises."""
    try:
        from .install_survey import query_nvidia, subprocess_run
        return query_nvidia(subprocess_run)
    except Exception:                       # noqa: BLE001
        return []


TEGRA = {(5, 3), (6, 2), (7, 2), (8, 7)}       # integrated (Jetson) GPUs: a cubin of the same major does not run there


def _arch(a: str):
    """("sm" / "compute", (major, minor), exact) of an entry of torch.cuda.get_arch_list() ("sm_86", "sm_90a",
    "compute_90"); exact: an architecture-specific cubin (suffix a / f) that runs on that capability only. None when
    unreadable."""
    kind, _, num = a.partition("_")
    digits = num.rstrip("af")
    if kind not in ("sm", "compute") or not digits.isdigit() or len(digits) < 2:
        return None
    return kind, (int(digits[:-1]), int(digits[-1])), digits != num


def _runs_on(cap: tuple[int, int], arch_list) -> bool:
    """A PyTorch build with these architectures has code for a GPU of this compute capability: a cubin of the same
    major version and a lower or equal minor one (the exact one on a Tegra GPU or for an a / f cubin), or PTX of a
    lower or equal capability (compiled by the driver) - the rule of PyTorch's own compatibility warning."""
    cap = tuple(cap)
    for a in arch_list:
        e = _arch(a)
        if e is None:
            continue
        kind, c, exact = e
        if kind == "sm" and (c == cap or (not exact and cap not in TEGRA and c[0] == cap[0] and c[1] <= cap[1])):
            return True
        if kind == "compute" and c <= cap:
            return True
    return False


def _image_fix(driver: str, capabilities: list[float | None], os_name: str) -> str:
    """Pick a published image for the GPU and driver. An RTX 5090 on driver 575 needs the main image and a driver upgrade."""
    from .install_build import cuda_supports, driver_floor, driver_runs
    from .selfupdate import IMAGE, IMAGE_ENV

    if IMAGE_ENV not in os.environ:
        return ""
    images = [("cu132", "", "the main Celeris image"), ("cu126", "-cu126", "the Celeris image tagged -cu126")]
    usable = [image for image in images if any(cuda_supports(image[0], cap) for cap in capabilities)]
    if not usable:
        return "Start the container with CELERIS_DEVICE=cpu to use the processor."
    index, suffix, label = next((i for i in usable if driver_runs(driver, i[0], os_name)), usable[-1])
    prefix = ""
    if driver_runs(driver, index, os_name) is not True:
        prefix = f"Use NVIDIA driver {driver_floor(index, os_name)} or newer on the host. "
    return f"{prefix}Pull {label} ({IMAGE}:latest{suffix}) and start it with the same folders mounted."


def arch_problem(name: str, cap: tuple[int, int], arch_list, torch_version: str, cuda: str,
                 driver: str = "") -> tuple[str, str]:
    """(problem, fix) when the installed PyTorch has no code for the GPU (a CUDA 12.6 build on a Blackwell GPU, a CUDA
    13.0 build on a Pascal one), ("", "") when it has or when the build lists no architectures; driver: nvidia-smi's.
    Such a build may still pass the short FFT and matmul (library kernels) and fail on Celeris's own kernels later, so
    this is checked first."""
    import platform
    from .install_build import (ARM64, ARM64_INDEXES, CAP_MAX, CUDA_LABEL, CUDA_LADDER, PUBLISHED, cuda_supports,
                                driver_floor, driver_runs)

    capability = float(f"{cap[0]}.{cap[1]}")
    # CUDA 12.8 can load sm_120 cubins on GB10 but its runtime compiler fails on compute capability 12.1.
    compiler_too_old = cuda == "12.8" and capability > CAP_MAX["cu128"]
    caps = sorted(e[1] for e in map(_arch, arch_list) if e and e[0] == "sm")
    if not compiler_too_old and (not caps or _runs_on(cap, arch_list)):
        return "", ""
    if compiler_too_old:
        problem = (f"This PyTorch ({torch_version}, CUDA {cuda} build) cannot compile kernels for {name} "
                   f"(compute capability {capability}).")
    else:
        lo, hi = caps[0], caps[-1]
        problem = (f"This PyTorch ({torch_version}, CUDA {cuda} build) has no code for the {name} (compute capability "
                   f"{cap[0]}.{cap[1]}); it runs GPUs of compute capability {lo[0]}.{lo[1]} to {hi[0]}.{hi[1]}.")
    os_name = _os_name()
    if fix := _image_fix(driver, [capability], os_name):
        return problem, fix
    arm = os_name == "linux" and platform.machine().lower() in ARM64
    builds = [i for i in CUDA_LADDER if i in PUBLISHED and (not arm or i in ARM64_INDEXES) and cuda_supports(i, capability)]
    if not builds:
        return problem, "Install with --gpu cpu to use the processor."
    index = next((i for i in builds if driver_runs(driver, i, os_name)), "")
    action = "Run install again"
    if not index:
        index = builds[0]
        if driver or capability >= 10:
            action = f"Update the NVIDIA driver to {driver_floor(index, os_name)} or newer, then run install again"
    image = {"cu126": "the Celeris image tagged -cu126", "cu132": "the main Celeris image"}.get(index)
    container = f" In a container, use {image}." if image else ""
    return problem, f"{action} with the {CUDA_LABEL[index]} build.{container} With pip: {pip_fix(index)}"


def _arch_check(torch, dev) -> tuple[str, str]:
    """arch_problem for an NVIDIA device; ("", "") for any other device or when it cannot be read (the workload then
    tests the device)."""
    from . import gpu
    try:
        a = gpu.nvidia_arch(dev)
        if a is None:
            return "", ""
        return arch_problem(a[0], a[1], a[2], torch.__version__, torch.version.cuda or "", _driver())
    except Exception:                       # noqa: BLE001
        return "", ""


EXCLUDE_HOW = ("Leave it out in the dashboard (Project > Compute & storage > This machine: Left out), or start Celeris "
               "with CUDA_VISIBLE_DEVICES naming only the other GPUs.")


def other_gpus_note(caps: list[tuple[str, tuple[int, int]]], arch_list) -> str:
    """caps: (name, compute capability) of every GPU CUDA shows, in its order: which of them this PyTorch build has no
    code for, and how to leave them out ("" when it runs all, or lists no architectures)."""
    if not any(e and e[0] == "sm" for e in map(_arch, arch_list)):
        return ""
    bad = [f"GPU {i} ({name}, compute capability {c[0]}.{c[1]})" for i, (name, c) in enumerate(caps)
           if not _runs_on(c, arch_list)]
    if not bad or len(bad) == len(caps):
        return ""
    return (f"{', '.join(bad)} cannot run this PyTorch build; a job placed on {'it' if len(bad) == 1 else 'them'} "
            f"fails. {EXCLUDE_HOW}")


def _other_gpus(torch) -> str:
    """other_gpus_note for the NVIDIA GPUs this process sees; "" elsewhere or when they cannot be read."""
    from . import gpu
    try:
        d = gpu.nvidia_devices()
        return "" if d is None else other_gpus_note(*d)
    except Exception:                       # noqa: BLE001 - a note only
        return ""


def _no_gpu_asked() -> bool:
    """The processor was asked for: CELERIS_DEVICE=cpu, or CUDA_VISIBLE_DEVICES set to no GPU ("" / "-1")."""
    from . import gpu
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    return gpu._env_kind() == "cpu" or (v is not None and v.strip() in ("", "-1"))


def driver_problem(driver: str, cuda: str | None, gpus=None) -> tuple[str, str]:
    """(problem, fix) when an NVIDIA driver is present (nvidia-smi) and PyTorch, a CUDA build, sees no GPU: the driver
    older than the build needs (install_build.DRIVER_MIN: the main image's CUDA 13.2 build on a cluster's 550 driver),
    or a build the installer does not offer (a pip install from another index: what it needs is not in the table), so
    Celeris would run on the processor; ("", "") otherwise (no driver, a CPU build, a known build the driver runs). The
    fix names the installer and the pip command for the build of this driver and, when given (nvidia-smi's), these
    GPUs (index_for)."""
    from .install_build import DRIVER_MIN, _capability, cuda_supports, driver_floor, driver_runs, driver_version
    if driver_version(driver) is None or not cuda:
        return "", ""
    build = "cu" + cuda.replace(".", "")
    os_name = _os_name()
    need = driver_floor(build, os_name) if build in DRIVER_MIN else None
    if need and driver_runs(driver, build, os_name):
        return "", ""
    if need is None:
        problem = (f"No GPU is in use with the NVIDIA driver {driver} and this PyTorch's CUDA {cuda} build (a build the "
                   "installer does not offer; which driver it needs is not known here).")
    else:
        problem = (f"The NVIDIA driver {driver} is older than this PyTorch's CUDA {cuda} build needs ({need} or newer), "
                   "so no GPU is in use.")
    if fix := _image_fix(driver, [_capability(g) for g in gpus] if gpus else [None], os_name):
        return problem, fix
    recommendation = _cuda_build(gpus) if gpus else None
    index = recommendation.index if recommendation and recommendation.ok else ""
    if not gpus:
        index = index_for(driver)
    suggestion = recommendation.fix + "." if recommendation and recommendation.fix else ""
    pip = (f" With pip: {pip_fix(index)}" if index else
           f" With pip: reinstall PyTorch from {WINDEX}<build>, the build for this driver and GPU (an older driver: "
           "update it first).")
    if need is None:
        return problem, suggestion or "Run install again (it chooses the build for this driver), or update the driver." + pip
    if suggestion:
        return problem, suggestion
    if (DRIVER_MIN[build] >= 580 and driver_runs(driver, "cu126", os_name)
            and (not gpus or any(cuda_supports("cu126", _capability(g)) for g in gpus))):
        fix = ("In a container, use the Celeris image tagged -cu126 (driver 525 or newer, GPUs before Blackwell); "
               "otherwise update the driver, or run install again (it chooses the build for this driver).")
    else:
        fix = "Update the NVIDIA driver, or run install again (it chooses the build for this driver)."
    return problem, fix + pip


def check(device: str | None = None) -> dict:
    """Run a 256^2 complex FFT and a 1024^2 matmul on the device and compare with the CPU. Never raises."""
    r = {"ok": False, "kind": "", "vendor": "", "name": "", "memory_gb": 0.0, "torch": "", "driver": "",
         "seconds": 0.0, "problem": "", "fix": "", "python": "%d.%d.%d" % sys.version_info[:3],
         "python_warning": python_warning(), "gpu_note": "", "compiler_note": ""}
    t0 = time.perf_counter()
    try:
        import torch
        from . import gpu
        r["torch"] = torch.__version__
        dev = device or gpu.default()
        r["kind"] = str(dev).split(":")[0]               # the device actually used (device may differ from gpu.kind())
        cuda_index = None
        if device is None and r["kind"] == "cuda" and not gpu.is_rocm():
            from .installer import cuda_blocked_rule
            blocked = cuda_blocked_rule()
            if blocked is not None:
                visible = gpu.cuda_cards()
                usable = [not blocked([u]) for _, u in visible]
                skipped = [f"GPU {i} ({n})" for i, (n, _) in enumerate(visible) if not usable[i]]
                if skipped:
                    r["gpu_note"] = f"Skipping {', '.join(skipped)} for this PyTorch build."
                if not any(usable):
                    r.update(vendor=gpu.vendor(), name="CUDA", driver=_driver(),
                             problem="None of the visible GPUs can run this install's PyTorch build.",
                             fix="Set CUDA_VISIBLE_DEVICES to a supported GPU, or run install again.",
                             seconds=round(time.perf_counter() - t0, 2))
                    return r
                cuda_index = usable.index(True)
                dev = f"cuda:{cuda_index}"
        if r["kind"] == gpu.kind():
            r["vendor"], r["name"] = gpu.vendor(), gpu.name(cuda_index or 0)
        else:
            r["vendor"] = r["name"] = "CPU" if r["kind"] == "cpu" else r["kind"]
        r["driver"] = _driver()
        try:
            r["memory_gb"] = round(gpu.mem_get_info(dev)[1] / 2 ** 30, 1)
        except Exception:
            pass
        r["problem"], r["fix"] = _arch_check(torch, dev)
        if not r["problem"] and torch_too_old(torch.__version__):
            r["problem"] = (f"PyTorch {torch.__version__} is older than {'.'.join(map(str, MIN_TORCH))}, the oldest "
                            "Celeris supports: its model files (Structor, Denoise, picking) do not load.")
            r["fix"] = ("Run the Celeris installer again, or install PyTorch "
                        f"{'.'.join(map(str, MIN_TORCH))} or newer for this GPU (docs/install.md has the commands)")
        if r["kind"] == "cuda":
            r["gpu_note"] = r["gpu_note"] or _other_gpus(torch)
        if r["kind"] == "cpu" and device is None and not _no_gpu_asked():     # (a GPU the build cannot use)
            r["problem"], r["fix"] = driver_problem(r["driver"], torch.version.cuda, _nvidia_gpus() if r["driver"] else [])
        if r["problem"]:
            r["seconds"] = round(time.perf_counter() - t0, 2)
            return r
        g = torch.Generator().manual_seed(0)
        x = torch.randn(256, 256, dtype=torch.complex64, generator=g)
        a, b = torch.randn(1024, 1024, generator=g), torch.randn(1024, 1024, generator=g)
        try:
            f = _fft_on_device(x.to(dev))
            m = _matmul_on_device(a.to(dev), b.to(dev))
            if cuda_index is not None:
                gpu.synchronize(dev)
            elif str(dev).split(":")[0] != "cpu":
                getattr(torch, str(dev).split(":")[0]).synchronize()
            errs = (_rel(f, torch.fft.fft2(x)), _rel(m, a @ b))
        except Exception as e:
            _device_error(r, e)
            if r["kind"] == "cuda" and not gpu.cuda_works():  # (forced CUDA with an unusable driver)
                old = driver_problem(r["driver"], torch.version.cuda, _nvidia_gpus() if r["driver"] else [])
                if old[0]:
                    r["problem"], r["fix"] = old
        else:
            if max(errs) < TOLERANCE:
                r["ok"] = True
                if r["kind"] in ("cuda", "xpu"):         # (the kernels run on a GPU only)
                    r["compiler_note"] = compiler_check()
            else:
                r["problem"], r["fix"] = WRONG, WRONG_FIX
    except Exception as e:
        _device_error(r, e)
    r["seconds"] = round(time.perf_counter() - t0, 2)
    return r


def compiler_check(run=subprocess.run) -> str:
    """"" when a C compiler builds a small Python extension as Triton builds its kernel launcher (the compiler Triton
    picks, the Python headers of this environment, -shared -fPIC); else what is lost and how to fix it. "" also where
    Triton is not installed (Windows and macOS wheels, a CPU build): nothing is compiled there. Without a working
    compiler every Celeris kernel takes the PyTorch path (gpu.kernel_fallback; the Dockerfile installs gcc, libc6-dev
    and python3.12-dev for it)."""
    import importlib.util
    import sysconfig
    import tempfile
    from .install_survey import NO_COMPILER, c_compiler
    try:
        if importlib.util.find_spec("triton") is None:
            return ""
    except Exception:                                    # noqa: BLE001 - a broken install: the device test says so
        return ""
    cc = c_compiler()
    if not cc:
        return NO_COMPILER
    try:
        return _compile_probe(cc, run, sysconfig, tempfile)
    except Exception:                                    # noqa: BLE001 - no temporary folder, no answer: say nothing
        return ""


def _compile_probe(cc, run, sysconfig, tempfile) -> str:
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "probe.c")
        with open(src, "w", encoding="utf-8") as f:
            f.write("#include <Python.h>\nint celeris_probe(void) { return 0; }\n")
        try:
            p = run([cc, src, "-O1", "-shared", "-fPIC", "-I" + sysconfig.get_paths()["include"], "-o",
                     os.path.join(d, "probe.so")], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            first = str(e)
        else:
            if p.returncode == 0:
                return ""
            first = next((ln.strip() for ln in (p.stderr or p.stdout or "").splitlines() if "error" in ln.lower()),
                         f"exit code {p.returncode}")
    return (f"The C compiler {os.path.basename(cc)} could not build a test file ({first[:160]}), so Celeris's own GPU "
            "kernels run on slower PyTorch code. Install the C library and Python headers (Ubuntu, Debian: sudo apt "
            "install build-essential; Fedora, Rocky, RHEL: sudo dnf install gcc glibc-devel), then run celeris doctor.")


MIN_TORCH = (2, 6)          # pyproject's torch>=2.6: safeload loads model files with safe_globals and named aliases


def torch_too_old(version: str) -> bool:
    """Whether a PyTorch version ("2.5.1+cu124", "2.6.0a0") is below MIN_TORCH; False when it cannot be read."""
    m = re.match(r"(\d+)\.(\d+)", str(version or ""))
    return bool(m) and (int(m.group(1)), int(m.group(2))) < MIN_TORCH


def torch_note() -> str:
    """selfupdate.torch_note for this install: the PyTorch the installer of this code installs, when another one is
    installed in an install the installer made; "" otherwise. Never raises."""
    try:
        from . import selfupdate
        return selfupdate.torch_note({"root": os.path.dirname(os.path.dirname(os.path.abspath(__file__)))})
    except Exception:                       # noqa: BLE001 - a note only
        return ""


def device_label(r: dict) -> str:
    """The device's name with its vendor / backend in brackets, unless the name already names its backend
    ("Apple M5 Pro (Apple MPS)" rather than "... (Apple MPS) (Apple Silicon (MPS))") or the two are the same ("CPU")."""
    name, vendor = str(r.get("name") or ""), str(r.get("vendor") or "")
    if not vendor or vendor == name or name.endswith(")") or vendor in name:
        return name or vendor
    return f"{name} ({vendor})"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="celeris doctor", allow_abbrev=False,
                                     description="Check the device Celeris uses with a short workload.")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)
    r = check()
    r["torch_note"] = torch_note()
    if args.json:
        print(json.dumps(r))
        return 0 if r["ok"] else 1
    print(f"Device: {device_label(r)}, {r['memory_gb']} GB")
    print(f"PyTorch {r['torch']}" + (f", driver {r['driver']}" if r["driver"] else "") + f", Python {r['python']}")
    if r["python_warning"]:
        print("Warning: " + r["python_warning"])
    if r["torch_note"]:
        print(r["torch_note"])
    if r.get("gpu_note"):
        print("Note: " + r["gpu_note"])
    if r.get("compiler_note"):
        print("Warning: " + r["compiler_note"])
    if r["ok"] and r["kind"] == "cpu":       # (CELERIS_DEVICE=cpu, no driver, a container started without --gpus all)
        print(f"The test on the processor passed in {r['seconds']} s. No GPU is in use: Celeris runs on the processor, "
              "which is slow for real data sets.")
    elif r["ok"]:
        print(f"The GPU test passed in {r['seconds']} s.")
    else:
        print(r["problem"])
        print(r["fix"])
    return 0 if r["ok"] else 1
