# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The guided install (`python -m celeris.installer`): the summary screen, the questions, plain messages, the numbered
steps around installer.install_into, the device test, the final message.

Runs before any environment exists: standard library only. Every stop shows one or two plain sentences and the line
naming the install log, which is open from the start (<prefix>/install.log, or a temporary file until the folder is
chosen); tracebacks go to the log, never the screen."""
from __future__ import annotations

import argparse
import dataclasses
import json
import ntpath
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import urllib.parse
from collections.abc import Callable

from . import install_cluster as IC
from . import install_shortcuts
from .install_build import CUDA_LABEL, Build, choose_build, cuda_supports
from .install_survey import NO_COMPILER, URLS, System, free_disk_gb, network_urls, reachable, survey
from . import installer as I
from ._rescue import scrub
from .installer import (LOG, PROBE, _LOG_LINE, InstallError, Runner, StepTimeout, clean_env, dashboard_running,
                        default_prefix, env_python, install_into, read_record, release_version, remove_install, start_deferred_removal,
                        target_state, version_key, write_record)

MEMORY_MIN_GB = 16
MEMORY_OK_GB = 15            # a 16 GB computer reports 15.x GB (memory the firmware / graphics keep)
DOWNLOAD_GB = {"cuda": 3.5, "rocm": 4.5, "xpu": 1.5, "mps": 0.3, "cpu": 0.3}   # the PyTorch build
BASE_GB = 0.3                # Python and Celeris with its packages
# Disk used in the install folder while installing: the environment plus uv's download cache, which on a file system
# without hard links (BeeGFS, NFS, Lustre) is a second copy of it. Measured on a cluster's BeeGFS (the
# folder sampled every 20 s): after the install, before the cache is emptied, CUDA 18 GB (env 5.7, cache 12), CPU 4.1
# GB (env 1.3, cache 2.5); peaks during the install CUDA 17.9, 18.4 and 20.4 GB in three installs, CPU 4.3 GB. ROCm and Intel are
# scaled from their downloads (not measured). The cache is emptied after a passed test (empty_cache): the folder then
# keeps the environment (CUDA 6.0 GB, CPU 1.7 GB).
DISK_GB = {"cuda": 21, "rocm": 27, "xpu": 9, "mps": 5, "cpu": 5}
GPU_DISK_GB, OTHER_DISK_GB = DISK_GB["cuda"], DISK_GB["cpu"]   # (cluster mode, before the build is known)
VENDOR = {"cuda": "NVIDIA", "rocm": "AMD", "xpu": "Intel", "mps": "Apple Silicon", "cpu": "the processor"}
DRIVER_PAGE = {"nvidia": "https://www.nvidia.com/drivers"}
RELEASES = "https://github.com/dzyla/celeris/releases"
WSL_MEMORY_URL = "https://learn.microsoft.com/windows/wsl/wsl-config"
SCHEDULER = {"slurm": "Slurm", "lsf": "LSF", "pbs": "PBS", "sge": "SGE"}
A_SCHEDULER = {"slurm": "A Slurm", "lsf": "An LSF", "pbs": "A PBS", "sge": "An SGE"}
DRY_TORCH = "0.0.0+dryrun"   # the PyTorch version a --dry-run reports
DOCTOR_TIMEOUT_S = 300
SHORTCUT_TIMEOUT_S = 120     # one PowerShell command making or removing a shortcut / PATH entry
PROBE_POLL_S = 10            # cluster: the test job's state is asked this often
PROBE_TIMEOUT_S = 900        # cluster: the test job waits in the queue and runs at most this long, then is cancelled
GPU_FLAG = "--gpu nvidia, --gpu amd or --gpu cpu (the GPUs of the compute nodes)"
POLL_S = 3                   # the PyTorch step measures uv's cache this often
SWITCH_PERCENT = 95          # from here (or when the cache stops growing) the line shows "installing" and a moving mark
OK, WARN = "✓", "!"
_ASCII = {OK: "+", "─": "-"}  # for a console that cannot show them

MESSAGES = {
    "no_internet": "This computer cannot reach {host} ({detail}), where Celeris and its parts are downloaded from. Check the "
                   "internet connection (or ask your IT department whether {host} is blocked), then run install again.",
    "tls_failure": "The secure connection to {host} was cut off while it was being set up ({detail}). The computer "
                   "may be online: this usually comes from a firewall, VPN or security program that inspects HTTPS, "
                   "or from the TLS of the Python the installer runs in. Try another network or switch the VPN off, "
                   "or ask your IT department to allow {host}; on Windows it can help to install the "
                   "truststore package. Then run install again.",
    "timeout": "{host} did not answer in time ({detail}). Check the internet connection (a slow or filtered network "
               "can also cause this), then run install again.",
    "proxy_blocked": "A proxy asks for a login before it passes {host} ({detail}). Set up the proxy for this "
                     "computer (HTTPS_PROXY with the user name and password), or ask your IT department; then run "
                     "install again.",
    "proxy_certificate": "The connection to {host} is intercepted by a proxy or security program, so the downloads "
                         "cannot be checked. Ask your IT department to allow {host}, or run install on another "
                         "network.",
    "disk": "There is not enough free disk space at {where}: Celeris needs about {need} GB and {free} GB is free. Free "
            "some space or choose another folder, then run install again.",
    "driver_old": "{reason} {fix}; the newest driver is on {url}.",
    "driver_missing": "{reason} Install the graphics driver from {url}, then run install again.",
    "gpu_too_old": "{reason} This graphics card is too old for the PyTorch versions Celeris uses. To run Celeris on "
                   "the processor instead (slow), run install again with --gpu cpu.",
    "intel_mac": "This Mac has an Intel processor; Celeris needs a Mac with Apple silicon (M1 or newer), or a Windows "
                 "or Linux computer.",
    "amd_windows": "Celeris cannot use this AMD GPU on Windows and can run on the CPU instead.",
    "folder_other": "The folder {prefix} already holds other files and is not a Celeris install. Choose an empty or "
                    "a new folder.",
    "dashboard_running": "Celeris is still running from this folder. Close the dashboard (and let running jobs finish), "
                         "then run install again. If you cannot find it, restart the computer, then run install again.",
    "folder_in_release": "Choose a folder outside the unpacked release: this folder can be deleted after the "
                         "installation.",
    "folder_unwritable": "Celeris cannot write to {prefix}. Choose another folder, for example {default}.",
    "folder_no_links": "The drive holding {prefix} cannot store symbolic links (file system: {fs}), which the Python "
                       "environment needs. Choose a folder on a drive formatted as APFS or Mac OS Extended (Linux: "
                       "ext4, XFS or Btrfs); your projects and data can stay on this drive.",
    "failed_step": "{step} did not finish because of an unexpected problem. Run install again; it continues where "
                   "it stopped.",
    "unexpected": "The installer stopped because of an unexpected problem.",
    "doctor_timeout": "The GPU test did not finish: restart the computer and run install again.",
    "cpu_timeout": "The CPU test did not finish. Restart the computer and run install again.",
    "fell_back": "PyTorch cannot use the GPU (it fell back to the CPU).",
}
# The device the GPU test must report for a build (ROCm's PyTorch answers to "cuda"), and the likely fix when it
# reports another one (PyTorch could not reach the GPU and used the CPU).
DEVICE_OF = {"cuda": "cuda", "rocm": "cuda", "xpu": "xpu", "mps": "mps", "cpu": "cpu"}
CPU_NOTICE = "Celeris runs on the CPU here, so processing is slow and we recommend a supported GPU."
GPU_VENDOR = {"cuda": "nvidia", "rocm": "amd", "xpu": "intel", "mps": "apple"}


def _fallback_id(build: Build, system: System) -> tuple[str, dict]:
    """Match the failed automatic build on a later install. Keep the original Intel record format."""
    gpu = build.uses[0] if build.uses else None   # Jetson can be identified by L4T alone
    identity = {"arch": gpu.arch if gpu else "", "driver": gpu.driver if gpu else ""}
    if len(build.uses) > 1:
        identity["devices"] = [[g.name, g.arch, g.driver] for g in build.uses]
    if build.kind == "xpu":
        return "xpu_fallback", identity
    if build.kind == "mps":                     # Metal comes with macOS
        identity.update(name=system.cpu, driver=system.os_label)
    elif build.kind == "cuda" and gpu and not system.jetson:
        identity["name"] = gpu.name  # Windows can omit compute capability. Keep older Jetson records valid.
    return "gpu_fallback", dict(identity, vendor=GPU_VENDOR[build.kind], index=build.index)


def fallback_text(build: Build, no_result: bool = False) -> str:
    """Keep retry instructions specific to the build that failed."""
    flag = "--gpu " + GPU_VENDOR[build.kind]
    if build.kind == "xpu":
        flag += " --torch-index xpu"
    detail = ""
    if "HSA_OVERRIDE_GFX_VERSION" in build.env:
        detail = " with HSA_OVERRIDE_GFX_VERSION"
    elif build.index == "jp6-cu129":
        detail = " with the Jetson build for CUDA 12.9"
    what = f"gave no result{detail}" if no_result else f"failed{detail}"
    return (f" The GPU test {what}, so Celeris will install the CPU build of PyTorch. "
            f"To try the GPU again, run install with {flag}.")


FALLBACK_FIX = {"cuda": "Update or reinstall the NVIDIA driver",
                "wsl": "Install (or update) the NVIDIA driver for Windows; WSL uses it",
                "rocm": "Add your account to the render and video groups (ask your administrator) and log in again",
                "xpu": "Install the Intel graphics driver",
                "mps": "Update macOS"}
MESSAGES["no_internet_cluster"] = (MESSAGES["no_internet"] + " On many clusters only some nodes reach the internet: "
                                   "run install on a node that does (ask your cluster's support).")


class _Unknown(dict):
    def __missing__(self, key):          # reporting a failure must never fail on a missing detail
        return "?"


def format_failure(key: str, log: str | None = None, **kw) -> str:
    """MESSAGES[key] filled in, plus the line naming install.log when there is one."""
    text = MESSAGES[key].format_map(_Unknown(kw))
    return f"{text} {_LOG_LINE.format(log)}" if log else text


def licence_lines() -> list[str]:
    """The licence terms (terms.SUMMARY, stdlib only) as console lines of at most 76 columns."""
    from . import terms
    out = []
    for s in terms.SUMMARY:
        out += textwrap.wrap(s, 76, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False)
    return out


def _gb(x: float) -> str:
    return f"{round(x, 1):g}"


def _size(gb: float) -> str:
    return f"{gb / 1024:.1f} TB" if gb >= 1024 else f"{gb:.0f} GB"


class Row(str):
    """A line of the summary screen that keeps its parts (label, value, mark) for the installer's window."""
    parts: tuple[str, str, str] = ("", "", "")


def _row(label: str, value: str, mark: str = "") -> Row:
    row = Row(f"   {label:<12}{value}" if not mark else
              f"   {label:<12}{value.ljust(33) if len(value) < 33 else value + '  '}{mark}")
    row.parts = (label, value, mark)
    return row


def _system_label(system: System) -> str:
    m = system.machine.lower()
    arch = ("Apple Silicon" if system.os == "macos" and m in ("arm64", "aarch64")
            else "64-bit" if system.os == "windows" and m in ("amd64", "x86_64") else system.machine)
    return f"{system.os_label} ({arch})" if arch and "(" not in system.os_label else system.os_label


def _final_path(path: str) -> str:
    """path with its links and junctions resolved (Windows: realpath resolves both through the file's final path,
    with the deepest existing folder for one not made yet); unchanged elsewhere (the caller resolves POSIX paths)."""
    if os.name != "nt":
        return path
    p, rest = path, []
    while not os.path.exists(p) and ntpath.dirname(p) != p:
        p, tail = ntpath.split(p)
        rest.append(tail)
    try:
        real = os.path.realpath(p)
    except OSError:
        return path
    real = real[4:] if real.startswith("\\\\?\\") and not real.startswith("\\\\?\\UNC\\") else real
    return ntpath.join(real, *reversed(rest))


def _disk_place(system: System, prefix: str) -> str:
    """The drive (Windows) or mount point that holds prefix."""
    if system.os == "windows":
        real = _final_path(prefix)                 # (a junction or link: the drive it points into)
        return ntpath.splitdrive(real)[0] or real
    p = os.path.realpath(prefix)                     # (a link such as /scratch -> /mnt/data: the mount it points into)
    while not os.path.exists(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    while not os.path.ismount(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    return p


def unified_nvidia(system: System, g) -> bool:
    """An NVIDIA GPU on 64-bit ARM Linux for which nvidia-smi reports no memory ("[N/A]"): one that shares the
    system's memory (GB10 / DGX Spark)."""
    return (g.vendor == "nvidia" and not g.memory_gb and system.os == "linux"
            and (system.machine or "").lower() in ("aarch64", "arm64"))


def _cuda_mask(env=None) -> list[int] | int | None:
    """CUDA_VISIBLE_DEVICES as the NVIDIA cards it lets Celeris see: their numbers (up to a negative one, where CUDA
    stops), a count when it names them by UUID, None when it is not set."""
    v = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    if v is None:
        return None
    ids = [x for x in v.replace(" ", "").split(",") if x]
    if any(not x.lstrip("-").isdigit() for x in ids):
        return len(ids)
    out = []
    for x in ids:
        if int(x) < 0:
            break
        out.append(int(x))
    return out


def _gpu_rows(system: System, build: Build) -> list[str]:
    if not system.gpus:
        slow = f"{WARN} Celeris will run on the processor (slow)" if build.ok else ""
        return [_row("GPU", "none found", slow)]
    groups: dict[tuple, list] = {}
    nv_pos = {}                                      # (the NVIDIA cards in nvidia-smi's order: CUDA_VISIBLE_DEVICES numbers)
    for k, g in enumerate(system.gpus):
        groups.setdefault((g.vendor, g.name, g.memory_gb, g.driver), []).append(k)
        if g.vendor == "nvidia":
            nv_pos[k] = len(nv_pos)
    mask = _cuda_mask()
    n_nv_groups = sum(1 for key in groups if key[0] == "nvidia")
    rows = []
    for (vendor, name, mem, driver), ks in groups.items():
        members = [system.gpus[k] for k in ks]
        g, n = members[0], len(members)
        seen = None                                  # (how many of them CUDA_VISIBLE_DEVICES lets Celeris use)
        if vendor == "nvidia" and mask is not None:
            if isinstance(mask, list):
                seen = sum(1 for k in ks if nv_pos[k] in mask)
            elif n_nv_groups == 1:
                seen = min(mask, n)
        value = f"{n}x {name}" if n > 1 else name
        if vendor != "apple" and round(mem):
            value += f", {round(mem)} GB" + (" each" if n > 1 else "")
        elif unified_nvidia(system, g):
            value += ", shares the system's memory"
        if g in build.uses:
            mark = f"{OK} {'all will' if n > 1 else 'will'} be used" + (" (Metal)" if build.kind == "mps" else "")
            if seen == 0:
                mark = f"{WARN} not used: CUDA_VISIBLE_DEVICES hides {'them' if n > 1 else 'it'}"
            elif seen is not None and seen < n:
                mark = f"{OK} {seen} of {n} will be used (CUDA_VISIBLE_DEVICES)"
            elif seen is None and vendor == "nvidia" and mask is not None:
                mark = f"{OK} those CUDA_VISIBLE_DEVICES names will be used"
            if g in build.unvalidated:
                mark = f"{WARN} will be tried (not validated by Celeris; tested after the install)"
        elif not build.ok:
            mark = f"{WARN} cannot be used (see below)"
        else:
            why = next((w for u, w in build.unused if u == g), "")
            mark = f"{WARN} not used" + (f": {why}" if why else "")
        rows.append(_row("GPU" if not rows else "", value, mark))
        if vendor == "nvidia" and driver:
            dmark = ""
            if g in build.uses:
                label = CUDA_LABEL.get(build.index or "")
                dmark = f"{OK} supported" + (f" ({label} build)" if label and build.index != "cu132" else "")
            rows.append(_row("", f"driver {driver}", dmark))
    return rows


def kernels_need_compiler(system: System, build: Build | None) -> bool:
    """Whether the build runs Celeris's own GPU kernels through Triton, which compiles a small C launcher with the
    computer's C compiler (Linux with an NVIDIA, AMD or Intel build; the survey looked for one)."""
    return (system.os == "linux" and system.c_compiler is not None and build is not None and build.ok
            and build.kind in ("cuda", "rocm", "xpu"))


def compiler_note(system: System, build: Build | None) -> str:
    """The line after the summary when the GPU kernels would have no C compiler ("" otherwise)."""
    return NO_COMPILER if kernels_need_compiler(system, build) and not system.c_compiler else ""


def summary_lines(system: System, build: Build | None, prefix: str, need_gb: float, free_gb: float,
                  cluster: str | None = None) -> list[str]:
    """The "This computer" screen: what was found, and whether it is enough. cluster: the "Cluster" row of a login
    node (cluster mode), in place of the scheduler and GPU rows (its own GPUs are never what is installed for)."""
    lines = [" This computer", _row("System", _system_label(system))]
    if cluster:
        lines.append(_row("Cluster", cluster))
    elif system.cluster:
        hint = "" if system.gpus else " (add --cluster to install for the compute nodes)"
        lines.append(_row("Scheduler", SCHEDULER.get(system.cluster, system.cluster) + hint))
    lines.append(_row("Processor", f"{system.cpu}, {system.cores} cores" if system.cpu else f"{system.cores} cores"))
    mem = system.memory_gb
    if mem <= 0:
        lines.append(_row("Memory", "not known"))
    elif cluster:                               # the login node's memory says nothing about the jobs' nodes
        lines.append(_row("Memory", f"{round(mem)} GB"))
    else:
        shared = build and (build.kind == "mps" or (build.kind == "cuda" and (bool(system.jetson) or any(
            unified_nvidia(system, g) for g in build.uses))))
        value = f"{round(mem)} GB" + (" (shared with the GPU)" if shared else "")
        mark = (f"{OK} enough ({MEMORY_MIN_GB} GB minimum)" if mem >= MEMORY_OK_GB
                else f"{WARN} less than the {MEMORY_MIN_GB} GB minimum: large data sets may not fit")
        lines.append(_row("Memory", value, mark))
    if system.wsl and system.wsl_memory_gb:
        text = (f"WSL may use {round(system.wsl_memory_gb)} GB (set in Windows' WSL settings); to give it more, see "
                f"{WSL_MEMORY_URL}")
        lines += [_row("", ln) for ln in textwrap.wrap(text, 63, break_long_words=False, break_on_hyphens=False)]
    if not cluster:
        lines += _gpu_rows(system, build)
        if kernels_need_compiler(system, build):
            lines.append(_row("Compiler", os.path.basename(system.c_compiler) if system.c_compiler else "none found",
                              f"{OK} for the GPU kernels" if system.c_compiler else f"{WARN} GPU kernels slower (below)"))
    mark = f"{OK if free_gb >= need_gb else WARN} needs about {_gb(need_gb)} GB"
    lines.append(_row("Disk", f"{_disk_place(system, prefix)}  {_size(free_gb)} free", mark))
    return lines


def _open_terminal():
    """The console itself, also when stdin is a pipe (curl | sh, a batch file)."""
    name = "CONIN$" if os.name == "nt" else "/dev/tty"
    return open(name, encoding="utf-8", errors="replace")


def _terminal_ok() -> bool:
    try:
        with _open_terminal():
            return True
    except OSError:
        return False


def _terminal_line() -> str:
    with _open_terminal() as f:
        line = f.readline()
    if not line:                                # (Ctrl+D, a terminal that is gone: not the same as Enter)
        raise EOFError
    return line


_PAINT = [(re.compile(p, re.M), c) for p, c in (
    (r"✓(?: [^\n]*)?$", "32"), (r"(?<= )! [^\n]*$", "33"),                    # the marks of the summary
    (r"^ (?:Celeris \S+ installer|Celeris uninstall|This computer|Licence|Updates:|Start the dashboard(?: later)?)(?=\n|$)", "1;36"),
    (r"^ ─+$", "2"), (r"(?<=^ )\d+/\d+(?=  )", "36"), (r"\.{4,}(?= )", "2"),    # the rule, the steps' numbers and dots
    (r"(?<= )done *$", "32"), (r"(?<= )(?:did not finish|did not pass|gave no result|not all made) *$", "31"),
    (r"\[(?:Y/n|y/N|Enter[^\]]*)\]", "2"), (r"(?<=^ )Done\.", "1;32"))]


def paint(text: str) -> str:
    """The installer's lines with the terminal's own colours: marks, headings, step numbers."""
    for pattern, colour in _PAINT:
        text = pattern.sub(lambda m, c=colour: f"\x1b[{c}m{m.group(0)}\x1b[0m", text)
    return text


def _colours_ok(out, env=None) -> bool:
    """out is a terminal that shows colours (NO_COLOR and TERM=dumb are respected; Windows: switched on here)."""
    env = os.environ if env is None else env
    try:
        if env.get("NO_COLOR") or env.get("TERM") == "dumb" or not out.isatty():
            return False
        if os.name != "nt":
            return True
        import ctypes
        import msvcrt
        k32, mode = ctypes.windll.kernel32, ctypes.c_ulong()
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(out.fileno()))
        return bool(k32.GetConsoleMode(handle, ctypes.byref(mode))
                    and k32.SetConsoleMode(handle, mode.value | 4))           # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except (AttributeError, OSError, ValueError):
        return False


class Console:
    """What the user sees (plain lines on stdout, numbered steps) and answers (read from the terminal). The installer's
    window (install_page.PageConsole) shows the same as screens: opening, summary, plan, finish and the keywords of ask
    are for it."""

    def __init__(self, interactive: bool, yes: bool, out=None):
        self.interactive, self.yes, self.out = interactive, yes, out
        self._colour: bool | None = None
        self._head, self._open = "", False      # the step being shown; its line not ended yet
        self._live_len, self._live_text = 0, None

    def _write(self, text: str) -> None:
        out = self.out or sys.stdout
        if self._colour is None:
            self._colour = _colours_ok(out)
        try:
            out.write(paint(text) if self._colour else text)
        except UnicodeEncodeError:
            enc = getattr(out, "encoding", None) or "ascii"
            for a, b in _ASCII.items():
                text = text.replace(a, b)
            out.write(text.encode(enc, "replace").decode(enc))
        out.flush()

    def _tty(self) -> bool:
        try:
            return (self.out or sys.stdout).isatty()
        except (AttributeError, ValueError):
            return False

    def _close(self) -> None:
        if self._open:
            self._write("\n")
            self._open = False

    def say(self, text: str = "") -> None:
        self._close()
        self._write(text + "\n")

    def opening(self, title: str) -> None:
        self.say(f" {title}")
        self.say(" " + "─" * 63)

    def summary(self, lines: list, ok: bool = True) -> None:
        """The "This computer" screen. ok False: the install stops after it, so there is nothing to go on to."""
        for ln in lines:
            self.say(ln)
        self.say()

    def plan(self, labels: list[tuple[str, str]]) -> None:
        """The (key, label) of every numbered step that will come."""

    def finish(self, code: int, failed: bool, log: str | None = None, dry: bool = False) -> None:
        """The installer ends with this exit code; failed: it stopped with a message."""

    def ask(self, question: str, default: str, **ui) -> str:
        """The answer (stripped), the default for Enter; with --yes the default without asking. ui: how the window shows
        the question (kind yesno / accept / folder / choice / text, title, text, ok, cancel, options)."""
        if self.yes:
            self.say(f"{question}{default}")
            return default
        if not self.interactive:
            raise InstallError("This installer needs an answer; run it again with --yes to accept the defaults.")
        self._close()
        self._write(question)
        try:
            answer = _terminal_line().strip()
        except EOFError:
            raise InstallError("No answer was given, so the installer stopped. Run install again to go on.") from None
        return answer or default

    def step(self, n: int, total: int, label: str) -> None:
        head = f" {n}/{total}  {label} "
        self._close()
        self._head = head + "." * max(3, 40 - len(head)) + " "
        self._write(self._head)
        self._open = True

    def status(self, text: str) -> None:
        """Rewrites the end of the open step line (on a terminal; a log file gets only the final word)."""
        if self._open and self._tty():
            self._write(f"\r{self._head}{text:<14}")

    def live(self, text: str) -> None:
        """A line whose end changes (the test job's state): rewritten in place on a terminal, else a new line each
        time it changes. The next say() ends it."""
        if self._tty():
            self._write("\r" + text.ljust(self._live_len))
            self._live_len, self._open = len(text), True
        elif text != self._live_text:
            self.say(text)
        self._live_text = text

    def end_live(self) -> None:
        """Ends a live() line (nothing to do when none is open)."""
        self._close()
        self._live_len, self._live_text = 0, None

    def progress(self, percent: float) -> None:
        self.status(f"{int(percent)} %")

    def end(self, word: str = "done") -> None:
        """Ends the step line; when other lines came in between, the step line is written again."""
        if not self._head:
            return
        if not self._open:
            self._write(self._head)
        self._write(f"\r{self._head}{word:<14}\n" if self._tty() else f"{word}\n")
        self._head, self._open = "", False


class DryRunner(Runner):
    """--dry-run: logs and prints each command, runs none; output() answers as an installed PyTorch would."""

    def __init__(self, prefix: str, env: dict, log_path: str, say: Callable[[str], None] = print):
        super().__init__(prefix, env, log_path)
        self.say = say

    def _note(self, cmd: list[str], step: str) -> None:
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        with open(self.log_path, "ab") as log:
            self._header(log, cmd, step)
            log.write(b"(dry run: not run)\n")
        self.say("    dry run: " + (subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd)))

    def run(self, cmd: list[str], step: str, on_line: Callable[[str], None] | None = None) -> int:
        self._note(cmd, step)
        return 0

    def output(self, cmd: list[str], step: str, check: bool = True, timeout: float | None = None) -> str:
        self._note(cmd, step)
        if I._VERSION_CMD in cmd:               # the environment is never made again in a dry run
            return I.PYTHON_VERSION + "\n"
        return DRY_TORCH + "\n"


def _tree_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _progress_text(percent: float, growing: bool, tick: int) -> str:
    """The PyTorch step's line: the percent of the download while uv's cache grows and is below SWITCH_PERCENT, then
    "installing" with a mark that moves every second (it never sits still)."""
    if growing and percent < SWITCH_PERCENT:
        return f"{int(percent)} %"
    return "installing " + "." * (tick % 4)


class _ShownSteps:
    """Passes install_into's commands to the Runner and shows them as numbered steps. The PyTorch step shows its
    progress: the growth of uv's cache (<prefix>/cache) against the build's download size (_progress_text)."""

    def __init__(self, runner, console: Console, prefix: str, build: Build, cluster: bool = False, git: bool = False):
        self.runner, self.console, self.prefix, self.build = runner, console, prefix, build
        test = "Test on this login node" if cluster else "Test on the processor" if build.kind == "cpu" else "GPU test"
        named = ([("git", "Celeris from git")] if git else []) + [
            ("python", "Python 3.12"), ("torch", f"PyTorch for {VENDOR[build.kind]} ({_gb(DOWNLOAD_GB[build.kind])} GB)"),
            ("celeris", "Celeris"), ("test", test), ("shortcuts", "Shortcuts")]
        self.number = {key: i + 1 for i, (key, _) in enumerate(named)}
        self.labels = {i + 1: label for i, (_, label) in enumerate(named)}
        self.of_step = {"Creating the Python environment": self.number["python"],
                        "Installing PyTorch": self.number["torch"], "Installing Celeris": self.number["celeris"]}
        self.shown, self.current = 0, "The installer"
        console.plan(named)

    def show(self, n: int | str) -> None:
        n = self.number[n] if isinstance(n, str) else n
        for k in range(self.shown + 1, n):      # steps install_into had nothing to do for (a repair keeps Python)
            self.console.step(k, len(self.labels), self.labels[k])
            self.console.end("done")
        self.console.step(n, len(self.labels), self.labels[n])
        self.shown = n
        self.current = self.labels[n]

    def _watch_cache(self) -> Callable[[], None]:
        cache, done = os.path.join(self.prefix, "cache"), threading.Event()
        start, size = _tree_size(cache), DOWNLOAD_GB[self.build.kind] * 2**30

        def poll():
            tick, last, percent, growing = 0, start, 0.0, True
            while not done.wait(1.0):
                tick += 1
                if tick % POLL_S == 0:
                    now = _tree_size(cache)
                    growing, last = now > last, now
                    percent = 100.0 * max(0, now - start) / size
                self.console.status(_progress_text(percent, growing, tick))
        t = threading.Thread(target=poll, daemon=True)
        t.start()

        def stop():
            done.set()
            t.join()
        return stop

    def run(self, cmd: list[str], step: str, on_line=None) -> int:
        n = self.of_step.get(step, 0)
        if n <= self.shown:                     # a command inside a step already shown (the licence record)
            return self.runner.run(cmd, step)
        self.show(n)
        stop = self._watch_cache() if n == self.number["torch"] else None
        try:
            try:
                code = self.runner.run(cmd, step)
            finally:
                if stop:
                    stop()
        except BaseException:
            self.console.end("did not finish")
            self.shown = n - 1                  # (a step run again, uv_step after a repair, is shown again)
            raise
        self.console.end("done")
        return code

    def output(self, cmd: list[str], step: str, check: bool = True, timeout: float | None = None) -> str:
        return self.runner.output(cmd, step, check=check, timeout=timeout)


def dashboard_program(prefix: str) -> str:
    """The environment's celeris-web."""
    if os.name == "nt":
        return os.path.join(prefix, "env", "Scripts", "celeris-web.exe")
    return os.path.join(prefix, "env", "bin", "celeris-web")


def _windows_folder(name: str) -> str | None:
    """A Windows special folder of this user ("Desktop", "Programs"), as the shortcuts were made in (it may be
    redirected, to OneDrive for example: asked from Windows, never guessed)."""
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        csidl = {"Desktop": 0x10, "Programs": 0x02}[name]       # CSIDL_DESKTOPDIRECTORY, CSIDL_PROGRAMS
        if ctypes.windll.shell32.SHGetFolderPathW(None, csidl, None, 0, buf) == 0:
            return buf.value
    except (AttributeError, OSError, ValueError):
        pass
    return None


def has_display(system: System, env=None) -> bool:
    """A screen to show the dashboard on: Windows and macOS always; Linux (and WSL) with DISPLAY or WAYLAND_DISPLAY."""
    env = os.environ if env is None else env
    return system.os in ("windows", "macos") or bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


def shortcut_start(made: list[dict], system: System, env=None, which=shutil.which,
                   folder: Callable[[str], str | None] = _windows_folder) -> list[str] | None:
    """The command that starts the dashboard through the Celeris shortcut made, as a double-click does: in a window of
    its own that shows it, closing that window stops it. None when no such shortcut was made or it cannot be started
    from here (then the dashboard is started without a window)."""
    env = os.environ if env is None else env
    wheres = [str(m.get("where") or "") for m in made if m.get("type") == "shortcut"]
    if system.os == "windows":
        for where in ("{Programs}\\Celeris.lnk", "{Desktop}\\Celeris.lnk"):
            base = folder(where[1:where.index("}")]) if where in wheres else None
            lnk = os.path.join(base, "Celeris.lnk") if base else ""
            if lnk and os.path.isfile(lnk):
                return [env.get("ComSpec") or "cmd.exe", "/d", "/c", "start", "", lnk]
        return None
    for where in wheres:
        name = os.path.basename(where)
        if system.os == "macos" and name == "Celeris.command":
            return ["/usr/bin/open", where]
        if system.os == "linux" and name == "celeris.desktop" and has_display(system, env):
            if which("gio"):
                return ["gio", "launch", where]
            if which("gtk-launch"):
                return ["gtk-launch", "celeris"]
    return None


WSL_SHORTCUT = "{Desktop}\\Celeris (WSL).lnk"   # install_shortcuts' Windows desktop shortcut made from WSL
START_TIMEOUT_S = 30         # cmd start / open / gio launch return once the shortcut's program is started


def _start_dashboard(prefix: str, made: list[dict], system: System) -> bool:
    """Start the dashboard (it opens the browser) through the Celeris shortcut when one was made (shortcut_start), so
    it shows a window that stops it when closed; else celeris-web --open detached from this window."""
    kw = dict(env=clean_env(dict(os.environ), prefix), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
              stderr=subprocess.DEVNULL, cwd=os.path.expanduser("~"))
    cmd = shortcut_start(made, system)
    if cmd is not None:
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            done = subprocess.run(cmd, timeout=START_TIMEOUT_S, **({"creationflags": flags} if flags else {}), **kw)
            if done.returncode == 0:
                return True
        except (OSError, subprocess.SubprocessError):
            pass
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kw["start_new_session"] = True
    try:
        subprocess.Popen([dashboard_program(prefix), "--open"], **kw)
        return True
    except OSError:
        return False


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="install", description="Install Celeris, or update / repair an install.")
    p.add_argument("--yes", action="store_true", help="take the default answer to every question")
    p.add_argument("--prefix", help="install folder (default: this user's folder for programs)")
    p.add_argument("--gpu", choices=["nvidia", "amd", "intel", "apple", "cpu"],
                   help="the GPU to install for, instead of the one found (cpu: no GPU)")
    p.add_argument("--torch-index", help="the PyTorch build by name (cu132, cu130, cu128, cu126, cu118, rocm7.1, xpu, cpu, mps)")
    p.add_argument("--window", action="store_true", help="show the installer in a window (a double-click on install.bat or "
                   "install.command does)")
    p.add_argument("--text", action="store_true", help="stay in the terminal")
    p.add_argument("--no-open", action="store_true", help="do not open the dashboard at the end")
    p.add_argument("--cluster", action="store_true", help="install on a cluster's login node")
    p.add_argument("--lane", choices=["here", "remote"], help="cluster: where the dashboard runs")
    p.add_argument("--queue", help="cluster: partition / queue of the GPU probe job")
    p.add_argument("--account", help="cluster: account of the GPU probe job")
    p.add_argument("--uninstall", action="store_true", help="remove the install (never projects or data)")
    p.add_argument("--dry-run", action="store_true", help="show and log the commands, run none of them")
    p.add_argument("--source", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   help="the unpacked release (default: the folder holding this installer)")
    p.add_argument("--uv", default=os.environ.get("UV") or "uv", help="the uv program")
    p.add_argument("--git", nargs="?", const="", metavar="URL",
                   help="install a git clone that the dashboard updates itself (default URL: the origin of the checkout "
                        f"this installer runs from, else {I.DEFAULT_GIT}; https works too)")
    p.add_argument("--branch", help=f"with --git: the branch to follow (default {I.DEFAULT_BRANCH})")
    p.add_argument("--release", action="store_true",
                   help="install this release's files (an install from git is switched back to releases)")
    p.add_argument("--updates", choices=["off", "notify", "allowed"],
                   help="the machine-wide update policy for every account (siteconfig.py, docs/admin-config.md): written "
                        "to the administrator's file when the installer runs as root / an administrator, else the "
                        "command an administrator runs is printed. off: no update check and no update; notify: checks, "
                        "never applies; allowed: each account's own settings decide")
    p.add_argument("--no-auto-update", action="store_true",
                   help="with git: do not turn on automatic updates (the dashboard's Update button still works)")
    return p.parse_args(argv)


def _cpu_asked(args, build: Build) -> bool:
    """Remember an explicit CPU choice across updates, distinct from an automatic CPU fallback."""
    asked = build.kind == "cpu" and (args.gpu == "cpu" or args.torch_index == "cpu"
                                     or build.env.get("CELERIS_DEVICE") == "cpu")
    if asked:
        build.env = {**build.env, "CELERIS_DEVICE": "cpu"}
    return asked


def _automatic_build(system: System) -> Build:
    """One unusable NVIDIA card must not hide a working card of the same or another vendor."""
    build = choose_build(system)
    if build.code not in ("gpu_too_old", "driver_missing", "driver_old"):
        return build
    candidates, skipped = [], []
    for gpu in system.gpus:
        if gpu.vendor == "nvidia":
            single = choose_build(dataclasses.replace(system, gpus=[gpu]))
            if not single.ok:
                skipped.append((gpu, single.reason))
                continue
        candidates.append(gpu)
    other = choose_build(dataclasses.replace(system, gpus=candidates))
    other.unused.extend(skipped)
    if other.kind == "cpu":
        other.reason = f"{build.reason} Celeris can run on the CPU (slow)."
        if build.code in ("driver_old", "driver_missing"):
            other.code, other.fix = build.code, build.fix
    return other


def _cpu_after_gpu_test(system: System, build: Build, why: str) -> Build:
    cpu = choose_build(system, "cpu")
    flag = GPU_VENDOR[build.kind]
    cpu.unused = [(g, why) for g in build.uses] + build.unused
    name = build.uses[0].name if build.uses else VENDOR[build.kind]
    cpu.reason = f"{name}: {why}. To try the GPU again, run install with --gpu {flag}."
    return cpu


def _choose(args, system: System, record: dict | None = None) -> Build:
    """An explicit choice wins. Otherwise remember a failed test only for the same GPUs, driver and build. A dry run's
    record (dry_run) chooses nothing: a dry run leaves no effect on later installs (it is kept only to be read)."""
    if (record or {}).get("dry_run"):
        record = None
    if not args.torch_index and not args.gpu:
        rb = (record or {}).get("build")
        if isinstance(rb, dict) and (rb.get("env") or {}).get("CELERIS_DEVICE") == "cpu":
            # the processor, chosen with --gpu cpu for this install: kept until a flag says otherwise
            cpu = choose_build(system, "cpu")
            cpu.env = {**cpu.env, "CELERIS_DEVICE": "cpu"}
            cpu.reason = "The processor, as chosen for this install with --gpu cpu (use --gpu to choose a GPU)."
            return cpu
        b = _automatic_build(system)
        if not b.ok or b.kind == "cpu":
            return b
        key, identity = _fallback_id(b, system)
        fb = (record or {}).get(key)
        if (isinstance(fb, dict) and fb.get("cpu_installed") is not False and record.get("complete") is not False
                and {k: v for k, v in fb.items() if k != "cpu_installed"} == identity):
            why = "the GPU test failed with this build earlier"
        # Installers predating xpu_fallback did not serialize Build.env. A modern
        # CPU record without a fallback (e.g. a timeout) must retry the GPU.
        elif (b.kind == "xpu" and b.unvalidated and not fb and isinstance(rb, dict)
              and "env" not in rb and rb.get("kind") == "cpu" and record.get("complete")):
            why = "this install uses the CPU build"      # an older installer's choice
        else:
            return b
        return _cpu_after_gpu_test(system, b, why)
    if args.torch_index:
        return choose_build(system, args.torch_index)
    if args.gpu in ("cpu", "apple", "amd", "intel"):
        return choose_build(system, {"cpu": "cpu", "apple": "mps", "amd": "rocm7.1", "intel": "xpu"}[args.gpu])
    if args.gpu == "nvidia":
        nv = [g for g in system.gpus if g.vendor == "nvidia"]
        if not nv:
            return choose_build(system, "cu128")
        nvidia = dataclasses.replace(system, gpus=nv)
        # Retry the same compatible subset as auto. An explicit GPU request
        # still reports the driver error if none of the cards can run.
        selected = _automatic_build(nvidia)
        return selected if selected.kind == "cuda" else choose_build(nvidia)
    return choose_build(system)


def gpus_left_note(build: Build) -> str:
    """The NVIDIA GPUs of this computer the chosen CUDA build cannot run (a GTX 1080 beside an RTX 5090 on the CUDA
    13.0 build): they stay visible to Celeris, so the user is told how to leave them out ("" when there are none)."""
    if build.kind != "cuda":
        return ""
    left = [g.name for g, why in build.unused if g.vendor == "nvidia" and "compute capability" in why]
    if not left:
        return ""
    from .doctor import EXCLUDE_HOW
    return (f"{', '.join(left)} cannot run this build, but Celeris still sees {'it' if len(left) == 1 else 'them'}: "
            f"a job placed on {'it' if len(left) == 1 else 'them'} fails. {EXCLUDE_HOW.replace('Leave it', 'Leave ' + ('it' if len(left) == 1 else 'them'))}")


def _build_failure(build: Build, log: str | None) -> str:
    """The plain message for a build that cannot be installed (by Build.code)."""
    if build.code in MESSAGES:
        return format_failure(build.code, log, reason=build.reason, fix=build.fix, url=DRIVER_PAGE["nvidia"])
    text = f"{build.reason} {build.fix}." if build.fix else build.reason
    return f"{text} {_LOG_LINE.format(log)}" if log else text


def _cpu_reason(build: Build, system: System) -> str:
    if build.code == "amd_windows":
        return format_failure("amd_windows")
    if not system.gpus:
        return ("No graphics card (GPU) that Celeris can use was found: Celeris will run on the processor, which is "
                "slow but fine for trying it out.")
    return build.reason + (f" {build.fix}." if build.fix else "")


def _yes(answer: str) -> bool:
    return answer.strip().lower() in ("", "y", "yes")


def _writable(folder: str) -> bool:
    """The folder exists (made if needed) and takes a file."""
    try:
        os.makedirs(folder, exist_ok=True)
        fd, p = tempfile.mkstemp(prefix=".celeris-", dir=folder)
        os.close(fd)
        os.unlink(p)
        return True
    except OSError:
        return False


def user_path(text: str, source: str | None = None) -> str:
    """A folder typed by the user or given with --prefix / --source, absolute: ~ expanded, a relative path taken from
    the folder install was started in (CELERIS_INSTALL_CWD: install.sh / install.ps1 set it before they move to the
    release folder), else from the home folder; never from the release folder (source): started there (a double-click,
    a terminal opened in the unpacked folder), a relative path is taken from the home folder ("Celeris" -> ~/Celeris)."""
    p = os.path.expanduser(text)
    if not os.path.isabs(p):
        base = os.environ.get("CELERIS_INSTALL_CWD") or ""
        if not base or (source and _inside(base, source)):
            base = os.path.expanduser("~")
        p = os.path.join(base, p)
    return os.path.abspath(p)


def in_release(prefix: str, source: str) -> bool:
    """prefix is in the unpacked release, or holds it (the release folder can be deleted after the install)."""
    return _inside(prefix, source) or _inside(source, prefix)


def _ask_folder(args, console: Console, default: str, log: str | None) -> str:
    """The install folder: --prefix, or the question; a folder in the unpacked release (or holding it), holding other
    files, or one that cannot be written to, is refused (asked again when someone is there to answer)."""
    while True:
        prefix = default if not args.prefix else user_path(args.prefix, args.source)
        if not args.prefix:
            answer = console.ask(f" Install to:  {default}\n              [Enter] to accept, or type another folder: ",
                                 "", kind="folder", title="Where should Celeris go?", folder=default, ok="Use this folder",
                                 text="Celeris and everything it downloads stay in this one folder. Your projects and data "
                                      "are kept elsewhere.")
            if answer:
                prefix = user_path(answer.strip('"\''), args.source)
        if in_release(prefix, args.source):
            msg = format_failure("folder_in_release", log)
        elif target_state(prefix) == "other":
            msg = format_failure("folder_other", log, prefix=prefix)
        elif not _writable(prefix):
            msg = format_failure("folder_unwritable", log, prefix=prefix, default=default)
        elif not os.path.exists(env_python(prefix)) and I.symlinks_work(prefix) is False:
            msg = format_failure("folder_no_links", log, prefix=prefix, fs=I.filesystem(prefix) or "unknown")
        else:
            return prefix
        if args.prefix or console.yes or not console.interactive:
            raise InstallError(msg)
        console.say(" " + msg)


def _check_network(build: Build, console: Console, log: str | None, cluster: bool = False) -> bool:
    """Every download host this build needs is reachable, its certificate not replaced on the way. True when a host was
    reached only with the operating system's certificate store (the plain Python probe failed on TLS / certificates):
    uv then needs UV_SYSTEM_CERTS=1 to use the same store."""
    console.say(" Checking the internet connection ...")
    urls = network_urls(build.index)                # PyTorch: the index of this build, not the CPU one
    detail: dict[str, str] = {}
    via_system: set[str] = set()
    state = reachable(urls, details=detail, via_system=via_system)
    needed = [u for u in urls if "astral.sh" not in u]                    # uv is here already
    offline = "no_internet_cluster" if cluster else "no_internet"
    for bad, key in (("certificate", "proxy_certificate"), ("tls", "tls_failure"), ("timeout", "timeout"),
                     ("offline", offline), ("blocked", "proxy_blocked")):
        for u in needed:
            if state.get(u) == bad:
                raise InstallError(format_failure(key, log, host=urllib.parse.urlsplit(u).hostname or u,
                                                  detail=detail.get(u, "no details")))
    system_store = [u for u in needed if u in via_system]
    for u in system_store:
        console.say(f" Note: Python's own secure connection to {urllib.parse.urlsplit(u).hostname} failed "
                    f"({detail.get(u, 'no details')}); the operating system's certificates work, so uv is told to "
                    "use them (UV_SYSTEM_CERTS=1, UV_NATIVE_TLS=1).")
    return bool(system_store)


def doctor_command(prefix: str) -> list[str]:
    """`celeris doctor --json` with the environment's Python; -I: the installed Celeris, never one in the folder it
    runs in (PYTHONPATH and the current folder are not read)."""
    return [env_python(prefix), "-I", "-m", "celeris.cli", "doctor", "--json"]


def device_check(result: dict, expected: str, fix: str, strict: bool = False) -> dict:
    """Reject a GPU test that ran on another device. Strict CPU checks must also report the CPU."""
    if not result.get("ok") or result.get("kind") == expected or (expected == "cpu" and not strict):
        return result
    if expected == "cpu":
        return {**result, "ok": False, "problem": f"The test ran on {result.get('kind') or 'another device'}, not on the "
                "processor selected for this install.", "fix": "Run install again; if it says this again, send "
                "the log."}
    # A successful calculation on another device says nothing about GPU compatibility.
    return {**result, "ok": False, "retryable": True, "problem": MESSAGES["fell_back"],
            "fix": f"{FALLBACK_FIX.get(fix, FALLBACK_FIX['cuda'])}, then run install again."}


def _fallback_fix(build_kind: str, wsl: bool = False) -> str:
    return "wsl" if build_kind == "cuda" and wsl else build_kind


def _cuda_test_devices(runner: Runner, prefix: str, index: str) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Supported (name, visibility selector, UUID) and incompatible UUIDs in the probe's visible CUDA devices."""
    code = "import json; from celeris.gpu import cuda_install_probe; print(json.dumps(cuda_install_probe()))"
    text = runner.output([env_python(prefix), "-I", "-c", code], "Finding CUDA GPUs for the test",
                         timeout=DOCTOR_TIMEOUT_S)
    found = _last_json(text) or {}
    devices, uuids = found.get("devices"), found.get("uuids")
    # Never run doctor unmasked or publish a partial exclusion list on a failed probe.
    invalid = InstallError("The CUDA test could not identify the visible GPUs. Run install again.")
    if not isinstance(devices, list) or not isinstance(uuids, list) or len(devices) != len(uuids):
        raise invalid
    mask = runner.env.get("CUDA_VISIBLE_DEVICES")
    selectors = list(map(str, range(len(devices)))) if mask is None else mask.split(",")
    if len(selectors) != len(devices) or not all(s.strip() for s in selectors):
        raise invalid
    supported, unsupported = [], []
    seen = set()
    for selector, device, uuid in zip(selectors, devices, uuids):
        uid = uuid.removeprefix("GPU-") if isinstance(uuid, str) else ""
        if not uid or uid != uid.strip() or uid in seen:
            raise invalid
        seen.add(uid)
        match device:
            case [str(name), [major, minor]] if (name.strip() and type(major) is int and major > 0
                                                 and type(minor) is int and 0 <= minor <= 9):
                if cuda_supports(index, float(f"{major}.{minor}")):
                    supported.append((name, selector, uuid))
                else:
                    unsupported.append(uuid)
            case _:
                raise invalid
    if not supported:
        raise InstallError("No visible CUDA GPU can run this build. Check CUDA_VISIBLE_DEVICES and run install again.")
    return supported, unsupported


def _doctor(runner, prefix: str, expected: str, fix: str) -> dict:
    """Check the device in the installed environment, including a CPU chosen automatically."""
    step = "CPU test" if expected == "cpu" else "GPU test"
    try:
        text = runner.output(doctor_command(prefix), step, check=False, timeout=DOCTOR_TIMEOUT_S)
    except StepTimeout:
        return {"ok": False, "problem": MESSAGES["cpu_timeout" if expected == "cpu" else "doctor_timeout"],
                "fix": "", "retryable": True}
    except InstallError as e:
        return {"ok": False, "problem": e.message, "fix": "", "retryable": True}
    result = _last_json(text) or {}
    if not isinstance(result.get("ok"), bool) or (not result["ok"] and not result.get("problem")):
        # The test stops before it reaches the GPU when a package does not import: an incomplete environment, never
        # a reason to install the CPU build (issue 5).
        return env_result(runner, prefix, expected) or {
            "ok": False, "problem": f"The {step} gave no result.", "fix": "Run install again.", "retryable": True,
            "no_result": True}
    return device_check(result, expected, fix, strict=True)


def env_result(runner, prefix: str, expected: str) -> dict | None:
    """The device test's answer when it stopped on a module missing from a broken package of the install
    (installer.EnvCheck.cli_owner): no device was tested. None otherwise, also when the check gave no answer (logged):
    a loader error, a crash or a GPU problem keep the device test's own answer."""
    found = I.check_environment(prefix, runner)
    if found is None:
        I.log_note(runner, "The environment check gave no answer; the device test's own answer stands.")
        return None
    if found.cli_owner() is None:
        return None
    return {"ok": False, "env_incomplete": True, "retryable": True,
            "problem": f"The Python environment is incomplete: {found.summary()}. The "
                       f"{'processor' if expected == 'cpu' else 'GPU'} was not tested.",
            "fix": I.delete_env_advice(prefix)}


def _last_json(text: str) -> dict | None:
    """The last line of text that is a JSON object (doctor --json's result)."""
    for ln in reversed(text.splitlines()):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict):
            return r
    return None


def _existing_install_step(prefix: str, rec: dict | None, version: str, console: Console,
                           git: dict | None = None) -> str:
    """What to do with the install already in prefix: "fresh" (none, only a dry run, or a first install that did not
    finish: the record says started), "repair" (the same version),
    "upgrade" (this source is newer), "git" (an install from git: updated from, or switched to, the repository).
    Raises InstallError while Celeris runs from the folder. Returns "stop" for a newer Celeris in the folder when the
    question is answered No (the default, also with --yes)."""
    if rec is None or rec.get("dry_run"):
        return "fresh"
    if dashboard_running(prefix):
        raise InstallError(format_failure("dashboard_running", os.path.join(prefix, LOG)))
    if rec.get("started"):
        console.say(" An installation in this folder did not finish: it will be completed.")
        return "fresh"
    old = str(rec.get("version") or "")
    name = f"Celeris {old}" if old else "Celeris"
    where = f"{git['shown']} (branch {git['branch']})" if git else ""
    if git and rec.get("source") == "git":
        console.say(f" Celeris from git is installed here: it will be updated from {where}. Your projects and settings "
                    "are kept.")
        return "git"
    if git:
        console.say(f" {name} is installed here: it will be switched to updates from git, {where}. Your projects and "
                    "settings are kept.")
        return "git"
    if rec.get("source") == "git":
        console.say(f" Celeris from git is installed here: it will be replaced by release {version}, and updates then "
                    "come from releases. Your projects and settings are kept.")
        return "upgrade"
    if old == version:
        console.say(f" Celeris {version} is installed here: it will be repaired.")
        return "repair"
    if old and version_key(old) > version_key(version):
        if not _yes(console.ask(f" This folder has a newer Celeris ({old}). Replace it with {version}? [y/N] ", "n",
                                kind="yesno", title=f"This folder has a newer Celeris ({old})", ok=f"Replace it with {version}",
                                cancel="Keep the newer one", text="Your projects and settings are kept either way.")):
            console.say(" Nothing was changed.")
            return "stop"
        console.say(f" {name} is installed here: it will be replaced by {version}. Your projects and settings are kept.")
        return "upgrade"
    console.say(f" {name} is installed here: it will be upgraded to {version}. Your projects and settings are kept.")
    return "upgrade"


GIT_NOTE = ("A private repository is read with this computer's ssh key (git@... addresses; the key must be added to an "
            "account that may read the repository) or a git credential helper (https addresses). Nothing is stored by "
            "the installer.")


def _git_program() -> str | None:
    return shutil.which("git")


def new_install(prefix: str, rec: dict | None) -> bool:
    """Nothing is installed in prefix yet: no record (or a dry run's), no <prefix>/app and no app.old (a backup an
    interrupted swap left, put back by recover_swap). A damaged or stale record over an app is never a new install.
    Only a new install falls back to the files of this folder when git cannot be used."""
    if rec is not None and not rec.get("dry_run"):
        return False
    return not any(os.path.lexists(os.path.join(prefix, d)) for d in ("app", "app.old"))


def _from_this_folder(args, console: Console, log: str | None, why: str, retry: bool = True) -> None:
    """A new install whose repository cannot be used (the update policy, git missing, the server not reachable, no
    such branch, a failed clone): the files of the folder the installer runs from are installed, as a release is, and
    updates then come from releases. Returns None (the release source); a dry run copies nothing (args.from_folder)."""
    args.from_folder = True
    will = "would be" if args.dry_run else "will be"
    console.say(f" {why} Celeris {will} installed from this folder ({args.source}) instead; updates then come from "
                "releases." + (" Run install again with --git when the repository can be reached to follow it from git."
                               if retry else ""))
    _append_log(log, f"updates: repository not used ({why}); installed from {args.source}")
    return None


RELEASE_HINT = "To install the files of this folder instead, run install again with --release."


def _offer_this_folder(args, console: Console, log: str | None, why: str) -> bool:
    """An install from git whose repository cannot be used (no such branch, the server not reachable, git missing),
    run in the window or a terminal: the question whether to install the files of the folder the installer runs from
    instead, as --release does (updates then come from releases; a clone with local changes or commits is still not
    replaced). Never asked with --yes or without someone to answer: a server down for a moment never turns an install
    that follows git into a copy by itself. True when the answer is yes."""
    if console.yes or not console.interactive:
        return False
    if not _yes(console.ask(f" {why} Install the files of this folder ({args.source}) instead? Updates then come from "
                            "releases. [y/N] ", "n", kind="yesno", title="Install this folder's files instead?",
                            ok="Install this folder", cancel="Stop",
                            text=f"{why} The files of this folder ({args.source}) can be installed instead; updates "
                                 "then come from releases. Your projects and settings are kept.")):
        return False
    args.release = True
    console.say(f" Celeris will be installed from this folder ({args.source}); updates then come from releases.")
    _append_log(log, f"updates: repository not used ({why}); this folder chosen instead: {args.source}")
    return True


def _updates_step(args, console: Console, rec: dict | None, log: str | None, new: bool = False) -> dict | None:
    """Where updates come from: None = releases (this release's files are copied), or {url, branch, shown, auto} = a
    git clone the dashboard updates itself. --git / --release decide; else an install from git stays one; else the
    question when git is on the PATH, the update policy is not off and someone answers (--yes: releases). The
    repository is checked (git ls-remote, no prompts) before anything is cloned. new (new_install): when git cannot be
    used, this folder's files are installed instead; an existing install stops with the reason."""
    was = rec if rec and rec.get("source") == "git" and not rec.get("dry_run") else None
    if args.release and args.git is not None:
        raise InstallError("--git and --release cannot be used together.")
    if args.release:
        return None
    policy = getattr(args, "policy_level", "allowed")
    if was and policy != "allowed":
        from . import siteconfig       # (an existing install from git is updated from its repository only by an administrator)
        if not siteconfig.can_write_system():
            raise InstallError(f"{siteconfig.update_policy()['text']} This installation is updated from its repository, which "
                               "is the administrator's step here: run the installer as an administrator, or with --release "
                               "to install this release's files.")
    has_git = bool(_git_program())
    url = args.git or (was or {}).get("url") or ""
    branch = args.branch or (was or {}).get("branch") or I.DEFAULT_BRANCH
    if args.git is None and not was:
        if not has_git or console.yes or not console.interactive or policy == "off":
            return None                 # (updates: off reads no repository: "From git" is not offered)
        answer = console.ask(" Updates:\n   1  from releases (download a newer release and run install again)\n"
                             "   2  from git (the dashboard updates itself from the repository)\n"
                             " Choose 1 or 2 [Enter = 1]: ", "1", kind="choice", title="How should Celeris be updated?", ok="Continue",
                             options=[{"value": "1", "label": "From releases",
                                       "text": "Download a newer release when you want one, and run install again."},
                                      {"value": "2", "label": "From git",
                                       "text": "The dashboard updates itself from the repository. For people who follow the "
                                               "development."}])
        if answer.strip() != "2":
            return None
        console.say(" " + GIT_NOTE)
        default = I.default_git_url(args.source)
        url = console.ask(f" Repository [Enter = {default}]: ", default, kind="text", title="Which repository?",
                          ok="Continue").strip('"\'')
        branch = args.branch or console.ask(f" Branch [Enter = {I.DEFAULT_BRANCH}]: ", I.DEFAULT_BRANCH, kind="text",
                                            title="Which branch?", ok="Continue")
    elif policy == "off" and not was:
        from . import siteconfig
        why = siteconfig.update_policy()["text"] + " No repository is read on this computer."
        if new:
            return _from_this_folder(args, console, log, why, retry=False)
        raise InstallError(f"{why} {RELEASE_HINT}")
    elif not has_git:
        if new:
            return _from_this_folder(args, console, log, "git is not installed on this computer (or not on the PATH).")
        if _offer_this_folder(args, console, log, "git is not installed on this computer (or not on the PATH)."):
            return None
        raise InstallError("git is not installed on this computer (or not on the PATH). Install git, or run install "
                           "again with --release to install from this release's files.")
    url = url or I.default_git_url(args.source)
    bad = I.url_problem(url)
    if bad:
        raise InstallError(bad)
    from .selfupdate import clean_url
    shown = clean_url(url)
    console.say(f" Checking the repository {shown} (branch {branch}) ...")
    try:
        I.check_repository(url, branch, log)
    except InstallError as e:
        if new:                         # a new install: the files of this folder are installed instead
            return _from_this_folder(args, console, log, e.message)
        if was and _offer_this_folder(args, console, log, e.message):   # (asked: the window cannot pass --release)
            return None
        msg = e.message if args.git is not None or was else f"{e.message} {GIT_NOTE}"
        raise InstallError(f"{msg} {RELEASE_HINT}") from None     # (also an install from git: the way out is named)
    if args.no_auto_update or policy != "allowed":
        auto = False if args.no_auto_update else None     # (the administrator's policy decides: nothing to ask)
    elif was and console.yes:
        auto = None                             # a repair with --yes keeps the setting the user has
    else:
        auto = _yes(console.ask(" Install updates by itself when the dashboard is idle (no job running)? [Y/n] ", "y",
                                kind="yesno", title="Install updates by itself?", ok="Update by itself", cancel="Ask me each time",
                                text="New versions are installed only while the dashboard is idle and no job runs."))
    return dict(url=url, branch=branch, shown=shown, auto=auto)


def _policy_step(args, console: Console, log: str | None) -> str:
    """The machine-wide update policy (siteconfig.py): --updates, or - in the window or a terminal, run with the rights to
    write the administrator's file - the question. Written when this process may (root / an administrator); else the
    one command an administrator runs is shown. Returns the update policy in effect now (off / notify / allowed)."""
    from . import siteconfig
    want = args.updates
    can = siteconfig.can_write_system()
    if want is None and can and console.interactive and not console.yes:
        now = siteconfig.update_policy()["level"]
        answer = console.ask(" Updates on this computer (for every account):\n   1  keep as it is (" + now + ")\n"
                             "   2  off: no update check, no update\n   3  notify: show a new version, never apply it\n"
                             "   4  allowed: each account decides\n Choose 1-4 [Enter = 1]: ", "1", kind="choice",
                             title="Updates on this computer", ok="Continue",
                             options=[{"value": "1", "label": f"Keep as it is ({now})",
                                       "text": "The administrator's file is not changed."},
                                      {"value": "2", "label": "Off", "text": "Celeris never contacts the update source and "
                                       "never updates itself; IT updates it by hand."},
                                      {"value": "3", "label": "Notify", "text": "Celeris says when a new version exists but "
                                       "never installs it."},
                                      {"value": "4", "label": "Allowed", "text": "Each account's own update settings decide."}])
        want = {"2": "off", "3": "notify", "4": "allowed"}.get(answer.strip())
    if want is None:
        return siteconfig.update_policy()["level"]
    if args.dry_run:
        console.say(f" Dry run. The installer would set the update policy for every account on this computer to {want}.")
        return siteconfig.update_policy()["level"]
    if can:
        try:
            where = siteconfig.write_updates(want)
        except (OSError, ValueError) as e:
            raise InstallError(f"The update policy could not be written to {siteconfig.system_path()}: {e}") from None
        _append_log(log, f"update policy: updates: {want} written to {where}")
        console.say(f" Update policy for every account on this computer: {want} (in {where}).")
    else:
        console.say(f" The update policy ({want}) is set by an administrator for every account on this computer. This "
                    "installer does not have the rights to write it; an administrator runs:\n   "
                    + siteconfig.admin_command(want) + f"\n (or writes the line  updates: {want}  into {siteconfig.system_path()})")
    return siteconfig.update_policy()["level"]


def _python_note(prefix: str, runner, console: Console) -> None:
    """Says so when the environment in prefix has another Python than the one Celeris needs (install_into makes it
    again)."""
    v = I.env_python_version(prefix, runner)
    if v is None or v == I.PYTHON_VERSION:
        return
    have = f"Python {v}" if v else "a Python that does not start"
    console.say(f" The Python environment in this folder has {have}; Celeris needs Python {I.PYTHON_VERSION}, so the "
                "environment will be made again with Python 3.12 and its packages installed again. Projects and settings "
                "are kept.")


def _git_step(steps, console: Console, prefix: str, git: dict, log: str | None, dry: bool,
              rollback: dict | None, fallback: Callable[[str], None] | None = None, hint: str = "") -> dict | None:
    """<prefix>/app from git (installer.git_app), as the first numbered step; a dry run only shows the command.
    fallback (a new install): a failed clone is told to it and None returned (this folder's files are installed);
    else the failure is raised, with hint added (RELEASE_HINT over a release install)."""
    steps.show("git")
    if dry:
        console.say("    dry run: git clone --branch " + git["branch"] + " -- " + git["shown"] + " "
                    + os.path.join(prefix, "app") + "   (or git fetch + merge --ff-only in an existing clone)")
        console.end("skipped (dry run)")
        return dict(commit="", how="dry_run")

    def remember(before, after):
        rollback["git"] = (git["branch"], before, after)

    try:                                        # (install_into marks the record incomplete next)
        res = I.git_app(prefix, git["url"], git["branch"], log, report=console.say,
                        before_merge=remember if rollback is not None else None)
    except InstallError as e:
        if fallback is None:
            console.end("did not finish")
            if hint:
                raise InstallError(f"{e.message} {hint}") from None
            raise
        console.end("not used")
        fallback(e.message)
        return None
    except BaseException:
        console.end("did not finish")
        raise
    console.end({"cloned": "done", "updated": f"updated ({res['behind']} new)", "up_to_date": "up to date"}[res["how"]])
    return res


def _append_log(log: str | None, text: str) -> None:
    if not log:
        return
    try:
        with open(log, "a", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")
    except OSError:
        pass


def _command_runner(log: str | None) -> Callable[[list[str]], int]:
    """run(cmd) -> exit code for install_shortcuts: the command (a PowerShell script as text) and its output go to
    the log; a command that cannot start or runs too long gives -1."""
    def run(cmd: list[str]) -> int:
        script = install_shortcuts.script_of(cmd)
        shown = f"{cmd[0]} -EncodedCommand with the script:\n{script}" if script else " ".join(cmd)
        try:
            done = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  timeout=SHORTCUT_TIMEOUT_S)
            code, out = done.returncode, done.stdout.decode("utf-8", "replace")
        except (OSError, subprocess.TimeoutExpired) as e:
            code, out = -1, f"{e}\n"
        _append_log(log, f"$ {shown}\n{out}[exit {code}]")
        return code
    return run


def _home(system: System) -> str:
    return os.environ.get("USERPROFILE" if system.os == "windows" else "HOME") or os.path.expanduser("~")


def _shortcuts_step(prefix: str, system: System, rec: dict,
                    cluster: bool = False) -> tuple[list[dict], list[tuple[str, str]]]:
    """Shortcuts, PATH entries, the Windows Settings entry: made, merged into the record's `made` (no duplicates)
    and the record written. Returns (made now, [(what, detail)] not made: logged, never fatal). cluster: cluster mode
    (no menu entries)."""
    log = os.path.join(prefix, LOG)
    failed: list[tuple[str, str]] = []
    try:
        made = install_shortcuts.make(prefix, system, _home(system), _command_runner(log),
                                      version=rec.get("version", ""), failed=failed, cluster=cluster)
    except Exception:                           # noqa: BLE001 - a shortcut is never worth a failed install
        _append_log(log, traceback.format_exc())
        made, failed = [], failed + [("the shortcuts", "unexpected error (traceback above)")]
    merged = list(rec.get("made") or [])
    merged += [m for m in made if m not in merged]
    rec["made"] = merged
    write_record(prefix, rec)
    for what, detail in failed:
        _append_log(log, f"not made: {what}: {detail}")
    return made, failed


def _unsearched_link_folder(made: list[dict], path: str | None = None) -> str | None:
    """The folder the commands were linked into when this login's PATH does not search it, else None."""
    path = os.environ.get("PATH", "") if path is None else path
    dirs = {os.path.dirname(m["where"]) for m in made if m.get("type") == "link"}
    search = {os.path.normpath(p) for p in path.split(os.pathsep) if p}
    missing = sorted(d for d in dirs if os.path.normpath(d) not in search)
    return missing[0] if missing else None


def path_note(made: list[dict], path: str | None = None) -> str | None:
    """When the commands were linked into a folder this login's PATH does not search but the login profile adds
    (~/.local/bin made just now: Debian's / Ubuntu's ~/.profile adds it when it exists), how to run them until then."""
    d = _unsearched_link_folder(made, path)
    if d is None:
        return None
    return (f" The commands celeris and celeris-web are in {d}, which this login does not search yet: "
            "after the next login they work by name; until then type them with their full path, as below.")


PROFILE_MARK = "# Added by the Celeris installer: the celeris commands"


def login_profile(home: str, shell: str | None = None, system_os: str = "") -> str | None:
    """The login profile a new login shell reads for this user's shell: zsh (macOS's default) .zprofile in $ZDOTDIR
    (else home); bash the first of ~/.bash_profile, ~/.bash_login, ~/.profile that exists (bash reads only that one),
    else ~/.profile; sh / dash / ksh ~/.profile; None for other shells (fish, csh: their own syntax, said instead)."""
    name = _shell_name(shell, system_os)
    if name == "zsh":
        return os.path.join(os.environ.get("ZDOTDIR") or home, ".zprofile")
    if name == "bash":
        for f in (".bash_profile", ".bash_login", ".profile"):
            if os.path.isfile(os.path.join(home, f)):
                return os.path.join(home, f)
        return os.path.join(home, ".profile")
    if name in ("sh", "dash", "ksh"):
        return os.path.join(home, ".profile")
    return None


def _shell_name(shell: str | None, system_os: str = "") -> str:
    name = os.path.basename(shell if shell is not None else os.environ.get("SHELL", ""))
    return name or ("zsh" if system_os == "macos" else "")


def _sh_quote_dir(d: str, home: str) -> str:
    """d for a double-quoted POSIX shell word: $HOME/... for a folder in home, else with the double quote, backslash,
    dollar and backquote escaped."""
    try:
        rel = os.path.relpath(d, home) if os.path.isabs(d) and os.path.isabs(home) else ""
    except ValueError:                           # (another drive)
        rel = ""
    if rel and not rel.startswith(".."):
        return "$HOME/" + rel.replace("\\", "/")
    return "".join("\\" + c if c in '"\\$`' else c for c in d)


def _profile_mentions(data: bytes, d: str) -> bool:
    """Whether an uncommented line of a profile names the folder (as itself, $HOME/.local/bin or ~/.local/bin)."""
    keys = [os.fsencode(d), b"$HOME/.local/bin", b"${HOME}/.local/bin", b"~/.local/bin"]
    return any(any(k in ln for k in keys) for ln in data.splitlines() if not ln.lstrip().startswith(b"#"))


def path_step(console, args, system: System, made: list[dict], home: str | None = None,
              path: str | None = None, shell: str | None = None) -> tuple[str | None, dict | None]:
    """The link folder (~/.local/bin) on new login shells' PATH: nothing when this login searches it; a note when the
    login profile already adds it (an uncommented line); else, with the user's yes (or --yes), a block appended to
    that profile - a made item "profile" with the file and the exact block, which the uninstall takes out byte for
    byte; else the full path and what to add by hand, in the shell's own syntax (fish, csh). (macOS's zsh never adds
    ~/.local/bin by itself: "after the next login" was not true there.)"""
    d = _unsearched_link_folder(made, path)
    if d is None:
        return None, None
    home = _home(system) if home is None else home
    name = _shell_name(shell, system.os)
    profile = login_profile(home, shell, system.os)
    line = f'export PATH="{_sh_quote_dir(d, home)}:$PATH"'
    try:
        with open(profile, "rb") as f:
            data = f.read()
    except (OSError, TypeError):
        data = b""
    if profile and _profile_mentions(data, d):
        return path_note(made, path), None
    full = os.path.join(d, "celeris")
    if name == "fish":
        how = f"or run once: fish_add_path {shlex.quote(d)}"
    elif name in ("csh", "tcsh"):
        how = f"or add this line to ~/.cshrc (or ~/.tcshrc): set path = ({shlex.quote(d)} $path)"
    else:
        how = f"or add this line to your shell's login profile: {line}"
    by_hand = (f" The commands celeris and celeris-web are in {d}, which this terminal does not search. Type them with "
               f"their full path ({full}), {how}")
    if profile is None:
        return by_hand, None
    question = f" Add {d} to the PATH in {profile}, so that celeris works by name? [Y/n] "
    if args.yes:
        console.say(question + "y")
        ok = True
    elif not console.interactive:
        ok = False
    else:
        ok = _yes(console.ask(question, "y", kind="yesno", title="Commands by name", ok="Add it", cancel="Leave it"))
    if not ok:
        return by_hand, None
    block = ("\n" if data and not data.endswith(b"\n") else "") + f"\n{PROFILE_MARK}\n{line}\n"
    try:
        os.makedirs(os.path.dirname(profile), exist_ok=True)
        with open(profile, "ab") as f:            # (appended: nothing already in the file is rewritten)
            f.write(block.encode("utf-8", "surrogateescape"))
    except OSError as e:
        return by_hand + f" ({profile} could not be changed: {e.strerror or e})", None
    when = ("in new terminal windows" if system.os == "macos"
            else "after you log in again")
    return (f" {d} was added to the PATH in {profile}: celeris and celeris-web work by name {when} (or run in this "
            f"terminal: {line})."), {"type": "profile", "where": profile, "block": block}

def _start_hint(made: list[dict]) -> str | None:
    """How to start Celeris from the shortcut made, if one was (the desktop first)."""
    for m in sorted(made, key=lambda m: m["where"] != "{Desktop}\\Celeris.lnk"):
        w = m["where"]
        if w == "{Desktop}\\Celeris.lnk":
            return 'double-click "Celeris" on the desktop'
        if w == "{Programs}\\Celeris.lnk":
            return 'choose "Celeris" in the Start menu'
        if w == "{Desktop}\\Celeris (WSL).lnk":
            return 'double-click "Celeris (WSL)" on the Windows desktop'
        if w.endswith("Celeris.command"):
            return 'open "Celeris" in the Applications folder of your home folder'
        if w.endswith("celeris.desktop"):
            return 'choose "Celeris" in the applications menu'
    return None


def _inside(path: str, prefix: str) -> bool:
    """path is prefix or a folder in it."""
    path, prefix = (os.path.join(os.path.normcase(os.path.abspath(p)), "") for p in (path, prefix))
    return path.startswith(prefix)


def empty_cache(runner, prefix: str, uv: str) -> None:
    """uv's download cache (<prefix>/cache) emptied after a passed test. On a file system without hard links it is a
    second copy of the environment (BeeGFS: 12 of a CUDA install's 18 GB); on one with them it shares the
    files' blocks and emptying it frees the downloaded wheels. A later install or repair downloads what it needs again.
    A failure is logged only: the install has passed."""
    cache = os.path.join(prefix, "cache")
    if not os.path.isdir(cache) or os.path.islink(cache):
        return                                          # (a link to a cache of its own elsewhere: left alone)
    try:
        runner.run([uv, "cache", "clean", I.NO_CONFIG], "Emptying the download cache")
    except InstallError as e:
        I.log_note(runner, f"The download cache was not emptied: {e.message}")


def _bootstrap_note(args) -> str:
    """For the dry run's last line: the launcher's own downloads (uv and Python, before the installer started), which a
    dry run keeps ("" when there are none)."""
    src = getattr(args, "source", None)
    boot = os.path.join(src, ".celeris-bootstrap") if src else None
    if not boot or not os.path.isdir(boot):
        return ""
    return f" The launcher's own helpers (uv and Python) are in {boot}; remove that folder if you do not install."


def kept_after_uninstall(args) -> list[str]:
    """What the uninstall leaves on purpose, and where: the user's Celeris folder (project list, clusters, presets)
    and the installer's own download cache beside the unpacked installer (.celeris-bootstrap: uv and Python)."""
    out = []        # (userprojects.config_dir's folder, not made here)
    cfg = os.path.expanduser(os.environ.get("CELERIS_CONFIG_DIR") or os.path.join("~", ".config", "celeris"))
    if os.path.isdir(cfg):
        out.append(f" Kept: your Celeris settings (the project list, clusters, presets) in {cfg}; remove that folder to "
                   "forget them.")
    src = getattr(args, "source", None)
    boot = os.path.join(src, ".celeris-bootstrap") if src else None
    if boot and os.path.isdir(boot):
        out.append(f" Kept: the installer's downloads (uv and Python) in {boot}; remove it, or the unpacked installer "
                   "folder, when you no longer need them.")
    return out


def _uninstall(args, console: Console, state: dict) -> int:
    """--uninstall: what install.json lists as made (shortcuts, PATH entries, the Settings entry), then the installer's
    files and the folder. Projects, data and settings (~/.config/celeris) are never touched; files in the folder the
    installer did not make are kept (and the folder with them)."""
    host = System(_host_os(), "", "", False, None, "", 1, 0.0, None)     # only the OS is read here
    prefix = user_path(args.prefix, args.source) if args.prefix else default_prefix(host)
    console.say(" Celeris uninstall")
    console.say(" " + "─" * 63)
    rec = read_record(prefix)
    if rec is None:
        console.say(f" There is no Celeris install in {prefix} (no install.json there), so nothing was removed.")
        return 1
    if getattr(args, "dry_run", False):
        console.say(f" Dry run: Celeris would be removed from {prefix}. Nothing was changed.")
        return 0
    state["log"] = os.path.join(prefix, LOG)
    _note(state, f"\n=== Celeris uninstall ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===")
    if dashboard_running(prefix):
        raise InstallError(format_failure("dashboard_running", state["log"]))
    question = f" Remove Celeris from {prefix}? Your projects and data are not touched. [y/N] "
    if args.yes:
        console.say(question + "y")
    elif not console.interactive:
        console.say(" Nothing was removed: run the uninstall from a terminal, or with --yes to remove Celeris without "
                    "asking.")
        return 1
    elif console.ask(question, "n").lower() not in ("y", "yes"):
        console.say(" Nothing was removed.")
        return 1
    if os.name == "nt" and _inside(os.getcwd(), prefix):
        os.chdir(_home(host))                   # Windows cannot remove a folder that is in use
    failed: list[tuple[str, str]] = []
    install_shortcuts.remove(rec.get("made") or [], _command_runner(state["log"]), host, prefix, failed=failed)
    for where, detail in failed:                # where: in plain words (install_shortcuts.describe)
        _note(state, f"not removed: {where}: {detail}")
        console.say(f" {where[:1].upper()}{where[1:]} could not be removed; remove it yourself."
                    + (f" {detail}" if "remove these lines yourself" in detail else ""))
    state["log"] = None                         # the log goes with the folder
    kept, left = remove_install(prefix, report=console.say)
    if left and host.os == "windows" and start_deferred_removal(prefix, left):
        left = []                               # the running python.exe and the rest go a few seconds after exit
    elif left:
        raise InstallError(f"Some of Celeris' files in {prefix} could not be removed ({', '.join(left)}). Close "
                           "Celeris (the dashboard) and run the uninstall again.")
    if kept:
        console.say(f" Kept in {prefix}: {', '.join(kept)}")
    for line in kept_after_uninstall(args):
        console.say(line)
    console.say(" Celeris is removed.")
    for m in rec.get("made") or []:             # a lane is the user's configuration: kept, but named
        if m.get("type") == "lane":
            console.say(f" The cluster setting '{m.get('where')}' (Compute & storage) still points to this install: "
                        "remove it there.")
    return 0


def _cluster_kind(args, system: System, console: Console) -> str | None:
    """The scheduler in cluster mode, None otherwise. Cluster mode: --cluster, or (a scheduler here, no GPU, no --yes,
    not --gpu cpu / --torch-index cpu) the user says so when asked."""
    if args.cluster:
        if not system.cluster:
            raise InstallError("No scheduler was found on this computer (sbatch, bsub or qsub): run install --cluster "
                               "on the cluster's login node (after loading the scheduler's module, if your cluster "
                               "has one).")
        return system.cluster
    if (not system.cluster or system.gpus or args.yes or args.gpu == "cpu" or args.torch_index == "cpu"):
        return None
    question = (f" {A_SCHEDULER.get(system.cluster, 'A')} scheduler was found and this computer has no GPU: install "
                "for the cluster's compute nodes? [Y/n] ")
    return system.cluster if _yes(console.ask(question, "y")) else None


def _ask_name(console: Console, question: str, default: str) -> str:
    """A partition / queue / account: letters, digits and - _ . : @ (asked again when someone can answer)."""
    while True:
        answer = console.ask(question, default)
        if IC.NAME_RE.fullmatch(answer):
            return answer
        msg = f"{answer!r} is not a name the scheduler takes: letters, digits and - _ . : @ only."
        if console.yes or not console.interactive:
            raise InstallError(msg)
        console.say(" " + msg)


def _scheduler_run(state: dict):
    """IC.run_command with each command and its output in install.log."""
    def run(cmd: list[str], timeout: float) -> tuple[int, str, str]:
        code, out, err = IC.run_command(cmd, timeout)
        _note(state, f"$ {shlex.join(cmd)}\n{out}{err}[exit {code}]")
        return code, out, err
    return run


def _test_job(state: dict, console: Console, folder: str, name: str, label: str, folder_hint: bool = True,
              **script) -> str:
    """Submit a test job (IC.probe_script), show its state, return its output. Its files (folder/<name>.*) go into
    install.log and are removed, also when it fails. folder_hint: IC.submit_and_wait's."""
    c = state["cluster"]
    base = os.path.join(folder, name)
    path, out = base + ".sh", base + ".out"
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(IC.probe_script(c["kind"], c["queue"], c["account"], out, torque=c.get("torque", False), **script))
        return IC.submit_and_wait(c["kind"], path, _scheduler_run(state), PROBE_TIMEOUT_S, out=out,
                                  poll_s=PROBE_POLL_S, on_status=lambda s: console.live(f" {label} ... ({s})"),
                                  folder_hint=folder_hint)
    finally:
        console.end_live()
        for p in (path, out, base + ".sched"):
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    _note(state, f"--- {p}\n{f.read()}")
                os.unlink(p)
            except OSError:
                pass


def _gpu_groups(gpus) -> str:
    groups: dict[tuple, int] = {}
    for g in gpus:
        key = (g.name, round(g.memory_gb), g.driver)
        groups[key] = groups.get(key, 0) + 1
    parts = []
    for (name, mem, driver), n in groups.items():
        parts.append((f"{n}x " if n > 1 else "") + name + (f" {mem} GB" if mem else "")
                     + (f", driver {driver}" if driver else ""))
    return " + ".join(parts)


def _build_label(build: Build) -> str:
    if build.kind == "cuda":
        return CUDA_LABEL.get(build.index or "", build.index or "CUDA")
    return {"rocm": f"ROCm {(build.index or '')[4:]}".strip(), "xpu": "Intel XPU", "mps": "Apple"}.get(build.kind,
                                                                                                         "CPU")


def _nodes_row(gpus, build: Build, host: str) -> str:
    """The test job's result on the summary: "Compute nodes  2x NVIDIA A100 80 GB, driver 550.54  ✓ CUDA 12.6 build"."""
    value = _gpu_groups(gpus) if gpus else f"no GPU found on {host or 'the node'}"
    mark = f"{OK} {_build_label(build)} build" if build.ok else f"{WARN} cannot be used (see below)"
    return f"   Compute nodes  {value}  {mark}"


def _cluster_step(args, system: System, console: Console, state: dict) -> Build | None:
    """Cluster mode (_cluster_kind): the summary with the Cluster row, then the build for the compute nodes, never
    for this login node's own GPUs: from --gpu / --torch-index, else from a test job (IC.probe_script) sent to the
    partition / queue the user names. None: not cluster mode (the build is chosen from this computer)."""
    kind = _cluster_kind(args, system, console)
    if kind is None:
        return None
    from . import siteconfig                    # (the administrator's policy: no cluster lanes, so no test job either)
    if not siteconfig.allowed("clusters"):
        raise InstallError(f"--cluster: {siteconfig.policy('clusters')['text']}")
    state["cluster"] = c = {"kind": kind, "queue": args.queue or "", "account": args.account or "", "probe": False}
    flag = f"--torch-index {args.torch_index}" if args.torch_index else f"--gpu {args.gpu}" if args.gpu else ""
    here = "no GPU here" if not system.gpus else "its own GPUs are not used"
    if flag:
        tail = f"; build for the compute nodes chosen with {flag}"
    elif kind in IC.PROBE_KINDS and not args.dry_run:
        tail = "; the compute nodes' GPUs are checked by a test job"
    else:
        tail = ""
    prefix = user_path(args.prefix, args.source) if args.prefix else default_prefix(system)
    cpu = args.gpu == "cpu" or args.torch_index == "cpu"
    need = OTHER_DISK_GB if cpu else GPU_DISK_GB
    row = f"{SCHEDULER.get(kind, kind)} (login node: {here}{tail})"
    for ln in summary_lines(system, None, prefix, need, free_disk_gb(prefix), cluster=row):
        console.say(ln)
    console.say()
    if flag:
        return _choose(args, dataclasses.replace(system, gpus=[]))
    if kind not in IC.PROBE_KINDS:
        raise InstallError(f"Celeris cannot send its test job to an {SCHEDULER.get(kind, kind)} cluster: run install "
                           f"again with {GPU_FLAG}.")
    if args.dry_run:
        raise InstallError(f"A dry run sends no test job: run it with {GPU_FLAG}.")
    if not _yes(console.ask(" Celeris can send a small test job (about 2 minutes) to the cluster to see the GPUs of "
                            "its compute nodes. Send it? [Y/n] ", "y")):
        raise InstallError(f"Without the test job Celeris cannot see the compute nodes' GPUs: run install again with "
                           f"{GPU_FLAG}.")
    shown = args.queue or "the scheduler's default: leave empty"
    c["queue"] = _ask_name(console, f" Partition or queue with GPUs [{shown}]: ", args.queue or "")
    if args.account is None:
        c["account"] = _ask_name(console, " Account to charge (empty: your default): ", "")
    elif not IC.NAME_RE.fullmatch(args.account):
        raise InstallError(f"{args.account!r} is not an account the scheduler takes: letters, digits and - _ . : @ "
                           "only.")
    if in_release(prefix, args.source):           # the test job's files go into the install folder (the nodes see it)
        raise InstallError(format_failure("folder_in_release", None))
    if target_state(prefix) == "other":
        raise InstallError(format_failure("folder_other", None, prefix=prefix))
    if not _writable(prefix):
        raise InstallError(format_failure("folder_unwritable", None, prefix=prefix, default=default_prefix(system)))
    if kind == "pbs":
        c["torque"] = IC.pbs_is_torque(_scheduler_run(state))
    try:
        text = _test_job(state, console, prefix, PROBE, "Waiting for the test job")
    except IC.ClusterError as e:
        _note(state, e.detail)
        raise InstallError(f"{e.message} To choose the build yourself, run install again with {GPU_FLAG}.") from None
    except KeyboardInterrupt:
        console.say(" The test job was cancelled.")
        raise
    gpus = IC.parse_probe(text)
    c.update(probe=True, host=IC.probe_value(text, "host"))
    nodes = System("linux", "compute node", IC.probe_value(text, "machine") or system.machine, False, kind, "", 1,
                   0.0, None, gpus)
    build = choose_build(nodes)
    _note(state, "compute nodes: " + json.dumps([dataclasses.asdict(g) for g in gpus]))
    console.say(_nodes_row(gpus, build, c["host"]))
    console.say()
    return build


def _node_test(state: dict, console: Console, prefix: str, rec: dict) -> None:
    """After the install: `celeris doctor` on a compute node (a test job like the probe). Its result is shown and
    kept in the record (node_doctor); a failure never undoes the install."""
    kind = str((rec.get("build") or {}).get("kind") or "cpu")
    try:
        text = _test_job(state, console, prefix, ".celeris-node-test", "GPU test on a compute node",
                         folder_hint=False, command=doctor_command(prefix), mem_gb=4, minutes=10)
        result = _last_json(IC.doctor_text(text)) or {"ok": False, "problem": "The GPU test gave no result."}
        result = device_check(result, DEVICE_OF.get(kind, "cpu"), kind)
        result["host"] = IC.probe_value(text, "host")
    except IC.ClusterError as e:
        _note(state, e.detail)
        said = IC.doctor_text(e.partial)          # what the GPU test printed before the job ended
        result = _last_json(said)
        if result is not None:
            result = device_check(result, DEVICE_OF.get(kind, "cpu"), kind)
        else:
            last = next((ln.strip() for ln in reversed(said.splitlines()) if ln.strip()), "")
            result = {"ok": False, "problem": e.message + (f" The test's last line: {last}" if last else "")}
    except KeyboardInterrupt:
        result = {"ok": False, "problem": "The GPU test on a compute node was cancelled."}
    rec["node_doctor"] = result
    write_record(prefix, rec)
    if result.get("ok"):
        console.say(" GPU test on a compute node: passed" + (f" ({result['name']})" if result.get("name") else ""))
        if result.get("compiler_note"):                 # (the login node's survey does not see the nodes' compiler)
            console.say(" " + result["compiler_note"])
    else:
        fix = f" {result['fix']}" if result.get("fix") else ""
        console.say(f" GPU test on a compute node: failed: {result.get('problem') or 'no result.'}{fix} Celeris is "
                    f"installed; the details are in {state['log']}.")


def _lane_step(args, console: Console, state: dict, prefix: str, rec: dict, version: str) -> str | None:
    """The lane (Compute & storage) for this install: saved for this user when the dashboard runs on this login node
    (named cluster, cluster-2, ...: an existing one is never changed), else the values to enter on the dashboard's
    computer. Returns the saved lane's name."""
    c = state["cluster"]
    where = args.lane or ("here" if _yes(console.ask(" Will you run the Celeris dashboard on this login node? [Y/n] ",
                                                      "y")) else "remote")
    if where == "here":
        console.say(" Some sites allow no computation or long-running programs on a login node: check your site's rules.")
        console.say(" Where they do not, start the dashboard inside a job on a compute node.")
    values = IC.lane_values(prefix, c["kind"])
    values.update({k: c[k] for k in ("queue", "account") if c[k]})
    if where == "here":
        try:
            name = IC.write_lane(prefix, values, env_python(prefix))
        except IC.ClusterError as e:
            _note(state, e.detail)
            console.say(f" {e.message} Add it on the dashboard (Compute & storage > Add a cluster) with: "
                        + "; ".join(f"{k} {v}" for k, v in values.items()) + ".")
            return None
        made = list(rec.get("made") or [])
        item = {"type": "lane", "where": name}
        if item not in made:
            rec["made"] = made + [item]
            write_record(prefix, rec)
        console.say(f" The cluster setting '{name}' (Compute & storage) runs jobs with this install.")
        return name
    console.say()
    for ln in IC.paste_text(values, platform.node() or "login-node").splitlines():
        console.say(" " + ln)
    console.say(f" The dashboard's Celeris must be the same version as this one ({version}).")
    return None


def _host_os() -> str:
    return {"Windows": "windows", "Darwin": "macos"}.get(platform.system(), "linux")


def _open_log(prefix: str, state: dict, source: str) -> None:
    """The install log from the start, a file of this run's own: <prefix>/install.log when there is none yet, the folder
    is empty or Celeris' (it is made) and not in the release, else a new file in the temporary folder; moved into the
    chosen folder by _move_log (an install that is already there keeps its log, whichever folder is chosen)."""
    state["log"] = state["made"] = None
    if target_state(prefix) != "other" and not in_release(prefix, source) and not os.path.lexists(os.path.join(prefix, LOG)):
        made = not os.path.exists(prefix)
        try:
            os.makedirs(prefix, exist_ok=True)
            path = os.path.join(prefix, LOG)
            with open(path, "a", encoding="utf-8"):
                pass
            state["log"], state["made"] = path, (prefix if made else None)
        except OSError:
            pass
    if state["log"] is None:
        try:
            fd, state["log"] = tempfile.mkstemp(prefix="celeris-install-", suffix=".log")
            os.close(fd)
        except OSError:
            return
    _note(state, f"\n=== Celeris installer ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
                 f"$ install {' '.join(state['argv'])}")


def _note(state: dict, text: str) -> None:
    if not state.get("log"):
        return
    try:
        with open(state["log"], "a", encoding="utf-8") as f:
            f.write(scrub(text) + "\n")
    except OSError:
        pass


def _move_log(state: dict, prefix: str) -> None:
    """The log so far appended to <prefix>/install.log; an early log elsewhere (and a folder made only for it) is
    removed."""
    new, old = os.path.join(prefix, LOG), state.get("log")
    if not old or os.path.abspath(old) == os.path.abspath(new):
        state["log"] = new
        return
    try:
        if os.path.exists(new) and os.path.samefile(old, new):         # (the folder under another name)
            state["log"] = new
            return
        with open(old, "rb") as f:
            text = f.read()
        with open(new, "ab") as f:
            f.write(text)
        state["log"] = new
        os.unlink(old)
        if state.get("made"):
            os.rmdir(state["made"])                 # only when nothing else was put there
    except OSError:
        pass


def _install(args, console: Console, state: dict) -> int:
    args.source = user_path(args.source)
    early = (user_path(args.prefix, args.source) if args.prefix
             else default_prefix(System(_host_os(), "", "", False, None, "", 1, 0.0, None)))
    if args.uninstall:
        return _uninstall(args, console, state)
    _open_log(early, state, args.source)
    try:
        version = release_version(args.source)
    except (OSError, ValueError):
        raise InstallError("The installer files are damaged or incomplete. Download the installer again.") from None
    console.opening(f"Celeris {version} installer")
    console.say(" Looking at this computer ...")
    system = survey()
    _note(state, "survey: " + json.dumps(dataclasses.asdict(system)))
    build = _cluster_step(args, system, console, state)
    cluster = state.get("cluster")
    prefix = user_path(args.prefix, args.source) if args.prefix else default_prefix(system)
    apple_silicon = system.os == "macos" and system.machine.lower() in ("arm64", "aarch64")
    folder_selected = (apple_silicon and build is None and console.interactive and not console.yes
                       and not (args.prefix or args.gpu or args.torch_index))
    if folder_selected:
        # A custom folder can have a CPU install on a Mac whose default build uses Metal.
        prefix = _ask_folder(args, console, prefix, state["log"])
    chosen_for = None                           # the folder whose record chose the build (None: the record was not read)
    if build is None:
        build, chosen_for = _choose(args, system, read_record(prefix)), prefix
    cpu_asked = _cpu_asked(args, build)
    _note(state, "build: " + json.dumps(dataclasses.asdict(build)))
    need = DISK_GB.get(build.kind, GPU_DISK_GB)
    if not cluster:                             # (cluster mode showed it before the test job)
        console.summary(summary_lines(system, build, prefix, need, free_disk_gb(prefix)), ok=build.ok)
    if not build.ok:
        raise InstallError(_build_failure(build, state["log"]))
    for line in (build.warning, gpus_left_note(build), compiler_note(system, build)):
        if line and not cluster:
            console.say(" " + line)
    if 0 < system.memory_gb < MEMORY_OK_GB and not cluster:
        if not _yes(console.ask(" Celeris may run out of memory on large data sets. Continue anyway? [Y/n] ", "y",
                                kind="yesno", title="This computer has little memory", ok="Continue anyway", cancel="Stop",
                                text=f"It has {round(system.memory_gb)} GB; Celeris asks for {MEMORY_MIN_GB} GB. Small data "
                                     "sets work, large ones may not fit.")):
            console.say(" Nothing was installed.")
            return 1
    if build.kind == "cpu" and not cpu_asked:
        console.say(" " + (_cpu_reason(build, system) if not cluster else
                           f"The test job's node ({cluster.get('host') or '?'}) has no GPU that Celeris can use: "
                           "Celeris would run on the processor there (slow). To use GPUs, run install again and name "
                           "a partition or queue with GPUs."))
        if not _yes(console.ask(" Continue with the CPU? [Y/n] ", "y", kind="yesno", title="Run on the processor?",
                                ok="Continue with the processor", cancel="Stop")):
            console.say(" Nothing was installed. " + build.reason + (f" {build.fix}." if build.fix else ""))
            return 1
    console.say(" Licence")
    for ln in licence_lines():
        console.say("   " + ln)
    from . import terms
    if console.ask(" Press Enter to accept (or type n and Enter to stop) ", "", kind="accept", title="Licence",
                   terms=list(terms.SUMMARY), ok="Accept", cancel="Do not install").lower() in ("n", "no"):
        console.say(" Nothing was installed.")
        return 1
    console.say()
    if not folder_selected:
        prefix = _ask_folder(args, console, prefix, state["log"])
        if chosen_for is not None and os.path.abspath(prefix) != os.path.abspath(chosen_for):
            # another folder: its own record (a CPU choice made with --gpu cpu, a failed GPU test) decides the build
            again = _choose(args, system, read_record(prefix))
            if (again.kind, again.index, again.env.get("CELERIS_DEVICE")) != (
                    build.kind, build.index, build.env.get("CELERIS_DEVICE")):
                build, cpu_asked = again, _cpu_asked(args, again)
                need = DISK_GB.get(build.kind, GPU_DISK_GB)
                _note(state, "build for the chosen folder: " + json.dumps(dataclasses.asdict(build)))
                console.say(f" The build follows the install in {prefix}: {build.kind}"
                            + (f" ({build.index})" if build.index else "") + (f". {build.reason}" if build.reason else "."))
                if not build.ok:
                    raise InstallError(_build_failure(build, state["log"]))
    _move_log(state, prefix)
    log = state["log"]
    args.policy_level = _policy_step(args, console, log)
    new = new_install(prefix, read_record(prefix))
    git = _updates_step(args, console, read_record(prefix), log, new=new)
    there_kind = _existing_install_step(prefix, read_record(prefix), version, console, git)
    if there_kind == "stop":
        return 0
    free = free_disk_gb(prefix)
    if free < need:
        raise InstallError(format_failure("disk", log, where=prefix, need=_gb(need), free=_gb(free)))
    system_store = _check_network(build, console, log, cluster=bool(cluster))
    env = clean_env(dict(os.environ), prefix)
    if system_store:
        env["UV_SYSTEM_CERTS"] = "1"       # uv's current name; older uv (the bootstrap accepts 0.6) reads the other
        env["UV_NATIVE_TLS"] = "1"
        _note(state, "uv uses the operating system's certificate store (UV_SYSTEM_CERTS=1): the plain Python "
                     "connection check failed on TLS or certificates and the system store's check passed")
    if cluster or build.kind == "cpu":
        env["CELERIS_DEVICE"] = "cpu"           # never probe accelerators on a CPU install or login node
    fs = I.filesystem(prefix)
    if fs in I.COPY_FILESYSTEMS:
        # exFAT / FAT: no clones or hard links, so uv copies every file (it would try a link per package first)
        env["UV_LINK_MODE"] = "copy"
        _note(state, f"the install folder is on a {fs} drive: uv copies packages (UV_LINK_MODE=copy)")
    runner = DryRunner(prefix, env, log, say=console.say) if args.dry_run else Runner(prefix, env, log)
    _python_note(prefix, runner, console)
    if there_kind != "fresh":                   # what happens to the installed PyTorch (installer.torch_step)
        line = I.torch_plan(prefix, build, runner, repair=there_kind == "repair").line
        if line:
            console.say(" " + line)
    size = _gb(DOWNLOAD_GB[build.kind] + BASE_GB)
    console.say(f" About {size} GB will be downloaded. Installing uses up to about {_gb(need)} GB of disk in {prefix}; "
                "the download cache is emptied at the end.")
    if not _yes(console.ask(" Continue? [Y/n] ", "y", kind="yesno", title="Ready to install", ok="Install", cancel="Stop")):
        console.say(" Nothing was installed.")
        return 1
    console.say()
    there = read_record(prefix)
    if new and not new_install(prefix, there):   # (another install was made here while the questions were open)
        raise InstallError(f"Celeris was installed in {prefix} while this installer waited: nothing was changed. "
                           "Run install again.")
    # an install (also one whose record cannot be read): a dry run changes nothing of it
    # (and a dry run that would install this folder's files because git cannot be used copies nothing, as a dry run
    # from git clones nothing)
    keep = args.dry_run and ((target_state(prefix) == "celeris" and not (there or {}).get("dry_run"))
                             or getattr(args, "from_folder", False))
    if not args.dry_run and (there or {"dry_run": True}).get("dry_run"):
        # the folder is Celeris' from the first file on: a first install that stops (a lost connection, a closed window)
        # can be run again in it, or uninstalled; install_into replaces this record
        write_record(prefix, {"started": True, "version": version, "complete": False,
                              **({"source": "git", "url": git["shown"], "branch": git["branch"]} if git else {})})
    if not args.dry_run:
        I.recover_swap(prefix, report=console.say)
        if there is not None and not new_install(prefix, there):   # from here on a stop puts the app that was here
                                                                   # back (_roll_back; a dry run's record over no app
                                                                   # has none to put back)
            state["rollback"] = {"prefix": prefix, "rec": read_record(prefix) or there}
    steps = state["steps"] = _ShownSteps(runner, console, prefix, build, cluster=bool(cluster), git=bool(git))
    rollback = state.get("rollback")
    got = _git_step(steps, console, prefix, git, log, args.dry_run, rollback,
                    fallback=(lambda why: _from_this_folder(args, console, log, why)) if new else None,
                    hint=RELEASE_HINT if not new and (there or {}).get("source") != "git"
                    and not os.path.lexists(os.path.join(prefix, "app", ".git")) else "") if git else None
    if git and got is None:                     # a new install whose clone failed: this folder's files instead
        git = None
        if not args.dry_run:
            write_record(prefix, {"started": True, "version": version, "complete": False})
    if rollback and "git" in rollback:
        rollback["environment"] = (runner, args.uv, apple_silicon, I.installed_torch(prefix, runner))
    rec = install_into(prefix, args.source, build, steps, args.uv,
                       apple_silicon=apple_silicon,
                       git=dict(url=git["shown"], branch=git["branch"], commit=got["commit"]) if git else None,
                       keep=keep or bool(args.dry_run), report=console.say)
    # (a dry run writes no file of the install - no copy of the release, no environment files: the commands are
    # logged, and into a new folder only its record below. It had copied the release into a new folder's app, which
    # then made the folder no new install for the next run: new_install)
    if git and git["auto"] is not None:
        # the user's choice, in lanes.yaml (local update_auto) of this user's Celeris folder (CELERIS_CONFIG_DIR): by
        # selfupdate's own setter, run in the new environment (it needs PyYAML)
        steps.run([env_python(prefix), "-I", "-c",
                   f"from celeris import selfupdate; selfupdate.save_auto_setting({bool(git['auto'])})"],
                  "Saving the update setting")
    expected = "cpu" if cluster else DEVICE_OF[build.kind]
    mixed_cuda = (build.kind == "cuda" and build.index and build.uses
                  and any(g.vendor == "nvidia" for g, _ in build.unused))
    test_gpus, unsupported_gpus = [], []
    steps.show("test")
    for attempt in range(2):
        try:
            if mixed_cuda and not (cluster or args.dry_run):
                test_gpus, unsupported_gpus = _cuda_test_devices(runner, prefix, build.index)
                name, selector, _ = test_gpus[0]
                console.say(f" Testing {name}.")
                # Test that card as cuda:0. The dashboard keeps the original mask.
                runner.env = {**env, "CUDA_VISIBLE_DEVICES": selector}
            result = ({"ok": True} if args.dry_run
                      else _doctor(steps, prefix, expected, _fallback_fix(build.kind, system.wsl)))
        except InstallError as e:
            # The preliminary CUDA probe is part of the GPU test, including its timeout; it imports celeris too.
            result = {"ok": False, "problem": e.message, "fix": "", "retryable": True,
                      "no_result": not isinstance(e, StepTimeout)}     # (the probe stopped without an answer)
            if not isinstance(e, StepTimeout):
                result = env_result(steps, prefix, expected) or result
        finally:
            runner.env = env
        if attempt or not result.get("env_incomplete"):
            break
        # A package that does not import stopped the test (install_into's own check passed): installed again, and
        # the test runs once more. Never answered with the CPU build: no GPU was tested.
        _note(state, f"device test: {json.dumps(result)}")
        found = I.check_environment(prefix, steps)
        if not (found and found.incomplete):
            break
        console.say(f" {result['problem']} The packages are installed again.")
        I.repair_environment(prefix, build, steps, args.uv, found, report=console.say)
    if (not result.get("ok") and expected != "cpu" and not (args.gpu or args.torch_index)
            and not result.get("env_incomplete")):
        # Only an automatically selected local GPU can switch builds. A login node always tests the CPU.
        console.end("gave no result" if result.get("no_result") else "did not pass")
        _note(state, f"GPU test ({build.kind}): {json.dumps(result)}")
        if not build.unvalidated and console.interactive and not console.yes:
            reason = " ".join(filter(None, [result.get("problem"), result.get("fix")]))
            title = "GPU test gave no result" if result.get("no_result") else "GPU test failed"
            if not _yes(console.ask(f" {reason} Continue with the CPU (slow)? [Y/n] ", "y", kind="yesno",
                                    title=title, text=reason, ok="Install the CPU build", cancel="Stop")):
                console.say(" Installation stopped. Run install again to retry the GPU.")
                return 1
        console.say(fallback_text(build, no_result=bool(result.get("no_result"))))
        fb_key, identity = _fallback_id(build, system)
        # A timeout or a busy device says nothing about build compatibility.
        # Older doctor versions report resource errors only in their text.
        problem = str(result.get("problem") or "").lower()
        retryable = result.get("retryable") or any(w in problem for w in (
            "busy", "out of memory", "timed out", "timeout", "temporarily unavailable"))
        build = _cpu_after_gpu_test(system, build, "the GPU test gave no result" if result.get("no_result")
                                    else "the GPU test failed")
        cpu_url = network_urls("cpu")[0]
        cpu_state = reachable([cpu_url], details=(cpu_detail := {}), via_system=set())
        if cpu_state.get(cpu_url) != "ok":
            _note(state, f"CPU PyTorch index: {cpu_state.get(cpu_url)} {cpu_detail.get(cpu_url, '')}")
            console.say(f" {urllib.parse.urlsplit(cpu_url).hostname} (the CPU build of PyTorch) cannot be reached "
                        f"now ({cpu_state.get(cpu_url)}: {cpu_detail.get(cpu_url, 'no details')}), so the CPU build "
                        "was not installed. " + ("" if state.get("rollback") else "The environment is left as it is: "
                        "the CPU check has not run and the install is incomplete. ")
                        + f"Run install again when the connection works. {_LOG_LINE.format(log)}")
            return 1
        console.say(f" Installing the CPU build of PyTorch ({_gb(DOWNLOAD_GB['cpu'])} GB) ...")
        runner.env["CELERIS_DEVICE"] = "cpu"
        steps = state["steps"] = _ShownSteps(runner, console, prefix, build, cluster=False, git=bool(git))
        rec = install_into(prefix, args.source, build, steps, args.uv,
                           apple_silicon=apple_silicon,
                           git=dict(url=git["shown"], branch=git["branch"], commit=got["commit"]) if git else None,
                           report=console.say, checked=True)
        steps.show("test")
        result = _doctor(steps, prefix, "cpu", "cpu")
        # Publish only with the completed install. A failed check or rollback
        # must not teach a later installation to skip this GPU.
        if result.get("ok") and not retryable:
            rec[fb_key] = {**identity, "cpu_installed": True}
    if not result.get("ok"):
        console.end("gave no result" if result.get("no_result") else "did not pass")
        test = "CPU test" if cluster or build.kind == "cpu" else "GPU test"
        problem = result.get("problem") or f"The {test} did not pass."
        _note(state, f"{test}: {json.dumps(result)}")
        extra = ("This GPU is not one Celeris has validated; to run on the processor instead (slow), run "
                 "install again with --gpu cpu." if build.unvalidated and not result.get("env_incomplete") else "")
        console.say(" " + " ".join(t for t in (problem, result.get("fix"), extra, _LOG_LINE.format(log)) if t))
        return 1
    console.end("skipped (dry run)" if args.dry_run else "done")
    if result.get("compiler_note") and result["compiler_note"] != compiler_note(system, build):
        console.say(" " + result["compiler_note"])     # (the survey's own note was shown before the download)
    # a dry run installed nothing: never "complete", so upgrade / repair never take it for an install
    rec = {**rec, "licence": terms.VERSION, **({"dry_run": True} if args.dry_run else {"complete": True})}
    if build.kind == "cuda" and test_gpus and all(uuid for _, _, uuid in test_gpus):
        rec["supported_cuda_uuids"] = list(dict.fromkeys(uuid for _, _, uuid in test_gpus))
    if build.kind == "cuda":    # always written (empty: no card skipped), so the older allowlist rule never applies
        rec["unsupported_cuda_uuids"] = list(dict.fromkeys(unsupported_gpus or ()))
    rec.pop("torch_repair", None)
    if not keep:
        write_record(prefix, rec)
        if not args.dry_run:                    # (a dry run replaced no app: an app.old here is not its own)
            I.drop_previous(prefix, report=console.say)
            empty_cache(runner, prefix, args.uv)
        state["rollback"] = None
    steps.show("shortcuts")
    made, failed = ([], []) if args.dry_run else _shortcuts_step(prefix, system, rec, bool(cluster))
    console.end("skipped (dry run)" if args.dry_run else "not all made" if failed else "done" if made else "none")
    lane = None
    if cluster and not args.dry_run:
        if cluster["probe"]:
            _node_test(state, console, prefix, rec)
        lane = _lane_step(args, console, state, prefix, rec, version)
    web = dashboard_program(prefix)
    cel = os.path.join(os.path.dirname(web), "celeris.exe" if os.name == "nt" else "celeris")
    web, cel = (f'"{p}"' if " " in p else p for p in (web, cel))
    console.say()
    console.say((f" Done. Celeris {rec.get('version') or version} (from git, commit {(rec.get('commit') or '?')[:7]}) is "
                 f"installed in {prefix}." if git else f" Done. Celeris {version} is installed in {prefix}.")
                if not args.dry_run
                else f" Dry run done: Celeris was not installed and nothing was downloaded into {prefix}; the commands "
                     f"are in {log}." + _bootstrap_note(args))
    hint = _start_hint(made)
    note, added = path_step(console, args, system, made) if not args.dry_run else (None, None)
    if added is not None:
        try:                                    # (recorded, or taken out again: the uninstall finds only what is
            write_record(prefix, {**rec, "made": list(rec.get("made") or []) + [added]})     # recorded)
        except OSError as e:
            install_shortcuts.remove_profile_block(added["where"], added["block"])
            note = (f" {added['where']} was left as it was: the install record could not be written "
                    f"({e.strerror or e}). Type celeris with its full path, or add {_unsearched_link_folder(made)} "
                    "to your PATH yourself.")
        else:
            made.append(added)
            rec["made"] = list(rec.get("made") or []) + [added]
    if note:
        console.say(note)
    if failed:
        console.say(" These could not be made: " + "; ".join(w for w, _ in failed) + "."
                    + ("" if hint else " Start Celeris with the command below."))
    if not (args.no_open or args.dry_run or cluster):     # a workstation with a scheduler's commands is no cluster
        if not has_display(system) and system.wsl and WSL_SHORTCUT in [m.get("where") for m in made]:
            console.say(f' Start Celeris with the "Celeris (WSL)" shortcut on the Windows desktop, or run: {web} --open')
        elif not has_display(system):
            console.say(" There is no screen here, so the dashboard was not started: start it with a command below.")
        elif _start_dashboard(prefix, made, system):
            console.say(" The dashboard is opening in your browser.")
        else:
            console.say(" The dashboard could not be started from here; start it as below.")
    if not args.dry_run:
        console.say()
        console.say(" Start the dashboard" + (" later" if hint else ""))
        if hint:
            console.say(f"   {hint[0].upper() + hint[1:]}, or run:")
        console.say(f"   this computer only:         {web} --open")
        console.say(f"   other computers too:        {web} --host 0.0.0.0")
        console.say("   It prints the address to open, the password and an ssh command for a laptop.")
        console.say()
    if build.kind == "cpu" and not args.dry_run:
        console.say(" " + CPU_NOTICE)
    if lane:
        console.say(f" Next, in the dashboard: Compute & storage > the cluster '{lane}': fill in the partition, account "
                    "and resources, then press Test.")
    if args.policy_level != "allowed":
        from . import siteconfig
        console.say(" " + siteconfig.update_policy()["text"] + " To update: download the newer release and run install "
                    "again, or (an install from git) git pull in the app folder to a reviewed tag; see docs/admin-config.md.")
    elif git:
        console.say(f" Updates come from git: {git['shown']}, branch {git['branch']}. The dashboard's Update button "
                    "installs new commits; running jobs keep running.")
        if git["auto"] is not None:
            console.say(" Automatic updates are on (while no job runs); turn them off in Project > Compute & storage."
                        if git["auto"] else
                        " Automatic updates are off: turn them on in Project > Compute & storage.")
    else:
        console.say(f" To update: download the newer release from {RELEASES}, unpack it and run install again.")
    if any(m["type"] == "uninstall_entry" for m in made):
        console.say(" To uninstall: Settings > Apps > Celeris > Uninstall, or run install again with --uninstall.")
    else:
        console.say(f" To uninstall: {cel} uninstall, or run install again with --uninstall.")
    return 0


def _log_traceback(log: str | None) -> None:
    if not log:
        return
    try:
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n=== unexpected error ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n{traceback.format_exc()}")
    except OSError:
        pass


WINDOW_ENV = "CELERIS_INSTALL_WINDOW"     # 1: install.bat and install.command ask for the window


def _console(args) -> Console:
    """The terminal's console, or the installer's window: --window, or the start file's request (WINDOW_ENV) on a computer
    with a screen of its own; never with --yes, --uninstall, --cluster or --text, and never through ssh."""
    asked = args.window or (os.environ.get(WINDOW_ENV) == "1" and not any(os.environ.get(k) for k in ("SSH_CONNECTION", "SSH_TTY")))
    if asked and not (args.text or args.yes or args.uninstall or args.cluster):
        try:
            from .install_page import PageConsole
            return PageConsole(interactive=_terminal_ok(), yes=False)
        except Exception:                       # noqa: BLE001 - the window is a comfort: the terminal always works
            pass
    return Console(interactive=_terminal_ok(), yes=args.yes)


def main(argv: list[str] | None = None) -> int:
    """The whole install. 0 = installed; 1 = stopped, with a plain message (never a traceback on screen)."""
    try:
        args = _parse(argv)
    except SystemExit as e:                     # --help (0) or a wrong option (2, argparse said why)
        return e.code if isinstance(e.code, int) else 1
    try:
        console = _console(args)
    except KeyboardInterrupt:
        print("\n The installation was stopped. Nothing was installed.")
        return 1
    state: dict = {"log": None, "steps": None, "argv": list(sys.argv[1:] if argv is None else argv)}
    code = _guarded(args, console, state)
    console.finish(1 if code is None else code, failed=code is None, log=state["log"], dry=args.dry_run)
    return 1 if code is None else code


def _roll_back_git(rb: dict, console: Console) -> None:
    """Put back the checkout and dependencies when an in-place Git reinstall fails after fast-forwarding."""
    prefix = rb["prefix"]
    branch, before, after = rb["git"]
    try:
        back, detail = I.restore_git_head(prefix, branch, before, after)
    except OSError as e:
        back, detail = False, str(e)
    if not back:
        console.say(f" The checkout could not be restored. {detail} Check the checkout and run install again.")
        return
    rec = {**rb["rec"], "commit": before}
    try:
        rec["version"] = release_version(os.path.join(prefix, "app"))
        if "environment" in rb:
            I.restore_git_environment(prefix, rec, *rb["environment"])
        write_record(prefix, rec)
    except (InstallError, OSError, ValueError):
        try:
            write_record(prefix, {**rec, "complete": False, "torch_repair": True})
        except OSError:
            pass
        console.say(" The previous checkout was restored. Run install again to repair its Python environment.")
    else:
        console.say(" The previous Celeris installation was restored. Run install again to retry the update.")


def _roll_back(state: dict, console: Console) -> None:
    """Restore the previous app after a failed step, GPU test or interruption. A release swap keeps its unfinished
    marker because the attempt may have changed its Python environment."""
    rb = state.pop("rollback", None)
    if not rb:
        return
    try:
        rec = I.previous_record(rb["prefix"], rb["rec"])
        back = I.restore_previous(rb["prefix"], rec, report=console.say)
    except OSError:
        back = False
    if back:
        name = f"Celeris {rec['version']}" if rec.get("version") else "Celeris"
        console.say(f" The files of {name}, installed here before, were put back. This attempt may have changed the "
                    "Python environment (PyTorch or other packages), so the install is marked unfinished: run install "
                    "again.")
    elif "git" in rb:
        _roll_back_git(rb, console)


def _guarded(args, console: Console, state: dict) -> int | None:
    """_install's exit code; None when it stopped with a message (said here). A stop after the app was replaced puts
    the app that was there back (_roll_back)."""
    try:
        code = _install(args, console, state)
        if code:
            _roll_back(state, console)
        return code
    except InstallError as e:
        msg = e.message
        if state["log"] and _LOG_LINE.format("") not in msg:
            msg = f"{msg} {_LOG_LINE.format(state['log'])}"
        _note(state, "stopped: " + msg)
        console.say(" " + msg)
        _roll_back(state, console)
    except KeyboardInterrupt:
        _log_traceback(state["log"])
        console.say(" The installation was stopped. Run install again to finish it.")
        _roll_back(state, console)
    except Exception:                           # noqa: BLE001 - the traceback goes to install.log, never the screen
        _log_traceback(state["log"])
        steps = state["steps"]
        if steps is not None and steps.shown:
            console.say(" " + format_failure("failed_step", state["log"], step=steps.current))
        else:
            console.say(" " + format_failure("unexpected", state["log"]))
        _roll_back(state, console)
    return None
