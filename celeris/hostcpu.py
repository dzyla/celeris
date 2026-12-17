# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CPU capacity shared by compute jobs and lightweight movie readers."""

import math
import os


CGROUP_CPU = None       # (path, 2 | 1) files to read instead of this process's own cgroups (tests)


def _cgroup_cpu_files(proc: str = "/proc/self/cgroup", sysroot: str = "/sys/fs/cgroup") -> list:
    """This process's cgroup CPU quota files, its own cgroup and every parent (the tightest counts): from
    /proc/self/cgroup - v2 "0::/path" -> /sys/fs/cgroup/path/cpu.max, v1 "N:cpu,...:/path" -> cfs_quota_us under the
    cpu controller's mount - then the mount roots (a container's namespace)."""
    out = []
    try:
        with open(proc, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        lines = []
    for ln in lines:
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        rel = parts[2].strip("/")
        if parts[0] == "0" and parts[1] == "":
            roots = [(sysroot, "cpu.max", 2)]
        elif "cpu" in parts[1].split(","):
            roots = [(os.path.join(sysroot, parts[1]), "cpu.cfs_quota_us", 1),
                     (os.path.join(sysroot, "cpu"), "cpu.cfs_quota_us", 1)]
        else:
            continue
        for root, name, kind in roots:
            seg = rel.split("/") if rel else []
            for k in range(len(seg), -1, -1):
                out.append((os.path.join(root, *seg[:k], name), kind))
    out += [(os.path.join(sysroot, "cpu.max"), 2), (os.path.join(sysroot, "cpu", "cpu.cfs_quota_us"), 1)]
    return list(dict.fromkeys(out))


def available() -> int:
    """CPUs this process may use: its affinity, and the tightest cgroup CPU quota over its cgroup and the parents
    (cgroup v2 cpu.max, v1 cfs_quota_us: limits a scheduler or container sets that affinity does not show)."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 4
    for path, kind in (CGROUP_CPU if CGROUP_CPU is not None else _cgroup_cpu_files()):
        try:
            with open(path, encoding="utf-8") as fh:
                txt = fh.read().split()
            if kind == 2:
                quota, period = txt[0], float(txt[1]) if len(txt) > 1 else 100000.0
            else:
                quota = txt[0]
                with open(os.path.join(os.path.dirname(path), "cpu.cfs_period_us"), encoding="utf-8") as fh:
                    period = float(fh.read().split()[0])
            if quota not in ("max", "-1") and float(quota) > 0 and period > 0:
                n = min(n, max(1, int(math.ceil(float(quota) / period))))
        except (OSError, ValueError, IndexError):
            continue
    return n
