# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""AMD GPUs (ROCm) as gpulock.gpu_table / monitor.gpu_sample describe NVIDIA ones, without nvidia-smi and without
starting the GPU backend: read from the amdgpu driver's files in sysfs, which every ROCm machine has and which cost no
process (rocm-smi / amd-smi start Python and take 0.3 - 2 s; the dashboard polls this). rocm-smi also says less: on
a cluster's MI100 nodes (ROCm 6.4.4, amdgpu 6.12.12) its process list gave other jobs' VRAM as "unknown" and
--showpidgpus no GPU at all, where these files have every process's VRAM per GPU.

    /sys/class/kfd/kfd/topology/nodes/N/        one node per CPU socket and per GPU (simd_count > 0); `properties`
                                                 (unique_id, location_id, domain, drm_render_minor, gfx_target_version),
                                                 `gpu_id`, `name` (arcturus); ROCr numbers the GPUs it can open in
                                                 node order: that is HIP's (and PyTorch's) device order
    /sys/class/drm/renderD<minor>/device/       mem_info_vram_total / _used, gpu_busy_percent, unique_id, hwmon/
                                                 (temp1 edge / temp2 junction m°C, power1_average / power1_cap µW)
    /sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id> each process's VRAM on each GPU (bytes), every user's

A GPU this process may not use is left out and the others numbered without it, as ROCr does: a Slurm job's cgroup
makes the other GPUs' topology `properties` unreadable ("Operation not permitted": seen on one cluster), and a render node
it cannot open counts the same. The UUID is "GPU-" + the 16 hex digits of unique_id: the form ROCR_VISIBLE_DEVICES and
HIP_VISIBLE_DEVICES accept, what rocm-smi --showuniqueid prints (0x...) and what PyTorch's uuid spells as character
codes (torch_uuid). No torch here. `root` / `dev` point everything at a copy of the tree (tests/test_amdgpu.py)."""
from __future__ import annotations

import os
import re

SYS = "/sys"                     # CELERIS_AMD_SYSFS / CELERIS_AMD_DEV: another tree (tests: a fake one, or an empty
DEV = "/dev"                     # folder for "no AMD GPU" on a machine that has them)

GFX_NAMES = {"gfx906": "AMD Instinct MI50 / MI60 / Radeon VII", "gfx908": "AMD Instinct MI100",
             "gfx90a": "AMD Instinct MI210 / MI250", "gfx942": "AMD Instinct MI300", "gfx950": "AMD Instinct MI350"}


def _root(root: str | None) -> str:
    return root if root is not None else (os.environ.get("CELERIS_AMD_SYSFS") or SYS)


def _dev(dev: str | None) -> str:
    return dev if dev is not None else (os.environ.get("CELERIS_AMD_DEV") or DEV)


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _int(x) -> int | None:
    try:
        return int(str(x).strip(), 0)
    except (TypeError, ValueError):
        return None


def _props(path: str) -> dict:
    out = {}
    for ln in (_read(path) or "").splitlines():
        k, _, v = ln.strip().partition(" ")
        if k:
            out[k] = v.strip()
    return out


def _gfx(version: int | None) -> str | None:
    """gfx_target_version 90008 -> "gfx908", 90010 -> "gfx90a", 110000 -> "gfx1100"."""
    if not version:
        return None
    major, minor, step = version // 10000, (version // 100) % 100, version % 100
    return f"gfx{major}{minor:x}{step:x}"


def present(root: str | None = None) -> bool:
    """The amdgpu KFD driver is loaded (cheap: no node is read)."""
    root = _root(root)
    return os.path.isdir(os.path.join(root, "class", "kfd", "kfd", "topology", "nodes"))


def nodes(root: str | None = None, dev: str | None = None) -> list[dict]:
    """The GPUs this process may use, in HIP's order: [{index, node, gpu_id, uuid, bdf, minor, gfx, card}]."""
    root, dev = _root(root), _dev(dev)
    base = os.path.join(root, "class", "kfd", "kfd", "topology", "nodes")
    try:
        names = sorted((n for n in os.listdir(base) if n.isdigit()), key=int)
    except OSError:
        return []
    out = []
    for n in names:
        d = os.path.join(base, n)
        p = _props(os.path.join(d, "properties"))
        if (_int(p.get("simd_count")) or 0) <= 0:          # a CPU node
            continue
        gpu_id = _int(_read(os.path.join(d, "gpu_id")))
        if not gpu_id:
            continue
        minor = _int(p.get("drm_render_minor"))
        if minor is not None and not os.access(os.path.join(dev, "dri", f"renderD{minor}"), os.R_OK | os.W_OK):
            continue
        uid = _int(p.get("unique_id"))
        loc, dom = _int(p.get("location_id")), _int(p.get("domain")) or 0
        bdf = None if loc is None else f"{dom:04x}:{loc >> 8 & 0xff:02x}:{loc >> 3 & 0x1f:02x}.{loc & 0x7}"
        out.append(dict(index=len(out), node=int(n), gpu_id=gpu_id, uuid=f"GPU-{uid:016x}" if uid else f"node-{n}",
                        bdf=bdf, minor=minor, gfx=_gfx(_int(p.get("gfx_target_version"))),
                        card=_read(os.path.join(d, "name")) or None))
    return out


def _drm(root: str, minor: int | None, f: str) -> str | None:
    return None if minor is None else _read(os.path.join(root, "class", "drm", f"renderD{minor}", "device", f))


def _hwmon(root: str, minor: int | None, f: str) -> int | None:
    if minor is None:
        return None
    d = os.path.join(root, "class", "drm", f"renderD{minor}", "device", "hwmon")
    try:
        for h in sorted(os.listdir(d)):
            v = _int(_read(os.path.join(d, h, f)))
            if v is not None:
                return v
    except OSError:
        pass
    return None


def procs(gpu_ids: list[int], root: str | None = None) -> dict[int, list[dict]]:
    """{gpu_id: [{pid, mem_gb}]}: every process with VRAM on these GPUs (KFD's per-process files; a process the kernel
    shows nothing of, another user's on some kernels, is not listed)."""
    root = _root(root)
    base = os.path.join(root, "class", "kfd", "kfd", "proc")
    out = {g: [] for g in gpu_ids}
    try:
        pids = [p for p in os.listdir(base) if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        for g in gpu_ids:
            v = _int(_read(os.path.join(base, pid, f"vram_{g}")))
            if v is not None and v > 0:
                out[g].append(dict(pid=int(pid), mem_gb=v / (1 << 30)))
    return out


def driver_version(root: str | None = None) -> str:
    """The amdgpu kernel driver's version ("6.12.12" on a cluster's MI100 nodes), "" when it does not say."""
    root = _root(root)
    return _read(os.path.join(root, "module", "amdgpu", "version")) or ""


def render_nodes(root: str | None = None) -> list[dict]:
    """Every amdgpu render node of the machine, whether this process may use it or not (a cluster node's survey):
    [{index, node None, gpu_id None, uuid, bdf, minor, gfx None, card None}] by render minor."""
    root = _root(root)
    base = os.path.join(root, "class", "drm")
    try:
        names = sorted((n for n in os.listdir(base) if re.fullmatch(r"renderD\d+", n)), key=lambda n: int(n[7:]))
    except OSError:
        return []
    out = []
    for n in names:
        ev = dict(ln.partition("=")[::2] for ln in (_read(os.path.join(base, n, "device", "uevent")) or "").splitlines())
        if ev.get("DRIVER") != "amdgpu":
            continue
        uid = (_read(os.path.join(base, n, "device", "unique_id")) or "").lower()
        out.append(dict(index=len(out), node=None, gpu_id=None, uuid=f"GPU-{uid}" if uid else f"render-{n[7:]}",
                        bdf=ev.get("PCI_SLOT_NAME", "").lower() or None, minor=int(n[7:]), gfx=None, card=None))
    return out


def table(root: str | None = None, dev: str | None = None, detail: bool = True, all_nodes: bool = False) -> list[dict]:
    """gpulock.gpu_table's rows for this machine's AMD GPUs: [{index, uuid, name, used_gb, free_gb, total_gb, procs,
    vendor "amd", bdf, gfx}] + (detail) util, temp_c, power_w, power_limit_w. [] without amdgpu."""
    root, dev = _root(root), _dev(dev)
    if not present(root):
        return []
    rows = []
    gs = render_nodes(root) if all_nodes else nodes(root, dev)
    pr = procs([g["gpu_id"] for g in gs if g["gpu_id"]], root)
    gb = lambda x: None if x is None else x / (1 << 30)      # noqa: E731
    for g in gs:
        m = g["minor"]
        total, used = _int(_drm(root, m, "mem_info_vram_total")), _int(_drm(root, m, "mem_info_vram_used"))
        name = _drm(root, m, "product_name") or GFX_NAMES.get(g["gfx"] or "") or f"AMD GPU {g['gfx'] or ''}".strip()
        r = dict(index=g["index"], uuid=g["uuid"], name=name, used_gb=gb(used),
                 free_gb=None if total is None or used is None else gb(total - used), total_gb=gb(total),
                 procs=pr.get(g["gpu_id"], []), vendor="amd", bdf=g["bdf"], gfx=g["gfx"])
        if detail:
            t = _hwmon(root, m, "temp2_input") or _hwmon(root, m, "temp1_input")     # (junction, else edge)
            p = _hwmon(root, m, "power1_average") or _hwmon(root, m, "power1_input")
            cap = _hwmon(root, m, "power1_cap")
            r.update(util=_int(_drm(root, m, "gpu_busy_percent")), temp_c=None if t is None else t / 1000,
                     power_w=None if p is None else round(p / 1e6, 1), power_limit_w=None if cap is None else round(cap / 1e6, 1))
        rows.append(r)
    return rows


def torch_uuid(raw) -> str | None:
    """The table's UUID for what PyTorch's ROCm build reports as a device's uuid: the bytes of the 16-character hex
    unique id (its str() an 8-4-4-4-12 form of those characters' codes) or the hex string itself."""
    s = str(raw or "").replace("-", "").lower()
    if re.fullmatch(r"[0-9a-f]{32}", s):
        try:
            txt = bytes.fromhex(s).decode("ascii")
        except (ValueError, UnicodeDecodeError):
            txt = ""
        if re.fullmatch(r"[0-9a-fA-F]{16}", txt):
            return "GPU-" + txt.lower()
    s = s.removeprefix("gpu").removeprefix("0x")
    return "GPU-" + s if re.fullmatch(r"[0-9a-f]{16}", s) else None
