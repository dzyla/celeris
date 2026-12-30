# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Intel GPUs (XPU) as gpulock.gpu_table describes NVIDIA ones, without starting the GPU backend: the machine's ledger
names an Intel card by a UUID of its own, so two jobs of an XPU installation never share it unasked and the queue
counts it. Without these rows the card had no ledger row at all (nvidia-smi does not list it) and no slot was held.

    /sys/bus/pci/devices/<bdf>/     vendor 0x8086, class 0x03xxxx (display), driver xe or i915, device, revision,
                                    drm/renderD<minor> (the render node a process opens)
    /proc/<pid>/fdinfo/<fd>         per open DRM file: drm-driver, drm-pdev (the card's PCI address), drm-client-id,
                                    drm-total-vram0 / drm-total-local0 (KiB): each process's device memory. Only the
                                    processes this user may read (another user's are not listed)
    xpu-smi discovery [-d N] -j     when installed (xpusmi.py): the names, the UUIDs Level Zero gives and the memory
                                    (total, free); ~0.15 s a call

Rows are numbered in PCI address order, the order Level Zero uses under ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 - which the
queue sets for a job's process, with ZE_AFFINITY_MASK naming its GPUs (scheduler._start). With xpu-smi the rows are
its devices (those Level Zero supports); without it every xe / i915 display device this process may open.

The UUID is Level Zero's device UUID as xpu-smi prints it (B70: 00000000-0000-0023-0000-0000e2238086). Without xpu-smi
it is built the same way from the PCI identity (compute-runtime's UUID from PCI bus information: vendor, device,
revision, PCI domain, bus, device, function; on the B70 the vendor, device and bus fields were checked against
xpu-smi and PyTorch). PyTorch reports the same 16 bytes in the opposite order (for example 868023e2-0000-0000-2300-000000000000):
torch_uuid turns it into this form (gpu.uuid). No torch here; `root` / `dev` / `proc` point everything at a copy of
the trees (tests/test_intelgpu.py)."""
from __future__ import annotations

import json
import os
import re

SYS = "/sys"                     # CELERIS_XPU_SYSFS (also xpusmi's hwmon root) / CELERIS_XPU_DEV: other trees (tests)
DEV = "/dev"
PROC = "/proc"
DRIVERS = ("xe", "i915")


def _root(root: str | None) -> str:
    return root if root is not None else (os.environ.get("CELERIS_XPU_SYSFS") or SYS)


def _dev(dev: str | None) -> str:
    return dev if dev is not None else (os.environ.get("CELERIS_XPU_DEV") or DEV)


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


def _bdf(s: str) -> tuple[int, int, int, int] | None:
    m = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", str(s or "").strip())
    return None if m is None else tuple(int(g, 16) for g in m.groups())


def uuid_from_pci(vendor: int, device: int, revision: int, bdf: str) -> str | None:
    """Level Zero's device UUID of a root device, in xpu-smi's spelling, from its PCI identity: None for an address
    that is not one."""
    b = _bdf(bdf)
    if b is None:
        return None
    dom, bus, dv, fn = b
    raw = bytearray(16)
    raw[0:2] = (vendor & 0xffff).to_bytes(2, "little")
    raw[2:4] = (device & 0xffff).to_bytes(2, "little")
    raw[4:6] = (revision & 0xffff).to_bytes(2, "little")
    raw[6:8] = (dom & 0xffff).to_bytes(2, "little")
    raw[8], raw[9], raw[10] = bus & 0xff, dv & 0xff, fn & 0xff
    return _spell(bytes(reversed(raw)))


def _spell(b: bytes) -> str:
    h = b.hex()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def torch_uuid(raw) -> str | None:
    """The table's UUID for what PyTorch's XPU build reports as a device's uuid (the same 16 bytes, the other way round):
    None for anything that is not 16 bytes in hex."""
    s = str(raw or "").replace("-", "").lower()
    if not re.fullmatch(r"[0-9a-f]{32}", s):
        return None
    return _spell(bytes(reversed(bytes.fromhex(s))))


def cards(root: str | None = None, dev: str | None = None) -> list[dict]:
    """Intel display devices with an xe / i915 driver this process may open, in PCI address order:
    [{bdf, device, revision, driver, render, uuid}]."""
    root, dev = _root(root), _dev(dev)
    base = os.path.join(root, "bus", "pci", "devices")
    try:
        names = sorted(n for n in os.listdir(base) if _bdf(n) is not None)
    except OSError:
        return []
    out = []
    for n in sorted(names, key=_bdf):
        d = os.path.join(base, n)
        if (_read(os.path.join(d, "vendor")) or "").lower() != "0x8086":
            continue
        if not (_read(os.path.join(d, "class")) or "").lower().startswith("0x03"):
            continue
        drv = os.path.basename(os.path.realpath(os.path.join(d, "driver"))) if os.path.exists(os.path.join(d, "driver")) else ""
        if drv not in DRIVERS:
            continue
        try:
            render = sorted(x for x in os.listdir(os.path.join(d, "drm")) if re.fullmatch(r"renderD\d+", x))
        except OSError:
            render = []
        render = render[0] if render else None
        if render is None or not os.access(os.path.join(dev, "dri", render), os.R_OK | os.W_OK):
            continue                             # (no compute node, or one this process may not open: not its GPU)
        device, rev = _int(_read(os.path.join(d, "device"))) or 0, _int(_read(os.path.join(d, "revision"))) or 0
        out.append(dict(bdf=n.lower(), device=device, revision=rev, driver=drv, render=render,
                        uuid=uuid_from_pci(0x8086, device, rev, n)))
    return out


def procs(bdfs: list[str], proc: str | None = None) -> dict[str, list[dict]]:
    """{bdf: [{pid, mem_gb}]}: the processes with device memory on these cards, from their DRM files' fdinfo (one entry
    per process; a client's memory counted once however many descriptors share it). Only processes this user may read."""
    proc = proc or PROC
    want = {b.lower() for b in bdfs}
    per: dict[str, dict[int, dict[str, float]]] = {b: {} for b in want}
    try:
        pids = [p for p in os.listdir(proc) if p.isdigit()]
    except OSError:
        return {b: [] for b in want}
    for pid in pids:
        fdd = os.path.join(proc, pid, "fd")
        try:
            fds = os.listdir(fdd)
        except OSError:
            continue
        for fd in fds:
            try:
                if not os.readlink(os.path.join(fdd, fd)).startswith("/dev/dri/"):
                    continue
            except OSError:
                continue
            info = _read(os.path.join(proc, pid, "fdinfo", fd)) or ""
            kv = {}
            for ln in info.splitlines():
                k, _, v = ln.partition(":")
                kv[k.strip()] = v.strip()
            if kv.get("drm-driver") not in DRIVERS or (kv.get("drm-pdev") or "").lower() not in want:
                continue
            kib = 0.0
            for k, v in kv.items():
                if re.fullmatch(r"drm-total-(vram|local)\d+", k):
                    num = _int(v.split()[0]) if v else None
                    unit = v.split()[1] if len(v.split()) > 1 else ""
                    kib += (num or 0) * {"": 1 / 1024, "KiB": 1, "MiB": 1024, "GiB": 1024 * 1024}.get(unit, 1)
            per[kv["drm-pdev"].lower()].setdefault(int(pid), {})[kv.get("drm-client-id") or f"fd{fd}"] = kib
    return {b: [dict(pid=pid, mem_gb=sum(c.values()) / (1 << 20)) for pid, c in sorted(ps.items()) if sum(c.values()) > 0]
            for b, ps in per.items()}


def _smi_devices(run=None) -> dict[str, dict]:
    """xpu-smi's devices by PCI address: {bdf: {id, uuid, name, total_gb, free_gb}}; {} without it."""
    from . import xpusmi
    import time
    if run is None:
        if time.monotonic() < xpusmi._down["until"]:
            return {}
        run = xpusmi._run
    try:
        lst = json.loads(run(["discovery", "-j"]) or "{}").get("device_list") or []
    except (ValueError, AttributeError):
        return {}
    out = {}
    for d in lst:
        bdf, i = str(d.get("pci_bdf_address") or "").lower(), d.get("device_id")
        if _bdf(bdf) is None or not isinstance(i, int):
            continue
        r = dict(id=i, uuid=str(d.get("uuid") or "").strip().lower() or None,
                 name=str(d.get("device_name") or "").strip() or None, total_gb=None, free_gb=None)
        try:
            one = json.loads(run(["discovery", "-d", str(i), "-j"]) or "{}")
        except ValueError:
            one = {}
        tot, free = _int(one.get("memory_physical_size_byte")), _int(one.get("memory_free_size_byte"))
        r["total_gb"] = None if tot is None else tot / (1 << 30)
        r["free_gb"] = None if free is None or tot is None else min(free, tot) / (1 << 30)
        out[bdf] = r
    return out


_kept: dict = {}                        # {the cards' PCI addresses: xpu-smi's last answer for them (uuid, name)}


def table(root: str | None = None, dev: str | None = None, proc: str | None = None, run=None) -> list[dict]:
    """gpulock.gpu_table's rows for this machine's Intel GPUs: [{index, uuid, name, used_gb, free_gb, total_gb, procs,
    vendor "intel", bdf}]. [] without one. Memory from xpu-smi (None without it); run: xpu-smi's stand-in (tests)."""
    cs = cards(root, dev)
    if not cs:
        return []
    smi = _smi_devices(run)
    if run is None:                              # xpu-smi itself: its last answer for these cards stands while it does
        key = tuple(c["bdf"] for c in cs)        # not answer (one time-out = 60 s without it, xpusmi._down) - else a
        if smi:                                  # card it leaves out (integrated graphics) came back as GPU 0 for that
            _kept.clear()                        # minute and renumbered the others under the queue: two jobs given
            _kept[key] = {b: dict(uuid=d.get("uuid"), name=d.get("name")) for b, d in smi.items()}   # "GPU 0"
        else:
            smi = _kept.get(key) or {}
    if smi:
        cs = [c for c in cs if c["bdf"] in smi]  # (the devices Level Zero supports)
    pr = procs([c["bdf"] for c in cs], proc)
    rows = []
    for c in cs:
        s = smi.get(c["bdf"]) or {}
        tot, free = s.get("total_gb"), s.get("free_gb")
        rows.append(dict(index=len(rows), uuid=s.get("uuid") or c["uuid"], name=s.get("name") or f"Intel GPU {c['device']:#06x}",
                         used_gb=None if tot is None or free is None else tot - free, free_gb=free, total_gb=tot,
                         procs=pr.get(c["bdf"], []), vendor="intel", bdf=c["bdf"]))
    return rows
