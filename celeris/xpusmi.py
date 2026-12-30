# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Intel GPUs for the dashboard's monitor, from xpu-smi (no GPU context in the dashboard process, no root):

    xpu-smi dump --device -1 --metrics ... --number 1     one CSV table: utilisation (busiest engine), memory, temperature,
                                                          power, name, uuid, PCI address of every Intel GPU (~1.2 s: it
                                                          samples the engine counters over that time)
    xpu-smi ps -j                                         per process: device, device memory (KiB), engine shares from fdinfo

Where a sensor is missing the field is None, never a guess: a temperature of 0 (the B70's xpu-smi answer) is read from the
driver's hwmon files instead (hottest "pkg" sensor), a missing power draw from the card's energy counter between two
samples. Without xpu-smi (or when it fails or takes longer than TIMEOUT_S) the answer is [] and the tool is not asked again for
RETRY_S - the panel never waits on it. `run` / `sysfs` point at stand-ins (tests/test_gpupanel.py)."""
from __future__ import annotations

import glob
import json
import os
import subprocess
import time

TIMEOUT_S = 6.0
FIRST_WAIT_S = 2.0    # cached(): how long the very first call waits for its refresh (later calls never wait)
RETRY_S = 60.0
METRICS = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,name,uuid,pci.bus_id"
SYS = "/sys"

_down = {"until": 0.0}
_energy: dict[str, tuple[float, float]] = {}        # bus id -> (time, energy in uJ)


def _num(x):
    try:
        return float(str(x).strip())
    except (TypeError, ValueError):                 # "N/A"
        return None


def _run(args: list[str]) -> str | None:
    if os.environ.get("CELERIS_NO_XPU_SMI"):         # (tests: the machine's own Intel GPU is not theirs)
        return None
    try:
        r = subprocess.run(["xpu-smi", *args], capture_output=True, text=True, timeout=TIMEOUT_S, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        _down["until"] = time.monotonic() + RETRY_S
        return None
    except (OSError, subprocess.SubprocessError):   # hung or broken: skip it for a while
        _down["until"] = time.monotonic() + RETRY_S
        return None
    if r.returncode != 0:                           # no driver, no permission: not asked again for a while
        _down["until"] = time.monotonic() + RETRY_S
        return None
    return r.stdout


def parse_dump(text: str) -> list[dict]:
    """The rows of `xpu-smi dump` (CSV with a header of "field (unit)" names) as {field: value string}."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        return []
    head = [h.split(" (")[0].strip() for h in lines[0].split(", ")]
    out = []
    for ln in lines[1:]:
        v = [x.strip() for x in ln.split(", ")]
        if len(v) < len(head):
            continue
        if len(v) > len(head):                      # a name with ", " in it: the fields around it are fixed
            k = head.index("name") if "name" in head else 0
            extra = len(v) - len(head)
            v = v[:k] + [", ".join(v[k:k + extra + 1])] + v[k + extra + 1:]
        out.append(dict(zip(head, v)))
    return out


def parse_ps(text: str) -> dict[int, list[dict]]:
    """`xpu-smi ps -j`: {device index: [{pid, mem_gb, compute_pct}]}."""
    try:
        rows = json.loads(text).get("device_util_by_proc_list") or []
    except (ValueError, AttributeError):
        return {}
    out: dict[int, list[dict]] = {}
    for r in rows:
        try:
            pid, dev = int(r["process_id"]), int(r["device_id"])
        except (KeyError, TypeError, ValueError):
            continue
        mem = _num(r.get("mem_size"))
        out.setdefault(dev, []).append(dict(pid=pid, mem_gb=None if mem is None else round(mem / (1 << 20), 2),
                                            engine_pct=_num(r.get("compute_pct"))))
    return out


def _hwmon(bus: str, root: str) -> str | None:
    """The hwmon folder of the PCI device with this bus id (xpu-smi: 0000:23:00.0)."""
    hits = glob.glob(os.path.join(root, "bus/pci/devices", bus.lower(), "hwmon", "hwmon*"))
    return hits[0] if hits else None


def _sensor(d: str, name: str) -> float | None:
    try:
        with open(os.path.join(d, name), encoding="utf-8") as f:
            return float(f.read().strip())
    except (OSError, ValueError):
        return None


def _pkg_temp(d: str) -> float | None:
    best = None
    for lab in glob.glob(os.path.join(d, "temp*_label")):
        try:
            with open(lab, encoding="utf-8") as f:
                if f.read().strip() != "pkg":
                    continue
        except OSError:
            continue
        t = _sensor(d, os.path.basename(lab).replace("_label", "_input"))
        if t is not None and t > 0 and (best is None or t > best):
            best = t
    return None if best is None else best / 1000


def _card_power(d: str, bus: str) -> float | None:
    """Watts from the card's energy counter (uJ) between this reading and the last one of the same device."""
    for lab in glob.glob(os.path.join(d, "energy*_label")):
        try:
            with open(lab, encoding="utf-8") as f:
                if f.read().strip() != "card":
                    continue
        except OSError:
            continue
        e = _sensor(d, os.path.basename(lab).replace("_label", "_input"))
        if e is None:
            return None
        now, prev = time.monotonic(), _energy.get(bus)
        _energy[bus] = (now, e)
        if prev and now > prev[0] and e >= prev[1]:
            return round((e - prev[1]) / 1e6 / (now - prev[0]), 1)
        return None
    return None


def table(sysfs: str | None = None, dump: str | None = None, ps: str | None = None) -> list[dict]:
    """The Intel GPUs: [{index, uuid, name, util, mem_used_gb, mem_total_gb, temp_c, power_w, power_limit_w, procs, bus,
    vendor "intel"}]; [] without xpu-smi. dump / ps: the tools' output (tests)."""
    root = sysfs or os.environ.get("CELERIS_XPU_SYSFS") or SYS
    if dump is None:
        if time.monotonic() < _down["until"]:
            return []
        dump = _run(["dump", "--device", "-1", "--metrics", METRICS, "--number", "1"])
        if dump is None:
            return []
        ps = _run(["ps", "-j"]) or ""
    procs = parse_ps(ps or "")
    gb = lambda x: None if x is None else round(x / 1024, 2)      # noqa: E731
    out = []
    for r in parse_dump(dump):
        idx = r.get("DeviceId")
        if idx is None or not str(idx).isdigit():
            continue
        bus = (r.get("pci.bus_id") or "").strip()
        d = _hwmon(bus, root) if bus else None
        temp = _num(r.get("temperature.gpu"))
        if not temp:                                # 0.00: the sensor is not there
            temp = _pkg_temp(d) if d else None
        power = _num(r.get("power.draw"))
        if power is None and d and bus:
            power = _card_power(d, bus)
        out.append(dict(index=int(idx), uuid=(r.get("uuid") or "").strip(), name=(r.get("name") or "Intel GPU").strip(),
                        util=_num(r.get("utilization.gpu")), mem_used_gb=gb(_num(r.get("memory.used"))),
                        mem_total_gb=gb(_num(r.get("memory.total"))), temp_c=temp, power_w=power,
                        power_limit_w=_num(r.get("power.limit")), procs=procs.get(int(idx), []), bus=bus, vendor="intel"))
    return out


_cache: dict = {"t": 0.0, "rows": None, "busy": False}
_clock = __import__("threading").Lock()


def cached(max_age: float = 2.5) -> list[dict]:
    """table() without making the caller wait for xpu-smi's sampling window (~1.5 s): the last answer at once, a refresh
    on a thread of its own when it is older than max_age; only the very first call waits."""
    import threading
    with _clock:
        fresh = time.monotonic() - _cache["t"] < max_age
        first = _cache["rows"] is None
        start = not fresh and not _cache["busy"]
        if start:
            _cache["busy"] = True

    def refresh():
        try:
            rows = table()
        except Exception:                        # noqa: BLE001
            rows = []
        with _clock:
            _cache.update(t=time.monotonic(), rows=rows, busy=False)
    if start:
        th = threading.Thread(target=refresh, daemon=True, name="xpu-smi")
        th.start()
        if first:
            th.join(FIRST_WAIT_S)
    with _clock:
        return [dict(r, procs=list(r["procs"])) for r in _cache["rows"] or []]
