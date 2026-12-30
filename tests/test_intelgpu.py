# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Intel GPUs in the machine's GPU table without nvidia-smi (intelgpu.py): the cards from a fake copy of the PCI devices'
sysfs files, their processes' memory from a fake /proc (DRM fdinfo as the xe driver writes it), names / memory / UUIDs
from a stand-in for xpu-smi. The identities are those an Arc Pro B70 gave (xpu-smi, PyTorch 2.16 +xpu, sysfs). CPU only.

    pytest -q tests/test_intelgpu.py
"""
import json
import os
import sys

import pytest

from celeris import intelgpu

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="a Linux sysfs / procfs tree (symbolic links)")

B70_SMI = "00000000-0000-0023-0000-0000e2238086"         # xpu-smi discovery's uuid of the B70 at 0000:23:00.0
B70_TORCH = "868023e2-0000-0000-2300-000000000000"       # torch.xpu.get_device_properties(0).uuid of the same card


def _w(path, text):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def fake_tree(tmp_path, cards=None):
    """sysfs + /dev: cards [(bdf, vendor, class, driver, device, revision, render minor or None, openable)]."""
    sysfs, dev = tmp_path / "sys", tmp_path / "dev"
    cards = cards if cards is not None else [
        ("0000:5a:00.0", "0x8086", "0x030000", "xe", "0xe223", "0x00", 129, True),     # a second B70
        ("0000:23:00.0", "0x8086", "0x030000", "xe", "0xe223", "0x00", 128, True),     # the B70 (first in PCI order)
        ("0000:00:02.0", "0x8086", "0x030000", "i915", "0x4680", "0x0c", 130, False),  # an iGPU this process cannot open
        ("0000:f1:00.0", "0x10de", "0x030000", "nvidia", "0x2b85", "0xa1", 131, True),  # an NVIDIA card
        ("0000:00:14.0", "0x8086", "0x0c0330", "xhci_hcd", "0x7ae0", "0x11", None, True),  # not a display device
    ]
    for bdf, ven, cls, drv, devid, rev, minor, ok in cards:
        d = sysfs / "bus" / "pci" / "devices" / bdf
        _w(d / "vendor", ven + "\n")
        _w(d / "class", cls + "\n")
        _w(d / "device", devid + "\n")
        _w(d / "revision", rev + "\n")
        drvdir = sysfs / "bus" / "pci" / "drivers" / drv
        os.makedirs(drvdir, exist_ok=True)
        os.symlink(drvdir, d / "driver")
        if minor is not None:
            os.makedirs(d / "drm" / f"card{minor - 128}", exist_ok=True)
            os.makedirs(d / "drm" / f"renderD{minor}", exist_ok=True)
            if ok:
                _w(dev / "dri" / f"renderD{minor}", "")
    return str(sysfs), str(dev)


def fake_proc(tmp_path, files):
    """/proc: files [(pid, fd, target, fdinfo text)]."""
    proc = tmp_path / "proc"
    for pid, fd, target, info in files:
        os.makedirs(proc / str(pid) / "fd", exist_ok=True)
        os.symlink(target, proc / str(pid) / "fd" / str(fd))
        _w(proc / str(pid) / "fdinfo" / str(fd), info)
    os.makedirs(proc / "self", exist_ok=True)          # (not a process number: skipped)
    return str(proc)


def _fdinfo(pdev, client, vram_kib, driver="xe"):
    return (f"pos:\t0\nflags:\t02100002\nmnt_id:\t30\nino:\t1218\ndrm-driver:\t{driver}\ndrm-client-id:\t{client}\n"
            f"drm-pdev:\t{pdev}\ndrm-total-system:\t0\ndrm-total-gtt:\t73896 KiB\ndrm-total-vram0:\t{vram_kib} KiB\n"
            f"drm-resident-vram0:\t{vram_kib} KiB\ndrm-cycles-ccs:\t49327\n")


def test_the_uuid_from_pci_is_level_zeros_as_xpu_smi_and_torch_report_it():
    assert intelgpu.uuid_from_pci(0x8086, 0xe223, 0, "0000:23:00.0") == B70_SMI
    assert intelgpu.torch_uuid(B70_TORCH) == B70_SMI
    assert intelgpu.torch_uuid(B70_TORCH.replace("-", "").upper()) == B70_SMI
    two = intelgpu.uuid_from_pci(0x8086, 0xe223, 0, "0000:5a:00.0")
    assert two != B70_SMI and two.endswith("e2238086")                  # two cards of one model: two identities
    assert intelgpu.uuid_from_pci(0x8086, 0xe223, 0, "not-an-address") is None
    assert intelgpu.torch_uuid("arc-0") is None and intelgpu.torch_uuid(None) is None


def test_the_cards_are_intels_display_devices_this_process_may_open_in_pci_order(tmp_path):
    sysfs, dev = fake_tree(tmp_path)
    cs = intelgpu.cards(sysfs, dev)
    assert [c["bdf"] for c in cs] == ["0000:23:00.0", "0000:5a:00.0"]
    assert cs[0]["uuid"] == B70_SMI and cs[0]["render"] == "renderD128" and cs[0]["driver"] == "xe"
    assert intelgpu.cards(str(tmp_path / "nothing"), dev) == []


def test_each_process_s_device_memory_counted_once_per_client(tmp_path):
    proc = fake_proc(tmp_path, [
        (4242, 5, "/dev/dri/renderD128", _fdinfo("0000:23:00.0", 8508, 2342984)),      # a job: its working client ...
        (4242, 6, "/dev/dri/renderD128", _fdinfo("0000:23:00.0", 8508, 2342984)),      # ... the same client again (dup)
        (4242, 7, "/dev/dri/renderD128", _fdinfo("0000:23:00.0", 8506, 156)),          # ... and a second, small one
        (4242, 8, "/tmp/x.log", "pos:\t0\n"),                                           # not a DRM file
        (5151, 3, "/dev/dri/renderD129", _fdinfo("0000:5a:00.0", 9001, 1048576)),       # another card's process
        (6161, 3, "/dev/dri/card2", _fdinfo("0000:f1:00.0", 77, 1048576, driver="nvidia")),   # another driver's
        (7171, 3, "/dev/dri/renderD128", _fdinfo("0000:23:00.0", 12, 0)),               # a client without memory
    ])
    got = intelgpu.procs(["0000:23:00.0", "0000:5A:00.0"], proc)
    assert [p["pid"] for p in got["0000:23:00.0"]] == [4242]
    assert got["0000:23:00.0"][0]["mem_gb"] == pytest.approx((2342984 + 156) / 2 ** 20)
    assert got["0000:5a:00.0"] == [dict(pid=5151, mem_gb=1.0)]


def _smi(devices):
    """xpu-smi's stand-in: discovery -j (the list) and discovery -d N -j (one device), as the B70's tool answered."""
    def run(args):
        if args == ["discovery", "-j"]:
            return json.dumps(dict(device_list=[dict(device_id=i, device_name=n, pci_bdf_address=b, uuid=u,
                                                     device_type="Discrete GPU") for i, b, n, u, _, _ in devices]))
        if args[:2] == ["discovery", "-d"]:
            i = int(args[2])
            for k, b, n, u, tot, free in devices:
                if k == i:
                    return json.dumps(dict(device_id=k, pci_bdf_address=b, uuid=u, memory_physical_size_byte=tot,
                                           memory_free_size_byte=str(free)))
        return None
    return run


def test_the_table_takes_names_memory_and_the_devices_from_xpu_smi(tmp_path):
    sysfs, dev = fake_tree(tmp_path)
    proc = fake_proc(tmp_path, [(4242, 5, "/dev/dri/renderD128", _fdinfo("0000:23:00.0", 8508, 2 * 2 ** 20))])
    run = _smi([(0, "0000:23:00.0", "Intel(R) Arc(TM) Pro B70 Graphics", B70_SMI, 34242297856, 31012048896)])
    rows = intelgpu.table(sysfs, dev, proc, run=run)
    assert len(rows) == 1                                                # (the card xpu-smi does not list is left out)
    r = rows[0]
    assert (r["index"], r["uuid"], r["vendor"], r["bdf"]) == (0, B70_SMI, "intel", "0000:23:00.0")
    assert r["name"] == "Intel(R) Arc(TM) Pro B70 Graphics"
    assert r["total_gb"] == pytest.approx(31.890625) and r["free_gb"] == pytest.approx(28.882, abs=1e-3)
    assert r["used_gb"] == pytest.approx(r["total_gb"] - r["free_gb"])
    assert r["procs"] == [dict(pid=4242, mem_gb=2.0)]


def test_without_xpu_smi_every_card_by_its_pci_identity(tmp_path):
    sysfs, dev = fake_tree(tmp_path)
    proc = fake_proc(tmp_path, [])
    rows = intelgpu.table(sysfs, dev, proc, run=lambda args: None)
    assert [(r["index"], r["bdf"]) for r in rows] == [(0, "0000:23:00.0"), (1, "0000:5a:00.0")]
    assert rows[0]["uuid"] == B70_SMI and rows[0]["name"] == "Intel GPU 0xe223"
    assert all(r["total_gb"] is None and r["free_gb"] is None and r["used_gb"] is None and r["procs"] == [] for r in rows)
    assert len({r["uuid"] for r in rows}) == 2


def test_no_intel_card_no_rows(tmp_path):
    sysfs, dev = fake_tree(tmp_path, cards=[("0000:f1:00.0", "0x10de", "0x030000", "nvidia", "0x2b85", "0xa1", 131, True)])
    called = []
    assert intelgpu.table(sysfs, dev, str(tmp_path / "proc"), run=lambda a: called.append(a)) == []
    assert called == []                                                  # (xpu-smi is not asked)


def test_a_time_out_of_xpu_smi_does_not_renumber_the_cards(tmp_path, monkeypatch):
    """xpu-smi leaves a card out (integrated graphics at 00:02.0) and the discrete card is GPU 0. One time-out of
    xpu-smi (60 s without it) brought the left-out card back as GPU 0 and made the discrete one GPU 1, under another
    ledger name for "GPU 0": two jobs of the queue were both given GPU 0. The last answer stands meanwhile."""
    import time
    from celeris import xpusmi
    sysfs, dev = fake_tree(tmp_path, cards=[
        ("0000:00:02.0", "0x8086", "0x030000", "i915", "0x4680", "0x0c", 128, True),
        ("0000:03:00.0", "0x8086", "0x030000", "xe", "0xe223", "0x00", 129, True)])
    proc = fake_proc(tmp_path, [])
    arc = intelgpu.uuid_from_pci(0x8086, 0xe223, 0, "0000:03:00.0")
    run = _smi([(0, "0000:03:00.0", "Intel(R) Arc(TM) Pro B70 Graphics", arc, 34242297856, 31012048896)])
    monkeypatch.setattr(intelgpu, "_kept", {}, raising=False)
    monkeypatch.setattr(xpusmi, "_down", dict(xpusmi._down, until=0.0))
    monkeypatch.setattr(xpusmi, "_run", run)
    up = intelgpu.table(sysfs, dev, proc)
    assert [(r["index"], r["uuid"], r["bdf"]) for r in up] == [(0, arc, "0000:03:00.0")]
    monkeypatch.setattr(xpusmi, "_down", dict(xpusmi._down, until=time.monotonic() + 60.0))     # it timed out once
    down = intelgpu.table(sysfs, dev, proc)
    assert [(r["index"], r["uuid"], r["bdf"], r["name"]) for r in down] == \
        [(0, arc, "0000:03:00.0", "Intel(R) Arc(TM) Pro B70 Graphics")]
    assert down[0]["total_gb"] is None                                   # (no memory figures without it)
    monkeypatch.setattr(intelgpu, "_kept", {}, raising=False)                           # never answered: every card, as before
    assert [r["bdf"] for r in intelgpu.table(sysfs, dev, proc)] == ["0000:00:02.0", "0000:03:00.0"]
