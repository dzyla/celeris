# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MIG slices in the ledger, the queue and the monitor. nvidia-smi is tests/fake_gpu/nvidia-smi answering what a Slurm job on an
A100 MIG slice of a shared cluster really got (driver 590.48): --query-gpu has only the whole card, -L only the job's own slices,
-q -x each slice's memory and processes without a UUID. CPU only.

    pytest -q tests/test_gpulock_mig.py
"""
import json
import os
import sys

import pytest

from celeris import gpu, gpulock, monitor, scheduler
from celeris.project import Project

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(REPO, "tests", "fake_gpu")
CARD = ["GPU-11111111-1111-1111-1111-111111111111", "GPU-22222222-2222-2222-2222-222222222222",
        "GPU-33333333-3333-3333-3333-333333333333"]
MIG_A, MIG_B, MIG_C = ("MIG-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "MIG-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
                       "MIG-cccccccc-cccc-cccc-cccc-cccccccccccc")


@pytest.fixture(autouse=True)
def _a_ledger(request):
    """Windows has no GPU ledger (docs/portability.md): there only the tests that need none run."""
    if sys.platform == "win32" and request.node.originalname not in {"test_no_slices_nothing_is_changed", "test_budget_comes_from_the_slice_torch_reports"}:
        pytest.skip("no GPU ledger on Windows")


def _cards(mig=("Enabled", "Enabled", "Enabled"), used=(177, 177, 177)):
    return [{"index": i, "uuid": CARD[i], "name": "NVIDIA A100-PCIE-40GB", "memory.used": used[i], "memory.free": 40265 - used[i],
             "memory.total": 40960, "utilization.gpu": "[N/A]", "temperature.gpu": 30, "power.draw": 35.0, "power.limit": 250.0,
             "mig.mode.current": mig[i]} for i in range(3)]


def _listing(slices):
    """nvidia-smi -L: {card: [(device, uuid)]}."""
    out = []
    for i in range(3):
        out.append(f"GPU {i}: NVIDIA A100-PCIE-40GB (UUID: {CARD[i]})")
        out += [f"  MIG 3g.20gb     Device  {d}: (UUID: {u})" for d, u in slices.get(i, [])]
    return "\n".join(out) + "\n"


def _xml(devices, processes=()):
    """nvidia-smi -q -x: devices {card: [(device, gi, used MiB)]}, processes [(card, gi, pid, MiB)]."""
    gs = []
    for i in range(3):
        d = "".join(f"""<mig_device><index>{n}</index><gpu_instance_id>{gi}</gpu_instance_id><compute_instance_id>0</compute_instance_id>
            <fb_memory_usage><total>20096 MiB</total><reserved>0 MiB</reserved><used>{u} MiB</used><free>{20096 - u} MiB</free></fb_memory_usage>
            <bar1_memory_usage><total>12210 MiB</total><used>0 MiB</used><free>12210 MiB</free></bar1_memory_usage></mig_device>"""
                    for n, gi, u in devices.get(i, [])) or "None"
        p = "".join(f"""<process_info><gpu_instance_id>{gi}</gpu_instance_id><compute_instance_id>0</compute_instance_id><pid>{pid}</pid>
            <type>C</type><process_name>python</process_name><used_memory>{m} MiB</used_memory></process_info>"""
                    for c, gi, pid, m in processes if c == i)
        gs.append(f"<gpu id='{i}'><mig_devices>{d}</mig_devices><uuid>{CARD[i]}</uuid><processes>{p}</processes></gpu>")
    return f"<?xml version='1.0'?><nvidia_smi_log><driver_version>590.48.01</driver_version>{''.join(gs)}</nvidia_smi_log>"


@pytest.fixture
def smi(tmp_path, monkeypatch):
    f = tmp_path / "smi.json"

    def state(cards=None, slices=None, devices=None, processes=(), apps=(), xml=None):
        slices = {0: [(0, MIG_A)]} if slices is None else slices
        devices = {c: [(d, d + 1, 89) for d, _ in v] for c, v in slices.items()} if devices is None else devices
        f.write_text(json.dumps(dict(gpus=_cards() if cards is None else cards, apps=list(apps), L=_listing(slices),
                                     xml=_xml(devices, processes) if xml is None else xml)), encoding="utf-8")
        gpulock._table.clear()
    state()
    monkeypatch.setenv("FAKE_SMI_FILE", str(f))
    monkeypatch.setenv("PATH", FAKE + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CELERIS_GPU_LOCKS", str(tmp_path / "locks"))
    monkeypatch.setenv("PYTHONPATH", REPO)
    monkeypatch.setenv("FAKE_JOB_PYTHON", sys.executable)
    for k in ("CELERIS_GPU_HELD", "CELERIS_GPU_SHARE", "CUDA_VISIBLE_DEVICES",
              "CELERIS_GPU_MAP", "CELERIS_QUEUE_GPUS", "CELERIS_GPUS", "CELERIS_MIG_PICKED",
              "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        # (CELERIS_MIG_PICKED: gpu.settle_slices sets it in os.environ when the backend first starts in this process on
        # a machine with /dev/nvidia-caps - here from the fake MIG table - and queue_gpus then ignores
        # CUDA_VISIBLE_DEVICES in every later test. setenv first: delenv of a variable that is not set records
        # nothing, so a value set later in the test would outlive it)
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    monkeypatch.setenv("CELERIS_AMD_SYSFS", str(tmp_path / "no_amd"))
    monkeypatch.setenv("CELERIS_XPU_SYSFS", str(tmp_path / "no_intel"))
    monkeypatch.setenv("CELERIS_NO_XPU_SMI", "1")
    if not gpu.nvidia_ours():                    # (the suite run in an XPU / ROCm build: the fake cards are its GPUs,
        monkeypatch.setenv("FAKE_NVIDIA_OURS", "1")              # in the job processes a test starts too: fakejob.py)
    monkeypatch.setattr(gpu, "nvidia_ours", lambda: True)
    gpulock._checked.clear()
    scheduler._nvidia_index.cache_clear()
    yield state
    led = gpulock.ledger()
    if led is not None:
        for k in list(led._tickets):
            led.drop_ticket(k)
    gpulock.release_process_holds()
    gpulock._table.clear()
    scheduler._nvidia_index.cache_clear()


def test_a_slice_is_a_gpu_with_its_own_uuid_and_memory(smi):
    """As on the shared cluster: the job's slice on card 0, cards 1 and 2 in MIG mode with nothing for this job: not GPUs here."""
    t = gpulock.gpu_table(0.0)
    assert [r["uuid"] for r in t] == [MIG_A] and t[0]["index"] == 0 and t[0]["parent_uuid"] == CARD[0]
    assert t[0]["name"] == "NVIDIA A100-PCIE-40GB MIG 3g.20gb"
    assert abs(t[0]["total_gb"] - 19.625) < 0.01 and t[0]["used_gb"] < 0.1              # not the card's 40 GB
    assert gpulock.uuid_of_index(0, t) == MIG_A
    assert gpulock.index_of_uuid(MIG_A, t) == 0
    assert gpulock.index_of_uuid(CARD[0], t) == 0                                         # what torch reports, with GPU-
    assert gpulock.index_of_uuid(CARD[0].removeprefix("GPU-"), t) == 0                    # ... and without
    assert gpulock.index_of_uuid(CARD[1], t) is None                                      # a card this job has nothing of


def test_no_card_in_mig_mode_is_as_before(smi):
    smi(cards=_cards(mig=("Disabled",) * 3), slices={}, apps=[dict(pid=7, gpu_uuid=CARD[1], used_memory=2048)])
    t = gpulock.gpu_table(0.0)
    assert [(r["index"], r["uuid"]) for r in t] == [(0, CARD[0]), (1, CARD[1]), (2, CARD[2])]
    assert abs(t[0]["total_gb"] - 40) < 0.01 and "parent_uuid" not in t[0]
    assert t[1]["procs"] == [dict(pid=7, mem_gb=2.0)]
    assert gpulock.cuda_ids([0, 2], t) == "0,2"
    assert [g["index"] for g in monitor.gpu_sample()] == [0, 1, 2]
    assert scheduler.one_slice([0, 2]) == [0, 2]


def test_a_driver_without_the_mig_field(smi, tmp_path, monkeypatch):
    """A row of [N/A] in that column (the stand-in's answer to a field it does not hold) is no MIG."""
    cards = _cards()
    for c in cards:
        c.pop("mig.mode.current")
    smi(cards=cards, slices={})
    assert [r["uuid"] for r in gpulock.gpu_table(0.0)] == CARD


def test_two_slices_of_one_card_have_a_slot_each(smi):
    """Each with its own slot; jobs_per_gpu 1 on one slice still waits."""
    smi(slices={0: [(0, MIG_A), (1, MIG_B)], 2: [(0, MIG_C)]})
    t = gpulock.gpu_table(0.0)
    assert [(r["index"], r["uuid"], r["parent_uuid"]) for r in t] == [(0, MIG_A, CARD[0]), (1, MIG_B, CARD[0]), (2, MIG_C, CARD[2])]
    led = gpulock.ledger()
    a = gpulock.process_hold(uuids=[MIG_A], label="a", limit=1, timeout=1.0)
    b = gpulock.process_hold(uuids=[MIG_B], label="b", limit=1, timeout=1.0)
    assert a.uuids == [MIG_A] and b.uuids == [MIG_B]
    assert sorted(os.listdir(os.path.join(led.dir, "gpus"))) == sorted([MIG_A, MIG_B])
    assert [g["used"] for g in led.snapshot()["gpus"]] == [1, 1, 0]
    gpulock.release_process_holds(a)
    gpulock.release_process_holds(b)


def test_one_slice_waits_and_shares_as_a_card_does(smi):
    led = gpulock.ledger()
    a = gpulock.process_hold(uuids=[MIG_A], label="a", limit=2, timeout=1.0)
    assert a.share == 2
    b, why = led.claim("b", dict(job="b"), [0], lambda use, free, later: [0] if use[0] < 2 else None, 2, ticket=False)
    assert b is not None
    c, why = led.claim("c", dict(job="c"), [0], lambda use, free, later: [0] if use[0] < 2 else None, 2, ticket=False)
    assert c is None and why.startswith("GPU 0: a")
    b.release()
    gpulock.release_process_holds(a)


def test_a_neighbours_memory_on_the_card_is_not_another_program(smi):
    """Other slices' use shows in the card's row (used 30 GB) and in nothing of this slice's."""
    smi(cards=_cards(used=(30000, 177, 177)))
    led = gpulock.ledger()
    v = led.snapshot()["gpus"][0]
    assert v["foreign"] == [] and v["total_gb"] < 20
    h = gpulock.process_hold(uuids=[MIG_A], label="a", limit=1, timeout=1.0)
    assert h.uuids == [MIG_A]
    gpulock.release_process_holds(h)


def test_the_slices_own_programs_count_and_the_neighbours_do_not(smi):
    pid = os.getppid()
    smi(slices={0: [(0, MIG_A), (1, MIG_B)]}, processes=[(0, 1, pid, 2254), (0, 2, 999999, 8000)])
    t = gpulock.gpu_table(0.0)
    assert [p["pid"] for p in t[0]["procs"]] == [pid] and [p["pid"] for p in t[1]["procs"]] == [999999]
    snap = gpulock.ledger().snapshot()["gpus"]
    assert [f["pid"] for f in snap[0]["foreign"]] == [pid] and snap[0]["foreign"][0]["mem_gb"] == pytest.approx(2.2, abs=0.05)
    with pytest.raises(gpulock.GpuBusy):
        gpulock.process_hold(uuids=[MIG_A], label="x", limit=1, timeout=0.1)
    assert gpulock.process_hold(uuids=[MIG_A], label="x", limit=1, timeout=0.1, busy_ok=True) is not None


def test_a_full_slice_takes_no_further_job(smi):
    """The 4 GB a job needs to join reads the slice: the card's 20 GB left would have let it in."""
    a = gpulock.process_hold(uuids=[MIG_A], label="a", limit=2, timeout=1.0)
    smi(cards=_cards(used=(18000, 177, 177)), devices={0: [(0, 1, 18000)]}, processes=[(0, 1, os.getpid(), 17900)])
    assert gpulock.gpu_table(0.0)[0]["free_gb"] < 4
    assert scheduler.free_gb_nvidia(0) < 4
    seen = {}

    def choose(use, free_gb, later):
        seen.update(free_gb)
        return None
    b, _ = gpulock.ledger().claim("b", dict(job="b"), [0], choose, 2, ticket=False)
    assert b is None and seen[0] < 4
    gpulock.release_process_holds(a)


def test_numbers_and_uuids_in_the_environment(smi, monkeypatch):
    smi(slices={0: [(0, MIG_A), (1, MIG_B)]})
    t = gpulock.gpu_table(0.0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", MIG_B)
    assert gpulock.visible_indices(t) == [1]
    assert scheduler.queue_gpus() == [1]
    assert gpulock.slice_of(0, CARD[0].removeprefix("GPU-"), t) == MIG_B            # torch reports the card
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")                                  # what Slurm gave on the cluster
    assert gpulock.visible_indices(t) == [0] and scheduler.queue_gpus() == [0]
    assert gpulock.slice_of(0, CARD[0].removeprefix("GPU-"), t) == MIG_A
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert scheduler.queue_gpus() == [0, 1]                                          # no list: every slice it may use
    monkeypatch.setenv("CELERIS_GPU_MAP", MIG_B)
    assert gpu.local(1) == 0 and gpulock.visible_indices(t) == [1]
    monkeypatch.setenv("CELERIS_GPU_MAP", "1")
    assert gpu.local(1) == 0
    assert gpulock.cuda_ids([1], t) == MIG_B
    inv = scheduler.gpu_inventory(2)
    assert [x["name"] for x in inv] == ["NVIDIA A100-PCIE-40GB MIG 3g.20gb"] * 2 and inv[0]["total_gb"] < 20


def test_a_job_gets_one_slice_and_says_it_by_uuid(smi, tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler.sys, "executable", os.path.join(FAKE, "python"))
    smi(slices={0: [(0, MIG_A), (1, MIG_B)]})
    assert scheduler.one_slice([0, 1]) == [0]
    a = Project(str(tmp_path / "A"))
    j = a.new_job("Refine3D", dict(sleep_s=0, gpus="0,1"), [], "")
    a.set_status(j, "queued", {})
    j = a.job(j.id)
    placed = scheduler.claim_job(a, j, [0, 1])
    assert placed.gpus == [0] and placed.hold.uuids == [MIG_A]               # not a slot on a slice it could not see
    proc = scheduler.start(a, j, gpus=placed.gpus, hold=placed.hold)
    proc.wait(timeout=60)
    with open(os.path.join(a.job(j.id).path, "job_env.json"), encoding="utf-8") as f:
        e = json.load(f)
    assert e["CUDA_VISIBLE_DEVICES"] == MIG_A


def test_a_process_is_told_its_one_slice_before_cuda_starts(smi, tmp_path, monkeypatch, capsys):
    """Measured on the shared cluster, one slice: unset or "0,1": torch counts 3 / 2 devices, CUDA 1, every GPU call fails."""
    caps = tmp_path / "caps"
    caps.mkdir()
    monkeypatch.setattr(gpu, "_CAPS", str(caps))
    for k in ("CELERIS_MIG_PICKED", "CUDA_VISIBLE_DEVICES"):                    # (set and removed: put back at the end)
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    smi(slices={0: [(0, MIG_A), (1, MIG_B)]})
    gpu.settle_slices()                                                         # unset: the first
    assert os.environ["CUDA_VISIBLE_DEVICES"] == MIG_A and os.environ["CELERIS_MIG_PICKED"] == "1"
    assert "one slice" in capsys.readouterr().out
    assert scheduler.queue_gpus() == [0, 1]                                     # the queue still places on all of them
    monkeypatch.delenv("CELERIS_MIG_PICKED")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    gpu.settle_slices()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == MIG_B                          # a number of ours: its slice
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{MIG_B},{MIG_A}")
    gpu.settle_slices()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == MIG_B
    monkeypatch.delenv("CELERIS_MIG_PICKED")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")                             # Slurm's: one device, left alone
    capsys.readouterr()
    gpu.settle_slices()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and "CELERIS_MIG_PICKED" not in os.environ
    assert "[gpu]" not in capsys.readouterr().out


def test_no_slices_nothing_is_changed(smi, tmp_path, monkeypatch):
    caps = tmp_path / "caps"
    caps.mkdir()
    monkeypatch.setattr(gpu, "_CAPS", str(caps))
    monkeypatch.setenv("CELERIS_MIG_PICKED", "")
    monkeypatch.delenv("CELERIS_MIG_PICKED")
    smi(cards=_cards(mig=("Disabled",) * 3), slices={})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    gpu.settle_slices()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1" and "CELERIS_MIG_PICKED" not in os.environ
    monkeypatch.setattr(gpu, "_CAPS", str(tmp_path / "absent"))                 # no capabilities: nvidia-smi is not asked
    monkeypatch.delenv("PATH")
    gpu.settle_slices()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_monitor_shows_the_slice(smi, tmp_path, monkeypatch):
    smi(processes=[(0, 1, 4242, 2254)], cards=_cards(used=(2400, 177, 177)), devices={0: [(0, 1, 2300)]})
    g = monitor.gpu_sample()
    assert [x["index"] for x in g] == [0] and g[0]["name"].endswith("MIG 3g.20gb")
    assert g[0]["mem_total_gb"] == pytest.approx(19.62, abs=0.01) and g[0]["mem_used_gb"] == pytest.approx(2.25, abs=0.01)
    assert g[0]["util"] is None and g[0]["temp_c"] == 30.0                      # temperature, power: the card's
    assert [p["pid"] for p in g[0]["procs"]] == [4242]
    assert [x["index"] for x in monitor.gpu_sample("0")] == [0]                 # a Slurm job's CUDA_VISIBLE_DEVICES
    assert [x["index"] for x in monitor.gpu_sample(MIG_A)] == [0]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    s = monitor.NodeSampler(str(tmp_path / "r.json")).sample()
    assert s["gpus"][0]["mem_total_gb"] < 20


def test_without_the_xml_a_slice_is_still_named(smi):
    """-q -x unusable: names and numbers from -L, memory unknown, the card's compute processes on its one slice."""
    smi(xml="", apps=[dict(pid=7, gpu_uuid=CARD[0], used_memory=1024)])
    t = gpulock.gpu_table(0.0)
    assert t[0]["uuid"] == MIG_A and t[0]["total_gb"] is None and t[0]["procs"] == [dict(pid=7, mem_gb=1.0)]
    assert scheduler.free_gb_nvidia(0) == 99.0


def test_budget_comes_from_the_slice_torch_reports(monkeypatch):
    """engine reads the backend, which has the slice's memory (19.625 GiB on the A100's 3g.20gb): nothing from the card."""
    from celeris import engine
    total = int(19.625 * 2**30)
    monkeypatch.setenv("CELERIS_GPU_SHARE", "2")
    assert engine.gpu_share(total) / 2**30 == pytest.approx(8.83, abs=0.01)     # measured on the slice
