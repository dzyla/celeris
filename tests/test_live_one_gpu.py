# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A Live session on one GPU (CPU only: the GPU's memory, its processes and its compute mode are stand-ins). Two
failures of a real-data replay on 24 GB cards:

- the one-GPU share (a third of the card, 7.06 GiB) cut the first T20S super-resolution movie's gain orientation
  check short four times with 16.4 GiB of the card free, the same way each time, and the movie chain stopped. Now the
  movie chain takes the whole card while it is alone there (engine.elastic_share), the orientation check goes to the
  CPU when the share cannot hold it, a movie out of GPU memory is made again with less memory, and the session's next
  run after such an error starts in low-memory mode;
- on a GPU in exclusive-process compute mode the movie chain and 2D side by side failed "CUDA-capable device(s)
  is/are busy or unavailable". Now nvidia-smi's compute mode is read (gpulock.gpu_table, gpu.exclusive_gpus), the
  ledger and the queue start one job per such card, and the session runs its jobs one at a time there, handing the
  GPU over (gpu_yield), with a note.

    pytest -q tests/test_live_one_gpu.py
"""
import json
import os
import sys
import weakref

import numpy as np
import pytest

from celeris import engine, gpu, gpulock, pipeline, scheduler
from celeris import livesession as L
from celeris import preprocess as pp
from celeris.project import Project

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(REPO, "tests", "fake_gpu")
UU = ["GPU-aaaaaaaa-0000", "GPU-bbbbbbbb-1111"]
CARD = int(23.53 * 2 ** 30)               # an RTX 4500 Ada as torch reports it (the replay's card)


# ------------------------------------------------------------------------------------------- exclusive-process GPUs
@pytest.fixture
def smi(tmp_path, monkeypatch):
    """Two fake GPUs from tests/fake_gpu/nvidia-smi, GPU 0 in the compute mode given, and a ledger of the test's own."""
    path = tmp_path / "smi.json"

    def state(mode0="Exclusive_Process", apps=()):
        gpus = [{"index": i, "uuid": UU[i], "name": f"Fake {i}", "memory.used": 500, "memory.free": 23500,
                 "memory.total": 24000, "compute_mode": mode0 if i == 0 else "Default"} for i in range(2)]
        path.write_text(json.dumps(dict(gpus=gpus, apps=list(apps))), encoding="utf-8")
        gpulock._table.clear()
    state()
    monkeypatch.setenv("FAKE_SMI_FILE", str(path))
    monkeypatch.setenv("PATH", FAKE + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CELERIS_GPU_LOCKS", str(tmp_path / "locks"))
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "0,1")
    monkeypatch.setenv("CELERIS_AMD_SYSFS", str(tmp_path / "no_amd"))
    for k in ("CELERIS_GPU_HELD", "CELERIS_GPU_SHARE", "CUDA_VISIBLE_DEVICES", "CELERIS_GPU_MAP", "CELERIS_VRAM_GB",
              "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", *gpulock.BATCH_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(gpu, "_backend_set_device", lambda d: None)
    monkeypatch.setattr(gpulock, "_held_local", {})
    gpulock._table.clear()
    gpulock._checked.clear()
    yield state
    led = gpulock.ledger()
    if led is not None:
        for k in list(led._tickets):
            led.drop_ticket(k)
    gpulock.release_process_holds()
    gpulock._table.clear()


def _first_fit(pool, limit):
    def choose(use, free_gb, later):
        return next(([g] for g in pool if g in use and (use[g] == 0 or use[g] < limit)), None)
    return choose


def _claim(led, name, gpus, limit, **kw):
    info = dict(job=name, job_id=None, root="/p/A", project="A")
    return led.claim(f"{gpulock.project_key('/p/A')}_{name}", info, list(gpus), _first_fit(list(gpus), limit), limit, **kw)


@pytest.mark.skipif(sys.platform == "win32", reason="no GPU ledger on Windows")
def test_compute_mode_is_read_from_nvidia_smi(smi):
    t = gpulock.gpu_table(0.0)
    assert [r["exclusive"] for r in t] == [True, False]
    assert gpu.exclusive_gpus() == {0}
    smi(mode0="Default")
    assert gpu.exclusive_gpus() == set()
    assert gpulock.exclusive_mode("E. Process") and gpulock.exclusive_mode("Exclusive_Thread")
    assert not gpulock.exclusive_mode("[N/A]") and not gpulock.exclusive_mode("Prohibited")


@pytest.mark.skipif(sys.platform == "win32", reason="no GPU ledger on Windows")
def test_the_test_machines_own_exclusive_gpus_are_not_read(smi, tmp_path, monkeypatch):
    """The GPUs of the machine the tests run on (a cluster node in exclusive-process mode) read as ordinary: the queue,
    ledger and Live tests describe their own GPUs (tests/conftest.py _no_real_exclusive_gpus); only the stand-in tool
    of tests/fake_gpu says a card is exclusive."""
    import shutil
    own = tmp_path / "node_bin"
    own.mkdir()
    shutil.copy2(os.path.join(FAKE, "nvidia-smi"), own / "nvidia-smi")      # (the same answers, from another folder)
    monkeypatch.setenv("PATH", str(own) + os.pathsep + os.environ["PATH"])
    gpulock._table.clear()
    assert [r["exclusive"] for r in gpulock.gpu_table(0.0)] == [False, False]
    assert gpu.exclusive_gpus() == set()


@pytest.mark.skipif(sys.platform == "win32", reason="no GPU ledger on Windows")
def test_ledger_serialises_an_exclusive_gpu(smi):
    """Two jobs that accept 3 per GPU (a Live session's share) on GPU 0 in exclusive-process mode: the second waits
    and says why; the first holds the card alone (share 1: its whole memory). A streaming Class2D forced beside its
    extraction waits too. GPU 1 (Default) still takes three."""
    led = gpulock.ledger()
    a, why = _claim(led, "chain", [0], 3)
    assert a is not None and a.gpus == [0] and a.share == 1
    b, why = _claim(led, "class2d", [0], 3)
    assert b is None and "exclusive-process mode" in why, why
    f, why = _claim(led, "stream", [0], 3, force=[0], ticket=False)
    assert f is None and "GPU 0" in why
    assert next(g for g in led.snapshot(indices=[0])["gpus"] if g["index"] == 0)["limit"] == 1
    a.release()
    b, why = _claim(led, "class2d", [0], 3)
    assert b is not None
    b.release()
    held = [_claim(led, f"j{i}", [1], 3)[0] for i in range(4)]
    assert [h is not None for h in held] == [True, True, True, False]
    assert all(h.share == 3 for h in held[:3])
    for h in held[:3]:
        h.release()


@pytest.mark.skipif(sys.platform == "win32", reason="no GPU ledger on Windows")
def test_a_process_without_a_slot_takes_an_exclusive_gpu(smi):
    """A job started without the ledger, or any small CUDA program, on the exclusive GPU holds no slot and uses less
    memory than the foreign-program threshold: the card is still taken (a second context fails there), for a plain
    claim, one that ignores other programs (busy_ok) and a forced streaming one."""
    smi(apps=[dict(pid=1, gpu_uuid=UU[0], used_memory=300)])
    led = gpulock.ledger()
    for kw in ({}, dict(busy_ok=True), dict(force=[0], ticket=False)):
        h, why = _claim(led, "class2d", [0], 3, **kw)
        assert h is None and "GPU 0" in why and "exclusive-process mode" in why, (kw, why)
        led.drop_ticket(f"{gpulock.project_key('/p/A')}_class2d")
    assert next(g for g in led.snapshot(indices=[0])["gpus"] if g["index"] == 0)["used"] == 1   # (what Live reads)
    smi(mode0="Default", apps=[dict(pid=1, gpu_uuid=UU[0], used_memory=300)])
    h, why = _claim(gpulock.ledger(), "class2d", [0], 3)                     # an ordinary GPU: as before
    assert h is not None, why
    h.release()


@pytest.mark.skipif(sys.platform == "win32", reason="no GPU ledger on Windows")
def test_a_job_on_an_exclusive_and_a_shared_gpu_keeps_the_share(smi):
    """One CELERIS_GPU_SHARE per process: a job given exclusive GPU 0 and shared GPU 1 keeps GPU 1's share (share 1
    would let it fill GPU 1 beside the job there)."""
    led = gpulock.ledger()
    other, _ = _claim(led, "other", [1], 3)

    def both(use, free_gb, later):
        return [0, 1] if all(use.get(g, 9) < 3 for g in (0, 1)) else None
    h, why = led.claim(f"{gpulock.project_key('/p/A')}_two", dict(job="two", job_id=None, root="/p/A", project="A"),
                       [0, 1], both, 3)
    assert h is not None and h.gpus == [0, 1] and h.share == 3, why
    h.release()
    other.release()
    solo, _ = _claim(led, "solo", [0], 3)
    assert solo.share == 1
    solo.release()


def _project_with_queued(tmp_path):
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Class2D", dict(K=10, jobs_per_gpu=3), [], "live2d")
    p.set_status(j, "queued", {})
    return p, p.job(j.id)


def test_queue_without_ledger_starts_one_job_per_exclusive_gpu(tmp_path, monkeypatch):
    """The replay ran with the ledger off (a cluster batch job): the queue placed Live's 2D beside the movie chain on
    the one exclusive GPU (3 jobs per GPU) and 2D failed "busy or unavailable" at its first CUDA call, three times."""
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    p, j = _project_with_queued(tmp_path)
    monkeypatch.setattr(scheduler, "catalog_gpu_use", lambda project, pool, also=(): {0: 1})
    monkeypatch.setattr(scheduler, "free_gb_nvidia", lambda g: 20.0)
    monkeypatch.setattr(gpu, "exclusive_gpus", lambda table=None: set())
    got = scheduler.claim_job(p, j, [0])
    assert got is not None and got.gpus == [0] and got.limit == 3            # an ordinary GPU: shared, as before
    monkeypatch.setattr(gpu, "exclusive_gpus", lambda table=None: {0})
    assert scheduler.claim_job(p, j, [0]) is None
    assert "exclusive-process mode" in p.summary_of(p.job(j.id)).get("gpu_wait", "")
    monkeypatch.setattr(scheduler, "catalog_gpu_use", lambda project, pool, also=(): {0: 0})
    got = scheduler.claim_job(p, j, [0])
    assert got is not None and got.gpus == [0] and got.limit == 1            # alone there: the whole card


def test_streaming_2d_waits_for_an_exclusive_gpu_without_the_ledger(tmp_path, monkeypatch):
    """A streaming Class2D beside its running extraction, ledger off, the queue's GPU exclusive: it is not started
    with every GPU visible (Placed without GPUs) when the extraction's GPUs are not recorded, and the dashboard's
    CPU pass does not take it instead."""
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    p = Project(str(tmp_path / "prj"))
    ex = p.new_job("Extract", {}, [], "ex")
    p.set_status(ex, "running", {})                                          # (no run_gpus recorded)
    c2 = p.new_job("Class2D", dict(K=10, stream=True), [ex.id], "s2d")
    p.set_status(c2, "queued", {})
    c2 = p.job(c2.id)
    assert scheduler.streaming(c2)
    monkeypatch.setattr(scheduler, "catalog_gpu_use", lambda project, pool, also=(): {0: 1})
    monkeypatch.setattr(scheduler, "free_gb_nvidia", lambda g: 20.0)
    monkeypatch.setattr(gpu, "exclusive_gpus", lambda table=None: {0})
    assert scheduler.claim_job(p, c2, [0]) is None
    p.set_params(p.job(ex.id), run_gpus=[0, 1])                             # one of its GPUs exclusive: waits too
    assert scheduler.claim_job(p, c2, [0]) is None
    p.set_params(p.job(ex.id), run_gpus=[1])          # beside an ordinary GPU's extraction, placed nowhere: it would
    assert scheduler.claim_job(p, c2, [0]) is None    # start with every GPU visible, the occupied exclusive one too
    monkeypatch.setattr(gpu, "exclusive_gpus", lambda table=None: set())
    assert scheduler.claim_job(p, c2, [0]) is not None                       # an ordinary GPU: beside it, as before
    monkeypatch.setattr(scheduler, "beside", lambda project, j, status=None: ex)
    assert scheduler.next_job(p, light_only=True) is None                    # never the CPU pass's


def test_place_counts_one_job_on_an_exclusive_gpu():
    class J:
        params = {}
        type = "Class2D"
    assert scheduler.place(J, {0: 1, 1: 1}, 3, free_gb=lambda g: 20.0) == [0]
    assert scheduler.place(J, {0: 1, 1: 1}, 3, free_gb=lambda g: 20.0, exclusive={0}) == [1]
    assert scheduler.place(J, {0: 1}, 3, free_gb=lambda g: 20.0, exclusive={0}) is None
    assert scheduler.place(J, {0: 0}, 3, free_gb=lambda g: 20.0, exclusive={0}) == [0]


def _row(exclusive):
    return dict(index=0, uuid=UU[0], name="Fake 0", used_gb=0.5, free_gb=23.0, total_gb=23.53, procs=[],
                exclusive=exclusive)


def test_live_takes_turns_on_an_exclusive_gpu(tmp_path, monkeypatch):
    """One GPU in exclusive-process mode: one session job per card (gpu_share), the session's jobs hand the GPU over
    (gpu_yield turned on, once) and the session says so."""
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0])
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [_row(True)])
    assert L.gpu_share(p) == dict(movies=1, class2d=1, three_d=1)
    assert not L.load(p)["gpu_yield"]
    did = L.tick(p)
    d = L.load(p)
    assert d["gpu_yield"] and d["exclusive_gpus"] == [0]
    assert [x for x in did if "exclusive-process mode" in x], did
    did = L.tick(p)
    assert not [x for x in did if "exclusive-process mode" in x], did     # (once)
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [_row(False)])
    assert L.gpu_share(p) == dict(movies=3, class2d=3, three_d=3)
    L.tick(p)
    assert L.load(p)["exclusive_gpus"] == []                                 # (back on an ordinary GPU: cleared)


# ------------------------------------------------------------------------------------------------ the GPU share
@pytest.fixture
def card(monkeypatch):
    """One 23.53 GiB GPU with nothing on it but this process's 1 GB, a third of it this job's (CELERIS_GPU_SHARE 3)."""
    monkeypatch.delenv("CELERIS_VRAM_GB", raising=False)
    monkeypatch.setenv("CELERIS_GPU_SHARE", "3")
    monkeypatch.setattr(gpu, "is_gpu", lambda d: True)
    monkeypatch.setattr(gpu, "total_memory", lambda d: CARD)
    monkeypatch.setattr(gpu, "mem_get_info", lambda d: (CARD - int(1e9), CARD))
    monkeypatch.setattr(gpu, "memory_reserved", lambda d: int(1e9))
    frac = {}
    monkeypatch.setattr(gpu, "set_memory_fraction", lambda f, d: frac.update(f=f))
    monkeypatch.setattr(engine, "release_cache", lambda: frac.update(released=frac.get("released", 0) + 1))
    monkeypatch.setattr(engine, "_ALONE", {})
    monkeypatch.setattr(engine, "_SAID_ALONE", {})
    return frac


def test_movie_chain_alone_on_a_shared_gpu_gets_the_card(card, monkeypatch):
    share = (CARD - int(0.1 * CARD)) / 3
    assert share / 2 ** 30 == pytest.approx(7.06, abs=0.01)                 # the replay's "7.06 GiB allowed"
    engine.cap_memory("cuda:0")
    assert card["f"] * CARD == pytest.approx(share, rel=1e-6)
    monkeypatch.setattr(engine, "card_alone", lambda dev, max_age=0: True)
    logs = []
    assert engine.elastic_share("cuda:0", logs.append)
    assert card["f"] > 0.85 and engine.gpu_free("cuda:0") > 15e9, card     # the whole card less its headroom
    assert [x for x in logs if "alone on GPU 0" in x]
    engine.elastic_release("cuda:0")                                         # the movie done: the share again
    assert card["f"] * CARD == pytest.approx(share, rel=1e-6)                # (Pick / Extract, a later inline job)
    engine.cap_memory("cuda:0")
    assert card["f"] * CARD == pytest.approx(share, rel=1e-6)
    assert engine.elastic_share("cuda:0", logs.append) and card["f"] > 0.85
    assert len([x for x in logs if "alone on GPU 0" in x]) == 1             # (said once)
    engine.elastic_release("cuda:0")
    monkeypatch.setattr(engine, "card_alone", lambda dev, max_age=0: False)   # 2D started beside it
    card.pop("f")
    assert not engine.elastic_share("cuda:0", logs.append)
    assert card["f"] * CARD == pytest.approx(share, rel=1e-6)                # (set again: the room changes)
    assert [x for x in logs if "back to this job's share, 7.1 GiB" in x], logs
    monkeypatch.setattr(engine, "card_alone", lambda dev, max_age=0: None)    # cannot tell (WSL): the share
    assert not engine.elastic_share("cuda:0", logs.append)
    assert card["f"] * CARD == pytest.approx(share, rel=1e-6)
    monkeypatch.delenv("CELERIS_GPU_SHARE")                                  # not shared: nothing to do
    assert not engine.elastic_share("cuda:0", logs.append)


def test_elastic_release_returns_what_is_above_the_share(card, monkeypatch):
    engine._ALONE[0] = True
    monkeypatch.setattr(gpu, "memory_reserved", lambda d: int(12e9))
    engine.elastic_release("cuda:0")
    assert card.get("released") == 1 and not engine._ALONE[0]
    engine.elastic_release("cuda:0")                                         # (not alone: nothing to give back)
    assert card.get("released") == 1
    engine._ALONE[0] = True
    monkeypatch.setattr(gpu, "memory_reserved", lambda d: int(2e9))
    engine.elastic_release("cuda:0")
    assert card.get("released") == 1


def test_card_alone_reads_the_gpus_processes(monkeypatch):
    monkeypatch.setattr(gpu, "is_gpu", lambda d: True)
    monkeypatch.setattr(gpu, "kind", lambda: "cuda")
    monkeypatch.setattr(gpu, "uuid", lambda i: "GPU-aaaa")
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    me = os.getpid()
    rows = {"procs": [dict(pid=me, mem_gb=6.0)]}
    monkeypatch.setattr(gpulock, "gpu_table", lambda max_age=0: [dict(index=0, uuid="GPU-aaaa", **rows)])
    assert engine.card_alone("cuda:0") is True
    rows["procs"] = [dict(pid=me, mem_gb=6.0), dict(pid=1, mem_gb=0.4)]
    assert engine.card_alone("cuda:0") is False
    rows["procs"] = [dict(pid=1, mem_gb=0.4)]                                # this process not listed: cannot tell
    assert engine.card_alone("cuda:0") is None
    rows["procs"] = []
    assert engine.card_alone("cuda:0") is None


# ------------------------------------------------------------------------------------- motion in less memory
def test_orientation_check_goes_to_the_cpu_when_the_share_is_short(monkeypatch):
    monkeypatch.setattr(gpu, "default", lambda: "cuda:0")
    monkeypatch.setattr(gpu, "exact_device", lambda d: d)
    monkeypatch.setattr(gpu, "is_gpu", lambda d: str(d).startswith("cuda"))
    pp.low_memory(False)
    shape = (7676, 7420)                                                     # a K2 super-resolution frame
    monkeypatch.setattr(pp, "_usable", lambda d: int(7.0e9))
    logs = []
    assert str(pp._orient_device(shape, logs.append)) == "cpu" and "on the CPU" in logs[0]
    monkeypatch.setattr(pp, "_usable", lambda d: int(20e9))
    assert pp._orient_device(shape, logs.append) == "cuda:0"
    pp.low_memory(True)
    try:
        assert str(pp._orient_device(shape, logs.append)) == "cpu"
    finally:
        pp.low_memory(False)


def test_orientation_out_of_memory_is_judged_on_the_cpu(monkeypatch):
    seen = []

    def scores(gain, frames, dev=None):
        seen.append(str(dev))
        if dev != "cpu":
            raise gpu.OutOfMemoryError("CUDA out of memory. Tried to allocate 436.00 MiB.")
        return dict(scores=[("as is", 1.0)], z=50.0, margin_z=50.0, runner_up=None, drop=0.01, before=0.02,
                    pixels=10 ** 6, shape=(64, 64), reason="", leads={})
    monkeypatch.setattr(pp, "_orient_device", lambda shape, log=print: "cuda:0")
    monkeypatch.setattr(gpu, "is_gpu", lambda d: str(d).startswith("cuda"))
    monkeypatch.setattr(pp, "orientation_scores", scores)
    logs = []
    g, name = pp.orient_gain(np.ones((64, 64), np.float32), np.ones((6, 64, 64), np.uint8), logs.append,
                             return_name=True)
    assert seen == ["cuda:0", "cpu"] and name == "as is" and g is not None
    assert [x for x in logs if "ran out of GPU memory" in x], logs


def test_motion_plan_in_low_memory_mode_plans_with_half(monkeypatch):
    monkeypatch.setattr(pp, "_usable", lambda d: int(8e9))
    args = (40, 7676, 7420, 3838, 3710, 1300, 1256, 1.315, 5, 512, "cuda:0")
    pp.low_memory(False)
    full = pp._motion_plan(*args)
    pp.low_memory(True)
    try:
        low = pp._motion_plan(*args)
    finally:
        pp.low_memory(False)
    assert full["free"] == int(8e9) and low["free"] == int(4e9)


def test_a_movie_out_of_gpu_memory_is_made_again_with_less(monkeypatch):
    """The first movie ran out of GPU memory: made again once in low-memory mode (kept for the rest of the run); a
    second error is the job's."""
    calls = []

    class Big:                                       # the failed attempt's tensors
        pass
    left = []

    def motion(project, job, movie_id, frames=None, log=print, figures=None, io=None):
        calls.append((pp.low_memory(), [r() is None for r in left]))
        big = Big()
        left.append(weakref.ref(big))
        if len(calls) == 1 or fail_again:
            raise error()                            # (a new one each time, as a real failure: no frames kept)

    class P:
        def movie(self, i):
            return dict(stem=f"m{i}")
    monkeypatch.setattr(pipeline, "process_movie_motion", motion)
    monkeypatch.setattr(gpu, "is_gpu", lambda d: True)
    monkeypatch.setattr(engine, "elastic_share", lambda dev, log=print: False)
    monkeypatch.setattr(engine, "elastic_release", lambda dev: None)
    monkeypatch.setattr(engine, "release_cache", lambda: None)
    fail_again = False
    error = lambda: gpu.OutOfMemoryError("CUDA out of memory. Tried to allocate 436.00 MiB.")   # noqa: E731
    logs = []
    pp.low_memory(False)
    try:
        pipeline._motion_fitting(P(), None, 3, None, "cuda:0", logs.append, None, None)
        # made again in low-memory mode, with the failed attempt's tensors gone (not inside the except block)
        assert calls == [(False, []), (True, [True])] and pp.low_memory()
        assert [x for x in logs if "m3: out of GPU memory" in x and "made again" in x], logs
        pp.low_memory(False)
        calls.clear()
        left.clear()
        fail_again = True
        with pytest.raises(gpu.OutOfMemoryError):
            pipeline._motion_fitting(P(), None, 3, None, "cuda:0", logs.append, None, None)
        assert [c[0] for c in calls] == [False, True]
        pp.low_memory(False)                         # cuFFT failing to allocate its work area: out of memory too
        calls.clear()
        left.clear()
        fail_again = False
        error = lambda: RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED")     # noqa: E731
        pipeline._motion_fitting(P(), None, 3, None, "cuda:0", logs.append, None, None)
        assert [c[0] for c in calls] == [False, True]
        calls.clear()
        pp.low_memory(False)
        error = lambda: RuntimeError("an illegal memory access was encountered")    # noqa: E731 - the job's
        with pytest.raises(RuntimeError, match="illegal"):
            pipeline._motion_fitting(P(), None, 3, None, "cuda:0", logs.append, None, None)
        assert [c[0] for c in calls] == [False]
    finally:
        pp.low_memory(False)


def test_session_retries_a_gpu_out_of_memory_motion_job_with_less(tmp_path):
    """The replay's movie chain failed the same way three times and the session gave it up. The session's next run of
    a MotionCtf job that ran out of GPU memory is in low-memory mode (gpu_low_memory), and the session says so."""
    from test_live_control import _new_movie, _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    _new_movie(p, imp, mc, pk, ex, folder, "m9.tif", np.random.default_rng(1))
    p.set_status(p.job(mc.id), "running", {})
    p.set_status(p.job(mc.id), "failed", dict(error="OutOfMemoryError('CUDA out of memory. Tried to allocate 436.00 "
                                                    "MiB. 7.06 GiB allowed')"))
    did = L.tick(p)
    assert p.job(mc.id).params.get("gpu_low_memory") is True, did
    assert [x for x in did if "ran out of GPU memory" in x], did
    assert L._gpu_oom("OutOfMemoryError('CUDA out of memory')") and not L._gpu_oom("the job's process ended "
                                                                                   "(exit code -9)")
    assert L._gpu_oom("RuntimeError: cuFFT error: CUFFT_ALLOC_FAILED")


def test_movie_chain_hands_an_exclusive_gpu_over_within_a_backlog(tmp_path, monkeypatch):
    """A movie chain working through a backlog on an exclusive-process GPU lets a waiting stage have the GPU at its
    next pass (passes of at most pipeline.LIVE_EXCLUSIVE_PASS movies there); on an ordinary GPU it finishes the
    backlog first, as before."""
    import socket
    from test_live_audit import _session
    from test_live_deeppick import _mic
    p, mc, pk, ex = _session(tmp_path, monkeypatch, "DeepPick", 16)
    L.configure(p, gpu_yield=True)
    monkeypatch.setattr(p, "is_running", lambda j: j.status == "running")   # (their processes hold the card's slots)
    ids = list(map(int, p.movies()["id"]))
    for m in ids:
        _mic(p, mc, m)
    p.add_picks(pk, ids[0], dict(xy_a=np.array([[512., 512.]]), score=np.ones(1)), np.ones(1, bool), 0.)
    for j in (mc, pk):
        p.set_status(j, "running", dict(live=dict(state="working")))
        p.set_params(j, run_gpus=[0], run_live=True, run_pid=10000 + j.id, run_host=socket.gethostname())
    p.write_summary(ex, dict(gpu_wait="GPU 0: 2 of 2 slots used"))
    L.tick(p)
    assert not p.job(mc.id).params.get("live_yield")              # an ordinary GPU: the backlog first
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [dict(index=0, total_gb=16, free_gb=16, exclusive=True)])
    L.tick(p)
    assert p.job(mc.id).params["live_yield"] == ex.id
    assert pipeline._exclusive_pass(p, [p.job(mc.id)]) == pipeline.LIVE_EXCLUSIVE_PASS
    (tmp_path / "next.tif").write_bytes(b"x" * 2048)                        # movies left, the chain gave the GPU up
    p.import_movies([str(tmp_path / "next.tif")], job=p.ancestor(mc, "Import"), live=True)
    p.set_status(p.job(mc.id), "cancelled", {})
    L.tick(p)
    assert p.job(mc.id).status == "cancelled" and p.job(ex.id).status == "queued"   # Extract first
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: [dict(index=0, total_gb=16, free_gb=16)])
    assert pipeline._exclusive_pass(p, [p.job(mc.id)]) is None


def test_a_live_pass_on_an_exclusive_gpu_takes_at_most_the_cap(tmp_path, monkeypatch):
    """On an exclusive GPU a live pass takes at most LIVE_EXCLUSIVE_PASS of the movies its rules take (the rules
    first: movies the gate leaves out do not fill a pass); the rest goes in the next pass, not held back as tried."""
    import threading
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path, n_movies=4, per_movie=2)
    ids = [int(m) for m in p.movies()["id"]]
    p.forget(p.job(mc.id), ids)
    p.set_status(p.job(mc.id), "running", {})
    p.set_params(p.job(mc.id), run_gpus=[0], live=True)
    seen, stop = [], threading.Event()

    def run(project, sg, todo, log=print, stop_=None, progress=None, finish_jobs=True, **kw):
        seen.append(list(todo))
        if len(seen) == 2:
            stop.set()
        return dict(processed=len(todo), stage_s_per_movie={})
    monkeypatch.setattr(pipeline, "_run", run)
    monkeypatch.setattr(pipeline, "_takes", lambda project, jobs, movie_ids, log=print, write=True, subset=False:
                        dict(ids=[i for i in movie_ids if i != ids[0]]))         # (the gate leaves the first out)
    monkeypatch.setattr(gpu, "exclusive_gpus", lambda table=None: {0})
    monkeypatch.setattr(pipeline, "LIVE_EXCLUSIVE_PASS", 2)
    monkeypatch.setattr(pipeline, "LIVE_POLL_S", 0.01)
    monkeypatch.setattr(pipeline, "finish", lambda project, j, status: None)
    pipeline._live(p, [p.job(mc.id)], log=lambda *a: None, stop=stop)
    assert seen == [ids[1:3], ids[3:4]]


def test_the_last_cut_passes_take_each_movie_once(tmp_path, monkeypatch):
    """Once the collection is over, cut passes on an exclusive GPU take each movie once: movies a pass took and did
    not finish (a gate inside the run) are not taken again by the next pass, which reaches the rest; then it ends."""
    import threading
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path, n_movies=5, per_movie=2)
    ids = [int(m) for m in p.movies()["id"]]
    p.forget(p.job(mc.id), ids)
    p.set_status(p.job(mc.id), "running", {})
    p.set_params(p.job(mc.id), run_gpus=[0], live=True, live_end=True)
    seen, stop = [], threading.Event()

    def run(project, sg, todo, log=print, stop_=None, progress=None, finish_jobs=True, **kw):
        seen.append(list(todo))
        if len(seen) >= 6:
            stop.set()                               # (the safety: before, it took the first ones for ever)
        return dict(processed=0, stage_s_per_movie={})
    monkeypatch.setattr(pipeline, "_run", run)
    monkeypatch.setattr(gpu, "exclusive_gpus", lambda table=None: {0})
    monkeypatch.setattr(pipeline, "LIVE_EXCLUSIVE_PASS", 2)
    monkeypatch.setattr(pipeline, "LIVE_POLL_S", 0.01)
    monkeypatch.setattr(pipeline, "finish", lambda project, j, status: None)
    pipeline._live(p, [p.job(mc.id)], log=lambda *a: None, stop=stop)
    assert seen == [ids[0:2], ids[2:4], ids[4:5]]


def test_laptop_mode_with_a_fourier_bin_is_planned(monkeypatch):
    """The laptop mode bins in real space only by a whole factor >= 2; with another bin the movie is binned in
    Fourier space and gets the memory plan (low-memory mode included) like any other."""
    planned = []

    class Planned(Exception):
        pass

    def plan(*a, **k):
        planned.append(a)
        raise Planned
    monkeypatch.setattr(pp, "_motion_plan", plan)
    frames = np.ones((4, 64, 64), np.float32)
    with pytest.raises(Planned):
        pp.motion_correct(frames, None, 1.0, 1.0, bin=1, device="cpu", real_bin=True)
    assert planned


def test_a_chain_that_gave_the_gpu_up_waits_for_its_target(tmp_path):
    from types import SimpleNamespace
    from celeris.livesession import movies as M
    p = Project(str(tmp_path / "prj"))
    c2 = p.new_job("Class2D", dict(K=10), [], "c2")
    p.set_status(c2, "queued", {})
    mc = p.new_job("MotionCtf", {}, [], "mc")
    p.set_status(mc, "cancelled", {})
    p.set_params(mc, live_yield=c2.id)
    t = SimpleNamespace(p=p)
    assert "goes on once" in M._yield_hold(t, p.job(mc.id), 5)
    assert M._yield_hold(t, p.job(mc.id), 0) is None                         # nothing left: as before
    p.set_params(p.job(mc.id), live_yield="abcd_12")                         # another project's job: held too
    assert "another project" in M._yield_hold(t, p.job(mc.id), 5)
    p.set_params(p.job(mc.id), live_yield=c2.id)
    p.set_status(p.job(c2.id), "running", {})
    assert M._yield_hold(t, p.job(mc.id), 5) is None                         # it started: go on
