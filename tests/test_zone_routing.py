# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Where the model editor's work runs (modelzone.Route): zones under GPU_MIN_ATOMS moving atoms on the worker's CPU, bigger
ones (a chain, a long range, Refine all) on a GPU when one is free now, else on the CPU with the reason; every answer that
starts work says which. On the CPU (no GPU here): the rule, the reasons, the answers' keys, and that a routed run is an
ordinary live refinement / proposal (accept, undo).

    CELERIS_DEVICE=cpu pytest -q tests/test_zone_routing.py
"""
import numpy as np
import pytest
import torch

from celeris import modeltools as mt
from celeris import modelval as mv
from celeris import modelzone as mz

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def case():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    return m, v, o


def engine(case):
    m, v, o = case
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


# (the timeout is a hang guard: it returns once settled; GitHub's 4-core runners took longer than 180 s)
def _settle(eng, timeout=900.0):
    import time
    lv, t0 = eng.live, time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        with lv.cv:
            if lv.error:
                raise AssertionError(lv.error)
            if lv.phase == "settled" and lv.numbers is not None and lv.nver == lv.ver:
                return
        time.sleep(0.02)
    raise AssertionError("the live refinement did not settle")


def test_the_rule(monkeypatch):
    """Under the threshold: the engine's own device (the CPU), no reason; at it and above: a GPU is tried, unless the GPU
    may not be used (CELERIS_DEVICE=cpu: "no GPU"; CELERIS_ZONE_BIG_DEVICE=cpu: "GPU off"); a GPU engine keeps all."""
    cpu = torch.device("cpu")
    n = mz.GPU_MIN_ATOMS
    assert n >= 500                                            # (a 10 A zone, ~60 atoms, is launch-bound on a GPU)
    assert mz.route_choice(60, cpu) == ("base", "")
    assert mz.route_choice(n - 1, cpu) == ("base", "")
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    assert mz.route_choice(n, cpu) == ("cpu", "no GPU")
    assert mz.route_choice(10 * n, cpu, big="cpu") == ("cpu", "GPU off")
    assert mz.route_choice(10 * n, torch.device("cuda:0")) == ("base", "")


def test_threshold_at_the_measured_crossover():
    """GPU_MIN_ATOMS sits where the CPU and a GPU gave the same live rounds/s (both an RTX PRO 4000 beside a
    Threadripper and an Arc 140V iGPU beside its Core Ultra 7: ~7,000 moving atoms; the CPU 1.4x faster at 3,302, the
    GPU 1.4x faster at 13,208): a chain of a few thousand atoms stays on the CPU, a whole 46k-atom model goes to the GPU."""
    cpu = torch.device("cpu")
    assert 6000 <= mz.GPU_MIN_ATOMS <= 8000
    assert mz.route_choice(3302, cpu) == ("base", "")
    assert mz.route_choice(6604, cpu) == ("base", "")


def test_routes_and_answers(case, monkeypatch):
    """A small zone: CPU, no reason; a big one with no GPU: CPU with the reason, in the answer of live_start, its frames,
    its accepted run, the rigid fit and info; the routed run accepts and undoes as any."""
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    eng = engine(case)
    r = len(eng.T.res_name) // 2
    small = eng.select([r], None, 8.0)
    rt = eng.route(len(small["moving"]))
    assert (rt.device, rt.why, rt.dev) == ("CPU", "", eng.dev) and rt.level is eng.level
    assert rt.answer() == dict(device="CPU", device_label="CPU")
    rt.release()
    # every zone counts as big: the rule routes it, no GPU here
    monkeypatch.setattr(mz, "GPU_MIN_ATOMS", 1)
    rt = eng.route(10)
    assert rt.answer() == dict(device="CPU", device_label="CPU: no GPU", device_why="no GPU")
    rt.release()
    out = eng.live_start(z=small)
    assert out["device"] == "CPU" and out["device_why"] == "no GPU" and out["device_label"] == "CPU: no GPU"
    _settle(eng)
    assert eng.live_frame(0, 0)["device"] == "CPU"
    x0 = eng.x.copy()
    acc = eng.accept()
    assert acc["run"]["device"] == "CPU" and eng.live is None and len(eng.history) == 1
    assert np.abs(eng.x - x0).max() > 1e-4
    eng.undo()
    assert np.array_equal(eng.x, x0)
    out = mt.rigid_fit(eng, eng.zone_of(mt.chain_residues(eng, r)), None, iters=20)
    assert out["device"] == "CPU" and out["device_why"] == "no GPU" and eng.pending is not None
    eng.reject()
    info = mz._handle(None, None, eng, "info", {})["info"]
    assert info["device"] == "CPU" and info["big_device"] == "CPU" and info["big_device_label"] == "CPU: no GPU"
    assert info["gpu_min_atoms"] == 1 and info["torch_device"] == "cpu"


def test_level_copy_is_the_same_level(case):
    """A route's level is the engine's (level_on): the same density at the same points, not a new z-scoring."""
    eng = engine(case)
    lv = mz.level_on(eng.level, torch.device("cpu"))
    p = torch.as_tensor(eng.x[:50], dtype=torch.float32)
    assert torch.equal(lv.rho(p), eng.level.rho(p))
    assert set(vars(lv)) == set(vars(eng.level))


def test_a_gpu_another_program_uses_is_busy(monkeypatch):
    """Without the GPU ledger, a GPU where another process holds >= GPU_OTHER_GB is not taken (the ledger's rule): "GPU
    busy"; the ledger refusing a slot: "GPU held by jobs". (nvidia-smi and the backend stood in for.)"""
    from celeris import gpu, gpulock
    table = [dict(index=0, uuid="GPU-a", free_gb=20.0, procs=[dict(pid=1, mem_gb=5.0)]),
             dict(index=1, uuid="GPU-b", free_gb=30.0, procs=[dict(pid=2, mem_gb=mz.GPU_OTHER_GB + 0.5)])]
    monkeypatch.setattr(gpu, "count", lambda: 2)
    monkeypatch.setattr(gpu, "uuid", lambda i: ["GPU-a", "GPU-b"][i])
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a, **k: table)
    monkeypatch.setattr(gpulock, "number_of", lambda u, t=None: {"GPU-a": 0, "GPU-b": 1}[u])
    monkeypatch.setattr(gpulock, "ledger", lambda: None)
    assert mz._gpu_slot("test") == (None, None, "GPU busy")

    def refuse(**k):
        raise gpulock.GpuBusy("no slot")
    table[0]["procs"], table[1]["procs"] = [], []
    monkeypatch.setattr(gpulock, "ledger", lambda: object())
    monkeypatch.setattr(gpulock, "held_by_job", lambda: False)
    monkeypatch.setattr(gpulock, "process_hold", refuse)
    assert mz._gpu_slot("test") == (None, None, "GPU held by jobs")


def test_a_settled_refinement_gives_its_gpu_slot_back(monkeypatch):
    """A GPU-routed live refinement left settled gives its ledger slot back (a queued job may have the GPU), once; a
    CPU route (ROUTE_BASE) has none to give."""
    from types import SimpleNamespace
    from celeris import gpulock
    given = []
    monkeypatch.setattr(gpulock, "release_process_holds", lambda h: given.append(h))
    hold = object()
    lv = SimpleNamespace(route=mz.Route(torch.device("cpu"), None, "GPU", "", hold))
    mz.Live._give_slot(lv)
    mz.Live._give_slot(lv)
    assert given == [hold] and lv.route.hold is None
    lv2 = SimpleNamespace(route=mz.Route(torch.device("cpu"), None, "CPU", "", mz.ROUTE_BASE))
    mz.Live._give_slot(lv2)
    assert given == [hold]
