# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A fused insertion kernel that fails after it has added to the accumulators raises instead of falling back to the
torch path (which inserts every operator again: those points counted twice). No Triton needed: the kernel is faked."""
import pytest
import torch

from celeris import abinitio as ab, gpu, splat


def test_failure_after_a_launch_raises(monkeypatch):
    dev = gpu.default()
    b = 16
    v = ab.Volume(b, dev)
    v._acc()
    calls = []

    def fake_insert(acc, *a, **k):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("out of memory")
        acc[0, 2] += 1.0                               # the first operator's points went in
    monkeypatch.setattr(splat, "enabled", lambda *a, **k: True)
    monkeypatch.setattr(splat, "insert", fake_insert)
    monkeypatch.setattr(splat, "disable", lambda e: None)
    keep = v.kr <= b / 2 - 1
    x = torch.zeros(3, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    w = torch.ones(3, b, b // 2 + 1, device=dev)
    A = torch.eye(3).repeat(3, 1, 1)
    ops = ab.symmetry_ops("C2")
    with pytest.raises(RuntimeError, match="out of memory"):
        v._insert_fused(x, w, A, keep, ops)
    calls.clear()
    monkeypatch.setattr(splat, "insert", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no kernel")))
    assert v._insert_fused(x, w, A, keep, ops) is False      # nothing added yet: the torch path may run


def _oom(*a, **k):
    raise gpu.OutOfMemoryError("CUDA out of memory (injected)")


def _oom_launch(*a, **k):                   # (as a kernel's launcher reports it: a plain RuntimeError)
    raise RuntimeError("Triton Error [CUDA]: out of memory (injected)")


@pytest.mark.parametrize("_oom", [_oom, _oom_launch])
def test_out_of_memory_is_not_a_kernel_failure(monkeypatch, _oom):
    """Out of GPU memory in the fused insertions (their torch products, the kernel's launch) reaches the caller, whose
    retry takes a smaller footprint; the kernels are not turned off for the process, as they are for a kernel that
    does not compile or launch."""
    dev = gpu.default()
    b = 16
    v = ab.Volume(b, dev)
    v._acc()
    off = []
    monkeypatch.setattr(splat, "enabled", lambda *a, **k: True)
    monkeypatch.setattr(splat, "disable", off.append)
    monkeypatch.setattr(splat, "insert", _oom)
    monkeypatch.setattr(splat, "insert_support", _oom)
    keep = v.kr <= b / 2 - 1
    x = torch.zeros(3, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    w = torch.ones(3, b, b // 2 + 1, device=dev)
    A = torch.eye(3, device=dev).repeat(3, 1, 1)
    with pytest.raises(RuntimeError, match="out of memory"):
        v._insert_fused(x, w, A, keep, None)
    with pytest.raises(RuntimeError, match="out of memory"):
        v.insert_support(x, w, torch.arange(3, device=dev), A[:, None], torch.zeros(3, 1, 2, device=dev),
                         torch.ones(3, 1, device=dev), torch.ones(3, 1, device=dev), b / 2 - 1, 1.0)
    assert not off and float(v.acc.abs().sum()) == 0.0


@pytest.mark.parametrize("_oom", [_oom, _oom_launch])
def test_symmetrisation_out_of_memory_keeps_the_kernel(monkeypatch, _oom):
    """The symmetrisation kernel fills a second accumulator array. Out of memory there: this call runs the loop (the
    same sum), and the kernel is still on for the next call; another error turns it off, with the warning."""
    dev = gpu.default()
    b = 12
    torch.manual_seed(1)
    A = ab.euler_to_matrix(torch.rand(5) * 360, torch.rand(5) * 180, torch.rand(5) * 360).to(dev)
    x = torch.randn(5, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    w = torch.rand(5, b, b // 2 + 1, device=dev)
    ops = ab.symmetry_ops("C3").to(dev)

    monkeypatch.setenv("CELERIS_SPLAT", "0")            # (the insertion and the wanted sum by the torch paths)
    V0 = ab.Volume(b, dev, pad=2, spectrum=False)
    V0.insert(x, w, A, kmax=b / 2 - 2)

    def sym():
        V = ab.Volume(b, dev, pad=2, spectrum=False)
        V.acc, V._open = V0.acc.clone(), True
        V.symmetrize(ops)
        return V.acc.clone()
    want = sym()
    monkeypatch.setenv("CELERIS_SPLAT", "1")
    warned = []
    monkeypatch.setattr(splat, "enabled", lambda *a, **k: True)
    monkeypatch.setattr(gpu, "kernel_fallback", lambda *a, **k: warned.append(a))
    monkeypatch.setitem(ab._SYM_KERNEL_STATE, "on", True)
    monkeypatch.setattr(splat, "symmetrize", _oom)
    assert torch.equal(sym(), want)
    assert ab._SYM_KERNEL_STATE["on"] and not warned
    monkeypatch.setattr(splat, "symmetrize", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no kernel")))
    assert torch.equal(sym(), want)
    assert not ab._SYM_KERNEL_STATE["on"] and len(warned) == 1


@pytest.mark.parametrize("_oom", [_oom, _oom_launch])
def test_out_of_memory_in_projection_soft_insertion_and_scoring_keeps_the_kernels(monkeypatch, _oom):
    """The same for the fused projection, the soft insertion and score_poses' fused scoring: out of memory - the
    allocator's error or the RuntimeError a kernel's launcher raises - reaches the caller, and splat.disable is not
    called."""
    import types
    dev = gpu.default()
    b = 16
    off = []
    monkeypatch.setattr(splat, "enabled", lambda *a, **k: True)
    monkeypatch.setattr(splat, "disable", off.append)
    for name in ("project", "insert_soft"):
        monkeypatch.setattr(splat, name, _oom)
    monkeypatch.setattr(ab, "_score_poses_fused", _oom)
    monkeypatch.setattr(ab, "SCORE_POSES_FUSED", True)
    v = ab.Volume(b, dev)
    v.set_real(torch.randn(b, b, b, device=dev))
    A = torch.eye(3, device=dev).repeat(3, 1, 1)
    with pytest.raises(RuntimeError, match="out of memory"):
        v.project(A)
    w = ab.Volume(b, dev)
    w._acc()
    x = torch.zeros(3, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    c = torch.ones(3, b, b // 2 + 1, device=dev)
    with pytest.raises(RuntimeError, match="out of memory"):
        w.insert_soft(x, c, torch.arange(3, device=dev), A[:, None], torch.zeros(3, 1, 2, device=dev),
                      torch.ones(3, 1, device=dev), torch.ones(3, 1, device=dev), torch.ones(3, 2, device=dev),
                      torch.zeros(2, 2, device=dev), b / 2 - 1, 1.0)
    g = torch.tensor([-1.0, 0.0, 1.0])
    grid = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
    clf = types.SimpleNamespace(dev=dev, box_a=b * 2.0, bmax=b)
    with pytest.raises(RuntimeError, match="out of memory"):
        ab.score_poses(clf, torch.arange(3), A[:, None], torch.zeros(3, 2), [v, v], torch.arange(3) % 2, 8.0,
                       shifts=grid)
    assert not off and float(w.acc.abs().sum()) == 0.0


def test_every_kernel_fallback_of_the_3d_core_asks_whether_it_was_out_of_memory():
    """Every place of abinitio.py that turns the kernels off after an error (splat.disable) first lets an
    out-of-memory error through by gpu.is_oom - not by `except gpu.OutOfMemoryError`, which misses the RuntimeError a
    kernel's launcher raises (the local search's fused scoring and posterior moments are checked here: they run
    inside a refinement's batch)."""
    import inspect
    lines = inspect.getsource(ab).splitlines()
    at = [i for i, l in enumerate(lines) if "splat.disable(" in l]
    assert len(at) >= 7
    for i in at:
        before = "\n".join(lines[max(0, i - 8):i])
        assert "gpu.is_oom(" in before, f"abinitio.py line {i + 1}: {lines[i].strip()}"
    assert not [i + 1 for i, l in enumerate(lines) if l.strip().startswith("except gpu.OutOfMemoryError")]
