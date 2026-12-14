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
