# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Linear algebra on NVIDIA cards below compute capability 8.0: PyTorch's MAGMA has no kernels there, so gpu.py sends
it through cuSOLVER (gpu.MAGMA_MIN_CC)."""
import pytest
import torch

from celeris import gpu


def _run(monkeypatch, caps, hip=None):
    chosen = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(caps))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: caps[i])
    monkeypatch.setattr(torch.backends.cuda, "preferred_linalg_library", lambda lib=None: chosen.append(lib))
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    gpu._linalg_library()
    return chosen


def test_cards_below_8_0_use_cusolver(monkeypatch):
    assert _run(monkeypatch, [(7, 5)]) == ["cusolver"]
    assert _run(monkeypatch, [(8, 9), (7, 5)]) == ["cusolver"]           # one old card in the machine is enough


def test_newer_cards_and_rocm_keep_the_default(monkeypatch):
    assert _run(monkeypatch, [(8, 9)]) == []
    assert _run(monkeypatch, [(12, 0), (8, 6)]) == []
    assert _run(monkeypatch, [(7, 0)], hip="6.2") == []
    assert _run(monkeypatch, []) == []


def test_a_card_that_cannot_be_asked_changes_nothing(monkeypatch):
    chosen = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setattr(torch.backends.cuda, "preferred_linalg_library", lambda lib=None: chosen.append(lib))
    gpu._linalg_library()
    assert chosen == []


def test_choosing_the_backend_registers_the_choice_without_starting_cuda(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "_lazy_call", lambda f, **kw: calls.append(f))
    assert gpu._find_backend() == "cuda"
    assert calls == [gpu._linalg_library]


@pytest.mark.skipif(not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)), reason="needs an NVIDIA GPU")
def test_batched_inverses_of_every_size_run_on_this_card():
    # MAGMA's batched LU failed from 24 x 24 at batch 512 on Turing cards; small ones took another path
    gpu._find_backend()
    torch.cuda.init()
    d = torch.device("cuda")
    for n, b in ((8, 4096), (24, 512), (64, 512), (128, 256)):
        a = torch.eye(n, device=d) * 2 + 0.01 * torch.randn(b, n, n, device=d)
        ai = torch.linalg.inv(a)
        assert float((ai @ a - torch.eye(n, device=d)).abs().max()) < 1e-4
