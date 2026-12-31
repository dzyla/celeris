# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

from collections.abc import Callable
from typing import Any
import pytest
import torch

from celeris import _phase_replay as pr, abinitio as ab, gpu


@pytest.mark.skipif(pr.twist is None, reason="optional MT19937 helper")
@pytest.mark.parametrize("skip,size", [(0, 624), (624, 1248), (16, 625), (627, 2096), (1248, 1279)])
def test_predicted_boundary(skip: int, size: int) -> None:
    g = torch.Generator().manual_seed(2**44 + 7)
    torch.randn(skip, generator=g)
    next_state = pr._after(g.get_state(), size)
    torch.randn(size, generator=g)
    assert torch.equal(next_state, g.get_state())


@pytest.mark.skipif(pr.twist is None, reason="optional MT19937 helper")
@pytest.mark.parametrize("n", [128, 129])
def test_parallel_draws_match_serial_and_resume(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    shape = (n,) * 3
    g = torch.Generator().manual_seed(42)
    ref = torch.Generator().manual_seed(42)
    for count in (3, 2):
        draws = pr.parallel_draws(shape, count, g)
        assert draws is not None
        for draw in draws:
            expected = torch.randn(shape, generator=ref)
            assert torch.equal(draw.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(g.get_state(), ref.get_state())


def test_unsupported_generator_is_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    monkeypatch.setattr(pr, "twist", None)
    g = torch.Generator().manual_seed(1)
    before = g.get_state()
    assert pr.parallel_draws((128,) * 3, 2, g) is None
    assert torch.equal(before, g.get_state())


@pytest.mark.skipif(pr.twist is None, reason="optional MT19937 helper")
def test_bad_boundary_discards_batch_and_retries_from_original_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    monkeypatch.setattr(ab, "_NOISE", {})
    monkeypatch.setattr(ab, "_NOISE_END", {})
    monkeypatch.setattr(ab, "_noise_budget", lambda: 128 << 20)
    real = pr._after
    shape = (128,) * 3
    # Pass the probe but predict one extra SIMD block before draw two.
    monkeypatch.setattr(pr, "_after", lambda state, n: real(state, n + 16 if n == 128 ** 3 else n))
    ref = torch.Generator().manual_seed(17)
    for draw in ab.phase_noise(shape, 17, 2):
        assert torch.equal(draw, torch.randn(shape, generator=ref))
    assert torch.equal(ab._NOISE_END[shape, 17][1], ref.get_state())


@pytest.mark.parametrize("n", [624, 625, 39935, 39936, 39937, 91127])
def test_phase_checkpoints_match_cpu_uniforms(n: int) -> None:
    import numpy as np

    if pr.checkpoints is None:
        pytest.skip("requires MT19937 checkpoints")
    seed = 2**42 + 5
    generator = torch.Generator().manual_seed(seed)
    stride = 624 * pr._rounds(n)
    for states in pr._states(n, 3, seed):
        expected = torch.rand(n + (16 if n % 16 else 0), generator=generator)
        positions = list(range(0, n, stride))
        if n % 16:
            positions.append(n)
        for offset, row in zip(positions, states, strict=True):
            mt = np.random.RandomState(0)
            mt.set_state(("MT19937", row.numpy().view(np.uint32), 624, 0, 0.))
            ref = expected[offset:offset + 624]
            u = mt.randint(0, 2**32, len(ref), dtype=np.uint32) & 0xffffff
            np.testing.assert_array_equal(u, ref.numpy() * 2**24)


@pytest.mark.parametrize("n", [128, 129, 130])
def test_device_phase_replay(n: int, monkeypatch: pytest.MonkeyPatch) -> None:
    dev = gpu.default()
    shape = (n,) * 3
    if not pr.eligible(shape, 0, 8, dev):
        pytest.skip("requires supported NVIDIA hardware and native helper")
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        seq = ab._fsc_noise(shape, 0, 8, dev)
        if not isinstance(seq, pr.Draws):
            pytest.skip("runtime does not reproduce CPU normals")
        g = torch.Generator().manual_seed(0)
        for i in range(8):
            ref = torch.randn(shape, generator=g)
            assert torch.equal(seq[i].cpu().view(torch.int32), ref.view(torch.int32))
        assert torch.equal(seq[-1].cpu(), ref)
        with pytest.raises(IndexError):
            seq[8]
        monkeypatch.setenv("CELERIS_PHASE_REPLAY", "0")
        assert not pr.eligible(shape, 0, 8, dev)


def test_phase_replay_rejects_one_bit_difference(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext

    if pr.checkpoints is None:
        pytest.skip("requires MT19937 checkpoints")
    calls = []

    def corrupted(kernel: Callable, states: torch.Tensor, shape: tuple[int, ...], dev: torch.device | str) -> Any:
        x = torch.randn(shape, generator=torch.Generator().manual_seed(0))
        x.view(torch.int32)[-1] ^= 1
        calls.append(shape)
        return x

    monkeypatch.setattr(gpu, "use", lambda dev: nullcontext())
    monkeypatch.setattr(gpu, "compile_kernel", lambda *args: object())
    monkeypatch.setattr(pr, "_draw", corrupted)
    assert pr._verified.__wrapped__(torch.device("cpu")) is None
    assert calls == [(131072,)]


@pytest.mark.parametrize("box, rounds", [(255, 64), (256, 128), (399, 128), (400, 256)])
def test_checkpoint_spacing(box: int, rounds: int) -> None:
    assert pr._rounds(box**3) == rounds
