# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tomo_pick.phase_random (TomoPick's null_tomogram control and phase-randomised template): the input's Fourier
amplitudes with random phases, on the tensor's own device (CPU when the GPU has no room), the noise drawn on the CPU
in slabs from the seed - so the map is the same on any device. CPU (and the GPU when there is one); ~5 s."""
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import tomo_pick as tp


def _vol(shape=(37, 48, 52), seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g).cumsum(2) / 10.0


def test_amplitudes_kept_phases_random():
    v = _vol()
    out = tp.phase_random(v, seed=3)
    assert torch.is_tensor(out) and out.dtype == torch.float32 and out.shape == v.shape
    fi, fo = torch.fft.rfftn(v.double()).abs(), torch.fft.rfftn(out.double()).abs()
    assert float((fo - fi).abs().sum() / fi.sum()) < 1e-5            # the same amplitude spectrum
    assert abs(float(torch.corrcoef(torch.stack([v.flatten(), out.flatten()]))[0, 1])) < 0.1  # nothing of the map
    assert torch.equal(out, tp.phase_random(v, seed=3))                 # reproducible by seed
    assert not torch.equal(out, tp.phase_random(v, seed=4))


def test_array_in_array_out_and_slabs(monkeypatch):
    v = _vol((5, 16, 18))
    a = tp.phase_random(v.numpy(), seed=1)
    assert isinstance(a, np.ndarray) and a.dtype == np.float32 and a.shape == (5, 16, 18)
    monkeypatch.setattr(tp, "PHASE_RANDOM_SLAB", 2)                     # (noise drawn in 3 slabs of the same stream)
    assert np.array_equal(a, tp.phase_random(v.numpy(), seed=1))


@pytest.mark.skipif(not gpu.is_gpu(gpu.default()), reason="needs a GPU")
def test_same_map_on_the_gpu_and_cpu_fallback(monkeypatch):
    v = _vol((64, 72, 80))
    cpu = tp.phase_random(v, seed=7)
    on = tp.phase_random(v.to(gpu.default()), seed=7)
    assert gpu.is_gpu(on.device)
    assert float((on.cpu() - cpu).abs().max()) < 1e-4 * float(cpu.abs().max())
    import celeris.engine as eng
    monkeypatch.setattr(eng, "gpu_free", lambda dev: 0)                # no room: the CPU, the same map
    off = tp.phase_random(v.to(gpu.default()), seed=7)
    assert off.device.type == "cpu" and torch.allclose(off, cpu)
