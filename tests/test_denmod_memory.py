# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""DensityModify's memory (denmod.py): at box 604 (EMPIAR-10216, 0.82 A/px, the solvent mask 1 % of the box) it ran
out of memory on a 24 GB card, 26.2 GiB at its peak, ~12 GiB of it the solvent prior's float64 copies of the solvent
voxels. Checked here: the chunked moments give the old fit's numbers; density_modify plans its device from the free
memory (box 604 within ~20 GB, else the CPU with a log line); on a GPU, its peak per voxel stays under the plan's
BYTES_PER_VOXEL and the CPU fallback gives the GPU's halves.

    CELERIS_DEVICE=cpu pytest -q tests/test_denmod_memory.py
"""
import numpy as np
import pytest
import torch

from celeris import abinitio, denmod, gpu
from celeris.denmod import DensityModifySettings, density_modify, fit_prior


def _old_k1(x, w, sigma, iters=80):
    """fit_prior's k = 1 path before the chunked moments (the voxels gathered in float64)."""
    x = x.reshape(-1).double()
    w = w.reshape(-1).double()
    sel = torch.nonzero(w > 0)[:, 0]
    xs, ws = x[sel], w[sel]
    mean = float((ws * xs).sum() / ws.sum())
    var_x = float(((xs - mean) ** 2 * ws).sum() / ws.sum())
    s2 = float(sigma) ** 2
    mu = float(xs[::max(1, len(xs) // 100_000)].median())
    v = max(var_x - s2, 1e-6 * var_x + 1e-12)
    for _ in range(iters):
        tot = v + s2
        c = v / tot
        mu = mu + c * (mean - mu)
        v = max(c * c * var_x + v * s2 / tot, 1e-8 * var_x + 1e-12)
    return mu, v


@pytest.mark.parametrize("chunk", [1000, 1 << 24])
def test_chunked_solvent_prior_is_the_old_fit(monkeypatch, chunk):
    monkeypatch.setattr(denmod, "MOMENT_CHUNK", chunk)
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(250_000, generator=g) * 3 + 0.7).float()
    w = (torch.rand(250_000, generator=g) > 0.3).float() * torch.rand(250_000, generator=g)
    w[::7] = 0
    pi, mu, v = fit_prior(x, w, 1.3, 1)
    mu0, v0 = _old_k1(x, w, 1.3)
    assert float(pi) == 1.0
    assert abs(float(mu) - mu0) <= 1e-9 * max(1.0, abs(mu0))
    assert abs(float(v) - v0) <= 1e-9 * v0
    # the median's sample: the same voxels as x[w > 0][::step]
    _, _, sample = denmod._weighted_moments(x, w, torch.float64, 1000)
    xs = x[w > 0].double()
    assert torch.equal(sample, xs[::max(1, len(xs) // 1000)])


def test_protein_prior_unchanged_by_selecting_first():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(40, 40, 40, generator=g).float()
    w = torch.zeros_like(x)
    w[10:30, 10:30, 10:30] = 1
    sig = (0.5 + torch.rand(x.shape, generator=g)).float()
    a = fit_prior(x, w, sig, 3)
    xw, ww, sw = x.reshape(-1).double(), w.reshape(-1).double(), sig.reshape(-1).double()   # the old order: widen, select
    sel = torch.nonzero(ww > 0)[:, 0]
    b = fit_prior(xw[sel], ww[sel], sw[sel], 3)
    for p, q in zip(a, b):
        assert torch.allclose(p, q, rtol=1e-12, atol=0)


def test_box_604_planned_within_20_gb(monkeypatch):
    """The plan: box 604 fits in 20 GiB of free memory (the measured peak 17.05 - 18.11 GiB); with less it goes to the
    CPU and says so - never an out-of-memory error."""
    monkeypatch.setattr(gpu, "is_gpu", lambda d: True)
    lines = []
    monkeypatch.setattr(abinitio, "_free", lambda d: 20 * 2 ** 30)
    assert denmod._plan_device(604, "cpu", lines.append) == torch.device("cpu")    # (a "GPU" here: kept)
    assert not lines
    assert denmod.BYTES_PER_VOXEL * 604 ** 3 + denmod.BYTES_FIXED <= 20 * 2 ** 30
    monkeypatch.setattr(abinitio, "_free", lambda d: 15e9)
    gpu_dev = torch.device("cpu")
    out = denmod._plan_device(604, gpu_dev, lines.append)
    assert out.type == "cpu" and len(lines) == 1 and "on the CPU" in lines[0] and "box 604" in lines[0]


def _halves(n=96, seed=0):
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[:n, :n, :n] - n / 2
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    truth = np.zeros((n,) * 3, np.float32)
    pts = rng.uniform(-n / 6, n / 6, (900, 3)) + n / 2
    for p in pts.astype(int):
        truth[p[0], p[1], p[2]] += 1
    k = np.fft.fftfreq(n)
    kz, ky, kx = np.meshgrid(k, k, np.fft.rfftfreq(n), indexing="ij")
    s2 = kx ** 2 + ky ** 2 + kz ** 2
    truth = np.fft.irfftn(np.fft.rfftn(truth) * np.exp(-30 * s2), s=truth.shape).astype(np.float32)
    truth /= truth.std()
    hs = []
    for _ in range(2):
        nz = np.fft.irfftn(np.fft.rfftn(rng.standard_normal(truth.shape)) * np.exp(20 * np.minimum(s2, 0.25)),
                           s=truth.shape)
        hs.append((truth + 4 * nz / nz.std()).astype(np.float32))
    mask = np.clip((n / 4 + 4 - r) / 6, 0, 1).astype(np.float32)
    return hs, mask


@pytest.mark.skipif(not torch.cuda.is_available() or torch.device(gpu.default()).type == "cpu", reason="needs a GPU")
def test_gpu_peak_within_the_plan_and_cpu_fallback_same():
    dev = torch.device(gpu.default())
    n = 256
    hs, mask = _halves(n)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    r = density_modify(hs[0], hs[1], mask, 1.0, DensityModifySettings(), dev=dev, log=lambda *a: None, lean=True)
    peak = torch.cuda.max_memory_allocated(dev) - base
    assert peak <= denmod.BYTES_PER_VOXEL * n ** 3 + denmod.BYTES_FIXED, f"{peak / n ** 3:.1f} bytes per voxel"
    assert r["half1"].device.type == dev.type
    # the CPU fallback: the same halves, returned on the caller's device
    lines = []
    orig = abinitio._free
    try:
        abinitio._free = lambda d: 1e6
        rc = density_modify(hs[0], hs[1], mask, 1.0, DensityModifySettings(), dev=dev, log=lines.append, lean=True)
    finally:
        abinitio._free = orig
    assert rc.get("device") == "cpu" and any("on the CPU" in x for x in lines)
    assert rc["half1"].device.type == dev.type
    for k in ("half1", "half2"):
        a, b = r[k].float(), rc[k].float()
        assert float((a - b).abs().max() / a.std()) < 1e-3
    assert abs(r["resolution_a"] - rc["resolution_a"]) < 1e-6 * r["resolution_a"] + 1e-3
