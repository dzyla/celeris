# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Chunked pose reduction against an explicit Fourier sum, including pose indexing.

Run on CPU in CI; CELERIS_DEVICE=cuda also checks the actual GPU GEMMs.
"""
from types import SimpleNamespace

import pytest
import torch

from celeris import gpu
from celeris.engine import Classifier2D


@pytest.mark.parametrize("evidence,scale,temp", [(False, False, 1.), (True, False, 1.7),
                                                (False, True, 1.3), (True, True, 1.)])
@pytest.mark.parametrize("mc", [2, 13, 1000])
def test_coarse_scores_fourier_oracle(evidence, scale, temp, mc):
    torch.manual_seed(17)
    dev = gpu.default()
    K, R, n, T, b, bh = 5, 4, 3, 3, 8, 5
    refs = torch.randn(b, K * R, bh, dtype=torch.complex64, device=dev)
    q = torch.randn(n, b, bh, dtype=torch.complex64, device=dev)
    tg = torch.tensor([-1.2, 0, 1.2], device=dev)
    ex = torch.exp(-2j * torch.pi * torch.arange(bh, device=dev)[:, None] * tg / b)
    ey = torch.exp(-2j * torch.pi * tg[:, None] * torch.fft.fftfreq(b, device=dev)[None])
    z = (q[..., None] * ex[None, None]).permute(1, 2, 0, 3).reshape(b, bh, n * T)
    d = torch.rand(n, K * R, device=dev) + 1
    prior = torch.rand(K, device=dev).log().repeat_interleave(R)
    c = dict(R=R, T1=T, b_al=b, mc=mc, EyT=ey, logprior=prior, temp=temp, by_evidence=evidence)
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = SimpleNamespace(n_classes=K, particle_scale=scale)
    actual, poses = clf._coarse_scores(c, refs, z, d)

    # Independent direct sum over both Fourier axes: (class*rotation, particle, ty, tx).
    cc = torch.einsum("ymf,nyf,fx,ty->mntx", refs, q, ex, ey).real
    ll = cc.clamp_min(0).square() / d.T[:, :, None, None] if scale else 2 * cc - d.T[:, :, None, None]
    ll = (ll + prior[:, None, None, None]) / temp
    flat = ll.view(K, R, n, T, T).permute(0, 2, 1, 3, 4).reshape(K, n, -1)
    expected, best = flat.max(-1)
    if evidence:
        expected = torch.logsumexp(flat, -1)
    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=2e-5)
    assert torch.equal(poses, best)


@pytest.mark.parametrize("evidence", [False, True])
def test_coarse_scores_ties_and_nonfinite(evidence):
    dev = gpu.default()
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = SimpleNamespace(n_classes=3, particle_scale=False)
    c = dict(R=4, T1=3, b_al=2, mc=5, EyT=torch.ones(3, 2, dtype=torch.complex64, device=dev),
             logprior=torch.zeros(12, device=dev), temp=1., by_evidence=evidence)
    refs = torch.zeros(2, 12, 2, dtype=torch.complex64, device=dev)
    z = torch.ones(2, 2, 6, dtype=torch.complex64, device=dev)
    d = torch.zeros(2, 12, device=dev)
    d[1] = torch.nan
    scores, poses = clf._coarse_scores(c, refs, z, d)
    assert torch.equal(poses[:, 0], torch.zeros(3, dtype=torch.long, device=dev))
    torch.testing.assert_close(scores[:, 0], torch.full((3,), 36., device=dev).log() if evidence
                               else torch.zeros(3, device=dev))
    assert torch.isnan(scores[:, 1]).all()  # caller drops these particles, as in the dense path


def test_average_batch_fits_free_memory():
    """Classifier2D.average's step: the fixed 512 on a CPU, within half the free device memory on a GPU (1.4 GB left
    at bm 320: a few tens of particles, not 512), never under 8."""
    from celeris.engine import AVERAGE_BYTES, average_batch
    assert average_batch(512, 320, None) == 512
    n = average_batch(512, 320, int(1.4e9))
    assert 8 <= n < 512 and n * AVERAGE_BYTES * 320 ** 2 <= 0.5 * 1.4e9, n
    assert average_batch(512, 64, int(20e9)) == 512
    assert average_batch(512, 600, 0) == 8
    assert average_batch(4, 320, int(20e9)) == 4             # (never above the batch asked for)
