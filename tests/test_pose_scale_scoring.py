# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fixed contrast scoring against an explicit residual, including offsets and partitioning.

Run with CELERIS_DEVICE=cuda (preferred) or cpu. Does not change refinement defaults.
"""
from types import SimpleNamespace

import pytest
import torch

from celeris import abinitio as ab, gpu
from celeris.engine import Optics, ctf_2d, freqs


def _case():
    dev = gpu.default()
    b, n, J = 16, 4, 3
    rng = torch.Generator().manual_seed(17)
    refs = []
    for _ in range(2):
        v = ab.Volume(b, dev)
        v.set_real(torch.randn(b, b, b, generator=rng))
        refs.append(v)
    angles = torch.rand(n * J, 3, generator=rng) * torch.tensor([360., 180., 360.])
    A = ab.euler_to_matrix(*angles.T).reshape(n, J, 3, 3).to(dev)
    t = torch.randn(n, J, 2, generator=rng).to(dev)
    half = torch.arange(n) % 2
    scales = torch.tensor([.25, .7, 1.5, 3.], device=dev)
    ctf = torch.zeros(n, 6)
    ctf[:, 0] = torch.linspace(8000., 20000., n)
    ctf[:, 1] = ctf[:, 0] + 1000
    ctf[:, 2], ctf[:, 5] = 23., 1.
    optics = Optics(300., 2.7, .1)
    x = torch.fft.rfft2(torch.randn(n, b, b, generator=rng).to(dev), norm="forward")
    clf = SimpleNamespace(dev=torch.device(dev), bmax=b, box_a=b*3., ctf_p=ctf, optics=optics,
                          _fetch_align=lambda idx, d, box: x[idx].to(d))
    return clf, refs, A, t, half, scales, x


def _explicit(clf, refs, A, t, half, scales, x, shifts):
    b, box_a = clf.bmax, clf.box_a
    fy, fx = freqs(b, clf.dev)
    kr = torch.sqrt(fy[:, None]**2 + fx[None]**2)
    band = (kr >= 1) & (kr <= box_a/8.)
    hw = ab.half_plane_weight(fx, band)
    sig = 1 + torch.arange(int(kr.max())+2, device=clf.dev).float()/10
    w = hw / sig[kr[band].round().long()]
    C = ctf_2d(clf.ctf_p.to(clf.dev), clf.optics, fy, fx, box_a)
    expect = torch.empty(A.shape[:2], device=clf.dev)
    for i in range(len(A)):
        for j in range(A.shape[1]):
            p = refs[int(half[i])].project(A[i,j][None])[0] * C[i]
            vals = []
            for shift in shifts:
                at = t[i] if t.ndim == 2 else t[i,j]
                at = at + shift
                m = scales[i] * p * torch.exp(-2j*torch.pi*(fx[None]*at[0]+fy[:,None]*at[1])/box_a)
                # Direct squared residual plus the pose-independent image-power term.
                vals.append((-.5*(x[i,band]-m[band]).abs().square()*w).sum()
                            + (.5*x[i,band].abs().square()*w).sum())
            expect[i,j] = torch.stack(vals).max()
    return expect, sig


@pytest.mark.parametrize("per_candidate", [False, True])
def test_fixed_scales_match_residual(per_candidate):
    clf, refs, A, t, half, scales, x = _case()
    t = t if per_candidate else t[:,0]
    offsets = torch.tensor([[0.,0.],[1.,-1.],[-1.,1.]], device=clf.dev)
    expected, sigma = _explicit(clf, refs, A, t, half, scales, x, offsets)
    got, _ = ab.score_poses(clf, torch.arange(len(A)), A, t, refs, half, 8., sigma2=sigma,
                            shifts=offsets, particle_scales=scales)
    assert torch.allclose(got, expected, atol=2e-6, rtol=2e-5)
    legacy, _ = ab.score_poses(clf, torch.arange(len(A)), A, t, refs, half, 8., sigma2=sigma, shifts=offsets)
    assert not torch.allclose(legacy, expected, atol=1e-6)


def test_global_and_partitioned_scoring_agree(monkeypatch):
    clf, refs, _, t, half, scales, x = _case()
    # A tiny exhaustive orientation grid, preserving global_search's actual hypothesis construction.
    rot, tilt = torch.tensor([0., 80.]), torch.tensor([30., 100.])
    monkeypatch.setattr(ab, "sphere_directions", lambda step: (rot, tilt))
    dirs = ab.euler_to_matrix(rot, tilt, torch.zeros_like(rot))
    Ah = (ab.rotz(torch.tensor([0.,180.]))[:,None] @ dirs[None]).reshape(-1,3,3).to(clf.dev)
    A = Ah[None].expand(len(half),-1,-1,-1)
    t = t[:,0]
    offsets = torch.tensor([[0.,0.],[1.,-1.]], device=clf.dev)
    expected, sigma = _explicit(clf, refs, A, t, half, scales, x, offsets)
    idx = torch.arange(len(half))
    _, scores, current, _ = ab.global_search(clf, idx, A[:,0], t, refs, half, 8., 180., sigma2=sigma,
                                             shifts=offsets, particle_scales=scales)
    assert torch.allclose(scores, expected.max(1).values, atol=2e-6, rtol=2e-5)
    explicit_current, _ = _explicit(clf, refs, A[:,:1], t, half, scales, x, torch.zeros(1,2,device=clf.dev))
    assert torch.allclose(current, explicit_current[:,0], atol=2e-6, rtol=2e-5)
    # Partition the rows on one device; catches an unsliced per-particle vector without claiming multi-GPU coverage.
    monkeypatch.setattr(ab, "on_devices", lambda c,n,work: [work(0,2,c.dev),work(2,4,c.dev)])
    _, multi_scores, _, _ = ab.global_search_multi(clf, idx, A[:,0], t, refs, half, 8., 180., sigma2=sigma,
                                                  shifts=offsets, particle_scales=scales)
    multi, _ = ab.score_poses_multi(clf, idx, A, t, refs, half, 8., sigma2=sigma,
                                    shifts=offsets, particle_scales=scales)
    assert torch.allclose(multi_scores, scores, atol=2e-6, rtol=2e-5)
    assert multi.device.type == "cpu"                # score_poses_multi returns its blocks on the host (rescue OOM fix)
    assert torch.allclose(multi.to(expected.device), expected, atol=2e-6, rtol=2e-5)


def test_fixed_scale_validation_and_legacy_identity():
    clf, refs, A, t, half, scales, _ = _case()
    idx = torch.arange(len(half))
    legacy, _ = ab.score_poses(clf, idx, A, t, refs, half, 8.)
    unit, _ = ab.score_poses(clf, idx, A, t, refs, half, 8., particle_scales=torch.ones_like(scales))
    assert torch.equal(legacy, unit)
    for bad in (torch.ones(3), [1.,0.,1.,1.], [1.,float("nan"),1.,1.]):
        with pytest.raises(ValueError, match="finite positive"):
            ab.score_poses(clf, idx, A, t, refs, half, 8., particle_scales=bad)
    with pytest.raises(ValueError, match="not both"):
        ab.global_search(clf, idx, A[:,0], t[:,0], refs, half, 8., 180., scaled=True, particle_scales=scales)
