# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""score_poses_multi in blocks of particles: the same scores and shifts as one call, results on the host.

A rescue of 757k particles x 459 candidates moved every candidate pose to the GPU at once (11.7 GB, out of memory
on a 16 GB card: a Refine3D of one of our data sets); the particles now go in memory-sized blocks. Runs on the CPU too."""
from types import SimpleNamespace

import torch

from celeris import abinitio as ab, gpu
from celeris.engine import Optics


def _case(n=11, J=5, b=16):
    dev = gpu.default()
    g = torch.Generator().manual_seed(3)
    refs = []
    for _ in range(2):
        v = ab.Volume(b, dev)
        v.set_real(torch.randn(b, b, b, generator=g))
        refs.append(v)
    ang = torch.rand(n * J, 3, generator=g) * torch.tensor([360., 180., 360.])
    A = ab.euler_to_matrix(*ang.T).reshape(n, J, 3, 3)
    t = torch.randn(n, J, 2, generator=g)
    ctf = torch.zeros(n, 6)
    ctf[:, 0] = torch.linspace(8000., 20000., n)
    ctf[:, 1] = ctf[:, 0] + 500
    ctf[:, 5] = 1.
    x = torch.fft.rfft2(torch.randn(n, b, b, generator=g).to(dev), norm="forward")
    clf = SimpleNamespace(dev=torch.device(dev), devs=[torch.device(dev)], bmax=b, box_a=b * 3.0, ctf_p=ctf,
                          optics=Optics(300., 2.7, .1), _fetch_align=lambda idx, d, box: x[idx].to(d))
    return clf, refs, A, t, torch.arange(n) % 2


def test_blocks_match_one_call():
    clf, refs, A, t, half = _case()
    offs = torch.tensor([[0., 0.], [1., -1.], [-1., 1.]])
    idx = torch.arange(len(A))
    ll1, ts1 = ab.score_poses_multi(clf, idx, A, t, refs, half, 8., shifts=offs, block=10 ** 6)
    ll3, ts3 = ab.score_poses_multi(clf, idx, A, t, refs, half, 8., shifts=offs, block=3)
    assert ll1.device.type == "cpu" and ts1.device.type == "cpu"
    assert ll1.shape == (len(A), A.shape[1]) and ts1.shape == (len(A), A.shape[1], 2)
    assert torch.allclose(ll1, ll3, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ts1, ts3)
    direct, dts = ab.score_poses(clf, idx, A, t, refs, half, 8., shifts=offs)
    assert torch.allclose(direct.cpu(), ll1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dts.cpu(), ts1)


def test_blocks_with_one_shift_per_particle():
    clf, refs, A, t, half = _case(n=7, J=4)
    idx = torch.arange(len(A))
    ll1, _ = ab.score_poses_multi(clf, idx, A, t[:, 0], refs, half, 8., block=10 ** 6)
    ll2, _ = ab.score_poses_multi(clf, idx, A, t[:, 0], refs, half, 8., block=2)
    assert torch.allclose(ll1, ll2, atol=1e-5, rtol=1e-5)


def test_lazy_candidates_and_reduce_equal_the_full_tables():
    """The rescue's polish: candidates R[j] @ base[i, k] made per block (_Cands, _CandShifts) and each
    block's scores reduced to the best (reduce) - bit-identical to the full (n, K x R) tables reduced afterwards, the
    blocks the same; the tables are never held whole (a rescue of 865k particles held 25 GB of them)."""
    clf, refs, A, t, half = _case(n=13, J=3)
    R = ab.local_rotations(3.0, 1)
    full = (R[None, None] @ A[:, :, None]).reshape(len(A), -1, 3, 3)
    lazy = ab._Cands(A, R)
    assert lazy.shape == full.shape and torch.equal(lazy[2:9], full[2:9])
    ft = t[:, :, None].expand(-1, -1, len(R), -1).reshape(len(A), -1, 2)
    assert torch.equal(ab._CandShifts(t, len(R))[0:13], ft)
    idx = torch.arange(len(A))
    offs = torch.tensor([[0., 0.], [1., -1.]])
    for blk in (4, 10 ** 6):
        ll, ts = ab.score_poses_multi(clf, idx, full, ft, refs, half, 8., shifts=offs, block=blk)
        k = ll.argmax(1)
        ar = torch.arange(len(A))
        v, Ab, tb = ab.score_poses_multi(clf, idx, lazy, ab._CandShifts(t, len(R)), refs, half, 8., shifts=offs,
                                         block=blk, reduce=ab._best_of(lazy))
        assert torch.equal(v, ll.max(1).values) and torch.equal(Ab, full[ar, k]) and torch.equal(tb, ts[ar, k])


def test_picked_candidates_equal_the_table():
    clf, refs, A, t, half = _case(n=9, J=4)
    R = ab.local_rotations(3.0, 1)
    full = (R[None, None] @ A[:, :, None]).reshape(len(A), -1, 3, 3)
    c = ab._Cands(A, R)
    j = torch.randint(0, full.shape[1], (6,), generator=torch.Generator().manual_seed(2))
    assert torch.equal(c.pick(2, 8, j), full[2:8][torch.arange(6), j])
    j2 = torch.randint(0, full.shape[1], (6, 3), generator=torch.Generator().manual_seed(3))
    assert torch.equal(c.pick(2, 8, j2), full[2:8][torch.arange(6)[:, None], j2])
