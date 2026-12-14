# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The global search's kept projections (abinitio.GLOBAL_KEEP_PROJ) and score_poses' fused 3 x 3 offset grid
(SCORE_POSES_FUSED): the same candidates and scores as the paths they replace (float32 summation order aside).
The fused scoring needs splat's kernels (a GPU); the kept projections run on the CPU too."""
import pytest
import torch

from celeris import abinitio as ab, splat

from test_score_blocks import _case


@pytest.fixture
def flags():
    keep = (ab.GLOBAL_KEEP_PROJ, ab.RESCUE_TF32, ab.SCORE_POSES_FUSED)
    yield
    ab.GLOBAL_KEEP_PROJ, ab.RESCUE_TF32, ab.SCORE_POSES_FUSED = keep


@pytest.mark.parametrize("topk,S", [(1, 1), (1, 9), (5, 9)])
def test_kept_projections_match_chunked_search(flags, topk, S):
    clf, refs, A, t, half = _case(n=13, J=1, b=16)
    for r in refs:
        r.projection_layout()
    A, t = A[:, 0], t[:, 0]
    idx = torch.arange(len(A))
    g = torch.tensor([-1.5, 0.0, 1.5])
    shifts = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2) if S > 1 else None
    out = {}
    ab.RESCUE_TF32 = False
    for keep in (False, True):
        ab.GLOBAL_KEEP_PROJ = keep
        out[keep] = ab.global_search(clf, idx, A, t, refs, half, 8.0, 20.0, shifts=shifts, topk=topk, log=lambda *a: None)
    old, new = out[False], out[True]
    assert torch.allclose(old[1], new[1], rtol=1e-4, atol=1e-4)          # best / top-k scores
    assert torch.allclose(old[0], new[0], atol=1e-6)                       # the same orientations
    assert torch.allclose(old[2], new[2], rtol=1e-5, atol=1e-5)            # current-pose score
    if S > 1:
        assert torch.allclose(old[3], new[3])                              # and shifts


def test_fused_poses_match_torch(flags):
    clf, refs, A, t, half = _case(n=9, J=6, b=24)
    for r in refs:
        r.projection_layout()
    if refs[0].ft is None or refs[0].ft.dtype != torch.float32 or not splat.enabled(refs[0].ft):
        pytest.skip("splat kernels not available here")
    idx = torch.arange(len(A))
    g = torch.tensor([-0.7, 0.0, 0.7])
    offs = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
    tb = t[:, :1].expand(-1, 6, -1).reshape(9, 2, 3, 2)[:, :, :1].expand(-1, -1, 3, -1).reshape(9, 6, 2)  # 2 blocks
    res = {}
    for fused in (False, True):
        ab.SCORE_POSES_FUSED = fused
        res[fused] = (ab.score_poses(clf, idx, A, t[:, 0], refs, half, 8.0, shifts=offs),
                      ab.score_poses(clf, idx, A, tb, refs, half, 8.0, shifts=offs, t_blocks=2))
    for k in range(2):
        (l0, s0), (l1, s1) = res[False][k], res[True][k]
        assert torch.allclose(l0, l1, rtol=1e-4, atol=1e-4)
        assert torch.allclose(s0, s1)
