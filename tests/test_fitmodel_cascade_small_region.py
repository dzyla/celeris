# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression test : a region mask of a few voxels of the search's grid has no
voxel on the coarse stage's grid (twice the pixel). The coarse scores are then all "not allowed" and rank nothing: the
64 rotations kept were the grid's first 64, and the placement the full search finds inside the region was not scored.

    CELERIS_DEVICE=cpu pytest -q test_cascade_small_region.py     (PYTHONPATH with the repo's tests/)
"""
import numpy as np
import torch

from celeris import modelfit as mf
from celeris import modelval as mv

from test_modelfit import APIX, N, _map, _rot, globule


def test_a_region_empty_at_the_coarse_pixel_is_searched_in_full():
    m = globule()
    Rt = _rot(3)
    shift = np.array([4.1, -3.3, 2.7])
    truth = mv.moved(m, Rt, (N // 2) * APIX + shift - Rt @ m.xyz.mean(0))
    start = mv.moved(m, _rot(7), [100.0, -50.0, 20.0])
    V = torch.as_tensor(_map(truth, N, APIX), device=mf._dev())
    c = (torch.arange(N, dtype=torch.float32, device=V.device) - N // 2) * APIX
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    region = (((x - shift[0]) ** 2 + (y - shift[1]) ** 2 + (z - shift[2]) ** 2) < 3.0 ** 2).float()
    quiet = (lambda *a: None)
    # the case: positions at the search's pixel, none at the coarse stage's
    assert bool(mf._Correlator(V, APIX, start, 8.0, region).allowed.any())
    assert not bool(mf._Correlator(V, APIX, start, 16.0, region, mf.CASCADE_PIXEL).allowed.any())
    g0 = mf.global_search(V, APIX, start, 8.0, 8.0, region, log=quiet)
    lines = []
    g1 = mf.global_search(V, APIX, start, 8.0, 8.0, region, cascade=True, log=lines.append)
    p0, p1 = mf.peaks(g0, 1)[0], mf.peaks(g1, 1)[0]
    assert g1["cascade"].get("full") and "R_all" not in g1 and len(g1["score"]) == g0["rotations"], g1["cascade"]
    assert abs(p0[0] - p1[0]) < 1e-5 and np.allclose(p0[1], p1[1]) and np.allclose(p0[2], p1[2])
    assert "no position" in lines[-1]
