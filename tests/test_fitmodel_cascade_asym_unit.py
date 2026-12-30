# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression test : the coarse-to-fine search in a map with a point group.

Both rotation grids are cut to one asymmetric unit (modelfit.asymmetric_unit), where a placement (R, T) and its mates
(S R, S T) are one placement. A kept coarse rotation next to the unit's boundary has part of its neighbourhood on the
other side: those fine rotations are in the unit only as their mates, near S Rk. Stage 2 must score them too, or the
fine rotation the full search of the unit scores best for a placement near the boundary is never scored.

The coarse stage is replaced by an ideal one (a coarse rotation scores by its closeness to the true rotation or a
mate), so the test needs no map and runs in seconds on the CPU:

    CELERIS_DEVICE=cpu pytest -q test_cascade_asym_unit.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import modelfit as mf
from celeris.abinitio import symmetry_ops

# a true rotation (quaternion x, y, z, w) next to the C2 unit's boundary at a 6 degree step: the unit's fine rotation
# nearest it (5.8 degrees) lies within 1.5 coarse steps only of a mate S Rk of the kept coarse rotations
CASES = [("C2", 6.0, [0.12252008571338456, -0.5672901779528691, -0.09028789337051327, 0.051468409708988125])]


def _stage2(monkeypatch, sym, step, quat):
    ops = [S for S in symmetry_ops(sym).double()]
    pops = [S.numpy() for S in ops[1:]]
    Rt = mf.quat_to_matrix(torch.as_tensor([quat], dtype=torch.float64))[0].float()
    Rf = mf.rotation_grid(mf.rotations_for_step(step)).float()
    Rf = Rf[mf.asymmetric_unit(Rf, pops)]

    def closeness(Rs):                                   # max over the group of trace((S R)^T Rt)
        return torch.stack([torch.einsum("ab,nbc,ac->n", S.float(), Rs.float(), Rt) for S in ops]).max(0).values

    class Ideal:                                         # stands in for _Correlator: no map
        N, rad = 8, 60.0

        def __init__(self, *a, **k):
            pass

        def run(self, Rs, per_rot=3, log=print):
            b = torch.full((len(Rs), per_rot), -2.0)
            b[:, 0] = (closeness(Rs) - 1) / 2            # cos of the angle to the truth
            return b, np.zeros((len(Rs), per_rot, 3))

    monkeypatch.setattr(mf, "_Correlator", Ideal)
    idx, info, _ = mf.cascade_stage1(torch.zeros(8, 8, 8), 1.0, None, 8.0, step, None, pops, Rf, Ideal(),
                                     log=lambda *a: None)
    return idx, info, closeness(Rf)


@pytest.mark.parametrize("sym,step,quat", CASES)
def test_stage2_scores_the_neighbourhood_across_the_unit_boundary(monkeypatch, sym, step, quat):
    idx, info, close = _stage2(monkeypatch, sym, step, quat)
    assert idx is not None and info["fine_share"] < mf.CASCADE_FULL_SHARE      # coarse to fine, not the full search
    best = int(close.argmax())                           # the unit's fine rotation nearest the placement
    deg = lambda t: math.degrees(math.acos(max(-1.0, min(1.0, (float(t) - 1) / 2))))
    assert best in set(int(j) for j in idx), (
        f"the fine rotation {deg(close[best]):.2f} deg from the placement is not scored; the nearest scored one is "
        f"{deg(close[torch.as_tensor(idx)].max()):.2f} deg away")


def test_near_rotations_without_a_group_is_unchanged():
    Rf = mf.rotation_grid(mf.rotations_for_step(10.0)).float()
    Rk = mf.rotation_grid(40).float()[:5]
    a = mf.near_rotations(Rk, Rf, 30.0)
    thr = 1.0 + 2.0 * math.cos(math.radians(30.0)) - 1e-6
    assert torch.equal(a, (torch.einsum("kij,nij->kn", Rk, Rf) >= thr).any(0))
    assert int(a.sum()) > 0 and not bool(mf.near_rotations(Rk[:0], Rf, 30.0).any())
