# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Global searches over one asymmetric unit (abinitio.asymmetric_unit): 1 / |G| of the grid, and every orientation
still has a grid point within about one step once the point group's operators are applied."""
import math

import torch

from celeris import abinitio as ab


def _grid(step):
    rot, tilt = ab.sphere_directions(step)
    R = int(round(360 / step))
    psi = torch.arange(R, dtype=torch.float32) * 360 / R
    Ad = ab.euler_to_matrix(rot, tilt, torch.zeros_like(rot))
    return (ab.rotz(psi)[:, None] @ Ad[None]).reshape(-1, 3, 3)


def _angle(A, B):
    tr = (A * B).sum((-1, -2))
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))


def test_asymmetric_unit_share_and_cover():
    step = 9.0
    full = _grid(step)
    gen = torch.Generator().manual_seed(3)
    q = torch.randn(300, 4, generator=gen)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    X = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    # the full grid's covering radius, for comparison
    d_full = _angle(X[:, None], full[None]).min(1).values
    for sym in ("C1", "C3", "D2", "C4", "T"):
        ops = ab.symmetry_ops(sym)
        au = ab.asymmetric_unit(full, ops, step / 4)
        share = len(au) / len(full)
        assert 0.97 < share * len(ops) <= (1.0 if sym == "C1" else 1.25), (sym, share * len(ops))
        # every random orientation: its nearest asymmetric-unit point over the group, as close as in the full grid
        orb = (au[None, :, None] @ ops[None, None]).reshape(1, -1, 3, 3)        # every point's symmetry mates
        d = _angle(X[:, None], orb).min(1).values
        assert float(d.max()) < float(d_full.max()) + 1.0, sym
        assert abs(float(d.median()) - float(d_full.median())) < 1.0, sym


def test_global_step_finer_with_symmetry():
    s1 = ab.global_step(4.0, 300.0)
    s4 = ab.global_step(4.0, 300.0, n_ops=4)
    assert math.isclose(s1 / s4, 4 ** (1 / 3), rel_tol=1e-3)
    assert ab.global_step(30.0, 150.0, n_ops=4) == ab.global_step(30.0, 150.0)      # resolution-limited: unchanged
