# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tomo_pick.rebin keeps the tomogram's coordinate convention (voxel n // 2 at 0 Å, Tomogram.to_angstrom) for every
axis length: a blob at a known position is found there after binning, also for odd sizes (an odd axis must not move
everything by half an input voxel) and for a mixed odd / even box, binning down and up."""
import numpy as np
import pytest
import torch

from celeris import tomo_pick as tp


def _blob(shape, apix, at):
    """Gaussian blob at `at` (x, y, z) Å in the convention of Tomogram.to_angstrom."""
    g = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in shape), indexing="ij")
    zyx = [(g[i] - shape[i] // 2) * apix for i in range(3)]
    r2 = (zyx[2] - at[0]) ** 2 + (zyx[1] - at[1]) ** 2 + (zyx[0] - at[2]) ** 2
    return np.exp(-r2 / (2 * (3 * apix) ** 2)).astype(np.float32)


@pytest.mark.parametrize("shape,to", [((64, 64, 64), 10.0), ((65, 65, 65), 10.0), ((63, 66, 65), 10.0),
                                      ((33, 31, 35), 2.5)])
def test_rebin_keeps_positions(shape, to):
    apix, at = 5.0, (15.0, -10.0, 5.0)
    T = tp.Tomogram(torch.as_tensor(_blob(shape, apix, at)), (apix,) * 3, 0.0)
    R = tp.rebin(T, to)
    d = np.clip(R.data.numpy(), 0, None)
    g = np.meshgrid(*(np.arange(n) for n in d.shape), indexing="ij")
    cen = np.array([(d * gi).sum() / d.sum() for gi in g])
    X = R.to_angstrom(cen[None])[0]
    assert np.abs(X - np.array(at)).max() < 0.05 * apix, (shape, d.shape, X)
