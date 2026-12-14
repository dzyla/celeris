# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoRefine3D warns when its reference map does not hold the user's point group (tomo_refine.group_fit /
group_warning): EMPIAR-13069's template EMD-8314 is in RELION's I4 setting and the panel stated I (= I2); the
refinement imposed I2 on it and reached 32 A with no agreement with the deposited map, without a word. The group is
never chosen for the user: the warning names none."""
import numpy as np
import torch

from celeris import tomo_refine as tf
from celeris.voltools import symmetrize_map


def _blobs(n=48, apix=8.0, k=2, seed=0):
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2
    v = np.zeros((n, n, n), np.float32)
    for _ in range(k):
        c = rng.uniform(-14, 14, 3)
        v += np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * 1.5 ** 2))   # (few blobs: 60 copies of many make a near-uniform shell)
    return torch.as_tensor(v)


def test_group_fit_tells_the_setting_apart():
    vI, _ = symmetrize_map(_blobs(), "I")
    assert tf.group_fit(vI, 8.0, "I") > 0.9
    assert tf.group_fit(vI, 8.0, "I1") < 0.5
    assert tf.group_fit(vI, 8.0, "C1") is None
    assert tf.group_warning(vI, 8.0, "I") == ""
    w = tf.group_warning(vI, 8.0, "I1")
    assert "does not hold I1" in w and "I = I2" in w, w
    v4, _ = symmetrize_map(_blobs(seed=1), "C4")
    assert tf.group_warning(v4, 8.0, "C4") == "" and "does not hold C6" in tf.group_warning(v4, 8.0, "C6")


def test_no_fit_on_a_map_without_variance_and_the_settings_named_right():
    """A centred one-voxel reference (unchanged by any rotation) read a fit of 0.00 - its density mask has no
    variance, so every correlation was 0 / 0 - and warned; no fit is measured then. The message also said I1 puts
    another axis on z, but I1 and I2 both have 2-folds on x, y and z (turned 90 deg about z from each other); I3 / I4
    put a 5-fold there."""
    from celeris.abinitio import symmetry_ops
    v = torch.zeros(32, 32, 32)
    v[16, 16, 16] = 1.0
    assert tf.group_fit(v, 8.0, "I") is None and tf.group_warning(v, 8.0, "I") == ""
    assert tf.group_fit(torch.ones(32, 32, 32), 8.0, "C4") is None
    z = torch.tensor([0.0, 0.0, 1.0])
    for g, order in (("I1", 2), ("I2", 2), ("I3", 5), ("I4", 5)):
        about_z = [R for R in symmetry_ops(g) if torch.allclose(R.float().cpu() @ z, z, atol=1e-5)]
        assert len(about_z) == order, (g, len(about_z))          # (the identity and the rotations about z)
    w = tf.group_warning(symmetrize_map(_blobs(), "I")[0], 8.0, "I3")
    assert "I1 and I2 have 2-folds on x, y and z" in w and "I3 and I4 put a 5-fold on z" in w, w
