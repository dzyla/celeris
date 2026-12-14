# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D split_seed: a refinement from a map without poses draws its half sets with this seed (0: the fixed split)."""
import dataclasses

import numpy as np
import torch

from celeris import jobs, refinecore


def test_seeded_halves_balanced_and_repeatable():
    a = refinecore.seeded_halves(1001, 2)
    assert a.shape == (1001,) and set(np.unique(a)) == {0, 1}
    assert abs(int(a.sum()) - 500) <= 1
    assert np.array_equal(a, refinecore.seeded_halves(1001, 2))


def test_seed_one_is_the_default_split_and_seeds_differ():
    n = 5000
    default = (torch.randperm(n, generator=torch.Generator().manual_seed(1)) % 2).numpy()
    assert np.array_equal(refinecore.seeded_halves(n, 1), default)
    s2, s3 = refinecore.seeded_halves(n, 2), refinecore.seeded_halves(n, 3)
    for x, y in ((default, s2), (default, s3), (s2, s3)):
        agree = float((x == y).mean())
        assert 0.4 < agree < 0.6                      # unrelated splits: about half the particles change half


def test_setting_default_keeps_the_fixed_split():
    f = {x.name: x for x in dataclasses.fields(jobs.Refine3DSettings)}
    assert f["split_seed"].default == 0
    assert jobs.Refine3DSettings().split_seed == 0
