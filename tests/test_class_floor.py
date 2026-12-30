# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The class floor of the classifications in particle counts (abinitio.class_floor), CPU, seconds.

A floor of 1 % of the particles (a class refilled at the start, "no state found" at the end) would delete a 0.8 %
second protein the global search sorts 80 / 80. The rule is in counts: a class needs abinitio.CLASS_MIN particles
(two half maps), and under 1 % that many consistently assigned ones; a populated class that is removed is said in
the job's warnings.

    CELERIS_DEVICE=cpu pytest -q tests/test_class_floor.py
"""
import numpy as np
import torch

from celeris import abinitio as ab
from celeris import class3d as c3
from celeris.jobs_hetero import retired_warnings


def test_a_consistent_minority_under_one_percent_is_kept():
    # 80 of 10,000 (0.8 %), every member assigned consistently: kept (the old floor, max(50, 1 %) = 100, retired it)
    assert ab.class_floor(80, 80, 10_000) is None
    # 4,999 of 500,000 with a consistent core: kept
    assert ab.class_floor(4999, 4000, 500_000) is None
    # the same class whose members are as likely elsewhere: merged, as before
    assert ab.class_floor(80, 30, 10_000) is not None
    # at or above 1 % a class needs only its two half maps
    assert ab.class_floor(150, 0, 10_000) is None
    # fewer than CLASS_MIN particles: no two half maps, whatever the share
    assert ab.class_floor(ab.CLASS_MIN - 1, ab.CLASS_MIN - 1, 1_000) is not None
    assert ab.class_floor(0, 0, 10_000) is not None


def test_class3d_end_report_follows_the_count_rule():
    """1,600 of 200,000 rows (0.8 %) held consistently is a state found; the same class of unconfident rows, and an
    empty class, are not."""
    R = 200_000
    z = np.zeros(R, np.int64)
    z[:1600] = 1
    post = np.zeros((R, 2), np.float32)
    post[np.arange(R), z] = 0.99
    post[np.arange(R), 1 - z] = 0.01
    cc = c3.class_cores(z, post, 2)
    assert cc[1] == 1600
    ended, warns = c3.classes_ended_empty([R - 1600, 1600], R, R, None, cores=cc)
    assert ended == [] and warns == []
    post[:1600] = 0.5                                   # the minority's rows as likely in the other class
    ended, warns = c3.classes_ended_empty([R - 1600, 1600], R, R, None, cores=c3.class_cores(z, post, 2))
    assert ended == [2] and "1,600 particles" in warns[0]
    ended, _ = c3.classes_ended_empty([R, 0], R, R, None)
    assert ended == [2]


def test_a_small_real_cluster_is_not_refilled():
    """A tight start cluster of 100 rows in 20,000 (0.5 %) keeps its rows: the share floor filled it to 200 from its
    neighbours, half of its start wrong. A cluster of two outliers is still filled (tests/test_class3d.py)."""
    g = torch.Generator().manual_seed(1)
    R, K = 20_000, 3
    Z = torch.randn((R, 3), generator=g)
    Z[:100] = Z[:100] * 0.1 + 10.0
    cen = torch.stack([Z[:100].mean(0), torch.tensor([-1.0, 0, 0]), torch.tensor([1.0, 0, 0])])
    lab = torch.cdist(Z, cen).argmin(1)
    assert int((lab == 0).sum()) == 100
    half = torch.randperm(R, generator=g) % 2
    new = c3.reseed_small(Z, lab, cen, half, log=lambda *a: None)
    assert torch.equal(new, lab)


def test_removed_populated_class_is_a_warning():
    w = retired_warnings([dict(cls=2, particles=80, iteration=1, why="x"), dict(cls=3, particles=0, iteration=2,
                                                                              why="y"),
                          dict(cls=2, particles=60, iteration=2, why="z")])
    assert len(w) == 1 and w[0].startswith("class 2 was removed after iteration 2 while it held 60 particles (z)")
    assert retired_warnings(None) == []
