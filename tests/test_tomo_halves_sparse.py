# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Gold-standard halves of tomography picks without their own (template / blob / star picks without rlnRandomSubset:
tomo_pick.fill_halves, TomoExtract's fallback tomo_extract._subsets) on series with few picks. The split is per series
by the plane through the median x; the middle pick of an odd count went to half 2 every time, so one pick per series
gave an empty half 1. CPU, < 1 s.

    pytest -q tests/test_tomo_halves_sparse.py
"""
import numpy as np

from celeris import tomo_extract as te, tomo_pick as tp


def _series(name, n, seed):
    X = np.random.default_rng(seed).uniform(-2000, 2000, (n, 3))
    return tp.picks_table(name, X, np.ones(n))


def _halves(fn, n_per, n_series=200):
    h = np.concatenate([np.asarray(fn(_series(f"TS_{i:03d}", n_per, i))) for i in range(n_series)])
    return int((h == 1).sum()), int((h == 2).sum())


def test_one_pick_per_series_fills_both_halves():
    for fn in (lambda c: tp.fill_halves(c)["subset"], te._subsets):
        a, b = _halves(fn, 1)
        assert a + b == 200 and min(a, b) >= 70, (a, b)      # before: 0 / 200


def test_three_picks_per_series_are_balanced_and_spatial():
    a, b = _halves(lambda c: tp.fill_halves(c)["subset"], 3)
    assert abs(a - b) <= 40, (a, b)                           # before: 200 / 400
    for i in range(20):
        c = _series(f"S{i}", 3, 100 + i)
        h = tp.fill_halves(c)["subset"]
        o = np.argsort(c["x_a"])
        assert h[o[0]] == 1 and h[o[-1]] == 2                 # the two ends never share a half


def test_even_counts_keep_the_median_plane_split():
    for i in range(20):
        c = _series(f"E{i}", 2 * (i + 1), 300 + i)
        x = c["x_a"]
        old = np.where(x < np.median(x), 1, 2)
        assert (tp.fill_halves(c)["subset"] == old).all()
        assert (te._subsets(c) == old).all()


def test_given_halves_and_candidates_not_kept():
    c = _series("K", 9, 7)
    c["subset"][:] = 0
    c["keep"][:] = False
    c["keep"][:5] = True
    h = tp.fill_halves(c)["subset"]
    assert set(np.unique(h)) <= {1, 2}
    k = np.flatnonzero(c["keep"])
    assert abs(int((h[k] == 1).sum()) - int((h[k] == 2).sum())) == 1
    c["subset"][:] = 2
    assert (tp.fill_halves(c)["subset"] == 2).all()           # the picks' own halves are never changed
