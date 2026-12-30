# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression test : confidence z_best is the best grid score of the best
placement against the grid's spread.

Several search peaks refine into the true placement and end within 1e-4 of one another; the placement stood for
whichever refined best and z_best was read from that peak's own grid score, which can be half of the best (the
`placed` case of tests/test_modelfit.py: 0.593 reported as z 3.99 when the best peak at the placement scores 0.808,
z 8.56).

    CELERIS_DEVICE=cpu pytest -q test_zbest_is_the_best_grid_score.py     (PYTHONPATH with the repo's tests/)
"""
import numpy as np
import pytest

from celeris import modelfit as mf
from celeris import modelval as mv

from test_modelfit import APIX, N, _map, _rot, globule


@pytest.mark.parametrize("seed", [0, 2])
def test_z_best_is_the_best_grid_score_at_the_placement(seed):
    m = globule(seed=seed)
    Rt = _rot(3 + seed)
    truth = mv.moved(m, Rt, (N // 2) * APIX + np.array([4.1, -3.3, 2.7]) - Rt @ m.xyz.mean(0))
    start = mv.moved(m, _rot(7), [100.0, -50.0, 20.0])
    r = mf.fit_model(start, _map(truth, N, APIX), APIX, resolution_a=4.0, check_hand=False, log=lambda *a: None)
    g = r["search"]
    med, sig = mf._sigma(g["score"])
    score, _R, T = mf.peaks(g, 1)[0]
    # the search's best peak is the fitted placement's (its centroid within the search's pixel of the fit's)
    assert np.linalg.norm(T - np.asarray(r["solutions"][0]["T"])) < g["pixel_a"]
    assert r["confidence"]["z_best"] == pytest.approx((score - med) / sig, abs=0.02)
