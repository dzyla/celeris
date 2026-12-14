# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Filament defaults found on MAVS (EMPIAR-10031): Class2D's mask on segments, FilamentNet's thresholds on weak maps, a
job without particles says so. Quick, no GPU needed.

    CELERIS_DEVICE=cpu pytest -q tests/test_helical_defaults.py
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from celeris import filamentnet as fn
from celeris.jobs import class2d_diameter


def _src(cols):
    return SimpleNamespace(parts=pd.DataFrame({c: [0.0] for c in cols}), box=160, apix=1.89)


def test_class2d_mask_on_filaments():
    """A filament crosses the box: the width-based mask (146 A of 302 A on MAVS) leaves a disc with no lattice."""
    assert class2d_diameter(_src(["rlnHelicalTubeID"])) == pytest.approx(0.86 * 160 * 1.89, abs=0.1)
    assert class2d_diameter(_src(["rlnAnglePsiPrior"])) == pytest.approx(0.86 * 160 * 1.89, abs=0.1)
    assert class2d_diameter(_src(["rlnHelicalTubeID"]), 200.0) == 200.0     # asked for: kept
    assert class2d_diameter(_src(["rlnCoordinateX"])) == 0.0                # single particles: the default


class _Net(torch.nn.Module):
    """Probability logit of a fixed map."""

    def __init__(self, P):
        super().__init__()
        self.P = P

    def forward(self, x):
        return torch.logit(self.P.clamp(1e-6, 1 - 1e-6))[None, None]


def _line_map(level=0.2, n=256):
    P = torch.zeros(n, n)
    P[n // 2 - 1: n // 2 + 2, 20:n - 20] = level
    return P


def test_threshold_below_the_tracer_levels():
    """MAVS: the network peaks near 0.2; the tracer seeded at min(0.5, threshold) but followed only >= 0.15, so a low
    threshold gave 0 candidates. Now a threshold under the following level is followed at that threshold."""
    P = _line_map(0.1)
    net = _Net(P)
    img = torch.randn(256, 256) * 0.01
    cand = fn.candidates(net, img, 1.0, 16.0, 8.0, threshold=0.04, P=P[None])
    assert len(np.unique(cand.filament_id)) == 1


def test_sharpen_uses_a_helical_refinements_mask():
    from celeris.sharpen import resolved_mask
    hel, spa = SimpleNamespace(params=dict(helical_rise_a=5.06)), SimpleNamespace(params={})
    assert resolved_mask(hel, "auto", "mask.mrc") == "refine"
    assert resolved_mask(hel, "auto", None) == "halves"       # ("auto" = the job's own mask, else the halves')
    assert resolved_mask(hel, "x.mrc", "mask.mrc") == "x.mrc"
    assert resolved_mask(spa, "auto", "mask.mrc") == "refine"  # any job type's own mask, not only a helical one's
