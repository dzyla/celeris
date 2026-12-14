# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The panel's map-model FSC 0.5 reading (scripts/panel_run.sustained_crossing): one low-frequency shell under 0.5 is
not the resolution (EMPIAR-10444: a single 80 A shell at 0.42 read 83 A for maps whose curve stays at 0.6-0.9 to 8 A);
a curve that falls and stays reads where maputil.fsc_crossing reads it.

    pytest -q tests/test_panel_scorer.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import panel_run as pr  # noqa: E402

from celeris.maputil import fsc_crossing  # noqa: E402


def test_a_single_low_frequency_dip_is_passed_over():
    f = np.array([1.0, 1.0, 0.99, 0.9, 0.42, 0.89, 0.92, 0.86, 0.8, 0.7, 0.6, 0.45, 0.4, 0.3])
    assert fsc_crossing(f, 0.5) < 4                           # the first crossing: the dip
    k = pr.sustained_crossing(f, 0.5)
    assert 10 < k < 11                                        # between 0.6 and 0.45, interpolated
    assert abs(k - (10 + (0.6 - 0.5) / (0.6 - 0.45))) < 1e-9


def test_a_falling_curve_reads_as_before():
    f = np.array([1.0, 0.98, 0.95, 0.9, 0.8, 0.62, 0.48, 0.3, 0.2, 0.1])
    assert pr.sustained_crossing(f, 0.5) == fsc_crossing(f, 0.5)
    assert pr.sustained_crossing(np.array([1.0, 0.9, 0.8, 0.7]), 0.5) == 3.0      # never below: the last shell
    assert pr.sustained_crossing(np.array([1.0, 0.9, 0.8, np.nan, 0.2]), 0.5) == 2.0
    assert pr.sustained_crossing(np.array([1.0, 0.9, 0.4]), 0.5) == fsc_crossing(np.array([1.0, 0.9, 0.4]), 0.5)
