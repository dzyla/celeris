# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPick filament_net (tomo_filnet.py): the held-out threshold ignores held-back filaments no trace covers, and
the PU class prior has its floor PRIOR_MIN. CPU only, no tomograms."""
import types

import numpy as np
import pytest

from celeris import tomo_filnet as tfn


def test_heldout_threshold_ignores_lines_no_trace_covers():
    """A quarter of the held-back filaments covered by no trace (score 0) do not put the threshold at LOW_P; it
    keeps RECALL of the covered ones."""
    s = np.r_[np.zeros(5), np.linspace(0.6, 0.9, 15), [np.nan]]
    th = tfn.heldout_threshold(s)
    assert th == pytest.approx(np.quantile(np.linspace(0.6, 0.9, 15), 1 - tfn.RECALL))
    assert th > tfn.LOW_P
    assert tfn.heldout_threshold(np.zeros(4)) is None
    assert tfn.heldout_threshold(np.array([np.nan, 0.0])) is None
    assert tfn.heldout_threshold(np.array([0.1, 0.12, 0.13])) == tfn.LOW_P
    # fewer than MIN_COVERED covered lines: no quantile of one or two filaments' scores
    assert tfn.heldout_threshold(np.r_[np.zeros(6), 0.8]) is None
    assert tfn.heldout_threshold(np.r_[np.zeros(6), 0.8, 0.7, 0.9]) is not None


def test_threshold_fallback_says_why():
    """Filaments held back but none covered by a clean trace: the default threshold, and a warning naming that, not
    "no trusted filaments were held back"."""
    hc = np.r_[np.zeros(5), [np.nan, np.nan]]
    why = tfn.heldout_missing(7, hc)
    assert "0 of the 7 held-back filaments" in why and "fewer than 5" not in why
    th_held = tfn.heldout_threshold(hc)
    assert th_held is None
    th, warn = tfn.choose_threshold(None, "heldout", None, th_held, why)
    assert th == tfn.DEFAULT_THRESHOLD and "0 of the 7 held-back" in warn and "default 0.5" in warn
    # under fdr with no FDR value either: both reasons, the default
    th, warn = tfn.choose_threshold(None, "fdr", None, None, why)
    assert th == tfn.DEFAULT_THRESHOLD and "false discovery rate" in warn and "0 of the 7" in warn
    # under fdr with a held-out value: that value, said so
    th, warn = tfn.choose_threshold(None, "fdr", None, 0.6, why)
    assert th == 0.6 and "held-out one" in warn
    # nothing held back: the old reason; a rule value or a given threshold: no warning
    assert "fewer than 5" in tfn.heldout_missing(0, np.zeros(0))
    assert "network's own held-out threshold" in tfn.heldout_missing(0, np.zeros(0), reused=True)
    assert tfn.choose_threshold(None, "heldout", None, 0.55, why) == (0.55, None)
    assert tfn.choose_threshold(0.4, "fdr", None, None, why) == (0.4, None)


def test_class_prior_floor():
    lab = np.zeros((10, 50, 50), np.uint8)
    lab[5, 25, 25] = tfn.POS                         # trusted share 4e-5, x 0.15: under the floor
    assert tfn.class_prior([types.SimpleNamespace(lab=lab)], 0.15) == tfn.PRIOR_MIN
    lab[:, :10] = tfn.POS                            # share 0.2, x 0.15 = 0.03
    assert tfn.class_prior([types.SimpleNamespace(lab=lab)], 0.15) == pytest.approx(0.15 * lab.astype(bool).mean(),
                                                                                     rel=1e-3)
