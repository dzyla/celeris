# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A refinement's headline resolution is the measured corrected crossing, flagged (not held) within 1.1 x Nyquist."""
from celeris import abinitio as ab


def test_nyquist_note():
    assert ab.nyquist_note(2.71, 1.315) is not None          # T20S: 2.71 A at 1.315 A/px (Nyquist 2.63 A)
    assert "bound" in ab.nyquist_note(2.89, 1.315)
    assert ab.nyquist_note(3.2, 1.315) is None
    assert ab.nyquist_note(None, 1.0) is None and ab.nyquist_note(float("nan"), 1.0) is None
