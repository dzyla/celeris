# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The session's tilt axis (tomo_align.axis_consensus) over series whose fitted axes straddle 0 / 360 deg or
+-180 deg: a plain median of 0.3 / 0.4 / 359.6 / 359.7 deg was 180 - the opposite orientation - and every series was
aligned again from it. CPU, < 1 s.

    pytest -q tests/test_axis_consensus_wrap.py
"""
import pytest

from celeris import tomo_align as ta


def _per(psis, nominal):
    return [dict(name=f"s{k}", psi=p, psi_nominal=nominal) for k, p in enumerate(psis)]


@pytest.mark.parametrize("psis,nominal,centre", [
    ([0.3, 0.4, 359.6, 359.7, 0.2, 359.8], 2.0, 0.0),          # about 0 / 360 (before: 180, all six redone)
    ([179.6, 179.8, -179.7, -179.9, 179.7, -179.8], 180.0, 180.0),   # about +-180 (before: ~0)
    ([85.0, 85.1, 85.2, 85.0, 85.1, 85.2], 84.4, 85.1),         # the ordinary case: unchanged
])
def test_axis_consensus_on_the_circle(psis, nominal, centre):
    c, redo = ta.axis_consensus(_per(psis, nominal))
    assert abs((c - centre + 180.0) % 360.0 - 180.0) < 0.06, c
    assert redo == {}


def test_outlier_across_the_wrap_is_measured_on_the_circle():
    c, redo = ta.axis_consensus(_per([359.8, 359.9, 0.1, 0.05, 359.9, 0.1, 5.0], 2.0))
    assert set(redo) == {"s6"} and "from the others" in redo["s6"]
