# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The research switches of the speed studies: every malformed value is refused with a clear error when it is read, before any work."""
import math

import pytest

from celeris import abinitio as ab
from celeris import jobs


def test_climb_values():
    assert ab.parse_climb("") == ("", None)
    assert ab.parse_climb("  ") == ("", None)
    assert ab.parse_climb("grow:2") == ("grow", 2.0)
    assert ab.parse_climb("grow:1.6") == ("grow", 1.6)
    assert ab.parse_climb("full:2") == ("full", 2)
    assert ab.parse_climb("fsc") == ("fsc", None)
    for bad in ("full", "full:", "full:0", "full:-2", "full:1.5", "full:x", "fsc:garbage", "fsc:", "grow", "grow:",
                "grow:nan", "grow:inf", "grow:-1", "grow:0", "grow:x", "fast", "full2", ":2"):
        with pytest.raises(ValueError, match="CELERIS_CLIMB"):
            ab.parse_climb(bad)


def test_climb_band_follows_the_parsed_mode():
    b, box_a, res = 320, 398.0, 30.0
    base = ab.climb_band(None, b, box_a, res, mode="")
    assert math.isclose(base, 1.3 * box_a / res + 6)
    assert math.isclose(ab.climb_band(None, b, box_a, res, mode="grow:2"), 2 * box_a / res + 6)
    assert ab.climb_band(None, b, box_a, res, it=1, mode="full:2") == base
    assert ab.climb_band(None, b, box_a, res, it=2, mode="full:2") == b / 2 - 1
    with pytest.raises(ValueError):
        ab.climb_band(None, b, box_a, res, mode="grow:nan")


def test_climb_settle_values():
    assert jobs.parse_climb_settle("") is None
    assert jobs.parse_climb_settle("2") == 2
    for bad in ("0", "-2", "1.5", "x", "nan"):
        with pytest.raises(ValueError, match="CELERIS_CLIMB_SETTLE"):
            jobs.parse_climb_settle(bad)


def test_stepchain_values():
    assert ab.parse_stepchain("") == {}
    assert ab.parse_stepchain("div:3") == {"div": 3.0}
    assert ab.parse_stepchain("div:3, cross:1.0") == {"div": 3.0, "cross": 1.0}
    assert ab.parse_stepchain("edge:0.5") == {"edge": 0.5}
    for bad in ("div:0", "div:-3", "div:nan", "div:0.5", "div:1", "div", "div:", "cross", "cross:0", "cross:-1",
                "edge:inf", "speed:2", "div:3,", ",div:3", "div:3,,cross:1", "div:3,div:2", "cross:x"):
        with pytest.raises(ValueError, match="CELERIS_STEPCHAIN"):
            ab.parse_stepchain(bad)


def test_stepchain_opt_reads_a_checked_value():
    assert ab.stepchain_opt("div", 2.0, chain="div:3") == 3.0
    assert ab.stepchain_opt("cross", 0.0, chain="div:3") == 0.0
    with pytest.raises(ValueError):
        ab.stepchain_opt("div", 2.0, chain="div:0")
