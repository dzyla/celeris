# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression tests of the review of measured claims: scripts behind numbers in the guides and the wiki that no longer
ran, each with the smallest input that showed it. CPU, seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_review_claims.py
"""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "..", "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_preferred_orientation_eval_prints_an_arm_without_a_cfar():
    """The directional FSC gives no cFAR when the FSC of most cones is too noisy (status "not measured": the thinned
    and POCS arms of the box-64 sets). The script rounded it and stopped with a TypeError at the RebalanceViews arm, so
    the arms after it - the ones the guide's table quotes - were never printed."""
    ev = _script("preferred_orientation_eval")
    assert ev.cfar_number({"cfar": None, "status": "not measured"}) is None
    assert ev.cfar_number({}) is None and ev.cfar_number(None) is None
    assert ev.cfar_number({"cfar": 0.58849}) == 0.588
    assert json.loads(ev.jdump(dict(halves_cfar=ev.cfar_number({"cfar": None})))) == {"halves_cfar": None}


def test_voltage_factors_are_the_ones_the_text_quotes():
    """preprocess.exposure_voltage_factor's docstring and the notes quote the critical-exposure factor at 200, 120 and
    100 kV; the last read 0.497 where the function gives 0.4984."""
    from celeris import preprocess as pp
    got = {kv: round(pp.exposure_voltage_factor(kv), 3) for kv in (300, 200, 120, 100)}
    assert got == {300: 1.0, 200: 0.802, 120: 0.571, 100: 0.498}
    doc = pp.exposure_voltage_factor.__doc__
    for kv, v in got.items():
        if kv != 300:
            assert f"{v:.3f} at {kv}" in doc, (kv, v)
