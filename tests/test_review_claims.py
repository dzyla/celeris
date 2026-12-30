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


def _read(*parts):
    with open(os.path.join(HERE, "..", *parts), encoding="utf-8") as f:
        return f.read()


def test_localreg_docstring_quotes_numbers_of_its_record():
    """localreg.py's module text quoted map-model numbers against the removed fold filter (0.545 -> 0.561, 0.654 ->
    0.670) that docs/local-regularisation.md no longer gives; every number it quotes must be in that record's table."""
    import re
    from celeris import localreg
    doc = localreg.__doc__
    para = doc[doc.index("Measured ("):]
    nums = re.findall(r"\b0\.\d{3}\b", para)
    assert len(nums) >= 6, nums
    record = _read("docs", "local-regularisation.md")
    assert [n for n in nums if n not in record] == []
    assert "(nu)" not in doc and "time of nu" not in doc


def test_shift_range_text_claims_only_what_its_record_measured():
    """The wiki and the guide said a quarter of the mask as InitialModel's shift range made the streptavidin maps right
    (EMPIAR-10335); the record they cite measured the defaults (C1 route, high band and the shift range together)
    against the direct route in the standard band, on EMPIAR-10335 and EMPIAR-10641."""
    record = _read("records", "benchmarks", "initialmodel-runs.md")
    assert "EMPIAR-10335 and EMPIAR-10641" in record
    for text in (_read("docs", "wiki", "initialmodel.md"), _read("docs", "guide-spa.md")):
        assert "with a quarter it was right" not in text and "with a quarter the map was right" not in text
        i = text.index("the shift range's own share was not measured separately")
        said = text[i - 500:i]
        assert "EMPIAR-10335 and EMPIAR-10641" in said and "high band" in said
