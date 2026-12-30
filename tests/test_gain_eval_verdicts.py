# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/gain_eval.py reads a gain MotionCtf did not apply as no gain (CPU, seconds): the part-2 verdicts' reference
arm and gain_on, for "unmatched" and for a defects-only name ("unmatched, defects + columns as is": the gain's defect
pixels replaced, its pixel correction not applied - preprocess.gain_unmatched).

    CELERIS_DEVICE=cpu pytest -q tests/test_gain_eval_verdicts.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import gain_eval  # noqa: E402

from celeris import preprocess as pp  # noqa: E402


def _case(orientation):
    def arm(res, band):
        return dict(refine3d=dict(resolution_a=res, mean_fsc_band=band))
    dep = arm(3.20, 0.80)
    if orientation is not None:
        dep["gain_orientation"] = orientation
    return dict(bands=[[8, 5]], arms_results={"deposited gain": dep, "no gain": arm(3.30, 0.78),
                                              "gain estimate": arm(3.21, 0.80)})


@pytest.mark.parametrize("orientation, reference", [
    ("as is", "deposited gain"), ("rotate 90, inverted", "deposited gain"), (None, "deposited gain"),
    (pp.GAIN_UNMATCHED, "no gain"), (pp.GAIN_DEFECTS_ONLY + " as is", "no gain"),
    (pp.GAIN_DEFECTS_ONLY + " + columns + rows flip y", "no gain")])
def test_a_gain_motionctf_did_not_apply_is_not_the_reference(orientation, reference):
    v = gain_eval.verdicts(_case(orientation))
    assert v["reference"] == reference, v
    assert v["r0"] == (3.20 if reference == "deposited gain" else 3.30)


@pytest.mark.parametrize("name, used", [("as is", True), (pp.GAIN_UNMATCHED, False),
                                        (pp.GAIN_DEFECTS_ONLY + " + columns as is", False)])
def test_gain_on_reads_a_defects_only_gain_as_none(monkeypatch, name, used):
    """gain_on returns the gain only when MotionCtf's rule applies its correction; the name is returned either way."""
    shape = (64, 80)
    g = np.ones(shape, np.float32) if used else (None if name == pp.GAIN_UNMATCHED else np.ones(shape, np.float32))
    monkeypatch.setattr(pp, "read_gain", lambda path: np.ones(shape, np.float32))
    monkeypatch.setattr(pp, "orient_gain", lambda gain, fr, log=None, return_name=False, **k: (g, name))
    got, nm = gain_eval.gain_on("gain.mrc", np.zeros((2, *shape), np.uint8), "cpu")
    assert nm == name and (got is not None) == used


def test_the_half_map_band_starts_at_the_reference_arms_resolution():
    """Without a model band the primary band is bench2's half-map band, which must start at the reference arm's r0
    (reference_arm, the rule bench2 and verdicts share): a band measured from the deposited arm's resolution while a
    defects-only deposited gain makes no gain the reference is refused, the reference's own band is read."""
    assert gain_eval.reference_arm({"deposited gain": "as is", "no gain": None}) == "deposited gain"
    assert gain_eval.reference_arm({"deposited gain": pp.GAIN_DEFECTS_ONLY + " as is", "no gain": None}) == "no gain"
    assert gain_eval.reference_arm({"no gain": None, "gain estimate": None}) == "no gain"
    r = _case(pp.GAIN_DEFECTS_ONLY + " as is")
    r["band_a"] = [3.20, 4.0]
    with pytest.raises(ValueError, match="another arm"):
        gain_eval.verdicts(r)
    r["band_a"] = [3.30, 4.125]
    v = gain_eval.verdicts(r)
    assert v["reference"] == "no gain" and v["primary"] == "mean_fsc_band"
