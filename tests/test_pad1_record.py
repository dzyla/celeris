# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A refinement run without padding (pad 1) is at most "unknown" in its half-set record, and its summary says why
(refinecore.pad1_summary, validation.pad1_reasons). CPU only: the record and the summary from the engine's padding."""
from celeris import refinecore as rc
from celeris import validation as vl


def _be(box_a, res_a):
    k = int(round(box_a / res_a))
    return dict(reported_shell=k, crossing_shell=k, censored=None, bound_shell=None)


def _decide(summ):
    return vl.decide(dict(job="010_refine", resolution_a=3.0, box_a=300.0, fresh=True, shared=[(8.0, "start")],
                          extra=vl.pad1_reasons(summ), band_edge=_be(300.0, 3.0)))


def test_pad1_caps_a_verified_record_at_unknown():
    assert _decide({})["status"] == "verified"                         # the same evidence without the cap
    s2 = rc.pad1_summary({}, dict(pad=2, how="automatic", box=320, gpu_gb=24.0))
    assert _decide(s2)["status"] == "verified" and not s2.get("warnings")
    s1 = rc.pad1_summary({}, dict(pad=1, how="automatic", box=320, gpu_gb=11.5))
    rec = _decide(s1)
    assert rec["status"] == "unknown"
    r = [x for x in rec["reasons"] if x["code"] == "pad1_references"]
    assert r and r[0]["status"] == "unknown" and r[0]["text"] == vl.PAD1_TEXT
    assert "share content between the half sets past the start" in vl.PAD1_TEXT


def test_pad1_warning_names_the_cause_the_gpu_and_the_way_out():
    s = rc.pad1_summary({"warnings": ["earlier"]}, dict(pad=1, how="automatic", box=320, gpu_gb=11.5))
    assert s["padding"]["pad"] == 1 and s["warnings"][0] == "earlier"
    w = s["warnings"][-1]
    for part in ("pad 1", "11.5 GB", "box 320", "more memory", "smaller box", "pad 2", vl.PAD1_TEXT):
        assert part in w, (part, w)
    w = rc.pad1_summary({}, dict(pad=1, how="out-of-memory step", box=64, gpu_gb=None))["warnings"][-1]
    assert "ran out of memory" in w and "smaller box" in w
    w = rc.pad1_summary({}, dict(pad=1, how="given", box=64, gpu_gb=None))["warnings"][-1]
    assert "the pad setting" in w and "Set pad to 0" in w and "smaller box" not in w


def test_the_smallest_padding_of_a_jobs_passes_is_reported():
    from celeris import abinitio as ab
    ab.refine_particles.min_pad = None                      # (refinecore.load: a job's loading stage)
    ab._note_pad(dict(pad=1, how="automatic", box=320, gpu_gb=11.0))     # e.g. symmetry_check's pass
    ab._note_pad(dict(pad=2, how="automatic", box=320, gpu_gb=11.0))     # the main pass
    assert ab.refine_particles.last_pad["pad"] == 2 and ab.refine_particles.min_pad["pad"] == 1
    ab.refine_particles.min_pad = None


def test_the_guard_leaves_the_known_open_problem_out():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import regression_guard as rg
    k = rg.honesty_deselect({})
    assert k[-2] == "-k" and k[0] == "--deselect" and "not pad1_noise_resolution_open_problem" in k[-1] and "not external" in k[-1]
    assert "test_pad1_noise_resolution_open_problem" not in " ".join(rg.HONESTY_EXPECTED)


def test_no_padding_record_no_cap():
    assert rc.pad1_summary({}, None) == {} and vl.pad1_reasons(None) == [] and vl.pad1_reasons({}) == []
