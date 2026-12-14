# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The sign of a start map against the particles (jobs.fit_sign_warning on the poses route and InitialModel,
jobs._search_from_map's negated-map search on the map-only route): images with the protein dark against a white map
are reported; white images are not. CPU, ~1 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_contrast_fit.py
"""
import torch

from celeris import jobs
from test_noise_start import B, QUIET, _Loaded, _simulate


def test_fit_sign_at_the_poses():
    x, ctf_p, optics, A, v, _ = _simulate(n=300, signal=1.0, noise=1.0)
    n = len(x)
    idx, t = torch.arange(n), torch.zeros(n, 2)
    assert jobs.fit_sign_warning(_Loaded(x, ctf_p, optics), idx, A, t, v, B, 10.0, **QUIET) is None
    w = jobs.fit_sign_warning(_Loaded(-x, ctf_p, optics), idx, A, t, v, B, 10.0, **QUIET)
    assert w is not None and "sign reversed" in w


def test_map_only_start_compares_the_negated_map():
    x, ctf_p, optics, A, v, _ = _simulate(n=240, signal=1.0, noise=0.7)
    n = len(x)
    s = jobs.Refine3DSettings(sym="C1", global_shift_a=3.0)
    for sign, expect in ((1, False), (-1, True)):
        clf = _Loaded(sign * x, ctf_p, optics)
        jobs._search_from_map(clf, torch.arange(n), torch.zeros(n, 2), v, B, 20.0, s, log=lambda *a: None)
        rec = jobs._search_from_map.last_sign
        assert rec is not None and rec["reversed"] is expect, (sign, rec)
