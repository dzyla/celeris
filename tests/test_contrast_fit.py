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


def test_map_only_start_searches_shifts_when_the_range_is_under_one_grid_step(monkeypatch):
    """The first search's shifts are a grid of res_start / 4 within the range (global_shift_a, or a tenth of the
    particle diameter). A range under one step - a 70 A particle at the 30 A start - was the single shift (0, 0): it is
    searched at its own length each way; every range of a step or more gives the grid it gave."""
    import pytest
    from celeris import abinitio as ab, jobs_refine3d as jr

    def old(r, res0):
        k = int(r // (res0 / 4))
        g1 = torch.arange(-k, k + 1, dtype=torch.float32) * (res0 / 4)
        sh = torch.stack(torch.meshgrid(g1, g1, indexing="xy"), -1).reshape(-1, 2)
        return sh[sh.norm(dim=1) <= r + 1e-3]
    for r, res0 in ((7.5, 30.0), (7.6, 30.0), (25.0, 30.0), (12.0, 8.3), (5.0, 20.0), (40.0, 25.0), (0.0, 30.0)):
        sh = jr.map_search_shifts(r, res0)
        assert torch.equal(sh, old(r, res0)), (r, res0)
        assert jr._map_shift_step(sh, res0) == res0 / 4
    sh = jr.map_search_shifts(7.0, 30.0)
    assert sorted(map(tuple, sh.tolist())) == [(-7.0, 0.0), (0.0, -7.0), (0.0, 0.0), (0.0, 7.0), (7.0, 0.0)]
    assert jr._map_shift_step(sh, 30.0) == 7.0
    # the search itself gets them: a particle of 70 A, no global_shift_a
    x, ctf_p, optics, A, v, _ = _simulate(n=40, signal=1.0, noise=0.7)
    clf = _Loaded(x, ctf_p, optics)
    clf.p.diameter_a = 70.0
    got = []

    class Seen(Exception):
        pass

    def spy(*a, shifts=None, **k):
        got.append(shifts)
        raise Seen
    monkeypatch.setattr(ab, "global_search", spy)
    with pytest.raises(Seen):
        jr._search_from_map(clf, torch.arange(40), torch.zeros(40, 2), v, B, 30.0, jobs.Refine3DSettings(sym="C1"),
                            log=lambda *a: None)
    assert len(got[0]) == 5 and abs(float(got[0].abs().max()) - 7.0) < 1e-5
