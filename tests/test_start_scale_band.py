# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The scale of a start map without poses (jobs_report.search_scale): Refine3D's start (k_lo 2) is fitted on
_scale_to_data's own band from shell 2 and again from shell 1 only when that band holds no frequency; HeteroRefine's
(k_lo 1) from shell 1. Fitting every Refine3D start from shell 1 moved runs whose band was never empty (a held-out
refinement took another path from its first iteration and ended with a lower map-model FSC)."""
from celeris import jobs_report


def _fake(values):
    calls = []

    def fit(clf, idx, A, t, vol, b, res_a, n=None, k_lo=2.0):
        calls.append(k_lo)
        return values[k_lo]
    return fit, calls


def test_refine3d_start_fits_from_shell_2_when_it_has_frequencies(monkeypatch):
    fit, calls = _fake({2.0: 0.8, 1.0: 0.5})
    monkeypatch.setattr(jobs_report, "_scale_to_data", fit)
    failed = []
    assert jobs_report.search_scale(None, None, None, None, None, 64, 30.0, 1.0, failed, k_lo=2.0) == 0.8
    assert calls == [2.0] and failed == []


def test_refine3d_start_falls_back_to_shell_1_when_shell_2_is_empty(monkeypatch):
    fit, calls = _fake({2.0: 0.0, 1.0: 0.5})        # a search at half the box or coarser: no frequency from shell 2
    monkeypatch.setattr(jobs_report, "_scale_to_data", fit)
    failed = []
    assert jobs_report.search_scale(None, None, None, None, None, 64, 100.0, 1.0, failed, k_lo=2.0) == 0.5
    assert calls == [2.0, 1.0] and failed == []


def test_no_positive_fit_keeps_the_last_scale(monkeypatch):
    fit, calls = _fake({2.0: 0.0, 1.0: float("nan")})
    monkeypatch.setattr(jobs_report, "_scale_to_data", fit)
    failed = []
    assert jobs_report.search_scale(None, None, None, None, None, 64, 100.0, 0.7, failed, k_lo=2.0) == 0.7
    assert len(failed) == 1


def test_hetero_start_fits_from_shell_1(monkeypatch):
    fit, calls = _fake({2.0: 0.8, 1.0: 0.5})
    monkeypatch.setattr(jobs_report, "_scale_to_data", fit)
    assert jobs_report.search_scale(None, None, None, None, None, 64, 30.0, 1.0, []) == 0.5
    assert calls == [1.0]
