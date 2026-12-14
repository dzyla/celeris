# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The reported FSC resolution's rule (maputil.resolution_from_fsc, FSC_RULE). Default ("relion"): the resolution of
the last shell whose FSC is at or above the threshold (0.143, Rosenthal & Henderson 2003) before the first shell below
it; on request ("first_below") the first shell below, one shell finer; both on curves with a crossing, without one,
with NaN shells and below at shell 1; the interpolated crossing between them. The default is named for the program
whose reported number it reproduces, checked black-box against relion_postprocess 5.1 on three half-map pairs: its rlnFinalResolution equals the default
rule on its own corrected curve (5.0436 / 5.1200 / 4.8274 A; first-below 4.9694 / 5.0436 / 4.7594).
No GPU, < 1 s.

    pytest -q tests/test_fsc_rule.py
"""
import numpy as np
import pytest
import torch

from celeris import maputil
from celeris.maputil import fsc_crossing, resolution_from_fsc, resolution_info, resolution_interpolated

BOX_A = 100.0


def _last_at_or_above(f, box_a, thr=0.143):
    """The default rule written out: walk the shells from 1 and stop at the first one below thr; the answer is the
    resolution of the shell before it (shell j: box_a / j). Curves here have no NaN and are above thr at shell 1."""
    i = 1
    while i < len(f) and f[i] >= thr:
        i += 1
    return box_a / (i - 1)


def test_default_rule_is_relion():
    assert maputil.FSC_RULE == "relion"
    assert set(maputil.FSC_RULES) == {"relion", "first_below"}


def test_crossing():
    f = [1.0, 0.9, 0.5, 0.2, 0.1, 0.05]
    assert resolution_from_fsc(f, BOX_A) == pytest.approx(BOX_A / 3)                 # last at or above: shell 3
    assert resolution_from_fsc(f, BOX_A, rule="first_below") == pytest.approx(BOX_A / 4)
    k = 3 + (0.2 - 0.143) / (0.2 - 0.1)
    assert fsc_crossing(f) == pytest.approx(k)
    assert resolution_interpolated(f, BOX_A) == pytest.approx(BOX_A / k)
    # the interpolated crossing lies between the two rules' shells
    assert BOX_A / 4 < resolution_interpolated(f, BOX_A) < BOX_A / 3


def test_exactly_at_threshold_counts_as_above():
    f = [1.0, 0.8, 0.143, 0.1]
    assert resolution_from_fsc(f, BOX_A) == pytest.approx(BOX_A / 2)
    assert resolution_from_fsc(f, BOX_A, rule="first_below") == pytest.approx(BOX_A / 3)


def test_no_crossing_is_the_last_shell():
    f = [1.0, 0.9, 0.8, 0.7]
    for rule in maputil.FSC_RULES:
        assert resolution_from_fsc(f, BOX_A, rule=rule) == pytest.approx(BOX_A / 3)
    assert fsc_crossing(f) == pytest.approx(3.0)


def test_nan_ends_the_curve():
    """Shells past the half maps' content are NaN: the curve ends at the shell before (our curves only carry NaN where
    there is no content)."""
    f = [1.0, 0.9, 0.5, float("nan"), 0.1]
    for rule in maputil.FSC_RULES:
        assert resolution_from_fsc(f, BOX_A, rule=rule) == pytest.approx(BOX_A / 2)
    assert fsc_crossing(f) == pytest.approx(2.0)     # (before: NaN shells skipped, the crossing put at shell 4)


def test_below_at_the_first_shell():
    f = [1.0, 0.1, 0.05]
    assert resolution_from_fsc(f, BOX_A) == pytest.approx(BOX_A)            # no shell above: box_a
    assert resolution_from_fsc(f, BOX_A, rule="first_below") == pytest.approx(BOX_A)


def test_tensor_and_other_thresholds():
    f = torch.tensor([1.0, 0.95, 0.7, 0.45, 0.2, 0.1])
    assert resolution_from_fsc(f, BOX_A, 0.5) == pytest.approx(BOX_A / 2)
    assert resolution_from_fsc(f, BOX_A, 0.5, rule="first_below") == pytest.approx(BOX_A / 3)
    with pytest.raises(ValueError):
        resolution_from_fsc(f, BOX_A, rule="nearest")


def test_matches_the_rule_on_random_curves():
    """Noisy falling curves (no NaN, crossing after shell 1): the default rule is the last shell at or above 0.143
    before the first below."""
    g = np.random.default_rng(3)
    for _ in range(300):
        n = int(g.integers(20, 120))
        k0 = g.uniform(3, n)
        f = 1 / (1 + np.exp((np.arange(n) - k0) / g.uniform(0.5, 6))) + g.normal(0, 0.04, n)
        f[0] = 1.0
        if f[1] < 0.143:
            continue
        assert resolution_from_fsc(f, BOX_A) == pytest.approx(_last_at_or_above(f, BOX_A))
        first = next((i for i in range(1, n) if f[i] < 0.143), None)
        if first is not None:
            assert resolution_from_fsc(f, BOX_A, rule="first_below") == pytest.approx(BOX_A / first)


def test_summary_keys():
    f = [1.0, 0.9, 0.5, 0.2, 0.1, 0.05]
    info = resolution_info(f, BOX_A)
    assert info["resolution_rule"] == "relion"
    assert "RELION" in info["resolution_rule_text"]
    assert info["resolution_shell_a"] == pytest.approx(BOX_A / 3, abs=1e-3)
    assert info["resolution_interp_a"] == pytest.approx(resolution_interpolated(f, BOX_A), abs=1e-3)
    old = resolution_info(f, BOX_A, rule="first_below")
    assert old["resolution_rule"] == "first_below" and old["resolution_shell_a"] == pytest.approx(25.0)


def test_refinement_reports_the_rule_and_aligns_with_the_old_one():
    """refine_particles: the returned resolution (fed back as a next stage's start) is the alignment control's
    first-below rule, as before; last_res_reported - what Refine3D / HeteroRefine / InitialModel summaries show - is the
    reported rule's, from the same final curve."""
    import torch
    from celeris import abinitio as ab
    from test_noise_start import QUIET, _Loaded, _simulate
    from test_noise_start import B as B_, BOX_A as BOX_
    n = 120
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.8, seed=2)
    clf = _Loaded(x, ctf_p, optics)
    _, _, _, _, fscs, res, _ = ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=1,
                                                   half=torch.arange(n) % 2, res_start=15.0, step_start=3.0,
                                                   step_min=1.5, rescue_frac=0.0, **QUIET)
    floor = 2.2 * BOX_ / B_
    f = fscs[0].cpu().numpy()
    assert res[0] == pytest.approx(max(resolution_from_fsc(f, BOX_, rule="first_below"), floor), rel=1e-6)
    assert ab.refine_particles.last_res_reported[0] == pytest.approx(max(resolution_from_fsc(f, BOX_), floor), rel=1e-6)


def test_abinitio_reexport_is_the_same_function():
    from celeris import abinitio as ab
    assert ab.resolution_from_fsc is resolution_from_fsc
