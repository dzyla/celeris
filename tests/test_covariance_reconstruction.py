# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

import numpy as np
import pytest
import torch

from celeris import covariance_reconstruction as cr


def test_rank_choice_compares_paired_rows_and_allows_static():
    x = np.tile([0., 1., 2.], (10, 1))
    y = np.column_stack((x, x[:, 2] + np.array([-1., 1.2]*5)))
    info = cr.choose_rank({2: x, 3: y})
    assert (info["cap"], info["rank"]) == (2, 2)
    y[:, 3] = 3.
    assert cr.choose_rank({2: x, 3: y})["rank"] == 3
    assert cr.choose_rank({2: -x})["rank"] == 0
    with pytest.raises(ValueError):
        cr.choose_rank({2: x, 3: y[:-1]})


def test_split_never_shares_training_or_validation_images():
    halves = np.arange(100) % 2
    folds = cr.split(halves, np.arange(64), np.arange(64, 88), np.arange(88, 100))
    for h, (train, rank, width) in enumerate(folds):
        assert np.all(halves[np.r_[train, rank, width]] == h)
        assert len(rank) == len(width) == 6
    assert sorted(np.concatenate([x for fold in folds for x in fold])) == list(range(88))
    with pytest.raises(ValueError):
        cr.split(halves, np.arange(64), np.arange(60, 88), np.arange(88, 100))


def test_bandwidth_is_local_and_ties_prefer_larger_sample():
    z = np.arange(20, dtype='f')[:, None]
    rows, weights, width = cr.neighbors(z, np.array([0.]), 5)
    assert set(rows) == set(range(5)) and width == 2.
    np.testing.assert_allclose(weights, np.exp(-2*(rows/4)**2))
    assert cr.pick_width({2: 0., 3: 0., 4: 1.}) == 3
    assert cr.pick_width({2: 1., 3: 0., 4: -1.}) == 4


def test_other_half_cannot_change_a_half_map():
    from test_covmodes import _simulate
    n = 160
    clf, A, t = _simulate(torch.linspace(-1, 1, n))
    p = cr.Panel(clf, torch.arange(n), A, t, 20, 20., None, 32)
    parts = cr.split(np.arange(n)%2, np.arange(120), np.arange(120, 152), np.arange(152, n))
    def fit():
        family = cr.fit_family(p, *parts[0][:2], (2, 3), 1, 4)
        model = family.selected
        estimates = cr.local_estimates(p, model, parts[0][2], np.arange(152, 154), [16, 32])
        return next(estimates)[0]["raw"]
    before = fit()
    fetch = clf._fetch
    def changed(j, dev, b):
        x = fetch(j, dev, b).clone()
        x[((j % 2 == 1) & (j < 152)).to(dev)] *= -20
        return x
    clf._fetch = changed
    torch.testing.assert_close(before, fit())


def test_half_backprojection_matches_unit_weight_reference_on_reordered_rows():
    from test_covmodes import _simulate
    clf, A, t = _simulate(torch.linspace(-1, 1, 100))
    idx = torch.arange(99, 19, -1)
    p = cr.Panel(clf, idx, A[idx], t[idx], 20, 20., None, 32)
    h = np.arange(80)%2
    ref = cr.modes.reconstruct_groups(clf, idx, p.A, p.t, np.zeros(80), 1, h, box=32, log=lambda *_: None)[0]
    for i in (0, 1):
        x = cr.raw_map(p, np.flatnonzero(h == i), np.ones(40))
        torch.testing.assert_close(x, ref[f"h{i+1}"])


def test_static_prediction_is_exactly_the_zero_prefix():
    from test_covmodes import _simulate
    clf, A, t = _simulate(torch.zeros(100))
    p = cr.Panel(clf, torch.arange(100), A, t, 20, 20., None, 32)
    fit = cr.fit_family(p, np.arange(60), np.arange(60, 70), [2], 1, 0).default
    queries = np.arange(80, 82)
    expected = cr.embed(p, fit, queries)["ll"][:, :1]
    fit.rank = 0
    static = cr.embed(p, fit, queries)
    assert static["z"].shape == (2, 0)
    np.testing.assert_allclose(static["ll"], expected, rtol=1e-5)
    pairs = list(cr.local_estimates(p, fit, np.arange(70, 80), queries, [12, 24]))
    assert pairs[0][0]["effective"] == 60 and pairs[0][0]["losses"] == {}
    torch.testing.assert_close(pairs[0][0]["raw"], pairs[1][0]["raw"])
    with pytest.raises(ValueError, match="held out"):
        next(cr.local_estimates(p, fit, np.arange(70, 80), np.arange(77, 82), [12, 24]))


def test_kernel_settings_round_trip_exact_uids():
    from celeris.jobspec import coerce
    from celeris.project import has_classes
    from types import SimpleNamespace
    fields = coerce(cr.modes.ModeMapsSettings, dict(kind="kernel", kernel_uids="9223372036854775731, 57",
                                                     rank_cap="25"))
    assert fields["kernel_uids"] == (9223372036854775731, 57)
    assert not has_classes(SimpleNamespace(type="ModeMaps", params=fields))
    assert cr.modes.ModeMapsSettings().rank_cap == 32
    assert cr.modes.ModeMapsSettings().kernel_uids == ()
