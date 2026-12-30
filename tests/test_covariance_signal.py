# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Policy M's zero check (covariance_ranked.choose): a direct local map W replaces the selected linear map S only if
it beats a zero prediction in all four held-out groups; I and S are never subject to it."""
import numpy as np
import pytest
import torch

from celeris import covariance_ranked as ranked


@pytest.mark.parametrize('bad', [0., 1., float('nan'), float('-inf'), None])
def test_direct_local_requires_four_negative_means(bad):
    for fold in ('screen', 'audit'):
        for h in (0, 1):
            info = dict(screen=dict(local=[-1., -2.]), audit=dict(local=[-2., -1.]))
            assert ranked.beats_zero(info)
            info[fold]['local'][h] = bad
            assert not ranked.beats_zero(info)
    assert not ranked.beats_zero({})
    assert not ranked.beats_zero(dict(screen=dict(local=[-1.]), audit=dict(local=[-1., -1.])))


def _maps():
    return {k: torch.randn(2, 2, 2) for k in ('linear', 'innovation', 'local')}


def _rows():
    return [np.arange(8), np.arange(8, 16)], [np.arange(16, 24), np.arange(24, 32)]


def _choose(monkeypatch, screen, audit):
    """choose() with fixed risks: screen and audit dicts of per-half means."""
    calls = []

    def fake(p, choices, halves):
        calls.append(set(choices))
        table = screen if len(calls) == 1 else audit
        return {k: table[k] for k in choices}
    monkeypatch.setattr(ranked, 'risk', fake)
    return ranked.choose(None, _maps(), *_rows()), calls


def test_local_kept_only_when_it_beats_zero_and_linear(monkeypatch):
    screen = dict(linear=[1., 1.], innovation=[.5, .5], local=[-1., -1.])
    info, calls = _choose(monkeypatch, screen, dict(linear=[.5, .5], local=[-.5, -.5]))
    assert info['choice'] == 'local' and info['beats_zero'] and info['audit_passed']
    assert calls[1] == {'linear', 'local'}
    # Lower than S in both audit halves, but one audit mean positive: S, exactly.
    info, _ = _choose(monkeypatch, dict(screen, local=[-1., -1.]), dict(linear=[.5, .5], local=[-.5, .1]))
    assert info['choice'] == 'linear' and info['proposal'] == 'local' and not info['beats_zero']
    # A positive screen mean: S even though the audit passes against S.
    info, _ = _choose(monkeypatch, dict(screen, local=[-3., .1]), dict(linear=[.5, .5], local=[-.5, -.5]))
    assert info['choice'] == 'linear' and info['audit_passed'] and not info['beats_zero']


def test_innovation_is_not_subject_to_the_zero_check(monkeypatch):
    screen = dict(linear=[3., 3.], innovation=[1., 1.], local=[2., 2.])
    info, _ = _choose(monkeypatch, screen, dict(linear=[2., 2.], innovation=[1., 1.]))
    assert info['choice'] == 'innovation' and 'beats_zero' not in info


def test_ties_and_short_support_return_linear(monkeypatch):
    info, calls = _choose(monkeypatch, dict(linear=[1., 1.], innovation=[1., 1.], local=[1., 1.]), {})
    assert info['choice'] == info['proposal'] == 'linear' and len(calls) == 1
    short = [np.arange(3), np.arange(3, 8)], [np.arange(8, 16), np.arange(16, 24)]
    assert ranked.choose(None, _maps(), *short) == dict(choice='linear', policy='M', reason='insufficient support')


def test_rejected_local_returns_the_linear_tensor_itself(monkeypatch):
    """The fallback is the already computed S: the same tensor, not a copy or a recomputation."""
    p = object()
    maps = _maps()
    monkeypatch.setattr(ranked, 'risk', lambda p, choices, halves: {
        k: ({'linear': [1., 1.], 'innovation': [2., 2.], 'local': [.5, .5]}[k]) for k in choices})
    info = ranked.choose(p, maps, *_rows())
    assert info['proposal'] == 'local' and info['choice'] == 'linear'
    maps['ranked'] = maps[info['choice']]
    assert maps['ranked'] is maps['linear']
