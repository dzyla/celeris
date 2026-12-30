# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModeMaps kernel_method "ranked" (covariance_ranked, policy M): the alternatives, their held-out choice and the
shared null map. The zero check on the direct local map: tests/test_covariance_signal.py."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import covariance_ranked as ranked
from celeris import covariance_reconstruction as cr


def panel():
    from test_covmodes import _simulate
    clf, A, t = _simulate(torch.linspace(-1, 1, 200))
    p = cr.Panel(clf, torch.arange(200), A, t, 20, 20., None, 32)
    parts = cr.split(np.arange(200) % 2, np.arange(140), np.arange(140, 196), np.arange(196, 200))
    return p, parts


def fitted(p, parts):
    halves = [cr.fit_family(p, tr, vr, [2], 1, h + 1) for h, (tr, vr, _) in enumerate(parts)]
    full = cr.fit_family(p, np.arange(140), np.r_[parts[0][1], parts[1][1]], [2], 1, 0)
    for f in [full, *halves]:
        f.selected = f.largest      # rank 2 whatever the tiny validation set prefers
    return halves, full


def test_zero_rank_is_one_output_and_never_decodes(monkeypatch):
    p, parts = panel()
    fit = SimpleNamespace(rank=0, model=dict(mean=torch.randn(p.box, p.box, p.box)))

    def forbidden(*args, **kwargs):
        raise AssertionError("Query-specific processing on a static object")
    monkeypatch.setattr(cr, 'embed', forbidden)
    monkeypatch.setattr(cr, 'raw_map', forbidden)
    outputs = list(ranked.reconstructions(p, [None, None], parts, np.arange(196, 200), 16,
                                          SimpleNamespace(selected=fit)))
    assert len(outputs) == 4
    for choices, info in outputs:
        assert info['choice'] == 'shared' and info['motion'] is False and info['states'] == []
        assert info['policy'] == ranked.POLICY == 'M'
        assert all(v is outputs[0][0]['ranked'] for v in choices.values())
    assert len({info['shared_sha256'] for _, info in outputs}) == 1
    with pytest.raises(ValueError):
        list(ranked.reconstructions(p, [None, None], parts, np.array([0]), 16, SimpleNamespace(selected=fit)))


def test_complete_map_validation_uses_final_contrast_and_annulus(monkeypatch):
    p, parts = panel()
    maps = dict(linear=torch.randn(32, 32, 32), innovation=torch.randn(32, 32, 32))
    rows = [part[2] for part in parts]
    risk = ranked.risk(p, maps, rows)
    for key, v in maps.items():
        ref = cr.prediction_error(p, v, np.concatenate(rows))
        np.testing.assert_allclose(risk[key], [r.mean(dtype=float) for r in np.split(ref, 2)], rtol=1e-6)
    calls = []

    def fake(p, choices, halves):
        calls.append(set(choices))
        return dict(linear=[0., 0.], innovation=[-1., -1.] if len(calls) == 1 else [-1., .2])
    monkeypatch.setattr(ranked, 'risk', fake)
    info = ranked.choose(p, maps, [r[::2] for r in rows], [r[1::2] for r in rows])
    assert info['choice'] == 'linear' and info['proposal'] == 'innovation' and not info['audit_passed']
    assert calls == [{'linear', 'innovation'}, {'linear', 'innovation'}]


def test_selected_spaces_only_and_disjoint_rows():
    p, parts = panel()
    halves, full = fitted(p, parts)
    for f in [full, *halves]:
        f.default = None  # Any inadvertent use of the first-cap fit must fail.
    queries = np.array([196, 197])
    for maps, info in ranked.reconstructions(p, halves, parts, queries, 16, full):
        assert maps['ranked'] is maps[info['choice']] and info['policy'] == 'M'
        assert all(h['k'] == 16 for h in info['local']['halves'])
        ids = np.concatenate([*info['screen_rows'], *info['audit_rows']])
        assert len(ids) == len(np.unique(ids)) and not set(queries) & set(ids)


def test_scored_target_annulus_cannot_affect_selection(monkeypatch):
    from celeris.engine import freqs
    p, parts = panel()
    halves, full = fitted(p, parts)
    queries = np.array([196, 197])

    def run():
        return list(ranked.reconstructions(p, halves, parts, queries, 16, full))

    original = run()
    fetch = p.clf._fetch

    def perturb(ids, dev, b):
        data = fetch(ids, dev, b).clone()
        fy, fx = freqs(b, dev)
        radius = (fy[:, None]**2 + fx[None, :]**2).sqrt()
        data[torch.isin(ids, torch.as_tensor(queries, device=ids.device)).to(dev)] += (radius >= p.lo) * 1000
        return data

    monkeypatch.setattr(p.clf, '_fetch', perturb)
    for (a, info), (b, changed) in zip(original, run(), strict=True):
        if a['ranked'].device.type == 'cpu':
            assert info == changed
            assert torch.equal(a['ranked'], b['ranked'])
        else:   # GPU: the same, up to run-to-run accumulation order (bincount / index_add_ atomics)
            same_up_to_rounding(info, changed)
            torch.testing.assert_close(a['ranked'], b['ranked'], rtol=1e-4, atol=1e-5 * float(a['ranked'].abs().max()))


def leaves(x, path=''):
    if isinstance(x, dict):
        for k in x:
            yield from leaves(x[k], f'{path}/{k}')
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from leaves(v, path)
    else:
        yield path, x


def same_up_to_rounding(a, b):
    """Every decision, row and rank equal; every number within 1 % or 1e-5 of the largest of its kind. A leak of the
    targets' own images (+1000 in their scored annulus) moves them by orders of magnitude, or changes the choice."""
    la, lb = list(leaves(a)), list(leaves(b))
    assert [k for k, _ in la] == [k for k, _ in lb]
    floats = {}
    for (k, u), (_, v) in zip(la, lb):
        if isinstance(u, float) or isinstance(v, float):
            floats.setdefault(k, []).append((u, v))
        else:
            assert u == v, k
    for k, uv in floats.items():
        u, v = np.array(uv, dtype=float).T
        np.testing.assert_allclose(u, v, rtol=1e-2, atol=1e-5 * np.nanmax(np.abs(u)), err_msg=k)


def test_query_order_does_not_change_a_target_map():
    p, parts = panel()
    halves, full = fitted(p, parts)
    forward = list(ranked.reconstructions(p, halves, parts, np.array([196, 197, 198]), 16, full))
    backward = list(ranked.reconstructions(p, halves, parts, np.array([198, 197, 196]), 16, full))
    for (a, ia), (b, ib) in zip(forward, backward[::-1], strict=True):
        assert ia['choice'] == ib['choice'] and ia['screen_rows'] == ib['screen_rows']
        torch.testing.assert_close(a['ranked'], b['ranked'], rtol=1e-5, atol=1e-6)


def test_innovation_matches_its_definition():
    """I = S + F^-1[G F(aR - C)]: with the gain forced to zero it is S, with unit gain S + (aR - C)."""
    p, parts = panel()
    halves, full = fitted(p, parts)

    def sel(f):
        return SimpleNamespace(selected=f.selected, default=f.selected)
    maps = next(ranked.alternatives(p, [sel(f) for f in halves], parts, np.array([196]), 16, sel(full)))
    base = maps['linear'][0]
    index = ranked.shells(base)
    low = (index > 0) & (index <= max(2, int(.5 * p.limit)))
    centre = base * 0 + 1.
    raw = torch.randn_like(base)
    zero = torch.zeros(p.output, device=base.device)
    torch.testing.assert_close(ranked.transport(base, centre, raw, low, index, zero), base)
    one = torch.ones(p.output, device=base.device)
    torch.testing.assert_close(ranked.transport(base, centre, raw, low, index, one),
                               base + ranked.scaled(raw, centre, low) - centre, rtol=1e-4, atol=1e-5)
    g = maps['innovation'][2]['gain']
    assert len(g) == p.output // 2 and g[0] == 0 and all(0 <= x <= 1 for x in g)
