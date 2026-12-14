# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A FilamentNet job's threshold moves both ways on the same job: its candidates are seeded below the threshold
(filamentnet.candidate_seed), so lowering the page's threshold brings weaker filaments in; the filaments kept at the
threshold are traced exactly as with seeds at the threshold, so the learned filament picker's threshold can be
adjusted on the page.

    pytest -q tests/test_filamentnet_threshold.py
"""
import numpy as np
import pytest
import torch

from celeris import filament as fl
from celeris import filamentnet as fn

W_A, WA = 100.0, 6.25                                # filament width (A), the network's pixel (A): 16 px wide


def _pmap(levels, n=420, seed=0):
    """A probability map with straight filaments at these probabilities (rows 70, 210, 350 ..., slightly tilted)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    P = 0.02 + 0.01 * rng.random((n, n))
    for i, lv in enumerate(levels):
        y0 = 70 + 140 * i
        d = (yy - (y0 + 0.05 * (xx - n / 2))) / (0.12 * W_A / WA)
        on = (xx > 40) & (xx < n - 40)
        P = np.maximum(P, np.where(on, lv * np.exp(-0.5 * d * d), 0))
    return torch.as_tensor(P, dtype=torch.float32)[None]


def _cands(P, th, seed):
    img = torch.zeros(P.shape[1:])
    return fn.candidates(None, img, WA, W_A, 28.0, th, P=P, seed=seed, trim_own=False)


def _filaments(c, ids):
    """{rounded mean y of the filament: its segments' (x, y) rounded} for these segment indices."""
    out = {}
    for f in np.unique(c.filament_id[ids]):
        q = ids[c.filament_id[ids] == f]
        out[int(round(c.xy_a[q, 1].mean() / WA / 10))] = np.round(c.xy_a[q], 1).tolist()
    return out


@pytest.mark.parametrize("th, weak", [(0.3, 0.22), (0.45, 0.33)])
def test_threshold_down_on_the_same_candidates(th, weak):
    P = _pmap([0.9, 0.6, weak])                       # (a weak filament's line mean is under its peak: under th)
    old = _cands(P, th, None)                         # seeds at the threshold (before)
    new = _cands(P, th, fn.candidate_seed(th))
    k_old, k_new = fl.select(old, th, max_edge=None), fl.select(new, th, max_edge=None)
    # the filaments kept at the threshold: the same segments
    assert _filaments(old, k_old) == _filaments(new, k_new)
    assert len(np.unique(new.filament_id[k_new])) == 2
    # the weak one is a candidate now, under the threshold: a lower threshold on the page keeps it
    assert new.score.min() < th and len(np.unique(new.filament_id)) == 3
    k_low = fl.select(new, new.score.min(), max_edge=None)
    assert len(np.unique(new.filament_id[k_low])) == 3
    assert new.thresholds[1] == pytest.approx(fn.candidate_seed(th))


def test_candidate_seed_levels():
    assert fn.candidate_seed(0.3) == pytest.approx(fn.LOW_P)
    assert fn.candidate_seed(0.8) == pytest.approx(min(fn.SEED_P, 0.4))
    assert fn.candidate_seed(0.1) == pytest.approx(0.1)                    # never above the threshold
