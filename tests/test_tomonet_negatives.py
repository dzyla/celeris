# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Rejected candidates as explicit negatives for the learned tomogram picker (tomonet.TrainVolume.negatives,
TomoPick `negatives`): the labels, the loss terms, the effect on a decoy, the setting and its migration.

    pytest -q tests/test_tomonet_negatives.py
"""
import numpy as np
import pytest
import torch

from celeris import tomo_pick as tk
from celeris import tomonet as tn
from test_tomo_learned_pick import SMALL, prepared, synth
from test_tomohandpick import project  # noqa: F401  (the fixture: a reconstructed simulated series)


def test_negative_labels():
    pos = np.array([[8.0, 8.0, 8.0]])
    held = np.zeros((0, 3))
    y, peak, near, ign, neg = tn.labels(pos, held, 32, 10.0, "cpu", neg_crop=np.array([[16.0, 16.0, 16.0]]))
    assert neg.sum() > 0 and not (neg & near).any() and y[neg].max() == 0
    assert neg[16, 16, 16] and not neg[0, 0, 0]
    # without negatives: all False
    *_, neg0 = tn.labels(pos, held, 32, 10.0, "cpu")
    assert not neg0.any()


def test_negative_loss_terms():
    n = 8
    logit = torch.zeros(1, n, n, n)
    y = torch.zeros_like(logit)
    peak = torch.zeros_like(logit, dtype=torch.bool)
    near = torch.zeros_like(peak)
    near[0, 0, 0, 0] = peak[0, 0, 0, 0] = True
    y[0, 0, 0, 0] = 1.0
    unl = ~near
    neg = torch.zeros_like(peak)
    neg[0, 4:, 4:, 4:] = True
    for lf in (tn.focal_pu_loss, tn.mse_pu_loss):
        a, _ = lf(logit, y, peak, near, unl, 0.01)
        b, _ = lf(logit, y, peak, near, unl & ~neg, 0.01, neg=neg)
        assert float(b) > float(a)                              # a certain-background term added
        c, _ = lf(logit, y, peak, near, unl, 0.01, neg=None)
        assert float(c) == float(a)


def test_negatives_suppress_the_decoy():
    # prior 0.1: the unlabelled shells are then only weakly pushed down by the PU term, so the effect of naming them
    # background shows (with the default prior the plain run already scores them near 0)
    vA, pA, dA = synth(1)
    vB, pB, dB = synth(2)
    ta, tb = prepared(vA), prepared(vB)
    tr, held = tn.split_held(pA[:10], 0.0, seed=0)

    def arm(neg):
        net, _ = tn.train([tn.TrainVolume(ta.data, tr, held, negatives=neg)], 10.0, steps=120, seed=0, prior=0.1, **SMALL)
        prob = tn.heatmap(net, tb.data, window=48)
        at = np.round(dB).astype(int)
        dec = float(np.mean([float(prob[tuple(c)]) for c in at]))
        idx, sc = tn.candidates(prob, 5.0)
        top = idx[np.argsort(-sc)[:len(pB)]]
        return dec, tn.precision_recall(pB, top, 2.5)["recall"]
    dec_a, rec_a = arm(np.zeros((0, 3)))
    dec_b, rec_b = arm(dA)
    assert dec_b < dec_a, (dec_a, dec_b)
    assert rec_b >= rec_a - 0.05, (rec_a, rec_b)


def test_negatives_setting_and_migration(project):
    from celeris import tomojobs
    from celeris.tomo_io import TiltSeriesSet
    s = tk.TomoPickSettings()
    assert s.negatives == "" and tk.TomoPickSettings.VERSION >= 4
    p = tk.TomoPickSettings.migrate(dict(mode="learned", cutoff="erfc"), 3)
    assert p["negatives"] == ""
    P, j1, j2 = project
    # a TomoPick job is no source of negatives; a TomoHandPick job is, and its rejected candidates are read back
    hp = tomojobs.new_job(P, "TomoHandPick", dict(tomograms=j2.id), dict(diameter_a=60.0))
    src = TiltSeriesSet.load(P, j2.id)
    X = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]])
    cols = tk.picks_table(src.series[0]["name"], X, np.ones(3))
    cols.update(keep=np.array([True, False, False]), model=np.full(3, -1, np.int32),
                model_kind=np.zeros(3, np.int8), review=np.array([1, -1, 0], np.int8))
    tk.save_picks(P, P.job(hp.id), src, {0: cols}, extra=("model", "model_kind", "review"))
    neg = tk.learned_negatives(P, str(hp.id), src)
    assert list(neg) == [src.series[0]["name"]] and np.allclose(neg[src.series[0]["name"]], X[1:2])
    assert tk.learned_negatives(P, "", src) == {}
    tp = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=60.0))
    with pytest.raises(ValueError, match="not a TomoHandPick"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="learned", positives=str(hp.id),
                                                                    negatives=str(tp.id), diameter_a=60.0))
