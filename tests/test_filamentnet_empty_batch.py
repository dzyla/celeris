# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""FilamentNet's training on batches without a trusted filament (hand mode: half the crops come from background
micrographs): the loss stays finite. CPU, seconds."""
import math

import torch


def _mics(n_bg=6, n=96):
    from celeris import filamentnet as fn
    g = torch.Generator().manual_seed(5)
    yy, xx = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    line = 2.0 * torch.exp(-0.5 * ((yy - 0.75 * xx - 5.0) / 2.5) ** 2)
    out = [fn._Mic(torch.randn(n, n, generator=g) + line, [[(8.0, 11.0), (88.0, 71.0)]], [], 8.0)]
    out += [fn._Mic(torch.randn(n, n, generator=g), [], [], 8.0) for _ in range(n_bg)]
    return out


def test_training_reports_a_finite_loss_on_batches_without_positives():
    """Half the crops of the hand mode hold no trusted pixel; a batch of them gave the loss the NaN of a mean over
    nothing (the gradients were finite: only the logged loss and the reported negative risk were NaN)."""
    from celeris import filamentnet as fn
    lines = []
    net = fn.train(_mics(), 8.0, 0.02, steps=60, batch=1, crop=64, log=lines.append)
    assert lines and not any("nan" in str(l) for l in lines), lines
    assert all(bool(torch.isfinite(q).all()) for q in net.parameters())
    P = fn.probabilities(net, _mics()[0].img)
    assert bool(torch.isfinite(P).all())


def test_pu_loss_without_positives_or_unlabelled_is_finite():
    from celeris.deeppick import pu_loss
    logit = torch.randn(2, 1, 8, 8)
    none = torch.zeros_like(logit, dtype=torch.bool)
    for pos, unl in ((none, ~none), (~none, none), (none, none)):
        loss, risk = pu_loss(logit, pos, unl, 0.02)
        assert math.isfinite(float(loss)) and math.isfinite(float(risk))
