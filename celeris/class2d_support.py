# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sampling and evidence summaries for minority 2D classes (no GPU state)."""
from __future__ import annotations

import numpy as np


def stratified_sample(indices, labels, cap=20_000, seed=0, per_class=64, half=None):
    """Cover small classes and both half sets (half: 0 / 1 per index, the engine's; None: index parity), then fill
    uniformly.

    Return sorted indices and inverse sampling weights N_k / n_k. These weights
    restore class population shares in aggregate diagnostics, not in EM training.
    The cap is respected even when the requested class quotas do not fit.
    """
    idx = np.asarray(indices, dtype=np.int64)
    lab = np.asarray(labels, dtype=np.int64)
    if idx.shape != lab.shape or idx.ndim != 1 or cap < 1 or per_class < 1:
        raise ValueError("matching one-dimensional indices/labels and positive sampling limits required")
    if len(idx) <= cap:
        order = np.argsort(idx)
        return idx[order], np.ones(len(idx), dtype=np.float64)
    rng = np.random.default_rng(seed)
    par = idx % 2 if half is None else np.asarray(half, dtype=np.int64)
    classes, inv, counts = np.unique(lab, return_inverse=True, return_counts=True)
    quota = min(per_class, cap // len(classes))
    chosen = np.zeros(len(idx), dtype=bool)
    # One grouping sort; avoid scanning a million rows separately for every class.
    grouped = np.argsort(inv, kind="stable")
    starts = np.r_[0, counts.cumsum()]
    for k in rng.permutation(len(classes)):
        rows = grouped[starts[k]:starts[k + 1]]
        q = min(quota, len(rows))
        first = rows[par[rows] == 0]
        second = rows[par[rows] == 1]
        a, b = min((q + 1) // 2, len(first)), min(q // 2, len(second))
        if a + b < q:
            a = min(len(first), q - b)
            b = min(len(second), q - a)
        chosen[rng.choice(first, a, replace=False)] = True
        chosen[rng.choice(second, b, replace=False)] = True
    remaining = np.flatnonzero(~chosen)
    chosen[rng.choice(remaining, cap - int(chosen.sum()), replace=False)] = True
    rows = np.flatnonzero(chosen)
    rows = rows[np.argsort(idx[rows])]
    sampled = np.bincount(inv[rows], minlength=len(classes))
    return idx[rows], counts[inv[rows]] / sampled[inv[rows]]


def signal_summary(gains, min_count=16):
    """Median matched-null gain and a conservative robust lower estimate, in nats.

    This is a conditional diagnostic, not a calibrated hypothesis test: classes
    and poses were discovered using shared references. Do not interpret the
    lower estimate as a gold-standard confidence interval or a p-value.
    """
    values = np.asarray(gains, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < min_count:
        return dict(n=int(len(values)), median=None, lower=None)
    median = float(np.median(values))
    spread = 1.4826 * float(np.median(np.abs(values - median)))
    return dict(n=int(len(values)), median=median, lower=median - 3 * spread / np.sqrt(len(values)))
