# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class3D's half-set check tied to the job's classes, with a graded reading (class3d.half_reproducibility), CPU.

Each half set's classes are tied to the job's classes by their particles; a class with no counterpart in a half set
is kept as a row and said ("no pair in half set 2") instead of disappearing from a Hungarian match of the halves to
each other; each class difference reads reproduced, weak (above size-matched random splits of the same half sets) or
like the null. The classifications here are stand-ins (classify replaced): known class maps plus noise.

    CELERIS_DEVICE=cpu pytest -q tests/test_class3d_halfcheck.py
"""
from types import SimpleNamespace

import numpy as np
import torch

from celeris import class3d as c3

B = 44


def _maps(seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn((B,) * 3, generator=g)
    return [base, base + 0.6 * torch.randn((B,) * 3, generator=g), base + 0.6 * torch.randn((B,) * 3, generator=g)]


def _fake(labels, maps, merge_half2=False, states=True):
    """classify stand-in: a half run's classes are the true classes of its particles (half 2 merges class 3 into
    class 1 when merge_half2), each class map its state's map plus noise; without states every class map is the
    common map plus noise (one population split); held labels (the null) give the common map plus noise."""
    calls = []

    def classify(clf, idx, A, t, K, res_a, *, seed=0, z0=None, hold=None, **kw):
        g = torch.Generator().manual_seed(seed)
        calls.append(dict(seed=seed, held=hold is not None, n=len(idx)))
        if hold is not None:
            z = torch.as_tensor(z0).long()
            ms = [maps[0] + 0.5 * torch.randn((B,) * 3, generator=g) for _ in range(K)]
        else:
            z = torch.as_tensor(labels)[idx].long().clone()
            if merge_half2 and seed % 1000 == 1:
                z[z == 2] = 0
            ms = [(maps[k] if states else maps[0]) + 0.5 * torch.randn((B,) * 3, generator=g) for k in range(K)]
        cnt = torch.bincount(z, minlength=K)
        return SimpleNamespace(z=z, maps=[m if cnt[k] else None for k, m in enumerate(ms)], iterations=3)
    return classify, calls


def _run(monkeypatch, labels, **kw):
    classify, calls = _fake(labels, _maps(), **kw)
    monkeypatch.setattr(c3, "classify", classify)
    monkeypatch.setattr(c3, "mask_diameter", lambda clf: 100.0)
    n = len(labels)
    clf = SimpleNamespace(box_a=128.0, bmax=64)
    half = torch.arange(n) % 2
    out = c3.half_reproducibility(clf, torch.arange(n), torch.eye(3).expand(n, 3, 3), torch.zeros(n, 2), 3, 8.0, half,
                                  labels=np.asarray(labels), log=lambda *a: None)
    return out, calls


def test_verdicts():
    assert c3.repro_verdict(0.6, 0.01) == "reproduced"
    assert c3.repro_verdict(0.24, 0.02) == "weak"          # ten times the null: no longer "not reproduced"
    assert c3.repro_verdict(0.24, 0.1) == "null-like"      # under 3 x a wide null
    assert c3.repro_verdict(0.05, 0.0) == "null-like"      # under the floor whatever the null
    assert c3.repro_verdict(0.24) == "not reproduced"        # no measured null (symmetry copies, helical)
    assert c3.repro_verdict(None) is None


def test_a_class_merged_in_one_half_is_named(monkeypatch):
    labels = np.array([0] * 300 + [1] * 240 + [2] * 60)
    out, calls = _run(monkeypatch, labels, merge_half2=True)
    rows = {d["cls"]: d for d in out["classes"]}
    assert rows[3]["r"] is None and rows[3]["verdict"] == "no pair in half set 2", rows
    assert rows[1]["verdict"] == rows[2]["verdict"] == "reproduced", rows
    assert [d["cls"] for d in out["pairs"]] == [1, 2] and out["reproduced"] == 2
    assert out["classes_half1"] == 3 and out["classes_half2"] == 2 and not out["one_difference"]
    # the null: one held-label run per half set, its rms far under the real differences
    assert sum(c["held"] for c in calls) == 2 and out["null_rms"] is not None and out["null_rms"] < 0.1, out


def test_one_population_reads_like_the_null(monkeypatch):
    labels = np.array([0] * 200 + [1] * 200 + [2] * 200)
    out, _ = _run(monkeypatch, labels, states=False)
    assert out["pairs"] and all(d["verdict"] == "null-like" for d in out["pairs"]), out
    assert out["reproduced"] == 0 and not out["one_difference"]
