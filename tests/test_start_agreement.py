# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Choice among random starts by agreement (sgd3d._agreement_choice): three starts, one of another fold - the rule must
leave that one out and return the agreeing starts' mean; two starts both. Only C1 jobs: a job with a group above C1
(also in its C1 stage, and a C1 job relaxed from a group) takes the held-out fit's start, the same start and map as
choose "fit". The alignment and the SGD are stand-ins, so this runs on the CPU in a second.

    pytest -q tests/test_start_agreement.py
"""
import torch

from celeris import abinitio as ab
from celeris import sgd3d

B = 24


def _blobs(seed, n=8):
    g = torch.Generator().manual_seed(seed)
    c = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(B, B, B)
    for _ in range(n):
        p = (torch.rand(3, generator=g) - 0.5) * 12
        s = 1.5 + torch.rand(1, generator=g).item() * 1.5
        v += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v


def _cc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def _align(mov, ref):            # stand-in: the starts share a frame
    return _cc(mov, ref), mov


def _vol(m):
    V = ab.Volume(B, "cpu")
    V.set_real(m)
    return V


def _starts(noise=0.25, seed=0):
    g = torch.Generator().manual_seed(seed)
    truth, wrong = _blobs(1), _blobs(2)
    sd = truth.std()
    maps = [truth + noise * sd * torch.randn(truth.shape, generator=g),
            wrong + noise * sd * torch.randn(truth.shape, generator=g),         # another fold
            1.3 * truth + noise * sd * torch.randn(truth.shape, generator=g)]   # right, on another scale
    return truth, wrong, maps


def test_wrong_start_left_out_and_the_rest_averaged():
    for wrong_at in (0, 1, 2):
        truth, wrong, maps = _starts(seed=wrong_at)
        maps.insert(wrong_at, maps.pop(1))                   # the wrong start at each position in turn
        V, rec = sgd3d._agreement_choice([_vol(m) for m in maps], 4.0, log=lambda *a: None, align=_align)
        out = V.real()
        assert rec["left_out"] == [wrong_at + 1], rec
        assert sorted(rec["kept"]) == sorted(i + 1 for i in range(3) if i != wrong_at)
        assert rec["chosen"].startswith("mean of starts")
        # nothing of the wrong fold in it: no closer to it than the truth itself is (the two objects share a box)
        assert _cc(out, truth) > 0.95 and _cc(out, wrong) <= _cc(truth, wrong) + 0.02
        # the mean is better than either right start alone (independent noise averaged)
        assert _cc(out, truth) > max(_cc(maps[i], truth) for i in range(3) if i != wrong_at)


def test_two_starts_both_kept():
    truth, wrong, maps = _starts()
    V, rec = sgd3d._agreement_choice([_vol(maps[0]), _vol(maps[2])], 4.0, log=lambda *a: None, align=_align)
    assert rec["kept"] == [1, 2] and rec["left_out"] == []
    assert _cc(V.real(), truth) > 0.95


def test_gold_standard_starts_keep_the_medoid():
    """mean=False (starts carrying gold-standard halves, RandomStart.split_a): the medoid itself, never a mean of
    starts, so its halves stay the map's own."""
    truth, wrong, maps = _starts()
    Vs = [_vol(m) for m in maps]
    before = [V.real().clone() for V in Vs]
    V, rec = sgd3d._agreement_choice(Vs, 4.0, log=lambda *a: None, align=_align, mean=False)
    k = int(rec["medoid"]) - 1
    assert V is Vs[k] and torch.equal(V.real(), before[k]) and rec["chosen"] == f"start {k + 1}"
    assert rec["left_out"] == [2] and k != 1


def test_choose_fit_is_the_old_rule(monkeypatch):
    assert sgd3d.RandomStart().choose == "agreement"
    monkeypatch.setenv("CELERIS_SGD", '{"choose": "fit"}')              # the held-out fit's choice, as before
    assert sgd3d.overrides(sgd3d.RandomStart()).choose == "fit"


def _fake_sgd(monkeypatch):
    """sgd_from_random -> a map per seed (start k: the wrong fold for k = 1, the truth otherwise), the held-out fit
    preferring start 2; voltools.align_maps -> the stand-in."""
    from types import SimpleNamespace

    from celeris import voltools
    truth, wrong, maps = _starts()
    made = {}

    def sgd(clf, idx, sym, rs, seed, tag="", log=print, **kw):
        k = (seed - 7) // 101
        made[k] = _vol(maps[k])
        return made[k]
    monkeypatch.setattr(sgd3d, "sgd_from_random", sgd)
    monkeypatch.setattr(sgd3d, "_heldout_fit", lambda clf, held, V, rs, **kw: 2.0 if V is made.get(1) else 1.0)
    monkeypatch.setattr(voltools, "align_maps", lambda mov, ref, apix, **kw: dict(score=_cc(mov, ref), aligned=mov))
    return SimpleNamespace(box_a=96.0), torch.arange(5000), made, truth


def _choose(clf, idx, sym, group, choose):
    rs = sgd3d.RandomStart(n_starts=3, holdout=2000, choose=choose)
    V = sgd3d._best_of_starts(clf, idx, sym, rs, 7, log=lambda *a: None, group=group)
    return V, dict(sgd3d._best_of_starts.last)


def test_a_group_above_c1_keeps_the_held_out_fit(monkeypatch):
    clf, idx, made, truth = _fake_sgd(monkeypatch)
    for sym, group in (("C1", "C8"), ("D2", "D2"), ("O", "O"), ("C1", "D7")):   # C1 stage of a C8 run; a relaxed C1 run
        Va, ra = _choose(clf, idx, sym, group, "agreement")
        ma = Va.real().clone()
        Vf, rf = _choose(clf, idx, sym, group, "fit")
        assert ra["rule"] == rf["rule"] == "held-out fit" and ra["chosen"] == rf["chosen"] == 2
        assert torch.equal(ma, Vf.real())                    # the same map (the wrong fold's: the fit liked it)
    Vc, rc = _choose(clf, idx, "C1", "C1", "agreement")      # a C1 job: the starts compared, the wrong one left out
    assert rc["rule"] == "agreement" and rc["agreement"]["left_out"] == [2] and rc["fit_choice"] == 2
    assert _cc(Vc.real(), truth) > 0.95


def test_symmetric_start_passes_the_jobs_group(monkeypatch):
    from celeris import symalign
    seen = []

    def bos(clf, idx, sym, rs, seed, log=print, group=None):
        seen.append((sym, group))
        raise StopIteration
    monkeypatch.setattr(sgd3d, "_best_of_starts", bos)
    for sym in ("C8", "D7", "O", "C1"):
        try:
            sgd3d._symmetric_start(None, torch.arange(10), sym, sgd3d.RandomStart(), 0, log=lambda *a: None)
        except StopIteration:
            pass
    assert seen == [("C1", "C8"), ("C1", "D7"), ("O", "O"), ("C1", "C1")]
    assert symalign      # (never reached: the group's frame comes after the C1 stage)


def test_pairs_aligned_once_and_reused_for_the_mean():
    """Each pair of starts is aligned once; the mean takes a start already aligned onto the medoid from the pairs
    (start i onto start j for i < j) and aligns only the others again - the same map as aligning every one again."""
    truth, wrong, maps = _starts()
    maps = [maps[1], maps[0], maps[2]]                       # the wrong start first: the medoid is start 2 or 3
    calls = []

    def counted(mov, ref):
        calls.append(1)
        return _align(mov, ref)
    V, rec = sgd3d._agreement_choice([_vol(m) for m in maps], 4.0, log=lambda *a: None, align=counted)
    med = rec["medoid"] - 1
    assert rec["left_out"] == [1] and med in (1, 2)
    assert len(calls) == 3 + (1 if med == 1 else 0)          # 3 pairs; start 3 onto start 2 is not among them
    ref = maps[med]
    other = 3 - med                                          # the other kept start (index 1 or 2)
    a = maps[other]
    expect = (ref + float((a * ref).sum() / (a * a).sum()) * a) / 2
    assert torch.allclose(V.real(), expect, atol=1e-5)
