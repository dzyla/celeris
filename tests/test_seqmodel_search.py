# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Model from sequence, the placement searches of tests/test_seqmodel.py's synthetic maps that took longest (a third
fragment not in the two-domain map stays unplaced; the hand of a mirrored map; a C3 map's symmetry mates are copies,
not rivals; a point group the map does not hold is named). Apart from test_seqmodel.py so that CI runs the two halves
side by side (one file runs on one worker); the maps and helpers are test_seqmodel.py's.

    pytest -q tests/test_seqmodel_search.py
"""
import numpy as np
import pytest
import torch

from celeris import fragfit as ff
from celeris import modelfit as mf
from celeris import modelval as mv

from test_seqmodel import APIX, N, _frags_of, _globule, two_domains  # noqa: F401  (two_domains: the fixture)


def test_absent_fragment_stays_out(two_domains):
    stray = _globule(70, 77, 12.0, start=1, chain="X")
    _, frags = _frags_of(two_domains, extra=stray)
    r = ff.place_fragments(frags, two_domains["vol"], APIX, 5.0, order="pursuit", check_hand=False, hand=False,
                           log=lambda *a: None)
    keys = {p["key"] for p in r["placements"]}
    assert keys == {"P/1", "P/2"} and [u["key"] for u in r["unplaced"]] == ["X/1"], \
        [(p["key"], round(p["z"], 2), p["gap"]) for p in r["placements"]]


def test_hand_is_found(two_domains):
    from celeris.voltools import flip_hand
    _, frags = _frags_of(two_domains)
    v = flip_hand(torch.as_tensor(two_domains["vol"])).numpy()
    lines = []
    r = ff.place_fragments(frags, v, APIX, 5.0, order="pursuit", check_hand=True, log=lines.append)
    assert r["hand_flipped"] and r["hand_z"][True] > r["hand_z"][False]
    assert len(r["placements"]) == 2
    # every search of the first pass logged with its count (2 fragments x 2 hands; the pool reuses the hand's)
    searched = [x for x in lines if x.startswith("[fragments] search ")]
    assert [x.split(":")[0] for x in searched] == [f"[fragments] search {k} of 4" for k in range(1, 5)]
    assert sum("mirrored map" in x for x in searched) == 2


@pytest.fixture(scope="module")
def c3_pairs():
    """A C3 map (axis z through the centre voxel) of three copies of a pair of touching domains (an Fv's two chains)."""
    from celeris.abinitio import symmetry_ops
    ctr = (N // 2) * APIX
    A = _globule(90, 31, 12.0, chain="A")
    B = _globule(80, 32, 11.0, chain="B")
    A = mv.moved(A, np.eye(3), np.array([ctr + 24.0, ctr, ctr + 4.0]) - A.xyz.mean(0))
    B = mv.moved(B, np.eye(3), np.array([ctr + 26.0, ctr + 22.0, ctr - 3.0]) - B.xyz.mean(0))
    c = np.full(3, ctr)
    ops = symmetry_ops("C3").double().numpy()
    truth = mf._concat([mv.moved(x, S, c - S @ c) for S in ops for x in (A, B)])
    v = mf.lowpass(mv.model_map(truth, N, APIX), APIX, 5.0)
    g = torch.Generator(device=v.device).manual_seed(7)
    vol = (v + 0.3 * v.std() * torch.randn(v.shape, generator=g, device=v.device)).cpu().numpy()
    frags = []
    for k, m in enumerate((A, B)):
        R = mf.quat_to_matrix(torch.as_tensor(np.random.default_rng(40 + k).normal(size=(1, 4)))).numpy()[0]
        frags.append(dict(name=f"{'AB'[k]}/1", key=f"{'AB'[k]}/1", comp=k, copies=1, n_res=len(m.xyz) // 5,
                          model=mv.moved(m, R, np.array([3.0, -5.0, 2.0]))))
    return dict(vol=vol, frags=frags)


@pytest.fixture(scope="module")
def c3_joint(c3_pairs):
    """The C3 map's fragments placed one copy each, order joint, with the map's point group (two tests read it)."""
    return ff.place_fragments(c3_pairs["frags"], c3_pairs["vol"], APIX, 5.0, order="joint", hand=False, sym="C3",
                              log=lambda *a: None)


def test_symmetry_mates_are_copies_not_rivals(c3_pairs, c3_joint):
    """One copy asked for in a C3 map: the fragment's three symmetry-equivalent sites gave it no gap over its 'rivals'
    (gap ~0 < gap_min) and nothing was placed. With the map's point group, mates are copies: placed, the second domain
    next to the first, and the two missing copies named."""
    q = lambda *a: None                                                   # noqa: E731
    r0 = ff.place_fragments(c3_pairs["frags"], c3_pairs["vol"], APIX, 5.0, order="joint", hand=False, log=q)
    assert not r0["placements"]
    r = c3_joint
    assert sorted(p["key"] for p in r["placements"]) == ["A/1", "B/1"] and r["sym"] == "C3"
    a, b = r["placements"]
    assert ff._min_dist(a["ca"], b["ca"]) < 8.0                         # one protomer's pair, not two protomers'
    assert len(r["sym_notes"]) == 2 and all("copies=3" in x for x in r["sym_notes"])
    r3 = ff.place_fragments([dict(f, copies=3) for f in c3_pairs["frags"]], c3_pairs["vol"], APIX, 5.0,
                            order="joint", hand=False, sym="C3", log=q)
    assert len(r3["placements"]) == 6 and not r3["sym_notes"]
    ra = ff.place_fragments(c3_pairs["frags"], c3_pairs["vol"], APIX, 5.0, order="assign", hand=False, sym="C3", log=q)
    assert sorted(p["key"] for p in ra["placements"]) == ["A/1", "B/1"]   # (the choice's confidence: mates no rivals)


def test_a_point_group_the_map_does_not_hold_is_named(c3_pairs, c3_joint):
    """A stated point group the map does not hold (D2 on a C3 map) is dropped to C1 as before, and now said: the result
    carries the stated and the used point group and a note (the job's warnings; it was only a log line)."""
    q = lambda *a: None                                                   # noqa: E731
    r = ff.place_fragments(c3_pairs["frags"], c3_pairs["vol"], APIX, 5.0, order="joint", hand=False, sym="D2", log=q)
    assert r["sym"] is None and r["sym_stated"] == "D2" and r["sym_refused"] is not None
    assert r["sym_notes"] and "does not hold D2" in r["sym_notes"][0]
    r3 = c3_joint
    assert r3["sym"] == "C3" and r3["sym_refused"] is None and not any("does not hold" in x for x in r3["sym_notes"])
