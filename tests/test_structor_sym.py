# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's copies under a stated point group (celeris/structor_sym.py): synthetic traces (no network, CPU).

Each test builds a subunit's C-alphas, its copies by the group's operators about a centre, cuts them into fragments
with known labels (the register's output), and checks that every built copy holds one true copy's residues only.
"""
import os

import numpy as np
import pytest

os.environ.setdefault("CELERIS_DEVICE", "cpu")

from celeris import structor_sym as ss          # noqa: E402
from celeris import structor_trace as tr        # noqa: E402

C0 = np.array([60.0, 60.0, 60.0])


def _subunit(n=150, r=20.0, a0=0.0, a1=150.0):
    """Labels 1-30 on a vertical line at angle a0 (radius r), 101-n at angle a1, 31-100 in between."""
    q = np.zeros((n + 1, 3))
    for k in range(1, 31):
        q[k] = [r * np.cos(np.radians(a0)), r * np.sin(np.radians(a0)), 3.8 * (k - 1)]
    for k in range(101, n + 1):
        q[k] = [r * np.cos(np.radians(a1)), r * np.sin(np.radians(a1)), 3.8 * (k - 101)]
    for k in range(31, 101):
        t = (k - 30) / 71.0
        q[k] = (1 - t) * q[30] + t * q[101] + [0.0, 0.0, 60.0 * np.sin(np.pi * t)]
    return q


def _trace(ops, q, cuts, c=C0, shift=(0.0, 0.0, 0.0), margins=None):
    """cuts[k]: the label ranges (lo, hi) traced in copy k (operator k). Returns frags, pos, regs, truth (copy per
    node); fragment f's register score falls with its order in the list (copy by copy)."""
    pos, frags, regs, truth = [], [], [], []
    k0 = 0
    for k, rngs in enumerate(cuts):
        for lo, hi in rngs:
            lab = np.arange(lo, hi + 1)
            p = (q[lab]) @ ops[k].T + c + np.asarray(shift, float)
            frags.append(list(range(k0, k0 + len(lab))))
            pos.append(p)
            mg = 20.0 if margins is None else margins.get((k, lo), 20.0)
            regs.append(dict(score=100.0 - len(regs), margin=mg, ent="x", path=lab - 1, rev=False))
            truth += [k] * len(lab)
            k0 += len(lab)
    return frags, np.vstack(pos), regs, np.array(truth)


def _right(cop, lab, truth):
    """Every built copy holds one true copy's residues only (and each true copy is in one built copy)."""
    on = lab > 0
    pairs = {(int(a), int(b)) for a, b in zip(cop[on], truth[on])}
    built = {}
    for a, b in pairs:
        built.setdefault(a, set()).add(b)
    true = {}
    for a, b in pairs:
        true.setdefault(b, set()).add(a)
    return all(len(v) == 1 for v in built.values()) and all(len(v) == 1 for v in true.values())


def _sym(group, copies, mirrored=False, c=C0):
    return dict(group=group, source="setting", copies={"x": copies}, mirrored=mirrored, centre=list(c))


def test_c3_copies_from_mates_where_the_junction_test_swaps_them():
    # C3: copy 1 traced whole, copies 0 and 2 as 1-30 and 101-150 (a 70-residue gap). The junction test joins each
    # 101-150 to the copy whose label 30 is nearest - copy 2's for copy 0 (the subunit turns 150 deg between them):
    # copies swapped. Under C3 each 101-150 is a mate of copy 1's and lands in its own copy
    ops = ss.ops_of("C3")
    q = _subunit()
    cuts = [[(1, 30), (101, 150)], [(1, 150)], [(1, 30), (101, 150)]]
    frags, pos, regs, truth = _trace(ops, q, cuts)
    P = tr.RegisterParams()
    order = [0, 3, 2, 1, 4]                         # placement order of the junction test: 1-30s, copy 1, 101-150s
    regs_j = [dict(r, score=100.0 - order.index(k)) for k, r in enumerate(regs)]
    _, cj, lj = tr.place(frags, pos, regs_j, P)
    assert not _right(cj, lj, truth)                # (the case the group is for)
    (ent, cop, lab), info = ss.place(frags, pos, regs_j, P, _sym("C3", 3))
    assert info["used"] and info["centre_shift_a"] < 0.1 and info["mate_share"] > 0.7
    assert (lab > 0).all() and _right(cop, lab, truth)
    k = np.concatenate(frags)
    assert all(lab[i] == regs_j[f]["path"][t] + 1 for f, fr in enumerate(frags) for t, i in enumerate(fr))
    assert set(cop) == {0, 1, 2} and len(k) == len(pos)


def test_c2_and_d2_copies():
    q = _subunit(a0=10.0, a1=60.0)
    q[:, 0] += 15.0                                 # off the D2 2-folds
    q[:, 2] += 8.0
    for group, cuts in (("C2", [[(1, 70), (76, 150)], [(1, 40), (46, 150)]]),
                        ("D2", [[(1, 70), (76, 150)], [(1, 40), (46, 150)], [(1, 100), (105, 150)],
                                [(1, 20), (25, 150)]])):
        ops = ss.ops_of(group)
        frags, pos, regs, truth = _trace(ops, q, cuts)
        (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym(group, len(ops)))
        assert info["used"], (group, info)
        assert _right(cop, lab, truth) and (lab > 0).all(), group
        assert len(set(cop)) == len(ops)


def test_centre_one_voxel_off():
    # the trace's axes 1.1 A off the box centre (one voxel of a deposited D2 map): the centre is refined from the
    # trace, the mates found again
    q = _subunit(a0=10.0, a1=60.0)
    q[:, 0] += 15.0
    q[:, 2] += 8.0
    ops = ss.ops_of("D2")
    cuts = [[(1, 70), (76, 150)], [(1, 40), (46, 150)], [(1, 100), (105, 150)], [(1, 20), (25, 150)]]
    frags, pos, regs, truth = _trace(ops, q, cuts, shift=(1.1, 0.0, 0.0))
    c, before, after = ss.refine_centre(pos, ops, C0)
    assert np.allclose(c, C0 + [1.1, 0, 0], atol=0.02) and min(after) > 0.95
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym("D2", 4))
    assert info["used"] and abs(info["centre_shift_a"] - 1.1) < 0.02
    assert _right(cop, lab, truth)
    # more than CENTRE_MAX_A off: refused, the junction test as without the group
    frags, pos, regs, truth = _trace(ops, q, cuts, shift=(5.0, 0.0, 0.0))
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym("D2", 4))
    assert not info["used"] and info["why"]
    e2, c2, l2 = tr.place(frags, pos, regs, tr.RegisterParams())
    assert np.array_equal(cop, c2) and np.array_equal(lab, l2) and list(ent) == list(e2)


def test_mirrored_hand():
    # T is not its own mirror image (D T D != T in RELION's frame): a T trace mirrored in z (the map built in its mirror
    # image) is placed with D S D, and refused with S
    ops = ss.ops_of("T")
    assert len(ops) == 12
    q = _subunit(n=110, r=10.0, a0=20.0, a1=70.0) * 0.5 + [18.0, 9.0, 25.0]
    cuts = [[(1, 60), (66, 110)] if k % 2 else [(1, 30), (36, 110)] for k in range(12)]
    frags, pos, regs, truth = _trace(ops, q, cuts)
    D = np.diag([1.0, 1.0, -1.0])
    posm = (pos - C0) @ D + C0
    P = tr.RegisterParams()
    (ent, cop, lab), info = ss.place(frags, posm, regs, P, _sym("T", 12, mirrored=True))
    assert info["used"] and info["mirrored"] and _right(cop, lab, truth)
    (_, _, _), info = ss.place(frags, posm, regs, P, _sym("T", 12, mirrored=False))
    assert not info["used"] and "C-alphas have a copy" in info["why"]


def test_wrong_group_refused():
    # a C3 trace stated as C2 or C4: few C-alphas have a copy under the operators - refused, the junction test exactly
    ops = ss.ops_of("C3")
    q = _subunit()
    cuts = [[(1, 30), (101, 150)], [(1, 150)], [(1, 30), (101, 150)]]
    frags, pos, regs, truth = _trace(ops, q, cuts)
    P = tr.RegisterParams()
    want = tr.place(frags, pos, regs, P)
    for g, n in (("C2", 4), ("C4", 4), ("D3", 6)):
        (ent, cop, lab), info = ss.place(frags, pos, regs, P, _sym(g, n))
        assert not info["used"] and info["mate_share"] < ss.MATE_SHARE_MIN, g
        assert np.array_equal(cop, want[1]) and np.array_equal(lab, want[2]) and list(ent) == list(want[0])


def test_copies_not_a_multiple_of_the_group():
    # copies stated 2 under C3 (or the default 1): the entity stays on the junction test, said per entity
    ops = ss.ops_of("C3")
    q = _subunit()
    cuts = [[(1, 30), (101, 150)], [(1, 150)], [(1, 30), (101, 150)]]
    frags, pos, regs, truth = _trace(ops, q, cuts)
    P = tr.RegisterParams()
    want = tr.place(frags, pos, regs, P)
    for n in (1, 2, 4):
        (ent, cop, lab), info = ss.place(frags, pos, regs, P, _sym("C3", n))
        assert not info["used"] and "not a multiple of 3" in info["entities"]["x"]
        assert np.array_equal(cop, want[1]) and np.array_equal(lab, want[2])
    # two copies of the subunit per operator (6 under C3): two slots
    cuts6 = cuts + [[(1, 150)], [(1, 70), (75, 150)], [(1, 150)]]
    q2 = q.copy()
    ops6 = np.concatenate([ops, ops])
    shifts = [np.zeros(3)] * 3 + [np.array([0.0, 0.0, 400.0])] * 3     # the second ring 400 A up the axis
    pos, frags, regs, truth = [], [], [], []
    k0 = 0
    for k, rngs in enumerate(cuts6):
        for lo, hi in rngs:
            lab_ = np.arange(lo, hi + 1)
            pos.append((q2[lab_] + shifts[k]) @ ops6[k].T + C0)
            frags.append(list(range(k0, k0 + len(lab_))))
            regs.append(dict(score=100.0 - len(regs), margin=20.0, ent="x", path=lab_ - 1))
            truth += [k] * len(lab_)
            k0 += len(lab_)
    pos, truth = np.vstack(pos), np.array(truth)
    (ent, cop, lab), info = ss.place(frags, pos, regs, P, _sym("C3", 6))
    assert info["used"] and info["copies"]["x"]["slots"] == 2 and _right(cop, lab, truth)


def test_unstated_is_the_junction_test():
    # C1 (unstated): exactly structor_trace.place
    ops = ss.ops_of("C3")
    frags, pos, regs, truth = _trace(ops, _subunit(), [[(1, 30), (101, 150)], [(1, 150)], [(1, 30), (101, 150)]])
    P = tr.RegisterParams()
    want = tr.place(frags, pos, regs, P)
    for sym in (None, {}, dict(group="C1", copies={"x": 3})):
        (ent, cop, lab), info = ss.place(frags, pos, regs, P, sym)
        assert not info["used"]
        assert np.array_equal(cop, want[1]) and np.array_equal(lab, want[2]) and list(ent) == list(want[0])


def test_transfer_from_mates():
    # copy 0's 41-60 traced but left unplaced by the register (a fragment of its own, under the margin gate): its
    # residues take labels 41-60 of copy 0 from copy 1's placed mates
    ops = ss.ops_of("C2")
    q = _subunit(a0=10.0, a1=60.0)
    q[:, 0] += 15.0
    cuts = [[(1, 40), (41, 60), (61, 150)], [(1, 150)]]
    frags, pos, regs, truth = _trace(ops, q, cuts, margins={(0, 41): 0.5})
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym("C2", 2))
    assert info["used"] and info["residues_transferred"] == 20
    assert list(lab[frags[1]]) == list(range(41, 61)) and _right(cop, lab, truth)


def _compact(n=60, centre=(12.0, 4.0, 0.0), radius=9.0, seed=1):
    """A random walk of 3.8 A steps inside a sphere: labels 1 - n (row 0 unused)."""
    rng = np.random.default_rng(seed)
    q = np.zeros((n + 1, 3))
    q[1] = centre
    for k in range(2, n + 1):
        while True:
            v = rng.normal(size=3)
            x = q[k - 1] + 3.8 * v / np.linalg.norm(v)
            if np.linalg.norm(x - centre) < radius:
                q[k] = x
                break
    return q


def test_map_check():
    # the gate's map check about the refined centre: a C2 map of Gaussian blobs at the C-alphas holds C2 with its axis
    # one voxel off the box centre (after the centre is refined), and a map of one copy does not
    pytest.importorskip("torch")
    ops = ss.ops_of("C2")
    q = _compact()
    n, apix = 64, 1.0
    c0 = np.full(3, (n // 2) * apix)
    cuts = [[(1, 30), (36, 60)], [(1, 50), (56, 60)]]
    frags, pos, regs, truth = _trace(ops, q, cuts, c=c0, shift=(1.0, 0.0, 0.0))

    def blobs(p):
        z, y, x = np.mgrid[:n, :n, :n].astype(np.float32)
        v = np.zeros((n, n, n), np.float32)
        for a in p:
            v += np.exp(-((x - a[0]) ** 2 + (y - a[1]) ** 2 + (z - a[2]) ** 2) / (2 * 1.5 ** 2))
        return v
    full = np.vstack([q[1:] @ S.T + c0 + [1.0, 0.0, 0.0] for S in ops])
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym("C2", 2, c=c0), vol=blobs(full),
                                     apix=apix)
    assert info["used"] and info["map_cc_min"] > 0.9 and abs(info["centre_shift_a"] - 1.0) < 0.05
    assert _right(cop, lab, truth)
    (_, _, _), info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym("C2", 2, c=c0), vol=blobs(full[:60]),
                               apix=apix)
    assert not info["used"] and "map does not hold" in info["why"]


def test_setting_and_sample_precedence(tmp_path):
    from celeris import sample as sm
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    assert ss.resolve(p, "sample") == dict(group="C1", source="none", note="")
    sm.save(p, dict(name="ring", symmetry="c4"))
    assert ss.resolve(p, "sample")["group"] == "C4" and ss.resolve(p, "sample")["source"] == "sample"
    assert ss.resolve(p, "D2") == dict(group="D2", source="setting", note="")
    assert ss.resolve(p, "C1") == dict(group="C1", source="setting", note="")      # typed C1 wins: no symmetry
    assert ss.check_setting("") == "sample" and ss.check_setting("d7") == "D7" and ss.check_setting("Sample") == "sample"
    with pytest.raises(ValueError):
        ss.check_setting("C4h")
    sm.save(p, dict(name="tube", symmetry="C2", helical_rise_a=4.75, helical_twist_deg=-1.2))
    r = ss.resolve(p, "sample")
    assert r["group"] == "C2" and r.get("helical") and "helical" in r["note"]


def test_settings_field_and_form():
    from celeris import uimeta
    from celeris.structor import StructorSettings
    assert StructorSettings().symmetry == "sample"
    f = uimeta.TYPES["Structor"]["fields"]["symmetry"]
    assert f["choices"][0][0] == "sample" and ["D2", "D2"] in f["choices"]


def test_conflict_gives_way_to_the_higher_margin():
    # C2. H / H' hold 1-30 / 1-24 of copies 0 / 1, G / G' 31-100 / 61-100, R 31-60 of copy 1. W (margin 30) holds
    # 25-60 of copy 1 with a wrong register from 31 on (C-alphas of 101-130): its 25-30 make it a mate of H, so it joins
    # H's subunit before the junction H - G brings in G, G' and R (margins 40, 40, 60), which conflict with W. W gives
    # way (every conflicting member of the other side has a higher margin) and the right copies are joined
    ops = ss.ops_of("C2")
    q = _subunit(a0=10.0, a1=60.0)
    q[:, 0] += 15.0
    parts = [(0, np.arange(1, 31), np.arange(1, 31), 90.0), (1, np.arange(1, 25), np.arange(1, 25), 90.0),
             (0, np.arange(31, 101), np.arange(31, 101), 40.0), (1, np.arange(61, 101), np.arange(61, 101), 40.0),
             (1, np.arange(31, 61), np.arange(31, 61), 60.0),
             (1, np.arange(25, 61), np.r_[np.arange(25, 31), np.arange(101, 131)], 30.0)]
    pos, frags, regs, truth = [], [], [], []
    k0 = 0
    for k, lab, at, mg in parts:
        pos.append(q[at] @ ops[k].T + C0)
        frags.append(list(range(k0, k0 + len(lab))))
        regs.append(dict(score=100.0, margin=mg, ent="x", path=lab - 1))
        truth += [k] * len(lab)
        k0 += len(lab)
    pos = np.vstack(pos)
    F = ss._items(frags, regs, tr.RegisterParams())
    c, _, _ = ss.refine_centre(pos, ops, C0)
    out, st = ss.place_entity(F, pos, ops, C0, 1, tr.RegisterParams())
    cp = dict(out)
    assert st["evicted"] == 1
    assert cp[0] == cp[2] and cp[1] == cp[3] == cp[4] and cp[0] != cp[1] and max(cp[0], cp[1]) < 2
    assert cp[5] >= 2                               # W: a copy of its own beyond the stated ones


# ------------------------------------------------------------------------------------------------- symmetry transfer and entity gating
def _two_entity_c2():
    """C2: X (2 copies stated; copy 0 traced as 1-40 and 44-60, copy 1 as 1-60) and Y (1 copy stated: the junction
    test) whose first three traced C-alphas lie where X copy 0's 41-43 would be (unplaced by Y's register: path -1)."""
    ops = ss.ops_of("C2")
    q = _compact(n=60, centre=(14.0, 4.0, 0.0), radius=9.0, seed=5)
    a = q[1:] @ ops[0].T + C0
    b = q[1:] @ ops[1].T + C0
    y0 = a[40:43] + [0.0, 0.0, 0.3]                                 # 0.3 A off X copy 0's 41-43
    ylin = _line(10, (C0[0] - 40.0, C0[1] + 30.0, C0[2] + 25.0))
    pos = np.vstack([a[:40], a[43:], b, y0, ylin])
    frags = [list(range(0, 40)), list(range(40, 57)), list(range(57, 117)), list(range(117, 130))]
    regs = [dict(score=100.0, margin=30.0, ent="X", path=np.arange(40)),
            dict(score=98.0, margin=30.0, ent="X", path=np.arange(43, 60)),
            dict(score=99.0, margin=30.0, ent="X", path=np.arange(60)),
            dict(score=50.0, margin=20.0, ent="Y", path=np.r_[-1, -1, -1, np.arange(10)])]
    return ops, frags, pos, regs


def _line(n, start, step=(3.8, 0.0, 0.0)):
    return np.asarray(start, float)[None] + np.arange(n)[:, None] * np.asarray(step, float)[None]


def test_transfer_leaves_other_components_fragments_alone():
    # Y is on the junction test (1 copy stated): its register's unplaced first C-alphas stay unplaced, though their
    # C2 images are X's placed residues
    ops, frags, pos, regs = _two_entity_c2()
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(),
                                     dict(group="C2", copies={"X": 2, "Y": 1}, centre=list(C0)))
    assert info["used"] and "junction test" in info["entities"]["Y"]
    assert list(lab[117:120]) == [0, 0, 0] and all(e == "" for e in ent[117:120])
    assert list(ent[120:]) == ["Y"] * 10


def test_entity_gate_mates_of_its_own():
    # an entity's mates are its own C-alphas (or unplaced ones), never another component's nor itself: X off the axis
    # whose C2 image is occupied by Y only, and a fragment on the axis, have no mates
    ops = ss.ops_of("C2")
    x = _line(12, C0 + [12.0, 0.0, -20.0], (0.0, 0.0, 3.8))
    y = x @ ops[1].T - (C0 @ ops[1].T) + C0                       # X's image, traced and placed as Y
    pos = np.vstack([x, y])
    frags = [list(range(12)), list(range(12, 24))]
    regs = [dict(score=90.0, margin=30.0, ent="X", path=np.arange(12)),
            dict(score=80.0, margin=30.0, ent="Y", path=np.arange(12))]
    (_, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), dict(group="C2", copies={"X": 2, "Y": 2},
                                                                              centre=list(C0)))
    assert not info["used"]
    axis = _line(12, C0 + [0.0, 0.0, -20.0], (0.0, 0.0, 3.8))     # on the axis: each C-alpha its own image
    M = ss.mates_of(axis, ops, C0)
    assert (M < 0).all()


def test_centre_found_up_to_its_limit():
    # the trace's 2-fold 2 A off the box centre (images 4 A off at the start) and a small trace (two 4-residue mates
    # 1.1 A off): the centre is refined within CENTRE_MAX_A
    ops = ss.ops_of("C2")
    q = _compact(n=12, centre=(10.0, 3.0, 0.0), radius=6.0, seed=2)
    for n, shift in ((12, (2.0, 0.0, 0.0)), (4, (1.1, 0.0, 0.0)), (12, (0.0, 2.8, 0.0))):
        pos = np.vstack([q[1:n + 1] @ ops[k].T + C0 + shift for k in range(2)])
        c, _, after = ss.refine_centre(pos, ops, C0)
        assert np.allclose(c[:2], (C0 + shift)[:2], atol=0.05) and min(after) == 1.0, (n, shift, c)


def test_eviction_keeps_the_joining_edge():
    # the side whose conflicting members all have lower margins gives them up - never the members the joining
    # relation comes from, nor a whole subunit
    mg = {0: 90.0, 1: 10.0, 2: 80.0, 3: 70.0, 4: 5.0}.__getitem__
    assert ss._evict_side({1}, {2}, 0, 2, 2, 1, mg) == ("a", {1})
    assert ss._evict_side({1}, {2}, 1, 2, 2, 1, mg) is None           # B's edge from the evicted member 1
    assert ss._evict_side({0}, {4}, 0, 3, 1, 2, mg) == ("b", {4})
    assert ss._evict_side({0}, {4}, 0, 4, 1, 2, mg) is None
    assert ss._evict_side({1}, {2}, 0, 2, 1, 1, mg) is None           # (A would be empty)
    assert ss._evict_side({1, 3}, {2}, 0, 2, 3, 1, mg) == ("a", {1, 3})    # 10 and 70 below 80
    assert ss._evict_side({1, 0}, {2}, 3, 2, 3, 1, mg) is None        # 90 is not below 80
    assert ss._evict_side({1, 4}, {2, 3}, 0, 2, 3, 2, mg) == ("a", {1, 4})


def test_transfer_from_extra_slots():
    # mates placed in a subunit beyond the stated copies have an operator too: their unplaced mates take labels
    ops = ss.ops_of("C2")
    q = _subunit(a0=10.0, a1=60.0)
    q[:, 0] += 15.0
    frags, pos, regs, truth = _trace(ops, q, [[(1, 150)], [(1, 150)]])
    far = np.vstack([q[1:61] @ ops[k].T + C0 + [0.0, 0.0, 600.0] for k in range(2)])   # a second ring, far up the axis
    pos = np.vstack([pos, far])
    frags = frags + [list(range(300, 360)), list(range(360, 420))]
    regs = regs + [dict(score=60.0, margin=20.0, ent="x", path=np.arange(60)),
                   dict(score=10.0, margin=0.5, ent="x", path=np.arange(60))]         # under the margin gate
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym("C2", 2))
    assert info["used"] and info["copies"]["x"]["extra_slots"] == 1
    assert list(lab[360:420]) == list(range(1, 61)) and set(cop[360:420]) == {3 - int(cop[300])} - {0, 1} | \
        set(cop[360:420])
    assert cop[360] != cop[300] and cop[360] // 2 == cop[300] // 2 == 1


def test_entity_names_not_strings():
    ops = ss.ops_of("C2")
    q = _subunit(a0=10.0, a1=60.0)
    q[:, 0] += 15.0
    cuts = [[(1, 40), (41, 60), (61, 150)], [(1, 150)]]
    for name in ("7", 7, np.int64(7)):
        frags, pos, regs, truth = _trace(ops, q, cuts, margins={(0, 41): 0.5})
        regs = [dict(r, ent=name) for r in regs]
        (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(),
                                         dict(group="C2", copies={str(name): 2}, centre=list(C0)))
        assert info["used"] and info["residues_transferred"] == 20, name
        assert all(e == name for e in ent[lab > 0])


def test_explicit_setting_on_a_helical_sample(tmp_path):
    from celeris import sample as sm
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    sm.save(p, dict(name="tube", symmetry="C3", helical_rise_a=4.75, helical_twist_deg=-1.2))
    r = ss.resolve(p, "C2")
    assert r["group"] == "C2" and r["source"] == "setting" and not r.get("helical") and not r["note"]
    r = ss.resolve(p, "sample")
    assert r.get("helical") and "helical" in r["note"]


def test_group_spellings():
    from celeris import sample as sm
    assert sm.symmetry_text("c01") == "C1" and sm.symmetry_text("D02") == "D2" and sm.symmetry_text("c4") == "C4"
    for bad in ("C00", "D01", "C0", "D1", "C4h"):
        with pytest.raises(ValueError):
            sm.symmetry_text(bad)
    assert ss.check_setting("C01") == "C1"
    ops, frags, pos, regs = _two_entity_c2()
    want = tr.place(frags, pos, regs, tr.RegisterParams())
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), dict(group="C01", copies={"X": 2}))
    assert info["group"] == "C1" and not info.get("why") and np.array_equal(cop, want[1])


def test_regroup_leaves_symmetric_copies():
    # structor.regroup (copies by continuity on the finished model) leaves the chains of components placed by symmetry
    from celeris import structor as so
    m = _crossed_model(30)
    rows = [dict(chain=str(c), number=int(n), entity="x") for c, n in
            zip(np.asarray(m.chain)[np.asarray(m.name) == "CA"], np.asarray(m.resseq)[np.asarray(m.name) == "CA"])]
    r = dict(refined=m, built=m, trace=None, rows=[dict(x) for x in rows], stats={})
    so.regroup(r)
    assert r["stats"]["residues_regrouped"] == 60
    r = dict(refined=m, built=m, trace=None, rows=[dict(x) for x in rows],
             stats=dict(symmetry=dict(used=True, entities={"x": "C2: 1 x 2 copies"})))
    so.regroup(r)
    assert r["stats"].get("residues_regrouped", 0) == 0 and r["refined"] is m


def _crossed_model(n):
    pos = [_line(n, (0, 0, 0)), _line(n, (n * 3.8, 100, 0)), _line(n, (0, 100, 0)), _line(n, (n * 3.8, 0, 0))]
    num = np.concatenate([np.arange(1, n + 1), np.arange(n + 1, 2 * n + 1)] * 2)
    return tr.backbone([list(range(k * n, (k + 1) * n)) for k in range(4)], np.vstack(pos),
                       np.vstack(pos) + [0.0, 1.0, 0.0], np.vstack(pos) + [0.0, -1.0, 0.0],
                       np.full(4 * n, "GLY", dtype=object), np.repeat(["A", "A", "B", "B"], n).astype(object), num)


# ------------------------------------------------------------------------------------------------- fragments and copies
def _frags_of(parts, ops, c=C0):
    """parts: (operator, labels, positions relative to c before the operator, margin, entity) -> frags, pos, regs."""
    pos, frags, regs = [], [], []
    k0 = 0
    for k, lab, q, mg, e in parts:
        pos.append(np.asarray(q, float) @ ops[k].T + c)
        frags.append(list(range(k0, k0 + len(q))))
        regs.append(dict(score=100.0 - len(regs), margin=mg, ent=e, path=np.asarray(lab) - 1))
        k0 += len(q)
    return frags, np.vstack(pos), regs


def test_centre_judged_on_the_component():
    # a centred C2 component (two 12-residue lines at x = +-15) and unregistered lines elsewhere that would be mates
    # about a centre 3.4 A away: the component's own C-alphas decide the centre
    ops = ss.ops_of("C2")
    z = np.arange(12)[:, None] * 3.8
    x = np.c_[np.full(12, 15.0), np.zeros(12), z]
    u1 = np.c_[np.full(30, 20.0), np.zeros(30), 100.0 + np.arange(30) * 3.8]
    u2 = np.c_[np.full(30, -13.0), np.zeros(30), 100.0 + np.arange(30) * 3.8]
    frags, pos, regs = _frags_of([(0, np.arange(1, 13), x, 30.0, "X"), (1, np.arange(1, 13), x, 30.0, "X"),
                                  (0, np.zeros(30, int), u1, 0.0, "X"), (0, np.zeros(30, int), u2, 0.0, "X")], ops)
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), dict(group="C2", copies={"X": 2},
                                                                                centre=list(C0)))
    assert info["used"] and info["centre_shift_a"] < 0.1


def test_centre_not_fooled_by_a_one_residue_slip():
    # two regular lines (3.8 A steps along x) at y = +-15, C2 about an axis 2.8 A off the box centre: a centre 0.9 A
    # off maps every C-alpha onto its neighbour (a one-residue slip); the register's labels pick the true centre
    ops = ss.ops_of("C2")
    off = np.array([2.8, 0.0, 0.0])
    q = np.c_[np.arange(12) * 3.8 - 20.0, np.full(12, 15.0), np.zeros(12)]
    frags, pos, regs = _frags_of([(0, np.arange(1, 13), q, 30.0, "X"), (1, np.arange(1, 13), q, 30.0, "X")], ops,
                                 c=C0 + off)
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), dict(group="C2", copies={"X": 2},
                                                                                centre=list(C0)))
    assert info["used"] and abs(info["centre_shift_a"] - 2.8) < 0.05
    assert cop[0] != cop[12] and max(cop) < 2
    c, _, _ = ss.refine_centre(pos, ops, C0)                      # (the trace alone, no labels: the 3 A cap is inclusive)
    q3 = _compact(n=12, centre=(10.0, 3.0, 0.0), radius=6.0, seed=2)
    p3 = np.vstack([q3[1:] @ ops[k].T + C0 + [3.0, 0.0, 0.0] for k in range(2)])
    fr = ss.frame(p3, ops, C0)
    assert fr["used"], fr


def test_blocked_eviction_does_not_hide_a_later_relation():
    # A (1-6, margin 60) and B (1-3 + 10-12, margin 10) are mates; C (10-15) and D (13-18) are mates (70, 70). The
    # junction B - D comes first and may not evict B (its own endpoint); A - C may, and must still be tried
    ops = ss.ops_of("C2")
    zz = lambda lab: np.asarray(lab, float)[:, None] * 3.8                     # noqa: E731
    la, lb, lc, ld = np.arange(1, 7), np.r_[1, 2, 3, 10, 11, 12], np.arange(10, 16), np.arange(13, 19)
    parts = [(0, la, np.c_[np.full(6, 20.0), np.zeros(6), zz(la)], 60.0, "x"),
             (0, lb, np.c_[np.full(6, -20.0), np.zeros(6), zz(lb)], 10.0, "x"),
             (0, lc, np.c_[np.full(6, -20.0), np.full(6, 4.0), zz(lc)], 70.0, "x"),
             (0, ld, np.c_[np.full(6, 20.0), np.full(6, -4.0), zz(ld)], 70.0, "x")]
    frags, pos, regs = _frags_of(parts, ops)
    F = ss._items(frags, regs, tr.RegisterParams())
    out, st = ss.place_entity(F, pos, ops, C0, 1, tr.RegisterParams())
    cp = dict(out)
    assert st["evicted"] >= 1 and cp[0] // 2 == cp[2] // 2 == cp[3] // 2 == 0 and cp[1] >= 2


def test_component_gate_ignores_other_components_fragments():
    # X (2 copies stated, one 6-residue fragment); its C2 images are the unplaced start of a Y fragment (path -1):
    # they belong to Y's fragment, so X has no mates of its own and stays on the junction test
    ops = ss.ops_of("C2")
    x = np.c_[np.full(6, 15.0), np.zeros(6), np.arange(6) * 3.8]
    y = np.vstack([x, np.c_[np.full(6, 30.0), np.full(6, 10.0), np.arange(6) * 3.8]])
    frags, pos, regs = _frags_of([(0, np.arange(1, 7), x, 30.0, "X"), (1, np.r_[[0] * 6, np.arange(1, 7)], y, 30.0,
                                                                         "Y")], ops)
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), dict(group="C2", copies={"X": 2, "Y": 1},
                                                                                centre=list(C0)))
    assert not info["used"]


def test_component_keys_of_any_hashable_kind():
    ops = ss.ops_of("C2")
    x = np.c_[np.full(6, 15.0), np.zeros(6), np.arange(6) * 3.8]
    key = (7, 8)
    frags, pos, regs = _frags_of([(0, np.arange(1, 7), x, 30.0, key), (1, np.arange(1, 7), x, 30.0, key)], ops)
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), dict(group="C2", copies={str(key): 2},
                                                                                centre=list(C0)))
    assert info["used"] and all(e == key for e in ent[lab > 0])
    # an entity keyed None is an entity like any other: X's images registered to it are not X's mates
    frags, pos, regs = _frags_of([(0, np.arange(1, 7), x, 30.0, "X"), (1, np.arange(1, 7), x, 30.0, None)], ops)
    (_, _, _), info = ss.place(frags, pos, regs, tr.RegisterParams(), dict(group="C2", copies={"X": 2, "None": 1},
                                                                          centre=list(C0)))
    assert not info["used"]
    # two components whose names read the same: refused (the summary and the chains name them by text)
    frags, pos, regs = _frags_of([(0, np.arange(1, 7), x, 30.0, 7), (1, np.arange(1, 7), x, 30.0, "7")], ops)
    (_, _, _), info = ss.place(frags, pos, regs, tr.RegisterParams(), dict(group="C2", copies={"7": 2},
                                                                          centre=list(C0)))
    assert not info["used"] and "names" in info["why"]


def test_sample_read_keeps_the_valid_symmetry_field(tmp_path):
    import json as js
    from celeris import sample as sm
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    sm.save(p, dict(name="tube", symmetry="C3", helical_rise_a=4.75, helical_twist_deg=-1.2, helical_sym="C2"))
    f = sm._pj(p)
    d = js.load(open(f))
    d["sample"]["helical_sym"] = "D00"                       # a zero-order group has no operators
    js.dump(d, open(f, "w"))
    r = sm.read(p)
    assert r["symmetry"] == "C3" and r["helical_sym"] == ""


# ------------------------------------------------------------------------------------------------- junction rules, round 2
def test_relation_keeps_two_labels_after_shared_ones():
    # (as structor_trace.place) a junction that leaves shared labels out needs two labels left on each side: 1-10 and
    # 9-11 (only 11 left) are not related by a junction; 1-10 and 9-12 are
    ops = ss.ops_of("C2")
    a = np.c_[np.full(10, 15.0), np.zeros(10), np.arange(10) * 3.8]
    for lab_s, n_rel in ((np.arange(9, 12), 0), (np.arange(9, 13), 1)):
        s_ = np.c_[np.full(len(lab_s), 15.3), np.zeros(len(lab_s)), (lab_s - 1) * 3.8]
        frags, pos, regs = _frags_of([(0, np.arange(1, 11), a, 30.0, "x"), (0, lab_s, s_, 20.0, "x")], ops)
        F = ss._items(frags, regs, tr.RegisterParams())
        for x in F:
            x["p"] = pos[x["nodes"]]
        rel = [r for r in ss._relations(F, ops, C0, tr.RegisterParams(), ss.TOL_A) if r[0][0] == 1 and r[3] == 0]
        assert len(rel) == n_rel, (lab_s, rel)


def test_relation_fills_skipped_positions():
    # (as structor_trace.place) a fragment may fill another's skipped positions: 1-8, 10 and 9, 11, 12 of one copy,
    # every pair of sequence neighbours within 3.8 g + copy_slack, are related (and so in one copy); far from it, a
    # C2 pair of 30-70 holds the group
    ops = ss.ops_of("C2")
    z = lambda lab: (np.asarray(lab, float) - 1)[:, None] * 3.8                  # noqa: E731
    la, lb, lr = np.r_[np.arange(1, 9), 10], np.array([9, 11, 12]), np.arange(30, 71)
    pa = np.c_[np.full(9, 15.0), np.zeros(9), z(la)]
    pb = np.c_[np.full(3, 15.0), np.full(3, 0.4), z(lb)]
    pr = np.c_[np.full(41, 15.0), np.zeros(41), 300.0 + z(lr)]
    frags, pos, regs = _frags_of([(0, lr, pr, 50.0, "x"), (1, lr, pr, 50.0, "x"), (0, la, pa, 30.0, "x"),
                                  (0, lb, pb, 20.0, "x")], ops)
    (ent, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym("C2", 2))
    assert info["used"] and cop[frags[2][0]] == cop[frags[3][0]] and (lab[frags[3]] > 0).all()


def test_junction_cap_keeps_the_best_follower_in_either_order():
    ops = ss.ops_of("C2")
    a = _line(6, (20.0, 0.0, -5 * 3.8), (0.0, 0.0, 3.8))
    b = _line(6, (20.0, 0.0, 3.8), (0.0, 0.0, 3.8))
    r = np.sqrt(5.5 ** 2 - 3.8 ** 2)
    decoys = [b + d for d in ([r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0])]
    parts = [(k, np.arange(1, 7), a, 30.0, "x") for k in range(2)]
    parts += [(k, np.arange(7, 13), q, 30.0, "x") for q in [*decoys, b] for k in range(2)]
    frags, pos, regs = _frags_of(parts, ops)
    for order in (list(range(12)), list(reversed(range(12)))):
        (_, cop, lab), info = ss.place([frags[i] for i in order], pos, [regs[i] for i in order],
                                      tr.RegisterParams(), _sym("C2", 10))
        assert info["used"] and (lab > 0).all()
        assert cop[frags[0][0]] == cop[frags[10][0]] and cop[frags[1][0]] == cop[frags[11][0]]
        assert len(set(cop)) == 10


@pytest.mark.parametrize("shared_z, join", [(9.8, False), (-7.6, True)])
def test_overlap_junction_checks_the_retained_residues(shared_z, join):
    ops = ss.ops_of("C2")
    a = _line(6, (15.0, 0.0, -5 * 3.8), (0.0, 0.0, 3.8))
    b = _line(6, (15.0, 0.0, shared_z), (0.0, 0.0, -3.8))
    parts = [(k, labels, p, margin, "x") for k in range(2) for labels, p, margin in
             [(np.arange(1, 7), a, 20.0), (np.arange(6, 12), b, 40.0)]]
    frags, pos, regs = _frags_of(parts, ops)
    (_, cop, lab), info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym("C2", 2))
    assert info["used"]
    for first, second in zip(frags[::2], frags[1::2]):
        assert bool(cop[first[0]] == cop[second[0]]) == join
        assert lab[first[-1]] == (0 if join else 6) and lab[second[0]] == 6


def test_frame_keeps_the_centred_map_when_the_trace_fit_fails_the_gate():
    ops = ss.ops_of("C2")
    n = 64
    c0 = np.full(3, n // 2, float)
    a = _line(4, (12.0, 0.0, -20.0), (0.0, 0.0, 3.8))
    b = _line(28, (16.0, 0.0, 5.0), (0.0, 0.0, 3.8))
    pos = np.vstack([a @ S.T + c0 + [0.2, 0, 0] for S in ops] +
                    [b @ S.T + c0 + [41 / 35, 0, 0] for S in ops])
    # The unregistered lines pull the fit 1.05 A off. The centred density has a 6.4 A repeat along x.
    nodes = np.r_[0:10, 36:38]
    z, y, x = np.indices((n, n, n), dtype=np.float32) - n // 2
    vol = (1 + np.cos(2 * np.pi * x / 6.4)) * np.exp(-(x * x + y * y + z * z) / (2 * 12 ** 2))
    fitted, before, after = ss.refine_centre(pos, ops, c0, sel=nodes)
    assert fitted[0] - c0[0] == pytest.approx(1.05, abs=0.01) and min(after) > min(before)
    out = ss.frame(pos, ops, c0, nodes=nodes, vol=vol)
    assert out["used"] and out["centre"] == list(c0) and out["map_cc_min"] > 0.95, out


def test_frame_checks_an_explicit_off_grid_centre():
    ops = ss.ops_of("C2")
    n, apix = 32, 1.5
    c = np.array([27.0, 19.5, 24.0])
    q = _line(6, (10.5, 0.0, -9.5), (0.0, 0.0, 3.8))
    pos = np.vstack([q @ S.T + c for S in ops])
    grid = np.indices((n, n, n), dtype=np.float32)[::-1] * apix
    vol = sum(np.exp(-((grid - p[:, None, None, None]) ** 2).sum(0) / (2 * 1.5 ** 2)) for p in pos)
    out = ss.frame(pos, ops, c, vol=vol, apix=apix)
    assert out["used"] and out["centre_shift_a"] == 0.0 and out["map_cc_min"] > 0.95, out


@pytest.mark.parametrize("previous_transfer", [False, True])
def test_transfer_requires_three_available_labels(previous_transfer):
    ops = ss.ops_of("C2")
    source = _line(5, (15.0, 0.0, 0.0)) + C0
    target = ss.sym_image(source, ops[1], C0)
    if previous_transfer:
        pos = np.vstack([source, target[:3], target[2:]])
        frags = [list(range(5, 11))]
        labels = np.r_[np.arange(1, 6), np.zeros(6, int)]
        expected = [1, 2, 3, 0, 0, 0]
    else:
        pos = np.vstack([source, target[2:], target[[2, 4]] + [0, 0, 0.2]])
        frags = [list(range(5, 8))]
        labels = np.r_[np.arange(1, 6), 0, 0, 0, 3, 5]
        expected = [0, 0, 0, 3, 5]
    ent = np.where(labels > 0, "x", "").astype(object)
    cop = np.r_[np.zeros(5, int), np.where(labels[5:] > 0, 1, -1)]
    _, _, lab, added = ss.transfer(frags, pos, ent, cop, labels, ops, C0, ["x"])
    assert list(lab[5:]) == expected and added == (3 if previous_transfer else 0)


def test_symmetry_log_describes_the_lowest_operator_mate_share():
    ops = ss.ops_of("C4")
    q = _subunit()
    frags, pos, regs, _ = _trace(ops, q, [[(1, 6)], [(1, 6)], [(1, 6)], []])
    messages = []
    _, info = ss.place(frags, pos, regs, tr.RegisterParams(), _sym("C4", 4), log=messages.append)
    assert info["used"] and info["mate_share"] == pytest.approx(2 / 3, abs=0.001)
    assert "lowest share of C-alphas with a mate across operators was 67 %" in messages[-1]


def test_structor_settings_keep_positional_mpnn():
    from celeris.structor import StructorSettings

    settings = StructorSettings("sample", "", True)
    assert settings.mpnn is True
    assert settings.symmetry == "sample"
