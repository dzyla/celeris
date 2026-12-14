# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sequence-aware fragment placement (fragassign.py, fragfit order "assign"), with known answers:

    - registration: a four-helix bundle with side chains, placed on its own copy and on a copy of the same fold with
      another sequence (and turned 180 deg about the bundle axis: the same backbone in another register) - the
      registration z is high at the right copy, near zero at the others;
    - assignment: two subunits of one fold and different sequences in one map, each fragment able to fit both sites by
      shape - order assign puts each on its own copy;
    - connectivity: two fragments of one chain whose candidates include a placement out of link reach - the choice
      keeps the pair that can be joined (the greedy fallback keeps the constraints, not always the optimum); a fragment
      between them; copies paired by a matching (2 and 3 copies);
    - confidence: a paralog swap that the sum of scores prefers is undone by the drop test.

    pytest -q tests/test_fragassign.py
"""
import numpy as np
import pytest
import torch

from celeris import fragassign as fa
from celeris import fragfit as ff
from celeris import fragments as fg
from celeris import modelfit as mf
from celeris import modelval as mv

N, APIX, RES = 112, 1.2, 3.0
LETTERS = "ACDEFGHIKLMNPQRSTVWY"


def _rot(deg, axis):
    a = np.radians(deg)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _bundle(seq, chain="A", n_helix=4, per=22, start=1, wobble=0.0, seed=0):
    """An ideal four-helix bundle (antiparallel helices on a 10 A square, 100 deg and 1.5 A per residue) with side
    chains: CB on the ideal position, then fragassign.SIDE_ATOMS[residue] atoms stepping outward from the helix axis;
    wobble (deg): each side chain turned by a random angle up to this about the helix axis direction (another
    "rotamer" than the fragment's)."""
    rng = np.random.default_rng(seed)
    xyz, el, nm, rn, rs = [], [], [], [], []
    k = 0
    for h in range(n_helix):
        cx, cy = ((-5, -5), (5, -5), (5, 5), (-5, 5))[h]
        sgn = 1 if h % 2 == 0 else -1
        for i in range(per):
            t = np.radians(100.0 * i + 37 * h)
            z = sgn * (1.5 * i - 1.5 * per / 2)
            def at(dt, dz, r):
                return np.array([cx + r * np.cos(t + dt), cy + r * np.sin(t + dt), z + sgn * dz])
            n_, ca, c_ = at(-0.45, -0.55, 1.55), at(0.0, 0.0, 2.3), at(0.45, 0.55, 1.65)
            o_ = c_ + np.array([0, 0, sgn * 1.23])
            b, c = ca - n_, c_ - ca
            cb = -0.58273431 * np.cross(b, c) + 0.56802827 * b - 0.54067466 * c + ca
            ph = np.radians(rng.uniform(-wobble, wobble)) if wobble else 0.0
            out = np.array([np.cos(t + ph), np.sin(t + ph), 0.3 * np.sin(ph)])
            out /= np.linalg.norm(out)
            letter = seq[k]
            rname = fg.THREE[letter]
            atoms = [("N", "N", n_), ("CA", "C", ca), ("C", "C", c_), ("O", "O", o_)]
            if letter != "G":
                atoms.append(("CB", "C", cb))
            for j in range(fa.SIDE_ATOMS[letter]):
                p = cb + out * 1.45 * (1 + j // 2) + np.array([0, 0, 0.9 * (j % 2) - 0.45])
                atoms.append((f"X{j}", "C", p))
            for a_, e_, p in atoms:
                xyz.append(p)
                el.append(e_)
                nm.append(a_)
                rn.append(rname)
                rs.append(str(start + k))
            k += 1
    n = len(xyz)
    return mv.Model(xyz=np.array(xyz), element=np.array(el), b=np.full(n, 20.0, np.float32),
                    occ=np.ones(n, np.float32), name=np.array(nm), resname=np.array(rn), chain=np.array([chain] * n),
                    resseq=np.array(rs), het=np.zeros(n, bool))


def _seq(seed, n):
    return "".join(np.random.default_rng(seed).choice(list(LETTERS), n))


@pytest.fixture(scope="module")
def paralogs():
    """Two subunits of one fold (four-helix bundles) with different sequences at two sites of one map at 3 A."""
    sa, sb = _seq(1, 88), _seq(2, 88)
    A, B = _bundle(sa, "A"), _bundle(sb, "B")
    ctr = (N // 2) * APIX
    Ra, Rb = _rot(20, (1, 0.2, 0)), _rot(-50, (0.3, 1, 0.1))
    A_t = mv.moved(A, Ra, np.array([ctr - 17.0, ctr + 3, ctr]) - Ra @ A.xyz.mean(0))
    B_t = mv.moved(B, Rb, np.array([ctr + 17.0, ctr - 2, ctr + 2]) - Rb @ B.xyz.mean(0))
    truth = mf._concat([A_t, B_t])
    v = mf.lowpass(mv.model_map(truth, N, APIX), APIX, RES)
    g = torch.Generator(device=v.device).manual_seed(3)
    vol = (v + 0.25 * v.std() * torch.randn(v.shape, generator=g, device=v.device)).cpu().numpy()
    frags = []
    for k, (m, key) in enumerate(((A, "A/1"), (B, "B/1"))):
        R = mf.quat_to_matrix(torch.as_tensor(np.random.default_rng(10 + k).normal(size=(1, 4)))).numpy()[0]
        frags.append(dict(key=key, name=key, comp=k, copies=1, n_res=88, model=mv.moved(m, R, np.array([3.0, -2, 1]))))
    return dict(vol=vol, truth=truth, frags=frags, A=A_t, B=B_t, axis_a=Ra @ np.array([0.0, 0.0, 1.0]))


@pytest.fixture(scope="module")
def blurred():
    """A less flattering case than `paralogs`: the map's side chains turned by up to 60 deg against the fragments'
    (another rotamer), B 60, 3.6 A, noise 0.6 sd; the fragment then placed 1.5 A and 4 deg off its copy."""
    sa, sb = _seq(1, 88), _seq(2, 88)
    A_m, B_m = _bundle(sa, "A", wobble=60, seed=4), _bundle(sb, "B", wobble=60, seed=5)
    ctr = (N // 2) * APIX
    Ra, Rb = _rot(20, (1, 0.2, 0)), _rot(-50, (0.3, 1, 0.1))
    A_t = mv.moved(A_m, Ra, np.array([ctr - 17.0, ctr + 3, ctr]) - Ra @ A_m.xyz.mean(0))
    B_t = mv.moved(B_m, Rb, np.array([ctr + 17.0, ctr - 2, ctr + 2]) - Rb @ B_m.xyz.mean(0))
    truth = mf._concat([A_t, B_t])
    truth.b[:] = 60.0
    v = mf.lowpass(mv.model_map(truth, N, APIX), APIX, 3.6).cpu()
    g = torch.Generator().manual_seed(7)                                       # (the same noise on any device)
    vol = (v + 0.6 * v.std() * torch.randn(v.shape, generator=g)).numpy()
    frag = dict(key="A/1", name="A/1", comp=0, copies=1, n_res=88, model=_bundle(sa, "A"))
    return dict(vol=vol, frags=[frag], A=A_t, B=B_t, axis_a=Ra @ np.array([0.0, 0.0, 1.0]),
                axis_b=Rb @ np.array([0.0, 0.0, 1.0]))


def _pose_on(f, target):
    """The fragment's (R, T) superposed onto a placed copy (C-alphas in residue order; A about the centre voxel)."""
    from celeris.modelmorph import kabsch
    tca = target.xyz[np.asarray(target.name) == "CA"] - (N // 2) * APIX
    R, t = kabsch(f["ca"], tca)
    return R, t


def _rmsd(p, target):
    tca = target.xyz[np.asarray(target.name) == "CA"] - (N // 2) * APIX
    return float(np.sqrt(((p["ca"] - tca) ** 2).sum(1).mean()))


def test_registration_tells_the_copy_and_register(paralogs):
    frs = ff.prepare(paralogs["frags"])
    tg = ff.Target(paralogs["vol"], APIX, RES)
    fA = frs[0]
    assert fa.measurable(tg, fA)
    z = {}
    turn = _rot(180, paralogs["axis_a"])                # the bundle's own pseudo-symmetry: another register
    for name, target, extra in (("right", paralogs["A"], np.eye(3)), ("other copy", paralogs["B"], np.eye(3)),
                                ("turned", paralogs["A"], turn)):
        R, T = _pose_on(fA, target)
        R = extra @ R                                   # (about the placed centroid)
        c = dict(R=R, T=T, z=8.0, cc=0.5, flipped=False, ca=mf.placed(fA["ca"], R, T))
        z[name] = fa.registration(tg, fA, c)["z_reg"]
    assert z["right"] > 4.0, z
    assert z["right"] - z["other copy"] > 3.0 and z["right"] - z["turned"] > 3.0, z
    assert abs(z["other copy"]) < 2.5, z


def test_registration_off_its_pose_and_rotamers(blurred):
    """The registration of a fragment 1.5 A / 4 deg off its copy in a 3.6 A map whose side chains point elsewhere:
    still above every wrong placement (the other copy, both turned 180 deg about their axes), none of which reads as
    registered against the null (measured: right 5.6, wrong -2.6 to 1.0)."""
    frs = ff.prepare(blurred["frags"])
    tg = ff.Target(blurred["vol"], APIX, 3.6)
    f = frs[0]
    z = {}
    for name, target, axis, turn in (("right", blurred["A"], blurred["axis_a"], 0), ("turned", blurred["A"],
                                     blurred["axis_a"], 180), ("other", blurred["B"], blurred["axis_b"], 0),
                                     ("other turned", blurred["B"], blurred["axis_b"], 180)):
        R, T = _pose_on(f, target)
        R = _rot(turn, axis) @ R
        if name == "right":                                                   # off by 1.5 A and 4 deg
            R, T = _rot(4, (0.3, 0.8, 0.5)) @ R, T + np.array([1.2, -0.6, 0.6])
        c = dict(R=R, T=T, z=8.0, cc=0.5, flipped=False, ca=mf.placed(f["ca"], R, T))
        z[name] = fa.registration(tg, f, c, q=False)["z_reg"]
    wrong = [z[k] for k in ("turned", "other", "other turned")]
    assert z["right"] > 2.0 and z["right"] > max(wrong) + 1.5, z
    assert max(wrong) < 2.0, z                                                # none reads as registered


def test_assign_puts_each_paralog_on_its_own_copy(paralogs):
    r = ff.place_fragments(paralogs["frags"], paralogs["vol"], APIX, RES, order="assign", check_hand=False, hand=False,
                           search_res_a=5.0, log=lambda *a: None)
    got = {p["key"]: p for p in r["placements"]}
    assert set(got) == {"A/1", "B/1"}, [(p["key"], p["z"]) for p in r["placements"]]
    assert _rmsd(got["A/1"], paralogs["A"]) < 2.0 and _rmsd(got["B/1"], paralogs["B"]) < 2.0
    assert got["A/1"]["z_reg"] > 3.0 and r["assignment"]["candidates"] >= 2
    # every registered candidate is reported (calibration), the wrong copies among them scoring lower
    regs = [x for x in r["registered"] if x["key"] == "A/1"]
    right = [x["z_reg"] for x in regs if np.linalg.norm(np.mean(x["ca_hi"], 0) - np.mean(got["A/1"]["ca"], 0)) < 3]
    wrong = [x["z_reg"] for x in regs if np.linalg.norm(np.mean(x["ca_hi"], 0) - np.mean(got["A/1"]["ca"], 0)) > 10]
    assert right and wrong and min(right) > max(wrong) + 2


LINE = np.c_[np.arange(10) * 3.8, np.zeros(10), np.zeros(10)]


def test_registration_overrules_a_stronger_wrong_copy(paralogs):
    """Only subunit A has a fragment; its search ranks the other subunit's copy (same fold, another sequence) first.
    The best-first choice (Pool.top: pursuit, joint) takes it; the assignment takes A's own copy, by registration."""
    frs = ff.prepare(paralogs["frags"][:1])
    f = frs[0]
    tg = ff.Target(paralogs["vol"], APIX, RES)
    cands = []
    for target, cc in ((paralogs["B"], 0.9), (paralogs["A"], 0.6)):        # z 9 at the wrong copy, 6 at the right one
        R, T = _pose_on(f, target)
        cands.append(ff._cand(f, R, T, cc, 0.0, 0.1, False, "search"))
    found = {0: dict(med=0.0, sig=0.1, cands=cands)}
    best, _gap = ff.Pool(tg, frs, False, found).top(0)
    assert _rmsd(best, paralogs["B"]) < 1.0                                # shape alone: the wrong copy
    pool = ff.Pool(tg, frs, False, {0: dict(med=0.0, sig=0.1, cands=[dict(c) for c in cands])})
    st = fa.assign(pool, frs, ff.Z_MIN, ff.GAP_MIN, log=lambda *a: None)
    assert len(pool.accepted) == 1 and _rmsd(pool.accepted[0], paralogs["A"]) < 1.5, st
    assert pool.accepted[0]["z_reg"] > 4.0 and st["candidates"] == 2            # both eligible: the score decides


def test_shape_ambiguity_needs_registration(paralogs):
    """Other sites of the fragment within AMBIG_DZ of a candidate's z (ambiguous by shape): it stands only with a
    registration z of REG_AMBIG. The map has two sites; a candidate turned on its own site is no other site."""
    frs = ff.prepare(paralogs["frags"][:1])
    f = frs[0]
    tg = ff.Target(paralogs["vol"], APIX, RES)
    turn = _rot(180, paralogs["axis_a"])
    cands = []
    for target, extra, z in ((paralogs["A"], np.eye(3), 8.0), (paralogs["B"], np.eye(3), 7.6),
                             (paralogs["A"], turn, 7.4)):
        R, T = _pose_on(f, target)
        c = ff._cand(f, extra @ R, T, 0.5, 0.0, 1.0, False, "search")
        c["z"] = z
        c["reg"] = dict(z_reg=0.5, backbone=1.0, R_hi=c["R"], T_hi=c["T"], ca_hi=c["ca"])   # (taken as given)
        cands.append(c)
    assert fa.rivals_within(tg, f, cands[0], cands, fa.AMBIG_DZ) == 1
    assert fa.eligible(tg, f, cands[0], 5.0, cands)                             # one near site < AMBIG_N 2
    old = fa.AMBIG_N, fa.REG_AMBIG
    try:
        fa.AMBIG_N, fa.REG_AMBIG = 1, 2.0                                      # the rule on (off by default)
        assert not fa.eligible(tg, f, cands[0], 5.0, cands) and cands[0].get("ambiguous")
        cands[0]["reg"]["z_reg"] = 2.5
        assert fa.eligible(tg, f, cands[0], 5.0, cands)
    finally:
        fa.AMBIG_N, fa.REG_AMBIG = old


def _cand(shift, z, ca=LINE):
    shift = np.asarray(shift, float)
    return dict(R=np.eye(3), T=shift, ca=ca + shift, z=z, cc=0.5, flipped=False)


def test_connectivity_keeps_joinable_pairs():
    """Fragment a (residues 1-10) and b (14-23) of one chain: a's best candidate lies 60 A from both of b's, its second
    one next to b's second. With the link, the joinable pair (the larger total). The greedy fallback keeps the
    constraints but not the optimum: here it takes a's best alone (9 of the optimum's 13)."""
    frs = [dict(idx=0, comp=0, copies=1, ca=LINE, ca_num=np.arange(1, 11), key="a"),
           dict(idx=1, comp=0, copies=1, ca=LINE, ca_num=np.arange(14, 24), key="b")]
    a_far = _cand([0, 60, 0], 9.0)
    a_near = _cand([0, 0, 0], 7.0)
    b_1 = _cand([0, -60, 0], 8.5)                         # far from both a's
    b_2 = _cand([48.0, 0, 0], 6.0)                        # starts 13.8 A after a_near's end: 4 bonds reach 25.2 A
    cands = [(0, a_far), (0, a_near), (1, b_1), (1, b_2)]
    S = np.array([c["z"] for _, c in cands])
    pairs, links = fa.link_constraints(frs, cands)
    assert {(i, j) for i, j, _ in pairs} == {(0, 2), (0, 3), (1, 2)} and not links
    assert sorted(fa.solve(frs, cands, S, {0: 1, 1: 1})) == [1, 3]        # 7 + 6 over 9 or 8.5 alone
    ch = fa.Choice(frs, cands, S, {0: 1, 1: 1})
    greedy = ch._greedy(set())
    assert ch.feasible(greedy) and sorted(greedy) == [0] and S[greedy].sum() < 13


def test_a_fragment_between_joins_the_pair():
    """a (1-10), m (21-30), c (41-50) of one chain on a line: a's end and c's start are farther apart than the 30
    residues between them reach (137 vs 127.8 A), but a - m and m - c are each within reach. The pair stands only with
    m placed: the solver places all three, and with m forbidden only one of a and c."""
    L10 = np.c_[np.arange(10) * 3.8, np.zeros(10), np.zeros(10)]
    frs = [dict(idx=0, comp=0, copies=1, ca=L10, ca_num=np.arange(1, 11), key="a"),
           dict(idx=1, comp=0, copies=1, ca=L10, ca_num=np.arange(21, 31), key="m"),
           dict(idx=2, comp=0, copies=1, ca=L10, ca_num=np.arange(41, 51), key="c")]
    cands = [(0, _cand([0, 0, 0], 8.0)), (1, _cand([34.2 + 51.0, 0, 0], 5.5)),
             (2, _cand([2 * (34.2 + 51.0), 0, 0], 8.0))]
    pairs, _ = fa.link_constraints(frs, cands)
    assert [(i, j, btw) for i, j, btw in pairs] == [(0, 2, [1])]
    W = np.array([3.0, 0.5, 3.0])
    assert sorted(fa.solve(frs, cands, W, {0: 1, 1: 1, 2: 1})) == [0, 1, 2]
    assert len(fa.solve(frs, cands, W, {0: 1, 1: 1, 2: 1}, forbid={1})) == 1


def test_connectivity_of_copies():
    """Two copies of a chain a (1-10) - b (14-23): a placement of a next to no copy of b stands only while b is not
    placed in all its copies."""
    frs = [dict(idx=0, comp=0, copies=2, ca=LINE, ca_num=np.arange(1, 11), key="a"),
           dict(idx=1, comp=0, copies=2, ca=LINE, ca_num=np.arange(14, 24), key="b")]
    cands = [(0, _cand([0, 0, 0], 9.0)), (0, _cand([0, 80, 0], 9.0)),          # a: one next to b's first copy
             (1, _cand([48.0, 0, 0], 8.0)), (1, _cand([48.0, -60, 0], 9.5))]   # b: both copies
    pairs, links = fa.link_constraints(frs, cands)
    assert not pairs and [L["near"] for L in links] == [[(0, 2)]]
    S = np.array([c["z"] for _, c in cands])
    assert sorted(fa.solve(frs, cands, S, {0: 2, 1: 2})) == [0, 2, 3]       # not all four: a's far copy unlinked
    assert sorted(fa.solve(frs, cands[:3], S[:3], {0: 2, 1: 2})) == [0, 1, 2]   # b not complete: a's far copy stands


def test_three_copies_need_a_matching():
    """Three copies of a - b: a0 and a1 reach only b0, a2 reaches b1 and b2. All six admit no pairing of the copies
    (a0 and a1 cannot both lean on b0): the choice leaves one of a0 / a1 out."""
    frs = [dict(idx=0, comp=0, copies=3, ca=LINE, ca_num=np.arange(1, 11), key="a"),
           dict(idx=1, comp=0, copies=3, ca=LINE, ca_num=np.arange(14, 24), key="b")]
    cands = [(0, _cand([0, 0, 0], 8.0)), (0, _cand([0, 0, 12.0], 8.0)), (0, _cand([0, 200, 0], 8.0)),
             (1, _cand([48.0, 0, 6.0], 8.0)), (1, _cand([48.0, 200, 0], 8.0)), (1, _cand([48.0, 200, 12.0], 8.0))]
    _p, links = fa.link_constraints(frs, cands)
    assert sorted(links[0]["near"]) == [(0, 3), (1, 3), (2, 4), (2, 5)]
    ch = fa.Choice(frs, cands, np.full(6, 8.0), {0: 3, 1: 3})
    assert not ch.feasible(range(6))
    got = sorted(fa.solve(frs, cands, np.full(6, 8.0), {0: 3, 1: 3}))
    assert len(got) == 5 and ch.feasible(got)
    assert ch.feasible(ch._greedy(set())) and len(ch._greedy(set())) == 5


def test_a_swap_is_not_confident():
    """Fragment F1 has its right site X (8) and a weaker site Y (6.5); F2, of another component, has only a wrong
    candidate at X (6.8). The sum over S - z_min prefers the swap {F1@Y, F2@X} (3.3) to {F1@X} (3); forbidding either pick
    of the swap moves the other at a small loss, so the confidence test forbids the weaker and keeps F1 on X."""
    frs = [dict(idx=0, comp=0, copies=1, ca=LINE, ca_num=np.arange(1, 11), key="F1"),
           dict(idx=1, comp=1, copies=1, ca=LINE, ca_num=np.arange(1, 11), key="F2")]
    X, Y = _cand([0, 0, 0], 8.0), _cand([0, 40, 0], 6.5)
    cands = [(0, X), (0, Y), (1, _cand([0.5, 0, 0], 6.8))]
    S = np.array([c["z"] for _, c in cands])
    W = S - 5.0 + fa.W_EPS
    ch = fa.Choice(frs, cands, W, {0: 1, 1: 1})
    assert sorted(ch.solve()[0]) == [1, 2]                                    # the objective alone: the swap
    chosen, drops, forbid = fa.confident(ch, 1.0)
    assert chosen == [0] and drops[0] >= 1.0 and forbid == {1}
    # a lone placement needs no drop beyond its own threshold
    lone = fa.Choice(frs[:1], [(0, _cand([0, 0, 0], 5.2))], np.array([0.2]), {0: 1})
    assert fa.confident(lone, 1.0)[0] == [0]


def test_a_contested_site_places_neither_and_a_chain_stays():
    """F1 (8) and F2 (7.5) both fit only site X: the choice is ambiguous within gap_min, so neither is placed (not the
    weaker one). A chain a - m - c whose ends join only through m: m's own drop is small, but forbidding it brings no
    other candidate in, so the chain stays."""
    frs = [dict(idx=0, comp=0, copies=1, ca=LINE, ca_num=np.arange(1, 11), key="F1"),
           dict(idx=1, comp=1, copies=1, ca=LINE, ca_num=np.arange(1, 11), key="F2")]
    cands = [(0, _cand([0, 0, 0], 8.0)), (1, _cand([0.5, 0, 0], 7.5))]
    ch = fa.Choice(frs, cands, np.array([8.0, 7.5]) - 5.0, {0: 1, 1: 1})
    chosen, _d, forbid = fa.confident(ch, 1.0)
    assert chosen == [] and forbid == {0, 1}
    L10 = np.c_[np.arange(10) * 3.8, np.zeros(10), np.zeros(10)]
    frs = [dict(idx=0, comp=0, copies=1, ca=L10, ca_num=np.arange(1, 11), key="a"),
           dict(idx=1, comp=0, copies=1, ca=L10, ca_num=np.arange(21, 31), key="m"),
           dict(idx=2, comp=0, copies=1, ca=L10, ca_num=np.arange(41, 51), key="c")]
    cands = [(0, _cand([0, 0, 0], 10.0)), (1, _cand([34.2 + 51.0, 0, 0], 5.3)),
             (2, _cand([2 * (34.2 + 51.0), 0, 0], 5.5))]
    ch = fa.Choice(frs, cands, np.array([10.0, 5.3, 5.5]) - 5.0, {0: 1, 1: 1, 2: 1})
    assert sorted(fa.confident(ch, 1.0)[0]) == [0, 1, 2]


def test_overlapping_candidates_exclude_each_other():
    frs = [dict(idx=0, comp=0, copies=1, ca=LINE, ca_num=np.arange(1, 11), key="a"),
           dict(idx=1, comp=1, copies=1, ca=LINE, ca_num=np.arange(1, 11), key="b")]
    cands = [(0, _cand([0, 0, 0], 9.0)), (1, _cand([0.5, 0, 0], 8.0)), (1, _cand([0, 30, 0], 5.0))]
    assert fa.overlap_pairs(cands) == [(0, 1)]
    assert sorted(fa.solve(frs, cands, np.array([9.0, 8.0, 5.0]), {0: 1, 1: 1})) == [0, 2]
