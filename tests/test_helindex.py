# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Indexing of helical power spectra (helindex.py) on synthetic filament segments: helices of Gaussian blobs projected
at random azimuths and shifts along the axis, their power spectra summed as helspectra does (axis vertical, 2x
padded). The observed layer lines carry the right Bessel-order ranges, the truth is among the first candidates (a
C1 helix with a meridional reflection, a C3 helix), the coarse operators of TMV's symmetry are the ones listed in the
docs, and the HelicalSearch side (coarse operator's fine candidates, then_refine's plan) picks the truth.

    pytest -q tests/test_helindex.py        (CPU, ~1 min)
"""
import math
import os

import numpy as np
import pytest

from celeris import helindex as hi


def _segments(rise, twist, cn, units, n_seg, box, apix, sigma_a, noise, seed=0):
    """(n_seg, box, box) projections, axis along the rows (vertical)."""
    rng = np.random.default_rng(seed)
    c = (np.arange(box) - box // 2) * apix
    L = box * apix
    ks = np.arange(-int(L / rise) - 4, int(L / rise) + 5)
    out = np.zeros((n_seg, box, box))
    for s in range(n_seg):
        phi0, z0 = rng.uniform(0, 360), rng.uniform(0, rise)
        xs, zs = [], []
        for j in range(cn):
            for (r, ph, zz) in units:
                ang = np.radians(phi0 + ph + ks * twist + 360.0 * j / cn)
                xs.append(r * np.cos(ang))
                zs.append(zz + z0 + ks * rise)
        x, z = np.concatenate(xs), np.concatenate(zs)
        keep = np.abs(z) < L / 2 + 4 * sigma_a
        gx = np.exp(-0.5 * ((c[None, :] - x[keep, None]) / sigma_a) ** 2)
        gz = np.exp(-0.5 * ((c[None, :] - z[keep, None]) / sigma_a) ** 2)
        out[s] = gz.T @ gx + noise * rng.standard_normal((box, box))
    return out


def _sum_ps(imgs, apix, pad=2):
    n, b, _ = imgs.shape
    P = pad * b
    r = np.hypot(*np.meshgrid(np.arange(b) - b // 2, np.arange(b) - b // 2))
    win = np.clip((0.48 * b - r) / (0.05 * b), 0, 1)
    acc = np.zeros((P, P))
    o = P // 2 - b // 2
    for im in imgs:
        big = np.zeros((P, P))
        big[o:o + b, o:o + b] = (im - im.mean()) * win
        acc += np.abs(np.fft.fftshift(np.fft.fft2(big))) ** 2
    return np.log10(np.maximum(acc / n, 1e-30)), 1.0 / (P * apix)


def _index(rise, twist, cn, units, box, apix, radius, n_seg=60, rise_range=(1.0, 30.0), point_group=None):
    lg, dk = _sum_ps(_segments(rise, twist, cn, units, n_seg, box, apix, 3.0, 1.0), apix)
    lines = hi.observed_lines(lg, dk, radius)
    s = hi.IndexSettings(rise_min_a=rise_range[0], rise_max_a=rise_range[1], point_group=point_group or f"C{cn}")
    return lines, hi.index_lines(lines, dk, s, res_a=8.0, radius_a=radius)


def _rank(r, rise, twist, cn):
    for f in r["families"]:
        g = f["generator"]
        if abs(g["rise_a"] - rise) < 0.01 * rise and abs(g["twist_deg"] - abs(twist)) < 0.5 and g["cn"] == cn:
            return f["rank"]
    return None


def test_c3_helix_with_its_meridional_line():
    lines, r = _index(12.0, 30.0, 3, [(60.0, 0, 0), (35.0, 20, 3)], 160, 2.0, 64.0)
    merid = [l for l in lines if l["meridional"]]
    assert merid and abs(1.0 / merid[0]["Z"] - 12.0) < 0.2           # the n = 0 line at 1 / rise
    assert _rank(r, 12.0, 30.0, 3) == 1, [f["generator"] for f in r["families"][:3]]


def test_c1_helix_in_the_first_candidates():
    rk = None
    lines, r = _index(5.06, 101.21, 1, [(28.0, 0, 0), (15.0, 40, 1.5)], 150, 1.4, 32.0)
    assert len(lines) >= 4
    rk = _rank(r, 5.06, 101.21, 1)
    assert rk is not None and rk <= 3, [f["generator"] for f in r["families"][:4]]
    first = [l for l in lines if abs(1.0 / l["Z"] - 18.0) < 0.3]      # the 1-start pitch line: n = 1
    assert first and first[0]["n_min"] <= 1 <= first[0]["n_max"]


def test_only_the_stated_point_group_is_indexed_and_a_search_of_it_is_refused():
    # the group is the user's: its lattices alone are indexed (C1 unless stated), and no word asks for a search
    assert hi.IndexSettings().point_group == "C1" and not hasattr(hi.IndexSettings(), "cn_max")
    for word in ("search", "auto", " Search "):
        with pytest.raises(ValueError, match="not searched: state it in point_group"):
            hi.point_groups(hi.IndexSettings(point_group=word))
    assert hi.point_groups(hi.IndexSettings(point_group="")) == [1]
    _, r1 = _index(12.0, 30.0, 3, [(60.0, 0, 0), (35.0, 20, 3)], 160, 2.0, 64.0, point_group="C1")
    assert r1["point_groups"] == ["C1"] and r1["families"]
    assert {f["generator"]["sym"] for f in r1["families"]} == {"C1"}
    assert [g["sym"] for g in r1["per_group"]] == ["C1"] and r1["per_group"][0]["family"] == 1
    _, r3 = _index(12.0, 30.0, 3, [(60.0, 0, 0), (35.0, 20, 3)], 160, 2.0, 64.0, point_group="D3")   # Dn as Cn
    assert _rank(r3, 12.0, 30.0, 3) == 1 and r3["point_groups"] == ["C3"]
    with pytest.raises(ValueError):
        hi.point_groups(hi.IndexSettings(point_group="X2"))


def test_order_range_brackets_the_true_order():
    xn = hi.bessel_first_max(30)
    for n, r_true, r_out in ((1, 80.0, 90.0), (5, 70.0, 90.0), (16, 80.0, 90.0)):
        r1 = xn[n] / (2 * math.pi * r_true)
        lo, up = hi.order_range(r1, r_out, 1.0 / 700.0, 30)
        assert lo <= n <= up, (n, lo, up)


def test_coarse_operators_of_tmv():
    co = hi.coarse_operators(1.408, 22.03, 7.0, max_rise_a=80.0)
    k5 = co[0]
    assert k5["k"] == 5 and abs(k5["rise_a"] - 7.04) < 1e-6 and abs(k5["twist_deg"] - 110.15) < 1e-6
    assert any(abs(f["twist_deg"] - 22.03) < 1e-6 for f in k5["fine"]) and len(k5["fine"]) == 5
    turn = co[1]                                   # k subunits in about an integer number of turns
    assert turn["k"] == 49 and abs(turn["twist_deg"] - (-0.53)) < 1e-3
    k16 = hi.coarse_operators(1.408, 22.03, 20.0, max_rise_a=30.0)[0]
    assert k16["k"] == 15 or k16["k"] == 16
    k16 = hi.coarse_operators(1.408, 22.03, 22.0, max_rise_a=30.0)[0]
    assert k16["k"] == 16 and abs(k16["twist_deg"] - (-7.52)) < 1e-6


def test_fold_is_symmetric():
    a = np.arange(36, dtype=float).reshape(6, 6)
    q = hi.fold(a)
    assert q.shape == (3, 3) and q[0, 0] == a[3, 3]
    assert q[1, 1] == pytest.approx(np.mean([a[4, 4], a[2, 4], a[4, 2], a[2, 2]]))


def test_coarse_candidates_and_plan():
    import torch

    from celeris import gpu
    from celeris import helical as hx
    from celeris import helsearch as hs
    unit = np.array([[60.0, 0.0, 0.0], [70.0, 15.0, 8.0], [45.0, -10.0, -5.0]])
    b, apix = 96, 4.0
    pts = hx.helix_points(22.0, 60.0, unit, (-b * apix / 2, b * apix / 2), "C1")
    v = hx.points_to_map(pts, b, apix, 4.0, dev=gpu.default())
    s = hs.HelicalSearchSettings(axis="z", rise_min_a=10, rise_max_a=60, coarse_rise_a=66.0, coarse_twist_deg=180.0,
                                 coarse_k=3)
    fine = hs.coarse_candidates(s, 10.0)
    assert len(fine) == 3 and any(abs(c["twist_deg"] - 60.0) < 1e-6 for c in fine)
    cc = hx.CylindricalCorrelation(torch.as_tensor(v), apix, 0.0, 80.0, 0.9, None, dev=gpu.default())
    sc = hs.score_list(cc, fine, 1)
    assert abs(sc[0]["rise_a"] - 22.0) < 0.2 and abs(sc[0]["twist_deg"] - 60.0) < 0.5, sc
    r = hs.helical_search(v, apix, s, log=None)
    assert r["coarse"] and abs(r["coarse"][0]["twist_deg"] - 60.0) < 0.5
    assert abs(r["best"]["rise_a"] - 22.0) < 0.1 and r["best"].get("coarse_m") is not None
    # then_refine's plan: coarse first when the map does not resolve the rise, fine when it does
    p = hs.plan_then(hs.HelicalSearchSettings(then_refine="auto"), dict(rise_a=1.408, twist_deg=22.03, sym="C1"), 8.0, [])
    assert p["kind"] == "coarse_first" and p["k"] == 6 and abs(p["rise_a"] - 8.448) < 1e-6
    p = hs.plan_then(hs.HelicalSearchSettings(then_refine="auto"), dict(rise_a=5.06, twist_deg=-101.2, sym="C1"), 4.0, [])
    assert p["kind"] == "fine"
    p = hs.plan_then(hs.HelicalSearchSettings(then_refine="coarse_first"), dict(rise_a=22.0, twist_deg=60.0, sym="C1"),
                     8.0, [])
    assert p["kind"] == "fine"                     # 22 A is already coarser than 8 A
    top = dict(rise_a=5.02, twist_deg=101.3, sym="C1")
    p = hs.plan_then(hs.HelicalSearchSettings(then_refine="auto"), dict(rise_a=2.86, twist_deg=-0.03, sym="C2"), 14.9,
                     [], index_top=top)
    assert p["kind"] == "lattice" and p["rise_a"] == 5.02     # a C1 map too coarse to show the lattice
    p = hs.plan_then(hs.HelicalSearchSettings(then_refine="auto"), dict(rise_a=1.408, twist_deg=22.03, sym="C1"), 7.6,
                     [], index_top=top)
    assert p["kind"] == "coarse_first"


def test_forced_seeds_and_cn_coarse_candidates():
    from celeris import gpu
    from celeris import helical as hx
    from celeris import helsearch as hs
    # index seeds that rank low are still refined and kept (they were cut off by the refinement budget)
    unit = np.array([[60.0, 0.0, 0.0], [70.0, 15.0, 8.0], [45.0, -10.0, -5.0]])
    b, apix = 96, 4.0
    v = hx.points_to_map(hx.helix_points(22.0, 60.0, unit, (-b * apix / 2, b * apix / 2), "C1"), b, apix, 4.0,
                         dev=gpu.default())
    seeds = [dict(rise_a=31.3, twist_deg=-133.0, rank=1), dict(rise_a=17.7, twist_deg=-41.0, rank=2)]
    r = hs.helical_search(v, apix, hs.HelicalSearchSettings(axis="z", rise_min_a=10, rise_max_a=60), log=None,
                          seeds=seeds)
    srcs = {c.get("source") for f in r["families"] for c in [f["generator"]] + f["members"]}
    assert "index" in srcs and r["index"] and len(r["index"]) == 2
    assert abs(r["best"]["rise_a"] - 22.0) < 0.1                # (and the truth still wins)
    # Cn: twist is defined modulo 360 / n, so the fine candidates step by 360 / n
    s = hs.HelicalSearchSettings(coarse_rise_a=20.0, coarse_twist_deg=120.0, coarse_k=2)
    tw = sorted(c["twist_deg"] for c in hs.coarse_candidates(s, 1.0, (2,)))
    assert np.allclose(tw, [-30.0, 60.0])                       # 60 and 150 (= -30 under C2)
    co = hi.coarse_operators(10.0, 60.0, 15.0, max_rise_a=20.0, cn=2)[0]
    assert co["k"] == 2 and sorted(f["twist_deg"] for f in co["fine"]) == [-30.0, 60.0]   # both in C2's (-90, 90]
    # C2, twist 100 = -80 (modulo 180): the true one is among the fine candidates, and each is a k-th root of the
    # coarse operator modulo 180 (not modulo 360)
    for co in hi.coarse_operators(4.0, 100.0, 7.0, max_rise_a=40.0, cn=2):
        k, fine = co["k"], [f["twist_deg"] for f in co["fine"]]
        assert any(abs(float(hi._wrapn(f - 100.0, 2))) < 1e-3 for f in fine), co
        assert all(abs(float(hi._wrapn(k * f - co["twist_deg"], 2))) < 1e-2 for f in fine), co


def test_review_cases():
    """Edge cases: no candidates to score, a degenerate class average, k x g matched modulo 360 / cn
    and across +-180 deg, members of a generator replaced by a finer one multiples of the new one."""
    lines = [dict(Z=1 / 23.0, z=10.0, n_min=0, n_max=8, spacing_a=23.0)]
    q = hi.score_lattices(lines, 0.002, [], [])
    assert len(q["score"]) == 0
    assert hi.filament_radius(np.ones((1, 1)), 2.0) == 0.5
    for cn in (1, 2, 3):
        for gt in (10.0, 50.0, 89.0):
            for k in (2, 3, 5):
                c = dict(rise_a=k * 4.0, twist_deg=float(hi._wrapn(k * gt + 360.0 / cn, cn)), cn=cn)   # an equal symmetry
                assert hi._multiple(c, dict(rise_a=4.0, twist_deg=gt, cn=cn)) == k, (cn, gt, k)
    assert hi._multiple(dict(rise_a=8.0, twist_deg=179.9, cn=1), dict(rise_a=4.0, twist_deg=-90.05 + 360, cn=1)) == 2
    assert hi._multiple(dict(rise_a=8.0, twist_deg=60.0, cn=1), dict(rise_a=4.0, twist_deg=10.0, cn=1)) == 0


def test_plan_follows_the_index_lattice():
    from celeris import helsearch as hs
    idx = [dict(rise_a=1.3696, twist_deg=21.60), dict(rise_a=1.3985, twist_deg=22.04)]
    s = hs.HelicalSearchSettings(then_refine="auto")
    assert hs.index_multiple(dict(rise_a=1.401, twist_deg=-22.05), idx) == 1          # either hand
    assert hs.index_multiple(dict(rise_a=22.37, twist_deg=-7.36), idx) == 16          # 16 x 1.3985 / 22.04
    assert hs.index_multiple(dict(rise_a=11.51, twist_deg=0.53), idx) == 0            # the groove: on no lattice
    pk = dict(z_a=[22.41, 68.2], phi_deg=[352.44, 0.0], c=[0.78, 0.87])       # TMV's 8 A C1 map's lattice points
    p = hs.plan_then(s, dict(rise_a=11.51, twist_deg=0.53, sym="C1"), 7.65, [], pk, 99.0, index_cands=idx)
    assert p["kind"] == "coarse_first" and abs(p["rise_a"] - 22.41) < 1e-6   # (68.2 A: fewer than 3 steps in 99 A)
    top = dict(idx[0], sym="C1")
    p = hs.plan_then(s, dict(rise_a=11.51, twist_deg=0.53, sym="C1"), 7.65, [], index_top=top, index_cands=idx)
    assert p["kind"] == "lattice" and p["rise_a"] == 1.3696       # no peaks: the index's best lattice, not the groove
    bad = dict(z_a=[23.39], phi_deg=[0.72], c=[0.9])              # a pseudo-screw's peak, on no index lattice
    p = hs.plan_then(s, dict(rise_a=11.51, twist_deg=0.63, sym="C1"), 7.47, [], bad, 99.0, index_top=top,
                     index_cands=idx)
    assert p["kind"] == "lattice"
    assert hs.plan_then(s, dict(rise_a=11.51, twist_deg=0.53, sym="C1"), 7.65, [])["kind"] == "fine"
    p = hs.plan_then(s, dict(rise_a=22.37, twist_deg=-7.36, sym="C1"), 7.65, [], index_cands=idx)
    assert p["kind"] == "coarse_first" and p["k"] == 16
    assert hs.plan_then(s, dict(rise_a=1.401, twist_deg=22.05, sym="C1"), 3.7, [], index_cands=idx)["kind"] == "fine"


def test_z_steps_warning():
    from celeris import jobs
    assert jobs.z_steps_warning(0.3, 329.0, 69.0) and not jobs.z_steps_warning(0.3, 329.0, 22.5)


def test_workflow_is_valid():
    from celeris import jobworkflows as jw
    w = next(x for x in jw.BUILTIN if x["name"] == "Filament segments to helical symmetry")
    c = jw.check(w)
    assert not c["broken"] and not c["problems"], c["problems"]
    assert [j["type"] for j in w["jobs"]] == ["HelicalSymmetry", "InitialModel", "Refine3D", "HelicalSymmetry"]


def test_coarse_operators_wrap_and_point_group():
    """The coarse operators' twist is in (-180, 180] (a choice of -180 is refused), and "about an integer number of
    turns" is modulo 360 / cn under Ccn: C3 12 A / 30 deg is whole at k = 4 (120 deg), not only at k = 12."""
    ops = hi.coarse_operators(10.0, 90.0, 15.0)
    assert [(o["k"], o["twist_deg"]) for o in ops][0] == (2, 180.0)
    assert all(-180.0 < o["twist_deg"] <= 180.0 for o in ops)
    ops = hi.coarse_operators(12.0, 30.0, 15.0, cn=3)
    assert [o["k"] for o in ops] == [2, 4]
    assert any(abs(f["twist_deg"] - 30.0) < 1e-3 for f in ops[1]["fine"])
    assert [o["k"] for o in hi.coarse_operators(12.0, 30.0, 15.0)] == [2, 10]      # (C1: as before)


def _line(Z, z, n):
    return dict(Z=Z, spacing_a=1 / Z, z=z, r1=0.004 * n, r_peak=0.004 * n, meridional=n == 0, n_min=max(0, n - 1),
                n_max=n + 1)


def test_all_segments_with_one_line_leaves_the_classes_to_decide():
    """All segments' group has fewer than two lines and is left out: the consensus is then over every class (the
    largest took the first place and was dropped from it), and the lines returned are the ones the candidates'
    orders belong to."""
    cls = [_line(0.02, 9, 1), _line(0.04, 8, 2), _line(0.1, 10, 0), _line(0.08, 6, 1)]
    other = [_line(0.02, 9, 1), _line(0.04, 8, 2), _line(0.1, 10, 0)]
    s = hi.IndexSettings()
    r = hi.index_lines([_line(0.1, 9, 0)], 1 / 512.0, s, 8.0, 40.0, others=[(cls, 40.0), (other, 40.0)])
    c = r["candidates"][0]
    assert r["groups"] == 2 and len(r["lines"]) == len(c["orders"]) == 4
    ev = [hi._evaluate(dict(rise_a=c["rise_a"], twist_deg=c["twist_deg"], cn=c["cn"]), u, 1 / 512.0, s, 40.0)
          for u in (cls, other)]
    both = float(np.mean([max(0.0, e["rank_score"] / e["weight"]) for e in ev]))
    assert abs(c["consensus"] - both) < 2e-3
    # all segments indexable: the consensus is the classes' alone, as before
    r = hi.index_lines(cls, 1 / 512.0, s, 8.0, 40.0, others=[(other, 40.0)])
    c = r["candidates"][0]
    e = hi._evaluate(dict(rise_a=c["rise_a"], twist_deg=c["twist_deg"], cn=c["cn"]), other, 1 / 512.0, s, 40.0)
    assert abs(c["consensus"] - max(0.0, e["rank_score"] / e["weight"])) < 2e-3


def test_one_lattice_is_one_family():
    """Two refined seeds of one lattice (the same Bessel order on every line, a few tenths of a degree apart) are one
    candidate: the C3 12 A / 30 deg phantom listed 12.008 / 29.76 and 12.013 / 30.03 as families 1 and 2, with the
    warning that the two best explain the lines equally well."""
    _, r = _index(12.0, 30.0, 3, [(60.0, 0, 0), (35.0, 20, 3)], 160, 2.0, 64.0)
    gen = [f["generator"] for f in r["families"]]
    assert abs(gen[0]["rise_a"] - 12.0) < 0.1 and abs(gen[0]["twist_deg"] - 30.0) < 0.5 and gen[0]["cn"] == 3
    for i, a in enumerate(gen):
        for b in gen[:i]:
            assert not (a["cn"] == b["cn"] and a["orders"] == b["orders"]
                        and abs(a["rise_a"] - b["rise_a"]) <= 0.01 * a["rise_a"]
                        and abs(a["twist_deg"] - b["twist_deg"]) <= 1.0), (a["rise_a"], a["twist_deg"], b["rise_a"])
    assert not any("two best candidates" in w for w in r["warnings"])


def test_lattices_a_class_reads_differently_are_two():
    """The copies of one lattice are found by the orders on every set of lines: two nearby candidates with the same
    orders on all segments' lines and other orders on a class's are both kept (the class's orders were not looked
    at, and the second - a distinct alternative the class supports - was dropped)."""
    a = dict(cn=3, rise_a=12.0, twist_deg=30.0, orders=[3, 6, 0], _orders=[[3, 6, 0], [3, 6, 0]])
    b = dict(a, twist_deg=30.4, _orders=[[3, 6, 0], [3, 9, 0]])
    c = dict(a, twist_deg=30.6)
    kept = hi._same_indexing([a, b, c])
    assert kept == [a, b]
    assert hi._same_indexing([dict(a, _orders=None) for _ in range(2)]) == [dict(a, _orders=None)]
    r = hi.index_lines([_line(0.02, 9, 1), _line(0.04, 8, 2), _line(0.1, 10, 0), _line(0.08, 6, 1)], 1 / 512.0,
                       hi.IndexSettings(), 8.0, 40.0, others=[([_line(0.02, 9, 1), _line(0.1, 10, 0)], 40.0)])
    assert r["candidates"] and not any("_orders" in c for c in r["candidates"])


def test_a_consensus_describes_the_lines_it_indexed(monkeypatch):
    """All segments' spectrum with one line: the lines returned are the largest class's, and so are the radius, the
    group and the segment count (they were all segments'); groups_used names the sets that were scored."""
    cls = [_line(0.02, 9, 1), _line(0.04, 8, 2), _line(0.1, 10, 0), _line(0.08, 6, 1)]
    by = {0: [_line(0.1, 9, 0)], 1: cls[:3], 2: cls, 3: [_line(0.1, 9, 0)]}
    monkeypatch.setattr(hi, "observed_lines", lambda ps, *a, **k: by[int(ps)])
    monkeypatch.setattr(hi, "filament_radius", lambda avg, apix: 30.0 + 10.0 * int(avg))
    d = dict(meta=dict(dk=1 / 512.0, apix=2.0, counts=[100, 30, 60, 10], nyquist_a=8.0), sum_ps=[0, 1, 2, 3],
             avg=[0, 1, 2, 3])
    r = hi.index_spectra(d, None, hi.IndexSettings())
    assert r["groups_used"] == [2, 1] and r["lines_group"] == 2 and r["n"] == 60 and r["radius_a"] == 50.0
    assert r["lines"] == cls and r["group"] == "consensus" and "used" not in r
    by[0] = cls                                       # all segments indexable: its own lines, radius and count
    r = hi.index_spectra(d, None, hi.IndexSettings())
    assert r["groups_used"] == [0, 2, 1] and r["lines_group"] == 0 and r["n"] == 100 and r["radius_a"] == 30.0
    # no set of lines can be indexed: none is reported as used (all segments' was, [0])
    by.update({0: [_line(0.1, 9, 0)], 1: [_line(0.1, 9, 0)], 2: [_line(0.1, 9, 0)]})
    r = hi.index_spectra(d, None, hi.IndexSettings())
    assert r["groups_used"] == [] and not r["candidates"]


def test_a_cached_index_of_earlier_code_is_computed_again(tmp_path, monkeypatch):
    """index_job's cache name holds the settings and INDEX_VERSION: a result an earlier version of the index cached
    under the same settings is not returned as this version's (the name held the settings alone)."""
    from types import SimpleNamespace as NS
    from celeris import helspectra as hs
    npz = tmp_path / "res8.npz"
    npz.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(hs, "variants", lambda P, j: [dict(tag="res8", path=str(npz))])
    monkeypatch.setattr(hs, "cache_dir", lambda j: str(tmp_path / "cache"))
    monkeypatch.setattr(hs, "load", lambda p: dict(meta=dict(kind="map")))
    monkeypatch.setattr(hi, "index_spectra", lambda *a, **k: calls.append(1) or dict(candidates=[], n=len(calls)))
    prj = NS(job=lambda j: NS(name="007_x"))
    assert hi.index_job(prj, 7)["n"] == 1 and hi.index_job(prj, 7)["n"] == 1 and len(calls) == 1      # (cached)
    monkeypatch.setattr(hi, "INDEX_VERSION", hi.INDEX_VERSION + 1)
    assert hi.index_job(prj, 7)["n"] == 2 and len(calls) == 2
    assert not [f.name for f in (tmp_path / "cache").iterdir() if "tmp" in f.name]


def test_a_cached_index_is_written_whole_under_a_name_of_its_own(tmp_path, monkeypatch):
    """index_job's cache: each writer writes a temporary file of its own (two requests for one index shared
    `path + ".tmp"` and renamed each other's half-written file), and a write that fails part way (a full disk) leaves
    neither a cache file nor a temporary one; the index is still returned."""
    import threading
    from types import SimpleNamespace as NS
    from celeris import helspectra as hs
    npz = tmp_path / "res8.npz"
    npz.write_bytes(b"x")
    cache = tmp_path / "cache"
    monkeypatch.setattr(hs, "variants", lambda P, j: [dict(tag="res8", path=str(npz))])
    monkeypatch.setattr(hs, "cache_dir", lambda j: str(cache))
    monkeypatch.setattr(hs, "load", lambda p: dict(meta=dict(kind="map")))
    monkeypatch.setattr(hi, "index_spectra", lambda *a, **k: dict(candidates=[], n=1))
    prj = NS(job=lambda j: NS(name="007_x"))
    names, real = [], hi.json.dump

    def full_disk(o, fh, *a, **k):
        names.append((os.path.basename(fh.name), threading.get_ident()))
        fh.write("{\"candidates\": [")
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(hi.json, "dump", full_disk)
    assert hi.index_job(prj, 7)["n"] == 1
    assert names and not names[0][0].endswith(".json.tmp") and str(names[0][1]) in names[0][0]
    assert not list(cache.iterdir())                                   # (no cache, no part of one)
    monkeypatch.setattr(hi.json, "dump", real)
    assert hi.index_job(prj, 7)["n"] == 1 and [f.suffix for f in cache.iterdir()] == [".json"]


def test_an_index_past_its_work_limit_is_refused():
    """max_seed_points (the dashboard route's): an index whose seed grid is larger is refused before it is computed;
    seed_points grows with the rise window and counts every point group."""
    lines = [_line(0.02, 9, 1), _line(0.04, 8, 2), _line(0.1, 10, 0), _line(0.08, 6, 1)]
    dk = 1 / 512.0
    small = hi.seed_points(lines, dk, (1.0, 30.0), 1, 30)
    assert hi.seed_points(lines, dk, (1.0, 300.0), 1, 30) > 10 * small > 0
    with pytest.raises(ValueError, match="narrow the rise range"):
        hi.index_lines(lines, dk, hi.IndexSettings(max_seed_points=small - 1, point_group="C1"), 8.0, 40.0)
    assert hi.index_lines(lines, dk, hi.IndexSettings(max_seed_points=small, point_group="C1"), 8.0, 40.0)["candidates"]
    # the limit is the whole request's: all segments and a class, each under it, are refused together
    two = dict(point_group="C1", max_seed_points=2 * small - 1)
    with pytest.raises(ValueError, match="narrow the rise range"):
        hi.index_lines(lines, dk, hi.IndexSettings(**two), 8.0, 40.0, others=[(lines, 40.0)])
    assert hi.index_lines(lines, dk, hi.IndexSettings(point_group="C1", max_seed_points=2 * small), 8.0, 40.0,
                          others=[(lines, 40.0)])["candidates"]


def test_the_work_estimate_counts_meridional_rises_in_the_window_only():
    """seed_points counts the meridional rises m / Z that _seeds takes - inside the rise window - not every m up to
    hi Z (a narrow window of long rises was refused for rises it never tries)."""
    dk = 1 / 512.0
    lines = [_line(0.02, 9, 1), _line(0.04, 8, 2), _line(0.08, 6, 1), _line(0.1, 10, 0)]
    zmax = 0.1 + 2 * dk
    step = 0.5 * hi.TOL_PX * dk / zmax
    n_m = 2 * int(math.ceil(30.0 * zmax)) + 3
    n_ord = sum(len(range(max(1, l["n_min"]), l["n_max"] + 1)) for l in lines[:3])
    n_geo = int((math.log(30.0) - math.log(21.0)) / step) + 1
    assert hi.seed_points(lines, dk, (21.0, 30.0), 1, 30) == 2 * (n_geo + 1) * n_m * n_ord     # (30 A only: m = 3)


def test_distinct_lines_count_positions_once():
    """score_lattices distinct (opt-in): predicted lines are counted by position. Against a direct count per candidate:
    the positions Z = +-n a + m b in (1.5 dk, zmax], merged when within the tolerance of the one before; a low-order
    line no observed line is near counts once. A small twist puts many orders on one line: the default count charges
    each of them."""
    dk = 1 / 512.0
    lines = [_line(0.02, 9, 1), _line(0.04, 8, 2), _line(0.1, 10, 0), _line(0.08, 6, 1)]
    rng = np.random.default_rng(0)
    rise = np.r_[rng.uniform(2.0, 30.0, 40), 10.0, 10.0, 25.0]
    twist = np.r_[rng.uniform(0.0, 180.0, 40), 0.3, 0.0, 1.0]
    plain = hi.score_lattices(lines, dk, rise, twist, 1)
    dist = hi.score_lattices(lines, dk, rise, twist, 1, distinct=True)
    tol = hi.TOL_PX * dk
    Zo = np.array([l["Z"] for l in lines])
    zmax = Zo.max() + 2 * dk
    n_vis = int(max(max(l["n_max"] for l in lines), hi.LOW_ORDER))
    for k in range(len(rise)):
        a, b = twist[k] / (360.0 * rise[k]), 1.0 / rise[k]
        pos = []
        for n in range(0, n_vis + 1):
            for sgn in ((1,) if n == 0 else (1, -1)):
                m = np.arange(np.ceil((1.5 * dk - sgn * n * a) / b), np.floor((zmax - sgn * n * a) / b) + 1)
                pos += [(sgn * n * a + mm * b, n <= hi.LOW_ORDER) for mm in m]
        pos.sort()
        runs = []
        for z, low in pos:
            if runs and z - runs[-1][-1][0] <= tol:
                runs[-1].append((z, low))
            else:
                runs.append([(z, low)])
        assert dist["predicted"][k] == len(runs), (rise[k], twist[k])
        miss = sum(1 for r in runs if any(low for _, low in r)
                   and not any(np.abs(z - Zo).min() <= tol for z, _ in r))
        assert dist["missing_low"][k] == miss, (rise[k], twist[k])
        unseen = sum(1 for r in runs if not any(np.abs(z - Zo).min() <= tol for z, _ in r))
        assert dist["missing"][k] == unseen, (rise[k], twist[k])      # (two observed lines in one run: one is seen)
    assert (dist["predicted"] <= plain["predicted"]).all()
    assert np.array_equal(dist["orders"], plain["orders"]) and np.allclose(dist["explained"], plain["explained"])
    assert plain["predicted"][-3] > 5 * dist["predicted"][-3]           # 10 A / 0.3 deg: every order on the m lines
    r = hi.index_lines(lines, dk, hi.IndexSettings(distinct_lines=True, point_group="C1"), 8.0, 40.0)
    assert r["candidates"]
    # two observed lines in one run of predicted lines and another run unseen: that run is missing (the count was
    # the runs less the observed lines matched: 0)
    two = [_line(0.09805, 9, 4), _line(0.10195, 9, 4)]
    d2 = hi.score_lattices(two, 0.001, np.array([10.0]), np.array([2.34]), 1, distinct=True)
    assert d2["predicted"][0] == 2 and d2["missing"][0] == 1, (d2["predicted"], d2["missing"])


def test_z_percentage_range():
    """helical_z_percentage outside (0, 1) is refused when the job is made, by every job with the setting; a value the
    box's soft edge leaves no room for is refused at the symmetrisation by its name (not as a rise that does not
    fit); the short-central-part warning advises a larger value only when one is accepted."""
    import numpy as np
    import pytest
    from celeris import helical as hx, jobs, helsearch, helsymjob
    from celeris.class3d import check_class3d, Class3DSettings
    from celeris.tomo_refine import check_helical, TomoRefine3DSettings
    for z in (0.0, 1.0, 1.5, -0.2):
        with pytest.raises(ValueError, match="helical_z_percentage"):
            jobs.check_refine3d(jobs.Refine3DSettings(helical_rise_a=4.8, helical_twist_deg=-1.2, helical_z_percentage=z))
        with pytest.raises(ValueError, match="helical_z_percentage"):
            jobs.check_hetero_refine(jobs.HeteroRefineSettings(helical_rise_a=4.8, helical_twist_deg=-1.2,
                                                               helical_z_percentage=z))
        with pytest.raises(ValueError, match="helical_z_percentage"):
            check_class3d(Class3DSettings(helical_rise_a=4.8, helical_twist_deg=-1.2, helical_z_percentage=z))
        with pytest.raises(ValueError, match="helical_z_percentage"):
            check_helical(TomoRefine3DSettings(helical_rise_a=4.8, helical_z_percentage=z))
        with pytest.raises(ValueError, match="z_percentage"):
            helsearch.helical_search_job(None, None, None, helsearch.HelicalSearchSettings(map_path="m.mrc", z_percentage=z))
        with pytest.raises(ValueError, match="z_percentage"):
            helsymjob.helical_symmetry_job(None, None, None, None,
                                           helsymjob.HelicalSymmetrySettings(map_path="m.mrc", z_percentage=z))
    jobs.check_refine3d(jobs.Refine3DSettings(helical_rise_a=4.8, helical_twist_deg=-1.2, helical_z_percentage=0.5))
    # a job without a helix does not use the setting: its value is not judged
    jobs.check_refine3d(jobs.Refine3DSettings(helical_z_percentage=0.0))
    jobs.check_hetero_refine(jobs.HeteroRefineSettings(helical_z_percentage=0.0))
    check_class3d(Class3DSettings(helical_z_percentage=0.0))
    with pytest.raises(ValueError, match="at most 0.87 at this box"):   # (0.875 at 64 px: not rounded up to 0.88)
        hx.symmetrize_helical(np.zeros((64, 64, 64), "f4"), 2.0, 5.0, 30.0, "C1", 0.95)
    v = np.random.default_rng(0).normal(size=(32, 32, 32)).astype("f4")
    hx.symmetrize_helical(v, 2.0, 5.0, 30.0, "C1", 0.3)
    assert abs(hx.z_percentage_max(32) - 0.75) < 1e-9
    hx.symmetrize_helical(v, 2.0, 5.0, 30.0, "C1", 0.75)
    with pytest.raises(ValueError, match="helical_z_percentage.*at most 0.75"):
        hx.symmetrize_helical(v, 2.0, 5.0, 30.0, "C1", 0.9)
    with pytest.raises(ValueError, match="helical rise"):       # (the rise itself: no value fits)
        hx.symmetrize_helical(v, 2.0, 40.0, 30.0, "C1", 0.3)
    w = jobs.z_steps_warning(0.3, 329.0, 69.0)[0]               # 3 rises: 0.63 of the box
    assert "helical_z_percentage 0.63 or more" in w
    assert "helical_z_percentage" not in jobs.z_steps_warning(0.3, 329.0, 120.0)[0]          # 3 rises: more than the box
    assert "helical_z_percentage 0.80 or more" in jobs.z_steps_warning(0.3, 96.0, 25.6)[0]
    assert "helical_z_percentage" not in jobs.z_steps_warning(0.3, 96.0, 25.6, 32)[0]        # a 32 px box: at most 0.75
