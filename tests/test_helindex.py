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


def _index(rise, twist, cn, units, box, apix, radius, n_seg=60, rise_range=(1.0, 30.0), point_group="search"):
    lg, dk = _sum_ps(_segments(rise, twist, cn, units, n_seg, box, apix, 3.0, 1.0), apix)
    lines = hi.observed_lines(lg, dk, radius)
    s = hi.IndexSettings(rise_min_a=rise_range[0], rise_max_a=rise_range[1], point_group=point_group)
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


def test_point_group_search_lists_each_group_and_a_fixed_group_indexes_only_it():
    # a search lists the best lattice of every Cn (otherwise the C6 / C5 lattices filled the table of a
    # filament refined in C1); a fixed group indexes its lattices alone
    _, r = _index(12.0, 30.0, 3, [(60.0, 0, 0), (35.0, 20, 3)], 160, 2.0, 64.0)
    assert [g["sym"] for g in r["per_group"]] == [f"C{n}" for n in range(1, 7)]
    assert r["point_groups"] == [f"C{n}" for n in range(1, 7)]
    c3 = next(g for g in r["per_group"] if g["sym"] == "C3")
    assert c3["family"] == 1 and abs(c3["rise_a"] - 12.0) < 0.12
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
