# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The automatic 2D selection's split into kept and junk classes (autoselect.split_classes) on made-up class tables:
junk as most of the particles (overpicking) is split off, an already clean round keeps every class, and a few
outstanding classes do not leave out good views a resolution shell behind them (CPU, instant)."""
import numpy as np

from celeris import autoselect as au


def _score(res, contrast, n):
    """class_scores' score: robust z of 1 / resolution + robust z of the contrast over the eligible classes."""
    res, contrast = np.asarray(res, float), np.asarray(contrast, float)
    ok = np.ones(len(res), bool)
    ires = 1.0 / res
    return au._robust_z(ires, ok, au.RES_MAD_FLOOR * np.median(ires)) + au._robust_z(contrast, ok)


def _table(groups, seed=0):
    """groups = [(count, res_a, contrast, particles)]: classes spread a little about each group's values."""
    rng = np.random.default_rng(seed)
    res, con, n, lab = [], [], [], []
    for g, (k, r, c, m) in enumerate(groups):
        res += list(r * np.exp(0.03 * rng.normal(size=k)))
        con += list(c + 0.15 * rng.normal(size=k))
        n += list(m * (0.8 + 0.4 * rng.random(size=k)))
        lab += [g] * k
    return np.array(res), np.array(con), np.array(n), np.array(lab)


def _split(res, con, n):
    return au.split_classes(_score(res, con, n), res, con, n)


def test_mostly_junk_keeps_the_good_minority():
    """Overpicked (EMPIAR-10081-like): 8 views at 10-12 A hold 15 % of the particles, 30 junk classes at 15-16 A with
    the same contrast hold the rest. The groups are 2.5 - 3.5 apart (below SEP_MIN 4: a single Otsu cut keeps all 38)."""
    res, con, n, lab = _table([(8, 11.0, 5.0, 600), (30, 15.5, 4.6, 900)])
    keep, sep, split = _split(res, con, n)
    assert sep < au.SEP_MIN, sep                         # a single Otsu cut would not split
    assert split, sep
    assert keep[lab == 0].all() and not keep[lab == 1].any(), (keep, res, con)


def test_mostly_good_keeps_every_view():
    """A clean round (every class a view, 9 - 17 A, similar contrast): no split; the same with a few junk classes
    (28 A, low contrast) holding 10 % of the particles: they go, every view stays."""
    res = np.linspace(9, 17, 14)
    con = 5.0 + 0.1 * np.sin(np.arange(14))
    n = np.full(14, 400.0)
    keep, sep, split = _split(res, con, n)
    assert not split and keep.all(), sep
    res2, con2, n2 = np.r_[res, 28, 29, 30], np.r_[con, 3.0, 3.2, 2.9], np.r_[n, 200, 200, 220]
    keep, sep, split = _split(res2, con2, n2)
    assert split and keep[:14].all() and not keep[14:].any(), (sep, keep)


def test_close_top_scores_keep_more_than_a_handful():
    """Beta-gal overpicked 2x (its Class2D at blob keep 8, 19 classes): 3 classes stand out by resolution (11.4 -
    12.7 A), 4 more views are at the junk's resolution (16 - 17 A) but with the top classes' contrast (6.2 - 6.6 vs
    4 - 5.6). Otsu alone keeps the 3; the join adds the 4."""
    res = np.r_[11.4, 12.7, 12.7, 15.9, 15.9, 16.8, 16.8, [16.8] * 7, 17.7, 16.8, 17.7, 18.7, 17.7]
    con = np.r_[6.0, 6.6, 6.4, 6.5, 6.2, 6.6, 6.5, 5.6, 5.6, 5.1, 4.9, 4.8, 4.8, 4.4, 5.2, 4.4, 4.1, 4.9, 3.3]
    n = np.r_[280, 275, 265, 300, 215, 290, 280, 275, 305, 260, 285, 250, 320, 215, 295, 335, 210, 165, 160.0]
    lab = np.r_[[0] * 3, [1] * 4, [2] * 12]
    score = _score(res, con, n)
    hi = au._otsu(score, n)
    assert hi.sum() <= 4, (hi.sum(), score)              # the handful a single Otsu cut keeps
    keep, sep, split = au.split_classes(score, res, con, n)
    assert split and keep[lab < 2].all() and not keep[lab == 2].any(), (keep, score)


def test_never_drops_a_class_otsu_kept_and_keeps_the_better_side():
    """The join only adds classes, and what is kept scores higher on average than what is left out."""
    for seed in range(20):
        res, con, n, _ = _table([(4, 9.0, 5.5, 300), (6, 11.0, 5.2, 500), (25, 15.0, 4.4, 800)], seed=seed)
        score = _score(res, con, n)
        keep, sep, split = au.split_classes(score, res, con, n)
        if not split:
            assert keep.all()
            continue
        assert keep[au._otsu(score, n)].all()
        assert np.average(score[keep], weights=n[keep]) > np.average(score[~keep], weights=n[~keep])


def test_split_margins_record_the_decision():
    """split_margins gives the numbers split_classes decided on: the separation it reached (the same value), the
    separation needed, and the Otsu cut lying between the lowest kept score and the highest score below it."""
    res, con, n, lab = _table([(8, 11.0, 5.0, 600), (30, 15.5, 4.6, 900)])
    s = _score(res, con, n)
    keep, sep, split = au.split_classes(s, res, con, n)
    m = au.split_margins(s, res, con, n)
    assert m["separation"] == round(sep, 3) and (m["separation"] >= m["separation_needed"]) == split
    hi = au._otsu(s, n)
    assert m["above"] in np.flatnonzero(hi) and m["below"] in np.flatnonzero(~hi)
    assert s[m["below"]] < m["score_cut"] < s[m["above"]]
    assert m["score_gap"] == round(float(s[m["above"]] - s[m["below"]]), 3) > 0


def test_resolution_rule_margins_nearest_class():
    """The Live resolution rule's record: the class nearest the resolution limit and the one nearest the share limit,
    signed distance positive inside the rule."""
    rows = [dict(cls=1, res_a=8.0, particles=500), dict(cls=2, res_a=10.3, particles=300),
            dict(cls=3, res_a=14.0, particles=190), dict(cls=4, res_a=None, particles=10)]
    m = au.resolution_rule_margins(rows, 10.0, 0.02)
    assert m["nearest_resolution"] == dict(cls=2, res_a=10.3, margin_a=-0.3)
    assert m["nearest_share"] == dict(cls=4, share=0.01, margin=-0.01)


def test_class_scores_margins_use_class_numbers():
    """class_scores' margins name classes by their 1-based number in the whole table (ineligible classes skipped)."""
    rng = np.random.default_rng(3)
    b = 32
    imgs = rng.normal(size=(6, b, b)).astype(np.float32)
    y, x = np.mgrid[:b, :b] - b // 2
    disc = (np.hypot(x, y) < 6).astype(np.float32)
    for k, a in enumerate((8, 7, 6, 0.5, 0.4, 0.0)):
        imgs[k] += a * disc
    sc = au.class_scores(imgs, 5.0, 60.0, [5, 400, 380, 420, 410, 390], [9.0, 9.0, 10.0, 25.0, 26.0, 27.0])
    m = sc["margins"]
    assert not sc["eligible"][0]
    assert 2 <= m["above"] <= 6 and 2 <= m["below"] <= 6
    assert sc["score"][m["above"] - 1] > m["score_cut"] > sc["score"][m["below"] - 1]
