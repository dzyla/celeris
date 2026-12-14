# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Automatic 2D class choice (autoselect.class_scores): straight edges and lines (carbon, ice steps) across a class are found
and the class is left out even when it scores well; particles, an elongated side view with a belt and a particle
with a neighbour are not edges (CPU, instant)."""
import numpy as np

from celeris.autoselect import class_scores, edge_step


def _classes(b=80, apix=3.0, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:b, :b] - b // 2

    def g(cx, cy, sx, sy=None):
        sy = sx if sy is None else sy
        return np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2) / 2)
    r = np.hypot(x, y) * apix
    disc = np.clip((105 - r) / 10, 0, 1)                                    # the class mask (diameter 180 A)
    part = [g(0, 0, 9) + 0.6 * g(5, -4, 3), g(0, 0, 12, 6) + 0.5 * g(0, 0, 14, 2.5),   # top view; side view + belt
            g(0, 0, 8) + 0.7 * g(22, 0, 7), g(-2, 3, 10, 8)]                 # with a neighbour; another view
    edge = [g(0, 0, 9) + 1.5 * (x * np.cos(0.4) + y * np.sin(0.4) > 12), 1.0 * (y > -5) + 0.2 * g(0, 0, 9),
            g(0, 0, 9) + 1.5 * (np.abs(x * np.cos(1.1) + y * np.sin(1.1) - 15) < 2)]        # a carbon step; a line
    imgs = np.stack([(c + 0.05 * rng.normal(size=c.shape)) * disc for c in part + edge]).astype(np.float32)
    return imgs, apix


def test_edges_found_and_left_out():
    imgs, apix = _classes()
    r2, h = edge_step(imgs, apix, 180.0)
    assert (r2[4:] > 0.8).all() and (h[4:] > 0.5).all(), (r2, h)
    assert (r2[:4] < 0.75).all(), r2                                     # the threshold is 0.8
    sc = class_scores(imgs, apix, 180.0, particles=[500] * 7, res_a=[8] * 7)
    assert not sc["keep"][4:].any() and all(r == "edge" for r in sc["reason"][4:]), sc["reason"]
    assert sc["keep"][:4].sum() >= 3


def _views(K_good, K_junk, b=80, apix=3.0, seed=1):
    """K_good particle views (bright, compact, varied shapes) and K_junk noise-like classes (no particle)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:b, :b] - b // 2
    disc = np.clip((105 - np.hypot(x, y) * apix) / 10, 0, 1)
    out = []
    for k in range(K_good):
        sx, sy, t = 6 + 4 * rng.random(), 6 + 6 * rng.random(), np.pi * rng.random()
        u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
        out.append(np.exp(-((u / sx) ** 2 + (v / sy) ** 2) / 2) + 0.03 * rng.normal(size=x.shape))
    for k in range(K_junk):
        out.append(0.3 * np.exp(-np.hypot(x, y) ** 2 / 400) + 0.15 * rng.normal(size=x.shape))
    return np.stack([im * disc for im in out]).astype(np.float32), apix


def test_clean_round_keeps_every_class():
    """An already-clean classification (every class a particle view, resolutions 9 - 17 A): no split, all kept;
    the same views with junk classes beside them: the junk goes, the views stay."""
    imgs, apix = _views(12, 0)
    res = list(np.linspace(9, 17, 12))
    sc = class_scores(imgs, apix, 180.0, particles=[400] * 12, res_a=res)
    assert not sc["split"] and sc["keep"].all(), (sc["separation"], sc["reason"])
    imgs, apix = _views(12, 6)
    sc = class_scores(imgs, apix, 180.0, particles=[400] * 18, res_a=res + [24, 26, 28, 30, 25, 27])
    assert sc["split"] and sc["keep"][:12].all() and not sc["keep"][12:].any(), (sc["separation"], sc["reason"])


def test_resolutions_at_nyquist_do_not_explode():
    """Most classes at the same (Nyquist) resolution: a class one shell below is not scored as an outlier."""
    imgs, apix = _views(10, 0)
    sc = class_scores(imgs, apix, 180.0, particles=[400] * 10, res_a=[7.6] * 8 + [7.8, 8.1])
    assert np.isfinite(sc["score"]).all() and np.abs(sc["score"]).max() < 50, sc["score"]
    assert sc["keep"].all()


def test_supported_rare_class_is_not_disqualified_by_unrelated_particles():
    imgs, apix = _views(3, 0)
    # The rare class's absolute support/image/resolution do not change. Increasing
    # other populations a thousandfold must not introduce a size-only rejection.
    # (min_frac 0: the rule of a Class2D run with preserve_rare)
    for populations in ([500, 500, 1000], [499500, 499500, 1000]):
        sc = class_scores(imgs, apix, 180., particles=populations, res_a=[12, 12, 8], min_frac=0.0)
        assert sc["eligible"].all()
        assert sc["keep"][2], sc["reason"]
    sc = class_scores(imgs, apix, 180., particles=[500, 500, 10], res_a=[12, 12, 8], min_frac=0.0)
    assert sc["review"][2] and not sc["keep"][2]
    assert "review" in sc["reason"][2]
    # the ordinary rule is as it was: a class below 0.2 % of the particles is not judged ("few particles")
    sc = class_scores(imgs, apix, 180., particles=[499500, 499500, 1000], res_a=[12, 12, 8])
    assert not sc["eligible"][2] and not sc["keep"][2] and sc["reason"][2] == "few particles" and not sc["review"].any()


def test_filament_bands_are_not_edges():
    """Classes of filament segments are bands across the whole disc through its centre: the line guard took every
    class of MAVS CARD segments (EMPIAR-10031: 3 of 30 kept). With filament=True a band through the centre (even
    profile) stays; a carbon step and an off-centre line (odd profiles) are still edges; without it, as before."""
    b, apix = 80, 3.0
    rng = np.random.default_rng(2)
    y, x = np.mgrid[:b, :b] - b // 2
    disc = np.clip((105 - np.hypot(x, y) * apix) / 10, 0, 1)
    bands = []
    for k in range(6):                                  # the segment's axis along x (one_way), subunits along it
        u = y + 0.5 * rng.normal()
        bands.append(np.exp(-(u / 9.0) ** 2) * (1 + 0.3 * np.cos(2 * np.pi * x / (6 + k))) - 0.3 * np.exp(-((np.abs(u) - 16) / 4) ** 2))
    junk = [1.5 * (y > 4) + 0.2 * np.exp(-(x ** 2 + y ** 2) / 50),               # a carbon step
            np.exp(-((y - 15) / 2.0) ** 2) * 1.5 + 0.1 * np.exp(-(x ** 2 + y ** 2) / 50)]   # an off-centre line
    imgs = np.stack([(c + 0.05 * rng.normal(size=c.shape)) * disc for c in bands + junk]).astype(np.float32)
    r2, h, odd = edge_step(imgs, apix, 180.0, odd=True)
    assert (r2[:6] > 0.8).all() and (odd[:6] < 0.2).all() and (odd[6:] > 0.5).all(), (r2, odd)
    sc = class_scores(imgs, apix, 180.0, particles=[500] * 8, res_a=[10] * 8, filament=True)
    assert sc["keep"][:6].all() and not sc["keep"][6:].any(), sc["reason"]
    sc = class_scores(imgs, apix, 180.0, particles=[500] * 8, res_a=[10] * 8)
    assert not sc["keep"][:6].any(), sc["reason"]                            # single particles: lines are junk


def test_dot_classes_left_out():
    """A class that is one small bright spot (a contaminant the picker took: T20S tutorial subset, two such classes
    of ~240 particles each, kept by the split and then made a disc on the D7 axis) is left out ("dot") although its
    contrast and resolution score high; particle views - also a compact top view, one with a bright neighbour and a
    particle of half the mask's diameter - are not dots."""
    from celeris.autoselect import dot_concentration
    b, apix = 80, 3.0
    rng = np.random.default_rng(3)
    y, x = np.mgrid[:b, :b] - b // 2
    disc = np.clip((105 - np.hypot(x, y) * apix) / 10, 0, 1)

    def g(cx, cy, sx, sy=None):
        sy = sx if sy is None else sy
        return np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2) / 2)
    views = [g(0, 0, 9), g(0, 0, 12, 6), g(0, 0, 8) + 0.9 * g(22, 0, 3), g(0, 0, 6, 5), g(-2, 3, 10, 8)]
    dots = [4.0 * g(1, -2, 1.5, 2.5), 3.0 * g(-3, 0, 1.2) + 0.1 * g(0, 0, 9)]
    imgs = np.stack([(c + 0.04 * rng.normal(size=c.shape)) * disc for c in views + dots]).astype(np.float32)
    conc = dot_concentration(imgs, apix, 180.0)
    assert (conc[:5] < 0.7).all() and (conc[5:] > 0.9).all(), conc
    sc = class_scores(imgs, apix, 180.0, particles=[300] * 7, res_a=[12, 12, 13, 12, 14, 9, 9])
    assert not sc["keep"][5:].any() and all(r == "dot" for r in sc["reason"][5:]), sc["reason"]
    assert sc["keep"][:5].all(), sc["reason"]
