# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Whole vesicles from the circle accumulator (vesiclefit.py) and their closed contours in membranes2d.trace."""
import math

import numpy as np
import torch

from celeris import membranes2d as m2
from celeris import vesiclefit as vf
from test_membranes2d import vesicle_image


def _vesicle_curves(mm):
    return [c for c in mm.curves if c.get("grouped") and c["arc_deg"] > 300]


def test_fit_ellipse_recovers_an_ellipse():
    t = np.linspace(0, 2 * math.pi, 80, endpoint=False)
    a, b, phi = 40.0, 28.0, 0.5
    P = np.c_[100 + a * np.cos(t) * math.cos(phi) - b * np.sin(t) * math.sin(phi),
              60 + a * np.cos(t) * math.sin(phi) + b * np.sin(t) * math.cos(phi)]
    cx, cy, a_, b_, phi_ = vf.fit_ellipse(P)
    assert abs(cx - 100) < 0.01 and abs(cy - 60) < 0.01 and abs(a_ - a) < 0.01 and abs(b_ - b) < 0.01
    assert abs(math.remainder(phi_ - phi, math.pi)) < 0.01
    assert vf.fit_ellipse(np.c_[np.arange(10.0), 2 * np.arange(10.0)]) is None       # a line is no ellipse


def test_faint_vesicle_traced_as_one_closed_contour():
    # noise twice the rim's contrast: the local tracer breaks the rim, the accumulator adds it up all round
    img = vesicle_image(noise=2.2, seed=5)
    mm = m2.trace(img, 2.0)
    ves = _vesicle_curves(mm)
    assert len(ves) == 1, [(c["radius_a"], c["arc_deg"]) for c in mm.curves]
    c = ves[0]
    assert abs(c["radius_a"] - 500) < 25 and math.hypot(c["cx_a"] - 1000, c["cy_a"] - 1100) < 25, c
    assert c["sides"] == "circle" and c["peak"] >= 1.0
    s = mm.curve == mm.curves.index(c)
    r = np.hypot(mm.xy_a[s, 0] - 1000, mm.xy_a[s, 1] - 1100)
    assert np.std(r) < 15 and abs(np.median(r) - 500) < 25
    out = np.degrees(np.arctan2(mm.xy_a[s, 1] - 1100, mm.xy_a[s, 0] - 1000)) % 360     # outward normals
    assert np.median(np.abs((mm.normal_deg[s] - out + 180) % 360 - 180)) < 10


def test_two_overlapping_vesicles_and_a_rim_cut_by_the_border():
    a = vesicle_image(n=1024, cx=700.0, cy=900.0, r_a=330.0, noise=1.0, seed=1)
    b = vesicle_image(n=1024, cx=1250.0, cy=1000.0, r_a=330.0, noise=0.0, seed=2)
    img = a + b - a.mean()                                     # centres 560 A apart: the circles cross
    mm = m2.trace(img, 2.0)
    centres = sorted((round(c["cx_a"]), round(c["cy_a"])) for c in _vesicle_curves(mm))
    assert len(centres) == 2, centres
    assert math.hypot(centres[0][0] - 700, centres[0][1] - 900) < 25
    assert math.hypot(centres[1][0] - 1250, centres[1][1] - 1000) < 25
    # a vesicle whose centre is outside the micrograph: the part inside is traced, nothing is invented outside
    cut = vesicle_image(n=1024, cx=100.0, cy=1000.0, r_a=420.0, seed=3)
    mc = m2.trace(cut, 2.0)
    v = _vesicle_curves(mc) or [c for c in mc.curves if c["radius_a"] > 300]
    assert v and abs(v[0]["radius_a"] - 420) < 30
    assert np.all(mc.xy_a[:, 0] <= 2048 + 1) and np.all(mc.xy_a[:, 0] >= 0)


def test_no_vesicle_in_noise_and_the_option_turns_it_off():
    noise = torch.randn(1024, 1024, generator=torch.Generator().manual_seed(11))
    assert sum(c["length_a"] for c in m2.trace(noise, 2.0).curves) < 600
    img = vesicle_image(noise=2.2, seed=5)
    assert not _vesicle_curves(m2.trace(img, 2.0, p=m2.TraceParams(vesicles=False, group_arcs=False)))


def test_dedupe_keeps_a_vesicle_once_and_drops_a_ring_in_its_lumen():
    def cand(cx, cy, r, cov, obj=3.0):
        n = int(2 * r)                                  # (samples along the rim: a longer rim carries more evidence)
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return dict(cx=cx, cy=cy, a=r, b=r, phi=0.0, coverage=cov, objective=obj, mean_z=4.0, seen=1.0,
                    zr=np.full(n, 4.0), pts=np.c_[cx + r * np.cos(t), cy + r * np.sin(t)], ang=t, ok=np.ones(n, bool))
    big, twin, lumen, other = cand(100, 100, 80, 1.0), cand(102, 99, 79, 0.95), cand(95, 110, 30, 0.6), cand(300, 100, 40, 0.8)
    out = vf.dedupe([lumen, twin, big, other], 4.0)
    assert big in out and other in out and twin not in out and lumen not in out


def test_rim_points_follow_the_ridge():
    n = 100
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    c = dict(zr=np.full(n, 4.0), pts=np.c_[50 + 20 * np.cos(t), 50 + 20 * np.sin(t)], ang=t, ok=np.ones(n, bool),
             off=np.full(n, 1.5))
    P, ang = vf.rim_points(c, 4.0, 4.0)
    r = np.hypot(P[:, 0] - 50, P[:, 1] - 50)
    assert np.allclose(r, 21.5, atol=0.2) and len(P) >= 36


def test_votes_of_a_vesicle_mostly_outside_the_frame_are_scored_by_the_part_inside():
    # the same ring (radius 50 px) with its centre inside the frame and with it 5 px outside the border (about 45 % of
    # the circle in the frame): the votes are per whole circumference, so the cut ring is divided by its share inside
    n = 160
    yy, xx = np.mgrid[:n, :n].astype(np.float32)

    def peak(cx, cy, r=50.0):
        d = np.hypot(xx - cx, yy - cy)
        z = torch.tensor(3.0 * np.exp(-0.5 * ((d - r) / 1.5) ** 2))
        ang = torch.tensor(np.arctan2(yy - cy, xx - cx), dtype=torch.float32)
        out = vf.vote(z, ang, np.array([r]), floor=0.0)
        k = int(np.argmin(np.hypot(out[0] - cx, out[1] - cy)))
        assert np.hypot(out[0, k] - cx, out[1, k] - cy) <= 3
        return out[3, k]
    whole, cut = peak(80.0, 80.0), peak(-5.0, 80.0)
    assert cut > 0.6 * whole, (whole, cut)


def test_ring_contrast_is_high_on_a_bilayer_and_low_in_texture():
    n = 200
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    d = np.hypot(xx - 100, yy - 100)
    ring = 3.0 * np.exp(-0.5 * ((d - 60) / 1.5) ** 2)
    rng = np.random.default_rng(0)
    texture = 1.5 + 0.0 * ring + rng.normal(0, 0.3, ring.shape).astype(np.float32)
    ang = np.arctan2(yy - 100, xx - 100).astype(np.float32)


    def contrast(img):
        F = vf.Field(np.asarray(img), ang, None)
        zr, pts, an, seen, off = vf.rim_evidence(F, 100.0, 100.0, 60.0, 60.0, 0.0, 4.0)
        cand = dict(cx=100.0, cy=100.0, a=60.0, b=60.0, phi=0.0, zr=zr, pts=pts, ang=an, ok=seen, off=off)
        return vf.ring_contrast(F, cand, 4.0)
    hi, lo = contrast(ring), contrast(texture)
    assert hi > 2.0 and abs(lo) < 0.5, (hi, lo)
