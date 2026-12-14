# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical sub-symmetry relaxation (Refine3D helical_relax_k): the screw moves of a segment's pose and of a map agree
(helical.screw_move_poses / screw_map), the filament vote ties a filament's registers by its segments' spacing
(helical.register_vote), and the settings are refused where they cannot run. CPU, seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_helical_relax.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import helical as hx
from celeris.engine import TWO_PI, freqs

BOX, APIX, RISE, TWIST = 48, 4.0, 22.0, 60.0
UNIT = np.array([[38, 0, 0], [30, 12, 6], [44, -8, -5], [24, -10, 3], [35, 5, -9]], float)
EXTRA = np.array([[50, 14, 6]], float)


def _helix(cls):
    """The helix with the extra blob on the subunits k with k % 2 == cls (cls None: on none)."""
    pts, w = [], []
    for k in range(-12, 13):
        a = math.radians(k * TWIST)
        c, s = math.cos(a), math.sin(a)
        for u, wt in [(p, 1.0) for p in UNIT] + ([(p, 1.0) for p in EXTRA] if cls is not None and k % 2 == cls else []):
            pts.append([c * u[0] - s * u[1], s * u[0] + c * u[1], u[2] + k * RISE])
            w.append(wt)
    return hx.points_to_map(np.asarray(pts), BOX, APIX, 6.0, weights=np.asarray(w), dev=torch.device("cpu"))


def _images(vol, A, t):
    dev = torch.device("cpu")
    V = ab.Volume(BOX, dev)
    V.set_real(vol)
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
    return torch.fft.irfft2(V.project(A) * e, s=(BOX, BOX), norm="forward")


def _ncc(a, b, r=12):
    c = torch.arange(BOX) - BOX // 2
    m = (c[:, None] ** 2 + c[None, :] ** 2) <= r * r
    x, y = a[:, m], b[:, m]
    x, y = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
    return (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1))


def test_screw_moves_of_poses_and_maps_agree():
    """The helix with the feature on odd subunits at pose (A, t) gives the image the helix with it on even subunits
    gives at the pose moved by one subunit (inside the central disk the box's ends do not reach); the map moved by
    one subunit is the odd helix."""
    g = torch.Generator().manual_seed(0)
    n = 6
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, 90 + torch.randn(n, generator=g) * 3,
                           torch.rand(n, generator=g) * 360).float()
    t = torch.randn(n, 2, generator=g) * 2
    T0, T1 = _helix(0), _helix(1)
    ref = _images(T1, A, t)
    stay = _ncc(ref, _images(T0, A, t))
    for j in (1, -1):
        A2, t2 = hx.screw_move_poses(A, t, RISE, TWIST, j)
        moved = _ncc(ref, _images(T0, A2, t2))
        assert bool((moved > 0.99).all()) and bool((moved > stay + 0.02).all()), (moved, stay)
    m1 = hx.screw_map(T0, APIX, RISE, TWIST, 1)
    c = BOX // 2
    sl = slice(c - 10, c + 10)                                  # (the box's z ends are filled from its border)
    d = float(((m1 - T1)[sl] ** 2).sum() / (T1[sl] ** 2).sum())
    assert d < 0.02, d


def test_register_vote_ties_a_filament_by_its_spacing():
    """Two registers (k = 2), segments every 3 subunits: along a filament the register that puts one class of subunit
    at every centre alternates from segment to segment. Each segment's own scores are noisy (a third favour the
    wrong register); the filament's summed scores choose the consistent pattern for all of its segments."""
    k, rise = 2, RISE
    rng = np.random.default_rng(1)
    n_fil, per = 6, 12
    fil = np.repeat(np.arange(n_fil), per)
    seg = np.tile(np.arange(per), n_fil)
    track = seg * 3 * rise
    off = rng.integers(0, 2, n_fil)[fil]
    j_true = (seg * 3 + off) % 2                                # the register that puts class 0 at each centre
    ll = torch.zeros(len(fil), k)
    good = torch.as_tensor(rng.random(len(fil)) > 0.33)
    for i in range(len(fil)):
        right = int(j_true[i]) if good[i] else 1 - int(j_true[i])
        ll[i, right] = 1.0
    a0 = torch.zeros(len(fil))
    j, over = hx.register_vote(ll, a0, track, fil, rise, k)
    for f in range(n_fil):
        sel = fil == f
        agree = (j.numpy()[sel] == j_true[sel]).mean()
        assert agree in (0.0, 1.0), agree                       # one consistent pattern per filament (k = 2: 0 or 1)
    assert float((j.numpy() == j_true).mean()) == 1.0           # the right one: most segments favour it
    assert 0.2 < over < 0.5                                     # the noisy third overruled
    j_seg, none = hx.register_vote(ll, a0, None, None, rise, k)
    assert none is None and torch.equal(j_seg, ll.argmax(1))


def test_helical_relax_settings_are_refused_where_they_cannot_run():
    from celeris.jobs import Refine3DSettings, check_refine3d
    with pytest.raises(ValueError, match="helical refinement"):
        check_refine3d(Refine3DSettings(helical_relax_k=2))
    base = dict(helical_rise_a=22.0, helical_twist_deg=60.0)
    with pytest.raises(ValueError, match="2 .. 12"):
        check_refine3d(Refine3DSettings(helical_relax_k=13, **base))
    with pytest.raises(ValueError, match="filament or segment"):
        check_refine3d(Refine3DSettings(helical_relax_k=2, helical_relax_vote="random", **base))
    check_refine3d(Refine3DSettings(helical_relax_k=2, **base))


def test_register_vote_tilt_and_segments_without_a_filament():
    """A tilted filament's track (image plane) is sin(tilt) times the distance along the axis: with sin_tilt the vote
    finds the same consistent pattern as the untilted one; segments without a filament (id -1) keep their own best."""
    k, rise = 3, RISE
    rng = np.random.default_rng(2)
    per = 15
    seg = np.arange(per)
    j_true = (seg * 4) % k                                      # segments every 4 subunits, k = 3
    ll = torch.zeros(per, k)
    for i in range(per):
        ll[i, int(j_true[i]) if rng.random() > 0.3 else int((j_true[i] + 1) % k)] = 1.0
    s_t = 0.6
    j, _ = hx.register_vote(ll, torch.zeros(per), seg * 4 * rise * s_t, np.zeros(per, int), rise, k,
                            sin_tilt=torch.full((per,), s_t))
    assert float((j.numpy() == j_true).mean()) == 1.0
    j_none, _ = hx.register_vote(ll, torch.zeros(per), seg * 4 * rise, np.full(per, -1), rise, k)
    assert torch.equal(j_none, ll.argmax(1))                     # no filament: each its own best
