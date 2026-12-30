# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D limit_tilt_deg (RELION's --limit_tilt): the band of view directions searched. Geometry (tilt = RELION's
second Euler angle, cos tilt = A[2, 2]; the band is the same set for every Cn / Dn copy of a pose), the global grid
shrinks to the band's share of the sphere, T / O / I accepted (a pose inside when any copy is; a wide band excludes
nothing), refusal of |X| >= 90, and a phantom refinement whose found poses all lie in the band (side views kept, top
views moved to its edge). Its own edges, symmetry copies and helical: tests/test_view_limit.py. CPU, ~2 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_tilt_limit.py
"""
import math
from types import SimpleNamespace

import pytest
import torch

from celeris import abinitio as ab
from celeris import jobs, uimeta
from celeris.engine import Optics, ctf_2d, freqs, ft_resize, soft_circle

B, APIX, DIAM = 48, 4.0, 120.0
BOX_A = B * APIX
QUIET = dict(log=lambda *a: None)


class _Loaded:
    """What refine_particles reads of a loaded Classifier2D (as tests/test_noise_start.py)."""

    def __init__(self, x, ctf_p, optics):
        self.dev, self.bmax, self.box_a = torch.device("cpu"), B, BOX_A
        self.ctf_p, self.optics = ctf_p, optics
        self.p = SimpleNamespace(diameter_a=DIAM, image_mask_a=-1.0)
        self.radius_a = DIAM / 2
        self.devs = [self.dev]
        self.X = torch.fft.rfft2(x * soft_circle(B, 0.85 * B / 2, 0.15 * B / 2, "cpu"), norm="forward")

    def _fetch(self, idx, dev, b):
        return ft_resize(self.X[torch.as_tensor(idx)].to(dev), b)

    def _fetch_align(self, idx, dev, b, **kw):
        x = self._fetch(idx, dev, b)
        m = soft_circle(b, 1.5 * self.radius_a / (BOX_A / b), 0.05 * b, dev)
        return torch.fft.rfft2(torch.fft.irfft2(x, s=(b, b), norm="forward") * m, norm="forward")


def _blobs(seed=4, n=24, spread=8.0):
    """An asymmetric phantom: Gaussian blobs inside the particle radius."""
    g = torch.Generator().manual_seed(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    for _ in range(n):
        c, s = torch.randn(3, generator=g) * spread / APIX * 2, 1.0 + 1.0 * torch.rand(1, generator=g)
        v += torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
    return v * ((x * x + y * y + z * z) < (0.8 * DIAM / 2 / APIX) ** 2).float()


def _random_rot(n, seed):
    g = torch.Generator().manual_seed(seed)
    return ab.euler_to_matrix(torch.rand(n, generator=g) * 360,
                              torch.rad2deg(torch.acos(1 - 2 * torch.rand(n, generator=g))), torch.rand(n, generator=g) * 360)


def test_defaults_and_form():
    assert jobs.Refine3DSettings().limit_tilt_deg == 0.0
    assert "limit_tilt_deg" in uimeta.TYPES["Refine3D"]["fields"]
    assert ab.tilt_limit_check(0.0) == 0.0


def test_band_geometry_and_share():
    A = _random_rot(20000, 1)
    _, tilt, _ = ab.matrix_to_euler(A)
    for x in (30.0, -30.0, 60.0, -15.0):
        inside = ab.tilt_inside(A, x)
        want = (tilt >= x) & (tilt <= 180 - x) if x > 0 else (tilt <= -x) | (tilt >= 180 + x)
        assert float((inside == want).float().mean()) > 0.999
        # uniform rotations: the share of the sphere
        assert abs(float(inside.float().mean()) - ab.tilt_share(x)) < 0.02, x
    assert abs(ab.tilt_share(30) - math.cos(math.radians(30))) < 1e-9
    assert abs(ab.tilt_share(30) + ab.tilt_share(-30) - 1.0) < 1e-9


@pytest.mark.parametrize("sym", ["C1", "C4", "D2", "D7"])
def test_band_is_the_same_for_every_symmetry_copy(sym):
    """A ~ A g: the tilt of A g is A's (Cn about z) or 180 - A's (the Dn 2-fold about x), so in / out does not depend on
    which copy of a pose is stored."""
    ops = ab.symmetry_ops(sym)
    assert ab.tilt_limit_check(30, ops) == 30.0
    A = _random_rot(2000, 2)
    for x in (30.0, -40.0):
        ref = ab.tilt_inside(A, x)
        for g in ops:
            assert bool((ab.tilt_inside(A @ g, x) == ref).all())


@pytest.mark.parametrize("sym", ["T", "O", "I"])
def test_any_copy_counts_without_a_z_axis(sym):
    """T / O / I: the copies of a pose point in many directions; a pose is inside when any copy is (viewlimit.py), so the
    set is the same for every copy, and a wide band keeps every view (the run says so). |X| >= 90 stays refused."""
    from celeris.viewlimit import ViewLimit
    assert ab.tilt_limit_check(30, ab.symmetry_ops(sym)) == 30.0
    lim = ViewLimit.of(30.0, sym)
    A = _random_rot(2000, 4)
    ref = lim.allowed(A)
    for g in ab.symmetry_ops(sym):
        assert bool((lim.allowed(A @ g) == ref).all())
    assert lim.share() > ab.tilt_share(30.0) + 0.05
    with pytest.raises(ValueError):
        ab.tilt_limit_check(95)


def test_global_grid_shrinks_by_the_band_share():
    full = ab.global_grid(6.0)
    for x in (30.0, -30.0):
        part = ab.global_grid(6.0, tilt_limit=x)
        assert bool(ab.tilt_inside(part, x).all())
        assert abs(len(part) / len(full) - ab.tilt_share(x)) < 0.02, (x, len(part) / len(full))
    ops = ab.symmetry_ops("D2")
    au, au_l = ab.global_grid(6.0, ops), ab.global_grid(6.0, ops, 30.0)
    assert abs(len(au_l) / len(au) - ab.tilt_share(30.0)) < 0.04


def test_snap_moves_only_poses_outside_to_the_edge():
    A = _random_rot(500, 3)
    A2, moved = ab.snap_tilt(A, 30.0)
    assert bool(ab.tilt_inside(A2, 30.0).all())
    assert bool((A2[~moved] == A[~moved]).all())
    _, t2, _ = ab.matrix_to_euler(A2[moved])
    edge = torch.minimum((t2 - 30).abs(), (t2 - 150).abs())
    assert float(edge.max()) < 0.2
    A3, moved3 = ab.snap_tilt(A, -20.0)
    assert bool(ab.tilt_inside(A3, -20.0).all()) and int(moved3.sum()) > 0.8 * len(A)


def _simulate(n_side=100, n_top=30, noise=0.6, seed=1):
    """Particles of the phantom: n_side at side views (tilt 50-130), n_top at top / bottom views (tilt < 12 or > 168)."""
    v = _blobs()
    V = ab.Volume(B, "cpu")
    V.set_real(v)
    g = torch.Generator().manual_seed(seed)
    n = n_side + n_top
    tilt = torch.cat([50 + 80 * torch.rand(n_side, generator=g), 12 * torch.rand(n_top, generator=g)])
    tilt[n_side + n_top // 2:] = 180 - tilt[n_side + n_top // 2:]
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, tilt, torch.rand(n, generator=g) * 360)
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.linspace(10000.0, 20000.0, n)
    ctf_p[:, 5] = 1
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(B, "cpu")
    s = torch.fft.irfft2(V.project(A) * ctf_2d(ctf_p, optics, fy, fx, BOX_A), s=(B, B), norm="forward")
    s = s / s.std()
    x = s + noise * torch.randn(n, B, B, generator=g)
    return x, ctf_p, optics, A, v


def _angle(A1, A2):
    Q = A1.transpose(-1, -2) @ A2
    return torch.rad2deg(torch.arccos(((Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def test_refinement_keeps_every_pose_in_the_band():
    """Starts 4 deg from the truth, a global search before iteration 1, a rescue of all particles before iteration 2:
    with limit_tilt 30 every final pose has tilt 30-150; the side-view particles stay near their truth, the top views
    land in the band. Off, the top views keep their own poses."""
    x, ctf_p, optics, A_true, v = _simulate()
    n = len(x)
    clf = _Loaded(x, ctf_p, optics)
    turn = ab.local_rotations(4.0, 1)[torch.randint(0, 9, (n,), generator=torch.Generator().manual_seed(5))]
    A0 = turn @ A_true
    kw = dict(res_start=16.0, step_start=3.0, step_min=3.0, sym="C1", marginalize=3, **QUIET)
    _, A_on, *_ = ab.refine_particles(clf, torch.arange(n), A0.clone(), torch.zeros(n, 2), [v], limit_tilt=30.0,
                                      n_iter=2, global_at=(1,), global_res=24.0, rescue_frac=1.0, rescue_at=(2,),
                                      rescue_topk=1, rescue_shift=6.0, rescue_res=24.0, **kw)
    rec = ab.refine_particles.last_search_limits
    assert rec["limit_tilt_deg"] == 30.0 and rec["keep"] == "side views"
    assert rec["snapped"] == 30                      # the top views (and none of the side views at 50-130 deg)
    assert bool(ab.tilt_inside(A_on.cpu(), 30.0).all())
    side = torch.arange(n) < 100
    err = _angle(A_on.cpu()[side], A_true[side])
    assert float(err.median()) < 4.0, float(err.median())
    _, A_off, *_ = ab.refine_particles(clf, torch.arange(n), A0.clone(), torch.zeros(n, 2), [v], n_iter=1,
                                       rescue_frac=0.0, **kw)
    assert ab.refine_particles.last_search_limits is None
    assert float(_angle(A_off.cpu()[~side], A_true[~side]).median()) < 6.0     # off: top views found where they are
    assert not bool(ab.tilt_inside(A_off.cpu()[~side], 30.0).any())


def test_top_views_only_and_refusals():
    x, ctf_p, optics, A_true, v = _simulate(n_side=40, n_top=40)
    n = len(x)
    clf = _Loaded(x, ctf_p, optics)
    kw = dict(n_iter=1, res_start=16.0, step_start=3.0, step_min=3.0, rescue_frac=0.0, **QUIET)
    _, A_on, *_ = ab.refine_particles(clf, torch.arange(n), A_true.clone(), torch.zeros(n, 2), [v], sym="C1",
                                      limit_tilt=-20.0, **kw)
    assert bool(ab.tilt_inside(A_on.cpu(), -20.0).all())
    assert ab.refine_particles.last_search_limits["keep"] == "top and bottom views"
    # O: accepted, every final pose has a copy in the band
    from celeris.viewlimit import ViewLimit
    _, A_o, *_ = ab.refine_particles(clf, torch.arange(n), A_true.clone(), torch.zeros(n, 2), [v], sym="O",
                                     limit_tilt=30.0, **kw)
    assert bool(ViewLimit.of(30.0, "O").allowed(A_o.cpu()).all())
    assert ab.refine_particles.last_search_limits["sym"] == "O"
    with pytest.raises(ValueError):
        ab.refine_particles(clf, torch.arange(n), A_true.clone(), torch.zeros(n, 2), [v], sym="C1", limit_tilt=95.0, **kw)


def test_search_grid_is_made_once_per_step_and_group(monkeypatch):
    """global_search's grid is kept between searches of the same step and operators (the projection-matching rounds
    ask for it ~250 times a run): the same orientations as global_grid makes, made once; a view limit is never kept."""
    ab._GRID_KEPT.clear()
    made = []
    real = ab.global_grid
    monkeypatch.setattr(ab, "global_grid", lambda *a, **k: (made.append(a[0]), real(*a, **k))[1])
    ops = ab.symmetry_ops("D2")
    g1 = ab._search_grid(12.0, ops, 0.0, "cpu")
    g2 = ab._search_grid(12.0, ops.clone(), 0.0, "cpu")
    assert g2 is g1 and len(made) == 1
    assert torch.equal(g1, real(12.0, ops, 0.0, "cpu", refine=True))
    g3 = ab._search_grid(12.0, None, 0.0, "cpu")                    # another group: made again
    assert len(made) == 2 and torch.equal(g3, real(12.0, None, 0.0, "cpu", refine=True)) and len(g3) > len(g1)
    assert len(ab._search_grid(15.0, None, 0.0, "cpu")) < len(g3) and len(made) == 3
    lim = ab._search_grid(15.0, None, 30.0, "cpu")                  # a view limit: never kept, nor replaces the kept one
    assert torch.equal(lim, real(15.0, None, 30.0, "cpu", refine=True)) and len(made) == 4
    assert ab._search_grid(15.0, None, 0.0, "cpu") is ab._GRID_KEPT["cpu"][1] and len(made) == 4
