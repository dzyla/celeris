# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The views searched with their own edges and symmetry copies (viewlimit.py, refine_particles(limit_tilt=ViewLimit),
Refine3D / HeteroRefine / LocalRefine limit_tilt_deg + limit_tilt_min_deg / _max_deg; tests/test_tilt_limit.py has the
plain limit_tilt_deg): RELION's --limit_tilt sets, symmetry copies of an allowed view allowed, poses outside moved to the
nearest allowed view, the global search's grid filtered and refined for narrow caps, moved starts searched again,
HeteroRefine / LocalRefine limits, and two synthetic refinements - top views that are noise kept out of the map without
making it worse, and a D2 particle whose views lie outside the limit while their copies lie inside it. CPU, ~20 s.

    CELERIS_DEVICE=cpu pytest -q tests/test_view_limit.py
"""
from types import SimpleNamespace

import pytest
import torch

from celeris import abinitio as ab
from celeris import jobs, uimeta, viewlimit as vl
from celeris.engine import Optics, ctf_2d, freqs, ft_resize, soft_circle

B, APIX, DIAM = 48, 4.0, 120.0
BOX_A = B * APIX
QUIET = dict(log=lambda *a: None)


class _Loaded:
    """What refine_particles reads of a loaded Classifier2D (3D jobs' box-edge window, alignment circle)."""

    def __init__(self, x, ctf_p, optics):
        self.dev, self.bmax, self.box_a = torch.device("cpu"), B, BOX_A
        self.ctf_p, self.optics = ctf_p, optics
        self.p = SimpleNamespace(diameter_a=DIAM, image_mask_a=-1.0)
        self.radius_a = DIAM / 2
        self.devs = [self.dev]
        self.X = torch.fft.rfft2(x * soft_circle(B, 0.85 * B / 2, 0.15 * B / 2, "cpu"), norm="forward")

    def _fetch(self, idx, dev, b):
        return ft_resize(self.X[torch.as_tensor(idx)].to(dev), b)

    def _fetch_align(self, idx, dev, b):
        x = self._fetch(idx, dev, b)
        m = soft_circle(b, 1.5 * self.radius_a / (BOX_A / b), 0.05 * b, dev)
        return torch.fft.rfft2(torch.fft.irfft2(x, s=(b, b), norm="forward") * m, norm="forward")


def _blobs(sym="C1", seed=3, n=14, spread=4.5):
    """Gaussian blobs (and their copies under the point group: a map with that symmetry)."""
    g = torch.Generator().manual_seed(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    ops = ab.symmetry_ops(sym).float()
    v = torch.zeros(B, B, B)
    for _ in range(n):
        c0, s = torch.randn(3, generator=g) * spread, 1.3 + 1.2 * torch.rand(1, generator=g)
        for S in ops:
            c = S @ c0
            v += torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
    return v * ((x * x + y * y + z * z) < (0.8 * DIAM / 2 / APIX) ** 2).float()


def _uniform_poses(n, seed):
    g = torch.Generator().manual_seed(seed)
    rot = torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.acos(1 - 2 * torch.rand(n, generator=g)))
    psi = torch.rand(n, generator=g) * 360
    return rot, tilt, psi


def _images(v, A, noise, seed=1):
    n = len(A)
    V = ab.Volume(B, "cpu")
    V.set_real(v)
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.linspace(10000.0, 22000.0, n)[torch.randperm(n, generator=torch.Generator().manual_seed(seed))]
    ctf_p[:, 5] = 1
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(B, "cpu")
    s = torch.fft.irfft2(V.project(A) * ctf_2d(ctf_p, optics, fy, fx, BOX_A), s=(B, B), norm="forward")
    s = s / s.std()
    return s + noise * torch.randn(s.shape, generator=torch.Generator().manual_seed(seed + 100)), ctf_p, optics


def _tilt(A):
    return torch.rad2deg(torch.arccos(A[..., 2, 2].clamp(-1, 1)))


def _cc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


# ---- the limit itself

def test_relion_limit_tilt_sets():
    """side lo = L, hi = 180 - L is RELION's --limit_tilt L > 0 (|tilt folded to -90..90| >= L), top its L < 0."""
    rot, tilt, psi = _uniform_poses(4000, 1)
    A = ab.euler_to_matrix(rot, tilt, psi)
    folded = torch.where(tilt > 90, tilt - 180, tilt).abs()
    for L in (30.0, 60.0):
        side = vl.ViewLimit("side", L, 180 - L).allowed(A)
        top = vl.ViewLimit("top", L, 180 - L).allowed(A)
        far = (folded - L).abs() > 0.1                      # (the tolerance band at the boundary)
        assert torch.equal(side[far], (folded >= L)[far])
        assert torch.equal(top[far], (folded <= L)[far])
    # the share of the sphere: 1 - cos(lo) on each cap
    assert abs(float(vl.ViewLimit("side", 30, 150).allowed(A).float().mean()) - 0.866) < 0.02


@pytest.mark.parametrize("sym, mode, lo, hi", [("D2", "side", 20, 80), ("C4", "top", 40, 150), ("D3", "top", 15, 100),
                                               ("O", "side", 60, 120)])
def test_symmetry_copies_of_an_allowed_view_are_allowed(sym, mode, lo, hi):
    rot, tilt, psi = _uniform_poses(3000, 2)
    A = ab.euler_to_matrix(rot, tilt, psi)
    lim = vl.ViewLimit(mode, lo, hi, sym)
    ok = lim.allowed(A)
    for S in ab.symmetry_ops(sym).float():
        assert torch.equal(lim.allowed(A @ S), ok)
    if sym.startswith("D"):     # a 2-fold takes tilt to 180 - tilt: more allowed than in C1
        assert float(ok.float().mean()) > float(vl.ViewLimit(mode, lo, hi).allowed(A).float().mean())


@pytest.mark.parametrize("sym, mode, lo, hi", [("C1", "side", 30, 150), ("C1", "top", 30, 150), ("D2", "side", 20, 80),
                                               ("C1", "side", 75, 105)])
def test_snap_moves_only_poses_outside_to_the_nearest_edge(sym, mode, lo, hi):
    rot, tilt, psi = _uniform_poses(3000, 3)
    A = ab.euler_to_matrix(rot, tilt, psi)
    lim = vl.ViewLimit(mode, lo, hi, sym)
    A2, moved = lim.snap(A)
    assert torch.equal(moved, ~lim.allowed(A))
    assert bool(lim.allowed(A2).all())
    assert torch.allclose(A2[~moved], A[~moved])
    # orthonormal, and the moved view lands at a boundary (+ SNAP_IN_DEG) of the copy it was moved in
    assert torch.allclose(A2 @ A2.transpose(1, 2), torch.eye(3).expand(len(A2), 3, 3), atol=1e-4)
    t2 = torch.rad2deg(torch.arccos((A2[moved][:, 2, :] @ ab.symmetry_ops(sym).float()[:, :, 2].T).clamp(-1, 1)))
    edge = torch.minimum((t2 - lo).abs(), (t2 - hi).abs()).min(1).values
    assert float(edge.max()) < vl.SNAP_IN_DEG + 0.05
    if sym == "C1":             # in C1 only the tilt changes: the view moves along its meridian, psi stays
        r0, _, p0 = ab.matrix_to_euler(A[moved])
        r1, _, p1 = ab.matrix_to_euler(A2[moved])
        dr = torch.remainder(r1 - r0 + 180, 360) - 180
        dp = torch.remainder(p1 - p0 + 180, 360) - 180
        keep = (_tilt(A[moved]) > 1) & (_tilt(A[moved]) < 179)      # (rot / psi undefined at the poles)
        assert float(dr[keep].abs().max()) < 0.05 and float(dp[keep].abs().max()) < 0.05


def test_settings_and_edges():
    """limit_tilt_deg alone is RELION's band; the optional edges replace one or both of its edges (asymmetric caps), its
    sign still the mode; edges without a limit, crossed edges and caps too small to search are refused at make time."""
    from celeris.subtract import LocalRefineSettings
    for S in (jobs.Refine3DSettings, jobs.HeteroRefineSettings, LocalRefineSettings):
        s0 = S()
        assert (s0.limit_tilt_deg, s0.limit_tilt_min_deg, s0.limit_tilt_max_deg) == (0.0, 0.0, 0.0)
        assert vl.from_settings(s0) is None
    R = jobs.Refine3DSettings
    lim = vl.from_settings(R(limit_tilt_deg=30), "D2")
    assert (lim.mode, lim.lo, lim.hi, lim.sym, lim.x) == ("side", 30.0, 150.0, "D2", 30.0)
    lim = vl.from_settings(R(limit_tilt_deg=30, limit_tilt_max_deg=120))
    assert (lim.mode, lim.lo, lim.hi) == ("side", 30.0, 120.0)
    lim = vl.from_settings(R(limit_tilt_deg=-20, limit_tilt_min_deg=10))
    assert (lim.mode, lim.lo, lim.hi) == ("top", 10.0, 160.0)
    rec = lim.record()
    assert rec["limit_tilt_deg"] == -20.0 and rec["keep"] == "top and bottom views"
    assert rec["tilt_ranges_deg"] == [[0.0, 10.0], [160.0, 180.0]]
    for bad in (dict(limit_tilt_min_deg=20), dict(limit_tilt_deg=95), dict(limit_tilt_deg=30, limit_tilt_min_deg=100,
                                                                             limit_tilt_max_deg=90),
                dict(limit_tilt_deg=-3)):
        with pytest.raises(ValueError):
            vl.check_settings(R(**bad))
    with pytest.raises(ValueError):
        jobs.check_refine3d(R(limit_tilt_deg=30, limit_tilt_min_deg=150, limit_tilt_max_deg=30))
    for t in ("Refine3D", "HeteroRefine", "LocalRefine"):
        for k in ("limit_tilt_deg", "limit_tilt_min_deg", "limit_tilt_max_deg"):
            assert k in uimeta.TYPES[t]["fields"], (t, k)
            assert uimeta.TYPES[t]["fields"][k]["section"] == uimeta.S_POSE, (t, k)


def test_a_symmetric_viewlimit_is_the_plain_band():
    """ViewLimit.of(X) in C1, Cn and Dn keeps exactly the poses tilt_inside(A, X) keeps (the limit before the edges)."""
    rot, tilt, psi = _uniform_poses(5000, 4)
    A = ab.euler_to_matrix(rot, tilt, psi)
    for sym in ("C1", "C4", "D2"):
        for x in (30.0, -40.0, 75.0):
            lim = vl.ViewLimit.of(x, sym)
            far = (torch.minimum((tilt - abs(x)).abs(), (tilt - 180 + abs(x)).abs()) > 0.01)
            assert torch.equal(lim.allowed(A)[far], ab.tilt_inside(A, x)[far]), (sym, x)
            assert ab.tilt_inside(A, lim).shape == (len(A),)
    assert abs(ab.tilt_share(vl.ViewLimit.of(30.0)) - ab.tilt_share(30.0)) < 1e-9


def test_global_search_returns_only_allowed_views():
    """The grid is filtered: every pose found lies inside the limit, and particles whose true view is allowed find it."""
    v = _blobs(seed=5)
    rot, tilt, psi = _uniform_poses(160, 5)
    A = ab.euler_to_matrix(rot, tilt, psi)
    x, ctf_p, optics = _images(v, A, noise=0.3)
    clf = _Loaded(x, ctf_p, optics)
    V = ab.Volume(B, "cpu")
    V.set_real(v)
    lim = vl.ViewLimit("side", 40, 140)
    half = torch.arange(len(A)) % 2
    Ag, _, _ = ab.global_search(clf, torch.arange(len(A)), torch.eye(3).expand(len(A), 3, 3), torch.zeros(len(A), 2),
                                [V, V], half, 16.0, 7.5, tilt_limit=lim, log=QUIET["log"])
    assert bool(lim.allowed(Ag).all())
    inside = lim.allowed(A)
    Q = A.transpose(1, 2) @ Ag
    err = torch.rad2deg(torch.arccos(((Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    assert float((err[inside] < 12).float().mean()) > 0.85


def test_narrow_caps_are_sampled_finely():
    """A coarse global search (15 deg) under a narrow top cap (tilt <= 20 or >= 160: 6 % of the sphere) refines its
    directions instead of keeping one or two: particles whose true view is in the caps find it; a cap too small to
    search is refused when the settings are checked."""
    v = _blobs(seed=6)
    rot, tilt, psi = _uniform_poses(400, 8)
    lim = vl.ViewLimit("top", 20, 160)
    A = ab.euler_to_matrix(rot, tilt, psi)
    sel = lim.allowed(A)
    A = A[sel]
    x, ctf_p, optics = _images(v, A, noise=0.3, seed=2)
    clf = _Loaded(x, ctf_p, optics)
    V = ab.Volume(B, "cpu")
    V.set_real(v)
    n = len(A)
    Ag, _, _ = ab.global_search(clf, torch.arange(n), torch.eye(3).expand(n, 3, 3), torch.zeros(n, 2), [V, V],
                                torch.arange(n) % 2, 16.0, 15.0, tilt_limit=lim, log=QUIET["log"])
    assert bool(lim.allowed(Ag).all())
    Q = A.transpose(1, 2) @ Ag
    err = torch.rad2deg(torch.arccos(((Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    assert float((err < 12).float().mean()) > 0.8, err
    with pytest.raises(ValueError):
        vl.check("top", 3, 177)                 # 0.14 % of the sphere
    with pytest.raises(ValueError):
        vl.check("side", 0, 4)


def test_review_findings_on_the_plain_limit(tmp_path):
    """snap_tilt with a side band narrower than its edge margin (89.98: the pose went to 90.03, outside) lands inside;
    a grid the limit leaves empty is a ValueError naming the limit, not an IndexError; the figure takes a number and a
    record (edges on the map and the bars, the mode in the subtitle)."""
    A = ab.euler_to_matrix(*_uniform_poses(300, 9))
    A2, moved = ab.snap_tilt(A, 89.98)
    assert bool(moved.any()) and bool(ab.tilt_inside(A2, 89.98).all())
    with pytest.raises(ValueError, match="view limit"):
        ab.global_grid(20.0, tilt_limit=-0.5, refine=True)
    with pytest.raises(ValueError):
        ab.tilt_limit_check(-0.5)                       # (refused before any search: 0.004 % of the sphere)
    from celeris import plots3d
    rot, tilt, _ = (x.numpy() for x in ab.matrix_to_euler(A))
    rec = dict(vl.ViewLimit.of(-30.0, "C1", 20.0).record(), snapped=12, searched_again=12, searched_again_took=5)
    for lim in (30.0, -30.0, rec):
        plots3d.views_figure(str(tmp_path / "views.png"), rot, tilt, "t", {}, limit_tilt=lim)
    assert plots3d._limit_edges(rec) == ("top", 20.0, 150.0) and plots3d._limit_edges(-30.0) == ("top", 30.0, 150.0)
    assert plots3d._limit_edges({"limit_tilt_deg": 40.0}) == ("side", 40.0, 140.0)     # a record made before the edges


def test_grid_caps_and_preferred_edges():
    """Narrow limits refine the grid to about the unlimited count, never more; a top cap with its edge at the pole is
    no cap (snap never goes there), a cap too small to search is refused; a helical snap takes the edge inside the
    helical range."""
    full = len(ab.global_grid(6.0))
    for x in (-59.0, -40.0, 80.0, -61.0):
        g = len(ab.global_grid(6.0, tilt_limit=x, refine=True))
        assert 0.4 * full < g < 1.15 * full, (x, g / full)
    assert len(ab.global_grid(6.0, tilt_limit=30.0, refine=True)) == len(ab.global_grid(6.0, tilt_limit=30.0))
    lim = vl.ViewLimit.of(-30.0, "C1", 0.0, 180.0)              # top cap only: tilt <= 30 (the bottom edge at the pole)
    A = ab.euler_to_matrix(*_uniform_poses(400, 10))
    A2, moved = lim.snap(A)
    t2 = _tilt(A2[moved])
    assert bool(moved.any()) and float(t2.max()) < 30.1 and bool(lim.allowed(A2).all())
    with pytest.raises(ValueError, match="cap"):
        vl.check("top", 30, 179.5)                              # a 0.002 % bottom cap
    top = vl.ViewLimit("top", 76, 110)                          # helical range 75-105: a pose at 100 goes to 75.95
    A = ab.euler_to_matrix(torch.tensor([10.0]), torch.tensor([100.0]), torch.tensor([20.0]))
    assert float(_tilt(top.snap(A)[0])[0]) > 109.9
    assert abs(float(_tilt(top.snap(A, prefer=(75.0, 105.0))[0])[0]) - 75.95) < 0.02


def test_a_row_the_limit_empties_keeps_its_scores():
    ll = torch.tensor([[[[1.0, 2.0], [3.0, 0.5]]], [[[1.0, 2.0], [3.0, 0.5]]]])          # (2, 1, 2, 2)
    ex = torch.tensor([[[[False], [True]]], [[[True], [True]]]])
    out = ab._mask_keep(ll, ex)
    assert torch.equal(out[0], ll[0].masked_fill(ex[0], -float("inf"))) and torch.equal(out[1], ll[1])


def test_helical_limit_must_meet_the_tilt_range():
    lim = vl.ViewLimit("side", 30, 60)
    assert not lim.overlaps(75, 105) and vl.ViewLimit("side", 70, 110).overlaps(75, 105)
    assert vl.ViewLimit("top", 30, 150).overlaps(75, 105) is False and vl.ViewLimit("top", 80, 150).overlaps(75, 105)
    assert vl.ViewLimit("side", 30, 150, "I").share() > 0.999 and vl.ViewLimit("side", 30, 150).share() < 0.9


# ---- refinements

def test_top_views_that_are_noise_stay_out():
    """Particles whose true view is a top view (tilt < 35 or > 145) are noise images here; the rest are a map's
    projections. A refinement with global search and rescue (every particle free to take any view) puts some of the
    noise in top views; with the side-views limit no particle ends in a top view, and the map against the truth is not
    worse."""
    torch.manual_seed(0)
    v = _blobs(seed=7)
    n = 900
    rot, tilt, psi = _uniform_poses(n, 7)
    A_true = ab.euler_to_matrix(rot, tilt, psi)
    top = (tilt < 35) | (tilt > 145)
    x, ctf_p, optics = _images(v, A_true, noise=1.2)
    x[top] = torch.randn(int(top.sum()), B, B, generator=torch.Generator().manual_seed(9)) * float(x[~top].std())
    clf = _Loaded(x, ctf_p, optics)
    # starting poses: the true ones, perturbed a few degrees (random ones for the noise images)
    g = torch.Generator().manual_seed(11)
    dr = ab.euler_to_matrix(torch.randn(n, generator=g) * 3, torch.randn(n, generator=g) * 3, torch.randn(n, generator=g) * 3)
    A0 = dr @ A_true
    r2, t2, p2 = _uniform_poses(n, 12)
    A0[top] = ab.euler_to_matrix(r2, t2, p2)[top]
    common = dict(n_iter=4, res_start=16.0, step_start=4.0, step_min=2.0, sym="C1", global_at=(2,), global_res=16.0,
                  rescue_frac=0.0, half=torch.arange(n) % 2, **QUIET)
    out = {}
    for name, lim in (("off", 0.0), ("side", vl.ViewLimit("side", 35, 145))):
        maps, A, *_ = ab.refine_particles(clf, torch.arange(n), A0.clone(), torch.zeros(n, 2), [v], limit_tilt=lim, **common)
        out[name] = (maps[0], A, ab.refine_particles.last_search_limits)
    m_off, A_off, rec_off = out["off"]
    m_on, A_on, rec = out["side"]
    assert rec_off is None
    lim = vl.ViewLimit("side", 35, 145)
    assert not bool(lim.allowed(A_off).all())                 # without the limit some poses are top views
    assert bool(lim.allowed(A_on).all()), int((~lim.allowed(A_on)).sum())
    assert rec["snapped"] == int((~lim.allowed(A0)).sum()) and rec["end_outside"] == 0
    assert rec["searched_again"] == rec["snapped"]     # (one model, global search only at iteration 2)
    assert _cc(m_on, v) >= _cc(m_off, v) - 0.01, (_cc(m_on, v), _cc(m_off, v))
    # the side views' poses stay right
    Q = A_true[~top].transpose(1, 2) @ A_on[~top]
    err = torch.rad2deg(torch.arccos(((Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    assert float((err < 6).float().mean()) > 0.9


def test_local_limits_and_two_models():
    """With max_angle (LocalRefine) the moved poses are not searched again (the cone is about the moved pose) and the
    run stays inside both limits; with two models (HeteroRefine) every model's pose is moved and stays inside."""
    v = _blobs(seed=9)
    n = 240
    rot, tilt, psi = _uniform_poses(n, 21)
    A = ab.euler_to_matrix(rot, tilt, psi)
    x, ctf_p, optics = _images(v, A, noise=1.0, seed=5)
    clf = _Loaded(x, ctf_p, optics)
    lim = vl.ViewLimit("side", 40, 140)
    common = dict(res_start=16.0, step_start=3.0, step_min=1.5, rescue_frac=0.0, half=torch.arange(n) % 2, limit_tilt=lim,
                  **QUIET)
    _, A1, *_ = ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=2, max_angle=10.0,
                                    max_shift=6.0, **common)
    rec = ab.refine_particles.last_search_limits
    assert rec["snapped"] > 0 and rec["searched_again"] == 0 and rec["end_outside"] == 0
    assert bool(lim.allowed(A1).all())
    v2 = _blobs(seed=10)
    _, A2, _, z, *_ = ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v, v2], n_iter=2, **common)
    assert bool(lim.allowed(A2).all()) and ab.refine_particles.last_search_limits["end_outside"] == 0
    assert ab.refine_particles.last_search_limits["searched_again"] == 0          # (several models: moved, not searched)
    # the rescue's search and polish, pose marginalisation and the two-stage local search keep inside it too
    common.update(rescue_frac=0.5)
    _, A3, *_ = ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=3, rescue_at=(2,),
                                    rescue_res=20.0, rescue_shift=8.0, marginalize=2, coarse=0.6, coarse_keep=6, **common)
    sup = ab.refine_particles.last_support
    assert bool(lim.allowed(A3).all()) and ab.refine_particles.last_search_limits["end_outside"] == 0
    assert bool(torch.isfinite(sup["w"]).all())
    # symmetry relaxation from D2 to C1 with caps that differ (20-80: the 2-fold copies at 100-160 lie outside in C1):
    # the copies searched never take a pose outside, and none is inserted or returned outside
    lim2 = vl.ViewLimit("side", 20, 80)
    common.update(rescue_frac=0.0, limit_tilt=lim2)
    _, A4, *_ = ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [v], n_iter=2, sym="C1",
                                    relax_ops=ab.symmetry_ops("D2"), relax_iters=2, **common)
    assert bool(lim2.allowed(A4).all()) and ab.refine_particles.last_search_limits["end_outside"] == 0


def test_d2_views_outside_whose_copies_are_inside_keep_their_poses():
    """A D2 map, every particle's stored view at tilt 100-160 (outside side 20-80 in C1), each with a 2-fold copy at
    20-80: nothing is moved, the search stays free in the copies, and the poses stay right (up to the symmetry)."""
    sym = "D2"
    v = _blobs(sym=sym, seed=8, n=6)
    n = 300
    g = torch.Generator().manual_seed(13)
    rot = torch.rand(n, generator=g) * 360 - 180
    tilt = 100 + 60 * torch.rand(n, generator=g)
    psi = torch.rand(n, generator=g) * 360
    A_true = ab.euler_to_matrix(rot, tilt, psi)
    x, ctf_p, optics = _images(v, A_true, noise=0.8, seed=3)
    clf = _Loaded(x, ctf_p, optics)
    lim = vl.ViewLimit("side", 20, 80, sym)
    assert bool(lim.allowed(A_true).all()) and not bool(vl.ViewLimit("side", 20, 80).allowed(A_true).any())
    _, A, *_ = ab.refine_particles(clf, torch.arange(n), A_true.clone(), torch.zeros(n, 2), [v], n_iter=2, res_start=16.0,
                                   step_start=3.0, step_min=1.5, sym=sym, rescue_frac=0.0, limit_tilt=lim,
                                   half=torch.arange(n) % 2, **QUIET)
    rec = ab.refine_particles.last_search_limits
    assert rec["snapped"] == 0 and rec["moved_back"] == 0 and rec["end_outside"] == 0
    from celeris.diagnostics import orientation_change
    assert float((torch.as_tensor(orientation_change(A_true, A, sym)) < 5).float().mean()) > 0.9
