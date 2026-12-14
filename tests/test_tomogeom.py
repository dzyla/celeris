# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

import numpy as np
import pytest

from celeris import tomogeom as tg


def test_sphere_fit_noisy_rim():
    rng = np.random.default_rng(0)
    c, r = np.array([120.0, -40.0, 30.0]), 350.0
    d = rng.normal(size=(12, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    f = tg.fit_sphere(c + r * d + rng.normal(0, 3.0, (12, 3)))
    assert np.linalg.norm(f["centre"] - c) < 6 and abs(f["radius"] - r) < 4 and not f["planar"]


def test_sphere_fit_clicks_in_one_slice_put_the_centre_in_it():
    a = np.radians(np.arange(0, 360, 45)); P = np.c_[200 * np.cos(a), 200 * np.sin(a), np.full(8, 50.0)]
    f = tg.fit_sphere(P)
    assert f["planar"] and np.allclose(f["centre"], [0, 0, 50], atol=1e-6) and abs(f["radius"] - 200) < 1e-6


def _ellipsoid_points(n, radii, angle_deg, c, noise, seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = np.radians(angle_deg)
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    return (d * radii) @ R.T + c + rng.normal(0, noise, (n, 3)), R


def test_ellipsoid_fit_general_and_aligned():
    c = np.array([10.0, 20.0, -30.0])
    P, R = _ellipsoid_points(20, [400, 300, 200], 30, c, 2.0, 3)
    f = tg.fit_ellipsoid(P)
    assert not f["aligned"] and np.linalg.norm(f["centre"] - c) < 5
    assert np.allclose(f["radii"], [400, 300, 200], rtol=0.02)
    assert abs(f["axes"][:, 0] @ R[:, 0]) > 0.99
    P, _ = _ellipsoid_points(7, [400, 300, 200], 0, c, 0.0, 4)
    f = tg.fit_ellipsoid(P)
    assert f["aligned"] and np.allclose(f["radii"], [400, 300, 200], rtol=0.01)


def test_fit_refusals():
    with pytest.raises(tg.GeometryError, match="at least 4"): tg.fit_sphere(np.zeros((3, 3)) + [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(tg.GeometryError, match="same place"): tg.fit_sphere(np.zeros((5, 3)))
    with pytest.raises(tg.GeometryError, match="on a line"): tg.fit_sphere(np.c_[np.arange(5.0) * 50, np.zeros(5), np.zeros(5)])
    with pytest.raises(tg.GeometryError, match="at least 6"): tg.fit_ellipsoid(np.random.default_rng(1).normal(size=(5, 3)))
    a = np.radians(np.arange(0, 360, 40))
    coplanar = np.c_[300 * np.cos(a), 200 * np.sin(a), np.full(9, 5.0)]
    with pytest.raises(tg.GeometryError, match="other slices"): tg.fit_ellipsoid(coplanar)


def _old_poses(z, rng):
    from celeris.tomo_pick import euler
    z = np.asarray(z, np.float64).reshape(-1, 3); n = len(z)
    y = np.cross(z, [1.0, 1.0, 1.0])
    bad = np.linalg.norm(y, axis=1) < 1e-6
    y[bad] = np.cross(z[bad], [1.0, 0.0, 0.0])
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    x = np.cross(y, z)
    O = np.stack([x, y, z], 2)
    a = np.radians(rng.uniform(0, 360, n))
    Rz = np.zeros((n, 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1
    Ry90 = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    return euler(O @ Rz @ Ry90)


def test_sphere_and_axis_poses_unchanged():
    from celeris import tomo_filament as tf, tomo_pick as tp
    c = np.array([10.0, 20.0, 30.0])
    pos, ang = tp.sphere_poses(c, 300, 60, np.random.default_rng(4))
    z = tp.fibonacci_sphere(len(pos))
    assert np.array_equal(ang, _old_poses(z, np.random.default_rng(4)))
    rng = np.random.default_rng(1)
    zz = rng.normal(size=(40, 3)); zz /= np.linalg.norm(zz, axis=1, keepdims=True)
    zz[0] = [1, 1, 1] / np.sqrt(3)
    assert np.array_equal(tf.axis_poses(zz, np.random.default_rng(4)), _old_poses(zz, np.random.default_rng(4)))


def _Ms_Mp(ang):
    from celeris.tomo_pick import matrices
    return matrices(ang) @ matrices([[0, 90, 0]])[0]


def test_oriented_pose_puts_particle_z_on_the_direction():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(50, 3)); z /= np.linalg.norm(z, axis=1, keepdims=True)
    ang = tg.oriented_poses(z, tg.inplane_angles(50, "random", rng))
    assert np.allclose(_Ms_Mp(ang)[:, :, 2], z, atol=1e-5)


def _helix(n=9):
    a = np.radians(90.0 * np.arange(n))
    return np.c_[100 * np.cos(a), 100 * np.sin(a), 400 * a / (2 * np.pi)]


def test_curve_through_clicks_and_even_segments():
    P = _helix()
    S = tg.segments3d(P, 40.0)
    assert np.allclose(np.diff(S["arc_a"]), 40.0, atol=0.5)
    D = tg._dense(P)
    assert max(np.min(np.linalg.norm(D - p, axis=1)) for p in P) < 1e-6
    assert np.allclose(np.linalg.norm(S["z_dirs"], axis=1), 1)
    C = tg.curve3d(P, 40.0)
    assert np.allclose(C[0], P[0]) and np.allclose(C[-1], P[-1])


def _inplane_steps(P, twist):
    S = tg.segments3d(P, 30.0)
    x = tg.rmf(S["X"], S["z_dirs"])
    ang = tg.oriented_poses(S["z_dirs"], tg.inplane_angles(len(x), "helical", None, 0.0, twist), ref_x=x)
    R = _Ms_Mp(ang)
    # particle x axis in the tomogram vs the RMF x axis, angle about the tangent
    px = R[:, :, 0]; t = S["z_dirs"]
    y = np.cross(t, x)
    a = np.degrees(np.arctan2(np.sum(px * y, 1), np.sum(px * x, 1)))
    return np.diff(np.unwrap(np.radians(a))) * 180 / np.pi


def test_helical_inplane_follows_twist_without_frame_drift():
    straight = np.c_[np.linspace(0, 400, 5), np.zeros(5), np.zeros(5)]
    t = np.radians(np.linspace(0, 90, 7))
    bent = np.c_[300 * np.sin(t), 300 * (1 - np.cos(t)), np.zeros(7)]
    for P in (straight, bent):
        d = _inplane_steps(P, 30.0)
        assert len(d) >= 9 and np.allclose(np.abs(d), 30.0, atol=0.5)


from scipy.spatial import cKDTree


def test_mesh_sampler_density_and_spacing():
    V, T, N = tg.ellipsoid_mesh(dict(centre=np.zeros(3), radii=np.array([400., 400., 400.]), axes=np.eye(3)))
    X, n = tg.sample_mesh(V, T, N, 60.0, np.random.default_rng(0))
    area = 4 * np.pi * 400 ** 2
    assert abs(len(X) - area / 60 ** 2) / (area / 60 ** 2) < 0.15
    assert cKDTree(X).query(X, k=2)[0][:, 1].min() >= 0.84 * 60 - 1e-6
    assert np.allclose(n, X / np.linalg.norm(X, axis=1, keepdims=True), atol=0.02)


def test_ellipsoid_mesh_on_the_surface():
    fit = dict(centre=np.array([10., 20., 30.]), radii=np.array([300., 200., 100.]), axes=np.eye(3))
    V, T, N = tg.ellipsoid_mesh(fit)
    q = (((V - fit["centre"]) / fit["radii"]) ** 2).sum(1)
    assert np.allclose(q, 1, atol=1e-9) and np.allclose(np.linalg.norm(N, axis=1), 1)
    assert np.all(((V - fit["centre"]) * N).sum(1) > 0)


def test_contour_mesh_closed_and_open():
    rng = np.random.default_rng(1)
    cons = []
    for k, z in enumerate(np.linspace(0, 200, 5)):
        a = np.radians(np.arange(0, 360, 5)) * (1 if k % 2 == 0 else -1) + rng.uniform(0, 6)
        cons.append({"axis": "z", "at": float(z), "closed": True,
                     "pts": np.c_[200 * np.cos(a), 200 * np.sin(a), np.full(len(a), z)]})
    V, T = tg.contour_mesh(cons)
    assert np.all(np.abs(np.hypot(V[:, 0], V[:, 1]) - 200) < 1.0)
    assert len(T) == 4 * 2 * tg.CONTOUR_POINTS
    op = []
    for x in (0., 100., 200., 300.):
        y = np.linspace(-300, 300, 13)
        op.append({"axis": "x", "at": x, "closed": False, "pts": np.c_[np.full(13, x), y, 20 * np.sin(y / 100)]})
    V, T = tg.contour_mesh(op)
    N = tg.orient_normals(V, T)
    X, n = tg.sample_mesh(V, T, N, 60.0, np.random.default_rng(0))
    assert len(X) > 10
    assert np.all(np.abs(X[:, 2] - 20 * np.sin(X[:, 1] / 100)) < 2.0)


def test_side_point_turns_normals():
    g = np.linspace(-100, 100, 5)
    cons = [{"axis": "x", "at": float(x), "closed": False, "pts": np.c_[np.full(5, x), g, np.zeros(5)]}
            for x in (0., 50., 100.)]
    V, T = tg.contour_mesh(cons)
    for sp, sign in (((30, 0, -50), -1), ((30, 0, 50), 1)):
        N = tg.orient_normals(V, T, side_point=np.array(sp, float))
        assert np.allclose(N, [0, 0, sign], atol=1e-9)


def test_contour_refusals():
    sq = lambda ax, at, k=4: {"axis": ax, "at": at, "closed": True,
                              "pts": np.c_[np.cos(np.arange(k)), np.sin(np.arange(k)), np.zeros(k)] * 100}
    with pytest.raises(tg.GeometryError, match="at least 3 points"):
        tg.contour_mesh([sq("z", 0, 2), sq("z", 10)])
    with pytest.raises(tg.GeometryError, match="one contour per slice"):
        tg.contour_mesh([sq("z", 0), sq("z", 0)])
    with pytest.raises(tg.GeometryError, match="slices of one orientation"):
        tg.contour_mesh([sq("z", 0), sq("x", 10)])
    with pytest.raises(tg.GeometryError, match="at least 2 slices"):
        tg.contour_mesh([sq("z", 0)])


def _two_slices():
    """10 rim clicks of an axis-aligned 300 x 200 x 150 A ellipsoid in only two slices (z 0 and 100): a pencil of
    quadrics passes through them, so no single ellipsoid is defined."""
    a = np.radians(np.arange(0, 360, 72))
    s = np.sqrt(1 - (100 / 150) ** 2)
    return np.round(np.r_[np.c_[300 * np.cos(a), 200 * np.sin(a), np.zeros(5)],
                          np.c_[300 * s * np.cos(a + 0.3), 200 * s * np.sin(a + 0.3), np.full(5, 100.0)]], 3)


def repeated_clicks():
    """(6 clicks with one repeated, its 5 distinct ones + 4 more: 9 with 1 repeated 0.4 A off, the truth)."""
    P, _ = _ellipsoid_points(9, [300, 200, 150], 0, np.zeros(3), 0.0, 11)
    six = np.r_[P[:5], P[2:3]]
    ten = np.r_[P[:8], P[3:4] + [0.4, 0, 0]]
    return six, ten, P[:8]


def test_ellipsoid_repeated_and_undetermined_clicks_refused():
    """A repeated click is one click (merged within MIN_SEP_A), so 6 clicks with one repeated are 5
    points - refused, not fitted exactly to a wrong ellipsoid (it gave radii 346 / 231 / 100 at rms 5e-14 for 300 /
    200 / 150) -; clicks that leave the quadric undetermined (two slices) are refused by the rank test; 9 clicks with
    one repeated fit as their 8 distinct ones (the axis-aligned form)."""
    six, nine, eight = repeated_clicks()
    with pytest.raises(tg.GeometryError, match="at least 6 rim points in different places"):
        tg.fit_ellipsoid(six)
    f, g = tg.fit_ellipsoid(nine), tg.fit_ellipsoid(eight)
    assert f["aligned"] and g["aligned"] and np.allclose(f["radii"], g["radii"]) and np.allclose(f["radii"], [300, 200, 150], rtol=1e-6)
    with pytest.raises(tg.GeometryError, match="undetermined"):
        tg.fit_ellipsoid(_two_slices())
    with pytest.raises(tg.GeometryError, match="undetermined"):
        tg.fit_ellipsoid(_two_slices()[:8])               # (the axis-aligned form too)
