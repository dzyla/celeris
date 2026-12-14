# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""celeris.warp_geometry against the black-box measurement record (records/benchmarks/warp-blackbox-spec.md) - CPU."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from celeris import warp_geometry as wg

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "records/data/warp-blackbox-fixtures.json"
DATA = json.loads(FIXTURES.read_text())
CASES = DATA["cases"]


# spec 2.2 matrices written out here, independent of the module's own
def _rx(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def _rz(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _euler(rot, tilt, psi):
    """Spec 4.2: E(rot, tilt, psi) = Rz(-psi) Ry(tilt) Rz(-rot)."""
    return _rz(-psi) @ _ry(tilt) @ _rz(-rot)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_fixture_case(case):
    s = wg.TiltSeries.from_dict(case["xml"], case["image_dims_a"], case["volume_dims_a"])
    P = np.asarray(case["points_a"])
    xy = wg.project(s, P)
    R = wg.particle_rotations(s, P)
    n = 0
    for p, row in enumerate(case["expected_xy_a"]):
        for k, e in enumerate(row):
            if e is not None:
                n += 1
                assert np.abs(xy[p, k] - e).max() <= case["tolerance_a"], (p, k)
            else:
                assert not s.use[k]
    assert n > 0
    for p, row in enumerate(case.get("expected_euler_deg", [])):
        for k, e in enumerate(row):
            if e is not None:
                assert np.abs(R[p, k] - _euler(*e)).max() <= case["rotation_tolerance"], (p, k)


def test_fixture_adapter_shapes():
    c = CASES[0]
    pos, rots = wg.project_fixture(np.asarray(c["points_a"]), c["xml"], c["image_dims_a"], c["volume_dims_a"],
                                   orientations=True)
    T = len(c["xml"]["angles"])
    assert pos.shape == (5, T, 2) and rots.shape == (5, T, 3, 3)


def test_no_parameters_is_plain_tilt():
    ang = np.array([-60.0, -3.0, 0.0, 27.0])
    s = wg.TiltSeries(angles=ang, image_dims_a=(2048, 2048), volume_dims_a=(2048, 2048, 800))
    P = np.array([[100.0, -50.0, 30.0], [0, 0, 0]])
    xy, qz = wg.project(s, P, depth=True)
    a = np.radians(ang)
    assert np.allclose(xy[0, :, 0], 100 * np.cos(a) - 30 * np.sin(a))
    assert np.allclose(xy[0, :, 1], -50)
    assert np.allclose(xy[1], 0)
    assert np.allclose(qz[0], 100 * np.sin(a) + 30 * np.cos(a))
    assert np.allclose(wg.particle_rotations(s, P)[0], wg.tilt_matrices(ang, 0))


def test_rigid_order_offsets_and_pivot():
    ang, axis = np.array([-21.0, 10.0, 48.0]), np.array([90.0, -85.6, 33.0])
    s = wg.TiltSeries(angles=ang, axis=axis, offset_x=[400, -12, 7], offset_y=[300, 55, -80],
                      level_x=7, level_y=-4, image_dims_a=(2048, 1536), volume_dims_a=(3000, 2400, 600))
    assert np.allclose(wg.project(s, [0, 0, 0])[0], [[400, 300], [-12, 55], [7, -80]])   # pivot = tomogram centre
    P = np.array([130.0, -75.0, 42.0])
    xy, qz = wg.project(s, P, depth=True)
    for k in range(3):
        q = _rz(axis[k]) @ _ry(ang[k]) @ _ry(-4) @ _rx(7) @ P
        assert np.allclose(xy[0, k], q[:2] + [s.offset_x[k], s.offset_y[k]], rtol=0, atol=1e-9)
        assert np.isclose(qz[0, k], q[2], rtol=0, atol=1e-9)
        assert np.allclose(wg.particle_rotations(s, P)[0, k], _rz(axis[k]) @ _ry(ang[k]) @ _ry(-4) @ _rx(7))


def test_ry_is_left_handed():
    assert np.allclose(wg.rot_y(90) @ [1, 0, 0], [0, 0, 1])
    assert np.allclose(wg.rot_z(90) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(wg.rot_x(90) @ [0, 1, 0], [0, 0, 1])


def test_spline_reproduces_linear_ramp_inside_and_outside():
    c = np.linspace(-0.6, 1.7, 41)
    for n in (2, 3, 4, 6, 7, 12):
        y = 3.0 + 50.0 * np.arange(n) / (n - 1)
        assert np.allclose(wg.natural_cubic_weights(c, n) @ y, 3.0 + 50.0 * c, atol=1e-9)


def test_spline_check_values_and_interpolation():
    y = np.array([0.0, 100.0, 0.0])
    c = np.array([0.5 - 200 / 2048, 0.5 + 200 / 2048, 0.5 - 400 / 2048, 0.5 + 400 / 2048, -0.28125, 1.28125])
    assert np.allclose(wg.natural_cubic_weights(c, 3) @ y, [94.6505, 94.6505, 80.0920, 80.0920, -75.4761, -75.4761],
                       rtol=0, atol=1e-4)                              # spec 3.5 check values
    assert np.isfinite(wg.natural_cubic_weights(np.array([1e110]), 2)).all()
    rng = np.random.default_rng(0)
    for n in (3, 5, 8):
        yy = rng.normal(size=n)
        assert np.allclose(wg.natural_cubic_weights(np.arange(n) / (n - 1), n) @ yy, yy)
    assert np.allclose(wg.natural_cubic_weights(c, 1), 1.0)


def test_cubic_grid_is_tensor_product():
    rng = np.random.default_rng(1)
    g = rng.normal(size=(4, 3, 5))
    u, v, t = rng.uniform(-0.3, 1.3, (3, 20))
    ref2 = np.array([np.einsum("d,h,w,dhw->", wg.natural_cubic_weights(t[i], 4), wg.natural_cubic_weights(v[i], 3),
                               wg.natural_cubic_weights(u[i], 5), g) for i in range(20)])
    out = wg.eval_cubic_grid(g, u, v, t)
    assert np.allclose(out, ref2)


def test_movement_normalisation_and_sign():
    """2-node ramp 0 -> 100 along x on a 2048 x 1536 A image: 50 at the centre, slope 100 / 2048 per A, subtracted."""
    ramp = np.array([[[0.0, 100.0]]])
    s = wg.TiltSeries(angles=[0.0, 3.0], movement_x=ramp, image_dims_a=(2048, 1536), volume_dims_a=(3000, 2400, 600))
    xy = wg.project(s, [[0, 0, 0], [512, 0, 0], [-3000, 0, 0]])
    assert np.allclose(xy[0, 0], [-50, 0])
    assert np.allclose(xy[1, 0, 0], 512 - (50 + 512 * 100 / 2048))
    assert np.allclose(xy[2, 0, 0], -3000 - (50 - 3000 * 100 / 2048))       # linear extrapolation, no clamp


def test_multilinear_extrapolation_sides():
    y = np.array([0.0, 100.0, 0.0])
    W = wg.multilinear_weights(np.array([-0.28125, 0.402, 0.5, 1.0, 1.09, 3.0]), 3)
    assert np.allclose(W @ y, [-56.25, 80.4, 100, 0, 0, 0])
    ramp = np.array([0.0, 100.0])
    assert np.allclose(wg.multilinear_weights(np.array([-0.2333333, 0.25, 1.03, 2.0]), 2) @ ramp,
                       [-23.33333, 25, 100, 100])
    assert np.allclose(wg.multilinear_weights(np.array([-5.0, 0.3, 7.0]), 1), 1.0)


def test_volume_warp_time_and_normalisation():
    dose = np.array([10.0, 13.0, 20.0, 30.0])
    vol = np.zeros((2, 1, 1, 1))
    vol[1] = 100.0                                   # ramp over the dose time
    s = wg.TiltSeries(angles=[0, 3, -3, 6], dose=dose, use=[True, True, True, False], volume_x=vol,
                      image_dims_a=(2048, 1536), volume_dims_a=(3000, 2400, 600))
    w = s.volume_warp([[0, 0, 0]])
    assert np.allclose(w[0, :, 0], 100 * (dose - 10) / 20)                 # disabled max-dose tilt kept in max
    s.use = np.array([False, True, False, True])                            # minimum-dose tilt disabled too
    assert np.allclose(s.volume_warp([[0, 0, 0]])[0, :, 0], 100 * (dose - 10) / 20)   # both ends count (spec 3.3)
    vx = np.zeros((1, 1, 1, 2))
    vx[..., 1] = 100
    s2 = wg.TiltSeries(angles=[0.0], volume_x=vx, image_dims_a=(2048, 1536), volume_dims_a=(3000, 2400, 600))
    assert np.allclose(s2.volume_warp([[300, 0, 0], [-2200, 0, 0], [1700, 0, 0]])[:, 0, 0], [60, -23.33333, 100])


def test_refusals_outside_measured_domain():
    dims = dict(image_dims_a=(2048, 2048), volume_dims_a=(2048, 2048, 800))
    with pytest.raises(ValueError, match="single-tilt"):
        wg.project(wg.TiltSeries(angles=[0.0], movement_x=np.zeros((2, 1, 1)), **dims), [0, 0, 0])
    with pytest.raises(ValueError, match="equal"):
        wg.project(wg.TiltSeries(angles=[0.0, 3], dose=[1, 1], volume_x=np.zeros((2, 1, 1, 1)), **dims), [0, 0, 0])
    with pytest.raises(ValueError, match="Dose"):
        wg.project(wg.TiltSeries(angles=[0.0, 3], volume_x=np.zeros((2, 1, 1, 1)), **dims), [0, 0, 0])
    # single-node axes need neither t nor tau
    xy = wg.project(wg.TiltSeries(angles=[0.0], movement_x=np.full((1, 2, 2), 5.0),
                                  volume_y=np.full((1, 2, 1, 1), 20.0), **dims), [0, 0, 0])
    assert np.allclose(xy, [[[-5.0, 20.0]]])
    # depth / defocus need no movement grid, so an undefined movement time does not stop them
    s1 = wg.TiltSeries(angles=[30.0], movement_x=np.zeros((2, 1, 1)), volume_x=np.full((1, 1, 1, 1), 10.0),
                       grid_ctf_um=2.0, **dims)
    assert np.allclose(wg.defocus_u(s1, [[0, 0, 100.0]]), 20000 + 10 * np.sin(np.radians(30)) + 100 * np.cos(
        np.radians(30)))
    with pytest.raises(ValueError, match="one value per tilt"):
        wg.TiltSeries(angles=[[0, 20], [30, 40]], **dims)
    with pytest.raises(ValueError):
        wg.TiltSeries(angles=[0.0, 1.0], axis=[1.0, 2.0, 3.0], **dims)
    with pytest.raises(ValueError):
        wg.TiltSeries.from_dict({"angles": [0.0], "bogus": 1}, **dims)


def test_euler_round_trip():
    rng = np.random.default_rng(2)
    e = rng.uniform([-180, 0, -180], [180, 180, 180], (50, 3))
    R = wg.euler_matrix(*e.T)
    assert np.allclose(R, [_euler(*x) for x in e])
    assert np.allclose(wg.euler_matrix(*wg.euler_from_matrix(R).T), R)
    for tilt in (0.0, 180.0):
        R0 = wg.euler_matrix(25.0, tilt, -40.0)
        e0 = wg.euler_from_matrix(R0)
        assert e0[0] == 0 and np.allclose(wg.euler_matrix(*e0), R0)       # rot = 0, psi holds the in-plane angle
    for tilt in (1e-8, 180 - 1e-8):                                         # near, not at, the poles: rot is kept
        e1 = wg.euler_from_matrix(wg.euler_matrix(90.0, tilt, 0.0))
        assert np.allclose(e1, [90.0, tilt, 0.0], rtol=0, atol=1e-3)


def test_euler_branch_as_printed():
    """Spec 4.2: tilt in [0, 180], rot / psi in (-180, 180] with -180 given as +180; Rz(10) Ry(-3) -> (180, 3, 170)."""
    assert np.allclose(wg.euler_from_matrix(_rz(10) @ _ry(-3)), [180, 3, 170])
    e = wg.euler_from_matrix(_euler(-180.0, 40.0, -180.0))
    assert np.allclose(e, [180.0, 40.0, 180.0], rtol=0, atol=1e-9)
    n = 0
    for c in CASES:
        if "expected_euler_deg" not in c:
            continue
        E = wg.particle_euler(wg.TiltSeries.from_dict(c["xml"], c["image_dims_a"], c["volume_dims_a"]),
                              np.asarray(c["points_a"]))
        for p, row in enumerate(c["expected_euler_deg"]):
            for k, ex in enumerate(row):
                if ex is not None:
                    n += 1
                    assert np.abs(E[p, k] - ex).max() < 1e-3, (c["id"], p, k, ex, E[p, k])
    assert n > 5000


def test_angle_grid_constant_and_ramp_along_y():
    s = wg.TiltSeries(angles=[0.0, 3.0], angle_z=np.array([[[0.0], [100.0]]]), image_dims_a=(2048, 1536),
                      volume_dims_a=(3000, 2400, 600))
    e = wg.particle_euler(s, [[0, 0, 0], [0, 400, 0]])
    dpsi = (e[..., 2] + e[..., 0] + 180) % 360 - 180               # tilt 0: E = Rz(-(psi + rot)) = Rz(gz)
    assert np.allclose(dpsi[:, 0], [-40.0, -40.0 - 13.3333333])     # v = (Y + DY/2) / DX
    assert np.allclose(wg.project(s, [[0, 400, 0]]), wg.project(
        wg.TiltSeries(angles=[0.0, 3.0], image_dims_a=(2048, 1536), volume_dims_a=(3000, 2400, 600)), [[0, 400, 0]]))


def test_pixel_voxel_star_conventions():
    D = np.array([2046.0, 2002.0, 802.0])
    assert wg.tomogram_shape(D, 2.5) == (818, 800, 320)
    assert wg.tomogram_shape(D, 3) == (682, 668, 268)
    assert wg.tomogram_shape(D, 4) == (512, 500, 200)
    assert wg.tomogram_shape(D, 6) == wg.tomogram_shape(D, 6, tie="even") == (340, 334, 134)    # 170.5 -> 170
    for row in DATA["observations"]["tomogram_size_ties"]["rows"]:   # round half to even, spec 1.2
        assert wg.tomogram_shape([row["tomo_dimensions_px"] * 2.0], row["angpix"]) == (row["voxels"],), row
    assert wg.tomogram_shape([2 * 171.5 * 6], 6, tie="down") == (342,)  # kept option, not WarpTools' rule
    assert wg.tomogram_shape([np.nextafter(2 * 170.5 * 6, np.inf) + 1e-6], 6) == (342,)    # just above a tie
    P = np.array([[12.5, -40.0, 3.0]])
    v = wg.voxel_from_centered(P, D, 4)
    assert np.allclose(v, (P + D / 2) / 4) and np.allclose(wg.centered_from_voxel(v, D, 4), P)
    assert np.allclose(wg.voxel_from_centered([0, 0, 0], D, 6), D / 12)   # centre at D / 2, not N a / 2
    cr = wg.pixel_from_centered([[0.0, 0.0], [2.0, -4.0]], (1023, 1001), 2.0)
    assert np.allclose(cr, [[511.5, 500.5], [512.5, 498.5]])
    assert np.allclose(wg.centered_from_pixel(cr, (1023, 1001), 2.0), [[0, 0], [2, -4]])
    c = wg.star_from_centered(P, 4, D)
    assert np.allclose(wg.centered_from_star(c, 4, D), P) and np.allclose(wg.centered_from_star([0, 0, 0], 4, D), -D / 2)
    s = wg.TiltSeries(angles=[0.0, 30.0], image_dims_a=(2048, 2048), volume_dims_a=D, grid_ctf_um=1.5)
    assert np.allclose(wg.defocus_u(s, [[0, 0, 100.0]]), 15000 + 100 * np.cos(np.radians([0, 30])))


def test_import_alignments_record():
    rec = DATA["import_rules"]["import_alignments"]
    k = np.arange(38)
    phi = np.radians(-85 + 0.3 * k)
    xf = np.stack([np.cos(phi), -np.sin(phi), np.sin(phi), np.cos(phi), 3 + 0.5 * k, -2 + 0.25 * k], 1)
    tlt = np.linspace(-60, 51, 38) + 0.5
    out = wg.import_imod_alignments(wg.read_xf("\n".join(" ".join(f"{x:.9f}" for x in r) for r in xf)),
                                    wg.read_tlt("\n".join(f"{t:.2f}" for t in tlt)), 4.0)
    first = rec["first_rows"]
    assert np.allclose(out["angles"], tlt)
    assert np.allclose(out["axis"][:3], first["AxisAngle"], atol=1e-4)
    assert np.allclose(out["offset_x"][:3], first["AxisOffsetX"], atol=1e-4)
    assert np.allclose(out["offset_y"][:3], first["AxisOffsetY"], atol=1e-4)
    sheared = xf.copy()
    sheared[0, 1] *= 1.02
    with pytest.raises(ValueError, match="pure rotation"):
        wg.import_imod_alignments(sheared, tlt, 4.0)
    scaled = xf.copy()
    scaled[0, :4] *= 1.00005                                             # magnification 1.00005
    with pytest.raises(ValueError, match="pure rotation"):
        wg.import_imod_alignments(scaled, tlt, 4.0)
    with pytest.raises(ValueError):
        wg.import_imod_alignments(xf[:2, :3].copy(), tlt[:1], 4.0)
    with pytest.raises(ValueError):
        wg.read_tlt("1.0 2.0\n3.0")
    with pytest.raises(ValueError):
        wg.read_xf("1 0 0 1 nan 0")


def test_xf_model_is_inverse_of_alignment():
    """Spec 6.2: the Warp in-plane model maps an aligned position (A) to raw = R^T (aligned - d)."""
    phi, d, a = np.radians(-84.1), np.array([7.0, -3.5]), 4.0
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    out = wg.import_imod_alignments([[*R.ravel(), *d]], [0.0], a)
    s = wg.TiltSeries(angles=[0.0], axis=out["axis"], offset_x=out["offset_x"], offset_y=out["offset_y"],
                      image_dims_a=(2048, 2048), volume_dims_a=(2048, 2048, 800))
    aligned = np.array([150.0, -60.0])                                   # A in the aligned frame (P with Z = 0)
    raw = wg.project(s, [[aligned[0], aligned[1], 0.0]])[0, 0]
    assert np.allclose(raw, R.T @ (aligned - d * a))


def test_import_mdoc_rules():
    text = ("PixelSpacing = 2.0\n[T = SerialEM: Digitized  Tilt axis angle = -85.6, binning = 1]\n\n"
            + "".join(f"[ZValue = {i}]\nTiltAngle = {t}\nPriorRecordDose = {i * 3.1}\n\n"
                      for i, t in enumerate([0.0, 3.0, -3.0, -6.0, 6.0])))
    tilts, axis = wg.read_mdoc(text)
    assert np.allclose(tilts, [0, 3, -3, -6, 6]) and axis == -85.6
    out = wg.import_mdoc(tilts, 2.5, axis)
    assert np.allclose(out["angles"], [6, 3, 0, -3, -6])                    # sorted by mdoc angle, inverted
    assert np.allclose(out["dose"], [3 * 2.5, 2 * 2.5, 0, 1 * 2.5, 4 * 2.5])
    assert np.allclose(out["axis"], -85.6)
    keep = wg.import_mdoc(tilts, 2.5, axis, invert=False, override_axis=12.5)
    assert np.allclose(keep["angles"], [-6, -3, 0, 3, 6]) and np.allclose(keep["axis"], 12.5)
    headless = text.replace("  Tilt axis angle = -85.6,", "")
    t2, ax2 = wg.read_mdoc(headless)
    assert ax2 is None
    assert np.allclose(wg.import_mdoc(t2, 2.5, ax2)["axis"], DATA["import_rules"]["no_axis_in_header"]["axis_angles"])
    with pytest.raises(ValueError, match="equal"):
        wg.import_mdoc([0.0, 3.0, 0.0], 2.5, 0.0)


def _grid_xml(tag, g, volume=False, margin="0"):
    dims = g.shape
    attrs = (f'Width="{dims[-1]}" Height="{dims[-2]}" Depth="{dims[-3]}"'
             + (f' Duration="{dims[0]}"' if volume else f' MarginX="{margin}" MarginY="0" MarginZ="0"'))
    nodes = []
    for idx in np.ndindex(*dims):
        w = f'W="{idx[0]}" ' if volume else ""
        z, y, x = idx[-3:]
        nodes.append(f'<Node X="{x}" Y="{y}" Z="{z}" {w}Value="{float(g[idx])!r}" />')
    return f'<{tag} {attrs}>{"".join(nodes)}</{tag}>'


def _lines(vals):
    return "\n" + "\n".join(str(v) for v in vals) + "\n"


def test_xml_reader_literal_tags():
    rng = np.random.default_rng(3)
    T = 5
    ang, dose = [-6.0, -3.0, 0.0, 3.0, 6.0], [12.0, 6.0, 0.0, 3.0, 9.0]
    axis, ox, oy = [-85.0, -85.2, -84.9, -85.1, -85.3], [10.0, -4.0, 0.0, 3.5, 7.0], [-2.0, 1.0, 0.0, 6.0, -9.0]
    use = [True, True, True, False, True]
    grids = {"GridMovementX": rng.normal(0, 10, (3, 2, 4)), "GridMovementY": rng.normal(0, 10, (2, 3, 2)),
             "GridAngleX": rng.normal(0, 2, (2, 3, 4)), "GridAngleY": rng.normal(0, 2, (1, 2, 3)),
             "GridAngleZ": rng.normal(0, 2, (3, 1, 2))}
    vgrids = {"GridVolumeWarpX": rng.normal(0, 10, (2, 3, 2, 4)), "GridVolumeWarpY": rng.normal(0, 10, (3, 2, 2, 2)),
              "GridVolumeWarpZ": rng.normal(0, 10, (2, 2, 3, 2))}
    body = (f"<Angles>{_lines(ang)}</Angles><Dose>{_lines(dose)}</Dose><AxisAngle>{_lines(axis)}</AxisAngle>"
            f"<AxisOffsetX>{_lines(ox)}</AxisOffsetX><AxisOffsetY>{_lines(oy)}</AxisOffsetY>"
            f"<UseTilt>{_lines(use)}</UseTilt><MoviePath>{_lines([f'm{k}.tif' for k in range(T)])}</MoviePath>")
    body += "".join(_grid_xml(t, g) for t, g in grids.items())
    body += "".join(_grid_xml(t, g, volume=True) for t, g in vgrids.items())
    body += _grid_xml("GridCTF", np.full((1, 1, 1), 1.5))
    body += ('<CTF><Param Name="Defocus" Value="1.0" /><Param Name="Voltage" Value="300.0" /></CTF>'
             "<FOVFraction>" + _lines([0.9] * T) + "</FOVFraction><SimulatedScale>0|1;1|1</SimulatedScale>")
    body += _grid_xml("GridCTFDefocusDelta", np.zeros((1, 1, 1)))
    text = ('\ufeff<?xml version="1.0" encoding="utf-8"?>\n'
            '<TiltSeries DataDirectory="" AreAnglesInverted="False" PlaneNormal="0, 0, 0" LevelAngleX="6" '
            'LevelAngleY="-4" Bfactor="0" Weight="1" MagnificationCorrection="1, 0, 0, 1" '
            'ImageDimensionsAngstrom="0, 0" VolumeDimensionsAngstrom="0, 0, 0" UnselectFilter="False" '
            f'UnselectManual="" CTFResolutionEstimate="0">\n\t{body}\n</TiltSeries>\n')
    dims = ((2304, 2048), (2600, 2200, 600))
    s = wg.read_tilt_series_xml(text, *dims)
    s_bytes = wg.read_tilt_series_xml(text.encode("utf-8"), *dims)          # with the BOM bytes
    assert np.array_equal(s_bytes.angles, ang)
    ref = wg.TiltSeries.from_dict(dict(
        angles=ang, dose=dose, axis=axis, offset_x=ox, offset_y=oy, use=use, level_x=6, level_y=-4,
        movement_x=grids["GridMovementX"], movement_y=grids["GridMovementY"], angle_x=grids["GridAngleX"],
        angle_y=grids["GridAngleY"], angle_z=grids["GridAngleZ"], volume_x=vgrids["GridVolumeWarpX"],
        volume_y=vgrids["GridVolumeWarpY"], volume_z=vgrids["GridVolumeWarpZ"]), *dims)
    for key in ("movement_x", "movement_y", "angle_x", "angle_y", "angle_z", "volume_x", "volume_y", "volume_z"):
        assert np.array_equal(getattr(s, key), getattr(ref, key)), key
    assert np.array_equal(s.use, use) and s.level_x == 6 and s.level_y == -4 and s.grid_ctf_um == 1.5
    assert s.movie_paths == tuple(f"m{k}.tif" for k in range(T))
    P = rng.uniform(-900, 900, (6, 3))
    assert np.allclose(wg.project(s, P), wg.project(ref, P))
    assert np.allclose(wg.particle_rotations(s, P), wg.particle_rotations(ref, P))

    def refused(t, match):
        with pytest.raises(ValueError, match=match):
            wg.read_tilt_series_xml(t, *dims)

    # ImageDimensionsAngstrom / VolumeDimensionsAngstrom are ignored (spec 1): the settings sizes decide
    other = wg.read_tilt_series_xml(text.replace('ImageDimensionsAngstrom="0, 0"', 'ImageDimensionsAngstrom="1000, 800"')
                                    .replace('VolumeDimensionsAngstrom="0, 0, 0"',
                                             'VolumeDimensionsAngstrom="1000, 1000, 100"'), *dims)
    assert np.allclose(wg.project(other, P), wg.project(ref, P))
    # node order does not matter (nodes are read by index, spec 3.1)
    g = grids["GridMovementX"]
    nodes = [f'<Node X="{x}" Y="{y}" Z="{z}" Value="{float(g[z, y, x])!r}" />' for z, y, x in np.ndindex(*g.shape)]
    shuffled = [nodes[i] for i in rng.permutation(len(nodes))]
    old = _grid_xml("GridMovementX", g)
    new = old[:old.index(">") + 1] + "".join(shuffled) + "</GridMovementX>"
    assert np.array_equal(wg.read_tilt_series_xml(text.replace(old, new), *dims).movement_x, g)
    # an unset grid (1 x 1 x 1, value 0) is absent
    unset = wg.read_tilt_series_xml(f"<TiltSeries><Angles>{_lines(ang)}</Angles>"
                                    + _grid_xml("GridVolumeWarpX", np.zeros((1, 1, 1, 1)), volume=True)
                                    + _grid_xml("GridMovementY", np.zeros((1, 1, 1))) + "</TiltSeries>", *dims)
    assert unset.volume_x is None and unset.movement_y is None
    refused(text.replace(f"<Angles>{_lines(ang)}</Angles>", "<Angles>1, 2, 3, 4, 5</Angles>"), "one number per line")
    refused(text.replace(f"<UseTilt>{_lines(use)}</UseTilt>", "<UseTilt></UseTilt>"), "use has 0 values")
    head = f"<TiltSeries><Angles>{_lines(ang)}</Angles>"
    refused(head + '<GridMovementX Width="2" Height="1" Depth="1"><Node X="0" Y="0" Z="0" Value="1" />'
            "</GridMovementX></TiltSeries>", "sparse")
    refused(head + '<GridMovementX Width="1" Height="1" Depth="1"><Node X="0" Y="0" Z="0" Value="1" />'
            '<Node X="0" Y="0" Z="0" Value="2" /></GridMovementX></TiltSeries>', "twice")
    refused(head + _grid_xml("GridMovementX", np.ones((1, 1, 2)), margin="0.1") + "</TiltSeries>", "margin")
    refused(head + _grid_xml("GridCTF", np.array([[[1.0, 2.0]]])) + "</TiltSeries>", "GridCTF varies")
