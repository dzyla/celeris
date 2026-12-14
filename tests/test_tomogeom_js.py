# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The tomogram picker's live geometry (web/tomogeom.js, run with node) against celeris.tomogeom: sphere / ellipsoid
fits, the Catmull-Rom curve, the click-to-Angstrom map against tomoview's payload frame, and the model's outline in a
slice."""
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import tomogeom as tg
from celeris import tomoview as tv

from test_tomoview import tomo_project  # noqa: F401  (fixture)

JS = os.path.join(os.path.dirname(tv.__file__), "web", "tomogeom.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    """Runs JS with G = tomogeom, D = the data; it returns a JSON value."""
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1.0))


def test_js_fits_match_python():
    rng = np.random.default_rng(5)
    clouds_s, clouds_e = [], []
    for k in range(20):
        u = rng.normal(size=(24, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        c = rng.uniform(-300, 300, 3)
        clouds_s.append((c + (150 + 40 * k) * u + rng.normal(0, 2, u.shape)).tolist())
        r = rng.uniform(80, 300, 3)
        R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        n = 24 if k % 2 == 0 else 7                    # 7 points: the axis-aligned form
        u = u[:n]
        clouds_e.append((c + (u * r) @ (R.T if n >= 9 else np.eye(3))).tolist())
    gs = run("return D.map(P => G.fitSphere(P));", clouds_s)
    for P, g in zip(clouds_s, gs):
        want = tg.fit_sphere(P)
        assert _rel(g["centre"], want["centre"]) < 1e-6 and abs(g["radius"] - want["radius"]) / want["radius"] < 1e-6
        assert g["planar"] == want["planar"] and abs(g["rms"] - want["rms_a"]) < 1e-5 * max(want["rms_a"], 1)
    ge = run("return D.map(P => G.fitEllipsoid(P));", clouds_e)
    for P, g in zip(clouds_e, ge):
        want = tg.fit_ellipsoid(P)
        assert _rel(g["centre"], want["centre"]) < 1e-6 and _rel(g["radii"], want["radii"]) < 1e-6
        assert g["aligned"] == want["aligned"]
        assert _rel(np.abs(g["axes"]), np.abs(want["axes"])) < 1e-5
    # planar circle (every click in one slice) and the refusal words of Task 1
    ang = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    circ = np.c_[100 * np.cos(ang) + 5, 100 * np.sin(ang), np.full(9, 30.0)]
    cases = [circ.tolist(), [[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.zeros((5, 3)).tolist(),
             np.c_[np.arange(5.0) * 50, np.zeros(5), np.zeros(5)].tolist()]
    out = run("return D.map(P => G.fitSphere(P));", cases)
    want = tg.fit_sphere(circ)
    assert out[0]["planar"] and abs(out[0]["radius"] - want["radius"]) < 1e-6 and _rel(out[0]["centre"], want["centre"]) < 1e-6
    for o, pat in zip(out[1:], ["at least 4", "same place", "on a line"]):
        assert pat in o["error"]
    coplanar = np.c_[np.random.default_rng(1).normal(size=(10, 2)) * 100, np.zeros(10)].tolist()
    out = run("return D.map(P => G.fitEllipsoid(P));", [np.random.default_rng(1).normal(size=(5, 3)).tolist(), coplanar])
    assert "at least 6" in out[0]["error"] and "other slices" in out[1]["error"]


def test_js_ellipsoid_refusals_match_python():
    """Same rule as tomogeom.fit_ellipsoid: repeated clicks merged (6 with one repeated refused, 9 with one repeated =
    the 8 distinct ones), clicks in two slices refused by the rank test - the same words."""
    from test_tomogeom import _two_slices, repeated_clicks
    six, nine, eight = repeated_clicks()
    two = _two_slices()
    out = run("return D.map(P => G.fitEllipsoid(P));", [six.tolist(), nine.tolist(), two.tolist(), two[:8].tolist()])
    assert "at least 6 rim points in different places" in out[0]["error"]
    want = tg.fit_ellipsoid(eight)
    assert out[1]["aligned"] and _rel(out[1]["radii"], want["radii"]) < 1e-6 and _rel(out[1]["centre"], want["centre"]) < 1e-6
    for o, P in zip(out[2:], (two, two[:8])):
        with pytest.raises(tg.GeometryError) as e:
            tg.fit_ellipsoid(P)
        assert "undetermined" in o["error"] and o["error"] == str(e.value)


def test_js_curve_matches_python():
    a = np.radians(90.0 * np.arange(9))
    P = np.c_[100 * np.cos(a), 100 * np.sin(a), 400 * a / (2 * np.pi)]
    got = np.array(run("return G.curve3d(D, 40);", P.tolist()))
    want = tg.curve3d(P, 40.0)
    assert got.shape == want.shape and np.max(np.abs(got - want)) < 1e-9
    two = np.array(run("return G.curve3d(D, 25);", [[0, 0, 0], [100, 0, 0]]))
    assert np.max(np.abs(two - tg.curve3d([[0, 0, 0], [100, 0, 0]], 25.0))) < 1e-9
    assert run("return G.curve3d(D, 25);", [[0, 0, 0]]) == []


def test_click_to_angstrom_matches_server(tomo_project):  # noqa: F811
    P, _, j2, _, _ = tomo_project
    info = json.loads(json.dumps(tv.tomo_info(P, j2.id, 0)))
    info["origin_a"][2] += 37.5                           # a series with z_offset_a != 0
    nz, ny, nx = info["file_shape"]
    a = info["apix_file"]
    got = run("const o = []; for (const f of [1, 2]) { o.push(D.pts.map(v => G.toA(v, D.info, f)));"
              " o.push(D.pts.map(v => G.toV(G.toA(v, D.info, f), D.info, f))); } return o;",
              dict(info=info, pts=[[0, 0, 0], [3, 5, 7], [1.5, 2.25, 0.5]]))
    z_off = info["origin_a"][2] + (nz // 2) * a
    for (ix, iy, iz), A in zip([(0, 0, 0), (3, 5, 7)], got[0]):           # f = 1: voxel centre of the file voxel
        assert np.allclose(A, [(ix - nx // 2) * a, (iy - ny // 2) * a, (iz - nz // 2) * a + z_off])
    for (ix, iy, iz), A in zip([(0, 0, 0), (3, 5, 7)], got[2]):           # f = 2: the view voxel's centre, file i 2 v + 0.5
        assert np.allclose(A, [(2 * ix + .5 - nx // 2) * a, (2 * iy + .5 - ny // 2) * a, (2 * iz + .5 - nz // 2) * a + z_off])
    for f in (1, 2):
        assert np.allclose(got[2 * (f - 1) + 1], [[0, 0, 0], [3, 5, 7], [1.5, 2.25, 0.5]])


def test_slice_cut_of_a_sphere():
    model = dict(kind="sphere", fit=dict(centre=[10, -20, 30], radius=200.0))
    cut = run("return G.sliceCut(D, 'z', 150, 10);", model)
    assert len(cut) == 1
    pts = np.array(cut[0])
    rr = np.hypot(pts[:, 0] - 10, pts[:, 1] + 20)
    assert np.allclose(rr, math.sqrt(200 ** 2 - 120 ** 2), atol=1e-6) and np.allclose(pts[:, 2], 150)
    assert run("return G.sliceCut(D, 'x', 400, 10);", model) == []
    # an axis-aligned ellipsoid cut through its centre: its principal ellipse
    ell = dict(kind="ellipsoid", fit=dict(centre=[0, 0, 0], radii=[300, 200, 100], axes=np.eye(3).tolist()))
    e = np.array(run("return G.sliceCut(D, 'z', 0, 10);", ell)[0])
    assert np.allclose((e[:, 0] / 300) ** 2 + (e[:, 1] / 200) ** 2, 1, atol=1e-9)
    # a curve keeps its points within thick / 2; a contour its own slice
    cv = dict(kind="curve", points=[[0, 0, 0], [0, 0, 100], [0, 0, 200]], spacing_a=20)
    runs = run("return G.sliceCut(D, 'z', 100, 50);", cv)
    zs = np.concatenate([np.array(r)[:, 2] for r in runs])
    assert len(zs) and zs.min() >= 75 - 1e-9 and zs.max() <= 125 + 1e-9
    sf = dict(kind="surface", contours=[dict(axis="z", at=40.0, closed=True, pts=[[0, 0, 40], [50, 0, 40], [0, 50, 40]]),
                                        dict(axis="z", at=80.0, closed=True, pts=[[0, 0, 80], [50, 0, 80], [0, 50, 80]])])
    c = run("return G.sliceCut(D, 'z', 80, 4);", sf)
    assert len(c) == 1 and c[0][0] == c[0][-1] and all(p[2] == 80 for p in c[0])
    assert run("return G.sliceCut(D, 'z', 60, 4);", sf) == []
