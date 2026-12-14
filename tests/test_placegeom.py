# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Place molecules page's arithmetic (web/placegeom.js, run with node): quaternions against the job's (placemol.quats
of RELION matrices), the scene's units against the 3D viewer's (v3geom.voxToBox: a copy's centre lands on the voxel the
tomogram draws there), the instance buffer (a vertex r of a copy at X + M r), the level of detail (finer when a copy
is bigger on the screen, coarser over the budget), the colour ramps and the orientation colour, the camera between
keyframes."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import gallery
from celeris import placemol as pm
from celeris.tomo_pick import matrices

WEB = os.path.join(os.path.dirname(gallery.__file__), "web")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    src = ("const G = require(process.argv[1]); const V = require(process.argv[2]); "
           "const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, os.path.join(WEB, "placegeom.js"), os.path.join(WEB, "v3geom.js")],
                       input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def rots(n=20, seed=0):
    rng = np.random.default_rng(seed)
    return matrices(np.c_[rng.uniform(-180, 180, n), rng.uniform(0, 180, n), rng.uniform(-180, 180, n)])


def test_quaternions_match_the_job():
    M = rots()
    q = pm.quats(M)
    got = run("return D.q.map(q => [G.quatToMat(q), G.matToQuat(G.quatToMat(q))]);", dict(q=q.tolist()))
    for (m, back), M0, q0 in zip(got, M, q):
        assert np.allclose(np.reshape(m, (3, 3)), M0, atol=1e-6)
        assert np.allclose(back, q0, atol=1e-6)


def test_scene_units_are_the_viewers():
    """A point in Å of the tomogram's frame lands where v3geom puts its file voxel, at any load size."""
    unit = dict(apix=10.0, origin_a=[-2500.0, -2590.0, -1500.0])
    heads = [dict(shape=[s * 300 // 518, s * 518 // 518, s * 500 // 518], crop_start=[0, 0, 0], crop_size=[300, 518, 500])
             for s in (128, 256, 320)]
    pts = [[0.0, 0.0, 0.0], [-2500.0, -2590.0, -1500.0], [1234.5, -321.0, 77.0]]
    got = run("""return D.heads.map(h => D.pts.map(p => {
        const v = [0, 1, 2].map(k => (p[k] - D.unit.origin_a[k]) / D.unit.apix);
        return [G.aToBox(p, h, D.unit), V.voxToBox(v, h)]; }));""", dict(heads=heads, pts=pts, unit=unit))
    for per in got:
        for a, b in per:
            assert np.allclose(a, b, atol=1e-9)


def test_instance_buffer_places_vertices():
    M = rots(5, 1)
    X = np.array([[100.0, -200.0, 50.0], [0, 0, 0], [-900, 700, 30], [10, 20, 30], [400, 400, -400]])
    inst = dict(n=5, xyz=X.ravel().tolist(), q=pm.quats(M).ravel().tolist())
    head = dict(shape=[150, 259, 250], crop_start=[0, 0, 0], crop_size=[300, 518, 500])
    unit = dict(apix=10.0, origin_a=[-2500.0, -2590.0, -1500.0])
    r = [30.0, -45.0, 12.0]
    got = run("""const b = G.instanceBuffer(D.inst, D.head, D.unit), out = [];
        for (let i = 0; i < D.inst.n; i++) { const o = 12 * i, r = D.r;
          const p = [0, 1, 2].map(k => b[o + k] + b[o + 3 + k] * r[0] + b[o + 6 + k] * r[1] + b[o + 9 + k] * r[2]);
          const x = [0, 1, 2].map(k => D.inst.xyz[3 * i + k]);
          out.push([p, x]); }
        return out;""", dict(inst=inst, head=head, unit=unit, r=r))
    want = run("return D.w.map(p => G.aToBox(p, D.head, D.unit));",
               dict(w=(X + np.einsum("nij,j->ni", M, r)).tolist(), head=head, unit=unit))
    for (p, _), w in zip(got, want):
        assert np.allclose(p, w, atol=1e-5)                 # (float32)


def test_level_of_detail():
    lods = [dict(triangles=t) for t in (180000, 49000, 9000, 1600)]
    k = run("return [1, 5, 20, 100, 500].map(px => G.lodFor(D.lods, px / 130, 130, 10, 3e7));", dict(lods=lods))   # copy radius in px
    assert k == sorted(k, reverse=True) and k[0] == 3 and k[-1] == 0
    kb = run("return G.lodFor(D.lods, 1, 130, 5000, 6e7);", dict(lods=lods))
    assert lods[kb]["triangles"] * 5000 <= 6e7


def test_colours_and_camera():
    c = run("""return [G.ramp('viridis', 0), G.ramp('viridis', 1), G.orientationRGB([0, 0, 1]), G.orientationRGB([0, 0, -1]),
                       G.orientationRGB([1, 0, 0]), G.orientationRGB([-1, 0, 0])];""")
    assert np.allclose(c[0], [0.267, 0.005, 0.329]) and np.allclose(c[1], [0.993, 0.906, 0.144])
    assert sum(c[2]) > sum(c[3]) + 1.0                       # up light, down dark
    assert not np.allclose(c[4], c[5], atol=0.1)             # opposite directions in the plane: other hues
    cam = run("""const k = [G.jsonToView({axis: 'z', zoom: 1}), G.jsonToView({axis: 'z', turn_deg: 90, zoom: 2})];
        k[0].t = 0; k[1].t = 1;
        return [0, 0.5, 1].map(t => G.cameraAt(k, t));""")
    assert np.allclose(cam[0]["q"], [0, 0, 0, 1]) and np.isclose(cam[2]["dist"], cam[0]["dist"] / 2)
    assert np.isclose(np.linalg.norm(cam[1]["q"]), 1) and np.isclose(cam[1]["dist"], cam[0]["dist"] / np.sqrt(2))
    rgba = run("""return Array.from(G.colours('score', {n: 3, xyz: [0,0,0, 0,0,0, 0,0,0], q: [1,0,0,0, 1,0,0,0, 1,0,0,0], score: [0, 0.5, 1]},
                  {color: '#ff0000'}, {range: [0, 1]}).rgba);""")
    assert rgba[3] == 255 and rgba[:3] != rgba[8:11]
