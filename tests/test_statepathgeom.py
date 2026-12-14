# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Landscape and pathway page's arithmetic (web/statepathgeom.js, run with node): the grid's axes, unresolved G left
out, the basins' stretches of a 1D landscape, the plane of a 3D one (lowest G over the third coordinate and where it
is), values at a point, the basins' minima, and the latent point of a landscape point (statepath.latent_volume's rule).
No browser: the page itself is checked by scripts/dashboard_layout.py."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import gallery

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "statepathgeom.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    """Runs JS with G = statepathgeom, D = the data; it returns a JSON value."""
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


GRID1 = dict(lo=[-1.0], step=[0.5], n=[5])


def test_axis_capped_runs():
    assert run("return G.axis(D, 0)", GRID1) == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert run("return G.capped(D, 12)", [0.0, 3.0, 12.0, None, [1.0, 13.0]]) == [0.0, 3.0, None, None, [1.0, None]]
    assert run("return G.runs(D)", [-1, 0, 0, -1, 1, 1, 0]) == [
        dict(k=0, i0=1, i1=2), dict(k=1, i0=4, i1=5), dict(k=0, i0=6, i1=6)]
    assert run("return G.runs(D)", [-1, -1]) == []


def test_point_values_and_interpolation():
    ys = [4.0, 2.0, 0.0, 1.0, None]
    d = dict(g=GRID1, ys=ys, lab=[0, 0, 0, 1, 1])
    assert run("return [G.at(D.g, D.ys, [0.1]), G.at(D.g, D.lab, [0.8]), G.at(D.g, D.lab, [-9])]", d) == [0.0, 1, 0]
    got = run("return [G.interp(D.g, D.ys, -0.75), G.interp(D.g, D.ys, 0.25), G.interp(D.g, D.ys, 0.75), "
              "G.interp(D.g, D.ys, -2), G.interp(D.g, D.ys, 1.0)]", d)
    assert got[0] == pytest.approx(3.0) and got[1] == pytest.approx(0.5)
    assert got[2] is None and got[3] is None and got[4] is None           # next to a null; outside; the null itself
    assert run("return [G.inside(D, [1.2]), G.inside(D, [1.3]), G.inside(D, [-1.24])]", GRID1) == [True, False, True]


def test_plane_of_a_3d_landscape():
    rng = np.random.default_rng(0)
    G3 = rng.uniform(0, 5, (3, 4, 5))
    G3[1, 2, :] = np.nan
    lab = rng.integers(-1, 3, (3, 4, 5))
    Gl = [[[None if np.isnan(v) else float(v) for v in r] for r in p] for p in G3]
    out = run("return G.plane(D.G, D.lab, [3, 4, 5])", dict(G=Gl, lab=lab.tolist()))
    want = np.nanmin(np.where(np.isnan(G3), np.inf, G3), 2)
    arg = np.argmin(np.where(np.isnan(G3), np.inf, G3), 2)
    for i in range(3):
        for j in range(4):
            if i == 1 and j == 2:
                assert out["G"][i][j] is None and out["arg"][i][j] == -1
                continue
            assert out["G"][i][j] == pytest.approx(want[i, j]) and out["arg"][i][j] == arg[i, j]
            assert out["labels"][i][j] == lab[i, j, arg[i, j]]
    # a plane point as a full landscape point: the third coordinate where G is lowest there
    grid = dict(lo=[0.0, 0.0, -1.0], step=[1.0, 1.0, 0.5], n=[3, 4, 5])
    p = run("const P = G.plane(D.G, D.lab, [3, 4, 5]); return G.full(D.grid, P, [2.1, 0.9])",
            dict(G=Gl, lab=lab.tolist(), grid=grid))
    assert p == pytest.approx([2.1, 0.9, -1.0 + 0.5 * arg[2, 1]])
    two = run("return G.plane(D, null, [2, 2])", [[1, 2], [3, 4]])
    assert two["G"] == [[1, 2], [3, 4]] and two["arg"] is None


def test_minima_and_latent_point():
    grid = dict(lo=[0.0, 10.0], step=[1.0, 2.0], n=[2, 3])
    G2 = [[3.0, 1.0, 2.0], [0.5, None, 4.0]]
    lab = [[0, 0, 1], [1, -1, 1]]
    out = run("return G.minima(D.grid, D.G, D.lab)", dict(grid=grid, G=G2, lab=lab))
    assert out == [dict(k=0, G=1.0, point=[0.0, 12.0]), dict(k=1, G=0.5, point=[1.0, 10.0])]
    axes = [dict(mode=2), dict(mode=4)]
    assert run("return G.latentZ(D, [0.5, -1.25], 5)", axes) == [0, 0.5, 0, -1.25, 0]
    assert run("return G.latentZ(D, [0.5, -1.25], 3)", axes) is None       # mode 4 is not in the browser's basis
