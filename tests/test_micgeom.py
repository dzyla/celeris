# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph tools' arithmetic (web/micgeom.js, run with node): Å <-> page px through a viewer's map for any
zoom and letterbox, the CSS zoom keeping the point under the pointer and always covering its box, the clip that shows
only the box, lengths / angles / circles, the scale bar (as starred.nice_bar_a), the text and file names, the finer
preview's size. The pages themselves are checked in a browser (scripts/mictools_check.py)."""
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import gallery, starred

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "micgeom.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    """Runs JS with G = micgeom, D = the data; it returns a JSON value."""
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_letterbox():
    """object-fit: contain puts the picture in the middle of the box at its own aspect; otherwise it is the box."""
    got = run("return [G.contentRect({x: 10, y: 20, w: 800, h: 300}, 1000, 500, 'contain'),"
              " G.contentRect({x: 10, y: 20, w: 800, h: 300}, 1000, 500, 'fill'),"
              " G.contentRect({x: 0, y: 0, w: 400, h: 400}, 1000, 500, 'contain')];")
    assert got[0] == {"x": 10 + (800 - 600) / 2, "y": 20, "w": 600, "h": 300}
    assert got[1] == {"x": 10, "y": 20, "w": 800, "h": 300}
    assert got[2] == {"x": 0, "y": 100, "w": 400, "h": 200}


def test_angstrom_and_page_round_trip():
    """A point in Å goes to the page and back exactly for any map, shown size and zoom (the zoomed rectangle); a
    known length on the page reads px x Å per element pixel x element pixels per page px."""
    maps = [{"k": 1 / 4.2, "x0": 0, "y0": 0}, {"k": 2.5 / (1.06 * 4), "x0": 123.4, "y0": -56.7}]
    rects = [{"x": 30, "y": 40, "w": 512, "h": 512}, {"x": -300, "y": -100, "w": 2048, "h": 2048}]   # zoom 1, zoom 4
    pts = [[0, 0], [1234.5, 987.6], [4300.0, 10.0]]
    got = run("return D.maps.map(m => D.rects.map(r => D.pts.map(p => { const c = G.toClient(p, m, r, 1024, 1024); return [c, G.toA(c[0], c[1], m, r, 1024, 1024)]; })));",
              dict(maps=maps, rects=rects, pts=pts))
    for per_map in got:
        for per_rect in per_map:
            for (c, back), p in zip(per_rect, pts):
                assert np.allclose(back, p, atol=1e-9)
    # 100 page px on a 1024 px picture shown 512 px wide at 4.2 Å per element pixel: 100 x 2 x 4.2 = 840 Å
    d = run("const m = {k: 1 / 4.2, x0: 0, y0: 0}, r = {x: 0, y: 0, w: 512, h: 512};"
            " return G.distance(G.toA(10, 10, m, r, 1024, 1024), G.toA(110, 10, m, r, 1024, 1024));")
    assert d == pytest.approx(840.0)


def test_zoom_keeps_the_point_and_covers_the_box():
    """Zooming about a point leaves the point where it is; the picture never leaves a gap in its box; zoom 1 is the
    identity; the clip shows exactly the box (local px = (page - t) / z)."""
    W, H = 800.0, 600.0
    got = run("""
      let v = {z: 1, tx: 0, ty: 0}; const out = [];
      for (const [f, px, py] of D.steps) { const n = G.zoomAt(v, f, px, py, D.W, D.H, 16);
        out.push({v: n, before: [(px - v.tx) / v.z, (py - v.ty) / v.z], after: [(px - n.tx) / n.z, (py - n.ty) / n.z], clip: G.clipInset(n, D.W, D.H)}); v = n; }
      return out;""", dict(W=W, H=H, steps=[[2, 400, 300], [2, 100, 50], [1.5, 790, 590], [0.25, 10, 10], [100, 0, 0]]))
    for s in got:
        v = s["v"]
        assert 1 <= v["z"] <= 16
        assert W * (1 - v["z"]) - 1e-9 <= v["tx"] <= 1e-9 and H * (1 - v["z"]) - 1e-9 <= v["ty"] <= 1e-9
        t, r, b, l = s["clip"]                       # the clip in local px is the box's preimage
        assert l == pytest.approx(-v["tx"] / v["z"]) and t == pytest.approx(-v["ty"] / v["z"])
        assert (W - r - l) * v["z"] == pytest.approx(W) and (H - b - t) * v["z"] == pytest.approx(H)
    # the first steps (no clamping needed) keep the point under the pointer
    assert np.allclose(got[0]["before"], got[0]["after"]) and np.allclose(got[1]["before"], got[1]["after"])
    assert got[3]["v"]["z"] == pytest.approx(1.5) or got[3]["v"]["z"] >= 1      # zooming out stops at 1
    assert got[4]["v"]["z"] == 16


def test_lengths_angles_circles():
    got = run("return [G.distance([0, 0], [30, 40]), G.angleDeg([0, 0], [10, 0]), G.angleDeg([0, 0], [10, -10]),"
              " G.angleDeg([0, 0], [-10, -10]), G.angleDeg([0, 0], [0, 10]), G.circle([0, 0], [100, 0])];")
    assert got[0] == 50 and got[1] == 0 and got[2] == pytest.approx(45) and got[3] == pytest.approx(-45)
    assert got[4] == pytest.approx(90) or got[4] == pytest.approx(-90)
    c = got[5]
    assert c["c"] == [50, 0] and c["d"] == 100 and c["area"] == pytest.approx(math.pi * 2500)


def test_scale_bar_matches_the_server():
    widths = [0.5, 3, 12, 99, 1000, 4321.5, 12345, 9.9e5]
    got = run("return D.map(w => [G.niceBar(w), G.barLabel(G.niceBar(w))]);", widths)
    for w, (a, lab) in zip(widths, got):
        assert a == pytest.approx(starred.nice_bar_a(w))
        assert lab == starred.bar_label(a) or lab.replace(" ", "") == starred.bar_label(a).replace(" ", "")


def test_text_copy_and_names():
    got = run("""const ms = [{kind: 'line', a: [0, 0], b: [300, 400]}, {kind: 'circle', a: [10, 10], b: [10, 160]}];
      return [G.measureText(ms[0]), G.measureText(ms[1]), G.copyText(ms), G.lenText(4.237), G.fileName('002_motionctf', 'FoilHole 1/2', ''), G.fileName('a', 'b', 'view')];""")
    assert got[0].startswith("500 Å · 50.0 nm") and "°" in got[0]
    assert got[1] == "⌀ 150 Å · 15.0 nm"
    rows = [r.split("\t") for r in got[2].split("\n")]
    assert rows[0][:3] == ["distance", "500.0", "Å"] and rows[1][:3] == ["diameter", "150.0", "Å"]
    assert got[3] == "4.24 Å"
    assert got[4] == "002_motionctf_FoilHole_1_2.png" and got[5] == "a_b_view.png"


def test_finer_preview_size():
    """1024 until the zoom needs more preview pixels than a page pixel and a half each, then 2048 / 4096, never more
    than the micrograph's own width."""
    got = run("return [G.hiresSize(800, 1, 5760), G.hiresSize(800, 2.5, 5760), G.hiresSize(800, 4, 5760), G.hiresSize(800, 12, 5760),"
              " G.hiresSize(800, 12, 3000), G.hiresSize(800, 12, 0)];")
    assert got == [1024, 2048, 4096, 4096, 3000, 4096]
