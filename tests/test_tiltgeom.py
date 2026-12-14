# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The view-limit control's arithmetic (web/tiltgeom.js, run with node): the band's share of the sphere equals the engine's
(abinitio.tilt_share), its ranges and words, the helical band as a limit, and the SVG side view's band edges at
y = cy -+ r cos X. The page itself: scripts/dashboard_layout.py renders the Refine3D form."""
import json
import math
import os
import shutil
import subprocess

import pytest

from celeris import abinitio as ab
from celeris import gallery

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "tiltgeom.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_share_and_ranges_match_the_engine():
    xs = [0, 10, 30, 60, 89, -10, -30, -60]
    got = run("return D.map(x => [G.share(x), G.ranges(x), G.describe(x)]);", xs)
    for x, (share, ranges, words) in zip(xs, got):
        assert abs(share - ab.tilt_share(x)) < 1e-9
        if x > 0:
            assert ranges == [[x, 180 - x]] and "side views" in words
        elif x < 0:
            assert ranges == [[0, -x], [180 + x, 180]] and "top and bottom" in words
        else:
            assert ranges == [[0, 180]] and "whole sphere" in words
    assert "87 % of the sphere" in got[2][2] and "30–150°" in got[2][2]


def test_helical_band_and_clamp():
    got = run("return [G.helicalLimit(20), G.helicalLimit(0), G.helicalLimit(90), G.helicalLimit(120), G.clampX(120), "
              "G.clampX(-95), G.clampX('')];")
    assert got == [70, 90, 0, 0, 89, -89, 0]


def test_sphere_side_view():
    W = H = 116
    got = run("return D.map(x => G.sphere(x, 116, 116));", [0, 30, -30])
    off, side, top = got
    r = W / 2 - 10
    assert off["edges"] == [] and off["excluded"] == []
    for s in (side, top):
        ys = sorted(e["cy"] for e in s["edges"])
        assert abs(ys[0] - (H / 2 - r * math.cos(math.radians(30)))) < 0.02
        assert abs(ys[1] - (H / 2 + r * math.cos(math.radians(30)))) < 0.02
        assert all(abs(e["rx"] - r * 0.5) < 0.02 for e in s["edges"])
    assert len(side["excluded"]) == 2 and len(top["excluded"]) == 1          # two caps / one band


def test_edges_share_and_drag_match_the_engine():
    """limit_tilt_deg with the optional edges (viewlimit.edges / ViewLimit.share_c1), the sphere's edge ellipses at the
    two edges, and a drag on the views map: a symmetric pair written as limit_tilt_deg alone, an asymmetric one as the
    two edges with the limit's sign kept."""
    from celeris import viewlimit as vl
    cases = [[30, 0, 0], [30, 0, 120], [-20, 10, 0], [-40, 0, 0], [0, 0, 0]]
    got = run("return D.map(([x, a, b]) => [G.edges(x, a, b), G.shareOf(G.edges(x, a, b)), "
              "G.sphereEdges(G.edges(x, a, b), 116, 116)]);", cases)
    r = 116 / 2 - 10
    for (x, a, b), (e, share, sph) in zip(cases, got):
        want = vl.edges(x, a, b)
        if want is None:
            assert e is None and share == 1 and sph["edges"] == []
            continue
        assert [e["mode"], e["lo"], e["hi"]] == [want[0], want[1], want[2]]
        assert abs(share - vl.ViewLimit(*want).share_c1()) < 1e-9
        ys = [q["cy"] for q in sph["edges"]]
        assert abs(ys[0] - (58 - r * math.cos(math.radians(want[1])))) < 0.02
        assert abs(ys[1] - (58 - r * math.cos(math.radians(want[2])))) < 0.02
    d = run("return [G.dragTo(40.4, 'lo', D), G.dragTo(140, 'hi', {mode: 'side', lo: 40, hi: 150}), "
            "G.dragTo(200, 'hi', D), G.dragTo(25, 'lo', null), G.dragTo(20, 'lo', {mode: 'top', lo: 30, hi: 150})];",
            {"mode": "side", "lo": 30, "hi": 150})
    assert d[0] == {"x": 30, "mn": 40, "mx": 150}        # (x: the smaller cap; the edges hold the band)
    assert d[1] == {"x": 40, "mn": 0, "mx": 0}
    assert d[2]["mx"] == 179 and d[2]["x"] == 1
    assert d[3] == {"x": 25, "mn": 25, "mx": 150}
    assert d[4] == {"x": -20, "mn": 20, "mx": 150}
